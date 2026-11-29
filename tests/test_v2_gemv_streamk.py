from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import re

import pytest
import torch
import torch.nn as nn

from mate.fast_decode import (
    FastDecodeRunner,
    _forward_from_rotated_i8_with_bias,
    _propagate_fused_sibling_metadata,
    _unpack_residual_rmsnorm_fwht_i8_result,
    _unpack_swiglu_packed_fwht_i8_result,
    compute_x_bias_i8,
)
from mate.fused_proj import FusedTrellisProjection
from mate.linear import TrellisLinear
from mate.quantize import quantize_matrix


REPO_ROOT = Path(__file__).resolve().parents[1]
GEMV_V3_CUH = REPO_ROOT / "mate" / "csrc" / "mate_gemv_v3.cuh"
IH4_MULT = 0x165667B1


def _ih4_b_u8(q_idx: torch.Tensor) -> torch.Tensor:
    """Reference IH4-DP4A 8-bit unsigned codebook value b = (s + 2) >> 2 in [0, 255]."""
    h = (q_idx.to(torch.int64) * IH4_MULT) & 0xFFFFFFFF
    s = (
        (h & 0xFF)
        + ((h >> 8) & 0xFF)
        + ((h >> 16) & 0xFF)
        + ((h >> 24) & 0xFF)
    )
    return ((s + 2) >> 2).to(torch.int32)


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals before checking delimiter balance."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif c in ('"', "'"):
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("n_groups", [1, 3, 4, 7])
def test_precomputed_x_bias_matches_inline_dp4a(subspace_dim: int, n_groups: int) -> None:
    torch.manual_seed(100 + subspace_dim + n_groups)
    padded_in = n_groups * subspace_dim
    lanes_per_row = subspace_dim // 32
    blocks64_per_group = subspace_dim // 64
    out_rows = 4

    x_i8 = torch.randint(-127, 128, (padded_in,), dtype=torch.int8)
    x_scales = torch.rand((n_groups,), dtype=torch.float32) * 0.25 + 0.05
    q_states = torch.randint(0, 1024, (out_rows, n_groups, subspace_dim), dtype=torch.int32)
    b_u8 = _ih4_b_u8(q_states)
    tile_scales = torch.randn((out_rows, n_groups), dtype=torch.float32) * 0.1
    w_scale_mul = 2.0 / 510.0

    x_bias_pre = compute_x_bias_i8(x_i8)
    assert x_bias_pre.dtype == torch.int32
    assert x_bias_pre.shape == (padded_in // 64,)

    y_inline = torch.zeros((out_rows,), dtype=torch.float32)
    y_cached = torch.zeros((out_rows,), dtype=torch.float32)

    for r in range(out_rows):
        acc_inline_lanes = torch.zeros((lanes_per_row,), dtype=torch.float32)
        acc_cached_lanes = torch.zeros((lanes_per_row,), dtype=torch.float32)
        for g in range(n_groups):
            s = float(tile_scales[r, g].item() * x_scales[g].item() * w_scale_mul)
            x_g = x_i8[g * subspace_dim : (g + 1) * subspace_dim].to(torch.int32)
            b_g = b_u8[r, g]

            int_sum_inline = 0
            int_sum_cached = 0
            for lane in range(lanes_per_row):
                x_chunk = x_g[lane * 32 : (lane + 1) * 32]
                b_chunk = b_g[lane * 32 : (lane + 1) * 32]
                ia = int((b_chunk * x_chunk).sum().item())

                # Inline path: each lane sums its 32 int8 elements via 8 dp4a ops.
                xb_inline = -255 * int(x_chunk.sum().item())
                term_inline = (ia << 1) + xb_inline
                acc_inline_lanes[lane] += float(term_inline) * s
                int_sum_inline += term_inline

                # Cached path: even lane loads precomputed 64-element x_bias; odd lane adds 0.
                if (lane & 1) == 0:
                    blk_idx = g * blocks64_per_group + (lane >> 1)
                    xb_cached = int(x_bias_pre[blk_idx].item())
                else:
                    xb_cached = 0
                term_cached = (ia << 1) + xb_cached
                acc_cached_lanes[lane] += float(term_cached) * s
                int_sum_cached += term_cached

            assert int_sum_cached == int_sum_inline

        y_inline[r] = acc_inline_lanes.sum()
        y_cached[r] = acc_cached_lanes.sum()

    torch.testing.assert_close(y_cached, y_inline, atol=1e-5, rtol=1e-5)


def test_compute_x_bias_i8_validation() -> None:
    with pytest.raises(ValueError, match="torch.int8"):
        compute_x_bias_i8(torch.zeros((64,), dtype=torch.float32))
    with pytest.raises(ValueError, match="divisible by 64"):
        compute_x_bias_i8(torch.zeros((48,), dtype=torch.int8))


def test_svh_epilogue_and_fused_sibling_metadata() -> None:
    torch.manual_seed(7)
    in_f = 128
    out_q, out_k, out_v = 64, 32, 32
    x = torch.randn((1, 1, in_f), dtype=torch.float32)

    w_q = torch.randn((out_q, in_f), dtype=torch.float32) * 0.05
    w_k = torch.randn((out_k, in_f), dtype=torch.float32) * 0.05
    w_v = torch.randn((out_v, in_f), dtype=torch.float32) * 0.05

    qm_q = quantize_matrix(w_q, bits=4, trellis_depth=10, subspace_dim=64, seed=11)
    qm_k = quantize_matrix(w_k, bits=4, trellis_depth=10, subspace_dim=64, seed=11)
    qm_v = quantize_matrix(w_v, bits=4, trellis_depth=10, subspace_dim=64, seed=11)

    svh_q = torch.rand((out_q,), dtype=torch.float32) * 1.5 + 0.25
    svh_v = torch.rand((out_v,), dtype=torch.float32) * 1.5 + 0.25

    lin_q = TrellisLinear(qm_q, svh=svh_q)
    lin_k = TrellisLinear(qm_k, svh=None)
    lin_v = TrellisLinear(qm_v, svh=svh_v)

    # Single-layer svh epilogue parity against explicit dequantize().
    ref_q = torch.nn.functional.linear(x, lin_q.dequantize().to(torch.float32))
    got_q = lin_q(x)
    torch.testing.assert_close(got_q, ref_q, atol=1e-4, rtol=1e-4)

    # Fused siblings preserve per-slice svh (defaulting unscaled k_proj slice to 1.0).
    fused = FusedTrellisProjection.from_trellis_linears((lin_q, lin_k, lin_v))
    assert _propagate_fused_sibling_metadata(fused, (lin_q, lin_k, lin_v)) is True
    assert fused.fused_linear is not None
    assert fused.fused_linear.svh is not None
    fq, fk, fv = fused(x)
    torch.testing.assert_close(fq, lin_q(x), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fk, lin_k(x), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fv, lin_v(x), atol=1e-4, rtol=1e-4)

    # Mixed input_already_rotated siblings must not fuse together.
    lin_q_rot = TrellisLinear(qm_q, svh=svh_q, input_already_rotated=True)
    fused_mixed = FusedTrellisProjection.from_trellis_linears((lin_q_rot, lin_k, lin_v))
    assert _propagate_fused_sibling_metadata(fused_mixed, (lin_q_rot, lin_k, lin_v)) is False


def test_x_bias_unpack_and_abi_fallback_helpers() -> None:
    t_i8 = torch.zeros((64,), dtype=torch.int8)
    t_sc = torch.ones((1,), dtype=torch.float32)
    t_bias = torch.zeros((1,), dtype=torch.int32)
    t_hid = torch.ones((1, 1, 64), dtype=torch.float32)

    a, b, c, d = _unpack_residual_rmsnorm_fwht_i8_result((t_i8, t_sc, t_hid))
    assert a is t_i8 and b is t_sc and c is None and d is t_hid

    a, b, c, d = _unpack_residual_rmsnorm_fwht_i8_result((t_i8, t_sc, t_bias, t_hid))
    assert a is t_i8 and b is t_sc and c is t_bias and d is t_hid

    a, b, c = _unpack_swiglu_packed_fwht_i8_result((t_i8, t_sc))
    assert a is t_i8 and b is t_sc and c is None

    a, b, c = _unpack_swiglu_packed_fwht_i8_result((t_i8, t_sc, t_bias))
    assert a is t_i8 and b is t_sc and c is t_bias

    calls: list[tuple[str, bool]] = []

    class _LegacyProj:
        def forward_from_rotated_i8(self, x_i8, x_sc, *, out_dtype):
            calls.append(("legacy", False))
            return torch.ones((1, 1, 8), dtype=out_dtype)

    class _V2Proj:
        def forward_from_rotated_i8(self, x_i8, x_sc, *, out_dtype, x_bias=None):
            calls.append(("v2", x_bias is not None))
            return torch.ones((1, 1, 8), dtype=out_dtype)

    _forward_from_rotated_i8_with_bias(
        _LegacyProj(), t_i8, t_sc, out_dtype=torch.float32, x_bias=t_bias
    )
    _forward_from_rotated_i8_with_bias(
        _V2Proj(), t_i8, t_sc, out_dtype=torch.float32, x_bias=t_bias
    )
    assert calls == [("legacy", False), ("v2", True)]


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.variance_epsilon) * self.weight).to(x.dtype)


class _TinyRotaryEmb(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(position_ids.shape[-1])
        cos = torch.ones((1, seq_len, self.head_dim), dtype=x.dtype, device=x.device)
        sin = torch.zeros((1, seq_len, self.head_dim), dtype=x.dtype, device=x.device)
        return cos, sin


def _make_tiny_trellis_model(*, input_already_rotated: bool, with_svh: bool) -> nn.Module:
    torch.manual_seed(42)
    hidden = 128
    inter = 128
    vocab = 64
    num_heads = 2
    num_kv_heads = 2
    head_dim = 64

    def _mk_lin(out_f: int, in_f: int, seed: int, *, rot: bool, svh_on: bool) -> TrellisLinear:
        w = torch.randn((out_f, in_f), dtype=torch.float32) * 0.04
        qm = quantize_matrix(w, bits=4, trellis_depth=10, subspace_dim=64, seed=seed)
        svh = (torch.rand((out_f,), dtype=torch.float32) + 0.5) if svh_on else None
        return TrellisLinear(qm, svh=svh, input_already_rotated=rot)

    attn = nn.Module()
    attn.q_proj = _mk_lin(hidden, hidden, 1, rot=input_already_rotated, svh_on=with_svh)
    attn.k_proj = _mk_lin(hidden, hidden, 1, rot=input_already_rotated, svh_on=with_svh)
    attn.v_proj = _mk_lin(hidden, hidden, 1, rot=input_already_rotated, svh_on=with_svh)
    attn.o_proj = _mk_lin(hidden, hidden, 2, rot=input_already_rotated, svh_on=with_svh)
    attn.num_heads = num_heads
    attn.num_key_value_heads = num_kv_heads
    attn.head_dim = head_dim

    mlp = nn.Module()
    mlp.gate_proj = _mk_lin(inter, hidden, 3, rot=input_already_rotated, svh_on=with_svh)
    mlp.up_proj = _mk_lin(inter, hidden, 3, rot=input_already_rotated, svh_on=with_svh)
    mlp.down_proj = _mk_lin(hidden, inter, 4, rot=input_already_rotated, svh_on=with_svh)
    mlp.act_fn = nn.SiLU()

    layer = nn.Module()
    layer.input_layernorm = _TinyRMSNorm(hidden)
    layer.post_attention_layernorm = _TinyRMSNorm(hidden)
    layer.self_attn = attn
    layer.mlp = mlp

    inner = nn.Module()
    inner.embed_tokens = nn.Embedding(vocab, hidden)
    inner.layers = nn.ModuleList([layer])
    inner.norm = _TinyRMSNorm(hidden)
    inner.rotary_emb = _TinyRotaryEmb(head_dim)

    model = nn.Module()
    model.model = inner
    model.lm_head = _mk_lin(vocab, hidden, 5, rot=input_already_rotated, svh_on=with_svh)
    model.config = SimpleNamespace(
        hidden_size=hidden,
        vocab_size=vocab,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rope_theta=10000.0,
        max_position_embeddings=128,
    )
    return model


def test_fast_decode_wiring_svh_and_input_already_rotated() -> None:
    model = _make_tiny_trellis_model(input_already_rotated=True, with_svh=True)
    runner = FastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=True,
    )
    layer = runner._layers[0]
    assert layer.qkv_fused is not None
    assert layer.gate_up_fused is not None
    assert layer.qkv_input_already_rotated is True
    assert layer.gate_up_input_already_rotated is True
    assert layer.down_input_already_rotated is True
    assert layer.skip_o_fwht is True
    assert layer.qkv_fused.fused_linear is not None
    assert layer.qkv_fused.fused_linear.svh is not None
    assert runner._is_screened_head_eligible() is False
    assert runner._can_use_fused_greedy_argmax() is False

    logits_fused, _ = runner.decode_step_m1(3, pos=0)
    assert logits_fused.shape == (1, 64)
    assert torch.isfinite(logits_fused).all()

    runner_unfused = FastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=False,
    )
    logits_unfused, _ = runner_unfused.decode_step_m1(3, pos=0)
    torch.testing.assert_close(logits_fused, logits_unfused, atol=1e-4, rtol=1e-4)


def test_mate_gemv_v3_cuh_contracts_and_syntax() -> None:
    src = GEMV_V3_CUH.read_text(encoding="utf-8")

    # Plain ASCII / no em dash contract.
    assert "\u2014" not in src
    assert all(ord(ch) < 128 for ch in src)

    # Task 1: precomputed x_bias support in b4_alu helpers, quantize kernel, and launchers.
    assert "v3_ldg_act_i32" in src
    assert "v3_compute_x_bias_i8_kernel" in src
    assert "mate_cuda_compute_x_bias_i8" in src
    assert "const int32_t* x_bias_ptr = nullptr" in src
    assert "int32_t* __restrict__ x_bias_out = nullptr" in src
    assert "const int32_t* x_bias_gmem = nullptr" in src

    # Task 2: optional svh epilogue output-channel scale before v3_store_typed.
    assert "v3_to_f32_svh(" in src
    assert "c10::optional<torch::Tensor> svh = c10::nullopt" in src
    assert re.search(r"if\s*\(\s*svh\s*!=\s*nullptr\s*\)", src) is not None

    # Task 3: wave-balanced double-buffered Stream-K + sm_120+/sm_count>=100 default + unroll 1.
    assert "V3_STREAMK_NUM_SLOTS = 2" in src
    assert "g_v3_streamk_accum[V3_STREAMK_NUM_SLOTS]" in src
    assert "g_v3_streamk_count[V3_STREAMK_NUM_SLOTS]" in src
    assert "v3_streamk_enabled(" in src
    assert "v3_next_streamk_slot()" in src
    assert "MATE_ENABLE_STREAMK" in src
    assert "(dev_major >= 12) || (eff_sm >= 100)" in src
    assert "#pragma unroll 1" in src

    # Balanced delimiters across the entire CUDA header after stripping comments/strings.
    stripped = _strip_cpp_comments_and_strings(src)
    assert stripped.count("{") == stripped.count("}")
    assert stripped.count("(") == stripped.count(")")
    assert stripped.count("[") == stripped.count("]")
