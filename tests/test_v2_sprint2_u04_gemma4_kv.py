"""Sprint 2 U04 tests: Gemma-4 640-row k_eq_v compact KV, dynamic per-row FP8,
shared-layer buffer+scale aliasing, and soft-cap key-centering guard.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext import _ops_kv
from mate.double_hadamard import fold_gemma4_k_eq_v_compact_weights
from mate.fast_decode import FastDecodeRunner, is_supported_model
from mate.static_kv import (
    StaticGemma4CompactKVCache,
    StaticR4KVCache,
    fp8_e4m3_dynamic_row_dequantize,
    fp8_e4m3_dynamic_row_quantize,
    resolve_kv_shared_layer_owners,
    should_allow_key_centering,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _UnitOffsetRMSNorm(nn.Module):
    """Gemma-style RMSNorm using (1 + weight) scaling."""

    def __init__(self, dim: int, eps: float = 1e-6, unit_offset: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.unit_offset = unit_offset
        if unit_offset:
            self.weight = nn.Parameter(torch.zeros(dim))
        else:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (1.0 + self.weight.to(torch.float32)) if self.unit_offset else self.weight.to(torch.float32)
        return (xf * inv_rms * scale).to(dtype=x.dtype)


def _rms_norm_unit_only(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(dtype=x.dtype)


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_dim: int,
) -> torch.Tensor:
    x_rot = x[..., :rot_dim]
    x_unrot = x[..., rot_dim:]
    half = rot_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = cos[..., :rot_dim]
    s = sin[..., :rot_dim]
    c1, c2 = c[..., :half], c[..., half:]
    s1, s2 = s[..., :half], s[..., half:]
    out_rot = torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)
    return torch.cat((out_rot, x_unrot), dim=-1)


class _MockRotary(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
        freqs = pos * self.inv_freq.to(device=x.device).view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _MockGemma4Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rot_dim: int,
        *,
        k_eq_v: bool = True,
        drop_v_proj: bool = False,
        unit_offset_norms: bool = True,
        sliding_window: int | None = None,
        attn_softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.rotary_ndims = rot_dim
        self.k_eq_v = k_eq_v
        self.is_sliding = sliding_window is not None
        self.sliding_window = sliding_window
        self.attn_logit_softcapping = attn_softcap
        self.scaling = 1.0 / math.sqrt(float(head_dim))

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = None if (k_eq_v and drop_v_proj) else nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _UnitOffsetRMSNorm(head_dim, unit_offset=unit_offset_norms)
        self.k_norm = _UnitOffsetRMSNorm(head_dim, unit_offset=unit_offset_norms)


class _MockGemma4MLP(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)
        self.act_fn = F.silu


class _MockGemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        inter_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rot_dim: int,
        *,
        k_eq_v: bool = True,
        drop_v_proj: bool = False,
        sliding_window: int | None = None,
        attn_softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = _UnitOffsetRMSNorm(hidden_size, unit_offset=True)
        self.post_attention_layernorm = _UnitOffsetRMSNorm(hidden_size, unit_offset=True)
        self.self_attn = _MockGemma4Attention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rot_dim,
            k_eq_v=k_eq_v,
            drop_v_proj=drop_v_proj,
            sliding_window=sliding_window,
            attn_softcap=attn_softcap,
        )
        self.mlp = _MockGemma4MLP(hidden_size, inter_size)


class _MockGemma4CausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 64,
        inter_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        rot_dim: int = 8,
        num_kv_shared_layers: int = 2,
        attn_softcap: float | None = 50.0,
        drop_v_proj_on_k_eq_v: bool = True,
    ) -> None:
        super().__init__()
        layer_types = ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(num_layers)]
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            global_rotary_dim=rot_dim,
            num_kv_shared_layers=num_kv_shared_layers,
            layer_types=layer_types,
            attn_logit_softcapping=attn_softcap,
            attention_k_eq_v=True,
        )
        layers = nn.ModuleList()
        for i in range(num_layers):
            is_global = layer_types[i] == "full_attention"
            layers.append(
                _MockGemma4DecoderLayer(
                    hidden_size,
                    inter_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rot_dim,
                    k_eq_v=is_global,
                    drop_v_proj=(is_global and drop_v_proj_on_k_eq_v),
                    sliding_window=(16 if not is_global else None),
                    attn_softcap=attn_softcap,
                )
            )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = layers
        self.model.norm = _UnitOffsetRMSNorm(hidden_size, unit_offset=True)
        self.model.rotary_emb = _MockRotary(head_dim)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def test_gemma4_640_row_compact_memory_and_fp16_parity() -> None:
    torch.manual_seed(0)
    head_dim = 512
    rot_dim = 128
    n_q_heads = 4
    n_kv_heads = 2
    max_seq = 16
    seq_len = 6

    cache_fp16 = StaticGemma4CompactKVCache(
        num_layers=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        rot_dim=rot_dim,
        k_eq_v_layers=[True, True],
        storage_dtype="fp16",
        device="cpu",
        dtype=torch.float16,
    )
    assert cache_fp16.compact_dim == 640
    stats = cache_fp16.memory_stats()
    assert stats["compact_dim"] == 640
    assert math.isclose(stats["compression_ratio"], 1024.0 / 640.0, rel_tol=1e-6)

    # Construct k_eq_v tensors where unrotated channels [rot_dim:] match between K and V.
    k = torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.float16)
    v_rot = torch.randn((1, n_kv_heads, seq_len, rot_dim), dtype=torch.float16)
    v = torch.cat((v_rot, k[..., rot_dim:]), dim=-1)
    q = torch.randn((1, n_q_heads, 1, head_dim), dtype=torch.float16)
    scaling = 1.0 / math.sqrt(float(head_dim))

    cache_fp16.write_range(0, k, v, start_pos=0)
    out_compact = cache_fp16.attend_range(0, q, start_pos=seq_len - 1, scaling=scaling)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scaling, enable_gqa=True)
    torch.testing.assert_close(out_compact, out_ref, atol=1e-3, rtol=1e-3)

    # Verify softcap parity too.
    out_sc = cache_fp16.attend_range(0, q, start_pos=seq_len - 1, scaling=scaling, softcap=50.0)
    k_rep = k.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    v_rep = v.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling
    scores = 50.0 * torch.tanh(scores / 50.0)
    out_sc_ref = torch.matmul(F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype), v_rep)
    torch.testing.assert_close(out_sc, out_sc_ref, atol=1e-3, rtol=1e-3)


def test_fold_gemma4_k_eq_v_compact_weights_lossless_parity() -> None:
    torch.manual_seed(7)
    hidden = 64
    num_heads = 4
    num_kv_heads = 2
    head_dim = 64
    rot_dim = 16
    seq_len = 5

    # Build a 2-layer model: layer 0 is sliding non-k_eq_v, layer 1 is global k_eq_v.
    model = nn.Module()
    model.config = SimpleNamespace(global_rotary_dim=rot_dim, attention_k_eq_v=True)
    l0 = nn.Module()
    l0.self_attn = _MockGemma4Attention(
        hidden, num_heads, num_kv_heads, head_dim, rot_dim, k_eq_v=False, sliding_window=16
    )
    l1 = nn.Module()
    l1.self_attn = _MockGemma4Attention(
        hidden, num_heads, num_kv_heads, head_dim, rot_dim, k_eq_v=True, drop_v_proj=True, unit_offset_norms=True
    )
    with torch.no_grad():
        l1.self_attn.q_norm.weight.uniform_(-0.3, 0.5)
        l1.self_attn.k_norm.weight.uniform_(-0.25, 0.4)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([l0, l1])

    x = torch.randn((1, seq_len, hidden), dtype=torch.float32)
    rotary = _MockRotary(head_dim)
    pos = torch.arange(seq_len).unsqueeze(0)
    cos, sin = rotary(x, pos)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    def _run_k_eq_v_attn(attn: _MockGemma4Attention, use_compact_v: bool, o_permuted: bool) -> torch.Tensor:
        q = attn.q_proj(x).view(1, seq_len, num_heads, head_dim)
        k_raw = attn.k_proj(x).view(1, seq_len, num_kv_heads, head_dim)
        q_n = attn.q_norm(q).transpose(1, 2)
        k_n = attn.k_norm(k_raw).transpose(1, 2)
        v_unit = _rms_norm_unit_only(k_raw).transpose(1, 2)
        q_r = _apply_partial_rope(q_n, cos, sin, rot_dim)
        k_r = _apply_partial_rope(k_n, cos, sin, rot_dim)
        if use_compact_v:
            # Compact row stores [k_rot, shared_unrot, v_rot] where shared_unrot == k_r[..., rot_dim:]
            compact_row = torch.cat((k_r, v_unit[..., :rot_dim]), dim=-1)
            k_use = compact_row[..., :head_dim]
            if o_permuted:
                # Contiguous slice [shared_unrot, v_rot] matches permuted o_proj columns.
                v_use = compact_row[..., rot_dim : head_dim + rot_dim]
            else:
                v_use = torch.cat(
                    (compact_row[..., head_dim : head_dim + rot_dim], compact_row[..., rot_dim:head_dim]),
                    dim=-1,
                )
        else:
            k_use = k_r
            v_use = v_unit
        out = F.scaled_dot_product_attention(
            q_r, k_use, v_use, is_causal=True, scale=attn.scaling, enable_gqa=True
        )
        out = out.transpose(1, 2).reshape(1, seq_len, num_heads * head_dim)
        return attn.o_proj(out)

    with torch.no_grad():
        ref_out = _run_k_eq_v_attn(l1.self_attn, use_compact_v=False, o_permuted=False)

    # Case 1: permute_o_proj=False
    m1 = copy.deepcopy(model)
    meta1 = fold_gemma4_k_eq_v_compact_weights(m1, rot_dim=rot_dim, permute_o_proj=False)
    assert meta1["applied"] is True
    assert meta1["layers_folded"] == 1
    assert meta1["layers_skipped_non_k_eq_v"] == 1
    assert meta1["compact_dims"] == [head_dim + rot_dim]
    assert torch.allclose(m1.model.layers[1].self_attn.k_norm.weight[rot_dim:], torch.zeros(head_dim - rot_dim))
    with torch.no_grad():
        folded_out_1 = _run_k_eq_v_attn(m1.model.layers[1].self_attn, use_compact_v=True, o_permuted=False)
    torch.testing.assert_close(folded_out_1, ref_out, atol=1e-5, rtol=1e-5)

    # Case 2: permute_o_proj=True (contiguous V = row[rot_dim : head_dim + rot_dim])
    m2 = copy.deepcopy(model)
    meta2 = fold_gemma4_k_eq_v_compact_weights(m2, rot_dim=rot_dim, permute_o_proj=True)
    assert meta2["applied"] is True
    assert meta2["o_proj_permuted"] is True
    with torch.no_grad():
        folded_out_2 = _run_k_eq_v_attn(m2.model.layers[1].self_attn, use_compact_v=True, o_permuted=True)
    torch.testing.assert_close(folded_out_2, ref_out, atol=1e-5, rtol=1e-5)


def test_dynamic_per_row_fp8_accuracy_and_edge_cases() -> None:
    torch.manual_seed(42)
    # Row 0: normal small values; Row 1: massive outlier (500.0); Row 2: exact zeros; Row 3: tiny subnormal.
    x = torch.zeros((4, 64), dtype=torch.float32)
    x[0] = torch.randn(64) * 0.25
    x[1] = torch.randn(64) * 10.0
    x[1, 0] = 500.0
    x[1, 1] = -499.0
    x[2] = 0.0
    x[3] = torch.randn(64) * 1e-4

    q_u8, scales = fp8_e4m3_dynamic_row_quantize(x)
    assert q_u8.dtype == torch.uint8
    assert scales.dtype == torch.float32
    assert scales.shape == (4,)
    # Zero row must safely receive scale=1.0 and zero codes.
    assert float(scales[2].item()) == 1.0
    assert int(q_u8[2].abs().sum().item()) == 0
    # Outlier row scale matches amax / 448.0.
    assert math.isclose(float(scales[1].item()), 500.0 / 448.0, rel_tol=1e-5)

    recon = fp8_e4m3_dynamic_row_dequantize(q_u8, scales)
    assert torch.isfinite(recon).all()
    assert torch.all(recon[2] == 0.0)

    # Dynamic per-row FP8 preserves small rows much better than a single static tensor scale.
    dyn_err_row0 = (recon[0] - x[0]).abs().max().item()
    static_scale = x.abs().max() / 448.0
    static_q = (x / static_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * static_scale
    static_err_row0 = (static_q[0] - x[0]).abs().max().item()
    assert dyn_err_row0 < 0.05
    assert dyn_err_row0 < static_err_row0


def test_ops_kv_gemma4_compact_fp8_cpu_fallback_parity() -> None:
    torch.manual_seed(11)
    b, h_q, h_kv, seq_len, head_dim, rot_dim = 1, 4, 2, 8, 64, 16
    compact_dim = head_dim + rot_dim

    k = torch.randn((b, h_kv, seq_len, head_dim), dtype=torch.float32)
    v_rot = torch.randn((b, h_kv, seq_len, rot_dim), dtype=torch.float32)
    v = torch.cat((v_rot, k[..., rot_dim:]), dim=-1)
    q = torch.randn((b, h_q, 2, head_dim), dtype=torch.float32)

    compact_buf = torch.zeros((b, h_kv, 16, compact_dim), dtype=torch.uint8)
    compact_scales = torch.ones((b, h_kv, 16), dtype=torch.float32)

    _ops_kv.gemma4_compact_fp8_pack(k, v, compact_buf, compact_scales, pos_tensor=0, rot_dim=rot_dim)

    pos_t = torch.tensor([seq_len - 2, seq_len - 1], dtype=torch.int64)
    scaling = 1.0 / math.sqrt(float(head_dim))
    out = _ops_kv.gemma4_compact_fp8_decode_attn(
        q,
        compact_buf,
        compact_scales,
        seq_len=seq_len,
        rot_dim=rot_dim,
        attn_scale=scaling,
        attn_softcap=30.0,
        sliding_window=4,
        pos_tensor=pos_t,
    )
    assert out.shape == q.shape
    assert torch.isfinite(out).all()

    # Compare against exact FP32 reference with softcap=30.0 and sliding_window=4.
    k_rep = k.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v.repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling
    scores = 30.0 * torch.tanh(scores / 30.0)
    q_pos = pos_t.view(2, 1)
    k_pos = torch.arange(seq_len).view(1, seq_len)
    mask = (k_pos <= q_pos) & (k_pos > (q_pos - 4))
    scores = scores.masked_fill(~mask.view(1, 1, 2, seq_len), float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
    torch.testing.assert_close(out, ref, atol=0.12, rtol=0.12)


def test_shared_layer_buffer_and_scale_aliasing() -> None:
    layer_types = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    owners = resolve_kv_shared_layer_owners(6, num_kv_shared_layers=2, layer_types=layer_types)
    assert owners == [0, 1, 2, 3, 2, 3]

    cache = StaticGemma4CompactKVCache(
        num_layers=6,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=16,
        rot_dim=16,
        k_eq_v_layers=[t == "full_attention" for t in layer_types],
        layer_kv_owners=owners,
        storage_dtype="fp8",
        device="cpu",
    )

    # Strict identity aliasing for BOTH compact_bufs AND compact_scales.
    assert cache.compact_bufs[4] is cache.compact_bufs[2]
    assert cache.compact_scales[4] is cache.compact_scales[2]
    assert cache.compact_bufs[5] is cache.compact_bufs[3]
    assert cache.compact_scales[5] is cache.compact_scales[3]
    assert cache.is_shared_layer(3) is False
    assert cache.is_shared_layer(5) is True

    # Write to owner layer 3 -> shared layer 5 reads exact same data & scales.
    torch.manual_seed(3)
    k3 = torch.randn((1, 2, 4, 64), dtype=torch.float32)
    v3 = torch.cat((torch.randn((1, 2, 4, 16)), k3[..., 16:]), dim=-1)
    q = torch.randn((1, 4, 1, 64), dtype=torch.float32)
    cache.write_range(3, k3, v3, start_pos=0)

    out_owner = cache.attend_range(3, q, start_pos=3, scaling=0.125)
    out_shared = cache.attend_range(5, q, start_pos=3, scaling=0.125)
    torch.testing.assert_close(out_shared, out_owner, atol=0.0, rtol=0.0)

    # Writing garbage to shared layer 5 must be a strict no-op.
    buf_before = cache.compact_bufs[3].clone()
    scale_before = cache.compact_scales[3].clone()
    cache.write_range(5, torch.full_like(k3, 99.0), torch.full_like(v3, -99.0), start_pos=0)
    assert torch.equal(cache.compact_bufs[3], buf_before)
    assert torch.equal(cache.compact_scales[3], scale_before)

    stats = cache.memory_stats()
    assert stats["owned_layers"] == 4
    assert stats["shared_layers"] == 2


def test_softcap_key_centering_guard_and_r4kv() -> None:
    assert should_allow_key_centering(None) is True
    assert should_allow_key_centering(0.0) is True
    assert should_allow_key_centering(-1.0) is True
    assert should_allow_key_centering(50.0) is False
    assert should_allow_key_centering(30.0) is False

    r4 = StaticR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=16,
        rate="r4v4",
        device="cpu",
        carrier_enabled=True,
        layer_softcaps=[None, 50.0],
    )
    k_pre = torch.randn((1, 2, 4, 64), dtype=torch.float32)
    # Layer 0 has no softcap -> carrier extraction allowed.
    bk0 = r4.extract_carrier(0, k_pre)
    assert bk0 is not None
    assert r4._active_carrier(0)[0] is not None
    # Explicit softcap overrides and disables active carrier.
    assert r4._active_carrier(0, attn_softcap=50.0) == (None, None)

    # Layer 1 has softcap=50.0 -> carrier extraction rejected.
    bk1 = r4.extract_carrier(1, k_pre)
    assert bk1 is None
    assert r4._active_carrier(1) == (None, None)


def test_fast_decode_runner_gemma4_compact_mode_and_defaults() -> None:
    torch.manual_seed(19)
    model = _MockGemma4CausalLM(
        vocab_size=64,
        hidden_size=64,
        inter_size=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        rot_dim=8,
        num_kv_shared_layers=2,
        attn_softcap=50.0,
        drop_v_proj_on_k_eq_v=True,
    )
    assert is_supported_model(model) is True

    runner_fp8 = FastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="gemma4_compact",
        gemma4_rot_dim=8,
        gemma4_kv_storage="fp8",
        use_cuda_graph=False,
        fuse_projections=False,
    )
    assert isinstance(runner_fp8.kv_cache, StaticGemma4CompactKVCache)
    assert [layer.k_eq_v for layer in runner_fp8._layers] == [False, True, False, True]
    assert [layer.kv_owner_layer for layer in runner_fp8._layers] == [None, None, 0, 1]
    assert all(layer.allow_key_centering is False for layer in runner_fp8._layers)
    assert runner_fp8.kv_cache.compact_bufs[2] is runner_fp8.kv_cache.compact_bufs[0]
    assert runner_fp8.kv_cache.compact_scales[2] is runner_fp8.kv_cache.compact_scales[0]
    assert runner_fp8.kv_cache.compact_bufs[3] is runner_fp8.kv_cache.compact_bufs[1]
    assert runner_fp8.kv_cache.compact_scales[3] is runner_fp8.kv_cache.compact_scales[1]

    runner_fp32 = FastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="gemma4_compact",
        gemma4_rot_dim=8,
        gemma4_kv_storage="fp32",
        use_cuda_graph=False,
        fuse_projections=False,
    )

    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    logits_fp8 = runner_fp8.prefill(prompt)
    logits_fp32 = runner_fp32.prefill(prompt)
    assert logits_fp8.shape == (1, 64)
    assert torch.isfinite(logits_fp8).all()
    torch.testing.assert_close(logits_fp8, logits_fp32, atol=0.15, rtol=0.15)

    next_tok = int(torch.argmax(logits_fp32, dim=-1).item())
    step_fp8, _ = runner_fp8.decode_step_m1(next_tok, pos=4)
    step_fp32, _ = runner_fp32.decode_step_m1(next_tok, pos=4)
    assert step_fp8.shape == (1, 64)
    assert torch.isfinite(step_fp8).all()
    torch.testing.assert_close(step_fp8, step_fp32, atol=0.15, rtol=0.15)


def test_cuda_source_verification_and_balanced_delimiters() -> None:
    kv_cuh = (REPO_ROOT / "mate/csrc/mate_kv_v2.cuh").read_text(encoding="ascii")
    kernels_cu = (REPO_ROOT / "mate/csrc/mate_cuda_kernels.cu").read_text(encoding="ascii")

    for sym in (
        "kv2_float_to_fp8_e4m3_rn",
        "kv2_fp8_e4m3_to_float",
        "gemma4_compact_fp8_pack_kernel",
        "mate_cuda_gemma4_compact_fp8_pack",
        "gemma4_compact_fp8_decode_attn_kernel",
        "mate_cuda_gemma4_compact_fp8_decode_attn",
        "448.0f",
        "attn_softcap",
    ):
        assert sym in kv_cuh, f"missing {sym} in mate_kv_v2.cuh"

    assert '"mate_cuda_gemma4_compact_fp8_pack"' in kernels_cu
    assert '"mate_cuda_gemma4_compact_fp8_decode_attn"' in kernels_cu

    def _strip_comments_and_strings(src: str) -> str:
        out: list[str] = []
        i = 0
        n = len(src)
        while i < n:
            ch = src[i]
            nxt = src[i + 1] if i + 1 < n else ""
            if ch == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    i += 1
                i += 2
            elif ch in ('"', "'"):
                quote = ch
                i += 1
                while i < n:
                    if src[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if src[i] == quote:
                        i += 1
                        break
                    i += 1
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    for rel_path, src in (
        ("mate/csrc/mate_kv_v2.cuh", kv_cuh),
        ("mate/csrc/mate_cuda_kernels.cu", kernels_cu),
    ):
        clean = _strip_comments_and_strings(src)
        assert clean.count("{") == clean.count("}"), f"unbalanced braces in {rel_path}"
        assert clean.count("(") == clean.count(")"), f"unbalanced parens in {rel_path}"
        assert clean.count("[") == clean.count("]"), f"unbalanced brackets in {rel_path}"
