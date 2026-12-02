"""Unit tests for HybridFastDecodeRunner DH consumer fusion and ScreenedBF16LMHead."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import mate.hybrid_decode as hd
from mate.double_hadamard import DoubleHadamardTrellisLinear
from mate.fast_decode import _can_defer_dh_linear, _finish_dh_tensor
from mate.hybrid_decode import HybridFastDecodeRunner
from mate.linear import TrellisLinear
from mate.quantize import quantize_matrix


def _make_tiny_qwen35_bf16(vocab_size: int = 256, hidden_size: int = 128) -> nn.Module:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    return transformers_q35.Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()


def test_screened_bf16_lm_head_active_and_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_qwen35_bf16(vocab_size=256, hidden_size=128)
    prompt = torch.tensor([[3, 17, 42, 9]])

    monkeypatch.setenv("MATE_SCREENED_LM_HEAD", "0")
    runner_dense = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)
    assert runner_dense._screened_bf16_lm_head is None
    assert runner_dense.memory_stats()["screened_head_active"] is False
    out_dense = runner_dense.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert out_dense["screened_head_active"] is False

    monkeypatch.setenv("MATE_SCREENED_LM_HEAD", "1")
    runner_scr = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)
    assert runner_scr._screened_bf16_lm_head is not None
    assert runner_scr._can_use_fused_greedy_argmax() is True
    assert runner_scr.memory_stats()["screened_head_active"] is True
    out_scr = runner_scr.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert out_scr["screened_head_active"] is True
    assert out_scr["token_ids"] == out_dense["token_ids"]

    # Verify single-step greedy body with static buffers & in-place step advance matches dense F.linear argmax.
    runner_scr._exec_schedule = []
    h_in = torch.randn(1, 1, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        h_norm = runner_scr._norm(h_in)
        expected_tok = int(
            torch.argmax(
                F.linear(h_norm.float(), runner_scr._lm_head.weight.float()), dim=-1
            ).item()
        )
        next_out = torch.zeros((1,), dtype=torch.long)
        adv_tok = torch.zeros((1, 1), dtype=torch.long)
        adv_pos = torch.tensor([5], dtype=torch.long)
        adv_seq = torch.tensor([6], dtype=torch.long)
        logits, tok = runner_scr._decode_step_m1_body(
            torch.tensor([[1]], dtype=torch.long),
            torch.tensor([5], dtype=torch.long),
            torch.tensor([6], dtype=torch.long),
            hidden_override=h_in,
            greedy_argmax_only=True,
            advance_token_id=adv_tok,
            advance_pos=adv_pos,
            advance_seq_len=adv_seq,
            next_token_out=next_out,
        )
    assert logits is None
    assert int(tok.item()) == expected_tok
    assert int(next_out.item()) == expected_tok
    assert int(adv_tok.item()) == expected_tok
    assert int(adv_pos.item()) == 6
    assert int(adv_seq.item()) == 7


def test_dh_deferral_guards_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    w_exact = torch.randn(128, 128)
    dh_ok = DoubleHadamardTrellisLinear.from_weight(
        w_exact, bias=None, bits=3, trellis_depth=6, subspace_dim_in=64, subspace_dim_out=64
    )
    assert _can_defer_dh_linear(dh_ok) is True

    dh_bias = DoubleHadamardTrellisLinear.from_weight(
        w_exact,
        bias=torch.zeros(128),
        bits=3,
        trellis_depth=6,
        subspace_dim_in=64,
        subspace_dim_out=64,
    )
    assert _can_defer_dh_linear(dh_bias) is False

    w_padded = torch.randn(100, 128)
    dh_padded = DoubleHadamardTrellisLinear.from_weight(
        w_padded, bias=None, bits=3, trellis_depth=6, subspace_dim_in=64, subspace_dim_out=64
    )
    assert dh_padded.padded_out == 128 and dh_padded.out_features == 100
    assert _can_defer_dh_linear(dh_padded) is False

    qm_plain = quantize_matrix(w_exact, bits=3, trellis_depth=6, subspace_dim=64)
    assert _can_defer_dh_linear(TrellisLinear(qm_plain)) is False

    # Verify fused DH kwargs vs safe _finish_dh_tensor fallback on HybridFastDecodeRunner helpers.
    model = _make_tiny_qwen35_bf16(vocab_size=256, hidden_size=128)
    monkeypatch.setenv("MATE_SCREENED_LM_HEAD", "0")
    runner = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)

    captured_res: list[dict[str, Any]] = []
    captured_swi: list[dict[str, Any]] = []

    def fake_res_norm(x: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        captured_res.append({"x": x.clone(), "kwargs": dict(kwargs)})
        return (
            torch.zeros((1, 1, 128), dtype=torch.int8),
            torch.ones((1, 1, 2), dtype=torch.float32),
            x,
        )

    def fake_swiglu(gu: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        captured_swi.append({"gu": gu.clone(), "kwargs": dict(kwargs)})
        return (
            torch.zeros((1, 1, 128), dtype=torch.int8),
            torch.ones((1, 1, 2), dtype=torch.float32),
        )

    monkeypatch.setattr(hd.cuda_ext, "residual_rmsnorm_fwht_i8", fake_res_norm)
    monkeypatch.setattr(hd.cuda_ext, "swiglu_packed_fwht_i8", fake_swiglu)

    x_raw = torch.randn(1, 1, 128, dtype=torch.bfloat16)
    signs_out = dh_ok.signs_out
    w_norm = torch.ones(128, dtype=torch.bfloat16)
    signs_in = torch.ones(128, dtype=torch.int8)

    runner._res_rmsnorm_i8_has_dh = True
    runner._res_rmsnorm_i8_dh_sub_kw = "dh_subspace_dim"
    runner._call_residual_rmsnorm_fwht_i8_dh(
        x_raw,
        x_raw,
        w_norm,
        signs_in,
        eps=1e-6,
        padded_in=128,
        subspace_dim=64,
        weight_offset=0.0,
        dh_info=(signs_out, 64),
    )
    assert captured_res[-1]["kwargs"]["dh_out_signs"] is signs_out
    assert captured_res[-1]["kwargs"]["dh_subspace_dim"] == 64
    assert torch.equal(captured_res[-1]["x"], x_raw)

    runner._res_rmsnorm_i8_has_dh = False
    runner._call_residual_rmsnorm_fwht_i8_dh(
        x_raw,
        x_raw,
        w_norm,
        signs_in,
        eps=1e-6,
        padded_in=128,
        subspace_dim=64,
        weight_offset=0.0,
        dh_info=(signs_out, 64),
    )
    assert "dh_out_signs" not in captured_res[-1]["kwargs"]
    assert torch.allclose(captured_res[-1]["x"], _finish_dh_tensor(x_raw, signs_out, 64))

    runner._swiglu_packed_i8_has_dh = True
    runner._swiglu_packed_i8_dh_sub_kw = "dh_subspace_dim"
    runner._call_swiglu_packed_fwht_i8_dh(
        x_raw,
        signs_in,
        padded_in=128,
        subspace_dim=64,
        dh_info=(signs_out, 64),
    )
    assert captured_swi[-1]["kwargs"]["dh_out_signs"] is signs_out
    assert captured_swi[-1]["kwargs"]["dh_subspace_dim"] == 64

    runner._swiglu_packed_i8_has_dh = False
    runner._call_swiglu_packed_fwht_i8_dh(
        x_raw,
        signs_in,
        padded_in=128,
        subspace_dim=64,
        dh_info=(signs_out, 64),
    )
    assert "dh_out_signs" not in captured_swi[-1]["kwargs"]
    assert torch.allclose(captured_swi[-1]["gu"], _finish_dh_tensor(x_raw, signs_out, 64))


def test_attach_native_mtp_drafter_passes_screened_head_and_chain_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mate.speculative as spec_mod

    model = _make_tiny_qwen35_bf16(vocab_size=256, hidden_size=128)
    monkeypatch.setenv("MATE_SCREENED_LM_HEAD", "1")
    runner = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)
    assert runner._screened_bf16_lm_head is not None

    mtp_file = tmp_path / "mtp_drafter.safetensors"
    mtp_file.write_bytes(b"stub")

    seen_kwargs: dict[str, Any] = {}

    class _FakeDrafter:
        pass

    def fake_from_safetensors(
        path: str,
        *,
        model: Any = None,
        lm_head: Any = None,
        screened_lm_head: Any = None,
        device: Any = None,
        dtype: Any = None,
        quantize_4bit: bool = False,
        max_seq_len: int = 2048,
    ) -> _FakeDrafter:
        seen_kwargs["path"] = path
        seen_kwargs["screened_lm_head"] = screened_lm_head
        seen_kwargs["lm_head"] = lm_head
        return _FakeDrafter()

    monkeypatch.setattr(spec_mod.NativeMTPDrafter, "from_safetensors", staticmethod(fake_from_safetensors))

    attached = runner.attach_native_mtp_drafter(tmp_path)
    assert attached is True
    assert seen_kwargs["screened_lm_head"] is runner._screened_bf16_lm_head
    assert runner._draft_router is not None
    cfg = runner._draft_router.config
    assert cfg.max_verify_len == 5
    assert cfg.use_tree_verify is False
    assert cfg.use_token_recycling is False


def test_sibling_seed_key_groups_gdn_qkvz_per_layer() -> None:
    from mate.hf import _sibling_seed_key

    k_qkv_0 = _sibling_seed_key("model.layers.0.linear_attn.in_proj_qkv")
    k_z_0 = _sibling_seed_key("model.layers.0.linear_attn.in_proj_z")
    k_qkv_1 = _sibling_seed_key("model.layers.1.linear_attn.in_proj_qkv")
    k_z_1 = _sibling_seed_key("model.layers.1.linear_attn.in_proj_z")

    assert k_qkv_0 is not None
    assert k_qkv_0 == k_z_0
    assert k_qkv_1 == k_z_1
    assert k_qkv_0 != k_qkv_1

    assert _sibling_seed_key("in_proj_qkv") == _sibling_seed_key("in_proj_z")
    assert _sibling_seed_key("model.layers.0.linear_attn.in_proj_a") is None
    assert _sibling_seed_key("model.layers.0.linear_attn.in_proj_b") is None
    assert _sibling_seed_key("model.layers.0.linear_attn.out_proj") is None
    assert _sibling_seed_key("model.layers.0.self_attn.q_proj") != k_qkv_0


def test_cuda_xbias_entry_points_and_dh_smem_syntax() -> None:
    from mate.cuda_ext._build import verify_cuda_source_syntax

    report = verify_cuda_source_syntax()
    assert report is not None

    csrc_dir = Path(__file__).resolve().parents[1] / "mate" / "csrc"
    kernels_src = (csrc_dir / "mate_cuda_kernels.cu").read_text(encoding="utf-8")
    v2_src = (csrc_dir / "mate_gemv_v2.cuh").read_text(encoding="utf-8")

    for name, src in (("mate_cuda_kernels.cu", kernels_src), ("mate_gemv_v2.cuh", v2_src)):
        assert src.isascii(), f"{name} must be plain ASCII"
        assert "roundf(" not in src, f"{name} must use rintf(, not roundf("

    for sym in (
        'm.def("mate_cuda_residual_rmsnorm_fwht_i8",',
        'm.def("mate_cuda_residual_rmsnorm_fwht_i8_xbias",',
        'm.def("mate_cuda_swiglu_packed_fwht_i8",',
        'm.def("mate_cuda_swiglu_packed_fwht_i8_xbias",',
        "extern __shared__ uint4 dh_res_smem_u4[];",
        "kDhResNormSmemMaxIn",
    ):
        assert sym in kernels_src, f"missing {sym} in mate_cuda_kernels.cu"

    for sym in (
        "v2_warp_store_i8_64(",
        "v2_warp_store_i8_128(",
        "x_bias_out[lane >> 4] = -255 * s;",
        "mate_cuda_residual_rmsnorm_fwht_i8_xbias(",
        "mate_cuda_swiglu_packed_fwht_i8_xbias(",
    ):
        assert sym in v2_src, f"missing {sym} in mate_gemv_v2.cuh"

