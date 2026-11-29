"""Tests for MATE v2 lm_head modes, sequential GPTAQ propagation, Hadamard folding, and svh."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from mate._int8 import Int8Linear
from mate.double_hadamard import (
    fold_awq_input_scales,
    fold_residual_hadamard,
    fold_vo_head_hadamard,
)
from mate.fused_proj import BandedLMHeadLinear
from mate.hf import (
    export_quantized_model,
    harmonize_in_proj_qkvz_scales,
    load_checkpoint,
    load_quantized_model,
    quantize_model,
)
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy
from mate.nf12 import NF12Linear


def _make_tiny_tokenizer(dst: Path, vocab_size: int = 256) -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tok.save_pretrained(str(dst))
    return tok


def _make_tiny_qwen3(*, tie_word_embeddings: bool = False, seed: int = 19) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=tie_word_embeddings,
    )
    return Qwen3ForCausalLM(cfg).to(torch.float32).eval()


def _make_tiny_gemma4(*, attention_k_eq_v: bool = True, seed: int = 29) -> Gemma4UnifiedForCausalLM:
    torch.manual_seed(seed)
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=attention_k_eq_v,
        tie_word_embeddings=True,
    )
    model = Gemma4UnifiedForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        model.model.layers[0].layer_scalar.fill_(1.4)
        model.model.layers[1].layer_scalar.fill_(0.6)
    return model


def _save_mate_dir(model: nn.Module, dst: Path, *, bits: int = 3) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    export_quantized_model(model, str(dst / "model.mate.safetensors"), include_unquantized=True)
    model.config.save_pretrained(str(dst))
    cfg_path = dst / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_obj["quantization_config"] = {
        "quant_method": "mate",
        "bits": bits,
        "quant_mode": "mse",
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
    _make_tiny_tokenizer(dst, vocab_size=model.config.vocab_size)


@pytest.mark.parametrize("lm_head_mode", ["trellis5", "trellis6", "int8", "banded", "nf12"])
def test_lm_head_modes_export_and_load_roundtrip(tmp_path: Path, lm_head_mode: str) -> None:
    src = _make_tiny_qwen3(tie_word_embeddings=False, seed=31)
    cal = [{"input_ids": torch.tensor([[1, 5, 17, 42, 99]], dtype=torch.long)}]
    pol = RoleQuantPolicy(dense_bits=3, trellis_depth=8)

    quantize_model(
        src,
        policy=pol,
        mode="mse",
        calibration_batches=cal if lm_head_mode == "banded" else None,
        lm_head_mode=lm_head_mode,
        banded_top_k=64 if lm_head_mode == "banded" else None,
        seed=7,
    )

    if lm_head_mode in ("trellis5", "trellis6"):
        assert isinstance(src.lm_head, TrellisLinear)
        assert src.lm_head.bits == int(lm_head_mode[-1])
    elif lm_head_mode == "int8":
        assert isinstance(src.lm_head, Int8Linear)
    elif lm_head_mode == "banded":
        assert isinstance(src.lm_head, BandedLMHeadLinear)
        assert sorted(src.lm_head.band_bits) == [5, 8]
        assert sum(src.lm_head.band_sizes) == 256
    elif lm_head_mode == "nf12":
        assert isinstance(src.lm_head, NF12Linear)

    repo_dir = tmp_path / f"qwen3-{lm_head_mode}"
    _save_mate_dir(src, repo_dir, bits=3)

    inp = torch.tensor([[1, 5, 17, 42, 99]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits

    loaded, _ = load_quantized_model(repo_dir, device="cpu", dtype=torch.float32)
    assert type(loaded.lm_head) is type(src.lm_head)
    if lm_head_mode in ("trellis5", "trellis6"):
        assert loaded.lm_head.bits == int(lm_head_mode[-1])
    elif lm_head_mode == "banded":
        assert sorted(loaded.lm_head.band_bits) == [5, 8]

    with torch.no_grad():
        got_logits = loaded(input_ids=inp).logits

    max_diff = float((ref_logits - got_logits).abs().max().item())
    assert max_diff < 1e-4, f"{lm_head_mode} roundtrip max_diff={max_diff}"


def test_fold_residual_hadamard_invariance_and_post_norm_guardrail() -> None:
    model = _make_tiny_qwen3(tie_word_embeddings=True, seed=41)
    inp = torch.tensor([[1, 7, 19, 53, 120]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=inp).logits

    info = fold_residual_hadamard(model, seed=5)
    assert info["applied"] is True
    assert info["skipped"] is False
    assert info["writers_folded"] > 0
    assert info["readers_folded"] > 0
    assert info["norms_absorbed"] > 0
    assert getattr(model.model.layers[0].self_attn.q_proj, "input_already_rotated", False) is True
    assert getattr(model.lm_head, "input_already_rotated", False) is True

    with torch.no_grad():
        got_logits = model(input_ids=inp).logits

    max_diff = float((ref_logits - got_logits).abs().max().item())
    assert max_diff < 1e-4, f"R1 residual folding max_diff={max_diff}"

    # LIRQuant guardrail: post-norm Gemma-4 must be skipped automatically.
    gemma = _make_tiny_gemma4(seed=43)
    with torch.no_grad():
        gemma_ref = gemma(input_ids=inp).logits
    g_info = fold_residual_hadamard(gemma, seed=5)
    assert g_info["applied"] is False
    assert g_info["skipped"] is True
    assert g_info["reason"] == "post_norm_guardrail"
    with torch.no_grad():
        gemma_after = gemma(input_ids=inp).logits
    assert torch.equal(gemma_ref, gemma_after)


def test_fold_vo_head_hadamard_gqa_invariance_and_k_eq_v_skip() -> None:
    # GQA pre-norm model (4 query heads, 2 KV heads, head_dim=32).
    qwen = _make_tiny_qwen3(tie_word_embeddings=False, seed=53)
    inp = torch.tensor([[1, 11, 29, 77]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = qwen(input_ids=inp).logits

    r2_info = fold_vo_head_hadamard(qwen, seed=9)
    assert r2_info["applied"] is True
    assert r2_info["layers_folded"] == 2
    assert r2_info["layers_skipped_k_eq_v"] == 0

    with torch.no_grad():
        got_logits = qwen(input_ids=inp).logits
    max_diff = float((ref_logits - got_logits).abs().max().item())
    assert max_diff < 1e-4, f"R2 V-O folding max_diff={max_diff}"

    # Gemma-4 with layer 0 sliding (distinct v_proj) and layer 1 global k_eq_v.
    gemma = _make_tiny_gemma4(attention_k_eq_v=True, seed=59)
    with torch.no_grad():
        gemma_ref = gemma(input_ids=inp).logits

    g_r2 = fold_vo_head_hadamard(gemma, seed=9)
    assert g_r2["applied"] is True
    assert g_r2["layers_folded"] == 1
    assert g_r2["layers_skipped_k_eq_v"] == 1

    with torch.no_grad():
        gemma_got = gemma(input_ids=inp).logits
    g_diff = float((gemma_ref - gemma_got).abs().max().item())
    assert g_diff < 1e-4, f"Gemma-4 R2 sliding V-O folding max_diff={g_diff}"


def test_fold_awq_input_scales_rmsnorm_and_up_down() -> None:
    model = _make_tiny_qwen3(tie_word_embeddings=False, seed=61)
    inp = torch.tensor([[1, 3, 15, 63]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=inp).logits

    gen = torch.Generator().manual_seed(62)
    s_hidden = torch.empty(128).uniform_(0.5, 2.0, generator=gen)
    s_inter = torch.empty(256).uniform_(0.5, 2.0, generator=gen)
    summary = fold_awq_input_scales(
        model,
        {
            "model.layers.0.input_layernorm": s_hidden,
            "model.layers.0.mlp.down_proj": s_inter,
            "model.norm": s_hidden,
        },
    )
    assert summary["norms_folded"] == 2
    assert summary["up_down_folded"] == 1

    with torch.no_grad():
        got_logits = model(input_ids=inp).logits
    assert float((ref_logits - got_logits).abs().max().item()) < 1e-4

    # Verify Gemma-style (1 + weight) RMSNorm convention.
    class _UnitOffsetRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (x * inv) * (1.0 + self.weight)

    class _TinyUnitNormNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = _UnitOffsetRMSNorm(32)
            self.lm_head = nn.Linear(32, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.norm(x))

    torch.manual_seed(63)
    net = _TinyUnitNormNet().eval()
    x = torch.randn(4, 32)
    with torch.no_grad():
        y_ref = net(x)
    s_u = torch.linspace(0.6, 1.8, 32)
    res_u = fold_awq_input_scales(net, {"norm": s_u})
    assert res_u["norms_folded"] == 1
    with torch.no_grad():
        y_got = net(x)
    assert float((y_ref - y_got).abs().max().item()) < 1e-5


def test_trellis_linear_svh_matches_dequantize_and_roundtrips(tmp_path: Path) -> None:
    torch.manual_seed(71)
    lin = nn.Linear(128, 64, bias=True).eval()
    svh = torch.linspace(0.5, 2.2, 64, dtype=torch.float32)
    tlin = TrellisLinear.from_linear(lin, bits=4, trellis_depth=8, seed=11, svh=svh)

    x = torch.randn(3, 5, 128)
    with torch.no_grad():
        y_fwd = tlin(x)
        w_deq = tlin.dequantize()
        y_deq = F.linear(x, w_deq, tlin.bias)
    assert torch.allclose(y_fwd, y_deq, atol=1e-4, rtol=1e-4)

    # Full export -> load_quantized_model roundtrip with svh + folded_hadamard metadata.
    src = _make_tiny_qwen3(tie_word_embeddings=False, seed=73)
    fold_residual_hadamard(src, seed=3)
    quantize_model(
        src,
        policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8),
        mode="mse",
        lm_head_mode="skip",
        seed=13,
    )
    target_mod = src.model.layers[0].mlp.down_proj
    assert isinstance(target_mod, TrellisLinear)
    svh_layer = torch.linspace(0.7, 1.5, target_mod.out_features, dtype=torch.float32)
    target_mod.register_buffer("svh", svh_layer.clone())

    repo_dir = tmp_path / "qwen3-svh-roundtrip"
    _save_mate_dir(src, repo_dir, bits=3)

    _, extra, model_meta = load_checkpoint(str(repo_dir / "model.mate.safetensors"))
    assert "model.layers.0.mlp.down_proj.svh" in extra
    assert isinstance(model_meta.get("folded_hadamard"), dict)
    assert model_meta["folded_hadamard"].get("r1") is True

    inp = torch.tensor([[1, 9, 27, 81]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits

    loaded, _ = load_quantized_model(repo_dir, device="cpu", dtype=torch.float32)
    loaded_down = loaded.model.layers[0].mlp.down_proj
    assert isinstance(loaded_down, TrellisLinear)
    assert loaded_down.svh is not None
    assert torch.allclose(loaded_down.svh, svh_layer, atol=1e-6)
    assert getattr(loaded, "_mate_folded_hadamard", {}).get("r1") is True

    with torch.no_grad():
        got_logits = loaded(input_ids=inp).logits
    assert float((ref_logits - got_logits).abs().max().item()) < 1e-4


def test_sequential_gptaq_and_qkvz_harmonization() -> None:
    torch.manual_seed(83)
    model = _make_tiny_qwen3(tie_word_embeddings=False, seed=83)
    cal = [
        {"input_ids": torch.tensor([[1, 4, 12, 33, 88]], dtype=torch.long)},
        {"input_ids": torch.tensor([[1, 9, 21, 55, 102]], dtype=torch.long)},
    ]
    report = quantize_model(
        model,
        policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8),
        mode="ldlq",
        calibration_batches=cal,
        lm_head_mode="skip",
        sequential=True,
        gptaq=True,
        seed=17,
    )
    assert report.layers_quantized > 0
    assert all(
        isinstance(m, TrellisLinear)
        for n, m in model.named_modules()
        if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    )
    with torch.no_grad():
        logits = model(input_ids=cal[0]["input_ids"]).logits
    assert logits.shape == (1, 5, 256)
    assert torch.isfinite(logits).all()

    # Verify GDN in_proj_qkvz sub-block scale harmonization identity and RMS equalization.
    w_q = torch.randn(32, 128) * 1.0
    w_k = torch.randn(32, 128) * 1.2
    w_v = torch.randn(32, 128) * 0.8
    w_z = torch.randn(32, 128) * 2.5
    w_fused = torch.cat([w_q, w_k, w_v, w_z], dim=0)
    w_harm, svh = harmonize_in_proj_qkvz_scales(w_fused, (32, 32, 32, 32))
    assert torch.allclose(w_harm * svh.unsqueeze(1), w_fused, atol=1e-5, rtol=1e-5)
    rms_blocks = [
        float(w_harm[i * 32 : (i + 1) * 32].pow(2).mean().sqrt().item()) for i in range(4)
    ]
    assert max(rms_blocks) - min(rms_blocks) < 1e-5
