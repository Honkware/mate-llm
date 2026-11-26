"""Unit tests for HybridFastDecodeRunner (Qwen3.5/3.8 Gated DeltaNet and Gemma 4 Unified)."""
from __future__ import annotations

import pytest
import torch

from mate.hybrid_decode import HybridFastDecodeRunner, is_hybrid_supported_model


def test_hybrid_qwen35_exact_parity() -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    assert is_hybrid_supported_model(model)

    prompt = torch.tensor([[5, 11, 23, 42, 7, 19]])
    with torch.no_grad():
        ref_ids = model.generate(prompt, max_new_tokens=6, do_sample=False)[0, prompt.shape[1] :].tolist()

    runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    got_ids = runner.generate(prompt, max_new_tokens=6)["token_ids"]
    assert got_ids == ref_ids


def test_hybrid_gemma4_exact_parity_past_sliding_window() -> None:
    transformers_g4 = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
    cfg_mod = pytest.importorskip("transformers.models.gemma4_unified.configuration_gemma4_unified")

    torch.manual_seed(0)
    cfg = cfg_mod.Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = transformers_g4.Gemma4UnifiedForCausalLM(cfg).eval()
    assert is_hybrid_supported_model(model)

    prompt = torch.tensor([[5, 11, 23, 42, 7, 19, 31, 55, 61, 3]])
    with torch.no_grad():
        ref_ids = model.generate(prompt, max_new_tokens=6, do_sample=False)[0, prompt.shape[1] :].tolist()

    runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    got_ids = runner.generate(prompt, max_new_tokens=6)["token_ids"]
    assert got_ids == ref_ids
