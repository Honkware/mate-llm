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


def test_hybrid_fused_argmax_preq_returns_scalar_view(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    import mate.hybrid_decode as hd
    from mate.linear import TrellisLinear
    from mate.quantize import quantize_matrix

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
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
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    qm = quantize_matrix(model.lm_head.weight.detach().float(), bits=4, trellis_depth=6, subspace_dim=64)
    model.lm_head = TrellisLinear(qm)

    runner = HybridFastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )
    runner._exec_schedule = []
    runner._use_cuda_fusions = True
    monkeypatch.setattr(runner._lm_head, "uses_dp4a_i8", lambda _dtype: True)
    monkeypatch.setattr(hd.cuda_ext, "has_trellis_gemv_v3_i8_argmax_preq", lambda: True)
    monkeypatch.setattr(
        hd.cuda_ext,
        "residual_rmsnorm_fwht_i8",
        lambda x, *_a, **_kw: (
            torch.zeros((1, runner._lm_head.padded_in), dtype=torch.int8),
            torch.ones((1, 1), dtype=torch.float32),
            x,
        ),
    )

    def _fake_argmax(*_args, next_token_out=None, **_kwargs):
        out = next_token_out if next_token_out is not None else torch.zeros((1,), dtype=torch.long)
        out.fill_(42)
        return out

    monkeypatch.setattr(hd.cuda_ext, "trellis_gemv_v3_i8_argmax_preq", _fake_argmax)

    next_out = torch.zeros((1,), dtype=torch.long)
    tok_id = torch.tensor([[7]], dtype=torch.long)
    pos_t = torch.tensor([0], dtype=torch.long)
    seq_t = torch.tensor([1], dtype=torch.long)
    logits, next_tok = runner._decode_step_m1_body(
        tok_id,
        pos_t,
        seq_t,
        greedy_argmax_only=True,
        next_token_out=next_out,
    )
    assert logits is None
    assert next_tok.shape == ()
    assert int(next_tok.item()) == 42
    assert next_tok.data_ptr() == next_out.data_ptr()

    dst_1d = torch.empty((1,), dtype=torch.long)
    dst_1d.copy_(next_tok)
    assert int(dst_1d.item()) == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_qwen35_cuda_graph_greedy_argmax_preq() -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    from mate.linear import TrellisLinear
    from mate.quantize import quantize_matrix

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    qm = quantize_matrix(model.lm_head.weight.detach().float(), bits=4, trellis_depth=6, subspace_dim=64)
    model.lm_head = TrellisLinear(qm)
    model = model.to(device="cuda", dtype=torch.float16)

    prompt = torch.tensor([[5, 11, 23, 42]], device="cuda")
    ref_runner = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )
    graph_runner = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=True,
        use_screened_head=False,
    )
    ref_ids = ref_runner.generate(prompt, max_new_tokens=6, temperature=0.0)["token_ids"]
    got_ids = graph_runner.generate(prompt, max_new_tokens=6, temperature=0.0)["token_ids"]
    assert got_ids == ref_ids

