"""Tests for mate.fast_decode (FastDecodeRunner, StaticFP16KVCache, StaticE8KVCache)."""
from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from mate.double_hadamard import DoubleHadamardTrellisLinear
from mate.fast_decode import (
    FastDecodeRunner,
    StaticE8KVCache,
    StaticFP16KVCache,
    is_supported_model,
)
from mate.hf import quantize_model
from mate.hf_cache import IsoQuantHFCache
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy


class _SimpleTokenizer:
    """Minimal deterministic tokenizer for unit tests without external downloads."""

    def __init__(self, vocab_size: int = 256, eos_token_id: int | None = None) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [ord(ch) % self.vocab_size for ch in text]
        if not ids:
            ids = [1]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return "".join(chr(32 + (int(t) % 95)) for t in token_ids)


def _make_qwen3(
    seed: int = 11,
    num_layers: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 128,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    # Give q_norm and k_norm non-unit weights so any omission/ordering bug fails loudly.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.q_norm.weight))
            layer.self_attn.k_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.k_norm.weight))
    return model


def _make_llama(
    seed: int = 19,
    num_layers: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    vocab_size: int = 128,
) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(cfg).eval()


def _quantize_3bit(model: nn.Module) -> nn.Module:
    q_model = copy.deepcopy(model)
    policy = RoleQuantPolicy(dense_bits=3, trellis_depth=10)
    quantize_model(q_model, policy=policy, mode="mse", seed=7)
    return q_model.eval()


def _hf_prefill_and_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    n_steps: int,
    cache=None,
) -> tuple[list[torch.Tensor], list[int]]:
    """Run unmodified Hugging Face forward prefill + greedy decode steps."""
    import inspect

    sig_params = inspect.signature(model.forward).parameters
    cache_kw = "past_key_values" if "past_key_values" in sig_params else "cache"

    def _extract_past(out):
        if getattr(out, "past_key_values", None) is not None:
            return out.past_key_values
        if getattr(out, "cache", None) is not None:
            return out.cache
        return None

    logits_list: list[torch.Tensor] = []
    tokens: list[int] = []
    with torch.no_grad():
        if cache is not None:
            out = model(input_ids=prompt_ids, **{cache_kw: cache}, use_cache=True)
            past = cache
        else:
            out = model(input_ids=prompt_ids, use_cache=True)
            past = _extract_past(out)
        step_logits = out.logits[:, -1, :].detach().clone()
        logits_list.append(step_logits)
        next_tok = int(torch.argmax(step_logits[0]).item())
        tokens.append(next_tok)

        for _ in range(n_steps - 1):
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=prompt_ids.device)
            out = model(input_ids=tok_t, **{cache_kw: past}, use_cache=True)
            past = cache if cache is not None else _extract_past(out)
            step_logits = out.logits[:, -1, :].detach().clone()
            logits_list.append(step_logits)
            next_tok = int(torch.argmax(step_logits[0]).item())
            tokens.append(next_tok)
    return logits_list, tokens


def _runner_prefill_and_decode(
    runner: FastDecodeRunner,
    prompt_ids: torch.Tensor,
    n_steps: int,
) -> tuple[list[torch.Tensor], list[int]]:
    logits_list: list[torch.Tensor] = []
    tokens: list[int] = []
    p_len = int(prompt_ids.shape[1])

    step_logits = runner.prefill(prompt_ids).detach().clone()
    logits_list.append(step_logits)
    next_tok = int(torch.argmax(step_logits[0]).item())
    tokens.append(next_tok)

    for step in range(n_steps - 1):
        step_logits, next_tok_t = runner.decode_step_m1(next_tok, pos=p_len + step)
        logits_list.append(step_logits.detach().clone())
        next_tok = int(next_tok_t.item())
        tokens.append(next_tok)
    return logits_list, tokens


# Architecture detection and compatibility tests


def test_is_supported_model_architectures() -> None:
    assert is_supported_model(_make_qwen3())
    assert is_supported_model(_make_llama())
    assert is_supported_model(
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
    )
    assert is_supported_model(
        MistralForCausalLM(
            MistralConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
        )
    )
    assert is_supported_model(
        Gemma2ForCausalLM(
            Gemma2Config(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
        )
    )
    assert is_supported_model(
        Gemma3ForCausalLM(
            Gemma3TextConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
        )
    )

    assert not is_supported_model(None)
    assert not is_supported_model(nn.Linear(16, 16))

    class _DummyBad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.lm_head = nn.Linear(16, 16)

    assert not is_supported_model(_DummyBad())


# 1. Exact numerical parity: FastDecodeRunner(kv_mode="fp16") vs HF


@pytest.mark.parametrize("arch", ["qwen3", "llama"])
@pytest.mark.parametrize("quantized", [False, True])
def test_fp16_parity_vs_hf_dense_and_quantized(arch: str, quantized: bool) -> None:
    model = _make_qwen3(seed=101) if arch == "qwen3" else _make_llama(seed=202)
    if quantized:
        model = _quantize_3bit(model)
        assert any(isinstance(m, TrellisLinear) for m in model.modules())

    prompt_ids = torch.tensor([[3, 17, 42, 8, 91, 5, 12]], dtype=torch.long)
    n_steps = 8

    hf_logits, hf_tokens = _hf_prefill_and_decode(model, prompt_ids, n_steps=n_steps)

    runner = FastDecodeRunner(
        model,
        tokenizer=_SimpleTokenizer(vocab_size=128),
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
    )
    fast_logits, fast_tokens = _runner_prefill_and_decode(runner, prompt_ids, n_steps=n_steps)

    max_diff = max((a - b).abs().max().item() for a, b in zip(hf_logits, fast_logits))
    assert max_diff < 1e-4, f"{arch} quantized={quantized}: max_logit_diff={max_diff:.3e}"
    assert fast_tokens == hf_tokens


def test_fp16_parity_gemma2_and_gemma3() -> None:
    torch.manual_seed(33)
    g2 = Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=4,
        )
    ).eval()
    prompt_ids = torch.tensor([[2, 9, 14, 27, 5, 31]], dtype=torch.long)
    hf_logits, hf_tokens = _hf_prefill_and_decode(g2, prompt_ids, n_steps=6)
    runner = FastDecodeRunner(g2, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    fast_logits, fast_tokens = _runner_prefill_and_decode(runner, prompt_ids, n_steps=6)
    max_diff = max((a - b).abs().max().item() for a, b in zip(hf_logits, fast_logits))
    assert max_diff < 1e-4, f"Gemma2 max_logit_diff={max_diff:.3e}"
    assert fast_tokens == hf_tokens

    torch.manual_seed(44)
    g3 = Gemma3ForCausalLM(
        Gemma3TextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=4,
        )
    ).eval()
    hf_logits3, hf_tokens3 = _hf_prefill_and_decode(g3, prompt_ids, n_steps=6)
    runner3 = FastDecodeRunner(g3, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    fast_logits3, fast_tokens3 = _runner_prefill_and_decode(runner3, prompt_ids, n_steps=6)
    max_diff3 = max((a - b).abs().max().item() for a, b in zip(hf_logits3, fast_logits3))
    assert max_diff3 < 1e-4, f"Gemma3 max_logit_diff={max_diff3:.3e}"
    assert fast_tokens3 == hf_tokens3


def test_double_hadamard_projection_parity() -> None:
    model = _make_qwen3(seed=77)
    layer0 = model.model.layers[0]
    layer0.self_attn.q_proj = DoubleHadamardTrellisLinear.from_linear(
        layer0.self_attn.q_proj, bits=3, trellis_depth=10, seed=5
    )
    layer0.mlp.down_proj = DoubleHadamardTrellisLinear.from_linear(
        layer0.mlp.down_proj, bits=3, trellis_depth=10, seed=6
    )
    prompt_ids = torch.tensor([[4, 15, 29, 3, 61]], dtype=torch.long)
    hf_logits, hf_tokens = _hf_prefill_and_decode(model, prompt_ids, n_steps=5)
    runner = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    fast_logits, fast_tokens = _runner_prefill_and_decode(runner, prompt_ids, n_steps=5)
    max_diff = max((a - b).abs().max().item() for a, b in zip(hf_logits, fast_logits))
    assert max_diff < 1e-4, f"DoubleHadamard max_logit_diff={max_diff:.3e}"
    assert fast_tokens == hf_tokens


# 2. Exact numerical parity: FastDecodeRunner(kv_mode="e8") vs IsoQuantHFCache


def test_e8_parity_vs_isoquant_hf_cache_and_compression() -> None:
    model = _make_qwen3(
        seed=55,
        num_layers=2,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=128,
    )
    prompt_ids = torch.tensor(
        [[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61]],
        dtype=torch.long,
    )
    n_steps = 10

    hf_cache = IsoQuantHFCache(
        max_seq_len=64,
        seed=13,
        backend="e8",
        e8_rate="3.375",
        zero_copy_decode=False,
    )
    hf_logits, hf_tokens = _hf_prefill_and_decode(
        model, prompt_ids, n_steps=n_steps, cache=hf_cache
    )

    runner = FastDecodeRunner(
        model,
        tokenizer=_SimpleTokenizer(vocab_size=128),
        max_seq_len=64,
        kv_mode="e8",
        e8_rate="3.375",
        use_cuda_graph=False,
        seed=13,
    )
    fast_logits, fast_tokens = _runner_prefill_and_decode(runner, prompt_ids, n_steps=n_steps)

    max_diff = max((a - b).abs().max().item() for a, b in zip(hf_logits, fast_logits))
    assert max_diff < 1e-3, f"E8 max_logit_diff={max_diff:.3e}"
    assert fast_tokens == hf_tokens

    stats = runner.kv_cache.memory_stats()
    assert stats["fp16_bytes"] > 0
    assert stats["compressed_bytes"] > 0
    assert stats["compression_ratio"] > 2.5, f"expected >2.5x compression, got {stats}"
    assert stats["seq_len"] == prompt_ids.shape[1] + n_steps - 1


def test_e8_asymmetric_and_2bit_rates() -> None:
    model = _make_llama(seed=66)
    prompt_ids = torch.tensor([[2, 4, 6, 8, 10, 12]], dtype=torch.long)

    runner_asym = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="e8",
        e8_rate="3.375",
        e8_rate_k="4.0",
        e8_rate_v="2.375",
        use_cuda_graph=False,
        seed=3,
    )
    out_asym = runner_asym.generate(prompt_ids, max_new_tokens=6, temperature=0.0)
    assert out_asym["completion_tokens"] == 6
    assert out_asym["kv_compression_ratio"] > 1.0

    runner_2b = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="e8",
        e8_rate="2.0",
        use_cuda_graph=False,
        seed=3,
    )
    assert isinstance(runner_2b.kv_cache, StaticE8KVCache)
    assert runner_2b.kv_cache.betas_k.numel() == 8
    out_2b = runner_2b.generate(prompt_ids, max_new_tokens=6, temperature=0.0)
    assert out_2b["completion_tokens"] == 6


# 3. forward_tokens (M=4 batched verify) parity vs sequential M=1 + crop()


@pytest.mark.parametrize("kv_mode", ["fp16", "e8"])
def test_forward_tokens_m4_parity_and_crop_rollback(kv_mode: str) -> None:
    model = _make_qwen3(seed=88)
    prompt_ids = torch.tensor([[7, 14, 21, 28, 35, 42, 49, 56]], dtype=torch.long)
    verify_seq = [11, 22, 33, 44]
    p_len = int(prompt_ids.shape[1])

    # Sequential M=1 baseline.
    seq_runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode=kv_mode, e8_rate="3.375", use_cuda_graph=False, seed=9
    )
    seq_runner.prefill(prompt_ids)
    seq_logits = []
    for idx, tok in enumerate(verify_seq):
        lg, _ = seq_runner.decode_step_m1(tok, pos=p_len + idx)
        seq_logits.append(lg.detach().clone())
    seq_stack = torch.stack(seq_logits, dim=1)  # [1, 4, V]

    # Batched M=4 forward_tokens.
    batch_runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode=kv_mode, e8_rate="3.375", use_cuda_graph=False, seed=9
    )
    batch_runner.prefill(prompt_ids)
    verify_t = torch.tensor([verify_seq], dtype=torch.long)
    batch_logits = batch_runner.forward_tokens(verify_t, start_pos=p_len)

    max_diff = (seq_stack - batch_logits).abs().max().item()
    assert max_diff < 1e-4, f"kv_mode={kv_mode} M=4 vs M=1 max_diff={max_diff:.3e}"

    # Rollback crop() consistency: crop back to p_len + 2 and continue with 2 new tokens.
    batch_runner.kv_cache.crop(p_len + 2)
    assert batch_runner.kv_cache.seq_len == p_len + 2
    alt_tail = [77, 88]
    rolled_logits = []
    for offset, tok in enumerate(alt_tail):
        lg, _ = batch_runner.decode_step_m1(tok, pos=p_len + 2 + offset)
        rolled_logits.append(lg.detach().clone())

    # Fresh reference that never saw verify_seq[2:].
    ref_runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode=kv_mode, e8_rate="3.375", use_cuda_graph=False, seed=9
    )
    ref_runner.prefill(prompt_ids)
    for offset, tok in enumerate(verify_seq[:2] + alt_tail):
        lg, _ = ref_runner.decode_step_m1(tok, pos=p_len + offset)
        if offset >= 2:
            ref_lg = lg.detach().clone()
            diff = (rolled_logits[offset - 2] - ref_lg).abs().max().item()
            assert diff < 1e-4, f"kv_mode={kv_mode} post-crop diff={diff:.3e}"


# 4. generate(..., speculative="suffix") greedy equivalence vs speculative=None


@pytest.mark.parametrize("kv_mode", ["fp16", "e8"])
def test_generate_suffix_speculative_greedy_equivalence(kv_mode: str) -> None:
    model = _make_qwen3(seed=123, vocab_size=32)
    tokenizer = _SimpleTokenizer(vocab_size=32, eos_token_id=None)

    # First run greedy baseline on a short seed to observe model-preferred tokens,
    # then embed those n-grams repeatedly into a code-like repetitive prompt so
    # SuffixSpeculator definitely proposes multi-token drafts during verification.
    probe = FastDecodeRunner(
        model, tokenizer=tokenizer, max_seq_len=128, kv_mode=kv_mode, use_cuda_graph=False, seed=5
    )
    seed_ids = [1, 2, 3, 4, 5, 6]
    probe_out = probe.generate(seed_ids, max_new_tokens=16, temperature=0.0)
    pattern = seed_ids + probe_out["token_ids"]
    # Repeat pattern to give rich suffix matches for all model-generated continuations.
    prompt_ids = pattern[:10] + pattern + pattern[:8]

    runner_base = FastDecodeRunner(
        model, tokenizer=tokenizer, max_seq_len=128, kv_mode=kv_mode, use_cuda_graph=False, seed=5
    )
    res_base = runner_base.generate(
        prompt_ids, max_new_tokens=20, temperature=0.0, speculative=None
    )

    runner_spec = FastDecodeRunner(
        model, tokenizer=tokenizer, max_seq_len=128, kv_mode=kv_mode, use_cuda_graph=False, seed=5
    )
    res_spec = runner_spec.generate(
        prompt_ids,
        max_new_tokens=20,
        temperature=0.0,
        speculative="suffix",
        max_draft_tokens=6,
    )

    assert res_spec["token_ids"] == res_base["token_ids"]
    assert res_spec["text"] == res_base["text"]
    assert res_spec["completion_tokens"] == 20
    assert res_spec["prompt_tokens"] == len(prompt_ids)
    assert res_spec["speculative_stats"] is not None
    assert res_spec["speculative_stats"]["mode"] == "suffix"
    assert res_spec["speculative_stats"]["drafted_tokens"] > 0
    assert res_spec["speculative_stats"]["verify_steps"] > 0
    assert res_base["speculative_stats"] is None

    # Verify required keys exist on return dict.
    expected_keys = {
        "text",
        "token_ids",
        "prompt_tokens",
        "completion_tokens",
        "elapsed_sec",
        "prefill_ms",
        "decode_ms",
        "tok_per_sec",
        "kv_compression_ratio",
        "cuda_graph_active",
        "speculative_stats",
    }
    assert expected_keys.issubset(res_spec.keys())
    assert expected_keys.issubset(res_base.keys())


def test_generate_multi_request_and_stop_string() -> None:
    model = _make_llama(seed=31, vocab_size=128)
    tok = _SimpleTokenizer(vocab_size=128, eos_token_id=None)
    runner = FastDecodeRunner(
        model, tokenizer=tok, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False
    )

    r1 = runner.generate("hello world", max_new_tokens=10, temperature=0.0)
    r2 = runner.generate("hello world", max_new_tokens=10, temperature=0.0)
    assert r1["token_ids"] == r2["token_ids"]
    assert r1["text"] == r2["text"]

    # Stop sequence clipping.
    assert len(r1["text"]) >= 4
    stop_tok = r1["text"][3:5]
    r_stop = runner.generate("hello world", max_new_tokens=10, temperature=0.0, stop=stop_tok)
    assert r_stop["text"] == r1["text"][: r1["text"].find(stop_tok)]


def test_quantized_qwen3_e8_parity_vs_isoquant_hf_cache() -> None:
    model = _quantize_3bit(
        _make_qwen3(
            seed=99,
            num_layers=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            vocab_size=128,
        )
    )
    assert any(isinstance(m, TrellisLinear) for m in model.modules())
    prompt_ids = torch.tensor([[2, 11, 23, 37, 41, 59, 67, 73]], dtype=torch.long)
    n_steps = 6

    hf_cache = IsoQuantHFCache(
        max_seq_len=64, seed=21, backend="e8", e8_rate="3.375", zero_copy_decode=False
    )
    hf_logits, hf_tokens = _hf_prefill_and_decode(
        model, prompt_ids, n_steps=n_steps, cache=hf_cache
    )
    runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode="e8", e8_rate="3.375", use_cuda_graph=False, seed=21
    )
    fast_logits, fast_tokens = _runner_prefill_and_decode(runner, prompt_ids, n_steps=n_steps)

    max_diff = max((a - b).abs().max().item() for a, b in zip(hf_logits, fast_logits))
    assert max_diff < 1e-3, f"Quantized E8 max_logit_diff={max_diff:.3e}"
    assert fast_tokens == hf_tokens


def test_static_kv_caches_crop_reset_and_sampling_speculative() -> None:
    fp16_cache = StaticFP16KVCache(num_layers=2, n_kv_heads=2, head_dim=16, max_seq_len=32)
    fp16_cache.seq_len = 10
    fp16_cache.crop(-3)
    assert fp16_cache.seq_len == 7
    fp16_cache.crop(4)
    assert fp16_cache.seq_len == 4
    fp16_cache.reset()
    assert fp16_cache.seq_len == 0

    e8_cache = StaticE8KVCache(
        num_layers=2, n_kv_heads=2, head_dim=16, max_seq_len=32, rate="3.375"
    )
    e8_cache.seq_len = 10
    e8_cache._sync_layer_lengths(10)
    e8_cache.crop(-4)
    assert e8_cache.seq_len == 6
    assert all(layer.seq_len == 6 for layer in e8_cache._layers)
    e8_cache.reset()
    assert e8_cache.seq_len == 0
    assert e8_cache.memory_stats()["compression_ratio"] == 0.0

    # Stochastic sampling with suffix speculation runs cleanly and respects token budget.
    torch.manual_seed(7)
    model = _make_qwen3(seed=14, vocab_size=32)
    runner = FastDecodeRunner(
        model,
        tokenizer=_SimpleTokenizer(vocab_size=32),
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
    )
    prompt = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    out = runner.generate(
        prompt, max_new_tokens=12, temperature=0.8, top_p=0.9, speculative="suffix"
    )
    assert out["completion_tokens"] == 12
    assert len(out["token_ids"]) == 12
    assert out["speculative_stats"] is not None


# 5. CUDA Graph capture + replay parity test (CUDA-gated)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["fp16", "e8"])
@pytest.mark.parametrize("quantized", [False, True])
def test_cuda_graph_capture_and_replay_parity(kv_mode: str, quantized: bool) -> None:
    device = torch.device("cuda")
    model = _make_qwen3(seed=211, head_dim=64, hidden_size=128, intermediate_size=256)
    if quantized:
        model = _quantize_3bit(model)
    model = model.to(device=device, dtype=torch.bfloat16)

    prompt_ids = torch.tensor([[3, 9, 15, 21, 27, 33]], dtype=torch.long, device=device)
    n_steps = 10

    eager_runner = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        e8_rate="3.375",
        use_cuda_graph=False,
        seed=17,
    )
    eager_logits, eager_tokens = _runner_prefill_and_decode(eager_runner, prompt_ids, n_steps)

    graph_runner = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        e8_rate="3.375",
        use_cuda_graph=True,
        seed=17,
    )
    graph_logits, graph_tokens = _runner_prefill_and_decode(graph_runner, prompt_ids, n_steps)

    assert graph_runner.cuda_graph_active is True
    max_diff = max((a - b).abs().max().item() for a, b in zip(eager_logits, graph_logits))
    assert max_diff < 1e-4, f"CUDA graph parity kv_mode={kv_mode} diff={max_diff:.3e}"
    assert graph_tokens == eager_tokens

    # Second request reuses captured graph identically without recaching errors.
    res = graph_runner.generate(prompt_ids, max_new_tokens=n_steps, temperature=0.0)
    assert res["cuda_graph_active"] is True
    assert res["token_ids"] == eager_tokens


def test_fast_decode_runner_kvarn_mode_and_fused_projections() -> None:
    model = _quantize_3bit(_make_qwen3(seed=27, head_dim=32, hidden_size=64, intermediate_size=128))
    runner = FastDecodeRunner(
        model,
        tokenizer=_SimpleTokenizer(vocab_size=128),
        max_seq_len=96,
        kv_mode="kvarn",
        kvarn_preset="k4v2",
        kvarn_tile_size=16,
        kvarn_n_sink=4,
        kvarn_bypass_layer0=False,
        use_cuda_graph=False,
    )
    # Quantized Qwen3 layers share sibling signs_in and auto-fuse QKV and Gate+Up.
    assert all(layer.qkv_fused is not None for layer in runner._layers)
    assert all(layer.gate_up_fused is not None for layer in runner._layers)

    prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]], dtype=torch.long)
    out = runner.generate(prompt, max_new_tokens=16, temperature=0.0)
    assert out["completion_tokens"] == 16
    assert runner.kv_mode == "kvarn"
    assert out["decode_tok_per_sec"] > 0.0
    assert out["kv_compression_ratio"] > 1.0

    # Verify crop + reset work cleanly on StaticKVarNKVCache (20 prompt + 15 fed decode tokens = 35).
    assert runner.kv_cache.seq_len == 35
    runner.kv_cache.crop(-4)
    assert runner.kv_cache.seq_len == 31
    runner.kv_cache.reset()
    assert runner.kv_cache.seq_len == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["fp16", "e8", "r4kv"])
@pytest.mark.parametrize("bucket_m", [2, 4, 8])
def test_cuda_graph_bucketed_verify_m_parity(kv_mode: str, bucket_m: int) -> None:
    device = torch.device("cuda")
    model = _quantize_3bit(_make_qwen3(seed=223, head_dim=64, hidden_size=128, intermediate_size=256))
    model = model.to(device=device, dtype=torch.bfloat16)
    prompt_ids = torch.tensor([[3, 9, 15, 21, 27, 33]], dtype=torch.long, device=device)
    draft_ids = torch.tensor([[5, 11, 17, 23, 29, 35, 41, 47][:bucket_m]], dtype=torch.long, device=device)

    eager = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        e8_rate="3.375",
        r4_rate="r4v4",
        use_cuda_graph=False,
        seed=19,
    )
    graph = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        e8_rate="3.375",
        r4_rate="r4v4",
        use_cuda_graph=True,
        seed=19,
    )

    eager.prefill(prompt_ids)
    graph.prefill(prompt_ids)
    pos = int(prompt_ids.shape[1])

    eager_logits = eager.forward_tokens(draft_ids, start_pos=pos)
    graph_logits = graph._forward_verify_bucket(draft_ids[0].tolist(), start_pos=pos)
    assert bucket_m in graph._verify_graphs
    max_diff = (eager_logits.float() - graph_logits.float()).abs().max().item()
    assert max_diff < 8e-2, f"bucket_m={bucket_m} kv_mode={kv_mode} diff={max_diff:.3e}"


def test_static_r4kv_attend_m_graph_multitoken() -> None:
    from mate.static_kv import StaticR4KVCache

    torch.manual_seed(31)
    cache = StaticR4KVCache(num_layers=1, n_kv_heads=2, head_dim=64, max_seq_len=32, rate="r4v4")
    k_pref = torch.randn((1, 2, 6, 64), dtype=torch.float32) * 0.2
    v_pref = torch.randn((1, 2, 6, 64), dtype=torch.float32) * 0.2
    cache.write_range(0, k_pref, v_pref, start_pos=0)

    k_m = torch.randn((1, 2, 4, 64), dtype=torch.float32) * 0.2
    v_m = torch.randn((1, 2, 4, 64), dtype=torch.float32) * 0.2
    q_m = torch.randn((1, 4, 4, 64), dtype=torch.float32) * 0.2
    pos_t = torch.tensor([6], dtype=torch.long)
    seq_len_t = torch.tensor([10], dtype=torch.long)
    cache.write_m_graph(0, k_m, v_m, pos_t)

    out_graph = cache.attend_m_graph(0, q_m, pos_t, seq_len_t, scaling=64 ** -0.5)
    out_ref = cache.attend_range(0, q_m, start_pos=6, scaling=64 ** -0.5)
    assert out_graph.shape == (1, 4, 4, 64)
    assert (out_graph - out_ref).abs().max().item() < 1e-4


def test_set_tap_layers_exact_post_layer_tensors_cpu() -> None:
    model = _make_qwen3(seed=307, num_layers=4, hidden_size=64, intermediate_size=128)
    prompt_ids = torch.tensor([[3, 11, 25, 42, 7]], dtype=torch.long)
    verify_ids = torch.tensor([[9, 17, 31, 53]], dtype=torch.long)
    full_ids = torch.cat([prompt_ids, verify_ids], dim=1)
    p_len = int(prompt_ids.shape[1])

    with torch.no_grad():
        hf_prefill = model(input_ids=prompt_ids, output_hidden_states=True, use_cache=False)
        hf_full = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)

    runner = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    # Normalization, deduplication, sorting, and range validation.
    runner.set_tap_layers((2, -4, 0))
    assert runner._custom_tap_layers == (0, 2)
    assert runner._resolve_tap_layers() == {0, 2}
    with pytest.raises(ValueError):
        runner.set_tap_layers((4,))
    with pytest.raises(ValueError):
        runner.set_tap_layers((-5,))

    runner.prefill(prompt_ids, capture_hidden=True)
    assert runner._last_layer_taps is not None
    assert len(runner._last_layer_taps) == 2
    for tap_t, hf_idx in zip(runner._last_layer_taps, (1, 3)):
        ref = hf_prefill.hidden_states[hf_idx]
        assert tap_t.shape == (1, p_len, 64)
        diff = (tap_t - ref).abs().max().item()
        assert diff < 1e-4, f"prefill tap hf_idx={hf_idx} diff={diff:.3e}"

    runner._forward_range(verify_ids, start_pos=p_len, last_only=False, capture_hidden=True)
    assert runner._last_layer_taps is not None
    assert len(runner._last_layer_taps) == 2
    for tap_t, hf_idx in zip(runner._last_layer_taps, (1, 3)):
        ref = hf_full.hidden_states[hf_idx][:, p_len:, :]
        assert tap_t.shape == (1, 4, 64)
        diff = (tap_t - ref).abs().max().item()
        assert diff < 1e-4, f"forward_range tap hf_idx={hf_idx} diff={diff:.3e}"

    # Verify M=1 decode_step_m1 populates identical post-layer taps in eager mode.
    runner.prefill(prompt_ids, capture_hidden=False)
    runner.decode_step_m1(int(verify_ids[0, 0].item()), pos=p_len)
    assert runner._last_layer_taps is not None
    assert len(runner._last_layer_taps) == 2
    for tap_t, hf_idx in zip(runner._last_layer_taps, (1, 3)):
        ref = hf_full.hidden_states[hf_idx][:, p_len : p_len + 1, :]
        diff = (tap_t - ref).abs().max().item()
        assert diff < 1e-4, f"decode_step_m1 tap hf_idx={hf_idx} diff={diff:.3e}"

    # Changing tap layers invalidates captured graph state.
    runner._graph_captured = True
    runner._verify_graphs[4] = object()
    runner._verify_tree_graphs[4] = object()
    runner.set_tap_layers((0, 2))
    assert runner._graph_captured is True
    assert 4 in runner._verify_graphs
    runner.set_tap_layers((1, 3))
    assert runner._graph_captured is False
    assert runner._verify_graphs == {}
    assert runner._verify_tree_graphs == {}


def test_runner_properties_and_draft_model_loader_hook() -> None:
    import mate.fast_decode as fd

    model = _make_qwen3(seed=311, num_layers=4, hidden_size=64, intermediate_size=128, vocab_size=96)
    prompt = [3, 7, 11, 15, 19]

    class _DummyRoutedSpec:
        needs_hidden_states = True
        target_layer_ids = (0, 2)

        def __init__(self) -> None:
            self.observed_calls: list[dict[str, object]] = []
            self.propose_calls = 0

        def reset(self) -> None:
            self.observed_calls.clear()

        def observe_tokens(
            self,
            token_ids,
            hidden=None,
            target_features=None,
            target_visits=None,
        ) -> None:
            self.observed_calls.append(
                {
                    "tokens": list(token_ids),
                    "hidden": hidden,
                    "target_features": target_features,
                    "target_visits": target_visits,
                }
            )

        def propose_route(self, last_token: int, max_k: int, temperature: float = 0.0, top_p: float = 1.0):
            del last_token, max_k, temperature, top_p
            self.propose_calls += 1

            class _Prop:
                draft_tokens: list[int] = []
                tree = None

            return _Prop()

        def verify_and_update(self, *args, **kwargs):
            raise AssertionError("not called when draft_tokens is empty")

    prev_loader = fd._DRAFT_MODEL_LOADER
    loader_calls: list[tuple[object, object, int | None]] = []

    def _fake_loader(spec, runner_obj, draft_bits=None):
        loader_calls.append((spec, runner_obj, draft_bits))
        return _DummyRoutedSpec()

    try:
        # Lazy load path: loader registered after runner construction.
        fd.register_draft_model_loader(None)
        runner = FastDecodeRunner(
            model,
            tokenizer=_SimpleTokenizer(vocab_size=96),
            max_seq_len=64,
            kv_mode="fp16",
            use_cuda_graph=False,
            draft_model="fake/dflash",
            draft_bits=4,
        )
        assert runner.embed_tokens_module is model.model.embed_tokens
        assert runner.lm_head_module is model.lm_head
        assert runner.final_norm_module is model.model.norm
        assert runner.hidden_size == 64
        assert runner.vocab_size == 96
        assert runner._default_draft_router is None

        # speculative=None stays strictly M=1 baseline even after loader is registered.
        fd.register_draft_model_loader(_fake_loader)
        out_base = runner.generate(prompt, max_new_tokens=6, temperature=0.0, speculative=None)
        assert out_base["speculative_stats"] is None
        assert loader_calls == []

        # speculative="auto" resolves lazily, sets tap layers, and feeds prefill hidden taps.
        out_auto = runner.generate(prompt, max_new_tokens=6, temperature=0.0, speculative="auto")
        assert len(loader_calls) == 1
        assert loader_calls[0] == ("fake/dflash", runner, 4)
        assert runner._default_draft_router is not None
        assert runner._custom_tap_layers == (0, 2)
        assert out_auto["token_ids"] == out_base["token_ids"]
        assert out_auto["speculative_stats"] is not None
        assert runner._default_draft_router.propose_calls > 0
        first_obs = runner._default_draft_router.observed_calls[0]
        assert first_obs["hidden"] is not None
        assert isinstance(first_obs["target_features"], tuple)
        assert len(first_obs["target_features"]) == 2

        # Eager load path: loader already registered at __init__ time.
        runner2 = FastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="fp16",
            use_cuda_graph=False,
            draft_model="fake/eagle3",
            draft_bits=3,
        )
        assert len(loader_calls) == 2
        assert loader_calls[1] == ("fake/eagle3", runner2, 3)
        assert runner2._default_draft_router is not None
    finally:
        fd.register_draft_model_loader(prev_loader)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["fp16", "r4kv"])
def test_cuda_graph_verify_bucket_tap_layers_parity(kv_mode: str) -> None:
    device = torch.device("cuda")
    model = _quantize_3bit(
        _make_qwen3(
            seed=313,
            num_layers=4,
            head_dim=64,
            hidden_size=128,
            intermediate_size=256,
        )
    )
    model = model.to(device=device, dtype=torch.bfloat16)
    prompt_ids = torch.tensor([[3, 9, 15, 21, 27, 33]], dtype=torch.long, device=device)
    draft_ids = torch.tensor([[5, 11, 17, 23]], dtype=torch.long, device=device)
    pos = int(prompt_ids.shape[1])

    eager = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        r4_rate="r4v4",
        use_cuda_graph=False,
        seed=23,
    )
    graph = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode=kv_mode,
        r4_rate="r4v4",
        use_cuda_graph=True,
        seed=23,
    )
    assert all(layer.gate_up_fused is not None for layer in graph._layers)

    eager.set_tap_layers((0, 2))
    graph.set_tap_layers((0, 2))

    eager.prefill(prompt_ids, capture_hidden=True)
    graph.prefill(prompt_ids, capture_hidden=True)

    eager._forward_range(draft_ids, start_pos=pos, last_only=False, capture_hidden=True)
    eager_taps = eager._last_layer_taps
    assert eager_taps is not None and len(eager_taps) == 2

    graph._forward_verify_bucket(draft_ids[0].tolist(), start_pos=pos, capture_hidden=True)
    assert 4 in graph._verify_graphs
    assert 4 in graph._verify_tap_bufs
    graph_taps = graph._last_layer_taps
    assert graph_taps is not None and len(graph_taps) == 2

    for lid, e_t, g_t in zip((0, 2), eager_taps, graph_taps):
        assert g_t.shape == (1, 4, 128)
        diff = (e_t.float() - g_t.float()).abs().max().item()
        assert diff < 2e-2, f"kv_mode={kv_mode} layer={lid} tap diff={diff:.3e}"

    # Verify verify_tokens(..., capture_hidden=True) routes directly through the CUDA graph.
    graph.crop(pos)
    graph.verify_tokens(draft_ids, start_pos=pos, capture_hidden=True)
    assert graph._last_layer_taps is not None
    for lid, e_t, g_t in zip((0, 2), eager_taps, graph._last_layer_taps):
        diff = (e_t.float() - g_t.float()).abs().max().item()
        assert diff < 2e-2, f"verify_tokens kv_mode={kv_mode} layer={lid} tap diff={diff:.3e}"

    # Changing tap layers clears and re-captures verify graphs cleanly.
    graph.set_tap_layers((1, 3))
    assert 4 not in graph._verify_graphs
    graph.crop(pos)
    eager.set_tap_layers((1, 3))
    eager.crop(pos)
    eager._forward_range(draft_ids, start_pos=pos, last_only=False, capture_hidden=True)
    graph.verify_tokens(draft_ids, start_pos=pos, capture_hidden=True)
    assert 4 in graph._verify_graphs
    assert eager._last_layer_taps is not None and graph._last_layer_taps is not None
    for lid, e_t, g_t in zip((1, 3), eager._last_layer_taps, graph._last_layer_taps):
        diff = (e_t.float() - g_t.float()).abs().max().item()
        assert diff < 2e-2, f"re-captured kv_mode={kv_mode} layer={lid} tap diff={diff:.3e}"


def test_prefill_full_sequence_layer_taps_unchunked_and_chunked() -> None:
    from mate.hybrid_decode import HybridFastDecodeRunner

    model = _make_qwen3(seed=409, num_layers=4, hidden_size=64, intermediate_size=128)
    prompt_ids = torch.tensor([[3, 11, 25, 42, 7, 19, 31, 5, 48, 13, 27, 9]], dtype=torch.long)
    p_len = int(prompt_ids.shape[1])
    assert p_len == 12

    with torch.no_grad():
        hf_out = model(input_ids=prompt_ids, output_hidden_states=True, use_cache=False)
        ref_last_normed = hf_out.hidden_states[-1]
        ref_logits = hf_out.logits[:, -1, :]

    tap_layers = (0, 1, 2)
    hf_indices = (1, 2, 3)

    fast_runner = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    fast_runner.set_tap_layers(tap_layers)
    for chunk_size in (512, 5):
        logits = fast_runner.prefill(prompt_ids, chunk_size=chunk_size, capture_hidden=True)
        assert (logits - ref_logits).abs().max().item() < 1e-4
        assert fast_runner._last_hidden_tap is not None
        assert fast_runner._last_hidden_tap.shape == (1, p_len, 64)
        assert (fast_runner._last_hidden_tap - ref_last_normed).abs().max().item() < 1e-4
        assert fast_runner._last_layer_taps is not None
        assert len(fast_runner._last_layer_taps) == len(tap_layers)
        for tap_t, hf_idx in zip(fast_runner._last_layer_taps, hf_indices):
            assert tap_t.shape == (1, p_len, 64)
            diff = (tap_t - hf_out.hidden_states[hf_idx]).abs().max().item()
            assert diff < 1e-4, f"fast chunk={chunk_size} hf_idx={hf_idx} diff={diff:.3e}"

    hybrid_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    hybrid_runner.set_tap_layers(tap_layers)
    for chunk_size in (512, 5):
        logits = hybrid_runner.prefill(prompt_ids, chunk_size=chunk_size, capture_hidden=True)
        assert (logits - ref_logits).abs().max().item() < 1e-4
        assert hybrid_runner._last_hidden_tap is not None
        assert hybrid_runner._last_hidden_tap.shape == (1, p_len, 64)
        assert (hybrid_runner._last_hidden_tap - ref_last_normed).abs().max().item() < 1e-4
        assert hybrid_runner._last_layer_taps is not None
        assert len(hybrid_runner._last_layer_taps) == len(tap_layers)
        for tap_t, hf_idx in zip(hybrid_runner._last_layer_taps, hf_indices):
            assert tap_t.shape == (1, p_len, 64)
            diff = (tap_t - hf_out.hidden_states[hf_idx]).abs().max().item()
            assert diff < 1e-4, f"hybrid chunk={chunk_size} hf_idx={hf_idx} diff={diff:.3e}"


def test_generate_max_draft_tokens_auto_expands_for_routed_drafter() -> None:
    model = _make_qwen3(seed=419, num_layers=4, hidden_size=64, intermediate_size=128, vocab_size=96)
    prompt = [3, 7, 11, 15, 19, 23, 27, 31]

    class _Cfg:
        def __init__(self, max_verify_len: int) -> None:
            self.max_verify_len = max_verify_len

    class _RecordingRoutedSpec:
        needs_hidden_states = True
        target_layer_ids = (0, 2)

        def __init__(self, max_verify_len: int | None) -> None:
            self.config = _Cfg(max_verify_len) if max_verify_len is not None else None
            self.seen_max_k: list[int] = []
            self.prefill_tap_shapes: list[tuple[int, ...]] = []

        def reset(self) -> None:
            self.seen_max_k.clear()
            self.prefill_tap_shapes.clear()

        def observe_tokens(
            self,
            token_ids,
            hidden=None,
            target_features=None,
            target_visits=None,
        ) -> None:
            del token_ids, hidden, target_visits
            if not self.prefill_tap_shapes and target_features is not None:
                self.prefill_tap_shapes = [tuple(int(d) for d in t.shape) for t in target_features]

        def propose_route(self, last_token: int, max_k: int, temperature: float = 0.0, top_p: float = 1.0):
            del last_token, temperature, top_p
            self.seen_max_k.append(int(max_k))

            class _Prop:
                draft_tokens: list[int] = []
                tree = None

            return _Prop()

        def verify_and_update(self, *args, **kwargs):
            raise AssertionError("not called when draft_tokens is empty")

    runner = FastDecodeRunner(model, max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)

    # DFlash-b16 router (max_verify_len=16) auto-expands to max_k=15 when max_draft_tokens is None.
    spec_b16 = _RecordingRoutedSpec(max_verify_len=16)
    runner.generate(prompt, max_new_tokens=24, temperature=0.0, speculative=spec_b16)
    assert spec_b16.seen_max_k[0] == 15
    assert spec_b16.prefill_tap_shapes == [(1, len(prompt), 64), (1, len(prompt), 64)]

    # 8-width router (max_verify_len=8) auto-expands to max_k=7.
    spec_b8 = _RecordingRoutedSpec(max_verify_len=8)
    runner.generate(prompt, max_new_tokens=24, temperature=0.0, speculative=spec_b8)
    assert spec_b8.seen_max_k[0] == 7

    # Router without config.max_verify_len falls back to 6.
    spec_none = _RecordingRoutedSpec(max_verify_len=None)
    runner.generate(prompt, max_new_tokens=24, temperature=0.0, speculative=spec_none)
    assert spec_none.seen_max_k[0] == 6

    # Explicit max_draft_tokens overrides auto-expansion.
    spec_override = _RecordingRoutedSpec(max_verify_len=16)
    runner.generate(
        prompt, max_new_tokens=24, temperature=0.0, speculative=spec_override, max_draft_tokens=4
    )
    assert spec_override.seen_max_k[0] == 4


def test_verify_stochastic_prefix_parity() -> None:
    from mate.fast_decode import _verify_stochastic_prefix

    torch.manual_seed(77)
    vocab = 32
    k = 4

    # All-accepted: target puts 100% probability mass on the draft tokens.
    logits_all = torch.full((k + 1, vocab), -100.0)
    draft = torch.tensor([3, 11, 7, 19], dtype=torch.long)
    for i, tok in enumerate(draft.tolist()):
        logits_all[i, tok] = 20.0
    logits_all[k, 25] = 20.0
    n_acc, bonus = _verify_stochastic_prefix(logits_all, draft, temperature=0.7, top_p=0.9)
    assert int(n_acc.item()) == k
    assert int(bonus.item()) == 25

    # Reject at position 1 with residual mass on token 29 only.
    logits_rej = torch.full((k + 1, vocab), -100.0)
    logits_rej[0, draft[0]] = 20.0
    logits_rej[1, 29] = 20.0
    logits_rej[2:, 5] = 20.0
    n_acc2, bonus2 = _verify_stochastic_prefix(logits_rej, draft, temperature=0.8, top_p=0.95)
    assert int(n_acc2.item()) == 1
    assert int(bonus2.item()) == 29

    # Empty draft (k=0) samples from position 0 cleanly.
    n_acc0, bonus0 = _verify_stochastic_prefix(
        logits_all[:1], torch.empty((0,), dtype=torch.long), temperature=1.0, top_p=1.0
    )
    assert int(n_acc0.item()) == 0
    assert int(bonus0.item()) == int(draft[0].item())


def test_decode_batch_ragged_paged_r4kv_hoisted_parity() -> None:
    model = _make_qwen3(seed=523, num_layers=3, hidden_size=64, intermediate_size=128, vocab_size=96)
    runner_paged = FastDecodeRunner(model, max_seq_len=64, kv_mode="r4", use_cuda_graph=False)
    runner_fp16 = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    # Prefill 3 sequences of different lengths in a single ragged batch, then run 3 M=1 batched steps.
    prefill_toks = [[4, 9, 12], [7, 15], [2, 8, 13, 21]]
    out_p = runner_paged.decode_batch_ragged([0, 1, 2], prefill_toks, use_paged_r4kv=True)
    out_f = runner_fp16.decode_batch_ragged([0, 1, 2], prefill_toks, use_paged_r4kv=False)
    assert len(out_p) == 3 and len(out_f) == 3

    for step in range(3):
        step_toks = [[10 + step], [20 + step], [30 + step]]
        logits_p = runner_paged.decode_batch_ragged([0, 1, 2], step_toks, use_paged_r4kv=True)
        logits_f = runner_fp16.decode_batch_ragged([0, 1, 2], step_toks, use_paged_r4kv=False)
        for sid in range(3):
            assert logits_p[sid].shape == (1, 96)
            cos = torch.nn.functional.cosine_similarity(
                logits_p[sid].float().reshape(-1),
                logits_f[sid].float().reshape(-1),
                dim=0,
            ).item()
            assert cos > 0.99, f"step={step} sid={sid} cos={cos:.5f}"


def test_decode_batch_ragged_logit_modes_and_fused_storage_reuse() -> None:
    from mate import quantize_model
    from mate.fused_proj import FusedTrellisProjection

    model = _make_qwen3(seed=613, num_layers=2, hidden_size=64, intermediate_size=128, vocab_size=96)
    runner_full = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    runner_sel = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    # Track exact row count reaching lm_head during selective ragged prefill.
    lm_rows_seen: list[int] = []
    orig_lm = runner_sel._lm_head

    def _counting_lm_head(x: torch.Tensor) -> torch.Tensor:
        lm_rows_seen.append(int(x.shape[1]))
        return orig_lm(x)

    runner_sel._lm_head = _counting_lm_head  # type: ignore[assignment]

    chunk0 = [[4, 9, 12, 18], [7, 15, 22], [2, 8, 13]]
    ref0 = runner_full.decode_batch_ragged([0, 1, 2], chunk0, use_paged_r4kv=False)
    skip0 = runner_sel.decode_batch_ragged(
        [0, 1, 2], chunk0, use_paged_r4kv=False, skip_lm_head=True
    )
    assert lm_rows_seen == []
    assert all(t.shape == (0, 96) for t in skip0)

    # Mixed modes: slot 0 -> none (3 toks), slot 1 -> last (4 toks), slot 2 -> all (2 toks).
    chunk1 = [[5, 6, 11], [1, 3, 14, 19], [10, 20]]
    ref1 = runner_full.decode_batch_ragged([0, 1, 2], chunk1, use_paged_r4kv=False)
    sel1 = runner_sel.decode_batch_ragged(
        [0, 1, 2],
        chunk1,
        use_paged_r4kv=False,
        logit_modes=["none", "last", "all"],
    )
    assert lm_rows_seen == [3]  # 0 + 1 + 2 rows projected instead of 9
    assert sel1[0].shape == (0, 96)
    assert sel1[1].shape == (1, 96)
    assert sel1[2].shape == (2, 96)
    assert torch.allclose(sel1[1], ref1[1][-1:], atol=1e-5, rtol=1e-5)
    assert torch.allclose(sel1[2], ref1[2], atol=1e-5, rtol=1e-5)

    # last_token_only returns terminal logit per slot matching full forward.
    chunk2 = [[31, 32], [33, 34], [35, 36]]
    ref2 = runner_full.decode_batch_ragged([0, 1, 2], chunk2, use_paged_r4kv=False)
    last2 = runner_sel.decode_batch_ragged(
        [0, 1, 2], chunk2, use_paged_r4kv=False, last_token_only=True
    )
    assert lm_rows_seen == [3, 3]
    for i in range(3):
        assert last2[i].shape == (1, 96)
        assert torch.allclose(last2[i], ref2[i][-1:], atol=1e-5, rtol=1e-5)

    # Repeated FusedTrellisProjection.from_trellis_linears reuses contiguous backing storage.
    q_model = _make_qwen3(seed=619, num_layers=1, hidden_size=64, intermediate_size=128, vocab_size=96)
    quantize_model(q_model, policy=RoleQuantPolicy(dense_bits=4, trellis_depth=8), mode="mse", seed=7)
    attn = q_model.model.layers[0].self_attn
    sibs = (attn.q_proj, attn.k_proj, attn.v_proj)
    assert FusedTrellisProjection.can_fuse(sibs, require_shared_signs=True)
    f1 = FusedTrellisProjection.from_trellis_linears(sibs)
    f2 = FusedTrellisProjection.from_trellis_linears(sibs)
    assert f1.fused_linear is not None and f2.fused_linear is not None
    assert f2.fused_linear.packed.data_ptr() == f1.fused_linear.packed.data_ptr()
    assert f2.fused_linear.tile_scales.data_ptr() == f1.fused_linear.tile_scales.data_ptr()
