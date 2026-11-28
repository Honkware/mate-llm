from __future__ import annotations

from types import SimpleNamespace
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from mate.hf_cache import IsoQuantHFCache
from mate.server import MateEngine, _forward_step
from mate.speculative import (
    FRSpecVocabHead,
    NativeMTPDrafter,
    SpeculativeConfig,
    SpeculativeDecoder,
    SuffixSpeculator,
)


class _SimpleMTPModule(nn.Module):
    """Minimal DeepSeek/Qwen3.5-style MTP module with enorm, hnorm, eh_proj, and norm."""

    def __init__(self, hidden_size: int, qwen35_init: bool = False) -> None:
        super().__init__()
        init_val = torch.zeros(hidden_size) if qwen35_init else torch.ones(hidden_size)
        self.enorm = nn.Parameter(init_val.clone())
        self.hnorm = nn.Parameter(init_val.clone())
        self.eh_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.norm = nn.Parameter(init_val.clone())


class _WordTokenizer:
    """Small deterministic tokenizer with <think> and </think> tokens."""

    def __init__(self) -> None:
        self._vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<think>",
            "</think>",
            "def",
            "add",
            "x",
            "y",
            "return",
            "answer",
            "is",
            "42",
            "step",
            "one",
            "two",
        ]
        self._w2i = {w: i for i, w in enumerate(self._vocab)}
        self.eos_token_id = 2

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [1] + [self._w2i.get(tok, 5) for tok in text.split()]
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        specials = {"<pad>", "<bos>", "<eos>"}
        words = []
        for tid in ids:
            w = self._vocab[int(tid) % len(self._vocab)]
            if skip_special_tokens and w in specials:
                continue
            words.append(w)
        return " ".join(words)


def _make_tiny_llama(seed: int = 11, vocab_size: int = 64, hidden_size: int = 64) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).eval()


def _greedy_m1_decode(
    model: nn.Module,
    prompt_ids: list[int],
    max_tokens: int,
    kv_cache: IsoQuantHFCache,
) -> list[int]:
    """Reference standard M=1 greedy autoregressive decoding."""
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    out_ids: list[int] = []
    with torch.no_grad():
        out = _forward_step(model, inp, kv_cache)
        tok = int(torch.argmax(out.logits[0, -1, :]).item())
        out_ids.append(tok)
        for _ in range(max_tokens - 1):
            out = _forward_step(model, torch.tensor([[tok]], dtype=torch.long), kv_cache)
            tok = int(torch.argmax(out.logits[0, -1, :]).item())
            out_ids.append(tok)
    return out_ids


def test_greedy_bit_exact_equivalence_suffix_mtp_hybrid_with_e8_cache():
    model = _make_tiny_llama(seed=17, vocab_size=48, hidden_size=64)
    # Attach a preserved MTP module to model.model.mtp to exercise auto-detection.
    torch.manual_seed(23)
    model.model.mtp = _SimpleMTPModule(hidden_size=64).eval()

    # Prompt with repeating n-grams so SuffixSpeculator proposes real multi-token drafts.
    prompt_ids = [1, 7, 12, 19, 25, 7, 12, 19, 25, 7, 12]
    max_tokens = 24

    ref_cache = IsoQuantHFCache(max_seq_len=128, backend="e8", seed=5)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=max_tokens, kv_cache=ref_cache)

    for mode in ("suffix", "mtp", "hybrid", "auto"):
        spec_cache = IsoQuantHFCache(max_seq_len=128, backend="e8", seed=5)
        cfg = SpeculativeConfig(
            mode=mode,
            max_draft_tokens=5,
            mtp_draft_tokens=3,
            enable_tau_guard=False,
        )
        decoder = SpeculativeDecoder(model=model, config=cfg)
        res = decoder.generate(prompt_ids, max_tokens=max_tokens, temperature=0.0, kv_cache=spec_cache)

        assert res["token_ids"] == ref_tokens, f"mode={mode} diverged from M=1 greedy baseline"
        assert res["completion_tokens"] == max_tokens
        assert res["total_tokens"] == len(prompt_ids) + max_tokens
        assert res["verify_steps"] >= 1
        assert res["tok_per_sec"] > 0.0
        # KV cache must match reference M=1 length on every layer after all crops.
        for layer_idx in range(2):
            assert spec_cache.get_seq_length(layer_idx) == ref_cache.get_seq_length(layer_idx)

        # Follow-up forward pass on both caches must match argmax and stay within float jitter.
        probe_tok = torch.tensor([[ref_tokens[-1]]], dtype=torch.long)
        with torch.no_grad():
            ref_next = _forward_step(model, probe_tok, ref_cache).logits
            spec_next = _forward_step(model, probe_tok, spec_cache).logits
        assert int(ref_next[0, -1].argmax().item()) == int(spec_next[0, -1].argmax().item())
        assert float((ref_next - spec_next).abs().max().item()) < 1e-4
        # Roll both caches back one token so ref_cache stays clean for the next mode iteration.
        ref_cache.crop(len(prompt_ids) + max_tokens - 1)


def test_isoquant_e8_crop_and_recurrent_state_hooks_consistency():
    model = _make_tiny_llama(seed=31, vocab_size=32, hidden_size=64)
    prompt_ids = [1, 4, 8, 12, 16, 4, 8]
    max_tokens = 12

    ref_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=9)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=max_tokens, kv_cache=ref_cache)

    # Custom drafter that alternates 1 matching token + 2 bad tokens to force partial rejections.
    class _PartialMatchDrafter:
        def __init__(self, target_seq: list[int]) -> None:
            self._target = target_seq
            self._cursor = 0

        def propose_with_dists(self, last_token_id, last_hidden, k=3, **_kw):
            # Look up current position from target sequence; match 1st token, mismatch 2nd & 3rd.
            pos = self._cursor
            self._cursor = min(len(self._target) - 1, self._cursor + 2)
            t1 = self._target[pos + 1] if pos + 1 < len(self._target) else 0
            bad1 = (t1 + 7) % 32
            bad2 = (t1 + 13) % 32
            draft = [t1, bad1, bad2][:k]
            from mate.speculative import _DraftDistribution

            return draft, [_DraftDistribution(t, 1.0, is_point_mass=True) for t in draft]

    # Track recurrent state snapshot/replay hooks (modeling Gated DeltaNet rollback).
    recurrent_state = {"history": list(prompt_ids)}
    snapshots = 0
    replays: list[list[int]] = []

    def snapshot_fn():
        nonlocal snapshots
        snapshots += 1
        return list(recurrent_state["history"])

    def replay_fn(saved, accepted_prefix: torch.Tensor):
        toks = accepted_prefix[0].tolist()
        replays.append(toks)
        recurrent_state["history"] = list(saved) + toks

    spec_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=9)
    cfg = SpeculativeConfig(mode="mtp", mtp_draft_tokens=3, enable_tau_guard=False)
    decoder = SpeculativeDecoder(
        model=model,
        config=cfg,
        mtp_drafter=_PartialMatchDrafter(ref_tokens),  # type: ignore[arg-type]
        state_snapshot_fn=snapshot_fn,
        state_replay_fn=replay_fn,
    )
    res = decoder.generate(prompt_ids, max_tokens=max_tokens, temperature=0.0, kv_cache=spec_cache)

    assert res["token_ids"] == ref_tokens
    assert snapshots > 0
    assert len(replays) > 0
    # Replayed prefixes always include pending token plus accepted draft tokens.
    assert all(len(prefix) >= 1 for prefix in replays)
    assert spec_cache.get_seq_length(0) == len(prompt_ids) + max_tokens - 1
    assert spec_cache.get_seq_length(1) == len(prompt_ids) + max_tokens - 1

    # Verify attention output equivalence on a brand-new query token after all partial rollbacks.
    next_tok = torch.tensor([[ref_tokens[-1]]], dtype=torch.long)
    with torch.no_grad():
        ref_out = _forward_step(model, next_tok, ref_cache).logits
        spec_out = _forward_step(model, next_tok, spec_cache).logits
    assert float((ref_out - spec_out).abs().max().item()) == 0.0


def test_suffix_speculator_multitoken_matching_budget_and_session_memory():
    spec = SuffixSpeculator(min_match_len=2, max_ngram=32, max_verify_len=8, enable_session_memory=True)

    # Simulated code / agentic prompt with a recurring helper pattern.
    snippet = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
    prompt = snippet + [200, 201, 202] + snippet[:4]
    spec.update(prompt)

    # Longest suffix match is length 4 (snippet[:4]); alpha=1.5 -> int(6.0)=6 tokens.
    draft = spec.propose(prompt, max_draft=7, alpha=1.5)
    assert draft == [105, 106, 107, 108, 109, 110]

    # Even if caller requests max_draft=16, verify_len = k + 1 must remain <= 8 (k <= 7).
    long_prompt = snippet + [999] + snippet[:5]
    spec2 = SuffixSpeculator(min_match_len=2, max_ngram=32, max_verify_len=8)
    spec2.update(long_prompt)
    clamped = spec2.propose(long_prompt, max_draft=16, alpha=2.0)
    assert len(clamped) == 7
    assert clamped == [106, 107, 108, 109, 110, 111, 112]

    # No match below min_match_len returns [].
    assert spec.propose([500, 501, 502], max_draft=7, alpha=1.5) == []

    # Cross-request session memory survives reset_request(commit_to_session=True).
    spec.reset_request(commit_to_session=True)
    assert spec.request_length == 0
    assert spec.session_length > 0
    cross_draft = spec.propose([101, 102, 103], max_draft=7, alpha=1.5)
    assert cross_draft == [104, 105, 106, 107]

    # Sentinel prevents matches from bleeding across separate requests.
    spec.update([701, 702, 703])
    spec.reset_request(commit_to_session=True)
    spec.update([801, 802, 803])
    spec.reset_request(commit_to_session=True)
    assert spec.propose([702, 703], max_draft=7, alpha=1.5) == []

    spec.clear_session()
    assert spec.session_length == 0
    assert spec.propose([101, 102, 103], max_draft=7, alpha=1.5) == []

    # Latency check on 8,000-token history: average lookup should stay well under 500 us.
    perf_spec = SuffixSpeculator(min_match_len=2, max_ngram=32, max_verify_len=8)
    history = [i % 251 for i in range(8000)]
    perf_spec.update(history)
    query = history[1000:1016]
    t0 = time.perf_counter()
    for _ in range(200):
        res = perf_spec.propose(query, max_draft=7, alpha=1.5)
    per_call_us = ((time.perf_counter() - t0) / 200.0) * 1e6
    assert len(res) == 7
    assert per_call_us < 500.0, f"suffix lookup too slow: {per_call_us:.1f} us"


def test_fr_spec_vocab_head_exact_mapping_and_lossless_out_of_shortlist():
    torch.manual_seed(42)
    full_v, hidden_dim = 256, 32
    lm_head = nn.Linear(hidden_dim, full_v, bias=True)

    # Build shortlist from frequency dict excluding token 240 (reserved as out-of-shortlist target).
    freqs = {tid: float(full_v - tid) for tid in range(full_v) if tid != 240}
    fr_head = FRSpecVocabHead.from_token_frequencies(lm_head, freqs, vocab_limit=32, valid_vocab_size=250)
    assert fr_head.shortlist_size == 32
    assert fr_head.sub_weight.shape == (32, hidden_dim)
    assert fr_head.sub_weight.is_contiguous()
    assert fr_head.memory_reduction_ratio == pytest.approx(256.0 / 32.0)
    assert 240 not in fr_head.top_token_ids.tolist()

    # Compact draft_logits must match the exact sliced rows of full lm_head.
    h = torch.randn(2, 3, hidden_dim)
    sub_logits, top_ids = fr_head.draft_logits(h)
    full_logits = lm_head(h)
    assert sub_logits.shape == (2, 3, 32)
    torch.testing.assert_close(sub_logits, full_logits.index_select(-1, top_ids), atol=1e-5, rtol=1e-5)

    # from_lm_head default range constructor also filters valid_vocab_size.
    fr_range = FRSpecVocabHead.from_lm_head(lm_head, vocab_limit=40, valid_vocab_size=30)
    assert fr_range.shortlist_size == 30
    assert fr_range.top_token_ids.tolist() == list(range(30))

    # Lossless greedy verification when target picks an out-of-shortlist token (ID 240).
    class _OutOfShortlistModel(nn.Module):
        def __init__(self, target_seq: list[int], vocab: int, h_dim: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, h_dim)
            self.lm_head = nn.Linear(h_dim, vocab, bias=False)
            self.mtp = _SimpleMTPModule(h_dim)
            self._seq = target_seq

        def forward(self, input_ids, past_key_values=None, cache=None, use_cache=True, output_hidden_states=False):
            kv = cache if cache is not None else past_key_values
            b, s = input_ids.shape
            seen = kv.get_seq_length(0) if kv is not None else 0
            if kv is not None:
                kv.update(
                    torch.zeros(b, 1, s, 16),
                    torch.zeros(b, 1, s, 16),
                    layer_idx=0,
                )
            logits = torch.full((b, s, self.lm_head.out_features), -10.0)
            for pos in range(s):
                abs_pos = seen + pos
                # Prompt length is 2, so abs_pos=1 predicts seq[0], abs_pos=2 predicts seq[1], ...
                idx = abs_pos - 1
                if 0 <= idx < len(self._seq):
                    logits[:, pos, self._seq[idx]] = 10.0
                else:
                    logits[:, pos, 5] = 10.0
            hidden = self.embed_tokens(input_ids)
            return SimpleNamespace(
                logits=logits,
                past_key_values=kv,
                hidden_states=(hidden,) if output_hidden_states else None,
            )

    target_seq = [1, 240, 2, 240, 3, 240]
    toy = _OutOfShortlistModel(target_seq, vocab=full_v, h_dim=hidden_dim).eval()
    fr_for_toy = FRSpecVocabHead.from_lm_head(toy.lm_head, vocab_limit=32)
    mtp_drafter = NativeMTPDrafter(model=toy, fr_spec_head=fr_for_toy)

    decoder = SpeculativeDecoder(
        model=toy,
        config=SpeculativeConfig(mode="mtp", mtp_draft_tokens=3, enable_tau_guard=False),
        mtp_drafter=mtp_drafter,
        kv_cache_factory=lambda: IsoQuantHFCache(max_seq_len=64, backend="e8"),
    )
    res = decoder.generate([10, 11], max_tokens=len(target_seq), temperature=0.0)
    assert res["token_ids"] == target_seq


def test_native_mtp_concat_order_qwen35_norm_and_padding_mask():
    h_dim = 8
    vocab = 16
    valid_vocab = 12  # Last 4 rows (12..15) simulate Qwen3.5 tail padding rows.

    embed = nn.Embedding(vocab, h_dim)
    with torch.no_grad():
        embed.weight.zero_()
        # Token 3 has a distinct non-zero embedding in channel 0.
        embed.weight[3, 0] = 2.0

    lm_head = nn.Linear(h_dim, vocab, bias=False)
    with torch.no_grad():
        lm_head.weight.zero_()
        # Channel 0 activates token 5; channel 1 activates token 7.
        lm_head.weight[5, 0] = 5.0
        lm_head.weight[7, 1] = 5.0
        # Padding row 14 has an enormous weight that must be masked out.
        lm_head.weight[14, :] = 1000.0

    # Build eh_proj that copies [0:H] (FIRST half = embed) into channel 0
    # and [H:2H] (SECOND half = hidden) into channel 1 with opposite signs.
    mtp_mod = _SimpleMTPModule(h_dim, qwen35_init=False)
    with torch.no_grad():
        mtp_mod.eh_proj.weight.zero_()
        # Row 0 reads ONLY from first half (embed channel 0).
        mtp_mod.eh_proj.weight[0, 0] = 1.0
        # Row 1 reads ONLY from second half (hidden channel 2).
        mtp_mod.eh_proj.weight[1, h_dim + 2] = 1.0

    prev_hidden = torch.zeros(1, 1, h_dim)
    prev_hidden[0, 0, 2] = 4.0

    # Verify exact [embed, hidden] concat order (standard RMSNorm with weight=1).
    drafter_std = NativeMTPDrafter(
        mtp_module=mtp_mod,
        embed_tokens=embed,
        lm_head=lm_head,
        qwen35_norm=False,
        valid_vocab_size=valid_vocab,
    )
    next_h, _ = drafter_std.step_hidden(token_id=3, prev_hidden=prev_hidden, step_idx=0)
    # RMSNorm([2, 0, ..., 0]) has value sqrt(8) at idx 0; RMSNorm([0, 0, 4, 0...]) has sqrt(8) at idx 2.
    expected_val = float(h_dim) ** 0.5
    assert next_h[0, 0, 0].item() == pytest.approx(expected_val, rel=1e-4)
    assert next_h[0, 0, 1].item() == pytest.approx(expected_val, rel=1e-4)

    # Verify swapping embed vs hidden changes the channels (if embed is zero, channel 0 is 0).
    next_h_zero_emb, _ = drafter_std.step_hidden(token_id=0, prev_hidden=prev_hidden, step_idx=0)
    assert abs(next_h_zero_emb[0, 0, 0].item()) < 1e-6
    assert next_h_zero_emb[0, 0, 1].item() == pytest.approx(expected_val, rel=1e-4)

    # Verify valid_vocab_size masks tail padding rows 12..15 (would otherwise pick 14).
    draft_masked = drafter_std.propose(last_token_id=3, last_hidden=prev_hidden, k=3)
    assert len(draft_masked) == 3
    assert all(tok < valid_vocab for tok in draft_masked)

    drafter_unmasked = NativeMTPDrafter(
        mtp_module=mtp_mod,
        embed_tokens=embed,
        lm_head=lm_head,
        qwen35_norm=False,
        valid_vocab_size=None,
    )
    assert drafter_unmasked.propose(last_token_id=3, last_hidden=prev_hidden, k=1) == [14]

    # Verify Qwen3.5 (1.0 + weight) * norm(x) vs standard weight * norm(x).
    # With zero-initialized norm weights: standard RMSNorm gives 0, Qwen3.5 gives 1.0 * norm(x).
    q35_sd = {
        "model.mtp.pre_fc_norm_embedding.weight": torch.zeros(h_dim),
        "model.mtp.pre_fc_norm_hidden.weight": torch.zeros(h_dim),
        "model.mtp.fc.weight": mtp_mod.eh_proj.weight.detach().clone(),
        "model.mtp.norm.weight": torch.full((h_dim,), 0.5),
    }
    drafter_q35 = NativeMTPDrafter(
        mtp_state_dict=q35_sd,
        embed_tokens=embed,
        lm_head=lm_head,
        qwen35_norm=True,
        valid_vocab_size=valid_vocab,
    )
    drafter_non_q35 = NativeMTPDrafter(
        mtp_state_dict=q35_sd,
        embed_tokens=embed,
        lm_head=lm_head,
        qwen35_norm=False,
        valid_vocab_size=valid_vocab,
    )
    nh_q35, hh_q35 = drafter_q35.step_hidden(token_id=3, prev_hidden=prev_hidden)
    nh_std0, _ = drafter_non_q35.step_hidden(token_id=3, prev_hidden=prev_hidden)

    assert float(nh_std0.abs().max().item()) == 0.0
    assert nh_q35[0, 0, 0].item() == pytest.approx(expected_val, rel=1e-4)
    assert nh_q35[0, 0, 1].item() == pytest.approx(expected_val, rel=1e-4)
    # Final norm weight is 0.5, so Qwen3.5 scales unit RMSNorm by (1.0 + 0.5) = 1.5.
    rms_of_nh = float(nh_q35.pow(2).mean().sqrt().item())
    assert hh_q35[0, 0, 0].item() == pytest.approx((expected_val / rms_of_nh) * 1.5, rel=1e-4)


def test_dynamic_ema_tau_guard_backoff_and_probe_recovery():
    model = _make_tiny_llama(seed=53, vocab_size=32, hidden_size=64)
    prompt_ids = [1, 2, 3, 4]
    max_tokens = 24

    ref_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=3)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=max_tokens, kv_cache=ref_cache)

    # Pick an in-vocab token ID that never matches any target token in ref_tokens.
    bad_tok = next(t for t in range(32) if t not in set(ref_tokens))

    # Drafter that always proposes a guaranteed-wrong valid token (always 0 accepts).
    class _AlwaysWrongDrafter:
        def propose_with_dists(self, last_token_id, last_hidden, k=3, **_kw):
            from mate.speculative import _DraftDistribution

            wrong = [bad_tok] * k
            return wrong, [_DraftDistribution(bad_tok, 1.0, is_point_mass=True) for _ in range(k)]

    cfg = SpeculativeConfig(
        mode="mtp",
        mtp_draft_tokens=3,
        enable_tau_guard=True,
        ema_decay=0.65,
        min_tau=0.4,
        probe_interval=5,
    )
    decoder = SpeculativeDecoder(
        model=model,
        config=cfg,
        mtp_drafter=_AlwaysWrongDrafter(),  # type: ignore[arg-type]
        kv_cache_factory=lambda: IsoQuantHFCache(max_seq_len=64, backend="e8", seed=3),
    )
    res = decoder.generate(prompt_ids, max_tokens=max_tokens, temperature=0.0)
    stats = res["stats"]

    # Output stays 100% bit-exact, while tau guard skips drafting on most steps.
    assert res["token_ids"] == ref_tokens
    assert stats.total_accepted_tokens == 0
    assert stats.tau_guard_skips > 5
    assert stats.draft_steps < stats.verify_steps

    # Recovery test: drafter fails first 4 draft calls (triggering backoff), then predicts accurately.
    class _RecoveringDrafter:
        def __init__(self, expected: list[int]) -> None:
            self._expected = expected
            self._calls = 0

        def propose_with_dists(self, last_token_id, last_hidden, k=3, **_kw):
            from mate.speculative import _DraftDistribution

            self._calls += 1
            if self._calls <= 4:
                toks = [bad_tok] * k
            else:
                # Find last_token_id in expected and propose subsequent tokens.
                idx = 0
                for i, t in enumerate(self._expected):
                    if t == last_token_id:
                        idx = i
                toks = [self._expected[min(len(self._expected) - 1, idx + 1 + j)] for j in range(k)]
            return toks, [_DraftDistribution(t, 1.0, is_point_mass=True) for t in toks]

    rec_decoder = SpeculativeDecoder(
        model=model,
        config=SpeculativeConfig(
            mode="mtp",
            mtp_draft_tokens=3,
            enable_tau_guard=True,
            ema_decay=0.5,
            min_tau=0.4,
            probe_interval=3,
        ),
        mtp_drafter=_RecoveringDrafter(ref_tokens),  # type: ignore[arg-type]
        kv_cache_factory=lambda: IsoQuantHFCache(max_seq_len=64, backend="e8", seed=3),
    )
    rec_res = rec_decoder.generate(prompt_ids, max_tokens=max_tokens, temperature=0.0)
    assert rec_res["token_ids"] == ref_tokens
    assert rec_res["stats"].tau_guard_skips >= 1
    assert rec_res["stats"].total_accepted_tokens >= 1


def test_think_relaxed_acceptance_scoped_strictly_inside_think_block():
    tok = _WordTokenizer()
    # Token IDs: <think>=3, </think>=4, def=5, add=6, x=7, y=8, return=9, answer=10, is=11, 42=12, step=13, one=14, two=15
    vocab_size = 16

    class _ThinkScriptedModel(nn.Module):
        """Returns controlled logit margins before, inside, and after <think>...</think>."""

        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            # Position map (prompt len=2: [<bos>, def]):
            # step 0 (pos 1): emits <think> (3)
            # step 1 (pos 2, inside <think>): top1=step(13) logit 2.0, #2=one(14) logit 1.7 (small margin!)
            # step 2 (pos 3, inside <think>): emits </think> (4)
            # step 3 (pos 4, OUTSIDE </think>): top1=answer(10) logit 2.0, #2=is(11) logit 1.7 (same small margin!)
            # step 4 (pos 5, OUTSIDE </think>): top1=42(12)
            self._script = {
                1: {3: 10.0},
                2: {13: 2.0, 14: 1.7},
                3: {4: 10.0},
                4: {10: 2.0, 11: 1.7},
                5: {12: 10.0},
            }

        def forward(self, input_ids, past_key_values=None, cache=None, use_cache=True, output_hidden_states=False):
            kv = cache if cache is not None else past_key_values
            b, s = input_ids.shape
            seen = kv.get_seq_length(0) if kv is not None else 0
            if kv is not None:
                kv.update(torch.zeros(b, 1, s, 16), torch.zeros(b, 1, s, 16), layer_idx=0)
            logits = torch.full((b, s, vocab_size), -10.0)
            for p in range(s):
                abs_pos = seen + p
                spec = self._script.get(abs_pos, {2: 10.0})
                for tid, val in spec.items():
                    logits[:, p, tid] = val
            hidden = torch.zeros(b, s, 8)
            return SimpleNamespace(
                logits=logits,
                past_key_values=kv,
                hidden_states=(hidden,) if output_hidden_states else None,
            )

    # Draft proposes [one(14), </think>(4), is(11)] right after <think>(3):
    # - one(14) is #2 inside <think> within top1 - 0.6 -> ACCEPTED when relaxed_thinking=True!
    # - </think>(4) is exact match -> ACCEPTED and closes <think>!
    # - is(11) is #2 OUTSIDE </think> -> MUST BE REJECTED and corrected to answer(10)!
    class _FixedSequenceDrafter:
        def propose_with_dists(self, last_token_id, last_hidden, k=3, **_kw):
            from mate.speculative import _DraftDistribution

            if last_token_id == 3:
                toks = [14, 4, 11][:k]
            else:
                toks = [12][:k]
            return toks, [_DraftDistribution(t, 1.0, is_point_mass=True) for t in toks]

    model = _ThinkScriptedModel().eval()

    # 1. With relaxed_thinking=True: accepts 14 inside <think>, strictly corrects 11->10 after </think>.
    relaxed_decoder = SpeculativeDecoder(
        model=model,
        tokenizer=tok,
        config=SpeculativeConfig(
            mode="mtp",
            mtp_draft_tokens=3,
            enable_tau_guard=False,
            relaxed_thinking=True,
            relaxed_topk=5,
            relaxed_delta=0.6,
        ),
        mtp_drafter=_FixedSequenceDrafter(),  # type: ignore[arg-type]
        kv_cache_factory=lambda: IsoQuantHFCache(max_seq_len=32, backend="e8"),
    )
    res_relaxed = relaxed_decoder.generate("def", max_tokens=5, temperature=0.0)
    assert res_relaxed["token_ids"] == [3, 14, 4, 10, 12]
    assert res_relaxed["stats"].relaxed_accepts == 1

    # 2. With relaxed_thinking=False: rejects 14 inside <think> too, strictly emitting [3, 13, 4, 10, 12].
    strict_decoder = SpeculativeDecoder(
        model=model,
        tokenizer=tok,
        config=SpeculativeConfig(
            mode="mtp",
            mtp_draft_tokens=3,
            enable_tau_guard=False,
            relaxed_thinking=False,
        ),
        mtp_drafter=_FixedSequenceDrafter(),  # type: ignore[arg-type]
        kv_cache_factory=lambda: IsoQuantHFCache(max_seq_len=32, backend="e8"),
    )
    res_strict = strict_decoder.generate("def", max_tokens=5, temperature=0.0)
    assert res_strict["token_ids"] == [3, 13, 4, 10, 12]
    assert res_strict["stats"].relaxed_accepts == 0


def test_stochastic_rejection_sampling_preserves_exact_target_distribution():
    from mate.speculative import _DraftDistribution, _verify_draft_step

    # Target distribution over 5 tokens (token 4 is out-of-shortlist for FR-Spec test).
    target_logits = torch.tensor(
        [
            [2.0, 1.2, 0.5, -0.3, 1.0],
            [0.1, 0.2, 0.3, 0.4, 0.5],
        ],
        dtype=torch.float32,
    )
    target_probs = F.softmax(target_logits[0], dim=-1)

    # FR-Spec shortlist covers tokens [0, 1, 2, 3], omitting token 4.
    shortlist_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    draft_sub_probs = torch.tensor([0.50, 0.25, 0.15, 0.10], dtype=torch.float32)

    n_trials = 6000
    rng = torch.Generator().manual_seed(12345)
    counts = torch.zeros(5, dtype=torch.float64)

    for _ in range(n_trials):
        sub_idx = int(torch.multinomial(draft_sub_probs, 1, generator=rng).item())
        d_tok = int(shortlist_ids[sub_idx].item())
        dist = _DraftDistribution(
            token_id=d_tok,
            prob_of_token=float(draft_sub_probs[sub_idx].item()),
            sub_probs=draft_sub_probs,
            top_token_ids=shortlist_ids,
        )
        accepted, next_tok, n_acc, _ = _verify_draft_step(
            target_logits=target_logits,
            draft_tokens=[d_tok],
            draft_dists=[dist],
            temperature=1.0,
            top_p=1.0,
            valid_vocab_size=None,
            rng=rng,
            relaxed_thinking=False,
            relaxed_topk=10,
            relaxed_delta=0.6,
            think_tracker=None,
        )
        emitted_first = accepted[0] if n_acc == 1 else next_tok
        counts[emitted_first] += 1.0

    empirical = (counts / float(n_trials)).to(torch.float32)
    # Including out-of-shortlist token 4, every probability must match exact target_probs.
    max_err = float((empirical - target_probs).abs().max().item())
    assert max_err < 0.02, f"empirical {empirical.tolist()} diverged from target {target_probs.tolist()}"


def test_from_engine_streaming_and_stop_sequences():
    model = _make_tiny_llama(seed=71, vocab_size=16, hidden_size=64)
    tok = _WordTokenizer()
    engine = MateEngine(
        model=model,
        tokenizer=tok,
        model_name="mate-spec-test",
        use_isoquant_kv=True,
        max_seq_len=128,
        kv_backend="e8",
    )
    decoder = SpeculativeDecoder.from_engine(
        engine,
        config=SpeculativeConfig(mode="suffix", max_draft_tokens=4, enable_tau_guard=False),
    )

    ref = engine.generate("def add x y def add", max_tokens=10, temperature=0.0)
    chunks = list(decoder.stream_generate("def add x y def add", max_tokens=10, temperature=0.0))
    text = "".join(c.text for c in chunks)
    final = chunks[-1]

    assert text == ref["text"]
    assert final.finish_reason == ref["finish_reason"]
    assert final.completion_tokens == ref["completion_tokens"]
    assert final.stats is not None
    assert final.stats.tok_per_sec > 0.0
    assert final.kv_compression_ratio > 0.0

    # Verify stop sequence clipping matches MateEngine output.
    words = ref["text"].split()
    if len(words) >= 3:
        stop_word = words[2]
        ref_stop = engine.generate("def add x y def add", max_tokens=10, temperature=0.0, stop=[stop_word])
        spec_stop = decoder.generate("def add x y def add", max_tokens=10, temperature=0.0, stop=[stop_word])
        assert spec_stop["text"] == ref_stop["text"]
        assert spec_stop["finish_reason"] == "stop"

    # max_tokens=0 and max_tokens=1 boundary checks.
    z = decoder.generate("def add", max_tokens=0)
    assert z["completion_tokens"] == 0
    assert z["token_ids"] == []
    one = decoder.generate("def add", max_tokens=1)
    assert one["completion_tokens"] == 1
    assert len(one["token_ids"]) == 1


def test_hybrid_suffix_to_mtp_fallback_and_tensor_frequencies():
    model = _make_tiny_llama(seed=89, vocab_size=48, hidden_size=64)
    assert not NativeMTPDrafter.detect(model)

    # mode="mtp" without an MTP module must fail loudly.
    with pytest.raises(ValueError, match="mode='mtp'"):
        SpeculativeDecoder(model=model, config=SpeculativeConfig(mode="mtp"))

    # Attach MTP directly on model.mtp (testing top-level model.mtp auto-detection).
    torch.manual_seed(91)
    model.mtp = _SimpleMTPModule(hidden_size=64).eval()
    assert NativeMTPDrafter.detect(model)

    # Tensor-based FRSpecVocabHead.from_token_frequencies constructor.
    freq_tensor = torch.arange(48, dtype=torch.float32)
    fr_head = FRSpecVocabHead.from_token_frequencies(model.lm_head, freq_tensor, vocab_limit=16)
    assert fr_head.top_token_ids.tolist() == list(range(47, 31, -1))

    # Prompt has unique tokens initially (so Suffix has no match -> falls back to MTP),
    # then model repetition lets Suffix kick in too.
    prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    ref_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=11)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=16, kv_cache=ref_cache)

    spec_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=11)
    decoder = SpeculativeDecoder(
        model=model,
        config=SpeculativeConfig(mode="hybrid", max_draft_tokens=4, mtp_draft_tokens=3, enable_tau_guard=False),
    )
    res = decoder.generate(prompt_ids, max_tokens=16, temperature=0.0, kv_cache=spec_cache)
    assert res["token_ids"] == ref_tokens
    assert res["stats"].mtp_draft_steps >= 1
    stats_dict = res["stats"].to_dict()
    for key in (
        "mean_accepted_tokens",
        "acceptance_rate",
        "draft_steps",
        "verify_steps",
        "total_tokens",
        "tok_per_sec",
    ):
        assert key in stats_dict


def test_try_mojo_suffix_propose_exact_match_len_and_32k_latency(monkeypatch):
    import time
    import numpy as np
    import mate._bridge as bridge_mod
    from mate.speculative import _try_mojo_suffix_propose

    def _ref_match_len(history: list[int], first_draft: int) -> int:
        n = len(history)
        max_probe = min(32, n - 1)
        best_match = 0
        for ml in range(max_probe, 0, -1):
            suffix = history[n - ml :]
            limit = n - ml
            found = False
            for start in range(limit - 1, -1, -1):
                if start + ml < n and history[start : start + ml] == suffix and int(history[start + ml]) == first_draft:
                    found = True
                    break
            if found:
                best_match = ml
                break
        return max(1, best_match)

    cases = [
        ([5, 5], [5]),
        ([1, 2, 3, 4, 9, 2, 3, 4], [9, 2]),
        ([10, 20, 30, 40, 50, 10, 20, 30], [40]),
        ([7] * 40, [7, 7]),
        ([1, 2, 3, 4, 5, 6], [99]),
    ]
    for hist, fake_draft in cases:
        monkeypatch.setattr(
            bridge_mod,
            "cpu_suffix_propose",
            lambda arr, max_draft=4, _d=fake_draft: np.asarray(_d[:max_draft], dtype=np.int32),
        )
        res = _try_mojo_suffix_propose(hist, max_draft=4)
        assert res is not None
        draft, match_len = res
        assert draft == fake_draft
        assert match_len == _ref_match_len(hist, fake_draft[0])

    # 32K context benchmark: vectorized probe must stay well below the old 20-50 ms stall.
    rng = np.random.default_rng(7)
    hist_32k = rng.integers(10, 50000, size=32768, dtype=np.int32)
    pattern = np.arange(100, 112, dtype=np.int32)
    hist_32k[1000:1012] = pattern
    hist_32k[1012] = 777
    hist_32k[-12:] = pattern

    monkeypatch.setattr(
        bridge_mod,
        "cpu_suffix_propose",
        lambda arr, max_draft=4: np.asarray([777, 778], dtype=np.int32),
    )
    t0 = time.perf_counter()
    res_32k = _try_mojo_suffix_propose(hist_32k, max_draft=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_32k == ([777, 778], 12)
    assert elapsed_ms < 5.0, f"32K suffix match probe took {elapsed_ms:.2f} ms"


