from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from loom.hf_cache import IsoQuantHFCache
from loom.server import _forward_step
from loom.speculative import (
    BilinearPathSelector,
    DFlash2Config,
    DFlash2Drafter,
    DSparkBucketScheduler,
    DynamicDepthwiseConv2Tap,
    FRSpecVocabHead,
    FeatureSink,
    NativeMTPDrafter,
    SpeculativeConfig,
    SpeculativeDecoder,
    _DraftDistribution,
    _verify_draft_step,
    profile_sps,
    verify_greedy_vectorized,
    verify_rejection_vectorized,
)


def _make_tiny_llama(seed: int = 13, vocab_size: int = 48, hidden_size: int = 64) -> LlamaForCausalLM:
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


def test_dynamic_depthwise_conv2tap_causality_and_anchor_continuity():
    torch.manual_seed(101)
    hidden = 16
    conv = DynamicDepthwiseConv2Tap(hidden).eval()

    x = torch.randn(1, 8, hidden)
    anchor = torch.randn(1, 1, hidden)

    with torch.no_grad():
        base_out = conv(x, anchor_state=anchor)

        # Strict causality: mutating future positions t >= cut must not change outputs at < cut.
        for cut in range(1, 8):
            x_mod = x.clone()
            x_mod[:, cut:, :] = torch.randn_like(x_mod[:, cut:, :]) * 5.0
            mod_out = conv(x_mod, anchor_state=anchor)
            diff = float((base_out[:, :cut, :] - mod_out[:, :cut, :]).abs().max().item())
            assert diff == 0.0, f"causality violated before position {cut}: max diff {diff}"

        # Exact anchor continuity: chunked execution with anchor_state=x_a[:, -1:, :]
        # matches full contiguous execution (within float32 GEMM blocking tolerance).
        x_a = x[:, :4, :]
        x_b = x[:, 4:, :]
        chunk_b_out = conv(x_b, anchor_state=x_a[:, -1:, :])
        torch.testing.assert_close(chunk_b_out, base_out[:, 4:, :], atol=1e-6, rtol=1e-6)

        # Changing anchor_state affects ONLY position 0 and never positions >= 1.
        alt_anchor = torch.randn(1, 1, hidden) * 10.0
        # Ensure k1 is non-zero so anchor change is observable at pos 0.
        conv.gate_proj.bias[hidden:].fill_(0.5)
        out_a1 = conv(x, anchor_state=anchor)
        out_a2 = conv(x, anchor_state=alt_anchor)
        assert float((out_a1[:, 0, :] - out_a2[:, 0, :]).abs().max().item()) > 1e-3
        assert float((out_a1[:, 1:, :] - out_a2[:, 1:, :]).abs().max().item()) == 0.0

        # Unbatched 2D input and anchor_state=None path.
        out_2d = conv(x[0], anchor_state=None)
        assert out_2d.shape == (8, hidden)


def test_bilinear_path_selector_prefers_coherent_pair_path_over_independent_greedy():
    vocab_size = 16
    hidden_size = 8
    rank = 16
    selector = BilinearPathSelector(vocab_size=vocab_size, hidden_size=hidden_size, rank=rank, top_k=6).eval()

    # Construct 4 draft positions where independent greedy top-1 is [1, 2, 3, 4],
    # while runner-up path [5, 6, 7, 8] has slightly lower unary logits (-0.15 each)
    # but strong coherent pairwise transition bonuses (+3.0 per edge).
    logits = torch.full((4, vocab_size), -5.0)
    for pos, (top1, alt) in enumerate([(1, 5), (2, 6), (3, 7), (4, 8)]):
        logits[pos, top1] = 2.0
        logits[pos, alt] = 1.85

    hidden = torch.ones(4, hidden_size)
    with torch.no_grad():
        selector.proj_a.weight.zero_()
        selector.proj_b.weight.zero_()
        selector.proj_h.weight.zero_()
        # H(h_t) outputs 1.0 on channel 0..2 for all positions.
        selector.proj_h.weight[0, 0] = 1.0
        selector.proj_h.weight[1, 0] = 1.0
        selector.proj_h.weight[2, 0] = 1.0

        # Reward coherent transitions 5->6 (chan 0), 6->7 (chan 1), 7->8 (chan 2) by +3.0 each.
        selector.proj_a.weight[5, 0] = 3.0
        selector.proj_b.weight[6, 0] = 1.0
        selector.proj_a.weight[6, 1] = 3.0
        selector.proj_b.weight[7, 1] = 1.0
        selector.proj_a.weight[7, 2] = 3.0
        selector.proj_b.weight[8, 2] = 1.0

        indep_greedy = torch.argmax(logits, dim=-1).tolist()
        assert indep_greedy == [1, 2, 3, 4]

        selected_dp, pair_scores, dp_score = selector.select(logits, hidden, mode="dp")
        assert pair_scores.shape == (3, 6, 6)
        assert selected_dp.tolist() == [5, 6, 7, 8]

        # Verify exact transition formula S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)> for 5 -> 6 at t=0.
        top_ids, top_unary, _ = selector.score_transitions(logits, hidden)
        idx_a = int((top_ids[0] == 5).nonzero(as_tuple=False)[0].item())
        idx_b = int((top_ids[1] == 6).nonzero(as_tuple=False)[0].item())
        expected_s = float(top_unary[1, idx_b].item()) + 3.0
        assert float(pair_scores[0, idx_a, idx_b].item()) == pytest.approx(expected_s, abs=1e-5)

        # Anchor-conditioned selection: if anchor=10 strongly transitions to 5, greedy also picks [5, 6, 7, 8].
        selector.proj_a.weight[10, 0] = 4.0
        selector.proj_b.weight[5, 0] = 1.0
        selected_greedy, _, greedy_score = selector.select(logits, hidden, anchor_id=10, mode="greedy")
        assert selected_greedy.tolist() == [5, 6, 7, 8]
        assert float(greedy_score.item()) > float(dp_score.item())

        # Single-position edge case L=1.
        one_ids, one_pairs, _ = selector.select(logits[:1], hidden[:1])
        assert one_ids.shape == (1,)
        assert one_pairs.shape == (0, 6, 6)


def test_feature_sink_sliding_window_rollover_and_crop():
    torch.manual_seed(7)
    h_dim = 12
    sink = FeatureSink(hidden_size=h_dim, target_layer_ids=(0, 2), window_size=5).eval()

    # Build deterministic 3-layer hidden state chunks of lengths 3, 4, 2 (total 9 > window 5).
    layers_1 = [torch.randn(1, 3, h_dim) for _ in range(3)]
    layers_2 = [torch.randn(1, 4, h_dim) for _ in range(3)]
    layers_3 = [torch.randn(1, 2, h_dim) for _ in range(3)]

    with torch.no_grad():
        c1 = sink.update(layers_1)
        assert sink.seq_len == 3
        assert sink.valid_len == 3
        torch.testing.assert_close(sink.get_context(), c1)

        c2 = sink.update(layers_2)
        assert sink.seq_len == 7
        assert sink.valid_len == 5  # rolled over window_size=5
        expected_after_2 = torch.cat([c1, c2], dim=1)[:, -5:, :]
        torch.testing.assert_close(sink.get_context(), expected_after_2)
        torch.testing.assert_close(sink.last_state(), c2[:, -1:, :])

        # Append 2 more tokens (total_len=9, surviving logical positions [4, 5, 6, 7, 8]).
        c3 = sink.update(layers_3)
        assert sink.seq_len == 9
        assert sink.valid_len == 5
        expected_after_3 = torch.cat([c1, c2, c3], dim=1)[:, -5:, :]
        torch.testing.assert_close(sink.get_context(), expected_after_3)

        # O(1) crop back to logical length 7: keeps surviving logical positions [4, 5, 6].
        sink.crop(7)
        assert sink.seq_len == 7
        assert sink.valid_len == 3
        torch.testing.assert_close(sink.get_context(), expected_after_3[:, :3, :])
        torch.testing.assert_close(sink.last_state(), c2[:, -1:, :])

        # Append fresh token after rollback and verify chronological order.
        layers_4 = [torch.randn(1, 1, h_dim) for _ in range(3)]
        c4 = sink.update(layers_4)
        assert sink.seq_len == 8
        assert sink.valid_len == 4
        torch.testing.assert_close(sink.get_context(), torch.cat([expected_after_3[:, :3, :], c4], dim=1))

        sink.reset()
        assert sink.seq_len == 0
        assert sink.valid_len == 0
        assert sink.get_context() is None
        assert sink.last_state() is None


def test_dflash2_drafter_end_to_end_and_lossless_greedy_parity():
    model = _make_tiny_llama(seed=29, vocab_size=48, hidden_size=64)
    cfg = DFlash2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=4,
        target_layer_ids=(0, -1),
        window_size=12,
        bilinear_rank=16,
        bilinear_top_k=8,
    )
    drafter = DFlash2Drafter.from_random_init(cfg, model=model, seed=99)

    # Verify state_dict round-trip produces bit-identical proposals and stays lightweight (no lm_head).
    sd = drafter.state_dict()
    assert not any("lm_head" in k or "embed_tokens" in k for k in sd)
    reloaded = DFlash2Drafter.from_state_dict(sd, cfg, model=model, strict=True)

    prompt_ids = [1, 5, 9, 13, 17, 21]
    with torch.no_grad():
        prefill = model(torch.tensor([prompt_ids], dtype=torch.long), output_hidden_states=True)
    d1, p1 = drafter.propose(anchor_tok=4, target_features=prefill.hidden_states)
    d2, p2 = reloaded.propose(anchor_tok=4, target_features=prefill.hidden_states)
    assert len(d1) == 3  # block_size - 1 = 3 for default B=4
    assert p1.shape == (3, 48)
    assert d1 == d2
    torch.testing.assert_close(p1, p2)
    assert drafter.seq_len == len(prompt_ids)

    # Test on_accept rollback after ingesting a full verify block (k + 1 = 4 tokens).
    verify_feats = tuple(h[:, :4, :] for h in prefill.hidden_states)
    drafter.ingest_target_features(verify_feats)
    assert drafter.seq_len == len(prompt_ids) + 4
    drafter.on_accept(n_accepted=1)
    assert drafter.seq_len == len(prompt_ids) + 2
    for blk in drafter.blocks:
        assert blk.kv_ring.seq_len == len(prompt_ids) + 2

    # Test FRSpecVocabHead sharing with DFlash2Drafter and block_size in {2, 8}.
    fr_head = FRSpecVocabHead.from_lm_head(model.lm_head, vocab_limit=16)
    cfg_b8 = DFlash2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        block_size=8,
        target_layer_ids=(0, -1),
        window_size=10,
        bilinear_rank=16,
        bilinear_top_k=8,
    )
    fr_drafter = DFlash2Drafter.from_random_init(cfg_b8, model=model, fr_spec_head=fr_head, seed=7)
    d_fr, p_fr = fr_drafter.propose(anchor_tok=3, target_features=prefill.hidden_states)
    assert len(d_fr) == 7
    assert p_fr.shape == (7, 16)
    shortlist_set = set(fr_head.top_token_ids.tolist())
    assert all(tok in shortlist_set for tok in d_fr)

    # End-to-end lossless greedy parity inside SpeculativeDecoder with IsoQuant E8 cache.
    max_tokens = 20
    ref_cache = IsoQuantHFCache(max_seq_len=128, backend="e8", seed=17)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=max_tokens, kv_cache=ref_cache)

    spec_cache = IsoQuantHFCache(max_seq_len=128, backend="e8", seed=17)
    decoder = SpeculativeDecoder(
        model=model,
        config=SpeculativeConfig(mode="dflash2", max_draft_tokens=5, enable_tau_guard=False),
        dflash2_drafter=drafter,
    )
    res = decoder.generate(prompt_ids, max_tokens=max_tokens, temperature=0.0, kv_cache=spec_cache)

    assert res["token_ids"] == ref_tokens
    assert res["stats"].dflash2_draft_steps >= 1
    assert res["completion_tokens"] == max_tokens
    # Target KV cache and DFlash2 ring logical length must stay in exact sync after all rollbacks.
    expected_kv_len = len(prompt_ids) + max_tokens - 1
    assert spec_cache.get_seq_length(0) == expected_kv_len
    assert drafter.seq_len == expected_kv_len
    assert drafter.valid_len == cfg.window_size  # rolled cleanly past window_size=12


def test_dspark_bucket_scheduler_selection_and_m1_fallback():
    # 1. High acceptance + cheap M=8 verify -> selects M=8.
    sched_fast_m8 = DSparkBucketScheduler(
        sps_by_bucket={1: 100.0, 2: 98.0, 4: 95.0, 8: 90.0},
        ema_decay=0.5,
        init_accept_prob=0.9,
    )
    for _ in range(12):
        sched_fast_m8.observe(k_drafted=7, n_accepted=6)
    assert sched_fast_m8.select_bucket() == 8
    assert sched_fast_m8.expected_throughput(8) > sched_fast_m8.expected_throughput(4)

    # 2. When M=8 slows down steeply, scheduler switches down to M=4.
    sched_slow_m8 = DSparkBucketScheduler(
        sps_by_bucket={1: 100.0, 2: 96.0, 4: 88.0, 8: 35.0},
        ema_decay=0.5,
        init_accept_prob=0.85,
    )
    for _ in range(12):
        sched_slow_m8.observe(k_drafted=7, n_accepted=5)
    assert sched_slow_m8.select_bucket() == 4
    assert sched_slow_m8.expected_throughput(4) > sched_slow_m8.expected_throughput(8)
    assert sched_slow_m8.expected_throughput(4) > sched_slow_m8.sps_by_bucket[1]

    # 3. Low acceptance -> E[tau(M)] * SPS(M) <= SPS(1) -> automatically drops to M=1.
    sched_low_acc = DSparkBucketScheduler(
        sps_by_bucket={1: 100.0, 2: 90.0, 4: 80.0, 8: 60.0},
        ema_decay=0.5,
        init_accept_prob=0.5,
    )
    for _ in range(15):
        sched_low_acc.observe(k_drafted=3, n_accepted=0)
    assert sched_low_acc.select_bucket() == 1
    assert sched_low_acc.select_draft_k() == 0
    for m in (2, 4, 8):
        assert sched_low_acc.expected_throughput(m) <= sched_low_acc.sps_by_bucket[1]

    # 4. profile_sps helper measures monotonically slower synthetic latencies.
    def _fake_step(m: int) -> None:
        time.sleep(0.0005 * m)

    measured = profile_sps(_fake_step, buckets=(1, 2, 4), warmup=1, iters=3)
    assert set(measured.keys()) == {1, 2, 4}
    assert measured[1] > measured[4] > 0.0
    from_prof = DSparkBucketScheduler.from_profiler(_fake_step, buckets=(1, 2, 4), warmup=0, iters=2)
    assert from_prof.buckets == (1, 2, 4)

    # 5. Sequential Temperature Scaling softens overconfident draft probabilities on repeated rejections.
    sched_sts = DSparkBucketScheduler(
        sps_by_bucket={1: 100.0, 2: 92.0, 4: 85.0, 8: 70.0},
        use_temp_scaling=True,
        temperature=1.0,
        temp_lr=0.2,
    )
    init_surv = sched_sts.survival_probs(max_k=3, draft_confidences=[0.95, 0.95, 0.95])
    for _ in range(25):
        sched_sts.observe(k_drafted=3, n_accepted=0, draft_confidences=[0.95, 0.95, 0.95])
    assert sched_sts.temperature > 1.5
    post_surv = sched_sts.survival_probs(max_k=3, draft_confidences=[0.95, 0.95, 0.95])
    assert post_surv[0] < init_surv[0]

    # 6. End-to-end SpeculativeDecoder with DSparkBucketScheduler preserves lossless greedy parity.
    model = _make_tiny_llama(seed=41, vocab_size=32, hidden_size=64)
    prompt_ids = [1, 2, 3, 4, 2, 3, 4]
    ref_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=5)
    ref_tokens = _greedy_m1_decode(model, prompt_ids, max_tokens=12, kv_cache=ref_cache)
    spec_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=5)
    decoder = SpeculativeDecoder(
        model=model,
        config=SpeculativeConfig(mode="suffix", max_draft_tokens=7, enable_tau_guard=False),
        bucket_scheduler=DSparkBucketScheduler(sps_by_bucket={1: 100.0, 2: 95.0, 4: 90.0, 8: 85.0}),
    )
    res = decoder.generate(prompt_ids, max_tokens=12, temperature=0.0, kv_cache=spec_cache)
    assert res["token_ids"] == ref_tokens


def test_verify_greedy_vectorized_parity_across_all_accept_counts_and_masks():
    torch.manual_seed(303)
    vocab = 20
    k = 6
    target_logits = torch.randn(k + 1, vocab)
    true_toks = torch.argmax(target_logits, dim=-1)

    # Exact parity for every accept count 0..k.
    for expected_acc in range(k + 1):
        draft = true_toks[:k].clone()
        if expected_acc < k:
            draft[expected_acc] = (int(true_toks[expected_acc].item()) + 1) % vocab
            # Even if later draft tokens match, prefix acceptance must stop at expected_acc.
        n_acc, bonus, t_toks = verify_greedy_vectorized(target_logits, draft)
        assert isinstance(n_acc, torch.Tensor) and n_acc.ndim == 0
        assert isinstance(bonus, torch.Tensor) and bonus.ndim == 0
        assert int(n_acc.item()) == expected_acc
        assert int(bonus.item()) == int(true_toks[expected_acc].item())
        torch.testing.assert_close(t_toks, true_toks)

    # Padded valid_mask: all draft tokens match target, but only first 3 are valid.
    valid_mask = torch.tensor([True, True, True, False, False, False])
    n_acc_m, bonus_m, _ = verify_greedy_vectorized(target_logits, true_toks[:k], valid_mask=valid_mask)
    assert int(n_acc_m.item()) == 3
    assert int(bonus_m.item()) == int(true_toks[3].item())

    # Empty draft k=0 edge case.
    n_acc_0, bonus_0, _ = verify_greedy_vectorized(target_logits[:1], torch.empty((0,), dtype=torch.long))
    assert int(n_acc_0.item()) == 0
    assert int(bonus_0.item()) == int(true_toks[0].item())

    # Batched [B, k + 1, V] parity check.
    b_logits = torch.randn(3, k + 1, vocab)
    b_true = torch.argmax(b_logits, dim=-1)
    b_draft = b_true[:, :k].clone()
    b_draft[0, 0] = (b_true[0, 0] + 1) % vocab  # accept 0
    b_draft[1, 3] = (b_true[1, 3] + 1) % vocab  # accept 3
    # batch 2 accepts all 6
    b_acc, b_bonus, _ = verify_greedy_vectorized(b_logits, b_draft)
    assert b_acc.tolist() == [0, 3, 6]
    assert b_bonus.tolist() == [int(b_true[0, 0]), int(b_true[1, 3]), int(b_true[2, 6])]


def test_verify_rejection_vectorized_parity_masks_and_exact_distribution():
    torch.manual_seed(404)
    vocab = 8
    k = 4
    p_logits = torch.randn(k + 1, vocab)
    q_logits = torch.randn(k, vocab)
    p = F.softmax(p_logits, dim=-1)
    q = F.softmax(q_logits, dim=-1)
    draft_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)

    # Test every accept count 0..k by controlling rand_u relative to exact p[i, d]/q[i, d].
    accept_ratios = [min(1.0, float(p[i, draft_ids[i]]) / float(q[i, draft_ids[i]])) for i in range(k)]
    for expected_acc in range(k + 1):
        u_vals = []
        for i in range(k):
            if i < expected_acc:
                u_vals.append(max(0.0, accept_ratios[i] * 0.5))
            else:
                u_vals.append(min(0.999999, accept_ratios[i] + (1.0 - accept_ratios[i]) * 0.5 + 1e-4))
        # Ensure rejection slot actually has accept_ratio < 1.0 by scaling p/q if needed.
        p_case = p.clone()
        q_case = q.clone()
        if expected_acc < k:
            d_rej = int(draft_ids[expected_acc].item())
            # Guarantee q[rej, d_rej] > p[rej, d_rej] so ratio < 1 and residual is non-empty.
            p_case[expected_acc] = torch.full((vocab,), 0.05)
            p_case[expected_acc, (d_rej + 1) % vocab] = 1.0 - 0.05 * (vocab - 1)
            q_case[expected_acc] = torch.full((vocab,), 0.05)
            q_case[expected_acc, d_rej] = 1.0 - 0.05 * (vocab - 1)
            u_vals[expected_acc] = 0.99

        rand_u = torch.tensor(u_vals, dtype=torch.float32)
        n_acc, tok = verify_rejection_vectorized(
            p_case,
            draft_ids,
            q_case,
            rand_u=rand_u,
            sample_u=torch.tensor(0.5),
        )
        assert int(n_acc.item()) == expected_acc

        # Scalar reference check for the resampled or bonus token with exact same sample_u=0.5.
        if expected_acc < k:
            res = torch.clamp(p_case[expected_acc] - q_case[expected_acc], min=0.0)
            dist = res / res.sum()
        else:
            dist = p_case[k]
        cdf = torch.cumsum(dist, dim=-1)
        cdf[-1] = 1.0
        ref_tok = int(torch.searchsorted(cdf, torch.tensor(0.5), right=False).item())
        assert int(tok.item()) == ref_tok

    # Padded valid_mask: 2 real drafts accepted, slots 2..3 masked out -> must sample bonus from p[2],
    # NOT residual clamp(p[2] - q[2]).
    p_pad = torch.zeros(k + 1, vocab)
    p_pad[:, 0] = 1.0
    p_pad[2, :] = 0.0
    p_pad[2, 7] = 1.0  # bonus token at slot 2 is deterministically 7
    q_pad = torch.zeros(k, vocab)
    q_pad[:, 0] = 1.0
    q_pad[2, :] = 0.0
    q_pad[2, 7] = 1.0  # identical q[2] so residual would be 0 if wrongly treated as rejection
    n_pad, tok_pad = verify_rejection_vectorized(
        p_pad,
        torch.zeros(k, dtype=torch.long),
        q_pad,
        rand_u=torch.zeros(k),
        valid_mask=torch.tensor([True, True, False, False]),
    )
    assert int(n_pad.item()) == 2
    assert int(tok_pad.item()) == 7

    # Monte Carlo distribution exactness test: emitted first token must match p[0] exactly.
    p_mc = F.softmax(torch.tensor([[2.2, 1.1, 0.4, -0.5, 1.3], [0.0, 0.0, 0.0, 0.0, 0.0]]), dim=-1)
    q_mc = torch.tensor([[0.45, 0.25, 0.20, 0.10, 0.0]], dtype=torch.float32)  # token 4 has q=0!
    n_trials = 5000
    rng = torch.Generator().manual_seed(777)
    d_draws = torch.multinomial(q_mc[0], n_trials, replacement=True, generator=rng)
    p_batch = p_mc.unsqueeze(0).expand(n_trials, 2, 5)
    q_batch = q_mc.unsqueeze(0).expand(n_trials, 1, 5)
    n_acc_b, next_tok_b = verify_rejection_vectorized(p_batch, d_draws.unsqueeze(1), q_batch, rng=rng)
    emitted = torch.where(n_acc_b == 1, d_draws, next_tok_b)
    empirical = torch.bincount(emitted, minlength=5).to(torch.float32) / float(n_trials)
    max_err = float((empirical - p_mc[0]).abs().max().item())
    assert max_err < 0.025, f"empirical {empirical.tolist()} diverged from target {p_mc[0].tolist()}"


def test_native_mtp_self_attn_kv_rollback_pre_norm_and_fr_spec_shortlist_prob():
    torch.manual_seed(505)
    h_dim = 32
    vocab = 32
    inter = 64

    embed = nn.Embedding(vocab, h_dim)
    lm_head = nn.Linear(h_dim, vocab, bias=False)

    # Build MTP state_dict WITH 1-layer causal self-attention weights + SwiGLU FFN.
    mtp_sd_attn = {
        "model.mtp.0.enorm.weight": torch.ones(h_dim),
        "model.mtp.0.hnorm.weight": torch.ones(h_dim),
        "model.mtp.0.eh_proj.weight": torch.randn(h_dim, h_dim * 2) * 0.2,
        "model.mtp.0.input_layernorm.weight": torch.ones(h_dim),
        "model.mtp.0.self_attn.q_proj.weight": torch.randn(h_dim, h_dim) * 0.2,
        "model.mtp.0.self_attn.k_proj.weight": torch.randn(h_dim // 2, h_dim) * 0.2,
        "model.mtp.0.self_attn.v_proj.weight": torch.randn(h_dim // 2, h_dim) * 0.2,
        "model.mtp.0.self_attn.o_proj.weight": torch.randn(h_dim, h_dim) * 0.2,
        "model.mtp.0.post_attention_layernorm.weight": torch.ones(h_dim),
        "model.mtp.0.mlp.gate_proj.weight": torch.randn(inter, h_dim) * 0.2,
        "model.mtp.0.mlp.up_proj.weight": torch.randn(inter, h_dim) * 0.2,
        "model.mtp.0.mlp.down_proj.weight": torch.randn(h_dim, inter) * 0.2,
        "model.mtp.0.norm.weight": torch.ones(h_dim),
    }
    drafter_attn = NativeMTPDrafter(
        mtp_state_dict=mtp_sd_attn,
        embed_tokens=embed,
        lm_head=lm_head,
        max_seq_len=64,
    )
    assert drafter_attn.has_kv_cache
    assert drafter_attn.kv_seq_len == 0

    h0 = torch.randn(1, 1, h_dim)
    h1 = torch.randn(1, 1, h_dim)
    with torch.no_grad():
        nh0, _ = drafter_attn.step_hidden(token_id=2, prev_hidden=h0)
        assert drafter_attn.kv_seq_len == 1
        nh1_first, _ = drafter_attn.step_hidden(token_id=5, prev_hidden=h1)
        assert drafter_attn.kv_seq_len == 2

        # Roll back KV cache to length 1 and replay step 1: must match bit-for-bit!
        drafter_attn.crop(1)
        assert drafter_attn.kv_seq_len == 1
        nh1_replay, _ = drafter_attn.step_hidden(token_id=5, prev_hidden=h1)
        torch.testing.assert_close(nh1_replay, nh1_first, atol=0.0, rtol=0.0)

        # Reset KV cache and run step 1 without step 0 in KV: output must differ (proving KV attention is active).
        drafter_attn.reset()
        assert drafter_attn.kv_seq_len == 0
        nh1_no_ctx, _ = drafter_attn.step_hidden(token_id=5, prev_hidden=h1)
        assert float((nh1_no_ctx - nh1_first).abs().max().item()) > 1e-4

    # Verify exact backward compatibility when ONLY FFN weights are passed (no self_attn).
    mtp_sd_ffn_only = {k: v for k, v in mtp_sd_attn.items() if "self_attn" not in k and "input_layernorm" not in k}
    drafter_ffn = NativeMTPDrafter(mtp_state_dict=mtp_sd_ffn_only, embed_tokens=embed, lm_head=lm_head)
    assert not drafter_ffn.has_kv_cache
    assert drafter_ffn.kv_seq_len == 0
    assert len(drafter_ffn.propose(last_token_id=2, last_hidden=h0, k=3)) == 3

    # Verify pre_norm_hidden=True captures exact pre-final-norm hidden state on LlamaForCausalLM.
    llama = _make_tiny_llama(seed=61, vocab_size=32, hidden_size=h_dim)
    drafter_prenorm = NativeMTPDrafter(
        model=llama,
        mtp_state_dict=mtp_sd_attn,
        pre_norm_hidden=True,
    )
    captured_direct: list[torch.Tensor] = []

    def _capture_hook(_mod, args):
        captured_direct.append(args[0].detach().clone())

    h_hook = llama.model.norm.register_forward_pre_hook(_capture_hook)
    try:
        inp = torch.tensor([[1, 4, 7, 10]], dtype=torch.long)
        with torch.no_grad(), drafter_prenorm.tap_pre_norm_hidden(llama):
            out = llama(inp, output_hidden_states=True)
            tapped = drafter_prenorm.extract_hidden(out)
    finally:
        h_hook.remove()

    assert tapped is not None
    torch.testing.assert_close(tapped, captured_direct[0], atol=0.0, rtol=0.0)
    # Pre-norm hidden state must differ from post-final-norm hidden_states[-1].
    assert float((tapped - out.hidden_states[-1]).abs().max().item()) > 1e-3

    # Lossless greedy parity inside SpeculativeDecoder with stateful self-attn MTP + pre_norm_hidden=True.
    prompt_ids = [1, 3, 5, 7, 9]
    ref_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=13)
    ref_tokens = _greedy_m1_decode(llama, prompt_ids, max_tokens=14, kv_cache=ref_cache)
    spec_cache = IsoQuantHFCache(max_seq_len=64, backend="e8", seed=13)
    decoder = SpeculativeDecoder(
        model=llama,
        config=SpeculativeConfig(mode="mtp", mtp_draft_tokens=3, enable_tau_guard=False, pre_norm_hidden=True),
        mtp_drafter=drafter_prenorm,
    )
    res = decoder.generate(prompt_ids, max_tokens=14, temperature=0.0, kv_cache=spec_cache)
    assert res["token_ids"] == ref_tokens

    # FRSpecVocabHead.shortlist_prob: O(1) lookup without expanding full [V], and zero full expansion on accept.
    full_lm = nn.Linear(h_dim, 128, bias=False)
    top_ids = [5, 10, 20, 40, 80]
    fr_head = FRSpecVocabHead(full_lm, top_token_ids=top_ids)
    sub_probs = torch.tensor([0.35, 0.25, 0.20, 0.15, 0.05], dtype=torch.float32)

    assert fr_head.shortlist_prob(sub_probs, 20) == pytest.approx(0.20)
    assert fr_head.shortlist_prob(sub_probs, 99) == 0.0  # out-of-shortlist
    assert fr_head.shortlist_prob(sub_probs, -1) == 0.0
    vec_probs = fr_head.shortlist_prob(sub_probs, torch.tensor([5, 99, 80, 10]))
    torch.testing.assert_close(vec_probs, torch.tensor([0.35, 0.0, 0.05, 0.25]))

    # Verify stochastic acceptance never expands to full [V] when draft is accepted,
    # and only expands on an actual rejection step.
    expand_calls = 0

    class _TrackedDraftDist(_DraftDistribution):
        def to_full_probs(self, full_vocab_size: int, device: torch.device) -> torch.Tensor:
            nonlocal expand_calls
            expand_calls += 1
            return super().to_full_probs(full_vocab_size, device)

    # Case 1: target strongly prefers token 5 (p[5] ~ 1.0 > q[5] = 0.35) -> always accepted, 0 expansions!
    accept_logits = torch.full((2, 128), -20.0)
    accept_logits[0, 5] = 20.0
    accept_logits[1, 10] = 20.0
    dist_accept = _TrackedDraftDist(
        token_id=5,
        prob_of_token=float(fr_head.shortlist_prob(sub_probs, 5)),
        sub_probs=sub_probs,
        top_token_ids=fr_head.top_token_ids,
        fr_spec_head=fr_head,
    )
    accepted, bonus, n_acc, _ = _verify_draft_step(
        target_logits=accept_logits,
        draft_tokens=[5],
        draft_dists=[dist_accept],
        temperature=1.0,
        top_p=1.0,
        valid_vocab_size=None,
        rng=torch.Generator().manual_seed(1),
        relaxed_thinking=False,
        relaxed_topk=5,
        relaxed_delta=0.6,
        think_tracker=None,
    )
    assert n_acc == 1 and accepted == [5] and bonus == 10
    assert expand_calls == 0

    # Case 2: target strongly prefers out-of-shortlist token 99 (p[5] ~ 0) -> rejected, expands once!
    reject_logits = torch.full((2, 128), -20.0)
    reject_logits[0, 99] = 20.0
    reject_logits[1, 10] = 20.0
    accepted2, corr2, n_acc2, _ = _verify_draft_step(
        target_logits=reject_logits,
        draft_tokens=[5],
        draft_dists=[dist_accept],
        temperature=1.0,
        top_p=1.0,
        valid_vocab_size=None,
        rng=torch.Generator().manual_seed(1),
        relaxed_thinking=False,
        relaxed_topk=5,
        relaxed_delta=0.6,
        think_tracker=None,
    )
    assert n_acc2 == 0 and accepted2 == [] and corr2 == 99
    assert expand_calls == 1
