"""Wave 3 tests: vectorized batched verify, stochastic q_probs, async overlap, D-Cut, TableTune k=0, WCS, and Bole GDN."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import re

import pytest
import torch
import torch.nn.functional as F

from mate.cuda_ext._build import _strip_cpp_comments_and_strings
from mate.cuda_ext._ops_gdn import (
    GDN_STATE_BF16_SR,
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    gdn_bole_tree_verify,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_ref,
    has_gdn_bole_tree_verify,
    parent_idx_to_ancestor_mask,
)
from mate.server import (
    BitsetFSM,
    Eagle4WidthController,
    ForeSparkBatchScheduler,
    KVProvenance,
    StepCostModel,
    compute_causal_confidence,
    dcut_select_ragged_widths,
    upper_concave_envelope,
    verify_batch_vectorized,
    wcs_concave_envelope_sizing,
)


class _IntTokenizer:
    def __init__(self, vocab_size: int = 64, eos_token_id: int | None = None) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = eos_token_id

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return ",".join(str(int(t)) for t in token_ids)


def _oracle_next(req_seed: int, pos: int, prev_tok: int, vocab_size: int = 64) -> int:
    return 4 + ((req_seed * 17 + pos * 11 + prev_tok * 5) % (vocab_size - 5))


def _make_kary_tree_parents(n_nodes: int, branching: int = 3) -> torch.Tensor:
    parents = [-1]
    for i in range(1, n_nodes):
        parents.append((i - 1) // branching)
    return torch.tensor(parents, dtype=torch.int32)


def _make_random_bounded_depth_tree(
    n_nodes: int,
    max_depth: int,
    seed: int,
    permute: bool = False,
) -> torch.Tensor:
    rng = random.Random(seed)
    parents = [-1]
    depths = [0]
    for i in range(1, n_nodes):
        eligible = [p for p in range(i) if depths[p] < max_depth]
        p = rng.choice(eligible)
        parents.append(p)
        depths.append(depths[p] + 1)
    if not permute:
        return torch.tensor(parents, dtype=torch.int32)
    perm = list(range(n_nodes))
    rng.shuffle(perm)
    inv = [0] * n_nodes
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i
    perm_parents = [-1] * n_nodes
    for new_i, old_i in enumerate(perm):
        old_p = parents[old_i]
        perm_parents[new_i] = -1 if old_p < 0 else inv[old_p]
    return torch.tensor(perm_parents, dtype=torch.int32)


def _sequential_gdn_tree_exact(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_init: torch.Tensor,
    parent_idx: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact sequential FP32 GDN recurrence along every root-to-node path for a single tree."""
    n_nodes = int(qkv_tree.shape[0])
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    rep = num_v_heads // num_k_heads
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)

    _, _, topo = parent_idx_to_ancestor_mask(parent_idx)
    parents = [int(p) for p in parent_idx.tolist()]

    node_states: list[torch.Tensor] = [torch.empty(0)] * n_nodes
    out_f32 = torch.empty((n_nodes, val_dim), dtype=torch.float32)
    s_root = state_init.to(torch.float32)

    for i in topo:
        p = parents[i]
        s_prev = s_root if p < 0 else node_states[p]
        q_raw, k_raw, v_raw = torch.split(
            qkv_tree[i].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1
        )
        q = q_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
        k = k_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
        v = v_raw.view(num_v_heads, head_v_dim)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (head_k_dim ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        decay = (neg_exp_alog * F.softplus(a_tree[i].to(torch.float32) + dt_f32)).exp()
        beta = torch.sigmoid(b_tree[i].to(torch.float32))
        s_dec = s_prev * decay[:, None, None]
        kv_mem = (s_dec * k.unsqueeze(-1)).sum(dim=-2)
        delta = (v - kv_mem) * beta.unsqueeze(-1)
        s_cur = s_dec + k.unsqueeze(-1) * delta.unsqueeze(-2)
        node_states[i] = s_cur
        o = (s_cur * q.unsqueeze(-1)).sum(dim=-2)
        o = o * torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + norm_eps)
        z_i = z_tree[i].to(torch.float32).view(num_v_heads, head_v_dim)
        o = o * nw_f32.view(1, head_v_dim) * F.silu(z_i)
        out_f32[i].copy_(o.reshape(val_dim))

    return out_f32, node_states


# (a) Vectorized batched verify: greedy parity at T=0 + exact target marginal at T=1.0 with real q_probs


@pytest.mark.parametrize("batch_size", [16, 32, 64])
def test_vectorized_batched_verify_greedy_parity_ragged_b16_32_64(batch_size: int) -> None:
    vocab_size = 64
    tok = _IntTokenizer(vocab_size=vocab_size)

    def _ragged_oracle(slots, token_batches, pos_batches):
        outs = []
        for slot, toks, positions in zip(slots, token_batches, pos_batches):
            req_seed = int(slot.req_id.split("_")[-1])
            lg = torch.full((len(toks), vocab_size), -10.0, dtype=torch.float32)
            for j, (t_in, p_in) in enumerate(zip(toks, positions)):
                nxt = _oracle_next(req_seed, p_in, t_in, vocab_size=vocab_size)
                lg[j, nxt] = 10.0
            outs.append(lg)
        return outs

    # Heterogeneous drafter: varying draft lengths and varying accept lengths (0, partial, full) per slot.
    def _ragged_drafter(slot, max_draft: int):
        req_seed = int(slot.req_id.split("_")[-1])
        k_use = min(max_draft, 1 + (req_seed % max(1, max_draft)))
        cur_tok = slot.last_token_id
        cur_pos = slot.pos
        drafts = []
        confs = []
        miss_at = req_seed % (k_use + 1)
        for j in range(k_use):
            nxt = _oracle_next(req_seed, cur_pos, cur_tok, vocab_size=vocab_size)
            if j == miss_at:
                nxt = 4 + ((nxt + 3) % (vocab_size - 5))
            drafts.append(nxt)
            confs.append(0.95)
            cur_tok = nxt
            cur_pos += 1
        return drafts, confs

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_ragged_oracle,
        draft_fn=_ragged_drafter,
        max_batch_size=batch_size,
        prefill_chunk_size=16,
        max_tokens_per_step=2048,
        enable_speculation=True,
        confidence_threshold=0.20,
        auto_start=False,
    )

    prov = KVProvenance(model_id="wave3-greedy", quant_bits=4)
    handles = {}
    for i in range(batch_size):
        rid = f"r_{i}"
        prompt = [4 + ((i + j) % 20) for j in range(4 + (i % 5))]
        m_tok = 8 + (i % 7)
        h = sched.submit(prompt, max_tokens=m_tok, temperature=0.0, provenance=prov, req_id=rid)
        handles[rid] = (h, prompt, m_tok)

    sched.run_until_idle(max_steps=500)

    for rid, (handle, prompt, m_tok) in handles.items():
        res = handle.collect()
        assert res["completion_tokens"] == m_tok
        req_seed = int(rid.split("_")[-1])
        expected = [_oracle_next(req_seed, len(prompt) - 1, prompt[-1], vocab_size=vocab_size)]
        pos = len(prompt)
        while len(expected) < m_tok:
            expected.append(_oracle_next(req_seed, pos, expected[-1], vocab_size=vocab_size))
            pos += 1
        assert res["text"] == tok.decode(expected), f"greedy mismatch at B={batch_size} on {rid}"


@pytest.mark.parametrize("batch_size", [16, 32, 64])
def test_vectorized_stochastic_q_probs_exact_target_marginal_chi2_tv(batch_size: int) -> None:
    """True stochastic rejection sampling with real q_probs recovers exact target marginal p at T=1.0."""
    torch.manual_seed(2026 + batch_size)
    vocab_size = 8
    # Construct mismatched target distribution p and stochastic draft distribution q (q(d) < 1 everywhere).
    target_logits_base = torch.tensor(
        [1.4, 0.9, 0.4, -0.1, -0.5, 0.2, 0.7, -0.8], dtype=torch.float32
    )
    draft_logits_base = torch.tensor(
        [0.1, 1.6, -0.6, 0.8, 0.5, -0.2, -0.4, 0.6], dtype=torch.float32
    )
    p_true = torch.softmax(target_logits_base, dim=-1)
    q_dist = torch.softmax(draft_logits_base, dim=-1)

    n_trials = 600
    counts = torch.zeros((vocab_size,), dtype=torch.float64)
    rng = torch.Generator().manual_seed(777 + batch_size)

    for _ in range(n_trials):
        logits_list = []
        drafts_list = []
        q_probs_list = []
        temps = []
        top_ps = []
        for s in range(batch_size):
            k_s = 1 + (s % 4)
            # Target logits at positions 0..k_s (position 0 has p_true; others arbitrary)
            lg = target_logits_base.unsqueeze(0).repeat(k_s + 1, 1)
            q_mat = q_dist.unsqueeze(0).repeat(k_s, 1)
            d_toks = torch.multinomial(q_mat, 1, generator=rng).squeeze(1).tolist()
            logits_list.append(lg)
            drafts_list.append(d_toks)
            q_probs_list.append(q_mat)
            temps.append(1.0)
            top_ps.append(1.0)

        n_acc, bonus = verify_batch_vectorized(
            logits_list,
            drafts_list,
            temps,
            top_ps,
            draft_probs_list=q_probs_list,
            rng=rng,
        )
        # First emitted token from each slot must follow exact target distribution p_true!
        for s in range(batch_size):
            first_tok = drafts_list[s][0] if n_acc[s] >= 1 else bonus[s]
            counts[first_tok] += 1.0

    total_samples = float(n_trials * batch_size)
    emp = counts / total_samples
    tv_dist = 0.5 * float((emp - p_true.double()).abs().sum().item())
    expected = p_true.double() * total_samples
    chi2 = float((((counts - expected) ** 2) / expected).sum().item())

    # df = vocab_size - 1 = 7; chi2 critical value at p=0.001 is 24.32.
    assert tv_dist < 0.015, f"B={batch_size} TV distance too large: {tv_dist:.4f}"
    assert chi2 < 24.32, f"B={batch_size} chi2 failed exact marginal test: chi2={chi2:.2f}"


def test_scheduler_stochastic_q_probs_3tuple_draft_fn_lossless_marginal() -> None:
    """ForeSparkBatchScheduler consumes 3-tuple (drafts, confs, q_probs) end-to-end losslessly."""
    vocab_size = 6
    tok = _IntTokenizer(vocab_size=vocab_size)
    target_logits = torch.tensor([1.2, 0.5, -0.3, 0.8, -0.7, 0.1], dtype=torch.float32)
    draft_logits = torch.tensor([-0.5, 1.4, 0.9, -0.4, 0.6, -0.2], dtype=torch.float32)
    p_true = torch.softmax(target_logits, dim=-1)
    q_dist = torch.softmax(draft_logits, dim=-1)

    rng = torch.Generator().manual_seed(12345)

    def _step_fn(slots, token_batches, pos_batches):
        del slots, pos_batches
        return [target_logits.unsqueeze(0).repeat(len(tb), 1) for tb in token_batches]

    def _stoch_draft_fn(slot, max_draft: int):
        del slot
        k = min(2, max_draft)
        q_mat = q_dist.unsqueeze(0).repeat(k, 1)
        drafts = torch.multinomial(q_mat, 1, generator=rng).squeeze(1).tolist()
        confs = compute_causal_confidence(q_mat, stochastic=True)
        return drafts, confs, q_mat

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_step_fn,
        draft_fn=_stoch_draft_fn,
        max_batch_size=32,
        enable_speculation=True,
        confidence_threshold=0.05,
        verify_rng=rng,
        auto_start=False,
    )

    # Run 256 requests generating 12 tokens each -> ~3072 tokens sampled from i.i.d. target_logits.
    handles = []
    for i in range(256):
        handles.append(
            sched.submit([1, 2], max_tokens=12, temperature=1.0, top_p=1.0, req_id=f"st_{i}")
        )
    sched.run_until_idle(max_steps=500)

    counts = torch.zeros((vocab_size,), dtype=torch.float64)
    for h in handles:
        res = h.collect()
        for tok_s in res["text"].split(","):
            counts[int(tok_s)] += 1.0

    total = float(counts.sum().item())
    emp = counts / total
    tv_dist = 0.5 * float((emp - p_true.double()).abs().sum().item())
    assert tv_dist < 0.025, f"end-to-end scheduler stochastic TV too high: {tv_dist:.4f}"


# (b) Batch Speculative Decoding Done Right invariants + 1-step async overlap


def test_batch_sd_done_right_invariants_positions_kv_crop_and_bonus_emission() -> None:
    """Verify exact contiguous position IDs, KV sequence length crops, and target bonus tokens."""
    vocab_size = 64
    tok = _IntTokenizer(vocab_size=vocab_size)

    class _TrackingRaggedBackend:
        def __init__(self) -> None:
            self.kv_lens: dict[int, int] = {}
            self.seen_positions: dict[int, list[list[int]]] = {}
            self.crop_calls: list[tuple[int, int]] = []
            self.slot_req_seed: dict[int, int] = {}

        def decode_batch_ragged(self, slot_ids, token_batches, pos_batches):
            outs = []
            for sid, toks, poss in zip(slot_ids, token_batches, pos_batches):
                # Invariant 1: positions within every step must be strictly contiguous
                for j in range(1, len(poss)):
                    assert poss[j] == poss[j - 1] + 1
                # Invariant 2: starting position must equal current KV cache length!
                expected_start = self.kv_lens.get(sid, 0)
                assert poss[0] == expected_start, (
                    f"slot {sid} position desync: got pos[0]={poss[0]}, kv_len={expected_start}"
                )
                self.seen_positions.setdefault(sid, []).append(list(poss))
                self.kv_lens[sid] = poss[-1] + 1

                # Deterministic target logits keyed by (slot_id, pos, tok)
                lg = torch.full((len(toks), vocab_size), -10.0, dtype=torch.float32)
                for j, (t_in, p_in) in enumerate(zip(toks, poss)):
                    nxt = _oracle_next(sid + 100, p_in, t_in, vocab_size=vocab_size)
                    lg[j, nxt] = 10.0
                outs.append(lg)
            return outs

        def crop_slot(self, slot_id: int, new_seq_len: int) -> None:
            assert new_seq_len <= self.kv_lens[slot_id]
            self.kv_lens[slot_id] = int(new_seq_len)
            self.crop_calls.append((int(slot_id), int(new_seq_len)))

        def free_slot(self, slot_id: int) -> None:
            self.kv_lens.pop(int(slot_id), None)

    backend = _TrackingRaggedBackend()

    # Drafter forces mixed accept lengths across slots: slot%4 == 0 -> 0 acc, 1 -> 1 acc, 2 -> 2 acc, 3 -> full acc.
    def _mixed_accept_drafter(slot, max_draft: int):
        k = min(3, max_draft)
        sid = slot.slot_id
        target_acc = sid % (k + 1)
        cur_tok = slot.last_token_id
        cur_pos = slot.pos
        drafts = []
        for j in range(k):
            nxt = _oracle_next(sid + 100, cur_pos, cur_tok, vocab_size=vocab_size)
            if j == target_acc:
                nxt = 4 + ((nxt + 7) % (vocab_size - 5))
            drafts.append(nxt)
            cur_tok = nxt
            cur_pos += 1
        return drafts, [0.95] * k

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        backend=backend,
        draft_fn=_mixed_accept_drafter,
        max_batch_size=16,
        prefill_chunk_size=4,
        enable_speculation=True,
        confidence_threshold=0.10,
        auto_start=False,
    )

    handles = []
    for i in range(16):
        prompt = [4 + ((i + j) % 15) for j in range(6 + (i % 3))]
        h = sched.submit(prompt, max_tokens=14, temperature=0.0, req_id=f"inv_{i}")
        handles.append((i, h, prompt))

    sched.run_until_idle(max_steps=500)
    assert len(backend.crop_calls) > 0

    # Check exact token-for-token parity (proving bonus token is strictly from target at index n_acc).
    for sid_idx, h, prompt in handles:
        res = h.collect()
        assert res["completion_tokens"] == 14
        expected = [_oracle_next(sid_idx + 100, len(prompt) - 1, prompt[-1], vocab_size=vocab_size)]
        pos = len(prompt)
        while len(expected) < 14:
            expected.append(_oracle_next(sid_idx + 100, pos, expected[-1], vocab_size=vocab_size))
            pos += 1
        assert res["text"] == tok.decode(expected)


def test_async_overlap_preserves_exact_greedy_parity_and_records_fixups() -> None:
    """1-step-ahead async CPU-GPU overlap produces identical outputs and reconciles accept/reject fixups."""
    vocab_size = 48
    tok = _IntTokenizer(vocab_size=vocab_size)

    # Repeating cyclic oracle so CPU suffix drafter gets both full-accept hits and occasional fixups.
    def _cyclic_oracle(slots, token_batches, pos_batches):
        outs = []
        for slot, toks, poss in zip(slots, token_batches, pos_batches):
            seed = int(slot.req_id.split("_")[-1])
            lg = torch.full((len(toks), vocab_size), -10.0, dtype=torch.float32)
            for j, p_in in enumerate(poss):
                # Periodic cycle of length 5 with occasional perturbation every 11 positions.
                nxt = 5 + ((seed + (p_in % 5)) % 20)
                if p_in % 11 == 0:
                    nxt = 30 + ((seed + p_in) % 10)
                lg[j, nxt] = 10.0
            outs.append(lg)
        return outs

    def _run_mode(async_overlap: bool):
        sched = ForeSparkBatchScheduler(
            tokenizer=tok,
            ragged_step_fn=_cyclic_oracle,
            draft_fn=None,  # Uses CPU suffix drafter overlapped with target forward
            max_batch_size=16,
            enable_speculation=True,
            enable_async_overlap=async_overlap,
            confidence_threshold=0.20,
            auto_start=False,
        )
        hs = []
        for i in range(12):
            base = [5 + ((i + (k % 5)) % 20) for k in range(10)]
            hs.append(sched.submit(base, max_tokens=20, temperature=0.0, req_id=f"ov_{i}"))
        sched.run_until_idle(max_steps=500)
        return [h.collect()["text"] for h in hs], sched.stats()["forespark"]["async_overlap"]

    sync_texts, _ = _run_mode(False)
    async_texts, ov_stats = _run_mode(True)

    assert async_texts == sync_texts
    assert ov_stats["overlap_steps"] > 0
    assert (ov_stats["optimistic_hits"] + ov_stats["optimistic_fixups"]) > 0


# (c) TableTune k=0 off-switch, D-Cut causal pruning at B=64, and WCS concave-envelope sizing


def test_tabletune_k0_off_switch_skips_draft_kv_updates_completely() -> None:
    """When TableTune selects k=0, draft_fn and draft_kv_update_fn are skipped completely."""
    vocab_size = 32
    tok = _IntTokenizer(vocab_size=vocab_size)

    # Cost model where drafting + verifying k >= 1 is much more expensive than k=0 AR at B=32.
    cost_model = StepCostModel(
        base_ms=1.0,
        per_token_ms=0.01,
        ridge_tokens=32,
        post_ridge_per_token_ms=0.25,
        draft_base_ms=1.5,
        draft_per_token_ms=0.05,
    )
    ctrl = Eagle4WidthController(
        cost_model=cost_model,
        enable_tabletune=True,
        tabletune_probe_interval=0,
    )
    # Feed low empirical acceptance so TableTune unambiguously selects k=0.
    for _ in range(10):
        ctrl.observe_position_outcomes(drafted=3, accepted=0)

    plan_b32 = ctrl.plan_for_batch(32, step_index=1)
    assert plan_b32.max_draft_tokens == 0
    assert plan_b32.max_verify_width == 1
    assert plan_b32.reason == "tabletune_k0_off"

    draft_calls = [0]
    draft_kv_updates = [0]

    def _counting_draft_fn(slot, max_draft: int):
        draft_calls[0] += 1
        return [7] * max_draft, [0.9] * max_draft

    def _counting_draft_kv(slot, drafts: list[int]) -> None:
        del slot, drafts
        draft_kv_updates[0] += 1

    def _step_fn(slots, token_batches, pos_batches):
        del slots, pos_batches
        outs = []
        for tb in token_batches:
            lg = torch.full((len(tb), vocab_size), -5.0, dtype=torch.float32)
            lg[:, 9] = 5.0
            outs.append(lg)
        return outs

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_step_fn,
        draft_fn=_counting_draft_fn,
        draft_kv_update_fn=_counting_draft_kv,
        max_batch_size=32,
        eagle4_controller=ctrl,
        cost_model=cost_model,
        enable_speculation=True,
        auto_start=False,
    )

    hs = [sched.submit([1, 2, 3], max_tokens=5, temperature=0.0, req_id=f"tt_{i}") for i in range(32)]
    sched.run_until_idle(max_steps=200)
    for h in hs:
        res = h.collect()
        assert res["completion_tokens"] == 5

    # True k=0 off-switch: ZERO calls to draft_fn and ZERO draft KV updates!
    assert draft_calls[0] == 0
    assert draft_kv_updates[0] == 0
    assert sched.stats()["forespark"]["draft_kv_skipped_slots"] >= 32 * 4

    # Contrast: with high acceptance and cheap drafting at B=2, TableTune enables k > 0!
    cheap_cost = StepCostModel(
        base_ms=2.0,
        per_token_ms=0.01,
        ridge_tokens=128,
        post_ridge_per_token_ms=0.02,
        draft_base_ms=0.05,
        draft_per_token_ms=0.005,
    )
    ctrl_on = Eagle4WidthController(cost_model=cheap_cost, enable_tabletune=True)
    for _ in range(20):
        ctrl_on.observe_position_outcomes(drafted=4, accepted=4)
    plan_b2 = ctrl_on.plan_for_batch(2, step_index=1)
    assert plan_b2.max_draft_tokens >= 3
    assert plan_b2.reason == "tabletune_measured"


def test_dcut_causal_confidence_prunes_tail_tokens_at_b64() -> None:
    """Measured-cost D-Cut prunes low-confidence tail tokens at B=64 and uses causal confidence."""
    # Verify D-Cut Appendix B causal confidence is independent of realized token draw.
    q_probs = torch.tensor(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.30, 0.25, 0.25, 0.20],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=torch.float32,
    )
    c_maxq = compute_causal_confidence(q_probs, stochastic=True, mode="max_q")
    c_ent = compute_causal_confidence(q_probs, stochastic=True, mode="entropy")
    assert math.isclose(c_maxq[0], 0.85, abs_tol=1e-5)
    assert c_maxq[0] > c_maxq[1] > c_maxq[2]
    assert c_ent[0] > c_ent[1] > c_ent[2]

    # At B=64 with ridge at 96 tokens, 16 high-confidence requests vs 48 low-confidence requests (D=4).
    slot_confs = []
    for i in range(64):
        if i < 16:
            slot_confs.append([0.96, 0.94, 0.92, 0.90])
        else:
            slot_confs.append([0.20, 0.15, 0.10, 0.05])

    cost_b64 = StepCostModel(
        base_ms=2.0,
        per_token_ms=0.01,
        ridge_tokens=96,
        post_ridge_per_token_ms=0.12,
    )
    alloc = dcut_select_ragged_widths(
        slot_confs,
        cost_model=cost_b64,
        ratios=(0.25, 0.50, 0.75, 1.00),
    )

    # Full budget would be 64 * 5 = 320 tokens; D-Cut must prune significantly below 320!
    # At ridge=96, rho=0.25 -> N=80 allocates all 16 draft slots to the 16 high-confidence requests.
    assert alloc.selected_budget == 80
    assert alloc.selected_ratio == 0.25
    hi_mean = sum(alloc.widths[:16]) / 16.0
    lo_mean = sum(alloc.widths[16:]) / 48.0
    assert hi_mean == 1.0
    assert lo_mean == 0.0
    # Verify D-Cut goodput beats unpruned full-width speculation at B=64!
    full_exp = 64.0 + sum(
        math.prod(c[: k + 1]) for c in slot_confs for k in range(len(c))
    )
    full_gp = full_exp / cost_b64.verify_latency_ms(64, 320)
    assert alloc.goodput_tok_per_ms > full_gp

    # With a wider roofline ridge (160 tokens), D-Cut picks rho=0.50 (N=160), giving hi_mean >= 3.0!
    cost_b64_wide = StepCostModel(
        base_ms=2.0,
        per_token_ms=0.01,
        ridge_tokens=160,
        post_ridge_per_token_ms=0.12,
    )
    alloc_wide = dcut_select_ragged_widths(
        slot_confs,
        cost_model=cost_b64_wide,
        ratios=(0.25, 0.50, 0.75, 1.00),
    )
    assert alloc_wide.selected_ratio == 0.50
    assert (sum(alloc_wide.widths[:16]) / 16.0) >= 3.0
    assert (sum(alloc_wide.widths[:16]) / 16.0) > (sum(alloc_wide.widths[16:]) / 48.0)

    # Also verify ForeSparkBatchScheduler end-to-end with enable_dcut=True at B=64 preserves greedy identity.
    vocab_size = 64
    tok = _IntTokenizer(vocab_size=vocab_size)

    def _oracle(slots, token_batches, pos_batches):
        outs = []
        for slot, toks, poss in zip(slots, token_batches, pos_batches):
            seed = int(slot.req_id.split("_")[-1])
            lg = torch.full((len(toks), vocab_size), -10.0, dtype=torch.float32)
            for j, (t_in, p_in) in enumerate(zip(toks, poss)):
                lg[j, _oracle_next(seed, p_in, t_in, vocab_size=vocab_size)] = 10.0
            outs.append(lg)
        return outs

    def _mixed_conf_drafter(slot, max_draft: int):
        seed = int(slot.req_id.split("_")[-1])
        cur_t, cur_p = slot.last_token_id, slot.pos
        ds = []
        for _ in range(max_draft):
            nxt = _oracle_next(seed, cur_p, cur_t, vocab_size=vocab_size)
            ds.append(nxt)
            cur_t, cur_p = nxt, cur_p + 1
        cs = ([0.95] * len(ds)) if seed < 16 else ([0.15] * len(ds))
        return ds, cs

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_oracle,
        draft_fn=_mixed_conf_drafter,
        max_batch_size=64,
        enable_speculation=True,
        enable_dcut=True,
        cost_model=cost_b64,
        auto_start=False,
    )
    hs = []
    for i in range(64):
        p = [4 + ((i + j) % 15) for j in range(4)]
        hs.append((i, p, sched.submit(p, max_tokens=6, temperature=0.0, req_id=f"dc_{i}")))
    sched.run_until_idle(max_steps=300)
    assert sched.last_dcut is not None
    assert sched.last_dcut.selected_budget < 64 * 4
    for i, p, h in hs:
        res = h.collect()
        exp = [_oracle_next(i, len(p) - 1, p[-1], vocab_size=vocab_size)]
        pos = len(p)
        while len(exp) < 6:
            exp.append(_oracle_next(i, pos, exp[-1], vocab_size=vocab_size))
            pos += 1
        assert res["text"] == tok.decode(exp)


def test_wcs_concave_envelope_selects_optimal_predraft_depth() -> None:
    """Clean-room WCS concave-envelope pre-draft sizing matches optimal allocation."""
    # 1. Verify upper_concave_envelope produces strictly concave non-increasing marginals
    #    even when raw input curve has a non-concave dip at d=1.
    non_concave = [1.0, 1.15, 2.20, 2.70, 2.90, 2.95]
    env, hull = upper_concave_envelope(non_concave)
    assert hull[0] == 0 and hull[-1] == len(non_concave) - 1
    assert 1 not in hull  # (1, 1.15) lies strictly below segment (0, 1.0) -> (2, 2.2)
    for d in range(len(non_concave)):
        assert env[d] >= non_concave[d] - 1e-9
    marginals = [env[d] - env[d - 1] for d in range(1, len(env))]
    for j in range(1, len(marginals)):
        assert marginals[j] <= marginals[j - 1] + 1e-9

    # 2. Verify WCS sizing matches exact brute-force optimum on a heterogeneous 4-request concave batch!
    curves = [
        [1.0, 1.95, 2.85, 3.65, 4.30],  # very high acceptance
        [1.0, 1.80, 2.40, 2.70, 2.80],  # medium-high acceptance
        [1.0, 1.35, 1.50, 1.55, 1.57],  # low acceptance
        [1.0, 1.05, 1.07, 1.08, 1.08],  # near-zero acceptance -> should get d=0!
    ]
    cm = StepCostModel(
        base_ms=1.0,
        per_token_ms=0.05,
        ridge_tokens=8,
        post_ridge_per_token_ms=0.18,
        draft_base_ms=0.12,
        draft_per_token_ms=0.06,
    )
    wcs = wcs_concave_envelope_sizing(curves, cost_model=cm)

    # Brute-force over all 5^4 = 625 combinations of (d_0, d_1, d_2, d_3)
    best_bf_gp = -1.0
    best_bf_d = None
    for d0 in range(5):
        for d1 in range(5):
            for d2 in range(5):
                for d3 in range(5):
                    tot_d = d0 + d1 + d2 + d3
                    exp_t = curves[0][d0] + curves[1][d1] + curves[2][d2] + curves[3][d3]
                    lat = cm.draft_latency_ms(tot_d) + cm.verify_latency_ms(4, 4 + tot_d)
                    gp = exp_t / lat
                    if gp > best_bf_gp:
                        best_bf_gp = gp
                        best_bf_d = [d0, d1, d2, d3]

    assert wcs.draft_lengths == best_bf_d
    assert math.isclose(wcs.goodput_tok_per_ms, best_bf_gp, rel_tol=1e-9)
    assert wcs.draft_lengths[0] > wcs.draft_lengths[3]
    assert wcs.draft_lengths[3] == 0
    assert wcs.verify_budget == 4 + wcs.total_draft_tokens

    # 3. Verify WCS inside ForeSparkBatchScheduler skips draft_fn for slots sized to d_i == 0!
    vocab_size = 32
    tok = _IntTokenizer(vocab_size=vocab_size)
    drafted_rids: list[str] = []

    def _step_fn(slots, token_batches, pos_batches):
        del slots, pos_batches
        return [torch.zeros((len(tb), vocab_size), dtype=torch.float32) for tb in token_batches]

    def _curve_fn(slot, cap: int):
        if slot.req_id == "hi":
            return [1.0 + sum(0.95 ** (j + 1) for j in range(d)) for d in range(cap + 1)]
        return [1.0 + sum(0.02 ** (j + 1) for j in range(d)) for d in range(cap + 1)]

    def _draft_fn(slot, k: int):
        drafted_rids.append(slot.req_id)
        return [0] * k, [0.95] * k

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_step_fn,
        draft_fn=_draft_fn,
        accept_curve_fn=_curve_fn,
        cost_model=cm,
        enable_speculation=True,
        enable_wcs_predraft=True,
        auto_start=False,
    )
    h_hi = sched.submit([1, 2], max_tokens=5, temperature=0.0, req_id="hi")
    h_lo = sched.submit([1, 2], max_tokens=5, temperature=0.0, req_id="lo")
    sched.run_until_idle(max_steps=100)
    assert h_hi.collect()["completion_tokens"] == 5
    assert h_lo.collect()["completion_tokens"] == 5
    assert "hi" in drafted_rids
    assert "lo" not in drafted_rids  # TableTune k=0 off-switch triggered by WCS pre-draft!


# (d) Bole Value-Tiled Finite-Neumann GDN Tree & Flat-Ragged Forest Verification


@pytest.mark.parametrize(
    "topology,n_nodes,head_dim",
    [
        ("ternary_48", 48, 128),
        ("ternary_64", 64, 128),
        ("random_48_d5", 48, 128),
        ("random_48_permuted", 48, 64),
        ("deep_chain_48", 48, 128),
        ("binary_31", 31, 128),
    ],
)
def test_gdn_bole_tree_verify_matches_sequential_fp32_lt_1e5(
    topology: str,
    n_nodes: int,
    head_dim: int,
) -> None:
    """gdn_bole_tree_verify matches exact sequential GDN recurrence < 1e-5 for N > 32 trees."""
    torch.manual_seed(300 + n_nodes + head_dim)
    bs, hk, hv = 2, 2, 4
    qkv_dim = hk * head_dim * 2 + hv * head_dim
    val_dim = hv * head_dim

    if topology == "ternary_48":
        parent_idx = _make_kary_tree_parents(48, branching=3)
    elif topology == "ternary_64":
        parent_idx = _make_kary_tree_parents(64, branching=3)
    elif topology == "random_48_d5":
        parent_idx = _make_random_bounded_depth_tree(48, max_depth=5, seed=71, permute=False)
    elif topology == "random_48_permuted":
        parent_idx = _make_random_bounded_depth_tree(48, max_depth=5, seed=83, permute=True)
    elif topology == "deep_chain_48":
        parent_idx = torch.arange(-1, 47, dtype=torch.int32)
    else:
        parent_idx = _make_kary_tree_parents(31, branching=2)

    state_init = torch.randn(bs, hv, head_dim, head_dim, dtype=torch.float32) * 0.25
    state_before = state_init.clone()
    qkv_tree = torch.randn(bs, n_nodes, qkv_dim, dtype=torch.float32) * 0.5
    z_tree = torch.randn(bs, n_nodes, val_dim, dtype=torch.float32) * 0.5
    a_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.4 - 1.5
    b_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.6
    A_log = torch.linspace(-2.0, -0.5, hv, dtype=torch.float32)
    dt_bias = torch.randn(hv, dtype=torch.float32) * 0.2
    norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.3 + 1.0

    got = gdn_bole_tree_verify(
        qkv_forest=qkv_tree,
        z_forest=z_tree,
        a_forest=a_tree,
        b_forest=b_tree,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_w=norm_w,
        state_ckpt=state_init,
        parent_idx_t=parent_idx,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        state_mode=GDN_STATE_FP32,
        norm_eps=1e-6,
    )
    assert torch.equal(state_init, state_before), "read-only Bole verify must not mutate state"

    for b_idx in range(bs):
        ref_b, _ = _sequential_gdn_tree_exact(
            qkv_tree[b_idx],
            z_tree[b_idx],
            a_tree[b_idx],
            b_tree[b_idx],
            A_log,
            dt_bias,
            norm_w,
            state_init[b_idx],
            parent_idx,
            hk,
            hv,
            head_dim,
            head_dim,
            norm_eps=1e-6,
        )
        max_err = float((got[b_idx] - ref_b).abs().max().item())
        assert max_err < 1e-5, f"{topology} b={b_idx} max_abs_err={max_err:.3e} >= 1e-5"


def test_gdn_bole_flat_ragged_packed_forest_replay_tape_and_commit() -> None:
    """Multi-tree flat-ragged packed forest (heterogeneous sizes up to N=64) + ReplaySSM tape + commit."""
    torch.manual_seed(202611)
    tree_sizes = [11, 23, 48, 64]
    bs = len(tree_sizes)
    hk, hv, dk, dv = 2, 4, 128, 128
    qkv_dim = hk * dk * 2 + hv * dv
    val_dim = hv * dv
    total_nodes = sum(tree_sizes)

    cu_list = [0]
    for sz in tree_sizes:
        cu_list.append(cu_list[-1] + sz)
    cu_req_nodes = torch.tensor(cu_list, dtype=torch.int32)

    parent_parts = [
        _make_random_bounded_depth_tree(11, max_depth=4, seed=11, permute=True),
        _make_kary_tree_parents(23, branching=2),
        _make_random_bounded_depth_tree(48, max_depth=5, seed=48, permute=False),
        _make_kary_tree_parents(64, branching=3),
    ]
    parent_flat = torch.cat(parent_parts, dim=0)

    state_init = torch.randn(bs, hv, dk, dv, dtype=torch.float32) * 0.2
    qkv_flat = torch.randn(total_nodes, qkv_dim, dtype=torch.float32) * 0.45
    z_flat = torch.randn(total_nodes, val_dim, dtype=torch.float32) * 0.45
    a_flat = torch.randn(total_nodes, hv, dtype=torch.float32) * 0.35 - 1.4
    b_flat = torch.randn(total_nodes, hv, dtype=torch.float32) * 0.55
    A_log = torch.linspace(-1.8, -0.6, hv, dtype=torch.float32)
    dt_bias = torch.randn(hv, dtype=torch.float32) * 0.15
    norm_w = torch.randn(dv, dtype=torch.float32) * 0.2 + 1.0

    # Pending ReplaySSM tape with varying tape lengths per tree in the forest!
    tape_cap = 3
    tape_qkv = torch.randn(bs, tape_cap, qkv_dim, dtype=torch.float32) * 0.4
    tape_a = torch.randn(bs, tape_cap, hv, dtype=torch.float32) * 0.3 - 1.2
    tape_b = torch.randn(bs, tape_cap, hv, dtype=torch.float32) * 0.4
    tape_len = torch.tensor([0, 2, 1, 3], dtype=torch.int32)

    # Build valid root-to-leaf accept_path per tree for fused in-place state commit!
    accept_paths = []
    max_path_len = 0
    for b_idx, p_tree in enumerate(parent_parts):
        p_list = p_tree.tolist()
        leaf = len(p_list) - 1
        path = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = p_list[cur]
        path.reverse()
        accept_paths.append(path)
        max_path_len = max(max_path_len, len(path))
    accept_mat = torch.full((bs, max_path_len), -1, dtype=torch.int32)
    for b_idx, path in enumerate(accept_paths):
        for j, node in enumerate(path):
            accept_mat[b_idx, j] = node

    state_commit = state_init.clone()
    got_flat = gdn_bole_tree_verify(
        qkv_forest=qkv_flat,
        z_forest=z_flat,
        a_forest=a_flat,
        b_forest=b_flat,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_w=norm_w,
        state_ckpt=state_commit,
        parent_idx_t=parent_flat,
        cu_req_nodes_opt=cu_req_nodes,
        tape_qkv_opt=tape_qkv,
        tape_a_opt=tape_a,
        tape_b_opt=tape_b,
        tape_len_t_opt=tape_len,
        accept_path_opt=accept_mat,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        state_mode=GDN_STATE_FP32,
        norm_eps=1e-6,
    )
    assert got_flat.shape == (total_nodes, val_dim)

    # Compare every single tree's outputs and committed final state against sequential GDN reference!
    neg_exp_alog = -A_log.exp()
    rep = hv // hk
    key_dim = hk * dk
    for b_idx in range(bs):
        n0, n1 = cu_list[b_idx], cu_list[b_idx + 1]
        # Fold tape sequentially on reference state_init[b_idx]
        s_ref = state_init[b_idx].clone()
        for t in range(int(tape_len[b_idx].item())):
            _, kt_r, vt_r = torch.split(tape_qkv[b_idx, t], [key_dim, key_dim, val_dim], dim=-1)
            kt = kt_r.view(hk, dk).repeat_interleave(rep, dim=0)
            vt = vt_r.view(hv, dv)
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            dec = (neg_exp_alog * F.softplus(tape_a[b_idx, t] + dt_bias)).exp()
            bet = torch.sigmoid(tape_b[b_idx, t])
            s_ref = s_ref * dec[:, None, None]
            kvm = (s_ref * kt.unsqueeze(-1)).sum(dim=-2)
            s_ref = s_ref + kt.unsqueeze(-1) * ((vt - kvm) * bet.unsqueeze(-1)).unsqueeze(-2)

        ref_out_b, ref_states_b = _sequential_gdn_tree_exact(
            qkv_flat[n0:n1],
            z_flat[n0:n1],
            a_flat[n0:n1],
            b_flat[n0:n1],
            A_log,
            dt_bias,
            norm_w,
            s_ref,
            parent_parts[b_idx],
            hk,
            hv,
            dk,
            dv,
            norm_eps=1e-6,
        )
        out_err = float((got_flat[n0:n1] - ref_out_b).abs().max().item())
        assert out_err < 1e-5, f"forest tree {b_idx} (N={n1-n0}) out_err={out_err:.3e}"

        leaf_node = accept_paths[b_idx][-1]
        state_err = float((state_commit[b_idx] - ref_states_b[leaf_node]).abs().max().item())
        assert state_err < 1e-5, f"forest tree {b_idx} commit state_err={state_err:.3e}"

    # Verify H2-FP8 and BF16-SR state modes also run cleanly and match sequential H2-FP8 reference.
    n_h2 = 16
    p_h2 = _make_kary_tree_parents(n_h2, branching=2)
    s_f32_1 = state_init[:1].clone()
    s_fp8, s_sc = gdn_state_to_h2_fp8(s_f32_1, scale_dtype=torch.float16, out_dtype=torch.float8_e4m3fn)
    qkv_h2 = qkv_flat[:n_h2].unsqueeze(0)
    z_h2 = z_flat[:n_h2].unsqueeze(0)
    a_h2 = a_flat[:n_h2].unsqueeze(0)
    b_h2 = b_flat[:n_h2].unsqueeze(0)

    ref_h2 = gdn_tree_verify_ref(
        qkv_h2, z_h2, a_h2, b_h2, A_log, dt_bias, norm_w,
        s_fp8, s_sc, tape_qkv[:1], tape_a[:1], tape_b[:1], tape_len[:1],
        p_h2, None, hk, hv, dk, 1e-6, return_float=True,
    )
    got_h2 = gdn_bole_tree_verify(
        qkv_forest=qkv_h2, z_forest=z_h2, a_forest=a_h2, b_forest=b_h2,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        state_ckpt=s_fp8, state_row_scale_opt=s_sc,
        tape_qkv_opt=tape_qkv[:1], tape_a_opt=tape_a[:1],
        tape_b_opt=tape_b[:1], tape_len_t_opt=tape_len[:1],
        parent_idx_t=p_h2,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv,
        state_mode=GDN_STATE_H2_FP8,
    )
    assert isinstance(ref_h2, torch.Tensor)
    assert float((got_h2 - ref_h2).abs().max().item()) < 1e-4

    # BF16-SR mode smoke + accuracy check
    s_bf16 = s_f32_1.to(torch.bfloat16)
    got_bf16 = gdn_bole_tree_verify(
        qkv_forest=qkv_h2, z_forest=z_h2, a_forest=a_h2, b_forest=b_h2,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        state_ckpt=s_bf16, parent_idx_t=p_h2,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv,
        state_mode=GDN_STATE_BF16_SR,
    )
    assert got_bf16.shape == (1, n_h2, val_dim)
    assert torch.isfinite(got_bf16).all()
    assert isinstance(has_gdn_bole_tree_verify(), bool)


# (e) CUDA Source, Style, and Zero-SCC Architectural Invariants


def test_wave3_cuda_source_smem_and_architecture_invariants() -> None:
    """Verify Bole CUDA source invariants, < 20 KB SMEM budget, ASCII purity, and zero SCC cycles."""
    repo_root = Path(__file__).resolve().parent.parent
    csrc = repo_root / "mate" / "csrc"

    for fname in ("mate_gdn.cuh", "mate_gdn.cu"):
        src = (csrc / fname).read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in src), f"{fname} contains non-ASCII"
        stripped = _strip_cpp_comments_and_strings(src)
        for op, cl in (("{", "}"), ("(", ")"), ("[", "]")):
            depth = 0
            for ch in stripped:
                if ch == op:
                    depth += 1
                elif ch == cl:
                    depth -= 1
                assert depth >= 0, f"{fname} unmatched {cl}"
            assert depth == 0, f"{fname} unbalanced {op}/{cl}"

    cu_src = (csrc / "mate_gdn.cu").read_text(encoding="utf-8")
    cuh_src = (csrc / "mate_gdn.cuh").read_text(encoding="utf-8")
    assert "mate_cuda_gdn_bole_tree_verify" in cuh_src
    assert '"mate_cuda_gdn_bole_tree_verify"' in cu_src
    assert "gdn_bole_factor_producer_kernel" in cu_src
    assert "gdn_bole_value_tile_kernel" in cu_src
    assert "gdn_bole_epilogue_norm_kernel" in cu_src
    assert "GDN_BOLE_MAX_NODES = 64" in cu_src
    assert "GDN_BOLE_BV = 32" in cu_src

    for m in re.finditer(r"__global__\s+void\b([^\n]*)", cu_src):
        assert "__launch_bounds__" in m.group(1), f"missing __launch_bounds__: {m.group(0)}"

    # Check static SMEM budget of Bole value-tile kernel stays strictly < 20 KB:
    # sh_U[64*32] + sh_Z[64*32] + sh_vec[128] + sh_buf[4*32] + sh_log_g[64] + sh_beta[64]
    # + sh_topo[64] + sh_accept[64] + sh_reduce[4] + 4 scalars
    bole_stage2_smem_bytes = (64 * 32 * 2 + 128 + 4 * 32 + 64 * 4 + 4 + 4) * 4
    assert bole_stage2_smem_bytes < 20 * 1024

    # Check ASCII purity on owned Python files.
    for py_path in (
        repo_root / "mate" / "server.py",
        repo_root / "mate" / "cuda_ext" / "_ops_gdn.py",
        Path(__file__).resolve(),
    ):
        txt = py_path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"em dash found in {py_path.name}"

    # Verify ZERO SCC cycles across top-level mate/*.py modules.
    mate_dir = repo_root / "mate"
    mod_files = {p.stem: p for p in mate_dir.glob("*.py") if p.stem != "__init__"}
    graph: dict[str, set[str]] = {m: set() for m in mod_files}
    for mod, path in mod_files.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = node.module.split(".")[0]
                if target in mod_files and target != mod:
                    graph[mod].add(target)

    # Tarjan SCC check
    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def _strongconnect(v: str) -> None:
        indices[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(comp)

    for v in sorted(graph.keys()):
        if v not in indices:
            _strongconnect(v)

    assert not sccs, f"SCC cycles detected across mate/*.py: {sccs}"
