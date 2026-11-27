"""Tests for the Wave C2 Lossless Speculator Trifecta, Adaptive-M, and Unified Router."""
from __future__ import annotations

import math
from typing import Sequence

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from mate.cuda_ext._ops_gdn import (
    conv1d_ring_verify_rollback,
    gdn_decode_step_ref,
    gdn_treewy_verify,
)
from mate.speculative import (
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    BilinearPathSelector,
    DFlash2Config,
    DFlash2Drafter,
    DFly2Config,
    DFly2Drafter,
    DSparkConfig,
    DSparkDrafter,
    DSpineB16Config,
    DSpineB16Drafter,
    DynamicDepthwiseConv2Tap,
    SpeculativeRollbackManager,
    SpeculativeTree,
    SuffixSpeculator,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
    lossless_verify_chain,
    lossless_verify_tree,
    truncate_by_confidence,
)


def _chi2_sf(x: float, df: int) -> float:
    """Exact upper-tail survival function P(Chi2_df >= x) via regularized incomplete gamma."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * float(df)
    z = 0.5 * float(x)
    lg = math.lgamma(a)
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - lg)
        return max(0.0, min(1.0, 1.0 - p_lower))

    b = z + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q_upper = math.exp(-z + a * math.log(z) - lg) * h
    return max(0.0, min(1.0, q_upper))


def _chi2_and_tv(counts: torch.Tensor, target_probs: torch.Tensor) -> tuple[float, float, float]:
    """Compute Pearson chi-square statistic, p-value, and Total Variation distance."""
    n = float(counts.sum().item())
    p = target_probs.detach().to(dtype=torch.float64)
    p = p / p.sum()
    emp = counts.to(dtype=torch.float64) / n
    tv = 0.5 * float((emp - p).abs().sum().item())

    # Merge any ultra-rare bins (<5 expected) so chi-square asymptotic df is well-conditioned.
    expected = p * n
    obs_f = counts.to(dtype=torch.float64)
    merged_obs: list[float] = []
    merged_exp: list[float] = []
    tail_o = 0.0
    tail_e = 0.0
    for o_i, e_i in zip(obs_f.tolist(), expected.tolist()):
        if e_i >= 5.0:
            merged_obs.append(o_i)
            merged_exp.append(e_i)
        else:
            tail_o += o_i
            tail_e += e_i
    if tail_e > 0.0:
        if tail_e >= 5.0 or not merged_exp:
            merged_obs.append(tail_o)
            merged_exp.append(tail_e)
        else:
            merged_obs[-1] += tail_o
            merged_exp[-1] += tail_e

    stat = sum(((o - e) ** 2) / e for o, e in zip(merged_obs, merged_exp) if e > 0.0)
    df = max(1, len(merged_exp) - 1)
    pval = _chi2_sf(stat, df)
    return stat, pval, tv


def _make_tiny_llama(seed: int = 17, vocab_size: int = 48, hidden_size: int = 64) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return LlamaForCausalLM(cfg).eval()


def _greedy_m1_reference(model: nn.Module, prompt_ids: Sequence[int], max_new_tokens: int) -> list[int]:
    from mate.speculative import _extract_past_kv, _spec_forward_step

    inp = torch.tensor([list(prompt_ids)], dtype=torch.long)
    out_ids: list[int] = []
    with torch.no_grad():
        out = _spec_forward_step(model, inp, None)
        past = _extract_past_kv(out)
        tok = int(torch.argmax(out.logits[0, -1, :]).item())
        out_ids.append(tok)
        for _ in range(max_new_tokens - 1):
            out = _spec_forward_step(model, torch.tensor([[tok]], dtype=torch.long), past)
            past = _extract_past_kv(out) or past
            tok = int(torch.argmax(out.logits[0, -1, :]).item())
            out_ids.append(tok)
    return out_ids


# ---------------------------------------------------------------------------
# 1. DFlash2 Grouped 2-Tap Conv (group_size=16) & Zero-Extra-FLOP Subtree
# ---------------------------------------------------------------------------


def test_dflash2_grouped_conv_16_and_zero_extra_flop_subtree() -> None:
    torch.manual_seed(42)
    hidden = 64
    conv16 = DynamicDepthwiseConv2Tap(hidden_size=hidden, group_size=16).eval()
    assert conv16.group_size == 16
    assert conv16.num_groups == 4
    assert conv16.gate_proj.out_features == 8  # 2 taps * 4 groups

    x = torch.randn(1, 8, hidden)
    anchor = torch.randn(1, 1, hidden)
    with torch.no_grad():
        base = conv16(x, anchor_state=anchor)
        for cut in range(1, 8):
            x_mut = x.clone()
            x_mut[:, cut:, :] = torch.randn_like(x_mut[:, cut:, :]) * 4.0
            mut = conv16(x_mut, anchor_state=anchor)
            assert float((base[:, :cut, :] - mut[:, :cut, :]).abs().max().item()) == 0.0

        chunk_out = conv16(x[:, 4:, :], anchor_state=x[:, 3:4, :])
        torch.testing.assert_close(chunk_out, base[:, 4:, :], atol=1e-6, rtol=1e-6)

    # Checkpoint auto-detection of conv_group_size in DFlash2Drafter.from_state_dict.
    model = _make_tiny_llama(seed=11, vocab_size=48, hidden_size=64)
    cfg_g16 = DFlash2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=6,
        conv_group_size=16,
        bilinear_rank=16,
        bilinear_top_k=16,
    )
    dflash = DFlash2Drafter.from_random_init(cfg_g16, model=model, seed=7)
    assert dflash.blocks[0].conv_pre_attn.group_size == 16
    assert dflash.blocks[0].conv_pre_attn.gate_proj.out_features == 8

    # Reload into a config declaring conv_group_size=1; from_state_dict infers group_size=16.
    cfg_g1 = DFlash2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=6,
        conv_group_size=1,
        bilinear_rank=16,
        bilinear_top_k=16,
    )
    reloaded = DFlash2Drafter.from_state_dict(dflash.state_dict(), cfg_g1, model=model, strict=True)
    assert reloaded.blocks[0].conv_pre_attn.group_size == 16

    # Top-K Candidate Subtree Extraction executes _forward_block ONCE (zero extra drafter FLOPs).
    forward_calls = 0
    orig_forward_block = dflash._forward_block

    def _counted_forward(anchor_tok: int, draft_k: int):
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward_block(anchor_tok, draft_k)

    dflash._forward_block = _counted_forward  # type: ignore[method-assign]
    with torch.no_grad():
        prefill = model(torch.tensor([[1, 5, 9, 13]], dtype=torch.long), output_hidden_states=True)
    tree = dflash.propose_tree(anchor_tok=4, target_features=prefill.hidden_states, k=5, max_nodes=8, branch_factor=2)

    assert forward_calls == 1
    assert tree.num_nodes == 8
    assert tree.parent_indices[0] == -1
    assert all(0 <= tree.parent_indices[i] < i for i in range(1, tree.num_nodes))
    assert len(tree.children[0]) >= 2  # multi-branch tree
    assert tree.ancestor_mask.shape == (8, 8)
    assert tree.strict_ancestor_mask.shape == (8, 8)
    assert bool(tree.ancestor_mask.diag().all().item())
    assert not bool(tree.strict_ancestor_mask.diag().any().item())
    # Distinct sibling token IDs under every parent.
    for ch_list in tree.children:
        toks = [tree.token_ids[c] for c in ch_list]
        assert len(toks) == len(set(toks))


# ---------------------------------------------------------------------------
# 2. Greedy Byte-Identity (T=0.0) across 128+ Tokens vs Pure M=1
# ---------------------------------------------------------------------------


def test_greedy_byte_identity_128_tokens_all_trifecta_drafters() -> None:
    model = _make_tiny_llama(seed=101, vocab_size=48, hidden_size=64)
    # Build a repeating prompt so Tier-1 suffix hits alongside neural drafters.
    base_pat = [2, 7, 13, 19, 23, 29, 31, 37]
    prompt_ids = base_pat + [5, 11] + base_pat[:6] + [17, 41] + base_pat[:4]
    max_new_tokens = 128

    ref_tokens = _greedy_m1_reference(model, prompt_ids, max_new_tokens=max_new_tokens)
    assert len(ref_tokens) == max_new_tokens

    # (a) Tier 1: Suffix only (Mojo cpu_suffix_propose + Python fallback).
    r_suffix = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=True,
            suffix_confidence_threshold=0.5,
            max_verify_len=8,
        ),
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.8)),
    )
    out_suffix = r_suffix.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_suffix["token_ids"] == ref_tokens
    assert out_suffix["tier_counts"][1] > 0

    # (b) Tier 2: DFlash2 chain (grouped conv_group_size=16).
    dflash_cfg = DFlash2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=6,
        conv_group_size=16,
        bilinear_rank=16,
        bilinear_top_k=16,
        window_size=64,
    )
    dflash = DFlash2Drafter.from_random_init(dflash_cfg, model=model, seed=11)
    r_dflash = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            suffix_confidence_threshold=1.1,  # force Tier 2
            use_tree_verify=False,
            max_verify_len=6,
        ),
        block_drafter=dflash,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85, ema_decay=0.98)),
    )
    out_dflash = r_dflash.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_dflash["token_ids"] == ref_tokens
    assert out_dflash["tier_counts"][2] > 0

    # (c) Tier 2: DFlash2 Top-K Candidate Subtree (multi-branch causal mask verification).
    dflash_tree = DFlash2Drafter.from_random_init(dflash_cfg, model=model, seed=12)
    r_dflash_tree = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            suffix_confidence_threshold=1.1,
            use_tree_verify=True,
            tree_branch_factor=2,
            max_verify_len=8,
        ),
        block_drafter=dflash_tree,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85, ema_decay=0.98)),
    )
    out_tree = r_dflash_tree.generate_with_model(
        model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0, use_tree=True
    )
    assert out_tree["token_ids"] == ref_tokens
    assert out_tree["tier_counts"][2] > 0

    # (d) Tier 3: DSparkDrafter (3L RoPE dense + rank-256 Markov head tapping [5, 23, 41, 48]).
    dspark_cfg = DSparkConfig(
        hidden_size=64,
        vocab_size=48,
        num_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        block_size=8,
        markov_rank=256,
        tap_visit_indices=(5, 23, 41, 48),
    )
    dspark = DSparkDrafter.from_random_init(dspark_cfg, model=model, seed=13)
    assert len(dspark.layers) == 3
    assert dspark.markov_head.rank == 256
    assert dspark.config.tap_visit_indices == (5, 23, 41, 48)
    r_dspark = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            suffix_confidence_threshold=1.1,
            max_verify_len=6,
        ),
        ar_drafter=dspark,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85, ema_decay=0.98)),
    )
    out_dspark = r_dspark.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_dspark["token_ids"] == ref_tokens
    assert out_dspark["tier_counts"][3] > 0

    # (e) Tier 2: DSpine-b16 (block-16 parallel drafter).
    dspine_cfg = DSpineB16Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=16,
        conv_group_size=16,
        bilinear_rank=16,
        bilinear_top_k=16,
        window_size=64,
    )
    dspine = DSpineB16Drafter.from_random_init(dspine_cfg, model=model, seed=14)
    r_dspine = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            suffix_confidence_threshold=1.1,
            max_verify_len=16,
        ),
        block_drafter=dspine,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85, ema_decay=0.98)),
    )
    out_dspine = r_dspine.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_dspine["token_ids"] == ref_tokens
    assert out_dspine["tier_counts"][2] > 0

    # (f) Tier 3: DFly2Drafter (5-layer KV + sparse Index-Share).
    dfly_cfg = DFly2Config(
        hidden_size=64,
        vocab_size=48,
        num_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=6,
        page_size=4,
        top_k_blocks=64,
    )
    dfly = DFly2Drafter.from_random_init(dfly_cfg, model=model, seed=15)
    assert len(dfly.layers) == 5
    dfly.ingest_target_state(target_block_indices=[0, 1, 2, 3])
    r_dfly = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            suffix_confidence_threshold=1.1,
            max_verify_len=6,
        ),
        ar_drafter=dfly,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85, ema_decay=0.98)),
    )
    out_dfly = r_dfly.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_dfly["token_ids"] == ref_tokens
    assert out_dfly["tier_counts"][3] > 0

    # (g) Full 3-Tier UnifiedSpeculatorRouter (Tier 1 Mojo Suffix + Tier 2 DFlash2 + Tier 3 DSpark).
    r_unified = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=True,
            suffix_confidence_threshold=0.60,
            use_tree_verify=True,
            tree_branch_factor=2,
            max_verify_len=8,
        ),
        block_drafter=DFlash2Drafter.from_random_init(dflash_cfg, model=model, seed=16),
        ar_drafter=DSparkDrafter.from_random_init(dspark_cfg, model=model, seed=17),
        budget_controller=AdaptiveMBudgetController(
            AdaptiveMBudgetConfig(num_experts=128, top_k_experts=8, init_accept_rate=0.75)
        ),
    )
    out_unified = r_unified.generate_with_model(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    assert out_unified["token_ids"] == ref_tokens
    assert out_unified["verify_steps"] > 0


# ---------------------------------------------------------------------------
# 3. Stochastic Distribution Equivalence (T=1.0, 5,000 Samples, Chi2 & TV)
# ---------------------------------------------------------------------------


def test_stochastic_t1_exact_distribution_dflash2_markov_top16() -> None:
    """5,000-sample statistical proof that DFlash2 Markov top-16 rejection sampling is 100% lossless."""
    torch.manual_seed(2026)
    vocab = 24  # > top_k=16 so tail tokens outside top-16 carry real target probability mass!
    hidden = 32
    selector = BilinearPathSelector(vocab_size=vocab, hidden_size=hidden, rank=16, top_k=16).eval()

    # Deliberately craft mismatched peaked target logits p vs drafter logits q, with non-trivial
    # mass on tokens outside the drafter's top-16 candidate set.
    target_logits_0 = torch.tensor(
        [2.6, 2.0, 1.5, 1.0, 0.5, 0.1, -0.3, -0.7, -1.0, -1.3, -1.6, -1.9,
         -2.1, -2.3, -2.5, -2.7, 1.2, 0.4, -0.4, -1.1, -1.7, -2.2, -2.6, -2.9],
        dtype=torch.float32,
    )
    target_logits_1 = torch.tensor(
        [-1.0, 1.8, 2.5, -0.5, 1.3, 0.8, -1.5, 0.1, 0.5, -0.8, 0.2, -1.4,
         0.9, -1.2, -0.4, -1.8, 1.6, 0.6, -0.9, -0.2, -1.3, -0.1, -2.0, -0.6],
        dtype=torch.float32,
    )
    draft_logits = torch.randn(2, vocab) * 1.2
    draft_hidden = torch.randn(2, hidden)

    p0_true = F.softmax(target_logits_0, dim=-1)
    p1_true = F.softmax(target_logits_1, dim=-1)
    target_block = torch.stack([target_logits_0, target_logits_1, torch.zeros(vocab)], dim=0)

    n_samples = 10000
    counts_pos0 = torch.zeros(vocab, dtype=torch.long)
    counts_pos1 = torch.zeros(vocab, dtype=torch.long)
    rng = torch.Generator().manual_seed(31415)

    # Precompute transition tables once for fast exact Markov sampling trials.
    with torch.no_grad():
        top_ids, top_unary, pair_scores = selector.score_transitions(draft_logits, draft_hidden)
        init_scores = selector._compute_init_scores(top_ids, top_unary, draft_hidden, anchor_id=3)
        q0_cands = top_ids[0]
        q1_cands = top_ids[1]
        q0_probs = F.softmax(init_scores, dim=-1)
        q1_table = F.softmax(pair_scores[0], dim=-1)  # [16, 16]

    for _ in range(n_samples):
        idx0 = int(torch.multinomial(q0_probs, 1, generator=rng).item())
        y0 = int(q0_cands[idx0].item())
        q1_row = q1_table[idx0]
        idx1 = int(torch.multinomial(q1_row, 1, generator=rng).item())
        y1 = int(q1_cands[idx1].item())

        dists = [
            _DraftDistribution(token_id=y0, prob_of_token=float(q0_probs[idx0].item()), sub_probs=q0_probs, top_token_ids=q0_cands),
            _DraftDistribution(token_id=y1, prob_of_token=float(q1_row[idx1].item()), sub_probs=q1_row, top_token_ids=q1_cands),
        ]
        ver = lossless_verify_chain(target_block, [y0, y1], dists, temperature=1.0, top_p=1.0, rng=rng)
        counts_pos0[ver.emitted_tokens[0]] += 1
        if len(ver.emitted_tokens) >= 2:
            counts_pos1[ver.emitted_tokens[1]] += 1

    stat0, pval0, tv0 = _chi2_and_tv(counts_pos0, p0_true)
    assert pval0 > 0.05, f"DFlash2 Markov pos0 chi2 failed: stat={stat0:.2f}, p={pval0:.4f}, TV={tv0:.4f}"
    assert tv0 < 0.02, f"DFlash2 Markov pos0 TV too high: {tv0:.4f}"

    # Verify step-2 conditional acceptance also matches exact target p1_true when pos0 accepted.
    assert int(counts_pos1.sum().item()) > 2500
    stat1, pval1, tv1 = _chi2_and_tv(counts_pos1, p1_true)
    assert pval1 > 0.05, f"DFlash2 Markov pos1 chi2 failed: stat={stat1:.2f}, p={pval1:.4f}, TV={tv1:.4f}"
    assert tv1 < 0.025, f"DFlash2 Markov pos1 TV too high: {tv1:.4f}"

    # End-to-end check via DFlash2Drafter.propose_markov().
    cfg = DFlash2Config(hidden_size=32, vocab_size=vocab, num_layers=1, num_attention_heads=4, block_size=4, bilinear_rank=16, bilinear_top_k=16)
    dflash = DFlash2Drafter.from_random_init(cfg, seed=99)
    d_ids, d_dists, d_confs = dflash.propose_markov(anchor_tok=1, target_features=torch.randn(1, 4, 32), k=3, temperature=1.0, rng=rng)
    assert len(d_ids) == 3 and len(d_dists) == 3 and len(d_confs) == 3
    for d in d_dists:
        assert d.sub_probs is not None and int(d.sub_probs.shape[0]) == 16
        assert abs(float(d.sub_probs.sum().item()) - 1.0) < 1e-5


def test_stochastic_t1_exact_distribution_dspark_and_tree() -> None:
    """10,000-sample statistical proof for DSpark rejection sampling and Top-K subtree verify."""
    torch.manual_seed(777)
    vocab = 16
    hidden = 32
    dspark_cfg = DSparkConfig(
        hidden_size=hidden,
        vocab_size=vocab,
        num_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        block_size=4,
        markov_rank=256,
        tap_visit_indices=(5, 23, 41, 48),
    )
    dspark = DSparkDrafter.from_random_init(dspark_cfg, seed=55)

    # Tap synthetic 48-visit dictionary matching Inkling-2-Mini logical visits [5, 23, 41, 48].
    visits = {v: torch.randn(1, 2, hidden) for v in (5, 23, 41, 48)}
    dspark.ingest_target_visits(visits)

    # Extract one fixed DSpark draft distribution q_d to evaluate exact rejection trials cleanly.
    rng = torch.Generator().manual_seed(27182)
    _, init_dists, init_confs = dspark.propose_with_dists(last_token_id=2, k=1, temperature=1.0, rng=rng)
    dspark.on_accept(0)
    assert len(init_dists) == 1 and init_dists[0].full_probs is not None
    assert 0.0 < init_confs[0] <= 1.0
    q_dspark = init_dists[0].full_probs.detach().clone()

    target_logits = torch.linspace(2.6, -2.4, vocab, dtype=torch.float32)
    p_true = F.softmax(target_logits, dim=-1)
    target_pair = torch.stack([target_logits, torch.zeros(vocab)], dim=0)

    n_samples = 10000
    counts_dspark = torch.zeros(vocab, dtype=torch.long)
    for _ in range(n_samples):
        y = int(torch.multinomial(q_dspark, 1, generator=rng).item())
        dist = _DraftDistribution(token_id=y, prob_of_token=float(q_dspark[y].item()), full_probs=q_dspark)
        ver = lossless_verify_chain(target_pair, [y], [dist], temperature=1.0, top_p=1.0, rng=rng)
        counts_dspark[ver.emitted_tokens[0]] += 1

    stat_ds, pval_ds, tv_ds = _chi2_and_tv(counts_dspark, p_true)
    assert pval_ds > 0.05, f"DSpark T=1.0 chi2 failed: stat={stat_ds:.2f}, p={pval_ds:.4f}, TV={tv_ds:.4f}"
    assert tv_ds < 0.02, f"DSpark T=1.0 TV too high: {tv_ds:.4f}"

    # 10,000-sample exactness proof for multi-branch Top-K subtree lossless_verify_tree().
    selector = BilinearPathSelector(vocab_size=vocab, hidden_size=hidden, rank=16, top_k=8).eval()
    tree = selector.extract_candidate_subtree(
        torch.randn(3, vocab),
        torch.randn(3, hidden),
        anchor_id=0,
        max_nodes=8,
        branch_factor=3,
        temperature=1.0,
    )
    tree_logits = torch.zeros((tree.num_nodes, vocab), dtype=torch.float32)
    tree_logits[0] = target_logits
    counts_tree = torch.zeros(vocab, dtype=torch.long)
    for _ in range(n_samples):
        ver_t = lossless_verify_tree(tree_logits, tree, temperature=1.0, top_p=1.0, rng=rng)
        counts_tree[ver_t.emitted_tokens[0]] += 1

    stat_tr, pval_tr, tv_tr = _chi2_and_tv(counts_tree, p_true)
    assert pval_tr > 0.05, f"Tree T=1.0 chi2 failed: stat={stat_tr:.2f}, p={pval_tr:.4f}, TV={tv_tr:.4f}"
    assert tv_tr < 0.02, f"Tree T=1.0 TV too high: {tv_tr:.4f}"


# ---------------------------------------------------------------------------
# 4. Adaptive M, Confidence-Gated Truncation, Tier 1 Bypass & O(1) Rollback
# ---------------------------------------------------------------------------


def test_adaptive_m_cohere_moe_and_confidence_gating() -> None:
    # Inkling-2-Mini MoE configuration: 128 experts, top-8, Cohere temporal overlap.
    moe_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6, 8, 16),
            num_experts=128,
            top_k_experts=8,
            moe_weight_frac=0.45,
            temporal_overlap=0.55,
            overlap_decay=0.60,
            init_accept_rate=0.75,
            ema_decay=0.50,
            max_slots=64,
        )
    )
    u4 = moe_ctrl.estimated_unique_experts(4)
    u8 = moe_ctrl.estimated_unique_experts(8)
    assert 18.0 <= u4 <= 26.0, f"expected ~22 unique experts at M=4, got {u4:.2f}"
    assert u8 > 42.0, f"expected high unique experts at M=8, got {u8:.2f}"

    # At Inkling T=1.0 moderate acceptance (~0.75), M=4 is optimal sweet spot (not M=8 blowup).
    m_sweet = moe_ctrl.select_m()
    assert m_sweet == 4, f"expected M=4 optimal sweet spot on MoE, got M={m_sweet}"

    # High-entropy stream (repeated rejections) scales M down to M=1 or M=2.
    for _ in range(15):
        moe_ctrl.observe(k_drafted=3, n_accepted=0)
    m_high_ent = moe_ctrl.select_m()
    assert m_high_ent <= 2, f"expected M <= 2 on high-entropy stream, got M={m_high_ent}"

    # High-acceptance / tail stream on dense model scales up to M=16.
    dense_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6, 8, 16),
            num_experts=1,
            top_k_experts=1,
            init_accept_rate=0.95,
            ema_decay=0.50,
            max_slots=64,
        )
    )
    for _ in range(10):
        dense_ctrl.observe(k_drafted=8, n_accepted=8)
    assert dense_ctrl.select_m(active_slots=1) == 16

    # ForeSpark batch-slot pressure caps M cleanly as active_slots grows.
    assert dense_ctrl.select_m(active_slots=64, max_slots=64) <= 4
    assert dense_ctrl.select_m(active_slots=384, max_slots=512) <= 2

    # Confidence-gated truncation (prod(conf_i) >= thresh, respecting min_drafts).
    tokens = [10, 11, 12, 13, 14, 15]
    confs = [0.95, 0.90, 0.80, 0.30, 0.20, 0.10]
    # Products: [0.95, 0.855, 0.684, 0.2052, ...] -> thresh=0.50 keeps 3 tokens.
    assert truncate_by_confidence(tokens, confs, conf_threshold=0.50, min_drafts=1) == 3
    # Even with very high threshold, min_drafts=2 is respected.
    assert truncate_by_confidence(tokens, confs, conf_threshold=0.99, min_drafts=2) == 2

    # DSparkDrafter honors confidence-gated truncation directly during propose_with_dists.
    dspark = DSparkDrafter.from_random_init(
        DSparkConfig(hidden_size=32, vocab_size=64, num_layers=3, num_attention_heads=4, block_size=8, markov_rank=64),
        seed=5,
    )
    d_trunc, _, c_trunc = dspark.propose_with_dists(last_token_id=1, k=7, temperature=0.0, conf_threshold=0.50, min_drafts=2)
    assert len(d_trunc) == 2  # uniform random init has ~1/64 confidence -> truncates at min_drafts=2
    assert len(c_trunc) == 2


def test_tier1_mojo_suffix_bypasses_neural_drafter() -> None:
    """Verify Tier 1 Mojo cpu_suffix_propose completely bypasses Tier 2/3 neural FLOPs on matches."""
    dflash = DFlash2Drafter.from_random_init(
        DFlash2Config(hidden_size=32, vocab_size=64, num_layers=1, num_attention_heads=4, block_size=4, bilinear_rank=8, bilinear_top_k=8),
        seed=3,
    )
    neural_calls = 0
    orig_fwd = dflash._forward_block

    def _spy_fwd(anchor_tok: int, draft_k: int):
        nonlocal neural_calls
        neural_calls += 1
        return orig_fwd(anchor_tok, draft_k)

    dflash._forward_block = _spy_fwd  # type: ignore[method-assign]
    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=True,
            suffix_min_match_len=2,
            suffix_confidence_threshold=0.60,
            max_verify_len=8,
        ),
        block_drafter=dflash,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.8)),
    )
    history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4]
    router.observe_tokens(history)
    # max_k=5 permits bucket M=6 (k=5) so Mojo suffix returns [5, 6, 7, 8, 9].
    prop = router.propose_route(last_token=4, max_k=5)

    assert prop.tier == 1
    assert prop.neural_bypassed is True
    assert prop.draft_tokens == [5, 6, 7, 8, 9]
    assert neural_calls == 0
    assert router.neural_bypass_count == 1


def test_o1_rollback_dspark_dfly2_conv1d_ring_and_replay_ssm() -> None:
    """Verify exact O(1) rollback restoration for DSpark, DFly2, PLE conv1d ring, and GDN state."""
    torch.manual_seed(909)

    # 1. DSpark O(1) KV + rank-256 rnn_hidden rollback restoration.
    dspark = DSparkDrafter.from_random_init(
        DSparkConfig(hidden_size=32, vocab_size=32, num_layers=3, num_attention_heads=4, block_size=6, markov_rank=256),
        seed=19,
    )
    dspark.ingest_target_visits({5: torch.randn(1, 1, 32), 23: torch.randn(1, 1, 32), 41: torch.randn(1, 1, 32), 48: torch.randn(1, 1, 32)})
    d_first, _, _ = dspark.propose_with_dists(last_token_id=3, k=4, temperature=0.0)
    assert dspark.kv_seq_len == 4
    # Reject all 4 drafts -> rolls back KV to 0 and rnn_hidden to None.
    dspark.on_accept(0)
    assert dspark.kv_seq_len == 0
    assert dspark.rnn_hidden is None
    # Re-proposing from the same anchor reproduces exact identical tokens.
    d_repeat, _, _ = dspark.propose_with_dists(last_token_id=3, k=4, temperature=0.0)
    assert d_repeat == d_first
    # Partial accept (2 tokens) keeps KV=2 and non-None rank-256 rnn_hidden.
    dspark.on_accept(2)
    assert dspark.kv_seq_len == 2
    assert dspark.rnn_hidden is not None and dspark.rnn_hidden.shape[-1] == 256

    # 2. DFly2 O(1) KV + sparse block index rollback.
    dfly = DFly2Drafter.from_random_init(
        DFly2Config(hidden_size=32, vocab_size=32, num_layers=5, num_attention_heads=4, block_size=6, page_size=4),
        seed=21,
    )
    dfly.ingest_target_state(torch.randn(1, 1, 32), target_block_indices=[0, 1, 2, 3])
    dfly.propose_with_dists(last_token_id=5, k=5, temperature=0.0)
    assert dfly.kv_seq_len == 5
    dfly.on_accept(2)
    assert dfly.kv_seq_len == 2
    assert dfly.target_block_indices is not None
    # With new_len=2 and page_size=4, max_blk=1 -> only block 0 survives rollback.
    assert dfly.target_block_indices.tolist() == [0]

    # 3. SpeculativeRollbackManager: PLE dilated conv1d ring + ReplaySSM GDN TreeWY O(1) commit.
    bs, channels, k_sz, dilation = 1, 8, 4, 2
    ring_len = (k_sz - 1) * dilation + 2
    ring_spec = torch.zeros(bs, channels, ring_len)
    pos_spec = torch.zeros(bs, dtype=torch.int32)
    ring_ref = torch.zeros_like(ring_spec)
    pos_ref = torch.zeros_like(pos_spec)
    conv_w = torch.randn(channels, k_sz)
    conv_b = torch.randn(channels)

    # Tree with root 0 -> children 1, 2; node 2 -> child 3. Accepted path: [0, 2, 3].
    parent_idx = torch.tensor([-1, 0, 0, 2], dtype=torch.int32)
    x_tree = torch.randn(bs, 4, channels)
    accepted_path = [0, 2, 3]

    rb_mgr = SpeculativeRollbackManager()
    ring_id = rb_mgr.register_conv1d_ring(ring_spec, pos_spec, dilation=dilation)
    snap = rb_mgr.snapshot()
    y_tree = rb_mgr.verify_conv1d_ring(ring_id, x_tree, conv_w, bias=conv_b, parent_idx_opt=parent_idx)
    # Speculative verify must NOT mutate ring_pos_t before commit.
    assert int(pos_spec[0].item()) == 0

    # Sequential reference along the accepted path [0, 2, 3].
    x_accepted = x_tree[:, accepted_path, :]
    y_ref = conv1d_ring_verify_rollback(
        x_accepted,
        ring_ref,
        pos_ref,
        conv_w,
        bias=conv_b,
        accept_len_opt=torch.tensor([len(accepted_path)], dtype=torch.int32),
        dilation=dilation,
    )
    torch.testing.assert_close(y_tree[:, accepted_path, :], y_ref, atol=1e-5, rtol=1e-5)

    # Commit ONLY accepted path [0, 2, 3] in O(1); verify subsequent token matches reference bit-for-bit.
    rb_mgr.on_verify(target_kv_len=3, accepted_path_indices=accepted_path, conv1d_specs=[x_tree], snapshot=snap)
    assert int(pos_spec[0].item()) == 3
    x_next = torch.randn(bs, 1, channels)
    y_next_spec = rb_mgr.verify_conv1d_ring(ring_id, x_next, conv_w, bias=conv_b)
    y_next_ref = conv1d_ring_verify_rollback(x_next, ring_ref, pos_ref, conv_w, bias=conv_b, dilation=dilation)
    torch.testing.assert_close(y_next_spec, y_next_ref, atol=1e-6, rtol=1e-6)

    # ReplaySSM / GDN TreeWY O(1) commit vs sequential gdn_decode_step_ref.
    hk, hv, dk, dv = 2, 2, 8, 8
    qkv_tree = torch.randn(bs, 4, hk * dk * 2 + hv * dv)
    z_tree = torch.randn(bs, 4, hv * dv)
    a_tree = torch.randn(bs, 4, hv)
    b_tree = torch.randn(bs, 4, hv)
    a_log = torch.randn(hv) * 0.2
    dt_bias = torch.randn(hv) * 0.1
    norm_w = torch.ones(dv)
    s_tree = torch.zeros(bs, hv, dk, dv)
    s_ref = torch.zeros_like(s_tree)

    rb_mgr.register_gdn_state(
        s_tree,
        A_log=a_log,
        dt_bias=dt_bias,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
    )
    out_tree = gdn_treewy_verify(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        a_log,
        dt_bias,
        norm_w,
        s_tree,
        parent_idx_t=parent_idx,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
    )
    rb_mgr.on_verify(
        target_kv_len=3,
        accepted_path_indices=accepted_path,
        gdn_tree_inputs=[(qkv_tree, a_tree, b_tree)],
    )

    ref_outs = []
    for node in accepted_path:
        ref_outs.append(
            gdn_decode_step_ref(
                qkv_tree[:, node],
                z_tree[:, node],
                a_tree[:, node],
                b_tree[:, node],
                a_log,
                dt_bias,
                norm_w,
                s_ref,
                hk,
                hv,
                dk,
                dv,
            )
        )
    torch.testing.assert_close(out_tree[:, accepted_path, :], torch.stack(ref_outs, dim=1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_tree, s_ref, atol=1e-4, rtol=1e-4)
