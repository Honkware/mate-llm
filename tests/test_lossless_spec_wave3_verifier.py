"""Tests for Wave 3 lossless speculative verifier math, tree topologies, and MoE pruning.

Covers:
  (a) Joint Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444)
  (b) TEV direct exit sampling (arXiv:2610.11750)
  (c) UniVer Conditional OT (arXiv:2605.04543) with WoR draft zeroing vs RRS
  (d) Goose anisotropic spine tree topology (COLM 2026, arXiv:2604.02047)
  (e) DDTree / CaDDTree best-first log-prob product heap (arXiv:2606.01813)
  (f) EVICT ancestor-closed pruning + S2-MoE Component-1 routing-similarity pruning
  (g) TableTune k=0 skip_draft_kv_update, Tier 2.5 self_spec_drafter, offload_prefetch_cb
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mate.speculative import (
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    DFlash2Config,
    DFlash2Drafter,
    DSpineB16Config,
    DSpineB16Drafter,
    RoutedProposal,
    SpeculativeTree,
    TokenRecyclingSpeculator,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
    _build_tree_ancestor_masks,
    build_ddtree_from_log_probs,
    evict_prune_chain,
    evict_prune_tree,
    lossless_verify_chain,
    lossless_verify_tree,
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


def _assert_valid_tree(tree: SpeculativeTree, max_nodes: int) -> None:
    """Verify structural invariants: topological order, ancestor_mask, distinct siblings."""
    n = tree.num_nodes
    assert 1 <= n <= max_nodes
    assert tree.parent_indices[0] == -1
    assert tree.depths[0] == 0
    assert tree.ancestor_mask.shape == (n, n)
    assert tree.strict_ancestor_mask.shape == (n, n)
    assert bool(tree.ancestor_mask.diag().all().item())
    assert not bool(tree.strict_ancestor_mask.diag().any().item())

    for u in range(1, n):
        p = tree.parent_indices[u]
        assert 0 <= p < u, f"non-topological parent {p} for node {u}"
        assert tree.depths[u] == tree.depths[p] + 1
        assert u in tree.children[p]
        path = tree.path_to_node(u)
        assert path[0] == 0 and path[-1] == u
        expected_anc = set(path)
        for v in range(n):
            assert bool(tree.ancestor_mask[u, v].item()) == (v in expected_anc)
            assert bool(tree.strict_ancestor_mask[u, v].item()) == (v in expected_anc and v != u)

    for u in range(n):
        ch_toks = [tree.token_ids[c] for c in tree.children[u]]
        assert len(ch_toks) == len(set(ch_toks)), f"duplicate sibling tokens under node {u}: {ch_toks}"


def _make_tree(
    token_ids: list[int],
    parent_indices: list[int],
    node_dists: list[_DraftDistribution | None],
    scores: list[float] | None = None,
) -> SpeculativeTree:
    n = len(token_ids)
    depths = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    for u in range(1, n):
        p = parent_indices[u]
        depths[u] = depths[p] + 1
        children[p].append(u)
    anc, sanc = _build_tree_ancestor_masks(parent_indices)
    return SpeculativeTree(
        token_ids=token_ids,
        parent_indices=parent_indices,
        depths=depths,
        scores=list(scores) if scores is not None else [0.0] * n,
        children=children,
        ancestor_mask=anc,
        strict_ancestor_mask=sanc,
        node_dists=node_dists,
    )


# (a) Joint Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444)


def test_joint_block_verification_lossless_and_strictly_higher_tau() -> None:
    """Prove exact joint distribution at T=1.0 AND strictly > token-wise E[n_accepted]."""
    # Constructed 2-step chain where step 0 has a local dip (p0/q0 < 1 on tok 0) and
    # step 1 has a compensating surge (p1/q1 > 1 on tok 0).
    # Analytic E[n_accepted]: token-wise = 0.96, block verify = 1.12 (+16.7%).
    p0 = torch.tensor([0.36, 0.44, 0.12, 0.08], dtype=torch.float32)
    q0 = torch.tensor([0.72, 0.14, 0.08, 0.06], dtype=torch.float32)
    p1 = torch.tensor([0.74, 0.12, 0.09, 0.05], dtype=torch.float32)
    q1 = torch.tensor([0.32, 0.40, 0.18, 0.10], dtype=torch.float32)
    p2 = torch.tensor([0.25, 0.35, 0.25, 0.15], dtype=torch.float32)

    target_logits = torch.stack([torch.log(p0), torch.log(p1), torch.log(p2)], dim=0)
    joint_true = (p0.unsqueeze(1) * p1.unsqueeze(0)).reshape(-1)  # 16 pairs (y0, y1)

    n_trials = 16000
    rng_bv = torch.Generator().manual_seed(202601)
    rng_tw = torch.Generator().manual_seed(202601)

    counts_pos0_bv = torch.zeros(4, dtype=torch.long)
    counts_joint_bv = torch.zeros(16, dtype=torch.long)
    acc_bv = 0
    acc_tw = 0

    for _ in range(n_trials):
        x0 = int(torch.multinomial(q0, 1, generator=rng_bv).item())
        x1 = int(torch.multinomial(q1, 1, generator=rng_bv).item())
        dists = [
            _DraftDistribution(token_id=x0, prob_of_token=float(q0[x0].item()), full_probs=q0),
            _DraftDistribution(token_id=x1, prob_of_token=float(q1[x1].item()), full_probs=q1),
        ]
        ver_bv = lossless_verify_chain(
            target_logits, [x0, x1], dists, temperature=1.0, top_p=1.0, rng=rng_bv, use_block_verify=True
        )
        acc_bv += ver_bv.n_accepted
        y0 = ver_bv.emitted_tokens[0]
        counts_pos0_bv[y0] += 1
        # Complete second token from exact p1 when only 1 token was emitted so joint law is exact.
        y1 = ver_bv.emitted_tokens[1] if len(ver_bv.emitted_tokens) >= 2 else int(
            torch.multinomial(p1, 1, generator=rng_bv).item()
        )
        counts_joint_bv[y0 * 4 + y1] += 1

        ver_tw = lossless_verify_chain(
            target_logits, [x0, x1], dists, temperature=1.0, top_p=1.0, rng=rng_tw, use_block_verify=False
        )
        acc_tw += ver_tw.n_accepted

    stat0, pval0, tv0 = _chi2_and_tv(counts_pos0_bv, p0)
    assert pval0 > 0.05, f"Block verify pos0 chi2 failed: stat={stat0:.2f}, p={pval0:.4f}, TV={tv0:.4f}"
    assert tv0 < 0.015, f"Block verify pos0 TV too high: {tv0:.4f}"

    stat_j, pval_j, tv_j = _chi2_and_tv(counts_joint_bv, joint_true)
    assert pval_j > 0.05, f"Block verify joint (y0,y1) chi2 failed: stat={stat_j:.2f}, p={pval_j:.4f}, TV={tv_j:.4f}"
    assert tv_j < 0.02, f"Block verify joint TV too high: {tv_j:.4f}"

    mean_bv = acc_bv / float(n_trials)
    mean_tw = acc_tw / float(n_trials)
    assert mean_bv > mean_tw + 0.08, f"Expected block verify E[acc] ({mean_bv:.4f}) >> token-wise ({mean_tw:.4f})"

    # Greedy T=0.0 parity must remain identical regardless of use_block_verify.
    res_g_bv = lossless_verify_chain(target_logits, [1, 0], None, temperature=0.0, use_block_verify=True)
    res_g_tw = lossless_verify_chain(target_logits, [1, 0], None, temperature=0.0, use_block_verify=False)
    assert res_g_bv.emitted_tokens == res_g_tw.emitted_tokens == [1, 0, 1]
    assert res_g_bv.n_accepted == 2


# (b) TEV Direct Exit Sampling (arXiv:2610.11750)


def test_tev_direct_exit_sampling_exact_target_law_and_greedy_parity() -> None:
    """Verify TEV exact target marginal & 2-step joint law at T=1.0 and greedy parity at T=0.0."""
    # Tree: root(0, tok=0) -> [1(tok=1), 2(tok=2)]; node 1 -> [3(tok=0), 4(tok=3)]; node 2 -> [5(tok=2)]
    vocab = 5
    tree = _make_tree(
        token_ids=[0, 1, 2, 0, 3, 2],
        parent_indices=[-1, 0, 0, 1, 1, 2],
        node_dists=[None] + [_DraftDistribution(t, 1.0, is_point_mass=True) for t in [1, 2, 0, 3, 2]],
    )
    _assert_valid_tree(tree, max_nodes=8)

    logits = torch.tensor(
        [
            [0.8, 1.6, 1.1, -0.2, -0.9],  # node 0 (root)
            [1.4, -0.3, 0.2, 1.2, -0.7],  # node 1 (after tok 1)
            [-0.4, 0.5, 1.7, 0.1, -0.8],  # node 2 (after tok 2)
            [0.3, 0.9, -0.5, 0.2, 0.4],   # node 3 (leaf)
            [0.1, -0.2, 0.8, 0.6, -0.4],  # node 4 (leaf)
            [0.7, 0.3, -0.1, -0.5, 0.9],  # node 5 (leaf)
        ],
        dtype=torch.float32,
    )
    p0 = F.softmax(logits[0], dim=-1)
    p1 = F.softmax(logits[1], dim=-1)

    n_trials = 14000
    rng = torch.Generator().manual_seed(98765)
    counts_y0 = torch.zeros(vocab, dtype=torch.long)
    counts_y1_given_1 = torch.zeros(vocab, dtype=torch.long)

    for _ in range(n_trials):
        ver = lossless_verify_tree(logits, tree, temperature=1.0, top_p=1.0, rng=rng, verifier_mode="tev")
        y0 = ver.emitted_tokens[0]
        counts_y0[y0] += 1
        if y0 == 1 and len(ver.emitted_tokens) >= 2:
            counts_y1_given_1[ver.emitted_tokens[1]] += 1

    stat0, pval0, tv0 = _chi2_and_tv(counts_y0, p0)
    assert pval0 > 0.05, f"TEV root marginal chi2 failed: stat={stat0:.2f}, p={pval0:.4f}, TV={tv0:.4f}"
    assert tv0 < 0.015, f"TEV root marginal TV too high: {tv0:.4f}"

    assert int(counts_y1_given_1.sum().item()) > 4000
    stat1, pval1, tv1 = _chi2_and_tv(counts_y1_given_1, p1)
    assert pval1 > 0.05, f"TEV depth-2 conditional chi2 failed: stat={stat1:.2f}, p={pval1:.4f}, TV={tv1:.4f}"
    assert tv1 < 0.02, f"TEV depth-2 conditional TV too high: {tv1:.4f}"

    # Greedy T=0.0 parity across all verifier modes.
    res_auto = lossless_verify_tree(logits, tree, temperature=0.0, verifier_mode="auto")
    res_tev = lossless_verify_tree(logits, tree, temperature=0.0, verifier_mode="tev")
    res_rrs = lossless_verify_tree(logits, tree, temperature=0.0, verifier_mode="rrs")
    # argmax(node 0)=1 -> child 1; argmax(node 1)=0 -> child 3; argmax(node 3)=1 (bonus)
    assert res_auto.emitted_tokens == res_tev.emitted_tokens == res_rrs.emitted_tokens == [1, 0, 1]
    assert res_auto.accepted_path_indices == [0, 1, 3]


# (c) UniVer Conditional OT (arXiv:2605.04543) + WoR Draft Zeroing vs RRS


def test_univer_conditional_ot_exact_marginal_and_beats_rrs() -> None:
    """Verify UniVer exact target distribution at T=1.0 on multi-branch stochastic trees
    (both Top_{m-1}+1 and unzeroed WoR) AND strictly > RRS expected accepted length.
    """
    # Part 1: Mixed Top_1 + 1 multi-level stochastic tree where UniVer strictly beats RRS.
    # At root: p0 = [0.45, 0.35, 0.12, 0.08], u1 = 0 (Top_1, point-mass),
    # q0_not = [0.0, 0.30, 0.45, 0.25], u2 ~ q0_not.
    # Under RRS: E[acc_d1] = 0.45 + min(0.35, 0.55*0.30) + min(0.12, 0.55*0.45) + min(0.08, 0.55*0.25) = 0.815
    # Under UniVer: E[acc_d1] = 0.45 + min(0.35, 0.30) + min(0.12, 0.45) + min(0.08, 0.25) = 0.950!
    p0 = torch.tensor([0.45, 0.35, 0.12, 0.08], dtype=torch.float32)
    q0_not = torch.tensor([0.0, 0.30, 0.45, 0.25], dtype=torch.float32)

    # Depth-2 target/draft distributions under child u1 (tok 0) and child u2 (sampled).
    p_d1_a = torch.tensor([0.60, 0.20, 0.12, 0.08], dtype=torch.float32)
    q_d1_a = torch.tensor([0.25, 0.35, 0.25, 0.15], dtype=torch.float32)
    p_d1_b = torch.tensor([0.15, 0.55, 0.20, 0.10], dtype=torch.float32)
    q_d1_b = torch.tensor([0.40, 0.20, 0.25, 0.15], dtype=torch.float32)
    p_leaf = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)

    logits = torch.stack(
        [
            torch.log(p0),
            torch.log(p_d1_a),
            torch.log(p_d1_b),
            torch.log(p_leaf),
            torch.log(p_leaf),
        ],
        dim=0,
    )

    n_trials = 14000
    rng_uv = torch.Generator().manual_seed(424242)
    rng_rrs = torch.Generator().manual_seed(424242)
    counts_y0_uv = torch.zeros(4, dtype=torch.long)
    counts_y1_given_0 = torch.zeros(4, dtype=torch.long)
    acc_uv = 0
    acc_rrs = 0

    for _ in range(n_trials):
        u2_tok = int(torch.multinomial(q0_not, 1, generator=rng_uv).item())
        c1_tok = int(torch.multinomial(q_d1_a, 1, generator=rng_uv).item())
        c2_tok = int(torch.multinomial(q_d1_b, 1, generator=rng_uv).item())

        tree = _make_tree(
            token_ids=[0, 0, u2_tok, c1_tok, c2_tok],
            parent_indices=[-1, 0, 0, 1, 2],
            node_dists=[
                None,
                _DraftDistribution(token_id=0, prob_of_token=1.0, is_point_mass=True),
                _DraftDistribution(token_id=u2_tok, prob_of_token=float(q0_not[u2_tok].item()), full_probs=q0_not),
                _DraftDistribution(token_id=c1_tok, prob_of_token=float(q_d1_a[c1_tok].item()), full_probs=q_d1_a),
                _DraftDistribution(token_id=c2_tok, prob_of_token=float(q_d1_b[c2_tok].item()), full_probs=q_d1_b),
            ],
        )
        ver_uv = lossless_verify_tree(logits, tree, temperature=1.0, top_p=1.0, rng=rng_uv, verifier_mode="auto")
        acc_uv += ver_uv.n_accepted
        y0 = ver_uv.emitted_tokens[0]
        counts_y0_uv[y0] += 1
        if y0 == 0 and len(ver_uv.emitted_tokens) >= 2:
            counts_y1_given_0[ver_uv.emitted_tokens[1]] += 1

        ver_rrs = lossless_verify_tree(logits, tree, temperature=1.0, top_p=1.0, rng=rng_rrs, verifier_mode="rrs")
        acc_rrs += ver_rrs.n_accepted

    stat0, pval0, tv0 = _chi2_and_tv(counts_y0_uv, p0)
    assert pval0 > 0.05, f"UniVer root marginal chi2 failed: stat={stat0:.2f}, p={pval0:.4f}, TV={tv0:.4f}"
    assert tv0 < 0.015, f"UniVer root marginal TV too high: {tv0:.4f}"

    assert int(counts_y1_given_0.sum().item()) > 4500
    stat1, pval1, tv1 = _chi2_and_tv(counts_y1_given_0, p_d1_a)
    assert pval1 > 0.05, f"UniVer depth-2 conditional chi2 failed: stat={stat1:.2f}, p={pval1:.4f}, TV={tv1:.4f}"
    assert tv1 < 0.02, f"UniVer depth-2 conditional TV too high: {tv1:.4f}"

    mean_uv = acc_uv / float(n_trials)
    mean_rrs = acc_rrs / float(n_trials)
    assert mean_uv > mean_rrs + 0.12, f"Expected UniVer E[acc] ({mean_uv:.4f}) >> RRS ({mean_rrs:.4f})"

    # Part 2: Pure WoR sampling where BOTH siblings carry raw unzeroed base q_base;
    # UniVer must automatically zero preceding siblings from q_not and remain strictly lossless.
    p_wor = torch.tensor([0.38, 0.30, 0.20, 0.12], dtype=torch.float32)
    q_base = torch.tensor([0.50, 0.25, 0.15, 0.10], dtype=torch.float32)
    logits_wor = torch.stack([torch.log(p_wor), torch.log(p_leaf), torch.log(p_leaf)], dim=0)
    counts_wor = torch.zeros(4, dtype=torch.long)
    rng_w = torch.Generator().manual_seed(777111)
    n_wor = 10000
    for _ in range(n_wor):
        s1 = int(torch.multinomial(q_base, 1, generator=rng_w).item())
        q_rem = q_base.clone()
        q_rem[s1] = 0.0
        q_rem = q_rem / q_rem.sum()
        s2 = int(torch.multinomial(q_rem, 1, generator=rng_w).item())
        # Pass raw unzeroed q_base to both nodes to verify automatic WoR draft zeroing.
        tree_w = _make_tree(
            token_ids=[0, s1, s2],
            parent_indices=[-1, 0, 0],
            node_dists=[
                None,
                _DraftDistribution(token_id=s1, prob_of_token=float(q_base[s1].item()), full_probs=q_base),
                _DraftDistribution(token_id=s2, prob_of_token=float(q_base[s2].item()), full_probs=q_base),
            ],
        )
        ver_w = lossless_verify_tree(logits_wor, tree_w, temperature=1.0, top_p=1.0, rng=rng_w, verifier_mode="univer")
        counts_wor[ver_w.emitted_tokens[0]] += 1

    stat_w, pval_w, tv_w = _chi2_and_tv(counts_wor, p_wor)
    assert pval_w > 0.05, f"UniVer WoR zeroing chi2 failed: stat={stat_w:.2f}, p={pval_w:.4f}, TV={tv_w:.4f}"
    assert tv_w < 0.02, f"UniVer WoR zeroing TV too high: {tv_w:.4f}"


# (d) Goose Anisotropic Spine Tree Topology (COLM 2026, arXiv:2604.02047)


def test_goose_anisotropic_spine_tree_deeper_than_bfs_within_m16() -> None:
    """Goose anisotropic spine produces deeper spine than isotropic BFS within M <= 16."""
    tr = TokenRecyclingSpeculator(top_k=8, table_slots=65536, max_nodes=16, max_depth=4)
    assert tr.ram_bytes <= int(2.3 * 1024 * 1024)

    # Populate dense transition graph over 60 tokens so BFS fills all 16 nodes across width.
    for tok in range(60):
        tr.update_row(tok, [(tok + 1) % 60, (tok + 11) % 60, (tok + 23) % 60, (tok + 37) % 60, (tok + 47) % 60])
    # Also verify bigram row overrides unigram when prev_tok is given.
    tr.update_bigram_row(99, 0, [77, 78, 79])
    assert tr.get_successors(0, prev_token_id=99) == [77, 78, 79]
    assert tr.get_successors(0, prev_token_id=None)[:3] == [1, 11, 23]
    assert tr.ram_bytes <= int(2.3 * 1024 * 1024)

    bfs_tree = tr.propose_tree(anchor_tok=0, max_nodes=16, topology="bfs")
    goose_tree = tr.propose_tree(anchor_tok=0, max_nodes=16, topology="goose")

    _assert_valid_tree(bfs_tree, max_nodes=16)
    _assert_valid_tree(goose_tree, max_nodes=16)

    assert bfs_tree.num_nodes == 16
    assert goose_tree.num_nodes == 16
    # Isotropic BFS with branch_profile=(3, 2, 1, 1) caps at depth 3 for M=16;
    # Goose anisotropic spine pushes deep into depth >= 6 while preserving root-concentrated side branches.
    assert goose_tree.max_depth > bfs_tree.max_depth + 2, (
        f"expected Goose max_depth ({goose_tree.max_depth}) >> BFS ({bfs_tree.max_depth})"
    )
    assert len(goose_tree.children[0]) >= 3
    # Monotone root-concentrated branching off the spine: root width >= depth-2 spine width.
    d1_spine = goose_tree.children[0][0]
    d2_spine = goose_tree.children[d1_spine][0]
    assert len(goose_tree.children[0]) >= len(goose_tree.children[d2_spine])

    # Explicit suffix/SAM spine integration builds the spine tokens cleanly and respects M <= 16.
    goose_spine = tr.propose_tree(anchor_tok=0, max_nodes=12, spine_tokens=[50, 51, 52, 53, 54, 55])
    _assert_valid_tree(goose_spine, max_nodes=12)
    assert goose_spine.max_depth >= 5


# (e) DDTree / CaDDTree Best-First Log-Prob Product Heap (arXiv:2606.01813)


def test_ddtree_best_first_heap_maximizes_path_probability_and_drafter_integration() -> None:
    """DDTree best-first heap maximizes cumulative path prob Phi(T) within M <= 16."""
    # Construct 4-step independent log-probs where step 0 is very peaked (0.90 vs 0.08),
    # step 1 is peaked (0.85 vs 0.12), step 2 is peaked (0.80 vs 0.15), step 3 is flat.
    probs = torch.tensor(
        [
            [0.90, 0.08, 0.015, 0.005],
            [0.85, 0.12, 0.02, 0.01],
            [0.80, 0.15, 0.03, 0.02],
            [0.50, 0.30, 0.15, 0.05],
        ],
        dtype=torch.float32,
    )
    log_probs = torch.log(probs)
    tree = build_ddtree_from_log_probs(log_probs, anchor_tok=9, max_nodes=8, branch_factor=4)
    _assert_valid_tree(tree, max_nodes=8)
    assert tree.num_nodes == 8

    # Compute exact top-7 path probabilities across ALL prefix-closed candidate paths of length 1..4.
    all_paths: list[tuple[float, tuple[int, ...]]] = []
    for a in range(4):
        pa = float(probs[0, a].item())
        all_paths.append((pa, (a,)))
        for b in range(4):
            pab = pa * float(probs[1, b].item())
            all_paths.append((pab, (a, b)))
            for c in range(4):
                pabc = pab * float(probs[2, c].item())
                all_paths.append((pabc, (a, b, c)))
                for d in range(4):
                    all_paths.append((pabc * float(probs[3, d].item()), (a, b, c, d)))
    all_paths.sort(key=lambda item: item[0], reverse=True)
    optimal_phi = sum(p for p, _ in all_paths[:7])
    got_phi = sum(math.exp(s) for s in tree.scores[1:])
    assert abs(got_phi - optimal_phi) < 1e-5, f"DDTree Phi={got_phi:.6f} != optimal {optimal_phi:.6f}"

    # CaDDTree unimodal throughput stopping rule stops early when marginal delta_prob < cost slope.
    stopped_tree = build_ddtree_from_log_probs(
        log_probs,
        anchor_tok=9,
        max_nodes=16,
        branch_factor=4,
        draft_cost=0.5,
        verify_cost_fn=lambda n: 1.0 + 0.35 * float(n - 1),
    )
    _assert_valid_tree(stopped_tree, max_nodes=16)
    assert stopped_tree.num_nodes < 16

    # DFlash2Drafter (both with and without BilinearPathSelector) and DSpineB16Drafter integration.
    torch.manual_seed(51)
    df_cfg = DFlash2Config(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        block_size=8,
        bilinear_rank=8,
        bilinear_top_k=8,
    )
    dflash_with_sel = DFlash2Drafter.from_random_init(df_cfg, seed=52)
    dflash_with_sel.ingest_target_features(torch.randn(1, 3, 32))
    t_df = dflash_with_sel.propose_tree(anchor_tok=2, k=7, max_nodes=24, branch_factor=3)
    _assert_valid_tree(t_df, max_nodes=16)
    assert t_df.num_nodes == 16  # clamped within max_nodes <= 16
    assert all(s <= 1e-6 for s in t_df.scores[1:])  # cumulative log-probs <= 0

    df_cfg_nosel = DFlash2Config(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        block_size=6,
    )
    dflash_no_sel = DFlash2Drafter.from_random_init(df_cfg_nosel, seed=53)
    dflash_no_sel.path_selector = None
    dflash_no_sel.ingest_target_features(torch.randn(1, 3, 32))
    t_df_nosel = dflash_no_sel.propose_tree(anchor_tok=2, k=5, max_nodes=10, branch_factor=3)
    _assert_valid_tree(t_df_nosel, max_nodes=10)
    assert t_df_nosel.num_nodes == 10
    assert len(t_df_nosel.children[0]) >= 2  # true DDTree multi-branch even without path_selector

    dsp_cfg = DSpineB16Config(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        block_size=16,
        bilinear_rank=8,
        bilinear_top_k=8,
    )
    dspine = DSpineB16Drafter.from_random_init(dsp_cfg, seed=54)
    dspine.ingest_target_features(torch.randn(1, 3, 32))
    t_dsp = dspine.propose_tree(anchor_tok=3, k=10, max_nodes=20, branch_factor=3)
    _assert_valid_tree(t_dsp, max_nodes=16)
    assert t_dsp.num_nodes == 16


# (f) EVICT Ancestor-Closed Pruning + S2-MoE Component-1 Routing-Similarity Pruning


def test_evict_ancestor_closed_pruning_reduces_unique_experts_and_preserves_tree() -> None:
    """EVICT + S2-MoE Component-1 prunes high-unique-expert branches while keeping valid tree."""
    # Tree of 7 nodes:
    #   root(0, tok=0) -> [1(tok=10, shared experts), 2(tok=20, disjoint cold experts)]
    #   node 1 -> [3(tok=11, shared experts), 4(tok=12, shared experts)]
    #   node 2 -> [5(tok=21, disjoint cold experts), 6(tok=22, disjoint cold experts)]
    tree = _make_tree(
        token_ids=[0, 10, 20, 11, 12, 21, 22],
        parent_indices=[-1, 0, 0, 1, 1, 2, 2],
        node_dists=[None] + [_DraftDistribution(t, 1.0, is_point_mass=True) for t in [10, 20, 11, 12, 21, 22]],
        scores=[0.0, -0.20, -0.22, -0.45, -0.50, -0.60, -0.65],
    )
    _assert_valid_tree(tree, max_nodes=8)

    expert_map = {
        0: [0, 1],
        10: [0, 1],       # 100% expert reuse with root
        11: [0, 1],       # 100% expert reuse
        12: [1, 2],       # +1 new expert
        20: [30, 31],     # +2 disjoint cold experts
        21: [40, 41],     # +2 disjoint cold experts
        22: [50, 51],     # +2 disjoint cold experts
    }

    def predictor(toks: list[int] | tuple[int, ...]) -> dict[int, list[int]]:
        return {i: expert_map[int(t)] for i, t in enumerate(toks)}

    orig_unique = set()
    for t in tree.token_ids:
        orig_unique.update(expert_map[t])

    pruned, pred_out = evict_prune_tree(
        tree,
        expert_predictor=predictor,
        tier_cost_summary={"hot_ms": 0.2, "pcie_ms": 1.5, "cold_miss_ms": 3.0},
        routing_penalty_alpha=1.0,
        moe_weight_frac=0.60,
    )
    _assert_valid_tree(pruned, max_nodes=tree.num_nodes)
    assert pred_out is not None
    pruned_unique = set()
    for exps in pred_out.values():
        pruned_unique.update(exps)

    assert pruned.num_nodes < tree.num_nodes
    assert len(pruned_unique) < len(orig_unique), (
        f"Expected EVICT unique experts ({len(pruned_unique)}) < original ({len(orig_unique)})"
    )
    # High-reuse branch (10, 11, 12) must be kept over disjoint cold branch (20, 21, 22).
    assert 10 in pruned.token_ids
    assert 21 not in pruned.token_ids and 22 not in pruned.token_ids

    # Also test evict_prune_chain truncates disjoint tail under heavy cold-miss penalty.
    kept_k, chain_pred = evict_prune_chain(
        anchor_tok=0,
        draft_tokens=[10, 11, 20, 21, 22],
        confidences=[0.85, 0.85, 0.50, 0.40, 0.30],
        expert_predictor=predictor,
        tier_cost_summary={"hot_ms": 0.2, "pcie_ms": 1.5, "cold_miss_ms": 3.0},
        moe_weight_frac=0.60,
    )
    assert 1 <= kept_k <= 3
    assert chain_pred is not None and len(chain_pred) == kept_k + 1


# (g) TableTune k=0 Off-Switch, Tier 2.5 self_spec_drafter, and offload_prefetch_cb


def test_tabletune_k0_tier25_self_spec_and_offload_prefetch_hooks() -> None:
    """Verify TableTune k=0 skip_draft_kv_update, Tier 2.5 self_spec_drafter, and offload_prefetch_cb."""
    # 1. TableTune true k=0 off-switch when budget_controller selects M <= 1.
    moe_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6),
            num_experts=64,
            top_k_experts=8,
            moe_weight_frac=0.70,
            temporal_overlap=0.10,
            init_accept_rate=0.05,
        )
    )
    router_k0 = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
        ),
        budget_controller=moe_ctrl,
    )
    prop_k0 = router_k0.propose_route(
        last_token=7,
        tier_cost_summary={"hot_ms": 0.2, "pcie_ms": 2.0, "cold_miss_ms": 4.0},
    )
    assert isinstance(prop_k0, RoutedProposal)
    assert prop_k0.verify_m == 1
    assert prop_k0.draft_tokens == []
    assert prop_k0.skip_draft_kv_update is True
    assert prop_k0.verifier_mode == "auto"

    # 2. Tier 2.5 self_spec_drafter callback + expert_predictor + offload_prefetch_cb.
    prefetched_batches: list[list[int]] = []
    self_spec_calls: list[tuple[int, int]] = []

    def self_spec_cb(last_token: int, k: int) -> list[int]:
        self_spec_calls.append((last_token, k))
        return [last_token + 1, last_token + 2, last_token + 3][:k]

    def expert_pred(toks: list[int] | tuple[int, ...]) -> dict[int, list[int]]:
        return {i: [0, 1] for i in range(len(toks))}

    def prefetch_cb(draft_toks: list[int] | tuple[int, ...]) -> None:
        prefetched_batches.append([int(t) for t in draft_toks])

    router_ss = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=True,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
            verifier_mode="tev",
        ),
        self_spec_drafter=self_spec_cb,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85)),
        expert_predictor=expert_pred,
        offload_prefetch_cb=prefetch_cb,
    )
    # Populate TR as well to prove Tier 2.5 self_spec_drafter fires BEFORE TR fallback.
    assert router_ss.token_recycler is not None
    router_ss.token_recycler.update_row(10, [99, 98, 97])

    prop_ss = router_ss.propose_route(last_token=10, max_k=4)
    assert prop_ss.source == "self_spec"
    assert prop_ss.draft_tokens == [11, 12, 13]
    assert prop_ss.skip_draft_kv_update is False
    assert prop_ss.verifier_mode == "tev"
    assert prop_ss.predicted_experts is not None
    assert len(self_spec_calls) == 1
    assert router_ss.self_spec_hits == 1
    assert router_ss.token_recycling_hits == 0
    assert prefetched_batches == [[11, 12, 13]]

    # 3. Object-style self_spec_drafter with propose_with_dists and on_accept hook.
    class _ObjSelfSpec:
        def __init__(self) -> None:
            self.accepted_hist: list[int] = []

        def propose_with_dists(self, last_token_id: int, k: int, temperature: float = 0.0):
            del temperature
            toks = [last_token_id + 5, last_token_id + 6][:k]
            dists = [_DraftDistribution(t, 1.0, is_point_mass=True) for t in toks]
            return toks, dists, [0.8] * len(toks)

        def on_accept(self, n_acc: int) -> None:
            self.accepted_hist.append(n_acc)

    obj_ss = _ObjSelfSpec()
    router_obj = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
        ),
        self_spec_drafter=obj_ss,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.85)),
    )
    prop_obj = router_obj.propose_route(last_token=2, max_k=4)
    assert prop_obj.draft_tokens == [7, 8]
    dummy_logits = torch.zeros((3, 16), dtype=torch.float32)
    dummy_logits[0, 7] = 5.0
    dummy_logits[1, 8] = 5.0
    dummy_logits[2, 9] = 5.0
    ver = router_obj.verify_and_update(prop_obj, dummy_logits, temperature=0.0, anchor_token=2)
    assert ver.n_accepted == 2
    assert ver.emitted_tokens == [7, 8, 9]
    assert obj_ss.accepted_hist == [2]


def test_default_use_token_recycling_hardware_gating(monkeypatch) -> None:
    """High-SM CUDA GPUs (>= 100 SMs) disable token recycling in auto mode; smaller GPUs keep it."""
    from types import SimpleNamespace

    from mate.speculative import _default_use_token_recycling_for_device, _make_default_auto_router

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=0: SimpleNamespace(multi_processor_count=188),
    )
    assert _default_use_token_recycling_for_device("cuda:0") is False
    assert _default_use_token_recycling_for_device(None) is False
    assert _default_use_token_recycling_for_device("cpu") is True

    r_high = _make_default_auto_router(max_verify_len=8, device="cuda:0")
    assert r_high.config.use_token_recycling is False
    assert r_high.token_recycler is None

    r_override = _make_default_auto_router(max_verify_len=8, device="cuda:0", use_token_recycling=True)
    assert r_override.config.use_token_recycling is True
    assert r_override.token_recycler is not None

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=0: SimpleNamespace(multi_processor_count=58),
    )
    assert _default_use_token_recycling_for_device("cuda:0") is True
    r_l4 = _make_default_auto_router(max_verify_len=8, device="cuda:0")
    assert r_l4.config.use_token_recycling is True
    assert r_l4.token_recycler is not None

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=0: SimpleNamespace(multi_processor_count=100),
    )
    assert _default_use_token_recycling_for_device(0) is False


def test_router_duck_typed_tier2_block_and_tier3_ar_drafters() -> None:
    """UnifiedSpeculatorRouter supports duck-typed Tier 2 block drafters and Tier 3 AR drafters."""

    class _DuckBlockDrafter:
        needs_hidden_tap = True
        target_layer_ids = (1, 9, 17, 25, 33)
        block_size = 16

        def __init__(self) -> None:
            self.observed: list[tuple[list[int], bool, bool]] = []
            self.cropped_lens: list[int] = []
            self.reset_calls: int = 0
            self.propose_calls: int = 0

        def observe_tokens(self, tokens, *, target_features=None, hidden=None) -> None:
            self.observed.append((list(tokens), target_features is not None, hidden is not None))

        def propose(self, last_token: int, max_k: int = 15, temperature: float = 0.0, top_p: float = 1.0):
            del temperature, top_p
            self.propose_calls += 1
            toks = [int(last_token) + i + 1 for i in range(max_k)]
            dists = [_DraftDistribution(t, 1.0, is_point_mass=True) for t in toks]
            return toks, dists, [0.95] * len(toks)

        def crop(self, new_len: int) -> None:
            self.cropped_lens.append(int(new_len))

        def reset(self) -> None:
            self.reset_calls += 1

    blk = _DuckBlockDrafter()
    router_blk = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=True,
            use_token_recycling=False,
            max_verify_len=16,
            use_tree_verify=False,
        ),
        block_drafter=blk,
        budget_controller=AdaptiveMBudgetController(
            AdaptiveMBudgetConfig(allowed_m=(1, 2, 4, 8, 16), init_accept_rate=0.95)
        ),
    )
    assert router_blk.needs_hidden_tap is True
    assert router_blk.needs_hidden_states is True
    assert router_blk.target_layer_ids == (1, 9, 17, 25, 33)

    dummy_h = torch.zeros((1, 1, 8))
    router_blk.observe_tokens([10, 11, 12], hidden=dummy_h, target_features=(dummy_h,))
    assert len(blk.observed) == 1
    assert blk.observed[0] == ([10, 11, 12], True, True)

    prop_blk = router_blk.propose_route(last_token=12, max_k=15, temperature=0.0, top_p=1.0)
    assert prop_blk.tier == 2
    assert len(prop_blk.draft_tokens) == 15
    assert prop_blk.verify_m == 16
    assert blk.propose_calls == 1

    # Verify with first 3 drafts accepted -> accepted_path_indices has length 4 -> crop to 20 + 4 = 24.
    logits_blk = torch.zeros((16, 64), dtype=torch.float32)
    logits_blk[0, prop_blk.draft_tokens[0]] = 5.0
    logits_blk[1, prop_blk.draft_tokens[1]] = 5.0
    logits_blk[2, prop_blk.draft_tokens[2]] = 5.0
    logits_blk[3, 60] = 5.0
    ver_blk = router_blk.verify_and_update(
        prop_blk,
        logits_blk,
        target_kv_len_before=20,
        temperature=0.0,
        anchor_token=12,
    )
    assert ver_blk.n_accepted == 3
    assert blk.cropped_lens == [24]

    # Exact repeated suffix hit in Tier 1 bypasses Tier 2 neural block drafter.
    router_blk.observe_tokens([40, 41, 42, 43, 44, 40, 41, 42])
    prop_t1 = router_blk.propose_route(last_token=42, max_k=8)
    assert prop_t1.tier == 1
    assert prop_t1.neural_bypassed is True
    assert prop_t1.draft_tokens[:2] == [43, 44]
    assert blk.propose_calls == 1

    router_blk.reset_request()
    assert blk.reset_calls == 1

    class _DuckSmallModelDrafter:
        needs_hidden_tap = False
        target_layer_ids = None

        def __init__(self) -> None:
            self.observed: list[list[int]] = []
            self.rollbacks: list[int] = []
            self.reset_calls: int = 0

        def observe_tokens(self, tokens) -> None:
            self.observed.append(list(tokens))

        def propose(self, last_token: int, max_k: int = 5, temperature: float = 0.0, top_p: float = 1.0):
            del temperature, top_p
            toks = [int(last_token) + 10 + i for i in range(min(4, max_k))]
            dists = [_DraftDistribution(t, 1.0, is_point_mass=True) for t in toks]
            return toks, dists, [0.9] * len(toks)

        def rollback(self, new_len: int) -> None:
            self.rollbacks.append(int(new_len))

        def reset(self) -> None:
            self.reset_calls += 1

    sm = _DuckSmallModelDrafter()
    router_sm = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
            max_verify_len=8,
        ),
        ar_drafter=sm,
        budget_controller=AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.90)),
    )
    assert router_sm.needs_hidden_tap is False
    assert router_sm.needs_hidden_states is False
    assert router_sm.target_layer_ids is None

    router_sm.observe_tokens([1, 2, 3])
    assert sm.observed == [[1, 2, 3]]

    prop_sm = router_sm.propose_route(last_token=3, max_k=5)
    assert prop_sm.tier == 3
    assert prop_sm.draft_tokens == [13, 14, 15, 16]

    logits_sm = torch.zeros((5, 32), dtype=torch.float32)
    logits_sm[0, 13] = 5.0
    logits_sm[1, 14] = 5.0
    logits_sm[2, 29] = 5.0
    ver_sm = router_sm.verify_and_update(
        prop_sm,
        logits_sm,
        target_kv_len_before=10,
        temperature=0.0,
        anchor_token=3,
    )
    assert ver_sm.n_accepted == 2
    assert sm.rollbacks == [13]

    router_sm.reset_request()
    assert sm.reset_calls == 1


def test_cli_parser_accepts_draft_model_and_draft_bits() -> None:
    """CLI parser accepts --draft-model and --draft-bits on serve and chat subcommands."""
    from mate.cli import build_parser

    parser = build_parser()

    srv_args = parser.parse_args(
        [
            "serve",
            "Qwen/Qwen3-4B",
            "--draft-model",
            "z-lab/Qwen3-4B-DFlash-b16",
            "--draft-bits",
            "4",
        ]
    )
    assert srv_args.cmd == "serve"
    assert srv_args.draft_model == "z-lab/Qwen3-4B-DFlash-b16"
    assert srv_args.draft_bits == 4

    chat_args = parser.parse_args(
        [
            "chat",
            "Qwen/Qwen3-4B",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
            "--draft-bits",
            "3",
        ]
    )
    assert chat_args.cmd == "chat"
    assert chat_args.draft_model == "Qwen/Qwen3-0.6B"
    assert chat_args.draft_bits == 3

    default_args = parser.parse_args(["serve", "Qwen/Qwen3-4B"])
    assert default_args.draft_model is None
    assert default_args.draft_bits is None

