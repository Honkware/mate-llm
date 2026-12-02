"""Unit tests for GDN Single-Pass TreeWY+Bole, H2-FP8 state_mode=2, and dilated conv1d ring rollback."""
from __future__ import annotations

import random
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mate.cuda_ext._build import _strip_cpp_comments_and_strings
from mate.cuda_ext._ops_gdn import (
    GDN_STATE_BF16_SR,
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    ancestor_mask_to_parent_idx,
    conv1d_ring_commit,
    conv1d_ring_verify_rollback,
    e4m3fn_dequantize_rows,
    e4m3fn_quantize_rows,
    gdn_decode_step_h2fp8,
    gdn_decode_step_unified,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_ref,
    gdn_treewy_commit,
    gdn_treewy_verify,
    parent_idx_to_ancestor_mask,
)


def _make_random_tree_parents(n_nodes: int, seed: int, permute: bool = False) -> torch.Tensor:
    rng = random.Random(seed)
    parents = [-1]
    for i in range(1, n_nodes):
        parents.append(rng.randint(0, i - 1))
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


def _make_binary_tree_parents(n_nodes: int) -> torch.Tensor:
    parents = [-1]
    for i in range(1, n_nodes):
        parents.append((i - 1) // 2)
    return torch.tensor(parents, dtype=torch.int32)


def _sequential_gdn_tree_ref(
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
) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
    """Exact branch-by-branch sequential FP32 Gated DeltaNet reference (handles arbitrary node order)."""
    bs, n_nodes, _ = qkv_tree.shape
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    rep = num_v_heads // num_k_heads
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)

    _, _, topo = parent_idx_to_ancestor_mask(parent_idx)
    parents = [int(p) for p in parent_idx.tolist()]

    out_f32 = torch.empty((bs, n_nodes, val_dim), dtype=torch.float32)
    all_states: list[list[torch.Tensor]] = []

    for b_idx in range(bs):
        node_states: list[torch.Tensor] = [torch.empty(0)] * n_nodes
        s_root = state_init[b_idx].to(torch.float32)
        for i in topo:
            p = parents[i]
            s_prev = s_root if p < 0 else node_states[p]
            q_raw, k_raw, v_raw = torch.split(qkv_tree[b_idx, i].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1)
            q = q_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
            k = k_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
            v = v_raw.view(num_v_heads, head_v_dim)
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (head_k_dim ** -0.5)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            decay = (neg_exp_alog * F.softplus(a_tree[b_idx, i].to(torch.float32) + dt_f32)).exp()
            beta = torch.sigmoid(b_tree[b_idx, i].to(torch.float32))
            s_dec = s_prev * decay[:, None, None]
            kv_mem = (s_dec * k.unsqueeze(-1)).sum(dim=-2)
            delta = (v - kv_mem) * beta.unsqueeze(-1)
            s_cur = s_dec + k.unsqueeze(-1) * delta.unsqueeze(-2)
            node_states[i] = s_cur
            o = (s_cur * q.unsqueeze(-1)).sum(dim=-2)
            o = o * torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + norm_eps)
            z_i = z_tree[b_idx, i].to(torch.float32).view(num_v_heads, head_v_dim)
            o = o * nw_f32.view(1, head_v_dim) * F.silu(z_i)
            out_f32[b_idx, i].copy_(o.reshape(val_dim))
        all_states.append(node_states)

    return out_f32, all_states


# 1. Single-Pass Closed-Form TreeWY + Bole Tree Verifier Tests


@pytest.mark.parametrize(
    "topology,n_nodes,head_dim",
    [
        ("chain", 16, 128),
        ("chain", 32, 64),
        ("binary", 15, 128),
        ("binary", 31, 64),
        ("random", 16, 128),
        ("random", 32, 128),
        ("random_permuted", 16, 64),
        ("random_permuted", 32, 64),
    ],
)
def test_treewy_closed_form_matches_sequential_delta_rule(
    topology: str,
    n_nodes: int,
    head_dim: int,
) -> None:
    """Closed-form TreeWY verify matches sequential delta-rule recurrence to <= 1e-4 FP32."""
    torch.manual_seed(100 + n_nodes + head_dim)
    bs, hk, hv = 2, 2, 4
    qkv_dim = hk * head_dim * 2 + hv * head_dim
    val_dim = hv * head_dim

    if topology == "chain":
        parent_idx = torch.arange(-1, n_nodes - 1, dtype=torch.int32)
    elif topology == "binary":
        parent_idx = _make_binary_tree_parents(n_nodes)
    elif topology == "random":
        parent_idx = _make_random_tree_parents(n_nodes, seed=42 + n_nodes, permute=False)
    else:
        parent_idx = _make_random_tree_parents(n_nodes, seed=99 + n_nodes, permute=True)

    state_init = torch.randn(bs, hv, head_dim, head_dim, dtype=torch.float32) * 0.25
    state_before = state_init.clone()
    qkv_tree = torch.randn(bs, n_nodes, qkv_dim, dtype=torch.float32) * 0.5
    z_tree = torch.randn(bs, n_nodes, val_dim, dtype=torch.float32) * 0.5
    a_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.4 - 1.5
    b_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.6
    A_log = torch.linspace(-2.0, -0.5, hv, dtype=torch.float32)
    dt_bias = torch.randn(hv, dtype=torch.float32) * 0.2
    norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.3 + 1.0

    ref_out, _ = _sequential_gdn_tree_ref(
        qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w, state_init,
        parent_idx, hk, hv, head_dim, head_dim, norm_eps=1e-6,
    )
    got_out = gdn_treewy_verify(
        qkv_tree=qkv_tree,
        z_tree=z_tree,
        a_tree=a_tree,
        b_tree=b_tree,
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

    assert torch.equal(state_init, state_before), "read-only TreeWY must not mutate state_ckpt"
    max_err = float((got_out - ref_out).abs().max().item())
    assert max_err <= 1e-4, f"{topology} N={n_nodes} D={head_dim} max_abs_err={max_err:.3e} > 1e-4"


def test_treewy_strict_ancestor_mask_and_replay_tape_parity() -> None:
    """TreeWY accepts 2D/1D strict ancestor masks and ReplaySSM pending tape with <= 1e-4 parity."""
    torch.manual_seed(2026)
    bs, hk, hv, hd = 1, 1, 2, 128
    n_nodes = 16
    w_tape = 4
    qkv_dim = hk * hd * 2 + hv * hd
    val_dim = hv * hd

    parent_idx = _make_random_tree_parents(n_nodes, seed=77, permute=False)
    _, sanc_bool, _ = parent_idx_to_ancestor_mask(parent_idx)
    bitmask_1d = torch.zeros((n_nodes,), dtype=torch.int64)
    for i in range(n_nodes):
        m = 0
        for j in range(n_nodes):
            if bool(sanc_bool[i, j].item()):
                m |= 1 << j
        bitmask_1d[i] = m

    assert torch.equal(ancestor_mask_to_parent_idx(sanc_bool), parent_idx)
    assert torch.equal(ancestor_mask_to_parent_idx(bitmask_1d), parent_idx)

    state_ckpt = torch.randn(bs, hv, hd, hd, dtype=torch.float32) * 0.2
    tape_qkv = torch.randn(bs, w_tape, qkv_dim, dtype=torch.float32) * 0.4
    tape_a = torch.randn(bs, w_tape, hv, dtype=torch.float32) * 0.3 - 1.0
    tape_b = torch.randn(bs, w_tape, hv, dtype=torch.float32) * 0.4
    tape_len = torch.tensor([w_tape], dtype=torch.int32)

    qkv_tree = torch.randn(bs, n_nodes, qkv_dim, dtype=torch.float32) * 0.4
    z_tree = torch.randn(bs, n_nodes, val_dim, dtype=torch.float32) * 0.4
    a_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.3 - 1.0
    b_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.4
    A_log = torch.full((hv,), -1.2, dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)
    norm_w = torch.ones((hd,), dtype=torch.float32)

    ref_out = gdn_tree_verify_ref(
        qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
        state_ckpt, None, tape_qkv, tape_a, tape_b, tape_len,
        parent_idx, None, hk, hv, 128, 1e-6, return_float=True,
    )
    assert isinstance(ref_out, torch.Tensor)

    out_from_2d = gdn_treewy_verify(
        qkv_tree=qkv_tree, z_tree=z_tree, a_tree=a_tree, b_tree=b_tree,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w, state_ckpt=state_ckpt,
        tape_qkv_opt=tape_qkv, tape_a_opt=tape_a, tape_b_opt=tape_b, tape_len_t_opt=tape_len,
        strict_ancestor_mask_t=sanc_bool,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=hd, head_v_dim=hd,
    )
    out_from_1d = gdn_treewy_verify(
        qkv_tree=qkv_tree, z_tree=z_tree, a_tree=a_tree, b_tree=b_tree,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w, state_ckpt=state_ckpt,
        tape_qkv_opt=tape_qkv, tape_a_opt=tape_a, tape_b_opt=tape_b, tape_len_t_opt=tape_len,
        strict_ancestor_mask_t=bitmask_1d,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=hd, head_v_dim=hd,
    )
    assert float((out_from_2d - ref_out).abs().max().item()) <= 1e-4
    assert torch.equal(out_from_2d, out_from_1d)

    # Verify H2-FP8 checkpoint mode in TreeWY also matches sequential H2-FP8 tree reference <= 1e-4.
    s_fp8, s_sc = gdn_state_to_h2_fp8(state_ckpt, scale_dtype=torch.float16, out_dtype=torch.float8_e4m3fn)
    ref_h2 = gdn_tree_verify_ref(
        qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
        s_fp8, s_sc, tape_qkv, tape_a, tape_b, tape_len,
        parent_idx, None, hk, hv, 128, 1e-6, return_float=True,
    )
    assert isinstance(ref_h2, torch.Tensor)
    got_h2 = gdn_treewy_verify(
        qkv_tree=qkv_tree, z_tree=z_tree, a_tree=a_tree, b_tree=b_tree,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w, state_ckpt=s_fp8,
        state_row_scale_opt=s_sc,
        tape_qkv_opt=tape_qkv, tape_a_opt=tape_a, tape_b_opt=tape_b, tape_len_t_opt=tape_len,
        parent_idx_t=parent_idx,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=hd, head_v_dim=hd,
        state_mode=GDN_STATE_H2_FP8,
    )
    assert float((got_h2 - ref_h2).abs().max().item()) <= 1e-4


def test_treewy_inplace_commit_and_companion_commit_parity() -> None:
    """In-place accept_path commit in TreeWY and companion gdn_treewy_commit match exact path state."""
    torch.manual_seed(314)
    bs, hk, hv, hd = 2, 1, 2, 64
    n_nodes = 15
    qkv_dim = hk * hd * 2 + hv * hd
    val_dim = hv * hd

    parent_idx = _make_binary_tree_parents(n_nodes)
    # Path 0 -> 2 -> 6 -> 14 for batch 0; shorter path 0 -> 1 -> 3 (-1 pad) for batch 1.
    accept_path = torch.tensor([[0, 2, 6, 14], [0, 1, 3, -1]], dtype=torch.int32)

    state_init = torch.randn(bs, hv, hd, hd, dtype=torch.float32) * 0.2
    qkv_tree = torch.randn(bs, n_nodes, qkv_dim, dtype=torch.float32) * 0.4
    z_tree = torch.randn(bs, n_nodes, val_dim, dtype=torch.float32) * 0.4
    a_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.3 - 1.2
    b_tree = torch.randn(bs, n_nodes, hv, dtype=torch.float32) * 0.4
    A_log = torch.full((hv,), -1.0, dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)
    norm_w = torch.ones((hd,), dtype=torch.float32)

    ref_out, all_states = _sequential_gdn_tree_ref(
        qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w, state_init,
        parent_idx, hk, hv, hd, hd,
    )

    # 1. Single-pass verify + in-place commit
    s_fused = state_init.clone()
    got_out = gdn_treewy_verify(
        qkv_tree=qkv_tree, z_tree=z_tree, a_tree=a_tree, b_tree=b_tree,
        A_log=A_log, dt_bias=dt_bias, norm_w=norm_w, state_ckpt=s_fused,
        parent_idx_t=parent_idx, accept_path_opt=accept_path,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=hd, head_v_dim=hd,
    )
    assert float((got_out - ref_out).abs().max().item()) <= 1e-4
    assert float((s_fused[0] - all_states[0][14]).abs().max().item()) <= 1e-4
    assert float((s_fused[1] - all_states[1][3]).abs().max().item()) <= 1e-4

    # 2. Companion commit op
    s_comp = state_init.clone()
    gdn_treewy_commit(
        qkv_tree=qkv_tree, a_tree=a_tree, b_tree=b_tree, A_log=A_log, dt_bias=dt_bias,
        state=s_comp, accept_path_t=accept_path,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=hd, head_v_dim=hd,
    )
    assert float((s_comp[0] - all_states[0][14]).abs().max().item()) <= 1e-4
    assert float((s_comp[1] - all_states[1][3]).abs().max().item()) <= 1e-4


# 2. H2-FP8 (state_mode=2) Footprint, Round-Trip, and Multi-Step Decode Parity


def test_h2fp8_exact_4x_compression_and_roundtrip() -> None:
    """H2-FP8 state payload achieves exact 4.0x compression vs FP32 (2.0x vs BF16) with low error."""
    torch.manual_seed(7)
    bs, hv, dk, dv = 4, 8, 128, 128
    s_f32 = torch.randn(bs, hv, dk, dv, dtype=torch.float32) * 0.5
    s_bf16 = s_f32.to(torch.bfloat16)

    for out_dt in (torch.uint8, torch.float8_e4m3fn):
        for sc_dt in (torch.float32, torch.float16):
            s_fp8, s_sc = gdn_state_to_h2_fp8(
                s_f32, pace_clip_alpha=0.0, last_decay=0.95, scale_dtype=sc_dt, out_dtype=out_dt,
            )
            assert s_fp8.shape == (bs, hv, dk, dv)
            assert s_sc.shape == (bs, hv, dk)
            assert s_fp8.element_size() == 1
            assert s_f32.nbytes == 4 * s_fp8.nbytes
            assert s_bf16.nbytes == 2 * s_fp8.nbytes

            s_rec = gdn_state_from_h2_fp8(s_fp8, s_sc)
            rel_err = float((s_rec - s_f32).norm().item() / s_f32.norm().item())
            assert rel_err < 0.04, f"H2-FP8 roundtrip rel_err too high: {rel_err:.4f}"

    # Verify Qwen3.8-27B B=64 sizing math: 48 GDN layers * 64 batch * 48 heads * 128 * 128
    fp32_bytes_27b_b64 = 48 * 64 * 48 * 128 * 128 * 4
    fp8_bytes_27b_b64 = 48 * 64 * 48 * 128 * 128 * 1
    assert fp32_bytes_27b_b64 / fp8_bytes_27b_b64 == 4.0
    assert abs((fp8_bytes_27b_b64 / (1024 ** 3)) - 2.25) < 0.01


def test_h2fp8_multistep_decode_parity_vs_fp32_and_bf16sr() -> None:
    """Multi-step H2-FP8 (state_mode=2) decode closely tracks FP32 and BF16-SR across 64 tokens."""
    torch.manual_seed(17)
    bs, hk, hv, hd = 2, 2, 4, 128
    n_steps = 64
    qkv_dim = hk * hd * 2 + hv * hd
    val_dim = hv * hd

    qkv_seq = torch.randn(n_steps, bs, qkv_dim, dtype=torch.float32) * 0.4
    z_seq = torch.randn(n_steps, bs, val_dim, dtype=torch.float32) * 0.4
    a_seq = torch.randn(n_steps, bs, hv, dtype=torch.float32) * 0.3 - 2.0
    b_seq = torch.randn(n_steps, bs, hv, dtype=torch.float32) * 0.5
    A_log = torch.full((hv,), -1.5, dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)
    norm_w = torch.ones((hd,), dtype=torch.float32)

    s_f32 = torch.zeros(bs, hv, hd, hd, dtype=torch.float32)
    s_bf16 = torch.zeros(bs, hv, hd, hd, dtype=torch.bfloat16)
    s_fp8 = torch.zeros(bs, hv, hd, hd, dtype=torch.float8_e4m3fn)
    s_sc = torch.ones(bs, hv, hd, dtype=torch.float16)
    s_fp8_sr = torch.zeros(bs, hv, hd, hd, dtype=torch.uint8)
    s_sc_sr = torch.ones(bs, hv, hd, dtype=torch.float32)

    outs_f32 = []
    outs_bf16 = []
    outs_fp8 = []
    outs_fp8_sr = []

    for t in range(n_steps):
        o0 = gdn_decode_step_unified(
            qkv_seq[t], z_seq[t], a_seq[t], b_seq[t], A_log, dt_bias, norm_w,
            s_f32, hk, hv, hd, hd, state_mode=GDN_STATE_FP32,
        )
        o1 = gdn_decode_step_unified(
            qkv_seq[t], z_seq[t], a_seq[t], b_seq[t], A_log, dt_bias, norm_w,
            s_bf16, hk, hv, hd, hd, state_mode=GDN_STATE_BF16_SR,
        )
        o2 = gdn_decode_step_unified(
            qkv_seq[t], z_seq[t], a_seq[t], b_seq[t], A_log, dt_bias, norm_w,
            s_fp8, hk, hv, hd, hd, state_mode=GDN_STATE_H2_FP8, state_row_scale=s_sc,
            use_sr=False,
        )
        o2_sr = gdn_decode_step_h2fp8(
            qkv_seq[t], z_seq[t], a_seq[t], b_seq[t], A_log, dt_bias, norm_w,
            s_fp8_sr, s_sc_sr, hk, hv, hd, hd, use_sr=True,
        )
        outs_f32.append(o0)
        outs_bf16.append(o1)
        outs_fp8.append(o2)
        outs_fp8_sr.append(o2_sr)

    y_f32 = torch.stack(outs_f32, dim=0)
    y_bf16 = torch.stack(outs_bf16, dim=0)
    y_fp8 = torch.stack(outs_fp8, dim=0)
    y_fp8_sr = torch.stack(outs_fp8_sr, dim=0)

    cos_bf16 = float(F.cosine_similarity(y_bf16.flatten(), y_f32.flatten(), dim=0).item())
    cos_fp8 = float(F.cosine_similarity(y_fp8.flatten(), y_f32.flatten(), dim=0).item())
    cos_fp8_sr = float(F.cosine_similarity(y_fp8_sr.flatten(), y_f32.flatten(), dim=0).item())
    assert cos_bf16 > 0.999, f"BF16-SR cosine too low: {cos_bf16:.5f}"
    assert cos_fp8 > 0.99, f"H2-FP8 RTN cosine too low: {cos_fp8:.5f}"
    assert cos_fp8_sr > 0.99, f"H2-FP8 SR cosine too low: {cos_fp8_sr:.5f}"

    # Verify explicit PACE clip bound on decode step.
    s_clip_fp8 = s_fp8.clone()
    s_clip_sc = s_sc.clone()
    _ = gdn_decode_step_h2fp8(
        qkv_seq[0] * 100.0, z_seq[0], a_seq[0], b_seq[0], A_log, dt_bias, norm_w,
        s_clip_fp8, s_clip_sc, hk, hv, hd, hd, pace_clip_alpha=1.25,
    )
    s_hat_clip = e4m3fn_dequantize_rows(s_clip_fp8, s_clip_sc)
    assert float(s_hat_clip.abs().max().item()) <= 1.30


# 3. O(1) PLE Dilated Conv1d Rollback Ring Buffer Tests


def _sequential_dilated_conv1d_ref(
    x_seq: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    apply_silu: bool,
) -> torch.Tensor:
    """Exact full-history sequential causal dilated conv1d reference on x_seq [B, T, C]."""
    bs, t_len, channels = x_seq.shape
    k_sz = int(weight.shape[-1])
    w = weight.reshape(channels, k_sz).to(torch.float32)
    b = bias.reshape(channels).to(torch.float32) if bias is not None else None
    xf = x_seq.to(torch.float32)
    out = torch.empty((bs, t_len, channels), dtype=torch.float32)
    for t in range(t_len):
        acc = b.unsqueeze(0).expand(bs, -1).clone() if b is not None else torch.zeros((bs, channels))
        for k in range(k_sz):
            tau = t - (k_sz - 1 - k) * dilation
            if tau >= 0:
                acc = acc + xf[:, tau, :] * w[:, k].unsqueeze(0)
        if apply_silu:
            acc = F.silu(acc)
        out[:, t, :].copy_(acc)
    return out


@pytest.mark.parametrize(
    "kernel_size,dilation,apply_silu,with_bias",
    [
        (4, 1, True, True),
        (4, 2, True, True),
        (3, 4, False, True),
        (5, 3, True, False),
        (1, 2, True, True),
    ],
)
def test_dilated_conv1d_ring_verify_rollback_matches_sequential(
    kernel_size: int,
    dilation: int,
    apply_silu: bool,
    with_bias: bool,
) -> None:
    """Multi-round verify + reject + partial-commit ring buffer matches exact sequential conv1d."""
    torch.manual_seed(500 + kernel_size * 10 + dilation)
    bs, channels = 2, 16
    total_committed_target = 35
    x_full = torch.randn(bs, total_committed_target, channels, dtype=torch.float32) * 0.6
    weight = torch.randn(channels, kernel_size, dtype=torch.float32) * 0.4
    bias = torch.randn(channels, dtype=torch.float32) * 0.2 if with_bias else None

    y_ref = _sequential_dilated_conv1d_ref(x_full, weight, bias, dilation=dilation, apply_silu=apply_silu)

    ring_len = max(1, (kernel_size - 1) * dilation)
    ring_state = torch.zeros(bs, channels, ring_len, dtype=torch.float32)
    ring_pos = torch.zeros(bs, dtype=torch.int64)

    # Simulate alternating speculative drafts with rejections (rollback) and partial commits.
    cur = 0
    step_sizes = [5, 4, 6, 3, 5, 7, 5]
    accept_counts = [3, 0, 4, 3, 2, 5, 5]
    out_chunks: list[torch.Tensor] = []

    idx = 0
    while cur < total_committed_target:
        m = min(step_sizes[idx % len(step_sizes)], total_committed_target - cur)
        n_acc = min(accept_counts[idx % len(accept_counts)], m)
        idx += 1

        # Build draft chunk where suffix after n_acc is bogus noise that MUST be rolled back!
        x_spec = x_full[:, cur : cur + m, :].clone()
        if n_acc < m:
            x_spec[:, n_acc:, :] = torch.randn_like(x_spec[:, n_acc:, :]) * 10.0

        ring_before = ring_state.clone()
        pos_before = ring_pos.clone()

        # Phase 1: strictly read-only verify (O(1) rollback: zero state writes).
        y_spec = conv1d_ring_verify_rollback(
            x_spec, ring_state, ring_pos, weight, bias=bias,
            dilation=dilation, apply_silu=apply_silu,
        )
        assert torch.equal(ring_state, ring_before)
        assert torch.equal(ring_pos, pos_before)

        if n_acc > 0:
            out_chunks.append(y_spec[:, :n_acc, :])
            # Phase 2: commit ONLY accepted tokens.
            conv1d_ring_commit(
                x_spec, ring_state, ring_pos,
                torch.full((bs,), n_acc, dtype=torch.int32),
            )
            cur += n_acc
        else:
            # Full reject -> O(1) rollback: commit with 0 accepted leaves ring untouched!
            conv1d_ring_commit(
                x_spec, ring_state, ring_pos,
                torch.zeros((bs,), dtype=torch.int32),
            )
            assert torch.equal(ring_state, ring_before)
            assert torch.equal(ring_pos, pos_before)

        # Prevent infinite loop if cur didn't advance on last chunk
        if cur == total_committed_target:
            break

    y_got = torch.cat(out_chunks, dim=1)
    assert y_got.shape == y_ref.shape
    max_err = float((y_got - y_ref).abs().max().item())
    assert max_err <= 1e-5, f"K={kernel_size} d={dilation} max_err={max_err:.3e}"


def test_dilated_conv1d_ring_tree_verify_and_path_commit() -> None:
    """Tree-structured dilated conv1d ring verify + accept_path commit matches sequential replay."""
    torch.manual_seed(808)
    bs, channels = 1, 12
    kernel_size, dilation = 4, 2
    prefix_len = 9
    weight = torch.randn(channels, kernel_size, dtype=torch.float32) * 0.5
    bias = torch.randn(channels, dtype=torch.float32) * 0.1

    x_prefix = torch.randn(bs, prefix_len, channels, dtype=torch.float32) * 0.5
    ring_len = (kernel_size - 1) * dilation
    ring_state = torch.zeros(bs, channels, ring_len, dtype=torch.float32)
    ring_pos = torch.zeros(bs, dtype=torch.int64)

    # Commit prefix via verify+commit.
    y_pref = conv1d_ring_verify_rollback(
        x_prefix, ring_state, ring_pos, weight, bias=bias,
        accept_len_opt=torch.tensor([prefix_len], dtype=torch.int32),
        dilation=dilation, apply_silu=True,
    )
    assert int(ring_pos[0].item()) == prefix_len

    # Tree of 7 nodes: 0(-1) -> 1(0), 2(0); 1 -> 3(1), 4(1); 2 -> 5(2) -> 6(5)
    parent_idx = torch.tensor([-1, 0, 0, 1, 1, 2, 5], dtype=torch.int32)
    x_tree = torch.randn(bs, 7, channels, dtype=torch.float32) * 0.5
    accept_path = torch.tensor([0, 2, 5, 6], dtype=torch.int32)

    y_tree = conv1d_ring_verify_rollback(
        x_tree, ring_state, ring_pos, weight, bias=bias,
        parent_idx_opt=parent_idx,
        accept_len_opt=torch.tensor([len(accept_path)], dtype=torch.int32),
        accept_path_opt=accept_path,
        dilation=dilation, apply_silu=True,
    )
    assert int(ring_pos[0].item()) == prefix_len + len(accept_path)

    # Check both branches against exact sequential dilated conv1d!
    branch_a = [0, 1, 4]
    seq_a = torch.cat([x_prefix, x_tree[:, branch_a, :]], dim=1)
    ref_a = _sequential_dilated_conv1d_ref(seq_a, weight, bias, dilation=dilation, apply_silu=True)
    assert float((y_tree[:, branch_a, :] - ref_a[:, prefix_len:, :]).abs().max().item()) <= 1e-5

    branch_b = [0, 2, 5, 6]
    seq_b = torch.cat([x_prefix, x_tree[:, branch_b, :]], dim=1)
    ref_b = _sequential_dilated_conv1d_ref(seq_b, weight, bias, dilation=dilation, apply_silu=True)
    assert float((y_tree[:, branch_b, :] - ref_b[:, prefix_len:, :]).abs().max().item()) <= 1e-5

    # Next token after committing branch_b must see committed branch_b inside the ring buffer!
    x_next = torch.randn(bs, 3, channels, dtype=torch.float32) * 0.5
    y_next = conv1d_ring_verify_rollback(
        x_next, ring_state, ring_pos, weight, bias=bias,
        dilation=dilation, apply_silu=True,
    )
    seq_full = torch.cat([seq_b, x_next], dim=1)
    ref_full = _sequential_dilated_conv1d_ref(seq_full, weight, bias, dilation=dilation, apply_silu=True)
    assert float((y_pref - ref_full[:, :prefix_len, :]).abs().max().item()) <= 1e-5
    assert float((y_next - ref_full[:, prefix_len + len(branch_b) :, :]).abs().max().item()) <= 1e-5


# 4. CUDA Source Invariants (ASCII, Balanced Braces, Launch Bounds, Exports)


def test_mate_gdn_cuda_source_invariants() -> None:
    """Verify mate_gdn.cu and mate_gdn.cuh are pure ASCII, balanced, bounded, and export new ops."""
    root = Path(__file__).resolve().parent.parent / "mate" / "csrc"
    for fname in ("mate_gdn.cuh", "mate_gdn.cu"):
        src = (root / fname).read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in src), f"{fname} contains non-ASCII characters"
        stripped = _strip_cpp_comments_and_strings(src)
        for op, cl in (("{", "}"), ("(", ")"), ("[", "]")):
            depth = 0
            for ch in stripped:
                if ch == op:
                    depth += 1
                elif ch == cl:
                    depth -= 1
                assert depth >= 0, f"{fname} has unmatched {cl}"
            assert depth == 0, f"{fname} has unbalanced {op}/{cl}: {depth}"

    cu_src = (root / "mate_gdn.cu").read_text(encoding="utf-8")
    cuh_src = (root / "mate_gdn.cuh").read_text(encoding="utf-8")

    # Every __global__ kernel in mate_gdn.cu must declare explicit __launch_bounds__.
    globals_found = list(re.finditer(r"__global__\s+void\b([^\n]*)", cu_src))
    assert len(globals_found) >= 15
    for m in globals_found:
        assert "__launch_bounds__" in m.group(1), (
            f"missing __launch_bounds__ on kernel line: {m.group(0)}"
        )

    for sym in (
        "mate_cuda_gdn_decode_step_h2fp8",
        "mate_cuda_gdn_treewy_verify",
        "mate_cuda_gdn_treewy_commit",
        "mate_cuda_conv1d_ring_verify_rollback",
        "mate_cuda_conv1d_ring_commit",
    ):
        assert sym in cuh_src, f"{sym} missing from mate_gdn.cuh"
        assert f'"{sym}"' in cu_src, f"{sym} not registered in mate_gdn::register_gdn_ops"
    assert "roundf(" not in cu_src, "mate_gdn.cu must not use roundf("
    assert "roundf(" not in cuh_src, "mate_gdn.cuh must not use roundf("


def test_round8_gdn_verify_and_commit_occupancy_invariants() -> None:
    """Verify MAX_M=8/16/32 templated TreeWY verify SMEM sizing and batched commit 2-CTA occupancy."""
    cu_path = Path(__file__).resolve().parent.parent / "mate" / "csrc" / "mate_gdn.cu"
    cu_src = cu_path.read_text(encoding="utf-8")

    # 1. Verify templated MAX_M=8/16/32 verify kernel signature, SMEM sizing, and strides.
    verify_start = cu_src.index("gdn_treewy_verify_128_kernel(")
    verify_end = cu_src.index("gdn_treewy_verify_general_kernel(")
    verify_header = cu_src[verify_start - 220 : verify_start + 64]
    verify_block = cu_src[verify_start - 220 : verify_end]

    assert "int MAX_M = 32" in verify_header
    assert "int MIN_BLOCKS = 1" in verify_header
    assert "__launch_bounds__(512, MIN_BLOCKS)" in verify_header

    for snippet in (
        "float sh_A[MAX_M * 128]",
        "float sh_B[MAX_M * 128]",
        "BUF_ROWS = (MAX_M <= 16) ? 16 : 4",
        "float sh_buf[BUF_ROWS * 128]",
        "float sh_M[MAX_M * MAX_M]",
        "float sh_QK[MAX_M * MAX_M]",
        "sh_M[i * MAX_M + j]",
        "sh_QK[i * MAX_M + j]",
        "if constexpr (MAX_M <= 16)",
        "if constexpr (!IS_H2_FP8 && MAX_M <= 16)",
        "cudaFuncAttributePreferredSharedMemoryCarveout",
        "gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 8>",
        "gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 16>",
        "gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 32>",
    ):
        assert snippet in verify_block, f"missing expected MAX_M verify snippet: {snippet}"

    assert "sh_M[i * 32 + j]" not in verify_block, "stale 32-stride sh_M indexing in verify kernel"
    assert "sh_QK[i * 32 + j]" not in verify_block, "stale 32-stride sh_QK indexing in verify kernel"
    assert "sh_B + (16 + rg * 4) * 128" not in verify_block, "stale sh_B scratch offset in Step 4a"
    assert "sh_A + (16 + rg * 4) * 128" not in verify_block, "stale sh_A scratch offset in Step 4b"

    # Both host launchers must dispatch through gdn_launch_treewy_verify_128.
    fwht_fn_start = cu_src.index("std::vector<torch::Tensor> mate_cuda_gdn_tree_verify_fwht_i8(")
    fwht_fn_end = cu_src.index("torch::Tensor mate_cuda_gdn_decode_step_h2fp8(")
    fwht_fn_body = cu_src[fwht_fn_start:fwht_fn_end]
    assert "gdn_launch_treewy_verify_128<GDN_STATE_H2_FP8, true>" in fwht_fn_body
    assert "gdn_launch_treewy_verify_128<GDN_STATE_BF16_SR, true>" in fwht_fn_body
    assert "gdn_launch_treewy_verify_128<GDN_STATE_FP32, true>" in fwht_fn_body

    treewy_fn_start = cu_src.index("torch::Tensor mate_cuda_gdn_treewy_verify(")
    treewy_fn_end = cu_src.index("static void mate_cuda_gdn_treewy_commit_impl(")
    treewy_fn_body = cu_src[treewy_fn_start:treewy_fn_end]
    assert "gdn_launch_treewy_verify_128<GDN_STATE_H2_FP8, false>" in treewy_fn_body
    assert "gdn_launch_treewy_verify_128<GDN_STATE_BF16_SR, false>" in treewy_fn_body
    assert "gdn_launch_treewy_verify_128<GDN_STATE_FP32, false>" in treewy_fn_body

    # 2. Verify batched commit kernel spill-free launch bounds and parallel warp pre-norm for alen <= 16.
    commit_start = cu_src.index("gdn_treewy_commit_batched_128_kernel(")
    commit_end = cu_src.index("gdn_conv_commit_batched_kernel(")
    commit_header = cu_src[commit_start - 140 : commit_start + 64]
    commit_block = cu_src[commit_start - 140 : commit_end]

    assert "__launch_bounds__(512, 1)" in commit_header
    for snippet in (
        "float sh_k_all[16 * 128]",
        "float sh_v_all[16 * 128]",
        "float sh_decay_arr[16]",
        "float sh_beta_arr[16]",
        "if (alen <= 16)",
        "if (warp_id < alen)",
        "sh_decay_arr[warp_id]",
        "sh_beta_arr[warp_id]",
        "gdn_commit_batched_128_configure_carveout_once",
    ):
        assert snippet in commit_block, f"missing expected batched commit snippet: {snippet}"


def test_round9_corrx0_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gdn_corrx0_enabled defaults to True and honors MATE_GDN_CORRX0=0 and explicit args."""
    from mate.hybrid_decode import HybridFastDecodeRunner

    assert HybridFastDecodeRunner.gdn_corrx0_enabled is True

    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 64)
            self.layers = torch.nn.ModuleList()
            self.norm = torch.nn.RMSNorm(64)

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "hidden_size": 64,
                    "num_hidden_layers": 0,
                    "vocab_size": 32,
                    "rms_norm_eps": 1e-6,
                },
            )()
            self.model = _DummyBackbone()
            self.lm_head = torch.nn.Linear(64, 32, bias=False)

    model = _DummyModel()
    monkeypatch.delenv("MATE_GDN_CORRX0", raising=False)
    r_def = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)
    assert r_def.gdn_corrx0_enabled is True

    monkeypatch.setenv("MATE_GDN_CORRX0", "0")
    r_env_off = HybridFastDecodeRunner(model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False)
    assert r_env_off.gdn_corrx0_enabled is False

    r_exp_on = HybridFastDecodeRunner(
        model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False, gdn_corrx0_enabled=True
    )
    assert r_exp_on.gdn_corrx0_enabled is True

    monkeypatch.setenv("MATE_GDN_CORRX0", "1")
    r_exp_off = HybridFastDecodeRunner(
        model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False, gdn_corrx0_enabled=False
    )
    assert r_exp_off.gdn_corrx0_enabled is False


def test_round9_input_already_rotated_sibling_fusion_parity() -> None:
    """Verify FusedTrellisProjection fuses input_already_rotated siblings even with distinct signs_in."""
    from mate.double_hadamard import DoubleHadamardTrellisLinear
    from mate.fast_decode import _FusedDoubleHadamardProjection, _try_fuse_siblings
    from mate.fused_proj import FusedTrellisProjection

    torch.manual_seed(909)
    lin_a = torch.nn.Linear(64, 128, bias=False)
    lin_b = torch.nn.Linear(64, 64, bias=False)
    lin_a.input_already_rotated = True
    lin_b.input_already_rotated = True

    dh_a = DoubleHadamardTrellisLinear.from_linear(
        lin_a, bits=3, trellis_depth=10, seed=11, subspace_dim_in=64, subspace_dim_out=64
    )
    dh_b = DoubleHadamardTrellisLinear.from_linear(
        lin_b, bits=3, trellis_depth=10, seed=29, subspace_dim_in=64, subspace_dim_out=64
    )
    assert not torch.equal(dh_a.signs_in, dh_b.signs_in)
    assert FusedTrellisProjection.can_fuse((dh_a.inner, dh_b.inner), require_shared_signs=True)

    fused = _try_fuse_siblings((dh_a, dh_b))
    assert isinstance(fused, _FusedDoubleHadamardProjection)
    assert fused.shared_signs is True

    x = torch.randn(1, 4, 64)
    y_a_f, y_b_f = fused(x)
    y_a_r = dh_a(x)
    y_b_r = dh_b(x)
    assert torch.max(torch.abs(y_a_f - y_a_r)).item() < 1e-4
    assert torch.max(torch.abs(y_b_f - y_b_r)).item() < 1e-4


def test_round9_cuda_strided_ab_proj_and_residual_rmsnorm_invariants() -> None:
    """Verify Round-9 CUDA kernels, zero-copy strided verify paths, and hybrid_decode wiring."""
    root = Path(__file__).resolve().parent.parent / "mate"
    cu_src = (root / "csrc" / "mate_gdn.cu").read_text(encoding="utf-8")
    hd_src = (root / "hybrid_decode.py").read_text(encoding="utf-8")

    for sym in ("mate_cuda_gdn_ab_proj", "mate_cuda_residual_rmsnorm"):
        assert f'"{sym}"' in cu_src, f"{sym} missing from register_gdn_ops"
        assert sym in hd_src, f"{sym} not wired into hybrid_decode.py"

    for snippet in (
        "gdn_ab_proj_bf16_kernel(",
        "gdn_ab_proj_generic_kernel(",
        "gdn_residual_rmsnorm_kernel(",
        "int64_t x_stride_b,",
        "int64_t x_stride_m)",
        "int64_t z_stride_b,",
        "int64_t z_stride_m,",
        "int64_t a_stride_b,",
        "int64_t a_stride_m,",
        "int64_t b_stride_b,",
        "int64_t b_stride_m)",
    ):
        assert snippet in cu_src, f"missing expected Round-9 CUDA snippet: {snippet}"

    for snippet in (
        "gdn_corrx0_enabled: bool = True",
        'os.environ.get("MATE_GDN_CORRX0", "1")',
        "spec.in_proj_qkv.signs_in",
        "ab_proj_fn(h_norm, spec.ab_weight, int(spec.num_v_heads))",
        "def _apply_final_norm(",
    ):
        assert snippet in hd_src, f"missing expected Round-9 hybrid_decode snippet: {snippet}"


