"""Unit tests for Multi-Query R4KV Tree Verify and Inkling-2-Mini Attention Mode."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mate import cuda_ext
from mate.cuda_ext import _ops_kv
from mate.static_kv import (
    _r4_dequantize_unpack_torch,
    _r4_fwht_padded,
    _r4_quantize_pack_torch,
)


def _make_tree_mask(m_tok: int) -> tuple[torch.Tensor, list[int]]:
    """Build a realistic branching speculative tree bitmask of size M_q <= 16."""
    # Root 0 with 3 branches of varying depths covering up to 16 nodes.
    parents_16 = [-1, 0, 1, 2, 0, 4, 5, 4, 7, 0, 9, 10, 9, 12, 13, 14]
    parents = parents_16[:m_tok]
    masks: list[int] = []
    for i in range(m_tok):
        bits = 0
        cur = i
        while cur != -1:
            bits |= 1 << cur
            cur = parents[cur]
        masks.append(bits)
    return torch.tensor(masks, dtype=torch.int32), masks


def _pack_into_paged_pool(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    k_bits: int,
    v_bits: int,
    dim: int,
    page_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [B, H_kv, S, D] into fragmented PagedR4KV pool + block_table [B, max_blocks]."""
    b_sz, n_kv_heads, seq_len, _ = k_seq.shape
    blocks_per_seq = (seq_len + page_size - 1) // page_size
    num_blocks = b_sz * blocks_per_seq + 3
    k_bpt = dim // 2 if k_bits == 4 else dim // 4
    v_bpt = dim // 2 if v_bits == 4 else dim // 4
    n_groups = dim // 32

    k_pool_p = torch.zeros((num_blocks, n_kv_heads, page_size, k_bpt), dtype=torch.uint8, device=k_seq.device)
    k_pool_s = torch.zeros((num_blocks, n_kv_heads, page_size, n_groups), dtype=torch.float16, device=k_seq.device)
    v_pool_p = torch.zeros((num_blocks, n_kv_heads, page_size, v_bpt), dtype=torch.uint8, device=k_seq.device)
    v_pool_s = torch.zeros((num_blocks, n_kv_heads, page_size, n_groups), dtype=torch.float16, device=k_seq.device)
    block_table = torch.full((b_sz, blocks_per_seq), -1, dtype=torch.int32, device=k_seq.device)

    kp_all, ks_all = _r4_quantize_pack_torch(k_seq, bits=k_bits, padded_dim=dim)
    vp_all, vs_all = _r4_quantize_pack_torch(v_seq, bits=v_bits, padded_dim=dim)

    # Assign reverse/fragmented physical block IDs to stress non-contiguous addressing.
    free_ids = list(range(num_blocks - 1, -1, -1))
    for b in range(b_sz):
        for lb in range(blocks_per_seq):
            pb = free_ids.pop(0)
            block_table[b, lb] = pb
            t0 = lb * page_size
            t1 = min(seq_len, t0 + page_size)
            cnt = t1 - t0
            k_pool_p[pb, :, :cnt, :] = kp_all[b, :, t0:t1, :]
            k_pool_s[pb, :, :cnt, :] = ks_all[b, :, t0:t1, :]
            v_pool_p[pb, :, :cnt, :] = vp_all[b, :, t0:t1, :]
            v_pool_s[pb, :, :cnt, :] = vs_all[b, :, t0:t1, :]

    return k_pool_p, k_pool_s, v_pool_p, v_pool_s, block_table


def _exact_tree_sdpa(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    prefix_len: int,
    mask_bits: list[int],
    scale: float,
) -> torch.Tensor:
    b_sz, h_q, m_tok, _ = q.shape
    h_kv = k_all.shape[1]
    tot = k_all.shape[2]
    full_mask = torch.zeros((m_tok, tot), dtype=torch.bool, device=q.device)
    if prefix_len > 0:
        full_mask[:, :prefix_len] = True
    for i in range(m_tok):
        for j in range(m_tok):
            if (mask_bits[i] >> j) & 1:
                full_mask[i, prefix_len + j] = True
    k_gqa = k_all.repeat_interleave(h_q // h_kv, dim=1)
    v_gqa = v_all.repeat_interleave(h_q // h_kv, dim=1)
    return F.scaled_dot_product_attention(
        q, k_gqa, v_gqa, attn_mask=full_mask.view(1, 1, m_tok, tot), scale=scale
    )


def _independent_inkling_attn_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_len: int,
    attn_scale: float,
    q_rel: torch.Tensor | None = None,
    rel_table: torch.Tensor | None = None,
    rel_extent: int = 1024,
    rel_l2_clip: float = 8.0,
    qk_l2_clip: float = 22.627416997969522,
    rel_scale: float = -1.0,
    v_norm_eps: float = 0.0,
    sink_logit: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    log_scale_n_floor: int = 8192,
    log_scale_alpha: float = 0.1,
    sliding_window: int = 0,
    q_pos: int | None = None,
) -> torch.Tensor:
    """Standalone FP32 Inkling-2-Mini attention reference using explicit dummy zero-V sink token."""
    qf = q.to(torch.float32)
    t_min = max(0, seq_len - sliding_window) if (sliding_window > 0 and seq_len > sliding_window) else 0
    kf = k[:, :, t_min:seq_len, :].to(torch.float32)
    vf = v[:, :, t_min:seq_len, :].to(torch.float32)

    if qk_l2_clip > 0.0:
        qn = torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12)
        qf = qf * torch.clamp(qk_l2_clip / qn, max=1.0)
        kn = torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-12)
        kf = kf * torch.clamp(qk_l2_clip / kn, max=1.0)

    if v_norm_eps > 0.0:
        vf = vf * torch.rsqrt((vf * vf).mean(dim=-1, keepdim=True) + v_norm_eps)

    eff_scale = attn_scale
    if log_scale_alpha != 0.0 and log_scale_n_floor > 0 and seq_len > log_scale_n_floor:
        eff_scale = attn_scale * (1.0 + log_scale_alpha * math.log(float(seq_len) / float(log_scale_n_floor)))
    eff_rel_scale = rel_scale if rel_scale >= 0.0 else eff_scale

    h_q = qf.shape[1]
    h_kv = kf.shape[1]
    kf_q = kf.repeat_interleave(h_q // h_kv, dim=1)
    vf_q = vf.repeat_interleave(h_q // h_kv, dim=1)

    logits = torch.matmul(qf, kf_q.transpose(-2, -1)) * eff_scale  # [B, H_q, 1, L]

    if q_rel is not None and rel_table is not None:
        qr = q_rel.to(torch.float32)
        if qr.dim() == 4:
            qr = qr.squeeze(2)
        if rel_l2_clip > 0.0:
            qrn = torch.sqrt((qr * qr).sum(dim=-1, keepdim=True) + 1e-12)
            qr = qr * torch.clamp(rel_l2_clip / qrn, max=1.0)
        rt = rel_table.to(torch.float32)
        qp = (seq_len - 1) if q_pos is None else q_pos
        dist = (qp - torch.arange(t_min, seq_len, device=q.device)).clamp(0, rel_extent - 1)
        if rt.dim() == 2:
            rv = rt[dist]
            if rel_l2_clip > 0.0:
                rn = torch.sqrt((rv * rv).sum(dim=-1, keepdim=True) + 1e-12)
                rv = rv * torch.clamp(rel_l2_clip / rn, max=1.0)
            rb = torch.einsum("bhd,ld->bhl", qr, rv).unsqueeze(2)
        elif rt.shape[0] == 1:
            rv = rt[0, dist]
            if rel_l2_clip > 0.0:
                rn = torch.sqrt((rv * rv).sum(dim=-1, keepdim=True) + 1e-12)
                rv = rv * torch.clamp(rel_l2_clip / rn, max=1.0)
            rb = torch.einsum("bhd,ld->bhl", qr, rv).unsqueeze(2)
        elif rt.shape[0] == h_q:
            rv = rt[:, dist, :]
            if rel_l2_clip > 0.0:
                rn = torch.sqrt((rv * rv).sum(dim=-1, keepdim=True) + 1e-12)
                rv = rv * torch.clamp(rel_l2_clip / rn, max=1.0)
            rb = torch.einsum("bhd,hld->bhl", qr, rv).unsqueeze(2)
        else:
            rv = rt[:, dist, :].repeat_interleave(h_q // h_kv, dim=0)
            if rel_l2_clip > 0.0:
                rn = torch.sqrt((rv * rv).sum(dim=-1, keepdim=True) + 1e-12)
                rv = rv * torch.clamp(rel_l2_clip / rn, max=1.0)
            rb = torch.einsum("bhd,hld->bhl", qr, rv).unsqueeze(2)
        logits = logits + rb * eff_rel_scale

    if sink_logit is not None:
        # Explicitly append a dummy zero-value token with logit = sink_logit[h] to verify exactness.
        s_col = sink_logit.to(torch.float32).view(1, h_q, 1, 1).expand(qf.shape[0], h_q, 1, 1)
        logits_aug = torch.cat((logits, s_col), dim=-1)
        zero_v = torch.zeros((qf.shape[0], h_q, 1, qf.shape[-1]), dtype=torch.float32, device=q.device)
        v_aug = torch.cat((vf_q, zero_v), dim=2)
        w = F.softmax(logits_aug, dim=-1, dtype=torch.float32)
        out = torch.matmul(w, v_aug)
    else:
        w = F.softmax(logits, dim=-1, dtype=torch.float32)
        out = torch.matmul(w, vf_q)

    if attn_gate is not None:
        g = attn_gate.to(torch.float32)
        if g.dim() == 3:
            g = g.unsqueeze(2)
        out = out * torch.sigmoid(g)
    return out


# 1. Multi-Query (M_q in {2, 4, 8, 16}) Tree-Mask R4KV Verify Tests


@pytest.mark.parametrize("m_q", [2, 4, 8, 16])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("pass_tree_kv", [True, False])
def test_multiq_tree_verify_vs_sdpa_unpacked_and_quantized(
    m_q: int, layout: str, pass_tree_kv: bool
) -> None:
    torch.manual_seed(100 + m_q)
    b_sz, h_q, h_kv, dim = 2, 4, 2, 128
    prefix_len = 37
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), dtype=torch.float32) * 0.25
    k_pref = torch.randn((b_sz, h_kv, prefix_len, dim), dtype=torch.float32) * 0.25
    v_pref = torch.randn((b_sz, h_kv, prefix_len, dim), dtype=torch.float32) * 0.25
    k_tree = torch.randn((b_sz, h_kv, m_q, dim), dtype=torch.float32) * 0.25
    v_tree = torch.randn((b_sz, h_kv, m_q, dim), dtype=torch.float32) * 0.25
    tree_mask_t, mask_bits = _make_tree_mask(m_q)

    k_full = torch.cat((k_pref, k_tree), dim=2)
    v_full = torch.cat((v_pref, v_tree), dim=2)

    q_rot = _r4_fwht_padded(q, dim)
    if layout == "contiguous":
        kp, ks = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
        vp, vs = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)
        bt = None
    else:
        kp, ks, vp, vs, bt = _pack_into_paged_pool(k_full, v_full, 4, 4, dim, page_size=16)

    out = _ops_kv.r4kv_multiq_tree_verify(
        q_rot,
        kp,
        ks,
        vp,
        vs,
        prefix_len=torch.full((b_sz,), prefix_len, dtype=torch.int64),
        k_bits=4,
        v_bits=4,
        attn_scale=scale,
        q_is_rotated=True,
        tree_mask=tree_mask_t,
        k_tree=k_tree if pass_tree_kv else None,
        v_tree=v_tree if pass_tree_kv else None,
        block_table=bt,
        page_size=16,
    )
    assert out.shape == (b_sz, h_q, m_q, dim)

    # 1) Exact match against SDPA on identical unpacked R4KV inputs (<= 1e-4).
    kp_c, ks_c = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
    vp_c, vs_c = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)
    k_unpacked = _r4_dequantize_unpack_torch(kp_c, ks_c, bits=4, head_dim=dim, padded_dim=dim)
    v_unpacked = _r4_dequantize_unpack_torch(vp_c, vs_c, bits=4, head_dim=dim, padded_dim=dim)
    if pass_tree_kv:
        k_cmp = torch.cat((k_unpacked[:, :, :prefix_len, :], k_tree), dim=2)
        v_cmp = torch.cat((v_unpacked[:, :, :prefix_len, :], v_tree), dim=2)
    else:
        k_cmp = k_unpacked
        v_cmp = v_unpacked

    ref_unpacked = _exact_tree_sdpa(q, k_cmp, v_cmp, prefix_len, mask_bits, scale)
    err_unpacked = float((out - ref_unpacked).abs().max().item())
    assert err_unpacked <= 1e-4, f"unpacked err too high: {err_unpacked}"

    # 2) Quantized accuracy vs original unquantized FP32 SDPA (<= 2e-2).
    ref_quant = _exact_tree_sdpa(q, k_full, v_full, prefix_len, mask_bits, scale)
    err_quant = float((out - ref_quant).abs().max().item())
    assert err_quant <= 2e-2, f"quantized err too high: {err_quant}"


@pytest.mark.parametrize("dim", [64, 128, 256, 512])
@pytest.mark.parametrize("rate", [(4, 4), (4, 2), (2, 2)])
def test_multiq_tree_verify_dims_and_rates_paged_contiguous_parity(
    dim: int, rate: tuple[int, int]
) -> None:
    torch.manual_seed(2026 + dim + rate[0] * 10 + rate[1])
    k_bits, v_bits = rate
    b_sz, h_q, h_kv, m_q, prefix_len = 1, 4, 2, 8, 29
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), dtype=torch.float32) * 0.4
    k_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), dtype=torch.float32) * 0.4
    v_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), dtype=torch.float32) * 0.4
    tree_mask_t, mask_bits = _make_tree_mask(m_q)

    kp_c, ks_c = _r4_quantize_pack_torch(k_full, bits=k_bits, padded_dim=dim)
    vp_c, vs_c = _r4_quantize_pack_torch(v_full, bits=v_bits, padded_dim=dim)
    kp_p, ks_p, vp_p, vs_p, bt = _pack_into_paged_pool(k_full, v_full, k_bits, v_bits, dim, page_size=16)

    out_contig = _ops_kv.r4kv_multiq_tree_verify(
        q, kp_c, ks_c, vp_c, vs_c, prefix_len, k_bits, v_bits, scale,
        q_is_rotated=False, tree_mask=tree_mask_t,
    )
    out_paged = _ops_kv.r4kv_multiq_tree_verify(
        q, kp_p, ks_p, vp_p, vs_p, prefix_len, k_bits, v_bits, scale,
        q_is_rotated=False, tree_mask=tree_mask_t, block_table=bt, page_size=16,
    )
    assert float((out_contig - out_paged).abs().max().item()) == 0.0

    k_unp = _r4_dequantize_unpack_torch(kp_c, ks_c, bits=k_bits, head_dim=dim, padded_dim=dim)
    v_unp = _r4_dequantize_unpack_torch(vp_c, vs_c, bits=v_bits, head_dim=dim, padded_dim=dim)
    ref = _exact_tree_sdpa(q, k_unp, v_unp, prefix_len, mask_bits, scale)
    assert float((out_contig - ref).abs().max().item()) <= 1e-4


# 2. Inkling-2-Mini Attention Mode Tests


@pytest.mark.parametrize("kv_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rel_layout", ["shared", "kv_head", "q_head"])
def test_inkling_decode_attn_full_feature_parity(
    kv_dtype: torch.dtype, rel_layout: str
) -> None:
    torch.manual_seed(77)
    b_sz, h_q, h_kv, dim = 2, 8, 2, 128
    seq_len = 48
    d_rel = 16
    rel_extent = 1024
    scale = 1.0 / math.sqrt(dim)
    qk_clip = 16.0 * math.sqrt(2.0)  # 22.627416997969522

    # Deliberately scale Q and K high on half the entries to trigger qk_l2_clip.
    q = torch.randn((b_sz, h_q, 1, dim), dtype=torch.float32) * 3.5
    k = (torch.randn((b_sz, h_kv, seq_len, dim), dtype=torch.float32) * 3.5).to(kv_dtype)
    v = (torch.randn((b_sz, h_kv, seq_len, dim), dtype=torch.float32) * 2.0).to(kv_dtype)

    # Deliberately scale q_rel and rel_table high to trigger rel_l2_clip = 8.0.
    q_rel = torch.randn((b_sz, h_q, d_rel), dtype=torch.float32) * 3.0
    if rel_layout == "shared":
        rel_table = torch.randn((rel_extent, d_rel), dtype=torch.float32) * 3.0
    elif rel_layout == "kv_head":
        rel_table = torch.randn((h_kv, rel_extent, d_rel), dtype=torch.float32) * 3.0
    else:
        rel_table = torch.randn((h_q, rel_extent, d_rel), dtype=torch.float32) * 3.0

    sink_logit = torch.randn((h_q,), dtype=torch.float32) * 1.5
    attn_gate = torch.randn((b_sz, h_q, dim), dtype=torch.float32)

    out = _ops_kv.r4kv_inkling_decode_attn(
        q,
        k,
        v,
        seq_len=seq_len,
        attn_scale=scale,
        k_bits=0,
        v_bits=0,
        q_rel=q_rel,
        rel_table=rel_table,
        rel_extent=rel_extent,
        rel_l2_clip=8.0,
        qk_l2_clip=qk_clip,
        v_norm_eps=1e-6,
        sink_logit=sink_logit,
        attn_gate=attn_gate,
        log_scale_n_floor=32,
        log_scale_alpha=0.1,
    )
    ref = _independent_inkling_attn_fp32(
        q,
        k,
        v,
        seq_len=seq_len,
        attn_scale=scale,
        q_rel=q_rel,
        rel_table=rel_table,
        rel_extent=rel_extent,
        rel_l2_clip=8.0,
        qk_l2_clip=qk_clip,
        v_norm_eps=1e-6,
        sink_logit=sink_logit,
        attn_gate=attn_gate,
        log_scale_n_floor=32,
        log_scale_alpha=0.1,
    )
    assert out.shape == (b_sz, h_q, 1, dim)
    max_err = float((out - ref).abs().max().item())
    assert max_err < 5e-5, f"Inkling attention max_err={max_err} >= 5e-5"


def test_inkling_log_length_scaling_and_rel_extent_clamp_and_swa() -> None:
    torch.manual_seed(88)
    b_sz, h_q, h_kv, dim = 1, 4, 2, 64
    scale = 1.0 / math.sqrt(dim)

    # 1) Verify log length scaling is exact no-op when seq_len <= n_floor (8192)
    #    and exact factor (1 + 0.1 * log(seq_len / n_floor)) when seq_len > n_floor.
    q = torch.randn((b_sz, h_q, 1, dim), dtype=torch.float32) * 0.5
    k = torch.randn((b_sz, h_kv, 64, dim), dtype=torch.float32) * 0.5
    v = torch.randn((b_sz, h_kv, 64, dim), dtype=torch.float32)

    out_below = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=scale, k_bits=0, v_bits=0,
        log_scale_n_floor=8192, log_scale_alpha=0.1,
    )
    out_plain = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=scale, k_bits=0, v_bits=0,
        log_scale_n_floor=8192, log_scale_alpha=0.0,
    )
    assert float((out_below - out_plain).abs().max().item()) < 1e-6

    # Above n_floor: seq_len = 64 > n_floor = 16 -> ratio = 4.0 -> 1 + 0.1 * log(4)
    expected_scale = scale * (1.0 + 0.1 * math.log(64.0 / 16.0))
    out_above = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=scale, k_bits=0, v_bits=0,
        log_scale_n_floor=16, log_scale_alpha=0.1,
    )
    out_manual = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=expected_scale, k_bits=0, v_bits=0,
        log_scale_n_floor=8192, log_scale_alpha=0.0,
    )
    assert float((out_above - out_manual).abs().max().item()) < 1e-6

    # 2) Verify rel_extent clamping when q_pos - t >= rel_extent (far-field bucket rel_extent - 1).
    rel_extent = 16
    q_rel = torch.randn((b_sz, h_q, 16), dtype=torch.float32)
    rel_table = torch.randn((rel_extent, 16), dtype=torch.float32)
    out_rel = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=scale, k_bits=0, v_bits=0,
        q_rel=q_rel, rel_table=rel_table, rel_extent=rel_extent,
        rel_l2_clip=8.0, qk_l2_clip=22.627416997969522,
        q_pos=2000, log_scale_alpha=0.0,
    )
    ref_rel = _independent_inkling_attn_fp32(
        q, k, v, seq_len=64, attn_scale=scale,
        q_rel=q_rel, rel_table=rel_table, rel_extent=rel_extent,
        rel_l2_clip=8.0, qk_l2_clip=22.627416997969522,
        q_pos=2000, log_scale_alpha=0.0,
    )
    assert float((out_rel - ref_rel).abs().max().item()) < 5e-5

    # 3) Verify sliding window (SWA) matches exact tail slice.
    out_swa = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=64, attn_scale=scale, k_bits=0, v_bits=0,
        sliding_window=16, log_scale_alpha=0.0,
    )
    ref_swa = _independent_inkling_attn_fp32(
        q, k, v, seq_len=64, attn_scale=scale, sliding_window=16, log_scale_alpha=0.0,
    )
    assert float((out_swa - ref_swa).abs().max().item()) < 5e-5


def test_inkling_sink_logit_dominates_cleanly() -> None:
    torch.manual_seed(91)
    q = torch.randn((1, 4, 1, 64), dtype=torch.float32) * 0.2
    k = torch.randn((1, 2, 16, 64), dtype=torch.float32) * 0.2
    v = torch.randn((1, 2, 16, 64), dtype=torch.float32)
    scale = 1.0 / math.sqrt(64)

    # Very large positive sink logit absorbs ~100% of softmax probability -> output approaches 0.
    huge_sink = torch.full((4,), 40.0, dtype=torch.float32)
    out_sunk = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=16, attn_scale=scale, k_bits=0, v_bits=0,
        sink_logit=huge_sink, log_scale_alpha=0.0,
    )
    assert float(out_sunk.abs().max().item()) < 1e-6

    # Very negative sink logit contributes ~0 -> matches no-sink attention exactly.
    tiny_sink = torch.full((4,), -60.0, dtype=torch.float32)
    out_tiny = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=16, attn_scale=scale, k_bits=0, v_bits=0,
        sink_logit=tiny_sink, log_scale_alpha=0.0,
    )
    out_none = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=16, attn_scale=scale, k_bits=0, v_bits=0,
        sink_logit=None, log_scale_alpha=0.0,
    )
    assert float((out_tiny - out_none).abs().max().item()) < 1e-6


@pytest.mark.parametrize("rate", [(4, 4), (4, 2), (2, 2)])
def test_inkling_decode_attn_r4kv_quantized_path(rate: tuple[int, int]) -> None:
    torch.manual_seed(303 + rate[0] * 10 + rate[1])
    k_bits, v_bits = rate
    b_sz, h_q, h_kv, dim, seq_len = 1, 4, 2, 128, 32
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, 1, dim), dtype=torch.float32) * 0.5
    k = torch.randn((b_sz, h_kv, seq_len, dim), dtype=torch.float32) * 0.5
    v = torch.randn((b_sz, h_kv, seq_len, dim), dtype=torch.float32) * 0.5
    q_rel = torch.randn((b_sz, h_q, 16), dtype=torch.float32)
    rel_table = torch.randn((1024, 16), dtype=torch.float32)
    sink_logit = torch.randn((h_q,), dtype=torch.float32)
    attn_gate = torch.randn((b_sz, h_q, dim), dtype=torch.float32)

    kp, ks = _r4_quantize_pack_torch(k, bits=k_bits, padded_dim=dim)
    vp, vs = _r4_quantize_pack_torch(v, bits=v_bits, padded_dim=dim)
    q_rot = _r4_fwht_padded(q, dim)

    out_r4 = _ops_kv.r4kv_inkling_decode_attn(
        q_rot, kp, vp, seq_len=seq_len, attn_scale=scale,
        k_scales=ks, v_scales=vs, k_bits=k_bits, v_bits=v_bits,
        q_is_rotated=True, q_rel=q_rel, rel_table=rel_table,
        rel_extent=1024, rel_l2_clip=8.0, qk_l2_clip=22.627416997969522,
        v_norm_eps=1e-6, sink_logit=sink_logit, attn_gate=attn_gate,
        log_scale_n_floor=8192, log_scale_alpha=0.1,
    )
    k_unp = _r4_dequantize_unpack_torch(kp, ks, bits=k_bits, head_dim=dim, padded_dim=dim)
    v_unp = _r4_dequantize_unpack_torch(vp, vs, bits=v_bits, head_dim=dim, padded_dim=dim)
    ref_unp = _independent_inkling_attn_fp32(
        q, k_unp, v_unp, seq_len=seq_len, attn_scale=scale,
        q_rel=q_rel, rel_table=rel_table, rel_extent=1024, rel_l2_clip=8.0,
        qk_l2_clip=22.627416997969522, v_norm_eps=1e-6,
        sink_logit=sink_logit, attn_gate=attn_gate,
        log_scale_n_floor=8192, log_scale_alpha=0.1,
    )
    assert float((out_r4 - ref_unp).abs().max().item()) < 5e-5


# 3. Inkling 4-Tap Dynamic Causal Convolution (Graph-Safe Ring Buffer) Tests


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tap_kind", ["dyn_head", "static_head", "static_ch", "dyn_ch"])
def test_inkling_dyn_conv4_streaming_vs_batch_vs_ref(
    dtype: torch.dtype, tap_kind: str
) -> None:
    torch.manual_seed(555)
    b_sz, n_heads, total_steps, dim = 2, 4, 11, 32
    x_seq = torch.randn((b_sz, n_heads, total_steps, dim), dtype=dtype)
    res_seq = torch.randn((b_sz, n_heads, total_steps, dim), dtype=dtype)
    bias = torch.randn((n_heads, dim), dtype=dtype)

    if tap_kind == "dyn_head":
        taps_seq = torch.randn((b_sz, n_heads, total_steps, 4), dtype=dtype)
    elif tap_kind == "static_head":
        taps_seq = torch.randn((n_heads, 4), dtype=dtype)
    elif tap_kind == "static_ch":
        taps_seq = torch.randn((n_heads, dim, 4), dtype=dtype)
    else:
        taps_seq = torch.randn((b_sz, n_heads, total_steps, dim, 4), dtype=dtype)

    # Independent PyTorch FP32 reference over zero-padded causal history.
    xf = x_seq.to(torch.float32)
    x_pad = F.pad(xf, (0, 0, 3, 0))  # [B, H, T+3, D]
    ref_list = []
    for t in range(total_steps):
        hist = x_pad[:, :, t : t + 4, :]  # [B, H, 4, D] -> (t-3, t-2, t-1, t)
        if tap_kind == "dyn_head":
            w = taps_seq[:, :, t, :].to(torch.float32).unsqueeze(-1)
        elif tap_kind == "static_head":
            w = taps_seq.to(torch.float32).view(1, n_heads, 4, 1)
        elif tap_kind == "static_ch":
            w = taps_seq.to(torch.float32).permute(0, 2, 1).unsqueeze(0)
        else:
            w = taps_seq[:, :, t, :, :].to(torch.float32).permute(0, 1, 3, 2)
        yt = (hist * w).sum(dim=2) + bias.to(torch.float32).unsqueeze(0) + res_seq[:, :, t, :].to(torch.float32)
        ref_list.append(yt)
    ref_fp32 = torch.stack(ref_list, dim=2)
    ref_cast = ref_fp32.to(dtype=dtype)

    # Mode A: Streaming M=1 with graph-safe ring buffer wrapping multiple times.
    ring_stream = torch.zeros((b_sz, n_heads, 4, dim), dtype=dtype)
    pos_stream = torch.zeros((1,), dtype=torch.int64)
    stream_outs = []
    for t in range(total_steps):
        if tap_kind == "dyn_head":
            t_step = taps_seq[:, :, t, :]
        elif tap_kind == "dyn_ch":
            t_step = taps_seq[:, :, t, :, :]
        else:
            t_step = taps_seq
        y_t = _ops_kv.inkling_dyn_conv4(
            x_seq[:, :, t, :],
            ring_stream,
            t_step,
            pos_stream,
            residual=res_seq[:, :, t, :],
            bias=bias,
            update_ring=True,
            advance_ring_pos=True,
        )
        stream_outs.append(y_t)
    y_stream = torch.stack(stream_outs, dim=2)
    assert int(pos_stream.item()) == total_steps

    # Mode B: Multi-token batch M=total_steps in one call.
    ring_batch = torch.zeros((b_sz, n_heads, 4, dim), dtype=dtype)
    pos_batch = torch.zeros((1,), dtype=torch.int64)
    y_batch = _ops_kv.inkling_dyn_conv4(
        x_seq,
        ring_batch,
        taps_seq,
        pos_batch,
        residual=res_seq,
        bias=bias,
        update_ring=True,
        advance_ring_pos=True,
    )
    assert int(pos_batch.item()) == total_steps
    assert torch.equal(ring_stream, ring_batch)

    tol = 5e-5 if dtype == torch.float32 else 5e-5
    assert float((y_stream.to(torch.float32) - ref_cast.to(torch.float32)).abs().max().item()) < tol
    assert float((y_batch.to(torch.float32) - ref_cast.to(torch.float32)).abs().max().item()) < tol

    # Mode C: Speculative dry-run (update_ring=False) must NOT mutate ring_buf or ring_pos.
    ring_before = ring_stream.clone()
    pos_before = pos_stream.clone()
    _ = _ops_kv.inkling_dyn_conv4(
        x_seq[:, :, :2, :],
        ring_stream,
        taps_seq[:, :, :2, ...] if tap_kind in ("dyn_head", "dyn_ch") else taps_seq,
        pos_stream,
        update_ring=False,
        advance_ring_pos=True,
    )
    assert torch.equal(ring_stream, ring_before)
    assert torch.equal(pos_stream, pos_before)


# 4. torch.library.custom_op FakeTensor Registration & Source Integrity Tests


def test_new_multiq_and_inkling_custom_ops_fake_tensor_meta() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q_mq = torch.empty((2, 8, 16, 128), dtype=torch.float32)
        kp = torch.empty((2, 2, 64, 64), dtype=torch.uint8)
        ks = torch.empty((2, 2, 64, 4), dtype=torch.float16)
        vp = torch.empty((2, 2, 64, 64), dtype=torch.uint8)
        vs = torch.empty((2, 2, 64, 4), dtype=torch.float16)
        pref = torch.empty((2,), dtype=torch.int64)
        tmask = torch.empty((16,), dtype=torch.int32)

        out_mq = torch.ops.mate.r4kv_multiq_tree_verify(
            q_mq, kp, ks, vp, vs, pref, 4, 4, 0.088388, True,
            tmask, None, None, None, 16, None, None, None, 64, 16,
        )
        assert tuple(out_mq.shape) == (2, 8, 16, 128)
        assert out_mq.dtype == torch.float32

        q_ink = torch.empty((1, 8, 1, 128), dtype=torch.float32)
        kc = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16)
        vc = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16)
        sl = torch.empty((1,), dtype=torch.int64)
        q_rel = torch.empty((1, 8, 16), dtype=torch.float32)
        rel_tbl = torch.empty((1024, 16), dtype=torch.float32)
        sink = torch.empty((8,), dtype=torch.float32)
        gate = torch.empty((1, 8, 128), dtype=torch.bfloat16)

        out_ink = torch.ops.mate.r4kv_inkling_decode_attn(
            q_ink, kc, None, vc, None, sl, 0, 0, 0.088388, False,
            q_rel, rel_tbl, 1024, 8.0, 22.627416997969522, -1.0, 1e-6,
            sink, gate, 8192, 0.1, 0, None, None, None, None, 128, 16,
        )
        assert tuple(out_ink.shape) == (1, 8, 1, 128)
        assert out_ink.dtype == torch.float32

        x_c = torch.empty((1, 4, 4, 128), dtype=torch.bfloat16)
        rb = torch.empty((1, 4, 4, 128), dtype=torch.bfloat16)
        taps = torch.empty((1, 4, 4, 4), dtype=torch.bfloat16)
        rpos = torch.empty((1,), dtype=torch.int64)
        out_c = torch.ops.mate.inkling_dyn_conv4(x_c, rb, taps, rpos, None, None, True, True)
        assert tuple(out_c.shape) == (1, 4, 4, 128)
        assert out_c.dtype == torch.bfloat16


def test_cuda_source_ascii_balanced_and_registrations() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in ("mate/csrc/mate_r4kv.cuh", "mate/csrc/mate_r4kv.cu"):
        p = root / rel
        raw = p.read_bytes()
        assert all(b < 128 for b in raw), f"Non-ASCII byte in {rel}"
        text = raw.decode("ascii")
        assert "\u2014" not in text
        for sym in (
            "mate_cuda_r4kv_multiq_tree_verify",
            "mate_cuda_r4kv_inkling_decode_attn",
            "mate_cuda_inkling_dyn_conv4",
        ):
            assert sym in text, f"Missing symbol {sym} in {rel}"
    cu_text = (root / "mate/csrc/mate_r4kv.cu").read_text(encoding="ascii")
    assert "r4_unpack_16_h2_word_perm" in cu_text
    assert "r4_unpack_8_h2_word_perm" in cu_text
    assert "lop3.b32" in cu_text


# 5. GPU Kernel Parity Tests (run automatically on Colab L4 / RTX PRO 6000)


_SKIP_NO_CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and cuda_ext.is_available()),
    reason="CUDA extension not available",
)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m_q", [2, 4, 8, 16])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_gpu_multiq_tree_verify_parity(m_q: int, layout: str) -> None:
    torch.manual_seed(900 + m_q)
    device = torch.device("cuda")
    b_sz, h_q, h_kv, dim, prefix_len = 1, 8, 2, 128, 64
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), device=device, dtype=torch.float32) * 0.25
    k_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.25
    v_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.25
    tree_mask_t, mask_bits = _make_tree_mask(m_q)
    tree_mask_t = tree_mask_t.to(device)

    q_rot = _r4_fwht_padded(q, dim)
    if layout == "contiguous":
        kp, ks = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
        vp, vs = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)
        bt = None
    else:
        kp, ks, vp, vs, bt = _pack_into_paged_pool(k_full, v_full, 4, 4, dim, page_size=16)

    out_gpu = _ops_kv.r4kv_multiq_tree_verify(
        q_rot, kp, ks, vp, vs,
        prefix_len=torch.tensor([prefix_len], device=device, dtype=torch.int64),
        k_bits=4, v_bits=4, attn_scale=scale, q_is_rotated=True,
        tree_mask=tree_mask_t, block_table=bt, page_size=16,
    )
    ref = _exact_tree_sdpa(q, k_full, v_full, prefix_len, mask_bits, scale)
    assert float((out_gpu - ref).abs().max().item()) <= 2e-2


@_SKIP_NO_CUDA
def test_gpu_inkling_attn_and_dyn_conv4_parity() -> None:
    torch.manual_seed(999)
    device = torch.device("cuda")
    b_sz, h_q, h_kv, dim, seq_len = 1, 8, 2, 128, 64
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, 1, dim), device=device, dtype=torch.float32) * 3.0
    k = torch.randn((b_sz, h_kv, seq_len, dim), device=device, dtype=torch.float32) * 3.0
    v = torch.randn((b_sz, h_kv, seq_len, dim), device=device, dtype=torch.float32)
    q_rel = torch.randn((b_sz, h_q, 16), device=device, dtype=torch.float32) * 2.5
    rel_table = torch.randn((1024, 16), device=device, dtype=torch.float32) * 2.5
    sink = torch.randn((h_q,), device=device, dtype=torch.float32)
    gate = torch.randn((b_sz, h_q, dim), device=device, dtype=torch.float32)

    out_gpu = _ops_kv.r4kv_inkling_decode_attn(
        q, k, v, seq_len=torch.tensor([seq_len], device=device, dtype=torch.int64),
        attn_scale=scale, k_bits=0, v_bits=0,
        q_rel=q_rel, rel_table=rel_table, rel_extent=1024,
        rel_l2_clip=8.0, qk_l2_clip=22.627416997969522,
        v_norm_eps=1e-6, sink_logit=sink, attn_gate=gate,
        log_scale_n_floor=32, log_scale_alpha=0.1,
    )
    ref = _independent_inkling_attn_fp32(
        q, k, v, seq_len=seq_len, attn_scale=scale,
        q_rel=q_rel, rel_table=rel_table, rel_extent=1024,
        rel_l2_clip=8.0, qk_l2_clip=22.627416997969522,
        v_norm_eps=1e-6, sink_logit=sink, attn_gate=gate,
        log_scale_n_floor=32, log_scale_alpha=0.1,
    )
    assert float((out_gpu - ref).abs().max().item()) < 5e-5

    ring_gpu = torch.zeros((1, 4, 4, 64), device=device, dtype=torch.float32)
    ring_ref = ring_gpu.clone()
    pos_gpu = torch.zeros((1,), device=device, dtype=torch.int64)
    pos_ref = pos_gpu.clone()
    x_c = torch.randn((1, 4, 6, 64), device=device, dtype=torch.float32)
    taps = torch.randn((1, 4, 6, 4), device=device, dtype=torch.float32)
    y_gpu = _ops_kv.inkling_dyn_conv4(x_c, ring_gpu, taps, pos_gpu)
    y_ref = _ops_kv._inkling_dyn_conv4_ref(x_c, ring_ref, taps, pos_ref)
    assert float((y_gpu - y_ref).abs().max().item()) < 5e-5
    assert torch.allclose(ring_gpu, ring_ref, atol=1e-6)
    assert torch.equal(pos_gpu, pos_ref)


def test_multiq_parallel_epilogue_and_mtile_source_invariants() -> None:
    root = Path(__file__).resolve().parents[1]
    cu_text = (root / "mate/csrc/mate_r4kv.cu").read_text(encoding="ascii")
    for sym in (
        "r4_warp_fwht_finish_4",
        "r4_warp_fwht_finish_8",
        "r4_warp_reduce_and_finish_query",
        "r4_warp_merge_splits_le32_and_finish",
        "r4_dump_acc_to_smem_idx",
        "r4_ldcg_u4",
        "q_packed_sb",
        "n_m_tiles",
        "m_tile_size",
        "tile_tree_mask",
    ):
        assert sym in cu_text, f"Missing multiq optimization symbol {sym}"
    assert "roundf(" not in cu_text


@pytest.mark.parametrize("m_q", [1, 4, 8, 16])
@pytest.mark.parametrize("dim", [64, 128])
def test_multiq_fused_o_i8_gate_cpu_ref(m_q: int, dim: int) -> None:
    torch.manual_seed(1200 + m_q * 31 + dim)
    b_sz, h_q, h_kv, prefix_len = 1, 4, 2, 24
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), dtype=torch.float32) * 0.25
    k_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), dtype=torch.float32) * 0.25
    v_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), dtype=torch.float32) * 0.25
    tree_mask_t, _ = _make_tree_mask(m_q)
    q_rot = _r4_fwht_padded(q, dim)
    kp, ks = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
    vp, vs = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)

    o_signs = torch.where(
        torch.randint(0, 2, (h_q * dim,), dtype=torch.int8) == 0,
        torch.tensor(-1, dtype=torch.int8),
        torch.tensor(1, dtype=torch.int8),
    )
    sc_per_head = (dim // 128) if dim >= 128 else 1
    out_i8 = torch.empty((b_sz, m_q, h_q * dim), dtype=torch.int8)
    out_sc = torch.empty((b_sz, m_q, h_q * sc_per_head), dtype=torch.float32)
    gate = torch.randn((b_sz, m_q, h_q, dim), dtype=torch.bfloat16)

    ret = _ops_kv.r4kv_multiq_tree_verify(
        q_rot, kp, ks, vp, vs,
        prefix_len=torch.tensor([prefix_len], dtype=torch.int64),
        k_bits=4, v_bits=4, attn_scale=scale, q_is_rotated=True,
        tree_mask=tree_mask_t, prefix_len_hint=511, max_splits=16,
        o_signs=o_signs, out_i8=out_i8, out_sc=out_sc, attn_gate=gate,
    )
    assert ret.data_ptr() == out_i8.data_ptr()
    assert torch.isfinite(out_sc).all()
    assert (out_sc > 0).all()


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m_q", [1, 4, 8, 16])
@pytest.mark.parametrize("dim", [64, 128, 256, 512])
def test_gpu_multiq_mtiled_and_fused_o_i8_parity(m_q: int, dim: int) -> None:
    torch.manual_seed(1400 + m_q * 17 + dim)
    device = torch.device("cuda")
    b_sz, h_q, h_kv, prefix_len = 1, 24, 4, 40
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), device=device, dtype=torch.float32) * 0.25
    k_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.25
    v_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.25
    tree_mask_t, _ = _make_tree_mask(m_q)
    tree_mask_t = tree_mask_t.to(device)

    q_rot = _r4_fwht_padded(q, dim)
    kp, ks = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
    vp, vs = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)
    pref_t = torch.tensor([prefix_len], device=device, dtype=torch.int64)

    out_gpu = _ops_kv.r4kv_multiq_tree_verify(
        q_rot, kp, ks, vp, vs, prefix_len=pref_t,
        k_bits=4, v_bits=4, attn_scale=scale, q_is_rotated=True,
        tree_mask=tree_mask_t, prefix_len_hint=511, max_splits=16,
    )
    out_ref = _ops_kv._r4kv_multiq_tree_verify_ref(
        q_rot.cpu(), kp.cpu(), ks.cpu(), vp.cpu(), vs.cpu(), pref_t.cpu(),
        4, 4, scale, True, tree_mask=tree_mask_t.cpu(),
    ).to(device)
    assert float((out_gpu - out_ref).abs().max().item()) <= 3e-3

    # Fused o_signs + attn_gate (bf16) + int8 output parity.
    o_signs = torch.where(
        torch.randint(0, 2, (h_q * dim,), device=device, dtype=torch.int8) == 0,
        torch.tensor(-1, device=device, dtype=torch.int8),
        torch.tensor(1, device=device, dtype=torch.int8),
    )
    sc_per_head = (dim // 128) if dim >= 128 else 1
    out_i8 = torch.empty((b_sz, m_q, h_q * dim), device=device, dtype=torch.int8)
    out_sc = torch.empty((b_sz, m_q, h_q * sc_per_head), device=device, dtype=torch.float32)
    gate = torch.randn((b_sz, m_q, h_q, dim), device=device, dtype=torch.bfloat16)

    _ops_kv.r4kv_multiq_tree_verify(
        q_rot, kp, ks, vp, vs, prefix_len=pref_t,
        k_bits=4, v_bits=4, attn_scale=scale, q_is_rotated=True,
        tree_mask=tree_mask_t, prefix_len_hint=511, max_splits=16,
        o_signs=o_signs, out_i8=out_i8, out_sc=out_sc, attn_gate=gate,
    )
    # Dequantize fused int8 output and compare against reference.
    sub_d = min(dim, 128)
    deq_gpu = (
        out_i8.to(torch.float32).view(b_sz, m_q, h_q * sc_per_head, sub_d)
        * out_sc.unsqueeze(-1)
    ).view(b_sz, m_q, h_q, dim)
    ref_gated = (out_ref * torch.sigmoid(gate.transpose(1, 2).to(torch.float32))).transpose(1, 2).contiguous()
    ref_signed = (ref_gated * o_signs.to(torch.float32).view(1, 1, h_q, dim)).reshape(
        b_sz, m_q, h_q * sc_per_head, sub_d
    )
    ref_rot = _ops_kv._r4_fwht_ref(ref_signed, sub_d).view(b_sz, m_q, h_q, dim)
    assert float((deq_gpu - ref_rot).abs().max().item()) <= 2e-2


@_SKIP_NO_CUDA
@pytest.mark.parametrize("dim", [128, 256, 512])
def test_gpu_multiq16_splitk_single_launch_merge_parity(dim: int) -> None:
    torch.manual_seed(1700 + dim)
    device = torch.device("cuda")
    b_sz, h_q, h_kv, m_q, prefix_len = 1, 24, 4, 16, 540
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((b_sz, h_q, m_q, dim), device=device, dtype=torch.float32) * 0.2
    k_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.2
    v_full = torch.randn((b_sz, h_kv, prefix_len + m_q, dim), device=device, dtype=torch.float32) * 0.2
    tree_mask_t, _ = _make_tree_mask(m_q)
    tree_mask_t = tree_mask_t.to(device)

    q_rot = _r4_fwht_padded(q, dim)
    kp, ks = _r4_quantize_pack_torch(k_full, bits=4, padded_dim=dim)
    vp, vs = _r4_quantize_pack_torch(v_full, bits=4, padded_dim=dim)
    pref_t = torch.tensor([prefix_len], device=device, dtype=torch.int64)

    # prefix_len_hint >= 512 triggers num_splits > 1 and exercises multiq16 + parallel split-K merge.
    out_gpu = _ops_kv.r4kv_multiq_tree_verify(
        q_rot, kp, ks, vp, vs, prefix_len=pref_t,
        k_bits=4, v_bits=4, attn_scale=scale, q_is_rotated=True,
        tree_mask=tree_mask_t, prefix_len_hint=1024, max_splits=16,
    )
    out_ref = _ops_kv._r4kv_multiq_tree_verify_ref(
        q_rot.cpu(), kp.cpu(), ks.cpu(), vp.cpu(), vs.cpu(), pref_t.cpu(),
        4, 4, scale, True, tree_mask=tree_mask_t.cpu(),
    ).to(device)
    assert float((out_gpu - out_ref).abs().max().item()) <= 3e-3

