"""Sparse QSA HyTopK, Block-Sparse R4KV, MLA IndexPool, and CSA2 FP4 MLA ops for mate.cuda_ext."""
from __future__ import annotations

import math

import torch

from .._hadamard import _fwht_last_dim
from ._build import get_cuda_ext, is_available

CSA2_FULL: int = 0
CSA2_REINDEX: int = 1
CSA2_REUSE: int = 2

FP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def has_sparse_kv_ops() -> bool:
    """Return True if the compiled CUDA extension exports mate_sparse_kv kernels."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return (
        hasattr(ext, "mate_cuda_qsa_hytopk_select")
        and hasattr(ext, "mate_cuda_r4kv_sparse_block_decode")
        and hasattr(ext, "mate_cuda_mla_indexpool_select")
        and hasattr(ext, "mate_cuda_mla_sparse_decode")
        and hasattr(ext, "mate_cuda_mla_fp4_pack")
        and hasattr(ext, "mate_cuda_mla_fp4_decode")
    )


def _can_use_cuda_ext(tensor: torch.Tensor, sym: str) -> bool:
    if not tensor.is_cuda or not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, sym)


def _write_or_return(val: torch.Tensor, out_opt: torch.Tensor | None) -> torch.Tensor:
    if out_opt is not None and out_opt.numel() == val.numel():
        out_opt.reshape_as(val).copy_(val)
        return out_opt
    return val


def _r4_padded_dim(head_dim: int) -> int:
    padded_dim = 64
    while padded_dim < head_dim:
        padded_dim <<= 1
    if padded_dim not in (64, 128, 256, 512):
        raise ValueError(f"R4KV requires head_dim <= 512, got {head_dim}")
    return padded_dim


def _r4_fwht_padded(x: torch.Tensor, padded_dim: int) -> torch.Tensor:
    xf = x.to(torch.float32)
    cur_d = int(xf.shape[-1])
    if cur_d < padded_dim:
        xf = torch.nn.functional.pad(xf, (0, padded_dim - cur_d))
    elif cur_d > padded_dim:
        xf = xf[..., :padded_dim]
    if padded_dim == 512:
        lead = xf.shape[:-1]
        return _fwht_last_dim(xf.reshape(*lead, 2, 256)).reshape(*lead, 512)
    return _fwht_last_dim(xf)


def _r4_unpack_raw_f32(
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    padded_dim: int,
) -> torch.Tensor:
    """Dequantize packed R4KV [..., bpt] + scales [..., n_groups] in rotated space."""
    lead = packed.shape[:-1]
    n_groups = padded_dim // 32
    sc = scales.to(torch.float32)
    if bits == 4:
        lo = (packed & 0x0F).to(torch.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
        vals = torch.stack((lo, hi), dim=-1).reshape(*lead, n_groups, 32)
    elif bits == 2:
        b0 = (packed & 0x03).to(torch.float32) - 1.5
        b1 = ((packed >> 2) & 0x03).to(torch.float32) - 1.5
        b2 = ((packed >> 4) & 0x03).to(torch.float32) - 1.5
        b3 = ((packed >> 6) & 0x03).to(torch.float32) - 1.5
        vals = torch.stack((b0, b1, b2, b3), dim=-1).reshape(*lead, n_groups, 32)
    else:
        raise ValueError(f"R4KV supports 2 or 4 bits, got {bits}")
    return (vals * sc.unsqueeze(-1)).reshape(*lead, padded_dim)


def _apply_attn_gate(out_f32: torch.Tensor, attn_gate: torch.Tensor | None) -> torch.Tensor:
    if attn_gate is None or attn_gate.numel() == 0:
        return out_f32
    g = attn_gate.to(device=out_f32.device, dtype=torch.float32)
    if g.numel() == out_f32.numel():
        g = g.reshape_as(out_f32)
    else:
        g = g.reshape(*out_f32.shape[:-1], 1)
    return out_f32 * torch.sigmoid(g)


def _select_topk_with_forced_ref(
    scores_3d: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    page_size: int,
    top_k_blocks: int,
    n_sink_blocks: int,
    n_local_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact deterministic top-K block selector matching sparse_radix_topk_select_kernel.

    Tie-breaking picks smaller block indices; returned valid indices are sorted ascending
    and padded with -1 / -inf when num_valid < top_k_blocks.
    """
    batch_size, m_q, n_blk_cap = scores_3d.shape
    device = scores_3d.device
    seq_flat = seq_len_tensor.reshape(-1)

    out_idx = torch.full((batch_size, m_q, top_k_blocks), -1, dtype=torch.int32, device=device)
    out_sc = torch.full(
        (batch_size, m_q, top_k_blocks), float("-inf"), dtype=torch.float32, device=device
    )

    for b in range(batch_size):
        s_len = int(seq_flat[b if seq_flat.numel() > 1 else 0].item())
        num_valid = min(n_blk_cap, (s_len + page_size - 1) // page_size) if s_len > 0 else 0
        if num_valid <= 0:
            continue

        row_scores = scores_3d[b, :, :num_valid].to(torch.float32)
        row_scores = torch.where(
            torch.isnan(row_scores),
            torch.full_like(row_scores, float("-inf")),
            row_scores,
        )
        row_scores = torch.where(row_scores == 0.0, torch.zeros_like(row_scores), row_scores)

        if num_valid <= top_k_blocks:
            valid_ids = torch.arange(num_valid, dtype=torch.int32, device=device).unsqueeze(0).expand(m_q, -1)
            out_idx[b, :, :num_valid] = valid_ids
            out_sc[b, :, :num_valid] = row_scores
            continue

        n_sink_eff = max(0, min(int(n_sink_blocks), int(top_k_blocks)))
        n_local_eff = max(0, min(int(n_local_blocks), int(top_k_blocks) - n_sink_eff))
        local_start = num_valid - n_local_eff
        k_rem = int(top_k_blocks) - n_sink_eff - n_local_eff

        parts: list[torch.Tensor] = []
        if n_sink_eff > 0:
            parts.append(
                torch.arange(n_sink_eff, dtype=torch.int64, device=device).unsqueeze(0).expand(m_q, -1)
            )
        if k_rem > 0:
            mid_scores = row_scores[:, n_sink_eff:local_start]
            _, order = torch.sort(mid_scores, dim=-1, descending=True, stable=True)
            picked = order[:, :k_rem] + n_sink_eff
            parts.append(picked)
        if n_local_eff > 0:
            parts.append(
                torch.arange(local_start, num_valid, dtype=torch.int64, device=device)
                .unsqueeze(0)
                .expand(m_q, -1)
            )

        selected = torch.cat(parts, dim=-1)
        selected_sorted, _ = torch.sort(selected, dim=-1)
        gathered_sc = torch.gather(row_scores, dim=-1, index=selected_sorted)
        out_idx[b] = selected_sorted.to(torch.int32)
        out_sc[b] = gathered_sc

    return out_idx, out_sc


# ---------------------------------------------------------------------------
# Exact PyTorch CPU+GPU reference implementations
# ---------------------------------------------------------------------------


def qsa_hytopk_select_ref(
    q_idx: torch.Tensor,
    k_blk_summary: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    page_size: int = 4,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for QSA HyTopK 4Q/1K block selection."""
    squeezed_m = q_idx.ndim == 3
    q4 = q_idx.unsqueeze(1) if squeezed_m else q_idx
    if q4.ndim != 4:
        raise ValueError(f"q_idx must be 3D or 4D, got shape {tuple(q_idx.shape)}")
    k4 = k_blk_summary.unsqueeze(0) if k_blk_summary.ndim == 3 else k_blk_summary
    if k4.ndim != 4:
        raise ValueError(f"k_blk_summary must be 3D or 4D, got shape {tuple(k_blk_summary.shape)}")

    batch_size, m_q, h_idx_q, d_idx = q4.shape
    _, n_blk_cap, h_idx_k, k_d = k4.shape
    if k_d != d_idx:
        raise ValueError(f"k_blk_summary D_idx={k_d} != q_idx D_idx={d_idx}")
    if h_idx_q < h_idx_k or (h_idx_q % h_idx_k) != 0:
        raise ValueError(f"H_idx_q={h_idx_q} must be divisible by H_idx_k={h_idx_k}")

    if k4.shape[0] == 1 and batch_size > 1:
        k4 = k4.expand(batch_size, -1, -1, -1)

    qf = q4.to(torch.float32)
    kf = k4.to(torch.float32)
    if h_idx_q != h_idx_k:
        kf = kf.repeat_interleave(h_idx_q // h_idx_k, dim=2)

    scale = float(idx_scale) if idx_scale > 0.0 else (1.0 / math.sqrt(float(d_idx)))
    dots = torch.einsum("bmhd,bnhd->bmhn", qf, kf) * scale
    if relu_scores:
        dots = torch.relu(dots)

    if idx_weights is not None and idx_weights.numel() > 0:
        wf = idx_weights.to(device=qf.device, dtype=torch.float32)
        if wf.numel() == h_idx_q:
            wf = wf.reshape(1, 1, h_idx_q, 1)
        else:
            wf = wf.reshape(batch_size, m_q, h_idx_q, 1)
        scores = (dots * wf).sum(dim=2)
    else:
        scores = dots.sum(dim=2)

    if scores_buf is not None and scores_buf.numel() >= scores.numel():
        scores_buf.reshape(-1)[: scores.numel()].copy_(scores.reshape(-1))

    sel_idx, sel_sc = _select_topk_with_forced_ref(
        scores,
        seq_len_tensor=seq_len_tensor,
        page_size=int(page_size),
        top_k_blocks=int(top_k_blocks),
        n_sink_blocks=int(n_sink_blocks),
        n_local_blocks=int(n_local_blocks),
    )
    if squeezed_m:
        sel_idx = sel_idx.squeeze(1)
        sel_sc = sel_sc.squeeze(1)
    return _write_or_return(sel_idx, out_indices), _write_or_return(sel_sc, out_scores)


def r4kv_sparse_block_decode_ref(
    q_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    selected_blocks: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    page_size: int = 4,
    q_is_rotated: bool = False,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for block-sparse R4KV decode/verify."""
    squeezed_m = q_in.ndim == 3
    q4 = q_in.unsqueeze(2) if squeezed_m else q_in
    if q4.ndim != 4:
        raise ValueError(f"q_in must be 3D or 4D, got shape {tuple(q_in.shape)}")

    batch_size, n_q_heads, m_q, head_dim = q4.shape
    padded_dim = _r4_padded_dim(head_dim)
    num_blocks, n_kv_heads, pool_ps, _ = k_pool_packed.shape
    if pool_ps != page_size:
        raise ValueError(f"pool page_size={pool_ps} != page_size={page_size}")
    if n_q_heads < n_kv_heads or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(f"H_q={n_q_heads} must be divisible by H_kv={n_kv_heads}")
    gqa_ratio = n_q_heads // n_kv_heads

    sel3 = selected_blocks.unsqueeze(1) if selected_blocks.ndim == 2 else selected_blocks
    k_blk = int(sel3.shape[2])
    lblk3 = (
        (logical_blocks.unsqueeze(1) if logical_blocks.ndim == 2 else logical_blocks)
        if logical_blocks is not None
        else None
    )

    device = q4.device
    if q_is_rotated:
        q_rot = q4.to(torch.float32)
        if q_rot.shape[-1] < padded_dim:
            q_rot = torch.nn.functional.pad(q_rot, (0, padded_dim - head_dim))
    else:
        q_rot = _r4_fwht_padded(q4, padded_dim)

    seq_flat = seq_len_tensor.reshape(-1)
    qpos_2d = q_pos.reshape(batch_size, m_q) if q_pos is not None else None

    out_f32 = torch.zeros((batch_size, n_q_heads, m_q, head_dim), dtype=torch.float32, device=device)
    offs = torch.arange(page_size, dtype=torch.int64, device=device)

    for b in range(batch_size):
        s_len = int(seq_flat[b if seq_flat.numel() > 1 else 0].item())
        bt_row = block_table[b] if block_table is not None else None
        max_l_blk = int(bt_row.shape[0]) if bt_row is not None else 0

        for m in range(m_q):
            qp = (
                int(qpos_2d[b, m].item())
                if qpos_2d is not None
                else ((s_len - 1) if m_q == 1 else (s_len - m_q + m))
            )
            sel_row = sel3[b, m].to(torch.int64)
            if bt_row is not None:
                l_blk = sel_row
                valid_blk = (l_blk >= 0) & (l_blk < max_l_blk)
                safe_l = l_blk.clamp(0, max(max_l_blk - 1, 0))
                p_blk = torch.where(valid_blk, bt_row[safe_l].to(torch.int64), torch.full_like(l_blk, -1))
            else:
                p_blk = sel_row
                l_blk = lblk3[b, m].to(torch.int64) if lblk3 is not None else sel_row

            valid_p = (p_blk >= 0) & (p_blk < num_blocks) & (l_blk >= 0)
            safe_p = p_blk.clamp(0, max(num_blocks - 1, 0))

            kp = k_pool_packed.index_select(0, safe_p)
            ks = k_pool_scales.index_select(0, safe_p)
            vp = v_pool_packed.index_select(0, safe_p)
            vs = v_pool_scales.index_select(0, safe_p)

            # [K_blk, H_kv, page_size, padded_dim] -> [H_kv, K_blk * page_size, padded_dim]
            k_dec = _r4_unpack_raw_f32(kp, ks, k_bits, padded_dim).permute(1, 0, 2, 3).reshape(
                n_kv_heads, k_blk * page_size, padded_dim
            )
            v_dec = _r4_unpack_raw_f32(vp, vs, v_bits, padded_dim).permute(1, 0, 2, 3).reshape(
                n_kv_heads, k_blk * page_size, padded_dim
            )

            tok_pos = l_blk.unsqueeze(-1) * page_size + offs.unsqueeze(0)
            tok_valid = valid_p.unsqueeze(-1) & (tok_pos < s_len) & (tok_pos <= qp)
            tok_valid_flat = tok_valid.reshape(k_blk * page_size)

            if not bool(tok_valid_flat.any()):
                continue

            if gqa_ratio > 1:
                k_use = k_dec.repeat_interleave(gqa_ratio, dim=0)
                v_use = v_dec.repeat_interleave(gqa_ratio, dim=0)
            else:
                k_use = k_dec
                v_use = v_dec

            q_vec = q_rot[b, :, m, :]  # [H_q, padded_dim]
            scores = torch.einsum("hd,htd->ht", q_vec, k_use) * float(attn_scale)
            scores = scores.masked_fill(~tok_valid_flat.unsqueeze(0), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            o_rot = torch.einsum("ht,htd->hd", weights, v_use)
            o_unrot = _r4_fwht_padded(o_rot, padded_dim)[..., :head_dim]
            out_f32[b, :, m, :] = o_unrot

    out_f32 = _apply_attn_gate(out_f32, attn_gate)
    res = out_f32.to(dtype=q_in.dtype)
    if squeezed_m:
        res = res.squeeze(2)
    return _write_or_return(res, out)


def mla_indexpool_select_ref(
    q_idx: torch.Tensor,
    k_pool_summary: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    page_size: int = 4,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    q_pe_idx: torch.Tensor | None = None,
    k_pe_summary: torch.Tensor | None = None,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for Hy4-Flash / CSA2 MLA IndexPool selection."""
    q4 = q_idx.unsqueeze(2) if q_idx.ndim == 3 else q_idx
    if q4.ndim != 4:
        raise ValueError(f"q_idx must be 3D or 4D, got shape {tuple(q_idx.shape)}")
    k3 = k_pool_summary.unsqueeze(0) if k_pool_summary.ndim == 2 else k_pool_summary
    if k3.ndim != 3:
        raise ValueError(f"k_pool_summary must be 2D or 3D, got shape {tuple(k_pool_summary.shape)}")

    batch_size, m_q, h_idx, d_pool = q4.shape
    if k3.shape[0] == 1 and batch_size > 1:
        k3 = k3.expand(batch_size, -1, -1)

    qf = q4.to(torch.float32)
    kf = k3.to(torch.float32)
    dots = torch.einsum("bmhd,bnd->bmhn", qf, kf)

    d_rope = 0
    if q_pe_idx is not None and k_pe_summary is not None and q_pe_idx.numel() > 0:
        qp4 = q_pe_idx.unsqueeze(2) if q_pe_idx.ndim == 3 else q_pe_idx
        kp3 = k_pe_summary.unsqueeze(0) if k_pe_summary.ndim == 2 else k_pe_summary
        if kp3.shape[0] == 1 and batch_size > 1:
            kp3 = kp3.expand(batch_size, -1, -1)
        d_rope = int(qp4.shape[-1])
        dots = dots + torch.einsum("bmhd,bnd->bmhn", qp4.to(torch.float32), kp3.to(torch.float32))

    scale = float(idx_scale) if idx_scale > 0.0 else (1.0 / math.sqrt(float(d_pool + d_rope)))
    dots = dots * scale
    if relu_scores:
        dots = torch.relu(dots)

    if idx_weights is not None and idx_weights.numel() > 0:
        wf = idx_weights.to(device=qf.device, dtype=torch.float32)
        if wf.numel() == h_idx:
            wf = wf.reshape(1, 1, h_idx, 1)
        else:
            wf = wf.reshape(batch_size, m_q, h_idx, 1)
        scores = (dots * wf).sum(dim=2)
    else:
        scores = dots.sum(dim=2)

    if scores_buf is not None and scores_buf.numel() >= scores.numel():
        scores_buf.reshape(-1)[: scores.numel()].copy_(scores.reshape(-1))

    sel_idx, sel_sc = _select_topk_with_forced_ref(
        scores,
        seq_len_tensor=seq_len_tensor,
        page_size=int(page_size),
        top_k_blocks=int(top_k_blocks),
        n_sink_blocks=int(n_sink_blocks),
        n_local_blocks=int(n_local_blocks),
    )
    return _write_or_return(sel_idx, out_indices), _write_or_return(sel_sc, out_scores)


def mla_sparse_decode_ref(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv_pool: torch.Tensor,
    k_pe_pool: torch.Tensor,
    selected_blocks: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    attn_scale: float,
    page_size: int = 4,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for Hy4-Flash gated absorbed MLA sparse decode."""
    squeezed_m = q_nope.ndim == 3
    qn4 = q_nope.unsqueeze(2) if squeezed_m else q_nope
    qp4 = q_pe.unsqueeze(2) if squeezed_m else q_pe

    batch_size, n_q_heads, m_q, d_c = qn4.shape
    num_blocks = int(c_kv_pool.shape[0])
    sel3 = selected_blocks.unsqueeze(1) if selected_blocks.ndim == 2 else selected_blocks
    k_blk = int(sel3.shape[2])
    lblk3 = (
        (logical_blocks.unsqueeze(1) if logical_blocks.ndim == 2 else logical_blocks)
        if logical_blocks is not None
        else None
    )

    device = qn4.device
    seq_flat = seq_len_tensor.reshape(-1)
    qpos_2d = q_pos.reshape(batch_size, m_q) if q_pos is not None else None
    offs = torch.arange(page_size, dtype=torch.int64, device=device)

    out_f32 = torch.zeros((batch_size, n_q_heads, m_q, d_c), dtype=torch.float32, device=device)
    qn_f32 = qn4.to(torch.float32)
    qp_f32 = qp4.to(torch.float32)

    for b in range(batch_size):
        s_len = int(seq_flat[b if seq_flat.numel() > 1 else 0].item())
        bt_row = block_table[b] if block_table is not None else None
        max_l_blk = int(bt_row.shape[0]) if bt_row is not None else 0

        for m in range(m_q):
            qp_val = (
                int(qpos_2d[b, m].item())
                if qpos_2d is not None
                else ((s_len - 1) if m_q == 1 else (s_len - m_q + m))
            )
            sel_row = sel3[b, m].to(torch.int64)
            if bt_row is not None:
                l_blk = sel_row
                valid_blk = (l_blk >= 0) & (l_blk < max_l_blk)
                safe_l = l_blk.clamp(0, max(max_l_blk - 1, 0))
                p_blk = torch.where(valid_blk, bt_row[safe_l].to(torch.int64), torch.full_like(l_blk, -1))
            else:
                p_blk = sel_row
                l_blk = lblk3[b, m].to(torch.int64) if lblk3 is not None else sel_row

            valid_p = (p_blk >= 0) & (p_blk < num_blocks) & (l_blk >= 0)
            safe_p = p_blk.clamp(0, max(num_blocks - 1, 0))

            c_sel = c_kv_pool.index_select(0, safe_p).to(torch.float32).reshape(k_blk * page_size, d_c)
            kpe_sel = k_pe_pool.index_select(0, safe_p).to(torch.float32).reshape(
                k_blk * page_size, qp4.shape[-1]
            )

            tok_pos = l_blk.unsqueeze(-1) * page_size + offs.unsqueeze(0)
            tok_valid = (valid_p.unsqueeze(-1) & (tok_pos < s_len) & (tok_pos <= qp_val)).reshape(
                k_blk * page_size
            )
            if not bool(tok_valid.any()):
                continue

            scores = (
                torch.matmul(qn_f32[b, :, m, :], c_sel.t())
                + torch.matmul(qp_f32[b, :, m, :], kpe_sel.t())
            ) * float(attn_scale)
            scores = scores.masked_fill(~tok_valid.unsqueeze(0), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            out_f32[b, :, m, :] = torch.matmul(weights, c_sel)

    out_f32 = _apply_attn_gate(out_f32, attn_gate)
    res = out_f32.to(dtype=q_nope.dtype)
    if squeezed_m:
        res = res.squeeze(2)
    return _write_or_return(res, out)


def mla_fp4_quantize_tensor(
    c_kv: torch.Tensor,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and pack c_kv [..., D_c] into FP4 E2M1 uint8 [..., D_c/2] + float16 scales."""
    if group_size not in (16, 32):
        raise ValueError(f"group_size must be 16 or 32, got {group_size}")
    d_c = int(c_kv.shape[-1])
    if d_c % group_size != 0:
        raise ValueError(f"d_c={d_c} must be divisible by group_size={group_size}")
    lead = c_kv.shape[:-1]
    n_groups = d_c // group_size
    xf = c_kv.to(torch.float32).reshape(*lead, n_groups, group_size)

    amax = xf.abs().amax(dim=-1)
    sc = torch.where(amax > 1e-8, amax / 6.0, torch.zeros_like(amax))
    sc_f16_t = sc.to(torch.float16)
    sc_f16 = sc_f16_t.to(torch.float32)
    inv_sc = torch.where(sc_f16 > 1e-8, 1.0 / sc_f16.clamp_min(1e-8), torch.zeros_like(sc_f16))
    normed = xf * inv_sc.unsqueeze(-1)
    ax = normed.abs()

    mag = torch.full_like(ax, 7, dtype=torch.int32)
    mag = torch.where(ax < 5.0, torch.full_like(mag, 6), mag)
    mag = torch.where(ax < 3.5, torch.full_like(mag, 5), mag)
    mag = torch.where(ax < 2.5, torch.full_like(mag, 4), mag)
    mag = torch.where(ax < 1.75, torch.full_like(mag, 3), mag)
    mag = torch.where(ax < 1.25, torch.full_like(mag, 2), mag)
    mag = torch.where(ax < 0.75, torch.full_like(mag, 1), mag)
    mag = torch.where(ax < 0.25, torch.zeros_like(mag), mag)

    sign = torch.where((normed < 0.0) & (mag > 0), torch.full_like(mag, 8), torch.zeros_like(mag))
    nib = (sign | mag).reshape(*lead, d_c)
    lo = nib[..., 0::2]
    hi = nib[..., 1::2]
    packed = (lo | (hi << 4)).to(torch.uint8)
    return packed, sc_f16_t


def mla_fp4_unpack_ref(
    c_packed: torch.Tensor,
    c_scales: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Dequantize FP4 E2M1 packed [..., D_c/2] + float16 scales [..., D_c/group_size] -> float32."""
    lead = c_packed.shape[:-1]
    d_c = int(c_packed.shape[-1]) * 2
    n_groups = d_c // group_size
    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=c_packed.device)
    lo = (c_packed & 0x0F).to(torch.long)
    hi = ((c_packed >> 4) & 0x0F).to(torch.long)
    nibs = torch.stack((lo, hi), dim=-1).reshape(*lead, n_groups, group_size)
    vals = lut[nibs] * c_scales.to(torch.float32).unsqueeze(-1)
    return vals.reshape(*lead, d_c)


def mla_fp4_pack_ref(
    c_kv_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    page_size: int = 4,
    group_size: int = 16,
) -> None:
    """Exact PyTorch reference for DeepSeek-V4.1 FP4 MLA latent packing into paged pools."""
    d_c = int(c_kv_in.shape[-1])
    d_rope = int(k_pe_in.shape[-1])
    c_flat = c_kv_in.reshape(-1, d_c)
    kpe_flat = k_pe_in.reshape(-1, d_rope)
    slots = slot_mapping.reshape(-1).to(torch.long)
    if slots.numel() == 0:
        return

    packed, scales = mla_fp4_quantize_tensor(c_flat, group_size=group_size)
    total_slots = int(c_pool_packed.shape[0]) * int(page_size)
    valid = (slots >= 0) & (slots < total_slots)
    if not bool(valid.all()):
        slots = slots[valid]
        packed = packed[valid]
        scales = scales[valid]
        kpe_flat = kpe_flat[valid]

    blk_idx = torch.div(slots, int(page_size), rounding_mode="floor")
    off_idx = slots % int(page_size)
    c_pool_packed[blk_idx, off_idx] = packed.to(device=c_pool_packed.device)
    c_pool_scales[blk_idx, off_idx] = scales.to(device=c_pool_scales.device)
    k_pe_pool[blk_idx, off_idx] = kpe_flat.to(device=k_pe_pool.device, dtype=k_pe_pool.dtype)


def mla_fp4_decode_ref(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    attn_scale: float,
    csa2_mode: int = CSA2_FULL,
    page_size: int = 4,
    group_size: int = 16,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    cached_block_indices: torch.Tensor | None = None,
    q_idx: torch.Tensor | None = None,
    k_pool_summary: torch.Tensor | None = None,
    q_pe_idx: torch.Tensor | None = None,
    k_pe_summary: torch.Tensor | None = None,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for DeepSeek-V4.1 CSA2 (FULL/REINDEX/REUSE) + FP4 MLA decode."""
    if csa2_mode not in (CSA2_FULL, CSA2_REINDEX, CSA2_REUSE):
        raise ValueError(f"csa2_mode must be 0, 1, or 2, got {csa2_mode}")

    squeezed_m = q_nope.ndim == 3
    qn4 = q_nope.unsqueeze(2) if squeezed_m else q_nope
    qp4 = q_pe.unsqueeze(2) if squeezed_m else q_pe

    batch_size, n_q_heads, m_q, d_c = qn4.shape
    num_blocks = int(c_pool_packed.shape[0])
    device = qn4.device
    seq_flat = seq_len_tensor.reshape(-1)
    qpos_2d = q_pos.reshape(batch_size, m_q) if q_pos is not None else None
    offs = torch.arange(page_size, dtype=torch.int64, device=device)

    active_blk: torch.Tensor | None = None
    if csa2_mode == CSA2_REINDEX:
        if q_idx is None or k_pool_summary is None:
            raise ValueError("CSA2_REINDEX requires q_idx and k_pool_summary")
        active_blk, _ = mla_indexpool_select_ref(
            q_idx=q_idx,
            k_pool_summary=k_pool_summary,
            seq_len_tensor=seq_len_tensor,
            page_size=page_size,
            top_k_blocks=top_k_blocks,
            n_sink_blocks=n_sink_blocks,
            n_local_blocks=n_local_blocks,
            q_pe_idx=q_pe_idx,
            k_pe_summary=k_pe_summary,
            idx_weights=idx_weights,
            idx_scale=idx_scale,
            relu_scores=relu_scores,
            scores_buf=scores_buf,
            out_indices=cached_block_indices,
        )
        if active_blk.ndim == 2:
            active_blk = active_blk.unsqueeze(1)
    elif csa2_mode == CSA2_REUSE:
        if cached_block_indices is None:
            raise ValueError("CSA2_REUSE requires cached_block_indices")
        active_blk = (
            cached_block_indices.unsqueeze(1)
            if cached_block_indices.ndim == 2
            else cached_block_indices
        )

    lblk3 = (
        (logical_blocks.unsqueeze(1) if logical_blocks.ndim == 2 else logical_blocks)
        if logical_blocks is not None
        else None
    )

    out_f32 = torch.zeros((batch_size, n_q_heads, m_q, d_c), dtype=torch.float32, device=device)
    qn_f32 = qn4.to(torch.float32)
    qp_f32 = qp4.to(torch.float32)

    for b in range(batch_size):
        s_len = int(seq_flat[b if seq_flat.numel() > 1 else 0].item())
        num_valid_blk = (s_len + page_size - 1) // page_size if s_len > 0 else 0
        bt_row = block_table[b] if block_table is not None else None
        max_l_blk = int(bt_row.shape[0]) if bt_row is not None else 0

        for m in range(m_q):
            qp_val = (
                int(qpos_2d[b, m].item())
                if qpos_2d is not None
                else ((s_len - 1) if m_q == 1 else (s_len - m_q + m))
            )
            if csa2_mode == CSA2_FULL:
                if num_valid_blk <= 0:
                    continue
                l_blk = torch.arange(num_valid_blk, dtype=torch.int64, device=device)
                if bt_row is not None:
                    valid_blk = l_blk < max_l_blk
                    safe_l = l_blk.clamp(0, max(max_l_blk - 1, 0))
                    p_blk = torch.where(
                        valid_blk, bt_row[safe_l].to(torch.int64), torch.full_like(l_blk, -1)
                    )
                else:
                    p_blk = l_blk
            else:
                assert active_blk is not None
                sel_row = active_blk[b, m].to(torch.int64)
                if bt_row is not None:
                    l_blk = sel_row
                    valid_blk = (l_blk >= 0) & (l_blk < max_l_blk)
                    safe_l = l_blk.clamp(0, max(max_l_blk - 1, 0))
                    p_blk = torch.where(
                        valid_blk, bt_row[safe_l].to(torch.int64), torch.full_like(l_blk, -1)
                    )
                else:
                    p_blk = sel_row
                    l_blk = lblk3[b, m].to(torch.int64) if lblk3 is not None else sel_row

            n_sel = int(p_blk.shape[0])
            if n_sel == 0:
                continue
            valid_p = (p_blk >= 0) & (p_blk < num_blocks) & (l_blk >= 0)
            safe_p = p_blk.clamp(0, max(num_blocks - 1, 0))

            cp_sel = c_pool_packed.index_select(0, safe_p)
            cs_sel = c_pool_scales.index_select(0, safe_p)
            c_dec = mla_fp4_unpack_ref(cp_sel, cs_sel, group_size=group_size).reshape(
                n_sel * page_size, d_c
            )
            kpe_sel = k_pe_pool.index_select(0, safe_p).to(torch.float32).reshape(
                n_sel * page_size, qp4.shape[-1]
            )

            tok_pos = l_blk.unsqueeze(-1) * page_size + offs.unsqueeze(0)
            tok_valid = (valid_p.unsqueeze(-1) & (tok_pos < s_len) & (tok_pos <= qp_val)).reshape(
                n_sel * page_size
            )
            if not bool(tok_valid.any()):
                continue

            scores = (
                torch.matmul(qn_f32[b, :, m, :], c_dec.t())
                + torch.matmul(qp_f32[b, :, m, :], kpe_sel.t())
            ) * float(attn_scale)
            scores = scores.masked_fill(~tok_valid.unsqueeze(0), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            out_f32[b, :, m, :] = torch.matmul(weights, c_dec)

    out_f32 = _apply_attn_gate(out_f32, attn_gate)
    res = out_f32.to(dtype=q_nope.dtype)
    if squeezed_m:
        res = res.squeeze(2)
    return _write_or_return(res, out)


# ---------------------------------------------------------------------------
# Public dispatch wrappers (CUDA fast-path + exact PyTorch fallback)
# ---------------------------------------------------------------------------


def qsa_hytopk_select(
    q_idx: torch.Tensor,
    k_blk_summary: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    page_size: int = 4,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_use_cuda_ext(q_idx, "mate_cuda_qsa_hytopk_select"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_qsa_hytopk_select(
            q_idx,
            k_blk_summary,
            seq_len_tensor,
            int(page_size),
            int(top_k_blocks),
            int(n_sink_blocks),
            int(n_local_blocks),
            idx_weights,
            float(idx_scale),
            bool(relu_scores),
            scores_buf,
            out_indices,
            out_scores,
        )
        return res[0], res[1]
    return qsa_hytopk_select_ref(
        q_idx,
        k_blk_summary,
        seq_len_tensor,
        page_size=page_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink_blocks,
        n_local_blocks=n_local_blocks,
        idx_weights=idx_weights,
        idx_scale=idx_scale,
        relu_scores=relu_scores,
        scores_buf=scores_buf,
        out_indices=out_indices,
        out_scores=out_scores,
    )


def r4kv_sparse_block_decode(
    q_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    selected_blocks: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    page_size: int = 4,
    q_is_rotated: bool = False,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if _can_use_cuda_ext(q_in, "mate_cuda_r4kv_sparse_block_decode") and k_pool_packed.is_cuda:
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_sparse_block_decode(
            q_in,
            k_pool_packed,
            k_pool_scales,
            v_pool_packed,
            v_pool_scales,
            selected_blocks,
            seq_len_tensor,
            int(k_bits),
            int(v_bits),
            float(attn_scale),
            int(page_size),
            bool(q_is_rotated),
            block_table,
            logical_blocks,
            q_pos,
            attn_gate,
            out,
        )
    return r4kv_sparse_block_decode_ref(
        q_in,
        k_pool_packed,
        k_pool_scales,
        v_pool_packed,
        v_pool_scales,
        selected_blocks,
        seq_len_tensor,
        k_bits=k_bits,
        v_bits=v_bits,
        attn_scale=attn_scale,
        page_size=page_size,
        q_is_rotated=q_is_rotated,
        block_table=block_table,
        logical_blocks=logical_blocks,
        q_pos=q_pos,
        attn_gate=attn_gate,
        out=out,
    )


def mla_indexpool_select(
    q_idx: torch.Tensor,
    k_pool_summary: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    page_size: int = 4,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    q_pe_idx: torch.Tensor | None = None,
    k_pe_summary: torch.Tensor | None = None,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_use_cuda_ext(q_idx, "mate_cuda_mla_indexpool_select"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_mla_indexpool_select(
            q_idx,
            k_pool_summary,
            seq_len_tensor,
            int(page_size),
            int(top_k_blocks),
            int(n_sink_blocks),
            int(n_local_blocks),
            q_pe_idx,
            k_pe_summary,
            idx_weights,
            float(idx_scale),
            bool(relu_scores),
            scores_buf,
            out_indices,
            out_scores,
        )
        return res[0], res[1]
    return mla_indexpool_select_ref(
        q_idx,
        k_pool_summary,
        seq_len_tensor,
        page_size=page_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink_blocks,
        n_local_blocks=n_local_blocks,
        q_pe_idx=q_pe_idx,
        k_pe_summary=k_pe_summary,
        idx_weights=idx_weights,
        idx_scale=idx_scale,
        relu_scores=relu_scores,
        scores_buf=scores_buf,
        out_indices=out_indices,
        out_scores=out_scores,
    )


def mla_sparse_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv_pool: torch.Tensor,
    k_pe_pool: torch.Tensor,
    selected_blocks: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    attn_scale: float,
    page_size: int = 4,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if _can_use_cuda_ext(q_nope, "mate_cuda_mla_sparse_decode") and c_kv_pool.is_cuda:
        ext = get_cuda_ext()
        return ext.mate_cuda_mla_sparse_decode(
            q_nope,
            q_pe,
            c_kv_pool,
            k_pe_pool,
            selected_blocks,
            seq_len_tensor,
            float(attn_scale),
            int(page_size),
            block_table,
            logical_blocks,
            q_pos,
            attn_gate,
            out,
        )
    return mla_sparse_decode_ref(
        q_nope,
        q_pe,
        c_kv_pool,
        k_pe_pool,
        selected_blocks,
        seq_len_tensor,
        attn_scale=attn_scale,
        page_size=page_size,
        block_table=block_table,
        logical_blocks=logical_blocks,
        q_pos=q_pos,
        attn_gate=attn_gate,
        out=out,
    )


def mla_fp4_pack(
    c_kv_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    page_size: int = 4,
    group_size: int = 16,
) -> None:
    if _can_use_cuda_ext(c_kv_in, "mate_cuda_mla_fp4_pack") and c_pool_packed.is_cuda:
        ext = get_cuda_ext()
        ext.mate_cuda_mla_fp4_pack(
            c_kv_in,
            k_pe_in,
            c_pool_packed,
            c_pool_scales,
            k_pe_pool,
            slot_mapping,
            int(page_size),
            int(group_size),
        )
        return
    mla_fp4_pack_ref(
        c_kv_in,
        k_pe_in,
        c_pool_packed,
        c_pool_scales,
        k_pe_pool,
        slot_mapping,
        page_size=page_size,
        group_size=group_size,
    )


def mla_fp4_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    attn_scale: float,
    csa2_mode: int = CSA2_FULL,
    page_size: int = 4,
    group_size: int = 16,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    cached_block_indices: torch.Tensor | None = None,
    q_idx: torch.Tensor | None = None,
    k_pool_summary: torch.Tensor | None = None,
    q_pe_idx: torch.Tensor | None = None,
    k_pe_summary: torch.Tensor | None = None,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    scores_buf: torch.Tensor | None = None,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if _can_use_cuda_ext(q_nope, "mate_cuda_mla_fp4_decode") and c_pool_packed.is_cuda:
        ext = get_cuda_ext()
        return ext.mate_cuda_mla_fp4_decode(
            q_nope,
            q_pe,
            c_pool_packed,
            c_pool_scales,
            k_pe_pool,
            seq_len_tensor,
            float(attn_scale),
            int(csa2_mode),
            int(page_size),
            int(group_size),
            int(top_k_blocks),
            int(n_sink_blocks),
            int(n_local_blocks),
            block_table,
            logical_blocks,
            cached_block_indices,
            q_idx,
            k_pool_summary,
            q_pe_idx,
            k_pe_summary,
            idx_weights,
            float(idx_scale),
            bool(relu_scores),
            scores_buf,
            q_pos,
            attn_gate,
            out,
        )
    return mla_fp4_decode_ref(
        q_nope,
        q_pe,
        c_pool_packed,
        c_pool_scales,
        k_pe_pool,
        seq_len_tensor,
        attn_scale=attn_scale,
        csa2_mode=csa2_mode,
        page_size=page_size,
        group_size=group_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink_blocks,
        n_local_blocks=n_local_blocks,
        block_table=block_table,
        logical_blocks=logical_blocks,
        cached_block_indices=cached_block_indices,
        q_idx=q_idx,
        k_pool_summary=k_pool_summary,
        q_pe_idx=q_pe_idx,
        k_pe_summary=k_pe_summary,
        idx_weights=idx_weights,
        idx_scale=idx_scale,
        relu_scores=relu_scores,
        scores_buf=scores_buf,
        q_pos=q_pos,
        attn_gate=attn_gate,
        out=out,
    )


__all__ = [
    "CSA2_FULL",
    "CSA2_REINDEX",
    "CSA2_REUSE",
    "FP4_E2M1_LUT",
    "has_sparse_kv_ops",
    "mla_fp4_decode",
    "mla_fp4_decode_ref",
    "mla_fp4_pack",
    "mla_fp4_pack_ref",
    "mla_fp4_quantize_tensor",
    "mla_fp4_unpack_ref",
    "mla_indexpool_select",
    "mla_indexpool_select_ref",
    "mla_sparse_decode",
    "mla_sparse_decode_ref",
    "qsa_hytopk_select",
    "qsa_hytopk_select_ref",
    "r4kv_sparse_block_decode",
    "r4kv_sparse_block_decode_ref",
]
