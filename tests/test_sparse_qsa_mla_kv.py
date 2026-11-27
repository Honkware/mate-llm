"""Tests for Wave B1 Sparse QSA HyTopK, Block-Sparse R4KV, Hy4 IndexPool, and CSA2 FP4 MLA."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mate.cuda_ext._ops_sparse_kv import (
    CSA2_FULL,
    CSA2_REINDEX,
    CSA2_REUSE,
    FP4_E2M1_LUT,
    has_sparse_kv_ops,
    mla_fp4_decode,
    mla_fp4_pack,
    mla_fp4_quantize_tensor,
    mla_fp4_unpack_ref,
    mla_indexpool_select,
    mla_sparse_decode,
    qsa_hytopk_select,
    r4kv_sparse_block_decode,
)
from mate.sparse_kv import MLALatentFP4Cache, SparseR4KVCache

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _naive_qsa_hytopk_reference(
    q_idx: torch.Tensor,
    k_blk_summary: torch.Tensor,
    seq_len: int,
    page_size: int,
    top_k_blocks: int,
    n_sink_blocks: int,
    n_local_blocks: int,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP32 reference for bit-exact top-K verification."""
    q4 = q_idx.unsqueeze(1) if q_idx.ndim == 3 else q_idx
    k4 = k_blk_summary.unsqueeze(0) if k_blk_summary.ndim == 3 else k_blk_summary
    bsz, m_q, h_q, d_idx = q4.shape
    _, n_blk_cap, h_k, _ = k4.shape
    scale = idx_scale if idx_scale > 0.0 else (1.0 / math.sqrt(float(d_idx)))

    qf = q4.to(torch.float32)
    kf = k4.to(torch.float32).repeat_interleave(h_q // h_k, dim=2)
    if kf.shape[0] == 1 and bsz > 1:
        kf = kf.expand(bsz, -1, -1, -1)

    dots = torch.einsum("bmhd,bnhd->bmhn", qf, kf) * scale
    if relu_scores:
        dots = F.relu(dots)
    if idx_weights is not None:
        wf = idx_weights.to(torch.float32).reshape(1, 1, h_q, 1) if idx_weights.numel() == h_q else idx_weights.to(torch.float32).reshape(bsz, m_q, h_q, 1)
        scores = (dots * wf).sum(dim=2)
    else:
        scores = dots.sum(dim=2)

    num_valid = min(n_blk_cap, (seq_len + page_size - 1) // page_size)
    out_idx = torch.full((bsz, m_q, top_k_blocks), -1, dtype=torch.int32)
    out_sc = torch.full((bsz, m_q, top_k_blocks), float("-inf"), dtype=torch.float32)

    for b in range(bsz):
        for m in range(m_q):
            sc_list = scores[b, m, :num_valid].tolist()
            if num_valid <= top_k_blocks:
                chosen = list(range(num_valid))
            else:
                n_s = max(0, min(n_sink_blocks, top_k_blocks))
                n_l = max(0, min(n_local_blocks, top_k_blocks - n_s))
                l_start = num_valid - n_l
                k_rem = top_k_blocks - n_s - n_l
                mid = list(range(n_s, l_start))
                mid.sort(key=lambda idx: (-sc_list[idx], idx))
                chosen = sorted(list(range(n_s)) + mid[:k_rem] + list(range(l_start, num_valid)))
            for j, blk in enumerate(chosen):
                out_idx[b, m, j] = blk
                out_sc[b, m, j] = sc_list[blk]

    if q_idx.ndim == 3:
        return out_idx.squeeze(1), out_sc.squeeze(1)
    return out_idx, out_sc


def _dense_masked_sdpa(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    selected_blocks: torch.Tensor,
    seq_len: int,
    page_size: int,
    scaling: float,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense SDPA masked strictly to tokens inside selected_blocks and causal q_pos."""
    bsz, h_q, m_q, d = q.shape
    h_kv = k_full.shape[1]
    k_use = k_full.to(torch.float32).repeat_interleave(h_q // h_kv, dim=1)
    v_use = v_full.to(torch.float32).repeat_interleave(h_q // h_kv, dim=1)
    q_f32 = q.to(torch.float32)

    sel3 = selected_blocks.unsqueeze(1) if selected_blocks.ndim == 2 else selected_blocks
    mask = torch.zeros((bsz, 1, m_q, seq_len), dtype=torch.bool, device=q.device)
    for b in range(bsz):
        for m in range(m_q):
            qp = int(q_pos[b, m].item()) if q_pos is not None else (seq_len - m_q + m)
            for blk in sel3[b, m].tolist():
                if blk < 0:
                    continue
                t0 = blk * page_size
                t1 = min(seq_len, t0 + page_size, qp + 1)
                if t0 < t1:
                    mask[b, 0, m, t0:t1] = True

    scores = torch.matmul(q_f32, k_use.transpose(-2, -1)) * scaling
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, v_use)
    if attn_gate is not None:
        g = attn_gate.to(torch.float32)
        if g.numel() == out.numel():
            g = g.reshape_as(out)
        else:
            g = g.reshape(*out.shape[:-1], 1)
        out = out * torch.sigmoid(g)
    return out.to(dtype=q.dtype)


# 1. Bit-exact Top-K Block Selection (S = 4096 .. 65536, page_size = 4)


@pytest.mark.parametrize("seq_len", [4096, 16384, 65536])
@pytest.mark.parametrize("d_idx", [64, 128])
@pytest.mark.parametrize("relu_scores", [True, False])
def test_qsa_hytopk_select_bit_exact_long_context(
    seq_len: int,
    d_idx: int,
    relu_scores: bool,
) -> None:
    torch.manual_seed(1000 + seq_len + d_idx + int(relu_scores))
    page_size = 4
    n_blk = seq_len // page_size
    top_k_blocks = 512
    n_sink = 4
    n_local = 32

    q_idx = torch.randn((1, 2, 4, d_idx), dtype=torch.float32)
    k_sum = torch.randn((1, n_blk, 1, d_idx), dtype=torch.float32)
    w_idx = torch.tensor([1.0, 0.75, 1.25, 0.5], dtype=torch.float32)
    seq_t = torch.tensor([seq_len], dtype=torch.int32)

    got_idx, got_sc = qsa_hytopk_select(
        q_idx=q_idx,
        k_blk_summary=k_sum,
        seq_len_tensor=seq_t,
        page_size=page_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink,
        n_local_blocks=n_local,
        idx_weights=w_idx,
        relu_scores=relu_scores,
    )
    ref_idx, ref_sc = _naive_qsa_hytopk_reference(
        q_idx=q_idx,
        k_blk_summary=k_sum,
        seq_len=seq_len,
        page_size=page_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink,
        n_local_blocks=n_local,
        idx_weights=w_idx,
        relu_scores=relu_scores,
    )

    assert got_idx.shape == (1, 2, top_k_blocks)
    assert torch.equal(got_idx, ref_idx)
    assert torch.allclose(got_sc, ref_sc, atol=1e-6, rtol=0.0)
    # Forced sink and local blocks must always be included in ascending order.
    for m in range(2):
        row = got_idx[0, m].tolist()
        assert row == sorted(row)
        assert row[:n_sink] == list(range(n_sink))
        assert row[-n_local:] == list(range(n_blk - n_local, n_blk))


def test_qsa_hytopk_tie_breaking_and_short_seq_padding() -> None:
    # Identical scores across all middle blocks must deterministically pick lowest block IDs.
    page_size = 4
    n_blk = 64
    q_idx = torch.ones((1, 1, 4, 64), dtype=torch.float32)
    k_sum = torch.ones((1, n_blk, 1, 64), dtype=torch.float32)
    seq_t = torch.tensor([n_blk * page_size], dtype=torch.int32)

    sel_idx, _ = qsa_hytopk_select(
        q_idx, k_sum, seq_t, page_size=4, top_k_blocks=16, n_sink_blocks=2, n_local_blocks=4
    )
    expected = [0, 1] + list(range(2, 12)) + list(range(60, 64))
    assert sel_idx[0, 0].tolist() == expected

    # Short sequence (< top_k_blocks * page_size) must pad trailing slots with -1 / -inf.
    short_seq_t = torch.tensor([18], dtype=torch.int32)  # ceil(18/4) = 5 valid blocks
    sel_short, sc_short = qsa_hytopk_select(
        q_idx, k_sum, short_seq_t, page_size=4, top_k_blocks=16, n_sink_blocks=2, n_local_blocks=4
    )
    assert sel_short[0, 0, :5].tolist() == [0, 1, 2, 3, 4]
    assert all(v == -1 for v in sel_short[0, 0, 5:].tolist())
    assert torch.isneginf(sc_short[0, 0, 5:]).all()


# 2. Block-Sparse R4KV Decode / Verify Parity vs Dense-Masked R4KV


@pytest.mark.parametrize("rate", ["r4v4", "r4v2", "r2v2"])
@pytest.mark.parametrize("m_q", [1, 4, 8, 16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_r4kv_sparse_block_decode_and_verify_parity(
    rate: str,
    m_q: int,
    head_dim: int,
) -> None:
    torch.manual_seed(42 + m_q * 17 + head_dim)
    seq_len = 131  # Intentionally non-divisible by page_size=4
    page_size = 4
    n_kv_heads = 2
    n_q_heads = 8
    top_k_blocks = 16

    cache = SparseR4KVCache(
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=256,
        rate=rate,
        page_size=page_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=64,
        kv_tier="vram",
        device="cpu",
        dtype=torch.float32,
    )

    k = torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.5
    k_idx = torch.randn((1, seq_len, 1, 64), dtype=torch.float32)
    cache.write_range(0, k, v, start_pos=0, k_idx=k_idx)

    q = torch.randn((1, n_q_heads, m_q, head_dim), dtype=torch.float32) * 0.5
    q_idx = torch.randn((1, m_q, 4, 64), dtype=torch.float32)
    q_pos = torch.arange(seq_len - m_q, seq_len, dtype=torch.int32).unsqueeze(0)
    attn_gate = torch.randn((1, n_q_heads, m_q, head_dim), dtype=torch.float32)
    scaling = 1.0 / math.sqrt(float(head_dim))

    sel_blocks, _ = cache.select_blocks(0, q_idx)
    out_sparse = cache.attend_sparse(
        0,
        q=q,
        selected_blocks=sel_blocks,
        scaling=scaling,
        q_pos=q_pos,
        attn_gate=attn_gate,
    )

    k_dense, v_dense = cache.unpack_sequence_r4kv(0)
    out_dense_masked = _dense_masked_sdpa(
        q=q,
        k_full=k_dense,
        v_full=v_dense,
        selected_blocks=sel_blocks,
        seq_len=seq_len,
        page_size=page_size,
        scaling=scaling,
        q_pos=q_pos,
        attn_gate=attn_gate,
    )

    max_abs_err = (out_sparse - out_dense_masked).abs().max().item()
    assert max_abs_err <= 2e-2, f"max_abs_err={max_abs_err} exceeded 2e-2 for rate={rate}, M_q={m_q}, D={head_dim}"
    assert max_abs_err <= 1e-4


def test_qsa_1m_context_constant_read_budget() -> None:
    # Qwen3.8-Flash-Next QSA layers: 12 layers, H_kv=2, D=256, r4v2, page_size=4, top_k=512 (2048 tok)
    cache = SparseR4KVCache(
        num_layers=12,
        n_kv_heads=2,
        head_dim=256,
        max_seq_len=16384,
        rate="r4v2",
        page_size=4,
        top_k_blocks=512,
        h_idx_k=1,
        d_idx=64,
        kv_tier="vram",
        device="cpu",
    )
    step_read_mib = cache.estimated_step_read_bytes() / (1024.0 * 1024.0)
    # 12 layers * 2048 tok * 2 heads * (128 + 64 + 32) B = 11,010,048 B = 10.5 MiB <= 13.5 MiB
    assert step_read_mib <= 13.5, f"expected <= 13.5 MiB/tok, got {step_read_mib:.2f} MiB"


# 3. Hy4-Flash Gated MLA IndexPool Mode


def test_hy4_flash_gated_mla_indexpool_decode() -> None:
    torch.manual_seed(77)
    seq_len = 160
    page_size = 4
    n_blk = seq_len // page_size
    d_c = 128
    d_rope = 64
    h_q = 8
    m_q = 4
    top_k = 12

    c_pool = torch.randn((n_blk, page_size, d_c), dtype=torch.float32) * 0.4
    kpe_pool = torch.randn((n_blk, page_size, d_rope), dtype=torch.float32) * 0.4
    k_summary = c_pool.mean(dim=1).unsqueeze(0)  # [1, n_blk, d_c]
    kpe_summary = kpe_pool.mean(dim=1).unsqueeze(0)  # [1, n_blk, d_rope]

    q_nope = torch.randn((1, h_q, m_q, d_c), dtype=torch.float32) * 0.4
    q_pe = torch.randn((1, h_q, m_q, d_rope), dtype=torch.float32) * 0.4
    q_idx = torch.randn((1, m_q, 4, d_c), dtype=torch.float32) * 0.4
    q_pe_idx = torch.randn((1, m_q, 4, d_rope), dtype=torch.float32) * 0.4
    seq_t = torch.tensor([seq_len], dtype=torch.int32)
    q_pos = torch.arange(seq_len - m_q, seq_len, dtype=torch.int32).unsqueeze(0)
    gate = torch.randn((1, h_q, m_q, 1), dtype=torch.float32)
    scaling = 1.0 / math.sqrt(float(d_c + d_rope))

    sel_idx, _ = mla_indexpool_select(
        q_idx=q_idx,
        k_pool_summary=k_summary,
        seq_len_tensor=seq_t,
        page_size=page_size,
        top_k_blocks=top_k,
        n_sink_blocks=2,
        n_local_blocks=4,
        q_pe_idx=q_pe_idx,
        k_pe_summary=kpe_summary,
    )

    out_sparse = mla_sparse_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        c_kv_pool=c_pool,
        k_pe_pool=kpe_pool,
        selected_blocks=sel_idx,
        seq_len_tensor=seq_t,
        attn_scale=scaling,
        page_size=page_size,
        q_pos=q_pos,
        attn_gate=gate,
    )

    # Independent dense-masked absorbed MLA reference
    c_flat = c_pool.reshape(seq_len, d_c)
    kpe_flat = kpe_pool.reshape(seq_len, d_rope)
    out_ref = torch.zeros_like(out_sparse)
    for m in range(m_q):
        qp = int(q_pos[0, m].item())
        valid = torch.zeros((seq_len,), dtype=torch.bool)
        for blk in sel_idx[0, m].tolist():
            if blk >= 0:
                t0 = blk * page_size
                t1 = min(seq_len, t0 + page_size, qp + 1)
                if t0 < t1:
                    valid[t0:t1] = True
        scores = (
            torch.matmul(q_nope[0, :, m, :], c_flat.t())
            + torch.matmul(q_pe[0, :, m, :], kpe_flat.t())
        ) * scaling
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        w = torch.softmax(scores, dim=-1)
        out_ref[0, :, m, :] = torch.matmul(w, c_flat) * torch.sigmoid(gate[0, :, m, :])

    assert (out_sparse - out_ref).abs().max().item() <= 1e-5


# 4. DeepSeek-V4.1 FP4 MLA <= 890 B/tok & CSA2 FULL / REINDEX / REUSE Parity


@pytest.mark.parametrize("group_size", [16, 32])
@pytest.mark.parametrize("d_pool,store_pe_sum", [(128, False), (512, False), (512, True)])
def test_mla_fp4_exact_bytes_per_token_under_890(
    group_size: int,
    d_pool: int,
    store_pe_sum: bool,
) -> None:
    cache = MLALatentFP4Cache(
        num_layers=2,
        d_c=512,
        d_rope=64,
        max_seq_len=256,
        page_size=4,
        group_size=group_size,
        top_k_blocks=32,
        d_pool=d_pool,
        store_k_pe_summary=store_pe_sum,
        kv_tier="vram",
        device="cpu",
    )
    expected_raw = 256 + (512 // group_size) * 2 + 64 * 2
    assert cache.raw_latent_bytes_per_token() == expected_raw
    assert expected_raw in (416, 448)
    assert cache.bytes_per_token() <= 890.0
    stats = cache.memory_stats()
    assert stats["raw_latent_bytes_per_token"] == expected_raw
    assert stats["total_bytes_per_token"] <= 890.0


def test_mla_fp4_e2m1_pack_unpack_exact_grid() -> None:
    # Exact representable E2M1 levels scaled by a clean FP16 power of two must round-trip with 0 error.
    vals = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32).repeat(32)  # 512 elements
    c_in = (vals * 0.25).unsqueeze(0)  # [1, 512], max abs = 1.5 -> scale = 0.25 exact in FP16
    packed, scales = mla_fp4_quantize_tensor(c_in, group_size=16)
    rec = mla_fp4_unpack_ref(packed, scales, group_size=16)
    assert packed.shape == (1, 256)
    assert scales.shape == (1, 32)
    assert (rec - c_in).abs().max().item() == 0.0


def test_csa2_full_reindex_reuse_equivalence() -> None:
    torch.manual_seed(2026)
    d_c = 512
    d_rope = 64
    page_size = 4
    h_q = 4

    # Case A: seq_len <= top_k_blocks * page_size -> FULL, REINDEX, and REUSE all cover every block.
    seq_short = 64
    cache_short = MLALatentFP4Cache(
        num_layers=3,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=256,
        page_size=page_size,
        group_size=16,
        top_k_blocks=32,
        n_sink_blocks=2,
        n_local_blocks=4,
        d_pool=128,
        layer_csa2_modes=[CSA2_FULL, CSA2_REINDEX, CSA2_REUSE],
        kv_tier="vram",
        device="cpu",
    )
    c_kv = torch.randn((1, seq_short, d_c), dtype=torch.float32) * 0.5
    k_pe = torch.randn((1, seq_short, d_rope), dtype=torch.float32) * 0.5
    for layer_idx in range(3):
        cache_short.write_range(layer_idx, c_kv, k_pe, start_pos=0)

    q_nope = torch.randn((1, h_q, 1, d_c), dtype=torch.float32) * 0.3
    q_pe = torch.randn((1, h_q, 1, d_rope), dtype=torch.float32) * 0.3
    q_idx = torch.randn((1, 1, 4, 128), dtype=torch.float32) * 0.3
    scaling = 1.0 / math.sqrt(float(d_c + d_rope))

    out_full = cache_short.attend(0, q_nope, q_pe, scaling=scaling)
    out_reindex = cache_short.attend(1, q_nope, q_pe, scaling=scaling, q_idx=q_idx)
    out_reuse = cache_short.attend(2, q_nope, q_pe, scaling=scaling)

    assert cache_short.reuse_source_for_layer(2) == 1
    assert (out_full - out_reindex).abs().max().item() <= 1e-5
    assert torch.equal(out_reindex, out_reuse)

    # Case B: seq_len > top_k_blocks * page_size -> REINDEX selects top-K and REUSE matches REINDEX bit-exactly.
    seq_long = 260
    cache_long = MLALatentFP4Cache(
        num_layers=2,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=512,
        page_size=page_size,
        group_size=16,
        top_k_blocks=16,
        n_sink_blocks=2,
        n_local_blocks=4,
        d_pool=128,
        layer_csa2_modes=[CSA2_REINDEX, CSA2_REUSE],
        kv_tier="vram",
        device="cpu",
    )
    c_long = torch.randn((1, seq_long, d_c), dtype=torch.float32) * 0.5
    kpe_long = torch.randn((1, seq_long, d_rope), dtype=torch.float32) * 0.5
    cache_long.write_range(0, c_long, kpe_long, start_pos=0)
    cache_long.write_range(1, c_long, kpe_long, start_pos=0)

    q_nope_m4 = torch.randn((1, h_q, 4, d_c), dtype=torch.float32) * 0.3
    q_pe_m4 = torch.randn((1, h_q, 4, d_rope), dtype=torch.float32) * 0.3
    q_idx_m4 = torch.randn((1, 4, 4, 128), dtype=torch.float32) * 0.3
    q_pos_m4 = torch.arange(seq_long - 4, seq_long, dtype=torch.int32).unsqueeze(0)

    out_l0 = cache_long.attend(0, q_nope_m4, q_pe_m4, scaling=scaling, q_idx=q_idx_m4, q_pos=q_pos_m4)
    # Layer 1 uses CSA2_REUSE without passing q_idx at all!
    out_l1 = cache_long.attend(1, q_nope_m4, q_pe_m4, scaling=scaling, q_pos=q_pos_m4)
    assert torch.equal(out_l0, out_l1)


# 5. kv_tier="pinned_ram" Staging Exact Numerical Parity vs kv_tier="vram"


@pytest.mark.parametrize("m_q", [1, 4])
def test_sparse_r4kv_pinned_ram_tier_exact_parity(m_q: int) -> None:
    torch.manual_seed(999 + m_q)
    seq_len = 259  # Non-divisible by page_size=4
    head_dim = 128
    n_kv_heads = 2
    n_q_heads = 8
    top_k_blocks = 16

    kwargs = dict(
        num_layers=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=512,
        rate="r4v4",
        page_size=4,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=64,
        device="cpu",
        dtype=torch.float32,
        layer_csa2_modes=[CSA2_REINDEX, CSA2_REUSE],
    )
    cache_vram = SparseR4KVCache(kv_tier="vram", **kwargs)
    cache_ram = SparseR4KVCache(kv_tier="pinned_ram", **kwargs)

    k = torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.5
    k_idx = torch.randn((1, seq_len, 1, 64), dtype=torch.float32)

    for layer_idx in range(2):
        # Multi-chunk writes (prefill + incremental decode appends)
        cache_vram.write_range(layer_idx, k[:, :, :250, :], v[:, :, :250, :], start_pos=0, k_idx=k_idx[:, :250])
        cache_vram.write_range(layer_idx, k[:, :, 250:, :], v[:, :, 250:, :], start_pos=250, k_idx=k_idx[:, 250:])
        cache_ram.write_range(layer_idx, k[:, :, :250, :], v[:, :, :250, :], start_pos=0, k_idx=k_idx[:, :250])
        cache_ram.write_range(layer_idx, k[:, :, 250:, :], v[:, :, 250:, :], start_pos=250, k_idx=k_idx[:, 250:])

    q = torch.randn((1, n_q_heads, m_q, head_dim), dtype=torch.float32) * 0.4
    q_idx = torch.randn((1, m_q, 4, 64), dtype=torch.float32)
    q_pos = torch.arange(seq_len - m_q, seq_len, dtype=torch.int32).unsqueeze(0)
    gate = torch.randn((1, n_q_heads, m_q, 1), dtype=torch.float32)

    out_vram_0 = cache_vram.attend_sparse(0, q, q_idx=q_idx, q_pos=q_pos, attn_gate=gate)
    out_ram_0 = cache_ram.attend_sparse(0, q, q_idx=q_idx, q_pos=q_pos, attn_gate=gate)
    assert torch.equal(out_vram_0, out_ram_0)

    # Layer 1 uses CSA2_REUSE across both tiers
    out_vram_1 = cache_vram.attend_sparse(1, q, q_pos=q_pos, attn_gate=gate)
    out_ram_1 = cache_ram.attend_sparse(1, q, q_pos=q_pos, attn_gate=gate)
    assert torch.equal(out_vram_1, out_ram_1)

    ram_stats = cache_ram.memory_stats()
    vram_stats = cache_vram.memory_stats()
    assert ram_stats["host_ram_bytes"] > 0
    assert vram_stats["host_ram_bytes"] == 0
    assert ram_stats["vram_bytes"] < vram_stats["vram_bytes"]
    assert 0 < cache_ram.last_staged_block_count <= top_k_blocks * m_q


@pytest.mark.parametrize("m_q", [1, 4])
def test_mla_fp4_pinned_ram_tier_exact_parity(m_q: int) -> None:
    torch.manual_seed(1234 + m_q)
    seq_len = 245
    d_c = 512
    d_rope = 64
    h_q = 4
    top_k_blocks = 16

    kwargs = dict(
        num_layers=3,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=512,
        page_size=4,
        group_size=16,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=2,
        n_local_blocks=4,
        d_pool=128,
        device="cpu",
        layer_csa2_modes=[CSA2_FULL, CSA2_REINDEX, CSA2_REUSE],
    )
    cache_vram = MLALatentFP4Cache(kv_tier="vram", **kwargs)
    cache_ram = MLALatentFP4Cache(kv_tier="pinned_ram", **kwargs)

    c_kv = torch.randn((1, seq_len, d_c), dtype=torch.float32) * 0.4
    k_pe = torch.randn((1, seq_len, d_rope), dtype=torch.float32) * 0.4
    for layer_idx in range(3):
        cache_vram.write_range(layer_idx, c_kv, k_pe, start_pos=0)
        cache_ram.write_range(layer_idx, c_kv, k_pe, start_pos=0)

    q_nope = torch.randn((1, h_q, m_q, d_c), dtype=torch.float32) * 0.3
    q_pe = torch.randn((1, h_q, m_q, d_rope), dtype=torch.float32) * 0.3
    q_idx = torch.randn((1, m_q, 4, 128), dtype=torch.float32) * 0.3
    q_pos = torch.arange(seq_len - m_q, seq_len, dtype=torch.int32).unsqueeze(0)
    gate = torch.randn((1, h_q, m_q, d_c), dtype=torch.float32)

    for layer_idx in range(3):
        qi = q_idx if layer_idx == 1 else None
        out_v = cache_vram.attend(layer_idx, q_nope, q_pe, q_idx=qi, q_pos=q_pos, attn_gate=gate)
        out_r = cache_ram.attend(layer_idx, q_nope, q_pe, q_idx=qi, q_pos=q_pos, attn_gate=gate)
        assert torch.equal(out_v, out_r), f"pinned_ram parity mismatch at layer {layer_idx}"

    ram_stats = cache_ram.memory_stats()
    vram_stats = cache_vram.memory_stats()
    assert ram_stats["host_ram_bytes"] > 0
    assert ram_stats["vram_bytes"] < vram_stats["vram_bytes"]
    assert 0 < cache_ram.last_staged_block_count <= top_k_blocks * m_q


# 6. CUDA Source Integrity, ASCII Hygiene, and Balanced Delimiters


def test_cuda_tu_ascii_and_exports() -> None:
    cuh_path = _REPO_ROOT / "mate" / "csrc" / "mate_sparse_r4kv.cuh"
    cu_path = _REPO_ROOT / "mate" / "csrc" / "mate_sparse_r4kv.cu"
    assert cuh_path.is_file()
    assert cu_path.is_file()

    expected_symbols = [
        "namespace mate_sparse_kv",
        "register_sparse_kv_ops",
        "mate_cuda_qsa_hytopk_select",
        "mate_cuda_r4kv_sparse_block_decode",
        "mate_cuda_mla_indexpool_select",
        "mate_cuda_mla_sparse_decode",
        "mate_cuda_mla_fp4_pack",
        "mate_cuda_mla_fp4_decode",
    ]
    for path in (cuh_path, cu_path):
        raw = path.read_bytes()
        assert all(b < 128 for b in raw), f"non-ASCII byte detected in {path}"
        text = raw.decode("ascii")
        for sym in expected_symbols:
            assert sym in text, f"missing symbol {sym} in {path}"

        # Balanced delimiter check ignoring comments and string literals.
        stack: list[str] = []
        pairs = {"}": "{", ")": "(", "]": "["}
        in_str = False
        in_line_comment = False
        in_block_comment = False
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            nxt = text[i + 1] if i + 1 < n else ""
            if in_line_comment:
                if ch == "\n":
                    in_line_comment = False
                i += 1
                continue
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 2
                continue
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch in "{([":
                stack.append(ch)
            elif ch in "})]":
                assert stack and stack[-1] == pairs[ch], f"unbalanced {ch} in {path}"
                stack.pop()
            i += 1
        assert not stack, f"unclosed delimiters {stack} in {path}"

    # Verify has_sparse_kv_ops returns a clean bool without throwing on CPU-only environments.
    assert isinstance(has_sparse_kv_ops(), bool)


def test_sparse_kv_partial_page_crop_and_causal_verify_boundary() -> None:
    """Partial-page crop and multi-query verify across a page boundary match sequential M=1."""
    torch.manual_seed(2026)
    page_size = 4
    n_tok = 36

    # 1. SparseR4KVCache: write 32 tokens, write 3 drafts [32,33,34], crop to 33, overwrite [33,34,35].
    c_seq = SparseR4KVCache(
        num_layers=1, n_kv_heads=2, head_dim=32, max_seq_len=64,
        page_size=page_size, h_idx_k=1, d_idx=16,
        top_k_blocks=6, n_sink_blocks=1, n_local_blocks=2, device="cpu",
    )
    c_spec = SparseR4KVCache(
        num_layers=1, n_kv_heads=2, head_dim=32, max_seq_len=64,
        page_size=page_size, h_idx_k=1, d_idx=16,
        top_k_blocks=6, n_sink_blocks=1, n_local_blocks=2, device="cpu",
    )
    k_all = torch.randn((1, 2, n_tok, 32), dtype=torch.float32)
    v_all = torch.randn((1, 2, n_tok, 32), dtype=torch.float32)
    k_rej = torch.randn((1, 2, 2, 32), dtype=torch.float32) * 5.0
    v_rej = torch.randn((1, 2, 2, 32), dtype=torch.float32) * 5.0

    c_seq.write_range(0, k_all[:, :, :35], v_all[:, :, :35], start_pos=0)
    c_spec.write_range(0, k_all[:, :, :32], v_all[:, :, :32], start_pos=0)
    c_spec.write_range(
        0,
        torch.cat([k_all[:, :, 32:33], k_rej], dim=2),
        torch.cat([v_all[:, :, 32:33], v_rej], dim=2),
        start_pos=32,
    )
    c_spec.crop(33)
    c_spec.write_range(0, k_all[:, :, 33:35], v_all[:, :, 33:35], start_pos=33)
    assert torch.equal(c_seq.k_blk_summary[0][0, :9], c_spec.k_blk_summary[0][0, :9])

    # Cross page boundary [30, 31, 32] (blocks 7 and 8): query at pos 30 must match seq_len=31.
    q_idx = torch.randn((1, 3, 2, 16), dtype=torch.float32)
    q_pos = torch.tensor([30, 31, 32], dtype=torch.int32)
    sel_multi, _ = c_spec.select_blocks(0, q_idx, q_pos=q_pos)
    for qi, p in enumerate((30, 31, 32)):
        sel_one, _ = c_spec.select_blocks(0, q_idx[:, qi : qi + 1], q_pos=torch.tensor([p], dtype=torch.int32))
        assert torch.equal(sel_multi[:, qi : qi + 1], sel_one)

    # 2. MLALatentFP4Cache: same partial-page crop + page-boundary check.
    m_seq = MLALatentFP4Cache(
        num_layers=1, d_c=32, d_rope=16, max_seq_len=64,
        page_size=page_size, top_k_blocks=6, n_sink_blocks=1, n_local_blocks=2, device="cpu",
    )
    m_spec = MLALatentFP4Cache(
        num_layers=1, d_c=32, d_rope=16, max_seq_len=64,
        page_size=page_size, top_k_blocks=6, n_sink_blocks=1, n_local_blocks=2, device="cpu",
    )
    c_all = torch.randn((1, n_tok, 32), dtype=torch.float32)
    pe_all = torch.randn((1, n_tok, 16), dtype=torch.float32)
    c_rej = torch.randn((1, 2, 32), dtype=torch.float32) * 5.0
    pe_rej = torch.randn((1, 2, 16), dtype=torch.float32) * 5.0

    m_seq.write_range(0, c_all[:, :35], pe_all[:, :35], start_pos=0)
    m_spec.write_range(0, c_all[:, :32], pe_all[:, :32], start_pos=0)
    m_spec.write_range(
        0,
        torch.cat([c_all[:, 32:33], c_rej], dim=1),
        torch.cat([pe_all[:, 32:33], pe_rej], dim=1),
        start_pos=32,
    )
    m_spec.crop(33)
    m_spec.write_range(0, c_all[:, 33:35], pe_all[:, 33:35], start_pos=33)
    assert torch.equal(m_seq.k_pool_summary[0][0, :9], m_spec.k_pool_summary[0][0, :9])

    mq_idx = torch.randn((1, 3, 1, 32), dtype=torch.float32)
    mq_pe = torch.randn((1, 3, 1, 16), dtype=torch.float32)
    msel_multi, _ = m_spec.select_blocks(0, mq_idx, q_pe_idx=mq_pe, q_pos=q_pos)
    for qi, p in enumerate((30, 31, 32)):
        msel_one, _ = m_spec.select_blocks(
            0, mq_idx[:, qi : qi + 1], q_pe_idx=mq_pe[:, qi : qi + 1],
            q_pos=torch.tensor([p], dtype=torch.int32),
        )
        assert torch.equal(msel_multi[:, qi : qi + 1], msel_one)

