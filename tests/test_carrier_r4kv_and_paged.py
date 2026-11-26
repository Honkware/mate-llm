"""Unit tests for Carrier-R4KV, Dual-Residual Q, ForkAttention, PagedR4KV, and ResidualQuant."""
from __future__ import annotations

import math
from typing import Sequence

import pytest
import torch
import torch.nn.functional as F

from mate import cuda_ext
from mate._protocols import KVCacheProtocol, PagePoolProtocol
from mate.cuda_ext import _ops_kv
from mate.static_kv import (
    PagedR4KVCache,
    ResidualQuantLoopKVCache,
    StaticR4KVCache,
    _r4_dequantize_unpack_torch,
    _r4_quantize_pack_torch,
    apply_rope_split_half,
    carrier_kv_recurrence_dots,
    dual_residual_dequantize_q,
    dual_residual_quantize_q,
)


class _MockPagePool:
    """In-memory PagePoolProtocol mock with free pages and evictable donor pages."""

    def __init__(self, total_pages: int, donatable_pages: Sequence[int] = ()) -> None:
        self.total_pages = int(total_pages)
        self._donatable = list(donatable_pages)
        don_set = set(self._donatable)
        # Allocate high block IDs first to exercise non-contiguous physical page indices.
        self._free = [i for i in range(total_pages - 1, -1, -1) if i not in don_set]
        self._allocated: dict[int, str] = {}
        self.alloc_calls = 0
        self.evict_calls = 0
        self.free_calls = 0

    def alloc_pages(self, n: int, owner: str, priority: float) -> list[int]:
        del priority
        self.alloc_calls += 1
        take = min(int(n), len(self._free))
        out = [self._free.pop() for _ in range(take)]
        for pid in out:
            self._allocated[pid] = owner
        return out

    def free_pages(self, page_ids: Sequence[int]) -> None:
        self.free_calls += 1
        for pid in page_ids:
            p = int(pid)
            assert p in self._allocated, f"double-free or unallocated page {p}"
            del self._allocated[p]
            self._free.append(p)

    def evict_donatable_pages(self, n: int, requester: str) -> list[int]:
        self.evict_calls += 1
        take = min(int(n), len(self._donatable))
        out = [self._donatable.pop(0) for _ in range(take)]
        for pid in out:
            self._allocated[pid] = requester
        return out

    def stats(self) -> dict[str, int]:
        return {
            "total_pages": self.total_pages,
            "free_pages": len(self._free),
            "allocated_pages": len(self._allocated),
            "donatable_pages": len(self._donatable),
        }


def _make_inv_freq(rope_dim: int, base: float = 10000.0) -> torch.Tensor:
    half = rope_dim // 2
    idx = torch.arange(half, dtype=torch.float32)
    return 1.0 / (base ** (2.0 * idx / float(rope_dim)))


def _snr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    sig = float((ref.to(torch.float32) ** 2).mean().item())
    err = float(((ref.to(torch.float32) - est.to(torch.float32)) ** 2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


# ---------------------------------------------------------------------------
# 1. Carrier-R4KV zero-memory complex recurrence & pre-RoPE carrier stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rope_dim", [128, 64])
def test_carrier_kv_recurrence_32k_exactness_and_rsqrt_drift(rope_dim: int) -> None:
    torch.manual_seed(17)
    seq_len = 32768
    h_q, h_kv, head_dim = 4, 2, 128
    inv_freq = _make_inv_freq(rope_dim, base=10000.0)

    q_post = torch.randn((h_q, head_dim), dtype=torch.float32)
    carrier_bk = torch.randn((h_kv, head_dim), dtype=torch.float32) * 3.0

    # Zero-memory recurrence with rsqrt renorm every 64 steps.
    dots_rec = carrier_kv_recurrence_dots(
        q_post,
        carrier_bk,
        inv_freq,
        seq_len=seq_len,
        start_pos=0,
        stride=1,
        renorm_every=64,
        include_nope=True,
    )
    assert dots_rec.shape == (h_q, seq_len)

    # Compare against explicit RoPE(t, b_K) across sampled checkpoints up to t = 32767.
    checkpoints = torch.tensor(
        [0, 1, 63, 64, 65, 255, 1024, 4096, 8192, 16384, 32000, 32767],
        dtype=torch.long,
    )
    b_gqa = carrier_bk.repeat_interleave(h_q // h_kv, dim=0)  # [H_q, D]
    b_at_t = apply_rope_split_half(
        b_gqa.unsqueeze(1).expand(h_q, checkpoints.numel(), head_dim),
        checkpoints.unsqueeze(0),
        inv_freq,
    )
    dots_exact = torch.einsum("hd,htd->ht", q_post, b_at_t)
    scale = 1.0 / math.sqrt(head_dim)
    max_raw_err = float((dots_rec[:, checkpoints] - dots_exact).abs().max().item())
    max_logit_err = max_raw_err * scale
    rel_err = max_raw_err / max(float(dots_exact.abs().max().item()), 1e-6)
    # Over 32,768 sequential FP32 complex multiplies (worst-case stride=1),
    # scaled attention logit error stays < 3e-3 and relative error < 1e-3.
    assert max_logit_err < 3e-3, f"32K stride=1 logit drift too large (rope_dim={rope_dim}): {max_logit_err}"
    assert rel_err < 1e-3, f"32K stride=1 relative drift too large (rope_dim={rope_dim}): {rel_err}"

    # Also verify CUDA warp stride=4 recurrence across 32K positions.
    dots_rec_s4 = carrier_kv_recurrence_dots(
        q_post,
        carrier_bk,
        inv_freq,
        seq_len=seq_len,
        start_pos=0,
        stride=4,
        renorm_every=64,
        include_nope=True,
    )
    ck_s4 = (checkpoints // 4) * 4
    b_at_s4 = apply_rope_split_half(
        b_gqa.unsqueeze(1).expand(h_q, ck_s4.numel(), head_dim),
        ck_s4.unsqueeze(0),
        inv_freq,
    )
    dots_exact_s4 = torch.einsum("hd,htd->ht", q_post, b_at_s4)
    logit_err_s4 = float((dots_rec_s4[:, ck_s4 // 4] - dots_exact_s4).abs().max().item()) * scale
    assert logit_err_s4 < 1.5e-3, f"32K stride=4 logit drift too large: {logit_err_s4}"

    # Verify rsqrt renormalization prevents unit-circle amplitude drift vs unrenormalized recurrence.
    theta = inv_freq
    c_no = torch.ones_like(theta)
    s_no = torch.zeros_like(theta)
    c_rn = torch.ones_like(theta)
    s_rn = torch.zeros_like(theta)
    cs = torch.cos(theta)
    ss = torch.sin(theta)
    for step in range(seq_len):
        nc = c_no * cs - s_no * ss
        ns = s_no * cs + c_no * ss
        c_no, s_no = nc, ns
        nc2 = c_rn * cs - s_rn * ss
        ns2 = s_rn * cs + c_rn * ss
        if (step + 1) % 64 == 0:
            inv_r = torch.rsqrt(nc2 * nc2 + ns2 * ns2)
            nc2 = nc2 * inv_r
            ns2 = ns2 * inv_r
        c_rn, s_rn = nc2, ns2
    amp_err_renorm = float(((c_rn * c_rn + s_rn * s_rn) - 1.0).abs().max().item())
    amp_err_raw = float(((c_no * c_no + s_no * s_no) - 1.0).abs().max().item())
    assert amp_err_renorm < 1e-5
    assert amp_err_renorm <= amp_err_raw + 1e-7

    # Partial-RoPE softmax invariance: omitting q_nope^T b_nope changes logits by a constant
    # across all t, so softmax weights must match identically.
    if rope_dim < head_dim:
        dots_no_nope = carrier_kv_recurrence_dots(
            q_post,
            carrier_bk,
            inv_freq,
            seq_len=256,
            renorm_every=64,
            include_nope=False,
        )
        dots_with_nope = carrier_kv_recurrence_dots(
            q_post,
            carrier_bk,
            inv_freq,
            seq_len=256,
            renorm_every=64,
            include_nope=True,
        )
        scale = 1.0 / math.sqrt(head_dim)
        w_no = F.softmax(dots_no_nope * scale, dim=-1)
        w_with = F.softmax(dots_with_nope * scale, dim=-1)
        assert float((w_no - w_with).abs().max().item()) < 1e-6


def test_carrier_r4kv_pre_rope_stripping_improves_quant_accuracy() -> None:
    torch.manual_seed(42)
    h_q, h_kv, head_dim, seq_len = 4, 2, 128, 64
    inv_freq = _make_inv_freq(head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    # Pre-RoPE keys with strong persistent channel carrier b_K plus smaller token residual.
    true_carrier = torch.randn((1, h_kv, 1, head_dim), dtype=torch.float32) * 8.0
    k_pre = true_carrier + torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32) * 0.6
    v = torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32)
    positions = torch.arange(seq_len, dtype=torch.long)
    k_post = apply_rope_split_half(k_pre, positions.unsqueeze(0).unsqueeze(0), inv_freq)

    q_pre = torch.randn((1, h_q, 1, head_dim), dtype=torch.float32)
    q_post = apply_rope_split_half(q_pre, torch.tensor([seq_len - 1]), inv_freq)

    # Exact FP32 reference decode attention.
    k_gqa = k_post.repeat_interleave(h_q // h_kv, dim=1)
    v_gqa = v.repeat_interleave(h_q // h_kv, dim=1)
    ref_out = F.scaled_dot_product_attention(q_post, k_gqa, v_gqa, scale=scale)

    # Baseline 2-bit R4KV without carrier stripping.
    base_cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate="r2v2",
        device="cpu",
        dtype=torch.float32,
        carrier_enabled=False,
    )
    base_cache.write_range(0, k_post, v, start_pos=0)
    base_out = base_cache.attend_m_graph(
        0, q_post, torch.tensor([seq_len - 1]), torch.tensor([seq_len]), scaling=scale
    )

    # Carrier-R4KV with pre-RoPE carrier extraction & stripping.
    carrier_cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate="r2v2",
        device="cpu",
        dtype=torch.float32,
        carrier_enabled=True,
        rope_inv_freq=inv_freq,
    )
    ptr_before = carrier_cache.carrier_bk[0].data_ptr()
    carrier_cache.extract_carrier(0, k_pre)
    # In-place copy keeps static address for CUDA Graphs.
    assert carrier_cache.carrier_bk[0].data_ptr() == ptr_before
    carrier_cache.write_range(0, k_pre, v, start_pos=0, k_is_pre_rope=True)
    carrier_out = carrier_cache.attend_m_graph(
        0, q_post, torch.tensor([seq_len - 1]), torch.tensor([seq_len]), scaling=scale
    )

    base_mse = float(((base_out - ref_out) ** 2).mean().item())
    carrier_mse = float(((carrier_out - ref_out) ** 2).mean().item())
    assert carrier_mse < base_mse * 0.35, (
        f"Carrier-R4KV should sharply reduce 2-bit attention error: "
        f"base_mse={base_mse:.6f}, carrier_mse={carrier_mse:.6f}"
    )


# ---------------------------------------------------------------------------
# 2. BitDecoding Dual-Residual Q quantization logit error reduction
# ---------------------------------------------------------------------------


def test_dual_residual_q_reduces_logit_error_below_1_pct() -> None:
    torch.manual_seed(7)
    n_trials = 64
    dim = 128

    # Queries with realistic outlier spikes inside 16-element quantization blocks:
    # single-pass INT8 sacrifices precision on non-outlier coordinates, creating large
    # dot-product errors when keys align with the smaller coordinates.
    q = torch.randn((n_trials, dim), dtype=torch.float32) * 0.08
    # Inject strong outlier in element 0 of each 16-element block.
    q[:, 0::16] = torch.randn((n_trials, dim // 16), dtype=torch.float32) * 40.0

    # Quantize K to 4-bit R4KV levels and zero out the outlier slots so dot product lives
    # in the non-outlier subspace where single-pass INT8 suffers severe step quantization.
    k = torch.randn((n_trials, dim), dtype=torch.float32)
    k[:, 0::16] = 0.0
    k_pk, k_sc = _r4_quantize_pack_torch(k, bits=4, padded_dim=dim)
    k_q = _r4_dequantize_unpack_torch(k_pk, k_sc, bits=4, head_dim=dim, padded_dim=dim)
    # Work in the post-FWHT block space where dp4a executes.
    q_hi, sc_hi, q_lo, sc_lo = dual_residual_quantize_q(q, block_size=16)

    # Single-pass INT8 reconstruction (only q_hi * sc_hi).
    q_single = (
        q_hi.to(torch.float32).reshape(n_trials, dim // 16, 16) * sc_hi.unsqueeze(-1)
    ).reshape(n_trials, dim)
    # Dual-residual reconstruction (q_hi * sc_hi + q_lo * sc_lo).
    q_dual = dual_residual_dequantize_q(q_hi, sc_hi, q_lo, sc_lo, block_size=16)

    # Use raw k (aligned to non-outlier coordinates) and quantized k_q for dot products.
    for k_vec in (k, k_q):
        exact_dot = (q * k_vec).sum(dim=-1)
        single_dot = (q_single * k_vec).sum(dim=-1)
        dual_dot = (q_dual * k_vec).sum(dim=-1)
        denom = exact_dot.abs().clamp(min=0.5)
        rel_err_single = float(((single_dot - exact_dot).abs() / denom).mean().item())
        rel_err_dual = float(((dual_dot - exact_dot).abs() / denom).mean().item())
        assert rel_err_dual < 0.01, f"Dual-Res Q error must be < 1%, got {rel_err_dual:.4%}"
        if k_vec is k:
            assert rel_err_single > 0.10, f"Expected single-pass INT8 error > 10%, got {rel_err_single:.4%}"
        assert rel_err_dual < rel_err_single * 0.05


# ---------------------------------------------------------------------------
# 3. Flide ForkAttention multi-token tree verify (CPU exactness)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pass_tree_kv", [True, False])
@pytest.mark.parametrize("use_carrier", [False, True])
def test_fork_attention_tree_verify_cpu(pass_tree_kv: bool, use_carrier: bool) -> None:
    torch.manual_seed(101)
    h_q, h_kv, head_dim = 4, 2, 64
    pref_len = 24
    m_tok = 8
    scale = 1.0 / math.sqrt(head_dim)
    inv_freq = _make_inv_freq(head_dim)

    # Branching speculation tree (M = 8):
    #   0 (root) -> 1 -> 2 -> 3
    #   0 (root) -> 4 -> 5
    #   0 (root) -> 4 -> 6 -> 7
    parents = [-1, 0, 1, 2, 0, 4, 4, 6]
    depths = [0, 1, 2, 3, 1, 2, 2, 3]
    mask_bits = []
    for i in range(m_tok):
        bits = 0
        cur = i
        while cur != -1:
            bits |= 1 << cur
            cur = parents[cur]
        mask_bits.append(bits)
    ancestor_mask = torch.tensor(mask_bits, dtype=torch.int32)
    tree_pos = torch.tensor([pref_len + d for d in depths], dtype=torch.int64)

    carrier_offset = torch.randn((1, h_kv, 1, head_dim), dtype=torch.float32) * (4.0 if use_carrier else 0.0)
    k_pref_pre = carrier_offset + torch.randn((1, h_kv, pref_len, head_dim), dtype=torch.float32)
    v_pref = torch.randn((1, h_kv, pref_len, head_dim), dtype=torch.float32)
    k_tree_pre = carrier_offset + torch.randn((1, h_kv, m_tok, head_dim), dtype=torch.float32)
    v_tree = torch.randn((1, h_kv, m_tok, head_dim), dtype=torch.float32)

    pref_positions = torch.arange(pref_len, dtype=torch.long)
    k_pref_post = apply_rope_split_half(k_pref_pre, pref_positions.unsqueeze(0).unsqueeze(0), inv_freq)
    k_tree_post = apply_rope_split_half(k_tree_pre, tree_pos.unsqueeze(0).unsqueeze(0), inv_freq)
    q_tree = torch.randn((1, h_q, m_tok, head_dim), dtype=torch.float32)

    cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=64,
        rate="r4v4",
        device="cpu",
        dtype=torch.float32,
        carrier_enabled=use_carrier,
        rope_inv_freq=inv_freq if use_carrier else None,
    )
    if use_carrier:
        cache.extract_carrier(0, k_pref_pre)
        cache.write_range(0, k_pref_pre, v_pref, start_pos=0, k_is_pre_rope=True)
    else:
        cache.write_range(0, k_pref_post, v_pref, start_pos=0)

    if pass_tree_kv:
        out = cache.tree_verify_attend(
            0,
            q_tree,
            prefix_len=pref_len,
            scaling=scale,
            ancestor_mask=ancestor_mask,
            k_tree=k_tree_post,
            v_tree=v_tree,
            tree_pos=tree_pos,
        )
        k_pref_rec = cache._restore_carrier_keys(
            0,
            cache._unpack_prefix(cache.k_packed[0], cache.k_scales[0], pref_len, cache.k_bits),
            start_pos=0,
        )
        v_pref_rec = cache._unpack_prefix(cache.v_packed[0], cache.v_scales[0], pref_len, cache.v_bits)
        k_all = torch.cat((k_pref_rec, k_tree_post), dim=2)
        v_all = torch.cat((v_pref_rec, v_tree), dim=2)
    else:
        # Pack tree tokens directly into slots [pref_len .. pref_len + M - 1].
        if use_carrier:
            # Strip carrier at tree_pos then pack into slots.
            k_tree_stripped = apply_rope_split_half(
                k_tree_pre - cache.carrier_bk[0].unsqueeze(0).unsqueeze(2),
                tree_pos.unsqueeze(0).unsqueeze(0),
                inv_freq,
            )
            kp, ks = _r4_quantize_pack_torch(k_tree_stripped, cache.k_bits, cache.padded_dim)
            vp, vs = _r4_quantize_pack_torch(v_tree, cache.v_bits, cache.padded_dim)
            cache.k_packed[0][:, :, pref_len : pref_len + m_tok, :] = kp
            cache.k_scales[0][:, :, pref_len : pref_len + m_tok, :] = ks
            cache.v_packed[0][:, :, pref_len : pref_len + m_tok, :] = vp
            cache.v_scales[0][:, :, pref_len : pref_len + m_tok, :] = vs
        else:
            cache.write_range(0, k_tree_post, v_tree, start_pos=pref_len)

        out = cache.tree_verify_attend(
            0,
            q_tree,
            prefix_len=pref_len,
            scaling=scale,
            ancestor_mask=ancestor_mask,
            tree_pos=tree_pos,
        )
        k_pref_rec = cache._restore_carrier_keys(
            0,
            cache._unpack_prefix(cache.k_packed[0], cache.k_scales[0], pref_len, cache.k_bits),
            start_pos=0,
        )
        v_pref_rec = cache._unpack_prefix(cache.v_packed[0], cache.v_scales[0], pref_len, cache.v_bits)
        kt_rec, vt_rec = cache.unpack_slots(0, torch.arange(pref_len, pref_len + m_tok))
        if use_carrier:
            bk_t = apply_rope_split_half(
                cache.carrier_bk[0].unsqueeze(0).unsqueeze(2).expand_as(kt_rec),
                tree_pos.unsqueeze(0).unsqueeze(0),
                inv_freq,
            )
            kt_rec = kt_rec + bk_t
        k_all = torch.cat((k_pref_rec, kt_rec), dim=2)
        v_all = torch.cat((v_pref_rec, vt_rec), dim=2)

    # Build explicit boolean mask [1, 1, M, pref_len + M] and run reference FP32 SDPA.
    full_mask = torch.zeros((m_tok, pref_len + m_tok), dtype=torch.bool)
    full_mask[:, :pref_len] = True
    for i in range(m_tok):
        for j in range(m_tok):
            if (mask_bits[i] >> j) & 1:
                full_mask[i, pref_len + j] = True
    k_gqa = k_all.repeat_interleave(h_q // h_kv, dim=1)
    v_gqa = v_all.repeat_interleave(h_q // h_kv, dim=1)
    ref = F.scaled_dot_product_attention(
        q_tree, k_gqa, v_gqa, attn_mask=full_mask.view(1, 1, m_tok, pref_len + m_tok), scale=scale
    )
    assert float((out - ref).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. PagedR4KVCache protocol, PagePoolProtocol lifecycle & StaticR4KV parity
# ---------------------------------------------------------------------------


def test_paged_r4kv_protocol_and_page_pool_lifecycle() -> None:
    pool = _MockPagePool(total_pages=8, donatable_pages=[1, 3])
    assert isinstance(pool, PagePoolProtocol)

    paged = PagedR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=128,
        rate="r4v4",
        page_size=16,
        max_batch_size=2,
        device="cpu",
        dtype=torch.float32,
        page_pool=pool,
    )
    assert isinstance(paged, KVCacheProtocol)
    assert paged.supports_paged is True

    static = StaticR4KVCache(
        num_layers=2, n_kv_heads=2, head_dim=64, max_seq_len=128, rate="r4v4", device="cpu"
    )
    assert isinstance(static, KVCacheProtocol)
    assert static.supports_paged is False

    # Sequence 0 requests 6 blocks (96 tokens) -> uses all 6 free pages.
    paged.ensure_blocks(seq_id=0, num_tokens=96)
    assert paged.allocated_block_count() == 6
    assert pool.stats()["free_pages"] == 0
    assert pool.evict_calls == 0

    # Sequence 1 requests 2 blocks (20 tokens) -> triggers evict_donatable_pages!
    paged.ensure_blocks(seq_id=1, num_tokens=20)
    assert pool.evict_calls == 1
    assert paged.allocated_block_count() == 8
    assert pool.stats()["allocated_pages"] == 8
    assert pool.stats()["donatable_pages"] == 0

    # Requesting one more block must raise RuntimeError cleanly without leaking pages.
    with pytest.raises(RuntimeError, match="PagePool exhausted"):
        paged.ensure_blocks(seq_id=1, num_tokens=40)
    assert pool.stats()["allocated_pages"] == 8

    # Crop sequence 0 from 96 -> 30 tokens (keeps 2 blocks, frees 4 blocks back to pool).
    paged.seq_lens[0] = 96
    paged.crop(30, seq_id=0)
    assert int(paged.seq_lens[0].item()) == 30
    assert paged.allocated_block_count() == 4
    assert pool.stats()["free_pages"] == 4
    assert (paged.block_table[0, 2:6] == -1).all()

    # Reset releases every block back to the PagePool.
    paged.reset()
    assert paged.allocated_block_count() == 0
    assert pool.stats()["allocated_pages"] == 0
    assert pool.stats()["free_pages"] == 8


@pytest.mark.parametrize("rate", ["r4v4", "r4v2", "r2v2"])
@pytest.mark.parametrize("use_carrier", [False, True])
@pytest.mark.parametrize("dual_res_q", [False, True])
def test_paged_r4kv_zero_diff_parity_vs_static_r4kv(
    rate: str, use_carrier: bool, dual_res_q: bool
) -> None:
    torch.manual_seed(2026)
    h_q, h_kv, head_dim = 4, 2, 128
    seq_len = 53  # crosses 4 pages of page_size=16 with partial tail page
    scale = 1.0 / math.sqrt(head_dim)
    inv_freq = _make_inv_freq(head_dim)

    carrier_dc = torch.randn((1, h_kv, 1, head_dim), dtype=torch.float32) * (5.0 if use_carrier else 0.0)
    k_pre = carrier_dc + torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32)
    v = torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32)
    positions = torch.arange(seq_len, dtype=torch.long)
    k_post = apply_rope_split_half(k_pre, positions.unsqueeze(0).unsqueeze(0), inv_freq)
    q = torch.randn((1, h_q, 1, head_dim), dtype=torch.float32)

    # Fragmented mock pool allocates reverse/non-contiguous block IDs.
    pool = _MockPagePool(total_pages=12, donatable_pages=[2, 5, 9])

    static_cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate=rate,
        device="cpu",
        dtype=torch.float32,
        carrier_enabled=use_carrier,
        dual_res_q=dual_res_q,
        rope_inv_freq=inv_freq if use_carrier else None,
    )
    paged_cache = PagedR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate=rate,
        page_size=16,
        max_batch_size=1,
        device="cpu",
        dtype=torch.float32,
        page_pool=pool,
        carrier_enabled=use_carrier,
        dual_res_q=dual_res_q,
        rope_inv_freq=inv_freq if use_carrier else None,
    )

    if use_carrier:
        static_cache.extract_carrier(0, k_pre)
        paged_cache.extract_carrier(0, k_pre)
        static_cache.write_range(0, k_pre, v, start_pos=0, k_is_pre_rope=True)
        paged_cache.write_range(0, k_pre, v, start_pos=0, seq_id=0, k_is_pre_rope=True)
    else:
        static_cache.write_range(0, k_post, v, start_pos=0)
        paged_cache.write_range(0, k_post, v, start_pos=0, seq_id=0)

    out_static = static_cache.attend_m_graph(
        0, q, torch.tensor([seq_len - 1]), torch.tensor([seq_len]), scaling=scale
    )
    out_paged = paged_cache.decode_attend(0, q, scaling=scale)
    assert out_paged.shape == out_static.shape
    max_diff = float((out_paged - out_static).abs().max().item())
    assert max_diff == 0.0, f"Expected 0-diff parity, got {max_diff}"


def test_paged_r4kv_batched_variable_seq_lens() -> None:
    torch.manual_seed(99)
    bsz, h_q, h_kv, head_dim = 4, 4, 2, 64
    seq_lens = [7, 16, 33, 51]
    scale = 1.0 / math.sqrt(head_dim)

    paged = PagedR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=64,
        rate="r4v4",
        page_size=16,
        num_blocks=20,
        max_batch_size=bsz,
        device="cpu",
        dtype=torch.float32,
    )
    q_batch = torch.randn((bsz, h_q, head_dim), dtype=torch.float32)
    ref_outs = []

    for b, sl in enumerate(seq_lens):
        kb = torch.randn((1, h_kv, sl, head_dim), dtype=torch.float32)
        vb = torch.randn((1, h_kv, sl, head_dim), dtype=torch.float32)
        paged.write_range(0, kb, vb, start_pos=0, seq_id=b)

        ref_cache = StaticR4KVCache(
            num_layers=1,
            n_kv_heads=h_kv,
            head_dim=head_dim,
            max_seq_len=64,
            rate="r4v4",
            device="cpu",
            dtype=torch.float32,
        )
        ref_cache.write_range(0, kb, vb, start_pos=0)
        ob = ref_cache.attend_m_graph(
            0, q_batch[b : b + 1].unsqueeze(2), torch.tensor([sl - 1]), torch.tensor([sl]), scaling=scale
        )
        ref_outs.append(ob[0, :, 0, :])

    out_batch = paged.decode_attend(0, q_batch, scaling=scale)
    ref_tensor = torch.stack(ref_outs, dim=0)
    assert out_batch.shape == (bsz, h_q, head_dim)
    assert float((out_batch - ref_tensor).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. ResidualQuant (2610.10381) 2-bit inter-loop KV delta compression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ref_bits", [4, 16])
def test_residual_quant_loop_kv_memory_reduction_and_snr(ref_bits: int) -> None:
    torch.manual_seed(314)
    num_layers, num_loops, h_q, h_kv, head_dim, seq_len = 2, 4, 4, 2, 128, 48
    scale = 1.0 / math.sqrt(head_dim)

    cache = ResidualQuantLoopKVCache(
        num_layers=num_layers,
        num_loops=num_loops,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=64,
        ref_loop_idx=0,
        ref_bits=ref_bits,
        delta_bits=2,
        use_alpha_proj=True,
        device="cpu",
        dtype=torch.float32,
    )
    assert isinstance(cache, KVCacheProtocol)

    # Correlated recurrent loop states (Inkling-2-Mini style): X^(l) = c_l * X^(0) + small delta.
    k_base = torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32)
    v_base = torch.randn((1, h_kv, seq_len, head_dim), dtype=torch.float32)
    cache.write_loop_range(0, 0, k_base, v_base, start_pos=0)

    scales_alpha = [1.0, 0.92, 0.85, 1.08]
    for loop_idx in range(1, num_loops):
        k_l = scales_alpha[loop_idx] * k_base + 0.18 * torch.randn_like(k_base)
        v_l = scales_alpha[loop_idx] * v_base + 0.18 * torch.randn_like(v_base)
        cache.write_loop_range(0, loop_idx, k_l, v_l, start_pos=0)

        k_rec, v_rec = cache.reconstruct_loop_kv(0, loop_idx, length=seq_len)
        snr_res_k = _snr_db(k_l, k_rec)
        snr_res_v = _snr_db(v_l, v_rec)

        # Compare against direct 2-bit quantization of loop l without residual delta.
        kp_dir, ks_dir = _r4_quantize_pack_torch(k_l, bits=2, padded_dim=head_dim)
        k_dir = _r4_dequantize_unpack_torch(kp_dir, ks_dir, bits=2, head_dim=head_dim, padded_dim=head_dim)
        snr_dir_k = _snr_db(k_l, k_dir)

        assert snr_res_k > snr_dir_k + 6.0, (
            f"ResidualQuant 2b loop delta should gain >= 6 dB SNR over direct 2b: "
            f"res={snr_res_k:.2f} dB vs direct={snr_dir_k:.2f} dB"
        )
        assert snr_res_v > 14.0

        # Attention output parity check for loop l.
        q = torch.randn((1, h_q, seq_len, head_dim), dtype=torch.float32)
        attn_res = cache.attend_loop_range(0, loop_idx, q, start_pos=0, scaling=scale)
        attn_ref = F.scaled_dot_product_attention(
            q,
            k_l.repeat_interleave(h_q // h_kv, dim=1),
            v_l.repeat_interleave(h_q // h_kv, dim=1),
            is_causal=True,
            scale=scale,
        )
        assert _snr_db(attn_ref, attn_res) > 15.0

    stats = cache.memory_stats()
    assert stats["memory_reduction_pct"] >= 60.0, (
        f"ResidualQuant loop KV must cut memory >= 60% vs FP16, got {stats['memory_reduction_pct']:.2f}%"
    )
    assert stats["compression_ratio"] >= 2.5


# ---------------------------------------------------------------------------
# 6. torch.library.custom_op FakeTensor registration tests
# ---------------------------------------------------------------------------


def test_new_r4kv_custom_ops_fake_tensor_meta() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q_tree = torch.empty((1, 8, 6, 128), dtype=torch.float32)
        kp = torch.empty((1, 2, 64, 64), dtype=torch.uint8)
        ks = torch.empty((1, 2, 64, 4), dtype=torch.float16)
        vp = torch.empty((1, 2, 64, 64), dtype=torch.uint8)
        vs = torch.empty((1, 2, 64, 4), dtype=torch.float16)
        pref = torch.empty((1,), dtype=torch.int64)
        amask = torch.empty((6,), dtype=torch.int32)

        out_tree = torch.ops.mate.r4kv_tree_verify_attn(
            q_tree, kp, ks, vp, vs, pref, 4, 4, 0.088388, True,
            amask, None, None, None, None, None, True,
        )
        assert tuple(out_tree.shape) == (1, 8, 6, 128)
        assert out_tree.dtype == torch.float32

        k_tok = torch.empty((4, 2, 128), dtype=torch.float16)
        v_tok = torch.empty((4, 2, 128), dtype=torch.float16)
        k_pool_p = torch.empty((16, 2, 16, 64), dtype=torch.uint8)
        k_pool_s = torch.empty((16, 2, 16, 4), dtype=torch.float16)
        v_pool_p = torch.empty((16, 2, 16, 64), dtype=torch.uint8)
        v_pool_s = torch.empty((16, 2, 16, 4), dtype=torch.float16)
        slots = torch.empty((4,), dtype=torch.int32)

        res_w = torch.ops.mate.r4kv_paged_write(
            k_tok, v_tok, k_pool_p, k_pool_s, v_pool_p, v_pool_s,
            slots, 4, 4, 16, None, None, None, None, None, False,
        )
        assert res_w is None

        q_paged = torch.empty((4, 8, 128), dtype=torch.float32)
        bt = torch.empty((4, 8), dtype=torch.int32)
        sl = torch.empty((4,), dtype=torch.int32)
        out_paged = torch.ops.mate.r4kv_paged_decode_attn(
            q_paged, k_pool_p, k_pool_s, v_pool_p, v_pool_s,
            bt, sl, 4, 4, 0.088388, 16, False, None, None, True,
            None, None, None, 128, 16,
        )
        assert tuple(out_paged.shape) == (4, 8, 128)
        assert out_paged.dtype == torch.float32


# ---------------------------------------------------------------------------
# 7. GPU kernel parity tests (skipped automatically on CPU-only devboxes)
# ---------------------------------------------------------------------------


_SKIP_NO_CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and cuda_ext.is_available()),
    reason="CUDA extension not available",
)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("rope_dim", [128, 64])
def test_gpu_carrier_r4kv_and_dual_res_q_parity(rope_dim: int) -> None:
    torch.manual_seed(11)
    device = torch.device("cuda")
    h_q, h_kv, head_dim, seq_len = 8, 2, 128, 96
    scale = 1.0 / math.sqrt(head_dim)
    inv_freq = _make_inv_freq(rope_dim).to(device)

    k_pre = (
        torch.randn((1, h_kv, 1, head_dim), device=device) * 6.0
        + torch.randn((1, h_kv, seq_len, head_dim), device=device) * 0.5
    )
    v = torch.randn((1, h_kv, seq_len, head_dim), device=device)
    q = torch.randn((1, h_q, 1, head_dim), device=device)

    gpu_cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate="r4v4",
        device=device,
        dtype=torch.float32,
        carrier_enabled=True,
        dual_res_q=True,
        rope_inv_freq=inv_freq,
    )
    gpu_cache.extract_carrier(0, k_pre)
    gpu_cache.write_range(0, k_pre, v, start_pos=0, k_is_pre_rope=True)
    out_gpu = gpu_cache.attend_m_graph(
        0,
        q,
        torch.tensor([seq_len - 1], device=device),
        torch.tensor([seq_len], device=device),
        scaling=scale,
    )

    cpu_cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=128,
        rate="r4v4",
        device="cpu",
        dtype=torch.float32,
        carrier_enabled=True,
        dual_res_q=True,
        rope_inv_freq=inv_freq.cpu(),
    )
    cpu_cache.extract_carrier(0, k_pre.cpu())
    cpu_cache.write_range(0, k_pre.cpu(), v.cpu(), start_pos=0, k_is_pre_rope=True)
    out_cpu = cpu_cache.attend_m_graph(
        0, q.cpu(), torch.tensor([seq_len - 1]), torch.tensor([seq_len]), scaling=scale
    )

    max_diff = float((out_gpu.cpu() - out_cpu).abs().max().item())
    assert max_diff < 2e-2, f"GPU Carrier-R4KV + Dual-Res Q diverged from CPU ref: {max_diff}"


@_SKIP_NO_CUDA
def test_gpu_fork_attention_tree_verify_parity() -> None:
    torch.manual_seed(23)
    device = torch.device("cuda")
    h_q, h_kv, head_dim = 8, 2, 128
    pref_len, m_tok = 48, 8
    scale = 1.0 / math.sqrt(head_dim)

    k_pref = torch.randn((1, h_kv, pref_len, head_dim), device=device, dtype=torch.float16)
    v_pref = torch.randn((1, h_kv, pref_len, head_dim), device=device, dtype=torch.float16)
    k_tree = torch.randn((1, h_kv, m_tok, head_dim), device=device, dtype=torch.float32)
    v_tree = torch.randn((1, h_kv, m_tok, head_dim), device=device, dtype=torch.float32)
    q_tree = torch.randn((1, h_q, m_tok, head_dim), device=device, dtype=torch.float32)

    parents = [-1, 0, 1, 2, 0, 4, 4, 6]
    mask_bits = []
    for i in range(m_tok):
        b, cur = 0, i
        while cur != -1:
            b |= 1 << cur
            cur = parents[cur]
        mask_bits.append(b)
    amask = torch.tensor(mask_bits, dtype=torch.int32, device=device)

    gpu_cache = StaticR4KVCache(
        num_layers=1, n_kv_heads=h_kv, head_dim=head_dim, max_seq_len=128, rate="r4v4", device=device, dtype=torch.float32
    )
    gpu_cache.write_range(0, k_pref, v_pref, start_pos=0)
    out_gpu = gpu_cache.tree_verify_attend(
        0, q_tree, prefix_len=pref_len, scaling=scale, ancestor_mask=amask, k_tree=k_tree, v_tree=v_tree
    )

    k_pref_rec, v_pref_rec = _ops_kv.r4_unpack_range(
        gpu_cache.k_packed[0], gpu_cache.k_scales[0],
        gpu_cache.v_packed[0], gpu_cache.v_scales[0],
        0, pref_len, 4, 4, out_dtype=torch.float32,
    )
    k_all = torch.cat((k_pref_rec, k_tree), dim=2).repeat_interleave(h_q // h_kv, dim=1)
    v_all = torch.cat((v_pref_rec, v_tree), dim=2).repeat_interleave(h_q // h_kv, dim=1)
    mask = torch.zeros((m_tok, pref_len + m_tok), dtype=torch.bool, device=device)
    mask[:, :pref_len] = True
    for i in range(m_tok):
        for j in range(m_tok):
            if (mask_bits[i] >> j) & 1:
                mask[i, pref_len + j] = True
    ref = F.scaled_dot_product_attention(
        q_tree, k_all, v_all, attn_mask=mask.view(1, 1, m_tok, pref_len + m_tok), scale=scale
    )
    assert float((out_gpu - ref).abs().max().item()) < 1e-2


@_SKIP_NO_CUDA
def test_gpu_paged_r4kv_write_and_decode_parity() -> None:
    torch.manual_seed(37)
    device = torch.device("cuda")
    bsz, h_q, h_kv, head_dim = 3, 8, 2, 128
    seq_lens = [11, 29, 45]
    scale = 1.0 / math.sqrt(head_dim)

    paged = PagedR4KVCache(
        num_layers=1,
        n_kv_heads=h_kv,
        head_dim=head_dim,
        max_seq_len=64,
        rate="r4v4",
        page_size=16,
        num_blocks=16,
        max_batch_size=bsz,
        device=device,
        dtype=torch.float32,
    )
    q_batch = torch.randn((bsz, h_q, head_dim), device=device, dtype=torch.float32)
    refs = []
    for b, sl in enumerate(seq_lens):
        kb = torch.randn((1, h_kv, sl, head_dim), device=device, dtype=torch.float16)
        vb = torch.randn((1, h_kv, sl, head_dim), device=device, dtype=torch.float16)
        paged.write_range(0, kb, vb, start_pos=0, seq_id=b)

        static = StaticR4KVCache(
            num_layers=1, n_kv_heads=h_kv, head_dim=head_dim, max_seq_len=64, rate="r4v4", device=device, dtype=torch.float32
        )
        static.write_range(0, kb, vb, start_pos=0)
        ob = static.attend_m_graph(
            0,
            q_batch[b : b + 1].unsqueeze(2),
            torch.tensor([sl - 1], device=device),
            torch.tensor([sl], device=device),
            scaling=scale,
        )
        refs.append(ob[0, :, 0, :])

    out_paged = paged.decode_attend(0, q_batch, scaling=scale)
    ref_tensor = torch.stack(refs, dim=0)
    assert float((out_paged - ref_tensor).abs().max().item()) < 5e-3
