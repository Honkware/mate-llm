"""Tests for the 8D E8 nested-lattice KV cache (E8LatticeKVCache)."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from mate.e8_kv import (
    E8_RATE_CONFIGS,
    E8LatticeKVCache,
    _decode_e8_blocks,
    _encode_e8_blocks,
    _E8_G_CPU,
    _E8_G_INV_CPU,
    _pack_e8_payload,
    _unpack_e8_payload,
    fit_nova_key_preconditioner,
    quantize_e8,
)


def _reference_gqa_attention(
    q: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    attn_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 GQA attention on q [B, H_q, D] and k/v [B, H_kv, S, D]."""
    b_sz, n_q, dim = q.shape
    n_kv = k_bhsd.shape[1]
    gqa = n_q // n_kv
    scale = (1.0 / math.sqrt(float(dim))) if attn_scale is None else float(attn_scale)
    kh = k_bhsd.to(torch.float32).repeat_interleave(gqa, dim=1)
    vh = v_bhsd.to(torch.float32).repeat_interleave(gqa, dim=1)
    scores = torch.einsum("bhd,bhsd->bhs", q.to(torch.float32), kh) * scale
    out = torch.einsum("bhs,bhsd->bhd", torch.softmax(scores, dim=-1), vh)
    return scores, out


def test_quantize_e8_points_stay_invariant() -> None:
    torch.manual_seed(0)
    # Any integer combination of E8 basis vectors is an exact E8 lattice point.
    z = torch.randint(-3, 4, (64, 8), dtype=torch.float32)
    pts = z @ _E8_G_CPU
    snapped = quantize_e8(pts)
    assert torch.allclose(snapped, pts, atol=1e-6)


@pytest.mark.parametrize("rate", ["2.0", "2.375", "3.0", "3.375", "4.0"])
def test_e8_pack_unpack_roundtrip_and_rate_distortion(rate: str) -> None:
    torch.manual_seed(7)
    cfg = E8_RATE_CONFIGS[rate]
    x = torch.randn(4096, 8, dtype=torch.float32)
    betas_t = torch.tensor(cfg.betas, dtype=torch.float32)

    codes, beta_idx = _encode_e8_blocks(x, cfg, _E8_G_CPU, _E8_G_INV_CPU, betas_t)
    # Verify exact bit round-trip for both multiple-of-8 (16) and non-multiple-of-8 (12) block counts.
    for n_blk in (16, 12):
        n_rows = 4096 // n_blk
        n_use = n_rows * n_blk
        packed = _pack_e8_payload(
            codes[:n_use].reshape(n_rows, n_blk),
            beta_idx[:n_use].reshape(n_rows, n_blk),
            cfg,
        )
        assert packed.is_contiguous()
        u_codes, u_beta = _unpack_e8_payload(packed, n_blk, cfg)
        assert torch.equal(u_codes.reshape(-1), codes[:n_use])
        assert torch.equal(u_beta.reshape(-1), beta_idx[:n_use])

    packed16 = _pack_e8_payload(codes.reshape(256, 16), beta_idx.reshape(256, 16), cfg)
    u_codes, u_beta = _unpack_e8_payload(packed16, 16, cfg)
    x_hat = _decode_e8_blocks(u_codes, u_beta, cfg, _E8_G_CPU, betas_t).reshape(-1, 8)
    mse = float(((x - x_hat) ** 2).mean().item())
    r_star = -0.5 * math.log2(mse)
    wasted = cfg.bpw - r_star

    # Strictly beats scalar Lloyd-Max (~0.56 wasted bits at 3b, ~0.46 at 2b) across rates.
    assert wasted < 0.48, f"rate={rate}: mse={mse:.6f}, wasted={wasted:.3f}"
    if rate == "2.0":
        assert mse < 0.110, f"expected E8 2.0b Gaussian MSE < 0.110, got {mse:.6f}"
        assert wasted < 0.40, f"expected E8 2.0b wasted < 0.40, got {wasted:.3f}"
    if rate == "2.375":
        assert mse < 0.075, f"expected E8 2.375b Gaussian MSE < 0.075, got {mse:.6f}"
    if rate == "3.375":
        assert wasted < 0.40, f"expected E8 3.375b wasted < 0.40, got {wasted:.3f}"


@pytest.mark.parametrize("rate", ["2.0", "2.375", "3.0", "3.375", "4.0"])
def test_e8_kv_cache_gqa_decode_attention_and_compression(rate: str) -> None:
    torch.manual_seed(11)
    seq_len, n_kv, n_q, dim = 256, 4, 16, 128
    k = torch.randn(seq_len, n_kv, dim)
    v = torch.randn(seq_len, n_kv, dim)
    # Inject strong RoPE-like persistent channel outliers in K.
    k[:, :, :4] = k[:, :, :4] * 10.0 + 4.0
    q = torch.randn(n_q, dim)

    cache = E8LatticeKVCache(n_kv_heads=n_kv, head_dim=dim, max_seq_len=seq_len, rate=rate, seed=3)
    cache.append(k, v)
    assert cache.seq_len == seq_len

    # Reference exact FP32 GQA attention.
    gqa = n_q // n_kv
    kh = k.permute(1, 0, 2).repeat_interleave(gqa, dim=0)
    vh = v.permute(1, 0, 2).repeat_interleave(gqa, dim=0)
    scores_ref = torch.einsum("hd,hsd->hs", q, kh) / math.sqrt(float(dim))
    out_ref = torch.einsum("hs,hsd->hd", torch.softmax(scores_ref, dim=-1), vh)

    out_e8 = cache.decode_attention(q)
    cos = float(F.cosine_similarity(out_e8, out_ref, dim=-1).mean().item())
    min_cos = {"2.0": 0.72, "2.375": 0.82, "3.0": 0.92, "3.375": 0.95, "4.0": 0.98}[rate]
    assert cos > min_cos, f"rate={rate}: cos={cos:.4f} (expected > {min_cos})"

    k_rec, v_rec = cache.reconstruct_kv()
    assert k_rec.shape == (1, n_kv, seq_len, dim)
    assert v_rec.shape == (1, n_kv, seq_len, dim)
    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    k_rel_mse = float(((k_ref - k_rec) ** 2).mean() / (k_ref**2).mean())
    v_rel_mse = float(((v_ref - v_rec) ** 2).mean() / (v_ref**2).mean())
    max_mse = {"2.0": 0.115, "2.375": 0.078, "3.0": 0.031, "3.375": 0.017, "4.0": 0.008}[rate]
    assert k_rel_mse < max_mse, f"rate={rate}: k_rel_mse={k_rel_mse:.5f}"
    assert v_rel_mse < max_mse, f"rate={rate}: v_rel_mse={v_rel_mse:.5f}"

    # Verify decode_attention matches reconstruct_kv() + FP32 reference closely.
    _, out_rec_ref = _reference_gqa_attention(q.unsqueeze(0), k_rec, v_rec)
    assert float((out_e8 - out_rec_ref.squeeze(0)).abs().max().item()) < 1e-4

    comp = cache.fp16_equivalent_bytes() / float(cache.memory_bytes())
    min_comp = {"2.0": 6.5, "2.375": 5.5, "3.0": 4.2, "3.375": 4.2, "4.0": 3.5}[rate]
    assert comp > min_comp, f"rate={rate}: comp={comp:.2f}x (expected > {min_comp}x)"


def test_e8_asymmetric_kv_rates_compression_and_accuracy() -> None:
    torch.manual_seed(23)
    seq_len, n_kv, n_q, dim = 2048, 2, 8, 128
    k = torch.randn(seq_len, n_kv, dim)
    v = torch.randn(seq_len, n_kv, dim)
    q = torch.randn(n_q, dim)

    cache = E8LatticeKVCache(
        n_kv_heads=n_kv,
        head_dim=dim,
        max_seq_len=seq_len,
        rate_k="3.0",
        rate_v="2.0",
        seed=5,
    )
    assert cache.rate_k == "3.0"
    assert cache.rate_v == "2.0"
    assert cache.bytes_per_vec_k == 48
    assert cache.bytes_per_vec_v == 32
    assert cache.cfg is cache.cfg_k
    assert cache.betas_t is cache.betas_k
    assert cache.bytes_per_vec == cache.bytes_per_vec_k

    cache.append(k, v)
    comp = cache.fp16_equivalent_bytes() / float(cache.memory_bytes())
    assert comp > 6.0, f"expected >6.0x compression for 3.0/2.0, got {comp:.2f}x"

    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    _, out_ref = _reference_gqa_attention(q.unsqueeze(0), k_ref, v_ref)
    out_asym = cache.decode_attention(q)
    cos = float(F.cosine_similarity(out_asym, out_ref.squeeze(0), dim=-1).mean().item())
    assert cos > 0.90, f"asymmetric 3.0/2.0 attention cosine={cos:.4f} (expected > 0.90)"

    # Exact parity against reconstructed K/V FP32 reference.
    k_rec, v_rec = cache.reconstruct_kv()
    _, out_rec_ref = _reference_gqa_attention(q.unsqueeze(0), k_rec, v_rec)
    assert float((out_asym - out_rec_ref.squeeze(0)).abs().max().item()) < 1e-4

    # Also verify 3.375/2.375 asymmetric combo.
    cache2 = E8LatticeKVCache(
        n_kv_heads=n_kv,
        head_dim=dim,
        max_seq_len=256,
        rate_k="3.375",
        rate_v="2.375",
        seed=5,
    )
    cache2.append(k[:256], v[:256])
    out2 = cache2.decode_attention(q)
    k_rec2, v_rec2 = cache2.reconstruct_kv()
    _, out2_ref = _reference_gqa_attention(q.unsqueeze(0), k_rec2, v_rec2)
    assert float((out2 - out2_ref.squeeze(0)).abs().max().item()) < 1e-4


def test_e8_qwen_layer0_k_mean_centering_eliminates_bias_collapse() -> None:
    torch.manual_seed(31)
    seq_len, n_kv, n_q, dim = 256, 4, 16, 128
    # Simulate Qwen Layer-0 massive constant per-head K bias (+15.0) dwarfing signal variance.
    head_bias = 15.0 + torch.randn(1, n_kv, dim) * 2.0
    k = torch.randn(seq_len, n_kv, dim) + head_bias
    v = torch.randn(seq_len, n_kv, dim)
    q = torch.randn(n_q, dim)

    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    _, out_ref = _reference_gqa_attention(q.unsqueeze(0), k_ref, v_ref)
    out_ref_2d = out_ref.squeeze(0)

    cache_uncentered = E8LatticeKVCache(
        n_kv_heads=n_kv, head_dim=dim, max_seq_len=seq_len, rate="3.0", center_k=False, seed=13
    )
    cache_centered = E8LatticeKVCache(
        n_kv_heads=n_kv, head_dim=dim, max_seq_len=seq_len, rate="3.0", center_k=True, seed=13
    )
    cache_uncentered.append(k, v)
    cache_centered.append(k, v)

    out_uncentered = cache_uncentered.decode_attention(q)
    out_centered = cache_centered.decode_attention(q)

    err_uncentered = float(torch.linalg.norm(out_uncentered - out_ref_2d).item())
    err_centered = float(torch.linalg.norm(out_centered - out_ref_2d).item())
    ratio = err_uncentered / max(err_centered, 1e-12)
    assert ratio > 5.0, (
        f"expected center_k=True to cut L2 error >5x under +15 K-bias, "
        f"got {ratio:.2f}x (uncentered={err_uncentered:.5f}, centered={err_centered:.5f})"
    )

    # Verify reconstruct_kv adds k_mean back and decode_attention matches FP32 reference.
    k_rec, v_rec = cache_centered.reconstruct_kv()
    scores_rec, out_rec_ref = _reference_gqa_attention(q.unsqueeze(0), k_rec, v_rec)
    assert float((out_centered - out_rec_ref.squeeze(0)).abs().max().item()) < 1e-4
    scores_api = cache_centered.attention_scores(q)
    assert float((scores_api - scores_rec.squeeze(0)).abs().max().item()) < 1e-4

    # Verify explicit set_k_mean calibration matches online centering.
    cache_manual = E8LatticeKVCache(
        n_kv_heads=n_kv, head_dim=dim, max_seq_len=seq_len, rate="3.0", seed=13
    )
    cache_manual.set_k_mean(k.mean(dim=0))  # [H_kv, D]
    cache_manual.append(k, v)
    assert torch.allclose(cache_manual.decode_attention(q), out_centered, atol=1e-5)


def test_e8_fp16_sink_and_recent_online_softmax_exact_merge() -> None:
    torch.manual_seed(41)
    b_sz, seq_len, n_kv, n_q, dim = 2, 96, 3, 6, 96  # non-pow2 head_dim=96 -> padded_dim=128
    k = torch.randn(b_sz, seq_len, n_kv, dim)
    v = torch.randn(b_sz, seq_len, n_kv, dim)
    # Give sink tokens huge attention spikes and add a strong K bias to test combined recipe.
    k[:, :4, :, :] *= 4.0
    k[:, 4:, :, :] += 10.0
    q = torch.randn(b_sz, n_q, dim)

    # Test streaming appends that exercise sink fill, recent fill, ring eviction, and wrap-around.
    cache = E8LatticeKVCache(
        n_kv_heads=n_kv,
        head_dim=dim,
        max_seq_len=seq_len,
        batch_size=b_sz,
        rate_k="3.0",
        rate_v="2.0",
        center_k=True,
        n_sink=4,
        n_recent=16,
        seed=17,
    )
    chunks = [2, 5, 10, 25, 1, 1, 1, 20, 1, 30]
    assert sum(chunks) == seq_len
    pos = 0
    for c_len in chunks:
        cache.append(k[:, pos : pos + c_len], v[:, pos : pos + c_len])
        pos += c_len
        assert cache.seq_len == pos
        k_rec, v_rec = cache.reconstruct_kv()
        assert k_rec.shape == (b_sz, n_kv, pos, dim)
        scores_ref, out_ref = _reference_gqa_attention(q, k_rec, v_rec)
        out_got = cache.decode_attention(q, chunk_size=13)
        scores_got = cache.attention_scores(q)
        max_out_diff = float((out_got - out_ref).abs().max().item())
        max_score_diff = float((scores_got - scores_ref).abs().max().item())
        assert max_out_diff < 1e-4, f"pos={pos}: decode_attention max_diff={max_out_diff:.3e}"
        assert max_score_diff < 1e-4, f"pos={pos}: attention_scores max_diff={max_score_diff:.3e}"

    # Verify sink and recent tokens are preserved at exact FP16 precision.
    k_rec_final, v_rec_final = cache.reconstruct_kv()
    k_fp16 = k.permute(0, 2, 1, 3).to(torch.float16).to(torch.float32)
    v_fp16 = v.permute(0, 2, 1, 3).to(torch.float16).to(torch.float32)
    assert torch.equal(k_rec_final[:, :, :4, :], k_fp16[:, :, :4, :])
    assert torch.equal(v_rec_final[:, :, :4, :], v_fp16[:, :, :4, :])
    assert torch.equal(k_rec_final[:, :, -16:, :], k_fp16[:, :, -16:, :])
    assert torch.equal(v_rec_final[:, :, -16:, :], v_fp16[:, :, -16:, :])

    # Verify memory_bytes accounts for FP16 sink+recent tokens vs pure compressed cache.
    cache_pure = E8LatticeKVCache(
        n_kv_heads=n_kv,
        head_dim=dim,
        max_seq_len=seq_len,
        batch_size=b_sz,
        rate_k="3.0",
        rate_v="2.0",
        center_k=True,
        seed=17,
    )
    cache_pure.append(k, v)
    assert cache.memory_bytes() > cache_pure.memory_bytes()


def test_nova_key_preconditioner_preserves_inner_products_and_cuts_logit_mse() -> None:
    torch.manual_seed(53)
    seq_len, n_kv, n_q, dim = 256, 4, 8, 64
    # Strongly anisotropic query covariance in a non-axis-aligned basis + anisotropic keys.
    q_std = torch.full((dim,), 0.2)
    q_std[:4] = 8.0
    u_basis, _ = torch.linalg.qr(torch.randn(dim, dim))

    q_cal = (torch.randn(512, n_q, dim) * q_std) @ u_basis.T
    k_cal = torch.randn(512, n_kv, dim)
    k_cal[:, :, 4:8] *= 6.0

    r_k = fit_nova_key_preconditioner(q_cal, k_cal, eps=1e-4)
    assert r_k.shape == (n_kv, dim, dim)
    assert r_k.dtype == torch.float32

    # Verify exact inner-product preservation: (k @ R_K) . (q @ inv(R_K).T) == k . q.
    r_k_inv_t = torch.linalg.inv(r_k.to(torch.float64)).transpose(-1, -2).to(torch.float32)
    q_test = (torch.randn(n_q, dim) * q_std) @ u_basis.T
    k_test = torch.randn(seq_len, n_kv, dim)
    k_test[:, :, 4:8] *= 6.0
    v_test = torch.randn(seq_len, n_kv, dim)

    gqa = n_q // n_kv
    q_g = q_test.reshape(n_kv, gqa, dim)
    k_h = k_test.permute(1, 0, 2)  # [H_kv, S, D]
    dot_orig = torch.einsum("hgd,hsd->hgs", q_g, k_h)
    k_pre = torch.einsum("hsd,hde->hse", k_h, r_k)
    q_pre = torch.einsum("hgd,hde->hge", q_g, r_k_inv_t)
    dot_pre = torch.einsum("hgd,hsd->hgs", q_pre, k_pre)
    assert float((dot_orig - dot_pre).abs().max().item()) < 1e-3

    # Compare E8 attention logit MSE with vs without NOVA-KV preconditioner.
    scores_exact = dot_orig.reshape(n_q, seq_len) / math.sqrt(float(dim))

    cache_plain = E8LatticeKVCache(
        n_kv_heads=n_kv, head_dim=dim, max_seq_len=seq_len, rate="3.0", seed=7
    )
    cache_nova = E8LatticeKVCache(
        n_kv_heads=n_kv,
        head_dim=dim,
        max_seq_len=seq_len,
        rate="3.0",
        seed=7,
        key_precond=r_k,
    )
    cache_plain.append(k_test, v_test)
    cache_nova.append(k_test, v_test)

    mse_plain = float(((cache_plain.attention_scores(q_test) - scores_exact) ** 2).mean().item())
    mse_nova = float(((cache_nova.attention_scores(q_test) - scores_exact) ** 2).mean().item())
    gain = mse_plain / max(mse_nova, 1e-12)
    assert gain > 5.0, (
        f"expected NOVA-KV preconditioner to cut logit MSE >5x, "
        f"got {gain:.2f}x (plain={mse_plain:.5f}, nova={mse_nova:.5f})"
    )

    # Verify decode_attention and reconstruct_kv agree exactly under key_precond.
    k_rec, v_rec = cache_nova.reconstruct_kv()
    scores_rec, out_rec_ref = _reference_gqa_attention(q_test.unsqueeze(0), k_rec, v_rec)
    out_nova = cache_nova.decode_attention(q_test)
    assert float((out_nova - out_rec_ref.squeeze(0)).abs().max().item()) < 1e-4
    assert float((cache_nova.attention_scores(q_test) - scores_rec.squeeze(0)).abs().max().item()) < 1e-4


def test_hf_cache_e8_backend() -> None:
    from mate.hf_cache import IsoQuantHFCache

    torch.manual_seed(19)
    cache = IsoQuantHFCache(max_seq_len=128, backend="e8", e8_rate="3.375", seed=5)
    k0 = torch.randn(2, 4, 32, 64)
    v0 = torch.randn(2, 4, 32, 64)
    for layer_idx in range(4):
        kh, vh = cache.update(k0, v0, layer_idx=layer_idx)
        assert kh.shape == k0.shape and vh.shape == v0.shape
    k1 = torch.randn(2, 4, 1, 64)
    v1 = torch.randn(2, 4, 1, 64)
    for layer_idx in range(4):
        kh2, _ = cache.update(k1, v1, layer_idx=layer_idx)
        assert kh2.shape == (2, 4, 33, 64)
    assert cache.get_seq_length(0) == 33
    stats = cache.memory_stats()
    assert stats["compression_ratio"] > 4.0
    cache.batch_select_indices(torch.tensor([1]))
    assert cache.batch_size == 1
    cache.batch_repeat_interleave(2)
    assert cache.batch_size == 2
