"""Unit tests for Huawei CSL KVarN KV cache (loom/kvarn_kv.py) and optional CUDA v2 kernels."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from loom import cuda_ext
from loom.kvarn_kv import KVARN_PRESETS, KVarNKVCache, log_sinkhorn_varn


def _causal_ref_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    scale: float,
) -> torch.Tensor:
    """Explicit FP32 causal GQA reference over reconstructed K/V [B, H_kv, S, D]."""
    b_sz, n_q_heads, m_q, head_dim = q.shape
    n_kv_heads = k.shape[1]
    seq_len = k.shape[2]
    gqa = n_q_heads // n_kv_heads

    k_exp = k.to(torch.float32).repeat_interleave(gqa, dim=1)
    v_exp = v.to(torch.float32).repeat_interleave(gqa, dim=1)
    scores = torch.einsum("bhmd,bhsd->bhms", q.to(torch.float32), k_exp) * scale

    q_pos = torch.arange(start_pos, start_pos + m_q, device=q.device).view(1, 1, m_q, 1)
    k_pos = torch.arange(seq_len, device=q.device).view(1, 1, 1, seq_len)
    mask = k_pos <= q_pos
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.einsum("bhms,bhsd->bhmd", weights, v_exp)


def test_log_sinkhorn_varn_outlier_equalization() -> None:
    torch.manual_seed(0)
    k = torch.randn(4, 128, 128, dtype=torch.float32)
    k[:, :, :4] = k[:, :, :4] * 10.0 + 4.0

    pre_ch_std = k.std(dim=-2)
    pre_ratio = float((pre_ch_std.max() / pre_ch_std.min()).item())
    assert pre_ratio > 8.0

    k_norm, s_tok, s_ch = log_sinkhorn_varn(k, n_iters=8)
    post_ch_std = k_norm.std(dim=-2)
    post_ratio = float((post_ch_std.max() / post_ch_std.min()).item())

    # 8 iterations of log-Sinkhorn VarN should collapse the ~10x std imbalance sharply.
    assert post_ratio < 1.5
    assert post_ratio < pre_ratio * 0.2

    # Per-token and per-channel RMS should both converge close to 1.0.
    tok_rms = k_norm.square().mean(dim=-1).sqrt()
    ch_rms = k_norm.square().mean(dim=-2).sqrt()
    assert float((tok_rms.max() / tok_rms.min()).item()) < 1.05
    assert float((ch_rms.max() / ch_rms.min()).item()) < 1.05

    # Exact multiplicative invertibility.
    rebuilt = k_norm * s_tok.unsqueeze(-1) * s_ch.unsqueeze(-2)
    assert float((rebuilt - k).abs().max().item()) < 1e-5


@pytest.mark.parametrize("tile_size", [64, 128])
def test_kvarn_compression_ratios(tile_size: int) -> None:
    torch.manual_seed(1)
    n_sink = 4
    n_tiles = 6
    seq_len = n_sink + n_tiles * tile_size
    k = torch.randn(1, seq_len, 4, 128)
    v = torch.randn(1, seq_len, 4, 128)

    c_k4v2 = KVarNKVCache(
        n_kv_heads=4,
        head_dim=128,
        max_seq_len=seq_len + 64,
        preset="k4v2",
        tile_size=tile_size,
        n_sink=n_sink,
    )
    c_k4v2.append(k, v)
    assert c_k4v2.compression_ratio() >= 4.0
    assert c_k4v2.memory_bytes() < c_k4v2.fp16_equivalent_bytes() / 4.0

    c_k4v4 = KVarNKVCache(
        n_kv_heads=4,
        head_dim=128,
        max_seq_len=seq_len + 64,
        preset="k4v4",
        tile_size=tile_size,
        n_sink=n_sink,
    )
    c_k4v4.append(k, v)
    assert c_k4v4.compression_ratio() > 3.2

    c_k2v2 = KVarNKVCache(
        n_kv_heads=4,
        head_dim=128,
        max_seq_len=seq_len + 64,
        preset="k2v2",
        tile_size=tile_size,
        n_sink=n_sink,
    )
    c_k2v2.append(k, v)
    assert c_k2v2.compression_ratio() > 5.5

    c_bypass = KVarNKVCache(
        n_kv_heads=4,
        head_dim=128,
        max_seq_len=seq_len + 64,
        preset="k4v2",
        tile_size=tile_size,
        n_sink=n_sink,
        bypass_quant=True,
    )
    c_bypass.append(k, v)
    assert math.isclose(c_bypass.compression_ratio(), 1.0, rel_tol=1e-6)
    k_rec, v_rec = c_bypass.reconstruct_kv()
    assert float((k_rec - k.permute(0, 2, 1, 3).to(torch.float16).float()).abs().max()) == 0.0
    assert float((v_rec - v.permute(0, 2, 1, 3).to(torch.float16).float()).abs().max()) == 0.0


@pytest.mark.parametrize("tile_size", [64, 128])
def test_kvarn_outlier_cosine_similarity(tile_size: int) -> None:
    torch.manual_seed(7)
    b_sz, h_kv, h_q, d = 1, 4, 8, 128
    seq_len = 4 + 4 * tile_size + 19

    # Synthetic outlier keys (10x magnitude + bias on channels 0..3) and structured values.
    k = torch.randn(b_sz, seq_len, h_kv, d) * 0.5
    k[:, :, :, :4] = k[:, :, :, :4] * 10.0 + 4.0
    v = torch.randn(b_sz, seq_len, h_kv, d) * 0.5 + torch.randn(b_sz, 1, h_kv, d) * 0.7
    q = torch.randn(b_sz, h_q, d) * 0.5

    scale = 1.0 / math.sqrt(float(d))
    out_true = _causal_ref_attention(
        q.unsqueeze(2),
        k.permute(0, 2, 1, 3),
        v.permute(0, 2, 1, 3),
        start_pos=seq_len - 1,
        scale=scale,
    ).squeeze(2)

    for preset, min_attn_cos, min_k_cos in [
        ("k4v4", 0.985, 0.990),
        ("k4v2", 0.960, 0.990),
        ("k2v2", 0.940, 0.940),
    ]:
        cache = KVarNKVCache(
            n_kv_heads=h_kv,
            head_dim=d,
            max_seq_len=seq_len + 64,
            preset=preset,
            tile_size=tile_size,
            n_sink=4,
        )
        cache.append(k, v)
        k_rec, v_rec = cache.reconstruct_kv()

        k_cos = float(
            F.cosine_similarity(
                k.permute(0, 2, 1, 3).reshape(-1, d),
                k_rec.reshape(-1, d),
                dim=-1,
            ).mean()
        )
        out_fast = cache.decode_attention(q, attn_scale=scale)
        attn_cos = float(
            F.cosine_similarity(
                out_fast.reshape(-1, d),
                out_true.reshape(-1, d),
                dim=-1,
            ).mean()
        )
        assert k_cos > min_k_cos, f"{preset} tile={tile_size} k_cos={k_cos:.4f}"
        assert attn_cos > min_attn_cos, f"{preset} tile={tile_size} attn_cos={attn_cos:.4f}"


@pytest.mark.parametrize("preset", list(KVARN_PRESETS.keys()))
@pytest.mark.parametrize("m_q", [1, 2, 3, 4, 8])
def test_kvarn_multi_query_causal_parity(preset: str, m_q: int) -> None:
    torch.manual_seed(13 + m_q)
    b_sz, h_kv, h_q, d = 2, 2, 8, 64
    tile_size = 64
    n_sink = 4
    seq_len = n_sink + 2 * tile_size + 11  # spans sinks + 2 quantized tiles + FP16 tail

    k = torch.randn(b_sz, seq_len, h_kv, d)
    k[:, :, :, :4] = k[:, :, :, :4] * 10.0 + 4.0
    v = torch.randn(b_sz, seq_len, h_kv, d)

    cache = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d,
        max_seq_len=seq_len + 32,
        batch_size=b_sz,
        preset=preset,
        tile_size=tile_size,
        n_sink=n_sink,
    )
    cache.append(k, v)

    k_rec, v_rec = cache.reconstruct_kv()
    scale = 1.0 / math.sqrt(float(d))

    # Multi-query causal verify over the last m_q positions.
    q_4d = torch.randn(b_sz, h_q, m_q, d)
    out_got = cache.decode_attention(q_4d, attn_scale=scale, use_native=False)
    out_ref = _causal_ref_attention(q_4d, k_rec, v_rec, start_pos=seq_len - m_q, scale=scale)
    assert out_got.shape == q_4d.shape
    assert float((out_got - out_ref).abs().max().item()) < 5e-5

    # Verify mid-sequence causal start_pos crossing a quantized tile boundary.
    mid_pos = n_sink + tile_size - 2
    out_mid = cache.decode_attention(q_4d, attn_scale=scale, use_native=False, start_pos=mid_pos)
    out_mid_ref = _causal_ref_attention(q_4d, k_rec, v_rec, start_pos=mid_pos, scale=scale)
    assert float((out_mid - out_mid_ref).abs().max().item()) < 5e-5

    # Also test 3D query [B, H_q, D] for M=1.
    if m_q == 1:
        q_3d = q_4d.squeeze(2)
        out_3d = cache.decode_attention(q_3d, attn_scale=scale, use_native=False)
        assert out_3d.shape == q_3d.shape
        assert float((out_3d - out_ref.squeeze(2)).abs().max().item()) < 5e-5


def test_kvarn_bypass_and_non_pow2_dim() -> None:
    torch.manual_seed(21)
    # 1. Layer-0 FP16 bypass with multi-query causal verify.
    b_sz, h_kv, h_q, d = 1, 2, 4, 128
    seq_len = 75
    k = torch.randn(b_sz, seq_len, h_kv, d)
    v = torch.randn(b_sz, seq_len, h_kv, d)
    cache_bp = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d,
        max_seq_len=128,
        preset="k4v2",
        tile_size=64,
        n_sink=4,
        bypass_quant=True,
    )
    cache_bp.append(k, v)
    k_rec, v_rec = cache_bp.reconstruct_kv()
    q = torch.randn(b_sz, h_q, 4, d)
    scale = 1.0 / math.sqrt(float(d))
    out_bp = cache_bp.decode_attention(q, attn_scale=scale, use_native=False)
    out_ref = _causal_ref_attention(q, k_rec, v_rec, start_pos=seq_len - 4, scale=scale)
    assert float((out_bp - out_ref).abs().max().item()) < 5e-5

    # 2. Non-power-of-2 head_dim (D=96 padded to 128) + 2D query API.
    d_np = 96
    seq_np = 4 + 64 + 9
    k_np = torch.randn(seq_np, h_kv, d_np)
    v_np = torch.randn(seq_np, h_kv, d_np)
    cache_np = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d_np,
        max_seq_len=128,
        preset="k4v2",
        tile_size=64,
        n_sink=4,
    )
    cache_np.append(k_np, v_np)
    kr_np, vr_np = cache_np.reconstruct_kv()
    assert kr_np.shape == (1, h_kv, seq_np, d_np)
    q_2d = torch.randn(h_q, d_np)
    scale_np = 1.0 / math.sqrt(float(d_np))
    out_2d = cache_np.decode_attention(q_2d, attn_scale=scale_np, use_native=False)
    ref_2d = _causal_ref_attention(
        q_2d.unsqueeze(0).unsqueeze(2), kr_np, vr_np, start_pos=seq_np - 1, scale=scale_np
    ).squeeze(2).squeeze(0)
    assert out_2d.shape == (h_q, d_np)
    assert float((out_2d - ref_2d).abs().max().item()) < 5e-5


def test_kvarn_crop_reset_and_incremental_append() -> None:
    torch.manual_seed(99)
    h_kv, d, tile_size, n_sink = 2, 64, 64, 4
    total_len = n_sink + 2 * tile_size + 15
    k = torch.randn(1, total_len, h_kv, d)
    v = torch.randn(1, total_len, h_kv, d)

    # Incremental append (mix of 1-token decode steps and small chunks) must match bulk append.
    c_bulk = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d,
        max_seq_len=256,
        preset="k4v2",
        tile_size=tile_size,
        n_sink=n_sink,
    )
    c_bulk.append(k, v)
    k_bulk, v_bulk = c_bulk.reconstruct_kv()

    c_inc = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d,
        max_seq_len=256,
        preset="k4v2",
        tile_size=tile_size,
        n_sink=n_sink,
    )
    pos = 0
    for step in (2, 1, 3, 60, 1, 1, 70):
        if pos >= total_len:
            break
        end = min(total_len, pos + step)
        c_inc.append(k[:, pos:end], v[:, pos:end])
        pos = end
    while pos < total_len:
        c_inc.append(k[:, pos : pos + 1], v[:, pos : pos + 1])
        pos += 1

    k_inc, v_inc = c_inc.reconstruct_kv()
    assert float((k_bulk - k_inc).abs().max().item()) == 0.0
    assert float((v_bulk - v_inc).abs().max().item()) == 0.0

    # Crop inside FP16 tail (negative relative rollback).
    c_bulk.crop(-5)
    assert c_bulk.seq_len == total_len - 5
    kc, vc = c_bulk.reconstruct_kv()
    assert float((kc - k_bulk[:, :, : total_len - 5, :]).abs().max().item()) < 2e-3
    assert float((vc - v_bulk[:, :, : total_len - 5, :]).abs().max().item()) < 2e-3

    # Crop back into the middle of quantized tile 1 (restores prefix into FP16 tail).
    mid_target = n_sink + tile_size + 23
    c_bulk.crop(mid_target)
    assert c_bulk.seq_len == mid_target
    assert c_bulk._n_tiles == 1
    assert c_bulk._tail_len == 23
    kc2, vc2 = c_bulk.reconstruct_kv()
    assert float((kc2 - k_bulk[:, :, :mid_target, :]).abs().max().item()) < 2e-3
    assert float((vc2 - v_bulk[:, :, :mid_target, :]).abs().max().item()) < 2e-3

    # Re-append new tokens after rollback and check attention works cleanly.
    k_new = torch.randn(1, 50, h_kv, d)
    v_new = torch.randn(1, 50, h_kv, d)
    c_bulk.append(k_new, v_new)
    assert c_bulk.seq_len == mid_target + 50
    q = torch.randn(1, 4, 3, d)
    scale = 1.0 / math.sqrt(float(d))
    kr_new, vr_new = c_bulk.reconstruct_kv()
    out_new = c_bulk.decode_attention(q, attn_scale=scale, use_native=False)
    out_new_ref = _causal_ref_attention(q, kr_new, vr_new, start_pos=c_bulk.seq_len - 3, scale=scale)
    assert float((out_new - out_new_ref).abs().max().item()) < 5e-5

    # Crop inside sink region, then reset.
    c_bulk.crop(2)
    assert c_bulk.seq_len == 2
    assert c_bulk._sink_len == 2
    assert c_bulk._n_tiles == 0
    assert c_bulk._tail_len == 0
    ks, vs = c_bulk.reconstruct_kv()
    assert float((ks - k_bulk[:, :, :2, :]).abs().max().item()) == 0.0
    assert float((vs - v_bulk[:, :, :2, :]).abs().max().item()) == 0.0

    c_bulk.reset()
    assert c_bulk.seq_len == 0
    assert c_bulk.memory_bytes() == 0
    assert c_bulk.compression_ratio() == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("preset", ["k4v2", "k4v4", "k2v2"])
@pytest.mark.parametrize("m_q", [1, 2, 4, 8])
def test_kvarn_cuda_native_parity(preset: str, m_q: int) -> None:
    if not cuda_ext.is_available():
        pytest.skip("loom CUDA extension unavailable")
    ext = cuda_ext.get_cuda_ext()
    if not hasattr(ext, "loom_cuda_kvarn_decode_attn"):
        pytest.skip("loom_cuda_kvarn_decode_attn not yet bound in cuda_ext")

    torch.manual_seed(33 + m_q)
    b_sz, h_kv, h_q, d = 1, 2, 8, 128
    tile_size, n_sink = 64, 4
    seq_len = n_sink + 3 * tile_size + 17
    k = torch.randn(b_sz, seq_len, h_kv, d, device="cuda")
    k[:, :, :, :4] = k[:, :, :, :4] * 10.0 + 4.0
    v = torch.randn(b_sz, seq_len, h_kv, d, device="cuda")
    q = torch.randn(b_sz, h_q, m_q, d, device="cuda")

    cache = KVarNKVCache(
        n_kv_heads=h_kv,
        head_dim=d,
        max_seq_len=seq_len + 64,
        batch_size=b_sz,
        preset=preset,
        tile_size=tile_size,
        n_sink=n_sink,
        device="cuda",
    )
    cache.append(k, v)
    scale = 1.0 / math.sqrt(float(d))

    out_cuda = cache.decode_attention(q, attn_scale=scale, use_native=True)
    out_ref = cache.decode_attention(q, attn_scale=scale, use_native=False)
    assert float((out_cuda - out_ref).abs().max().item()) < 2e-4
