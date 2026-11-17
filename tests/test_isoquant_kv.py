from __future__ import annotations

import math

import numpy as np
import torch

from loom._bridge import get_lib, np_ptr
from loom.kv_cache import IsoQuantKVCache, random_so4_quaternions


def test_isoquant_wht_so4_rotation_is_orthogonal_and_invertible():
    rng = np.random.default_rng(10)
    dim = 128
    quats = random_so4_quaternions(1, dim, seed=5)[0]
    x = rng.standard_normal(dim).astype(np.float32)
    buf = x.copy()
    lib = get_lib()

    lib.loom_isoquant_rotate(np_ptr(buf), np_ptr(quats), dim, 0)
    assert abs(float(np.linalg.norm(buf)) - float(np.linalg.norm(x))) < 1e-4

    y = rng.standard_normal(dim).astype(np.float32)
    y_rot = y.copy()
    lib.loom_isoquant_rotate(np_ptr(y_rot), np_ptr(quats), dim, 0)
    assert abs(float(np.dot(buf, y_rot)) - float(np.dot(x, y))) < 1e-3

    lib.loom_isoquant_rotate(np_ptr(buf), np_ptr(quats), dim, 1)
    assert np.allclose(buf, x, atol=1e-4)


def test_isoquant_3bit_kv_attention_preserves_needle_retrieval_and_cosine_fidelity():
    torch.manual_seed(123)
    seq_len = 512
    n_kv_heads = 2
    n_q_heads = 4
    head_dim = 128

    cache = IsoQuantKVCache(n_kv_heads=n_kv_heads, head_dim=head_dim, max_seq_len=seq_len, seed=11)
    k = torch.randn(seq_len, n_kv_heads, head_dim)
    v = torch.randn(seq_len, n_kv_heads, head_dim)

    needle_pos = 317
    needle_k = torch.randn(n_kv_heads, head_dim)
    needle_v = torch.randn(n_kv_heads, head_dim) * 3.0
    k[needle_pos] = needle_k * 2.5
    v[needle_pos] = needle_v

    cache.append(k[:200], v[:200])
    cache.append(k[200:], v[200:])
    assert cache.seq_len == seq_len

    q = torch.stack([needle_k[0], needle_k[0], needle_k[1], needle_k[1]], dim=0)
    out_iso = cache.decode_attention(q)

    scale = 1.0 / math.sqrt(head_dim)
    ref_heads = []
    for qh in range(n_q_heads):
        kvh = qh // 2
        scores = torch.matmul(k[:, kvh, :], q[qh]) * scale
        probs = torch.softmax(scores, dim=0)
        ref_heads.append(torch.matmul(probs, v[:, kvh, :]))
    out_ref = torch.stack(ref_heads, dim=0)

    cos = torch.nn.functional.cosine_similarity(out_iso, out_ref, dim=-1)
    assert float(cos.min()) > 0.980, f"expected cosine >0.980 on 3-bit KV attention, got {cos.tolist()}"

    ratio = cache.fp16_equivalent_bytes() / cache.memory_bytes()
    assert ratio > 4.5, f"expected >4.5x KV compression vs FP16, got {ratio:.2f}x"


def test_isoquant_supports_multi_batch_and_non_power_of_two_head_dim():
    torch.manual_seed(41)
    batch_size = 3
    seq_len = 128
    n_kv_heads = 2
    n_q_heads = 4
    head_dim = 96  # non-power-of-2; padded internally to 128

    cache = IsoQuantKVCache(
        n_kv_heads=n_kv_heads, head_dim=head_dim, max_seq_len=seq_len, batch_size=batch_size, seed=5
    )
    assert cache.padded_dim == 128

    k = torch.randn(batch_size, seq_len, n_kv_heads, head_dim)
    v = torch.randn(batch_size, seq_len, n_kv_heads, head_dim)
    needle_k = torch.randn(batch_size, n_kv_heads, head_dim)
    needle_v = torch.randn(batch_size, n_kv_heads, head_dim) * 3.0
    k[:, 77] = needle_k * 2.5
    v[:, 77] = needle_v

    cache.append(k, v)
    q = needle_k.repeat_interleave(2, dim=1)  # [B, 4, 96]
    out_iso = cache.decode_attention(q)
    assert out_iso.shape == (batch_size, n_q_heads, head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    k_gqa = k.permute(0, 2, 1, 3).repeat_interleave(2, dim=1)
    v_gqa = v.permute(0, 2, 1, 3).repeat_interleave(2, dim=1)
    probs = torch.softmax(torch.einsum("bhd,bhsd->bhs", q, k_gqa) * scale, dim=-1)
    out_ref = torch.einsum("bhs,bhsd->bhd", probs, v_gqa)

    cos = torch.nn.functional.cosine_similarity(out_iso, out_ref, dim=-1)
    assert float(cos.min()) > 0.975


def test_isoquant_adaptive_promotion_stays_fp16_below_budget_then_compresses():
    torch.manual_seed(9)
    cache = IsoQuantKVCache(
        n_kv_heads=2, head_dim=128, max_seq_len=256, fp16_token_budget=64, seed=2
    )
    assert cache.compressed is False

    k = torch.randn(192, 2, 128)
    v = torch.randn(192, 2, 128)
    needle_k = torch.randn(2, 128)
    k[25] = needle_k * 3.0
    v[25] = torch.randn(2, 128) * 3.0

    # Under budget: stays dense FP16 with near-exact attention fidelity.
    cache.append(k[:48], v[:48])
    assert cache.compressed is False
    q = needle_k.repeat_interleave(2, dim=0)
    out_fp16 = cache.decode_attention(q)
    assert out_fp16.shape == (4, 128)

    # Exceeding budget promotes all 48 existing tokens + new 144 tokens into 3-bit IsoQuant.
    cache.append(k[48:], v[48:])
    assert cache.compressed is True
    assert cache.seq_len == 192
    assert cache.fp16_equivalent_bytes() / cache.memory_bytes() > 4.0

    out_after = cache.decode_attention(q)
    scale = 1.0 / math.sqrt(128.0)
    ref = []
    for qh in range(4):
        kvh = qh // 2
        probs = torch.softmax((k[:, kvh, :] @ q[qh]) * scale, dim=0)
        ref.append(probs @ v[:, kvh, :])
    cos = torch.nn.functional.cosine_similarity(out_after, torch.stack(ref, dim=0), dim=-1)
    assert float(cos.min()) > 0.975
