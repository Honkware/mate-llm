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
    assert float(cos.min()) > 0.985, f"expected cosine >0.980 on 3-bit KV attention, got {cos.tolist()}"

    ratio = cache.fp16_equivalent_bytes() / cache.memory_bytes()
    assert ratio > 4.5, f"expected >4.5x KV compression vs FP16, got {ratio:.2f}x"


