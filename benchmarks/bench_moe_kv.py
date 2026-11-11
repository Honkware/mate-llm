"""Benchmark 3-axis MoE + 3-bit IsoQuant KV cache memory, speed, and long-context retrieval."""
from __future__ import annotations

import math
import time

import torch

from loom.kv_cache import IsoQuantKVCache
from loom.moe import RoleQuantPolicy, TrellisMoEBlock


def bench_long_context_kv() -> None:
    print("1. IsoQuant 3-bit compressed-space KV cache (8 Q heads, 2 KV heads, d=128)")
    print("-" * 82)
    torch.manual_seed(0)
    for seq_len in (512, 1024, 2048, 4096):
        cache = IsoQuantKVCache(n_kv_heads=2, head_dim=128, max_seq_len=seq_len, seed=17)
        k = torch.randn(seq_len, 2, 128)
        v = torch.randn(seq_len, 2, 128)

        needle_pos = seq_len // 2 + 13
        needle_k = torch.randn(2, 128)
        needle_v = torch.randn(2, 128) * 3.5
        k[needle_pos] = needle_k * 3.0
        v[needle_pos] = needle_v

        t_pack0 = time.perf_counter()
        cache.append(k, v)
        pack_ms = (time.perf_counter() - t_pack0) * 1000.0

        q = torch.cat([needle_k[0:1].repeat(4, 1), needle_k[1:2].repeat(4, 1)], dim=0)
        t_dec0 = time.perf_counter()
        out_iso = cache.decode_attention(q)
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0

        # Reference FP32 attention
        scale = 1.0 / math.sqrt(128.0)
        ref = []
        for qh in range(8):
            kvh = qh // 4
            probs = torch.softmax((k[:, kvh, :] @ q[qh]) * scale, dim=0)
            ref.append(probs @ v[:, kvh, :])
        out_ref = torch.stack(ref, dim=0)
        cos = float(torch.nn.functional.cosine_similarity(out_iso, out_ref, dim=-1).mean())

        fp16_kb = cache.fp16_equivalent_bytes() / 1024.0
        iso_kb = cache.memory_bytes() / 1024.0
        print(
            f"T={seq_len:4d} | cos={cos:.5f} | pack={pack_ms:6.1f} ms | "
            f"decode={dec_ms:5.2f} ms | KV={iso_kb:6.1f} KB vs {fp16_kb:6.1f} KB FP16 ({fp16_kb / iso_kb:.2f}x)"
        )


def bench_moe_three_axis() -> None:
    print("\n2. Role-based MoE (8 routed @ 2b CPTC-TQIR, 1 shared @ 8b INT8, d=256, d_ff=512)")
    print("-" * 82)
    pol = RoleQuantPolicy(routed_expert_bits=2, shared_expert_bits=8, trellis_depth=10)
    moe_res = TrellisMoEBlock(
        hidden_dim=256, expert_dim=512, num_experts=8, top_k=2,
        shared_dim=256, policy=pol, resident_budget=8, seed=3,
    )
    moe_paged = TrellisMoEBlock(
        hidden_dim=256, expert_dim=512, num_experts=8, top_k=2,
        shared_dim=256, policy=pol, resident_budget=3, seed=3,
    )
    moe_paged.router.load_state_dict(moe_res.router.state_dict())

    # FP16 equivalent bytes for 8 routed (3 * 256 * 512) + 1 shared (3 * 256 * 256)
    fp16_bytes = (8 * 3 * 256 * 512 + 3 * 256 * 256) * 2
    res_bytes = moe_res.pager.resident_bytes() + moe_res.shared_expert.weight_bytes()
    paged_bytes = moe_paged.pager.resident_bytes() + moe_paged.shared_expert.weight_bytes()

    x = torch.randn(1, 8, 256)
    t0 = time.perf_counter()
    y_res = moe_res(x)
    ms_res = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_paged = moe_paged(x)
    ms_paged = (time.perf_counter() - t1) * 1000.0
    max_diff = float((y_res.detach() - y_paged.detach()).abs().max())

    print(f"FP16 baseline:     {fp16_bytes / (1024 * 1024):.2f} MB")
    print(
        f"Resident 2b+8b:    {res_bytes / (1024 * 1024):.2f} MB ({fp16_bytes / res_bytes:.2f}x smaller) "
        f"| fwd={ms_res:.2f} ms | pager_bypassed={moe_res.pager.bypassed}"
    )
    print(
        f"Paged (3/8 hot):   {paged_bytes / (1024 * 1024):.2f} MB ({fp16_bytes / paged_bytes:.2f}x smaller) "
        f"| fwd={ms_paged:.2f} ms | hits={moe_paged.pager.hits} misses={moe_paged.pager.misses} "
        f"evictions={moe_paged.pager.evictions} | max_diff={max_diff:.1e}"
    )
    moe_paged.pager.close()


if __name__ == "__main__":
    bench_long_context_kv()
    bench_moe_three_axis()
