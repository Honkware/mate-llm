"""Long-context KV cache benchmark: IsoQuant 3-bit vs FP16 and uniform K4V4/K3V3.

Evaluates realistic outlier-heavy K/V distributions (Gaussian + persistent RoPE-like
key channel outliers + heavy-tailed values) and 5-position needle-in-a-haystack
retrieval across configurable sequence lengths.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mate._bridge import get_lib, np_ptr
from mate.e8_kv import E8LatticeKVCache
from mate.kv_cache import IsoQuantKVCache

NEEDLE_FRACTIONS = (0.10, 0.30, 0.50, 0.70, 0.90)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested via --device cuda, but no CUDA device is available")
    return torch.device(requested)


def _generate_outlier_kv_and_needles(
    seq_len: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    seed: int,
) -> dict[str, Any]:
    """Generate realistic outlier-heavy K/V tensors and 5 planted needle queries."""
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads={n_q_heads} must be divisible by n_kv_heads={n_kv_heads}")
    if seq_len < len(NEEDLE_FRACTIONS):
        raise ValueError(f"seq_len must be >= {len(NEEDLE_FRACTIONS)}, got {seq_len}")

    gqa_ratio = n_q_heads // n_kv_heads
    gen = torch.Generator(device="cpu").manual_seed(seed)

    k = torch.randn((seq_len, n_kv_heads, head_dim), generator=gen, dtype=torch.float32)
    v = torch.randn((seq_len, n_kv_heads, head_dim), generator=gen, dtype=torch.float32)

    # Sparse persistent RoPE-style channel outliers in K (paired dimensions 2c, 2c+1).
    n_k_pairs = max(1, head_dim // 32)
    n_v_outliers = max(2, head_dim // 32)
    k_outlier_mask = torch.zeros((n_kv_heads, head_dim), dtype=torch.bool)

    for h in range(n_kv_heads):
        pair_perm = torch.randperm(head_dim // 2, generator=gen)[:n_k_pairs]
        for p in pair_perm.tolist():
            c0, c1 = 2 * p, 2 * p + 1
            k_outlier_mask[h, c0] = True
            k_outlier_mask[h, c1] = True
            sign0 = 1.0 if float(torch.randn((), generator=gen)) >= 0.0 else -1.0
            sign1 = 1.0 if float(torch.randn((), generator=gen)) >= 0.0 else -1.0
            k[:, h, c0] = k[:, h, c0] * 10.0 + sign0 * 4.0
            k[:, h, c1] = k[:, h, c1] * 10.0 + sign1 * 4.0

        v_ch = torch.randperm(head_dim, generator=gen)[:n_v_outliers]
        v[:, h, v_ch] = v[:, h, v_ch] * 4.5

    # Occasional heavy-tailed value tokens (~1% of context).
    n_heavy_tok = max(1, seq_len // 100)
    heavy_idx = torch.randperm(seq_len, generator=gen)[:n_heavy_tok]
    v[heavy_idx] = v[heavy_idx] * 2.5

    # Plant 5 distinct needles across the context depth.
    raw_positions = [int(seq_len * frac) for frac in NEEDLE_FRACTIONS]
    needle_positions: list[int] = []
    used: set[int] = set()
    for p in raw_positions:
        pos = min(max(p, 0), seq_len - 1)
        while pos in used:
            pos = (pos + 1) % seq_len
        used.add(pos)
        needle_positions.append(pos)

    # Gain scaled so semantic inner product cleanly clears haystack max even at long seq_len.
    needle_gain = 1.55 * math.sqrt(128.0 / max(16.0, float(head_dim)))
    queries: list[torch.Tensor] = []

    for pos in needle_positions:
        sig_k = torch.randn((n_kv_heads, head_dim), generator=gen, dtype=torch.float32)
        needle_v = torch.randn((n_kv_heads, head_dim), generator=gen, dtype=torch.float32) * 2.5

        for h in range(n_kv_heads):
            sem_mask = ~k_outlier_mask[h]
            # Semantic channels carry the planted needle key; outlier channels retain RoPE profile.
            k[pos, h, sem_mask] = sig_k[h, sem_mask] * needle_gain
        v[pos] = needle_v

        q = torch.empty((n_q_heads, head_dim), dtype=torch.float32)
        for qh in range(n_q_heads):
            kvh = qh // gqa_ratio
            sem_mask = ~k_outlier_mask[kvh]
            out_mask = k_outlier_mask[kvh]
            eps = torch.randn((head_dim,), generator=gen, dtype=torch.float32)
            q[qh, sem_mask] = sig_k[kvh, sem_mask] + 0.12 * eps[sem_mask]
            q[qh, out_mask] = 0.15 * eps[out_mask]
        queries.append(q)

    return {
        "k": k,
        "v": v,
        "needle_positions": needle_positions,
        "queries": queries,
    }


def _fp32_reference_attention(
    k: torch.Tensor, v: torch.Tensor, q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 GQA decode attention returning (output [n_q, d], scores [n_q, seq_len])."""
    seq_len, n_kv_heads, head_dim = k.shape
    n_q_heads = q.shape[0]
    gqa_ratio = n_q_heads // n_kv_heads
    attn_scale = 1.0 / math.sqrt(float(head_dim))

    k_h = k.permute(1, 0, 2).contiguous()  # [n_kv, S, D]
    v_h = v.permute(1, 0, 2).contiguous()
    if gqa_ratio > 1:
        k_h = k_h.repeat_interleave(gqa_ratio, dim=0)
        v_h = v_h.repeat_interleave(gqa_ratio, dim=0)
    scores = torch.einsum("hd,hsd->hs", q.float(), k_h.float()) * attn_scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hs,hsd->hd", probs, v_h.float())
    return out, scores


class FP16KVCache:
    """Exact dense FP16 KV cache baseline."""

    def __init__(self, n_kv_heads: int, head_dim: int, device: torch.device):
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.seq_len = 0
        self.k_fp16: torch.Tensor | None = None
        self.v_fp16: torch.Tensor | None = None

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.seq_len = int(k.shape[0])
        self.k_fp16 = k.permute(1, 0, 2).to(device=self.device, dtype=torch.float16).contiguous()
        self.v_fp16 = v.permute(1, 0, 2).to(device=self.device, dtype=torch.float16).contiguous()

    def attention_scores(self, q: torch.Tensor) -> torch.Tensor:
        assert self.k_fp16 is not None
        gqa_ratio = q.shape[0] // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        k_f = self.k_fp16.to(torch.float32)
        if gqa_ratio > 1:
            k_f = k_f.repeat_interleave(gqa_ratio, dim=0)
        return torch.einsum("hd,hsd->hs", q.to(device=self.device, dtype=torch.float32), k_f) * attn_scale

    def decode_attention(self, q: torch.Tensor) -> torch.Tensor:
        assert self.k_fp16 is not None and self.v_fp16 is not None
        gqa_ratio = q.shape[0] // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        qf = q.to(device=self.device, dtype=torch.float32)
        kf = self.k_fp16.to(torch.float32)
        vf = self.v_fp16.to(torch.float32)
        if gqa_ratio > 1:
            kf = kf.repeat_interleave(gqa_ratio, dim=0)
            vf = vf.repeat_interleave(gqa_ratio, dim=0)
        scores = torch.einsum("hd,hsd->hs", qf, kf) * attn_scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hs,hsd->hd", probs, vf)

    def memory_bytes(self) -> int:
        return self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2


class UniformSymmetricKVCache:
    """Per-token symmetric uniform scalar KV cache (llama.cpp K4V4 / K3V3 style)."""

    def __init__(self, n_kv_heads: int, head_dim: int, bits: int, device: torch.device):
        if bits not in (3, 4):
            raise ValueError(f"bits must be 3 or 4, got {bits}")
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1  # 7 for 4-bit, 3 for 3-bit
        self.device = device
        self.seq_len = 0
        self.k_q: torch.Tensor | None = None
        self.k_scale: torch.Tensor | None = None
        self.v_q: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None

    def _quantize_per_token(self, x_hsd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax = x_hsd.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(amax / float(self.qmax), min=1e-8)
        q = torch.round(x_hsd / scale).clamp(-self.qmax, self.qmax).to(torch.int8)
        return q.contiguous(), scale.squeeze(-1).contiguous()

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.seq_len = int(k.shape[0])
        k_hsd = k.permute(1, 0, 2).to(device=self.device, dtype=torch.float32).contiguous()
        v_hsd = v.permute(1, 0, 2).to(device=self.device, dtype=torch.float32).contiguous()
        self.k_q, self.k_scale = self._quantize_per_token(k_hsd)
        self.v_q, self.v_scale = self._quantize_per_token(v_hsd)

    def attention_scores(self, q: torch.Tensor) -> torch.Tensor:
        assert self.k_q is not None and self.k_scale is not None
        gqa_ratio = q.shape[0] // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        kf = self.k_q.to(torch.float32) * self.k_scale.unsqueeze(-1)
        if gqa_ratio > 1:
            kf = kf.repeat_interleave(gqa_ratio, dim=0)
        return torch.einsum("hd,hsd->hs", q.to(device=self.device, dtype=torch.float32), kf) * attn_scale

    def decode_attention(self, q: torch.Tensor) -> torch.Tensor:
        assert self.k_q is not None and self.k_scale is not None
        assert self.v_q is not None and self.v_scale is not None
        gqa_ratio = q.shape[0] // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        qf = q.to(device=self.device, dtype=torch.float32)
        kf = self.k_q.to(torch.float32) * self.k_scale.unsqueeze(-1)
        vf = self.v_q.to(torch.float32) * self.v_scale.unsqueeze(-1)
        if gqa_ratio > 1:
            kf = kf.repeat_interleave(gqa_ratio, dim=0)
            vf = vf.repeat_interleave(gqa_ratio, dim=0)
        scores = torch.einsum("hd,hsd->hs", qf, kf) * attn_scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hs,hsd->hd", probs, vf)

    def memory_bytes(self) -> int:
        packed_bytes_per_vec = (self.head_dim * self.bits + 7) // 8
        # Bit-packed quantized codes + FP32 scale per token per head (matches IsoQuant scale dtype).
        return self.n_kv_heads * self.seq_len * (packed_bytes_per_vec + 4) * 2


def _isoquant_attention_scores(cache: IsoQuantKVCache, q: torch.Tensor) -> torch.Tensor:
    """Compute exact compressed-space attention logits used by IsoQuantKVCache."""
    assert cache.k_packed is not None and cache.k_scales is not None
    n_q_heads, head_dim = q.shape
    gqa_ratio = n_q_heads // cache.n_kv_heads
    padded_dim = cache.padded_dim
    seq_len = cache.seq_len
    attn_scale = 1.0 / math.sqrt(float(head_dim))
    lib = get_lib()

    shifts = np.arange(8, dtype=np.uint32) * np.uint32(3)
    k_rot_by_head: list[np.ndarray] = []
    for kvh in range(cache.n_kv_heads):
        p = cache.k_packed[0, kvh, :seq_len].reshape(seq_len, padded_dim // 8, 3).astype(np.uint32)
        bits24 = p[:, :, 0] | (p[:, :, 1] << np.uint32(8)) | (p[:, :, 2] << np.uint32(16))
        codes = ((bits24[:, :, None] >> shifts) & np.uint32(7)).reshape(seq_len, padded_dim)
        k_rot = cache.codebook[codes] * cache.k_scales[0, kvh, :seq_len, None]
        k_rot_by_head.append(k_rot)

    q_np = np.ascontiguousarray(q.detach().cpu().to(torch.float32).numpy(), dtype=np.float32)
    if padded_dim > head_dim:
        q_np = np.ascontiguousarray(
            np.pad(q_np, ((0, 0), (0, padded_dim - head_dim)), mode="constant"),
            dtype=np.float32,
        )

    scores = np.empty((n_q_heads, seq_len), dtype=np.float32)
    for qh in range(n_q_heads):
        kvh = qh // gqa_ratio
        q_rot = np.ascontiguousarray(q_np[qh].copy(), dtype=np.float32)
        lib.mate_isoquant_rotate(np_ptr(q_rot), np_ptr(cache.quats_k[kvh]), padded_dim, 0)
        scores[qh] = (k_rot_by_head[kvh] @ q_rot) * attn_scale

    return torch.from_numpy(scores)


def _evaluate_backend(
    name: str,
    cache: Any,
    k: torch.Tensor,
    v: torch.Tensor,
    queries: list[torch.Tensor],
    needle_positions: list[int],
    ref_outputs: list[torch.Tensor],
    fp16_bytes: int,
    device: torch.device,
    warmup: int,
    iters: int,
    is_isoquant: bool = False,
) -> dict[str, Any]:
    _sync_device(device)
    t_pack0 = time.perf_counter()
    cache.append(k, v)
    _sync_device(device)
    pack_ms = (time.perf_counter() - t_pack0) * 1000.0

    q_devs = [q.to(device) for q in queries]

    # Measure retrieval accuracy and output fidelity across all 5 needle queries.
    top1_hits = 0
    total_trials = 0
    cos_vals: list[float] = []
    rel_l2_vals: list[float] = []
    abs_l2_vals: list[float] = []

    for q_cpu, q_dev, pos, out_ref in zip(queries, q_devs, needle_positions, ref_outputs):
        if is_isoquant:
            scores = _isoquant_attention_scores(cache, q_cpu)
        else:
            scores = cache.attention_scores(q_dev).detach().cpu()
        pred_top1 = scores.argmax(dim=-1)
        top1_hits += int((pred_top1 == pos).sum().item())
        total_trials += int(pred_top1.numel())

        out = cache.decode_attention(q_dev).detach().cpu().to(torch.float32)
        cos = F.cosine_similarity(out, out_ref, dim=-1)
        diff_l2 = torch.linalg.norm(out - out_ref, dim=-1)
        ref_l2 = torch.clamp(torch.linalg.norm(out_ref, dim=-1), min=1e-12)
        rel_l2 = diff_l2 / ref_l2

        cos_vals.extend(cos.tolist())
        rel_l2_vals.extend(rel_l2.tolist())
        abs_l2_vals.extend(diff_l2.tolist())

    # Benchmark steady-state decode latency on a single query [n_q_heads, head_dim].
    q_bench = q_devs[0]
    for _ in range(warmup):
        _ = cache.decode_attention(q_bench)
    _sync_device(device)

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = cache.decode_attention(q_bench)
        _sync_device(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mem_bytes = int(cache.memory_bytes())
    return {
        "method": name,
        "memory_bytes": mem_bytes,
        "memory_kb": mem_bytes / 1024.0,
        "fp16_bytes": fp16_bytes,
        "compression_ratio": fp16_bytes / float(max(mem_bytes, 1)),
        "needle_top1_acc": top1_hits / float(max(total_trials, 1)),
        "needle_hits": top1_hits,
        "needle_trials": total_trials,
        "cosine_sim_mean": float(statistics.fmean(cos_vals)),
        "cosine_sim_min": float(min(cos_vals)),
        "rel_l2_mean": float(statistics.fmean(rel_l2_vals)),
        "rel_l2_max": float(max(rel_l2_vals)),
        "abs_l2_mean": float(statistics.fmean(abs_l2_vals)),
        "abs_l2_max": float(max(abs_l2_vals)),
        "pack_ms": pack_ms,
        "decode_ms": float(statistics.median(latencies_ms)),
    }


def run_benchmark(
    seq_lens: list[int],
    n_q_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    device_str: str = "auto",
    seed: int = 42,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    device = _select_device(device_str)
    results_by_seq: list[dict[str, Any]] = []

    print(
        f"Long-Context KV Cache Benchmark | device={device} | "
        f"n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim}"
    )
    print("Distribution: Gaussian + persistent RoPE key channel outliers + 5 planted needles")

    for idx, seq_len in enumerate(seq_lens):
        data = _generate_outlier_kv_and_needles(
            seq_len=seq_len,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            seed=seed + idx * 997,
        )
        k, v = data["k"], data["v"]
        queries = data["queries"]
        needle_positions = data["needle_positions"]

        # Exact FP32 reference and sanity check on reference needle recovery.
        ref_outputs: list[torch.Tensor] = []
        ref_hits = 0
        ref_total = 0
        for q, pos in zip(queries, needle_positions):
            out_ref, scores_ref = _fp32_reference_attention(k, v, q)
            ref_outputs.append(out_ref)
            ref_hits += int((scores_ref.argmax(dim=-1) == pos).sum().item())
            ref_total += n_q_heads
        ref_acc = ref_hits / float(ref_total)

        fp16_bytes = n_kv_heads * seq_len * head_dim * 2 * 2

        backends: list[tuple[str, Any, bool]] = [
            ("FP16 (exact)", FP16KVCache(n_kv_heads, head_dim, device), False),
            ("Uniform K4V4", UniformSymmetricKVCache(n_kv_heads, head_dim, bits=4, device=device), False),
            ("Uniform K3V3", UniformSymmetricKVCache(n_kv_heads, head_dim, bits=3, device=device), False),
            (
                "IsoQuant 3b",
                IsoQuantKVCache(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    max_seq_len=seq_len,
                    batch_size=1,
                    fp16_token_budget=0,
                    seed=seed + idx * 31,
                ),
                True,
            ),
            (
                "E8 Lattice 3.0",
                E8LatticeKVCache(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    max_seq_len=seq_len,
                    batch_size=1,
                    rate="3.0",
                    device=device,
                    seed=seed + idx * 31,
                ),
                False,
            ),
            (
                "E8 Lattice 3.4",
                E8LatticeKVCache(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    max_seq_len=seq_len,
                    batch_size=1,
                    rate="3.375",
                    device=device,
                    seed=seed + idx * 31,
                ),
                False,
            ),
        ]

        rows: list[dict[str, Any]] = []
        for label, cache, is_iso in backends:
            row = _evaluate_backend(
                name=label,
                cache=cache,
                k=k,
                v=v,
                queries=queries,
                needle_positions=needle_positions,
                ref_outputs=ref_outputs,
                fp16_bytes=fp16_bytes,
                device=device,
                warmup=warmup,
                iters=iters,
                is_isoquant=is_iso,
            )
            rows.append(row)

        print(f"\n=== seq_len={seq_len} (needles={needle_positions}, FP32 ref top-1={ref_acc * 100:.1f}%) ===")
        header = (
            f"{'Method':<14} | {'KV KB':>8} | {'Comp':>6} | {'Top1':>6} | "
            f"{'CosMean':>7} | {'RelL2Mean':>9} | {'RelL2Max':>8} | {'Decode ms':>9}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            print(
                f"{r['method']:<14} | {r['memory_kb']:8.1f} | {r['compression_ratio']:5.2f}x | "
                f"{r['needle_top1_acc'] * 100:5.1f}% | {r['cosine_sim_mean']:7.4f} | "
                f"{r['rel_l2_mean']:9.4f} | {r['rel_l2_max']:8.4f} | {r['decode_ms']:9.2f}"
            )

        results_by_seq.append(
            {
                "seq_len": seq_len,
                "needle_positions": needle_positions,
                "fp32_ref_top1_acc": ref_acc,
                "methods": rows,
            }
        )

    return {
        "config": {
            "seq_lens": seq_lens,
            "n_q_heads": n_q_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "device": str(device),
            "seed": seed,
            "warmup": warmup,
            "iters": iters,
        },
        "results": results_by_seq,
    }


def _parse_seq_lens(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("--seq-lens must contain at least one positive integer")
    vals = [int(p) for p in parts]
    if any(v <= 0 for v in vals):
        raise ValueError(f"--seq-lens values must be positive, got {vals}")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark IsoQuant 3-bit KV cache vs FP16 and uniform K4V4/K3V3."
    )
    parser.add_argument("--seq-lens", type=str, default="512,2048,8192", help="Comma-separated sequence lengths")
    parser.add_argument("--n-q-heads", type=int, default=16, help="Number of query heads")
    parser.add_argument("--n-kv-heads", type=int, default=4, help="Number of KV heads (GQA)")
    parser.add_argument("--head-dim", type=int, default=128, help="Per-head dimension")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup decode iterations")
    parser.add_argument("--iters", type=int, default=5, help="Timed decode iterations")
    args = parser.parse_args()

    seq_lens = _parse_seq_lens(args.seq_lens)
    report = run_benchmark(
        seq_lens=seq_lens,
        n_q_heads=args.n_q_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        device_str=args.device,
        seed=args.seed,
        warmup=args.warmup,
        iters=args.iters,
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON results to {out_path}")


if __name__ == "__main__":
    main()
