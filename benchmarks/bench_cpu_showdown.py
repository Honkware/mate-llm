#!/usr/bin/env python3
"""Head-to-head CPU decode benchmark: loom (Mojo 1.2 IH4-VNNI/AVX2) vs llama.cpp & ik_llama.cpp."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from loom.cpu_runner import CpuFastDecodeRunner
from loom.cptc import make_codebook
from loom.linear import TrellisLinear
from loom.quantize import QuantizedMatrix


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight).to(x.dtype)


def _make_ih4_linear(in_f: int, out_f: int, bits: int, depth: int = 10, seed: int = 0) -> TrellisLinear:
    subspace_dim = 128 if (in_f % 128 == 0) else 64
    padded_in = ((in_f + subspace_dim - 1) // subspace_dim) * subspace_dim
    tile_rows = 256 // subspace_dim
    n_blocks = (out_f + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    n_tiles = n_blocks * n_groups
    bytes_per_tile = (256 * bits) >> 3
    cb = make_codebook(bits=bits, trellis_depth=depth, ih4_dp4a=True)
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(n_tiles * bytes_per_tile,), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.05, size=(n_tiles,)).astype(np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(padded_in,))
    qm = QuantizedMatrix(
        out_features=out_f,
        in_features=in_f,
        padded_in=padded_in,
        bits=bits,
        trellis_depth=depth,
        a0=cb.a0,
        a1=cb.a1,
        i8_scale=cb.i8_scale,
        packed=torch.from_numpy(packed),
        tile_scales=torch.from_numpy(scales),
        lut_f32=torch.from_numpy(cb.lut_f32.copy()),
        lut_i8=torch.from_numpy(cb.lut_i8.copy()),
        lut_e2m5=torch.from_numpy(cb.lut_e2m5.copy()),
        signs_in=torch.from_numpy(signs),
        role="dense",
        codec="cptc",
        subspace_dim=subspace_dim,
    )
    return TrellisLinear(qm)


class _SyntheticQwen3(nn.Module):
    """Exact Qwen3 architecture with random packed CPTC-IH4 weights (zero quant wait)."""

    def __init__(
        self,
        num_layers: int,
        hidden: int,
        inter: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        vocab: int,
        bits: int,
        lm_bits: int = 4,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=hidden,
            intermediate_size=inter,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
        )
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        layers = nn.ModuleList()
        for li in range(num_layers):
            blk = nn.Module()
            blk.input_layernorm = _RMSNorm(hidden)
            blk.post_attention_layernorm = _RMSNorm(hidden)
            attn = nn.Module()
            attn.q_proj = _make_ih4_linear(hidden, q_dim, bits, seed=li * 10 + 1)
            attn.k_proj = _make_ih4_linear(hidden, kv_dim, bits, seed=li * 10 + 2)
            attn.v_proj = _make_ih4_linear(hidden, kv_dim, bits, seed=li * 10 + 3)
            # Share signs across Q/K/V and Gate/Up to match quantize_model()
            attn.k_proj.signs_in = attn.q_proj.signs_in
            attn.v_proj.signs_in = attn.q_proj.signs_in
            attn.o_proj = _make_ih4_linear(q_dim, hidden, bits, seed=li * 10 + 4)
            attn.q_norm = _RMSNorm(head_dim)
            attn.k_norm = _RMSNorm(head_dim)
            blk.self_attn = attn

            mlp = nn.Module()
            mlp.gate_proj = _make_ih4_linear(hidden, inter, bits, seed=li * 10 + 5)
            mlp.up_proj = _make_ih4_linear(hidden, inter, bits, seed=li * 10 + 6)
            mlp.up_proj.signs_in = mlp.gate_proj.signs_in
            mlp.down_proj = _make_ih4_linear(inter, hidden, bits, seed=li * 10 + 7)
            blk.mlp = mlp
            layers.append(blk)

        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, hidden)
        inner.embed_tokens.weight.data.uniform_(-0.02, 0.02)
        inner.layers = layers
        inner.norm = _RMSNorm(hidden)
        self.model = inner
        self.lm_head = _make_ih4_linear(hidden, vocab, lm_bits, seed=9999)


ARCHS: dict[str, dict[str, int]] = {
    "Qwen3-1.7B": {
        "num_layers": 28,
        "hidden": 2048,
        "inter": 6144,
        "n_heads": 16,
        "n_kv_heads": 8,
        "head_dim": 128,
        "vocab": 151936,
    },
    "Qwen3-4B": {
        "num_layers": 36,
        "hidden": 2560,
        "inter": 9728,
        "n_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "vocab": 151936,
    },
}


def bench_model(
    arch_name: str,
    bits: int,
    threads_list: list[int],
    depths: list[int],
    m_batches: list[int],
    n_steps: int,
    pp_len: int = 128,
) -> dict[str, Any]:
    cfg = ARCHS[arch_name]
    model = _SyntheticQwen3(bits=bits, lm_bits=4, **cfg)
    max_seq = max(depths) + max(256, pp_len + 128)
    res: dict[str, Any] = {"arch": arch_name, "bits": bits, "runs": []}

    for n_threads in threads_list:
        runner = CpuFastDecodeRunner(
            model,
            max_seq_len=max_seq,
            num_threads=n_threads,
            m_max=max(max(m_batches), 8),
        )
        kern = "u7_lut" if runner.use_u7_lut else "r8"
        for depth in depths:
            runner.reset()
            if depth > 0:
                prompt = np.arange(1, depth + 1, dtype=np.int64) % 1000 + 10
                runner.forward_tokens(prompt, pos=0, last_only=True)

            # Measure prompt prefill (pp128) with last_only=True (single lm_head projection).
            if pp_len > 0:
                pp_toks = np.arange(1, pp_len + 1, dtype=np.int64) % 1000 + 20
                runner.forward_tokens(pp_toks[: min(8, pp_len)], pos=depth, last_only=True)
                runner.crop(depth)
                t_start = time.perf_counter()
                runner.forward_tokens(pp_toks, pos=depth, last_only=True)
                elapsed = time.perf_counter() - t_start
                runner.crop(depth)
                pp_ts = pp_len / elapsed
                pp_ms = elapsed * 1000.0
                row = {
                    "arch": arch_name,
                    "bits": bits,
                    "kernel": kern,
                    "threads": n_threads,
                    "depth": depth,
                    "test": f"pp{pp_len}@d{depth}",
                    "m": pp_len,
                    "tok_s": round(pp_ts, 2),
                    "ms_step": round(pp_ms, 2),
                }
                res["runs"].append(row)
                print(
                    f"[loom-cpu {arch_name} {bits}b {kern} t={n_threads} pp{pp_len}@d{depth}] "
                    f"{pp_ts:6.2f} tok/s ({pp_ms:6.2f} ms)",
                    flush=True,
                )

            # Measure M=1, M=4, M=8 decode/verify steps.
            for m in m_batches:
                toks = np.full((m,), 42, dtype=np.int64)
                runner.forward_tokens(toks, pos=depth)
                t_start = time.perf_counter()
                steps = max(4, n_steps // m)
                for s in range(steps):
                    runner.forward_tokens(toks, pos=depth + m + s * m)
                elapsed = time.perf_counter() - t_start
                tok_s = (steps * m) / elapsed
                ms_step = (elapsed / steps) * 1000.0
                row = {
                    "arch": arch_name,
                    "bits": bits,
                    "kernel": kern,
                    "threads": n_threads,
                    "depth": depth,
                    "test": f"M{m}@d{depth}",
                    "m": m,
                    "tok_s": round(tok_s, 2),
                    "ms_step": round(ms_step, 2),
                }
                res["runs"].append(row)
                print(
                    f"[loom-cpu {arch_name} {bits}b {kern} t={n_threads} d={depth:4d} M={m}] "
                    f"{tok_s:6.2f} tok/s ({ms_step:6.2f} ms/step)",
                    flush=True,
                )
        runner.close()
        del runner
        gc.collect()
    del model
    gc.collect()
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["Qwen3-1.7B", "Qwen3-4B"])
    p.add_argument("--bits", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--threads", nargs="+", type=int, default=[1, 2])
    p.add_argument("--depths", nargs="+", type=int, default=[0, 1024])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--pp", type=int, default=128)
    p.add_argument("--out", type=str, default="/tmp/cpu_bench_engines/loom_cpu_results.json")
    args = p.parse_args()

    all_out: list[dict[str, Any]] = []
    for m in args.models:
        for b in args.bits:
            all_out.append(bench_model(m, b, args.threads, args.depths, args.batches, args.steps, pp_len=args.pp))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
