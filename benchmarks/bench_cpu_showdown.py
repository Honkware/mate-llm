#!/usr/bin/env python3
"""Head-to-head CPU decode benchmark: loom (HRQ & IH4 Mojo 1.2) vs llama.cpp & ik_llama.cpp."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from loom.cpu_runner import CpuFastDecodeRunner
from loom.cptc import make_codebook
from loom.linear import HRQLinear, TrellisLinear
from loom.quantize import (
    HRQMatrix,
    HRQ_PAIR2D_25B,
    QuantizedMatrix,
    hrq_codes_shape,
    hrq_format_name,
    resolve_hrq_format,
)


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


def _make_hrq_linear(
    in_f: int,
    out_f: int,
    bits: float,
    hrq_fmt: int | None = None,
    seed: int = 0,
) -> HRQLinear:
    fmt = resolve_hrq_format(codec="hrq", bits=bits, hrq_fmt=hrq_fmt)
    padded_in = ((in_f + 127) // 128) * 128
    n_groups = padded_in // 128
    code_shape = hrq_codes_shape(fmt, out_f, padded_in)
    rng = np.random.default_rng(seed)
    high = 32 if fmt == HRQ_PAIR2D_25B else 256
    codes = rng.integers(0, high, size=code_shape, dtype=np.uint8)
    scales = rng.uniform(0.01, 0.05, size=(out_f, n_groups)).astype(np.float16)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(padded_in,))
    qm = HRQMatrix(
        out_features=out_f,
        in_features=in_f,
        padded_in=padded_in,
        hrq_fmt=fmt,
        codes=torch.from_numpy(codes),
        scales_f16=torch.from_numpy(scales),
        signs_in=torch.from_numpy(signs),
        role="dense",
        codec=hrq_format_name(fmt),
    )
    return HRQLinear(qm)


class _SyntheticQwen3(nn.Module):
    """Exact Qwen3 architecture with random packed HRQ or CPTC-IH4 weights (zero quant wait)."""

    def __init__(
        self,
        num_layers: int,
        hidden: int,
        inter: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        vocab: int,
        bits: float,
        codec: str = "hrq",
        lm_bits: float = 4.0,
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

        def _make_lin(in_f: int, out_f: int, b: float, seed: int) -> nn.Module:
            if codec == "hrq":
                return _make_hrq_linear(in_f, out_f, bits=b, seed=seed)
            return _make_ih4_linear(in_f, out_f, bits=int(b), seed=seed)

        layers = nn.ModuleList()
        for li in range(num_layers):
            blk = nn.Module()
            blk.input_layernorm = _RMSNorm(hidden)
            blk.post_attention_layernorm = _RMSNorm(hidden)
            attn = nn.Module()
            attn.q_proj = _make_lin(hidden, q_dim, bits, seed=li * 10 + 1)
            attn.k_proj = _make_lin(hidden, kv_dim, bits, seed=li * 10 + 2)
            attn.v_proj = _make_lin(hidden, kv_dim, bits, seed=li * 10 + 3)
            # Share signs across Q/K/V and Gate/Up to match quantize_model()
            attn.k_proj.signs_in = attn.q_proj.signs_in
            attn.v_proj.signs_in = attn.q_proj.signs_in
            attn.o_proj = _make_lin(q_dim, hidden, bits, seed=li * 10 + 4)
            attn.q_norm = _RMSNorm(head_dim)
            attn.k_norm = _RMSNorm(head_dim)
            blk.self_attn = attn

            mlp = nn.Module()
            mlp.gate_proj = _make_lin(hidden, inter, bits, seed=li * 10 + 5)
            mlp.up_proj = _make_lin(hidden, inter, bits, seed=li * 10 + 6)
            mlp.up_proj.signs_in = mlp.gate_proj.signs_in
            mlp.down_proj = _make_lin(inter, hidden, bits, seed=li * 10 + 7)
            blk.mlp = mlp
            layers.append(blk)

        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, hidden)
        inner.embed_tokens.weight.data.uniform_(-0.02, 0.02)
        inner.layers = layers
        inner.norm = _RMSNorm(hidden)
        self.model = inner
        self.lm_head = _make_lin(hidden, vocab, lm_bits, seed=9999)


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


def _fmt_bits(bits: float) -> str:
    return f"{int(bits)}b" if abs(bits - round(bits)) < 1e-6 else f"{bits:g}b"


def bench_model(
    arch_name: str,
    bits: float,
    codec: str,
    threads_list: list[int],
    depths: list[int],
    m_batches: list[int],
    n_steps: int,
    pp_len: int = 128,
) -> dict[str, Any]:
    cfg = ARCHS[arch_name]
    model = _SyntheticQwen3(bits=bits, codec=codec, lm_bits=4.0, **cfg)
    max_seq = max(depths) + max(256, pp_len + 128)
    bits_tag = _fmt_bits(bits)
    res: dict[str, Any] = {"arch": arch_name, "codec": codec, "bits": bits, "runs": []}

    for n_threads in threads_list:
        runner = CpuFastDecodeRunner(
            model,
            max_seq_len=max_seq,
            num_threads=n_threads,
            m_max=max(max(m_batches), 8),
        )
        kern = runner.codec if codec == "hrq" else ("u7_lut" if runner.use_u7_lut else "r8")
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
                    "codec": codec,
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
                    f"[loom-cpu {arch_name} {codec} {bits_tag} {kern} t={n_threads} pp{pp_len}@d{depth}] "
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
                    "codec": codec,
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
                    f"[loom-cpu {arch_name} {codec} {bits_tag} {kern} t={n_threads} d={depth:4d} M={m}] "
                    f"{tok_s:6.2f} tok/s ({ms_step:6.2f} ms/step)",
                    flush=True,
                )
        runner.close()
        del runner
        gc.collect()
    del model
    gc.collect()
    return res


def _load_baselines(path: Path) -> dict[tuple[str, str, int, str], float]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str, int, str], float] = {}
    for row in data.get("benchmarks", []):
        key = (
            str(row.get("engine", "")),
            str(row.get("model", "")),
            int(row.get("n_threads", 0)),
            str(row.get("test", "")),
        )
        ts = row.get("avg_ts")
        if ts is not None:
            # Keep the fastest config_tag per (engine, model, threads, test).
            prev = out.get(key)
            val = float(ts)
            if prev is None or val > prev:
                out[key] = val
    return out


def _print_comparison_table(
    results: list[dict[str, Any]],
    baselines: dict[tuple[str, str, int, str], float],
) -> None:
    if not baselines:
        return
    print("\n=== Side-by-Side CPU Showdown vs llama.cpp / ik_llama.cpp (tok/s) ===")
    header = (
        f"{'Arch':11s} {'Codec/Bits':16s} {'t':2s} {'d':4s} | "
        f"{'M=1':7s} {'M=4':7s} {'M=8':7s} | "
        f"{'llama Q2K':9s} {'ik Q2K':8s} {'ik IQ4XS':8s} {'ik Q4KM':8s}"
    )
    print(header)
    print("-" * len(header))

    grouped: dict[tuple[str, str, float, int, int], dict[int, float]] = {}
    for entry in results:
        for r in entry["runs"]:
            if not str(r["test"]).startswith("M"):
                continue
            k = (str(r["arch"]), str(r["codec"]), float(r["bits"]), int(r["threads"]), int(r["depth"]))
            grouped.setdefault(k, {})[int(r["m"])] = float(r["tok_s"])

    for (arch, codec, bits, thr, depth), m_map in sorted(grouped.items()):
        t_key = f"tg64@d{depth}"
        l_q2 = baselines.get(("llama.cpp", f"{arch}-Q2_K", thr, t_key))
        ik_q2 = baselines.get(("ik_llama.cpp", f"{arch}-Q2_K", thr, t_key))
        ik_iq4 = baselines.get(("ik_llama.cpp", f"{arch}-IQ4_XS", thr, t_key))
        ik_q4 = baselines.get(("ik_llama.cpp", f"{arch}-Q4_K_M", thr, t_key))

        def _fmt(v: float | None, w: int) -> str:
            return f"{v:{w}.2f}" if v is not None else f"{'-':>{w}s}"

        tag = f"{codec}-{_fmt_bits(bits)}"
        print(
            f"{arch:11s} {tag:16s} {thr:2d} {depth:4d} | "
            f"{_fmt(m_map.get(1), 7)} {_fmt(m_map.get(4), 7)} {_fmt(m_map.get(8), 7)} | "
            f"{_fmt(l_q2, 9)} {_fmt(ik_q2, 8)} {_fmt(ik_iq4, 8)} {_fmt(ik_q4, 8)}"
        )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--codec", choices=["hrq", "ih4", "both"], default="hrq")
    p.add_argument("--models", nargs="+", default=["Qwen3-1.7B", "Qwen3-4B"])
    p.add_argument("--bits", nargs="+", type=float, default=None)
    p.add_argument("--threads", nargs="+", type=int, default=[2])
    p.add_argument("--depths", nargs="+", type=int, default=[0, 1024])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--pp", type=int, default=128)
    p.add_argument("--baselines", type=str, default="/tmp/cpu_bench_engines/cpu_baselines.json")
    p.add_argument("--out", type=str, default="/tmp/cpu_bench_engines/loom_cpu_results.json")
    args = p.parse_args()

    codecs = ["hrq", "ih4"] if args.codec == "both" else [args.codec]
    all_out: list[dict[str, Any]] = []
    for c in codecs:
        bits_list = args.bits if args.bits is not None else ([2.0, 2.5, 3.0, 4.0] if c == "hrq" else [2.0, 3.0, 4.0])
        for m in args.models:
            for b in bits_list:
                if c == "ih4" and abs(b - round(b)) > 1e-6:
                    continue
                all_out.append(
                    bench_model(m, b, c, args.threads, args.depths, args.batches, args.steps, pp_len=args.pp)
                )

    baselines = _load_baselines(Path(args.baselines))
    _print_comparison_table(all_out, baselines)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

