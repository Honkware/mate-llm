"""Command-line entry point for loom."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .gguf_import import quantize_gguf_to_loom
from .hf import export_quantized_model, quantize_model
from .moe import RoleQuantPolicy
from .quantize import load_checkpoint


def _cmd_bench(_args: argparse.Namespace) -> None:
    repo = Path(__file__).resolve().parent.parent
    bench_bin = repo / "mojo" / "loom_bench"
    bench_src = repo / "mojo" / "bench.mojo"
    if not bench_bin.is_file():
        mojo_bin = Path(sys.executable).parent / "mojo"
        subprocess.run(
            [str(mojo_bin), "build", "-O3", "-I", str(repo / "mojo"), str(bench_src), "-o", str(bench_bin)],
            check=True,
        )
    subprocess.run([str(bench_bin)], check=True)


def _cmd_inspect(args: argparse.Namespace) -> None:
    qms, extra, meta = load_checkpoint(args.checkpoint)
    total_bytes = sum(qm.compressed_bytes for qm in qms.values())
    total_params = sum(qm.out_features * qm.in_features for qm in qms.values())
    avg_bpw = (total_bytes * 8.0) / max(1, total_params)
    summary = {
        "checkpoint": str(args.checkpoint),
        "quantized_layers": len(qms),
        "extra_tensors": len(extra),
        "total_params": total_params,
        "compressed_mb": round(total_bytes / (1024 * 1024), 3),
        "avg_bpw": round(avg_bpw, 3),
        "model_meta": meta,
    }
    print(json.dumps(summary, indent=2))


def _cmd_quantize(args: argparse.Namespace) -> None:
    policy = RoleQuantPolicy(
        dense_bits=args.bits,
        routed_expert_bits=args.routed_bits,
        trellis_depth=args.depth,
        beam_width=args.beam,
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.source.lower().endswith(".gguf"):
        src_path = Path(args.source)
        if not src_path.is_file():
            print(f"quantize failed: GGUF file not found: {src_path}", file=sys.stderr)
            sys.exit(1)
        report = quantize_gguf_to_loom(src_path, out_path, policy=policy, mode="mse")
    else:
        import torch

        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            print(
                "quantize failed: transformers is required for Hugging Face models (install loom-quant[hf])",
                file=sys.stderr,
            )
            sys.exit(1)

        model = AutoModelForCausalLM.from_pretrained(args.source, dtype=torch.float32)
        report = quantize_model(model, policy=policy, mode="mse")
        export_quantized_model(model, str(out_path))

    elapsed = time.perf_counter() - t0
    summary = {
        "source": args.source,
        "output": str(out_path),
        "layers_quantized": report.layers_quantized,
        "original_mb": round(report.original_bytes / (1024 * 1024), 3),
        "quantized_mb": round(report.quantized_bytes / (1024 * 1024), 3),
        "avg_bpw": round(report.avg_bpw, 3),
        "compression_ratio": round(report.compression_ratio, 3),
        "by_role": report.by_role,
        "elapsed_sec": round(elapsed, 3),
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(prog="loom", description="CPTC-TQIR trellis quantization and Trellis-QLoRA CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench", help="Run native Mojo kernel microbenchmarks")
    p_bench.set_defaults(func=_cmd_bench)

    p_ins = sub.add_parser("inspect", help="Inspect a loom Safetensors checkpoint")
    p_ins.add_argument("checkpoint", type=Path)
    p_ins.set_defaults(func=_cmd_inspect)

    p_q = sub.add_parser("quantize", help="Quantize a GGUF file or Hugging Face model to CPTC-TQIR Safetensors")
    p_q.add_argument("source", help="Path to a .gguf file or a Hugging Face model ID/directory")
    p_q.add_argument("-o", "--output", type=Path, required=True, help="Output .safetensors checkpoint path")
    p_q.add_argument("--bits", type=int, default=3, help="CPTC-TQIR bitwidth for dense layers (default: 3)")
    p_q.add_argument("--routed-bits", type=int, default=2, help="CPTC-TQIR bitwidth for routed MoE experts (default: 2)")
    p_q.add_argument("--depth", type=int, default=10, help="Trellis depth L in [6, 16] (default: 10)")
    p_q.add_argument("--beam", type=int, default=0, help="Beam width for Viterbi search; 0 uses exact Viterbi (default: 0)")
    p_q.set_defaults(func=_cmd_quantize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
