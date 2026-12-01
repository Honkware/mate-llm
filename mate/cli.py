"""Command-line entry point for MATE (Memory-Aligned Trellis Engine)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .exl3_import import convert_exl3_to_mate
from .gguf_import import quantize_gguf_to_mate
from .hf import export_quantized_model, quantize_model
from .mlx_import import (
    convert_awq_gptq_to_mate,
    convert_bnb_nf4_to_mate,
    convert_fp4_to_mate,
    convert_fp8_to_mate,
    convert_mlx_to_mate,
    detect_checkpoint_format,
)
from .moe import RoleQuantPolicy
from .model_resolver import (
    OfflineCacheMissError,
    SHORT_ALIASES,
    inspect_checkpoint_summary,
    is_offline_mode,
    normalize_model_spec,
)


def _cmd_bench(_args: argparse.Namespace) -> None:
    repo = Path(__file__).resolve().parent.parent
    bench_bin = repo / "mojo" / "mate_bench"
    bench_src = repo / "mojo" / "bench.mojo"
    if not bench_bin.is_file():
        mojo_bin = Path(sys.executable).parent / "mojo"
        subprocess.run(
            [str(mojo_bin), "build", "-O3", "-I", str(repo / "mojo"), str(bench_src), "-o", str(bench_bin)],
            check=True,
        )
    subprocess.run([str(bench_bin)], check=True)


def _cmd_inspect(args: argparse.Namespace) -> None:
    summary = inspect_checkpoint_summary(args.checkpoint, offline=getattr(args, "offline", False))
    print(json.dumps(summary, indent=2))


def _cmd_pull(args: argparse.Namespace) -> None:
    if is_offline_mode(getattr(args, "offline", False)):
        raise OfflineCacheMissError("mate pull requires network access; unset --offline / HF_HUB_OFFLINE.")

    raw = normalize_model_spec(args.model)
    if "/" not in raw:
        mapped = SHORT_ALIASES.get(raw.lower().replace("_", "-")) or SHORT_ALIASES.get(raw.lower())
        if mapped is None:
            raise ValueError(f"cannot pull unknown alias {args.model!r}; pass owner/repo")
        repo_id = mapped
    else:
        repo_id = raw

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for mate pull (install mate-llm[hf])") from exc

    local_dir = snapshot_download(repo_id=repo_id, revision=args.revision)
    payload = {
        "repo_id": repo_id,
        "revision": args.revision,
        "local_dir": str(local_dir),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Pulled {repo_id} -> {local_dir}")


def _detect_cached_repo_format(repo: Any) -> str:
    for rev in getattr(repo, "revisions", ()) or ():
        for fobj in getattr(rev, "files", ()) or ():
            fname = getattr(fobj, "file_name", "")
            if fname == "mate_index.json":
                return "mate_sharded"
            if fname.endswith(".mate.safetensors"):
                return "mate_single"
            if fname.endswith(".gguf"):
                return "gguf"
    return "hf"


def _cmd_ls(args: argparse.Namespace) -> None:
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for mate ls (install mate-llm[hf])") from exc
    try:
        from huggingface_hub import CacheNotFound
    except ImportError:
        from huggingface_hub.errors import CacheNotFound

    rows: list[dict[str, Any]] = []
    try:
        cache_info = scan_cache_dir()
    except (CacheNotFound, FileNotFoundError):
        cache_info = None

    if cache_info is not None:
        for repo in sorted(cache_info.repos, key=lambda r: r.repo_id):
            if getattr(repo, "repo_type", "model") != "model":
                continue
            size_bytes = int(getattr(repo, "size_on_disk", 0))
            rows.append(
                {
                    "repo_id": repo.repo_id,
                    "format": _detect_cached_repo_format(repo),
                    "size_bytes": size_bytes,
                    "size_gb": round(size_bytes / 1e9, 3),
                    "revisions": len(getattr(repo, "revisions", ()) or ()),
                }
            )

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    if not rows:
        print("No cached models found in Hugging Face cache.")
        return

    headers = ["MODEL", "FORMAT", "SIZE_GB", "REVISIONS"]
    str_rows = [
        [r["repo_id"], r["format"], f"{r['size_gb']:.2f}", str(r["revisions"])]
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in str_rows)) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    for row in str_rows:
        print("  ".join(row[i].ljust(widths[i]) for i, _ in enumerate(headers)))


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

    src_path = Path(args.source).expanduser()
    source_id = str(src_path) if src_path.exists() else normalize_model_spec(args.source)
    detected_fmt = "hf"
    if src_path.exists():
        detected_fmt = detect_checkpoint_format(src_path)
    elif args.source.lower().endswith(".gguf"):
        print(f"quantize failed: GGUF file not found: {src_path}", file=sys.stderr)
        sys.exit(1)

    if detected_fmt == "gguf":
        gguf_target = src_path
        if src_path.is_dir():
            ggufs = sorted(src_path.glob("*.gguf"))
            if not ggufs:
                print(f"quantize failed: no .gguf file in {src_path}", file=sys.stderr)
                sys.exit(1)
            gguf_target = ggufs[0]
        report = quantize_gguf_to_mate(
            gguf_target,
            out_path,
            policy=policy,
            mode="mse",
            drop_mtp=args.drop_mtp,
            mmproj_gguf=args.mmproj,
        )
    elif detected_fmt == "exl3":
        report = convert_exl3_to_mate(src_path, out_path, policy=policy, mode="mse")
    elif detected_fmt == "mlx":
        report = convert_mlx_to_mate(src_path, out_path, policy=policy, mode="mse")
    elif detected_fmt == "fp8":
        report = convert_fp8_to_mate(src_path, out_path, policy=policy, mode="mse")
    elif detected_fmt in ("nvfp4", "mxfp4"):
        report = convert_fp4_to_mate(src_path, out_path, policy=policy, mode="mse")
    elif detected_fmt in ("awq", "gptq"):
        report = convert_awq_gptq_to_mate(src_path, out_path, policy=policy, mode="mse", fmt=detected_fmt)
    elif detected_fmt == "bnb_nf4":
        report = convert_bnb_nf4_to_mate(src_path, out_path, policy=policy, mode="mse")
    else:
        import torch

        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            print(
                "quantize failed: transformers is required for Hugging Face models (install mate-llm[hf])",
                file=sys.stderr,
            )
            sys.exit(1)

        try:
            model = AutoModelForCausalLM.from_pretrained(source_id, dtype=torch.bfloat16)
        except ValueError:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(source_id, dtype=torch.bfloat16)
        report = quantize_model(
            model,
            policy=policy,
            mode="mse",
            target_bpw=args.target_bpw,
            double_hadamard=args.double_hadamard,
            quantize_towers=args.quantize_towers,
            tower_bits=args.tower_bits,
        )
        export_quantized_model(
            model,
            str(out_path),
            include_unquantized=True,
            drop_mtp=args.drop_mtp,
        )

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "source": args.source,
        "source_format": detected_fmt,
        "output": str(out_path),
        "layers_quantized": report.layers_quantized,
        "original_mb": round(report.original_bytes / (1024 * 1024), 3),
        "quantized_mb": round(report.quantized_bytes / (1024 * 1024), 3),
        "avg_bpw": round(report.avg_bpw, 3),
        "compression_ratio": round(report.compression_ratio, 3),
        "by_role": report.by_role,
        "elapsed_sec": round(elapsed, 3),
    }
    if report.bit_histogram:
        summary["bit_histogram"] = report.bit_histogram
    print(json.dumps(summary, indent=2))


def _normalize_speculative_arg(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in ("none", "off", "false", "0"):
        return None
    return cleaned


def _resolve_cli_hardware(args: argparse.Namespace):
    from .auto_fit import apply_hardware_overrides, detect_hardware

    hw = detect_hardware()
    return apply_hardware_overrides(
        hw,
        vram_gb=getattr(args, "vram_gb", None),
        ram_gb=getattr(args, "ram_gb", None),
        compute_capability=getattr(args, "compute_cap", None),
    )


def _resolve_launch_target_and_flags(
    args: argparse.Namespace,
    *,
    default_ctx: int,
) -> tuple[str, dict[str, Any], Any | None]:
    raw_model = args.model
    local_candidate = Path(raw_model).expanduser()
    norm_model = str(local_candidate) if local_candidate.exists() else normalize_model_spec(raw_model)
    offline = bool(getattr(args, "offline", False))

    if getattr(args, "no_auto_fit", False):
        target = norm_model
        if "/" not in target and not local_candidate.exists():
            mapped = SHORT_ALIASES.get(target.lower().replace("_", "-")) or SHORT_ALIASES.get(target.lower())
            if mapped:
                target = mapped
        flags = {
            "backend": getattr(args, "backend", None) or "auto",
            "device": getattr(args, "device", None),
            "quantize_bits": getattr(args, "bits", None),
            "use_isoquant_kv": not bool(getattr(args, "no_isoquant_kv", False)),
            "kv_backend": getattr(args, "kv_backend", None) or "auto",
            "max_seq_len": int(getattr(args, "ctx", None) or getattr(args, "max_seq_len", None) or default_ctx),
            "speculative": _normalize_speculative_arg(getattr(args, "speculative", "auto")),
            "draft_model": getattr(args, "draft_model", None),
        }
        return target, flags, None

    from .auto_fit import plan_model_fit

    hw = _resolve_cli_hardware(args)
    req_ctx = int(getattr(args, "ctx", None) or getattr(args, "max_seq_len", None) or default_ctx)
    plan = plan_model_fit(
        raw_model,
        hw,
        target_ctx=req_ctx,
        prefer_quality=bool(getattr(args, "prefer_quality", False)),
        offline=offline,
    )
    flags = dict(plan.to_cli_flags())

    # Apply explicit CLI overrides over the auto-fit plan.
    if getattr(args, "bits", None) is not None:
        flags["quantize_bits"] = args.bits
    if getattr(args, "device", None) is not None:
        flags["device"] = args.device
    if getattr(args, "no_isoquant_kv", False):
        flags["use_isoquant_kv"] = False
    if getattr(args, "kv_backend", None) not in (None, "auto"):
        flags["kv_backend"] = args.kv_backend
    if getattr(args, "backend", None) not in (None, "auto"):
        flags["backend"] = args.backend
    if getattr(args, "speculative", None) not in (None, "auto"):
        flags["speculative"] = _normalize_speculative_arg(args.speculative)
    if getattr(args, "draft_model", None) is not None:
        flags["draft_model"] = args.draft_model

    target = plan.canonical_target or norm_model
    return target, flags, plan


def _resolve_thinking_defaults(args: argparse.Namespace) -> tuple[bool | None, str | None]:
    default_enable_thinking: bool | None = False if getattr(args, "no_thinking", False) else None
    default_reasoning_effort: str | None = getattr(args, "reasoning_effort", None)
    if default_reasoning_effort == "none" and default_enable_thinking is None:
        default_enable_thinking = False
    return default_enable_thinking, default_reasoning_effort


def _cmd_serve(args: argparse.Namespace) -> None:
    from .server import serve_model

    target, flags, plan = _resolve_launch_target_and_flags(args, default_ctx=4096)
    if plan is not None:
        print(plan.format_table(), flush=True)
    default_enable_thinking, default_reasoning_effort = _resolve_thinking_defaults(args)

    serve_model(
        model_id_or_path=target,
        host=args.host,
        port=args.port,
        use_isoquant_kv=bool(flags["use_isoquant_kv"]),
        max_seq_len=int(flags["max_seq_len"]),
        quantize_bits=flags["quantize_bits"],
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        device=flags["device"],
        dtype=args.dtype,
        kv_backend=str(flags["kv_backend"]),
        e8_rate=args.e8_rate,
        backend=str(flags["backend"]),
        speculative=flags["speculative"],
        draft_model=flags["draft_model"],
        draft_bits=args.draft_bits,
        batch_spec_threshold=args.batch_spec_threshold,
        batch_spec_min=args.batch_spec_min,
        offline=bool(args.offline),
        default_enable_thinking=default_enable_thinking,
        default_reasoning_effort=default_reasoning_effort,
    )


def _cmd_chat(args: argparse.Namespace) -> None:
    from .server import MateEngine, _load_model_and_tokenizer, run_interactive_chat

    local_candidate = Path(args.model).expanduser()
    target = str(local_candidate) if local_candidate.exists() else normalize_model_spec(args.model)
    if "/" not in target and not local_candidate.exists():
        mapped = SHORT_ALIASES.get(target.lower().replace("_", "-")) or SHORT_ALIASES.get(target.lower())
        if mapped:
            target = mapped
    default_enable_thinking, default_reasoning_effort = _resolve_thinking_defaults(args)
    model, tokenizer = _load_model_and_tokenizer(
        target,
        quantize_bits=args.bits,
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        device=args.device,
        dtype=args.dtype,
        offline=bool(args.offline),
    )
    engine = MateEngine(
        model=model,
        tokenizer=tokenizer,
        model_name=target,
        use_isoquant_kv=not args.no_isoquant_kv,
        max_seq_len=args.max_seq_len,
        kv_backend=args.kv_backend,
        e8_rate=args.e8_rate,
        speculative=_normalize_speculative_arg(args.speculative),
        backend=args.backend,
        draft_model=args.draft_model,
        draft_bits=args.draft_bits,
        batch_spec_threshold=args.batch_spec_threshold,
        batch_spec_min=args.batch_spec_min,
        default_enable_thinking=default_enable_thinking,
        default_reasoning_effort=default_reasoning_effort,
    )
    run_interactive_chat(
        engine,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


def _cmd_fit(args: argparse.Namespace) -> None:
    from .auto_fit import plan_model_fit

    hw = _resolve_cli_hardware(args)
    plan = plan_model_fit(
        args.model,
        hw,
        target_ctx=args.ctx,
        prefer_quality=args.prefer_quality,
        offline=bool(args.offline),
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(plan.format_table())


def _cmd_run(args: argparse.Namespace) -> None:
    target, flags, plan = _resolve_launch_target_and_flags(args, default_ctx=8192)
    default_enable_thinking, default_reasoning_effort = _resolve_thinking_defaults(args)
    mode = "serve" if args.serve else ("one_shot" if args.prompt is not None else "interactive")
    resolved_launch: dict[str, Any] = {
        "mode": mode,
        "model": args.model,
        "resolved_model": plan.model_name if plan is not None else target,
        "canonical_target": target,
        "host": args.host,
        "port": args.port,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "reasoning_effort": default_reasoning_effort,
        "enable_thinking": default_enable_thinking,
        "launch_flags": flags,
    }
    if plan is not None:
        resolved_launch["fit_plan"] = plan.to_dict()

    if args.dry_run:
        if args.json:
            print(json.dumps(resolved_launch, indent=2))
            return
        if plan is not None:
            print(plan.format_table())
            print()
        print("Resolved launch config:")
        compact = {k: v for k, v in resolved_launch.items() if k != "fit_plan"}
        print(json.dumps(compact, indent=2))
        return

    if plan is not None:
        print(plan.format_table(), flush=True)

    if args.serve:
        from .server import serve_model

        serve_model(
            model_id_or_path=target,
            host=args.host,
            port=args.port,
            use_isoquant_kv=bool(flags["use_isoquant_kv"]),
            max_seq_len=int(flags["max_seq_len"]),
            quantize_bits=flags["quantize_bits"],
            checkpoint=str(args.checkpoint) if args.checkpoint else None,
            device=flags["device"],
            dtype=args.dtype,
            kv_backend=str(flags["kv_backend"]),
            e8_rate=args.e8_rate,
            backend=str(flags["backend"]),
            speculative=flags["speculative"],
            draft_model=flags["draft_model"],
            draft_bits=args.draft_bits,
            batch_spec_threshold=args.batch_spec_threshold,
            batch_spec_min=args.batch_spec_min,
            offline=bool(args.offline),
            default_enable_thinking=default_enable_thinking,
            default_reasoning_effort=default_reasoning_effort,
        )
        return

    from .server import MateEngine, _load_model_and_tokenizer, run_interactive_chat

    model, tokenizer = _load_model_and_tokenizer(
        target,
        quantize_bits=flags["quantize_bits"],
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        device=flags["device"],
        dtype=args.dtype,
        offline=bool(args.offline),
    )
    engine = MateEngine(
        model=model,
        tokenizer=tokenizer,
        model_name=target,
        use_isoquant_kv=bool(flags["use_isoquant_kv"]),
        max_seq_len=int(flags["max_seq_len"]),
        kv_backend=str(flags["kv_backend"]),
        e8_rate=args.e8_rate,
        speculative=flags["speculative"],
        backend=str(flags["backend"]),
        draft_model=flags["draft_model"],
        draft_bits=args.draft_bits,
        batch_spec_threshold=args.batch_spec_threshold,
        batch_spec_min=args.batch_spec_min,
        default_enable_thinking=default_enable_thinking,
        default_reasoning_effort=default_reasoning_effort,
    )

    if args.prompt is not None:
        messages: list[dict[str, str]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        for chunk in engine.stream_chat(
            messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        ):
            if chunk.text:
                sys.stdout.write(chunk.text)
                sys.stdout.flush()
        print()
        return

    run_interactive_chat(
        engine,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mate",
        description="MATE (Memory-Aligned Trellis Engine): CPTC-TQIR trellis quantization, serving, and Trellis-QLoRA CLI.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench", help="Run native Mojo kernel microbenchmarks")
    p_bench.set_defaults(func=_cmd_bench)

    p_ins = sub.add_parser("inspect", help="Inspect a MATE Safetensors checkpoint or repo header without loading weights")
    p_ins.add_argument("checkpoint", help="Path to checkpoint file/dir or Hugging Face repo ID")
    p_ins.add_argument("--offline", action="store_true", help="Do not make any network requests")
    p_ins.set_defaults(func=_cmd_inspect)

    p_pull = sub.add_parser("pull", help="Download a Hugging Face or MATE repository into the local HF cache")
    p_pull.add_argument("model", help="Hugging Face repo ID (owner/repo) or shorthand alias")
    p_pull.add_argument("--revision", default=None, help="Optional git revision/branch/tag to pull")
    p_pull.add_argument("--offline", action="store_true", help="Fail immediately if offline mode is active")
    p_pull.add_argument("--json", action="store_true", help="Emit pull result as JSON")
    p_pull.set_defaults(func=_cmd_pull)

    p_ls = sub.add_parser("ls", help="List locally cached Hugging Face and MATE models (100%% offline)")
    p_ls.add_argument("--json", action="store_true", help="Emit cached model list as JSON")
    p_ls.set_defaults(func=_cmd_ls)

    p_fit = sub.add_parser(
        "fit",
        help="Compute a hardware auto-fit plan and memory budget without downloading weights",
    )
    p_fit.add_argument("model", help="Model name/alias, HF repo ID, or local checkpoint path")
    p_fit.add_argument("--ctx", "--max-seq-len", dest="ctx", type=int, default=8192, help="Target context length in tokens (default: 8192)")
    p_fit.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM in GB (0 for CPU-only)")
    p_fit.add_argument("--ram-gb", type=float, default=None, help="Override detected host RAM in GB")
    p_fit.add_argument("--compute-cap", default=None, help="Override GPU compute capability (e.g. sm_89, sm_120a)")
    p_fit.add_argument("--prefer-quality", action="store_true", help="Prefer higher KV/weight precision over margin")
    p_fit.add_argument("--offline", action="store_true", help="Use only local paths and local HF cache (zero network)")
    p_fit.add_argument("--json", action="store_true", help="Emit the fit plan as JSON")
    p_fit.set_defaults(func=_cmd_fit)

    p_run = sub.add_parser(
        "run",
        help="Auto-fit a model to local hardware and run interactive chat, one-shot prompt, or HTTP server",
    )
    p_run.add_argument("model", help="Model name/alias, HF repo ID, or local model directory")
    p_run.add_argument("-p", "--prompt", default=None, help="Run a single non-interactive prompt and exit")
    p_run.add_argument("--serve", action="store_true", help="Launch OpenAI-compatible HTTP server instead of chat")
    p_run.add_argument("--host", default="127.0.0.1", help="Bind host when --serve is set (default: 127.0.0.1)")
    p_run.add_argument("--port", type=int, default=8000, help="Bind port when --serve is set (default: 8000)")
    p_run.add_argument("--ctx", "--max-seq-len", dest="ctx", type=int, default=8192, help="Target context length in tokens (default: 8192)")
    p_run.add_argument("--max-tokens", type=int, default=2048, help="Maximum generated tokens per turn (default: 2048)")
    p_run.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    p_run.add_argument("--system", default=None, help="Optional system prompt for chat or one-shot runs")
    p_run.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=None,
        help="Reasoning effort level for thinking models (default: model default)",
    )
    p_run.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning mode in the chat template",
    )
    p_run.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM in GB (0 for CPU-only)")
    p_run.add_argument("--ram-gb", type=float, default=None, help="Override detected host RAM in GB")
    p_run.add_argument("--compute-cap", default=None, help="Override GPU compute capability (e.g. sm_89, sm_120a)")
    p_run.add_argument("--prefer-quality", action="store_true", help="Prefer higher KV/weight precision over margin")
    p_run.add_argument("--offline", action="store_true", help="Use only local paths and local HF cache (zero network)")
    p_run.add_argument("--no-auto-fit", action="store_true", help="Skip auto-fit planning and use explicit flags/defaults")
    p_run.add_argument("--bits", type=int, default=None, help="Explicitly override quantization bitwidth")
    p_run.add_argument("--checkpoint", type=Path, default=None, help="Optional pre-quantized MATE .safetensors checkpoint")
    p_run.add_argument("--backend", choices=("auto", "fast", "hybrid", "cpu", "eager"), default="auto", help="Execution backend override")
    p_run.add_argument("--kv-backend", choices=("auto", "r4kv", "kvarn", "e8", "isoquant"), default="auto", help="Compressed KV cache backend override")
    p_run.add_argument("--e8-rate", choices=("3.0", "3.375", "4.0"), default="3.375", help="E8 nested-lattice KV rate in bpw (default: 3.375)")
    p_run.add_argument("--no-isoquant-kv", action="store_true", help="Disable compressed KV cache")
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--dtype", default="auto")
    p_run.add_argument("--speculative", default="auto", help="Speculative decoding mode: auto, router, suffix, or none")
    p_run.add_argument("--draft-model", default=None, help="Optional HF draft model ID or local path")
    p_run.add_argument("--draft-bits", type=int, default=None, help="Optional trellis bitwidth for draft model")
    p_run.add_argument("--json", action="store_true", help="Emit JSON output when combined with --dry-run")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved auto-fit launch config and exit 0")
    p_run.add_argument(
        "--batch-spec-threshold",
        type=float,
        default=0.0,
        help="Stop speculative drafting once top-1 draft prob drops below this threshold (0.0 disables)",
    )
    p_run.add_argument(
        "--batch-spec-min",
        type=int,
        default=1,
        help="Minimum draft tokens before --batch-spec-threshold can stop drafting early (default: 1)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_q = sub.add_parser(
        "quantize",
        help="Quantize HF, GGUF, EXL3, MLX, FP8, NVFP4, MXFP4, AWQ, GPTQ, or bnb-NF4 checkpoints to CPTC-TQIR",
    )
    p_q.add_argument("source", help="Path to a checkpoint file/dir or Hugging Face model ID")
    p_q.add_argument("-o", "--output", type=Path, required=True, help="Output .safetensors checkpoint path")
    p_q.add_argument("--bits", type=int, default=3, help="CPTC-TQIR bitwidth for dense layers (default: 3)")
    p_q.add_argument("--routed-bits", type=int, default=2, help="CPTC-TQIR bitwidth for routed MoE experts (default: 2)")
    p_q.add_argument("--target-bpw", type=float, default=None, help="Dynamic mixed-precision target average bpw (e.g. 2.5 or 3.0)")
    p_q.add_argument("--double-hadamard", action="store_true", help="Use DoubleHadamardTrellisLinear (U W V^T)")
    p_q.add_argument("--quantize-towers", action="store_true", help="Opt-in quantization of vision/audio/MTP towers (default: keep BF16/FP16)")
    p_q.add_argument("--tower-bits", type=int, default=4, help="Bitwidth for vision/audio/MTP towers when --quantize-towers is set")
    p_q.add_argument("--drop-mtp", action="store_true", help="Drop MTP/drafter tensors on export to minimize disk size")
    p_q.add_argument("--mmproj", type=Path, default=None, help="Optional companion mmproj GGUF file to bundle")
    p_q.add_argument("--depth", type=int, default=10, help="Trellis depth L in [6, 16] (default: 10)")
    p_q.add_argument("--beam", type=int, default=0, help="Beam width for Viterbi search; 0 uses exact Viterbi (default: 0)")
    p_q.set_defaults(func=_cmd_quantize)

    p_srv = sub.add_parser("serve", help="Start an OpenAI-compatible local HTTP inference server")
    p_srv.add_argument("model", help="Hugging Face model ID or local model directory")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--bits", type=int, default=None, help="Quantize in-place at this bitwidth before serving")
    p_srv.add_argument("--checkpoint", type=Path, default=None, help="Optional pre-quantized MATE .safetensors checkpoint")
    p_srv.add_argument("--max-seq-len", "--ctx", dest="max_seq_len", type=int, default=4096)
    p_srv.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=None,
        help="Default reasoning effort level for thinking models (default: model default)",
    )
    p_srv.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning mode by default in the chat template",
    )
    p_srv.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM in GB (0 for CPU-only)")
    p_srv.add_argument("--ram-gb", type=float, default=None, help="Override detected host RAM in GB")
    p_srv.add_argument("--compute-cap", default=None, help="Override GPU compute capability (e.g. sm_89, sm_120a)")
    p_srv.add_argument("--prefer-quality", action="store_true", help="Prefer higher KV/weight precision over margin")
    p_srv.add_argument("--offline", action="store_true", help="Use only local paths and local HF cache (zero network)")
    p_srv.add_argument("--no-auto-fit", action="store_true", help="Skip auto-fit planning and use explicit flags/defaults")
    p_srv.add_argument(
        "--backend",
        choices=("auto", "fast", "hybrid", "cpu", "eager"),
        default="auto",
        help="Execution backend (default: auto)",
    )
    p_srv.add_argument(
        "--kv-backend",
        choices=("auto", "r4kv", "kvarn", "e8", "isoquant"),
        default="auto",
        help="Compressed KV cache backend (default: auto)",
    )
    p_srv.add_argument("--e8-rate", choices=("3.0", "3.375", "4.0"), default="3.375", help="E8 nested-lattice KV rate in bpw (default: 3.375)")
    p_srv.add_argument("--no-isoquant-kv", action="store_true", help="Disable compressed KV cache")
    p_srv.add_argument("--device", default=None)
    p_srv.add_argument("--dtype", default="auto")
    p_srv.add_argument(
        "--speculative",
        default="auto",
        help="Speculative decoding mode: auto, router, suffix, or none (default: auto)",
    )
    p_srv.add_argument("--draft-model", default=None, help="Optional HF draft model ID or local path for speculative decoding")
    p_srv.add_argument("--draft-bits", type=int, default=None, help="Optional trellis bitwidth for quantizing the draft model")
    p_srv.add_argument(
        "--batch-spec-threshold",
        type=float,
        default=0.0,
        help="Stop speculative drafting once top-1 draft prob drops below this threshold (0.0 disables)",
    )
    p_srv.add_argument(
        "--batch-spec-min",
        type=int,
        default=1,
        help="Minimum draft tokens before --batch-spec-threshold can stop drafting early (default: 1)",
    )
    p_srv.set_defaults(func=_cmd_serve)

    p_chat = sub.add_parser("chat", help="Start an interactive terminal chat session")
    p_chat.add_argument("model", help="Hugging Face model ID or local model directory")
    p_chat.add_argument("--bits", type=int, default=None, help="Quantize in-place at this bitwidth before chatting")
    p_chat.add_argument("--checkpoint", type=Path, default=None, help="Optional pre-quantized MATE .safetensors checkpoint")
    p_chat.add_argument("--max-seq-len", "--ctx", dest="max_seq_len", type=int, default=4096)
    p_chat.add_argument("--max-tokens", type=int, default=2048)
    p_chat.add_argument("--temperature", type=float, default=0.7)
    p_chat.add_argument("--system", default=None)
    p_chat.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=None,
        help="Reasoning effort level for thinking models (default: model default)",
    )
    p_chat.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning mode in the chat template",
    )
    p_chat.add_argument("--offline", action="store_true", help="Use only local paths and local HF cache (zero network)")
    p_chat.add_argument(
        "--backend",
        choices=("auto", "fast", "hybrid", "cpu", "eager"),
        default="auto",
        help="Execution backend (default: auto)",
    )
    p_chat.add_argument(
        "--kv-backend",
        choices=("auto", "r4kv", "kvarn", "e8", "isoquant"),
        default="auto",
        help="Compressed KV cache backend (default: auto)",
    )
    p_chat.add_argument("--e8-rate", choices=("3.0", "3.375", "4.0"), default="3.375", help="E8 nested-lattice KV rate in bpw (default: 3.375)")
    p_chat.add_argument("--no-isoquant-kv", action="store_true", help="Disable compressed KV cache")
    p_chat.add_argument("--device", default=None)
    p_chat.add_argument("--dtype", default="auto")
    p_chat.add_argument(
        "--speculative",
        default="auto",
        help="Speculative decoding mode: auto, router, suffix, or none (default: auto)",
    )
    p_chat.add_argument("--draft-model", default=None, help="Optional HF draft model ID or local path for speculative decoding")
    p_chat.add_argument("--draft-bits", type=int, default=None, help="Optional trellis bitwidth for quantizing the draft model")
    p_chat.add_argument(
        "--batch-spec-threshold",
        type=float,
        default=0.0,
        help="Stop speculative drafting once top-1 draft prob drops below this threshold (0.0 disables)",
    )
    p_chat.add_argument(
        "--batch-spec-min",
        type=int,
        default=1,
        help="Minimum draft tokens before --batch-spec-threshold can stop drafting early (default: 1)",
    )
    p_chat.set_defaults(func=_cmd_chat)
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
