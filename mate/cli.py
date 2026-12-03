"""Command-line entry point for MATE (Memory-Aligned Trellis Engine)."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ._version import __version__
from .model_resolver import (
    ModelResolutionError,
    OfflineCacheMissError,
    SHORT_ALIASES,
    inspect_checkpoint_summary,
    is_offline_mode,
    normalize_model_spec,
)


def _deep_merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_config(merged[key], val)
        else:
            merged[key] = val
    return merged


def _default_user_config_path() -> Path:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "mate" / "config.toml"
    return Path.home() / ".config" / "mate" / "config.toml"


def _load_mate_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and merge declarative MATE config files in precedence order.

    Precedence (lowest to highest):
      1. ``~/.config/mate/config.toml`` (or ``%APPDATA%/mate/config.toml`` on Windows)
      2. ``./mate.toml`` in current working directory
      3. Explicit ``--config <path>`` if provided
    """
    candidates: list[tuple[Path, bool]] = [
        (_default_user_config_path(), False),
        (Path.cwd() / "mate.toml", False),
    ]
    if config_path is not None:
        candidates.append((Path(config_path).expanduser(), True))

    merged: dict[str, Any] = {}
    for path, explicit in candidates:
        if not path.is_file():
            if explicit:
                print(f"[mate] warning: config file not found: {path}", file=sys.stderr)
            continue
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            print(f"[mate] warning: failed to load config {path}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, dict):
            merged = _deep_merge_config(merged, data)
    return merged


def _extract_config_arg(argv: list[str]) -> str | None:
    """Pre-scan argv (before any '--') for an explicit --config path."""
    for idx, token in enumerate(argv):
        if token == "--":
            break
        if token == "--config" and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith("--config="):
            return token.split("=", 1)[1]
    return None


def _apply_config_to_parser(parser: argparse.ArgumentParser, config: dict[str, Any]) -> None:
    """Apply merged mate.toml defaults onto subparsers below explicit CLI flags."""
    if not config:
        return

    subparsers_action = next(
        (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)),
        None,
    )
    if subparsers_action is None:
        return

    top_scalars = {k: v for k, v in config.items() if not isinstance(v, dict)}
    alias_pairs = (
        ("ctx", "max_seq_len"),
        ("max_seq_len", "ctx"),
        ("keep_alive", "idle_unload"),
        ("idle_unload", "keep_alive"),
    )

    for cmd_name, subparser in subparsers_action.choices.items():
        section = config.get(cmd_name)
        combined: dict[str, Any] = dict(top_scalars)
        if isinstance(section, dict):
            combined.update(section)
        if not combined:
            continue

        actions_by_dest = {
            a.dest: a
            for a in subparser._actions
            if a.dest not in ("help", "cmd", "func", "config") and bool(a.option_strings)
        }
        overrides: dict[str, Any] = {}
        for raw_key, val in combined.items():
            key = str(raw_key).strip().replace("-", "_")
            target_dest = key if key in actions_by_dest else None
            if target_dest is None:
                for src_alias, dst_alias in alias_pairs:
                    if key == src_alias and dst_alias in actions_by_dest:
                        target_dest = dst_alias
                        break
            if target_dest is None:
                continue
            action = actions_by_dest[target_dest]
            if action.type is Path and isinstance(val, str):
                val = Path(val)
            overrides[target_dest] = val

        if overrides:
            subparser.set_defaults(**overrides)


def _resolve_api_key(args: argparse.Namespace) -> str | None:
    raw = getattr(args, "api_key", None)
    if raw is None:
        raw = os.environ.get("MATE_API_KEY")
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _call_serve_model(serve_model_fn: Any, **kwargs: Any) -> Any:
    """Invoke serve_model while filtering kwargs against its live signature."""
    sig = inspect.signature(serve_model_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return serve_model_fn(**kwargs)

    call_kwargs: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in params:
            call_kwargs[k] = v
        elif k == "idle_unload":
            if "idle_unload_seconds" in params and "idle_unload_seconds" not in kwargs:
                call_kwargs["idle_unload_seconds"] = v
            elif "keep_alive" in params and "keep_alive" not in kwargs:
                call_kwargs["keep_alive"] = v
    return serve_model_fn(**call_kwargs)


def _cmd_bench(_args: argparse.Namespace) -> None:
    repo = Path(__file__).resolve().parent.parent
    bench_bin = repo / "mojo" / "mate_bench"
    bench_src = repo / "mojo" / "bench.mojo"
    if not bench_bin.is_file():
        if not bench_src.is_file():
            print(
                "mate bench requires a source checkout with mojo/bench.mojo (not bundled in prebuilt wheels).",
                file=sys.stderr,
            )
            sys.exit(1)
        cand_mojo = Path(sys.executable).parent / "mojo"
        mojo_bin = str(cand_mojo) if cand_mojo.is_file() and os.access(cand_mojo, os.X_OK) else shutil.which("mojo")
        if not mojo_bin:
            print("mate bench requires the Mojo CLI on PATH.", file=sys.stderr)
            sys.exit(1)
        subprocess.run(
            [mojo_bin, "build", "-O3", "-I", str(repo / "mojo"), str(bench_src), "-o", str(bench_bin)],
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

    _call_serve_model(
        serve_model,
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
        api_key=_resolve_api_key(args),
        idle_unload=int(getattr(args, "idle_unload", 0) or 0),
    )


def _cmd_chat(args: argparse.Namespace) -> None:
    from .server import MateEngine, _load_model_and_tokenizer, run_interactive_chat

    target, flags, plan = _resolve_launch_target_and_flags(args, default_ctx=4096)
    if plan is not None:
        print(plan.format_table(), flush=True)
    default_enable_thinking, default_reasoning_effort = _resolve_thinking_defaults(args)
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

        _call_serve_model(
            serve_model,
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
            api_key=_resolve_api_key(args),
            idle_unload=int(getattr(args, "idle_unload", 0) or 0),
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


_TOOL_INSTALL_HINTS: dict[str, str] = {
    "claude": "npm install -g @anthropic-ai/claude-code",
    "opencode": "npm install -g opencode-ai",
    "codex": "npm install -g @openai/codex",
}


def _http_get_json(url: str, *, timeout: float = 2.0) -> tuple[int | None, dict[str, Any] | None]:
    """Perform a simple GET request and return (status_code, parsed_json_dict)."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return status, data if isinstance(data, dict) else {"value": data}
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return None, None


def _build_launch_env(
    tool: str,
    *,
    host: str,
    port: int,
    api_key: str,
    served_model: str,
) -> dict[str, str]:
    base_url = f"http://{host}:{port}"
    if tool == "claude":
        return {
            "ANTHROPIC_BASE_URL": base_url,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": served_model,
        }
    return {
        "OPENAI_BASE_URL": f"{base_url}/v1",
        "OPENAI_API_KEY": api_key,
        "OPENAI_MODEL": served_model,
    }


def _build_launch_spawn_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "mate",
        "run",
        str(args.model),
        "--ctx",
        str(int(args.ctx)),
        "--serve",
        "--port",
        str(int(args.port)),
        "--host",
        str(args.host),
    ]
    api_key = str(getattr(args, "api_key", "") or "")
    if api_key:
        cmd.extend(["--api-key", api_key])
    if getattr(args, "offline", False):
        cmd.append("--offline")
    if getattr(args, "no_thinking", False):
        cmd.append("--no-thinking")
    effort = getattr(args, "reasoning_effort", None)
    if effort:
        cmd.extend(["--reasoning-effort", str(effort)])
    return cmd


def _cmd_launch(args: argparse.Namespace) -> None:
    tool = args.tool
    host = args.host
    port = int(args.port)
    api_key = str(args.api_key)
    base_url = f"http://{host}:{port}"
    health_url = f"{base_url}/health"

    extra = list(getattr(args, "extra_args", None) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    status, health = _http_get_json(health_url, timeout=1.5)
    server_running = status == 200 and isinstance(health, dict)

    if args.dry_run:
        served_model = (
            str(health.get("model"))
            if server_running and health and health.get("model")
            else (args.model or "mate-local")
        )
        tool_env = _build_launch_env(
            tool,
            host=host,
            port=port,
            api_key=api_key,
            served_model=served_model,
        )
        cmd = [tool, *extra]
        for k, v in tool_env.items():
            print(f"{k}={v}")
        if not server_running and args.model:
            spawn_cmd = _build_launch_spawn_cmd(args)
            print(f"# background server: {' '.join(spawn_cmd)}")
        print(f"command: {' '.join(cmd)}")
        return

    server_proc: subprocess.Popen[Any] | None = None
    try:
        if server_running and health is not None:
            served_model = str(health.get("model") or args.model or "mate-local")
        else:
            if not args.model:
                print(
                    f"No MATE server running on {base_url}. Pass --model <model> to auto-start one.",
                    file=sys.stderr,
                )
                sys.exit(1)

            spawn_cmd = _build_launch_spawn_cmd(args)
            server_proc = subprocess.Popen(spawn_cmd)
            deadline = time.monotonic() + float(getattr(args, "startup_timeout", 120.0))
            served_model = args.model
            while time.monotonic() < deadline:
                if server_proc.poll() is not None:
                    print(
                        f"MATE server exited early with code {server_proc.returncode}.",
                        file=sys.stderr,
                    )
                    sys.exit(server_proc.returncode or 1)
                st, body = _http_get_json(health_url, timeout=1.5)
                if st == 200 and isinstance(body, dict):
                    served_model = str(body.get("model") or args.model)
                    server_running = True
                    break
                time.sleep(0.5)

            if not server_running:
                print(
                    f"Timed out waiting for MATE server on {health_url}.",
                    file=sys.stderr,
                )
                sys.exit(1)

        if shutil.which(tool) is None:
            hint = _TOOL_INSTALL_HINTS.get(tool, f"install `{tool}` and ensure it is on PATH")
            print(
                f"'{tool}' not found on PATH. Install it with:\n  {hint}",
                file=sys.stderr,
            )
            sys.exit(127)

        tool_env = _build_launch_env(
            tool,
            host=host,
            port=port,
            api_key=api_key,
            served_model=served_model,
        )
        merged_env = {**os.environ, **tool_env}
        rc = subprocess.call([tool, *extra], env=merged_env)
        if rc != 0:
            sys.exit(rc)
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def _format_bytes(num_bytes: int | float) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def _format_uptime(seconds: int | float | None) -> str:
    if seconds is None:
        return "-"
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h"
    if hours > 0:
        return f"{hours}h {mins}m"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _cmd_ps(args: argparse.Namespace) -> None:
    base_url = f"http://{args.host}:{args.port}"
    stats_status, stats = _http_get_json(f"{base_url}/v1/stats", timeout=2.0)
    props_status, props = _http_get_json(f"{base_url}/props", timeout=2.0)

    if stats_status is None and props_status is None:
        print(f"No MATE server running on {base_url}")
        return

    stats_d: dict[str, Any] = stats or {}
    props_d: dict[str, Any] = props or {}

    model_name = (
        props_d.get("model")
        or props_d.get("model_alias")
        or stats_d.get("model")
    )
    if not model_name:
        _, health = _http_get_json(f"{base_url}/health", timeout=1.5)
        if isinstance(health, dict):
            model_name = health.get("model")
    model_name = str(model_name or "unknown")

    gen_settings = props_d.get("default_generation_settings")
    ctx_val = (
        props_d.get("max_seq_len")
        or props_d.get("n_ctx")
        or (gen_settings.get("n_ctx") if isinstance(gen_settings, dict) else None)
        or stats_d.get("max_seq_len")
    )
    ctx_str = str(ctx_val) if ctx_val is not None else "-"

    kv_backend = props_d.get("kv_backend") or stats_d.get("kv_backend")
    watchdog = stats_d.get("memory_watchdog")
    vram_str: str | None = None
    if isinstance(watchdog, dict) and watchdog.get("total_vram_bytes"):
        used_gb = float(watchdog.get("current_used_bytes", 0)) / (1024**3)
        total_gb = float(watchdog["total_vram_bytes"]) / (1024**3)
        vram_str = f"{used_gb:.1f}/{total_gb:.1f} GB"
    elif props_d.get("vram_used_gb") is not None:
        used = float(props_d["vram_used_gb"])
        total = props_d.get("vram_total_gb")
        vram_str = f"{used:.1f}/{float(total):.1f} GB" if total is not None else f"{used:.1f} GB"
    elif stats_d.get("vram_used_gb") is not None:
        used = float(stats_d["vram_used_gb"])
        total = stats_d.get("vram_total_gb")
        vram_str = f"{used:.1f}/{float(total):.1f} GB" if total is not None else f"{used:.1f} GB"

    if vram_str and kv_backend:
        vram_kv = f"{vram_str} ({kv_backend})"
    elif vram_str:
        vram_kv = vram_str
    elif kv_backend:
        vram_kv = str(kv_backend)
    else:
        vram_kv = "-"

    active_req = stats_d.get("active_requests")
    if active_req is None:
        active_req = stats_d.get("active_sessions")
    if active_req is None and isinstance(stats_d.get("basin"), dict):
        active_req = stats_d["basin"].get("active_sessions")
    active_str = str(int(active_req)) if active_req is not None else "0"

    uptime_val = props_d.get("uptime_s")
    if uptime_val is None:
        uptime_val = stats_d.get("uptime_s", stats_d.get("uptime_sec"))
    uptime_str = _format_uptime(uptime_val)

    row = {
        "endpoint": base_url,
        "model": model_name,
        "ctx": ctx_val,
        "vram_kv": vram_kv,
        "active_requests": int(active_req) if active_req is not None else 0,
        "uptime_s": uptime_val,
    }
    if getattr(args, "json", False):
        print(json.dumps(row, indent=2))
        return

    headers = ["MODEL", "CTX", "VRAM / KV", "ACTIVE", "UPTIME"]
    values = [model_name, ctx_str, vram_kv, active_str, uptime_str]
    widths = [max(len(h), len(v)) for h, v in zip(headers, values)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join(v.ljust(w) for v, w in zip(values, widths)))


def _resolve_hf_cache_root() -> Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub).expanduser()
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE).expanduser()
    except ImportError:
        return Path.home() / ".cache" / "huggingface" / "hub"


def _dir_size_bytes(root: Path) -> int:
    total = 0
    for item in root.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _cmd_rm(args: argparse.Namespace) -> None:
    cache_root = _resolve_hf_cache_root()
    raw = args.model.strip()
    norm = normalize_model_spec(raw)

    candidates: set[str] = {raw.lower(), norm.lower()}
    for key in (raw.lower(), raw.lower().replace("_", "-"), norm.lower(), norm.lower().replace("_", "-")):
        mapped = SHORT_ALIASES.get(key)
        if mapped:
            candidates.add(mapped.lower())

    matches: list[tuple[str, Path]] = []
    if cache_root.is_dir():
        for entry in sorted(cache_root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo_id = entry.name[len("models--") :].replace("--", "/")
            if repo_id.lower() in candidates or entry.name.lower() in candidates:
                matches.append((repo_id, entry))

    if not matches:
        print(f"No cached model matching {args.model!r} found in {cache_root}.", file=sys.stderr)
        sys.exit(1)

    total_bytes = sum(_dir_size_bytes(path) for _, path in matches)
    size_str = _format_bytes(total_bytes)
    repo_list = ", ".join(repo_id for repo_id, _ in matches)

    if not args.yes:
        try:
            reply = input(f"Remove cached model {repo_list} (reclaiming {size_str})? [y/N]: ").strip().lower()
        except EOFError:
            reply = ""
        if reply not in ("y", "yes"):
            print("Aborted.")
            return

    resolved_root = cache_root.resolve()
    for repo_id, repo_dir in matches:
        resolved_target = repo_dir.resolve()
        if resolved_root not in resolved_target.parents:
            print(f"Refusing to remove path outside cache root: {repo_dir}", file=sys.stderr)
            sys.exit(1)
        entry_size = _format_bytes(_dir_size_bytes(repo_dir))
        shutil.rmtree(repo_dir)
        print(f"Removed {repo_id} ({entry_size} reclaimed)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mate",
        description="MATE (Memory-Aligned Trellis Engine): CPTC-TQIR trellis quantization, serving, and Trellis-QLoRA CLI.",
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", type=Path, default=None, help="Path to a mate.toml configuration file")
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

    p_ps = sub.add_parser("ps", help="Show status of a running MATE inference server")
    p_ps.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    p_ps.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    p_ps.add_argument("--json", action="store_true", help="Emit server status as JSON")
    p_ps.set_defaults(func=_cmd_ps)

    p_rm = sub.add_parser("rm", help="Remove a cached Hugging Face or MATE model from local disk")
    p_rm.add_argument("model", help="Hugging Face repo ID (owner/repo) or shorthand alias")
    p_rm.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    p_rm.set_defaults(func=_cmd_rm)

    p_launch = sub.add_parser(
        "launch",
        help="Launch an AI coding CLI (claude, opencode, codex) wired to a local MATE server",
    )
    p_launch.add_argument("tool", choices=("claude", "opencode", "codex"), help="Target CLI tool to launch")
    p_launch.add_argument("-m", "--model", default=None, help="Model ID or alias (optional if server is already running)")
    p_launch.add_argument("--host", default="127.0.0.1", help="MATE server host (default: 127.0.0.1)")
    p_launch.add_argument("--port", type=int, default=8000, help="MATE server port (default: 8000)")
    p_launch.add_argument("--ctx", "--max-seq-len", dest="ctx", type=int, default=32768, help="Context length when auto-starting server (default: 32768)")
    p_launch.add_argument("--api-key", default="mate-local", help="API key exported to the launched tool (default: mate-local)")
    p_launch.add_argument("--offline", action="store_true", help="Forward --offline when auto-starting a local server")
    p_launch.add_argument("--no-thinking", action="store_true", help="Forward --no-thinking when auto-starting a local server")
    p_launch.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=None,
        help="Forward --reasoning-effort when auto-starting a local server",
    )
    p_launch.add_argument("--startup-timeout", type=float, default=120.0, help="Seconds to wait for auto-started server /health (default: 120)")
    p_launch.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Path to a mate.toml configuration file")
    p_launch.add_argument("--dry-run", action="store_true", help="Print env vars and command without executing")
    p_launch.add_argument("extra_args", nargs="*", help="Extra arguments forwarded to the tool (pass after --)")
    p_launch.set_defaults(func=_cmd_launch)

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
    p_fit.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Path to a mate.toml configuration file")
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
    p_run.add_argument("--api-key", default=None, help="Optional Bearer API key when --serve is set (env: MATE_API_KEY)")
    p_run.add_argument(
        "--idle-unload",
        "--keep-alive",
        dest="idle_unload",
        type=int,
        default=0,
        help="Unload model after N idle seconds when --serve is set (0 disables)",
    )
    p_run.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Path to a mate.toml configuration file")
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
    p_srv.add_argument("--api-key", default=None, help="Optional Bearer API key required for requests (env: MATE_API_KEY)")
    p_srv.add_argument(
        "--idle-unload",
        "--keep-alive",
        dest="idle_unload",
        type=int,
        default=0,
        help="Unload model after N idle seconds (0 disables)",
    )
    p_srv.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Path to a mate.toml configuration file")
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
    p_chat.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="Path to a mate.toml configuration file")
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
    p_chat.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM in GB (0 for CPU-only)")
    p_chat.add_argument("--ram-gb", type=float, default=None, help="Override detected host RAM in GB")
    p_chat.add_argument("--compute-cap", default=None, help="Override GPU compute capability (e.g. sm_89, sm_120a)")
    p_chat.add_argument("--prefer-quality", action="store_true", help="Prefer higher KV/weight precision over margin")
    p_chat.add_argument("--no-auto-fit", action="store_true", help="Skip auto-fit planning and use explicit flags/defaults")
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
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    config_path = _extract_config_arg(raw_argv)
    config = _load_mate_config(config_path)
    _apply_config_to_parser(p, config)
    args = p.parse_args(argv)
    if argv is not None:
        args.func(args)
        return
    try:
        args.func(args)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        sys.exit(130)
    except (ModelResolutionError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"mate: error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
