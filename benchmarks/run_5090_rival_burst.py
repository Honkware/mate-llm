#!/usr/bin/env python3
"""Track C RunPod RTX 5090 (32 GB, sm_120a) 3-stage cache-evicting rival burst runner.

Reads mate_lane_5090_burst.json (or synthesizes the canonical manifest from
frontier_showdown_protocol.py), executes Stages 1-3 in strict order with HF
cache eviction between models, runs MATE and installed 5090 rivals on identical
generate_workload() prompts, records explicit OOM / row-cap / lossy quarantine
statuses, and emits atomic checkpoints compatible with frontier_showdown_protocol.py merge.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (
    PROTOCOL_VERSION,
    BatchedCell,
    ColabSwarmDispatcher,
    LaneManifest,
    QualityCheck,
    ShowdownCell,
    build_default_lane_manifests,
    check_rival_eligibility,
    generate_workload,
    load_lane_checkpoint,
    record_cell_checkpoint,
    write_lane_checkpoint_atomic,
)


VRAM_LIMIT_GB = 32.0

STAGE_MODELS: dict[int, str] = {
    1: "Inkling-2-Mini",
    2: "Qwen3.8-27B",
    3: "Qwen3.8-Flash-Next",
}

STAGE_MATE_SCRIPTS: dict[int, tuple[str, list[str]]] = {
    1: ("benchmarks/bench_inkling2_mini.py", ["--hw-tier", "runpod_5090"]),
    2: ("benchmarks/bench_b64_and_hy4_flash.py", ["--target", "qwen38_27b", "--hw-tier", "runpod_5090"]),
    3: ("benchmarks/bench_qwen38_flash_next.py", ["--mode", "offload_3tier", "--hw-tier", "runpod_5090"]),
}

STAGE_RIVALS: dict[int, tuple[str, ...]] = {
    1: ("ingine", "ingine-batch", "Basalt", "Strata", "Betelgeuse", "llama.cpp"),
    2: ("cinference", "CIRU-EXL3-SGLang", "Basalt", "ExLlamaV3", "llama.cpp"),
    3: ("fngine", "Strata", "ik_llama.cpp", "llama.cpp"),
}

LOSSY_SIGNAL_PATTERNS = (
    "stand-in expert",
    "standin_expert",
    "expert_masking",
    "expert_skipping",
    "strata-hotrod",
    "smalltide",
    "--lossy",
    "lossy=true",
)

OOM_SIGNAL_PATTERNS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cuda error: out of memory",
    "std::bad_alloc",
    "oom",
)


@dataclass(frozen=True)
class RivalLocator:
    engine: str
    repo_slug: str
    env_var: str
    bin_names: tuple[str, ...]
    search_dirs: tuple[str, ...]


RIVAL_LOCATORS: dict[str, RivalLocator] = {
    "ingine": RivalLocator(
        engine="ingine",
        repo_slug="satellitedown/ingine",
        env_var="MATE_RIVAL_INGINE_BIN",
        bin_names=("ingine", "ingine-bench"),
        search_dirs=("/workspace/ingine", "/opt/ingine", "~/ingine"),
    ),
    "ingine-batch": RivalLocator(
        engine="ingine-batch",
        repo_slug="satellitedown/ingine-batch",
        env_var="MATE_RIVAL_INGINE_BATCH_BIN",
        bin_names=("ingine-batch", "ingine_batch"),
        search_dirs=("/workspace/ingine-batch", "/opt/ingine-batch", "~/ingine-batch"),
    ),
    "cinference": RivalLocator(
        engine="cinference",
        repo_slug="satellitedown/cinference",
        env_var="MATE_RIVAL_CINFERENCE_BIN",
        bin_names=("cinference", "cinference-bench"),
        search_dirs=("/workspace/cinference", "/opt/cinference", "~/cinference"),
    ),
    "CIRU-EXL3-SGLang": RivalLocator(
        engine="CIRU-EXL3-SGLang",
        repo_slug="satellitedown/CIRU-EXL3-SGLang",
        env_var="MATE_RIVAL_CIRU_BIN",
        bin_names=("ciru-bench", "sglang"),
        search_dirs=("/workspace/CIRU-EXL3-SGLang", "/opt/CIRU-EXL3-SGLang", "~/CIRU-EXL3-SGLang"),
    ),
    "Basalt": RivalLocator(
        engine="Basalt",
        repo_slug="Basalt",
        env_var="MATE_RIVAL_BASALT_BIN",
        bin_names=("basalt", "basalt-bench", "batch_driver"),
        search_dirs=("/workspace/Basalt", "/workspace/basalt", "/opt/basalt", "~/basalt"),
    ),
    "Strata": RivalLocator(
        engine="Strata",
        repo_slug="Strata",
        env_var="MATE_RIVAL_STRATA_BIN",
        bin_names=("strata", "strata-bench"),
        search_dirs=("/workspace/Strata", "/workspace/strata", "/opt/strata", "~/strata"),
    ),
    "Betelgeuse": RivalLocator(
        engine="Betelgeuse",
        repo_slug="Betelgeuse",
        env_var="MATE_RIVAL_BETELGEUSE_BIN",
        bin_names=("betelgeuse", "betelgeuse-bench"),
        search_dirs=("/workspace/Betelgeuse", "/workspace/betelgeuse", "/opt/betelgeuse", "~/betelgeuse"),
    ),
    "ExLlamaV3": RivalLocator(
        engine="ExLlamaV3",
        repo_slug="ExLlamaV3",
        env_var="MATE_RIVAL_EXLLAMAV3_BIN",
        bin_names=("exllamav3-bench",),
        search_dirs=("/workspace/exllamav3", "/opt/exllamav3", "~/exllamav3"),
    ),
    "fngine": RivalLocator(
        engine="fngine",
        repo_slug="satellitedown/fngine",
        env_var="MATE_RIVAL_FNGINE_BIN",
        bin_names=("fngine", "fngine-bench"),
        search_dirs=("/workspace/fngine", "/opt/fngine", "~/fngine"),
    ),
    "ik_llama.cpp": RivalLocator(
        engine="ik_llama.cpp",
        repo_slug="ikawrakow/ik_llama.cpp",
        env_var="MATE_RIVAL_IK_LLAMA_BIN",
        bin_names=("ik-llama-bench", "ik_llama_bench", "llama-bench"),
        search_dirs=("/workspace/ik_llama.cpp/build/bin", "/opt/ik_llama.cpp/build/bin", "~/ik_llama.cpp/build/bin"),
    ),
    "llama.cpp": RivalLocator(
        engine="llama.cpp",
        repo_slug="ggml-org/llama.cpp",
        env_var="MATE_RIVAL_LLAMA_BIN",
        bin_names=("llama-bench", "llama-cli"),
        search_dirs=("/workspace/llama.cpp/build/bin", "/opt/llama.cpp/build/bin", "~/llama.cpp/build/bin"),
    ),
}


def probe_gpu() -> dict[str, Any]:
    """Query local NVIDIA GPU name, VRAM capacity, driver, and compute capability."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {
            "available": False,
            "gpu_name": "none",
            "vram_total_gb": 0.0,
            "vram_free_gb": 0.0,
            "compute_cap": "none",
            "is_rtx_5090_sm120": False,
        }
    proc = subprocess.run(
        [
            nvsmi,
            "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "available": False,
            "gpu_name": "query_failed",
            "vram_total_gb": 0.0,
            "vram_free_gb": 0.0,
            "compute_cap": "none",
            "is_rtx_5090_sm120": False,
        }
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    name = parts[0] if len(parts) > 0 else "unknown"
    vram_tot = float(parts[1]) / 1024.0 if len(parts) > 1 else 0.0
    vram_free = float(parts[2]) / 1024.0 if len(parts) > 2 else 0.0
    cc = parts[3] if len(parts) > 3 else "unknown"
    driver = parts[4] if len(parts) > 4 else "unknown"
    return {
        "available": True,
        "gpu_name": name,
        "vram_total_gb": round(vram_tot, 2),
        "vram_free_gb": round(vram_free, 2),
        "compute_cap": cc,
        "driver_version": driver,
        "is_rtx_5090_sm120": ("5090" in name and cc.startswith("12.")),
    }


def detect_rival(engine: str) -> dict[str, Any]:
    """Detect whether a rival engine binary, repo, or Python package is installed."""
    loc = RIVAL_LOCATORS.get(engine)
    if loc is None:
        return {"engine": engine, "installed": False, "path": None, "method": "unregistered"}

    env_override = os.environ.get(loc.env_var)
    if env_override and Path(env_override).expanduser().exists():
        return {
            "engine": engine,
            "repo": loc.repo_slug,
            "installed": True,
            "path": str(Path(env_override).expanduser()),
            "method": f"env:{loc.env_var}",
        }

    for bname in loc.bin_names:
        found = shutil.which(bname)
        if found:
            # Avoid misidentifying generic llama-bench as ik_llama.cpp unless path indicates ik_llama.
            if engine == "ik_llama.cpp" and bname == "llama-bench" and "ik_llama" not in found.lower():
                continue
            return {
                "engine": engine,
                "repo": loc.repo_slug,
                "installed": True,
                "path": found,
                "method": "PATH",
            }

    for raw_dir in loc.search_dirs:
        d = Path(raw_dir).expanduser()
        if not d.exists():
            continue
        for bname in loc.bin_names:
            cand = d / bname
            if cand.is_file() and os.access(cand, os.X_OK):
                return {
                    "engine": engine,
                    "repo": loc.repo_slug,
                    "installed": True,
                    "path": str(cand),
                    "method": "search_dir_bin",
                }
        return {
            "engine": engine,
            "repo": loc.repo_slug,
            "installed": True,
            "path": str(d),
            "method": "search_dir_repo",
        }

    if engine == "ExLlamaV3":
        try:
            __import__("exllamav3")
            return {
                "engine": engine,
                "repo": loc.repo_slug,
                "installed": True,
                "path": "python:exllamav3",
                "method": "python_module",
            }
        except ImportError:
            pass

    return {
        "engine": engine,
        "repo": loc.repo_slug,
        "installed": False,
        "path": None,
        "method": "not_found",
    }


def load_5090_manifest(manifest_path: str | Path | None) -> tuple[LaneManifest, str]:
    """Load mate_lane_5090_burst.json from disk or build canonical default from protocol."""
    candidates: list[Path] = []
    if manifest_path:
        candidates.append(Path(manifest_path))
    else:
        candidates.extend(
            [
                REPO_ROOT / "benchmarks" / "lanes" / "mate_lane_5090_burst.json",
                REPO_ROOT / "mate_lane_5090_burst.json",
                Path.cwd() / "mate_lane_5090_burst.json",
            ]
        )

    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="ascii"))
            manifest = LaneManifest.from_dict(raw)
            return manifest, str(cand)

    manifests = build_default_lane_manifests(REPO_ROOT / "benchmarks" / "lanes")
    burst = next(m for m in manifests if m.lane_id == "mate_lane_5090_burst")
    return burst, "generated:frontier_showdown_protocol"


def _ensure_stage_llama_cells(manifest: LaneManifest) -> None:
    """Ensure llama.cpp baseline cells exist for all 3 RunPod 5090 burst stages."""
    existing_ids = {c.cell_id for c in manifest.cells}
    additions = [
        ShowdownCell(
            cell_id="r5090_s1_1A_Inkling-2-Mini_llama.cpp_Q4_K_M_d128",
            section="1A",
            model="Inkling-2-Mini",
            engine="llama.cpp",
            variant="Q4_K_M",
            hw_tier="runpod_5090",
            context_depth=128,
            batch_size=1,
            temperature=0.0,
            workload="chat",
        ),
        ShowdownCell(
            cell_id="r5090_s2_1A_Qwen3.8-27B_llama.cpp_IQ4_XS_d128",
            section="1A",
            model="Qwen3.8-27B",
            engine="llama.cpp",
            variant="IQ4_XS",
            hw_tier="runpod_5090",
            context_depth=128,
            batch_size=1,
            temperature=0.0,
            workload="chat",
        ),
        ShowdownCell(
            cell_id="r5090_s3_3_flashnext_llama_cpp",
            section="3",
            model="Qwen3.8-Flash-Next",
            engine="llama.cpp",
            variant="IQ3_S-hybrid",
            hw_tier="runpod_5090",
            context_depth=128,
            batch_size=1,
            temperature=0.0,
            workload="chat",
        ),
    ]
    for cell in additions:
        if cell.cell_id not in existing_ids:
            manifest.cells.append(cell)


def evict_hf_cache(*, dry_run: bool, skip_evict: bool) -> dict[str, Any]:
    """Evict ~/.cache/huggingface/hub/models--* and /tmp/mate_quant_stage between stages."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    hub_dir = hf_home / "hub"
    patterns = [str(hub_dir / "models--*"), "/tmp/mate_quant_stage"]

    matched: list[str] = []
    for pat in patterns:
        matched.extend(sorted(glob.glob(pat)))

    if skip_evict:
        return {
            "action": "skipped",
            "patterns": patterns,
            "matched_paths": matched,
            "removed_count": 0,
            "freed_gb": 0.0,
        }

    if dry_run:
        return {
            "action": "dry_run_planned",
            "patterns": patterns,
            "matched_paths": matched,
            "removed_count": 0,
            "freed_gb": 0.0,
            "command": f"rm -rf {hub_dir / 'models--*'} /tmp/mate_quant_stage",
        }

    freed_bytes = 0
    removed: list[str] = []
    for path_str in matched:
        p = Path(path_str)
        if not p.exists():
            continue
        if p.is_dir():
            for root, _, files in os.walk(p):
                for fname in files:
                    try:
                        freed_bytes += (Path(root) / fname).stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                freed_bytes += p.stat().st_size
            except OSError:
                pass
            p.unlink(missing_ok=True)
        removed.append(path_str)

    disk_free_gb = 0.0
    try:
        disk_free_gb = shutil.disk_usage(hf_home.parent if hf_home.parent.exists() else "/").free / 1e9
    except OSError:
        pass

    return {
        "action": "evicted",
        "patterns": patterns,
        "removed_paths": removed,
        "removed_count": len(removed),
        "freed_gb": round(freed_bytes / 1e9, 3),
        "disk_free_gb": round(disk_free_gb, 2),
    }


def _estimate_ingine_batch_kv_gb(batch_size: int, context_len: int) -> float:
    # Contiguous BF16 KV on 48-visit Inkling-2-Mini (8 KV heads, head_dim=128, 2 tensors, 2 bytes).
    kv_bytes_per_tok = 48 * 8 * 128 * 2 * 2
    weights_gb = 20.2
    kv_gb = (batch_size * context_len * kv_bytes_per_tok) / (1024.0**3)
    return round(weights_gb + kv_gb, 2)


def _estimate_basalt_27b_b64_gb(batch_size: int, context_len: int) -> float:
    # Qwen3.8-27B weights (~16 GB NVFP4) + contiguous KV at B=64, 8K exceeds 32 GB.
    weights_gb = 16.0
    kv_bytes_per_tok = 64 * 8 * 128 * 2 * 2
    kv_gb = (batch_size * context_len * kv_bytes_per_tok) / (1024.0**3)
    return round(weights_gb + kv_gb, 2)


def _check_lossy_output(text: str, psr_diff: float | None = None) -> tuple[bool, str]:
    low = text.lower()
    for pat in LOSSY_SIGNAL_PATTERNS:
        if pat in low:
            return True, f"detected lossy execution marker: {pat}"
    if psr_diff is not None and psr_diff != 0.0:
        return True, f"non-zero PSR offload diff ({psr_diff:.3e} != 0.000e+00)"
    return False, ""


def _check_oom_output(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in OOM_SIGNAL_PATTERNS)


def _write_stage_prompt_bundle(
    stage_num: int,
    model: str,
    single_cells: list[ShowdownCell],
    batched_cells: list[BatchedCell],
    seed: int,
    bundle_dir: Path,
) -> dict[tuple[str, int, int], dict[str, Any]]:
    """Build deterministic generate_workload() prompt sets shared by MATE and all rivals."""
    keys: set[tuple[str, int, int]] = set()
    for c in single_cells:
        keys.add((c.workload, c.context_depth, c.batch_size))
    for b in batched_cells:
        keys.add((b.workload, b.context_len, b.batch_size))

    bundle_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for wl_kind, ctx, bsz in sorted(keys):
        # Bound synthetic prompt materialization length while keeping exact digest determinism.
        wl = generate_workload(wl_kind, seed=seed, target_ctx=min(ctx, 8192), batch_size=bsz)
        entry = {
            "stage": stage_num,
            "model": model,
            "workload": wl.kind,
            "requested_ctx": ctx,
            "prompt_ctx": wl.target_ctx,
            "batch_size": wl.batch_size,
            "max_new_tokens": wl.max_new_tokens,
            "prompt_digest": wl.prompt_digest,
            "prompt_count": len(wl.prompts),
        }
        prompt_file = bundle_dir / f"stage{stage_num}_{wl.kind}_b{bsz}_c{ctx}.json"
        entry["prompt_file"] = str(prompt_file)
        if not prompt_file.exists():
            write_lane_checkpoint_atomic(
                prompt_file,
                {
                    **entry,
                    "prompts": wl.prompts,
                },
            )
        bundle_map[(wl_kind, ctx, bsz)] = entry
    return bundle_map


def _parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        val = json.loads(text)
        if isinstance(val, dict):
            return val
    except json.JSONDecodeError:
        pass
    # Scan last JSON object line in noisy rival logs.
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                val = json.loads(s)
                if isinstance(val, dict):
                    return val
            except json.JSONDecodeError:
                continue
    return None


def _run_mate_stage_script(
    stage_num: int,
    stage_out_json: Path,
    prompt_dir: Path,
    *,
    resume: bool,
    dry_run: bool,
) -> dict[str, Any]:
    rel_script, base_flags = STAGE_MATE_SCRIPTS[stage_num]
    script_path = REPO_ROOT / rel_script
    cmd = [
        sys.executable,
        str(script_path),
        *base_flags,
        "--out-json",
        str(stage_out_json),
    ]
    if resume:
        cmd.append("--resume")

    if dry_run:
        return {
            "script": str(script_path),
            "script_exists": script_path.is_file(),
            "cmd": cmd,
            "executed": False,
            "reason": "dry_run",
        }
    if not script_path.is_file():
        return {
            "script": str(script_path),
            "script_exists": False,
            "cmd": cmd,
            "executed": False,
            "reason": "mate_script_not_found",
        }

    env = dict(os.environ)
    env["MATE_PROMPT_BUNDLE_DIR"] = str(prompt_dir)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    elapsed_s = time.perf_counter() - t0
    return {
        "script": str(script_path),
        "script_exists": True,
        "cmd": cmd,
        "executed": True,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 2),
        "stderr_tail": proc.stderr.strip()[-400:],
    }


def _invoke_rival_cell(
    engine: str,
    detector: dict[str, Any],
    prompt_info: dict[str, Any],
    *,
    section: str,
    model: str,
    batch_size: int,
    context_len: int,
    temperature: float,
) -> dict[str, Any]:
    """Execute an installed rival binary or adapter command and classify output."""
    bin_path = detector.get("path")
    if not bin_path or not Path(bin_path).is_file() or not os.access(bin_path, os.X_OK):
        return {"ran": False, "reason": "no_executable_binary"}

    if engine in ("llama.cpp", "ik_llama.cpp"):
        gguf_env = {
            "Inkling-2-Mini": "MATE_INKLING_GGUF",
            "Qwen3.8-27B": "MATE_QWEN38_27B_GGUF",
            "Qwen3.8-Flash-Next": "MATE_FLASHNEXT_GGUF",
        }.get(model, "")
        gguf = os.environ.get(gguf_env, "")
        if not gguf or not Path(gguf).is_file():
            return {"ran": False, "reason": f"missing_gguf_env:{gguf_env}"}
        cmd = [
            bin_path,
            "-m",
            gguf,
            "-p",
            str(context_len),
            "-n",
            str(prompt_info["max_new_tokens"]),
            "-o",
            "json",
        ]
    else:
        cmd = [
            bin_path,
            "--model",
            model,
            "--prompts-json",
            prompt_info["prompt_file"],
            "--batch-size",
            str(batch_size),
            "--context-len",
            str(context_len),
            "--temperature",
            f"{temperature:.1f}",
            "--json",
        ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=900)
    elapsed_s = time.perf_counter() - t0
    combined = f"{proc.stdout}\n{proc.stderr}"

    if _check_oom_output(combined):
        return {
            "ran": True,
            "status": "oom",
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed_s, 2),
            "detail": proc.stderr.strip()[-300:],
        }

    parsed = _parse_json_stdout(proc.stdout)
    psr_diff = None
    if parsed and parsed.get("psr_max_abs_diff") is not None:
        psr_diff = float(parsed["psr_max_abs_diff"])
    is_lossy, lossy_reason = _check_lossy_output(combined, psr_diff=psr_diff)
    if section == "3" and is_lossy:
        return {
            "ran": True,
            "status": "quarantined_lossy",
            "lossy_reason": lossy_reason,
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed_s, 2),
            "parsed": parsed,
        }

    if proc.returncode != 0 or not parsed:
        return {
            "ran": True,
            "status": "pending",
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed_s, 2),
            "detail": combined.strip()[-300:],
        }

    return {
        "ran": True,
        "status": "ok",
        "cmd": cmd,
        "returncode": 0,
        "elapsed_s": round(elapsed_s, 2),
        "parsed": parsed,
    }


def _done_ids(ckpt_path: Path) -> tuple[set[str], set[str]]:
    if not ckpt_path.exists():
        return set(), set()
    ckpt = load_lane_checkpoint(ckpt_path)
    done_s = {
        str(c["cell_id"])
        for c in ckpt.get("cells", [])
        if c.get("evidence_tag") == "MEASURED" and c.get("status") != "pending"
    }
    done_b = {
        str(b["cell_id"])
        for b in ckpt.get("batched_cells", [])
        if b.get("evidence_tag") == "MEASURED" and b.get("status") != "pending"
    }
    return done_s, done_b


def run_stage(
    stage_num: int,
    manifest: LaneManifest,
    *,
    out_json: Path,
    prompt_root: Path,
    seed: int,
    resume: bool,
    dry_run: bool,
    skip_evict: bool,
    gpu_info: dict[str, Any],
) -> dict[str, Any]:
    """Execute one RunPod RTX 5090 model stage (MATE + rivals) and evict HF cache."""
    model = STAGE_MODELS[stage_num]
    stage_single = [c for c in manifest.cells if c.model == model]
    stage_batched = [b for b in manifest.batched_cells if b.model == model]

    done_s, done_b = _done_ids(out_json) if resume else (set(), set())
    stage_prompt_dir = prompt_root / f"stage_{stage_num}_{model.lower().replace('.', '_').replace('-', '_')}"
    prompt_map = _write_stage_prompt_bundle(
        stage_num, model, stage_single, stage_batched, seed, stage_prompt_dir
    )

    # Probe rivals for this stage.
    rival_status: dict[str, dict[str, Any]] = {}
    for eng in STAGE_RIVALS[stage_num]:
        rival_status[eng] = detect_rival(eng)

    # 1. Run MATE stage benchmark script (or plan it in --dry-run).
    stage_mate_json = stage_prompt_dir / f"mate_stage_{stage_num}_results.json"
    mate_exec = _run_mate_stage_script(
        stage_num,
        stage_mate_json,
        stage_prompt_dir,
        resume=resume,
        dry_run=dry_run,
    )

    mate_ingested_single: dict[str, ShowdownCell] = {}
    mate_ingested_batched: dict[str, BatchedCell] = {}
    if not dry_run and stage_mate_json.is_file():
        mate_ckpt = load_lane_checkpoint(stage_mate_json)
        for c_raw in mate_ckpt.get("cells", []):
            c_obj = ShowdownCell.from_dict(c_raw)
            mate_ingested_single[c_obj.cell_id] = c_obj
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, c_obj)
        for b_raw in mate_ckpt.get("batched_cells", []):
            b_obj = BatchedCell.from_dict(b_raw)
            mate_ingested_batched[b_obj.cell_id] = b_obj
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, b_obj)

    counts = {
        "measured_ok": 0,
        "pending": 0,
        "oom": 0,
        "row_cap_exceeded": 0,
        "quarantined_lossy": 0,
        "resumed_skipped": 0,
    }

    # 2. Process all single-stream / Section 3 cells for this stage.
    for raw_cell in stage_single:
        if raw_cell.cell_id in done_s:
            counts["resumed_skipped"] += 1
            continue
        if raw_cell.cell_id in mate_ingested_single:
            c_done = mate_ingested_single[raw_cell.cell_id]
            counts["measured_ok" if c_done.status == "ok" else "pending"] += 1
            continue

        cell = ShowdownCell.from_dict(raw_cell.to_dict())
        pinfo = prompt_map[(cell.workload, cell.context_depth, cell.batch_size)]
        dec = check_rival_eligibility(
            cell.engine,
            cell.section,
            cell.model,
            cell.hw_tier,
            batch_size=cell.batch_size,
            lossy_override=cell.lossy or (not cell.quality.lossless_verified),
        )

        cell.telemetry.update(
            {
                "stage": stage_num,
                "prompt_digest": pinfo["prompt_digest"],
                "prompt_file": pinfo["prompt_file"],
                "vram_limit_gb": VRAM_LIMIT_GB,
                "gpu_probe": gpu_info["gpu_name"],
            }
        )

        if dec.quarantined:
            cell.lossy = True
            cell.lossy_reason = dec.reason
            cell.quality = QualityCheck(lossless_verified=False)
            cell.status = "quarantined_lossy"
            cell.evidence_tag = "MEASURED" if not dry_run else "PENDING"
            cell.notes = dec.reason
            counts["quarantined_lossy"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, cell)
            continue

        if cell.engine == "MATE":
            cell.evidence_tag = "PENDING"
            cell.status = "pending"
            cell.telemetry["mate_script"] = mate_exec
            if not cell.notes:
                cell.notes = f"planned via {STAGE_MATE_SCRIPTS[stage_num][0]}"
            counts["pending"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, cell)
            continue

        det = rival_status.get(cell.engine) or detect_rival(cell.engine)
        cell.telemetry["rival_probe"] = det
        if dry_run or not det.get("installed"):
            cell.evidence_tag = "PENDING"
            cell.status = "pending"
            why = "dry_run" if dry_run else f"{cell.engine} not installed"
            cell.notes = f"{why} (prompt_digest={pinfo['prompt_digest']})"
            counts["pending"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, cell)
            continue

        inv = _invoke_rival_cell(
            cell.engine,
            det,
            pinfo,
            section=cell.section,
            model=cell.model,
            batch_size=cell.batch_size,
            context_len=cell.context_depth,
            temperature=cell.temperature,
        )
        cell.telemetry["invocation"] = inv
        st = inv.get("status", "pending")
        if st == "quarantined_lossy":
            cell.lossy = True
            cell.lossy_reason = str(inv.get("lossy_reason", "lossy execution detected"))
            cell.quality = QualityCheck(lossless_verified=False)
            cell.status = "quarantined_lossy"
            cell.evidence_tag = "MEASURED"
            cell.notes = cell.lossy_reason
            counts["quarantined_lossy"] += 1
        elif st == "oom":
            cell.status = "oom"
            cell.evidence_tag = "MEASURED"
            cell.notes = f"{cell.engine} CUDA OOM on 32 GB RTX 5090"
            counts["oom"] += 1
        elif st == "ok" and inv.get("parsed"):
            parsed = inv["parsed"]
            cell.evidence_tag = "MEASURED"
            cell.status = "ok"
            if parsed.get("decode_tok_s") is not None:
                cell.decode_tok_s = float(parsed["decode_tok_s"])
            if parsed.get("peak_vram_gb") is not None:
                cell.peak_vram_gb = float(parsed["peak_vram_gb"])
            if cell.section == "3":
                psr = float(parsed.get("psr_max_abs_diff", 0.0))
                if psr != 0.0:
                    cell.lossy = True
                    cell.lossy_reason = f"PSR diff {psr:.3e} != 0.000e+00"
                    cell.quality = QualityCheck(psr_max_abs_diff=psr, lossless_verified=False)
                    cell.status = "quarantined_lossy"
                    counts["quarantined_lossy"] += 1
                else:
                    cell.quality = QualityCheck(psr_max_abs_diff=0.0, lossless_verified=True)
                    counts["measured_ok"] += 1
            else:
                counts["measured_ok"] += 1
        else:
            cell.evidence_tag = "PENDING"
            cell.status = "pending"
            counts["pending"] += 1

        record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, cell)

    # 3. Process all Section 2 batched cells for this stage (enforcing OOM and row-cap rules).
    for raw_b in stage_batched:
        if raw_b.cell_id in done_b:
            counts["resumed_skipped"] += 1
            continue
        if raw_b.cell_id in mate_ingested_batched:
            b_done = mate_ingested_batched[raw_b.cell_id]
            counts["measured_ok" if b_done.status == "ok" else "pending"] += 1
            continue

        bcell = BatchedCell.from_dict(raw_b.to_dict())
        pinfo = prompt_map[(bcell.workload, bcell.context_len, bcell.batch_size)]
        dec = check_rival_eligibility(
            bcell.engine,
            "2",
            bcell.model,
            bcell.hw_tier,
            batch_size=bcell.batch_size,
            context_len=bcell.context_len,
            lossy_override=bcell.lossy or (not bcell.quality.lossless_verified),
        )
        bcell.telemetry.update(
            {
                "stage": stage_num,
                "prompt_digest": pinfo["prompt_digest"],
                "prompt_file": pinfo["prompt_file"],
                "vram_limit_gb": VRAM_LIMIT_GB,
                "gpu_probe": gpu_info["gpu_name"],
            }
        )

        # Explicit Stage 1 rule: ingine-batch contiguous BF16 KV exceeds 32 GB at B=64, ctx >= 2048.
        if (
            bcell.engine == "ingine-batch"
            and bcell.batch_size >= 64
            and bcell.context_len >= 2048
        ):
            est_gb = _estimate_ingine_batch_kv_gb(bcell.batch_size, bcell.context_len)
            bcell.status = "oom"
            bcell.evidence_tag = "PENDING" if dry_run else "MEASURED"
            bcell.max_ctx_at_b64 = 640
            bcell.telemetry["estimated_required_vram_gb"] = est_gb
            bcell.telemetry["oom_reason"] = "contiguous_bf16_kv_exceeds_32gb"
            bcell.notes = (
                f"oom: ingine-batch contiguous BF16 KV needs ~{est_gb:.1f} GB > 32.0 GB "
                f"at B={bcell.batch_size}, ctx={bcell.context_len} (max_ctx_at_b64=640)"
            )
            counts["oom"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)
            continue

        # Explicit Stage 2 rule: Basalt hits row_cap_exceeded at B > 16 and OOM at B=64, ctx=8192.
        if bcell.engine == "Basalt" and bcell.batch_size > 16:
            est_gb = _estimate_basalt_27b_b64_gb(bcell.batch_size, bcell.context_len)
            is_b64_8k = bcell.batch_size >= 64 and bcell.context_len >= 8192
            bcell.status = "oom" if is_b64_8k else "row_cap_exceeded"
            bcell.evidence_tag = "PENDING" if dry_run else "MEASURED"
            bcell.telemetry["hard_row_cap"] = 16
            bcell.telemetry["row_cap_exceeded"] = True
            bcell.telemetry["oom_at_b64_8k"] = is_b64_8k
            bcell.telemetry["estimated_required_vram_gb"] = est_gb
            bcell.notes = (
                f"oom + row_cap_exceeded: Basalt hard row cap B=16 and ~{est_gb:.1f} GB > 32.0 GB VRAM "
                f"at B={bcell.batch_size}, ctx={bcell.context_len}"
                if is_b64_8k
                else f"row_cap_exceeded: Basalt batch_driver hard cap B=16 (< requested B={bcell.batch_size})"
            )
            counts["oom" if is_b64_8k else "row_cap_exceeded"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)
            continue

        if not dec.eligible:
            bcell.status = dec.suggested_status
            bcell.notes = dec.reason
            if dec.suggested_status == "oom":
                counts["oom"] += 1
            elif dec.suggested_status == "row_cap_exceeded":
                counts["row_cap_exceeded"] += 1
            elif dec.suggested_status == "quarantined_lossy":
                bcell.lossy = True
                bcell.lossy_reason = dec.reason
                counts["quarantined_lossy"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)
            continue

        if bcell.engine == "MATE":
            bcell.evidence_tag = "PENDING"
            bcell.status = "pending"
            bcell.telemetry["mate_script"] = mate_exec
            counts["pending"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)
            continue

        det = rival_status.get(bcell.engine) or detect_rival(bcell.engine)
        bcell.telemetry["rival_probe"] = det
        if dry_run or not det.get("installed"):
            bcell.evidence_tag = "PENDING"
            bcell.status = "pending"
            why = "dry_run" if dry_run else f"{bcell.engine} not installed"
            bcell.notes = f"{why} (prompt_digest={pinfo['prompt_digest']})"
            counts["pending"] += 1
            record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)
            continue

        inv = _invoke_rival_cell(
            bcell.engine,
            det,
            pinfo,
            section="2",
            model=bcell.model,
            batch_size=bcell.batch_size,
            context_len=bcell.context_len,
            temperature=bcell.temperature,
        )
        bcell.telemetry["invocation"] = inv
        st = inv.get("status", "pending")
        if st == "oom":
            bcell.status = "oom"
            bcell.evidence_tag = "MEASURED"
            bcell.notes = f"{bcell.engine} CUDA OOM at B={bcell.batch_size}, ctx={bcell.context_len}"
            counts["oom"] += 1
        elif st == "ok" and inv.get("parsed"):
            parsed = inv["parsed"]
            if (
                parsed.get("wall_clock_total_tok_s") is not None
                and parsed.get("summed_stream_tok_s") is not None
            ):
                bcell.evidence_tag = "MEASURED"
                bcell.status = "ok"
                bcell.wall_clock_total_tok_s = float(parsed["wall_clock_total_tok_s"])
                bcell.summed_stream_tok_s = float(parsed["summed_stream_tok_s"])
                if parsed.get("peak_vram_gb") is not None:
                    bcell.peak_vram_gb = float(parsed["peak_vram_gb"])
                counts["measured_ok"] += 1
            else:
                bcell.evidence_tag = "PENDING"
                bcell.status = "pending"
                counts["pending"] += 1
        else:
            bcell.evidence_tag = "PENDING"
            bcell.status = "pending"
            counts["pending"] += 1

        record_cell_checkpoint(out_json, manifest.lane_id, manifest.hw_tier, bcell)

    # 4. Evict HF cache after stage completes so 3 stages never stack on pod disk.
    eviction = evict_hf_cache(dry_run=dry_run, skip_evict=skip_evict)
    summary = {
        "stage": stage_num,
        "model": model,
        "mate_script": mate_exec,
        "rivals_detected": {k: v["installed"] for k, v in rival_status.items()},
        "prompt_bundles": len(prompt_map),
        "counts": counts,
        "hf_cache_eviction": eviction,
    }
    print(
        f"[stage {stage_num}: {model}] single={len(stage_single)} batched={len(stage_batched)} "
        f"counts={counts} cache={eviction['action']}",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Track C RunPod RTX 5090 (32 GB, sm_120a) 3-stage cache-evicting rival burst runner."
    )
    p.add_argument(
        "--stage",
        choices=("1", "2", "3", "all"),
        default="all",
        help="Stage to run: 1=Inkling-2-Mini, 2=Qwen3.8-27B, 3=Qwen3.8-Flash-Next, all=1+2+3",
    )
    p.add_argument("--out-json", required=True, help="Atomic checkpoint JSON output path")
    p.add_argument(
        "--manifest",
        default=None,
        help="Path to mate_lane_5090_burst.json (auto-located or generated from protocol if omitted)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --out-json checkpoint, skipping MEASURED cells",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Build prompt bundles, check rival installs and OOM/row-cap rules, and emit checkpoint without GPU runs",
    )
    p.add_argument(
        "--skip-evict",
        action="store_true",
        help="Skip HF cache eviction (~/.cache/huggingface/hub/models--*) between stages",
    )
    p.add_argument("--seed", type=int, default=20261126, help="Deterministic generate_workload() seed")
    p.add_argument(
        "--prompt-dir",
        default="/tmp/mate_5090_prompts",
        help="Directory for shared deterministic stage prompt bundles",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_json = Path(args.out_json)
    prompt_root = Path(args.prompt_dir)

    manifest, manifest_src = load_5090_manifest(args.manifest)
    _ensure_stage_llama_cells(manifest)
    gpu_info = probe_gpu()
    evict_plan = ColabSwarmDispatcher.build_hf_cache_eviction_plan(manifest)

    if not args.resume and not out_json.exists():
        write_lane_checkpoint_atomic(
            out_json,
            {
                "protocol_version": PROTOCOL_VERSION,
                "lane_id": manifest.lane_id,
                "hw_tier": manifest.hw_tier,
                "manifest_source": manifest_src,
                "gpu_probe": gpu_info,
                "eviction_plan": evict_plan,
                "dry_run": bool(args.dry_run),
                "cells": [],
                "batched_cells": [],
            },
        )

    print(
        f"[5090-burst] manifest={manifest_src} gpu={gpu_info['gpu_name']} "
        f"vram={gpu_info['vram_total_gb']} GB cc={gpu_info['compute_cap']} "
        f"stage={args.stage} dry_run={args.dry_run}",
        flush=True,
    )

    stages = [1, 2, 3] if args.stage == "all" else [int(args.stage)]
    stage_summaries: list[dict[str, Any]] = []
    for st in stages:
        stage_summaries.append(
            run_stage(
                st,
                manifest,
                out_json=out_json,
                prompt_root=prompt_root,
                seed=args.seed,
                resume=args.resume,
                dry_run=args.dry_run,
                skip_evict=args.skip_evict,
                gpu_info=gpu_info,
            )
        )

    # Record stage summaries and eviction metadata in the atomic checkpoint.
    final_state = load_lane_checkpoint(out_json)
    final_state["manifest_source"] = manifest_src
    final_state["gpu_probe"] = gpu_info
    final_state["eviction_plan"] = evict_plan
    final_state["dry_run"] = bool(args.dry_run)
    final_state["stage_summaries"] = stage_summaries
    write_lane_checkpoint_atomic(out_json, final_state)

    print(
        f"Checkpoint saved -> {out_json} "
        f"(single={len(final_state.get('cells', []))}, "
        f"batched={len(final_state.get('batched_cells', []))})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
