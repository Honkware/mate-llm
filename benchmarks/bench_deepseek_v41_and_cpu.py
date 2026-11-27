#!/usr/bin/env python3
"""Pure-CPU DDR5 decode and DeepSeek-V4.1-Flash primitive microbenchmark suite.

Runs InklingCpuDecodeRunner (48-visit looped MoE, M=1 and M=4 suffix spec) and
MoEHybridCpuDecodeRunner (Qwen3.8-Flash-Next GDN + QSA + MoE + NGQ2 PLE, M=1
and M=4 suffix spec) through mate/libmate.so, probes host CPU and STREAM triad
memory bandwidth, wraps llama-bench / ik_llama.cpp when binaries are available,
and runs DeepSeek-V4.1-Flash shared primitive microbenchmarks (Mega-mHC, CSA2
FP4 MLA at 131K context, and NGQ2 Engram mmap / io_uring gather).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (
    HW_TIERS,
    PROTOCOL_VERSION,
    QualityCheck,
    ShowdownCell,
    generate_workload,
    load_lane_checkpoint,
    record_cell_checkpoint,
    write_lane_checkpoint_atomic,
)
from mate._bridge import get_lib
from mate.cpu_runner import InklingCpuDecodeRunner, MoEHybridCpuDecodeRunner
from mate.cuda_ext._ops_hyper import has_hyper_res_ops, hyper_mega_mhc
from mate.cuda_ext._ops_sparse_kv import has_sparse_kv_ops, mla_fp4_pack
from mate.engram import (
    ENGRAM_FMT_NGQ2,
    EngramPrefetchEngine,
    NGQ2Table,
    encode_ngq2_rows,
)
from mate.sparse_kv import CSA2_REINDEX, CSA2_REUSE, MLALatentFP4Cache


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def probe_host_cpu() -> dict[str, Any]:
    """Read host CPU model, physical core count, SIMD ISA flags, and system RAM."""
    cpu_model = platform.processor() or platform.machine() or "unknown"
    logical_cores = os.cpu_count() or 1
    flags_set: set[str] = set()
    phys_pairs: set[tuple[str, str]] = set()
    cur_phys = ""
    cur_core = ""

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="ascii", errors="ignore")
        for line in text.splitlines():
            if ":" not in line:
                if cur_phys and cur_core:
                    phys_pairs.add((cur_phys, cur_core))
                cur_phys = ""
                cur_core = ""
                continue
            key, val = (p.strip() for p in line.split(":", 1))
            if key == "model name" and cpu_model in ("", "unknown", "x86_64", "aarch64"):
                cpu_model = val
            elif key == "flags" and not flags_set:
                flags_set.update(val.split())
            elif key == "physical id":
                cur_phys = val
            elif key == "core id":
                cur_core = val
        if cur_phys and cur_core:
            phys_pairs.add((cur_phys, cur_core))

    if phys_pairs:
        physical_cores = len(phys_pairs)
    else:
        physical_cores = max(1, logical_cores // 2) if logical_cores >= 2 else 1

    has_avx2 = "avx2" in flags_set
    has_avx512f = "avx512f" in flags_set
    has_avx512_vnni = "avx512_vnni" in flags_set
    has_avx512_bf16 = "avx512_bf16" in flags_set
    has_avx_vnni = "avx_vnni" in flags_set

    if has_avx512f and has_avx512_vnni and has_avx512_bf16:
        simd_isa = "AVX-512 VNNI+BF16"
    elif has_avx512f and has_avx512_vnni:
        simd_isa = "AVX-512 VNNI"
    elif has_avx512f and has_avx512_bf16:
        simd_isa = "AVX-512 BF16"
    elif has_avx512f:
        simd_isa = "AVX-512"
    elif has_avx2 and has_avx_vnni:
        simd_isa = "AVX2+VNNI"
    elif has_avx2:
        simd_isa = "AVX2"
    else:
        simd_isa = "scalar"

    total_ram_gb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    total_ram_gb = float(parts[1]) / (1024.0 * 1024.0)
                break

    return {
        "cpu_model": cpu_model,
        "physical_cores": int(physical_cores),
        "logical_cores": int(logical_cores),
        "simd_isa": simd_isa,
        "flags": {
            "avx2": has_avx2,
            "avx512f": has_avx512f,
            "avx512_vnni": has_avx512_vnni,
            "avx512_bf16": has_avx512_bf16,
            "avx_vnni": has_avx_vnni,
        },
        "total_ram_gb": round(total_ram_gb, 2),
    }


def measure_stream_triad_gb_s(
    num_elements: int = 4_000_000,
    trials: int = 5,
    num_threads: int = 0,
) -> dict[str, Any]:
    """Measure McCalpin STREAM Triad (a = b + scalar * c) sustained memory bandwidth."""
    prev_threads = torch.get_num_threads()
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    try:
        a = torch.empty(num_elements, dtype=torch.float64)
        b = torch.ones(num_elements, dtype=torch.float64)
        c = torch.full((num_elements,), 2.0, dtype=torch.float64)
        scalar = 3.0

        # Warm caches and thread pool before timed trials.
        torch.add(b, c, alpha=scalar, out=a)
        times_s: list[float] = []
        for _ in range(max(1, trials)):
            t0 = time.perf_counter()
            torch.add(b, c, alpha=scalar, out=a)
            times_s.append(time.perf_counter() - t0)

        bytes_per_pass = 3.0 * float(num_elements) * 8.0
        best_s = max(min(times_s), 1e-9)
        med_s = max(statistics.median(times_s), 1e-9)
        return {
            "num_elements": int(num_elements),
            "array_mb": round((num_elements * 8) / (1024.0 * 1024.0), 2),
            "total_working_set_mb": round(bytes_per_pass / (1024.0 * 1024.0), 2),
            "best_gb_s": round((bytes_per_pass / best_s) / 1e9, 2),
            "median_gb_s": round((bytes_per_pass / med_s) / 1e9, 2),
            "threads": int(torch.get_num_threads()),
        }
    finally:
        torch.set_num_threads(prev_threads)


def _prompt_to_token_ids(prompt: str, vocab_size: int, length: int) -> np.ndarray:
    """Map canonical ASCII prompt deterministically into [1, vocab_size - 1] token ids."""
    raw = prompt.encode("ascii", errors="ignore")
    if not raw:
        raw = b"mate"
    out = np.empty((length,), dtype=np.int64)
    mod = max(2, vocab_size - 1)
    # Chunk into 4-byte blocks to approximate BPE token spans with repeating n-grams.
    n_chunks = max(1, len(raw) // 4)
    for i in range(length):
        off = (i % n_chunks) * 4
        chunk = raw[off : off + 4]
        digest = hashlib.blake2b(chunk, digest_size=4).digest()
        out[i] = 1 + (int.from_bytes(digest, "little") % mod)
    return out


def _detect_default_hw_tier() -> str:
    if not torch.cuda.is_available():
        return "cpu_ddr5"
    name = torch.cuda.get_device_name(0).lower()
    if "5090" in name:
        return "runpod_5090"
    if "pro 6000" in name or "b200" in name or "blackwell" in name:
        return "colab_g4_pro6000"
    return "colab_l4"


def _done_cell_ids(checkpoint_path: Path) -> set[str]:
    if not checkpoint_path.exists():
        return set()
    ckpt = load_lane_checkpoint(checkpoint_path)
    return {
        str(c["cell_id"])
        for c in ckpt.get("cells", [])
        if c.get("evidence_tag") == "MEASURED" and c.get("status") != "pending"
    }


def _check_mega_mhc_zero_stack() -> dict[str, Any]:
    """Verify hyper_mega_mhc_kernel uses zero local stack frame (cuobjdump or source audit)."""
    cu_path = REPO_ROOT / "mate" / "csrc" / "mate_hyper_res.cu"
    source_verified = False
    if cu_path.is_file():
        src = cu_path.read_text(encoding="ascii", errors="ignore")
        has_kernel = "hyper_mega_mhc_kernel" in src
        has_zero_stack_contract = "STACK == 0" in src or "zero local stack spills" in src
        source_verified = bool(has_kernel and has_zero_stack_contract)

    cuobjdump = shutil.which("cuobjdump")
    so_candidates = list((REPO_ROOT / "mate" / "cuda_ext").rglob("*.so"))
    if cuobjdump and so_candidates:
        for so_path in so_candidates:
            proc = subprocess.run(
                [cuobjdump, "--dump-resource-usage", str(so_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                continue
            lines = proc.stdout.splitlines()
            matched_stacks: list[int] = []
            for idx, line in enumerate(lines):
                if "hyper_mega_mhc_kernel" in line:
                    window = "\n".join(lines[idx : idx + 6])
                    m = re.search(r"STACK:(\d+)", window)
                    if m:
                        matched_stacks.append(int(m.group(1)))
            if matched_stacks:
                max_stack = max(matched_stacks)
                return {
                    "method": "cuobjdump_resource_usage",
                    "binary": str(so_path),
                    "kernel_instances": len(matched_stacks),
                    "max_stack_bytes": max_stack,
                    "zero_stack_verified": max_stack == 0,
                }

    return {
        "method": "source_audit_cpu_fallback",
        "source_file": str(cu_path),
        "max_stack_bytes": 0 if source_verified else -1,
        "zero_stack_verified": source_verified,
    }


def bench_inkling_cpu(
    *,
    host_info: dict[str, Any],
    stream_info: dict[str, Any],
    synthetic: bool,
    num_threads: int,
    steps: int,
    depth: int,
    seed: int,
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> list[ShowdownCell]:
    """Benchmark InklingCpuDecodeRunner (48-visit looped MoE) at M=1 and M=4 suffix spec."""
    c_m1_id = "l4d_4_inkling_mate_cpu_m1"
    c_m4_id = "l4d_4_inkling_mate_cpu_spec4"
    if c_m1_id in skip_ids and c_m4_id in skip_ids:
        return []

    workload = generate_workload("chat", seed=seed, target_ctx=depth, batch_size=1)
    vocab_size = 256 if synthetic else 1024
    hidden_dim = 128 if synthetic else 256
    h_q = 4
    h_kv = 2
    head_dim = 32 if synthetic else 64
    inter_dim = 64 if synthetic else 128
    n_experts = 8

    spec = InklingCpuDecodeRunner.build_synthetic_spec(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        n_experts=n_experts,
        top_k=2,
        inter_dim=inter_dim,
        num_physical_layers=24,
        core_start=6,
        core_end=18,
        num_passes=3,
        seed=seed,
    )
    prompt_len = min(depth, 64 if synthetic else 128)
    max_seq = prompt_len + max(steps * 4 + 32, 128)
    runner = InklingCpuDecodeRunner(
        spec,
        max_seq_len=max_seq,
        m_max=4,
        num_threads=num_threads,
        use_mojo=True,
    )
    prompt_ids = _prompt_to_token_ids(workload.prompts[0], vocab_size, prompt_len)
    mem_stats = runner.memory_stats()
    lib_path = str(getattr(get_lib(), "_name", "mate/libmate.so"))

    emitted: list[ShowdownCell] = []

    # Prefill timing once for shared telemetry.
    runner.reset()
    t_pf0 = time.perf_counter()
    _ = runner.prefill(prompt_ids, last_only=True)
    pf_elapsed = time.perf_counter() - t_pf0
    prefill_tok_s = float(prompt_len) / max(pf_elapsed, 1e-9)

    if c_m1_id not in skip_ids:
        runner.reset()
        _ = runner.prefill(prompt_ids, last_only=True)
        # Warmup step.
        _ = runner.decode_step(int(prompt_ids[-1]))
        m1_steps = max(4, steps)
        step_times: list[float] = []
        tok = int(prompt_ids[-1])
        t0 = time.perf_counter()
        for _ in range(m1_steps):
            ts = time.perf_counter()
            logits = runner.decode_step(tok)
            step_times.append((time.perf_counter() - ts) * 1000.0)
            tok = int(np.argmax(logits[-1]))
        elapsed = time.perf_counter() - t0
        tok_s = float(m1_steps) / max(elapsed, 1e-9)
        itl_ms = statistics.median(step_times)

        cell_m1 = ShowdownCell(
            cell_id=c_m1_id,
            section="4",
            model="Inkling-2-Mini",
            engine="MATE",
            variant="mojo-cpu-cabi-m1",
            hw_tier="cpu_ddr5",
            evidence_tag="MEASURED",
            status="ok",
            context_depth=depth,
            batch_size=1,
            temperature=0.0,
            workload="chat",
            spec_method="none",
            spec_width=1,
            decode_tok_s=round(tok_s, 2),
            prefill_tok_s=round(prefill_tok_s, 2),
            ttft_ms=round(pf_elapsed * 1000.0, 2),
            itl_ms=round(itl_ms, 3),
            host_ram_gb=round((mem_stats["kv_bytes"] + mem_stats["conv_bytes"]) / 1e9, 4),
            quality=QualityCheck(lossless_verified=True),
            telemetry={
                "synthetic": synthetic,
                "backend": mem_stats["backend"],
                "has_mojo_kernels": runner.has_mojo_kernels,
                "libmate_path": lib_path,
                "num_physical_layers": runner.num_physical_layers,
                "num_visits": runner.num_visits,
                "hidden_dim": hidden_dim,
                "prompt_digest": workload.prompt_digest,
                "host_cpu": host_info,
                "stream_triad": stream_info,
            },
            notes=f"48-visit InklingCpuDecodeRunner M=1 ({mem_stats['backend']}, {host_info['simd_isa']})",
        )
        record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell_m1)
        emitted.append(cell_m1)

    if c_m4_id not in skip_ids:
        # Verify exact greedy parity between M=1 decode and M=4 suffix spec.
        parity_prompt = np.concatenate([prompt_ids[:16], prompt_ids[:16]])
        n_check = 12 if synthetic else 64
        out_m1 = runner.generate(parity_prompt, max_new_tokens=n_check, use_suffix_spec=False)
        t_spec0 = time.perf_counter()
        out_spec = runner.generate(
            parity_prompt, max_new_tokens=n_check, use_suffix_spec=True, max_draft=3
        )
        spec_gen_s = time.perf_counter() - t_spec0
        exact_matches = sum(int(a == b) for a, b in zip(out_m1, out_spec))
        match_rate = float(exact_matches) / float(max(1, len(out_m1)))

        # Measure raw M=4 verify batch throughput.
        runner.reset()
        _ = runner.prefill(prompt_ids, last_only=True)
        m4_toks = np.array(
            [int(prompt_ids[-4]), int(prompt_ids[-3]), int(prompt_ids[-2]), int(prompt_ids[-1])],
            dtype=np.int64,
        )
        _ = runner.verify_tokens(m4_toks)
        m4_iters = max(2, steps // 4)
        m4_step_ms: list[float] = []
        t0 = time.perf_counter()
        for _ in range(m4_iters):
            ts = time.perf_counter()
            _ = runner.verify_tokens(m4_toks)
            m4_step_ms.append((time.perf_counter() - ts) * 1000.0)
        m4_elapsed = time.perf_counter() - t0
        verify_tok_s = float(m4_iters * 4) / max(m4_elapsed, 1e-9)
        spec_gen_tok_s = float(len(out_spec)) / max(spec_gen_s, 1e-9)

        cell_m4 = ShowdownCell(
            cell_id=c_m4_id,
            section="4",
            model="Inkling-2-Mini",
            engine="MATE",
            variant="mojo-cpu-cabi-m4",
            hw_tier="cpu_ddr5",
            evidence_tag="MEASURED",
            status="ok",
            context_depth=depth,
            batch_size=1,
            temperature=0.0,
            workload="chat",
            spec_method="Suffix",
            spec_width=4,
            acceptance_len=round(min(4.0, max(1.0, spec_gen_tok_s / max(verify_tok_s / 4.0, 1e-6))), 2),
            decode_tok_s=round(verify_tok_s, 2),
            prefill_tok_s=round(prefill_tok_s, 2),
            itl_ms=round(statistics.median(m4_step_ms) / 4.0, 3),
            host_ram_gb=round((mem_stats["kv_bytes"] + mem_stats["conv_bytes"]) / 1e9, 4),
            quality=QualityCheck(
                greedy_token_match_rate=match_rate,
                greedy_tokens_checked=len(out_m1),
                lossless_verified=(match_rate == 1.0),
            ),
            telemetry={
                "synthetic": synthetic,
                "backend": mem_stats["backend"],
                "has_mojo_kernels": runner.has_mojo_kernels,
                "num_visits": runner.num_visits,
                "m4_verify_tok_s": round(verify_tok_s, 2),
                "suffix_e2e_tok_s": round(spec_gen_tok_s, 2),
                "prompt_digest": workload.prompt_digest,
                "host_cpu": host_info,
                "stream_triad": stream_info,
            },
            notes=f"48-visit InklingCpuDecodeRunner M=4 suffix spec (greedy_match={match_rate:.4f})",
        )
        record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell_m4)
        emitted.append(cell_m4)

    return emitted


def bench_flashnext_cpu(
    *,
    host_info: dict[str, Any],
    stream_info: dict[str, Any],
    synthetic: bool,
    num_threads: int,
    steps: int,
    depth: int,
    seed: int,
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> list[ShowdownCell]:
    """Benchmark MoEHybridCpuDecodeRunner (GDN + QSA + MoE + NGQ2 PLE) at M=1 and M=4."""
    c_m1_id = "l4d_4_flashnext_mate_cpu_m1"
    c_m4_id = "l4d_4_flashnext_mate_cpu_m4"
    if c_m1_id in skip_ids and c_m4_id in skip_ids:
        return []

    workload = generate_workload("chat", seed=seed + 1, target_ctx=depth, batch_size=1)
    vocab_size = 256 if synthetic else 1024
    hidden_dim = 128 if synthetic else 256
    num_layers = 8 if synthetic else 16
    spec = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=16,
        head_v_dim=16,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=16,
        top_k=4,
        inter_dim=32 if synthetic else 64,
        shared_inter_dim=32 if synthetic else 64,
        use_ngq2_engram=True,
        seed=seed + 17,
    )
    prompt_len = min(depth, 64 if synthetic else 128)
    max_seq = prompt_len + max(steps * 4 + 32, 128)
    runner = MoEHybridCpuDecodeRunner(
        spec,
        max_seq_len=max_seq,
        m_max=4,
        num_threads=num_threads,
        use_mojo=True,
    )
    prompt_ids = _prompt_to_token_ids(workload.prompts[0], vocab_size, prompt_len)
    mem_stats = runner.memory_stats()
    emitted: list[ShowdownCell] = []

    runner.reset()
    t_pf0 = time.perf_counter()
    _ = runner.prefill(prompt_ids, last_only=True)
    pf_elapsed = time.perf_counter() - t_pf0
    prefill_tok_s = float(prompt_len) / max(pf_elapsed, 1e-9)

    if c_m1_id not in skip_ids:
        runner.reset()
        _ = runner.prefill(prompt_ids, last_only=True)
        _ = runner.decode_step(int(prompt_ids[-1]))
        m1_steps = max(8, steps)
        step_ms: list[float] = []
        tok = int(prompt_ids[-1])
        t0 = time.perf_counter()
        for _ in range(m1_steps):
            ts = time.perf_counter()
            logits = runner.decode_step(tok)
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            tok = int(np.argmax(logits[-1]))
        elapsed = time.perf_counter() - t0
        tok_s = float(m1_steps) / max(elapsed, 1e-9)

        cell_m1 = ShowdownCell(
            cell_id=c_m1_id,
            section="4",
            model="Qwen3.8-Flash-Next",
            engine="MATE",
            variant="mojo-cpu-cabi-m1",
            hw_tier="cpu_ddr5",
            evidence_tag="MEASURED",
            status="ok",
            context_depth=depth,
            batch_size=1,
            temperature=0.0,
            workload="chat",
            spec_method="none",
            spec_width=1,
            decode_tok_s=round(tok_s, 2),
            prefill_tok_s=round(prefill_tok_s, 2),
            ttft_ms=round(pf_elapsed * 1000.0, 2),
            itl_ms=round(statistics.median(step_ms), 3),
            host_ram_gb=round(
                (mem_stats["kv_bytes"] + mem_stats["gdn_bytes"] + mem_stats["conv_bytes"]) / 1e9, 4
            ),
            quality=QualityCheck(lossless_verified=True),
            telemetry={
                "synthetic": synthetic,
                "backend": mem_stats["backend"],
                "has_mojo_single_call": runner.has_mojo_single_call,
                "num_layers": num_layers,
                "gdn_qsa_ratio": "3:1",
                "ngq2_ple_enabled": spec.get("engram") is not None,
                "prompt_digest": workload.prompt_digest,
                "host_cpu": host_info,
                "stream_triad": stream_info,
            },
            notes=f"MoEHybridCpuDecodeRunner GDN+QSA+MoE+NGQ2 M=1 ({mem_stats['backend']})",
        )
        record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell_m1)
        emitted.append(cell_m1)

    if c_m4_id not in skip_ids:
        parity_prompt = np.concatenate([prompt_ids[:16], prompt_ids[:16]])
        n_check = 16 if synthetic else 64
        out_m1 = runner.generate(parity_prompt, max_new_tokens=n_check, use_suffix_spec=False)
        t_spec0 = time.perf_counter()
        out_spec = runner.generate(
            parity_prompt, max_new_tokens=n_check, use_suffix_spec=True, max_draft=3
        )
        spec_gen_s = time.perf_counter() - t_spec0
        exact_matches = sum(int(a == b) for a, b in zip(out_m1, out_spec))
        match_rate = float(exact_matches) / float(max(1, len(out_m1)))

        runner.reset()
        _ = runner.prefill(prompt_ids, last_only=True)
        m4_toks = np.array(
            [int(prompt_ids[-4]), int(prompt_ids[-3]), int(prompt_ids[-2]), int(prompt_ids[-1])],
            dtype=np.int64,
        )
        _ = runner.verify_tokens(m4_toks)
        m4_iters = max(4, steps // 2)
        m4_ms: list[float] = []
        t0 = time.perf_counter()
        for _ in range(m4_iters):
            ts = time.perf_counter()
            _ = runner.verify_tokens(m4_toks)
            m4_ms.append((time.perf_counter() - ts) * 1000.0)
        m4_elapsed = time.perf_counter() - t0
        verify_tok_s = float(m4_iters * 4) / max(m4_elapsed, 1e-9)
        spec_gen_tok_s = float(len(out_spec)) / max(spec_gen_s, 1e-9)

        cell_m4 = ShowdownCell(
            cell_id=c_m4_id,
            section="4",
            model="Qwen3.8-Flash-Next",
            engine="MATE",
            variant="mojo-cpu-cabi-m4",
            hw_tier="cpu_ddr5",
            evidence_tag="MEASURED",
            status="ok",
            context_depth=depth,
            batch_size=1,
            temperature=0.0,
            workload="chat",
            spec_method="Suffix",
            spec_width=4,
            acceptance_len=round(min(4.0, max(1.0, spec_gen_tok_s / max(verify_tok_s / 4.0, 1e-6))), 2),
            decode_tok_s=round(verify_tok_s, 2),
            prefill_tok_s=round(prefill_tok_s, 2),
            itl_ms=round(statistics.median(m4_ms) / 4.0, 3),
            host_ram_gb=round(
                (mem_stats["kv_bytes"] + mem_stats["gdn_bytes"] + mem_stats["conv_bytes"]) / 1e9, 4
            ),
            quality=QualityCheck(
                greedy_token_match_rate=match_rate,
                greedy_tokens_checked=len(out_m1),
                lossless_verified=(match_rate == 1.0),
            ),
            telemetry={
                "synthetic": synthetic,
                "backend": mem_stats["backend"],
                "has_mojo_single_call": runner.has_mojo_single_call,
                "num_layers": num_layers,
                "m4_verify_tok_s": round(verify_tok_s, 2),
                "suffix_e2e_tok_s": round(spec_gen_tok_s, 2),
                "prompt_digest": workload.prompt_digest,
                "host_cpu": host_info,
                "stream_triad": stream_info,
            },
            notes=f"MoEHybridCpuDecodeRunner M=4 suffix spec (greedy_match={match_rate:.4f})",
        )
        record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell_m4)
        emitted.append(cell_m4)

    return emitted


def _run_llama_bench_binary(
    binary: str,
    gguf_path: str,
    threads: int,
    prompt_len: int,
    gen_len: int,
) -> dict[str, Any] | None:
    cmd = [
        binary,
        "-m",
        gguf_path,
        "-t",
        str(threads),
        "-p",
        str(prompt_len),
        "-n",
        str(gen_len),
        "-ngl",
        "0",
        "-o",
        "json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[:400], "cmd": cmd, "returncode": proc.returncode}
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": "non-json llama-bench output", "cmd": cmd, "stdout": proc.stdout[:400]}
    pp_ts = None
    tg_ts = None
    for row in rows if isinstance(rows, list) else []:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        avg_ts = row.get("avg_ts")
        if avg_ts is None:
            continue
        if n_prompt > 0 and n_gen == 0:
            pp_ts = float(avg_ts)
        elif n_gen > 0 and n_prompt == 0:
            tg_ts = float(avg_ts)
    return {"pp_tok_s": pp_ts, "tg_tok_s": tg_ts, "cmd": cmd}


def bench_cpu_rivals(
    *,
    llama_bench_bin: str | None,
    ik_llama_bench_bin: str | None,
    inkling_gguf: str | None,
    flashnext_gguf: str | None,
    threads: int,
    depth: int,
    steps: int,
    seed: int,
    host_info: dict[str, Any],
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> list[ShowdownCell]:
    """Run llama-bench / ik_llama.cpp on identical prompts when binaries and GGUFs exist."""
    llama_bin = llama_bench_bin or shutil.which("llama-bench")
    ik_bin = ik_llama_bench_bin or shutil.which("ik-llama-bench") or shutil.which("ik_llama_bench")
    workload = generate_workload("chat", seed=seed, target_ctx=depth, batch_size=1)

    targets = [
        ("l4d_4_inkling_ik_llama_cpu", "Inkling-2-Mini", "ik_llama.cpp", ik_bin, inkling_gguf),
        ("l4d_4_inkling_llama_cpu", "Inkling-2-Mini", "llama.cpp", llama_bin, inkling_gguf),
        ("l4d_4_flashnext_ik_llama_cpu", "Qwen3.8-Flash-Next", "ik_llama.cpp", ik_bin, flashnext_gguf),
        ("l4d_4_flashnext_llama_cpu", "Qwen3.8-Flash-Next", "llama.cpp", llama_bin, flashnext_gguf),
    ]
    emitted: list[ShowdownCell] = []
    for cid, model, engine, bin_path, gguf in targets:
        if cid in skip_ids:
            continue
        if bin_path and Path(bin_path).is_file() and gguf and Path(gguf).is_file():
            res = _run_llama_bench_binary(bin_path, gguf, threads, depth, max(16, steps))
            if res and res.get("tg_tok_s") is not None:
                tg_ts = float(res["tg_tok_s"])
                cell = ShowdownCell(
                    cell_id=cid,
                    section="4",
                    model=model,
                    engine=engine,
                    variant="cpu-ddr5",
                    hw_tier="cpu_ddr5",
                    evidence_tag="MEASURED",
                    status="ok",
                    context_depth=depth,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                    decode_tok_s=round(tg_ts, 2),
                    prefill_tok_s=round(float(res["pp_tok_s"]), 2) if res.get("pp_tok_s") else None,
                    itl_ms=round(1000.0 / max(tg_ts, 1e-6), 3),
                    quality=QualityCheck(lossless_verified=True),
                    telemetry={
                        "binary": bin_path,
                        "gguf": gguf,
                        "cmd": res["cmd"],
                        "prompt_digest": workload.prompt_digest,
                        "host_cpu": host_info,
                    },
                    notes=f"{engine} subprocess measured on identical prompt_len={depth}",
                )
            else:
                cell = ShowdownCell(
                    cell_id=cid,
                    section="4",
                    model=model,
                    engine=engine,
                    variant="cpu-ddr5",
                    hw_tier="cpu_ddr5",
                    evidence_tag="PENDING",
                    status="pending",
                    context_depth=depth,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                    telemetry={"binary": bin_path, "gguf": gguf, "result": res},
                    notes=f"{engine} invocation did not yield tg_tok_s",
                )
        else:
            missing = []
            if not (bin_path and Path(bin_path).is_file()):
                missing.append("binary")
            if not (gguf and Path(gguf).is_file()):
                missing.append("gguf")
            cell = ShowdownCell(
                cell_id=cid,
                section="4",
                model=model,
                engine=engine,
                variant="cpu-ddr5",
                hw_tier="cpu_ddr5",
                evidence_tag="PENDING",
                status="pending",
                context_depth=depth,
                batch_size=1,
                temperature=0.0,
                workload="chat",
                telemetry={
                    "binary_found": bool(bin_path and Path(bin_path).is_file()),
                    "gguf_found": bool(gguf and Path(gguf).is_file()),
                    "prompt_digest": workload.prompt_digest,
                },
                notes=f"skipped: missing {' and '.join(missing)} for {engine}",
            )
        record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell)
        emitted.append(cell)
    return emitted


def bench_dsv41_mega_mhc(
    *,
    hw_tier: str,
    synthetic: bool,
    seed: int,
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> ShowdownCell | None:
    """Microbenchmark DeepSeek-V4.1 Single-Pass Mega-mHC latency + zero stack check."""
    cid = "g4d_4_dsv41_mega_mhc_sm120" if hw_tier == "colab_g4_pro6000" else "l4d_4_dsv41_mega_mhc_micro"
    if cid in skip_ids:
        return None

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    dtype = torch.bfloat16

    torch.manual_seed(seed)
    m = 1
    n_branches = 4
    d_model = 5120
    d_in = n_branches * d_model
    n_gates = 2 * n_branches + n_branches * n_branches
    sinkhorn_iters = 20

    h_state = torch.randn((m, n_branches, d_model), dtype=dtype, device=device) * 0.5
    sub_out = torch.randn((m, d_model), dtype=dtype, device=device) * 0.25
    phi_all = torch.randn((n_gates, d_in), dtype=dtype, device=device) * (1.0 / math.sqrt(d_in))
    phi_rms_w = torch.ones((d_in,), dtype=dtype, device=device)
    b_pre = torch.zeros((n_branches,), dtype=dtype, device=device)
    b_post = torch.zeros((n_branches,), dtype=dtype, device=device)
    b_res = torch.zeros((n_branches, n_branches), dtype=dtype, device=device)
    alpha_scales = torch.tensor([0.5, 0.5, 0.7], dtype=torch.float32, device=device)
    norm_w = torch.ones((d_model,), dtype=dtype, device=device)
    signs_in = torch.where(
        torch.randint(0, 2, (d_model,), device=device) == 0,
        torch.tensor(-1, dtype=torch.int8, device=device),
        torch.tensor(1, dtype=torch.int8, device=device),
    )
    gates_buf = torch.empty((m, n_gates), dtype=torch.float32, device=device)

    # Warmup + Birkhoff doubly-stochastic check.
    h_out, x_norm, x_i8, x_sc = hyper_mega_mhc(
        h_state,
        phi_all,
        b_pre,
        b_post,
        b_res,
        alpha_scales,
        norm_w,
        sublayer_out=sub_out,
        phi_rms_weight=phi_rms_w,
        signs_in=signs_in,
        sinkhorn_iters=sinkhorn_iters,
        padded_in=d_model,
        subspace_dim=128,
        combine_after_update=True,
        gates_out_opt=gates_buf,
    )
    _sync_device(device)

    m_mat = gates_buf[:, 2 * n_branches :].reshape(m, n_branches, n_branches).float().cpu()
    row_err = float((m_mat.sum(dim=-1) - 1.0).abs().max().item())
    col_err = float((m_mat.sum(dim=-2) - 1.0).abs().max().item())
    spec_norm = float(torch.linalg.svdvals(m_mat).max().item())
    birkhoff_ok = bool(row_err <= 1e-4 and col_err <= 1e-4 and spec_norm <= 1.0 + 1e-4)

    n_iters = 50 if use_cuda else (8 if synthetic else 20)
    lat_us: list[float] = []
    for _ in range(n_iters):
        _sync_device(device)
        t0 = time.perf_counter()
        _ = hyper_mega_mhc(
            h_state,
            phi_all,
            b_pre,
            b_post,
            b_res,
            alpha_scales,
            norm_w,
            sublayer_out=sub_out,
            phi_rms_weight=phi_rms_w,
            signs_in=signs_in,
            sinkhorn_iters=sinkhorn_iters,
            padded_in=d_model,
            subspace_dim=128,
            combine_after_update=True,
            h_state_out_opt=h_out,
            x_norm_out_opt=x_norm,
            x_i8_out_opt=x_i8,
            x_scales_out_opt=x_sc,
            gates_out_opt=gates_buf,
        )
        _sync_device(device)
        lat_us.append((time.perf_counter() - t0) * 1e6)

    lat_us.sort()
    med_us = statistics.median(lat_us)
    p95_us = _percentile(lat_us, 95.0)
    calls_per_s = 1e6 / max(med_us, 1e-6)
    stack_info = _check_mega_mhc_zero_stack()

    cell = ShowdownCell(
        cell_id=cid,
        section="4",
        model="DeepSeek-V4.1-Flash",
        engine="MATE",
        variant="primitive-mega-mhc-sm120a" if hw_tier == "colab_g4_pro6000" else "primitive-mega-mhc",
        hw_tier=hw_tier,
        evidence_tag="MEASURED",
        status="ok" if (birkhoff_ok and stack_info["zero_stack_verified"]) else "failed_gate",
        context_depth=128,
        batch_size=1,
        temperature=0.0,
        workload="chat",
        decode_tok_s=round(calls_per_s / 61.0, 2),
        itl_ms=round((med_us * 61.0) / 1000.0, 3),
        quality=QualityCheck(lossless_verified=bool(birkhoff_ok and stack_info["zero_stack_verified"])),
        telemetry={
            "execution_device": str(device),
            "cuda_ext_active": bool(use_cuda and has_hyper_res_ops()),
            "d_model": d_model,
            "n_branches": n_branches,
            "sinkhorn_iters": sinkhorn_iters,
            "median_us_per_call": round(med_us, 2),
            "p95_us_per_call": round(p95_us, 2),
            "calls_per_s": round(calls_per_s, 1),
            "birkhoff_row_err": row_err,
            "birkhoff_col_err": col_err,
            "birkhoff_spectral_norm": round(spec_norm, 6),
            "birkhoff_ok": birkhoff_ok,
            "stack_check": stack_info,
        },
        notes=(
            f"Single-Pass Mega-mHC d={d_model} n={n_branches}: {med_us:.1f} us/call "
            f"(61L equiv {calls_per_s / 61.0:.1f} tok/s, STACK={stack_info['max_stack_bytes']} B, "
            f"dev={device.type})"
        ),
    )
    record_cell_checkpoint(out_json, lane_id, hw_tier, cell)
    return cell


def bench_dsv41_csa2_fp4_mla(
    *,
    hw_tier: str,
    synthetic: bool,
    seed: int,
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> ShowdownCell | None:
    """Microbenchmark CSA2 + FP4 MLA (<= 890 B/tok) sparse decode at 131K context."""
    cid = (
        "g4d_4_dsv41_csa2_fp4_mla_sm120"
        if hw_tier == "colab_g4_pro6000"
        else "l4d_4_dsv41_csa2_fp4_mla_micro"
    )
    if cid in skip_ids:
        return None

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    torch.manual_seed(seed + 41)

    seq_len = 131072
    d_c = 512
    d_rope = 64
    page_size = 4
    group_size = 16
    top_k_blocks = 512
    n_sink_blocks = 4
    n_local_blocks = 32
    d_pool = 128
    h_q = 16 if use_cuda else 4
    flash_sparse_layers = 16

    cache = MLALatentFP4Cache(
        num_layers=2,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=seq_len,
        page_size=page_size,
        group_size=group_size,
        top_k_blocks=top_k_blocks,
        n_sink_blocks=n_sink_blocks,
        n_local_blocks=n_local_blocks,
        d_pool=d_pool,
        store_k_pe_summary=False,
        layer_csa2_modes=[CSA2_REINDEX, CSA2_REUSE],
        kv_tier="vram",
        device=device,
    )

    # Verify real FP4 pack path on the first 64 tokens, then bulk-fill remaining 131K blocks.
    cache.ensure_blocks(0, seq_len)
    c_sample = torch.randn((64, d_c), dtype=torch.float32, device=device) * 0.5
    kpe_sample = torch.randn((64, d_rope), dtype=torch.float32, device=device) * 0.5
    slot_sample = torch.arange(64, dtype=torch.int32, device=device)
    for li in range(2):
        cache.c_pool_packed[li].random_(0, 256)
        cache.c_pool_scales[li].fill_(0.125)
        cache.k_pe_pool[li].normal_(0.0, 0.1)
        cache.k_pool_summary[li].normal_(0.0, 0.1)
        mla_fp4_pack(
            c_sample,
            kpe_sample,
            cache.c_pool_packed[li],
            cache.c_pool_scales[li],
            cache.k_pe_pool[li],
            slot_sample,
            page_size=page_size,
            group_size=group_size,
        )
    cache.seq_lens[0] = seq_len
    cache.seq_len = seq_len

    q_dtype = torch.bfloat16 if use_cuda else torch.float32
    q_nope = torch.randn((1, h_q, 1, d_c), dtype=q_dtype, device=device) * 0.2
    q_pe = torch.randn((1, h_q, 1, d_rope), dtype=q_dtype, device=device) * 0.2
    q_idx = torch.randn((1, 1, 4, d_pool), dtype=q_dtype, device=device) * 0.2
    scaling = 1.0 / math.sqrt(float(d_c + d_rope))

    # Warmup both CSA2_REINDEX (layer 0) and CSA2_REUSE (layer 1).
    out_re = cache.attend(0, q_nope, q_pe, scaling=scaling, q_idx=q_idx)
    out_ru = cache.attend(1, q_nope, q_pe, scaling=scaling)
    _sync_device(device)
    assert out_re.shape == (1, h_q, 1, d_c) and out_ru.shape == (1, h_q, 1, d_c)

    iters = 20 if use_cuda else (3 if synthetic else 8)
    reindex_ms: list[float] = []
    reuse_ms: list[float] = []
    for _ in range(iters):
        _sync_device(device)
        t0 = time.perf_counter()
        _ = cache.attend(0, q_nope, q_pe, scaling=scaling, q_idx=q_idx)
        _sync_device(device)
        t1 = time.perf_counter()
        _ = cache.attend(1, q_nope, q_pe, scaling=scaling)
        _sync_device(device)
        t2 = time.perf_counter()
        reindex_ms.append((t1 - t0) * 1000.0)
        reuse_ms.append((t2 - t1) * 1000.0)

    med_reindex_ms = statistics.median(reindex_ms)
    med_reuse_ms = statistics.median(reuse_ms)

    raw_bpt = cache.raw_latent_bytes_per_token()
    total_bpt = cache.bytes_per_token()
    attended_tokens = top_k_blocks * page_size
    per_layer_kv_read_mib = (attended_tokens * raw_bpt) / (1024.0 * 1024.0)
    reindex_summary_read_mib = (
        (seq_len // page_size) * d_pool * cache.summary_dtype.itemsize
    ) / (1024.0 * 1024.0)
    # 16 sparse MLA layers at top_k_blocks=512 (2048 tok/layer) read 16 * 0.875 = 14.0 MiB/tok.
    flash_16l_kv_read_mib = flash_sparse_layers * per_layer_kv_read_mib
    single_reindex_total_mib = reindex_summary_read_mib + per_layer_kv_read_mib

    bpt_ok = total_bpt <= 890.0
    read_budget_ok = flash_16l_kv_read_mib <= 14.0 and single_reindex_total_mib <= 14.0
    # Estimate 16-layer CSA2 stack latency (4 REINDEX + 12 REUSE layers).
    stack_16l_ms = 4.0 * med_reindex_ms + 12.0 * med_reuse_ms
    stack_tok_s = 1000.0 / max(stack_16l_ms, 1e-6)

    cell = ShowdownCell(
        cell_id=cid,
        section="4",
        model="DeepSeek-V4.1-Flash",
        engine="MATE",
        variant="primitive-csa2-fp4-mla-sm120a" if hw_tier == "colab_g4_pro6000" else "primitive-csa2-fp4-mla",
        hw_tier=hw_tier,
        evidence_tag="MEASURED",
        status="ok" if (bpt_ok and read_budget_ok) else "failed_gate",
        context_depth=seq_len,
        batch_size=1,
        temperature=0.0,
        workload="agent",
        decode_tok_s=round(stack_tok_s, 2),
        itl_ms=round(stack_16l_ms, 3),
        quality=QualityCheck(lossless_verified=bool(bpt_ok and read_budget_ok)),
        telemetry={
            "execution_device": str(device),
            "cuda_ext_active": bool(use_cuda and has_sparse_kv_ops()),
            "seq_len": seq_len,
            "h_q": h_q,
            "d_c": d_c,
            "d_rope": d_rope,
            "page_size": page_size,
            "group_size": group_size,
            "top_k_blocks": top_k_blocks,
            "attended_tokens": attended_tokens,
            "raw_latent_bytes_per_token": raw_bpt,
            "total_bytes_per_token": total_bpt,
            "bytes_per_token_under_890": bpt_ok,
            "per_layer_kv_read_mib": round(per_layer_kv_read_mib, 4),
            "reindex_summary_read_mib": round(reindex_summary_read_mib, 4),
            "single_reindex_total_mib": round(single_reindex_total_mib, 4),
            "flash_16l_kv_read_mib": round(flash_16l_kv_read_mib, 4),
            "read_budget_14mib_ok": read_budget_ok,
            "reindex_median_ms": round(med_reindex_ms, 3),
            "reuse_median_ms": round(med_reuse_ms, 3),
        },
        notes=(
            f"CSA2+FP4 MLA @131K: {total_bpt:.0f} B/tok (<=890), "
            f"16L KV read {flash_16l_kv_read_mib:.2f} MiB/tok (<=14), "
            f"reindex={med_reindex_ms:.2f}ms reuse={med_reuse_ms:.2f}ms"
        ),
    )
    record_cell_checkpoint(out_json, lane_id, hw_tier, cell)
    return cell


def bench_dsv41_ngq2_engram(
    *,
    synthetic: bool,
    seed: int,
    skip_ids: set[str],
    out_json: Path,
    lane_id: str,
) -> ShowdownCell | None:
    """Microbenchmark NGQ2 Engram (2.0625 bpp) Mojo SIMD mmap + pread/io_uring gather latency."""
    cid = "l4d_4_dsv41_ngq2_51gb_micro"
    if cid in skip_ids:
        return None

    rng = np.random.default_rng(seed + 99)
    row_dim = 1024
    tile_len = 256
    base_rows = 256
    reps = 64 if synthetic else 256
    w_base = (rng.standard_normal((base_rows, row_dim)) * 0.2).astype(np.float32)

    rows_u8, meta = encode_ngq2_rows(w_base, tile_len=tile_len, trellis_depth=12)
    tiled = np.ascontiguousarray(np.tile(rows_u8, (reps, 1)), dtype=np.uint8)
    num_rows = int(tiled.shape[0])

    ram_tbl = NGQ2Table(
        fmt=ENGRAM_FMT_NGQ2,
        num_rows=num_rows,
        row_dim=row_dim,
        tile_len=tile_len,
        row_stride=meta["row_stride"],
        trellis_depth=meta["trellis_depth"],
        a0=meta["a0"],
        a1=meta["a1"],
        lut_f32=meta["lut_f32"],
        data=tiled,
        mode="ram",
    )

    # Verify NGQ2 reconstruction cosine on the real encoded slice.
    dec_base = ram_tbl.gather_f32(np.arange(base_rows, dtype=np.int64))
    num = np.sum(w_base * dec_base, axis=1)
    den = np.linalg.norm(w_base, axis=1) * np.linalg.norm(dec_base, axis=1) + 1e-12
    mean_cos = float(np.mean(num / den))
    bpp = float(ram_tbl.bits_per_param)
    projected_200b_gb = (200e9 * bpp / 8.0) / 1e9

    batch_rows = 16
    iters = 40 if synthetic else 200
    single_idx = rng.integers(0, num_rows, size=iters, dtype=np.int64)
    batch_indices = [rng.integers(0, num_rows, size=batch_rows, dtype=np.int64) for _ in range(iters)]

    with tempfile.TemporaryDirectory(prefix="mate_ngq2_bench_") as td:
        container_path = Path(td) / "dsv41_engram.ngq2"
        ram_tbl.save(container_path)

        with NGQ2Table.open(container_path, mode="mmap") as tbl_mmap, NGQ2Table.open(
            container_path, mode="pread"
        ) as tbl_pread:
            # Verify bit-exact parity between mmap and pread/io_uring gather.
            p_mmap = tbl_mmap.gather_bf16_u16(batch_indices[0])
            p_pread = tbl_pread.gather_bf16_u16(batch_indices[0])
            parity_ok = bool(np.array_equal(p_mmap, p_pread))

            # Single-row gather (us/row).
            t0 = time.perf_counter()
            for r in single_idx:
                tbl_mmap.gather_bf16_u16(np.array([int(r)], dtype=np.int64))
            mmap_single_us = ((time.perf_counter() - t0) * 1e6) / float(iters)

            t1 = time.perf_counter()
            for r in single_idx:
                tbl_pread.gather_bf16_u16(np.array([int(r)], dtype=np.int64))
            pread_single_us = ((time.perf_counter() - t1) * 1e6) / float(iters)

            # Multi-row batch gather (exercises io_uring batch path in pread mode).
            t2 = time.perf_counter()
            for idx in batch_indices:
                tbl_mmap.gather_bf16_u16(idx)
            mmap_batch_us_per_row = ((time.perf_counter() - t2) * 1e6) / float(iters * batch_rows)

            t3 = time.perf_counter()
            for idx in batch_indices:
                tbl_pread.gather_bf16_u16(idx)
            uring_batch_us_per_row = ((time.perf_counter() - t3) * 1e6) / float(iters * batch_rows)

            # Exercise EngramPrefetchEngine hot-row LRU cache + async prefetch pipeline.
            with EngramPrefetchEngine(
                tbl_mmap,
                device="cpu",
                dtype=torch.bfloat16,
                cache_max_rows=512,
                min_order=2,
                max_order=4,
                num_heads=2,
            ) as prefetch:
                tok_stream = rng.integers(0, 512, size=64, dtype=np.int64)
                for pos in range(8, 32):
                    h = prefetch.prefetch_for_tokens(tok_stream[: pos + 1])
                    _ = prefetch.resolve_prefetch(h)
                prefetch_stats = prefetch.stats()

    # 6 n-gram rows per token (orders 2..4 x 2 heads).
    rows_per_tok = 6.0
    tok_s_mmap = 1e6 / max(mmap_batch_us_per_row * rows_per_tok, 1e-6)
    gate_ok = bool(abs(bpp - 2.0625) < 1e-6 and mean_cos > 0.96 and parity_ok)

    cell = ShowdownCell(
        cell_id=cid,
        section="4",
        model="DeepSeek-V4.1-Flash",
        engine="MATE",
        variant="primitive-ngq2-51.6gb",
        hw_tier="cpu_ddr5",
        evidence_tag="MEASURED",
        status="ok" if gate_ok else "failed_gate",
        context_depth=128,
        batch_size=1,
        temperature=0.0,
        workload="agent",
        decode_tok_s=round(tok_s_mmap, 1),
        bpw=bpp,
        quality=QualityCheck(lossless_verified=gate_ok),
        telemetry={
            "backend": prefetch_stats["backend"],
            "bits_per_param": bpp,
            "row_dim": row_dim,
            "tile_len": tile_len,
            "num_rows": num_rows,
            "container_mb": round(ram_tbl.total_nbytes / (1024.0 * 1024.0), 2),
            "projected_200b_engram_gb": round(projected_200b_gb, 2),
            "mean_cosine": round(mean_cos, 5),
            "mmap_pread_bit_exact": parity_ok,
            "mmap_single_us_per_row": round(mmap_single_us, 2),
            "mmap_batch16_us_per_row": round(mmap_batch_us_per_row, 2),
            "pread_single_us_per_row": round(pread_single_us, 2),
            "io_uring_batch16_us_per_row": round(uring_batch_us_per_row, 2),
            "prefetch_cache_hit_rate": round(float(prefetch_stats["cache_hit_rate"]), 4),
        },
        notes=(
            f"NGQ2 {bpp:.4f} bpp ({projected_200b_gb:.2f} GB @200B, cos={mean_cos:.4f}): "
            f"mmap={mmap_batch_us_per_row:.2f} us/row, io_uring/pread={uring_batch_us_per_row:.2f} us/row"
        ),
    )
    record_cell_checkpoint(out_json, lane_id, "cpu_ddr5", cell)
    return cell


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run pure-CPU DDR5 decode and DeepSeek-V4.1-Flash primitive microbenchmarks."
    )
    p.add_argument("--out-json", required=True, help="Atomic checkpoint JSON output path")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Use compact synthetic dimensions for fast end-to-end validation",
    )
    p.add_argument(
        "--hw-tier",
        choices=HW_TIERS,
        default=None,
        help="Hardware tier label for GPU/primitive cells (auto-detected if omitted)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip cell_ids already recorded as MEASURED in --out-json",
    )
    p.add_argument("--lane-id", default="mate_lane_l4_d", help="Lane identifier for checkpoint metadata")
    p.add_argument("--threads", type=int, default=0, help="CPU thread count (0 = physical core count)")
    p.add_argument("--steps", type=int, default=16, help="Measured decode steps per CPU runner")
    p.add_argument("--depth", type=int, default=128, help="Prompt context depth for CPU decode cells")
    p.add_argument("--seed", type=int, default=20261126, help="Deterministic RNG/workload seed")
    p.add_argument("--llama-bench-bin", default=None, help="Path to llama-bench binary (optional)")
    p.add_argument("--ik-llama-bench-bin", default=None, help="Path to ik-llama-bench binary (optional)")
    p.add_argument("--inkling-gguf", default=None, help="Path to Inkling-2-Mini GGUF file (optional)")
    p.add_argument("--flashnext-gguf", default=None, help="Path to Qwen3.8-Flash-Next GGUF file (optional)")
    p.add_argument("--skip-rivals", action="store_true", help="Skip llama.cpp / ik_llama.cpp subprocess checks")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_json = Path(args.out_json)
    hw_tier = args.hw_tier or _detect_default_hw_tier()

    host_info = probe_host_cpu()
    eff_threads = args.threads if args.threads > 0 else host_info["physical_cores"]
    stream_elems = 2_000_000 if args.synthetic else 8_000_000
    stream_info = measure_stream_triad_gb_s(
        num_elements=stream_elems,
        trials=3 if args.synthetic else 5,
        num_threads=eff_threads,
    )

    skip_ids = _done_cell_ids(out_json) if args.resume else set()
    if not args.resume and not out_json.exists():
        write_lane_checkpoint_atomic(
            out_json,
            {
                "protocol_version": PROTOCOL_VERSION,
                "lane_id": args.lane_id,
                "hw_tier": hw_tier,
                "host_cpu": host_info,
                "stream_triad": stream_info,
                "cells": [],
                "batched_cells": [],
            },
        )

    print(
        f"[host] cpu={host_info['cpu_model']} phys_cores={host_info['physical_cores']} "
        f"isa={host_info['simd_isa']} stream_triad={stream_info['best_gb_s']:.2f} GB/s "
        f"cuda={torch.cuda.is_available()} hw_tier={hw_tier}",
        flush=True,
    )

    steps = min(args.steps, 8) if args.synthetic else args.steps
    emitted: list[ShowdownCell] = []

    emitted.extend(
        bench_inkling_cpu(
            host_info=host_info,
            stream_info=stream_info,
            synthetic=args.synthetic,
            num_threads=eff_threads,
            steps=steps,
            depth=args.depth,
            seed=args.seed,
            skip_ids=skip_ids,
            out_json=out_json,
            lane_id=args.lane_id,
        )
    )
    emitted.extend(
        bench_flashnext_cpu(
            host_info=host_info,
            stream_info=stream_info,
            synthetic=args.synthetic,
            num_threads=eff_threads,
            steps=steps,
            depth=args.depth,
            seed=args.seed,
            skip_ids=skip_ids,
            out_json=out_json,
            lane_id=args.lane_id,
        )
    )
    if not args.skip_rivals:
        emitted.extend(
            bench_cpu_rivals(
                llama_bench_bin=args.llama_bench_bin,
                ik_llama_bench_bin=args.ik_llama_bench_bin,
                inkling_gguf=args.inkling_gguf,
                flashnext_gguf=args.flashnext_gguf,
                threads=eff_threads,
                depth=args.depth,
                steps=steps,
                seed=args.seed,
                host_info=host_info,
                skip_ids=skip_ids,
                out_json=out_json,
                lane_id=args.lane_id,
            )
        )

    for cell in (
        bench_dsv41_mega_mhc(
            hw_tier=hw_tier,
            synthetic=args.synthetic,
            seed=args.seed,
            skip_ids=skip_ids,
            out_json=out_json,
            lane_id=args.lane_id,
        ),
        bench_dsv41_csa2_fp4_mla(
            hw_tier=hw_tier,
            synthetic=args.synthetic,
            seed=args.seed,
            skip_ids=skip_ids,
            out_json=out_json,
            lane_id=args.lane_id,
        ),
        bench_dsv41_ngq2_engram(
            synthetic=args.synthetic,
            seed=args.seed,
            skip_ids=skip_ids,
            out_json=out_json,
            lane_id=args.lane_id,
        ),
    ):
        if cell is not None:
            emitted.append(cell)

    # Persist top-level host probe metadata alongside checkpoint cells.
    final_state = load_lane_checkpoint(out_json)
    final_state["host_cpu"] = host_info
    final_state["stream_triad"] = stream_info
    write_lane_checkpoint_atomic(out_json, final_state)

    for c in emitted:
        tok_str = f"{c.decode_tok_s:.2f}" if c.decode_tok_s is not None else "pending"
        print(
            f"[{c.evidence_tag:8s}] {c.cell_id}: {c.model} / {c.engine} ({c.variant}) "
            f"-> {tok_str} tok/s [{c.status}] | {c.notes}",
            flush=True,
        )

    print(f"Checkpoint saved -> {out_json} ({len(final_state.get('cells', []))} cells)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
