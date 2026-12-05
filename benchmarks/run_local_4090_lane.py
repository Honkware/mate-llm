#!/usr/bin/env python3
"""Run the local RTX 4090 lane and gate perf changes against noise.

Each cell runs under benchmarks/gpu_lock.py, one at a time, so other jobs on the
card wait instead of sharing it. llama-bench repeats each test in-process and
reports every sample, which feeds the before/after gate.

    MATE_QWEN4_35B_GGUF=... python benchmarks/run_local_4090_lane.py run --out-json lane.json \
        --llama-args "-fa 1 -ngl 99 --n-cpu-moe 20"
    python benchmarks/run_local_4090_lane.py compare --before old.json --after new.json
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (
    ShowdownCell,
    build_local_4090_lane,
    load_lane_checkpoint,
    record_cell_checkpoint,
)
from benchmarks.gpu_lock import gpu_lock
from benchmarks.run_5090_rival_burst import probe_gpu

GGUF_ENV = {"Qwen4-35B-A3B": "MATE_QWEN4_35B_GGUF"}
PREFILL_TOKENS = 512
DECODE_TOKENS = 128


def parse_llama_bench(stdout: str) -> dict[str, Any]:
    """Split llama-bench `-o json` records into prefill and decode sample lists."""
    out: dict[str, Any] = {"prefill_tok_s_trials": [], "decode_tok_s_trials": [], "build_commit": ""}
    for rec in json.loads(stdout):
        out["build_commit"] = rec.get("build_commit", out["build_commit"])
        if rec["n_gen"] > 0 and rec["n_prompt"] == 0:
            out["decode_tok_s_trials"] += [float(x) for x in rec["samples_ts"]]
        elif rec["n_prompt"] > 0 and rec["n_gen"] == 0:
            out["prefill_tok_s_trials"] += [float(x) for x in rec["samples_ts"]]
    return out


@lru_cache(maxsize=None)
def _u_null_counts(n: int, m: int) -> tuple[int, ...]:
    """counts[u] = number of rank arrangements giving Mann-Whitney U == u (no ties)."""
    if n == 0 or m == 0:
        return (1,)
    # Largest observation belongs to sample A (adds m to U) or to sample B.
    a = _u_null_counts(n - 1, m)
    b = _u_null_counts(n, m - 1)
    out = [0] * (n * m + 1)
    for u, c in enumerate(a):
        out[u + m] += c
    for u, c in enumerate(b):
        out[u] += c
    return tuple(out)


def mann_whitney_less(after: list[float], before: list[float]) -> float:
    """Exact one-sided p-value that `after` is stochastically smaller than `before`.

    Ties count 0.5 in U but use the tie-free null, which is slightly conservative;
    throughput samples are floats, so exact ties are rare.
    """
    n, m = len(after), len(before)
    u = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in after for b in before)
    counts = _u_null_counts(n, m)
    return sum(c for k, c in enumerate(counts) if k <= u) / sum(counts)


def compare_checkpoints(
    before: dict[str, Any],
    after: dict[str, Any],
    metric: str = "decode_tok_s",
    alpha: float = 0.05,
    min_effect: float = 0.02,
) -> list[dict[str, Any]]:
    """A cell regresses only if the drop is both significant and larger than min_effect."""
    key = f"{metric}_trials"
    old = {c["cell_id"]: c["telemetry"].get(key) for c in before["cells"] if c.get("telemetry", {}).get(key)}
    rows = []
    for cell in after["cells"]:
        new = cell.get("telemetry", {}).get(key)
        ref = old.get(cell["cell_id"])
        if not new or not ref:
            continue
        b_med, a_med = statistics.median(ref), statistics.median(new)
        delta = a_med / b_med - 1.0
        p_drop = mann_whitney_less(new, ref)
        p_gain = mann_whitney_less(ref, new)
        if delta < -min_effect and p_drop < alpha:
            verdict = "regression"
        elif delta > min_effect and p_gain < alpha:
            verdict = "improvement"
        else:
            verdict = "noise"
        rows.append(
            {
                "cell_id": cell["cell_id"],
                "before": round(b_med, 2),
                "after": round(a_med, 2),
                "delta_pct": round(100.0 * delta, 2),
                "p": round(min(p_drop, p_gain), 4),
                "verdict": verdict,
            }
        )
    return rows


def _run_llama_cell(cell: ShowdownCell, trials: int, extra_args: list[str]) -> ShowdownCell:
    exe = os.environ.get("MATE_RIVAL_LLAMA_BIN") or shutil.which("llama-bench")
    gguf = os.environ.get(GGUF_ENV.get(cell.model, ""), "")
    if not exe or not gguf or not Path(gguf).is_file():
        cell.notes = f"skipped: need llama-bench on PATH (or MATE_RIVAL_LLAMA_BIN) and {GGUF_ENV.get(cell.model)}"
        return cell
    cmd = [
        exe, "-m", gguf,
        "-p", str(PREFILL_TOKENS), "-n", str(DECODE_TOKENS), "-d", str(cell.context_depth),
        "-r", str(trials), "-o", "json", *extra_args,
    ]
    with gpu_lock(label=f"local_4090 {cell.cell_id}"):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        cell.status = "oom" if "out of memory" in proc.stderr.lower() else "failed_gate"
        cell.notes = proc.stderr.strip()[-300:]
        return cell
    res = parse_llama_bench(proc.stdout)
    cell.telemetry.update(res, cmd=cmd, gguf=Path(gguf).name)
    cell.decode_tok_s = statistics.median(res["decode_tok_s_trials"])
    cell.prefill_tok_s = statistics.median(res["prefill_tok_s_trials"])
    cell.evidence_tag = "MEASURED"
    cell.status = "ok"
    return cell


def run_lane(out_json: Path, cell_ids: set[str], llama_args: str) -> int:
    gpu = probe_gpu()
    if "4090" not in gpu["gpu_name"]:
        print(f"[4090-lane] refusing to run on {gpu['gpu_name']!r}", file=sys.stderr)
        return 2
    lane = build_local_4090_lane(out_json.parent)
    extra = shlex.split(llama_args)
    done = {c["cell_id"] for c in load_lane_checkpoint(out_json)["cells"] if c.get("evidence_tag") == "MEASURED"}
    for cell in lane.cells:
        if (cell_ids and cell.cell_id not in cell_ids) or cell.cell_id in done:
            continue
        cell.telemetry["gpu_probe"] = gpu
        if cell.engine == "llama.cpp":
            cell = _run_llama_cell(cell, lane.measured_trials, extra)
            time.sleep(lane.cooldown_s)
        else:
            cell.notes = f"no {cell.engine} runner for {cell.model} yet"
        record_cell_checkpoint(out_json, lane.lane_id, lane.hw_tier, cell)
        print(f"[4090-lane] {cell.cell_id} {cell.status} decode={cell.decode_tok_s} {cell.notes}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local RTX 4090 lane runner and before/after perf gate.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Measure lane cells under the GPU lock (resumes MEASURED cells)")
    p_run.add_argument("--out-json", required=True)
    p_run.add_argument("--cell", action="append", default=[], help="Only run this cell_id (repeatable)")
    p_run.add_argument("--llama-args", default="-fa 1 -ngl 99", help="Extra llama-bench flags, e.g. offload")
    p_cmp = sub.add_parser("compare", help="Exit 1 if any cell regressed beyond noise")
    p_cmp.add_argument("--before", required=True)
    p_cmp.add_argument("--after", required=True)
    p_cmp.add_argument("--metric", choices=("decode_tok_s", "prefill_tok_s"), default="decode_tok_s")
    args = parser.parse_args(argv)

    if args.cmd == "run":
        return run_lane(Path(args.out_json), set(args.cell), args.llama_args)

    rows = compare_checkpoints(load_lane_checkpoint(args.before), load_lane_checkpoint(args.after), args.metric)
    for r in rows:
        print(f"{r['verdict']:<11} {r['cell_id']:<48} {r['before']:>9} -> {r['after']:>9} "
              f"({r['delta_pct']:+.2f}%, p={r['p']})")
    return 1 if any(r["verdict"] == "regression" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
