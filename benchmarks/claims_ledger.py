#!/usr/bin/env python3
"""Posted performance claims and how they hold up when reproduced on our hardware.

benchmarks/claims.jsonl holds one claim per line, copied from the post with its
setup. A claim with a `cell_id` maps to a lane cell; `reconcile` fills in our
measured median for it from a lane checkpoint.

    python benchmarks/claims_ledger.py show --model Qwen4-35B-A3B
    python benchmarks/claims_ledger.py reconcile --checkpoint lane_4090.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER = REPO_ROOT / "benchmarks" / "claims.jsonl"

REQUIRED = ("id", "posted", "source", "author", "model", "engine", "quant", "hw", "metric", "value")
METRICS = ("decode_tok_s", "prefill_tok_s", "aggregate_decode_tok_s", "ttft_ms", "top1_agreement", "kld")


def load(path: Path = LEDGER) -> list[dict[str, Any]]:
    rows, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"{path.name}:{lineno} missing {missing}")
        if row["metric"] not in METRICS:
            raise ValueError(f"{path.name}:{lineno} unknown metric {row['metric']!r}")
        if row["id"] in seen:
            raise ValueError(f"{path.name}:{lineno} duplicate id {row['id']!r}")
        seen.add(row["id"])
        rows.append(row)
    return rows


def save(rows: list[dict[str, Any]], path: Path = LEDGER) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def reconcile(rows: list[dict[str, Any]], checkpoint: dict[str, Any], source: str) -> int:
    """Attach our measured median to every claim whose cell ran the same quant."""
    cells = {c["cell_id"]: c for c in checkpoint["cells"] if c.get("evidence_tag") == "MEASURED"}
    updated = 0
    for row in rows:
        cell = cells.get(row.get("cell_id") or "")
        if not cell or row["quant"].lower() not in cell["telemetry"].get("gguf", "").lower():
            continue
        trials = cell["telemetry"].get(f"{row['metric']}_trials")
        if not trials:
            continue
        row["reproduced"] = {
            "value": round(statistics.median(trials), 2),
            "trials": len(trials),
            "checkpoint": source,
            "build": cell["telemetry"].get("build_commit", ""),
        }
        updated += 1
    return updated


def render(rows: list[dict[str, Any]]) -> str:
    lines = [f"{'id':<30} {'author':<18} {'engine':<30} {'quant':<16} {'hw':<24} {'metric':<15} {'claimed':>9} {'ours':>9}"]
    for r in rows:
        ours = r.get("reproduced") or {}
        ratio = f" ({ours['value'] / r['value']:.2f}x)" if ours else ""
        lines.append(
            f"{r['id']:<30} {r['author']:<18} {r['engine']:<30} {r['quant']:<16} {r['hw']:<24} "
            f"{r['metric']:<15} {r['value']:>9} {ours.get('value', '-'):>9}{ratio}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Claims ledger: posted numbers vs our reproductions.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_show = sub.add_parser("show")
    p_show.add_argument("--model")
    p_show.add_argument("--hw")
    p_rec = sub.add_parser("reconcile")
    p_rec.add_argument("--checkpoint", required=True)
    args = parser.parse_args(argv)

    rows = load()
    if args.cmd == "show":
        picked = [r for r in rows if (not args.model or r["model"] == args.model) and (not args.hw or r["hw"] == args.hw)]
        sys.stdout.reconfigure(encoding="utf-8")
        print(render(picked))
        return 0

    ckpt = json.loads(Path(args.checkpoint).read_text(encoding="ascii"))
    n = reconcile(rows, ckpt, Path(args.checkpoint).name)
    save(rows)
    print(f"reconciled {n} claims from {args.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
