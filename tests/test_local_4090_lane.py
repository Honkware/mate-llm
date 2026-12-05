"""GPU lock exclusion, the exact Mann-Whitney gate, llama-bench parsing, and claim reconciliation."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import claims_ledger, gpu_lock
from benchmarks.frontier_showdown_protocol import build_local_4090_lane, check_rival_eligibility
from benchmarks.run_local_4090_lane import compare_checkpoints, mann_whitney_less, parse_llama_bench


@pytest.fixture
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_lock, "LOCK_DIR", tmp_path)
    return tmp_path


def test_gpu_lock_excludes_second_process_and_frees_on_exit(lock_dir) -> None:
    holder_src = textwrap.dedent(
        f"""
        import sys, time
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from benchmarks import gpu_lock
        gpu_lock.LOCK_DIR = __import__("pathlib").Path({str(lock_dir)!r})
        with gpu_lock.gpu_lock("qwen4 llama-bench d131072"):
            print("held", flush=True)
            sys.stdin.readline()
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", holder_src], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        assert gpu_lock.holder()["label"] == "qwen4 llama-bench d131072"
        with pytest.raises(gpu_lock.GpuBusy):
            with gpu_lock.gpu_lock("second job", timeout_s=0.3, poll_s=0.1):
                pass
    finally:
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    assert gpu_lock.holder() is None
    with gpu_lock.gpu_lock("second job", timeout_s=1.0):
        assert gpu_lock.holder()["pid"] is not None


def test_gpu_lock_released_when_holder_is_killed(lock_dir) -> None:
    holder_src = (
        f"import sys,time; sys.path.insert(0,{str(REPO_ROOT)!r}); from benchmarks import gpu_lock; "
        f"gpu_lock.LOCK_DIR=__import__('pathlib').Path({str(lock_dir)!r}); "
        "cm=gpu_lock.gpu_lock('crashy'); cm.__enter__(); print('held',flush=True); time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", holder_src], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    proc.kill()
    proc.wait(timeout=10)
    with gpu_lock.gpu_lock("after crash", timeout_s=2.0, poll_s=0.1):
        pass


def _brute_force_p(after: list[float], before: list[float]) -> float:
    """Permutation oracle: fraction of relabelings with U at most the observed U."""
    pooled = after + before

    def u_stat(a, b):
        return sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in a for y in b)

    obs = u_stat(after, before)
    idx = range(len(pooled))
    hits = total = 0
    for pick in combinations(idx, len(after)):
        a = [pooled[i] for i in pick]
        b = [pooled[i] for i in idx if i not in pick]
        hits += u_stat(a, b) <= obs
        total += 1
    return hits / total


@pytest.mark.parametrize(
    "after,before",
    [
        ([201.1, 199.8, 200.4, 202.0, 198.9], [205.3, 204.9, 206.1, 205.0, 204.2]),
        ([150.2, 162.5, 149.9, 158.3, 151.0], [155.1, 149.7, 160.2, 152.4, 157.8]),
        ([88.0, 91.5, 87.2], [86.1, 90.4, 89.9, 92.3, 85.0, 88.8]),
        ([250.4], [241.3, 242.3, 212.2]),
    ],
)
def test_mann_whitney_matches_permutation_oracle(after, before) -> None:
    assert mann_whitney_less(after, before) == pytest.approx(_brute_force_p(after, before), abs=1e-12)


def test_mann_whitney_floor_for_full_separation_of_five_by_five() -> None:
    assert mann_whitney_less([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(1 / 252)


LLAMA_BENCH_JSON = json.dumps(
    [
        {"build_commit": "59b716523", "n_prompt": 512, "n_gen": 0, "n_depth": 65536,
         "avg_ts": 7101.4, "samples_ts": [7090.2, 7101.4, 7112.6]},
        {"build_commit": "59b716523", "n_prompt": 0, "n_gen": 128, "n_depth": 65536,
         "avg_ts": 202.5, "samples_ts": [201.9, 202.5, 203.0]},
    ]
)


def test_parse_llama_bench_splits_prefill_and_decode_samples() -> None:
    res = parse_llama_bench(LLAMA_BENCH_JSON)
    assert res["prefill_tok_s_trials"] == [7090.2, 7101.4, 7112.6]
    assert res["decode_tok_s_trials"] == [201.9, 202.5, 203.0]
    assert res["build_commit"] == "59b716523"


def _ckpt(cell_id: str, trials: list[float], gguf: str = "Qwen4-35B-A3B-UD-IQ4_XS.gguf") -> dict:
    return {
        "cells": [
            {"cell_id": cell_id, "evidence_tag": "MEASURED",
             "telemetry": {"decode_tok_s_trials": trials, "gguf": gguf, "build_commit": "59b716523"}}
        ]
    }


def test_compare_flags_real_drop_and_ignores_jitter() -> None:
    cid = "l4090_1A_Qwen4-35B-A3B_llama.cpp_gguf_d65536"
    base = _ckpt(cid, [202.1, 202.6, 201.8, 203.0, 202.4])
    jitter = _ckpt(cid, [201.7, 203.1, 202.2, 201.9, 202.8])
    drop = _ckpt(cid, [190.4, 191.2, 189.8, 190.9, 191.5])
    assert compare_checkpoints(base, jitter)[0]["verdict"] == "noise"
    row = compare_checkpoints(base, drop)[0]
    assert row["verdict"] == "regression" and row["delta_pct"] < -5


def test_compare_needs_effect_size_not_just_significance() -> None:
    cid = "l4090_1A_Qwen4-35B-A3B_llama.cpp_gguf_d128"
    base = _ckpt(cid, [160.0, 160.1, 160.2, 160.3, 160.4])
    tiny_drop = _ckpt(cid, [159.0, 159.1, 159.2, 159.3, 159.4])  # separated but -0.6%
    assert compare_checkpoints(base, tiny_drop)[0]["verdict"] == "noise"


def test_local_lane_cells_are_eligible_and_cover_ledger_cell_ids() -> None:
    lane = build_local_4090_lane("lanes")
    ids = {c.cell_id for c in lane.cells}
    assert all(check_rival_eligibility(c.engine, c.section, c.model, c.hw_tier).eligible for c in lane.cells)
    linked = {r["cell_id"] for r in claims_ledger.load() if r.get("cell_id")}
    assert linked and linked <= ids


def test_reconcile_only_fills_claims_measured_with_the_same_quant() -> None:
    rows = [
        {"id": "adeism-llamacpp-iq4xs-64k", "quant": "UD-IQ4_XS", "metric": "decode_tok_s", "value": 202.5,
         "cell_id": "l4090_1A_Qwen4-35B-A3B_llama.cpp_gguf_d65536"},
        {"id": "cfg-llamacpp-q4km-64k", "quant": "Q4_K_M", "metric": "decode_tok_s", "value": 150.0,
         "cell_id": "l4090_1A_Qwen4-35B-A3B_llama.cpp_gguf_d65536"},
    ]
    ckpt = _ckpt("l4090_1A_Qwen4-35B-A3B_llama.cpp_gguf_d65536", [198.0, 199.5, 199.0])
    assert claims_ledger.reconcile(rows, ckpt, "lane.json") == 1
    assert rows[0]["reproduced"]["value"] == 199.0
    assert "reproduced" not in rows[1]


def test_ledger_rejects_duplicate_ids(tmp_path) -> None:
    row = {k: "x" for k in claims_ledger.REQUIRED} | {"metric": "decode_tok_s", "value": 1.0}
    path = tmp_path / "claims.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        claims_ledger.load(path)
