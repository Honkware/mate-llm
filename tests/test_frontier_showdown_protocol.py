"""Unit tests for Frontier Showdown #2 benchmark protocol, dispatcher, and scoreboard compiler."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

# Allow importing benchmarks/frontier_showdown_protocol.py directly from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (
    COLAB_DOWNLOAD_POLL_INTERVAL_S,
    G4_503_BACKOFF_SCHEDULE_S,
    PROTOCOL_VERSION,
    SAFE_PEAK_DISK_GB,
    BatchedCell,
    ColabSwarmDispatcher,
    LaneManifest,
    QualityCheck,
    ShowdownCell,
    StreamTiming,
    build_default_lane_manifests,
    check_rival_eligibility,
    compute_dual_batched_metrics,
    generate_workload,
    load_lane_checkpoint,
    main,
    merge_lane_results,
    record_cell_checkpoint,
    render_all_scoreboards,
    write_lane_checkpoint_atomic,
)


def test_rival_eligibility_enforces_apples_to_apples_and_quarantine() -> None:
    # Single-stream-only bosses cannot compete in Section 2 batched tables.
    for engine, model in (
        ("ingine", "Inkling-2-Mini"),
        ("fngine", "Qwen3.8-Flash-Next"),
        ("cinference", "Qwen3.8-27B"),
        ("ik_llama.cpp", "Qwen3.8-Flash-Next"),
    ):
        dec = check_rival_eligibility(engine, "2", model, "runpod_5090", batch_size=64, context_len=1024)
        assert not dec.eligible
        assert not dec.quarantined
        assert dec.suggested_status == "unsupported_mode"

    # ingine-batch is eligible at B=64 ctx=640, but hits OOM ceiling at ctx=2048.
    ok_640 = check_rival_eligibility("ingine-batch", "2", "Inkling-2-Mini", "runpod_5090", batch_size=64, context_len=640)
    assert ok_640.eligible
    oom_2048 = check_rival_eligibility(
        "ingine-batch", "2", "Inkling-2-Mini", "runpod_5090", batch_size=64, context_len=2048
    )
    assert not oom_2048.eligible
    assert oom_2048.suggested_status == "oom"

    # Basalt refuses sm_89 L4 and caps Qwen3.8-27B batch at B=16.
    l4_basalt = check_rival_eligibility("Basalt", "1A", "Qwen3.8-27B", "colab_l4", batch_size=1)
    assert not l4_basalt.eligible
    assert l4_basalt.suggested_status == "unsupported_arch"

    b64_basalt = check_rival_eligibility("Basalt", "2", "Qwen3.8-27B", "runpod_5090", batch_size=64, context_len=8192)
    assert not b64_basalt.eligible
    assert b64_basalt.suggested_status == "row_cap_exceeded"

    # Lossy engines are strictly quarantined.
    hotrod = check_rival_eligibility("Strata-HotRod", "3", "Qwen3.8-Flash-Next", "runpod_5090", batch_size=1)
    assert not hotrod.eligible
    assert hotrod.quarantined
    assert hotrod.suggested_status == "quarantined_lossy"

    smalltide = check_rival_eligibility("SmallTide", "3", "Qwen3.8-Flash-Next", "runpod_5090", batch_size=1)
    assert not smalltide.eligible
    assert smalltide.quarantined


def test_dual_batched_metrics_math_exact() -> None:
    # Two staggered streams so wall-clock total tok/s differs clearly from summed stream tok/s.
    # Req 0: sent t=0.0, first tok t=0.1, last tok t=1.1, 101 tokens -> stream speed = 100 / 1.0 = 100 tok/s, TTFT=100ms, ITL=10ms
    # Req 1: sent t=0.5, first tok t=0.7, last tok t=2.7, 201 tokens -> stream speed = 200 / 2.0 = 100 tok/s, TTFT=200ms, ITL=10ms
    # Total tokens = 302 over wall-clock span 2.7 - 0.0 = 2.7 s -> 111.85185 tok/s wall-clock vs 200.0 tok/s summed.
    streams = [
        StreamTiming(request_id=0, t_sent_s=0.0, t_first_tok_s=0.1, t_last_tok_s=1.1, completion_tokens=101),
        StreamTiming(request_id=1, t_sent_s=0.5, t_first_tok_s=0.7, t_last_tok_s=2.7, completion_tokens=201),
    ]
    metrics = compute_dual_batched_metrics(streams)
    assert metrics["wall_clock_total_tok_s"] == pytest.approx(302.0 / 2.7, rel=1e-6)
    assert metrics["summed_stream_tok_s"] == pytest.approx(200.0, rel=1e-6)
    assert metrics["ttft_p50_ms"] == pytest.approx(150.0, rel=1e-6)
    assert metrics["ttft_p99_ms"] == pytest.approx(199.0, rel=1e-6)
    assert metrics["itl_p50_ms"] == pytest.approx(10.0, rel=1e-6)
    assert metrics["itl_p99_ms"] == pytest.approx(10.0, rel=1e-6)

    with pytest.raises(ValueError):
        compute_dual_batched_metrics([])
    with pytest.raises(ValueError):
        compute_dual_batched_metrics([StreamTiming(0, 0.0, 0.1, 0.2, 1)])


def test_deterministic_workload_generators() -> None:
    for kind in ("chat", "code", "agent", "batch64_640", "batch64_8k"):
        w1 = generate_workload(kind, seed=20261126)
        w2 = generate_workload(kind, seed=20261126)
        assert w1.prompt_digest == w2.prompt_digest
        assert len(w1.prompt_digest) == 16
        assert w1.prompts == w2.prompts
        assert all(p.isascii() for p in w1.prompts)

    w_b64_640 = generate_workload("batch64_640")
    assert w_b64_640.batch_size == 64
    assert w_b64_640.target_ctx == 640
    assert len(w_b64_640.prompts) == 64

    w_b64_8k = generate_workload("batch64_8k")
    assert w_b64_8k.batch_size == 64
    assert w_b64_8k.target_ctx == 8192
    assert len(w_b64_8k.prompts[0]) >= (8192 - 512) * 4

    w_agent_clamped = generate_workload("agent", target_ctx=50000)
    assert w_agent_clamped.target_ctx == 39000

    with pytest.raises(ValueError):
        generate_workload("nonexistent_workload")


def test_default_lane_dag_disjoint_and_disk_safe(tmp_path: Path) -> None:
    manifests = build_default_lane_manifests(tmp_path)
    lane_ids = [m.lane_id for m in manifests]
    assert len(manifests) == 9
    assert sorted(lane_ids) == sorted(
        [
            "mate_lane_l4_a",
            "mate_lane_l4_b",
            "mate_lane_l4_c",
            "mate_lane_l4_d",
            "mate_lane_g4_a",
            "mate_lane_g4_b",
            "mate_lane_g4_c",
            "mate_lane_g4_d",
            "mate_lane_5090_burst",
        ]
    )

    dispatcher = ColabSwarmDispatcher(tmp_path)
    emitted = dispatcher.emit_manifests(manifests)
    assert len(emitted) == 9

    for m, path in zip(manifests, emitted):
        assert path.exists()
        reloaded = LaneManifest.from_dict(json.loads(path.read_text(encoding="ascii")))
        assert reloaded.lane_id == m.lane_id
        assert len(reloaded.cells) == len(m.cells)
        assert len(reloaded.batched_cells) == len(m.batched_cells)
        if m.hw_tier in ("colab_l4", "colab_g4_pro6000"):
            assert m.peak_single_model_cache_gb() <= SAFE_PEAK_DISK_GB
        if m.hw_tier == "colab_g4_pro6000":
            assert m.retry_on_503 is True
            assert m.poll_interval_s == COLAB_DOWNLOAD_POLL_INTERVAL_S

    # Verify RunPod 5090 single-burst stages evict HF cache between models.
    burst = next(m for m in manifests if m.lane_id == "mate_lane_5090_burst")
    plan = dispatcher.build_hf_cache_eviction_plan(burst)
    assert [s["model"] for s in plan] == ["Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next"]
    assert plan[0]["evict_hf_cache_after_stage"] is True
    assert plan[1]["evict_hf_cache_after_stage"] is True
    assert plan[2]["evict_hf_cache_after_stage"] is False

    # Verify G4 503 backoff schedule and HTTP colab download polling command.
    assert [dispatcher.next_503_backoff_seconds(i) for i in range(len(G4_503_BACKOFF_SCHEDULE_S))] == list(
        G4_503_BACKOFF_SCHEDULE_S
    )
    assert dispatcher.next_503_backoff_seconds(99) == G4_503_BACKOFF_SCHEDULE_S[-1]
    poll_cmd = dispatcher.build_poll_command("g4_a", "/content/g4_a.log", "/content/g4_a.json")
    assert poll_cmd[1:4] == ["download", "-s", "g4_a"]


def test_atomic_checkpoint_and_resume_filtering(tmp_path: Path) -> None:
    manifests = build_default_lane_manifests(tmp_path)
    lane = next(m for m in manifests if m.lane_id == "mate_lane_l4_b")
    dispatcher = ColabSwarmDispatcher(tmp_path)

    rem_s0, rem_b0 = dispatcher.remaining_cells(lane)
    assert len(rem_s0) == len(lane.cells)
    assert len(rem_b0) == len(lane.batched_cells)

    done_cell = ShowdownCell.from_dict(lane.cells[0].to_dict())
    done_cell.evidence_tag = "MEASURED"
    done_cell.status = "ok"
    done_cell.decode_tok_s = 123.4
    record_cell_checkpoint(lane.checkpoint_path, lane.lane_id, lane.hw_tier, done_cell)

    # Re-recording updates in place without duplicating entries.
    done_cell.decode_tok_s = 125.0
    record_cell_checkpoint(lane.checkpoint_path, lane.lane_id, lane.hw_tier, done_cell)
    ckpt = load_lane_checkpoint(lane.checkpoint_path)
    assert len(ckpt["cells"]) == 1
    assert ckpt["cells"][0]["decode_tok_s"] == 125.0

    rem_s1, rem_b1 = dispatcher.remaining_cells(lane)
    assert len(rem_s1) == len(lane.cells) - 1
    assert len(rem_b1) == len(lane.batched_cells)
    assert all(c.cell_id != done_cell.cell_id for c in rem_s1)


def test_merge_gates_quarantine_and_scoreboard_zero_fabrication(tmp_path: Path) -> None:
    lane_file_1 = tmp_path / "lane_1_results.json"
    lane_file_2 = tmp_path / "lane_2_results.json"

    good_1b_t0 = ShowdownCell(
        cell_id="m_1B_inkling_t0",
        section="1B",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="CPTC-13GB",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        temperature=0.0,
        workload="chat",
        spec_method="DFlash2+Suffix",
        spec_width=6,
        acceptance_len=4.4,
        decode_tok_s=612.5,
        peak_vram_gb=13.2,
        quality=QualityCheck(greedy_token_match_rate=1.0, greedy_tokens_checked=256, lossless_verified=True),
    )
    bad_1b_greedy = ShowdownCell(
        cell_id="m_1B_inkling_bad_greedy",
        section="1B",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="broken-draft",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        temperature=0.0,
        workload="chat",
        spec_method="DFlash2",
        spec_width=6,
        decode_tok_s=700.0,
        quality=QualityCheck(greedy_token_match_rate=0.98, greedy_tokens_checked=256, lossless_verified=True),
    )
    bad_1b_t1 = ShowdownCell(
        cell_id="m_1B_inkling_bad_t1",
        section="1B",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="biased-sampler",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        temperature=1.0,
        workload="chat",
        spec_method="DFlash2",
        spec_width=6,
        decode_tok_s=680.0,
        quality=QualityCheck(t1_ks_pvalue=0.01, t1_samples=2000, lossless_verified=True),
    )
    bad_sec3_psr = ShowdownCell(
        cell_id="m_3_flashnext_nonzero_psr",
        section="3",
        model="Qwen3.8-Flash-Next",
        engine="MATE",
        variant="offload-bad-psr",
        hw_tier="colab_l4",
        evidence_tag="MEASURED",
        status="ok",
        decode_tok_s=71.0,
        quality=QualityCheck(psr_max_abs_diff=1e-5, lossless_verified=True),
    )
    good_sec3_psr = ShowdownCell(
        cell_id="m_3_flashnext_exact_psr",
        section="3",
        model="Qwen3.8-Flash-Next",
        engine="MATE",
        variant="mixed-45.45GB",
        hw_tier="colab_l4",
        evidence_tag="MEASURED",
        status="ok",
        decode_tok_s=68.4,
        peak_vram_gb=15.5,
        host_ram_gb=37.4,
        nvme_gb=4.34,
        ssd_read_mb_per_tok=1.8,
        quality=QualityCheck(psr_max_abs_diff=0.0, lossless_verified=True),
    )
    pending_1a = ShowdownCell(
        cell_id="m_1A_hy4_pending",
        section="1A",
        model="Hy4-Flash",
        engine="MATE",
        variant="cptc-3b-resident",
        hw_tier="colab_g4_pro6000",
        evidence_tag="PENDING",
        status="pending",
        context_depth=4096,
    )
    good_batched = BatchedCell(
        cell_id="m_2_inkling_mate_b64_8k",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="CPTC-13GB-ForeSpark",
        hw_tier="runpod_5090",
        batch_size=64,
        context_len=8192,
        evidence_tag="MEASURED",
        status="ok",
        temperature=0.0,
        workload="batch64_8k",
        spec_method="DFlash2+Suffix",
        spec_width=4,
        wall_clock_total_tok_s=4850.0,
        summed_stream_tok_s=5920.0,
        ttft_p50_ms=42.0,
        ttft_p99_ms=95.0,
        itl_p50_ms=10.4,
        itl_p99_ms=14.8,
        peak_vram_gb=22.4,
        max_ctx_at_b64=16384,
    )
    bad_batched_missing_summed = BatchedCell(
        cell_id="m_2_inkling_missing_dual",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="incomplete-metrics",
        hw_tier="runpod_5090",
        batch_size=64,
        context_len=640,
        evidence_tag="MEASURED",
        status="ok",
        wall_clock_total_tok_s=4500.0,
        summed_stream_tok_s=None,
    )
    invalid_b1_in_sec2 = BatchedCell(
        cell_id="m_2_ingine_illegal",
        model="Inkling-2-Mini",
        engine="ingine",
        variant="native",
        hw_tier="runpod_5090",
        batch_size=64,
        context_len=640,
        evidence_tag="MEASURED",
        status="ok",
        wall_clock_total_tok_s=100.0,
        summed_stream_tok_s=100.0,
    )

    write_lane_checkpoint_atomic(
        lane_file_1,
        {
            "protocol_version": PROTOCOL_VERSION,
            "cells": [good_1b_t0.to_dict(), bad_1b_greedy.to_dict(), bad_1b_t1.to_dict(), pending_1a.to_dict()],
            "batched_cells": [good_batched.to_dict(), bad_batched_missing_summed.to_dict()],
        },
    )
    write_lane_checkpoint_atomic(
        lane_file_2,
        {
            "protocol_version": PROTOCOL_VERSION,
            "cells": [bad_sec3_psr.to_dict(), good_sec3_psr.to_dict()],
            "batched_cells": [invalid_b1_in_sec2.to_dict()],
        },
    )

    report = merge_lane_results([lane_file_1, lane_file_2], include_published_refs=True)

    single_ids = {c.cell_id for c in report.single_cells}
    q_single_ids = {c.cell_id for c in report.quarantined_single}
    batched_ids = {b.cell_id for b in report.batched_cells}
    q_batched_ids = {b.cell_id for b in report.quarantined_batched}

    assert "m_1B_inkling_t0" in single_ids
    assert "m_3_flashnext_exact_psr" in single_ids
    assert "m_1A_hy4_pending" in single_ids
    assert "m_2_inkling_mate_b64_8k" in batched_ids

    # Gate failures and lossy refs must be quarantined, never in clean tables.
    assert "m_1B_inkling_bad_greedy" in q_single_ids
    assert "m_1B_inkling_bad_t1" in q_single_ids
    assert "m_3_flashnext_nonzero_psr" in q_single_ids
    assert "ref_3_flashnext_strata_hotrod_quarantine" in q_single_ids
    assert "ref_3_flashnext_strata_hotrod_quarantine" not in single_ids
    assert "m_2_inkling_missing_dual" in q_batched_ids
    assert "m_2_ingine_illegal" not in batched_ids
    assert any("m_2_ingine_illegal" in w for w in report.warnings)

    md = render_all_scoreboards(report)
    assert md.isascii()
    assert "## Section 1A:" in md
    assert "## Section 1B:" in md
    assert "## Section 2:" in md
    assert "## Section 3:" in md
    assert "## Section 4:" in md
    assert "## Quarantined / Disqualified Entries" in md
    assert "[PUBLISHED REF]" in md
    assert "[MEASURED]" in md
    assert "pending" in md
    assert "0.000e+00" in md
    assert "4850.0" in md and "5920.0" in md


def test_cli_plan_lanes_and_merge_end_to_end(tmp_path: Path) -> None:
    lanes_dir = tmp_path / "lanes"
    rc_plan = main(["plan-lanes", "--out-dir", str(lanes_dir)])
    assert rc_plan == 0
    assert (lanes_dir / "mate_lane_l4_a.json").exists()
    assert (lanes_dir / "mate_lane_g4_a.json").exists()
    assert (lanes_dir / "mate_lane_5090_burst.json").exists()

    out_json = tmp_path / "merged.json"
    out_md = tmp_path / "scoreboards.md"
    rc_merge = main(
        [
            "merge",
            "--inputs",
            str(lanes_dir / "mate_lane_l4_a.json"),
            str(lanes_dir / "mate_lane_5090_burst.json"),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc_merge == 0
    assert out_json.exists()
    assert out_md.exists()
    md_text = out_md.read_text(encoding="ascii")
    assert md_text.isascii()
    assert "pending" in md_text
    assert "[PUBLISHED REF]" in md_text


def test_protocol_files_strict_ascii_and_hygiene() -> None:
    target_files = [
        REPO_ROOT / "benchmarks" / "frontier_showdown_protocol.py",
        REPO_ROOT / "tests" / "test_frontier_showdown_protocol.py",
    ]
    forbidden = "pre" + "set"
    for fp in target_files:
        text = fp.read_text(encoding="utf-8")
        assert text.isascii(), f"non-ASCII character found in {fp}"
        assert "\u2014" not in text, f"em dash found in {fp}"
        assert forbidden not in text.lower(), f"forbidden token found in {fp}"
