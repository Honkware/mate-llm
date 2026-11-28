"""Tests for Frontier Showdown #2 quality evaluation, 4K offload depth, and merge separation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import time

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import bench_frontier_quality as bfq
from benchmarks import bench_qwen38_flash_next as bqfn
from benchmarks.frontier_showdown_protocol import (
    PROTOCOL_VERSION,
    BatchedCell,
    QualityCheck,
    ShowdownCell,
    build_default_lane_manifests,
    merge_lane_results,
    render_all_scoreboards,
    write_lane_checkpoint_atomic,
)


REQUIRED_QUALITY_KEYS = {
    "wikitext2_ppl",
    "ref_ppl",
    "delta_ppl",
    "kld_vs_ref",
    "top1_agreement",
    "windows_evaluated",
    "tokens_evaluated",
    "corpus_source",
    "variant",
    "model",
    "hw_tier",
}


def _slice_markdown_section(md: str, heading: str) -> str:
    idx = md.find(heading)
    assert idx != -1, f"missing heading: {heading!r}"
    level = heading.count("#", 0, heading.find(" "))
    rest = md[idx + len(heading) :]
    lines = rest.splitlines()
    out: list[str] = []
    for line in lines:
        if line.startswith("#"):
            hashes = len(line) - len(line.lstrip("#"))
            if hashes <= level and line[hashes : hashes + 1] == " ":
                break
        out.append(line)
    return "\n".join(out)


def test_quality_window_metrics_math_identity_and_perturbation() -> None:
    gen = torch.Generator().manual_seed(7)
    ref_logits = torch.randn((2, 16, 32), generator=gen, dtype=torch.float32)
    input_ids = torch.randint(0, 32, (2, 16), generator=gen, dtype=torch.long)

    same = bfq.compute_window_metrics_from_logits(ref_logits, ref_logits.clone(), input_ids)
    assert same["tokens"] == pytest.approx(30.0)
    assert same["kld_sum"] == pytest.approx(0.0, abs=1e-6)
    assert same["ref_nll_sum"] == pytest.approx(same["cand_nll_sum"], rel=1e-6)
    assert same["top1_matches"] == pytest.approx(30.0)

    noisy_logits = ref_logits + torch.randn_like(ref_logits) * 1.5
    diff = bfq.compute_window_metrics_from_logits(ref_logits, noisy_logits, input_ids)
    assert diff["kld_sum"] > 0.5
    assert diff["top1_matches"] < 30.0

    # Manual exact cross-check for a 1-window, 2-token, 3-class distribution.
    r_small = torch.tensor([[[1.0, 0.0, -1.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    c_small = torch.tensor([[[0.5, 0.5, -1.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    ids_small = torch.tensor([[0, 1]], dtype=torch.long)
    m_small = bfq.compute_window_metrics_from_logits(r_small, c_small, ids_small)

    p = torch.softmax(r_small[0, 0], dim=-1)
    q = torch.softmax(c_small[0, 0], dim=-1)
    expected_kl = float((p * (torch.log(p) - torch.log(q))).sum().item())
    expected_ref_nll = float(-torch.log(p[1]).item())
    expected_cand_nll = float(-torch.log(q[1]).item())
    assert m_small["kld_sum"] == pytest.approx(expected_kl, rel=1e-5)
    assert m_small["ref_nll_sum"] == pytest.approx(expected_ref_nll, rel=1e-5)
    assert m_small["cand_nll_sum"] == pytest.approx(expected_cand_nll, rel=1e-5)
    assert math.isfinite(math.exp(m_small["cand_nll_sum"]))


def test_corpus_loader_honest_fallback_and_local_file(tmp_path: Path) -> None:
    text, source = bfq.load_eval_corpus(offline=True, synthetic=True)
    assert len(text) >= 100000
    assert source == bfq.FALLBACK_CORPUS_SOURCE
    assert "wikitext" not in source.lower()

    local_corpus = tmp_path / "custom_eval.txt"
    local_corpus.write_text("Deterministic local evaluation text block.\n" * 200, encoding="ascii")
    text_local, source_local = bfq.load_eval_corpus(corpus_file=local_corpus, offline=True)
    assert "Deterministic local evaluation text block." in text_local
    assert source_local == "local_file:custom_eval.txt"

    tok = bfq._AsciiQualityTokenizer(vocab_size=64)
    ids = bfq.encode_corpus_tokens(tok, text)
    wins, wrapped = bfq.build_eval_windows(ids, num_windows=32, window_len=512)
    assert len(wins) == 32
    assert all(tuple(w.shape) == (1, 512) for w in wins)
    assert wrapped is False

    short_wins, short_wrapped = bfq.build_eval_windows(ids[:600], num_windows=4, window_len=256)
    assert len(short_wins) == 4
    assert short_wrapped is True


def test_quality_cli_inkling_synthetic_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "inkling_quality.json"
    t0 = time.perf_counter()
    rc = bfq.main(
        [
            "--target",
            "inkling",
            "--synthetic",
            "--num-windows",
            "32",
            "--window-len",
            "512",
            "--out-json",
            str(out_json),
        ]
    )
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert out_json.exists()
    raw_text = out_json.read_text(encoding="ascii")
    assert raw_text.isascii()

    payload = json.loads(raw_text)
    assert payload["target"] == "inkling"
    assert payload["model"] == "Inkling-2-Mini"
    assert payload["windows_evaluated"] == 32
    assert payload["tokens_evaluated"] == 32 * 511
    assert payload["corpus_source"] == bfq.FALLBACK_CORPUS_SOURCE
    assert "wikitext" not in payload["corpus_source"].lower()
    assert elapsed < 10.0

    results = payload["results"]
    variants = [r["variant"] for r in results]
    assert variants == ["CPTC-13GB", "CPTC-8.3GB", "L4-13GB", "L4-8.3GB"]

    by_var = {r["variant"]: r for r in results}
    for r in results:
        assert REQUIRED_QUALITY_KEYS.issubset(r.keys())
        assert r["model"] == "Inkling-2-Mini"
        assert r["ref_variant"] == "Native-NVFP4-MX8"
        assert r["windows_evaluated"] == 32
        assert r["tokens_evaluated"] == 32 * 511
        assert r["wikitext2_ppl"] > 1.0
        assert r["ref_ppl"] > 1.0
        assert r["delta_ppl"] == pytest.approx(r["wikitext2_ppl"] - r["ref_ppl"], abs=1e-5)
        assert r["kld_vs_ref"] >= 0.0
        assert 0.0 <= r["top1_agreement"] <= 1.0

    # Higher-bitrate 13GB variants must track Native-NVFP4-MX8 closer than 8.3GB variants.
    assert by_var["CPTC-13GB"]["kld_vs_ref"] < by_var["CPTC-8.3GB"]["kld_vs_ref"]
    assert by_var["CPTC-13GB"]["top1_agreement"] > by_var["CPTC-8.3GB"]["top1_agreement"]
    assert by_var["L4-13GB"]["kld_vs_ref"] < by_var["L4-8.3GB"]["kld_vs_ref"]
    assert by_var["L4-13GB"]["top1_agreement"] > by_var["L4-8.3GB"]["top1_agreement"]


def test_quality_cli_qwen38_27b_synthetic_end_to_end_and_custom_variants(tmp_path: Path) -> None:
    out_json = tmp_path / "qwen27b_quality.json"
    t0 = time.perf_counter()
    rc = bfq.main(
        [
            "--target",
            "qwen38_27b",
            "--synthetic",
            "--out-json",
            str(out_json),
        ]
    )
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 10.0

    payload = json.loads(out_json.read_text(encoding="ascii"))
    assert payload["model"] == "Qwen3.8-27B"
    assert [r["variant"] for r in payload["results"]] == ["CPTC-4b", "CPTC-3b", "CPTC-2b"]
    by_var = {r["variant"]: r for r in payload["results"]}
    for r in payload["results"]:
        assert REQUIRED_QUALITY_KEYS.issubset(r.keys())
        assert r["model"] == "Qwen3.8-27B"
        assert r["ref_variant"] == "BF16"
        assert r["windows_evaluated"] == 32
        assert r["tokens_evaluated"] == 32 * 511
        assert r["kld_vs_ref"] >= 0.0
        assert 0.0 <= r["top1_agreement"] <= 1.0

    assert by_var["CPTC-4b"]["kld_vs_ref"] < by_var["CPTC-2b"]["kld_vs_ref"]
    assert by_var["CPTC-4b"]["top1_agreement"] > by_var["CPTC-2b"]["top1_agreement"]

    # Single-variant configurable run also exposes top-level quality metrics directly.
    out_single = tmp_path / "qwen27b_4b.json"
    rc2 = bfq.main(
        [
            "--target",
            "qwen38_27b",
            "--variants",
            "cptc-4b",
            "--num-windows",
            "4",
            "--window-len",
            "64",
            "--synthetic",
            "--hw-tier",
            "runpod_5090",
            "--out-json",
            str(out_single),
        ]
    )
    assert rc2 == 0
    single_payload = json.loads(out_single.read_text(encoding="ascii"))
    assert REQUIRED_QUALITY_KEYS.issubset(single_payload.keys())
    assert single_payload["variant"] == "CPTC-4b"
    assert single_payload["hw_tier"] == "runpod_5090"
    assert single_payload["windows_evaluated"] == 4
    assert single_payload["tokens_evaluated"] == 4 * 63


def test_qwen38_flash_next_offload_depths_cli_and_manifest_compat(tmp_path: Path) -> None:
    default_args = bqfn.parse_args([])
    assert default_args.offload_depths == "128,4096"
    assert getattr(default_args, "_offload_depths_explicit", False) is False

    explicit_args = bqfn.parse_args(["--offload-depths", "128,4096"])
    assert explicit_args.offload_depths == "128,4096"
    assert getattr(explicit_args, "_offload_depths_explicit", False) is True

    assert bqfn._parse_offload_depths("128, 4096, 128") == (128, 4096)
    with pytest.raises(ValueError):
        bqfn._parse_offload_depths("0,128")
    with pytest.raises(ValueError):
        bqfn._parse_offload_depths("  ")

    # Standalone Section 3 generates both d=128 and d=4096 cells with unique cell IDs.
    standalone_single, _ = bqfn._build_standalone_cells(
        {"3"}, "offload_3tier", "mixed-45.45GB", "colab_l4"
    )
    depths = sorted({c.context_depth for c in standalone_single})
    assert depths == [128, 4096]
    assert len(standalone_single) == 4
    assert len({c.cell_id for c in standalone_single}) == 4

    # Manifest backward compatibility: mate_lane_l4_c only lists d=128.
    manifests = build_default_lane_manifests(tmp_path)
    l4_c = next(m for m in manifests if m.lane_id == "mate_lane_l4_c")
    mate_sec3 = [
        c for c in l4_c.cells if c.model == bqfn.MODEL_CANONICAL_NAME and c.engine == "MATE" and c.section == "3"
    ]
    assert all(c.context_depth == 128 for c in mate_sec3)

    # Without explicit --offload-depths, manifest cells stay untouched.
    kept_default = bqfn._expand_manifest_section3_cells(
        mate_sec3,
        (128, 4096),
        explicit_offload_depths=False,
        mode="offload_3tier",
        variant="mixed-45.45GB",
        protocol_hw_tier="colab_l4",
    )
    assert [c.cell_id for c in kept_default] == [c.cell_id for c in mate_sec3]
    assert {c.context_depth for c in kept_default} == {128}

    # With explicit --offload-depths 128,4096, d=128 cells are preserved and d=4096 cells are added cleanly.
    expanded = bqfn._expand_manifest_section3_cells(
        mate_sec3,
        (128, 4096),
        explicit_offload_depths=True,
        mode="offload_3tier",
        variant="mixed-45.45GB",
        protocol_hw_tier="colab_l4",
    )
    assert {c.context_depth for c in expanded} == {128, 4096}
    assert len(expanded) == 2 * len(mate_sec3)
    assert len({c.cell_id for c in expanded}) == len(expanded)

    # With explicit --offload-depths 4096, only d=4096 cells are emitted.
    only_4k = bqfn._expand_manifest_section3_cells(
        mate_sec3,
        (4096,),
        explicit_offload_depths=True,
        mode="offload_3tier",
        variant="mixed-45.45GB",
        protocol_hw_tier="colab_l4",
    )
    assert {c.context_depth for c in only_4k} == {4096}
    assert len(only_4k) == len(mate_sec3)


def test_qwen38_flash_next_section3_synthetic_runs_d128_and_d4096(tmp_path: Path) -> None:
    out_json = tmp_path / "flash_sec3_d128_d4096.json"
    rc = bqfn.main(
        [
            "--synthetic",
            "--mode",
            "offload_3tier",
            "--hw-tier",
            "cpu_smoke",
            "--sections",
            "3",
            "--offload-depths",
            "128,4096",
            "--warmup",
            "1",
            "--trials",
            "1",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    ckpt = json.loads(out_json.read_text(encoding="ascii"))
    cells = ckpt["cells"]
    assert len(cells) == 4
    depths = sorted({int(c["context_depth"]) for c in cells})
    assert depths == [128, 4096]

    slots_by_depth: dict[int, set[int]] = {128: set(), 4096: set()}
    for c in cells:
        assert c["section"] == "3"
        assert c["evidence_tag"] == "MEASURED"
        assert c["status"] == "ok"
        assert c["quality"]["psr_max_abs_diff"] == 0.0
        assert c["quality"]["lossless_verified"] is True
        assert c["decode_tok_s"] > 0.0
        assert c["telemetry"]["context_depth"] == c["context_depth"]
        slots = int(c["telemetry"]["hot_expert_vram_slots"])
        assert slots > 0
        slots_by_depth[int(c["context_depth"])].add(slots)

    # R4KV leaves hot-expert VRAM slot allocation intact at d=4096 vs d=128.
    assert slots_by_depth[4096] == slots_by_depth[128]


def test_merge_markdown_separates_deepseek_microbenchmarks_and_external_refs(tmp_path: Path) -> None:
    lane_path = tmp_path / "mixed_lane.json"

    measured_1a = ShowdownCell(
        cell_id="meas_1A_inkling_d128",
        section="1A",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="CPTC-13GB",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        decode_tok_s=318.4,
        peak_vram_gb=13.1,
    )
    measured_4a_cpu = ShowdownCell(
        cell_id="meas_4_inkling_cpu",
        section="4",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="mojo-cpu-cabi-m1",
        hw_tier="cpu_ddr5",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        decode_tok_s=24.6,
        notes="Same-machine full-model CPU DDR5 decode",
    )
    deepseek_micro = ShowdownCell(
        cell_id="meas_4_dsv41_mega_mhc",
        section="4",
        model="DeepSeek-V4.1-Flash",
        engine="MATE",
        variant="primitive-mega-mhc-sm120a",
        hw_tier="colab_g4_pro6000",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        decode_tok_s=910.0,
        notes="Primitive Mega-mHC kernel microbenchmark only",
    )
    cited_tag_cell = ShowdownCell(
        cell_id="ext_1A_q27b_cited",
        section="1A",
        model="Qwen3.8-27B",
        engine="ExLlamaV3",
        variant="exl3-3.0bpw-cited",
        hw_tier="runpod_5090",
        evidence_tag="CITED",
        status="ok",
        context_depth=128,
        decode_tok_s=95.2,
        notes="External author benchmark on separate 5090 host",
    )
    published_tag_cell = ShowdownCell(
        cell_id="ext_1A_inkling_published",
        section="1A",
        model="Inkling-2-Mini",
        engine="Strata",
        variant="SQ-10-published",
        hw_tier="runpod_5090",
        evidence_tag="PUBLISHED",
        status="ok",
        context_depth=128,
        decode_tok_s=252.0,
        notes="Published separate-host figure",
    )
    unverified_cited_cell = ShowdownCell(
        cell_id="ext_3_flashnext_unverified",
        section="3",
        model="Qwen3.8-Flash-Next",
        engine="ik_llama.cpp",
        variant="IQ3_S-unverified",
        hw_tier="runpod_5090",
        evidence_tag="UNVERIFIED_CITED",
        status="ok",
        context_depth=128,
        decode_tok_s=44.1,
        notes="Unverified community post",
    )
    status_cited_cell = ShowdownCell(
        cell_id="ext_1B_q27b_status_cited",
        section="1B",
        model="Qwen3.8-27B",
        engine="cinference",
        variant="native-dflash2",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="cited",
        context_depth=128,
        spec_method="DFlash2",
        spec_width=15,
        decode_tok_s=412.0,
        notes="Status explicitly marked cited",
    )
    measured_batched = BatchedCell(
        cell_id="meas_2_inkling_mate_b64",
        model="Inkling-2-Mini",
        engine="MATE",
        variant="CPTC-13GB-ForeSpark",
        hw_tier="runpod_5090",
        batch_size=64,
        context_len=8192,
        evidence_tag="MEASURED",
        status="ok",
        wall_clock_total_tok_s=4910.0,
        summed_stream_tok_s=6020.0,
    )
    cited_batched = BatchedCell(
        cell_id="ext_2_q27b_ciru_cited",
        model="Qwen3.8-27B",
        engine="CIRU-EXL3-SGLang",
        variant="EXL3-NVFP4KV-cited",
        hw_tier="runpod_5090",
        batch_size=8,
        context_len=1024,
        evidence_tag="CITED",
        status="cited",
        wall_clock_total_tok_s=830.0,
        notes="Separate-host cited batched figure",
    )

    write_lane_checkpoint_atomic(
        lane_path,
        {
            "protocol_version": PROTOCOL_VERSION,
            "cells": [
                measured_1a.to_dict(),
                measured_4a_cpu.to_dict(),
                deepseek_micro.to_dict(),
                cited_tag_cell.to_dict(),
                published_tag_cell.to_dict(),
                unverified_cited_cell.to_dict(),
                status_cited_cell.to_dict(),
            ],
            "batched_cells": [
                measured_batched.to_dict(),
                cited_batched.to_dict(),
            ],
        },
    )

    report = merge_lane_results([lane_path], include_published_refs=True)
    md = render_all_scoreboards(report)
    assert md.isascii()

    sec_1a_md = _slice_markdown_section(md, "## Section 1A:")
    sec_1b_md = _slice_markdown_section(md, "## Section 1B:")
    sec_2_md = _slice_markdown_section(md, "## Section 2:")
    sec_3_md = _slice_markdown_section(md, "## Section 3:")
    sec_4a_md = _slice_markdown_section(md, "### Section 4A:")
    sec_4b_md = _slice_markdown_section(md, "### Section 4B: Kernel Microbenchmarks (No Public Weights)")
    ext_md = _slice_markdown_section(md, "## Published External References (Separate Host)")
    quarantine_md = _slice_markdown_section(md, "## Quarantined / Disqualified Entries")

    # DeepSeek-V4.1-Flash MUST appear ONLY in Section 4B, NEVER mixed with full-model tables.
    assert "DeepSeek-V4.1-Flash" in sec_4b_md
    assert "primitive-mega-mhc-sm120a" in sec_4b_md
    for full_model_sec in (sec_1a_md, sec_1b_md, sec_2_md, sec_3_md, sec_4a_md):
        assert "DeepSeek-V4.1-Flash" not in full_model_sec

    # Same-machine measured full-model CPU row stays in Section 4A, not Section 4B.
    assert "mojo-cpu-cabi-m1" in sec_4a_md
    assert "mojo-cpu-cabi-m1" not in sec_4b_md

    # External and cited rows MUST appear ONLY in Published External References (Separate Host).
    for token in (
        "[PUBLISHED REF]",
        "[CITED]",
        "[PUBLISHED]",
        "[UNVERIFIED_CITED]",
        "exl3-3.0bpw-cited",
        "SQ-10-published",
        "IQ3_S-unverified",
        "native-dflash2",
        "EXL3-NVFP4KV-cited",
    ):
        assert token in ext_md
        for measured_sec in (sec_1a_md, sec_1b_md, sec_2_md, sec_3_md, sec_4a_md, sec_4b_md):
            assert token not in measured_sec

    # Same-machine measured rows stay in their measured sections, not in External References.
    assert "318.4" in sec_1a_md
    assert "4910.0" in sec_2_md and "6020.0" in sec_2_md
    assert "318.4" not in ext_md
    assert "4910.0" not in ext_md

    # Lossy published competitor remains quarantined.
    assert "Strata-HotRod" in quarantine_md
    assert "Strata-HotRod" not in ext_md


def test_all_gap1_gap3_files_strict_ascii_and_hygiene() -> None:
    owned_files = [
        REPO_ROOT / "benchmarks" / "bench_frontier_quality.py",
        REPO_ROOT / "benchmarks" / "bench_qwen38_flash_next.py",
        REPO_ROOT / "benchmarks" / "frontier_showdown_protocol.py",
        REPO_ROOT / "tests" / "test_frontier_quality_and_merge.py",
    ]
    step_comment_re = re.compile(r"#\s*Step\s+\d+", re.IGNORECASE)

    for fp in owned_files:
        text = fp.read_text(encoding="utf-8")
        assert text.isascii(), f"non-ASCII character found in {fp}"
        assert "\u2014" not in text, f"em dash found in {fp}"
        assert step_comment_re.search(text) is None, f"step comment found in {fp}"
