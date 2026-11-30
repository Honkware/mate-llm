"""Sprint 3 U19 tests: GateRQ 1-bit HBM Engram ladder, SlackTier placement, and Mojo SIMD parity."""
from __future__ import annotations

import ctypes
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from mate.engram import (
    ENGRAM_FMT_BF16,
    ENGRAM_FMT_GATERQ1,
    ENGRAM_FMT_NGQ2,
    HY4_FLASH_ENGRAM_LAYER_IDS,
    EngramPrefetchEngine,
    GateRQHBMGateLadder,
    NGQ2Table,
    SlackTierPolicy,
    encode_gaterq1_rows,
    format_bits_per_param,
    format_row_stride,
    plan_slack_tier_placement,
    set_engram_lib,
)
from mate.stream_quant import (
    NGQ2SlabWriter,
    decode_ngq2_gaterq1_table,
    decode_ngq2_table,
    read_ngq2_index,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gaterq1_format_stride_and_bpp() -> None:
    assert ENGRAM_FMT_GATERQ1 == 6
    assert format_row_stride(ENGRAM_FMT_GATERQ1, 256, 256) == 34
    assert format_row_stride(ENGRAM_FMT_GATERQ1, 512, 256) == 68
    assert format_row_stride(ENGRAM_FMT_GATERQ1, 256, 128) == 36
    assert abs(format_bits_per_param(ENGRAM_FMT_GATERQ1, 256) - 1.0625) < 1e-9
    assert abs(format_bits_per_param(ENGRAM_FMT_GATERQ1, 128) - 1.125) < 1e-9

    with pytest.raises(ValueError):
        format_row_stride(ENGRAM_FMT_GATERQ1, 200, 256)
    with pytest.raises(ValueError):
        format_row_stride(ENGRAM_FMT_GATERQ1, 256, 64)


@pytest.mark.parametrize("tile_len", [128, 256])
def test_gaterq1_encode_decode_roundtrip_and_modes(tmp_path: Path, tile_len: int) -> None:
    rng = np.random.default_rng(1901 + tile_len)
    w = (rng.standard_normal((32, 256)) * 0.35).astype(np.float32)
    # Include an all-zero row to test zero-scale edge handling.
    w[0, :] = 0.0

    rows_u8, meta = encode_gaterq1_rows(w, tile_len=tile_len)
    assert meta["fmt"] == ENGRAM_FMT_GATERQ1
    assert meta["tile_len"] == tile_len
    assert rows_u8.shape == (32, format_row_stride(ENGRAM_FMT_GATERQ1, 256, tile_len))

    tbl = NGQ2Table.from_weights(w, fmt=ENGRAM_FMT_GATERQ1, tile_len=tile_len)
    assert tbl.fmt == ENGRAM_FMT_GATERQ1
    assert tbl.compression_ratio_vs_bf16 > 14.0

    idx = np.array([0, 3, 7, 15, 31], dtype=np.int64)
    dec_ram = tbl.gather_f32(idx)
    assert dec_ram.shape == (5, 256)
    assert np.all(dec_ram[0] == 0.0)
    assert not np.any(np.signbit(dec_ram[0]))

    # Cosine similarity of 1-bit sign quantization on Gaussian rows is ~sqrt(2/pi) ~= 0.798.
    cos = float(
        np.dot(w[idx[1:]].ravel(), dec_ram[1:].ravel())
        / (np.linalg.norm(w[idx[1:]].ravel()) * np.linalg.norm(dec_ram[1:].ravel()))
    )
    assert cos > 0.75

    # Save and re-open in ram, mmap, and pread modes with exact parity.
    path = tmp_path / f"gaterq1_{tile_len}.eng"
    tbl.save(path)
    for mode in ("ram", "mmap", "pread"):
        with NGQ2Table.open(path, mode=mode) as reopened:
            assert reopened.fmt == ENGRAM_FMT_GATERQ1
            dec_mode = reopened.gather_f32(idx)
            np.testing.assert_array_equal(dec_mode, dec_ram)
            dec_bf16 = reopened.gather_bf16(idx)
            assert dec_bf16.dtype == torch.bfloat16
            assert dec_bf16.shape == (5, 256)


def test_gaterq1_live_mojo_vs_numpy_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mojo_bin = REPO_ROOT / ".venv" / "bin" / "mojo"
    if not mojo_bin.exists():
        pytest.skip("Mojo compiler not available in .venv")

    shim_src = tmp_path / "engram_u19_shim.mojo"
    shim_so = tmp_path / "libengram_u19_shim.so"
    shim_src.write_text(
        "\n".join(
            [
                "from std.memory import Pointer",
                "from engram_cpu import engram_gather_decode_f32, engram_gather_decode_bf16",
                "",
                '@export("mate_engram_gather_decode_f32")',
                "def _exp_f32(",
                "    fmt: Int32, table_ptr: Int, fd: Int32, data_offset: Int64,",
                "    row_indices: Pointer[Int64, ImmutAnyOrigin], num_gather: Int32,",
                "    num_table_rows: Int64, row_dim: Int32, row_stride: Int64,",
                "    tile_len: Int32, trellis_depth: Int32, a0: Int32, a1: Int32,",
                "    lut: Pointer[Float32, ImmutAnyOrigin], out_f32: Pointer[Float32, MutAnyOrigin],",
                ') abi("C") -> Int32:',
                "    return engram_gather_decode_f32(",
                "        fmt, table_ptr, fd, data_offset, row_indices, num_gather,",
                "        num_table_rows, row_dim, row_stride, tile_len, trellis_depth,",
                "        a0, a1, lut, out_f32,",
                "    )",
                "",
                '@export("mate_engram_gather_decode_bf16")',
                "def _exp_bf16(",
                "    fmt: Int32, table_ptr: Int, fd: Int32, data_offset: Int64,",
                "    row_indices: Pointer[Int64, ImmutAnyOrigin], num_gather: Int32,",
                "    num_table_rows: Int64, row_dim: Int32, row_stride: Int64,",
                "    tile_len: Int32, trellis_depth: Int32, a0: Int32, a1: Int32,",
                "    lut: Pointer[Float32, ImmutAnyOrigin], out_bf16: Pointer[UInt16, MutAnyOrigin],",
                ') abi("C") -> Int32:',
                "    return engram_gather_decode_bf16(",
                "        fmt, table_ptr, fd, data_offset, row_indices, num_gather,",
                "        num_table_rows, row_dim, row_stride, tile_len, trellis_depth,",
                "        a0, a1, lut, out_bf16,",
                "    )",
                "",
            ]
        ),
        encoding="ascii",
    )

    proc = subprocess.run(
        [
            str(mojo_bin),
            "build",
            "--emit",
            "shared-lib",
            "-O3",
            "-I",
            str(REPO_ROOT / "mojo"),
            str(shim_src),
            "-o",
            str(shim_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Mojo shim build failed:\n{proc.stdout}\n{proc.stderr}"

    shim_lib = ctypes.CDLL(str(shim_so))
    rng = np.random.default_rng(1902)
    idx = np.array([0, 1, 4, 9, 15], dtype=np.int64)

    for tile_len in (128, 256):
        w = (rng.standard_normal((16, 256)) * 0.5).astype(np.float32)
        w[0, :] = 0.0
        tbl = NGQ2Table.from_weights(w, fmt=ENGRAM_FMT_GATERQ1, tile_len=tile_len)
        path = tmp_path / f"parity_{tile_len}.eng"
        tbl.save(path)

        # Pure NumPy reference (native ABI bypassed).
        with monkeypatch.context() as mp:
            mp.setattr("mate.engram._get_engram_lib", lambda: None)
            ref_f32 = tbl.gather_f32(idx)
            ref_bf16 = tbl.gather_bf16_u16(idx)

        # Live Mojo SIMD execution via newly compiled shim across ram, mmap, pread.
        set_engram_lib(shim_lib)
        try:
            for mode in ("ram", "mmap", "pread"):
                with NGQ2Table.open(path, mode=mode) as opened:
                    got_f32 = opened.gather_f32(idx)
                    got_bf16 = opened.gather_bf16_u16(idx)
                np.testing.assert_allclose(got_f32, ref_f32, rtol=0.0, atol=1e-6)
                np.testing.assert_array_equal(got_bf16, ref_bf16)
        finally:
            set_engram_lib(None)


def test_gaterq_hbm_gate_ladder_lossless_and_selective() -> None:
    torch.manual_seed(1903)
    dim = 256
    base_dir = torch.randn(dim, dtype=torch.float32)
    base_dir = base_dir / base_dir.norm()

    # Rows 0..3 strongly aligned with query, rows 4..7 strongly anti-aligned.
    weights = torch.empty((8, dim), dtype=torch.float32)
    for r in range(4):
        weights[r] = base_dir * (1.0 + 0.05 * r) + 0.05 * torch.randn(dim)
    for r in range(4, 8):
        weights[r] = -base_dir * (1.0 + 0.05 * (r - 4)) + 0.05 * torch.randn(dim)

    ladder = GateRQHBMGateLadder.from_weights(
        weights,
        refine_fmt=ENGRAM_FMT_NGQ2,
        tile_len=256,
        trellis_depth=8,
        gate_threshold=0.0,
    )
    assert ladder.gate_threshold == 0.0
    assert ladder.vram_reduction_vs_bf16 > 14.0

    row_ids = np.arange(8, dtype=np.int64)
    ref_full_f32 = torch.from_numpy(ladder.refine_table.gather_f32(row_ids))
    ref_full_bf16 = ladder.refine_table.gather_bf16(row_ids)

    # Default gate_threshold=0.0 is strictly lossless / bit-identical to refine_table.
    out_lossless_f32, info_f32 = ladder.gather_laddered(row_ids, query=base_dir, dtype=torch.float32)
    assert info_f32["lossless"] is True
    assert info_f32["refined_count"] == 8
    assert info_f32["skipped_count"] == 0
    assert torch.equal(out_lossless_f32, ref_full_f32)

    out_lossless_bf16, info_bf16 = ladder.gather_laddered(
        row_ids, query=base_dir, dtype=torch.bfloat16
    )
    assert info_bf16["lossless"] is True
    assert torch.equal(out_lossless_bf16, ref_full_bf16)

    # Selective refinement: aligned rows (> 0.55) refined from NGQ2, anti-aligned served from 1-bit.
    scores = ladder.score_gate_1b(row_ids, base_dir)
    assert scores.shape == (8,)
    assert torch.all(scores[:4] > 0.7)
    assert torch.all(scores[4:] < 0.3)

    out_sel, info_sel = ladder.gather_laddered(row_ids, query=base_dir, gate_threshold=0.55)
    assert info_sel["lossless"] is False
    assert info_sel["refined_count"] == 4
    assert info_sel["skipped_count"] == 4
    assert torch.equal(out_sel[:4], ref_full_f32[:4])
    gate_1b_rows = torch.from_numpy(ladder.gate_table_1b.gather_f32(row_ids[4:]))
    assert torch.equal(out_sel[4:], gate_1b_rows)

    # top_fraction=0.25 selects only top 2 rows.
    _, info_top = ladder.gather_laddered(row_ids, query=base_dir, top_fraction=0.25)
    assert info_top["refined_count"] == 2
    assert info_top["skipped_count"] == 6

    # Optional projection and RMSNorm weights in score_gate_1b.
    key_proj = torch.eye(dim, dtype=torch.float32)
    norm_w = torch.ones(dim, dtype=torch.float32)
    scores_proj = ladder.score_gate_1b(
        row_ids,
        base_dir,
        key_proj_weight=key_proj,
        norm_key_weight=norm_w,
        norm_query_weight=norm_w,
    )
    assert torch.allclose(scores_proj, scores, atol=1e-5)

    st = ladder.stats()
    assert st["total_queries"] == 4
    assert st["refined_rows"] == 8 + 8 + 4 + 2
    assert st["laddered_rows"] == 4 + 6


def test_slack_tier_placement_and_prefetch_engine() -> None:
    # Early tight-deadline L1 vs deep slack L14.
    plan_default = plan_slack_tier_placement((1, 3, 14))
    assert plan_default[1].tier == "dram_mmap"
    assert plan_default[1].open_mode == "ram"
    assert plan_default[1].use_cuda_side_stream is False
    assert plan_default[1].pin_dram is True

    assert plan_default[3].tier == "dram_mmap"
    assert plan_default[3].open_mode == "mmap"
    assert plan_default[3].use_cuda_side_stream is False

    assert plan_default[14].tier == "nvme_async"
    assert plan_default[14].open_mode == "pread"
    assert plan_default[14].use_cuda_side_stream is True
    assert plan_default[14].pin_dram is False

    # Hy4-Flash layers (1, 11, 21, 31) with prefer_gaterq1_for_tight=True.
    plan_hy4 = plan_slack_tier_placement(
        HY4_FLASH_ENGRAM_LAYER_IDS,
        prefer_gaterq1_for_tight=True,
    )
    assert plan_hy4[1].tier == "hbm_gaterq1"
    assert plan_hy4[1].use_gaterq_ladder is True
    assert plan_hy4[1].use_cuda_side_stream is False
    for deep_lid in (11, 21, 31):
        assert plan_hy4[deep_lid].tier == "nvme_async"
        assert plan_hy4[deep_lid].open_mode == "pread"
        assert plan_hy4[deep_lid].use_cuda_side_stream is True

    # Wire SlackTier + GateRQHBMGateLadder into EngramPrefetchEngine without altering lookups.
    torch.manual_seed(1904)
    w = torch.randn((64, 256), dtype=torch.float32) * 0.25
    ladder = GateRQHBMGateLadder.from_weights(w, refine_fmt=ENGRAM_FMT_BF16, tile_len=256)
    with EngramPrefetchEngine(
        ladder.refine_table,
        device="cpu",
        dtype=torch.float32,
        layer_idx=14,
        slack_tier=plan_default[14].tier,
        gate_ladder=ladder,
    ) as eng:
        tokens = [10, 20, 30, 40, 50]
        got = eng.lookup_for_tokens(tokens)
        ref = eng.lookup_uncached(tokens)
        assert torch.allclose(got, ref, atol=1e-6)
        st = eng.stats()
        assert st["slack_tier"] == "nvme_async"
        assert st["gaterq_enabled"] is True


def test_ngq2_slab_writer_backward_compat_and_gaterq1_side_table(tmp_path: Path) -> None:
    torch.manual_seed(1905)
    tbl_l1 = torch.randn((48, 300), dtype=torch.float32) * 0.2
    tbl_l14 = torch.randn((48, 300), dtype=torch.float32) * 0.2

    # 1. Default emit_gaterq_1b=False is bit-identical to baseline (no new kwargs).
    slab_base = tmp_path / "base.ngq2"
    w_base = NGQ2SlabWriter(slab_base, trellis_depth=8, encode_device="cpu")
    w_base.add_table("model.layers.1.engram.table.weight", tbl_l1)
    w_base.finalize()

    slab_default = tmp_path / "default.ngq2"
    w_def = NGQ2SlabWriter(
        slab_default,
        trellis_depth=8,
        encode_device="cpu",
        emit_gaterq_1b=False,
        slack_tier_policy=None,
    )
    w_def.add_table("model.layers.1.engram.table.weight", tbl_l1)
    w_def.finalize()
    assert slab_base.read_bytes() == slab_default.read_bytes()
    idx_def = read_ngq2_index(slab_default)
    assert "gaterq_1b_offset" not in idx_def["tables"][0]
    assert "slack_tier" not in idx_def["tables"][0]

    with pytest.raises(KeyError):
        decode_ngq2_gaterq1_table(slab_default, "model.layers.1.engram.table.weight")

    # 2. emit_gaterq_1b=True + SlackTierPolicy writes aligned side-tables and tier metadata.
    policy = SlackTierPolicy(prefer_gaterq1_for_tight=True)
    slab_g = tmp_path / "gaterq.ngq2"
    w_g = NGQ2SlabWriter(
        slab_g,
        trellis_depth=8,
        encode_device="cpu",
        emit_gaterq_1b=True,
        slack_tier_policy=policy,
    )
    e1 = w_g.add_table("model.layers.1.engram.table.weight", tbl_l1)
    e14 = w_g.add_table("model.layers.14.engram.table.weight", tbl_l14)
    w_g.finalize()

    assert e1.slack_tier == "hbm_gaterq1"
    assert e14.slack_tier == "nvme_async"
    assert e1.gaterq_1b_offset is not None and e1.gaterq_1b_offset % w_g.alignment == 0
    assert e14.gaterq_1b_offset is not None and e14.gaterq_1b_offset % w_g.alignment == 0

    idx_g = read_ngq2_index(slab_g)
    assert idx_g["tables"][0]["slack_tier"] == "hbm_gaterq1"
    assert idx_g["tables"][1]["slack_tier"] == "nvme_async"

    # NGQ2 primary decode remains intact.
    dec_ngq2 = decode_ngq2_table(slab_g, "model.layers.1.engram.table.weight")
    assert dec_ngq2.shape == tbl_l1.shape
    cos_ngq2 = float(
        torch.nn.functional.cosine_similarity(tbl_l1.reshape(1, -1), dec_ngq2.reshape(1, -1))
    )
    assert cos_ngq2 > 0.90

    # GateRQ 1-bit side-table decode matches standalone NGQ2Table(ENGRAM_FMT_GATERQ1).
    dec_g1_all = decode_ngq2_gaterq1_table(slab_g, "model.layers.1.engram.table.weight")
    assert dec_g1_all.shape == tbl_l1.shape
    dec_g1_sub = decode_ngq2_gaterq1_table(
        slab_g, "model.layers.14.engram.table.weight", row_indices=[0, 5, 17, 47]
    )
    assert dec_g1_sub.shape == (4, 300)

    padded_l14 = torch.nn.functional.pad(tbl_l14, (0, 512 - 300))
    ref_tbl = NGQ2Table.from_weights(padded_l14, fmt=ENGRAM_FMT_GATERQ1, tile_len=256)
    ref_sub = torch.from_numpy(ref_tbl.gather_f32([0, 5, 17, 47])[:, :300])
    assert torch.equal(dec_g1_sub, ref_sub)


def test_u19_source_and_hygiene_invariants() -> None:
    forbidden_word = re.compile(r"\b" + "pre" + "set" + r"s?\b", re.IGNORECASE)
    owned_files = [
        REPO_ROOT / "mate" / "engram.py",
        REPO_ROOT / "mate" / "stream_quant.py",
        REPO_ROOT / "mojo" / "engram_cpu.mojo",
        REPO_ROOT / "tests" / "test_v2_sprint3_u19_engram.py",
    ]
    for path in owned_files:
        raw = path.read_bytes()
        non_ascii = [b for b in raw if b >= 0x80]
        assert not non_ascii, f"Non-ASCII bytes found in {path}: {non_ascii[:8]}"
        text = raw.decode("ascii")
        assert not forbidden_word.search(text), f"Forbidden term found in {path}"

    mojo_src = (REPO_ROOT / "mojo" / "engram_cpu.mojo").read_text(encoding="ascii")
    assert "ENGRAM_FMT_GATERQ1: Int32 = 6" in mojo_src
    # Gen-1 Delta Guard: do not duplicate _io_uring_read_batch.
    assert mojo_src.count("def _io_uring_read_batch") == 1
