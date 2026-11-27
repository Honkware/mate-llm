"""Tests for NGQ2 2.10-bpp Engram/PLE codec, Mojo C-ABI kernels, LRU cache, and async prefetcher."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mate.engram import (
    ENGRAM_FMT_BF16,
    ENGRAM_FMT_NGQ2,
    ENGRAM_FMT_Q4_0,
    ENGRAM_FMT_Q5_K,
    ENGRAM_FMT_Q8_0,
    ENGRAM_HEADER_SIZE,
    EngramHotRowCache,
    EngramPrefetchEngine,
    NGQ2Table,
    default_ngq2_lut,
    format_bits_per_param,
    format_row_stride,
    hash_ngrams,
    set_engram_lib,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOJO_DIR = REPO_ROOT / "mojo"


def _find_mojo_bin() -> Path:
    venv_mojo = Path(sys.executable).parent / "mojo"
    if venv_mojo.is_file():
        return venv_mojo
    found = shutil.which("mojo")
    if found:
        return Path(found)
    pytest.skip("mojo compiler not found")


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=1, dtype=np.float64)
    den = np.linalg.norm(a.astype(np.float64), axis=1) * np.linalg.norm(b.astype(np.float64), axis=1)
    return num / np.maximum(den, 1e-12)


@pytest.fixture(scope="module")
def compiled_mojo_engram_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    mojo_bin = _find_mojo_bin()
    work = tmp_path_factory.mktemp("mojo_engram_abi")
    wrapper_src = work / "engram_abi_test.mojo"
    so_path = work / "libengram_test.so"
    wrapper_src.write_text(
        """from std.memory import Pointer
from engram_cpu import (
    engram_hash_ngrams,
    engram_encode_ngq2_rows,
    engram_gather_decode_f32,
    engram_gather_decode_bf16,
)

@export("mate_engram_hash_ngrams")
def mate_engram_hash_ngrams(
    tokens: Pointer[Int64, ImmutAnyOrigin],
    out_indices: Pointer[Int64, MutAnyOrigin],
    seq_len: Int64,
    query_start: Int64,
    min_order: Int32,
    max_order: Int32,
    num_heads: Int32,
    table_size: Int64,
    seed: UInt64,
    pad_token: Int64,
) abi("C") -> Int32:
    return engram_hash_ngrams(
        tokens, out_indices, seq_len, query_start,
        min_order, max_order, num_heads, table_size, seed, pad_token,
    )

@export("mate_engram_encode_ngq2_rows")
def mate_engram_encode_ngq2_rows(
    weights: Pointer[Float32, ImmutAnyOrigin],
    lut: Pointer[Float32, ImmutAnyOrigin],
    rows_out: Pointer[UInt8, MutAnyOrigin],
    num_rows: Int64,
    row_dim: Int32,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    beam_width: Int32,
) abi("C") -> Int32:
    return engram_encode_ngq2_rows(
        weights, lut, rows_out, num_rows, row_dim, tile_len, trellis_depth, a0, a1, beam_width,
    )

@export("mate_engram_gather_decode_f32")
def mate_engram_gather_decode_f32(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int32:
    return engram_gather_decode_f32(
        fmt, table_ptr, fd, data_offset, row_indices, num_gather, num_table_rows,
        row_dim, row_stride, tile_len, trellis_depth, a0, a1, lut, out_f32,
    )

@export("mate_engram_gather_decode_bf16")
def mate_engram_gather_decode_bf16(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_bf16: Pointer[UInt16, MutAnyOrigin],
) abi("C") -> Int32:
    return engram_gather_decode_bf16(
        fmt, table_ptr, fd, data_offset, row_indices, num_gather, num_table_rows,
        row_dim, row_stride, tile_len, trellis_depth, a0, a1, lut, out_bf16,
    )
""",
        encoding="ascii",
    )
    subprocess.run(
        [
            str(mojo_bin),
            "build",
            "--emit",
            "shared-lib",
            "-O3",
            "-I",
            str(MOJO_DIR),
            str(wrapper_src),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    ldd_out = subprocess.check_output(["ldd", str(so_path)], text=True)
    assert "libmax.so" not in ldd_out
    return ctypes.CDLL(str(so_path))


def test_mojo_engram_cpu_object_compile() -> None:
    mojo_bin = _find_mojo_bin()
    obj_path = Path("/tmp/test_engram.o")
    try:
        subprocess.run(
            [
                str(mojo_bin),
                "build",
                "--emit",
                "object",
                "-O3",
                "-I",
                str(MOJO_DIR),
                str(MOJO_DIR / "engram_cpu.mojo"),
                "-o",
                str(obj_path),
            ],
            check=True,
        )
        assert obj_path.is_file() and obj_path.stat().st_size > 0
    finally:
        if obj_path.exists():
            obj_path.unlink()


@pytest.mark.parametrize("tile_len", [256, 128])
def test_ngq2_compression_ratio_and_cosine_quality(tile_len: int) -> None:
    rng = np.random.default_rng(1234 + tile_len)
    num_rows = 32
    row_dim = 1024
    # Mix of standard Gaussian and scaled embedding rows.
    row_scales = rng.uniform(0.02, 0.5, size=(num_rows, 1)).astype(np.float32)
    weights = rng.standard_normal((num_rows, row_dim)).astype(np.float32) * row_scales

    table = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=tile_len, trellis_depth=12)
    assert table.bits_per_param <= 2.15
    assert table.compression_ratio_vs_bf16 >= 7.5
    assert np.isclose(table.bits_per_param, format_bits_per_param(ENGRAM_FMT_NGQ2, tile_len))

    idx = np.arange(num_rows, dtype=np.int64)
    dec_f32 = table.gather_f32(idx)
    dec_bf16 = table.gather_bf16(idx).float().numpy()

    cos_f32 = _cosine_rows(weights, dec_f32)
    cos_bf16 = _cosine_rows(weights, dec_bf16)
    assert float(cos_f32.mean()) > 0.96
    assert float(cos_f32.min()) > 0.955
    assert float(cos_bf16.mean()) > 0.96

    # Check 51.2B PLE and 63.5B Engram footprint projections stay within target bounds.
    ple_gb = 51.2e9 * table.bits_per_param / 8.0 / 1e9
    engram_gb = 63.5e9 * table.bits_per_param / 8.0 / 1e9
    assert 12.5 <= ple_gb <= 14.0
    assert 16.0 <= engram_gb <= 17.5


def test_ngram_hash_determinism_and_mojo_parity(compiled_mojo_engram_lib: ctypes.CDLL) -> None:
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, 151936, size=37, dtype=np.int64)

    for table_size in (1024, 1_000_003):
        set_engram_lib(None)
        ref_full = hash_ngrams(tokens, table_size=table_size, min_order=2, max_order=4, num_heads=4)
        ref_repeat = hash_ngrams(tokens, table_size=table_size, min_order=2, max_order=4, num_heads=4)
        np.testing.assert_array_equal(ref_full, ref_repeat)
        assert ref_full.shape == (37, 3, 4)
        assert int(ref_full.min()) >= 0
        assert int(ref_full.max()) < table_size

        # Sliding-window single-token decode hash must match prefill position identically.
        for pos in (0, 1, 2, 3, 15, 36):
            sub_start = max(0, pos - 3)
            window = tokens[sub_start : pos + 1]
            step_h = hash_ngrams(
                window,
                table_size=table_size,
                min_order=2,
                max_order=4,
                num_heads=4,
                query_start=len(window) - 1,
            )
            np.testing.assert_array_equal(step_h[0], ref_full[pos])

        # Exact parity between Mojo SIMD hash and NumPy fallback.
        try:
            set_engram_lib(compiled_mojo_engram_lib)
            mojo_full = hash_ngrams(tokens, table_size=table_size, min_order=2, max_order=4, num_heads=4)
            mojo_tail = hash_ngrams(
                tokens, table_size=table_size, min_order=2, max_order=4, num_heads=4, query_start=11
            )
        finally:
            set_engram_lib(None)

        np.testing.assert_array_equal(mojo_full, ref_full)
        np.testing.assert_array_equal(mojo_tail, ref_full[11:])


@pytest.mark.parametrize(
    "fmt",
    [ENGRAM_FMT_NGQ2, ENGRAM_FMT_Q8_0, ENGRAM_FMT_Q4_0, ENGRAM_FMT_Q5_K, ENGRAM_FMT_BF16],
)
def test_container_mmap_pread_and_mojo_parity(
    tmp_path: Path,
    fmt: int,
    compiled_mojo_engram_lib: ctypes.CDLL,
) -> None:
    rng = np.random.default_rng(100 + fmt)
    num_rows = 24
    row_dim = 512
    weights = rng.standard_normal((num_rows, row_dim)).astype(np.float32) * 0.25
    weights[0] = 0.0  # Verify zero-row edge case.

    set_engram_lib(None)
    tbl_ram = NGQ2Table.from_weights(weights, fmt=fmt, tile_len=256, trellis_depth=12)
    path = tmp_path / f"table_fmt_{fmt}.ngq2"
    tbl_ram.save(path)

    expected_stride = format_row_stride(fmt, row_dim, 256)
    assert path.stat().st_size == ENGRAM_HEADER_SIZE + num_rows * expected_stride

    # Test both single-row (pread) and multi-row (io_uring batch) gather sets.
    gather_sets = [
        np.array([0], dtype=np.int64),
        np.array([7, 0, 23, 5, 11, 7, 19, 2], dtype=np.int64),
    ]

    with NGQ2Table.open(path, mode="mmap") as tbl_mmap, NGQ2Table.open(path, mode="pread") as tbl_pread:
        assert tbl_mmap.data_offset == ENGRAM_HEADER_SIZE
        assert tbl_pread.data_offset == ENGRAM_HEADER_SIZE

        for idx in gather_sets:
            set_engram_lib(None)
            ref_f32 = tbl_ram.gather_f32(idx)
            ref_bf16 = tbl_ram.gather_bf16_u16(idx)
            mmap_f32 = tbl_mmap.gather_f32(idx)
            pread_f32 = tbl_pread.gather_f32(idx)
            np.testing.assert_array_equal(mmap_f32, ref_f32)
            np.testing.assert_array_equal(pread_f32, ref_f32)

            try:
                set_engram_lib(compiled_mojo_engram_lib)
                mojo_mmap_f32 = tbl_mmap.gather_f32(idx)
                mojo_mmap_bf16 = tbl_mmap.gather_bf16_u16(idx)
                mojo_pread_f32 = tbl_pread.gather_f32(idx)
                mojo_pread_bf16 = tbl_pread.gather_bf16_u16(idx)
            finally:
                set_engram_lib(None)

            np.testing.assert_allclose(mojo_mmap_f32, ref_f32, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(mojo_pread_f32, ref_f32, rtol=0.0, atol=1e-6)
            np.testing.assert_array_equal(mojo_mmap_bf16, ref_bf16)
            np.testing.assert_array_equal(mojo_pread_bf16, ref_bf16)

        if fmt in (ENGRAM_FMT_Q8_0, ENGRAM_FMT_Q5_K, ENGRAM_FMT_BF16):
            dec_all = tbl_mmap.gather_f32(np.arange(1, num_rows, dtype=np.int64))
            assert float(_cosine_rows(weights[1:], dec_all).mean()) > 0.995
        elif fmt == ENGRAM_FMT_Q4_0:
            dec_all = tbl_mmap.gather_f32(np.arange(1, num_rows, dtype=np.int64))
            assert float(_cosine_rows(weights[1:], dec_all).mean()) > 0.985


def test_mojo_ngq2_encoder_matches_python_encoder(compiled_mojo_engram_lib: ctypes.CDLL) -> None:
    rng = np.random.default_rng(77)
    weights = rng.standard_normal((12, 512)).astype(np.float32) * 0.3

    set_engram_lib(None)
    tbl_py = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=256, trellis_depth=12)
    dec_py = tbl_py.gather_f32(np.arange(12, dtype=np.int64))

    try:
        set_engram_lib(compiled_mojo_engram_lib)
        tbl_mojo = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=256, trellis_depth=12)
        dec_mojo = tbl_mojo.gather_f32(np.arange(12, dtype=np.int64))
    finally:
        set_engram_lib(None)

    assert tbl_py._data is not None and tbl_mojo._data is not None
    np.testing.assert_array_equal(tbl_mojo._data, tbl_py._data)
    np.testing.assert_array_equal(dec_mojo, dec_py)
    assert float(_cosine_rows(weights, dec_mojo).mean()) > 0.96


def test_hot_row_lru_cache_hit_rate_eviction_and_exact_parity() -> None:
    rng = np.random.default_rng(2026)
    num_rows = 256
    row_dim = 256
    weights = rng.standard_normal((num_rows, row_dim)).astype(np.float32)
    table = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=256, trellis_depth=12)

    # Hot working set (~72 rows) fits in 96-row LRU cache while cold bursts force evictions.
    with EngramPrefetchEngine(
        table,
        device="cpu",
        dtype=torch.bfloat16,
        cache_max_rows=96,
        min_order=2,
        max_order=4,
        num_heads=2,
        combine_mode="mean",
    ) as engine:
        hot_phrases = [
            [101, 202, 303, 404],
            [505, 606, 707, 808],
            [111, 222, 333, 444],
        ]
        stream: list[int] = []
        for step in range(80):
            if step % 16 == 15:
                stream.extend(rng.integers(1000, 9999, size=4).tolist())
            else:
                stream.extend(hot_phrases[step % len(hot_phrases)])

        for pos in range(len(stream)):
            sub = stream[max(0, pos - 3) : pos + 1]
            cached = engine.lookup_for_tokens(sub, query_start=len(sub) - 1)
            uncached = engine.lookup_uncached(sub, query_start=len(sub) - 1)
            diff = float((cached.float() - uncached.float()).abs().max().item())
            assert diff == 0.0

        st = engine.stats()
        assert st["cache_evictions"] > 0
        assert st["cache_hit_rate"] > 0.70
        assert st["cache_occupancy"] == 96


def test_double_buffered_async_prefetch_multi_step_decode(
    tmp_path: Path,
    compiled_mojo_engram_lib: ctypes.CDLL,
) -> None:
    rng = np.random.default_rng(999)
    num_rows = 128
    row_dim = 256
    weights = rng.standard_normal((num_rows, row_dim)).astype(np.float32) * 0.4
    tbl = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=256, trellis_depth=12)
    path = tmp_path / "decode_engram.ngq2"
    tbl.save(path)

    tokens = rng.integers(0, 50000, size=64, dtype=np.int64)
    # Include repeated subsequence to trigger both cache hits and LRU evictions.
    tokens[32:48] = tokens[8:24]

    try:
        set_engram_lib(compiled_mojo_engram_lib)
        with NGQ2Table.open(path, mode="mmap") as mmap_tbl, EngramPrefetchEngine(
            mmap_tbl,
            device="cpu",
            dtype=torch.bfloat16,
            cache_max_rows=20,  # Intentionally small to force frequent evictions + pin checks.
            min_order=2,
            max_order=4,
            num_heads=2,
            combine_mode="mean",
            ring_buffers=2,
        ) as engine:
            assert engine.stats()["backend"] == "mojo_c_abi"

            # Pipeline 2 prefetches in flight simultaneously (step t+1 prefetched before step t resolves).
            prev_handle = engine.prefetch_for_tokens(tokens[:1], query_start=0)
            for t in range(1, len(tokens)):
                window_next = tokens[max(0, t - 3) : t + 1]
                next_handle = engine.prefetch_for_tokens(window_next, query_start=len(window_next) - 1)

                emb_prev = engine.resolve_prefetch(prev_handle)
                window_prev = tokens[max(0, t - 4) : t]
                ref_prev = engine.lookup_uncached(window_prev, query_start=len(window_prev) - 1)
                assert emb_prev.dtype == torch.bfloat16
                assert emb_prev.shape == (1, row_dim)
                assert float((emb_prev.float() - ref_prev.float()).abs().max().item()) == 0.0

                prev_handle = next_handle

            emb_last = engine.resolve_prefetch(prev_handle)
            ref_last = engine.lookup_uncached(tokens[-4:], query_start=3)
            assert float((emb_last.float() - ref_last.float()).abs().max().item()) == 0.0
            assert engine.stats()["prefetches_launched"] == len(tokens)
            assert int(engine.cache.slot_pins.sum()) == 0
    finally:
        set_engram_lib(None)


def test_small_cache_overflow_batch_exact_parity() -> None:
    rng = np.random.default_rng(55)
    weights = rng.standard_normal((64, 256)).astype(np.float32)
    table = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=256, trellis_depth=12)

    # Cache holds only 4 rows while a prefill batch queries 16 positions * 6 heads (>4 unique rows).
    with EngramPrefetchEngine(
        table,
        device="cpu",
        dtype=torch.float32,
        cache_max_rows=4,
        min_order=2,
        max_order=4,
        num_heads=2,
        combine_mode="none",
    ) as engine:
        toks = np.arange(1, 17, dtype=np.int64)
        got = engine.lookup_for_tokens(toks, query_start=0)
        ref = engine.lookup_uncached(toks, query_start=0)
        assert got.shape == (16, 3, 2, 256)
        assert float((got - ref).abs().max().item()) == 0.0
        assert int(engine.cache.slot_pins.sum()) == 0
