"""Sprint 3 U23 tests: native CPTC-TQIR CPU SIMD, 16-wide AVX-512 FWHT, and ARM NEON udot/sdot/tbl4."""
from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from mate._bridge import np_ptr
from mate.cptc import CPTCCodebook, make_codebook
from mate.quantize import CPTCTQIRCodec

REPO_ROOT = Path(__file__).resolve().parent.parent
MOJO_BIN = Path(shutil.which("mojo") or str(REPO_ROOT / ".venv/bin/mojo"))
MOJO_DIR = REPO_ROOT / "mojo"
ABI_MOJO = MOJO_DIR / "abi.mojo"

U23_OWNED_FILES = (
    REPO_ROOT / "mojo" / "hadamard.mojo",
    REPO_ROOT / "mojo" / "cptc_ih4_cpu.mojo",
    REPO_ROOT / "mojo" / "hrq_cpu.mojo",
    REPO_ROOT / "mojo" / "abi.mojo",
    REPO_ROOT / "tests" / "test_v2_sprint3_u23_cpu_simd.py",
)


def _py_read_bits_le(stream: np.ndarray, bit_pos: int, width: int) -> int:
    byte_idx = bit_pos >> 3
    bit_off = bit_pos & 7
    word = int(stream[byte_idx])
    if bit_off + width > 8:
        word |= int(stream[byte_idx + 1]) << 8
    if bit_off + width > 16:
        word |= int(stream[byte_idx + 2]) << 16
    return (word >> bit_off) & ((1 << width) - 1)


def _py_cptc_decode_tile_i8(
    packed: np.ndarray,
    lut_i8: np.ndarray,
    tile_len: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> np.ndarray:
    m_bits = trellis_depth - bits
    total_bits = tile_len * bits
    state = _py_read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    out = np.empty(tile_len, dtype=np.int8)
    mask = (1 << trellis_depth) - 1
    for t in range(tile_len):
        sym = _py_read_bits_le(packed, t * bits, bits)
        q = (state | (sym << m_bits)) & mask
        state = q >> bits
        x0 = ((a0 * q) & 0xFFFF) >> 10
        x1 = ((a1 * q) & 0xFFFF) >> 10
        idx = x0 + x1
        if idx >= 64:
            val = -int(lut_i8[126 - idx])
        else:
            val = int(lut_i8[idx])
        out[t] = np.int8(val)
    return out


def _sylvester_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(n))).astype(np.float32)


def _extract_ir_matching_functions(ir_text: str, substr: str) -> str:
    chunks: list[str] = []
    pos = 0
    while True:
        idx = ir_text.find("\ndefine ", pos)
        if idx == -1:
            break
        line_end = ir_text.find("\n", idx + 1)
        header = ir_text[idx:line_end]
        body_end = ir_text.find("\n}\n", line_end)
        if body_end == -1:
            break
        if substr in header:
            chunks.append(ir_text[idx : body_end + 3])
        pos = body_end + 3
    assert chunks, f"No LLVM IR function definitions matching {substr!r}"
    return "\n".join(chunks)


@pytest.fixture(scope="module")
def u23_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    out_dir = tmp_path_factory.mktemp("u23_shared_lib")
    so_path = out_dir / "libmate_u23_test.so"
    cmd = [
        str(MOJO_BIN),
        "build",
        "--emit",
        "shared-lib",
        "-O3",
        "-I",
        str(MOJO_DIR),
        str(ABI_MOJO),
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"mojo shared-lib build failed:\n{res.stderr}\n{res.stdout}"
    lib = ctypes.CDLL(str(so_path))

    lib.mate_fwht_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.mate_fwht_rows.restype = None

    lib.mate_cptc_decode_tiles_i8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.mate_cptc_decode_tiles_i8.restype = None

    lib.mate_cptc_tqir_decode_tile_i8_simd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.mate_cptc_tqir_decode_tile_i8_simd.restype = None

    lib.mate_cptc_tqir_gemv_simd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.mate_cptc_tqir_gemv_simd.restype = None
    return lib


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("trellis_depth", [8, 10, 12])
@pytest.mark.parametrize("tile_len", [64, 128, 256, 300])
def test_cptc_tqir_decode_tile_i8_simd_matches_reference(
    u23_lib: ctypes.CDLL,
    bits: int,
    trellis_depth: int,
    tile_len: int,
):
    rng = np.random.default_rng(1000 + bits * 100 + trellis_depth * 10 + tile_len)
    cb: CPTCCodebook = make_codebook(bits=bits, trellis_depth=trellis_depth)
    num_tiles = 4
    bytes_per_tile = (tile_len * bits + 7) >> 3
    packed = np.ascontiguousarray(
        rng.integers(0, 256, size=(num_tiles, bytes_per_tile), dtype=np.uint8)
    )
    lut_i8 = np.ascontiguousarray(cb.lut_i8, dtype=np.int8)

    out_simd = np.empty((num_tiles, tile_len), dtype=np.int8)
    out_ref = np.empty((num_tiles, tile_len), dtype=np.int8)

    u23_lib.mate_cptc_tqir_decode_tile_i8_simd(
        np_ptr(packed),
        np_ptr(lut_i8),
        np_ptr(out_simd),
        num_tiles,
        tile_len,
        bits,
        trellis_depth,
        cb.a0,
        cb.a1,
    )
    u23_lib.mate_cptc_decode_tiles_i8(
        np_ptr(packed),
        np_ptr(lut_i8),
        np_ptr(out_ref),
        num_tiles,
        tile_len,
        bits,
        trellis_depth,
        cb.a0,
        cb.a1,
    )
    assert np.array_equal(out_simd, out_ref)

    for t in range(num_tiles):
        py_ref = _py_cptc_decode_tile_i8(
            packed[t], lut_i8, tile_len, bits, trellis_depth, cb.a0, cb.a1
        )
        assert np.array_equal(out_simd[t], py_ref)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("trellis_depth", [8, 10, 12])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("out_n", [5, 16])
def test_cptc_tqir_gemv_simd_matches_reference(
    u23_lib: ctypes.CDLL,
    bits: int,
    trellis_depth: int,
    subspace_dim: int,
    out_n: int,
):
    rng = np.random.default_rng(2000 + bits * 100 + trellis_depth * 10 + subspace_dim + out_n)
    batch_m = 3
    in_k = 256
    tile_rows = 256 // subspace_dim
    n_groups = in_k // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows

    codec = CPTCTQIRCodec(bits=bits, trellis_depth=trellis_depth, quantize_lut_to_i8=True)
    cb = codec.codebook
    lut_i8 = np.ascontiguousarray(cb.lut_i8, dtype=np.int8)

    w_tiles = rng.standard_normal((n_blocks * n_groups, 256)).astype(np.float32)
    packed_w, tile_scales = codec.encode_tiles(w_tiles)
    packed_w = np.ascontiguousarray(packed_w, dtype=np.uint8)
    tile_scales = np.ascontiguousarray(tile_scales, dtype=np.float32)

    x_i8 = np.ascontiguousarray(rng.integers(-127, 128, size=(batch_m, in_k), dtype=np.int8))
    x_scales = np.ascontiguousarray(rng.uniform(0.01, 0.5, size=(batch_m,)).astype(np.float32))
    y_simd = np.full((batch_m, out_n), -999.0, dtype=np.float32)

    u23_lib.mate_cptc_tqir_gemv_simd(
        np_ptr(x_i8),
        np_ptr(x_scales),
        np_ptr(packed_w),
        np_ptr(tile_scales),
        np_ptr(lut_i8),
        ctypes.c_float(float(cb.i8_scale)),
        np_ptr(y_simd),
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        cb.a0,
        cb.a1,
        subspace_dim,
    )

    # Exact Python reference using decoded int8 tiles and int32 dot products.
    y_ref = np.zeros((batch_m, out_n), dtype=np.float32)
    for p in range(n_blocks):
        row_base = p * tile_rows
        valid_rows = min(tile_rows, out_n - row_base)
        for g in range(n_groups):
            tile_idx = p * n_groups + g
            w_dec = _py_cptc_decode_tile_i8(
                packed_w[tile_idx], lut_i8, 256, bits, trellis_depth, cb.a0, cb.a1
            ).reshape(tile_rows, subspace_dim)
            w_scale = np.float32(tile_scales[tile_idx]) * np.float32(cb.i8_scale)
            col_off = g * subspace_dim
            for m in range(batch_m):
                comb = w_scale * x_scales[m]
                xm = x_i8[m, col_off : col_off + subspace_dim].astype(np.int32)
                for rr in range(valid_rows):
                    dot = int(np.dot(w_dec[rr].astype(np.int32), xm))
                    y_ref[m, row_base + rr] = np.float32(
                        y_ref[m, row_base + rr] + np.float32(dot) * comb
                    )

    assert np.allclose(y_simd, y_ref, rtol=1e-5, atol=1e-4), (
        f"GEMV mismatch max_diff={float(np.max(np.abs(y_simd - y_ref)))}"
    )


@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 256])
def test_fwht_rows_matches_sylvester_and_is_self_inverse(
    u23_lib: ctypes.CDLL,
    block_size: int,
):
    rng = np.random.default_rng(3000 + block_size)
    rows = 6
    cols = block_size * 2
    x = np.ascontiguousarray(rng.standard_normal((rows, cols)).astype(np.float32))
    y = x.copy()
    u23_lib.mate_fwht_rows(np_ptr(y), rows, cols, block_size)

    h = _sylvester_hadamard(block_size)
    ref = np.empty_like(x)
    for b in range(0, cols, block_size):
        ref[:, b : b + block_size] = x[:, b : b + block_size] @ h.T

    assert np.allclose(y, ref, atol=1e-4)
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1), atol=1e-4)

    u23_lib.mate_fwht_rows(np_ptr(y), rows, cols, block_size)
    assert np.allclose(y, x, atol=1e-4)


def test_cross_compile_avx512_vbmi_vnni_llvm_ir(tmp_path: Path):
    ll_path = tmp_path / "abi_avx512.ll"
    cmd = [
        str(MOJO_BIN),
        "build",
        "--emit",
        "llvm",
        "-O3",
        "-I",
        str(MOJO_DIR),
        "--target-triple",
        "x86_64-unknown-linux-gnu",
        "--target-cpu",
        "sapphirerapids",
        "--target-features",
        "+avx512f,+avx512bw,+avx512vbmi,+avx512vnni",
        str(ABI_MOJO),
        "-o",
        str(ll_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"AVX-512 LLVM build failed:\n{res.stderr}\n{res.stdout}"
    ir_text = ll_path.read_text(encoding="utf-8", errors="ignore")

    dec_ir = _extract_ir_matching_functions(ir_text, "cptc_decode_tile_i8_simd")
    gemv_ir = _extract_ir_matching_functions(ir_text, "cptc_tqir_gemv_simd")
    fwht_ir = _extract_ir_matching_functions(ir_text, "fwht")

    assert "llvm.x86.avx512.permvar.qi.512" in dec_ir
    assert "llvm.x86.avx512.permvar.qi.512" in gemv_ir
    assert "llvm.x86.avx512.vpdpbusd.512" in gemv_ir
    assert "<16 x float>" in fwht_ir


def test_cross_compile_aarch64_neon_dotprod_llvm_ir(tmp_path: Path):
    ll_path = tmp_path / "abi_neon.ll"
    cmd = [
        str(MOJO_BIN),
        "build",
        "--emit",
        "llvm",
        "-O3",
        "-I",
        str(MOJO_DIR),
        "--target-triple",
        "aarch64-unknown-linux-gnu",
        "--target-cpu",
        "neoverse-n1",
        "--target-features",
        "+neon,+dotprod",
        str(ABI_MOJO),
        "-o",
        str(ll_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ARM64 NEON LLVM build failed:\n{res.stderr}\n{res.stdout}"
    ir_text = ll_path.read_text(encoding="utf-8", errors="ignore")

    dec_ir = _extract_ir_matching_functions(ir_text, "cptc_decode_tile_i8_simd")
    gemv_ir = _extract_ir_matching_functions(ir_text, "cptc_tqir_gemv_simd")

    assert "llvm.aarch64.neon.tbl4.v16i8" in dec_ir
    assert "llvm.aarch64.neon.tbl4.v16i8" in gemv_ir
    assert "llvm.aarch64.neon.sdot.v4i32.v16i8" in gemv_ir
    assert "llvm.aarch64.neon.tbl1.v16i8" in ir_text
    assert "llvm.aarch64.neon.udot.v4i32.v16i8" in ir_text


def test_u23_modified_files_strict_ascii_and_hygiene():
    forbidden = "pre" + "set"
    for path in U23_OWNED_FILES:
        raw = path.read_bytes()
        non_ascii = [(i, b) for i, b in enumerate(raw) if b >= 0x80]
        assert not non_ascii, f"Non-ASCII bytes in {path}: {non_ascii[:5]}"
        text = raw.decode("ascii")
        assert forbidden not in text.lower(), f"Forbidden token found in {path}"
