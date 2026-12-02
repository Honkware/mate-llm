"""Unit tests for CPTC memoization, vectorized E2M5 encoding, optimal scale, and GPU depth guard."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch

from mate.cptc import (
    CPTCCodebook,
    decode_e2m5_unsigned,
    encode_e2m5_unsigned,
    make_codebook,
    triangular_gaussian_lut,
)
from mate.quantize import CPTCTQIRCodec, _get_cached_cptc_codec, quantize_matrix


def _scalar_encode_e2m5_ref(mag: np.ndarray) -> np.ndarray:
    out = np.zeros(mag.shape, dtype=np.uint8)
    flat_in = mag.reshape(-1)
    flat_out = out.reshape(-1)
    for i, val in enumerate(flat_in):
        v = float(val)
        if v <= 0.0:
            flat_out[i] = 0
            continue
        best_code = 0
        best_err = float("inf")
        for code in range(1, 256):
            exp = (code >> 5) & 0x3
            mant = code & 0x1F
            if exp == 0:
                dec = mant / 32.0
            else:
                dec = (1.0 + mant / 32.0) * (2.0 ** (exp - 1))
            err = abs(dec - v)
            if err < best_err:
                best_err = err
                best_code = code
        flat_out[i] = best_code
    return out


def test_encode_e2m5_vectorized_exact_parity():
    mags = np.concatenate(
        [
            -triangular_gaussian_lut(),
            np.array([-1.0, 0.0, 1e-4, 0.01, 0.015625, 0.03125, 1.0, 3.9, 7.875, 12.0, np.nan]),
        ]
    ).astype(np.float32)
    got = encode_e2m5_unsigned(mags)
    ref = _scalar_encode_e2m5_ref(mags)
    assert got.dtype == np.uint8
    assert np.array_equal(got, ref)
    assert np.array_equal(encode_e2m5_unsigned(np.zeros((0,), dtype=np.float32)), np.zeros((0,), dtype=np.uint8))


def test_make_codebook_memoized_immutable_and_fast():
    cb1 = make_codebook(bits=3, trellis_depth=10)
    cb2 = make_codebook(bits=3, trellis_depth=10)
    assert isinstance(cb1, CPTCCodebook)
    assert cb1 is cb2
    assert not cb1.lut_f32.flags.writeable
    assert not cb1.lut_i8.flags.writeable
    assert not cb1.lut_e2m5.flags.writeable

    t0 = time.perf_counter()
    for _ in range(73728):
        _ = make_codebook(bits=3, trellis_depth=10)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"73,728 memoized make_codebook calls took {elapsed:.3f}s"


def test_quantize_matrix_reuses_cached_codec_and_preserves_gpu_sv_cache():
    c1 = _get_cached_cptc_codec(bits=3, trellis_depth=10, beam_width=0, poly_alu=False)
    c2 = _get_cached_cptc_codec(bits=3, trellis_depth=10, beam_width=0, poly_alu=False)
    assert c1 is c2
    sentinel = torch.zeros((1024,), dtype=torch.float32)
    c1._gpu_sv_cache["sentinel:0"] = sentinel
    try:
        w = torch.randn(16, 128) * 0.05
        _ = quantize_matrix(w, bits=3, trellis_depth=10, mode="mse", seed=1, poly_alu=False)
        _ = quantize_matrix(w, bits=3, trellis_depth=10, mode="mse", seed=2, poly_alu=False)
        assert c2._gpu_sv_cache.get("sentinel:0") is sentinel
    finally:
        c1._gpu_sv_cache.pop("sentinel:0", None)


def test_can_use_gpu_op_allows_4b_l12_and_3b_l11_with_cuda_ext(monkeypatch):
    import mate.quantize as qmod

    monkeypatch.setattr(qmod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qmod.cuda_ext, "is_available", lambda: True)

    assert CPTCTQIRCodec(bits=4, trellis_depth=12).can_use_gpu_op()
    assert CPTCTQIRCodec(bits=3, trellis_depth=11).can_use_gpu_op()
    assert CPTCTQIRCodec(bits=2, trellis_depth=10).can_use_gpu_op()
    assert CPTCTQIRCodec(bits=1, trellis_depth=9).can_use_gpu_op()
    assert not CPTCTQIRCodec(bits=3, trellis_depth=12).can_use_gpu_op()
    assert not CPTCTQIRCodec(bits=2, trellis_depth=11).can_use_gpu_op()
    assert not CPTCTQIRCodec(bits=4, trellis_depth=13).can_use_gpu_op()


def test_cuda_cptc_encode_kernel_optimal_scale_and_depth_cap_in_source():
    cu_path = Path(__file__).resolve().parent.parent / "mate" / "csrc" / "mate_cuda_kernels.cu"
    src = cu_path.read_text(encoding="utf-8")
    assert "cptc_encode_tiles_kernel_impl" in src
    assert "trellis_depth >= bits && trellis_depth <= 12" in src
    assert "max_surv = (bits <= 4) ? 256 : 128" in src
    assert "n_surv <= max_surv" in src
    assert "dot_wu / dot_uu" in src
    assert "dot_uu > 1e-12f" in src
    assert "__shared__ float sh_sv[1024]" not in src


def test_closed_form_optimal_scale_beats_raw_rms_on_gaussian_tiles():
    rng = np.random.default_rng(123)
    tiles = rng.standard_normal((32, 256)).astype(np.float32)
    codec = CPTCTQIRCodec(bits=2, trellis_depth=10)
    packed, scales = codec.encode_tiles(tiles)
    dec = codec.decode_tiles(packed, scales)
    safe_s = np.where(np.abs(scales) > 1e-12, scales, 1.0).astype(np.float32)
    u = dec / safe_s[:, None]

    rms = np.sqrt(np.mean(tiles * tiles, axis=1))
    mse_rms = float(np.mean((tiles - u * rms[:, None]) ** 2))
    dot_wu = np.sum(tiles * u, axis=1)
    dot_uu = np.sum(u * u, axis=1)
    s_opt = np.where(dot_uu > 1e-12, dot_wu / np.maximum(dot_uu, 1e-12), rms)
    mse_opt = float(np.mean((tiles - u * s_opt[:, None]) ** 2))
    assert mse_opt < mse_rms
