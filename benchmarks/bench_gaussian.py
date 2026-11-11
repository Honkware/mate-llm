"""Benchmark CPTC-TQIR against NF4, INT4, and scalar Lloyd-Max on i.i.d. N(0, 1) weights."""
from __future__ import annotations

import math
import time

import numpy as np

from loom.cptc import effective_bits_from_mse
from loom.quantize import CPTCTQIRCodec

# Exact 16-level bitsandbytes / Unsloth NormalFloat4 (NF4) codebook.
NF4_LEVELS = np.array(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
        0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1.0,
    ],
    dtype=np.float32,
)

LLOYD_MAX_2B = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
LLOYD_MAX_3B = np.array(
    [-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520],
    dtype=np.float32,
)
LLOYD_MAX_4B = np.array(
    [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
    ],
    dtype=np.float32,
)


def quantize_scalar_levels(x: np.ndarray, levels: np.ndarray, absmax_block: int | None = None) -> np.ndarray:
    if absmax_block is None:
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True))
        xn = x / np.maximum(rms, 1e-8)
        idx = np.argmin(np.abs(xn[..., None] - levels[None, None, :]), axis=-1)
        return levels[idx] * rms

    flat = x.reshape(-1, absmax_block)
    amax = np.max(np.abs(flat), axis=-1, keepdims=True)
    xn = flat / np.maximum(amax, 1e-8)
    idx = np.argmin(np.abs(xn[..., None] - levels[None, None, :]), axis=-1)
    return (levels[idx] * amax).reshape(x.shape)


def quantize_int4_rtn(x: np.ndarray, block: int = 64) -> np.ndarray:
    flat = x.reshape(-1, block)
    amax = np.max(np.abs(flat), axis=-1, keepdims=True)
    sc = np.maximum(amax / 7.0, 1e-8)
    q = np.clip(np.rint(flat / sc), -7, 7)
    return (q * sc).reshape(x.shape)


def report_row(label: str, bits: float, x: np.ndarray, rec: np.ndarray, elapsed_ms: float | None = None) -> None:
    mse = float(np.mean((x - rec) ** 2))
    var = float(np.var(x))
    eff = effective_bits_from_mse(mse, var)
    snr = 10.0 * math.log10(var / max(mse, 1e-12))
    t_str = f"{elapsed_ms:7.1f} ms" if elapsed_ms is not None else "       -"
    print(f"{label:28s} | {bits:4.2f} bpw | MSE={mse:.6f} | eff_bits={eff:.3f} | SNR={snr:5.2f} dB | {t_str}")


def main() -> None:
    rng = np.random.default_rng(2026)
    tiles = rng.standard_normal((64, 256)).astype(np.float32)

    print("Gaussian N(0, 1) quantization benchmark (64 tiles x 256 weights = 16,384 weights)")
    print("-" * 92)
    report_row("Scalar Lloyd-Max 2b", 2.0, tiles, quantize_scalar_levels(tiles, LLOYD_MAX_2B))
    report_row("Scalar Lloyd-Max 3b", 3.0, tiles, quantize_scalar_levels(tiles, LLOYD_MAX_3B))
    report_row("Scalar INT4 (blk=64)", 4.25, tiles, quantize_int4_rtn(tiles, block=64))
    report_row("Unsloth/bnb NF4 (blk=64)", 4.50, tiles, quantize_scalar_levels(tiles, NF4_LEVELS, absmax_block=64))
    report_row("Scalar Lloyd-Max 4b", 4.0, tiles, quantize_scalar_levels(tiles, LLOYD_MAX_4B))
    print("-" * 92)

    for bits in (2, 3, 4):
        for depth, beam in ((10, 0), (12, 0), (14, 512)):
            codec = CPTCTQIRCodec(bits=bits, trellis_depth=depth, beam_width=beam)
            t0 = time.perf_counter()
            packed, scales = codec.encode_tiles(tiles)
            ms = (time.perf_counter() - t0) * 1000.0
            rec = codec.decode_tiles(packed, scales)
            tag = f"CPTC-TQIR {bits}b L={depth}" + (f" b={beam}" if beam else "")
            eff_storage_bpw = bits + 32.0 / 256.0  # includes 1 float32 scale per 256-weight tile
            report_row(tag, eff_storage_bpw, tiles, rec, elapsed_ms=ms)


if __name__ == "__main__":
    main()
