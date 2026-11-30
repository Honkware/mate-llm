"""CPTC codebook calibration, triangular companding tables, and E2M5/INT8 packing."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

# Calibrated odd 16-bit CPTC multipliers (L=16) matching the triangular index law
# symmetrically across L=10..16. Lower depths shift left by (16 - L).
DEFAULT_A0 = 0xD8B5
DEFAULT_A1 = 0xD3BD

TAP_BITS = 6
HALF_TABLE_LEN = 1 << TAP_BITS       # 64 entries (64 bytes in E2M5 or INT8)
FULL_TABLE_LEN = (1 << (TAP_BITS + 1)) - 1  # 127 symmetric entries

_E2M5_CODES_1_255 = np.arange(1, 256, dtype=np.int32)
_E2M5_EXP_1_255 = (_E2M5_CODES_1_255 >> 5) & 0x3
_E2M5_MANT_1_255 = _E2M5_CODES_1_255 & 0x1F
_E2M5_DEC_1_255 = np.where(
    _E2M5_EXP_1_255 == 0,
    _E2M5_MANT_1_255 / 32.0,
    (1.0 + _E2M5_MANT_1_255 / 32.0) * np.power(2.0, _E2M5_EXP_1_255 - 1),
).astype(np.float64)
_E2M5_DEC_1_255.setflags(write=False)


@dataclass(slots=True)
class CPTCCodebook:
    """Parameters and symmetric 64-entry LUTs for a CPTC-TQIR trellis decoder."""

    bits: int
    trellis_depth: int
    a0: int
    a1: int
    lut_f32: np.ndarray   # shape (64,), float32 <= 0, lut_f32[63] == 0.0
    lut_i8: np.ndarray    # shape (64,), int8 in [-127, 0], lut_i8[63] == 0
    lut_e2m5: np.ndarray  # shape (64,), uint8 E2M5 magnitude encoding
    i8_scale: float       # lut_f32 ~= lut_i8 * i8_scale


def shifted_multipliers(trellis_depth: int, a0: int = DEFAULT_A0, a1: int = DEFAULT_A1) -> tuple[int, int]:
    """Shift odd 16-bit multipliers left by (16 - L) so trailing zeros fix depth L."""
    if not (6 <= trellis_depth <= 16):
        raise ValueError(f"trellis_depth must be in [6, 16], got {trellis_depth}")
    shift = 16 - trellis_depth
    return ((a0 << shift) & 0xFFFF, (a1 << shift) & 0xFFFF)


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal inverse CDF."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return num / den


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def triangular_gaussian_lut() -> np.ndarray:
    """Build the 64-entry mirror-symmetric CPTC table for N(0, 1) under the triangular index law.

    For i in [0, 126], hit probability is g(i) = (64 - |i - 63|) / 4096.
    Each bin gets the conditional Gaussian mean over its cumulative probability mass,
    putting T[0] around -3.74 sigma and T[63] at 0.0.
    """
    lut = np.zeros(HALF_TABLE_LEN, dtype=np.float32)
    total = float(HALF_TABLE_LEN * HALF_TABLE_LEN)  # 4096
    cdf_prev = 0.0
    for i in range(HALF_TABLE_LEN - 1):
        mass = (i + 1) / total
        cdf_next = cdf_prev + mass
        lo = _norm_ppf(cdf_prev) if i > 0 else -12.0
        hi = _norm_ppf(cdf_next)
        # E[Z | lo < Z < hi] = (phi(lo) - phi(hi)) / mass
        mean_val = (_norm_pdf(lo) - _norm_pdf(hi)) / mass
        lut[i] = np.float32(mean_val)
        cdf_prev = cdf_next
    lut[HALF_TABLE_LEN - 1] = np.float32(0.0)
    return lut


def encode_e2m5_unsigned(mag: np.ndarray) -> np.ndarray:
    """Encode non-negative magnitudes in [0, ~4.0) into 8-bit unsigned E2M5 (exp bias 1)."""
    arr = np.asarray(mag, dtype=np.float64)
    flat = arr.reshape(-1)
    n = int(flat.size)
    if n == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = np.empty((n,), dtype=np.uint8)
    chunk = 4096
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        vals = flat[lo:hi]
        errs = np.abs(_E2M5_DEC_1_255[None, :] - vals[:, None])
        best = (np.argmin(errs, axis=1) + 1).astype(np.uint8)
        out[lo:hi] = np.where((vals <= 0.0) | np.isnan(vals), np.uint8(0), best)
    return out.reshape(arr.shape)


def decode_e2m5_unsigned(codes: np.ndarray) -> np.ndarray:
    """Decode unsigned 8-bit E2M5 magnitudes (exp bias 1) to float32."""
    c = codes.astype(np.int32)
    exp = (c >> 5) & 0x3
    mant = c & 0x1F
    sub = mant.astype(np.float32) / 32.0
    norm = (1.0 + mant.astype(np.float32) / 32.0) * np.power(2.0, (exp - 1).astype(np.float32))
    return np.where(exp == 0, sub, norm).astype(np.float32)


# Pure-ALU degree-5 odd polynomial matching the triangular Gaussian LUT on u in [-63, 63].
# Eliminates SMEM/LDS LUT bank conflicts completely on GPU while improving effective bits
# by ~0.002 over the E2M5/INT8-quantized 64-entry table.
CPTC_POLY_C1 = 2.34437473 / 63.0
CPTC_POLY_C3 = -0.78194622 / (63.0 ** 3)
CPTC_POLY_C5 = 1.67875985 / (63.0 ** 5)


def poly_alu_gaussian_lut() -> np.ndarray:
    """Build the 64-entry symmetric CPTC LUT matching the 3-FMA pure-ALU GPU decoder."""
    fold = np.arange(HALF_TABLE_LEN, dtype=np.float32)
    u = np.float32(63.0) - fold
    u2 = u * u
    c1 = np.float32(CPTC_POLY_C1)
    c3 = np.float32(CPTC_POLY_C3)
    c5 = np.float32(CPTC_POLY_C5)
    vals = -(u * (c1 + u2 * (c3 + u2 * c5))).astype(np.float32)
    vals[HALF_TABLE_LEN - 1] = np.float32(0.0)
    return vals


# Pure-ALU Irwin-Hall-4 DP4A codebook:
#   h = (q * 0x165667B1u) & 0xFFFFFFFFu
#   s = sum of 4 unsigned bytes of h  (via single dp4a.u32.u32 + 0x4B000000u)
#   w = (float(s) - 510.0f) * IH4_DP4A_INV_SCALE
# Sentinel convention (zero format change): lut_f32[0] = +IH4_DP4A_INV_SCALE > 0.0
# (legacy CPTC tables always have lut_f32[0] < 0.0), and (a1 << 16) | a0 == IH4_DP4A_MULT.
IH4_DP4A_MULT = 0x165667B1
IH4_DP4A_A0 = IH4_DP4A_MULT & 0xFFFF
IH4_DP4A_A1 = (IH4_DP4A_MULT >> 16) & 0xFFFF
IH4_DP4A_INV_SCALE = 1.0 / 147.80054127100143  # 1 / sqrt(4 * (256^2 - 1) / 12)


def ih4_dp4a_lut() -> np.ndarray:
    """Build the 64-entry sentinel LUT for the 3-instruction pure-ALU IH4-DP4A codebook."""
    lut = np.zeros(HALF_TABLE_LEN, dtype=np.float32)
    lut[0] = np.float32(IH4_DP4A_INV_SCALE)
    return lut


def is_ih4_dp4a_lut(lut_f32: np.ndarray) -> bool:
    """Return True when a 64-entry float32 LUT carries the IH4-DP4A positive sentinel."""
    arr = np.asarray(lut_f32, dtype=np.float32).reshape(-1)
    return arr.size == HALF_TABLE_LEN and float(arr[0]) > 0.0


def is_poly_alu_lut(lut_f32: np.ndarray) -> bool:
    """Return True when a 64-entry float32 LUT uses the pure-ALU GPU decoder (IH4-DP4A)."""
    return is_ih4_dp4a_lut(lut_f32)


@functools.lru_cache(maxsize=64)
def _make_codebook_cached(
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    quantize_lut_to_i8: bool,
    poly_alu: bool,
    ih4_dp4a: bool,
) -> CPTCCodebook:
    if not (1 <= bits <= 6):
        raise ValueError(f"bits must be in [1, 6], got {bits}")
    if ih4_dp4a or poly_alu:
        lut_f32 = ih4_dp4a_lut()
        lut_e2m5 = np.zeros(HALF_TABLE_LEN, dtype=np.uint8)
        lut_i8 = np.zeros(HALF_TABLE_LEN, dtype=np.int8)
        lut_f32.setflags(write=False)
        lut_e2m5.setflags(write=False)
        lut_i8.setflags(write=False)
        return CPTCCodebook(
            bits=bits,
            trellis_depth=trellis_depth,
            a0=IH4_DP4A_A0,
            a1=IH4_DP4A_A1,
            lut_f32=lut_f32,
            lut_i8=lut_i8,
            lut_e2m5=lut_e2m5,
            i8_scale=IH4_DP4A_INV_SCALE,
        )

    sa0, sa1 = shifted_multipliers(trellis_depth, a0, a1)
    lut_raw = triangular_gaussian_lut()
    lut_e2m5 = encode_e2m5_unsigned(-lut_raw)
    if quantize_lut_to_i8:
        lut_f32 = -decode_e2m5_unsigned(lut_e2m5)
    else:
        lut_f32 = lut_raw.astype(np.float32, copy=True)
    lut_f32[HALF_TABLE_LEN - 1] = 0.0

    # Map the 64-entry LUT onto [-127, 0] int8 with a shared scale for INT8 GEMM paths.
    max_abs = float(np.max(np.abs(lut_f32)))
    i8_scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    lut_i8 = np.clip(np.rint(lut_f32 / i8_scale), -127, 0).astype(np.int8)
    lut_i8[HALF_TABLE_LEN - 1] = 0

    if quantize_lut_to_i8:
        lut_f32 = (lut_i8.astype(np.float32) * np.float32(i8_scale)).astype(np.float32)

    lut_f32.setflags(write=False)
    lut_i8.setflags(write=False)
    lut_e2m5.setflags(write=False)
    return CPTCCodebook(
        bits=bits,
        trellis_depth=trellis_depth,
        a0=sa0,
        a1=sa1,
        lut_f32=lut_f32,
        lut_i8=lut_i8,
        lut_e2m5=lut_e2m5,
        i8_scale=i8_scale,
    )


def make_codebook(
    bits: int = 3,
    trellis_depth: int = 12,
    a0: int = DEFAULT_A0,
    a1: int = DEFAULT_A1,
    quantize_lut_to_i8: bool = False,
    poly_alu: bool = False,
    ih4_dp4a: bool = False,
) -> CPTCCodebook:
    """Construct (or retrieve cached) CPTC-TQIR codebook for K in [1, 6] and depth L in [6, 16]."""
    return _make_codebook_cached(
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        bool(quantize_lut_to_i8),
        bool(poly_alu),
        bool(ih4_dp4a),
    )


XOR_TRELLIS_DEFAULT_MASKS: tuple[int, int, int, int] = (0x0D6B, 0x0B5D, 0x0E97, 0x07C3)
XOR_TRELLIS_PALETTE_LEN = 16


def _gaussian_lloyd_max_16() -> np.ndarray:
    """Compute sorted 16-level symmetric Lloyd-Max centroids for N(0, 1), unit-RMS normalized."""
    # Initialize at equal-mass Gaussian quantiles, then run exact Lloyd-Max updates.
    n = XOR_TRELLIS_PALETTE_LEN
    centroids = np.array(
        [_norm_ppf((i + 0.5) / float(n)) for i in range(n)],
        dtype=np.float64,
    )
    for _ in range(40):
        edges = np.empty((n + 1,), dtype=np.float64)
        edges[0] = -12.0
        edges[1:n] = 0.5 * (centroids[:-1] + centroids[1:])
        edges[n] = 12.0
        new_c = np.empty_like(centroids)
        for i in range(n):
            lo = float(edges[i])
            hi = float(edges[i + 1])
            cdf_lo = 0.5 * math.erfc(-lo / math.sqrt(2.0))
            cdf_hi = 0.5 * math.erfc(-hi / math.sqrt(2.0))
            mass = max(cdf_hi - cdf_lo, 1e-15)
            new_c[i] = (_norm_pdf(lo) - _norm_pdf(hi)) / mass
        # Enforce exact odd symmetry.
        centroids = 0.5 * (new_c - new_c[::-1])
    rms = float(np.sqrt(np.mean(centroids * centroids)))
    if rms > 1e-12:
        centroids = centroids / rms
    return centroids.astype(np.float32)


def extract_xor_trellis_2b_masks(lut_e2m5: np.ndarray) -> tuple[int, int, int, int]:
    """Read optional 4x uint16 little-endian GF(2) parity masks from lut_e2m5[16..23]."""
    arr = np.asarray(lut_e2m5, dtype=np.uint8).reshape(-1)
    if arr.size < 24:
        return XOR_TRELLIS_DEFAULT_MASKS
    raw = arr[16:24].view(np.dtype("<u2"))
    if int(raw[0]) == 0 and int(raw[1]) == 0 and int(raw[2]) == 0 and int(raw[3]) == 0:
        return XOR_TRELLIS_DEFAULT_MASKS
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def is_xor_trellis_2b_codebook(cb: CPTCCodebook) -> bool:
    """Return True when a CPTCCodebook encodes an XOR-Trellis 2-bit conditional palette."""
    return (
        int(cb.bits) == 2
        and int(cb.a0) == 0
        and int(cb.a1) == 0
        and not is_ih4_dp4a_lut(cb.lut_f32)
        and float(cb.lut_f32[0]) < 0.0
    )


def xor_trellis_2b_index(
    q: np.ndarray | int,
    masks: tuple[int, int, int, int] = XOR_TRELLIS_DEFAULT_MASKS,
    trellis_depth: int = 10,
) -> np.ndarray | int:
    """Compute 4-bit conditional local palette index via 4x GF(2) popcount parities."""
    if not (8 <= int(trellis_depth) <= 12):
        raise ValueError(f"trellis_depth must be in [8, 12] for XOR-Trellis 2b, got {trellis_depth}")
    state_mask = (1 << int(trellis_depth)) - 1
    m0 = int(masks[0]) & state_mask
    m1 = int(masks[1]) & state_mask
    m2 = int(masks[2]) & state_mask
    m3 = int(masks[3]) & state_mask

    if isinstance(q, (int, np.integer)):
        qi = int(q) & state_mask
        return (
            ((qi & m0).bit_count() & 1)
            | (((qi & m1).bit_count() & 1) << 1)
            | (((qi & m2).bit_count() & 1) << 2)
            | (((qi & m3).bit_count() & 1) << 3)
        )

    arr = (np.asarray(q, dtype=np.uint32) & np.uint32(state_mask))
    # Vectorized popcount parity over 12-bit integers via XOR folding.
    def _parity_u32(v: np.ndarray) -> np.ndarray:
        x = v ^ (v >> np.uint32(8))
        x = x ^ (x >> np.uint32(4))
        x = x ^ (x >> np.uint32(2))
        x = x ^ (x >> np.uint32(1))
        return x & np.uint32(1)

    p0 = _parity_u32(arr & np.uint32(m0))
    p1 = _parity_u32(arr & np.uint32(m1))
    p2 = _parity_u32(arr & np.uint32(m2))
    p3 = _parity_u32(arr & np.uint32(m3))
    return (p0 | (p1 << np.uint32(1)) | (p2 << np.uint32(2)) | (p3 << np.uint32(3))).astype(np.int32)


def make_xor_trellis_2b_codebook(
    trellis_depth: int = 10,
    masks: tuple[int, int, int, int] = XOR_TRELLIS_DEFAULT_MASKS,
    palette_f32: np.ndarray | None = None,
) -> CPTCCodebook:
    """Construct an XOR-Trellis 2-bit conditional local palette codebook (L in [8, 12])."""
    depth = int(trellis_depth)
    if not (8 <= depth <= 12):
        raise ValueError(f"trellis_depth must be in [8, 12], got {depth}")
    if len(masks) != 4:
        raise ValueError(f"masks must have length 4, got {len(masks)}")
    eff_masks = tuple(int(m) & 0xFFFF for m in masks)

    if palette_f32 is None:
        pal = _gaussian_lloyd_max_16()
    else:
        pal = np.asarray(palette_f32, dtype=np.float32).reshape(-1)
        if pal.size != XOR_TRELLIS_PALETTE_LEN:
            raise ValueError(f"palette_f32 must have 16 entries, got {pal.size}")
        pal = pal.copy()
    # Keep lut_f32[0] < 0 so is_ih4_dp4a_lut(lut_f32) stays False.
    if float(pal[0]) >= 0.0:
        pal = np.sort(pal)
        if float(pal[0]) >= 0.0:
            pal[0] = np.float32(-1e-4)

    lut_f32 = np.zeros(HALF_TABLE_LEN, dtype=np.float32)
    lut_f32[:XOR_TRELLIS_PALETTE_LEN] = pal

    max_abs = float(np.max(np.abs(pal)))
    i8_scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    lut_i8 = np.zeros(HALF_TABLE_LEN, dtype=np.int8)
    lut_i8[:XOR_TRELLIS_PALETTE_LEN] = np.clip(
        np.rint(pal / i8_scale), -127, 127
    ).astype(np.int8)

    lut_e2m5 = np.zeros(HALF_TABLE_LEN, dtype=np.uint8)
    lut_e2m5[:XOR_TRELLIS_PALETTE_LEN] = encode_e2m5_unsigned(np.abs(pal))
    if eff_masks != XOR_TRELLIS_DEFAULT_MASKS:
        mask_bytes = np.array(eff_masks, dtype=np.dtype("<u2")).view(np.uint8)
        lut_e2m5[16:24] = mask_bytes

    lut_f32.setflags(write=False)
    lut_i8.setflags(write=False)
    lut_e2m5.setflags(write=False)
    return CPTCCodebook(
        bits=2,
        trellis_depth=depth,
        a0=0,
        a1=0,
        lut_f32=lut_f32,
        lut_i8=lut_i8,
        lut_e2m5=lut_e2m5,
        i8_scale=i8_scale,
    )


def decode_xor_trellis_2b_state_table(
    cb: CPTCCodebook,
    masks: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Materialize the 2^L state -> float32 table for an XOR-Trellis 2-bit codebook."""
    eff_masks = extract_xor_trellis_2b_masks(cb.lut_e2m5) if masks is None else masks
    n_states = 1 << int(cb.trellis_depth)
    q = np.arange(n_states, dtype=np.uint32)
    idx = xor_trellis_2b_index(q, masks=eff_masks, trellis_depth=int(cb.trellis_depth))
    return cb.lut_f32[idx].astype(np.float32)


def decode_state_table(cb: CPTCCodebook) -> np.ndarray:
    """Materialize the 2^L state -> float32 output table for fast vectorized Viterbi / checks."""
    if is_xor_trellis_2b_codebook(cb):
        return decode_xor_trellis_2b_state_table(cb)
    n_states = 1 << cb.trellis_depth
    q = np.arange(n_states, dtype=np.uint32)
    if is_ih4_dp4a_lut(cb.lut_f32):
        mult = np.uint32(((cb.a1 & 0xFFFF) << 16) | (cb.a0 & 0xFFFF))
        h = (q * mult).astype(np.uint32)
        s = (
            (h & np.uint32(0xFF))
            + ((h >> np.uint32(8)) & np.uint32(0xFF))
            + ((h >> np.uint32(16)) & np.uint32(0xFF))
            + ((h >> np.uint32(24)) & np.uint32(0xFF))
        ).astype(np.float32)
        return ((s - np.float32(510.0)) * np.float32(cb.lut_f32[0])).astype(np.float32)
    x0 = ((q * np.uint32(cb.a0)) & 0xFFFF) >> (16 - TAP_BITS)
    x1 = ((q * np.uint32(cb.a1)) & 0xFFFF) >> (16 - TAP_BITS)
    idx = (x0 + x1).astype(np.int32)
    pos = idx >= HALF_TABLE_LEN
    fold = np.where(pos, (FULL_TABLE_LEN - 1) - idx, idx)
    vals = cb.lut_f32[fold]
    return np.where(pos, -vals, vals).astype(np.float32)


def effective_bits_from_mse(mse: float, variance: float = 1.0) -> float:
    """Information-theoretic Gaussian effective bitrate: -0.5 * log2(mse / var)."""
    if mse <= 0.0:
        return float("inf")
    return -0.5 * math.log2(mse / variance)


def cptc_effective_depth(a0: int, a1: int) -> int:
    """Return effective trellis depth L = 16 - ctz((a0 | a1) & 0xFFFF)."""
    combined = (int(a0) | int(a1)) & 0xFFFF
    if combined == 0:
        raise ValueError("a0 | a1 must be non-zero in the low 16 bits")
    tz = (combined & -combined).bit_length() - 1
    return 16 - tz


def fit_empirical_cptc_lut(
    samples: np.ndarray,
    bits: int = 2,
    trellis_depth: int = 12,
    a0: int = DEFAULT_A0,
    a1: int = DEFAULT_A1,
) -> np.ndarray:
    """Fit a 64-entry symmetric CPTC LUT to an empirical sample density.

    Preserves the 64-byte mirror-symmetric triangular-law LUT layout (0% runtime
    decode overhead) while adapting levels to non-Gaussian post-Hadamard or
    bimodal matmul-aware weight distributions.
    """
    if not (1 <= int(bits) <= 6):
        raise ValueError(f"bits must be in [1, 6], got {bits}")
    if not (6 <= int(trellis_depth) <= 16):
        raise ValueError(f"trellis_depth must be in [6, 16], got {trellis_depth}")

    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return triangular_gaussian_lut()

    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-12:
        return np.zeros(HALF_TABLE_LEN, dtype=np.float32)

    # Work on unit-RMS negative magnitudes so the fitted LUT is directly
    # compatible with per-tile RMS normalization and E2M5 packing.
    neg_sorted = np.sort(-np.abs(arr) / rms)
    n = int(neg_sorted.size)

    # Use exact state histogram under (sa0, sa1) when multipliers are unshifted odd
    # defaults; fall back to shifted_multipliers for caller-supplied base multipliers.
    if ((int(a0) | int(a1)) & 1) == 1:
        sa0, sa1 = shifted_multipliers(int(trellis_depth), int(a0), int(a1))
    else:
        sa0, sa1 = int(a0) & 0xFFFF, int(a1) & 0xFFFF

    n_states = 1 << int(trellis_depth)
    q = np.arange(n_states, dtype=np.uint32)
    x0 = ((q * np.uint32(sa0)) & np.uint32(0xFFFF)) >> np.uint32(16 - TAP_BITS)
    x1 = ((q * np.uint32(sa1)) & np.uint32(0xFFFF)) >> np.uint32(16 - TAP_BITS)
    idx = (x0 + x1).astype(np.int32)
    counts = np.bincount(idx, minlength=FULL_TABLE_LEN).astype(np.float64)
    # Symmetrize opposite bins so negative and positive halves share identical mass.
    sym_counts = 0.5 * (counts + counts[::-1])
    total = float(np.sum(sym_counts))
    if total <= 0.0:
        return triangular_gaussian_lut()

    # Negative half bins 0..62 occupy cumulative probability in [0, 0.5 - m_63/2]
    # on the full symmetric line, which maps to [0, 1 - m_63] on neg_sorted.
    neg_masses = (2.0 * sym_counts[: HALF_TABLE_LEN - 1]) / total
    lut = np.zeros(HALF_TABLE_LEN, dtype=np.float32)
    cumsum = np.empty(n + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(neg_sorted, out=cumsum[1:])

    cdf_prev = 0.0
    for i in range(HALF_TABLE_LEN - 1):
        mass = float(neg_masses[i])
        cdf_next = min(1.0, cdf_prev + mass)
        if cdf_next <= cdf_prev:
            pos = min(n - 1, max(0, int(round(cdf_prev * (n - 1)))))
            lut[i] = np.float32(neg_sorted[pos])
            continue
        f_lo = cdf_prev * n
        f_hi = cdf_next * n
        i_lo = int(math.floor(f_lo))
        i_hi = int(math.floor(f_hi))
        i_lo = min(max(i_lo, 0), n - 1)
        i_hi = min(max(i_hi, 0), n - 1)
        if i_lo == i_hi:
            mean_val = float(neg_sorted[i_lo])
        else:
            # Exact piecewise-constant integral over empirical order statistics.
            area = (1.0 - (f_lo - i_lo)) * float(neg_sorted[i_lo])
            if i_hi > i_lo + 1:
                area += float(cumsum[i_hi] - cumsum[i_lo + 1])
            frac_hi = f_hi - i_hi
            if frac_hi > 0.0:
                area += frac_hi * float(neg_sorted[i_hi])
            mean_val = area / (f_hi - f_lo)
        lut[i] = np.float32(min(0.0, mean_val))
        cdf_prev = cdf_next

    lut[HALF_TABLE_LEN - 1] = np.float32(0.0)
    return lut


@functools.lru_cache(maxsize=64)
def _make_tqir_int4_codebook_cached(
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> CPTCCodebook:
    if not (1 <= bits <= 6):
        raise ValueError(f"bits must be in [1, 6], got {bits}")
    sa0, sa1 = shifted_multipliers(trellis_depth, a0, a1)
    lut_raw = triangular_gaussian_lut()
    max_abs = float(np.max(np.abs(lut_raw)))
    step = max_abs / 7.0 if max_abs > 0.0 else 1.0
    # TQIR Table VI FP-encoded INT4 grid: exact integers in [-7, 0] (symmetric [-7..7]).
    lut_i8 = np.clip(np.rint(lut_raw / step), -7, 0).astype(np.int8)
    lut_i8[HALF_TABLE_LEN - 1] = np.int8(0)
    lut_f32 = lut_i8.astype(np.float32)
    lut_e2m5 = encode_e2m5_unsigned(-lut_f32)

    lut_f32.setflags(write=False)
    lut_i8.setflags(write=False)
    lut_e2m5.setflags(write=False)
    return CPTCCodebook(
        bits=bits,
        trellis_depth=trellis_depth,
        a0=sa0,
        a1=sa1,
        lut_f32=lut_f32,
        lut_i8=lut_i8,
        lut_e2m5=lut_e2m5,
        i8_scale=1.0,
    )


def make_tqir_int4_codebook(
    bits: int = 3,
    trellis_depth: int = 12,
    a0: int = DEFAULT_A0,
    a1: int = DEFAULT_A1,
) -> CPTCCodebook:
    """Construct TQIR Table VI FP-encoded INT4 codebook on the exact [-7..7] integer grid."""
    return _make_tqir_int4_codebook_cached(int(bits), int(trellis_depth), int(a0), int(a1))

