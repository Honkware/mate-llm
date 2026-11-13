"""Lookup-free EXL3/QTIP 1MAD bitshift trellis codec for head-to-head comparison with CPTC."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .cptc import effective_bits_from_mse
from .quantize import CPTCTQIRCodec, TILE_LEN

# 32-bit odd MCG multiplier used by EXL3/QTIP 1MAD bitshift trellis hashes.
MCG_MULT = 0xCBAC1FED
DEFAULT_HASH_SHIFT = 16

# Unit-variance [3/2] rational approximation to Phi^-1((1 + x) / 2) on x in (-1, 1).
# Avoids transcendentals and LUT lookups to model QTIP 1MAD ALU-only decode.
_INV_NORM_A1 = 1.3310606491658084
_INV_NORM_A3 = -1.0499719863521217
_INV_NORM_B2 = 0.905


@dataclass(slots=True)
class CodecMetrics:
    codec: str
    bits: int
    trellis_depth: int
    mse: float
    effective_bits: float
    snr_db: float
    encode_ms: float


def _approx_inv_normal(u: np.ndarray) -> np.ndarray:
    x = 2.0 * u - 1.0
    x2 = x * x
    return ((_INV_NORM_A1 * x + _INV_NORM_A3 * x * x2) / (1.0 - _INV_NORM_B2 * x2)).astype(np.float32)


def qtip_1mad_state_table(
    trellis_depth: int,
    mcg_mult: int = MCG_MULT,
    hash_shift: int = DEFAULT_HASH_SHIFT,
) -> np.ndarray:
    """Build the 2^L lookup-free 1MAD state -> approximate N(0, 1) table."""
    if not (6 <= trellis_depth <= 16):
        raise ValueError(f"trellis_depth must be in [6, 16], got {trellis_depth}")
    if not (0 <= hash_shift <= 24):
        raise ValueError(f"hash_shift must be in [0, 24], got {hash_shift}")

    n_states = 1 << trellis_depth
    q = np.arange(n_states, dtype=np.uint64)
    # Left-align L-bit states to 16-bit trellis register width before the 1MAD hash.
    q16 = q << np.uint64(16 - trellis_depth)
    hashed = ((q16 * np.uint64(mcg_mult & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF)) >> np.uint64(hash_shift)
    n_bins = float(1 << (32 - hash_shift))
    u = (hashed.astype(np.float64) + 0.5) / n_bins
    return _approx_inv_normal(u)


class EXL3CompatCodec:
    """EXL3/QTIP lookup-free 1MAD bitshift trellis codec conforming to TrellisCodec."""

    name = "exl3-qtip-1mad-v1"

    def __init__(
        self,
        bits: int = 3,
        trellis_depth: int = 12,
        mcg_mult: int = MCG_MULT,
        hash_shift: int = DEFAULT_HASH_SHIFT,
        tile_batch: int = 32,
    ):
        if not (1 <= bits <= 6):
            raise ValueError(f"bits must be in [1, 6], got {bits}")
        if not (6 <= trellis_depth <= 16):
            raise ValueError(f"trellis_depth must be in [6, 16], got {trellis_depth}")
        if bits > trellis_depth:
            raise ValueError(f"bits ({bits}) cannot exceed trellis_depth ({trellis_depth})")
        if tile_batch <= 0:
            raise ValueError(f"tile_batch must be positive, got {tile_batch}")

        self.bits = bits
        self.trellis_depth = trellis_depth
        self.mcg_mult = mcg_mult & 0xFFFFFFFF
        self.hash_shift = hash_shift
        self.tile_batch = tile_batch

        self.state_table = qtip_1mad_state_table(
            trellis_depth=trellis_depth,
            mcg_mult=self.mcg_mult,
            hash_shift=hash_shift,
        )

        m_bits = trellis_depth - bits
        n_surv = 1 << m_bits
        n_sym = 1 << bits
        next_s = np.arange(n_surv, dtype=np.int32)[:, None]
        dropped = np.arange(n_sym, dtype=np.int32)[None, :]
        q_mat = (next_s << bits) | dropped
        self._prev_s = q_mat & (n_surv - 1)
        self._val_mat = self.state_table[q_mat]

    def _encode_chunk(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_tiles = tiles.shape[0]
        bits = self.bits
        m_bits = self.trellis_depth - bits
        n_surv = 1 << m_bits
        surv_mask = n_surv - 1

        rms = np.sqrt(np.mean(tiles * tiles, axis=1)).astype(np.float32)
        rms = np.where(rms < np.float32(1e-8), np.float32(1.0), rms)
        wn = tiles / rms[:, None]

        prev_s = self._prev_s
        val_mat = self._val_mat
        tile_idx = np.arange(n_tiles)

        # Pass 1: unconstrained forward pass to choose the best cycle-closing state.
        cost = np.zeros((n_tiles, n_surv), dtype=np.float32)
        for t in range(TILE_LEN):
            diff = wn[:, t, None, None] - val_mat[None, :, :]
            cost = (cost[:, prev_s] + diff * diff).min(axis=2)
        best_s = cost.argmin(axis=1)

        # Pass 2: pin start and end state to best_s for tail-biting closure.
        cost = np.full((n_tiles, n_surv), np.float32(1e30), dtype=np.float32)
        cost[tile_idx, best_s] = np.float32(0.0)
        backptr = np.empty((TILE_LEN, n_tiles, n_surv), dtype=np.uint8)
        for t in range(TILE_LEN):
            diff = wn[:, t, None, None] - val_mat[None, :, :]
            cand = cost[:, prev_s] + diff * diff
            arg = cand.argmin(axis=2)
            backptr[t] = arg
            cost = np.take_along_axis(cand, arg[:, :, None], axis=2).squeeze(2)

        syms = np.empty((n_tiles, TILE_LEN), dtype=np.uint8)
        cur_s = best_s.copy()
        for t in range(TILE_LEN - 1, -1, -1):
            d_t = backptr[t, tile_idx, cur_s].astype(np.int32)
            q = (cur_s << bits) | d_t
            syms[:, t] = (q >> m_bits).astype(np.uint8)
            cur_s = q & surv_mask

        bit_shifts = np.arange(bits, dtype=np.uint8)
        bit_stream = ((syms[:, :, None] >> bit_shifts[None, None, :]) & np.uint8(1)).reshape(
            n_tiles, TILE_LEN * bits
        )
        packed = np.packbits(bit_stream, axis=1, bitorder="little")
        return packed, rms

    def encode_tiles(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.ascontiguousarray(tiles, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != TILE_LEN:
            raise ValueError(f"expected tiles of shape [N, {TILE_LEN}], got {w.shape}")

        num_tiles = w.shape[0]
        bpt = (TILE_LEN * self.bits) // 8
        if num_tiles == 0:
            return np.zeros((0, bpt), dtype=np.uint8), np.zeros((0,), dtype=np.float32)

        packed = np.empty((num_tiles, bpt), dtype=np.uint8)
        scales = np.empty((num_tiles,), dtype=np.float32)
        for start in range(0, num_tiles, self.tile_batch):
            end = min(start + self.tile_batch, num_tiles)
            p_chunk, s_chunk = self._encode_chunk(w[start:end])
            packed[start:end] = p_chunk
            scales[start:end] = s_chunk
        return packed, scales

    def decode_tiles(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        sc = np.ascontiguousarray(scales, dtype=np.float32)
        bpt = (TILE_LEN * self.bits) // 8
        if p.ndim != 2 or p.shape[1] != bpt:
            raise ValueError(f"expected packed of shape [N, {bpt}], got {p.shape}")
        if sc.shape != (p.shape[0],):
            raise ValueError(f"expected scales of shape ({p.shape[0]},), got {sc.shape}")

        num_tiles = p.shape[0]
        if num_tiles == 0:
            return np.zeros((0, TILE_LEN), dtype=np.float32)

        flat_bits = np.unpackbits(p, axis=1, bitorder="little")
        m_bits = self.trellis_depth - self.bits
        if m_bits > 0:
            wrapped = np.concatenate([flat_bits[:, -m_bits:], flat_bits], axis=1)
        else:
            wrapped = flat_bits

        windows = np.lib.stride_tricks.sliding_window_view(
            wrapped, self.trellis_depth, axis=1
        )[:, :: self.bits, :]
        bit_weights = 1 << np.arange(self.trellis_depth, dtype=np.int32)
        states = (windows.astype(np.int32) * bit_weights).sum(axis=2)
        return (self.state_table[states] * sc[:, None]).astype(np.float32)


def compare_cptc_vs_qtip(
    tiles: np.ndarray,
    bits: int = 3,
    trellis_depth: int = 12,
) -> dict[str, CodecMetrics]:
    """Run CPTC-TQIR and lookup-free EXL3/QTIP 1MAD on identical tiles."""
    w = np.ascontiguousarray(tiles, dtype=np.float32)
    var = float(np.var(w))

    results: dict[str, CodecMetrics] = {}
    codecs = (
        ("cptc", CPTCTQIRCodec(bits=bits, trellis_depth=trellis_depth)),
        ("qtip", EXL3CompatCodec(bits=bits, trellis_depth=trellis_depth)),
    )
    for key, codec in codecs:
        t0 = time.perf_counter()
        packed, scales = codec.encode_tiles(w)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        rec = codec.decode_tiles(packed, scales)
        mse = float(np.mean((w - rec) ** 2))
        eff_bits = effective_bits_from_mse(mse, var)
        snr_db = 10.0 * math.log10(var / max(mse, 1e-12))
        results[key] = CodecMetrics(
            codec=codec.name,
            bits=bits,
            trellis_depth=trellis_depth,
            mse=mse,
            effective_bits=eff_bits,
            snr_db=snr_db,
            encode_ms=encode_ms,
        )
    return results
