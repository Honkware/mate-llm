"""NGQ2 2.10-bpp Engram/PLE container, SIMD gather runtime, hot-row LRU cache, and async prefetcher."""
from __future__ import annotations

import concurrent.futures
import ctypes
import math
import mmap
import os
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from mate.cptc import (
    DEFAULT_A0,
    DEFAULT_A1,
    FULL_TABLE_LEN,
    HALF_TABLE_LEN,
    shifted_multipliers,
    triangular_gaussian_lut,
)

ENGRAM_MAGIC = b"MATEENG1"
ENGRAM_VERSION = 1
ENGRAM_HEADER_SIZE = 4096

ENGRAM_FMT_NGQ2 = 1
ENGRAM_FMT_Q8_0 = 2
ENGRAM_FMT_Q4_0 = 3
ENGRAM_FMT_Q5_K = 4
ENGRAM_FMT_BF16 = 5
ENGRAM_FMT_GATERQ1 = 6

DEFAULT_HASH_SEED = 0x243F6A8885A308D3
DEFAULT_TRELLIS_DEPTH = 12

# Hy4-Flash HF config uses 1-based engram_layer_ids=[2,12,22,32]; decoder layers are 0-based.
HY4_FLASH_ENGRAM_LAYER_IDS_1BASED: tuple[int, ...] = (2, 12, 22, 32)
HY4_FLASH_ENGRAM_LAYER_IDS: tuple[int, ...] = (1, 11, 21, 31)
HY4_FLASH_ENGRAM_SEED_STRIDE: int = 10007

# Qwen3.8-Flash-Next (qwen4_exp) PLE/Engram sits at 0-based layer 1 (1-based ple_layer_ids=[2]).
QWEN38_FLASH_NEXT_ENGRAM_LAYER_ID: int = 1
QWEN38_FLASH_NEXT_EOS_TOKEN_ID: int = 248044
QWEN38_FLASH_NEXT_IM_END_TOKEN_ID: int = 248046
QWEN38_FLASH_NEXT_CONV_KERNEL: int = 4
QWEN38_FLASH_NEXT_CONV_DILATION: int = 3
QWEN38_FLASH_NEXT_HASH_MULTIPLIERS: tuple[int, int, int] = (
    23703573157769,
    20109073645365,
    8052911324071,
)

_HASH_M_ORD = np.uint64(0x9E3779B97F4A7C15)
_HASH_M_TOK = np.uint64(0xBF58476D1CE4E5B9)
_HASH_M_MIX = np.uint64(0x94D049BB133111EB)
_HASH_HEAD_MULT = np.uint64(0xD6E8FEB86659FD93)
_HASH_HEAD_ADD = np.uint64(0xA0761D6478BD642F)

_HEADER_STRUCT = struct.Struct("<8sIIQIIQIIIQII")

_CUSTOM_ENGRAM_LIB: ctypes.CDLL | None = None


def _configure_engram_symbols(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_mate_engram_configured", False):
        return
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    u64 = ctypes.c_uint64

    if hasattr(lib, "mate_engram_hash_ngrams"):
        lib.mate_engram_hash_ngrams.argtypes = [
            vp, vp, i64, i64, i32, i32, i32, i64, u64, i64,
        ]
        lib.mate_engram_hash_ngrams.restype = i32

    if hasattr(lib, "mate_engram_encode_ngq2_rows"):
        lib.mate_engram_encode_ngq2_rows.argtypes = [
            vp, vp, vp, i64, i32, i32, i32, i32, i32, i32,
        ]
        lib.mate_engram_encode_ngq2_rows.restype = i32

    for sym in ("mate_engram_gather_decode_f32", "mate_engram_gather_f32"):
        if hasattr(lib, sym):
            fn = getattr(lib, sym)
            fn.argtypes = [
                i32, i64, i32, i64, vp, i32, i64, i32, i64, i32, i32, i32, i32, vp, vp,
            ]
            fn.restype = i32

    for sym in ("mate_engram_gather_decode_bf16", "mate_engram_gather_bf16"):
        if hasattr(lib, sym):
            fn = getattr(lib, sym)
            fn.argtypes = [
                i32, i64, i32, i64, vp, i32, i64, i32, i64, i32, i32, i32, i32, vp, vp,
            ]
            fn.restype = i32

    setattr(lib, "_mate_engram_configured", True)


def set_engram_lib(lib: ctypes.CDLL | None) -> None:
    """Override the C-ABI library used for Mojo Engram dispatch (None restores libmate.so)."""
    global _CUSTOM_ENGRAM_LIB
    if lib is not None:
        _configure_engram_symbols(lib)
    _CUSTOM_ENGRAM_LIB = lib


def _get_engram_lib() -> ctypes.CDLL | None:
    if _CUSTOM_ENGRAM_LIB is not None:
        return _CUSTOM_ENGRAM_LIB
    try:
        from mate._bridge import get_lib

        lib = get_lib()
    except Exception:
        return None
    _configure_engram_symbols(lib)
    return lib


def _get_symbol(names: tuple[str, ...]) -> tuple[ctypes.CDLL | None, Any]:
    lib = _get_engram_lib()
    if lib is None:
        return None, None
    for name in names:
        fn = getattr(lib, name, None)
        if fn is not None:
            return lib, fn
    return lib, None


def _ptr_i64(arr: np.ndarray) -> int:
    assert arr.flags["C_CONTIGUOUS"], "array must be C-contiguous"
    return int(arr.ctypes.data)


def default_ngq2_lut() -> np.ndarray:
    """Return the canonical 64-entry symmetric triangular Gaussian LUT for NGQ2."""
    return np.ascontiguousarray(triangular_gaussian_lut(), dtype=np.float32)


def default_tile_len(row_dim: int) -> int:
    """Select 256-elem tiles (2.0625 bpp) when divisible, else 128-elem tiles (2.125 bpp)."""
    if row_dim > 0 and row_dim % 256 == 0:
        return 256
    if row_dim > 0 and row_dim % 128 == 0:
        return 128
    raise ValueError(f"NGQ2 row_dim must be a positive multiple of 128, got {row_dim}")


def format_row_stride(fmt: int, row_dim: int, tile_len: int = 256) -> int:
    """Return exact bytes per row for a given Engram storage format."""
    if row_dim <= 0:
        raise ValueError(f"row_dim must be positive, got {row_dim}")
    if fmt == ENGRAM_FMT_NGQ2:
        if tile_len not in (128, 256) or row_dim % tile_len != 0:
            raise ValueError(f"invalid NGQ2 (row_dim={row_dim}, tile_len={tile_len})")
        n_tiles = row_dim // tile_len
        return n_tiles * (tile_len // 4 + 2)
    if fmt == ENGRAM_FMT_Q8_0:
        if row_dim % 32 != 0:
            raise ValueError(f"Q8_0 requires row_dim % 32 == 0, got {row_dim}")
        return (row_dim // 32) * 34
    if fmt == ENGRAM_FMT_Q4_0:
        if row_dim % 32 != 0:
            raise ValueError(f"Q4_0 requires row_dim % 32 == 0, got {row_dim}")
        return (row_dim // 32) * 18
    if fmt == ENGRAM_FMT_Q5_K:
        if row_dim % 256 != 0:
            raise ValueError(f"Q5_K requires row_dim % 256 == 0, got {row_dim}")
        return (row_dim // 256) * 176
    if fmt == ENGRAM_FMT_BF16:
        return row_dim * 2
    if fmt == ENGRAM_FMT_GATERQ1:
        if tile_len not in (128, 256) or row_dim % tile_len != 0:
            raise ValueError(f"invalid GATERQ1 (row_dim={row_dim}, tile_len={tile_len})")
        n_tiles = row_dim // tile_len
        return n_tiles * (tile_len // 8 + 2)
    raise ValueError(f"unsupported Engram format code: {fmt}")


def format_bits_per_param(fmt: int, tile_len: int = 256) -> float:
    """Return exact bits per parameter for an Engram storage format."""
    if fmt == ENGRAM_FMT_NGQ2:
        return float((tile_len // 4 + 2) * 8) / float(tile_len)
    if fmt == ENGRAM_FMT_Q8_0:
        return 8.5
    if fmt == ENGRAM_FMT_Q4_0:
        return 4.5
    if fmt == ENGRAM_FMT_Q5_K:
        return 5.5
    if fmt == ENGRAM_FMT_BF16:
        return 16.0
    if fmt == ENGRAM_FMT_GATERQ1:
        return float((tile_len // 8 + 2) * 8) / float(tile_len)
    raise ValueError(f"unsupported Engram format code: {fmt}")


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE-754 bfloat16 uint16 bit pattern (round-to-nearest-even)."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert bfloat16 uint16 bit pattern array to float32."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _u16_as_bf16_tensor(u16: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u16, dtype=np.uint16).view(np.int16)).view(
        torch.bfloat16
    )


def _bf16_tensor_as_u16(t: torch.Tensor) -> np.ndarray:
    return t.view(torch.int16).numpy().view(np.uint16)


# Deterministic Multi-Order N-Gram Rolling Hash


def resolve_hy4_engram_layer_ids(
    layer_ids: Sequence[int] | None = None,
    *,
    one_based: bool = True,
) -> tuple[int, ...]:
    """Return 0-based Hy4-Flash Engram decoder layer indices ([1, 11, 21, 31]).

    HF configs store 1-based engram_layer_ids ([2, 12, 22, 32]); subtracting 1
    fixes the off-by-one mismatch against 0-based decoder layers.
    """
    if layer_ids is None:
        return HY4_FLASH_ENGRAM_LAYER_IDS
    resolved: list[int] = []
    for raw in layer_ids:
        idx = int(raw) - 1 if one_based else int(raw)
        if idx < 0:
            raise ValueError(f"resolved Engram layer_idx must be >= 0, got {idx} from {raw}")
        resolved.append(idx)
    return tuple(resolved)


def hy4_engram_layer_seed(
    base_seed: int,
    layer_idx: int,
    *,
    stride: int = HY4_FLASH_ENGRAM_SEED_STRIDE,
) -> int:
    """Compute Hy4-Flash per-layer hash seed: seed + 10007 * (layer_idx + 1)."""
    if int(layer_idx) < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
    return int(base_seed) + int(stride) * (int(layer_idx) + 1)


def hy4_engram_hash_multipliers(
    base_seed: int,
    layer_idx: int,
    num_multipliers: int,
    vocab_bound: int,
    *,
    stride: int = HY4_FLASH_ENGRAM_SEED_STRIDE,
) -> np.ndarray:
    """Draw deterministic odd Hy4-Flash hash multipliers seeded by 1-based layer_id."""
    if num_multipliers <= 0 or vocab_bound <= 1:
        raise ValueError("num_multipliers must be > 0 and vocab_bound must be > 1")
    layer_seed = hy4_engram_layer_seed(base_seed, layer_idx, stride=stride)
    rng = np.random.default_rng(layer_seed)
    vals = rng.integers(1, int(vocab_bound), size=int(num_multipliers), dtype=np.int64)
    return (vals | np.int64(1)).astype(np.int64)


def _hash_ngrams_numpy(
    tokens: np.ndarray,
    query_start: int,
    min_order: int,
    max_order: int,
    num_heads: int,
    table_size: int,
    seed: int,
    pad_token: int,
    eos_token_id: int | None = None,
) -> np.ndarray:
    seq_len = int(tokens.shape[0])
    n_query = seq_len - query_start
    n_orders = max_order - min_order + 1
    out = np.empty((n_query, n_orders, num_heads), dtype=np.int64)

    tok_u64 = tokens.view(np.uint64)
    pad_u64 = np.int64(pad_token).view(np.uint64)
    positions = np.arange(query_start, seq_len, dtype=np.int64)
    head_idx = np.arange(1, num_heads + 1, dtype=np.uint64)
    tsize_u64 = np.uint64(table_size)
    is_pow2 = (table_size & (table_size - 1)) == 0
    mask = np.uint64(table_size - 1)

    last_eos_before: np.ndarray | None = None
    if eos_token_id is not None:
        eos_pos = np.where(tokens == int(eos_token_id), np.arange(seq_len, dtype=np.int64), -1)
        pref_eos = np.maximum.accumulate(eos_pos)
        last_eos_before = np.empty(seq_len, dtype=np.int64)
        last_eos_before[0] = -1
        if seq_len > 1:
            last_eos_before[1:] = pref_eos[:-1]

    with np.errstate(over="ignore"):
        acc = np.full(n_query, np.uint64(seed & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        head_mix = head_idx * _HASH_HEAD_MULT + _HASH_HEAD_ADD
        for lag in range(max_order):
            src_idx = positions - lag
            valid = src_idx >= 0
            if last_eos_before is not None and lag > 0:
                valid = valid & (src_idx > last_eos_before[positions])
            safe_idx = np.where(valid, src_idx, 0)
            tk = np.where(valid, tok_u64[safe_idx], pad_u64)
            acc = (acc ^ (tk * _HASH_M_TOK)) * _HASH_M_MIX
            acc ^= acc >> np.uint64(30)
            ord_n = lag + 1
            if ord_n >= min_order:
                base = acc ^ (np.uint64(ord_n) * _HASH_M_ORD)
                hv = base[:, None] ^ head_mix[None, :]
                hv ^= hv >> np.uint64(30)
                hv *= _HASH_M_TOK
                hv ^= hv >> np.uint64(27)
                hv *= _HASH_M_MIX
                hv ^= hv >> np.uint64(31)
                if is_pow2:
                    idx_u64 = hv & mask
                else:
                    idx_u64 = hv % tsize_u64
                out[:, ord_n - min_order, :] = idx_u64.astype(np.int64)
    return out


def hash_ngrams(
    token_ids: Sequence[int] | np.ndarray | torch.Tensor,
    table_size: int,
    min_order: int = 2,
    max_order: int = 4,
    num_heads: int = 2,
    seed: int = DEFAULT_HASH_SEED,
    pad_token: int = -1,
    query_start: int = 0,
    *,
    layer_idx: int | None = None,
    layer_seed_stride: int = HY4_FLASH_ENGRAM_SEED_STRIDE,
    eos_token_id: int | None = None,
) -> np.ndarray:
    """Hash token windows into deterministic multi-order (order, head) table row indices."""
    if isinstance(token_ids, torch.Tensor):
        tok_arr = np.ascontiguousarray(token_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
    else:
        tok_arr = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64)).reshape(-1)

    seq_len = int(tok_arr.shape[0])
    if seq_len <= 0:
        raise ValueError("token_ids must be non-empty")
    if query_start < 0 or query_start >= seq_len:
        raise ValueError(f"query_start={query_start} out of range for seq_len={seq_len}")
    if min_order < 1 or max_order < min_order or num_heads < 1 or table_size <= 0:
        raise ValueError("invalid n-gram hash parameters")

    eff_seed = (
        hy4_engram_layer_seed(seed, layer_idx, stride=layer_seed_stride)
        if layer_idx is not None
        else int(seed)
    )

    if eos_token_id is None:
        _, fn = _get_symbol(("mate_engram_hash_ngrams",))
        if fn is not None:
            n_query = seq_len - query_start
            n_orders = max_order - min_order + 1
            out = np.empty((n_query, n_orders, num_heads), dtype=np.int64)
            rc = int(
                fn(
                    _ptr_i64(tok_arr),
                    _ptr_i64(out),
                    seq_len,
                    query_start,
                    min_order,
                    max_order,
                    num_heads,
                    table_size,
                    int(eff_seed) & 0xFFFFFFFFFFFFFFFF,
                    int(pad_token),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_engram_hash_ngrams failed with rc={rc}")
            return out

    return _hash_ngrams_numpy(
        tok_arr,
        query_start,
        min_order,
        max_order,
        num_heads,
        table_size,
        eff_seed,
        pad_token,
        eos_token_id=eos_token_id,
    )


# NGQ2 / Q8_0 / Q4_0 / Q5_K / BF16 Encoders & Reference Decoders


def _build_signed_lut(lut_f32: np.ndarray) -> np.ndarray:
    lut = np.ascontiguousarray(lut_f32, dtype=np.float32).reshape(-1)
    if lut.size != HALF_TABLE_LEN:
        raise ValueError(f"expected 64-entry LUT, got {lut.size}")
    signed = np.zeros(128, dtype=np.float32)
    signed[:HALF_TABLE_LEN] = lut
    signed[HALF_TABLE_LEN:FULL_TABLE_LEN] = -lut[HALF_TABLE_LEN - 2 :: -1]
    return signed


def _decode_ngq2_tiles_numpy(
    packed_tiles: np.ndarray,
    scales_f32: np.ndarray,
    signed_lut: np.ndarray,
    tile_len: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> np.ndarray:
    """Vectorized NumPy decoder for 2-bit tail-biting NGQ2 tiles, bit-exact with Mojo."""
    n_tiles = int(packed_tiles.shape[0])
    m_bits = trellis_depth - 2
    q_mask = np.uint32((1 << trellis_depth) - 1)

    # Unpack little-endian 2-bit symbols: [n_tiles, tile_len]
    b = packed_tiles
    syms = np.empty((n_tiles, tile_len), dtype=np.uint32)
    syms[:, 0::4] = b & np.uint8(0x03)
    syms[:, 1::4] = (b >> np.uint8(2)) & np.uint8(0x03)
    syms[:, 2::4] = (b >> np.uint8(4)) & np.uint8(0x03)
    syms[:, 3::4] = (b >> np.uint8(6)) & np.uint8(0x03)

    # Prepend m_bits / 2 tail symbols so sliding window computes every state q_t in parallel.
    m_syms = m_bits // 2
    ext = np.concatenate([syms[:, tile_len - m_syms :], syms], axis=1)
    q = np.zeros((n_tiles, tile_len), dtype=np.uint32)
    for k in range(m_syms + 1):
        q |= ext[:, k : k + tile_len] << np.uint32(2 * k)
    q &= q_mask

    idx = (((q * np.uint32(a0)) & np.uint32(0xFFFF)) >> np.uint32(10)) + (
        ((q * np.uint32(a1)) & np.uint32(0xFFFF)) >> np.uint32(10)
    )
    vals = signed_lut[idx]
    return (vals * scales_f32[:, None]).astype(np.float32)


def _viterbi_encode_ngq2_numpy(
    w_tiles: np.ndarray,
    signed_lut: np.ndarray,
    tile_len: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> np.ndarray:
    """Pure-NumPy 2-pass tail-biting Viterbi encoder fallback for 2-bit NGQ2 tiles."""
    n_tiles = int(w_tiles.shape[0])
    n_states = 1 << trellis_depth
    m_bits = trellis_depth - 2
    n_surv = 1 << m_bits
    surv_mask = n_surv - 1

    q_all = np.arange(n_states, dtype=np.uint32)
    idx_all = (((q_all * np.uint32(a0)) & np.uint32(0xFFFF)) >> np.uint32(10)) + (
        ((q_all * np.uint32(a1)) & np.uint32(0xFFFF)) >> np.uint32(10)
    )
    state_vals = signed_lut[idx_all].reshape(n_surv, 4)

    next_s = np.arange(n_surv, dtype=np.int32)[:, None]
    d_arr = np.arange(4, dtype=np.int32)[None, :]
    prev_s_mat = ((next_s << 2) | d_arr) & surv_mask

    bytes_per_tile = tile_len // 4
    packed = np.zeros((n_tiles, bytes_per_tile), dtype=np.uint8)

    for ti in range(n_tiles):
        w = w_tiles[ti]
        rms = float(np.sqrt(np.mean(w * w)))
        if rms < 1e-8:
            rms = 1.0
        norm = w / np.float32(rms)

        cost = np.zeros(n_surv, dtype=np.float32)
        for t in range(tile_len):
            diff = norm[t] - state_vals
            cand = cost[prev_s_mat] + diff * diff
            cost = np.min(cand, axis=1)
        best_s = int(np.argmin(cost))

        cost = np.full(n_surv, 1e30, dtype=np.float32)
        cost[best_s] = 0.0
        bp = np.empty((tile_len, n_surv), dtype=np.uint8)
        for t in range(tile_len):
            diff = norm[t] - state_vals
            cand = cost[prev_s_mat] + diff * diff
            best_d = np.argmin(cand, axis=1)
            bp[t] = best_d.astype(np.uint8)
            cost = cand[np.arange(n_surv), best_d]

        syms = np.empty(tile_len, dtype=np.uint8)
        cur_s = best_s
        for t in range(tile_len - 1, -1, -1):
            d = int(bp[t, cur_s])
            q = (cur_s << 2) | d
            syms[t] = (q >> m_bits) & 3
            cur_s = q & surv_mask

        packed[ti] = (
            syms[0::4]
            | (syms[1::4] << np.uint8(2))
            | (syms[2::4] << np.uint8(4))
            | (syms[3::4] << np.uint8(6))
        )
    return packed


def encode_ngq2_rows(
    weights: np.ndarray | torch.Tensor,
    tile_len: int | None = None,
    trellis_depth: int = DEFAULT_TRELLIS_DEPTH,
    a0: int | None = None,
    a1: int | None = None,
    lut_f32: np.ndarray | None = None,
    beam_width: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode 2D float32 weights into NGQ2 contiguous row bytes ([codes][scales_f16])."""
    if isinstance(weights, torch.Tensor):
        w = np.ascontiguousarray(weights.detach().cpu().float().numpy(), dtype=np.float32)
    else:
        w = np.ascontiguousarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2D [num_rows, row_dim], got shape {w.shape}")

    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    tl = default_tile_len(row_dim) if tile_len is None else int(tile_len)
    row_stride = format_row_stride(ENGRAM_FMT_NGQ2, row_dim, tl)
    if a0 is None or a1 is None:
        sa0, sa1 = shifted_multipliers(trellis_depth, DEFAULT_A0, DEFAULT_A1)
    else:
        sa0, sa1 = int(a0) & 0xFFFF, int(a1) & 0xFFFF
    lut = default_ngq2_lut() if lut_f32 is None else np.ascontiguousarray(lut_f32, dtype=np.float32)

    meta = {
        "fmt": ENGRAM_FMT_NGQ2,
        "num_rows": num_rows,
        "row_dim": row_dim,
        "tile_len": tl,
        "row_stride": row_stride,
        "trellis_depth": int(trellis_depth),
        "a0": sa0,
        "a1": sa1,
        "lut_f32": lut.copy(),
    }

    rows_out = np.empty((num_rows, row_stride), dtype=np.uint8)
    _, fn = _get_symbol(("mate_engram_encode_ngq2_rows",))
    if fn is not None:
        rc = int(
            fn(
                _ptr_i64(w),
                _ptr_i64(lut),
                _ptr_i64(rows_out),
                num_rows,
                row_dim,
                tl,
                int(trellis_depth),
                sa0,
                sa1,
                int(beam_width),
            )
        )
        if rc != 0:
            raise RuntimeError(f"mate_engram_encode_ngq2_rows failed with rc={rc}")
        return rows_out, meta

    n_tiles_per_row = row_dim // tl
    total_tiles = num_rows * n_tiles_per_row
    code_bytes = tl // 4
    w_tiles = w.reshape(total_tiles, tl)
    signed_lut = _build_signed_lut(lut)

    # Reuse existing libmate.so CPTC Viterbi kernel if present; else pure-NumPy fallback.
    lib = _get_engram_lib()
    if lib is not None and hasattr(lib, "mate_cptc_encode_tiles"):
        packed_all = np.zeros((total_tiles, code_bytes), dtype=np.uint8)
        tmp_scales = np.zeros(total_tiles, dtype=np.float32)
        lib.mate_cptc_encode_tiles(
            _ptr_i64(w_tiles),
            _ptr_i64(lut),
            _ptr_i64(packed_all),
            _ptr_i64(tmp_scales),
            total_tiles,
            tl,
            2,
            int(trellis_depth),
            sa0,
            sa1,
            int(beam_width),
        )
    else:
        packed_all = _viterbi_encode_ngq2_numpy(
            w_tiles, signed_lut, tl, int(trellis_depth), sa0, sa1
        )

    # Least-squares optimal FP16 scale refit per tile (exact match with Mojo encoder).
    unit_dec = _decode_ngq2_tiles_numpy(
        packed_all,
        np.ones(total_tiles, dtype=np.float32),
        signed_lut,
        tl,
        int(trellis_depth),
        sa0,
        sa1,
    )
    dot_wq = np.sum(w_tiles * unit_dec, axis=1, dtype=np.float32)
    dot_qq = np.sum(unit_dec * unit_dec, axis=1, dtype=np.float32)
    dot_ww = np.sum(w_tiles * w_tiles, axis=1, dtype=np.float32)
    opt_scale = np.where((dot_ww > 1e-16) & (dot_qq > 1e-12), dot_wq / np.maximum(dot_qq, 1e-12), 0.0)
    opt_scale = np.clip(opt_scale, -65504.0, 65504.0).astype(np.float16)

    row_code_bytes = n_tiles_per_row * code_bytes
    rows_out[:, :row_code_bytes] = packed_all.reshape(num_rows, row_code_bytes)
    rows_out[:, row_code_bytes:] = opt_scale.reshape(num_rows, n_tiles_per_row).view(np.uint8)
    return rows_out, meta


def encode_gaterq1_rows(
    weights: np.ndarray | torch.Tensor,
    tile_len: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode 2D float32 weights into GateRQ 1-bit contiguous row bytes ([packed_1b][scales_f16])."""
    if isinstance(weights, torch.Tensor):
        w = np.ascontiguousarray(weights.detach().cpu().float().numpy(), dtype=np.float32)
    else:
        w = np.ascontiguousarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2D [num_rows, row_dim], got shape {w.shape}")

    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    tl = default_tile_len(row_dim) if tile_len is None else int(tile_len)
    row_stride = format_row_stride(ENGRAM_FMT_GATERQ1, row_dim, tl)
    n_tiles = row_dim // tl
    code_bytes = tl // 8
    row_code_bytes = n_tiles * code_bytes

    w_tiles = w.reshape(num_rows, n_tiles, tl)
    # L2-optimal symmetric 1-bit scale per tile is mean(|w|).
    scales_f32 = np.mean(np.abs(w_tiles), axis=2, dtype=np.float32)
    scales_f16 = np.clip(scales_f32, 0.0, 65504.0).astype("<f2")
    bits = (w_tiles >= np.float32(0.0)).astype(np.uint8)
    packed = np.packbits(bits, axis=2, bitorder="little")

    rows_out = np.empty((num_rows, row_stride), dtype=np.uint8)
    rows_out[:, :row_code_bytes] = packed.reshape(num_rows, row_code_bytes)
    rows_out[:, row_code_bytes:] = scales_f16.reshape(num_rows, n_tiles).view(np.uint8)

    meta = {
        "fmt": ENGRAM_FMT_GATERQ1,
        "num_rows": num_rows,
        "row_dim": row_dim,
        "tile_len": tl,
        "row_stride": row_stride,
    }
    return rows_out, meta


def encode_q8_0_rows(weights: np.ndarray | torch.Tensor) -> np.ndarray:
    """Encode 2D float32 weights into GGML Q8_0 row bytes (34 bytes per 32 elements)."""
    w = np.ascontiguousarray(
        weights.detach().cpu().float().numpy() if isinstance(weights, torch.Tensor) else weights,
        dtype=np.float32,
    )
    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    if row_dim % 32 != 0:
        raise ValueError(f"Q8_0 requires row_dim % 32 == 0, got {row_dim}")
    nb = row_dim // 32
    blocks = w.reshape(num_rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    d_f16 = np.clip(amax / 127.0, 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.maximum(d_f32, 1e-30), 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, :, None]), -127, 127).astype(np.int8)

    out = np.empty((num_rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = d_f16.view(np.uint8).reshape(num_rows, nb, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.reshape(num_rows, nb * 34)


def encode_q4_0_rows(weights: np.ndarray | torch.Tensor) -> np.ndarray:
    """Encode 2D float32 weights into GGML Q4_0 row bytes (18 bytes per 32 elements)."""
    w = np.ascontiguousarray(
        weights.detach().cpu().float().numpy() if isinstance(weights, torch.Tensor) else weights,
        dtype=np.float32,
    )
    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    if row_dim % 32 != 0:
        raise ValueError(f"Q4_0 requires row_dim % 32 == 0, got {row_dim}")
    nb = row_dim // 32
    blocks = w.reshape(num_rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    d_f16 = np.clip(amax / 7.0, 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.maximum(d_f32, 1e-30), 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    packed = (q[:, :, :16] & np.uint8(0x0F)) | ((q[:, :, 16:] & np.uint8(0x0F)) << np.uint8(4))

    out = np.empty((num_rows, nb, 18), dtype=np.uint8)
    out[:, :, :2] = d_f16.view(np.uint8).reshape(num_rows, nb, 2)
    out[:, :, 2:] = packed
    return out.reshape(num_rows, nb * 18)


def encode_q5_k_rows(weights: np.ndarray | torch.Tensor) -> np.ndarray:
    """Encode 2D float32 weights into GGML Q5_K row bytes (176 bytes per 256 elements)."""
    w = np.ascontiguousarray(
        weights.detach().cpu().float().numpy() if isinstance(weights, torch.Tensor) else weights,
        dtype=np.float32,
    )
    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    if row_dim % 256 != 0:
        raise ValueError(f"Q5_K requires row_dim % 256 == 0, got {row_dim}")
    n_sb = row_dim // 256
    out = np.zeros((num_rows, n_sb, 176), dtype=np.uint8)

    for r in range(num_rows):
        for sb in range(n_sb):
            blk = w[r, sb * 256 : (sb + 1) * 256].reshape(8, 32)
            mins = np.minimum(np.min(blk, axis=1), 0.0)
            maxs = np.maximum(np.max(blk, axis=1), 0.0)
            spans = maxs - mins
            sub_scales = spans / 31.0
            sub_mins = -mins

            max_sc = float(np.max(sub_scales))
            max_mn = float(np.max(sub_mins))
            d_f16 = np.float16(min(max_sc / 63.0, 65504.0)) if max_sc > 0.0 else np.float16(0.0)
            dmin_f16 = np.float16(min(max_mn / 63.0, 65504.0)) if max_mn > 0.0 else np.float16(0.0)
            d_f32 = float(d_f16)
            dmin_f32 = float(dmin_f16)

            sc_q = (
                np.clip(np.rint(sub_scales / d_f32), 0, 63).astype(np.uint8)
                if d_f32 > 0.0
                else np.zeros(8, dtype=np.uint8)
            )
            mn_q = (
                np.clip(np.rint(sub_mins / dmin_f32), 0, 63).astype(np.uint8)
                if dmin_f32 > 0.0
                else np.zeros(8, dtype=np.uint8)
            )

            scales_buf = np.zeros(12, dtype=np.uint8)
            for j in range(4):
                scales_buf[j] = sc_q[j] & np.uint8(63)
                scales_buf[j + 4] = mn_q[j] & np.uint8(63)
            for j in range(4, 8):
                scales_buf[j + 4] = (sc_q[j] & np.uint8(0x0F)) | ((mn_q[j] & np.uint8(0x0F)) << np.uint8(4))
                scales_buf[j - 4] |= ((sc_q[j] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(6)
                scales_buf[j] |= ((mn_q[j] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(6)

            qh = np.zeros(32, dtype=np.uint8)
            qs = np.zeros(128, dtype=np.uint8)
            for chunk in range(4):
                j0 = 2 * chunk
                j1 = 2 * chunk + 1
                s0 = d_f32 * float(sc_q[j0])
                m0 = dmin_f32 * float(mn_q[j0])
                s1 = d_f32 * float(sc_q[j1])
                m1 = dmin_f32 * float(mn_q[j1])
                q0 = (
                    np.clip(np.rint((blk[j0] + m0) / s0), 0, 31).astype(np.uint8)
                    if s0 > 0.0
                    else np.zeros(32, dtype=np.uint8)
                )
                q1 = (
                    np.clip(np.rint((blk[j1] + m1) / s1), 0, 31).astype(np.uint8)
                    if s1 > 0.0
                    else np.zeros(32, dtype=np.uint8)
                )
                qs[chunk * 32 : (chunk + 1) * 32] = (q0 & np.uint8(0x0F)) | (
                    (q1 & np.uint8(0x0F)) << np.uint8(4)
                )
                qh |= ((q0 >> np.uint8(4)) & np.uint8(1)) << np.uint8(j0)
                qh |= ((q1 >> np.uint8(4)) & np.uint8(1)) << np.uint8(j1)

            dst = out[r, sb]
            dst[0:2] = np.array([d_f16], dtype=np.float16).view(np.uint8)
            dst[2:4] = np.array([dmin_f16], dtype=np.float16).view(np.uint8)
            dst[4:16] = scales_buf
            dst[16:48] = qh
            dst[48:176] = qs
    return out.reshape(num_rows, n_sb * 176)


def encode_bf16_rows(weights: np.ndarray | torch.Tensor) -> np.ndarray:
    """Encode 2D weights into raw contiguous BF16 row bytes."""
    if isinstance(weights, torch.Tensor):
        w = np.ascontiguousarray(weights.detach().cpu().float().numpy(), dtype=np.float32)
    else:
        w = np.ascontiguousarray(weights, dtype=np.float32)
    num_rows, row_dim = int(w.shape[0]), int(w.shape[1])
    u16 = f32_to_bf16_u16(w)
    return u16.view(np.uint8).reshape(num_rows, row_dim * 2)


def _decode_rows_numpy_f32(
    raw_rows: np.ndarray,
    fmt: int,
    row_dim: int,
    tile_len: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    signed_lut: np.ndarray | None,
) -> np.ndarray:
    ng = int(raw_rows.shape[0])
    if ng == 0:
        return np.empty((0, row_dim), dtype=np.float32)

    if fmt == ENGRAM_FMT_NGQ2:
        assert signed_lut is not None
        n_tiles = row_dim // tile_len
        code_bytes = tile_len // 4
        row_code_bytes = n_tiles * code_bytes
        packed = raw_rows[:, :row_code_bytes].reshape(ng * n_tiles, code_bytes)
        scales_u8 = np.ascontiguousarray(raw_rows[:, row_code_bytes : row_code_bytes + n_tiles * 2])
        scales = scales_u8.view(np.float16).reshape(ng * n_tiles).astype(np.float32)
        dec = _decode_ngq2_tiles_numpy(packed, scales, signed_lut, tile_len, trellis_depth, a0, a1)
        return dec.reshape(ng, row_dim)

    if fmt == ENGRAM_FMT_Q8_0:
        nb = row_dim // 32
        blks = raw_rows[:, : nb * 34].reshape(ng, nb, 34)
        d = np.ascontiguousarray(blks[:, :, :2]).view(np.float16).reshape(ng, nb, 1).astype(np.float32)
        qs = blks[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(ng, row_dim)

    if fmt == ENGRAM_FMT_Q4_0:
        nb = row_dim // 32
        blks = raw_rows[:, : nb * 18].reshape(ng, nb, 18)
        d = np.ascontiguousarray(blks[:, :, :2]).view(np.float16).reshape(ng, nb, 1).astype(np.float32)
        qs = blks[:, :, 2:]
        lo = ((qs & np.uint8(0x0F)).astype(np.float32) - np.float32(8.0)) * d
        hi = ((qs >> np.uint8(4)).astype(np.float32) - np.float32(8.0)) * d
        return np.concatenate([lo, hi], axis=2).reshape(ng, row_dim)

    if fmt == ENGRAM_FMT_Q5_K:
        n_sb = row_dim // 256
        out = np.empty((ng, n_sb, 256), dtype=np.float32)
        sbs = raw_rows[:, : n_sb * 176].reshape(ng, n_sb, 176)
        d = np.ascontiguousarray(sbs[:, :, 0:2]).view(np.float16).reshape(ng, n_sb).astype(np.float32)
        dmin = np.ascontiguousarray(sbs[:, :, 2:4]).view(np.float16).reshape(ng, n_sb).astype(np.float32)
        scales = sbs[:, :, 4:16]
        qh = sbs[:, :, 16:48]
        qs = sbs[:, :, 48:176]

        sc = np.empty((ng, n_sb, 8), dtype=np.float32)
        mn = np.empty((ng, n_sb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, :, j] = (scales[:, :, j] & np.uint8(63)).astype(np.float32)
            mn[:, :, j] = (scales[:, :, j + 4] & np.uint8(63)).astype(np.float32)
        for j in range(4, 8):
            s8 = scales[:, :, j + 4]
            sc[:, :, j] = (
                (s8 & np.uint8(0x0F)) | ((scales[:, :, j - 4] >> np.uint8(6)) << np.uint8(4))
            ).astype(np.float32)
            mn[:, :, j] = (
                (s8 >> np.uint8(4)) | ((scales[:, :, j] >> np.uint8(6)) << np.uint8(4))
            ).astype(np.float32)

        for chunk in range(4):
            j0 = 2 * chunk
            j1 = 2 * chunk + 1
            raw_q = qs[:, :, chunk * 32 : (chunk + 1) * 32]
            h0 = ((qh >> np.uint8(j0)) & np.uint8(1)) << np.uint8(4)
            h1 = ((qh >> np.uint8(j1)) & np.uint8(1)) << np.uint8(4)
            q0 = ((raw_q & np.uint8(0x0F)) | h0).astype(np.float32)
            q1 = ((raw_q >> np.uint8(4)) | h1).astype(np.float32)
            d0 = (d * sc[:, :, j0])[:, :, None]
            m0 = (dmin * mn[:, :, j0])[:, :, None]
            d1 = (d * sc[:, :, j1])[:, :, None]
            m1 = (dmin * mn[:, :, j1])[:, :, None]
            out[:, :, chunk * 64 : chunk * 64 + 32] = d0 * q0 - m0
            out[:, :, chunk * 64 + 32 : chunk * 64 + 64] = d1 * q1 - m1
        return out.reshape(ng, row_dim)

    if fmt == ENGRAM_FMT_BF16:
        u16 = np.ascontiguousarray(raw_rows[:, : row_dim * 2]).view(np.uint16).reshape(ng, row_dim)
        return bf16_u16_to_f32(u16)

    if fmt == ENGRAM_FMT_GATERQ1:
        n_tiles = row_dim // tile_len
        code_bytes = tile_len // 8
        row_code_bytes = n_tiles * code_bytes
        packed = np.ascontiguousarray(raw_rows[:, :row_code_bytes]).reshape(ng, n_tiles, code_bytes)
        scales = (
            np.ascontiguousarray(raw_rows[:, row_code_bytes : row_code_bytes + n_tiles * 2])
            .view("<f2")
            .reshape(ng, n_tiles, 1)
            .astype(np.float32)
        )
        bits = np.unpackbits(packed, axis=2, bitorder="little")
        signs = np.where(bits != 0, np.float32(1.0), np.float32(-1.0))
        out = np.where(scales == np.float32(0.0), np.float32(0.0), signs * scales)
        return out.reshape(ng, row_dim)

    raise ValueError(f"unsupported format: {fmt}")


# NGQ2Table 4 KiB-Aligned Container (RAM / mmap / pread-io_uring)


class NGQ2Table:
    """4 KiB-aligned Engram/PLE embedding table supporting NGQ2, Q8_0, Q4_0, Q5_K, and BF16."""

    def __init__(
        self,
        *,
        fmt: int,
        num_rows: int,
        row_dim: int,
        tile_len: int,
        row_stride: int,
        trellis_depth: int,
        a0: int,
        a1: int,
        lut_f32: np.ndarray,
        data: np.ndarray | None = None,
        fd: int = -1,
        data_offset: int = ENGRAM_HEADER_SIZE,
        mmap_obj: mmap.mmap | None = None,
        mode: str = "ram",
    ) -> None:
        self.fmt = int(fmt)
        self.num_rows = int(num_rows)
        self.row_dim = int(row_dim)
        self.tile_len = int(tile_len)
        self.row_stride = int(row_stride)
        self.trellis_depth = int(trellis_depth)
        self.a0 = int(a0) & 0xFFFF
        self.a1 = int(a1) & 0xFFFF
        self.lut_f32 = np.ascontiguousarray(lut_f32, dtype=np.float32).reshape(HALF_TABLE_LEN)
        self._signed_lut = _build_signed_lut(self.lut_f32)
        self._data = data
        self._fd = int(fd)
        self.data_offset = int(data_offset)
        self._mmap = mmap_obj
        self.mode = mode
        self._closed = False

    @property
    def shape(self) -> tuple[int, int]:
        return (self.num_rows, self.row_dim)

    @property
    def bits_per_param(self) -> float:
        return float(self.row_stride * 8) / float(self.row_dim)

    @property
    def compression_ratio_vs_bf16(self) -> float:
        return 16.0 / self.bits_per_param

    @property
    def data_nbytes(self) -> int:
        return self.num_rows * self.row_stride

    @property
    def total_nbytes(self) -> int:
        return ENGRAM_HEADER_SIZE + self.data_nbytes

    @classmethod
    def from_weights(
        cls,
        weights: np.ndarray | torch.Tensor,
        fmt: int = ENGRAM_FMT_NGQ2,
        tile_len: int | None = None,
        trellis_depth: int = DEFAULT_TRELLIS_DEPTH,
        beam_width: int = 0,
        lut_f32: np.ndarray | None = None,
    ) -> "NGQ2Table":
        """Quantize a 2D weight matrix into an in-memory NGQ2Table."""
        if isinstance(weights, torch.Tensor):
            w = np.ascontiguousarray(weights.detach().cpu().float().numpy(), dtype=np.float32)
        else:
            w = np.ascontiguousarray(weights, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"weights must be 2D, got shape {w.shape}")
        num_rows, row_dim = int(w.shape[0]), int(w.shape[1])

        if fmt == ENGRAM_FMT_NGQ2:
            rows_u8, meta = encode_ngq2_rows(
                w,
                tile_len=tile_len,
                trellis_depth=trellis_depth,
                lut_f32=lut_f32,
                beam_width=beam_width,
            )
            return cls(
                fmt=ENGRAM_FMT_NGQ2,
                num_rows=meta["num_rows"],
                row_dim=meta["row_dim"],
                tile_len=meta["tile_len"],
                row_stride=meta["row_stride"],
                trellis_depth=meta["trellis_depth"],
                a0=meta["a0"],
                a1=meta["a1"],
                lut_f32=meta["lut_f32"],
                data=np.ascontiguousarray(rows_u8, dtype=np.uint8),
                mode="ram",
            )

        lut = default_ngq2_lut() if lut_f32 is None else np.ascontiguousarray(lut_f32, dtype=np.float32)
        sa0, sa1 = shifted_multipliers(trellis_depth, DEFAULT_A0, DEFAULT_A1)
        if fmt == ENGRAM_FMT_GATERQ1:
            rows_u8, meta = encode_gaterq1_rows(w, tile_len=tile_len)
            return cls(
                fmt=ENGRAM_FMT_GATERQ1,
                num_rows=meta["num_rows"],
                row_dim=meta["row_dim"],
                tile_len=meta["tile_len"],
                row_stride=meta["row_stride"],
                trellis_depth=trellis_depth,
                a0=sa0,
                a1=sa1,
                lut_f32=lut,
                data=np.ascontiguousarray(rows_u8, dtype=np.uint8),
                mode="ram",
            )

        tl = 256 if tile_len is None else int(tile_len)
        if fmt == ENGRAM_FMT_Q8_0:
            rows_u8 = encode_q8_0_rows(w)
        elif fmt == ENGRAM_FMT_Q4_0:
            rows_u8 = encode_q4_0_rows(w)
        elif fmt == ENGRAM_FMT_Q5_K:
            rows_u8 = encode_q5_k_rows(w)
        elif fmt == ENGRAM_FMT_BF16:
            rows_u8 = encode_bf16_rows(w)
        else:
            raise ValueError(f"unsupported format: {fmt}")

        row_stride = format_row_stride(fmt, row_dim, tl)
        return cls(
            fmt=fmt,
            num_rows=num_rows,
            row_dim=row_dim,
            tile_len=tl,
            row_stride=row_stride,
            trellis_depth=trellis_depth,
            a0=sa0,
            a1=sa1,
            lut_f32=lut,
            data=np.ascontiguousarray(rows_u8, dtype=np.uint8),
            mode="ram",
        )

    def _serialize_header(self) -> bytes:
        hdr = bytearray(ENGRAM_HEADER_SIZE)
        _HEADER_STRUCT.pack_into(
            hdr,
            0,
            ENGRAM_MAGIC,
            ENGRAM_VERSION,
            self.fmt,
            self.num_rows,
            self.row_dim,
            self.tile_len,
            self.row_stride,
            self.trellis_depth,
            self.a0,
            self.a1,
            ENGRAM_HEADER_SIZE,
            0,
            0,
        )
        lut_bytes = np.ascontiguousarray(self.lut_f32, dtype="<f4").tobytes()
        off = _HEADER_STRUCT.size
        hdr[off : off + len(lut_bytes)] = lut_bytes
        return bytes(hdr)

    def save(self, path: str | Path) -> Path:
        """Write 4 KiB-aligned container file (header + packed rows)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        hdr = self._serialize_header()
        with open(out_path, "wb") as f:
            f.write(hdr)
            if self._data is not None:
                f.write(memoryview(self._data))
            elif self._fd >= 0:
                chunk_rows = max(1, (4 * 1024 * 1024) // max(1, self.row_stride))
                for start in range(0, self.num_rows, chunk_rows):
                    count = min(chunk_rows, self.num_rows - start)
                    nbytes = count * self.row_stride
                    buf = os.pread(self._fd, nbytes, self.data_offset + start * self.row_stride)
                    if len(buf) != nbytes:
                        raise IOError("short pread while saving NGQ2Table")
                    f.write(buf)
            else:
                raise RuntimeError("NGQ2Table has neither memory buffer nor open fd")
        return out_path

    @classmethod
    def open(cls, path: str | Path, mode: str = "mmap") -> "NGQ2Table":
        """Open a saved NGQ2Table in 'mmap', 'pread', or 'ram' mode."""
        if mode not in ("mmap", "pread", "ram"):
            raise ValueError(f"mode must be 'mmap', 'pread', or 'ram', got {mode!r}")
        p = Path(path)
        fd = os.open(str(p), os.O_RDONLY)
        try:
            hdr = os.pread(fd, ENGRAM_HEADER_SIZE, 0)
            if len(hdr) < ENGRAM_HEADER_SIZE:
                raise ValueError(f"truncated NGQ2Table header ({len(hdr)} bytes)")
            (
                magic,
                version,
                fmt,
                num_rows,
                row_dim,
                tile_len,
                row_stride,
                trellis_depth,
                a0,
                a1,
                data_offset,
                _flags,
                _reserved,
            ) = _HEADER_STRUCT.unpack_from(hdr, 0)
            if magic != ENGRAM_MAGIC:
                raise ValueError(f"bad NGQ2Table magic: {magic!r}")
            if version != ENGRAM_VERSION:
                raise ValueError(f"unsupported NGQ2Table version: {version}")
            if data_offset % ENGRAM_HEADER_SIZE != 0:
                raise ValueError(f"data_offset={data_offset} is not 4 KiB aligned")

            off = _HEADER_STRUCT.size
            lut_f32 = np.frombuffer(hdr, dtype="<f4", count=HALF_TABLE_LEN, offset=off).copy()
            expected_bytes = int(num_rows) * int(row_stride)
            file_size = os.fstat(fd).st_size
            if file_size < int(data_offset) + expected_bytes:
                raise ValueError(
                    f"NGQ2Table file truncated: {file_size} < {int(data_offset) + expected_bytes}"
                )

            if mode == "pread":
                return cls(
                    fmt=fmt,
                    num_rows=num_rows,
                    row_dim=row_dim,
                    tile_len=tile_len,
                    row_stride=row_stride,
                    trellis_depth=trellis_depth,
                    a0=a0,
                    a1=a1,
                    lut_f32=lut_f32,
                    data=None,
                    fd=fd,
                    data_offset=data_offset,
                    mmap_obj=None,
                    mode="pread",
                )

            if mode == "mmap":
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                os.close(fd)
                fd = -1
                data_view = np.frombuffer(
                    mm, dtype=np.uint8, count=expected_bytes, offset=int(data_offset)
                ).reshape(int(num_rows), int(row_stride))
                return cls(
                    fmt=fmt,
                    num_rows=num_rows,
                    row_dim=row_dim,
                    tile_len=tile_len,
                    row_stride=row_stride,
                    trellis_depth=trellis_depth,
                    a0=a0,
                    a1=a1,
                    lut_f32=lut_f32,
                    data=data_view,
                    fd=-1,
                    data_offset=data_offset,
                    mmap_obj=mm,
                    mode="mmap",
                )

            raw = os.pread(fd, expected_bytes, int(data_offset))
            os.close(fd)
            fd = -1
            data_arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(int(num_rows), int(row_stride))
            return cls(
                fmt=fmt,
                num_rows=num_rows,
                row_dim=row_dim,
                tile_len=tile_len,
                row_stride=row_stride,
                trellis_depth=trellis_depth,
                a0=a0,
                a1=a1,
                lut_f32=lut_f32,
                data=data_arr,
                fd=-1,
                data_offset=data_offset,
                mmap_obj=None,
                mode="ram",
            )
        except Exception:
            if fd >= 0:
                os.close(fd)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._data = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "NGQ2Table":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read_raw_rows(self, idx: np.ndarray) -> np.ndarray:
        ng = int(idx.shape[0])
        if ng == 0:
            return np.empty((0, self.row_stride), dtype=np.uint8)
        if np.any(idx < 0) or np.any(idx >= self.num_rows):
            raise IndexError("row index out of bounds")
        if self._data is not None:
            return np.ascontiguousarray(self._data[idx], dtype=np.uint8)
        if self._fd >= 0:
            buf = np.empty((ng, self.row_stride), dtype=np.uint8)
            for i in range(ng):
                off = self.data_offset + int(idx[i]) * self.row_stride
                chunk = os.pread(self._fd, self.row_stride, off)
                if len(chunk) != self.row_stride:
                    raise IOError(f"short pread at row {int(idx[i])}")
                buf[i] = np.frombuffer(chunk, dtype=np.uint8)
            return buf
        raise RuntimeError("NGQ2Table is closed")

    def gather_f32(
        self,
        row_indices: Sequence[int] | np.ndarray | torch.Tensor,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Gather and dequantize selected rows into contiguous float32 [N, row_dim]."""
        if self._closed:
            raise RuntimeError("NGQ2Table is closed")
        if isinstance(row_indices, torch.Tensor):
            idx = np.ascontiguousarray(row_indices.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            idx = np.ascontiguousarray(np.asarray(row_indices, dtype=np.int64)).reshape(-1)
        ng = int(idx.shape[0])
        if out is None:
            dst = np.empty((ng, self.row_dim), dtype=np.float32)
        else:
            dst = out
            if dst.dtype != np.float32 or not dst.flags["C_CONTIGUOUS"] or dst.shape != (ng, self.row_dim):
                raise ValueError(f"out must be C-contiguous float32 with shape {(ng, self.row_dim)}")
        if ng == 0:
            return dst

        _, fn = _get_symbol(("mate_engram_gather_decode_f32", "mate_engram_gather_f32"))
        if fn is not None:
            tbl_ptr = _ptr_i64(self._data) if self._data is not None else 0
            fd_arg = -1 if self._data is not None else self._fd
            rc = int(
                fn(
                    self.fmt,
                    tbl_ptr,
                    fd_arg,
                    self.data_offset,
                    _ptr_i64(idx),
                    ng,
                    self.num_rows,
                    self.row_dim,
                    self.row_stride,
                    self.tile_len,
                    self.trellis_depth,
                    self.a0,
                    self.a1,
                    _ptr_i64(self.lut_f32),
                    _ptr_i64(dst),
                )
            )
            if rc == 0:
                return dst
            if not (rc == -3 and self.fmt == ENGRAM_FMT_GATERQ1):
                raise RuntimeError(f"mate_engram_gather_decode_f32 failed with rc={rc}")

        raw = self._read_raw_rows(idx)
        dec = _decode_rows_numpy_f32(
            raw,
            self.fmt,
            self.row_dim,
            self.tile_len,
            self.trellis_depth,
            self.a0,
            self.a1,
            self._signed_lut,
        )
        dst[...] = dec
        return dst

    def gather_bf16_u16(
        self,
        row_indices: Sequence[int] | np.ndarray | torch.Tensor,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Gather and dequantize selected rows into contiguous BF16 uint16 bits [N, row_dim]."""
        if self._closed:
            raise RuntimeError("NGQ2Table is closed")
        if isinstance(row_indices, torch.Tensor):
            idx = np.ascontiguousarray(row_indices.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            idx = np.ascontiguousarray(np.asarray(row_indices, dtype=np.int64)).reshape(-1)
        ng = int(idx.shape[0])
        if out is None:
            dst = np.empty((ng, self.row_dim), dtype=np.uint16)
        else:
            dst = out
            if dst.dtype != np.uint16 or not dst.flags["C_CONTIGUOUS"] or dst.shape != (ng, self.row_dim):
                raise ValueError(f"out must be C-contiguous uint16 with shape {(ng, self.row_dim)}")
        if ng == 0:
            return dst

        _, fn = _get_symbol(("mate_engram_gather_decode_bf16", "mate_engram_gather_bf16"))
        if fn is not None:
            tbl_ptr = _ptr_i64(self._data) if self._data is not None else 0
            fd_arg = -1 if self._data is not None else self._fd
            rc = int(
                fn(
                    self.fmt,
                    tbl_ptr,
                    fd_arg,
                    self.data_offset,
                    _ptr_i64(idx),
                    ng,
                    self.num_rows,
                    self.row_dim,
                    self.row_stride,
                    self.tile_len,
                    self.trellis_depth,
                    self.a0,
                    self.a1,
                    _ptr_i64(self.lut_f32),
                    _ptr_i64(dst),
                )
            )
            if rc == 0:
                return dst
            if not (rc == -3 and self.fmt == ENGRAM_FMT_GATERQ1):
                raise RuntimeError(f"mate_engram_gather_decode_bf16 failed with rc={rc}")

        raw = self._read_raw_rows(idx)
        if self.fmt == ENGRAM_FMT_BF16:
            dst[...] = np.ascontiguousarray(raw[:, : self.row_dim * 2]).view(np.uint16).reshape(
                ng, self.row_dim
            )
            return dst
        dec_f32 = _decode_rows_numpy_f32(
            raw,
            self.fmt,
            self.row_dim,
            self.tile_len,
            self.trellis_depth,
            self.a0,
            self.a1,
            self._signed_lut,
        )
        dst[...] = f32_to_bf16_u16(dec_f32)
        return dst

    def gather_bf16(
        self,
        row_indices: Sequence[int] | np.ndarray | torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather and dequantize selected rows into a CPU torch.bfloat16 tensor [N, row_dim]."""
        if out is not None:
            if out.dtype != torch.bfloat16 or out.device.type != "cpu" or not out.is_contiguous():
                raise ValueError("out must be a contiguous CPU torch.bfloat16 tensor")
            u16_view = _bf16_tensor_as_u16(out)
            self.gather_bf16_u16(row_indices, out=u16_view)
            return out
        u16 = self.gather_bf16_u16(row_indices)
        return _u16_as_bf16_tensor(u16)


# GPU / CPU Hot-Row LRU Cache


class EngramHotRowCache:
    """Vectorized hot-row LRU cache residing on GPU VRAM (or CPU) with pin-safe eviction."""

    _FLAT_MAP_MAX_ROWS = 4_000_000

    def __init__(
        self,
        num_table_rows: int,
        row_dim: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        max_bytes: int = 1024 * 1024 * 1024,
        max_rows: int | None = None,
    ) -> None:
        self.num_table_rows = int(num_table_rows)
        self.row_dim = int(row_dim)
        self.device = torch.device(device)
        self.dtype = dtype
        elem_bytes = 2 if dtype == torch.bfloat16 else 4
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported cache dtype: {dtype}")
        row_bytes = self.row_dim * elem_bytes

        if max_rows is not None:
            cap = max(1, int(max_rows))
        else:
            cap = max(1, int(max_bytes) // max(1, row_bytes))
        self.capacity = min(cap, max(1, self.num_table_rows))
        self.vram_bytes = self.capacity * row_bytes

        self.values = torch.empty((self.capacity, self.row_dim), dtype=self.dtype, device=self.device)
        self.slot_to_row = np.full(self.capacity, -1, dtype=np.int64)
        self.slot_last_used = np.zeros(self.capacity, dtype=np.int64)
        self.slot_pins = np.zeros(self.capacity, dtype=np.int32)
        self._n_used = 0
        self._step = 0

        self._use_flat = self.num_table_rows <= self._FLAT_MAP_MAX_ROWS
        if self._use_flat:
            self._row_to_slot_arr: np.ndarray | None = np.full(
                self.num_table_rows, -1, dtype=np.int32
            )
            self._row_to_slot_dict: dict[int, int] = {}
        else:
            self._row_to_slot_arr = None
            self._row_to_slot_dict = {}

        self._use_cuda_pin = bool(self.device.type == "cuda" and torch.cuda.is_available())
        self._pinned_slot_cap = 256
        self._pinned_slot_ring: torch.Tensor | None = (
            torch.empty((4, self._pinned_slot_cap), dtype=torch.long, device="cpu", pin_memory=True)
            if self._use_cuda_pin
            else None
        )
        self._pinned_slot_cursor = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def occupancy(self) -> int:
        return self._n_used

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / float(total) if total > 0 else 0.0

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def clear(self) -> None:
        self.slot_to_row.fill(-1)
        self.slot_last_used.fill(0)
        self.slot_pins.fill(0)
        self._n_used = 0
        self._step = 0
        if self._row_to_slot_arr is not None:
            self._row_to_slot_arr.fill(-1)
        self._row_to_slot_dict.clear()
        self.reset_stats()

    def _lookup_slots_raw(self, rows: np.ndarray) -> np.ndarray:
        if self._row_to_slot_arr is not None:
            return self._row_to_slot_arr[rows].astype(np.int64, copy=False)
        d = self._row_to_slot_dict
        return np.fromiter((d.get(int(r), -1) for r in rows), dtype=np.int64, count=rows.size)

    def _set_mapping(self, row: int, slot: int) -> None:
        if self._row_to_slot_arr is not None:
            self._row_to_slot_arr[row] = np.int32(slot)
        else:
            if slot < 0:
                self._row_to_slot_dict.pop(row, None)
            else:
                self._row_to_slot_dict[row] = slot

    def lookup_and_pin(self, unique_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Classify unique_rows into cached hit slots (pinned) and missed row ids."""
        self._step += 1
        slots = self._lookup_slots_raw(unique_rows)
        hit_mask = slots >= 0
        hit_slots = slots[hit_mask]
        miss_rows = unique_rows[~hit_mask]

        if hit_slots.size > 0:
            self.slot_last_used[hit_slots] = self._step
            self.slot_pins[hit_slots] += 1

        return hit_slots, miss_rows

    def record_access_stats(self, all_rows: np.ndarray, hit_unique_set: set[int]) -> None:
        if all_rows.size == 0:
            return
        if not hit_unique_set:
            self.misses += int(all_rows.size)
            return
        if self._row_to_slot_arr is not None:
            slots = self._row_to_slot_arr[all_rows]
            h = int(np.count_nonzero(slots >= 0))
            self.hits += h
            self.misses += int(all_rows.size) - h
        else:
            h = sum(1 for r in all_rows.tolist() if r in hit_unique_set)
            self.hits += h
            self.misses += int(all_rows.size) - h

    def unpin_slots(self, slots: np.ndarray) -> None:
        if slots.size > 0:
            self.slot_pins[slots] = np.maximum(self.slot_pins[slots] - 1, 0)

    def _alloc_slots(self, count: int) -> np.ndarray:
        """Allocate up to count distinct free or unpinned LRU slots."""
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        out: list[int] = []
        prev_used = self._n_used

        free_avail = self.capacity - self._n_used
        if free_avail > 0:
            take = min(count, free_avail)
            for _ in range(take):
                out.append(self._n_used)
                self._n_used += 1

        need_evict = count - len(out)
        if need_evict > 0 and prev_used > 0:
            unpinned = np.flatnonzero(self.slot_pins[:prev_used] == 0)
            if unpinned.size > 0:
                take = min(need_evict, int(unpinned.size))
                ages = self.slot_last_used[unpinned]
                if take < int(unpinned.size):
                    victim_local = np.argpartition(ages, take - 1)[:take]
                    victims = unpinned[victim_local]
                else:
                    victims = unpinned
                for s in victims.tolist():
                    old_r = int(self.slot_to_row[s])
                    if old_r >= 0:
                        self._set_mapping(old_r, -1)
                        self.evictions += 1
                    self.slot_to_row[s] = -1
                    out.append(s)
        return np.asarray(out, dtype=np.int64)

    def insert_rows(self, miss_rows: np.ndarray, miss_values: torch.Tensor) -> dict[int, int]:
        """Insert missed rows into cache slots; returns map for rows that did not fit (if any)."""
        if miss_rows.size == 0:
            return {}
        self._step += 1

        # Deduplicate against rows that may have been inserted by an earlier in-flight prefetch.
        cur_slots = self._lookup_slots_raw(miss_rows)
        already = cur_slots >= 0
        if np.any(already):
            self.slot_last_used[cur_slots[already]] = self._step
        need_idx = np.flatnonzero(~already)
        if need_idx.size == 0:
            return {}

        to_insert_rows = miss_rows[need_idx]
        slots = self._alloc_slots(int(to_insert_rows.size))
        n_fit = int(slots.size)
        overflow: dict[int, int] = {}

        if n_fit > 0:
            fit_src_idx = need_idx[:n_fit]
            fit_rows = to_insert_rows[:n_fit]
            slot_t = torch.from_numpy(slots).to(device=self.device, dtype=torch.long)
            src_t = torch.from_numpy(fit_src_idx).to(device=miss_values.device, dtype=torch.long)
            vals_fit = miss_values.index_select(0, src_t)
            if vals_fit.device != self.device or vals_fit.dtype != self.dtype:
                vals_fit = vals_fit.to(device=self.device, dtype=self.dtype, non_blocking=True)
            self.values.index_copy_(0, slot_t, vals_fit)
            for r, s in zip(fit_rows.tolist(), slots.tolist()):
                self.slot_to_row[s] = r
                self.slot_last_used[s] = self._step
                self._set_mapping(r, s)

        if n_fit < int(to_insert_rows.size):
            for k in range(n_fit, int(to_insert_rows.size)):
                overflow[int(to_insert_rows[k])] = int(need_idx[k])
        return overflow

    def gather_from_cache(
        self,
        row_ids: np.ndarray,
        staging_values: torch.Tensor | None = None,
        overflow_map: dict[int, int] | None = None,
    ) -> torch.Tensor:
        """Assemble [len(row_ids), row_dim] tensor on self.device from cache + optional overflow."""
        n = int(row_ids.size)
        if n == 0:
            return torch.empty((0, self.row_dim), dtype=self.dtype, device=self.device)

        slots = self._lookup_slots_raw(row_ids)
        if overflow_map is None or not overflow_map:
            if np.any(slots < 0):
                raise RuntimeError("cache miss during gather_from_cache without staging fallback")
            if self._pinned_slot_ring is not None and n <= self._pinned_slot_cap:
                r_idx = self._pinned_slot_cursor & 3
                self._pinned_slot_cursor += 1
                pin_row = self._pinned_slot_ring[r_idx, :n]
                pin_row.copy_(torch.from_numpy(slots))
                slot_t = pin_row.to(device=self.device, non_blocking=True)
            else:
                slot_t = torch.from_numpy(slots).to(device=self.device, dtype=torch.long)
            return self.values.index_select(0, slot_t)

        out = torch.empty((n, self.row_dim), dtype=self.dtype, device=self.device)
        in_cache_pos = np.flatnonzero(slots >= 0)
        if in_cache_pos.size > 0:
            pos_t = torch.from_numpy(in_cache_pos).to(device=self.device, dtype=torch.long)
            slot_t = torch.from_numpy(slots[in_cache_pos]).to(device=self.device, dtype=torch.long)
            out.index_copy_(0, pos_t, self.values.index_select(0, slot_t))

        ov_pos = np.flatnonzero(slots < 0)
        if ov_pos.size > 0:
            if staging_values is None:
                raise RuntimeError("missing staging_values for overflow rows")
            src_indices = np.fromiter(
                (overflow_map[int(row_ids[p])] for p in ov_pos.tolist()),
                dtype=np.int64,
                count=ov_pos.size,
            )
            src_t = torch.from_numpy(src_indices).to(device=staging_values.device, dtype=torch.long)
            vals = staging_values.index_select(0, src_t)
            if vals.device != self.device or vals.dtype != self.dtype:
                vals = vals.to(device=self.device, dtype=self.dtype, non_blocking=True)
            pos_t = torch.from_numpy(ov_pos).to(device=self.device, dtype=torch.long)
            out.index_copy_(0, pos_t, vals)
        return out


# GateRQ 1-Bit HBM Gate Ladder and SlackTier Per-Layer Deadline Placement


class GateRQHBMGateLadder:
    """Two-stage Engram ladder: HBM/RAM 1-bit gate table + full-precision backing refine table.

    When gate_threshold <= 0.0 (the strictly lossless default) or query is None,
    gather_laddered fetches 100% of rows from refine_table with bit-identical output.
    When gate_threshold > 0.0 (or top_fraction is set), rows are first scored using
    gate_table_1b and only high-gate rows trigger refine_table gathers.
    """

    def __init__(
        self,
        gate_table_1b: NGQ2Table,
        refine_table: NGQ2Table,
        *,
        gate_threshold: float = 0.0,
    ) -> None:
        if gate_table_1b.fmt != ENGRAM_FMT_GATERQ1:
            raise ValueError(
                f"gate_table_1b must use ENGRAM_FMT_GATERQ1 ({ENGRAM_FMT_GATERQ1}), "
                f"got {gate_table_1b.fmt}"
            )
        if gate_table_1b.shape != refine_table.shape:
            raise ValueError(
                f"gate_table_1b shape {gate_table_1b.shape} != refine_table shape {refine_table.shape}"
            )
        self.gate_table_1b = gate_table_1b
        self.refine_table = refine_table
        self.gate_threshold = float(gate_threshold)
        self.total_queries = 0
        self.refined_rows = 0
        self.laddered_rows = 0

    @classmethod
    def from_weights(
        cls,
        weights: np.ndarray | torch.Tensor,
        *,
        refine_fmt: int = ENGRAM_FMT_NGQ2,
        tile_len: int | None = None,
        trellis_depth: int = DEFAULT_TRELLIS_DEPTH,
        gate_threshold: float = 0.0,
        beam_width: int = 0,
    ) -> "GateRQHBMGateLadder":
        """Build a GateRQHBMGateLadder (1-bit gate table + backing refine table) from weights."""
        gate_tbl = NGQ2Table.from_weights(
            weights,
            fmt=ENGRAM_FMT_GATERQ1,
            tile_len=tile_len,
            trellis_depth=trellis_depth,
        )
        refine_tbl = NGQ2Table.from_weights(
            weights,
            fmt=refine_fmt,
            tile_len=tile_len,
            trellis_depth=trellis_depth,
            beam_width=beam_width,
        )
        return cls(gate_tbl, refine_tbl, gate_threshold=gate_threshold)

    @property
    def shape(self) -> tuple[int, int]:
        return self.refine_table.shape

    @property
    def hbm_gate_bytes(self) -> int:
        return self.gate_table_1b.data_nbytes

    @property
    def refine_bytes(self) -> int:
        return self.refine_table.data_nbytes

    @property
    def vram_reduction_vs_bf16(self) -> float:
        bf16_bytes = self.refine_table.num_rows * self.refine_table.row_dim * 2
        return float(bf16_bytes) / float(max(1, self.hbm_gate_bytes))

    def score_gate_1b(
        self,
        row_ids: Sequence[int] | np.ndarray | torch.Tensor,
        query: np.ndarray | torch.Tensor,
        *,
        key_proj_weight: torch.Tensor | None = None,
        norm_key_weight: torch.Tensor | None = None,
        norm_query_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Compute signed-sqrt sigmoid gate scores in (0, 1) from the 1-bit gate table."""
        if isinstance(row_ids, torch.Tensor):
            idx = np.ascontiguousarray(row_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            idx = np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64)).reshape(-1)
        n = int(idx.shape[0])
        if n == 0:
            return torch.empty((0,), dtype=torch.float32)

        emb_1b = torch.from_numpy(self.gate_table_1b.gather_f32(idx))
        if key_proj_weight is not None:
            k_raw = torch.nn.functional.linear(
                emb_1b, key_proj_weight.detach().to(device="cpu", dtype=torch.float32)
            )
        else:
            k_raw = emb_1b

        if isinstance(query, torch.Tensor):
            q_f = query.detach().to(device="cpu", dtype=torch.float32)
        else:
            q_f = torch.as_tensor(query, dtype=torch.float32, device="cpu")

        if q_f.ndim == 1:
            q_f = q_f.unsqueeze(0).expand(n, -1)
        elif q_f.ndim == 2 and q_f.shape[0] == 1 and n > 1:
            q_f = q_f.expand(n, -1)
        elif q_f.ndim != 2 or q_f.shape[0] != n:
            raise ValueError(
                f"query must have shape [D], [1, D], or [{n}, D], got {tuple(q_f.shape)}"
            )
        if q_f.shape[-1] != k_raw.shape[-1]:
            raise ValueError(
                f"query dim {q_f.shape[-1]} != key dim {k_raw.shape[-1]}"
            )

        if norm_key_weight is not None:
            k = engram_rmsnorm_fp32(
                k_raw, norm_key_weight.detach().to(device="cpu", dtype=torch.float32), eps=eps
            )
        else:
            k = k_raw / torch.sqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + float(eps))

        if norm_query_weight is not None:
            q = engram_rmsnorm_fp32(
                q_f, norm_query_weight.detach().to(device="cpu", dtype=torch.float32), eps=eps
            )
        else:
            q = q_f / torch.sqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))

        dim = int(k.shape[-1])
        s = (k * q).sum(dim=-1) / math.sqrt(float(dim))
        sp = torch.sign(s) * torch.sqrt(s.abs().clamp_min(float(eps)))
        return torch.sigmoid(sp)

    def _gather_from_table(
        self,
        table: NGQ2Table,
        idx: np.ndarray,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if dtype == torch.bfloat16:
            return table.gather_bf16(idx)
        return torch.from_numpy(table.gather_f32(idx))

    def gather_laddered(
        self,
        row_ids: Sequence[int] | np.ndarray | torch.Tensor,
        query: np.ndarray | torch.Tensor | None = None,
        *,
        gate_threshold: float | None = None,
        top_fraction: float | None = None,
        dtype: torch.dtype = torch.float32,
        key_proj_weight: torch.Tensor | None = None,
        norm_key_weight: torch.Tensor | None = None,
        norm_query_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Gather rows with optional 1-bit gate filtering before refine_table lookup.

        Strictly lossless when gate_threshold <= 0.0 and top_fraction is None (or query is None).
        """
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"unsupported dtype: {dtype}")
        if isinstance(row_ids, torch.Tensor):
            idx = np.ascontiguousarray(row_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            idx = np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64)).reshape(-1)
        n = int(idx.shape[0])
        thr = self.gate_threshold if gate_threshold is None else float(gate_threshold)

        if n == 0:
            empty = torch.empty((0, self.refine_table.row_dim), dtype=dtype)
            return empty, {
                "refined_count": 0,
                "skipped_count": 0,
                "gate_scores": None,
                "refine_mask": torch.zeros((0,), dtype=torch.bool),
                "lossless": True,
            }

        if (thr <= 0.0 and top_fraction is None) or query is None:
            out = self._gather_from_table(self.refine_table, idx, dtype)
            self.total_queries += 1
            self.refined_rows += n
            return out, {
                "refined_count": n,
                "skipped_count": 0,
                "gate_scores": None,
                "refine_mask": torch.ones((n,), dtype=torch.bool),
                "lossless": True,
            }

        gate_scores = self.score_gate_1b(
            idx,
            query,
            key_proj_weight=key_proj_weight,
            norm_key_weight=norm_key_weight,
            norm_query_weight=norm_query_weight,
            eps=eps,
        )
        refine_mask = torch.ones((n,), dtype=torch.bool)
        if thr > 0.0:
            refine_mask = refine_mask & (gate_scores >= thr)
        if top_fraction is not None:
            frac = float(top_fraction)
            if not (0.0 <= frac <= 1.0):
                raise ValueError(f"top_fraction must be in [0.0, 1.0], got {frac}")
            k = max(0, min(n, int(math.ceil(n * frac))))
            top_mask = torch.zeros((n,), dtype=torch.bool)
            if k > 0:
                top_idx = torch.topk(gate_scores, k=k, largest=True, sorted=False).indices
                top_mask[top_idx] = True
            refine_mask = refine_mask & top_mask

        refine_pos = np.flatnonzero(refine_mask.numpy())
        n_ref = int(refine_pos.size)
        n_skip = n - n_ref

        if n_skip == 0:
            out = self._gather_from_table(self.refine_table, idx, dtype)
        elif n_ref == 0:
            out = self._gather_from_table(self.gate_table_1b, idx, dtype)
        else:
            out = self._gather_from_table(self.gate_table_1b, idx, dtype)
            ref_vals = self._gather_from_table(self.refine_table, idx[refine_pos], dtype)
            pos_t = torch.from_numpy(refine_pos.astype(np.int64))
            out.index_copy_(0, pos_t, ref_vals)

        self.total_queries += 1
        self.refined_rows += n_ref
        self.laddered_rows += n_skip
        return out, {
            "refined_count": n_ref,
            "skipped_count": n_skip,
            "gate_scores": gate_scores,
            "refine_mask": refine_mask,
            "lossless": False,
        }

    def stats(self) -> dict[str, Any]:
        total_rows = self.refined_rows + self.laddered_rows
        return {
            "total_queries": self.total_queries,
            "refined_rows": self.refined_rows,
            "laddered_rows": self.laddered_rows,
            "refine_ratio": float(self.refined_rows) / float(max(1, total_rows)),
            "gate_threshold": self.gate_threshold,
            "hbm_gate_bytes": self.hbm_gate_bytes,
            "refine_bytes": self.refine_bytes,
            "vram_reduction_vs_bf16": self.vram_reduction_vs_bf16,
        }


@dataclass(frozen=True)
class SlackTierPlacement:
    """Per-layer Engram storage and async-stream placement decision."""

    layer_idx: int
    slack_ms: float
    tier: str
    open_mode: str
    use_cuda_side_stream: bool
    pin_dram: bool
    use_gaterq_ladder: bool


@dataclass(frozen=True)
class SlackTierPolicy:
    """Deadline-aware Engram tiering policy separating tight early layers from deep slack layers."""

    layer_latency_ms: float = 0.65
    tight_deadline_ms: float = 1.0
    nvme_deadline_ms: float = 4.0
    prefer_gaterq1_for_tight: bool = False

    def __post_init__(self) -> None:
        if self.layer_latency_ms <= 0.0:
            raise ValueError(f"layer_latency_ms must be positive, got {self.layer_latency_ms}")
        if self.tight_deadline_ms < 0.0:
            raise ValueError(f"tight_deadline_ms must be >= 0, got {self.tight_deadline_ms}")
        if self.nvme_deadline_ms < self.tight_deadline_ms:
            raise ValueError(
                f"nvme_deadline_ms ({self.nvme_deadline_ms}) must be >= "
                f"tight_deadline_ms ({self.tight_deadline_ms})"
            )

    def classify_layer(self, layer_idx: int) -> SlackTierPlacement:
        idx = int(layer_idx)
        slack_ms = float(max(0, idx)) * float(self.layer_latency_ms)
        if slack_ms < self.tight_deadline_ms:
            if self.prefer_gaterq1_for_tight:
                return SlackTierPlacement(
                    layer_idx=idx,
                    slack_ms=slack_ms,
                    tier="hbm_gaterq1",
                    open_mode="ram",
                    use_cuda_side_stream=False,
                    pin_dram=True,
                    use_gaterq_ladder=True,
                )
            return SlackTierPlacement(
                layer_idx=idx,
                slack_ms=slack_ms,
                tier="dram_mmap",
                open_mode="ram",
                use_cuda_side_stream=False,
                pin_dram=True,
                use_gaterq_ladder=False,
            )
        if slack_ms < self.nvme_deadline_ms:
            return SlackTierPlacement(
                layer_idx=idx,
                slack_ms=slack_ms,
                tier="dram_mmap",
                open_mode="mmap",
                use_cuda_side_stream=False,
                pin_dram=True,
                use_gaterq_ladder=False,
            )
        return SlackTierPlacement(
            layer_idx=idx,
            slack_ms=slack_ms,
            tier="nvme_async",
            open_mode="pread",
            use_cuda_side_stream=True,
            pin_dram=False,
            use_gaterq_ladder=False,
        )

    def plan(self, layer_ids: Sequence[int]) -> dict[int, SlackTierPlacement]:
        return {int(lid): self.classify_layer(int(lid)) for lid in layer_ids}


def plan_slack_tier_placement(
    layer_ids: Sequence[int],
    *,
    layer_latency_ms: float = 0.65,
    tight_deadline_ms: float = 1.0,
    nvme_deadline_ms: float = 4.0,
    prefer_gaterq1_for_tight: bool = False,
) -> dict[int, SlackTierPlacement]:
    """Plan per-layer Engram tier placement (DRAM/HBM for early layers, async NVMe for deep layers)."""
    policy = SlackTierPolicy(
        layer_latency_ms=layer_latency_ms,
        tight_deadline_ms=tight_deadline_ms,
        nvme_deadline_ms=nvme_deadline_ms,
        prefer_gaterq1_for_tight=prefer_gaterq1_for_tight,
    )
    return policy.plan(layer_ids)


# Pre-Layer-0 Double-Buffered Async Prefetch Engine


@dataclass
class _RingSlot:
    host_buf: torch.Tensor
    dev_buf: torch.Tensor | None
    dma_event: Any
    in_flight: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self.in_flight.set()


@dataclass
class PrefetchHandle:
    """Opaque handle returned by EngramPrefetchEngine.prefetch_for_tokens."""

    all_row_ids: np.ndarray
    n_query: int
    n_orders: int
    num_heads: int
    hit_slots: np.ndarray
    miss_rows: np.ndarray
    ring_idx: int
    future: concurrent.futures.Future[torch.Tensor] | None
    dma_event: Any = None
    resolved: bool = False


class EngramPrefetchEngine:
    """Pre-Layer-0 async Engram/PLE gather + pinned ring H2D DMA + hot-row LRU cache."""

    def __init__(
        self,
        table: NGQ2Table,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        cache_budget_bytes: int = 1024 * 1024 * 1024,
        cache_max_rows: int | None = None,
        min_order: int = 2,
        max_order: int = 4,
        num_heads: int = 2,
        hash_seed: int = DEFAULT_HASH_SEED,
        pad_token: int = -1,
        combine_mode: str = "mean",
        ring_buffers: int = 2,
        max_gather_rows: int = 256,
        layer_idx: int | None = None,
        layer_seed_stride: int = HY4_FLASH_ENGRAM_SEED_STRIDE,
        eos_token_id: int | None = None,
        slack_tier: str | None = None,
        gate_ladder: GateRQHBMGateLadder | None = None,
        cuda_side_stream: Any = None,
    ) -> None:
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported dtype: {dtype}")
        if combine_mode not in ("mean", "sum", "concat", "none"):
            raise ValueError(f"unsupported combine_mode: {combine_mode}")
        if ring_buffers < 2:
            raise ValueError("ring_buffers must be >= 2 for double-buffered async prefetch")

        self.table = table
        self.device = torch.device(device)
        self.dtype = dtype
        self.min_order = int(min_order)
        self.max_order = int(max_order)
        self.num_heads = int(num_heads)
        self.hash_seed = int(hash_seed)
        self.pad_token = int(pad_token)
        self.combine_mode = combine_mode
        self.num_buffers = int(ring_buffers)
        self.layer_idx = None if layer_idx is None else int(layer_idx)
        self.layer_seed_stride = int(layer_seed_stride)
        self.eos_token_id = None if eos_token_id is None else int(eos_token_id)
        self.slack_tier = slack_tier
        self.gate_ladder = gate_ladder
        self._cuda_side_stream = cuda_side_stream

        self.cache = EngramHotRowCache(
            num_table_rows=table.num_rows,
            row_dim=table.row_dim,
            device=self.device,
            dtype=self.dtype,
            max_bytes=cache_budget_bytes,
            max_rows=cache_max_rows,
        )

        self._use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        if self._use_cuda:
            self._dma_stream = (
                cuda_side_stream
                if cuda_side_stream is not None
                else torch.cuda.Stream(device=self.device)
            )
        else:
            self._dma_stream = None
        self._ring: list[_RingSlot] = [
            self._make_ring_slot(max(16, int(max_gather_rows))) for _ in range(self.num_buffers)
        ]
        self._ring_cursor = 0
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mate_engram"
        )
        self._closed = False
        self.prefetches_launched = 0
        self.ring_waits = 0

    def _make_ring_slot(self, capacity_rows: int) -> _RingSlot:
        host_buf = torch.empty(
            (capacity_rows, self.table.row_dim),
            dtype=self.dtype,
            device="cpu",
            pin_memory=self._use_cuda,
        )
        dev_buf = (
            torch.empty((capacity_rows, self.table.row_dim), dtype=self.dtype, device=self.device)
            if self._use_cuda
            else None
        )
        ev = torch.cuda.Event() if self._use_cuda else None
        return _RingSlot(host_buf=host_buf, dev_buf=dev_buf, dma_event=ev)

    def _ensure_ring_capacity(self, slot: _RingSlot, need_rows: int) -> None:
        if slot.host_buf.shape[0] >= need_rows:
            return
        new_cap = max(need_rows, int(slot.host_buf.shape[0]) * 2)
        slot.host_buf = torch.empty(
            (new_cap, self.table.row_dim),
            dtype=self.dtype,
            device="cpu",
            pin_memory=self._use_cuda,
        )
        if self._use_cuda:
            slot.dev_buf = torch.empty(
                (new_cap, self.table.row_dim), dtype=self.dtype, device=self.device
            )

    def _gather_into_ring_slot(self, ring_idx: int, miss_rows: np.ndarray) -> torch.Tensor:
        slot = self._ring[ring_idx]
        n_miss = int(miss_rows.shape[0])
        self._ensure_ring_capacity(slot, n_miss)
        host_slice = slot.host_buf[:n_miss]

        if self.dtype == torch.bfloat16:
            self.table.gather_bf16(miss_rows, out=host_slice)
        else:
            self.table.gather_f32(miss_rows, out=host_slice.numpy())

        if self._use_cuda and self._dma_stream is not None and slot.dev_buf is not None:
            dev_slice = slot.dev_buf[:n_miss]
            with torch.cuda.stream(self._dma_stream):
                dev_slice.copy_(host_slice, non_blocking=True)
                if slot.dma_event is not None:
                    slot.dma_event.record(self._dma_stream)
            return dev_slice
        return host_slice

    def _combine_output(
        self,
        gathered: torch.Tensor,
        n_query: int,
        n_orders: int,
        num_heads: int,
        combine: str | None,
    ) -> torch.Tensor:
        mode = self.combine_mode if combine is None else combine
        view4 = gathered.view(n_query, n_orders, num_heads, self.table.row_dim)
        if mode == "none":
            return view4
        if mode == "concat":
            return view4.reshape(n_query, n_orders * num_heads * self.table.row_dim)
        flat_heads = view4.reshape(n_query, n_orders * num_heads, self.table.row_dim)
        if mode == "sum":
            return flat_heads.sum(dim=1)
        if mode == "mean":
            return flat_heads.mean(dim=1)
        raise ValueError(f"unsupported combine_mode: {mode}")

    def prefetch_for_tokens(
        self,
        token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        query_start: int | None = None,
    ) -> PrefetchHandle:
        """Pre-Layer-0 non-blocking prefetch hook for token_ids -> pinned ring -> async H2D."""
        if self._closed:
            raise RuntimeError("EngramPrefetchEngine is closed")
        if isinstance(token_ids, torch.Tensor):
            tok_arr = np.ascontiguousarray(token_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            tok_arr = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64)).reshape(-1)

        qstart = (int(tok_arr.shape[0]) - 1) if query_start is None else int(query_start)
        row_grid = hash_ngrams(
            tok_arr,
            table_size=self.table.num_rows,
            min_order=self.min_order,
            max_order=self.max_order,
            num_heads=self.num_heads,
            seed=self.hash_seed,
            pad_token=self.pad_token,
            query_start=qstart,
            layer_idx=self.layer_idx,
            layer_seed_stride=self.layer_seed_stride,
            eos_token_id=self.eos_token_id,
        )
        n_query, n_orders, num_heads = row_grid.shape
        all_rows = row_grid.reshape(-1)
        unique_rows = np.unique(all_rows)

        with self._lock:
            self.prefetches_launched += 1
            hit_slots, miss_rows = self.cache.lookup_and_pin(unique_rows)

            if miss_rows.size == 0:
                self.cache.hits += int(all_rows.size)
                return PrefetchHandle(
                    all_row_ids=all_rows,
                    n_query=n_query,
                    n_orders=n_orders,
                    num_heads=num_heads,
                    hit_slots=hit_slots,
                    miss_rows=miss_rows,
                    ring_idx=-1,
                    future=None,
                    dma_event=None,
                )

            hit_set = set(unique_rows.tolist()) - set(miss_rows.tolist())
            self.cache.record_access_stats(all_rows, hit_set)

            ring_idx = self._ring_cursor % self.num_buffers
            self._ring_cursor += 1
            slot = self._ring[ring_idx]
            if not slot.in_flight.is_set():
                self.ring_waits += 1
                slot.in_flight.wait()
            slot.in_flight.clear()
            fut = self._executor.submit(self._gather_into_ring_slot, ring_idx, miss_rows)
            return PrefetchHandle(
                all_row_ids=all_rows,
                n_query=n_query,
                n_orders=n_orders,
                num_heads=num_heads,
                hit_slots=hit_slots,
                miss_rows=miss_rows,
                ring_idx=ring_idx,
                future=fut,
                dma_event=slot.dma_event,
            )

    def resolve_prefetch(
        self,
        handle: PrefetchHandle,
        *,
        combine: str | None = None,
    ) -> torch.Tensor:
        """Await async gather/DMA, update GPU hot-row LRU cache, and return Engram embedding."""
        if handle.resolved:
            raise RuntimeError("PrefetchHandle has already been resolved")
        handle.resolved = True

        staged_vals: torch.Tensor | None = None
        if handle.future is not None:
            try:
                staged_vals = handle.future.result()
                if self._use_cuda and handle.dma_event is not None:
                    torch.cuda.current_stream(self.device).wait_event(handle.dma_event)
            except Exception:
                with self._lock:
                    self.cache.unpin_slots(handle.hit_slots)
                    if handle.ring_idx >= 0:
                        self._ring[handle.ring_idx].in_flight.set()
                raise

        with self._lock:
            try:
                overflow_map: dict[int, int] = {}
                if staged_vals is not None and handle.miss_rows.size > 0:
                    overflow_map = self.cache.insert_rows(handle.miss_rows, staged_vals)
                gathered = self.cache.gather_from_cache(
                    handle.all_row_ids,
                    staging_values=staged_vals,
                    overflow_map=overflow_map,
                )
            finally:
                self.cache.unpin_slots(handle.hit_slots)
                if handle.ring_idx >= 0:
                    self._ring[handle.ring_idx].in_flight.set()

        return self._combine_output(
            gathered, handle.n_query, handle.n_orders, handle.num_heads, combine
        )

    def lookup_for_tokens(
        self,
        token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        query_start: int | None = None,
        combine: str | None = None,
    ) -> torch.Tensor:
        """Synchronous convenience wrapper: prefetch_for_tokens + resolve_prefetch."""
        h = self.prefetch_for_tokens(token_ids, query_start=query_start)
        return self.resolve_prefetch(h, combine=combine)

    def lookup_uncached(
        self,
        token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        query_start: int | None = None,
        combine: str | None = None,
    ) -> torch.Tensor:
        """Direct uncached full-table reference lookup (for exact parity testing)."""
        if isinstance(token_ids, torch.Tensor):
            tok_arr = np.ascontiguousarray(token_ids.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        else:
            tok_arr = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64)).reshape(-1)
        qstart = (int(tok_arr.shape[0]) - 1) if query_start is None else int(query_start)
        row_grid = hash_ngrams(
            tok_arr,
            table_size=self.table.num_rows,
            min_order=self.min_order,
            max_order=self.max_order,
            num_heads=self.num_heads,
            seed=self.hash_seed,
            pad_token=self.pad_token,
            query_start=qstart,
            layer_idx=self.layer_idx,
            layer_seed_stride=self.layer_seed_stride,
            eos_token_id=self.eos_token_id,
        )
        n_query, n_orders, num_heads = row_grid.shape
        all_rows = row_grid.reshape(-1)
        if self.dtype == torch.bfloat16:
            gathered = self.table.gather_bf16(all_rows).to(device=self.device)
        else:
            gathered = torch.from_numpy(self.table.gather_f32(all_rows)).to(device=self.device)
        return self._combine_output(gathered, n_query, n_orders, num_heads, combine)

    def stats(self) -> dict[str, Any]:
        _, fn = _get_symbol(("mate_engram_gather_decode_bf16", "mate_engram_gather_bf16"))
        return {
            "backend": "mojo_c_abi" if fn is not None else "numpy_fallback",
            "table_mode": self.table.mode,
            "table_fmt": self.table.fmt,
            "bits_per_param": self.table.bits_per_param,
            "compression_vs_bf16": self.table.compression_ratio_vs_bf16,
            "cache_capacity": self.cache.capacity,
            "cache_occupancy": self.cache.occupancy,
            "cache_vram_bytes": self.cache.vram_bytes,
            "cache_hits": self.cache.hits,
            "cache_misses": self.cache.misses,
            "cache_hit_rate": self.cache.hit_rate,
            "cache_evictions": self.cache.evictions,
            "prefetches_launched": self.prefetches_launched,
            "ring_waits": self.ring_waits,
            "slack_tier": self.slack_tier,
            "gaterq_enabled": self.gate_ladder is not None,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "EngramPrefetchEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# Frontier MoE Engram / PLE Norms & Qwen3.8-Flash-Next Layer-1 Dilated Conv1d


def engram_rmsnorm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float | None = 1e-6,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    """Plain FP32 Engram RMSNorm (normalizes and multiplies weight in FP32).

    Both Hy4-Flash WeightOnlyNorm and Qwen3.8-Flash-Next Engram norms accumulate
    in FP32; weight_offset=0.0 applies plain * w (set 1.0 for zero-centered 1+w).
    """
    xf = x.to(torch.float32)
    eff_eps = float(torch.finfo(torch.float32).eps) if eps is None else float(eps)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eff_eps)
    wf = weight.to(device=xf.device, dtype=torch.float32)
    if weight_offset != 0.0:
        wf = wf + float(weight_offset)
    return xf * inv_rms * wf


class DilatedDepthwiseConv1dRing:
    """Causal depthwise conv1d ring buffer for Qwen3.8-Flash-Next PLE (kernel=4, dilation=3).

    Maintains the last 1 + (kernel_size - 1) * dilation = 10 steps so single-step
    decode matches full-sequence causal conv1d at lags (0, 3, 6, 9).
    """

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = QWEN38_FLASH_NEXT_CONV_KERNEL,
        dilation: int = QWEN38_FLASH_NEXT_CONV_DILATION,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if kernel_size < 1 or dilation < 1:
            raise ValueError("kernel_size and dilation must be >= 1")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.ring_len = 1 + (self.kernel_size - 1) * self.dilation
        self.buffer = torch.zeros(
            (int(batch_size), self.channels, self.ring_len),
            device=torch.device(device),
            dtype=dtype,
        )

    def reset(self) -> None:
        self.buffer.zero_()

    def step(
        self,
        x_t: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        apply_silu: bool = True,
    ) -> torch.Tensor:
        """Advance ring by one token x_t [B, C] and evaluate dilated depthwise conv1d."""
        xf = x_t.to(device=self.buffer.device, dtype=torch.float32)
        if xf.ndim == 1:
            xf = xf.unsqueeze(0)
        if xf.shape != (self.buffer.shape[0], self.channels):
            raise ValueError(
                f"expected x_t shape {(self.buffer.shape[0], self.channels)}, got {tuple(xf.shape)}"
            )
        if self.ring_len > 1:
            self.buffer[:, :, :-1] = self.buffer[:, :, 1:].clone()
        self.buffer[:, :, -1] = xf.to(dtype=self.buffer.dtype)

        # Kernel tap j in 0..K-1 multiplies lag (K - 1 - j) * dilation.
        wf = weight.to(device=self.buffer.device, dtype=torch.float32)
        if wf.ndim == 3:
            wf = wf.squeeze(1)
        acc = torch.zeros_like(xf)
        for j in range(self.kernel_size):
            lag = (self.kernel_size - 1 - j) * self.dilation
            tap = self.buffer[:, :, self.ring_len - 1 - lag].to(torch.float32)
            acc = acc + tap * wf[:, j].unsqueeze(0)
        if bias is not None:
            acc = acc + bias.to(device=self.buffer.device, dtype=torch.float32).unsqueeze(0)
        if apply_silu:
            acc = torch.nn.functional.silu(acc)
        return acc.to(dtype=x_t.dtype)


class Qwen38EngramLayer1:
    """Exact Qwen3.8-Flash-Next Layer-1 (0-based) PLE/Engram fusion block.

    Applies key/query FP32 Engram RMSNorms, signed-sqrt sigmoid gating, and
    causal depthwise conv1d (kernel=4, dilation=3) onto 4 residual streams R.
    """

    def __init__(
        self,
        *,
        key_proj_weight: torch.Tensor,
        value_proj_weight: torch.Tensor,
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        norm_conv_weight: torch.Tensor,
        conv1d_weight: torch.Tensor,
        conv1d_bias: torch.Tensor | None = None,
        num_streams: int = 4,
        layer_idx: int = QWEN38_FLASH_NEXT_ENGRAM_LAYER_ID,
        eos_token_id: int = QWEN38_FLASH_NEXT_EOS_TOKEN_ID,
        conv_kernel_size: int = QWEN38_FLASH_NEXT_CONV_KERNEL,
        conv_dilation: int = QWEN38_FLASH_NEXT_CONV_DILATION,
        norm_eps: float = 1e-6,
        norm_weight_offset: float = 0.0,
    ) -> None:
        self.key_proj_weight = key_proj_weight
        self.value_proj_weight = value_proj_weight
        self.norm_key_weight = norm_key_weight
        self.norm_query_weight = norm_query_weight
        self.norm_conv_weight = norm_conv_weight
        self.conv1d_weight = conv1d_weight
        self.conv1d_bias = conv1d_bias
        self.num_streams = int(num_streams)
        self.layer_idx = int(layer_idx)
        self.eos_token_id = int(eos_token_id)
        self.conv_kernel_size = int(conv_kernel_size)
        self.conv_dilation = int(conv_dilation)
        self.norm_eps = float(norm_eps)
        self.norm_weight_offset = float(norm_weight_offset)
        self.hidden_size = int(value_proj_weight.shape[0])
        self._conv_ring: DilatedDepthwiseConv1dRing | None = None

    def reset_state(self) -> None:
        if self._conv_ring is not None:
            self._conv_ring.reset()

    def _compute_gated_normed(
        self,
        streams: torch.Tensor,
        emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute gated PLE delta G and FP32-normed conv input N for [B, T, C, D]."""
        bsz, seq_len, n_streams, dim = streams.shape
        if n_streams != self.num_streams or dim != self.hidden_size:
            raise ValueError(
                f"expected streams [B, T, {self.num_streams}, {self.hidden_size}], got {tuple(streams.shape)}"
            )
        emb_f = emb.to(device=streams.device, dtype=torch.float32)
        k_raw = torch.nn.functional.linear(
            emb_f, self.key_proj_weight.to(device=streams.device, dtype=torch.float32)
        ).view(bsz, seq_len, n_streams, dim)
        v = torch.nn.functional.linear(
            emb_f, self.value_proj_weight.to(device=streams.device, dtype=torch.float32)
        )
        k = engram_rmsnorm_fp32(
            k_raw,
            self.norm_key_weight.view(1, 1, n_streams, dim),
            eps=self.norm_eps,
            weight_offset=self.norm_weight_offset,
        )
        q = engram_rmsnorm_fp32(
            streams,
            self.norm_query_weight.view(1, 1, n_streams, dim),
            eps=self.norm_eps,
            weight_offset=self.norm_weight_offset,
        )
        s = (k * q).sum(dim=-1) / math.sqrt(float(dim))
        sp = torch.sign(s) * torch.sqrt(s.abs().clamp_min(1e-6))
        g = torch.sigmoid(sp).unsqueeze(-1) * v.unsqueeze(-2)
        n = engram_rmsnorm_fp32(
            g,
            self.norm_conv_weight.view(1, 1, n_streams, dim),
            eps=self.norm_eps,
            weight_offset=self.norm_weight_offset,
        )
        return g, n

    def forward_sequence(
        self,
        streams: torch.Tensor,
        emb: torch.Tensor,
        *,
        update_ring: bool = True,
    ) -> torch.Tensor:
        """Apply Layer-1 Engram fusion over a full sequence [B, T, C, D]."""
        bsz, seq_len, n_streams, dim = streams.shape
        g, n = self._compute_gated_normed(streams, emb)
        ch = n_streams * dim
        n_bct = n.reshape(bsz, seq_len, ch).transpose(1, 2).contiguous()
        pad_left = (self.conv_kernel_size - 1) * self.conv_dilation
        n_pad = torch.nn.functional.pad(n_bct, (pad_left, 0))
        wf = self.conv1d_weight.to(device=streams.device, dtype=torch.float32)
        if wf.ndim == 2:
            wf = wf.unsqueeze(1)
        bf = (
            self.conv1d_bias.to(device=streams.device, dtype=torch.float32)
            if self.conv1d_bias is not None
            else None
        )
        conv_bct = torch.nn.functional.conv1d(
            n_pad, wf, bias=bf, dilation=self.conv_dilation, groups=ch
        )
        conv = torch.nn.functional.silu(conv_bct).transpose(1, 2).reshape(bsz, seq_len, n_streams, dim)

        if update_ring:
            ring = DilatedDepthwiseConv1dRing(
                ch,
                kernel_size=self.conv_kernel_size,
                dilation=self.conv_dilation,
                batch_size=bsz,
                device=streams.device,
                dtype=torch.float32,
            )
            tail = n_pad[:, :, -ring.ring_len :]
            ring.buffer.copy_(tail)
            self._conv_ring = ring

        return (streams.to(torch.float32) + g + conv).to(dtype=streams.dtype)

    def forward_step(self, streams: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Apply stateful single-token Layer-1 Engram fusion for [B, 1, C, D] or [B, C, D]."""
        squeezed = streams.ndim == 3
        st_4d = streams.unsqueeze(1) if squeezed else streams
        emb_3d = emb.unsqueeze(1) if emb.ndim == 2 else emb
        bsz, seq_len, n_streams, dim = st_4d.shape
        if seq_len != 1:
            raise ValueError(f"forward_step expects T=1, got T={seq_len}")
        ch = n_streams * dim
        if self._conv_ring is None or self._conv_ring.buffer.shape[0] != bsz:
            self._conv_ring = DilatedDepthwiseConv1dRing(
                ch,
                kernel_size=self.conv_kernel_size,
                dilation=self.conv_dilation,
                batch_size=bsz,
                device=st_4d.device,
                dtype=torch.float32,
            )
        g, n = self._compute_gated_normed(st_4d, emb_3d)
        conv_flat = self._conv_ring.step(
            n.reshape(bsz, ch),
            self.conv1d_weight,
            bias=self.conv1d_bias,
            apply_silu=True,
        )
        conv = conv_flat.reshape(bsz, 1, n_streams, dim)
        out = (st_4d.to(torch.float32) + g + conv).to(dtype=streams.dtype)
        return out.squeeze(1) if squeezed else out

