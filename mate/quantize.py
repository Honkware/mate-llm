"""Offline CPTC-TQIR quantizer (data-free MSE & Hessian-aware LDLQ) + Safetensors I/O."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import functools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from safetensors.torch import save_file

from . import cuda_ext
from ._bridge import get_lib, get_max_gpu_ops, np_ptr
from ._hadamard import (
    _HADAMARD_CACHE,
    _hadamard_matrix,
    _signed_fwht_np,
    _signed_fwht_torch,
)
from .cptc import (
    CPTCCodebook,
    decode_state_table,
    decode_xor_trellis_2b_state_table,
    extract_xor_trellis_2b_masks,
    is_ih4_dp4a_lut,
    is_xor_trellis_2b_codebook,
    make_codebook,
    make_xor_trellis_2b_codebook,
)

SUBSPACE_DIM = 128
TILE_LEN = 256  # Always 256 weights per CPTC tile: 2x128 for B=128, 4x64 for B=64.
MATE_TILE_FLAG_CURVETQ_START = 0x1
MATE_TILE_FLAG_XOR_TRELLIS_2B = 0x2
_TILE_POOL: ThreadPoolExecutor | None = None
_TILE_POOL_WORKERS = 0


def pack_tile_meta(
    scales: float | np.ndarray | torch.Tensor,
    start_states: int | np.ndarray | torch.Tensor = 0,
    flags: int | np.ndarray | torch.Tensor = 0,
) -> int | np.ndarray:
    """Pack per-tile FP16 scale (bits 0..15), 12b start_state (16..27), and 4b flags (28..31) into uint32."""
    is_scalar = (
        isinstance(scales, (int, float, np.floating, np.integer))
        and isinstance(start_states, (int, np.integer))
        and isinstance(flags, (int, np.integer))
    )
    if isinstance(scales, torch.Tensor):
        sc_np = scales.detach().cpu().numpy()
    else:
        sc_np = np.asarray(scales)
    if isinstance(start_states, torch.Tensor):
        st_np = start_states.detach().cpu().numpy()
    else:
        st_np = np.asarray(start_states)
    if isinstance(flags, torch.Tensor):
        fl_np = flags.detach().cpu().numpy()
    else:
        fl_np = np.asarray(flags)

    sc_f16 = np.ascontiguousarray(sc_np, dtype=np.float16)
    sc_u16 = sc_f16.view(np.uint16).astype(np.uint32)
    st_u32 = (np.asarray(st_np, dtype=np.uint32) & np.uint32(0xFFF)) << np.uint32(16)
    fl_u32 = (np.asarray(fl_np, dtype=np.uint32) & np.uint32(0xF)) << np.uint32(28)
    packed = (sc_u16 | st_u32 | fl_u32).astype(np.uint32)
    if is_scalar:
        return int(packed.item())
    return np.ascontiguousarray(packed, dtype=np.uint32)


def unpack_tile_meta(
    tile_meta: int | np.ndarray | torch.Tensor,
) -> tuple[float | np.ndarray, int | np.ndarray, int | np.ndarray]:
    """Unpack uint32/int32 tile_meta into (scales_f32, start_states_u32, flags_u32)."""
    if isinstance(tile_meta, (int, np.integer)):
        val = int(tile_meta) & 0xFFFFFFFF
        hbits = np.uint16(val & 0xFFFF)
        scale_f32 = float(np.array([hbits], dtype=np.uint16).view(np.float16)[0])
        start_s = (val >> 16) & 0xFFF
        fl = (val >> 28) & 0xF
        return scale_f32, start_s, fl

    if isinstance(tile_meta, torch.Tensor):
        raw = tile_meta.detach().cpu().numpy()
    else:
        raw = np.asarray(tile_meta)
    u32 = np.ascontiguousarray(raw).view(np.uint32)
    hbits = np.ascontiguousarray((u32 & np.uint32(0xFFFF)).astype(np.uint16))
    scales_f32 = hbits.view(np.float16).astype(np.float32)
    start_states = ((u32 >> np.uint32(16)) & np.uint32(0xFFF)).astype(np.uint32)
    flags = ((u32 >> np.uint32(28)) & np.uint32(0xF)).astype(np.uint32)
    return scales_f32, start_states, flags


def _num_encode_workers() -> int:
    env = os.environ.get("MATE_NUM_THREADS")
    if env is not None:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(32, os.cpu_count() or 1))


def _get_tile_pool(workers: int) -> ThreadPoolExecutor:
    global _TILE_POOL, _TILE_POOL_WORKERS
    if _TILE_POOL is None or _TILE_POOL_WORKERS != workers:
        if _TILE_POOL is not None:
            _TILE_POOL.shutdown(wait=False)
        _TILE_POOL = ThreadPoolExecutor(max_workers=workers)
        _TILE_POOL_WORKERS = workers
    return _TILE_POOL


class TrellisCodec(Protocol):
    """Pluggable codec interface so EXL3 or custom codebooks drop in cleanly."""

    name: str

    def encode_tiles(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def decode_tiles(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray: ...


class CPTCTQIRCodec:
    """Native CPTC 64-byte LUT + TQIR subspace-aligned trellis codec backed by CUDA or Mojo."""

    name = "cptc-tqir-v1"

    def __init__(
        self,
        bits: int = 3,
        trellis_depth: int = 12,
        beam_width: int = 0,
        quantize_lut_to_i8: bool = False,
        poly_alu: bool = False,
        xor_trellis_2b: bool = False,
    ):
        if xor_trellis_2b:
            if int(bits) != 2:
                raise ValueError(f"xor_trellis_2b requires bits=2, got bits={bits}")
            self.codebook = make_xor_trellis_2b_codebook(trellis_depth=trellis_depth)
        else:
            self.codebook = make_codebook(
                bits=bits,
                trellis_depth=trellis_depth,
                quantize_lut_to_i8=quantize_lut_to_i8,
                poly_alu=poly_alu,
            )
        self.beam_width = beam_width
        self._gpu_sv_cache: dict[str, torch.Tensor] = {}
        self._gpu_cfg_cache: dict[str, torch.Tensor] = {}

    def can_use_gpu_op(self) -> bool:
        cb = self.codebook
        if not (
            torch.cuda.is_available()
            and self.beam_width == 0
            and 1 <= cb.bits <= 6
            and cb.trellis_depth >= cb.bits
        ):
            return False
        n_surv = 1 << (cb.trellis_depth - cb.bits)
        if cuda_ext.is_available():
            max_surv = 256 if cb.bits <= 4 else 128
            return cb.trellis_depth <= 12 and n_surv <= max_surv
        if cb.bits > 4 or n_surv > 256 or cb.trellis_depth > 10:
            return False
        ops = get_max_gpu_ops()
        return ops is not None and hasattr(ops, "mate_cptc_encode_tiles")

    def _gpu_state_vals(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        sv = self._gpu_sv_cache.get(key)
        if sv is None:
            cb = self.codebook
            vals = decode_state_table(cb)
            sv_len = max(1024, int(vals.shape[0]))
            sv_full = np.zeros((sv_len,), dtype=np.float32)
            sv_full[: vals.shape[0]] = vals
            sv = torch.from_numpy(sv_full).to(device=device, dtype=torch.float32).contiguous()
            self._gpu_sv_cache[key] = sv
        return sv

    def _gpu_tables(self, device: torch.device, n_active: int) -> tuple[torch.Tensor, torch.Tensor]:
        sv = self._gpu_state_vals(device)
        cb = self.codebook
        cfg = torch.tensor(
            [cb.bits, cb.trellis_depth, cb.a0, cb.a1, n_active], dtype=torch.int32, device=device
        ).contiguous()
        return sv, cfg

    def encode_tiles_gpu(
        self,
        tiles: torch.Tensor,
        *,
        d_col: torch.Tensor | None = None,
        h_out: torch.Tensor | None = None,
        subspace_dim: int = 128,
        n_groups: int = 1,
        scale_iters: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [num_tiles, 256] FP32 CUDA tiles via native CUDA C++ or MAX Mojo Viterbi kernel."""
        t = tiles.to(dtype=torch.float32).contiguous()
        assert t.ndim == 2 and t.shape[1] == TILE_LEN and t.is_cuda
        cb = self.codebook
        if cuda_ext.is_available():
            sv = self._gpu_state_vals(t.device)
            return cuda_ext.cptc_encode_tiles(
                t,
                sv,
                cb.bits,
                cb.trellis_depth,
                d_col=d_col,
                h_out=h_out,
                subspace_dim=subspace_dim,
                n_groups=n_groups,
                scale_iters=scale_iters,
            )

        ops = get_max_gpu_ops()
        assert ops is not None
        num_tiles = t.shape[0]
        bpt = (TILE_LEN * cb.bits) // 8
        chunk = 4096
        packed_all = torch.empty((num_tiles, bpt), dtype=torch.uint8, device=t.device)
        scales_all = torch.empty((num_tiles,), dtype=torch.float32, device=t.device)
        t_buf = torch.zeros((chunk, TILE_LEN), dtype=torch.float32, device=t.device)
        p_buf = torch.empty((chunk * 128,), dtype=torch.uint8, device=t.device)
        s_buf = torch.empty((chunk,), dtype=torch.float32, device=t.device)
        for lo in range(0, num_tiles, chunk):
            hi = min(num_tiles, lo + chunk)
            n = hi - lo
            sv, cfg = self._gpu_tables(t.device, n)
            if n == chunk:
                ops.mate_cptc_encode_tiles(p_buf, s_buf, t[lo:hi], sv, cfg)
            else:
                t_buf[:n].copy_(t[lo:hi])
                ops.mate_cptc_encode_tiles(p_buf, s_buf, t_buf, sv, cfg)
            packed_all[lo:hi].copy_(p_buf[: n * bpt].view(n, bpt))
            scales_all[lo:hi].copy_(s_buf[:n])
        return packed_all, scales_all

    def decode_tiles_gpu(self, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Decode [num_tiles, bytes_per_tile] uint8 CUDA tiles via native CUDA C++ or MAX Mojo kernel."""
        p = packed.to(dtype=torch.uint8).contiguous()
        sc = scales.to(dtype=torch.float32).contiguous()
        cb = self.codebook
        if cuda_ext.is_available():
            sv = self._gpu_state_vals(p.device)
            return cuda_ext.cptc_decode_tiles(p, sc, sv, cb.bits, cb.trellis_depth)

        ops = get_max_gpu_ops()
        assert ops is not None
        num_tiles = p.shape[0]
        bpt = p.shape[1]
        chunk = 4096
        out_all = torch.empty((num_tiles, TILE_LEN), dtype=torch.float32, device=p.device)
        p_buf = torch.zeros((chunk * 128,), dtype=torch.uint8, device=p.device)
        s_buf = torch.zeros((chunk,), dtype=torch.float32, device=p.device)
        o_buf = torch.empty((chunk, TILE_LEN), dtype=torch.float32, device=p.device)
        for lo in range(0, num_tiles, chunk):
            hi = min(num_tiles, lo + chunk)
            n = hi - lo
            sv, cfg = self._gpu_tables(p.device, n)
            p_buf[: n * bpt].copy_(p[lo:hi].reshape(-1))
            s_buf[:n].copy_(sc[lo:hi])
            ops.mate_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
            out_all[lo:hi].copy_(o_buf[:n])
        return out_all

    def encode_tiles(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.ascontiguousarray(tiles, dtype=np.float32)
        assert w.ndim == 2 and w.shape[1] == TILE_LEN
        num_tiles = w.shape[0]
        if self.can_use_gpu_op() and (num_tiles >= 64 or cuda_ext.is_available()):
            try:
                dev = torch.device("cuda")
                bpt = (TILE_LEN * self.codebook.bits) // 8
                packed_out = np.empty((num_tiles, bpt), dtype=np.uint8)
                scales_out = np.empty((num_tiles,), dtype=np.float32)
                chunk = 65536
                for lo in range(0, num_tiles, chunk):
                    hi = min(num_tiles, lo + chunk)
                    p_g, s_g = self.encode_tiles_gpu(torch.from_numpy(w[lo:hi]).to(dev))
                    packed_out[lo:hi] = p_g.cpu().numpy()
                    scales_out[lo:hi] = s_g.cpu().numpy()
                return packed_out, scales_out
            except Exception:
                pass

        if is_xor_trellis_2b_codebook(self.codebook):
            ones = np.ones((TILE_LEN,), dtype=np.float32)
            return diagonal_curvature_viterbi_encode(
                w, ones, self.codebook, scale_iters=2, init_scale_grid=(0.92, 0.96, 1.0, 1.04, 1.08)
            )

        bpt = (TILE_LEN * self.codebook.bits) // 8
        packed = np.zeros((num_tiles, bpt), dtype=np.uint8)
        scales = np.zeros((num_tiles,), dtype=np.float32)
        lib = get_lib()
        lut_ptr = np_ptr(self.codebook.lut_f32)
        bits = self.codebook.bits
        depth = self.codebook.trellis_depth
        a0 = self.codebook.a0
        a1 = self.codebook.a1
        beam = self.beam_width

        def _encode_chunk(lo: int, hi: int) -> None:
            lib.mate_cptc_encode_tiles(
                np_ptr(w[lo:hi]),
                lut_ptr,
                np_ptr(packed[lo:hi]),
                np_ptr(scales[lo:hi]),
                hi - lo,
                TILE_LEN,
                bits,
                depth,
                a0,
                a1,
                beam,
            )

        workers = _num_encode_workers()
        if workers <= 1 or num_tiles < 32:
            _encode_chunk(0, num_tiles)
        else:
            n_chunks = min(workers * 2, max(1, num_tiles // 16))
            chunk_sz = (num_tiles + n_chunks - 1) // n_chunks
            pool = _get_tile_pool(workers)
            futs = [
                pool.submit(_encode_chunk, lo, min(num_tiles, lo + chunk_sz))
                for lo in range(0, num_tiles, chunk_sz)
            ]
            for fut in futs:
                fut.result()
        return packed, scales

    def decode_tiles(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        sc = np.ascontiguousarray(scales, dtype=np.float32)
        if is_xor_trellis_2b_codebook(self.codebook):
            sv = decode_state_table(self.codebook)
            return _decode_tiles_state_table_np(
                p, sc, sv, self.codebook.bits, self.codebook.trellis_depth
            )
        if is_ih4_dp4a_lut(self.codebook.lut_f32):
            return _decode_tiles_ih4_np(
                p, sc, self.codebook.bits, self.codebook.trellis_depth,
                self.codebook.a0, self.codebook.a1, float(self.codebook.lut_f32[0]),
            )
        num_tiles = p.shape[0]
        if torch.cuda.is_available() and cuda_ext.is_available():
            try:
                dev = torch.device("cuda")
                out = np.empty((num_tiles, TILE_LEN), dtype=np.float32)
                chunk = 65536
                for lo in range(0, num_tiles, chunk):
                    hi = min(num_tiles, lo + chunk)
                    dec_g = self.decode_tiles_gpu(
                        torch.from_numpy(p[lo:hi]).to(dev),
                        torch.from_numpy(sc[lo:hi]).to(dev),
                    )
                    out[lo:hi] = dec_g.cpu().numpy()
                return out
            except Exception:
                pass

        out = np.zeros((num_tiles, TILE_LEN), dtype=np.float32)
        lib = get_lib()
        lut_ptr = np_ptr(self.codebook.lut_f32)
        bits = self.codebook.bits
        depth = self.codebook.trellis_depth
        a0 = self.codebook.a0
        a1 = self.codebook.a1

        def _decode_chunk(lo: int, hi: int) -> None:
            lib.mate_cptc_decode_tiles_f32(
                np_ptr(p[lo:hi]),
                np_ptr(sc[lo:hi]),
                lut_ptr,
                np_ptr(out[lo:hi]),
                hi - lo,
                TILE_LEN,
                bits,
                depth,
                a0,
                a1,
            )

        workers = _num_encode_workers()
        if workers <= 1 or num_tiles < 256:
            _decode_chunk(0, num_tiles)
        else:
            chunk_sz = (num_tiles + workers - 1) // workers
            pool = _get_tile_pool(workers)
            futs = [
                pool.submit(_decode_chunk, lo, min(num_tiles, lo + chunk_sz))
                for lo in range(0, num_tiles, chunk_sz)
            ]
            for fut in futs:
                fut.result()
        return out


@functools.lru_cache(maxsize=64)
def _get_cached_cptc_codec(
    bits: int = 3,
    trellis_depth: int = 12,
    beam_width: int = 0,
    quantize_lut_to_i8: bool = False,
    poly_alu: bool = False,
    xor_trellis_2b: bool = False,
) -> CPTCTQIRCodec:
    """Return a shared CPTCTQIRCodec instance to preserve _gpu_sv_cache across calls."""
    return CPTCTQIRCodec(
        bits=int(bits),
        trellis_depth=int(trellis_depth),
        beam_width=int(beam_width),
        quantize_lut_to_i8=bool(quantize_lut_to_i8),
        poly_alu=bool(poly_alu),
        xor_trellis_2b=bool(xor_trellis_2b),
    )


def _decode_tiles_state_table_np(
    packed: np.ndarray,
    scales: np.ndarray,
    state_vals: np.ndarray,
    bits: int,
    trellis_depth: int,
    *,
    start_states: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized NumPy tile decoder using a precomputed 2^L state_vals table.

    When start_states is None, uses circular tail-biting bit extraction.
    When start_states is provided (shape [n_tiles], uint32), uses CurveTQ linear
    non-wrapping extraction where bit positions < 0 read from start_states.
    """
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    sc = np.ascontiguousarray(scales, dtype=np.float32)
    sv = np.ascontiguousarray(state_vals, dtype=np.float32)
    n_tiles = p.shape[0]
    if n_tiles == 0:
        return np.zeros((0, TILE_LEN), dtype=np.float32)

    total_bits = TILE_LEN * bits
    m_bits = trellis_depth - bits
    mask = np.uint32((1 << trellis_depth) - 1)

    if start_states is None:
        ext = np.concatenate([p, p[:, :3]], axis=1).astype(np.uint32)
        bit_starts = (np.arange(TILE_LEN, dtype=np.int64) * bits - m_bits) % total_bits
        byte_idx = bit_starts >> 3
        bit_off = (bit_starts & 7).astype(np.uint32)
        q = (
            (
                ext[:, byte_idx]
                | (ext[:, byte_idx + 1] << np.uint32(8))
                | (ext[:, byte_idx + 2] << np.uint32(16))
            )
            >> bit_off
        ) & mask
    else:
        st = np.ascontiguousarray(start_states, dtype=np.uint32).reshape(n_tiles)
        m_mask = np.uint32((1 << m_bits) - 1) if m_bits > 0 else np.uint32(0)
        st = st & m_mask
        # Pad 3 zero bytes at the tail so 24-bit reads never go out of bounds.
        ext = np.concatenate([p, np.zeros((n_tiles, 3), dtype=np.uint8)], axis=1).astype(np.uint32)
        q = np.empty((n_tiles, TILE_LEN), dtype=np.uint32)
        t_idx = np.arange(TILE_LEN, dtype=np.int64)
        bit_pos = t_idx * bits - m_bits
        neg_mask = bit_pos < 0
        pos_cols = t_idx[~neg_mask]
        if pos_cols.size > 0:
            bp_pos = bit_pos[pos_cols]
            bi = bp_pos >> 3
            bo = (bp_pos & 7).astype(np.uint32)
            q[:, pos_cols] = (
                (
                    ext[:, bi]
                    | (ext[:, bi + 1] << np.uint32(8))
                    | (ext[:, bi + 2] << np.uint32(16))
                )
                >> bo
            ) & mask
        for col in t_idx[neg_mask]:
            pre_bits = int(-bit_pos[col])
            rem_bits = trellis_depth - pre_bits
            lo = (st >> np.uint32(m_bits - pre_bits)) & np.uint32((1 << pre_bits) - 1)
            hi = (
                ext[:, 0]
                | (ext[:, 1] << np.uint32(8))
                | (ext[:, 2] << np.uint32(16))
            ) & np.uint32((1 << rem_bits) - 1)
            q[:, int(col)] = (lo | (hi << np.uint32(pre_bits))) & mask

    return (sv[q] * sc[:, None]).astype(np.float32)


def decode_tiles_curvetq_np(
    packed: np.ndarray,
    tile_meta: np.ndarray | torch.Tensor,
    codebook: CPTCCodebook,
) -> np.ndarray:
    """Decode CurveTQ tiles using packed 4-byte tile_meta (FP16 scale | 12b start_state | 4b flags)."""
    scales_f32, start_states, flags = unpack_tile_meta(tile_meta)
    assert isinstance(scales_f32, np.ndarray)
    assert isinstance(start_states, np.ndarray)
    assert isinstance(flags, np.ndarray)
    sv = decode_state_table(codebook)
    use_linear = bool(np.any((flags & np.uint32(MATE_TILE_FLAG_CURVETQ_START)) != 0))
    return _decode_tiles_state_table_np(
        packed,
        scales_f32,
        sv,
        codebook.bits,
        codebook.trellis_depth,
        start_states=start_states if use_linear else None,
    )


def _decode_tiles_ih4_np(
    packed: np.ndarray,
    scales: np.ndarray,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    inv_scale: float,
) -> np.ndarray:
    """Vectorized NumPy IH4-DP4A tile decoder for CPU fallback and dequantize_matrix."""
    total_bits = TILE_LEN * bits
    m_bits = trellis_depth - bits
    mask = np.uint32((1 << trellis_depth) - 1)
    ext = np.concatenate([packed, packed[:, :3]], axis=1).astype(np.uint32)
    bit_starts = (np.arange(TILE_LEN, dtype=np.int64) * bits - m_bits) % total_bits
    byte_idx = bit_starts >> 3
    bit_off = (bit_starts & 7).astype(np.uint32)
    q = ((ext[:, byte_idx] | (ext[:, byte_idx + 1] << np.uint32(8)) | (ext[:, byte_idx + 2] << np.uint32(16))) >> bit_off) & mask
    mult = np.uint32(((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF))
    h = (q * mult).astype(np.uint32)
    s = (
        (h & np.uint32(0xFF))
        + ((h >> np.uint32(8)) & np.uint32(0xFF))
        + ((h >> np.uint32(16)) & np.uint32(0xFF))
        + ((h >> np.uint32(24)) & np.uint32(0xFF))
    ).astype(np.float32)
    return ((s - np.float32(510.0)) * (np.float32(inv_scale) * scales[:, None])).astype(np.float32)


@dataclass(slots=True)
class QuantizedMatrix:
    """Packed CPTC-TQIR weight tensor ready for TrellisLinear or Safetensors export."""

    out_features: int
    in_features: int
    padded_in: int
    bits: int
    trellis_depth: int
    a0: int
    a1: int
    i8_scale: float
    packed: torch.Tensor       # uint8, shape [n_tiles * bytes_per_tile]
    tile_scales: torch.Tensor  # float32, shape [n_tiles]
    lut_f32: torch.Tensor      # float32, shape [64]
    lut_i8: torch.Tensor       # int8, shape [64]
    lut_e2m5: torch.Tensor     # uint8, shape [64]
    signs_in: torch.Tensor     # int8, shape [padded_in]
    role: str = "dense"
    codec: str = CPTCTQIRCodec.name
    subspace_dim: int = SUBSPACE_DIM
    svh: torch.Tensor | None = None        # optional float32, shape [out_features]
    tile_meta: torch.Tensor | None = None  # optional int32 (bit-reinterpreted uint32), shape [n_tiles]

    @property
    def compressed_bytes(self) -> int:
        svh_bytes = self.svh.numel() * 2 if self.svh is not None else 0
        return (
            self.packed.numel()
            + self.tile_scales.numel() * 4
            + self.lut_i8.numel()
            + self.signs_in.numel()
            + svh_bytes
        )

    @property
    def effective_bpw(self) -> float:
        return (self.compressed_bytes * 8.0) / float(self.out_features * self.in_features)


def choose_subspace_dim(in_features: int) -> int:
    """Pick 128 when divisible by 128; otherwise 64 to eliminate padding on 64-aligned models."""
    return 128 if (in_features % 128 == 0) else 64


def pad_in_features(in_features: int, subspace_dim: int | None = None) -> int:
    b = choose_subspace_dim(in_features) if subspace_dim is None else subspace_dim
    return int(math.ceil(in_features / b) * b)


def _pack_to_tiles(w_rot: np.ndarray, subspace_dim: int) -> tuple[np.ndarray, int, int]:
    """Reshape [out_n, padded_in] into subspace-aligned [n_blocks * n_groups, 256] tiles."""
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_pad = np.vstack([w_rot, np.zeros((pad_rows, padded_in), dtype=np.float32)])
    else:
        w_pad = w_rot
    tiles = w_pad.reshape(n_blocks, tile_rows, n_groups, subspace_dim).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tiles.reshape(n_blocks * n_groups, TILE_LEN)), n_blocks, n_groups


def _unpack_from_tiles(tiles: np.ndarray, out_n: int, padded_in: int, subspace_dim: int) -> np.ndarray:
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    arr = tiles.reshape(n_blocks, n_groups, tile_rows, subspace_dim).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(arr.reshape(n_blocks * tile_rows, padded_in)[:out_n])


def compute_esg_permutation(
    channel_energy: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Compute SJTU SAGE Energy-Stratified Grouping (ESG) channel permutation.

    Interleaves high- and low-energy channels across subspace groups via
    serpentine stratification so outlier channels never clump inside one tile.
    Returns a 1D int64 permutation tensor on the same device as channel_energy.
    """
    if channel_energy.ndim != 1:
        raise ValueError(
            f"channel_energy must be 1D, got shape {tuple(channel_energy.shape)}"
        )
    n_channels = int(channel_energy.numel())
    if n_channels <= 0:
        raise ValueError("channel_energy must be non-empty")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    device = channel_energy.device
    if n_channels <= group_size:
        return torch.arange(n_channels, dtype=torch.long, device=device)

    energy = channel_energy.detach().to(dtype=torch.float32)
    sorted_idx = torch.argsort(energy, descending=True, stable=True)

    if n_channels % group_size == 0:
        n_groups = n_channels // group_size
        grid = sorted_idx.reshape(group_size, n_groups).clone()
        grid[1::2] = torch.flip(grid[1::2], dims=(1,))
        return grid.T.contiguous().reshape(-1)

    n_groups = (n_channels + group_size - 1) // group_size
    capacities = [group_size] * (n_channels // group_size) + [n_channels % group_size]
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    sorted_list = sorted_idx.tolist()
    pos = 0
    stratum = 0
    while pos < n_channels:
        group_order = (
            range(n_groups) if (stratum % 2 == 0) else range(n_groups - 1, -1, -1)
        )
        for g in group_order:
            if pos >= n_channels:
                break
            if len(buckets[g]) < capacities[g]:
                buckets[g].append(sorted_list[pos])
                pos += 1
        stratum += 1

    flat = [idx for bucket in buckets for idx in bucket]
    return torch.tensor(flat, dtype=torch.long, device=device)


def compute_gptaq_cross_hessian(
    x_fp: torch.Tensor,
    x_q: torch.Tensor,
) -> torch.Tensor:
    """Compute normalized GPTAQ asymmetric cross-Hessian ((X_fp - X_q)^T @ X_q) / N.

    Matches H = (X_q^T @ X_q) / N in input space [K, K] for activations shaped
    [N, K] or [..., K].
    """
    if x_fp.shape != x_q.shape:
        raise ValueError(f"x_fp shape {tuple(x_fp.shape)} != x_q shape {tuple(x_q.shape)}")
    if x_fp.ndim < 2:
        raise ValueError(f"expected at least 2D activations [..., K], got shape {tuple(x_fp.shape)}")
    k = int(x_fp.shape[-1])
    xf = x_fp.detach().to(dtype=torch.float32).reshape(-1, k)
    xq = x_q.detach().to(dtype=torch.float32).reshape(-1, k)
    n = max(1, int(xq.shape[0]))
    return ((xf - xq).T @ xq) / float(n)


def optimize_signrot_signs(
    x_or_h_diag: torch.Tensor | np.ndarray,
    subspace_dim: int = SUBSPACE_DIM,
    n_passes: int = 2,
    seed: int = 0,
    down_proj_outlier_unify: bool = False,
) -> np.ndarray:
    """Optimize per-channel {-1, +1} Hadamard signs to minimize rotated kurtosis or peak magnitude.

    Accepts 2D/ND activations or weights [..., K] or a 1D Hessian diagonal [K].
    When down_proj_outlier_unify is True, performs SignRot 1-pass massive-outlier
    sign unification per Hadamard block so outlier columns cancel peak magnitude
    rather than stacking constructively under FWHT.
    Returns an int8 sign vector of shape [padded_in] with values in {-1, +1}.
    """
    b = int(subspace_dim)
    if b not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {b}")
    if isinstance(x_or_h_diag, torch.Tensor):
        arr = x_or_h_diag.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(x_or_h_diag, dtype=np.float32)

    if arr.ndim == 1:
        in_features = int(arr.shape[0])
        x2d = np.sqrt(np.maximum(arr, np.float32(0.0))).reshape(1, in_features)
    elif arr.ndim >= 2:
        in_features = int(arr.shape[-1])
        x2d = arr.reshape(-1, in_features)
    else:
        raise ValueError(f"expected 1D or >=2D input, got shape {arr.shape}")

    if in_features <= 0:
        raise ValueError("input must have positive feature dimension")

    padded_in = pad_in_features(in_features, subspace_dim=b)
    if x2d.shape[0] > 256:
        # Preserve top peak-magnitude rows so massive outliers are never dropped by striding.
        n_rows = x2d.shape[0]
        row_peak = np.max(np.abs(x2d), axis=1)
        top_k = 64
        top_idx = np.argpartition(row_peak, -top_k)[-top_k:]
        stride = max(1, n_rows // (256 - top_k))
        stride_idx = np.arange(0, n_rows, stride)[: (256 - top_k)]
        sel_idx = np.unique(np.concatenate([top_idx, stride_idx]))
        x2d = x2d[sel_idx]
    if padded_in > in_features:
        x2d = np.pad(x2d, ((0, 0), (0, padded_in - in_features)), mode="constant")
    x2d = np.ascontiguousarray(x2d, dtype=np.float32)

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=padded_in)
    h_b = np.asarray(_hadamard_matrix(b), dtype=np.float32)
    n_groups = padded_in // b
    passes = max(1, int(n_passes))

    for g in range(n_groups):
        c0 = g * b
        c1 = c0 + b
        xb = x2d[:, c0:c1]
        col_energy = np.sum(xb * xb, axis=0)
        if float(np.max(col_energy)) <= 1e-20:
            continue
        if down_proj_outlier_unify:
            # 1-pass massive-outlier sign unification: order columns by peak magnitude
            # (with L2 energy tie-breaker) and greedily assign signs to suppress post-FWHT peak.
            col_peak = np.max(np.abs(xb), axis=0)
            score = col_peak.astype(np.float64) * 1e6 + np.sqrt(col_energy.astype(np.float64))
            order = np.argsort(-score, kind="stable")
            sb = np.ones((b,), dtype=np.float32)
            y = np.zeros_like(xb, dtype=np.float32)
            for j in order:
                if col_energy[j] <= 1e-20:
                    continue
                term = xb[:, j : j + 1] * h_b[j : j + 1, :]
                y_pos = y + term
                y_neg = y - term
                p_pos = float(np.max(np.abs(y_pos)))
                p_neg = float(np.max(np.abs(y_neg)))
                if abs(p_pos - p_neg) <= 1e-6 * max(p_pos, p_neg, 1e-12):
                    k_pos = float(np.sum((y_pos * y_pos) ** 2))
                    k_neg = float(np.sum((y_neg * y_neg) ** 2))
                    choose_neg = k_neg < k_pos
                else:
                    choose_neg = p_neg < p_pos
                if choose_neg:
                    sb[j] = np.float32(-1.0)
                    y = y_neg
                else:
                    sb[j] = np.float32(1.0)
                    y = y_pos

            if passes > 1:
                cur_peak = float(np.max(np.abs(y)))
                cur_kurt = float(np.sum((y * y) ** 2))
                for _ in range(passes - 1):
                    improved = False
                    for j in order:
                        if col_energy[j] <= 1e-20:
                            break
                        delta = (-2.0 * sb[j]) * xb[:, j : j + 1] * h_b[j : j + 1, :]
                        y_cand = y + delta
                        cand_peak = float(np.max(np.abs(y_cand)))
                        if cand_peak > cur_peak * (1.0 + 1e-7):
                            continue
                        cand_kurt = float(np.sum((y_cand * y_cand) ** 2))
                        if (cand_peak < cur_peak * (1.0 - 1e-6)) or (
                            cand_peak <= cur_peak * (1.0 + 1e-7)
                            and cand_kurt < cur_kurt * (1.0 - 1e-7)
                        ):
                            sb[j] = -sb[j]
                            y = y_cand
                            cur_peak = cand_peak
                            cur_kurt = cand_kurt
                            improved = True
                    if not improved:
                        break
            signs[c0:c1] = np.where(sb >= 0.0, np.int8(1), np.int8(-1))
            continue

        order = np.argsort(-col_energy, kind="stable")
        sb = signs[c0:c1].astype(np.float32, copy=True)
        y = (xb * sb[None, :]) @ h_b
        cur_kurt = float(np.sum((y * y) ** 2))
        for _ in range(passes):
            improved = False
            for j in order:
                if col_energy[j] <= 1e-20:
                    break
                # Flipping sb[j] applies a rank-1 update to the orthogonal Hadamard block.
                delta = (-2.0 * sb[j]) * xb[:, j : j + 1] * h_b[j : j + 1, :]
                y_cand = y + delta
                cand_kurt = float(np.sum((y_cand * y_cand) ** 2))
                if cand_kurt < cur_kurt * (1.0 - 1e-7):
                    sb[j] = -sb[j]
                    y = y_cand
                    cur_kurt = cand_kurt
                    improved = True
            if not improved:
                break
        signs[c0:c1] = np.where(sb >= 0.0, np.int8(1), np.int8(-1))

    return signs


def compute_signrot_down_proj_signs(
    weight: torch.Tensor | np.ndarray,
    subspace_dim: int = 64,
    n_passes: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Compute 1-pass SignRot massive-outlier sign unification signs for down_proj weights."""
    return optimize_signrot_signs(
        weight,
        subspace_dim=subspace_dim,
        n_passes=n_passes,
        seed=seed,
        down_proj_outlier_unify=True,
    )


def compute_svh_scales(
    weight: torch.Tensor | np.ndarray,
    h_out: torch.Tensor | np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-output-channel FP32 scales svh for 2-row tile-scale balance.

    By Cauchy-Schwarz on a 2-row shared-scale tile, pre-dividing W by svh and
    multiplying by svh in the epilogue minimizes output distortion when
    svh_i is proportional to sqrt(row_rms_i) / h_out_i^(1/4).
    """
    if isinstance(weight, torch.Tensor):
        w_np = weight.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        w_np = np.asarray(weight, dtype=np.float32)
    if w_np.ndim != 2:
        raise ValueError(f"expected 2D weight, got shape {w_np.shape}")

    out_features = int(w_np.shape[0])
    row_rms = np.sqrt(np.mean(w_np.astype(np.float64) ** 2, axis=1))
    nz = row_rms > 1e-12
    if not np.any(nz):
        return np.ones((out_features,), dtype=np.float32)

    ref_rms = float(np.mean(row_rms[nz]))
    rel_rms = np.where(nz, row_rms / max(ref_rms, 1e-12), 1.0)
    svh = np.sqrt(np.maximum(rel_rms, 1e-12))

    if h_out is not None:
        if isinstance(h_out, torch.Tensor):
            h_np = h_out.detach().cpu().to(dtype=torch.float64).numpy().reshape(-1)
        else:
            h_np = np.asarray(h_out, dtype=np.float64).reshape(-1)
        if h_np.shape != (out_features,):
            raise ValueError(f"h_out must have shape ({out_features},), got {h_np.shape}")
        h_pos = np.maximum(h_np, 1e-12)
        h_norm = h_pos / max(float(np.mean(h_pos)), 1e-12)
        svh = svh / np.power(h_norm, 0.25)

    svh = np.where(nz, svh, 1.0)
    geo_mean = float(np.exp(np.mean(np.log(np.maximum(svh[nz], 1e-12)))))
    if np.isfinite(geo_mean) and geo_mean > 1e-12:
        svh = np.where(nz, svh / geo_mean, 1.0)
    return np.ascontiguousarray(svh, dtype=np.float32)


def _apply_trust_region_step_np(
    w_rows: np.ndarray,
    step: np.ndarray,
    tr_alpha: float,
) -> np.ndarray:
    """Apply trust-region-bounded Newton step w_rows -= beta * step per output row."""
    alpha = abs(float(tr_alpha))
    if alpha == 0.0:
        return w_rows
    w64 = w_rows.astype(np.float64, copy=False)
    st = np.nan_to_num(step.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    w_norm = np.linalg.norm(w64, axis=1)
    row_scale = np.maximum(np.max(np.abs(st), axis=1), 1e-12)
    st_n = st / row_scale[:, None]
    s_norm_n = np.linalg.norm(st_n, axis=1)
    s_norm = s_norm_n * row_scale
    max_step = alpha * w_norm
    finite = np.isfinite(s_norm) & np.isfinite(w_norm)
    clamp = finite & (s_norm > max_step) & (s_norm_n > 1e-12)
    keep = finite & (s_norm <= max_step) & (s_norm > 1e-12)
    delta = np.zeros_like(st)
    if np.any(keep):
        delta[keep] = st[keep]
    if np.any(clamp):
        delta[clamp] = (max_step[clamp] / np.maximum(s_norm_n[clamp], 1e-12))[:, None] * st_n[clamp]
    return (w64 - delta).astype(np.float32)


def _ldlq_group_quantize(
    w_rot: np.ndarray,
    hessian_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
    energy_ordering: bool = True,
    dx_x_rot: np.ndarray | None = None,
    gptaq_alpha: float = 0.25,
    grad_w_rot: np.ndarray | None = None,
    tr_alpha: float = 0.25,
    h_out: np.ndarray | None = None,
    jarq_iters: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Hessian-aware LDLQ error feedback across subspace groups + Mojo Viterbi.

    When energy_ordering is True, subspace groups are permuted offline before
    Cholesky LDLQ so highest-curvature groups (largest block Hessian trace) are
    quantized first and their errors are compensated by downstream lower-energy
    groups, then tiles are unpermuted back to original group order with zero
    runtime overhead and zero extra checkpoint bytes.
    """
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_work = np.vstack([w_rot.copy(), np.zeros((pad_rows, padded_in), dtype=np.float32)])
    else:
        w_work = w_rot.copy()

    c_work = dx_x_rot
    g_work = grad_w_rot
    if energy_ordering and n_groups > 1:
        group_energy = (
            np.diag(hessian_rot).astype(np.float64).reshape(n_groups, subspace_dim).sum(axis=1)
        )
        desc_order = np.argsort(-group_energy, kind="stable")
        # Reverse-order LDLQ quantizes index (n_groups - 1) first and feeds error
        # into indices 0 .. g-1, so place highest-energy groups at the end.
        perm = desc_order[::-1].copy()
        if not np.array_equal(perm, np.arange(n_groups)):
            col_perm = (
                perm[:, None] * subspace_dim + np.arange(subspace_dim, dtype=np.int64)[None, :]
            ).reshape(-1)
            w_work = np.ascontiguousarray(w_work[:, col_perm])
            h_work = np.ascontiguousarray(hessian_rot[np.ix_(col_perm, col_perm)])
            if c_work is not None:
                c_work = np.ascontiguousarray(c_work[np.ix_(col_perm, col_perm)])
            if g_work is not None:
                g_work = np.ascontiguousarray(g_work[:, col_perm])
        else:
            h_work = hessian_rot
    else:
        perm = np.arange(n_groups, dtype=np.int64)
        h_work = hessian_rot

    # Compute Cholesky + upper-triangular inverse R^-1 once (uses GPU when available for large K).
    dev = torch.device("cuda") if (torch.cuda.is_available() and padded_in >= 1024) else torch.device("cpu")
    try:
        h_t = torch.from_numpy(h_work).to(device=dev, dtype=torch.float64)
        diag_mean = float(h_t.diagonal().mean().item())
        if diag_mean <= 0.0:
            diag_mean = 1.0
        idx = torch.arange(padded_in, device=dev)
        h_t[idx, idx] += damp * diag_mean
        try:
            l_mat = torch.linalg.cholesky(h_t)
        except RuntimeError:
            h_t[idx, idx] += 0.1 * diag_mean
            l_mat = torch.linalg.cholesky(h_t)
        r_t = l_mat.T.contiguous()
        eye = torch.eye(padded_in, device=dev, dtype=torch.float64)
        r_inv_t = torch.linalg.solve_triangular(r_t, eye, upper=True)
        r_mat = r_t.cpu().numpy()
        r_inv = r_inv_t.cpu().numpy()
        del h_t, l_mat, r_t, eye, r_inv_t
    except RuntimeError:
        h_t = torch.from_numpy(h_work).to(dtype=torch.float64)
        diag_mean = float(h_t.diagonal().mean().item())
        if diag_mean <= 0.0:
            diag_mean = 1.0
        idx = torch.arange(padded_in)
        h_t[idx, idx] += damp * diag_mean
        try:
            l_mat = torch.linalg.cholesky(h_t)
        except RuntimeError:
            h_t[idx, idx] += 0.1 * diag_mean
            l_mat = torch.linalg.cholesky(h_t)
        r_t = l_mat.T.contiguous()
        eye = torch.eye(padded_in, dtype=torch.float64)
        r_inv = torch.linalg.solve_triangular(r_t, eye, upper=True).numpy()
        r_mat = r_t.numpy()

    # GPTAQ asymmetric calibration: shift target weights by alpha * W @ C @ H_damp^-1
    # so the LDLQ sweep minimizes ||X_q W_q^T - X_fp W^T||_F^2.
    if c_work is not None and gptaq_alpha != 0.0:
        p_mat = (c_work.astype(np.float64) @ r_inv) @ r_inv.T
        w_work[:out_n] += (float(gptaq_alpha) * (w_work[:out_n].astype(np.float64) @ p_mat)).astype(
            np.float32
        )

    # G^2PTQ trust-region first-order gradient compensation: W <- W - beta * (G @ H^-1).
    if g_work is not None and tr_alpha != 0.0:
        step = (g_work[:out_n].astype(np.float64) @ r_inv) @ r_inv.T
        w_work[:out_n] = _apply_trust_region_step_np(w_work[:out_n], step, tr_alpha)

    row_w_3d: np.ndarray | None = None
    if h_out is not None:
        rw_pad = np.zeros((n_blocks * tile_rows,), dtype=np.float64)
        ho_flat = np.asarray(h_out, dtype=np.float64).reshape(-1)
        n_copy = min(out_n, ho_flat.size)
        rw_pad[:n_copy] = np.maximum(ho_flat[:n_copy], 1e-12)
        row_w_3d = rw_pad.reshape(n_blocks, tile_rows, 1)

    n_jarq = max(1, int(jarq_iters))
    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = np.zeros((n_blocks, n_groups, bpt), dtype=np.uint8)
    scales_grid = np.zeros((n_blocks, n_groups), dtype=np.float32)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        block = w_work[:, c0:c1]
        tiles_g = np.ascontiguousarray(block.reshape(n_blocks, TILE_LEN), dtype=np.float32)
        l_gg = r_mat[c0:c1, c0:c1].T
        s_gg = l_gg @ l_gg.T
        p_g, s_g = codec.encode_tiles(tiles_g)

        if row_w_3d is not None or n_jarq > 1:
            blk64 = block.astype(np.float64)
            blk_3d = blk64.reshape(n_blocks, tile_rows, subspace_dim)

            def _refit_np(p_c: np.ndarray, s_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                dec = codec.decode_tiles(p_c, s_c).reshape(n_blocks, tile_rows, subspace_dim)
                safe = np.where(np.abs(s_c) > np.float32(1e-12), s_c, np.float32(1.0))
                u_b = (dec / safe[:, None, None]).reshape(n_blocks * tile_rows, subspace_dim).astype(np.float64)
                u_s = u_b @ s_gg
                num_3 = (blk64 * u_s).reshape(n_blocks, tile_rows, subspace_dim)
                den_3 = (u_b * u_s).reshape(n_blocks, tile_rows, subspace_dim)
                if row_w_3d is not None:
                    num = (row_w_3d * num_3).sum(axis=(1, 2))
                    den = (row_w_3d * den_3).sum(axis=(1, 2))
                else:
                    num = num_3.sum(axis=(1, 2))
                    den = den_3.sum(axis=(1, 2))
                valid = (np.abs(s_c) > 1e-12) & (den > 1e-12) & np.isfinite(num) & np.isfinite(den)
                s_opt = np.where(valid, num / np.maximum(den, 1e-12), s_c.astype(np.float64))
                s_ref = np.where((s_opt > 0.0) & np.isfinite(s_opt), s_opt, s_c.astype(np.float64)).astype(np.float32)
                dec_ref = (u_b.reshape(n_blocks, tile_rows, subspace_dim) * s_ref[:, None, None]).reshape(
                    n_blocks * tile_rows, subspace_dim
                )
                err = blk64 - dec_ref
                es = err @ s_gg
                loss_3 = (err * es).reshape(n_blocks, tile_rows, subspace_dim)
                loss = (row_w_3d * loss_3).sum(axis=(1, 2)) if row_w_3d is not None else loss_3.sum(axis=(1, 2))
                return s_ref, dec_ref.astype(np.float32), loss

            best_p = p_g
            best_s, best_dec, best_loss = _refit_np(p_g, s_g)
            if n_jarq > 1:
                d_diag = np.maximum(np.diag(s_gg), 1e-12)
                s_off_inv_d = (s_gg - np.diag(d_diag)) / d_diag[None, :]
                blk_norm = np.linalg.norm(blk_3d.reshape(n_blocks, TILE_LEN), axis=1)
                for it in range(1, n_jarq):
                    dw = (blk64 - best_dec.astype(np.float64)) @ s_off_inv_d
                    dw_flat = dw.reshape(n_blocks, TILE_LEN)
                    dw_norm = np.maximum(np.linalg.norm(dw_flat, axis=1), 1e-12)
                    cap = np.minimum(1.0, (0.5 * blk_norm) / dw_norm)
                    eta = 0.5 / float(it)
                    w_cand = np.ascontiguousarray(
                        (blk_3d.reshape(n_blocks, TILE_LEN) + (eta * cap)[:, None] * dw_flat).astype(np.float32)
                    )
                    p_cand, s_cand_raw = codec.encode_tiles(w_cand)
                    s_cand, dec_cand, cand_loss = _refit_np(p_cand, s_cand_raw)
                    improved = (cand_loss < best_loss) & np.isfinite(cand_loss)
                    if not np.any(improved):
                        break
                    best_loss = np.where(improved, cand_loss, best_loss)
                    best_p = np.where(improved[:, None], p_cand, best_p)
                    best_s = np.where(improved, s_cand, best_s)
                    best_dec = np.where(
                        improved[:, None, None],
                        dec_cand.reshape(n_blocks, tile_rows, subspace_dim),
                        best_dec.reshape(n_blocks, tile_rows, subspace_dim),
                    ).reshape(n_blocks * tile_rows, subspace_dim)
            p_g, s_g, dec_g = best_p, best_s, best_dec
        else:
            dec_g = codec.decode_tiles(p_g, s_g).reshape(n_blocks * tile_rows, subspace_dim) if g > 0 else None

        orig_g = int(perm[g])
        packed_grid[:, orig_g, :] = p_g
        scales_grid[:, orig_g] = s_g

        if g > 0:
            err_g = (block - dec_g).astype(np.float64)
            # Block identity for upper-triangular R: R_00^-1 R_01 = -(R^-1)_01 R_11.
            fb = -(r_inv[:c0, c0:c1] @ r_mat[c0:c1, c0:c1]).T
            w_work[:, :c0] += (err_g @ fb).astype(np.float32)

    return (
        np.ascontiguousarray(packed_grid.reshape(n_blocks * n_groups, bpt)),
        np.ascontiguousarray(scales_grid.reshape(n_blocks * n_groups)),
    )


def _pack_cptc_symbols(syms: np.ndarray, bits: int) -> np.ndarray:
    """Pack [n_tiles, 256] symbol indices (0..2^bits-1) LSB-first into CPTC tile bytes."""
    n_tiles = syms.shape[0]
    s = np.ascontiguousarray(syms, dtype=np.uint8)
    if bits == 1:
        return np.ascontiguousarray(np.packbits(s & 1, axis=1, bitorder="little"), dtype=np.uint8)
    if bits == 2:
        return np.ascontiguousarray(
            (s[:, 0::4] & 3)
            | ((s[:, 1::4] & 3) << 2)
            | ((s[:, 2::4] & 3) << 4)
            | ((s[:, 3::4] & 3) << 6),
            dtype=np.uint8,
        )
    if bits == 4:
        return np.ascontiguousarray(
            (s[:, 0::2] & 0x0F) | ((s[:, 1::2] & 0x0F) << 4),
            dtype=np.uint8,
        )
    bit_shifts = np.arange(bits, dtype=np.uint8)[None, None, :]
    bit_planes = ((s[:, :, None] >> bit_shifts) & 1).reshape(n_tiles, TILE_LEN * bits)
    return np.ascontiguousarray(
        np.packbits(bit_planes, axis=1, bitorder="little"),
        dtype=np.uint8,
    )


def _viterbi_pass1(
    w_norm: np.ndarray,
    dc: np.ndarray,
    prev_table: np.ndarray,
    sv_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained forward Viterbi pass returning (min_cost[B], best_state[B])."""
    bsz = w_norm.shape[0]
    n_surv = sv_table.shape[0]
    costs = np.zeros((bsz, n_surv), dtype=np.float32)
    for t in range(TILE_LEN):
        diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
        branch = dc[:, t : t + 1, None] * (diff * diff)
        cand = costs[:, prev_table] + branch
        costs = np.min(cand, axis=2)
    best_s = np.argmin(costs, axis=1).astype(np.int32)
    min_c = costs[np.arange(bsz, dtype=np.int32), best_s]
    return min_c, best_s


def _viterbi_pass2_traceback(
    w_norm: np.ndarray,
    dc: np.ndarray,
    start_s: np.ndarray,
    prev_table: np.ndarray,
    sv_table: np.ndarray,
    state_vals: np.ndarray,
    bits: int,
    m_bits: int,
    surv_mask: int,
    bp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrained circular Viterbi pass + traceback returning (syms[B, 256], u_path[B, 256])."""
    bsz = w_norm.shape[0]
    n_surv = sv_table.shape[0]
    batch_arange = np.arange(bsz, dtype=np.int32)
    costs = np.full((bsz, n_surv), np.float32(1e30), dtype=np.float32)
    costs[batch_arange, start_s] = np.float32(0.0)
    for t in range(TILE_LEN):
        diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
        branch = dc[:, t : t + 1, None] * (diff * diff)
        cand = costs[:, prev_table] + branch
        best_d = np.argmin(cand, axis=2)
        bp[t] = best_d.astype(np.uint8)
        costs = np.take_along_axis(cand, best_d[:, :, None], axis=2).squeeze(2)

    syms = np.empty((bsz, TILE_LEN), dtype=np.uint8)
    u_path = np.empty((bsz, TILE_LEN), dtype=np.float32)
    cur_s = start_s.copy()
    for t in range(TILE_LEN - 1, -1, -1):
        d_t = bp[t, batch_arange, cur_s].astype(np.int32)
        q_t = (cur_s << bits) | d_t
        syms[:, t] = (q_t >> m_bits).astype(np.uint8)
        u_path[:, t] = state_vals[q_t]
        cur_s = q_t & surv_mask
    return syms, u_path


def _resolve_tile_row_weights(
    h_out: np.ndarray | None,
    n_tiles: int,
    tile_rows: int,
) -> np.ndarray | None:
    if h_out is None:
        return None
    ho = np.asarray(h_out, dtype=np.float32)
    if ho.ndim == 1 and ho.shape[0] == tile_rows:
        rw = np.broadcast_to(ho[None, :], (n_tiles, tile_rows))
    elif ho.ndim == 1 and ho.shape[0] == n_tiles * tile_rows:
        rw = ho.reshape(n_tiles, tile_rows)
    elif ho.ndim == 2 and ho.shape == (n_tiles, tile_rows):
        rw = ho
    elif ho.ndim == 1 and ho.shape[0] < n_tiles * tile_rows:
        pad = np.ones((n_tiles * tile_rows,), dtype=np.float32)
        pad[: ho.shape[0]] = ho
        rw = pad.reshape(n_tiles, tile_rows)
    else:
        raise ValueError(
            f"h_out shape {ho.shape} incompatible with n_tiles={n_tiles}, tile_rows={tile_rows}"
        )
    return np.maximum(rw, np.float32(1e-12)).astype(np.float32, copy=False)


def diagonal_curvature_viterbi_encode(
    tiles: np.ndarray,
    col_weights: np.ndarray,
    codebook: CPTCCodebook,
    *,
    scale_iters: int = 2,
    tile_chunk: int = 128,
    h_out: np.ndarray | None = None,
    init_scale_grid: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08),
    schur_hessian: np.ndarray | None = None,
    schur_block: int = 16,
    subspace_dim: int = SUBSPACE_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Curvature-weighted multi-pass tail-biting Viterbi with optional 16-col Schur feedback.

    Minimizes sum_t w_t * (x_t - scale * c(q_t))^2 (or block-Hessian distortion
    when schur_hessian is provided) while keeping the H_128/H_64 Hadamard rotation
    and CPTC-TQIR bitstream format completely intact.
    """
    w = np.ascontiguousarray(tiles, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != TILE_LEN:
        raise ValueError(f"expected tiles shape [N, {TILE_LEN}], got {w.shape}")
    if subspace_dim not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {subspace_dim}")
    n_tiles = w.shape[0]
    tile_rows = TILE_LEN // subspace_dim
    bits = int(codebook.bits)
    depth = int(codebook.trellis_depth)
    m_bits = depth - bits
    n_surv = 1 << m_bits
    n_sym = 1 << bits
    surv_mask = n_surv - 1
    bpt = (TILE_LEN * bits) // 8

    cw = np.asarray(col_weights, dtype=np.float32)
    if cw.ndim == 1 and cw.shape[0] == subspace_dim:
        cw_mat = np.broadcast_to(np.tile(cw, tile_rows)[None, :], (n_tiles, TILE_LEN))
    elif cw.ndim == 1 and cw.shape[0] == TILE_LEN:
        cw_mat = np.broadcast_to(cw[None, :], (n_tiles, TILE_LEN))
    elif cw.shape == (n_tiles, TILE_LEN):
        cw_mat = cw
    else:
        raise ValueError(f"col_weights shape {cw.shape} incompatible with tiles {w.shape}")

    row_w_all = _resolve_tile_row_weights(h_out, n_tiles, tile_rows)
    if row_w_all is not None:
        cw_mat = cw_mat * np.repeat(row_w_all, subspace_dim, axis=1)

    cw_pos = np.maximum(cw_mat, np.float32(1e-12))
    cw_norm = (cw_pos / np.maximum(np.mean(cw_pos, axis=1, keepdims=True), np.float32(1e-12))).astype(
        np.float32
    )

    if n_tiles == 0:
        return np.zeros((0, bpt), dtype=np.uint8), np.zeros((0,), dtype=np.float32)

    state_vals = decode_state_table(codebook).astype(np.float32, copy=False)

    # For very large survivor counts (n_surv > 256), encode with standard Viterbi then
    # apply exact closed-form diagonal-curvature scale refinement.
    if n_surv > 256:
        codec_tmp = _get_cached_cptc_codec(
            bits=bits,
            trellis_depth=depth,
            poly_alu=is_ih4_dp4a_lut(codebook.lut_f32),
        )
        packed, scales = codec_tmp.encode_tiles(w)
        dec = codec_tmp.decode_tiles(packed, scales)
        safe_s = np.where(np.abs(scales) > np.float32(1e-12), scales, np.float32(1.0))
        u = dec / safe_s[:, None]
        num = np.sum(cw_norm * w * u, axis=1)
        den = np.sum(cw_norm * u * u, axis=1)
        opt_scales = np.where(
            den > np.float32(1e-12),
            num / np.maximum(den, np.float32(1e-12)),
            scales,
        ).astype(np.float32)
        return packed, opt_scales

    # Precompute transition tables: q[next_s, d] = (next_s << bits) | d, prev[next_s, d] = q & surv_mask.
    next_s_idx = np.arange(n_surv, dtype=np.int32)[:, None]
    d_idx = np.arange(n_sym, dtype=np.int32)[None, :]
    q_table = (next_s_idx << bits) | d_idx          # [n_surv, n_sym]
    prev_table = q_table & surv_mask                 # [n_surv, n_sym]
    sv_table = state_vals[q_table]                   # [n_surv, n_sym]

    use_schur = (
        schur_hessian is not None
        and schur_block > 0
        and schur_block < subspace_dim
        and (subspace_dim % schur_block == 0)
    )
    s_gg_64: np.ndarray | None = None
    schur_fbs: list[tuple[int, int, np.ndarray]] = []
    if use_schur:
        s_gg_64 = np.asarray(schur_hessian, dtype=np.float64)
        if s_gg_64.shape != (subspace_dim, subspace_dim):
            raise ValueError(
                f"schur_hessian must have shape ({subspace_dim}, {subspace_dim}), got {s_gg_64.shape}"
            )
        s_reg = s_gg_64.copy()
        d_mean = float(np.mean(np.diag(s_reg)))
        if d_mean <= 0.0:
            d_mean = 1.0
        idx_b = np.arange(subspace_dim)
        s_reg[idx_b, idx_b] += 1e-6 * d_mean
        try:
            l_sub = np.linalg.cholesky(s_reg)
        except np.linalg.LinAlgError:
            s_reg[idx_b, idx_b] += 1e-2 * d_mean
            l_sub = np.linalg.cholesky(s_reg)
        r_sub = l_sub.T
        r_sub_inv = np.linalg.solve(r_sub, np.eye(subspace_dim, dtype=np.float64))
        n_sub = subspace_dim // schur_block
        for sb in range(n_sub - 1, 0, -1):
            c0 = sb * schur_block
            c1 = c0 + schur_block
            fb_sb = -(r_sub_inv[:c0, c0:c1] @ r_sub[c0:c1, c0:c1]).T
            schur_fbs.append((c0, c1, fb_sb))

    packed_out = np.empty((n_tiles, bpt), dtype=np.uint8)
    scales_out = np.empty((n_tiles,), dtype=np.float32)
    n_iters = max(1, int(scale_iters))
    grid_mults = tuple(float(m) for m in init_scale_grid) if len(init_scale_grid) > 0 else (1.0,)

    for lo in range(0, n_tiles, tile_chunk):
        hi = min(n_tiles, lo + tile_chunk)
        bsz = hi - lo
        wc = w[lo:hi]
        dc = cw_norm[lo:hi]
        rw_c = (
            row_w_all[lo:hi].astype(np.float64)
            if row_w_all is not None
            else np.ones((bsz, tile_rows), dtype=np.float64)
        )

        # Weighted RMS initialization + optional 5-point scale grid search.
        rms = np.sqrt(
            np.sum(dc * wc * wc, axis=1) / np.maximum(np.sum(dc, axis=1), np.float32(1e-12))
        ).astype(np.float32)
        rms = np.where(rms > np.float32(1e-8), rms, np.float32(1.0))

        if len(grid_mults) > 1:
            best_init_cost = np.full((bsz,), np.float32(1e30), dtype=np.float32)
            sc = rms.copy()
            start_s = np.zeros((bsz,), dtype=np.int32)
            for mult in grid_mults:
                cand_s = (rms * np.float32(mult)).astype(np.float32)
                min_c, cand_state = _viterbi_pass1(wc / cand_s[:, None], dc, prev_table, sv_table)
                # Multiply normalized Viterbi cost by s^2 to compare true unnormalized distortion.
                unnorm_c = (cand_s * cand_s) * min_c
                better = unnorm_c < best_init_cost
                best_init_cost = np.where(better, unnorm_c, best_init_cost)
                sc = np.where(better, cand_s, sc)
                start_s = np.where(better, cand_state, start_s)
        else:
            sc = (rms * np.float32(grid_mults[0])).astype(np.float32)
            _, start_s = _viterbi_pass1(wc / sc[:, None], dc, prev_table, sv_table)

        bp = np.empty((TILE_LEN, bsz, n_surv), dtype=np.uint8)
        best_syms = np.zeros((bsz, TILE_LEN), dtype=np.uint8)
        best_u = np.zeros((bsz, TILE_LEN), dtype=np.float32)
        best_sc = sc.copy()
        best_err = np.full((bsz,), np.float32(1e30), dtype=np.float32)

        for it in range(n_iters):
            w_norm = wc / sc[:, None]
            if it > 0:
                _, start_s = _viterbi_pass1(w_norm, dc, prev_table, sv_table)

            syms, u_path = _viterbi_pass2_traceback(
                w_norm, dc, start_s, prev_table, sv_table, state_vals, bits, m_bits, surv_mask, bp
            )

            # Exact closed-form curvature-weighted tile scale update.
            num = np.sum(dc * wc * u_path, axis=1)
            den = np.sum(dc * u_path * u_path, axis=1)
            new_sc = np.where(
                den > np.float32(1e-12),
                num / np.maximum(den, np.float32(1e-12)),
                sc,
            ).astype(np.float32)
            eval_sc = np.where(np.abs(new_sc) > np.float32(1e-8), new_sc, sc)
            err_it = np.sum(dc * (wc - eval_sc[:, None] * u_path) ** 2, axis=1)
            improved = (it == 0) | (err_it < best_err)
            best_err = np.where(improved, err_it, best_err)
            best_sc = np.where(improved, eval_sc, best_sc)
            best_syms = np.where(improved[:, None], syms, best_syms)
            best_u = np.where(improved[:, None], u_path, best_u)
            sc = eval_sc

        # Optional 16-col intra-tile Schur feedback refinement with per-tile exact acceptance.
        if use_schur and s_gg_64 is not None:
            w_3d = wc.reshape(bsz, tile_rows, subspace_dim).astype(np.float64)

            def _schur_scale_and_loss(u_2d: np.ndarray, fb_sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                u_3d = u_2d.reshape(bsz, tile_rows, subspace_dim).astype(np.float64)
                us = np.einsum("nrk,kj->nrj", u_3d, s_gg_64)
                num_s = np.sum(rw_c[:, :, None] * w_3d * us, axis=(1, 2))
                den_s = np.sum(rw_c[:, :, None] * u_3d * us, axis=(1, 2))
                s_opt = np.where(den_s > 1e-12, num_s / np.maximum(den_s, 1e-12), fb_sc.astype(np.float64))
                s_opt = np.where(np.abs(s_opt) > 1e-8, s_opt, fb_sc.astype(np.float64))
                err_3d = w_3d - s_opt[:, None, None] * u_3d
                es = np.einsum("nrk,kj->nrj", err_3d, s_gg_64)
                hloss = np.sum(rw_c[:, :, None] * err_3d * es, axis=(1, 2))
                return s_opt.astype(np.float32), hloss

            best_sc, best_hloss = _schur_scale_and_loss(best_u, best_sc)
            for _ in range(2):
                dec_3d = (best_u * best_sc[:, None]).reshape(bsz, tile_rows, subspace_dim).astype(np.float64)
                w_adj = w_3d.copy()
                for c0, c1, fb_sb in schur_fbs:
                    err_sb = w_adj[:, :, c0:c1] - dec_3d[:, :, c0:c1]
                    w_adj[:, :, :c0] += np.einsum("nrk,kj->nrj", err_sb, fb_sb)
                w_adj_2d = w_adj.reshape(bsz, TILE_LEN).astype(np.float32)
                w_adj_norm = w_adj_2d / best_sc[:, None]
                _, cand_start = _viterbi_pass1(w_adj_norm, dc, prev_table, sv_table)
                cand_syms, cand_u = _viterbi_pass2_traceback(
                    w_adj_norm, dc, cand_start, prev_table, sv_table, state_vals, bits, m_bits, surv_mask, bp
                )
                cand_sc, cand_hloss = _schur_scale_and_loss(cand_u, best_sc)
                accept = cand_hloss < best_hloss
                if not np.any(accept):
                    break
                best_hloss = np.where(accept, cand_hloss, best_hloss)
                best_sc = np.where(accept, cand_sc, best_sc)
                best_syms = np.where(accept[:, None], cand_syms, best_syms)
                best_u = np.where(accept[:, None], cand_u, best_u)

        packed_out[lo:hi] = _pack_cptc_symbols(best_syms, bits)
        scales_out[lo:hi] = best_sc

    return packed_out, scales_out


def curvature_schur_viterbi_encode(
    tiles: np.ndarray,
    col_weights: np.ndarray,
    codebook: CPTCCodebook,
    *,
    schur_hessian: np.ndarray | None = None,
    schur_block: int = 16,
    h_out: np.ndarray | None = None,
    scale_iters: int = 3,
    init_scale_grid: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08),
    subspace_dim: int = SUBSPACE_DIM,
    tile_chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-pass curvature-weighted Viterbi + 16-col intra-tile Schur feedback encoder."""
    return diagonal_curvature_viterbi_encode(
        tiles,
        col_weights,
        codebook,
        scale_iters=scale_iters,
        tile_chunk=tile_chunk,
        h_out=h_out,
        init_scale_grid=init_scale_grid,
        schur_hessian=schur_hessian,
        schur_block=schur_block,
        subspace_dim=subspace_dim,
    )


def schur_replay_block_scales(
    w_block: np.ndarray,
    u_block: np.ndarray,
    schur_block: np.ndarray,
    subspace_dim: int,
    fallback_scales: np.ndarray | None = None,
    h_out: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form Schur-complement block-Hessian optimal tile scales.

    Given rotated block weights W_g [n_blocks * tile_rows, B], unit-scale decoded
    codewords U_g [n_blocks * tile_rows, B], and block Schur complement S_gg [B, B],
    computes s* = tr(H_G W_g S_gg U_g^T) / tr(H_G U_g S_gg U_g^T) per 256-weight tile.
    """
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = w_block.shape[0] // tile_rows
    w64 = np.asarray(w_block, dtype=np.float64)
    u64 = np.asarray(u_block, dtype=np.float64)
    s64 = np.asarray(schur_block, dtype=np.float64)
    us = u64 @ s64
    num_3d = (w64 * us).reshape(n_blocks, tile_rows, subspace_dim)
    den_3d = (u64 * us).reshape(n_blocks, tile_rows, subspace_dim)
    if h_out is not None:
        rw = _resolve_tile_row_weights(h_out, n_blocks, tile_rows)
        assert rw is not None
        rw64 = rw.astype(np.float64)[:, :, None]
        num = (rw64 * num_3d).sum(axis=(1, 2))
        den = (rw64 * den_3d).sum(axis=(1, 2))
    else:
        num = num_3d.sum(axis=(1, 2))
        den = den_3d.sum(axis=(1, 2))
    fb = (
        np.ones((n_blocks,), dtype=np.float64)
        if fallback_scales is None
        else np.asarray(fallback_scales, dtype=np.float64)
    )
    opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), fb)
    return np.ascontiguousarray(opt, dtype=np.float32)


def _viterbi_curvetq_1pass_traceback(
    w_norm: np.ndarray,
    dc: np.ndarray,
    prev_table: np.ndarray,
    sv_table: np.ndarray,
    state_vals: np.ndarray,
    bits: int,
    m_bits: int,
    surv_mask: int,
    bp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass unconstrained CurveTQ Viterbi + traceback returning (syms, u_path, start_states)."""
    bsz = w_norm.shape[0]
    n_surv = sv_table.shape[0]
    batch_arange = np.arange(bsz, dtype=np.int32)
    costs = np.zeros((bsz, n_surv), dtype=np.float32)
    for t in range(TILE_LEN):
        diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
        branch = dc[:, t : t + 1, None] * (diff * diff)
        cand = costs[:, prev_table] + branch
        best_d = np.argmin(cand, axis=2)
        bp[t] = best_d.astype(np.uint8)
        costs = np.take_along_axis(cand, best_d[:, :, None], axis=2).squeeze(2)

    syms = np.empty((bsz, TILE_LEN), dtype=np.uint8)
    u_path = np.empty((bsz, TILE_LEN), dtype=np.float32)
    cur_s = np.argmin(costs, axis=1).astype(np.int32)
    for t in range(TILE_LEN - 1, -1, -1):
        d_t = bp[t, batch_arange, cur_s].astype(np.int32)
        q_t = (cur_s << bits) | d_t
        syms[:, t] = (q_t >> m_bits).astype(np.uint8)
        u_path[:, t] = state_vals[q_t]
        cur_s = q_t & surv_mask
    return syms, u_path, cur_s.astype(np.uint32)


def curvetq_viterbi_encode(
    tiles: np.ndarray,
    codebook: CPTCCodebook,
    *,
    col_weights: np.ndarray | None = None,
    h_out: np.ndarray | None = None,
    scale_iters: int = 2,
    subspace_dim: int = SUBSPACE_DIM,
    tile_chunk: int = 128,
    init_scale_grid: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass unconstrained CurveTQ Viterbi encoder emitting packed bits, scales, and uint32 tile_meta."""
    w = np.ascontiguousarray(tiles, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != TILE_LEN:
        raise ValueError(f"expected tiles shape [N, {TILE_LEN}], got {w.shape}")
    if subspace_dim not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {subspace_dim}")

    n_tiles = w.shape[0]
    tile_rows = TILE_LEN // subspace_dim
    bits = int(codebook.bits)
    depth = int(codebook.trellis_depth)
    m_bits = depth - bits
    if m_bits > 12:
        raise ValueError(f"CurveTQ explicit start_state supports m_bits <= 12, got {m_bits}")
    n_surv = 1 << m_bits
    n_sym = 1 << bits
    surv_mask = n_surv - 1
    bpt = (TILE_LEN * bits) // 8

    if n_tiles == 0:
        return (
            np.zeros((0, bpt), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.uint32),
        )

    if col_weights is None:
        cw_mat = np.ones((n_tiles, TILE_LEN), dtype=np.float32)
    else:
        cw = np.asarray(col_weights, dtype=np.float32)
        if cw.ndim == 1 and cw.shape[0] == subspace_dim:
            cw_mat = np.broadcast_to(np.tile(cw, tile_rows)[None, :], (n_tiles, TILE_LEN))
        elif cw.ndim == 1 and cw.shape[0] == TILE_LEN:
            cw_mat = np.broadcast_to(cw[None, :], (n_tiles, TILE_LEN))
        elif cw.shape == (n_tiles, TILE_LEN):
            cw_mat = cw
        else:
            raise ValueError(f"col_weights shape {cw.shape} incompatible with tiles {w.shape}")

    row_w_all = _resolve_tile_row_weights(h_out, n_tiles, tile_rows)
    if row_w_all is not None:
        cw_mat = cw_mat * np.repeat(row_w_all, subspace_dim, axis=1)

    cw_pos = np.maximum(cw_mat, np.float32(1e-12))
    cw_norm = (cw_pos / np.maximum(np.mean(cw_pos, axis=1, keepdims=True), np.float32(1e-12))).astype(
        np.float32
    )

    state_vals = decode_state_table(codebook).astype(np.float32, copy=False)
    next_s_idx = np.arange(n_surv, dtype=np.int32)[:, None]
    d_idx = np.arange(n_sym, dtype=np.int32)[None, :]
    q_table = (next_s_idx << bits) | d_idx
    prev_table = q_table & surv_mask
    sv_table = state_vals[q_table]

    packed_out = np.empty((n_tiles, bpt), dtype=np.uint8)
    scales_out = np.empty((n_tiles,), dtype=np.float32)
    starts_out = np.empty((n_tiles,), dtype=np.uint32)
    n_iters = max(1, int(scale_iters))
    grid_mults = tuple(float(m) for m in init_scale_grid) if len(init_scale_grid) > 0 else (1.0,)

    for lo in range(0, n_tiles, tile_chunk):
        hi = min(n_tiles, lo + tile_chunk)
        bsz = hi - lo
        wc = w[lo:hi]
        dc = cw_norm[lo:hi]

        rms = np.sqrt(
            np.sum(dc * wc * wc, axis=1) / np.maximum(np.sum(dc, axis=1), np.float32(1e-12))
        ).astype(np.float32)
        rms = np.where(rms > np.float32(1e-8), rms, np.float32(1.0))

        if len(grid_mults) > 1:
            best_init_cost = np.full((bsz,), np.float32(1e30), dtype=np.float32)
            sc = rms.copy()
            for mult in grid_mults:
                cand_s = (rms * np.float32(mult)).astype(np.float32)
                min_c, _ = _viterbi_pass1(wc / cand_s[:, None], dc, prev_table, sv_table)
                unnorm_c = (cand_s * cand_s) * min_c
                better = unnorm_c < best_init_cost
                best_init_cost = np.where(better, unnorm_c, best_init_cost)
                sc = np.where(better, cand_s, sc)
        else:
            sc = (rms * np.float32(grid_mults[0])).astype(np.float32)

        bp = np.empty((TILE_LEN, bsz, n_surv), dtype=np.uint8)
        best_syms = np.zeros((bsz, TILE_LEN), dtype=np.uint8)
        best_starts = np.zeros((bsz,), dtype=np.uint32)
        best_sc = sc.copy()
        best_err = np.full((bsz,), np.float32(1e30), dtype=np.float32)

        for it in range(n_iters):
            w_norm = wc / sc[:, None]
            syms, u_path, st_it = _viterbi_curvetq_1pass_traceback(
                w_norm, dc, prev_table, sv_table, state_vals, bits, m_bits, surv_mask, bp
            )
            num = np.sum(dc * wc * u_path, axis=1)
            den = np.sum(dc * u_path * u_path, axis=1)
            new_sc = np.where(
                den > np.float32(1e-12),
                num / np.maximum(den, np.float32(1e-12)),
                sc,
            ).astype(np.float32)
            eval_sc = np.where(np.abs(new_sc) > np.float32(1e-8), new_sc, sc)
            eval_sc_f16 = eval_sc.astype(np.float16).astype(np.float32)
            err_it = np.sum(dc * (wc - eval_sc_f16[:, None] * u_path) ** 2, axis=1)
            improved = (it == 0) | (err_it < best_err)
            best_err = np.where(improved, err_it, best_err)
            best_sc = np.where(improved, eval_sc_f16, best_sc)
            best_syms = np.where(improved[:, None], syms, best_syms)
            best_starts = np.where(improved, st_it, best_starts)
            sc = eval_sc

        packed_out[lo:hi] = _pack_cptc_symbols(best_syms, bits)
        scales_out[lo:hi] = best_sc
        starts_out[lo:hi] = best_starts

    flags = MATE_TILE_FLAG_CURVETQ_START | (
        MATE_TILE_FLAG_XOR_TRELLIS_2B if is_xor_trellis_2b_codebook(codebook) else 0
    )
    tile_meta = pack_tile_meta(scales_out, starts_out, np.full((n_tiles,), flags, dtype=np.uint32))
    assert isinstance(tile_meta, np.ndarray)
    return packed_out, scales_out, tile_meta


def reversed_cholesky_schur(s_gg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact reversed Cholesky S_gg = M^T D_rev M.

    Returns (M_lower, d_rev) where M_lower is unit lower-triangular (M[t, t] == 1,
    M[t, j] == 0 for j > t) and d_rev > 0 is the 1D positive diagonal of D_rev.
    """
    s64 = np.asarray(s_gg, dtype=np.float64)
    if s64.ndim != 2 or s64.shape[0] != s64.shape[1]:
        raise ValueError(f"s_gg must be square 2D, got shape {s64.shape}")
    b = s64.shape[0]
    s_sym = 0.5 * (s64 + s64.T)
    s_rev = np.ascontiguousarray(s_sym[::-1, ::-1], dtype=np.float64)
    try:
        l_rev = np.linalg.cholesky(s_rev)
    except np.linalg.LinAlgError:
        d_mean = float(np.mean(np.diag(s_sym)))
        if d_mean <= 0.0:
            d_mean = 1.0
        idx = np.arange(b)
        s_reg = s_rev.copy()
        s_reg[idx, idx] += 1e-6 * d_mean
        try:
            l_rev = np.linalg.cholesky(s_reg)
        except np.linalg.LinAlgError:
            s_reg[idx, idx] += 1e-2 * d_mean
            l_rev = np.linalg.cholesky(s_reg)

    u_r = l_rev[::-1, ::-1]
    d_diag = np.diag(u_r).copy()
    d_diag = np.maximum(d_diag, 1e-12)
    d_rev = (d_diag * d_diag).astype(np.float64)
    m_lower = np.tril(u_r.T / d_diag[:, None])
    np.fill_diagonal(m_lower, 1.0)
    return np.ascontiguousarray(m_lower, dtype=np.float64), np.ascontiguousarray(d_rev, dtype=np.float64)


def _df_viterbi_forward_traceback(
    w_norm: np.ndarray,
    d_wt: np.ndarray,
    m_lower_f32: np.ndarray,
    prev_table: np.ndarray,
    sv_table: np.ndarray,
    state_vals: np.ndarray,
    bits: int,
    m_bits: int,
    surv_mask: int,
    subspace_dim: int,
    bp: np.ndarray,
    *,
    start_s: np.ndarray | None = None,
    feedback_window: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-Survivor Decision-Feedback Viterbi pass tracking causal survivor residuals r_t^(s)."""
    bsz = w_norm.shape[0]
    n_surv = sv_table.shape[0]
    batch_arange = np.arange(bsz, dtype=np.int32)
    surv_arange = np.arange(n_surv, dtype=np.int32)

    if start_s is None:
        costs = np.zeros((bsz, n_surv), dtype=np.float32)
    else:
        costs = np.full((bsz, n_surv), np.float32(1e30), dtype=np.float32)
        costs[batch_arange, start_s] = np.float32(0.0)

    surv_err = np.zeros((bsz, n_surv, subspace_dim), dtype=np.float32)
    win = int(feedback_window) if (feedback_window is not None and feedback_window > 0) else subspace_dim

    for t in range(TILE_LEN):
        lc = t % subspace_dim
        if lc == 0:
            surv_err.fill(np.float32(0.0))
            diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
        else:
            j0 = max(0, lc - win)
            r_prev = np.einsum("bsj,j->bs", surv_err[:, :, j0:lc], m_lower_f32[lc, j0:lc])
            r_cand = r_prev[:, prev_table]
            diff = (w_norm[:, t : t + 1, None] + r_cand) - sv_table[None, :, :]

        branch = d_wt[:, t : t + 1, None] * (diff * diff)
        cand = costs[:, prev_table] + branch
        best_d = np.argmin(cand, axis=2)
        bp[t] = best_d.astype(np.uint8)
        costs = np.take_along_axis(cand, best_d[:, :, None], axis=2).squeeze(2)

        best_prev = prev_table[surv_arange[None, :], best_d]
        if lc > 0:
            # Propagate winning predecessor's causal error history for this row.
            j_lo = max(0, lc - win)
            surv_err[:, :, j_lo:lc] = surv_err[batch_arange[:, None], best_prev, j_lo:lc]
        # Store raw normalized quantization error e_t = w_norm_t - c(q_t).
        chosen_sv = sv_table[surv_arange[None, :], best_d]
        surv_err[:, :, lc] = w_norm[:, t : t + 1] - chosen_sv

    syms = np.empty((bsz, TILE_LEN), dtype=np.uint8)
    u_path = np.empty((bsz, TILE_LEN), dtype=np.float32)
    cur_s = start_s.copy() if start_s is not None else np.argmin(costs, axis=1).astype(np.int32)
    for t in range(TILE_LEN - 1, -1, -1):
        d_t = bp[t, batch_arange, cur_s].astype(np.int32)
        q_t = (cur_s << bits) | d_t
        syms[:, t] = (q_t >> m_bits).astype(np.uint8)
        u_path[:, t] = state_vals[q_t]
        cur_s = q_t & surv_mask
    return syms, u_path, cur_s.astype(np.uint32)


def df_viterbi_encode(
    tiles: np.ndarray,
    s_gg: np.ndarray,
    codebook: CPTCCodebook,
    *,
    h_out: np.ndarray | None = None,
    scale_iters: int = 2,
    subspace_dim: int = SUBSPACE_DIM,
    curvetq_start: bool = False,
    feedback_window: int | None = None,
    tile_chunk: int = 64,
    init_scale_grid: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08),
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-Survivor Decision-Feedback Viterbi encoder using exact reversed Cholesky S_gg = M^T D_rev M.

    Returns (packed, scales) when curvetq_start=False, or (packed, scales, tile_meta)
    when curvetq_start=True.
    """
    w = np.ascontiguousarray(tiles, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != TILE_LEN:
        raise ValueError(f"expected tiles shape [N, {TILE_LEN}], got {w.shape}")
    if subspace_dim not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {subspace_dim}")
    s_gg_64 = np.asarray(s_gg, dtype=np.float64)
    if s_gg_64.shape != (subspace_dim, subspace_dim):
        raise ValueError(f"s_gg must have shape ({subspace_dim}, {subspace_dim}), got {s_gg_64.shape}")

    n_tiles = w.shape[0]
    tile_rows = TILE_LEN // subspace_dim
    bits = int(codebook.bits)
    depth = int(codebook.trellis_depth)
    m_bits = depth - bits
    n_surv = 1 << m_bits
    n_sym = 1 << bits
    surv_mask = n_surv - 1
    bpt = (TILE_LEN * bits) // 8

    if n_tiles == 0:
        empty_p = np.zeros((0, bpt), dtype=np.uint8)
        empty_s = np.zeros((0,), dtype=np.float32)
        if curvetq_start:
            return empty_p, empty_s, np.zeros((0,), dtype=np.uint32)
        return empty_p, empty_s

    m_lower, d_rev = reversed_cholesky_schur(s_gg_64)
    m_lower_f32 = m_lower.astype(np.float32)
    d_rev_tile = np.tile(np.maximum(d_rev.astype(np.float32), np.float32(1e-12)), tile_rows)
    d_mat = np.broadcast_to(d_rev_tile[None, :], (n_tiles, TILE_LEN)).copy()

    row_w_all = _resolve_tile_row_weights(h_out, n_tiles, tile_rows)
    if row_w_all is not None:
        d_mat = d_mat * np.repeat(row_w_all, subspace_dim, axis=1)
    d_norm = (d_mat / np.maximum(np.mean(d_mat, axis=1, keepdims=True), np.float32(1e-12))).astype(
        np.float32
    )

    state_vals = decode_state_table(codebook).astype(np.float32, copy=False)
    next_s_idx = np.arange(n_surv, dtype=np.int32)[:, None]
    d_idx = np.arange(n_sym, dtype=np.int32)[None, :]
    q_table = (next_s_idx << bits) | d_idx
    prev_table = q_table & surv_mask
    sv_table = state_vals[q_table]

    packed_out = np.empty((n_tiles, bpt), dtype=np.uint8)
    scales_out = np.empty((n_tiles,), dtype=np.float32)
    starts_out = np.zeros((n_tiles,), dtype=np.uint32)
    n_iters = max(1, int(scale_iters))
    grid_mults = tuple(float(m) for m in init_scale_grid) if len(init_scale_grid) > 0 else (1.0,)

    for lo in range(0, n_tiles, tile_chunk):
        hi = min(n_tiles, lo + tile_chunk)
        bsz = hi - lo
        wc = w[lo:hi]
        dc = d_norm[lo:hi]
        w_3d = wc.reshape(bsz, tile_rows, subspace_dim).astype(np.float64)
        rw_c = (
            row_w_all[lo:hi].astype(np.float64)
            if row_w_all is not None
            else np.ones((bsz, tile_rows), dtype=np.float64)
        )

        rms = np.sqrt(
            np.sum(dc * wc * wc, axis=1) / np.maximum(np.sum(dc, axis=1), np.float32(1e-12))
        ).astype(np.float32)
        rms = np.where(rms > np.float32(1e-8), rms, np.float32(1.0))

        if len(grid_mults) > 1:
            best_init_cost = np.full((bsz,), np.float32(1e30), dtype=np.float32)
            sc = rms.copy()
            for mult in grid_mults:
                cand_s = (rms * np.float32(mult)).astype(np.float32)
                min_c, _ = _viterbi_pass1(wc / cand_s[:, None], dc, prev_table, sv_table)
                unnorm_c = (cand_s * cand_s) * min_c
                better = unnorm_c < best_init_cost
                best_init_cost = np.where(better, unnorm_c, best_init_cost)
                sc = np.where(better, cand_s, sc)
        else:
            sc = (rms * np.float32(grid_mults[0])).astype(np.float32)

        bp = np.empty((TILE_LEN, bsz, n_surv), dtype=np.uint8)
        best_syms = np.zeros((bsz, TILE_LEN), dtype=np.uint8)
        best_starts = np.zeros((bsz,), dtype=np.uint32)
        best_sc = sc.copy()
        best_hloss = np.full((bsz,), np.float64(1e30), dtype=np.float64)

        def _exact_schur_refit(u_2d: np.ndarray, fb_sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            u_3d = u_2d.reshape(bsz, tile_rows, subspace_dim).astype(np.float64)
            us = np.einsum("nrk,kj->nrj", u_3d, s_gg_64)
            num_s = np.sum(rw_c[:, :, None] * w_3d * us, axis=(1, 2))
            den_s = np.sum(rw_c[:, :, None] * u_3d * us, axis=(1, 2))
            s_opt = np.where(den_s > 1e-12, num_s / np.maximum(den_s, 1e-12), fb_sc.astype(np.float64))
            s_opt = np.where((np.abs(s_opt) > 1e-8) & np.isfinite(s_opt), s_opt, fb_sc.astype(np.float64))
            s_eval = s_opt.astype(np.float16).astype(np.float64) if curvetq_start else s_opt
            err_3d = w_3d - s_eval[:, None, None] * u_3d
            es = np.einsum("nrk,kj->nrj", err_3d, s_gg_64)
            hloss = np.sum(rw_c[:, :, None] * err_3d * es, axis=(1, 2))
            return s_eval.astype(np.float32), hloss

        for it in range(n_iters):
            w_norm = wc / sc[:, None]
            if curvetq_start:
                syms, u_path, st_it = _df_viterbi_forward_traceback(
                    w_norm,
                    dc,
                    m_lower_f32,
                    prev_table,
                    sv_table,
                    state_vals,
                    bits,
                    m_bits,
                    surv_mask,
                    subspace_dim,
                    bp,
                    start_s=None,
                    feedback_window=feedback_window,
                )
            else:
                _, start_s = _viterbi_pass1(w_norm, dc, prev_table, sv_table)
                syms, u_path, st_it = _df_viterbi_forward_traceback(
                    w_norm,
                    dc,
                    m_lower_f32,
                    prev_table,
                    sv_table,
                    state_vals,
                    bits,
                    m_bits,
                    surv_mask,
                    subspace_dim,
                    bp,
                    start_s=start_s,
                    feedback_window=feedback_window,
                )
            s_ref, hloss = _exact_schur_refit(u_path, sc)
            improved = (it == 0) | (hloss < best_hloss)
            best_hloss = np.where(improved, hloss, best_hloss)
            best_sc = np.where(improved, s_ref, best_sc)
            best_syms = np.where(improved[:, None], syms, best_syms)
            best_starts = np.where(improved, st_it, best_starts)
            sc = np.where(np.abs(s_ref) > np.float32(1e-8), s_ref, sc)

        packed_out[lo:hi] = _pack_cptc_symbols(best_syms, bits)
        scales_out[lo:hi] = best_sc
        starts_out[lo:hi] = best_starts

    if curvetq_start:
        flags = MATE_TILE_FLAG_CURVETQ_START | (
            MATE_TILE_FLAG_XOR_TRELLIS_2B if is_xor_trellis_2b_codebook(codebook) else 0
        )
        tile_meta = pack_tile_meta(
            scales_out, starts_out, np.full((n_tiles,), flags, dtype=np.uint32)
        )
        assert isinstance(tile_meta, np.ndarray)
        return packed_out, scales_out, tile_meta
    return packed_out, scales_out


def _factor_cholesky_damped(mat: np.ndarray, damp: float = 0.01) -> np.ndarray:
    """Factor symmetric PSD matrix + damp * mean_diag * I = L L^T in float64."""
    m64 = np.array(mat, dtype=np.float64, copy=True)
    m64 = 0.5 * (m64 + m64.T)
    n = m64.shape[0]
    d_mean = float(np.mean(np.diag(m64)))
    if d_mean <= 0.0:
        d_mean = 1.0
    idx = np.arange(n)
    m64[idx, idx] += damp * d_mean
    try:
        return np.linalg.cholesky(m64)
    except np.linalg.LinAlgError:
        m64[idx, idx] += 0.1 * d_mean
        return np.linalg.cholesky(m64)


def _bi_ldlq_2d_quantize(
    w_rot: np.ndarray,
    h_x_rot: np.ndarray,
    h_g_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim_in: int,
    subspace_dim_out: int | None = None,
    *,
    damp: float = 0.01,
    energy_ordering: bool = True,
    df_viterbi: bool = False,
    curvetq_start: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """2D Kronecker Bi-LDLQ quantizer factoring both rotated H_G = L_G L_G^T and H_X = L_X L_X^T.

    Sweeps (row_tile r, col_group g) in reverse order with exact 2D L-space error replay
    and exact Kronecker scale refit s* = tr(S_rr_G W S_gg_X U^T) / tr(S_rr_G U S_gg_X U^T),
    fixing the diag(U H_G U^T) ~= const blind spot of 1D LDLQ under double Hadamard rotation.
    """
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim_in
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    padded_out = n_blocks * tile_rows
    n_groups = padded_in // subspace_dim_in
    pad_rows = padded_out - out_n

    if pad_rows > 0:
        w_work = np.vstack([w_rot.astype(np.float64), np.zeros((pad_rows, padded_in), dtype=np.float64)])
    else:
        w_work = np.array(w_rot, dtype=np.float64, copy=True)

    # Materialize padded H_G_rot [padded_out, padded_out] (handles 1D diag, 2D dense, or 3D block-diag).
    hg_arr = np.asarray(h_g_rot, dtype=np.float64)
    if hg_arr.ndim == 1:
        hg_full = np.eye(padded_out, dtype=np.float64)
        n_copy = min(padded_out, hg_arr.shape[0])
        hg_full[np.arange(n_copy), np.arange(n_copy)] = np.maximum(hg_arr[:n_copy], 1e-12)
    elif hg_arr.ndim == 3:
        # Block-diagonal [n_out_blocks, b_out, b_out] from FastKron / DoubleHadamard.
        hg_full = np.eye(padded_out, dtype=np.float64)
        b_out = hg_arr.shape[1]
        for bi in range(hg_arr.shape[0]):
            r0 = bi * b_out
            r1 = min(padded_out, r0 + b_out)
            sz = r1 - r0
            if sz > 0:
                hg_full[r0:r1, r0:r1] = hg_arr[bi, :sz, :sz]
    elif hg_arr.ndim == 2:
        hg_full = np.eye(padded_out, dtype=np.float64)
        n_copy = min(padded_out, hg_arr.shape[0])
        hg_full[:n_copy, :n_copy] = hg_arr[:n_copy, :n_copy]
    else:
        raise ValueError(f"h_g_rot must be 1D, 2D, or 3D, got shape {hg_arr.shape}")

    if energy_ordering and n_groups > 1:
        group_energy = (
            np.diag(h_x_rot).astype(np.float64).reshape(n_groups, subspace_dim_in).sum(axis=1)
        )
        desc_order = np.argsort(-group_energy, kind="stable")
        perm = desc_order[::-1].copy()
        if not np.array_equal(perm, np.arange(n_groups)):
            col_perm = (
                perm[:, None] * subspace_dim_in + np.arange(subspace_dim_in, dtype=np.int64)[None, :]
            ).reshape(-1)
            w_work = np.ascontiguousarray(w_work[:, col_perm])
            hx_work = np.ascontiguousarray(h_x_rot[np.ix_(col_perm, col_perm)], dtype=np.float64)
        else:
            hx_work = np.array(h_x_rot, dtype=np.float64, copy=True)
    else:
        perm = np.arange(n_groups, dtype=np.int64)
        hx_work = np.array(h_x_rot, dtype=np.float64, copy=True)

    l_g = _factor_cholesky_damped(hg_full, damp=damp)
    l_x = _factor_cholesky_damped(hx_work, damp=damp)

    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = np.zeros((n_blocks, n_groups, bpt), dtype=np.uint8)
    scales_grid = np.zeros((n_blocks, n_groups), dtype=np.float32)
    want_meta = bool(curvetq_start or is_xor_trellis_2b_codebook(codec.codebook))
    meta_grid = np.zeros((n_blocks, n_groups), dtype=np.uint32) if want_meta else None
    sv_table = decode_state_table(codec.codebook).astype(np.float32, copy=False)

    # 2D L-space accumulator Z[r, g] = sum_{(r',g') > (r,g)} L_G[r',r]^T E[r',g'] L_X[g',g].
    z_acc = np.zeros((padded_out, padded_in), dtype=np.float64)

    for r in range(n_blocks - 1, -1, -1):
        r0 = r * tile_rows
        r1 = r0 + tile_rows
        l_g_rr = l_g[r0:r1, r0:r1]
        s_rr_g = l_g_rr @ l_g_rr.T
        row_diag = np.maximum(np.diag(s_rr_g).astype(np.float32), np.float32(1e-12))

        for g in range(n_groups - 1, -1, -1):
            c0 = g * subspace_dim_in
            c1 = c0 + subspace_dim_in
            l_x_gg = l_x[c0:c1, c0:c1]
            s_gg_x = l_x_gg @ l_x_gg.T

            if r < n_blocks - 1 or g < n_groups - 1:
                tmp = np.linalg.solve(l_g_rr.T, z_acc[r0:r1, c0:c1])
                delta_w = np.linalg.solve(l_x_gg.T, tmp.T).T
                block64 = w_work[r0:r1, c0:c1] + delta_w
            else:
                block64 = w_work[r0:r1, c0:c1]

            tile_in = np.ascontiguousarray(block64.reshape(1, TILE_LEN), dtype=np.float32)
            st_tile: np.ndarray | None = None
            if df_viterbi:
                res = df_viterbi_encode(
                    tile_in,
                    s_gg_x,
                    codec.codebook,
                    h_out=row_diag,
                    scale_iters=2,
                    subspace_dim=subspace_dim_in,
                    curvetq_start=curvetq_start,
                )
                if curvetq_start:
                    p_t, s_t, m_t = res  # type: ignore[misc]
                    _, st_tile, _ = unpack_tile_meta(m_t)
                else:
                    p_t, s_t = res  # type: ignore[misc]
            elif curvetq_start:
                d_blk = np.maximum(np.diag(s_gg_x).astype(np.float32), np.float32(1e-12))
                p_t, s_t, m_t = curvetq_viterbi_encode(
                    tile_in,
                    codec.codebook,
                    col_weights=d_blk,
                    h_out=row_diag,
                    scale_iters=2,
                    subspace_dim=subspace_dim_in,
                )
                _, st_tile, _ = unpack_tile_meta(m_t)
            else:
                d_blk = np.maximum(np.diag(s_gg_x).astype(np.float32), np.float32(1e-12))
                p_t, s_t = diagonal_curvature_viterbi_encode(
                    tile_in,
                    d_blk,
                    codec.codebook,
                    h_out=row_diag,
                    scale_iters=2,
                    subspace_dim=subspace_dim_in,
                )

            # Decode unit-scale codewords U [tile_rows, subspace_dim_in].
            dec_raw = _decode_tiles_state_table_np(
                p_t,
                s_t,
                sv_table,
                codec.codebook.bits,
                codec.codebook.trellis_depth,
                start_states=st_tile if curvetq_start else None,
            ).reshape(tile_rows, subspace_dim_in)
            sc_raw = float(s_t[0])
            safe_s = sc_raw if abs(sc_raw) > 1e-12 else 1.0
            u_rg = (dec_raw / safe_s).astype(np.float64)

            # Exact 2D Kronecker optimal scale: tr(S_rr_G block S_gg_X U^T) / tr(S_rr_G U S_gg_X U^T).
            su = s_rr_g @ u_rg @ s_gg_x
            num_k = float(np.sum(block64 * su))
            den_k = float(np.sum(u_rg * su))
            if abs(sc_raw) > 1e-12 and den_k > 1e-12:
                s_opt = num_k / den_k
                s_ref = float(s_opt) if (np.isfinite(s_opt) and s_opt > 0.0) else sc_raw
            else:
                s_ref = sc_raw
            if curvetq_start:
                s_ref = float(np.float16(s_ref))

            dec_rg = s_ref * u_rg
            orig_g = int(perm[g])
            packed_grid[r, orig_g, :] = p_t[0]
            scales_grid[r, orig_g] = np.float32(s_ref)
            if meta_grid is not None:
                flags_t = (MATE_TILE_FLAG_CURVETQ_START if curvetq_start else 0) | (
                    MATE_TILE_FLAG_XOR_TRELLIS_2B if is_xor_trellis_2b_codebook(codec.codebook) else 0
                )
                st_val = int(st_tile[0]) if st_tile is not None else 0
                meta_grid[r, orig_g] = np.uint32(pack_tile_meta(s_ref, st_val, flags_t))

            # Replay TRUE quantization error E_{r,g} = W_{r,g} - W_hat_{r,g} into Z[:r1, :c1].
            if r > 0 or g > 0:
                err_rg = w_work[r0:r1, c0:c1] - dec_rg
                # (L_G[r0:r1, :r1].T @ err_rg) @ L_X[c0:c1, :c1] updates (<r, g), (r, <g), and (<r, <g).
                left_e = l_g[r0:r1, :r1].T @ err_rg
                z_acc[:r1, :c1] += left_e @ l_x[c0:c1, :c1]

    packed_flat = np.ascontiguousarray(packed_grid.reshape(n_blocks * n_groups, bpt))
    scales_flat = np.ascontiguousarray(scales_grid.reshape(n_blocks * n_groups))
    meta_flat = (
        np.ascontiguousarray(meta_grid.reshape(n_blocks * n_groups))
        if meta_grid is not None
        else None
    )
    return packed_flat, scales_flat, meta_flat


def _schur_replay_ldlq_quantize(
    w_rot: np.ndarray,
    hessian_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
    energy_ordering: bool = True,
    curvature_weight: bool = False,
    dx_x_rot: np.ndarray | None = None,
    gptaq_alpha: float = 0.25,
    h_out: np.ndarray | None = None,
    schur_block: int = 16,
    grad_w_rot: np.ndarray | None = None,
    tr_alpha: float = 0.25,
    jarq_iters: int = 1,
    df_viterbi: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Schur Replay block-Hessian LDLQ avoiding full KxK triangular inversion.

    Factors H_rot + damp*I = L L^T once (no KxK inverse R^-1). For each block g
    from n_groups - 1 down to 0, the exact block Schur complement is S_gg = L_gg L_gg^T,
    accumulated L-space error is solved locally via a tiny B x B triangular solve
    on L_gg, tile scales are refined in closed form under H_G x S_gg, and residual error
    is replayed into earlier blocks in L-space via a single GEMM e_g @ L_{g, <g}.
    """
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_work = np.vstack([w_rot.copy(), np.zeros((pad_rows, padded_in), dtype=np.float32)])
    else:
        w_work = w_rot.copy()

    c_work = dx_x_rot
    g_work = grad_w_rot
    if energy_ordering and n_groups > 1:
        group_energy = (
            np.diag(hessian_rot).astype(np.float64).reshape(n_groups, subspace_dim).sum(axis=1)
        )
        desc_order = np.argsort(-group_energy, kind="stable")
        perm = desc_order[::-1].copy()
        if not np.array_equal(perm, np.arange(n_groups)):
            col_perm = (
                perm[:, None] * subspace_dim + np.arange(subspace_dim, dtype=np.int64)[None, :]
            ).reshape(-1)
            w_work = np.ascontiguousarray(w_work[:, col_perm])
            h_work = np.ascontiguousarray(hessian_rot[np.ix_(col_perm, col_perm)], dtype=np.float64)
            if c_work is not None:
                c_work = np.ascontiguousarray(c_work[np.ix_(col_perm, col_perm)], dtype=np.float64)
            if g_work is not None:
                g_work = np.ascontiguousarray(g_work[:, col_perm])
        else:
            h_work = np.array(hessian_rot, dtype=np.float64, copy=True)
    else:
        perm = np.arange(n_groups, dtype=np.int64)
        h_work = np.array(hessian_rot, dtype=np.float64, copy=True)

    diag_mean = float(np.mean(np.diag(h_work)))
    if diag_mean <= 0.0:
        diag_mean = 1.0
    idx_all = np.arange(padded_in)
    h_work[idx_all, idx_all] += damp * diag_mean
    try:
        l_mat = np.linalg.cholesky(h_work)
    except np.linalg.LinAlgError:
        h_work[idx_all, idx_all] += 0.1 * diag_mean
        l_mat = np.linalg.cholesky(h_work)

    if c_work is not None and gptaq_alpha != 0.0:
        # Solve L L^T P^T = C^T without explicit KxK inversion.
        y_tmp = np.linalg.solve(l_mat, c_work.astype(np.float64).T)
        p_mat = np.linalg.solve(l_mat.T, y_tmp).T
        w_work[:out_n] += (float(gptaq_alpha) * (w_work[:out_n].astype(np.float64) @ p_mat)).astype(
            np.float32
        )

    # G^2PTQ trust-region first-order gradient compensation without explicit KxK inverse.
    if g_work is not None and tr_alpha != 0.0:
        y_g = np.linalg.solve(l_mat, g_work[:out_n].astype(np.float64).T)
        step = np.linalg.solve(l_mat.T, y_g).T
        w_work[:out_n] = _apply_trust_region_step_np(w_work[:out_n], step, tr_alpha)

    h_out_pad: np.ndarray | None = None
    row_w_3d: np.ndarray | None = None
    if h_out is not None:
        h_out_pad = np.ones((n_blocks * tile_rows,), dtype=np.float32)
        h_out_pad[:out_n] = np.maximum(np.asarray(h_out, dtype=np.float32).reshape(-1)[:out_n], np.float32(1e-12))
        rw_zero = np.zeros((n_blocks * tile_rows,), dtype=np.float64)
        rw_zero[:out_n] = h_out_pad[:out_n].astype(np.float64)
        row_w_3d = rw_zero.reshape(n_blocks, tile_rows, 1)

    n_jarq = max(1, int(jarq_iters))
    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = np.zeros((n_blocks, n_groups, bpt), dtype=np.uint8)
    scales_grid = np.zeros((n_blocks, n_groups), dtype=np.float32)
    err_l = np.zeros((n_blocks * tile_rows, padded_in), dtype=np.float64)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        l_gg = l_mat[c0:c1, c0:c1]
        # Exact conditional Schur complement Hessian of block g: S_gg = L_gg L_gg^T.
        s_gg = l_gg @ l_gg.T

        # Solve delta_w_g = err_l[:, c0:c1] @ L_gg^-1 via B x B triangular solve.
        if g < n_groups - 1:
            delta_w = np.linalg.solve(l_gg.T, err_l[:, c0:c1].T).T
            block = (w_work[:, c0:c1].astype(np.float64) + delta_w).astype(np.float32)
        else:
            block = w_work[:, c0:c1]

        tiles_g = np.ascontiguousarray(block.reshape(n_blocks, TILE_LEN), dtype=np.float32)
        d_blk = np.maximum(np.diag(s_gg).astype(np.float32), np.float32(1e-12)) if curvature_weight else None

        def _encode_block(t_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if df_viterbi:
                res = df_viterbi_encode(
                    t_in,
                    s_gg,
                    codec.codebook,
                    h_out=h_out_pad,
                    subspace_dim=subspace_dim,
                    curvetq_start=False,
                )
                return res[0], res[1]
            if curvature_weight:
                assert d_blk is not None
                return curvature_schur_viterbi_encode(
                    t_in,
                    d_blk,
                    codec.codebook,
                    schur_hessian=s_gg,
                    schur_block=schur_block,
                    h_out=h_out_pad,
                    subspace_dim=subspace_dim,
                )
            return codec.encode_tiles(t_in)

        blk64 = block.astype(np.float64)

        def _refit_schur(p_c: np.ndarray, s_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dec_raw = codec.decode_tiles(p_c, s_c).reshape(n_blocks, tile_rows, subspace_dim)
            safe_s = np.where(np.abs(s_c) > np.float32(1e-12), s_c, np.float32(1.0))
            u_b = (dec_raw / safe_s[:, None, None]).reshape(n_blocks * tile_rows, subspace_dim)
            s_opt = schur_replay_block_scales(
                block, u_b, s_gg, subspace_dim, fallback_scales=s_c, h_out=h_out_pad
            )
            s_ref = np.where(
                (np.abs(s_c) > np.float32(1e-12)) & (s_opt > np.float32(0.0)) & np.isfinite(s_opt),
                s_opt,
                s_c,
            ).astype(np.float32)
            dec_ref = (
                u_b.reshape(n_blocks, tile_rows, subspace_dim) * s_ref[:, None, None]
            ).reshape(n_blocks * tile_rows, subspace_dim)
            err = blk64 - dec_ref.astype(np.float64)
            es = err @ s_gg
            loss_3 = (err * es).reshape(n_blocks, tile_rows, subspace_dim)
            loss = (row_w_3d * loss_3).sum(axis=(1, 2)) if row_w_3d is not None else loss_3.sum(axis=(1, 2))
            return s_ref, dec_ref, loss

        p_g, s_g = _encode_block(tiles_g)
        best_p = p_g
        best_s, best_dec, best_loss = _refit_schur(p_g, s_g)

        if n_jarq > 1:
            d_diag = np.maximum(np.diag(s_gg), 1e-12)
            s_off_inv_d = (s_gg - np.diag(d_diag)) / d_diag[None, :]
            blk_flat = blk64.reshape(n_blocks, TILE_LEN)
            blk_norm = np.linalg.norm(blk_flat, axis=1)
            for it in range(1, n_jarq):
                dw = (blk64 - best_dec.astype(np.float64)) @ s_off_inv_d
                dw_flat = dw.reshape(n_blocks, TILE_LEN)
                dw_norm = np.maximum(np.linalg.norm(dw_flat, axis=1), 1e-12)
                cap = np.minimum(1.0, (0.5 * blk_norm) / dw_norm)
                eta = 0.5 / float(it)
                w_cand = np.ascontiguousarray(
                    (blk_flat + (eta * cap)[:, None] * dw_flat).astype(np.float32)
                )
                p_cand, s_cand_raw = _encode_block(w_cand)
                s_cand, dec_cand, cand_loss = _refit_schur(p_cand, s_cand_raw)
                improved = (cand_loss < best_loss) & np.isfinite(cand_loss)
                if not np.any(improved):
                    break
                best_loss = np.where(improved, cand_loss, best_loss)
                best_p = np.where(improved[:, None], p_cand, best_p)
                best_s = np.where(improved, s_cand, best_s)
                best_dec = np.where(
                    improved[:, None, None],
                    dec_cand.reshape(n_blocks, tile_rows, subspace_dim),
                    best_dec.reshape(n_blocks, tile_rows, subspace_dim),
                ).reshape(n_blocks * tile_rows, subspace_dim)

        orig_g = int(perm[g])
        packed_grid[:, orig_g, :] = best_p
        scales_grid[:, orig_g] = best_s

        if g > 0:
            err_g = blk64 - best_dec.astype(np.float64)
            # Replay quantization error into earlier blocks in L-space (zero KxK inverse).
            err_l[:, :c0] += err_g @ l_mat[c0:c1, :c0]

    return (
        np.ascontiguousarray(packed_grid.reshape(n_blocks * n_groups, bpt)),
        np.ascontiguousarray(scales_grid.reshape(n_blocks * n_groups)),
    )


def _ldlq_group_quantize_gpu(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
    energy_ordering: bool = True,
    dx_x_rot: torch.Tensor | None = None,
    gptaq_alpha: float = 0.25,
    curvature_weight: bool = False,
    h_out: torch.Tensor | None = None,
    jarq_iters: int = 1,
    grad_w: torch.Tensor | None = None,
    tr_alpha: float = 0.25,
    df_viterbi: bool = False,
    h_g: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-resident Hessian-aware LDLQ error feedback + MAX Mojo/CUDA GPU Viterbi."""
    dev = w_rot.device
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_work = torch.cat(
            [w_rot, torch.zeros((pad_rows, padded_in), dtype=torch.float32, device=dev)], dim=0
        )
    else:
        w_work = w_rot.clone()

    c_work = dx_x_rot
    g_work: torch.Tensor | None = None
    if grad_w is not None:
        g_work = grad_w.detach().to(device=dev, dtype=torch.float32)
        if g_work.ndim != 2 or g_work.shape[0] < out_n:
            raise ValueError(
                f"grad_w must be 2D with at least {out_n} rows, got {tuple(g_work.shape)}"
            )
        if g_work.shape[1] < padded_in:
            g_work = torch.cat(
                [
                    g_work[:out_n],
                    torch.zeros((out_n, padded_in - g_work.shape[1]), dtype=torch.float32, device=dev),
                ],
                dim=1,
            )
        elif g_work.shape[1] > padded_in:
            raise ValueError(
                f"grad_w column count {g_work.shape[1]} exceeds padded_in {padded_in}"
            )
        else:
            g_work = g_work[:out_n]

    if energy_ordering and n_groups > 1:
        group_energy = h_rot.diagonal().to(dtype=torch.float64).reshape(n_groups, subspace_dim).sum(dim=1)
        desc_order = torch.argsort(group_energy, descending=True, stable=True)
        perm = torch.flip(desc_order, dims=(0,))
        if not bool(torch.equal(perm, torch.arange(n_groups, device=dev))):
            col_perm = (
                perm.unsqueeze(1) * subspace_dim
                + torch.arange(subspace_dim, device=dev, dtype=torch.long).unsqueeze(0)
            ).reshape(-1)
            w_work = w_work.index_select(1, col_perm).contiguous()
            h_work = h_rot.index_select(0, col_perm).index_select(1, col_perm).contiguous()
            if c_work is not None:
                c_work = c_work.index_select(0, col_perm).index_select(1, col_perm).contiguous()
            if g_work is not None:
                g_work = g_work.index_select(1, col_perm).contiguous()
        else:
            h_work = h_rot
        perm_list = [int(x) for x in perm.tolist()]
    else:
        perm_list = list(range(n_groups))
        h_work = h_rot

    # Symmetrize and run Cholesky in FP32 on GPU (64x faster on consumer GPUs)
    # with escalating diagonal damping on GPU before ever touching CPU fallback.
    try:
        h_f32 = h_work.to(device=dev, dtype=torch.float32)
        h_f32 = 0.5 * (h_f32 + h_f32.T)
        diag_mean = float(h_f32.diagonal().mean().item())
        if not np.isfinite(diag_mean) or diag_mean <= 0.0:
            diag_mean = 1.0
        idx = torch.arange(padded_in, device=dev)
        l_mat = None
        added = 0.0
        for mult in (1.0, 5.0, 25.0, 100.0):
            target = float(damp) * mult * diag_mean
            h_f32[idx, idx] += (target - added)
            added = target
            try:
                l_mat = torch.linalg.cholesky(h_f32)
                break
            except RuntimeError:
                continue
        if l_mat is None:
            h_f32 = torch.diag(torch.clamp(h_f32.diagonal(), min=1e-4 * diag_mean))
            l_mat = torch.linalg.cholesky(h_f32)
        del h_f32
        r_mat = l_mat.T.contiguous()
        del l_mat
        eye = torch.eye(padded_in, device=dev, dtype=torch.float32)
        r_inv = torch.linalg.solve_triangular(r_mat, eye, upper=True)
        del eye
    except RuntimeError:
        torch.cuda.empty_cache()
        h_f64 = h_work.detach().to(device="cpu", dtype=torch.float64)
        diag_mean = float(h_f64.diagonal().mean().item())
        if diag_mean <= 0.0:
            diag_mean = 1.0
        idx = torch.arange(padded_in)
        h_f64[idx, idx] += damp * diag_mean
        try:
            l_mat = torch.linalg.cholesky(h_f64)
        except RuntimeError:
            h_f64[idx, idx] += 0.1 * diag_mean
            l_mat = torch.linalg.cholesky(h_f64)
        del h_f64
        r_cpu = l_mat.T.contiguous()
        del l_mat
        eye_cpu = torch.eye(padded_in, dtype=torch.float64)
        r_inv_cpu = torch.linalg.solve_triangular(r_cpu, eye_cpu, upper=True)
        del eye_cpu
        r_mat = r_cpu.to(device=dev, dtype=torch.float32)
        r_inv = r_inv_cpu.to(device=dev, dtype=torch.float32)
        del r_cpu, r_inv_cpu

    if c_work is not None and gptaq_alpha != 0.0:
        p_mat = (c_work.to(device=dev, dtype=torch.float32) @ r_inv) @ r_inv.T
        w_orig = w_work[:out_n].clone()
        w_work[:out_n].addmm_(w_orig, p_mat, alpha=float(gptaq_alpha))
        del p_mat, w_orig

    # G^2PTQ trust-region first-order gradient compensation: W <- W - beta * (G @ H^-1).
    if g_work is not None and tr_alpha != 0.0:
        step = (g_work @ r_inv) @ r_inv.T
        step = torch.nan_to_num(step, nan=0.0, posinf=0.0, neginf=0.0)
        w_norm = torch.linalg.vector_norm(w_work[:out_n], dim=1)
        row_scale = step.abs().amax(dim=1).clamp_min(1e-12)
        step_n = step / row_scale[:, None]
        s_norm_n = torch.linalg.vector_norm(step_n, dim=1)
        s_norm = s_norm_n * row_scale
        max_step = abs(float(tr_alpha)) * w_norm
        finite_row = torch.isfinite(s_norm) & torch.isfinite(w_norm)
        clamp_row = finite_row & (s_norm > max_step) & (s_norm_n > 1e-12)
        keep_row = finite_row & (s_norm <= max_step) & (s_norm > 1e-12)
        scaled_step = (max_step / s_norm_n.clamp_min(1e-12))[:, None] * step_n
        delta = torch.where(
            clamp_row[:, None],
            scaled_step,
            torch.where(keep_row[:, None], step, torch.zeros_like(step)),
        )
        w_work[:out_n].sub_(delta)
        del g_work, step, w_norm, row_scale, step_n, s_norm_n, s_norm, max_step
        del finite_row, clamp_row, keep_row, scaled_step, delta

    s_rr_g: torch.Tensor | None = None
    row_w: torch.Tensor | None = None
    if h_g is not None:
        hg_t = h_g.detach().to(device=dev, dtype=torch.float32)
        padded_out = n_blocks * tile_rows
        if hg_t.ndim == 3:
            n_ob, b_out, _ = hg_t.shape
            if b_out >= tile_rows and b_out % tile_rows == 0:
                sub_per_ob = b_out // tile_rows
                idx_tr = torch.arange(sub_per_ob, device=dev) * tile_rows
                offs = idx_tr[:, None] + torch.arange(tile_rows, device=dev)[None, :]
                s_all = hg_t[:, offs[:, :, None], offs[:, None, :]].reshape(n_ob * sub_per_ob, tile_rows, tile_rows)
                if s_all.shape[0] >= n_blocks:
                    s_rr_g = s_all[:n_blocks].contiguous()
                else:
                    pad_eye = torch.eye(tile_rows, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_blocks - s_all.shape[0], -1, -1)
                    s_rr_g = torch.cat([s_all, pad_eye], dim=0).contiguous()
            else:
                d_all = torch.diagonal(hg_t, dim1=-2, dim2=-1).reshape(-1)
                d_pad = torch.ones((padded_out,), device=dev, dtype=torch.float32)
                n_cp = min(padded_out, d_all.numel())
                d_pad[:n_cp] = d_all[:n_cp].clamp_min(1e-12)
                row_w = d_pad.view(n_blocks, tile_rows, 1)
        elif hg_t.ndim == 2:
            n_cp = min(padded_out, hg_t.shape[0])
            s_rr_g = torch.eye(tile_rows, device=dev, dtype=torch.float32).unsqueeze(0).repeat(n_blocks, 1, 1)
            n_full = n_cp // tile_rows
            if n_full > 0:
                idx_b = torch.arange(n_full, device=dev) * tile_rows
                offs = idx_b[:, None] + torch.arange(tile_rows, device=dev)[None, :]
                s_rr_g[:n_full] = hg_t[offs[:, :, None], offs[:, None, :]]
            rem = n_cp - n_full * tile_rows
            if rem > 0 and n_full < n_blocks:
                r0 = n_full * tile_rows
                s_rr_g[n_full, :rem, :rem] = hg_t[r0:r0 + rem, r0:r0 + rem]
        elif hg_t.ndim == 1:
            d_pad = torch.ones((padded_out,), device=dev, dtype=torch.float32)
            n_cp = min(padded_out, hg_t.numel())
            d_pad[:n_cp] = hg_t[:n_cp].clamp_min(1e-12)
            row_w = d_pad.view(n_blocks, tile_rows, 1)
        if s_rr_g is not None:
            s_rr_g = 0.5 * (s_rr_g + s_rr_g.transpose(1, 2))
            row_w = torch.diagonal(s_rr_g, dim1=1, dim2=2).clamp_min(1e-12).unsqueeze(2)
    elif h_out is not None:
        ho = h_out.detach().to(device=dev, dtype=torch.float32)
        if ho.ndim == 2 and tuple(ho.shape) == (n_blocks, tile_rows):
            row_w = ho.clamp_min(1e-12).unsqueeze(2)
        else:
            ho_flat = ho.reshape(-1)
            if ho_flat.numel() == tile_rows:
                row_w = ho_flat.clamp_min(1e-12).view(1, tile_rows, 1).expand(n_blocks, tile_rows, 1)
            elif ho_flat.numel() == n_blocks * tile_rows:
                row_w = ho_flat.clamp_min(1e-12).view(n_blocks, tile_rows, 1)
            elif ho_flat.numel() >= out_n:
                rw_pad = torch.zeros((n_blocks * tile_rows,), dtype=torch.float32, device=dev)
                rw_pad[:out_n] = ho_flat[:out_n].clamp_min(1e-12)
                row_w = rw_pad.view(n_blocks, tile_rows, 1)
            else:
                raise ValueError(
                    f"h_out shape {tuple(ho.shape)} incompatible with out_n={out_n}, "
                    f"n_blocks={n_blocks}, tile_rows={tile_rows}"
                )

    n_jarq = max(1, int(jarq_iters))
    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = torch.empty((n_blocks, n_groups, bpt), dtype=torch.uint8, device=dev)
    scales_grid = torch.empty((n_blocks, n_groups), dtype=torch.float32, device=dev)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        block = w_work[:, c0:c1]
        tiles_g = block.contiguous().reshape(n_blocks, TILE_LEN)
        l_gg = r_mat[c0:c1, c0:c1].T
        s_gg = l_gg @ l_gg.T
        d_col_g = (
            torch.diagonal(s_gg).clamp_min(1e-12).contiguous()
            if curvature_weight
            else None
        )

        def _refit_scale_and_loss(
            p_cand: torch.Tensor, s_cand: torch.Tensor, compute_loss: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            dec = codec.decode_tiles_gpu(p_cand, s_cand).reshape(n_blocks * tile_rows, subspace_dim)
            safe_s = torch.where(s_cand.abs() > 1e-12, s_cand, torch.ones_like(s_cand))
            u_blk = (
                dec.reshape(n_blocks, tile_rows, subspace_dim) / safe_s[:, None, None]
            ).reshape(n_blocks * tile_rows, subspace_dim)
            u_s = u_blk @ s_gg
            if s_rr_g is not None:
                su_3d = torch.bmm(s_rr_g, u_s.reshape(n_blocks, tile_rows, subspace_dim))
                num = (block.reshape(n_blocks, tile_rows, subspace_dim) * su_3d).sum(dim=(1, 2))
                den = (u_blk.reshape(n_blocks, tile_rows, subspace_dim) * su_3d).sum(dim=(1, 2))
            else:
                num_3d = (block * u_s).reshape(n_blocks, tile_rows, subspace_dim)
                den_3d = (u_blk * u_s).reshape(n_blocks, tile_rows, subspace_dim)
                if row_w is not None:
                    num = (row_w * num_3d).sum(dim=(1, 2))
                    den = (row_w * den_3d).sum(dim=(1, 2))
                else:
                    num = num_3d.sum(dim=(1, 2))
                    den = den_3d.sum(dim=(1, 2))
            valid = (s_cand.abs() > 1e-12) & (den > 1e-12) & torch.isfinite(num) & torch.isfinite(den)
            s_opt = torch.where(valid, num / den.clamp_min(1e-12), s_cand)
            s_ref = torch.where((s_opt > 0.0) & torch.isfinite(s_opt), s_opt, s_cand)
            dec_ref = (
                u_blk.reshape(n_blocks, tile_rows, subspace_dim) * s_ref[:, None, None]
            ).reshape(n_blocks * tile_rows, subspace_dim)
            if not compute_loss:
                return s_ref, dec_ref, None
            err = block - dec_ref
            es = err @ s_gg
            if s_rr_g is not None:
                ses_3d = torch.bmm(s_rr_g, es.reshape(n_blocks, tile_rows, subspace_dim))
                loss = (err.reshape(n_blocks, tile_rows, subspace_dim) * ses_3d).sum(dim=(1, 2))
            else:
                loss_3d = (err * es).reshape(n_blocks, tile_rows, subspace_dim)
                loss = (row_w * loss_3d).sum(dim=(1, 2)) if row_w is not None else loss_3d.sum(dim=(1, 2))
            return s_ref, dec_ref, loss

        def _encode_tiles_group(t_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if df_viterbi:
                s_gg_np = s_gg.detach().cpu().numpy()
                h_out_np_g = h_out.detach().cpu().numpy() if h_out is not None else None
                res_df = df_viterbi_encode(
                    t_in.detach().cpu().numpy(),
                    s_gg_np,
                    codec.codebook,
                    h_out=h_out_np_g,
                    scale_iters=2,
                    subspace_dim=subspace_dim,
                    curvetq_start=False,
                )
                return (
                    torch.from_numpy(res_df[0]).to(device=dev, dtype=torch.uint8),
                    torch.from_numpy(res_df[1]).to(device=dev, dtype=torch.float32),
                )
            return codec.encode_tiles_gpu(
                t_in,
                d_col=d_col_g,
                h_out=h_out,
                subspace_dim=subspace_dim,
                n_groups=1,
                scale_iters=3,
            )

        p_g, s_g = _encode_tiles_group(tiles_g)
        # Closed-form optimal tile scale under the exact Kronecker Schur Hessian H_G x S_gg.
        best_p = p_g
        best_s, best_dec, best_loss = _refit_scale_and_loss(p_g, s_g, compute_loss=(n_jarq > 1))

        # JARQ alternating GPU refit: damped off-diagonal Schur residual re-encode + H_G x S_gg scale refit,
        # accepting per-tile updates only when exact H_G x S_gg distortion strictly decreases.
        if n_jarq > 1:
            assert best_loss is not None
            d_diag = torch.diagonal(s_gg).clamp_min(1e-12)
            s_off_inv_d = (s_gg - torch.diag(d_diag)) / d_diag.unsqueeze(0)
            blk_3d = block.reshape(n_blocks, tile_rows, subspace_dim)
            blk_norm = torch.linalg.vector_norm(blk_3d, dim=(1, 2))
            for it in range(1, n_jarq):
                dw_3d = ((block - best_dec) @ s_off_inv_d).reshape(n_blocks, tile_rows, subspace_dim)
                dw_norm = torch.linalg.vector_norm(dw_3d, dim=(1, 2)).clamp_min(1e-12)
                cap = torch.minimum(torch.ones_like(dw_norm), (0.5 * blk_norm) / dw_norm)
                eta = 0.5 / float(it)
                tiles_cand = (
                    blk_3d + (eta * cap)[:, None, None] * dw_3d
                ).reshape(n_blocks, TILE_LEN).contiguous()
                p_cand, s_cand_raw = _encode_tiles_group(tiles_cand)
                s_cand, dec_cand, cand_loss = _refit_scale_and_loss(
                    p_cand, s_cand_raw, compute_loss=True
                )
                assert cand_loss is not None
                improved = (cand_loss < best_loss) & torch.isfinite(cand_loss)
                if not bool(torch.any(improved)):
                    break
                best_loss = torch.where(improved, cand_loss, best_loss)
                best_p = torch.where(improved[:, None], p_cand, best_p)
                best_s = torch.where(improved, s_cand, best_s)
                best_dec = torch.where(
                    improved[:, None, None],
                    dec_cand.reshape(n_blocks, tile_rows, subspace_dim),
                    best_dec.reshape(n_blocks, tile_rows, subspace_dim),
                ).reshape(n_blocks * tile_rows, subspace_dim)

        orig_g = perm_list[g]
        packed_grid[:, orig_g, :] = best_p
        scales_grid[:, orig_g] = best_s

        if g > 0:
            err_g = block - best_dec
            fb = -(r_inv[:c0, c0:c1] @ r_mat[c0:c1, c0:c1]).T
            w_work[:, :c0].addmm_(err_g, fb)

    del w_work, r_mat, r_inv
    return (
        packed_grid.reshape(n_blocks * n_groups, bpt).contiguous(),
        scales_grid.reshape(n_blocks * n_groups).contiguous(),
    )


def _resolve_signs_in(
    signs_in: torch.Tensor | np.ndarray | None,
    in_features: int,
    padded_in: int,
    seed: int,
) -> np.ndarray:
    if signs_in is None:
        rng = np.random.default_rng(seed)
        return rng.choice(np.array([-1, 1], dtype=np.int8), size=padded_in)
    if isinstance(signs_in, torch.Tensor):
        sg = np.ascontiguousarray(signs_in.detach().cpu().numpy(), dtype=np.int8).reshape(-1)
    else:
        sg = np.ascontiguousarray(signs_in, dtype=np.int8).reshape(-1)
    if sg.shape[0] == in_features and padded_in > in_features:
        pad = np.ones((padded_in,), dtype=np.int8)
        pad[:in_features] = sg
        sg = pad
    if sg.shape != (padded_in,):
        raise ValueError(f"signs_in must have shape ({padded_in},), got {sg.shape}")
    if not np.all((sg == -1) | (sg == 1)):
        raise ValueError("signs_in entries must be in {-1, +1}")
    return sg


def _resolve_svh(
    svh: torch.Tensor | np.ndarray | None,
    out_features: int,
) -> np.ndarray | None:
    if svh is None:
        return None
    if isinstance(svh, torch.Tensor):
        arr = np.ascontiguousarray(svh.detach().cpu().to(dtype=torch.float32).numpy(), dtype=np.float32).reshape(-1)
    else:
        arr = np.ascontiguousarray(svh, dtype=np.float32).reshape(-1)
    if arr.shape != (out_features,):
        raise ValueError(f"svh must have shape ({out_features},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("svh must contain finite values")
    return np.where(np.abs(arr) > np.float32(1e-12), arr, np.float32(1.0)).astype(np.float32)


def quantize_matrix(
    weight: torch.Tensor,
    bits: int = 3,
    trellis_depth: int = 12,
    mode: str = "mse",
    hessian: torch.Tensor | None = None,
    beam_width: int = 0,
    seed: int = 0,
    role: str = "dense",
    damp: float = 0.01,
    subspace_dim: int | None = None,
    energy_ordering: bool = True,
    poly_alu: bool | None = None,
    schur_replay: bool = False,
    curvature_weight: bool = False,
    dX_X: torch.Tensor | None = None,
    gptaq_alpha: float = 0.25,
    signs_in: torch.Tensor | np.ndarray | None = None,
    svh: torch.Tensor | np.ndarray | None = None,
    h_out: torch.Tensor | np.ndarray | None = None,
    schur_block: int = 16,
    skip_input_rotation: bool = False,
    jarq_iters: int = 1,
    grad_w: torch.Tensor | None = None,
    tr_alpha: float = 0.25,
    df_viterbi: bool = False,
    curvetq_start: bool = False,
    xor_trellis_2b: bool = False,
    h_g: torch.Tensor | np.ndarray | None = None,
    subspace_dim_out: int | None = None,
) -> QuantizedMatrix:
    """Quantize a 2D [out_features, in_features] matrix into CPTC-TQIR format."""
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if mode not in ("mse", "ldlq"):
        raise ValueError(f"mode must be 'mse' or 'ldlq', got {mode!r}")

    out_features, in_features = weight.shape
    b = choose_subspace_dim(in_features) if subspace_dim is None else subspace_dim
    if b not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {b}")
    padded_in = pad_in_features(in_features, subspace_dim=b)

    use_poly = (
        False
        if xor_trellis_2b
        else (
            (
                os.environ.get("MATE_CPTC_IH4", "").strip() == "1"
                or os.environ.get("MATE_CPTC_POLY_ALU", "").strip() == "1"
            )
            if poly_alu is None
            else bool(poly_alu)
        )
    )
    signs_np = _resolve_signs_in(signs_in, in_features, padded_in, seed)
    svh_np = _resolve_svh(svh, out_features)
    svh_cpu = torch.from_numpy(svh_np.copy()) if svh_np is not None else None

    if dX_X is not None and tuple(dX_X.shape) != (in_features, in_features):
        raise ValueError(
            f"dX_X must have shape ({in_features}, {in_features}), got {tuple(dX_X.shape)}"
        )
    if grad_w is not None and tuple(grad_w.shape) != (out_features, in_features):
        raise ValueError(
            f"grad_w must have shape ({out_features}, {in_features}), got {tuple(grad_w.shape)}"
        )

    h_out_np: np.ndarray | None = None
    if h_out is not None:
        if isinstance(h_out, torch.Tensor):
            h_out_np = h_out.detach().cpu().to(dtype=torch.float32).numpy().reshape(-1)
        else:
            h_out_np = np.asarray(h_out, dtype=np.float32).reshape(-1)
        if h_out_np.shape != (out_features,):
            raise ValueError(f"h_out must have shape ({out_features},), got {h_out_np.shape}")
        if svh_np is not None:
            # In pre-scaled W / svh space, output error scales by svh_i^2.
            h_out_np = h_out_np * (svh_np * svh_np)

    codec = _get_cached_cptc_codec(
        bits=bits,
        trellis_depth=trellis_depth,
        beam_width=beam_width,
        poly_alu=use_poly,
        xor_trellis_2b=bool(xor_trellis_2b),
    )

    use_cpu_only_hess_metric = (
        bool(curvetq_start)
        or bool(xor_trellis_2b)
        or (
            (hessian is not None)
            and (bool(schur_replay) or (bool(curvature_weight) and not cuda_ext.is_available()))
        )
    )
    if codec.can_use_gpu_op() and not use_cpu_only_hess_metric:
        try:
            dev = weight.device if weight.is_cuda else torch.device("cuda")
            signs_t = torch.from_numpy(signs_np).to(device=dev, dtype=torch.float32)
            svh_t = (
                torch.from_numpy(svh_np).to(device=dev, dtype=torch.float32).unsqueeze(1)
                if svh_np is not None
                else None
            )
            h_out_t = (
                torch.from_numpy(h_out_np).to(device=dev, dtype=torch.float32)
                if h_out_np is not None
                else None
            )
            h_g_t = (
                (
                    h_g.detach().to(device=dev, dtype=torch.float32)
                    if isinstance(h_g, torch.Tensor)
                    else torch.as_tensor(h_g, device=dev, dtype=torch.float32)
                )
                if h_g is not None
                else None
            )

            if mode == "ldlq" and hessian is not None:
                w_t = weight.detach().to(device=dev, dtype=torch.float32)
                if svh_t is not None:
                    w_t = w_t / svh_t
                if padded_in > in_features:
                    w_t = torch.cat(
                        [w_t, torch.zeros((out_features, padded_in - in_features), dtype=torch.float32, device=dev)],
                        dim=1,
                    )
                if skip_input_rotation:
                    w_rot_t = w_t.contiguous()
                else:
                    w_rot_t = _signed_fwht_torch(w_t, signs_t, b, inverse=False)
                    del w_t
                h_t = hessian.detach().to(device=dev, dtype=torch.float32)
                if padded_in > in_features:
                    h_pad = torch.eye(padded_in, dtype=torch.float32, device=dev)
                    h_pad[:in_features, :in_features] = h_t
                    h_t = h_pad
                if skip_input_rotation:
                    h_rot_t = h_t.contiguous()
                else:
                    h_rot_t = _signed_fwht_torch(h_t, signs_t, b, inverse=False)
                    del h_t
                    h_rot_t = _signed_fwht_torch(h_rot_t.T.contiguous(), signs_t, b, inverse=False).T.contiguous()

                dx_rot_t: torch.Tensor | None = None
                if dX_X is not None and gptaq_alpha != 0.0:
                    dx_t = dX_X.detach().to(device=dev, dtype=torch.float32)
                    if padded_in > in_features:
                        dx_pad = torch.zeros((padded_in, padded_in), dtype=torch.float32, device=dev)
                        dx_pad[:in_features, :in_features] = dx_t
                        dx_t = dx_pad
                    if skip_input_rotation:
                        dx_rot_t = dx_t.contiguous()
                    else:
                        dx_rot_t = _signed_fwht_torch(dx_t, signs_t, b, inverse=False)
                        del dx_t
                        dx_rot_t = _signed_fwht_torch(
                            dx_rot_t.T.contiguous(), signs_t, b, inverse=False
                        ).T.contiguous()

                g_rot_t: torch.Tensor | None = None
                if grad_w is not None and tr_alpha != 0.0:
                    g_t = grad_w.detach().to(device=dev, dtype=torch.float32)
                    if svh_t is not None:
                        g_t = g_t / svh_t
                    if padded_in > in_features:
                        g_t = torch.cat(
                            [g_t, torch.zeros((out_features, padded_in - in_features), dtype=torch.float32, device=dev)],
                            dim=1,
                        )
                    if skip_input_rotation:
                        g_rot_t = g_t.contiguous()
                    else:
                        g_rot_t = _signed_fwht_torch(g_t, signs_t, b, inverse=False)
                        del g_t

                packed_t, scales_t = _ldlq_group_quantize_gpu(
                    w_rot_t,
                    h_rot_t,
                    codec,
                    b,
                    damp=damp,
                    energy_ordering=energy_ordering,
                    dx_x_rot=dx_rot_t,
                    gptaq_alpha=gptaq_alpha,
                    curvature_weight=bool(curvature_weight),
                    h_out=h_out_t,
                    jarq_iters=jarq_iters,
                    grad_w=g_rot_t,
                    tr_alpha=tr_alpha,
                    df_viterbi=bool(df_viterbi),
                    h_g=h_g_t,
                )
                del h_rot_t, w_rot_t, dx_rot_t, g_rot_t, h_g_t
                packed_cpu = packed_t.reshape(-1).cpu()
                scales_cpu = scales_t.cpu()
                del packed_t, scales_t
            else:
                tile_rows = TILE_LEN // b
                n_blocks = (out_features + tile_rows - 1) // tile_rows
                n_groups = padded_in // b
                bpt = (TILE_LEN * bits) // 8
                # Cap per-chunk GPU FP32 workspace to ~128 MB so huge lm_head matrices
                # (e.g., 248320x5120) never spike VRAM or fall back to CPU RAM.
                max_chunk_rows = max(tile_rows, (32 * 1024 * 1024 // max(1, padded_in)) // tile_rows * tile_rows)
                if out_features <= max_chunk_rows:
                    w_t = weight.detach().to(device=dev, dtype=torch.float32)
                    if svh_t is not None:
                        w_t = w_t / svh_t
                    if padded_in > in_features:
                        w_t = torch.cat(
                            [w_t, torch.zeros((out_features, padded_in - in_features), dtype=torch.float32, device=dev)],
                            dim=1,
                        )
                    if skip_input_rotation:
                        w_rot_t = w_t.contiguous()
                    else:
                        w_rot_t = _signed_fwht_torch(w_t, signs_t, b, inverse=False)
                        del w_t
                    pad_rows = n_blocks * tile_rows - out_features
                    if pad_rows > 0:
                        w_rot_t = torch.cat(
                            [w_rot_t, torch.zeros((pad_rows, padded_in), dtype=torch.float32, device=dev)],
                            dim=0,
                        )
                    tiles_t = (
                        w_rot_t.reshape(n_blocks, tile_rows, n_groups, b)
                        .permute(0, 2, 1, 3)
                        .contiguous()
                        .reshape(n_blocks * n_groups, TILE_LEN)
                    )
                    del w_rot_t
                    packed_t, scales_t = codec.encode_tiles_gpu(tiles_t)
                    del tiles_t
                    packed_cpu = packed_t.reshape(-1).cpu()
                    scales_cpu = scales_t.cpu()
                    del packed_t, scales_t
                else:
                    packed_cpu = torch.empty((n_blocks * n_groups * bpt,), dtype=torch.uint8)
                    scales_cpu = torch.empty((n_blocks * n_groups,), dtype=torch.float32)
                    w_det = weight.detach()
                    for r0 in range(0, out_features, max_chunk_rows):
                        r1 = min(out_features, r0 + max_chunk_rows)
                        c_rows = r1 - r0
                        c_blocks = (c_rows + tile_rows - 1) // tile_rows
                        w_c = w_det[r0:r1].to(device=dev, dtype=torch.float32)
                        if svh_t is not None:
                            w_c = w_c / svh_t[r0:r1]
                        if padded_in > in_features:
                            w_c = torch.cat(
                                [w_c, torch.zeros((c_rows, padded_in - in_features), dtype=torch.float32, device=dev)],
                                dim=1,
                            )
                        if skip_input_rotation:
                            w_rot_c = w_c.contiguous()
                        else:
                            w_rot_c = _signed_fwht_torch(w_c, signs_t, b, inverse=False)
                            del w_c
                        c_pad = c_blocks * tile_rows - c_rows
                        if c_pad > 0:
                            w_rot_c = torch.cat(
                                [w_rot_c, torch.zeros((c_pad, padded_in), dtype=torch.float32, device=dev)],
                                dim=0,
                            )
                        tiles_c = (
                            w_rot_c.reshape(c_blocks, tile_rows, n_groups, b)
                            .permute(0, 2, 1, 3)
                            .contiguous()
                            .reshape(c_blocks * n_groups, TILE_LEN)
                        )
                        del w_rot_c
                        p_c, s_c = codec.encode_tiles_gpu(tiles_c)
                        del tiles_c
                        b0 = r0 // tile_rows
                        t0 = b0 * n_groups
                        t1 = (b0 + c_blocks) * n_groups
                        packed_cpu[t0 * bpt : t1 * bpt].copy_(p_c.reshape(-1).cpu())
                        scales_cpu[t0:t1].copy_(s_c.cpu())
                        del p_c, s_c

            cb = codec.codebook
            return QuantizedMatrix(
                out_features=out_features,
                in_features=in_features,
                padded_in=padded_in,
                bits=bits,
                trellis_depth=trellis_depth,
                a0=cb.a0,
                a1=cb.a1,
                i8_scale=cb.i8_scale,
                packed=packed_cpu,
                tile_scales=scales_cpu,
                lut_f32=torch.from_numpy(cb.lut_f32.copy()),
                lut_i8=torch.from_numpy(cb.lut_i8.copy()),
                lut_e2m5=torch.from_numpy(cb.lut_e2m5.copy()),
                signs_in=torch.from_numpy(signs_np.copy()),
                role=role,
                subspace_dim=b,
                svh=svh_cpu,
            )
        except RuntimeError:
            torch.cuda.empty_cache()

    w_np = weight.detach().cpu().to(torch.float32).numpy()
    if svh_np is not None:
        w_np = (w_np / svh_np[:, None]).astype(np.float32, copy=False)
    if padded_in > in_features:
        w_np = np.pad(w_np, ((0, 0), (0, padded_in - in_features)), mode="constant")
    w_rot = w_np if skip_input_rotation else _signed_fwht_np(w_np, signs_np, b, inverse=False)

    if mode == "ldlq" and hessian is not None:
        h_np = hessian.detach().cpu().to(torch.float32).numpy()
        if padded_in > in_features:
            h_pad = np.eye(padded_in, dtype=np.float32)
            h_pad[:in_features, :in_features] = h_np
            h_np = h_pad
        if skip_input_rotation:
            h_rot = h_np
        else:
            h_rot = _signed_fwht_np(h_np, signs_np, b, inverse=False)
            h_rot = _signed_fwht_np(h_rot.T, signs_np, b, inverse=False).T

        dx_rot: np.ndarray | None = None
        if dX_X is not None and gptaq_alpha != 0.0:
            dx_np = dX_X.detach().cpu().to(torch.float32).numpy()
            if padded_in > in_features:
                dx_pad = np.zeros((padded_in, padded_in), dtype=np.float32)
                dx_pad[:in_features, :in_features] = dx_np
                dx_np = dx_pad
            if skip_input_rotation:
                dx_rot = dx_np
            else:
                dx_rot = _signed_fwht_np(dx_np, signs_np, b, inverse=False)
                dx_rot = _signed_fwht_np(dx_rot.T, signs_np, b, inverse=False).T

        g_rot: np.ndarray | None = None
        if grad_w is not None and tr_alpha != 0.0:
            g_np = grad_w.detach().cpu().to(torch.float32).numpy()
            if svh_np is not None:
                g_np = (g_np / svh_np[:, None]).astype(np.float32, copy=False)
            if padded_in > in_features:
                g_np = np.pad(g_np, ((0, 0), (0, padded_in - in_features)), mode="constant")
            g_rot = g_np if skip_input_rotation else _signed_fwht_np(g_np, signs_np, b, inverse=False)

        tile_meta_1d: np.ndarray | None = None
        if h_g is not None or curvetq_start:
            if h_g is not None:
                hg_np = (
                    h_g.detach().cpu().to(dtype=torch.float32).numpy()
                    if isinstance(h_g, torch.Tensor)
                    else np.asarray(h_g, dtype=np.float32)
                )
            elif h_out_np is not None:
                hg_np = h_out_np
            else:
                hg_np = np.ones((out_features,), dtype=np.float32)
            packed_2d, scales_1d, tile_meta_1d = _bi_ldlq_2d_quantize(
                w_rot,
                h_rot,
                hg_np,
                codec,
                b,
                subspace_dim_out=subspace_dim_out,
                damp=damp,
                energy_ordering=energy_ordering,
                df_viterbi=bool(df_viterbi),
                curvetq_start=bool(curvetq_start),
            )
        elif df_viterbi or schur_replay or curvature_weight:
            packed_2d, scales_1d = _schur_replay_ldlq_quantize(
                w_rot,
                h_rot,
                codec,
                b,
                damp=damp,
                energy_ordering=energy_ordering,
                curvature_weight=bool(curvature_weight),
                dx_x_rot=dx_rot,
                gptaq_alpha=gptaq_alpha,
                h_out=h_out_np,
                schur_block=schur_block,
                grad_w_rot=g_rot,
                tr_alpha=tr_alpha,
                jarq_iters=jarq_iters,
                df_viterbi=bool(df_viterbi),
            )
        else:
            packed_2d, scales_1d = _ldlq_group_quantize(
                w_rot,
                h_rot,
                codec,
                b,
                damp=damp,
                energy_ordering=energy_ordering,
                dx_x_rot=dx_rot,
                gptaq_alpha=gptaq_alpha,
                grad_w_rot=g_rot,
                tr_alpha=tr_alpha,
                h_out=h_out_np,
                jarq_iters=jarq_iters,
            )
    elif curvature_weight and hessian is not None:
        tile_meta_1d = None
        h_np = hessian.detach().cpu().to(torch.float32).numpy()
        if padded_in > in_features:
            h_pad = np.eye(padded_in, dtype=np.float32)
            h_pad[:in_features, :in_features] = h_np
            h_np = h_pad
        h_rot = _signed_fwht_np(h_np, signs_np, b, inverse=False)
        h_rot = _signed_fwht_np(h_rot.T, signs_np, b, inverse=False).T
        tiles, n_blocks, n_groups = _pack_to_tiles(w_rot, b)
        tile_rows = TILE_LEN // b
        diag_rot = np.maximum(np.diag(h_rot).astype(np.float32), np.float32(1e-12))
        grp_w = np.tile(diag_rot.reshape(n_groups, b), (1, tile_rows))
        tile_w = np.broadcast_to(grp_w[None, :, :], (n_blocks, n_groups, TILE_LEN)).reshape(
            n_blocks * n_groups, TILE_LEN
        )
        tile_h_out: np.ndarray | None = None
        if h_out_np is not None:
            pad_r = np.ones((n_blocks * tile_rows,), dtype=np.float32)
            pad_r[:out_features] = np.maximum(h_out_np, np.float32(1e-12))
            tile_h_out = np.broadcast_to(
                pad_r.reshape(n_blocks, 1, tile_rows), (n_blocks, n_groups, tile_rows)
            ).reshape(n_blocks * n_groups, tile_rows)
        if curvetq_start:
            packed_2d, scales_1d, tile_meta_1d = curvetq_viterbi_encode(
                tiles,
                codec.codebook,
                col_weights=tile_w,
                h_out=tile_h_out,
                subspace_dim=b,
            )
        else:
            packed_2d, scales_1d = diagonal_curvature_viterbi_encode(
                tiles,
                tile_w,
                codec.codebook,
                h_out=tile_h_out,
                subspace_dim=b,
            )
    elif curvetq_start:
        tiles, n_blocks, n_groups = _pack_to_tiles(w_rot, b)
        tile_rows = TILE_LEN // b
        tile_h_out = None
        if h_out_np is not None:
            pad_r = np.ones((n_blocks * tile_rows,), dtype=np.float32)
            pad_r[:out_features] = np.maximum(h_out_np, np.float32(1e-12))
            tile_h_out = np.broadcast_to(
                pad_r.reshape(n_blocks, 1, tile_rows), (n_blocks, n_groups, tile_rows)
            ).reshape(n_blocks * n_groups, tile_rows)
        packed_2d, scales_1d, tile_meta_1d = curvetq_viterbi_encode(
            tiles,
            codec.codebook,
            h_out=tile_h_out,
            subspace_dim=b,
        )
    else:
        tile_meta_1d = None
        tiles, _, _ = _pack_to_tiles(w_rot, b)
        packed_2d, scales_1d = codec.encode_tiles(tiles)

    if xor_trellis_2b and tile_meta_1d is None:
        meta_u32 = pack_tile_meta(
            scales_1d,
            np.zeros((scales_1d.shape[0],), dtype=np.uint32),
            np.full((scales_1d.shape[0],), MATE_TILE_FLAG_XOR_TRELLIS_2B, dtype=np.uint32),
        )
        assert isinstance(meta_u32, np.ndarray)
        tile_meta_1d = meta_u32
        scales_1d = scales_1d.astype(np.float16).astype(np.float32)

    tile_meta_cpu = (
        torch.from_numpy(tile_meta_1d.view(np.int32).copy())
        if tile_meta_1d is not None
        else None
    )

    cb = codec.codebook
    return QuantizedMatrix(
        out_features=out_features,
        in_features=in_features,
        padded_in=padded_in,
        bits=bits,
        trellis_depth=trellis_depth,
        a0=cb.a0,
        a1=cb.a1,
        i8_scale=cb.i8_scale,
        packed=torch.from_numpy(packed_2d.reshape(-1).copy()),
        tile_scales=torch.from_numpy(scales_1d.copy()),
        lut_f32=torch.from_numpy(cb.lut_f32.copy()),
        lut_i8=torch.from_numpy(cb.lut_i8.copy()),
        lut_e2m5=torch.from_numpy(cb.lut_e2m5.copy()),
        signs_in=torch.from_numpy(signs_np.copy()),
        role=role,
        subspace_dim=b,
        svh=svh_cpu,
        tile_meta=tile_meta_cpu,
    )


def quantize_matrix_ldlq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int = 3,
    trellis_depth: int = 12,
    *,
    dX_X: torch.Tensor | None = None,
    gptaq_alpha: float = 0.25,
    beam_width: int = 0,
    seed: int = 0,
    role: str = "dense",
    damp: float = 0.01,
    subspace_dim: int | None = None,
    energy_ordering: bool = True,
    poly_alu: bool | None = None,
    schur_replay: bool = False,
    curvature_weight: bool = False,
    signs_in: torch.Tensor | np.ndarray | None = None,
    svh: torch.Tensor | np.ndarray | None = None,
    h_out: torch.Tensor | np.ndarray | None = None,
    schur_block: int = 16,
    skip_input_rotation: bool = False,
    jarq_iters: int = 1,
    grad_w: torch.Tensor | None = None,
    tr_alpha: float = 0.25,
    df_viterbi: bool = False,
    curvetq_start: bool = False,
    xor_trellis_2b: bool = False,
    h_g: torch.Tensor | np.ndarray | None = None,
    subspace_dim_out: int | None = None,
) -> QuantizedMatrix:
    """Hessian-aware LDLQ (and optional GPTAQ asymmetric) matrix quantizer."""
    return quantize_matrix(
        weight,
        bits=bits,
        trellis_depth=trellis_depth,
        mode="ldlq",
        hessian=hessian,
        beam_width=beam_width,
        seed=seed,
        role=role,
        damp=damp,
        subspace_dim=subspace_dim,
        energy_ordering=energy_ordering,
        poly_alu=poly_alu,
        schur_replay=schur_replay,
        curvature_weight=curvature_weight,
        dX_X=dX_X,
        gptaq_alpha=gptaq_alpha,
        signs_in=signs_in,
        svh=svh,
        h_out=h_out,
        schur_block=schur_block,
        skip_input_rotation=skip_input_rotation,
        jarq_iters=jarq_iters,
        grad_w=grad_w,
        tr_alpha=tr_alpha,
        df_viterbi=df_viterbi,
        curvetq_start=curvetq_start,
        xor_trellis_2b=xor_trellis_2b,
        h_g=h_g,
        subspace_dim_out=subspace_dim_out,
    )


def dequantize_matrix(qm: QuantizedMatrix) -> torch.Tensor:
    """Reconstruct dense FP32 weight matrix (for quality evaluation and unit tests)."""
    n_tiles = qm.tile_scales.numel()
    bpt = (TILE_LEN * qm.bits) // 8
    packed = np.ascontiguousarray(qm.packed.cpu().numpy().reshape(n_tiles, bpt), dtype=np.uint8)
    scales = np.ascontiguousarray(qm.tile_scales.cpu().numpy(), dtype=np.float32)
    lut = np.ascontiguousarray(qm.lut_f32.cpu().numpy(), dtype=np.float32)
    lut_i8 = np.ascontiguousarray(qm.lut_i8.cpu().numpy(), dtype=np.int8)
    lut_e2m5 = np.ascontiguousarray(qm.lut_e2m5.cpu().numpy(), dtype=np.uint8)

    cb = CPTCCodebook(
        bits=qm.bits,
        trellis_depth=qm.trellis_depth,
        a0=qm.a0,
        a1=qm.a1,
        lut_f32=lut,
        lut_i8=lut_i8,
        lut_e2m5=lut_e2m5,
        i8_scale=qm.i8_scale,
    )

    if qm.tile_meta is not None:
        meta_scales, start_states, flags = unpack_tile_meta(qm.tile_meta)
        assert isinstance(meta_scales, np.ndarray)
        assert isinstance(start_states, np.ndarray)
        assert isinstance(flags, np.ndarray)
        use_linear = bool(np.any((flags & np.uint32(MATE_TILE_FLAG_CURVETQ_START)) != 0))
        use_xor = bool(np.any((flags & np.uint32(MATE_TILE_FLAG_XOR_TRELLIS_2B)) != 0)) or is_xor_trellis_2b_codebook(cb)
        sv = decode_xor_trellis_2b_state_table(cb) if use_xor else decode_state_table(cb)
        out_tiles = _decode_tiles_state_table_np(
            packed,
            meta_scales,
            sv,
            qm.bits,
            qm.trellis_depth,
            start_states=start_states if use_linear else None,
        )
    elif is_xor_trellis_2b_codebook(cb):
        sv = decode_xor_trellis_2b_state_table(cb)
        out_tiles = _decode_tiles_state_table_np(
            packed, scales, sv, qm.bits, qm.trellis_depth
        )
    elif is_ih4_dp4a_lut(lut):
        out_tiles = _decode_tiles_ih4_np(
            packed, scales, qm.bits, qm.trellis_depth, qm.a0, qm.a1, float(lut[0])
        )
    else:
        out_tiles = np.zeros((n_tiles, TILE_LEN), dtype=np.float32)
        lib = get_lib()
        lib.mate_cptc_decode_tiles_f32(
            np_ptr(packed), np_ptr(scales), np_ptr(lut), np_ptr(out_tiles),
            n_tiles, TILE_LEN, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        )
    w_rot = _unpack_from_tiles(out_tiles, qm.out_features, qm.padded_in, qm.subspace_dim)
    w_rec = _signed_fwht_np(w_rot, qm.signs_in.cpu().numpy(), qm.subspace_dim, inverse=True)
    w_out = w_rec[:, : qm.in_features].copy()
    if qm.svh is not None:
        svh_np = qm.svh.detach().cpu().to(dtype=torch.float32).numpy().reshape(qm.out_features, 1)
        w_out = (w_out * svh_np).astype(np.float32, copy=False)
    return torch.from_numpy(w_out)


def save_checkpoint(
    path: str | Path,
    quantized: dict[str, QuantizedMatrix],
    extra_tensors: dict[str, torch.Tensor] | None = None,
    model_meta: dict[str, object] | None = None,
) -> None:
    """Save a mixed-precision CPTC-TQIR model checkpoint to Safetensors."""
    tensors: dict[str, torch.Tensor] = {}
    layers_meta: dict[str, dict[str, object]] = {}

    for name, qm in quantized.items():
        tensors[f"{name}.packed"] = qm.packed.contiguous().cpu()
        tensors[f"{name}.tile_scales"] = qm.tile_scales.contiguous().cpu()
        tensors[f"{name}.lut_f32"] = qm.lut_f32.contiguous().cpu()
        tensors[f"{name}.lut_i8"] = qm.lut_i8.contiguous().cpu()
        tensors[f"{name}.lut_e2m5"] = qm.lut_e2m5.contiguous().cpu()
        tensors[f"{name}.signs_in"] = qm.signs_in.contiguous().cpu()
        if qm.svh is not None:
            tensors[f"{name}.svh"] = qm.svh.contiguous().cpu()
        if qm.tile_meta is not None:
            tensors[f"{name}.tile_meta"] = qm.tile_meta.contiguous().cpu().to(torch.int32)
        layers_meta[name] = {
            "out_features": qm.out_features,
            "in_features": qm.in_features,
            "padded_in": qm.padded_in,
            "bits": qm.bits,
            "trellis_depth": qm.trellis_depth,
            "a0": qm.a0,
            "a1": qm.a1,
            "i8_scale": qm.i8_scale,
            "role": qm.role,
            "codec": qm.codec,
            "subspace_dim": qm.subspace_dim,
        }

    if extra_tensors:
        for k, t in extra_tensors.items():
            tensors[f"__extra__.{k}"] = t.detach().contiguous().cpu()

    metadata = {
        "format": "mate-cptc-tqir-v1",
        "layers": json.dumps(layers_meta),
        "model": json.dumps(model_meta or {}),
    }
    save_file(tensors, str(path), metadata=metadata)


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, QuantizedMatrix], dict[str, torch.Tensor], dict[str, object]]:
    """Load a CPTC-TQIR Safetensors checkpoint back into QuantizedMatrix objects."""
    from safetensors import safe_open

    dev = torch.device(device)
    if dev.type == "cuda":
        idx = (
            dev.index
            if dev.index is not None
            else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
        )
        st_device = f"cuda:{idx}"
    elif dev.type == "cpu":
        st_device = "cpu"
    else:
        st_device = str(dev)

    with safe_open(str(path), framework="pt", device=st_device) as f:
        raw_meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    layers_meta = json.loads(raw_meta.get("layers", "{}"))
    model_meta = json.loads(raw_meta.get("model", "{}"))

    quantized: dict[str, QuantizedMatrix] = {}
    for name, info in layers_meta.items():
        quantized[name] = QuantizedMatrix(
            out_features=int(info["out_features"]),
            in_features=int(info["in_features"]),
            padded_in=int(info["padded_in"]),
            bits=int(info["bits"]),
            trellis_depth=int(info["trellis_depth"]),
            a0=int(info["a0"]),
            a1=int(info["a1"]),
            i8_scale=float(info["i8_scale"]),
            packed=tensors[f"{name}.packed"],
            tile_scales=tensors[f"{name}.tile_scales"],
            lut_f32=tensors[f"{name}.lut_f32"],
            lut_i8=tensors[f"{name}.lut_i8"],
            lut_e2m5=tensors[f"{name}.lut_e2m5"],
            signs_in=tensors[f"{name}.signs_in"],
            role=str(info.get("role", "dense")),
            codec=str(info.get("codec", CPTCTQIRCodec.name)),
            subspace_dim=int(info.get("subspace_dim", SUBSPACE_DIM)),
            svh=tensors.get(f"{name}.svh"),
            tile_meta=tensors.get(f"{name}.tile_meta"),
        )

    extra: dict[str, torch.Tensor] = {}
    prefix = "__extra__."
    for k, t in tensors.items():
        if k.startswith(prefix):
            extra[k[len(prefix) :]] = t

    return quantized, extra, model_meta


# HRQ (Hadamard-Rotated Quantization) format constants, RTN & LDLQ quantizers

HRQ_PAIR2D_2B = 1
HRQ_BITPLANE_2B = 2
HRQ_PAIR2D_25B = 3
HRQ_BITPLANE_3B = 4
HRQ_VSHUF_4B = 5
HRQ_GROUP_SIZE = 128

# Exact 16 2D Gaussian centroids from k-means (n_samples=50000, symmetric=False, seed=123).
HRQ_PAIR2D_2B_C0 = np.array(
    [
        0.23555830121040344,
        -1.155443787574768,
        -1.4898029565811157,
        -0.7578904628753662,
        -0.9228405356407166,
        -0.4150431752204895,
        0.8159381151199341,
        -1.9142135381698608,
        0.012365826405584812,
        0.9549494385719299,
        -0.16372568905353546,
        0.028150362893939018,
        0.3987886309623718,
        1.3126885890960693,
        1.4994021654129028,
        1.9775798320770264,
    ],
    dtype=np.float32,
)
HRQ_PAIR2D_2B_C1 = np.array(
    [
        -1.9410507678985596,
        -1.578587532043457,
        1.2024167776107788,
        -0.5876882672309875,
        0.22656066715717316,
        0.8853790760040283,
        -0.5711455941200256,
        -0.2688520550727844,
        -0.006439675111323595,
        0.27974075078964233,
        1.9704747200012207,
        -0.9616219997406006,
        0.915831983089447,
        1.4757342338562012,
        -1.330273985862732,
        0.07125231623649597,
    ],
    dtype=np.float32,
)
HRQ_PAIR2D_2B_CENTROIDS = np.stack([HRQ_PAIR2D_2B_C0, HRQ_PAIR2D_2B_C1], axis=-1).astype(np.float32)

# Exact 2-bit additive bitplane alphas: w(b0, b1) = 0.5288*(2*b0 - 1) + 0.9816*(2*b1 - 1).
HRQ_BITPLANE_2B_ALPHAS = np.array([0.5288, 0.9816], dtype=np.float32)
HRQ_BITPLANE_2B_LEVELS = np.array(
    [
        HRQ_BITPLANE_2B_ALPHAS[0] * (2 * ((i >> 0) & 1) - 1)
        + HRQ_BITPLANE_2B_ALPHAS[1] * (2 * ((i >> 1) & 1) - 1)
        for i in range(4)
    ],
    dtype=np.float32,
)

# Exact 32 centrally-symmetric 2D Gaussian centroids (positive half; bit 4 = sign negates).
HRQ_PAIR2D_25B_C0 = np.array(
    [
        0.14913088083267212,
        -1.873191237449646,
        -2.11496901512146,
        -0.73795086145401,
        -1.24590265750885,
        -0.6089996695518494,
        0.5650196671485901,
        -1.3689862489700317,
        0.0022505358792841434,
        1.3076967000961304,
        -0.7754808068275452,
        -0.09651941061019897,
        0.6290683746337891,
        0.7035301923751831,
        1.0872890949249268,
        2.197786808013916,
    ],
    dtype=np.float32,
)
HRQ_PAIR2D_25B_C1 = np.array(
    [
        -1.581858515739441,
        -1.5550779104232788,
        1.1164008378982544,
        -1.2752106189727783,
        -0.10529032349586487,
        0.16706013679504395,
        -0.8259301781654358,
        -0.7907001972198486,
        -0.2911442816257477,
        -0.5827404260635376,
        2.360422372817993,
        -0.9140729308128357,
        0.48386669158935547,
        2.2081375122070312,
        -1.4137805700302124,
        0.16065911948680878,
    ],
    dtype=np.float32,
)
_HRQ_PAIR2D_25B_POS = np.stack([HRQ_PAIR2D_25B_C0, HRQ_PAIR2D_25B_C1], axis=-1).astype(np.float32)
HRQ_PAIR2D_25B_CENTROIDS = np.concatenate([_HRQ_PAIR2D_25B_POS, -_HRQ_PAIR2D_25B_POS], axis=0).astype(
    np.float32
)

# Exact 3-bit additive bitplane alphas: w(b0,b1,b2) = 0.3007*(2*b0-1) + 0.6068*(2*b1-1) + 1.1558*(2*b2-1).
HRQ_BITPLANE_3B_ALPHAS = np.array([0.3007, 0.6068, 1.1558], dtype=np.float32)
HRQ_BITPLANE_3B_LEVELS = np.array(
    [
        HRQ_BITPLANE_3B_ALPHAS[0] * (2 * ((i >> 0) & 1) - 1)
        + HRQ_BITPLANE_3B_ALPHAS[1] * (2 * ((i >> 1) & 1) - 1)
        + HRQ_BITPLANE_3B_ALPHAS[2] * (2 * ((i >> 2) & 1) - 1)
        for i in range(8)
    ],
    dtype=np.float32,
)

# Exact 4-bit unsigned u63 Lloyd-Max codebook on [-2.732595, +2.732595].
HRQ_VSHUF_4B_U63 = np.array(
    [0, 8, 13, 17, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 55, 63],
    dtype=np.uint8,
)
HRQ_VSHUF_4B_LO = -2.732595
HRQ_VSHUF_4B_HI = 2.732595
HRQ_VSHUF_4B_STEP = (HRQ_VSHUF_4B_HI - HRQ_VSHUF_4B_LO) / 63.0
HRQ_VSHUF_4B_LEVELS = (
    HRQ_VSHUF_4B_LO + HRQ_VSHUF_4B_U63.astype(np.float64) * HRQ_VSHUF_4B_STEP
).astype(np.float32)

_HRQ_FMT_META: dict[int, tuple[str, float, float]] = {
    HRQ_PAIR2D_2B: ("hrq_pair2b", 2.0, 2.125),
    HRQ_BITPLANE_2B: ("hrq_bp2b", 2.0, 2.125),
    HRQ_PAIR2D_25B: ("hrq25", 2.5, 2.625),
    HRQ_BITPLANE_3B: ("hrq_bp3b", 3.0, 3.125),
    HRQ_VSHUF_4B: ("hrq_vshuf4b", 4.0, 4.125),
}


def resolve_hrq_format(
    codec: str = "hrq",
    bits: int | float | None = None,
    hrq_fmt: int | None = None,
) -> int:
    """Map (codec, bits, hrq_fmt) to canonical HRQ format enum in 1..5."""
    if hrq_fmt is not None:
        fmt = int(hrq_fmt)
        if fmt not in _HRQ_FMT_META:
            raise ValueError(f"unsupported hrq_fmt={fmt} (expected 1..5)")
        return fmt

    c = codec.strip().lower()
    if c in ("hrq_pair2b", "hrq_pair2d_2b"):
        return HRQ_PAIR2D_2B
    if c in ("hrq_bp2b", "hrq_bitplane_2b"):
        return HRQ_BITPLANE_2B
    if c in ("hrq25", "hrq_pair25b", "hrq_pair2d_25b"):
        return HRQ_PAIR2D_25B
    if c in ("hrq_bp3b", "hrq_bitplane_3b"):
        return HRQ_BITPLANE_3B
    if c in ("hrq_vshuf4b", "hrq_4b"):
        return HRQ_VSHUF_4B
    if c == "hrq":
        b = 3.0 if bits is None else float(bits)
        if abs(b - 2.0) < 1e-6:
            return HRQ_PAIR2D_2B
        if abs(b - 2.5) < 1e-6:
            return HRQ_PAIR2D_25B
        if abs(b - 3.0) < 1e-6:
            return HRQ_BITPLANE_3B
        if abs(b - 4.0) < 1e-6:
            return HRQ_VSHUF_4B
        raise ValueError(f"unsupported bits={bits} for codec='hrq' (expected 2, 2.5, 3, or 4)")
    raise ValueError(f"unsupported HRQ codec {codec!r}")


def hrq_format_bits(hrq_fmt: int) -> float:
    return _HRQ_FMT_META[int(hrq_fmt)][1]


def hrq_format_bpw(hrq_fmt: int) -> float:
    return _HRQ_FMT_META[int(hrq_fmt)][2]


def hrq_format_name(hrq_fmt: int) -> str:
    return _HRQ_FMT_META[int(hrq_fmt)][0]


def hrq_codes_shape(hrq_fmt: int, out_features: int, padded_in: int) -> tuple[int, ...]:
    if padded_in % HRQ_GROUP_SIZE != 0:
        raise ValueError(f"padded_in={padded_in} must be divisible by {HRQ_GROUP_SIZE}")
    fmt = int(hrq_fmt)
    if fmt in (HRQ_PAIR2D_2B, HRQ_BITPLANE_2B):
        return (out_features, padded_in // 4)
    if fmt in (HRQ_PAIR2D_25B, HRQ_VSHUF_4B):
        return (out_features, padded_in // 2)
    if fmt == HRQ_BITPLANE_3B:
        return (out_features, padded_in // HRQ_GROUP_SIZE, 3, 16)
    raise ValueError(f"unsupported hrq_fmt={fmt}")


@dataclass(slots=True)
class HRQMatrix:
    """Canonical Hadamard-Rotated Quantized (HRQ) weight tensor."""

    out_features: int
    in_features: int
    padded_in: int
    hrq_fmt: int
    codes: torch.Tensor       # uint8, canonical layout per hrq_fmt
    scales_f16: torch.Tensor  # float16, shape [out_features, padded_in // 128]
    signs_in: torch.Tensor    # int8, shape [padded_in]
    role: str = "dense"
    codec: str = "hrq"

    @property
    def bits(self) -> float:
        return hrq_format_bits(self.hrq_fmt)

    @property
    def compressed_bytes(self) -> int:
        return (
            self.codes.numel()
            + self.scales_f16.numel() * 2
            + self.signs_in.numel()
        )

    @property
    def effective_bpw(self) -> float:
        return (self.compressed_bytes * 8.0) / float(self.out_features * self.in_features)


def _pack_hrq_codes(idx: np.ndarray, hrq_fmt: int) -> np.ndarray:
    fmt = int(hrq_fmt)
    if fmt == HRQ_PAIR2D_2B:
        # idx: [N, K // 2] in 0..15 -> [N, K // 4] (lo nibble = pair0, hi nibble = pair1)
        p = idx.astype(np.uint8, copy=False)
        return np.ascontiguousarray((p[:, 0::2] & 0x0F) | ((p[:, 1::2] & 0x0F) << 4), dtype=np.uint8)
    if fmt == HRQ_BITPLANE_2B:
        # idx: [N, K] in 0..3 -> [N, K // 4], 2 bits/weight LSB-first
        q = idx.astype(np.uint8, copy=False)
        return np.ascontiguousarray(
            (q[:, 0::4] & 0x03)
            | ((q[:, 1::4] & 0x03) << 2)
            | ((q[:, 2::4] & 0x03) << 4)
            | ((q[:, 3::4] & 0x03) << 6),
            dtype=np.uint8,
        )
    if fmt == HRQ_PAIR2D_25B:
        # idx: [N, K // 2] in 0..31 (bits 0..3 = centroid, bit 4 = sign)
        return np.ascontiguousarray(idx.astype(np.uint8, copy=False) & 0x1F, dtype=np.uint8)
    if fmt == HRQ_BITPLANE_3B:
        # idx: [N, K] in 0..7 -> [N, K // 128, 3, 16] bit-packed LSB-first per plane
        n_out, k_in = idx.shape
        n_groups = k_in // HRQ_GROUP_SIZE
        q = idx.reshape(n_out, n_groups, HRQ_GROUP_SIZE).astype(np.uint8, copy=False)
        out = np.empty((n_out, n_groups, 3, 16), dtype=np.uint8)
        for p in range(3):
            out[:, :, p, :] = np.packbits((q >> p) & 1, axis=-1, bitorder="little")
        return np.ascontiguousarray(out, dtype=np.uint8)
    if fmt == HRQ_VSHUF_4B:
        # idx: [N, K] in 0..15 -> [N, K // 2] (lo nibble = w0, hi nibble = w1)
        q = idx.astype(np.uint8, copy=False)
        return np.ascontiguousarray((q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4), dtype=np.uint8)
    raise ValueError(f"unsupported hrq_fmt={fmt}")


def _unpack_hrq_rotated(
    codes: np.ndarray,
    scales_f16: np.ndarray,
    hrq_fmt: int,
) -> np.ndarray:
    """Reconstruct rotated FP32 weights [N, K] from canonical HRQ codes and FP16 scales."""
    fmt = int(hrq_fmt)
    sc = np.ascontiguousarray(scales_f16, dtype=np.float16).astype(np.float32)
    n_out, n_groups = sc.shape
    k_in = n_groups * HRQ_GROUP_SIZE
    c = np.ascontiguousarray(codes, dtype=np.uint8)

    if fmt == HRQ_PAIR2D_2B:
        c2 = c.reshape(n_out, k_in // 4)
        p0 = c2 & 0x0F
        p1 = (c2 >> 4) & 0x0F
        w = np.empty((n_out, k_in), dtype=np.float32)
        w[:, 0::4] = HRQ_PAIR2D_2B_C0[p0]
        w[:, 1::4] = HRQ_PAIR2D_2B_C1[p0]
        w[:, 2::4] = HRQ_PAIR2D_2B_C0[p1]
        w[:, 3::4] = HRQ_PAIR2D_2B_C1[p1]
    elif fmt == HRQ_BITPLANE_2B:
        c2 = c.reshape(n_out, k_in // 4)
        w = np.empty((n_out, k_in), dtype=np.float32)
        w[:, 0::4] = HRQ_BITPLANE_2B_LEVELS[c2 & 0x03]
        w[:, 1::4] = HRQ_BITPLANE_2B_LEVELS[(c2 >> 2) & 0x03]
        w[:, 2::4] = HRQ_BITPLANE_2B_LEVELS[(c2 >> 4) & 0x03]
        w[:, 3::4] = HRQ_BITPLANE_2B_LEVELS[(c2 >> 6) & 0x03]
    elif fmt == HRQ_PAIR2D_25B:
        c2 = c.reshape(n_out, k_in // 2)
        idx = c2 & 0x0F
        sgn = np.where((c2 >> 4) & 1, np.float32(-1.0), np.float32(1.0))
        w = np.empty((n_out, k_in), dtype=np.float32)
        w[:, 0::2] = HRQ_PAIR2D_25B_C0[idx] * sgn
        w[:, 1::2] = HRQ_PAIR2D_25B_C1[idx] * sgn
    elif fmt == HRQ_BITPLANE_3B:
        c4 = c.reshape(n_out, n_groups, 3, 16)
        b0 = np.unpackbits(c4[:, :, 0, :], axis=-1, bitorder="little")
        b1 = np.unpackbits(c4[:, :, 1, :], axis=-1, bitorder="little")
        b2 = np.unpackbits(c4[:, :, 2, :], axis=-1, bitorder="little")
        idx = b0 | (b1 << 1) | (b2 << 2)
        w = HRQ_BITPLANE_3B_LEVELS[idx].reshape(n_out, k_in)
    elif fmt == HRQ_VSHUF_4B:
        c2 = c.reshape(n_out, k_in // 2)
        w = np.empty((n_out, k_in), dtype=np.float32)
        w[:, 0::2] = HRQ_VSHUF_4B_LEVELS[c2 & 0x0F]
        w[:, 1::2] = HRQ_VSHUF_4B_LEVELS[(c2 >> 4) & 0x0F]
    else:
        raise ValueError(f"unsupported hrq_fmt={fmt}")

    return np.ascontiguousarray(
        (w.reshape(n_out, n_groups, HRQ_GROUP_SIZE) * sc[:, :, None]).reshape(n_out, k_in),
        dtype=np.float32,
    )


def _calibrate_hrq_1d_rtn(
    w_rot: np.ndarray,
    levels: np.ndarray,
    ls_iters: int = 2,
    row_chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized chunked RTN quantization for sorted 1D HRQ codebooks."""
    n_out, k_in = w_rot.shape
    n_groups = k_in // HRQ_GROUP_SIZE
    midpoints = (0.5 * (levels[:-1] + levels[1:])).astype(np.float32)

    idx_out = np.empty((n_out, k_in), dtype=np.uint8)
    scales_out = np.empty((n_out, n_groups), dtype=np.float16)

    for r0 in range(0, n_out, row_chunk):
        r1 = min(n_out, r0 + row_chunk)
        flat = w_rot[r0:r1].reshape(r1 - r0, n_groups, HRQ_GROUP_SIZE)
        scale = np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True)).astype(np.float32)
        nz = scale > np.float32(1e-12)
        for _ in range(max(1, ls_iters)):
            safe_s = np.where(nz, scale, np.float32(1.0))
            xn = flat / safe_s
            idx = np.searchsorted(midpoints, xn).astype(np.uint8)
            q = levels[idx]
            num = np.sum(flat * q, axis=-1, keepdims=True)
            den = np.sum(q * q, axis=-1, keepdims=True)
            scale = np.where(den > np.float32(1e-12), num / np.maximum(den, np.float32(1e-12)), np.float32(0.0))
            nz = np.abs(scale) > np.float32(1e-12)
        sc_f16 = scale.astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        nz_f16 = np.abs(sc_f32) > np.float32(1e-12)
        safe_f32 = np.where(nz_f16, sc_f32, np.float32(1.0))
        idx = np.searchsorted(midpoints, flat / safe_f32).astype(np.uint8)
        idx = np.where(nz_f16, idx, np.uint8(0))
        idx_out[r0:r1] = idx.reshape(r1 - r0, k_in)
        scales_out[r0:r1] = sc_f16.squeeze(-1)

    return idx_out, scales_out


def _calibrate_hrq_2d_rtn(
    w_rot: np.ndarray,
    centroids: np.ndarray,
    ls_iters: int = 2,
    row_chunk: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized chunked RTN quantization for 2D pair HRQ codebooks."""
    n_out, k_in = w_rot.shape
    n_groups = k_in // HRQ_GROUP_SIZE
    n_pairs = k_in // 2
    c_t = np.ascontiguousarray(centroids.T, dtype=np.float32)  # [2, K_c]
    c_norm2 = np.sum(centroids * centroids, axis=-1).astype(np.float32)  # [K_c]

    idx_out = np.empty((n_out, n_pairs), dtype=np.uint8)
    scales_out = np.empty((n_out, n_groups), dtype=np.float16)

    for r0 in range(0, n_out, row_chunk):
        r1 = min(n_out, r0 + row_chunk)
        rows = r1 - r0
        flat = w_rot[r0:r1].reshape(rows, n_groups, HRQ_GROUP_SIZE)
        pairs = flat.reshape(rows, n_groups, HRQ_GROUP_SIZE // 2, 2)
        scale = np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True)).astype(np.float32)
        nz = scale > np.float32(1e-12)
        for _ in range(max(1, ls_iters)):
            safe_s = np.where(nz, scale, np.float32(1.0))
            pn = (pairs / safe_s[:, :, None, :]).reshape(-1, 2)
            # Minimize ||p - c||^2 <=> minimize ||c||^2 - 2*(p . c) via SGEMM.
            score = c_norm2[None, :] - np.float32(2.0) * (pn @ c_t)
            idx = np.argmin(score, axis=-1).astype(np.uint8).reshape(rows, n_groups, HRQ_GROUP_SIZE // 2)
            q = centroids[idx].reshape(rows, n_groups, HRQ_GROUP_SIZE)
            num = np.sum(flat * q, axis=-1, keepdims=True)
            den = np.sum(q * q, axis=-1, keepdims=True)
            scale = np.where(den > np.float32(1e-12), num / np.maximum(den, np.float32(1e-12)), np.float32(0.0))
            nz = np.abs(scale) > np.float32(1e-12)
        sc_f16 = scale.astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        nz_f16 = np.abs(sc_f32) > np.float32(1e-12)
        safe_f32 = np.where(nz_f16, sc_f32, np.float32(1.0))
        pn = (pairs / safe_f32[:, :, None, :]).reshape(-1, 2)
        score = c_norm2[None, :] - np.float32(2.0) * (pn @ c_t)
        idx = np.argmin(score, axis=-1).astype(np.uint8).reshape(rows, n_groups, HRQ_GROUP_SIZE // 2)
        idx = np.where(nz_f16, idx, np.uint8(0))
        idx_out[r0:r1] = idx.reshape(rows, n_pairs)
        scales_out[r0:r1] = sc_f16.squeeze(-1)

    return idx_out, scales_out


def _cholesky_hessian_rot(
    hessian: torch.Tensor,
    signs_in: np.ndarray,
    in_features: int,
    padded_in: int,
    damp: float = 0.01,
) -> np.ndarray:
    """Rotate Hessian H -> R H R^T and compute lower Cholesky L with L L^T = H_rot + damp*I."""
    h_np = hessian.detach().cpu().to(torch.float32).numpy()
    if padded_in > in_features:
        h_pad = np.eye(padded_in, dtype=np.float32)
        h_pad[:in_features, :in_features] = h_np
        h_np = h_pad
    h_rot = _signed_fwht_np(h_np, signs_in, HRQ_GROUP_SIZE, inverse=False)
    h_rot = _signed_fwht_np(h_rot.T, signs_in, HRQ_GROUP_SIZE, inverse=False).T
    h_f64 = h_rot.astype(np.float64)
    diag_mean = float(np.mean(np.diag(h_f64)))
    if diag_mean <= 0.0:
        diag_mean = 1.0
    idx = np.arange(padded_in)
    h_f64[idx, idx] += damp * diag_mean
    try:
        l_mat = np.linalg.cholesky(h_f64)
    except np.linalg.LinAlgError:
        h_f64[idx, idx] += 0.1 * diag_mean
        l_mat = np.linalg.cholesky(h_f64)
    return np.ascontiguousarray(l_mat, dtype=np.float32)


def _ldlq_hrq_1d(
    w_rot: np.ndarray,
    l_chol: np.ndarray,
    scales_f16: np.ndarray,
    levels: np.ndarray,
) -> np.ndarray:
    """Exact column-wise 1D LDLQ error feedback for HRQ formats 2, 4, and 5."""
    n_out, k_in = w_rot.shape
    sc = scales_f16.astype(np.float32)
    midpoints = (0.5 * (levels[:-1] + levels[1:])).astype(np.float32)
    idx_out = np.empty((n_out, k_in), dtype=np.uint8)
    err_acc = np.zeros((n_out, k_in), dtype=np.float32)

    for k in range(k_in - 1, -1, -1):
        s = sc[:, k // HRQ_GROUP_SIZE]
        nz = np.abs(s) > np.float32(1e-12)
        safe_s = np.where(nz, s, np.float32(1.0))
        target = w_rot[:, k] + err_acc[:, k] / l_chol[k, k]
        idx_k = np.searchsorted(midpoints, target / safe_s).astype(np.uint8)
        idx_k = np.where(nz, idx_k, np.uint8(0))
        idx_out[:, k] = idx_k
        qk = levels[idx_k] * s
        ek = w_rot[:, k] - qk
        if k > 0:
            err_acc[:, :k] += ek[:, None] * l_chol[k, :k][None, :]

    return idx_out


def _ldlq_hrq_2d(
    w_rot: np.ndarray,
    l_chol: np.ndarray,
    scales_f16: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Exact 2x2-block LDLQ error feedback for 2D pair HRQ formats 1 and 3."""
    n_out, k_in = w_rot.shape
    sc = scales_f16.astype(np.float32)
    n_pairs = k_in // 2
    idx_out = np.empty((n_out, n_pairs), dtype=np.uint8)
    err_acc = np.zeros((n_out, k_in), dtype=np.float32)
    c0 = centroids[:, 0]
    c1 = centroids[:, 1]

    for p in range(n_pairs - 1, -1, -1):
        k0 = 2 * p
        k1 = k0 + 1
        s = sc[:, k0 // HRQ_GROUP_SIZE]
        l00 = l_chol[k0, k0]
        l10 = l_chol[k1, k0]
        l11 = l_chol[k1, k1]
        q0_cand = s[:, None] * c0[None, :]
        q1_cand = s[:, None] * c1[None, :]
        e0 = w_rot[:, k0 : k0 + 1] - q0_cand
        e1 = w_rot[:, k1 : k1 + 1] - q1_cand
        res0 = e0 * l00 + e1 * l10 + err_acc[:, k0 : k0 + 1]
        res1 = e1 * l11 + err_acc[:, k1 : k1 + 1]
        idx_p = np.argmin(res0 * res0 + res1 * res1, axis=-1).astype(np.uint8)
        idx_out[:, p] = idx_p
        ek0 = w_rot[:, k0] - s * c0[idx_p]
        ek1 = w_rot[:, k1] - s * c1[idx_p]
        if k0 > 0:
            err_acc[:, :k0] += (
                ek0[:, None] * l_chol[k0, :k0][None, :]
                + ek1[:, None] * l_chol[k1, :k0][None, :]
            )

    return idx_out


def quantize_hrq_weight(
    weight: torch.Tensor,
    bits: int | float | None = 3,
    codec: str = "hrq",
    hrq_fmt: int | None = None,
    mode: str = "auto",
    hessian: torch.Tensor | None = None,
    seed: int = 0,
    role: str = "dense",
    ls_iters: int = 2,
    damp: float = 0.01,
    signs_in: torch.Tensor | np.ndarray | None = None,
) -> HRQMatrix:
    """Quantize a 2D [out_features, in_features] weight tensor into canonical HRQ format."""
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if mode not in ("auto", "mse", "rtn", "ldlq"):
        raise ValueError(f"mode must be 'auto', 'mse', 'rtn', or 'ldlq', got {mode!r}")

    fmt = resolve_hrq_format(codec=codec, bits=bits, hrq_fmt=hrq_fmt)
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded_in = pad_in_features(in_features, subspace_dim=HRQ_GROUP_SIZE)

    if signs_in is not None:
        if isinstance(signs_in, torch.Tensor):
            sg_np = np.ascontiguousarray(signs_in.detach().cpu().numpy(), dtype=np.int8)
        else:
            sg_np = np.ascontiguousarray(signs_in, dtype=np.int8)
        if sg_np.shape != (padded_in,):
            raise ValueError(f"signs_in must have shape ({padded_in},), got {sg_np.shape}")
    else:
        rng = np.random.default_rng(seed)
        sg_np = rng.choice(np.array([-1, 1], dtype=np.int8), size=padded_in)

    w_np = np.ascontiguousarray(weight.detach().cpu().to(torch.float32).numpy(), dtype=np.float32)
    if padded_in > in_features:
        w_np = np.pad(w_np, ((0, 0), (0, padded_in - in_features)), mode="constant")
    w_rot = _signed_fwht_np(w_np, sg_np, HRQ_GROUP_SIZE, inverse=False)

    use_ldlq = hessian is not None and mode in ("auto", "ldlq")
    if fmt == HRQ_PAIR2D_2B:
        idx, scales_f16 = _calibrate_hrq_2d_rtn(w_rot, HRQ_PAIR2D_2B_CENTROIDS, ls_iters=ls_iters)
        if use_ldlq:
            l_chol = _cholesky_hessian_rot(hessian, sg_np, in_features, padded_in, damp=damp)
            idx = _ldlq_hrq_2d(w_rot, l_chol, scales_f16, HRQ_PAIR2D_2B_CENTROIDS)
    elif fmt == HRQ_BITPLANE_2B:
        idx, scales_f16 = _calibrate_hrq_1d_rtn(w_rot, HRQ_BITPLANE_2B_LEVELS, ls_iters=ls_iters)
        if use_ldlq:
            l_chol = _cholesky_hessian_rot(hessian, sg_np, in_features, padded_in, damp=damp)
            idx = _ldlq_hrq_1d(w_rot, l_chol, scales_f16, HRQ_BITPLANE_2B_LEVELS)
    elif fmt == HRQ_PAIR2D_25B:
        idx, scales_f16 = _calibrate_hrq_2d_rtn(w_rot, HRQ_PAIR2D_25B_CENTROIDS, ls_iters=ls_iters)
        if use_ldlq:
            l_chol = _cholesky_hessian_rot(hessian, sg_np, in_features, padded_in, damp=damp)
            idx = _ldlq_hrq_2d(w_rot, l_chol, scales_f16, HRQ_PAIR2D_25B_CENTROIDS)
    elif fmt == HRQ_BITPLANE_3B:
        idx, scales_f16 = _calibrate_hrq_1d_rtn(w_rot, HRQ_BITPLANE_3B_LEVELS, ls_iters=ls_iters)
        if use_ldlq:
            l_chol = _cholesky_hessian_rot(hessian, sg_np, in_features, padded_in, damp=damp)
            idx = _ldlq_hrq_1d(w_rot, l_chol, scales_f16, HRQ_BITPLANE_3B_LEVELS)
    elif fmt == HRQ_VSHUF_4B:
        idx, scales_f16 = _calibrate_hrq_1d_rtn(w_rot, HRQ_VSHUF_4B_LEVELS, ls_iters=ls_iters)
        if use_ldlq:
            l_chol = _cholesky_hessian_rot(hessian, sg_np, in_features, padded_in, damp=damp)
            idx = _ldlq_hrq_1d(w_rot, l_chol, scales_f16, HRQ_VSHUF_4B_LEVELS)
    else:
        raise ValueError(f"unsupported hrq_fmt={fmt}")

    codes = _pack_hrq_codes(idx, fmt)
    return HRQMatrix(
        out_features=out_features,
        in_features=in_features,
        padded_in=padded_in,
        hrq_fmt=fmt,
        codes=torch.from_numpy(codes),
        scales_f16=torch.from_numpy(np.ascontiguousarray(scales_f16, dtype=np.float16)),
        signs_in=torch.from_numpy(sg_np.copy()),
        role=role,
        codec=hrq_format_name(fmt),
    )


def dequantize_hrq_codes(
    codes: np.ndarray | torch.Tensor,
    scales_f16: np.ndarray | torch.Tensor,
    signs_in: np.ndarray | torch.Tensor | None,
    hrq_fmt: int,
    in_features: int | None = None,
    apply_inv_fwht: bool = True,
) -> np.ndarray:
    """Dequantize canonical HRQ codes and FP16 scales to dense FP32 numpy array."""
    codes_np = codes.detach().cpu().numpy() if isinstance(codes, torch.Tensor) else np.asarray(codes)
    scales_np = (
        scales_f16.detach().cpu().numpy()
        if isinstance(scales_f16, torch.Tensor)
        else np.asarray(scales_f16)
    )
    w_rot = _unpack_hrq_rotated(codes_np, scales_np, hrq_fmt)
    if apply_inv_fwht:
        if signs_in is None:
            sg_np = np.ones((w_rot.shape[1],), dtype=np.int8)
        elif isinstance(signs_in, torch.Tensor):
            sg_np = signs_in.detach().cpu().numpy().astype(np.int8, copy=False)
        else:
            sg_np = np.asarray(signs_in, dtype=np.int8)
        w = _signed_fwht_np(w_rot, sg_np, HRQ_GROUP_SIZE, inverse=True)
    else:
        w = w_rot
    if in_features is not None and in_features < w.shape[1]:
        return np.ascontiguousarray(w[:, :in_features], dtype=np.float32)
    return np.ascontiguousarray(w, dtype=np.float32)


def dequantize_hrq_weight(qm: HRQMatrix) -> torch.Tensor:
    """Reconstruct dense FP32 weight matrix [out_features, in_features] from HRQMatrix."""
    w = dequantize_hrq_codes(
        qm.codes,
        qm.scales_f16,
        qm.signs_in,
        qm.hrq_fmt,
        in_features=qm.in_features,
        apply_inv_fwht=True,
    )
    return torch.from_numpy(w.copy())

