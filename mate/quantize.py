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
from safetensors.torch import load_file, save_file

from . import cuda_ext
from ._bridge import get_lib, get_max_gpu_ops, np_ptr
from ._hadamard import (
    _HADAMARD_CACHE,
    _hadamard_matrix,
    _signed_fwht_np,
    _signed_fwht_torch,
)
from .cptc import CPTCCodebook, decode_state_table, is_ih4_dp4a_lut, make_codebook

SUBSPACE_DIM = 128
TILE_LEN = 256  # Always 256 weights per CPTC tile: 2x128 for B=128, 4x64 for B=64.
_TILE_POOL: ThreadPoolExecutor | None = None
_TILE_POOL_WORKERS = 0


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
        quantize_lut_to_i8: bool = True,
        poly_alu: bool = False,
    ):
        self.codebook: CPTCCodebook = make_codebook(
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
            and 1 <= cb.bits <= 4
            and cb.trellis_depth >= cb.bits
        ):
            return False
        n_surv = 1 << (cb.trellis_depth - cb.bits)
        if n_surv > 256:
            return False
        if cuda_ext.is_available():
            return cb.trellis_depth <= 12
        if cb.trellis_depth > 10:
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

    def encode_tiles_gpu(self, tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [num_tiles, 256] FP32 CUDA tiles via native CUDA C++ or MAX Mojo Viterbi kernel."""
        t = tiles.to(dtype=torch.float32).contiguous()
        assert t.ndim == 2 and t.shape[1] == TILE_LEN and t.is_cuda
        cb = self.codebook
        if cuda_ext.is_available():
            sv = self._gpu_state_vals(t.device)
            return cuda_ext.cptc_encode_tiles(t, sv, cb.bits, cb.trellis_depth)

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
    quantize_lut_to_i8: bool = True,
    poly_alu: bool = False,
) -> CPTCTQIRCodec:
    """Return a shared CPTCTQIRCodec instance to preserve _gpu_sv_cache across calls."""
    return CPTCTQIRCodec(
        bits=int(bits),
        trellis_depth=int(trellis_depth),
        beam_width=int(beam_width),
        quantize_lut_to_i8=bool(quantize_lut_to_i8),
        poly_alu=bool(poly_alu),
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

    @property
    def compressed_bytes(self) -> int:
        return (
            self.packed.numel()
            + self.tile_scales.numel() * 4
            + self.lut_i8.numel()
            + self.signs_in.numel()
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


def _ldlq_group_quantize(
    w_rot: np.ndarray,
    hessian_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
    energy_ordering: bool = True,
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

    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = np.zeros((n_blocks, n_groups, bpt), dtype=np.uint8)
    scales_grid = np.zeros((n_blocks, n_groups), dtype=np.float32)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        block = w_work[:, c0:c1]
        tiles_g = np.ascontiguousarray(block.reshape(n_blocks, TILE_LEN), dtype=np.float32)
        p_g, s_g = codec.encode_tiles(tiles_g)
        orig_g = int(perm[g])
        packed_grid[:, orig_g, :] = p_g
        scales_grid[:, orig_g] = s_g

        if g > 0:
            dec_g = codec.decode_tiles(p_g, s_g).reshape(n_blocks * tile_rows, subspace_dim)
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


def diagonal_curvature_viterbi_encode(
    tiles: np.ndarray,
    col_weights: np.ndarray,
    codebook: CPTCCodebook,
    *,
    scale_iters: int = 2,
    tile_chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal-curvature weighted 2-pass tail-biting Viterbi inside rotated space.

    Minimizes sum_t d_t * (w_t - scale * c(q_t))^2 while keeping the H_128/H_64
    Hadamard rotation and CPTC-TQIR bitstream format completely intact.
    """
    w = np.ascontiguousarray(tiles, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != TILE_LEN:
        raise ValueError(f"expected tiles shape [N, {TILE_LEN}], got {w.shape}")
    n_tiles = w.shape[0]
    bits = int(codebook.bits)
    depth = int(codebook.trellis_depth)
    m_bits = depth - bits
    n_surv = 1 << m_bits
    n_sym = 1 << bits
    surv_mask = n_surv - 1
    bpt = (TILE_LEN * bits) // 8

    cw = np.asarray(col_weights, dtype=np.float32)
    if cw.ndim == 1:
        if cw.shape[0] != TILE_LEN:
            raise ValueError(f"expected 1D col_weights length {TILE_LEN}, got {cw.shape[0]}")
        cw_mat = np.broadcast_to(cw[None, :], (n_tiles, TILE_LEN))
    elif cw.shape == (n_tiles, TILE_LEN):
        cw_mat = cw
    else:
        raise ValueError(f"col_weights shape {cw.shape} incompatible with tiles {w.shape}")
    cw_pos = np.maximum(cw_mat, np.float32(1e-12))
    cw_norm = (cw_pos / np.maximum(np.mean(cw_pos, axis=1, keepdims=True), np.float32(1e-12))).astype(
        np.float32
    )

    if n_tiles == 0:
        return np.zeros((0, bpt), dtype=np.uint8), np.zeros((0,), dtype=np.float32)

    state_vals = decode_state_table(codebook).astype(np.float32, copy=False)

    # For large trellis depths (L > 10), encode with standard Viterbi then apply
    # exact closed-form diagonal-curvature scale refinement.
    if depth > 10 or n_surv > 256:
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

    packed_out = np.empty((n_tiles, bpt), dtype=np.uint8)
    scales_out = np.empty((n_tiles,), dtype=np.float32)
    n_iters = max(1, int(scale_iters))

    for lo in range(0, n_tiles, tile_chunk):
        hi = min(n_tiles, lo + tile_chunk)
        bsz = hi - lo
        wc = w[lo:hi]
        dc = cw_norm[lo:hi]
        # Weighted RMS initialization.
        sc = np.sqrt(
            np.sum(dc * wc * wc, axis=1) / np.maximum(np.sum(dc, axis=1), np.float32(1e-12))
        ).astype(np.float32)
        sc = np.where(sc > np.float32(1e-8), sc, np.float32(1.0))

        syms = np.zeros((bsz, TILE_LEN), dtype=np.uint8)
        u_path = np.zeros((bsz, TILE_LEN), dtype=np.float32)
        bp = np.empty((TILE_LEN, bsz, n_surv), dtype=np.uint8)
        batch_arange = np.arange(bsz, dtype=np.int32)

        for _ in range(n_iters):
            w_norm = wc / sc[:, None]

            # Pass 1: unconstrained forward pass to choose circular tail-biting state.
            costs = np.zeros((bsz, n_surv), dtype=np.float32)
            for t in range(TILE_LEN):
                diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
                branch = dc[:, t : t + 1, None] * (diff * diff)
                cand = costs[:, prev_table] + branch
                costs = np.min(cand, axis=2)
            start_s = np.argmin(costs, axis=1).astype(np.int32)

            # Pass 2: constrained start/end cycle recording exact backpointers.
            costs.fill(np.float32(1e30))
            costs[batch_arange, start_s] = np.float32(0.0)
            for t in range(TILE_LEN):
                diff = w_norm[:, t : t + 1, None] - sv_table[None, :, :]
                branch = dc[:, t : t + 1, None] * (diff * diff)
                cand = costs[:, prev_table] + branch
                best_d = np.argmin(cand, axis=2)
                bp[t] = best_d.astype(np.uint8)
                costs = np.take_along_axis(cand, best_d[:, :, None], axis=2).squeeze(2)

            # Circular traceback.
            cur_s = start_s.copy()
            for t in range(TILE_LEN - 1, -1, -1):
                d_t = bp[t, batch_arange, cur_s].astype(np.int32)
                q_t = (cur_s << bits) | d_t
                syms[:, t] = (q_t >> m_bits).astype(np.uint8)
                u_path[:, t] = state_vals[q_t]
                cur_s = q_t & surv_mask

            # Exact closed-form curvature-weighted tile scale update.
            num = np.sum(dc * wc * u_path, axis=1)
            den = np.sum(dc * u_path * u_path, axis=1)
            new_sc = np.where(
                den > np.float32(1e-12),
                num / np.maximum(den, np.float32(1e-12)),
                sc,
            ).astype(np.float32)
            sc = np.where(np.abs(new_sc) > np.float32(1e-8), new_sc, sc)

        packed_out[lo:hi] = _pack_cptc_symbols(syms, bits)
        scales_out[lo:hi] = sc

    return packed_out, scales_out


def schur_replay_block_scales(
    w_block: np.ndarray,
    u_block: np.ndarray,
    schur_block: np.ndarray,
    subspace_dim: int,
    fallback_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form Schur-complement block-Hessian optimal tile scales.

    Given rotated block weights W_g [n_blocks * tile_rows, B], unit-scale decoded
    codewords U_g [n_blocks * tile_rows, B], and block Schur complement S_gg [B, B],
    computes s* = tr(W_g S_gg U_g^T) / tr(U_g S_gg U_g^T) per 256-weight tile.
    """
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = w_block.shape[0] // tile_rows
    w64 = np.asarray(w_block, dtype=np.float64)
    u64 = np.asarray(u_block, dtype=np.float64)
    s64 = np.asarray(schur_block, dtype=np.float64)
    us = u64 @ s64
    num = (w64 * us).reshape(n_blocks, tile_rows, subspace_dim).sum(axis=(1, 2))
    den = (u64 * us).reshape(n_blocks, tile_rows, subspace_dim).sum(axis=(1, 2))
    fb = (
        np.ones((n_blocks,), dtype=np.float64)
        if fallback_scales is None
        else np.asarray(fallback_scales, dtype=np.float64)
    )
    opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), fb)
    return np.ascontiguousarray(opt, dtype=np.float32)


def _schur_replay_ldlq_quantize(
    w_rot: np.ndarray,
    hessian_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
    energy_ordering: bool = True,
    curvature_weight: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Schur Replay block-Hessian LDLQ avoiding full KxK triangular inversion.

    Factors H_rot + damp*I = L L^T once (no KxK inverse R^-1). For each block g
    from n_groups - 1 down to 0, the exact block Schur complement is S_gg = L_gg L_gg^T,
    accumulated L-space error is solved locally via a tiny B x B triangular solve
    on L_gg, tile scales are refined in closed form under S_gg, and residual error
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
        if curvature_weight:
            d_blk = np.maximum(np.diag(s_gg).astype(np.float32), np.float32(1e-12))
            col_w = np.tile(d_blk, tile_rows)
            p_g, s_g = diagonal_curvature_viterbi_encode(tiles_g, col_w, codec.codebook)
        else:
            p_g, s_g = codec.encode_tiles(tiles_g)

        dec_raw = codec.decode_tiles(p_g, s_g).reshape(n_blocks, tile_rows, subspace_dim)
        safe_s = np.where(np.abs(s_g) > np.float32(1e-12), s_g, np.float32(1.0))
        u_block = (dec_raw / safe_s[:, None, None]).reshape(n_blocks * tile_rows, subspace_dim)
        s_opt = schur_replay_block_scales(
            block, u_block, s_gg, subspace_dim, fallback_scales=s_g
        )
        s_final = np.where(np.abs(s_g) > np.float32(1e-12), s_opt, s_g).astype(np.float32)

        orig_g = int(perm[g])
        packed_grid[:, orig_g, :] = p_g
        scales_grid[:, orig_g] = s_final

        if g > 0:
            dec_g = (
                u_block.reshape(n_blocks, tile_rows, subspace_dim) * s_final[:, None, None]
            ).reshape(n_blocks * tile_rows, subspace_dim)
            err_g = block.astype(np.float64) - dec_g.astype(np.float64)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-resident Hessian-aware LDLQ error feedback + MAX Mojo GPU Viterbi."""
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
        else:
            h_work = h_rot
        perm_list = [int(x) for x in perm.tolist()]
    else:
        perm_list = list(range(n_groups))
        h_work = h_rot

    # Cholesky in FP64 for numerical stability, then FP32 triangular solve + feedback on GPU.
    try:
        h_f64 = h_work.to(device=dev, dtype=torch.float64)
        diag_mean = float(h_f64.diagonal().mean().item())
        if diag_mean <= 0.0:
            diag_mean = 1.0
        idx = torch.arange(padded_in, device=dev)
        h_f64[idx, idx] += damp * diag_mean
        try:
            l_mat = torch.linalg.cholesky(h_f64)
        except RuntimeError:
            h_f64[idx, idx] += 0.1 * diag_mean
            l_mat = torch.linalg.cholesky(h_f64)
        del h_f64
        r_mat = l_mat.T.to(dtype=torch.float32).contiguous()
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

    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = torch.empty((n_blocks, n_groups, bpt), dtype=torch.uint8, device=dev)
    scales_grid = torch.empty((n_blocks, n_groups), dtype=torch.float32, device=dev)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        block = w_work[:, c0:c1]
        tiles_g = block.contiguous().reshape(n_blocks, TILE_LEN)
        p_g, s_g = codec.encode_tiles_gpu(tiles_g)
        orig_g = perm_list[g]
        packed_grid[:, orig_g, :] = p_g
        scales_grid[:, orig_g] = s_g

        if g > 0:
            dec_g = codec.decode_tiles_gpu(p_g, s_g).reshape(n_blocks * tile_rows, subspace_dim)
            err_g = block - dec_g
            fb = -(r_inv[:c0, c0:c1] @ r_mat[c0:c1, c0:c1]).T
            w_work[:, :c0].addmm_(err_g, fb)

    del w_work, r_mat, r_inv
    return (
        packed_grid.reshape(n_blocks * n_groups, bpt).contiguous(),
        scales_grid.reshape(n_blocks * n_groups).contiguous(),
    )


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
        (
            os.environ.get("MATE_CPTC_IH4", "").strip() == "1"
            or os.environ.get("MATE_CPTC_POLY_ALU", "").strip() == "1"
        )
        if poly_alu is None
        else bool(poly_alu)
    )
    rng = np.random.default_rng(seed)
    signs_in = rng.choice(np.array([-1, 1], dtype=np.int8), size=padded_in)
    codec = _get_cached_cptc_codec(
        bits=bits, trellis_depth=trellis_depth, beam_width=beam_width, poly_alu=use_poly
    )

    use_rotated_hess_metric = (hessian is not None) and (bool(schur_replay) or bool(curvature_weight))
    if codec.can_use_gpu_op() and not use_rotated_hess_metric:
        try:
            dev = weight.device if weight.is_cuda else torch.device("cuda")
            signs_t = torch.from_numpy(signs_in).to(device=dev, dtype=torch.float32)

            if mode == "ldlq" and hessian is not None:
                w_t = weight.detach().to(device=dev, dtype=torch.float32)
                if padded_in > in_features:
                    w_t = torch.cat(
                        [w_t, torch.zeros((out_features, padded_in - in_features), dtype=torch.float32, device=dev)],
                        dim=1,
                    )
                w_rot_t = _signed_fwht_torch(w_t, signs_t, b, inverse=False)
                del w_t
                h_t = hessian.detach().to(device=dev, dtype=torch.float32)
                if padded_in > in_features:
                    h_pad = torch.eye(padded_in, dtype=torch.float32, device=dev)
                    h_pad[:in_features, :in_features] = h_t
                    h_t = h_pad
                h_rot_t = _signed_fwht_torch(h_t, signs_t, b, inverse=False)
                del h_t
                h_rot_t = _signed_fwht_torch(h_rot_t.T.contiguous(), signs_t, b, inverse=False).T.contiguous()
                packed_t, scales_t = _ldlq_group_quantize_gpu(
                    w_rot_t,
                    h_rot_t,
                    codec,
                    b,
                    damp=damp,
                    energy_ordering=energy_ordering,
                )
                del h_rot_t, w_rot_t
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
                    if padded_in > in_features:
                        w_t = torch.cat(
                            [w_t, torch.zeros((out_features, padded_in - in_features), dtype=torch.float32, device=dev)],
                            dim=1,
                        )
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
                        if padded_in > in_features:
                            w_c = torch.cat(
                                [w_c, torch.zeros((c_rows, padded_in - in_features), dtype=torch.float32, device=dev)],
                                dim=1,
                            )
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
                signs_in=torch.from_numpy(signs_in.copy()),
                role=role,
                subspace_dim=b,
            )
        except RuntimeError:
            torch.cuda.empty_cache()

    w_np = weight.detach().cpu().to(torch.float32).numpy()
    if padded_in > in_features:
        w_np = np.pad(w_np, ((0, 0), (0, padded_in - in_features)), mode="constant")
    w_rot = _signed_fwht_np(w_np, signs_in, b, inverse=False)

    if mode == "ldlq" and hessian is not None:
        h_np = hessian.detach().cpu().to(torch.float32).numpy()
        if padded_in > in_features:
            h_pad = np.eye(padded_in, dtype=np.float32)
            h_pad[:in_features, :in_features] = h_np
            h_np = h_pad
        h_rot = _signed_fwht_np(h_np, signs_in, b, inverse=False)
        h_rot = _signed_fwht_np(h_rot.T, signs_in, b, inverse=False).T
        if schur_replay or curvature_weight:
            packed_2d, scales_1d = _schur_replay_ldlq_quantize(
                w_rot,
                h_rot,
                codec,
                b,
                damp=damp,
                energy_ordering=energy_ordering,
                curvature_weight=bool(curvature_weight),
            )
        else:
            packed_2d, scales_1d = _ldlq_group_quantize(
                w_rot,
                h_rot,
                codec,
                b,
                damp=damp,
                energy_ordering=energy_ordering,
            )
    elif curvature_weight and hessian is not None:
        h_np = hessian.detach().cpu().to(torch.float32).numpy()
        if padded_in > in_features:
            h_pad = np.eye(padded_in, dtype=np.float32)
            h_pad[:in_features, :in_features] = h_np
            h_np = h_pad
        h_rot = _signed_fwht_np(h_np, signs_in, b, inverse=False)
        h_rot = _signed_fwht_np(h_rot.T, signs_in, b, inverse=False).T
        tiles, n_blocks, n_groups = _pack_to_tiles(w_rot, b)
        tile_rows = TILE_LEN // b
        diag_rot = np.maximum(np.diag(h_rot).astype(np.float32), np.float32(1e-12))
        grp_w = np.tile(diag_rot.reshape(n_groups, b), (1, tile_rows))
        tile_w = np.broadcast_to(grp_w[None, :, :], (n_blocks, n_groups, TILE_LEN)).reshape(
            n_blocks * n_groups, TILE_LEN
        )
        packed_2d, scales_1d = diagonal_curvature_viterbi_encode(tiles, tile_w, codec.codebook)
    else:
        tiles, _, _ = _pack_to_tiles(w_rot, b)
        packed_2d, scales_1d = codec.encode_tiles(tiles)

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
        signs_in=torch.from_numpy(signs_in.copy()),
        role=role,
        subspace_dim=b,
    )


def dequantize_matrix(qm: QuantizedMatrix) -> torch.Tensor:
    """Reconstruct dense FP32 weight matrix (for quality evaluation and unit tests)."""
    n_tiles = qm.tile_scales.numel()
    bpt = (TILE_LEN * qm.bits) // 8
    packed = np.ascontiguousarray(qm.packed.cpu().numpy().reshape(n_tiles, bpt), dtype=np.uint8)
    scales = np.ascontiguousarray(qm.tile_scales.cpu().numpy(), dtype=np.float32)
    lut = np.ascontiguousarray(qm.lut_f32.cpu().numpy(), dtype=np.float32)

    if is_ih4_dp4a_lut(lut):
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
    return torch.from_numpy(w_rec[:, : qm.in_features].copy())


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
) -> tuple[dict[str, QuantizedMatrix], dict[str, torch.Tensor], dict[str, object]]:
    """Load a CPTC-TQIR Safetensors checkpoint back into QuantizedMatrix objects."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
    tensors = load_file(str(path), device="cpu")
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

