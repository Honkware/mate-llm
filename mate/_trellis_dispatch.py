"""Unified CPTC-TQIR trellis linear kernel dispatch across CUDA, MAX, Mojo CPU, and PyTorch."""
from __future__ import annotations

import os

import numpy as np
import torch

from . import cuda_ext
from ._bridge import as_f32_contiguous, get_lib, get_max_gpu_ops, np_ptr
from ._hadamard import _fwht_torch_subspace

_TILE_LEN = 256
_DEFAULT_SUBSPACE_DIM = 128


def _parse_dp4a_bits(raw: str) -> frozenset[int]:
    val = raw.strip().lower()
    if val in ("1", "all"):
        return frozenset((2, 3, 4, 5, 6))
    if val == "234":
        return frozenset((2, 3, 4))
    if val == "23":
        return frozenset((2, 3))
    if val == "2":
        return frozenset((2,))
    if "," in val:
        parsed = []
        for tok in val.split(","):
            tok = tok.strip()
            if tok.isdigit():
                b = int(tok)
                if 2 <= b <= 6:
                    parsed.append(b)
        return frozenset(parsed)
    if val.isdigit():
        b = int(val)
        if 2 <= b <= 6:
            return frozenset((b,))
    return frozenset()


_USE_GEMV_V1: bool = os.environ.get("MATE_USE_GEMV_V1", "").strip() == "1"
_USE_GEMV_V2: bool = os.environ.get("MATE_USE_GEMV_V2", "").strip() == "1"
_USE_TC_V3: bool = os.environ.get("MATE_USE_TC_V3", "").strip() == "1"
_USE_NVFP4_SM120A: bool = os.environ.get("MATE_USE_NVFP4_SM120A", "").strip() == "1"
_DETERMINISTIC_GEMM: bool = os.environ.get("MATE_DETERMINISTIC", "").strip() == "1"
_DP4A_BITS: frozenset[int] = _parse_dp4a_bits(os.environ.get("MATE_GEMV_DP4A", "1"))

_GEMV_CFG_CACHE: dict[tuple[int, int, int, int, int, int, int, str], torch.Tensor] = {}
_DECODE_SCRATCH: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PREFILL_CHUNK_TILES = 32768
_STATE_VALS_CACHE: dict[tuple[int, int, int, int, int, str], torch.Tensor] = {}


def quantize_rotated_group_i8(
    x_rot2d: torch.Tensor,
    subspace_dim: int = _DEFAULT_SUBSPACE_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group symmetric INT8 quantization of [M, padded_in] FWHT-rotated activations."""
    if (
        type(x_rot2d) is torch.Tensor
        and x_rot2d.is_cuda
        and subspace_dim in (64, 128)
        and x_rot2d.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and cuda_ext._ops_gemv.has_quantize_rotated_i8()
    ):
        return cuda_ext._ops_gemv.quantize_rotated_i8(x_rot2d, subspace_dim=subspace_dim)
    batch_m, padded_in = int(x_rot2d.shape[0]), int(x_rot2d.shape[1])
    n_groups = padded_in // subspace_dim
    xg = x_rot2d.reshape(batch_m, n_groups, subspace_dim)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(amax > 1e-8, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv_scales = torch.where(amax > 1e-8, 127.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    xq = torch.round(xg * inv_scales).clamp(-127.0, 127.0).to(torch.int8)
    return xq.reshape(batch_m, padded_in).contiguous(), scales.squeeze(-1).to(torch.float32).contiguous()


def _get_gemv_cfg(
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    device: torch.device,
) -> torch.Tensor:
    key = (bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim, str(device))
    cfg = _GEMV_CFG_CACHE.get(key)
    if cfg is None:
        cfg = torch.tensor(
            [bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim],
            dtype=torch.int32,
            device=device,
        )
        _GEMV_CFG_CACHE[key] = cfg
    return cfg


def _gpu_tile_decode_chunk(
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    row_start: int,
    row_end: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = _DEFAULT_SUBSPACE_DIM,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    """On-device CPTC chunk decoder for non-CPU fallback without full-matrix materialization."""
    device = packed.device
    tile_rows = _TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    p_start = row_start // tile_rows
    p_end = (row_end + tile_rows - 1) // tile_rows
    n_blocks = p_end - p_start
    bpt = (_TILE_LEN * bits) // 8
    m_bits = trellis_depth - bits
    total_bits = _TILE_LEN * bits
    mask = (1 << trellis_depth) - 1

    t_lo = p_start * n_groups
    t_hi = p_end * n_groups
    chunk_bytes = packed[t_lo * bpt : t_hi * bpt].reshape(-1, bpt).to(torch.int64)
    scales = tile_scales[t_lo:t_hi].to(torch.float32).unsqueeze(-1)

    ext = torch.cat([chunk_bytes, chunk_bytes[:, :3]], dim=1)
    bit_starts = ((torch.arange(_TILE_LEN, device=device, dtype=torch.int64) * bits - m_bits) % total_bits)
    byte_idx = bit_starts >> 3
    bit_off = bit_starts & 7

    w0 = ext[:, byte_idx]
    w1 = ext[:, byte_idx + 1]
    w2 = ext[:, byte_idx + 2]
    q = (((w0 | (w1 << 8) | (w2 << 16)) >> bit_off) & mask)

    is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else poly_alu
    if is_poly:
        mult = ((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        vals = (s.to(torch.float32) - 510.0) * (lut_f32[0] * scales)
    else:
        x0 = ((q * a0) & 0xFFFF) >> 10
        x1 = ((q * a1) & 0xFFFF) >> 10
        idx = x0 + x1
        pos = idx >= 64
        fold = torch.where(pos, 126 - idx, idx)
        vals = lut_f32[fold]
        vals = torch.where(pos, -vals, vals) * scales

    mat = (
        vals.reshape(n_blocks, n_groups, tile_rows, subspace_dim)
        .permute(0, 2, 1, 3)
        .reshape(n_blocks * tile_rows, padded_in)
    )
    local_start = row_start - p_start * tile_rows
    return mat[local_start : local_start + (row_end - row_start)]


def _gpu_fallback_fwd(
    x_in: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    signs_in: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = _DEFAULT_SUBSPACE_DIM,
    row_chunk: int = 64,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    x_rot = _fwht_torch_subspace(x_in, signs_in, subspace_dim, inverse=False)
    y = torch.empty((x_in.shape[0], out_features), dtype=torch.float32, device=x_in.device)
    is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else poly_alu
    for r0 in range(0, out_features, row_chunk):
        r1 = min(out_features, r0 + row_chunk)
        w_chunk = _gpu_tile_decode_chunk(
            packed,
            tile_scales,
            lut_f32,
            r0,
            r1,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
            poly_alu=is_poly,
        )
        y[:, r0:r1] = x_rot @ w_chunk.T
    return y


def _gpu_fallback_bwd_dx(
    dy: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    signs_in: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = _DEFAULT_SUBSPACE_DIM,
    row_chunk: int = 64,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    dx_rot = torch.zeros((dy.shape[0], padded_in), dtype=torch.float32, device=dy.device)
    is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else poly_alu
    for r0 in range(0, out_features, row_chunk):
        r1 = min(out_features, r0 + row_chunk)
        w_chunk = _gpu_tile_decode_chunk(
            packed,
            tile_scales,
            lut_f32,
            r0,
            r1,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
            poly_alu=is_poly,
        )
        dx_rot.addmm_(dy[:, r0:r1], w_chunk)
    return _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)


def _get_decode_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    bufs = _DECODE_SCRATCH.get(key)
    if bufs is None:
        p_buf = torch.zeros((_PREFILL_CHUNK_TILES * 128,), dtype=torch.uint8, device=device)
        s_buf = torch.zeros((_PREFILL_CHUNK_TILES,), dtype=torch.float32, device=device)
        o_buf = torch.empty((_PREFILL_CHUNK_TILES, _TILE_LEN), dtype=torch.float32, device=device)
        bufs = (p_buf, s_buf, o_buf)
        _DECODE_SCRATCH[key] = bufs
    return bufs


def _build_state_vals_1024(
    lut_f32: torch.Tensor,
    trellis_depth: int,
    a0: int,
    a1: int,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    device = lut_f32.device
    key = (
        int(lut_f32.data_ptr()),
        int(lut_f32._version),
        trellis_depth,
        a0,
        a1,
        str(device),
    )
    cached = _STATE_VALS_CACHE.get(key)
    if cached is not None:
        return cached
    n_states = 1 << trellis_depth
    q = torch.arange(n_states, device=device, dtype=torch.int64)
    is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else poly_alu
    if is_poly:
        mult = ((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        vals = ((s.to(torch.float32) - 510.0) * lut_f32[0]).to(torch.float32)
    else:
        x0 = ((q * a0) & 0xFFFF) >> 10
        x1 = ((q * a1) & 0xFFFF) >> 10
        idx = x0 + x1
        is_neg = idx >= 64
        lut_idx = torch.where(is_neg, 126 - idx, idx)
        vals = lut_f32[lut_idx]
        vals = torch.where(is_neg, -vals, vals).to(torch.float32)
    sv_len = max(1024, n_states)
    sv = torch.zeros((sv_len,), dtype=torch.float32, device=device)
    sv[:n_states] = vals
    if len(_STATE_VALS_CACHE) > 2048:
        _STATE_VALS_CACHE.clear()
    _STATE_VALS_CACHE[key] = sv
    return sv


def _gpu_cuda_prefill_fwd(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    """Chunked native CUDA tile decode + cuBLAS GEMM for large-batch prefill/eval."""
    device = x_rot.device
    tile_rows = _TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (_TILE_LEN * bits) // 8
    chunk_blocks = max(1, _PREFILL_CHUNK_TILES // n_groups)

    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1, poly_alu=poly_alu)
    y = torch.empty((x_rot.shape[0], out_features), dtype=torch.float32, device=device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        dec = cuda_ext.cptc_decode_tiles(
            packed[t_lo * bpt : t_hi * bpt],
            tile_scales[t_lo:t_hi],
            sv,
            bits,
            trellis_depth,
        )
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            dec.view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        y[:, r0:r1] = x_rot @ w_chunk.T
    return y


def _gpu_max_prefill_fwd(
    max_ops,
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    """Chunked GPU Mojo tile decode (4 MB temp) + cuBLAS GEMM for large-batch prefill/eval."""
    device = x_rot.device
    tile_rows = _TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (_TILE_LEN * bits) // 8
    chunk_blocks = max(1, _PREFILL_CHUNK_TILES // n_groups)

    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1, poly_alu=poly_alu)
    p_buf, s_buf, o_buf = _get_decode_scratch(device)
    y = torch.empty((x_rot.shape[0], out_features), dtype=torch.float32, device=device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
        s_buf[:n_tiles].copy_(tile_scales[t_lo:t_hi])
        cfg = torch.tensor([bits, trellis_depth, a0, a1, n_tiles], dtype=torch.int32, device=device)
        max_ops.mate_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            o_buf[:n_tiles]
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        y[:, r0:r1] = x_rot @ w_chunk.T
    return y


def _gpu_max_prefill_bwd_dx(
    max_ops,
    dy2d: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    """Chunked GPU Mojo tile decode (4 MB temp) + cuBLAS GEMM for large-batch dX backward."""
    device = dy2d.device
    tile_rows = _TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (_TILE_LEN * bits) // 8
    chunk_blocks = max(1, _PREFILL_CHUNK_TILES // n_groups)

    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1, poly_alu=poly_alu)
    p_buf, s_buf, o_buf = _get_decode_scratch(device)
    dx_rot = torch.zeros((dy2d.shape[0], padded_in), dtype=torch.float32, device=device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
        s_buf[:n_tiles].copy_(tile_scales[t_lo:t_hi])
        cfg = torch.tensor([bits, trellis_depth, a0, a1, n_tiles], dtype=torch.int32, device=device)
        max_ops.mate_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            o_buf[:n_tiles]
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        dx_rot.addmm_(dy2d[:, r0:r1], w_chunk)
    return dx_rot


def _cpu_rotated_matmul_tensors(
    x_rot2d: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    *,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    row_chunk: int = 64,
    poly_alu: bool | None = None,
) -> torch.Tensor:
    """Chunked CPU rotated-space matmul via Mojo tile decode without redundant FWHT."""
    batch_m = int(x_rot2d.shape[0])
    is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else bool(poly_alu)
    try:
        lib = get_lib()
    except (FileNotFoundError, OSError, RuntimeError):
        lib = None
    if is_poly or lib is None:
        y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)
        for r0 in range(0, out_features, row_chunk):
            r1 = min(out_features, r0 + row_chunk)
            w_chunk = _gpu_tile_decode_chunk(
                packed,
                tile_scales,
                lut_f32,
                r0,
                r1,
                padded_in,
                bits,
                trellis_depth,
                a0,
                a1,
                subspace_dim,
                poly_alu=is_poly,
            )
            y[:, r0:r1] = x_rot2d @ w_chunk.T
        return y

    tile_rows = _TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (_TILE_LEN * bits) // 8
    chunk_blocks = max(1, (row_chunk + tile_rows - 1) // tile_rows)

    packed_np = np.ascontiguousarray(packed.detach().cpu().numpy(), dtype=np.uint8)
    scales_np = np.ascontiguousarray(tile_scales.detach().cpu().numpy(), dtype=np.float32)
    lut_np = np.ascontiguousarray(lut_f32.detach().cpu().numpy(), dtype=np.float32)
    lut_ptr = np_ptr(lut_np)

    max_tiles = min(total_blocks, chunk_blocks) * n_groups
    dec_buf = np.empty((max_tiles, _TILE_LEN), dtype=np.float32)
    y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_slice = np.ascontiguousarray(packed_np[t_lo * bpt : t_hi * bpt])
        s_slice = np.ascontiguousarray(scales_np[t_lo:t_hi])
        dec_view = dec_buf[:n_tiles]
        lib.mate_cptc_decode_tiles_f32(
            np_ptr(p_slice),
            np_ptr(s_slice),
            lut_ptr,
            np_ptr(dec_view),
            n_tiles,
            _TILE_LEN,
            bits,
            trellis_depth,
            a0,
            a1,
        )
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            torch.from_numpy(dec_view)
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        y[:, r0:r1] = x_rot2d @ w_chunk.T
    return y


def trellis_linear_rotated_fwd(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    *,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = _DEFAULT_SUBSPACE_DIM,
    bias: torch.Tensor | None = None,
    op_cfg: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    poly_alu: bool | None = None,
    allow_fast_cuda_gemv: bool = True,
    force_v1_cuda_gemv: bool = False,
    row_chunk: int = 64,
    use_nvfp4_sm120a: bool | None = None,
    deterministic: bool | None = None,
) -> torch.Tensor:
    """Unified 4-way rotated-space CPTC-TQIR forward dispatch.

    Routes across:
      1. CUDA C++ extension (v3/DP4A for M=1, T2TC IMMA/NVFP4 GEMM for all M >= 2,
         or v1 FP32 grad path).
      2. MAX CustomOpLibrary GPU kernels (prefill tile decode, GEMV M1, generic linear).
      3. Mojo C-ABI libmate.so chunked tile decode on CPU.
      4. PyTorch on-device chunked fallback for arbitrary devices or IH4 poly-ALU weights.
    """
    if x_rot.shape[-1] != padded_in:
        raise ValueError(f"expected x_rot last dim {padded_in}, got {x_rot.shape[-1]}")

    orig_shape = x_rot.shape
    target_dtype = x_rot.dtype if out_dtype is None else out_dtype
    if x_rot.ndim == 2 and x_rot.dtype == torch.float32 and x_rot.is_contiguous():
        x_rot2d = x_rot
    else:
        x_rot2d = as_f32_contiguous(x_rot.reshape(-1, padded_in))
    batch_m = int(x_rot2d.shape[0])

    if x_rot2d.device.type != "cpu":
        if (
            x_rot2d.device.type == "cuda"
            and 8 <= trellis_depth <= 16
            and 1 <= bits <= 6
            and subspace_dim in (64, 128)
            and cuda_ext.is_available()
        ):
            if force_v1_cuda_gemv and batch_m < 16:
                y = cuda_ext.trellis_gemv(
                    x_rot2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                    out_dtype=target_dtype,
                )
                out = y.reshape(*orig_shape[:-1], out_features)
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out

            if allow_fast_cuda_gemv and (not torch.is_grad_enabled() or not x_rot.requires_grad):
                if _USE_GEMV_V1 and batch_m <= 16:
                    y = cuda_ext.trellis_gemv(
                        x_rot2d,
                        packed,
                        tile_scales,
                        lut_f32,
                        out_features,
                        padded_in,
                        bits,
                        trellis_depth,
                        a0,
                        a1,
                        subspace_dim,
                        out_dtype=target_dtype,
                    )
                elif _USE_GEMV_V2 and batch_m <= 16:
                    gemv_fn = (
                        cuda_ext.trellis_gemv_v2 if batch_m == 1 else cuda_ext.trellis_gemv_tc
                    )
                    y = gemv_fn(
                        x_rot2d,
                        packed,
                        tile_scales,
                        lut_f32,
                        out_features,
                        padded_in,
                        bits,
                        trellis_depth,
                        a0,
                        a1,
                        subspace_dim,
                        out_dtype=target_dtype,
                    )
                elif batch_m == 1:
                    use_dp4a = (
                        target_dtype in (torch.bfloat16, torch.float16)
                        and trellis_depth <= 10
                        and bits in _DP4A_BITS
                    )
                    if use_dp4a:
                        y = cuda_ext.trellis_gemv_v3_i8(
                            x_rot2d,
                            packed,
                            tile_scales,
                            lut_f32,
                            out_features,
                            padded_in,
                            bits,
                            trellis_depth,
                            a0,
                            a1,
                            subspace_dim,
                            out_dtype=target_dtype,
                        )
                    else:
                        if poly_alu is not None:
                            is_poly_cuda = bool(poly_alu)
                        elif torch.cuda.is_current_stream_capturing():
                            is_poly_cuda = False
                        else:
                            is_poly_cuda = bool((lut_f32[0] > 0.0).item())
                        y = cuda_ext.trellis_gemv_v3(
                            x_rot2d,
                            packed,
                            tile_scales,
                            lut_f32,
                            out_features,
                            padded_in,
                            bits,
                            trellis_depth,
                            a0,
                            a1,
                            subspace_dim,
                            out_dtype=target_dtype,
                            poly_alu=is_poly_cuda,
                        )
                elif _USE_TC_V3 and batch_m <= 16:
                    y = cuda_ext.trellis_gemv_tc_v3(
                        x_rot2d,
                        packed,
                        tile_scales,
                        lut_f32,
                        out_features,
                        padded_in,
                        bits,
                        trellis_depth,
                        a0,
                        a1,
                        subspace_dim,
                        out_dtype=target_dtype,
                    )
                else:
                    x_i8, x_sc = quantize_rotated_group_i8(x_rot2d, subspace_dim=subspace_dim)
                    t2tc_fn = getattr(
                        cuda_ext, "trellis_gemm_t2tc", cuda_ext._ops_gemv.trellis_gemm_t2tc
                    )
                    eff_nvfp4 = (
                        _USE_NVFP4_SM120A if use_nvfp4_sm120a is None else bool(use_nvfp4_sm120a)
                    )
                    eff_det = (
                        _DETERMINISTIC_GEMM if deterministic is None else bool(deterministic)
                    )
                    y = t2tc_fn(
                        x_i8,
                        x_sc,
                        packed,
                        tile_scales,
                        lut_f32,
                        out_features,
                        padded_in,
                        bits,
                        trellis_depth,
                        a0,
                        a1,
                        subspace_dim=subspace_dim,
                        out_dtype=target_dtype,
                        use_nvfp4_sm120a=eff_nvfp4,
                        deterministic=eff_det,
                    )
                out = y.reshape(*orig_shape[:-1], out_features)
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out

            if batch_m >= 16:
                y = _gpu_cuda_prefill_fwd(
                    x_rot2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                    poly_alu=poly_alu,
                )
                out = y.reshape(*orig_shape[:-1], out_features).to(target_dtype)
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out

        max_ops = get_max_gpu_ops()
        if (
            max_ops is not None
            and batch_m >= 16
            and trellis_depth <= 10
            and subspace_dim in (64, 128)
            and (padded_in // subspace_dim) <= _PREFILL_CHUNK_TILES
            and hasattr(max_ops, "mate_cptc_decode_tiles")
        ):
            y = _gpu_max_prefill_fwd(
                max_ops,
                x_rot2d,
                packed,
                tile_scales,
                lut_f32,
                out_features,
                padded_in,
                bits,
                trellis_depth,
                a0,
                a1,
                subspace_dim,
                poly_alu=poly_alu,
            )
        elif (
            max_ops is not None
            and trellis_depth <= 10
            and subspace_dim in (64, 128)
            and hasattr(max_ops, "mate_trellis_gemv_m1")
        ):
            y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)
            sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1, poly_alu=poly_alu)
            gemv_cfg = _get_gemv_cfg(
                bits,
                trellis_depth,
                a0,
                a1,
                out_features,
                padded_in,
                subspace_dim,
                x_rot2d.device,
            )
            max_ops.mate_trellis_gemv_m1(y, x_rot2d, packed, tile_scales, sv, gemv_cfg)
        elif (
            max_ops is not None
            and hasattr(max_ops, "mate_trellis_linear_fwd")
            and subspace_dim in (64, 128)
        ):
            y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)
            eff_op_cfg = (
                op_cfg
                if op_cfg is not None
                else torch.tensor(
                    [bits, trellis_depth, a0, a1], dtype=torch.int32, device=x_rot2d.device
                )
            )
            max_ops.mate_trellis_linear_fwd[{"subspace_dim": subspace_dim}](
                y,
                x_rot2d,
                packed,
                tile_scales,
                lut_f32,
                eff_op_cfg,
            )
        else:
            y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)
            is_poly = bool((lut_f32[0] > 0.0).item()) if poly_alu is None else bool(poly_alu)
            for r0 in range(0, out_features, row_chunk):
                r1 = min(out_features, r0 + row_chunk)
                w_chunk = _gpu_tile_decode_chunk(
                    packed,
                    tile_scales,
                    lut_f32,
                    r0,
                    r1,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                    poly_alu=is_poly,
                )
                y[:, r0:r1] = x_rot2d @ w_chunk.T
    else:
        y = _cpu_rotated_matmul_tensors(
            x_rot2d,
            packed,
            tile_scales,
            lut_f32,
            out_features=out_features,
            padded_in=padded_in,
            bits=bits,
            trellis_depth=trellis_depth,
            a0=a0,
            a1=a1,
            subspace_dim=subspace_dim,
            row_chunk=row_chunk,
            poly_alu=poly_alu,
        )

    out = y.reshape(*orig_shape[:-1], out_features).to(target_dtype)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
