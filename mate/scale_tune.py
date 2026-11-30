"""Post-quantization trellis scale and codebook KL-divergence distillation.

Tunes per-tile scales (and optionally the 64-entry symmetric CPTC codebook LUT)
by minimizing forward KL divergence against cached FP16 reference log-probs,
while keeping 2-4 bit packed trellis codes completely frozen (zero extra
checkpoint bytes). Supports assistant-masked KL distillation for agentic
calibration traces, DoubleHadamardTrellisLinear layers, and chunked
zero-materialization forward/backward on both CPU and CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._bridge import as_f32_contiguous, get_lib, get_max_gpu_ops
from ._hadamard import _fwht_torch_subspace
from ._hf_utils import _infer_model_device
from ._policy import _set_submodule
from ._trellis_dispatch import (
    _PREFILL_CHUNK_TILES,
    _build_state_vals_1024,
    _get_decode_scratch,
)
from .cptc import HALF_TABLE_LEN, encode_e2m5_unsigned
from .double_hadamard import DoubleHadamardTrellisLinear, signed_fwht
from .linear import TrellisLinear
from .quantize import TILE_LEN

__all__ = [
    "DEFAULT_OVERTHINKING_MARKERS",
    "ScaleTuneReport",
    "ScaleTunableTrellisLinear",
    "apply_overthinking_penalty",
    "build_overthinking_logit_bias",
    "cache_reference_logits",
    "mix_calibration_batches",
    "tune_quantized_scales",
]

_CPU_CHUNK_TILES = 4096
_GPU_CHUNK_TILES = min(_PREFILL_CHUNK_TILES, 16384)
_BIT_LAYOUT_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_bit_layout(
    bits: int, trellis_depth: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (byte_idx, bit_off) tensors for 256-element CPTC tile unpacking."""
    key = (bits, trellis_depth, str(device))
    cached = _BIT_LAYOUT_CACHE.get(key)
    if cached is None:
        m_bits = trellis_depth - bits
        total_bits = TILE_LEN * bits
        bit_starts = (
            torch.arange(TILE_LEN, device=device, dtype=torch.int64) * bits - m_bits
        ) % total_bits
        byte_idx = bit_starts >> 3
        bit_off = bit_starts & 7
        cached = (byte_idx, bit_off)
        _BIT_LAYOUT_CACHE[key] = cached
    return cached


def _signed_fwht_f32(
    x: torch.Tensor, signs: torch.Tensor, subspace_dim: int, inverse: bool
) -> torch.Tensor:
    """Apply signed subspace FWHT along last dimension on CPU (Mojo) or GPU (PyTorch)."""
    if x.device.type == "cpu":
        orig_shape = x.shape
        cols = orig_shape[-1]
        x2d = as_f32_contiguous(x.reshape(-1, cols))
        sg = signs.to(device="cpu", dtype=torch.int8).contiguous()
        dst = torch.empty_like(x2d)
        lib = get_lib()
        lib.mate_signed_fwht_rows(
            x2d.data_ptr(),
            sg.data_ptr(),
            dst.data_ptr(),
            x2d.shape[0],
            cols,
            subspace_dim,
            1 if inverse else 0,
        )
        return dst.reshape(orig_shape)
    return _fwht_torch_subspace(x, signs, subspace_dim, inverse=inverse).contiguous()


def _can_use_max_decode(
    max_ops: object | None,
    bits: int,
    trellis_depth: int,
    subspace_dim: int,
    n_groups: int,
) -> bool:
    return (
        max_ops is not None
        and bits <= 4
        and trellis_depth <= 10
        and subspace_dim in (64, 128)
        and n_groups <= _GPU_CHUNK_TILES
        and hasattr(max_ops, "mate_cptc_decode_tiles")
    )


def _can_use_cuda_ext_decode(bits: int, trellis_depth: int, subspace_dim: int) -> bool:
    return (
        cuda_ext.is_available()
        and 1 <= bits <= 6
        and bits <= trellis_depth <= 12
        and subspace_dim in (64, 128)
    )


def _build_state_vals_cuda(
    lut_f32: torch.Tensor,
    trellis_depth: int,
    a0: int,
    a1: int,
    is_ih4: bool,
) -> torch.Tensor:
    """Build [2^trellis_depth] FP32 state-value table on CUDA for cuda_ext.cptc_decode_tiles."""
    n_states = 1 << trellis_depth
    q = torch.arange(n_states, device=lut_f32.device, dtype=torch.int64)
    if is_ih4:
        inv_scale = float(lut_f32.reshape(-1)[0].item())
        mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        return ((s.to(torch.float32) - 510.0) * inv_scale).contiguous()
    if trellis_depth <= 10:
        return _build_state_vals_1024(lut_f32, trellis_depth, a0, a1)
    y = ((q * int(a0)) & 0xFFFFFFFF)
    y = ((y ^ (y >> 16)) * int(a1)) & 0xFFFFFFFF
    idx = (y >> 25) & 0x7F
    pos = idx >= HALF_TABLE_LEN
    fold = torch.where(pos, 127 - idx, idx).to(torch.long)
    vals = lut_f32[fold]
    return torch.where(pos, -vals, vals).to(torch.float32).contiguous()


def _is_ih4_lut_tensor(lut_f32: torch.Tensor) -> bool:
    """Return True when lut_f32 carries the positive IH4-DP4A sentinel at index 0."""
    return lut_f32.numel() == HALF_TABLE_LEN and float(lut_f32.reshape(-1)[0].item()) > 0.0


def _decode_tile_states_torch(
    packed: torch.Tensor,
    t_lo: int,
    t_hi: int,
    bits: int,
    trellis_depth: int,
) -> torch.Tensor:
    """Unpack trellis state indices q of shape [n_tiles, 256] in [0, 2^trellis_depth - 1]."""
    bpt = (TILE_LEN * bits) // 8
    mask = (1 << trellis_depth) - 1
    chunk_bytes = packed[t_lo * bpt : t_hi * bpt].reshape(-1, bpt).to(torch.int64)
    ext = torch.cat([chunk_bytes, chunk_bytes[:, :3]], dim=1)
    byte_idx, bit_off = _get_bit_layout(bits, trellis_depth, packed.device)

    w0 = ext[:, byte_idx]
    w1 = ext[:, byte_idx + 1]
    w2 = ext[:, byte_idx + 2]
    return ((w0 | (w1 << 8) | (w2 << 16)) >> bit_off) & mask


def _decode_tile_indices_torch(
    packed: torch.Tensor,
    t_lo: int,
    t_hi: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode CPTC folded LUT indices [n_tiles, 256] in [0, 63] and sign mask (idx >= 64)."""
    q = _decode_tile_states_torch(packed, t_lo, t_hi, bits, trellis_depth)
    x0 = ((q * a0) & 0xFFFF) >> 10
    x1 = ((q * a1) & 0xFFFF) >> 10
    idx = x0 + x1
    pos = idx >= HALF_TABLE_LEN
    fold = torch.where(pos, (2 * HALF_TABLE_LEN - 2) - idx, idx)
    return fold, pos


def _decode_ih4_unit_tiles_torch(
    packed: torch.Tensor,
    t_lo: int,
    t_hi: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    inv_scale: float,
) -> torch.Tensor:
    """Decode unit-scale IH4-DP4A pure-ALU codebook tiles [n_tiles, 256] in float32."""
    q = _decode_tile_states_torch(packed, t_lo, t_hi, bits, trellis_depth)
    mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
    h = (q * mult) & 0xFFFFFFFF
    s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
    return (s.to(torch.float32) - 510.0) * float(inv_scale)


def _decode_unit_tiles_torch(
    packed: torch.Tensor,
    t_lo: int,
    t_hi: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    lut_f32: torch.Tensor,
    is_ih4: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Decode unit-scale tiles [n_tiles, 256] for either IH4-DP4A or symmetric LUT64."""
    if is_ih4:
        inv_scale = float(lut_f32.reshape(-1)[0].item())
        w_unit = _decode_ih4_unit_tiles_torch(
            packed, t_lo, t_hi, bits, trellis_depth, a0, a1, inv_scale
        )
        return w_unit, None, None
    fold, pos = _decode_tile_indices_torch(
        packed, t_lo, t_hi, bits, trellis_depth, a0, a1
    )
    vals = lut_f32[fold]
    return torch.where(pos, -vals, vals), fold, pos


def _decode_tiles_cpu(
    packed: torch.Tensor,
    scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_buf: torch.Tensor,
    t_lo: int,
    t_hi: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> torch.Tensor:
    """Decode tiles [t_lo, t_hi) into out_buf[:n_tiles] using libmate.so on CPU."""
    n_tiles = t_hi - t_lo
    bpt = (TILE_LEN * bits) // 8
    p_slice = packed[t_lo * bpt : t_hi * bpt].contiguous()
    s_slice = scales.contiguous()
    l_buf = as_f32_contiguous(lut_f32)
    out = out_buf[:n_tiles]
    lib = get_lib()
    lib.mate_cptc_decode_tiles_f32(
        p_slice.data_ptr(),
        s_slice.data_ptr(),
        l_buf.data_ptr(),
        out.data_ptr(),
        n_tiles,
        TILE_LEN,
        bits,
        trellis_depth,
        a0,
        a1,
    )
    return out


class _TunableTrellisLinearFn(torch.autograd.Function):
    """Chunked zero-materialization forward and exact analytical backward for CPTC-TQIR."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        tile_scales: torch.Tensor,
        lut_f32: torch.Tensor,
        packed: torch.Tensor,
        signs_in: torch.Tensor,
        out_features: int,
        in_features: int,
        padded_in: int,
        bits: int,
        trellis_depth: int,
        a0: int,
        a1: int,
        subspace_dim: int,
        tune_lut: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        device = x.device

        x2d = as_f32_contiguous(x.reshape(-1, in_features))
        batch_m = x2d.shape[0]
        if padded_in > in_features:
            x_in = F.pad(x2d, (0, padded_in - in_features)).contiguous()
        else:
            x_in = x2d

        x_rot = _signed_fwht_f32(x_in, signs_in, subspace_dim, inverse=False)
        scales_f32 = as_f32_contiguous(tile_scales)
        lut_f32_c = as_f32_contiguous(lut_f32)
        is_ih4 = _is_ih4_lut_tensor(lut_f32_c)

        tile_rows = TILE_LEN // subspace_dim
        n_groups = padded_in // subspace_dim
        total_blocks = (out_features + tile_rows - 1) // tile_rows
        bpt = (TILE_LEN * bits) // 8

        y = torch.empty((batch_m, out_features), dtype=torch.float32, device=device)

        if device.type != "cpu":
            if device.type == "cuda" and _can_use_cuda_ext_decode(bits, trellis_depth, subspace_dim):
                chunk_blocks = max(1, _GPU_CHUNK_TILES // n_groups)
                sv = _build_state_vals_cuda(lut_f32_c, trellis_depth, a0, a1, is_ih4)
                for p0 in range(0, total_blocks, chunk_blocks):
                    p1 = min(total_blocks, p0 + chunk_blocks)
                    nb = p1 - p0
                    t_lo = p0 * n_groups
                    t_hi = p1 * n_groups
                    n_tiles = t_hi - t_lo
                    p_chunk = packed[t_lo * bpt : t_hi * bpt].view(n_tiles, bpt)
                    w_tiles = cuda_ext.cptc_decode_tiles(
                        p_chunk, scales_f32[t_lo:t_hi], sv, bits, trellis_depth
                    )
                    r0 = p0 * tile_rows
                    r1 = min(out_features, p1 * tile_rows)
                    w_chunk = (
                        w_tiles
                        .view(nb, n_groups, tile_rows, subspace_dim)
                        .permute(0, 2, 1, 3)
                        .reshape(nb * tile_rows, padded_in)[: r1 - r0]
                    )
                    y[:, r0:r1] = x_rot @ w_chunk.T
            elif _can_use_max_decode(get_max_gpu_ops(), bits, trellis_depth, subspace_dim, n_groups):
                max_ops = get_max_gpu_ops()
                assert max_ops is not None
                chunk_blocks = max(1, _GPU_CHUNK_TILES // n_groups)
                sv = _build_state_vals_1024(lut_f32_c, trellis_depth, a0, a1)
                p_buf, s_buf, o_buf = _get_decode_scratch(device)
                for p0 in range(0, total_blocks, chunk_blocks):
                    p1 = min(total_blocks, p0 + chunk_blocks)
                    nb = p1 - p0
                    t_lo = p0 * n_groups
                    t_hi = p1 * n_groups
                    n_tiles = t_hi - t_lo
                    p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
                    s_buf[:n_tiles].copy_(scales_f32[t_lo:t_hi])
                    cfg = torch.tensor(
                        [bits, trellis_depth, a0, a1, n_tiles],
                        dtype=torch.int32,
                        device=device,
                    )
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
            else:
                chunk_blocks = max(1, _GPU_CHUNK_TILES // n_groups)
                for p0 in range(0, total_blocks, chunk_blocks):
                    p1 = min(total_blocks, p0 + chunk_blocks)
                    nb = p1 - p0
                    t_lo = p0 * n_groups
                    t_hi = p1 * n_groups
                    w_unit, _, _ = _decode_unit_tiles_torch(
                        packed, t_lo, t_hi, bits, trellis_depth, a0, a1, lut_f32_c, is_ih4
                    )
                    vals = w_unit * scales_f32[t_lo:t_hi].unsqueeze(1)
                    r0 = p0 * tile_rows
                    r1 = min(out_features, p1 * tile_rows)
                    w_chunk = (
                        vals.view(nb, n_groups, tile_rows, subspace_dim)
                        .permute(0, 2, 1, 3)
                        .reshape(nb * tile_rows, padded_in)[: r1 - r0]
                    )
                    y[:, r0:r1] = x_rot @ w_chunk.T
        elif is_ih4:
            chunk_blocks = max(1, _CPU_CHUNK_TILES // n_groups)
            for p0 in range(0, total_blocks, chunk_blocks):
                p1 = min(total_blocks, p0 + chunk_blocks)
                nb = p1 - p0
                t_lo = p0 * n_groups
                t_hi = p1 * n_groups
                w_unit, _, _ = _decode_unit_tiles_torch(
                    packed, t_lo, t_hi, bits, trellis_depth, a0, a1, lut_f32_c, True
                )
                vals = w_unit * scales_f32[t_lo:t_hi].unsqueeze(1)
                r0 = p0 * tile_rows
                r1 = min(out_features, p1 * tile_rows)
                w_chunk = (
                    vals.view(nb, n_groups, tile_rows, subspace_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(nb * tile_rows, padded_in)[: r1 - r0]
                )
                y[:, r0:r1] = x_rot @ w_chunk.T
        else:
            chunk_blocks = max(1, _CPU_CHUNK_TILES // n_groups)
            out_buf = torch.empty((chunk_blocks * n_groups, TILE_LEN), dtype=torch.float32)
            for p0 in range(0, total_blocks, chunk_blocks):
                p1 = min(total_blocks, p0 + chunk_blocks)
                nb = p1 - p0
                t_lo = p0 * n_groups
                t_hi = p1 * n_groups
                dec = _decode_tiles_cpu(
                    packed,
                    scales_f32[t_lo:t_hi],
                    lut_f32_c,
                    out_buf,
                    t_lo,
                    t_hi,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                )
                r0 = p0 * tile_rows
                r1 = min(out_features, p1 * tile_rows)
                w_chunk = (
                    dec.view(nb, n_groups, tile_rows, subspace_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(nb * tile_rows, padded_in)[: r1 - r0]
                )
                y[:, r0:r1] = x_rot @ w_chunk.T

        # Save compact x_rot in activation dtype to minimize VRAM for large LLMs.
        x_rot_saved = x_rot.to(orig_dtype) if orig_dtype in (torch.bfloat16, torch.float16) else x_rot
        ctx.save_for_backward(x_rot_saved, tile_scales, lut_f32, packed, signs_in)
        ctx.meta = (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
            bool(tune_lut) and not is_ih4,
        )
        out_shape = (*orig_shape[:-1], out_features)
        return y.reshape(out_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_rot_saved, tile_scales, lut_f32, packed, signs_in = ctx.saved_tensors
        (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
            tune_lut,
        ) = ctx.meta

        need_dx = bool(ctx.needs_input_grad[0])
        need_dscales = bool(ctx.needs_input_grad[1])
        need_dlut = bool(tune_lut and ctx.needs_input_grad[2])

        if not (need_dx or need_dscales or need_dlut):
            return (None,) * 14

        device = grad_output.device
        dy2d = as_f32_contiguous(grad_output.reshape(-1, out_features))
        batch_m = dy2d.shape[0]
        x_rot = as_f32_contiguous(x_rot_saved) if (need_dscales or need_dlut) else None
        scales_f32 = as_f32_contiguous(tile_scales)
        lut_f32_c = as_f32_contiguous(lut_f32)
        is_ih4 = _is_ih4_lut_tensor(lut_f32_c)
        if is_ih4:
            need_dlut = False

        tile_rows = TILE_LEN // subspace_dim
        n_groups = padded_in // subspace_dim
        total_blocks = (out_features + tile_rows - 1) // tile_rows
        total_tiles = total_blocks * n_groups
        bpt = (TILE_LEN * bits) // 8

        dx_rot = (
            torch.zeros((batch_m, padded_in), dtype=torch.float32, device=device)
            if need_dx
            else None
        )
        d_tile_scales = (
            torch.zeros((total_tiles,), dtype=torch.float32, device=device)
            if need_dscales
            else None
        )
        d_lut_f32 = (
            torch.zeros((HALF_TABLE_LEN,), dtype=torch.float32, device=device)
            if need_dlut
            else None
        )

        use_cuda_ext = (
            device.type == "cuda"
            and not need_dlut
            and _can_use_cuda_ext_decode(bits, trellis_depth, subspace_dim)
        )
        use_max = (
            not use_cuda_ext
            and device.type != "cpu"
            and not need_dlut
            and _can_use_max_decode(get_max_gpu_ops(), bits, trellis_depth, subspace_dim, n_groups)
        )
        use_cpu_lib = device.type == "cpu" and not need_dlut and not is_ih4

        if device.type != "cpu":
            chunk_blocks = max(1, _GPU_CHUNK_TILES // n_groups)
        else:
            chunk_blocks = max(1, _CPU_CHUNK_TILES // n_groups)

        max_ops = get_max_gpu_ops() if use_max else None
        if use_cuda_ext:
            sv = _build_state_vals_cuda(lut_f32_c, trellis_depth, a0, a1, is_ih4)
            ones_gpu = torch.ones((chunk_blocks * n_groups,), dtype=torch.float32, device=device)
            p_buf = s_buf = o_buf = None
        elif use_max:
            sv = _build_state_vals_1024(lut_f32_c, trellis_depth, a0, a1)
            p_buf, s_buf, o_buf = _get_decode_scratch(device)
            ones_gpu = None
        else:
            sv = p_buf = s_buf = o_buf = ones_gpu = None

        if use_cpu_lib:
            ones_buf = torch.ones((chunk_blocks * n_groups,), dtype=torch.float32)
            out_buf = torch.empty((chunk_blocks * n_groups, TILE_LEN), dtype=torch.float32)
        else:
            ones_buf = out_buf = None

        for p0 in range(0, total_blocks, chunk_blocks):
            p1 = min(total_blocks, p0 + chunk_blocks)
            nb = p1 - p0
            t_lo = p0 * n_groups
            t_hi = p1 * n_groups
            n_tiles = t_hi - t_lo
            r0 = p0 * tile_rows
            r1 = min(out_features, p1 * tile_rows)
            r_valid = r1 - r0
            n_chunk_rows = nb * tile_rows

            scales_chunk = scales_f32[t_lo:t_hi]
            fold = pos = None

            if use_cuda_ext:
                assert sv is not None and ones_gpu is not None
                p_chunk = packed[t_lo * bpt : t_hi * bpt].view(n_tiles, bpt)
                w_unit_tiles = cuda_ext.cptc_decode_tiles(
                    p_chunk, ones_gpu[:n_tiles], sv, bits, trellis_depth
                )
            elif use_max:
                assert max_ops is not None and p_buf is not None and s_buf is not None and o_buf is not None
                p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
                s_buf[:n_tiles].fill_(1.0)
                cfg = torch.tensor(
                    [bits, trellis_depth, a0, a1, n_tiles],
                    dtype=torch.int32,
                    device=device,
                )
                max_ops.mate_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
                w_unit_tiles = o_buf[:n_tiles]
            elif use_cpu_lib:
                assert ones_buf is not None and out_buf is not None
                w_unit_tiles = _decode_tiles_cpu(
                    packed,
                    ones_buf[:n_tiles],
                    lut_f32_c,
                    out_buf,
                    t_lo,
                    t_hi,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                )
            else:
                w_unit_tiles, fold, pos = _decode_unit_tiles_torch(
                    packed, t_lo, t_hi, bits, trellis_depth, a0, a1, lut_f32_c, is_ih4
                )

            dy_chunk = dy2d[:, r0:r1]

            if need_dx:
                assert dx_rot is not None
                w_scaled_tiles = w_unit_tiles * scales_chunk.unsqueeze(1)
                w_chunk = (
                    w_scaled_tiles.view(nb, n_groups, tile_rows, subspace_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(n_chunk_rows, padded_in)[:r_valid]
                )
                dx_rot.addmm_(dy_chunk, w_chunk)

            if need_dscales or need_dlut:
                assert x_rot is not None
                # Exact weight gradient for this row chunk: G_chunk = dy_chunk^T @ x_rot.
                g_chunk = dy_chunk.T @ x_rot
                if r_valid < n_chunk_rows:
                    g_chunk = F.pad(g_chunk, (0, 0, 0, n_chunk_rows - r_valid))
                g_tiles = (
                    g_chunk.view(nb, tile_rows, n_groups, subspace_dim)
                    .permute(0, 2, 1, 3)
                    .reshape(n_tiles, TILE_LEN)
                )

                if need_dscales:
                    assert d_tile_scales is not None
                    d_tile_scales[t_lo:t_hi] = (g_tiles * w_unit_tiles).sum(dim=1)

                if need_dlut:
                    assert d_lut_f32 is not None and fold is not None and pos is not None
                    contrib = g_tiles * scales_chunk.unsqueeze(1)
                    contrib = torch.where(pos, -contrib, contrib)
                    d_lut_f32.scatter_add_(0, fold.reshape(-1), contrib.reshape(-1))

        dx_out = None
        if need_dx:
            assert dx_rot is not None
            dx_pad = _signed_fwht_f32(dx_rot, signs_in, subspace_dim, inverse=True)
            dx_out = dx_pad[:, :in_features].reshape(orig_shape).to(orig_dtype)

        d_scales_out = d_tile_scales.to(tile_scales.dtype) if d_tile_scales is not None else None
        d_lut_out = d_lut_f32.to(lut_f32.dtype) if d_lut_f32 is not None else None

        return (dx_out, d_scales_out, d_lut_out) + (None,) * 11


class ScaleTunableTrellisLinear(nn.Module):
    """Temporary wrapper exposing trainable tile_scales (and optional lut_f32) for a TrellisLinear.

    Supports wrapping either a TrellisLinear directly or a DoubleHadamardTrellisLinear
    (transparently targeting its inner TrellisLinear). Packed trellis codes remain
    frozen and sync_to_base() writes tuned scales/LUT back in-place with zero extra bytes.
    """

    def __init__(
        self,
        base: TrellisLinear | DoubleHadamardTrellisLinear,
        tune_lut: bool = False,
    ):
        super().__init__()
        if isinstance(base, DoubleHadamardTrellisLinear):
            self._is_double_hadamard = True
            target = base.inner
        elif isinstance(base, TrellisLinear):
            self._is_double_hadamard = False
            target = base
        else:
            raise TypeError(
                f"Expected TrellisLinear or DoubleHadamardTrellisLinear, got {type(base).__name__}"
            )

        self.base = base
        self._target: TrellisLinear = target
        self._is_ih4 = _is_ih4_lut_tensor(target.lut_f32)
        # IH4-DP4A uses a pure-ALU codebook whose lut_f32[0] is a fixed sentinel.
        self.tune_lut = bool(tune_lut) and not self._is_ih4

        self.tile_scales = nn.Parameter(
            target.tile_scales.detach().to(dtype=torch.float32).clone(),
            requires_grad=True,
        )
        if self.tune_lut:
            self.lut_f32: nn.Parameter | None = nn.Parameter(
                target.lut_f32.detach().to(dtype=torch.float32).clone(),
                requires_grad=True,
            )
        else:
            self.register_parameter("lut_f32", None)
        if getattr(target, "svh", None) is not None:
            self.svh: nn.Parameter | None = nn.Parameter(
                target.svh.detach().to(dtype=torch.float32).clone(),
                requires_grad=True,
            )
        else:
            self.register_parameter("svh", None)

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def in_features(self) -> int:
        return self.base.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self._target
        lut = self.lut_f32 if self.tune_lut else t.lut_f32
        assert lut is not None
        out = _TunableTrellisLinearFn.apply(
            x,
            self.tile_scales,
            lut,
            t.packed,
            t.signs_in,
            t.out_features,
            t.in_features,
            t.padded_in,
            t.bits,
            t.trellis_depth,
            t.a0,
            t.a1,
            t.subspace_dim,
            self.tune_lut,
        )
        if self.svh is not None:
            out = (out.to(torch.float32) * self.svh.to(device=out.device, dtype=torch.float32)).to(
                out.dtype
            )
        if self._is_double_hadamard:
            dh = self.base
            assert isinstance(dh, DoubleHadamardTrellisLinear)
            y_pad = signed_fwht(out, dh.signs_out, dh.subspace_dim_out, inverse=True)
            out = y_pad[..., : dh.out_features]
            if dh.bias is not None:
                out = out + dh.bias.to(out.dtype)
        else:
            if t.bias is not None:
                out = out + t.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def sync_to_base(self) -> None:
        """Write tuned tile_scales (and svh / LUT buffers) back in-place."""
        t = self._target
        t.tile_scales.copy_(
            self.tile_scales.detach().to(
                device=t.tile_scales.device, dtype=t.tile_scales.dtype
            )
        )
        if self.svh is not None and getattr(t, "svh", None) is not None:
            t.svh.copy_(
                self.svh.detach().to(device=t.svh.device, dtype=t.svh.dtype)
            )
        if self.tune_lut and self.lut_f32 is not None:
            lut_new = self.lut_f32.detach().to(
                device=t.lut_f32.device, dtype=torch.float32
            )
            max_abs = float(lut_new.abs().max().item())
            i8_scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
            lut_i8 = torch.clamp(torch.round(lut_new / i8_scale), -127.0, 127.0).to(
                torch.int8
            )
            t.i8_scale = float(i8_scale)
            t.lut_i8.copy_(lut_i8.to(device=t.lut_i8.device))
            if t.compute_mode == "int8":
                t.lut_f32.copy_(
                    (lut_i8.to(torch.float32) * float(i8_scale)).to(
                        device=t.lut_f32.device, dtype=t.lut_f32.dtype
                    )
                )
            else:
                t.lut_f32.copy_(
                    lut_new.to(device=t.lut_f32.device, dtype=t.lut_f32.dtype)
                )
            if hasattr(t, "lut_e2m5") and t.lut_e2m5 is not None:
                lut_mag = np.abs(lut_new.detach().cpu().numpy()).astype(np.float32)
                e2m5_np = encode_e2m5_unsigned(lut_mag)
                t.lut_e2m5.copy_(
                    torch.from_numpy(e2m5_np).to(
                        device=t.lut_e2m5.device, dtype=t.lut_e2m5.dtype
                    )
                )


def _move_batch(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
    if isinstance(batch, tuple):
        return tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in batch)
    if isinstance(batch, list):
        return [v.to(device) if isinstance(v, torch.Tensor) else v for v in batch]
    return batch


def _forward_model(model: nn.Module, batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        if "loss_mask" in batch:
            fwd_kwargs = {k: v for k, v in batch.items() if k != "loss_mask"}
            out = model(**fwd_kwargs)
        else:
            out = model(**batch)
    elif isinstance(batch, (tuple, list)):
        out = model(*batch)
    else:
        out = model(batch)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _extract_batch_input_ids(batch: Any) -> torch.Tensor | None:
    """Return integer input_ids tensor from a calibration batch if available."""
    if isinstance(batch, dict):
        ids = batch.get("input_ids")
        if isinstance(ids, torch.Tensor) and not ids.is_floating_point():
            return ids
        return None
    if isinstance(batch, torch.Tensor) and not batch.is_floating_point() and batch.ndim >= 2:
        return batch
    return None


@torch.no_grad()
def cache_reference_logits(
    ref_model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    device: torch.device | str | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> list[torch.Tensor]:
    """Run ref_model in eval/no_grad and cache compact FP16 log_softmax(logits / T) on CPU.

    Allows freeing the full-precision reference model from GPU VRAM before tuning starts.
    If top_k is specified and smaller than vocab_size, only the top-k logits per token
    are retained and renormalized (non-top-k entries are set to -inf).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive or None, got {top_k}")

    dev = torch.device(device) if device is not None else _infer_model_device(ref_model)
    was_training = ref_model.training
    has_use_cache = hasattr(ref_model, "config") and hasattr(ref_model.config, "use_cache")
    prev_use_cache = getattr(ref_model.config, "use_cache", None) if has_use_cache else None

    ref_model.eval()
    if has_use_cache:
        ref_model.config.use_cache = False

    cached: list[torch.Tensor] = []
    inv_t = 1.0 / float(temperature)
    try:
        for batch in batches:
            mb = _move_batch(batch, dev)
            logits = _forward_model(ref_model, mb).to(torch.float32) * inv_t
            vocab = logits.shape[-1]
            if top_k is not None and top_k < vocab:
                top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
                top_log_p = F.log_softmax(top_vals, dim=-1)
                log_p = torch.full_like(logits, float("-inf"))
                log_p.scatter_(-1, top_idx, top_log_p)
            else:
                log_p = F.log_softmax(logits, dim=-1)
            cached.append(log_p.to(device="cpu", dtype=torch.float16).contiguous())
    finally:
        if has_use_cache:
            ref_model.config.use_cache = prev_use_cache
        ref_model.train(was_training)

    return cached


def _kl_sum_and_count(
    student_logits: torch.Tensor,
    ref_log_p: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """Compute forward KL sum over active tokens and active token count."""
    scaled_logits = student_logits.to(torch.float32) / float(temperature)
    log_p = ref_log_p.to(device=scaled_logits.device, dtype=torch.float32)
    if log_p.shape != scaled_logits.shape:
        raise ValueError(
            f"ref_log_probs shape {tuple(log_p.shape)} does not match student logits shape {tuple(scaled_logits.shape)}"
        )

    finite = torch.isfinite(log_p)
    if bool(finite.all().item()):
        log_q = F.log_softmax(scaled_logits, dim=-1)
        p = torch.exp(log_p)
        kl_per_tok = (p * (log_p - log_q)).sum(dim=-1)
    else:
        masked_logits = torch.where(
            finite, scaled_logits, torch.full_like(scaled_logits, float("-inf"))
        )
        log_q = F.log_softmax(masked_logits, dim=-1)
        p = torch.where(finite, torch.exp(log_p), torch.zeros_like(log_p))
        safe_diff = torch.where(finite, log_p - log_q, torch.zeros_like(log_p))
        kl_per_tok = (p * safe_diff).sum(dim=-1)

    if mask is not None:
        m = mask.to(device=kl_per_tok.device, dtype=torch.float32)
        if m.shape != kl_per_tok.shape:
            raise ValueError(
                f"assistant_mask shape {tuple(m.shape)} does not match token shape {tuple(kl_per_tok.shape)}"
            )
        count = float(m.sum().item())
        return (kl_per_tok * m).sum(), count

    return kl_per_tok.sum(), float(kl_per_tok.numel())


def _reverse_kl_sum_and_count(
    student_logits: torch.Tensor,
    ref_log_p: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """Compute reverse KL D_KL(p_S || p_T) sum over active tokens and active token count."""
    scaled_logits = student_logits.to(torch.float32) / float(temperature)
    log_p = ref_log_p.to(device=scaled_logits.device, dtype=torch.float32)
    if log_p.shape != scaled_logits.shape:
        raise ValueError(
            f"ref_log_probs shape {tuple(log_p.shape)} does not match student logits shape {tuple(scaled_logits.shape)}"
        )

    finite = torch.isfinite(log_p)
    if bool(finite.all().item()):
        log_q = F.log_softmax(scaled_logits, dim=-1)
        q = torch.exp(log_q)
        kl_per_tok = (q * (log_q - log_p)).sum(dim=-1)
    else:
        masked_logits = torch.where(
            finite, scaled_logits, torch.full_like(scaled_logits, float("-inf"))
        )
        log_q = F.log_softmax(masked_logits, dim=-1)
        q = torch.where(finite, torch.exp(log_q), torch.zeros_like(log_q))
        safe_diff = torch.where(finite, log_q - log_p, torch.zeros_like(log_p))
        kl_per_tok = (q * safe_diff).sum(dim=-1)

    if mask is not None:
        m = mask.to(device=kl_per_tok.device, dtype=torch.float32)
        if m.shape != kl_per_tok.shape:
            raise ValueError(
                f"assistant_mask shape {tuple(m.shape)} does not match token shape {tuple(kl_per_tok.shape)}"
            )
        count = float(m.sum().item())
        return (kl_per_tok * m).sum(), count

    return kl_per_tok.sum(), float(kl_per_tok.numel())


def _jsd_sum_and_count(
    student_logits: torch.Tensor,
    ref_log_p: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """Compute symmetric Jensen-Shannon divergence JSD(p_T || p_S) sum and active count."""
    scaled_logits = student_logits.to(torch.float32) / float(temperature)
    log_p = ref_log_p.to(device=scaled_logits.device, dtype=torch.float32)
    if log_p.shape != scaled_logits.shape:
        raise ValueError(
            f"ref_log_probs shape {tuple(log_p.shape)} does not match student logits shape {tuple(scaled_logits.shape)}"
        )

    log2 = math.log(2.0)
    finite = torch.isfinite(log_p)
    if bool(finite.all().item()):
        log_q = F.log_softmax(scaled_logits, dim=-1)
        p = torch.exp(log_p)
        q = torch.exp(log_q)
        log_m = torch.logaddexp(log_p, log_q) - log2
        jsd_per_tok = 0.5 * ((p * (log_p - log_m)).sum(dim=-1) + (q * (log_q - log_m)).sum(dim=-1))
    else:
        masked_logits = torch.where(
            finite, scaled_logits, torch.full_like(scaled_logits, float("-inf"))
        )
        log_q = F.log_softmax(masked_logits, dim=-1)
        p = torch.where(finite, torch.exp(log_p), torch.zeros_like(log_p))
        q = torch.where(finite, torch.exp(log_q), torch.zeros_like(log_q))
        safe_log_p = torch.where(finite, log_p, torch.zeros_like(log_p))
        safe_log_q = torch.where(finite, log_q, torch.zeros_like(log_q))
        log_m = torch.logaddexp(safe_log_p, safe_log_q) - log2
        term_p = torch.where(finite, p * (safe_log_p - log_m), torch.zeros_like(log_p))
        term_q = torch.where(finite, q * (safe_log_q - log_m), torch.zeros_like(log_q))
        jsd_per_tok = 0.5 * (term_p.sum(dim=-1) + term_q.sum(dim=-1))

    if mask is not None:
        m = mask.to(device=jsd_per_tok.device, dtype=torch.float32)
        if m.shape != jsd_per_tok.shape:
            raise ValueError(
                f"assistant_mask shape {tuple(m.shape)} does not match token shape {tuple(jsd_per_tok.shape)}"
            )
        count = float(m.sum().item())
        return (jsd_per_tok * m).sum(), count

    return jsd_per_tok.sum(), float(jsd_per_tok.numel())


def _ce_sum_and_count(
    student_logits: torch.Tensor,
    input_ids: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """Compute FP32 next-token cross-entropy sum over active positions and active token count."""
    if student_logits.ndim < 2 or student_logits.shape[-2] < 2:
        return student_logits.new_zeros((), dtype=torch.float32), 0.0
    if input_ids.shape != student_logits.shape[:-1]:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} does not match student logits prefix "
            f"{tuple(student_logits.shape[:-1])}"
        )
    shift_logits = student_logits[..., :-1, :].to(torch.float32)
    shift_targets = input_ids[..., 1:].to(device=shift_logits.device, dtype=torch.long)
    vocab = int(shift_logits.shape[-1])
    ce_per_tok = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        shift_targets.reshape(-1),
        reduction="none",
    ).reshape(shift_targets.shape)

    if mask is not None:
        m = mask.to(device=ce_per_tok.device, dtype=torch.float32)
        if m.shape == student_logits.shape[:-1]:
            m_shift = m[..., 1:]
        elif m.shape == ce_per_tok.shape:
            m_shift = m
        else:
            raise ValueError(
                f"loss_mask shape {tuple(m.shape)} does not match token shape "
                f"{tuple(student_logits.shape[:-1])}"
            )
        count = float(m_shift.sum().item())
        return (ce_per_tok * m_shift).sum(), count

    return ce_per_tok.sum(), float(ce_per_tok.numel())


def mix_calibration_batches(
    primary_batches: Iterable[Any],
    general_batches: Iterable[Any],
    primary_ratio: float = 0.7,
    seed: int = 0,
    total_batches: int | None = None,
) -> list[Any]:
    """Mix primary (e.g. agentic/code) and general calibration batches at a target ratio.

    Implements NariQ's 70:30 multi-domain calibration mixer so specialized distillation
    retains general math and reasoning accuracy. Sampling and interleaving are fully
    deterministic given `seed`.
    """
    ratio = float(primary_ratio)
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"primary_ratio must be in [0.0, 1.0], got {primary_ratio}")
    if total_batches is not None and total_batches < 0:
        raise ValueError(f"total_batches must be non-negative, got {total_batches}")

    primary = list(primary_batches)
    general = list(general_batches)
    if not primary and not general:
        return []
    if total_batches == 0:
        return []

    rng = np.random.default_rng(seed)

    def _sample_cycled(items: list[Any], count: int) -> list[Any]:
        if count <= 0 or not items:
            return []
        n = len(items)
        out: list[Any] = []
        while len(out) < count:
            order = rng.permutation(n)
            take = min(n, count - len(out))
            for idx in order[:take]:
                out.append(items[int(idx)])
        return out

    if not general or ratio == 1.0:
        if not primary:
            return []
        n_out = len(primary) if total_batches is None else int(total_batches)
        return _sample_cycled(primary, n_out)

    if not primary or ratio == 0.0:
        n_out = len(general) if total_batches is None else int(total_batches)
        return _sample_cycled(general, n_out)

    n_total = (
        (len(primary) + len(general)) if total_batches is None else int(total_batches)
    )
    n_primary = int(round(n_total * ratio))
    if n_total >= 2:
        n_primary = max(1, min(n_total - 1, n_primary))
    n_general = n_total - n_primary

    combined = _sample_cycled(primary, n_primary) + _sample_cycled(general, n_general)
    shuffle_idx = rng.permutation(len(combined))
    return [combined[int(i)] for i in shuffle_idx]


def _collect_norm_weight_params(model: nn.Module) -> list[nn.Parameter]:
    """Collect unique 1D floating-point weight parameters from RMSNorm/LayerNorm modules."""
    rms_cls = getattr(nn, "RMSNorm", None)
    norm_types = (nn.LayerNorm, rms_cls) if rms_cls is not None else (nn.LayerNorm,)
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for mod_name, mod in model.named_modules():
        cls_name = type(mod).__name__.lower()
        leaf = mod_name.rsplit(".", 1)[-1].lower()
        is_norm = isinstance(mod, norm_types) or ("norm" in cls_name) or ("norm" in leaf)
        if not is_norm:
            continue
        weight = getattr(mod, "weight", None)
        if isinstance(weight, nn.Parameter) and weight.ndim == 1 and weight.is_floating_point():
            pid = id(weight)
            if pid not in seen:
                seen.add(pid)
                params.append(weight)
    return params


def _is_layer_scalar_name(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1].lower()
    return leaf == "layer_scalar" or leaf.endswith("_layer_scalar")


def _collect_layer_scalar_targets(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[tuple[nn.Module, str, torch.Tensor, bool]]]:
    """Collect Gemma-4 layer_scalar parameters and buffers across a module tree."""
    seen: set[int] = set()
    scalar_params: list[nn.Parameter] = []
    scalar_buffers: list[tuple[nn.Module, str, torch.Tensor, bool]] = []

    for mod in model.modules():
        for pname, param in mod._parameters.items():
            if param is None or not _is_layer_scalar_name(pname):
                continue
            if param.is_floating_point() and param.numel() >= 1 and param.ndim <= 1:
                pid = id(param)
                if pid not in seen:
                    seen.add(pid)
                    scalar_params.append(param)
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, buf in list(mod._buffers.items()):
            if buf is None or not _is_layer_scalar_name(bname):
                continue
            if buf.is_floating_point() and buf.numel() >= 1 and buf.ndim <= 1:
                bid = id(buf)
                if bid not in seen:
                    seen.add(bid)
                    persistent = bname not in non_persistent
                    scalar_buffers.append((mod, bname, buf, persistent))
    return scalar_params, scalar_buffers


@dataclass(slots=True)
class ScaleTuneReport:
    """Summary metrics from post-quantization trellis scale/codebook/norm/scalar KL distillation."""

    kl_start: float
    kl_end: float
    kl_reduction_pct: float
    steps: int
    tuned_scales_count: int
    elapsed_sec: float
    layers_tuned: int = 0
    tuned_lut_params: int = 0
    kl_history: list[float] = field(default_factory=list)
    tuned_norm_params: int = 0
    tuned_layer_scalar_params: int = 0
    ce_start: float = 0.0
    ce_end: float = 0.0


def tune_quantized_scales(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    ref_log_probs: list[torch.Tensor] | None = None,
    ref_model: nn.Module | None = None,
    steps: int = 20,
    lr: float = 1e-2,
    tune_lut: bool = False,
    tune_norms: bool = True,
    norm_lr_mult: float = 0.1,
    temperature: float = 1.0,
    assistant_masks: list[torch.Tensor] | None = None,
    grad_clip: float = 1.0,
    verbose: bool = False,
    tune_layer_scalars: bool = True,
    layer_scalar_lr_mult: float = 0.1,
    top_k: int | None = 64,
    loss_masks: Sequence[torch.Tensor | None] | None = None,
    ce_weight: float = 0.0,
    kl_direction: str = "forward",
) -> ScaleTuneReport:
    """Tune TrellisLinear tile_scales, 1D norm weights, and Gemma-4 layer_scalar via KL/CE distillation.

    Wraps every TrellisLinear module (including DoubleHadamardTrellisLinear.inner) with
    ScaleTunableTrellisLinear, freezes all non-tuned parameters, optionally unfreezes
    1D RMSNorm/LayerNorm weight parameters at lr * norm_lr_mult and Gemma-4 layer_scalar
    parameters/buffers at lr * layer_scalar_lr_mult, runs AdamW over trainable parameters
    using top-k (default top-64) teacher KL divergence when ref_model is provided, syncs
    tuned buffers back in-place, and cleanly restores the original module tree and
    requires_grad flags with zero extra checkpoint bytes.

    Supports NariQ assistant/model-written token masking via ``loss_masks`` (or
    ``assistant_masks``) and/or a per-batch ``"loss_mask"`` key in dict batches, as well
    as LFQ final-block FP32 cross-entropy grounding via ``ce_weight`` in ``[0.0, 1.0]``
    combining ``(1 - ce_weight) * kl + ce_weight * ce`` against ``input_ids[..., 1:]``.
    ``kl_direction`` selects ``"forward"`` (default, bit-identical), ``"reverse"``
    (U34 OPD/OnQ mode-seeking), or ``"jsd"`` (symmetric Jensen-Shannon divergence).
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")
    if norm_lr_mult <= 0.0:
        raise ValueError(f"norm_lr_mult must be positive, got {norm_lr_mult}")
    if layer_scalar_lr_mult <= 0.0:
        raise ValueError(f"layer_scalar_lr_mult must be positive, got {layer_scalar_lr_mult}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive or None, got {top_k}")
    if kl_direction not in ("forward", "reverse", "jsd"):
        raise ValueError(
            f"kl_direction must be 'forward', 'reverse', or 'jsd', got {kl_direction!r}"
        )
    if kl_direction == "forward":
        _kl_fn = _kl_sum_and_count
    elif kl_direction == "reverse":
        _kl_fn = _reverse_kl_sum_and_count
    else:
        _kl_fn = _jsd_sum_and_count
    ce_w = float(ce_weight)
    if not math.isfinite(ce_w) or not (0.0 <= ce_w <= 1.0):
        raise ValueError(f"ce_weight must be in [0.0, 1.0], got {ce_weight}")
    if assistant_masks is not None and loss_masks is not None:
        raise ValueError("Specify at most one of assistant_masks or loss_masks")

    batch_list = list(batches)
    if not batch_list:
        raise ValueError("batches must be non-empty")

    use_kl = (ce_w < 1.0) or (ref_log_probs is not None) or (ref_model is not None)
    ref_list: list[torch.Tensor | None]
    if use_kl:
        if ref_log_probs is None:
            if ref_model is None:
                raise ValueError("Either ref_log_probs or ref_model must be provided")
            ref_list = list(
                cache_reference_logits(
                    ref_model, batch_list, temperature=temperature, top_k=top_k
                )
            )
        else:
            ref_list = list(ref_log_probs)
        if len(ref_list) != len(batch_list):
            raise ValueError(
                f"len(ref_log_probs)={len(ref_list)} does not match len(batches)={len(batch_list)}"
            )
    else:
        ref_list = [None] * len(batch_list)

    explicit_masks: list[torch.Tensor | None] | None = None
    if loss_masks is not None:
        explicit_masks = list(loss_masks)
        if len(explicit_masks) != len(batch_list):
            raise ValueError(
                f"len(loss_masks)={len(explicit_masks)} does not match len(batches)={len(batch_list)}"
            )
    elif assistant_masks is not None:
        explicit_masks = list(assistant_masks)
        if len(explicit_masks) != len(batch_list):
            raise ValueError(
                f"len(assistant_masks)={len(explicit_masks)} does not match len(batches)={len(batch_list)}"
            )

    mask_list: list[torch.Tensor | None] = []
    for idx, batch in enumerate(batch_list):
        m_exp = explicit_masks[idx] if explicit_masks is not None else None
        m_dict = batch.get("loss_mask") if isinstance(batch, dict) else None
        if m_dict is not None and not isinstance(m_dict, torch.Tensor):
            raise TypeError(
                f"batch['loss_mask'] must be a torch.Tensor or None, got {type(m_dict).__name__}"
            )
        if m_exp is not None and m_dict is not None:
            if m_exp.shape != m_dict.shape:
                raise ValueError(
                    f"loss_mask shape {tuple(m_exp.shape)} does not match batch['loss_mask'] "
                    f"shape {tuple(m_dict.shape)}"
                )
            mask_list.append(
                m_exp.to(torch.float32) * m_dict.to(device=m_exp.device, dtype=torch.float32)
            )
        elif m_exp is not None:
            mask_list.append(m_exp)
        else:
            mask_list.append(m_dict)

    input_ids_list: list[torch.Tensor | None] = []
    if ce_w > 0.0:
        for batch in batch_list:
            ids = _extract_batch_input_ids(batch)
            if ids is None:
                raise ValueError(
                    "ce_weight > 0 requires integer input_ids in calibration batches"
                )
            if ids.ndim < 2 or ids.shape[-1] < 2:
                raise ValueError(
                    f"ce_weight > 0 requires input_ids with sequence length >= 2, got {tuple(ids.shape)}"
                )
            input_ids_list.append(ids)
    else:
        input_ids_list = [None] * len(batch_list)

    t0 = time.perf_counter()
    dev = _infer_model_device(model)

    # Compute total active tokens across all calibration batches for exact gradient accumulation.
    total_active_tokens = 0.0
    if use_kl:
        for ref_lp, mask in zip(ref_list, mask_list):
            assert ref_lp is not None
            if mask is not None:
                total_active_tokens += float(mask.to(torch.float32).sum().item())
            else:
                total_active_tokens += float(math.prod(ref_lp.shape[:-1]))
        if total_active_tokens <= 0.0:
            raise ValueError("Total active tokens across batches/loss_masks must be positive")

    total_ce_tokens = 0.0
    if ce_w > 0.0:
        for ids, mask in zip(input_ids_list, mask_list):
            assert ids is not None
            shift_shape = ids[..., 1:].shape
            if mask is not None:
                if mask.shape == ids.shape:
                    total_ce_tokens += float(mask[..., 1:].to(torch.float32).sum().item())
                elif mask.shape == shift_shape:
                    total_ce_tokens += float(mask.to(torch.float32).sum().item())
                else:
                    raise ValueError(
                        f"loss_mask shape {tuple(mask.shape)} does not match input_ids shape "
                        f"{tuple(ids.shape)}"
                    )
            else:
                total_ce_tokens += float(math.prod(shift_shape))
        if total_ce_tokens <= 0.0:
            raise ValueError("Total active CE tokens across batches/loss_masks must be positive")

    # Save parameter grad flags, training mode, and KV cache flag.
    saved_req_grad: list[tuple[nn.Parameter, bool]] = [
        (p, p.requires_grad) for p in model.parameters()
    ]
    was_training = model.training
    has_use_cache = hasattr(model, "config") and hasattr(model.config, "use_cache")
    prev_use_cache = getattr(model.config, "use_cache", None) if has_use_cache else None

    for p, _ in saved_req_grad:
        p.requires_grad = False

    # Wrap all TrellisLinear modules (automatically includes DoubleHadamardTrellisLinear.inner).
    standalone_root = isinstance(model, (TrellisLinear, DoubleHadamardTrellisLinear))
    wrapped_entries: list[tuple[str, ScaleTunableTrellisLinear]] = []
    if standalone_root:
        root_wrapper = ScaleTunableTrellisLinear(model, tune_lut=tune_lut)
        wrapped_entries.append(("", root_wrapper))
        exec_model: nn.Module = root_wrapper
    else:
        targets: list[tuple[str, TrellisLinear]] = [
            (name, mod)
            for name, mod in list(model.named_modules())
            if isinstance(mod, TrellisLinear)
        ]
        if not targets:
            for p, req in saved_req_grad:
                p.requires_grad = req
            raise ValueError("No TrellisLinear modules found in model")
        for name, mod in targets:
            wrapper = ScaleTunableTrellisLinear(mod, tune_lut=tune_lut)
            _set_submodule(model, name, wrapper)
            wrapped_entries.append((name, wrapper))
        exec_model = model

    param_groups: list[dict[str, Any]] = []
    all_trainable: list[nn.Parameter] = []
    tuned_scales_count = 0
    tuned_lut_params = 0
    tuned_norm_params = 0
    tuned_layer_scalar_params = 0
    saved_norm_weights: list[tuple[nn.Parameter, torch.Tensor]] = []
    saved_scalar_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    promoted_scalar_buffers: list[tuple[nn.Module, str, torch.Tensor, nn.Parameter, bool]] = []

    for _, wrapper in wrapped_entries:
        # Scale AdamW step size to each layer's RMS scale magnitude so lr=1e-2
        # corresponds to a ~1% relative scale adjustment regardless of weight variance.
        s_rms = float(torch.sqrt(torch.mean(wrapper.tile_scales.detach() ** 2)).item())
        scale_lr = float(lr) * max(s_rms, 1e-4)
        param_groups.append({"params": [wrapper.tile_scales], "lr": scale_lr})
        all_trainable.append(wrapper.tile_scales)
        tuned_scales_count += wrapper.tile_scales.numel()

        if tune_lut and wrapper.lut_f32 is not None:
            l_rms = float(torch.sqrt(torch.mean(wrapper.lut_f32.detach() ** 2)).item())
            lut_lr = float(lr) * 0.25 * max(l_rms, 1e-4)
            param_groups.append({"params": [wrapper.lut_f32], "lr": lut_lr})
            all_trainable.append(wrapper.lut_f32)
            tuned_lut_params += wrapper.lut_f32.numel()

    if tune_norms and not standalone_root:
        norm_params = _collect_norm_weight_params(model)
        if norm_params:
            norm_lr = float(lr) * float(norm_lr_mult)
            for np_param in norm_params:
                saved_norm_weights.append((np_param, np_param.detach().clone()))
                np_param.requires_grad = True
                tuned_norm_params += np_param.numel()
            param_groups.append({"params": norm_params, "lr": norm_lr})
            all_trainable.extend(norm_params)

    if tune_layer_scalars and not standalone_root:
        scalar_params, scalar_buffers = _collect_layer_scalar_targets(model)
        scalar_trainable: list[nn.Parameter] = []
        for sp in scalar_params:
            saved_scalar_params.append((sp, sp.detach().clone()))
            sp.requires_grad = True
            scalar_trainable.append(sp)
            tuned_layer_scalar_params += sp.numel()
        for parent_mod, bname, orig_buf, persistent in scalar_buffers:
            # Temporarily promote buffer to float32 Parameter so autograd updates it cleanly.
            promoted = nn.Parameter(
                orig_buf.detach().to(dtype=torch.float32).clone(),
                requires_grad=True,
            )
            del parent_mod._buffers[bname]
            parent_mod.register_parameter(bname, promoted)
            promoted_scalar_buffers.append((parent_mod, bname, orig_buf, promoted, persistent))
            scalar_trainable.append(promoted)
            tuned_layer_scalar_params += promoted.numel()
        if scalar_trainable:
            scalar_lr = float(lr) * float(layer_scalar_lr_mult)
            param_groups.append({"params": scalar_trainable, "lr": scalar_lr})
            all_trainable.extend(scalar_trainable)

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, steps), eta_min=0.0
        )
        if steps > 1
        else None
    )

    kl_history: list[float] = []
    kl_start = 0.0
    kl_end = 0.0
    ce_start = 0.0
    ce_end = 0.0
    succeeded = False

    def _eval_metrics() -> tuple[float, float]:
        kl_acc = 0.0
        ce_acc = 0.0
        with torch.no_grad():
            for batch, ref_lp, mask, ids in zip(batch_list, ref_list, mask_list, input_ids_list):
                mb = _move_batch(batch, dev)
                logits = _forward_model(exec_model, mb)
                if use_kl:
                    assert ref_lp is not None
                    kl_sum, _ = _kl_fn(logits, ref_lp, temperature, mask)
                    kl_acc += float(kl_sum.item())
                if ce_w > 0.0:
                    assert ids is not None
                    ce_sum, _ = _ce_sum_and_count(logits, ids, mask)
                    ce_acc += float(ce_sum.item())
        kl_val = (kl_acc / total_active_tokens) if use_kl else 0.0
        ce_val = (ce_acc / total_ce_tokens) if ce_w > 0.0 else 0.0
        return kl_val, ce_val

    try:
        exec_model.eval()
        if has_use_cache:
            model.config.use_cache = False

        if steps == 0:
            kl_start, ce_start = _eval_metrics()
            kl_end = kl_start
            ce_end = ce_start
            kl_history.append(kl_start)
        else:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                step_kl = 0.0
                step_ce = 0.0

                for batch, ref_lp, mask, ids in zip(
                    batch_list, ref_list, mask_list, input_ids_list
                ):
                    mb = _move_batch(batch, dev)
                    logits = _forward_model(exec_model, mb)

                    kl_contrib: torch.Tensor | None = None
                    if use_kl:
                        assert ref_lp is not None
                        kl_sum, kl_count = _kl_fn(logits, ref_lp, temperature, mask)
                        if kl_count > 0.0:
                            kl_contrib = kl_sum / total_active_tokens
                            step_kl += float(kl_contrib.detach().item())

                    ce_contrib: torch.Tensor | None = None
                    if ce_w > 0.0:
                        assert ids is not None
                        ce_sum, ce_count = _ce_sum_and_count(logits, ids, mask)
                        if ce_count > 0.0:
                            ce_contrib = ce_sum / total_ce_tokens
                            step_ce += float(ce_contrib.detach().item())

                    loss_contrib: torch.Tensor | None = None
                    if ce_w == 0.0:
                        loss_contrib = kl_contrib
                    elif ce_w == 1.0:
                        loss_contrib = ce_contrib
                    else:
                        if kl_contrib is not None and ce_contrib is not None:
                            loss_contrib = (1.0 - ce_w) * kl_contrib + ce_w * ce_contrib
                        elif kl_contrib is not None:
                            loss_contrib = (1.0 - ce_w) * kl_contrib
                        elif ce_contrib is not None:
                            loss_contrib = ce_w * ce_contrib

                    if loss_contrib is None:
                        continue
                    loss_contrib.backward()

                if step == 0:
                    kl_start = step_kl
                    ce_start = step_ce
                kl_history.append(step_kl)

                if grad_clip is not None and grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=float(grad_clip))

                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                if verbose and (
                    step == 0 or (step + 1) == steps or (step + 1) % max(1, steps // 5) == 0
                ):
                    if ce_w > 0.0:
                        print(
                            f"  [scale_tune step {step + 1:3d}/{steps}] kl={step_kl:.6f} ce={step_ce:.6f}",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [scale_tune step {step + 1:3d}/{steps}] kl={step_kl:.6f}",
                            flush=True,
                        )

            kl_end, ce_end = _eval_metrics()
            kl_history.append(kl_end)

        succeeded = True
    finally:
        for name, wrapper in wrapped_entries:
            if succeeded:
                wrapper.sync_to_base()
            if not standalone_root:
                _set_submodule(model, name, wrapper.base)

        if promoted_scalar_buffers:
            with torch.no_grad():
                for parent_mod, bname, orig_buf, promoted, persistent in promoted_scalar_buffers:
                    del parent_mod._parameters[bname]
                    if succeeded:
                        orig_buf.copy_(
                            promoted.detach().to(device=orig_buf.device, dtype=orig_buf.dtype)
                        )
                    parent_mod.register_buffer(bname, orig_buf, persistent=persistent)

        if not succeeded and saved_norm_weights:
            with torch.no_grad():
                for np_param, orig_data in saved_norm_weights:
                    np_param.copy_(orig_data)

        if not succeeded and saved_scalar_params:
            with torch.no_grad():
                for sp_param, orig_data in saved_scalar_params:
                    sp_param.copy_(orig_data)

        for p, req in saved_req_grad:
            p.requires_grad = req
            if p.grad is not None and not req:
                p.grad = None
        if has_use_cache:
            model.config.use_cache = prev_use_cache
        model.train(was_training)

    elapsed_sec = time.perf_counter() - t0
    kl_reduction_pct = (
        ((kl_start - kl_end) / kl_start) * 100.0 if kl_start > 1e-12 else 0.0
    )

    return ScaleTuneReport(
        kl_start=kl_start,
        kl_end=kl_end,
        kl_reduction_pct=kl_reduction_pct,
        steps=steps,
        tuned_scales_count=tuned_scales_count,
        elapsed_sec=elapsed_sec,
        layers_tuned=len(wrapped_entries),
        tuned_lut_params=tuned_lut_params,
        kl_history=kl_history,
        tuned_norm_params=tuned_norm_params,
        tuned_layer_scalar_params=tuned_layer_scalar_params,
        ce_start=ce_start,
        ce_end=ce_end,
    )


DEFAULT_OVERTHINKING_MARKERS: tuple[str, ...] = (
    "Wait",
    "Hmm",
    "Alternatively",
    "Let me double check",
    "Let me double-check",
    "Let me recheck",
    "Hold on",
    "Actually",
    "Wait,",
    "Hmm,",
    "But wait",
    "On second thought",
)


def _encode_marker_ids(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    return [int(t) for t in ids]


def build_overthinking_logit_bias(
    tokenizer: Any,
    penalty: float = -0.35,
    markers: Sequence[str] | None = None,
) -> dict[int, float]:
    """Build a zero-training logit bias map penalizing hesitation/overthinking markers.

    Targets the leading token IDs of common reasoning hesitation markers (such as
    "Wait", "Hmm", "Alternatively", "Let me double check") along with single-token
    space-prefixed BPE variants so decode suppresses redundant backtracking loops
    without any model retraining.
    """
    pen = float(penalty)
    if not math.isfinite(pen) or pen > 0.0:
        raise ValueError(f"penalty must be finite and <= 0.0, got {penalty}")
    if tokenizer is None:
        return {}

    eff_markers = DEFAULT_OVERTHINKING_MARKERS if markers is None else markers
    bias: dict[int, float] = {}
    for marker in eff_markers:
        if not marker:
            continue
        ids = _encode_marker_ids(tokenizer, marker)
        if ids and ids[0] >= 0:
            bias[ids[0]] = pen
        spaced = _encode_marker_ids(tokenizer, " " + marker)
        if len(spaced) == 1 and spaced[0] >= 0:
            bias[spaced[0]] = pen
    return bias


def apply_overthinking_penalty(
    logits: torch.Tensor,
    token_ids: Sequence[int] | torch.Tensor | dict[int, float],
    penalty: float | None = None,
    in_place: bool = False,
) -> torch.Tensor:
    """Apply an additive logit penalty to hesitation-marker token IDs along the vocab dim.

    Accepts either a sequence/tensor of token IDs with a scalar ``penalty`` or a
    ``dict[int, float]`` produced by :func:`build_overthinking_logit_bias`.
    """
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got shape {tuple(logits.shape)}")
    vocab_size = int(logits.shape[-1])

    if isinstance(token_ids, dict):
        if not token_ids:
            return logits if in_place else logits.clone()
        valid_ids: list[int] = []
        valid_vals: list[float] = []
        override = float(penalty) if penalty is not None else None
        if override is not None and (not math.isfinite(override) or override > 0.0):
            raise ValueError(f"penalty must be finite and <= 0.0, got {penalty}")
        for tid, val in token_ids.items():
            itid = int(tid)
            if 0 <= itid < vocab_size:
                v = override if override is not None else float(val)
                if not math.isfinite(v) or v > 0.0:
                    raise ValueError(f"penalty must be finite and <= 0.0, got {v}")
                valid_ids.append(itid)
                valid_vals.append(v)
        if not valid_ids:
            return logits if in_place else logits.clone()
        out = logits if in_place else logits.clone()
        idx_t = torch.tensor(valid_ids, dtype=torch.long, device=out.device)
        val_t = torch.tensor(valid_vals, dtype=out.dtype, device=out.device)
        out[..., idx_t] = out[..., idx_t] + val_t
        return out

    if penalty is None:
        raise ValueError("penalty must be provided when token_ids is not a dict")
    pen = float(penalty)
    if not math.isfinite(pen) or pen > 0.0:
        raise ValueError(f"penalty must be finite and <= 0.0, got {penalty}")

    if isinstance(token_ids, torch.Tensor):
        raw_ids = token_ids.reshape(-1).to(device=logits.device, dtype=torch.long)
        valid_mask = (raw_ids >= 0) & (raw_ids < vocab_size)
        idx_t = torch.unique(raw_ids[valid_mask])
    else:
        filtered = sorted({int(t) for t in token_ids if 0 <= int(t) < vocab_size})
        if not filtered:
            return logits if in_place else logits.clone()
        idx_t = torch.tensor(filtered, dtype=torch.long, device=logits.device)

    if idx_t.numel() == 0 or pen == 0.0:
        return logits if in_place else logits.clone()
    out = logits if in_place else logits.clone()
    out[..., idx_t] = out[..., idx_t] + pen
    return out


@dataclass(slots=True)
class OnPolicyDistillConfig:
    """Configuration for U34 OnQ / OPD on-policy reasoning distillation scale recovery."""

    mode: str = "off"
    reverse_kl_weight: float = 1.0
    kl_direction: str = "reverse"
    rollout_max_new_tokens: int = 64
    rollout_temperature: float = 1.0
    on_policy_ratio: float = 1.0
    qad_ema_decay: float = 0.0
    eos_token_id: int | None = None
    pad_token_id: int = 0


@torch.no_grad()
def collect_on_policy_rollouts(
    student_model: nn.Module,
    prompt_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    *,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
    device: torch.device | str | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Generate on-policy student continuations with loss_mask strictly on generated tokens.

    Each returned batch is ``{"input_ids": [B, L_p + L_gen], "loss_mask": [B, L_p + L_gen]}``
    where ``loss_mask[:, :L_p] == 0.0`` (prompt tokens masked out) and
    ``loss_mask[:, L_p:] == 1.0`` strictly on active student-generated continuation tokens
    (and ``0.0`` on any trailing pad tokens emitted after ``eos_token_id``).
    """
    n_new = int(max_new_tokens)
    if n_new <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    temp = float(temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")

    dev = torch.device(device) if device is not None else _infer_model_device(student_model)
    was_training = student_model.training
    has_use_cache = hasattr(student_model, "config") and hasattr(student_model.config, "use_cache")
    prev_use_cache = getattr(student_model.config, "use_cache", None) if has_use_cache else None

    student_model.eval()
    if has_use_cache:
        student_model.config.use_cache = False

    rollouts: list[dict[str, torch.Tensor]] = []
    try:
        for batch in prompt_batches:
            prompt_ids = _extract_batch_input_ids(batch)
            if prompt_ids is None:
                raise ValueError(
                    "collect_on_policy_rollouts requires integer input_ids in prompt_batches"
                )
            if prompt_ids.ndim == 1:
                cur_ids = prompt_ids.unsqueeze(0).to(device=dev, dtype=torch.long)
            elif prompt_ids.ndim == 2:
                cur_ids = prompt_ids.to(device=dev, dtype=torch.long)
            else:
                raise ValueError(
                    f"prompt input_ids must be 1D or 2D, got shape {tuple(prompt_ids.shape)}"
                )

            bsz, prompt_len = int(cur_ids.shape[0]), int(cur_ids.shape[1])
            finished = torch.zeros((bsz,), dtype=torch.bool, device=dev)
            gen_masks: list[torch.Tensor] = []

            for _ in range(n_new):
                logits = _forward_model(student_model, {"input_ids": cur_ids})
                next_logits = logits[:, -1, :].to(torch.float32)
                if temp <= 0.0:
                    next_tok = torch.argmax(next_logits, dim=-1)
                else:
                    probs = F.softmax(next_logits / temp, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

                if eos_token_id is not None:
                    active = ~finished
                    tok_append = torch.where(
                        active,
                        next_tok,
                        torch.full_like(next_tok, int(pad_token_id)),
                    )
                    step_mask = active.to(torch.float32)
                    finished = finished | (next_tok == int(eos_token_id))
                else:
                    tok_append = next_tok
                    step_mask = torch.ones((bsz,), dtype=torch.float32, device=dev)

                cur_ids = torch.cat([cur_ids, tok_append.unsqueeze(1)], dim=1)
                gen_masks.append(step_mask.unsqueeze(1))

                if eos_token_id is not None and bool(finished.all().item()):
                    break

            prompt_mask = torch.zeros((bsz, prompt_len), dtype=torch.float32, device=dev)
            gen_mask_cat = torch.cat(gen_masks, dim=1)
            full_mask = torch.cat([prompt_mask, gen_mask_cat], dim=1)
            rollouts.append(
                {
                    "input_ids": cur_ids.detach().cpu().contiguous(),
                    "loss_mask": full_mask.detach().cpu().contiguous(),
                }
            )
    finally:
        if has_use_cache:
            student_model.config.use_cache = prev_use_cache
        student_model.train(was_training)

    return rollouts


def run_on_policy_scale_recovery(
    student_model: nn.Module,
    ref_model: nn.Module,
    prompt_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    config: OnPolicyDistillConfig | None = None,
    **tune_kwargs: Any,
) -> ScaleTuneReport:
    """Run U34 OnQ / OPD on-policy reasoning distillation scale recovery.

    Collects student on-policy continuations masked strictly to generated tokens,
    caches teacher reference log-probs on those trajectories, and optimizes quantized
    scales via ``tune_quantized_scales`` using reverse KL (or JSD / forward KL).
    When ``config.mode == "off"``, falls back directly to standard off-policy forward KL.
    """
    cfg = config if config is not None else OnPolicyDistillConfig(mode="opd", kl_direction="reverse")
    if cfg.mode not in ("off", "onq", "opd", "qad"):
        raise ValueError(
            f"OnPolicyDistillConfig.mode must be 'off', 'onq', 'opd', or 'qad', got {cfg.mode!r}"
        )
    if cfg.kl_direction not in ("forward", "reverse", "jsd"):
        raise ValueError(
            f"OnPolicyDistillConfig.kl_direction must be 'forward', 'reverse', or 'jsd', "
            f"got {cfg.kl_direction!r}"
        )
    if not math.isfinite(float(cfg.on_policy_ratio)) or not (0.0 <= float(cfg.on_policy_ratio) <= 1.0):
        raise ValueError(
            f"on_policy_ratio must be in [0.0, 1.0], got {cfg.on_policy_ratio}"
        )

    prompt_list = list(prompt_batches)
    if not prompt_list:
        raise ValueError("prompt_batches must be non-empty")

    kwargs = dict(tune_kwargs)
    if cfg.mode == "off":
        kl_dir = kwargs.pop("kl_direction", "forward")
        return tune_quantized_scales(
            student_model,
            prompt_list,
            ref_model=ref_model,
            kl_direction=kl_dir,
            **kwargs,
        )

    rollout_batches = collect_on_policy_rollouts(
        student_model,
        prompt_list,
        max_new_tokens=cfg.rollout_max_new_tokens,
        temperature=cfg.rollout_temperature,
        eos_token_id=cfg.eos_token_id,
        pad_token_id=cfg.pad_token_id,
    )

    if float(cfg.on_policy_ratio) < 1.0:
        n_total = len(rollout_batches)
        n_on = max(1, int(round(n_total * float(cfg.on_policy_ratio))))
        if float(cfg.on_policy_ratio) == 0.0:
            n_on = 0
        train_batches: list[Any] = list(rollout_batches[:n_on])
        for b in prompt_list[n_on:]:
            train_batches.append(b)
    else:
        train_batches = rollout_batches

    default_dir = "jsd" if (cfg.mode == "qad" and cfg.kl_direction == "forward") else cfg.kl_direction
    kl_dir = kwargs.pop("kl_direction", default_dir)
    return tune_quantized_scales(
        student_model,
        train_batches,
        ref_model=ref_model,
        kl_direction=kl_dir,
        **kwargs,
    )


