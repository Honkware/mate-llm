"""GEMV, norm, activation, trellis, NF12, FWHT, and CPTC tile ops for mate.cuda_ext."""
from __future__ import annotations

import math
import os
import struct
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .._hadamard import _fwht_torch_subspace
from ._build import _use_direct_ext, code_to_dtype, dtype_to_code, get_cuda_ext

_IH4_DP4A_MULT = 0x165667B1


# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)


@torch.library.custom_op("mate::signed_fwht", mutates_args=())
def _op_signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))


@_op_signed_fwht.register_fake
def _fake_signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


@torch.library.custom_op("mate::trellis_gemv", mutates_args=())
def _op_trellis_gemv(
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
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv.register_fake
def _fake_trellis_gemv(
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
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("mate::rmsnorm_fwht", mutates_args=())
def _op_rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_rmsnorm_fwht(
        x,
        norm_weight,
        signs_in,
        float(eps),
        int(subspace_dim),
    )


@_op_rmsnorm_fwht.register_fake
def _fake_rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    subspace_dim: int,
) -> torch.Tensor:
    padded_in = signs_in.shape[0]
    return torch.empty((*x.shape[:-1], padded_in), dtype=torch.float32, device=x.device)


@torch.library.custom_op("mate::trellis_gemv_v2", mutates_args=())
def _op_trellis_gemv_v2(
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
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv_v2(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv_v2.register_fake
def _fake_trellis_gemv_v2(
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
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("mate::trellis_gemv_tc", mutates_args=())
def _op_trellis_gemv_tc(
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
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv_tc(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv_tc.register_fake
def _fake_trellis_gemv_tc(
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
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("mate::residual_rmsnorm_fwht", mutates_args=())
def _op_residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.mate_cuda_residual_rmsnorm_fwht(
        x,
        residual,
        norm_weight,
        signs_in,
        float(eps),
        int(padded_in),
        int(subspace_dim),
        float(weight_offset),
    )


@_op_residual_rmsnorm_fwht.register_fake
def _fake_residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (*x.shape[:-1], int(padded_in))
    return (
        torch.empty(out_shape, dtype=torch.float32, device=x.device),
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("mate::residual_rmsnorm_fwht_multi", mutates_args=())
def _op_residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.mate_cuda_residual_rmsnorm_fwht_multi(
        x,
        residual,
        norm_weight,
        signs_list,
        float(eps),
        int(padded_in),
        int(subspace_dim),
        float(weight_offset),
    )


@_op_residual_rmsnorm_fwht_multi.register_fake
def _fake_residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (int(signs_list.shape[0]), *x.shape[:-1], int(padded_in))
    return (
        torch.empty(out_shape, dtype=torch.float32, device=x.device),
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("mate::swiglu_fwht", mutates_args=())
def _op_swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_swiglu_fwht(
        gate,
        up,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_swiglu_fwht.register_fake
def _fake_swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    return torch.empty((*gate.shape[:-1], int(padded_in)), dtype=torch.float32, device=gate.device)


@torch.library.custom_op("mate::gemma_postnorm_res_rmsnorm_fwht_i8", mutates_args=())
def _op_gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: Optional[torch.Tensor],
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.mate_cuda_gemma_postnorm_res_rmsnorm_fwht_i8(
        sub_out,
        residual,
        post_w,
        float(post_eps),
        float(post_off),
        layer_scalar,
        pre_w,
        float(pre_eps),
        float(pre_off),
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_gemma_postnorm_res_rmsnorm_fwht_i8.register_fake
def _fake_gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: Optional[torch.Tensor],
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_shape = (*sub_out.shape[:-1], int(padded_in))
    sc_shape = (*sub_out.shape[:-1], int(padded_in) // int(subspace_dim))
    return (
        torch.empty(out_shape, dtype=torch.int8, device=sub_out.device),
        torch.empty(sc_shape, dtype=torch.float32, device=sub_out.device),
        torch.empty_like(sub_out),
    )


@torch.library.custom_op("mate::trellis_gemv_v3", mutates_args=())
def _op_trellis_gemv_v3(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv_v3(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
        bool(poly_alu),
    )


@_op_trellis_gemv_v3.register_fake
def _fake_trellis_gemv_v3(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual, poly_alu
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("mate::trellis_gemv_v3_i8", mutates_args=())
def _op_trellis_gemv_v3_i8(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv_v3_i8(
        x_rot,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
    )


@_op_trellis_gemv_v3_i8.register_fake
def _fake_trellis_gemv_v3_i8(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("mate::trellis_gemv_tc_v3", mutates_args=())
def _op_trellis_gemv_tc_v3(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemv_tc_v3(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
    )


@_op_trellis_gemv_tc_v3.register_fake
def _fake_trellis_gemv_tc_v3(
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
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("mate::nf12_gemv", mutates_args=())
def _op_nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype_code: int = 2,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_nf12_gemv(
        x,
        low_bytes,
        meta,
        escapes,
        int(exp_base),
        int(out_features),
        int(in_features),
        bias,
        int(out_dtype_code),
    )


@_op_nf12_gemv.register_fake
def _fake_nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype_code: int = 2,
) -> torch.Tensor:
    del low_bytes, meta, escapes, exp_base, in_features, bias
    out_shape = (*x.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x.device)


@torch.library.custom_op("mate::bhsd_to_fwht", mutates_args=())
def _op_bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_bhsd_to_fwht(
        attn_bhsd,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_bhsd_to_fwht.register_fake
def _fake_bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    del signs_in, subspace_dim
    b_sz, _h, m_tok, _d = attn_bhsd.shape
    return torch.empty((b_sz, m_tok, int(padded_in)), dtype=torch.float32, device=attn_bhsd.device)


# High-level Python dispatch wrappers


def signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int = 128,
    inverse: bool = False,
) -> torch.Tensor:
    """Warp-butterfly signed FWHT on CUDA (BF16/FP16/FP32 -> FP32)."""
    return torch.ops.mate.signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))


def trellis_gemv(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """2-register warp-shuffle LUT trellis GEMV on CUDA (L=8..16, K=1..6, M=1..8+)."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float = 1e-6,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused single-launch RMSNorm + zero-pad + signs_in + warp-butterfly FWHT on CUDA."""
    return torch.ops.mate.rmsnorm_fwht(
        x,
        norm_weight,
        signs_in,
        float(eps),
        int(subspace_dim),
    )


def trellis_gemv_v2(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """SMEM-LUT + 2-stage cp.async + capped Split-K trellis GEMV v2 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv_v2(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_tc(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-spill swap-AB m16n8k16 Tensor-Core trellis GEMV for M=1..8+ on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv_tc(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm (with optional offset) + pad + signed FWHT on CUDA."""
    res_t = residual if residual is not None else torch.empty(0, device=x.device, dtype=x.dtype)
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.mate.residual_rmsnorm_fwht(
        x,
        res_t,
        norm_weight,
        signs_in,
        float(eps),
        pad_in,
        int(subspace_dim),
        float(weight_offset),
    )


def residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-shard fused residual add + RMSNorm + pad + signed FWHT on CUDA."""
    res_t = residual if residual is not None else torch.empty(0, device=x.device, dtype=x.dtype)
    pad_in = int(signs_list.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.mate.residual_rmsnorm_fwht_multi(
        x,
        res_t,
        norm_weight,
        signs_list,
        float(eps),
        pad_in,
        int(subspace_dim),
        float(weight_offset),
    )


def swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor | None,
    signs_in: torch.Tensor,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused SwiGLU + zero-pad + signed FWHT on CUDA (separate gate/up or packed gate_up)."""
    up_t = up if up is not None else torch.empty(0, device=gate.device, dtype=gate.dtype)
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.mate.swiglu_fwht(
        gate,
        up_t,
        signs_in,
        pad_in,
        int(subspace_dim),
    )


def swiglu_packed_fwht(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused packed [..., 2*I] gate_up SwiGLU + zero-pad + signed FWHT on CUDA."""
    return swiglu_fwht(gate_up, None, signs_in, padded_in=padded_in, subspace_dim=subspace_dim)


def gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: torch.Tensor | None,
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Gemma post-norm + residual + optional layer_scalar + next RMSNorm + FWHT + INT8 quant."""
    if _use_direct_ext():
        return get_cuda_ext().mate_cuda_gemma_postnorm_res_rmsnorm_fwht_i8(
            sub_out,
            residual,
            post_w,
            float(post_eps),
            float(post_off),
            layer_scalar,
            pre_w,
            float(pre_eps),
            float(pre_off),
            signs_in,
            int(padded_in),
            int(subspace_dim),
        )
    return torch.ops.mate.gemma_postnorm_res_rmsnorm_fwht_i8(
        sub_out,
        residual,
        post_w,
        float(post_eps),
        float(post_off),
        layer_scalar,
        pre_w,
        float(pre_eps),
        float(pre_off),
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


def trellis_gemv_v3(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    """Zero-weight-SMEM direct-load + precomputed/pure-ALU CPTC trellis GEMV v3 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv_v3(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
        bool(poly_alu),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_v3_i8(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """DP4A INT8 pair-LUT trellis GEMV v3.5 on CUDA (M=1, K=2..4, L<=10)."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv_v3_i8(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_tc_v3(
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
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Precomputed BF16 state_lut swap-AB m16n8k16 Tensor-Core trellis GEMV v3 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.trellis_gemv_tc_v3(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused lossless 12-bit BF16 NF12 GEMV (M=1..16) on CUDA."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, int(in_features))
    code = dtype_to_code(x.dtype if out_dtype is None else out_dtype)
    y_2d = torch.ops.mate.nf12_gemv(
        x_2d,
        low_bytes,
        meta,
        escapes,
        int(exp_base),
        int(out_features),
        int(in_features),
        bias,
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(out_features))


def bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused [B, H, M, D] -> [B, M, padded_in] transpose + pad + signs_in + FWHT on CUDA."""
    return torch.ops.mate.bhsd_to_fwht(
        attn_bhsd,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


def bhsd_to_fwht_i8(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused [B, H, M, D] -> (int8[B, M, padded_in], fp32[B, M, n_groups]) FWHT + INT8 quant."""
    ext = get_cuda_ext()
    return ext.mate_cuda_bhsd_to_fwht_i8(
        attn_bhsd, signs_in, int(padded_in), int(subspace_dim),
    )


def residual_rmsnorm_fwht_i8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
    normed_out: torch.Tensor | None = None,
    return_x_bias: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused residual add + RMSNorm + signed FWHT + INT8 quant (+ optional x_bias)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    res_t = residual if residual is not None else torch.empty(0, dtype=x.dtype, device=x.device)
    if return_x_bias and hasattr(ext, "mate_cuda_residual_rmsnorm_fwht_i8_xbias"):
        return ext.mate_cuda_residual_rmsnorm_fwht_i8_xbias(
            x,
            res_t,
            norm_weight,
            signs_in,
            float(eps),
            pad_in,
            int(subspace_dim),
            float(weight_offset),
            normed_out,
        )
    return ext.mate_cuda_residual_rmsnorm_fwht_i8(
        x, res_t, norm_weight, signs_in, float(eps), pad_in, int(subspace_dim), float(weight_offset),
        normed_out,
    )


def swiglu_packed_fwht_i8(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    return_x_bias: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused packed gate_up SwiGLU + signed FWHT + INT8 quant (+ optional x_bias)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    if return_x_bias and hasattr(ext, "mate_cuda_swiglu_packed_fwht_i8_xbias"):
        return ext.mate_cuda_swiglu_packed_fwht_i8_xbias(
            gate_up, signs_in, pad_in, int(subspace_dim),
        )
    return ext.mate_cuda_swiglu_packed_fwht_i8(
        gate_up, signs_in, pad_in, int(subspace_dim),
    )


def geglu_packed_fwht_i8(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused packed gate_up GeGLU (tanh) + signed FWHT + INT8 quant -> (x_i8, x_sc)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return ext.mate_cuda_geglu_packed_fwht_i8(
        gate_up, signs_in, pad_in, int(subspace_dim),
    )


def trellis_gemv_v3_i8_preq(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    x_bias: torch.Tensor | None = None,
    svh: torch.Tensor | None = None,
) -> torch.Tensor:
    """DP4A INT8 pair-LUT trellis GEMV directly from pre-quantized (x_i8, x_scales)."""
    ext = get_cuda_ext()
    orig_shape = x_i8.shape
    xi_1d = x_i8.reshape(-1)
    xs_1d = x_scales.reshape(-1)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = ext.mate_cuda_trellis_gemv_v3_i8_preq(
        xi_1d, xs_1d, packed, tile_scales, lut_f32,
        int(out_features), int(padded_in), int(bits), int(trellis_depth),
        int(a0), int(a1), int(subspace_dim), int(code), res_2d, x_bias, svh,
    )
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


_DEV_SM80_CACHE: dict[int, bool] = {}


def _device_is_sm80_plus(device: torch.device) -> bool:
    idx = 0 if device.index is None else int(device.index)
    cached = _DEV_SM80_CACHE.get(idx)
    if cached is None:
        cached = int(torch.cuda.get_device_capability(device)[0]) >= 8
        _DEV_SM80_CACHE[idx] = cached
    return cached


@torch.library.custom_op("mate::quantize_rotated_i8", mutates_args=())
def _op_quantize_rotated_i8(
    x_rot: torch.Tensor,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    res = ext.mate_cuda_quantize_rotated_i8(x_rot, int(subspace_dim))
    return res[0], res[1]


@_op_quantize_rotated_i8.register_fake
def _fake_quantize_rotated_i8(
    x_rot: torch.Tensor,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_groups = int(x_rot.shape[-1]) // int(subspace_dim)
    return (
        torch.empty(x_rot.shape, dtype=torch.int8, device=x_rot.device),
        torch.empty((*x_rot.shape[:-1], n_groups), dtype=torch.float32, device=x_rot.device),
    )


@torch.library.custom_op("mate::signed_fwht_i8", mutates_args=())
def _op_signed_fwht_i8(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    res = ext.mate_cuda_signed_fwht_i8(x, signs_in, int(padded_in), int(subspace_dim))
    return res[0], res[1]


@_op_signed_fwht_i8.register_fake
def _fake_signed_fwht_i8(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del signs_in
    n_groups = int(padded_in) // int(subspace_dim)
    return (
        torch.empty((*x.shape[:-1], int(padded_in)), dtype=torch.int8, device=x.device),
        torch.empty((*x.shape[:-1], n_groups), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op("mate::trellis_ih4_imma_m8", mutates_args=())
def _op_trellis_ih4_imma_m8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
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
    residual: torch.Tensor | None,
    out_dtype_code: int,
    svh: torch.Tensor | None,
    x_bias: torch.Tensor | None = None,
    kernel_mode: int = 0,
) -> torch.Tensor:
    ext = get_cuda_ext()
    if int(kernel_mode) != 0:
        return ext.mate_cuda_trellis_ih4_imma_m8(
            x_rot_i8,
            x_scales,
            packed,
            tile_scales,
            lut_f32,
            int(out_features),
            int(padded_in),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(subspace_dim),
            residual,
            int(out_dtype_code),
            svh,
            x_bias,
            int(kernel_mode),
        )
    if x_bias is not None:
        return ext.mate_cuda_trellis_ih4_imma_m8(
            x_rot_i8,
            x_scales,
            packed,
            tile_scales,
            lut_f32,
            int(out_features),
            int(padded_in),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(subspace_dim),
            residual,
            int(out_dtype_code),
            svh,
            x_bias,
        )
    return ext.mate_cuda_trellis_ih4_imma_m8(
        x_rot_i8,
        x_scales,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        residual,
        int(out_dtype_code),
        svh,
    )


@_op_trellis_ih4_imma_m8.register_fake
def _fake_trellis_ih4_imma_m8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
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
    residual: torch.Tensor | None,
    out_dtype_code: int,
    svh: torch.Tensor | None,
    x_bias: torch.Tensor | None = None,
    kernel_mode: int = 0,
) -> torch.Tensor:
    del (
        x_scales,
        packed,
        tile_scales,
        lut_f32,
        padded_in,
        bits,
        trellis_depth,
        a0,
        a1,
        subspace_dim,
        residual,
        svh,
        x_bias,
        kernel_mode,
    )
    return torch.empty(
        (*x_rot_i8.shape[:-1], int(out_features)),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot_i8.device,
    )


def has_quantize_rotated_i8() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_quantize_rotated_i8."""
    try:
        ext = get_cuda_ext()
        return hasattr(ext, "mate_cuda_quantize_rotated_i8")
    except (OSError, RuntimeError, ImportError, AttributeError):
        return False


def quantize_rotated_i8(
    x_rot: torch.Tensor,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group symmetric INT8 quantization of [..., padded_in] rotated activations."""
    sub_dim = int(subspace_dim)
    if (
        type(x_rot) is torch.Tensor
        and x_rot.is_cuda
        and sub_dim in (64, 128)
        and x_rot.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and has_quantize_rotated_i8()
    ):
        x_in = x_rot if x_rot.ndim >= 2 else x_rot.unsqueeze(0)
        if _use_direct_ext():
            q_out, sc_out = get_cuda_ext().mate_cuda_quantize_rotated_i8(x_in, sub_dim)
        else:
            q_out, sc_out = torch.ops.mate.quantize_rotated_i8(x_in, sub_dim)
        if x_rot.ndim == 1:
            return q_out.squeeze(0), sc_out.squeeze(0)
        return q_out, sc_out

    orig_shape = x_rot.shape
    padded_in = int(orig_shape[-1])
    n_groups = padded_in // sub_dim
    xg = x_rot.to(torch.float32).reshape(-1, n_groups, sub_dim)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(amax > 1e-8, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv_scales = torch.where(amax > 1e-8, 127.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    xq = torch.round(xg * inv_scales).clamp(-127.0, 127.0).to(torch.int8)
    return (
        xq.reshape(*orig_shape[:-1], padded_in).contiguous(),
        scales.squeeze(-1).reshape(*orig_shape[:-1], n_groups).contiguous(),
    )


def has_signed_fwht_i8() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_signed_fwht_i8."""
    try:
        ext = get_cuda_ext()
        return hasattr(ext, "mate_cuda_signed_fwht_i8")
    except (OSError, RuntimeError, ImportError, AttributeError):
        return False


def signed_fwht_i8(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch zero-pad + signs_in + warp-butterfly FWHT + symmetric INT8 quantizer."""
    sub_dim = int(subspace_dim)
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    if (
        type(x) is torch.Tensor
        and x.is_cuda
        and sub_dim in (64, 128)
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and has_signed_fwht_i8()
    ):
        x_in = x if x.ndim >= 2 else x.unsqueeze(0)
        if _use_direct_ext():
            q_out, sc_out = get_cuda_ext().mate_cuda_signed_fwht_i8(
                x_in, signs_in, pad_in, sub_dim
            )
        else:
            q_out, sc_out = torch.ops.mate.signed_fwht_i8(x_in, signs_in, pad_in, sub_dim)
        if x.ndim == 1:
            return q_out.squeeze(0), sc_out.squeeze(0)
        return q_out, sc_out

    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    x_2d = x.reshape(-1, in_features).to(torch.float32)
    if pad_in > in_features:
        x_2d = F.pad(x_2d, (0, pad_in - in_features))
    s_pad = signs_in[:pad_in] if signs_in.numel() > pad_in else signs_in
    x_rot = _fwht_torch_subspace(x_2d.contiguous(), s_pad, sub_dim, inverse=False)
    return quantize_rotated_i8(x_rot.reshape(*orig_shape[:-1], pad_in), subspace_dim=sub_dim)


def has_trellis_ih4_imma_m8() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_trellis_ih4_imma_m8."""
    try:
        ext = get_cuda_ext()
        return hasattr(ext, "mate_cuda_trellis_ih4_imma_m8")
    except (OSError, RuntimeError, ImportError, AttributeError):
        return False


def trellis_ih4_imma_m8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    svh: torch.Tensor | None = None,
    x_bias: torch.Tensor | None = None,
    kernel_mode: int = 0,
) -> torch.Tensor:
    """Register-unpacked Poly-ALU Swap-AB IMMA.16832 GEMV/GEMM for M=1..16."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, int(padded_in))
    m_rows = int(x_2d.shape[0])
    sc_2d = x_scales.reshape(m_rows, -1)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(m_rows, int(out_features))
    xb_2d = None
    if x_bias is not None and x_bias.numel() > 0:
        xb_2d = x_bias.reshape(m_rows, -1)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    kmode = int(kernel_mode)
    if _use_direct_ext():
        ext_fn = get_cuda_ext().mate_cuda_trellis_ih4_imma_m8
        if kmode != 0:
            y_2d = ext_fn(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
                xb_2d,
                kmode,
            )
        elif xb_2d is not None:
            y_2d = ext_fn(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
                xb_2d,
            )
        else:
            y_2d = ext_fn(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
            )
    else:
        if kmode != 0:
            y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
                xb_2d,
                kmode,
            )
        elif xb_2d is not None:
            y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
                xb_2d,
            )
        else:
            y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                x_2d,
                sc_2d,
                packed,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                res_2d,
                int(code),
                svh,
            )
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(out_features))


def has_trellis_gemv_v3_i8_batched_preq() -> bool:
    """Return True if the compiled CUDA extension exports batched M=2..16 INT8 GEMV/IMMA."""
    try:
        ext = get_cuda_ext()
        return (
            hasattr(ext, "mate_cuda_trellis_ih4_imma_m8")
            or hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_batched_preq")
            or hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_preq")
        )
    except Exception:
        return False


def trellis_gemv_v3_i8_batched_preq(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    x_bias: torch.Tensor | None = None,
    svh: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched M=2..16 Poly-ALU IMMA.16832 / DP4A INT8 trellis GEMV from pre-quantized (x_i8, x_scales)."""
    ext = get_cuda_ext()
    orig_shape = x_i8.shape
    x_2d = x_i8.reshape(-1, int(padded_in))
    m_rows = int(x_2d.shape[0])
    sc_2d = x_scales.reshape(m_rows, -1)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(m_rows, int(out_features))
    xb_2d = None
    if x_bias is not None and x_bias.numel() > 0:
        xb_2d = x_bias.reshape(m_rows, -1)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)

    ih4_mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
    has_dp4a_batched = hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_batched_preq") or hasattr(
        ext, "mate_cuda_trellis_gemv_v3_i8_preq"
    )
    batched_kernel_env = os.environ.get("MATE_BATCHED_KERNEL", "").strip().lower()
    imma_env = os.environ.get("MATE_USE_IMMA_M8", "").strip()
    imma_streamk_active = os.environ.get("MATE_IMMA_STREAMK", "").strip() != "0"
    is_b3_s128_legacy_dp4a = (
        not imma_streamk_active
        and bits == 3
        and trellis_depth == 10
        and subspace_dim == 128
        and 2 <= m_rows <= 8
        and ih4_mult == _IH4_DP4A_MULT
    )
    dp4a_supported = has_dp4a_batched and trellis_depth <= 10
    if imma_env == "1" or batched_kernel_env == "imma":
        prefer_imma = True
    elif (imma_env == "0" or batched_kernel_env in ("streamk", "batched")) and dp4a_supported:
        prefer_imma = False
    elif is_b3_s128_legacy_dp4a and dp4a_supported:
        prefer_imma = False
    else:
        prefer_imma = (m_rows >= 5) or (not dp4a_supported)
    if (
        prefer_imma
        and type(x_2d) is torch.Tensor
        and x_2d.is_cuda
        and 2 <= m_rows <= 16
        and lut_f32.numel() > 0
        and ih4_mult == _IH4_DP4A_MULT
        and bits in (3, 4)
        and (trellis_depth == 10 if bits == 3 else 6 <= trellis_depth <= 12)
        and subspace_dim in (64, 128)
        and hasattr(ext, "mate_cuda_trellis_ih4_imma_m8")
        and _device_is_sm80_plus(x_2d.device)
    ):
        n_blocks_64 = int(padded_in) // 64
        imma_xb = (
            xb_2d
            if (
                xb_2d is not None
                and xb_2d.dtype == torch.int32
                and xb_2d.numel() >= m_rows * n_blocks_64
            )
            else None
        )
        if _use_direct_ext():
            if imma_xb is not None:
                y_2d = ext.mate_cuda_trellis_ih4_imma_m8(
                    x_2d,
                    sc_2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    svh,
                    imma_xb,
                )
            else:
                y_2d = ext.mate_cuda_trellis_ih4_imma_m8(
                    x_2d,
                    sc_2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    svh,
                )
        else:
            if imma_xb is not None:
                y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                    x_2d,
                    sc_2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    svh,
                    imma_xb,
                )
            else:
                y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                    x_2d,
                    sc_2d,
                    packed,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    svh,
                )
        if len(orig_shape) <= 2:
            return y_2d
        return y_2d.reshape(*orig_shape[:-1], int(out_features))

    fn = getattr(
        ext, "mate_cuda_trellis_gemv_v3_i8_batched_preq", ext.mate_cuda_trellis_gemv_v3_i8_preq
    )
    y_2d = fn(
        x_2d, sc_2d, packed, tile_scales, lut_f32,
        int(out_features), int(padded_in), int(bits), int(trellis_depth),
        int(a0), int(a1), int(subspace_dim), int(code), res_2d, xb_2d, svh,
    )
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(out_features))


def has_trellis_gemv_v3_i8_argmax_preq() -> bool:
    """Return True if the compiled CUDA extension exports fused greedy argmax GEMV."""
    try:
        ext = get_cuda_ext()
        return hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_argmax_preq")
    except Exception:
        return False


def trellis_gemv_v3_i8_argmax_preq(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    next_token_out: torch.Tensor | None = None,
    token_id_opt: torch.Tensor | None = None,
    pos_opt: torch.Tensor | None = None,
    seq_len_opt: torch.Tensor | None = None,
    max_seq_len: int = 0,
) -> torch.Tensor:
    """Fused DP4A INT8 trellis GEMV + greedy argmax + optional step advance (zero logit HBM)."""
    ext = get_cuda_ext()
    xi_1d = x_i8.reshape(-1)
    xs_1d = x_scales.reshape(-1)
    return ext.mate_cuda_trellis_gemv_v3_i8_argmax_preq(
        xi_1d, xs_1d, packed, tile_scales, lut_f32,
        int(out_features), int(padded_in), int(bits), int(trellis_depth),
        int(a0), int(a1), int(subspace_dim),
        next_token_out, token_id_opt, pos_opt, seq_len_opt, int(max_seq_len),
    )


@torch.library.custom_op("mate::trellis_gemm_t2tc", mutates_args=())
def _op_trellis_gemm_t2tc(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    residual: torch.Tensor | None,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    out_dtype_code: int,
    use_nvfp4_sm120a: bool = False,
    deterministic: bool = False,
    fp4_act_mode: int = 0,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_trellis_gemm_t2tc(
        x_rot_i8,
        x_scales,
        packed_u32,
        tile_scales,
        lut_f32,
        residual,
        int(out_features),
        int(padded_in),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(out_dtype_code),
        bool(use_nvfp4_sm120a),
        bool(deterministic),
        int(fp4_act_mode),
    )


@_op_trellis_gemm_t2tc.register_fake
def _fake_trellis_gemm_t2tc(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    residual: torch.Tensor | None,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    out_dtype_code: int,
    use_nvfp4_sm120a: bool = False,
    deterministic: bool = False,
    fp4_act_mode: int = 0,
) -> torch.Tensor:
    del (
        x_scales,
        packed_u32,
        tile_scales,
        lut_f32,
        residual,
        padded_in,
        subspace_dim,
        bits,
        trellis_depth,
        a0,
        a1,
        use_nvfp4_sm120a,
        deterministic,
        fp4_act_mode,
    )
    out_shape = (*x_rot_i8.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(int(out_dtype_code)), device=x_rot_i8.device)


@torch.library.custom_op("mate::head_sample_trellis", mutates_args=())
def _op_head_sample_trellis(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    temperature: float,
    top_k: int,
    top_p: float,
    rng_seeds_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    res = ext.mate_cuda_head_sample_trellis(
        x_rot_i8,
        x_scales,
        packed_u32,
        tile_scales,
        lut_f32,
        int(vocab_size),
        int(padded_in),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        float(temperature),
        int(top_k),
        float(top_p),
        rng_seeds_i64,
        None,
        None,
    )
    return res[0], res[1]


@_op_head_sample_trellis.register_fake
def _fake_head_sample_trellis(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    temperature: float,
    top_k: int,
    top_p: float,
    rng_seeds_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        x_scales,
        packed_u32,
        tile_scales,
        lut_f32,
        vocab_size,
        subspace_dim,
        bits,
        trellis_depth,
        a0,
        a1,
        temperature,
        top_k,
        top_p,
        rng_seeds_i64,
    )
    batch_m = x_rot_i8.numel() // int(padded_in)
    return (
        torch.empty((batch_m,), dtype=torch.int64, device=x_rot_i8.device),
        torch.empty((batch_m,), dtype=torch.float32, device=x_rot_i8.device),
    )


def trellis_gemm_t2tc(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    use_nvfp4_sm120a: bool = False,
    deterministic: bool = False,
    fp4_act_mode: int = 0,
    split_e2m1: bool = False,
) -> torch.Tensor:
    """Direct-to-register Trellis-to-TensorCore GEMM (IMMA.16832 / sm_120a NVFP4) for M >= 1."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, int(padded_in))
    m_rows = int(x_2d.shape[0])
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(-1, n_groups)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, int(out_features))
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    eff_use_nvfp4 = bool(use_nvfp4_sm120a or split_e2m1)
    eff_fp4_act_mode = 3 if (split_e2m1 and int(fp4_act_mode) == 0) else int(fp4_act_mode)

    ih4_mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
    if (
        type(x_rot_i8) is torch.Tensor
        and x_rot_i8.is_cuda
        and 2 <= m_rows <= 16
        and not deterministic
        and not eff_use_nvfp4
        and eff_fp4_act_mode == 0
        and os.environ.get("MATE_FORCE_T2TC", "0") != "1"
        and bits in (3, 4)
        and (trellis_depth == 10 if bits == 3 else 6 <= trellis_depth <= 12)
        and subspace_dim in (64, 128)
        and lut_f32.numel() > 0
        and ih4_mult == _IH4_DP4A_MULT
        and _device_is_sm80_plus(x_2d.device)
    ):
        ext = get_cuda_ext()
        has_dp4a_batched = hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_batched_preq") or hasattr(
            ext, "mate_cuda_trellis_gemv_v3_i8_preq"
        )
        batched_kernel_env = os.environ.get("MATE_BATCHED_KERNEL", "").strip().lower()
        imma_env = os.environ.get("MATE_USE_IMMA_M8", "").strip()
        imma_streamk_active = os.environ.get("MATE_IMMA_STREAMK", "").strip() != "0"
        dp4a_supported = has_dp4a_batched and trellis_depth <= 10
        if imma_env == "1" or batched_kernel_env == "imma":
            prefer_imma = True
        elif (imma_env == "0" or batched_kernel_env in ("streamk", "batched")) and dp4a_supported:
            prefer_imma = False
        elif dp4a_supported and (
            m_rows <= 4
            or (
                not imma_streamk_active
                and bits == 3
                and trellis_depth == 10
                and subspace_dim == 128
                and m_rows <= 8
            )
        ):
            prefer_imma = False
        else:
            prefer_imma = True
        if not prefer_imma and dp4a_supported:
            fn = getattr(
                ext,
                "mate_cuda_trellis_gemv_v3_i8_batched_preq",
                ext.mate_cuda_trellis_gemv_v3_i8_preq,
            )
            y_2d = fn(
                x_2d,
                xs_2d,
                packed_u32,
                tile_scales,
                lut_f32,
                int(out_features),
                int(padded_in),
                int(bits),
                int(trellis_depth),
                int(a0),
                int(a1),
                int(subspace_dim),
                int(code),
                res_2d,
                None,
                None,
            )
            if len(orig_shape) == 2:
                return y_2d
            return y_2d.reshape(*orig_shape[:-1], int(out_features))
        if hasattr(ext, "mate_cuda_trellis_ih4_imma_m8"):
            if _use_direct_ext():
                y_2d = ext.mate_cuda_trellis_ih4_imma_m8(
                    x_2d,
                    xs_2d,
                    packed_u32,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    None,
                )
            else:
                y_2d = torch.ops.mate.trellis_ih4_imma_m8(
                    x_2d,
                    xs_2d,
                    packed_u32,
                    tile_scales,
                    lut_f32,
                    int(out_features),
                    int(padded_in),
                    int(bits),
                    int(trellis_depth),
                    int(a0),
                    int(a1),
                    int(subspace_dim),
                    res_2d,
                    int(code),
                    None,
                )
            if len(orig_shape) == 2:
                return y_2d
            return y_2d.reshape(*orig_shape[:-1], int(out_features))

    if _use_direct_ext():
        y_2d = get_cuda_ext().mate_cuda_trellis_gemm_t2tc(
            x_2d,
            xs_2d,
            packed_u32,
            tile_scales,
            lut_f32,
            res_2d,
            int(out_features),
            int(padded_in),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(code),
            eff_use_nvfp4,
            bool(deterministic),
            eff_fp4_act_mode,
        )
    else:
        y_2d = torch.ops.mate.trellis_gemm_t2tc(
            x_2d,
            xs_2d,
            packed_u32,
            tile_scales,
            lut_f32,
            res_2d,
            int(out_features),
            int(padded_in),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(code),
            eff_use_nvfp4,
            bool(deterministic),
            eff_fp4_act_mode,
        )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(out_features))


def head_sample_trellis(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed_u32: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    rng_seeds_i64: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
    out_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-split fused CPTC-TQIR lm_head + top-k/top-p/DICE sampler without [M, V] HBM buffer."""
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, int(padded_in))
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(-1, n_groups)
    batch_m = int(x_2d.shape[0])
    seeds = (
        rng_seeds_i64
        if rng_seeds_i64 is not None
        else torch.zeros((batch_m,), dtype=torch.int64, device=x_2d.device)
    )
    if _use_direct_ext() or out_tokens is not None or out_probs is not None:
        res = get_cuda_ext().mate_cuda_head_sample_trellis(
            x_2d,
            xs_2d,
            packed_u32,
            tile_scales,
            lut_f32,
            int(vocab_size),
            int(padded_in),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            float(temperature),
            int(top_k),
            float(top_p),
            seeds,
            out_tokens,
            out_probs,
        )
        return res[0], res[1]
    return torch.ops.mate.head_sample_trellis(
        x_2d,
        xs_2d,
        packed_u32,
        tile_scales,
        lut_f32,
        int(vocab_size),
        int(padded_in),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        float(temperature),
        int(top_k),
        float(top_p),
        seeds,
    )


def cptc_encode_tiles(
    tiles: torch.Tensor,
    state_vals: torch.Tensor,
    bits: int,
    trellis_depth: int,
    d_col: torch.Tensor | None = None,
    h_out: torch.Tensor | None = None,
    subspace_dim: int = 128,
    n_groups: int = 1,
    scale_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native CUDA 2-pass exact tail-biting Viterbi CPTC tile encoder."""
    ext = get_cuda_ext()
    return ext.mate_cuda_cptc_encode_tiles(
        tiles,
        state_vals,
        int(bits),
        int(trellis_depth),
        d_col,
        h_out,
        int(subspace_dim),
        int(n_groups),
        int(scale_iters),
    )


def cptc_decode_tiles(
    packed: torch.Tensor,
    scales: torch.Tensor,
    state_vals: torch.Tensor,
    bits: int,
    trellis_depth: int,
) -> torch.Tensor:
    """Native CUDA sliding-window CPTC tail-biting tile decoder."""
    ext = get_cuda_ext()
    return ext.mate_cuda_cptc_decode_tiles(
        packed, scales, state_vals, int(bits), int(trellis_depth),
    )


# Two-Term Residual FP4 activation quantization reference (matches sm_120a T2TC)

_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _f32_to_e2m1_nibbles(x: torch.Tensor) -> torch.Tensor:
    sign = (x < 0.0).to(torch.uint8) << 3
    a = x.abs()
    mag = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    return sign | mag


def _e2m1_nibbles_to_f32(nib: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_MAGS, dtype=torch.float32, device=nib.device)
    vals = lut[(nib & 7).to(torch.int64)]
    return torch.where((nib & 8) != 0, -vals, vals)


def _f32_to_ue4m3(v: torch.Tensor) -> torch.Tensor:
    vf = v.to(torch.float32)
    u = vf.contiguous().view(torch.int32)
    exp = ((u >> 23) & 0xFF) - 120
    sub_m = torch.round(vf * 512.0).clamp(0.0, 7.0).to(torch.int32)
    mant = ((u >> 20) & 7) + ((u >> 19) & 1)
    carry = mant >= 8
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    exp_adj = torch.where(carry, exp + 1, exp)
    norm_code = ((exp_adj << 3) | mant).clamp(0, 0x7E)
    code = torch.where(exp <= 0, sub_m, norm_code)
    code = torch.where(vf <= 0.0, torch.zeros_like(code), code)
    code = torch.where(vf >= 448.0, torch.full_like(code, 0x7E), code)
    return code.to(torch.uint8)


def _ue4m3_to_f32(s: torch.Tensor) -> torch.Tensor:
    si = s.to(torch.int32)
    e = (si >> 3) & 0xF
    m = si & 7
    sub = m.to(torch.float32) * (1.0 / 512.0)
    fbits = ((e + 120) << 23) | (m << 20)
    norm = fbits.contiguous().view(torch.float32)
    return torch.where(e == 0, sub, norm)


def quantize_two_term_fp4_act(
    x: torch.Tensor,
    group_size: int = 128,
) -> dict[str, torch.Tensor | int]:
    """Quantize activations to Two-Term Residual FP4 (x ~= x_hi_fp4 + x_lo_fp4) with UE4M3 scales."""
    if x.shape[-1] % 16 != 0:
        raise ValueError(f"last dim must be divisible by 16, got {x.shape[-1]}")
    orig_shape = tuple(x.shape)
    k_dim = int(orig_shape[-1])
    g_sz = int(group_size) if (k_dim % int(group_size) == 0) else k_dim
    x_2d = x.to(torch.float32).reshape(-1, k_dim)
    batch_m = int(x_2d.shape[0])
    n_groups = k_dim // g_sz

    xg = x_2d.reshape(batch_m, n_groups, g_sz)
    g_amax = xg.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.where(g_amax > 1e-8, g_amax * (1.0 / 127.0), torch.ones_like(g_amax))
    inv_g = torch.where(g_amax > 1e-8, 127.0 / g_amax.clamp(min=1e-8), torch.zeros_like(g_amax))
    x_norm = (xg * inv_g).reshape(batch_m, k_dim // 16, 16)

    amax_hi = x_norm.abs().amax(dim=-1)
    s_hi_u8 = _f32_to_ue4m3((amax_hi * (1.0 / 6.0)).clamp(min=1.0 / 512.0))
    s_hi_f = _ue4m3_to_f32(s_hi_u8)
    q_hi = _f32_to_e2m1_nibbles(x_norm / s_hi_f.unsqueeze(-1).clamp(min=1e-6))
    x_hi = _e2m1_nibbles_to_f32(q_hi) * s_hi_f.unsqueeze(-1)

    res = x_norm - x_hi
    amax_lo = res.abs().amax(dim=-1)
    s_lo_u8 = _f32_to_ue4m3((amax_lo * (1.0 / 6.0)).clamp(min=1.0 / 512.0))
    s_lo_f = _ue4m3_to_f32(s_lo_u8)
    q_lo = _f32_to_e2m1_nibbles(res / s_lo_f.unsqueeze(-1).clamp(min=1e-6))

    q_hi_packed = (q_hi[..., 0::2] | (q_hi[..., 1::2] << 4)).reshape(*orig_shape[:-1], k_dim // 2)
    q_lo_packed = (q_lo[..., 0::2] | (q_lo[..., 1::2] << 4)).reshape(*orig_shape[:-1], k_dim // 2)
    return {
        "q_hi": q_hi_packed.contiguous(),
        "s_hi": s_hi_u8.reshape(*orig_shape[:-1], k_dim // 16).contiguous(),
        "q_lo": q_lo_packed.contiguous(),
        "s_lo": s_lo_u8.reshape(*orig_shape[:-1], k_dim // 16).contiguous(),
        "group_scales": g_scale.squeeze(-1).reshape(*orig_shape[:-1], n_groups).contiguous(),
        "group_size": g_sz,
    }


def dequantize_two_term_fp4_act(
    q_hi: torch.Tensor,
    s_hi: torch.Tensor,
    q_lo: torch.Tensor,
    s_lo: torch.Tensor,
    group_scales: torch.Tensor,
    group_size: int = 128,
    include_residual: bool = True,
) -> torch.Tensor:
    """Reconstruct FP32 activations from Two-Term Residual FP4 representation."""
    orig_prefix = tuple(q_hi.shape[:-1])
    k_dim = int(q_hi.shape[-1]) * 2
    qh = q_hi.reshape(-1, k_dim // 16, 8)
    nib_hi = torch.stack([qh & 0xF, (qh >> 4) & 0xF], dim=-1).reshape(-1, k_dim // 16, 16)
    x_rec = _e2m1_nibbles_to_f32(nib_hi) * _ue4m3_to_f32(s_hi.reshape(-1, k_dim // 16)).unsqueeze(-1)
    if include_residual:
        ql = q_lo.reshape(-1, k_dim // 16, 8)
        nib_lo = torch.stack([ql & 0xF, (ql >> 4) & 0xF], dim=-1).reshape(-1, k_dim // 16, 16)
        x_lo = _e2m1_nibbles_to_f32(nib_lo) * _ue4m3_to_f32(s_lo.reshape(-1, k_dim // 16)).unsqueeze(-1)
        x_rec = x_rec + x_lo
    n_groups = k_dim // int(group_size)
    x_rec = x_rec.reshape(-1, n_groups, int(group_size)) * group_scales.reshape(-1, n_groups, 1)
    return x_rec.reshape(*orig_prefix, k_dim)


# Bit-Exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head


def has_screened_head_ops() -> bool:
    """Return True if the compiled CUDA extension exports screened LM-head ops."""
    try:
        ext = get_cuda_ext()
        return (
            hasattr(ext, "mate_cuda_build_screened_head_index")
            and hasattr(ext, "mate_cuda_screened_head_argmax_i8")
            and hasattr(ext, "mate_cuda_screened_head_topk_i8")
        )
    except Exception:
        return False


def _f32_to_fp16_round_up_nonneg(x: torch.Tensor) -> torch.Tensor:
    x_pos = x.to(torch.float32).clamp(min=0.0)
    h = x_pos.to(torch.float16)
    need_up = (h.to(torch.float32) < x_pos) & torch.isfinite(h)
    if bool(need_up.any().item()):
        bits_i32 = h.view(torch.int16).to(torch.int32) & 0xFFFF
        inc = torch.where(need_up & (bits_i32 < 0x7BFF), bits_i32 + 1, bits_i32)
        h = inc.to(torch.int16).view(torch.float16)
    return h


def _decode_trellis_rows_dp4a_ref(
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    row_indices: torch.Tensor,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode only the requested row_indices into exact DP4A (w_i8, w_scale)."""
    device = packed.device
    tile_rows = 256 // int(subspace_dim)
    n_groups = int(padded_in) // int(subspace_dim)
    bpt = (256 * int(bits)) // 8
    m_bits = int(trellis_depth) - int(bits)
    total_bits = 256 * int(bits)
    mask = (1 << int(trellis_depth)) - 1

    rows_i64 = row_indices.to(device=device, dtype=torch.int64)
    p_ids = rows_i64 // tile_rows
    rr_ids = rows_i64 % tile_rows
    uniq_p, inv_p = torch.unique(p_ids, sorted=True, return_inverse=True)
    n_uniq_p = int(uniq_p.numel())

    packed_u8 = packed.contiguous().view(torch.uint8)
    ts_flat = tile_scales.contiguous().reshape(-1).to(torch.float32)
    lut_c = lut_f32.contiguous().to(device=device, dtype=torch.float32)

    g_offs = torch.arange(n_groups, device=device, dtype=torch.int64)
    tile_ids = (uniq_p.unsqueeze(1) * n_groups + g_offs.unsqueeze(0)).reshape(-1)
    byte_offs = torch.arange(bpt, device=device, dtype=torch.int64)
    tile_bytes = packed_u8[tile_ids.unsqueeze(1) * bpt + byte_offs.unsqueeze(0)].to(torch.int64)
    ext = torch.cat([tile_bytes, tile_bytes[:, :3]], dim=1)

    bit_starts = (torch.arange(256, device=device, dtype=torch.int64) * int(bits) - m_bits) % total_bits
    byte_idx = bit_starts >> 3
    bit_off = bit_starts & 7
    w0 = ext[:, byte_idx]
    w1 = ext[:, byte_idx + 1]
    w2 = ext[:, byte_idx + 2]
    q = ((w0 | (w1 << 8) | (w2 << 16)) >> bit_off) & mask

    lut0 = float(lut_c[0].item())
    is_ih4 = lut0 > 0.0
    max_abs = 510.0 if is_ih4 else max(abs(lut0), 1e-6)
    inv_w = 127.0 / max_abs
    w_code_scale = ((510.0 / 127.0) * lut0) if is_ih4 else (max_abs / 127.0)

    if is_ih4:
        mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        vals = s.to(torch.float32) - 510.0
    else:
        x0 = ((q * (int(a0) & 0xFFFF)) & 0xFFFF) >> 10
        x1 = ((q * (int(a1) & 0xFFFF)) & 0xFFFF) >> 10
        idx = x0 + x1
        neg = idx >= 64
        fold = torch.where(neg, 126 - idx, idx)
        vals = lut_c[fold]
        vals = torch.where(neg, -vals, vals)

    w_i8_tiles = torch.round(vals * inv_w).clamp(-127.0, 127.0).to(torch.int8)
    w_i8_tiles = w_i8_tiles.reshape(n_uniq_p, n_groups, tile_rows, int(subspace_dim))
    w_sc_tiles = (ts_flat[tile_ids] * w_code_scale).reshape(n_uniq_p, n_groups)

    w_i8_rows = w_i8_tiles[inv_p, :, rr_ids, :]
    w_sc_rows = w_sc_tiles[inv_p, :]
    return w_i8_rows, w_sc_rows


def _pack_coarse_plane_from_weights_ref(
    w_eff: torch.Tensor,
    subspace_dim: int,
    coarse_bits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size, padded_in = int(w_eff.shape[0]), int(w_eff.shape[1])
    n_groups = padded_in // int(subspace_dim)
    wg = w_eff.to(torch.float32).reshape(vocab_size, n_groups, int(subspace_dim))

    if int(coarse_bits) == 2:
        rms = torch.sqrt((wg * wg).mean(dim=-1, keepdim=True))
        s = rms * 0.4979
        q = torch.empty_like(wg)
        for _ in range(2):
            t2 = 2.0 * s
            q = torch.where(
                wg < -t2,
                torch.full_like(wg, -3.0),
                torch.where(
                    wg < 0.0,
                    torch.full_like(wg, -1.0),
                    torch.where(wg < t2, torch.full_like(wg, 1.0), torch.full_like(wg, 3.0)),
                ),
            )
            num = (wg * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
            s = (num / den).clamp(min=0.0)
        s_fp16 = s.squeeze(-1).to(torch.float16)
        s_eff = s_fp16.to(torch.float32).unsqueeze(-1)
        diff = wg - q * s_eff
        err_l2 = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=0.0))
        err_fp16 = _f32_to_fp16_round_up_nonneg(err_l2)

        codes = ((q.to(torch.int32) + 3) >> 1).to(torch.uint8).reshape(vocab_size, padded_in // 4, 4)
        packed_coarse = (
            codes[:, :, 0]
            | (codes[:, :, 1] << 2)
            | (codes[:, :, 2] << 4)
            | (codes[:, :, 3] << 6)
        ).contiguous()
        return packed_coarse, s_fp16.contiguous(), err_fp16.contiguous()

    if int(coarse_bits) == 1:
        pos = wg >= 0.0
        q = torch.where(pos, torch.ones_like(wg), -torch.ones_like(wg))
        s = wg.abs().mean(dim=-1)
        s_fp16 = s.to(torch.float16)
        s_eff = s_fp16.to(torch.float32).unsqueeze(-1)
        diff = wg - q * s_eff
        err_l2 = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=0.0))
        err_fp16 = _f32_to_fp16_round_up_nonneg(err_l2)

        bits_u8 = pos.to(torch.uint8).reshape(vocab_size, padded_in // 8, 8)
        packed_coarse = (
            bits_u8[:, :, 0]
            | (bits_u8[:, :, 1] << 1)
            | (bits_u8[:, :, 2] << 2)
            | (bits_u8[:, :, 3] << 3)
            | (bits_u8[:, :, 4] << 4)
            | (bits_u8[:, :, 5] << 5)
            | (bits_u8[:, :, 6] << 6)
            | (bits_u8[:, :, 7] << 7)
        ).contiguous()
        return packed_coarse, s_fp16.contiguous(), err_fp16.contiguous()

    raise ValueError(f"coarse_bits must be 1 or 2, got {coarse_bits}")


def _unpack_coarse_plane_i8_ref(
    coarse_packed: torch.Tensor,
    padded_in: int,
    coarse_bits: int,
) -> torch.Tensor:
    vocab_size = int(coarse_packed.shape[0])
    cp = coarse_packed.contiguous()
    if int(coarse_bits) == 2:
        c0 = (cp & 3).to(torch.int8) * 2 - 3
        c1 = ((cp >> 2) & 3).to(torch.int8) * 2 - 3
        c2 = ((cp >> 4) & 3).to(torch.int8) * 2 - 3
        c3 = ((cp >> 6) & 3).to(torch.int8) * 2 - 3
        return torch.stack([c0, c1, c2, c3], dim=-1).reshape(vocab_size, int(padded_in))
    if int(coarse_bits) == 1:
        shifts = torch.arange(8, device=cp.device, dtype=torch.uint8)
        bits_t = ((cp.unsqueeze(-1) >> shifts) & 1).to(torch.int8) * 2 - 1
        return bits_t.reshape(vocab_size, int(padded_in))
    raise ValueError(f"coarse_bits must be 1 or 2, got {coarse_bits}")


def _apply_softcap_ref(z: torch.Tensor, softcap: float) -> torch.Tensor:
    if softcap > 0.0:
        return torch.tanh(z / float(softcap)) * float(softcap)
    return z


def compute_screened_head_intervals_ref(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    coarse_packed: torch.Tensor,
    coarse_scales: torch.Tensor,
    err_norms: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
    coarse_bits: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Stage-1 (s_coarse, lb, ub) Cauchy-Schwarz intervals in PyTorch."""
    x_2d = x_i8 if x_i8.ndim == 2 else x_i8.reshape(-1, int(padded_in))
    batch_m = int(x_2d.shape[0])
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = (x_scales if x_scales.ndim == 2 else x_scales.reshape(batch_m, n_groups)).to(torch.float32)

    xg_i32 = x_2d.reshape(batch_m, n_groups, int(subspace_dim)).to(torch.int32)
    x_norms = torch.sqrt((xg_i32 * xg_i32).sum(dim=-1).to(torch.float32)) * xs_2d.abs()

    vocab_size = int(coarse_packed.shape[0])
    qc_i32 = _unpack_coarse_plane_i8_ref(coarse_packed, int(padded_in), int(coarse_bits)).reshape(
        vocab_size, n_groups, int(subspace_dim)
    ).to(torch.int32)
    cs_f32 = coarse_scales.reshape(vocab_size, n_groups).to(torch.float32)
    en_f32 = err_norms.reshape(vocab_size, n_groups).to(torch.float32)

    s_coarse_list: list[torch.Tensor] = []
    rad_list: list[torch.Tensor] = []
    for m in range(batch_m):
        idot = (qc_i32 * xg_i32[m].unsqueeze(0)).sum(dim=-1).to(torch.float32)
        sc = (idot * (cs_f32 * xs_2d[m].unsqueeze(0))).sum(dim=-1)
        rad = (en_f32 * x_norms[m].unsqueeze(0)).sum(dim=-1)
        s_coarse_list.append(sc)
        rad_list.append(rad)

    s_coarse = torch.stack(s_coarse_list, dim=0)
    rad = torch.stack(rad_list, dim=0)
    rad_safe = rad * (1.0 + 1e-5) + 1e-5 * (s_coarse.abs() + 1.0)
    lb = s_coarse - rad_safe
    ub = s_coarse + rad_safe
    return s_coarse, lb, ub


def _exact_dp4a_scores_for_rows_ref(
    x_i8_row: torch.Tensor,
    x_scales_row: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    row_indices: torch.Tensor,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
) -> torch.Tensor:
    n_groups = int(padded_in) // int(subspace_dim)
    w_i8, w_sc = _decode_trellis_rows_dp4a_ref(
        packed, tile_scales, lut_f32, row_indices,
        int(padded_in), int(bits), int(trellis_depth), int(a0), int(a1), int(subspace_dim),
    )
    xg = x_i8_row.reshape(n_groups, int(subspace_dim)).to(torch.int32)
    idot = (w_i8.to(torch.int32) * xg.unsqueeze(0)).sum(dim=-1).to(torch.float32)
    return (idot * (w_sc * x_scales_row.to(torch.float32).unsqueeze(0))).sum(dim=-1)


def _sort_candidates_tiebreak(
    vals: torch.Tensor,
    idxs: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select exact top-k descending by value, breaking ties by smaller row index."""
    order = sorted(
        range(int(vals.numel())),
        key=lambda i: (-float(vals[i].item()), int(idxs[i].item())),
    )[: int(k)]
    sel_v = torch.tensor([float(vals[i].item()) for i in order], dtype=torch.float32, device=vals.device)
    sel_i = torch.tensor([int(idxs[i].item()) for i in order], dtype=torch.int64, device=vals.device)
    return sel_v, sel_i


def build_screened_head_index(
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    coarse_bits: int = 2,
) -> dict[str, torch.Tensor | int]:
    """Build coarse 2-bit/1-bit plane + FP16 scales + rounded-up FP16 Cauchy-Schwarz err_norms."""
    if packed.is_cuda and has_screened_head_ops():
        ext = get_cuda_ext()
        cp, cs, en = ext.mate_cuda_build_screened_head_index(
            packed,
            tile_scales,
            lut_f32,
            int(vocab_size),
            int(padded_in),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(subspace_dim),
            int(coarse_bits),
        )
        return {
            "coarse_packed": cp,
            "coarse_scales": cs,
            "err_norms": en,
            "coarse_bits": int(coarse_bits),
            "subspace_dim": int(subspace_dim),
            "vocab_size": int(vocab_size),
            "padded_in": int(padded_in),
        }

    all_rows = torch.arange(int(vocab_size), device=packed.device, dtype=torch.int64)
    w_i8, w_sc = _decode_trellis_rows_dp4a_ref(
        packed, tile_scales, lut_f32, all_rows,
        int(padded_in), int(bits), int(trellis_depth), int(a0), int(a1), int(subspace_dim),
    )
    w_eff = (w_i8.to(torch.float32) * w_sc.unsqueeze(-1)).reshape(int(vocab_size), int(padded_in))
    cp, cs, en = _pack_coarse_plane_from_weights_ref(w_eff, int(subspace_dim), int(coarse_bits))
    return {
        "coarse_packed": cp,
        "coarse_scales": cs,
        "err_norms": en,
        "coarse_bits": int(coarse_bits),
        "subspace_dim": int(subspace_dim),
        "vocab_size": int(vocab_size),
        "padded_in": int(padded_in),
    }


def screened_head_topk_i8(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    coarse_packed: torch.Tensor,
    coarse_scales: torch.Tensor,
    err_norms: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    k: int = 1,
    subspace_dim: int = 128,
    coarse_bits: int = 2,
    final_logit_softcapping: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head top-K."""
    x_2d = x_i8 if x_i8.ndim == 2 else x_i8.reshape(-1, int(padded_in))
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(-1, n_groups)

    if x_2d.is_cuda and has_screened_head_ops():
        ext = get_cuda_ext()
        res = ext.mate_cuda_screened_head_topk_i8(
            x_2d,
            xs_2d,
            packed,
            tile_scales,
            lut_f32,
            coarse_packed,
            coarse_scales,
            err_norms,
            int(vocab_size),
            int(padded_in),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(k),
            int(subspace_dim),
            int(coarse_bits),
            float(final_logit_softcapping),
        )
        return res[0], res[1], res[2]

    batch_m = int(x_2d.shape[0])
    k_eff = min(int(k), int(vocab_size))
    softcap = float(final_logit_softcapping)

    s_coarse, lb, ub = compute_screened_head_intervals_ref(
        x_2d, xs_2d, coarse_packed, coarse_scales, err_norms,
        int(padded_in), int(subspace_dim), int(coarse_bits),
    )

    out_vals = torch.empty((batch_m, k_eff), dtype=torch.float32, device=x_2d.device)
    out_idxs = torch.empty((batch_m, k_eff), dtype=torch.int64, device=x_2d.device)
    cand_counts = torch.empty((batch_m,), dtype=torch.int32, device=x_2d.device)

    for m in range(batch_m):
        kth_lb = float(torch.topk(lb[m], k_eff, largest=True).values[-1].item())
        seed_idxs = torch.topk(s_coarse[m], k_eff, largest=True).indices
        seed_exact = _exact_dp4a_scores_for_rows_ref(
            x_2d[m], xs_2d[m], packed, tile_scales, lut_f32, seed_idxs,
            int(padded_in), int(bits), int(trellis_depth), int(a0), int(a1), int(subspace_dim),
        )
        thresh = max(kth_lb, float(seed_exact.min().item()))
        if softcap > 0.0:
            th_eff = float(_apply_softcap_ref(torch.tensor(thresh, dtype=torch.float32), softcap).item())
            survive_mask = _apply_softcap_ref(ub[m], softcap) >= th_eff
        else:
            survive_mask = ub[m] >= thresh

        cand_rows = torch.nonzero(survive_mask, as_tuple=False).reshape(-1)
        if cand_rows.numel() == 0:
            cand_rows = seed_idxs
        cand_counts[m] = int(cand_rows.numel())

        cand_scores = _exact_dp4a_scores_for_rows_ref(
            x_2d[m], xs_2d[m], packed, tile_scales, lut_f32, cand_rows,
            int(padded_in), int(bits), int(trellis_depth), int(a0), int(a1), int(subspace_dim),
        )
        cand_scores = _apply_softcap_ref(cand_scores, softcap)
        tv, ti = _sort_candidates_tiebreak(cand_scores, cand_rows, k_eff)
        out_vals[m] = tv
        out_idxs[m] = ti

    return out_vals, out_idxs, cand_counts


def screened_head_argmax_i8(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    coarse_packed: torch.Tensor,
    coarse_scales: torch.Tensor,
    err_norms: torch.Tensor,
    vocab_size: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    coarse_bits: int = 2,
    final_logit_softcapping: float = 0.0,
    next_token_out: torch.Tensor | None = None,
    token_id_opt: torch.Tensor | None = None,
    pos_opt: torch.Tensor | None = None,
    seq_len_opt: torch.Tensor | None = None,
    max_seq_len: int = 0,
    cand_counts_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head argmax."""
    x_2d = x_i8 if x_i8.ndim == 2 else x_i8.reshape(-1, int(padded_in))
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(-1, n_groups)

    if x_2d.is_cuda and has_screened_head_ops():
        ext = get_cuda_ext()
        return ext.mate_cuda_screened_head_argmax_i8(
            x_2d,
            xs_2d,
            packed,
            tile_scales,
            lut_f32,
            coarse_packed,
            coarse_scales,
            err_norms,
            int(vocab_size),
            int(padded_in),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(subspace_dim),
            int(coarse_bits),
            float(final_logit_softcapping),
            next_token_out,
            token_id_opt,
            pos_opt,
            seq_len_opt,
            int(max_seq_len),
            cand_counts_out,
        )

    _vals, idxs, counts = screened_head_topk_i8(
        x_2d,
        xs_2d,
        packed,
        tile_scales,
        lut_f32,
        coarse_packed,
        coarse_scales,
        err_norms,
        int(vocab_size),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        k=1,
        subspace_dim=int(subspace_dim),
        coarse_bits=int(coarse_bits),
        final_logit_softcapping=float(final_logit_softcapping),
    )
    toks = idxs[:, 0].contiguous()
    if cand_counts_out is not None and cand_counts_out.numel() >= counts.numel():
        cand_counts_out[: counts.numel()].copy_(counts)
    if next_token_out is not None and next_token_out.numel() >= toks.numel():
        next_token_out[: toks.numel()].copy_(toks)
        out_tok = next_token_out
    else:
        out_tok = toks
    if toks.numel() > 0:
        tok0 = int(toks[0].item())
        if token_id_opt is not None and token_id_opt.numel() > 0:
            token_id_opt[0] = tok0
        if pos_opt is not None and pos_opt.numel() > 0:
            p = int(pos_opt[0].item()) + 1
            pos_opt[0] = (int(max_seq_len) - 1) if (int(max_seq_len) > 0 and p >= int(max_seq_len)) else p
        if seq_len_opt is not None and seq_len_opt.numel() > 0:
            s = int(seq_len_opt[0].item()) + 1
            seq_len_opt[0] = int(max_seq_len) if (int(max_seq_len) > 0 and s > int(max_seq_len)) else s
    return out_tok


# SplitE2M1-T2TC, CurveTQ tile_meta, XOR-Trellis 2b, and U16 reference helpers.

TILE_FLAG_CURVETQ_START = 0x1
TILE_FLAG_XOR_TRELLIS_2B = 0x2
XOR_TRELLIS_DEFAULT_MASKS = (0x0D6B, 0x0B5D, 0x0E97, 0x07C3)
SPLIT_E2M1_SFA_HI = 0x38383838
SPLIT_E2M1_SFA_LO = 0x20202020


def ue4m3_to_f32(code: int) -> float:
    """Bit-exact CPU parity with v3_ue4m3_to_f32 in mate_gemv_v3.cuh."""
    s = int(code) & 0xFF
    e = (s >> 3) & 0xF
    m = s & 7
    if e == 0:
        return float(m) * (1.0 / 512.0)
    fbits = ((e + 120) << 23) | (m << 20)
    return float(struct.unpack("<f", struct.pack("<I", fbits))[0])


def f32_to_e2m1_nibble(v: float) -> int:
    """Bit-exact CPU parity with v3_f32_to_e2m1_nibble in mate_gemv_v3.cuh."""
    sign = 8 if v < 0.0 else 0
    a = abs(float(v))
    mag = (
        int(a >= 0.25)
        + int(a >= 0.75)
        + int(a >= 1.25)
        + int(a >= 1.75)
        + int(a >= 2.50)
        + int(a >= 3.50)
        + int(a >= 5.00)
    )
    return sign | mag


def e2m1_nibble_to_f32(nib: int) -> float:
    """Bit-exact CPU parity with v3_e2m1_nibble_to_f32 in mate_gemv_v3.cuh."""
    n = int(nib) & 0xF
    mag = n & 7
    twice = (0xC8643210 >> (mag << 2)) & 0xF
    val = float(twice) * 0.5
    return -val if (n & 8) else val


def split_e2m1_bake_lut(
    state_vals: torch.Tensor | np.ndarray,
    max_abs: float | None = None,
) -> tuple[np.ndarray, float]:
    """Pre-bake SplitE2M1 dual-plane LUT state_e2m1_pair[q] = a_i | (b_i << 4).

    Represents each codebook entry c_i ~= (a_i + 2^-3 * b_i) * w_fp4_scale,
    matching trellis_gemm_t2tc_nvfp4_sm120a_kernel<..., SPLIT_E2M1=true>.
    """
    if isinstance(state_vals, torch.Tensor):
        vals = state_vals.detach().to(dtype=torch.float32, device="cpu").numpy().reshape(-1)
    else:
        vals = np.asarray(state_vals, dtype=np.float32).reshape(-1)
    if max_abs is None:
        m = float(np.max(np.abs(vals))) if vals.size > 0 else 1.0
        max_abs = max(m, 1e-6)
    else:
        max_abs = max(float(max_abs), 1e-6)
    inv_w_e2m1 = 6.0 / max_abs
    w_fp4_scale = max_abs / 6.0
    out = np.empty(vals.shape[0], dtype=np.uint8)
    for q in range(vals.shape[0]):
        w_scaled = float(vals[q]) * inv_w_e2m1
        a_nib = f32_to_e2m1_nibble(w_scaled)
        rem = (w_scaled - e2m1_nibble_to_f32(a_nib)) * 8.0
        b_nib = f32_to_e2m1_nibble(rem)
        out[q] = np.uint8(a_nib | (b_nib << 4))
    return out, w_fp4_scale


def split_e2m1_dequant_lut(
    state_e2m1_pair: np.ndarray,
    w_fp4_scale: float,
    *,
    sfa_hi_byte: int = 0x38,
    sfa_lo_byte: int = 0x20,
) -> np.ndarray:
    """Reconstruct float32 state values from dual-plane SplitE2M1 LUT and UE4M3 scales."""
    pair = np.asarray(state_e2m1_pair, dtype=np.uint8).reshape(-1)
    s_hi = ue4m3_to_f32(sfa_hi_byte)
    s_lo = ue4m3_to_f32(sfa_lo_byte)
    out = np.empty(pair.shape[0], dtype=np.float32)
    for q in range(pair.shape[0]):
        p = int(pair[q])
        a_val = e2m1_nibble_to_f32(p & 0xF)
        b_val = e2m1_nibble_to_f32((p >> 4) & 0xF)
        out[q] = np.float32((a_val * s_hi + b_val * s_lo) * float(w_fp4_scale))
    return out


def pack_tile_meta(scale_f32: float, start_state: int = 0, flags: int = 0) -> int:
    """Pack 4-byte CurveTQ tile_meta: [0..15] FP16 scale | [16..27] 12b start | [28..31] flags."""
    hbits = int(np.float16(scale_f32).view(np.uint16))
    return (hbits & 0xFFFF) | ((int(start_state) & 0xFFF) << 16) | ((int(flags) & 0xF) << 28)


def unpack_tile_meta(meta: int) -> tuple[float, int, int]:
    """Unpack 4-byte CurveTQ tile_meta matching v3_unpack_tile_meta in mate_gemv_v3.cuh."""
    m = int(meta) & 0xFFFFFFFF
    hbits = np.uint16(m & 0xFFFF)
    scale = float(hbits.view(np.float16))
    start_state = (m >> 16) & 0xFFF
    flags = (m >> 28) & 0xF
    return scale, start_state, flags


def xor_trellis_2b_idx(
    q: int,
    masks: tuple[int, int, int, int] = XOR_TRELLIS_DEFAULT_MASKS,
    trellis_depth: int = 10,
) -> int:
    """4x popcount GF(2) parity index matching v3_xor_trellis_2b_idx in mate_gemv_v3.cuh."""
    u_mask = (1 << int(trellis_depth)) - 1
    qv = int(q) & u_mask
    m0 = int(masks[0]) & u_mask
    m1 = int(masks[1]) & u_mask
    m2 = int(masks[2]) & u_mask
    m3 = int(masks[3]) & u_mask
    return (
        ((qv & m0).bit_count() & 1)
        | (((qv & m1).bit_count() & 1) << 1)
        | (((qv & m2).bit_count() & 1) << 2)
        | (((qv & m3).bit_count() & 1) << 3)
    )


def decode_tile_curvetq_xor2b_ref(
    packed_tile_u8: np.ndarray,
    tile_meta_u32: int,
    bits: int,
    trellis_depth: int,
    *,
    state_vals: np.ndarray | None = None,
    palette_16: np.ndarray | None = None,
    masks: tuple[int, int, int, int] = XOR_TRELLIS_DEFAULT_MASKS,
) -> np.ndarray:
    """CPU reference decoder for CurveTQ explicit start-state + XOR-Trellis 2b tiles."""
    buf = np.ascontiguousarray(packed_tile_u8, dtype=np.uint8).reshape(-1)
    words = buf.view(np.uint32)
    n_words = int(words.shape[0])
    total_bits = 256 * int(bits)
    m_bits = int(trellis_depth) - int(bits)
    m_mask = (1 << m_bits) - 1
    u_mask = (1 << int(trellis_depth)) - 1

    scale, start_state, flags = unpack_tile_meta(tile_meta_u32)
    use_curvetq = (flags & TILE_FLAG_CURVETQ_START) != 0
    use_xor2b = (flags & TILE_FLAG_XOR_TRELLIS_2B) != 0

    out = np.empty(256, dtype=np.float32)
    for t in range(256):
        bit_pos = t * int(bits) - m_bits
        if bit_pos < 0:
            if use_curvetq:
                w0 = ((start_state & m_mask) << (32 - m_bits)) & 0xFFFFFFFF
                w1 = int(words[0])
                b_off = (32 - m_bits) + (t * int(bits))
                if b_off < 32:
                    win = ((w0 >> b_off) | ((w1 << (32 - b_off)) & 0xFFFFFFFF)) & 0xFFFFFFFF
                else:
                    win = (w1 >> (b_off - 32)) & 0xFFFFFFFF
                q = win & u_mask
            else:
                wp = bit_pos + total_bits
                w0_i = wp >> 5
                w1_i = (w0_i + 1) % n_words
                b_off = wp & 31
                w0 = int(words[w0_i])
                w1 = int(words[w1_i])
                win = w0 if b_off == 0 else (((w0 >> b_off) | ((w1 << (32 - b_off)) & 0xFFFFFFFF)) & 0xFFFFFFFF)
                q = win & u_mask
        else:
            w0_i = bit_pos >> 5
            w1_i = (w0_i + 1) % n_words
            b_off = bit_pos & 31
            w0 = int(words[w0_i])
            w1 = int(words[w1_i])
            win = w0 if b_off == 0 else (((w0 >> b_off) | ((w1 << (32 - b_off)) & 0xFFFFFFFF)) & 0xFFFFFFFF)
            q = win & u_mask

        if use_xor2b:
            if palette_16 is None:
                raise ValueError("palette_16 is required when TILE_FLAG_XOR_TRELLIS_2B is set")
            idx = xor_trellis_2b_idx(q, masks=masks, trellis_depth=trellis_depth)
            out[t] = np.float32(scale * float(palette_16[idx]))
        else:
            if state_vals is None:
                raise ValueError("state_vals is required for standard/CurveTQ decode")
            out[t] = np.float32(scale * float(state_vals[q]))
    return out


def _fwht_last_dim_cpu(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester FWHT along last dimension (power of 2)."""
    n = int(x.shape[-1])
    y = x.to(dtype=torch.float32).clone()
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], n)
        h <<= 1
    return y * (1.0 / math.sqrt(float(n)))


def u16_fwht_quant_prologue_ref(
    x: torch.Tensor,
    signs_in: torch.Tensor | None = None,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference for v3_itq3s_fwht_quant_prologue<SUBSPACE_DIM>.

    Returns (x_i8 [B, padded_in], x_scales [B, n_groups], x_bias [B, padded_in // 64]).
    """
    if subspace_dim not in (64, 128):
        raise ValueError("subspace_dim must be 64 or 128")
    x_2d = x.to(dtype=torch.float32)
    if x_2d.ndim == 1:
        x_2d = x_2d.unsqueeze(0)
    batch_m, in_features = int(x_2d.shape[0]), int(x_2d.shape[1])
    padded_in = ((in_features + subspace_dim - 1) // subspace_dim) * subspace_dim
    if padded_in > in_features:
        pad = torch.zeros((batch_m, padded_in - in_features), dtype=torch.float32, device=x_2d.device)
        x_pad = torch.cat((x_2d, pad), dim=-1)
    else:
        x_pad = x_2d
    if signs_in is not None:
        x_pad = x_pad * signs_in.to(dtype=torch.float32, device=x_2d.device).reshape(1, padded_in)
    n_groups = padded_in // subspace_dim
    x_rot = _fwht_last_dim_cpu(x_pad.reshape(batch_m, n_groups, subspace_dim))
    amax = x_rot.abs().amax(dim=-1)
    x_scales = torch.clamp(amax / 127.0, min=1e-8)
    inv_scale = torch.where(amax > 0.0, 127.0 / torch.clamp(amax, min=1e-30), torch.zeros_like(amax))
    x_q = torch.clamp(torch.round(x_rot * inv_scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    x_i8 = x_q.reshape(batch_m, padded_in)
    x_bias = (-255 * x_i8.reshape(batch_m, padded_in // 64, 64).to(torch.int32).sum(dim=-1))
    return x_i8, x_scales, x_bias


def u16_coda_epilogue_ref(
    acc: torch.Tensor,
    *,
    svh: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    rmsnorm_w: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_offset: float = 0.0,
) -> torch.Tensor:
    """CPU reference for v3_coda_epilogue_store (svh * acc + residual + optional RMSNorm)."""
    y = acc.to(dtype=torch.float32)
    if svh is not None:
        y = y * svh.to(dtype=torch.float32, device=y.device)
    if residual is not None:
        y = y + residual.to(dtype=torch.float32, device=y.device)
    if rmsnorm_w is not None:
        inv_rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + float(rmsnorm_eps))
        w = rmsnorm_w.to(dtype=torch.float32, device=y.device) + float(rmsnorm_offset)
        y = (y * inv_rms) * w
    return y


def u16_fused_gemv_coda_ref(
    x: torch.Tensor,
    weight_rot: torch.Tensor,
    *,
    signs_in: torch.Tensor | None = None,
    subspace_dim: int = 128,
    svh: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    rmsnorm_w: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_offset: float = 0.0,
) -> torch.Tensor:
    """End-to-end CPU reference for U16 fused FWHT prologue + INT8 GEMV + CODA epilogue."""
    x_i8, x_scales, _ = u16_fwht_quant_prologue_ref(x, signs_in=signs_in, subspace_dim=subspace_dim)
    batch_m = int(x_i8.shape[0])
    padded_in = int(x_i8.shape[1])
    n_groups = padded_in // subspace_dim
    x_deq = (
        x_i8.reshape(batch_m, n_groups, subspace_dim).to(torch.float32) * x_scales.unsqueeze(-1)
    ).reshape(batch_m, padded_in)
    acc = x_deq @ weight_rot.to(dtype=torch.float32, device=x_deq.device).t()
    return u16_coda_epilogue_ref(
        acc,
        svh=svh,
        residual=residual,
        rmsnorm_w=rmsnorm_w,
        rmsnorm_eps=rmsnorm_eps,
        rmsnorm_offset=rmsnorm_offset,
    )


def has_screened_bf16_lm_head_ops() -> bool:
    """Return True if the compiled CUDA extension exports screened BF16 LM-head ops."""
    try:
        ext = get_cuda_ext()
        return (
            hasattr(ext, "mate_cuda_screened_bf16_lm_head_argmax")
            and hasattr(ext, "mate_cuda_screened_bf16_lm_head_topk")
        )
    except Exception:
        return False


def screened_bf16_lm_head_topk(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    q2_packed: torch.Tensor,
    q2_scales: torch.Tensor,
    res_l2_norms: torch.Tensor,
    top_k: int = 1,
    *,
    group_size: int = 64,
    bias: torch.Tensor | None = None,
    final_logit_softcapping: float = 0.0,
    survivor_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened BF16 LM-Head top-K.

    Returns (top_vals [M, k_eff] float32, top_idxs [M, k_eff] int64, survivor_count [M] int32).
    """
    vocab_size, hidden_k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    x_2d = x_bf16 if x_bf16.ndim == 2 else x_bf16.reshape(-1, hidden_k)
    k_eff = min(int(top_k), vocab_size)

    if x_2d.is_cuda and w_bf16.is_cuda and k_eff <= 64 and has_screened_bf16_lm_head_ops():
        ext = get_cuda_ext()
        res = ext.mate_cuda_screened_bf16_lm_head_topk(
            x_2d.to(dtype=torch.bfloat16).contiguous(),
            w_bf16,
            q2_packed,
            q2_scales,
            res_l2_norms,
            int(k_eff),
            int(group_size),
            bias,
            float(final_logit_softcapping),
            survivor_buf,
        )
        return res[0], res[1], res[2]

    batch_m = int(x_2d.shape[0])
    n_groups = hidden_k // int(group_size)
    softcap = float(final_logit_softcapping)

    # Convert BF16 inputs to FP32 for exact FP32 accumulation (matching CUDA kernel).
    x_f32 = x_2d.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    x_norms = torch.linalg.vector_norm(x_f32, ord=2, dim=-1)

    q2_i8 = _unpack_coarse_plane_i8_ref(q2_packed, hidden_k, 2).reshape(
        vocab_size, n_groups, int(group_size)
    )
    w_hat = (
        q2_i8.to(dtype=torch.float32)
        * q2_scales.reshape(vocab_size, n_groups).to(dtype=torch.float32).unsqueeze(-1)
    ).reshape(vocab_size, hidden_k)

    s_coarse = x_f32 @ w_hat.t()
    bias_f32 = bias.to(dtype=torch.float32) if bias is not None else None
    if bias_f32 is not None:
        s_coarse = s_coarse + bias_f32.unsqueeze(0)

    rad = x_norms.unsqueeze(1) * res_l2_norms.reshape(1, vocab_size).to(dtype=torch.float32)
    rad_safe = rad * (1.0 + 1e-5) + 1e-4 * (s_coarse.abs() + 1.0)
    lb = s_coarse - rad_safe
    ub = s_coarse + rad_safe

    out_vals = torch.empty((batch_m, k_eff), dtype=torch.float32, device=x_2d.device)
    out_idxs = torch.empty((batch_m, k_eff), dtype=torch.int64, device=x_2d.device)
    surv_counts = torch.empty((batch_m,), dtype=torch.int32, device=x_2d.device)

    for m in range(batch_m):
        kth_lb = float(torch.topk(lb[m], k_eff, largest=True).values[-1].item())
        seed_idxs = torch.topk(s_coarse[m], k_eff, largest=True).indices
        w_seeds = w_bf16[seed_idxs].to(dtype=torch.bfloat16).to(dtype=torch.float32)
        seed_exact = w_seeds @ x_f32[m]
        if bias_f32 is not None:
            seed_exact = seed_exact + bias_f32[seed_idxs]

        thresh = max(kth_lb, float(seed_exact.min().item()))
        if softcap > 0.0:
            th_eff = float(_apply_softcap_ref(torch.tensor(thresh, dtype=torch.float32), softcap).item())
            survive_mask = _apply_softcap_ref(ub[m], softcap) >= th_eff
        else:
            survive_mask = ub[m] >= thresh

        cand_rows = torch.nonzero(survive_mask, as_tuple=False).reshape(-1)
        if cand_rows.numel() == 0:
            cand_rows = seed_idxs
        surv_counts[m] = int(cand_rows.numel())

        w_cands = w_bf16[cand_rows].to(dtype=torch.bfloat16).to(dtype=torch.float32)
        cand_scores = w_cands @ x_f32[m]
        if bias_f32 is not None:
            cand_scores = cand_scores + bias_f32[cand_rows]
        cand_scores = _apply_softcap_ref(cand_scores, softcap)

        tv, ti = _sort_candidates_tiebreak(cand_scores, cand_rows, k_eff)
        out_vals[m] = tv
        out_idxs[m] = ti

    return out_vals, out_idxs, surv_counts


def screened_bf16_lm_head_argmax(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    q2_packed: torch.Tensor,
    q2_scales: torch.Tensor,
    res_l2_norms: torch.Tensor,
    *,
    group_size: int = 64,
    bias: torch.Tensor | None = None,
    final_logit_softcapping: float = 0.0,
    out_tok: torch.Tensor | None = None,
    out_logit: torch.Tensor | None = None,
    survivor_count_out: torch.Tensor | None = None,
    survivor_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened BF16 LM-Head argmax.

    Returns (best_token_id [M] int64, best_logit [M] float32, survivor_count [M] int32).
    """
    hidden_k = int(w_bf16.shape[1])
    x_2d = x_bf16 if x_bf16.ndim == 2 else x_bf16.reshape(-1, hidden_k)

    if x_2d.is_cuda and w_bf16.is_cuda and has_screened_bf16_lm_head_ops():
        ext = get_cuda_ext()
        res = ext.mate_cuda_screened_bf16_lm_head_argmax(
            x_2d.to(dtype=torch.bfloat16).contiguous(),
            w_bf16,
            q2_packed,
            q2_scales,
            res_l2_norms,
            int(group_size),
            bias,
            float(final_logit_softcapping),
            out_tok,
            out_logit,
            survivor_count_out,
            survivor_buf,
        )
        return res[0], res[1], res[2]

    vals, idxs, counts = screened_bf16_lm_head_topk(
        x_2d,
        w_bf16,
        q2_packed,
        q2_scales,
        res_l2_norms,
        top_k=1,
        group_size=int(group_size),
        bias=bias,
        final_logit_softcapping=float(final_logit_softcapping),
        survivor_buf=survivor_buf,
    )
    toks = idxs[:, 0].contiguous()
    logits = vals[:, 0].contiguous()
    if out_tok is not None and out_tok.numel() >= toks.numel():
        out_tok[: toks.numel()].copy_(toks)
        toks = out_tok
    if out_logit is not None and out_logit.numel() >= logits.numel():
        out_logit[: logits.numel()].copy_(logits)
        logits = out_logit
    if survivor_count_out is not None and survivor_count_out.numel() >= counts.numel():
        survivor_count_out[: counts.numel()].copy_(counts)
        counts = survivor_count_out
    return toks, logits, counts


# Direct C++-name aliases for callers matching kernel names verbatim
mate_cuda_signed_fwht = signed_fwht
mate_cuda_trellis_gemv = trellis_gemv
mate_cuda_trellis_gemv_v2 = trellis_gemv_v2
mate_cuda_trellis_gemv_tc = trellis_gemv_tc
mate_cuda_trellis_gemv_v3 = trellis_gemv_v3
mate_cuda_trellis_gemv_tc_v3 = trellis_gemv_tc_v3
mate_cuda_trellis_gemm_t2tc = trellis_gemm_t2tc
mate_cuda_head_sample_trellis = head_sample_trellis
mate_cuda_nf12_gemv = nf12_gemv
mate_cuda_bhsd_to_fwht = bhsd_to_fwht
mate_cuda_bhsd_to_fwht_i8 = bhsd_to_fwht_i8
mate_cuda_residual_rmsnorm_fwht = residual_rmsnorm_fwht
mate_cuda_residual_rmsnorm_fwht_i8 = residual_rmsnorm_fwht_i8
mate_cuda_residual_rmsnorm_fwht_multi = residual_rmsnorm_fwht_multi
mate_cuda_swiglu_fwht = swiglu_fwht
mate_cuda_swiglu_packed_fwht = swiglu_packed_fwht
mate_cuda_swiglu_packed_fwht_i8 = swiglu_packed_fwht_i8
mate_cuda_geglu_packed_fwht_i8 = geglu_packed_fwht_i8
mate_cuda_trellis_gemv_v3_i8_preq = trellis_gemv_v3_i8_preq
mate_cuda_trellis_gemv_v3_i8_batched_preq = trellis_gemv_v3_i8_batched_preq
mate_cuda_trellis_gemv_v3_i8_argmax_preq = trellis_gemv_v3_i8_argmax_preq
mate_cuda_rmsnorm_fwht = rmsnorm_fwht
mate_cuda_cptc_encode_tiles = cptc_encode_tiles
mate_cuda_cptc_decode_tiles = cptc_decode_tiles
mate_cuda_build_screened_head_index = build_screened_head_index
mate_cuda_screened_head_argmax_i8 = screened_head_argmax_i8
mate_cuda_screened_head_topk_i8 = screened_head_topk_i8
mate_cuda_screened_bf16_lm_head_argmax = screened_bf16_lm_head_argmax
mate_cuda_screened_bf16_lm_head_topk = screened_bf16_lm_head_topk
mate_cuda_trellis_ih4_imma_m8 = trellis_ih4_imma_m8
mate_cuda_quantize_rotated_i8 = quantize_rotated_i8
mate_cuda_signed_fwht_i8 = signed_fwht_i8
