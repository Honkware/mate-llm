"""GEMV, norm, activation, trellis, NF12, FWHT, and CPTC tile ops for mate.cuda_ext."""
from __future__ import annotations

from typing import Optional

import torch

from ._build import _use_direct_ext, code_to_dtype, dtype_to_code, get_cuda_ext


# ---------------------------------------------------------------------------
# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# High-level Python dispatch wrappers
# ---------------------------------------------------------------------------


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm + signed FWHT + INT8 quant -> (x_i8, x_sc, updated_res)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    res_t = residual if residual is not None else torch.empty(0, dtype=x.dtype, device=x.device)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused packed gate_up SwiGLU + signed FWHT + INT8 quant -> (x_i8, x_sc)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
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
        int(a0), int(a1), int(subspace_dim), int(code), res_2d,
    )
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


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
) -> torch.Tensor:
    """Direct-to-register Trellis-to-TensorCore GEMM (IMMA.16832 / sm_120a NVFP4) for M >= 1."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, int(padded_in))
    n_groups = int(padded_in) // int(subspace_dim)
    xs_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(-1, n_groups)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, int(out_features))
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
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
            bool(use_nvfp4_sm120a),
            bool(deterministic),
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
            bool(use_nvfp4_sm120a),
            bool(deterministic),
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native CUDA 2-pass exact tail-biting Viterbi CPTC tile encoder."""
    ext = get_cuda_ext()
    return ext.mate_cuda_cptc_encode_tiles(
        tiles, state_vals, int(bits), int(trellis_depth),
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
mate_cuda_trellis_gemv_v3_i8_argmax_preq = trellis_gemv_v3_i8_argmax_preq
mate_cuda_rmsnorm_fwht = rmsnorm_fwht
mate_cuda_cptc_encode_tiles = cptc_encode_tiles
mate_cuda_cptc_decode_tiles = cptc_decode_tiles
