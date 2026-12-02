"""GDN, causal_conv1d, bf16_skinny_gemv, and step_advance ops for mate.cuda_ext."""
from __future__ import annotations

from typing import Optional

import torch

from ._build import _use_direct_ext, get_cuda_ext


# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)


@torch.library.custom_op("mate::causal_conv1d_update", mutates_args=("conv_state",))
def _op_causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    apply_silu: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_causal_conv1d_update(
        x_new, conv_state, weight, bias, bool(apply_silu)
    )


@_op_causal_conv1d_update.register_fake
def _fake_causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    apply_silu: bool,
) -> torch.Tensor:
    return torch.empty_like(x_new)


@torch.library.custom_op("mate::gdn_decode_step", mutates_args=("state",))
def _op_gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_gdn_decode_step(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


@_op_gdn_decode_step.register_fake
def _fake_gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
) -> torch.Tensor:
    return torch.empty(
        (state.shape[0], int(num_v_heads) * int(head_v_dim)),
        dtype=qkv.dtype,
        device=qkv.device,
    )


@torch.library.custom_op("mate::gdn_decode_step_fwht_i8", mutates_args=("state",))
def _op_gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    out_i8, out_sc = ext.mate_cuda_gdn_decode_step_fwht_i8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


@_op_gdn_decode_step_fwht_i8.register_fake
def _fake_gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    val_dim = int(num_v_heads) * int(head_v_dim)
    n_groups = val_dim // int(subspace_dim)
    return (
        torch.empty((state.shape[0], 1, val_dim), dtype=torch.int8, device=qkv.device),
        torch.empty((state.shape[0], 1, n_groups), dtype=torch.float32, device=qkv.device),
    )


@torch.library.custom_op("mate::bf16_skinny_gemv", mutates_args=())
def _op_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_bf16_skinny_gemv(x_bf16, w_bf16, None)


@_op_bf16_skinny_gemv.register_fake
def _fake_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((1, int(w_bf16.shape[0])), dtype=x_bf16.dtype, device=x_bf16.device)


# High-level Python dispatch wrappers


def causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """In-place depthwise causal conv1d single-token update with optional SiLU."""
    return torch.ops.mate.causal_conv1d_update(
        x_new, conv_state, weight, bias, bool(apply_silu)
    )


def gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-Graph-safe Gated DeltaNet recurrent decode step with fused RMSNormGated."""
    if _use_direct_ext():
        return get_cuda_ext().mate_cuda_gdn_decode_step(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            float(norm_eps),
        )
    return torch.ops.mate.gdn_decode_step(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


def gdn_prefill_chunk(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Single-launch chunked Gated DeltaNet prefill kernel (mutates state in-place)."""
    ext = get_cuda_ext()
    return ext.mate_cuda_gdn_prefill_chunk(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


def gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 128x128 Gated DeltaNet step + out_proj signs + FWHT + INT8 quantization."""
    if _use_direct_ext():
        out_i8, out_sc = get_cuda_ext().mate_cuda_gdn_decode_step_fwht_i8(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            out_signs,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(subspace_dim),
            float(norm_eps),
        )
        return out_i8, out_sc
    return torch.ops.mate.gdn_decode_step_fwht_i8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )


def conv1d_gdn_decode_step_fwht_i8(
    qkv_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    pos_t: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ring-buffer conv1d + SiLU + 128x128 GDN decode step + out_proj FWHT + INT8 quant."""
    ext = get_cuda_ext()
    out_i8, out_sc = ext.mate_cuda_conv1d_gdn_decode_step_fwht_i8(
        qkv_raw,
        conv_state,
        conv_weight,
        conv_bias,
        pos_t,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


def has_conv1d_gdn_ab_decode_step_fwht_i8() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8."""
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8")


def precompute_ab_rot_i8(
    ab_weight: torch.Tensor,
    signs_in: torch.Tensor,
    num_v_heads: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate stacked [2*H_v, H] in_proj_ab rows by signs_in + FWHT and quantize per-row INT8.

    Returns (ab_w_rot_i8 [H_v, 2, H] int8, ab_row_sc [H_v, 2] float32).
    """
    hv = int(num_v_heads)
    sub = int(subspace_dim)
    hidden = int(ab_weight.shape[1])
    if int(ab_weight.shape[0]) != hv * 2:
        raise ValueError(f"ab_weight must have shape [2*H_v, H], got {tuple(ab_weight.shape)}")
    if hidden <= 0 or (hidden % sub) != 0:
        raise ValueError(f"hidden_dim={hidden} must be a positive multiple of subspace_dim={sub}")
    wa = ab_weight[:hv]
    wb = ab_weight[hv:]
    ab_paired = torch.stack([wa, wb], dim=1).to(torch.float32)  # [H_v, 2, H]
    sg = signs_in[:hidden].to(device=ab_paired.device, dtype=torch.float32).view(1, 1, hidden)
    ab_rot = _fwht_last_dim_gdn(
        (ab_paired * sg).view(hv, 2, hidden // sub, sub)
    ).reshape(hv, 2, hidden)
    amax = ab_rot.abs().amax(dim=-1)
    ab_row_sc = torch.where(
        amax > 1e-8, amax * (1.0 / 127.0), torch.ones_like(amax)
    ).to(torch.float32).contiguous()
    inv_sc = torch.where(
        amax > 1e-8, 127.0 / amax.clamp_min(1e-8), torch.zeros_like(amax)
    )
    ab_w_rot_i8 = (
        torch.round(ab_rot * inv_sc.unsqueeze(-1))
        .clamp(-127, 127)
        .to(torch.int8)
        .contiguous()
    )
    return ab_w_rot_i8, ab_row_sc


def conv1d_gdn_ab_decode_step_fwht_i8(
    qkv_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    pos_t: torch.Tensor,
    z: torch.Tensor,
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    ab_w_rot_i8: torch.Tensor,
    ab_row_sc: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    ab_subspace_dim: int,
    out_subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ring-buffer conv1d + rotated INT8 in_proj_ab + 128x128 GDN decode + out_proj FWHT-INT8."""
    ext = get_cuda_ext()
    out_i8, out_sc = ext.mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8(
        qkv_raw,
        conv_state,
        conv_weight,
        conv_bias,
        pos_t,
        z,
        x_i8,
        x_sc,
        ab_w_rot_i8,
        ab_row_sc,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(ab_subspace_dim),
        int(out_subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


def bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced BF16 skinny GEMV (M=1, K%8==0) with optional pre-allocated output."""
    if _use_direct_ext() or out is not None:
        return get_cuda_ext().mate_cuda_bf16_skinny_gemv(x_bf16, w_bf16, out)
    return torch.ops.mate.bf16_skinny_gemv(x_bf16, w_bf16)


def step_advance(
    token_id: torch.Tensor,
    next_token: torch.Tensor,
    pos_t: torch.Tensor,
    seq_len_t: torch.Tensor,
    max_seq_len: int,
) -> None:
    """In-graph 1-thread decode step advance (token_id <- next_token, pos++, seq_len++)."""
    ext = get_cuda_ext()
    ext.mate_cuda_step_advance(
        token_id,
        next_token,
        pos_t,
        seq_len_t,
        int(max_seq_len),
    )


# ReplaySSM + PACE + H2-GDN FP8 & Device-Side Spec Verify Ops (W1-3)


def _fwht_last_dim_gdn(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along the last dimension (power-of-2)."""
    n = int(x.shape[-1])
    if n <= 1:
        return x
    y = x.to(torch.float32)
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        h <<= 1
    return y * (n ** -0.5)


def _e4m3fn_quantize_f32(x: torch.Tensor) -> torch.Tensor:
    """Exact software OCP E4M3FN float32 -> uint8 encoder (matches gdn_f32_to_e4m3fn)."""
    xf = x.to(torch.float32)
    nan_mask = torch.isnan(xf)
    xf = torch.where(nan_mask, torch.zeros_like(xf), xf)
    sign = torch.where(xf < 0.0, torch.full_like(xf, 0x80, dtype=torch.int32), torch.zeros_like(xf, dtype=torch.int32))
    ax = xf.abs()

    # Subnormal branch: ax < 2^-6
    q_sub = torch.round(ax * 512.0).to(torch.int32)
    sub_u8 = torch.where(q_sub >= 8, torch.full_like(q_sub, 0x08), q_sub.clamp(0, 7))

    # Normal branch via IEEE-754 float32 bit extraction
    ax_safe = ax.clamp(min=1.0 / 64.0, max=448.0)
    bits = ax_safe.contiguous().view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac = bits & 0x7FFFFF
    mant = frac >> 20
    rem = frac & 0xFFFFF
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((mant & 1) != 0))
    mant = mant + round_up.to(torch.int32)
    carry = mant == 8
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    exp_f32 = exp_f32 + carry.to(torch.int32)
    exp4 = exp_f32 + 7
    overflow = (exp4 > 15) | ((exp4 == 15) & (mant >= 7))
    norm_u8 = torch.where(overflow, torch.full_like(exp4, 0x7E), (exp4 << 3) | mant)

    mag_u8 = torch.where(ax >= 448.0, torch.full_like(norm_u8, 0x7E), torch.where(ax < (1.0 / 64.0), sub_u8, norm_u8))
    out = (sign | mag_u8).to(torch.uint8)
    return torch.where(nan_mask, torch.zeros_like(out), out)


GDN_STATE_FP32 = 0
GDN_STATE_BF16_SR = 1
GDN_STATE_H2_FP8 = 2


def _lowbias32_u32(seed: torch.Tensor) -> torch.Tensor:
    """Bit-identical uint32 lowbias32 hash matching gdn_lowbias32 in mate_gdn.cu."""
    mask = 0xFFFFFFFF
    x = seed.to(torch.int64) & mask
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
    x = (x ^ (x >> 16)) & mask
    return x


def _e4m3fn_quantize_f32_sr(x: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic-rounding OCP E4M3FN float32 -> uint8 encoder (matches gdn_f32_to_e4m3fn_sr)."""
    xf = x.to(torch.float32)
    nan_mask = torch.isnan(xf)
    xf = torch.where(nan_mask, torch.zeros_like(xf), xf)
    sign = torch.where(
        xf < 0.0,
        torch.full_like(xf, 0x80, dtype=torch.int32),
        torch.zeros_like(xf, dtype=torch.int32),
    )
    ax = xf.abs()
    h = _lowbias32_u32(seed.to(device=xf.device))

    # Subnormal branch: ax < 2^-6
    scaled = ax * 512.0
    lo_sub = torch.floor(scaled)
    frac_sub = scaled - lo_sub
    u01 = (((h >> 8).to(torch.float32) + 0.5) * (1.0 / 16777216.0))
    q_sub = lo_sub.to(torch.int32) + (u01 < frac_sub).to(torch.int32)
    sub_u8 = torch.where(q_sub >= 8, torch.full_like(q_sub, 0x08), q_sub.clamp(0, 7))

    # Normal branch: exact 20-bit uniform remainder compare
    ax_safe = ax.clamp(min=1.0 / 64.0, max=448.0)
    bits = ax_safe.contiguous().view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac = bits & 0x7FFFFF
    mant = frac >> 20
    rem = frac & 0xFFFFF
    rnd20 = (h & 0xFFFFF).to(torch.int32)
    mant = mant + (rnd20 < rem).to(torch.int32)
    carry = mant == 8
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    exp_f32 = exp_f32 + carry.to(torch.int32)
    exp4 = exp_f32 + 7
    overflow = (exp4 > 15) | ((exp4 == 15) & (mant >= 7))
    norm_u8 = torch.where(overflow, torch.full_like(exp4, 0x7E), (exp4 << 3) | mant)

    mag_u8 = torch.where(
        ax >= 448.0,
        torch.full_like(norm_u8, 0x7E),
        torch.where(ax < (1.0 / 64.0), sub_u8, norm_u8),
    )
    out = (sign | mag_u8).to(torch.uint8)
    return torch.where(nan_mask, torch.zeros_like(out), out)


def _e4m3fn_dequantize_u8(u: torch.Tensor) -> torch.Tensor:
    """Exact software OCP E4M3FN uint8/float8_e4m3fn -> float32 decoder (matches gdn_e4m3fn_to_f32)."""
    u_raw = u.view(torch.uint8) if u.dtype != torch.uint8 else u
    ui = u_raw.to(torch.int32)
    sign_neg = (ui & 0x80) != 0
    exp4 = (ui >> 3) & 0x0F
    mant = ui & 0x07

    sub_val = mant.to(torch.float32) * (1.0 / 512.0)
    is_nan = (exp4 == 15) & (mant == 7)
    exp_safe = torch.where((exp4 == 0) | is_nan, torch.ones_like(exp4), exp4)
    f32_bits = ((exp_safe + 120) << 23) | (mant << 20)
    norm_val = f32_bits.contiguous().view(torch.float32)
    mag = torch.where(is_nan, torch.zeros_like(sub_val), torch.where(exp4 == 0, sub_val, norm_val))
    return torch.where(sign_neg, -mag, mag)


def e4m3fn_quantize_rows(
    x: torch.Tensor,
    pace_clip_alpha: float = 0.0,
    last_decay: float = 1.0,
    use_sr: bool = False,
    sr_seed: int = 0,
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row PACE-clipped E4M3FN quantization on last dim. Returns (q_fp8, row_scale)."""
    xf = x.to(torch.float32)
    if pace_clip_alpha > 0.0:
        xf = xf.clamp(-float(pace_clip_alpha), float(pace_clip_alpha))
        row_amax = xf.abs().amax(dim=-1)
    else:
        row_rms = (xf * xf).mean(dim=-1).sqrt()
        clip_lim = (row_rms * (5.0 + 3.0 * float(last_decay))).clamp_min(1e-6)
        xf = xf.clamp(-clip_lim.unsqueeze(-1), clip_lim.unsqueeze(-1))
        row_amax = xf.abs().amax(dim=-1)
    row_scale = torch.where(row_amax > 1e-12, row_amax * (1.0 / 448.0), torch.ones_like(row_amax))
    inv_scale = torch.where(row_amax > 1e-12, 448.0 / row_amax.clamp_min(1e-12), torch.zeros_like(row_amax))
    scaled = xf * inv_scale.unsqueeze(-1)
    if use_sr:
        idx = torch.arange(scaled.numel(), dtype=torch.int64, device=scaled.device).view_as(scaled)
        q_u8 = _e4m3fn_quantize_f32_sr(scaled, idx ^ int(sr_seed))
    else:
        q_u8 = _e4m3fn_quantize_f32(scaled)
    q_out = q_u8.view(out_dtype) if out_dtype != torch.uint8 else q_u8
    return q_out, row_scale.to(scale_dtype)


def e4m3fn_dequantize_rows(q_u8: torch.Tensor, row_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize per-row E4M3FN uint8/float8_e4m3fn tensor back to float32."""
    return _e4m3fn_dequantize_u8(q_u8) * row_scale.to(torch.float32).unsqueeze(-1)


def _h2_can_fwht(d_k: int, d_v: int) -> bool:
    return d_k == d_v and d_k > 0 and (d_k & (d_k - 1)) == 0


def gdn_state_to_h2_fp8(
    state_f32: torch.Tensor,
    pace_clip_alpha: float = 0.0,
    last_decay: float = 1.0,
    use_sr: bool = False,
    sr_seed: int = 0,
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conjugate FP32 GDN state S [B, H_v, D, D] to H_D S H_D and quantize to per-row E4M3FN."""
    sf = state_f32.to(torch.float32)
    if _h2_can_fwht(int(sf.shape[-2]), int(sf.shape[-1])):
        s_hat = _fwht_last_dim_gdn(_fwht_last_dim_gdn(sf).transpose(-1, -2)).transpose(-1, -2)
    else:
        s_hat = sf
    return e4m3fn_quantize_rows(
        s_hat,
        pace_clip_alpha=pace_clip_alpha,
        last_decay=last_decay,
        use_sr=use_sr,
        sr_seed=sr_seed,
        scale_dtype=scale_dtype,
        out_dtype=out_dtype,
    )


def gdn_state_from_h2_fp8(
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize and un-conjugate H_D-basis E4M3FN state back to standard FP32 GDN state."""
    s_hat = e4m3fn_dequantize_rows(state_fp8, state_row_scale)
    if _h2_can_fwht(int(s_hat.shape[-2]), int(s_hat.shape[-1])):
        return _fwht_last_dim_gdn(_fwht_last_dim_gdn(s_hat).transpose(-1, -2)).transpose(-1, -2)
    return s_hat


def _dice_splitmix64_u01(seed: int, idx: torch.Tensor) -> torch.Tensor:
    """Bit-identical Python/PyTorch counterpart to gdn_dice_u01 in mate_gdn.cu."""
    z = (idx.to(torch.int64) + int(seed)) ^ 0x517CC1B727220A95
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * 0x1CE4E5B958476D1D
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * 0x2545F4914F6CDD1D
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    mant = (z & 0xFFFFFF).to(torch.float32)
    return (mant + 0.5) * (1.0 / 16777216.0)


def gdn_replay_fold_h2_fp8_ref(
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    tape_len_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    pace_clip_alpha: float = 0.0,
) -> None:
    """Pure-PyTorch reference matching mate_cuda_gdn_replay_fold_h2_fp8."""
    bs_sz = int(state_fp8.shape[0])
    head_dim = int(state_fp8.shape[2])
    key_dim = int(num_k_heads) * head_dim
    val_dim = int(num_v_heads) * head_dim
    rep = int(num_v_heads) // int(num_k_heads)
    tape_cap = int(tape_qkv.shape[1])
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)

    for b in range(bs_sz):
        w_valid = int(tape_len_t[b].item())
        if w_valid <= 0:
            continue
        w_valid = min(w_valid, tape_cap)
        s_hat = e4m3fn_dequantize_rows(state_fp8[b], state_row_scale[b])  # [H_v, D, D]
        last_decay = torch.ones((num_v_heads,), dtype=torch.float32, device=s_hat.device)
        for t in range(w_valid):
            tok_qkv = tape_qkv[b, t].to(torch.float32)
            _, k_raw, v_raw = torch.split(tok_qkv, [key_dim, key_dim, val_dim], dim=-1)
            k = k_raw.view(num_k_heads, head_dim).repeat_interleave(rep, dim=0)
            v = v_raw.view(num_v_heads, head_dim)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            k_hat = _fwht_last_dim_gdn(k)
            v_hat = _fwht_last_dim_gdn(v)
            a_v = tape_a[b, t].to(torch.float32)
            b_v = tape_b[b, t].to(torch.float32)
            decay = (neg_exp_alog * torch.nn.functional.softplus(a_v + dt_f32)).exp()
            beta = torch.sigmoid(b_v)
            last_decay = decay
            s_hat = s_hat * decay[:, None, None]
            kv_mem = (s_hat * k_hat.unsqueeze(-1)).sum(dim=-2)
            delta = (v_hat - kv_mem) * beta.unsqueeze(-1)
            s_hat = s_hat + k_hat.unsqueeze(-1) * delta.unsqueeze(-2)
        for hv in range(num_v_heads):
            q_u8, rsc = e4m3fn_quantize_rows(
                s_hat[hv],
                pace_clip_alpha=pace_clip_alpha,
                last_decay=float(last_decay[hv].item()),
            )
            state_fp8[b, hv].copy_(q_u8)
            state_row_scale[b, hv].copy_(rsc)


def gdn_tree_verify_ref(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    tape_len_t: torch.Tensor,
    parent_idx_t: torch.Tensor,
    out_signs: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    subspace_dim: int,
    norm_eps: float,
    return_float: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Pure-PyTorch read-only ReplaySSM tree-verify reference (FP32 or H2-FP8 checkpoint)."""
    bs_sz = int(state_ckpt.shape[0])
    m_tok = int(qkv_tree.shape[1])
    head_k_dim = int(state_ckpt.shape[2])
    head_v_dim = int(state_ckpt.shape[3])
    key_dim = int(num_k_heads) * head_k_dim
    val_dim = int(num_v_heads) * head_v_dim
    rep = int(num_v_heads) // int(num_k_heads)
    is_h2_fp8 = state_ckpt.element_size() == 1
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)
    parents = [int(p) for p in parent_idx_t.detach().cpu().tolist()]

    def _step(
        s_in: torch.Tensor,
        qkv_row: torch.Tensor,
        a_row: torch.Tensor,
        b_row: torch.Tensor,
        z_row: Optional[torch.Tensor],
        emit: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_raw, k_raw, v_raw = torch.split(qkv_row.to(torch.float32), [key_dim, key_dim, val_dim], dim=-1)
        q = q_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
        k = k_raw.view(num_k_heads, head_k_dim).repeat_interleave(rep, dim=0)
        v = v_raw.view(num_v_heads, head_v_dim)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (head_k_dim ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        if is_h2_fp8:
            k = _fwht_last_dim_gdn(k)
            v = _fwht_last_dim_gdn(v)
            if emit:
                q = _fwht_last_dim_gdn(q)
        decay = (neg_exp_alog * torch.nn.functional.softplus(a_row.to(torch.float32) + dt_f32)).exp()
        beta = torch.sigmoid(b_row.to(torch.float32))
        s_new = s_in * decay[:, None, None]
        kv_mem = (s_new * k.unsqueeze(-1)).sum(dim=-2)
        delta = (v - kv_mem) * beta.unsqueeze(-1)
        s_new = s_new + k.unsqueeze(-1) * delta.unsqueeze(-2)
        if not emit:
            return s_new, None
        out = (s_new * q.unsqueeze(-1)).sum(dim=-2)
        if is_h2_fp8:
            out = _fwht_last_dim_gdn(out)
        out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + float(norm_eps))
        assert z_row is not None
        z_v = z_row.to(torch.float32).view(num_v_heads, head_v_dim)
        out = out * nw_f32 * torch.nn.functional.silu(z_v)
        return s_new, out.reshape(val_dim)

    out_f32 = torch.empty((bs_sz, m_tok, val_dim), dtype=torch.float32, device=qkv_tree.device)
    tape_cap = int(tape_qkv.shape[1]) if (tape_qkv is not None and tape_qkv.ndim == 3) else 0

    for b in range(bs_sz):
        if is_h2_fp8:
            assert state_row_scale_opt is not None
            s_root = e4m3fn_dequantize_rows(state_ckpt[b], state_row_scale_opt[b])
        else:
            s_root = state_ckpt[b].to(torch.float32).clone()
        w_valid = int(tape_len_t[b].item()) if (tape_len_t is not None and tape_cap > 0) else 0
        w_valid = max(0, min(w_valid, tape_cap))
        for t in range(w_valid):
            s_root, _ = _step(s_root, tape_qkv[b, t], tape_a[b, t], tape_b[b, t], None, False)

        # Keep tree node states locally in Python (zero writes to state_ckpt!).
        node_states: list[torch.Tensor] = []
        for m in range(m_tok):
            p = parents[m]
            s_parent = s_root if p < 0 else node_states[p]
            s_m, o_m = _step(s_parent, qkv_tree[b, m], a_tree[b, m], b_tree[b, m], z_tree[b, m], True)
            assert o_m is not None
            node_states.append(s_m)
            out_f32[b, m].copy_(o_m)

    if return_float or out_signs is None:
        return out_f32.to(qkv_tree.dtype)

    n_groups = val_dim // int(subspace_dim)
    signed = out_f32 * out_signs[:val_dim].to(torch.float32).view(1, 1, val_dim)
    rot = _fwht_last_dim_gdn(signed.view(bs_sz, m_tok, n_groups, int(subspace_dim)))
    amax = rot.abs().amax(dim=-1)
    out_sc = torch.where(amax > 1e-8, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv_sc = torch.where(amax > 1e-8, 127.0 / amax.clamp_min(1e-8), torch.zeros_like(amax))
    out_i8 = torch.round(rot * inv_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(bs_sz, m_tok, val_dim)
    return out_i8, out_sc


def spec_verify_and_advance_ref(
    draft_tokens: torch.Tensor,
    target_logits_or_toks: torch.Tensor,
    draft_probs_opt: Optional[torch.Tensor],
    dice_seeds_i64: Optional[torch.Tensor],
    pos_t: torch.Tensor,
    seq_len_t: torch.Tensor,
    tape_len_t: Optional[torch.Tensor],
    out_accepted_toks: torch.Tensor,
    out_n_accepted: torch.Tensor,
    temperature: float,
) -> None:
    """Pure-PyTorch reference matching mate_cuda_spec_verify_and_advance."""
    bs_sz, k_draft = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    out_stride = int(out_accepted_toks.shape[1])
    has_logits = target_logits_or_toks.ndim == 3
    n_target = int(target_logits_or_toks.shape[1])
    has_dprobs = draft_probs_opt is not None and draft_probs_opt.numel() >= bs_sz * k_draft
    has_seeds = dice_seeds_i64 is not None and dice_seeds_i64.numel() > 0
    seeds_stride = int(dice_seeds_i64.shape[1]) if (has_seeds and dice_seeds_i64.ndim >= 2) else 1

    for b in range(bs_sz):
        d_row = draft_tokens[b]
        n_acc = 0
        bonus_tok = -1
        if not has_logits:
            t_row = target_logits_or_toks[b]
            while n_acc < k_draft and n_acc < n_target and int(d_row[n_acc].item()) == int(t_row[n_acc].item()):
                n_acc += 1
            bonus_tok = int(t_row[n_acc].item()) if n_acc < n_target else -1
        elif temperature <= 0.0 or not has_dprobs:
            vocab = int(target_logits_or_toks.shape[2])
            idx_v = torch.arange(vocab, dtype=torch.int64, device=target_logits_or_toks.device)
            tgt_toks: list[int] = []
            for pos_i in range(n_target):
                row_l = target_logits_or_toks[b, pos_i].to(torch.float32)
                if temperature > 0.0:
                    seed_i = (
                        int(dice_seeds_i64[b, min(pos_i, seeds_stride - 1)].item())
                        if has_seeds
                        else (pos_i + 1)
                    )
                    u = _dice_splitmix64_u01(seed_i, idx_v)
                    g = -torch.log(-torch.log(u))
                    row_l = row_l / float(temperature) + g
                tgt_toks.append(int(torch.argmax(row_l).item()))
            while n_acc < k_draft and n_acc < n_target and int(d_row[n_acc].item()) == tgt_toks[n_acc]:
                n_acc += 1
            bonus_tok = tgt_toks[n_acc] if n_acc < n_target else -1
        else:
            vocab = int(target_logits_or_toks.shape[2])
            idx_v = torch.arange(vocab, dtype=torch.int64, device=target_logits_or_toks.device)
            q_row = draft_probs_opt[b].to(torch.float32)
            for pos_i in range(min(k_draft, n_target)):
                probs = torch.softmax(target_logits_or_toks[b, pos_i].to(torch.float32) / float(temperature), dim=-1)
                d_tok = int(d_row[pos_i].item())
                p_d = float(probs[d_tok].item()) if 0 <= d_tok < vocab else 0.0
                q_d = float(q_row[pos_i].item())
                seed_i = (
                    int(dice_seeds_i64[b, min(pos_i, seeds_stride - 1)].item())
                    if has_seeds
                    else (pos_i + 1)
                )
                u = float(_dice_splitmix64_u01(seed_i, torch.tensor([-1], dtype=torch.int64, device=probs.device)).item())
                if q_d > 0.0 and (u * q_d < p_d):
                    n_acc += 1
                else:
                    break
            if n_acc < n_target:
                probs = torch.softmax(target_logits_or_toks[b, n_acc].to(torch.float32) / float(temperature), dim=-1)
                if n_acc < k_draft:
                    rej_tok = int(d_row[n_acc].item())
                    if 0 <= rej_tok < vocab:
                        probs = probs.clone()
                        probs[rej_tok] = max(0.0, float(probs[rej_tok].item()) - float(q_row[n_acc].item()))
                base_seed = (
                    int(dice_seeds_i64[b, min(n_acc, seeds_stride - 1)].item())
                    if has_seeds
                    else (n_acc + 1)
                )
                sample_seed = base_seed ^ 0x4B1D3F5A7C9E2013
                u = _dice_splitmix64_u01(sample_seed, idx_v)
                g = -torch.log(-torch.log(u))
                scores = torch.where(probs > 1e-30, torch.log(probs.clamp_min(1e-30)) + g, -1e30 + g)
                bonus_tok = int(torch.argmax(scores).item())

        n_emitted = (n_acc + 1) if n_acc < n_target else n_target
        out_accepted_toks[b].fill_(-1)
        if n_acc > 0:
            out_accepted_toks[b, : min(n_acc, out_stride)].copy_(d_row[: min(n_acc, out_stride)])
        if n_acc < n_target and n_acc < out_stride:
            out_accepted_toks[b, n_acc] = bonus_tok
        out_n_accepted[b] = n_acc
        pos_t[b] = pos_t[b] + n_emitted
        seq_len_t[b] = seq_len_t[b] + n_emitted
        if tape_len_t is not None and tape_len_t.numel() > b:
            tape_len_t[b] = tape_len_t[b] + n_emitted


@torch.library.custom_op(
    "mate::gdn_replay_fold_h2_fp8",
    mutates_args=("state_fp8", "state_row_scale"),
)
def _op_gdn_replay_fold_h2_fp8(
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    tape_len_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    pace_clip_alpha: float,
) -> None:
    ext = get_cuda_ext()
    ext.mate_cuda_gdn_replay_fold_h2_fp8(
        tape_qkv,
        tape_a,
        tape_b,
        A_log,
        dt_bias,
        state_fp8,
        state_row_scale,
        tape_len_t,
        int(num_k_heads),
        int(num_v_heads),
        float(pace_clip_alpha),
    )


@_op_gdn_replay_fold_h2_fp8.register_fake
def _fake_gdn_replay_fold_h2_fp8(
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    tape_len_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    pace_clip_alpha: float,
) -> None:
    return None


@torch.library.custom_op("mate::gdn_tree_verify_fwht_i8", mutates_args=())
def _op_gdn_tree_verify_fwht_i8(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    tape_len_t: torch.Tensor,
    parent_idx_t: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    out_i8, out_sc = ext.mate_cuda_gdn_tree_verify_fwht_i8(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv,
        tape_a,
        tape_b,
        tape_len_t,
        parent_idx_t,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


@_op_gdn_tree_verify_fwht_i8.register_fake
def _fake_gdn_tree_verify_fwht_i8(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    tape_len_t: torch.Tensor,
    parent_idx_t: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    val_dim = int(num_v_heads) * 128
    n_groups = val_dim // int(subspace_dim)
    return (
        torch.empty((state_ckpt.shape[0], qkv_tree.shape[1], val_dim), dtype=torch.int8, device=qkv_tree.device),
        torch.empty((state_ckpt.shape[0], qkv_tree.shape[1], n_groups), dtype=torch.float32, device=qkv_tree.device),
    )


def gdn_replay_fold_h2_fp8(
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    tape_len_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    pace_clip_alpha: float = 0.0,
) -> None:
    """ReplaySSM + PACE + H2-GDN FP8 checkpoint fold (CUDA kernel or CPU reference)."""
    if not state_fp8.is_cuda:
        gdn_replay_fold_h2_fp8_ref(
            tape_qkv,
            tape_a,
            tape_b,
            A_log,
            dt_bias,
            state_fp8,
            state_row_scale,
            tape_len_t,
            int(num_k_heads),
            int(num_v_heads),
            float(pace_clip_alpha),
        )
        return
    if _use_direct_ext():
        get_cuda_ext().mate_cuda_gdn_replay_fold_h2_fp8(
            tape_qkv,
            tape_a,
            tape_b,
            A_log,
            dt_bias,
            state_fp8,
            state_row_scale,
            tape_len_t,
            int(num_k_heads),
            int(num_v_heads),
            float(pace_clip_alpha),
        )
        return
    torch.ops.mate.gdn_replay_fold_h2_fp8(
        tape_qkv,
        tape_a,
        tape_b,
        A_log,
        dt_bias,
        state_fp8,
        state_row_scale,
        tape_len_t,
        int(num_k_heads),
        int(num_v_heads),
        float(pace_clip_alpha),
    )


def gdn_tree_verify_fwht_i8(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv: torch.Tensor,
    tape_a: torch.Tensor,
    tape_b: torch.Tensor,
    tape_len_t: torch.Tensor,
    parent_idx_t: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read-only ReplaySSM tree-verify forward emitting [B, M, val_dim] FWHT-int8 outputs."""
    if not state_ckpt.is_cuda:
        res = gdn_tree_verify_ref(
            qkv_tree,
            z_tree,
            a_tree,
            b_tree,
            A_log,
            dt_bias,
            norm_w,
            state_ckpt,
            state_row_scale_opt,
            tape_qkv,
            tape_a,
            tape_b,
            tape_len_t,
            parent_idx_t,
            out_signs,
            int(num_k_heads),
            int(num_v_heads),
            int(subspace_dim),
            float(norm_eps),
            return_float=False,
        )
        assert isinstance(res, tuple)
        return res
    if _use_direct_ext():
        out_i8, out_sc = get_cuda_ext().mate_cuda_gdn_tree_verify_fwht_i8(
            qkv_tree,
            z_tree,
            a_tree,
            b_tree,
            A_log,
            dt_bias,
            norm_w,
            state_ckpt,
            state_row_scale_opt,
            tape_qkv,
            tape_a,
            tape_b,
            tape_len_t,
            parent_idx_t,
            out_signs,
            int(num_k_heads),
            int(num_v_heads),
            int(subspace_dim),
            float(norm_eps),
        )
        return out_i8, out_sc
    return torch.ops.mate.gdn_tree_verify_fwht_i8(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv,
        tape_a,
        tape_b,
        tape_len_t,
        parent_idx_t,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(subspace_dim),
        float(norm_eps),
    )


def spec_verify_and_advance(
    draft_tokens: torch.Tensor,
    target_logits_or_toks: torch.Tensor,
    draft_probs_opt: Optional[torch.Tensor],
    dice_seeds_i64: Optional[torch.Tensor],
    pos_t: torch.Tensor,
    seq_len_t: torch.Tensor,
    tape_len_t: Optional[torch.Tensor],
    out_accepted_toks: torch.Tensor,
    out_n_accepted: torch.Tensor,
    temperature: float = 0.0,
) -> None:
    """CUDA-Graph-safe device-side greedy/DICE verify and in-place pos/seq/tape advance."""
    if not draft_tokens.is_cuda:
        spec_verify_and_advance_ref(
            draft_tokens,
            target_logits_or_toks,
            draft_probs_opt,
            dice_seeds_i64,
            pos_t,
            seq_len_t,
            tape_len_t,
            out_accepted_toks,
            out_n_accepted,
            float(temperature),
        )
        return
    ext = get_cuda_ext()
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=draft_tokens.device)
    empty_i64 = torch.empty((0,), dtype=torch.int64, device=draft_tokens.device)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=draft_tokens.device)
    ext.mate_cuda_spec_verify_and_advance(
        draft_tokens,
        target_logits_or_toks,
        draft_probs_opt if draft_probs_opt is not None else empty_f32,
        dice_seeds_i64 if dice_seeds_i64 is not None else empty_i64,
        pos_t,
        seq_len_t,
        tape_len_t if tape_len_t is not None else empty_i32,
        out_accepted_toks,
        out_n_accepted,
        float(temperature),
    )


# Single-Pass Closed-Form TreeWY + Bole, H2-FP8 Decode, and Dilated Conv1d Ring


def _resolve_gdn_state_mode(state: torch.Tensor, state_mode: int = -1) -> int:
    if state_mode >= 0:
        if state_mode not in (GDN_STATE_FP32, GDN_STATE_BF16_SR, GDN_STATE_H2_FP8):
            raise ValueError(f"state_mode must be 0, 1, or 2, got {state_mode}")
        return int(state_mode)
    if state.element_size() == 1:
        return GDN_STATE_H2_FP8
    if state.dtype == torch.bfloat16:
        return GDN_STATE_BF16_SR
    return GDN_STATE_FP32


def parent_idx_to_ancestor_mask(
    parent_idx_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Build (anc_mask [N,N], strict_anc_mask [N,N], topo_order) from parent_idx [N] (-1 for root)."""
    parents = [int(p) for p in parent_idx_t.detach().cpu().tolist()]
    n = len(parents)
    placed = [False] * n
    topo: list[int] = []
    for _ in range(n):
        if len(topo) == n:
            break
        for i in range(n):
            if placed[i]:
                continue
            p = parents[i]
            if p < 0 or (0 <= p < n and placed[p]):
                topo.append(i)
                placed[i] = True
    for i in range(n):
        if not placed[i]:
            topo.append(i)
            placed[i] = True

    anc = torch.zeros((n, n), dtype=torch.bool, device=parent_idx_t.device)
    sanc = torch.zeros((n, n), dtype=torch.bool, device=parent_idx_t.device)
    for i in topo:
        p = parents[i]
        if 0 <= p < n:
            sanc[i] = anc[p]
            anc[i] = anc[p]
        anc[i, i] = True
    return anc, sanc, topo


def ancestor_mask_to_parent_idx(strict_anc_mask: torch.Tensor) -> torch.Tensor:
    """Recover parent_idx [N] int32 (-1 for root) from a strict ancestor mask ([N,N] bool or [N] bitmask)."""
    if strict_anc_mask.ndim == 1:
        n = int(strict_anc_mask.shape[0])
        bits = strict_anc_mask.detach().cpu().to(torch.int64).tolist()
        mat = torch.zeros((n, n), dtype=torch.bool)
        for i, m in enumerate(bits):
            for j in range(n):
                if (m >> j) & 1:
                    mat[i, j] = True
    elif strict_anc_mask.ndim == 2:
        mat = strict_anc_mask.detach().cpu().to(torch.bool)
        n = int(mat.shape[0])
        mat = mat.clone()
        mat.fill_diagonal_(False)
    else:
        raise ValueError("strict_anc_mask must be 1D bitmask [N] or 2D bool matrix [N, N]")

    depths = mat.sum(dim=-1).tolist()
    parents: list[int] = []
    for i in range(n):
        best_p = -1
        best_d = -1
        for j in range(n):
            if bool(mat[i, j].item()) and depths[j] > best_d:
                best_d = depths[j]
                best_p = j
        parents.append(best_p)
    return torch.tensor(parents, dtype=torch.int32, device=strict_anc_mask.device)


def _bf16_sr_ref(x: torch.Tensor, seed_base: int) -> torch.Tensor:
    """Deterministic lowbias32 stochastic rounding float32 -> bfloat16."""
    xf = x.to(torch.float32).contiguous()
    idx = torch.arange(xf.numel(), dtype=torch.int64, device=xf.device).view_as(xf)
    h = _lowbias32_u32(idx ^ int(seed_base))
    u = xf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    is_special = (u & 0x7F800000) == 0x7F800000
    u_sr = torch.where(is_special, u, (u + (h & 0xFFFF)) & 0xFFFFFFFF)
    bf16_u16 = (u_sr >> 16).to(torch.int16)
    return bf16_u16.contiguous().view(torch.bfloat16)


def gdn_decode_step_h2fp8_ref(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    use_sr: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference matching mate_cuda_gdn_decode_step_h2fp8 (state_mode=2)."""
    bs_sz = int(state_fp8.shape[0])
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    rep = hv // hk
    use_fwht = _h2_can_fwht(dk, dv)

    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)

    qkv_f32 = qkv.to(torch.float32).view(bs_sz, key_dim * 2 + val_dim)
    z_f32 = z.to(torch.float32).view(bs_sz, hv, dv)
    a_f32 = a.to(torch.float32).view(bs_sz, hv)
    b_f32 = b.to(torch.float32).view(bs_sz, hv)

    q_raw, k_raw, v_raw = torch.split(qkv_f32, [key_dim, key_dim, val_dim], dim=-1)
    q = q_raw.view(bs_sz, hk, dk).repeat_interleave(rep, dim=1)
    k = k_raw.view(bs_sz, hk, dk).repeat_interleave(rep, dim=1)
    v = v_raw.view(bs_sz, hv, dv)

    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    if use_fwht:
        q = _fwht_last_dim_gdn(q)
        k = _fwht_last_dim_gdn(k)
        v = _fwht_last_dim_gdn(v)

    decay = (neg_exp_alog.view(1, hv) * torch.nn.functional.softplus(a_f32 + dt_f32.view(1, hv))).exp()
    beta = torch.sigmoid(b_f32)

    s_hat = e4m3fn_dequantize_rows(state_fp8, state_row_scale)
    s_hat = s_hat * decay[:, :, None, None]
    kv_mem = (s_hat * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    s_hat = s_hat + k.unsqueeze(-1) * delta.unsqueeze(-2)

    out = (s_hat * q.unsqueeze(-1)).sum(dim=-2)
    if use_fwht:
        out = _fwht_last_dim_gdn(out)
    out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + float(norm_eps))
    out = out * nw_f32.view(1, 1, dv) * torch.nn.functional.silu(z_f32)

    raw_fp8 = state_fp8.view(torch.uint8) if state_fp8.dtype != torch.uint8 else state_fp8
    sc_dtype = state_row_scale.dtype
    for b_idx in range(bs_sz):
        for h_idx in range(hv):
            dec_bits = int(decay[b_idx, h_idx].to(torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
            beta_bits = int(beta[b_idx, h_idx].to(torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
            q0_bits = int(q[b_idx, h_idx, 0].to(torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
            step_salt = (
                ((dec_bits * 0x9E3779B1) & 0xFFFFFFFF)
                ^ ((beta_bits * 0x85EBCA6B) & 0xFFFFFFFF)
                ^ ((q0_bits * 0xC2B2AE35) & 0xFFFFFFFF)
            )
            q_u8, rsc = e4m3fn_quantize_rows(
                s_hat[b_idx, h_idx],
                pace_clip_alpha=pace_clip_alpha,
                last_decay=float(decay[b_idx, h_idx].item()),
                use_sr=use_sr,
                sr_seed=(step_salt ^ (b_idx * 0x85EBCA6B) ^ (h_idx << 14)) & 0xFFFFFFFF,
                scale_dtype=sc_dtype,
            )
            raw_fp8[b_idx, h_idx].copy_(q_u8)
            state_row_scale[b_idx, h_idx].copy_(rsc)

    return out.reshape(bs_sz, val_dim).to(qkv.dtype)


def gdn_decode_step_ref(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Pure-PyTorch FP32 / BF16-SR single-step GDN decode reference (state_mode in {0, 1})."""
    bs_sz = int(state.shape[0])
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    rep = hv // hk
    is_bf16 = state.dtype == torch.bfloat16

    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)

    qkv_f32 = qkv.to(torch.float32).view(bs_sz, key_dim * 2 + val_dim)
    z_f32 = z.to(torch.float32).view(bs_sz, hv, dv)
    a_f32 = a.to(torch.float32).view(bs_sz, hv)
    b_f32 = b.to(torch.float32).view(bs_sz, hv)

    q_raw, k_raw, v_raw = torch.split(qkv_f32, [key_dim, key_dim, val_dim], dim=-1)
    q = q_raw.view(bs_sz, hk, dk).repeat_interleave(rep, dim=1)
    k = k_raw.view(bs_sz, hk, dk).repeat_interleave(rep, dim=1)
    v = v_raw.view(bs_sz, hv, dv)

    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    decay = (neg_exp_alog.view(1, hv) * torch.nn.functional.softplus(a_f32 + dt_f32.view(1, hv))).exp()
    beta = torch.sigmoid(b_f32)

    s_f32 = state.to(torch.float32)
    s_f32 = s_f32 * decay[:, :, None, None]
    kv_mem = (s_f32 * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    s_f32 = s_f32 + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (s_f32 * q.unsqueeze(-1)).sum(dim=-2)
    out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + float(norm_eps))
    out = out * nw_f32.view(1, 1, dv) * torch.nn.functional.silu(z_f32)

    if is_bf16:
        state.copy_(_bf16_sr_ref(s_f32, seed_base=int(state.data_ptr()) & 0xFFFFFFFF))
    else:
        state.copy_(s_f32)
    return out.reshape(bs_sz, val_dim).to(qkv.dtype)


def gdn_treewy_verify_ref(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor] = None,
    tape_qkv_opt: Optional[torch.Tensor] = None,
    tape_a_opt: Optional[torch.Tensor] = None,
    tape_b_opt: Optional[torch.Tensor] = None,
    tape_len_t_opt: Optional[torch.Tensor] = None,
    parent_idx_t: Optional[torch.Tensor] = None,
    strict_ancestor_mask_t: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    num_k_heads: int = 1,
    num_v_heads: int = 1,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    state_mode: int = -1,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    output_gate_type: str = "silu",
) -> torch.Tensor:
    """Closed-form single-pass TreeWY + Bole DeltaNet tree verifier (pure PyTorch reference).

    Loads S_0 once per batch/head, forms strict-ancestor Gram matrix
    M[i, j] = beta_j * G_{j->i} * <k_i, k_j>, solves (I + M) U = V - diag(G_{0->.})(S_0^T K)
    by topological forward substitution, recovers exact outputs O_i, and optionally commits
    accept_path in-place via S_new = G_{0->last} S_0 + sum_{j in path} G_{j->last} k_j (beta_j u_j)^T.
    """
    if parent_idx_t is None:
        if strict_ancestor_mask_t is None:
            raise ValueError("either parent_idx_t or strict_ancestor_mask_t must be provided")
        parent_idx_t = ancestor_mask_to_parent_idx(strict_ancestor_mask_t)

    bs_sz = int(state_ckpt.shape[0])
    n_nodes = int(qkv_tree.shape[1])
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    rep = hv // hk
    smode = _resolve_gdn_state_mode(state_ckpt, state_mode)
    is_h2_fp8 = smode == GDN_STATE_H2_FP8
    use_fwht = is_h2_fp8 and _h2_can_fwht(dk, dv)

    if bs_sz == 0 or n_nodes == 0:
        return torch.empty((bs_sz, n_nodes, val_dim), dtype=qkv_tree.dtype, device=qkv_tree.device)
    if n_nodes > 32:
        raise ValueError(f"gdn_treewy_verify supports N <= 32, got {n_nodes}")

    anc_mask, sanc_mask, topo = parent_idx_to_ancestor_mask(parent_idx_t)
    parents = [int(p) for p in parent_idx_t.detach().cpu().tolist()]
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)
    tape_cap = int(tape_qkv_opt.shape[1]) if (tape_qkv_opt is not None and tape_qkv_opt.ndim == 3) else 0

    out_f32 = torch.empty((bs_sz, n_nodes, val_dim), dtype=torch.float32, device=qkv_tree.device)

    for b_idx in range(bs_sz):
        # 1. Load recurrent state S_0 ONCE from state_ckpt.
        if is_h2_fp8:
            if state_row_scale_opt is None:
                raise ValueError("state_row_scale_opt is required when state_mode=2 (H2-FP8)")
            s0 = e4m3fn_dequantize_rows(state_ckpt[b_idx], state_row_scale_opt[b_idx])
        else:
            s0 = state_ckpt[b_idx].to(torch.float32).clone()

        # Fold optional pending ReplaySSM tape once into S_0.
        w_valid = int(tape_len_t_opt[b_idx].item()) if (tape_len_t_opt is not None and tape_cap > 0) else 0
        w_valid = max(0, min(w_valid, tape_cap))
        for t in range(w_valid):
            assert tape_qkv_opt is not None and tape_a_opt is not None and tape_b_opt is not None
            _, kt_raw, vt_raw = torch.split(tape_qkv_opt[b_idx, t].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1)
            kt = kt_raw.view(hk, dk).repeat_interleave(rep, dim=0)
            vt = vt_raw.view(hv, dv)
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            if use_fwht:
                kt = _fwht_last_dim_gdn(kt)
                vt = _fwht_last_dim_gdn(vt)
            dt_decay = (neg_exp_alog * torch.nn.functional.softplus(tape_a_opt[b_idx, t].to(torch.float32) + dt_f32)).exp()
            dt_beta = torch.sigmoid(tape_b_opt[b_idx, t].to(torch.float32))
            s0 = s0 * dt_decay[:, None, None]
            kv_m = (s0 * kt.unsqueeze(-1)).sum(dim=-2)
            s0 = s0 + kt.unsqueeze(-1) * ((vt - kv_m) * dt_beta.unsqueeze(-1)).unsqueeze(-2)

        # 2. Preprocess all N tree nodes [H_v, N, D].
        q_raw, k_raw, v_raw = torch.split(qkv_tree[b_idx].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1)
        q = q_raw.view(n_nodes, hk, dk).repeat_interleave(rep, dim=1).transpose(0, 1)  # [H_v, N, D_k]
        k = k_raw.view(n_nodes, hk, dk).repeat_interleave(rep, dim=1).transpose(0, 1)  # [H_v, N, D_k]
        v = v_raw.view(n_nodes, hv, dv).transpose(0, 1)  # [H_v, N, D_v]
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        if use_fwht:
            q = _fwht_last_dim_gdn(q)
            k = _fwht_last_dim_gdn(k)
            v = _fwht_last_dim_gdn(v)

        a_n = a_tree[b_idx].to(torch.float32).transpose(0, 1)  # [H_v, N]
        b_n = b_tree[b_idx].to(torch.float32).transpose(0, 1)  # [H_v, N]
        g_n = neg_exp_alog.unsqueeze(-1) * torch.nn.functional.softplus(a_n + dt_f32.unsqueeze(-1))  # [H_v, N]
        beta_n = torch.sigmoid(b_n)  # [H_v, N]

        # Exact cumulative log-decays along tree paths (zero 0/0 division risk).
        log_g = torch.zeros_like(g_n)
        for i in topo:
            p = parents[i]
            if 0 <= p < n_nodes:
                log_g[:, i] = log_g[:, p] + g_n[:, i]
            else:
                log_g[:, i] = g_n[:, i]

        g_root = log_g.exp()  # [H_v, N] = G_{0->i}
        # Pairwise path decays G_{j->i} = exp(L_i - L_j) for j in anc(i).
        diff_log = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).clamp(max=0.0)  # [H_v, N, N]
        g_pair = torch.where(anc_mask.unsqueeze(0), diff_log.exp(), torch.zeros_like(diff_log))

        # 3. Form strict-ancestor Gram matrix M[i,j] = beta_j * G_{j->i} * <k_i, k_j>
        #    and ancestor QK matrix QK[i,j] = beta_j * G_{j->i} * <q_i, k_j>.
        kk = torch.matmul(k, k.transpose(-1, -2))  # [H_v, N, N]
        qk = torch.matmul(q, k.transpose(-1, -2))  # [H_v, N, N]
        coeff = beta_n.unsqueeze(-2) * g_pair  # [H_v, N, N]
        mat_m = torch.where(sanc_mask.unsqueeze(0), coeff * kk, torch.zeros_like(kk))
        mat_qk = torch.where(anc_mask.unsqueeze(0), coeff * qk, torch.zeros_like(qk))

        # 4. Single-pass contractions with S_0: S_0^T K and S_0^T Q.
        s0_k = torch.matmul(k, s0)  # [H_v, N, D_v]
        s0_q = torch.matmul(q, s0)  # [H_v, N, D_v]
        rhs = v - g_root.unsqueeze(-1) * s0_k  # [H_v, N, D_v]

        # 5. Forward substitution in topological order: (I + M) U = rhs.
        u = rhs.clone()
        for i in topo:
            sanc_idx = torch.nonzero(sanc_mask[i], as_tuple=False).flatten()
            if sanc_idx.numel() > 0:
                # u[:, i, :] -= sum_{j in sanc(i)} M[:, i, j] * u[:, j, :]
                contrib = (mat_m[:, i, sanc_idx].unsqueeze(-1) * u[:, sanc_idx, :]).sum(dim=1)
                u[:, i, :] = u[:, i, :] - contrib

        # 6. Recover exact outputs O_i = G_{0->i} (S_0^T q_i) + sum_{j in anc(i)} QK[i,j] * u_j.
        o_raw = g_root.unsqueeze(-1) * s0_q + torch.matmul(mat_qk, u)  # [H_v, N, D_v]
        if use_fwht:
            o_raw = _fwht_last_dim_gdn(o_raw)

        # Fused RMSNormGated(O_i, z_i)
        o_norm = o_raw * torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + float(norm_eps))
        z_n = z_tree[b_idx].to(torch.float32).view(n_nodes, hv, dv).transpose(0, 1)  # [H_v, N, D_v]
        gate_kind = str(output_gate_type).strip().lower()
        if gate_kind == "sigmoid":
            z_gate = torch.sigmoid(z_n)
        elif gate_kind in ("silu", "swish"):
            z_gate = torch.nn.functional.silu(z_n)
        else:
            raise ValueError(f"unsupported GDN output_gate_type: {output_gate_type!r}")
        o_gated = o_norm * nw_f32.view(1, 1, dv) * z_gate
        out_f32[b_idx].copy_(o_gated.transpose(0, 1).reshape(n_nodes, val_dim))

        # 7. Optional single-pass in-place commit of accepted path using closed-form U.
        if accept_path_opt is not None and accept_path_opt.numel() > 0:
            path_row = accept_path_opt[b_idx] if accept_path_opt.ndim >= 2 else accept_path_opt
            path_nodes: list[int] = []
            for raw_n in path_row.detach().cpu().tolist():
                ni = int(raw_n)
                if ni < 0 or ni >= n_nodes:
                    break
                path_nodes.append(ni)
            if path_nodes:
                last_n = path_nodes[-1]
                s_new = s0 * g_root[:, last_n][:, None, None]
                for j in path_nodes:
                    c_j = beta_n[:, j] * (log_g[:, last_n] - log_g[:, j]).clamp(max=0.0).exp()
                    d_j = u[:, j, :] * c_j.unsqueeze(-1)  # [H_v, D_v]
                    s_new = s_new + k[:, j, :].unsqueeze(-1) * d_j.unsqueeze(-2)
                if is_h2_fp8:
                    assert state_row_scale_opt is not None
                    raw_fp8 = state_ckpt.view(torch.uint8) if state_ckpt.dtype != torch.uint8 else state_ckpt
                    last_dec = g_n[:, last_n].exp()
                    for h_idx in range(hv):
                        q_u8, rsc = e4m3fn_quantize_rows(
                            s_new[h_idx],
                            pace_clip_alpha=pace_clip_alpha,
                            last_decay=float(last_dec[h_idx].item()),
                            scale_dtype=state_row_scale_opt.dtype,
                        )
                        raw_fp8[b_idx, h_idx].copy_(q_u8)
                        state_row_scale_opt[b_idx, h_idx].copy_(rsc)
                elif smode == GDN_STATE_BF16_SR:
                    state_ckpt[b_idx].copy_(
                        _bf16_sr_ref(s_new, seed_base=(int(state_ckpt.data_ptr()) ^ (b_idx * 0x85EBCA6B)) & 0xFFFFFFFF)
                    )
                else:
                    state_ckpt[b_idx].copy_(s_new)

    return out_f32.to(qkv_tree.dtype)


def gdn_treewy_commit_ref(
    qkv_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    accept_path_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int = -1,
    pace_clip_alpha: float = 0.0,
) -> None:
    """Pure-PyTorch reference matching mate_cuda_gdn_treewy_commit."""
    bs_sz = int(state.shape[0])
    n_nodes = int(qkv_tree.shape[1])
    if bs_sz == 0 or n_nodes == 0 or accept_path_t.numel() == 0:
        return
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    rep = hv // hk
    smode = _resolve_gdn_state_mode(state, state_mode)
    is_h2_fp8 = smode == GDN_STATE_H2_FP8
    use_fwht = is_h2_fp8 and _h2_can_fwht(dk, dv)
    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)

    for b_idx in range(bs_sz):
        path_row = accept_path_t[b_idx] if accept_path_t.ndim >= 2 else accept_path_t
        path_nodes: list[int] = []
        for raw_n in path_row.detach().cpu().tolist():
            ni = int(raw_n)
            if ni < 0 or ni >= n_nodes:
                break
            path_nodes.append(ni)
        if not path_nodes:
            continue
        if is_h2_fp8:
            assert state_row_scale_opt is not None
            s_cur = e4m3fn_dequantize_rows(state[b_idx], state_row_scale_opt[b_idx])
        else:
            s_cur = state[b_idx].to(torch.float32).clone()
        last_dec = torch.ones((hv,), dtype=torch.float32, device=s_cur.device)
        for node in path_nodes:
            _, k_raw, v_raw = torch.split(qkv_tree[b_idx, node].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1)
            k = k_raw.view(hk, dk).repeat_interleave(rep, dim=0)
            v = v_raw.view(hv, dv)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            if use_fwht:
                k = _fwht_last_dim_gdn(k)
                v = _fwht_last_dim_gdn(v)
            dec = (neg_exp_alog * torch.nn.functional.softplus(a_tree[b_idx, node].to(torch.float32) + dt_f32)).exp()
            beta = torch.sigmoid(b_tree[b_idx, node].to(torch.float32))
            last_dec = dec
            s_cur = s_cur * dec[:, None, None]
            kv_m = (s_cur * k.unsqueeze(-1)).sum(dim=-2)
            s_cur = s_cur + k.unsqueeze(-1) * ((v - kv_m) * beta.unsqueeze(-1)).unsqueeze(-2)
        if is_h2_fp8:
            assert state_row_scale_opt is not None
            raw_fp8 = state.view(torch.uint8) if state.dtype != torch.uint8 else state
            for h_idx in range(hv):
                q_u8, rsc = e4m3fn_quantize_rows(
                    s_cur[h_idx],
                    pace_clip_alpha=pace_clip_alpha,
                    last_decay=float(last_dec[h_idx].item()),
                    scale_dtype=state_row_scale_opt.dtype,
                )
                raw_fp8[b_idx, h_idx].copy_(q_u8)
                state_row_scale_opt[b_idx, h_idx].copy_(rsc)
        elif smode == GDN_STATE_BF16_SR:
            state[b_idx].copy_(
                _bf16_sr_ref(s_cur, seed_base=(int(state.data_ptr()) ^ (b_idx * 0x85EBCA6B)) & 0xFFFFFFFF)
            )
        else:
            state[b_idx].copy_(s_cur)


def conv1d_ring_commit_ref(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    accept_len_t: torch.Tensor,
    accept_path_opt: Optional[torch.Tensor] = None,
) -> None:
    """Pure-PyTorch selective O(1)-rollback commit to dilated conv1d ring buffer."""
    bs_sz, m_tok, _ = int(x_spec.shape[0]), int(x_spec.shape[1]), int(x_spec.shape[2])
    ring_len = int(ring_state.shape[2])
    for b_idx in range(bs_sz):
        n_acc = max(0, min(int(accept_len_t[b_idx].item()), m_tok))
        if n_acc <= 0:
            continue
        t0 = int(ring_pos_t[b_idx].item())
        path_row = None
        if accept_path_opt is not None and accept_path_opt.numel() > 0:
            path_row = accept_path_opt[b_idx] if accept_path_opt.ndim >= 2 else accept_path_opt
        written = 0
        for j in range(n_acc):
            if path_row is not None:
                if j >= int(path_row.numel()):
                    break
                node = int(path_row[j].item())
                if node < 0 or node >= m_tok:
                    break
            else:
                node = j
            slot = (t0 + j) % ring_len
            ring_state[b_idx, :, slot].copy_(x_spec[b_idx, node, :].to(ring_state.dtype))
            written += 1
        ring_pos_t[b_idx] = t0 + written


def conv1d_ring_verify_rollback_ref(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    parent_idx_opt: Optional[torch.Tensor] = None,
    accept_len_opt: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    dilation: int = 1,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch O(1) rollback dilated conv1d ring-buffer verify over chains or trees."""
    bs_sz, m_tok, channels = int(x_spec.shape[0]), int(x_spec.shape[1]), int(x_spec.shape[2])
    ring_len = int(ring_state.shape[2])
    k_sz = int(weight.shape[-1])
    d = int(dilation)
    if d < 1:
        raise ValueError(f"dilation must be >= 1, got {d}")
    min_ring = max(1, (k_sz - 1) * d)
    if ring_len < min_ring:
        raise ValueError(f"ring_len={ring_len} must be >= max(1, (K-1)*dilation)={min_ring}")

    w_f32 = weight.reshape(channels, k_sz).to(torch.float32)
    b_f32 = bias.reshape(channels).to(torch.float32) if (bias is not None and bias.numel() > 0) else None
    x_f32 = x_spec.to(torch.float32)
    st_f32 = ring_state.to(torch.float32)
    parents = (
        [int(p) for p in parent_idx_opt.detach().cpu().tolist()]
        if (parent_idx_opt is not None and parent_idx_opt.numel() > 0)
        else None
    )

    y_out = torch.empty((bs_sz, m_tok, channels), dtype=torch.float32, device=x_spec.device)
    for b_idx in range(bs_sz):
        t0 = int(ring_pos_t[b_idx].item())
        for m in range(m_tok):
            acc = b_f32.clone() if b_f32 is not None else torch.zeros((channels,), dtype=torch.float32, device=x_spec.device)
            if parents is None:
                for k in range(k_sz):
                    delta = (k_sz - 1 - k) * d
                    if delta <= m:
                        xv = x_f32[b_idx, m - delta, :]
                    else:
                        tau = t0 + m - delta
                        if tau >= 0:
                            xv = st_f32[b_idx, :, tau % ring_len]
                        else:
                            xv = torch.zeros_like(acc)
                    acc = acc + xv * w_f32[:, k]
            else:
                cur = m
                steps_past_root = 0
                for k in range(k_sz - 1, -1, -1):
                    if cur >= 0:
                        xv = x_f32[b_idx, cur, :]
                    else:
                        tau = t0 - steps_past_root
                        if tau >= 0:
                            xv = st_f32[b_idx, :, tau % ring_len]
                        else:
                            xv = torch.zeros_like(acc)
                    acc = acc + xv * w_f32[:, k]
                    if k > 0:
                        for _ in range(d):
                            if cur >= 0:
                                cur = parents[cur]
                                if cur < 0:
                                    steps_past_root = 1
                            else:
                                steps_past_root += 1
            if apply_silu:
                acc = torch.nn.functional.silu(acc)
            y_out[b_idx, m, :].copy_(acc)

    if accept_len_opt is not None and accept_len_opt.numel() >= bs_sz:
        conv1d_ring_commit_ref(x_spec, ring_state, ring_pos_t, accept_len_opt, accept_path_opt)
    return y_out.to(x_spec.dtype)


@torch.library.custom_op(
    "mate::gdn_decode_step_h2fp8",
    mutates_args=("state_fp8", "state_row_scale"),
)
def _op_gdn_decode_step_h2fp8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
    pace_clip_alpha: float,
    use_sr: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_gdn_decode_step_h2fp8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state_fp8,
        state_row_scale,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
        float(pace_clip_alpha),
        bool(use_sr),
    )


@_op_gdn_decode_step_h2fp8.register_fake
def _fake_gdn_decode_step_h2fp8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
    pace_clip_alpha: float,
    use_sr: bool,
) -> torch.Tensor:
    return torch.empty(
        (state_fp8.shape[0], int(num_v_heads) * int(head_v_dim)),
        dtype=qkv.dtype,
        device=qkv.device,
    )


@torch.library.custom_op("mate::gdn_treewy_verify", mutates_args=())
def _op_gdn_treewy_verify(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv_opt: Optional[torch.Tensor],
    tape_a_opt: Optional[torch.Tensor],
    tape_b_opt: Optional[torch.Tensor],
    tape_len_t_opt: Optional[torch.Tensor],
    parent_idx_t: torch.Tensor,
    accept_path_opt: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int,
    norm_eps: float,
    pace_clip_alpha: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_gdn_treewy_verify(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv_opt,
        tape_a_opt,
        tape_b_opt,
        tape_len_t_opt,
        parent_idx_t,
        accept_path_opt,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(state_mode),
        float(norm_eps),
        float(pace_clip_alpha),
    )


@_op_gdn_treewy_verify.register_fake
def _fake_gdn_treewy_verify(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv_opt: Optional[torch.Tensor],
    tape_a_opt: Optional[torch.Tensor],
    tape_b_opt: Optional[torch.Tensor],
    tape_len_t_opt: Optional[torch.Tensor],
    parent_idx_t: torch.Tensor,
    accept_path_opt: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int,
    norm_eps: float,
    pace_clip_alpha: float,
) -> torch.Tensor:
    return torch.empty(
        (state_ckpt.shape[0], qkv_tree.shape[1], int(num_v_heads) * int(head_v_dim)),
        dtype=qkv_tree.dtype,
        device=qkv_tree.device,
    )


@torch.library.custom_op("mate::conv1d_ring_verify_rollback", mutates_args=())
def _op_conv1d_ring_verify_rollback(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    parent_idx_opt: Optional[torch.Tensor],
    accept_len_opt: Optional[torch.Tensor],
    accept_path_opt: Optional[torch.Tensor],
    dilation: int,
    apply_silu: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_conv1d_ring_verify_rollback(
        x_spec,
        ring_state,
        ring_pos_t,
        weight,
        bias,
        parent_idx_opt,
        accept_len_opt,
        accept_path_opt,
        int(dilation),
        bool(apply_silu),
    )


@_op_conv1d_ring_verify_rollback.register_fake
def _fake_conv1d_ring_verify_rollback(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    parent_idx_opt: Optional[torch.Tensor],
    accept_len_opt: Optional[torch.Tensor],
    accept_path_opt: Optional[torch.Tensor],
    dilation: int,
    apply_silu: bool,
) -> torch.Tensor:
    return torch.empty_like(x_spec)


def gdn_decode_step_h2fp8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_fp8: torch.Tensor,
    state_row_scale: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    use_sr: bool = False,
) -> torch.Tensor:
    """Single-token H2-FP8 + PACE GDN decode step (state_mode=2; CUDA kernel or CPU reference)."""
    if not state_fp8.is_cuda:
        return gdn_decode_step_h2fp8_ref(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state_fp8,
            state_row_scale,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            float(norm_eps),
            float(pace_clip_alpha),
            bool(use_sr),
        )
    if _use_direct_ext():
        return get_cuda_ext().mate_cuda_gdn_decode_step_h2fp8(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state_fp8,
            state_row_scale,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            float(norm_eps),
            float(pace_clip_alpha),
            bool(use_sr),
        )
    return torch.ops.mate.gdn_decode_step_h2fp8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state_fp8,
        state_row_scale,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
        float(pace_clip_alpha),
        bool(use_sr),
    )


def gdn_decode_step_unified(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int = -1,
    state_row_scale: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    use_sr: bool = False,
) -> torch.Tensor:
    """Unified GDN decode step supporting state_mode in {0: FP32, 1: BF16-SR, 2: H2-FP8}."""
    smode = _resolve_gdn_state_mode(state, state_mode)
    if smode == GDN_STATE_H2_FP8:
        if state_row_scale is None:
            raise ValueError("state_row_scale is required when state_mode=2 (H2-FP8)")
        return gdn_decode_step_h2fp8(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            state_row_scale,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            norm_eps=norm_eps,
            pace_clip_alpha=pace_clip_alpha,
            use_sr=use_sr,
        )
    if not state.is_cuda:
        return gdn_decode_step_ref(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            norm_eps=norm_eps,
        )
    return gdn_decode_step(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        norm_eps=norm_eps,
    )


def gdn_treewy_verify(
    qkv_tree: torch.Tensor,
    z_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    parent_idx_t: Optional[torch.Tensor] = None,
    num_k_heads: int = 1,
    num_v_heads: int = 1,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    state_row_scale_opt: Optional[torch.Tensor] = None,
    tape_qkv_opt: Optional[torch.Tensor] = None,
    tape_a_opt: Optional[torch.Tensor] = None,
    tape_b_opt: Optional[torch.Tensor] = None,
    tape_len_t_opt: Optional[torch.Tensor] = None,
    strict_ancestor_mask_t: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    state_mode: int = -1,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    output_gate_type: str = "silu",
) -> torch.Tensor:
    """Single-pass closed-form TreeWY + Bole GDN tree verifier (N <= 32, optional path commit)."""
    if parent_idx_t is None:
        if strict_ancestor_mask_t is None:
            raise ValueError("either parent_idx_t or strict_ancestor_mask_t must be provided")
        parent_idx_t = ancestor_mask_to_parent_idx(strict_ancestor_mask_t)

    gate_kind = str(output_gate_type).strip().lower()
    if (not state_ckpt.is_cuda) or gate_kind not in ("silu", "swish"):
        return gdn_treewy_verify_ref(
            qkv_tree=qkv_tree,
            z_tree=z_tree,
            a_tree=a_tree,
            b_tree=b_tree,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_w=norm_w,
            state_ckpt=state_ckpt,
            state_row_scale_opt=state_row_scale_opt,
            tape_qkv_opt=tape_qkv_opt,
            tape_a_opt=tape_a_opt,
            tape_b_opt=tape_b_opt,
            tape_len_t_opt=tape_len_t_opt,
            parent_idx_t=parent_idx_t,
            accept_path_opt=accept_path_opt,
            num_k_heads=int(num_k_heads),
            num_v_heads=int(num_v_heads),
            head_k_dim=int(head_k_dim),
            head_v_dim=int(head_v_dim),
            state_mode=int(state_mode),
            norm_eps=float(norm_eps),
            pace_clip_alpha=float(pace_clip_alpha),
            output_gate_type=output_gate_type,
        )
    if _use_direct_ext() or accept_path_opt is not None:
        return get_cuda_ext().mate_cuda_gdn_treewy_verify(
            qkv_tree,
            z_tree,
            a_tree,
            b_tree,
            A_log,
            dt_bias,
            norm_w,
            state_ckpt,
            state_row_scale_opt,
            tape_qkv_opt,
            tape_a_opt,
            tape_b_opt,
            tape_len_t_opt,
            parent_idx_t,
            accept_path_opt,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(state_mode),
            float(norm_eps),
            float(pace_clip_alpha),
        )
    return torch.ops.mate.gdn_treewy_verify(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv_opt,
        tape_a_opt,
        tape_b_opt,
        tape_len_t_opt,
        parent_idx_t,
        accept_path_opt,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(state_mode),
        float(norm_eps),
        float(pace_clip_alpha),
    )


def gdn_treewy_commit(
    qkv_tree: torch.Tensor,
    a_tree: torch.Tensor,
    b_tree: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    accept_path_t: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_row_scale_opt: Optional[torch.Tensor] = None,
    state_mode: int = -1,
    pace_clip_alpha: float = 0.0,
) -> None:
    """In-place commit of accepted TreeWY path to GDN state (CUDA kernel or CPU reference)."""
    if not state.is_cuda:
        gdn_treewy_commit_ref(
            qkv_tree,
            a_tree,
            b_tree,
            A_log,
            dt_bias,
            state,
            state_row_scale_opt,
            accept_path_t,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(state_mode),
            float(pace_clip_alpha),
        )
        return
    get_cuda_ext().mate_cuda_gdn_treewy_commit(
        qkv_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        state,
        state_row_scale_opt,
        accept_path_t,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(state_mode),
        float(pace_clip_alpha),
    )


def conv1d_ring_verify_rollback(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    parent_idx_opt: Optional[torch.Tensor] = None,
    accept_len_opt: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    dilation: int = 1,
    apply_silu: bool = True,
) -> torch.Tensor:
    """O(1) rollback dilated conv1d ring-buffer verify over chains or trees."""
    if not x_spec.is_cuda:
        return conv1d_ring_verify_rollback_ref(
            x_spec,
            ring_state,
            ring_pos_t,
            weight,
            bias=bias,
            parent_idx_opt=parent_idx_opt,
            accept_len_opt=accept_len_opt,
            accept_path_opt=accept_path_opt,
            dilation=int(dilation),
            apply_silu=bool(apply_silu),
        )
    if _use_direct_ext() or accept_len_opt is not None:
        return get_cuda_ext().mate_cuda_conv1d_ring_verify_rollback(
            x_spec,
            ring_state,
            ring_pos_t,
            weight,
            bias,
            parent_idx_opt,
            accept_len_opt,
            accept_path_opt,
            int(dilation),
            bool(apply_silu),
        )
    return torch.ops.mate.conv1d_ring_verify_rollback(
        x_spec,
        ring_state,
        ring_pos_t,
        weight,
        bias,
        parent_idx_opt,
        accept_len_opt,
        accept_path_opt,
        int(dilation),
        bool(apply_silu),
    )


def has_gdn_bole_tree_verify() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_gdn_bole_tree_verify."""
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "mate_cuda_gdn_bole_tree_verify")


def gdn_bole_tree_verify_ref(
    qkv_forest: torch.Tensor,
    z_forest: torch.Tensor,
    a_forest: torch.Tensor,
    b_forest: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    parent_idx_t: torch.Tensor,
    cu_req_nodes_opt: Optional[torch.Tensor] = None,
    num_k_heads: int = 1,
    num_v_heads: int = 1,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    state_row_scale_opt: Optional[torch.Tensor] = None,
    tape_qkv_opt: Optional[torch.Tensor] = None,
    tape_a_opt: Optional[torch.Tensor] = None,
    tape_b_opt: Optional[torch.Tensor] = None,
    tape_len_t_opt: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    state_mode: int = -1,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    neumann_max_depth: int = 8,
    output_gate_type: str = "silu",
) -> torch.Tensor:
    """Pure-PyTorch exact Bole value-tiled finite-Neumann GDN tree/forest verifier.

    Supports both flat-ragged packed forests (2D ``[N_total, ...]`` with ``cu_req_nodes_opt``
    of shape ``[B + 1]``) and batched 3D trees ``[B, N_tree, ...]``, with up to ``N_tree <= 64``
    nodes per tree, ReplaySSM deferred tape folding, ``FP32`` / ``BF16-SR`` / ``H2-FP8`` states,
    and optional ``accept_path_opt`` in-place state commit.
    """
    bs_sz = int(state_ckpt.shape[0])
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    rep = hv // hk
    smode = _resolve_gdn_state_mode(state_ckpt, state_mode)
    is_h2_fp8 = smode == GDN_STATE_H2_FP8
    use_fwht = is_h2_fp8 and _h2_can_fwht(dk, dv)
    nm_depth = max(0, int(neumann_max_depth))

    is_3d = qkv_forest.ndim == 3
    if not is_3d and qkv_forest.ndim != 2:
        raise ValueError(f"qkv_forest must be 2D or 3D, got shape {tuple(qkv_forest.shape)}")

    if is_3d:
        m_tok_3d = int(qkv_forest.shape[1])
        if m_tok_3d > 64:
            raise ValueError(f"gdn_bole_tree_verify supports N_tree <= 64, got {m_tok_3d}")
        total_nodes = bs_sz * m_tok_3d
        qkv_2d = qkv_forest.reshape(total_nodes, int(qkv_forest.shape[2]))
        z_2d = z_forest.reshape(total_nodes, int(z_forest.shape[2]))
        a_2d = a_forest.reshape(total_nodes, int(a_forest.shape[2]))
        b_2d = b_forest.reshape(total_nodes, int(b_forest.shape[2]))
        if cu_req_nodes_opt is not None and cu_req_nodes_opt.numel() > 0:
            cu_nodes = [int(x) for x in cu_req_nodes_opt.detach().cpu().tolist()]
        else:
            cu_nodes = [i * m_tok_3d for i in range(bs_sz + 1)]
        p_flat = parent_idx_t.detach().to(dtype=torch.int32).reshape(-1)
        if p_flat.numel() == m_tok_3d and bs_sz > 1:
            p_all = p_flat.unsqueeze(0).expand(bs_sz, m_tok_3d).reshape(total_nodes)
        else:
            p_all = p_flat[:total_nodes]
    else:
        total_nodes = int(qkv_forest.shape[0])
        qkv_2d = qkv_forest
        z_2d = z_forest
        a_2d = a_forest
        b_2d = b_forest
        if cu_req_nodes_opt is None:
            raise ValueError("cu_req_nodes_opt is required for 2D flat-ragged packed forest")
        cu_nodes = [int(x) for x in cu_req_nodes_opt.detach().cpu().tolist()]
        if len(cu_nodes) != bs_sz + 1:
            raise ValueError(f"cu_req_nodes must have length B+1={bs_sz + 1}, got {len(cu_nodes)}")
        p_all = parent_idx_t.detach().to(dtype=torch.int32).reshape(-1)

    if bs_sz == 0 or total_nodes == 0:
        empty = torch.empty((total_nodes, val_dim), dtype=qkv_forest.dtype, device=qkv_forest.device)
        return empty.reshape(bs_sz, int(qkv_forest.shape[1]), val_dim) if is_3d else empty

    neg_exp_alog = -A_log.to(torch.float32).exp()
    dt_f32 = dt_bias.to(torch.float32)
    nw_f32 = norm_w.to(torch.float32)
    tape_cap = int(tape_qkv_opt.shape[1]) if (tape_qkv_opt is not None and tape_qkv_opt.ndim == 3) else 0

    out_f32 = torch.empty((total_nodes, val_dim), dtype=torch.float32, device=qkv_forest.device)

    for b_idx in range(bs_sz):
        n_start = cu_nodes[b_idx]
        n_end = cu_nodes[b_idx + 1]
        n_tok = n_end - n_start
        if n_tok < 0 or n_tok > 64:
            raise ValueError(f"tree {b_idx} has n_tok={n_tok}, expected 0 <= n_tok <= 64")
        if n_tok == 0:
            continue

        p_tree = p_all[n_start:n_end]
        anc_mask, sanc_mask, topo = parent_idx_to_ancestor_mask(p_tree)
        anc_mask = anc_mask.to(device=qkv_forest.device)
        sanc_mask = sanc_mask.to(device=qkv_forest.device)
        parents = [int(p) for p in p_tree.detach().cpu().tolist()]

        depths = [0] * n_tok
        max_depth = 0
        for i in topo:
            p = parents[i]
            d_i = (depths[p] + 1) if (0 <= p < n_tok) else 0
            depths[i] = d_i
            if d_i > max_depth:
                max_depth = d_i

        # 1. Load recurrent state S_pre ONCE and fold optional pending ReplaySSM tape.
        if is_h2_fp8:
            if state_row_scale_opt is None:
                raise ValueError("state_row_scale_opt is required when state_mode=2 (H2-FP8)")
            s0 = e4m3fn_dequantize_rows(state_ckpt[b_idx], state_row_scale_opt[b_idx])
        else:
            s0 = state_ckpt[b_idx].to(torch.float32).clone()

        w_valid = int(tape_len_t_opt[b_idx].item()) if (tape_len_t_opt is not None and tape_cap > 0) else 0
        w_valid = max(0, min(w_valid, tape_cap))
        for t in range(w_valid):
            assert tape_qkv_opt is not None and tape_a_opt is not None and tape_b_opt is not None
            _, kt_raw, vt_raw = torch.split(
                tape_qkv_opt[b_idx, t].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1
            )
            kt = kt_raw.view(hk, dk).repeat_interleave(rep, dim=0)
            vt = vt_raw.view(hv, dv)
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            if use_fwht:
                kt = _fwht_last_dim_gdn(kt)
                vt = _fwht_last_dim_gdn(vt)
            dt_decay = (
                neg_exp_alog * torch.nn.functional.softplus(tape_a_opt[b_idx, t].to(torch.float32) + dt_f32)
            ).exp()
            dt_beta = torch.sigmoid(tape_b_opt[b_idx, t].to(torch.float32))
            s0 = s0 * dt_decay[:, None, None]
            kv_m = (s0 * kt.unsqueeze(-1)).sum(dim=-2)
            s0 = s0 + kt.unsqueeze(-1) * ((vt - kv_m) * dt_beta.unsqueeze(-1)).unsqueeze(-2)

        # 2. Preprocess all n_tok nodes of this tree [H_v, n_tok, D].
        q_raw, k_raw, v_raw = torch.split(
            qkv_2d[n_start:n_end].to(torch.float32), [key_dim, key_dim, val_dim], dim=-1
        )
        q = q_raw.view(n_tok, hk, dk).repeat_interleave(rep, dim=1).transpose(0, 1)  # [H_v, n_tok, D_k]
        k = k_raw.view(n_tok, hk, dk).repeat_interleave(rep, dim=1).transpose(0, 1)  # [H_v, n_tok, D_k]
        v = v_raw.view(n_tok, hv, dv).transpose(0, 1)  # [H_v, n_tok, D_v]
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        if use_fwht:
            q = _fwht_last_dim_gdn(q)
            k = _fwht_last_dim_gdn(k)
            v = _fwht_last_dim_gdn(v)

        a_n = a_2d[n_start:n_end].to(torch.float32).transpose(0, 1)  # [H_v, n_tok]
        b_n = b_2d[n_start:n_end].to(torch.float32).transpose(0, 1)  # [H_v, n_tok]
        g_n = neg_exp_alog.unsqueeze(-1) * torch.nn.functional.softplus(a_n + dt_f32.unsqueeze(-1))
        beta_n = torch.sigmoid(b_n)

        log_g = torch.zeros_like(g_n)
        for i in topo:
            p = parents[i]
            if 0 <= p < n_tok:
                log_g[:, i] = log_g[:, p] + g_n[:, i]
            else:
                log_g[:, i] = g_n[:, i]

        p_root = log_g.exp()  # [H_v, n_tok]
        diff_log = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).clamp(max=0.0)
        g_pair = torch.where(anc_mask.unsqueeze(0), diff_log.exp(), torch.zeros_like(diff_log))

        # 3. Bole factor matrices:
        #    G_{ij} = beta_i * exp(L_i - L_j) * <k_i, k_j> * 1[j in A(i)]
        #    C_{ij} = exp(L_i - L_j) * <q_i, k_j> * 1[j in A(i) U {i}]
        kk = torch.matmul(k, k.transpose(-1, -2))
        qk = torch.matmul(q, k.transpose(-1, -2))
        mat_g = torch.where(sanc_mask.unsqueeze(0), beta_n.unsqueeze(-1) * g_pair * kk, torch.zeros_like(kk))
        mat_c = torch.where(anc_mask.unsqueeze(0), g_pair * qk, torch.zeros_like(qk))

        # 4. Value-tiled (b_v = 32) contractions, finite-Neumann solve, and output recovery.
        o_raw = torch.empty((hv, n_tok, dv), dtype=torch.float32, device=qkv_forest.device)
        u_full = torch.empty((hv, n_tok, dv), dtype=torch.float32, device=qkv_forest.device)
        bv = 32
        for v0 in range(0, dv, bv):
            v1 = min(dv, v0 + bv)
            s0_tile = s0[:, :, v0:v1]  # [H_v, D_k, b_v]
            b0_tile = p_root.unsqueeze(-1) * torch.matmul(q, s0_tile)
            r_tile = beta_n.unsqueeze(-1) * (v[:, :, v0:v1] - p_root.unsqueeze(-1) * torch.matmul(k, s0_tile))

            if max_depth <= nm_depth:
                # Exact Bole finite-Neumann series: G^{d+1} = 0 => U = sum_{m=0}^d (-G)^m R
                u_tile = r_tile.clone()
                z_cur = r_tile
                for _ in range(max_depth):
                    z_cur = -torch.matmul(mat_g, z_cur)
                    u_tile = u_tile + z_cur
            else:
                u_tile = r_tile.clone()
                for i in topo:
                    sanc_idx = torch.nonzero(sanc_mask[i], as_tuple=False).flatten()
                    if sanc_idx.numel() > 0:
                        contrib = (mat_g[:, i, sanc_idx].unsqueeze(-1) * u_tile[:, sanc_idx, :]).sum(dim=1)
                        u_tile[:, i, :] = u_tile[:, i, :] - contrib

            u_full[:, :, v0:v1] = u_tile
            o_raw[:, :, v0:v1] = b0_tile + torch.matmul(mat_c, u_tile)

        if use_fwht:
            o_raw = _fwht_last_dim_gdn(o_raw)

        o_norm = o_raw * torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + float(norm_eps))
        z_n = z_2d[n_start:n_end].to(torch.float32).view(n_tok, hv, dv).transpose(0, 1)
        gate_kind = str(output_gate_type).strip().lower()
        if gate_kind == "sigmoid":
            z_gate = torch.sigmoid(z_n)
        elif gate_kind in ("silu", "swish"):
            z_gate = torch.nn.functional.silu(z_n)
        else:
            raise ValueError(f"unsupported GDN output_gate_type: {output_gate_type!r}")
        o_gated = o_norm * nw_f32.view(1, 1, dv) * z_gate
        out_f32[n_start:n_end].copy_(o_gated.transpose(0, 1).reshape(n_tok, val_dim))

        # 5. Optional in-place commit of accept_path:
        #    S_new = P_a S_pre + sum_{j in P(a)} exp(L_a - L_j) k_j u_j^T
        if accept_path_opt is not None and accept_path_opt.numel() > 0:
            path_row = accept_path_opt[b_idx] if accept_path_opt.ndim >= 2 else accept_path_opt
            path_nodes: list[int] = []
            for raw_n in path_row.detach().cpu().tolist():
                ni = int(raw_n)
                if ni < 0 or ni >= n_tok:
                    break
                path_nodes.append(ni)
            if path_nodes:
                last_n = path_nodes[-1]
                s_new = s0 * p_root[:, last_n][:, None, None]
                for j in path_nodes:
                    c_j = (log_g[:, last_n] - log_g[:, j]).clamp(max=0.0).exp()
                    d_j = u_full[:, j, :] * c_j.unsqueeze(-1)
                    s_new = s_new + k[:, j, :].unsqueeze(-1) * d_j.unsqueeze(-2)
                if is_h2_fp8:
                    assert state_row_scale_opt is not None
                    raw_fp8 = state_ckpt.view(torch.uint8) if state_ckpt.dtype != torch.uint8 else state_ckpt
                    last_dec = g_n[:, last_n].exp()
                    for h_idx in range(hv):
                        q_u8, rsc = e4m3fn_quantize_rows(
                            s_new[h_idx],
                            pace_clip_alpha=pace_clip_alpha,
                            last_decay=float(last_dec[h_idx].item()),
                            scale_dtype=state_row_scale_opt.dtype,
                        )
                        raw_fp8[b_idx, h_idx].copy_(q_u8)
                        state_row_scale_opt[b_idx, h_idx].copy_(rsc)
                elif smode == GDN_STATE_BF16_SR:
                    state_ckpt[b_idx].copy_(
                        _bf16_sr_ref(s_new, seed_base=(int(state_ckpt.data_ptr()) ^ (b_idx * 0x85EBCA6B)) & 0xFFFFFFFF)
                    )
                else:
                    state_ckpt[b_idx].copy_(s_new)

    out_typed = out_f32.to(qkv_forest.dtype)
    return out_typed.reshape(bs_sz, int(qkv_forest.shape[1]), val_dim) if is_3d else out_typed


@torch.library.custom_op("mate::gdn_bole_tree_verify", mutates_args=())
def _op_gdn_bole_tree_verify(
    qkv_forest: torch.Tensor,
    z_forest: torch.Tensor,
    a_forest: torch.Tensor,
    b_forest: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv_opt: Optional[torch.Tensor],
    tape_a_opt: Optional[torch.Tensor],
    tape_b_opt: Optional[torch.Tensor],
    tape_len_t_opt: Optional[torch.Tensor],
    parent_idx_t: torch.Tensor,
    cu_req_nodes_opt: Optional[torch.Tensor],
    accept_path_opt: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int,
    norm_eps: float,
    pace_clip_alpha: float,
    neumann_max_depth: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_gdn_bole_tree_verify(
        qkv_forest,
        z_forest,
        a_forest,
        b_forest,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv_opt,
        tape_a_opt,
        tape_b_opt,
        tape_len_t_opt,
        parent_idx_t,
        cu_req_nodes_opt,
        accept_path_opt,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(state_mode),
        float(norm_eps),
        float(pace_clip_alpha),
        int(neumann_max_depth),
    )


@_op_gdn_bole_tree_verify.register_fake
def _fake_gdn_bole_tree_verify(
    qkv_forest: torch.Tensor,
    z_forest: torch.Tensor,
    a_forest: torch.Tensor,
    b_forest: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    state_row_scale_opt: Optional[torch.Tensor],
    tape_qkv_opt: Optional[torch.Tensor],
    tape_a_opt: Optional[torch.Tensor],
    tape_b_opt: Optional[torch.Tensor],
    tape_len_t_opt: Optional[torch.Tensor],
    parent_idx_t: torch.Tensor,
    cu_req_nodes_opt: Optional[torch.Tensor],
    accept_path_opt: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_mode: int,
    norm_eps: float,
    pace_clip_alpha: float,
    neumann_max_depth: int,
) -> torch.Tensor:
    val_dim = int(num_v_heads) * int(head_v_dim)
    if qkv_forest.ndim == 3:
        return torch.empty(
            (state_ckpt.shape[0], qkv_forest.shape[1], val_dim),
            dtype=qkv_forest.dtype,
            device=qkv_forest.device,
        )
    return torch.empty(
        (qkv_forest.shape[0], val_dim),
        dtype=qkv_forest.dtype,
        device=qkv_forest.device,
    )


def gdn_bole_tree_verify(
    qkv_forest: torch.Tensor,
    z_forest: torch.Tensor,
    a_forest: torch.Tensor,
    b_forest: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_ckpt: torch.Tensor,
    parent_idx_t: torch.Tensor,
    cu_req_nodes_opt: Optional[torch.Tensor] = None,
    num_k_heads: int = 1,
    num_v_heads: int = 1,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    state_row_scale_opt: Optional[torch.Tensor] = None,
    tape_qkv_opt: Optional[torch.Tensor] = None,
    tape_a_opt: Optional[torch.Tensor] = None,
    tape_b_opt: Optional[torch.Tensor] = None,
    tape_len_t_opt: Optional[torch.Tensor] = None,
    accept_path_opt: Optional[torch.Tensor] = None,
    state_mode: int = -1,
    norm_eps: float = 1e-6,
    pace_clip_alpha: float = 0.0,
    neumann_max_depth: int = 8,
    output_gate_type: str = "silu",
) -> torch.Tensor:
    """Bole value-tiled finite-Neumann GDN tree/forest verifier (N_tree <= 64, b_v=32).

    Dispatches to the compiled CUDA kernel ``mate_cuda_gdn_bole_tree_verify`` when
    available on CUDA, and falls back to exact pure-PyTorch ``gdn_bole_tree_verify_ref``
    on CPU or when the CUDA extension is unavailable.
    """
    gate_kind = str(output_gate_type).strip().lower()
    if (not state_ckpt.is_cuda) or (not has_gdn_bole_tree_verify()) or gate_kind not in ("silu", "swish"):
        return gdn_bole_tree_verify_ref(
            qkv_forest=qkv_forest,
            z_forest=z_forest,
            a_forest=a_forest,
            b_forest=b_forest,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_w=norm_w,
            state_ckpt=state_ckpt,
            parent_idx_t=parent_idx_t,
            cu_req_nodes_opt=cu_req_nodes_opt,
            num_k_heads=int(num_k_heads),
            num_v_heads=int(num_v_heads),
            head_k_dim=int(head_k_dim),
            head_v_dim=int(head_v_dim),
            state_row_scale_opt=state_row_scale_opt,
            tape_qkv_opt=tape_qkv_opt,
            tape_a_opt=tape_a_opt,
            tape_b_opt=tape_b_opt,
            tape_len_t_opt=tape_len_t_opt,
            accept_path_opt=accept_path_opt,
            state_mode=int(state_mode),
            norm_eps=float(norm_eps),
            pace_clip_alpha=float(pace_clip_alpha),
            neumann_max_depth=int(neumann_max_depth),
            output_gate_type=output_gate_type,
        )
    if _use_direct_ext() or accept_path_opt is not None:
        return get_cuda_ext().mate_cuda_gdn_bole_tree_verify(
            qkv_forest,
            z_forest,
            a_forest,
            b_forest,
            A_log,
            dt_bias,
            norm_w,
            state_ckpt,
            state_row_scale_opt,
            tape_qkv_opt,
            tape_a_opt,
            tape_b_opt,
            tape_len_t_opt,
            parent_idx_t,
            cu_req_nodes_opt,
            accept_path_opt,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(state_mode),
            float(norm_eps),
            float(pace_clip_alpha),
            int(neumann_max_depth),
        )
    return torch.ops.mate.gdn_bole_tree_verify(
        qkv_forest,
        z_forest,
        a_forest,
        b_forest,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        state_row_scale_opt,
        tape_qkv_opt,
        tape_a_opt,
        tape_b_opt,
        tape_len_t_opt,
        parent_idx_t,
        cu_req_nodes_opt,
        accept_path_opt,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(state_mode),
        float(norm_eps),
        float(pace_clip_alpha),
        int(neumann_max_depth),
    )


def conv1d_ring_commit(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos_t: torch.Tensor,
    accept_len_t: torch.Tensor,
    accept_path_opt: Optional[torch.Tensor] = None,
) -> None:
    """Selective O(1)-rollback commit of accepted tokens to dilated conv1d ring buffer."""
    if not x_spec.is_cuda:
        conv1d_ring_commit_ref(
            x_spec,
            ring_state,
            ring_pos_t,
            accept_len_t,
            accept_path_opt=accept_path_opt,
        )
        return
    get_cuda_ext().mate_cuda_conv1d_ring_commit(
        x_spec,
        ring_state,
        ring_pos_t,
        accept_len_t,
        accept_path_opt,
    )


def has_gdn_treewy_commit_batched() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_gdn_treewy_commit_batched."""
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "mate_cuda_gdn_treewy_commit_batched")


def has_gdn_treewy_commit_batched_n_keep_dev() -> bool:
    """Return True if mate_cuda_gdn_treewy_commit_batched accepts optional n_keep_dev."""
    try:
        fn = getattr(get_cuda_ext(), "mate_cuda_gdn_treewy_commit_batched", None)
    except Exception:
        return False
    return fn is not None and "n_keep_dev" in (getattr(fn, "__doc__", "") or "")


def gdn_treewy_commit_batched(
    qkv_ptrs: torch.Tensor,
    a_ptrs: torch.Tensor,
    b_ptrs: torch.Tensor,
    alog_ptrs: torch.Tensor,
    dt_ptrs: torch.Tensor,
    state_ptrs: torch.Tensor,
    scale_ptrs_opt: Optional[torch.Tensor],
    accept_path_t: torch.Tensor,
    conv_ckpt_ptrs_opt: Optional[torch.Tensor],
    tape_raw_ptrs_opt: Optional[torch.Tensor],
    conv_idx_opt: Optional[torch.Tensor],
    m_tok: int,
    num_k_heads: int,
    num_v_heads: int,
    qkv_dim: int,
    conv_kernel_size: int,
    state_mode: int,
    qkv_dtype: int,
    a_dtype: int,
    b_dtype: int,
    alog_dtype: int,
    dt_dtype: int,
    scale_dtype: int = 0,
    conv_dtype: int = 2,
    pace_clip_alpha: float = 0.0,
    pos_base: int = 0,
    *,
    n_keep_dev: Optional[torch.Tensor] = None,
) -> None:
    """Batched all-layers GDN 128x128 state + Conv1D commit with optional GPU-resident n_keep_dev."""
    if n_keep_dev is not None:
        if n_keep_dev.dtype != torch.int32 or n_keep_dev.numel() < 1:
            raise ValueError("n_keep_dev must be int32 with >= 1 element")
    ext = get_cuda_ext()
    if n_keep_dev is not None:
        ext.mate_cuda_gdn_treewy_commit_batched(
            qkv_ptrs,
            a_ptrs,
            b_ptrs,
            alog_ptrs,
            dt_ptrs,
            state_ptrs,
            scale_ptrs_opt,
            accept_path_t,
            conv_ckpt_ptrs_opt,
            tape_raw_ptrs_opt,
            conv_idx_opt,
            int(m_tok),
            int(num_k_heads),
            int(num_v_heads),
            int(qkv_dim),
            int(conv_kernel_size),
            int(state_mode),
            int(qkv_dtype),
            int(a_dtype),
            int(b_dtype),
            int(alog_dtype),
            int(dt_dtype),
            int(scale_dtype),
            int(conv_dtype),
            float(pace_clip_alpha),
            int(pos_base),
            n_keep_dev=n_keep_dev,
        )
    else:
        ext.mate_cuda_gdn_treewy_commit_batched(
            qkv_ptrs,
            a_ptrs,
            b_ptrs,
            alog_ptrs,
            dt_ptrs,
            state_ptrs,
            scale_ptrs_opt,
            accept_path_t,
            conv_ckpt_ptrs_opt,
            tape_raw_ptrs_opt,
            conv_idx_opt,
            int(m_tok),
            int(num_k_heads),
            int(num_v_heads),
            int(qkv_dim),
            int(conv_kernel_size),
            int(state_mode),
            int(qkv_dtype),
            int(a_dtype),
            int(b_dtype),
            int(alog_dtype),
            int(dt_dtype),
            int(scale_dtype),
            int(conv_dtype),
            float(pace_clip_alpha),
            int(pos_base),
        )


# Direct C++-name aliases for callers matching kernel names verbatim
mate_cuda_conv1d_gdn_decode_step_fwht_i8 = conv1d_gdn_decode_step_fwht_i8
mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8 = conv1d_gdn_ab_decode_step_fwht_i8
mate_cuda_bf16_skinny_gemv = bf16_skinny_gemv
mate_cuda_step_advance = step_advance
mate_cuda_gdn_prefill_chunk = gdn_prefill_chunk
mate_cuda_gdn_replay_fold_h2_fp8 = gdn_replay_fold_h2_fp8
mate_cuda_gdn_tree_verify_fwht_i8 = gdn_tree_verify_fwht_i8
mate_cuda_spec_verify_and_advance = spec_verify_and_advance
mate_cuda_gdn_decode_step_h2fp8 = gdn_decode_step_h2fp8
mate_cuda_gdn_treewy_verify = gdn_treewy_verify
mate_cuda_gdn_bole_tree_verify = gdn_bole_tree_verify
mate_cuda_gdn_treewy_commit = gdn_treewy_commit
mate_cuda_gdn_treewy_commit_batched = gdn_treewy_commit_batched
mate_cuda_conv1d_ring_verify_rollback = conv1d_ring_verify_rollback
mate_cuda_conv1d_ring_commit = conv1d_ring_commit

