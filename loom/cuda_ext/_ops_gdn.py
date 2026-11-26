"""GDN, causal_conv1d, bf16_skinny_gemv, and step_advance ops for loom.cuda_ext."""
from __future__ import annotations

from typing import Optional

import torch

from ._build import _use_direct_ext, get_cuda_ext


# ---------------------------------------------------------------------------
# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)
# ---------------------------------------------------------------------------


@torch.library.custom_op("loom::causal_conv1d_update", mutates_args=("conv_state",))
def _op_causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    apply_silu: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_causal_conv1d_update(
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


@torch.library.custom_op("loom::gdn_decode_step", mutates_args=("state",))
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
    return ext.loom_cuda_gdn_decode_step(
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


@torch.library.custom_op("loom::gdn_decode_step_fwht_i8", mutates_args=("state",))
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
    out_i8, out_sc = ext.loom_cuda_gdn_decode_step_fwht_i8(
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


@torch.library.custom_op("loom::bf16_skinny_gemv", mutates_args=())
def _op_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_bf16_skinny_gemv(x_bf16, w_bf16, None)


@_op_bf16_skinny_gemv.register_fake
def _fake_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((1, int(w_bf16.shape[0])), dtype=x_bf16.dtype, device=x_bf16.device)


# ---------------------------------------------------------------------------
# High-level Python dispatch wrappers
# ---------------------------------------------------------------------------


def causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """In-place depthwise causal conv1d single-token update with optional SiLU."""
    return torch.ops.loom.causal_conv1d_update(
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
        return get_cuda_ext().loom_cuda_gdn_decode_step(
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
    return torch.ops.loom.gdn_decode_step(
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
    return ext.loom_cuda_gdn_prefill_chunk(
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
        out_i8, out_sc = get_cuda_ext().loom_cuda_gdn_decode_step_fwht_i8(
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
    return torch.ops.loom.gdn_decode_step_fwht_i8(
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
    out_i8, out_sc = ext.loom_cuda_conv1d_gdn_decode_step_fwht_i8(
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


def bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced BF16 skinny GEMV (M=1, K%8==0) with optional pre-allocated output."""
    if _use_direct_ext() or out is not None:
        return get_cuda_ext().loom_cuda_bf16_skinny_gemv(x_bf16, w_bf16, out)
    return torch.ops.loom.bf16_skinny_gemv(x_bf16, w_bf16)


def step_advance(
    token_id: torch.Tensor,
    next_token: torch.Tensor,
    pos_t: torch.Tensor,
    seq_len_t: torch.Tensor,
    max_seq_len: int,
) -> None:
    """In-graph 1-thread decode step advance (token_id <- next_token, pos++, seq_len++)."""
    ext = get_cuda_ext()
    ext.loom_cuda_step_advance(
        token_id,
        next_token,
        pos_t,
        seq_len_t,
        int(max_seq_len),
    )


# Direct C++-name aliases for callers matching kernel names verbatim
loom_cuda_conv1d_gdn_decode_step_fwht_i8 = conv1d_gdn_decode_step_fwht_i8
loom_cuda_bf16_skinny_gemv = bf16_skinny_gemv
loom_cuda_step_advance = step_advance
loom_cuda_gdn_prefill_chunk = gdn_prefill_chunk
