"""Fused Inkling-2-Mini 48-visit CUDA engine wrappers and exact PyTorch references."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from ._build import _use_direct_ext, code_to_dtype, dtype_to_code, get_cuda_ext, is_available

KV_MODE_UNCOMPRESSED: int = 0
KV_MODE_FP8_E4M3: int = 1
KV_MODE_R4KV_4BIT: int = 2
KV_MODE_R4K_R2V: int = 3
KV_MODE_LOOPVQ: int = 4

_INKLING_OP_NAMES: tuple[str, ...] = (
    "mate_cuda_inkling_pre_attn_fused",
    "mate_cuda_inkling_bf16_gemv_fused",
    "mate_cuda_inkling_bf16_gemv_qkv3",
    "mate_cuda_inkling_fp8_gemv_fused",
    "mate_cuda_inkling_fp8_gemv_qkv3",
    "mate_cuda_inkling_qkv_sconv_clip_write",
    "mate_cuda_inkling_splitk_attn_gate",
    "mate_cuda_inkling_post_attn_mlp_pre",
    "mate_cuda_inkling_post_mlp_res",
    "mate_cuda_inkling_router_topk",
)


_UNSET = object()
_CACHED_EXT_OBJ: Any = _UNSET
_CACHED_HAS_INKLING_OPS: bool = False


def has_inkling_engine_ops() -> bool:
    """Return True if the compiled CUDA extension exports all Inkling engine kernels."""
    global _CACHED_EXT_OBJ, _CACHED_HAS_INKLING_OPS
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        _CACHED_EXT_OBJ = _UNSET
        _CACHED_HAS_INKLING_OPS = False
        return False
    if ext is _CACHED_EXT_OBJ:
        return _CACHED_HAS_INKLING_OPS
    res = all(hasattr(ext, name) for name in _INKLING_OP_NAMES)
    _CACHED_EXT_OBJ = ext
    _CACHED_HAS_INKLING_OPS = res
    return res


def _unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))


def _weighted_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    xf = _unweighted_rms_norm_f32(x, eps)
    res = xf * weight.float()
    return res.to(out_dtype if out_dtype is not None else x.dtype)


def _block_attn_res_2d(
    query: torch.Tensor,
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Exact Inkling2LoopBlockAttentionResidual for [M, N_blk, H] and [M, H]."""
    stacked = torch.cat([block_states.float(), partial_state.float().unsqueeze(-2)], dim=-2)
    stacked_norm = _unweighted_rms_norm_f32(stacked, eps)
    hidden_size = int(stacked_norm.shape[-1])
    q = query.float().reshape(-1, hidden_size)
    scores = torch.matmul(stacked_norm, q.transpose(0, 1)).transpose(-2, -1) * (hidden_size ** -0.5)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.matmul(weights, stacked_norm)
    return out.unbind(dim=-2)


def _message_gate_ref(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    hf = hidden_states.float()
    mf = message.float()
    cat_in = torch.cat([_unweighted_rms_norm_f32(hf, eps), _unweighted_rms_norm_f32(mf, eps)], dim=-1)
    down = F.linear(cat_in.to(down_w.dtype), down_w).float()
    forget_gate = torch.tanh(F.linear(down, forget_w.float()))
    msg_gate = torch.tanh(F.linear(down, gain_w.float()))
    return (1.0 - forget_gate) * hf + msg_gate * mf


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    d = int(x.shape[-1])
    y = x.float().clone()
    step = 1
    while step < d:
        y = y.reshape(*x.shape[:-1], d // (2 * step), 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        step *= 2
    return y * (d ** -0.5)


def _r4_pack_vec(x_f32: torch.Tensor, scale_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    d = int(x_f32.shape[-1])
    n_groups = d // 32
    xg = x_f32.reshape(*x_f32.shape[:-1], n_groups, 32)
    amax = xg.abs().amax(dim=-1)
    valid = amax > 1e-8
    scale = torch.where(valid, amax / 7.0, torch.ones_like(amax))
    inv_scale = torch.where(valid, 7.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    q = torch.round(xg * inv_scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int32)
    nib = (q + 8).reshape(*x_f32.shape[:-1], d)
    lo = nib[..., 0::2] & 0x0F
    hi = nib[..., 1::2] & 0x0F
    packed = (lo | (hi << 4)).to(torch.uint8)
    return packed, scale.to(scale_dtype)


def _r4_unpack_vec(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int32) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int32) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], -1).float()
    n_groups = int(scales.shape[-1])
    return (q.reshape(*packed.shape[:-1], n_groups, 32) * scales.float().unsqueeze(-1)).reshape(
        *packed.shape[:-1], -1
    )


def _fp8_encode_u8(x_f32: torch.Tensor) -> torch.Tensor:
    return x_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def _fp8_decode_f32(u8: torch.Tensor) -> torch.Tensor:
    if u8.dtype == torch.float8_e4m3fn:
        return u8.float()
    return u8.view(torch.float8_e4m3fn).float()


def _sconv_batch_ref(
    x_raw: torch.Tensor,
    w_lag: torch.Tensor,
    conv_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    dyn_w: torch.Tensor | None = None,
    num_kv_heads: int = 1,
    update_cache: bool = True,
) -> torch.Tensor:
    """Exact multi-token causal short convolution with rollbackable per-slot ring buffer."""
    in_dtype = x_raw.dtype
    xf = x_raw.float()
    bsz_m, channels = xf.shape
    k_conv = int(w_lag.shape[1])
    conv_cap = int(conv_buf.shape[1])
    wf = w_lag.float()
    slots = [int(v) for v in slot_ids.detach().cpu().tolist()]
    poss = [int(v) for v in pos_ids.detach().cpu().tolist()]

    has_dyn = dyn_w is not None
    if has_dyn:
        head_dim = channels // int(num_kv_heads)
        dyn_f = dyn_w.float().reshape(bsz_m, int(num_kv_heads), 1, k_conv)
        w_static_4d = wf.reshape(int(num_kv_heads), head_dim, k_conv)
        out_scale = 1.0 / math.sqrt(float(2 * k_conv + 1))
    else:
        out_scale = 1.0 / math.sqrt(float(k_conv + 1))

    out = torch.empty_like(xf)
    # Read from original conv_buf snapshot + earlier tokens in batch (race-free causal).
    for m in range(bsz_m):
        sm = slots[m]
        pm = poss[m]
        lags = [xf[m]]
        for l in range(1, k_conv):
            p_lag = pm - l
            if p_lag < 0:
                lags.append(torch.zeros((channels,), device=xf.device, dtype=torch.float32))
                continue
            found_j = -1
            for j in range(m - 1, -1, -1):
                if slots[j] == sm and poss[j] == p_lag:
                    found_j = j
                    break
            if found_j >= 0:
                lags.append(xf[found_j])
            else:
                lags.append(conv_buf[sm, p_lag % conv_cap].float())
        win = torch.stack(lags, dim=-1)  # [C, K_conv]
        if has_dyn:
            w_eff = (w_static_4d + dyn_f[m]).reshape(channels, k_conv)
            conv_val = (win * w_eff).sum(dim=-1)
        else:
            conv_val = (win * wf).sum(dim=-1)
        out[m] = ((conv_val + xf[m]) * out_scale).to(in_dtype).float()

    if update_cache:
        for m in range(bsz_m):
            pm = poss[m]
            if pm >= 0:
                conv_buf[slots[m], pm % conv_cap].copy_(xf[m])

    return out.to(in_dtype)


# 1. Pre-attention fused op


def inkling_pre_attn_fused_ref(
    hidden: torch.Tensor,
    block_states: torch.Tensor,
    *,
    n_blocks: int = -1,
    attn_res_query: torch.Tensor | None = None,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor | None = None,
    v_norm_w: torch.Tensor | None = None,
    is_sliding: bool = True,
    prev_blocks: torch.Tensor | None = None,
    n_prev_blocks: int = -1,
    prev_hidden: torch.Tensor | None = None,
    message_query: torch.Tensor | None = None,
    msg_down_w: torch.Tensor | None = None,
    msg_forget_w: torch.Tensor | None = None,
    msg_gain_w: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    out_q: torch.Tensor | None = None,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
    out_mlp_msg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact PyTorch reference for mate_cuda_inkling_pre_attn_fused."""
    eff_dtype = out_dtype if out_dtype is not None else hidden.dtype
    eff_n_blk = int(block_states.shape[1]) if n_blocks < 0 else int(n_blocks)
    active_blocks = block_states[:, :eff_n_blk, :]
    knw = k_norm_w if k_norm_w is not None else q_norm_w
    vnw = v_norm_w if v_norm_w is not None else q_norm_w

    has_messages = message_query is not None
    mlp_msg_res: torch.Tensor | None = None
    if has_messages:
        assert prev_blocks is not None and prev_hidden is not None
        assert msg_down_w is not None and msg_forget_w is not None and msg_gain_w is not None
        eff_n_prev = int(prev_blocks.shape[1]) if n_prev_blocks < 0 else int(n_prev_blocks)
        q_msg, k_msg, v_msg, mlp_msg_res = _block_attn_res_2d(
            message_query, prev_blocks[:, :eff_n_prev, :], prev_hidden, eps=rms_norm_eps
        )
    else:
        q_msg = k_msg = v_msg = None

    if is_sliding:
        h_in = hidden.float()
        if attn_res_query is not None:
            h_in = _block_attn_res_2d(attn_res_query, active_blocks, h_in, eps=rms_norm_eps)[0]
        if not has_messages:
            q_out = _weighted_rms_norm(h_in, q_norm_w, rms_norm_eps, eff_dtype)
            k_out = q_out.clone() if out_k is not None else None
            v_out = q_out.clone() if out_v is not None else None
        else:
            assert q_msg is not None and k_msg is not None and v_msg is not None
            assert msg_down_w is not None and msg_forget_w is not None and msg_gain_w is not None
            q_h = _message_gate_ref(h_in, q_msg, msg_down_w[0], msg_forget_w[0], msg_gain_w[0], eps=rms_norm_eps)
            k_h = _message_gate_ref(h_in, k_msg, msg_down_w[1], msg_forget_w[1], msg_gain_w[1], eps=rms_norm_eps)
            v_h = _message_gate_ref(h_in, v_msg, msg_down_w[2], msg_forget_w[2], msg_gain_w[2], eps=rms_norm_eps)
            q_out = _weighted_rms_norm(q_h, q_norm_w, rms_norm_eps, eff_dtype)
            k_out = _weighted_rms_norm(k_h, knw, rms_norm_eps, eff_dtype)
            v_out = _weighted_rms_norm(v_h, vnw, rms_norm_eps, eff_dtype)
    else:
        if attn_res_query is not None:
            q_h, k_h, v_h = _block_attn_res_2d(attn_res_query, active_blocks, hidden, eps=rms_norm_eps)
        else:
            q_h = k_h = v_h = hidden.float()
        if has_messages:
            assert q_msg is not None and k_msg is not None and v_msg is not None
            assert msg_down_w is not None and msg_forget_w is not None and msg_gain_w is not None
            q_h = _message_gate_ref(q_h, q_msg, msg_down_w[0], msg_forget_w[0], msg_gain_w[0], eps=rms_norm_eps)
            k_h = _message_gate_ref(k_h, k_msg, msg_down_w[1], msg_forget_w[1], msg_gain_w[1], eps=rms_norm_eps)
            v_h = _message_gate_ref(v_h, v_msg, msg_down_w[2], msg_forget_w[2], msg_gain_w[2], eps=rms_norm_eps)
        q_out = _weighted_rms_norm(q_h, q_norm_w, rms_norm_eps, eff_dtype)
        k_out = _weighted_rms_norm(k_h, knw, rms_norm_eps, eff_dtype)
        v_out = _weighted_rms_norm(v_h, vnw, rms_norm_eps, eff_dtype)

    if out_q is not None:
        out_q.copy_(q_out)
        q_out = out_q
    if out_k is not None and k_out is not None:
        out_k.copy_(k_out)
        k_out = out_k
    if out_v is not None and v_out is not None:
        out_v.copy_(v_out)
        v_out = out_v
    if out_mlp_msg is not None and mlp_msg_res is not None:
        out_mlp_msg.copy_(mlp_msg_res)
        mlp_msg_res = out_mlp_msg
    return q_out, k_out, v_out, mlp_msg_res


def inkling_pre_attn_fused(
    hidden: torch.Tensor,
    block_states: torch.Tensor,
    *,
    n_blocks: int = -1,
    attn_res_query: torch.Tensor | None = None,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor | None = None,
    v_norm_w: torch.Tensor | None = None,
    is_sliding: bool = True,
    prev_blocks: torch.Tensor | None = None,
    n_prev_blocks: int = -1,
    prev_hidden: torch.Tensor | None = None,
    message_query: torch.Tensor | None = None,
    msg_down_w: torch.Tensor | None = None,
    msg_forget_w: torch.Tensor | None = None,
    msg_gain_w: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    out_q: torch.Tensor | None = None,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
    out_mlp_msg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Dispatch to fused CUDA pre-attention kernel or exact PyTorch fallback."""
    if hidden.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        out_dt_code = -1 if out_dtype is None else dtype_to_code(out_dtype)
        res = ext.mate_cuda_inkling_pre_attn_fused(
            hidden,
            block_states,
            int(n_blocks),
            attn_res_query,
            q_norm_w,
            k_norm_w,
            v_norm_w,
            bool(is_sliding),
            prev_blocks,
            int(n_prev_blocks),
            prev_hidden,
            message_query,
            msg_down_w,
            msg_forget_w,
            msg_gain_w,
            float(rms_norm_eps),
            int(out_dt_code),
            out_q,
            out_k,
            out_v,
            out_mlp_msg,
        )
        if len(res) == 1:
            return res[0], None, None, None
        if len(res) == 3:
            return res[0], res[1], res[2], None
        return res[0], res[1], res[2], res[3]

    return inkling_pre_attn_fused_ref(
        hidden,
        block_states,
        n_blocks=n_blocks,
        attn_res_query=attn_res_query,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        v_norm_w=v_norm_w,
        is_sliding=is_sliding,
        prev_blocks=prev_blocks,
        n_prev_blocks=n_prev_blocks,
        prev_hidden=prev_hidden,
        message_query=message_query,
        msg_down_w=msg_down_w,
        msg_forget_w=msg_forget_w,
        msg_gain_w=msg_gain_w,
        rms_norm_eps=rms_norm_eps,
        out_dtype=out_dtype,
        out_q=out_q,
        out_k=out_k,
        out_v=out_v,
        out_mlp_msg=out_mlp_msg,
    )


# 2. BF16 fused GEMV (M=1..8 warp-parallel uint4; M>=9 cuBLAS TC)


def inkling_bf16_gemv_fused_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for mate_cuda_inkling_bf16_gemv_fused."""
    y = F.linear(x.float(), weight.float(), bias.float() if bias is not None else None).to(x.dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def inkling_bf16_gemv_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch to fused CUDA BF16 GEMV kernel (M<=8) / cuBLAS TC (M>=9) or PyTorch fallback."""
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and _use_direct_ext()
        and has_inkling_engine_ops()
    ):
        ext = get_cuda_ext()
        return ext.mate_cuda_inkling_bf16_gemv_fused(x, weight, bias, out)
    return inkling_bf16_gemv_fused_ref(x, weight, bias=bias, out=out)


def inkling_bf16_gemv_qkv3_ref(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    k_in: torch.Tensor,
    w_k: torch.Tensor,
    v_in: torch.Tensor,
    w_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for mate_cuda_inkling_bf16_gemv_qkv3."""
    yq = F.linear(q_in.float(), w_q.float()).to(q_in.dtype)
    yk = F.linear(k_in.float(), w_k.float()).to(k_in.dtype)
    yv = F.linear(v_in.float(), w_v.float()).to(v_in.dtype)
    return yq, yk, yv


def inkling_bf16_gemv_qkv3(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    k_in: torch.Tensor,
    w_k: torch.Tensor,
    v_in: torch.Tensor,
    w_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch to fused 3-branch BF16 GEMV CUDA kernel (M<=8) / cuBLAS TC (M>=9) or fallback."""
    if (
        q_in.is_cuda
        and w_q.is_cuda
        and k_in.is_cuda
        and w_k.is_cuda
        and v_in.is_cuda
        and w_v.is_cuda
        and q_in.dtype == torch.bfloat16
        and w_q.dtype == torch.bfloat16
        and k_in.dtype == torch.bfloat16
        and w_k.dtype == torch.bfloat16
        and v_in.dtype == torch.bfloat16
        and w_v.dtype == torch.bfloat16
        and _use_direct_ext()
        and has_inkling_engine_ops()
    ):
        ext = get_cuda_ext()
        res = ext.mate_cuda_inkling_bf16_gemv_qkv3(q_in, w_q, k_in, w_k, v_in, w_v)
        return res[0], res[1], res[2]
    return inkling_bf16_gemv_qkv3_ref(q_in, w_q, k_in, w_k, v_in, w_v)


def _is_fp8_weight(t: torch.Tensor) -> bool:
    return t.dtype in (torch.float8_e4m3fn, torch.uint8)


def inkling_fp8_gemv_fused_ref(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for mate_cuda_inkling_fp8_gemv_fused."""
    w_f32 = _fp8_decode_f32(w_fp8) * w_scale.float().reshape(-1, 1)
    y = F.linear(x.float(), w_f32, bias.float() if bias is not None else None).to(x.dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def inkling_fp8_gemv_fused(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch to fused CUDA per-row FP8 GEMV (M<=8) / FP8 TC _scaled_mm (M>=9) or fallback."""
    if (
        x.is_cuda
        and w_fp8.is_cuda
        and w_scale.is_cuda
        and x.dtype == torch.bfloat16
        and _is_fp8_weight(w_fp8)
        and _use_direct_ext()
        and has_inkling_engine_ops()
    ):
        ext = get_cuda_ext()
        return ext.mate_cuda_inkling_fp8_gemv_fused(x, w_fp8, w_scale, bias, out)
    return inkling_fp8_gemv_fused_ref(x, w_fp8, w_scale, bias=bias, out=out)


def inkling_fp8_gemv_qkv3_ref(
    q_in: torch.Tensor,
    w_q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_in: torch.Tensor,
    w_k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_in: torch.Tensor,
    w_v_fp8: torch.Tensor,
    s_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for mate_cuda_inkling_fp8_gemv_qkv3."""
    yq = inkling_fp8_gemv_fused_ref(q_in, w_q_fp8, s_q)
    yk = inkling_fp8_gemv_fused_ref(k_in, w_k_fp8, s_k)
    yv = inkling_fp8_gemv_fused_ref(v_in, w_v_fp8, s_v)
    return yq, yk, yv


def inkling_fp8_gemv_qkv3(
    q_in: torch.Tensor,
    w_q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_in: torch.Tensor,
    w_k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_in: torch.Tensor,
    w_v_fp8: torch.Tensor,
    s_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch to fused 3-branch per-row FP8 GEMV CUDA kernel (M<=8) / FP8 TC (M>=9) or fallback."""
    if (
        q_in.is_cuda
        and w_q_fp8.is_cuda
        and s_q.is_cuda
        and k_in.is_cuda
        and w_k_fp8.is_cuda
        and s_k.is_cuda
        and v_in.is_cuda
        and w_v_fp8.is_cuda
        and s_v.is_cuda
        and q_in.dtype == torch.bfloat16
        and k_in.dtype == torch.bfloat16
        and v_in.dtype == torch.bfloat16
        and _is_fp8_weight(w_q_fp8)
        and _is_fp8_weight(w_k_fp8)
        and _is_fp8_weight(w_v_fp8)
        and _use_direct_ext()
        and has_inkling_engine_ops()
    ):
        ext = get_cuda_ext()
        res = ext.mate_cuda_inkling_fp8_gemv_qkv3(
            q_in, w_q_fp8, s_q, k_in, w_k_fp8, s_k, v_in, w_v_fp8, s_v
        )
        return res[0], res[1], res[2]
    return inkling_fp8_gemv_qkv3_ref(
        q_in, w_q_fp8, s_q, k_in, w_k_fp8, s_k, v_in, w_v_fp8, s_v
    )


# 3. Fused Q/Rel clip + K/V sconv/clip/norm + KV cache write


def inkling_qkv_sconv_clip_write_ref(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    q_clip_scale: torch.Tensor,
    rel_clip_scale: torch.Tensor,
    k_sconv_w_lag: torch.Tensor,
    v_sconv_w_lag: torch.Tensor,
    k_conv_buf: torch.Tensor,
    v_conv_buf: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    k_dyn_w: torch.Tensor | None = None,
    v_dyn_w: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    kv_mode: int = KV_MODE_UNCOMPRESSED,
    is_sliding: bool = True,
    is_ring_cache: bool = True,
    update_cache: bool = True,
    use_r4_fwht: bool = False,
    qk_clip_threshold: float = 22.627416997969522,
    rel_clip_threshold: float = 8.0,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
    rms_norm_eps: float = 1e-6,
    q_out: torch.Tensor | None = None,
    rel_out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for mate_cuda_inkling_qkv_sconv_clip_write."""
    _ = (slots_grouped, max_tokens_per_slot)
    bsz_m = int(q_raw.shape[0])
    h_q = int(q_clip_scale.shape[0])
    d_head = int(q_clip_scale.shape[1])
    d_rel = int(rel_clip_scale.shape[1])
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])

    q_3d = q_raw.reshape(bsz_m, h_q, d_head)
    rel_3d = rel_raw.reshape(bsz_m, h_q, d_rel)
    k_2d = k_raw.reshape(bsz_m, h_kv * d_head)
    v_2d = v_raw.reshape(bsz_m, h_kv * d_head)

    # Q ScaledL2Clip (+ LogScale on full layers)
    qf = q_3d.float() * q_clip_scale.float().unsqueeze(0)
    q_norm = torch.linalg.vector_norm(qf, dim=-1, keepdim=True)
    q_clipped = (qf * (float(qk_clip_threshold) / (q_norm + 1e-6)).clamp(max=1.0)).to(q_raw.dtype)

    # Rel ScaledL2Clip (+ LogScale on full layers)
    rf = rel_3d.float() * rel_clip_scale.float().unsqueeze(0)
    r_norm = torch.linalg.vector_norm(rf, dim=-1, keepdim=True)
    r_clipped = (rf * (float(rel_clip_threshold) / (r_norm + 1e-6)).clamp(max=1.0)).to(rel_raw.dtype)

    if not is_sliding:
        tau = 1.0 + float(log_alpha) * torch.log(
            ((pos_ids.float() + 1.0) / float(log_n_floor)).clamp(min=1.0)
        )
        q_res = (q_clipped.float() * tau[:, None, None]).to(q_raw.dtype)
        rel_res = (r_clipped.float() * tau[:, None, None]).to(rel_raw.dtype)
    else:
        q_res = q_clipped
        rel_res = r_clipped

    # K short conv + L2Clip
    k_conv = _sconv_batch_ref(
        k_2d,
        k_sconv_w_lag,
        k_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=k_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    kf = k_conv.float()
    k_norm = torch.linalg.vector_norm(kf, dim=-1, keepdim=True)
    k_ready = (kf * (float(qk_clip_threshold) / (k_norm + 1e-6)).clamp(max=1.0)).to(k_raw.dtype)

    # V short conv + UnweightedRMSNorm
    v_conv = _sconv_batch_ref(
        v_2d,
        v_sconv_w_lag,
        v_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=v_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    v_ready = _unweighted_rms_norm_f32(v_conv, rms_norm_eps).to(v_raw.dtype)

    if update_cache:
        slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
        poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
        for m in range(bsz_m):
            pm = poss[m]
            if pm < 0:
                continue
            sm = slots[m]
            wpos = (pm % cache_len) if is_ring_cache else pm
            km = k_ready[m].float()  # [H_kv, D]
            vm = v_ready[m].float()  # [H_kv, D]

            if kv_mode == KV_MODE_UNCOMPRESSED:
                k_cache[sm, :, wpos, :].copy_(km.to(k_cache.dtype))
                v_cache[sm, :, wpos, :].copy_(vm.to(v_cache.dtype))
            elif kv_mode == KV_MODE_FP8_E4M3:
                for vec, cache_t, sc_t in ((km, k_cache, k_scales), (vm, v_cache, v_scales)):
                    if sc_t is None:
                        enc = _fp8_encode_u8(vec)
                    elif sc_t.ndim == 4:
                        n_g = d_head // 32
                        vg = vec.reshape(h_kv, n_g, 32)
                        amax = vg.abs().amax(dim=-1)
                        valid = amax > 1e-8
                        sc = torch.where(valid, amax / 448.0, torch.ones_like(amax))
                        inv_sc = torch.where(valid, 448.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
                        sc_t[sm, :, wpos, :].copy_(sc.to(sc_t.dtype))
                        enc = _fp8_encode_u8((vg * inv_sc.unsqueeze(-1)).reshape(h_kv, d_head))
                    else:
                        amax = vec.abs().amax(dim=-1)
                        valid = amax > 1e-8
                        sc = torch.where(valid, amax / 448.0, torch.ones_like(amax))
                        inv_sc = torch.where(valid, 448.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
                        sc_t[sm, :, wpos].copy_(sc.to(sc_t.dtype))
                        enc = _fp8_encode_u8(vec * inv_sc.unsqueeze(-1))
                    if cache_t.dtype == torch.float8_e4m3fn:
                        cache_t[sm, :, wpos, :].copy_(enc.view(torch.float8_e4m3fn))
                    else:
                        cache_t[sm, :, wpos, :].copy_(enc)
            elif kv_mode == KV_MODE_R4KV_4BIT:
                assert k_scales is not None and v_scales is not None
                if use_r4_fwht:
                    km = _fwht_last_dim(km)
                    vm = _fwht_last_dim(vm)
                kp, ksc = _r4_pack_vec(km, k_scales.dtype)
                vp, vsc = _r4_pack_vec(vm, v_scales.dtype)
                k_cache[sm, :, wpos, :].copy_(kp)
                v_cache[sm, :, wpos, :].copy_(vp)
                k_scales[sm, :, wpos, :].copy_(ksc)
                v_scales[sm, :, wpos, :].copy_(vsc)
            else:
                raise ValueError(f"unsupported kv_mode={kv_mode}")

    if q_out is not None:
        q_out.copy_(q_res)
        q_res = q_out
    if rel_out is not None:
        rel_out.copy_(rel_res)
        rel_res = rel_out
    return q_res, rel_res


def inkling_qkv_sconv_clip_write(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    q_clip_scale: torch.Tensor,
    rel_clip_scale: torch.Tensor,
    k_sconv_w_lag: torch.Tensor,
    v_sconv_w_lag: torch.Tensor,
    k_conv_buf: torch.Tensor,
    v_conv_buf: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    k_dyn_w: torch.Tensor | None = None,
    v_dyn_w: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    kv_mode: int = KV_MODE_UNCOMPRESSED,
    is_sliding: bool = True,
    is_ring_cache: bool = True,
    update_cache: bool = True,
    use_r4_fwht: bool = False,
    qk_clip_threshold: float = 22.627416997969522,
    rel_clip_threshold: float = 8.0,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
    rms_norm_eps: float = 1e-6,
    q_out: torch.Tensor | None = None,
    rel_out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to fused CUDA QKV sconv/clip/write kernel or exact PyTorch fallback."""
    if q_raw.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        res = ext.mate_cuda_inkling_qkv_sconv_clip_write(
            q_raw,
            k_raw,
            v_raw,
            rel_raw,
            q_clip_scale,
            rel_clip_scale,
            k_sconv_w_lag,
            v_sconv_w_lag,
            k_dyn_w,
            v_dyn_w,
            k_conv_buf,
            v_conv_buf,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            slot_ids,
            pos_ids,
            int(kv_mode),
            bool(is_sliding),
            bool(is_ring_cache),
            bool(update_cache),
            bool(use_r4_fwht),
            float(qk_clip_threshold),
            float(rel_clip_threshold),
            int(log_n_floor),
            float(log_alpha),
            float(rms_norm_eps),
            q_out,
            rel_out,
            bool(slots_grouped),
            int(max_tokens_per_slot),
        )
        return res[0], res[1]

    return inkling_qkv_sconv_clip_write_ref(
        q_raw,
        k_raw,
        v_raw,
        rel_raw,
        q_clip_scale,
        rel_clip_scale,
        k_sconv_w_lag,
        v_sconv_w_lag,
        k_conv_buf,
        v_conv_buf,
        k_cache,
        v_cache,
        slot_ids,
        pos_ids,
        k_dyn_w=k_dyn_w,
        v_dyn_w=v_dyn_w,
        k_scales=k_scales,
        v_scales=v_scales,
        kv_mode=kv_mode,
        is_sliding=is_sliding,
        is_ring_cache=is_ring_cache,
        update_cache=update_cache,
        use_r4_fwht=use_r4_fwht,
        qk_clip_threshold=qk_clip_threshold,
        rel_clip_threshold=rel_clip_threshold,
        log_n_floor=log_n_floor,
        log_alpha=log_alpha,
        rms_norm_eps=rms_norm_eps,
        q_out=q_out,
        rel_out=rel_out,
        slots_grouped=slots_grouped,
        max_tokens_per_slot=max_tokens_per_slot,
    )


# 4. Split-K FlashDecoding attention with on-the-fly rel bias + sink + gate


def _decode_kv_slice_ref(
    cache: torch.Tensor,
    scales: torch.Tensor | None,
    slot: int,
    h_kv: int,
    idx_list: list[int],
    kv_mode: int,
    d_head: int,
) -> torch.Tensor:
    idx_t = torch.tensor(idx_list, device=cache.device, dtype=torch.long)
    if kv_mode == KV_MODE_UNCOMPRESSED:
        return cache[slot, h_kv, idx_t, :].float()
    if kv_mode == KV_MODE_FP8_E4M3:
        raw = _fp8_decode_f32(cache[slot, h_kv, idx_t, :])
        if scales is None:
            return raw
        if scales.ndim == 4:
            n_g = d_head // 32
            sc = scales[slot, h_kv, idx_t, :].float()
            return (raw.reshape(-1, n_g, 32) * sc.unsqueeze(-1)).reshape(-1, d_head)
        sc = scales[slot, h_kv, idx_t].float()
        return raw * sc.unsqueeze(-1)
    if kv_mode == KV_MODE_R4KV_4BIT:
        assert scales is not None
        return _r4_unpack_vec(cache[slot, h_kv, idx_t, :], scales[slot, h_kv, idx_t, :])
    raise ValueError(f"unsupported kv_mode={kv_mode}")


def inkling_splitk_attn_gate_ref(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_table: torch.Tensor,
    sinks: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    gate_attn: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    kv_mode: int = KV_MODE_UNCOMPRESSED,
    sliding_window: int = 1024,
    is_ring_cache: bool = True,
    rel_table_transposed: bool = False,
    use_r4_fwht: bool = False,
    attn_scale: float = -1.0,
    num_splits: int = 0,
    kv_len_hint: int = -1,
    max_splits: int = 32,
    out_dtype: torch.dtype | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> torch.Tensor:
    """Exact PyTorch reference for mate_cuda_inkling_splitk_attn_gate."""
    _ = (
        num_splits,
        kv_len_hint,
        max_splits,
        partial_out,
        partial_m,
        partial_l,
        slots_grouped,
        max_tokens_per_slot,
    )
    bsz_m, h_q, d_head = q.shape
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])
    num_kv_groups = h_q // h_kv
    eff_scale = float(attn_scale) if attn_scale > 0.0 else (d_head ** -0.5)
    eff_dtype = out_dtype if out_dtype is not None else q.dtype

    rtab = rel_table.float().transpose(0, 1).contiguous() if rel_table_transposed else rel_table.float()
    rel_extent = int(rtab.shape[1])

    slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
    poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
    qf = q.float()
    if kv_mode == KV_MODE_R4KV_4BIT and use_r4_fwht:
        qf = _fwht_last_dim(qf)
    rel_f = rel_states.float()
    sinks_f = sinks.float()

    res = torch.zeros((bsz_m, h_q, d_head), device=q.device, dtype=torch.float32)

    for m in range(bsz_m):
        sm = slots[m]
        q_pos = poss[m]
        p_start = max(0, q_pos - int(sliding_window) + 1) if sliding_window > 0 else 0
        p_end = q_pos + 1 if q_pos >= 0 else 0
        if p_end <= p_start:
            continue
        p_positions = list(range(p_start, p_end))
        cache_indices = [(p % cache_len) if is_ring_cache else p for p in p_positions]
        dists = [q_pos - p for p in p_positions]
        dist_t = torch.tensor(dists, device=q.device, dtype=torch.long)
        valid_rel = (dist_t >= 0) & (dist_t < rel_extent)
        clamped_dist = dist_t.clamp(0, rel_extent - 1)

        k_by_kv: list[torch.Tensor] = []
        v_by_kv: list[torch.Tensor] = []
        for hkv in range(h_kv):
            k_by_kv.append(_decode_kv_slice_ref(k_cache, k_scales, sm, hkv, cache_indices, kv_mode, d_head))
            v_by_kv.append(_decode_kv_slice_ref(v_cache, v_scales, sm, hkv, cache_indices, kv_mode, d_head))

        for h in range(h_q):
            hkv = h // num_kv_groups
            k_mat = k_by_kv[hkv]  # [L, D]
            v_mat = v_by_kv[hkv]  # [L, D]
            scores = torch.matmul(k_mat, qf[m, h]) * eff_scale  # [L]
            # On-the-fly relative position bias: rel_states[m, h] . rel_table[:, dist]
            rel_bias = torch.matmul(rel_f[m, h], rtab[:, clamped_dist])
            rel_bias = rel_bias.masked_fill(~valid_rel, 0.0)
            scores = scores + rel_bias
            sink_val = sinks_f[m, h].reshape(1)
            combined = torch.cat([scores, sink_val], dim=0)
            probs = F.softmax(combined, dim=-1)[:-1]
            res[m, h] = torch.matmul(probs, v_mat)

    if kv_mode == KV_MODE_R4KV_4BIT and use_r4_fwht:
        res = _fwht_last_dim(res)

    if gate_attn is not None:
        gate_3d = gate_attn.float().reshape(bsz_m, h_q, d_head)
        res = res * torch.sigmoid(gate_3d)

    out_flat = res.reshape(bsz_m, h_q * d_head).to(eff_dtype)
    if out is not None:
        out.copy_(out_flat.reshape(out.shape))
        return out
    return out_flat


def inkling_splitk_attn_gate(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_table: torch.Tensor,
    sinks: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    gate_attn: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    kv_mode: int = KV_MODE_UNCOMPRESSED,
    sliding_window: int = 1024,
    is_ring_cache: bool = True,
    rel_table_transposed: bool = False,
    use_r4_fwht: bool = False,
    attn_scale: float = -1.0,
    num_splits: int = 0,
    kv_len_hint: int = -1,
    max_splits: int = 32,
    out_dtype: torch.dtype | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> torch.Tensor:
    """Dispatch to Split-K FlashDecoding CUDA kernel or exact PyTorch fallback."""
    if q.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        out_dt_code = -1 if out_dtype is None else dtype_to_code(out_dtype)
        return ext.mate_cuda_inkling_splitk_attn_gate(
            q,
            rel_states,
            rel_table,
            sinks,
            gate_attn,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            slot_ids,
            pos_ids,
            int(kv_mode),
            int(sliding_window),
            bool(is_ring_cache),
            bool(rel_table_transposed),
            bool(use_r4_fwht),
            float(attn_scale),
            int(num_splits),
            int(kv_len_hint),
            int(max_splits),
            int(out_dt_code),
            partial_out,
            partial_m,
            partial_l,
            out,
            bool(slots_grouped),
            int(max_tokens_per_slot),
        )

    return inkling_splitk_attn_gate_ref(
        q,
        rel_states,
        rel_table,
        sinks,
        k_cache,
        v_cache,
        slot_ids,
        pos_ids,
        gate_attn=gate_attn,
        k_scales=k_scales,
        v_scales=v_scales,
        kv_mode=kv_mode,
        sliding_window=sliding_window,
        is_ring_cache=is_ring_cache,
        rel_table_transposed=rel_table_transposed,
        use_r4_fwht=use_r4_fwht,
        attn_scale=attn_scale,
        num_splits=num_splits,
        kv_len_hint=kv_len_hint,
        max_splits=max_splits,
        out_dtype=out_dtype,
        partial_out=partial_out,
        partial_m=partial_m,
        partial_l=partial_l,
        out=out,
        slots_grouped=slots_grouped,
        max_tokens_per_slot=max_tokens_per_slot,
    )


# 5. Fused post-attn sconv + block boundary + mlp BlockAttnRes + msg gate + norm


def inkling_post_attn_mlp_pre_ref(
    attn_out: torch.Tensor,
    block_residual: torch.Tensor,
    block_states: torch.Tensor,
    sconv_w_lag: torch.Tensor,
    conv_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    mlp_res_query: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    *,
    n_blocks: int = -1,
    is_block_boundary: bool = False,
    update_cache: bool = True,
    mlp_msg: torch.Tensor | None = None,
    mlp_msg_down_w: torch.Tensor | None = None,
    mlp_msg_forget_w: torch.Tensor | None = None,
    mlp_msg_gain_w: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    out_mlp_in: torch.Tensor | None = None,
    out_residual: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for mate_cuda_inkling_post_attn_mlp_pre."""
    _ = (slots_grouped, max_tokens_per_slot)
    eff_dtype = out_dtype if out_dtype is not None else attn_out.dtype
    eff_n_blk = int(block_states.shape[1]) if n_blocks < 0 else int(n_blocks)

    attn_conv = _sconv_batch_ref(
        attn_out,
        sconv_w_lag,
        conv_buf,
        slot_ids,
        pos_ids,
        update_cache=update_cache,
    )
    active_blocks = block_states[:, :eff_n_blk, :]
    if is_block_boundary:
        residual = h_mid = attn_conv.float()
        block_states_mlp = torch.cat([active_blocks, block_residual.unsqueeze(-2).to(block_states.dtype)], dim=-2)
        if int(block_states.shape[1]) > eff_n_blk:
            block_states[:, eff_n_blk, :].copy_(block_residual.to(block_states.dtype))
    else:
        residual = h_mid = block_residual.float() + attn_conv.float()
        block_states_mlp = active_blocks

    h_mlp = _block_attn_res_2d(mlp_res_query, block_states_mlp, h_mid, eps=rms_norm_eps)[0]
    if mlp_msg is not None:
        assert mlp_msg_down_w is not None and mlp_msg_forget_w is not None and mlp_msg_gain_w is not None
        h_mlp = _message_gate_ref(
            h_mlp, mlp_msg, mlp_msg_down_w, mlp_msg_forget_w, mlp_msg_gain_w, eps=rms_norm_eps
        )
    mlp_in = _weighted_rms_norm(h_mlp, post_attn_norm_w, rms_norm_eps, eff_dtype)

    if out_mlp_in is not None:
        out_mlp_in.copy_(mlp_in)
        mlp_in = out_mlp_in
    if out_residual is not None:
        out_residual.copy_(residual)
        residual = out_residual
    return mlp_in, residual


def inkling_post_attn_mlp_pre(
    attn_out: torch.Tensor,
    block_residual: torch.Tensor,
    block_states: torch.Tensor,
    sconv_w_lag: torch.Tensor,
    conv_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    mlp_res_query: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    *,
    n_blocks: int = -1,
    is_block_boundary: bool = False,
    update_cache: bool = True,
    mlp_msg: torch.Tensor | None = None,
    mlp_msg_down_w: torch.Tensor | None = None,
    mlp_msg_forget_w: torch.Tensor | None = None,
    mlp_msg_gain_w: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    out_mlp_in: torch.Tensor | None = None,
    out_residual: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to fused CUDA post-attn/mlp-pre kernel or exact PyTorch fallback."""
    if attn_out.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        out_dt_code = -1 if out_dtype is None else dtype_to_code(out_dtype)
        res = ext.mate_cuda_inkling_post_attn_mlp_pre(
            attn_out,
            block_residual,
            block_states,
            int(n_blocks),
            sconv_w_lag,
            conv_buf,
            slot_ids,
            pos_ids,
            mlp_res_query,
            post_attn_norm_w,
            bool(is_block_boundary),
            bool(update_cache),
            mlp_msg,
            mlp_msg_down_w,
            mlp_msg_forget_w,
            mlp_msg_gain_w,
            float(rms_norm_eps),
            int(out_dt_code),
            out_mlp_in,
            out_residual,
            bool(slots_grouped),
            int(max_tokens_per_slot),
        )
        return res[0], res[1]

    return inkling_post_attn_mlp_pre_ref(
        attn_out,
        block_residual,
        block_states,
        sconv_w_lag,
        conv_buf,
        slot_ids,
        pos_ids,
        mlp_res_query,
        post_attn_norm_w,
        n_blocks=n_blocks,
        is_block_boundary=is_block_boundary,
        update_cache=update_cache,
        mlp_msg=mlp_msg,
        mlp_msg_down_w=mlp_msg_down_w,
        mlp_msg_forget_w=mlp_msg_forget_w,
        mlp_msg_gain_w=mlp_msg_gain_w,
        rms_norm_eps=rms_norm_eps,
        out_dtype=out_dtype,
        out_mlp_in=out_mlp_in,
        out_residual=out_residual,
        slots_grouped=slots_grouped,
        max_tokens_per_slot=max_tokens_per_slot,
    )


# 6. Fused post-MLP short convolution + ring update + residual add


def inkling_post_mlp_res_ref(
    mlp_out: torch.Tensor,
    residual: torch.Tensor,
    sconv_w_lag: torch.Tensor,
    conv_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    update_cache: bool = True,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> torch.Tensor:
    """Exact PyTorch reference for mate_cuda_inkling_post_mlp_res."""
    _ = (slots_grouped, max_tokens_per_slot)
    eff_dtype = out_dtype if out_dtype is not None else mlp_out.dtype
    mlp_conv = _sconv_batch_ref(
        mlp_out,
        sconv_w_lag,
        conv_buf,
        slot_ids,
        pos_ids,
        update_cache=update_cache,
    )
    res = (residual.float() + mlp_conv.float()).to(eff_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def inkling_post_mlp_res(
    mlp_out: torch.Tensor,
    residual: torch.Tensor,
    sconv_w_lag: torch.Tensor,
    conv_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    update_cache: bool = True,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    slots_grouped: bool = False,
    max_tokens_per_slot: int = 0,
) -> torch.Tensor:
    """Dispatch to fused CUDA post-MLP residual kernel or exact PyTorch fallback."""
    if mlp_out.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        out_dt_code = -1 if out_dtype is None else dtype_to_code(out_dtype)
        return ext.mate_cuda_inkling_post_mlp_res(
            mlp_out,
            residual,
            sconv_w_lag,
            conv_buf,
            slot_ids,
            pos_ids,
            bool(update_cache),
            int(out_dt_code),
            out,
            bool(slots_grouped),
            int(max_tokens_per_slot),
        )

    return inkling_post_mlp_res_ref(
        mlp_out,
        residual,
        sconv_w_lag,
        conv_buf,
        slot_ids,
        pos_ids,
        update_cache=update_cache,
        out_dtype=out_dtype,
        out=out,
        slots_grouped=slots_grouped,
        max_tokens_per_slot=max_tokens_per_slot,
    )


# 7. Fused deterministic Inkling router projection + sigmoid top-K


def inkling_router_topk_ref(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    router_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    route_scale: float = 8.0,
    renorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for mate_cuda_inkling_router_topk."""
    orig_shape = x.shape[:-1]
    h_dim = int(x.shape[-1])
    x_2d = x.reshape(-1, h_dim)
    logits = F.linear(x_2d.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    sel = scores + router_bias.float().unsqueeze(0) if router_bias is not None else scores
    _, order = torch.sort(sel, dim=-1, descending=True, stable=True)
    idx = order[:, : int(top_k)]
    raw_w = scores.gather(-1, idx)
    if renorm:
        denom = raw_w.sum(dim=-1, keepdim=True)
        w = torch.where(denom > 1e-20, raw_w * (float(route_scale) / denom.clamp(min=1e-20)), torch.zeros_like(raw_w))
    else:
        w = raw_w * float(route_scale)
    ids = idx.to(torch.int32)
    if len(orig_shape) != 1:
        return ids.reshape(*orig_shape, int(top_k)), w.reshape(*orig_shape, int(top_k))
    return ids, w


def inkling_router_topk(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    router_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    route_scale: float = 8.0,
    renorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to fused deterministic CUDA router top-K kernel or exact PyTorch fallback."""
    if x.is_cuda and gate_w.is_cuda and _use_direct_ext() and has_inkling_engine_ops():
        ext = get_cuda_ext()
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, int(x.shape[-1]))
        ids, weights = ext.mate_cuda_inkling_router_topk(
            x_2d,
            gate_w,
            router_bias,
            int(top_k),
            float(route_scale),
            bool(renorm),
        )
        if len(orig_shape) != 1:
            return ids.reshape(*orig_shape, int(top_k)), weights.reshape(*orig_shape, int(top_k))
        return ids, weights

    return inkling_router_topk_ref(
        x,
        gate_w,
        router_bias,
        top_k=top_k,
        route_scale=route_scale,
        renorm=renorm,
    )


def inkling_set_l2_persistence(
    tensor: torch.Tensor | None,
    hit_ratio: float = 1.0,
) -> bool:
    """Pin tensor bytes in persisting L2 cache on the active CUDA stream.

    Returns True when the CUDA persistence op was invoked, or False on CPU /
    when the compiled CUDA extension does not export the optional L2 op.
    """
    if tensor is None or (not isinstance(tensor, torch.Tensor)) or (not tensor.is_cuda):
        return False
    if tensor.numel() == 0:
        return False
    if _use_direct_ext() and is_available():
        try:
            ext = get_cuda_ext()
        except Exception:
            return False
        fn = getattr(ext, "mate_cuda_inkling_set_l2_persistence", None)
        if fn is not None:
            ratio = min(1.0, max(0.0, float(hit_ratio)))
            fn(tensor, ratio)
            return True
    return False


def inkling_reset_l2_persistence() -> bool:
    """Reset the persisting L2 cache access policy window on the active CUDA stream.

    Returns True when the CUDA reset op was invoked, or False on CPU /
    when the compiled CUDA extension does not export the optional L2 op.
    """
    if torch.cuda.is_available() and _use_direct_ext() and is_available():
        try:
            ext = get_cuda_ext()
        except Exception:
            return False
        fn = getattr(ext, "mate_cuda_inkling_reset_l2_persistence", None)
        if fn is not None:
            fn()
            return True
    return False


def inkling_loopquant_svh_clip_ref(
    x: torch.Tensor,
    svh_table: torch.Tensor,
    loop_pass: int,
    clip_thresh_table: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for per-loop svh scaling and symmetric activation clipping."""
    lp = int(loop_pass)
    if svh_table.ndim != 2:
        raise ValueError(f"svh_table must be 2D [num_loops, N], got shape {tuple(svh_table.shape)}")
    if lp < 0 or lp >= int(svh_table.shape[0]):
        raise ValueError(f"loop_pass={lp} out of range for num_loops={int(svh_table.shape[0])}")
    if int(x.shape[-1]) != int(svh_table.shape[1]):
        raise ValueError(
            f"x last dim {int(x.shape[-1])} does not match svh_table width {int(svh_table.shape[1])}"
        )

    svh = svh_table[lp].to(device=x.device, dtype=torch.float32)
    y = x.to(torch.float32) * svh
    if clip_thresh_table is not None:
        clip_t = clip_thresh_table.to(device=x.device, dtype=torch.float32)
        if clip_t.ndim != 1 or int(clip_t.shape[0]) < int(svh_table.shape[0]):
            raise ValueError(
                f"clip_thresh_table must have shape [num_loops], got {tuple(clip_t.shape)}"
            )
        clip_val = float(clip_t[lp].item())
        if clip_val > 0.0:
            y = y.clamp(min=-clip_val, max=clip_val)
    res = y.to(dtype=x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def inkling_loopquant_svh_clip(
    x: torch.Tensor,
    svh_table: torch.Tensor,
    loop_pass: int,
    clip_thresh_table: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-loop svh scaling and optional ILPA symmetric clipping (CUDA with PyTorch fallback)."""
    if x.is_cuda and svh_table.is_cuda and _use_direct_ext() and is_available():
        try:
            ext = get_cuda_ext()
        except Exception:
            ext = None
        fn = getattr(ext, "mate_cuda_inkling_loopquant_svh_clip", None) if ext is not None else None
        if fn is not None:
            clip_arg = (
                clip_thresh_table.to(device=x.device, dtype=torch.float32).contiguous()
                if clip_thresh_table is not None
                else None
            )
            return fn(
                x.contiguous(),
                svh_table.to(device=x.device, dtype=torch.float32).contiguous(),
                int(loop_pass),
                clip_arg,
                out,
            )
    return inkling_loopquant_svh_clip_ref(
        x,
        svh_table,
        loop_pass,
        clip_thresh_table=clip_thresh_table,
        out=out,
    )


def inkling_loopvq_encode_ref(
    x: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
    out_codes: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for LoopVQ sub-vector quantization (0.25-0.50 bpe)."""
    bits = int(codebook_bits)
    if bits not in (4, 8):
        raise ValueError(f"codebook_bits must be 4 or 8, got {bits}")
    if codebook.ndim != 2:
        raise ValueError(f"codebook must be 2D [K, subvec_dim], got {tuple(codebook.shape)}")
    num_codes, subvec_dim = int(codebook.shape[0]), int(codebook.shape[1])
    if num_codes < 1 or num_codes > (1 << bits):
        raise ValueError(f"num_codes={num_codes} exceeds 2^{bits}")
    dim = int(x.shape[-1])
    if dim % subvec_dim != 0:
        raise ValueError(f"last dim {dim} must be divisible by subvec_dim={subvec_dim}")
    n_subvecs = dim // subvec_dim
    if bits == 4 and (n_subvecs % 2) != 0:
        raise ValueError(f"n_subvecs={n_subvecs} must be even for 4-bit packing")

    lead_shape = tuple(x.shape[:-1])
    xf = x.to(torch.float32)
    cb = codebook.to(device=x.device, dtype=torch.float32)

    norm_sq = (xf * xf).sum(dim=-1)
    scale_f32 = torch.sqrt(norm_sq / float(n_subvecs))
    scale_f32 = torch.nan_to_num(
        scale_f32,
        nan=1e-6,
        posinf=65504.0,
        neginf=1e-6,
    ).clamp(min=1e-6, max=65504.0)
    scales_fp16 = scale_f32.to(torch.float16)
    inv_scale = 1.0 / scales_fp16.to(torch.float32).clamp(min=1e-6)

    x_norm = (xf * inv_scale.unsqueeze(-1)).reshape(-1, subvec_dim)
    # Squared L2 distances: ||x||^2 + ||c||^2 - 2 x.c
    x_sq = (x_norm * x_norm).sum(dim=-1, keepdim=True)
    c_sq = (cb * cb).sum(dim=-1).unsqueeze(0)
    dists = x_sq + c_sq - 2.0 * torch.matmul(x_norm, cb.t())
    idx = torch.argmin(dists, dim=-1).reshape(*lead_shape, n_subvecs)

    if bits == 8:
        codes_u8 = idx.to(torch.uint8).contiguous()
    else:
        idx_pairs = idx.reshape(*lead_shape, n_subvecs // 2, 2).to(torch.uint8)
        codes_u8 = ((idx_pairs[..., 0] & 0x0F) | ((idx_pairs[..., 1] & 0x0F) << 4)).contiguous()

    if out_codes is not None:
        out_codes.copy_(codes_u8)
        codes_u8 = out_codes
    if out_scales is not None:
        out_scales.copy_(scales_fp16)
        scales_fp16 = out_scales
    return codes_u8, scales_fp16


def inkling_loopvq_encode(
    x: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
    out_codes: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode vectors into LoopVQ packed uint8 codes and FP16 scales (CUDA with PyTorch fallback)."""
    if x.is_cuda and codebook.is_cuda and _use_direct_ext() and is_available():
        try:
            ext = get_cuda_ext()
        except Exception:
            ext = None
        fn = getattr(ext, "mate_cuda_inkling_loopvq_encode", None) if ext is not None else None
        if fn is not None:
            return fn(
                x.contiguous(),
                codebook.to(device=x.device, dtype=torch.float32).contiguous(),
                int(codebook_bits),
                out_codes,
                out_scales,
            )
    return inkling_loopvq_encode_ref(
        x,
        codebook,
        codebook_bits=codebook_bits,
        out_codes=out_codes,
        out_scales=out_scales,
    )


def inkling_loopvq_decode_ref(
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for LoopVQ sub-vector decoding."""
    bits = int(codebook_bits)
    if bits not in (4, 8):
        raise ValueError(f"codebook_bits must be 4 or 8, got {bits}")
    if codebook.ndim != 2:
        raise ValueError(f"codebook must be 2D [K, subvec_dim], got {tuple(codebook.shape)}")
    subvec_dim = int(codebook.shape[1])
    lead_shape = tuple(scales.shape)
    cb = codebook.to(device=codes.device, dtype=torch.float32)

    if bits == 8:
        idx = codes.to(torch.long)
    else:
        lo = (codes & 0x0F).to(torch.long)
        hi = ((codes >> 4) & 0x0F).to(torch.long)
        idx = torch.stack((lo, hi), dim=-1).reshape(*lead_shape, int(codes.shape[-1]) * 2)

    n_subvecs = int(idx.shape[-1])
    gathered = cb.index_select(0, idx.reshape(-1)).reshape(*lead_shape, n_subvecs * subvec_dim)
    res = gathered * scales.to(device=codes.device, dtype=torch.float32).unsqueeze(-1)
    if out_dtype is not None:
        res = res.to(dtype=out_dtype)
    if out is not None:
        out.copy_(res.to(dtype=out.dtype))
        return out
    return res


def inkling_loopvq_decode(
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode LoopVQ packed uint8 codes and FP16 scales (CUDA with PyTorch fallback)."""
    if codes.is_cuda and scales.is_cuda and codebook.is_cuda and _use_direct_ext() and is_available():
        try:
            ext = get_cuda_ext()
        except Exception:
            ext = None
        fn = getattr(ext, "mate_cuda_inkling_loopvq_decode", None) if ext is not None else None
        if fn is not None:
            dt_code = -1 if out_dtype is None else dtype_to_code(out_dtype)
            return fn(
                codes.contiguous(),
                scales.to(device=codes.device, dtype=torch.float16).contiguous(),
                codebook.to(device=codes.device, dtype=torch.float32).contiguous(),
                int(codebook_bits),
                int(dt_code),
                out,
            )
    return inkling_loopvq_decode_ref(
        codes,
        scales,
        codebook,
        codebook_bits=codebook_bits,
        out_dtype=out_dtype,
        out=out,
    )


__all__ = [
    "KV_MODE_UNCOMPRESSED",
    "KV_MODE_FP8_E4M3",
    "KV_MODE_R4KV_4BIT",
    "KV_MODE_R4K_R2V",
    "KV_MODE_LOOPVQ",
    "has_inkling_engine_ops",
    "inkling_pre_attn_fused",
    "inkling_pre_attn_fused_ref",
    "inkling_bf16_gemv_fused",
    "inkling_bf16_gemv_fused_ref",
    "inkling_bf16_gemv_qkv3",
    "inkling_bf16_gemv_qkv3_ref",
    "inkling_fp8_gemv_fused",
    "inkling_fp8_gemv_fused_ref",
    "inkling_fp8_gemv_qkv3",
    "inkling_fp8_gemv_qkv3_ref",
    "inkling_qkv_sconv_clip_write",
    "inkling_qkv_sconv_clip_write_ref",
    "inkling_splitk_attn_gate",
    "inkling_splitk_attn_gate_ref",
    "inkling_post_attn_mlp_pre",
    "inkling_post_attn_mlp_pre_ref",
    "inkling_post_mlp_res",
    "inkling_post_mlp_res_ref",
    "inkling_router_topk",
    "inkling_router_topk_ref",
    "inkling_set_l2_persistence",
    "inkling_reset_l2_persistence",
    "inkling_loopquant_svh_clip",
    "inkling_loopquant_svh_clip_ref",
    "inkling_loopvq_encode",
    "inkling_loopvq_encode_ref",
    "inkling_loopvq_decode",
    "inkling_loopvq_decode_ref",
]
