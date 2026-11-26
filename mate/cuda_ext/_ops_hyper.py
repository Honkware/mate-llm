"""Fused Hyper-Residual CUDA op wrappers and exact PyTorch fallbacks for mate.cuda_ext.

Covers all 4 frontier hyper-residual families:
  - HYPER_GR4 (0): Qwen3.8-Flash-Next 4-branch Gated Residual (rank r=320)
  - HYPER_IHC4 (1): Hy4-Flash 4-branch implicit Hyper-Connections (Sinkhorn/convex)
  - HYPER_MEGA_MHC (2): DeepSeek-V4.1 Single-Pass Mega-mHC (doubly-stochastic Sinkhorn)
  - HYPER_INKLING_CTRL (3): Inkling-2-Mini 6-layer Block Attn Res + 4x rank-64 non-FMA controllers
"""
from __future__ import annotations

import math
from typing import Any

import torch

from ._build import _use_direct_ext, get_cuda_ext, is_available

HYPER_GR4: int = 0
HYPER_IHC4: int = 1
HYPER_MEGA_MHC: int = 2
HYPER_INKLING_CTRL: int = 3


def has_hyper_res_ops() -> bool:
    """Return True if the compiled CUDA extension exports mate_hyper_res kernels."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "mate_cuda_hyper_gr4")


def _can_use_cuda_ext(tensor: torch.Tensor, sym: str) -> bool:
    if not tensor.is_cuda or not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, sym)


def _write_or_return(
    val: torch.Tensor,
    out_opt: torch.Tensor | None,
) -> torch.Tensor:
    if out_opt is not None and out_opt.numel() > 0:
        out_opt.copy_(val)
        return out_opt
    return val


def _fwht_subspace_f32(x: torch.Tensor, subspace_dim: int) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the last dimension in FP32."""
    if subspace_dim not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {subspace_dim}")
    orig_shape = x.shape
    y = x.to(torch.float32).reshape(-1, subspace_dim)
    h = 1
    while h < subspace_dim:
        y = y.reshape(-1, subspace_dim // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, subspace_dim)
        h <<= 1
    inv_sqrt = 0.125 if subspace_dim == 64 else 0.08838834764831845
    return (y * inv_sqrt).reshape(orig_shape)


def _fwht_quantize_i8_ref(
    x_f32: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact MATE signed-FWHT + per-subspace symmetric INT8 quantization reference."""
    if subspace_dim not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {subspace_dim}")
    d = x_f32.shape[-1]
    inferred_pad = signs_in.shape[-1] if signs_in.ndim >= 1 else signs_in.numel()
    pad = int(padded_in) if int(padded_in) > 0 else int(inferred_pad)
    if pad < d or (pad % subspace_dim) != 0:
        raise ValueError(f"invalid padded_in={pad} for D={d}, subspace_dim={subspace_dim}")
    n_groups = pad // subspace_dim

    if pad > d:
        pad_shape = (*x_f32.shape[:-1], pad - d)
        x_pad = torch.cat((x_f32, torch.zeros(pad_shape, dtype=torch.float32, device=x_f32.device)), dim=-1)
    else:
        x_pad = x_f32

    s_f32 = signs_in.to(dtype=torch.float32, device=x_f32.device)
    x_signed = x_pad * s_f32
    x_grp = x_signed.reshape(*x_f32.shape[:-1], n_groups, subspace_dim)
    y_rot = _fwht_subspace_f32(x_grp, subspace_dim)

    amax = y_rot.abs().amax(dim=-1)
    valid = amax > 1e-8
    scales = torch.where(valid, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv = torch.where(valid, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q = torch.round(y_rot * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    x_i8 = q.reshape(*x_f32.shape[:-1], pad)
    return x_i8.contiguous(), scales.to(torch.float32).contiguous()


def _sinkhorn_knopp_ref(
    logits: torch.Tensor,
    iters: int,
    sinkhorn_eps: float,
) -> torch.Tensor:
    """Birkhoff polytope Sinkhorn-Knopp projection matching CUDA kernel verbatim."""
    m = logits.to(torch.float32)
    if iters <= 0:
        return torch.softmax(m, dim=-1)
    max_v = m.amax(dim=(-2, -1), keepdim=True)
    p = torch.exp(m - max_v)
    for _ in range(int(iters)):
        p = p / (p.sum(dim=-1, keepdim=True) + float(sinkhorn_eps))
        p = p / (p.sum(dim=-2, keepdim=True) + float(sinkhorn_eps))
    return p


def _apply_gate_act(x: torch.Tensor, gate_act: int) -> torch.Tensor:
    if gate_act == 1:
        return torch.tanh(x)
    if gate_act == 2:
        return torch.nn.functional.silu(x)
    return x


def _empty_fwht_outputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((0,), dtype=torch.int8, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
    )


def _branch_update_and_epilogue_ref(
    h_f32: torch.Tensor,
    sub_f32: torch.Tensor | None,
    g_pre: torch.Tensor,
    g_post: torch.Tensor,
    m_res: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None,
    orig_dtype: torch.dtype,
    eps: float,
    weight_offset: float,
    padded_in: int,
    subspace_dim: int,
    combine_after_update: bool,
    h_state_out_opt: torch.Tensor | None,
    x_norm_out_opt: torch.Tensor | None,
    x_i8_out_opt: torch.Tensor | None,
    x_scales_out_opt: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h_new = torch.einsum("mij,mjd->mid", m_res, h_f32)
    if sub_f32 is not None:
        h_new = h_new + g_post.unsqueeze(-1) * sub_f32.unsqueeze(1)

    h_out = _write_or_return(h_new.to(orig_dtype).contiguous(), h_state_out_opt)

    comb_src = h_new if combine_after_update else h_f32
    x_comb = (g_pre.unsqueeze(-1) * comb_src).sum(dim=1)
    inv_rms = torch.rsqrt(x_comb.square().mean(dim=-1, keepdim=True) + float(eps))
    nw_f32 = norm_weight.to(torch.float32) + float(weight_offset)
    x_norm_f32 = x_comb * inv_rms * nw_f32
    x_norm = _write_or_return(x_norm_f32.to(orig_dtype).contiguous(), x_norm_out_opt)

    if signs_in is not None and signs_in.numel() > 0:
        x_i8_val, x_sc_val = _fwht_quantize_i8_ref(x_norm_f32, signs_in, padded_in, subspace_dim)
        x_i8 = _write_or_return(x_i8_val, x_i8_out_opt)
        x_sc = _write_or_return(x_sc_val, x_scales_out_opt)
    else:
        x_i8, x_sc = _empty_fwht_outputs(h_f32.device)
    return h_out, x_norm, x_i8, x_sc


# ---------------------------------------------------------------------------
# Exact PyTorch CPU+GPU reference / fallback implementations
# ---------------------------------------------------------------------------


def hyper_gr4_ref(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    gate_act: int = 2,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32/BF16 reference for Qwen3.8-Flash-Next 4-branch GR (r=320)."""
    orig_dtype = h_state.dtype
    m, n, d = h_state.shape
    h_f32 = h_state.to(torch.float32)
    sub_f32 = sublayer_out.to(torch.float32) if (sublayer_out is not None and sublayer_out.numel() > 0) else None
    d_in = w_down.shape[1]

    if d_in == n * d:
        u = h_f32.reshape(m, n * d)
    else:
        u = h_f32.mean(dim=1)
    inv_rms_state = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + float(eps))
    z_raw = (u @ w_down.to(torch.float32).t()) * inv_rms_state
    z = _apply_gate_act(z_raw, int(gate_act))

    raw = z @ w_up.to(torch.float32).t()
    a = alpha_scales.to(torch.float32)
    g_pre = torch.sigmoid(a[0] * raw[:, :n] + b_pre.to(torch.float32))
    g_post = 2.0 * torch.sigmoid(a[1] * raw[:, n : 2 * n] + b_post.to(torch.float32))
    eye = torch.eye(n, dtype=torch.float32, device=h_state.device).unsqueeze(0)
    m_res = eye + torch.tanh(
        a[2] * raw[:, 2 * n :].reshape(m, n, n) + b_res.to(torch.float32).reshape(1, n, n)
    )

    if gates_out_opt is not None and gates_out_opt.numel() > 0:
        gates_cat = torch.cat((g_pre, g_post, m_res.reshape(m, n * n)), dim=-1)
        gates_out_opt.copy_(gates_cat)

    return _branch_update_and_epilogue_ref(
        h_f32, sub_f32, g_pre, g_post, m_res,
        norm_weight, signs_in, orig_dtype, eps, weight_offset,
        padded_in, subspace_dim, combine_after_update,
        h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt,
    )


def hyper_ihc4_ref(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    phi_width: torch.Tensor,
    phi_pre: torch.Tensor,
    phi_post: torch.Tensor,
    b_width: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-6,
    convex_pre: bool = True,
    padded_in: int = 0,
    subspace_dim: int = 128,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32/BF16 reference for Hy4-Flash 4-branch iHC."""
    orig_dtype = h_state.dtype
    m, n, _d = h_state.shape
    h_f32 = h_state.to(torch.float32)
    sub_f32 = sublayer_out.to(torch.float32) if (sublayer_out is not None and sublayer_out.numel() > 0) else None

    inv_rms_br = torch.rsqrt(h_f32.square().mean(dim=-1, keepdim=True) + float(eps))
    h_hat = h_f32 * inv_rms_br

    a = alpha_scales.to(torch.float32)
    raw_pre = a[0] * torch.einsum("mnd,d->mn", h_hat, phi_pre.to(torch.float32)) + b_pre.to(torch.float32)
    g_pre = torch.softmax(raw_pre, dim=-1) if convex_pre else torch.sigmoid(raw_pre)

    raw_post = a[1] * torch.einsum("mnd,d->mn", h_hat, phi_post.to(torch.float32)) + b_post.to(torch.float32)
    g_post = 2.0 * torch.sigmoid(raw_post)

    raw_w = a[2] * torch.einsum("mid,dj->mij", h_hat, phi_width.to(torch.float32)) + b_width.to(torch.float32).reshape(1, n, n)
    m_res = _sinkhorn_knopp_ref(raw_w, int(sinkhorn_iters), float(sinkhorn_eps))

    if gates_out_opt is not None and gates_out_opt.numel() > 0:
        gates_cat = torch.cat((g_pre, g_post, m_res.reshape(m, n * n)), dim=-1)
        gates_out_opt.copy_(gates_cat)

    return _branch_update_and_epilogue_ref(
        h_f32, sub_f32, g_pre, g_post, m_res,
        norm_weight, signs_in, orig_dtype, eps, weight_offset,
        padded_in, subspace_dim, combine_after_update,
        h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt,
    )


def hyper_mega_mhc_ref(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    phi_all: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    phi_rms_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-6,
    padded_in: int = 0,
    subspace_dim: int = 128,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32/BF16 reference for DeepSeek-V4.1 Single-Pass Mega-mHC."""
    orig_dtype = h_state.dtype
    m, n, d = h_state.shape
    h_f32 = h_state.to(torch.float32)
    sub_f32 = sublayer_out.to(torch.float32) if (sublayer_out is not None and sublayer_out.numel() > 0) else None
    d_in = phi_all.shape[1]

    if d_in == n * d:
        u = h_f32.reshape(m, n * d)
    else:
        u = h_f32.mean(dim=1)
    inv_rms_h = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + float(eps))
    if phi_rms_weight is not None and phi_rms_weight.numel() > 0:
        u_w = u * phi_rms_weight.to(torch.float32).reshape(1, d_in)
    else:
        u_w = u
    raw = (u_w @ phi_all.to(torch.float32).t()) * inv_rms_h

    a = alpha_scales.to(torch.float32)
    g_pre = torch.sigmoid(a[0] * raw[:, :n] + b_pre.to(torch.float32))
    g_post = 2.0 * torch.sigmoid(a[1] * raw[:, n : 2 * n] + b_post.to(torch.float32))
    tilde_res = a[2] * raw[:, 2 * n :].reshape(m, n, n) + b_res.to(torch.float32).reshape(1, n, n)
    m_res = _sinkhorn_knopp_ref(tilde_res, int(sinkhorn_iters), float(sinkhorn_eps))

    if gates_out_opt is not None and gates_out_opt.numel() > 0:
        gates_cat = torch.cat((g_pre, g_post, m_res.reshape(m, n * n)), dim=-1)
        gates_out_opt.copy_(gates_cat)

    return _branch_update_and_epilogue_ref(
        h_f32, sub_f32, g_pre, g_post, m_res,
        norm_weight, signs_in, orig_dtype, eps, weight_offset,
        padded_in, subspace_dim, combine_after_update,
        h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt,
    )


def inkling_recurrence_nofma_ref(
    f_f32: torch.Tensor,
    g_f32: torch.Tensor,
    x_f32: torch.Tensor,
    m_f32: torch.Tensor,
) -> torch.Tensor:
    """Strict IEEE-754 non-FMA FP32 recurrence: (1 - tanh(f)) * x + tanh(g) * m."""
    tf = torch.tanh(f_f32.to(torch.float32))
    tg = torch.tanh(g_f32.to(torch.float32))
    one_minus_tf = torch.sub(torch.ones_like(tf), tf)
    term_x = torch.mul(one_minus_tf, x_f32.to(torch.float32))
    term_m = torch.mul(tg, m_f32.to(torch.float32))
    return torch.add(term_x, term_m)


def inkling_block_attn_res_ref(
    depth_hist: torch.Tensor,
    q_proj: torch.Tensor,
    key_norm_weight: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    attn_scale: float = 1.0,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    h_res_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    attn_weights_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32/BF16 reference for Inkling 6-layer Block Attention Residual."""
    orig_dtype = depth_hist.dtype
    hist_f32 = depth_hist.to(torch.float32)
    q_f32 = q_proj.to(torch.float32)

    inv_rms_k = torch.rsqrt(hist_f32.square().mean(dim=-1, keepdim=True) + float(eps))
    if key_norm_weight is not None and key_norm_weight.numel() > 0:
        kw = key_norm_weight.to(torch.float32) + float(weight_offset)
        keys = hist_f32 * kw
    else:
        keys = hist_f32
    dots = torch.einsum("mkd,d->mk", keys, q_f32)
    logits = float(attn_scale) * (dots * inv_rms_k.squeeze(-1))
    attn_w = torch.softmax(logits, dim=-1)

    if attn_weights_out_opt is not None and attn_weights_out_opt.numel() > 0:
        attn_weights_out_opt.copy_(attn_w)

    h_res_f32 = torch.einsum("mk,mkd->md", attn_w, hist_f32)
    h_res = _write_or_return(h_res_f32.to(orig_dtype).contiguous(), h_res_out_opt)

    if out_norm_weight is not None and out_norm_weight.numel() > 0:
        inv_rms_out = torch.rsqrt(h_res_f32.square().mean(dim=-1, keepdim=True) + float(eps))
        ow = out_norm_weight.to(torch.float32) + float(weight_offset)
        x_norm_f32 = h_res_f32 * inv_rms_out * ow
    else:
        x_norm_f32 = h_res_f32

    x_norm = _write_or_return(x_norm_f32.to(orig_dtype).contiguous(), x_norm_out_opt)

    if signs_in is not None and signs_in.numel() > 0:
        x_i8_val, x_sc_val = _fwht_quantize_i8_ref(x_norm_f32, signs_in, padded_in, subspace_dim)
        x_i8 = _write_or_return(x_i8_val, x_i8_out_opt)
        x_sc = _write_or_return(x_sc_val, x_scales_out_opt)
    else:
        x_i8, x_sc = _empty_fwht_outputs(depth_hist.device)
    return h_res, x_norm, x_i8, x_sc


def inkling_ctrl_ref(
    x_in: torch.Tensor | None,
    m_in: torch.Tensor,
    w_f_down: torch.Tensor,
    w_f_up: torch.Tensor,
    w_g_down: torch.Tensor,
    w_g_up: torch.Tensor,
    b_f_down: torch.Tensor | None = None,
    b_f_up: torch.Tensor | None = None,
    b_g_down: torch.Tensor | None = None,
    b_g_up: torch.Tensor | None = None,
    depth_hist: torch.Tensor | None = None,
    q_proj: torch.Tensor | None = None,
    key_norm_weight: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    attn_scale: float = 1.0,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    y_ctrl_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch strict non-FMA FP32 reference for Inkling rank-64 controllers."""
    has_hist = depth_hist is not None and depth_hist.numel() > 0
    if has_hist:
        if q_proj is None:
            raise ValueError("q_proj is required when depth_hist is provided")
        orig_dtype = depth_hist.dtype
        h_res_f32 = inkling_block_attn_res_ref(
            depth_hist.to(torch.float32),
            q_proj.to(torch.float32),
            key_norm_weight=key_norm_weight,
            out_norm_weight=None,
            signs_in=None,
            attn_scale=attn_scale,
            eps=eps,
            weight_offset=weight_offset,
        )[0]
        x_f32 = h_res_f32
    else:
        if x_in is None:
            raise ValueError("either x_in or depth_hist must be provided")
        orig_dtype = x_in.dtype
        x_f32 = x_in.to(torch.float32)

    m_batch, d = x_f32.shape
    num_ctrls, rank_r, d_in = w_f_down.shape
    m_f32 = m_in.to(torch.float32)
    if m_f32.ndim == 2:
        m_exp = m_f32.unsqueeze(1).expand(m_batch, num_ctrls, d)
    else:
        m_exp = m_f32
    x_exp = x_f32.unsqueeze(1).expand(m_batch, num_ctrls, d)

    if d_in == 2 * d:
        inp = torch.cat((x_exp, m_exp), dim=-1)
    else:
        inp = x_exp

    wfd = w_f_down.to(torch.float32)
    wfu = w_f_up.to(torch.float32)
    wgd = w_g_down.to(torch.float32)
    wgu = w_g_up.to(torch.float32)

    # Strict non-FMA FP32 low-rank projections and gated recurrence
    u_f = torch.einsum("mcj,crj->mcr", inp, wfd)
    u_g = torch.einsum("mcj,crj->mcr", inp, wgd)
    if b_f_down is not None and b_f_down.numel() > 0:
        u_f = torch.add(u_f, b_f_down.to(torch.float32).reshape(1, num_ctrls, rank_r))
    if b_g_down is not None and b_g_down.numel() > 0:
        u_g = torch.add(u_g, b_g_down.to(torch.float32).reshape(1, num_ctrls, rank_r))

    f_val = torch.einsum("mcr,crd->mcd", u_f, wfu)
    g_val = torch.einsum("mcr,crd->mcd", u_g, wgu)
    if b_f_up is not None and b_f_up.numel() > 0:
        f_val = torch.add(f_val, b_f_up.to(torch.float32).reshape(1, num_ctrls, d))
    if b_g_up is not None and b_g_up.numel() > 0:
        g_val = torch.add(g_val, b_g_up.to(torch.float32).reshape(1, num_ctrls, d))

    y_f32 = inkling_recurrence_nofma_ref(f_val, g_val, x_exp, m_exp)
    y_ctrl = _write_or_return(y_f32.to(orig_dtype).contiguous(), y_ctrl_out_opt)

    if out_norm_weight is not None and out_norm_weight.numel() > 0:
        inv_rms_out = torch.rsqrt(y_f32.square().mean(dim=-1, keepdim=True) + float(eps))
        ow = out_norm_weight.to(torch.float32) + float(weight_offset)
        if ow.ndim == 2:
            ow = ow.unsqueeze(0)
        x_norm_f32 = y_f32 * inv_rms_out * ow
    else:
        x_norm_f32 = y_f32
    x_norm = _write_or_return(x_norm_f32.to(orig_dtype).contiguous(), x_norm_out_opt)

    if signs_in is not None and signs_in.numel() > 0:
        s_in = signs_in.unsqueeze(0) if signs_in.ndim == 2 else signs_in
        x_i8_val, x_sc_val = _fwht_quantize_i8_ref(x_norm_f32, s_in, padded_in, subspace_dim)
        x_i8 = _write_or_return(x_i8_val, x_i8_out_opt)
        x_sc = _write_or_return(x_sc_val, x_scales_out_opt)
    else:
        x_i8, x_sc = _empty_fwht_outputs(m_in.device)
    return y_ctrl, x_norm, x_i8, x_sc


# ---------------------------------------------------------------------------
# torch.library.custom_op registrations (FakeTensor / torch.compile support)
# ---------------------------------------------------------------------------


@torch.library.custom_op("mate::hyper_gr4", mutates_args=())
def _op_hyper_gr4(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    padded_in: int,
    subspace_dim: int,
    gate_act: int,
    combine_after_update: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _can_use_cuda_ext(h_state, "mate_cuda_hyper_gr4"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_hyper_gr4(
            h_state, sublayer_out, w_down, w_up, b_pre, b_post, b_res,
            alpha_scales, norm_weight, signs_in,
            float(eps), float(weight_offset), int(padded_in), int(subspace_dim),
            int(gate_act), bool(combine_after_update),
        )
        return res[0], res[1], res[2], res[3]
    return hyper_gr4_ref(
        h_state, sublayer_out, w_down, w_up, b_pre, b_post, b_res,
        alpha_scales, norm_weight, signs_in,
        eps=eps, weight_offset=weight_offset, padded_in=padded_in,
        subspace_dim=subspace_dim, gate_act=gate_act,
        combine_after_update=combine_after_update,
    )


@_op_hyper_gr4.register_fake
def _fake_hyper_gr4(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    padded_in: int,
    subspace_dim: int,
    gate_act: int,
    combine_after_update: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n, d = h_state.shape
    h_out = torch.empty((m, n, d), dtype=h_state.dtype, device=h_state.device)
    x_norm = torch.empty((m, d), dtype=h_state.dtype, device=h_state.device)
    if signs_in is not None:
        pad = int(padded_in) if int(padded_in) > 0 else int(signs_in.shape[-1])
        x_i8 = torch.empty((m, pad), dtype=torch.int8, device=h_state.device)
        x_sc = torch.empty((m, pad // int(subspace_dim)), dtype=torch.float32, device=h_state.device)
    else:
        x_i8, x_sc = _empty_fwht_outputs(h_state.device)
    return h_out, x_norm, x_i8, x_sc


@torch.library.custom_op("mate::hyper_mega_mhc", mutates_args=())
def _op_hyper_mega_mhc(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    phi_all: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    phi_rms_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    padded_in: int,
    subspace_dim: int,
    combine_after_update: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _can_use_cuda_ext(h_state, "mate_cuda_hyper_mega_mhc"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_hyper_mega_mhc(
            h_state, sublayer_out, phi_all, b_pre, b_post, b_res,
            alpha_scales, phi_rms_weight, norm_weight, signs_in,
            float(eps), float(weight_offset), int(sinkhorn_iters), float(sinkhorn_eps),
            int(padded_in), int(subspace_dim), bool(combine_after_update),
        )
        return res[0], res[1], res[2], res[3]
    return hyper_mega_mhc_ref(
        h_state, sublayer_out, phi_all, b_pre, b_post, b_res,
        alpha_scales, phi_rms_weight, norm_weight, signs_in,
        eps=eps, weight_offset=weight_offset, sinkhorn_iters=sinkhorn_iters,
        sinkhorn_eps=sinkhorn_eps, padded_in=padded_in, subspace_dim=subspace_dim,
        combine_after_update=combine_after_update,
    )


@_op_hyper_mega_mhc.register_fake
def _fake_hyper_mega_mhc(
    h_state: torch.Tensor,
    sublayer_out: torch.Tensor | None,
    phi_all: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    phi_rms_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    padded_in: int,
    subspace_dim: int,
    combine_after_update: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n, d = h_state.shape
    h_out = torch.empty((m, n, d), dtype=h_state.dtype, device=h_state.device)
    x_norm = torch.empty((m, d), dtype=h_state.dtype, device=h_state.device)
    if signs_in is not None:
        pad = int(padded_in) if int(padded_in) > 0 else int(signs_in.shape[-1])
        x_i8 = torch.empty((m, pad), dtype=torch.int8, device=h_state.device)
        x_sc = torch.empty((m, pad // int(subspace_dim)), dtype=torch.float32, device=h_state.device)
    else:
        x_i8, x_sc = _empty_fwht_outputs(h_state.device)
    return h_out, x_norm, x_i8, x_sc


# ---------------------------------------------------------------------------
# Public dispatch wrappers
# ---------------------------------------------------------------------------


def hyper_gr4(
    h_state: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    sublayer_out: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    gate_act: int = 2,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch 4-branch Gated Residual (Qwen3.8-Flash-Next, rank r=320)."""
    orig_shape = h_state.shape
    n, d = orig_shape[-2], orig_shape[-1]
    batch_prefix = orig_shape[:-2]
    m_flat = 1
    for dim in batch_prefix:
        m_flat *= dim
    h_3d = h_state if h_state.ndim == 3 else h_state.reshape(m_flat, n, d)
    sub_2d = None
    if sublayer_out is not None and sublayer_out.numel() > 0:
        sub_2d = sublayer_out if sublayer_out.ndim == 2 else sublayer_out.reshape(m_flat, d)

    has_prealloc = any(
        t is not None for t in (h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, gates_out_opt)
    )
    if _can_use_cuda_ext(h_3d, "mate_cuda_hyper_gr4"):
        if _use_direct_ext() or has_prealloc:
            ext = get_cuda_ext()
            res = ext.mate_cuda_hyper_gr4(
                h_3d, sub_2d, w_down, w_up, b_pre, b_post, b_res,
                alpha_scales, norm_weight, signs_in,
                float(eps), float(weight_offset), int(padded_in), int(subspace_dim),
                int(gate_act), bool(combine_after_update),
                h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, gates_out_opt,
            )
            h_out, x_norm, x_i8, x_sc = res[0], res[1], res[2], res[3]
        else:
            h_out, x_norm, x_i8, x_sc = torch.ops.mate.hyper_gr4(
                h_3d, sub_2d, w_down, w_up, b_pre, b_post, b_res,
                alpha_scales, norm_weight, signs_in,
                float(eps), float(weight_offset), int(padded_in), int(subspace_dim),
                int(gate_act), bool(combine_after_update),
            )
    else:
        h_out, x_norm, x_i8, x_sc = hyper_gr4_ref(
            h_3d, sub_2d, w_down, w_up, b_pre, b_post, b_res,
            alpha_scales, norm_weight, signs_in,
            eps=eps, weight_offset=weight_offset, padded_in=padded_in,
            subspace_dim=subspace_dim, gate_act=gate_act,
            combine_after_update=combine_after_update,
            h_state_out_opt=h_state_out_opt, x_norm_out_opt=x_norm_out_opt,
            x_i8_out_opt=x_i8_out_opt, x_scales_out_opt=x_scales_out_opt,
            gates_out_opt=gates_out_opt,
        )

    if h_state.ndim == 3:
        return h_out, x_norm, x_i8, x_sc
    h_out = h_out.reshape(*batch_prefix, n, d)
    x_norm = x_norm.reshape(*batch_prefix, d)
    if x_i8.numel() > 0:
        x_i8 = x_i8.reshape(*batch_prefix, x_i8.shape[-1])
        x_sc = x_sc.reshape(*batch_prefix, x_sc.shape[-1])
    return h_out, x_norm, x_i8, x_sc


def hyper_ihc4(
    h_state: torch.Tensor,
    phi_width: torch.Tensor,
    phi_pre: torch.Tensor,
    phi_post: torch.Tensor,
    b_width: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    sublayer_out: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-6,
    convex_pre: bool = True,
    padded_in: int = 0,
    subspace_dim: int = 128,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch 4-branch implicit Hyper-Connections (Hy4-Flash)."""
    orig_shape = h_state.shape
    n, d = orig_shape[-2], orig_shape[-1]
    batch_prefix = orig_shape[:-2]
    m_flat = 1
    for dim in batch_prefix:
        m_flat *= dim
    h_3d = h_state if h_state.ndim == 3 else h_state.reshape(m_flat, n, d)
    sub_2d = None
    if sublayer_out is not None and sublayer_out.numel() > 0:
        sub_2d = sublayer_out if sublayer_out.ndim == 2 else sublayer_out.reshape(m_flat, d)

    if _can_use_cuda_ext(h_3d, "mate_cuda_hyper_ihc4"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_hyper_ihc4(
            h_3d, sub_2d, phi_width, phi_pre, phi_post, b_width, b_pre, b_post,
            alpha_scales, norm_weight, signs_in,
            float(eps), float(weight_offset), int(sinkhorn_iters), float(sinkhorn_eps),
            bool(convex_pre), int(padded_in), int(subspace_dim), bool(combine_after_update),
            h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, gates_out_opt,
        )
        h_out, x_norm, x_i8, x_sc = res[0], res[1], res[2], res[3]
    else:
        h_out, x_norm, x_i8, x_sc = hyper_ihc4_ref(
            h_3d, sub_2d, phi_width, phi_pre, phi_post, b_width, b_pre, b_post,
            alpha_scales, norm_weight, signs_in,
            eps=eps, weight_offset=weight_offset, sinkhorn_iters=sinkhorn_iters,
            sinkhorn_eps=sinkhorn_eps, convex_pre=convex_pre, padded_in=padded_in,
            subspace_dim=subspace_dim, combine_after_update=combine_after_update,
            h_state_out_opt=h_state_out_opt, x_norm_out_opt=x_norm_out_opt,
            x_i8_out_opt=x_i8_out_opt, x_scales_out_opt=x_scales_out_opt,
            gates_out_opt=gates_out_opt,
        )

    if h_state.ndim == 3:
        return h_out, x_norm, x_i8, x_sc
    h_out = h_out.reshape(*batch_prefix, n, d)
    x_norm = x_norm.reshape(*batch_prefix, d)
    if x_i8.numel() > 0:
        x_i8 = x_i8.reshape(*batch_prefix, x_i8.shape[-1])
        x_sc = x_sc.reshape(*batch_prefix, x_sc.shape[-1])
    return h_out, x_norm, x_i8, x_sc


def hyper_mega_mhc(
    h_state: torch.Tensor,
    phi_all: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    alpha_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    sublayer_out: torch.Tensor | None = None,
    phi_rms_weight: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-6,
    padded_in: int = 0,
    subspace_dim: int = 128,
    combine_after_update: bool = True,
    h_state_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    gates_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch DeepSeek-V4.1 Mega-mHC (doubly-stochastic Sinkhorn n x n)."""
    orig_shape = h_state.shape
    n, d = orig_shape[-2], orig_shape[-1]
    batch_prefix = orig_shape[:-2]
    m_flat = 1
    for dim in batch_prefix:
        m_flat *= dim
    h_3d = h_state if h_state.ndim == 3 else h_state.reshape(m_flat, n, d)
    sub_2d = None
    if sublayer_out is not None and sublayer_out.numel() > 0:
        sub_2d = sublayer_out if sublayer_out.ndim == 2 else sublayer_out.reshape(m_flat, d)

    has_prealloc = any(
        t is not None for t in (h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, gates_out_opt)
    )
    if _can_use_cuda_ext(h_3d, "mate_cuda_hyper_mega_mhc"):
        if _use_direct_ext() or has_prealloc:
            ext = get_cuda_ext()
            res = ext.mate_cuda_hyper_mega_mhc(
                h_3d, sub_2d, phi_all, b_pre, b_post, b_res,
                alpha_scales, phi_rms_weight, norm_weight, signs_in,
                float(eps), float(weight_offset), int(sinkhorn_iters), float(sinkhorn_eps),
                int(padded_in), int(subspace_dim), bool(combine_after_update),
                h_state_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, gates_out_opt,
            )
            h_out, x_norm, x_i8, x_sc = res[0], res[1], res[2], res[3]
        else:
            h_out, x_norm, x_i8, x_sc = torch.ops.mate.hyper_mega_mhc(
                h_3d, sub_2d, phi_all, b_pre, b_post, b_res,
                alpha_scales, phi_rms_weight, norm_weight, signs_in,
                float(eps), float(weight_offset), int(sinkhorn_iters), float(sinkhorn_eps),
                int(padded_in), int(subspace_dim), bool(combine_after_update),
            )
    else:
        h_out, x_norm, x_i8, x_sc = hyper_mega_mhc_ref(
            h_3d, sub_2d, phi_all, b_pre, b_post, b_res,
            alpha_scales, phi_rms_weight, norm_weight, signs_in,
            eps=eps, weight_offset=weight_offset, sinkhorn_iters=sinkhorn_iters,
            sinkhorn_eps=sinkhorn_eps, padded_in=padded_in, subspace_dim=subspace_dim,
            combine_after_update=combine_after_update,
            h_state_out_opt=h_state_out_opt, x_norm_out_opt=x_norm_out_opt,
            x_i8_out_opt=x_i8_out_opt, x_scales_out_opt=x_scales_out_opt,
            gates_out_opt=gates_out_opt,
        )

    if h_state.ndim == 3:
        return h_out, x_norm, x_i8, x_sc
    h_out = h_out.reshape(*batch_prefix, n, d)
    x_norm = x_norm.reshape(*batch_prefix, d)
    if x_i8.numel() > 0:
        x_i8 = x_i8.reshape(*batch_prefix, x_i8.shape[-1])
        x_sc = x_sc.reshape(*batch_prefix, x_sc.shape[-1])
    return h_out, x_norm, x_i8, x_sc


def inkling_block_attn_res(
    depth_hist: torch.Tensor,
    q_proj: torch.Tensor,
    key_norm_weight: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    attn_scale: float = 1.0,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    h_res_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
    attn_weights_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Inkling-2-Mini 6-layer Block Attention Residual over depth history."""
    orig_shape = depth_hist.shape
    k_hist, d = orig_shape[-2], orig_shape[-1]
    batch_prefix = orig_shape[:-2]
    m_flat = 1
    for dim in batch_prefix:
        m_flat *= dim
    hist_3d = depth_hist if depth_hist.ndim == 3 else depth_hist.reshape(m_flat, k_hist, d)

    if _can_use_cuda_ext(hist_3d, "mate_cuda_inkling_block_attn_res"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_inkling_block_attn_res(
            hist_3d, q_proj, key_norm_weight, out_norm_weight, signs_in,
            float(attn_scale), float(eps), float(weight_offset),
            int(padded_in), int(subspace_dim),
            h_res_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt, attn_weights_out_opt,
        )
        h_res, x_norm, x_i8, x_sc = res[0], res[1], res[2], res[3]
    else:
        h_res, x_norm, x_i8, x_sc = inkling_block_attn_res_ref(
            hist_3d, q_proj, key_norm_weight, out_norm_weight, signs_in,
            attn_scale=attn_scale, eps=eps, weight_offset=weight_offset,
            padded_in=padded_in, subspace_dim=subspace_dim,
            h_res_out_opt=h_res_out_opt, x_norm_out_opt=x_norm_out_opt,
            x_i8_out_opt=x_i8_out_opt, x_scales_out_opt=x_scales_out_opt,
            attn_weights_out_opt=attn_weights_out_opt,
        )

    if depth_hist.ndim == 3:
        return h_res, x_norm, x_i8, x_sc
    h_res = h_res.reshape(*batch_prefix, d)
    x_norm = x_norm.reshape(*batch_prefix, d)
    if x_i8.numel() > 0:
        x_i8 = x_i8.reshape(*batch_prefix, x_i8.shape[-1])
        x_sc = x_sc.reshape(*batch_prefix, x_sc.shape[-1])
    return h_res, x_norm, x_i8, x_sc


def inkling_ctrl(
    m_in: torch.Tensor,
    w_f_down: torch.Tensor,
    w_f_up: torch.Tensor,
    w_g_down: torch.Tensor,
    w_g_up: torch.Tensor,
    x_in: torch.Tensor | None = None,
    b_f_down: torch.Tensor | None = None,
    b_f_up: torch.Tensor | None = None,
    b_g_down: torch.Tensor | None = None,
    b_g_up: torch.Tensor | None = None,
    depth_hist: torch.Tensor | None = None,
    q_proj: torch.Tensor | None = None,
    key_norm_weight: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    attn_scale: float = 1.0,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    padded_in: int = 0,
    subspace_dim: int = 128,
    y_ctrl_out_opt: torch.Tensor | None = None,
    x_norm_out_opt: torch.Tensor | None = None,
    x_i8_out_opt: torch.Tensor | None = None,
    x_scales_out_opt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Inkling-2-Mini 4x rank-64 strict non-FMA FP32 cross-pass controllers."""
    if _can_use_cuda_ext(m_in, "mate_cuda_inkling_ctrl"):
        ext = get_cuda_ext()
        res = ext.mate_cuda_inkling_ctrl(
            x_in, m_in, w_f_down, w_f_up, w_g_down, w_g_up,
            b_f_down, b_f_up, b_g_down, b_g_up,
            depth_hist, q_proj, key_norm_weight, out_norm_weight, signs_in,
            float(attn_scale), float(eps), float(weight_offset),
            int(padded_in), int(subspace_dim),
            y_ctrl_out_opt, x_norm_out_opt, x_i8_out_opt, x_scales_out_opt,
        )
        return res[0], res[1], res[2], res[3]
    return inkling_ctrl_ref(
        x_in, m_in, w_f_down, w_f_up, w_g_down, w_g_up,
        b_f_down=b_f_down, b_f_up=b_f_up, b_g_down=b_g_down, b_g_up=b_g_up,
        depth_hist=depth_hist, q_proj=q_proj, key_norm_weight=key_norm_weight,
        out_norm_weight=out_norm_weight, signs_in=signs_in,
        attn_scale=attn_scale, eps=eps, weight_offset=weight_offset,
        padded_in=padded_in, subspace_dim=subspace_dim,
        y_ctrl_out_opt=y_ctrl_out_opt, x_norm_out_opt=x_norm_out_opt,
        x_i8_out_opt=x_i8_out_opt, x_scales_out_opt=x_scales_out_opt,
    )


def hyper_res_forward(
    mode: int,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified mode dispatcher across HYPER_GR4, HYPER_IHC4, HYPER_MEGA_MHC, HYPER_INKLING_CTRL."""
    mode_i = int(mode)
    if mode_i == HYPER_GR4:
        return hyper_gr4(**kwargs)
    if mode_i == HYPER_IHC4:
        return hyper_ihc4(**kwargs)
    if mode_i == HYPER_MEGA_MHC:
        return hyper_mega_mhc(**kwargs)
    if mode_i == HYPER_INKLING_CTRL:
        if "w_f_down" in kwargs and kwargs["w_f_down"] is not None:
            return inkling_ctrl(**kwargs)
        return inkling_block_attn_res(**kwargs)
    raise ValueError(f"unsupported hyper_res mode={mode}; expected 0..3")


mate_cuda_hyper_gr4 = hyper_gr4
mate_cuda_hyper_ihc4 = hyper_ihc4
mate_cuda_hyper_mega_mhc = hyper_mega_mhc
mate_cuda_inkling_block_attn_res = inkling_block_attn_res
mate_cuda_inkling_ctrl = inkling_ctrl

__all__ = [
    "HYPER_GR4",
    "HYPER_IHC4",
    "HYPER_INKLING_CTRL",
    "HYPER_MEGA_MHC",
    "_fake_hyper_gr4",
    "_fake_hyper_mega_mhc",
    "_op_hyper_gr4",
    "_op_hyper_mega_mhc",
    "has_hyper_res_ops",
    "hyper_gr4",
    "hyper_gr4_ref",
    "hyper_ihc4",
    "hyper_ihc4_ref",
    "hyper_mega_mhc",
    "hyper_mega_mhc_ref",
    "hyper_res_forward",
    "inkling_block_attn_res",
    "inkling_block_attn_res_ref",
    "inkling_ctrl",
    "inkling_ctrl_ref",
    "inkling_recurrence_nofma_ref",
    "mate_cuda_hyper_gr4",
    "mate_cuda_hyper_ihc4",
    "mate_cuda_hyper_mega_mhc",
    "mate_cuda_inkling_block_attn_res",
    "mate_cuda_inkling_ctrl",
]
