"""Pure-CPU Mojo MoE, GDN, QSA, and Inkling decode kernel and runner verification."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mate.cpu_runner import (
    HRQ_ACT_GELU,
    HRQ_ACT_SILU,
    HRQ_ACT_SITU,
    HRQ_ACT_SITU_TANH,
    InklingCpuDecodeRunner,
    MoEHybridCpuDecodeRunner,
    _configure_frontier_lib,
    _np_bf16_u16_to_f32,
    _np_f32_to_bf16_u16,
    _zero_gil_suffix_propose,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MOJO_BIN = REPO_ROOT / ".venv" / "bin" / "mojo"
MOJO_DIR = REPO_ROOT / "mojo"


def _ptr(arr: np.ndarray | None) -> int:
    if arr is None:
        return 0
    return int(arr.ctypes.data)


# ---------------------------------------------------------------------------
# Temporary Mojo C-ABI Shared Library Fixture (Zero changes to mojo/abi.mojo)
# ---------------------------------------------------------------------------

_WRAPPER_MOJO = """
from std.memory import Pointer
from cpu_decode import (
    cpu_inkling_dyn_conv4_impl,
    cpu_inkling_attn_m_impl,
    cpu_inkling_loop_ctrl_impl,
    cpu_gdn_step_m_impl,
    cpu_moe_route_and_ffn_m_impl,
    cpu_forward_frontier_layers_m_impl,
)


@export("mate_cpu_inkling_dyn_conv4", ABI="C")
def mate_cpu_inkling_dyn_conv4(
    x_in: Pointer[Float32, ImmutAnyOrigin],
    ring_buf: Pointer[Float32, MutAnyOrigin],
    taps: Pointer[Float32, ImmutAnyOrigin],
    ring_pos: Pointer[Int64, MutAnyOrigin],
    residual_addr: Int,
    bias_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    n_heads_i32: Int32,
    head_dim_i32: Int32,
    tap_mode_i32: Int32,
    update_ring_i32: Int32,
    advance_ring_pos_i32: Int32,
) -> Int32:
    return cpu_inkling_dyn_conv4_impl(
        x_in, ring_buf, taps, ring_pos, residual_addr, bias_addr, out_f32,
        m_tokens_i32, n_heads_i32, head_dim_i32, tap_mode_i32,
        update_ring_i32, advance_ring_pos_i32,
    )


@export("mate_cpu_inkling_attn_m", ABI="C")
def mate_cpu_inkling_attn_m(
    q_in: Pointer[Float32, ImmutAnyOrigin],
    k_cache_addr: Int,
    k_scales_addr: Int,
    v_cache_addr: Int,
    v_scales_addr: Int,
    q_rel_addr: Int,
    rel_table_addr: Int,
    sink_logit_addr: Int,
    attn_gate_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    h_q_i32: Int32,
    h_kv_i32: Int32,
    head_dim_i32: Int32,
    d_rel_i32: Int32,
    pos_start_i32: Int32,
    max_seq_i32: Int32,
    sliding_window_i32: Int32,
    rel_extent_i32: Int32,
    rel_heads_i32: Int32,
    kv_mode_i32: Int32,
    attn_scale: Float32,
    rel_scale: Float32,
    qk_l2_clip: Float32,
    rel_l2_clip: Float32,
    v_norm_eps: Float32,
    log_scale_n_floor_i32: Int32,
    log_scale_alpha: Float32,
    n_threads_i32: Int32,
) -> Int32:
    return cpu_inkling_attn_m_impl(
        q_in, k_cache_addr, k_scales_addr, v_cache_addr, v_scales_addr,
        q_rel_addr, rel_table_addr, sink_logit_addr, attn_gate_addr, out_f32,
        m_tokens_i32, h_q_i32, h_kv_i32, head_dim_i32, d_rel_i32,
        pos_start_i32, max_seq_i32, sliding_window_i32, rel_extent_i32,
        rel_heads_i32, kv_mode_i32, attn_scale, rel_scale, qk_l2_clip,
        rel_l2_clip, v_norm_eps, log_scale_n_floor_i32, log_scale_alpha,
        n_threads_i32,
    )


@export("mate_cpu_inkling_loop_ctrl", ABI="C")
def mate_cpu_inkling_loop_ctrl(
    x_in_addr: Int,
    depth_hist_addr: Int,
    q_proj_addr: Int,
    key_norm_w_addr: Int,
    m_in_addr: Int,
    w_f_down_addr: Int,
    w_f_up_addr: Int,
    w_g_down_addr: Int,
    w_g_up_addr: Int,
    b_f_down_addr: Int,
    b_f_up_addr: Int,
    b_g_down_addr: Int,
    b_g_up_addr: Int,
    out_norm_w_addr: Int,
    x_eff_out_addr: Int,
    y_ctrl_out_addr: Int,
    y_norm_out_addr: Int,
    m_tokens_i32: Int32,
    k_hist_i32: Int32,
    n_ctrl_i32: Int32,
    rank_r_i32: Int32,
    hidden_dim_i32: Int32,
    concat_xm_i32: Int32,
    attn_scale: Float32,
    rms_eps: Float32,
) -> Int32:
    return cpu_inkling_loop_ctrl_impl(
        x_in_addr, depth_hist_addr, q_proj_addr, key_norm_w_addr, m_in_addr,
        w_f_down_addr, w_f_up_addr, w_g_down_addr, w_g_up_addr,
        b_f_down_addr, b_f_up_addr, b_g_down_addr, b_g_up_addr,
        out_norm_w_addr, x_eff_out_addr, y_ctrl_out_addr, y_norm_out_addr,
        m_tokens_i32, k_hist_i32, n_ctrl_i32, rank_r_i32, hidden_dim_i32,
        concat_xm_i32, attn_scale, rms_eps,
    )


@export("mate_cpu_gdn_step_m", ABI="C")
def mate_cpu_gdn_step_m(
    qkv_in: Pointer[Float32, ImmutAnyOrigin],
    z_in: Pointer[Float32, ImmutAnyOrigin],
    a_in: Pointer[Float32, ImmutAnyOrigin],
    b_in: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    state_addr: Int,
    conv_state_addr: Int,
    conv_w_addr: Int,
    conv_b_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    num_k_heads_i32: Int32,
    num_v_heads_i32: Int32,
    head_k_dim_i32: Int32,
    head_v_dim_i32: Int32,
    conv_kernel_i32: Int32,
    conv_apply_silu_i32: Int32,
    state_is_bf16_i32: Int32,
    update_state_i32: Int32,
    norm_eps: Float32,
    n_threads_i32: Int32,
) -> Int32:
    return cpu_gdn_step_m_impl(
        qkv_in, z_in, a_in, b_in, a_log, dt_bias, norm_w,
        state_addr, conv_state_addr, conv_w_addr, conv_b_addr, out_f32,
        m_tokens_i32, num_k_heads_i32, num_v_heads_i32,
        head_k_dim_i32, head_v_dim_i32, conv_kernel_i32, conv_apply_silu_i32,
        state_is_bf16_i32, update_state_i32, norm_eps, n_threads_i32,
    )


@export("mate_cpu_moe_route_and_ffn_m", ABI="C")
def mate_cpu_moe_route_and_ffn_m(
    x_in: Pointer[Float32, ImmutAnyOrigin],
    router_logits_addr: Int,
    router_w_addr: Int,
    router_bias_addr: Int,
    gate_up_ptrs_addr: Int,
    gate_up_sc_addr: Int,
    down_ptrs_addr: Int,
    down_sc_addr: Int,
    signs_in_addr: Int,
    down_signs_addr: Int,
    shared_gu_ptr_addr: Int,
    shared_gu_sc_addr: Int,
    shared_down_ptr_addr: Int,
    shared_down_sc_addr: Int,
    shared_signs_in_addr: Int,
    shared_down_signs_addr: Int,
    shared_gate_w_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    topk_ids_out_addr: Int,
    topk_w_out_addr: Int,
    m_tokens_i32: Int32,
    hidden_size_i32: Int32,
    inter_size_i32: Int32,
    shared_inter_size_i32: Int32,
    n_experts_i32: Int32,
    top_k_i32: Int32,
    routing_mode_i32: Int32,
    renorm_i32: Int32,
    route_scale: Float32,
    hrq_fmt_i32: Int32,
    act_kind_i32: Int32,
    gate_cap: Float32,
    up_cap: Float32,
    n_threads_i32: Int32,
) -> Int32:
    return cpu_moe_route_and_ffn_m_impl(
        x_in, router_logits_addr, router_w_addr, router_bias_addr,
        gate_up_ptrs_addr, gate_up_sc_addr, down_ptrs_addr, down_sc_addr,
        signs_in_addr, down_signs_addr,
        shared_gu_ptr_addr, shared_gu_sc_addr, shared_down_ptr_addr, shared_down_sc_addr,
        shared_signs_in_addr, shared_down_signs_addr, shared_gate_w_addr,
        out_f32, topk_ids_out_addr, topk_w_out_addr,
        m_tokens_i32, hidden_size_i32, inter_size_i32, shared_inter_size_i32,
        n_experts_i32, top_k_i32, routing_mode_i32, renorm_i32, route_scale,
        hrq_fmt_i32, act_kind_i32, gate_cap, up_cap, n_threads_i32,
    )


@export("mate_cpu_forward_frontier_layers_m", ABI="C")
def mate_cpu_forward_frontier_layers_m(
    x_in_out: Pointer[Float32, MutAnyOrigin],
    token_ids_addr: Int,
    layer_descs: Pointer[Int64, ImmutAnyOrigin],
    layer_f32_params: Pointer[Float32, ImmutAnyOrigin],
    global_cfg: Pointer[Int64, ImmutAnyOrigin],
    global_f32: Pointer[Float32, ImmutAnyOrigin],
    logits_out_addr: Int,
) -> Int32:
    return cpu_forward_frontier_layers_m_impl(
        x_in_out, token_ids_addr, layer_descs, layer_f32_params,
        global_cfg, global_f32, logits_out_addr,
    )
"""


@pytest.fixture(scope="module")
def frontier_mojo_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    from mate._bridge import get_lib

    prod_so = REPO_ROOT / "mate" / "libmate.so"
    if prod_so.exists():
        try:
            prod_lib = get_lib()
            if hasattr(prod_lib, "mate_cpu_forward_frontier_layers_m"):
                ldd = subprocess.run(["ldd", str(prod_so)], capture_output=True, text=True, check=True)
                assert "libmax" not in ldd.stdout.lower(), f"Unexpected libmax dependency:\n{ldd.stdout}"
                _configure_frontier_lib(prod_lib)
                return prod_lib
        except Exception:
            pass

    if not MOJO_BIN.exists():
        pytest.skip("libmate.so frontier symbols unavailable and mojo compiler not installed")

    tmp_dir = tmp_path_factory.mktemp("frontier_mojo_so")
    src_path = tmp_dir / "frontier_test_abi.mojo"
    so_path = tmp_dir / "libfrontier_test.so"
    src_path.write_text(_WRAPPER_MOJO, encoding="ascii")

    res = subprocess.run(
        [
            str(MOJO_BIN),
            "build",
            "--emit",
            "shared-lib",
            "-O3",
            "-I",
            str(MOJO_DIR),
            str(src_path),
            "-o",
            str(so_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Mojo shared-lib compile failed:\n{res.stderr}\n{res.stdout}"
    assert so_path.exists() and so_path.stat().st_size > 0

    ldd = subprocess.run(["ldd", str(so_path)], capture_output=True, text=True, check=True)
    assert "libmax" not in ldd.stdout.lower(), f"Unexpected libmax dependency:\n{ldd.stdout}"

    lib = ctypes.CDLL(str(so_path))
    _configure_frontier_lib(lib)
    return lib


# ---------------------------------------------------------------------------
# Independent PyTorch FP32 Reference Implementations
# ---------------------------------------------------------------------------


def _torch_l2_clip(x: torch.Tensor, clip_val: float) -> torch.Tensor:
    if clip_val <= 0.0:
        return x
    norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-12)
    scale = torch.clamp(clip_val / norm, max=1.0)
    return x * scale


def _torch_rmsnorm(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    y = x * inv
    return y if w is None else y * w


def _torch_inkling_dyn_conv4(
    x: torch.Tensor,
    ring_init: torch.Tensor,
    taps: torch.Tensor,
    pos0: int,
    tap_mode: int,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, h, d = x.shape
    ring = ring_init.clone()
    out = torch.empty_like(x)
    for mt in range(m):
        p = pos0 + mt
        s0 = (p + 1) & 3
        s1 = (p + 2) & 3
        s2 = (p + 3) & 3
        sc = p & 3
        ring[:, sc, :] = x[mt]
        if tap_mode == 0:
            t = taps[mt].unsqueeze(-1)  # [H, 4, 1]
            acc = (
                t[:, 0] * ring[:, s0, :]
                + t[:, 1] * ring[:, s1, :]
                + t[:, 2] * ring[:, s2, :]
                + t[:, 3] * ring[:, sc, :]
            )
        elif tap_mode == 1:
            t = taps.unsqueeze(-1)  # [H, 4, 1]
            acc = (
                t[:, 0] * ring[:, s0, :]
                + t[:, 1] * ring[:, s1, :]
                + t[:, 2] * ring[:, s2, :]
                + t[:, 3] * ring[:, sc, :]
            )
        elif tap_mode == 2:
            acc = (
                taps[:, :, 0] * ring[:, s0, :]
                + taps[:, :, 1] * ring[:, s1, :]
                + taps[:, :, 2] * ring[:, s2, :]
                + taps[:, :, 3] * ring[:, sc, :]
            )
        else:
            tm = taps[mt]
            acc = (
                tm[:, :, 0] * ring[:, s0, :]
                + tm[:, :, 1] * ring[:, s1, :]
                + tm[:, :, 2] * ring[:, s2, :]
                + tm[:, :, 3] * ring[:, sc, :]
            )
        if residual is not None:
            acc = acc + residual[mt]
        if bias is not None:
            acc = acc + bias
        out[mt] = acc
    return out, ring


def _torch_inkling_attn_m(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_rel: torch.Tensor | None,
    rel_table: torch.Tensor | None,
    sink_logit: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    pos_start: int,
    max_seq: int,
    sliding_window: int,
    rel_extent: int,
    attn_scale: float,
    rel_scale: float,
    qk_l2_clip: float,
    rel_l2_clip: float,
    v_norm_eps: float,
    log_scale_n_floor: int,
    log_scale_alpha: float,
) -> torch.Tensor:
    m, h_q, hd = q.shape
    h_kv = k_cache.shape[0]
    gqa = h_q // h_kv
    out = torch.zeros_like(q)
    for mt in range(m):
        tok_pos = pos_start + mt
        seq_len_t = tok_pos + 1
        kv_start = max(0, tok_pos - sliding_window + 1) if sliding_window > 0 else 0
        eff_scale = attn_scale
        if log_scale_n_floor > 0 and log_scale_alpha != 0.0 and seq_len_t > log_scale_n_floor:
            eff_scale = attn_scale * (1.0 + log_scale_alpha * math.log(float(seq_len_t) / float(log_scale_n_floor)))

        slots = [(t % max_seq) for t in range(kv_start, tok_pos + 1)]
        for qh in range(h_q):
            kvh = qh // gqa
            q_vec = _torch_l2_clip(q[mt, qh], qk_l2_clip)
            ks = _torch_l2_clip(k_cache[kvh, slots, :], qk_l2_clip)
            vs = v_cache[kvh, slots, :]
            if v_norm_eps > 0.0:
                vs = _torch_rmsnorm(vs, None, eps=v_norm_eps)
            logits = (ks @ q_vec) * eff_scale
            if q_rel is not None and rel_table is not None:
                qr = _torch_l2_clip(q_rel[mt, qh], rel_l2_clip)
                rh = qh if rel_table.shape[0] == h_q else (kvh if rel_table.shape[0] == h_kv else 0)
                dists = [min(tok_pos - t, rel_extent - 1) for t in range(kv_start, tok_pos + 1)]
                rb = rel_table[rh, dists, :] @ qr
                logits = logits + rb * rel_scale
            if sink_logit is not None:
                sink_val = sink_logit[qh].view(1)
                all_logits = torch.cat([sink_val, logits], dim=0)
                probs = torch.softmax(all_logits, dim=0)
                y = (probs[1:].unsqueeze(-1) * vs).sum(dim=0)
            else:
                probs = torch.softmax(logits, dim=0)
                y = (probs.unsqueeze(-1) * vs).sum(dim=0)
            if attn_gate is not None:
                y = y * torch.sigmoid(attn_gate[mt, qh])
            out[mt, qh] = y
    return out


def _torch_inkling_loop_ctrl(
    x_in: torch.Tensor | None,
    depth_hist: torch.Tensor | None,
    q_proj: torch.Tensor | None,
    key_norm_w: torch.Tensor | None,
    m_in: torch.Tensor | None,
    w_f_down: torch.Tensor | None,
    w_f_up: torch.Tensor | None,
    w_g_down: torch.Tensor | None,
    w_g_up: torch.Tensor | None,
    b_f_down: torch.Tensor | None,
    b_f_up: torch.Tensor | None,
    b_g_down: torch.Tensor | None,
    b_g_up: torch.Tensor | None,
    out_norm_w: torch.Tensor | None,
    concat_xm: bool,
    attn_scale: float,
    rms_eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if depth_hist is not None and q_proj is not None:
        k_norm = _torch_rmsnorm(depth_hist, key_norm_w, eps=rms_eps)
        scores = torch.einsum("mkd,d->mk", k_norm, q_proj) * attn_scale
        w = torch.softmax(scores, dim=-1)
        x_eff = torch.einsum("mk,mkd->md", w, depth_hist)
    else:
        assert x_in is not None
        x_eff = x_in.clone()

    y_ctrl = None
    y_norm = None
    if m_in is not None and w_f_down is not None:
        m_tok, n_ctrl, d = m_in.shape
        y_list = []
        for c in range(n_ctrl):
            mc = m_in[:, c, :]
            inp = torch.cat([x_eff, mc], dim=-1) if concat_xm else x_eff
            hf = inp @ w_f_down[c].T
            if b_f_down is not None:
                hf = hf + b_f_down[c]
            f = hf @ w_f_up[c]
            if b_f_up is not None:
                f = f + b_f_up[c]
            hg = inp @ w_g_down[c].T
            if b_g_down is not None:
                hg = hg + b_g_down[c]
            g = hg @ w_g_up[c]
            if b_g_up is not None:
                g = g + b_g_up[c]
            y_c = (1.0 - torch.tanh(f)) * x_eff + torch.tanh(g) * mc
            y_list.append(y_c)
        y_ctrl = torch.stack(y_list, dim=1)
        if out_norm_w is not None:
            y_norm = _torch_rmsnorm(y_ctrl, out_norm_w, eps=rms_eps)
    return x_eff, y_ctrl, y_norm


def _torch_gdn_step_m(
    qkv_in: torch.Tensor,
    z_in: torch.Tensor,
    a_in: torch.Tensor,
    b_in: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state_init: torch.Tensor,
    num_k: int,
    num_v: int,
    dk: int,
    dv: int,
    conv_state_init: torch.Tensor | None,
    conv_w: torch.Tensor | None,
    conv_b: torch.Tensor | None,
    conv_apply_silu: bool,
    state_is_bf16: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m = qkv_in.shape[0]
    key_dim = num_k * dk
    v_per_k = num_v // num_k
    state = state_init.clone()
    conv_state = conv_state_init.clone() if conv_state_init is not None else None
    out = torch.empty((m, num_v * dv), dtype=torch.float32)

    for mt in range(m):
        qkv_t = qkv_in[mt].clone()
        if conv_state is not None and conv_w is not None:
            k_sz = conv_w.shape[1]
            hist = torch.cat([conv_state, qkv_t.unsqueeze(1)], dim=1)
            y_c = (hist * conv_w).sum(dim=1)
            if conv_b is not None:
                y_c = y_c + conv_b
            if conv_apply_silu:
                y_c = F.silu(y_c)
            if k_sz > 1:
                conv_state = hist[:, 1:].clone()
            qkv_t = y_c

        q = qkv_t[:key_dim].view(num_k, dk)
        k = qkv_t[key_dim : 2 * key_dim].view(num_k, dk)
        v = qkv_t[2 * key_dim :].view(num_v, dv)
        z = z_in[mt].view(num_v, dv)

        for hv in range(num_v):
            hk = hv // v_per_k
            qh = q[hk]
            kh = k[hk]
            qh = qh * torch.rsqrt((qh * qh).sum() + 1e-6) * (dk ** -0.5)
            kh = kh * torch.rsqrt((kh * kh).sum() + 1e-6)
            decay = torch.exp(-torch.exp(a_log[hv]) * F.softplus(a_in[mt, hv] + dt_bias[hv]))
            beta = torch.sigmoid(b_in[mt, hv])
            s_cur = state[hv]
            if state_is_bf16:
                s_cur = s_cur.to(torch.bfloat16).to(torch.float32)
            s_dec = s_cur * decay
            kv_mem = s_dec.T @ kh
            delta = (v[hv] - kv_mem) * beta
            s_new = s_dec + torch.outer(kh, delta)
            if state_is_bf16:
                s_new = s_new.to(torch.bfloat16).to(torch.float32)
            o_h = s_new.T @ qh
            state[hv] = s_new
            o_norm = _torch_rmsnorm(o_h, norm_w, eps=norm_eps) * F.silu(z[hv])
            out[mt, hv * dv : (hv + 1) * dv] = o_norm
    return out, state, conv_state


def _torch_moe_route_and_ffn_m(
    x: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: torch.Tensor | None,
    experts_gu: list[torch.Tensor],
    experts_dn: list[torch.Tensor],
    top_k: int,
    routing_mode: int,
    renorm: bool,
    route_scale: float,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    shared_gu: torch.Tensor | None = None,
    shared_dn: torch.Tensor | None = None,
    shared_gate_w: torch.Tensor | None = None,
) -> torch.Tensor:
    m, h = x.shape
    logits = x @ router_w.T
    if routing_mode == 0:
        probs = torch.softmax(logits, dim=-1)
        scores = probs
    else:
        probs = torch.sigmoid(logits)
        scores = probs + router_bias.unsqueeze(0) if router_bias is not None else probs

    _, top_ids = torch.topk(scores, k=top_k, dim=-1)
    top_w = torch.gather(probs, 1, top_ids)
    if renorm:
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-12)
    top_w = top_w * route_scale

    out = torch.zeros_like(x)
    inter = experts_gu[0].shape[0] // 2
    for mt in range(m):
        pairs = sorted(
            [(int(top_ids[mt, j].item()), float(top_w[mt, j].item())) for j in range(top_k)],
            key=lambda p: p[0],
        )
        for eid, ew in pairs:
            gu = x[mt] @ experts_gu[eid].T
            g = gu[:inter]
            u = gu[inter:]
            if act_kind == HRQ_ACT_SILU:
                mid = F.silu(g) * u
            elif act_kind == HRQ_ACT_GELU:
                mid = F.gelu(g, approximate="tanh") * u
            elif act_kind == HRQ_ACT_SITU:
                mid = F.silu(torch.clamp(g, max=gate_cap)) * torch.clamp(u, min=-up_cap, max=up_cap)
            else:
                g_c = gate_cap * torch.tanh(g / gate_cap)
                u_c = up_cap * torch.tanh(u / up_cap)
                mid = F.silu(g_c) * u_c
            out[mt] = out[mt] + (mid @ experts_dn[eid].T) * ew

    if shared_gu is not None and shared_dn is not None:
        s_inter = shared_gu.shape[0] // 2
        sgu = x @ shared_gu.T
        sg = sgu[:, :s_inter]
        su = sgu[:, s_inter:]
        if act_kind == HRQ_ACT_SILU:
            smid = F.silu(sg) * su
        elif act_kind == HRQ_ACT_GELU:
            smid = F.gelu(sg, approximate="tanh") * su
        elif act_kind == HRQ_ACT_SITU:
            smid = F.silu(torch.clamp(sg, max=gate_cap)) * torch.clamp(su, min=-up_cap, max=up_cap)
        else:
            smid = F.silu(gate_cap * torch.tanh(sg / gate_cap)) * (up_cap * torch.tanh(su / up_cap))
        sy = smid @ shared_dn.T
        if shared_gate_w is not None:
            sy = sy * torch.sigmoid(x @ shared_gate_w).unsqueeze(-1)
        out = out + sy
    return out


# ---------------------------------------------------------------------------
# 1. Compilation & Hygiene Checks
# ---------------------------------------------------------------------------


def test_cpu_decode_mojo_compiles_without_libmax() -> None:
    obj_path = Path("/tmp/test_cpu_decode.o")
    if obj_path.exists():
        obj_path.unlink()
    try:
        res = subprocess.run(
            [
                str(MOJO_BIN),
                "build",
                "--emit",
                "object",
                "-O3",
                "-I",
                "mojo",
                "mojo/cpu_decode.mojo",
                "-o",
                str(obj_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"mojo build failed:\n{res.stderr}\n{res.stdout}"
        assert obj_path.exists() and obj_path.stat().st_size > 0

        nm = subprocess.run(["nm", "-u", str(obj_path)], capture_output=True, text=True, check=True)
        bad = [line for line in nm.stdout.splitlines() if "libmax" in line.lower() or "modular_max" in line.lower()]
        assert not bad, f"Unexpected max/libmax symbols in cpu_decode.o: {bad}"
    finally:
        if obj_path.exists():
            obj_path.unlink()


def test_plain_ascii_and_no_max_imports() -> None:
    for rel in ("mojo/cpu_decode.mojo", "mate/cpu_runner.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"{rel} contains {len(non_ascii)} non-ASCII bytes (first at {non_ascii[0]})"

    mojo_src = (REPO_ROOT / "mojo/cpu_decode.mojo").read_text(encoding="ascii")
    for line in mojo_src.splitlines():
        s = line.strip()
        assert not s.startswith("from max"), f"Forbidden max import in mojo/cpu_decode.mojo: {line}"
        assert not s.startswith("import max"), f"Forbidden max import in mojo/cpu_decode.mojo: {line}"
        assert "libmax" not in s.lower(), f"Forbidden libmax reference in mojo/cpu_decode.mojo: {line}"


# ---------------------------------------------------------------------------
# 2. Mojo Primitive Numerical Parity (< 1e-4 FP32 vs PyTorch Reference)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tap_mode", [0, 1, 2, 3])
def test_inkling_dyn_conv4_parity_and_dryrun(frontier_mojo_lib: ctypes.CDLL, tap_mode: int) -> None:
    rng = np.random.default_rng(100 + tap_mode)
    m, h, d = 4, 6, 32
    x = rng.standard_normal((m, h, d)).astype(np.float32)
    ring_init = rng.standard_normal((h, 4, d)).astype(np.float32)
    residual = rng.standard_normal((m, h, d)).astype(np.float32)
    bias = rng.standard_normal((h, d)).astype(np.float32)
    pos0 = 7

    if tap_mode == 0:
        taps = rng.standard_normal((m, h, 4)).astype(np.float32)
    elif tap_mode == 1:
        taps = rng.standard_normal((h, 4)).astype(np.float32)
    elif tap_mode == 2:
        taps = rng.standard_normal((h, d, 4)).astype(np.float32)
    else:
        taps = rng.standard_normal((m, h, d, 4)).astype(np.float32)

    ref_out, ref_ring = _torch_inkling_dyn_conv4(
        torch.from_numpy(x),
        torch.from_numpy(ring_init),
        torch.from_numpy(taps),
        pos0=pos0,
        tap_mode=tap_mode,
        residual=torch.from_numpy(residual),
        bias=torch.from_numpy(bias),
    )

    # Dry-run check: output matches while ring_buf and ring_pos remain unchanged.
    ring_dry = ring_init.copy()
    rpos_dry = np.array([pos0], dtype=np.int64)
    out_dry = np.empty_like(x)
    rc = int(
        frontier_mojo_lib.mate_cpu_inkling_dyn_conv4(
            _ptr(x), _ptr(ring_dry), _ptr(taps), _ptr(rpos_dry),
            _ptr(residual), _ptr(bias), _ptr(out_dry),
            m, h, d, tap_mode, 0, 0,
        )
    )
    assert rc == 0
    assert np.array_equal(ring_dry, ring_init)
    assert int(rpos_dry[0]) == pos0
    assert float(np.max(np.abs(out_dry - ref_out.numpy()))) < 1e-4

    # Batch M=4 live update check.
    ring_live = ring_init.copy()
    rpos_live = np.array([pos0], dtype=np.int64)
    out_live = np.empty_like(x)
    rc = int(
        frontier_mojo_lib.mate_cpu_inkling_dyn_conv4(
            _ptr(x), _ptr(ring_live), _ptr(taps), _ptr(rpos_live),
            _ptr(residual), _ptr(bias), _ptr(out_live),
            m, h, d, tap_mode, 1, 1,
        )
    )
    assert rc == 0
    assert int(rpos_live[0]) == pos0 + m
    assert float(np.max(np.abs(out_live - ref_out.numpy()))) < 1e-4
    assert float(np.max(np.abs(ring_live - ref_ring.numpy()))) < 1e-6

    # Streaming M=1 x 4 must match batch M=4 exactly.
    ring_s = ring_init.copy()
    rpos_s = np.array([pos0], dtype=np.int64)
    out_s = np.empty_like(x)
    for mt in range(m):
        xm = np.ascontiguousarray(x[mt : mt + 1])
        rm = np.ascontiguousarray(residual[mt : mt + 1])
        tm = np.ascontiguousarray(taps[mt : mt + 1]) if tap_mode in (0, 3) else taps
        om = np.empty((1, h, d), dtype=np.float32)
        rc = int(
            frontier_mojo_lib.mate_cpu_inkling_dyn_conv4(
                _ptr(xm), _ptr(ring_s), _ptr(tm), _ptr(rpos_s),
                _ptr(rm), _ptr(bias), _ptr(om),
                1, h, d, tap_mode, 1, 1,
            )
        )
        assert rc == 0
        out_s[mt] = om[0]
    assert float(np.max(np.abs(out_s - out_live))) < 1e-6
    assert np.array_equal(ring_s, ring_live)


@pytest.mark.parametrize(
    "kv_mode,sliding_window,log_n_floor",
    [
        (0, 0, 8192),  # FP32 full attention, standard Inkling n_floor=8192
        (0, 0, 8),     # FP32 full attention, log length scaling active (seq_len > 8)
        (0, 12, 0),    # FP32 sliding window attention
        (2, 0, 8),     # BF16 KV cache + log length scaling active
    ],
)
def test_inkling_attn_m_parity(
    frontier_mojo_lib: ctypes.CDLL,
    kv_mode: int,
    sliding_window: int,
    log_n_floor: int,
) -> None:
    rng = np.random.default_rng(2026 + kv_mode * 17 + sliding_window + log_n_floor)
    m = 4
    h_q, h_kv, hd, d_rel = 8, 2, 32, 16
    pos_start = 18
    max_seq = 64
    rel_extent = 1024
    attn_scale = 1.0 / math.sqrt(float(hd))
    rel_scale = 1.0 / math.sqrt(float(d_rel))
    qk_clip = 22.627416997969522
    rel_clip = 8.0
    v_norm_eps = 1e-6
    log_alpha = 0.1

    q = (rng.standard_normal((m, h_q, hd)) * 6.0).astype(np.float32)  # triggers qk_l2_clip
    k_f32 = (rng.standard_normal((h_kv, max_seq, hd)) * 6.0).astype(np.float32)
    v_f32 = (rng.standard_normal((h_kv, max_seq, hd)) * 2.5).astype(np.float32)
    q_rel = (rng.standard_normal((m, h_q, d_rel)) * 3.0).astype(np.float32)  # triggers rel_l2_clip
    rel_table = (rng.standard_normal((h_q, rel_extent, d_rel)) * 0.25).astype(np.float32)
    sink_logit = (rng.standard_normal((h_q,)) * 0.5).astype(np.float32)
    attn_gate = (rng.standard_normal((m, h_q, hd)) * 0.7).astype(np.float32)

    if kv_mode == 2:
        k_u16 = _np_f32_to_bf16_u16(k_f32)
        v_u16 = _np_f32_to_bf16_u16(v_f32)
        k_ref = _np_bf16_u16_to_f32(k_u16)
        v_ref = _np_bf16_u16_to_f32(v_u16)
        k_buf, v_buf = k_u16, v_u16
    else:
        k_ref, v_ref = k_f32, v_f32
        k_buf, v_buf = k_f32, v_f32

    ref = _torch_inkling_attn_m(
        torch.from_numpy(q),
        torch.from_numpy(k_ref),
        torch.from_numpy(v_ref),
        torch.from_numpy(q_rel),
        torch.from_numpy(rel_table),
        torch.from_numpy(sink_logit),
        torch.from_numpy(attn_gate),
        pos_start=pos_start,
        max_seq=max_seq,
        sliding_window=sliding_window,
        rel_extent=rel_extent,
        attn_scale=attn_scale,
        rel_scale=rel_scale,
        qk_l2_clip=qk_clip,
        rel_l2_clip=rel_clip,
        v_norm_eps=v_norm_eps,
        log_scale_n_floor=log_n_floor,
        log_scale_alpha=log_alpha,
    ).numpy()

    out_m4 = np.empty((m, h_q, hd), dtype=np.float32)
    rc = int(
        frontier_mojo_lib.mate_cpu_inkling_attn_m(
            _ptr(q), _ptr(k_buf), 0, _ptr(v_buf), 0,
            _ptr(q_rel), _ptr(rel_table), _ptr(sink_logit), _ptr(attn_gate),
            _ptr(out_m4),
            m, h_q, h_kv, hd, d_rel, pos_start, max_seq, sliding_window,
            rel_extent, h_q, kv_mode,
            attn_scale, rel_scale, qk_clip, rel_clip, v_norm_eps,
            log_n_floor, log_alpha, 2,
        )
    )
    assert rc == 0
    assert float(np.max(np.abs(out_m4 - ref))) < 1e-4

    # Verify M=1 step-by-step matches M=4 batch to FP32 epsilon.
    out_m1 = np.empty((m, h_q, hd), dtype=np.float32)
    for mt in range(m):
        qm = np.ascontiguousarray(q[mt : mt + 1])
        qrm = np.ascontiguousarray(q_rel[mt : mt + 1])
        gm = np.ascontiguousarray(attn_gate[mt : mt + 1])
        om = np.empty((1, h_q, hd), dtype=np.float32)
        rc = int(
            frontier_mojo_lib.mate_cpu_inkling_attn_m(
                _ptr(qm), _ptr(k_buf), 0, _ptr(v_buf), 0,
                _ptr(qrm), _ptr(rel_table), _ptr(sink_logit), _ptr(gm),
                _ptr(om),
                1, h_q, h_kv, hd, d_rel, pos_start + mt, max_seq, sliding_window,
                rel_extent, h_q, kv_mode,
                attn_scale, rel_scale, qk_clip, rel_clip, v_norm_eps,
                log_n_floor, log_alpha, 1,
            )
        )
        assert rc == 0
        out_m1[mt] = om[0]
    assert float(np.max(np.abs(out_m4 - out_m1))) < 1e-6


@pytest.mark.parametrize("concat_xm", [False, True])
def test_inkling_loop_ctrl_parity(frontier_mojo_lib: ctypes.CDLL, concat_xm: bool) -> None:
    rng = np.random.default_rng(3030 + int(concat_xm))
    m, k_hist, n_ctrl, rank_r, d = 4, 6, 4, 64, 96
    in_dim = 2 * d if concat_xm else d
    rms_eps = 1e-6
    attn_scale = 1.0 / math.sqrt(float(d))

    depth_hist = (rng.standard_normal((m, k_hist, d)) * 0.5).astype(np.float32)
    q_proj = (rng.standard_normal((d,)) * 0.3).astype(np.float32)
    key_norm_w = (1.0 + rng.standard_normal((d,)) * 0.05).astype(np.float32)
    m_in = (rng.standard_normal((m, n_ctrl, d)) * 0.4).astype(np.float32)

    w_f_down = (rng.standard_normal((n_ctrl, rank_r, in_dim)) * 0.08).astype(np.float32)
    w_f_up = (rng.standard_normal((n_ctrl, rank_r, d)) * 0.08).astype(np.float32)
    w_g_down = (rng.standard_normal((n_ctrl, rank_r, in_dim)) * 0.08).astype(np.float32)
    w_g_up = (rng.standard_normal((n_ctrl, rank_r, d)) * 0.08).astype(np.float32)
    b_f_down = (rng.standard_normal((n_ctrl, rank_r)) * 0.05).astype(np.float32)
    b_f_up = (rng.standard_normal((n_ctrl, d)) * 0.05).astype(np.float32)
    b_g_down = (rng.standard_normal((n_ctrl, rank_r)) * 0.05).astype(np.float32)
    b_g_up = (rng.standard_normal((n_ctrl, d)) * 0.05).astype(np.float32)
    out_norm_w = (1.0 + rng.standard_normal((n_ctrl, d)) * 0.05).astype(np.float32)

    ref_xeff, ref_yctrl, ref_ynorm = _torch_inkling_loop_ctrl(
        None,
        torch.from_numpy(depth_hist),
        torch.from_numpy(q_proj),
        torch.from_numpy(key_norm_w),
        torch.from_numpy(m_in),
        torch.from_numpy(w_f_down),
        torch.from_numpy(w_f_up),
        torch.from_numpy(w_g_down),
        torch.from_numpy(w_g_up),
        torch.from_numpy(b_f_down),
        torch.from_numpy(b_f_up),
        torch.from_numpy(b_g_down),
        torch.from_numpy(b_g_up),
        torch.from_numpy(out_norm_w),
        concat_xm=concat_xm,
        attn_scale=attn_scale,
        rms_eps=rms_eps,
    )
    assert ref_yctrl is not None and ref_ynorm is not None

    x_eff_out = np.empty((m, d), dtype=np.float32)
    y_ctrl_out = np.empty((m, n_ctrl, d), dtype=np.float32)
    y_norm_out = np.empty((m, n_ctrl, d), dtype=np.float32)

    rc = int(
        frontier_mojo_lib.mate_cpu_inkling_loop_ctrl(
            0, _ptr(depth_hist), _ptr(q_proj), _ptr(key_norm_w), _ptr(m_in),
            _ptr(w_f_down), _ptr(w_f_up), _ptr(w_g_down), _ptr(w_g_up),
            _ptr(b_f_down), _ptr(b_f_up), _ptr(b_g_down), _ptr(b_g_up),
            _ptr(out_norm_w),
            _ptr(x_eff_out), _ptr(y_ctrl_out), _ptr(y_norm_out),
            m, k_hist, n_ctrl, rank_r, d,
            1 if concat_xm else 0,
            attn_scale, rms_eps,
        )
    )
    assert rc == 0
    assert float(np.max(np.abs(x_eff_out - ref_xeff.numpy()))) < 1e-4
    assert float(np.max(np.abs(y_ctrl_out - ref_yctrl.numpy()))) < 1e-4
    assert float(np.max(np.abs(y_norm_out - ref_ynorm.numpy()))) < 1e-4


@pytest.mark.parametrize("state_is_bf16", [False, True])
def test_gdn_step_m_parity_fp32_and_bf16(frontier_mojo_lib: ctypes.CDLL, state_is_bf16: bool) -> None:
    rng = np.random.default_rng(4040 + int(state_is_bf16))
    m = 4
    num_k, num_v, dk, dv = 2, 4, 32, 32
    conv_k = 4
    qkv_dim = 2 * num_k * dk + num_v * dv

    qkv = (rng.standard_normal((m, qkv_dim)) * 0.4).astype(np.float32)
    z = (rng.standard_normal((m, num_v * dv)) * 0.4).astype(np.float32)
    a = (rng.standard_normal((m, num_v)) * 0.3).astype(np.float32)
    b = (rng.standard_normal((m, num_v)) * 0.3).astype(np.float32)
    a_log = (rng.standard_normal((num_v,)) * 0.2 - 1.5).astype(np.float32)
    dt_bias = (rng.standard_normal((num_v,)) * 0.2 - 0.5).astype(np.float32)
    norm_w = (1.0 + rng.standard_normal((dv,)) * 0.05).astype(np.float32)
    conv_w = (rng.standard_normal((qkv_dim, conv_k)) * 0.2).astype(np.float32)
    conv_b = (rng.standard_normal((qkv_dim,)) * 0.05).astype(np.float32)

    state_init_f32 = (rng.standard_normal((num_v, dk, dv)) * 0.1).astype(np.float32)
    conv_init = (rng.standard_normal((qkv_dim, conv_k - 1)) * 0.2).astype(np.float32)

    if state_is_bf16:
        state_init_buf = _np_f32_to_bf16_u16(state_init_f32)
        state_init_ref = _np_bf16_u16_to_f32(state_init_buf)
    else:
        state_init_buf = state_init_f32.copy()
        state_init_ref = state_init_f32.copy()

    ref_out, ref_state, ref_conv = _torch_gdn_step_m(
        torch.from_numpy(qkv),
        torch.from_numpy(z),
        torch.from_numpy(a),
        torch.from_numpy(b),
        torch.from_numpy(a_log),
        torch.from_numpy(dt_bias),
        torch.from_numpy(norm_w),
        torch.from_numpy(state_init_ref),
        num_k=num_k,
        num_v=num_v,
        dk=dk,
        dv=dv,
        conv_state_init=torch.from_numpy(conv_init),
        conv_w=torch.from_numpy(conv_w),
        conv_b=torch.from_numpy(conv_b),
        conv_apply_silu=True,
        state_is_bf16=state_is_bf16,
        norm_eps=1e-6,
    )
    assert ref_conv is not None

    # Dry-run must not mutate state or conv_state.
    st_dry = state_init_buf.copy()
    cs_dry = conv_init.copy()
    out_dry = np.empty((m, num_v * dv), dtype=np.float32)
    rc = int(
        frontier_mojo_lib.mate_cpu_gdn_step_m(
            _ptr(qkv), _ptr(z), _ptr(a), _ptr(b), _ptr(a_log), _ptr(dt_bias), _ptr(norm_w),
            _ptr(st_dry), _ptr(cs_dry), _ptr(conv_w), _ptr(conv_b), _ptr(out_dry),
            m, num_k, num_v, dk, dv, conv_k, 1, 1 if state_is_bf16 else 0, 0, 1e-6, 2,
        )
    )
    assert rc == 0
    assert np.array_equal(st_dry, state_init_buf)
    assert np.array_equal(cs_dry, conv_init)
    assert float(np.max(np.abs(out_dry - ref_out.numpy()))) < 1e-4

    # Live batch M=4 update.
    st_m4 = state_init_buf.copy()
    cs_m4 = conv_init.copy()
    out_m4 = np.empty((m, num_v * dv), dtype=np.float32)
    rc = int(
        frontier_mojo_lib.mate_cpu_gdn_step_m(
            _ptr(qkv), _ptr(z), _ptr(a), _ptr(b), _ptr(a_log), _ptr(dt_bias), _ptr(norm_w),
            _ptr(st_m4), _ptr(cs_m4), _ptr(conv_w), _ptr(conv_b), _ptr(out_m4),
            m, num_k, num_v, dk, dv, conv_k, 1, 1 if state_is_bf16 else 0, 1, 1e-6, 2,
        )
    )
    assert rc == 0
    assert float(np.max(np.abs(out_m4 - ref_out.numpy()))) < 1e-4
    st_m4_f32 = _np_bf16_u16_to_f32(st_m4) if state_is_bf16 else st_m4
    assert float(np.max(np.abs(st_m4_f32 - ref_state.numpy()))) < 1e-4
    assert float(np.max(np.abs(cs_m4 - ref_conv.numpy()))) < 1e-5

    # Sequential M=1 x 4 must match batch M=4 (including BF16 RNE rounding at every token).
    st_m1 = state_init_buf.copy()
    cs_m1 = conv_init.copy()
    out_m1 = np.empty((m, num_v * dv), dtype=np.float32)
    for mt in range(m):
        qm = np.ascontiguousarray(qkv[mt : mt + 1])
        zm = np.ascontiguousarray(z[mt : mt + 1])
        am = np.ascontiguousarray(a[mt : mt + 1])
        bm = np.ascontiguousarray(b[mt : mt + 1])
        om = np.empty((1, num_v * dv), dtype=np.float32)
        rc = int(
            frontier_mojo_lib.mate_cpu_gdn_step_m(
                _ptr(qm), _ptr(zm), _ptr(am), _ptr(bm), _ptr(a_log), _ptr(dt_bias), _ptr(norm_w),
                _ptr(st_m1), _ptr(cs_m1), _ptr(conv_w), _ptr(conv_b), _ptr(om),
                1, num_k, num_v, dk, dv, conv_k, 1, 1 if state_is_bf16 else 0, 1, 1e-6, 1,
            )
        )
        assert rc == 0
        out_m1[mt] = om[0]
    assert float(np.max(np.abs(out_m4 - out_m1))) < 1e-6
    assert np.array_equal(st_m4, st_m1)
    assert float(np.max(np.abs(cs_m4 - cs_m1))) < 1e-6


@pytest.mark.parametrize(
    "routing_mode,act_kind,use_shared",
    [
        (0, HRQ_ACT_SILU, True),
        (0, HRQ_ACT_GELU, False),
        (1, HRQ_ACT_SITU, True),
        (1, HRQ_ACT_SITU_TANH, True),
    ],
)
def test_moe_route_and_ffn_m_parity(
    frontier_mojo_lib: ctypes.CDLL,
    routing_mode: int,
    act_kind: int,
    use_shared: bool,
) -> None:
    rng = np.random.default_rng(5050 + routing_mode * 10 + act_kind)
    m, h, inter, sh_inter = 4, 64, 48, 32
    n_experts, top_k = 12, 4
    route_scale = 2.5 if routing_mode == 1 else 1.0
    gate_cap, up_cap = 4.0, 25.0

    # Construct x so multiple tokens share experts (testing decode-once grouped path).
    base_x = (rng.standard_normal((h,)) * 0.5).astype(np.float32)
    x = np.stack([base_x + rng.standard_normal((h,)).astype(np.float32) * 0.15 for _ in range(m)], axis=0)
    router_w = (rng.standard_normal((n_experts, h)) * 0.25).astype(np.float32)
    router_bias = (rng.standard_normal((n_experts,)) * 0.1).astype(np.float32) if routing_mode == 1 else None
    experts_gu = [(rng.standard_normal((2 * inter, h)) * 0.18).astype(np.float32) for _ in range(n_experts)]
    experts_dn = [(rng.standard_normal((h, inter)) * 0.18).astype(np.float32) for _ in range(n_experts)]

    shared_gu = (rng.standard_normal((2 * sh_inter, h)) * 0.15).astype(np.float32) if use_shared else None
    shared_dn = (rng.standard_normal((h, sh_inter)) * 0.15).astype(np.float32) if use_shared else None
    shared_gate_w = (rng.standard_normal((h,)) * 0.2).astype(np.float32) if use_shared else None

    ref = _torch_moe_route_and_ffn_m(
        torch.from_numpy(x),
        torch.from_numpy(router_w),
        torch.from_numpy(router_bias) if router_bias is not None else None,
        [torch.from_numpy(w) for w in experts_gu],
        [torch.from_numpy(w) for w in experts_dn],
        top_k=top_k,
        routing_mode=routing_mode,
        renorm=True,
        route_scale=route_scale,
        act_kind=act_kind,
        gate_cap=gate_cap,
        up_cap=up_cap,
        shared_gu=torch.from_numpy(shared_gu) if shared_gu is not None else None,
        shared_dn=torch.from_numpy(shared_dn) if shared_dn is not None else None,
        shared_gate_w=torch.from_numpy(shared_gate_w) if shared_gate_w is not None else None,
    ).numpy()

    gu_ptrs = np.array([_ptr(w) for w in experts_gu], dtype=np.int64)
    dn_ptrs = np.array([_ptr(w) for w in experts_dn], dtype=np.int64)
    out_m4 = np.empty((m, h), dtype=np.float32)
    topk_ids = np.empty((m, top_k), dtype=np.int32)
    topk_w = np.empty((m, top_k), dtype=np.float32)

    rc = int(
        frontier_mojo_lib.mate_cpu_moe_route_and_ffn_m(
            _ptr(x), 0, _ptr(router_w), _ptr(router_bias),
            _ptr(gu_ptrs), 0, _ptr(dn_ptrs), 0, 0, 0,
            _ptr(shared_gu), 0, _ptr(shared_dn), 0, 0, 0, _ptr(shared_gate_w),
            _ptr(out_m4), _ptr(topk_ids), _ptr(topk_w),
            m, h, inter, sh_inter if use_shared else 0,
            n_experts, top_k, routing_mode, 1, route_scale,
            0, act_kind, gate_cap, up_cap, 2,
        )
    )
    assert rc == 0
    assert float(np.max(np.abs(out_m4 - ref))) < 1e-4

    # Verify M=1 per-token matches M=4 decode-once grouped execution (ascending-ID PSR determinism).
    out_m1 = np.empty((m, h), dtype=np.float32)
    for mt in range(m):
        xm = np.ascontiguousarray(x[mt : mt + 1])
        om = np.empty((1, h), dtype=np.float32)
        rc = int(
            frontier_mojo_lib.mate_cpu_moe_route_and_ffn_m(
                _ptr(xm), 0, _ptr(router_w), _ptr(router_bias),
                _ptr(gu_ptrs), 0, _ptr(dn_ptrs), 0, 0, 0,
                _ptr(shared_gu), 0, _ptr(shared_dn), 0, 0, 0, _ptr(shared_gate_w),
                _ptr(om), 0, 0,
                1, h, inter, sh_inter if use_shared else 0,
                n_experts, top_k, routing_mode, 1, route_scale,
                0, act_kind, gate_cap, up_cap, 1,
            )
        )
        assert rc == 0
        out_m1[mt] = om[0]
    assert float(np.max(np.abs(out_m4 - out_m1))) < 1e-6


def test_forward_frontier_layers_m_single_call_parity(frontier_mojo_lib: ctypes.CDLL) -> None:
    # FP32 GDN state: strict < 1e-4 parity vs NumPy across 4 layers (3 GDN + 1 QSA + MoE + NGQ2 PLE).
    spec_fp32 = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=96,
        hidden_dim=128,
        num_layers=4,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=32,
        head_v_dim=32,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        inter_dim=64,
        shared_inter_dim=32,
        state_is_bf16=False,
        use_ngq2_engram=True,
        seed=777,
    )
    assert spec_fp32["engram"] is not None
    assert int(spec_fp32["engram"]["fmt"]) == 1  # real NGQ2 format

    r_mojo = MoEHybridCpuDecodeRunner(spec_fp32, max_seq_len=64, m_max=4, num_threads=2, lib=frontier_mojo_lib)
    r_np = MoEHybridCpuDecodeRunner(spec_fp32, max_seq_len=64, m_max=4, num_threads=1, lib=None, use_mojo=False)
    assert r_mojo.has_mojo_single_call is True
    assert r_np.has_mojo_single_call is False

    prompt = np.array([3, 11, 27, 42, 5, 19], dtype=np.int64)
    logits_m_pre = r_mojo.prefill(prompt, last_only=False)
    logits_n_pre = r_np.prefill(prompt, last_only=False)
    assert float(np.max(np.abs(logits_m_pre - logits_n_pre))) < 1e-4

    # Batch M=4 single-C-ABI-call verify vs NumPy reference (FP32).
    batch = np.array([7, 13, 29, 31], dtype=np.int64)
    logits_m4 = r_mojo.verify_tokens(batch)
    logits_n4 = r_np.verify_tokens(batch)
    assert float(np.max(np.abs(logits_m4 - logits_n4))) < 1e-4

    # FP32 GDN state: single-call Mojo M=4 vs sequential Mojo M=1 (< 1e-5).
    r_fp32_m1 = MoEHybridCpuDecodeRunner(spec_fp32, max_seq_len=64, m_max=4, num_threads=1, lib=frontier_mojo_lib)
    r_fp32_m1.prefill(prompt, last_only=True)
    logits_m1 = np.concatenate([r_fp32_m1.decode_step(int(t)) for t in batch], axis=0)
    assert float(np.max(np.abs(logits_m4 - logits_m1))) < 1e-5
    assert np.array_equal(np.argmax(logits_m4, axis=-1), np.argmax(logits_m1, axis=-1))

    # BF16 GDN state: single-call Mojo M=4 vs sequential Mojo M=1 (BF16 ULP + exact argmax).
    spec_bf16 = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=96,
        hidden_dim=128,
        num_layers=4,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=32,
        head_v_dim=32,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        inter_dim=64,
        shared_inter_dim=32,
        state_is_bf16=True,
        use_ngq2_engram=True,
        seed=778,
    )
    r_m4 = MoEHybridCpuDecodeRunner(spec_bf16, max_seq_len=64, m_max=4, num_threads=2, lib=frontier_mojo_lib)
    r_m1 = MoEHybridCpuDecodeRunner(spec_bf16, max_seq_len=64, m_max=4, num_threads=1, lib=frontier_mojo_lib)
    r_m4.prefill(prompt, last_only=True)
    r_m1.prefill(prompt, last_only=True)
    out_m4 = r_m4.verify_tokens(batch)
    out_m1 = np.concatenate([r_m1.decode_step(int(t)) for t in batch], axis=0)
    assert float(np.max(np.abs(out_m4 - out_m1))) < 5e-3
    assert np.array_equal(np.argmax(out_m4, axis=-1), np.argmax(out_m1, axis=-1))


# ---------------------------------------------------------------------------
# 3. End-to-End 32-Token Greedy M=1 vs M=4 Exact Token-for-Token Identity
# ---------------------------------------------------------------------------


def _forced_m4_speculative_generate(
    runner: InklingCpuDecodeRunner | MoEHybridCpuDecodeRunner,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    seed: int = 999,
) -> tuple[list[int], int, int]:
    """Force M=4 decode-once verification on every step (mixing full accepts & partial rollbacks)."""
    rng = np.random.default_rng(seed)
    runner.reset()
    logits = runner.forward_tokens(prompt_ids, pos=0, last_only=True)
    cur_tok = int(np.argmax(logits[-1]))
    generated: list[int] = [cur_tok]
    pos = int(prompt_ids.shape[0])

    history = list(prompt_ids.astype(int).tolist()) + [cur_tok]
    m4_calls = 0
    rollbacks = 0

    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        if rem < 2:
            step_l = runner.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=pos)
            cur_tok = int(np.argmax(step_l[0]))
            pos += 1
            generated.append(cur_tok)
            history.append(cur_tok)
            break

        k_draft = min(3, rem - 1)
        # First query zero-GIL suffix proposer, then pad to k_draft so every step exercises M=4.
        hist_arr = np.asarray(history, dtype=np.int32)
        prop = _zero_gil_suffix_propose(hist_arr, max_draft=k_draft, min_match_len=1)
        draft_list = [int(t) for t in prop.tolist()]
        while len(draft_list) < k_draft:
            draft_list.append(int(rng.integers(0, runner.vocab_size)))

        snap_before = runner.snapshot_state()
        batch_ids = np.array([cur_tok] + draft_list, dtype=np.int64)
        ver_logits = runner.forward_tokens(batch_ids, pos=pos)
        m4_calls += 1

        accepted = 0
        all_matched = True
        for k in range(k_draft):
            pred = int(np.argmax(ver_logits[k]))
            if pred == draft_list[k]:
                accepted += 1
                generated.append(pred)
                history.append(pred)
                if len(generated) >= max_new_tokens:
                    all_matched = False
                    break
            else:
                generated.append(pred)
                history.append(pred)
                cur_tok = pred
                all_matched = False
                break

        if all_matched:
            bonus = int(np.argmax(ver_logits[k_draft]))
            pos += 1 + k_draft
            runner.seq_len = pos
            cur_tok = bonus
            generated.append(cur_tok)
            history.append(cur_tok)
        else:
            n_commit = accepted if len(generated) >= max_new_tokens else (accepted + 1)
            if n_commit < (1 + k_draft):
                rollbacks += 1
                runner.restore_state(snap_before)
                if n_commit > 0:
                    _ = runner.forward_tokens(batch_ids[:n_commit], pos=pos, last_only=True)
            pos += n_commit
            runner.seq_len = pos

    return generated[:max_new_tokens], m4_calls, rollbacks


@pytest.mark.parametrize("use_mojo", [False, True])
def test_inkling_runner_m1_vs_m4_exact_32_tokens(
    frontier_mojo_lib: ctypes.CDLL,
    use_mojo: bool,
) -> None:
    # Full 48-visit Inkling-2-Mini looped schedule: 6 prelude + 3*12 looped + 6 epilogue = 48 visits!
    spec = InklingCpuDecodeRunner.build_synthetic_spec(
        vocab_size=64,
        hidden_dim=64,
        num_physical_layers=24,
        core_start=6,
        core_end=18,
        num_passes=3,
        h_q=4,
        h_kv=2,
        head_dim=16,
        d_rel=16,
        rel_extent=1024,
        gate_rank=64,
        n_experts=6,
        top_k=2,
        inter_dim=32,
        block_res_window=6,
        use_dyn_conv4=True,
        seed=202604,
    )

    lib = frontier_mojo_lib if use_mojo else None
    runner = InklingCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=2, lib=lib, use_mojo=use_mojo)
    assert runner.num_visits == 48
    assert runner.has_mojo_kernels is use_mojo

    # Prompt with repeating motif so zero-GIL cpu_suffix_propose triggers multi-token drafts.
    prompt = np.array([4, 9, 15, 22, 4, 9, 15, 22, 4, 9], dtype=np.int64)

    toks_m1 = runner.generate(prompt, max_new_tokens=32, use_suffix_spec=False)
    toks_spec = runner.generate(prompt, max_new_tokens=32, use_suffix_spec=True, max_draft=3)
    toks_forced_m4, m4_calls, rollbacks = _forced_m4_speculative_generate(runner, prompt, max_new_tokens=32, seed=11)

    assert len(toks_m1) == 32
    assert m4_calls >= 8
    assert rollbacks >= 1
    assert toks_spec == toks_m1, f"Inkling suffix-spec diverged from M=1:\nspec={toks_spec}\nm1  ={toks_m1}"
    assert toks_forced_m4 == toks_m1, f"Inkling forced-M4 diverged from M=1:\nm4={toks_forced_m4}\nm1={toks_m1}"


def test_inkling_mojo_vs_numpy_exact_32_tokens(frontier_mojo_lib: ctypes.CDLL) -> None:
    spec = InklingCpuDecodeRunner.build_synthetic_spec(
        vocab_size=64,
        hidden_dim=64,
        num_physical_layers=24,
        core_start=6,
        core_end=18,
        num_passes=3,
        h_q=4,
        h_kv=2,
        head_dim=16,
        d_rel=16,
        rel_extent=1024,
        gate_rank=64,
        n_experts=6,
        top_k=2,
        inter_dim=32,
        block_res_window=6,
        use_dyn_conv4=True,
        seed=202605,
    )
    r_mojo = InklingCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=2, lib=frontier_mojo_lib)
    r_np = InklingCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=1, lib=None, use_mojo=False)
    prompt = np.array([1, 7, 13, 19, 1, 7, 13], dtype=np.int64)

    l_mojo = r_mojo.prefill(prompt, last_only=False)
    l_np = r_np.prefill(prompt, last_only=False)
    assert float(np.max(np.abs(l_mojo - l_np))) < 1e-4

    toks_mojo = r_mojo.generate(prompt, max_new_tokens=32, use_suffix_spec=True, max_draft=3)
    toks_np = r_np.generate(prompt, max_new_tokens=32, use_suffix_spec=False)
    assert toks_mojo == toks_np


@pytest.mark.parametrize("use_mojo", [False, True])
def test_moe_hybrid_runner_m1_vs_m4_exact_32_tokens(
    frontier_mojo_lib: ctypes.CDLL,
    use_mojo: bool,
) -> None:
    # Qwen3.8-Flash-Next style hybrid: 3x GDN (BF16 state + conv1d) + 1x QSA-Sparse + MoE + NGQ2 PLE gather.
    spec = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=80,
        hidden_dim=128,
        num_layers=4,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=32,
        head_v_dim=32,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        inter_dim=64,
        shared_inter_dim=32,
        use_ngq2_engram=True,
        seed=303303,
    )
    lib = frontier_mojo_lib if use_mojo else None
    runner = MoEHybridCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=2, lib=lib, use_mojo=use_mojo)
    assert runner.has_mojo_single_call is use_mojo

    prompt = np.array([2, 8, 14, 21, 2, 8, 14, 21, 2, 8], dtype=np.int64)

    toks_m1 = runner.generate(prompt, max_new_tokens=32, use_suffix_spec=False)
    toks_spec = runner.generate(prompt, max_new_tokens=32, use_suffix_spec=True, max_draft=3)
    toks_forced_m4, m4_calls, rollbacks = _forced_m4_speculative_generate(runner, prompt, max_new_tokens=32, seed=23)

    assert len(toks_m1) == 32
    assert m4_calls >= 8
    assert rollbacks >= 1
    assert toks_spec == toks_m1, f"MoEHybrid suffix-spec diverged from M=1:\nspec={toks_spec}\nm1  ={toks_m1}"
    assert toks_forced_m4 == toks_m1, f"MoEHybrid forced-M4 diverged from M=1:\nm4={toks_forced_m4}\nm1={toks_m1}"


def test_moe_hybrid_mojo_vs_numpy_exact_32_tokens(frontier_mojo_lib: ctypes.CDLL) -> None:
    spec = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=80,
        hidden_dim=128,
        num_layers=4,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=32,
        head_v_dim=32,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        inter_dim=64,
        shared_inter_dim=32,
        use_ngq2_engram=True,
        seed=404404,
    )
    r_mojo = MoEHybridCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=2, lib=frontier_mojo_lib)
    r_np = MoEHybridCpuDecodeRunner(spec, max_seq_len=96, m_max=4, num_threads=1, lib=None, use_mojo=False)
    prompt = np.array([5, 12, 18, 25, 5, 12, 18], dtype=np.int64)

    toks_mojo = r_mojo.generate(prompt, max_new_tokens=32, use_suffix_spec=True, max_draft=3)
    toks_np = r_np.generate(prompt, max_new_tokens=32, use_suffix_spec=False)
    assert toks_mojo == toks_np
