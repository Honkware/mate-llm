"""CUDA-Graph-safe hybrid single-stream decode runner for frontier 2026 architectures.

Supports:
  1. Qwen3.5 / Qwen3.8 hybrid Gated DeltaNet + Gated Full Attention
     (Qwen3.8-27B, Qwen3.5-9B) with fused causal_conv1d + GDN decode, TreeWY
     single-pass tree verify, BF16-SR / H2-FP8 state precision, and screened LM-head.
  2. Gemma 4 Unified hybrid Sliding + Global Attention with heterogeneous head dims,
     k_eq_v, scale-less v_norm, layer_scalar, and final_logit_softcapping.
  3. Inkling-2-Mini 48-visit looped MoE with Block Attention Residuals, 4x rank-64
     strict non-FMA cross-pass controllers, no-RoPE d_rel relative bias, 4-tap
     dynamic causal conv, SiTU MoE, and single-stream CUDA Graphs for M in {1,2,4,6,8}.
  4. Qwen3.8-Flash-Next (GDN + QSA HyTopK sparse R4KV + HYPER_GR4 + MoE + NGQ2 PLE
     + strictly-lossless 3-tier Doorbell offload).
  5. Hy4-Flash & DeepSeek-V4.1 (HYPER_IHC4 / HYPER_MEGA_MHC + MLA IndexPool / CSA2
     FP4 latent KV + LatentMoE + NGQ2 Engram prefetch).
"""
from __future__ import annotations

import contextlib
import inspect
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._hadamard import _fwht_torch_subspace
from ._hf_utils import (
    _apply_partial_rope,
    _apply_partial_rope_single,
    _apply_rope,
    _extract_rmsnorm_params,
    _is_gelu_tanh_activation,
    _is_silu_activation,
    _precompute_rope_tables,
    _unwrap_text_backbone,
)
from ._protocols import EngineStepBackend, SpeculatorProtocol
from .cuda_ext._ops_gdn import (
    GDN_STATE_BF16_SR,
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    conv1d_gdn_ab_decode_step_fwht_i8,
    conv1d_ring_commit,
    conv1d_ring_verify_rollback,
    gdn_decode_step_h2fp8,
    gdn_replay_fold_h2_fp8,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_fwht_i8,
    gdn_tree_verify_ref,
    gdn_treewy_commit,
    gdn_bole_tree_verify,
    gdn_treewy_verify,
    has_gdn_bole_tree_verify,
    has_conv1d_gdn_ab_decode_step_fwht_i8,
    precompute_ab_rot_i8,
)
from .cuda_ext._ops_gemv import (
    build_screened_head_index,
    has_screened_head_ops,
    screened_head_argmax_i8,
    screened_head_topk_i8,
)
from .cuda_ext._ops_hyper import (
    HYPER_GR4,
    HYPER_IHC4,
    HYPER_INKLING_CTRL,
    HYPER_MEGA_MHC,
    hyper_gr4,
    hyper_ihc4,
    hyper_mega_mhc,
    inkling_block_attn_res,
    inkling_ctrl,
)
from .cuda_ext._ops_kv import (
    inkling_dyn_conv4,
    r4kv_inkling_decode_attn,
    r4kv_multiq_tree_verify,
)
from .cuda_ext._ops_moe import (
    grouped_moe_trellis_i8,
    latent_moe_trellis_i8,
    moe_activation_mul,
    moe_route_topk,
)
from .cuda_ext._ops_sparse_kv import (
    CSA2_FULL,
    CSA2_REINDEX,
    CSA2_REUSE,
)
from .double_hadamard import DoubleHadamardTrellisLinear
from .engram import EngramPrefetchEngine, PrefetchHandle
from .fast_decode import (
    _FusedDoubleHadamardProjection,
    _TRELLIS_LIKE,
    _can_defer_dh_linear,
    _finish_dh_tensor,
    _try_fuse_siblings,
)
from .fused_proj import FusedTrellisProjection, cat_or_reuse_contiguous
from .linear import TrellisLinear, maybe_pack_fp16_tile_scales

_FusedTrellisLike = FusedTrellisProjection | _FusedDoubleHadamardProjection
from .moe import TrellisMoEBlock
from .offload_engine import DoorbellOffloadEngine
from .sparse_kv import MLALatentFP4Cache, SparseR4KVCache
from .static_kv import StaticE8KVCache, StaticFP16KVCache, StaticR4KVCache

_CAPTURE_M_WIDTHS: tuple[int, ...] = (1, 2, 4, 6, 8)
_INKLING_DEFAULT_QK_L2_CLIP: float = 22.627416997969522

GDN_STATE_DUAL_FP8_FP32: int = 3
GDN_STATE_DAMP: int = 4
GDN_STATE_LEAPQUANT: int = 5


def _unpack_residual_rmsnorm_fwht_i8_result(
    res: tuple[Any, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Unpack 3-tuple (x_i8, x_sc, updated_res) or 4-tuple (x_i8, x_sc, x_bias, updated_res)."""
    if len(res) == 4:
        return res[0], res[1], res[2], res[3]
    return res[0], res[1], None, res[2]


def _unpack_swiglu_packed_fwht_i8_result(
    res: tuple[Any, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unpack 2-tuple (x_i8, x_sc) or 3-tuple (x_i8, x_sc, x_bias) from SwiGLU/GeGLU FWHT i8."""
    if len(res) == 3:
        return res[0], res[1], res[2]
    return res[0], res[1], None


def _forward_from_rotated_i8_with_bias(
    proj: Any,
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    x_bias: torch.Tensor | None = None,
    packed: bool = False,
) -> Any:
    """Forward pre-quantized rotated INT8 activations with optional x_bias into TrellisLinear or FusedTrellisProjection."""
    fn = proj.forward_packed_from_rotated_i8 if packed else proj.forward_from_rotated_i8
    if x_bias is not None:
        try:
            return fn(x_i8, x_sc, out_dtype=out_dtype, x_bias=x_bias)
        except TypeError:
            fused_lin = getattr(proj, "fused_linear", None)
            if fused_lin is not None and getattr(proj, "shared_signs", False):
                try:
                    y = fused_lin.forward_from_rotated_i8(
                        x_i8, x_sc, out_dtype=out_dtype, x_bias=x_bias
                    )
                    return y if packed else proj._split_output(y)
                except TypeError:
                    pass
    return fn(x_i8, x_sc, out_dtype=out_dtype)


def gdn_conv1d_tree_corrx0_ref(
    x_spec: torch.Tensor,
    ring_state: torch.Tensor,
    ring_pos: torch.Tensor | int,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    parent_idx: torch.Tensor | Sequence[int] | None = None,
    *,
    tape_raw: torch.Tensor | None = None,
    tape_len: int | torch.Tensor = 0,
    dilation: int = 1,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Exact CPU/GPU reference for dilated causal conv1d over chains/trees with corrx0.

    When ``tape_raw`` (``[B, W, C]``) and ``tape_len > 0`` are provided, any convolution tap
    that walks ``steps_past_root`` positions before the tree root (or token 0 in chain mode)
    reads ``tape_raw[b, tape_len - steps_past_root, c]`` for ``steps_past_root <= tape_len``
    before falling back to ``ring_state`` at ``tau = t0 - (steps_past_root - tape_len)``.
    Matches ``conv1d_ring_verify_kernel`` in ``mate/csrc/mate_gdn.cu``.
    """
    if x_spec.ndim != 3:
        raise ValueError(f"x_spec must be [B, M, C], got {tuple(x_spec.shape)}")
    bsz, m_tok, channels = x_spec.shape
    ring_len = int(ring_state.shape[2])
    w_2d = weight.reshape(channels, -1).to(torch.float32)
    kernel_size = int(w_2d.shape[1])
    dil = int(dilation)
    if dil < 1 or kernel_size < 1:
        raise ValueError(f"invalid dilation={dil} or kernel_size={kernel_size}")

    if isinstance(ring_pos, torch.Tensor):
        pos_list = [int(ring_pos.reshape(-1)[b if ring_pos.numel() > 1 else 0].item()) for b in range(bsz)]
    else:
        pos_list = [int(ring_pos)] * bsz

    if isinstance(tape_len, torch.Tensor):
        tlen_list = [
            max(0, int(tape_len.reshape(-1)[b if tape_len.numel() > 1 else 0].item()))
            for b in range(bsz)
        ]
    else:
        tlen_list = [max(0, int(tape_len))] * bsz

    if tape_raw is not None:
        tape_f = tape_raw.to(torch.float32)
        tape_cap = int(tape_f.shape[1])
        tlen_list = [min(tl, tape_cap) for tl in tlen_list]
    else:
        tape_f = None
        tlen_list = [0] * bsz

    parents: list[int] | None = None
    if parent_idx is not None:
        if isinstance(parent_idx, torch.Tensor):
            parents = [int(v) for v in parent_idx.reshape(-1)[:m_tok].tolist()]
        else:
            parents = [int(v) for v in list(parent_idx)[:m_tok]]

    x_f = x_spec.to(torch.float32)
    rs_f = ring_state.to(torch.float32)
    b_f = bias.reshape(channels).to(torch.float32) if bias is not None else None
    out = torch.zeros((bsz, m_tok, channels), dtype=torch.float32, device=x_spec.device)

    for b in range(bsz):
        t0 = pos_list[b]
        tl = tlen_list[b]
        for m in range(m_tok):
            acc = b_f.clone() if b_f is not None else torch.zeros((channels,), dtype=torch.float32, device=x_spec.device)
            if parents is None:
                for k in range(kernel_size):
                    delta = (kernel_size - 1 - k) * dil
                    if delta <= m:
                        xv = x_f[b, m - delta]
                    else:
                        steps_past_root = delta - m
                        if tape_f is not None and tl > 0 and steps_past_root <= tl:
                            xv = tape_f[b, tl - steps_past_root]
                        else:
                            tau = t0 - (steps_past_root - tl)
                            if tau >= 0:
                                xv = rs_f[b, :, tau % ring_len]
                            else:
                                xv = torch.zeros((channels,), dtype=torch.float32, device=x_spec.device)
                    acc = acc + xv * w_2d[:, k]
            else:
                cur = m
                steps_past_root = 0
                for k in range(kernel_size - 1, -1, -1):
                    if cur >= 0:
                        xv = x_f[b, cur]
                    elif tape_f is not None and tl > 0 and steps_past_root <= tl:
                        xv = tape_f[b, tl - steps_past_root]
                    else:
                        tau = t0 - (steps_past_root - tl)
                        if tau >= 0:
                            xv = rs_f[b, :, tau % ring_len]
                        else:
                            xv = torch.zeros((channels,), dtype=torch.float32, device=x_spec.device)
                    acc = acc + xv * w_2d[:, k]
                    if k > 0:
                        for _ in range(dil):
                            if cur >= 0:
                                cur = parents[cur]
                                if cur < 0:
                                    steps_past_root = 1
                            else:
                                steps_past_root += 1
            if apply_silu:
                acc = F.silu(acc)
            out[b, m] = acc

    return out.to(x_spec.dtype)


def gdn_damp_compress_state(
    state_fp32: torch.Tensor,
    *,
    high_row_ratio: float = 0.25,
) -> dict[str, Any]:
    """DAMP mixed-precision dynamic GDN state compression (~9.9-10.0 bpe at 25% BF16 / 75% FP8).

    Selects the top ``high_row_ratio`` highest-energy rows per head for BF16 storage and
    quantizes the remaining rows to H2-FP8 E4M3 with per-row scales.
    """
    if not (0.0 <= float(high_row_ratio) <= 1.0):
        raise ValueError(f"high_row_ratio must be in [0, 1], got {high_row_ratio}")
    st = state_fp32.detach().to(torch.float32)
    orig_shape = tuple(st.shape)
    d_v = int(st.shape[-1])
    rows_2d = st.reshape(-1, d_v)
    num_rows = int(rows_2d.shape[0])
    n_high = int(round(num_rows * float(high_row_ratio)))
    n_high = max(0, min(num_rows, n_high))

    row_energy = torch.mean(rows_2d * rows_2d, dim=-1)
    high_mask = torch.zeros((num_rows,), dtype=torch.bool, device=st.device)
    if n_high > 0:
        top_idx = torch.topk(row_energy, k=n_high, largest=True).indices
        high_mask[top_idx] = True

    high_bf16 = rows_2d[high_mask].to(torch.bfloat16) if n_high > 0 else torch.empty((0, d_v), dtype=torch.bfloat16, device=st.device)
    low_rows = rows_2d[~high_mask]
    if low_rows.numel() > 0:
        low_fp8, low_scales = gdn_state_to_h2_fp8(low_rows.unsqueeze(0).unsqueeze(0))
        low_fp8 = low_fp8.squeeze(0).squeeze(0)
        low_scales = low_scales.squeeze(0).squeeze(0)
    else:
        low_fp8 = torch.empty((0, d_v), dtype=torch.uint8, device=st.device)
        low_scales = torch.empty((0,), dtype=torch.float32, device=st.device)

    eff_bits = (16.0 * n_high + 8.0 * (num_rows - n_high)) / float(max(1, num_rows))
    return {
        "orig_shape": orig_shape,
        "high_mask": high_mask,
        "high_bf16": high_bf16,
        "low_fp8": low_fp8,
        "low_scales": low_scales,
        "effective_bpe": float(eff_bits),
    }


def gdn_damp_decompress_state(payload: dict[str, Any]) -> torch.Tensor:
    """Reconstruct FP32 GDN state from :func:`gdn_damp_compress_state` payload."""
    orig_shape = payload["orig_shape"]
    high_mask: torch.Tensor = payload["high_mask"]
    high_bf16: torch.Tensor = payload["high_bf16"]
    low_fp8: torch.Tensor = payload["low_fp8"]
    low_scales: torch.Tensor = payload["low_scales"]
    d_v = int(orig_shape[-1])
    num_rows = int(high_mask.numel())

    out = torch.zeros((num_rows, d_v), dtype=torch.float32, device=high_mask.device)
    if high_bf16.numel() > 0:
        out[high_mask] = high_bf16.to(torch.float32)
    if low_fp8.numel() > 0:
        low_dec = gdn_state_from_h2_fp8(
            low_fp8.unsqueeze(0).unsqueeze(0),
            low_scales.unsqueeze(0).unsqueeze(0),
        ).squeeze(0).squeeze(0)
        out[~high_mask] = low_dec
    return out.reshape(orig_shape)


def gdn_leapquant_compress_state(
    state_fp32: torch.Tensor,
    *,
    outlier_threshold: float = 4.0,
) -> dict[str, Any]:
    """LeapQuant outlier-split 4-bit / 8-bit GDN state compression.

    Elements within ``outlier_threshold * row_rms`` are packed into signed 4-bit
    symmetric codes ``[-7, 7]``; sparse outliers exceeding the threshold are stored
    at FP8 E4M3 precision with per-row outlier scales.
    """
    if float(outlier_threshold) <= 0.0:
        raise ValueError(f"outlier_threshold must be > 0, got {outlier_threshold}")
    st = state_fp32.detach().to(torch.float32)
    orig_shape = tuple(st.shape)
    d_v = int(st.shape[-1])
    if d_v % 2 != 0:
        raise ValueError(f"LeapQuant requires even last dim D_v, got {d_v}")
    rows = st.reshape(-1, d_v)
    rms = torch.sqrt(torch.mean(rows * rows, dim=-1, keepdim=True) + 1e-12)
    clip_v = torch.clamp(rms * float(outlier_threshold), min=1e-8)
    base_scales = (clip_v / 7.0).squeeze(-1)

    outlier_mask = torch.abs(rows) > clip_v
    q4_signed = torch.round(torch.clamp(rows / base_scales.unsqueeze(-1), -7.0, 7.0)).to(torch.int32)
    q4_signed = torch.where(outlier_mask, torch.zeros_like(q4_signed), q4_signed)
    q4_u = (q4_signed + 8).to(torch.uint8)
    base_q4_packed = q4_u[:, 0::2] | (q4_u[:, 1::2] << 4)

    outlier_vals = torch.where(outlier_mask, rows, torch.zeros_like(rows))
    outlier_fp8, outlier_scales = gdn_state_to_h2_fp8(outlier_vals.unsqueeze(0).unsqueeze(0))
    outlier_fp8 = outlier_fp8.squeeze(0).squeeze(0)
    outlier_scales = outlier_scales.squeeze(0).squeeze(0)

    outlier_frac = float(outlier_mask.float().mean().item()) if outlier_mask.numel() > 0 else 0.0
    return {
        "orig_shape": orig_shape,
        "base_q4_packed": base_q4_packed,
        "base_scales": base_scales,
        "outlier_mask": outlier_mask,
        "outlier_fp8": outlier_fp8,
        "outlier_scales": outlier_scales,
        "outlier_fraction": outlier_frac,
        "effective_bpe": 4.0 + 8.0 * outlier_frac,
    }


def gdn_leapquant_decompress_state(payload: dict[str, Any]) -> torch.Tensor:
    """Reconstruct FP32 GDN state from :func:`gdn_leapquant_compress_state` payload."""
    orig_shape = payload["orig_shape"]
    q4_packed: torch.Tensor = payload["base_q4_packed"]
    base_scales: torch.Tensor = payload["base_scales"]
    outlier_mask: torch.Tensor = payload["outlier_mask"]
    outlier_fp8: torch.Tensor = payload["outlier_fp8"]
    outlier_scales: torch.Tensor = payload["outlier_scales"]

    lo = (q4_packed & 0x0F).to(torch.int32) - 8
    hi = ((q4_packed >> 4) & 0x0F).to(torch.int32) - 8
    q4_full = torch.stack([lo, hi], dim=-1).reshape(outlier_mask.shape).to(torch.float32)
    base_rec = q4_full * base_scales.unsqueeze(-1)

    out_rec = gdn_state_from_h2_fp8(
        outlier_fp8.unsqueeze(0).unsqueeze(0),
        outlier_scales.unsqueeze(0).unsqueeze(0),
    ).squeeze(0).squeeze(0)
    rec = torch.where(outlier_mask, out_rec, base_rec)
    return rec.reshape(orig_shape)


def gdn_flashqla_prefill_chunk_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked FlashQLA prefill reference matching sequential FP32 GDN recurrence.

    Args:
        q, k: ``[B, H, S, D_k]`` (already L2-normalized / scaled).
        v: ``[B, H, S, D_v]``.
        g: ``[B, H, S]`` log-decay (negative).
        beta: ``[B, H, S]`` update gate in ``(0, 1)``.
        state: ``[B, H, D_k, D_v]`` initial recurrent state.
        chunk_size: Chunk length (default 64).

    Returns:
        Tuple ``(out, final_state_fp32)`` where ``out`` has shape ``[B, H, S, D_v]``.
    """
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if q.is_cuda and state.is_cuda and cuda_ext.is_available():
        fn = getattr(cuda_ext.get_cuda_ext(), "mate_cuda_gdn_flashqla_prefill_chunk", None)
        if fn is not None and int(v.shape[-1]) <= 128:
            st = state.to(torch.float32).contiguous().clone()
            outs = []
            seq_len = int(q.shape[2])
            for start in range(0, seq_len, int(chunk_size)):
                end = min(seq_len, start + int(chunk_size))
                outs.append(
                    fn(
                        q[:, :, start:end, :],
                        k[:, :, start:end, :],
                        v[:, :, start:end, :],
                        g[:, :, start:end],
                        beta[:, :, start:end],
                        st,
                    )
                )
            return torch.cat(outs, dim=2).to(q.dtype), st

    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    g_f = g.to(torch.float32)
    b_f = beta.to(torch.float32)
    st = state.to(torch.float32).clone()
    bsz, n_h, seq_len, d_v = v_f.shape
    out = torch.empty((bsz, n_h, seq_len, d_v), dtype=torch.float32, device=q.device)

    for start in range(0, seq_len, int(chunk_size)):
        end = min(seq_len, start + int(chunk_size))
        for t in range(start, end):
            decay = torch.exp(g_f[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            st = st * decay
            kt = k_f[:, :, t, :]  # [B, H, D_k]
            qt = q_f[:, :, t, :]
            vt = v_f[:, :, t, :]
            bt = b_f[:, :, t].unsqueeze(-1)  # [B, H, 1]
            kv_mem = torch.einsum("bhkv,bhk->bhv", st, kt)
            delta = (vt - kv_mem) * bt
            st = st + torch.einsum("bhk,bhv->bhkv", kt, delta)
            out[:, :, t, :] = torch.einsum("bhkv,bhk->bhv", st, qt)

    return out.to(q.dtype), st


@dataclass
class LoopExecutionConfig:
    """Looped-transformer execution config (Inkling-2-Mini / Ouro / Huginn)."""

    loop_start: int = 0
    loop_end: int = 0
    num_loops: int = 1
    gate_rank: int = 64
    block_size: int = 6
    use_d_rel: bool = False
    d_rel: int = 0
    rel_extent: int = 1024
    rel_l2_clip: float = 8.0
    qk_l2_clip: float = 0.0
    log_scale_n_floor: int = 0
    log_scale_alpha: float = 0.0
    no_rope: bool = False
    use_sconv: bool = False
    use_dyn_conv4: bool = False
    residual_quant_loop_kv: bool = False

    @property
    def core_start(self) -> int:
        return self.loop_start

    @property
    def core_end(self) -> int:
        return self.loop_end

    @property
    def num_passes(self) -> int:
        return self.num_loops

    def total_visits(self, num_layers: int) -> int:
        core_len = max(0, self.loop_end - self.loop_start)
        return self.loop_start + core_len * self.num_loops + max(0, num_layers - self.loop_end)

    @classmethod
    def from_model_config(
        cls,
        cfg: Any,
        num_layers: int,
        override: "LoopExecutionConfig | dict[str, Any] | None" = None,
    ) -> "LoopExecutionConfig | None":
        if isinstance(override, cls):
            return override

        def _get_field(obj: Any, key: str, default: Any = None) -> Any:
            if obj is None:
                return default
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _has_field(obj: Any, key: str) -> bool:
            if obj is None:
                return False
            if isinstance(obj, dict):
                return key in obj and obj[key] is not None
            return hasattr(obj, key) and getattr(obj, key) is not None

        cfg_src = cfg
        if (
            not _has_field(cfg_src, "loop_config")
            and not _has_field(cfg_src, "num_passes")
            and not _has_field(cfg_src, "num_loops")
            and not _has_field(cfg_src, "num_recurrent_steps")
            and _has_field(cfg_src, "text_config")
        ):
            cfg_src = _get_field(cfg_src, "text_config")

        raw = override if isinstance(override, dict) else _get_field(cfg_src, "loop_config", None)
        if isinstance(raw, cls):
            return raw

        def _lookup(*keys: str, default: Any = None) -> Any:
            if isinstance(raw, dict):
                for k in keys:
                    if k in raw and raw[k] is not None:
                        return raw[k]
            for k in keys:
                if _has_field(cfg_src, k):
                    return _get_field(cfg_src, k)
            return default

        if isinstance(raw, dict):
            num_loops = int(raw.get("num_passes", raw.get("num_loops", raw.get("loops", 1))))
        else:
            raw_loops = _lookup("num_passes", "num_loops", "num_recurrent_steps", default=1)
            if not isinstance(raw_loops, int) or isinstance(raw_loops, bool):
                return None
            num_loops = int(raw_loops)

        if num_loops <= 1:
            return None

        l_start = int(_lookup("core_start", "loop_start", "start_layer", default=0))
        l_end = int(_lookup("core_end", "loop_end", "end_layer", default=num_layers))
        raw_d_rel = _lookup("d_rel", default=0)
        if isinstance(raw_d_rel, bool):
            d_rel_dim = 0
            default_use_d_rel = raw_d_rel
        else:
            d_rel_dim = int(raw_d_rel)
            default_use_d_rel = d_rel_dim > 0
        use_d_rel = bool(_lookup("use_d_rel", default=default_use_d_rel))
        default_no_rope = d_rel_dim > 0

        sconv_ks = _lookup("sconv_kernel_size", default=0)
        default_sconv = (
            isinstance(sconv_ks, (int, float))
            and not isinstance(sconv_ks, bool)
            and int(sconv_ks) > 1
        )
        use_sconv = bool(_lookup("use_sconv", "sconv", default=default_sconv))

        return cls(
            loop_start=max(0, min(l_start, num_layers)),
            loop_end=max(l_start, min(l_end, num_layers)),
            num_loops=num_loops,
            gate_rank=int(_lookup("gate_rank", default=64)),
            block_size=int(_lookup("block_size", "n_layers_per_attn_res_block", default=6)),
            use_d_rel=use_d_rel,
            d_rel=d_rel_dim,
            rel_extent=int(_lookup("rel_extent", default=1024)),
            rel_l2_clip=float(_lookup("rel_l2_clip", "rel_l2_clip_threshold", default=8.0)),
            qk_l2_clip=float(
                _lookup(
                    "qk_l2_clip",
                    "qk_l2_clip_threshold",
                    default=_INKLING_DEFAULT_QK_L2_CLIP if d_rel_dim > 0 else 0.0,
                )
            ),
            log_scale_n_floor=int(
                _lookup(
                    "log_scale_n_floor",
                    "log_scaling_n_floor",
                    default=8192 if d_rel_dim > 0 else 0,
                )
            ),
            log_scale_alpha=float(
                _lookup(
                    "log_scale_alpha",
                    "log_scaling_alpha",
                    default=0.1 if d_rel_dim > 0 else 0.0,
                )
            ),
            no_rope=bool(_lookup("no_rope", default=default_no_rope)),
            use_sconv=use_sconv,
            use_dyn_conv4=bool(_lookup("use_dyn_conv4", "dyn_conv4", default=False)),
            residual_quant_loop_kv=bool(_lookup("residual_quant_loop_kv", default=False)),
        )


def _residual_quant_2b_delta(base_kv: torch.Tensor, cur_kv: torch.Tensor) -> torch.Tensor:
    """2-bit symmetric inter-loop ResidualQuant delta compression: base + Q2(cur - base)."""
    delta = (cur_kv - base_kv).to(torch.float32)
    scale = delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 1.5
    q = torch.round((delta / scale) - 0.5).clamp(-2.0, 1.0) + 0.5
    return (base_kv.to(torch.float32) + q * scale).to(cur_kv.dtype)


def _ancestor_mask_to_tree_info(
    ancestor_mask: torch.Tensor | None,
    m: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (tree_mask [M, M] bool, parent_idx [M] int32, depths [M] int64)."""
    if ancestor_mask is None:
        idx = torch.arange(m, device=device, dtype=torch.long)
        tree_mask = idx.unsqueeze(0) <= idx.unsqueeze(1)
        parent_idx = torch.arange(-1, m - 1, device=device, dtype=torch.int32)
        return tree_mask, parent_idx, idx
    if ancestor_mask.ndim == 2:
        tree_mask = ancestor_mask.to(device=device, dtype=torch.bool)
    elif ancestor_mask.ndim == 1:
        bits = ancestor_mask.to(device=device, dtype=torch.int64).unsqueeze(1)
        shifts = torch.arange(m, device=device, dtype=torch.int64).unsqueeze(0)
        tree_mask = ((bits >> shifts) & 1).ne(0)
    else:
        raise ValueError(f"ancestor_mask must be 1D or 2D, got ndim={ancestor_mask.ndim}")
    depths = (tree_mask.to(torch.long).sum(dim=-1) - 1).clamp_min(0)
    idx_i32 = torch.arange(m, device=device, dtype=torch.int32)
    strict_lower = tree_mask & (idx_i32.unsqueeze(0) < idx_i32.unsqueeze(1))
    cand = torch.where(strict_lower, idx_i32.unsqueeze(0), torch.full_like(idx_i32.unsqueeze(0), -1))
    parent_idx = cand.max(dim=1).values.to(torch.int32)
    return tree_mask, parent_idx, depths


def _bool_tree_mask_to_bitmask(tree_mask: torch.Tensor) -> torch.Tensor:
    """Pack a [M, M] boolean ancestor mask into a [M] int32 bitmask tensor."""
    m = int(tree_mask.shape[0])
    shifts = torch.arange(m, device=tree_mask.device, dtype=torch.int32).unsqueeze(0)
    return (tree_mask.to(torch.int32) << shifts).sum(dim=-1).to(torch.int32).contiguous()


def is_hybrid_supported_model(model: Any) -> bool:
    """Return True for Qwen3.5/3.8, Gemma4Unified, Inkling-2-Mini, Hy4-Flash, or DeepSeek-V4.1."""
    if model is None:
        return False
    try:
        backbone, _, cfg = _unwrap_text_backbone(model)
    except Exception:
        return False
    layers = getattr(backbone, "layers", None)
    if not layers:
        return False
    mtype = str(getattr(cfg, "model_type", "")).lower()
    if any(
        k in mtype
        for k in (
            "qwen3_5",
            "qwen3_8",
            "qwen4_exp",
            "flash_next",
            "gemma4",
            "inkling",
            "ouro",
            "huginn",
            "hy4",
            "hy_v4",
            "deepseek",
        )
    ):
        return True
    if getattr(cfg, "loop_config", None) is not None:
        return True
    num_loops = getattr(cfg, "num_passes", getattr(cfg, "num_loops", 1))
    if isinstance(num_loops, int) and num_loops > 1:
        return True
    first = layers[0]
    return any(
        hasattr(first, attr)
        for attr in (
            "linear_attn",
            "layer_scalar",
            "sconv",
            "attn_hyper",
            "mlp_hyper",
            "block_attn_res",
            "cross_pass_ctrl",
            "moe",
        )
    )


# Exact Frontier MoE Building Blocks (Qwen3.8-Flash-Next & Hy4-Flash)


def apply_gdn_output_gate(
    out: torch.Tensor,
    norm_weight: torch.Tensor,
    z: torch.Tensor,
    *,
    norm_eps: float = 1e-6,
    output_gate_type: str = "silu",
) -> torch.Tensor:
    """Apply GDN plain-*w RMSNorm and output gate ('silu' or 'sigmoid').

    Preserves plain * w on linear_attn.norm.weight (never 1+w) even on qwen4_exp
    where all other RMSNorms use zero-centered (1+w).
    """
    out_f = out.to(torch.float32)
    inv_rms = torch.rsqrt((out_f * out_f).mean(dim=-1, keepdim=True) + float(norm_eps))
    wf = norm_weight.to(device=out_f.device, dtype=torch.float32)
    zf = z.to(device=out_f.device, dtype=torch.float32)
    gate_kind = str(output_gate_type).strip().lower()
    if gate_kind == "sigmoid":
        gate = torch.sigmoid(zf)
    elif gate_kind == "silu":
        gate = F.silu(zf)
    else:
        raise ValueError(f"unsupported GDN output_gate_type: {output_gate_type!r}")
    return out_f * inv_rms * wf * gate


def qwen4_gated_residual_read(
    streams: torch.Tensor,
    hc_norm_weight: torch.Tensor,
    input_mix_weight_down: torch.Tensor,
    input_mix_weight_up: torch.Tensor,
    block_inject_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact Qwen3.8-Flash-Next GatedResidual read: 4xD (1+w) RMSNorm -> W_down -> sigmoid(W_up) -> mean.

    Computes 4 independent per-stream zero-centered (1+w) RMSNorms over D, low-rank
    bottleneck lo = silu((W_down @ xn_flat) / C), elementwise gate = sigmoid(W_up @ lo),
    collapsed input mixed = (1/C) * sum_c(gate[c] * xn[c]), and optional scalar injection
    weights w_inj = 2 * sigmoid((W_inj @ xn_flat) / C).
    """
    if streams.ndim < 2:
        raise ValueError(f"streams must have shape [..., C, D], got {tuple(streams.shape)}")
    num_streams = int(streams.shape[-2])
    hidden = int(streams.shape[-1])
    prefix = streams.shape[:-2]

    sf = streams.to(torch.float32)
    inv_rms = torch.rsqrt((sf * sf).mean(dim=-1, keepdim=True) + float(eps))
    nw = hc_norm_weight.to(device=sf.device, dtype=torch.float32).view(
        *([1] * len(prefix)), num_streams, hidden
    )
    xn = sf * inv_rms * (1.0 + nw)
    xn_flat = xn.reshape(*prefix, num_streams * hidden)

    w_down = input_mix_weight_down.to(device=sf.device, dtype=torch.float32)
    w_up = input_mix_weight_up.to(device=sf.device, dtype=torch.float32)
    lo = F.silu(F.linear(xn_flat, w_down) / float(num_streams))
    gate = torch.sigmoid(F.linear(lo, w_up)).reshape(*prefix, num_streams, hidden)
    mixed = (gate * xn).mean(dim=-2)

    w_inj: torch.Tensor | None = None
    if block_inject_weight is not None:
        w_b = block_inject_weight.to(device=sf.device, dtype=torch.float32)
        w_inj = 2.0 * torch.sigmoid(F.linear(xn_flat, w_b) / float(num_streams))
    return mixed.to(dtype=streams.dtype), w_inj


def qwen4_gated_residual_scatter(
    streams: torch.Tensor,
    sublayer_out: torch.Tensor,
    w_inj: torch.Tensor,
) -> torch.Tensor:
    """Identity residual scatter for Qwen3.8-Flash-Next GatedResidual (no 4x4 M_res matrix)."""
    sf = streams.to(torch.float32)
    yf = sublayer_out.to(device=sf.device, dtype=torch.float32).unsqueeze(-2)
    wf = w_inj.to(device=sf.device, dtype=torch.float32).unsqueeze(-1)
    return (sf + yf * wf).to(dtype=streams.dtype)


def qwen4_gated_residual_final_mix(
    streams: torch.Tensor,
    hc_norm_weight: torch.Tensor,
    input_mix_weight_down: torch.Tensor,
    input_mix_weight_up: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Final hyper_connection_mixer for Qwen3.8-Flash-Next (feeds lm_head directly, no model.norm)."""
    mixed, _ = qwen4_gated_residual_read(
        streams,
        hc_norm_weight,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight=None,
        eps=eps,
    )
    return mixed


def hy4_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact HYV4FlashRMSNorm: FP32 normalize -> cast to input dtype -> plain * weight."""
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    normed = (xf * inv_rms).to(dtype=x.dtype)
    return normed * weight.to(device=x.device, dtype=x.dtype)


def hy4_ihc_read(
    streams: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_base: torch.Tensor,
    hc_scale: torch.Tensor,
    *,
    norm_eps: float = 1e-6,
    hc_eps: float = 0.0,
    hc_magnitude: float = 2.0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Hy4-Flash FP32 iHC read (unweighted RMSNorm -> sigmoid pre/post, no Sinkhorn)."""
    if streams.ndim < 2:
        raise ValueError(f"streams must have shape [..., C, D], got {tuple(streams.shape)}")
    num_streams = int(streams.shape[-2])
    hidden = int(streams.shape[-1])
    prefix = streams.shape[:-2]

    sf = streams.to(torch.float32)
    x_flat = sf.reshape(*prefix, num_streams * hidden)
    x_norm = x_flat * torch.rsqrt((x_flat * x_flat).mean(dim=-1, keepdim=True) + float(norm_eps))

    fn_f = hc_fn.to(device=sf.device, dtype=torch.float32)
    base_f = hc_base.to(device=sf.device, dtype=torch.float32).reshape(-1)
    scale_f = hc_scale.to(device=sf.device, dtype=torch.float32).reshape(-1)
    logits = F.linear(x_norm, fn_f)
    pre_logits = logits[..., :num_streams] * scale_f[0] + base_f[:num_streams]
    post_logits = logits[..., num_streams:] * scale_f[1] + base_f[num_streams:]

    pre_w = torch.sigmoid(pre_logits) + float(hc_eps)
    post_w = torch.sigmoid(post_logits) * float(hc_magnitude)
    collapsed = (pre_w.unsqueeze(-1) * sf).sum(dim=-2)
    dst_dtype = streams.dtype if out_dtype is None else out_dtype
    return collapsed.to(dtype=dst_dtype), post_w


def hy4_ihc_expand(
    streams: torch.Tensor,
    sublayer_out: torch.Tensor,
    post_w: torch.Tensor,
) -> torch.Tensor:
    """Exact Hy4-Flash FP32 identity residual expand (streams unchanged, no 4x4 matrix)."""
    sf = streams.to(torch.float32)
    yf = sublayer_out.to(device=sf.device, dtype=torch.float32).unsqueeze(-2)
    pw = post_w.to(device=sf.device, dtype=torch.float32).unsqueeze(-1)
    return sf + pw * yf


def hy4_hyper_head(
    streams: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    head_base: torch.Tensor | None = None,
    head_scale: torch.Tensor | float | None = None,
    norm_eps: float = 1e-6,
    final_norm_weight: torch.Tensor | None = None,
    final_norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """HYV4FlashHyperHead: FP32 4-stream collapse followed by optional plain final model.norm."""
    if streams.ndim < 2:
        raise ValueError(f"streams must have shape [..., C, D], got {tuple(streams.shape)}")
    num_streams = int(streams.shape[-2])
    hidden = int(streams.shape[-1])
    prefix = streams.shape[:-2]

    sf = streams.to(torch.float32)
    wf = head_weight.to(device=sf.device, dtype=torch.float32)
    if wf.ndim == 1:
        w = wf.view(*([1] * len(prefix)), num_streams, 1)
        collapsed = (w * sf).sum(dim=-2)
    elif wf.ndim == 2:
        x_flat = sf.reshape(*prefix, num_streams * hidden)
        x_norm = x_flat * torch.rsqrt((x_flat * x_flat).mean(dim=-1, keepdim=True) + float(norm_eps))
        logits = F.linear(x_norm, wf)
        if head_scale is not None:
            sc = (
                head_scale.to(device=sf.device, dtype=torch.float32)
                if isinstance(head_scale, torch.Tensor)
                else float(head_scale)
            )
            logits = logits * sc
        if head_base is not None:
            logits = logits + head_base.to(device=sf.device, dtype=torch.float32)
        w = torch.sigmoid(logits).unsqueeze(-1)
        collapsed = (w * sf).sum(dim=-2)
    else:
        raise ValueError(f"unsupported head_weight ndim={wf.ndim}")

    dst_dtype = streams.dtype if out_dtype is None else out_dtype
    out = collapsed.to(dtype=dst_dtype)
    if final_norm_weight is not None:
        out = hy4_rmsnorm(out, final_norm_weight, eps=final_norm_eps)
    return out


def hy4_clamped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
    is_routed: bool = True,
) -> torch.Tensor:
    """Hy4-Flash SwiGLU: clamp routed experts only (Layer-0 dense and shared experts unclamped)."""
    if is_routed and float(swiglu_limit) > 0.0:
        lim = float(swiglu_limit)
        gate = gate.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
    return F.silu(gate) * up


@dataclass
class DFly2DrafterHooks:
    """Hy4-Flash 5-layer DFly2 speculative drafter hooks (KV Share + Index Share).

    Shares target sparse MLA KV buffers by reference (0 extra KV VRAM) and reuses
    target compressed-indexer top-K indices (constant O(max_topk) cost to 1M ctx).
    Bypassed during prefill.
    """

    num_layers: int = 5
    target_sparse_layer_map: tuple[int, ...] = (0, 1, 2, 3, 4)
    bypass_prefill: bool = True
    max_topk: int = 2048

    def __post_init__(self) -> None:
        self._shared_kv: dict[int, Any] = {}
        self._shared_indices: dict[int, torch.Tensor] = {}

    def should_run(self, *, is_prefill: bool = False) -> bool:
        return not (is_prefill and self.bypass_prefill)

    def target_layer_for(self, drafter_layer_idx: int) -> int:
        idx = int(drafter_layer_idx)
        if not (0 <= idx < self.num_layers):
            raise IndexError(f"drafter_layer_idx={idx} out of range [0, {self.num_layers})")
        if idx < len(self.target_sparse_layer_map):
            return int(self.target_sparse_layer_map[idx])
        return idx

    def bind_target_kv(self, target_layer_idx: int, kv_cache: Any) -> None:
        self._shared_kv[int(target_layer_idx)] = kv_cache

    def get_shared_kv(self, drafter_layer_idx: int) -> Any:
        return self._shared_kv.get(self.target_layer_for(drafter_layer_idx))

    def publish_target_indices(self, target_layer_idx: int, topk_indices: torch.Tensor) -> None:
        if topk_indices.shape[-1] > self.max_topk:
            topk_indices = topk_indices[..., : self.max_topk]
        self._shared_indices[int(target_layer_idx)] = topk_indices

    def get_shared_indices(self, drafter_layer_idx: int) -> torch.Tensor | None:
        return self._shared_indices.get(self.target_layer_for(drafter_layer_idx))

    def clear_indices(self) -> None:
        self._shared_indices.clear()

    def extra_kv_bytes(self) -> int:
        return 0


def _apply_optional_proj(
    x: torch.Tensor,
    proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None,
) -> torch.Tensor:
    if proj is None:
        return x
    if isinstance(proj, torch.Tensor):
        w = proj.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w)
    return proj(x)


def _fwht_quantize_i8_cpu(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed FWHT + per-subspace symmetric INT8 quantization on CPU/GPU."""
    orig_prefix = x.shape[:-1]
    pad = int(padded_in)
    sub = int(subspace_dim)
    if (
        x.is_cuda
        and cuda_ext.is_available()
        and sub in (64, 128)
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        x_2d_c = x.reshape(-1, x.shape[-1])
        if not x_2d_c.is_contiguous():
            x_2d_c = x_2d_c.contiguous()
        m_c, d_c = int(x_2d_c.shape[0]), int(x_2d_c.shape[1])
        if pad > 0 and pad >= d_c and (pad % sub == 0):
            signs_c = signs_in.reshape(-1)[:pad]
            if signs_c.numel() == pad:
                if signs_c.device != x.device or signs_c.dtype not in (torch.int8, torch.float32):
                    sign_dt = signs_c.dtype if signs_c.dtype in (torch.int8, torch.float32) else torch.float32
                    signs_c = signs_c.to(device=x.device, dtype=sign_dt)
                if not signs_c.is_contiguous():
                    signs_c = signs_c.contiguous()
                q_3d, sc_3d = cuda_ext.bhsd_to_fwht_i8(
                    x_2d_c.view(1, 1, m_c, d_c), signs_c, pad, sub
                )
                n_groups = pad // sub
                return q_3d.reshape(*orig_prefix, pad), sc_3d.reshape(*orig_prefix, n_groups)
    x_2d = x.to(torch.float32).reshape(-1, x.shape[-1])
    m, d = int(x_2d.shape[0]), int(x_2d.shape[1])
    if pad > d:
        x_2d = F.pad(x_2d, (0, pad - d))
    signs = signs_in.reshape(-1)[:pad].to(device=x.device, dtype=torch.float32)
    x_rot = _fwht_torch_subspace(x_2d, signs, sub, inverse=False)
    n_groups = pad // sub
    xg = x_rot.reshape(m, n_groups, sub)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    active = amax > 1e-8
    scales = torch.where(active, amax / 127.0, torch.ones_like(amax))
    inv = torch.where(active, 127.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    q = torch.round(xg * inv).clamp(-127.0, 127.0).to(torch.int8).reshape(*orig_prefix, pad)
    return q.contiguous(), scales.squeeze(-1).reshape(*orig_prefix, n_groups).contiguous()


@dataclass
class _MoEBlockSpec:
    layer_idx: int
    raw_moe: nn.Module
    router: nn.Module
    num_experts: int
    top_k: int
    act_kind: int = 0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    routing_mode: int = 0
    router_bias: torch.Tensor | None = None
    route_scale: float = 1.0
    renorm: bool = True
    shared_expert: nn.Module | None = None
    shared_expert_gate: nn.Module | None = None
    latent_pre_proj: nn.Module | torch.Tensor | None = None
    latent_post_proj: nn.Module | torch.Tensor | None = None
    route_on_latent: bool = False
    offload_engine: DoorbellOffloadEngine | None = None
    offload_layer_id: int = 0
    trellis_slabs: dict[str, Any] | None = None
    nvfp4_slabs: dict[str, Any] | None = None
    mxfp8_slabs: dict[str, Any] | None = None
    slot_table: torch.Tensor | None = None
    slot_bits: torch.Tensor | None = None
    mixed_slot_table: bool = False
    deterministic_psr: bool = True
    routed_experts: Sequence[nn.Module] | None = None
    input_signs_in: torch.Tensor | None = None
    shared_gate_up_fused: _FusedTrellisLike | None = None
    shared_down_proj: nn.Module | None = None
    shared_act_fn: Any = None
    shared_uses_moe_signs: bool = False
    swiglu_limit: float = 0.0
    fused_router_gate_weight: torch.Tensor | None = None


def _pick_slab_key(slabs: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in slabs:
            return slabs[key]
    return None


def _call_grouped_native_moe(
    fn: Any,
    kind: str,
    x_lat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slabs: dict[str, Any],
    moe_spec: _MoEBlockSpec,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    sig = inspect.signature(fn)
    params = sig.parameters
    pos_names = [
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    opt_kwargs: dict[str, Any] = {}
    cand_kwargs: dict[str, Any] = {
        "act_kind": moe_spec.act_kind,
        "gate_cap": moe_spec.gate_cap,
        "up_cap": moe_spec.up_cap,
        "out_dtype": out_dtype,
        "deterministic_psr": moe_spec.deterministic_psr,
    }
    if moe_spec.slot_table is not None:
        cand_kwargs["slot_table"] = moe_spec.slot_table
    for k, v in cand_kwargs.items():
        if k in params:
            opt_kwargs[k] = v

    if len(pos_names) == 4 and pos_names[3] == "slabs":
        return fn(x_lat, topk_ids, topk_weights, slabs, **opt_kwargs)

    gu_w = _pick_slab_key(
        slabs, "w13_packed", "w13_fp8", "gate_up_packed", "gate_up_weight", "gate_up_u8", "gate_up_fp8"
    )
    gu_s = _pick_slab_key(slabs, "w13_scale", "gate_up_scales", "gate_up_scale")
    gu_s2 = _pick_slab_key(
        slabs,
        "w13_outer_scale",
        "gate_up_scale2",
        "gate_up_scale_2",
        "gate_up_scales2",
        "gate_up_global_scale",
    )
    dn_w = _pick_slab_key(
        slabs, "w2_packed", "w2_fp8", "down_packed", "down_weight", "down_u8", "down_fp8"
    )
    dn_s = _pick_slab_key(slabs, "w2_scale", "down_scales", "down_scale")
    dn_s2 = _pick_slab_key(
        slabs,
        "w2_outer_scale",
        "down_scale2",
        "down_scale_2",
        "down_scales2",
        "down_global_scale",
    )

    if kind == "nvfp4":
        if len(pos_names) >= 9:
            return fn(x_lat, topk_ids, topk_weights, gu_w, gu_s, gu_s2, dn_w, dn_s, dn_s2, **opt_kwargs)
        if "gate_up_scale2" in params:
            opt_kwargs["gate_up_scale2"] = gu_s2
        if "down_scale2" in params:
            opt_kwargs["down_scale2"] = dn_s2
        return fn(x_lat, topk_ids, topk_weights, gu_w, gu_s, dn_w, dn_s, **opt_kwargs)

    if len(pos_names) >= 9 and gu_s2 is not None and dn_s2 is not None:
        return fn(x_lat, topk_ids, topk_weights, gu_w, gu_s, gu_s2, dn_w, dn_s, dn_s2, **opt_kwargs)
    if "gate_up_scale2" in params and gu_s2 is not None:
        opt_kwargs["gate_up_scale2"] = gu_s2
    if "down_scale2" in params and dn_s2 is not None:
        opt_kwargs["down_scale2"] = dn_s2
    return fn(x_lat, topk_ids, topk_weights, gu_w, gu_s, dn_w, dn_s, **opt_kwargs)


@dataclass
class _HyperResSpec:
    mode: int
    num_branches: int = 4
    eps: float = 1e-6
    weight_offset: float = 0.0
    combine_after_update: bool = True
    # HYPER_GR4
    w_down: torch.Tensor | None = None
    w_up: torch.Tensor | None = None
    b_pre: torch.Tensor | None = None
    b_post: torch.Tensor | None = None
    b_res: torch.Tensor | None = None
    alpha_scales: torch.Tensor | None = None
    gate_act: int = 2
    # HYPER_IHC4
    phi_width: torch.Tensor | None = None
    phi_pre: torch.Tensor | None = None
    phi_post: torch.Tensor | None = None
    b_width: torch.Tensor | None = None
    sinkhorn_iters: int = 20
    sinkhorn_eps: float = 1e-6
    convex_pre: bool = True
    # HYPER_MEGA_MHC
    phi_all: torch.Tensor | None = None
    phi_rms_weight: torch.Tensor | None = None
    # HYPER_INKLING_CTRL (Block Attn Res + 4x rank-64 strict non-FMA controllers)
    q_proj: torch.Tensor | None = None
    key_norm_weight: torch.Tensor | None = None
    attn_scale: float = 1.0
    block_size: int = 6
    w_f_down: torch.Tensor | None = None
    w_f_up: torch.Tensor | None = None
    w_g_down: torch.Tensor | None = None
    w_g_up: torch.Tensor | None = None
    b_f_down: torch.Tensor | None = None
    b_f_up: torch.Tensor | None = None
    b_g_down: torch.Tensor | None = None
    b_g_up: torch.Tensor | None = None
    gate_rank: int = 64


def _resolve_hyper_mode(raw_mode: Any) -> int:
    if isinstance(raw_mode, int):
        return raw_mode
    s = str(raw_mode).strip().lower()
    mapping = {
        "gr4": HYPER_GR4,
        "hyper_gr4": HYPER_GR4,
        "ihc4": HYPER_IHC4,
        "hyper_ihc4": HYPER_IHC4,
        "mega_mhc": HYPER_MEGA_MHC,
        "hyper_mega_mhc": HYPER_MEGA_MHC,
        "mhc": HYPER_MEGA_MHC,
        "inkling": HYPER_INKLING_CTRL,
        "inkling_ctrl": HYPER_INKLING_CTRL,
        "hyper_inkling_ctrl": HYPER_INKLING_CTRL,
    }
    if s in mapping:
        return mapping[s]
    raise ValueError(f"unsupported hyper_res mode: {raw_mode!r}")


def _to_dev_opt(t: Any, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if not isinstance(t, torch.Tensor):
        return None
    if dtype is None:
        return t.detach().to(device=device).contiguous()
    return t.detach().to(device=device, dtype=dtype).contiguous()


def _parse_csa2_mode(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, str):
        key = val.strip().lower()
        mapping = {
            "none": CSA2_FULL,
            "dense": CSA2_FULL,
            "full": CSA2_FULL,
            "reindex": CSA2_REINDEX,
            "hytopk": CSA2_REINDEX,
            "indexpool": CSA2_REINDEX,
            "csa2": CSA2_REINDEX,
            "reuse": CSA2_REUSE,
        }
        if key in mapping:
            return mapping[key]
        return int(key)
    return CSA2_REINDEX


def _extract_hyper_spec(
    mod: Any,
    device: torch.device,
    dtype: torch.dtype,
    default_block_size: int = 6,
    default_gate_rank: int = 64,
) -> _HyperResSpec | None:
    if mod is None:
        return None
    if isinstance(mod, _HyperResSpec):
        return mod
    raw_mode = getattr(mod, "mode", getattr(mod, "hyper_mode", None))
    if raw_mode is None:
        if hasattr(mod, "w_down") and hasattr(mod, "w_up"):
            raw_mode = HYPER_GR4
        elif hasattr(mod, "phi_width") and hasattr(mod, "phi_pre"):
            raw_mode = HYPER_IHC4
        elif hasattr(mod, "phi_all"):
            raw_mode = HYPER_MEGA_MHC
        elif hasattr(mod, "w_f_down") or hasattr(mod, "q_proj"):
            raw_mode = HYPER_INKLING_CTRL
        else:
            return None
    mode = _resolve_hyper_mode(raw_mode)
    eps = float(getattr(mod, "eps", 1e-6))
    w_off = float(getattr(mod, "weight_offset", 0.0))
    combine_after = bool(getattr(mod, "combine_after_update", True))

    if mode == HYPER_GR4:
        b_pre = _to_dev_opt(getattr(mod, "b_pre", None), device)
        n_br = int(getattr(mod, "num_branches", b_pre.numel() if b_pre is not None else 4))
        return _HyperResSpec(
            mode=HYPER_GR4,
            num_branches=n_br,
            eps=eps,
            weight_offset=w_off,
            combine_after_update=combine_after,
            w_down=_to_dev_opt(getattr(mod, "w_down", None), device, dtype),
            w_up=_to_dev_opt(getattr(mod, "w_up", None), device, dtype),
            b_pre=_to_dev_opt(getattr(mod, "b_pre", None), device, torch.float32),
            b_post=_to_dev_opt(getattr(mod, "b_post", None), device, torch.float32),
            b_res=_to_dev_opt(getattr(mod, "b_res", None), device, torch.float32),
            alpha_scales=_to_dev_opt(getattr(mod, "alpha_scales", None), device, torch.float32),
            gate_act=int(getattr(mod, "gate_act", 2)),
        )
    if mode == HYPER_IHC4:
        b_pre = _to_dev_opt(getattr(mod, "b_pre", None), device)
        n_br = int(getattr(mod, "num_branches", b_pre.numel() if b_pre is not None else 4))
        return _HyperResSpec(
            mode=HYPER_IHC4,
            num_branches=n_br,
            eps=eps,
            weight_offset=w_off,
            combine_after_update=combine_after,
            phi_width=_to_dev_opt(getattr(mod, "phi_width", None), device, dtype),
            phi_pre=_to_dev_opt(getattr(mod, "phi_pre", None), device, dtype),
            phi_post=_to_dev_opt(getattr(mod, "phi_post", None), device, dtype),
            b_width=_to_dev_opt(getattr(mod, "b_width", None), device, torch.float32),
            b_pre=_to_dev_opt(getattr(mod, "b_pre", None), device, torch.float32),
            b_post=_to_dev_opt(getattr(mod, "b_post", None), device, torch.float32),
            alpha_scales=_to_dev_opt(getattr(mod, "alpha_scales", None), device, torch.float32),
            sinkhorn_iters=int(getattr(mod, "sinkhorn_iters", 20)),
            sinkhorn_eps=float(getattr(mod, "sinkhorn_eps", 1e-6)),
            convex_pre=bool(getattr(mod, "convex_pre", True)),
        )
    if mode == HYPER_MEGA_MHC:
        b_pre = _to_dev_opt(getattr(mod, "b_pre", None), device)
        n_br = int(getattr(mod, "num_branches", b_pre.numel() if b_pre is not None else 4))
        return _HyperResSpec(
            mode=HYPER_MEGA_MHC,
            num_branches=n_br,
            eps=eps,
            weight_offset=w_off,
            combine_after_update=combine_after,
            phi_all=_to_dev_opt(getattr(mod, "phi_all", None), device, dtype),
            b_pre=_to_dev_opt(getattr(mod, "b_pre", None), device, torch.float32),
            b_post=_to_dev_opt(getattr(mod, "b_post", None), device, torch.float32),
            b_res=_to_dev_opt(getattr(mod, "b_res", None), device, torch.float32),
            alpha_scales=_to_dev_opt(getattr(mod, "alpha_scales", None), device, torch.float32),
            phi_rms_weight=_to_dev_opt(getattr(mod, "phi_rms_weight", None), device, torch.float32),
            sinkhorn_iters=int(getattr(mod, "sinkhorn_iters", 20)),
            sinkhorn_eps=float(getattr(mod, "sinkhorn_eps", 1e-6)),
        )
    return _HyperResSpec(
        mode=HYPER_INKLING_CTRL,
        num_branches=1,
        eps=eps,
        weight_offset=w_off,
        q_proj=_to_dev_opt(getattr(mod, "q_proj", None), device, torch.float32),
        key_norm_weight=_to_dev_opt(getattr(mod, "key_norm_weight", None), device, torch.float32),
        attn_scale=float(getattr(mod, "attn_scale", 1.0)),
        block_size=int(getattr(mod, "block_size", default_block_size)),
        w_f_down=_to_dev_opt(getattr(mod, "w_f_down", None), device, torch.float32),
        w_f_up=_to_dev_opt(getattr(mod, "w_f_up", None), device, torch.float32),
        w_g_down=_to_dev_opt(getattr(mod, "w_g_down", None), device, torch.float32),
        w_g_up=_to_dev_opt(getattr(mod, "w_g_up", None), device, torch.float32),
        b_f_down=_to_dev_opt(getattr(mod, "b_f_down", None), device, torch.float32),
        b_f_up=_to_dev_opt(getattr(mod, "b_f_up", None), device, torch.float32),
        b_g_down=_to_dev_opt(getattr(mod, "b_g_down", None), device, torch.float32),
        b_g_up=_to_dev_opt(getattr(mod, "b_g_up", None), device, torch.float32),
        gate_rank=int(getattr(mod, "gate_rank", default_gate_rank)),
    )


def _extract_moe_spec(
    layer: Any,
    layer_idx: int,
    device: torch.device,
    offload_engine: DoorbellOffloadEngine | None = None,
) -> _MoEBlockSpec | None:
    mlp = (
        getattr(layer, "moe", None)
        or getattr(layer, "block_sparse_moe", None)
        or getattr(layer, "mlp", None)
    )
    if mlp is None:
        return None
    is_trellis_moe = isinstance(mlp, TrellisMoEBlock)
    router = getattr(mlp, "router", None) or getattr(mlp, "gate", None)
    experts = getattr(mlp, "routed_experts", None) or getattr(mlp, "experts", None)
    trellis_slabs_attr = getattr(mlp, "trellis_slabs", None)
    nvfp4_slabs = getattr(mlp, "nvfp4_slabs", None)
    mxfp8_slabs = getattr(mlp, "mxfp8_slabs", None)
    has_slabs = (
        trellis_slabs_attr is not None
        or nvfp4_slabs is not None
        or mxfp8_slabs is not None
    )
    if not is_trellis_moe and (router is None or (experts is None and not has_slabs)):
        return None
    assert router is not None

    num_experts = int(getattr(mlp, "num_experts", getattr(router, "out_features", len(experts) if experts else 0)))
    top_k = int(getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", 2)))

    raw_act = getattr(mlp, "act_kind", None)
    if raw_act is None:
        act_name = str(getattr(mlp, "act_type", getattr(mlp, "hidden_act", "silu"))).strip().lower()
        act_kind = {"silu": 0, "swiglu": 0, "gelu": 1, "geglu": 1, "situ": 2, "situ_clamp": 2, "situ_tanh": 3}.get(
            act_name, 0
        )
    else:
        act_kind = int(raw_act)

    router_bias = getattr(mlp, "router_bias", getattr(mlp, "e_score_correction_bias", None))
    if isinstance(router_bias, torch.Tensor):
        router_bias = router_bias.detach().to(device=device, dtype=torch.float32).contiguous()
    else:
        router_bias = None

    raw_rmode = getattr(mlp, "routing_mode", None)
    if raw_rmode is None:
        sfunc = str(getattr(mlp, "scoring_func", "")).strip().lower()
        routing_mode = 1 if (sfunc == "sigmoid" or router_bias is not None) else 0
    else:
        routing_mode = int(raw_rmode)

    slabs: dict[str, Any] | None = None
    slot_table: torch.Tensor | None = None
    slot_bits: torch.Tensor | None = None
    input_signs_in: torch.Tensor | None = None
    if is_trellis_moe:
        cache = mlp._ensure_psr_cache(device)
        if cache is not None and cache.slabs is not None:
            slabs = cache.slabs
            slot_table = cache.slot_table.to(device=device)
            sb = slabs.get("slot_bits")
            if isinstance(sb, torch.Tensor):
                slot_bits = sb.to(device=device)
            input_signs_in = slabs.get("input_signs_in")
    elif trellis_slabs_attr is not None:
        slabs = trellis_slabs_attr
        st = getattr(mlp, "slot_table", None)
        if isinstance(st, torch.Tensor):
            slot_table = st.to(device=device)
        sb = getattr(mlp, "slot_bits", None)
        if isinstance(sb, torch.Tensor):
            slot_bits = sb.to(device=device)
        inp_s = getattr(mlp, "input_signs_in", None)
        if isinstance(inp_s, torch.Tensor):
            input_signs_in = inp_s.to(device=device)
        elif slabs is not None and "input_signs_in" in slabs:
            input_signs_in = slabs["input_signs_in"].to(device=device)
    else:
        st = getattr(mlp, "slot_table", None)
        if isinstance(st, torch.Tensor):
            slot_table = st.to(device=device)

    eff_offload = getattr(mlp, "_offload_engine", getattr(mlp, "offload_engine", None))
    eff_offload_lid = int(getattr(mlp, "_offload_layer_id", getattr(mlp, "offload_layer_id", layer_idx)))
    if eff_offload is None and offload_engine is not None:
        eff_offload = offload_engine
        eff_offload_lid = int(layer_idx)

    shared_exp = getattr(mlp, "shared_expert", getattr(mlp, "shared_experts", None))
    shared_gu_fused: _FusedTrellisLike | None = None
    shared_down: nn.Module | None = None
    shared_act: Any = None
    shared_uses_moe_signs = False
    if (
        shared_exp is not None
        and hasattr(shared_exp, "gate_proj")
        and hasattr(shared_exp, "up_proj")
        and hasattr(shared_exp, "down_proj")
    ):
        sh_sibs = (shared_exp.gate_proj, shared_exp.up_proj)
        shared_gu_fused = _try_fuse_siblings(sh_sibs)
        if shared_gu_fused is not None:
            shared_down = shared_exp.down_proj
            shared_act = getattr(shared_exp, "act_fn", F.silu)
            if (
                slabs is not None
                and input_signs_in is not None
                and getattr(mlp, "latent_pre_proj", None) is None
                and shared_gu_fused.padded_in == int(slabs["padded_in"])
                and shared_gu_fused.subspace_dim == int(slabs["subspace_dim"])
                and torch.equal(
                    shared_gu_fused.signs_in.detach().cpu(),
                    input_signs_in.detach().cpu(),
                )
            ):
                shared_uses_moe_signs = True

    shared_exp_gate = getattr(mlp, "shared_expert_gate", None)
    route_on_latent = bool(getattr(mlp, "route_on_latent", False))
    fused_rg_weight: torch.Tensor | None = None
    if (
        not route_on_latent
        and isinstance(router, nn.Linear)
        and isinstance(shared_exp_gate, nn.Linear)
        and router.bias is None
        and shared_exp_gate.bias is None
        and router.weight.ndim == 2
        and shared_exp_gate.weight.ndim == 2
        and int(router.weight.shape[0]) == num_experts
        and int(router.weight.shape[1]) == int(shared_exp_gate.weight.shape[1])
        and router.weight.dtype == shared_exp_gate.weight.dtype
        and router.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        rw = router.weight.detach()
        gw = shared_exp_gate.weight.detach()
        fused_rg_weight = torch.cat(
            (rw.to(device=device), gw.to(device=device)), dim=0
        ).contiguous()
        if rw.device == device and gw.device == device:
            router.weight.data = fused_rg_weight[:num_experts]
            shared_exp_gate.weight.data = fused_rg_weight[num_experts:]

    return _MoEBlockSpec(
        layer_idx=int(layer_idx),
        raw_moe=mlp,
        router=router,
        num_experts=num_experts,
        top_k=top_k,
        act_kind=act_kind,
        gate_cap=float(getattr(mlp, "gate_cap", 4.0)),
        up_cap=float(getattr(mlp, "up_cap", 25.0)),
        routing_mode=routing_mode,
        router_bias=router_bias,
        route_scale=float(getattr(mlp, "route_scale", getattr(mlp, "routed_scaling_factor", 1.0))),
        renorm=bool(getattr(mlp, "renorm", getattr(mlp, "norm_topk_prob", True))),
        shared_expert=shared_exp,
        shared_expert_gate=shared_exp_gate,
        latent_pre_proj=getattr(mlp, "latent_pre_proj", None),
        latent_post_proj=getattr(mlp, "latent_post_proj", None),
        route_on_latent=route_on_latent,
        offload_engine=eff_offload,
        offload_layer_id=eff_offload_lid,
        trellis_slabs=slabs,
        nvfp4_slabs=nvfp4_slabs,
        mxfp8_slabs=mxfp8_slabs,
        slot_table=slot_table,
        slot_bits=slot_bits,
        mixed_slot_table=bool(getattr(mlp, "mixed_slot_table", False)),
        deterministic_psr=bool(getattr(mlp, "deterministic_psr", True)),
        routed_experts=experts,
        input_signs_in=input_signs_in,
        shared_gate_up_fused=shared_gu_fused,
        shared_down_proj=shared_down,
        shared_act_fn=shared_act,
        shared_uses_moe_signs=shared_uses_moe_signs,
        swiglu_limit=float(getattr(mlp, "swiglu_limit", 0.0) or 0.0),
        fused_router_gate_weight=fused_rg_weight,
    )


@dataclass
class _GDNLayerSpec:
    layer_idx: int
    input_layernorm: nn.Module
    post_attention_layernorm: nn.Module
    in_norm_params: tuple[torch.Tensor, float, float] | None
    post_attn_norm_params: tuple[torch.Tensor, float, float] | None
    in_norm_fast: tuple[torch.Tensor, float] | None
    in_proj_qkv: nn.Module
    in_proj_z: nn.Module
    in_proj_a: nn.Module
    in_proj_b: nn.Module
    qkvz_fused: _FusedTrellisLike | None
    ab_weight: torch.Tensor  # [2 * num_v_heads, hidden_size]
    ab_out_buf: torch.Tensor  # [1, 2 * num_v_heads] pre-allocated M=1 output
    conv_weight: torch.Tensor  # [conv_dim, K]
    conv_bias: torch.Tensor | None
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    gdn_norm_weight: torch.Tensor
    gdn_norm_eps: float
    out_proj: nn.Module
    out_is_trellis: bool
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_dim: int
    conv_kernel_size: int
    gate_proj: nn.Module | None
    up_proj: nn.Module | None
    down_proj: nn.Module | None
    gate_up_fused: _FusedTrellisLike | None
    act_fn: Any
    is_silu: bool
    down_is_trellis: bool
    raw_linear_attn: nn.Module
    ab_w_rot_i8: torch.Tensor | None = None  # [num_v_heads, 2, hidden_size] int8
    ab_row_sc: torch.Tensor | None = None  # [num_v_heads, 2] float32
    ab_subspace_dim: int = 0
    moe: _MoEBlockSpec | None = None
    pre_attn_hyper: _HyperResSpec | None = None
    post_attn_hyper: _HyperResSpec | None = None
    output_gate_type: str = "silu"


def _extract_scaleless_rmsnorm_eps(norm: nn.Module | None, head_dim: int, device: torch.device, dtype: torch.dtype) -> float | None:
    """Detect weightless RMSNorm (e.g. Gemma 4 / Inkling v_norm) and return eps."""
    if norm is None:
        return None
    if getattr(norm, "weight", None) is not None:
        return None
    eps_raw = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if not isinstance(eps_raw, (int, float)):
        return None
    eps = float(eps_raw)
    try:
        with torch.no_grad():
            probe = torch.linspace(-1.25, 1.75, head_dim, device=device, dtype=dtype).view(1, 1, 1, head_dim)
            out = norm(probe)
            ref = F.rms_norm(probe, (head_dim,), None, eps)
            if float((out.float() - ref.float()).abs().max().item()) <= 2e-2:
                return eps
    except Exception:
        return None
    return None


def _make_eff_rmsnorm_weight(
    params: tuple[torch.Tensor, float, float] | None,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, float] | None:
    if params is None:
        return None
    w, eps, off = params
    eff = (w.detach().to(torch.float32) + off).to(dtype).contiguous()
    return eff, float(eps)


@dataclass
class _AttnLayerSpec:
    layer_idx: int
    kv_slot_idx: int
    input_layernorm: nn.Module
    post_attention_layernorm: nn.Module
    pre_feedforward_layernorm: nn.Module | None
    post_feedforward_layernorm: nn.Module | None
    in_norm_params: tuple[torch.Tensor, float, float] | None
    post_attn_norm_params: tuple[torch.Tensor, float, float] | None
    pre_ffn_norm_params: tuple[torch.Tensor, float, float] | None
    post_ffn_norm_params: tuple[torch.Tensor, float, float] | None
    post_attn_fast: tuple[torch.Tensor, float] | None
    post_ffn_fast: tuple[torch.Tensor, float] | None
    has_gemma_norms: bool
    layer_scalar: torch.Tensor | None
    q_proj: nn.Module | None
    k_proj: nn.Module | None
    v_proj: nn.Module | None
    o_proj: nn.Module
    qkv_fused: _FusedTrellisLike | None
    q_norm: nn.Module | None
    k_norm: nn.Module | None
    v_norm: nn.Module | None
    q_norm_params: tuple[torch.Tensor, float, float] | None
    k_norm_params: tuple[torch.Tensor, float, float] | None
    q_norm_fast: tuple[torch.Tensor, float] | None
    k_norm_fast: tuple[torch.Tensor, float] | None
    v_norm_eps: float | None
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    has_attn_gate: bool  # Qwen3_5Attention: q_proj emits [q, gate]
    k_eq_v: bool  # Gemma4 global attention: v_proj is None, V = v_norm(k_raw)
    sliding_window: int | None
    cos_cache: torch.Tensor | None
    sin_cache: torch.Tensor | None
    gate_proj: nn.Module | None
    up_proj: nn.Module | None
    down_proj: nn.Module | None
    gate_up_fused: _FusedTrellisLike | None
    act_fn: Any
    is_silu: bool
    is_gelu_tanh: bool
    down_is_trellis: bool
    o_is_trellis: bool
    skip_o_fwht: bool = False
    het_r4_cache: StaticR4KVCache | None = None
    het_r4_slot: int = -1
    d_rel: Any = None
    sconv: nn.Module | None = None
    # Inkling-2-Mini extensions
    is_inkling_attn: bool = False
    no_rope: bool = False
    q_rel_proj: nn.Module | None = None
    rel_table: torch.Tensor | None = None
    d_rel_dim: int = 0
    rel_extent: int = 1024
    rel_l2_clip: float = 8.0
    qk_l2_clip: float = 0.0
    sink_logit: torch.Tensor | None = None
    attn_gate_proj: nn.Module | None = None
    log_scale_n_floor: int = 0
    log_scale_alpha: float = 0.0
    dyn_conv4_k_proj: nn.Module | None = None
    dyn_conv4_v_proj: nn.Module | None = None
    dyn_conv4_k_taps: torch.Tensor | None = None
    dyn_conv4_v_taps: torch.Tensor | None = None
    dyn_conv4_k_bias: torch.Tensor | None = None
    dyn_conv4_v_bias: torch.Tensor | None = None
    dyn_conv4_residual: bool = False
    block_attn_res: _HyperResSpec | None = None
    cross_pass_ctrl: _HyperResSpec | None = None
    inkling_fused_in_proj: tuple[torch.Tensor, tuple[int, int, int, int, int]] | None = None
    # Sparse QSA (Qwen3.8-Flash-Next)
    is_sparse_qsa: bool = False
    sparse_slot_idx: int = -1
    q_idx_proj: nn.Module | None = None
    k_idx_proj: nn.Module | None = None
    idx_weights_proj: nn.Module | None = None
    h_idx_q: int = 4
    h_idx_k: int = 1
    d_idx: int = 64
    csa2_mode: int = CSA2_REINDEX
    # MLA IndexPool / CSA2 FP4 Latent KV (Hy4-Flash / DeepSeek-V4.1)
    is_mla: bool = False
    mla_slot_idx: int = -1
    mla_d_c: int = 0
    mla_d_rope: int = 0
    q_nope_proj: nn.Module | None = None
    q_pe_proj: nn.Module | None = None
    c_kv_proj: nn.Module | None = None
    k_pe_proj: nn.Module | None = None
    kv_a_norm: nn.Module | None = None
    v_up_proj: nn.Module | None = None
    mla_q_idx_proj: nn.Module | None = None
    mla_q_pe_idx_proj: nn.Module | None = None
    # Unified frontier FFN & Hyper-Residual
    moe: _MoEBlockSpec | None = None
    pre_attn_hyper: _HyperResSpec | None = None
    post_attn_hyper: _HyperResSpec | None = None


def _is_dense_biasfree_linear(mod: Any) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and isinstance(mod.weight, torch.Tensor)
        and mod.weight.ndim == 2
        and mod.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def _try_fuse_inkling_in_proj(
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    attn_gate_proj: Any,
    q_rel_proj: Any,
) -> tuple[torch.Tensor, tuple[int, int, int, int, int]] | None:
    """Pack Inkling Q/gate/q_rel/K/V weights into one contiguous matrix with zero extra VRAM.

    Individual nn.Linear.weight parameters are rebound as contiguous row-slice views into
    the single fused weight tensor so both fused pass-0 projection and separate per-branch
    controller projections on passes 1..2 share the exact same storage.
    """
    if not (
        _is_dense_biasfree_linear(q_proj)
        and _is_dense_biasfree_linear(k_proj)
        and _is_dense_biasfree_linear(v_proj)
    ):
        return None
    base_in = int(q_proj.in_features)
    base_dtype = q_proj.weight.dtype
    base_dev = q_proj.weight.device
    for mod in (k_proj, v_proj):
        if (
            int(mod.in_features) != base_in
            or mod.weight.dtype != base_dtype
            or mod.weight.device != base_dev
        ):
            return None

    use_gate = (
        attn_gate_proj is not None
        and _is_dense_biasfree_linear(attn_gate_proj)
        and int(attn_gate_proj.in_features) == base_in
        and attn_gate_proj.weight.dtype == base_dtype
        and attn_gate_proj.weight.device == base_dev
    )
    use_q_rel = (
        q_rel_proj is not None
        and _is_dense_biasfree_linear(q_rel_proj)
        and int(q_rel_proj.in_features) == base_in
        and q_rel_proj.weight.dtype == base_dtype
        and q_rel_proj.weight.device == base_dev
    )

    ordered: list[nn.Linear] = [q_proj]
    if use_gate:
        ordered.append(attn_gate_proj)
    if use_q_rel:
        ordered.append(q_rel_proj)
    ordered.append(k_proj)
    ordered.append(v_proj)
    if len({id(m) for m in ordered}) != len(ordered):
        return None

    d_q = int(q_proj.out_features)
    d_g = int(attn_gate_proj.out_features) if use_gate else 0
    d_r = int(q_rel_proj.out_features) if use_q_rel else 0
    d_k = int(k_proj.out_features)
    d_v = int(v_proj.out_features)

    with torch.no_grad():
        fused_w = cat_or_reuse_contiguous([m.weight for m in ordered])
        off = 0
        for mod in ordered:
            rows = int(mod.out_features)
            mod.weight.data = fused_w[off : off + rows]
            off += rows
    return fused_w, (d_q, d_g, d_r, d_k, d_v)


class HybridFastDecodeRunner:
    """Unified CUDA-Graph-accelerated runner for frontier hybrid, MoE, and looped architectures."""

    gdn_corrx0_enabled: bool = True
    _gdn_rec_states: tuple[()] = ()
    _gdn_ckpt_dirty_from_m1: bool = False
    _gdn_conv_dirty_from_ckpt: bool = False
    _gdn_conv_seq_len: int = 0

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any = None,
        max_seq_len: int = 4096,
        kv_mode: str = "e8",
        e8_rate: str = "3.375",
        r4_rate: str = "r4v4",
        use_cuda_graph: bool = True,
        fuse_projections: bool = True,
        seed: int = 0,
        replay_window: int = 16,
        gdn_state_fp8: bool = False,
        pace_clip_alpha: float = 0.0,
        pin_embed_tokens: bool = False,
        loop_config: LoopExecutionConfig | dict[str, Any] | None = None,
        gdn_state_dtype: str = "auto",
        max_batch_size: int = 1,
        gdn_state_mode: str = "auto",
        use_screened_head: bool | None = None,
        screened_head_coarse_bits: int = 2,
        engram_engine: EngramPrefetchEngine | None = None,
        engram_layer_ids: Sequence[int] | None = None,
        offload_engine: DoorbellOffloadEngine | None = None,
        kv_tier: str = "vram",
        sparse_page_size: int = 4,
        sparse_top_k_blocks: int = 512,
        sparse_n_sink_blocks: int = 4,
        sparse_n_local_blocks: int = 32,
        draft_model: str | Any | None = None,
        draft_bits: int | None = None,
        mla_kv_mode: str = "fp4",
        mla_raq_high_ratio: float = 0.25,
        mla_mli_concurrent_indexer: bool = False,
        mla_indexcache_reuse_interval: int = 1,
        gdn_corrx0_enabled: bool | None = None,
        gdn_flashqla_prefill: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = max(1, int(max_batch_size))
        self.kv_mode = kv_mode
        self.e8_rate = e8_rate
        self.r4_rate = r4_rate
        self.kv_tier = kv_tier
        self.seed = int(seed)
        self.replay_window = max(1, int(replay_window))
        self.pace_clip_alpha = float(pace_clip_alpha)
        self.pin_embed_tokens = bool(pin_embed_tokens)
        self.mla_kv_mode = str(mla_kv_mode).strip().lower()
        self.mla_raq_high_ratio = float(mla_raq_high_ratio)
        self.mla_mli_concurrent_indexer = bool(mla_mli_concurrent_indexer)
        self.mla_indexcache_reuse_interval = max(1, int(mla_indexcache_reuse_interval))
        if gdn_corrx0_enabled is None:
            self.gdn_corrx0_enabled = os.environ.get("MATE_GDN_CORRX0", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
        else:
            self.gdn_corrx0_enabled = bool(gdn_corrx0_enabled)
        self.gdn_flashqla_prefill = bool(gdn_flashqla_prefill)

        backbone, lm_head, config = _unwrap_text_backbone(model)
        self._backbone = backbone
        self._embed_tokens: nn.Module = backbone.embed_tokens
        self._norm: nn.Module = backbone.norm
        self._lm_head: nn.Module = lm_head
        self._config = config
        self.loop_config = LoopExecutionConfig.from_model_config(
            config, len(backbone.layers), override=loop_config
        )

        embed_w = getattr(self._embed_tokens, "weight", None)
        self.device = embed_w.device if isinstance(embed_w, torch.Tensor) else next(model.parameters()).device
        self.dtype = embed_w.dtype if isinstance(embed_w, torch.Tensor) else torch.bfloat16

        # Auto-select GDN state precision: H2-FP8 for B >= 16 or explicit FP8,
        # BF16-SR for CUDA B < 16, FP32 on CPU default or explicit fp32.
        mode_arg = str(gdn_state_mode).strip().lower()
        gdn_st_arg = str(gdn_state_dtype).strip().lower()
        if gdn_st_arg == "auto":
            gdn_st_env = os.environ.get("MATE_GDN_STATE_DTYPE", "").strip().lower()
            if gdn_st_env:
                gdn_st_arg = gdn_st_env

        self._gdn_dual_fp8_fp32: bool = False
        if mode_arg in ("dual_fp8_fp32", "replayssm_dual", "3"):
            self._gdn_dual_fp8_fp32 = True
            self.gdn_state_fp8 = True
            self._gdn_state_mode = GDN_STATE_DUAL_FP8_FP32
            self._gdn_state_dtype = torch.float32
        elif mode_arg in ("damp", "4"):
            self.gdn_state_fp8 = False
            self._gdn_state_mode = GDN_STATE_DAMP
            self._gdn_state_dtype = torch.float32
        elif mode_arg in ("leapquant", "5"):
            self.gdn_state_fp8 = False
            self._gdn_state_mode = GDN_STATE_LEAPQUANT
            self._gdn_state_dtype = torch.float32
        elif bool(gdn_state_fp8) or mode_arg in ("h2_fp8", "fp8", "2") or (
            mode_arg == "auto" and self.max_batch_size >= 16
        ):
            self.gdn_state_fp8 = True
            self._gdn_state_mode = GDN_STATE_H2_FP8
            self._gdn_state_dtype = torch.float32
        elif mode_arg in ("bf16_sr", "bf16", "1") or gdn_st_arg in ("bf16", "bfloat16"):
            self.gdn_state_fp8 = False
            self._gdn_state_mode = GDN_STATE_BF16_SR
            self._gdn_state_dtype = torch.bfloat16
        elif mode_arg in ("fp32", "float32", "0") or gdn_st_arg in ("fp32", "float32"):
            self.gdn_state_fp8 = False
            self._gdn_state_mode = GDN_STATE_FP32
            self._gdn_state_dtype = torch.float32
        elif gdn_st_arg == "auto":
            self.gdn_state_fp8 = False
            if self.device.type == "cuda":
                self._gdn_state_mode = GDN_STATE_BF16_SR
                self._gdn_state_dtype = torch.bfloat16
            else:
                self._gdn_state_mode = GDN_STATE_FP32
                self._gdn_state_dtype = torch.float32
        else:
            raise ValueError(
                f"unsupported gdn_state_dtype={gdn_state_dtype!r} (expected 'auto', 'fp32', or 'bf16')"
            )
        self.gdn_state_dtype = self._gdn_state_dtype
        self.gdn_state_mode = self._gdn_state_mode

        self._pinned_embed_weight: torch.Tensor | None = None
        self._pinned_embed_padding_idx: int | None = getattr(self._embed_tokens, "padding_idx", None)
        self._embed_vram_saved_bytes: int = 0
        self._static_embed_buf: torch.Tensor | None = None
        if self.pin_embed_tokens and isinstance(embed_w, torch.Tensor):
            w_cpu = embed_w.detach().to(device="cpu", dtype=self.dtype).contiguous()
            if self.device.type == "cuda" and torch.cuda.is_available():
                w_cpu = w_cpu.pin_memory()
                lm_w = getattr(self._lm_head, "weight", None)
                is_tied = (
                    isinstance(lm_w, torch.Tensor)
                    and lm_w.device == embed_w.device
                    and lm_w.data_ptr() == embed_w.data_ptr()
                )
                if not is_tied:
                    self._embed_tokens.weight.data = w_cpu
            self._pinned_embed_weight = w_cpu
            self._embed_vram_saved_bytes = int(w_cpu.numel() * w_cpu.element_size())
            self._static_embed_buf = torch.empty(
                (1, 1, int(w_cpu.shape[1])), dtype=self.dtype, device=self.device
            )

        if self.device.type == "cuda":
            maybe_pack_fp16_tile_scales(model)

        fls = getattr(config, "final_logit_softcapping", None)
        self._final_logit_softcapping: float | None = float(fls) if fls is not None else None
        self._final_norm_params = _extract_rmsnorm_params(self._norm)

        # Optional Bit-Exact Cauchy-Schwarz Screened LM-Head index.
        self._screened_head_coarse_bits = int(screened_head_coarse_bits)
        self._screened_head_index: dict[str, torch.Tensor | int] | None = None
        want_screened = bool(use_screened_head) if use_screened_head is not None else False
        if (
            want_screened
            and isinstance(self._lm_head, TrellisLinear)
            and self._lm_head.bias is None
            and self._lm_head.bits in (2, 3, 4)
            and self._lm_head.subspace_dim in (64, 128)
        ):
            lm_lin = self._lm_head
            self._screened_head_index = build_screened_head_index(
                lm_lin.packed,
                lm_lin.tile_scales,
                lm_lin.lut_f32,
                int(lm_lin.out_features),
                int(lm_lin.padded_in),
                int(lm_lin.bits),
                int(lm_lin.trellis_depth),
                int(lm_lin.a0),
                int(lm_lin.a1),
                subspace_dim=int(lm_lin.subspace_dim),
                coarse_bits=self._screened_head_coarse_bits,
            )

        # Optional BF16 Screened LM-Head (opt-in via MATE_SCREENED_LM_HEAD=1; off by default
        # because 2-bit Cauchy-Schwarz bounds have ~100% survival on large BF16 vocabularies,
        # making Stage 1+2 slower than dense cuBLAS BF16 GEMV).
        self._screened_bf16_lm_head: Any = None
        self._screened_bf16_out_tok: torch.Tensor | None = None
        self._screened_bf16_out_logit: torch.Tensor | None = None
        self._screened_bf16_surv_count: torch.Tensor | None = None
        self._screened_bf16_surv_buf: torch.Tensor | None = None
        _screened_env = os.environ.get("MATE_SCREENED_LM_HEAD", "0").strip().lower()
        if _screened_env not in ("0", "false", "off", "no") and not isinstance(
            self._lm_head, _TRELLIS_LIKE
        ):
            _force_screened = _screened_env in ("1", "true", "on", "yes")
            _auto_screened = _screened_env in ("", "auto")
            try:
                from .screened_lm_head import ScreenedBF16LMHead  # type: ignore[import-not-found]

                if isinstance(self._lm_head, ScreenedBF16LMHead) and (
                    _force_screened or _auto_screened
                ):
                    self._screened_bf16_lm_head = self._lm_head
                elif isinstance(self._lm_head, nn.Linear):
                    _lm_w = self._lm_head.weight
                    _should_build = False
                    if _force_screened:
                        _should_build = _lm_w.dtype == torch.bfloat16
                    elif _auto_screened:
                        if (
                            self.device.type == "cuda"
                            and torch.cuda.is_available()
                            and _lm_w.is_cuda
                            and _lm_w.dtype == torch.bfloat16
                            and int(_lm_w.shape[0]) >= 65536
                        ):
                            try:
                                _free_vram, _ = torch.cuda.mem_get_info(self.device)
                                _should_build = _free_vram >= int(1.5 * 1024**3)
                            except Exception:
                                _should_build = False
                    if _should_build:
                        _softcap = float(self._final_logit_softcapping or 0.0)
                        if hasattr(ScreenedBF16LMHead, "from_linear"):
                            self._screened_bf16_lm_head = ScreenedBF16LMHead.from_linear(
                                self._lm_head,
                                final_logit_softcapping=_softcap,
                            )
                        else:
                            self._screened_bf16_lm_head = ScreenedBF16LMHead(self._lm_head.weight)
                if self._screened_bf16_lm_head is not None:
                    _v_sz = int(getattr(self._screened_bf16_lm_head, "vocab_size", self._lm_head.weight.shape[0]))
                    self._screened_bf16_out_tok = torch.zeros((1,), dtype=torch.int64, device=self.device)
                    self._screened_bf16_out_logit = torch.zeros((1,), dtype=torch.float32, device=self.device)
                    self._screened_bf16_surv_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
                    self._screened_bf16_surv_buf = torch.empty((1, _v_sz), dtype=torch.int32, device=self.device)
            except Exception:
                self._screened_bf16_lm_head = None
                self._screened_bf16_out_tok = None
                self._screened_bf16_out_logit = None
                self._screened_bf16_surv_count = None
                self._screened_bf16_surv_buf = None

        rotary_emb = getattr(backbone, "rotary_emb", None)
        layer_types = getattr(config, "layer_types", None)
        rope_by_key: dict[tuple[str | None, int], tuple[torch.Tensor, torch.Tensor]] = {}

        self._specs: list[_GDNLayerSpec | _AttnLayerSpec] = []
        self._gdn_conv_states: dict[int, torch.Tensor] = {}
        self._gdn_rec_states: dict[int, torch.Tensor] = {}
        self._gdn_rec_states_fp8: dict[int, torch.Tensor] = {}
        self._gdn_rec_scales: dict[int, torch.Tensor] = {}
        self._gdn_ckpt_conv_states: dict[int, torch.Tensor] = {}
        self._gdn_tape_qkv_raw: dict[int, torch.Tensor] = {}
        self._gdn_tape_qkv: dict[int, torch.Tensor] = {}
        self._gdn_tape_a: dict[int, torch.Tensor] = {}
        self._gdn_tape_b: dict[int, torch.Tensor] = {}
        self._gdn_tape_cap: int = self.replay_window + 16
        self._gdn_ckpt_seq_len: int = 0
        self._gdn_tape_len: int = 0
        self._gdn_conv_seq_len: int = 0
        self._gdn_ckpt_dirty_from_m1: bool = False
        self._gdn_conv_dirty_from_ckpt: bool = False
        self._sconv_states: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_k_rings: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_k_pos: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_v_rings: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_v_pos: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_hist_cap: int = max(32, self.replay_window + 16)
        self._dyn_conv4_k_hist: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_conv4_v_hist: dict[tuple[int, int], torch.Tensor] = {}
        self._loop_base_k: dict[int, torch.Tensor] = {}
        self._loop_base_v: dict[int, torch.Tensor] = {}
        self._loop_pass_mem: dict[int, torch.Tensor] = {}

        # Pre-Layer-0 Engram / PLE prefetch engine wiring.
        self._engram_engine: EngramPrefetchEngine | None = (
            engram_engine
            if engram_engine is not None
            else (getattr(model, "engram_engine", None) or getattr(backbone, "engram_engine", None))
        )
        self._engram_layer_mods: dict[int, tuple[nn.Module | None, Any]] = {}
        self._engram_token_history: list[int] = []
        detected_engram_layers: list[int] = []
        self._offload_engine: DoorbellOffloadEngine | None = offload_engine
        self.collect_moe_telemetry: bool = False
        self._collecting_moe_telemetry: bool = False
        self._allow_fused_ab_i8: bool = (
            os.environ.get("MATE_GDN_FUSED_AB_I8", "0").strip() == "1"
        )
        self._step_unique_experts_sum: int = 0
        self._step_moe_layer_count: int = 0
        self._last_verify_unique_experts: int | None = None

        self._hyper_num_branches: int = 1
        self._hyper_collapse: str = str(getattr(config, "hyper_collapse", "mean")).strip().lower()
        self._has_inkling_block_res: bool = False
        self._inkling_block_size: int = self.loop_config.block_size if self.loop_config is not None else 6

        # Track dense attention, QSA sparse attention, and MLA latent geometries.
        attn_geoms: list[tuple[int, int, int | None]] = []
        sparse_qsa_specs: list[_AttnLayerSpec] = []
        mla_specs: list[_AttnLayerSpec] = []

        lc_default_blk = self.loop_config.block_size if self.loop_config is not None else 6
        lc_default_rank = self.loop_config.gate_rank if self.loop_config is not None else 64

        for idx, layer in enumerate(backbone.layers):
            eng_proj = getattr(layer, "engram_proj", getattr(layer, "ple_proj", None))
            eng_gate = getattr(layer, "engram_gate", getattr(layer, "ple_gate", None))
            if eng_proj is not None or eng_gate is not None or bool(getattr(layer, "use_engram", False)):
                detected_engram_layers.append(idx)
                self._engram_layer_mods[idx] = (eng_proj, eng_gate)

            pre_h = _extract_hyper_spec(
                getattr(layer, "attn_hyper", getattr(layer, "pre_attn_hyper", getattr(layer, "hyper_attn", None))),
                self.device,
                self.dtype,
                default_block_size=lc_default_blk,
                default_gate_rank=lc_default_rank,
            )
            post_h = _extract_hyper_spec(
                getattr(layer, "mlp_hyper", getattr(layer, "post_attn_hyper", getattr(layer, "hyper_mlp", None))),
                self.device,
                self.dtype,
                default_block_size=lc_default_blk,
                default_gate_rank=lc_default_rank,
            )
            if pre_h is not None and pre_h.num_branches > 1:
                self._hyper_num_branches = max(self._hyper_num_branches, pre_h.num_branches)
            if post_h is not None and post_h.num_branches > 1:
                self._hyper_num_branches = max(self._hyper_num_branches, post_h.num_branches)

            moe_spec = _extract_moe_spec(layer, idx, self.device, offload_engine=offload_engine)
            mlp = getattr(layer, "mlp", None)
            gu_fused: _FusedTrellisLike | None = None
            gate_proj: nn.Module | None = None
            up_proj: nn.Module | None = None
            down_proj: nn.Module | None = None
            act_fn: Any = F.silu
            is_silu = True
            is_gelu_tanh = False
            down_is_trellis = False
            if moe_spec is None and mlp is not None:
                gate_proj = getattr(mlp, "gate_proj", None)
                up_proj = getattr(mlp, "up_proj", None)
                down_proj = getattr(mlp, "down_proj", None)
                act_fn = getattr(mlp, "act_fn", F.silu)
                is_silu = _is_silu_activation(act_fn)
                is_gelu_tanh = _is_gelu_tanh_activation(act_fn)
                down_is_trellis = isinstance(down_proj, _TRELLIS_LIKE)
                if fuse_projections and gate_proj is not None and up_proj is not None:
                    gu_fused = _try_fuse_siblings((gate_proj, up_proj))

            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn
                qkvz_fused: _FusedTrellisLike | None = None
                if fuse_projections:
                    qkvz_fused = _try_fuse_siblings((la.in_proj_qkv, la.in_proj_z))
                wa_raw = la.in_proj_a.weight
                wb_raw = la.in_proj_b.weight
                if (
                    wa_raw.device == self.device
                    and wb_raw.device == self.device
                    and wa_raw.dtype == self.dtype
                    and wb_raw.dtype == self.dtype
                ):
                    ab_w = cat_or_reuse_contiguous([wa_raw, wb_raw])
                    na = int(wa_raw.shape[0])
                    la.in_proj_a.weight.data = ab_w[:na]
                    la.in_proj_b.weight.data = ab_w[na:]
                else:
                    wa = wa_raw.detach().to(device=self.device, dtype=self.dtype)
                    wb = wb_raw.detach().to(device=self.device, dtype=self.dtype)
                    ab_w = torch.cat([wa, wb], dim=0).contiguous()
                ab_out_buf = torch.empty((1, ab_w.shape[0]), dtype=self.dtype, device=self.device)

                ab_w_rot_i8: torch.Tensor | None = None
                ab_row_sc: torch.Tensor | None = None
                ab_subspace_dim: int = 0
                ab_hidden = int(ab_w.shape[1])
                qkv_rot_src: Any = (
                    qkvz_fused
                    if (qkvz_fused is not None and qkvz_fused.shared_signs)
                    else (
                        la.in_proj_qkv
                        if (
                            isinstance(la.in_proj_qkv, _TRELLIS_LIKE)
                            and not bool(getattr(la.in_proj_qkv, "input_already_rotated", False))
                        )
                        else None
                    )
                )
                if (
                    qkv_rot_src is not None
                    and not bool(getattr(qkv_rot_src, "input_already_rotated", False))
                    and qkv_rot_src.padded_in == ab_hidden
                    and qkv_rot_src.subspace_dim in (64, 128)
                    and ab_hidden > 0
                    and (ab_hidden % 128 == 0)
                    and getattr(la.in_proj_a, "bias", None) is None
                    and getattr(la.in_proj_b, "bias", None) is None
                ):
                    ab_w_rot_i8, ab_row_sc = precompute_ab_rot_i8(
                        ab_w,
                        qkv_rot_src.signs_in,
                        int(la.num_v_heads),
                        int(qkv_rot_src.subspace_dim),
                    )
                    ab_subspace_dim = int(qkv_rot_src.subspace_dim)

                conv_w = la.conv1d.weight.detach().squeeze(1).to(device=self.device, dtype=self.dtype).contiguous()
                conv_b = (
                    la.conv1d.bias.detach().to(device=self.device, dtype=self.dtype).contiguous()
                    if la.conv1d.bias is not None
                    else None
                )
                self._gdn_conv_states[idx] = torch.zeros(
                    (1, la.conv_dim, la.conv_kernel_size), dtype=self.dtype, device=self.device
                )
                self._gdn_ckpt_conv_states[idx] = torch.zeros(
                    (1, la.conv_dim, la.conv_kernel_size), dtype=self.dtype, device=self.device
                )
                self._gdn_rec_states[idx] = torch.zeros(
                    (1, la.num_v_heads, la.head_k_dim, la.head_v_dim),
                    dtype=self._gdn_state_dtype,
                    device=self.device,
                )
                if self.gdn_state_fp8:
                    self._gdn_rec_states_fp8[idx] = torch.zeros(
                        (1, la.num_v_heads, la.head_k_dim, la.head_v_dim),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    self._gdn_rec_scales[idx] = torch.ones(
                        (1, la.num_v_heads, la.head_k_dim),
                        dtype=torch.float32,
                        device=self.device,
                    )
                self._gdn_tape_qkv_raw[idx] = torch.zeros(
                    (1, self._gdn_tape_cap, la.conv_dim), dtype=self.dtype, device=self.device
                )
                self._gdn_tape_qkv[idx] = torch.zeros(
                    (1, self._gdn_tape_cap, la.conv_dim), dtype=self.dtype, device=self.device
                )
                self._gdn_tape_a[idx] = torch.zeros(
                    (1, self._gdn_tape_cap, la.num_v_heads), dtype=self.dtype, device=self.device
                )
                self._gdn_tape_b[idx] = torch.zeros(
                    (1, self._gdn_tape_cap, la.num_v_heads), dtype=self.dtype, device=self.device
                )
                in_norm_p = _extract_rmsnorm_params(layer.input_layernorm)
                raw_ogt = getattr(la, "output_gate_type", None) or getattr(config, "output_gate_type", None)
                if raw_ogt is None:
                    mtype_low = str(getattr(config, "model_type", "")).lower()
                    raw_ogt = (
                        "sigmoid"
                        if ("qwen4_exp" in mtype_low or "flash_next" in mtype_low)
                        else "silu"
                    )
                output_gate_type = str(raw_ogt).strip().lower()
                if output_gate_type == "swish":
                    output_gate_type = "silu"
                self._specs.append(
                    _GDNLayerSpec(
                        layer_idx=idx,
                        input_layernorm=layer.input_layernorm,
                        post_attention_layernorm=layer.post_attention_layernorm,
                        in_norm_params=in_norm_p,
                        post_attn_norm_params=_extract_rmsnorm_params(layer.post_attention_layernorm),
                        in_norm_fast=_make_eff_rmsnorm_weight(in_norm_p, self.dtype),
                        in_proj_qkv=la.in_proj_qkv,
                        in_proj_z=la.in_proj_z,
                        in_proj_a=la.in_proj_a,
                        in_proj_b=la.in_proj_b,
                        qkvz_fused=qkvz_fused,
                        ab_weight=ab_w,
                        ab_out_buf=ab_out_buf,
                        conv_weight=conv_w,
                        conv_bias=conv_b,
                        A_log=la.A_log.detach().to(device=self.device, dtype=torch.float32).contiguous(),
                        dt_bias=la.dt_bias.detach().to(device=self.device, dtype=torch.float32).contiguous(),
                        gdn_norm_weight=la.norm.weight.detach().to(device=self.device, dtype=self.dtype).contiguous(),
                        gdn_norm_eps=float(getattr(la.norm, "variance_epsilon", getattr(la.norm, "eps", 1e-6))),
                        out_proj=la.out_proj,
                        out_is_trellis=isinstance(la.out_proj, _TRELLIS_LIKE),
                        num_k_heads=int(la.num_k_heads),
                        num_v_heads=int(la.num_v_heads),
                        head_k_dim=int(la.head_k_dim),
                        head_v_dim=int(la.head_v_dim),
                        conv_dim=int(la.conv_dim),
                        conv_kernel_size=int(la.conv_kernel_size),
                        gate_proj=gate_proj,
                        up_proj=up_proj,
                        down_proj=down_proj,
                        gate_up_fused=gu_fused,
                        act_fn=act_fn,
                        is_silu=is_silu,
                        down_is_trellis=down_is_trellis,
                        raw_linear_attn=la,
                        ab_w_rot_i8=ab_w_rot_i8,
                        ab_row_sc=ab_row_sc,
                        ab_subspace_dim=ab_subspace_dim,
                        moe=moe_spec,
                        pre_attn_hyper=pre_h,
                        post_attn_hyper=post_h,
                        output_gate_type=output_gate_type,
                    )
                )
            else:
                attn = layer.self_attn
                ltype = (
                    str(layer_types[idx])
                    if isinstance(layer_types, (list, tuple)) and idx < len(layer_types)
                    else None
                )
                ltype_low = (ltype or "").lower()

                is_mla = bool(
                    getattr(attn, "is_mla", False)
                    or hasattr(attn, "c_kv_proj")
                    or ("mla" in ltype_low)
                )
                is_sparse_qsa = (not is_mla) and bool(
                    getattr(attn, "is_sparse_qsa", False)
                    or getattr(attn, "use_sparse_qsa", False)
                    or hasattr(attn, "q_idx_proj")
                    or ("qsa" in ltype_low)
                    or (self.kv_mode == "sparse_r4kv")
                )

                pre_ffn = getattr(layer, "pre_feedforward_layernorm", None)
                post_ffn = getattr(layer, "post_feedforward_layernorm", None)
                has_gemma_norms = callable(pre_ffn) and callable(post_ffn)
                ls = getattr(layer, "layer_scalar", None)
                layer_scalar = (
                    ls.detach().to(device=self.device, dtype=self.dtype)
                    if isinstance(ls, torch.Tensor)
                    else None
                )
                post_attn_p = _extract_rmsnorm_params(layer.post_attention_layernorm)
                post_ffn_p = _extract_rmsnorm_params(post_ffn) if has_gemma_norms else None
                o_is_trellis = isinstance(attn.o_proj, _TRELLIS_LIKE)

                if is_mla:
                    mla_d_c = int(getattr(attn, "d_c", getattr(attn, "kv_lora_rank", attn.c_kv_proj.out_features)))
                    mla_d_rope = int(getattr(attn, "d_rope", getattr(attn, "qk_rope_head_dim", attn.k_pe_proj.out_features)))
                    num_heads = int(getattr(attn, "num_heads", getattr(config, "num_attention_heads", 4)))
                    head_dim = int(getattr(attn, "head_dim", mla_d_c))
                    rkey = (ltype or "mla", mla_d_rope)
                    if rkey not in rope_by_key:
                        rope_by_key[rkey] = _precompute_rope_tables(
                            rotary_emb,
                            max_seq_len=self.max_seq_len,
                            head_dim=mla_d_rope,
                            dtype=self.dtype,
                            device=self.device,
                            layer_type=ltype,
                        )
                    cos_c, sin_c = rope_by_key[rkey]
                    mla_slot = len(mla_specs)
                    csa2_m = _parse_csa2_mode(getattr(attn, "csa2_mode", CSA2_REINDEX))
                    sp_mla = _AttnLayerSpec(
                        layer_idx=idx,
                        kv_slot_idx=-1,
                        input_layernorm=layer.input_layernorm,
                        post_attention_layernorm=layer.post_attention_layernorm,
                        pre_feedforward_layernorm=pre_ffn if has_gemma_norms else None,
                        post_feedforward_layernorm=post_ffn if has_gemma_norms else None,
                        in_norm_params=_extract_rmsnorm_params(layer.input_layernorm),
                        post_attn_norm_params=post_attn_p,
                        pre_ffn_norm_params=_extract_rmsnorm_params(pre_ffn) if has_gemma_norms else None,
                        post_ffn_norm_params=post_ffn_p,
                        post_attn_fast=_make_eff_rmsnorm_weight(post_attn_p, self.dtype),
                        post_ffn_fast=_make_eff_rmsnorm_weight(post_ffn_p, self.dtype),
                        has_gemma_norms=has_gemma_norms,
                        layer_scalar=layer_scalar,
                        q_proj=None,
                        k_proj=None,
                        v_proj=None,
                        o_proj=attn.o_proj,
                        qkv_fused=None,
                        q_norm=getattr(attn, "q_norm", None),
                        k_norm=None,
                        v_norm=None,
                        q_norm_params=None,
                        k_norm_params=None,
                        q_norm_fast=None,
                        k_norm_fast=None,
                        v_norm_eps=None,
                        num_heads=num_heads,
                        num_kv_heads=1,
                        head_dim=head_dim,
                        scaling=float(getattr(attn, "scaling", (mla_d_c + mla_d_rope) ** -0.5)),
                        has_attn_gate=False,
                        k_eq_v=False,
                        sliding_window=None,
                        cos_cache=cos_c,
                        sin_cache=sin_c,
                        gate_proj=gate_proj,
                        up_proj=up_proj,
                        down_proj=down_proj,
                        gate_up_fused=gu_fused,
                        act_fn=act_fn,
                        is_silu=is_silu,
                        is_gelu_tanh=is_gelu_tanh,
                        down_is_trellis=down_is_trellis,
                        o_is_trellis=o_is_trellis,
                        attn_gate_proj=getattr(attn, "attn_gate_proj", None),
                        csa2_mode=csa2_m,
                        is_mla=True,
                        mla_slot_idx=mla_slot,
                        mla_d_c=mla_d_c,
                        mla_d_rope=mla_d_rope,
                        q_nope_proj=attn.q_nope_proj,
                        q_pe_proj=attn.q_pe_proj,
                        c_kv_proj=attn.c_kv_proj,
                        k_pe_proj=attn.k_pe_proj,
                        kv_a_norm=getattr(attn, "kv_a_norm", None),
                        v_up_proj=getattr(attn, "v_up_proj", None),
                        mla_q_idx_proj=getattr(attn, "q_idx_proj", getattr(attn, "mla_q_idx_proj", None)),
                        mla_q_pe_idx_proj=getattr(attn, "q_pe_idx_proj", getattr(attn, "mla_q_pe_idx_proj", None)),
                        moe=moe_spec,
                        pre_attn_hyper=pre_h,
                        post_attn_hyper=post_h,
                    )
                    mla_specs.append(sp_mla)
                    self._specs.append(sp_mla)
                    continue

                head_dim = int(attn.head_dim)
                q_out = int(attn.q_proj.out_features)
                k_out = int(attn.k_proj.out_features)
                num_kv_heads = k_out // head_dim
                cfg_n_heads = int(getattr(config, "num_attention_heads", q_out // head_dim))
                has_attn_gate = (q_out == cfg_n_heads * head_dim * 2)
                num_heads = cfg_n_heads if has_attn_gate else (q_out // head_dim)
                k_eq_v = getattr(attn, "v_proj", None) is None
                sliding_window = getattr(attn, "sliding_window", None)
                if sliding_window is not None:
                    sliding_window = int(sliding_window)

                # Inkling-2-Mini attention & controller detection
                rel_table_raw = getattr(attn, "rel_table", getattr(attn, "rel_pos_table", None))
                rel_table = (
                    rel_table_raw.detach().to(device=self.device, dtype=torch.float32).contiguous()
                    if isinstance(rel_table_raw, torch.Tensor)
                    else None
                )
                q_rel_proj = getattr(attn, "q_rel_proj", None)
                d_rel_dim = int(
                    getattr(
                        attn,
                        "d_rel_dim",
                        rel_table.shape[-1]
                        if rel_table is not None
                        else (self.loop_config.d_rel if self.loop_config is not None else 0),
                    )
                )
                sink_raw = getattr(attn, "sink_logit", None)
                sink_logit = (
                    sink_raw.detach().to(device=self.device, dtype=torch.float32).contiguous()
                    if isinstance(sink_raw, torch.Tensor)
                    else None
                )
                attn_gate_proj = getattr(attn, "attn_gate_proj", None)
                lc_qk_clip = self.loop_config.qk_l2_clip if self.loop_config is not None else 0.0
                qk_l2_clip = float(getattr(attn, "qk_l2_clip", lc_qk_clip))
                rel_extent = int(
                    getattr(
                        attn,
                        "rel_extent",
                        self.loop_config.rel_extent if self.loop_config is not None else 1024,
                    )
                )
                rel_l2_clip = float(
                    getattr(
                        attn,
                        "rel_l2_clip",
                        self.loop_config.rel_l2_clip if self.loop_config is not None else 8.0,
                    )
                )
                log_scale_n_floor = int(
                    getattr(
                        attn,
                        "log_scale_n_floor",
                        self.loop_config.log_scale_n_floor if self.loop_config is not None else 0,
                    )
                )
                log_scale_alpha = float(
                    getattr(
                        attn,
                        "log_scale_alpha",
                        self.loop_config.log_scale_alpha if self.loop_config is not None else 0.0,
                    )
                )
                no_rope = bool(
                    getattr(
                        attn,
                        "no_rope",
                        (self.loop_config.no_rope if self.loop_config is not None else False)
                        or (rel_table is not None),
                    )
                )
                is_inkling_attn = bool(
                    getattr(attn, "is_inkling_attn", False)
                    or rel_table is not None
                    or sink_logit is not None
                    or qk_l2_clip > 0.0
                    or no_rope
                )

                dyn_conv4_k_proj = getattr(attn, "dyn_conv4_k_proj", None)
                dyn_conv4_v_proj = getattr(attn, "dyn_conv4_v_proj", None)
                dyn_conv4_k_taps = _to_dev_opt(getattr(attn, "dyn_conv4_k_taps", None), self.device, torch.float32)
                dyn_conv4_v_taps = _to_dev_opt(getattr(attn, "dyn_conv4_v_taps", None), self.device, torch.float32)
                dyn_conv4_k_bias = _to_dev_opt(getattr(attn, "dyn_conv4_k_bias", None), self.device, torch.float32)
                dyn_conv4_v_bias = _to_dev_opt(getattr(attn, "dyn_conv4_v_bias", None), self.device, torch.float32)
                dyn_conv4_residual = bool(getattr(attn, "dyn_conv4_residual", False))

                block_attn_res = _extract_hyper_spec(
                    getattr(layer, "block_attn_res", None),
                    self.device,
                    self.dtype,
                    default_block_size=lc_default_blk,
                    default_gate_rank=lc_default_rank,
                )
                if block_attn_res is not None:
                    self._has_inkling_block_res = True
                    self._inkling_block_size = int(block_attn_res.block_size)
                cross_pass_ctrl = _extract_hyper_spec(
                    getattr(layer, "cross_pass_ctrl", getattr(layer, "inkling_ctrl", None)),
                    self.device,
                    self.dtype,
                    default_block_size=lc_default_blk,
                    default_gate_rank=lc_default_rank,
                )

                cos_c: torch.Tensor | None = None
                sin_c: torch.Tensor | None = None
                if not no_rope:
                    rkey = (ltype, head_dim)
                    if rkey not in rope_by_key:
                        rope_by_key[rkey] = _precompute_rope_tables(
                            rotary_emb,
                            max_seq_len=self.max_seq_len,
                            head_dim=head_dim,
                            dtype=self.dtype,
                            device=self.device,
                            layer_type=ltype,
                        )
                    cos_c, sin_c = rope_by_key[rkey]

                qkv_fused: _FusedTrellisLike | None = None
                if fuse_projections:
                    if not k_eq_v and attn.k_proj is not None and attn.v_proj is not None:
                        qkv_fused = _try_fuse_siblings((attn.q_proj, attn.k_proj, attn.v_proj))
                    elif k_eq_v and attn.k_proj is not None:
                        qkv_fused = _try_fuse_siblings((attn.q_proj, attn.k_proj))

                inkling_fused_in_proj: tuple[torch.Tensor, tuple[int, int, int, int, int]] | None = None
                if (
                    fuse_projections
                    and is_inkling_attn
                    and qkv_fused is None
                    and not k_eq_v
                    and not has_attn_gate
                ):
                    inkling_fused_in_proj = _try_fuse_inkling_in_proj(
                        attn.q_proj,
                        getattr(attn, "k_proj", None),
                        getattr(attn, "v_proj", None),
                        attn_gate_proj,
                        q_rel_proj,
                    )

                kv_slot = -1
                sparse_slot = -1
                if is_sparse_qsa:
                    sparse_slot = len(sparse_qsa_specs)
                else:
                    kv_slot = len(attn_geoms)
                    attn_geoms.append((num_kv_heads, head_dim, sliding_window))

                q_np = _extract_rmsnorm_params(getattr(attn, "q_norm", None))
                k_np = _extract_rmsnorm_params(getattr(attn, "k_norm", None))
                v_n_eps = _extract_scaleless_rmsnorm_eps(
                    getattr(attn, "v_norm", None), head_dim, self.device, self.dtype
                )
                if v_n_eps is None and bool(getattr(attn, "use_v_norm", False)):
                    v_n_eps = float(getattr(attn, "v_norm_eps", 1e-6))

                skip_o_fwht = False
                if (
                    o_is_trellis
                    and not has_attn_gate
                    and not is_inkling_attn
                    and not is_sparse_qsa
                    and head_dim in (64, 128)
                    and attn.o_proj.subspace_dim == head_dim
                    and attn.o_proj.padded_in == num_heads * head_dim
                    and hasattr(attn.o_proj, "signs_in")
                    and isinstance(attn.o_proj.signs_in, torch.Tensor)
                ):
                    skip_o_fwht = bool(torch.all(attn.o_proj.signs_in == 1).item())

                h_idx_q = int(getattr(attn, "h_idx_q", 4))
                h_idx_k = int(getattr(attn, "h_idx_k", 1))
                d_idx = int(getattr(attn, "d_idx", min(64, head_dim)))
                csa2_m = _parse_csa2_mode(getattr(attn, "csa2_mode", CSA2_REINDEX))

                sp = _AttnLayerSpec(
                    layer_idx=idx,
                    kv_slot_idx=kv_slot,
                    input_layernorm=layer.input_layernorm,
                    post_attention_layernorm=layer.post_attention_layernorm,
                    pre_feedforward_layernorm=pre_ffn if has_gemma_norms else None,
                    post_feedforward_layernorm=post_ffn if has_gemma_norms else None,
                    in_norm_params=_extract_rmsnorm_params(layer.input_layernorm),
                    post_attn_norm_params=post_attn_p,
                    pre_ffn_norm_params=_extract_rmsnorm_params(pre_ffn) if has_gemma_norms else None,
                    post_ffn_norm_params=post_ffn_p,
                    post_attn_fast=_make_eff_rmsnorm_weight(post_attn_p, self.dtype),
                    post_ffn_fast=_make_eff_rmsnorm_weight(post_ffn_p, self.dtype),
                    has_gemma_norms=has_gemma_norms,
                    layer_scalar=layer_scalar,
                    q_proj=attn.q_proj,
                    k_proj=getattr(attn, "k_proj", None),
                    v_proj=getattr(attn, "v_proj", None),
                    o_proj=attn.o_proj,
                    qkv_fused=qkv_fused,
                    q_norm=getattr(attn, "q_norm", None),
                    k_norm=getattr(attn, "k_norm", None),
                    v_norm=getattr(attn, "v_norm", None),
                    q_norm_params=q_np,
                    k_norm_params=k_np,
                    q_norm_fast=_make_eff_rmsnorm_weight(q_np, self.dtype),
                    k_norm_fast=_make_eff_rmsnorm_weight(k_np, self.dtype),
                    v_norm_eps=v_n_eps,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    scaling=float(getattr(attn, "scaling", head_dim ** -0.5)),
                    has_attn_gate=has_attn_gate,
                    k_eq_v=k_eq_v,
                    sliding_window=sliding_window,
                    cos_cache=cos_c,
                    sin_cache=sin_c,
                    gate_proj=gate_proj,
                    up_proj=up_proj,
                    down_proj=down_proj,
                    gate_up_fused=gu_fused,
                    act_fn=act_fn,
                    is_silu=is_silu,
                    is_gelu_tanh=is_gelu_tanh,
                    down_is_trellis=down_is_trellis,
                    o_is_trellis=o_is_trellis,
                    skip_o_fwht=skip_o_fwht,
                    d_rel=getattr(attn, "d_rel", getattr(attn, "rel_pos_bias", None)),
                    sconv=getattr(layer, "sconv", None),
                    is_inkling_attn=is_inkling_attn,
                    no_rope=no_rope,
                    q_rel_proj=q_rel_proj,
                    rel_table=rel_table,
                    d_rel_dim=d_rel_dim,
                    rel_extent=rel_extent,
                    rel_l2_clip=rel_l2_clip,
                    qk_l2_clip=qk_l2_clip,
                    sink_logit=sink_logit,
                    attn_gate_proj=attn_gate_proj,
                    log_scale_n_floor=log_scale_n_floor,
                    log_scale_alpha=log_scale_alpha,
                    dyn_conv4_k_proj=dyn_conv4_k_proj,
                    dyn_conv4_v_proj=dyn_conv4_v_proj,
                    dyn_conv4_k_taps=dyn_conv4_k_taps,
                    dyn_conv4_v_taps=dyn_conv4_v_taps,
                    dyn_conv4_k_bias=dyn_conv4_k_bias,
                    dyn_conv4_v_bias=dyn_conv4_v_bias,
                    dyn_conv4_residual=dyn_conv4_residual,
                    block_attn_res=block_attn_res,
                    cross_pass_ctrl=cross_pass_ctrl,
                    inkling_fused_in_proj=inkling_fused_in_proj,
                    is_sparse_qsa=is_sparse_qsa,
                    sparse_slot_idx=sparse_slot,
                    q_idx_proj=getattr(attn, "q_idx_proj", None),
                    k_idx_proj=getattr(attn, "k_idx_proj", None),
                    idx_weights_proj=getattr(attn, "idx_weights_proj", None),
                    h_idx_q=h_idx_q,
                    h_idx_k=h_idx_k,
                    d_idx=d_idx,
                    csa2_mode=csa2_m,
                    moe=moe_spec,
                    pre_attn_hyper=pre_h,
                    post_attn_hyper=post_h,
                )
                if is_sparse_qsa:
                    sparse_qsa_specs.append(sp)
                self._specs.append(sp)

        if engram_layer_ids is not None:
            self._engram_layer_ids: set[int] = {int(i) for i in engram_layer_ids}
        elif detected_engram_layers:
            self._engram_layer_ids = set(detected_engram_layers)
        elif self._engram_engine is not None and self._specs:
            self._engram_layer_ids = {min(1, len(self._specs) - 1)}
        else:
            self._engram_layer_ids = set()

        # Build execution schedule: (spec_idx, loop_iter).
        self._exec_schedule: list[tuple[int, int]] = []
        n_specs = len(self._specs)
        if self.loop_config is not None and self.loop_config.num_loops > 1:
            lc = self.loop_config
            for i in range(lc.loop_start):
                self._exec_schedule.append((i, 0))
            for l_iter in range(lc.num_loops):
                for i in range(lc.loop_start, lc.loop_end):
                    self._exec_schedule.append((i, l_iter))
            for i in range(lc.loop_end, n_specs):
                self._exec_schedule.append((i, 0))
        else:
            for i in range(n_specs):
                self._exec_schedule.append((i, 0))

        # Map each scheduled (attn_layer_idx, loop_iter) to a dedicated KV slot and conv ring.
        self._loop_kv_slot_map: dict[tuple[int, int], int] = {}
        scheduled_attn_geoms: list[tuple[int, int, int | None]] = []
        for s_idx, l_iter in self._exec_schedule:
            sp = self._specs[s_idx]
            if isinstance(sp, _AttnLayerSpec):
                if not sp.is_sparse_qsa and not sp.is_mla:
                    slot_id = len(scheduled_attn_geoms)
                    self._loop_kv_slot_map[(s_idx, l_iter)] = slot_id
                    scheduled_attn_geoms.append((sp.num_kv_heads, sp.head_dim, sp.sliding_window))
                if sp.sconv is not None and isinstance(sp.sconv, nn.Conv1d):
                    sc_ch = int(sp.sconv.in_channels)
                    sc_k = int(sp.sconv.kernel_size[0])
                    self._sconv_states[(s_idx, l_iter)] = torch.zeros(
                        (1, sc_ch, sc_k), dtype=self.dtype, device=self.device
                    )
                if sp.dyn_conv4_k_proj is not None or sp.dyn_conv4_k_taps is not None:
                    self._dyn_conv4_k_rings[(s_idx, l_iter)] = torch.zeros(
                        (1, sp.num_kv_heads, 4, sp.head_dim), dtype=self.dtype, device=self.device
                    )
                    self._dyn_conv4_k_pos[(s_idx, l_iter)] = torch.zeros(
                        (1,), dtype=torch.int64, device=self.device
                    )
                    self._dyn_conv4_k_hist[(s_idx, l_iter)] = torch.zeros(
                        (1, sp.num_kv_heads, self._dyn_conv4_hist_cap, sp.head_dim),
                        dtype=self.dtype,
                        device=self.device,
                    )
                if sp.dyn_conv4_v_proj is not None or sp.dyn_conv4_v_taps is not None:
                    self._dyn_conv4_v_rings[(s_idx, l_iter)] = torch.zeros(
                        (1, sp.num_kv_heads, 4, sp.head_dim), dtype=self.dtype, device=self.device
                    )
                    self._dyn_conv4_v_pos[(s_idx, l_iter)] = torch.zeros(
                        (1,), dtype=torch.int64, device=self.device
                    )
                    self._dyn_conv4_v_hist[(s_idx, l_iter)] = torch.zeros(
                        (1, sp.num_kv_heads, self._dyn_conv4_hist_cap, sp.head_dim),
                        dtype=self.dtype,
                        device=self.device,
                    )
        attn_geoms = scheduled_attn_geoms

        # Allocate Sparse QSA R4KV cache and MLA FP4 latent KV cache if present.
        self._sparse_r4_kv: SparseR4KVCache | None = None
        if sparse_qsa_specs:
            s0 = sparse_qsa_specs[0]
            self._sparse_r4_kv = SparseR4KVCache(
                num_layers=len(sparse_qsa_specs),
                n_kv_heads=s0.num_kv_heads,
                head_dim=s0.head_dim,
                max_seq_len=self.max_seq_len,
                rate=r4_rate,
                page_size=int(sparse_page_size),
                top_k_blocks=int(sparse_top_k_blocks),
                n_sink_blocks=int(sparse_n_sink_blocks),
                n_local_blocks=int(sparse_n_local_blocks),
                h_idx_k=s0.h_idx_k,
                d_idx=s0.d_idx,
                max_batch_size=self.max_batch_size,
                kv_tier=self.kv_tier,
                device=self.device,
                dtype=self.dtype,
                layer_csa2_modes=[sp.csa2_mode for sp in sparse_qsa_specs],
            )

        self._mla_fp4_kv: MLALatentFP4Cache | None = None
        if mla_specs:
            m0 = mla_specs[0]
            self._mla_fp4_kv = MLALatentFP4Cache(
                num_layers=len(mla_specs),
                d_c=m0.mla_d_c,
                d_rope=m0.mla_d_rope,
                max_seq_len=self.max_seq_len,
                page_size=int(sparse_page_size),
                top_k_blocks=int(sparse_top_k_blocks),
                n_sink_blocks=int(sparse_n_sink_blocks),
                n_local_blocks=int(sparse_n_local_blocks),
                max_batch_size=self.max_batch_size,
                kv_tier=self.kv_tier,
                device=self.device,
                layer_csa2_modes=[sp.csa2_mode for sp in mla_specs],
                quant_mode=self.mla_kv_mode,
                raq_high_ratio=self.mla_raq_high_ratio,
                mli_concurrent_indexer=self.mla_mli_concurrent_indexer,
                indexcache_reuse_interval=self.mla_indexcache_reuse_interval,
            )

        # Allocate dense/R4KV/E8 KV cache for standard & looped attention layers.
        self._uniform_kv: StaticR4KVCache | StaticE8KVCache | StaticFP16KVCache | None = None
        self._het_r4_caches: list[StaticR4KVCache] = []
        self._het_k_bufs: list[torch.Tensor] = []
        self._het_v_bufs: list[torch.Tensor] = []
        self._het_caps: list[int] = []
        self._het_aranges: list[torch.Tensor] = []

        unique_geoms = set(attn_geoms)
        has_inkling_any = any(isinstance(sp, _AttnLayerSpec) and sp.is_inkling_attn for sp in self._specs)
        self._is_inkling_model: bool = has_inkling_any
        self._prefill_global_kv_tmp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prefill_global_kv_min_len: int = 1024
        if len(unique_geoms) == 1 and attn_geoms[0][2] is None:
            n_kvh, hd, _ = attn_geoms[0]
            if kv_mode == "r4kv" and hd in (64, 128, 256, 512):
                self._uniform_kv = StaticR4KVCache(
                    num_layers=len(attn_geoms),
                    n_kv_heads=n_kvh,
                    head_dim=hd,
                    max_seq_len=self.max_seq_len,
                    rate=r4_rate,
                    device=self.device,
                    dtype=self.dtype,
                )
            elif kv_mode == "e8" and hd <= 256 and not has_inkling_any:
                self._uniform_kv = StaticE8KVCache(
                    num_layers=len(attn_geoms),
                    n_kv_heads=n_kvh,
                    head_dim=hd,
                    max_seq_len=self.max_seq_len,
                    rate=e8_rate,
                    device=self.device,
                    seed=seed,
                )
            else:
                self._uniform_kv = StaticFP16KVCache(
                    num_layers=len(attn_geoms),
                    n_kv_heads=n_kvh,
                    head_dim=hd,
                    max_seq_len=self.max_seq_len,
                    device=self.device,
                    dtype=self.dtype,
                )
        elif (
            kv_mode == "r4kv"
            and not has_inkling_any
            and self.device.type == "cuda"
            and cuda_ext.is_available()
            and attn_geoms
            and all(hd in (64, 128, 256, 512) for _, hd, _ in attn_geoms)
        ):
            group_specs: dict[tuple[int, int, int], list[_AttnLayerSpec]] = {}
            for sp in self._specs:
                if isinstance(sp, _AttnLayerSpec) and not sp.is_sparse_qsa and not sp.is_mla:
                    cap = min(self.max_seq_len, sp.sliding_window) if sp.sliding_window is not None else self.max_seq_len
                    gkey = (sp.num_kv_heads, sp.head_dim, cap)
                    group_specs.setdefault(gkey, []).append(sp)
            for (n_kvh, hd, cap), sps in group_specs.items():
                cache = StaticR4KVCache(
                    num_layers=len(sps),
                    n_kv_heads=n_kvh,
                    head_dim=hd,
                    max_seq_len=cap,
                    rate=r4_rate,
                    device=self.device,
                    dtype=self.dtype,
                )
                self._het_r4_caches.append(cache)
                for local_idx, sp in enumerate(sps):
                    sp.het_r4_cache = cache
                    sp.het_r4_slot = local_idx
        elif attn_geoms:
            for n_kvh, hd, sw in attn_geoms:
                cap = min(self.max_seq_len, sw) if sw is not None else self.max_seq_len
                self._het_caps.append(cap)
                self._het_aranges.append(torch.arange(cap, device=self.device, dtype=torch.long))
                self._het_k_bufs.append(
                    torch.zeros((1, n_kvh, cap, hd), dtype=self.dtype, device=self.device)
                )
                self._het_v_bufs.append(
                    torch.zeros((1, n_kvh, cap, hd), dtype=self.dtype, device=self.device)
                )

        self._seq_len = 0
        self._use_cuda_fusions = bool(self.device.type == "cuda" and cuda_ext.is_available())
        self._has_fused_conv_gdn_ab = bool(
            self._use_cuda_fusions and has_conv1d_gdn_ab_decode_step_fwht_i8()
        )
        self._has_fused_conv_gdn_ab_dh = False
        self._has_r4_pack_dh = False
        if self._use_cuda_fusions:
            try:
                _ext_mod = cuda_ext.get_cuda_ext()
                self._has_r4_pack_dh = hasattr(_ext_mod, "mate_cuda_qk_norm_rope_r4_pack_dh")
                self._has_fused_conv_gdn_ab_dh = bool(
                    self._has_fused_conv_gdn_ab
                    and hasattr(_ext_mod, "mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8")
                )
            except Exception:
                self._has_r4_pack_dh = False
                self._has_fused_conv_gdn_ab_dh = False
        _res_norm_params = inspect.signature(cuda_ext.residual_rmsnorm_fwht_i8).parameters
        self._res_rmsnorm_i8_has_dh = "dh_out_signs" in _res_norm_params
        self._res_rmsnorm_i8_has_x_bias = "return_x_bias" in _res_norm_params
        self._res_rmsnorm_i8_dh_sub_kw: str | None = (
            "dh_subspace_dim"
            if "dh_subspace_dim" in _res_norm_params
            else ("dh_subspace_dim_out" if "dh_subspace_dim_out" in _res_norm_params else None)
        )
        _swiglu_params = inspect.signature(cuda_ext.swiglu_packed_fwht_i8).parameters
        self._swiglu_packed_i8_has_dh = "dh_out_signs" in _swiglu_params
        self._swiglu_packed_i8_has_x_bias = "return_x_bias" in _swiglu_params
        self._swiglu_packed_i8_dh_sub_kw: str | None = (
            "dh_subspace_dim"
            if "dh_subspace_dim" in _swiglu_params
            else ("dh_subspace_dim_out" if "dh_subspace_dim_out" in _swiglu_params else None)
        )
        self._r4_fused_has_skip_o_fwht = (
            "skip_o_fwht"
            in inspect.signature(StaticR4KVCache.fused_qk_norm_rope_pack_and_attend).parameters
        )
        self._has_mla_or_sparse_qsa = bool(
            self._sparse_r4_kv is not None or self._mla_fp4_kv is not None
        )
        self._sparse_mla_graph_ok = bool(
            (self._sparse_r4_kv is None or self._sparse_r4_kv.kv_tier == "vram")
            and (self._mla_fp4_kv is None or self._mla_fp4_kv.kv_tier == "vram")
        )
        self._moe_graph_ok = all(
            (
                sp.moe is None
                or (
                    sp.moe.offload_engine is None
                    and (
                        (sp.moe.trellis_slabs is not None and sp.moe.slot_table is not None)
                        or sp.moe.nvfp4_slabs is not None
                        or sp.moe.mxfp8_slabs is not None
                        or sp.moe.routed_experts is None
                    )
                )
            )
            for sp in self._specs
        )
        # Unlock single-stream M=1 CUDA Graphs for looped, MLA, Sparse-QSA, and Engram models.
        self.use_cuda_graph = bool(
            use_cuda_graph
            and self.device.type == "cuda"
            and self._sparse_mla_graph_ok
            and self._moe_graph_ok
        )

        self._m1_static_engram: dict[int, torch.Tensor] = {}
        if self._engram_engine is not None and self._engram_layer_ids:
            row_dim = int(self._engram_engine.table.row_dim)
            n_ord = max(
                1, int(self._engram_engine.max_order) - int(self._engram_engine.min_order) + 1
            )
            n_h = max(1, int(self._engram_engine.num_heads))
            cmode = self._engram_engine.combine_mode
            if cmode == "concat":
                eng_shape: tuple[int, ...] = (1, 1, n_ord * n_h * row_dim)
            elif cmode == "none":
                eng_shape = (1, n_ord, n_h, row_dim)
            else:
                eng_shape = (1, 1, row_dim)
            for lid in sorted(self._engram_layer_ids):
                self._m1_static_engram[lid] = torch.zeros(
                    eng_shape, dtype=self.dtype, device=self.device
                )

        self._static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_seq_len = torch.ones((1,), dtype=torch.long, device=self.device)
        self._static_logits: torch.Tensor | None = None
        self._static_next_token: torch.Tensor | None = None
        self._graph: Any = None
        self._graph_captured: bool = False
        self._graph_has_step_advance: bool = False
        self._graph_r4_short: bool = False
        self._greedy_graph: Any = None
        self._greedy_graph_captured: bool = False
        self._greedy_next_token: torch.Tensor | None = None
        self._greedy_has_step_advance: bool = False
        self._greedy_graph_r4_short: bool = False
        self._pin_tok_bufs: list[torch.Tensor] | None = None
        self._pin_tok_evs: list[Any] | None = None
        self._m_graphs: dict[tuple[int, bool, tuple[int, ...]], Any] = {}
        self._m_static_inputs: dict[
            tuple[int, bool, tuple[int, ...]], dict[str, torch.Tensor]
        ] = {}
        self._m_static_logits: dict[tuple[int, bool, tuple[int, ...]], torch.Tensor] = {}
        self._m_static_taps: dict[
            tuple[int, bool, tuple[int, ...]],
            tuple[torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None],
        ] = {}
        self._gdn_verify_graphs: dict[tuple[int, bool, bool, tuple[int, ...]], Any] = {}
        self._gdn_verify_static_inputs: dict[
            tuple[int, bool, bool, tuple[int, ...]], dict[str, torch.Tensor]
        ] = {}
        self._gdn_verify_static_logits: dict[
            tuple[int, bool, bool, tuple[int, ...]], torch.Tensor
        ] = {}
        self._gdn_verify_static_taps: dict[
            tuple[int, bool, bool, tuple[int, ...]],
            tuple[torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None],
        ] = {}
        self._gdn_verify_greedy_graphs: dict[tuple[int, bool, bool, tuple[int, ...]], Any] = {}
        self._gdn_verify_greedy_inputs: dict[
            tuple[int, bool, bool, tuple[int, ...]], dict[str, Any]
        ] = {}
        self._gdn_verify_greedy_argmax: dict[
            tuple[int, bool, bool, tuple[int, ...]], torch.Tensor
        ] = {}
        self._gdn_verify_greedy_taps: dict[
            tuple[int, bool, bool, tuple[int, ...]],
            tuple[torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None],
        ] = {}
        self._two_level_q4_head: Any = None
        self._gdn_commit_graph: Any = None
        self._gdn_commit_failed: bool = False
        self._gdn_commit_host_pack: torch.Tensor | None = None
        self._gdn_commit_dev_pack: torch.Tensor | None = None
        self._gdn_commit_ksz_offsets: dict[int, int] = {}
        self._gdn_commit_ptr_bufs: tuple[torch.Tensor, ...] = ()
        self._gdn_commit_batched: bool = False
        self._gdn_commit_batched_cfg: tuple[int, ...] = ()
        self._gdn_commit_dev_graph: Any = None
        self._gdn_commit_dev_failed: bool = False
        self._gdn_commit_dev_keys: tuple[int, int] | None = None
        self._r4_compact_meta_cache: dict[int, tuple[Any, Any]] = {}
        self._tree_sync_gpu: torch.Tensor | None = None
        self._tree_accept_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._tree_accept_n_keep_i32: torch.Tensor | None = None
        self._tree_accept_packed_gpu: torch.Tensor | None = None
        self._tree_accept_packed_host: torch.Tensor | None = None
        self._tree_accept_event: Any = None
        self._static_i32_scalars: dict[int, torch.Tensor] = {}
        self._custom_tap_layer_ids: tuple[int, ...] | None = None
        self._last_hidden_tap: torch.Tensor | None = None
        self._last_pre_norm_hidden_tap: torch.Tensor | None = None
        self._last_layer_taps: tuple[torch.Tensor, ...] = ()
        self._native_mtp_drafter: Any = None
        self._native_mtp_auto_probed: bool = False
        self.draft_model = draft_model
        self.draft_bits = draft_bits
        self._draft_router: Any = None
        if draft_model is not None:
            try:
                from .chat_drafters import load_draft_model_router

                self._draft_router = load_draft_model_router(
                    draft_model,
                    self,
                    draft_bits=draft_bits,
                    max_seq_len=self.max_seq_len,
                )
                tap_ids = getattr(self._draft_router, "target_layer_ids", None)
                if tap_ids is not None:
                    self.set_tap_layers(tap_ids)
            except Exception as exc:
                import sys

                print(
                    f"[mate] Warning: could not load draft model {draft_model!r} ({exc}); "
                    "continuing without speculative drafter.",
                    file=sys.stderr,
                    flush=True,
                )
                self._draft_router = None

        from ._autotune import autotune_trellis_linears

        autotune_trellis_linears(self, out_dtype=self.dtype)

    @property
    def cuda_graph_active(self) -> bool:
        return bool(
            self._graph_captured
            or self._greedy_graph_captured
            or bool(self._m_graphs)
            or bool(self._gdn_verify_graphs)
            or bool(self._gdn_verify_greedy_graphs)
        )

    @property
    def captured_graph_widths(self) -> list[int]:
        widths: set[int] = set()
        for mkey in self._m_graphs.keys():
            widths.add(mkey[0] if isinstance(mkey, tuple) else int(mkey))
        for gkey in self._gdn_verify_graphs.keys():
            widths.add(gkey[0])
        for gkey in self._gdn_verify_greedy_graphs.keys():
            widths.add(gkey[0])
        if self._graph_captured or self._greedy_graph_captured:
            widths.add(1)
        return sorted(widths)

    @property
    def has_gdn_layers(self) -> bool:
        """Whether this runner has Gated DeltaNet recurrent layers requiring state checkpointing."""
        return bool(self._gdn_rec_states)

    @staticmethod
    def _snapshot_ckpt_tensor(t: torch.Tensor, *, to_cpu_pinned: bool) -> torch.Tensor:
        if to_cpu_pinned and t.is_cuda:
            buf = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            buf.copy_(t, non_blocking=False)
            return buf
        return t.detach().clone()

    def export_gdn_checkpoint(self, *, to_cpu_pinned: bool = True) -> dict[str, Any]:
        """Snapshot per-layer GDN recurrent states, conv1d buffers, and sequence metadata.

        When ``to_cpu_pinned=True`` and tensors reside on CUDA, buffers are copied into
        pinned host RAM so multi-turn prefix checkpoints do not occupy VRAM.
        """
        if self._gdn_rec_states:
            if self._gdn_ckpt_dirty_from_m1:
                self._sync_gdn_ckpt_from_m1()
            self._ensure_gdn_conv_synced(self._seq_len)
        tape_len = int(self._gdn_tape_len)
        kv_seq_len = (
            int(self._uniform_kv.seq_len)
            if self._uniform_kv is not None
            else (
                int(self._sparse_r4_kv.seq_len)
                if self._sparse_r4_kv is not None
                else (
                    int(self._mla_fp4_kv.seq_len)
                    if self._mla_fp4_kv is not None
                    else int(self._seq_len)
                )
            )
        )
        ckpt: dict[str, Any] = {
            "seq_len": int(self._seq_len),
            "kv_seq_len": kv_seq_len,
            "has_gdn": bool(self._gdn_rec_states),
            "num_gdn_layers": len(self._gdn_rec_states),
            "gdn_ckpt_seq_len": int(self._gdn_ckpt_seq_len),
            "gdn_tape_len": tape_len,
            "gdn_conv_seq_len": int(self._gdn_conv_seq_len),
            "gdn_state_fp8": bool(self.gdn_state_fp8),
            "gdn_rec_states": {
                int(k): self._snapshot_ckpt_tensor(v, to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_rec_states.items()
            },
            "gdn_conv_states": {
                int(k): self._snapshot_ckpt_tensor(v, to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_conv_states.items()
            },
            "gdn_ckpt_conv_states": {
                int(k): self._snapshot_ckpt_tensor(v, to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_ckpt_conv_states.items()
            },
        }
        if self._gdn_rec_states_fp8:
            ckpt["gdn_rec_states_fp8"] = {
                int(k): self._snapshot_ckpt_tensor(v, to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_rec_states_fp8.items()
            }
        if self._gdn_rec_scales:
            ckpt["gdn_rec_scales"] = {
                int(k): self._snapshot_ckpt_tensor(v, to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_rec_scales.items()
            }
        if tape_len > 0:
            ckpt["gdn_tape_qkv_raw"] = {
                int(k): self._snapshot_ckpt_tensor(v[:, :tape_len, :], to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_tape_qkv_raw.items()
            }
            ckpt["gdn_tape_qkv"] = {
                int(k): self._snapshot_ckpt_tensor(v[:, :tape_len, :], to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_tape_qkv.items()
            }
            ckpt["gdn_tape_a"] = {
                int(k): self._snapshot_ckpt_tensor(v[:, :tape_len, :], to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_tape_a.items()
            }
            ckpt["gdn_tape_b"] = {
                int(k): self._snapshot_ckpt_tensor(v[:, :tape_len, :], to_cpu_pinned=to_cpu_pinned)
                for k, v in self._gdn_tape_b.items()
            }
        return ckpt

    def restore_gdn_checkpoint(self, ckpt: dict[str, Any]) -> None:
        """Restore GDN recurrent states and conv1d buffers in-place, preserving CUDA-Graph addresses."""
        is_cuda = self.device.type == "cuda"

        def _copy_in_place(dst: torch.Tensor, src: torch.Tensor) -> None:
            nb = bool(is_cuda and src.is_pinned())
            dst.copy_(src, non_blocking=nb)

        for k, v in ckpt.get("gdn_rec_states", {}).items():
            _copy_in_place(self._gdn_rec_states[int(k)], v)
        for k, v in ckpt.get("gdn_rec_states_fp8", {}).items():
            if int(k) in self._gdn_rec_states_fp8:
                _copy_in_place(self._gdn_rec_states_fp8[int(k)], v)
        for k, v in ckpt.get("gdn_rec_scales", {}).items():
            if int(k) in self._gdn_rec_scales:
                _copy_in_place(self._gdn_rec_scales[int(k)], v)
        for k, v in ckpt.get("gdn_conv_states", {}).items():
            _copy_in_place(self._gdn_conv_states[int(k)], v)
        ckpt_conv_map = ckpt.get("gdn_ckpt_conv_states")
        if ckpt_conv_map is not None:
            for k, v in ckpt_conv_map.items():
                if int(k) in self._gdn_ckpt_conv_states:
                    _copy_in_place(self._gdn_ckpt_conv_states[int(k)], v)
        else:
            for k, v in ckpt.get("gdn_conv_states", {}).items():
                if int(k) in self._gdn_ckpt_conv_states:
                    _copy_in_place(self._gdn_ckpt_conv_states[int(k)], v)

        tape_len = int(ckpt.get("gdn_tape_len", 0))
        if tape_len > 0:
            for k, v in ckpt.get("gdn_tape_qkv_raw", {}).items():
                _copy_in_place(self._gdn_tape_qkv_raw[int(k)][:, :tape_len, :], v)
            for k, v in ckpt.get("gdn_tape_qkv", {}).items():
                _copy_in_place(self._gdn_tape_qkv[int(k)][:, :tape_len, :], v)
            for k, v in ckpt.get("gdn_tape_a", {}).items():
                _copy_in_place(self._gdn_tape_a[int(k)][:, :tape_len, :], v)
            for k, v in ckpt.get("gdn_tape_b", {}).items():
                _copy_in_place(self._gdn_tape_b[int(k)][:, :tape_len, :], v)

        seq_len = int(ckpt.get("seq_len", 0))
        kv_seq_len = int(ckpt.get("kv_seq_len", seq_len))
        self._gdn_ckpt_seq_len = int(ckpt.get("gdn_ckpt_seq_len", seq_len - tape_len))
        self._gdn_tape_len = tape_len
        self._gdn_conv_seq_len = int(ckpt.get("gdn_conv_seq_len", seq_len))
        self._gdn_ckpt_dirty_from_m1 = False
        self._gdn_conv_dirty_from_ckpt = False
        self._seq_len = seq_len
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = kv_seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(kv_seq_len, c.max_seq_len)
        if self._sparse_r4_kv is not None:
            self._sparse_r4_kv.seq_len = kv_seq_len
            if hasattr(self._sparse_r4_kv, "seq_lens"):
                self._sparse_r4_kv.seq_lens.fill_(kv_seq_len)
            if hasattr(self._sparse_r4_kv, "_host_seq_lens"):
                self._sparse_r4_kv._host_seq_lens[:] = [kv_seq_len] * len(
                    self._sparse_r4_kv._host_seq_lens
                )
        if self._mla_fp4_kv is not None:
            self._mla_fp4_kv.seq_len = kv_seq_len
            if hasattr(self._mla_fp4_kv, "seq_lens"):
                self._mla_fp4_kv.seq_lens.fill_(kv_seq_len)
            if hasattr(self._mla_fp4_kv, "_host_seq_lens"):
                self._mla_fp4_kv._host_seq_lens[:] = [kv_seq_len] * len(
                    self._mla_fp4_kv._host_seq_lens
                )

    @staticmethod
    def _want_pre_norm_hidden(spec: Any) -> bool:
        """Return True when a speculator or its attached MTP drafter consumes pre-final-norm hidden states."""
        if spec is None:
            return False
        if bool(getattr(spec, "pre_norm_hidden", False)):
            return True
        ar_d = getattr(spec, "ar_drafter", None)
        if ar_d is not None and bool(getattr(ar_d, "pre_norm_hidden", False)):
            return True
        mtp_d = getattr(spec, "mtp_drafter", None)
        if mtp_d is not None and bool(getattr(mtp_d, "pre_norm_hidden", False)):
            return True
        return False

    def attach_native_mtp_drafter(
        self,
        model_dir: str | Path,
        *,
        quantize_4bit: bool | None = None,
    ) -> bool:
        """Load and attach a NativeMTPDrafter from ``mtp_drafter.safetensors`` in ``model_dir``.

        Returns True if the drafter was loaded and wired into ``self._draft_router``,
        or False if the checkpoint file or ``NativeMTPDrafter.from_safetensors`` is unavailable.
        """
        p = Path(model_dir)
        mtp_path = p if (p.is_file() and p.suffix == ".safetensors") else (p / "mtp_drafter.safetensors")
        if not mtp_path.is_file():
            return False
        try:
            from .speculative import (
                NativeMTPDrafter,
                UnifiedSpeculatorRouter,
                UnifiedSpeculatorRouterConfig,
            )
        except Exception:
            return False
        loader = getattr(NativeMTPDrafter, "from_safetensors", None)
        if not callable(loader):
            return False

        if quantize_4bit is None:
            use_q4 = False
            env_q4 = os.environ.get("MATE_DRAFTER_INT4", "").strip()
            if env_q4 == "0":
                use_q4 = False
            elif env_q4 == "1":
                use_q4 = True
            elif self.device.type == "cuda" and torch.cuda.is_available():
                has_bare_int4 = False
                try:
                    from .cuda_ext import _ops_spec as _ops_spec_mod
                except Exception:
                    _ops_spec_mod = getattr(cuda_ext, "_ops_spec", None)
                if _ops_spec_mod is not None:
                    has_bare_int4 = bool(
                        getattr(_ops_spec_mod, "has_dflash_int4_ops", lambda: False)()
                    )
                if has_bare_int4:
                    use_q4 = True
                else:
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(self.device)
                        use_q4 = free_bytes < int(1.5 * 1024**3)
                    except Exception:
                        use_q4 = False
        else:
            use_q4 = bool(quantize_4bit)

        mtp_max_seq = min(int(self.max_seq_len), 2048)
        cand_kwargs: dict[str, Any] = {
            "model": self.model,
            "embed_tokens": self._embed_tokens,
            "lm_head": self._lm_head,
            "screened_lm_head": self._screened_bf16_lm_head,
            "device": self.device,
            "dtype": self.dtype,
            "quantize_4bit": use_q4,
            "max_seq_len": mtp_max_seq,
            "config": getattr(self.model, "config", None),
        }
        call_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(loader)
            has_varkw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in sig.parameters.values()
            )
            for k, v in cand_kwargs.items():
                if has_varkw or k in sig.parameters:
                    call_kwargs[k] = v
        except (TypeError, ValueError):
            call_kwargs = {
                "model": self.model,
                "device": self.device,
                "quantize_4bit": use_q4,
            }

        try:
            drafter = loader(str(mtp_path), **call_kwargs)
        except Exception as exc:
            import sys

            print(
                f"[mate] Warning: failed to load NativeMTPDrafter from {mtp_path} ({exc}); "
                "continuing without native MTP drafter.",
                file=sys.stderr,
                flush=True,
            )
            return False
        if drafter is None:
            return False

        self._native_mtp_drafter = drafter
        if self._draft_router is None:
            self._draft_router = UnifiedSpeculatorRouter(
                config=UnifiedSpeculatorRouterConfig(
                    max_verify_len=5,
                    enable_tier1_suffix=False,
                    use_tree_verify=False,
                    use_token_recycling=False,
                ),
                ar_drafter=drafter,
            )
        elif hasattr(self._draft_router, "ar_drafter") and self._draft_router.ar_drafter is None:
            self._draft_router.ar_drafter = drafter
        import sys as _sys

        q_label = "Int4" if use_q4 else "BF16"
        print(
            f"[mate] Attached NativeMTPDrafter ({q_label}, ctx={mtp_max_seq}) from {mtp_path.name}.",
            file=_sys.stderr,
            flush=True,
        )
        return True

    def _maybe_auto_attach_native_mtp(self) -> bool:
        """Auto-attach NativeMTPDrafter if the model checkpoint directory holds mtp_drafter.safetensors."""
        if self._native_mtp_drafter is not None:
            return True
        if self._native_mtp_auto_probed:
            return False
        self._native_mtp_auto_probed = True
        model = self.model
        if model is None:
            return False
        candidates = (
            getattr(model, "_mate_repo_dir", None),
            getattr(getattr(model, "config", None), "_name_or_path", None),
            getattr(model, "_mate_model_dir", None),
            getattr(model, "model_dir", None),
        )
        for cand in candidates:
            if not cand:
                continue
            try:
                p = Path(str(cand))
            except Exception:
                continue
            if (p / "mtp_drafter.safetensors").is_file():
                if self.attach_native_mtp_drafter(p):
                    return True
        return False

    def attach_offload_engine(
        self,
        engine: DoorbellOffloadEngine | None,
        layer_ids: Sequence[int] | None = None,
    ) -> None:
        """Attach or detach a strictly-lossless 3-tier DoorbellOffloadEngine across MoE layers."""
        target_ids = None if layer_ids is None else {int(i) for i in layer_ids}
        moe_cursor = 0
        for sp in self._specs:
            if sp.moe is None:
                continue
            if target_ids is None or sp.layer_idx in target_ids:
                sp.moe.offload_engine = engine
                sp.moe.offload_layer_id = moe_cursor
            moe_cursor += 1
        if target_ids is None:
            self._offload_engine = engine
        else:
            found = next(
                (sp.moe.offload_engine for sp in self._specs if sp.moe is not None and sp.moe.offload_engine is not None),
                None,
            )
            self._offload_engine = found

    def _schedule_offload_prefetch_for_verify(self, token_ids: torch.Tensor) -> None:
        """Invoke non-blocking speculative offload prefetch ahead of verify_tokens when attached."""
        eng = self._offload_engine
        if eng is None:
            for sp in self._specs:
                if sp.moe is not None and sp.moe.offload_engine is not None:
                    eng = sp.moe.offload_engine
                    self._offload_engine = eng
                    break
        if eng is None or not hasattr(eng, "schedule_speculative_prefetch"):
            return

        router_weights: dict[int, torch.Tensor] = {}
        top_k = 2
        with torch.no_grad():
            ids_2d = token_ids if token_ids.ndim == 2 else token_ids.unsqueeze(0)
            draft_h = self._lookup_embed(ids_2d)
            h_dim = int(draft_h.shape[-1])
            for sp in self._specs:
                if sp.moe is None or sp.moe.offload_engine is not eng:
                    continue
                r_w = getattr(sp.moe.router, "weight", None)
                if isinstance(r_w, torch.Tensor) and int(r_w.shape[-1]) == h_dim:
                    router_weights[int(sp.moe.offload_layer_id)] = r_w.detach()
                    top_k = max(top_k, int(sp.moe.top_k))
            if router_weights:
                eng.schedule_speculative_prefetch(
                    draft_h,
                    router_weights,
                    top_k=top_k,
                    current_layer=-1,
                    draft_remaining_ms=0.5,
                )

    def reset_cache(self) -> None:
        self._seq_len = 0
        self._gdn_ckpt_seq_len = 0
        self._gdn_tape_len = 0
        self._gdn_conv_seq_len = 0
        self._gdn_ckpt_dirty_from_m1 = False
        self._gdn_conv_dirty_from_ckpt = False
        if self._uniform_kv is not None:
            self._uniform_kv.reset()
        for c in self._het_r4_caches:
            c.reset()
        if self._sparse_r4_kv is not None:
            self._sparse_r4_kv.reset()
        if self._mla_fp4_kv is not None:
            self._mla_fp4_kv.reset()
        for t in self._gdn_conv_states.values():
            t.zero_()
        for t in self._gdn_ckpt_conv_states.values():
            t.zero_()
        for t in self._gdn_rec_states.values():
            t.zero_()
        for t in self._gdn_rec_states_fp8.values():
            t.zero_()
        for t in self._gdn_rec_scales.values():
            t.fill_(1.0)
        for t in self._sconv_states.values():
            t.zero_()
        for t in self._dyn_conv4_k_rings.values():
            t.zero_()
        for t in self._dyn_conv4_k_pos.values():
            t.zero_()
        for t in self._dyn_conv4_v_rings.values():
            t.zero_()
        for t in self._dyn_conv4_v_pos.values():
            t.zero_()
        for t in self._dyn_conv4_k_hist.values():
            t.zero_()
        for t in self._dyn_conv4_v_hist.values():
            t.zero_()
        self._loop_base_k.clear()
        self._loop_base_v.clear()
        self._loop_pass_mem.clear()
        self._engram_token_history.clear()

    def reset(self) -> None:
        """EngineStepBackend.reset: reset KV caches, GDN checkpoints, and ReplaySSM tape."""
        self.reset_cache()

    def _lookup_embed(self, token_ids_2d: torch.Tensor) -> torch.Tensor:
        if self._pinned_embed_weight is None:
            return self._embed_tokens(token_ids_2d)
        ids_cpu = token_ids_2d.detach().to(device="cpu", dtype=torch.long)
        emb_cpu = F.embedding(
            ids_cpu,
            self._pinned_embed_weight,
            padding_idx=self._pinned_embed_padding_idx,
        )
        if self.device.type == "cuda":
            return emb_cpu.to(device=self.device, dtype=self.dtype, non_blocking=True)
        return emb_cpu.to(device=self.device, dtype=self.dtype)

    def _stage_pinned_embed_m1(self, token_id: torch.Tensor | int) -> None:
        if self._pinned_embed_weight is None or self._static_embed_buf is None:
            return
        tid = int(token_id) if isinstance(token_id, int) else int(token_id.item())
        row_cpu = self._pinned_embed_weight[tid].view(1, 1, -1)
        self._static_embed_buf.copy_(row_cpu, non_blocking=(self.device.type == "cuda"))

    def _verify_graph_uses_corrx0(self) -> bool:
        if not self.gdn_corrx0_enabled:
            return False
        if self.device.type == "cuda" and cuda_ext.is_available():
            return hasattr(
                cuda_ext.get_cuda_ext(), "mate_cuda_conv1d_ring_verify_rollback"
            )
        return True

    def _sync_gdn_ckpt_from_m1(self) -> None:
        """Materialize _gdn_ckpt_conv_states from M=1 _gdn_conv_states on mode transition."""
        if not self._gdn_ckpt_dirty_from_m1:
            return
        conv_pos = int(self._gdn_conv_seq_len)
        for spec in self._specs:
            if isinstance(spec, _GDNLayerSpec):
                idx = spec.layer_idx
                conv_lin = self._gdn_conv_states[idx]
                if self._spec_uses_fused_conv_gdn(spec):
                    shift = conv_pos % spec.conv_kernel_size
                    if shift != 0:
                        conv_lin = torch.roll(conv_lin, shifts=-shift, dims=-1)
                self._gdn_ckpt_conv_states[idx].copy_(conv_lin)
        self._gdn_ckpt_seq_len = conv_pos
        self._gdn_ckpt_dirty_from_m1 = False

    def _ensure_gdn_conv_synced(self, target_pos: int) -> None:
        """Materialize _gdn_conv_states at target_pos lazily when an op actually reads it."""
        if not self._gdn_rec_states:
            return
        tgt = int(target_pos)
        if not self._gdn_conv_dirty_from_ckpt and self._gdn_conv_seq_len == tgt:
            return
        if self._gdn_ckpt_dirty_from_m1:
            self._sync_gdn_ckpt_from_m1()
        tape_len = max(0, tgt - self._gdn_ckpt_seq_len)
        self._restore_gdn_conv_from_ckpt(tape_len)

    def _restore_gdn_conv_from_ckpt(self, tape_len: int) -> None:
        """Reconstruct GDN conv_state at _gdn_ckpt_seq_len + tape_len in O(K)."""
        target_pos = self._gdn_ckpt_seq_len + tape_len
        for spec in self._specs:
            if not isinstance(spec, _GDNLayerSpec):
                continue
            idx = spec.layer_idx
            ksz = spec.conv_kernel_size
            base_conv = self._gdn_ckpt_conv_states[idx]
            if tape_len <= 0:
                conv_lin = base_conv
            elif tape_len >= ksz:
                conv_lin = self._gdn_tape_qkv_raw[idx][:, tape_len - ksz : tape_len, :].transpose(1, 2)
            else:
                raw_tail = self._gdn_tape_qkv_raw[idx][:, :tape_len, :].transpose(1, 2)
                conv_lin = torch.cat([base_conv[:, :, tape_len:], raw_tail], dim=-1)
            if self._spec_uses_fused_conv_gdn(spec):
                shift = target_pos % ksz
                if shift != 0:
                    conv_lin = torch.roll(conv_lin, shifts=shift, dims=-1)
            self._gdn_conv_states[idx].copy_(conv_lin)
        self._gdn_conv_seq_len = target_pos
        self._gdn_conv_dirty_from_ckpt = False

    def _restore_dyn_conv4_rings(self, target_len: int) -> None:
        """Restore per-visit 4-tap dynamic causal conv ring buffers to target_len."""
        cap = self._dyn_conv4_hist_cap
        for rings, poses, hists in (
            (self._dyn_conv4_k_rings, self._dyn_conv4_k_pos, self._dyn_conv4_k_hist),
            (self._dyn_conv4_v_rings, self._dyn_conv4_v_pos, self._dyn_conv4_v_hist),
        ):
            for key, ring in rings.items():
                hist = hists[key]
                ring.zero_()
                for lag in range(1, 4):
                    p = target_len - lag
                    if p >= 0:
                        ring[:, :, p & 3, :].copy_(hist[:, :, p % cap, :])
                poses[key].fill_(target_len)

    def _fold_gdn_tape(self) -> None:
        """Fold committed pending ReplaySSM tape into GDN checkpoints via gdn_treewy_commit."""
        w_valid = int(self._gdn_tape_len)
        if w_valid <= 0:
            return
        if self._gdn_ckpt_dirty_from_m1:
            self._sync_gdn_ckpt_from_m1()
        accept_path_t = torch.arange(w_valid, dtype=torch.int32, device=self.device).unsqueeze(0)
        pos_base = int(self._gdn_ckpt_seq_len)
        cuda_commit_fn = (
            getattr(cuda_ext.get_cuda_ext(), "mate_cuda_gdn_treewy_commit", None)
            if (self.device.type == "cuda" and cuda_ext.is_available())
            else None
        )
        for spec in self._specs:
            if not isinstance(spec, _GDNLayerSpec):
                continue
            idx = spec.layer_idx
            tqkv = self._gdn_tape_qkv[idx][:, :w_valid, :]
            ta = self._gdn_tape_a[idx][:, :w_valid, :]
            tb = self._gdn_tape_b[idx][:, :w_valid, :]
            if self._gdn_dual_fp8_fp32:
                dual_fn = (
                    getattr(cuda_ext.get_cuda_ext(), "mate_cuda_gdn_dual_commit_fp32_to_fp8", None)
                    if (self.device.type == "cuda" and cuda_ext.is_available())
                    else None
                )
                if dual_fn is not None:
                    dual_fn(
                        tqkv,
                        ta,
                        tb,
                        spec.A_log,
                        spec.dt_bias,
                        self._gdn_rec_states[idx],
                        self._gdn_rec_states_fp8[idx],
                        self._gdn_rec_scales[idx],
                        accept_path_t,
                        spec.num_k_heads,
                        spec.num_v_heads,
                        spec.head_k_dim,
                        spec.head_v_dim,
                        float(self.pace_clip_alpha),
                        pos_base,
                    )
                else:
                    gdn_treewy_commit(
                        tqkv,
                        ta,
                        tb,
                        spec.A_log,
                        spec.dt_bias,
                        self._gdn_rec_states[idx],
                        accept_path_t,
                        spec.num_k_heads,
                        spec.num_v_heads,
                        spec.head_k_dim,
                        spec.head_v_dim,
                        state_mode=GDN_STATE_FP32,
                        pace_clip_alpha=self.pace_clip_alpha,
                    )
                    fp8_s, fp8_sc = gdn_state_to_h2_fp8(self._gdn_rec_states[idx])
                    self._gdn_rec_states_fp8[idx].copy_(fp8_s)
                    self._gdn_rec_scales[idx].copy_(fp8_sc)
            elif self.gdn_state_fp8:
                committed = False
                if cuda_commit_fn is not None:
                    try:
                        cuda_commit_fn(
                            tqkv,
                            ta,
                            tb,
                            spec.A_log,
                            spec.dt_bias,
                            self._gdn_rec_states_fp8[idx],
                            self._gdn_rec_scales[idx],
                            accept_path_t,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            spec.head_k_dim,
                            spec.head_v_dim,
                            GDN_STATE_H2_FP8,
                            float(self.pace_clip_alpha),
                            pos_base,
                        )
                        committed = True
                    except TypeError:
                        cuda_commit_fn = None
                if not committed:
                    gdn_treewy_commit(
                        tqkv,
                        ta,
                        tb,
                        spec.A_log,
                        spec.dt_bias,
                        self._gdn_rec_states_fp8[idx],
                        accept_path_t,
                        spec.num_k_heads,
                        spec.num_v_heads,
                        spec.head_k_dim,
                        spec.head_v_dim,
                        state_row_scale_opt=self._gdn_rec_scales[idx],
                        state_mode=GDN_STATE_H2_FP8,
                        pace_clip_alpha=self.pace_clip_alpha,
                    )
            else:
                committed = False
                if cuda_commit_fn is not None:
                    try:
                        cuda_commit_fn(
                            tqkv,
                            ta,
                            tb,
                            spec.A_log,
                            spec.dt_bias,
                            self._gdn_rec_states[idx],
                            None,
                            accept_path_t,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            spec.head_k_dim,
                            spec.head_v_dim,
                            self._gdn_state_mode,
                            0.0,
                            pos_base,
                        )
                        committed = True
                    except TypeError:
                        cuda_commit_fn = None
                if not committed:
                    gdn_treewy_commit(
                        tqkv,
                        ta,
                        tb,
                        spec.A_log,
                        spec.dt_bias,
                        self._gdn_rec_states[idx],
                        accept_path_t,
                        spec.num_k_heads,
                        spec.num_v_heads,
                        spec.head_k_dim,
                        spec.head_v_dim,
                        state_mode=self._gdn_state_mode,
                    )

            ksz = spec.conv_kernel_size
            raw_tail = self._gdn_tape_qkv_raw[idx][:, :w_valid, :].transpose(1, 2)
            if w_valid >= ksz:
                self._gdn_ckpt_conv_states[idx].copy_(raw_tail[:, :, -ksz:])
            else:
                prev_c = self._gdn_ckpt_conv_states[idx]
                self._gdn_ckpt_conv_states[idx].copy_(
                    torch.cat([prev_c[:, :, w_valid:], raw_tail], dim=-1)
                )

        self._gdn_ckpt_seq_len += w_valid
        self._gdn_tape_len = 0
        if self._verify_graph_uses_corrx0():
            self._gdn_conv_dirty_from_ckpt = True
        else:
            self._restore_gdn_conv_from_ckpt(0)

    def crop(self, seq_len: int) -> None:
        """EngineStepBackend.crop: O(1) ReplaySSM GDN rollback + KV/conv/Engram crop."""
        target = int(seq_len)
        if target < 0:
            target = max(0, self._seq_len + target)
        if self._gdn_rec_states and target < self._gdn_ckpt_seq_len:
            raise ValueError(
                f"cannot crop GDN state to {target} before folded checkpoint {self._gdn_ckpt_seq_len}"
            )
        if self._gdn_rec_states:
            if self._gdn_ckpt_dirty_from_m1:
                self._sync_gdn_ckpt_from_m1()
            self._gdn_tape_len = max(0, target - self._gdn_ckpt_seq_len)
            if self._gdn_tape_len >= self.replay_window:
                self._fold_gdn_tape()
            elif self._verify_graph_uses_corrx0():
                self._gdn_conv_dirty_from_ckpt = True
            else:
                self._restore_gdn_conv_from_ckpt(self._gdn_tape_len)
        if self._dyn_conv4_k_rings or self._dyn_conv4_v_rings:
            self._restore_dyn_conv4_rings(target)
        self._seq_len = target
        if self._uniform_kv is not None:
            self._uniform_kv.crop(target)
        for c in self._het_r4_caches:
            c.crop(min(target, c.max_seq_len))
        if self._sparse_r4_kv is not None:
            self._sparse_r4_kv.crop(target)
        if self._mla_fp4_kv is not None:
            self._mla_fp4_kv.crop(target)
        if self._engram_token_history:
            del self._engram_token_history[target:]

    def _ensure_gdn_commit_graph(self) -> bool:
        if self._gdn_commit_graph is not None:
            return True
        if (
            self._gdn_commit_failed
            or not self.use_cuda_graph
            or self.device.type != "cuda"
            or not cuda_ext.is_available()
            or not self._gdn_rec_states
            or self.gdn_state_fp8
            or self._gdn_dual_fp8_fp32
            or self._gdn_tape_cap < 16
        ):
            return False
        ext = cuda_ext.get_cuda_ext()
        cuda_commit_batched_fn = getattr(ext, "mate_cuda_gdn_treewy_commit_batched", None)
        cuda_commit_fn = getattr(ext, "mate_cuda_gdn_treewy_commit", None)
        if cuda_commit_batched_fn is None and cuda_commit_fn is None:
            return False
        gdn_specs = [sp for sp in self._specs if isinstance(sp, _GDNLayerSpec)]
        if not gdn_specs:
            return False

        ksz_set = sorted({int(sp.conv_kernel_size) for sp in gdn_specs})
        ksz_offsets: dict[int, int] = {}
        cur_off = 16
        for ksz in ksz_set:
            ksz_offsets[ksz] = cur_off
            cur_off += ksz

        host_pack = torch.full(
            (cur_off,), -1, dtype=torch.int32, pin_memory=torch.cuda.is_available()
        )
        host_pack[0] = 0
        for ksz, off in ksz_offsets.items():
            for t in range(ksz):
                host_pack[off + t] = t
        dev_pack = host_pack.to(device=self.device)
        path_view = dev_pack[:16].view(1, 16)

        dtype_codes = {
            torch.float32: 0,
            torch.float16: 1,
            torch.bfloat16: 2,
        }
        use_batched = False
        batched_ptr_bufs: tuple[torch.Tensor, ...] = ()
        batched_cfg: tuple[int, ...] = ()
        if cuda_commit_batched_fn is not None and len(ksz_set) == 1:
            sp0 = gdn_specs[0]
            idx0 = sp0.layer_idx
            nk0 = int(sp0.num_k_heads)
            nv0 = int(sp0.num_v_heads)
            ksz0 = int(sp0.conv_kernel_size)
            qkv_dim0 = (nk0 * 2 + nv0) * 128
            rec0 = self._gdn_rec_states[idx0]
            conv0 = self._gdn_ckpt_conv_states[idx0]
            tqkv0 = self._gdn_tape_qkv[idx0]
            ta0 = self._gdn_tape_a[idx0]
            tb0 = self._gdn_tape_b[idx0]
            traw0 = self._gdn_tape_qkv_raw[idx0]
            smode = int(self._gdn_state_mode)
            if smode < 0:
                if rec0.dtype == torch.float32:
                    smode = 0
                elif rec0.dtype == torch.bfloat16:
                    smode = 1
            state_dtype_ok = (smode == 0 and rec0.dtype == torch.float32) or (
                smode == 1 and rec0.dtype == torch.bfloat16
            )
            if (
                state_dtype_ok
                and int(sp0.head_k_dim) == 128
                and int(sp0.head_v_dim) == 128
                and 1 <= ksz0 <= 8
                and nk0 > 0
                and nv0 > 0
                and (nv0 % nk0 == 0)
                and int(sp0.conv_dim) == qkv_dim0
                and tqkv0.dtype in dtype_codes
                and ta0.dtype in dtype_codes
                and tb0.dtype in dtype_codes
                and sp0.A_log.dtype in dtype_codes
                and sp0.dt_bias.dtype in dtype_codes
                and conv0.dtype in dtype_codes
                and traw0.dtype == conv0.dtype
            ):
                uniform_ok = True
                for sp in gdn_specs:
                    idx = sp.layer_idx
                    tqkv = self._gdn_tape_qkv[idx]
                    ta = self._gdn_tape_a[idx]
                    tb = self._gdn_tape_b[idx]
                    rec = self._gdn_rec_states[idx]
                    conv = self._gdn_ckpt_conv_states[idx]
                    traw = self._gdn_tape_qkv_raw[idx]
                    if (
                        int(sp.num_k_heads) != nk0
                        or int(sp.num_v_heads) != nv0
                        or int(sp.head_k_dim) != 128
                        or int(sp.head_v_dim) != 128
                        or int(sp.conv_dim) != qkv_dim0
                        or int(sp.conv_kernel_size) != ksz0
                        or tqkv.dtype != tqkv0.dtype
                        or ta.dtype != ta0.dtype
                        or tb.dtype != tb0.dtype
                        or sp.A_log.dtype != sp0.A_log.dtype
                        or sp.dt_bias.dtype != sp0.dt_bias.dtype
                        or rec.dtype != rec0.dtype
                        or conv.dtype != conv0.dtype
                        or traw.dtype != conv0.dtype
                        or not (
                            tqkv.is_contiguous()
                            and ta.is_contiguous()
                            and tb.is_contiguous()
                            and sp.A_log.is_contiguous()
                            and sp.dt_bias.is_contiguous()
                            and rec.is_contiguous()
                            and conv.is_contiguous()
                            and traw.is_contiguous()
                        )
                        or not (
                            tqkv.shape[0] == 1
                            and tqkv.shape[1] >= 16
                            and tqkv.shape[2] == qkv_dim0
                            and ta.shape[0] == 1
                            and ta.shape[1] >= 16
                            and ta.shape[2] == nv0
                            and tb.shape[0] == 1
                            and tb.shape[1] >= 16
                            and tb.shape[2] == nv0
                            and rec.shape == (1, nv0, 128, 128)
                            and conv.shape == (1, qkv_dim0, ksz0)
                            and traw.shape[0] == 1
                            and traw.shape[1] >= 16
                            and traw.shape[2] == qkv_dim0
                        )
                    ):
                        uniform_ok = False
                        break
                if uniform_ok:
                    batched_ptr_bufs = (
                        torch.tensor(
                            [self._gdn_tape_qkv[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [self._gdn_tape_a[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [self._gdn_tape_b[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [sp.A_log.data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [sp.dt_bias.data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [self._gdn_rec_states[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [self._gdn_ckpt_conv_states[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                        torch.tensor(
                            [self._gdn_tape_qkv_raw[sp.layer_idx].data_ptr() for sp in gdn_specs],
                            dtype=torch.int64,
                            device=self.device,
                        ),
                    )
                    batched_cfg = (
                        nk0,
                        nv0,
                        qkv_dim0,
                        ksz0,
                        smode,
                        dtype_codes[tqkv0.dtype],
                        dtype_codes[ta0.dtype],
                        dtype_codes[tb0.dtype],
                        dtype_codes[sp0.A_log.dtype],
                        dtype_codes[sp0.dt_bias.dtype],
                        dtype_codes[conv0.dtype],
                    )
                    use_batched = True

        if not use_batched and cuda_commit_fn is None:
            return False

        saved_rec = {sp.layer_idx: self._gdn_rec_states[sp.layer_idx].clone() for sp in gdn_specs}
        saved_conv = {sp.layer_idx: self._gdn_ckpt_conv_states[sp.layer_idx].clone() for sp in gdn_specs}

        if use_batched:
            assert cuda_commit_batched_fn is not None
            (
                qkv_ptrs,
                a_ptrs,
                b_ptrs,
                alog_ptrs,
                dt_ptrs,
                state_ptrs,
                conv_ckpt_ptrs,
                tape_raw_ptrs,
            ) = batched_ptr_bufs
            (
                nk0,
                nv0,
                qkv_dim0,
                ksz0,
                smode,
                qkv_code,
                a_code,
                b_code,
                alog_code,
                dt_code,
                conv_code,
            ) = batched_cfg
            conv_off = ksz_offsets[ksz0]
            conv_idx_view = dev_pack[conv_off : conv_off + ksz0]

            def _body() -> None:
                cuda_commit_batched_fn(
                    qkv_ptrs,
                    a_ptrs,
                    b_ptrs,
                    alog_ptrs,
                    dt_ptrs,
                    state_ptrs,
                    None,
                    path_view,
                    conv_ckpt_ptrs,
                    tape_raw_ptrs,
                    conv_idx_view,
                    16,
                    nk0,
                    nv0,
                    qkv_dim0,
                    ksz0,
                    smode,
                    qkv_code,
                    a_code,
                    b_code,
                    alog_code,
                    dt_code,
                    0,
                    conv_code,
                    0.0,
                    0,
                )
        else:
            assert cuda_commit_fn is not None

            def _body() -> None:
                conv_idx_long = {
                    ksz: dev_pack[off : off + ksz].to(dtype=torch.long)
                    for ksz, off in ksz_offsets.items()
                }
                for sp in gdn_specs:
                    idx = sp.layer_idx
                    cuda_commit_fn(
                        self._gdn_tape_qkv[idx][:, :16, :],
                        self._gdn_tape_a[idx][:, :16, :],
                        self._gdn_tape_b[idx][:, :16, :],
                        sp.A_log,
                        sp.dt_bias,
                        self._gdn_rec_states[idx],
                        None,
                        path_view,
                        sp.num_k_heads,
                        sp.num_v_heads,
                        sp.head_k_dim,
                        sp.head_v_dim,
                        self._gdn_state_mode,
                        0.0,
                    )
                    ksz = int(sp.conv_kernel_size)
                    prev_t = self._gdn_ckpt_conv_states[idx].transpose(1, 2)
                    comb = torch.cat((prev_t, self._gdn_tape_qkv_raw[idx][:, :16, :]), dim=1)
                    self._gdn_ckpt_conv_states[idx].copy_(
                        comb.index_select(1, conv_idx_long[ksz]).transpose(1, 2)
                    )

        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    with torch.no_grad():
                        _body()
            torch.cuda.current_stream(self.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                with torch.no_grad():
                    _body()

            for idx, r_bak in saved_rec.items():
                self._gdn_rec_states[idx].copy_(r_bak)
            for idx, c_bak in saved_conv.items():
                self._gdn_ckpt_conv_states[idx].copy_(c_bak)

            self._gdn_commit_host_pack = host_pack
            self._gdn_commit_dev_pack = dev_pack
            self._gdn_commit_ksz_offsets = ksz_offsets
            self._gdn_commit_ptr_bufs = batched_ptr_bufs
            self._gdn_commit_batched = use_batched
            self._gdn_commit_batched_cfg = batched_cfg
            self._gdn_commit_graph = g
            return True
        except (RuntimeError, TypeError, ValueError, AttributeError):
            for idx, r_bak in saved_rec.items():
                self._gdn_rec_states[idx].copy_(r_bak)
            for idx, c_bak in saved_conv.items():
                self._gdn_ckpt_conv_states[idx].copy_(c_bak)
            self._gdn_commit_failed = True
            return False

    def _ensure_gdn_commit_dev_graph(
        self, acc_path_buf: torch.Tensor, n_keep_buf: torch.Tensor
    ) -> bool:
        keys = (int(acc_path_buf.data_ptr()), int(n_keep_buf.data_ptr()))
        if self._gdn_commit_dev_graph is not None and self._gdn_commit_dev_keys == keys:
            return True
        if (
            self._gdn_commit_dev_failed
            or acc_path_buf.dtype != torch.int32
            or acc_path_buf.numel() < 16
            or n_keep_buf.dtype != torch.int32
            or n_keep_buf.numel() < 1
            or not self._ensure_gdn_commit_graph()
            or not self._gdn_commit_batched
            or not self._gdn_commit_ptr_bufs
            or not self._gdn_commit_batched_cfg
        ):
            return False
        from .cuda_ext import _ops_gdn as _ops_gdn_mod

        if not _ops_gdn_mod.has_gdn_treewy_commit_batched_n_keep_dev():
            return False

        gdn_specs = [sp for sp in self._specs if isinstance(sp, _GDNLayerSpec)]
        if not gdn_specs:
            return False

        (
            qkv_ptrs,
            a_ptrs,
            b_ptrs,
            alog_ptrs,
            dt_ptrs,
            state_ptrs,
            conv_ckpt_ptrs,
            tape_raw_ptrs,
        ) = self._gdn_commit_ptr_bufs
        (
            nk0,
            nv0,
            qkv_dim0,
            ksz0,
            smode,
            qkv_code,
            a_code,
            b_code,
            alog_code,
            dt_code,
            conv_code,
        ) = self._gdn_commit_batched_cfg

        # Preserve live tree_accept outputs in acc_path_buf / n_keep_buf across graph capture.
        saved_acc = acc_path_buf[:16].clone()
        saved_nk = n_keep_buf[:1].clone()
        saved_rec = {sp.layer_idx: self._gdn_rec_states[sp.layer_idx].clone() for sp in gdn_specs}
        saved_conv = {sp.layer_idx: self._gdn_ckpt_conv_states[sp.layer_idx].clone() for sp in gdn_specs}

        acc_path_buf[:16].fill_(-1)
        acc_path_buf[0] = 0
        n_keep_buf[0] = 1
        path_view = acc_path_buf[:16].view(1, 16)
        nk_view = n_keep_buf[:1]

        def _body_dev() -> None:
            _ops_gdn_mod.gdn_treewy_commit_batched(
                qkv_ptrs,
                a_ptrs,
                b_ptrs,
                alog_ptrs,
                dt_ptrs,
                state_ptrs,
                None,
                path_view,
                conv_ckpt_ptrs,
                tape_raw_ptrs,
                None,
                16,
                nk0,
                nv0,
                qkv_dim0,
                ksz0,
                smode,
                qkv_code,
                a_code,
                b_code,
                alog_code,
                dt_code,
                0,
                conv_code,
                0.0,
                0,
                n_keep_dev=nk_view,
            )

        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    with torch.no_grad():
                        _body_dev()
            torch.cuda.current_stream(self.device).wait_stream(s)

            g_dev = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dev):
                with torch.no_grad():
                    _body_dev()

            for idx, r_bak in saved_rec.items():
                self._gdn_rec_states[idx].copy_(r_bak)
            for idx, c_bak in saved_conv.items():
                self._gdn_ckpt_conv_states[idx].copy_(c_bak)
            acc_path_buf[:16].copy_(saved_acc)
            n_keep_buf[:1].copy_(saved_nk)

            self._gdn_commit_dev_graph = g_dev
            self._gdn_commit_dev_keys = keys
            return True
        except (RuntimeError, TypeError, ValueError, AttributeError):
            for idx, r_bak in saved_rec.items():
                self._gdn_rec_states[idx].copy_(r_bak)
            for idx, c_bak in saved_conv.items():
                self._gdn_ckpt_conv_states[idx].copy_(c_bak)
            acc_path_buf[:16].copy_(saved_acc)
            n_keep_buf[:1].copy_(saved_nk)
            self._gdn_commit_dev_failed = True
            return False

    def _get_r4_compact_meta(self, cache: Any) -> tuple[Any, ...] | None:
        if (
            cache is None
            or getattr(cache, "device", None) != self.device
            or not hasattr(cache, "k_packed")
            or not hasattr(cache, "v_packed")
            or not hasattr(cache, "k_scales")
            or not hasattr(cache, "v_scales")
        ):
            return None
        num_layers = int(getattr(cache, "num_layers", 0))
        n_kv_heads = int(getattr(cache, "n_kv_heads", 0))
        max_seq = int(getattr(cache, "max_seq_len", 0))
        if (
            num_layers <= 0
            or n_kv_heads <= 0
            or max_seq <= 0
            or len(cache.k_packed) != num_layers
            or len(cache.v_packed) != num_layers
            or len(cache.k_scales) != num_layers
            or len(cache.v_scales) != num_layers
        ):
            return None

        key = (
            tuple(t.data_ptr() for t in cache.k_packed),
            tuple(t.data_ptr() for t in cache.v_packed),
            tuple(t.data_ptr() for t in cache.k_scales),
            tuple(t.data_ptr() for t in cache.v_scales),
        )
        cid = id(cache)
        cached = self._r4_compact_meta_cache.get(cid)
        if cached is not None and cached[0] == key:
            return cached[1]

        kp0 = cache.k_packed[0]
        vp0 = cache.v_packed[0]
        ks0 = cache.k_scales[0]
        vs0 = cache.v_scales[0]
        kp_eb = int(kp0.element_size())
        vp_eb = int(vp0.element_size())
        ks_eb = int(ks0.element_size())
        vs_eb = int(vs0.element_size())
        if (
            kp0.ndim != 4
            or vp0.ndim != 4
            or ks0.ndim != 4
            or vs0.ndim != 4
            or kp_eb != vp_eb
            or kp_eb not in (1, 2, 4)
            or ks_eb != vs_eb
            or ks_eb not in (2, 4)
            or int(ks0.shape[3]) != int(vs0.shape[3])
        ):
            return None
        kp_stride = int(kp0.shape[3])
        vp_stride = int(vp0.shape[3])
        ks_stride = int(ks0.shape[3])
        exp_kp = (1, n_kv_heads, max_seq, kp_stride)
        exp_vp = (1, n_kv_heads, max_seq, vp_stride)
        exp_ks = (1, n_kv_heads, max_seq, ks_stride)
        for idx in range(num_layers):
            kp = cache.k_packed[idx]
            vp = cache.v_packed[idx]
            ks = cache.k_scales[idx]
            vs = cache.v_scales[idx]
            if (
                kp.device != self.device
                or vp.device != self.device
                or ks.device != self.device
                or vs.device != self.device
                or not (
                    kp.is_contiguous()
                    and vp.is_contiguous()
                    and ks.is_contiguous()
                    and vs.is_contiguous()
                )
                or tuple(kp.shape) != exp_kp
                or tuple(vp.shape) != exp_vp
                or tuple(ks.shape) != exp_ks
                or tuple(vs.shape) != exp_ks
                or int(kp.element_size()) != kp_eb
                or int(vp.element_size()) != kp_eb
                or int(ks.element_size()) != ks_eb
                or int(vs.element_size()) != ks_eb
            ):
                return None

        meta = (
            torch.tensor(key[0], dtype=torch.int64, device=self.device),
            torch.tensor(key[1], dtype=torch.int64, device=self.device),
            torch.tensor(key[2], dtype=torch.int64, device=self.device),
            torch.tensor(key[3], dtype=torch.int64, device=self.device),
            kp_stride,
            vp_stride,
            ks_stride,
            kp_eb,
            ks_eb,
            max_seq,
            n_kv_heads,
        )
        self._r4_compact_meta_cache[cid] = (key, meta)
        return meta

    def _try_enqueue_compact_kv_path_dev(
        self,
        start_pos: int,
        acc_path_buf: torch.Tensor,
        n_keep_buf: torch.Tensor,
        m_tok: int,
    ) -> bool:
        """Enqueue GPU-direct R4KV compaction + GDN commit before host sync."""
        s0 = int(start_pos)
        m = int(m_tok)
        if (
            self.device.type != "cuda"
            or m <= 0
            or m > 16
            or self._het_k_bufs
            or self._het_v_bufs
            or self._dyn_conv4_k_rings
            or self._dyn_conv4_v_rings
        ):
            return False

        from .cuda_ext import _ops_spec as _ops_spec_mod

        r4_metas: list[tuple[Any, ...]] = []
        caches_to_check: list[Any] = []
        if self._uniform_kv is not None:
            caches_to_check.append(self._uniform_kv)
        caches_to_check.extend(self._het_r4_caches)
        if caches_to_check:
            if not _ops_spec_mod.has_r4kv_compact_batched_n_keep_dev():
                return False
            for c in caches_to_check:
                meta = self._get_r4_compact_meta(c)
                if meta is None:
                    return False
                r4_metas.append(meta)

        has_gdn = bool(self._gdn_rec_states)
        if has_gdn:
            if (
                s0 != self._gdn_ckpt_seq_len
                or self._gdn_ckpt_dirty_from_m1
                or not self._ensure_gdn_commit_dev_graph(acc_path_buf, n_keep_buf)
            ):
                return False

        path_slice = acc_path_buf[:m]
        nk_slice = n_keep_buf[:1]
        for (
            kp_ptrs,
            vp_ptrs,
            ks_ptrs,
            vs_ptrs,
            kp_stride,
            vp_stride,
            ks_stride,
            kp_eb,
            ks_eb,
            max_seq,
            n_kv_heads,
        ) in r4_metas:
            _ops_spec_mod.r4kv_compact_batched(
                kp_ptrs,
                vp_ptrs,
                ks_ptrs,
                vs_ptrs,
                path_slice,
                s0,
                max_seq,
                n_kv_heads,
                kp_stride,
                ks_stride,
                kp_eb,
                ks_eb,
                vp_stride,
                n_keep_dev=nk_slice,
            )
        if has_gdn:
            assert self._gdn_commit_dev_graph is not None
            self._gdn_commit_dev_graph.replay()
        return True

    def _finish_compact_kv_path_dev(self, start_pos: int, acc_idx: Sequence[int]) -> None:
        """Update host-side KV/GDN metadata after a GPU-direct compact+commit finishes."""
        s0 = int(start_pos)
        p_list = [int(i) for i in acc_idx]
        n_keep = len(p_list)
        target = s0 + n_keep
        if self._engram_token_history:
            if n_keep > 0 and p_list != list(range(n_keep)):
                base_hist = self._engram_token_history[:s0]
                tail_src = self._engram_token_history[s0:]
                kept_tail = [tail_src[i] for i in p_list if 0 <= i < len(tail_src)]
                self._engram_token_history = base_hist + kept_tail
            del self._engram_token_history[target:]
        if self._gdn_rec_states:
            self._gdn_ckpt_seq_len = target
            self._gdn_tape_len = 0
            if self._verify_graph_uses_corrx0():
                self._gdn_conv_dirty_from_ckpt = True
            else:
                self._restore_gdn_conv_from_ckpt(0)
        self._seq_len = target
        if self._uniform_kv is not None:
            self._uniform_kv.crop(target)
        for c in self._het_r4_caches:
            c.crop(min(target, c.max_seq_len))
        if self._sparse_r4_kv is not None:
            self._sparse_r4_kv.crop(target)
        if self._mla_fp4_kv is not None:
            self._mla_fp4_kv.crop(target)

    def _commit_gdn_path_fast(self, start_pos: int, p_list: list[int]) -> bool:
        n_keep = len(p_list)
        if (
            not self._gdn_rec_states
            or n_keep <= 0
            or n_keep > 16
            or int(start_pos) != self._gdn_ckpt_seq_len
            or self._gdn_ckpt_dirty_from_m1
            or max(p_list) >= 16
            or min(p_list) < 0
            or not self._ensure_gdn_commit_graph()
        ):
            return False
        assert self._gdn_commit_host_pack is not None
        assert self._gdn_commit_dev_pack is not None
        assert self._gdn_commit_graph is not None

        hp = self._gdn_commit_host_pack
        for j in range(n_keep):
            hp[j] = p_list[j]
        for j in range(n_keep, 16):
            hp[j] = -1
        for ksz, off in self._gdn_commit_ksz_offsets.items():
            for t in range(ksz):
                logical = n_keep - ksz + t
                hp[off + t] = (ksz + logical) if logical < 0 else (ksz + p_list[logical])

        self._gdn_commit_dev_pack.copy_(hp, non_blocking=True)
        self._gdn_commit_graph.replay()
        self._gdn_ckpt_seq_len = int(start_pos) + n_keep
        self._gdn_tape_len = 0
        if self._verify_graph_uses_corrx0():
            self._gdn_conv_dirty_from_ckpt = True
        else:
            self._restore_gdn_conv_from_ckpt(0)
        return True

    def compact_kv_path(self, start_pos: int, path_indices: Sequence[int]) -> None:
        """Compact accepted topological tree KV/GDN slots into contiguous [start_pos : start_pos + L]."""
        s0 = int(start_pos)
        p_list = [int(i) for i in path_indices]
        n_keep = len(p_list)
        non_contig = n_keep > 0 and p_list != list(range(n_keep))
        if non_contig:
            if self._uniform_kv is not None and hasattr(self._uniform_kv, "compact_range"):
                self._uniform_kv.compact_range(s0, p_list)
            for c in self._het_r4_caches:
                if hasattr(c, "compact_range"):
                    c.compact_range(s0, p_list)
            for slot_i, (k_buf, v_buf) in enumerate(zip(self._het_k_bufs, self._het_v_bufs)):
                cap = int(self._het_caps[slot_i])
                for dst_i, src_i in enumerate(p_list):
                    if dst_i != src_i:
                        d_s = (s0 + dst_i) % cap
                        s_s = (s0 + src_i) % cap
                        k_buf[:, :, d_s, :].copy_(k_buf[:, :, s_s, :])
                        v_buf[:, :, d_s, :].copy_(v_buf[:, :, s_s, :])
            if self._engram_token_history:
                base_hist = self._engram_token_history[:s0]
                tail_src = self._engram_token_history[s0:]
                kept_tail = [tail_src[i] for i in p_list if 0 <= i < len(tail_src)]
                self._engram_token_history = base_hist + kept_tail

        if self._commit_gdn_path_fast(s0, p_list):
            target = s0 + n_keep
            if self._dyn_conv4_k_rings or self._dyn_conv4_v_rings:
                self._restore_dyn_conv4_rings(target)
            self._seq_len = target
            if self._uniform_kv is not None:
                self._uniform_kv.crop(target)
            for c in self._het_r4_caches:
                c.crop(min(target, c.max_seq_len))
            if self._sparse_r4_kv is not None:
                self._sparse_r4_kv.crop(target)
            if self._mla_fp4_kv is not None:
                self._mla_fp4_kv.crop(target)
            if self._engram_token_history:
                del self._engram_token_history[target:]
            return

        if non_contig and self._gdn_rec_states and s0 >= self._gdn_ckpt_seq_len:
            tape_prefix = s0 - self._gdn_ckpt_seq_len
            moves = [
                (tape_prefix + dst_i, tape_prefix + src_i)
                for dst_i, src_i in enumerate(p_list)
                if dst_i != src_i
            ]
            if moves:
                dst_t = torch.tensor([m[0] for m in moves], dtype=torch.long, device=self.device)
                src_t = torch.tensor([m[1] for m in moves], dtype=torch.long, device=self.device)
                for idx in self._gdn_rec_states:
                    t_raw = self._gdn_tape_qkv_raw[idx]
                    t_raw.index_copy_(1, dst_t, t_raw.index_select(1, src_t))
                    t_qkv = self._gdn_tape_qkv[idx]
                    t_qkv.index_copy_(1, dst_t, t_qkv.index_select(1, src_t))
                    t_a = self._gdn_tape_a[idx]
                    t_a.index_copy_(1, dst_t, t_a.index_select(1, src_t))
                    t_b = self._gdn_tape_b[idx]
                    t_b.index_copy_(1, dst_t, t_b.index_select(1, src_t))
        self.crop(s0 + n_keep)

    def set_tap_layers(self, layer_ids: Sequence[int] | None) -> None:
        if layer_ids is None:
            self._custom_tap_layer_ids = None
        else:
            self._custom_tap_layer_ids = tuple(int(i) for i in layer_ids)

    def _resolve_tap_layers(self, num_taps: int = 5) -> set[int]:
        n_l = len(self._exec_schedule)
        if n_l <= 0:
            return set()
        if self._custom_tap_layer_ids:
            resolved: set[int] = set()
            is_one_based = any(lid == n_l for lid in self._custom_tap_layer_ids) and all(
                lid >= 1 for lid in self._custom_tap_layer_ids
            )
            for lid in self._custom_tap_layer_ids:
                adj = (lid - 1) if is_one_based else lid
                idx = (adj % n_l) if adj < 0 else min(n_l - 1, adj)
                resolved.add(idx)
            return resolved
        if n_l <= num_taps:
            return set(range(n_l))
        return {int(round(i * (n_l - 1) / float(max(1, num_taps - 1)))) for i in range(num_taps)}

    def memory_stats(self) -> dict[str, Any]:
        """EngineStepBackend.memory_stats: KV cache, GDN FP8/BF16/FP32 state, and frontier stats."""
        if self._uniform_kv is not None:
            stats = dict(self._uniform_kv.memory_stats())
        elif self._het_r4_caches:
            fp16_b = sum(int(c.memory_stats().get("fp16_bytes", 0)) for c in self._het_r4_caches)
            comp_b = sum(int(c.memory_stats().get("compressed_bytes", 0)) for c in self._het_r4_caches)
            stats = {
                "seq_len": self._seq_len,
                "fp16_bytes": fp16_b,
                "compressed_bytes": comp_b,
                "compression_ratio": (fp16_b / comp_b) if comp_b > 0 else 1.0,
            }
        else:
            het_b = sum(int(k.numel() * k.element_size() * 2) for k in self._het_k_bufs)
            stats = {
                "seq_len": self._seq_len,
                "fp16_bytes": het_b,
                "compressed_bytes": het_b,
                "compression_ratio": 1.0,
            }
        if self.gdn_state_fp8:
            gdn_bytes = sum(
                int(t.numel() * t.element_size()) for t in self._gdn_rec_states_fp8.values()
            ) + sum(int(t.numel() * t.element_size()) for t in self._gdn_rec_scales.values())
        else:
            gdn_bytes = sum(int(t.numel() * t.element_size()) for t in self._gdn_rec_states.values())
        stats["gdn_state_bytes"] = gdn_bytes
        stats["gdn_state_fp8"] = bool(self.gdn_state_fp8)
        stats["gdn_state_mode"] = int(self._gdn_state_mode)
        stats["gdn_state_dtype"] = str(self._gdn_state_dtype)
        stats["gdn_tape_len"] = int(self._gdn_tape_len)
        stats["gdn_ckpt_seq_len"] = int(self._gdn_ckpt_seq_len)
        stats["embed_pinned"] = bool(self._pinned_embed_weight is not None)
        stats["embed_vram_saved_bytes"] = int(self._embed_vram_saved_bytes)
        stats["screened_head_active"] = bool(
            self._screened_head_index is not None or self._screened_bf16_lm_head is not None
        )
        stats["captured_graph_widths"] = self.captured_graph_widths
        stats["total_visits"] = len(self._exec_schedule)
        stats["num_logical_visits"] = len(self._exec_schedule)
        stats["hyper_num_branches"] = int(self._hyper_num_branches)
        if self.loop_config is not None:
            stats["num_loops"] = int(self.loop_config.num_loops)
            stats["residual_quant_loop_kv"] = bool(self.loop_config.residual_quant_loop_kv)
        if self._sparse_r4_kv is not None:
            sp_stats = self._sparse_r4_kv.memory_stats()
            stats["sparse_r4_kv"] = sp_stats
            stats["sparse_qsa"] = sp_stats
        if self._mla_fp4_kv is not None:
            mla_stats = self._mla_fp4_kv.memory_stats()
            stats["mla_fp4_kv"] = mla_stats
            stats["mla_fp4"] = mla_stats
        if self._engram_engine is not None:
            stats["engram"] = self._engram_engine.stats()
        return stats

    def _launch_engram_prefetch(
        self,
        token_ids_1d: Sequence[int],
        start_pos: int,
    ) -> PrefetchHandle | None:
        """Pre-Layer-0 non-blocking NGQ2 Engram/PLE prefetch overlapped with Layer 0 compute."""
        if self._engram_engine is None or not token_ids_1d:
            return None
        ctx_len = max(0, int(self._engram_engine.max_order) - 1)
        hist_end = min(int(start_pos), len(self._engram_token_history))
        hist_start = max(0, hist_end - ctx_len)
        prefix = self._engram_token_history[hist_start:hist_end]
        window = prefix + [int(t) for t in token_ids_1d]
        return self._engram_engine.prefetch_for_tokens(window, query_start=len(prefix))

    def _record_engram_tokens(self, token_ids_1d: Sequence[int], start_pos: int) -> None:
        if self._engram_engine is None:
            return
        pos = int(start_pos)
        if pos < len(self._engram_token_history):
            del self._engram_token_history[pos:]
        self._engram_token_history.extend(int(t) for t in token_ids_1d)

    def _ensure_sparse_mla_blocks(self, min_tokens: int) -> None:
        """Ensure block_table[0] has physical blocks allocated before CUDA Graph capture or replay."""
        sparse_kv = getattr(self, "_sparse_r4_kv", None)
        mla_kv = getattr(self, "_mla_fp4_kv", None)
        if sparse_kv is None and mla_kv is None:
            return
        max_bs = int(getattr(self, "max_batch_size", 1))
        target = self.max_seq_len if max_bs == 1 else min(self.max_seq_len, max(1, int(min_tokens)))
        if sparse_kv is not None:
            sparse_kv.ensure_blocks(0, target)
        if mla_kv is not None:
            mla_kv.ensure_blocks(0, target)

    def _sync_sparse_mla_host_seq_len(self, new_len: int, seq_id: int = 0) -> None:
        """Mirror updated decode sequence length into host-side sparse/MLA trackers without GPU sync."""
        sparse_kv = getattr(self, "_sparse_r4_kv", None)
        if sparse_kv is not None:
            sparse_kv.sync_host_seq_len(new_len, seq_id=seq_id)
        mla_kv = getattr(self, "_mla_fp4_kv", None)
        if mla_kv is not None:
            mla_kv.sync_host_seq_len(new_len, seq_id=seq_id)

    def _stage_m1_static_engram(self, tok_id: int, pos_i: int) -> None:
        """Resolve M=1 Engram vector on host/DMA and copy into static GPU buffers before graph replay."""
        static_engram = getattr(self, "_m1_static_engram", None)
        if self._engram_engine is None or not static_engram:
            return
        handle = self._launch_engram_prefetch([int(tok_id)], start_pos=int(pos_i))
        if handle is None:
            return
        emb = self._engram_engine.resolve_prefetch(handle)
        emb_cast = emb.to(device=self.device, dtype=self.dtype, non_blocking=True)
        if emb_cast.ndim == 2:
            emb_cast = emb_cast.unsqueeze(0)
        for buf in static_engram.values():
            buf.copy_(emb_cast, non_blocking=True)

    def _apply_engram_at_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        engram_handle: PrefetchHandle | None,
        resolved_box: list[torch.Tensor | None],
        static_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resolve prefetched Engram/PLE embedding at target layers and fuse into hidden."""
        if self._engram_engine is None or layer_idx not in self._engram_layer_ids:
            return hidden
        if static_emb is not None:
            emb = static_emb
        else:
            if engram_handle is None:
                return hidden
            if resolved_box[0] is None:
                resolved_box[0] = self._engram_engine.resolve_prefetch(engram_handle)
            emb = resolved_box[0].to(device=hidden.device, dtype=hidden.dtype)
            if emb.ndim == 2:
                emb = emb.unsqueeze(0)
        proj, gate = self._engram_layer_mods.get(layer_idx, (None, None))
        if proj is not None:
            emb = proj(emb)
        if gate is not None:
            if callable(gate):
                try:
                    delta = gate(hidden, emb)
                except TypeError:
                    delta = torch.sigmoid(gate(hidden)) * emb
            else:
                delta = emb
        else:
            delta = emb
        delta_cast = delta.to(dtype=hidden.dtype)
        d_h = int(hidden.shape[-1])
        d_e = int(delta_cast.shape[-1])
        if d_e == d_h:
            return hidden + delta_cast
        if d_e < d_h:
            out = hidden.clone()
            out[..., :d_e] = out[..., :d_e] + delta_cast
            return out
        return hidden + delta_cast[..., :d_h]

    def _apply_hyper_res(
        self,
        h_spec: _HyperResSpec,
        h_state: torch.Tensor,
        sublayer_out: torch.Tensor | None,
        norm_mod: nn.Module,
        norm_params: tuple[torch.Tensor, float, float] | None,
        signs_in: torch.Tensor | None = None,
        padded_in: int = 0,
        subspace_dim: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch single-launch HYPER_GR4 / HYPER_IHC4 / HYPER_MEGA_MHC update + RMSNorm."""
        if norm_params is not None:
            nw, eps, w_off = norm_params
        else:
            raw_w = getattr(norm_mod, "weight", None)
            nw = (
                raw_w.detach().to(device=h_state.device, dtype=h_state.dtype)
                if isinstance(raw_w, torch.Tensor)
                else torch.ones((h_state.shape[-1],), dtype=h_state.dtype, device=h_state.device)
            )
            eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", h_spec.eps)))
            w_off = h_spec.weight_offset

        if h_spec.mode == HYPER_GR4:
            assert h_spec.w_down is not None and h_spec.w_up is not None
            assert h_spec.b_pre is not None and h_spec.b_post is not None and h_spec.b_res is not None
            assert h_spec.alpha_scales is not None
            return hyper_gr4(
                h_state,
                h_spec.w_down,
                h_spec.w_up,
                h_spec.b_pre,
                h_spec.b_post,
                h_spec.b_res,
                h_spec.alpha_scales,
                nw,
                sublayer_out=sublayer_out,
                signs_in=signs_in,
                eps=eps,
                weight_offset=w_off,
                padded_in=padded_in,
                subspace_dim=subspace_dim,
                gate_act=h_spec.gate_act,
                combine_after_update=h_spec.combine_after_update,
            )
        if h_spec.mode == HYPER_IHC4:
            assert h_spec.phi_width is not None and h_spec.phi_pre is not None and h_spec.phi_post is not None
            assert h_spec.b_width is not None and h_spec.b_pre is not None and h_spec.b_post is not None
            assert h_spec.alpha_scales is not None
            return hyper_ihc4(
                h_state,
                h_spec.phi_width,
                h_spec.phi_pre,
                h_spec.phi_post,
                h_spec.b_width,
                h_spec.b_pre,
                h_spec.b_post,
                h_spec.alpha_scales,
                nw,
                sublayer_out=sublayer_out,
                signs_in=signs_in,
                eps=eps,
                weight_offset=w_off,
                sinkhorn_iters=h_spec.sinkhorn_iters,
                sinkhorn_eps=h_spec.sinkhorn_eps,
                convex_pre=h_spec.convex_pre,
                padded_in=padded_in,
                subspace_dim=subspace_dim,
                combine_after_update=h_spec.combine_after_update,
            )
        if h_spec.mode == HYPER_MEGA_MHC:
            assert h_spec.phi_all is not None
            assert h_spec.b_pre is not None and h_spec.b_post is not None and h_spec.b_res is not None
            assert h_spec.alpha_scales is not None
            return hyper_mega_mhc(
                h_state,
                h_spec.phi_all,
                h_spec.b_pre,
                h_spec.b_post,
                h_spec.b_res,
                h_spec.alpha_scales,
                nw,
                sublayer_out=sublayer_out,
                phi_rms_weight=h_spec.phi_rms_weight,
                signs_in=signs_in,
                eps=eps,
                weight_offset=w_off,
                sinkhorn_iters=h_spec.sinkhorn_iters,
                sinkhorn_eps=h_spec.sinkhorn_eps,
                padded_in=padded_in,
                subspace_dim=subspace_dim,
                combine_after_update=h_spec.combine_after_update,
            )
        raise ValueError(f"unexpected multi-branch hyper mode: {h_spec.mode}")

    def _run_shared_expert(
        self,
        moe_spec: _MoEBlockSpec,
        x_2d: torch.Tensor,
        x_rot_i8: torch.Tensor | None = None,
        x_scales: torch.Tensor | None = None,
        x_bias: torch.Tensor | None = None,
        sh_gate_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run shared expert reusing MoE rotated INT8 input or fused gate_up projection when available."""
        assert moe_spec.shared_expert is not None
        gu_f = moe_spec.shared_gate_up_fused
        dn_p = moe_spec.shared_down_proj
        if gu_f is not None and gu_f.shared_signs and dn_p is not None:
            act_fn = moe_spec.shared_act_fn if moe_spec.shared_act_fn is not None else F.silu
            use_moe_i8 = (
                x_rot_i8 is not None
                and x_scales is not None
                and moe_spec.shared_uses_moe_signs
                and x_2d.is_cuda
                and gu_f.uses_dp4a_i8(x_2d.dtype)
            )
            can_fused_sh_i8 = (
                self._use_cuda_fusions
                and x_2d.is_cuda
                and cuda_ext.is_available()
                and gu_f.uses_dp4a_i8(x_2d.dtype)
                and gu_f.has_contiguous_packed
                and isinstance(dn_p, _TRELLIS_LIKE)
                and act_fn is F.silu
                and dn_p.uses_dp4a_i8(x_2d.dtype)
                and (use_moe_i8 or gu_f.subspace_dim in (64, 128))
            )
            if can_fused_sh_i8:
                if use_moe_i8:
                    assert x_rot_i8 is not None and x_scales is not None
                    sh_i8, sh_sc, sh_bias = x_rot_i8, x_scales, x_bias
                else:
                    sh_i8, sh_sc = _fwht_quantize_i8_cpu(
                        x_2d, gu_f.signs_in, gu_f.padded_in, gu_f.subspace_dim
                    )
                    sh_bias = None
                defer_gu_dh = (
                    self._swiglu_packed_i8_has_dh
                    and isinstance(gu_f, _FusedDoubleHadamardProjection)
                    and gu_f.has_no_bias
                    and gu_f.subspace_dim_out in (64, 128)
                )
                gu_dh_info: tuple[torch.Tensor, int] | None = None
                if defer_gu_dh:
                    assert isinstance(gu_f, _FusedDoubleHadamardProjection)
                    gu_target: Any = gu_f.inner_fused
                    gu_dh_info = (gu_f.signs_out, gu_f.subspace_dim_out)
                else:
                    gu_target = gu_f
                gu_out = _forward_from_rotated_i8_with_bias(
                    gu_target,
                    sh_i8,
                    sh_sc,
                    out_dtype=x_2d.dtype,
                    x_bias=sh_bias,
                    packed=True,
                )
                act_i8, act_sc, act_bias = _unpack_swiglu_packed_fwht_i8_result(
                    self._call_swiglu_packed_fwht_i8_dh(
                        gu_out,
                        dn_p.signs_in,
                        padded_in=dn_p.padded_in,
                        subspace_dim=dn_p.subspace_dim,
                        dh_info=gu_dh_info,
                    )
                )
                sh_raw = _forward_from_rotated_i8_with_bias(
                    dn_p, act_i8, act_sc, out_dtype=x_2d.dtype, x_bias=act_bias
                )
            elif use_moe_i8:
                assert x_rot_i8 is not None and x_scales is not None
                g_o, u_o = _forward_from_rotated_i8_with_bias(
                    gu_f, x_rot_i8, x_scales, out_dtype=x_2d.dtype, x_bias=x_bias
                )
                sh_raw = dn_p(act_fn(g_o) * u_o)
            else:
                g_o, u_o = gu_f(x_2d)
                sh_raw = dn_p(act_fn(g_o) * u_o)
        else:
            sh_raw = moe_spec.shared_expert(x_2d)
        sh_out = sh_raw.to(torch.float32)
        if moe_spec.shared_expert_gate is not None:
            gate_l = (
                sh_gate_logits
                if sh_gate_logits is not None
                else moe_spec.shared_expert_gate(x_2d)
            )
            sh_out = sh_out * torch.sigmoid(gate_l.to(torch.float32))
        return sh_out

    def _run_moe_block(
        self,
        moe_spec: _MoEBlockSpec,
        h_mlp: torch.Tensor,
        x_rot_i8: torch.Tensor | None = None,
        x_scales: torch.Tensor | None = None,
        x_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute MoE block: Doorbell offload, Grouped T2TC/DP4A, LatentMoE, or PSR dense fallback."""
        orig_shape = h_mlp.shape
        x_2d = h_mlp.reshape(-1, orig_shape[-1])
        x_lat = _apply_optional_proj(x_2d, moe_spec.latent_pre_proj)
        route_in = x_lat if moe_spec.route_on_latent else x_2d
        sh_gate_logits: torch.Tensor | None = None
        if (
            moe_spec.fused_router_gate_weight is not None
            and not moe_spec.route_on_latent
            and route_in.dtype == moe_spec.fused_router_gate_weight.dtype
            and route_in.device == moe_spec.fused_router_gate_weight.device
        ):
            rg_out = F.linear(route_in, moe_spec.fused_router_gate_weight)
            router_logits = rg_out[:, : moe_spec.num_experts]
            sh_gate_logits = rg_out[:, moe_spec.num_experts :]
        else:
            router_logits = moe_spec.router(route_in)
        topk_ids, topk_weights = moe_route_topk(
            router_logits,
            moe_spec.top_k,
            routing_mode=moe_spec.routing_mode,
            router_bias=moe_spec.router_bias,
            route_scale=moe_spec.route_scale,
            renorm=moe_spec.renorm,
        )
        if self._collecting_moe_telemetry:
            flat_ids = topk_ids.detach().reshape(-1)
            valid_ids = flat_ids[flat_ids >= 0]
            self._step_unique_experts_sum += int(torch.unique(valid_ids).numel())
            self._step_moe_layer_count += 1

        # Path 1: Strictly-lossless 3-tier Doorbell offload (0.000e+00 diff vs resident PSR).
        if moe_spec.offload_engine is not None:
            shared_in = moe_spec.shared_expert if (
                moe_spec.latent_pre_proj is None and moe_spec.shared_expert_gate is None
            ) else None
            y_2d = moe_spec.offload_engine.forward_layer(
                moe_spec.offload_layer_id,
                x_lat,
                topk_ids,
                topk_weights,
                shared_expert=shared_in,
            )
            y_2d = _apply_optional_proj(y_2d, moe_spec.latent_post_proj)
            if moe_spec.shared_expert is not None and shared_in is None:
                sh_out = self._run_shared_expert(
                    moe_spec, x_2d, sh_gate_logits=sh_gate_logits
                )
                y_2d = (y_2d.to(torch.float32) + sh_out).to(dtype=h_mlp.dtype)
            return y_2d.to(dtype=h_mlp.dtype).reshape(orig_shape)

        # Path 2: Resident TrellisMoEBlock on CPU with deterministic PSR (bit-exact vs Doorbell).
        if (
            isinstance(moe_spec.raw_moe, TrellisMoEBlock)
            and not (x_2d.is_cuda and cuda_ext.is_available())
            and moe_spec.act_kind == 0
            and moe_spec.latent_pre_proj is None
            and moe_spec.latent_post_proj is None
            and moe_spec.shared_expert_gate is None
            and moe_spec.deterministic_psr
        ):
            y_2d = moe_spec.raw_moe.forward_hybrid_psr(
                x_2d, topk_ids=topk_ids, topk_weights=topk_weights
            )
            return y_2d.to(dtype=h_mlp.dtype).reshape(orig_shape)

        # Path 2.5: Native NVFP4 / MXFP8 grouped MoE slabs.
        if moe_spec.nvfp4_slabs is not None:
            from .cuda_ext import _ops_moe

            fn_nvfp4 = getattr(_ops_moe, "grouped_moe_nvfp4", None)
            if fn_nvfp4 is not None:
                y_2d = _call_grouped_native_moe(
                    fn_nvfp4,
                    "nvfp4",
                    x_lat,
                    topk_ids,
                    topk_weights,
                    moe_spec.nvfp4_slabs,
                    moe_spec,
                    h_mlp.dtype,
                )
                y_2d = _apply_optional_proj(y_2d, moe_spec.latent_post_proj)
                if moe_spec.shared_expert is not None:
                    sh_out = self._run_shared_expert(
                        moe_spec, x_2d, sh_gate_logits=sh_gate_logits
                    )
                    y_2d = (y_2d.to(torch.float32) + sh_out).to(dtype=h_mlp.dtype)
                return y_2d.to(dtype=h_mlp.dtype).reshape(orig_shape)

        if moe_spec.mxfp8_slabs is not None:
            from .cuda_ext import _ops_moe

            fn_mxfp8 = getattr(_ops_moe, "grouped_moe_mxfp8", None)
            if fn_mxfp8 is not None:
                y_2d = _call_grouped_native_moe(
                    fn_mxfp8,
                    "mxfp8",
                    x_lat,
                    topk_ids,
                    topk_weights,
                    moe_spec.mxfp8_slabs,
                    moe_spec,
                    h_mlp.dtype,
                )
                y_2d = _apply_optional_proj(y_2d, moe_spec.latent_post_proj)
                if moe_spec.shared_expert is not None:
                    sh_out = self._run_shared_expert(
                        moe_spec, x_2d, sh_gate_logits=sh_gate_logits
                    )
                    y_2d = (y_2d.to(torch.float32) + sh_out).to(dtype=h_mlp.dtype)
                return y_2d.to(dtype=h_mlp.dtype).reshape(orig_shape)

        # Path 3: Grouped / Latent CPTC-TQIR Trellis MoE slabs (CUDA fast path + CPU reference).
        if moe_spec.trellis_slabs is not None and moe_spec.slot_table is not None:
            slabs = moe_spec.trellis_slabs
            sub_dim = int(slabs["subspace_dim"])
            inp_signs = moe_spec.input_signs_in
            if inp_signs is None:
                inp_signs = slabs.get("input_signs_in")
            if moe_spec.latent_pre_proj is not None or moe_spec.latent_post_proj is not None:
                assert inp_signs is not None
                y_2d = latent_moe_trellis_i8(
                    x_2d,
                    inp_signs,
                    moe_spec.slot_table,
                    slabs["gate_up_packed"],
                    slabs["gate_up_scales"],
                    slabs["down_packed"],
                    slabs["down_scales"],
                    slabs["down_signs_in"],
                    slabs["lut_f32"],
                    int(slabs["hidden_size"]),
                    int(slabs["inter_size"]),
                    sub_dim,
                    int(slabs["bits"]),
                    int(slabs["trellis_depth"]),
                    int(slabs["a0"]),
                    int(slabs["a1"]),
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    latent_pre_proj=moe_spec.latent_pre_proj,
                    latent_post_proj=moe_spec.latent_post_proj,
                    slot_bits=moe_spec.slot_bits,
                    act_kind=moe_spec.act_kind,
                    gate_cap=moe_spec.gate_cap,
                    up_cap=moe_spec.up_cap,
                    out_dtype=h_mlp.dtype,
                    deterministic_psr=moe_spec.deterministic_psr,
                    mixed_slot_table=moe_spec.mixed_slot_table,
                )
            else:
                if x_rot_i8 is None or x_scales is None:
                    assert inp_signs is not None
                    x_rot_i8, x_scales = _fwht_quantize_i8_cpu(
                        x_2d, inp_signs, int(slabs["padded_in"]), sub_dim
                    )
                else:
                    x_rot_i8 = x_rot_i8.reshape(x_2d.shape[0], -1)
                    x_scales = x_scales.reshape(x_2d.shape[0], -1)
                y_2d = grouped_moe_trellis_i8(
                    x_rot_i8,
                    x_scales,
                    topk_ids,
                    topk_weights,
                    moe_spec.slot_table,
                    slabs["gate_up_packed"],
                    slabs["gate_up_scales"],
                    slabs["down_packed"],
                    slabs["down_scales"],
                    slabs["down_signs_in"],
                    slabs["lut_f32"],
                    int(slabs["hidden_size"]),
                    int(slabs["inter_size"]),
                    sub_dim,
                    int(slabs["bits"]),
                    int(slabs["trellis_depth"]),
                    int(slabs["a0"]),
                    int(slabs["a1"]),
                    slot_bits=moe_spec.slot_bits,
                    act_kind=moe_spec.act_kind,
                    gate_cap=moe_spec.gate_cap,
                    up_cap=moe_spec.up_cap,
                    out_dtype=h_mlp.dtype,
                    deterministic_psr=moe_spec.deterministic_psr,
                    mixed_slot_table=moe_spec.mixed_slot_table,
                )
            if moe_spec.shared_expert is not None:
                sh_out = self._run_shared_expert(
                    moe_spec,
                    x_2d,
                    x_rot_i8=x_rot_i8,
                    x_scales=x_scales,
                    x_bias=x_bias,
                    sh_gate_logits=sh_gate_logits,
                )
                y_2d = (y_2d.to(torch.float32) + sh_out).to(dtype=h_mlp.dtype)
            return y_2d.reshape(orig_shape)

        # Path 4: Generic PyTorch experts with deterministic PSR ascending logical expert_id merge.
        experts = moe_spec.routed_experts
        if experts is None:
            return moe_spec.raw_moe(h_mlp)
        batch_m = int(x_lat.shape[0])
        out_dim = int(x_lat.shape[-1])
        ids_cpu = topk_ids.detach().cpu().tolist()
        w_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        y_acc = torch.zeros((batch_m, out_dim), dtype=torch.float32, device=x_lat.device)
        for m in range(batch_m):
            pairs = [
                (int(ids_cpu[m][k_i]), k_i)
                for k_i in range(len(ids_cpu[m]))
                if 0 <= int(ids_cpu[m][k_i]) < moe_spec.num_experts
            ]
            if moe_spec.deterministic_psr:
                pairs.sort(key=lambda item: (item[0], item[1]))
            x_tok = x_lat[m : m + 1]
            acc = torch.zeros((out_dim,), dtype=torch.float32, device=x_lat.device)
            for eid, k_i in pairs:
                exp = experts[eid]
                if hasattr(exp, "gate_proj") and hasattr(exp, "up_proj") and hasattr(exp, "down_proj"):
                    g_v = exp.gate_proj(x_tok)
                    u_v = exp.up_proj(x_tok)
                    act_v = moe_activation_mul(
                        g_v,
                        u_v,
                        act_kind=moe_spec.act_kind,
                        gate_cap=moe_spec.gate_cap,
                        up_cap=moe_spec.up_cap,
                    ).to(dtype=x_tok.dtype)
                    y_e = exp.down_proj(act_v).to(torch.float32)[0]
                else:
                    y_e = exp(x_tok).to(torch.float32)[0]
                acc = acc + y_e * float(w_cpu[m][k_i])
            y_acc[m] = acc
        y_2d = _apply_optional_proj(y_acc.to(dtype=h_mlp.dtype), moe_spec.latent_post_proj)
        if moe_spec.shared_expert is not None:
            sh_out = self._run_shared_expert(moe_spec, x_2d, sh_gate_logits=sh_gate_logits)
            y_2d = (y_2d.to(torch.float32) + sh_out).to(dtype=h_mlp.dtype)
        return y_2d.to(dtype=h_mlp.dtype).reshape(orig_shape)

    def _run_inkling_in_proj(
        self,
        spec: _AttnLayerSpec,
        h_norm: torch.Tensor | None,
        y_q: torch.Tensor | None,
        y_k: torch.Tensor | None,
        y_v: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Compute attention input projections using zero-extra-VRAM fused Inkling weight views when available."""
        fused = spec.inkling_fused_in_proj
        if y_q is not None:
            assert y_k is not None and y_v is not None
            assert spec.q_proj is not None and spec.k_proj is not None
            m_len = int(y_q.shape[1])
            d_dim = int(y_q.shape[-1])
            if (
                int(y_q.shape[0]) == 1
                and m_len == 1
                and y_q.dtype == y_k.dtype
                and y_q.dtype == y_v.dtype
                and y_q.is_contiguous()
                and y_k.is_contiguous()
                and y_v.is_contiguous()
                and y_q.untyped_storage().data_ptr() == y_k.untyped_storage().data_ptr()
                and y_q.untyped_storage().data_ptr() == y_v.untyped_storage().data_ptr()
                and (y_k.storage_offset() - y_q.storage_offset()) == d_dim
                and (y_v.storage_offset() - y_k.storage_offset()) == d_dim
            ):
                y_qkv = y_q.as_strided((1, 3, d_dim), (3 * d_dim, d_dim, 1), y_q.storage_offset())
            else:
                y_qkv = torch.cat((y_q, y_k, y_v), dim=1)
            h_qkv = spec.input_layernorm(y_qkv)
            h_q = h_qkv[:, :m_len, :]
            h_k = h_qkv[:, m_len : 2 * m_len, :]
            h_v = h_qkv[:, 2 * m_len :, :]
            attn_gate_lin: torch.Tensor | None = None
            q_rel_lin: torch.Tensor | None = None
            if fused is not None:
                fused_w, (d_q, d_g, d_r, _, _) = fused
                if d_g > 0 or d_r > 0:
                    qgr_out = F.linear(h_q, fused_w[: d_q + d_g + d_r])
                    off = d_q
                    q_lin = qgr_out[..., :off]
                    if d_g > 0:
                        attn_gate_lin = qgr_out[..., off : off + d_g]
                        off += d_g
                    if d_r > 0:
                        q_rel_lin = qgr_out[..., off : off + d_r]
                else:
                    q_lin = spec.q_proj(h_q)
            else:
                q_lin = spec.q_proj(h_q)
            k_lin = spec.k_proj(h_k)
            v_lin = spec.v_proj(h_v) if spec.v_proj is not None else None
            return q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_q

        assert h_norm is not None
        if fused is not None:
            fused_w, (d_q, d_g, d_r, d_k, _) = fused
            fused_out = F.linear(h_norm, fused_w)
            off = d_q
            q_lin = fused_out[..., :off]
            attn_gate_lin = None
            q_rel_lin = None
            if d_g > 0:
                attn_gate_lin = fused_out[..., off : off + d_g]
                off += d_g
            if d_r > 0:
                q_rel_lin = fused_out[..., off : off + d_r]
                off += d_r
            k_lin = fused_out[..., off : off + d_k]
            v_lin = fused_out[..., off + d_k :]
            return q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_norm

        if spec.qkv_fused is not None and spec.qkv_fused.shared_signs:
            outs = spec.qkv_fused(h_norm)
            if spec.k_eq_v:
                q_lin, k_lin = outs
                v_lin = None
            else:
                q_lin, k_lin, v_lin = outs
        else:
            assert spec.q_proj is not None and spec.k_proj is not None
            q_lin = spec.q_proj(h_norm)
            k_lin = spec.k_proj(h_norm)
            v_lin = spec.v_proj(h_norm) if spec.v_proj is not None else None
        return q_lin, k_lin, v_lin, None, None, h_norm

    def _run_inkling_dyn_conv4(
        self,
        spec: _AttnLayerSpec,
        loop_iter: int,
        h_src: torch.Tensor,
        x_kv: torch.Tensor,
        *,
        is_v: bool,
        start_pos: int | None,
        update_cache: bool,
    ) -> torch.Tensor:
        """Apply per-visit Inkling 4-tap dynamic causal conv to K or V [1, H_kv, M, D]."""
        key = (spec.layer_idx, loop_iter)
        if is_v:
            proj = spec.dyn_conv4_v_proj
            static_taps = spec.dyn_conv4_v_taps
            bias = spec.dyn_conv4_v_bias
            ring = self._dyn_conv4_v_rings.get(key)
            rpos = self._dyn_conv4_v_pos.get(key)
            hist = self._dyn_conv4_v_hist.get(key)
        else:
            proj = spec.dyn_conv4_k_proj
            static_taps = spec.dyn_conv4_k_taps
            bias = spec.dyn_conv4_k_bias
            ring = self._dyn_conv4_k_rings.get(key)
            rpos = self._dyn_conv4_k_pos.get(key)
            hist = self._dyn_conv4_k_hist.get(key)
        if ring is None or rpos is None:
            return x_kv
        m = int(x_kv.shape[2])
        if proj is not None:
            taps = proj(h_src).view(1, m, spec.num_kv_heads, 4).transpose(1, 2).contiguous()
        elif static_taps is not None:
            taps = static_taps
        else:
            return x_kv
        hist_arg: torch.Tensor | None = None
        if update_cache and hist is not None and m > 0:
            if start_pos is not None:
                cap = self._dyn_conv4_hist_cap
                take = min(m, cap)
                src = x_kv[:, :, m - take :, :]
                s_off = (int(start_pos) + (m - take)) % cap
                first = min(take, cap - s_off)
                hist[:, :, s_off : s_off + first, :].copy_(src[:, :, :first, :])
                if first < take:
                    hist[:, :, : take - first, :].copy_(src[:, :, first:, :])
            else:
                hist_arg = hist
        res = x_kv if spec.dyn_conv4_residual else None
        return inkling_dyn_conv4(
            x_kv,
            ring,
            taps,
            rpos,
            residual=res,
            bias=bias,
            update_ring=update_cache,
            advance_ring_pos=update_cache,
            hist=hist_arg,
        )

    def _run_inkling_prefill_vectorized(
        self,
        spec: _AttnLayerSpec,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scales: torch.Tensor | None,
        v_scales: torch.Tensor | None,
        k_bits: int,
        v_bits: int,
        q_rel: torch.Tensor | None,
        attn_gate_bhsd: torch.Tensor | None,
        start_pos: int | None,
        pos_vec: torch.Tensor,
        *,
        het_kv_win: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        block_k: int = 2048,
    ) -> torch.Tensor:
        """Vectorized causal prefill for Inkling attention with exact online softmax tiling."""
        b_sz, n_q_heads, m, dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        n_kv_heads = int(spec.num_kv_heads)
        gqa = n_q_heads // n_kv_heads
        v_eps = float(spec.v_norm_eps or 0.0)
        sw = int(spec.sliding_window or 0)
        qk_clip = float(spec.qk_l2_clip)
        rel_clip = float(spec.rel_l2_clip)
        q_pos_vec = pos_vec.to(device=q.device, dtype=torch.long)
        s0 = int(start_pos) if start_pos is not None else int(q_pos_vec[0].item())
        s1 = s0 + m
        if start_pos is not None:
            q_pos_min = s0
            q_pos_max = s1 - 1
        elif m > 0:
            q_pos_min = int(q_pos_vec.min().item())
            q_pos_max = int(q_pos_vec.max().item())
        else:
            q_pos_min = s0
            q_pos_max = s0

        win_start = max(0, q_pos_min - sw + 1) if sw > 0 else 0
        max_cache_len = self.max_seq_len if het_kv_win is not None else int(k_cache.shape[2])
        eff_end = min(s1, max_cache_len)

        base_scale = float(spec.scaling)
        rel_scale_arg = float(getattr(spec, "rel_scale", -1.0))
        if spec.log_scale_alpha != 0.0 and spec.log_scale_n_floor > 0:
            eff_seq_q = (q_pos_vec + 1).clamp(min=1, max=max_cache_len).to(torch.float32)
            floor_f = float(spec.log_scale_n_floor)
            alpha_f = float(spec.log_scale_alpha)
            scale_mul = torch.where(
                eff_seq_q > floor_f,
                1.0 + alpha_f * torch.log(eff_seq_q / floor_f),
                torch.ones_like(eff_seq_q),
            )
            eff_scale_q: torch.Tensor | None = (base_scale * scale_mul).view(1, 1, m, 1)
            eff_rel_scale_q: torch.Tensor | None = (
                torch.full_like(eff_scale_q, rel_scale_arg)
                if rel_scale_arg >= 0.0
                else eff_scale_q
            )
        else:
            eff_scale_q = None
            eff_rel_scale_q = None

        qf = q.to(torch.float32)
        if qk_clip > 0.0:
            qf = qf * torch.clamp(
                qk_clip / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12),
                max=1.0,
            )
        qf = qf * eff_scale_q if eff_scale_q is not None else qf * base_scale
        mm_dtype = (
            q.dtype
            if (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16))
            else torch.float32
        )
        q_mm = qf.to(mm_dtype)

        rel_lut: torch.Tensor | None = None
        eff_ext = 0
        if q_rel is not None and spec.rel_table is not None:
            qr = q_rel.to(torch.float32)
            if rel_clip > 0.0:
                qr = qr * torch.clamp(
                    rel_clip / torch.sqrt((qr * qr).sum(dim=-1, keepdim=True) + 1e-12),
                    max=1.0,
                )
            if eff_rel_scale_q is not None:
                qr = qr * eff_rel_scale_q
            else:
                qr = qr * (rel_scale_arg if rel_scale_arg >= 0.0 else base_scale)
            rt = spec.rel_table.to(device=q.device, dtype=torch.float32)
            eff_ext = (
                int(spec.rel_extent)
                if (spec.rel_extent > 0 and spec.rel_extent <= int(rt.shape[-2]))
                else int(rt.shape[-2])
            )
            r_src = rt[0] if (rt.ndim == 3 and int(rt.shape[0]) == 1) else rt
            if r_src.ndim == 2:
                r_tbl = r_src[:eff_ext]
                if rel_clip > 0.0:
                    r_tbl = r_tbl * torch.clamp(
                        rel_clip / torch.sqrt((r_tbl * r_tbl).sum(dim=-1, keepdim=True) + 1e-12),
                        max=1.0,
                    )
                rel_lut = torch.matmul(qr, r_tbl.transpose(-2, -1))
            else:
                r_tbl = r_src[:, :eff_ext, :]
                if int(r_tbl.shape[0]) != n_q_heads:
                    r_tbl = r_tbl.repeat_interleave(gqa, dim=0)
                if rel_clip > 0.0:
                    r_tbl = r_tbl * torch.clamp(
                        rel_clip / torch.sqrt((r_tbl * r_tbl).sum(dim=-1, keepdim=True) + 1e-12),
                        max=1.0,
                    )
                rel_lut = torch.matmul(qr, r_tbl.unsqueeze(0).transpose(-2, -1))

        s_vec: torch.Tensor | None = None
        if spec.sink_logit is not None:
            s_vec = (
                spec.sink_logit.to(device=q.device, dtype=torch.float32)
                .reshape(-1)[:n_q_heads]
                .view(1, n_q_heads, 1, 1)
            )

        is_r4 = isinstance(self._uniform_kv, StaticR4KVCache) and k_bits > 0 and v_bits > 0
        blk_step = max(1, int(block_k))
        total_k = eff_end - win_start

        def _load_kv_block(k_start: int, k_end: int) -> tuple[torch.Tensor, torch.Tensor]:
            if het_kv_win is not None:
                kw, vw, w0 = het_kv_win
                kb = kw[:, :, k_start - w0 : k_end - w0, :].to(torch.float32)
                vb = vw[:, :, k_start - w0 : k_end - w0, :].to(torch.float32)
            elif is_r4:
                assert isinstance(self._uniform_kv, StaticR4KVCache)
                assert k_scales is not None and v_scales is not None
                kb = self._uniform_kv._unpack_packed(
                    k_cache[:, :, k_start:k_end, :],
                    k_scales[:, :, k_start:k_end, :],
                    k_bits,
                ).to(torch.float32)
                vb = self._uniform_kv._unpack_packed(
                    v_cache[:, :, k_start:k_end, :],
                    v_scales[:, :, k_start:k_end, :],
                    v_bits,
                ).to(torch.float32)
            else:
                kb = k_cache[:, :, k_start:k_end, :].to(torch.float32)
                vb = v_cache[:, :, k_start:k_end, :].to(torch.float32)
            if qk_clip > 0.0:
                kb = kb * torch.clamp(
                    qk_clip / torch.sqrt((kb * kb).sum(dim=-1, keepdim=True) + 1e-12),
                    max=1.0,
                )
            if v_eps > 0.0:
                vb = vb * torch.rsqrt((vb * vb).mean(dim=-1, keepdim=True) + v_eps)
            if gqa > 1:
                kb = kb.repeat_interleave(gqa, dim=1)
                vb = vb.repeat_interleave(gqa, dim=1)
            return kb.to(mm_dtype), vb.to(mm_dtype)

        def _compute_scores(k_mm: torch.Tensor, k_start: int, k_end: int) -> torch.Tensor:
            blk_len = k_end - k_start
            scores = torch.matmul(q_mm, k_mm.transpose(-2, -1)).to(torch.float32)
            k_pos_blk: torch.Tensor | None = None
            if rel_lut is not None:
                if (k_end - 1) <= q_pos_min - (eff_ext - 1):
                    scores = scores + rel_lut[:, :, :, eff_ext - 1 : eff_ext]
                else:
                    k_pos_blk = torch.arange(k_start, k_end, device=q.device, dtype=torch.long)
                    dist = (q_pos_vec.unsqueeze(-1) - k_pos_blk.unsqueeze(-2)).clamp(0, eff_ext - 1)
                    rel_b = rel_lut.gather(
                        -1, dist.view(1, 1, m, blk_len).expand(b_sz, n_q_heads, m, blk_len)
                    )
                    scores = scores + rel_b
            need_causal = k_end > q_pos_min + 1
            need_sw = sw > 0 and k_start <= q_pos_max - sw
            if need_causal or need_sw:
                if k_pos_blk is None:
                    k_pos_blk = torch.arange(k_start, k_end, device=q.device, dtype=torch.long)
                if need_causal and need_sw:
                    valid_m = (k_pos_blk.unsqueeze(0) <= q_pos_vec.unsqueeze(1)) & (
                        k_pos_blk.unsqueeze(0) > q_pos_vec.unsqueeze(1) - sw
                    )
                elif need_causal:
                    valid_m = k_pos_blk.unsqueeze(0) <= q_pos_vec.unsqueeze(1)
                else:
                    valid_m = k_pos_blk.unsqueeze(0) > q_pos_vec.unsqueeze(1) - sw
                scores = scores.masked_fill(~valid_m.view(1, 1, m, blk_len), float("-inf"))
            return scores

        if total_k <= 0:
            out = torch.zeros((b_sz, n_q_heads, m, dim), dtype=torch.float32, device=q.device)
        elif total_k <= blk_step:
            k_mm, v_mm = _load_kv_block(win_start, eff_end)
            scores = _compute_scores(k_mm, win_start, eff_end)
            if s_vec is not None:
                m_all = torch.maximum(scores.amax(dim=-1, keepdim=True), s_vec)
                exp_r = torch.exp(scores - m_all)
                exp_s = torch.exp(s_vec - m_all)
                w = exp_r / (exp_r.sum(dim=-1, keepdim=True) + exp_s).clamp(min=1e-12)
            else:
                w = F.softmax(scores, dim=-1, dtype=torch.float32)
            out = torch.matmul(w.to(mm_dtype), v_mm).to(torch.float32)
        else:
            if s_vec is not None:
                m_i = s_vec.expand(b_sz, n_q_heads, m, 1).clone()
                l_i = torch.ones((b_sz, n_q_heads, m, 1), dtype=torch.float32, device=q.device)
            else:
                m_i = torch.full(
                    (b_sz, n_q_heads, m, 1), float("-inf"), dtype=torch.float32, device=q.device
                )
                l_i = torch.zeros((b_sz, n_q_heads, m, 1), dtype=torch.float32, device=q.device)
            acc = torch.zeros((b_sz, n_q_heads, m, dim), dtype=torch.float32, device=q.device)
            for k_start in range(win_start, eff_end, blk_step):
                k_end = min(k_start + blk_step, eff_end)
                k_mm, v_mm = _load_kv_block(k_start, k_end)
                scores = _compute_scores(k_mm, k_start, k_end)
                m_blk = scores.amax(dim=-1, keepdim=True)
                m_new = torch.maximum(m_i, m_blk)
                valid_row = m_new > float("-inf")
                m_safe = torch.where(valid_row, m_new, torch.zeros_like(m_new))
                alpha = torch.where(valid_row, torch.exp(m_i - m_safe), torch.zeros_like(m_new))
                p = torch.where(valid_row, torch.exp(scores - m_safe), torch.zeros_like(scores))
                l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                acc = acc * alpha + torch.matmul(p.to(mm_dtype), v_mm).to(torch.float32)
                m_i = m_new
            out = acc / l_i.clamp(min=1e-12)

        if attn_gate_bhsd is not None:
            out = out * torch.sigmoid(attn_gate_bhsd.to(torch.float32))
        return out.to(q.dtype)

    def _run_inkling_attend(
        self,
        spec: _AttnLayerSpec,
        slot_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_rel: torch.Tensor | None,
        attn_gate_bhsd: torch.Tensor | None,
        start_pos: int | None,
        pos_vec: torch.Tensor,
        seq_len_t: torch.Tensor | None,
        tree_mask: torch.Tensor | None,
        update_cache: bool,
        seq_len_hint: int | None = None,
    ) -> torch.Tensor:
        """Execute Inkling-2-Mini no-RoPE rel-bias attention (M=1 CUDA Graph, M<=16 verify, M>16 prefill)."""
        m = int(q.shape[2])
        v_eps = float(spec.v_norm_eps or 0.0)
        sw = int(spec.sliding_window or 0)

        # Write K, V to visit's static KV slot when update_cache=True.
        k_cache: torch.Tensor
        v_cache: torch.Tensor
        k_scales: torch.Tensor | None = None
        v_scales: torch.Tensor | None = None
        k_bits = 0
        v_bits = 0
        het_kv_win: tuple[torch.Tensor, torch.Tensor, int] | None = None

        if isinstance(self._uniform_kv, StaticR4KVCache):
            if update_cache:
                if m == 1 and seq_len_t is not None and start_pos is None:
                    self._uniform_kv.write_m_graph(slot_idx, k, v, pos_vec)
                else:
                    assert start_pos is not None
                    self._uniform_kv.write_range(slot_idx, k, v, int(start_pos))
            k_cache = self._uniform_kv.k_packed[slot_idx]
            k_scales = self._uniform_kv.k_scales[slot_idx]
            v_cache = self._uniform_kv.v_packed[slot_idx]
            v_scales = self._uniform_kv.v_scales[slot_idx]
            k_bits = int(self._uniform_kv.k_bits)
            v_bits = int(self._uniform_kv.v_bits)
            tmp_map = getattr(self, "_prefill_global_kv_tmp", None)
            tmp_kv = tmp_map.get(slot_idx) if tmp_map else None
            if tmp_kv is not None and update_cache and start_pos is not None:
                tk, tv = tmp_kv
                s0_t = int(start_pos)
                s1_t = s0_t + m
                if s1_t <= int(tk.shape[2]):
                    tk[:, :, s0_t:s1_t, :].copy_(k)
                    tv[:, :, s0_t:s1_t, :].copy_(v)
                    if tree_mask is None:
                        k_cache = tk
                        v_cache = tv
                        k_scales = None
                        v_scales = None
                        k_bits = 0
                        v_bits = 0
        elif isinstance(self._uniform_kv, StaticFP16KVCache):
            if update_cache:
                if m == 1 and seq_len_t is not None and start_pos is None:
                    self._uniform_kv.write_m_graph(slot_idx, k, v, pos_vec)
                else:
                    assert start_pos is not None
                    self._uniform_kv.write_range(slot_idx, k, v, int(start_pos))
            k_cache = self._uniform_kv.k_bufs[slot_idx]
            v_cache = self._uniform_kv.v_bufs[slot_idx]
        else:
            k_buf = self._het_k_bufs[slot_idx]
            v_buf = self._het_v_bufs[slot_idx]
            cap = self._het_caps[slot_idx]
            if update_cache:
                if m == 1 and start_pos is None:
                    slot_pos = (pos_vec % cap) if spec.sliding_window is not None else pos_vec
                    idx_exp = slot_pos.view(1, 1, 1, 1).expand(1, spec.num_kv_heads, 1, spec.head_dim)
                    k_buf.scatter_(2, idx_exp, k)
                    v_buf.scatter_(2, idx_exp, v)
                else:
                    assert start_pos is not None
                    s0 = int(start_pos)
                    s1 = s0 + m
                    if spec.sliding_window is not None:
                        if m > 16 and tree_mask is None:
                            win_start = max(0, s0 - sw + 1)
                            pre_len = s0 - win_start
                            if pre_len > 0:
                                p0 = win_start % cap
                                if p0 + pre_len <= cap:
                                    k_win = torch.cat([k_buf[:, :, p0 : p0 + pre_len, :], k], dim=2)
                                    v_win = torch.cat([v_buf[:, :, p0 : p0 + pre_len, :], v], dim=2)
                                else:
                                    rem = pre_len - (cap - p0)
                                    k_win = torch.cat(
                                        [k_buf[:, :, p0:cap, :], k_buf[:, :, :rem, :], k], dim=2
                                    )
                                    v_win = torch.cat(
                                        [v_buf[:, :, p0:cap, :], v_buf[:, :, :rem, :], v], dim=2
                                    )
                            else:
                                k_win = k
                                v_win = v
                            het_kv_win = (k_win, v_win, win_start)
                        take = min(m, cap)
                        w_off = (s0 + (m - take)) % cap
                        k_src = k[:, :, m - take :, :]
                        v_src = v[:, :, m - take :, :]
                        first = min(take, cap - w_off)
                        k_buf[:, :, w_off : w_off + first, :].copy_(k_src[:, :, :first, :])
                        v_buf[:, :, w_off : w_off + first, :].copy_(v_src[:, :, :first, :])
                        if first < take:
                            k_buf[:, :, : take - first, :].copy_(k_src[:, :, first:, :])
                            v_buf[:, :, : take - first, :].copy_(v_src[:, :, first:, :])
                    else:
                        k_buf[:, :, s0:s1, :].copy_(k)
                        v_buf[:, :, s0:s1, :].copy_(v)
            k_cache = k_buf
            v_cache = v_buf

        eff_hint = (
            int(seq_len_hint)
            if seq_len_hint is not None
            else (int(start_pos) + m if start_pos is not None else -1)
        )

        # Causal chain M=1 (graph-safe), M=2..16 (exact verify), or M>16 (vectorized prefill).
        if tree_mask is None and update_cache:
            if m == 1:
                eff_seq = seq_len_t if seq_len_t is not None else (pos_vec + 1)
                return r4kv_inkling_decode_attn(
                    q,
                    k_cache,
                    v_cache,
                    eff_seq,
                    spec.scaling,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    k_bits=k_bits,
                    v_bits=v_bits,
                    q_is_rotated=False,
                    q_rel=q_rel,
                    rel_table=spec.rel_table,
                    rel_extent=spec.rel_extent,
                    rel_l2_clip=spec.rel_l2_clip,
                    qk_l2_clip=spec.qk_l2_clip,
                    v_norm_eps=v_eps,
                    sink_logit=spec.sink_logit,
                    attn_gate=attn_gate_bhsd,
                    log_scale_n_floor=spec.log_scale_n_floor,
                    log_scale_alpha=spec.log_scale_alpha,
                    sliding_window=sw,
                    q_pos=pos_vec,
                    seq_len_hint=eff_hint,
                ).to(q.dtype)
            if m > 16:
                return self._run_inkling_prefill_vectorized(
                    spec,
                    q,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    k_bits,
                    v_bits,
                    q_rel,
                    attn_gate_bhsd,
                    start_pos,
                    pos_vec,
                    het_kv_win=het_kv_win,
                )
            outs_m: list[torch.Tensor] = []
            for t_i in range(m):
                q_t = q[:, :, t_i : t_i + 1, :]
                qr_t = q_rel[:, :, t_i : t_i + 1, :] if q_rel is not None else None
                ag_t = attn_gate_bhsd[:, :, t_i : t_i + 1, :] if attn_gate_bhsd is not None else None
                qp_t = pos_vec[t_i : t_i + 1]
                sl_t = (qp_t + 1) if start_pos is None else (int(start_pos) + t_i + 1)
                o_t = r4kv_inkling_decode_attn(
                    q_t,
                    k_cache,
                    v_cache,
                    sl_t,
                    spec.scaling,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    k_bits=k_bits,
                    v_bits=v_bits,
                    q_is_rotated=False,
                    q_rel=qr_t,
                    rel_table=spec.rel_table,
                    rel_extent=spec.rel_extent,
                    rel_l2_clip=spec.rel_l2_clip,
                    qk_l2_clip=spec.qk_l2_clip,
                    v_norm_eps=v_eps,
                    sink_logit=spec.sink_logit,
                    attn_gate=ag_t,
                    log_scale_n_floor=spec.log_scale_n_floor,
                    log_scale_alpha=spec.log_scale_alpha,
                    sliding_window=sw,
                    q_pos=qp_t,
                    seq_len_hint=eff_hint,
                )
                outs_m.append(o_t)
            return torch.cat(outs_m, dim=2).to(q.dtype)

        # Read-only or branching tree-mask Inkling attention fallback.
        s0_i = int(start_pos) if start_pos is not None else int(pos_vec[0].item())
        if isinstance(self._uniform_kv, StaticR4KVCache) and s0_i > 0:
            k_pre = self._uniform_kv._unpack_prefix(k_cache, k_scales, s0_i, k_bits).to(torch.float32)  # type: ignore[arg-type]
            v_pre = self._uniform_kv._unpack_prefix(v_cache, v_scales, s0_i, v_bits).to(torch.float32)  # type: ignore[arg-type]
        elif s0_i > 0:
            k_pre = k_cache[:, :, :s0_i, :].to(torch.float32)
            v_pre = v_cache[:, :, :s0_i, :].to(torch.float32)
        else:
            k_pre = k[:, :, :0, :].to(torch.float32)
            v_pre = v[:, :, :0, :].to(torch.float32)

        k_all = torch.cat([k_pre, k.to(torch.float32)], dim=2)
        v_all = torch.cat([v_pre, v.to(torch.float32)], dim=2)
        qf = q.to(torch.float32)
        if spec.qk_l2_clip > 0.0:
            qf = qf * torch.clamp(spec.qk_l2_clip / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12), max=1.0)
            k_all = k_all * torch.clamp(spec.qk_l2_clip / torch.sqrt((k_all * k_all).sum(dim=-1, keepdim=True) + 1e-12), max=1.0)
        if v_eps > 0.0:
            v_all = v_all * torch.rsqrt((v_all * v_all).mean(dim=-1, keepdim=True) + v_eps)

        gqa = spec.num_heads // spec.num_kv_heads
        if gqa > 1:
            k_all = k_all.repeat_interleave(gqa, dim=1)
            v_all = v_all.repeat_interleave(gqa, dim=1)

        s1_i = s0_i + m
        k_pos_all = torch.cat([torch.arange(s0_i, device=self.device), pos_vec], dim=0) if s0_i > 0 else pos_vec
        if tree_mask is not None:
            pre_m = torch.ones((m, s0_i), dtype=torch.bool, device=self.device)
            full_m = torch.cat([pre_m, tree_mask], dim=1) if s0_i > 0 else tree_mask
        else:
            full_m = torch.arange(s1_i, device=self.device).unsqueeze(0) <= pos_vec.unsqueeze(1)
        if sw > 0:
            full_m = full_m & (k_pos_all.unsqueeze(0) > pos_vec.unsqueeze(1) - sw)

        scores = torch.matmul(qf, k_all.transpose(-2, -1)) * float(spec.scaling)
        if q_rel is not None and spec.rel_table is not None:
            qr = q_rel.to(torch.float32)
            if spec.rel_l2_clip > 0.0:
                qr = qr * torch.clamp(spec.rel_l2_clip / torch.sqrt((qr * qr).sum(dim=-1, keepdim=True) + 1e-12), max=1.0)
            rt = spec.rel_table.to(torch.float32)
            eff_ext = min(spec.rel_extent, int(rt.shape[-2]))
            dist = (pos_vec.unsqueeze(-1) - k_pos_all.unsqueeze(-2)).clamp(0, eff_ext - 1)
            r_src = rt[0] if (rt.ndim == 3 and rt.shape[0] == 1) else rt
            if r_src.ndim == 2:
                r_vec = r_src[dist]
                if spec.rel_l2_clip > 0.0:
                    r_vec = r_vec * torch.clamp(spec.rel_l2_clip / torch.sqrt((r_vec * r_vec).sum(dim=-1, keepdim=True) + 1e-12), max=1.0)
                rel_b = torch.einsum("bhmd,mld->bhml", qr, r_vec)
            else:
                r_heads = r_src if r_src.shape[0] == spec.num_heads else r_src.repeat_interleave(gqa, dim=0)
                r_vec = r_heads[:, dist, :]
                if spec.rel_l2_clip > 0.0:
                    r_vec = r_vec * torch.clamp(spec.rel_l2_clip / torch.sqrt((r_vec * r_vec).sum(dim=-1, keepdim=True) + 1e-12), max=1.0)
                rel_b = torch.einsum("bhmd,hmld->bhml", qr, r_vec)
            scores = scores + rel_b * float(spec.scaling)

        scores = scores.masked_fill(~full_m.view(1, 1, m, s1_i), float("-inf"))
        if spec.sink_logit is not None:
            s_vec = spec.sink_logit.to(torch.float32).reshape(-1)[: spec.num_heads].view(1, spec.num_heads, 1, 1)
            m_all = torch.maximum(scores.amax(dim=-1, keepdim=True), s_vec)
            exp_r = torch.exp(scores - m_all)
            exp_s = torch.exp(s_vec - m_all)
            w = exp_r / (exp_r.sum(dim=-1, keepdim=True) + exp_s).clamp(min=1e-12)
        else:
            w = F.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.matmul(w, v_all)
        if attn_gate_bhsd is not None:
            out = out * torch.sigmoid(attn_gate_bhsd.to(torch.float32))
        return out.to(q.dtype)

    def _run_sparse_qsa_attend(
        self,
        spec: _AttnLayerSpec,
        h_norm: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_gate_bhsd: torch.Tensor | None,
        start_pos: int | None,
        pos_vec: torch.Tensor,
        update_cache: bool,
    ) -> torch.Tensor:
        """Execute QSA HyTopK block-sparse R4KV attention via SparseR4KVCache."""
        assert self._sparse_r4_kv is not None
        m = int(q.shape[2])
        k_idx: torch.Tensor | None = None
        if spec.k_idx_proj is not None:
            k_idx = spec.k_idx_proj(h_norm).view(1, m, spec.h_idx_k, spec.d_idx)
        q_idx: torch.Tensor | None = None
        if spec.q_idx_proj is not None:
            q_idx = spec.q_idx_proj(h_norm).view(1, m, spec.h_idx_q, spec.d_idx)
        else:
            qf = q.to(torch.float32).permute(0, 2, 1, 3)  # [1, M, H_q, D]
            if spec.num_heads >= spec.h_idx_q and (spec.num_heads % spec.h_idx_q) == 0:
                qf = qf.reshape(1, m, spec.h_idx_q, spec.num_heads // spec.h_idx_q, spec.head_dim).mean(dim=3)
            else:
                qf = qf.mean(dim=2, keepdim=True).expand(1, m, spec.h_idx_q, spec.head_dim)
            q_idx = qf[..., : spec.d_idx] if spec.head_dim >= spec.d_idx else F.pad(qf, (0, spec.d_idx - spec.head_dim))
        idx_w: torch.Tensor | None = None
        if spec.idx_weights_proj is not None:
            idx_w = spec.idx_weights_proj(h_norm).view(1, m, spec.h_idx_q)

        graph_mode = start_pos is None and m == 1 and self._sparse_r4_kv.kv_tier == "vram"
        if update_cache:
            if graph_mode:
                self._sparse_r4_kv.write_one_gpu(
                    spec.sparse_slot_idx, pos_vec, k, v, k_idx=k_idx
                )
            else:
                cur_p = int(start_pos) if start_pos is not None else int(pos_vec[0].item())
                self._sparse_r4_kv.write_range(
                    spec.sparse_slot_idx, k, v, start_pos=cur_p, k_idx=k_idx
                )
        q_pos_t = pos_vec.to(dtype=torch.int32).unsqueeze(0)
        return self._sparse_r4_kv.attend_sparse(
            layer_idx=spec.sparse_slot_idx,
            q=q,
            q_idx=q_idx,
            scaling=spec.scaling,
            q_pos=q_pos_t,
            attn_gate=attn_gate_bhsd,
            idx_weights=idx_w,
            graph_mode=graph_mode,
        ).to(q.dtype)

    def _run_mla_layer(
        self,
        spec: _AttnLayerSpec,
        h_norm: torch.Tensor,
        start_pos: int | None,
        pos_vec: torch.Tensor,
        update_cache: bool,
    ) -> torch.Tensor:
        """Execute Hy4-Flash / DeepSeek-V4.1 MLA IndexPool / CSA2 FP4 latent attention."""
        assert self._mla_fp4_kv is not None
        assert spec.q_nope_proj is not None and spec.q_pe_proj is not None
        assert spec.c_kv_proj is not None and spec.k_pe_proj is not None
        m = int(h_norm.shape[1])

        graph_mode = start_pos is None and m == 1 and self._mla_fp4_kv.kv_tier == "vram"
        use_mli = bool(self._mla_fp4_kv.mli_concurrent_indexer and spec.mla_q_idx_proj is not None)

        if use_mli:
            # Compute c_kv / k_pe and update cache first, then launch MLI concurrent DSA
            # indexer on the side CUDA stream so it overlaps with q_nope_proj / q_pe_proj.
            c_kv = spec.c_kv_proj(h_norm)
            if spec.kv_a_norm is not None:
                c_kv = spec.kv_a_norm(c_kv)
            k_pe = spec.k_pe_proj(h_norm)
            q_pe = spec.q_pe_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_rope).transpose(1, 2)
            if spec.cos_cache is not None and spec.sin_cache is not None:
                cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                k_pe_4d = k_pe.view(1, 1, m, spec.mla_d_rope)
                q_pe, k_pe_4d = _apply_partial_rope(q_pe, k_pe_4d, cos, sin)
                k_pe = k_pe_4d[:, 0, :, :]
            if update_cache:
                if graph_mode:
                    self._mla_fp4_kv.write_one_gpu(spec.mla_slot_idx, pos_vec, c_kv, k_pe)
                else:
                    cur_p = int(start_pos) if start_pos is not None else int(pos_vec[0].item())
                    self._mla_fp4_kv.write_range(spec.mla_slot_idx, c_kv, k_pe, start_pos=cur_p)

            assert spec.mla_q_idx_proj is not None
            q_idx = spec.mla_q_idx_proj(h_norm).view(1, m, -1, self._mla_fp4_kv.d_pool)
            q_pe_idx = (
                spec.mla_q_pe_idx_proj(h_norm).view(1, m, -1, spec.mla_d_rope)
                if spec.mla_q_pe_idx_proj is not None
                else None
            )
            q_pos_t = pos_vec.to(dtype=torch.int32).unsqueeze(0)
            self._mla_fp4_kv.launch_mli_indexer_async(
                layer_idx=spec.mla_slot_idx,
                q_idx=q_idx,
                q_pe_idx=q_pe_idx,
                q_pos=q_pos_t,
                graph_mode=graph_mode,
            )
            # Overlapped on main stream while side stream runs DSA block selection:
            q_nope = spec.q_nope_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_c).transpose(1, 2)
            attn_gate = (
                spec.attn_gate_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_c).transpose(1, 2)
                if spec.attn_gate_proj is not None
                else None
            )
            mli_selected = self._mla_fp4_kv.wait_mli_indexer(spec.mla_slot_idx)
            attn_out = self._mla_fp4_kv.attend(
                layer_idx=spec.mla_slot_idx,
                q_nope=q_nope,
                q_pe=q_pe,
                scaling=spec.scaling,
                q_idx=q_idx,
                q_pe_idx=q_pe_idx,
                selected_blocks=mli_selected,
                q_pos=q_pos_t,
                attn_gate=attn_gate,
                graph_mode=graph_mode,
            ).to(h_norm.dtype)
        else:
            q_nope = spec.q_nope_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_c).transpose(1, 2)
            q_pe = spec.q_pe_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_rope).transpose(1, 2)
            c_kv = spec.c_kv_proj(h_norm)
            if spec.kv_a_norm is not None:
                c_kv = spec.kv_a_norm(c_kv)
            k_pe = spec.k_pe_proj(h_norm)

            if spec.cos_cache is not None and spec.sin_cache is not None:
                cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                k_pe_4d = k_pe.view(1, 1, m, spec.mla_d_rope)
                q_pe, k_pe_4d = _apply_partial_rope(q_pe, k_pe_4d, cos, sin)
                k_pe = k_pe_4d[:, 0, :, :]

            if update_cache:
                if graph_mode:
                    self._mla_fp4_kv.write_one_gpu(spec.mla_slot_idx, pos_vec, c_kv, k_pe)
                else:
                    cur_p = int(start_pos) if start_pos is not None else int(pos_vec[0].item())
                    self._mla_fp4_kv.write_range(spec.mla_slot_idx, c_kv, k_pe, start_pos=cur_p)

            if spec.mla_q_idx_proj is not None:
                q_idx = spec.mla_q_idx_proj(h_norm).view(1, m, -1, self._mla_fp4_kv.d_pool)
            else:
                q_idx = q_nope.transpose(1, 2)
            q_pe_idx = (
                spec.mla_q_pe_idx_proj(h_norm).view(1, m, -1, spec.mla_d_rope)
                if spec.mla_q_pe_idx_proj is not None
                else None
            )
            attn_gate = (
                spec.attn_gate_proj(h_norm).view(1, m, spec.num_heads, spec.mla_d_c).transpose(1, 2)
                if spec.attn_gate_proj is not None
                else None
            )
            q_pos_t = pos_vec.to(dtype=torch.int32).unsqueeze(0)
            attn_out = self._mla_fp4_kv.attend(
                layer_idx=spec.mla_slot_idx,
                q_nope=q_nope,
                q_pe=q_pe,
                scaling=spec.scaling,
                q_idx=q_idx,
                q_pe_idx=q_pe_idx,
                q_pos=q_pos_t,
                attn_gate=attn_gate,
                graph_mode=graph_mode,
            ).to(h_norm.dtype)
        # attn_out: [1, H_q, M, D_c] -> optional v_up_proj -> o_proj
        attn_flat = attn_out.transpose(1, 2)  # [1, M, H_q, D_c]
        if spec.v_up_proj is not None:
            v_in_dim = getattr(spec.v_up_proj, "in_features", None)
            if v_in_dim == spec.mla_d_c:
                attn_flat = spec.v_up_proj(attn_flat).reshape(1, m, -1)
            else:
                attn_flat = spec.v_up_proj(attn_flat.reshape(1, m, -1))
        else:
            attn_flat = attn_flat.reshape(1, m, -1)
        return spec.o_proj(attn_flat)

    def _apply_sconv(
        self,
        spec: _AttnLayerSpec,
        loop_iter: int,
        hidden: torch.Tensor,
        update_state: bool = True,
    ) -> torch.Tensor:
        """Apply optional Inkling-2-Mini short causal depthwise conv (sconv) to hidden [1, M, H]."""
        if spec.sconv is None or not isinstance(spec.sconv, nn.Conv1d):
            return hidden
        st = self._sconv_states.get((spec.layer_idx, loop_iter))
        if st is None:
            return hidden
        ksz = int(st.shape[-1])
        x_t = hidden.transpose(1, 2)
        combined = torch.cat([st[:, :, 1:], x_t], dim=-1)
        if update_state:
            if combined.shape[-1] >= ksz:
                st.copy_(combined[:, :, -ksz:])
            else:
                st.zero_()
                st[:, :, -combined.shape[-1] :].copy_(combined)
        y = F.conv1d(
            combined,
            spec.sconv.weight.to(device=hidden.device, dtype=hidden.dtype),
            bias=spec.sconv.bias.to(device=hidden.device, dtype=hidden.dtype) if spec.sconv.bias is not None else None,
            groups=int(spec.sconv.groups),
        )
        return y.transpose(1, 2)

    @staticmethod
    def _compute_d_rel_bias(
        spec: _AttnLayerSpec,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Compute optional relative-position attention bias [1, H_q or 1, M, K] from spec.d_rel."""
        d_rel = spec.d_rel
        if d_rel is None:
            return None
        dist = (q_pos.unsqueeze(-1) - k_pos.unsqueeze(-2)).clamp_min(0)
        if callable(d_rel):
            out = d_rel(dist)
            return out.to(device=device, dtype=dtype)
        if isinstance(d_rel, torch.Tensor):
            w = d_rel.to(device=device, dtype=dtype)
            if w.ndim == 1 and w.numel() == spec.num_heads:
                return (-w.view(1, spec.num_heads, 1, 1) * dist.to(dtype).view(1, 1, *dist.shape))
            if w.ndim == 2:
                clamped = dist.clamp(max=w.shape[-1] - 1)
                return w[:, clamped].unsqueeze(0)
        return None

    def _spec_uses_fused_conv_gdn(self, spec: _GDNLayerSpec) -> bool:
        return (
            self._use_cuda_fusions
            and not self.gdn_state_fp8
            and spec.output_gate_type == "silu"
            and spec.out_is_trellis
            and isinstance(spec.out_proj, _TRELLIS_LIKE)
            and spec.head_k_dim == 128
            and spec.head_v_dim == 128
            and spec.out_proj.padded_in == spec.num_v_heads * 128
            and spec.out_proj.subspace_dim in (64, 128)
            and spec.out_proj.uses_dp4a_i8(self.dtype)
        )

    def _spec_uses_fused_conv_gdn_ab(
        self, spec: _GDNLayerSpec, hidden_dtype: torch.dtype
    ) -> bool:
        if not getattr(self, "_allow_fused_ab_i8", False):
            return False
        has_qkv_i8 = (
            spec.qkvz_fused is not None
            and spec.qkvz_fused.shared_signs
            and spec.qkvz_fused.uses_dp4a_i8(hidden_dtype)
        ) or (
            isinstance(spec.in_proj_qkv, _TRELLIS_LIKE)
            and not bool(getattr(spec.in_proj_qkv, "input_already_rotated", False))
            and spec.in_proj_qkv.uses_dp4a_i8(hidden_dtype)
        )
        return (
            self._has_fused_conv_gdn_ab
            and self._spec_uses_fused_conv_gdn(spec)
            and has_qkv_i8
            and spec.in_norm_params is not None
            and spec.ab_w_rot_i8 is not None
            and spec.ab_row_sc is not None
            and spec.ab_subspace_dim in (64, 128)
        )

    def _call_residual_rmsnorm_fwht_i8_dh(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        signs_in: torch.Tensor,
        *,
        eps: float,
        padded_in: int,
        subspace_dim: int,
        weight_offset: float,
        normed_out: torch.Tensor | None = None,
        dh_info: tuple[torch.Tensor, int] | None = None,
    ) -> Any:
        if dh_info is not None and self._res_rmsnorm_i8_has_dh:
            kwargs: dict[str, Any] = {
                "eps": eps,
                "padded_in": padded_in,
                "subspace_dim": subspace_dim,
                "weight_offset": weight_offset,
                "dh_out_signs": dh_info[0],
            }
            if normed_out is not None:
                kwargs["normed_out"] = normed_out
            if self._res_rmsnorm_i8_dh_sub_kw is not None:
                kwargs[self._res_rmsnorm_i8_dh_sub_kw] = dh_info[1]
            if self._res_rmsnorm_i8_has_x_bias:
                kwargs["return_x_bias"] = True
            return cuda_ext.residual_rmsnorm_fwht_i8(x, residual, weight, signs_in, **kwargs)
        if dh_info is not None:
            x = _finish_dh_tensor(x, dh_info[0], dh_info[1])
        if self._res_rmsnorm_i8_has_x_bias:
            return cuda_ext.residual_rmsnorm_fwht_i8(
                x,
                residual,
                weight,
                signs_in,
                eps=eps,
                padded_in=padded_in,
                subspace_dim=subspace_dim,
                weight_offset=weight_offset,
                normed_out=normed_out,
                return_x_bias=True,
            )
        return cuda_ext.residual_rmsnorm_fwht_i8(
            x,
            residual,
            weight,
            signs_in,
            eps=eps,
            padded_in=padded_in,
            subspace_dim=subspace_dim,
            weight_offset=weight_offset,
            normed_out=normed_out,
        )

    def _call_swiglu_packed_fwht_i8_dh(
        self,
        gate_up: torch.Tensor,
        signs_in: torch.Tensor,
        *,
        padded_in: int,
        subspace_dim: int,
        dh_info: tuple[torch.Tensor, int] | None = None,
    ) -> Any:
        if dh_info is not None and self._swiglu_packed_i8_has_dh:
            kwargs: dict[str, Any] = {
                "padded_in": padded_in,
                "subspace_dim": subspace_dim,
                "dh_out_signs": dh_info[0],
            }
            if self._swiglu_packed_i8_dh_sub_kw is not None:
                kwargs[self._swiglu_packed_i8_dh_sub_kw] = dh_info[1]
            if self._swiglu_packed_i8_has_x_bias:
                kwargs["return_x_bias"] = True
            return cuda_ext.swiglu_packed_fwht_i8(gate_up, signs_in, **kwargs)
        if dh_info is not None:
            gate_up = _finish_dh_tensor(gate_up, dh_info[0], dh_info[1])
        if self._swiglu_packed_i8_has_x_bias:
            return cuda_ext.swiglu_packed_fwht_i8(
                gate_up,
                signs_in,
                padded_in=padded_in,
                subspace_dim=subspace_dim,
                return_x_bias=True,
            )
        return cuda_ext.swiglu_packed_fwht_i8(
            gate_up,
            signs_in,
            padded_in=padded_in,
            subspace_dim=subspace_dim,
        )

    def _r4kv_pack_and_attend_dh(
        self,
        r4_cache: StaticR4KVCache,
        r4_slot: int,
        spec: _AttnLayerSpec,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        qkv_dh_splits: tuple[torch.Tensor, ...],
        dh_subspace_dim: int,
        v_norm_eps: float = 0.0,
        o_signs: torch.Tensor | None = None,
        o_quant_i8: bool = False,
        o_subspace_dim: int | None = None,
        skip_o_fwht: bool = False,
        seq_len_hint: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert spec.cos_cache is not None and spec.sin_cache is not None
        q_nw = spec.q_norm_params[0] if spec.q_norm_params is not None else None
        k_nw = spec.k_norm_params[0] if spec.k_norm_params is not None else None
        n_eps = (
            spec.q_norm_params[1]
            if spec.q_norm_params is not None
            else (spec.k_norm_params[1] if spec.k_norm_params is not None else 1e-6)
        )
        w_off = (
            spec.q_norm_params[2]
            if spec.q_norm_params is not None
            else (spec.k_norm_params[2] if spec.k_norm_params is not None else 0.0)
        )
        bk_opt, inv_freq_opt = r4_cache._active_carrier(r4_slot)
        ext = cuda_ext.get_cuda_ext()
        q_rot_4d = ext.mate_cuda_qk_norm_rope_r4_pack_dh(
            q_raw.contiguous(),
            k_raw.contiguous(),
            v_raw.contiguous(),
            q_nw,
            k_nw,
            spec.cos_cache,
            spec.sin_cache,
            pos_t,
            r4_cache.k_packed[r4_slot],
            r4_cache.k_scales[r4_slot],
            r4_cache.v_packed[r4_slot],
            r4_cache.v_scales[r4_slot],
            r4_cache.k_bits,
            r4_cache.v_bits,
            n_eps,
            w_off,
            True,
            float(v_norm_eps),
            bk_opt,
            qkv_dh_splits[0],
            qkv_dh_splits[1],
            qkv_dh_splits[2],
            int(dh_subspace_dim),
        )
        eff_seq_hint = r4_cache.max_seq_len if seq_len_hint is None else int(seq_len_hint)
        max_splits, p_out, p_m, p_l = r4_cache._ensure_scratch(spec.num_heads)
        q_for_attn = q_rot_4d[:, :, 0, :].contiguous()
        if o_quant_i8 and (o_signs is not None or skip_o_fwht):
            sub_d = r4_cache.padded_dim if o_subspace_dim is None else int(o_subspace_dim)
            o_i8, o_sc = r4_cache._ensure_o_i8_scratch(spec.num_heads, sub_d)
            cuda_ext.r4kv_decode_attn(
                q_for_attn,
                r4_cache.k_packed[r4_slot],
                r4_cache.k_scales[r4_slot],
                r4_cache.v_packed[r4_slot],
                r4_cache.v_scales[r4_slot],
                seq_len_t,
                r4_cache.k_bits,
                r4_cache.v_bits,
                float(spec.scaling),
                q_is_rotated=True,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=eff_seq_hint,
                max_splits=max_splits,
                o_signs=o_signs,
                out_i8=o_i8,
                out_sc=o_sc,
                skip_o_fwht=skip_o_fwht,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=r4_cache.dual_res_q,
            )
            return o_i8, o_sc
        return cuda_ext.r4kv_decode_attn(
            q_for_attn,
            r4_cache.k_packed[r4_slot],
            r4_cache.k_scales[r4_slot],
            r4_cache.v_packed[r4_slot],
            r4_cache.v_scales[r4_slot],
            seq_len_t,
            r4_cache.k_bits,
            r4_cache.v_bits,
            float(spec.scaling),
            q_is_rotated=True,
            partial_out=p_out,
            partial_m=p_m,
            partial_l=p_l,
            seq_len_hint=eff_seq_hint,
            max_splits=max_splits,
            o_signs=o_signs,
            skip_o_fwht=skip_o_fwht,
            carrier_bk=bk_opt,
            rope_inv_freq=inv_freq_opt,
            dual_res_q=r4_cache.dual_res_q,
        )

    def _can_consume_post_attn_dh(
        self,
        spec: _GDNLayerSpec | _AttnLayerSpec,
        use_fusions: bool,
        dtype: torch.dtype,
    ) -> bool:
        """Return True if _run_mlp will consume attn_out via fused residual_rmsnorm_fwht_i8_dh."""
        if not (use_fusions and self._res_rmsnorm_i8_has_dh and spec.post_attn_norm_params is not None):
            return False
        if isinstance(spec, _AttnLayerSpec) and spec.has_gemma_norms:
            return False
        if spec.moe is not None:
            return bool(
                spec.moe.trellis_slabs is not None
                and spec.moe.slot_table is not None
                and spec.moe.latent_pre_proj is None
                and spec.moe.offload_engine is None
                and spec.moe.input_signs_in is not None
                and self.device.type == "cuda"
            )
        return bool(
            spec.gate_up_fused is not None
            and spec.gate_up_fused.shared_signs
            and spec.gate_up_fused.uses_dp4a_i8(dtype)
        )

    def _run_mlp(
        self,
        spec: _GDNLayerSpec | _AttnLayerSpec,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        use_fusions: bool,
        defer_gemma_post: bool = False,
        h_mlp_override: torch.Tensor | None = None,
        x_rot_i8: torch.Tensor | None = None,
        x_scales: torch.Tensor | None = None,
        *,
        attn_out_dh: tuple[torch.Tensor, int] | None = None,
        out_mlp_dh: list[tuple[torch.Tensor, int] | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run post-attention residual + norm + dense MLP or MoE; returns (hidden, pending_mlp_out)."""
        def _ensure_attn_finished(t: torch.Tensor) -> torch.Tensor:
            nonlocal attn_out_dh
            if attn_out_dh is not None:
                t = _finish_dh_tensor(t, attn_out_dh[0], attn_out_dh[1])
                attn_out_dh = None
            return t

        if h_mlp_override is not None:
            if spec.moe is not None:
                return residual, self._run_moe_block(
                    spec.moe, h_mlp_override, x_rot_i8=x_rot_i8, x_scales=x_scales
                )
            if spec.gate_up_fused is not None and spec.gate_up_fused.shared_signs:
                g_o, u_o = spec.gate_up_fused(h_mlp_override)
                assert spec.down_proj is not None
                return residual, spec.down_proj(spec.act_fn(g_o) * u_o)
            assert spec.gate_proj is not None and spec.up_proj is not None and spec.down_proj is not None
            return residual, spec.down_proj(spec.act_fn(spec.gate_proj(h_mlp_override)) * spec.up_proj(h_mlp_override))

        if spec.moe is not None:
            if isinstance(spec, _AttnLayerSpec) and spec.has_gemma_norms:
                attn_out = _ensure_attn_finished(attn_out)
                assert spec.pre_feedforward_layernorm is not None
                assert spec.post_feedforward_layernorm is not None
                if spec.post_attn_fast is not None:
                    pw, peps = spec.post_attn_fast
                    attn_out = F.rms_norm(attn_out, (pw.shape[0],), pw, peps)
                else:
                    attn_out = spec.post_attention_layernorm(attn_out)
                res2 = residual + attn_out
                h_mlp = spec.pre_feedforward_layernorm(res2)
                mlp_out = self._run_moe_block(spec.moe, h_mlp)
                if spec.post_ffn_fast is not None:
                    fw, feps = spec.post_ffn_fast
                    mlp_out = F.rms_norm(mlp_out, (fw.shape[0],), fw, feps)
                else:
                    mlp_out = spec.post_feedforward_layernorm(mlp_out)
                hidden = res2 + mlp_out
                if spec.layer_scalar is not None:
                    hidden = hidden * spec.layer_scalar
                return hidden, None
            if (
                use_fusions
                and spec.post_attn_norm_params is not None
                and spec.moe.trellis_slabs is not None
                and spec.moe.slot_table is not None
                and spec.moe.latent_pre_proj is None
                and spec.moe.offload_engine is None
                and spec.moe.input_signs_in is not None
                and residual.is_cuda
            ):
                nw, n_eps, n_off = spec.post_attn_norm_params
                h_mlp = torch.empty_like(residual)
                moe_i8, moe_sc, moe_x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                    self._call_residual_rmsnorm_fwht_i8_dh(
                        attn_out,
                        residual,
                        nw,
                        spec.moe.input_signs_in,
                        eps=n_eps,
                        padded_in=int(spec.moe.trellis_slabs["padded_in"]),
                        subspace_dim=int(spec.moe.trellis_slabs["subspace_dim"]),
                        weight_offset=n_off,
                        normed_out=h_mlp,
                        dh_info=attn_out_dh,
                    )
                )
                attn_out_dh = None
                assert hidden_new is not None
                hidden = hidden_new
                mlp_out = self._run_moe_block(
                    spec.moe, h_mlp, x_rot_i8=moe_i8, x_scales=moe_sc, x_bias=moe_x_bias
                )
                return hidden, mlp_out
            attn_out = _ensure_attn_finished(attn_out)
            hidden = residual + attn_out
            h_mlp = spec.post_attention_layernorm(hidden)
            mlp_out = self._run_moe_block(spec.moe, h_mlp)
            return hidden, mlp_out

        if isinstance(spec, _AttnLayerSpec) and spec.has_gemma_norms:
            attn_out = _ensure_attn_finished(attn_out)
            assert spec.pre_feedforward_layernorm is not None
            assert spec.post_feedforward_layernorm is not None
            assert spec.down_proj is not None
            if (
                use_fusions
                and spec.gate_up_fused is not None
                and spec.gate_up_fused.shared_signs
                and spec.post_attn_norm_params is not None
                and spec.pre_ffn_norm_params is not None
                and spec.gate_up_fused.uses_dp4a_i8(residual.dtype)
            ):
                paw, pa_eps, pa_off = spec.post_attn_norm_params
                pnw, pn_eps, pn_off = spec.pre_ffn_norm_params
                mlp_i8, mlp_sc, mlp_x_bias, res2_new = _unpack_residual_rmsnorm_fwht_i8_result(
                    cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
                        attn_out,
                        residual,
                        paw,
                        pa_eps,
                        pa_off,
                        None,
                        pnw,
                        pn_eps,
                        pn_off,
                        spec.gate_up_fused.signs_in,
                        padded_in=spec.gate_up_fused.padded_in,
                        subspace_dim=spec.gate_up_fused.subspace_dim,
                    )
                )
                assert res2_new is not None
                res2 = res2_new
                if (
                    spec.is_gelu_tanh
                    and spec.down_is_trellis
                    and spec.gate_up_fused.has_contiguous_packed
                    and isinstance(spec.down_proj, _TRELLIS_LIKE)
                    and spec.down_proj.uses_dp4a_i8(res2.dtype)
                ):
                    gu = _forward_from_rotated_i8_with_bias(
                        spec.gate_up_fused,
                        mlp_i8,
                        mlp_sc,
                        out_dtype=res2.dtype,
                        x_bias=mlp_x_bias,
                        packed=True,
                    )
                    down_i8, down_sc, down_x_bias = _unpack_swiglu_packed_fwht_i8_result(
                        cuda_ext.geglu_packed_fwht_i8(
                            gu,
                            spec.down_proj.signs_in,
                            padded_in=spec.down_proj.padded_in,
                            subspace_dim=spec.down_proj.subspace_dim,
                        )
                    )
                    mlp_out = _forward_from_rotated_i8_with_bias(
                        spec.down_proj,
                        down_i8,
                        down_sc,
                        out_dtype=res2.dtype,
                        x_bias=down_x_bias,
                    )
                else:
                    g_o, u_o = _forward_from_rotated_i8_with_bias(
                        spec.gate_up_fused,
                        mlp_i8,
                        mlp_sc,
                        out_dtype=res2.dtype,
                        x_bias=mlp_x_bias,
                    )
                    mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
            else:
                if spec.post_attn_fast is not None:
                    pw, peps = spec.post_attn_fast
                    attn_out = F.rms_norm(attn_out, (pw.shape[0],), pw, peps)
                else:
                    attn_out = spec.post_attention_layernorm(attn_out)
                res2 = residual + attn_out
                h_mlp = spec.pre_feedforward_layernorm(res2)
                if spec.gate_up_fused is not None and spec.gate_up_fused.shared_signs:
                    g_o, u_o = spec.gate_up_fused(h_mlp)
                    mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
                else:
                    assert spec.gate_proj is not None and spec.up_proj is not None
                    mlp_out = spec.down_proj(spec.act_fn(spec.gate_proj(h_mlp)) * spec.up_proj(h_mlp))
            if defer_gemma_post and use_fusions and spec.post_ffn_norm_params is not None:
                return res2, mlp_out
            if spec.post_ffn_fast is not None:
                fw, feps = spec.post_ffn_fast
                mlp_out = F.rms_norm(mlp_out, (fw.shape[0],), fw, feps)
            else:
                mlp_out = spec.post_feedforward_layernorm(mlp_out)
            hidden = res2 + mlp_out
            if spec.layer_scalar is not None:
                hidden = hidden * spec.layer_scalar
            return hidden, None

        assert spec.down_proj is not None
        if (
            use_fusions
            and spec.gate_up_fused is not None
            and spec.gate_up_fused.shared_signs
            and spec.post_attn_norm_params is not None
        ):
            nw, n_eps, n_off = spec.post_attn_norm_params
            use_gu_i8 = spec.gate_up_fused.uses_dp4a_i8(residual.dtype)
            mlp_x_bias_std: torch.Tensor | None = None
            if use_gu_i8:
                mlp_i8, mlp_sc, mlp_x_bias_std, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                    self._call_residual_rmsnorm_fwht_i8_dh(
                        attn_out,
                        residual,
                        nw,
                        spec.gate_up_fused.signs_in,
                        eps=n_eps,
                        padded_in=spec.gate_up_fused.padded_in,
                        subspace_dim=spec.gate_up_fused.subspace_dim,
                        weight_offset=n_off,
                        dh_info=attn_out_dh,
                    )
                )
                attn_out_dh = None
                assert hidden_new is not None
                hidden = hidden_new
            else:
                attn_out = _ensure_attn_finished(attn_out)
                mlp_rot, hidden = cuda_ext.residual_rmsnorm_fwht(
                    attn_out,
                    residual,
                    nw,
                    spec.gate_up_fused.signs_in,
                    eps=n_eps,
                    padded_in=spec.gate_up_fused.padded_in,
                    subspace_dim=spec.gate_up_fused.subspace_dim,
                    weight_offset=n_off,
                )
            if spec.is_silu and spec.down_is_trellis and spec.gate_up_fused.has_contiguous_packed:
                down_lin = spec.down_proj
                assert isinstance(down_lin, _TRELLIS_LIKE)
                use_down_i8 = down_lin.uses_dp4a_i8(hidden.dtype)
                defer_gu_dh = (
                    use_down_i8
                    and self._swiglu_packed_i8_has_dh
                    and isinstance(spec.gate_up_fused, _FusedDoubleHadamardProjection)
                    and spec.gate_up_fused.has_no_bias
                    and spec.gate_up_fused.subspace_dim_out in (64, 128)
                )
                gu_dh_info: tuple[torch.Tensor, int] | None = None
                if defer_gu_dh:
                    assert isinstance(spec.gate_up_fused, _FusedDoubleHadamardProjection)
                    gu_target: Any = spec.gate_up_fused.inner_fused
                    gu_dh_info = (
                        spec.gate_up_fused.signs_out,
                        spec.gate_up_fused.subspace_dim_out,
                    )
                else:
                    gu_target = spec.gate_up_fused
                if use_gu_i8:
                    gu = _forward_from_rotated_i8_with_bias(
                        gu_target,
                        mlp_i8,
                        mlp_sc,
                        out_dtype=hidden.dtype,
                        x_bias=mlp_x_bias_std,
                        packed=True,
                    )
                else:
                    gu = gu_target.forward_packed_from_rotated(mlp_rot, out_dtype=hidden.dtype)
                defer_down_dh = (
                    out_mlp_dh is not None
                    and self._res_rmsnorm_i8_has_dh
                    and _can_defer_dh_linear(down_lin)
                )
                if use_down_i8:
                    down_i8, down_sc, down_x_bias = _unpack_swiglu_packed_fwht_i8_result(
                        self._call_swiglu_packed_fwht_i8_dh(
                            gu,
                            down_lin.signs_in,
                            padded_in=down_lin.padded_in,
                            subspace_dim=down_lin.subspace_dim,
                            dh_info=gu_dh_info,
                        )
                    )
                    if defer_down_dh:
                        assert isinstance(down_lin, DoubleHadamardTrellisLinear)
                        mlp_out = _forward_from_rotated_i8_with_bias(
                            down_lin.inner,
                            down_i8,
                            down_sc,
                            out_dtype=hidden.dtype,
                            x_bias=down_x_bias,
                        )
                        assert out_mlp_dh is not None
                        out_mlp_dh.append((down_lin.signs_out, down_lin.subspace_dim_out))
                    else:
                        mlp_out = _forward_from_rotated_i8_with_bias(
                            down_lin,
                            down_i8,
                            down_sc,
                            out_dtype=hidden.dtype,
                            x_bias=down_x_bias,
                        )
                else:
                    down_rot = cuda_ext.swiglu_packed_fwht(
                        gu,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    if defer_down_dh:
                        assert isinstance(down_lin, DoubleHadamardTrellisLinear)
                        mlp_out = down_lin.inner.forward_from_rotated(
                            down_rot, out_dtype=hidden.dtype
                        )
                        assert out_mlp_dh is not None
                        out_mlp_dh.append((down_lin.signs_out, down_lin.subspace_dim_out))
                    else:
                        mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
            else:
                if use_gu_i8:
                    g_o, u_o = _forward_from_rotated_i8_with_bias(
                        spec.gate_up_fused,
                        mlp_i8,
                        mlp_sc,
                        out_dtype=hidden.dtype,
                        x_bias=mlp_x_bias_std,
                    )
                else:
                    g_o, u_o = spec.gate_up_fused.forward_from_rotated(mlp_rot, out_dtype=hidden.dtype)
                mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
            return hidden, mlp_out

        attn_out = _ensure_attn_finished(attn_out)
        hidden = residual + attn_out
        h_mlp = spec.post_attention_layernorm(hidden)
        if spec.gate_up_fused is not None and spec.gate_up_fused.shared_signs:
            g_o, u_o = spec.gate_up_fused(h_mlp)
            mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
        else:
            assert spec.gate_proj is not None and spec.up_proj is not None
            mlp_out = spec.down_proj(spec.act_fn(spec.gate_proj(h_mlp)) * spec.up_proj(h_mlp))
        return hidden, mlp_out

    def _apply_engram_to_state(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        h_state: torch.Tensor | None,
        engram_handle: PrefetchHandle | None,
        resolved_box: list[torch.Tensor | None],
        static_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply resolved Engram/PLE residual into hidden [1, M, D] and optional multi-branch h_state."""
        if (
            self._engram_engine is None
            or (engram_handle is None and static_emb is None)
            or layer_idx not in self._engram_layer_ids
        ):
            return hidden, h_state
        if h_state is not None:
            ref = h_state.mean(dim=2)
            updated = self._apply_engram_at_layer(
                layer_idx, ref, engram_handle, resolved_box, static_emb=static_emb
            )
            delta = updated - ref
            h_state = h_state + delta.unsqueeze(2)
            return updated, h_state
        return (
            self._apply_engram_at_layer(
                layer_idx, hidden, engram_handle, resolved_box, static_emb=static_emb
            ),
            None,
        )

    def _run_inkling_ctrl_step(
        self,
        spec: _AttnLayerSpec,
        hidden: torch.Tensor,
        pass_mem: dict[int, torch.Tensor],
        completed_blocks: list[torch.Tensor],
        block_count: int,
        loop_iter: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run Inkling block attention residual and rank-64 cross-pass controllers (passes 2+)."""
        if spec.block_attn_res is not None and completed_blocks:
            br = spec.block_attn_res
            assert br.q_proj is not None
            hist_list = completed_blocks + ([hidden] if block_count > 0 else [])
            depth_hist = torch.stack(hist_list, dim=2)  # [1, M, K_hist, D]
            h_res, _, _, _ = inkling_block_attn_res(
                depth_hist,
                br.q_proj,
                key_norm_weight=br.key_norm_weight,
                out_norm_weight=None,
                attn_scale=br.attn_scale,
                eps=br.eps,
                weight_offset=br.weight_offset,
            )
            hidden = h_res

        if loop_iter >= 1 and spec.cross_pass_ctrl is not None:
            ctrl = spec.cross_pass_ctrl
            assert ctrl.w_f_down is not None and ctrl.w_f_up is not None
            assert ctrl.w_g_down is not None and ctrl.w_g_up is not None
            m_prev = pass_mem.get(spec.layer_idx, hidden)
            m_tok, d = int(hidden.shape[1]), int(hidden.shape[2])
            y_ctrl, _, _, _ = inkling_ctrl(
                m_prev.reshape(m_tok, d),
                ctrl.w_f_down,
                ctrl.w_f_up,
                ctrl.w_g_down,
                ctrl.w_g_up,
                x_in=hidden.reshape(m_tok, d),
                b_f_down=ctrl.b_f_down,
                b_f_up=ctrl.b_f_up,
                b_g_down=ctrl.b_g_down,
                b_g_up=ctrl.b_g_up,
                eps=ctrl.eps,
                weight_offset=ctrl.weight_offset,
            )
            y_ctrl = y_ctrl.reshape(1, m_tok, -1, d)
            nc = int(y_ctrl.shape[2])
            y_q = y_ctrl[:, :, 0, :]
            y_k = y_ctrl[:, :, 1, :] if nc >= 2 else y_q
            y_v = y_ctrl[:, :, 2, :] if nc >= 3 else y_k
            y_mlp = y_ctrl[:, :, 3, :] if nc >= 4 else None
            return hidden, y_q, y_k, y_v, y_mlp

        return hidden, None, None, None, None

    def _greedy_screened_argmax(
        self,
        lm_i8: torch.Tensor,
        lm_sc: torch.Tensor,
        *,
        next_token_out: torch.Tensor | None = None,
        advance_token_id: torch.Tensor | None = None,
        advance_pos: torch.Tensor | None = None,
        advance_seq_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute Bit-Exact Cauchy-Schwarz Screened LM-Head argmax on pre-quantized INT8 activations."""
        assert isinstance(self._lm_head, TrellisLinear)
        assert self._screened_head_index is not None
        lm_lin = self._lm_head
        idx = self._screened_head_index
        out_buf = next_token_out.view(-1) if next_token_out is not None else None
        toks = screened_head_argmax_i8(
            lm_i8,
            lm_sc,
            lm_lin.packed,
            lm_lin.tile_scales,
            lm_lin.lut_f32,
            idx["coarse_packed"],  # type: ignore[arg-type]
            idx["coarse_scales"],  # type: ignore[arg-type]
            idx["err_norms"],  # type: ignore[arg-type]
            lm_lin.out_features,
            lm_lin.padded_in,
            lm_lin.bits,
            lm_lin.trellis_depth,
            lm_lin.a0,
            lm_lin.a1,
            subspace_dim=lm_lin.subspace_dim,
            coarse_bits=int(idx["coarse_bits"]),
            final_logit_softcapping=float(self._final_logit_softcapping or 0.0),
            next_token_out=out_buf,
            token_id_opt=advance_token_id,
            pos_opt=advance_pos,
            seq_len_opt=advance_seq_len,
            max_seq_len=self.max_seq_len,
        )
        return toks.reshape(())

    def _save_mutable_states(self, cap_pos: int | None = None) -> dict[str, Any]:
        """Snapshot all mutable recurrent/conv/ring and sparse/MLA summary states before graph capture."""
        saved: dict[str, Any] = {
            "gdn_conv": {k: v.clone() for k, v in self._gdn_conv_states.items()},
            "gdn_ckpt_conv": {k: v.clone() for k, v in self._gdn_ckpt_conv_states.items()},
            "gdn_rec": {k: v.clone() for k, v in self._gdn_rec_states.items()},
            "gdn_rec_fp8": {k: v.clone() for k, v in self._gdn_rec_states_fp8.items()},
            "gdn_rec_sc": {k: v.clone() for k, v in self._gdn_rec_scales.items()},
            "gdn_tape_raw": {k: v.clone() for k, v in self._gdn_tape_qkv_raw.items()},
            "gdn_tape_qkv": {k: v.clone() for k, v in self._gdn_tape_qkv.items()},
            "gdn_tape_a": {k: v.clone() for k, v in self._gdn_tape_a.items()},
            "gdn_tape_b": {k: v.clone() for k, v in self._gdn_tape_b.items()},
            "gdn_ckpt_seq_len": self._gdn_ckpt_seq_len,
            "gdn_tape_len": self._gdn_tape_len,
            "gdn_conv_seq_len": self._gdn_conv_seq_len,
            "gdn_ckpt_dirty_from_m1": self._gdn_ckpt_dirty_from_m1,
            "gdn_conv_dirty_from_ckpt": self._gdn_conv_dirty_from_ckpt,
            "sconv": {k: v.clone() for k, v in self._sconv_states.items()},
            "dyn_k_ring": {k: v.clone() for k, v in self._dyn_conv4_k_rings.items()},
            "dyn_k_pos": {k: v.clone() for k, v in self._dyn_conv4_k_pos.items()},
            "dyn_k_hist": {k: v.clone() for k, v in self._dyn_conv4_k_hist.items()},
            "dyn_v_ring": {k: v.clone() for k, v in self._dyn_conv4_v_rings.items()},
            "dyn_v_pos": {k: v.clone() for k, v in self._dyn_conv4_v_pos.items()},
            "dyn_v_hist": {k: v.clone() for k, v in self._dyn_conv4_v_hist.items()},
            "seq_len": self._seq_len,
        }
        if self._sparse_r4_kv is not None:
            sp = self._sparse_r4_kv
            b0 = (int(cap_pos) // sp.page_size) if cap_pos is not None else 0
            b1 = min(sp.max_blocks_per_seq, b0 + 2)
            saved["sparse_r4"] = {
                "seq_lens": sp.seq_lens.clone(),
                "host_seq_lens": list(sp._host_seq_lens),
                "seq_len": int(sp.seq_len),
                "b0": b0,
                "b1": b1,
                "k_sum": [sp.k_blk_summary[li][0, b0:b1].clone() for li in range(sp.num_layers)],
                "cnts": [sp._blk_tok_counts[li][0, b0:b1].clone() for li in range(sp.num_layers)],
            }
        if self._mla_fp4_kv is not None:
            ml = self._mla_fp4_kv
            b0 = (int(cap_pos) // ml.page_size) if cap_pos is not None else 0
            b1 = min(ml.max_blocks_per_seq, b0 + 2)
            saved["mla_fp4"] = {
                "seq_lens": ml.seq_lens.clone(),
                "host_seq_lens": list(ml._host_seq_lens),
                "seq_len": int(ml.seq_len),
                "b0": b0,
                "b1": b1,
                "k_sum": [ml.k_pool_summary[li][0, b0:b1].clone() for li in range(ml.num_layers)],
                "k_pe_sum": (
                    [ml.k_pe_summary[li][0, b0:b1].clone() for li in range(ml.num_layers)]
                    if ml.store_k_pe_summary
                    else None
                ),
                "cnts": [ml._blk_tok_counts[li][0, b0:b1].clone() for li in range(ml.num_layers)],
            }
        return saved

    def _restore_mutable_states(self, saved: dict[str, Any]) -> None:
        """Restore mutable recurrent/conv/ring and sparse/MLA states cleanly after CUDA Graph capture."""
        for k, v in saved["gdn_conv"].items():
            self._gdn_conv_states[k].copy_(v)
        for k, v in saved["gdn_ckpt_conv"].items():
            self._gdn_ckpt_conv_states[k].copy_(v)
        for k, v in saved["gdn_rec"].items():
            self._gdn_rec_states[k].copy_(v)
        for k, v in saved["gdn_rec_fp8"].items():
            self._gdn_rec_states_fp8[k].copy_(v)
        for k, v in saved["gdn_rec_sc"].items():
            self._gdn_rec_scales[k].copy_(v)
        for k, v in saved["gdn_tape_raw"].items():
            self._gdn_tape_qkv_raw[k].copy_(v)
        for k, v in saved["gdn_tape_qkv"].items():
            self._gdn_tape_qkv[k].copy_(v)
        for k, v in saved["gdn_tape_a"].items():
            self._gdn_tape_a[k].copy_(v)
        for k, v in saved["gdn_tape_b"].items():
            self._gdn_tape_b[k].copy_(v)
        self._gdn_ckpt_seq_len = int(saved["gdn_ckpt_seq_len"])
        self._gdn_tape_len = int(saved["gdn_tape_len"])
        self._gdn_conv_seq_len = int(saved["gdn_conv_seq_len"])
        self._gdn_ckpt_dirty_from_m1 = bool(saved["gdn_ckpt_dirty_from_m1"])
        self._gdn_conv_dirty_from_ckpt = bool(saved["gdn_conv_dirty_from_ckpt"])
        for k, v in saved["sconv"].items():
            self._sconv_states[k].copy_(v)
        for k, v in saved["dyn_k_ring"].items():
            self._dyn_conv4_k_rings[k].copy_(v)
        for k, v in saved["dyn_k_pos"].items():
            self._dyn_conv4_k_pos[k].copy_(v)
        for k, v in saved["dyn_k_hist"].items():
            self._dyn_conv4_k_hist[k].copy_(v)
        for k, v in saved["dyn_v_ring"].items():
            self._dyn_conv4_v_rings[k].copy_(v)
        for k, v in saved["dyn_v_pos"].items():
            self._dyn_conv4_v_pos[k].copy_(v)
        for k, v in saved["dyn_v_hist"].items():
            self._dyn_conv4_v_hist[k].copy_(v)
        saved_seq = int(saved["seq_len"])
        self._seq_len = saved_seq
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = saved_seq
        for c in self._het_r4_caches:
            c.seq_len = min(saved_seq, c.max_seq_len)
        if self._sparse_r4_kv is not None and "sparse_r4" in saved:
            sp = self._sparse_r4_kv
            ss = saved["sparse_r4"]
            sp.seq_lens.copy_(ss["seq_lens"])
            sp._host_seq_lens[:] = ss["host_seq_lens"]
            sp.seq_len = int(ss["seq_len"])
            b0, b1 = int(ss["b0"]), int(ss["b1"])
            for li in range(sp.num_layers):
                sp.k_blk_summary[li][0, b0:b1].copy_(ss["k_sum"][li])
                sp._blk_tok_counts[li][0, b0:b1].copy_(ss["cnts"][li])
        if self._mla_fp4_kv is not None and "mla_fp4" in saved:
            ml = self._mla_fp4_kv
            ms = saved["mla_fp4"]
            ml.seq_lens.copy_(ms["seq_lens"])
            ml._host_seq_lens[:] = ms["host_seq_lens"]
            ml.seq_len = int(ms["seq_len"])
            b0, b1 = int(ms["b0"]), int(ms["b1"])
            for li in range(ml.num_layers):
                ml.k_pool_summary[li][0, b0:b1].copy_(ms["k_sum"][li])
                if ml.store_k_pe_summary and ms["k_pe_sum"] is not None:
                    ml.k_pe_summary[li][0, b0:b1].copy_(ms["k_pe_sum"][li])
                ml._blk_tok_counts[li][0, b0:b1].copy_(ms["cnts"][li])

    def _decode_step_m1_body(
        self,
        token_id_2d: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        hidden_override: torch.Tensor | None = None,
        greedy_argmax_only: bool = False,
        advance_token_id: torch.Tensor | None = None,
        advance_pos: torch.Tensor | None = None,
        advance_seq_len: torch.Tensor | None = None,
        next_token_out: torch.Tensor | None = None,
        engram_handle: PrefetchHandle | None = None,
        start_pos_int: int | None = None,
        r4_seq_len_hint: int | None = None,
        use_static_engram: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        use_fusions = self._use_cuda_fusions
        hidden = hidden_override if hidden_override is not None else self._lookup_embed(token_id_2d)
        h_state: torch.Tensor | None = (
            hidden.unsqueeze(2).expand(1, 1, self._hyper_num_branches, hidden.shape[-1]).contiguous()
            if self._hyper_num_branches > 1
            else None
        )
        pending_hyper_sub: torch.Tensor | None = None
        pending_mlp_out: torch.Tensor | None = None
        pending_mlp_dh: tuple[torch.Tensor, int] | None = None
        pending_gemma: tuple[torch.Tensor, tuple[torch.Tensor, float, float], torch.Tensor | None] | None = None
        completed_blocks: list[torch.Tensor] = [hidden] if self._has_inkling_block_res else []
        block_count = 0
        pass_mem: dict[int, torch.Tensor] = {}
        resolved_engram: list[torch.Tensor | None] = [None]

        def _flush_pending_gemma(h: torch.Tensor) -> torch.Tensor:
            nonlocal pending_gemma
            if pending_gemma is None:
                return h
            p_out, (pw, peps, poff), p_sc = pending_gemma
            eff_w = (pw.detach().float() + poff).to(p_out.dtype)
            h_new = h + F.rms_norm(p_out, (eff_w.shape[0],), eff_w, peps)
            if p_sc is not None:
                h_new = h_new * p_sc
            pending_gemma = None
            return h_new

        def _finish_pending_mlp_dh() -> None:
            nonlocal pending_mlp_out, pending_mlp_dh
            if pending_mlp_out is not None and pending_mlp_dh is not None:
                pending_mlp_out = _finish_dh_tensor(
                    pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                )
                pending_mlp_dh = None

        def _flush_pending_mlp(h: torch.Tensor) -> torch.Tensor:
            nonlocal pending_mlp_out, pending_mlp_dh
            if pending_mlp_out is not None:
                _finish_pending_mlp_dh()
                assert pending_mlp_out is not None
                h = h + pending_mlp_out
                pending_mlp_out = None
            return h

        for spec_idx, loop_iter in self._exec_schedule:
            spec = self._specs[spec_idx]

            if (
                loop_iter == 0
                and spec.layer_idx in self._engram_layer_ids
                and (
                    engram_handle is not None
                    or (use_static_engram and spec.layer_idx in self._m1_static_engram)
                )
            ):
                hidden = _flush_pending_gemma(hidden)
                hidden = _flush_pending_mlp(hidden)
                if h_state is not None and pending_hyper_sub is not None:
                    h_state = h_state + pending_hyper_sub.unsqueeze(2)
                    pending_hyper_sub = None
                static_emb = (
                    self._m1_static_engram.get(spec.layer_idx) if use_static_engram else None
                )
                hidden, h_state = self._apply_engram_to_state(
                    spec.layer_idx,
                    hidden,
                    h_state,
                    engram_handle,
                    resolved_engram,
                    static_emb=static_emb,
                )

            if isinstance(spec, _GDNLayerSpec):
                hidden = _flush_pending_gemma(hidden)
                use_hyper_pre = h_state is not None and spec.pre_attn_hyper is not None
                use_fused_ab = (
                    not use_hyper_pre
                    and not self.gdn_state_fp8
                    and self._spec_uses_fused_conv_gdn_ab(spec, hidden.dtype)
                )
                x_i8_ab: torch.Tensor | None = None
                x_sc_ab: torch.Tensor | None = None
                h_norm: torch.Tensor | None = None
                qkv_gdn_dh: tuple[torch.Tensor, int] | None = None

                # 1) Residual + Input RMSNorm + in_proj_qkv + in_proj_z + (optional) in_proj_a/b
                if use_hyper_pre:
                    assert h_state is not None and spec.pre_attn_hyper is not None
                    if pending_mlp_out is not None:
                        _finish_pending_mlp_dh()
                        assert pending_mlp_out is not None
                        pending_hyper_sub = (
                            pending_mlp_out
                            if pending_hyper_sub is None
                            else (pending_hyper_sub + pending_mlp_out)
                        )
                        pending_mlp_out = None
                    h_state, h_norm, _, _ = self._apply_hyper_res(
                        spec.pre_attn_hyper,
                        h_state,
                        sublayer_out=pending_hyper_sub,
                        norm_mod=spec.input_layernorm,
                        norm_params=spec.in_norm_params,
                    )
                    pending_hyper_sub = None
                    residual = h_state.mean(dim=2)
                    hidden = residual
                    if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                        qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                    else:
                        qkv_lin = spec.in_proj_qkv(h_norm)
                        z_lin = spec.in_proj_z(h_norm)
                elif (
                    use_fusions
                    and spec.qkvz_fused is not None
                    and spec.qkvz_fused.shared_signs
                    and spec.in_norm_params is not None
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    if spec.qkvz_fused.uses_dp4a_i8(hidden.dtype):
                        h_norm = None if use_fused_ab else torch.empty_like(hidden)
                        if pending_mlp_out is not None:
                            x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    pending_mlp_out,
                                    hidden,
                                    nw,
                                    spec.qkvz_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkvz_fused.padded_in,
                                    subspace_dim=spec.qkvz_fused.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                    dh_info=pending_mlp_dh,
                                )
                            )
                            assert hidden_new is not None
                            hidden = hidden_new
                            pending_mlp_out = None
                            pending_mlp_dh = None
                        else:
                            x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    hidden,
                                    None,
                                    nw,
                                    spec.qkvz_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkvz_fused.padded_in,
                                    subspace_dim=spec.qkvz_fused.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                )
                            )
                        if use_fused_ab:
                            x_i8_ab = x_i8
                            x_sc_ab = x_sc
                        residual = hidden
                        can_defer_gdn_qkv_dh = (
                            use_fused_ab
                            and self._has_fused_conv_gdn_ab_dh
                            and spec.output_gate_type == "silu"
                            and isinstance(spec.qkvz_fused, _FusedDoubleHadamardProjection)
                            and spec.qkvz_fused.has_no_bias
                            and spec.qkvz_fused.subspace_dim_out in (64, 128)
                            and len(spec.qkvz_fused.signs_out_splits) == 2
                            and spec.qkvz_fused.signs_out_splits[0].numel() == spec.conv_dim
                            and (spec.conv_dim % spec.qkvz_fused.subspace_dim_out == 0)
                        )
                        if can_defer_gdn_qkv_dh:
                            assert isinstance(spec.qkvz_fused, _FusedDoubleHadamardProjection)
                            qkv_lin, z_raw = _forward_from_rotated_i8_with_bias(
                                spec.qkvz_fused.inner_fused,
                                x_i8,
                                x_sc,
                                out_dtype=hidden.dtype,
                                x_bias=x_bias,
                            )
                            z_lin = _finish_dh_tensor(
                                z_raw,
                                spec.qkvz_fused.signs_out_splits[1],
                                spec.qkvz_fused.subspace_dim_out,
                            )
                            qkv_gdn_dh = (
                                spec.qkvz_fused.signs_out_splits[0],
                                spec.qkvz_fused.subspace_dim_out,
                            )
                        else:
                            qkv_lin, z_lin = _forward_from_rotated_i8_with_bias(
                                spec.qkvz_fused,
                                x_i8,
                                x_sc,
                                out_dtype=hidden.dtype,
                                x_bias=x_bias,
                            )
                    else:
                        if pending_mlp_out is not None:
                            _finish_pending_mlp_dh()
                            assert pending_mlp_out is not None
                            x_rot, hidden = cuda_ext.residual_rmsnorm_fwht(
                                pending_mlp_out,
                                hidden,
                                nw,
                                spec.qkvz_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkvz_fused.padded_in,
                                subspace_dim=spec.qkvz_fused.subspace_dim,
                                weight_offset=n_off,
                            )
                            pending_mlp_out = None
                        else:
                            x_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                                hidden,
                                None,
                                nw,
                                spec.qkvz_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkvz_fused.padded_in,
                                subspace_dim=spec.qkvz_fused.subspace_dim,
                                weight_offset=n_off,
                            )
                        residual = hidden
                        if spec.in_norm_fast is not None:
                            iw, ieps = spec.in_norm_fast
                            h_norm = F.rms_norm(hidden, (iw.shape[0],), iw, ieps)
                        else:
                            h_norm = spec.input_layernorm(hidden)
                        qkv_lin, z_lin = spec.qkvz_fused.forward_from_rotated(
                            x_rot, out_dtype=hidden.dtype
                        )
                elif (
                    use_fusions
                    and spec.in_norm_params is not None
                    and isinstance(spec.in_proj_qkv, _TRELLIS_LIKE)
                    and not bool(getattr(spec.in_proj_qkv, "input_already_rotated", False))
                    and spec.in_proj_qkv.uses_dp4a_i8(hidden.dtype)
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    h_norm = torch.empty_like(hidden)
                    if pending_mlp_out is not None:
                        x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                pending_mlp_out,
                                hidden,
                                nw,
                                spec.in_proj_qkv.signs_in,
                                eps=n_eps,
                                padded_in=spec.in_proj_qkv.padded_in,
                                subspace_dim=spec.in_proj_qkv.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                                dh_info=pending_mlp_dh,
                            )
                        )
                        assert hidden_new is not None
                        hidden = hidden_new
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                hidden,
                                None,
                                nw,
                                spec.in_proj_qkv.signs_in,
                                eps=n_eps,
                                padded_in=spec.in_proj_qkv.padded_in,
                                subspace_dim=spec.in_proj_qkv.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                            )
                        )
                    if use_fused_ab:
                        x_i8_ab = x_i8
                        x_sc_ab = x_sc
                    residual = hidden
                    can_defer_gdn_qkv_dh = (
                        use_fused_ab
                        and self._has_fused_conv_gdn_ab_dh
                        and spec.output_gate_type == "silu"
                        and _can_defer_dh_linear(spec.in_proj_qkv)
                        and spec.in_proj_qkv.out_features == spec.conv_dim
                        and (spec.conv_dim % spec.in_proj_qkv.subspace_dim_out == 0)
                    )
                    if can_defer_gdn_qkv_dh:
                        assert isinstance(spec.in_proj_qkv, DoubleHadamardTrellisLinear)
                        qkv_lin = _forward_from_rotated_i8_with_bias(
                            spec.in_proj_qkv.inner,
                            x_i8,
                            x_sc,
                            out_dtype=hidden.dtype,
                            x_bias=x_bias,
                        )
                        qkv_gdn_dh = (
                            spec.in_proj_qkv.signs_out,
                            spec.in_proj_qkv.subspace_dim_out,
                        )
                    else:
                        qkv_lin = _forward_from_rotated_i8_with_bias(
                            spec.in_proj_qkv,
                            x_i8,
                            x_sc,
                            out_dtype=hidden.dtype,
                            x_bias=x_bias,
                        )
                    z_lin = spec.in_proj_z(h_norm)
                else:
                    hidden = _flush_pending_mlp(hidden)
                    residual = hidden
                    if spec.in_norm_fast is not None:
                        iw, ieps = spec.in_norm_fast
                        h_norm = F.rms_norm(hidden, (iw.shape[0],), iw, ieps)
                    else:
                        h_norm = spec.input_layernorm(hidden)
                    if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                        qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                    else:
                        qkv_lin = spec.in_proj_qkv(h_norm)
                        z_lin = spec.in_proj_z(h_norm)

                a_t: torch.Tensor | None = None
                b_t: torch.Tensor | None = None
                if not use_fused_ab:
                    assert h_norm is not None
                    if (
                        use_fusions
                        and h_norm.dtype == torch.bfloat16
                        and spec.ab_weight.dtype == torch.bfloat16
                        and (spec.ab_weight.shape[1] % 8 == 0)
                    ):
                        ab = cuda_ext.bf16_skinny_gemv(
                            h_norm.view(1, -1), spec.ab_weight, out=spec.ab_out_buf
                        )
                    else:
                        ab = F.linear(h_norm.view(1, -1), spec.ab_weight)
                    a_t = ab[:, : spec.num_v_heads]
                    b_t = ab[:, spec.num_v_heads :]

                # 2) Causal conv1d update + SiLU + Gated DeltaNet recurrent step + RMSNormGated
                conv_st = self._gdn_conv_states[spec.layer_idx]
                rec_st = self._gdn_rec_states[spec.layer_idx]
                attn_out_dh: tuple[torch.Tensor, int] | None = None
                can_defer_gdn_out_dh = (
                    h_state is None
                    and _can_defer_dh_linear(spec.out_proj)
                    and self._can_consume_post_attn_dh(spec, use_fusions, hidden.dtype)
                )
                if self.gdn_state_fp8 and spec.output_gate_type == "silu":
                    assert a_t is not None and b_t is not None
                    if use_fusions:
                        qkv_conv = cuda_ext.causal_conv1d_update(
                            qkv_lin.view(1, spec.conv_dim),
                            conv_st,
                            spec.conv_weight,
                            spec.conv_bias,
                            True,
                        )
                    else:
                        conv_st[:, :, :-1].copy_(conv_st[:, :, 1:].clone())
                        conv_st[:, :, -1].copy_(qkv_lin.view(1, spec.conv_dim))
                        cv = (conv_st.float() * spec.conv_weight.float().unsqueeze(0)).sum(dim=-1)
                        if spec.conv_bias is not None:
                            cv = cv + spec.conv_bias.float().unsqueeze(0)
                        qkv_conv = F.silu(cv).to(hidden.dtype)
                    gdn_out = gdn_decode_step_h2fp8(
                        qkv_conv,
                        z_lin.view(1, -1),
                        a_t,
                        b_t,
                        spec.A_log,
                        spec.dt_bias,
                        spec.gdn_norm_weight,
                        self._gdn_rec_states_fp8[spec.layer_idx],
                        self._gdn_rec_scales[spec.layer_idx],
                        spec.num_k_heads,
                        spec.num_v_heads,
                        spec.head_k_dim,
                        spec.head_v_dim,
                        norm_eps=spec.gdn_norm_eps,
                        pace_clip_alpha=self.pace_clip_alpha,
                    )
                    attn_out = spec.out_proj(gdn_out.unsqueeze(1))
                elif use_fusions and spec.output_gate_type == "silu":
                    if use_fused_ab:
                        assert isinstance(spec.out_proj, _TRELLIS_LIKE)
                        assert x_i8_ab is not None and x_sc_ab is not None
                        assert spec.ab_w_rot_i8 is not None and spec.ab_row_sc is not None
                        if qkv_gdn_dh is not None:
                            ext_gdn = cuda_ext.get_cuda_ext()
                            gdn_i8, gdn_sc = ext_gdn.mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8(
                                qkv_lin.view(1, spec.conv_dim),
                                conv_st,
                                spec.conv_weight,
                                spec.conv_bias,
                                pos_t,
                                z_lin.view(1, -1),
                                x_i8_ab,
                                x_sc_ab,
                                spec.ab_w_rot_i8,
                                spec.ab_row_sc,
                                spec.A_log,
                                spec.dt_bias,
                                spec.gdn_norm_weight,
                                rec_st,
                                spec.out_proj.signs_in,
                                spec.num_k_heads,
                                spec.num_v_heads,
                                spec.head_k_dim,
                                spec.head_v_dim,
                                spec.ab_subspace_dim,
                                spec.out_proj.subspace_dim,
                                spec.gdn_norm_eps,
                                qkv_gdn_dh[0],
                                int(qkv_gdn_dh[1]),
                            )
                        else:
                            gdn_i8, gdn_sc = conv1d_gdn_ab_decode_step_fwht_i8(
                                qkv_lin.view(1, spec.conv_dim),
                                conv_st,
                                spec.conv_weight,
                                spec.conv_bias,
                                pos_t,
                                z_lin.view(1, -1),
                                x_i8_ab,
                                x_sc_ab,
                                spec.ab_w_rot_i8,
                                spec.ab_row_sc,
                                spec.A_log,
                                spec.dt_bias,
                                spec.gdn_norm_weight,
                                rec_st,
                                spec.out_proj.signs_in,
                                spec.num_k_heads,
                                spec.num_v_heads,
                                spec.head_k_dim,
                                spec.head_v_dim,
                                spec.ab_subspace_dim,
                                spec.out_proj.subspace_dim,
                                spec.gdn_norm_eps,
                            )
                        if can_defer_gdn_out_dh:
                            assert isinstance(spec.out_proj, DoubleHadamardTrellisLinear)
                            attn_out = spec.out_proj.inner.forward_from_rotated_i8(
                                gdn_i8, gdn_sc, out_dtype=hidden.dtype
                            )
                            attn_out_dh = (spec.out_proj.signs_out, spec.out_proj.subspace_dim_out)
                        else:
                            attn_out = spec.out_proj.forward_from_rotated_i8(
                                gdn_i8, gdn_sc, out_dtype=hidden.dtype
                            )
                    elif self._spec_uses_fused_conv_gdn(spec):
                        assert isinstance(spec.out_proj, _TRELLIS_LIKE)
                        assert a_t is not None and b_t is not None
                        gdn_i8, gdn_sc = cuda_ext.conv1d_gdn_decode_step_fwht_i8(
                            qkv_lin.view(1, spec.conv_dim),
                            conv_st,
                            spec.conv_weight,
                            spec.conv_bias,
                            pos_t,
                            z_lin.view(1, -1),
                            a_t,
                            b_t,
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            rec_st,
                            spec.out_proj.signs_in,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            spec.head_k_dim,
                            spec.head_v_dim,
                            spec.out_proj.subspace_dim,
                            spec.gdn_norm_eps,
                        )
                        if can_defer_gdn_out_dh:
                            assert isinstance(spec.out_proj, DoubleHadamardTrellisLinear)
                            attn_out = spec.out_proj.inner.forward_from_rotated_i8(
                                gdn_i8, gdn_sc, out_dtype=hidden.dtype
                            )
                            attn_out_dh = (spec.out_proj.signs_out, spec.out_proj.subspace_dim_out)
                        else:
                            attn_out = spec.out_proj.forward_from_rotated_i8(
                                gdn_i8, gdn_sc, out_dtype=hidden.dtype
                            )
                    else:
                        assert a_t is not None and b_t is not None
                        qkv_conv = cuda_ext.causal_conv1d_update(
                            qkv_lin.view(1, spec.conv_dim),
                            conv_st,
                            spec.conv_weight,
                            spec.conv_bias,
                            True,
                        )
                        if (
                            spec.out_is_trellis
                            and isinstance(spec.out_proj, _TRELLIS_LIKE)
                            and spec.head_k_dim == 128
                            and spec.head_v_dim == 128
                            and spec.out_proj.padded_in == spec.num_v_heads * 128
                            and spec.out_proj.subspace_dim in (64, 128)
                            and spec.out_proj.uses_dp4a_i8(hidden.dtype)
                        ):
                            gdn_i8, gdn_sc = cuda_ext.gdn_decode_step_fwht_i8(
                                qkv_conv,
                                z_lin.view(1, -1),
                                a_t,
                                b_t,
                                spec.A_log,
                                spec.dt_bias,
                                spec.gdn_norm_weight,
                                rec_st,
                                spec.out_proj.signs_in,
                                spec.num_k_heads,
                                spec.num_v_heads,
                                spec.head_k_dim,
                                spec.head_v_dim,
                                spec.out_proj.subspace_dim,
                                spec.gdn_norm_eps,
                            )
                            if can_defer_gdn_out_dh:
                                assert isinstance(spec.out_proj, DoubleHadamardTrellisLinear)
                                attn_out = spec.out_proj.inner.forward_from_rotated_i8(
                                    gdn_i8, gdn_sc, out_dtype=hidden.dtype
                                )
                                attn_out_dh = (
                                    spec.out_proj.signs_out,
                                    spec.out_proj.subspace_dim_out,
                                )
                            else:
                                attn_out = spec.out_proj.forward_from_rotated_i8(
                                    gdn_i8, gdn_sc, out_dtype=hidden.dtype
                                )
                        else:
                            gdn_out = cuda_ext.gdn_decode_step(
                                qkv_conv,
                                z_lin.view(1, -1),
                                a_t,
                                b_t,
                                spec.A_log,
                                spec.dt_bias,
                                spec.gdn_norm_weight,
                                rec_st,
                                spec.num_k_heads,
                                spec.num_v_heads,
                                spec.head_k_dim,
                                spec.head_v_dim,
                                spec.gdn_norm_eps,
                            )
                            attn_out = spec.out_proj(gdn_out.unsqueeze(1))
                else:
                    assert a_t is not None and b_t is not None
                    conv_st[:, :, :-1].copy_(conv_st[:, :, 1:].clone())
                    conv_st[:, :, -1].copy_(qkv_lin.view(1, spec.conv_dim))
                    cv = (conv_st.float() * spec.conv_weight.float().unsqueeze(0)).sum(dim=-1)
                    if spec.conv_bias is not None:
                        cv = cv + spec.conv_bias.float().unsqueeze(0)
                    qkv_conv = F.silu(cv).to(hidden.dtype)
                    kd = spec.num_k_heads * spec.head_k_dim
                    q, k, v = torch.split(qkv_conv.float(), [kd, kd, spec.num_v_heads * spec.head_v_dim], dim=-1)
                    rep = spec.num_v_heads // spec.num_k_heads
                    q = q.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                    k = k.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                    v = v.view(1, spec.num_v_heads, spec.head_v_dim)
                    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (spec.head_k_dim ** 0.5)
                    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
                    decay = (-spec.A_log.exp() * F.softplus(a_t.float() + spec.dt_bias)).exp()[..., None, None]
                    beta = torch.sigmoid(b_t.float()).unsqueeze(-1)
                    rec_f32 = rec_st.float() if rec_st.dtype != torch.float32 else rec_st
                    rec_f32.mul_(decay)
                    kv_mem = (rec_f32 * k.unsqueeze(-1)).sum(dim=-2)
                    delta = (v - kv_mem) * beta
                    rec_f32.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                    out = (rec_f32 * q.unsqueeze(-1)).sum(dim=-2)
                    if rec_st.dtype != torch.float32:
                        rec_st.copy_(rec_f32.to(rec_st.dtype))
                    out = apply_gdn_output_gate(
                        out,
                        spec.gdn_norm_weight,
                        z_lin.view(1, spec.num_v_heads, spec.head_v_dim),
                        norm_eps=spec.gdn_norm_eps,
                        output_gate_type=spec.output_gate_type,
                    )
                    gdn_out = out.reshape(1, -1).to(hidden.dtype)
                    attn_out = spec.out_proj(gdn_out.unsqueeze(1))

                if h_state is not None and spec.post_attn_hyper is not None:
                    if attn_out_dh is not None:
                        attn_out = _finish_dh_tensor(attn_out, attn_out_dh[0], attn_out_dh[1])
                        attn_out_dh = None
                    h_state, h_mlp, _, _ = self._apply_hyper_res(
                        spec.post_attn_hyper,
                        h_state,
                        sublayer_out=attn_out,
                        norm_mod=spec.post_attention_layernorm,
                        norm_params=spec.post_attn_norm_params,
                    )
                    _, pending_hyper_sub = self._run_mlp(
                        spec, attn_out, residual, use_fusions=False, h_mlp_override=h_mlp
                    )
                    hidden = h_state.mean(dim=2)
                    pending_mlp_out = None
                    pending_mlp_dh = None
                else:
                    mlp_dh_box: list[tuple[torch.Tensor, int] | None] | None = (
                        [] if h_state is None else None
                    )
                    hidden, pending_mlp_out = self._run_mlp(
                        spec,
                        attn_out,
                        residual,
                        use_fusions,
                        attn_out_dh=attn_out_dh,
                        out_mlp_dh=mlp_dh_box,
                    )
                    pending_mlp_dh = mlp_dh_box[0] if mlp_dh_box else None
                    if h_state is not None:
                        if pending_mlp_out is not None:
                            h_state = h_state + (attn_out + pending_mlp_out).unsqueeze(2)
                            hidden = hidden + pending_mlp_out
                            pending_mlp_out = None
                            pending_mlp_dh = None
                        else:
                            h_state = hidden.unsqueeze(2).expand_as(h_state).contiguous()
            else:
                slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                is_frontier_attn = bool(
                    (h_state is not None and spec.pre_attn_hyper is not None)
                    or spec.block_attn_res is not None
                    or (loop_iter >= 1 and spec.cross_pass_ctrl is not None)
                    or spec.sconv is not None
                    or spec.d_rel is not None
                    or (self.loop_config is not None and self.loop_config.residual_quant_loop_kv)
                    or spec.is_mla
                    or spec.is_sparse_qsa
                    or spec.is_inkling_attn
                    or spec.attn_gate_proj is not None
                    or spec.no_rope
                )

                if is_frontier_attn:
                    hidden = _flush_pending_gemma(hidden)
                    if pending_mlp_out is not None:
                        _finish_pending_mlp_dh()
                        assert pending_mlp_out is not None
                        if h_state is not None:
                            pending_hyper_sub = (
                                pending_mlp_out
                                if pending_hyper_sub is None
                                else (pending_hyper_sub + pending_mlp_out)
                            )
                        else:
                            hidden = hidden + pending_mlp_out
                        pending_mlp_out = None

                    y_q: torch.Tensor | None = None
                    y_k: torch.Tensor | None = None
                    y_v: torch.Tensor | None = None
                    y_mlp: torch.Tensor | None = None
                    h_norm_f: torch.Tensor | None = None

                    if h_state is not None and spec.pre_attn_hyper is not None:
                        h_state, h_norm_f, _, _ = self._apply_hyper_res(
                            spec.pre_attn_hyper,
                            h_state,
                            sublayer_out=pending_hyper_sub,
                            norm_mod=spec.input_layernorm,
                            norm_params=spec.in_norm_params,
                        )
                        pending_hyper_sub = None
                        residual = h_state.mean(dim=2)
                        hidden = residual
                    else:
                        hidden, y_q, y_k, y_v, y_mlp = self._run_inkling_ctrl_step(
                            spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                        )
                        if spec.sconv is not None:
                            hidden = self._apply_sconv(spec, loop_iter, hidden, update_state=True)
                        residual = hidden
                        if y_q is None:
                            h_norm_f = spec.input_layernorm(hidden)

                    if spec.is_mla:
                        assert h_norm_f is not None
                        o_out = self._run_mla_layer(
                            spec, h_norm_f, start_pos=start_pos_int, pos_vec=pos_t, update_cache=True
                        )
                    else:
                        q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_aux = self._run_inkling_in_proj(
                            spec, h_norm_f, y_q, y_k, y_v
                        )

                        attn_gate_bhsd: torch.Tensor | None = None
                        if spec.has_attn_gate:
                            q_lin_4d = q_lin.reshape(1, 1, spec.num_heads, spec.head_dim * 2)
                            q_lin = q_lin_4d[..., : spec.head_dim]
                            attn_gate_bhsd = q_lin_4d[..., spec.head_dim :].transpose(1, 2)
                        else:
                            q_lin = q_lin.reshape(1, 1, spec.num_heads, spec.head_dim)
                            if attn_gate_lin is not None:
                                attn_gate_bhsd = attn_gate_lin.reshape(
                                    1, 1, spec.num_heads, spec.head_dim
                                ).transpose(1, 2)
                            elif spec.attn_gate_proj is not None:
                                attn_gate_bhsd = (
                                    spec.attn_gate_proj(h_aux)
                                    .reshape(1, 1, spec.num_heads, spec.head_dim)
                                    .transpose(1, 2)
                                )
                        k_raw = k_lin.reshape(1, 1, spec.num_kv_heads, spec.head_dim)
                        v_raw = k_raw if v_lin is None else v_lin.reshape(1, 1, spec.num_kv_heads, spec.head_dim)

                        q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
                        k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
                        if spec.is_inkling_attn:
                            v = v_raw
                        elif spec.v_norm_eps is not None:
                            v = F.rms_norm(v_raw, (spec.head_dim,), None, spec.v_norm_eps)
                        else:
                            v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw
                        q = q.transpose(1, 2)
                        k = k.transpose(1, 2)
                        v = v.transpose(1, 2)

                        if spec.is_inkling_attn:
                            k = self._run_inkling_dyn_conv4(
                                spec, loop_iter, h_aux, k, is_v=False, start_pos=start_pos_int, update_cache=True
                            )
                            v = self._run_inkling_dyn_conv4(
                                spec, loop_iter, h_aux, v, is_v=True, start_pos=start_pos_int, update_cache=True
                            )
                            if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                                cos = spec.cos_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                sin = spec.sin_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                q, k = _apply_partial_rope(q, k, cos, sin)
                            if q_rel_lin is not None:
                                q_rel = q_rel_lin.reshape(1, 1, spec.num_heads, -1).transpose(1, 2)
                            elif spec.q_rel_proj is not None:
                                q_rel = spec.q_rel_proj(h_aux).reshape(1, 1, spec.num_heads, -1).transpose(1, 2)
                            else:
                                q_rel = None
                            ink_hint = (
                                r4_seq_len_hint
                                if r4_seq_len_hint is not None
                                else (int(start_pos_int) + 1 if start_pos_int is not None else None)
                            )
                            attn_out = self._run_inkling_attend(
                                spec,
                                slot_idx,
                                q,
                                k,
                                v,
                                q_rel,
                                attn_gate_bhsd,
                                start_pos=None,
                                pos_vec=pos_t,
                                seq_len_t=seq_len_t,
                                tree_mask=None,
                                update_cache=True,
                                seq_len_hint=ink_hint,
                            )
                            attn_flat = attn_out.transpose(1, 2).reshape(1, 1, spec.num_heads * spec.head_dim)
                            o_out = spec.o_proj(attn_flat)
                        elif spec.is_sparse_qsa:
                            if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                                cos = spec.cos_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                sin = spec.sin_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                q, k = _apply_partial_rope(q, k, cos, sin)
                            attn_out = self._run_sparse_qsa_attend(
                                spec,
                                h_aux,
                                q,
                                k,
                                v,
                                attn_gate_bhsd,
                                start_pos=start_pos_int,
                                pos_vec=pos_t,
                                update_cache=True,
                            )
                            attn_flat = attn_out.transpose(1, 2).reshape(1, 1, spec.num_heads * spec.head_dim)
                            o_out = spec.o_proj(attn_flat)
                        else:
                            if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                                cos = spec.cos_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                sin = spec.sin_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                                q, k = _apply_partial_rope(q, k, cos, sin)
                            if (
                                self.loop_config is not None
                                and self.loop_config.residual_quant_loop_kv
                                and self.loop_config.loop_start <= spec.layer_idx < self.loop_config.loop_end
                            ):
                                if loop_iter == 0:
                                    self._loop_base_k[spec.layer_idx] = k.detach()
                                    self._loop_base_v[spec.layer_idx] = v.detach()
                                else:
                                    bk = self._loop_base_k.get(spec.layer_idx)
                                    bv = self._loop_base_v.get(spec.layer_idx)
                                    if bk is not None and bk.shape == k.shape:
                                        k = _residual_quant_2b_delta(bk, k)
                                    if bv is not None and bv.shape == v.shape:
                                        v = _residual_quant_2b_delta(bv, v)
                            if self._uniform_kv is not None:
                                self._uniform_kv.write_m_graph(slot_idx, k, v, pos_t)
                                if spec.d_rel is not None and isinstance(self._uniform_kv, StaticFP16KVCache):
                                    k_buf = self._uniform_kv.k_bufs[slot_idx]
                                    v_buf = self._uniform_kv.v_bufs[slot_idx]
                                    cap = self._uniform_kv.max_seq_len
                                    k_pos = torch.arange(cap, device=self.device, dtype=torch.long)
                                    valid = (k_pos.unsqueeze(0) < seq_len_t.unsqueeze(1)).view(1, 1, 1, cap)
                                    rel_b = self._compute_d_rel_bias(spec, pos_t, k_pos, q.device, q.dtype)
                                    assert rel_b is not None
                                    add_m = torch.zeros(
                                        (1, rel_b.shape[1], 1, cap), dtype=q.dtype, device=q.device
                                    ).masked_fill(~valid, float("-inf")) + rel_b
                                    gqa = spec.num_heads // spec.num_kv_heads
                                    attn_out = F.scaled_dot_product_attention(
                                        q, k_buf, v_buf, attn_mask=add_m, scale=spec.scaling, enable_gqa=(gqa > 1)
                                    )
                                else:
                                    attn_out = self._uniform_kv.attend_m_graph(
                                        slot_idx, q, pos_t, seq_len_t=seq_len_t, scaling=spec.scaling
                                    )
                            elif spec.het_r4_cache is not None:
                                write_pos = (
                                    (pos_t % spec.het_r4_cache.max_seq_len)
                                    if spec.sliding_window is not None
                                    else pos_t
                                )
                                spec.het_r4_cache.write_m_graph(spec.het_r4_slot, k, v, write_pos)
                                attn_out = spec.het_r4_cache.attend_m_graph(
                                    spec.het_r4_slot, q, pos_t, seq_len_t=seq_len_t, scaling=spec.scaling
                                )
                            else:
                                k_buf = self._het_k_bufs[slot_idx]
                                v_buf = self._het_v_bufs[slot_idx]
                                cap = self._het_caps[slot_idx]
                                slot_pos = (pos_t % cap) if spec.sliding_window is not None else pos_t
                                idx_exp = slot_pos.view(1, 1, 1, 1).expand(1, spec.num_kv_heads, 1, spec.head_dim)
                                k_buf.scatter_(2, idx_exp, k)
                                v_buf.scatter_(2, idx_exp, v)
                                arange_c = self._het_aranges[slot_idx]
                                mask = (arange_c.unsqueeze(0) < seq_len_t.unsqueeze(1)).view(1, 1, 1, cap)
                                gqa = spec.num_heads // spec.num_kv_heads
                                if spec.d_rel is not None:
                                    rel_b = self._compute_d_rel_bias(spec, pos_t, arange_c, q.device, q.dtype)
                                    assert rel_b is not None
                                    add_m = torch.zeros(
                                        (1, rel_b.shape[1], 1, cap), dtype=q.dtype, device=q.device
                                    ).masked_fill(~mask, float("-inf")) + rel_b
                                    attn_out = F.scaled_dot_product_attention(
                                        q, k_buf, v_buf, attn_mask=add_m, scale=spec.scaling, enable_gqa=(gqa > 1)
                                    )
                                else:
                                    attn_out = F.scaled_dot_product_attention(
                                        q, k_buf, v_buf, attn_mask=mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                                    )
                            attn_flat = attn_out.transpose(1, 2).reshape(1, 1, spec.num_heads * spec.head_dim)
                            if attn_gate_bhsd is not None:
                                attn_flat = attn_flat * torch.sigmoid(
                                    attn_gate_bhsd.transpose(1, 2).reshape(1, 1, spec.num_heads * spec.head_dim)
                                )
                            o_out = spec.o_proj(attn_flat)

                    if h_state is not None and spec.post_attn_hyper is not None:
                        h_state, h_mlp, _, _ = self._apply_hyper_res(
                            spec.post_attn_hyper,
                            h_state,
                            sublayer_out=o_out,
                            norm_mod=spec.post_attention_layernorm,
                            norm_params=spec.post_attn_norm_params,
                        )
                        _, pending_hyper_sub = self._run_mlp(
                            spec, o_out, residual, use_fusions=False, h_mlp_override=h_mlp
                        )
                        hidden = h_state.mean(dim=2)
                        pending_mlp_out = None
                    elif y_mlp is not None:
                        res2 = residual + o_out
                        h_mlp_in = spec.post_attention_layernorm(y_mlp + o_out)
                        _, mlp_out = self._run_mlp(
                            spec, o_out, res2, use_fusions=False, h_mlp_override=h_mlp_in
                        )
                        hidden = (res2 + mlp_out) if mlp_out is not None else res2
                        pending_mlp_out = None
                    else:
                        hidden, pending_mlp_out = self._run_mlp(spec, o_out, residual, use_fusions)
                        if pending_mlp_out is not None and (
                            self._has_inkling_block_res
                            or spec.cross_pass_ctrl is not None
                            or self.loop_config is not None
                        ):
                            hidden = hidden + pending_mlp_out
                            pending_mlp_out = None
                        if h_state is not None:
                            if pending_mlp_out is not None:
                                h_state = h_state + (o_out + pending_mlp_out).unsqueeze(2)
                                hidden = hidden + pending_mlp_out
                                pending_mlp_out = None
                            else:
                                h_state = hidden.unsqueeze(2).expand_as(h_state).contiguous()
                else:
                    # Standard Full or Sliding Attention layer (fast fused CUDA path preserved verbatim)
                    r4_cache: StaticR4KVCache | None = None
                    r4_slot = -1
                    if isinstance(self._uniform_kv, StaticR4KVCache):
                        r4_cache = self._uniform_kv
                        r4_slot = slot_idx
                    elif spec.het_r4_cache is not None:
                        r4_cache = spec.het_r4_cache
                        r4_slot = spec.het_r4_slot

                    can_fused_r4 = (
                        r4_cache is not None
                        and use_fusions
                        and spec.cos_cache is not None
                        and spec.sin_cache is not None
                        and spec.cos_cache.shape[-1] <= spec.head_dim
                        and (spec.cos_cache.shape[-1] % 2 == 0)
                        and (spec.q_norm is None or spec.q_norm_params is not None)
                        and (spec.k_norm is None or spec.k_norm_params is not None)
                        and (
                            spec.q_norm_params is None
                            or spec.k_norm_params is None
                            or (
                                spec.q_norm_params[1] == spec.k_norm_params[1]
                                and spec.q_norm_params[2] == spec.k_norm_params[2]
                            )
                        )
                    )
                    qkv_dh_args: tuple[tuple[torch.Tensor, ...], int] | None = None
                    if (
                        use_fusions
                        and spec.qkv_fused is not None
                        and spec.qkv_fused.shared_signs
                        and spec.in_norm_params is not None
                    ):
                        nw, n_eps, n_off = spec.in_norm_params
                        can_defer_qkv_dh = (
                            can_fused_r4
                            and self._has_r4_pack_dh
                            and not spec.has_attn_gate
                            and not spec.k_eq_v
                            and spec.v_norm is None
                            and isinstance(spec.qkv_fused, _FusedDoubleHadamardProjection)
                            and spec.qkv_fused.has_no_bias
                            and spec.qkv_fused.subspace_dim_out in (64, 128)
                            and len(spec.qkv_fused.signs_out_splits) == 3
                        )
                        if spec.qkv_fused.uses_dp4a_i8(hidden.dtype):
                            if pending_gemma is not None:
                                p_out, (pw, peps, poff), p_sc = pending_gemma
                                x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                                    cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
                                        p_out,
                                        hidden,
                                        pw,
                                        peps,
                                        poff,
                                        p_sc,
                                        nw,
                                        n_eps,
                                        n_off,
                                        spec.qkv_fused.signs_in,
                                        padded_in=spec.qkv_fused.padded_in,
                                        subspace_dim=spec.qkv_fused.subspace_dim,
                                    )
                                )
                                assert hidden_new is not None
                                hidden = hidden_new
                                pending_gemma = None
                            elif pending_mlp_out is not None:
                                x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                                    self._call_residual_rmsnorm_fwht_i8_dh(
                                        pending_mlp_out,
                                        hidden,
                                        nw,
                                        spec.qkv_fused.signs_in,
                                        eps=n_eps,
                                        padded_in=spec.qkv_fused.padded_in,
                                        subspace_dim=spec.qkv_fused.subspace_dim,
                                        weight_offset=n_off,
                                        dh_info=pending_mlp_dh,
                                    )
                                )
                                assert hidden_new is not None
                                hidden = hidden_new
                                pending_mlp_out = None
                                pending_mlp_dh = None
                            else:
                                x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                                    self._call_residual_rmsnorm_fwht_i8_dh(
                                        hidden,
                                        None,
                                        nw,
                                        spec.qkv_fused.signs_in,
                                        eps=n_eps,
                                        padded_in=spec.qkv_fused.padded_in,
                                        subspace_dim=spec.qkv_fused.subspace_dim,
                                        weight_offset=n_off,
                                    )
                                )
                            residual = hidden
                            if can_defer_qkv_dh:
                                assert isinstance(spec.qkv_fused, _FusedDoubleHadamardProjection)
                                outs = _forward_from_rotated_i8_with_bias(
                                    spec.qkv_fused.inner_fused,
                                    x_i8,
                                    x_sc,
                                    out_dtype=hidden.dtype,
                                    x_bias=x_bias,
                                )
                                qkv_dh_args = (
                                    spec.qkv_fused.signs_out_splits,
                                    spec.qkv_fused.subspace_dim_out,
                                )
                            else:
                                outs = _forward_from_rotated_i8_with_bias(
                                    spec.qkv_fused,
                                    x_i8,
                                    x_sc,
                                    out_dtype=hidden.dtype,
                                    x_bias=x_bias,
                                )
                        else:
                            hidden = _flush_pending_gemma(hidden)
                            if pending_mlp_out is not None:
                                _finish_pending_mlp_dh()
                                assert pending_mlp_out is not None
                                x_rot, hidden = cuda_ext.residual_rmsnorm_fwht(
                                    pending_mlp_out,
                                    hidden,
                                    nw,
                                    spec.qkv_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkv_fused.padded_in,
                                    subspace_dim=spec.qkv_fused.subspace_dim,
                                    weight_offset=n_off,
                                )
                                pending_mlp_out = None
                            else:
                                x_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                                    hidden,
                                    None,
                                    nw,
                                    spec.qkv_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkv_fused.padded_in,
                                    subspace_dim=spec.qkv_fused.subspace_dim,
                                    weight_offset=n_off,
                                )
                            residual = hidden
                            if can_defer_qkv_dh:
                                assert isinstance(spec.qkv_fused, _FusedDoubleHadamardProjection)
                                outs = spec.qkv_fused.inner_fused.forward_from_rotated(
                                    x_rot, out_dtype=hidden.dtype
                                )
                                qkv_dh_args = (
                                    spec.qkv_fused.signs_out_splits,
                                    spec.qkv_fused.subspace_dim_out,
                                )
                            else:
                                outs = spec.qkv_fused.forward_from_rotated(x_rot, out_dtype=hidden.dtype)
                        if spec.k_eq_v:
                            q_lin, k_lin = outs
                            v_lin = None
                        else:
                            q_lin, k_lin, v_lin = outs
                    else:
                        hidden = _flush_pending_gemma(hidden)
                        hidden = _flush_pending_mlp(hidden)
                        residual = hidden
                        h_norm = spec.input_layernorm(hidden)
                        if spec.qkv_fused is not None and spec.qkv_fused.shared_signs:
                            outs = spec.qkv_fused(h_norm)
                            if spec.k_eq_v:
                                q_lin, k_lin = outs
                                v_lin = None
                            else:
                                q_lin, k_lin, v_lin = outs
                        else:
                            assert spec.q_proj is not None and spec.k_proj is not None
                            q_lin = spec.q_proj(h_norm)
                            k_lin = spec.k_proj(h_norm)
                            v_lin = spec.v_proj(h_norm) if spec.v_proj is not None else None

                    attn_gate: torch.Tensor | None = None
                    if spec.has_attn_gate:
                        q_lin_4d = q_lin.view(1, 1, spec.num_heads, spec.head_dim * 2)
                        q_lin = q_lin_4d[..., : spec.head_dim]
                        attn_gate = q_lin_4d[:, 0, :, spec.head_dim :]
                    else:
                        q_lin = q_lin.view(1, 1, spec.num_heads, spec.head_dim)

                    k_raw = k_lin.view(1, 1, spec.num_kv_heads, spec.head_dim)
                    v_raw = k_raw if v_lin is None else v_lin.view(1, 1, spec.num_kv_heads, spec.head_dim)

                    o_out = None
                    o_out_dh: tuple[torch.Tensor, int] | None = None
                    if can_fused_r4:
                        assert r4_cache is not None and spec.cos_cache is not None and spec.sin_cache is not None
                        v_eps = 0.0
                        if spec.v_norm_eps is not None:
                            v_in = v_raw
                            v_eps = float(spec.v_norm_eps)
                        elif spec.v_norm is not None:
                            v_in = spec.v_norm(v_raw)
                        else:
                            v_in = v_raw

                        can_fuse_o_i8 = (
                            spec.o_is_trellis
                            and isinstance(spec.o_proj, _TRELLIS_LIKE)
                            and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                            and spec.o_proj.padded_in == spec.num_heads * spec.head_dim
                            and spec.o_proj.subspace_dim in (64, 128)
                            and r4_cache.padded_dim == spec.head_dim
                            and spec.head_dim in (64, 128, 256, 512)
                        )
                        if can_fuse_o_i8:
                            o_lin = spec.o_proj
                            assert isinstance(o_lin, _TRELLIS_LIKE)
                            use_skip_o_fwht = spec.skip_o_fwht and (attn_gate is None)
                            can_defer_o_dh = (
                                _can_defer_dh_linear(o_lin)
                                and self._can_consume_post_attn_dh(spec, use_fusions, hidden.dtype)
                            )
                            if qkv_dh_args is not None:
                                o_res = self._r4kv_pack_and_attend_dh(
                                    r4_cache,
                                    r4_slot,
                                    spec,
                                    q_lin,
                                    k_raw,
                                    v_in,
                                    pos_t=pos_t,
                                    seq_len_t=seq_len_t,
                                    qkv_dh_splits=qkv_dh_args[0],
                                    dh_subspace_dim=qkv_dh_args[1],
                                    v_norm_eps=v_eps,
                                    o_signs=o_lin.signs_in,
                                    o_quant_i8=True,
                                    o_subspace_dim=o_lin.subspace_dim,
                                    skip_o_fwht=use_skip_o_fwht,
                                    seq_len_hint=r4_seq_len_hint,
                                )
                                assert isinstance(o_res, tuple)
                                o_i8, o_sc = o_res
                            elif self._r4_fused_has_skip_o_fwht:
                                o_i8, o_sc = r4_cache.fused_qk_norm_rope_pack_and_attend(
                                    r4_slot,
                                    q_lin,
                                    k_raw,
                                    v_in,
                                    spec.q_norm_params,
                                    spec.k_norm_params,
                                    spec.cos_cache,
                                    spec.sin_cache,
                                    pos_t,
                                    seq_len_t,
                                    scaling=spec.scaling,
                                    o_signs=o_lin.signs_in,
                                    o_quant_i8=True,
                                    o_subspace_dim=o_lin.subspace_dim,
                                    v_norm_eps=v_eps,
                                    attn_gate=attn_gate,
                                    skip_o_fwht=use_skip_o_fwht,
                                    seq_len_hint=r4_seq_len_hint,
                                )
                            elif use_skip_o_fwht:
                                q_nw = spec.q_norm_params[0] if spec.q_norm_params is not None else None
                                k_nw = spec.k_norm_params[0] if spec.k_norm_params is not None else None
                                n_eps = (
                                    spec.q_norm_params[1]
                                    if spec.q_norm_params is not None
                                    else (spec.k_norm_params[1] if spec.k_norm_params is not None else 1e-6)
                                )
                                w_off = (
                                    spec.q_norm_params[2]
                                    if spec.q_norm_params is not None
                                    else (spec.k_norm_params[2] if spec.k_norm_params is not None else 0.0)
                                )
                                q_rot_4d = cuda_ext.qk_norm_rope_r4_pack(
                                    q_lin.contiguous(),
                                    k_raw.contiguous(),
                                    v_in.contiguous(),
                                    q_nw,
                                    k_nw,
                                    spec.cos_cache,
                                    spec.sin_cache,
                                    pos_t,
                                    r4_cache.k_packed[r4_slot],
                                    r4_cache.k_scales[r4_slot],
                                    r4_cache.v_packed[r4_slot],
                                    r4_cache.v_scales[r4_slot],
                                    r4_cache.k_bits,
                                    r4_cache.v_bits,
                                    norm_eps=n_eps,
                                    weight_offset=w_off,
                                    rotate_q=True,
                                    v_norm_eps=float(v_eps),
                                )
                                max_splits, p_out, p_m, p_l = r4_cache._ensure_scratch(spec.num_heads)
                                n_groups = (spec.num_heads * r4_cache.padded_dim) // int(o_lin.subspace_dim)
                                o_i8 = torch.empty(
                                    (1, 1, spec.num_heads * r4_cache.padded_dim),
                                    dtype=torch.int8,
                                    device=self.device,
                                )
                                o_sc = torch.empty(
                                    (1, 1, n_groups), dtype=torch.float32, device=self.device
                                )
                                cuda_ext.r4kv_decode_attn(
                                    q_rot_4d[:, :, 0, :].contiguous(),
                                    r4_cache.k_packed[r4_slot],
                                    r4_cache.k_scales[r4_slot],
                                    r4_cache.v_packed[r4_slot],
                                    r4_cache.v_scales[r4_slot],
                                    seq_len_t,
                                    r4_cache.k_bits,
                                    r4_cache.v_bits,
                                    float(spec.scaling),
                                    q_is_rotated=True,
                                    partial_out=p_out,
                                    partial_m=p_m,
                                    partial_l=p_l,
                                    seq_len_hint=(r4_cache.max_seq_len if r4_seq_len_hint is None else int(r4_seq_len_hint)),
                                    max_splits=max_splits,
                                    o_signs=o_lin.signs_in,
                                    out_i8=o_i8,
                                    out_sc=o_sc,
                                    attn_gate=None,
                                    skip_o_fwht=True,
                                )
                            else:
                                o_i8, o_sc = r4_cache.fused_qk_norm_rope_pack_and_attend(
                                    r4_slot,
                                    q_lin,
                                    k_raw,
                                    v_in,
                                    spec.q_norm_params,
                                    spec.k_norm_params,
                                    spec.cos_cache,
                                    spec.sin_cache,
                                    pos_t,
                                    seq_len_t,
                                    scaling=spec.scaling,
                                    o_signs=o_lin.signs_in,
                                    o_quant_i8=True,
                                    o_subspace_dim=o_lin.subspace_dim,
                                    v_norm_eps=v_eps,
                                    attn_gate=attn_gate,
                                    seq_len_hint=r4_seq_len_hint,
                                )
                            if can_defer_o_dh:
                                assert isinstance(o_lin, DoubleHadamardTrellisLinear)
                                o_out = o_lin.inner.forward_from_rotated_i8(
                                    o_i8, o_sc, out_dtype=hidden.dtype
                                )
                                o_out_dh = (o_lin.signs_out, o_lin.subspace_dim_out)
                            else:
                                o_out = o_lin.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
                        else:
                            if qkv_dh_args is not None:
                                attn_out = self._r4kv_pack_and_attend_dh(
                                    r4_cache,
                                    r4_slot,
                                    spec,
                                    q_lin,
                                    k_raw,
                                    v_in,
                                    pos_t=pos_t,
                                    seq_len_t=seq_len_t,
                                    qkv_dh_splits=qkv_dh_args[0],
                                    dh_subspace_dim=qkv_dh_args[1],
                                    v_norm_eps=v_eps,
                                    o_quant_i8=False,
                                    seq_len_hint=r4_seq_len_hint,
                                )
                            else:
                                attn_out = r4_cache.fused_qk_norm_rope_pack_and_attend(
                                    r4_slot,
                                    q_lin,
                                    k_raw,
                                    v_in,
                                    spec.q_norm_params,
                                    spec.k_norm_params,
                                    spec.cos_cache,
                                    spec.sin_cache,
                                    pos_t,
                                    seq_len_t,
                                    scaling=spec.scaling,
                                    v_norm_eps=v_eps,
                                    seq_len_hint=r4_seq_len_hint,
                                )
                            assert isinstance(attn_out, torch.Tensor)
                    else:
                        if spec.q_norm_fast is not None:
                            qw, qeps = spec.q_norm_fast
                            q = F.rms_norm(q_lin, (spec.head_dim,), qw, qeps)
                        else:
                            q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
                        if spec.k_norm_fast is not None:
                            kw, keps = spec.k_norm_fast
                            k = F.rms_norm(k_raw, (spec.head_dim,), kw, keps)
                        else:
                            k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
                        if spec.v_norm_eps is not None:
                            v = F.rms_norm(v_raw, (spec.head_dim,), None, spec.v_norm_eps)
                        else:
                            v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw

                        q = q.transpose(1, 2)
                        k = k.transpose(1, 2)
                        v = v.transpose(1, 2)

                        if spec.cos_cache is not None and spec.sin_cache is not None:
                            cos = spec.cos_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                            sin = spec.sin_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                            q, k = _apply_partial_rope(q, k, cos, sin)

                        if self._uniform_kv is not None:
                            self._uniform_kv.write_m_graph(slot_idx, k, v, pos_t)
                            attn_out = self._uniform_kv.attend_m_graph(
                                slot_idx,
                                q,
                                pos_t,
                                seq_len_t=seq_len_t,
                                scaling=spec.scaling,
                            )
                        elif spec.het_r4_cache is not None:
                            write_pos = (
                                (pos_t % spec.het_r4_cache.max_seq_len)
                                if spec.sliding_window is not None
                                else pos_t
                            )
                            spec.het_r4_cache.write_m_graph(spec.het_r4_slot, k, v, write_pos)
                            attn_out = spec.het_r4_cache.attend_m_graph(
                                spec.het_r4_slot,
                                q,
                                pos_t,
                                seq_len_t=seq_len_t,
                                scaling=spec.scaling,
                            )
                        else:
                            k_buf = self._het_k_bufs[slot_idx]
                            v_buf = self._het_v_bufs[slot_idx]
                            cap = self._het_caps[slot_idx]
                            slot_pos = (pos_t % cap) if spec.sliding_window is not None else pos_t
                            idx_exp = slot_pos.view(1, 1, 1, 1).expand(1, spec.num_kv_heads, 1, spec.head_dim)
                            k_buf.scatter_(2, idx_exp, k)
                            v_buf.scatter_(2, idx_exp, v)

                            arange_c = self._het_aranges[slot_idx]
                            valid = arange_c.unsqueeze(0) < seq_len_t.unsqueeze(1)
                            mask = valid.view(1, 1, 1, cap)
                            gqa = spec.num_heads // spec.num_kv_heads
                            attn_out = F.scaled_dot_product_attention(
                                q, k_buf, v_buf, attn_mask=mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                            )

                    if o_out is None:
                        attn_flat = attn_out.transpose(1, 2).reshape(1, 1, spec.num_heads * spec.head_dim)
                        if attn_gate is not None:
                            attn_flat = attn_flat * torch.sigmoid(
                                attn_gate.reshape(1, 1, spec.num_heads * spec.head_dim)
                            )
                        o_out = spec.o_proj(attn_flat)
                    if spec.has_gemma_norms and use_fusions and spec.post_ffn_norm_params is not None:
                        hidden, mlp_out_g = self._run_mlp(
                            spec,
                            o_out,
                            residual,
                            use_fusions,
                            defer_gemma_post=True,
                            attn_out_dh=o_out_dh,
                        )
                        assert mlp_out_g is not None
                        pending_gemma = (mlp_out_g, spec.post_ffn_norm_params, spec.layer_scalar)
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        attn_mlp_dh_box: list[tuple[torch.Tensor, int] | None] = []
                        hidden, pending_mlp_out = self._run_mlp(
                            spec,
                            o_out,
                            residual,
                            use_fusions,
                            attn_out_dh=o_out_dh,
                            out_mlp_dh=attn_mlp_dh_box,
                        )
                        pending_mlp_dh = attn_mlp_dh_box[0] if attn_mlp_dh_box else None
                        if pending_mlp_out is not None and (
                            self._has_inkling_block_res
                            or spec.cross_pass_ctrl is not None
                            or self.loop_config is not None
                        ):
                            hidden = _flush_pending_mlp(hidden)

            # Inkling cross-pass memory & block attention residual bookkeeping.
            if self.loop_config is not None and self.loop_config.core_start <= spec.layer_idx < self.loop_config.core_end:
                hidden = _flush_pending_mlp(hidden)
                pass_mem[spec.layer_idx] = hidden
            if self._has_inkling_block_res:
                hidden = _flush_pending_mlp(hidden)
                block_count += 1
                if self._inkling_block_size > 0 and (block_count % self._inkling_block_size) == 0:
                    completed_blocks.append(hidden)

        if h_state is not None:
            if pending_hyper_sub is not None:
                h_state = h_state + pending_hyper_sub.unsqueeze(2)
                pending_hyper_sub = None
            hidden = h_state.mean(dim=2)

        if (
            use_fusions
            and isinstance(self._lm_head, _TRELLIS_LIKE)
            and self._final_norm_params is not None
        ):
            nw, n_eps, n_off = self._final_norm_params
            lm_lin = self._lm_head
            if lm_lin.uses_dp4a_i8(hidden.dtype):
                if pending_gemma is not None:
                    p_out, (pw, peps, poff), p_sc = pending_gemma
                    lm_i8, lm_sc, lm_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                        cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
                            p_out,
                            hidden,
                            pw,
                            peps,
                            poff,
                            p_sc,
                            nw,
                            n_eps,
                            n_off,
                            lm_lin.signs_in,
                            padded_in=lm_lin.padded_in,
                            subspace_dim=lm_lin.subspace_dim,
                        )
                    )
                    pending_gemma = None
                else:
                    lm_i8, lm_sc, lm_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                        self._call_residual_rmsnorm_fwht_i8_dh(
                            pending_mlp_out if pending_mlp_out is not None else hidden,
                            hidden if pending_mlp_out is not None else None,
                            nw,
                            lm_lin.signs_in,
                            eps=n_eps,
                            padded_in=lm_lin.padded_in,
                            subspace_dim=lm_lin.subspace_dim,
                            weight_offset=n_off,
                            dh_info=pending_mlp_dh if pending_mlp_out is not None else None,
                        )
                    )
                    pending_mlp_out = None
                    pending_mlp_dh = None
                if (
                    greedy_argmax_only
                    and self._screened_head_index is not None
                    and isinstance(lm_lin, TrellisLinear)
                    and lm_lin.bias is None
                    and lm_lin.bits in (2, 3, 4)
                    and lm_lin.trellis_depth <= 10
                    and lm_lin.subspace_dim in (64, 128)
                ):
                    next_tok = self._greedy_screened_argmax(
                        lm_i8,
                        lm_sc,
                        next_token_out=next_token_out,
                        advance_token_id=advance_token_id,
                        advance_pos=advance_pos,
                        advance_seq_len=advance_seq_len,
                    )
                    return None, next_tok
                if (
                    greedy_argmax_only
                    and isinstance(lm_lin, TrellisLinear)
                    and lm_lin.bias is None
                    and lm_lin.bits in (2, 3, 4, 5, 6)
                    and lm_lin.trellis_depth <= 10
                    and lm_lin.subspace_dim in (64, 128)
                    and (self._final_logit_softcapping is None or self._final_logit_softcapping > 0.0)
                    and cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
                ):
                    next_tok = cuda_ext.trellis_gemv_v3_i8_argmax_preq(
                        lm_i8,
                        lm_sc,
                        lm_lin.packed,
                        lm_lin.tile_scales,
                        lm_lin.lut_f32,
                        lm_lin.out_features,
                        lm_lin.padded_in,
                        lm_lin.bits,
                        lm_lin.trellis_depth,
                        lm_lin.a0,
                        lm_lin.a1,
                        lm_lin.subspace_dim,
                        next_token_out=next_token_out,
                        token_id_opt=advance_token_id,
                        pos_opt=advance_pos,
                        seq_len_opt=advance_seq_len,
                        max_seq_len=self.max_seq_len,
                    )
                    return None, next_tok.reshape(())
                logits = _forward_from_rotated_i8_with_bias(
                    lm_lin, lm_i8, lm_sc, out_dtype=hidden.dtype, x_bias=lm_x_bias
                ).squeeze(1)
            else:
                hidden = _flush_pending_gemma(hidden)
                _finish_pending_mlp_dh()
                lm_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                    pending_mlp_out if pending_mlp_out is not None else hidden,
                    hidden if pending_mlp_out is not None else None,
                    nw,
                    lm_lin.signs_in,
                    eps=n_eps,
                    padded_in=lm_lin.padded_in,
                    subspace_dim=lm_lin.subspace_dim,
                    weight_offset=n_off,
                )
                logits = lm_lin.forward_from_rotated(lm_rot, out_dtype=hidden.dtype).squeeze(1)
        else:
            hidden = _flush_pending_gemma(hidden)
            res_rmsnorm_fn = (
                getattr(cuda_ext.get_cuda_ext(), "mate_cuda_residual_rmsnorm", None)
                if (use_fusions and self._final_norm_params is not None)
                else None
            )
            if res_rmsnorm_fn is not None and self._final_norm_params is not None:
                fnw, fn_eps, fn_off = self._final_norm_params
                if pending_mlp_out is not None:
                    dh_s = pending_mlp_dh[0] if pending_mlp_dh is not None else None
                    dh_b = int(pending_mlp_dh[1]) if pending_mlp_dh is not None else 0
                    hidden, _ = res_rmsnorm_fn(
                        pending_mlp_out, hidden, fnw, fn_eps, fn_off, dh_s, dh_b
                    )
                    pending_mlp_out = None
                    pending_mlp_dh = None
                else:
                    hidden, _ = res_rmsnorm_fn(hidden, None, fnw, fn_eps, fn_off, None, 0)
            else:
                hidden = _flush_pending_mlp(hidden)
                hidden = self._norm(hidden)
            if (
                greedy_argmax_only
                and self._screened_head_index is not None
                and isinstance(self._lm_head, TrellisLinear)
                and self._lm_head.bias is None
            ):
                lm_lin = self._lm_head
                lm_i8, lm_sc = _fwht_quantize_i8_cpu(
                    hidden.reshape(1, -1), lm_lin.signs_in, lm_lin.padded_in, lm_lin.subspace_dim
                )
                next_tok = self._greedy_screened_argmax(
                    lm_i8,
                    lm_sc,
                    next_token_out=next_token_out,
                    advance_token_id=advance_token_id,
                    advance_pos=advance_pos,
                    advance_seq_len=advance_seq_len,
                )
                return None, next_tok
            if (
                greedy_argmax_only
                and self._screened_bf16_lm_head is not None
                and (self._final_logit_softcapping is None or self._final_logit_softcapping > 0.0)
            ):
                argmax_fn = getattr(self._screened_bf16_lm_head, "forward_argmax", None)
                if argmax_fn is None:
                    argmax_fn = getattr(self._screened_bf16_lm_head, "greedy_argmax", None)
                if callable(argmax_fn):
                    h_2d = hidden.reshape(1, -1)
                    out_tok_buf = (
                        next_token_out.view(1)
                        if (
                            next_token_out is not None
                            and next_token_out.dtype == torch.int64
                            and next_token_out.is_contiguous()
                        )
                        else self._screened_bf16_out_tok
                    )
                    try:
                        res = argmax_fn(
                            h_2d,
                            out_tok=out_tok_buf,
                            out_logit=self._screened_bf16_out_logit,
                            survivor_count_out=self._screened_bf16_surv_count,
                            survivor_buf=self._screened_bf16_surv_buf,
                        )
                    except TypeError:
                        res = argmax_fn(h_2d)
                    next_tok = res[0] if isinstance(res, tuple) else res
                    if isinstance(next_tok, torch.Tensor):
                        next_tok = next_tok.reshape(())
                    if next_token_out is not None and isinstance(next_tok, torch.Tensor):
                        if next_tok.data_ptr() != next_token_out.data_ptr():
                            next_token_out.copy_(next_tok.to(dtype=next_token_out.dtype))
                        next_tok_ret = next_token_out.reshape(())
                    else:
                        next_tok_ret = next_tok
                    if advance_token_id is not None and isinstance(next_tok_ret, torch.Tensor):
                        advance_token_id.copy_(
                            next_tok_ret.to(dtype=advance_token_id.dtype).view_as(advance_token_id)
                        )
                    if advance_pos is not None:
                        advance_pos.add_(1)
                    if advance_seq_len is not None:
                        advance_seq_len.add_(1).clamp_(max=self.max_seq_len)
                    return None, next_tok_ret
            logits = self._lm_head(hidden).squeeze(1)
        if self._final_logit_softcapping is not None:
            cap_v = self._final_logit_softcapping
            logits = torch.tanh(logits / cap_v) * cap_v
        next_tok = torch.argmax(logits[0], dim=-1)
        return logits, next_tok

    def _can_use_fused_greedy_argmax(self) -> bool:
        if (
            self._screened_bf16_lm_head is not None
            and self._pinned_embed_weight is None
            and (self._final_logit_softcapping is None or self._final_logit_softcapping > 0.0)
        ):
            return True
        if not (
            self._use_cuda_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
            and self._pinned_embed_weight is None
            and (self._final_logit_softcapping is None or self._final_logit_softcapping > 0.0)
        ):
            return False
        lm_lin = self._lm_head
        has_argmax_kernel = bool(
            (self._screened_head_index is not None and cuda_ext.has_screened_head_ops())
            or cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
        )
        return bool(
            lm_lin.uses_dp4a_i8(self.dtype)
            and lm_lin.bias is None
            and lm_lin.bits in (2, 3, 4)
            and lm_lin.trellis_depth <= 10
            and lm_lin.subspace_dim in (64, 128)
            and has_argmax_kernel
        )

    def _run_attn_range_layer(
        self,
        spec: _AttnLayerSpec,
        slot_idx: int,
        loop_iter: int,
        hidden: torch.Tensor,
        start_pos: int,
        pos_vec: torch.Tensor,
        tree_mask: torch.Tensor | None = None,
        update_cache: bool = True,
        h_state: torch.Tensor | None = None,
        pending_hyper_sub: torch.Tensor | None = None,
        y_q: torch.Tensor | None = None,
        y_k: torch.Tensor | None = None,
        y_v: torch.Tensor | None = None,
        y_mlp: torch.Tensor | None = None,
        use_fusions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run one attention + MLP/MoE block over [1, M, H] across all frontier attention variants."""
        m = int(hidden.shape[1])
        s0 = int(start_pos)
        s1 = s0 + m

        h_norm: torch.Tensor | None = None
        fused_qkv_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        if h_state is not None and spec.pre_attn_hyper is not None:
            h_state, h_norm, _, _ = self._apply_hyper_res(
                spec.pre_attn_hyper,
                h_state,
                sublayer_out=pending_hyper_sub,
                norm_mod=spec.input_layernorm,
                norm_params=spec.in_norm_params,
            )
            pending_hyper_sub = None
            residual = h_state.mean(dim=2)
            hidden = residual
        else:
            if spec.sconv is not None:
                hidden = self._apply_sconv(spec, loop_iter, hidden, update_state=update_cache)
            residual = hidden
            if (
                use_fusions
                and y_q is None
                and not spec.is_mla
                and not spec.is_inkling_attn
                and not spec.is_sparse_qsa
                and spec.inkling_fused_in_proj is None
                and spec.attn_gate_proj is None
                and spec.qkv_fused is not None
                and spec.qkv_fused.shared_signs
                and spec.in_norm_params is not None
                and spec.qkv_fused.uses_dp4a_i8(hidden.dtype)
            ):
                nw, n_eps, n_off = spec.in_norm_params
                qkv_i8, qkv_sc, qkv_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                    self._call_residual_rmsnorm_fwht_i8_dh(
                        hidden,
                        None,
                        nw,
                        spec.qkv_fused.signs_in,
                        eps=n_eps,
                        padded_in=spec.qkv_fused.padded_in,
                        subspace_dim=spec.qkv_fused.subspace_dim,
                        weight_offset=n_off,
                    )
                )
                outs = _forward_from_rotated_i8_with_bias(
                    spec.qkv_fused,
                    qkv_i8,
                    qkv_sc,
                    out_dtype=hidden.dtype,
                    x_bias=qkv_x_bias,
                )
                if spec.k_eq_v:
                    fused_qkv_out = (outs[0], outs[1], None)
                else:
                    fused_qkv_out = (outs[0], outs[1], outs[2])
            elif y_q is None:
                h_norm = spec.input_layernorm(hidden)

        if spec.is_mla:
            assert h_norm is not None
            o_out = self._run_mla_layer(
                spec, h_norm, start_pos=s0, pos_vec=pos_vec, update_cache=update_cache
            )
        else:
            if fused_qkv_out is not None:
                q_lin, k_lin, v_lin = fused_qkv_out
                attn_gate_lin = None
                q_rel_lin = None
                h_aux = hidden
            else:
                q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_aux = self._run_inkling_in_proj(
                    spec, h_norm, y_q, y_k, y_v
                )

            attn_gate: torch.Tensor | None = None
            attn_gate_bhsd: torch.Tensor | None = None
            if spec.has_attn_gate:
                q_lin, ag_4d = torch.chunk(
                    q_lin.reshape(1, m, spec.num_heads, spec.head_dim * 2), 2, dim=-1
                )
                attn_gate = ag_4d.reshape(1, m, spec.num_heads * spec.head_dim)
                attn_gate_bhsd = ag_4d.transpose(1, 2)
            else:
                q_lin = q_lin.reshape(1, m, spec.num_heads, spec.head_dim)
                if attn_gate_lin is not None:
                    ag_4d = attn_gate_lin.reshape(1, m, spec.num_heads, spec.head_dim)
                    attn_gate = ag_4d.reshape(1, m, spec.num_heads * spec.head_dim)
                    attn_gate_bhsd = ag_4d.transpose(1, 2)
                elif spec.attn_gate_proj is not None:
                    ag_4d = spec.attn_gate_proj(h_aux).reshape(1, m, spec.num_heads, spec.head_dim)
                    attn_gate = ag_4d.reshape(1, m, spec.num_heads * spec.head_dim)
                    attn_gate_bhsd = ag_4d.transpose(1, 2)

            k_raw = k_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
            v_raw = k_raw if v_lin is None else v_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)

            q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
            k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
            if spec.is_inkling_attn:
                v = v_raw
            elif spec.v_norm_eps is not None:
                v = F.rms_norm(v_raw, (spec.head_dim,), None, spec.v_norm_eps)
            else:
                v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            if spec.is_inkling_attn:
                k = self._run_inkling_dyn_conv4(
                    spec, loop_iter, h_aux, k, is_v=False, start_pos=s0, update_cache=update_cache
                )
                v = self._run_inkling_dyn_conv4(
                    spec, loop_iter, h_aux, v, is_v=True, start_pos=s0, update_cache=update_cache
                )
                if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                    cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)
                if q_rel_lin is not None:
                    q_rel = q_rel_lin.reshape(1, m, spec.num_heads, -1).transpose(1, 2)
                elif spec.q_rel_proj is not None:
                    q_rel = spec.q_rel_proj(h_aux).reshape(1, m, spec.num_heads, -1).transpose(1, 2)
                else:
                    q_rel = None
                attn_out = self._run_inkling_attend(
                    spec,
                    slot_idx,
                    q,
                    k,
                    v,
                    q_rel,
                    attn_gate_bhsd,
                    start_pos=s0,
                    pos_vec=pos_vec,
                    seq_len_t=None,
                    tree_mask=tree_mask,
                    update_cache=update_cache,
                    seq_len_hint=s0 + m,
                )
                attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                o_out = spec.o_proj(attn_flat)
            elif spec.is_sparse_qsa:
                if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                    cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)
                attn_out = self._run_sparse_qsa_attend(
                    spec,
                    h_aux,
                    q,
                    k,
                    v,
                    attn_gate_bhsd,
                    start_pos=s0,
                    pos_vec=pos_vec,
                    update_cache=update_cache,
                )
                attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                o_out = spec.o_proj(attn_flat)
            else:
                if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                    cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)

                if (
                    self.loop_config is not None
                    and self.loop_config.residual_quant_loop_kv
                    and self.loop_config.loop_start <= spec.layer_idx < self.loop_config.loop_end
                ):
                    if loop_iter == 0:
                        self._loop_base_k[spec.layer_idx] = k.detach()
                        self._loop_base_v[spec.layer_idx] = v.detach()
                    else:
                        bk = self._loop_base_k.get(spec.layer_idx)
                        bv = self._loop_base_v.get(spec.layer_idx)
                        if bk is not None and bk.shape == k.shape:
                            k = _residual_quant_2b_delta(bk, k)
                        if bv is not None and bv.shape == v.shape:
                            v = _residual_quant_2b_delta(bv, v)

                use_d_rel = spec.d_rel is not None

                def _sdpa_with_mask_and_bias(
                    q_in: torch.Tensor,
                    k_in: torch.Tensor,
                    v_in: torch.Tensor,
                    bool_mask: torch.Tensor,
                    q_positions: torch.Tensor,
                    k_positions: torch.Tensor,
                ) -> torch.Tensor:
                    gqa = spec.num_heads // spec.num_kv_heads
                    rel_bias = (
                        self._compute_d_rel_bias(spec, q_positions, k_positions, q_in.device, q_in.dtype)
                        if use_d_rel
                        else None
                    )
                    if rel_bias is not None:
                        add_mask = torch.zeros(
                            (1, rel_bias.shape[1], bool_mask.shape[-2], bool_mask.shape[-1]),
                            dtype=q_in.dtype,
                            device=q_in.device,
                        )
                        add_mask = add_mask.masked_fill(~bool_mask, float("-inf")) + rel_bias
                        return F.scaled_dot_product_attention(
                            q_in, k_in, v_in, attn_mask=add_mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                        )
                    return F.scaled_dot_product_attention(
                        q_in, k_in, v_in, attn_mask=bool_mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                    )

                if self._uniform_kv is not None:
                    if update_cache:
                        self._uniform_kv.write_range(slot_idx, k, v, s0)
                    if (
                        isinstance(self._uniform_kv, StaticR4KVCache)
                        and not use_d_rel
                        and 2 <= m <= 16
                        and spec.head_dim == self._uniform_kv.padded_dim
                    ):
                        bitmask_t = (
                            _bool_tree_mask_to_bitmask(tree_mask)
                            if tree_mask is not None
                            else None
                        )
                        attn_out = r4kv_multiq_tree_verify(
                            q,
                            self._uniform_kv.k_packed[slot_idx],
                            self._uniform_kv.k_scales[slot_idx],
                            self._uniform_kv.v_packed[slot_idx],
                            self._uniform_kv.v_scales[slot_idx],
                            prefix_len=s0,
                            k_bits=self._uniform_kv.k_bits,
                            v_bits=self._uniform_kv.v_bits,
                            attn_scale=spec.scaling,
                            q_is_rotated=False,
                            tree_mask=bitmask_t,
                            k_tree=None if update_cache else k,
                            v_tree=None if update_cache else v,
                        ).to(q.dtype)
                    elif tree_mask is None and not use_d_rel and update_cache:
                        attn_out = self._uniform_kv.attend_range(
                            slot_idx, q, start_pos=s0, scaling=spec.scaling
                        )
                    else:
                        if isinstance(self._uniform_kv, StaticFP16KVCache):
                            k_pre = self._uniform_kv.k_bufs[slot_idx][:, :, :s0, :].to(q.dtype)
                            v_pre = self._uniform_kv.v_bufs[slot_idx][:, :, :s0, :].to(q.dtype)
                        elif isinstance(self._uniform_kv, StaticR4KVCache):
                            k_pre = self._uniform_kv._unpack_prefix(
                                self._uniform_kv.k_packed[slot_idx],
                                self._uniform_kv.k_scales[slot_idx],
                                s0,
                                self._uniform_kv.k_bits,
                            ).to(q.dtype)
                            v_pre = self._uniform_kv._unpack_prefix(
                                self._uniform_kv.v_packed[slot_idx],
                                self._uniform_kv.v_scales[slot_idx],
                                s0,
                                self._uniform_kv.v_bits,
                            ).to(q.dtype)
                        else:
                            if s0 > 0:
                                k_pre, v_pre = self._uniform_kv._layers[slot_idx].reconstruct_kv(
                                    device=q.device, dtype=q.dtype
                                )
                                k_pre = k_pre[:, :, :s0, : spec.head_dim].to(q.dtype)
                                v_pre = v_pre[:, :, :s0, : spec.head_dim].to(q.dtype)
                            else:
                                k_pre = k[:, :, :0, :]
                                v_pre = v[:, :, :0, :]
                        k_cat = torch.cat([k_pre, k], dim=2) if s0 > 0 else k
                        v_cat = torch.cat([v_pre, v], dim=2) if s0 > 0 else v
                        if tree_mask is not None:
                            pre_m = torch.ones((m, s0), dtype=torch.bool, device=self.device)
                            full_m = torch.cat([pre_m, tree_mask], dim=1) if s0 > 0 else tree_mask
                        else:
                            k_pos_lin = torch.arange(s1, device=self.device)
                            full_m = k_pos_lin.unsqueeze(0) <= pos_vec.unsqueeze(1)
                        k_positions = (
                            torch.cat([torch.arange(s0, device=self.device), pos_vec], dim=0)
                            if s0 > 0
                            else pos_vec
                        )
                        attn_out = _sdpa_with_mask_and_bias(
                            q, k_cat, v_cat, full_m.view(1, 1, m, s1), pos_vec, k_positions
                        )
                elif spec.het_r4_cache is not None:
                    if spec.sliding_window is not None:
                        sw = spec.sliding_window
                        cap = spec.het_r4_cache.max_seq_len
                        prev_cnt = min(s0, sw - 1)
                        if prev_cnt > 0:
                            prev_pos = torch.arange(s0 - prev_cnt, s0, device=self.device)
                            prev_slots = prev_pos % cap
                            k_prev, v_prev = spec.het_r4_cache.unpack_slots(spec.het_r4_slot, prev_slots)
                            k_cat = torch.cat([k_prev.to(q.dtype), k], dim=2)
                            v_cat = torch.cat([v_prev.to(q.dtype), v], dim=2)
                            k_pos = torch.cat([prev_pos, pos_vec], dim=0)
                        else:
                            k_cat, v_cat = k, v
                            k_pos = pos_vec
                        if tree_mask is not None:
                            pre_ok = (
                                (k_pos[:prev_cnt].view(1, -1) > pos_vec.view(m, 1) - sw)
                                if prev_cnt > 0
                                else torch.empty((m, 0), dtype=torch.bool, device=self.device)
                            )
                            tree_ok = tree_mask & (pos_vec.view(1, m) > pos_vec.view(m, 1) - sw)
                            mask = torch.cat([pre_ok, tree_ok], dim=1).view(1, 1, m, -1)
                        else:
                            q_pos = pos_vec.view(m, 1)
                            mask = (
                                (k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)
                            ).view(1, 1, m, -1)
                        attn_out = _sdpa_with_mask_and_bias(q, k_cat, v_cat, mask, pos_vec, k_pos)
                        if update_cache:
                            spec.het_r4_cache.write_range_sliding(spec.het_r4_slot, k, v, s0)
                    else:
                        if update_cache:
                            spec.het_r4_cache.write_range(spec.het_r4_slot, k, v, s0)
                        if not use_d_rel and 2 <= m <= 16 and spec.head_dim == spec.het_r4_cache.padded_dim:
                            bitmask_t = (
                                _bool_tree_mask_to_bitmask(tree_mask)
                                if tree_mask is not None
                                else None
                            )
                            attn_out = r4kv_multiq_tree_verify(
                                q,
                                spec.het_r4_cache.k_packed[spec.het_r4_slot],
                                spec.het_r4_cache.k_scales[spec.het_r4_slot],
                                spec.het_r4_cache.v_packed[spec.het_r4_slot],
                                spec.het_r4_cache.v_scales[spec.het_r4_slot],
                                prefix_len=s0,
                                k_bits=spec.het_r4_cache.k_bits,
                                v_bits=spec.het_r4_cache.v_bits,
                                attn_scale=spec.scaling,
                                q_is_rotated=False,
                                tree_mask=bitmask_t,
                                k_tree=None if update_cache else k,
                                v_tree=None if update_cache else v,
                            ).to(q.dtype)
                        elif tree_mask is None and not use_d_rel and update_cache:
                            attn_out = spec.het_r4_cache.attend_range(
                                spec.het_r4_slot, q, start_pos=s0, scaling=spec.scaling
                            )
                        else:
                            k_pre = spec.het_r4_cache._unpack_prefix(
                                spec.het_r4_cache.k_packed[spec.het_r4_slot],
                                spec.het_r4_cache.k_scales[spec.het_r4_slot],
                                s0,
                                spec.het_r4_cache.k_bits,
                            ).to(q.dtype)
                            v_pre = spec.het_r4_cache._unpack_prefix(
                                spec.het_r4_cache.v_packed[spec.het_r4_slot],
                                spec.het_r4_cache.v_scales[spec.het_r4_slot],
                                s0,
                                spec.het_r4_cache.v_bits,
                            ).to(q.dtype)
                            k_cat = torch.cat([k_pre, k], dim=2) if s0 > 0 else k
                            v_cat = torch.cat([v_pre, v], dim=2) if s0 > 0 else v
                            if tree_mask is not None:
                                pre_m = torch.ones((m, s0), dtype=torch.bool, device=self.device)
                                full_m = torch.cat([pre_m, tree_mask], dim=1) if s0 > 0 else tree_mask
                            else:
                                full_m = torch.arange(s1, device=self.device).unsqueeze(0) <= pos_vec.unsqueeze(1)
                            k_pos = (
                                torch.cat([torch.arange(s0, device=self.device), pos_vec], dim=0)
                                if s0 > 0
                                else pos_vec
                            )
                            attn_out = _sdpa_with_mask_and_bias(
                                q, k_cat, v_cat, full_m.view(1, 1, m, s1), pos_vec, k_pos
                            )
                else:
                    k_buf = self._het_k_bufs[slot_idx]
                    v_buf = self._het_v_bufs[slot_idx]
                    cap = self._het_caps[slot_idx]
                    if spec.sliding_window is not None:
                        sw = spec.sliding_window
                        prev_cnt = min(s0, sw - 1)
                        if prev_cnt > 0:
                            prev_pos = torch.arange(s0 - prev_cnt, s0, device=self.device)
                            prev_slots = prev_pos % cap
                            k_prev = k_buf.index_select(2, prev_slots)
                            v_prev = v_buf.index_select(2, prev_slots)
                            k_cat = torch.cat([k_prev, k], dim=2)
                            v_cat = torch.cat([v_prev, v], dim=2)
                            k_pos = torch.cat([prev_pos, pos_vec], dim=0)
                        else:
                            k_cat, v_cat = k, v
                            k_pos = pos_vec
                        if tree_mask is not None:
                            pre_ok = (
                                (k_pos[:prev_cnt].view(1, -1) > pos_vec.view(m, 1) - sw)
                                if prev_cnt > 0
                                else torch.empty((m, 0), dtype=torch.bool, device=self.device)
                            )
                            tree_ok = tree_mask & (pos_vec.view(1, m) > pos_vec.view(m, 1) - sw)
                            mask = torch.cat([pre_ok, tree_ok], dim=1).view(1, 1, m, -1)
                        else:
                            q_pos = pos_vec.view(m, 1)
                            mask = (
                                (k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)
                            ).view(1, 1, m, -1)
                        attn_out = _sdpa_with_mask_and_bias(q, k_cat, v_cat, mask, pos_vec, k_pos)
                        if update_cache:
                            take = min(m, cap)
                            w_pos = torch.arange(s1 - take, s1, device=self.device) % cap
                            idx_exp = w_pos.view(1, 1, take, 1).expand(1, spec.num_kv_heads, take, spec.head_dim)
                            k_buf.scatter_(2, idx_exp, k[:, :, -take:, :])
                            v_buf.scatter_(2, idx_exp, v[:, :, -take:, :])
                    else:
                        if update_cache:
                            k_buf[:, :, s0:s1, :].copy_(k)
                            v_buf[:, :, s0:s1, :].copy_(v)
                            k_sl = k_buf[:, :, :s1, :]
                            v_sl = v_buf[:, :, :s1, :]
                        else:
                            k_sl = torch.cat([k_buf[:, :, :s0, :], k], dim=2) if s0 > 0 else k
                            v_sl = torch.cat([v_buf[:, :, :s0, :], v], dim=2) if s0 > 0 else v
                        if tree_mask is not None:
                            pre_m = torch.ones((m, s0), dtype=torch.bool, device=self.device)
                            full_m = torch.cat([pre_m, tree_mask], dim=1) if s0 > 0 else tree_mask
                        else:
                            full_m = torch.arange(s1, device=self.device).unsqueeze(0) <= pos_vec.unsqueeze(1)
                        k_pos = (
                            torch.cat([torch.arange(s0, device=self.device), pos_vec], dim=0)
                            if s0 > 0
                            else pos_vec
                        )
                        attn_out = _sdpa_with_mask_and_bias(
                            q, k_sl, v_sl, full_m.view(1, 1, m, s1), pos_vec, k_pos
                        )

                if (
                    use_fusions
                    and isinstance(spec.o_proj, _TRELLIS_LIKE)
                    and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                    and spec.o_proj.padded_in >= spec.num_heads * spec.head_dim
                    and spec.o_proj.subspace_dim in (64, 128)
                ):
                    attn_bhsd = attn_out * torch.sigmoid(attn_gate_bhsd) if attn_gate_bhsd is not None else attn_out
                    o_i8, o_sc = cuda_ext.bhsd_to_fwht_i8(
                        attn_bhsd, spec.o_proj.signs_in, spec.o_proj.padded_in, spec.o_proj.subspace_dim
                    )
                    o_out = spec.o_proj.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
                else:
                    attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                    if attn_gate is not None:
                        attn_flat = attn_flat * torch.sigmoid(attn_gate)
                    o_out = spec.o_proj(attn_flat)

        if h_state is not None and spec.post_attn_hyper is not None:
            h_state, h_mlp, _, _ = self._apply_hyper_res(
                spec.post_attn_hyper,
                h_state,
                sublayer_out=o_out,
                norm_mod=spec.post_attention_layernorm,
                norm_params=spec.post_attn_norm_params,
            )
            _, pend_h = self._run_mlp(
                spec, o_out, residual, use_fusions=False, h_mlp_override=h_mlp
            )
            return h_state.mean(dim=2), h_state, pend_h

        if y_mlp is not None:
            res2 = residual + o_out
            h_mlp_in = spec.post_attention_layernorm(y_mlp + o_out)
            _, mlp_out = self._run_mlp(
                spec, o_out, res2, use_fusions=False, h_mlp_override=h_mlp_in
            )
            hidden = (res2 + mlp_out) if mlp_out is not None else res2
            return hidden, h_state, pending_hyper_sub

        hidden, pend = self._run_mlp(spec, o_out, residual, use_fusions=use_fusions)
        if pend is not None:
            hidden = hidden + pend
        if h_state is not None:
            if pend is not None:
                h_state = h_state + (o_out + pend).unsqueeze(2)
            else:
                h_state = hidden.unsqueeze(2).expand_as(h_state).contiguous()
        return hidden, h_state, pending_hyper_sub

    @contextlib.contextmanager
    def _transient_prefill_global_kv(self, total_len: int):
        """Allocate transient BF16/FP32 K/V buffers for global Inkling slots during R4KV prefill."""
        self._prefill_global_kv_tmp.clear()
        if (
            self._is_inkling_model
            and isinstance(self._uniform_kv, StaticR4KVCache)
            and total_len > self._prefill_global_kv_min_len
        ):
            global_slots: list[tuple[int, int, int]] = []
            seen_slots: set[int] = set()
            for spec_idx, loop_iter in self._exec_schedule:
                spec = self._specs[spec_idx]
                if (
                    isinstance(spec, _AttnLayerSpec)
                    and spec.is_inkling_attn
                    and not spec.is_sparse_qsa
                    and not spec.is_mla
                    and (spec.sliding_window is None or int(spec.sliding_window) <= 0)
                ):
                    slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                    if slot_idx >= 0 and slot_idx not in seen_slots:
                        seen_slots.add(slot_idx)
                        global_slots.append((slot_idx, int(spec.num_kv_heads), int(spec.head_dim)))
            if global_slots:
                tmp_dtype = (
                    self.dtype
                    if self.dtype in (torch.bfloat16, torch.float16)
                    else (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
                )
                elem_bytes = 2 if tmp_dtype in (torch.bfloat16, torch.float16) else 4
                needed_bytes = sum(
                    2 * total_len * h_kv * hd * elem_bytes for _, h_kv, hd in global_slots
                )
                allow = True
                if self.device.type == "cuda":
                    free_bytes = int(torch.cuda.mem_get_info(self.device)[0])
                    allow = free_bytes > needed_bytes + 3 * (1024**3)
                if allow:
                    for slot_idx, h_kv, hd in global_slots:
                        k_buf = torch.empty(
                            (1, h_kv, total_len, hd), dtype=tmp_dtype, device=self.device
                        )
                        v_buf = torch.empty(
                            (1, h_kv, total_len, hd), dtype=tmp_dtype, device=self.device
                        )
                        self._prefill_global_kv_tmp[slot_idx] = (k_buf, v_buf)
        try:
            yield
        finally:
            if self._prefill_global_kv_tmp:
                tmp_vals = list(self._prefill_global_kv_tmp.values())
                self._prefill_global_kv_tmp.clear()
                del tmp_vals

    def prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 512,
        *,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        """Chunked prefill populating GDN recurrent/conv checkpoints, KV caches, and Engram history.

        When ``capture_hidden=True``, populates:
          - ``self._last_hidden_tap``: post-final-norm hidden states ``(1, seq_len, hidden_size)``.
          - ``self._last_pre_norm_hidden_tap``: pre-final-norm hidden states ``(1, seq_len, hidden_size)``
            (before ``self._norm``), used by Qwen3.5/Qwen3.8 ``NativeMTPDrafter`` which applies its own
            ``pre_fc_norm_hidden``.
          - ``self._last_layer_taps``: intermediate layer taps at ``self._resolve_tap_layers()``.
        """
        self.reset_cache()
        ids = input_ids.to(device=self.device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        seq_len = int(ids.shape[1])
        if seq_len == 0:
            raise ValueError("input_ids must be non-empty")

        all_ids_cpu = [int(t) for t in ids[0].detach().cpu().tolist()]
        last_logits: torch.Tensor | None = None
        tap_set = self._resolve_tap_layers() if capture_hidden else None
        acc_hidden: list[torch.Tensor] = []
        acc_pre_norm: list[torch.Tensor] = []
        acc_layer_taps: list[list[torch.Tensor]] | None = None
        with self._transient_prefill_global_kv(seq_len), torch.no_grad():
            for s0 in range(0, seq_len, chunk_size):
                s1 = min(seq_len, s0 + chunk_size)
                chunk = ids[:, s0:s1]
                chunk_ids_list = all_ids_cpu[s0:s1]
                engram_handle = self._launch_engram_prefetch(chunk_ids_list, start_pos=s0)
                resolved_engram: list[torch.Tensor | None] = [None]
                m = s1 - s0
                pos_vec = torch.arange(s0, s1, dtype=torch.long, device=self.device)
                hidden = self._lookup_embed(chunk)
                h_state: torch.Tensor | None = (
                    hidden.unsqueeze(2)
                    .expand(1, m, self._hyper_num_branches, hidden.shape[-1])
                    .contiguous()
                    if self._hyper_num_branches > 1
                    else None
                )
                pending_hyper_sub: torch.Tensor | None = None
                completed_blocks: list[torch.Tensor] = [hidden] if self._has_inkling_block_res else []
                block_count = 0
                pass_mem: dict[int, torch.Tensor] = {}
                chunk_layer_taps: list[torch.Tensor] = []

                for sched_i, (spec_idx, loop_iter) in enumerate(self._exec_schedule):
                    spec = self._specs[spec_idx]

                    if (
                        engram_handle is not None
                        and loop_iter == 0
                        and spec.layer_idx in self._engram_layer_ids
                    ):
                        if h_state is not None and pending_hyper_sub is not None:
                            h_state = h_state + pending_hyper_sub.unsqueeze(2)
                            pending_hyper_sub = None
                        hidden, h_state = self._apply_engram_to_state(
                            spec.layer_idx, hidden, h_state, engram_handle, resolved_engram
                        )

                    if isinstance(spec, _GDNLayerSpec):
                        if h_state is not None and spec.pre_attn_hyper is not None:
                            h_state, h_norm, _, _ = self._apply_hyper_res(
                                spec.pre_attn_hyper,
                                h_state,
                                sublayer_out=pending_hyper_sub,
                                norm_mod=spec.input_layernorm,
                                norm_params=spec.in_norm_params,
                            )
                            pending_hyper_sub = None
                            residual = h_state.mean(dim=2)
                            hidden = residual
                        else:
                            residual = hidden
                            h_norm = spec.input_layernorm(hidden)
                        if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                            qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                        else:
                            qkv_lin = spec.in_proj_qkv(h_norm)
                            z_lin = spec.in_proj_z(h_norm)
                        ab = F.linear(h_norm, spec.ab_weight)
                        a_t = ab[:, :, : spec.num_v_heads]
                        b_t = ab[:, :, spec.num_v_heads :]

                        conv_st = self._gdn_conv_states[spec.layer_idx]
                        qkv_t = qkv_lin.transpose(1, 2)
                        ksz = spec.conv_kernel_size
                        combined = torch.cat([conv_st[:, :, 1:], qkv_t], dim=-1)
                        if combined.shape[-1] >= ksz:
                            conv_st.copy_(combined[:, :, -ksz:])
                        else:
                            conv_st.zero_()
                            conv_st[:, :, -combined.shape[-1] :].copy_(combined)
                        conv_out = F.conv1d(
                            combined,
                            spec.conv_weight.unsqueeze(1),
                            bias=spec.conv_bias,
                            groups=spec.conv_dim,
                        )
                        qkv_conv = F.silu(conv_out).transpose(1, 2)

                        rec_st = self._gdn_rec_states[spec.layer_idx]
                        if self._use_cuda_fusions and spec.output_gate_type == "silu":
                            gdn_out = cuda_ext.gdn_prefill_chunk(
                                qkv_conv.contiguous(),
                                z_lin.contiguous(),
                                a_t.contiguous(),
                                b_t.contiguous(),
                                spec.A_log,
                                spec.dt_bias,
                                spec.gdn_norm_weight,
                                rec_st,
                                spec.num_k_heads,
                                spec.num_v_heads,
                                spec.head_k_dim,
                                spec.head_v_dim,
                                spec.gdn_norm_eps,
                            )
                        else:
                            outs = []
                            kd = spec.num_k_heads * spec.head_k_dim
                            rep = spec.num_v_heads // spec.num_k_heads
                            rec_f32 = rec_st.float() if rec_st.dtype != torch.float32 else rec_st
                            for t_i in range(m):
                                q, k, v = torch.split(
                                    qkv_conv[:, t_i, :].float(),
                                    [kd, kd, spec.num_v_heads * spec.head_v_dim],
                                    dim=-1,
                                )
                                q = q.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                                k = k.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                                v = v.view(1, spec.num_v_heads, spec.head_v_dim)
                                q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (spec.head_k_dim ** 0.5)
                                k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
                                decay = (-spec.A_log.exp() * F.softplus(a_t[:, t_i, :].float() + spec.dt_bias)).exp()[..., None, None]
                                beta = torch.sigmoid(b_t[:, t_i, :].float()).unsqueeze(-1)
                                rec_f32.mul_(decay)
                                kv_mem = (rec_f32 * k.unsqueeze(-1)).sum(dim=-2)
                                delta = (v - kv_mem) * beta
                                rec_f32.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                                out = (rec_f32 * q.unsqueeze(-1)).sum(dim=-2)
                                out = apply_gdn_output_gate(
                                    out,
                                    spec.gdn_norm_weight,
                                    z_lin[:, t_i, :].view(1, spec.num_v_heads, spec.head_v_dim),
                                    norm_eps=spec.gdn_norm_eps,
                                    output_gate_type=spec.output_gate_type,
                                )
                                outs.append(out.reshape(1, -1).to(hidden.dtype))
                            if rec_st.dtype != torch.float32:
                                rec_st.copy_(rec_f32.to(rec_st.dtype))
                            gdn_out = torch.stack(outs, dim=1)

                        attn_out = spec.out_proj(gdn_out)
                        if h_state is not None and spec.post_attn_hyper is not None:
                            h_state, h_mlp, _, _ = self._apply_hyper_res(
                                spec.post_attn_hyper,
                                h_state,
                                sublayer_out=attn_out,
                                norm_mod=spec.post_attention_layernorm,
                                norm_params=spec.post_attn_norm_params,
                            )
                            _, pending_hyper_sub = self._run_mlp(
                                spec, attn_out, residual, use_fusions=False, h_mlp_override=h_mlp
                            )
                            hidden = h_state.mean(dim=2)
                        else:
                            hidden, pend = self._run_mlp(spec, attn_out, residual, use_fusions=False)
                            if pend is not None:
                                hidden = hidden + pend
                            if h_state is not None:
                                if pend is not None:
                                    h_state = h_state + (attn_out + pend).unsqueeze(2)
                                else:
                                    h_state = hidden.unsqueeze(2).expand_as(h_state).contiguous()
                    else:
                        slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                        y_q = y_k = y_v = y_mlp = None
                        if h_state is None or spec.pre_attn_hyper is None:
                            hidden, y_q, y_k, y_v, y_mlp = self._run_inkling_ctrl_step(
                                spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                            )
                        hidden, h_state, pending_hyper_sub = self._run_attn_range_layer(
                            spec,
                            slot_idx,
                            loop_iter,
                            hidden,
                            start_pos=s0,
                            pos_vec=pos_vec,
                            tree_mask=None,
                            update_cache=True,
                            h_state=h_state,
                            pending_hyper_sub=pending_hyper_sub,
                            y_q=y_q,
                            y_k=y_k,
                            y_v=y_v,
                            y_mlp=y_mlp,
                        )

                    if self.loop_config is not None and self.loop_config.core_start <= spec.layer_idx < self.loop_config.core_end:
                        pass_mem[spec.layer_idx] = hidden
                    if self._has_inkling_block_res:
                        block_count += 1
                        if self._inkling_block_size > 0 and (block_count % self._inkling_block_size) == 0:
                            completed_blocks.append(hidden)
                    if tap_set is not None and sched_i in tap_set:
                        chunk_layer_taps.append(hidden.detach())

                self._record_engram_tokens(chunk_ids_list, start_pos=s0)

                if capture_hidden or s1 == seq_len:
                    if h_state is not None:
                        if pending_hyper_sub is not None:
                            h_state = h_state + pending_hyper_sub.unsqueeze(2)
                            pending_hyper_sub = None
                        hidden = h_state.mean(dim=2)
                    if capture_hidden:
                        acc_pre_norm.append(hidden.detach())
                        normed_h = self._norm(hidden)
                        acc_hidden.append(normed_h.detach())
                        if chunk_layer_taps:
                            if acc_layer_taps is None:
                                acc_layer_taps = [[t] for t in chunk_layer_taps]
                            else:
                                for i, t in enumerate(chunk_layer_taps):
                                    acc_layer_taps[i].append(t)
                        if s1 == seq_len:
                            last_h = normed_h[:, -1:, :]
                    else:
                        last_h = self._norm(hidden[:, -1:, :])
                    if s1 == seq_len:
                        logits = self._lm_head(last_h).squeeze(1)
                        if self._final_logit_softcapping is not None:
                            cap_v = self._final_logit_softcapping
                            logits = torch.tanh(logits / cap_v) * cap_v
                        last_logits = logits

        if capture_hidden:
            if acc_hidden:
                self._last_hidden_tap = (
                    acc_hidden[0] if len(acc_hidden) == 1 else torch.cat(acc_hidden, dim=1)
                )
            if acc_pre_norm:
                self._last_pre_norm_hidden_tap = (
                    acc_pre_norm[0] if len(acc_pre_norm) == 1 else torch.cat(acc_pre_norm, dim=1)
                )
            if acc_layer_taps is not None:
                self._last_layer_taps = tuple(
                    chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
                    for chunks in acc_layer_taps
                )
            elif self._last_hidden_tap is not None:
                self._last_layer_taps = (self._last_hidden_tap,)

        for spec in self._specs:
            if isinstance(spec, _GDNLayerSpec):
                idx = spec.layer_idx
                self._gdn_ckpt_conv_states[idx].copy_(self._gdn_conv_states[idx])
                if self.gdn_state_fp8:
                    q_fp8, rsc = gdn_state_to_h2_fp8(
                        self._gdn_rec_states[idx],
                        pace_clip_alpha=self.pace_clip_alpha,
                    )
                    self._gdn_rec_states_fp8[idx].copy_(q_fp8)
                    self._gdn_rec_scales[idx].copy_(rsc)
                if self._spec_uses_fused_conv_gdn(spec):
                    conv_st = self._gdn_conv_states[idx]
                    shift = seq_len % spec.conv_kernel_size
                    if shift != 0:
                        conv_st.copy_(torch.roll(conv_st, shifts=shift, dims=-1))

        self._gdn_ckpt_seq_len = seq_len
        self._gdn_tape_len = 0
        self._gdn_conv_seq_len = seq_len
        self._gdn_ckpt_dirty_from_m1 = False
        self._gdn_conv_dirty_from_ckpt = False
        self._seq_len = seq_len
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(seq_len, c.max_seq_len)
        assert last_logits is not None
        return last_logits

    def verify_tokens(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        ancestor_mask: torch.Tensor | None = None,
        *,
        capture_hidden: bool = False,
        collect_moe_telemetry: bool | None = None,
        clone_outputs: bool = False,
    ) -> torch.Tensor:
        """EngineStepBackend.verify_tokens: M=1..16 chain/tree verify via TreeWY GDN + MultiQ R4KV.

        When ``capture_hidden=True``, populates:
          - ``self._last_hidden_tap``: post-final-norm hidden states ``(1, M, hidden_size)``.
          - ``self._last_pre_norm_hidden_tap``: pre-final-norm hidden states ``(1, M, hidden_size)``
            (captured immediately before ``self._norm`` for Qwen3.5/Qwen3.8 ``NativeMTPDrafter``).
          - ``self._last_layer_taps``: intermediate layer taps at ``self._resolve_tap_layers()``.
        """
        raw_ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
        m = int(raw_ids.shape[1])
        if m < 1 or m > 16:
            raise ValueError(f"verify_tokens supports 1 <= M <= 16, got M={m}")
        s0 = int(start_pos)
        s1 = s0 + m
        if s0 < 0 or s1 > self.max_seq_len:
            raise ValueError(f"verify range [{s0}:{s1}] exceeds max_seq_len={self.max_seq_len}")

        if (
            ancestor_mask is None
            and self._engram_engine is None
            and not self._gdn_rec_states
            and not self._has_mla_or_sparse_qsa
        ):
            cap_h = bool(capture_hidden)
            tap_sig = tuple(sorted(self._resolve_tap_layers())) if cap_h else ()
            mkey = (m, cap_h, tap_sig)
            if (
                mkey not in self._m_graphs
                and cap_h
                and self.use_cuda_graph
                and m in (1, 2, 4, 6, 8)
                and m < self.max_seq_len
            ):
                self._capture_m_graph(m, capture_hidden=True)
            if mkey in self._m_graphs:
                ids_m = (
                    raw_ids
                    if (raw_ids.device == self.device and raw_ids.dtype == torch.long)
                    else raw_ids.to(device=self.device, dtype=torch.long)
                )
                st_in = self._m_static_inputs[mkey]
                st_in["token_ids"].copy_(ids_m)
                st_in["pos_vec"].copy_(torch.arange(s0, s1, dtype=torch.long, device=self.device))
                st_in["seq_len_vec"].copy_(
                    torch.arange(s0 + 1, s1 + 1, dtype=torch.long, device=self.device)
                )
                self._m_graphs[mkey].replay()
                self._seq_len = s1
                if self._uniform_kv is not None:
                    self._uniform_kv.seq_len = s1
                for c in self._het_r4_caches:
                    c.seq_len = min(s1, c.max_seq_len)
                if cap_h and mkey in self._m_static_taps:
                    st_final, st_layers, st_pre = self._m_static_taps[mkey]
                    self._last_hidden_tap = (
                        (st_final.clone() if clone_outputs else st_final)
                        if st_final is not None
                        else None
                    )
                    self._last_pre_norm_hidden_tap = (
                        (st_pre.clone() if clone_outputs else st_pre)
                        if st_pre is not None
                        else None
                    )
                    if st_layers:
                        self._last_layer_taps = tuple(
                            (t.clone() if clone_outputs else t) for t in st_layers
                        )
                    elif self._last_hidden_tap is not None:
                        self._last_layer_taps = (self._last_hidden_tap,)
                    else:
                        self._last_layer_taps = ()
                out_m = self._m_static_logits[mkey]
                return out_m.clone() if clone_outputs else out_m

        if self._gdn_rec_states:
            if self._gdn_ckpt_dirty_from_m1:
                self._sync_gdn_ckpt_from_m1()
            if s0 < self._gdn_ckpt_seq_len:
                raise ValueError(
                    f"start_pos={s0} precedes folded GDN checkpoint {self._gdn_ckpt_seq_len}"
                )
            tape_prefix = s0 - self._gdn_ckpt_seq_len
            if tape_prefix + m > self._gdn_tape_cap:
                self._gdn_tape_len = tape_prefix
                self._fold_gdn_tape()
                tape_prefix = s0 - self._gdn_ckpt_seq_len
        else:
            tape_prefix = 0

        if (
            (m >= 2 or capture_hidden)
            and self._can_capture_gdn_verify_graph()
        ):
            r4_short = s0 < 512
            cap_h = bool(capture_hidden)
            tap_sig = tuple(sorted(self._resolve_tap_layers())) if cap_h else ()
            if (m, r4_short, cap_h, tap_sig) in self._gdn_verify_graphs:
                b_cap = m
            else:
                b_cap = next((b for b in (1, 2, 4, 6, 8, 16) if b >= m), 16)
            if s0 + b_cap <= self.max_seq_len:
                if tape_prefix + b_cap > self._gdn_tape_cap:
                    self._gdn_tape_len = tape_prefix
                    self._fold_gdn_tape()
                    tape_prefix = s0 - self._gdn_ckpt_seq_len
                if not self._verify_graph_uses_corrx0():
                    self._ensure_gdn_conv_synced(s0)
                gkey = (b_cap, r4_short, cap_h, tap_sig)
                if gkey not in self._gdn_verify_graphs:
                    self._capture_gdn_verify_graph(
                        b_cap, r4_short=r4_short, capture_hidden=cap_h
                    )
                if gkey in self._gdn_verify_graphs:
                    st_in = self._gdn_verify_static_inputs[gkey]
                    if ancestor_mask is None and "host_i64_pack" in st_in:
                        nb = self.device.type == "cuda"
                        max_p = self.max_seq_len - 1
                        host_i64 = st_in["host_i64_pack"]
                        host_i64[b_cap] = s0
                        for j in range(m):
                            p_val = s0 + j
                            host_i64[b_cap + 1 + j] = p_val if p_val <= max_p else max_p
                        if m < b_cap:
                            pad_p = (s0 + 1) if (s0 + 1) <= max_p else max_p
                            for j in range(m, b_cap):
                                host_i64[b_cap + 1 + j] = pad_p
                        for j in range(b_cap):
                            host_i64[2 * b_cap + 1 + j] = tape_prefix + j

                        if raw_ids.device == self.device:
                            tok_dst = st_in["token_ids"]
                            if m == b_cap:
                                tok_dst.copy_(raw_ids)
                            else:
                                tok_dst[:, :m].copy_(raw_ids)
                                tok_dst[:, m:].copy_(raw_ids[:, :1].expand(1, b_cap - m))
                            st_in["i64_pack"][b_cap:].copy_(host_i64[b_cap:], non_blocking=nb)
                        else:
                            host_i64[:m].copy_(raw_ids[0])
                            if m < b_cap:
                                host_i64[m:b_cap].fill_(int(raw_ids[0, 0].item()))
                            st_in["i64_pack"].copy_(host_i64, non_blocking=nb)

                        host_i32 = st_in["host_i32_pack"]
                        host_i32[0] = tape_prefix
                        if st_in["last_chain_m"] != m or st_in["last_tree_was_custom"]:
                            host_i32[1 : 1 + m].copy_(st_in["chain_bits_cpu"][:m])
                            if m < b_cap:
                                host_i32[1 + m : 1 + b_cap].fill_(1)
                            host_i32[1 + b_cap : 1 + b_cap + m].copy_(
                                st_in["chain_parent_cpu"][:m]
                            )
                            if m < b_cap:
                                host_i32[1 + b_cap + m :].fill_(0)
                            st_in["i32_pack"].copy_(host_i32, non_blocking=nb)
                            st_in["last_chain_m"] = m
                            st_in["last_tree_was_custom"] = False
                        else:
                            st_in["i32_pack"][:1].copy_(host_i32[:1], non_blocking=nb)
                    else:
                        ids_g = (
                            raw_ids
                            if (raw_ids.device == self.device and raw_ids.dtype == torch.long)
                            else raw_ids.to(device=self.device, dtype=torch.long)
                        )
                        tree_mask_full, parent_idx_t, depths = _ancestor_mask_to_tree_info(
                            ancestor_mask, m, self.device
                        )
                        if ancestor_mask is None:
                            mask_bits = st_in["chain_mask_bits"][:m]
                        elif ancestor_mask.ndim == 1:
                            mask_bits = ancestor_mask.to(device=self.device, dtype=torch.int32)[:m]
                        else:
                            mask_bits = _bool_tree_mask_to_bitmask(tree_mask_full)
                        pos_m = (s0 + depths).clamp(max=self.max_seq_len - 1)
                        st_in["start_pos"].fill_(s0)
                        st_in["tape_len"].fill_(tape_prefix)
                        st_in["tape_write_idx"].copy_(st_in["arange_b"] + tape_prefix)
                        if m == b_cap:
                            st_in["token_ids"].copy_(ids_g)
                            st_in["pos_vec"].copy_(pos_m)
                            st_in["tree_mask_bits"].copy_(mask_bits)
                            st_in["parent_idx"].copy_(parent_idx_t)
                        else:
                            st_in["token_ids"][:, :m].copy_(ids_g)
                            st_in["token_ids"][:, m:].copy_(ids_g[:, :1].expand(1, b_cap - m))
                            st_in["pos_vec"][:m].copy_(pos_m)
                            st_in["pos_vec"][m:].fill_(min(s0 + 1, self.max_seq_len - 1))
                            st_in["tree_mask_bits"][:m].copy_(mask_bits)
                            st_in["tree_mask_bits"][m:].fill_(1)
                            st_in["parent_idx"][:m].copy_(parent_idx_t)
                            st_in["parent_idx"][m:].fill_(0)
                        st_in["last_tree_was_custom"] = True

                    self._gdn_verify_graphs[gkey].replay()
                    self._seq_len = s1
                    self._gdn_tape_len = tape_prefix + m
                    if self._uniform_kv is not None:
                        self._uniform_kv.seq_len = s1
                    for c in self._het_r4_caches:
                        c.seq_len = min(s1, c.max_seq_len)
                    if cap_h:
                        st_final, st_layers, st_pre = self._gdn_verify_static_taps[gkey]
                        if st_final is not None:
                            f_view = st_final[:, :m, :]
                            self._last_hidden_tap = f_view.clone() if clone_outputs else f_view
                        else:
                            self._last_hidden_tap = None
                        if st_pre is not None:
                            p_view = st_pre[:, :m, :]
                            self._last_pre_norm_hidden_tap = (
                                p_view.clone() if clone_outputs else p_view
                            )
                        else:
                            self._last_pre_norm_hidden_tap = None
                        if st_layers:
                            self._last_layer_taps = tuple(
                                (t[:, :m, :].clone() if clone_outputs else t[:, :m, :])
                                for t in st_layers
                            )
                        elif self._last_hidden_tap is not None:
                            self._last_layer_taps = (self._last_hidden_tap,)
                        else:
                            self._last_layer_taps = ()
                    out_view = self._gdn_verify_static_logits[gkey][:, :m, :]
                    return out_view.clone() if clone_outputs else out_view

        ids = (
            raw_ids
            if (raw_ids.device == self.device and raw_ids.dtype == torch.long)
            else raw_ids.to(device=self.device, dtype=torch.long)
        )
        ids_list = [int(t) for t in ids[0].detach().cpu().tolist()] if self._engram_engine is not None else []
        engram_handle = self._launch_engram_prefetch(ids_list, start_pos=s0)
        resolved_engram: list[torch.Tensor | None] = [None]

        tree_mask_full, parent_idx_t, depths = _ancestor_mask_to_tree_info(
            ancestor_mask, m, self.device
        )
        pos_vec = (s0 + depths).clamp(max=self.max_seq_len - 1)
        tree_mask_arg = tree_mask_full if ancestor_mask is not None else None
        tape_len_t = torch.tensor([tape_prefix], dtype=torch.int32, device=self.device)
        tap_set = self._resolve_tap_layers() if capture_hidden else None
        layer_taps: list[torch.Tensor] = []
        self._step_unique_experts_sum = 0
        self._step_moe_layer_count = 0
        self._last_verify_unique_experts = None
        self._collecting_moe_telemetry = (
            bool(getattr(self, "collect_moe_telemetry", False))
            if collect_moe_telemetry is None
            else bool(collect_moe_telemetry)
        )
        use_fusions = bool(
            self._use_cuda_fusions
            and self._hyper_num_branches == 1
            and not self._has_inkling_block_res
            and self.loop_config is None
        )

        with torch.no_grad():
            hidden = self._lookup_embed(ids)
            h_state: torch.Tensor | None = (
                hidden.unsqueeze(2)
                .expand(1, m, self._hyper_num_branches, hidden.shape[-1])
                .contiguous()
                if self._hyper_num_branches > 1
                else None
            )
            pending_hyper_sub: torch.Tensor | None = None
            pending_mlp_out: torch.Tensor | None = None
            completed_blocks: list[torch.Tensor] = [hidden] if self._has_inkling_block_res else []
            block_count = 0
            pass_mem: dict[int, torch.Tensor] = {}

            for sched_i, (spec_idx, loop_iter) in enumerate(self._exec_schedule):
                spec = self._specs[spec_idx]

                if (
                    engram_handle is not None
                    and loop_iter == 0
                    and spec.layer_idx in self._engram_layer_ids
                ):
                    if pending_mlp_out is not None:
                        hidden = hidden + pending_mlp_out
                        pending_mlp_out = None
                    if h_state is not None and pending_hyper_sub is not None:
                        h_state = h_state + pending_hyper_sub.unsqueeze(2)
                        pending_hyper_sub = None
                    hidden, h_state = self._apply_engram_to_state(
                        spec.layer_idx, hidden, h_state, engram_handle, resolved_engram
                    )

                if isinstance(spec, _GDNLayerSpec):
                    idx = spec.layer_idx
                    if h_state is not None and spec.pre_attn_hyper is not None:
                        if pending_mlp_out is not None:
                            pending_hyper_sub = (
                                pending_mlp_out
                                if pending_hyper_sub is None
                                else (pending_hyper_sub + pending_mlp_out)
                            )
                            pending_mlp_out = None
                        h_state, h_norm, _, _ = self._apply_hyper_res(
                            spec.pre_attn_hyper,
                            h_state,
                            sublayer_out=pending_hyper_sub,
                            norm_mod=spec.input_layernorm,
                            norm_params=spec.in_norm_params,
                        )
                        pending_hyper_sub = None
                        residual = h_state.mean(dim=2)
                        hidden = residual
                        if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                            qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                        else:
                            qkv_lin = spec.in_proj_qkv(h_norm)
                            z_lin = spec.in_proj_z(h_norm)
                    elif (
                        use_fusions
                        and spec.qkvz_fused is not None
                        and spec.qkvz_fused.shared_signs
                        and spec.in_norm_params is not None
                        and spec.qkvz_fused.uses_dp4a_i8(hidden.dtype)
                    ):
                        nw, n_eps, n_off = spec.in_norm_params
                        h_norm = torch.empty_like(hidden)
                        if pending_mlp_out is not None:
                            x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    pending_mlp_out,
                                    hidden,
                                    nw,
                                    spec.qkvz_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkvz_fused.padded_in,
                                    subspace_dim=spec.qkvz_fused.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                )
                            )
                            assert hidden_new is not None
                            hidden = hidden_new
                            pending_mlp_out = None
                        else:
                            x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    hidden,
                                    None,
                                    nw,
                                    spec.qkvz_fused.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.qkvz_fused.padded_in,
                                    subspace_dim=spec.qkvz_fused.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                )
                            )
                        residual = hidden
                        qkv_lin, z_lin = _forward_from_rotated_i8_with_bias(
                            spec.qkvz_fused,
                            x_i8,
                            x_sc,
                            out_dtype=hidden.dtype,
                            x_bias=x_bias,
                        )
                    elif (
                        use_fusions
                        and spec.in_norm_params is not None
                        and isinstance(spec.in_proj_qkv, _TRELLIS_LIKE)
                        and not bool(getattr(spec.in_proj_qkv, "input_already_rotated", False))
                        and spec.in_proj_qkv.uses_dp4a_i8(hidden.dtype)
                    ):
                        nw, n_eps, n_off = spec.in_norm_params
                        h_norm = torch.empty_like(hidden)
                        if pending_mlp_out is not None:
                            x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    pending_mlp_out,
                                    hidden,
                                    nw,
                                    spec.in_proj_qkv.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.in_proj_qkv.padded_in,
                                    subspace_dim=spec.in_proj_qkv.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                )
                            )
                            assert hidden_new is not None
                            hidden = hidden_new
                            pending_mlp_out = None
                        else:
                            x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                                self._call_residual_rmsnorm_fwht_i8_dh(
                                    hidden,
                                    None,
                                    nw,
                                    spec.in_proj_qkv.signs_in,
                                    eps=n_eps,
                                    padded_in=spec.in_proj_qkv.padded_in,
                                    subspace_dim=spec.in_proj_qkv.subspace_dim,
                                    weight_offset=n_off,
                                    normed_out=h_norm,
                                )
                            )
                        residual = hidden
                        qkv_lin = _forward_from_rotated_i8_with_bias(
                            spec.in_proj_qkv,
                            x_i8,
                            x_sc,
                            out_dtype=hidden.dtype,
                            x_bias=x_bias,
                        )
                        z_lin = spec.in_proj_z(h_norm)
                    else:
                        if pending_mlp_out is not None:
                            hidden = hidden + pending_mlp_out
                            pending_mlp_out = None
                        residual = hidden
                        h_norm = spec.input_layernorm(hidden)
                        if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                            qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                        else:
                            qkv_lin = spec.in_proj_qkv(h_norm)
                            z_lin = spec.in_proj_z(h_norm)
                    ab_proj_eager_fn = (
                        getattr(cuda_ext.get_cuda_ext(), "mate_cuda_gdn_ab_proj", None)
                        if (use_fusions and m <= 16 and int(spec.ab_weight.shape[0]) <= 256)
                        else None
                    )
                    if ab_proj_eager_fn is not None:
                        a_t, b_t = ab_proj_eager_fn(h_norm, spec.ab_weight, int(spec.num_v_heads))
                    else:
                        ab = F.linear(h_norm, spec.ab_weight)
                        a_t = ab[:, :, : spec.num_v_heads]
                        b_t = ab[:, :, spec.num_v_heads :]

                    # Build exact pre-tree causal conv1d history at start_pos (length K - 1).
                    ksz = spec.conv_kernel_size
                    base_conv = self._gdn_ckpt_conv_states[idx]
                    if tape_prefix > 0:
                        if tape_prefix >= ksz:
                            hist_conv = self._gdn_tape_qkv_raw[idx][:, tape_prefix - ksz : tape_prefix, :].transpose(1, 2)
                        else:
                            raw_pre = self._gdn_tape_qkv_raw[idx][:, :tape_prefix, :].transpose(1, 2)
                            hist_conv = torch.cat([base_conv[:, :, tape_prefix:], raw_pre], dim=-1)
                    else:
                        hist_conv = base_conv
                    hist_tail = hist_conv[:, :, 1:]

                    if ksz >= 2:
                        ring_pos_t = self._get_static_i32_scalar(ksz - 1)
                        if self.gdn_corrx0_enabled and tape_prefix > 0:
                            qkv_conv = gdn_conv1d_tree_corrx0_ref(
                                qkv_lin.contiguous(),
                                self._gdn_ckpt_conv_states[idx][:, :, 1:].contiguous(),
                                ring_pos_t,
                                spec.conv_weight,
                                bias=spec.conv_bias,
                                parent_idx=parent_idx_t if ancestor_mask is not None else None,
                                tape_raw=self._gdn_tape_qkv_raw[idx],
                                tape_len=int(tape_prefix),
                                dilation=1,
                                apply_silu=True,
                            )
                        else:
                            qkv_conv = conv1d_ring_verify_rollback(
                                qkv_lin.contiguous(),
                                hist_tail.contiguous(),
                                ring_pos_t,
                                spec.conv_weight,
                                bias=spec.conv_bias,
                                parent_idx_opt=parent_idx_t if ancestor_mask is not None else None,
                                dilation=1,
                                apply_silu=True,
                            )
                    else:
                        cv = qkv_lin.float() * spec.conv_weight.float().reshape(1, 1, -1)
                        if spec.conv_bias is not None:
                            cv = cv + spec.conv_bias.float().reshape(1, 1, -1)
                        qkv_conv = F.silu(cv).to(hidden.dtype)

                    # Read-only Single-Pass TreeWY GDN verification (checkpoint untouched).
                    state_ckpt = (
                        self._gdn_rec_states_fp8[idx]
                        if self.gdn_state_fp8
                        else self._gdn_rec_states[idx]
                    )
                    state_sc = self._gdn_rec_scales[idx] if self.gdn_state_fp8 else None
                    tqkv = self._gdn_tape_qkv[idx]
                    ta = self._gdn_tape_a[idx]
                    tb = self._gdn_tape_b[idx]

                    # TreeWY is ~1.75x faster than Bole for N<=32 on Blackwell (full S in regs);
                    # Bole unlocks wide-forest GDN verify for 32<N<=64 where TreeWY hits its SMEM cap.
                    use_bole = bool(m > 32)
                    if (
                        not use_bole
                        and use_fusions
                        and spec.output_gate_type == "silu"
                        and spec.out_is_trellis
                        and isinstance(spec.out_proj, _TRELLIS_LIKE)
                        and spec.head_k_dim == 128
                        and spec.head_v_dim == 128
                        and spec.out_proj.padded_in == spec.num_v_heads * 128
                        and spec.out_proj.subspace_dim in (64, 128)
                        and spec.out_proj.signs_in.dtype == torch.int8
                        and spec.out_proj.uses_dp4a_i8(hidden.dtype)
                    ):
                        gdn_i8, gdn_sc = gdn_tree_verify_fwht_i8(
                            qkv_conv.contiguous(),
                            z_lin.contiguous(),
                            a_t.contiguous(),
                            b_t.contiguous(),
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            state_ckpt,
                            state_sc,
                            tqkv,
                            ta,
                            tb,
                            tape_len_t,
                            parent_idx_t,
                            spec.out_proj.signs_in,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            spec.out_proj.subspace_dim,
                            norm_eps=spec.gdn_norm_eps,
                        )
                        attn_out = spec.out_proj.forward_from_rotated_i8(
                            gdn_i8, gdn_sc, out_dtype=hidden.dtype
                        )
                    elif use_bole:
                        gdn_out = gdn_bole_tree_verify(
                            qkv_conv.contiguous(),
                            z_lin.contiguous(),
                            a_t.contiguous(),
                            b_t.contiguous(),
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            state_ckpt,
                            parent_idx_t=parent_idx_t,
                            num_k_heads=spec.num_k_heads,
                            num_v_heads=spec.num_v_heads,
                            head_k_dim=spec.head_k_dim,
                            head_v_dim=spec.head_v_dim,
                            state_row_scale_opt=state_sc,
                            tape_qkv_opt=tqkv if tape_prefix > 0 else None,
                            tape_a_opt=ta if tape_prefix > 0 else None,
                            tape_b_opt=tb if tape_prefix > 0 else None,
                            tape_len_t_opt=tape_len_t if tape_prefix > 0 else None,
                            state_mode=self._gdn_state_mode,
                            norm_eps=spec.gdn_norm_eps,
                            pace_clip_alpha=self.pace_clip_alpha,
                            output_gate_type=spec.output_gate_type,
                        )
                        attn_out = spec.out_proj(gdn_out)
                    else:
                        gdn_out = gdn_treewy_verify(
                            qkv_conv.contiguous(),
                            z_lin.contiguous(),
                            a_t.contiguous(),
                            b_t.contiguous(),
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            state_ckpt,
                            parent_idx_t=parent_idx_t,
                            num_k_heads=spec.num_k_heads,
                            num_v_heads=spec.num_v_heads,
                            head_k_dim=spec.head_k_dim,
                            head_v_dim=spec.head_v_dim,
                            state_row_scale_opt=state_sc,
                            tape_qkv_opt=tqkv if tape_prefix > 0 else None,
                            tape_a_opt=ta if tape_prefix > 0 else None,
                            tape_b_opt=tb if tape_prefix > 0 else None,
                            tape_len_t_opt=tape_len_t if tape_prefix > 0 else None,
                            state_mode=self._gdn_state_mode,
                            norm_eps=spec.gdn_norm_eps,
                            pace_clip_alpha=self.pace_clip_alpha,
                            output_gate_type=spec.output_gate_type,
                        )
                        attn_out = spec.out_proj(gdn_out)

                    self._gdn_tape_qkv_raw[idx][:, tape_prefix : tape_prefix + m, :].copy_(qkv_lin)
                    self._gdn_tape_qkv[idx][:, tape_prefix : tape_prefix + m, :].copy_(qkv_conv)
                    self._gdn_tape_a[idx][:, tape_prefix : tape_prefix + m, :].copy_(a_t)
                    self._gdn_tape_b[idx][:, tape_prefix : tape_prefix + m, :].copy_(b_t)

                    if h_state is not None and spec.post_attn_hyper is not None:
                        h_state, h_mlp, _, _ = self._apply_hyper_res(
                            spec.post_attn_hyper,
                            h_state,
                            sublayer_out=attn_out,
                            norm_mod=spec.post_attention_layernorm,
                            norm_params=spec.post_attn_norm_params,
                        )
                        _, pending_hyper_sub = self._run_mlp(
                            spec, attn_out, residual, use_fusions=False, h_mlp_override=h_mlp
                        )
                        hidden = h_state.mean(dim=2)
                    else:
                        hidden, pend = self._run_mlp(spec, attn_out, residual, use_fusions=use_fusions)
                        if pend is not None:
                            if use_fusions and tap_set is None and h_state is None:
                                pending_mlp_out = pend
                            else:
                                hidden = hidden + pend
                        if h_state is not None:
                            if pend is not None:
                                h_state = h_state + (attn_out + pend).unsqueeze(2)
                            else:
                                h_state = hidden.unsqueeze(2).expand_as(h_state).contiguous()
                else:
                    if pending_mlp_out is not None:
                        hidden = hidden + pending_mlp_out
                        pending_mlp_out = None
                    slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                    y_q = y_k = y_v = y_mlp = None
                    if h_state is None or spec.pre_attn_hyper is None:
                        hidden, y_q, y_k, y_v, y_mlp = self._run_inkling_ctrl_step(
                            spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                        )
                    hidden, h_state, pending_hyper_sub = self._run_attn_range_layer(
                        spec,
                        slot_idx,
                        loop_iter,
                        hidden,
                        start_pos=s0,
                        pos_vec=pos_vec,
                        tree_mask=tree_mask_arg,
                        update_cache=True,
                        h_state=h_state,
                        pending_hyper_sub=pending_hyper_sub,
                        y_q=y_q,
                        y_k=y_k,
                        y_v=y_v,
                        y_mlp=y_mlp,
                        use_fusions=use_fusions,
                    )

                if self.loop_config is not None and self.loop_config.core_start <= spec.layer_idx < self.loop_config.core_end:
                    pass_mem[spec.layer_idx] = hidden
                if self._has_inkling_block_res:
                    block_count += 1
                    if self._inkling_block_size > 0 and (block_count % self._inkling_block_size) == 0:
                        completed_blocks.append(hidden)
                if tap_set is not None and sched_i in tap_set:
                    if pending_mlp_out is not None:
                        hidden = hidden + pending_mlp_out
                        pending_mlp_out = None
                    layer_taps.append(hidden.detach())

            if h_state is not None:
                if pending_hyper_sub is not None:
                    h_state = h_state + pending_hyper_sub.unsqueeze(2)
                    pending_hyper_sub = None
                hidden = h_state.mean(dim=2)

            if (
                use_fusions
                and isinstance(self._lm_head, _TRELLIS_LIKE)
                and self._final_norm_params is not None
                and self._lm_head.uses_dp4a_i8(hidden.dtype)
            ):
                nw, n_eps, n_off = self._final_norm_params
                lm_lin = self._lm_head
                normed_out = torch.empty_like(hidden) if capture_hidden else None
                lm_i8, lm_sc, lm_x_bias, pre_norm_res = _unpack_residual_rmsnorm_fwht_i8_result(
                    self._call_residual_rmsnorm_fwht_i8_dh(
                        pending_mlp_out if pending_mlp_out is not None else hidden,
                        hidden if pending_mlp_out is not None else None,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                        normed_out=normed_out,
                    )
                )
                if capture_hidden and normed_out is not None:
                    pre_h = pre_norm_res if (pending_mlp_out is not None and pre_norm_res is not None) else hidden
                    self._last_pre_norm_hidden_tap = pre_h.detach()
                    self._last_hidden_tap = normed_out.detach()
                    self._last_layer_taps = tuple(layer_taps) if layer_taps else (self._last_hidden_tap,)
                logits = _forward_from_rotated_i8_with_bias(
                    lm_lin, lm_i8, lm_sc, out_dtype=hidden.dtype, x_bias=lm_x_bias
                )
            else:
                if pending_mlp_out is not None:
                    hidden = hidden + pending_mlp_out
                    pending_mlp_out = None
                if capture_hidden:
                    self._last_pre_norm_hidden_tap = hidden.detach()
                hidden = self._norm(hidden)
                if capture_hidden:
                    self._last_hidden_tap = hidden.detach()
                    self._last_layer_taps = tuple(layer_taps) if layer_taps else (self._last_hidden_tap,)
                logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap_v = self._final_logit_softcapping
                logits = torch.tanh(logits / cap_v) * cap_v

        self._collecting_moe_telemetry = False
        if self._step_moe_layer_count > 0:
            self._last_verify_unique_experts = max(
                1, int(round(float(self._step_unique_experts_sum) / float(self._step_moe_layer_count)))
            )
        self._record_engram_tokens(ids_list, start_pos=s0)
        self._seq_len = s1
        if self._gdn_rec_states:
            self._gdn_tape_len = tape_prefix + m
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = s1
        for c in self._het_r4_caches:
            c.seq_len = min(s1, c.max_seq_len)
        return logits

    def forward_shallow_loop(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        n_loops: int = 1,
    ) -> torch.Tensor:
        """Read-only shallow-loop forward pass for CopyLoop screening on looped models."""
        ids = token_ids.to(device=self.device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        m = int(ids.shape[1])
        pos_vec = torch.arange(start_pos, start_pos + m, dtype=torch.long, device=self.device)
        max_loop = max(1, int(n_loops))
        with torch.no_grad():
            hidden = self._lookup_embed(ids)
            completed_blocks: list[torch.Tensor] = [hidden] if self._has_inkling_block_res else []
            block_count = 0
            pass_mem: dict[int, torch.Tensor] = {}
            for spec_idx, loop_iter in self._exec_schedule:
                if loop_iter >= max_loop:
                    continue
                spec = self._specs[spec_idx]
                if isinstance(spec, _AttnLayerSpec):
                    slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                    hidden, y_q, y_k, y_v, y_mlp = self._run_inkling_ctrl_step(
                        spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                    )
                    hidden, _, _ = self._run_attn_range_layer(
                        spec,
                        slot_idx,
                        loop_iter,
                        hidden,
                        start_pos=start_pos,
                        pos_vec=pos_vec,
                        tree_mask=None,
                        update_cache=False,
                        y_q=y_q,
                        y_k=y_k,
                        y_v=y_v,
                        y_mlp=y_mlp,
                    )
                    if self.loop_config is not None and self.loop_config.core_start <= spec.layer_idx < self.loop_config.core_end:
                        pass_mem[spec.layer_idx] = hidden
                    if self._has_inkling_block_res:
                        block_count += 1
                        if self._inkling_block_size > 0 and (block_count % self._inkling_block_size) == 0:
                            completed_blocks.append(hidden)
            hidden = self._norm(hidden)
            logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap_v = self._final_logit_softcapping
                logits = torch.tanh(logits / cap_v) * cap_v
        return logits

    def decode_one(self, token_ids: torch.Tensor | int, pos: int) -> torch.Tensor:
        """EngineStepBackend.decode_one: execute a single M=1 decode step and return [1, V] logits."""
        pos_i = int(pos)
        tok_id = int(token_ids.item()) if isinstance(token_ids, torch.Tensor) else int(token_ids)

        if self._gdn_tape_len > 0:
            self._fold_gdn_tape()
        self._ensure_gdn_conv_synced(pos_i)

        can_replay_m1 = bool(self.use_cuda_graph)
        has_large_hd = any(
            isinstance(sp, _AttnLayerSpec) and sp.head_dim >= 256 for sp in self._specs
        )
        want_short = (pos_i + 1 < 512) and (not has_large_hd)
        if can_replay_m1 and ((not self._graph_captured) or (self._graph_r4_short and not want_short)):
            self._capture_graph(r4_short=want_short)

        if can_replay_m1 and self._graph_captured and self._graph is not None and self._static_logits is not None:
            self._ensure_sparse_mla_blocks(pos_i + 1)
            self._stage_m1_static_engram(tok_id, pos_i)
            self._static_token_id.fill_(tok_id)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            if self._pinned_embed_weight is not None:
                self._stage_pinned_embed_m1(tok_id)
            self._graph.replay()
            logits = self._static_logits
        else:
            engram_handle = self._launch_engram_prefetch([tok_id], start_pos=pos_i)
            self._static_token_id.fill_(tok_id)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            if self._pinned_embed_weight is not None:
                self._stage_pinned_embed_m1(tok_id)
            with torch.no_grad():
                logits, _ = self._decode_step_m1_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
                    engram_handle=engram_handle,
                    start_pos_int=pos_i,
                )

        self._record_engram_tokens([tok_id], start_pos=pos_i)
        self._seq_len = pos_i + 1
        self._gdn_ckpt_seq_len = self._seq_len
        self._gdn_conv_seq_len = self._seq_len
        if self._gdn_rec_states:
            self._gdn_ckpt_dirty_from_m1 = True
        self._gdn_conv_dirty_from_ckpt = False
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = self._seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(self._seq_len, c.max_seq_len)
        self._sync_sparse_mla_host_seq_len(self._seq_len, seq_id=0)
        assert logits is not None
        return logits

    def decode_one_greedy(self, token_ids: torch.Tensor | int, pos: int) -> int:
        """Execute a single M=1 greedy step using CUDA Graph or Screened LM-Head argmax when available."""
        pos_i = int(pos)
        tok_id = int(token_ids.item()) if isinstance(token_ids, torch.Tensor) else int(token_ids)
        if self._gdn_tape_len > 0:
            self._fold_gdn_tape()
        self._ensure_gdn_conv_synced(pos_i)

        can_graph_host = bool(self._pinned_embed_weight is None)
        has_large_hd = any(
            isinstance(sp, _AttnLayerSpec) and sp.head_dim >= 256 for sp in self._specs
        )
        want_short = (pos_i + 1 < 512) and (not has_large_hd)
        if can_graph_host and self.use_cuda_graph:
            if self._can_use_fused_greedy_argmax():
                if (not self._greedy_graph_captured) or (
                    self._greedy_graph_r4_short and not want_short
                ):
                    self._capture_greedy_graph(r4_short=want_short)
            elif (not self._graph_captured) or (self._graph_r4_short and not want_short):
                self._capture_graph(r4_short=want_short)

        use_greedy_replay = bool(
            can_graph_host
            and self._greedy_graph_captured
            and self._greedy_graph is not None
            and self._greedy_next_token is not None
        )
        use_std_replay = bool(
            (not use_greedy_replay)
            and can_graph_host
            and self.use_cuda_graph
            and self._graph_captured
            and self._graph is not None
            and self._static_next_token is not None
        )

        if use_greedy_replay or use_std_replay:
            self._ensure_sparse_mla_blocks(pos_i + 1)
            self._stage_m1_static_engram(tok_id, pos_i)
            self._static_token_id.fill_(tok_id)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            if use_greedy_replay:
                assert self._greedy_graph is not None and self._greedy_next_token is not None
                self._greedy_graph.replay()
                nxt = self._greedy_next_token
            else:
                assert self._graph is not None and self._static_next_token is not None
                self._graph.replay()
                nxt = self._static_next_token
        else:
            engram_handle = self._launch_engram_prefetch([tok_id], start_pos=pos_i)
            self._static_token_id.fill_(tok_id)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            if self._pinned_embed_weight is not None:
                self._stage_pinned_embed_m1(tok_id)
            with torch.no_grad():
                _, nxt = self._decode_step_m1_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
                    greedy_argmax_only=True,
                    engram_handle=engram_handle,
                    start_pos_int=pos_i,
                )

        self._record_engram_tokens([tok_id], start_pos=pos_i)
        self._seq_len = pos_i + 1
        self._gdn_ckpt_seq_len = self._seq_len
        self._gdn_conv_seq_len = self._seq_len
        if self._gdn_rec_states:
            self._gdn_ckpt_dirty_from_m1 = True
        self._gdn_conv_dirty_from_ckpt = False
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = self._seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(self._seq_len, c.max_seq_len)
        self._sync_sparse_mla_host_seq_len(self._seq_len, seq_id=0)
        return int(nxt.item())

    def decode_greedy_steps(
        self,
        first_token_id: torch.Tensor | int,
        n_steps: int,
        pos: int | None = None,
    ) -> list[int]:
        """Run multi-step greedy decode with zero per-token H2D/D2H sync when CUDA Graphs are active."""
        steps_req = int(n_steps)
        if steps_req <= 0:
            return []
        start_pos = self._seq_len if pos is None else int(pos)
        steps = min(steps_req, max(0, self.max_seq_len - start_pos))
        if steps <= 0:
            return []
        tok_id = (
            int(first_token_id.item())
            if isinstance(first_token_id, torch.Tensor)
            else int(first_token_id)
        )
        if self._gdn_tape_len > 0:
            self._fold_gdn_tape()
        self._ensure_gdn_conv_synced(start_pos)

        can_graph_host = bool(self._pinned_embed_weight is None)
        has_large_hd = any(
            isinstance(sp, _AttnLayerSpec) and sp.head_dim >= 256 for sp in self._specs
        )
        want_short = (start_pos + steps < 512) and (not has_large_hd)
        if can_graph_host and self.use_cuda_graph:
            if self._can_use_fused_greedy_argmax():
                if (not self._greedy_graph_captured) or (
                    self._greedy_graph_r4_short and not want_short
                ):
                    self._capture_greedy_graph(r4_short=want_short)
            elif (not self._graph_captured) or (self._graph_r4_short and not want_short):
                self._capture_graph(r4_short=want_short)

        active_graph: Any = None
        active_next_tok: torch.Tensor | None = None
        active_has_advance = False
        if (
            can_graph_host
            and self._greedy_graph_captured
            and self._greedy_graph is not None
            and self._greedy_next_token is not None
        ):
            active_graph = self._greedy_graph
            active_next_tok = self._greedy_next_token
            active_has_advance = self._greedy_has_step_advance
        elif (
            can_graph_host
            and self._graph_captured
            and self._graph is not None
            and self._static_next_token is not None
        ):
            active_graph = self._graph
            active_next_tok = self._static_next_token
            active_has_advance = self._graph_has_step_advance

        if active_graph is not None and active_next_tok is not None:
            self._ensure_sparse_mla_blocks(start_pos + steps)
            if self._engram_engine is not None:
                out_tokens_eng: list[int] = []
                cur_tok_e = tok_id
                for step in range(steps):
                    cur_pos = start_pos + step
                    self._stage_m1_static_engram(cur_tok_e, cur_pos)
                    self._static_token_id.fill_(cur_tok_e)
                    self._static_pos.fill_(cur_pos)
                    self._static_seq_len.fill_(cur_pos + 1)
                    active_graph.replay()
                    nxt_tok_e = int(active_next_tok.item())
                    self._record_engram_tokens([cur_tok_e], start_pos=cur_pos)
                    out_tokens_eng.append(nxt_tok_e)
                    cur_tok_e = nxt_tok_e
                self._seq_len = start_pos + steps
                self._gdn_ckpt_seq_len = self._seq_len
                self._gdn_conv_seq_len = self._seq_len
                if self._gdn_rec_states:
                    self._gdn_ckpt_dirty_from_m1 = True
                self._gdn_conv_dirty_from_ckpt = False
                if self._uniform_kv is not None:
                    self._uniform_kv.seq_len = self._seq_len
                for c in self._het_r4_caches:
                    c.seq_len = min(self._seq_len, c.max_seq_len)
                self._sync_sparse_mla_host_seq_len(self._seq_len, seq_id=0)
                return out_tokens_eng

            out_dev = torch.empty((steps,), dtype=torch.long, device=self.device)
            self._static_token_id.fill_(tok_id)
            self._static_pos.fill_(start_pos)
            self._static_seq_len.fill_(start_pos + 1)
            for step in range(steps):
                if step > 0 and not active_has_advance:
                    self._static_token_id.copy_(active_next_tok.view(1, 1), non_blocking=True)
                    self._static_pos.fill_(start_pos + step)
                    self._static_seq_len.fill_(start_pos + step + 1)
                active_graph.replay()
                out_dev[step].copy_(active_next_tok.reshape(()))
            self._seq_len = start_pos + steps
            self._gdn_ckpt_seq_len = self._seq_len
            self._gdn_conv_seq_len = self._seq_len
            if self._gdn_rec_states:
                self._gdn_ckpt_dirty_from_m1 = True
            self._gdn_conv_dirty_from_ckpt = False
            if self._uniform_kv is not None:
                self._uniform_kv.seq_len = self._seq_len
            for c in self._het_r4_caches:
                c.seq_len = min(self._seq_len, c.max_seq_len)
            self._sync_sparse_mla_host_seq_len(self._seq_len, seq_id=0)
            return [int(t) for t in out_dev.detach().cpu().tolist()]

        out_tokens: list[int] = []
        cur_tok = tok_id
        for step in range(steps):
            cur_tok = self.decode_one_greedy(cur_tok, start_pos + step)
            out_tokens.append(cur_tok)
        return out_tokens

    def _decode_step_multi_body(
        self,
        token_ids_2d: torch.Tensor,
        pos_vec: torch.Tensor,
        seq_len_vec: torch.Tensor,
        capture_hidden: bool = False,
        tap_set: set[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None]:
        """Graph-safe multi-token chain forward pass (M in {1, 2, 4, 6, 8}) for single-stream CUDA Graphs."""
        m = int(token_ids_2d.shape[1])
        hidden = self._lookup_embed(token_ids_2d)
        h_state: torch.Tensor | None = (
            hidden.unsqueeze(2)
            .expand(1, m, self._hyper_num_branches, hidden.shape[-1])
            .contiguous()
            if self._hyper_num_branches > 1
            else None
        )
        pending_hyper_sub: torch.Tensor | None = None
        completed_blocks: list[torch.Tensor] = [hidden] if self._has_inkling_block_res else []
        block_count = 0
        pass_mem: dict[int, torch.Tensor] = {}
        layer_taps: list[torch.Tensor] = []

        for sched_i, (spec_idx, loop_iter) in enumerate(self._exec_schedule):
            spec = self._specs[spec_idx]
            if not isinstance(spec, _AttnLayerSpec):
                raise RuntimeError("_decode_step_multi_body supports attention/looped models only")
            slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
            y_q = y_k = y_v = y_mlp = None
            h_norm: torch.Tensor | None = None
            if h_state is not None and spec.pre_attn_hyper is not None:
                h_state, h_norm, _, _ = self._apply_hyper_res(
                    spec.pre_attn_hyper,
                    h_state,
                    sublayer_out=pending_hyper_sub,
                    norm_mod=spec.input_layernorm,
                    norm_params=spec.in_norm_params,
                )
                pending_hyper_sub = None
                residual = h_state.mean(dim=2)
                hidden = residual
            else:
                hidden, y_q, y_k, y_v, y_mlp = self._run_inkling_ctrl_step(
                    spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                )
                if spec.sconv is not None:
                    hidden = self._apply_sconv(spec, loop_iter, hidden, update_state=True)
                residual = hidden
                if y_q is None:
                    h_norm = spec.input_layernorm(hidden)

            q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_aux = self._run_inkling_in_proj(
                spec, h_norm, y_q, y_k, y_v
            )

            attn_gate_bhsd: torch.Tensor | None = None
            if spec.has_attn_gate:
                q_lin, ag_4d = torch.chunk(
                    q_lin.reshape(1, m, spec.num_heads, spec.head_dim * 2), 2, dim=-1
                )
                attn_gate_bhsd = ag_4d.transpose(1, 2)
            else:
                q_lin = q_lin.reshape(1, m, spec.num_heads, spec.head_dim)
                if attn_gate_lin is not None:
                    attn_gate_bhsd = attn_gate_lin.reshape(
                        1, m, spec.num_heads, spec.head_dim
                    ).transpose(1, 2)
                elif spec.attn_gate_proj is not None:
                    attn_gate_bhsd = (
                        spec.attn_gate_proj(h_aux)
                        .reshape(1, m, spec.num_heads, spec.head_dim)
                        .transpose(1, 2)
                    )
            k_raw = k_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
            v_raw = k_raw if v_lin is None else v_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)

            q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
            k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
            if spec.is_inkling_attn:
                v = v_raw
            elif spec.v_norm_eps is not None:
                v = F.rms_norm(v_raw, (spec.head_dim,), None, spec.v_norm_eps)
            else:
                v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            if spec.is_inkling_attn:
                k = self._run_inkling_dyn_conv4(
                    spec, loop_iter, h_aux, k, is_v=False, start_pos=None, update_cache=True
                )
                v = self._run_inkling_dyn_conv4(
                    spec, loop_iter, h_aux, v, is_v=True, start_pos=None, update_cache=True
                )
                if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                    cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)
                if q_rel_lin is not None:
                    q_rel = q_rel_lin.reshape(1, m, spec.num_heads, -1).transpose(1, 2)
                elif spec.q_rel_proj is not None:
                    q_rel = spec.q_rel_proj(h_aux).reshape(1, m, spec.num_heads, -1).transpose(1, 2)
                else:
                    q_rel = None
                outs_m: list[torch.Tensor] = []
                for t_i in range(m):
                    pt = pos_vec[t_i : t_i + 1]
                    st = seq_len_vec[t_i : t_i + 1]
                    o_t = self._run_inkling_attend(
                        spec,
                        slot_idx,
                        q[:, :, t_i : t_i + 1, :],
                        k[:, :, t_i : t_i + 1, :],
                        v[:, :, t_i : t_i + 1, :],
                        q_rel[:, :, t_i : t_i + 1, :] if q_rel is not None else None,
                        attn_gate_bhsd[:, :, t_i : t_i + 1, :] if attn_gate_bhsd is not None else None,
                        start_pos=None,
                        pos_vec=pt,
                        seq_len_t=st,
                        tree_mask=None,
                        update_cache=True,
                    )
                    outs_m.append(o_t)
                attn_out = torch.cat(outs_m, dim=2)
                o_out = spec.o_proj(attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim))
            else:
                if not spec.no_rope and spec.cos_cache is not None and spec.sin_cache is not None:
                    cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)
                if self._uniform_kv is not None:
                    self._uniform_kv.write_m_graph(slot_idx, k, v, pos_vec)
                    attn_out = self._uniform_kv.attend_m_graph(
                        slot_idx, q, pos_vec, seq_len_t=seq_len_vec[-1:], scaling=spec.scaling
                    )
                elif spec.het_r4_cache is not None:
                    w_pos = (
                        (pos_vec % spec.het_r4_cache.max_seq_len)
                        if spec.sliding_window is not None
                        else pos_vec
                    )
                    spec.het_r4_cache.write_m_graph(spec.het_r4_slot, k, v, w_pos)
                    attn_out = spec.het_r4_cache.attend_m_graph(
                        spec.het_r4_slot, q, pos_vec, seq_len_t=seq_len_vec[-1:], scaling=spec.scaling
                    )
                else:
                    k_buf = self._het_k_bufs[slot_idx]
                    v_buf = self._het_v_bufs[slot_idx]
                    cap = self._het_caps[slot_idx]
                    s_pos = (pos_vec % cap) if spec.sliding_window is not None else pos_vec
                    idx_exp = s_pos.view(1, 1, m, 1).expand(1, spec.num_kv_heads, m, spec.head_dim)
                    k_buf.scatter_(2, idx_exp, k)
                    v_buf.scatter_(2, idx_exp, v)
                    arange_c = self._het_aranges[slot_idx]
                    mask = (arange_c.unsqueeze(0) <= pos_vec.unsqueeze(1)).view(1, 1, m, cap)
                    gqa = spec.num_heads // spec.num_kv_heads
                    attn_out = F.scaled_dot_product_attention(
                        q, k_buf, v_buf, attn_mask=mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                    )
                attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                if attn_gate_bhsd is not None:
                    attn_flat = attn_flat * torch.sigmoid(
                        attn_gate_bhsd.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                    )
                o_out = spec.o_proj(attn_flat)

            if h_state is not None and spec.post_attn_hyper is not None:
                h_state, h_mlp, _, _ = self._apply_hyper_res(
                    spec.post_attn_hyper,
                    h_state,
                    sublayer_out=o_out,
                    norm_mod=spec.post_attention_layernorm,
                    norm_params=spec.post_attn_norm_params,
                )
                _, pending_hyper_sub = self._run_mlp(
                    spec, o_out, residual, use_fusions=False, h_mlp_override=h_mlp
                )
                hidden = h_state.mean(dim=2)
            elif y_mlp is not None:
                res2 = residual + o_out
                h_mlp_in = spec.post_attention_layernorm(y_mlp + o_out)
                _, mlp_out = self._run_mlp(
                    spec, o_out, res2, use_fusions=False, h_mlp_override=h_mlp_in
                )
                hidden = (res2 + mlp_out) if mlp_out is not None else res2
            else:
                hidden, pend = self._run_mlp(spec, o_out, residual, use_fusions=False)
                if pend is not None:
                    hidden = hidden + pend

            if self.loop_config is not None and self.loop_config.core_start <= spec.layer_idx < self.loop_config.core_end:
                pass_mem[spec.layer_idx] = hidden
            if self._has_inkling_block_res:
                block_count += 1
                if self._inkling_block_size > 0 and (block_count % self._inkling_block_size) == 0:
                    completed_blocks.append(hidden)
            if tap_set is not None and sched_i in tap_set:
                layer_taps.append(hidden.clone())

        if h_state is not None:
            if pending_hyper_sub is not None:
                h_state = h_state + pending_hyper_sub.unsqueeze(2)
            hidden = h_state.mean(dim=2)

        pre_norm_tap: torch.Tensor | None = hidden if capture_hidden else None
        hidden = self._norm(hidden)
        final_hidden_tap: torch.Tensor | None = hidden if capture_hidden else None
        logits = self._lm_head(hidden)
        if self._final_logit_softcapping is not None:
            cap_v = self._final_logit_softcapping
            logits = torch.tanh(logits / cap_v) * cap_v
        if capture_hidden:
            return logits, final_hidden_tap, tuple(layer_taps), pre_norm_tap
        return logits

    def _capture_graph(self, r4_short: bool | None = None) -> None:
        if not self.use_cuda_graph:
            return
        cap_pos = min(max(int(self._seq_len), 0), self.max_seq_len - 1)
        cap_seq = min(max(int(self._seq_len) + 1, 1), self.max_seq_len)
        use_r4_short = (cap_seq < 512) if r4_short is None else bool(r4_short)
        if self._graph_captured and self._graph_r4_short == use_r4_short:
            return
        self._ensure_sparse_mla_blocks(cap_seq)
        saved = self._save_mutable_states(cap_pos=cap_pos)
        r4_hint = 511 if use_r4_short else self.max_seq_len
        use_pinned = self._pinned_embed_weight is not None and self._static_embed_buf is not None
        use_static_engram = bool(self._m1_static_engram)
        use_step_advance = bool(
            self.device.type == "cuda"
            and cuda_ext.is_available()
            and not use_pinned
            and not use_static_engram
        )

        self._static_token_id.fill_(1)
        self._static_pos.fill_(cap_pos)
        self._static_seq_len.fill_(cap_seq)
        if use_pinned:
            self._stage_pinned_embed_m1(1)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                with torch.no_grad():
                    self._static_token_id.fill_(1)
                    self._static_pos.fill_(cap_pos)
                    self._static_seq_len.fill_(cap_seq)
                    _, nxt_w = self._decode_step_m1_body(
                        self._static_token_id,
                        self._static_pos,
                        self._static_seq_len,
                        hidden_override=self._static_embed_buf if use_pinned else None,
                        r4_seq_len_hint=r4_hint,
                        use_static_engram=use_static_engram,
                    )
                    if use_step_advance:
                        cuda_ext.step_advance(
                            self._static_token_id,
                            nxt_w,
                            self._static_pos,
                            self._static_seq_len,
                            self.max_seq_len,
                        )
        torch.cuda.current_stream(self.device).wait_stream(s)

        self._static_token_id.fill_(1)
        self._static_pos.fill_(cap_pos)
        self._static_seq_len.fill_(cap_seq)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                self._static_logits, self._static_next_token = self._decode_step_m1_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    hidden_override=self._static_embed_buf if use_pinned else None,
                    r4_seq_len_hint=r4_hint,
                    use_static_engram=use_static_engram,
                )
                if use_step_advance:
                    cuda_ext.step_advance(
                        self._static_token_id,
                        self._static_next_token,
                        self._static_pos,
                        self._static_seq_len,
                        self.max_seq_len,
                    )
        torch.cuda.synchronize(self.device)
        self._graph = g
        self._graph_captured = True
        self._graph_has_step_advance = use_step_advance
        self._graph_r4_short = use_r4_short
        self._restore_mutable_states(saved)

    def _capture_greedy_graph(self, r4_short: bool | None = None) -> None:
        if not self.use_cuda_graph:
            return
        cap_pos = min(max(int(self._seq_len), 0), self.max_seq_len - 1)
        cap_seq = min(max(int(self._seq_len) + 1, 1), self.max_seq_len)
        use_r4_short = (cap_seq < 512) if r4_short is None else bool(r4_short)
        if self._greedy_graph_captured and self._greedy_graph_r4_short == use_r4_short:
            return
        self._ensure_sparse_mla_blocks(cap_seq)
        saved = self._save_mutable_states(cap_pos=cap_pos)
        r4_hint = 511 if use_r4_short else self.max_seq_len
        next_out = torch.zeros((1,), dtype=torch.long, device=self.device)
        use_static_engram = bool(self._m1_static_engram)
        adv_tok = None if use_static_engram else self._static_token_id
        adv_pos = None if use_static_engram else self._static_pos
        adv_seq = None if use_static_engram else self._static_seq_len

        self._static_token_id.fill_(1)
        self._static_pos.fill_(cap_pos)
        self._static_seq_len.fill_(cap_seq)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                with torch.no_grad():
                    self._static_token_id.fill_(1)
                    self._static_pos.fill_(cap_pos)
                    self._static_seq_len.fill_(cap_seq)
                    self._decode_step_m1_body(
                        self._static_token_id,
                        self._static_pos,
                        self._static_seq_len,
                        greedy_argmax_only=True,
                        advance_token_id=adv_tok,
                        advance_pos=adv_pos,
                        advance_seq_len=adv_seq,
                        next_token_out=next_out,
                        r4_seq_len_hint=r4_hint,
                        use_static_engram=use_static_engram,
                    )
        torch.cuda.current_stream(self.device).wait_stream(s)

        self._static_token_id.fill_(1)
        self._static_pos.fill_(cap_pos)
        self._static_seq_len.fill_(cap_seq)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                _, self._greedy_next_token = self._decode_step_m1_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    greedy_argmax_only=True,
                    advance_token_id=adv_tok,
                    advance_pos=adv_pos,
                    advance_seq_len=adv_seq,
                    next_token_out=next_out,
                    r4_seq_len_hint=r4_hint,
                    use_static_engram=use_static_engram,
                )
        torch.cuda.synchronize(self.device)
        self._greedy_graph = g
        self._greedy_graph_captured = True
        self._greedy_has_step_advance = not use_static_engram
        self._greedy_graph_r4_short = use_r4_short
        self._restore_mutable_states(saved)

    def _get_static_i32_scalar(self, val: int) -> torch.Tensor:
        t = self._static_i32_scalars.get(val)
        if t is None or t.device != self.device:
            t = torch.tensor([int(val)], dtype=torch.int32, device=self.device)
            self._static_i32_scalars[val] = t
        return t

    def _can_capture_gdn_verify_graph(self) -> bool:
        if not (self.use_cuda_graph and self._use_cuda_fusions and bool(self._gdn_rec_states)):
            return False
        cached = getattr(self, "_gdn_verify_graph_arch_ok", None)
        if cached is not None:
            return bool(cached)
        ok = bool(
            self._engram_engine is None
            and self._pinned_embed_weight is None
            and not self._has_mla_or_sparse_qsa
            and self._hyper_num_branches == 1
            and not self._has_inkling_block_res
            and self.loop_config is None
        )
        if ok:
            for spec in self._specs:
                if isinstance(spec, _GDNLayerSpec):
                    if spec.conv_kernel_size < 2:
                        ok = False
                        break
                else:
                    if (
                        spec.is_inkling_attn
                        or spec.is_mla
                        or spec.is_sparse_qsa
                        or spec.d_rel is not None
                        or spec.sliding_window is not None
                        or spec.sconv is not None
                    ):
                        ok = False
                        break
                    kv_cache = self._uniform_kv if self._uniform_kv is not None else spec.het_r4_cache
                    if not (isinstance(kv_cache, StaticR4KVCache) and spec.head_dim == kv_cache.padded_dim):
                        ok = False
                        break
        self._gdn_verify_graph_arch_ok = ok
        return ok

    @staticmethod
    def _cuda_fn_supports_arg(fn: Any, arg_name: str) -> bool:
        if fn is None:
            return False
        doc = getattr(fn, "__doc__", None)
        if isinstance(doc, str) and arg_name in doc:
            return True
        try:
            import inspect

            sig = inspect.signature(fn)
            return arg_name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    def _verify_m_gdn_graph_body(
        self,
        token_ids_2d: torch.Tensor,
        start_pos_t: torch.Tensor,
        pos_vec: torch.Tensor,
        tree_mask_bits: torch.Tensor,
        parent_idx_t: torch.Tensor,
        tape_len_t: torch.Tensor,
        tape_write_idx: torch.Tensor,
        r4_hint: int,
        capture_hidden: bool = False,
        tap_set: set[int] | None = None,
        greedy_argmax_out: torch.Tensor | None = None,
        two_level_scratch: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None]:
        """Graph-safe fused GDN + MultiQ R4KV chain/tree verify pass for M in {2, 4, 6, 8, 16}."""
        m = int(token_ids_2d.shape[1])
        hidden = self._lookup_embed(token_ids_2d)
        pending_mlp_out: torch.Tensor | None = None
        pending_mlp_dh: tuple[torch.Tensor, int] | None = None
        layer_taps: list[torch.Tensor] = []
        ext = (
            cuda_ext.get_cuda_ext()
            if (self.device.type == "cuda" and cuda_ext.is_available())
            else None
        )
        corrx0_fn = (
            getattr(ext, "mate_cuda_conv1d_ring_verify_rollback", None)
            if (ext is not None and self.gdn_corrx0_enabled)
            else None
        )
        gdn_verify_i8_fn = (
            getattr(ext, "mate_cuda_gdn_tree_verify_fwht_i8", None)
            if ext is not None
            else None
        )
        ab_proj_fn = (
            getattr(ext, "mate_cuda_gdn_ab_proj", None)
            if ext is not None
            else None
        )
        res_rmsnorm_fn = (
            getattr(ext, "mate_cuda_residual_rmsnorm", None)
            if ext is not None
            else None
        )
        can_fuse_conv_tape = self._cuda_fn_supports_arg(corrx0_fn, "append_tape_raw")
        can_fuse_ab_tape = self._cuda_fn_supports_arg(gdn_verify_i8_fn, "append_tape_ab")

        def _flush_pending_mlp(h: torch.Tensor) -> torch.Tensor:
            nonlocal pending_mlp_out, pending_mlp_dh
            if pending_mlp_out is not None:
                if pending_mlp_dh is not None:
                    pending_mlp_out = _finish_dh_tensor(
                        pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                    )
                    pending_mlp_dh = None
                h = h + pending_mlp_out
                pending_mlp_out = None
            return h

        for sched_i, (spec_idx, loop_iter) in enumerate(self._exec_schedule):
            spec = self._specs[spec_idx]
            if isinstance(spec, _GDNLayerSpec):
                idx = spec.layer_idx
                if (
                    spec.qkvz_fused is not None
                    and spec.qkvz_fused.shared_signs
                    and spec.in_norm_params is not None
                    and spec.qkvz_fused.uses_dp4a_i8(hidden.dtype)
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    h_norm = torch.empty_like(hidden)
                    if pending_mlp_out is not None:
                        x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                pending_mlp_out,
                                hidden,
                                nw,
                                spec.qkvz_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkvz_fused.padded_in,
                                subspace_dim=spec.qkvz_fused.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                                dh_info=pending_mlp_dh,
                            )
                        )
                        assert hidden_new is not None
                        hidden = hidden_new
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                hidden,
                                None,
                                nw,
                                spec.qkvz_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkvz_fused.padded_in,
                                subspace_dim=spec.qkvz_fused.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                            )
                        )
                    residual = hidden
                    qkv_lin, z_lin = _forward_from_rotated_i8_with_bias(
                        spec.qkvz_fused,
                        x_i8,
                        x_sc,
                        out_dtype=hidden.dtype,
                        x_bias=x_bias,
                    )
                elif (
                    spec.in_norm_params is not None
                    and isinstance(spec.in_proj_qkv, _TRELLIS_LIKE)
                    and not bool(getattr(spec.in_proj_qkv, "input_already_rotated", False))
                    and spec.in_proj_qkv.uses_dp4a_i8(hidden.dtype)
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    h_norm = torch.empty_like(hidden)
                    if pending_mlp_out is not None:
                        x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                pending_mlp_out,
                                hidden,
                                nw,
                                spec.in_proj_qkv.signs_in,
                                eps=n_eps,
                                padded_in=spec.in_proj_qkv.padded_in,
                                subspace_dim=spec.in_proj_qkv.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                                dh_info=pending_mlp_dh,
                            )
                        )
                        assert hidden_new is not None
                        hidden = hidden_new
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                hidden,
                                None,
                                nw,
                                spec.in_proj_qkv.signs_in,
                                eps=n_eps,
                                padded_in=spec.in_proj_qkv.padded_in,
                                subspace_dim=spec.in_proj_qkv.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm,
                            )
                        )
                    residual = hidden
                    qkv_lin = _forward_from_rotated_i8_with_bias(
                        spec.in_proj_qkv,
                        x_i8,
                        x_sc,
                        out_dtype=hidden.dtype,
                        x_bias=x_bias,
                    )
                    z_lin = spec.in_proj_z(h_norm)
                else:
                    hidden = _flush_pending_mlp(hidden)
                    residual = hidden
                    h_norm = spec.input_layernorm(hidden)
                    if spec.qkvz_fused is not None and spec.qkvz_fused.shared_signs:
                        qkv_lin, z_lin = spec.qkvz_fused(h_norm)
                    else:
                        qkv_lin = spec.in_proj_qkv(h_norm)
                        z_lin = spec.in_proj_z(h_norm)

                if ab_proj_fn is not None and m <= 16 and int(spec.ab_weight.shape[0]) <= 256:
                    a_t, b_t = ab_proj_fn(h_norm, spec.ab_weight, int(spec.num_v_heads))
                else:
                    ab = F.linear(h_norm, spec.ab_weight)
                    a_t = ab[:, :, : spec.num_v_heads]
                    b_t = ab[:, :, spec.num_v_heads :]

                ring_pos_arg = (
                    start_pos_t
                    if self._spec_uses_fused_conv_gdn(spec)
                    else self._get_static_i32_scalar(spec.conv_kernel_size)
                )
                conv_tape_written = False
                ab_tape_written = False
                if self.gdn_corrx0_enabled and self.device.type == "cuda" and cuda_ext.is_available():
                    if (
                        corrx0_fn is not None
                        and can_fuse_conv_tape
                        and self._gdn_tape_qkv_raw[idx].is_contiguous()
                        and self._gdn_tape_qkv[idx].is_contiguous()
                    ):
                        qkv_conv = corrx0_fn(
                            qkv_lin,
                            self._gdn_ckpt_conv_states[idx],
                            self._get_static_i32_scalar(spec.conv_kernel_size),
                            spec.conv_weight,
                            spec.conv_bias,
                            parent_idx_t,
                            None,
                            None,
                            1,
                            True,
                            self._gdn_tape_qkv_raw[idx],
                            tape_len_t,
                            self._gdn_tape_qkv[idx],
                            True,
                        )
                        conv_tape_written = True
                    elif corrx0_fn is not None:
                        qkv_conv = corrx0_fn(
                            qkv_lin,
                            self._gdn_ckpt_conv_states[idx],
                            self._get_static_i32_scalar(spec.conv_kernel_size),
                            spec.conv_weight,
                            spec.conv_bias,
                            parent_idx_t,
                            None,
                            None,
                            1,
                            True,
                            self._gdn_tape_qkv_raw[idx],
                            tape_len_t,
                        )
                    else:
                        qkv_conv = conv1d_ring_verify_rollback(
                            qkv_lin,
                            self._gdn_conv_states[idx],
                            ring_pos_arg,
                            spec.conv_weight,
                            bias=spec.conv_bias,
                            parent_idx_opt=parent_idx_t,
                            dilation=1,
                            apply_silu=True,
                        )
                elif self.gdn_corrx0_enabled:
                    qkv_conv = gdn_conv1d_tree_corrx0_ref(
                        qkv_lin.contiguous(),
                        self._gdn_ckpt_conv_states[idx],
                        self._get_static_i32_scalar(spec.conv_kernel_size),
                        spec.conv_weight,
                        bias=spec.conv_bias,
                        parent_idx=parent_idx_t,
                        tape_raw=self._gdn_tape_qkv_raw[idx],
                        tape_len=tape_len_t,
                        dilation=1,
                        apply_silu=True,
                    )
                else:
                    qkv_conv = conv1d_ring_verify_rollback(
                        qkv_lin,
                        self._gdn_conv_states[idx],
                        ring_pos_arg,
                        spec.conv_weight,
                        bias=spec.conv_bias,
                        parent_idx_opt=parent_idx_t,
                        dilation=1,
                        apply_silu=True,
                    )

                state_ckpt = (
                    self._gdn_rec_states_fp8[idx]
                    if self.gdn_state_fp8
                    else self._gdn_rec_states[idx]
                )
                state_sc = self._gdn_rec_scales[idx] if self.gdn_state_fp8 else None
                tqkv = self._gdn_tape_qkv[idx]
                ta = self._gdn_tape_a[idx]
                tb = self._gdn_tape_b[idx]

                attn_out_dh: tuple[torch.Tensor, int] | None = None
                if (
                    spec.output_gate_type == "silu"
                    and spec.out_is_trellis
                    and isinstance(spec.out_proj, _TRELLIS_LIKE)
                    and spec.head_k_dim == 128
                    and spec.head_v_dim == 128
                    and spec.out_proj.padded_in == spec.num_v_heads * 128
                    and spec.out_proj.subspace_dim in (64, 128)
                    and spec.out_proj.signs_in.dtype == torch.int8
                    and spec.out_proj.uses_dp4a_i8(hidden.dtype)
                ):
                    if (
                        can_fuse_ab_tape
                        and gdn_verify_i8_fn is not None
                        and ta.is_contiguous()
                        and tb.is_contiguous()
                    ):
                        gdn_i8, gdn_sc = gdn_verify_i8_fn(
                            qkv_conv,
                            z_lin,
                            a_t,
                            b_t,
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            state_ckpt,
                            state_sc,
                            tqkv,
                            ta,
                            tb,
                            tape_len_t,
                            parent_idx_t,
                            spec.out_proj.signs_in,
                            int(spec.num_k_heads),
                            int(spec.num_v_heads),
                            int(spec.out_proj.subspace_dim),
                            float(spec.gdn_norm_eps),
                            True,
                        )
                        ab_tape_written = True
                    else:
                        gdn_i8, gdn_sc = gdn_tree_verify_fwht_i8(
                            qkv_conv,
                            z_lin,
                            a_t,
                            b_t,
                            spec.A_log,
                            spec.dt_bias,
                            spec.gdn_norm_weight,
                            state_ckpt,
                            state_sc,
                            tqkv,
                            ta,
                            tb,
                            tape_len_t,
                            parent_idx_t,
                            spec.out_proj.signs_in,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            spec.out_proj.subspace_dim,
                            norm_eps=spec.gdn_norm_eps,
                        )
                    if (
                        _can_defer_dh_linear(spec.out_proj)
                        and self._can_consume_post_attn_dh(spec, True, hidden.dtype)
                    ):
                        assert isinstance(spec.out_proj, DoubleHadamardTrellisLinear)
                        attn_out = spec.out_proj.inner.forward_from_rotated_i8(
                            gdn_i8, gdn_sc, out_dtype=hidden.dtype
                        )
                        attn_out_dh = (spec.out_proj.signs_out, spec.out_proj.subspace_dim_out)
                    else:
                        attn_out = spec.out_proj.forward_from_rotated_i8(
                            gdn_i8, gdn_sc, out_dtype=hidden.dtype
                        )
                else:
                    gdn_out = gdn_treewy_verify(
                        qkv_conv,
                        z_lin,
                        a_t,
                        b_t,
                        spec.A_log,
                        spec.dt_bias,
                        spec.gdn_norm_weight,
                        state_ckpt,
                        parent_idx_t=parent_idx_t,
                        num_k_heads=spec.num_k_heads,
                        num_v_heads=spec.num_v_heads,
                        head_k_dim=spec.head_k_dim,
                        head_v_dim=spec.head_v_dim,
                        state_row_scale_opt=state_sc,
                        tape_qkv_opt=tqkv,
                        tape_a_opt=ta,
                        tape_b_opt=tb,
                        tape_len_t_opt=tape_len_t,
                        state_mode=self._gdn_state_mode,
                        norm_eps=spec.gdn_norm_eps,
                        pace_clip_alpha=self.pace_clip_alpha,
                        output_gate_type=spec.output_gate_type,
                    )
                    attn_out = spec.out_proj(gdn_out)

                if not conv_tape_written:
                    self._gdn_tape_qkv_raw[idx].index_copy_(1, tape_write_idx, qkv_lin)
                    self._gdn_tape_qkv[idx].index_copy_(1, tape_write_idx, qkv_conv)
                if not ab_tape_written:
                    self._gdn_tape_a[idx].index_copy_(1, tape_write_idx, a_t)
                    self._gdn_tape_b[idx].index_copy_(1, tape_write_idx, b_t)

                gdn_mlp_dh_box: list[tuple[torch.Tensor, int] | None] = []
                hidden, pending_mlp_out = self._run_mlp(
                    spec,
                    attn_out,
                    residual,
                    use_fusions=True,
                    attn_out_dh=attn_out_dh,
                    out_mlp_dh=gdn_mlp_dh_box,
                )
                pending_mlp_dh = gdn_mlp_dh_box[0] if gdn_mlp_dh_box else None
            else:
                slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                if self._uniform_kv is not None:
                    kv_cache = self._uniform_kv
                    kv_slot = slot_idx
                else:
                    assert spec.het_r4_cache is not None
                    kv_cache = spec.het_r4_cache
                    kv_slot = spec.het_r4_slot
                assert isinstance(kv_cache, StaticR4KVCache)

                can_fused_r4 = (
                    self.device.type == "cuda"
                    and cuda_ext.is_available()
                    and not spec.no_rope
                    and spec.cos_cache is not None
                    and spec.sin_cache is not None
                    and kv_cache.padded_dim == spec.head_dim
                    and spec.head_dim in (64, 128, 256, 512)
                    and kv_cache._active_carrier(kv_slot)[0] is None
                    and (spec.q_norm is None or spec.q_norm_params is not None)
                    and (spec.k_norm is None or spec.k_norm_params is not None)
                    and (
                        spec.q_norm_params is None
                        or spec.k_norm_params is None
                        or (
                            spec.q_norm_params[1] == spec.k_norm_params[1]
                            and spec.q_norm_params[2] == spec.k_norm_params[2]
                        )
                    )
                )

                h_norm_attn: torch.Tensor | None = None
                qkv_dh_args: tuple[tuple[torch.Tensor, ...], int] | None = None
                if (
                    spec.qkv_fused is not None
                    and spec.qkv_fused.shared_signs
                    and spec.in_norm_params is not None
                    and spec.qkv_fused.uses_dp4a_i8(hidden.dtype)
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    can_defer_qkv_dh = (
                        can_fused_r4
                        and self._has_r4_pack_dh
                        and not spec.has_attn_gate
                        and not spec.k_eq_v
                        and spec.v_norm is None
                        and isinstance(spec.qkv_fused, _FusedDoubleHadamardProjection)
                        and spec.qkv_fused.has_no_bias
                        and spec.qkv_fused.subspace_dim_out in (64, 128)
                        and len(spec.qkv_fused.signs_out_splits) == 3
                    )
                    need_normed = spec.attn_gate_proj is not None
                    if need_normed:
                        h_norm_attn = torch.empty_like(hidden)
                    if pending_mlp_out is not None:
                        qkv_i8, qkv_sc, qkv_x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                pending_mlp_out,
                                hidden,
                                nw,
                                spec.qkv_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkv_fused.padded_in,
                                subspace_dim=spec.qkv_fused.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm_attn,
                                dh_info=pending_mlp_dh,
                            )
                        )
                        assert hidden_new is not None
                        hidden = hidden_new
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        qkv_i8, qkv_sc, qkv_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                hidden,
                                None,
                                nw,
                                spec.qkv_fused.signs_in,
                                eps=n_eps,
                                padded_in=spec.qkv_fused.padded_in,
                                subspace_dim=spec.qkv_fused.subspace_dim,
                                weight_offset=n_off,
                                normed_out=h_norm_attn,
                            )
                        )
                    residual = hidden
                    if can_defer_qkv_dh:
                        assert isinstance(spec.qkv_fused, _FusedDoubleHadamardProjection)
                        outs = _forward_from_rotated_i8_with_bias(
                            spec.qkv_fused.inner_fused,
                            qkv_i8,
                            qkv_sc,
                            out_dtype=hidden.dtype,
                            x_bias=qkv_x_bias,
                        )
                        qkv_dh_args = (
                            spec.qkv_fused.signs_out_splits,
                            spec.qkv_fused.subspace_dim_out,
                        )
                    else:
                        outs = _forward_from_rotated_i8_with_bias(
                            spec.qkv_fused,
                            qkv_i8,
                            qkv_sc,
                            out_dtype=hidden.dtype,
                            x_bias=qkv_x_bias,
                        )
                    if spec.k_eq_v:
                        q_lin, k_lin = outs
                        v_lin = None
                    else:
                        q_lin, k_lin, v_lin = outs
                else:
                    hidden = _flush_pending_mlp(hidden)
                    residual = hidden
                    h_norm_attn = spec.input_layernorm(hidden)
                    if spec.qkv_fused is not None and spec.qkv_fused.shared_signs:
                        outs = spec.qkv_fused(h_norm_attn)
                        if spec.k_eq_v:
                            q_lin, k_lin = outs
                            v_lin = None
                        else:
                            q_lin, k_lin, v_lin = outs
                    else:
                        assert spec.q_proj is not None and spec.k_proj is not None
                        q_lin = spec.q_proj(h_norm_attn)
                        k_lin = spec.k_proj(h_norm_attn)
                        v_lin = spec.v_proj(h_norm_attn) if spec.v_proj is not None else None

                o_out_dh: tuple[torch.Tensor, int] | None = None
                if can_fused_r4:
                    assert spec.cos_cache is not None and spec.sin_cache is not None
                    attn_gate_arg: torch.Tensor | None = None
                    q_stride_arg = 0
                    if spec.has_attn_gate:
                        q_pack_in = q_lin.reshape(1, m, spec.num_heads, spec.head_dim * 2)
                        attn_gate_arg = q_pack_in
                        q_stride_arg = spec.head_dim * 2
                    else:
                        q_pack_in = q_lin.reshape(1, m, spec.num_heads, spec.head_dim)
                        if spec.attn_gate_proj is not None:
                            assert h_norm_attn is not None
                            attn_gate_arg = spec.attn_gate_proj(h_norm_attn).reshape(
                                1, m, spec.num_heads, spec.head_dim
                            )

                    k_raw = k_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
                    v_raw = (
                        k_raw
                        if v_lin is None
                        else v_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
                    )
                    v_eps = 0.0
                    if spec.v_norm_eps is not None:
                        v_in = v_raw
                        v_eps = float(spec.v_norm_eps)
                    elif spec.v_norm is not None:
                        v_in = spec.v_norm(v_raw)
                    else:
                        v_in = v_raw

                    q_nw = spec.q_norm_params[0] if spec.q_norm_params is not None else None
                    k_nw = spec.k_norm_params[0] if spec.k_norm_params is not None else None
                    qn_eps = (
                        spec.q_norm_params[1]
                        if spec.q_norm_params is not None
                        else (spec.k_norm_params[1] if spec.k_norm_params is not None else 1e-6)
                    )
                    qn_off = (
                        spec.q_norm_params[2]
                        if spec.q_norm_params is not None
                        else (spec.k_norm_params[2] if spec.k_norm_params is not None else 0.0)
                    )
                    q_rot = cuda_ext.qk_norm_rope_r4_pack(
                        q_pack_in,
                        k_raw,
                        v_in,
                        q_nw,
                        k_nw,
                        spec.cos_cache,
                        spec.sin_cache,
                        start_pos_t,
                        kv_cache.k_packed[kv_slot],
                        kv_cache.k_scales[kv_slot],
                        kv_cache.v_packed[kv_slot],
                        kv_cache.v_scales[kv_slot],
                        kv_cache.k_bits,
                        kv_cache.v_bits,
                        norm_eps=qn_eps,
                        weight_offset=qn_off,
                        rotate_q=True,
                        v_norm_eps=v_eps,
                        q_dh_signs=qkv_dh_args[0][0] if qkv_dh_args is not None else None,
                        k_dh_signs=qkv_dh_args[0][1] if qkv_dh_args is not None else None,
                        v_dh_signs=qkv_dh_args[0][2] if qkv_dh_args is not None else None,
                        dh_subspace_dim=qkv_dh_args[1] if qkv_dh_args is not None else 0,
                        rope_pos_vec=pos_vec,
                        q_head_stride=q_stride_arg,
                    )

                    max_splits, p_out, p_m, p_l = kv_cache._ensure_multiq_scratch(
                        spec.num_heads, m
                    )
                    can_fuse_o_i8 = (
                        isinstance(spec.o_proj, _TRELLIS_LIKE)
                        and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                        and spec.o_proj.padded_in == spec.num_heads * spec.head_dim
                        and spec.o_proj.subspace_dim in (64, 128)
                    )
                    if can_fuse_o_i8:
                        use_skip_o_fwht = bool(spec.skip_o_fwht and attn_gate_arg is None)
                        o_i8, o_sc = kv_cache._ensure_o_i8_scratch(
                            spec.num_heads, spec.o_proj.subspace_dim, m_tok=m
                        )
                        r4kv_multiq_tree_verify(
                            q_rot,
                            kv_cache.k_packed[kv_slot],
                            kv_cache.k_scales[kv_slot],
                            kv_cache.v_packed[kv_slot],
                            kv_cache.v_scales[kv_slot],
                            prefix_len=start_pos_t,
                            k_bits=kv_cache.k_bits,
                            v_bits=kv_cache.v_bits,
                            attn_scale=spec.scaling,
                            q_is_rotated=True,
                            tree_mask=tree_mask_bits,
                            partial_out=p_out,
                            partial_m=p_m,
                            partial_l=p_l,
                            prefix_len_hint=r4_hint,
                            max_splits=max_splits,
                            o_signs=spec.o_proj.signs_in,
                            out_i8=o_i8,
                            out_sc=o_sc,
                            attn_gate=attn_gate_arg,
                            skip_o_fwht=use_skip_o_fwht,
                        )
                        if (
                            _can_defer_dh_linear(spec.o_proj)
                            and self._can_consume_post_attn_dh(spec, True, hidden.dtype)
                        ):
                            assert isinstance(spec.o_proj, DoubleHadamardTrellisLinear)
                            o_out = spec.o_proj.inner.forward_from_rotated_i8(
                                o_i8, o_sc, out_dtype=hidden.dtype
                            )
                            o_out_dh = (spec.o_proj.signs_out, spec.o_proj.subspace_dim_out)
                        else:
                            o_out = spec.o_proj.forward_from_rotated_i8(
                                o_i8, o_sc, out_dtype=hidden.dtype
                            )
                    else:
                        attn_out = r4kv_multiq_tree_verify(
                            q_rot,
                            kv_cache.k_packed[kv_slot],
                            kv_cache.k_scales[kv_slot],
                            kv_cache.v_packed[kv_slot],
                            kv_cache.v_scales[kv_slot],
                            prefix_len=start_pos_t,
                            k_bits=kv_cache.k_bits,
                            v_bits=kv_cache.v_bits,
                            attn_scale=spec.scaling,
                            q_is_rotated=True,
                            tree_mask=tree_mask_bits,
                            partial_out=p_out,
                            partial_m=p_m,
                            partial_l=p_l,
                            prefix_len_hint=r4_hint,
                            max_splits=max_splits,
                            attn_gate=attn_gate_arg,
                        ).to(hidden.dtype)
                        if (
                            isinstance(spec.o_proj, _TRELLIS_LIKE)
                            and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                            and spec.o_proj.padded_in >= spec.num_heads * spec.head_dim
                            and spec.o_proj.subspace_dim in (64, 128)
                        ):
                            o_i8, o_sc = cuda_ext.bhsd_to_fwht_i8(
                                attn_out,
                                spec.o_proj.signs_in,
                                spec.o_proj.padded_in,
                                spec.o_proj.subspace_dim,
                            )
                            if (
                                _can_defer_dh_linear(spec.o_proj)
                                and self._can_consume_post_attn_dh(spec, True, hidden.dtype)
                            ):
                                assert isinstance(spec.o_proj, DoubleHadamardTrellisLinear)
                                o_out = spec.o_proj.inner.forward_from_rotated_i8(
                                    o_i8, o_sc, out_dtype=hidden.dtype
                                )
                                o_out_dh = (spec.o_proj.signs_out, spec.o_proj.subspace_dim_out)
                            else:
                                o_out = spec.o_proj.forward_from_rotated_i8(
                                    o_i8, o_sc, out_dtype=hidden.dtype
                                )
                        else:
                            attn_flat = attn_out.transpose(1, 2).reshape(
                                1, m, spec.num_heads * spec.head_dim
                            )
                            o_out = spec.o_proj(attn_flat)
                else:
                    attn_gate_bhsd: torch.Tensor | None = None
                    if spec.has_attn_gate:
                        q_lin, ag_4d = torch.chunk(
                            q_lin.reshape(1, m, spec.num_heads, spec.head_dim * 2), 2, dim=-1
                        )
                        attn_gate_bhsd = ag_4d.transpose(1, 2)
                    else:
                        q_lin = q_lin.reshape(1, m, spec.num_heads, spec.head_dim)
                        if spec.attn_gate_proj is not None:
                            assert h_norm_attn is not None
                            attn_gate_bhsd = (
                                spec.attn_gate_proj(h_norm_attn)
                                .reshape(1, m, spec.num_heads, spec.head_dim)
                                .transpose(1, 2)
                            )

                    k_raw = k_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
                    v_raw = (
                        k_raw
                        if v_lin is None
                        else v_lin.reshape(1, m, spec.num_kv_heads, spec.head_dim)
                    )

                    q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
                    k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
                    if spec.v_norm_eps is not None:
                        v = F.rms_norm(v_raw, (spec.head_dim,), None, spec.v_norm_eps)
                    else:
                        v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw
                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)

                    if (
                        not spec.no_rope
                        and spec.cos_cache is not None
                        and spec.sin_cache is not None
                    ):
                        cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                        sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
                        q, k = _apply_partial_rope(q, k, cos, sin)

                    kv_cache.write_m_graph(kv_slot, k, v, start_pos_t)
                    attn_out = r4kv_multiq_tree_verify(
                        q,
                        kv_cache.k_packed[kv_slot],
                        kv_cache.k_scales[kv_slot],
                        kv_cache.v_packed[kv_slot],
                        kv_cache.v_scales[kv_slot],
                        prefix_len=start_pos_t,
                        k_bits=kv_cache.k_bits,
                        v_bits=kv_cache.v_bits,
                        attn_scale=spec.scaling,
                        q_is_rotated=False,
                        tree_mask=tree_mask_bits,
                        prefix_len_hint=r4_hint,
                    ).to(q.dtype)

                    if attn_gate_bhsd is not None:
                        attn_out = attn_out * torch.sigmoid(attn_gate_bhsd)

                    if (
                        isinstance(spec.o_proj, _TRELLIS_LIKE)
                        and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                        and spec.o_proj.padded_in >= spec.num_heads * spec.head_dim
                        and spec.o_proj.subspace_dim in (64, 128)
                    ):
                        o_i8, o_sc = cuda_ext.bhsd_to_fwht_i8(
                            attn_out,
                            spec.o_proj.signs_in,
                            spec.o_proj.padded_in,
                            spec.o_proj.subspace_dim,
                        )
                        if (
                            _can_defer_dh_linear(spec.o_proj)
                            and self._can_consume_post_attn_dh(spec, True, hidden.dtype)
                        ):
                            assert isinstance(spec.o_proj, DoubleHadamardTrellisLinear)
                            o_out = spec.o_proj.inner.forward_from_rotated_i8(
                                o_i8, o_sc, out_dtype=hidden.dtype
                            )
                            o_out_dh = (spec.o_proj.signs_out, spec.o_proj.subspace_dim_out)
                        else:
                            o_out = spec.o_proj.forward_from_rotated_i8(
                                o_i8, o_sc, out_dtype=hidden.dtype
                            )
                    else:
                        attn_flat = attn_out.transpose(1, 2).reshape(
                            1, m, spec.num_heads * spec.head_dim
                        )
                        o_out = spec.o_proj(attn_flat)

                attn_mlp_dh_box: list[tuple[torch.Tensor, int] | None] = []
                hidden, pending_mlp_out = self._run_mlp(
                    spec,
                    o_out,
                    residual,
                    use_fusions=True,
                    attn_out_dh=o_out_dh,
                    out_mlp_dh=attn_mlp_dh_box,
                )
                pending_mlp_dh = attn_mlp_dh_box[0] if attn_mlp_dh_box else None

            if tap_set is not None and sched_i in tap_set:
                hidden = _flush_pending_mlp(hidden)
                layer_taps.append(hidden.clone())

        def _apply_final_norm(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal pending_mlp_out, pending_mlp_dh
            if res_rmsnorm_fn is not None and self._final_norm_params is not None:
                fnw, fn_eps, fn_off = self._final_norm_params
                if pending_mlp_out is not None:
                    dh_s = pending_mlp_dh[0] if pending_mlp_dh is not None else None
                    dh_b = int(pending_mlp_dh[1]) if pending_mlp_dh is not None else 0
                    normed_h, pre_h = res_rmsnorm_fn(
                        pending_mlp_out, h, fnw, fn_eps, fn_off, dh_s, dh_b
                    )
                    pending_mlp_out = None
                    pending_mlp_dh = None
                    return normed_h, pre_h
                normed_h, _ = res_rmsnorm_fn(h, None, fnw, fn_eps, fn_off, None, 0)
                return normed_h, h
            h_pre = _flush_pending_mlp(h)
            return self._norm(h_pre), h_pre

        final_hidden_tap: torch.Tensor | None = None
        pre_norm_tap: torch.Tensor | None = None
        if greedy_argmax_out is not None and two_level_scratch is not None:
            from .cuda_ext._ops_spec import two_level_bf16_rescore

            hidden, h_pre_final = _apply_final_norm(hidden)
            if capture_hidden:
                pre_norm_tap = h_pre_final
                final_hidden_tap = hidden
            h_2d = hidden.reshape(m, -1).contiguous()
            q4_head = two_level_scratch["q4_head"]
            valid_v = int(two_level_scratch["valid_vocab_size"])
            cap_f = (
                float(self._final_logit_softcapping)
                if self._final_logit_softcapping is not None
                else 0.0
            )
            q4_head.forward_topk(
                h_2d,
                k=16,
                valid_vocab_size=valid_v,
                softcap=cap_f,
                out_vals=two_level_scratch["u_vals"],
                out_idx=two_level_scratch["u_idx"],
            )
            extra_2d = two_level_scratch["extra_ids"]
            extra_2d.copy_(token_ids_2d.expand(m, m))
            two_level_bf16_rescore(
                h_2d,
                self._lm_head.weight,
                bias=self._lm_head.bias,
                cand_ids=two_level_scratch["u_idx"],
                extra_ids=extra_2d,
                valid_vocab_size=valid_v,
                softcap=cap_f,
                scratch_scores=two_level_scratch["s_scores"],
                scratch_ids=two_level_scratch["s_ids"],
                out_argmax=greedy_argmax_out,
            )
            return greedy_argmax_out.view(1, m, 1), final_hidden_tap, tuple(layer_taps), pre_norm_tap

        if (
            isinstance(self._lm_head, _TRELLIS_LIKE)
            and self._final_norm_params is not None
            and self._lm_head.uses_dp4a_i8(hidden.dtype)
        ):
            nw, n_eps, n_off = self._final_norm_params
            lm_lin = self._lm_head
            normed_out = torch.empty_like(hidden) if capture_hidden else None
            lm_i8, lm_sc, lm_x_bias, pre_norm_res = _unpack_residual_rmsnorm_fwht_i8_result(
                self._call_residual_rmsnorm_fwht_i8_dh(
                    pending_mlp_out if pending_mlp_out is not None else hidden,
                    hidden if pending_mlp_out is not None else None,
                    nw,
                    lm_lin.signs_in,
                    eps=n_eps,
                    padded_in=lm_lin.padded_in,
                    subspace_dim=lm_lin.subspace_dim,
                    weight_offset=n_off,
                    normed_out=normed_out,
                    dh_info=pending_mlp_dh if pending_mlp_out is not None else None,
                )
            )
            if capture_hidden:
                pre_norm_tap = pre_norm_res if (pending_mlp_out is not None and pre_norm_res is not None) else hidden
                final_hidden_tap = normed_out
            logits = _forward_from_rotated_i8_with_bias(
                lm_lin, lm_i8, lm_sc, out_dtype=hidden.dtype, x_bias=lm_x_bias
            )
        else:
            hidden, h_pre_final = _apply_final_norm(hidden)
            if capture_hidden:
                pre_norm_tap = h_pre_final
                final_hidden_tap = hidden
            logits = self._lm_head(hidden)
        if self._final_logit_softcapping is not None:
            cap_v = self._final_logit_softcapping
            logits = torch.tanh(logits / cap_v) * cap_v
        if greedy_argmax_out is not None:
            l2d = logits[0]
            eff_v = self._infer_valid_vocab_size()
            if eff_v is not None and 0 < eff_v < int(l2d.shape[-1]):
                l2d = l2d[:, :eff_v]
            torch.argmax(l2d, dim=-1, out=greedy_argmax_out)
            return greedy_argmax_out.view(1, m, 1), final_hidden_tap, tuple(layer_taps), pre_norm_tap
        return logits, final_hidden_tap, tuple(layer_taps), pre_norm_tap

    def _infer_valid_vocab_size(self, active_spec: Any = None) -> int | None:
        if active_spec is not None:
            cfg = getattr(active_spec, "config", None)
            vv = getattr(cfg, "valid_vocab_size", None) if cfg is not None else None
            if vv is not None and int(vv) > 0:
                return int(vv)
            vv_d = getattr(active_spec, "valid_vocab_size", None)
            if vv_d is not None and int(vv_d) > 0:
                return int(vv_d)
        if self.model is not None:
            m_cfg = getattr(self.model, "config", None)
            t_cfg = getattr(m_cfg, "text_config", m_cfg) if m_cfg is not None else None
            vv_m = getattr(t_cfg, "vocab_size", None) if t_cfg is not None else None
            if vv_m is not None and int(vv_m) > 0:
                return int(vv_m)
        return None

    def _resolve_two_level_q4_head(self, active_spec: Any = None) -> tuple[Any, int] | None:
        if os.environ.get("MATE_TWO_LEVEL_HEAD", "1").strip() == "0":
            return None
        if not isinstance(self._lm_head, nn.Linear):
            return None
        lm_w = self._lm_head.weight
        if lm_w.device != self.device or lm_w.dtype not in (torch.bfloat16, torch.float16):
            return None
        from .cuda_ext._ops_spec import has_dflash2_tree_ops, has_dflash_int4_ops

        if not (has_dflash_int4_ops() and has_dflash2_tree_ops()):
            return None
        target_v, target_k = int(lm_w.shape[0]), int(lm_w.shape[1])
        cand_drafters: list[Any] = []
        for spec_obj in (active_spec, self._draft_router):
            if spec_obj is None:
                continue
            cand_drafters.append(spec_obj)
            cand_drafters.append(getattr(spec_obj, "block_drafter", None))
            cand_drafters.append(getattr(spec_obj, "ar_drafter", None))
        cand_drafters.append(self._native_mtp_drafter)
        q4_found: Any = None
        for dr in cand_drafters:
            if dr is None:
                continue
            for attr_n in ("_draft_int4_lm_head", "int4_lm_head"):
                q4 = getattr(dr, attr_n, None)
                if q4 is None:
                    continue
                if getattr(q4, "d2t", None) is not None or int(getattr(q4, "out_features", 0)) != target_v:
                    full_cand = getattr(q4, "full_q4", None)
                    if full_cand is not None:
                        q4 = full_cand
                qw = getattr(q4, "qweight", None)
                if (
                    qw is not None
                    and qw.device == self.device
                    and int(getattr(q4, "out_features", 0)) == target_v
                    and int(getattr(q4, "in_features", 0)) == target_k
                    and getattr(q4, "d2t", None) is None
                ):
                    q4_found = q4
                    break
            if q4_found is not None:
                break
        if q4_found is None and self._two_level_q4_head is not None:
            q4 = self._two_level_q4_head
            if getattr(q4, "d2t", None) is not None or int(getattr(q4, "out_features", 0)) != target_v:
                full_cand = getattr(q4, "full_q4", None)
                if full_cand is not None:
                    q4 = full_cand
            qw = getattr(q4, "qweight", None)
            if (
                qw is not None
                and qw.device == self.device
                and int(getattr(q4, "out_features", 0)) == target_v
                and int(getattr(q4, "in_features", 0)) == target_k
                and getattr(q4, "d2t", None) is None
            ):
                q4_found = q4
        if q4_found is None:
            return None
        self._two_level_q4_head = q4_found
        eff_v = self._infer_valid_vocab_size(active_spec)
        valid_v = int(eff_v) if (eff_v is not None and 0 < int(eff_v) <= target_v) else target_v
        return q4_found, valid_v

    def _capture_gdn_verify_graph(
        self,
        m: int,
        r4_short: bool = True,
        capture_hidden: bool = False,
    ) -> None:
        m_i = int(m)
        cap_h = bool(capture_hidden)
        tap_set = self._resolve_tap_layers() if cap_h else None
        tap_sig = tuple(sorted(tap_set)) if tap_set is not None else ()
        gkey = (m_i, bool(r4_short), cap_h, tap_sig)
        if (
            gkey in self._gdn_verify_graphs
            or not self._can_capture_gdn_verify_graph()
            or m_i not in (1, 2, 4, 6, 8, 16)
            or m_i > self.max_seq_len
            or m_i > self._gdn_tape_cap
        ):
            return
        saved = self._save_mutable_states()
        saved_seq = int(saved["seq_len"])
        cap_s0 = min(max(saved_seq, 0), max(0, self.max_seq_len - m_i))
        r4_hint = 511 if r4_short else self.max_seq_len

        is_cuda_dev = self.device.type == "cuda"
        i64_pack = torch.zeros((3 * m_i + 1,), dtype=torch.long, device=self.device)
        tok_in = i64_pack[:m_i].view(1, m_i)
        tok_in.fill_(1)
        start_pos_t = i64_pack[m_i : m_i + 1]
        start_pos_t.fill_(cap_s0)
        pos_in = i64_pack[m_i + 1 : 2 * m_i + 1]
        pos_in.copy_(torch.arange(cap_s0, cap_s0 + m_i, dtype=torch.long, device=self.device))
        arange_b = torch.arange(m_i, dtype=torch.long, device=self.device)
        tape_write_idx = i64_pack[2 * m_i + 1 : 3 * m_i + 1]
        tape_write_idx.copy_(arange_b)
        host_i64_pack = torch.zeros((3 * m_i + 1,), dtype=torch.long, pin_memory=is_cuda_dev)

        chain_bits_cpu = torch.tensor(
            [(1 << (i + 1)) - 1 for i in range(m_i)], dtype=torch.int32
        )
        chain_parent_cpu = torch.arange(-1, m_i - 1, dtype=torch.int32)
        chain_bits = chain_bits_cpu.to(device=self.device)
        chain_parent = chain_parent_cpu.to(device=self.device)

        i32_pack = torch.zeros((2 * m_i + 1,), dtype=torch.int32, device=self.device)
        tape_len_t = i32_pack[:1]
        mask_in = i32_pack[1 : m_i + 1]
        mask_in.copy_(chain_bits)
        parent_in = i32_pack[m_i + 1 : 2 * m_i + 1]
        parent_in.copy_(chain_parent)
        host_i32_pack = torch.zeros((2 * m_i + 1,), dtype=torch.int32, pin_memory=is_cuda_dev)
        host_i32_pack[1 : m_i + 1].copy_(chain_bits_cpu)
        host_i32_pack[m_i + 1 : 2 * m_i + 1].copy_(chain_parent_cpu)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                with torch.no_grad():
                    self._verify_m_gdn_graph_body(
                        tok_in,
                        start_pos_t,
                        pos_in,
                        mask_in,
                        parent_in,
                        tape_len_t,
                        tape_write_idx,
                        r4_hint,
                        capture_hidden=cap_h,
                        tap_set=tap_set,
                    )
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                logits_out, final_tap_out, layer_taps_out, pre_norm_tap_out = (
                    self._verify_m_gdn_graph_body(
                        tok_in,
                        start_pos_t,
                        pos_in,
                        mask_in,
                        parent_in,
                        tape_len_t,
                        tape_write_idx,
                        r4_hint,
                        capture_hidden=cap_h,
                        tap_set=tap_set,
                    )
                )
        torch.cuda.synchronize(self.device)

        self._gdn_verify_graphs[gkey] = g
        self._gdn_verify_static_inputs[gkey] = {
            "token_ids": tok_in,
            "start_pos": start_pos_t,
            "pos_vec": pos_in,
            "tree_mask_bits": mask_in,
            "chain_mask_bits": chain_bits,
            "chain_parent_idx": chain_parent,
            "chain_bits_cpu": chain_bits_cpu,
            "chain_parent_cpu": chain_parent_cpu,
            "parent_idx": parent_in,
            "tape_len": tape_len_t,
            "arange_b": arange_b,
            "tape_write_idx": tape_write_idx,
            "i64_pack": i64_pack,
            "host_i64_pack": host_i64_pack,
            "i32_pack": i32_pack,
            "host_i32_pack": host_i32_pack,
            "last_chain_m": m_i,
            "last_tree_was_custom": False,
        }
        self._gdn_verify_static_logits[gkey] = logits_out
        if cap_h:
            self._gdn_verify_static_taps[gkey] = (
                final_tap_out,
                layer_taps_out,
                pre_norm_tap_out,
            )
        self._restore_mutable_states(saved)

    def _capture_gdn_verify_greedy_graph(
        self,
        m: int,
        r4_short: bool = True,
        capture_hidden: bool = False,
        active_spec: Any = None,
    ) -> None:
        m_i = int(m)
        cap_h = bool(capture_hidden)
        tap_set = self._resolve_tap_layers() if cap_h else None
        tap_sig = tuple(sorted(tap_set)) if tap_set is not None else ()
        gkey = (m_i, bool(r4_short), cap_h, tap_sig)
        two_level_info = self._resolve_two_level_q4_head(active_spec)
        want_q4_id = id(two_level_info[0]) if two_level_info is not None else 0
        existing_in = self._gdn_verify_greedy_inputs.get(gkey)
        if (
            (gkey in self._gdn_verify_greedy_graphs and existing_in is not None and existing_in.get("q4_head_id") == want_q4_id)
            or not self._can_capture_gdn_verify_graph()
            or m_i not in (2, 4, 6, 8, 16)
            or m_i > self.max_seq_len
            or m_i > self._gdn_tape_cap
        ):
            return
        saved = self._save_mutable_states()
        saved_seq = int(saved["seq_len"])
        cap_s0 = min(max(saved_seq, 0), max(0, self.max_seq_len - m_i))
        r4_hint = 511 if r4_short else self.max_seq_len

        is_cuda_dev = self.device.type == "cuda"
        i64_pack = torch.zeros((3 * m_i + 1,), dtype=torch.long, device=self.device)
        tok_in = i64_pack[:m_i].view(1, m_i)
        tok_in.fill_(1)
        start_pos_t = i64_pack[m_i : m_i + 1]
        start_pos_t.fill_(cap_s0)
        pos_in = i64_pack[m_i + 1 : 2 * m_i + 1]
        pos_in.copy_(torch.arange(cap_s0, cap_s0 + m_i, dtype=torch.long, device=self.device))
        arange_b = torch.arange(m_i, dtype=torch.long, device=self.device)
        tape_write_idx = i64_pack[2 * m_i + 1 : 3 * m_i + 1]
        tape_write_idx.copy_(arange_b)
        host_i64_pack = torch.zeros((3 * m_i + 1,), dtype=torch.long, pin_memory=is_cuda_dev)
        host_s0 = torch.zeros((1,), dtype=torch.long, pin_memory=is_cuda_dev)

        chain_bits_cpu = torch.tensor(
            [(1 << (i + 1)) - 1 for i in range(m_i)], dtype=torch.int32
        )
        chain_parent_cpu = torch.arange(-1, m_i - 1, dtype=torch.int32)
        chain_bits = chain_bits_cpu.to(device=self.device)
        chain_parent = chain_parent_cpu.to(device=self.device)

        i32_pack = torch.zeros((2 * m_i + 1,), dtype=torch.int32, device=self.device)
        tape_len_t = i32_pack[:1]
        mask_in = i32_pack[1 : m_i + 1]
        mask_in.copy_(chain_bits)
        parent_in = i32_pack[m_i + 1 : 2 * m_i + 1]
        parent_in.copy_(chain_parent)
        host_i32_pack = torch.zeros((2 * m_i + 1,), dtype=torch.int32, pin_memory=is_cuda_dev)
        host_i32_pack[1 : m_i + 1].copy_(chain_bits_cpu)
        host_i32_pack[m_i + 1 : 2 * m_i + 1].copy_(chain_parent_cpu)
        host_tl = torch.zeros((1,), dtype=torch.int32, pin_memory=is_cuda_dev)

        greedy_argmax = torch.zeros((m_i,), dtype=torch.long, device=self.device)
        two_level_scratch: dict[str, Any] | None = None
        if two_level_info is not None:
            q4_head, valid_v = two_level_info
            target_v_lm = int(self._lm_head.weight.shape[0]) if isinstance(self._lm_head, nn.Linear) else 0
            if (
                getattr(q4_head, "d2t", None) is not None
                or (target_v_lm > 0 and int(getattr(q4_head, "out_features", 0)) != target_v_lm)
                or os.environ.get("MATE_TWO_LEVEL_USE_SCREENED", "0").strip() != "1"
            ):
                q4_head = getattr(q4_head, "full_q4", None) or q4_head
            from .speculative import get_int4_scratch_workspace
            from .cuda_ext._ops_spec import INT4_EPI_TOPK16

            if hasattr(q4_head, "ensure_workspace"):
                q4_head.ensure_workspace(m_i)
            else:
                ws = get_int4_scratch_workspace(self.device)
                ws.ensure(m_i, q4_head.k_pad, q4_head.group_size, q4_head.out_features, INT4_EPI_TOPK16)
            two_level_scratch = {
                "q4_head": q4_head,
                "valid_vocab_size": int(valid_v),
                "u_vals": torch.empty((m_i, 16), dtype=torch.float32, device=self.device),
                "u_idx": torch.empty((m_i, 16), dtype=torch.long, device=self.device),
                "extra_ids": torch.empty((m_i, m_i), dtype=torch.long, device=self.device),
                "s_scores": torch.empty((m_i, 32), dtype=torch.float32, device=self.device),
                "s_ids": torch.empty((m_i, 32), dtype=torch.long, device=self.device),
            }

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                with torch.no_grad():
                    self._verify_m_gdn_graph_body(
                        tok_in,
                        start_pos_t,
                        pos_in,
                        mask_in,
                        parent_in,
                        tape_len_t,
                        tape_write_idx,
                        r4_hint,
                        capture_hidden=cap_h,
                        tap_set=tap_set,
                        greedy_argmax_out=greedy_argmax,
                        two_level_scratch=two_level_scratch,
                    )
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                _, final_tap_out, layer_taps_out, pre_norm_tap_out = (
                    self._verify_m_gdn_graph_body(
                        tok_in,
                        start_pos_t,
                        pos_in,
                        mask_in,
                        parent_in,
                        tape_len_t,
                        tape_write_idx,
                        r4_hint,
                        capture_hidden=cap_h,
                        tap_set=tap_set,
                        greedy_argmax_out=greedy_argmax,
                        two_level_scratch=two_level_scratch,
                    )
                )
        torch.cuda.synchronize(self.device)

        self._gdn_verify_greedy_graphs[gkey] = g
        self._gdn_verify_greedy_inputs[gkey] = {
            "token_ids": tok_in,
            "start_pos": start_pos_t,
            "pos_vec": pos_in,
            "tree_mask_bits": mask_in,
            "chain_mask_bits": chain_bits,
            "chain_parent_idx": chain_parent,
            "chain_bits_cpu": chain_bits_cpu,
            "chain_parent_cpu": chain_parent_cpu,
            "parent_idx": parent_in,
            "tape_len": tape_len_t,
            "arange_b": arange_b,
            "tape_write_idx": tape_write_idx,
            "i64_pack": i64_pack,
            "host_i64_pack": host_i64_pack,
            "host_s0": host_s0,
            "i32_pack": i32_pack,
            "host_i32_pack": host_i32_pack,
            "host_tl": host_tl,
            "last_chain_m": m_i,
            "last_tree_was_custom": False,
            "last_tape_prefix": 0,
            "q4_head_id": want_q4_id,
            "two_level_scratch": two_level_scratch,
        }
        self._gdn_verify_greedy_argmax[gkey] = greedy_argmax
        if cap_h:
            self._gdn_verify_greedy_taps[gkey] = (
                final_tap_out,
                layer_taps_out,
                pre_norm_tap_out,
            )
        self._restore_mutable_states(saved)

    def verify_tokens_greedy(
        self,
        tokens_or_gpu_tree: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        start_pos: int,
        *,
        capture_hidden: bool = False,
        active_spec: Any = None,
    ) -> torch.Tensor:
        """Zero-sync greedy M=2..16 chain/tree verify returning int64[M] argmax token IDs on device."""
        is_gpu_tree = isinstance(tokens_or_gpu_tree, tuple)
        if is_gpu_tree:
            tok_g, pos_off_g, mask_bits_g, parent_g = tokens_or_gpu_tree
            m = int(tok_g.shape[0])
            raw_ids = tok_g.view(1, m)
        else:
            raw_ids = (
                tokens_or_gpu_tree.unsqueeze(0)
                if tokens_or_gpu_tree.ndim == 1
                else tokens_or_gpu_tree
            )
            m = int(raw_ids.shape[1])
            tok_g = raw_ids.view(m)
            pos_off_g = mask_bits_g = parent_g = None  # type: ignore[assignment]

        if m < 1 or m > 16:
            raise ValueError(f"verify_tokens_greedy supports 1 <= M <= 16, got M={m}")
        s0 = int(start_pos)
        s1 = s0 + m
        if s0 < 0 or s1 > self.max_seq_len:
            raise ValueError(f"verify range [{s0}:{s1}] exceeds max_seq_len={self.max_seq_len}")

        if m >= 2 and self._gdn_rec_states and self._can_capture_gdn_verify_graph():
            if self._gdn_ckpt_dirty_from_m1:
                self._sync_gdn_ckpt_from_m1()
            if s0 < self._gdn_ckpt_seq_len:
                raise ValueError(
                    f"start_pos={s0} precedes folded GDN checkpoint {self._gdn_ckpt_seq_len}"
                )
            tape_prefix = s0 - self._gdn_ckpt_seq_len
            b_cap = next((b for b in (2, 4, 6, 8, 16) if b >= m), 16)
            if s0 + b_cap <= self.max_seq_len:
                if tape_prefix + b_cap > self._gdn_tape_cap:
                    self._gdn_tape_len = tape_prefix
                    self._fold_gdn_tape()
                    tape_prefix = s0 - self._gdn_ckpt_seq_len
                if not self._verify_graph_uses_corrx0():
                    self._ensure_gdn_conv_synced(s0)
                r4_short = s0 < 512
                cap_h = bool(capture_hidden)
                tap_sig = tuple(sorted(self._resolve_tap_layers())) if cap_h else ()
                gkey = (b_cap, r4_short, cap_h, tap_sig)
                self._capture_gdn_verify_greedy_graph(
                    b_cap,
                    r4_short=r4_short,
                    capture_hidden=cap_h,
                    active_spec=active_spec,
                )
                if gkey in self._gdn_verify_greedy_graphs:
                    st_in = self._gdn_verify_greedy_inputs[gkey]
                    nb = self.device.type == "cuda"
                    max_p = self.max_seq_len - 1
                    if is_gpu_tree:
                        st_in["host_s0"][0] = s0
                        st_in["start_pos"].copy_(st_in["host_s0"], non_blocking=nb)
                        st_in["host_tl"][0] = tape_prefix
                        st_in["tape_len"].copy_(st_in["host_tl"], non_blocking=nb)
                        if st_in["last_tape_prefix"] != tape_prefix:
                            st_in["tape_write_idx"].copy_(st_in["arange_b"] + tape_prefix)
                            st_in["last_tape_prefix"] = tape_prefix
                        if m == b_cap:
                            st_in["token_ids"].view(-1).copy_(tok_g)
                            torch.add(pos_off_g.to(torch.long), s0, out=st_in["pos_vec"])
                            if s0 + b_cap > self.max_seq_len:
                                st_in["pos_vec"].clamp_(max=max_p)
                            st_in["tree_mask_bits"].copy_(mask_bits_g)
                            st_in["parent_idx"].copy_(parent_g)
                        else:
                            st_in["token_ids"][:, :m].copy_(raw_ids)
                            st_in["token_ids"][:, m:].copy_(raw_ids[:, :1].expand(1, b_cap - m))
                            st_in["pos_vec"][:m].copy_(
                                (pos_off_g.to(torch.long) + s0).clamp(max=max_p)
                            )
                            st_in["pos_vec"][m:].fill_(min(s0 + 1, max_p))
                            st_in["tree_mask_bits"][:m].copy_(mask_bits_g)
                            st_in["tree_mask_bits"][m:].fill_(1)
                            st_in["parent_idx"][:m].copy_(parent_g)
                            st_in["parent_idx"][m:].fill_(0)
                        st_in["last_tree_was_custom"] = True
                    else:
                        host_i64 = st_in["host_i64_pack"]
                        host_i64[b_cap] = s0
                        for j in range(m):
                            p_val = s0 + j
                            host_i64[b_cap + 1 + j] = p_val if p_val <= max_p else max_p
                        if m < b_cap:
                            pad_p = (s0 + 1) if (s0 + 1) <= max_p else max_p
                            for j in range(m, b_cap):
                                host_i64[b_cap + 1 + j] = pad_p
                        for j in range(b_cap):
                            host_i64[2 * b_cap + 1 + j] = tape_prefix + j
                        if raw_ids.device == self.device:
                            tok_dst = st_in["token_ids"]
                            if m == b_cap:
                                tok_dst.copy_(raw_ids)
                            else:
                                tok_dst[:, :m].copy_(raw_ids)
                                tok_dst[:, m:].copy_(raw_ids[:, :1].expand(1, b_cap - m))
                            st_in["i64_pack"][b_cap:].copy_(host_i64[b_cap:], non_blocking=nb)
                        else:
                            host_i64[:m].copy_(raw_ids[0])
                            if m < b_cap:
                                host_i64[m:b_cap].fill_(int(raw_ids[0, 0].item()))
                            st_in["i64_pack"].copy_(host_i64, non_blocking=nb)
                        st_in["last_tape_prefix"] = tape_prefix
                        host_i32 = st_in["host_i32_pack"]
                        host_i32[0] = tape_prefix
                        if st_in["last_chain_m"] != m or st_in["last_tree_was_custom"]:
                            host_i32[1 : 1 + m].copy_(st_in["chain_bits_cpu"][:m])
                            if m < b_cap:
                                host_i32[1 + m : 1 + b_cap].fill_(1)
                            host_i32[1 + b_cap : 1 + b_cap + m].copy_(
                                st_in["chain_parent_cpu"][:m]
                            )
                            if m < b_cap:
                                host_i32[1 + b_cap + m :].fill_(0)
                            st_in["i32_pack"].copy_(host_i32, non_blocking=nb)
                            st_in["last_chain_m"] = m
                            st_in["last_tree_was_custom"] = False
                        else:
                            st_in["i32_pack"][:1].copy_(host_i32[:1], non_blocking=nb)

                    self._gdn_verify_greedy_graphs[gkey].replay()
                    self._seq_len = s1
                    self._gdn_tape_len = tape_prefix + m
                    if self._uniform_kv is not None:
                        self._uniform_kv.seq_len = s1
                    for c in self._het_r4_caches:
                        c.seq_len = min(s1, c.max_seq_len)
                    if cap_h:
                        st_final, st_layers, st_pre = self._gdn_verify_greedy_taps[gkey]
                        self._last_hidden_tap = st_final[:, :m, :] if st_final is not None else None
                        self._last_pre_norm_hidden_tap = (
                            st_pre[:, :m, :] if st_pre is not None else None
                        )
                        if st_layers:
                            self._last_layer_taps = tuple(t[:, :m, :] for t in st_layers)
                        elif self._last_hidden_tap is not None:
                            self._last_layer_taps = (self._last_hidden_tap,)
                        else:
                            self._last_layer_taps = ()
                    return self._gdn_verify_greedy_argmax[gkey][:m]

        anc_arg = mask_bits_g if is_gpu_tree else None
        v_logits = self.verify_tokens(
            raw_ids,
            start_pos=s0,
            ancestor_mask=anc_arg,
            capture_hidden=capture_hidden,
        )[0]
        eff_v = self._infer_valid_vocab_size(active_spec)
        if eff_v is not None and 0 < eff_v < int(v_logits.shape[-1]):
            v_logits = v_logits[:, :eff_v]
        return torch.argmax(v_logits, dim=-1)

    def _capture_m_graph(self, m: int, *, capture_hidden: bool = False) -> None:
        m_i = int(m)
        cap_h = bool(capture_hidden)
        if m_i == 1 and not cap_h:
            self._capture_graph()
            return
        if not self.use_cuda_graph:
            return
        if self._gdn_rec_states:
            if self._can_capture_gdn_verify_graph() and m_i in (1, 2, 4, 6, 8, 16):
                self._capture_gdn_verify_graph(m_i, r4_short=True, capture_hidden=cap_h)
                if self.max_seq_len >= 512:
                    self._capture_gdn_verify_graph(m_i, r4_short=False, capture_hidden=cap_h)
            return
        if (
            self._pinned_embed_weight is not None
            or self._engram_engine is not None
            or self._has_mla_or_sparse_qsa
        ):
            return
        tap_set = self._resolve_tap_layers() if cap_h else None
        tap_sig = tuple(sorted(tap_set)) if tap_set is not None else ()
        mkey = (m_i, cap_h, tap_sig)
        if mkey in self._m_graphs:
            return
        allowed_m = (1, 2, 4, 6, 8) if cap_h else (2, 4, 6, 8)
        if m_i not in allowed_m or m_i >= self.max_seq_len:
            return
        saved = self._save_mutable_states()
        saved_seq = int(saved["seq_len"])
        cap_s0 = min(max(saved_seq, 0), max(0, self.max_seq_len - m_i))

        tok_in = torch.ones((1, m_i), dtype=torch.long, device=self.device)
        pos_in = torch.arange(cap_s0, cap_s0 + m_i, dtype=torch.long, device=self.device)
        seq_in = torch.arange(cap_s0 + 1, cap_s0 + m_i + 1, dtype=torch.long, device=self.device)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                with torch.no_grad():
                    self._decode_step_multi_body(
                        tok_in, pos_in, seq_in, capture_hidden=cap_h, tap_set=tap_set
                    )
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        final_tap_out: torch.Tensor | None = None
        layer_taps_out: tuple[torch.Tensor, ...] = ()
        pre_norm_tap_out: torch.Tensor | None = None
        with torch.cuda.graph(g):
            with torch.no_grad():
                body_out = self._decode_step_multi_body(
                    tok_in, pos_in, seq_in, capture_hidden=cap_h, tap_set=tap_set
                )
                if cap_h:
                    logits_out, final_tap_out, layer_taps_out, pre_norm_tap_out = body_out  # type: ignore[misc]
                else:
                    logits_out = body_out  # type: ignore[assignment]
        torch.cuda.synchronize(self.device)

        self._m_graphs[mkey] = g
        self._m_static_inputs[mkey] = {
            "token_ids": tok_in,
            "pos_vec": pos_in,
            "seq_len_vec": seq_in,
        }
        self._m_static_logits[mkey] = logits_out
        if cap_h:
            self._m_static_taps[mkey] = (final_tap_out, layer_taps_out, pre_norm_tap_out)
        self._restore_mutable_states(saved)

    def capture_cuda_graphs(self, widths: Sequence[int] = (1, 2, 4, 6, 8)) -> list[int]:
        """Capture single-stream CUDA Graphs for widths M in {1, 2, 4, 6, 8, 16} (GDN + Inkling)."""
        if not self.use_cuda_graph:
            return self.captured_graph_widths
        for w in widths:
            self._capture_m_graph(int(w))
        return self.captured_graph_widths

    def generate(
        self,
        prompt_or_ids: str | torch.Tensor | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        speculator: SpeculatorProtocol | None = None,
        max_draft_tokens: int | None = None,
        top_p: float = 1.0,
        speculative: str | SpeculatorProtocol | None = None,
        on_token: Any | None = None,
        stop_on_eos: bool = True,
    ) -> dict[str, Any]:
        if max_draft_tokens is not None and int(max_draft_tokens) < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens}")
        req_max_draft = 6 if max_draft_tokens is None else int(max_draft_tokens)

        active_spec: Any = speculator
        if active_spec is None and speculative is None and self._draft_router is not None:
            active_spec = self._draft_router
        if active_spec is None and speculative is not None:
            if isinstance(speculative, SpeculatorProtocol) or hasattr(speculative, "propose_route"):
                active_spec = speculative
            elif speculative in ("auto", "router", "native_mtp", "mtp"):
                if self._draft_router is None:
                    self._maybe_auto_attach_native_mtp()
                if self._draft_router is not None:
                    active_spec = self._draft_router
                elif speculative in ("native_mtp", "mtp"):
                    from .speculative import (
                        NativeMTPDrafter,
                        UnifiedSpeculatorRouter,
                        UnifiedSpeculatorRouterConfig,
                        _default_use_token_recycling_for_device,
                    )

                    mtp_d = NativeMTPDrafter.from_model(self.model) if self.model is not None else None
                    if mtp_d is None:
                        raise ValueError(
                            f"speculative={speculative!r} requested, but no NativeMTPDrafter "
                            "weights or mtp_drafter.safetensors checkpoint were found."
                        )
                    self._native_mtp_drafter = mtp_d
                    active_spec = UnifiedSpeculatorRouter(
                        config=UnifiedSpeculatorRouterConfig(
                            max_verify_len=min(16, max(2, req_max_draft + 1)),
                            enable_tier1_suffix=False,
                            use_token_recycling=False,
                            use_tree_verify=False,
                        ),
                        ar_drafter=mtp_d,
                    )
                    self._draft_router = active_spec
                else:
                    from .speculative import _make_default_auto_router

                    active_spec = _make_default_auto_router(
                        max_verify_len=min(16, max(2, req_max_draft + 1)),
                        model=self.model,
                        device=self.device,
                    )
            elif speculative == "suffix":
                from .speculative import UnifiedSpeculatorRouter, UnifiedSpeculatorRouterConfig

                active_spec = UnifiedSpeculatorRouter(
                    config=UnifiedSpeculatorRouterConfig(
                        max_verify_len=min(16, max(2, req_max_draft + 1)),
                        use_token_recycling=False,
                        use_tree_verify=False,
                    )
                )
            elif speculative in ("none", "off", "false", "0", ""):
                active_spec = None
            else:
                raise ValueError(f"unsupported speculative mode {speculative!r}")

        is_routed_spec = bool(
            active_spec is not None
            and hasattr(active_spec, "propose_route")
            and hasattr(active_spec, "verify_and_update")
        )
        if max_draft_tokens is None:
            spec_cfg = getattr(active_spec, "config", None) if is_routed_spec else None
            cfg_max_v = getattr(spec_cfg, "max_verify_len", None) if spec_cfg is not None else None
            eff_max_draft = max(1, int(cfg_max_v) - 1) if cfg_max_v is not None else 6
        else:
            eff_max_draft = int(max_draft_tokens)
        need_hidden_tap = bool(
            is_routed_spec
            and getattr(
                active_spec,
                "needs_hidden_tap",
                getattr(active_spec, "needs_hidden_states", False),
            )
        )
        if need_hidden_tap:
            tap_ids = getattr(active_spec, "target_layer_ids", None)
            if tap_ids is not None:
                self.set_tap_layers(tap_ids)

        if isinstance(prompt_or_ids, str):
            assert self.tokenizer is not None
            ids = self.tokenizer(prompt_or_ids, return_tensors="pt")["input_ids"].to(self.device)
        elif isinstance(prompt_or_ids, torch.Tensor):
            ids = prompt_or_ids.to(device=self.device, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(prompt_or_ids)], dtype=torch.long, device=self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits = self.prefill(ids, capture_hidden=need_hidden_tap)
        greedy = float(temperature) <= 0.0
        if greedy:
            first_tok_t = torch.argmax(logits[0], dim=-1)
            first_tok = int(first_tok_t.item())
        else:
            from ._sampling import _sample_next_token

            first_tok = _sample_next_token(logits[0], float(temperature), float(top_p))
            first_tok_t = torch.tensor(first_tok, dtype=torch.long, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_prefill = time.perf_counter()

        from ._sampling import _collect_eos_ids, _is_eos, _sample_next_token

        eos_id = (
            _collect_eos_ids(self.tokenizer, self.model)
            if (stop_on_eos and self.tokenizer is not None)
            else None
        )
        if _is_eos(first_tok, eos_id):
            return {
                "token_ids": [],
                "decode_tok_per_sec": 0.0,
                "prefill_sec": t_prefill - t0,
                "cuda_graph_active": self.cuda_graph_active,
                "screened_head_active": (
                    self._screened_head_index is not None or self._screened_bf16_lm_head is not None
                ),
                "captured_graph_widths": self.captured_graph_widths,
                "kv_compression_ratio": float(self.kv_compression_ratio)
                if hasattr(self, "kv_compression_ratio")
                else 1.0,
            }

        generated = [first_tok]
        if on_token is not None:
            on_token(first_tok)
        if max_new_tokens <= 1:
            return {
                "token_ids": generated,
                "decode_tok_per_sec": 0.0,
                "prefill_sec": t_prefill - t0,
                "cuda_graph_active": self.cuda_graph_active,
                "screened_head_active": (
                    self._screened_head_index is not None or self._screened_bf16_lm_head is not None
                ),
                "captured_graph_widths": self.captured_graph_widths,
                "kv_compression_ratio": float(self.kv_compression_ratio)
                if hasattr(self, "kv_compression_ratio")
                else 1.0,
            }

        use_fast_graph = (
            active_spec is None
            and greedy
            and self._engram_engine is None
            and self._pinned_embed_weight is None
        )
        use_greedy_graph = bool(
            use_fast_graph
            and float(temperature) == 0.0
            and self.use_cuda_graph
            and self._can_use_fused_greedy_argmax()
        )
        has_large_hd = any(
            isinstance(sp, _AttnLayerSpec) and sp.head_dim >= 256 for sp in self._specs
        )
        want_short = (self._seq_len + max_new_tokens < 512) and (not has_large_hd)
        if use_greedy_graph:
            if (not self._greedy_graph_captured) or (self._greedy_graph_r4_short != want_short):
                self._capture_greedy_graph(r4_short=want_short)
        elif use_fast_graph and self.use_cuda_graph and (
            (not self._graph_captured) or (self._graph_r4_short != want_short)
        ):
            self._capture_graph(r4_short=want_short)

        t_dec_start = time.perf_counter()
        if active_spec is not None:
            want_pre_norm_tap = self._want_pre_norm_hidden(active_spec)

            def _select_hidden_tap() -> torch.Tensor | None:
                if want_pre_norm_tap:
                    pre_h = getattr(self, "_last_pre_norm_hidden_tap", None)
                    if pre_h is not None:
                        return pre_h
                return getattr(self, "_last_hidden_tap", None)

            active_spec.reset()
            prompt_list = [int(t) for t in ids[0].detach().cpu().tolist()]
            if is_routed_spec:
                if need_hidden_tap:
                    active_spec.observe_tokens(
                        prompt_list + [first_tok],
                        hidden=_select_hidden_tap(),
                        target_features=getattr(self, "_last_layer_taps", None),
                        target_visits=getattr(self, "_last_layer_taps", None),
                    )
                else:
                    active_spec.observe_tokens(prompt_list + [first_tok])
                if hasattr(active_spec, "observe_logits") and prompt_list:
                    active_spec.observe_logits([prompt_list[-1]], logits)
            else:
                active_spec.observe_tokens(prompt_list + [first_tok])

            ver_accepts_uniq = False
            prop_accepts_tier_costs = False
            prop_accepts_gpu_tree = False
            if is_routed_spec:
                ver_fn = getattr(active_spec, "verify_and_update", None)
                prop_fn = getattr(active_spec, "propose_route", None)
                sig_key = (
                    type(active_spec),
                    getattr(ver_fn, "__code__", type(ver_fn)),
                    getattr(prop_fn, "__code__", type(prop_fn)),
                )
                sig_cache = getattr(type(self), "_routed_spec_sig_cache", None)
                if sig_cache is None:
                    sig_cache = {}
                    type(self)._routed_spec_sig_cache = sig_cache
                cached_sigs = sig_cache.get(sig_key)
                if cached_sigs is None:
                    try:
                        sig = inspect.signature(active_spec.verify_and_update)
                        ver_accepts_uniq = (
                            "unique_experts_observed" in sig.parameters
                            or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in sig.parameters.values()
                            )
                        )
                    except (TypeError, ValueError):
                        ver_accepts_uniq = True
                    try:
                        p_sig = inspect.signature(active_spec.propose_route)
                        has_varkw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in p_sig.parameters.values()
                        )
                        prop_accepts_tier_costs = (
                            "tier_cost_summary" in p_sig.parameters or has_varkw
                        )
                        prop_accepts_gpu_tree = (
                            "allow_gpu_tree" in p_sig.parameters or has_varkw
                        )
                    except (TypeError, ValueError):
                        prop_accepts_tier_costs = False
                        prop_accepts_gpu_tree = False
                    sig_cache[sig_key] = (
                        ver_accepts_uniq,
                        prop_accepts_tier_costs,
                        prop_accepts_gpu_tree,
                    )
                else:
                    ver_accepts_uniq, prop_accepts_tier_costs, prop_accepts_gpu_tree = cached_sigs

            is_cuda_dev = self.device.type == "cuda"
            can_fast_greedy_gdn = bool(
                greedy and self._gdn_rec_states and self._can_capture_gdn_verify_graph()
            )
            spec_cfg_rt = getattr(active_spec, "config", None) if is_routed_spec else None
            spec_tree_mode = bool(
                spec_cfg_rt is not None and getattr(spec_cfg_rt, "use_tree_verify", False)
            )
            spec_max_v = (
                int(getattr(spec_cfg_rt, "max_verify_len", 16))
                if spec_cfg_rt is not None
                else 16
            )
            gen_host_ids = getattr(self, "_gen_verify_host_ids", None)
            if gen_host_ids is None:
                gen_host_ids = torch.empty((1, 16), dtype=torch.long, pin_memory=is_cuda_dev)
                self._gen_verify_host_ids = gen_host_ids
            gen_dev_ids = getattr(self, "_gen_verify_dev_ids", None)
            if is_cuda_dev and (gen_dev_ids is None or gen_dev_ids.device != self.device):
                gen_dev_ids = torch.empty((1, 16), dtype=torch.long, device=self.device)
                self._gen_verify_dev_ids = gen_dev_ids
            gen_path_host = getattr(self, "_gen_path_host_ids", None)
            if gen_path_host is None:
                gen_path_host = torch.empty((16,), dtype=torch.long, pin_memory=is_cuda_dev)
                self._gen_path_host_ids = gen_path_host
            gen_path_dev = getattr(self, "_gen_path_dev_ids", None)
            if is_cuda_dev and (gen_path_dev is None or gen_path_dev.device != self.device):
                gen_path_dev = torch.empty((16,), dtype=torch.long, device=self.device)
                self._gen_path_dev_ids = gen_path_dev
            gen_path_i32_host = getattr(self, "_gen_path_i32_host_ids", None)
            if gen_path_i32_host is None:
                gen_path_i32_host = torch.empty((16,), dtype=torch.int32, pin_memory=is_cuda_dev)
                self._gen_path_i32_host_ids = gen_path_i32_host
            gen_path_i32_dev = getattr(self, "_gen_path_i32_dev_ids", None)
            if is_cuda_dev and (gen_path_i32_dev is None or gen_path_i32_dev.device != self.device):
                gen_path_i32_dev = torch.empty((16,), dtype=torch.int32, device=self.device)
                self._gen_path_i32_dev_ids = gen_path_i32_dev
            gen_path_i32_arange = getattr(self, "_gen_path_i32_arange", None)
            if is_cuda_dev and (gen_path_i32_arange is None or gen_path_i32_arange.device != self.device):
                gen_path_i32_arange = torch.arange(16, dtype=torch.int32, device=self.device)
                self._gen_path_i32_arange = gen_path_i32_arange

            direct_dflash_drafter: Any = None
            if (
                is_routed_spec
                and is_cuda_dev
                and getattr(active_spec, "ar_drafter", None) is None
            ):
                _blk_cand = getattr(active_spec, "block_drafter", None)
                if _blk_cand is not None and callable(
                    getattr(_blk_cand, "observe_direct_from_taps", None)
                ):
                    from .cuda_ext._ops_spec import has_gather_layer_taps_op

                    if has_gather_layer_taps_op():
                        direct_dflash_drafter = _blk_cand

            def _stage_verify_ids_2d(seq_ids: Sequence[int]) -> torch.Tensor:
                n_ids = len(seq_ids)
                if n_ids > 16:
                    return torch.tensor([list(seq_ids)], dtype=torch.long, device=self.device)
                for idx_j, val_j in enumerate(seq_ids):
                    gen_host_ids[0, idx_j] = int(val_j)
                h_slice = gen_host_ids[:, :n_ids]
                if is_cuda_dev:
                    assert gen_dev_ids is not None
                    d_slice = gen_dev_ids[:, :n_ids]
                    d_slice.copy_(h_slice, non_blocking=True)
                    return d_slice
                return h_slice

            def _stage_path_idx_1d(seq_ids: Sequence[int]) -> torch.Tensor:
                n_ids = len(seq_ids)
                if n_ids > 16:
                    return torch.tensor(list(seq_ids), dtype=torch.long, device=self.device)
                for idx_j, val_j in enumerate(seq_ids):
                    gen_path_host[idx_j] = int(val_j)
                h_slice = gen_path_host[:n_ids]
                if is_cuda_dev:
                    assert gen_path_dev is not None
                    d_slice = gen_path_dev[:n_ids]
                    d_slice.copy_(h_slice, non_blocking=True)
                    return d_slice
                return h_slice

            def _stage_path_idx_i32_1d(seq_ids: Sequence[int], is_contig: bool) -> torch.Tensor:
                n_ids = len(seq_ids)
                if is_contig and n_ids <= 16 and gen_path_i32_arange is not None:
                    return gen_path_i32_arange[:n_ids]
                if n_ids > 16:
                    return torch.tensor(list(seq_ids), dtype=torch.int32, device=self.device)
                for idx_j, val_j in enumerate(seq_ids):
                    gen_path_i32_host[idx_j] = int(val_j)
                h_slice = gen_path_i32_host[:n_ids]
                if is_cuda_dev:
                    assert gen_path_i32_dev is not None
                    d_slice = gen_path_i32_dev[:n_ids]
                    d_slice.copy_(h_slice, non_blocking=True)
                    return d_slice
                return h_slice

            cur_tok = first_tok
            while len(generated) < max_new_tokens and self._seq_len < self.max_seq_len:
                rem = max_new_tokens - len(generated)
                seq_avail = self.max_seq_len - self._seq_len - 1
                if spec_tree_mode and greedy and rem >= 2 and seq_avail >= 3:
                    eff_cap = max(eff_max_draft, spec_max_v - 1) if max_draft_tokens in (None, 7) else eff_max_draft
                    budget = min(eff_cap, seq_avail, 15)
                else:
                    budget = min(eff_max_draft, rem - 1, seq_avail, 15)
                routed_prop: Any = None
                if budget >= 1:
                    if is_routed_spec:
                        prop_kwargs: dict[str, Any] = {
                            "last_token": cur_tok,
                            "max_k": budget,
                            "temperature": float(temperature),
                            "top_p": float(top_p),
                        }
                        if prop_accepts_gpu_tree and can_fast_greedy_gdn:
                            prop_kwargs["allow_gpu_tree"] = True
                        if (
                            prop_accepts_tier_costs
                            and self._offload_engine is not None
                            and hasattr(self._offload_engine, "tier_cost_summary")
                        ):
                            prop_kwargs["tier_cost_summary"] = (
                                self._offload_engine.tier_cost_summary()
                            )
                        routed_prop = active_spec.propose_route(**prop_kwargs)
                        draft = routed_prop.draft_tokens
                    else:
                        draft, _ = active_spec.propose(cur_tok, budget)
                else:
                    draft = []

                skip_draft_kv = bool(
                    routed_prop is not None
                    and getattr(routed_prop, "skip_draft_kv_update", False)
                )
                gpu_tree_prop = (
                    getattr(routed_prop, "gpu_tree", None) if routed_prop is not None else None
                )

                if not draft and gpu_tree_prop is None:
                    start_p = self._seq_len
                    capture_step_tap = need_hidden_tap and (not skip_draft_kv)
                    if capture_step_tap:
                        step_logits = self.verify_tokens(
                            _stage_verify_ids_2d((cur_tok,)),
                            start_pos=start_p,
                            capture_hidden=True,
                        )[:, 0, :]
                    else:
                        step_logits = self.decode_one(cur_tok, start_p)
                    if is_routed_spec and hasattr(active_spec, "observe_logits"):
                        active_spec.observe_logits([cur_tok], step_logits)
                    if greedy:
                        nxt = int(torch.argmax(step_logits[0], dim=-1).item())
                    else:
                        nxt = _sample_next_token(step_logits[0], float(temperature), float(top_p))
                    if _is_eos(nxt, eos_id):
                        break
                    generated.append(nxt)
                    if on_token is not None:
                        on_token(nxt)
                    if is_routed_spec and capture_step_tap:
                        active_spec.observe_tokens(
                            [nxt],
                            hidden=_select_hidden_tap(),
                            target_features=getattr(self, "_last_layer_taps", None),
                            target_visits=getattr(self, "_last_layer_taps", None),
                        )
                    else:
                        active_spec.observe_tokens([nxt])
                    cur_tok = nxt
                    continue

                start_p = self._seq_len
                if is_routed_spec and routed_prop is not None:
                    capture_step_tap = need_hidden_tap and (not skip_draft_kv)
                    want_moe_telem = bool(
                        getattr(self, "collect_moe_telemetry", False)
                        or (ver_accepts_uniq and self._offload_engine is not None)
                    )
                    need_tr_logits = (
                        getattr(active_spec, "token_recycler", None) is not None
                        and (
                            (
                                getattr(active_spec, "block_drafter", None) is None
                                and getattr(active_spec, "ar_drafter", None) is None
                            )
                            or str(getattr(routed_prop, "source", "")).startswith("token_recycling")
                        )
                    )

                    if (
                        can_fast_greedy_gdn
                        and not want_moe_telem
                        and not need_tr_logits
                        and callable(getattr(active_spec, "record_verified_path", None))
                        and (gpu_tree_prop is not None or routed_prop.tree is None)
                    ):
                        gpu_acc_path_i32: torch.Tensor | None = None
                        did_gpu_direct_compact = False
                        did_gpu_direct_taps = False
                        if gpu_tree_prop is not None:
                            tok_g, _, _, par_g = gpu_tree_prop
                            m_t = int(tok_g.shape[0])
                            argm_g = self.verify_tokens_greedy(
                                gpu_tree_prop,
                                start_pos=start_p,
                                capture_hidden=capture_step_tap,
                                active_spec=active_spec,
                            )
                            from .cuda_ext import _ops_spec as _ops_spec_mod

                            use_gpu_accept = (
                                self.device.type == "cuda"
                                and m_t <= 32
                                and _ops_spec_mod.has_tree_accept_op()
                            )
                            if use_gpu_accept:
                                ta_bufs = self._tree_accept_bufs
                                if ta_bufs is None or ta_bufs[0].device != self.device:
                                    ta_bufs = (
                                        torch.empty((32,), dtype=torch.int32, device=self.device),
                                        torch.empty((32,), dtype=torch.long, device=self.device),
                                        torch.empty((3,), dtype=torch.long, device=self.device),
                                    )
                                    self._tree_accept_bufs = ta_bufs
                                acc_p_g, emit_g, meta_g = ta_bufs
                                n_keep_g_i32 = self._tree_accept_n_keep_i32
                                if n_keep_g_i32 is None or n_keep_g_i32.device != self.device:
                                    n_keep_g_i32 = torch.empty(
                                        (1,), dtype=torch.int32, device=self.device
                                    )
                                    self._tree_accept_n_keep_i32 = n_keep_g_i32
                                need_sync_n = 3 + 2 * m_t
                                packed_g = self._tree_accept_packed_gpu
                                if (
                                    packed_g is None
                                    or packed_g.device != self.device
                                    or packed_g.numel() < need_sync_n
                                ):
                                    packed_g = torch.empty(
                                        (max(67, need_sync_n),),
                                        dtype=torch.long,
                                        device=self.device,
                                    )
                                    self._tree_accept_packed_gpu = packed_g
                                host_packed_pinned = self._tree_accept_packed_host
                                if (
                                    host_packed_pinned is None
                                    or host_packed_pinned.numel() < need_sync_n
                                ):
                                    host_packed_pinned = torch.empty(
                                        (max(67, need_sync_n),),
                                        dtype=torch.long,
                                        pin_memory=True,
                                    )
                                    self._tree_accept_packed_host = host_packed_pinned
                                ev_accept = self._tree_accept_event
                                if ev_accept is None:
                                    ev_accept = torch.cuda.Event()
                                    self._tree_accept_event = ev_accept

                                _ops_spec_mod.tree_accept(
                                    tok_g,
                                    par_g,
                                    argm_g,
                                    m_t,
                                    out_acc_path_i32=acc_p_g[:m_t],
                                    out_emitted_i64=emit_g[:m_t],
                                    out_meta_i64=meta_g,
                                    out_packed_i64=packed_g[:need_sync_n],
                                    out_n_keep_i32=n_keep_g_i32,
                                )
                                host_packed_pinned[:need_sync_n].copy_(
                                    packed_g[:need_sync_n], non_blocking=True
                                )
                                ev_accept.record()

                                # Overlap GPU-direct KV/GDN commit and DFlash tap gather with D2H wait.
                                did_gpu_direct_compact = self._try_enqueue_compact_kv_path_dev(
                                    start_p, acc_p_g, n_keep_g_i32, m_t
                                )
                                if (
                                    capture_step_tap
                                    and direct_dflash_drafter is not None
                                    and m_t <= int(getattr(direct_dflash_drafter, "block_size", 0))
                                ):
                                    _pre_taps = getattr(self, "_last_layer_taps", None)
                                    if _pre_taps is not None:
                                        did_gpu_direct_taps = bool(
                                            direct_dflash_drafter.observe_direct_from_taps(
                                                _pre_taps,
                                                acc_p_g[:m_t],
                                                m_t,
                                                n_keep_dev=n_keep_g_i32,
                                                defer_ctx_len_update=True,
                                            )
                                        )

                                ev_accept.synchronize()
                                flat_vals = host_packed_pinned[:need_sync_n].tolist()
                                n_keep_g = int(flat_vals[0])
                                n_acc = int(flat_vals[1])
                                next_tok = int(flat_vals[2])
                                emitted = [int(v) for v in flat_vals[3 : 3 + n_keep_g]]
                                acc_idx = [int(v) for v in flat_vals[3 + m_t : 3 + m_t + n_keep_g]]
                                gpu_acc_path_i32 = acc_p_g[:n_keep_g]
                            else:
                                sync_buf = self._tree_sync_gpu
                                if (
                                    sync_buf is None
                                    or sync_buf.device != self.device
                                    or sync_buf.numel() < 3 * m_t
                                ):
                                    sync_buf = torch.empty((48,), dtype=torch.long, device=self.device)
                                    self._tree_sync_gpu = sync_buf
                                sync_buf[:m_t].copy_(tok_g)
                                sync_buf[m_t : 2 * m_t].copy_(par_g)
                                sync_buf[2 * m_t : 3 * m_t].copy_(argm_g)
                                flat_vals = sync_buf[: 3 * m_t].tolist()
                                tok_list = flat_vals[:m_t]
                                par_list = flat_vals[m_t : 2 * m_t]
                                argm_list = flat_vals[2 * m_t : 3 * m_t]
                                children_of: list[list[int]] = [[] for _ in range(m_t)]
                                for c_idx in range(1, m_t):
                                    p_idx = int(par_list[c_idx])
                                    if 0 <= p_idx < c_idx:
                                        children_of[p_idx].append(c_idx)
                                acc_idx = [0]
                                emitted = []
                                cur_node = 0
                                while True:
                                    pred_tok = int(argm_list[cur_node])
                                    matched_child = -1
                                    for c_idx in children_of[cur_node]:
                                        if int(tok_list[c_idx]) == pred_tok:
                                            matched_child = c_idx
                                            break
                                    emitted.append(pred_tok)
                                    if matched_child >= 0:
                                        acc_idx.append(matched_child)
                                        cur_node = matched_child
                                    else:
                                        break
                                n_acc = len(acc_idx) - 1
                                next_tok = emitted[-1]
                        else:
                            chain_seq = [cur_tok, *draft]
                            v_ids = _stage_verify_ids_2d(chain_seq)
                            argm_g = self.verify_tokens_greedy(
                                v_ids,
                                start_pos=start_p,
                                capture_hidden=capture_step_tap,
                                active_spec=active_spec,
                            )
                            argm_list = argm_g[: len(chain_seq)].tolist()
                            acc_idx = [0]
                            emitted = []
                            for step_j, d_tok in enumerate(draft):
                                pred_tok = int(argm_list[step_j])
                                emitted.append(pred_tok)
                                if pred_tok == int(d_tok):
                                    acc_idx.append(step_j + 1)
                                else:
                                    break
                            else:
                                emitted.append(int(argm_list[len(draft)]))
                            n_acc = len(acc_idx) - 1
                            next_tok = emitted[-1]

                        active_spec.record_verified_path(
                            n_acc,
                            acc_idx,
                            target_kv_len_before=start_p,
                        )
                        if did_gpu_direct_compact:
                            self._finish_compact_kv_path_dev(start_p, acc_idx)
                        else:
                            self.compact_kv_path(start_p, acc_idx)
                        hit_eos = False
                        for tok in emitted:
                            if _is_eos(tok, eos_id):
                                hit_eos = True
                                break
                            if len(generated) >= max_new_tokens:
                                break
                            generated.append(tok)
                            if on_token is not None:
                                on_token(tok)
                        if hit_eos:
                            break
                        if capture_step_tap:
                            n_keep = len(acc_idx)
                            last_h = _select_hidden_tap()
                            layer_taps = getattr(self, "_last_layer_taps", None)
                            is_contig_prefix = (
                                n_keep > 0 and all(acc_idx[i] == i for i in range(n_keep))
                            )
                            if n_keep > 0:
                                last_idx = acc_idx[-1]
                                if last_h is not None:
                                    kept_h = (
                                        last_h[:, :n_keep, :]
                                        if is_contig_prefix
                                        else last_h[:, last_idx : last_idx + 1, :]
                                    )
                                else:
                                    kept_h = None
                                used_direct_taps = False
                                if did_gpu_direct_taps:
                                    assert direct_dflash_drafter is not None
                                    direct_dflash_drafter.commit_direct_ctx_len(n_keep)
                                    used_direct_taps = True
                                elif (
                                    direct_dflash_drafter is not None
                                    and layer_taps is not None
                                    and n_keep <= int(getattr(direct_dflash_drafter, "block_size", 0))
                                ):
                                    path_i32 = (
                                        gpu_acc_path_i32
                                        if (gpu_acc_path_i32 is not None and not is_contig_prefix)
                                        else _stage_path_idx_i32_1d(acc_idx, is_contig_prefix)
                                    )
                                    used_direct_taps = bool(
                                        direct_dflash_drafter.observe_direct_from_taps(
                                            layer_taps, path_i32, n_keep
                                        )
                                    )
                                if used_direct_taps:
                                    kept_taps = None
                                elif layer_taps is not None:
                                    if is_contig_prefix:
                                        kept_taps = tuple(t[:, :n_keep, :] for t in layer_taps)
                                    else:
                                        path_t = _stage_path_idx_1d(acc_idx)
                                        kept_taps = tuple(
                                            t.index_select(1, path_t) for t in layer_taps
                                        )
                                else:
                                    kept_taps = None
                            else:
                                kept_h = last_h[:, :0, :] if last_h is not None else None
                                kept_taps = (
                                    tuple(t[:, :0, :] for t in layer_taps)
                                    if layer_taps is not None
                                    else None
                                )
                            active_spec.observe_tokens(
                                emitted,
                                hidden=kept_h,
                                target_features=kept_taps,
                                target_visits=kept_taps,
                            )
                        else:
                            active_spec.observe_tokens(emitted)
                        cur_tok = next_tok
                        continue

                    if routed_prop.tree is not None:
                        tree = routed_prop.tree
                        v_ids = tree.token_tensor(device=self.device)
                        self._schedule_offload_prefetch_for_verify(v_ids)
                        v_logits = self.verify_tokens(
                            v_ids,
                            start_pos=start_p,
                            ancestor_mask=tree.ancestor_mask,
                            capture_hidden=capture_step_tap,
                            collect_moe_telemetry=want_moe_telem,
                        )
                    else:
                        v_ids = _stage_verify_ids_2d([cur_tok, *draft])
                        self._schedule_offload_prefetch_for_verify(v_ids)
                        v_logits = self.verify_tokens(
                            v_ids,
                            start_pos=start_p,
                            ancestor_mask=None,
                            capture_hidden=capture_step_tap,
                            collect_moe_telemetry=want_moe_telem,
                        )

                    ver_kwargs: dict[str, Any] = {
                        "target_kv_len_before": start_p,
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "anchor_token": cur_tok,
                    }
                    if ver_accepts_uniq:
                        ver_kwargs["unique_experts_observed"] = self._last_verify_unique_experts
                    ver = active_spec.verify_and_update(
                        routed_prop,
                        v_logits[0],
                        **ver_kwargs,
                    )
                    self.compact_kv_path(start_p, ver.accepted_path_indices)
                    emitted = list(ver.emitted_tokens)
                    hit_eos = False
                    for tok in emitted:
                        if _is_eos(tok, eos_id):
                            hit_eos = True
                            break
                        if len(generated) >= max_new_tokens:
                            break
                        generated.append(tok)
                        if on_token is not None:
                            on_token(tok)
                    if hit_eos:
                        break
                    if capture_step_tap:
                        acc_idx = [int(idx_v) for idx_v in ver.accepted_path_indices]
                        n_keep = len(acc_idx)
                        last_h = _select_hidden_tap()
                        layer_taps = getattr(self, "_last_layer_taps", None)
                        is_contig_prefix = (
                            n_keep > 0 and all(acc_idx[i] == i for i in range(n_keep))
                        )
                        if n_keep > 0:
                            last_idx = acc_idx[-1]
                            if last_h is not None:
                                kept_h = (
                                    last_h[:, :n_keep, :]
                                    if is_contig_prefix
                                    else last_h[:, last_idx : last_idx + 1, :]
                                )
                            else:
                                kept_h = None
                            used_direct_taps = False
                            if (
                                direct_dflash_drafter is not None
                                and layer_taps is not None
                                and n_keep <= int(getattr(direct_dflash_drafter, "block_size", 0))
                            ):
                                path_i32 = _stage_path_idx_i32_1d(acc_idx, is_contig_prefix)
                                used_direct_taps = bool(
                                    direct_dflash_drafter.observe_direct_from_taps(
                                        layer_taps, path_i32, n_keep
                                    )
                                )
                            if used_direct_taps:
                                kept_taps = None
                            elif layer_taps is not None:
                                if is_contig_prefix:
                                    kept_taps = tuple(t[:, :n_keep, :] for t in layer_taps)
                                else:
                                    path_t = _stage_path_idx_1d(acc_idx)
                                    kept_taps = tuple(t.index_select(1, path_t) for t in layer_taps)
                            else:
                                kept_taps = None
                        else:
                            kept_h = last_h[:, :0, :] if last_h is not None else None
                            kept_taps = (
                                tuple(t[:, :0, :] for t in layer_taps)
                                if layer_taps is not None
                                else None
                            )
                        active_spec.observe_tokens(
                            emitted,
                            hidden=kept_h,
                            target_features=kept_taps,
                            target_visits=kept_taps,
                        )
                    else:
                        active_spec.observe_tokens(emitted)
                    cur_tok = ver.next_token
                    continue

                verify_ids = _stage_verify_ids_2d([cur_tok, *draft])
                self._schedule_offload_prefetch_for_verify(verify_ids)
                v_logits = self.verify_tokens(verify_ids, start_pos=start_p)
                tgt_toks = torch.argmax(v_logits[0], dim=-1).detach().cpu().tolist()
                n_acc = 0
                while n_acc < len(draft) and tgt_toks[n_acc] == draft[n_acc]:
                    n_acc += 1
                bonus = int(tgt_toks[n_acc])
                new_len = start_p + 1 + n_acc
                self.crop(new_len)
                emitted = draft[:n_acc] + [bonus]
                active_spec.on_verify(n_acc, new_len)
                hit_eos = False
                for tok in emitted:
                    if _is_eos(tok, eos_id):
                        hit_eos = True
                        break
                    if len(generated) >= max_new_tokens:
                        break
                    generated.append(tok)
                    if on_token is not None:
                        on_token(tok)
                if hit_eos:
                    break
                active_spec.observe_tokens(emitted)
                cur_tok = bonus
        elif use_fast_graph and (
            (use_greedy_graph and self._greedy_graph_captured and self._greedy_next_token is not None)
            or (self._graph_captured and self._static_next_token is not None)
        ):
            if self._gdn_tape_len > 0:
                self._fold_gdn_tape()
            self._ensure_gdn_conv_synced(self._seq_len)
            if use_greedy_graph and self._greedy_graph_captured and self._greedy_next_token is not None:
                active_graph = self._greedy_graph
                active_next_tok = self._greedy_next_token
                active_has_advance = self._greedy_has_step_advance
            else:
                active_graph = self._graph
                active_next_tok = self._static_next_token
                active_has_advance = self._graph_has_step_advance
            assert active_graph is not None and active_next_tok is not None
            n_steps = max_new_tokens - 1
            self._ensure_sparse_mla_blocks(min(self.max_seq_len, self._seq_len + n_steps))
            if self._pin_tok_bufs is None:
                self._pin_tok_bufs = [
                    torch.empty((1,), dtype=torch.long, pin_memory=True),
                    torch.empty((1,), dtype=torch.long, pin_memory=True),
                ]
            if self._pin_tok_evs is None:
                self._pin_tok_evs = [torch.cuda.Event(), torch.cuda.Event()]
            pin_bufs = self._pin_tok_bufs
            evs = self._pin_tok_evs
            self._static_token_id.copy_(first_tok_t.view(1, 1), non_blocking=True)
            pos = self._seq_len
            self._static_pos.fill_(pos)
            self._static_seq_len.fill_(pos + 1)
            active_graph.replay()
            self._seq_len = pos + 1
            if self._uniform_kv is not None:
                self._uniform_kv.seq_len = self._seq_len
            pin_bufs[0].copy_(active_next_tok, non_blocking=True)
            evs[0].record()

            for step in range(n_steps):
                cur_slot = step & 1
                nxt_slot = cur_slot ^ 1
                has_next = (step + 1 < n_steps) and (self._seq_len < self.max_seq_len)
                if has_next:
                    pos = self._seq_len
                    if not active_has_advance:
                        self._static_token_id.copy_(active_next_tok.view(1, 1), non_blocking=True)
                        self._static_pos.fill_(pos)
                        self._static_seq_len.fill_(pos + 1)
                    active_graph.replay()
                    self._seq_len = pos + 1
                    if self._uniform_kv is not None:
                        self._uniform_kv.seq_len = self._seq_len
                    pin_bufs[nxt_slot].copy_(active_next_tok, non_blocking=True)
                    evs[nxt_slot].record()
                evs[cur_slot].synchronize()
                tok_val = int(pin_bufs[cur_slot].item())
                if _is_eos(tok_val, eos_id):
                    break
                generated.append(tok_val)
                if on_token is not None:
                    on_token(tok_val)
            self._gdn_ckpt_seq_len = self._seq_len
            self._gdn_conv_seq_len = self._seq_len
            if self._gdn_rec_states:
                self._gdn_ckpt_dirty_from_m1 = True
            self._gdn_conv_dirty_from_ckpt = False
            self._sync_sparse_mla_host_seq_len(self._seq_len, seq_id=0)
        elif float(temperature) == 0.0 and (
            self._screened_head_index is not None or self._screened_bf16_lm_head is not None
        ):
            cur_tok = first_tok
            for _ in range(max_new_tokens - 1):
                if self._seq_len >= self.max_seq_len:
                    break
                cur_tok = self.decode_one_greedy(cur_tok, self._seq_len)
                if _is_eos(cur_tok, eos_id):
                    break
                generated.append(cur_tok)
                if on_token is not None:
                    on_token(cur_tok)
        else:
            cur_tok = first_tok
            for _ in range(max_new_tokens - 1):
                if self._seq_len >= self.max_seq_len:
                    break
                step_logits = self.decode_one(cur_tok, self._seq_len)
                if greedy:
                    cur_tok = int(torch.argmax(step_logits[0], dim=-1).item())
                else:
                    cur_tok = _sample_next_token(step_logits[0], float(temperature), float(top_p))
                if _is_eos(cur_tok, eos_id):
                    break
                generated.append(cur_tok)
                if on_token is not None:
                    on_token(cur_tok)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_dec_end = time.perf_counter()
        dec_tokens = max(0, len(generated) - 1)
        dec_tps = dec_tokens / max(t_dec_end - t_dec_start, 1e-9)
        return {
            "token_ids": generated,
            "decode_tok_per_sec": dec_tps,
            "prefill_sec": t_prefill - t0,
            "cuda_graph_active": self.cuda_graph_active,
            "screened_head_active": (
                self._screened_head_index is not None or self._screened_bf16_lm_head is not None
            ),
            "captured_graph_widths": self.captured_graph_widths,
            "kv_compression_ratio": float(self.kv_compression_ratio)
            if hasattr(self, "kv_compression_ratio")
            else 1.0,
        }
