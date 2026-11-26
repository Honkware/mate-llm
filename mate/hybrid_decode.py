"""CUDA-Graph-safe hybrid single-stream decode runner for modern 2026 architectures.

Supports:
  1. Qwen3.5 / Qwen3.8 hybrid Gated DeltaNet + Gated Full Attention
     (e.g., ``Qwen/Qwen3.8-27B``, ``Qwen/Qwen3.5-9B`` via ``Qwen3_5ForCausalLM``)
     with fused ``mate_cuda_causal_conv1d_update`` + ``mate_cuda_gdn_decode_step``,
     ``FusedTrellisProjection``, partial RoPE, and E8 v3 or FP16 full-attention KV.
  2. Gemma 4 Unified hybrid Sliding + Global Attention
     (e.g., ``google/gemma-4-12B-it`` via ``Gemma4UnifiedForCausalLM``)
     with heterogeneous head dims (256 sliding / 512 global), ``k_eq_v``,
     scale-less ``v_norm``, ``layer_scalar``, and ``final_logit_softcapping``.
"""
from __future__ import annotations

import inspect
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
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
    conv1d_gdn_ab_decode_step_fwht_i8,
    gdn_replay_fold_h2_fp8,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_fwht_i8,
    gdn_tree_verify_ref,
    has_conv1d_gdn_ab_decode_step_fwht_i8,
    precompute_ab_rot_i8,
)
from .fused_proj import FusedTrellisProjection
from .linear import TrellisLinear, maybe_pack_fp16_tile_scales
from .static_kv import StaticE8KVCache, StaticFP16KVCache, StaticR4KVCache


@dataclass
class LoopExecutionConfig:
    """Thin looped-transformer execution config (Inkling-2-Mini / Ouro / Huginn)."""

    loop_start: int = 0
    loop_end: int = 0
    num_loops: int = 1
    use_d_rel: bool = False
    use_sconv: bool = False
    residual_quant_loop_kv: bool = False

    @classmethod
    def from_model_config(
        cls,
        cfg: Any,
        num_layers: int,
        override: "LoopExecutionConfig | dict[str, Any] | None" = None,
    ) -> "LoopExecutionConfig | None":
        if isinstance(override, cls):
            return override
        raw = override if isinstance(override, dict) else getattr(cfg, "loop_config", None)
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            num_loops = int(raw.get("num_loops", raw.get("loops", 1)))
            if num_loops <= 1:
                return None
            l_start = int(raw.get("loop_start", raw.get("start_layer", 0)))
            l_end = int(raw.get("loop_end", raw.get("end_layer", num_layers)))
            return cls(
                loop_start=max(0, min(l_start, num_layers)),
                loop_end=max(l_start, min(l_end, num_layers)),
                num_loops=num_loops,
                use_d_rel=bool(raw.get("use_d_rel", raw.get("d_rel", False))),
                use_sconv=bool(raw.get("use_sconv", raw.get("sconv", False))),
                residual_quant_loop_kv=bool(raw.get("residual_quant_loop_kv", False)),
            )
        num_loops_attr = getattr(cfg, "num_loops", getattr(cfg, "num_recurrent_steps", 1))
        if isinstance(num_loops_attr, int) and num_loops_attr > 1:
            l_start = int(getattr(cfg, "loop_start", 0))
            l_end = int(getattr(cfg, "loop_end", num_layers))
            return cls(
                loop_start=max(0, min(l_start, num_layers)),
                loop_end=max(l_start, min(l_end, num_layers)),
                num_loops=num_loops_attr,
                use_d_rel=bool(getattr(cfg, "use_d_rel", False)),
                use_sconv=bool(getattr(cfg, "use_sconv", False)),
                residual_quant_loop_kv=bool(getattr(cfg, "residual_quant_loop_kv", False)),
            )
        return None


def _residual_quant_2b_delta(base_kv: torch.Tensor, cur_kv: torch.Tensor) -> torch.Tensor:
    """2-bit symmetric inter-loop ResidualQuant delta compression: base + Q2(cur - base)."""
    delta = (cur_kv - base_kv).to(torch.float32)
    scale = delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 1.5
    # 4 symmetric levels {-1.5, -0.5, +0.5, +1.5}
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
    mask_cpu = tree_mask.detach().cpu()
    parents: list[int] = []
    for i in range(m):
        p = -1
        for j in range(i - 1, -1, -1):
            if bool(mask_cpu[i, j].item()):
                p = j
                break
        parents.append(p)
    parent_idx = torch.tensor(parents, device=device, dtype=torch.int32)
    return tree_mask, parent_idx, depths


def is_hybrid_supported_model(model: Any) -> bool:
    """Return True for Qwen3.5/3.8 (GDN), Gemma4Unified, or Inkling-2-Mini looped models."""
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
    if any(k in mtype for k in ("qwen3_5", "gemma4", "inkling", "ouro", "huginn")):
        return True
    if getattr(cfg, "loop_config", None) is not None:
        return True
    num_loops = getattr(cfg, "num_loops", 1)
    if isinstance(num_loops, int) and num_loops > 1:
        return True
    first = layers[0]
    return hasattr(first, "linear_attn") or hasattr(first, "layer_scalar") or hasattr(first, "sconv")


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
    qkvz_fused: FusedTrellisProjection | None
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
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module
    gate_up_fused: FusedTrellisProjection | None
    act_fn: Any
    is_silu: bool
    down_is_trellis: bool
    raw_linear_attn: nn.Module
    ab_w_rot_i8: torch.Tensor | None = None  # [num_v_heads, 2, hidden_size] int8
    ab_row_sc: torch.Tensor | None = None  # [num_v_heads, 2] float32
    ab_subspace_dim: int = 0


def _extract_scaleless_rmsnorm_eps(norm: nn.Module | None, head_dim: int, device: torch.device, dtype: torch.dtype) -> float | None:
    """Detect weightless RMSNorm (e.g. Gemma 4 v_norm) and return eps."""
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
    q_proj: nn.Module
    k_proj: nn.Module | None
    v_proj: nn.Module | None
    o_proj: nn.Module
    qkv_fused: FusedTrellisProjection | None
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
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module
    gate_up_fused: FusedTrellisProjection | None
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


class HybridFastDecodeRunner:
    """CUDA-Graph-accelerated runner for Qwen3.5/3.8, Gemma 4, and Inkling-2-Mini looped models."""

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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.e8_rate = e8_rate
        self.r4_rate = r4_rate
        self.seed = int(seed)
        self.replay_window = max(1, int(replay_window))
        self.gdn_state_fp8 = bool(gdn_state_fp8)
        self.pace_clip_alpha = float(pace_clip_alpha)
        self.pin_embed_tokens = bool(pin_embed_tokens)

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

        gdn_st_arg = str(gdn_state_dtype).strip().lower()
        if gdn_st_arg == "auto":
            gdn_st_env = os.environ.get("MATE_GDN_STATE_DTYPE", "").strip().lower()
            if gdn_st_env:
                gdn_st_arg = gdn_st_env
        if self.gdn_state_fp8:
            self._gdn_state_dtype = torch.float32
        elif gdn_st_arg in ("bf16", "bfloat16"):
            self._gdn_state_dtype = torch.bfloat16
        elif gdn_st_arg in ("fp32", "float32"):
            self._gdn_state_dtype = torch.float32
        elif gdn_st_arg == "auto":
            self._gdn_state_dtype = (
                torch.bfloat16 if self.device.type == "cuda" else torch.float32
            )
        else:
            raise ValueError(
                f"unsupported gdn_state_dtype={gdn_state_dtype!r} (expected 'auto', 'fp32', or 'bf16')"
            )
        self.gdn_state_dtype = self._gdn_state_dtype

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
        self._sconv_states: dict[tuple[int, int], torch.Tensor] = {}
        self._loop_base_k: dict[int, torch.Tensor] = {}
        self._loop_base_v: dict[int, torch.Tensor] = {}

        # Track attention layer geometries to see if a uniform E8 cache applies (Qwen3.8)
        # or heterogeneous per-layer FP16/sliding caches are needed (Gemma4).
        attn_geoms: list[tuple[int, int, int | None]] = []

        for idx, layer in enumerate(backbone.layers):
            mlp = layer.mlp
            gu_fused: FusedTrellisProjection | None = None
            if fuse_projections:
                gu_sibs = (mlp.gate_proj, mlp.up_proj)
                if FusedTrellisProjection.can_fuse(gu_sibs, require_shared_signs=True):
                    gu_fused = FusedTrellisProjection.from_trellis_linears(gu_sibs)

            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn
                qkvz_fused: FusedTrellisProjection | None = None
                if fuse_projections:
                    sibs = (la.in_proj_qkv, la.in_proj_z)
                    if FusedTrellisProjection.can_fuse(sibs, require_shared_signs=True):
                        qkvz_fused = FusedTrellisProjection.from_trellis_linears(sibs)
                # Fuse tiny BF16 in_proj_a + in_proj_b weights into [2*nv, H]
                wa = la.in_proj_a.weight.detach().to(device=self.device, dtype=self.dtype)
                wb = la.in_proj_b.weight.detach().to(device=self.device, dtype=self.dtype)
                ab_w = torch.cat([wa, wb], dim=0).contiguous()
                ab_out_buf = torch.empty((1, ab_w.shape[0]), dtype=self.dtype, device=self.device)

                # Precompute orthogonal-FWHT-rotated per-row INT8 in_proj_ab [H_v, 2, H]
                # so decode fuses in_proj_ab into GDN prologue idle warps using x_i8/x_sc.
                ab_w_rot_i8: torch.Tensor | None = None
                ab_row_sc: torch.Tensor | None = None
                ab_subspace_dim: int = 0
                ab_hidden = int(ab_w.shape[1])
                if (
                    qkvz_fused is not None
                    and qkvz_fused.shared_signs
                    and qkvz_fused.padded_in == ab_hidden
                    and qkvz_fused.subspace_dim in (64, 128)
                    and ab_hidden > 0
                    and (ab_hidden % 128 == 0)
                    and getattr(la.in_proj_a, "bias", None) is None
                    and getattr(la.in_proj_b, "bias", None) is None
                ):
                    ab_w_rot_i8, ab_row_sc = precompute_ab_rot_i8(
                        ab_w,
                        qkvz_fused.signs_in,
                        int(la.num_v_heads),
                        int(qkvz_fused.subspace_dim),
                    )
                    ab_subspace_dim = int(qkvz_fused.subspace_dim)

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
                        out_is_trellis=isinstance(la.out_proj, TrellisLinear),
                        num_k_heads=int(la.num_k_heads),
                        num_v_heads=int(la.num_v_heads),
                        head_k_dim=int(la.head_k_dim),
                        head_v_dim=int(la.head_v_dim),
                        conv_dim=int(la.conv_dim),
                        conv_kernel_size=int(la.conv_kernel_size),
                        gate_proj=mlp.gate_proj,
                        up_proj=mlp.up_proj,
                        down_proj=mlp.down_proj,
                        gate_up_fused=gu_fused,
                        act_fn=mlp.act_fn,
                        is_silu=_is_silu_activation(mlp.act_fn),
                        down_is_trellis=isinstance(mlp.down_proj, TrellisLinear),
                        raw_linear_attn=la,
                        ab_w_rot_i8=ab_w_rot_i8,
                        ab_row_sc=ab_row_sc,
                        ab_subspace_dim=ab_subspace_dim,
                    )
                )
            else:
                attn = layer.self_attn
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

                ltype = str(layer_types[idx]) if isinstance(layer_types, (list, tuple)) and idx < len(layer_types) else None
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

                qkv_fused: FusedTrellisProjection | None = None
                if fuse_projections:
                    if not k_eq_v and attn.k_proj is not None and attn.v_proj is not None:
                        sibs = (attn.q_proj, attn.k_proj, attn.v_proj)
                        if FusedTrellisProjection.can_fuse(sibs, require_shared_signs=True):
                            qkv_fused = FusedTrellisProjection.from_trellis_linears(sibs)
                    elif k_eq_v and attn.k_proj is not None:
                        sibs = (attn.q_proj, attn.k_proj)
                        if FusedTrellisProjection.can_fuse(sibs, require_shared_signs=True):
                            qkv_fused = FusedTrellisProjection.from_trellis_linears(sibs)

                pre_ffn = getattr(layer, "pre_feedforward_layernorm", None)
                post_ffn = getattr(layer, "post_feedforward_layernorm", None)
                has_gemma_norms = callable(pre_ffn) and callable(post_ffn)
                ls = getattr(layer, "layer_scalar", None)
                layer_scalar = ls.detach().to(device=self.device, dtype=self.dtype) if isinstance(ls, torch.Tensor) else None

                kv_slot = len(attn_geoms)
                attn_geoms.append((num_kv_heads, head_dim, sliding_window))

                post_attn_p = _extract_rmsnorm_params(layer.post_attention_layernorm)
                post_ffn_p = _extract_rmsnorm_params(post_ffn) if has_gemma_norms else None
                q_np = _extract_rmsnorm_params(getattr(attn, "q_norm", None))
                k_np = _extract_rmsnorm_params(getattr(attn, "k_norm", None))
                v_n_eps = _extract_scaleless_rmsnorm_eps(
                    getattr(attn, "v_norm", None), head_dim, self.device, self.dtype
                )
                o_is_trellis = isinstance(attn.o_proj, TrellisLinear)
                skip_o_fwht = False
                if (
                    o_is_trellis
                    and not has_attn_gate
                    and head_dim in (64, 128)
                    and attn.o_proj.subspace_dim == head_dim
                    and attn.o_proj.padded_in == num_heads * head_dim
                    and hasattr(attn.o_proj, "signs_in")
                    and isinstance(attn.o_proj.signs_in, torch.Tensor)
                ):
                    skip_o_fwht = bool(torch.all(attn.o_proj.signs_in == 1).item())

                self._specs.append(
                    _AttnLayerSpec(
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
                        gate_proj=mlp.gate_proj,
                        up_proj=mlp.up_proj,
                        down_proj=mlp.down_proj,
                        gate_up_fused=gu_fused,
                        act_fn=mlp.act_fn,
                        is_silu=_is_silu_activation(mlp.act_fn),
                        is_gelu_tanh=_is_gelu_tanh_activation(mlp.act_fn),
                        down_is_trellis=isinstance(mlp.down_proj, TrellisLinear),
                        o_is_trellis=o_is_trellis,
                        skip_o_fwht=skip_o_fwht,
                        d_rel=getattr(attn, "d_rel", getattr(attn, "rel_pos_bias", None)),
                        sconv=getattr(layer, "sconv", None),
                    )
                )

        # Build execution schedule: (spec_idx, loop_iter).
        # Standard non-looped models execute [(0, 0), ..., (L-1, 0)].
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

        # Map each scheduled (attn_layer_idx, loop_iter) to a dedicated KV slot.
        self._loop_kv_slot_map: dict[tuple[int, int], int] = {}
        scheduled_attn_geoms: list[tuple[int, int, int | None]] = []
        for s_idx, l_iter in self._exec_schedule:
            sp = self._specs[s_idx]
            if isinstance(sp, _AttnLayerSpec):
                slot_id = len(scheduled_attn_geoms)
                self._loop_kv_slot_map[(s_idx, l_iter)] = slot_id
                scheduled_attn_geoms.append((sp.num_kv_heads, sp.head_dim, sp.sliding_window))
                if sp.sconv is not None and isinstance(sp.sconv, nn.Conv1d):
                    sc_ch = int(sp.sconv.in_channels)
                    sc_k = int(sp.sconv.kernel_size[0])
                    self._sconv_states[(s_idx, l_iter)] = torch.zeros(
                        (1, sc_ch, sc_k), dtype=self.dtype, device=self.device
                    )
        attn_geoms = scheduled_attn_geoms if scheduled_attn_geoms else attn_geoms

        # Allocate KV cache for attention layers.
        # Uniform full-attention layers (e.g. Qwen3.8-27B's 16 full layers, D=256) use R4KV, E8 v3, or FP16.
        # Heterogeneous sliding+global layers (e.g. Gemma4-12B, D=256 sliding + D=512 global)
        # use grouped StaticR4KVCaches on CUDA when kv_mode == "r4kv" (with ring-buffer cap=sliding_window),
        # or static per-layer FP16 caches otherwise.
        self._uniform_kv: StaticR4KVCache | StaticE8KVCache | StaticFP16KVCache | None = None
        self._het_r4_caches: list[StaticR4KVCache] = []
        self._het_k_bufs: list[torch.Tensor] = []
        self._het_v_bufs: list[torch.Tensor] = []
        self._het_caps: list[int] = []
        self._het_aranges: list[torch.Tensor] = []

        unique_geoms = set(attn_geoms)
        is_looped = self.loop_config is not None and self.loop_config.num_loops > 1
        if len(unique_geoms) == 1 and attn_geoms[0][2] is None:
            n_kvh, hd, _ = attn_geoms[0]
            if kv_mode == "r4kv" and hd in (64, 128, 256, 512) and not is_looped:
                self._uniform_kv = StaticR4KVCache(
                    num_layers=len(attn_geoms),
                    n_kv_heads=n_kvh,
                    head_dim=hd,
                    max_seq_len=self.max_seq_len,
                    rate=r4_rate,
                    device=self.device,
                    dtype=self.dtype,
                )
            elif kv_mode == "e8" and hd <= 256 and not is_looped:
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
            and not is_looped
            and self.device.type == "cuda"
            and cuda_ext.is_available()
            and attn_geoms
            and all(hd in (64, 128, 256, 512) for _, hd, _ in attn_geoms)
        ):
            # Group heterogeneous attention layers by (n_kv_heads, head_dim, cap)
            group_specs: dict[tuple[int, int, int], list[_AttnLayerSpec]] = {}
            for sp in self._specs:
                if isinstance(sp, _AttnLayerSpec):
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
        else:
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
        self._r4_fused_has_skip_o_fwht = (
            "skip_o_fwht"
            in inspect.signature(StaticR4KVCache.fused_qk_norm_rope_pack_and_attend).parameters
        )
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda" and not is_looped)

        self._static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_seq_len = torch.ones((1,), dtype=torch.long, device=self.device)
        self._static_logits: torch.Tensor | None = None
        self._static_next_token: torch.Tensor | None = None
        self._graph: Any = None
        self._graph_captured: bool = False
        self._graph_has_step_advance: bool = False
        self._greedy_graph: Any = None
        self._greedy_graph_captured: bool = False
        self._greedy_next_token: torch.Tensor | None = None
        self._greedy_has_step_advance: bool = False

    @property
    def cuda_graph_active(self) -> bool:
        return bool(self._graph_captured or self._greedy_graph_captured)

    def reset_cache(self) -> None:
        self._seq_len = 0
        self._gdn_ckpt_seq_len = 0
        self._gdn_tape_len = 0
        if self._uniform_kv is not None:
            self._uniform_kv.reset()
        for c in self._het_r4_caches:
            c.reset()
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
        self._loop_base_k.clear()
        self._loop_base_v.clear()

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

    def _restore_gdn_conv_from_ckpt(self, tape_len: int) -> None:
        """Reconstruct GDN conv_state at _gdn_ckpt_seq_len + tape_len in O(K)."""
        for spec in self._specs:
            if not isinstance(spec, _GDNLayerSpec):
                continue
            idx = spec.layer_idx
            ksz = spec.conv_kernel_size
            base_conv = self._gdn_ckpt_conv_states[idx]
            if tape_len <= 0:
                conv_lin = base_conv.clone()
            else:
                raw_tail = self._gdn_tape_qkv_raw[idx][:, :tape_len, :].transpose(1, 2)  # [1, C, tape_len]
                if tape_len >= ksz:
                    conv_lin = raw_tail[:, :, -ksz:].contiguous()
                else:
                    conv_lin = torch.cat([base_conv[:, :, tape_len:], raw_tail], dim=-1).contiguous()
            if self._spec_uses_fused_conv_gdn(spec):
                shift = (self._gdn_ckpt_seq_len + tape_len) % ksz
                if shift != 0:
                    conv_lin = torch.roll(conv_lin, shifts=shift, dims=-1)
            self._gdn_conv_states[idx].copy_(conv_lin)

    def _fold_gdn_tape(self) -> None:
        """Fold committed pending ReplaySSM tape into GDN checkpoints (FP8 or FP32)."""
        w_valid = int(self._gdn_tape_len)
        if w_valid <= 0:
            return
        tape_len_t = torch.tensor([w_valid], dtype=torch.int32, device=self.device)
        for spec in self._specs:
            if not isinstance(spec, _GDNLayerSpec):
                continue
            idx = spec.layer_idx
            tqkv = self._gdn_tape_qkv[idx][:, :w_valid, :]
            ta = self._gdn_tape_a[idx][:, :w_valid, :]
            tb = self._gdn_tape_b[idx][:, :w_valid, :]
            if self.gdn_state_fp8:
                gdn_replay_fold_h2_fp8(
                    tqkv,
                    ta,
                    tb,
                    spec.A_log,
                    spec.dt_bias,
                    self._gdn_rec_states_fp8[idx],
                    self._gdn_rec_scales[idx],
                    tape_len_t,
                    spec.num_k_heads,
                    spec.num_v_heads,
                    pace_clip_alpha=self.pace_clip_alpha,
                )
            else:
                rec_st = self._gdn_rec_states[idx]
                rec_f32 = rec_st.float() if rec_st.dtype != torch.float32 else rec_st
                kd = spec.num_k_heads * spec.head_k_dim
                vd = spec.num_v_heads * spec.head_v_dim
                rep = spec.num_v_heads // spec.num_k_heads
                neg_exp_alog = -spec.A_log.exp()
                for t_i in range(w_valid):
                    _, k_raw, v_raw = torch.split(tqkv[:, t_i, :].float(), [kd, kd, vd], dim=-1)
                    k = k_raw.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                    v = v_raw.view(1, spec.num_v_heads, spec.head_v_dim)
                    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
                    decay = (neg_exp_alog * F.softplus(ta[:, t_i, :].float() + spec.dt_bias)).exp()[..., None, None]
                    beta = torch.sigmoid(tb[:, t_i, :].float()).unsqueeze(-1)
                    rec_f32.mul_(decay)
                    kv_mem = (rec_f32 * k.unsqueeze(-1)).sum(dim=-2)
                    delta = (v - kv_mem) * beta
                    rec_f32.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                if rec_st.dtype != torch.float32:
                    rec_st.copy_(rec_f32.to(rec_st.dtype))

            # Advance conv checkpoint to match _gdn_ckpt_seq_len + w_valid (in linear order).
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
        self._restore_gdn_conv_from_ckpt(0)

    def crop(self, seq_len: int) -> None:
        """EngineStepBackend.crop: O(1) ReplaySSM GDN rollback + KV cache crop."""
        target = int(seq_len)
        if target < 0:
            target = max(0, self._seq_len + target)
        if self._gdn_rec_states and target < self._gdn_ckpt_seq_len:
            raise ValueError(
                f"cannot crop GDN state to {target} before folded checkpoint {self._gdn_ckpt_seq_len}"
            )
        if self._gdn_rec_states:
            self._gdn_tape_len = max(0, target - self._gdn_ckpt_seq_len)
            self._restore_gdn_conv_from_ckpt(self._gdn_tape_len)
            if self._gdn_tape_len >= self.replay_window:
                self._fold_gdn_tape()
        self._seq_len = target
        if self._uniform_kv is not None:
            self._uniform_kv.crop(target)
        for c in self._het_r4_caches:
            c.crop(min(target, c.max_seq_len))

    def memory_stats(self) -> dict[str, Any]:
        """EngineStepBackend.memory_stats: KV cache, GDN FP8/BF16/FP32 state, and pinned embed stats."""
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
        stats["gdn_state_dtype"] = str(self._gdn_state_dtype)
        stats["gdn_tape_len"] = int(self._gdn_tape_len)
        stats["gdn_ckpt_seq_len"] = int(self._gdn_ckpt_seq_len)
        stats["embed_pinned"] = bool(self._pinned_embed_weight is not None)
        stats["embed_vram_saved_bytes"] = int(self._embed_vram_saved_bytes)
        if self.loop_config is not None:
            stats["num_loops"] = int(self.loop_config.num_loops)
            stats["residual_quant_loop_kv"] = bool(self.loop_config.residual_quant_loop_kv)
        return stats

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
        x_t = hidden.transpose(1, 2)  # [1, H, M]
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
                # Per-head linear relative decay slope (ALiBi/d_rel style): -slope * dist
                return (-w.view(1, spec.num_heads, 1, 1) * dist.to(dtype).view(1, 1, *dist.shape))
            if w.ndim == 2:
                # Lookup table [H_q, max_dist]
                clamped = dist.clamp(max=w.shape[-1] - 1)
                return w[:, clamped].unsqueeze(0)
        return None

    def _spec_uses_fused_conv_gdn(self, spec: _GDNLayerSpec) -> bool:
        return (
            self._use_cuda_fusions
            and spec.out_is_trellis
            and isinstance(spec.out_proj, TrellisLinear)
            and spec.head_k_dim == 128
            and spec.head_v_dim == 128
            and spec.out_proj.padded_in == spec.num_v_heads * 128
            and spec.out_proj.subspace_dim in (64, 128)
            and spec.out_proj.uses_dp4a_i8(self.dtype)
        )

    def _spec_uses_fused_conv_gdn_ab(
        self, spec: _GDNLayerSpec, hidden_dtype: torch.dtype
    ) -> bool:
        return (
            self._has_fused_conv_gdn_ab
            and self._spec_uses_fused_conv_gdn(spec)
            and spec.qkvz_fused is not None
            and spec.qkvz_fused.shared_signs
            and spec.in_norm_params is not None
            and spec.qkvz_fused.uses_dp4a_i8(hidden_dtype)
            and spec.ab_w_rot_i8 is not None
            and spec.ab_row_sc is not None
            and spec.ab_subspace_dim in (64, 128)
        )

    def _run_mlp(
        self,
        spec: _GDNLayerSpec | _AttnLayerSpec,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        use_fusions: bool,
        defer_gemma_post: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run post-attention residual + norm + MLP; returns (hidden, pending_mlp_out)."""
        if isinstance(spec, _AttnLayerSpec) and spec.has_gemma_norms:
            assert spec.pre_feedforward_layernorm is not None
            assert spec.post_feedforward_layernorm is not None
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
                mlp_i8, mlp_sc, res2 = cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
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
                if (
                    spec.is_gelu_tanh
                    and spec.down_is_trellis
                    and spec.gate_up_fused.has_contiguous_packed
                    and isinstance(spec.down_proj, TrellisLinear)
                    and spec.down_proj.uses_dp4a_i8(res2.dtype)
                ):
                    gu = spec.gate_up_fused.forward_packed_from_rotated_i8(
                        mlp_i8, mlp_sc, out_dtype=res2.dtype
                    )
                    down_i8, down_sc = cuda_ext.geglu_packed_fwht_i8(
                        gu,
                        spec.down_proj.signs_in,
                        padded_in=spec.down_proj.padded_in,
                        subspace_dim=spec.down_proj.subspace_dim,
                    )
                    mlp_out = spec.down_proj.forward_from_rotated_i8(
                        down_i8, down_sc, out_dtype=res2.dtype
                    )
                else:
                    g_o, u_o = spec.gate_up_fused.forward_from_rotated_i8(
                        mlp_i8, mlp_sc, out_dtype=res2.dtype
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

        if (
            use_fusions
            and spec.gate_up_fused is not None
            and spec.gate_up_fused.shared_signs
            and spec.post_attn_norm_params is not None
        ):
            nw, n_eps, n_off = spec.post_attn_norm_params
            use_gu_i8 = spec.gate_up_fused.uses_dp4a_i8(residual.dtype)
            if use_gu_i8:
                mlp_i8, mlp_sc, hidden = cuda_ext.residual_rmsnorm_fwht_i8(
                    attn_out,
                    residual,
                    nw,
                    spec.gate_up_fused.signs_in,
                    eps=n_eps,
                    padded_in=spec.gate_up_fused.padded_in,
                    subspace_dim=spec.gate_up_fused.subspace_dim,
                    weight_offset=n_off,
                )
            else:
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
                assert isinstance(down_lin, TrellisLinear)
                if use_gu_i8:
                    gu = spec.gate_up_fused.forward_packed_from_rotated_i8(
                        mlp_i8, mlp_sc, out_dtype=hidden.dtype
                    )
                else:
                    gu = spec.gate_up_fused.forward_packed_from_rotated(mlp_rot, out_dtype=hidden.dtype)
                if down_lin.uses_dp4a_i8(hidden.dtype):
                    down_i8, down_sc = cuda_ext.swiglu_packed_fwht_i8(
                        gu,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    mlp_out = down_lin.forward_from_rotated_i8(down_i8, down_sc, out_dtype=hidden.dtype)
                else:
                    down_rot = cuda_ext.swiglu_packed_fwht(
                        gu,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
            else:
                if use_gu_i8:
                    g_o, u_o = spec.gate_up_fused.forward_from_rotated_i8(
                        mlp_i8, mlp_sc, out_dtype=hidden.dtype
                    )
                else:
                    g_o, u_o = spec.gate_up_fused.forward_from_rotated(mlp_rot, out_dtype=hidden.dtype)
                mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
            return hidden, mlp_out

        hidden = residual + attn_out
        h_mlp = spec.post_attention_layernorm(hidden)
        if spec.gate_up_fused is not None and spec.gate_up_fused.shared_signs:
            g_o, u_o = spec.gate_up_fused(h_mlp)
            mlp_out = spec.down_proj(spec.act_fn(g_o) * u_o)
        else:
            mlp_out = spec.down_proj(spec.act_fn(spec.gate_proj(h_mlp)) * spec.up_proj(h_mlp))
        return hidden, mlp_out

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
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        use_fusions = self._use_cuda_fusions
        hidden = hidden_override if hidden_override is not None else self._lookup_embed(token_id_2d)
        pending_mlp_out: torch.Tensor | None = None
        pending_gemma: tuple[torch.Tensor, tuple[torch.Tensor, float, float], torch.Tensor | None] | None = None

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

        for spec in self._specs:
            if isinstance(spec, _GDNLayerSpec):
                hidden = _flush_pending_gemma(hidden)
                use_fused_ab = self._spec_uses_fused_conv_gdn_ab(spec, hidden.dtype)
                x_i8_ab: torch.Tensor | None = None
                x_sc_ab: torch.Tensor | None = None
                h_norm: torch.Tensor | None = None
                # 1) Residual + Input RMSNorm + in_proj_qkv + in_proj_z + (optional) in_proj_a/b
                if (
                    use_fusions
                    and spec.qkvz_fused is not None
                    and spec.qkvz_fused.shared_signs
                    and spec.in_norm_params is not None
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    if spec.qkvz_fused.uses_dp4a_i8(hidden.dtype):
                        h_norm = None if use_fused_ab else torch.empty_like(hidden)
                        if pending_mlp_out is not None:
                            x_i8, x_sc, hidden = cuda_ext.residual_rmsnorm_fwht_i8(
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
                            pending_mlp_out = None
                        else:
                            x_i8, x_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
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
                        if use_fused_ab:
                            x_i8_ab = x_i8
                            x_sc_ab = x_sc
                        residual = hidden
                        qkv_lin, z_lin = spec.qkvz_fused.forward_from_rotated_i8(
                            x_i8, x_sc, out_dtype=hidden.dtype
                        )
                    else:
                        if pending_mlp_out is not None:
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
                else:
                    if pending_mlp_out is not None:
                        hidden = hidden + pending_mlp_out
                        pending_mlp_out = None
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
                if use_fusions:
                    if use_fused_ab:
                        assert isinstance(spec.out_proj, TrellisLinear)
                        assert x_i8_ab is not None and x_sc_ab is not None
                        assert spec.ab_w_rot_i8 is not None and spec.ab_row_sc is not None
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
                        attn_out = spec.out_proj.forward_from_rotated_i8(
                            gdn_i8, gdn_sc, out_dtype=hidden.dtype
                        )
                    elif self._spec_uses_fused_conv_gdn(spec):
                        assert isinstance(spec.out_proj, TrellisLinear)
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
                            and isinstance(spec.out_proj, TrellisLinear)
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
                    # Pure PyTorch fallback for CPU tests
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
                    out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + spec.gdn_norm_eps)
                    out = out * spec.gdn_norm_weight.float() * F.silu(z_lin.float().view(1, spec.num_v_heads, spec.head_v_dim))
                    gdn_out = out.reshape(1, -1).to(hidden.dtype)
                    attn_out = spec.out_proj(gdn_out.unsqueeze(1))

                hidden, pending_mlp_out = self._run_mlp(spec, attn_out, residual, use_fusions)
            else:
                # Full or Sliding Attention layer
                if (
                    use_fusions
                    and spec.qkv_fused is not None
                    and spec.qkv_fused.shared_signs
                    and spec.in_norm_params is not None
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    if spec.qkv_fused.uses_dp4a_i8(hidden.dtype):
                        if pending_gemma is not None:
                            p_out, (pw, peps, poff), p_sc = pending_gemma
                            x_i8, x_sc, hidden = cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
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
                            pending_gemma = None
                        elif pending_mlp_out is not None:
                            x_i8, x_sc, hidden = cuda_ext.residual_rmsnorm_fwht_i8(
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
                            x_i8, x_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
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
                        outs = spec.qkv_fused.forward_from_rotated_i8(x_i8, x_sc, out_dtype=hidden.dtype)
                    else:
                        hidden = _flush_pending_gemma(hidden)
                        if pending_mlp_out is not None:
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
                        outs = spec.qkv_fused.forward_from_rotated(x_rot, out_dtype=hidden.dtype)
                    if spec.k_eq_v:
                        q_lin, k_lin = outs
                        v_lin = None
                    else:
                        q_lin, k_lin, v_lin = outs
                else:
                    hidden = _flush_pending_gemma(hidden)
                    if pending_mlp_out is not None:
                        hidden = hidden + pending_mlp_out
                        pending_mlp_out = None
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
                        q_lin = spec.q_proj(h_norm)
                        assert spec.k_proj is not None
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

                r4_cache: StaticR4KVCache | None = None
                r4_slot = -1
                if isinstance(self._uniform_kv, StaticR4KVCache):
                    r4_cache = self._uniform_kv
                    r4_slot = spec.kv_slot_idx
                elif spec.het_r4_cache is not None:
                    r4_cache = spec.het_r4_cache
                    r4_slot = spec.het_r4_slot

                can_fused_r4 = (
                    r4_cache is not None
                    and use_fusions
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
                o_out: torch.Tensor | None = None
                if can_fused_r4:
                    assert r4_cache is not None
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
                        and isinstance(spec.o_proj, TrellisLinear)
                        and spec.o_proj.uses_dp4a_i8(hidden.dtype)
                        and spec.o_proj.padded_in == spec.num_heads * spec.head_dim
                        and spec.o_proj.subspace_dim in (64, 128)
                        and r4_cache.padded_dim == spec.head_dim
                        and spec.head_dim in (64, 128, 256, 512)
                    )
                    if can_fuse_o_i8:
                        o_lin = spec.o_proj
                        assert isinstance(o_lin, TrellisLinear)
                        use_skip_o_fwht = spec.skip_o_fwht and (attn_gate is None)
                        if self._r4_fused_has_skip_o_fwht:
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
                                seq_len_hint=r4_cache.max_seq_len,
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
                            )
                        o_out = o_lin.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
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

                    q = q.transpose(1, 2)  # [1, H_q, 1, D]
                    k = k.transpose(1, 2)  # [1, H_kv, 1, D]
                    v = v.transpose(1, 2)

                    cos = spec.cos_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                    sin = spec.sin_cache.index_select(0, pos_t).view(1, 1, 1, -1)
                    q, k = _apply_partial_rope(q, k, cos, sin)

                    if self._uniform_kv is not None:
                        write_pos = pos_t
                        self._uniform_kv.write_m_graph(spec.kv_slot_idx, k, v, write_pos)
                        attn_out = self._uniform_kv.attend_m_graph(
                            spec.kv_slot_idx,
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
                        k_buf = self._het_k_bufs[spec.kv_slot_idx]
                        v_buf = self._het_v_bufs[spec.kv_slot_idx]
                        cap = self._het_caps[spec.kv_slot_idx]
                        slot_pos = (pos_t % cap) if spec.sliding_window is not None else pos_t
                        idx_exp = slot_pos.view(1, 1, 1, 1).expand(1, spec.num_kv_heads, 1, spec.head_dim)
                        k_buf.scatter_(2, idx_exp, k)
                        v_buf.scatter_(2, idx_exp, v)

                        # Graph-safe masked SDPA over static cap buffer (zero-copy GQA!)
                        arange_c = self._het_aranges[spec.kv_slot_idx]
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
                        spec, o_out, residual, use_fusions, defer_gemma_post=True
                    )
                    assert mlp_out_g is not None
                    pending_gemma = (mlp_out_g, spec.post_ffn_norm_params, spec.layer_scalar)
                    pending_mlp_out = None
                else:
                    hidden, pending_mlp_out = self._run_mlp(spec, o_out, residual, use_fusions)

        if (
            use_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
        ):
            nw, n_eps, n_off = self._final_norm_params
            lm_lin = self._lm_head
            if lm_lin.uses_dp4a_i8(hidden.dtype):
                if pending_gemma is not None:
                    p_out, (pw, peps, poff), p_sc = pending_gemma
                    lm_i8, lm_sc, _ = cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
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
                    pending_gemma = None
                else:
                    lm_i8, lm_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
                        pending_mlp_out if pending_mlp_out is not None else hidden,
                        hidden if pending_mlp_out is not None else None,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                    )
                if (
                    greedy_argmax_only
                    and lm_lin.bias is None
                    and lm_lin.bits in (2, 3, 4)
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
                    return None, next_tok
                logits = lm_lin.forward_from_rotated_i8(lm_i8, lm_sc, out_dtype=hidden.dtype).squeeze(1)
            else:
                hidden = _flush_pending_gemma(hidden)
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
            if pending_mlp_out is not None:
                hidden = hidden + pending_mlp_out
            hidden = self._norm(hidden)
            logits = self._lm_head(hidden).squeeze(1)
        if self._final_logit_softcapping is not None:
            cap_v = self._final_logit_softcapping
            logits = torch.tanh(logits / cap_v) * cap_v
        next_tok = torch.argmax(logits[0], dim=-1)
        return logits, next_tok

    def _can_use_fused_greedy_argmax(self) -> bool:
        if not (
            self._use_cuda_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
            and self._pinned_embed_weight is None
            and (self._final_logit_softcapping is None or self._final_logit_softcapping > 0.0)
        ):
            return False
        lm_lin = self._lm_head
        return bool(
            lm_lin.uses_dp4a_i8(self.dtype)
            and lm_lin.bias is None
            and lm_lin.bits in (2, 3, 4)
            and lm_lin.trellis_depth <= 10
            and lm_lin.subspace_dim in (64, 128)
            and cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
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
    ) -> torch.Tensor:
        """Run one attention + MLP block over [1, M, H] (supports causal, sliding, tree_mask, d_rel, sconv, ResidualQuant)."""
        m = int(hidden.shape[1])
        s0 = int(start_pos)
        s1 = s0 + m
        if spec.sconv is not None:
            hidden = self._apply_sconv(spec, loop_iter, hidden, update_state=update_cache)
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
            q_lin = spec.q_proj(h_norm)
            assert spec.k_proj is not None
            k_lin = spec.k_proj(h_norm)
            v_lin = spec.v_proj(h_norm) if spec.v_proj is not None else None

        attn_gate: torch.Tensor | None = None
        if spec.has_attn_gate:
            q_lin, attn_gate = torch.chunk(
                q_lin.view(1, m, spec.num_heads, spec.head_dim * 2), 2, dim=-1
            )
            attn_gate = attn_gate.reshape(1, m, spec.num_heads * spec.head_dim)
        else:
            q_lin = q_lin.view(1, m, spec.num_heads, spec.head_dim)
        k_raw = k_lin.view(1, m, spec.num_kv_heads, spec.head_dim)
        v_raw = k_raw if v_lin is None else v_lin.view(1, m, spec.num_kv_heads, spec.head_dim)

        q = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
        k = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw
        v = spec.v_norm(v_raw) if spec.v_norm is not None else v_raw
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos = spec.cos_cache.index_select(0, pos_vec).view(1, 1, m, -1)
        sin = spec.sin_cache.index_select(0, pos_vec).view(1, 1, m, -1)
        q, k = _apply_partial_rope(q, k, cos, sin)

        # Inkling-2-Mini ResidualQuant inter-loop 2-bit KV delta hook.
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

        use_d_rel = spec.d_rel is not None and (
            self.loop_config is None or self.loop_config.use_d_rel or True
        )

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
            if tree_mask is None and not use_d_rel and update_cache:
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
                        k_pre, v_pre = self._uniform_kv._layers[slot_idx].get_kv()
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
                    pre_ok = (k_pos[:prev_cnt].view(1, -1) > pos_vec.view(m, 1) - sw) if prev_cnt > 0 else torch.empty((m, 0), dtype=torch.bool, device=self.device)
                    tree_ok = tree_mask & (pos_vec.view(1, m) > pos_vec.view(m, 1) - sw)
                    mask = torch.cat([pre_ok, tree_ok], dim=1).view(1, 1, m, -1)
                else:
                    q_pos = pos_vec.view(m, 1)
                    mask = ((k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)).view(1, 1, m, -1)
                attn_out = _sdpa_with_mask_and_bias(q, k_cat, v_cat, mask, pos_vec, k_pos)
                if update_cache:
                    spec.het_r4_cache.write_range_sliding(spec.het_r4_slot, k, v, s0)
            else:
                if update_cache:
                    spec.het_r4_cache.write_range(spec.het_r4_slot, k, v, s0)
                if tree_mask is None and not use_d_rel and update_cache:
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
                    k_pos = torch.cat([torch.arange(s0, device=self.device), pos_vec], dim=0) if s0 > 0 else pos_vec
                    attn_out = _sdpa_with_mask_and_bias(q, k_cat, v_cat, full_m.view(1, 1, m, s1), pos_vec, k_pos)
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
                    pre_ok = (k_pos[:prev_cnt].view(1, -1) > pos_vec.view(m, 1) - sw) if prev_cnt > 0 else torch.empty((m, 0), dtype=torch.bool, device=self.device)
                    tree_ok = tree_mask & (pos_vec.view(1, m) > pos_vec.view(m, 1) - sw)
                    mask = torch.cat([pre_ok, tree_ok], dim=1).view(1, 1, m, -1)
                else:
                    q_pos = pos_vec.view(m, 1)
                    mask = ((k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)).view(1, 1, m, -1)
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
                k_pos = torch.cat([torch.arange(s0, device=self.device), pos_vec], dim=0) if s0 > 0 else pos_vec
                attn_out = _sdpa_with_mask_and_bias(q, k_sl, v_sl, full_m.view(1, 1, m, s1), pos_vec, k_pos)

        attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
        if attn_gate is not None:
            attn_flat = attn_flat * torch.sigmoid(attn_gate)
        o_out = spec.o_proj(attn_flat)
        hidden, pend = self._run_mlp(spec, o_out, residual, use_fusions=False)
        if pend is not None:
            hidden = hidden + pend
        return hidden

    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        """Chunked prefill populating GDN recurrent/conv checkpoints and KV caches cleanly."""
        self.reset_cache()
        ids = input_ids.to(device=self.device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        seq_len = int(ids.shape[1])
        if seq_len == 0:
            raise ValueError("input_ids must be non-empty")

        last_logits: torch.Tensor | None = None
        with torch.no_grad():
            for s0 in range(0, seq_len, chunk_size):
                s1 = min(seq_len, s0 + chunk_size)
                chunk = ids[:, s0:s1]
                m = s1 - s0
                pos_vec = torch.arange(s0, s1, dtype=torch.long, device=self.device)
                hidden = self._lookup_embed(chunk)

                for spec_idx, loop_iter in self._exec_schedule:
                    spec = self._specs[spec_idx]
                    if isinstance(spec, _GDNLayerSpec):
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

                        # Update causal conv1d over chunk
                        conv_st = self._gdn_conv_states[spec.layer_idx]
                        qkv_t = qkv_lin.transpose(1, 2)  # [1, C, m]
                        ksz = spec.conv_kernel_size
                        combined = torch.cat([conv_st[:, :, 1:], qkv_t], dim=-1)  # [1, C, ksz-1+m]
                        if combined.shape[-1] >= ksz:
                            conv_st.copy_(combined[:, :, -ksz:])
                        else:
                            conv_st.zero_()
                            conv_st[:, :, -combined.shape[-1]:].copy_(combined)
                        conv_out = F.conv1d(
                            combined,
                            spec.conv_weight.unsqueeze(1),
                            bias=spec.conv_bias,
                            groups=spec.conv_dim,
                        )
                        qkv_conv = F.silu(conv_out).transpose(1, 2)  # [1, m, C]

                        rec_st = self._gdn_rec_states[spec.layer_idx]
                        if self._use_cuda_fusions:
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
                                q, k, v = torch.split(qkv_conv[:, t_i, :].float(), [kd, kd, spec.num_v_heads * spec.head_v_dim], dim=-1)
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
                                out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + spec.gdn_norm_eps)
                                out = out * spec.gdn_norm_weight.float() * F.silu(z_lin[:, t_i, :].float().view(1, spec.num_v_heads, spec.head_v_dim))
                                outs.append(out.reshape(1, -1).to(hidden.dtype))
                            if rec_st.dtype != torch.float32:
                                rec_st.copy_(rec_f32.to(rec_st.dtype))
                            gdn_out = torch.stack(outs, dim=1)

                        attn_out = spec.out_proj(gdn_out)
                        hidden, pend = self._run_mlp(spec, attn_out, residual, use_fusions=False)
                        if pend is not None:
                            hidden = hidden + pend
                    else:
                        slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                        hidden = self._run_attn_range_layer(
                            spec,
                            slot_idx,
                            loop_iter,
                            hidden,
                            start_pos=s0,
                            pos_vec=pos_vec,
                            tree_mask=None,
                            update_cache=True,
                        )

                if s1 == seq_len:
                    last_h = self._norm(hidden[:, -1:, :])
                    logits = self._lm_head(last_h).squeeze(1)
                    if self._final_logit_softcapping is not None:
                        cap_v = self._final_logit_softcapping
                        logits = torch.tanh(logits / cap_v) * cap_v
                    last_logits = logits

        # Snapshot ReplaySSM checkpoints (conv_state in linear order, rec_state FP32 or H2-FP8).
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
    ) -> torch.Tensor:
        """EngineStepBackend.verify_tokens: M=1..16 chain or tree verify with O(1) ReplaySSM rollback."""
        ids = token_ids.to(device=self.device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        m = int(ids.shape[1])
        if m < 1 or m > 16:
            raise ValueError(f"verify_tokens supports 1 <= M <= 16, got M={m}")
        s0 = int(start_pos)
        s1 = s0 + m
        if s0 < 0 or s1 > self.max_seq_len:
            raise ValueError(f"verify range [{s0}:{s1}] exceeds max_seq_len={self.max_seq_len}")

        if self._gdn_rec_states:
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

        tree_mask_full, parent_idx_t, depths = _ancestor_mask_to_tree_info(
            ancestor_mask, m, self.device
        )
        pos_vec = (s0 + depths).clamp(max=self.max_seq_len - 1)
        tree_mask_arg = tree_mask_full if ancestor_mask is not None else None
        parents_list = [int(p) for p in parent_idx_t.detach().cpu().tolist()]
        tape_len_t = torch.tensor([tape_prefix], dtype=torch.int32, device=self.device)

        with torch.no_grad():
            hidden = self._lookup_embed(ids)
            for spec_idx, loop_iter in self._exec_schedule:
                spec = self._specs[spec_idx]
                if isinstance(spec, _GDNLayerSpec):
                    idx = spec.layer_idx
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

                    # Build exact pre-tree causal conv1d history at start_pos (length K - 1).
                    ksz = spec.conv_kernel_size
                    base_conv = self._gdn_ckpt_conv_states[idx]  # [1, C, K]
                    if tape_prefix > 0:
                        raw_pre = self._gdn_tape_qkv_raw[idx][:, :tape_prefix, :].transpose(1, 2)
                        if tape_prefix >= ksz:
                            hist_conv = raw_pre[:, :, -ksz:]
                        else:
                            hist_conv = torch.cat([base_conv[:, :, tape_prefix:], raw_pre], dim=-1)
                    else:
                        hist_conv = base_conv
                    hist_tail = hist_conv[:, :, 1:]  # [1, C, K - 1]

                    # Compute causal conv1d + SiLU along each tree node's parent chain.
                    if ancestor_mask is None:
                        combined = torch.cat([hist_tail, qkv_lin.transpose(1, 2)], dim=-1)
                        conv_out = F.conv1d(
                            combined,
                            spec.conv_weight.unsqueeze(1),
                            bias=spec.conv_bias,
                            groups=spec.conv_dim,
                        )
                        qkv_conv = F.silu(conv_out).transpose(1, 2)  # [1, M, C]
                    else:
                        conv_rows: list[torch.Tensor] = []
                        w_f = spec.conv_weight.float()  # [C, K]
                        b_f = spec.conv_bias.float() if spec.conv_bias is not None else None
                        for node_i in range(m):
                            chain: list[int] = []
                            cur = node_i
                            while cur >= 0 and len(chain) < ksz:
                                chain.append(cur)
                                cur = parents_list[cur]
                            chain.reverse()
                            need_hist = ksz - len(chain)
                            parts: list[torch.Tensor] = []
                            if need_hist > 0:
                                parts.append(hist_tail[:, :, -need_hist:])
                            parts.append(qkv_lin[:, chain, :].transpose(1, 2))
                            win = torch.cat(parts, dim=-1)  # [1, C, K]
                            cv = (win.float() * w_f.unsqueeze(0)).sum(dim=-1)
                            if b_f is not None:
                                cv = cv + b_f.unsqueeze(0)
                            conv_rows.append(F.silu(cv).to(hidden.dtype))
                        qkv_conv = torch.stack(conv_rows, dim=1)  # [1, M, C]

                    # Read-only ReplaySSM tree-verify forward (NEVER writes to state checkpoint!).
                    state_ckpt = (
                        self._gdn_rec_states_fp8[idx]
                        if self.gdn_state_fp8
                        else self._gdn_rec_states[idx]
                    )
                    state_sc = self._gdn_rec_scales[idx] if self.gdn_state_fp8 else None
                    tqkv = self._gdn_tape_qkv[idx]
                    ta = self._gdn_tape_a[idx]
                    tb = self._gdn_tape_b[idx]

                    can_cuda_tree_i8 = (
                        self._use_cuda_fusions
                        and spec.out_is_trellis
                        and isinstance(spec.out_proj, TrellisLinear)
                        and spec.head_k_dim == 128
                        and spec.head_v_dim == 128
                        and spec.out_proj.padded_in == spec.num_v_heads * 128
                        and spec.out_proj.subspace_dim in (64, 128)
                        and spec.out_proj.uses_dp4a_i8(hidden.dtype)
                    )
                    if can_cuda_tree_i8:
                        assert isinstance(spec.out_proj, TrellisLinear)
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
                            spec.gdn_norm_eps,
                        )
                        attn_out = spec.out_proj.forward_from_rotated_i8(
                            gdn_i8, gdn_sc, out_dtype=hidden.dtype
                        )
                    else:
                        gdn_out = gdn_tree_verify_ref(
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
                            None,
                            spec.num_k_heads,
                            spec.num_v_heads,
                            128,
                            spec.gdn_norm_eps,
                            return_float=True,
                        )
                        assert isinstance(gdn_out, torch.Tensor)
                        attn_out = spec.out_proj(gdn_out)

                    # Stage verified tokens in pending ReplaySSM tape (checkpoint untouched).
                    self._gdn_tape_qkv_raw[idx][:, tape_prefix : tape_prefix + m, :].copy_(qkv_lin)
                    self._gdn_tape_qkv[idx][:, tape_prefix : tape_prefix + m, :].copy_(qkv_conv)
                    self._gdn_tape_a[idx][:, tape_prefix : tape_prefix + m, :].copy_(a_t)
                    self._gdn_tape_b[idx][:, tape_prefix : tape_prefix + m, :].copy_(b_t)

                    hidden, pend = self._run_mlp(spec, attn_out, residual, use_fusions=False)
                    if pend is not None:
                        hidden = hidden + pend
                else:
                    slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                    hidden = self._run_attn_range_layer(
                        spec,
                        slot_idx,
                        loop_iter,
                        hidden,
                        start_pos=s0,
                        pos_vec=pos_vec,
                        tree_mask=tree_mask_arg,
                        update_cache=True,
                    )

            hidden = self._norm(hidden)
            logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap_v = self._final_logit_softcapping
                logits = torch.tanh(logits / cap_v) * cap_v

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
            for spec_idx, loop_iter in self._exec_schedule:
                if loop_iter >= max_loop:
                    continue
                spec = self._specs[spec_idx]
                if isinstance(spec, _AttnLayerSpec):
                    slot_idx = self._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)
                    hidden = self._run_attn_range_layer(
                        spec,
                        slot_idx,
                        loop_iter,
                        hidden,
                        start_pos=start_pos,
                        pos_vec=pos_vec,
                        tree_mask=None,
                        update_cache=False,
                    )
            hidden = self._norm(hidden)
            logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap_v = self._final_logit_softcapping
                logits = torch.tanh(logits / cap_v) * cap_v
        return logits

    def decode_one(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        """EngineStepBackend.decode_one: execute a single M=1 decode step and return [1, V] logits."""
        pos_i = int(pos)
        tok_id = int(token_ids.item()) if isinstance(token_ids, torch.Tensor) else int(token_ids)
        if self.loop_config is not None or self.gdn_state_fp8:
            tok_2d = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
            logits_3d = self.verify_tokens(tok_2d, start_pos=pos_i)
            if self._gdn_rec_states and self._gdn_tape_len >= self.replay_window:
                self._fold_gdn_tape()
            return logits_3d[:, 0, :]

        if self._gdn_tape_len > 0:
            self._fold_gdn_tape()

        self._static_token_id.fill_(tok_id)
        self._static_pos.fill_(pos_i)
        self._static_seq_len.fill_(pos_i + 1)
        if self._pinned_embed_weight is not None:
            self._stage_pinned_embed_m1(tok_id)

        if self.use_cuda_graph and not self._graph_captured:
            self._capture_graph()
        if self._graph_captured and self._graph is not None and self._static_logits is not None:
            self._graph.replay()
            logits = self._static_logits
        else:
            with torch.no_grad():
                logits, _ = self._decode_step_m1_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
                )

        self._seq_len = pos_i + 1
        self._gdn_ckpt_seq_len = self._seq_len
        for spec in self._specs:
            if isinstance(spec, _GDNLayerSpec):
                idx = spec.layer_idx
                conv_lin = self._gdn_conv_states[idx]
                if self._spec_uses_fused_conv_gdn(spec):
                    shift = self._seq_len % spec.conv_kernel_size
                    if shift != 0:
                        conv_lin = torch.roll(conv_lin, shifts=-shift, dims=-1)
                self._gdn_ckpt_conv_states[idx].copy_(conv_lin)
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = self._seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(self._seq_len, c.max_seq_len)
        return logits

    def _capture_graph(self) -> None:
        if self._graph_captured or not self.use_cuda_graph:
            return
        # Save states across warmup/capture so capture leaves cache untouched.
        saved_conv = {k: v.clone() for k, v in self._gdn_conv_states.items()}
        saved_rec = {k: v.clone() for k, v in self._gdn_rec_states.items()}
        saved_seq = self._seq_len
        use_pinned = self._pinned_embed_weight is not None and self._static_embed_buf is not None
        use_step_advance = bool(
            self.device.type == "cuda" and cuda_ext.is_available() and not use_pinned
        )
        cap_pos = min(max(saved_seq, 0), self.max_seq_len - 1)
        cap_seq = min(max(saved_seq + 1, 1), self.max_seq_len)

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

        # Restore states cleanly
        for k, v in saved_conv.items():
            self._gdn_conv_states[k].copy_(v)
        for k, v in saved_rec.items():
            self._gdn_rec_states[k].copy_(v)
        self._seq_len = saved_seq
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = saved_seq
        for c in self._het_r4_caches:
            c.seq_len = min(saved_seq, c.max_seq_len)

    def _capture_greedy_graph(self) -> None:
        if self._greedy_graph_captured or not self.use_cuda_graph:
            return
        saved_conv = {k: v.clone() for k, v in self._gdn_conv_states.items()}
        saved_rec = {k: v.clone() for k, v in self._gdn_rec_states.items()}
        saved_seq = self._seq_len
        cap_pos = min(max(saved_seq, 0), self.max_seq_len - 1)
        cap_seq = min(max(saved_seq + 1, 1), self.max_seq_len)
        next_out = torch.zeros((), dtype=torch.long, device=self.device)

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
                        advance_token_id=self._static_token_id,
                        advance_pos=self._static_pos,
                        advance_seq_len=self._static_seq_len,
                        next_token_out=next_out,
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
                    advance_token_id=self._static_token_id,
                    advance_pos=self._static_pos,
                    advance_seq_len=self._static_seq_len,
                    next_token_out=next_out,
                )
        torch.cuda.synchronize(self.device)
        self._greedy_graph = g
        self._greedy_graph_captured = True
        self._greedy_has_step_advance = True

        for k, v in saved_conv.items():
            self._gdn_conv_states[k].copy_(v)
        for k, v in saved_rec.items():
            self._gdn_rec_states[k].copy_(v)
        self._seq_len = saved_seq
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = saved_seq
        for c in self._het_r4_caches:
            c.seq_len = min(saved_seq, c.max_seq_len)

    def generate(
        self,
        prompt_or_ids: str | torch.Tensor | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        speculator: SpeculatorProtocol | None = None,
        max_draft_tokens: int = 6,
    ) -> dict[str, Any]:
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
        logits = self.prefill(ids)
        first_tok_t = torch.argmax(logits[0], dim=-1)
        first_tok = int(first_tok_t.item())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_prefill = time.perf_counter()

        generated = [first_tok]
        if max_new_tokens <= 1:
            return {
                "token_ids": generated,
                "decode_tok_per_sec": 0.0,
                "prefill_sec": t_prefill - t0,
                "cuda_graph_active": self.cuda_graph_active,
            }

        use_fast_graph = (
            speculator is None
            and self.loop_config is None
            and not self.gdn_state_fp8
            and self._pinned_embed_weight is None
        )
        use_greedy_graph = bool(
            use_fast_graph and self.use_cuda_graph and self._can_use_fused_greedy_argmax()
        )
        if use_greedy_graph:
            if not self._greedy_graph_captured:
                self._capture_greedy_graph()
        elif use_fast_graph and self.use_cuda_graph and not self._graph_captured:
            self._capture_graph()

        t_dec_start = time.perf_counter()
        if speculator is not None:
            speculator.reset()
            prompt_list = [int(t) for t in ids[0].detach().cpu().tolist()]
            speculator.observe_tokens(prompt_list + [first_tok])
            cur_tok = first_tok
            while len(generated) < max_new_tokens and self._seq_len < self.max_seq_len:
                rem = max_new_tokens - len(generated)
                budget = min(int(max_draft_tokens), rem - 1, self.max_seq_len - self._seq_len - 1, 15)
                draft, _ = speculator.propose(cur_tok, budget) if budget >= 1 else ([], None)
                if not draft:
                    step_logits = self.decode_one(
                        torch.tensor([[cur_tok]], dtype=torch.long, device=self.device),
                        self._seq_len,
                    )
                    nxt = int(torch.argmax(step_logits[0], dim=-1).item())
                    generated.append(nxt)
                    speculator.observe_tokens([nxt])
                    cur_tok = nxt
                    continue
                start_p = self._seq_len
                verify_ids = torch.tensor([[cur_tok, *draft]], dtype=torch.long, device=self.device)
                v_logits = self.verify_tokens(verify_ids, start_pos=start_p)
                tgt_toks = torch.argmax(v_logits[0], dim=-1).detach().cpu().tolist()
                n_acc = 0
                while n_acc < len(draft) and tgt_toks[n_acc] == draft[n_acc]:
                    n_acc += 1
                bonus = int(tgt_toks[n_acc])
                new_len = start_p + 1 + n_acc
                self.crop(new_len)
                emitted = draft[:n_acc] + [bonus]
                speculator.on_verify(n_acc, new_len)
                for tok in emitted:
                    if len(generated) >= max_new_tokens:
                        break
                    generated.append(tok)
                speculator.observe_tokens(emitted)
                cur_tok = bonus
        elif use_fast_graph and (
            (use_greedy_graph and self._greedy_graph_captured and self._greedy_next_token is not None)
            or (self._graph_captured and self._static_next_token is not None)
        ):
            # 1-step async pipelined greedy CUDA-Graph loop (zero per-step sync bubble!)
            if use_greedy_graph and self._greedy_graph_captured and self._greedy_next_token is not None:
                active_graph = self._greedy_graph
                active_next_tok = self._greedy_next_token
                active_has_advance = self._greedy_has_step_advance
            else:
                active_graph = self._graph
                active_next_tok = self._static_next_token
                active_has_advance = self._graph_has_step_advance
            assert active_graph is not None and active_next_tok is not None
            pin_bufs = [
                torch.empty((), dtype=torch.long, pin_memory=True),
                torch.empty((), dtype=torch.long, pin_memory=True),
            ]
            evs = [torch.cuda.Event(), torch.cuda.Event()]
            n_steps = max_new_tokens - 1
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
                generated.append(int(pin_bufs[cur_slot].item()))
        else:
            cur_tok = first_tok
            for _ in range(max_new_tokens - 1):
                if self._seq_len >= self.max_seq_len:
                    break
                step_logits = self.decode_one(
                    torch.tensor([[cur_tok]], dtype=torch.long, device=self.device),
                    self._seq_len,
                )
                cur_tok = int(torch.argmax(step_logits[0], dim=-1).item())
                generated.append(cur_tok)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_dec_end = time.perf_counter()
        dec_tokens = len(generated) - 1
        dec_tps = dec_tokens / max(t_dec_end - t_dec_start, 1e-9)
        return {
            "token_ids": generated,
            "decode_tok_per_sec": dec_tps,
            "prefill_sec": t_prefill - t0,
            "cuda_graph_active": self.cuda_graph_active,
        }
