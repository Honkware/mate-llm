"""CUDA-Graph-safe hybrid single-stream decode runner for modern 2026 architectures.

Supports:
  1. Qwen3.5 / Qwen3.8 hybrid Gated DeltaNet + Gated Full Attention
     (e.g., ``Qwen/Qwen3.8-27B``, ``Qwen/Qwen3.5-9B`` via ``Qwen3_5ForCausalLM``)
     with fused ``loom_cuda_causal_conv1d_update`` + ``loom_cuda_gdn_decode_step``,
     ``FusedTrellisProjection``, partial RoPE, and E8 v3 or FP16 full-attention KV.
  2. Gemma 4 Unified hybrid Sliding + Global Attention
     (e.g., ``google/gemma-4-12B-it`` via ``Gemma4UnifiedForCausalLM``)
     with heterogeneous head dims (256 sliding / 512 global), ``k_eq_v``,
     scale-less ``v_norm``, ``layer_scalar``, and ``final_logit_softcapping``.
"""
from __future__ import annotations

import inspect
import math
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
from .fused_proj import FusedTrellisProjection
from .linear import TrellisLinear, maybe_pack_fp16_tile_scales
from .static_kv import StaticE8KVCache, StaticFP16KVCache, StaticR4KVCache


def is_hybrid_supported_model(model: Any) -> bool:
    """Return True for Qwen3.5/3.8 (Gated DeltaNet hybrid) or Gemma4Unified models."""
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
    if "qwen3_5" in mtype or "gemma4" in mtype:
        return True
    first = layers[0]
    return hasattr(first, "linear_attn") or hasattr(first, "layer_scalar")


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


class HybridFastDecodeRunner:
    """CUDA-Graph-accelerated single-stream runner for Qwen3.5/3.8 and Gemma 4 models."""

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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.e8_rate = e8_rate
        self.r4_rate = r4_rate
        self.seed = int(seed)

        backbone, lm_head, config = _unwrap_text_backbone(model)
        self._backbone = backbone
        self._embed_tokens: nn.Module = backbone.embed_tokens
        self._norm: nn.Module = backbone.norm
        self._lm_head: nn.Module = lm_head
        self._config = config

        embed_w = getattr(self._embed_tokens, "weight", None)
        self.device = embed_w.device if isinstance(embed_w, torch.Tensor) else next(model.parameters()).device
        self.dtype = embed_w.dtype if isinstance(embed_w, torch.Tensor) else torch.bfloat16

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

                conv_w = la.conv1d.weight.detach().squeeze(1).to(device=self.device, dtype=self.dtype).contiguous()
                conv_b = (
                    la.conv1d.bias.detach().to(device=self.device, dtype=self.dtype).contiguous()
                    if la.conv1d.bias is not None
                    else None
                )
                self._gdn_conv_states[idx] = torch.zeros(
                    (1, la.conv_dim, la.conv_kernel_size), dtype=self.dtype, device=self.device
                )
                self._gdn_rec_states[idx] = torch.zeros(
                    (1, la.num_v_heads, la.head_k_dim, la.head_v_dim),
                    dtype=torch.float32,
                    device=self.device,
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
                    )
                )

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
            elif kv_mode == "e8" and hd <= 256:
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
        self._r4_fused_has_skip_o_fwht = (
            "skip_o_fwht"
            in inspect.signature(StaticR4KVCache.fused_qk_norm_rope_pack_and_attend).parameters
        )
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        self._static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_seq_len = torch.ones((1,), dtype=torch.long, device=self.device)
        self._static_logits: torch.Tensor | None = None
        self._static_next_token: torch.Tensor | None = None
        self._graph: Any = None
        self._graph_captured: bool = False
        self._graph_has_step_advance: bool = False

    def reset_cache(self) -> None:
        self._seq_len = 0
        if self._uniform_kv is not None:
            self._uniform_kv.reset()
        for c in self._het_r4_caches:
            c.reset()
        for t in self._gdn_conv_states.values():
            t.zero_()
        for t in self._gdn_rec_states.values():
            t.zero_()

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_fusions = self._use_cuda_fusions
        hidden = self._embed_tokens(token_id_2d)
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
                # 1) Residual + Input RMSNorm + in_proj_qkv + in_proj_z + in_proj_a/b
                if (
                    use_fusions
                    and spec.qkvz_fused is not None
                    and spec.qkvz_fused.shared_signs
                    and spec.in_norm_params is not None
                ):
                    nw, n_eps, n_off = spec.in_norm_params
                    if spec.qkvz_fused.uses_dp4a_i8(hidden.dtype):
                        h_norm = torch.empty_like(hidden)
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
                    if self._spec_uses_fused_conv_gdn(spec):
                        assert isinstance(spec.out_proj, TrellisLinear)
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
                    rec_st.mul_(decay)
                    kv_mem = (rec_st * k.unsqueeze(-1)).sum(dim=-2)
                    delta = (v - kv_mem) * beta
                    rec_st.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                    out = (rec_st * q.unsqueeze(-1)).sum(dim=-2)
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

    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        """Chunked prefill populating GDN recurrent/conv states and KV caches cleanly."""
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
                hidden = self._embed_tokens(chunk)

                for spec in self._specs:
                    residual = hidden
                    h_norm = spec.input_layernorm(hidden)
                    if isinstance(spec, _GDNLayerSpec):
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
                        # Save last ksz cols into conv_st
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

                        # Step through chunk tokens via single-launch CUDA prefill kernel (zero extra peak VRAM!)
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
                            for t_i in range(m):
                                q, k, v = torch.split(qkv_conv[:, t_i, :].float(), [kd, kd, spec.num_v_heads * spec.head_v_dim], dim=-1)
                                q = q.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                                k = k.view(1, spec.num_k_heads, spec.head_k_dim).repeat_interleave(rep, dim=1)
                                v = v.view(1, spec.num_v_heads, spec.head_v_dim)
                                q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (spec.head_k_dim ** 0.5)
                                k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
                                decay = (-spec.A_log.exp() * F.softplus(a_t[:, t_i, :].float() + spec.dt_bias)).exp()[..., None, None]
                                beta = torch.sigmoid(b_t[:, t_i, :].float()).unsqueeze(-1)
                                rec_st.mul_(decay)
                                kv_mem = (rec_st * k.unsqueeze(-1)).sum(dim=-2)
                                delta = (v - kv_mem) * beta
                                rec_st.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                                out = (rec_st * q.unsqueeze(-1)).sum(dim=-2)
                                out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + spec.gdn_norm_eps)
                                out = out * spec.gdn_norm_weight.float() * F.silu(z_lin[:, t_i, :].float().view(1, spec.num_v_heads, spec.head_v_dim))
                                outs.append(out.reshape(1, -1).to(hidden.dtype))
                            gdn_out = torch.stack(outs, dim=1)

                        attn_out = spec.out_proj(gdn_out)
                        hidden, pend = self._run_mlp(spec, attn_out, residual, use_fusions=False)
                        if pend is not None:
                            hidden = hidden + pend
                    else:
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

                        if self._uniform_kv is not None:
                            self._uniform_kv.write_range(spec.kv_slot_idx, k, v, s0)
                            attn_out = self._uniform_kv.attend_range(
                                spec.kv_slot_idx, q, start_pos=s0, scaling=spec.scaling
                            )
                        elif spec.het_r4_cache is not None:
                            if spec.sliding_window is not None:
                                sw = spec.sliding_window
                                cap = spec.het_r4_cache.max_seq_len
                                prev_cnt = min(s0, sw - 1)
                                if prev_cnt > 0:
                                    prev_pos = torch.arange(s0 - prev_cnt, s0, device=self.device)
                                    prev_slots = prev_pos % cap
                                    k_prev, v_prev = spec.het_r4_cache.unpack_slots(
                                        spec.het_r4_slot, prev_slots
                                    )
                                    k_cat = torch.cat([k_prev.to(q.dtype), k], dim=2)
                                    v_cat = torch.cat([v_prev.to(q.dtype), v], dim=2)
                                    k_pos = torch.arange(s0 - prev_cnt, s1, device=self.device)
                                else:
                                    k_cat, v_cat = k, v
                                    k_pos = pos_vec
                                q_pos = pos_vec.view(m, 1)
                                mask = ((k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)).view(1, 1, m, -1)
                                use_gqa = q.shape[1] != k_cat.shape[1]
                                attn_out = F.scaled_dot_product_attention(
                                    q, k_cat, v_cat, attn_mask=mask, scale=spec.scaling, enable_gqa=use_gqa
                                )
                                spec.het_r4_cache.write_range_sliding(spec.het_r4_slot, k, v, s0)
                            else:
                                spec.het_r4_cache.write_range(spec.het_r4_slot, k, v, s0)
                                attn_out = spec.het_r4_cache.attend_range(
                                    spec.het_r4_slot, q, start_pos=s0, scaling=spec.scaling
                                )
                        else:
                            k_buf = self._het_k_bufs[spec.kv_slot_idx]
                            v_buf = self._het_v_bufs[spec.kv_slot_idx]
                            cap = self._het_caps[spec.kv_slot_idx]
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
                                    k_pos = torch.arange(s0 - prev_cnt, s1, device=self.device)
                                else:
                                    k_cat, v_cat = k, v
                                    k_pos = pos_vec
                                q_pos = pos_vec.view(m, 1)
                                mask = ((k_pos.view(1, -1) <= q_pos) & (k_pos.view(1, -1) > q_pos - sw)).view(1, 1, m, -1)
                                gqa = spec.num_heads // spec.num_kv_heads
                                attn_out = F.scaled_dot_product_attention(
                                    q, k_cat, v_cat, attn_mask=mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                                )
                                # Write the latest <= cap tokens from this chunk into ring buffer
                                take = min(m, cap)
                                w_pos = pos_vec[-take:] % cap
                                idx_exp = w_pos.view(1, 1, take, 1).expand(1, spec.num_kv_heads, take, spec.head_dim)
                                k_buf.scatter_(2, idx_exp, k[:, :, -take:, :])
                                v_buf.scatter_(2, idx_exp, v[:, :, -take:, :])
                            else:
                                k_buf[:, :, s0:s1, :].copy_(k)
                                v_buf[:, :, s0:s1, :].copy_(v)
                                k_sl = k_buf[:, :, :s1, :]
                                v_sl = v_buf[:, :, :s1, :]
                                q_pos = pos_vec.view(m, 1)
                                k_pos = torch.arange(s1, device=self.device).view(1, s1)
                                mask = (k_pos <= q_pos).view(1, 1, m, s1)
                                gqa = spec.num_heads // spec.num_kv_heads
                                attn_out = F.scaled_dot_product_attention(
                                    q, k_sl, v_sl, attn_mask=mask, scale=spec.scaling, enable_gqa=(gqa > 1)
                                )

                        attn_flat = attn_out.transpose(1, 2).reshape(1, m, spec.num_heads * spec.head_dim)
                        if attn_gate is not None:
                            attn_flat = attn_flat * torch.sigmoid(attn_gate)
                        o_out = spec.o_proj(attn_flat)
                        hidden, pend = self._run_mlp(spec, o_out, residual, use_fusions=False)
                        if pend is not None:
                            hidden = hidden + pend

                if s1 == seq_len:
                    last_h = self._norm(hidden[:, -1:, :])
                    logits = self._lm_head(last_h).squeeze(1)
                    if self._final_logit_softcapping is not None:
                        cap_v = self._final_logit_softcapping
                        logits = torch.tanh(logits / cap_v) * cap_v
                    last_logits = logits

        for spec in self._specs:
            if isinstance(spec, _GDNLayerSpec) and self._spec_uses_fused_conv_gdn(spec):
                conv_st = self._gdn_conv_states[spec.layer_idx]
                shift = seq_len % spec.conv_kernel_size
                if shift != 0:
                    conv_st.copy_(torch.roll(conv_st, shifts=shift, dims=-1))

        self._seq_len = seq_len
        if self._uniform_kv is not None:
            self._uniform_kv.seq_len = seq_len
        for c in self._het_r4_caches:
            c.seq_len = min(seq_len, c.max_seq_len)
        assert last_logits is not None
        return last_logits

    def _capture_graph(self) -> None:
        if self._graph_captured or not self.use_cuda_graph:
            return
        # Save states across warmup/capture so capture leaves cache untouched.
        saved_conv = {k: v.clone() for k, v in self._gdn_conv_states.items()}
        saved_rec = {k: v.clone() for k, v in self._gdn_rec_states.items()}
        saved_seq = self._seq_len
        use_step_advance = bool(self.device.type == "cuda" and cuda_ext.is_available())
        cap_pos = min(max(saved_seq, 0), self.max_seq_len - 1)
        cap_seq = min(max(saved_seq + 1, 1), self.max_seq_len)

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
                    _, nxt_w = self._decode_step_m1_body(
                        self._static_token_id, self._static_pos, self._static_seq_len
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
                    self._static_token_id, self._static_pos, self._static_seq_len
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

    def generate(
        self,
        prompt_or_ids: str | torch.Tensor | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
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
                "cuda_graph_active": self._graph_captured,
            }

        if self.use_cuda_graph and not self._graph_captured:
            self._capture_graph()

        t_dec_start = time.perf_counter()
        if self._graph_captured and self._static_next_token is not None:
            # 1-step async pipelined greedy CUDA-Graph loop (zero per-step sync bubble!)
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
            self._graph.replay()
            self._seq_len = pos + 1
            if self._uniform_kv is not None:
                self._uniform_kv.seq_len = self._seq_len
            pin_bufs[0].copy_(self._static_next_token, non_blocking=True)
            evs[0].record()

            for step in range(n_steps):
                cur_slot = step & 1
                nxt_slot = cur_slot ^ 1
                has_next = (step + 1 < n_steps) and (self._seq_len < self.max_seq_len)
                if has_next:
                    pos = self._seq_len
                    if not self._graph_has_step_advance:
                        self._static_token_id.copy_(self._static_next_token.view(1, 1), non_blocking=True)
                        self._static_pos.fill_(pos)
                        self._static_seq_len.fill_(pos + 1)
                    self._graph.replay()
                    self._seq_len = pos + 1
                    if self._uniform_kv is not None:
                        self._uniform_kv.seq_len = self._seq_len
                    pin_bufs[nxt_slot].copy_(self._static_next_token, non_blocking=True)
                    evs[nxt_slot].record()
                evs[cur_slot].synchronize()
                generated.append(int(pin_bufs[cur_slot].item()))
        else:
            cur_tok = first_tok
            for _ in range(max_new_tokens - 1):
                if self._seq_len >= self.max_seq_len:
                    break
                self._static_token_id.fill_(cur_tok)
                self._static_pos.fill_(self._seq_len)
                self._static_seq_len.fill_(self._seq_len + 1)
                with torch.no_grad():
                    _, nxt_t = self._decode_step_m1_body(
                        self._static_token_id, self._static_pos, self._static_seq_len
                    )
                self._seq_len += 1
                if self._uniform_kv is not None:
                    self._uniform_kv.seq_len = self._seq_len
                cur_tok = int(nxt_t.item())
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
            "cuda_graph_active": self._graph_captured,
        }
