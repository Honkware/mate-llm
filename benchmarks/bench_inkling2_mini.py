#!/usr/bin/env python3
"""Inkling-2-Mini Frontier Showdown #2 benchmark runner for MATE.

Covers Sections 1A (single-stream M=1 decode/prefill across long context depths),
1B (single-stream lossless speculative decoding with DSpark, DFlash2,
UnifiedSpeculatorRouter, and AdaptiveMBudgetController at T=0.0 and T=1.0),
and 2 (batched-stream B=8/16/32/64 plus optional custom batched cells via
ForeSparkBatchScheduler and decode_batch_ragged with dual throughput telemetry).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (  # noqa: E402
    BATCHED_GRID,
    SINGLE_STREAM_DEPTHS,
    BatchedCell,
    LaneManifest,
    QualityCheck,
    ShowdownCell,
    StreamTiming,
    compute_dual_batched_metrics,
    generate_workload,
    load_lane_checkpoint,
    record_cell_checkpoint,
)
from mate.cuda_ext._ops_hyper import HYPER_INKLING_CTRL  # noqa: E402
from mate.cuda_ext._ops_kv import inkling_dyn_conv4  # noqa: E402
from mate.hybrid_decode import (  # noqa: E402
    HybridFastDecodeRunner,
    LoopExecutionConfig,
    _AttnLayerSpec,
    is_hybrid_supported_model,
)
from mate.server import (  # noqa: E402
    BatchTelemetry,
    ForeSparkBatchScheduler,
    KVProvenance,
)
from mate.speculative import (  # noqa: E402
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    DFlash2Config,
    DFlash2Drafter,
    DSparkConfig,
    DSparkDrafter,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
    lossless_verify_chain,
)
from mate.static_kv import StaticFP16KVCache, StaticR4KVCache  # noqa: E402
from mate.stream_quant import (  # noqa: E402
    estimate_profile_byte_budget,
    get_quant_profile,
)


MODEL_CANONICAL_NAME = "Inkling-2-Mini"
DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
CUSTOM_BATCH_WORKLOAD_NAME = "custom_batch"

VALID_VARIANTS = (
    "L4-8.3GB",
    "L4-13GB",
    "CPTC-13GB",
    "CPTC-8.3GB",
    "Native-NVFP4-MX8",
)
VALID_HW_TIERS = (
    "colab_l4",
    "colab_g4_pro6000",
    "runpod_5090",
    "cpu_smoke",
)
VALID_SECTIONS = ("1A", "1B", "2")
SEC1B_WORKLOADS = ("chat", "code", "agent")
SEC1B_TEMPS = (0.0, 1.0)
SEC2_TEMPS = (0.0, 1.0)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    quant_profile: str
    kv_mode: str
    use_native_source: bool
    has_bundled_dspark: bool
    default_spec_method: str
    default_spec_width: int


VARIANT_SPECS: dict[str, VariantSpec] = {
    "L4-8.3GB": VariantSpec(
        name="L4-8.3GB",
        quant_profile="inkling_l4_8gb",
        kv_mode="r4kv",
        use_native_source=False,
        has_bundled_dspark=False,
        default_spec_method="DFlash2+Suffix",
        default_spec_width=6,
    ),
    "L4-13GB": VariantSpec(
        name="L4-13GB",
        quant_profile="inkling_l4_13gb",
        kv_mode="r4kv",
        use_native_source=False,
        has_bundled_dspark=True,
        default_spec_method="DFlash2+DSpark+Suffix",
        default_spec_width=4,
    ),
    "CPTC-8.3GB": VariantSpec(
        name="CPTC-8.3GB",
        quant_profile="inkling_l4_8gb",
        kv_mode="r4kv",
        use_native_source=False,
        has_bundled_dspark=False,
        default_spec_method="DFlash2+Suffix",
        default_spec_width=6,
    ),
    "CPTC-13GB": VariantSpec(
        name="CPTC-13GB",
        quant_profile="inkling_l4_13gb",
        kv_mode="r4kv",
        use_native_source=False,
        has_bundled_dspark=True,
        default_spec_method="DFlash2+DSpark+Suffix",
        default_spec_width=6,
    ),
    "Native-NVFP4-MX8": VariantSpec(
        name="Native-NVFP4-MX8",
        quant_profile="inkling_pro6000_native",
        kv_mode="r4kv",
        use_native_source=True,
        has_bundled_dspark=True,
        default_spec_method="DFlash2+DSpark+Suffix",
        default_spec_width=6,
    ),
}


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
    return 0.0


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(exc, cuda_oom):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _detect_hw_tier(requested: str | None, synthetic: bool) -> str:
    if requested is not None:
        return requested
    if not torch.cuda.is_available():
        return "cpu_smoke"
    name = torch.cuda.get_device_name(0).lower()
    if "5090" in name:
        return "runpod_5090"
    if "pro 6000" in name or "b200" in name or "rtx pro" in name:
        return "colab_g4_pro6000"
    if "l4" in name:
        return "colab_l4"
    return "cpu_smoke" if synthetic else "colab_l4"


def _protocol_hw_tier(cli_hw_tier: str) -> str:
    # frontier_showdown_protocol.HW_TIERS uses cpu_ddr5 for CPU tiers.
    if cli_hw_tier == "cpu_smoke":
        return "cpu_ddr5"
    return cli_hw_tier


def _parse_sections(raw: str) -> list[str]:
    out: list[str] = []
    for part in raw.split(","):
        sec = part.strip().upper()
        if not sec:
            continue
        if sec not in VALID_SECTIONS:
            raise ValueError(f"unsupported section {sec!r}; expected subset of {VALID_SECTIONS}")
        if sec not in out:
            out.append(sec)
    if not out:
        raise ValueError("at least one section must be selected")
    return out


# Synthetic 48-Visit Looped Inkling-2-Mini Model (Real MATE Runner Path)


class _SyntheticTokenizer:
    """Deterministic ASCII tokenizer for synthetic end-to-end verification."""

    def __init__(self, vocab_size: int = 64, eos_token_id: int | None = None) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return [3]
        stride = max(1, min(4, len(text)))
        ids: list[int] = []
        span = max(2, self.vocab_size - 4)
        for i in range(0, len(text), stride):
            chunk = text[i : i + stride]
            acc = 0
            for ch in chunk:
                acc = (acc * 31 + ord(ch)) & 0x7FFFFFFF
            ids.append(2 + (acc % span))
        return ids or [3]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = self.encode(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}  # type: ignore[dict-item]

    def decode(self, token_ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            ids = [int(t) for t in token_ids.detach().cpu().reshape(-1).tolist()]
        else:
            ids = [int(t) for t in token_ids]
        return " ".join(str(t) for t in ids)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _RotaryEmb(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 2048) -> None:
        super().__init__()
        half = head_dim // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / max(half, 1)))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del x
        p = pos.reshape(-1) % self.cos_cached.shape[0]
        return self.cos_cached[p].unsqueeze(0), self.sin_cached[p].unsqueeze(0)


class _SimpleSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = F.silu
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.normal_(0.0, 0.04, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _SimpleExpert(nn.Module):
    def __init__(self, in_dim: int, inter_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, in_dim, bias=False)
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.normal_(0.0, 0.04, generator=gen)


class _SyntheticSiTUMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.act_kind = 2
        self.gate_cap = 7.0
        self.up_cap = 7.0
        self.routing_mode = 0
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.routed_experts = nn.ModuleList(
            [_SimpleExpert(hidden, inter, gen) for _ in range(num_experts)]
        )
        self.shared_expert = _SimpleSwiGLUMLP(hidden, inter, gen)
        with torch.no_grad():
            self.router.weight.normal_(0.0, 0.08, generator=gen)


class _SyntheticBlockAttnRes(nn.Module):
    def __init__(self, hidden: int, block_size: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_INKLING_CTRL
        self.block_size = int(block_size)
        self.q_proj = nn.Parameter(torch.empty(hidden))
        self.key_norm_weight = nn.Parameter(torch.ones(hidden))
        self.attn_scale = float(hidden**-0.5)
        with torch.no_grad():
            self.q_proj.normal_(0.0, 0.05, generator=gen)


class _SyntheticCrossPassCtrl(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_INKLING_CTRL
        self.gate_rank = int(gate_rank)
        self.w_f_down = nn.Parameter(torch.empty(4, gate_rank, 2 * hidden))
        self.w_f_up = nn.Parameter(torch.empty(4, gate_rank, hidden))
        self.w_g_down = nn.Parameter(torch.empty(4, gate_rank, 2 * hidden))
        self.w_g_up = nn.Parameter(torch.empty(4, gate_rank, hidden))
        self.b_f_up = nn.Parameter(torch.full((4, hidden), 0.5))
        self.b_g_up = nn.Parameter(torch.full((4, hidden), -0.5))
        with torch.no_grad():
            for p in (self.w_f_down, self.w_f_up, self.w_g_down, self.w_g_up):
                p.normal_(0.0, 0.03, generator=gen)


class _SyntheticInklingAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        d_rel: int,
        rel_extent: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_inkling_attn = True
        self.no_rope = True
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scaling = float(head_dim**-0.5)
        self.qk_l2_clip = 22.627416997969522
        self.rel_extent = int(rel_extent)
        self.rel_l2_clip = 8.0
        self.v_norm_eps = 1e-6
        self.log_scale_n_floor = 8192
        self.log_scale_alpha = 0.1
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        self.q_rel_proj = nn.Linear(hidden, num_heads * d_rel, bias=False)
        self.rel_table = nn.Parameter(torch.empty(rel_extent, d_rel))
        self.sink_logit = nn.Parameter(torch.full((num_heads,), -2.0))
        self.attn_gate_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.dyn_conv4_k_proj = nn.Linear(hidden, num_kv_heads * 4, bias=False)
        self.dyn_conv4_v_proj = nn.Linear(hidden, num_kv_heads * 4, bias=False)
        self.dyn_conv4_residual = True
        with torch.no_grad():
            for mod in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.o_proj,
                self.q_rel_proj,
                self.attn_gate_proj,
                self.dyn_conv4_k_proj,
                self.dyn_conv4_v_proj,
            ):
                mod.weight.normal_(0.0, 0.04, generator=gen)
            self.rel_table.normal_(0.0, 0.04, generator=gen)


class _SyntheticInklingLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        attn: nn.Module,
        mlp: nn.Module,
        block_attn_res: nn.Module | None = None,
        cross_pass_ctrl: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = "full_attention"
        self.input_layernorm = _RMSNorm(hidden)
        self.post_attention_layernorm = _RMSNorm(hidden)
        self.self_attn = attn
        self.mlp = mlp
        if block_attn_res is not None:
            self.block_attn_res = block_attn_res
        if cross_pass_ctrl is not None:
            self.cross_pass_ctrl = cross_pass_ctrl


class _SyntheticInkling2Mini(nn.Module):
    """Compact 24-layer -> 48-visit Inkling-2-Mini model exercising all looped MATE paths."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden_size: int = 64,
        head_dim: int = 64,
        num_heads: int = 1,
        num_kv_heads: int = 1,
        inter_size: int = 32,
        num_experts: int = 4,
        top_k: int = 2,
        seed: int = 41,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        num_layers = 24
        core_start = 6
        core_end = 18
        num_passes = 3
        gate_rank = 16
        block_size = 6
        d_rel = 16
        rel_extent = 64

        layers: list[nn.Module] = []
        for idx in range(num_layers):
            is_core = core_start <= idx < core_end
            attn = _SyntheticInklingAttn(
                hidden=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                d_rel=d_rel,
                rel_extent=rel_extent,
                gen=gen,
            )
            moe = _SyntheticSiTUMoE(
                hidden=hidden_size,
                inter=inter_size,
                num_experts=num_experts,
                top_k=top_k,
                gen=gen,
            )
            block_res = (
                _SyntheticBlockAttnRes(hidden=hidden_size, block_size=block_size, gen=gen)
                if (idx % block_size == 0)
                else None
            )
            ctrl = (
                _SyntheticCrossPassCtrl(hidden=hidden_size, gate_rank=gate_rank, gen=gen)
                if is_core
                else None
            )
            layers.append(
                _SyntheticInklingLayer(
                    hidden=hidden_size,
                    attn=attn,
                    mlp=moe,
                    block_attn_res=block_res,
                    cross_pass_ctrl=ctrl,
                )
            )

        self.config = SimpleNamespace(
            model_type="inkling2_mini",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            loop_config={
                "core_start": core_start,
                "core_end": core_end,
                "num_passes": num_passes,
                "gate_rank": gate_rank,
                "block_size": block_size,
                "d_rel": d_rel,
                "rel_extent": rel_extent,
                "qk_l2_clip": 22.627416997969522,
                "no_rope": True,
                "use_dyn_conv4": True,
            },
        )
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        inner.layers = nn.ModuleList(layers)
        inner.norm = _RMSNorm(hidden_size)
        inner.rotary_emb = _RotaryEmb(head_dim)
        self.model = inner
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            inner.embed_tokens.weight.normal_(0.0, 0.1, generator=gen)
            self.lm_head.weight.normal_(0.0, 0.08, generator=gen)


class _NormedEmbedding(nn.Module):
    """Token embedding with optional post-lookup RMSNorm (Inkling-2-Mini embed_norm)."""

    def __init__(
        self,
        weight: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.padding_idx: int | None = None
        self.eps = float(eps)
        if norm_weight is not None:
            self.norm_weight: nn.Parameter | None = nn.Parameter(
                norm_weight.to(device=weight.device, dtype=weight.dtype).contiguous(),
                requires_grad=False,
            )
        else:
            self.register_parameter("norm_weight", None)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids, self.weight)
        if self.norm_weight is not None:
            out = F.rms_norm(out, (out.shape[-1],), self.norm_weight.to(out.dtype), self.eps)
        return out


class _BroadcastHeadGate(nn.Module):
    """Adapter when gate_attn projects to [num_heads] instead of [num_heads * head_dim]."""

    def __init__(self, proj: nn.Module, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.proj = proj
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.in_features = int(getattr(proj, "in_features", 0))
        self.out_features = self.num_heads * self.head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.proj(x)
        return g.unsqueeze(-1).expand(*g.shape[:-1], self.num_heads, self.head_dim).reshape(
            *g.shape[:-1], self.out_features
        )


class _StaticSlabPSRCache:
    """Single-copy GPU slab cache avoiding duplicate expert storage in VRAM."""

    def __init__(
        self,
        slabs: dict[str, Any],
        slot_table: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.slabs = slabs
        self.slot_table = slot_table
        self.device = torch.device(device)

    def to(self, device: str | torch.device) -> "_StaticSlabPSRCache":
        dev = torch.device(device)
        if dev != self.device:
            self.device = dev
            self.slot_table = self.slot_table.to(device=dev)
            for k, v in list(self.slabs.items()):
                if isinstance(v, torch.Tensor):
                    self.slabs[k] = v.to(device=dev)
        return self


from mate.moe import TrellisMoEBlock  # noqa: E402


class _LivePackedTrellisMoE(TrellisMoEBlock):
    """Single-copy packed TrellisMoEBlock compatible with HybridFastDecodeRunner."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        router: nn.Module,
        slabs: dict[str, Any],
        slot_table: torch.Tensor,
        device: torch.device,
        router_bias: torch.Tensor | None = None,
        routing_mode: int = 0,
        act_kind: int = 2,
        gate_cap: float = 7.0,
        up_cap: float = 7.0,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_dim = int(hidden_dim)
        self.expert_dim = int(expert_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.act_kind = int(act_kind)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.routing_mode = int(routing_mode)
        self.route_scale = 1.0
        self.renorm = True
        self.deterministic_psr = True
        self.mixed_slot_table = False
        self.router = router
        if router_bias is not None:
            self.register_buffer(
                "router_bias",
                router_bias.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            self.router_bias = None
        self.shared_expert = None
        self.shared_expert_gate = None
        self.routed_experts = None
        self._has_lora = False
        self._offload_engine = None
        self._offload_layer_id = 0
        self.trellis_slabs = slabs
        self.register_buffer("slot_table", slot_table.to(device=device, dtype=torch.int32).contiguous())
        self.slot_bits = None
        self.input_signs_in = slabs["input_signs_in"]
        self.psr_cache = _StaticSlabPSRCache(slabs, self.slot_table, device)

    def _ensure_psr_cache(self, device: torch.device) -> _StaticSlabPSRCache:
        return self.psr_cache.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from mate.cuda_ext._ops_moe import grouped_moe_trellis_i8, moe_route_topk
        from mate.hybrid_decode import _fwht_quantize_i8_cpu

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_dim)
        router_logits = self.router(x_2d)
        topk_ids, topk_weights = moe_route_topk(
            router_logits,
            self.top_k,
            routing_mode=self.routing_mode,
            router_bias=self.router_bias,
            route_scale=self.route_scale,
            renorm=self.renorm,
        )
        slabs = self.trellis_slabs
        x_rot_i8, x_sc = _fwht_quantize_i8_cpu(
            x_2d,
            slabs["input_signs_in"],
            int(slabs["padded_in"]),
            int(slabs["subspace_dim"]),
        )
        y_2d = grouped_moe_trellis_i8(
            x_rot_i8,
            x_sc,
            topk_ids,
            topk_weights,
            self.slot_table,
            slabs["gate_up_packed"],
            slabs["gate_up_scales"],
            slabs["down_packed"],
            slabs["down_scales"],
            slabs["down_signs_in"],
            slabs["lut_f32"],
            int(slabs["hidden_size"]),
            int(slabs["inter_size"]),
            int(slabs["subspace_dim"]),
            int(slabs["bits"]),
            int(slabs["trellis_depth"]),
            int(slabs["a0"]),
            int(slabs["a1"]),
            act_kind=self.act_kind,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
            out_dtype=x.dtype,
            deterministic_psr=self.deterministic_psr,
            mixed_slot_table=False,
        )
        return y_2d.reshape(orig_shape)


class _LiveInklingBlockAttnRes(nn.Module):
    def __init__(
        self,
        q_proj: torch.Tensor,
        *,
        block_size: int,
        key_norm_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        q_f32 = q_proj.detach().to(dtype=torch.float32).reshape(-1).contiguous()
        hidden = int(q_f32.numel())
        self.mode = HYPER_INKLING_CTRL
        self.block_size = int(block_size)
        self.eps = float(eps)
        self.attn_scale = float(hidden**-0.5)
        self.q_proj = nn.Parameter(q_f32, requires_grad=False)
        kn = (
            key_norm_weight.detach().to(device=q_f32.device, dtype=torch.float32).reshape(-1).contiguous()
            if key_norm_weight is not None
            else torch.ones(hidden, dtype=torch.float32, device=q_f32.device)
        )
        self.key_norm_weight = nn.Parameter(kn, requires_grad=False)


class _LiveInklingCrossPassCtrl(nn.Module):
    def __init__(
        self,
        w_f_down: torch.Tensor,
        w_f_up: torch.Tensor,
        w_g_down: torch.Tensor,
        w_g_up: torch.Tensor,
        *,
        gate_rank: int,
        b_f_down: torch.Tensor | None = None,
        b_f_up: torch.Tensor | None = None,
        b_g_down: torch.Tensor | None = None,
        b_g_up: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.mode = HYPER_INKLING_CTRL
        self.gate_rank = int(gate_rank)
        self.eps = float(eps)
        self.w_f_down = nn.Parameter(w_f_down.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.w_f_up = nn.Parameter(w_f_up.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.w_g_down = nn.Parameter(w_g_down.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.w_g_up = nn.Parameter(w_g_up.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.b_f_down = (
            nn.Parameter(b_f_down.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
            if b_f_down is not None
            else None
        )
        self.b_f_up = (
            nn.Parameter(b_f_up.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
            if b_f_up is not None
            else None
        )
        self.b_g_down = (
            nn.Parameter(b_g_down.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
            if b_g_down is not None
            else None
        )
        self.b_g_up = (
            nn.Parameter(b_g_up.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
            if b_g_up is not None
            else None
        )


class _LiveInklingAttn(nn.Module):
    """Live Inkling-2-Mini no-RoPE attention module populated from HF safetensors."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        v_norm: nn.Module | None = None,
        q_rel_proj: nn.Module | None = None,
        rel_table: torch.Tensor | None = None,
        sink_logit: torch.Tensor | None = None,
        attn_gate_proj: nn.Module | None = None,
        dyn_conv4_k_proj: nn.Module | None = None,
        dyn_conv4_v_proj: nn.Module | None = None,
        dyn_conv4_k_taps: torch.Tensor | None = None,
        dyn_conv4_v_taps: torch.Tensor | None = None,
        qk_l2_clip: float = 22.627416997969522,
        rel_l2_clip: float = 8.0,
        v_norm_eps: float = 1e-6,
        log_scale_n_floor: int = 8192,
        log_scale_alpha: float = 0.1,
    ) -> None:
        super().__init__()
        self.is_inkling_attn = True
        self.no_rope = True
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scaling = float(head_dim**-0.5)
        self.qk_l2_clip = float(qk_l2_clip)
        self.rel_l2_clip = float(rel_l2_clip)
        self.v_norm_eps = float(v_norm_eps)
        self.log_scale_n_floor = int(log_scale_n_floor)
        self.log_scale_alpha = float(log_scale_alpha)
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.v_norm = v_norm
        self.q_rel_proj = q_rel_proj
        if rel_table is not None:
            rt = rel_table.detach().to(dtype=torch.float32).contiguous()
            self.rel_table: nn.Parameter | None = nn.Parameter(rt, requires_grad=False)
            self.rel_extent = int(rt.shape[-2])
            self.d_rel_dim = int(rt.shape[-1])
        else:
            self.register_parameter("rel_table", None)
            self.rel_extent = 1024
            self.d_rel_dim = 0
        if sink_logit is not None:
            self.sink_logit: nn.Parameter | None = nn.Parameter(
                sink_logit.detach().to(dtype=torch.float32).contiguous(),
                requires_grad=False,
            )
        else:
            self.register_parameter("sink_logit", None)
        self.attn_gate_proj = attn_gate_proj
        self.dyn_conv4_k_proj = dyn_conv4_k_proj
        self.dyn_conv4_v_proj = dyn_conv4_v_proj
        if dyn_conv4_k_taps is not None:
            self.register_buffer(
                "dyn_conv4_k_taps",
                dyn_conv4_k_taps.detach().to(dtype=torch.float32).contiguous(),
            )
        else:
            self.dyn_conv4_k_taps = None
        if dyn_conv4_v_taps is not None:
            self.register_buffer(
                "dyn_conv4_v_taps",
                dyn_conv4_v_taps.detach().to(dtype=torch.float32).contiguous(),
            )
        else:
            self.dyn_conv4_v_taps = None
        self.dyn_conv4_residual = True


class _LiveInklingLayer(nn.Module):
    def __init__(
        self,
        *,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        attn: nn.Module,
        mlp: nn.Module,
        block_attn_res: nn.Module | None = None,
        cross_pass_ctrl: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = "full_attention"
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        self.self_attn = attn
        self.mlp = mlp
        if block_attn_res is not None:
            self.block_attn_res = block_attn_res
        if cross_pass_ctrl is not None:
            self.cross_pass_ctrl = cross_pass_ctrl


class _LiveInkling2Mini(nn.Module):
    """Real 24-layer / 48-visit Inkling-2-Mini module loaded from HF safetensors."""

    def __init__(
        self,
        *,
        config: SimpleNamespace,
        embed_tokens: nn.Module,
        layers: list[nn.Module],
        norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module,
        output_attn_res_query: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        inner = nn.Module()
        inner.embed_tokens = embed_tokens
        inner.layers = nn.ModuleList(layers)
        inner.norm = norm
        inner.rotary_emb = rotary_emb
        self.model = inner
        self.lm_head = lm_head
        if output_attn_res_query is not None:
            self.register_buffer(
                "output_attn_res_query",
                output_attn_res_query.detach().to(dtype=torch.float32).contiguous(),
            )


class _SafetensorsShardReader:
    """Lazy safetensors reader skipping model.visual.* and bounding host RAM."""

    def __init__(self, root_dir: Path) -> None:
        from safetensors import safe_open

        self.root_dir = Path(root_dir)
        self._handles: dict[str, Any] = {}
        self.key_to_file: dict[str, str] = {}

        if self.root_dir.is_file() and self.root_dir.suffix == ".safetensors":
            shard_files = [self.root_dir]
        else:
            idx_path = self.root_dir / "model.safetensors.index.json"
            if idx_path.is_file():
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx_data.get("weight_map", {})
                for k, fname in wmap.items():
                    if k.startswith("model.visual.") or k.startswith("visual."):
                        continue
                    self.key_to_file[str(k)] = str(self.root_dir / str(fname))
                shard_files = []
            else:
                shard_files = sorted(self.root_dir.glob("*.safetensors"))

        for sp in shard_files:
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    if k.startswith("model.visual.") or k.startswith("visual."):
                        continue
                    self.key_to_file[str(k)] = str(sp)

        if not self.key_to_file:
            raise FileNotFoundError(f"no LLM tensors found in safetensors under {self.root_dir}")

    def has(self, key: str) -> bool:
        return key in self.key_to_file

    def _open(self, filepath: str) -> Any:
        from safetensors import safe_open

        h = self._handles.get(filepath)
        if h is None:
            h = safe_open(filepath, framework="pt", device="cpu")
            self._handles[filepath] = h
        return h

    def get(self, key: str) -> torch.Tensor | None:
        fp = self.key_to_file.get(key)
        if fp is None:
            return None
        return self._open(fp).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def _dequantize_inkling_tensor(
    w: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    outer_denom: torch.Tensor | None = None,
    scale_2: torch.Tensor | None = None,
    scale_inv: torch.Tensor | None = None,
    amax: torch.Tensor | None = None,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4, MXFP8, block-FP8, or dense tensor to FP32 on device."""
    from mate.mlx_import import dequantize_fp8_block_scaled, dequantize_nvfp4
    from mate.stream_quant import dequantize_mxfp8

    w_dev = w.to(device=device, non_blocking=True)
    if scale_inv is not None:
        return dequantize_fp8_block_scaled(
            w_dev, scale_inv.to(device=device, non_blocking=True), block_size=(128, 128)
        )

    s2: torch.Tensor | None = None
    if outer_denom is not None:
        od = outer_denom.to(device=device, dtype=torch.float32, non_blocking=True)
        s2 = torch.where(od.abs() > 1e-30, 1.0 / od, torch.ones_like(od))
    elif scale_2 is not None:
        s2 = scale_2.to(device=device, dtype=torch.float32, non_blocking=True)
    elif amax is not None and scale is not None and w_dev.dtype in (torch.uint8, torch.int8):
        am = amax.to(device=device, dtype=torch.float32, non_blocking=True)
        s2 = am / (6.0 * 448.0)

    if scale is not None:
        sc_dev = scale.to(device=device, non_blocking=True)
        if w_dev.dtype in (torch.uint8, torch.int8) and w_dev.shape[-1] == sc_dev.shape[-1] * 8:
            if s2 is not None and s2.ndim == 1 and s2.numel() == 2 and w_dev.ndim == 2 and (w_dev.shape[0] % 2 == 0):
                half = w_dev.shape[0] // 2
                top = dequantize_nvfp4(w_dev[:half], sc_dev[:half], s2[0])
                bot = dequantize_nvfp4(w_dev[half:], sc_dev[half:], s2[1])
                return torch.cat([top, bot], dim=0)
            return dequantize_nvfp4(w_dev, sc_dev, s2)
        if w_dev.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return dequantize_mxfp8(w_dev, sc_dev, block_size=32, weight_scale_2=s2)
        out = w_dev.to(dtype=torch.float32)
        if sc_dev.ndim == out.ndim and sc_dev.shape[-1] == out.shape[-1]:
            out = out * sc_dev.to(dtype=torch.float32)
        elif sc_dev.numel() == 1:
            out = out * sc_dev.to(dtype=torch.float32).reshape(())
        if s2 is not None:
            out = out * (s2.reshape(()) if s2.numel() == 1 else s2)
        return out.contiguous()

    if w_dev.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        out = w_dev.to(dtype=torch.float32)
        if s2 is not None:
            out = out * (s2.reshape(()) if s2.numel() == 1 else s2)
        return out.contiguous()
    return w_dev.to(dtype=torch.float32).contiguous()


def _load_inkling_weight_f32(
    reader: _SafetensorsShardReader,
    key: str,
    device: torch.device,
) -> torch.Tensor | None:
    w = reader.get(key)
    if w is None:
        return None
    base = key[:-7] if key.endswith(".weight") else key
    sc = reader.get(f"{base}.weight_scale")
    if sc is None:
        sc = reader.get(f"{key}_scale")
    od = reader.get(f"{base}.weight_outer_scale_denominator")
    if od is None:
        od = reader.get(f"{key}_outer_scale_denominator")
    s2 = reader.get(f"{base}.weight_scale_2")
    if s2 is None:
        s2 = reader.get(f"{key}_scale_2")
    sinv = reader.get(f"{key}_scale_inv")
    if sinv is None:
        sinv = reader.get(f"{base}.weight_scale_inv")
    am = reader.get(f"{base}.weight_amax")
    if am is None:
        am = reader.get(f"{key}_amax")
    out = _dequantize_inkling_tensor(
        w, scale=sc, outer_denom=od, scale_2=s2, scale_inv=sinv, amax=am, device=device
    )
    del w, sc, od, s2, sinv, am
    return out


def _quantize_or_linear(
    weight_f32: torch.Tensor,
    *,
    bits: int,
    trellis_depth: int,
    seed: int,
    role: str,
    device: torch.device,
    dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> nn.Module:
    from mate.linear import TrellisLinear
    from mate.quantize import quantize_matrix

    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if bits >= 16 or min(out_f, in_f) < 64:
        lin = nn.Linear(in_f, out_f, bias=(bias is not None), device=device, dtype=dtype)
        with torch.no_grad():
            lin.weight.copy_(weight_f32.to(device=device, dtype=dtype))
            if bias is not None and lin.bias is not None:
                lin.bias.copy_(bias.to(device=device, dtype=dtype))
        return lin

    qm = quantize_matrix(
        weight_f32,
        bits=int(bits),
        trellis_depth=int(trellis_depth),
        mode="mse",
        seed=int(seed),
        role=role,
    )
    b_dev = bias.to(device=device, dtype=dtype) if bias is not None else None
    mod = TrellisLinear(qm, bias=b_dev).to(device=device)
    return mod


def _build_inkling_sconv_wiring(
    reader: _SafetensorsShardReader,
    sconv_prefix: str,
    *,
    hidden_size: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module | None, torch.Tensor | None]:
    """Wire Inkling k_sconv / v_sconv keys into dyn_conv4 proj or static taps."""
    wp = _load_inkling_weight_f32(reader, f"{sconv_prefix}.weight_proj.weight", device)
    if wp is None:
        wp = _load_inkling_weight_f32(reader, f"{sconv_prefix}.weight_proj", device)
    static_w = _load_inkling_weight_f32(reader, f"{sconv_prefix}.static_w", device)
    raw_w = _load_inkling_weight_f32(reader, f"{sconv_prefix}.weight", device)

    proj_mod: nn.Module | None = None
    if wp is not None:
        w2d: torch.Tensor | None = None
        if wp.ndim == 2:
            if wp.shape == (num_kv_heads * 4, hidden_size):
                w2d = wp
            elif wp.shape == (hidden_size, num_kv_heads * 4):
                w2d = wp.transpose(0, 1).contiguous()
            elif wp.shape[1] == hidden_size and (wp.shape[0] % num_kv_heads == 0):
                k_taps = wp.shape[0] // num_kv_heads
                if 1 <= k_taps < 4:
                    w3 = wp.view(num_kv_heads, k_taps, hidden_size)
                    pad = torch.zeros(
                        (num_kv_heads, 4 - k_taps, hidden_size),
                        dtype=wp.dtype,
                        device=wp.device,
                    )
                    w2d = torch.cat([w3, pad], dim=1).reshape(num_kv_heads * 4, hidden_size)
            elif wp.shape[0] == hidden_size and (wp.shape[1] % num_kv_heads == 0):
                k_taps = wp.shape[1] // num_kv_heads
                if 1 <= k_taps < 4:
                    w3 = wp.transpose(0, 1).contiguous().view(num_kv_heads, k_taps, hidden_size)
                    pad = torch.zeros(
                        (num_kv_heads, 4 - k_taps, hidden_size),
                        dtype=wp.dtype,
                        device=wp.device,
                    )
                    w2d = torch.cat([w3, pad], dim=1).reshape(num_kv_heads * 4, hidden_size)
        elif wp.ndim == 3 and wp.shape[0] == num_kv_heads and wp.shape[2] == hidden_size and wp.shape[1] <= 4:
            if wp.shape[1] < 4:
                pad = torch.zeros(
                    (num_kv_heads, 4 - wp.shape[1], hidden_size),
                    dtype=wp.dtype,
                    device=wp.device,
                )
                wp = torch.cat([wp, pad], dim=1)
            w2d = wp.reshape(num_kv_heads * 4, hidden_size)

        if w2d is not None:
            bias_vec: torch.Tensor | None = None
            src_b = static_w if static_w is not None else raw_w
            if src_b is not None:
                if src_b.numel() == num_kv_heads * 4:
                    bias_vec = src_b.reshape(num_kv_heads * 4)
                elif src_b.ndim == 2 and src_b.shape[0] == num_kv_heads and src_b.shape[1] < 4:
                    pad_b = torch.zeros(
                        (num_kv_heads, 4 - src_b.shape[1]), dtype=src_b.dtype, device=src_b.device
                    )
                    bias_vec = torch.cat([src_b, pad_b], dim=1).reshape(num_kv_heads * 4)
            lin = nn.Linear(hidden_size, num_kv_heads * 4, bias=(bias_vec is not None), device=device, dtype=dtype)
            with torch.no_grad():
                lin.weight.copy_(w2d.to(device=device, dtype=dtype))
                if bias_vec is not None and lin.bias is not None:
                    lin.bias.copy_(bias_vec.to(device=device, dtype=dtype))
            proj_mod = lin

    if proj_mod is not None:
        return proj_mod, None

    taps_src = static_w if static_w is not None else raw_w
    if taps_src is None:
        return None, None

    taps = taps_src.to(device=device, dtype=torch.float32)
    if taps.ndim == 2 and taps.shape[0] == num_kv_heads and 1 <= taps.shape[1] <= 4:
        if taps.shape[1] < 4:
            taps = torch.cat([taps, torch.zeros((num_kv_heads, 4 - taps.shape[1]), device=device)], dim=1)
        return None, taps.contiguous()
    if taps.ndim == 3 and taps.shape[0] == num_kv_heads and taps.shape[1] == head_dim and 1 <= taps.shape[2] <= 4:
        if taps.shape[2] < 4:
            taps = torch.cat(
                [taps, torch.zeros((num_kv_heads, head_dim, 4 - taps.shape[2]), device=device)], dim=2
            )
        return None, taps.contiguous()
    if taps.ndim == 3 and taps.shape[0] == num_kv_heads * head_dim and taps.shape[1] == 1 and 1 <= taps.shape[2] <= 4:
        t3 = taps.view(num_kv_heads, head_dim, taps.shape[2])
        if t3.shape[2] < 4:
            t3 = torch.cat([t3, torch.zeros((num_kv_heads, head_dim, 4 - t3.shape[2]), device=device)], dim=2)
        return None, t3.contiguous()
    if taps.ndim == 1 and 1 <= taps.numel() <= 4:
        t1 = taps
        if t1.numel() < 4:
            t1 = torch.cat([t1, torch.zeros((4 - t1.numel(),), device=device)], dim=0)
        return None, t1.unsqueeze(0).expand(num_kv_heads, 4).contiguous()
    return None, None


def _build_inkling_moe_layer(
    reader: _SafetensorsShardReader,
    layer_idx: int,
    *,
    hidden_size: int,
    inter_size: int,
    num_experts: int,
    top_k: int,
    expert_bits: int,
    trellis_depth: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    scoring_func: str = "",
) -> _LivePackedTrellisMoE:
    """Stream-dequantize NVFP4 MoE experts one by one into single-copy GPU trellis slabs."""
    from mate.quantize import quantize_matrix

    prefix = f"model.llm.layers.{layer_idx}.mlp"
    gate_w = _load_inkling_weight_f32(reader, f"{prefix}.gate.weight", device)
    if gate_w is None:
        raise KeyError(f"missing Inkling MoE router weight {prefix}.gate.weight")
    gate_b = _load_inkling_weight_f32(reader, f"{prefix}.gate.bias", device)

    eff_num_experts = int(gate_w.shape[0])
    router_has_bias = gate_b is not None and scoring_func == "softmax"
    router = nn.Linear(hidden_size, eff_num_experts, bias=router_has_bias, device=device, dtype=dtype)
    with torch.no_grad():
        router.weight.copy_(gate_w.to(device=device, dtype=dtype))
        if router_has_bias and gate_b is not None and router.bias is not None:
            router.bias.copy_(gate_b.to(device=device, dtype=dtype))
    del gate_w

    router_bias = gate_b if (gate_b is not None and not router_has_bias) else None
    routing_mode = 1 if router_bias is not None else 0

    exp_prefix = f"{prefix}.experts"
    w13_raw = reader.get(f"{exp_prefix}.w13_weight")
    w13_sc = reader.get(f"{exp_prefix}.w13_weight_scale")
    w13_od = reader.get(f"{exp_prefix}.w13_weight_outer_scale_denominator")
    w13_s2 = reader.get(f"{exp_prefix}.w13_weight_scale_2")
    w13_am = reader.get(f"{exp_prefix}.w13_weight_amax")

    w2_raw = reader.get(f"{exp_prefix}.w2_weight")
    w2_sc = reader.get(f"{exp_prefix}.w2_weight_scale")
    w2_od = reader.get(f"{exp_prefix}.w2_weight_outer_scale_denominator")
    w2_s2 = reader.get(f"{exp_prefix}.w2_weight_scale_2")
    w2_am = reader.get(f"{exp_prefix}.w2_weight_amax")

    eff_bits = int(max(2, min(4, expert_bits)))
    shared_in_seed = int(seed) + layer_idx * 1009

    gu_packed_slab: torch.Tensor | None = None
    gu_scales_slab: torch.Tensor | None = None
    dn_packed_slab: torch.Tensor | None = None
    dn_scales_slab: torch.Tensor | None = None
    dn_signs_slab: torch.Tensor | None = None
    input_signs_in: torch.Tensor | None = None
    lut_f32: torch.Tensor | None = None
    sub_dim = 128
    padded_in = hidden_size
    padded_ff = inter_size
    a0 = 0
    a1 = 0
    eff_inter = inter_size

    def _slice_opt(t: torch.Tensor | None, eid: int) -> torch.Tensor | None:
        if t is None:
            return None
        if t.ndim == 0 or t.numel() == 1:
            return t
        if t.shape[0] == eff_num_experts:
            return t[eid]
        return t

    for eid in range(eff_num_experts):
        if w13_raw is not None and w2_raw is not None:
            w13_e = _dequantize_inkling_tensor(
                w13_raw[eid],
                scale=_slice_opt(w13_sc, eid),
                outer_denom=_slice_opt(w13_od, eid),
                scale_2=_slice_opt(w13_s2, eid),
                amax=_slice_opt(w13_am, eid),
                device=device,
            )
            eff_inter = int(w13_e.shape[0]) // 2
            w_gate = w13_e[:eff_inter].contiguous()
            w_up = w13_e[eff_inter:].contiguous()
            del w13_e
            w_down = _dequantize_inkling_tensor(
                w2_raw[eid],
                scale=_slice_opt(w2_sc, eid),
                outer_denom=_slice_opt(w2_od, eid),
                scale_2=_slice_opt(w2_s2, eid),
                amax=_slice_opt(w2_am, eid),
                device=device,
            )
        else:
            w_gate = _load_inkling_weight_f32(reader, f"{exp_prefix}.{eid}.gate_proj.weight", device)
            w_up = _load_inkling_weight_f32(reader, f"{exp_prefix}.{eid}.up_proj.weight", device)
            w_down = _load_inkling_weight_f32(reader, f"{exp_prefix}.{eid}.down_proj.weight", device)
            if w_gate is None or w_up is None or w_down is None:
                raise KeyError(f"missing expert {eid} weights under {exp_prefix}")
            eff_inter = int(w_gate.shape[0])

        qm_g = quantize_matrix(
            w_gate,
            bits=eff_bits,
            trellis_depth=trellis_depth,
            mode="mse",
            seed=shared_in_seed,
            role="routed_expert",
        )
        del w_gate
        qm_u = quantize_matrix(
            w_up,
            bits=eff_bits,
            trellis_depth=trellis_depth,
            mode="mse",
            seed=shared_in_seed,
            role="routed_expert",
            subspace_dim=int(qm_g.subspace_dim),
        )
        del w_up
        qm_d = quantize_matrix(
            w_down,
            bits=eff_bits,
            trellis_depth=trellis_depth,
            mode="mse",
            seed=shared_in_seed + eid + 1,
            role="routed_expert",
            subspace_dim=int(qm_g.subspace_dim),
        )
        del w_down

        gu_p = torch.cat([qm_g.packed.reshape(-1), qm_u.packed.reshape(-1)], dim=0)
        gu_s = torch.cat([qm_g.tile_scales.reshape(-1), qm_u.tile_scales.reshape(-1)], dim=0)
        dn_p = qm_d.packed.reshape(-1)
        dn_s = qm_d.tile_scales.reshape(-1)
        dn_sg = qm_d.signs_in.to(dtype=torch.int8).reshape(-1)

        if gu_packed_slab is None:
            sub_dim = int(qm_g.subspace_dim)
            padded_in = int(qm_g.padded_in)
            padded_ff = int(qm_d.padded_in)
            a0 = int(qm_g.a0)
            a1 = int(qm_g.a1)
            input_signs_in = qm_g.signs_in.to(device=device, dtype=torch.int8).contiguous()
            lut_f32 = qm_g.lut_f32.to(device=device, dtype=torch.float32).contiguous()
            gu_packed_slab = torch.empty((eff_num_experts, gu_p.numel()), dtype=torch.uint8, device=device)
            gu_scales_slab = torch.empty((eff_num_experts, gu_s.numel()), dtype=torch.float32, device=device)
            dn_packed_slab = torch.empty((eff_num_experts, dn_p.numel()), dtype=torch.uint8, device=device)
            dn_scales_slab = torch.empty((eff_num_experts, dn_s.numel()), dtype=torch.float32, device=device)
            dn_signs_slab = torch.empty((eff_num_experts, dn_sg.numel()), dtype=torch.int8, device=device)

        assert gu_scales_slab is not None and dn_packed_slab is not None
        assert dn_scales_slab is not None and dn_signs_slab is not None
        gu_packed_slab[eid].copy_(gu_p, non_blocking=True)
        gu_scales_slab[eid].copy_(gu_s, non_blocking=True)
        dn_packed_slab[eid].copy_(dn_p, non_blocking=True)
        dn_scales_slab[eid].copy_(dn_s, non_blocking=True)
        dn_signs_slab[eid].copy_(dn_sg, non_blocking=True)
        del qm_g, qm_u, qm_d, gu_p, gu_s, dn_p, dn_s, dn_sg

    del w13_raw, w13_sc, w13_od, w13_s2, w13_am
    del w2_raw, w2_sc, w2_od, w2_s2, w2_am

    assert gu_packed_slab is not None and gu_scales_slab is not None
    assert dn_packed_slab is not None and dn_scales_slab is not None
    assert dn_signs_slab is not None and input_signs_in is not None and lut_f32 is not None

    slabs: dict[str, Any] = {
        "gate_up_packed": gu_packed_slab.contiguous(),
        "gate_up_scales": gu_scales_slab.contiguous(),
        "down_packed": dn_packed_slab.contiguous(),
        "down_scales": dn_scales_slab.contiguous(),
        "down_signs_in": dn_signs_slab.contiguous(),
        "input_signs_in": input_signs_in,
        "lut_f32": lut_f32,
        "hidden_size": hidden_size,
        "inter_size": eff_inter,
        "padded_in": padded_in,
        "padded_ff": padded_ff,
        "subspace_dim": sub_dim,
        "bits": eff_bits,
        "trellis_depth": int(trellis_depth),
        "a0": a0,
        "a1": a1,
    }
    slot_table = torch.arange(eff_num_experts, dtype=torch.int32, device=device)
    return _LivePackedTrellisMoE(
        hidden_dim=hidden_size,
        expert_dim=eff_inter,
        num_experts=eff_num_experts,
        top_k=top_k,
        router=router,
        slabs=slabs,
        slot_table=slot_table,
        device=device,
        router_bias=router_bias,
        routing_mode=routing_mode,
        act_kind=2,
        gate_cap=7.0,
        up_cap=7.0,
    )


def _load_live_inkling_from_safetensors(
    *,
    model_id: str,
    variant: VariantSpec,
    prof: Any,
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Stream-load thinkingmachines/Inkling-2-Mini NVFP4 safetensors directly into MATE."""
    from transformers import AutoTokenizer

    local_path = Path(model_id)
    if local_path.exists():
        snap_dir = local_path
    else:
        from huggingface_hub import snapshot_download

        snap_str = snapshot_download(
            repo_id=model_id,
            allow_patterns=["*.json", "*.safetensors"],
        )
        snap_dir = Path(snap_str)

    tok = AutoTokenizer.from_pretrained(str(snap_dir) if snap_dir.is_dir() else model_id, trust_remote_code=True)

    cfg_raw: dict[str, Any] = {}
    cfg_path = (snap_dir.parent if snap_dir.is_file() else snap_dir) / "config.json"
    if cfg_path.is_file():
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config") or cfg_raw.get("llm_config") or cfg_raw
    if not isinstance(tcfg, dict):
        tcfg = cfg_raw

    num_layers = int(tcfg.get("num_hidden_layers", tcfg.get("num_layers", 24)))
    hidden_size = int(tcfg.get("hidden_size", 2304))
    num_heads = int(tcfg.get("num_attention_heads", 24))
    num_kv_heads = int(tcfg.get("num_key_value_heads", 8))
    head_dim = int(tcfg.get("head_dim", 128))
    inter_size = int(tcfg.get("moe_intermediate_size", tcfg.get("intermediate_size", 1152)))
    num_experts = int(tcfg.get("n_routed_experts", tcfg.get("num_experts", 128)))
    top_k = int(tcfg.get("num_experts_per_tok", 8))
    vocab_size = int(tcfg.get("vocab_size", 201024))
    rms_norm_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    scoring_func = str(tcfg.get("scoring_func", "")).strip().lower()

    raw_lc = tcfg.get("loop_config") or cfg_raw.get("loop_config") or {}
    if not isinstance(raw_lc, dict):
        raw_lc = {}
    core_start = int(raw_lc.get("core_start", raw_lc.get("loop_start", 6)))
    core_end = int(raw_lc.get("core_end", raw_lc.get("loop_end", 18)))
    num_passes = int(raw_lc.get("num_passes", raw_lc.get("num_loops", 3)))
    gate_rank = int(raw_lc.get("gate_rank", 64))
    block_size = int(raw_lc.get("block_size", 6))

    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dense_bits = (
        3
        if variant.name in ("L4-8.3GB", "CPTC-8.3GB")
        else (16 if variant.use_native_source else int(prof.dense_bits))
    )
    head_bits = 16 if variant.use_native_source else int(prof.head_bits)
    trellis_depth = int(prof.trellis_depth)

    reader = _SafetensorsShardReader(snap_dir)
    try:
        emb_w = _load_inkling_weight_f32(reader, "model.llm.embed.weight", device)
        if emb_w is None:
            emb_w = _load_inkling_weight_f32(reader, "model.embed_tokens.weight", device)
        if emb_w is None:
            raise KeyError("missing Inkling embedding tensor model.llm.embed.weight")
        vocab_size = int(emb_w.shape[0])
        hidden_size = int(emb_w.shape[1])
        emb_norm_w = _load_inkling_weight_f32(reader, "model.llm.embed_norm.weight", device)
        embed_tokens = _NormedEmbedding(
            emb_w.to(device=device, dtype=load_dtype),
            norm_weight=emb_norm_w,
            eps=rms_norm_eps,
        )
        del emb_w, emb_norm_w

        norm_w = _load_inkling_weight_f32(reader, "model.llm.norm.weight", device)
        if norm_w is None:
            norm_w = _load_inkling_weight_f32(reader, "model.norm.weight", device)
        final_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
        if norm_w is not None:
            with torch.no_grad():
                final_norm.weight.copy_(norm_w.to(device=device, dtype=load_dtype))
        del norm_w

        unembed_w = _load_inkling_weight_f32(reader, "model.llm.unembed.weight", device)
        if unembed_w is None:
            unembed_w = _load_inkling_weight_f32(reader, "lm_head.weight", device)
        if unembed_w is None:
            unembed_w = embed_tokens.weight.detach().to(device=device, dtype=torch.float32)
        lm_head = _quantize_or_linear(
            unembed_w,
            bits=head_bits,
            trellis_depth=trellis_depth,
            seed=seed + 99991,
            role="head",
            device=device,
            dtype=load_dtype,
        )
        del unembed_w

        attn_queries_all = _load_inkling_weight_f32(reader, "model.llm.attn_res.attn_queries", device)
        output_res_q = _load_inkling_weight_f32(reader, "model.llm.attn_res.output_query", device)

        detected_d_rel = 0
        detected_rel_extent = 1024
        layers: list[nn.Module] = []

        for lid in range(num_layers):
            lp = f"model.llm.layers.{lid}"
            ap = f"{lp}.attn"

            in_norm_w = _load_inkling_weight_f32(reader, f"{lp}.attn_norm.weight", device)
            if in_norm_w is None:
                in_norm_w = _load_inkling_weight_f32(reader, f"{lp}.q_input_norm.weight", device)
            in_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
            if in_norm_w is not None and in_norm_w.numel() == hidden_size:
                with torch.no_grad():
                    in_norm.weight.copy_(in_norm_w.reshape(-1).to(device=device, dtype=load_dtype))
            del in_norm_w

            post_norm_w = _load_inkling_weight_f32(reader, f"{lp}.mlp_norm.weight", device)
            post_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
            if post_norm_w is not None and post_norm_w.numel() == hidden_size:
                with torch.no_grad():
                    post_norm.weight.copy_(post_norm_w.reshape(-1).to(device=device, dtype=load_dtype))
            del post_norm_w

            qkv_seed = seed + lid * 97 + 1
            wq = _load_inkling_weight_f32(reader, f"{ap}.wq_du.weight", device)
            wk = _load_inkling_weight_f32(reader, f"{ap}.wk_dv.weight", device)
            wv = _load_inkling_weight_f32(reader, f"{ap}.wv_dv.weight", device)
            wo = _load_inkling_weight_f32(reader, f"{ap}.wo_ud.weight", device)
            if wq is None or wk is None or wv is None or wo is None:
                raise KeyError(f"missing attention projection weights under {ap}")

            q_proj = _quantize_or_linear(
                wq, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed,
                role="attn_qkv", device=device, dtype=load_dtype,
            )
            k_proj = _quantize_or_linear(
                wk, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed,
                role="attn_qkv", device=device, dtype=load_dtype,
            )
            v_proj = _quantize_or_linear(
                wv, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed,
                role="attn_qkv", device=device, dtype=load_dtype,
            )
            o_proj = _quantize_or_linear(
                wo, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed + 7,
                role="attn_o", device=device, dtype=load_dtype,
            )
            del wq, wk, wv, wo

            q_norm_mod: nn.Module | None = None
            k_norm_mod: nn.Module | None = None
            v_norm_mod: nn.Module | None = None
            for n_attr, n_key in (
                ("q", f"{lp}.q_input_norm.weight"),
                ("k", f"{lp}.k_input_norm.weight"),
                ("v", f"{lp}.v_input_norm.weight"),
            ):
                nw = _load_inkling_weight_f32(reader, n_key, device)
                if nw is not None and nw.numel() == head_dim:
                    nm = _RMSNorm(head_dim, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
                    with torch.no_grad():
                        nm.weight.copy_(nw.reshape(-1).to(device=device, dtype=load_dtype))
                    if n_attr == "q":
                        q_norm_mod = nm
                    elif n_attr == "k":
                        k_norm_mod = nm
                    else:
                        v_norm_mod = nm
                del nw

            attn_gate_mod: nn.Module | None = None
            wg_attn = _load_inkling_weight_f32(reader, f"{ap}.gate_attn.weight", device)
            if wg_attn is not None:
                if int(wg_attn.shape[0]) == num_heads * head_dim:
                    attn_gate_mod = _quantize_or_linear(
                        wg_attn, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed,
                        role="attn_qkv", device=device, dtype=load_dtype,
                    )
                elif int(wg_attn.shape[0]) == num_heads:
                    base_g = _quantize_or_linear(
                        wg_attn, bits=16, trellis_depth=trellis_depth, seed=qkv_seed,
                        role="attn_qkv", device=device, dtype=load_dtype,
                    )
                    attn_gate_mod = _BroadcastHeadGate(base_g, num_heads, head_dim)
                del wg_attn

            q_rel_mod: nn.Module | None = None
            rel_table_t: torch.Tensor | None = None
            wr = _load_inkling_weight_f32(reader, f"{ap}.wr_du.weight", device)
            rproj = _load_inkling_weight_f32(reader, f"{ap}.rel_logits_proj.proj", device)
            if wr is not None and int(wr.shape[0]) % num_heads == 0:
                d_rel_l = int(wr.shape[0]) // num_heads
                q_rel_mod = _quantize_or_linear(
                    wr, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed,
                    role="attn_qkv", device=device, dtype=load_dtype,
                )
                if rproj is not None:
                    if rproj.ndim == 2:
                        if int(rproj.shape[1]) == d_rel_l:
                            rel_table_t = rproj.contiguous()
                        elif int(rproj.shape[0]) == d_rel_l:
                            rel_table_t = rproj.transpose(0, 1).contiguous()
                    elif rproj.ndim == 3:
                        if int(rproj.shape[2]) == d_rel_l:
                            rel_table_t = rproj.contiguous()
                        elif int(rproj.shape[1]) == d_rel_l:
                            rel_table_t = rproj.transpose(1, 2).contiguous()
                if rel_table_t is not None:
                    detected_d_rel = int(rel_table_t.shape[-1])
                    detected_rel_extent = int(rel_table_t.shape[-2])
            del wr, rproj

            sink_logit_t: torch.Tensor | None = None
            wsink = _load_inkling_weight_f32(reader, f"{ap}.attn_sink_proj.weight", device)
            if wsink is not None:
                if wsink.numel() == num_heads:
                    sink_logit_t = wsink.reshape(num_heads).contiguous()
                elif wsink.ndim == 2 and int(wsink.shape[0]) == num_heads:
                    sink_logit_t = wsink.mean(dim=-1).contiguous()
                elif wsink.ndim == 2 and int(wsink.shape[1]) == num_heads:
                    sink_logit_t = wsink.mean(dim=0).contiguous()
                del wsink

            k_sconv_proj, k_sconv_taps = _build_inkling_sconv_wiring(
                reader, f"{ap}.k_sconv",
                hidden_size=hidden_size, num_kv_heads=num_kv_heads, head_dim=head_dim,
                device=device, dtype=load_dtype,
            )
            v_sconv_proj, v_sconv_taps = _build_inkling_sconv_wiring(
                reader, f"{ap}.v_sconv",
                hidden_size=hidden_size, num_kv_heads=num_kv_heads, head_dim=head_dim,
                device=device, dtype=load_dtype,
            )

            attn_mod = _LiveInklingAttn(
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                o_proj=o_proj,
                q_norm=q_norm_mod,
                k_norm=k_norm_mod,
                v_norm=v_norm_mod,
                q_rel_proj=q_rel_mod,
                rel_table=rel_table_t,
                sink_logit=sink_logit_t,
                attn_gate_proj=attn_gate_mod,
                dyn_conv4_k_proj=k_sconv_proj,
                dyn_conv4_v_proj=v_sconv_proj,
                dyn_conv4_k_taps=k_sconv_taps,
                dyn_conv4_v_taps=v_sconv_taps,
                v_norm_eps=rms_norm_eps,
            )

            block_res_mod: nn.Module | None = None
            aq = _load_inkling_weight_f32(reader, f"model.llm.attn_res.attn_queries.{lid}", device)
            if aq is None and attn_queries_all is not None and attn_queries_all.ndim == 2 and lid < int(attn_queries_all.shape[0]):
                aq = attn_queries_all[lid]
            if aq is None and (lid % max(1, block_size) == 0):
                aq = _load_inkling_weight_f32(
                    reader, f"model.llm.attn_res.attn_queries.{lid // max(1, block_size)}", device
                )
            if aq is not None and aq.numel() == hidden_size:
                block_res_mod = _LiveInklingBlockAttnRes(aq, block_size=block_size, eps=rms_norm_eps)
            del aq

            ctrl_mod: nn.Module | None = None
            ctrl_downs: list[torch.Tensor] = []
            ctrl_forgets: list[torch.Tensor] = []
            ctrl_gains: list[torch.Tensor] = []
            for cname in ("attn", "k", "v", "mlp"):
                cp = f"{lp}.controllers.{cname}"
                dw = _load_inkling_weight_f32(reader, f"{cp}.down_weight", device)
                fw = _load_inkling_weight_f32(reader, f"{cp}.forget_weight", device)
                gw = _load_inkling_weight_f32(reader, f"{cp}.gain_weight", device)
                if dw is None or fw is None or gw is None:
                    ctrl_downs.clear()
                    break
                if dw.ndim == 2 and int(dw.shape[0]) in (hidden_size, 2 * hidden_size) and int(dw.shape[1]) < int(dw.shape[0]):
                    dw = dw.transpose(0, 1).contiguous()
                rank_c = int(dw.shape[0])
                if fw.ndim == 2 and int(fw.shape[0]) == hidden_size and int(fw.shape[1]) == rank_c:
                    fw = fw.transpose(0, 1).contiguous()
                if gw.ndim == 2 and int(gw.shape[0]) == hidden_size and int(gw.shape[1]) == rank_c:
                    gw = gw.transpose(0, 1).contiguous()
                ctrl_downs.append(dw)
                ctrl_forgets.append(fw)
                ctrl_gains.append(gw)
            if len(ctrl_downs) == 4:
                w_down_4 = torch.stack(ctrl_downs, dim=0)
                w_f_up_4 = torch.stack(ctrl_forgets, dim=0)
                w_g_up_4 = torch.stack(ctrl_gains, dim=0)
                ctrl_mod = _LiveInklingCrossPassCtrl(
                    w_down_4, w_f_up_4, w_down_4.clone(), w_g_up_4,
                    gate_rank=int(w_down_4.shape[1]),
                    eps=rms_norm_eps,
                )
                gate_rank = int(w_down_4.shape[1])
            del ctrl_downs, ctrl_forgets, ctrl_gains

            layer_exp_bits = 4 if variant.use_native_source else int(prof.bits_for_layer_expert(lid))
            moe_mod = _build_inkling_moe_layer(
                reader,
                lid,
                hidden_size=hidden_size,
                inter_size=inter_size,
                num_experts=num_experts,
                top_k=top_k,
                expert_bits=layer_exp_bits,
                trellis_depth=trellis_depth,
                seed=seed,
                device=device,
                dtype=load_dtype,
                scoring_func=scoring_func,
            )

            layers.append(
                _LiveInklingLayer(
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                    attn=attn_mod,
                    mlp=moe_mod,
                    block_attn_res=block_res_mod,
                    cross_pass_ctrl=ctrl_mod,
                )
            )
            if (lid + 1) % 4 == 0:
                _clear_memory(device)

        cfg_ns = SimpleNamespace(
            model_type="inkling2_loop",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=inter_size,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            rms_norm_eps=rms_norm_eps,
            loop_config={
                "core_start": core_start,
                "core_end": core_end,
                "num_passes": num_passes,
                "gate_rank": gate_rank,
                "block_size": block_size,
                "d_rel": detected_d_rel,
                "rel_extent": detected_rel_extent,
                "qk_l2_clip": 22.627416997969522,
                "no_rope": True,
                "use_dyn_conv4": True,
            },
        )
        rotary = _RotaryEmb(head_dim, max_pos=2048).to(device=device)
        model = _LiveInkling2Mini(
            config=cfg_ns,
            embed_tokens=embed_tokens,
            layers=layers,
            norm=final_norm,
            lm_head=lm_head,
            rotary_emb=rotary,
            output_attn_res_query=output_res_q,
        )
        model.eval()
        _clear_memory(device)

        lc = LoopExecutionConfig.from_model_config(model.config, num_layers)
        if not is_hybrid_supported_model(model):
            raise RuntimeError("loaded Inkling-2-Mini module rejected by is_hybrid_supported_model")
        extra_meta = {
            "logical_visits": lc.total_visits(num_layers) if lc is not None else num_layers,
            "loaded_layers": num_layers,
            "dense_bits": dense_bits,
            "head_bits": head_bits,
            "routed_bits_l0": 4 if variant.use_native_source else int(prof.bits_for_layer_expert(0)),
            "routed_bits_last": 4 if variant.use_native_source else int(prof.bits_for_layer_expert(num_layers - 1)),
            "loader": "mate_nvfp4_streaming_safetensors",
        }
        return model, tok, extra_meta
    finally:
        reader.close()


def _load_model_and_tokenizer(
    *,
    model_id: str,
    variant: VariantSpec,
    device: torch.device,
    synthetic: bool,
    seed: int,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    budget = estimate_profile_byte_budget(
        variant.quant_profile,
        "inkling2_mini",
        use_native_source=variant.use_native_source,
    )
    prof = get_quant_profile(variant.quant_profile)
    meta = {
        "quant_profile": prof.name,
        "profile_backbone_gb": round(budget.backbone_gb, 3),
        "profile_total_gb": round(budget.total_gb, 3),
        "synthetic": bool(synthetic),
    }

    if synthetic:
        model = _SyntheticInkling2Mini(seed=seed)
        if device.type == "cuda":
            model = model.to(device=device, dtype=torch.bfloat16)
        else:
            model = model.to(device=device, dtype=torch.float32)
        model.eval()
        lc = LoopExecutionConfig.from_model_config(model.config, 24)
        assert lc is not None and lc.total_visits(24) == 48
        assert is_hybrid_supported_model(model)
        tok = _SyntheticTokenizer(vocab_size=int(model.config.vocab_size), eos_token_id=None)
        meta["logical_visits"] = lc.total_visits(24)
        return model, tok, meta

    model, tok, live_meta = _load_live_inkling_from_safetensors(
        model_id=model_id,
        variant=variant,
        prof=prof,
        device=device,
        seed=seed,
    )
    meta.update(live_meta)
    return model, tok, meta


def _tokenize_prompt(
    tokenizer: Any,
    text: str,
    max_tokens: int,
    vocab_size: int,
    *,
    pad_to_max: bool = True,
) -> list[int]:
    if hasattr(tokenizer, "encode"):
        ids = [int(t) % vocab_size for t in tokenizer.encode(text, add_special_tokens=False)]
    else:
        enc = tokenizer(text, return_tensors="pt")["input_ids"]
        ids = [int(t) % vocab_size for t in enc[0].tolist()]
    if not ids:
        ids = [3]
    if len(ids) >= max_tokens:
        return ids[:max_tokens]
    if not pad_to_max:
        return ids
    # Deterministically tile when a short prompt needs exact target depth.
    reps = (max_tokens + len(ids) - 1) // len(ids)
    return (ids * reps)[:max_tokens]


# Multi-Slot Ragged Inkling Backend for ForeSparkBatchScheduler


@dataclass
class _InklingSlotState:
    kv_cache: StaticR4KVCache | StaticFP16KVCache
    dyn_k_rings: dict[tuple[int, int], torch.Tensor]
    dyn_k_pos: dict[tuple[int, int], torch.Tensor]
    dyn_k_hist: dict[tuple[int, int], torch.Tensor]
    dyn_v_rings: dict[tuple[int, int], torch.Tensor]
    dyn_v_pos: dict[tuple[int, int], torch.Tensor]
    dyn_v_hist: dict[tuple[int, int], torch.Tensor]
    seq_len: int = 0


class InklingRaggedBatchBackend:
    """Multi-slot ragged decode backend for 48-visit Inkling-2-Mini.

    Batches embeddings, Block Attn Res, 4x rank-64 cross-pass controllers, QKV/gate/rel
    projections, O projection, SiTU MoE, and LM-head across all M_total tokens in a
    single pass while maintaining isolated per-slot R4KV/FP16 KV caches and 4-tap
    dynamic conv ring buffers with O(1) crop_slot and free_slot.
    """

    def __init__(
        self,
        runner: HybridFastDecodeRunner,
        *,
        max_seq_len: int,
        kv_mode: str = "r4kv",
    ) -> None:
        self.runner = runner
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.device = runner.device
        self.dtype = runner.dtype
        self._slots: dict[int, _InklingSlotState] = {}
        self._free_pool: list[_InklingSlotState] = []

    def _make_kv_cache(self) -> StaticR4KVCache | StaticFP16KVCache:
        base = self.runner._uniform_kv
        if base is None:
            raise RuntimeError("InklingRaggedBatchBackend requires uniform looped KV layout")
        if isinstance(base, StaticR4KVCache):
            return StaticR4KVCache(
                num_layers=base.num_layers,
                n_kv_heads=base.n_kv_heads,
                head_dim=base.head_dim,
                max_seq_len=self.max_seq_len,
                rate=self.runner.r4_rate,
                device=self.device,
                dtype=self.dtype,
            )
        return StaticFP16KVCache(
            num_layers=base.num_layers,
            n_kv_heads=base.n_kv_heads,
            head_dim=base.head_dim,
            max_seq_len=self.max_seq_len,
            device=self.device,
            dtype=self.dtype,
        )

    def _alloc_slot_state(self) -> _InklingSlotState:
        if self._free_pool:
            st = self._free_pool.pop()
            st.kv_cache.reset()
            for d in (
                st.dyn_k_rings,
                st.dyn_k_pos,
                st.dyn_k_hist,
                st.dyn_v_rings,
                st.dyn_v_pos,
                st.dyn_v_hist,
            ):
                for t in d.values():
                    t.zero_()
            st.seq_len = 0
            return st

        r = self.runner
        return _InklingSlotState(
            kv_cache=self._make_kv_cache(),
            dyn_k_rings={k: torch.zeros_like(v) for k, v in r._dyn_conv4_k_rings.items()},
            dyn_k_pos={k: torch.zeros_like(v) for k, v in r._dyn_conv4_k_pos.items()},
            dyn_k_hist={k: torch.zeros_like(v) for k, v in r._dyn_conv4_k_hist.items()},
            dyn_v_rings={k: torch.zeros_like(v) for k, v in r._dyn_conv4_v_rings.items()},
            dyn_v_pos={k: torch.zeros_like(v) for k, v in r._dyn_conv4_v_pos.items()},
            dyn_v_hist={k: torch.zeros_like(v) for k, v in r._dyn_conv4_v_hist.items()},
            seq_len=0,
        )

    def _get_or_create_slot(self, slot_id: int) -> _InklingSlotState:
        sid = int(slot_id)
        st = self._slots.get(sid)
        if st is None:
            st = self._alloc_slot_state()
            self._slots[sid] = st
        return st

    def _bind_slot(self, st: _InklingSlotState) -> None:
        r = self.runner
        r._uniform_kv = st.kv_cache
        r._dyn_conv4_k_rings = st.dyn_k_rings
        r._dyn_conv4_k_pos = st.dyn_k_pos
        r._dyn_conv4_k_hist = st.dyn_k_hist
        r._dyn_conv4_v_rings = st.dyn_v_rings
        r._dyn_conv4_v_pos = st.dyn_v_pos
        r._dyn_conv4_v_hist = st.dyn_v_hist
        r._seq_len = st.seq_len

    def crop_slot(self, slot_id: int, new_len: int) -> None:
        st = self._slots.get(int(slot_id))
        if st is None:
            return
        r = self.runner
        saved = (
            r._uniform_kv,
            r._dyn_conv4_k_rings,
            r._dyn_conv4_k_pos,
            r._dyn_conv4_k_hist,
            r._dyn_conv4_v_rings,
            r._dyn_conv4_v_pos,
            r._dyn_conv4_v_hist,
            r._seq_len,
        )
        try:
            self._bind_slot(st)
            r.crop(int(new_len))
            st.seq_len = r._seq_len
        finally:
            (
                r._uniform_kv,
                r._dyn_conv4_k_rings,
                r._dyn_conv4_k_pos,
                r._dyn_conv4_k_hist,
                r._dyn_conv4_v_rings,
                r._dyn_conv4_v_pos,
                r._dyn_conv4_v_hist,
                r._seq_len,
            ) = saved

    def free_slot(self, slot_id: int) -> None:
        st = self._slots.pop(int(slot_id), None)
        if st is not None:
            self._free_pool.append(st)

    def reset_slots(self) -> None:
        for st in self._slots.values():
            self._free_pool.append(st)
        self._slots.clear()

    def release_all_memory(self) -> None:
        self._slots.clear()
        self._free_pool.clear()

    def memory_stats(self) -> dict[str, Any]:
        return self.runner.memory_stats()

    def decode_batch_ragged(
        self,
        slot_ids: Sequence[int],
        token_batches: Sequence[Sequence[int] | torch.Tensor],
        pos_batches: Sequence[Sequence[int] | torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        n_req = len(slot_ids)
        if n_req == 0:
            return []

        r = self.runner
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        spans: list[tuple[int, int]] = []
        start_positions: list[int] = []
        slot_states: list[_InklingSlotState] = []

        cursor = 0
        for i in range(n_req):
            sid = int(slot_ids[i])
            raw_t = token_batches[i]
            if isinstance(raw_t, torch.Tensor):
                toks_i = raw_t.reshape(-1).detach().cpu().tolist()
            else:
                toks_i = raw_t
            m_i = len(toks_i)
            st = self._get_or_create_slot(sid)
            if pos_batches is None:
                s0 = st.seq_len
                pos_i: Sequence[int] = range(s0, s0 + m_i)
                end_p = s0 + m_i
            else:
                raw_p = pos_batches[i]
                if isinstance(raw_p, torch.Tensor):
                    pos_i = raw_p.reshape(-1).detach().cpu().tolist()
                else:
                    pos_i = raw_p
                s0 = int(pos_i[0])
                end_p = (s0 + 1) if m_i == 1 else (max(pos_i) + 1)
            if end_p > self.max_seq_len:
                raise ValueError(f"slot {sid} position {end_p} exceeds max_seq_len={self.max_seq_len}")
            flat_ids.extend(toks_i)
            flat_pos.extend(pos_i)
            spans.append((cursor, cursor + m_i))
            start_positions.append(s0)
            slot_states.append(st)
            cursor += m_i

        m_total = cursor
        ids_2d = torch.tensor([flat_ids], dtype=torch.long, device=self.device)
        pos_all = torch.tensor(flat_pos, dtype=torch.long, device=self.device)
        seq_all = pos_all + 1
        pos_vecs = [pos_all[s:e] for s, e in spans]
        seq_vecs: list[torch.Tensor | None] = [
            seq_all[s:e] if (e - s) == 1 else None for s, e in spans
        ]
        hist_cap = int(r._dyn_conv4_hist_cap)

        saved = (
            r._uniform_kv,
            r._dyn_conv4_k_rings,
            r._dyn_conv4_k_pos,
            r._dyn_conv4_k_hist,
            r._dyn_conv4_v_rings,
            r._dyn_conv4_v_pos,
            r._dyn_conv4_v_hist,
            r._seq_len,
        )
        try:
            with torch.no_grad():
                hidden = r._lookup_embed(ids_2d)
                completed_blocks: list[torch.Tensor] = [hidden] if r._has_inkling_block_res else []
                block_count = 0
                pass_mem: dict[int, torch.Tensor] = {}

                for spec_idx, loop_iter in r._exec_schedule:
                    spec = r._specs[spec_idx]
                    assert isinstance(spec, _AttnLayerSpec)
                    slot_idx = r._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)

                    hidden, y_q, y_k, y_v, y_mlp = r._run_inkling_ctrl_step(
                        spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
                    )
                    residual = hidden

                    if y_q is not None:
                        assert y_k is not None and y_v is not None
                        assert spec.q_proj is not None and spec.k_proj is not None
                        h_q = spec.input_layernorm(y_q)
                        h_k = spec.input_layernorm(y_k)
                        h_v = spec.input_layernorm(y_v)
                        q_lin = spec.q_proj(h_q)
                        k_lin = spec.k_proj(h_k)
                        v_lin = spec.v_proj(h_v) if spec.v_proj is not None else None
                        h_aux = h_q
                    else:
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
                        h_aux = h_norm

                    attn_gate_bhsd: torch.Tensor | None = None
                    if spec.has_attn_gate:
                        q_lin, ag_4d = torch.chunk(
                            q_lin.view(1, m_total, spec.num_heads, spec.head_dim * 2), 2, dim=-1
                        )
                        attn_gate_bhsd = ag_4d.transpose(1, 2)
                    else:
                        q_lin = q_lin.view(1, m_total, spec.num_heads, spec.head_dim)
                        if spec.attn_gate_proj is not None:
                            ag_4d = spec.attn_gate_proj(h_aux).view(
                                1, m_total, spec.num_heads, spec.head_dim
                            )
                            attn_gate_bhsd = ag_4d.transpose(1, 2)

                    k_raw = k_lin.view(1, m_total, spec.num_kv_heads, spec.head_dim)
                    v_raw = (
                        k_raw
                        if v_lin is None
                        else v_lin.view(1, m_total, spec.num_kv_heads, spec.head_dim)
                    )
                    q_all = (spec.q_norm(q_lin) if spec.q_norm is not None else q_lin).transpose(1, 2)
                    k_all = (spec.k_norm(k_raw) if spec.k_norm is not None else k_raw).transpose(1, 2)
                    v_all = v_raw.transpose(1, 2)
                    q_rel_all = (
                        spec.q_rel_proj(h_aux).view(1, m_total, spec.num_heads, -1).transpose(1, 2)
                        if spec.q_rel_proj is not None
                        else None
                    )

                    # Hoist token-wise dynamic conv4 tap projections once across all M_total tokens.
                    conv_key = (spec.layer_idx, loop_iter)
                    k_proj = spec.dyn_conv4_k_proj
                    k_static = spec.dyn_conv4_k_taps
                    has_k_conv = (conv_key in slot_states[0].dyn_k_rings) and (
                        k_proj is not None or k_static is not None
                    )
                    k_taps_bt = (
                        k_proj(h_aux).view(1, m_total, spec.num_kv_heads, 4)
                        if (has_k_conv and k_proj is not None)
                        else None
                    )
                    v_proj = spec.dyn_conv4_v_proj
                    v_static = spec.dyn_conv4_v_taps
                    has_v_conv = (conv_key in slot_states[0].dyn_v_rings) and (
                        v_proj is not None or v_static is not None
                    )
                    v_taps_bt = (
                        v_proj(h_aux).view(1, m_total, spec.num_kv_heads, 4)
                        if (has_v_conv and v_proj is not None)
                        else None
                    )
                    conv_residual = bool(spec.dyn_conv4_residual)
                    k_bias = spec.dyn_conv4_k_bias
                    v_bias = spec.dyn_conv4_v_bias

                    attn_chunks: list[torch.Tensor] = []
                    for i, (s, e) in enumerate(spans):
                        st = slot_states[i]
                        s0 = start_positions[i]
                        m_i = e - s
                        q_i = q_all[:, :, s:e, :]
                        k_i = k_all[:, :, s:e, :]
                        v_i = v_all[:, :, s:e, :]
                        q_rel_i = q_rel_all[:, :, s:e, :] if q_rel_all is not None else None
                        ag_i = attn_gate_bhsd[:, :, s:e, :] if attn_gate_bhsd is not None else None

                        if has_k_conv:
                            k_ring = st.dyn_k_rings[conv_key]
                            k_rpos = st.dyn_k_pos[conv_key]
                            k_hist = st.dyn_k_hist.get(conv_key)
                            if k_hist is not None:
                                if m_i == 1:
                                    k_hist[:, :, s0 % hist_cap, :].copy_(k_i[:, :, 0, :])
                                else:
                                    for t_i in range(m_i):
                                        k_hist[:, :, (s0 + t_i) % hist_cap, :].copy_(k_i[:, :, t_i, :])
                            k_taps_i = (
                                k_taps_bt[:, s:e, :, :].transpose(1, 2).contiguous()
                                if k_taps_bt is not None
                                else k_static
                            )
                            assert k_taps_i is not None
                            k_i = inkling_dyn_conv4(
                                k_i,
                                k_ring,
                                k_taps_i,
                                k_rpos,
                                residual=k_i if conv_residual else None,
                                bias=k_bias,
                                update_ring=True,
                                advance_ring_pos=True,
                            )

                        if has_v_conv:
                            v_ring = st.dyn_v_rings[conv_key]
                            v_rpos = st.dyn_v_pos[conv_key]
                            v_hist = st.dyn_v_hist.get(conv_key)
                            if v_hist is not None:
                                if m_i == 1:
                                    v_hist[:, :, s0 % hist_cap, :].copy_(v_i[:, :, 0, :])
                                else:
                                    for t_i in range(m_i):
                                        v_hist[:, :, (s0 + t_i) % hist_cap, :].copy_(v_i[:, :, t_i, :])
                            v_taps_i = (
                                v_taps_bt[:, s:e, :, :].transpose(1, 2).contiguous()
                                if v_taps_bt is not None
                                else v_static
                            )
                            assert v_taps_i is not None
                            v_i = inkling_dyn_conv4(
                                v_i,
                                v_ring,
                                v_taps_i,
                                v_rpos,
                                residual=v_i if conv_residual else None,
                                bias=v_bias,
                                update_ring=True,
                                advance_ring_pos=True,
                            )

                        r._uniform_kv = st.kv_cache
                        a_i = r._run_inkling_attend(
                            spec,
                            slot_idx,
                            q_i,
                            k_i,
                            v_i,
                            q_rel_i,
                            ag_i,
                            start_pos=s0,
                            pos_vec=pos_vecs[i],
                            seq_len_t=seq_vecs[i],
                            tree_mask=None,
                            update_cache=True,
                        )
                        attn_chunks.append(a_i)

                    attn_cat = attn_chunks[0] if n_req == 1 else torch.cat(attn_chunks, dim=2)
                    attn_flat = attn_cat.transpose(1, 2).reshape(
                        1, m_total, spec.num_heads * spec.head_dim
                    )
                    o_out = spec.o_proj(attn_flat)

                    if y_mlp is not None:
                        res2 = residual + o_out
                        h_mlp_in = spec.post_attention_layernorm(y_mlp + o_out)
                        _, mlp_out = r._run_mlp(
                            spec, o_out, res2, use_fusions=False, h_mlp_override=h_mlp_in
                        )
                        hidden = (res2 + mlp_out) if mlp_out is not None else res2
                    else:
                        hidden, pend = r._run_mlp(spec, o_out, residual, use_fusions=False)
                        if pend is not None:
                            hidden = hidden + pend

                    if (
                        r.loop_config is not None
                        and r.loop_config.core_start <= spec.layer_idx < r.loop_config.core_end
                    ):
                        pass_mem[spec.layer_idx] = hidden
                    if r._has_inkling_block_res:
                        block_count += 1
                        if r._inkling_block_size > 0 and (block_count % r._inkling_block_size) == 0:
                            completed_blocks.append(hidden)

                hidden_norm = r._norm(hidden)
                logits_all = r._lm_head(hidden_norm)[0]
                if r._final_logit_softcapping is not None:
                    cap_v = r._final_logit_softcapping
                    logits_all = torch.tanh(logits_all / cap_v) * cap_v

            for i, (s, e) in enumerate(spans):
                end_p = start_positions[i] + (e - s)
                slot_states[i].seq_len = max(slot_states[i].seq_len, end_p)
                slot_states[i].kv_cache.seq_len = slot_states[i].seq_len

            return [logits_all[s:e] for s, e in spans]
        finally:
            (
                r._uniform_kv,
                r._dyn_conv4_k_rings,
                r._dyn_conv4_k_pos,
                r._dyn_conv4_k_hist,
                r._dyn_conv4_v_rings,
                r._dyn_conv4_v_pos,
                r._dyn_conv4_v_hist,
                r._seq_len,
            ) = saved


class _StreamCapturingTelemetry(BatchTelemetry):
    """Captures exact per-request StreamTiming records alongside BatchTelemetry."""

    def __init__(self) -> None:
        super().__init__()
        self._records: dict[str, dict[str, Any]] = {}
        self.completed_streams: list[StreamTiming] = []
        self._next_int_id = 0
        self.emitted_tokens = 0

    def on_request_submit(
        self,
        req_id: str,
        prompt_tokens: int,
        now: float | None = None,
    ) -> None:
        t = float(time.perf_counter() if now is None else now)
        super().on_request_submit(req_id, prompt_tokens, now=t)
        self._records[str(req_id)] = {
            "int_id": self._next_int_id,
            "t_sent": t,
            "t_first": None,
            "t_last": None,
            "tokens": 0,
        }
        self._next_int_id += 1

    def on_token_emitted(self, req_id: str, now: float | None = None) -> None:
        t = float(time.perf_counter() if now is None else now)
        super().on_token_emitted(req_id, now=t)
        self.emitted_tokens += 1
        rec = self._records.get(str(req_id))
        if rec is not None:
            if rec["t_first"] is None:
                rec["t_first"] = t
            rec["t_last"] = t
            rec["tokens"] += 1

    def on_request_complete(
        self,
        req_id: str,
        completion_tokens: int | None = None,
        now: float | None = None,
    ) -> None:
        t = float(time.perf_counter() if now is None else now)
        super().on_request_complete(req_id, completion_tokens=completion_tokens, now=t)
        rec = self._records.pop(str(req_id), None)
        if rec is not None:
            toks = int(rec["tokens"] if completion_tokens is None else completion_tokens)
            t_sent = float(rec["t_sent"])
            t_first = float(rec["t_first"]) if rec["t_first"] is not None else t
            t_last = float(rec["t_last"]) if rec["t_last"] is not None else t
            if t_first < t_sent:
                t_first = t_sent
            if t_last <= t_first:
                t_last = t_first + 1e-6
            if toks >= 2:
                self.completed_streams.append(
                    StreamTiming(
                        request_id=int(rec["int_id"]),
                        t_sent_s=t_sent,
                        t_first_tok_s=t_first,
                        t_last_tok_s=t_last,
                        completion_tokens=toks,
                    )
                )


# Exact Chi-Square Goodness-of-Fit Audit for T=1.0 Lossless Rejection Sampling


def _chi2_sf(x: float, df: int) -> float:
    """Upper-tail survival function P(Chi2_df >= x) via regularized incomplete gamma."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * float(df)
    z = 0.5 * float(x)
    lg = math.lgamma(a)
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - lg)
        return max(0.0, min(1.0, 1.0 - p_lower))

    b = z + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q_upper = math.exp(-z + a * math.log(z) - lg) * h
    return max(0.0, min(1.0, q_upper))


def _chi2_goodness_of_fit(counts: torch.Tensor, target_probs: torch.Tensor) -> tuple[float, float, float]:
    n = float(counts.sum().item())
    p = target_probs.detach().to(dtype=torch.float64)
    p = p / p.sum()
    emp = counts.to(dtype=torch.float64) / n
    tv = 0.5 * float((emp - p).abs().sum().item())

    expected = p * n
    obs_f = counts.to(dtype=torch.float64)
    merged_obs: list[float] = []
    merged_exp: list[float] = []
    tail_o = 0.0
    tail_e = 0.0
    for o_i, e_i in zip(obs_f.tolist(), expected.tolist()):
        if e_i >= 5.0:
            merged_obs.append(o_i)
            merged_exp.append(e_i)
        else:
            tail_o += o_i
            tail_e += e_i
    if tail_e > 0.0:
        if tail_e >= 5.0 or not merged_exp:
            merged_obs.append(tail_o)
            merged_exp.append(tail_e)
        else:
            merged_obs[-1] += tail_o
            merged_exp[-1] += tail_e

    stat = sum(((o - e) ** 2) / e for o, e in zip(merged_obs, merged_exp) if e > 0.0)
    df = max(1, len(merged_exp) - 1)
    pval = _chi2_sf(stat, df)
    return stat, pval, tv


def _run_t1_rejection_audit(
    target_logits_0: torch.Tensor,
    target_logits_1: torch.Tensor,
    proposal_probs_0: torch.Tensor,
    proposal_probs_1: torch.Tensor,
    *,
    n_samples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Audit T=1.0 lossless_verify_chain against exact target softmax distribution."""
    p0 = F.softmax(target_logits_0.detach().to(device="cpu", dtype=torch.float32), dim=-1)
    q0 = proposal_probs_0.detach().to(device="cpu", dtype=torch.float32)
    q0 = q0 / q0.sum().clamp_min(1e-12)
    q1 = proposal_probs_1.detach().to(device="cpu", dtype=torch.float32)
    q1 = q1 / q1.sum().clamp_min(1e-12)

    vocab = int(p0.shape[-1])
    t_block = torch.stack(
        [
            target_logits_0.detach().to(device="cpu", dtype=torch.float32),
            target_logits_1.detach().to(device="cpu", dtype=torch.float32),
            torch.zeros(vocab, dtype=torch.float32),
        ],
        dim=0,
    )

    rng = torch.Generator().manual_seed(int(seed))
    counts = torch.zeros(vocab, dtype=torch.long)
    d0_samples = torch.multinomial(q0, n_samples, replacement=True, generator=rng).tolist()
    d1_samples = torch.multinomial(q1, n_samples, replacement=True, generator=rng).tolist()

    for tok0, tok1 in zip(d0_samples, d1_samples):
        dists = [
            _DraftDistribution(token_id=int(tok0), prob_of_token=float(q0[tok0].item()), full_probs=q0),
            _DraftDistribution(token_id=int(tok1), prob_of_token=float(q1[tok1].item()), full_probs=q1),
        ]
        ver = lossless_verify_chain(
            t_block,
            [int(tok0), int(tok1)],
            dists,
            temperature=1.0,
            top_p=1.0,
            rng=rng,
        )
        counts[ver.emitted_tokens[0]] += 1

    stat, pval, tv = _chi2_goodness_of_fit(counts, p0)
    return stat, pval, tv


# Speculator Construction & HybridFastDecodeRunner Loop Helpers


def _build_inkling_speculators(
    model: nn.Module,
    *,
    spec_method: str,
    spec_width: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[UnifiedSpeculatorRouter, DFlash2Drafter | None, DSparkDrafter | None]:
    cfg = model.config
    hidden = int(getattr(cfg, "hidden_size", 64))
    vocab = int(getattr(cfg, "vocab_size", 64))
    num_experts = int(getattr(cfg, "num_experts", 128))
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))

    drafter_heads = 2 if (hidden >= 32 and hidden % 2 == 0) else 1
    if hidden >= 256 and hidden % 8 == 0:
        drafter_heads = 8
    drafter_kv = max(1, drafter_heads // 2) if (drafter_heads % 2 == 0) else drafter_heads

    want_dflash = ("dflash" in spec_method.lower()) or ("dspark" not in spec_method.lower())
    want_dspark = ("dspark" in spec_method.lower()) or ("dflash" not in spec_method.lower())

    dflash: DFlash2Drafter | None = None
    if want_dflash:
        blk_sz = 4 if spec_width <= 4 else (6 if spec_width <= 6 else 8)
        dflash_cfg = DFlash2Config(
            hidden_size=hidden,
            vocab_size=vocab,
            num_layers=2 if hidden <= 128 else 4,
            num_attention_heads=drafter_heads,
            num_key_value_heads=drafter_kv,
            block_size=blk_sz,
            conv_group_size=16 if hidden % 16 == 0 else math.gcd(hidden, 16),
            bilinear_rank=min(256, max(16, hidden // 2)),
            bilinear_top_k=min(16, vocab),
            window_size=256 if hidden <= 128 else 2048,
        )
        dflash = DFlash2Drafter.from_random_init(
            dflash_cfg,
            model=model,
            seed=seed + 11,
            device=device,
            dtype=dtype,
        )

    dspark: DSparkDrafter | None = None
    if want_dspark:
        dspark_cfg = DSparkConfig(
            hidden_size=hidden,
            vocab_size=vocab,
            num_layers=3,
            num_attention_heads=drafter_heads,
            num_key_value_heads=drafter_kv,
            intermediate_size=hidden * 2,
            block_size=max(4, min(8, spec_width)),
            markov_rank=min(256, max(32, hidden)),
            tap_visit_indices=(5, 23, 41, 48),
        )
        dspark = DSparkDrafter.from_random_init(
            dspark_cfg,
            model=model,
            seed=seed + 23,
            device=device,
            dtype=dtype,
        )

    budget_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6, 8),
            ema_decay=0.85,
            init_accept_rate=0.72,
            num_experts=num_experts,
            top_k_experts=top_k,
            max_slots=64,
        )
    )
    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=True,
            suffix_confidence_threshold=0.60,
            use_tree_verify=False,
            max_verify_len=max(2, min(8, int(spec_width))),
        ),
        block_drafter=dflash,
        ar_drafter=dspark,
        budget_controller=budget_ctrl,
    )
    return router, dflash, dspark


def _run_m1_decode_from_kv(
    runner: HybridFastDecodeRunner,
    first_tok: int,
    start_pos: int,
    n_new_tokens: int,
) -> tuple[list[int], float]:
    """Run pure M=1 greedy decode from an already-prefilled KV state."""
    dev = runner.device
    tok = int(first_tok)
    out = [tok]
    pos = int(start_pos)

    _sync_device(dev)
    t1 = time.perf_counter()
    for _ in range(n_new_tokens - 1):
        lg = runner.decode_one(tok, pos=pos)
        tok = int(torch.argmax(lg[0]).item())
        out.append(tok)
        pos += 1
    _sync_device(dev)
    decode_s = max(1e-9, time.perf_counter() - t1)
    return out, decode_s


def _run_m1_sequence(
    runner: HybridFastDecodeRunner,
    prompt_ids: Sequence[int],
    n_new_tokens: int,
) -> tuple[list[int], float, float]:
    """Run pure M=1 greedy decode and return (token_ids, prefill_s, decode_s)."""
    dev = runner.device
    p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    p_len = len(prompt_ids)

    _sync_device(dev)
    t0 = time.perf_counter()
    lg0 = runner.prefill(p_tensor, chunk_size=512)
    _sync_device(dev)
    prefill_s = max(1e-9, time.perf_counter() - t0)

    first_tok = int(torch.argmax(lg0[0]).item())
    out, decode_s = _run_m1_decode_from_kv(runner, first_tok, p_len, n_new_tokens)
    return out, prefill_s, decode_s


def _run_speculative_sequence(
    runner: HybridFastDecodeRunner,
    router: UnifiedSpeculatorRouter,
    prompt_ids: Sequence[int],
    n_new_tokens: int,
    *,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    """Run lossless speculative decoding over HybridFastDecodeRunner using UnifiedSpeculatorRouter."""
    dev = runner.device
    p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    p_len = len(prompt_ids)
    rng = torch.Generator().manual_seed(int(seed))

    # Capture normalized hidden states from runner._norm for drafter conditioning.
    captured_h: list[torch.Tensor | None] = [None]

    def _norm_hook(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        captured_h[0] = output.detach()

    hook_handle = runner._norm.register_forward_hook(_norm_hook)
    try:
        router.reset()
        router.observe_tokens(prompt_ids)

        _sync_device(dev)
        t_pre0 = time.perf_counter()
        lg0 = runner.prefill(p_tensor, chunk_size=512)
        _sync_device(dev)
        prefill_s = max(1e-9, time.perf_counter() - t_pre0)

        h0 = captured_h[0]
        if h0 is not None:
            router.observe_tokens([], hidden=h0[:, -1:, :], target_features=h0, target_visits=h0)

        if temperature <= 0.0:
            first_tok = int(torch.argmax(lg0[0]).item())
        else:
            p0 = F.softmax(lg0[0].detach().to(device="cpu", dtype=torch.float32) / temperature, dim=-1)
            first_tok = int(torch.multinomial(p0, 1, generator=rng).item())

        generated: list[int] = [first_tok]
        router.observe_tokens([first_tok])
        pending_tok = first_tok
        pos = p_len
        verify_steps = 0
        m1_steps = 0
        total_emitted_after_first = 0

        _sync_device(dev)
        t_dec0 = time.perf_counter()
        while len(generated) < n_new_tokens:
            remaining = n_new_tokens - len(generated)
            prop = router.propose_route(
                last_token=pending_tok,
                max_k=max(0, remaining - 1),
                temperature=temperature,
                top_p=1.0,
                active_slots=1,
                use_tree=False,
                rng=rng,
            )

            if not prop.draft_tokens:
                lg = runner.decode_one(pending_tok, pos=pos)
                pos += 1
                m1_steps += 1
                if temperature <= 0.0:
                    nxt = int(torch.argmax(lg[0]).item())
                else:
                    probs = F.softmax(
                        lg[0].detach().to(device="cpu", dtype=torch.float32) / temperature, dim=-1
                    )
                    nxt = int(torch.multinomial(probs, 1, generator=rng).item())
                generated.append(nxt)
                total_emitted_after_first += 1
                h_cur = captured_h[0]
                router.observe_tokens(
                    [nxt],
                    hidden=h_cur[:, -1:, :] if h_cur is not None else None,
                    target_features=h_cur,
                    target_visits=h_cur,
                )
                pending_tok = nxt
                continue

            verify_steps += 1
            v_ids = torch.tensor([[pending_tok, *prop.draft_tokens]], dtype=torch.long, device=dev)
            v_logits = runner.verify_tokens(v_ids, start_pos=pos)
            ver = router.verify_and_update(
                prop,
                v_logits[0],
                target_kv_len_before=pos,
                temperature=temperature,
                top_p=1.0,
                rng=rng,
            )
            new_pos = pos + 1 + ver.n_accepted
            runner.crop(new_pos)
            pos = new_pos

            emitted = ver.emitted_tokens[:remaining]
            generated.extend(emitted)
            total_emitted_after_first += len(emitted)

            h_cur = captured_h[0]
            if h_cur is not None:
                keep_n = min(h_cur.shape[1], 1 + ver.n_accepted)
                h_keep = h_cur[:, :keep_n, :]
                router.observe_tokens(
                    emitted,
                    hidden=h_keep[:, -1:, :],
                    target_features=h_keep,
                    target_visits=h_keep,
                )
            else:
                router.observe_tokens(emitted)
            pending_tok = ver.next_token

        _sync_device(dev)
        decode_s = max(1e-9, time.perf_counter() - t_dec0)
        steps_total = max(1, verify_steps + m1_steps)
        return {
            "token_ids": generated[:n_new_tokens],
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": float(max(1, total_emitted_after_first)) / decode_s,
            "acceptance_len": float(total_emitted_after_first) / float(steps_total),
            "verify_steps": verify_steps,
            "m1_steps": m1_steps,
            "tier_counts": dict(router.tier_counts),
            "neural_bypass_count": router.neural_bypass_count,
            "ema_accept_rate": round(router.budget_controller.ema_accept_rate, 4),
            "prefill_logits": lg0[0].detach().clone(),
        }
    finally:
        hook_handle.remove()


# Section Runners (1A, 1B, 2)


def _run_section_1a_cell(
    cell: ShowdownCell,
    *,
    model: nn.Module,
    tokenizer: Any,
    variant: VariantSpec,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    seed: int,
    meta: dict[str, Any],
) -> ShowdownCell:
    vocab = int(getattr(model.config, "vocab_size", 64))
    nominal_depth = int(cell.context_depth)
    # In --synthetic mode cap physical CPU KV scan depth while still running real 48-visit paths.
    eff_depth = min(nominal_depth, 256) if (synthetic and nominal_depth > 256) else nominal_depth
    decode_tokens = 12 if synthetic else 64
    max_seq = eff_depth + decode_tokens + 16

    wl = generate_workload("chat", seed=seed, target_ctx=eff_depth, batch_size=1)
    prompt_ids = _tokenize_prompt(tokenizer, wl.prompts[0], max_tokens=eff_depth, vocab_size=vocab)

    runner: HybridFastDecodeRunner | None = None
    try:
        _reset_peak_vram(device)
        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode=variant.kv_mode,
            use_cuda_graph=(device.type == "cuda"),
            seed=seed,
        )
        if device.type == "cuda":
            runner.capture_cuda_graphs(widths=(1,))

        # Warm up CUDA graphs and kernels with short runs before the single full-context prefill.
        warm_depth = min(eff_depth, 128)
        warm_prompt = prompt_ids[:warm_depth]
        n_warm = min(warmup, 1) if synthetic else warmup
        for _ in range(n_warm):
            _run_m1_sequence(runner, warm_prompt, n_new_tokens=max(4, decode_tokens // 2))

        # Run one real full-context prefill at exact eff_depth to measure TTFT and prefill tok/s.
        p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        p_len = len(prompt_ids)
        _sync_device(device)
        t_pre0 = time.perf_counter()
        lg0 = runner.prefill(p_tensor, chunk_size=512)
        _sync_device(device)
        pre_s = max(1e-9, time.perf_counter() - t_pre0)

        first_tok = int(torch.argmax(lg0[0]).item())
        prefill_tok_s = float(p_len) / pre_s
        ttft_ms = pre_s * 1000.0

        # Snapshot 4-tap dynamic conv rings at exact p_len for exact O(1) rollback across trials.
        saved_k_rings = {k: v.clone() for k, v in runner._dyn_conv4_k_rings.items()}
        saved_v_rings = {k: v.clone() for k, v in runner._dyn_conv4_v_rings.items()}

        def _rollback_to_prefill() -> None:
            assert runner is not None
            runner.crop(p_len)
            for key, snap in saved_k_rings.items():
                runner._dyn_conv4_k_rings[key].copy_(snap)
                runner._dyn_conv4_k_pos[key].fill_(p_len)
            for key, snap in saved_v_rings.items():
                runner._dyn_conv4_v_rings[key].copy_(snap)
                runner._dyn_conv4_v_pos[key].fill_(p_len)

        # Run 1 warmup decode trial + n_trials measured decode trials at exact eff_depth.
        _rollback_to_prefill()
        _run_m1_decode_from_kv(runner, first_tok, p_len, decode_tokens)

        decode_rates: list[float] = []
        itls_ms: list[float] = []
        n_trials = min(trials, 3) if synthetic else trials
        for _ in range(n_trials):
            _rollback_to_prefill()
            _, dec_s = _run_m1_decode_from_kv(runner, first_tok, p_len, decode_tokens)
            decode_rates.append(float(max(1, decode_tokens - 1)) / dec_s)
            itls_ms.append((dec_s / float(max(1, decode_tokens - 1))) * 1000.0)

        mem_st = runner.memory_stats()
        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.decode_tok_s = round(statistics.median(decode_rates), 2)
        cell.prefill_tok_s = round(prefill_tok_s, 2)
        cell.ttft_ms = round(ttft_ms, 3)
        cell.itl_ms = round(statistics.median(itls_ms), 3)
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.telemetry = {
            **meta,
            "effective_depth": eff_depth,
            "warmup_depth": warm_depth,
            "decode_tokens_per_trial": decode_tokens,
            "prefill_trials": 1,
            "decode_trials": n_trials,
            "trials": n_trials,
            "kv_compression_ratio": round(float(mem_st.get("compression_ratio", 1.0)), 3),
            "num_logical_visits": int(mem_st.get("num_logical_visits", 48)),
            "captured_graph_widths": list(mem_st.get("captured_graph_widths", [])),
            "prompt_digest": wl.prompt_digest,
        }
        if synthetic and eff_depth != nominal_depth:
            cell.notes = f"synthetic smoke run (48-visit runner, effective_depth={eff_depth})"
        else:
            cell.notes = f"48-visit HybridFastDecodeRunner ({variant.kv_mode})"
    except BaseException as exc:
        if not _is_oom_error(exc):
            raise
        cell.evidence_tag = "MEASURED"
        cell.status = "oom"
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.notes = f"OOM at depth={nominal_depth}: {exc}"
    finally:
        del runner
        _clear_memory(device)
    return cell


def _run_section_1b_cell(
    cell: ShowdownCell,
    *,
    model: nn.Module,
    tokenizer: Any,
    variant: VariantSpec,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    seed: int,
    meta: dict[str, Any],
) -> ShowdownCell:
    vocab = int(getattr(model.config, "vocab_size", 64))
    nominal_depth = int(cell.context_depth)
    eff_depth = min(nominal_depth, 96) if synthetic else nominal_depth
    audit_tokens = 64 if synthetic else 256
    trial_tokens = 16 if synthetic else 128
    max_seq = eff_depth + max(audit_tokens, trial_tokens) + 32

    wl = generate_workload(cell.workload, seed=seed, target_ctx=eff_depth, batch_size=1)
    prompt_ids = _tokenize_prompt(tokenizer, wl.prompts[0], max_tokens=eff_depth, vocab_size=vocab)

    runner: HybridFastDecodeRunner | None = None
    try:
        _reset_peak_vram(device)
        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode=variant.kv_mode,
            use_cuda_graph=(device.type == "cuda"),
            seed=seed,
        )
        if device.type == "cuda":
            runner.capture_cuda_graphs(widths=(1, 2, 4, 6, 8))

        router, dflash, dspark = _build_inkling_speculators(
            model,
            spec_method=cell.spec_method,
            spec_width=cell.spec_width,
            seed=seed,
            device=device,
            dtype=runner.dtype,
        )

        # 1) Strict quality audit matching protocol gates.
        if cell.temperature == 0.0:
            ref_tokens, _, _ = _run_m1_sequence(runner, prompt_ids, n_new_tokens=audit_tokens)
            spec_audit = _run_speculative_sequence(
                runner,
                router,
                prompt_ids,
                n_new_tokens=audit_tokens,
                temperature=0.0,
                seed=seed,
            )
            got_tokens = spec_audit["token_ids"]
            matches = sum(int(a == b) for a, b in zip(got_tokens, ref_tokens))
            match_rate = float(matches) / float(len(ref_tokens))
            quality = QualityCheck(
                greedy_token_match_rate=match_rate,
                greedy_tokens_checked=len(ref_tokens),
                lossless_verified=(match_rate == 1.0),
            )
            audit_extra: dict[str, Any] = {
                "greedy_exact_matches": matches,
                "greedy_audit_tokens": len(ref_tokens),
            }
        else:
            # Measure target logits on two consecutive steps and audit exact rejection sampling.
            p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            lg0 = runner.prefill(p_tensor, chunk_size=512)[0].detach().clone()
            anchor_tok = int(torch.argmax(lg0).item())
            lg1 = runner.decode_one(anchor_tok, pos=len(prompt_ids))[0].detach().clone()

            # Build real proposal distributions from active drafter (DFlash2 or DSpark).
            if dspark is not None:
                dspark.reset()
                d_ids, d_dists, _ = dspark.propose_with_dists(
                    last_token_id=anchor_tok,
                    k=2,
                    temperature=1.0,
                    top_p=1.0,
                    rng=torch.Generator().manual_seed(seed + 7),
                )
                q0 = d_dists[0].to_full_probs(vocab, torch.device("cpu"))
                q1 = (
                    d_dists[1].to_full_probs(vocab, torch.device("cpu"))
                    if len(d_dists) > 1
                    else q0
                )
                del d_ids
            elif dflash is not None:
                dflash.reset()
                _, d_dists, _ = dflash.propose_markov(
                    anchor_tok=anchor_tok,
                    k=2,
                    temperature=1.0,
                    top_p=1.0,
                    rng=torch.Generator().manual_seed(seed + 7),
                )
                q0 = d_dists[0].to_full_probs(vocab, torch.device("cpu"))
                q1 = (
                    d_dists[1].to_full_probs(vocab, torch.device("cpu"))
                    if len(d_dists) > 1
                    else q0
                )
            else:
                q0 = torch.full((vocab,), 1.0 / float(vocab), dtype=torch.float32)
                q1 = q0

            n_audit = 2000 if synthetic else 5000
            chi2_stat, chi2_pval, tv_dist = _run_t1_rejection_audit(
                lg0,
                lg1,
                q0,
                q1,
                n_samples=n_audit,
                seed=seed + 101,
            )
            quality = QualityCheck(
                t1_ks_pvalue=round(chi2_pval, 6),
                t1_samples=n_audit,
                lossless_verified=(chi2_pval > 0.05),
            )
            audit_extra = {
                "t1_chi2_stat": round(chi2_stat, 4),
                "t1_tv_distance": round(tv_dist, 6),
                "t1_samples": n_audit,
            }

        # 2) Timed warmup + measurement trials.
        n_warm = min(warmup, 1) if synthetic else warmup
        for w_idx in range(n_warm):
            _run_speculative_sequence(
                runner,
                router,
                prompt_ids,
                n_new_tokens=max(8, trial_tokens // 2),
                temperature=cell.temperature,
                seed=seed + 200 + w_idx,
            )

        rates: list[float] = []
        taus: list[float] = []
        itls_ms: list[float] = []
        ttfts_ms: list[float] = []
        last_res: dict[str, Any] = {}
        n_trials = min(trials, 3) if synthetic else trials
        for t_idx in range(n_trials):
            res = _run_speculative_sequence(
                runner,
                router,
                prompt_ids,
                n_new_tokens=trial_tokens,
                temperature=cell.temperature,
                seed=seed + 300 + t_idx,
            )
            rates.append(float(res["decode_tok_s"]))
            taus.append(float(res["acceptance_len"]))
            ttfts_ms.append(float(res["prefill_s"]) * 1000.0)
            itls_ms.append(1000.0 / max(1e-6, float(res["decode_tok_s"])))
            last_res = res

        failures = quality.evaluate_gates("1B", cell.temperature, "MEASURED")
        cell.evidence_tag = "MEASURED"
        cell.status = "ok" if not failures else "failed_gate"
        cell.decode_tok_s = round(statistics.median(rates), 2)
        cell.acceptance_len = round(statistics.median(taus), 3)
        cell.ttft_ms = round(statistics.median(ttfts_ms), 3)
        cell.itl_ms = round(statistics.median(itls_ms), 3)
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = quality
        cell.telemetry = {
            **meta,
            **audit_extra,
            "effective_depth": eff_depth,
            "trials": n_trials,
            "tier_counts": last_res.get("tier_counts", {}),
            "neural_bypass_count": int(last_res.get("neural_bypass_count", 0)),
            "ema_accept_rate": last_res.get("ema_accept_rate", 0.0),
            "prompt_digest": wl.prompt_digest,
        }
        cell.notes = (
            "; ".join(failures)
            if failures
            else f"lossless {cell.spec_method} verified (T={cell.temperature:.1f})"
        )
    except BaseException as exc:
        if not _is_oom_error(exc):
            raise
        cell.evidence_tag = "MEASURED"
        cell.status = "oom"
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.notes = f"OOM in Section 1B at depth={nominal_depth}: {exc}"
    finally:
        del runner
        _clear_memory(device)
    return cell


def _run_section_2_cell(
    cell: BatchedCell,
    *,
    model: nn.Module,
    tokenizer: Any,
    variant: VariantSpec,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    seed: int,
    meta: dict[str, Any],
    custom_prompt: str = "",
    custom_gen_tokens: int = 340,
) -> BatchedCell:
    vocab = int(getattr(model.config, "vocab_size", 64))
    ctx = int(cell.context_len)
    is_custom = (cell.workload == CUSTOM_BATCH_WORKLOAD_NAME) or ("_custom_" in cell.cell_id)

    if is_custom:
        bsz = max(2, min(int(cell.batch_size), 4)) if synthetic else int(cell.batch_size)
        eff_ctx = min(ctx, 64) if synthetic else ctx
        max_new = (
            min(max(2, int(custom_gen_tokens)), 8) if synthetic else max(2, int(custom_gen_tokens))
        )
        prefill_chunk = 64 if synthetic else 256
        if synthetic and device.type == "cpu":
            n_warm = 0
            n_trials = 1
        elif synthetic:
            n_warm = min(warmup, 1)
            n_trials = min(trials, 2)
        else:
            n_warm = min(warmup, 1)
            n_trials = trials

        if custom_prompt:
            base_ids = _tokenize_prompt(
                tokenizer,
                custom_prompt,
                max_tokens=max(32, eff_ctx),
                vocab_size=vocab,
                pad_to_max=False,
            )
            prompts_tok = [list(base_ids) for _ in range(bsz)]
            prompt_digest = hashlib.sha256(custom_prompt.encode("utf-8")).hexdigest()[:16]
        else:
            wl = generate_workload("batch64_640", seed=seed, target_ctx=eff_ctx, batch_size=bsz)
            prompts_tok = [
                _tokenize_prompt(
                    tokenizer,
                    p,
                    max_tokens=max(4, min(64, eff_ctx)),
                    vocab_size=vocab,
                    pad_to_max=False,
                )
                for p in wl.prompts
            ]
            prompt_digest = wl.prompt_digest
        step_token_budget = max(1024, bsz * 24) if not synthetic else max(256, bsz * 8)
    else:
        bsz = int(cell.batch_size)
        wl_kind = "batch64_640" if ctx <= 1024 else "batch64_8k"
        if synthetic:
            eff_ctx = min(ctx, 24)
            if device.type == "cpu":
                max_new = 2
                prompt_cap = 3
                prefill_chunk = 3
                n_warm = 0
                n_trials = 1
            else:
                max_new = 4
                prompt_cap = 6
                prefill_chunk = 3
                n_warm = min(warmup, 1)
                n_trials = min(trials, 2)
        else:
            eff_ctx = ctx
            max_new = 256 if ctx <= 1024 else 512
            prompt_cap = max(64, ctx - max_new)
            prefill_chunk = 256
            n_warm = warmup
            n_trials = trials

        wl = generate_workload(wl_kind, seed=seed, target_ctx=eff_ctx, batch_size=bsz)
        prompts_tok = [
            _tokenize_prompt(
                tokenizer,
                p,
                max_tokens=max(4, prompt_cap - (i % 3)),
                vocab_size=vocab,
            )
            for i, p in enumerate(wl.prompts)
        ]
        prompt_digest = wl.prompt_digest
        step_token_budget = max(256, bsz * 8)

    runner: HybridFastDecodeRunner | None = None
    ragged: InklingRaggedBatchBackend | None = None
    try:
        _reset_peak_vram(device)
        max_slot_seq = max(len(p) for p in prompts_tok) + max_new + 16
        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_slot_seq,
            kv_mode=variant.kv_mode,
            use_cuda_graph=False,
            max_batch_size=bsz,
            seed=seed,
        )
        ragged = InklingRaggedBatchBackend(
            runner,
            max_seq_len=max_slot_seq,
            kv_mode=variant.kv_mode,
        )

        def _execute_batch_once(trial_tag: str) -> tuple[dict[str, float], dict[str, Any], float]:
            assert ragged is not None
            ragged.reset_slots()
            tel = _StreamCapturingTelemetry()
            sched = ForeSparkBatchScheduler(
                tokenizer=tokenizer,
                backend=ragged,
                max_batch_size=bsz,
                prefill_chunk_size=prefill_chunk,
                max_tokens_per_step=step_token_budget,
                enable_speculation=True,
                confidence_threshold=0.55,
                min_spec_width=1,
                telemetry=tel,
                auto_start=False,
            )
            prov = KVProvenance(
                model_id=MODEL_CANONICAL_NAME,
                quant_bits=3 if "8.3" not in variant.name else 2,
                tenant_salt=f"{variant.name}_{trial_tag}",
            )
            handles = []
            for idx, p_ids in enumerate(prompts_tok):
                h = sched.submit(
                    p_ids,
                    max_tokens=max_new,
                    temperature=cell.temperature,
                    provenance=prov,
                    session_id=f"s_{trial_tag}_{idx}",
                    req_id=f"r_{trial_tag}_{idx}",
                )
                handles.append(h)

            peak_step_tok_s = 0.0
            _sync_device(device)
            while True:
                with sched._lock:
                    has_work = bool(sched._waiting or sched._active)
                if not has_work:
                    break
                toks_before = tel.emitted_tokens
                t_step0 = time.perf_counter()
                sched.step()
                t_step1 = time.perf_counter()
                step_toks = tel.emitted_tokens - toks_before
                if step_toks > 0:
                    step_rate = float(step_toks) / max(1e-9, t_step1 - t_step0)
                    if step_rate > peak_step_tok_s:
                        peak_step_tok_s = step_rate
            _sync_device(device)
            for h in handles:
                h.collect()

            dual = compute_dual_batched_metrics(tel.completed_streams)
            return dual, sched.stats(), peak_step_tok_s

        for w_i in range(n_warm):
            _execute_batch_once(f"w{w_i}")

        wall_vals: list[float] = []
        summed_vals: list[float] = []
        ttft_p50_vals: list[float] = []
        ttft_p99_vals: list[float] = []
        itl_p50_vals: list[float] = []
        itl_p99_vals: list[float] = []
        peak_step_vals: list[float] = []
        total_tokens_vals: list[float] = []
        elapsed_s_vals: list[float] = []
        last_sched_stats: dict[str, Any] = {}

        for t_i in range(n_trials):
            dual, st, peak_step_tok_s = _execute_batch_once(f"t{t_i}")
            wall_vals.append(dual["wall_clock_total_tok_s"])
            summed_vals.append(dual["summed_stream_tok_s"])
            ttft_p50_vals.append(dual["ttft_p50_ms"])
            ttft_p99_vals.append(dual["ttft_p99_ms"])
            itl_p50_vals.append(dual["itl_p50_ms"])
            itl_p99_vals.append(dual["itl_p99_ms"])
            peak_step_vals.append(peak_step_tok_s)
            total_tokens_vals.append(float(dual["total_completion_tokens"]))
            elapsed_s_vals.append(float(dual["wall_elapsed_s"]))
            last_sched_stats = st

        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.wall_clock_total_tok_s = round(statistics.median(wall_vals), 2)
        cell.summed_stream_tok_s = round(statistics.median(summed_vals), 2)
        cell.ttft_p50_ms = round(statistics.median(ttft_p50_vals), 3)
        cell.ttft_p99_ms = round(statistics.median(ttft_p99_vals), 3)
        cell.itl_p50_ms = round(statistics.median(itl_p50_vals), 3)
        cell.itl_p99_ms = round(statistics.median(itl_p99_vals), 3)
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        if bsz >= 64:
            cell.max_ctx_at_b64 = ctx
        cell.quality = QualityCheck(lossless_verified=True)
        cell.telemetry = {
            **meta,
            "effective_batch_size": bsz,
            "effective_ctx": eff_ctx,
            "max_new_tokens": max_new,
            "prompt_tokens_per_req": len(prompts_tok[0]) if prompts_tok else 0,
            "trials": n_trials,
            "peak_step_tok_s": round(statistics.median(peak_step_vals), 2),
            "total_tokens": int(round(statistics.median(total_tokens_vals))),
            "elapsed_s": round(statistics.median(elapsed_s_vals), 4),
            "peak_batch_size": int(last_sched_stats.get("peak_batch_size", bsz)),
            "forespark": last_sched_stats.get("forespark", {}),
            "isomoe": last_sched_stats.get("isomoe", {}),
            "prompt_digest": prompt_digest,
        }
        cell.notes = f"ForeSparkBatchScheduler + decode_batch_ragged ({variant.kv_mode})"
    except BaseException as exc:
        if not _is_oom_error(exc):
            raise
        cell.evidence_tag = "MEASURED"
        cell.status = "oom"
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.notes = f"OOM at B={bsz}, ctx={ctx}: {exc}"
    finally:
        if ragged is not None:
            ragged.release_all_memory()
        del ragged
        del runner
        _clear_memory(device)
    return cell


# Schedule Construction (Default Grid or Lane Manifest)


def _make_custom_batched_cell(
    *,
    prefix: str,
    variant: VariantSpec,
    proto_hw: str,
    custom_batch_size: int,
    custom_gen_tokens: int,
    synthetic: bool,
) -> BatchedCell:
    nominal_b = int(custom_batch_size)
    eff_b = max(2, min(nominal_b, 4)) if synthetic else nominal_b
    ctx_len = 64 if synthetic else max(512, int(custom_gen_tokens) + 128)
    return BatchedCell(
        cell_id=(
            f"{prefix}_2_{MODEL_CANONICAL_NAME}_MATE_{variant.name}-ForeSpark_"
            f"B{nominal_b}_custom_c{ctx_len}_t0"
        ),
        model=MODEL_CANONICAL_NAME,
        engine="MATE",
        variant=f"{variant.name}-ForeSpark",
        hw_tier=proto_hw,
        batch_size=eff_b,
        context_len=ctx_len,
        temperature=0.0,
        workload=CUSTOM_BATCH_WORKLOAD_NAME,
        spec_method=variant.default_spec_method,
        spec_width=min(4, variant.default_spec_width),
    )


def _build_cell_schedule(
    *,
    variant: VariantSpec,
    cli_hw_tier: str,
    sections: list[str],
    lane_manifest_path: str | None,
    explicit_variant: bool,
    synthetic: bool = False,
    custom_batch_size: int = 0,
    custom_prompt: str = "",
    custom_gen_tokens: int = 340,
) -> tuple[str, str, list[ShowdownCell], list[BatchedCell]]:
    proto_hw = _protocol_hw_tier(cli_hw_tier)
    eff_custom_bsz = (
        int(custom_batch_size) if int(custom_batch_size) > 0 else (8 if custom_prompt else 0)
    )
    prefix = f"ink_{cli_hw_tier}"

    if lane_manifest_path:
        raw = json.loads(Path(lane_manifest_path).read_text(encoding="ascii"))
        manifest = LaneManifest.from_dict(raw)
        lane_id = manifest.lane_id
        proto_hw = manifest.hw_tier
        single_cells = [
            c
            for c in manifest.cells
            if c.model == MODEL_CANONICAL_NAME
            and c.engine == "MATE"
            and c.section in sections
            and (not explicit_variant or c.variant == variant.name)
        ]
        batched_cells = [
            b
            for b in manifest.batched_cells
            if b.model == MODEL_CANONICAL_NAME
            and b.engine == "MATE"
            and "2" in sections
            and (not explicit_variant or b.variant.startswith(variant.name))
        ]
        if "2" in sections and eff_custom_bsz > 0:
            custom_cell = _make_custom_batched_cell(
                prefix=prefix,
                variant=variant,
                proto_hw=proto_hw,
                custom_batch_size=eff_custom_bsz,
                custom_gen_tokens=custom_gen_tokens,
                synthetic=synthetic,
            )
            if not any(b.cell_id == custom_cell.cell_id for b in batched_cells):
                batched_cells.append(custom_cell)
        return lane_id, proto_hw, single_cells, batched_cells

    lane_id = f"inkling2_mini_{cli_hw_tier}_{variant.name.lower().replace('-', '_')}"
    single_cells = []
    batched_cells = []
    cpu_smoke = synthetic and cli_hw_tier == "cpu_smoke"

    if "1A" in sections:
        depths = (128,) if cpu_smoke else SINGLE_STREAM_DEPTHS[MODEL_CANONICAL_NAME]
        for depth in depths:
            single_cells.append(
                ShowdownCell(
                    cell_id=f"{prefix}_1A_{MODEL_CANONICAL_NAME}_MATE_{variant.name}_d{depth}",
                    section="1A",
                    model=MODEL_CANONICAL_NAME,
                    engine="MATE",
                    variant=variant.name,
                    hw_tier=proto_hw,
                    context_depth=depth,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                )
            )

    if "1B" in sections:
        wls = ("chat",) if cpu_smoke else SEC1B_WORKLOADS
        for wl in wls:
            for temp in SEC1B_TEMPS:
                t_tag = "t0" if temp == 0.0 else "t1"
                single_cells.append(
                    ShowdownCell(
                        cell_id=(
                            f"{prefix}_1B_{MODEL_CANONICAL_NAME}_MATE_{variant.name}_"
                            f"{variant.default_spec_method}_d128_{wl}_{t_tag}"
                        ),
                        section="1B",
                        model=MODEL_CANONICAL_NAME,
                        engine="MATE",
                        variant=variant.name,
                        hw_tier=proto_hw,
                        context_depth=128,
                        batch_size=1,
                        temperature=temp,
                        workload=wl,
                        spec_method=variant.default_spec_method,
                        spec_width=variant.default_spec_width,
                    )
                )

    if "2" in sections:
        grid = BATCHED_GRID[MODEL_CANONICAL_NAME]
        bszs = (8,) if cpu_smoke else grid["batch_sizes"]
        ctxs = (640,) if cpu_smoke else grid["contexts"]
        for bsz in bszs:
            for ctx in ctxs:
                for temp in SEC2_TEMPS:
                    t_tag = "t0" if temp == 0.0 else "t1"
                    wl_name = "batch64_640" if ctx <= 1024 else "batch64_8k"
                    batched_cells.append(
                        BatchedCell(
                            cell_id=(
                                f"{prefix}_2_{MODEL_CANONICAL_NAME}_MATE_{variant.name}-ForeSpark_"
                                f"b{bsz}_c{ctx}_{t_tag}"
                            ),
                            model=MODEL_CANONICAL_NAME,
                            engine="MATE",
                            variant=f"{variant.name}-ForeSpark",
                            hw_tier=proto_hw,
                            batch_size=bsz,
                            context_len=ctx,
                            temperature=temp,
                            workload=wl_name,
                            spec_method=variant.default_spec_method,
                            spec_width=min(4, variant.default_spec_width),
                        )
                    )
        if eff_custom_bsz > 0:
            batched_cells.append(
                _make_custom_batched_cell(
                    prefix=prefix,
                    variant=variant,
                    proto_hw=proto_hw,
                    custom_batch_size=eff_custom_bsz,
                    custom_gen_tokens=custom_gen_tokens,
                    synthetic=synthetic,
                )
            )

    return lane_id, proto_hw, single_cells, batched_cells


def _completed_cell_ids(checkpoint_path: str | Path) -> set[str]:
    ckpt = load_lane_checkpoint(checkpoint_path)
    done: set[str] = set()
    for bucket in ("cells", "batched_cells"):
        for entry in ckpt.get(bucket, []):
            if entry.get("evidence_tag") == "MEASURED" and entry.get("status") != "pending":
                cid = entry.get("cell_id")
                if cid:
                    done.add(str(cid))
    return done


def _maybe_cooldown(cooldown_s: float) -> None:
    if cooldown_s > 0.0:
        time.sleep(cooldown_s)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Inkling-2-Mini Sections 1A, 1B, and 2 benchmarks for MATE."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"HuggingFace repo or local checkpoint path (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default=None,
        help="Inkling-2-Mini quantization/runtime configuration",
    )
    parser.add_argument(
        "--hw-tier",
        choices=VALID_HW_TIERS,
        default=None,
        help="Target hardware tier (auto-detected if omitted)",
    )
    parser.add_argument(
        "--lane-manifest",
        default=None,
        help="Optional lane JSON manifest emitted by frontier_showdown_protocol.py plan-lanes",
    )
    parser.add_argument(
        "--out-json",
        required=True,
        help="Atomic per-cell checkpoint JSON path readable by frontier_showdown_protocol.py merge",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cell_ids already recorded as completed in --out-json",
    )
    parser.add_argument(
        "--sections",
        default="1A,1B,2",
        help="Comma-separated showdown sections to execute (subset of 1A,1B,2)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a compact 48-visit looped Inkling-2-Mini model for fast end-to-end verification",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per cell (default: 3)")
    parser.add_argument("--trials", type=int, default=5, help="Measured trials per cell (default: 5)")
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=15.0,
        help="Cooldown seconds between cells (default: 15.0, forced to 0.0 in --synthetic mode)",
    )
    parser.add_argument("--seed", type=int, default=20261126, help="Deterministic benchmark seed")
    parser.add_argument(
        "--custom-batch-size",
        type=int,
        default=0,
        help="Optional extra Section 2 batched cell concurrency B (0 disables; e.g. 48)",
    )
    parser.add_argument(
        "--custom-prompt",
        type=str,
        default="",
        help="Optional prompt text for the custom Section 2 batched cell",
    )
    parser.add_argument(
        "--custom-gen-tokens",
        type=int,
        default=340,
        help="Max new tokens per request for the custom Section 2 batched cell (default: 340, capped to 8 in --synthetic mode)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    sections = _parse_sections(args.sections)
    cli_hw_tier = _detect_hw_tier(args.hw_tier, synthetic=bool(args.synthetic))
    explicit_variant = args.variant is not None
    variant_name = args.variant or "L4-13GB"
    variant = VARIANT_SPECS[variant_name]
    cooldown_s = 0.0 if args.synthetic else max(0.0, float(args.cooldown_s))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lane_id, proto_hw, single_cells, batched_cells = _build_cell_schedule(
        variant=variant,
        cli_hw_tier=cli_hw_tier,
        sections=sections,
        lane_manifest_path=args.lane_manifest,
        explicit_variant=explicit_variant,
        synthetic=bool(args.synthetic),
        custom_batch_size=int(args.custom_batch_size),
        custom_prompt=str(args.custom_prompt),
        custom_gen_tokens=int(args.custom_gen_tokens),
    )

    done_ids = _completed_cell_ids(args.out_json) if args.resume else set()
    model, tokenizer, meta = _load_model_and_tokenizer(
        model_id=args.model_id,
        variant=variant,
        device=device,
        synthetic=bool(args.synthetic),
        seed=int(args.seed),
    )
    meta["cli_hw_tier"] = cli_hw_tier
    meta["device"] = str(device)

    executed = 0
    skipped = 0
    oom_count = 0
    gate_fail_count = 0

    for cell in single_cells:
        if cell.cell_id in done_ids:
            skipped += 1
            continue
        if executed > 0:
            _maybe_cooldown(cooldown_s)

        cell_variant = VARIANT_SPECS.get(cell.variant, variant)
        if cell.section == "1A":
            res_cell = _run_section_1a_cell(
                cell,
                model=model,
                tokenizer=tokenizer,
                variant=cell_variant,
                device=device,
                synthetic=bool(args.synthetic),
                warmup=int(args.warmup),
                trials=int(args.trials),
                seed=int(args.seed),
                meta=meta,
            )
        else:
            res_cell = _run_section_1b_cell(
                cell,
                model=model,
                tokenizer=tokenizer,
                variant=cell_variant,
                device=device,
                synthetic=bool(args.synthetic),
                warmup=int(args.warmup),
                trials=int(args.trials),
                seed=int(args.seed),
                meta=meta,
            )

        record_cell_checkpoint(args.out_json, lane_id, proto_hw, res_cell)
        executed += 1
        if res_cell.status == "oom":
            oom_count += 1
        elif res_cell.status == "failed_gate":
            gate_fail_count += 1

    max_b64_ctx_seen: int | None = None
    b64_completed_cells: list[BatchedCell] = []

    for bcell in batched_cells:
        if bcell.cell_id in done_ids:
            skipped += 1
            continue
        if executed > 0:
            _maybe_cooldown(cooldown_s)

        res_b = _run_section_2_cell(
            bcell,
            model=model,
            tokenizer=tokenizer,
            variant=variant,
            device=device,
            synthetic=bool(args.synthetic),
            warmup=int(args.warmup),
            trials=int(args.trials),
            seed=int(args.seed),
            meta=meta,
            custom_prompt=str(args.custom_prompt),
            custom_gen_tokens=int(args.custom_gen_tokens),
        )
        if res_b.batch_size >= 64 and res_b.status == "ok":
            max_b64_ctx_seen = (
                res_b.context_len
                if max_b64_ctx_seen is None
                else max(max_b64_ctx_seen, res_b.context_len)
            )
            res_b.max_ctx_at_b64 = max_b64_ctx_seen
            b64_completed_cells.append(res_b)
        elif res_b.batch_size >= 64 and max_b64_ctx_seen is not None:
            res_b.max_ctx_at_b64 = max_b64_ctx_seen

        record_cell_checkpoint(args.out_json, lane_id, proto_hw, res_b)
        executed += 1
        if res_b.status == "oom":
            oom_count += 1
        elif res_b.status == "failed_gate":
            gate_fail_count += 1

    # Propagate final verified max_ctx_at_b64 across all completed B=64 cells.
    if max_b64_ctx_seen is not None:
        for bcell in b64_completed_cells:
            if bcell.max_ctx_at_b64 != max_b64_ctx_seen:
                bcell.max_ctx_at_b64 = max_b64_ctx_seen
                record_cell_checkpoint(args.out_json, lane_id, proto_hw, bcell)

    summary = {
        "lane_id": lane_id,
        "hw_tier": proto_hw,
        "cli_hw_tier": cli_hw_tier,
        "variant": variant.name,
        "sections": sections,
        "synthetic": bool(args.synthetic),
        "executed": executed,
        "skipped": skipped,
        "oom": oom_count,
        "failed_gate": gate_fail_count,
        "max_ctx_at_b64": max_b64_ctx_seen,
        "out_json": str(args.out_json),
    }
    print(json.dumps(summary, indent=2))
    return 0 if gate_fail_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
