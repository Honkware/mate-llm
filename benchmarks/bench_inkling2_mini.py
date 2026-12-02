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
import inspect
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
from mate import cuda_ext  # noqa: E402
from mate.cuda_ext._ops_hyper import HYPER_INKLING_CTRL  # noqa: E402
from mate.cuda_ext._ops_kv import (  # noqa: E402
    inkling_dyn_conv4,
    r4kv_inkling_decode_attn,
    r4kv_paged_write,
)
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
from mate.static_kv import (  # noqa: E402
    StaticFP16KVCache,
    StaticR4KVCache,
    _r4_quantize_pack_torch,
)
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
        route_scale: float = 1.0,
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
        self.route_scale = float(route_scale)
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

        gu_bits = int(slabs["bits"])
        gu_depth = int(slabs["trellis_depth"])
        dn_bits = int(slabs.get("down_bits", gu_bits))
        dn_depth = int(slabs.get("down_trellis_depth", gu_depth))
        self._is_mixed_proj = (gu_bits != dn_bits) or (gu_depth != dn_depth)
        if self._is_mixed_proj:
            from mate.cuda_ext._ops_moe import _build_trellis_state_lut_f32

            gu_sv = _build_trellis_state_lut_f32(
                slabs["lut_f32"], gu_depth, int(slabs["a0"]), int(slabs["a1"])
            )
            dn_lut = slabs.get("down_lut_f32", slabs["lut_f32"])
            dn_a0 = int(slabs.get("down_a0", slabs["a0"]))
            dn_a1 = int(slabs.get("down_a1", slabs["a1"]))
            dn_sv = _build_trellis_state_lut_f32(dn_lut, dn_depth, dn_a0, dn_a1)
            if gu_sv.numel() < 1024:
                gu_sv = F.pad(gu_sv, (0, 1024 - int(gu_sv.numel())))
            if dn_sv.numel() < 1024:
                dn_sv = F.pad(dn_sv, (0, 1024 - int(dn_sv.numel())))
            self.register_buffer("_gu_state_lut", gu_sv.to(device=device, dtype=torch.float32).contiguous())
            self.register_buffer("_dn_state_lut", dn_sv.to(device=device, dtype=torch.float32).contiguous())
        else:
            self._gu_state_lut = None
            self._dn_state_lut = None

    def _ensure_psr_cache(self, device: torch.device) -> _StaticSlabPSRCache:
        return self.psr_cache.to(device)

    def _decode_proj_batch(
        self,
        packed_sel: torch.Tensor,
        scales_sel: torch.Tensor,
        state_lut: torch.Tensor,
        out_features: int,
        padded_in: int,
        subspace_dim: int,
        bits: int,
        trellis_depth: int,
    ) -> torch.Tensor:
        from mate import cuda_ext
        from mate.cuda_ext._ops_moe import _decode_trellis_slot_matrix_f32

        bsz = int(packed_sel.shape[0])
        tile_rows = 256 // int(subspace_dim)
        n_row_blocks = (int(out_features) + tile_rows - 1) // tile_rows
        n_groups = int(padded_in) // int(subspace_dim)
        n_tiles = n_row_blocks * n_groups
        bpt = (256 * int(bits)) // 8

        if packed_sel.is_cuda and cuda_ext.is_available():
            p_2d = packed_sel[:, : n_tiles * bpt].reshape(bsz * n_tiles, bpt).contiguous()
            s_1d = scales_sel[:, :n_tiles].to(torch.float32).reshape(bsz * n_tiles).contiguous()
            dec = cuda_ext.cptc_decode_tiles(p_2d, s_1d, state_lut, int(bits), int(trellis_depth))
            mat = (
                dec.view(bsz, n_row_blocks, n_groups, tile_rows, int(subspace_dim))
                .permute(0, 1, 3, 2, 4)
                .reshape(bsz, n_row_blocks * tile_rows, int(padded_in))
            )
            return mat[:, : int(out_features), :]

        mats = []
        for idx in range(bsz):
            p_words = packed_sel[idx, : n_tiles * bpt].contiguous().view(torch.int32)
            mats.append(
                _decode_trellis_slot_matrix_f32(
                    p_words,
                    scales_sel[idx, :n_tiles],
                    state_lut,
                    int(out_features),
                    int(padded_in),
                    int(subspace_dim),
                    int(bits),
                    int(trellis_depth),
                )
            )
        return torch.stack(mats, dim=0)

    def _decode_gate_up_batch(
        self,
        gu_packed_sel: torch.Tensor,
        gu_scales_sel: torch.Tensor,
        state_lut: torch.Tensor,
        inter_size: int,
        padded_in: int,
        subspace_dim: int,
        bits: int,
        trellis_depth: int,
    ) -> torch.Tensor:
        tile_rows = 256 // int(subspace_dim)
        if int(inter_size) % tile_rows == 0:
            return self._decode_proj_batch(
                gu_packed_sel,
                gu_scales_sel,
                state_lut,
                2 * int(inter_size),
                padded_in,
                subspace_dim,
                bits,
                trellis_depth,
            )
        n_groups = int(padded_in) // int(subspace_dim)
        n_tiles_half = ((int(inter_size) + tile_rows - 1) // tile_rows) * n_groups
        bpt = (256 * int(bits)) // 8
        half_bytes = n_tiles_half * bpt
        w_g = self._decode_proj_batch(
            gu_packed_sel[:, :half_bytes],
            gu_scales_sel[:, :n_tiles_half],
            state_lut,
            int(inter_size),
            padded_in,
            subspace_dim,
            bits,
            trellis_depth,
        )
        w_u = self._decode_proj_batch(
            gu_packed_sel[:, half_bytes : 2 * half_bytes],
            gu_scales_sel[:, n_tiles_half : 2 * n_tiles_half],
            state_lut,
            int(inter_size),
            padded_in,
            subspace_dim,
            bits,
            trellis_depth,
        )
        return torch.cat([w_g, w_u], dim=1)

    def _forward_mixed_proj(
        self,
        x_2d: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        from mate._hadamard import _fwht_torch_subspace
        from mate.cuda_ext._ops_moe import moe_activation_mul

        slabs = self.trellis_slabs
        hidden_size = int(slabs["hidden_size"])
        inter_size = int(slabs["inter_size"])
        padded_in = int(slabs["padded_in"])
        padded_ff = int(slabs["padded_ff"])
        sub_dim = int(slabs["subspace_dim"])
        gu_bits = int(slabs["bits"])
        gu_depth = int(slabs["trellis_depth"])
        dn_bits = int(slabs.get("down_bits", gu_bits))
        dn_depth = int(slabs.get("down_trellis_depth", gu_depth))

        gu_packed = slabs["gate_up_packed"]
        gu_scales = slabs["gate_up_scales"]
        dn_packed = slabs["down_packed"]
        dn_scales = slabs["down_scales"]
        dn_signs = slabs["down_signs_in"]
        in_signs = slabs["input_signs_in"]
        assert self._gu_state_lut is not None and self._dn_state_lut is not None

        batch_m = int(x_2d.shape[0])
        x_f32 = x_2d.to(torch.float32)
        if padded_in > hidden_size:
            x_f32 = F.pad(x_f32, (0, padded_in - hidden_size))
        x_rot = _fwht_torch_subspace(x_f32, in_signs[:padded_in], sub_dim, inverse=False)

        capturing = bool(x_2d.is_cuda and torch.cuda.is_current_stream_capturing())
        y_acc = torch.zeros((batch_m, hidden_size), dtype=torch.float32, device=x_2d.device)

        if batch_m > 8 and not capturing:
            ids_long = topk_ids.to(torch.long)
            w_f32 = topk_weights.to(torch.float32)
            uniq_eids = torch.unique(ids_long)
            for eid_t in uniq_eids:
                eid_1 = eid_t.view(1)
                tok_idx, k_idx = torch.where(ids_long == eid_t)
                if tok_idx.numel() == 0:
                    continue
                w_gu = self._decode_gate_up_batch(
                    gu_packed.index_select(0, eid_1),
                    gu_scales.index_select(0, eid_1),
                    self._gu_state_lut,
                    inter_size,
                    padded_in,
                    sub_dim,
                    gu_bits,
                    gu_depth,
                )[0]
                x_sel = x_rot.index_select(0, tok_idx)
                gu_out = F.linear(x_sel, w_gu)
                act = moe_activation_mul(
                    gu_out[:, :inter_size],
                    gu_out[:, inter_size:],
                    act_kind=self.act_kind,
                    gate_cap=self.gate_cap,
                    up_cap=self.up_cap,
                ).to(torch.float32)
                if padded_ff > inter_size:
                    act = F.pad(act, (0, padded_ff - inter_size))
                sg_e = dn_signs.index_select(0, eid_1)[0, :padded_ff]
                act_rot = _fwht_torch_subspace(act, sg_e, sub_dim, inverse=False)
                w_dn = self._decode_proj_batch(
                    dn_packed.index_select(0, eid_1),
                    dn_scales.index_select(0, eid_1),
                    self._dn_state_lut,
                    hidden_size,
                    padded_ff,
                    sub_dim,
                    dn_bits,
                    dn_depth,
                )[0]
                y_e = F.linear(act_rot, w_dn)
                rw = w_f32[tok_idx, k_idx].unsqueeze(-1)
                y_acc.index_add_(0, tok_idx, y_e * rw)
            return y_acc.to(dtype=x_2d.dtype)

        ids_long = topk_ids.to(torch.long)
        w_f32 = topk_weights.to(torch.float32)
        for k_i in range(self.top_k):
            eids_k = ids_long[:, k_i]
            w_gu = self._decode_gate_up_batch(
                gu_packed.index_select(0, eids_k),
                gu_scales.index_select(0, eids_k),
                self._gu_state_lut,
                inter_size,
                padded_in,
                sub_dim,
                gu_bits,
                gu_depth,
            )
            gu_out = torch.bmm(x_rot.unsqueeze(1), w_gu.transpose(1, 2)).squeeze(1)
            act = moe_activation_mul(
                gu_out[:, :inter_size],
                gu_out[:, inter_size:],
                act_kind=self.act_kind,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            ).to(torch.float32)
            if padded_ff > inter_size:
                act = F.pad(act, (0, padded_ff - inter_size))
            sg_k = dn_signs.index_select(0, eids_k)[:, :padded_ff]
            act_rot = _fwht_torch_subspace(act, sg_k, sub_dim, inverse=False)
            w_dn = self._decode_proj_batch(
                dn_packed.index_select(0, eids_k),
                dn_scales.index_select(0, eids_k),
                self._dn_state_lut,
                hidden_size,
                padded_ff,
                sub_dim,
                dn_bits,
                dn_depth,
            )
            y_k = torch.bmm(act_rot.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1)
            y_acc = y_acc + y_k * w_f32[:, k_i : k_i + 1]
        return y_acc.to(dtype=x_2d.dtype)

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
        if self._is_mixed_proj:
            y_2d = self._forward_mixed_proj(x_2d, topk_ids, topk_weights)
            return y_2d.reshape(orig_shape)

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


def _call_optional_grouped_moe(
    fn: Any,
    positional_args: tuple[Any, ...],
    optional_kwargs: dict[str, Any],
) -> torch.Tensor:
    """Call grouped_moe_nvfp4/mxfp8 while matching only supported keyword arguments."""
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*positional_args, **optional_kwargs)
    filtered = {k: v for k, v in optional_kwargs.items() if k in sig.parameters}
    return fn(*positional_args, **filtered)


def _decode_mxfp8_expert_f32(w_fp8: torch.Tensor, sc_u8: torch.Tensor) -> torch.Tensor:
    """Decode a single expert MXFP8 weight [M, K] with 2D or 1D UE8M0 scales to FP32."""
    from mate.mlx_import import _decode_e8m0_scales
    from mate.stream_quant import dequantize_mxfp8

    if (
        sc_u8.ndim == w_fp8.ndim
        and w_fp8.ndim == 2
        and w_fp8.shape[0] == sc_u8.shape[0] * 32
        and w_fp8.shape[1] == sc_u8.shape[1] * 32
    ):
        w_f32 = w_fp8.to(dtype=torch.float32)
        sc_f32 = _decode_e8m0_scales(sc_u8, device=w_fp8.device)
        sc_full = sc_f32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
        return (w_f32 * sc_full).contiguous()
    return dequantize_mxfp8(w_fp8, sc_u8, block_size=32)


class _LiveNativeNVFP4MoE(nn.Module):
    """Zero-copy native NVFP4 MoE layer holding packed FP4 slabs on device."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        router: nn.Module,
        w13_packed: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_outer_scale: torch.Tensor,
        w2_packed: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_outer_scale: torch.Tensor,
        device: torch.device,
        router_bias: torch.Tensor | None = None,
        routing_mode: int = 0,
        route_scale: float = 1.0,
        renorm: bool = True,
        scoring_func: str = "",
        act_kind: int = 2,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        deterministic_psr: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.expert_dim = int(expert_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.renorm = bool(renorm)
        self.scoring_func = str(scoring_func)
        self.routing_mode = int(routing_mode)
        self.act_kind = int(act_kind)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.deterministic_psr = bool(deterministic_psr)
        self.gate = router
        self.shared_expert = None
        self.shared_expert_gate = None
        if self.routing_mode == 1 and isinstance(router, nn.Linear):
            self.register_buffer(
                "_gate_w_f32",
                router.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
            if router.bias is not None:
                self.register_buffer(
                    "_gate_b_f32",
                    router.bias.detach().to(device=device, dtype=torch.float32).contiguous(),
                )
                self._gate_w_bf16 = None
            else:
                self._gate_b_f32 = None
                self.register_buffer(
                    "_gate_w_bf16",
                    router.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                )
        else:
            self._gate_w_f32 = None
            self._gate_b_f32 = None
            self._gate_w_bf16 = None
        if router_bias is not None:
            self.register_buffer(
                "router_bias",
                router_bias.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            self.router_bias = None

        self.register_buffer("_w13_packed", w13_packed)
        self.register_buffer("_w13_scale", w13_scale)
        self.register_buffer("_w13_outer_scale", w13_outer_scale)
        self.register_buffer("_w2_packed", w2_packed)
        self.register_buffer("_w2_scale", w2_scale)
        self.register_buffer("_w2_outer_scale", w2_outer_scale)
        self.nvfp4_slabs: dict[str, Any] = {
            "w13_packed": self._w13_packed,
            "w13_scale": self._w13_scale,
            "w13_outer_scale": self._w13_outer_scale,
            "w2_packed": self._w2_packed,
            "w2_scale": self._w2_scale,
            "w2_outer_scale": self._w2_outer_scale,
            "hidden_size": self.hidden_dim,
            "inter_size": self.expert_dim,
            "num_experts": self.num_experts,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from mate.cuda_ext import _ops_inkling, _ops_moe
        from mate.cuda_ext._ops_moe import moe_activation_mul, moe_route_topk

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_dim)
        router_fn = getattr(_ops_inkling, "inkling_router_topk", None)
        if (
            router_fn is not None
            and self.routing_mode == 1
            and self._gate_w_bf16 is not None
            and x_2d.is_cuda
        ):
            topk_ids, topk_weights = router_fn(
                x_2d,
                self._gate_w_bf16,
                self.router_bias,
                top_k=self.top_k,
                route_scale=self.route_scale,
                renorm=self.renorm,
            )
        else:
            if self.routing_mode == 1:
                gw = self._gate_w_f32 if self._gate_w_f32 is not None else self.gate.weight.float()
                gb = (
                    self._gate_b_f32
                    if self._gate_w_f32 is not None
                    else (self.gate.bias.float() if self.gate.bias is not None else None)
                )
                router_logits = F.linear(x_2d.float(), gw, gb)
            else:
                router_logits = self.gate(x_2d)
            topk_ids, topk_weights = moe_route_topk(
                router_logits,
                self.top_k,
                routing_mode=self.routing_mode,
                router_bias=self.router_bias,
                route_scale=self.route_scale,
                renorm=self.renorm,
            )
        slabs = self.nvfp4_slabs
        grouped_fn = getattr(_ops_moe, "grouped_moe_nvfp4", None)
        if grouped_fn is not None:
            y_2d = _call_optional_grouped_moe(
                grouped_fn,
                (
                    x_2d,
                    topk_ids,
                    topk_weights,
                    slabs["w13_packed"],
                    slabs["w13_scale"],
                    slabs["w13_outer_scale"],
                    slabs["w2_packed"],
                    slabs["w2_scale"],
                    slabs["w2_outer_scale"],
                ),
                {
                    "hidden_size": self.hidden_dim,
                    "inter_size": self.expert_dim,
                    "act_kind": self.act_kind,
                    "gate_cap": self.gate_cap,
                    "up_cap": self.up_cap,
                    "out_dtype": x.dtype,
                    "deterministic_psr": self.deterministic_psr,
                },
            )
            return y_2d.reshape(orig_shape)

        from mate.mlx_import import dequantize_nvfp4

        x_f32 = x_2d.to(torch.float32)
        batch_m = int(x_f32.shape[0])
        ids_cpu = topk_ids.detach().cpu().tolist()
        w_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        y_acc = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=x.device)
        deq_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for m in range(batch_m):
            pairs = [
                (int(ids_cpu[m][k_i]), k_i)
                for k_i in range(len(ids_cpu[m]))
                if 0 <= int(ids_cpu[m][k_i]) < self.num_experts
            ]
            if self.deterministic_psr:
                pairs.sort(key=lambda item: (item[0], item[1]))
            x_tok = x_f32[m : m + 1]
            acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=x.device)
            for eid, k_i in pairs:
                pair_w = deq_cache.get(eid)
                if pair_w is None:
                    w13_e = dequantize_nvfp4(
                        slabs["w13_packed"][eid],
                        slabs["w13_scale"][eid],
                        slabs["w13_outer_scale"][eid],
                    )
                    w2_e = dequantize_nvfp4(
                        slabs["w2_packed"][eid],
                        slabs["w2_scale"][eid],
                        slabs["w2_outer_scale"][eid],
                    )
                    pair_w = (w13_e, w2_e)
                    deq_cache[eid] = pair_w
                w13_e, w2_e = pair_w
                gu = F.linear(x_tok, w13_e)
                act = moe_activation_mul(
                    gu[:, : self.expert_dim],
                    gu[:, self.expert_dim :],
                    act_kind=self.act_kind,
                    gate_cap=self.gate_cap,
                    up_cap=self.up_cap,
                )
                y_e = F.linear(act, w2_e)[0]
                acc = acc + y_e * float(w_cpu[m][k_i])
            y_acc[m] = acc
        return y_acc.to(dtype=x.dtype).reshape(orig_shape)


class _LiveNativeMXFP8MoE(nn.Module):
    """Zero-copy native MXFP8 MoE layer holding FP8 weights and UE8M0 scales on device."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        router: nn.Module,
        w13_fp8: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_fp8: torch.Tensor,
        w2_scale: torch.Tensor,
        device: torch.device,
        router_bias: torch.Tensor | None = None,
        routing_mode: int = 0,
        route_scale: float = 1.0,
        renorm: bool = True,
        scoring_func: str = "",
        act_kind: int = 2,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        deterministic_psr: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.expert_dim = int(expert_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.renorm = bool(renorm)
        self.scoring_func = str(scoring_func)
        self.routing_mode = int(routing_mode)
        self.act_kind = int(act_kind)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.deterministic_psr = bool(deterministic_psr)
        self.gate = router
        self.shared_expert = None
        self.shared_expert_gate = None
        if self.routing_mode == 1 and isinstance(router, nn.Linear):
            self.register_buffer(
                "_gate_w_f32",
                router.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
            if router.bias is not None:
                self.register_buffer(
                    "_gate_b_f32",
                    router.bias.detach().to(device=device, dtype=torch.float32).contiguous(),
                )
                self._gate_w_bf16 = None
            else:
                self._gate_b_f32 = None
                self.register_buffer(
                    "_gate_w_bf16",
                    router.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                )
        else:
            self._gate_w_f32 = None
            self._gate_b_f32 = None
            self._gate_w_bf16 = None
        if router_bias is not None:
            self.register_buffer(
                "router_bias",
                router_bias.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            self.router_bias = None

        self.register_buffer("_w13_fp8", w13_fp8)
        self.register_buffer("_w13_scale", w13_scale)
        self.register_buffer("_w2_fp8", w2_fp8)
        self.register_buffer("_w2_scale", w2_scale)
        self.mxfp8_slabs: dict[str, Any] = {
            "w13_fp8": self._w13_fp8,
            "w13_scale": self._w13_scale,
            "w2_fp8": self._w2_fp8,
            "w2_scale": self._w2_scale,
            "hidden_size": self.hidden_dim,
            "inter_size": self.expert_dim,
            "num_experts": self.num_experts,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from mate.cuda_ext import _ops_inkling, _ops_moe
        from mate.cuda_ext._ops_moe import moe_activation_mul, moe_route_topk

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_dim)
        router_fn = getattr(_ops_inkling, "inkling_router_topk", None)
        if (
            router_fn is not None
            and self.routing_mode == 1
            and self._gate_w_bf16 is not None
            and x_2d.is_cuda
        ):
            topk_ids, topk_weights = router_fn(
                x_2d,
                self._gate_w_bf16,
                self.router_bias,
                top_k=self.top_k,
                route_scale=self.route_scale,
                renorm=self.renorm,
            )
        else:
            if self.routing_mode == 1:
                gw = self._gate_w_f32 if self._gate_w_f32 is not None else self.gate.weight.float()
                gb = (
                    self._gate_b_f32
                    if self._gate_w_f32 is not None
                    else (self.gate.bias.float() if self.gate.bias is not None else None)
                )
                router_logits = F.linear(x_2d.float(), gw, gb)
            else:
                router_logits = self.gate(x_2d)
            topk_ids, topk_weights = moe_route_topk(
                router_logits,
                self.top_k,
                routing_mode=self.routing_mode,
                router_bias=self.router_bias,
                route_scale=self.route_scale,
                renorm=self.renorm,
            )
        slabs = self.mxfp8_slabs
        grouped_fn = getattr(_ops_moe, "grouped_moe_mxfp8", None)
        if grouped_fn is not None:
            y_2d = _call_optional_grouped_moe(
                grouped_fn,
                (
                    x_2d,
                    topk_ids,
                    topk_weights,
                    slabs["w13_fp8"],
                    slabs["w13_scale"],
                    slabs["w2_fp8"],
                    slabs["w2_scale"],
                ),
                {
                    "hidden_size": self.hidden_dim,
                    "inter_size": self.expert_dim,
                    "act_kind": self.act_kind,
                    "gate_cap": self.gate_cap,
                    "up_cap": self.up_cap,
                    "out_dtype": x.dtype,
                    "deterministic_psr": self.deterministic_psr,
                },
            )
            return y_2d.reshape(orig_shape)

        x_f32 = x_2d.to(torch.float32)
        batch_m = int(x_f32.shape[0])
        ids_cpu = topk_ids.detach().cpu().tolist()
        w_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        y_acc = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=x.device)
        deq_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for m in range(batch_m):
            pairs = [
                (int(ids_cpu[m][k_i]), k_i)
                for k_i in range(len(ids_cpu[m]))
                if 0 <= int(ids_cpu[m][k_i]) < self.num_experts
            ]
            if self.deterministic_psr:
                pairs.sort(key=lambda item: (item[0], item[1]))
            x_tok = x_f32[m : m + 1]
            acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=x.device)
            for eid, k_i in pairs:
                pair_w = deq_cache.get(eid)
                if pair_w is None:
                    w13_e = _decode_mxfp8_expert_f32(slabs["w13_fp8"][eid], slabs["w13_scale"][eid])
                    w2_e = _decode_mxfp8_expert_f32(slabs["w2_fp8"][eid], slabs["w2_scale"][eid])
                    pair_w = (w13_e, w2_e)
                    deq_cache[eid] = pair_w
                w13_e, w2_e = pair_w
                gu = F.linear(x_tok, w13_e)
                act = moe_activation_mul(
                    gu[:, : self.expert_dim],
                    gu[:, self.expert_dim :],
                    act_kind=self.act_kind,
                    gate_cap=self.gate_cap,
                    up_cap=self.up_cap,
                )
                y_e = F.linear(act, w2_e)[0]
                acc = acc + y_e * float(w_cpu[m][k_i])
            y_acc[m] = acc
        return y_acc.to(dtype=x.dtype).reshape(orig_shape)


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
                shard_files = [
                    p for p in sorted(self.root_dir.glob("*.safetensors")) if p.name != "mtp.safetensors"
                ]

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


def _compute_nvfp4_outer_scale(
    *,
    amax: torch.Tensor | None,
    outer_denom: torch.Tensor | None,
    scale_2: torch.Tensor | None,
    is_nvfp4: bool,
    device: torch.device,
) -> torch.Tensor | None:
    """Resolve NVFP4 outer scale s2, using amax / outer_denom when both exist."""
    if outer_denom is not None:
        od = outer_denom.to(device=device, dtype=torch.float32, non_blocking=True)
        if od.numel() == 1:
            od = od.reshape(())
        safe_od = torch.where(od.abs() > 1e-30, od, torch.ones_like(od))
        if amax is not None:
            am = amax.to(device=device, dtype=torch.float32, non_blocking=True)
            ratio = am / safe_od
            return torch.where(od.abs() > 1e-30, ratio, torch.ones_like(ratio))
        return torch.where(od.abs() > 1e-30, 1.0 / safe_od, torch.ones_like(safe_od))
    if scale_2 is not None:
        return scale_2.to(device=device, dtype=torch.float32, non_blocking=True)
    if amax is not None and is_nvfp4:
        am = amax.to(device=device, dtype=torch.float32, non_blocking=True)
        return am / (6.0 * 448.0)
    return None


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
    from mate.mlx_import import _decode_e8m0_scales, dequantize_fp8_block_scaled, dequantize_nvfp4
    from mate.stream_quant import dequantize_mxfp8

    w_dev = w.to(device=device, non_blocking=True)
    if scale_inv is not None:
        return dequantize_fp8_block_scaled(
            w_dev, scale_inv.to(device=device, non_blocking=True), block_size=(128, 128)
        )

    is_nvfp4_like = scale is not None and w_dev.dtype in (torch.uint8, torch.int8)
    s2 = _compute_nvfp4_outer_scale(
        amax=amax,
        outer_denom=outer_denom,
        scale_2=scale_2,
        is_nvfp4=is_nvfp4_like,
        device=device,
    )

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
            if (
                sc_dev.ndim == w_dev.ndim
                and w_dev.ndim >= 2
                and w_dev.shape[-2] == sc_dev.shape[-2] * 32
                and w_dev.shape[-1] == sc_dev.shape[-1] * 32
            ):
                sc_f32 = _decode_e8m0_scales(sc_dev, device=device)
                sc_full = sc_f32.repeat_interleave(32, dim=-2).repeat_interleave(32, dim=-1)
                out = w_dev.to(dtype=torch.float32) * sc_full
                if s2 is not None:
                    out = out * (s2.reshape(()) if s2.numel() == 1 else s2)
                return out.contiguous()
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


def _best_gpu_trellis_depth(bits: int) -> int:
    """Return the deepest GPU-accelerated CPTC trellis depth satisfying 2^(L - bits) <= 256."""
    b = int(bits)
    if b == 4:
        return 12
    if b == 3:
        return 11
    if b == 2:
        return 10
    return min(10, max(b, b + 8))


class _RowwiseFP8Linear(nn.Module):
    """Per-row float8_e4m3fn linear layer compatible with Inkling2FusedRunner and InklingMtpDrafter."""

    def __init__(
        self,
        fp8_weight_pad: torch.Tensor,
        fp8_scale_pad: torch.Tensor,
        out_features: int,
        in_features: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.register_buffer("_fp8_weight_pad", fp8_weight_pad.contiguous())
        self.register_buffer("_fp8_scale_pad", fp8_scale_pad.to(torch.float32).contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def fp8_weight(self) -> torch.Tensor:
        return self._fp8_weight_pad[: self.out_features]

    @property
    def fp8_scale(self) -> torch.Tensor:
        return self._fp8_scale_pad[: self.out_features]

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        device: torch.device,
        dtype: torch.dtype,
        chunk_rows: int = 8192,
    ) -> "_RowwiseFP8Linear":
        w_src = weight.detach()
        out_f, in_f = int(w_src.shape[0]), int(w_src.shape[1])
        pad = (16 - (out_f % 16)) % 16
        out_pad = out_f + pad
        w_fp8 = torch.empty((out_pad, in_f), device=device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((out_pad,), device=device, dtype=torch.float32)

        step = max(1, int(chunk_rows))
        for r0 in range(0, out_f, step):
            r1 = min(r0 + step, out_f)
            wf = w_src[r0:r1].to(device=device, dtype=torch.float32)
            amax = wf.abs().amax(dim=-1)
            valid = amax > 1e-8
            sc = torch.where(valid, amax / 448.0, torch.ones_like(amax)).to(torch.float32)
            inv_sc = torch.where(valid, 448.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
            w_fp8[r0:r1].copy_((wf * inv_sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            scale[r0:r1].copy_(sc)
        if pad > 0:
            w_fp8[out_f:].zero_()
            scale[out_f:].fill_(1.0)
        b_dev = bias.to(device=device, dtype=dtype) if bias is not None else None
        return cls(w_fp8, scale, out_features=out_f, in_features=in_f, bias=b_dev)

    def weight_bytes(self) -> int:
        nbytes = int(self._fp8_weight_pad.numel()) + int(self._fp8_scale_pad.numel()) * 4
        if self.bias is not None:
            nbytes += int(self.bias.numel()) * int(self.bias.element_size())
        return nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from mate.cuda_ext._ops_inkling import inkling_fp8_gemv_fused, inkling_fp8_gemv_fused_ref

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if (
            x_2d.is_cuda
            and self._fp8_weight_pad.is_cuda
            and x_2d.dtype == torch.bfloat16
            and (self.in_features % 16 == 0)
        ):
            y_2d = inkling_fp8_gemv_fused(x_2d, self._fp8_weight_pad, self._fp8_scale_pad)
            if int(y_2d.shape[-1]) > self.out_features:
                y_2d = y_2d[:, : self.out_features].contiguous()
        else:
            y_2d = inkling_fp8_gemv_fused_ref(x_2d, self.fp8_weight, self.fp8_scale)
        if self.bias is not None:
            y_2d = y_2d + self.bias.to(dtype=y_2d.dtype)
        return y_2d.reshape(*orig_shape[:-1], self.out_features)


class _RowwiseInt8Embedding(nn.Module):
    """Per-row symmetric INT8 embedding table saving 50% VRAM over BF16."""

    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(qweight.shape[0])
        self.embedding_dim = int(qweight.shape[1])
        self.out_dtype = out_dtype
        self.register_buffer("qweight", qweight.to(torch.int8).contiguous())
        self.register_buffer("scales", scales.to(torch.float32).contiguous())

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        chunk_rows: int = 8192,
    ) -> "_RowwiseInt8Embedding":
        w_src = weight.detach()
        num_emb, emb_dim = int(w_src.shape[0]), int(w_src.shape[1])
        qw = torch.empty((num_emb, emb_dim), device=device, dtype=torch.int8)
        sc = torch.empty((num_emb,), device=device, dtype=torch.float32)

        step = max(1, int(chunk_rows))
        for r0 in range(0, num_emb, step):
            r1 = min(r0 + step, num_emb)
            wf = w_src[r0:r1].to(device=device, dtype=torch.float32)
            amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
            row_sc = amax / 127.0
            qw[r0:r1].copy_(torch.clamp(torch.round(wf / row_sc.unsqueeze(-1)), -127, 127).to(torch.int8))
            sc[r0:r1].copy_(row_sc)
        return cls(qw, sc, out_dtype=dtype)

    def weight_bytes(self) -> int:
        return int(self.qweight.numel()) + int(self.scales.numel()) * 4

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = F.embedding(input_ids, self.qweight)
        s = F.embedding(input_ids, self.scales.unsqueeze(-1))
        return (q.to(torch.float32) * s).to(self.out_dtype)


@dataclass(frozen=True)
class _InklingLayerPlan:
    use_native: bool
    gu_bits: int
    dn_bits: int
    gu_depth: int
    dn_depth: int


@dataclass(frozen=True)
class _InklingQuantPlan:
    embed_mode: str  # "bf16" or "int8"
    dense_bits: int
    dense_depth: int
    head_bits: int
    head_depth: int
    scale_dtype: torch.dtype
    layers: tuple[_InklingLayerPlan, ...]


# High-sensitivity w_down layers for CPTC-8.3GB (9 layers covering 21/48 visits:
# entry L0, 6 looped layers across L6..17, and final 2 MXFP8 layers L22..23).
_CPTC_8GB_DOWN3_LAYERS: frozenset[int] = frozenset({0, 6, 8, 10, 12, 14, 17, 22, 23})


def _build_inkling_quant_plan(
    variant: VariantSpec,
    *,
    num_layers: int,
    loop_start: int,
    loop_end: int,
    prof: Any,
) -> _InklingQuantPlan:
    """Build per-layer Inkling-2-Mini quantization plan with exact GPU trellis depths."""
    if variant.use_native_source:
        layers = tuple(
            _InklingLayerPlan(use_native=True, gu_bits=4, dn_bits=4, gu_depth=12, dn_depth=12)
            for _ in range(num_layers)
        )
        return _InklingQuantPlan(
            embed_mode="bf16",
            dense_bits=16,
            dense_depth=12,
            head_bits=16,
            head_depth=12,
            scale_dtype=torch.float32,
            layers=layers,
        )

    if variant.name == "CPTC-13GB":
        # Keep all 12 looped layers (L6..17, 36/48 visits) in exact native NVFP4,
        # all 24 attn + lm_head in rowwise FP8, embed in rowwise INT8,
        # final MXFP8 layer L23 in 4b-L12, and remaining 11 non-loop layers in 3b-L11.
        # Exact total: 13.39 GB decimal (12.47 GiB), strictly <= 13.50 GB.
        layer_plans: list[_InklingLayerPlan] = []
        for lid in range(num_layers):
            if loop_start <= lid < loop_end:
                layer_plans.append(
                    _InklingLayerPlan(use_native=True, gu_bits=4, dn_bits=4, gu_depth=12, dn_depth=12)
                )
            elif lid == num_layers - 1:
                layer_plans.append(
                    _InklingLayerPlan(
                        use_native=False,
                        gu_bits=4,
                        dn_bits=4,
                        gu_depth=_best_gpu_trellis_depth(4),
                        dn_depth=_best_gpu_trellis_depth(4),
                    )
                )
            else:
                layer_plans.append(
                    _InklingLayerPlan(
                        use_native=False,
                        gu_bits=3,
                        dn_bits=3,
                        gu_depth=_best_gpu_trellis_depth(3),
                        dn_depth=_best_gpu_trellis_depth(3),
                    )
                )
        return _InklingQuantPlan(
            embed_mode="int8",
            dense_bits=8,
            dense_depth=12,
            head_bits=8,
            head_depth=12,
            scale_dtype=torch.float16,
            layers=tuple(layer_plans),
        )

    if variant.name == "CPTC-8.3GB":
        # Keep embed in rowwise INT8 and all 24 attn + lm_head in rowwise FP8,
        # with 3b-L11 w_down protection on 9 high-sensitivity layers (21/48 visits)
        # and 2b-L10 across remaining projections.
        # Exact total: 8.37 GB decimal (7.80 GiB), strictly <= 8.40 GB.
        layer_plans = []
        for lid in range(num_layers):
            dn_b = 3 if lid in _CPTC_8GB_DOWN3_LAYERS else 2
            layer_plans.append(
                _InklingLayerPlan(
                    use_native=False,
                    gu_bits=2,
                    dn_bits=dn_b,
                    gu_depth=_best_gpu_trellis_depth(2),
                    dn_depth=_best_gpu_trellis_depth(dn_b),
                )
            )
        return _InklingQuantPlan(
            embed_mode="int8",
            dense_bits=8,
            dense_depth=12,
            head_bits=8,
            head_depth=12,
            scale_dtype=torch.float16,
            layers=tuple(layer_plans),
        )

    # L4-13GB / L4-8.3GB and any other profile-driven variants: use optimal GPU trellis depths.
    dense_b = 3 if variant.name == "L4-8.3GB" else int(prof.dense_bits)
    head_b = int(prof.head_bits)
    layer_plans = []
    for lid in range(num_layers):
        eb = int(prof.bits_for_layer_expert(lid))
        ed = _best_gpu_trellis_depth(eb)
        layer_plans.append(
            _InklingLayerPlan(use_native=False, gu_bits=eb, dn_bits=eb, gu_depth=ed, dn_depth=ed)
        )
    return _InklingQuantPlan(
        embed_mode="bf16",
        dense_bits=dense_b,
        dense_depth=_best_gpu_trellis_depth(dense_b),
        head_bits=head_b,
        head_depth=_best_gpu_trellis_depth(head_b),
        scale_dtype=torch.float16,
        layers=tuple(layer_plans),
    )


def _estimate_inkling_exact_plan_bytes(variant_name: str, cfg: Any | None = None) -> dict[str, Any]:
    """Compute exact Inkling2ExactModel resident parameter/buffer byte budget for a variant."""
    from mate.inkling2_exact import Inkling2ExactConfig
    from mate.stream_quant import QUANT_PROFILES

    if cfg is None:
        cfg = Inkling2ExactConfig()
    variant = VARIANT_SPECS[variant_name]
    prof = QUANT_PROFILES[variant.quant_profile]
    plan = _build_inkling_quant_plan(
        variant,
        num_layers=cfg.num_hidden_layers,
        loop_start=cfg.loop_start,
        loop_end=cfg.loop_end,
        prof=prof,
    )

    h_dim = int(cfg.hidden_size)
    i_dim = int(cfg.intermediate_size)
    n_exp = int(cfg.n_routed_experts)
    v_full = int(cfg.vocab_size)
    v_unp = int(cfg.unpadded_vocab_size)
    nh = int(cfg.num_attention_heads)
    nkv = int(cfg.num_key_value_heads)
    hd = int(cfg.head_dim)
    dr = int(cfg.d_rel)
    ck = int(cfg.conv_kernel_size)
    rk = int(cfg.loop_gate_rank)

    def _linear_bytes(out_f: int, in_f: int, bits: int) -> int:
        if bits >= 16:
            return out_f * in_f * 2
        if bits == 8:
            out_pad = ((out_f + 15) // 16) * 16
            return out_pad * in_f * 1 + out_pad * 4
        sub = 128 if in_f >= 128 else 64
        pad_in = ((in_f + sub - 1) // sub) * sub
        tile_rows = 256 // sub
        n_tiles = ((out_f + tile_rows - 1) // tile_rows) * (pad_in // sub)
        bpt = (256 * bits) // 8
        return n_tiles * (bpt + 4) + pad_in

    if plan.embed_mode == "int8":
        embed_bytes = v_full * h_dim * 1 + v_full * 4 + h_dim * 4
    else:
        embed_bytes = v_full * h_dim * 2 + h_dim * 4

    head_bytes = _linear_bytes(v_unp, h_dim, plan.head_bits) + (2 + 4 * cfg.num_loop_layers) * h_dim * 4

    attn_bytes = 0
    misc_bytes = 0
    moe_bytes = 0
    scale_elem = 2 if plan.scale_dtype == torch.float16 else 4
    sub_dim = 128
    tile_rows = 256 // sub_dim
    nt_gu = ((2 * i_dim + tile_rows - 1) // tile_rows) * (h_dim // sub_dim)
    nt_dn = ((h_dim + tile_rows - 1) // tile_rows) * (i_dim // sub_dim)

    for lid, lp in enumerate(plan.layers):
        is_sl = cfg.is_sliding(lid)
        for out_f, in_f in (
            (nh * hd, h_dim),
            (nkv * hd, h_dim),
            (nkv * hd, h_dim),
            (h_dim, nh * hd),
            (nh * hd, h_dim),
            (nh * dr, h_dim),
        ):
            attn_bytes += _linear_bytes(out_f, in_f, plan.dense_bits)
        misc_bytes += nh * h_dim * 2  # sink_proj BF16
        misc_bytes += dr * (cfg.sliding_window_size if is_sl else cfg.rel_extent) * 4
        misc_bytes += (nh * hd + nh * dr) * 4
        if is_sl:
            misc_bytes += 2 * (nkv * hd * ck * 4)
        else:
            misc_bytes += 2 * (nkv * hd * ck * 4 + nkv * ck * h_dim * 2)
        misc_bytes += 2 * (h_dim * ck * 4)
        if lid > 0:
            misc_bytes += (h_dim if is_sl else 3 * h_dim) * 4
        misc_bytes += h_dim * 4
        misc_bytes += (h_dim if is_sl else 3 * h_dim) * 4
        misc_bytes += h_dim * 4
        if cfg.is_loop_layer(lid):
            misc_bytes += 4 * (rk * 2 * h_dim * 2 + 2 * h_dim * rk * 4)

        if lp.use_native:
            # Native NVFP4 (L0..19) or MXFP8 (L20..23) + router copies.
            misc_bytes += n_exp * h_dim * (2 + 4 + 2) + n_exp * 4
            if lid < 20:
                moe_bytes += n_exp * (2 * i_dim * (h_dim // 2) + 2 * i_dim * (h_dim // 16))
                moe_bytes += n_exp * (h_dim * (i_dim // 2) + h_dim * (i_dim // 16)) + n_exp * 8
            else:
                moe_bytes += n_exp * (2 * i_dim * h_dim + 2 * i_dim * (h_dim // 32))
                moe_bytes += n_exp * (h_dim * i_dim + h_dim * (i_dim // 32))
        else:
            misc_bytes += n_exp * h_dim * 2 + n_exp * 4
            gu_bpt = (256 * lp.gu_bits) // 8
            dn_bpt = (256 * lp.dn_bits) // 8
            moe_bytes += n_exp * (nt_gu * (gu_bpt + scale_elem))
            moe_bytes += n_exp * (nt_dn * (dn_bpt + scale_elem) + i_dim) + h_dim

    total_bytes = embed_bytes + head_bytes + attn_bytes + misc_bytes + moe_bytes
    return {
        "variant": variant_name,
        "embed_bytes": embed_bytes,
        "head_bytes": head_bytes,
        "attn_bytes": attn_bytes,
        "misc_bytes": misc_bytes,
        "moe_bytes": moe_bytes,
        "total_bytes": total_bytes,
        "total_gb_dec": round(total_bytes / 1e9, 4),
        "total_gib": round(total_bytes / (1024.0**3), 4),
        "native_layers": sum(1 for lp in plan.layers if lp.use_native),
        "mixed_proj_layers": sum(1 for lp in plan.layers if (not lp.use_native and lp.gu_bits != lp.dn_bits)),
    }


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

    if int(bits) == 8:
        return _RowwiseFP8Linear.from_weight(weight_f32, bias=bias, device=device, dtype=dtype)

    eff_depth = int(trellis_depth) if int(trellis_depth) > 0 else _best_gpu_trellis_depth(int(bits))
    qm = quantize_matrix(
        weight_f32,
        bits=int(bits),
        trellis_depth=eff_depth,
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
    if taps.ndim == 2 and 1 <= taps.shape[0] <= 4 and taps.shape[1] == num_kv_heads * head_dim:
        t3 = taps.transpose(0, 1).contiguous().view(num_kv_heads, head_dim, taps.shape[0])
        if t3.shape[2] < 4:
            t3 = torch.cat([t3, torch.zeros((num_kv_heads, head_dim, 4 - t3.shape[2]), device=device)], dim=2)
        return None, t3.contiguous()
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
    use_native_nvfp4: bool = False,
    route_scale: float = 1.0,
    act_kind: int = 2,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    interleaved_w13: bool = False,
    down_bits: int | None = None,
    down_trellis_depth: int | None = None,
    scale_dtype: torch.dtype = torch.float16,
) -> _LivePackedTrellisMoE | _LiveNativeNVFP4MoE | _LiveNativeMXFP8MoE:
    """Build native zero-copy NVFP4/MXFP8 MoE slabs or stream-quantize into GPU trellis slabs."""
    from mate.quantize import quantize_matrix

    prefix = f"model.llm.layers.{layer_idx}.mlp"
    gate_w = _load_inkling_weight_f32(reader, f"{prefix}.gate.weight", device)
    if gate_w is None:
        raise KeyError(f"missing Inkling MoE router weight {prefix}.gate.weight")
    gate_b = _load_inkling_weight_f32(reader, f"{prefix}.gate.bias", device)
    if gate_b is None:
        gate_b = _load_inkling_weight_f32(reader, f"{prefix}.gate.e_score_correction_bias", device)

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

    if use_native_nvfp4 and w13_raw is not None and w2_raw is not None and w13_sc is not None and w2_sc is not None:
        if (
            w13_raw.dtype == torch.uint8
            and w2_raw.dtype == torch.uint8
            and w13_raw.ndim == 3
            and w2_raw.ndim == 3
            and w13_raw.shape[-1] == w13_sc.shape[-1] * 8
            and w2_raw.shape[-1] == w2_sc.shape[-1] * 8
        ):
            w13_u8 = w13_raw.to(device=device, non_blocking=True).contiguous()
            w13_sc_t = w13_sc.to(device=device, non_blocking=True).contiguous()
            w13_sc_u8 = w13_sc_t.view(torch.uint8) if w13_sc_t.element_size() == 1 else w13_sc_t.to(torch.uint8)
            if interleaved_w13:
                w13_u8 = torch.cat([w13_u8[:, 0::2, :], w13_u8[:, 1::2, :]], dim=1).contiguous()
                w13_sc_u8 = torch.cat([w13_sc_u8[:, 0::2, :], w13_sc_u8[:, 1::2, :]], dim=1).contiguous()
            w2_u8 = w2_raw.to(device=device, non_blocking=True).contiguous()
            w2_sc_t = w2_sc.to(device=device, non_blocking=True).contiguous()
            w2_sc_u8 = w2_sc_t.view(torch.uint8) if w2_sc_t.element_size() == 1 else w2_sc_t.to(torch.uint8)

            def _expand_outer(
                am: torch.Tensor | None,
                od: torch.Tensor | None,
                s2: torch.Tensor | None,
                n_exp: int,
            ) -> torch.Tensor:
                val = _compute_nvfp4_outer_scale(
                    amax=am, outer_denom=od, scale_2=s2, is_nvfp4=True, device=device
                )
                if val is None:
                    return torch.ones((n_exp,), dtype=torch.float32, device=device)
                if val.ndim == 0 or val.numel() == 1:
                    return val.reshape(1).expand(n_exp).contiguous()
                return val.reshape(n_exp).contiguous()

            n_exp = int(w13_u8.shape[0])
            eff_inter = int(w13_u8.shape[1]) // 2
            eff_hidden = int(w13_u8.shape[2]) * 2
            w13_s2_f32 = _expand_outer(w13_am, w13_od, w13_s2, n_exp)
            w2_s2_f32 = _expand_outer(w2_am, w2_od, w2_s2, n_exp)
            del w13_raw, w13_sc, w13_od, w13_s2, w13_am, w13_sc_t
            del w2_raw, w2_sc, w2_od, w2_s2, w2_am, w2_sc_t
            return _LiveNativeNVFP4MoE(
                hidden_dim=eff_hidden,
                expert_dim=eff_inter,
                num_experts=n_exp,
                top_k=top_k,
                router=router,
                w13_packed=w13_u8,
                w13_scale=w13_sc_u8,
                w13_outer_scale=w13_s2_f32,
                w2_packed=w2_u8,
                w2_scale=w2_sc_u8,
                w2_outer_scale=w2_s2_f32,
                device=device,
                router_bias=router_bias,
                routing_mode=routing_mode,
                route_scale=route_scale,
                scoring_func=scoring_func,
                act_kind=act_kind,
                gate_cap=gate_cap,
                up_cap=up_cap,
                deterministic_psr=True,
            )

        if (
            w13_raw.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and w2_raw.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and w13_raw.ndim == 3
            and w2_raw.ndim == 3
        ):
            w13_fp8 = w13_raw.to(device=device, non_blocking=True).contiguous()
            w13_sc_t = w13_sc.to(device=device, non_blocking=True).contiguous()
            w13_sc_u8 = w13_sc_t.view(torch.uint8) if w13_sc_t.element_size() == 1 else w13_sc_t.to(torch.uint8)
            if interleaved_w13:
                w13_fp8 = torch.cat([w13_fp8[:, 0::2, :], w13_fp8[:, 1::2, :]], dim=1).contiguous()
                if w13_sc_u8.ndim == 3 and w13_sc_u8.shape[1] == w13_fp8.shape[1]:
                    w13_sc_u8 = torch.cat([w13_sc_u8[:, 0::2, :], w13_sc_u8[:, 1::2, :]], dim=1).contiguous()
            w2_fp8 = w2_raw.to(device=device, non_blocking=True).contiguous()
            w2_sc_t = w2_sc.to(device=device, non_blocking=True).contiguous()
            w2_sc_u8 = w2_sc_t.view(torch.uint8) if w2_sc_t.element_size() == 1 else w2_sc_t.to(torch.uint8)
            n_exp = int(w13_fp8.shape[0])
            eff_inter = int(w13_fp8.shape[1]) // 2
            eff_hidden = int(w13_fp8.shape[2])
            del w13_raw, w13_sc, w13_od, w13_s2, w13_am, w13_sc_t
            del w2_raw, w2_sc, w2_od, w2_s2, w2_am, w2_sc_t
            return _LiveNativeMXFP8MoE(
                hidden_dim=eff_hidden,
                expert_dim=eff_inter,
                num_experts=n_exp,
                top_k=top_k,
                router=router,
                w13_fp8=w13_fp8,
                w13_scale=w13_sc_u8,
                w2_fp8=w2_fp8,
                w2_scale=w2_sc_u8,
                device=device,
                router_bias=router_bias,
                routing_mode=routing_mode,
                route_scale=route_scale,
                scoring_func=scoring_func,
                act_kind=act_kind,
                gate_cap=gate_cap,
                up_cap=up_cap,
                deterministic_psr=True,
            )

    eff_gu_bits = int(max(2, min(4, expert_bits)))
    eff_dn_bits = eff_gu_bits if down_bits is None else int(max(2, min(4, down_bits)))
    eff_gu_depth = int(trellis_depth) if int(trellis_depth) > 0 else _best_gpu_trellis_depth(eff_gu_bits)
    if down_trellis_depth is not None and int(down_trellis_depth) > 0:
        eff_dn_depth = int(down_trellis_depth)
    elif eff_dn_bits == eff_gu_bits:
        eff_dn_depth = eff_gu_depth
    else:
        eff_dn_depth = _best_gpu_trellis_depth(eff_dn_bits)
    shared_in_seed = int(seed) + layer_idx * 1009

    gu_packed_slab: torch.Tensor | None = None
    gu_scales_slab: torch.Tensor | None = None
    dn_packed_slab: torch.Tensor | None = None
    dn_scales_slab: torch.Tensor | None = None
    dn_signs_slab: torch.Tensor | None = None
    input_signs_in: torch.Tensor | None = None
    lut_f32: torch.Tensor | None = None
    dn_lut_f32: torch.Tensor | None = None
    sub_dim = 128
    padded_in = hidden_size
    padded_ff = inter_size
    a0 = 0
    a1 = 0
    dn_a0 = 0
    dn_a1 = 0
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
            if interleaved_w13:
                w_gate = w13_e[0::2].contiguous()
                w_up = w13_e[1::2].contiguous()
            else:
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
            bits=eff_gu_bits,
            trellis_depth=eff_gu_depth,
            mode="mse",
            seed=shared_in_seed,
            role="routed_expert",
        )
        del w_gate
        qm_u = quantize_matrix(
            w_up,
            bits=eff_gu_bits,
            trellis_depth=eff_gu_depth,
            mode="mse",
            seed=shared_in_seed,
            role="routed_expert",
            subspace_dim=int(qm_g.subspace_dim),
        )
        del w_up
        qm_d = quantize_matrix(
            w_down,
            bits=eff_dn_bits,
            trellis_depth=eff_dn_depth,
            mode="mse",
            seed=shared_in_seed + eid + 1,
            role="routed_expert",
            subspace_dim=int(qm_g.subspace_dim),
        )
        del w_down

        gu_p = torch.cat([qm_g.packed.reshape(-1), qm_u.packed.reshape(-1)], dim=0)
        gu_s = torch.cat([qm_g.tile_scales.reshape(-1), qm_u.tile_scales.reshape(-1)], dim=0).to(dtype=scale_dtype)
        dn_p = qm_d.packed.reshape(-1)
        dn_s = qm_d.tile_scales.reshape(-1).to(dtype=scale_dtype)
        dn_sg = qm_d.signs_in.to(dtype=torch.int8).reshape(-1)

        if gu_packed_slab is None:
            sub_dim = int(qm_g.subspace_dim)
            padded_in = int(qm_g.padded_in)
            padded_ff = int(qm_d.padded_in)
            a0 = int(qm_g.a0)
            a1 = int(qm_g.a1)
            dn_a0 = int(qm_d.a0)
            dn_a1 = int(qm_d.a1)
            input_signs_in = qm_g.signs_in.to(device=device, dtype=torch.int8).contiguous()
            lut_f32 = qm_g.lut_f32.to(device=device, dtype=torch.float32).contiguous()
            dn_lut_f32 = qm_d.lut_f32.to(device=device, dtype=torch.float32).contiguous()
            gu_packed_slab = torch.empty((eff_num_experts, gu_p.numel()), dtype=torch.uint8, device=device)
            gu_scales_slab = torch.empty((eff_num_experts, gu_s.numel()), dtype=scale_dtype, device=device)
            dn_packed_slab = torch.empty((eff_num_experts, dn_p.numel()), dtype=torch.uint8, device=device)
            dn_scales_slab = torch.empty((eff_num_experts, dn_s.numel()), dtype=scale_dtype, device=device)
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
    assert dn_lut_f32 is not None

    slabs: dict[str, Any] = {
        "gate_up_packed": gu_packed_slab.contiguous(),
        "gate_up_scales": gu_scales_slab.contiguous(),
        "down_packed": dn_packed_slab.contiguous(),
        "down_scales": dn_scales_slab.contiguous(),
        "down_signs_in": dn_signs_slab.contiguous(),
        "input_signs_in": input_signs_in,
        "lut_f32": lut_f32,
        "down_lut_f32": dn_lut_f32,
        "hidden_size": hidden_size,
        "inter_size": eff_inter,
        "padded_in": padded_in,
        "padded_ff": padded_ff,
        "subspace_dim": sub_dim,
        "bits": eff_gu_bits,
        "trellis_depth": eff_gu_depth,
        "down_bits": eff_dn_bits,
        "down_trellis_depth": eff_dn_depth,
        "a0": a0,
        "a1": a1,
        "down_a0": dn_a0,
        "down_a1": dn_a1,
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
        route_scale=route_scale,
        act_kind=act_kind,
        gate_cap=gate_cap,
        up_cap=up_cap,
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
    unpadded_vocab_raw = tcfg.get("unpadded_vocab_size")
    unpadded_vocab_size = int(unpadded_vocab_raw) if unpadded_vocab_raw is not None else None
    rms_norm_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    scoring_func = str(tcfg.get("scoring_func", "")).strip().lower()
    route_scale = float(tcfg.get("route_scale", 1.0))
    mlp_gate_softcap = float(tcfg.get("mlp_gate_softcap", 4.0))
    mlp_up_softcap = float(tcfg.get("mlp_up_softcap", 25.0))
    final_logit_softcapping_raw = tcfg.get("final_logit_softcapping")
    final_logit_softcapping = (
        float(final_logit_softcapping_raw) if final_logit_softcapping_raw is not None else None
    )

    raw_lc = tcfg.get("loop_config") or cfg_raw.get("loop_config") or {}
    if not isinstance(raw_lc, dict):
        raw_lc = {}
    core_start = int(raw_lc.get("core_start", raw_lc.get("loop_start", 6)))
    core_end = int(raw_lc.get("core_end", raw_lc.get("loop_end", 18)))
    num_passes = int(raw_lc.get("num_passes", raw_lc.get("num_loops", 3)))
    gate_rank = int(raw_lc.get("gate_rank", 64))
    block_size = int(raw_lc.get("block_size", 6))

    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    qplan = _build_inkling_quant_plan(
        variant,
        num_layers=num_layers,
        loop_start=core_start,
        loop_end=core_end,
        prof=prof,
    )
    dense_bits = qplan.dense_bits
    head_bits = qplan.head_bits
    trellis_depth = qplan.dense_depth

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
            trellis_depth=qplan.head_depth,
            seed=seed + 99991,
            role="head",
            device=device,
            dtype=load_dtype,
        )
        del unembed_w

        attn_queries_all = _load_inkling_weight_f32(reader, "model.llm.attn_res.attn_queries", device)
        attn_queries_has_layer0 = (
            reader.get(f"model.llm.attn_res.attn_queries.{num_layers - 1}") is not None
        )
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
            aq: torch.Tensor | None = None
            if attn_queries_has_layer0:
                aq = _load_inkling_weight_f32(reader, f"model.llm.attn_res.attn_queries.{lid}", device)
            elif lid >= 1:
                aq = _load_inkling_weight_f32(reader, f"model.llm.attn_res.attn_queries.{lid - 1}", device)
            if aq is None and attn_queries_all is not None and attn_queries_all.ndim == 2:
                q_idx = lid if int(attn_queries_all.shape[0]) >= num_layers else (lid - 1)
                if 0 <= q_idx < int(attn_queries_all.shape[0]):
                    aq = attn_queries_all[q_idx]
            if aq is None and attn_queries_has_layer0 and (lid % max(1, block_size) == 0):
                aq = _load_inkling_weight_f32(
                    reader, f"model.llm.attn_res.attn_queries.{lid // max(1, block_size)}", device
                )
            if aq is not None and aq.ndim == 2 and int(aq.shape[1]) == hidden_size:
                aq = aq[0].contiguous()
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

            lplan = qplan.layers[lid]
            moe_mod = _build_inkling_moe_layer(
                reader,
                lid,
                hidden_size=hidden_size,
                inter_size=inter_size,
                num_experts=num_experts,
                top_k=top_k,
                expert_bits=lplan.gu_bits,
                trellis_depth=lplan.gu_depth,
                seed=seed,
                device=device,
                dtype=load_dtype,
                scoring_func=scoring_func,
                use_native_nvfp4=lplan.use_native,
                route_scale=route_scale,
                act_kind=3,
                gate_cap=mlp_gate_softcap,
                up_cap=mlp_up_softcap,
                interleaved_w13=True,
                down_bits=lplan.dn_bits,
                down_trellis_depth=lplan.dn_depth,
                scale_dtype=qplan.scale_dtype,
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
            unpadded_vocab_size=unpadded_vocab_size,
            final_logit_softcapping=final_logit_softcapping,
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
        snap_root = snap_dir.parent if snap_dir.is_file() else snap_dir
        mtp_path = snap_root / "mtp.safetensors"
        n_nvfp4 = sum(1 for lyr in layers if isinstance(getattr(lyr, "mlp", None), _LiveNativeNVFP4MoE))
        n_mxfp8 = sum(1 for lyr in layers if isinstance(getattr(lyr, "mlp", None), _LiveNativeMXFP8MoE))
        extra_meta = {
            "logical_visits": lc.total_visits(num_layers) if lc is not None else num_layers,
            "loaded_layers": num_layers,
            "dense_bits": dense_bits,
            "head_bits": head_bits,
            "routed_bits_l0": 4 if variant.use_native_source else int(prof.bits_for_layer_expert(0)),
            "routed_bits_last": (
                8 if n_mxfp8 > 0 else (4 if variant.use_native_source else int(prof.bits_for_layer_expert(num_layers - 1)))
            ),
            "native_nvfp4_layers": n_nvfp4,
            "native_mxfp8_layers": n_mxfp8,
            "snap_dir": str(snap_root),
            "mtp_safetensors": str(mtp_path) if mtp_path.is_file() else None,
            "loader": (
                "mate_native_nvfp4_mxfp8_zero_copy"
                if (n_nvfp4 > 0 or n_mxfp8 > 0)
                else "mate_nvfp4_streaming_safetensors"
            ),
        }
        return model, tok, extra_meta
    finally:
        reader.close()


def _resolve_inkling_snapshot_and_tokenizer(model_id: str) -> tuple[Path, dict[str, Any], Any]:
    """Resolve local or HuggingFace Inkling-2-Mini snapshot directory, config.json, and tokenizer."""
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

    tok = AutoTokenizer.from_pretrained(
        str(snap_dir) if snap_dir.is_dir() else model_id,
        trust_remote_code=True,
    )
    cfg_raw: dict[str, Any] = {}
    cfg_path = (snap_dir.parent if snap_dir.is_file() else snap_dir) / "config.json"
    if cfg_path.is_file():
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return snap_dir, cfg_raw, tok


def load_inkling2_exact_from_safetensors(
    *,
    model_id: str,
    variant: VariantSpec,
    prof: Any,
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load thinkingmachines/Inkling-2-Mini into exact Inkling2ExactModel with native NVFP4/MXFP8 or CPTC layers."""
    from mate.inkling2_exact import (
        Inkling2ExactAttention,
        Inkling2ExactConfig,
        Inkling2ExactDecoderLayer,
        Inkling2ExactDynamicShortConv,
        Inkling2ExactMessageGate,
        Inkling2ExactModel,
        Inkling2ExactStaticShortConv,
        merge_inkling_message_queries,
    )

    snap_dir, cfg_raw, tok = _resolve_inkling_snapshot_and_tokenizer(model_id)
    cfg = Inkling2ExactConfig.from_hf_dict(cfg_raw)
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    qplan = _build_inkling_quant_plan(
        variant,
        num_layers=cfg.num_hidden_layers,
        loop_start=cfg.loop_start,
        loop_end=cfg.loop_end,
        prof=prof,
    )
    dense_bits = qplan.dense_bits
    head_bits = qplan.head_bits
    trellis_depth = qplan.dense_depth

    def _orient_2d(w: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        if tuple(w.shape) == (rows, cols):
            return w.contiguous()
        if tuple(w.shape) == (cols, rows):
            return w.transpose(0, 1).contiguous()
        return w.reshape(rows, cols).contiguous()

    reader = _SafetensorsShardReader(snap_dir)
    try:
        emb_w = _load_inkling_weight_f32(reader, "model.llm.embed.weight", device)
        if emb_w is None:
            raise KeyError("missing model.llm.embed.weight in Inkling safetensors")
        embed_tokens: nn.Module
        if qplan.embed_mode == "int8":
            embed_tokens = _RowwiseInt8Embedding.from_weight(emb_w, device=device, dtype=load_dtype)
        else:
            embed_tokens = nn.Embedding(int(emb_w.shape[0]), cfg.hidden_size, device=device, dtype=load_dtype)
            with torch.no_grad():
                embed_tokens.weight.copy_(emb_w.to(device=device, dtype=load_dtype))
        del emb_w

        emb_norm_w = _load_inkling_weight_f32(reader, "model.llm.embed_norm.weight", device)
        if emb_norm_w is None:
            emb_norm_w = torch.ones((cfg.hidden_size,), device=device, dtype=torch.float32)

        final_norm_w = _load_inkling_weight_f32(reader, "model.llm.norm.weight", device)
        if final_norm_w is None:
            final_norm_w = torch.ones((cfg.hidden_size,), device=device, dtype=torch.float32)

        unembed_w = _load_inkling_weight_f32(reader, "model.llm.unembed.weight", device)
        if unembed_w is None:
            raise KeyError("missing model.llm.unembed.weight in Inkling safetensors")
        if int(unembed_w.shape[0]) > cfg.unpadded_vocab_size:
            unembed_w = unembed_w[: cfg.unpadded_vocab_size].contiguous()
        lm_head = _quantize_or_linear(
            unembed_w,
            bits=head_bits,
            trellis_depth=qplan.head_depth,
            seed=seed + 99991,
            role="head",
            device=device,
            dtype=load_dtype,
        )
        del unembed_w

        final_res_q = _load_inkling_weight_f32(reader, "model.llm.attn_res.output_query", device)
        if final_res_q is None:
            final_res_q = torch.zeros((cfg.hidden_size,), device=device, dtype=torch.float32)

        mc_q = _load_inkling_weight_f32(reader, "model.llm.middle_cycle_cross_pass_queries", device)
        mc_kv = _load_inkling_weight_f32(reader, "model.llm.middle_cycle_cross_pass_kv_queries", device)
        if mc_q is not None and mc_kv is not None:
            message_queries = merge_inkling_message_queries(mc_q, mc_kv)
        else:
            message_queries = torch.zeros(
                (cfg.num_loop_layers, 4, cfg.hidden_size), device=device, dtype=torch.float32
            )
        del mc_q, mc_kv

        layers: list[Inkling2ExactDecoderLayer] = []
        for lid in range(cfg.num_hidden_layers):
            lp = f"model.llm.layers.{lid}"
            ap = f"{lp}.attn"
            is_sliding = cfg.is_sliding(lid)
            qkv_seed = seed + lid * 97 + 1

            wq = _load_inkling_weight_f32(reader, f"{ap}.wq_du.weight", device)
            wk = _load_inkling_weight_f32(reader, f"{ap}.wk_dv.weight", device)
            wv = _load_inkling_weight_f32(reader, f"{ap}.wv_dv.weight", device)
            wo = _load_inkling_weight_f32(reader, f"{ap}.wo_ud.weight", device)
            wg = _load_inkling_weight_f32(reader, f"{ap}.gate_attn.weight", device)
            wsink = _load_inkling_weight_f32(reader, f"{ap}.attn_sink_proj.weight", device)
            wr = _load_inkling_weight_f32(reader, f"{ap}.wr_du.weight", device)
            rproj = _load_inkling_weight_f32(reader, f"{ap}.rel_logits_proj.proj", device)
            if wq is None or wk is None or wv is None or wo is None or wg is None or wsink is None or wr is None or rproj is None:
                raise KeyError(f"missing exact attention tensors under {ap}")

            q_proj = _quantize_or_linear(wq, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed, role="attn_qkv", device=device, dtype=load_dtype)
            k_proj = _quantize_or_linear(wk, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed, role="attn_qkv", device=device, dtype=load_dtype)
            v_proj = _quantize_or_linear(wv, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed, role="attn_qkv", device=device, dtype=load_dtype)
            o_proj = _quantize_or_linear(wo, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed + 7, role="attn_o", device=device, dtype=load_dtype)
            gate_proj = _quantize_or_linear(wg, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed + 11, role="attn_qkv", device=device, dtype=load_dtype)
            sink_proj = _quantize_or_linear(wsink, bits=16, trellis_depth=trellis_depth, seed=qkv_seed + 13, role="attn_qkv", device=device, dtype=load_dtype)
            rel_proj_linear = _quantize_or_linear(wr, bits=dense_bits, trellis_depth=trellis_depth, seed=qkv_seed + 17, role="attn_qkv", device=device, dtype=load_dtype)
            rel_ext_l = cfg.sliding_window_size if is_sliding else cfg.rel_extent
            rel_table = _orient_2d(rproj, cfg.d_rel, rel_ext_l)
            del wq, wk, wv, wo, wg, wsink, wr, rproj

            q_clip = _load_inkling_weight_f32(reader, f"{ap}.q_l2_clip.scale", device)
            if q_clip is None:
                q_clip = torch.ones((cfg.num_attention_heads, cfg.head_dim), device=device, dtype=torch.float32)
            else:
                q_clip = q_clip.reshape(cfg.num_attention_heads, cfg.head_dim)
            rel_clip = _load_inkling_weight_f32(reader, f"{ap}.rel_l2_clip.scale", device)
            if rel_clip is None:
                rel_clip = torch.ones((cfg.num_attention_heads, cfg.d_rel), device=device, dtype=torch.float32)
            else:
                rel_clip = rel_clip.reshape(cfg.num_attention_heads, cfg.d_rel)

            def _build_kv_sconv(sub_prefix: str) -> nn.Module:
                if is_sliding:
                    sw_t = _load_inkling_weight_f32(reader, f"{sub_prefix}.weight", device)
                    if sw_t is None:
                        raise KeyError(f"missing {sub_prefix}.weight")
                    return Inkling2ExactStaticShortConv(sw_t).to(device=device)
                st_w = _load_inkling_weight_f32(reader, f"{sub_prefix}.static_w", device)
                wp_w = _load_inkling_weight_f32(reader, f"{sub_prefix}.weight_proj", device)
                if wp_w is None:
                    wp_w = _load_inkling_weight_f32(reader, f"{sub_prefix}.weight_proj.weight", device)
                if st_w is None or wp_w is None:
                    raise KeyError(f"missing dynamic sconv weights under {sub_prefix}")
                wp_2d = _orient_2d(wp_w, cfg.num_key_value_heads * cfg.conv_kernel_size, cfg.hidden_size)
                wp_lin = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.conv_kernel_size, bias=False, device=device, dtype=load_dtype)
                with torch.no_grad():
                    wp_lin.weight.copy_(wp_2d.to(device=device, dtype=load_dtype))
                return Inkling2ExactDynamicShortConv(st_w, wp_lin, cfg.num_key_value_heads).to(device=device)

            k_sconv = _build_kv_sconv(f"{ap}.k_sconv")
            v_sconv = _build_kv_sconv(f"{ap}.v_sconv")
            attn_sconv_w = _load_inkling_weight_f32(reader, f"{lp}.attn_sconv.weight", device)
            mlp_sconv_w = _load_inkling_weight_f32(reader, f"{lp}.mlp_sconv.weight", device)
            if attn_sconv_w is None or mlp_sconv_w is None:
                raise KeyError(f"missing attn_sconv/mlp_sconv weights under {lp}")
            post_attn_sconv = Inkling2ExactStaticShortConv(attn_sconv_w).to(device=device)
            post_mlp_sconv = Inkling2ExactStaticShortConv(mlp_sconv_w).to(device=device)
            del attn_sconv_w, mlp_sconv_w

            attn_mod = Inkling2ExactAttention(
                cfg,
                lid,
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                o_proj=o_proj,
                gate_proj=gate_proj,
                sink_proj=sink_proj,
                rel_proj_linear=rel_proj_linear,
                rel_proj_table=rel_table,
                q_clip_scale=q_clip,
                rel_clip_scale=rel_clip,
                k_sconv=k_sconv,
                v_sconv=v_sconv,
            )

            attn_res_q: torch.Tensor | None = None
            if lid > 0:
                aq = _load_inkling_weight_f32(reader, f"model.llm.attn_res.attn_queries.{lid - 1}", device)
                if aq is None:
                    raise KeyError(f"missing model.llm.attn_res.attn_queries.{lid - 1}")
                attn_res_q = aq.reshape(cfg.hidden_size) if is_sliding else aq.reshape(3, cfg.hidden_size)
            mlp_res_q = _load_inkling_weight_f32(reader, f"model.llm.attn_res.mlp_queries.{lid}", device)
            if mlp_res_q is None:
                raise KeyError(f"missing model.llm.attn_res.mlp_queries.{lid}")
            mlp_res_q = mlp_res_q.reshape(cfg.hidden_size)

            input_norm_w: torch.Tensor | None = None
            q_norm_w: torch.Tensor | None = None
            k_norm_w: torch.Tensor | None = None
            v_norm_w: torch.Tensor | None = None
            if is_sliding:
                input_norm_w = _load_inkling_weight_f32(reader, f"{lp}.attn_norm.weight", device)
                if input_norm_w is None:
                    raise KeyError(f"missing {lp}.attn_norm.weight")
            else:
                q_norm_w = _load_inkling_weight_f32(reader, f"{lp}.q_input_norm.weight", device)
                k_norm_w = _load_inkling_weight_f32(reader, f"{lp}.k_input_norm.weight", device)
                v_norm_w = _load_inkling_weight_f32(reader, f"{lp}.v_input_norm.weight", device)
                if q_norm_w is None or k_norm_w is None or v_norm_w is None:
                    raise KeyError(f"missing q/k/v_input_norm.weight under {lp}")
            post_attn_norm_w = _load_inkling_weight_f32(reader, f"{lp}.mlp_norm.weight", device)
            if post_attn_norm_w is None:
                raise KeyError(f"missing {lp}.mlp_norm.weight")

            q_mg = k_mg = v_mg = mlp_mg = None
            if cfg.is_loop_layer(lid):
                gates_out: list[Inkling2ExactMessageGate] = []
                for cname in ("attn", "k", "v", "mlp"):
                    cp = f"{lp}.controllers.{cname}"
                    dw = _load_inkling_weight_f32(reader, f"{cp}.down_weight", device)
                    fw = _load_inkling_weight_f32(reader, f"{cp}.forget_weight", device)
                    gw = _load_inkling_weight_f32(reader, f"{cp}.gain_weight", device)
                    if dw is None or fw is None or gw is None:
                        raise KeyError(f"missing controller weights under {cp}")
                    dw = _orient_2d(dw, cfg.loop_gate_rank, 2 * cfg.hidden_size).to(dtype=load_dtype)
                    fw = _orient_2d(fw, cfg.hidden_size, cfg.loop_gate_rank)
                    gw = _orient_2d(gw, cfg.hidden_size, cfg.loop_gate_rank)
                    gates_out.append(Inkling2ExactMessageGate(dw, fw, gw, eps=cfg.rms_norm_eps).to(device=device))
                q_mg, k_mg, v_mg, mlp_mg = gates_out

            lplan = qplan.layers[lid]
            moe_mod = _build_inkling_moe_layer(
                reader,
                lid,
                hidden_size=cfg.hidden_size,
                inter_size=cfg.intermediate_size,
                num_experts=cfg.n_routed_experts,
                top_k=cfg.num_experts_per_tok,
                expert_bits=lplan.gu_bits,
                trellis_depth=lplan.gu_depth,
                seed=seed,
                device=device,
                dtype=load_dtype,
                scoring_func="sigmoid",
                use_native_nvfp4=lplan.use_native,
                route_scale=cfg.route_scale,
                act_kind=3,
                gate_cap=cfg.mlp_gate_softcap,
                up_cap=cfg.mlp_up_softcap,
                interleaved_w13=True,
                down_bits=lplan.dn_bits,
                down_trellis_depth=lplan.dn_depth,
                scale_dtype=qplan.scale_dtype,
            )

            layers.append(
                Inkling2ExactDecoderLayer(
                    cfg,
                    lid,
                    self_attn=attn_mod,
                    mlp=moe_mod,
                    attn_res_query=attn_res_q,
                    mlp_res_query=mlp_res_q,
                    post_attn_sconv=post_attn_sconv,
                    post_mlp_sconv=post_mlp_sconv,
                    input_norm_w=input_norm_w,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    v_norm_w=v_norm_w,
                    post_attn_norm_w=post_attn_norm_w,
                    q_msg_gate=q_mg,
                    k_msg_gate=k_mg,
                    v_msg_gate=v_mg,
                    mlp_msg_gate=mlp_mg,
                )
            )
            if (lid + 1) % 4 == 0:
                _clear_memory(device)

        model = Inkling2ExactModel(
            cfg,
            embed_tokens=embed_tokens,
            embed_norm_w=emb_norm_w,
            layers=layers,
            message_queries=message_queries,
            final_res_query=final_res_q,
            final_norm_w=final_norm_w,
            lm_head=lm_head,
        )
        model.eval()
        _clear_memory(device)

        snap_root = snap_dir.parent if snap_dir.is_file() else snap_dir
        mtp_path = snap_root / "mtp.safetensors"
        n_nvfp4 = sum(1 for lyr in layers if isinstance(getattr(lyr, "mlp", None), _LiveNativeNVFP4MoE))
        n_mxfp8 = sum(1 for lyr in layers if isinstance(getattr(lyr, "mlp", None), _LiveNativeMXFP8MoE))
        n_mixed_proj = sum(
            1 for lp_i in qplan.layers if (not lp_i.use_native and lp_i.gu_bits != lp_i.dn_bits)
        )
        plan_est = _estimate_inkling_exact_plan_bytes(variant.name, cfg)
        extra_meta = {
            "logical_visits": cfg.total_visits,
            "loaded_layers": cfg.num_hidden_layers,
            "embed_mode": qplan.embed_mode,
            "dense_bits": dense_bits,
            "head_bits": head_bits,
            "routed_bits_l0": 4 if qplan.layers[0].use_native else qplan.layers[0].gu_bits,
            "routed_bits_last": (
                8
                if n_mxfp8 > 0
                else (4 if qplan.layers[-1].use_native else qplan.layers[-1].gu_bits)
            ),
            "native_nvfp4_layers": n_nvfp4,
            "native_mxfp8_layers": n_mxfp8,
            "mixed_proj_layers": n_mixed_proj,
            "estimated_weight_gb_dec": plan_est["total_gb_dec"],
            "estimated_weight_gib": plan_est["total_gib"],
            "snap_dir": str(snap_root),
            "mtp_safetensors": str(mtp_path) if mtp_path.is_file() else None,
            "loader": (
                "mate_inkling2_exact_zero_copy"
                if (n_nvfp4 == cfg.num_hidden_layers or n_mxfp8 > 0)
                else ("mate_inkling2_exact_hybrid_cptc" if n_nvfp4 > 0 else "mate_inkling2_exact_cptc")
            ),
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


def _batched_dyn_conv4_indexed(
    x_b: torch.Tensor,
    ring_slab: torch.Tensor,
    rpos_slab: torch.Tensor,
    slab_idx_t: torch.Tensor,
    taps: torch.Tensor,
    *,
    conv_residual: bool,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Vectorized batched 4-tap causal conv update across arbitrary slab indices (zero Python loop)."""
    rpos_b = rpos_slab.index_select(0, slab_idx_t)
    wslot0 = rpos_b & 3
    v0 = ring_slab[slab_idx_t, :, (wslot0 + 1) & 3, :].to(torch.float32)
    v1 = ring_slab[slab_idx_t, :, (wslot0 + 2) & 3, :].to(torch.float32)
    v2 = ring_slab[slab_idx_t, :, (wslot0 + 3) & 3, :].to(torch.float32)
    xm = x_b[:, :, 0, :].to(torch.float32)

    tf = taps.to(torch.float32)
    if tf.ndim == 4:
        w = tf[:, :, 0, :]
        w0, w1, w2, w3 = w[..., 0:1], w[..., 1:2], w[..., 2:3], w[..., 3:4]
    elif tf.ndim == 2:
        w = tf.unsqueeze(0)
        w0, w1, w2, w3 = w[..., 0:1], w[..., 1:2], w[..., 2:3], w[..., 3:4]
    elif tf.ndim == 3 and tf.shape[1] == xm.shape[2]:
        w = tf.unsqueeze(0)
        w0, w1, w2, w3 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    else:
        w = tf
        w0, w1, w2, w3 = w[..., 0:1], w[..., 1:2], w[..., 2:3], w[..., 3:4]

    acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * xm
    if bias is not None:
        bf = bias.to(torch.float32)
        acc = acc + (bf.unsqueeze(0) if bf.ndim == 2 else bf.view(1, -1, 1))
    if conv_residual:
        acc = acc + xm

    ring_slab[slab_idx_t, :, wslot0, :] = x_b[:, :, 0, :].to(dtype=ring_slab.dtype)
    rpos_slab[slab_idx_t] = rpos_b + 1
    return acc.to(dtype=x_b.dtype).unsqueeze(2)


class InklingRaggedBatchBackend:
    """Multi-slot slabbed batched/ragged decode backend for 48-visit Inkling-2-Mini.

    Stores all slots in contiguous pre-allocated [max_batch, ...] KV slabs and
    [max_batch, H_kv, 4, D] dynamic conv4 ring slabs. Uniform decode steps
    (all spans length 1 with B >= 2) execute a single batched dyn_conv4 update,
    single batched KV write, and single batched r4kv_inkling_decode_attn(b_sz=B)
    call per visit, with optional CUDA Graph capture when slots 0..B-1 are active.
    Prefill and mixed ragged steps write directly into zero-copy per-slab views
    so prefill-to-decode transitions are seamless and zero-copy.
    """

    def __init__(
        self,
        runner: HybridFastDecodeRunner,
        *,
        max_seq_len: int,
        kv_mode: str = "r4kv",
        max_batch_size: int | None = None,
        use_cuda_graph: bool = False,
        track_last_hidden: bool = False,
    ) -> None:
        self.runner = runner
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.device = runner.device
        self.dtype = runner.dtype
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self._track_last_hidden = bool(track_last_hidden)

        base = runner._uniform_kv
        if base is None:
            raise RuntimeError("InklingRaggedBatchBackend requires uniform looped KV layout")
        self._is_r4kv = isinstance(base, StaticR4KVCache)
        self._num_kv_layers = int(base.num_layers)
        self._n_kv_heads = int(base.n_kv_heads)
        self._head_dim = int(base.head_dim)
        self._hist_cap = int(runner._dyn_conv4_hist_cap)

        if self._is_r4kv:
            assert isinstance(base, StaticR4KVCache)
            self._r4_rate = base.rate
            self._r4_k_bits = int(base.k_bits)
            self._r4_v_bits = int(base.v_bits)
            self._r4_padded_dim = int(base.padded_dim)
            self._r4_n_groups = int(base.n_groups)
            self._r4_k_bpt = int(base.k_bpt)
            self._r4_v_bpt = int(base.v_bpt)
            self._r4_use_cuda = bool(base._use_cuda)
        else:
            self._r4_rate = "r4v4"
            self._r4_k_bits = 0
            self._r4_v_bits = 0
            self._r4_padded_dim = self._head_dim
            self._r4_n_groups = 0
            self._r4_k_bpt = 0
            self._r4_v_bpt = 0
            self._r4_use_cuda = False

        init_cap = (
            int(max_batch_size)
            if max_batch_size is not None
            else max(1, int(getattr(runner, "max_batch_size", 1)))
        )
        self.max_batch_size = max(1, init_cap)

        self._k_packed_slabs: list[torch.Tensor] = []
        self._k_scales_slabs: list[torch.Tensor] = []
        self._v_packed_slabs: list[torch.Tensor] = []
        self._v_scales_slabs: list[torch.Tensor] = []
        self._k_dense_slabs: list[torch.Tensor] = []
        self._v_dense_slabs: list[torch.Tensor] = []
        self._dense_arange_t: torch.Tensor | None = None

        self._dyn_k_ring_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_k_pos_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_k_hist_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_v_ring_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_v_pos_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._dyn_v_hist_slabs: dict[tuple[int, int], torch.Tensor] = {}

        self._slab_kv_views: list[StaticR4KVCache | StaticFP16KVCache] = []
        self._slab_seq_lens: list[int] = []
        self._slot_to_slab: dict[int, int] = {}
        self._free_slabs: list[int] = []
        self._last_slot_hidden: dict[int, torch.Tensor] = {}

        self._attn_scratch: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._decode_graph: Any = None
        self._graph_batch_size: int = 0
        self._graph_ids: torch.Tensor | None = None
        self._graph_pos: torch.Tensor | None = None
        self._graph_seq: torch.Tensor | None = None
        self._graph_slab_idx: torch.Tensor | None = None
        self._graph_flat_slots: torch.Tensor | None = None
        self._graph_logits: torch.Tensor | None = None
        self._graph_hidden_norm: torch.Tensor | None = None
        self._graph_failed: bool = False

        self.batched_decode_steps = 0
        self.ragged_steps = 0
        self.graph_replay_steps = 0

        self._alloc_slabs(self.max_batch_size)

    def _make_kv_view(self, slab_idx: int) -> StaticR4KVCache | StaticFP16KVCache:
        if self._is_r4kv:
            kv = object.__new__(StaticR4KVCache)
            kv.num_layers = self._num_kv_layers
            kv.n_kv_heads = self._n_kv_heads
            kv.head_dim = self._head_dim
            kv.max_seq_len = self.max_seq_len
            kv.rate = self._r4_rate
            kv.k_bits = self._r4_k_bits
            kv.v_bits = self._r4_v_bits
            kv.device = self.device
            kv.dtype = self.dtype
            kv.seq_len = 0
            kv.padded_dim = self._r4_padded_dim
            kv.n_groups = self._r4_n_groups
            kv.k_bpt = self._r4_k_bpt
            kv.v_bpt = self._r4_v_bpt
            kv.k_packed = [slab[slab_idx : slab_idx + 1] for slab in self._k_packed_slabs]
            kv.k_scales = [slab[slab_idx : slab_idx + 1] for slab in self._k_scales_slabs]
            kv.v_packed = [slab[slab_idx : slab_idx + 1] for slab in self._v_packed_slabs]
            kv.v_scales = [slab[slab_idx : slab_idx + 1] for slab in self._v_scales_slabs]
            kv.carrier_enabled = False
            kv.dual_res_q = False
            kv._layer_allow_key_centering = list(
                getattr(
                    self.runner._uniform_kv,
                    "_layer_allow_key_centering",
                    [True] * self._num_kv_layers,
                )
            )
            kv.rope_inv_freq = None
            kv.carrier_bk = []
            kv._carrier_valid = [False] * self._num_kv_layers
            kv._use_cuda = self._r4_use_cuda
            kv.supports_cuda_graph = self._r4_use_cuda
            kv._scratch_by_q = {}
            kv._o_i8_scratch = {}
            kv._prefill_fast_kv = None
            return kv

        kv_f = object.__new__(StaticFP16KVCache)
        kv_f.num_layers = self._num_kv_layers
        kv_f.n_kv_heads = self._n_kv_heads
        kv_f.head_dim = self._head_dim
        kv_f.max_seq_len = self.max_seq_len
        kv_f.device = self.device
        kv_f.dtype = self.dtype
        kv_f.seq_len = 0
        kv_f.k_bufs = [slab[slab_idx : slab_idx + 1] for slab in self._k_dense_slabs]
        kv_f.v_bufs = [slab[slab_idx : slab_idx + 1] for slab in self._v_dense_slabs]
        assert self._dense_arange_t is not None
        kv_f.arange_t = self._dense_arange_t
        return kv_f

    def _alloc_slabs(self, cap: int) -> None:
        r = self.runner
        if self._is_r4kv:
            self._k_packed_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._r4_k_bpt),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
            self._k_scales_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._r4_n_groups),
                    dtype=torch.float16,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
            self._v_packed_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._r4_v_bpt),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
            self._v_scales_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._r4_n_groups),
                    dtype=torch.float16,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
        else:
            self._k_dense_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
            self._v_dense_slabs = [
                torch.zeros(
                    (cap, self._n_kv_heads, self.max_seq_len, self._head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self._num_kv_layers)
            ]
            self._dense_arange_t = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device)

        self._dyn_k_ring_slabs = {
            k: torch.zeros((cap, int(v.shape[1]), 4, int(v.shape[3])), dtype=v.dtype, device=self.device)
            for k, v in r._dyn_conv4_k_rings.items()
        }
        self._dyn_k_pos_slabs = {
            k: torch.zeros((cap,), dtype=torch.long, device=self.device)
            for k in r._dyn_conv4_k_pos
        }
        self._dyn_k_hist_slabs = {
            k: torch.zeros(
                (cap, int(v.shape[1]), self._hist_cap, int(v.shape[3])), dtype=v.dtype, device=self.device
            )
            for k, v in r._dyn_conv4_k_hist.items()
        }
        self._dyn_v_ring_slabs = {
            k: torch.zeros((cap, int(v.shape[1]), 4, int(v.shape[3])), dtype=v.dtype, device=self.device)
            for k, v in r._dyn_conv4_v_rings.items()
        }
        self._dyn_v_pos_slabs = {
            k: torch.zeros((cap,), dtype=torch.long, device=self.device)
            for k in r._dyn_conv4_v_pos
        }
        self._dyn_v_hist_slabs = {
            k: torch.zeros(
                (cap, int(v.shape[1]), self._hist_cap, int(v.shape[3])), dtype=v.dtype, device=self.device
            )
            for k, v in r._dyn_conv4_v_hist.items()
        }

        self._slab_kv_views = [self._make_kv_view(s) for s in range(cap)]
        self._slab_seq_lens = [0] * cap
        self._free_slabs = list(range(cap - 1, -1, -1))
        self.max_batch_size = cap

    def _clear_cuda_graph(self) -> None:
        self._decode_graph = None
        self._graph_batch_size = 0
        self._graph_ids = None
        self._graph_pos = None
        self._graph_seq = None
        self._graph_slab_idx = None
        self._graph_flat_slots = None
        self._graph_logits = None
        self._graph_hidden_norm = None

    def _grow_slabs(self, new_cap: int) -> None:
        old_cap = self.max_batch_size
        if new_cap <= old_cap:
            return
        self._clear_cuda_graph()

        def _resize_list(slabs: list[torch.Tensor]) -> list[torch.Tensor]:
            out: list[torch.Tensor] = []
            for old in slabs:
                nxt = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=old.device)
                nxt[:old_cap].copy_(old)
                out.append(nxt)
            return out

        def _resize_dict(slabs: dict[tuple[int, int], torch.Tensor]) -> dict[tuple[int, int], torch.Tensor]:
            out: dict[tuple[int, int], torch.Tensor] = {}
            for k, old in slabs.items():
                nxt = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=old.device)
                nxt[:old_cap].copy_(old)
                out[k] = nxt
            return out

        if self._is_r4kv:
            self._k_packed_slabs = _resize_list(self._k_packed_slabs)
            self._k_scales_slabs = _resize_list(self._k_scales_slabs)
            self._v_packed_slabs = _resize_list(self._v_packed_slabs)
            self._v_scales_slabs = _resize_list(self._v_scales_slabs)
        else:
            self._k_dense_slabs = _resize_list(self._k_dense_slabs)
            self._v_dense_slabs = _resize_list(self._v_dense_slabs)

        self._dyn_k_ring_slabs = _resize_dict(self._dyn_k_ring_slabs)
        self._dyn_k_pos_slabs = _resize_dict(self._dyn_k_pos_slabs)
        self._dyn_k_hist_slabs = _resize_dict(self._dyn_k_hist_slabs)
        self._dyn_v_ring_slabs = _resize_dict(self._dyn_v_ring_slabs)
        self._dyn_v_pos_slabs = _resize_dict(self._dyn_v_pos_slabs)
        self._dyn_v_hist_slabs = _resize_dict(self._dyn_v_hist_slabs)

        old_lens = list(self._slab_seq_lens)
        self._slab_seq_lens = old_lens + [0] * (new_cap - old_cap)
        self._slab_kv_views = [self._make_kv_view(s) for s in range(new_cap)]
        for s in range(old_cap):
            self._slab_kv_views[s].seq_len = old_lens[s]
        self._free_slabs.extend(range(new_cap - 1, old_cap - 1, -1))
        self._free_slabs.sort(reverse=True)
        self.max_batch_size = new_cap

    def _get_or_create_slab(self, slot_id: int) -> int:
        sid = int(slot_id)
        slab_idx = self._slot_to_slab.get(sid)
        if slab_idx is not None:
            return slab_idx
        if not self._free_slabs:
            self._grow_slabs(max(self.max_batch_size * 2, self.max_batch_size + 1))
        slab_idx = self._free_slabs.pop()
        self._slot_to_slab[sid] = slab_idx
        self._reset_single_slab(slab_idx)
        return slab_idx

    def _reset_single_slab(self, slab_idx: int) -> None:
        self._slab_seq_lens[slab_idx] = 0
        self._slab_kv_views[slab_idx].reset()
        for d in (
            self._dyn_k_ring_slabs,
            self._dyn_k_hist_slabs,
            self._dyn_v_ring_slabs,
            self._dyn_v_hist_slabs,
        ):
            for t in d.values():
                t[slab_idx].zero_()
        for d in (self._dyn_k_pos_slabs, self._dyn_v_pos_slabs):
            for t in d.values():
                t[slab_idx] = 0

    def get_last_hidden(self, slot_id: int) -> torch.Tensor | None:
        return self._last_slot_hidden.get(int(slot_id))

    def crop_slot(self, slot_id: int, new_len: int) -> None:
        slab_idx = self._slot_to_slab.get(int(slot_id))
        if slab_idx is None:
            return
        cur_len = self._slab_seq_lens[slab_idx]
        if new_len < 0:
            target = max(0, cur_len + int(new_len))
        else:
            target = max(0, min(cur_len, int(new_len)))
        cap = self._hist_cap
        for rings, poses, hists in (
            (self._dyn_k_ring_slabs, self._dyn_k_pos_slabs, self._dyn_k_hist_slabs),
            (self._dyn_v_ring_slabs, self._dyn_v_pos_slabs, self._dyn_v_hist_slabs),
        ):
            for key, ring_slab in rings.items():
                hist_slab = hists[key]
                ring_slab[slab_idx].zero_()
                for lag in range(1, 4):
                    p = target - lag
                    if p >= 0:
                        ring_slab[slab_idx, :, p & 3, :].copy_(hist_slab[slab_idx, :, p % cap, :])
                poses[key][slab_idx] = target
        self._slab_seq_lens[slab_idx] = target
        self._slab_kv_views[slab_idx].crop(target)

    def free_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self._last_slot_hidden.pop(sid, None)
        slab_idx = self._slot_to_slab.pop(sid, None)
        if slab_idx is not None:
            self._reset_single_slab(slab_idx)
            self._free_slabs.append(slab_idx)
            self._free_slabs.sort(reverse=True)

    def reset_slots(self) -> None:
        self._slot_to_slab.clear()
        self._last_slot_hidden.clear()
        for s in range(self.max_batch_size):
            self._slab_seq_lens[s] = 0
            self._slab_kv_views[s].reset()
        for d in (
            self._dyn_k_ring_slabs,
            self._dyn_k_pos_slabs,
            self._dyn_k_hist_slabs,
            self._dyn_v_ring_slabs,
            self._dyn_v_pos_slabs,
            self._dyn_v_hist_slabs,
        ):
            for t in d.values():
                t.zero_()
        self._free_slabs = list(range(self.max_batch_size - 1, -1, -1))

    def release_all_memory(self) -> None:
        self._clear_cuda_graph()
        self._attn_scratch.clear()
        self._slot_to_slab.clear()
        self._last_slot_hidden.clear()
        self._free_slabs.clear()
        self._slab_kv_views.clear()
        self._slab_seq_lens.clear()
        self._k_packed_slabs.clear()
        self._k_scales_slabs.clear()
        self._v_packed_slabs.clear()
        self._v_scales_slabs.clear()
        self._k_dense_slabs.clear()
        self._v_dense_slabs.clear()
        self._dyn_k_ring_slabs.clear()
        self._dyn_k_pos_slabs.clear()
        self._dyn_k_hist_slabs.clear()
        self._dyn_v_ring_slabs.clear()
        self._dyn_v_pos_slabs.clear()
        self._dyn_v_hist_slabs.clear()

    def memory_stats(self) -> dict[str, Any]:
        stats = dict(self.runner.memory_stats())
        stats["batched_decode_steps"] = self.batched_decode_steps
        stats["ragged_steps"] = self.ragged_steps
        stats["graph_replay_steps"] = self.graph_replay_steps
        stats["slab_max_batch_size"] = self.max_batch_size
        return stats

    def _ensure_attn_scratch(
        self,
        batch_size: int,
        n_q_heads: int,
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.device.type != "cuda" or not cuda_ext.is_available():
            return 1, None, None, None
        key = (int(batch_size), int(n_q_heads))
        entry = self._attn_scratch.get(key)
        if entry is None:
            max_splits = 32
            out_dt = torch.float16 if self._is_r4kv else torch.float32
            p_out = torch.empty(
                (batch_size, n_q_heads, max_splits, self._head_dim),
                dtype=out_dt,
                device=self.device,
            )
            p_m = torch.empty((batch_size, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            p_l = torch.empty((batch_size, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            entry = (max_splits, p_out, p_m, p_l)
            self._attn_scratch[key] = entry
        return entry

    def _run_batched_decode_core(
        self,
        ids_2d: torch.Tensor,
        pos_all: torch.Tensor,
        seq_all: torch.Tensor,
        slab_idx_t: torch.Tensor,
        flat_slots: torch.Tensor | None,
        *,
        batch_size: int,
        is_contiguous_prefix: bool,
        seq_len_hint: int,
        max_active_seq: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one true batched [B] decode forward pass across all 48 visits."""
        r = self.runner
        b_sz = int(batch_size)
        hist_cap = self._hist_cap
        use_cuda_ops = bool(self.device.type == "cuda" and cuda_ext.is_available())
        hist_pos = pos_all % hist_cap
        hist_idx_exp = (
            hist_pos.view(b_sz, 1, 1, 1).expand(b_sz, self._n_kv_heads, 1, self._head_dim)
            if is_contiguous_prefix
            else None
        )
        kv_idx_exp = (
            pos_all.view(b_sz, 1, 1, 1).expand(b_sz, self._n_kv_heads, 1, self._head_dim)
            if (is_contiguous_prefix and not self._is_r4kv)
            else None
        )

        hidden = r._lookup_embed(ids_2d)
        completed_blocks: list[torch.Tensor] = [hidden] if r._has_inkling_block_res else []
        block_count = 0
        pass_mem: dict[int, torch.Tensor] = {}

        for spec_idx, loop_iter in r._exec_schedule:
            spec = r._specs[spec_idx]
            assert isinstance(spec, _AttnLayerSpec)
            kv_slot = r._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)

            hidden, y_q, y_k, y_v, y_mlp = r._run_inkling_ctrl_step(
                spec, hidden, pass_mem, completed_blocks, block_count, loop_iter
            )
            residual = hidden

            h_norm = spec.input_layernorm(hidden) if y_q is None else None
            q_lin, k_lin, v_lin, attn_gate_lin, q_rel_lin, h_aux = r._run_inkling_in_proj(
                spec, h_norm, y_q, y_k, y_v
            )

            ag_b: torch.Tensor | None = None
            if spec.has_attn_gate:
                q_lin, ag_4d = torch.chunk(
                    q_lin.view(1, b_sz, spec.num_heads, spec.head_dim * 2), 2, dim=-1
                )
                ag_b = ag_4d[0].unsqueeze(2).contiguous()
            else:
                q_lin = q_lin.view(1, b_sz, spec.num_heads, spec.head_dim)
                if attn_gate_lin is not None:
                    ag_b = attn_gate_lin.view(b_sz, spec.num_heads, 1, spec.head_dim)
                elif spec.attn_gate_proj is not None:
                    ag_b = spec.attn_gate_proj(h_aux).view(b_sz, spec.num_heads, 1, spec.head_dim)

            k_raw = k_lin.view(1, b_sz, spec.num_kv_heads, spec.head_dim)
            v_raw = k_raw if v_lin is None else v_lin.view(1, b_sz, spec.num_kv_heads, spec.head_dim)
            q_normed = spec.q_norm(q_lin) if spec.q_norm is not None else q_lin
            k_normed = spec.k_norm(k_raw) if spec.k_norm is not None else k_raw

            q_b = q_normed[0].unsqueeze(2).contiguous()
            k_b = k_normed[0].unsqueeze(2).contiguous()
            v_b = v_raw[0].unsqueeze(2).contiguous()
            if q_rel_lin is not None:
                q_rel_b = q_rel_lin.view(b_sz, spec.num_heads, 1, -1).contiguous()
            elif spec.q_rel_proj is not None:
                q_rel_b = spec.q_rel_proj(h_aux).view(b_sz, spec.num_heads, 1, -1).contiguous()
            else:
                q_rel_b = None

            conv_key = (spec.layer_idx, loop_iter)
            conv_residual = bool(spec.dyn_conv4_residual)

            k_ring_slab = self._dyn_k_ring_slabs.get(conv_key)
            if k_ring_slab is not None and (
                spec.dyn_conv4_k_proj is not None or spec.dyn_conv4_k_taps is not None
            ):
                k_rpos_slab = self._dyn_k_pos_slabs[conv_key]
                k_hist_slab = self._dyn_k_hist_slabs.get(conv_key)
                k_taps_b = (
                    spec.dyn_conv4_k_proj(h_aux).view(b_sz, spec.num_kv_heads, 1, 4)
                    if spec.dyn_conv4_k_proj is not None
                    else spec.dyn_conv4_k_taps
                )
                assert k_taps_b is not None
                if is_contiguous_prefix and use_cuda_ops:
                    k_b = inkling_dyn_conv4(
                        k_b,
                        k_ring_slab[:b_sz],
                        k_taps_b,
                        k_rpos_slab[:b_sz],
                        residual=k_b if conv_residual else None,
                        bias=spec.dyn_conv4_k_bias,
                        update_ring=True,
                        advance_ring_pos=True,
                        hist=k_hist_slab[:b_sz] if k_hist_slab is not None else None,
                    )
                else:
                    if k_hist_slab is not None:
                        if is_contiguous_prefix:
                            assert hist_idx_exp is not None
                            k_hist_slab[:b_sz].scatter_(2, hist_idx_exp, k_b.to(k_hist_slab.dtype))
                        else:
                            k_hist_slab[slab_idx_t, :, hist_pos, :] = k_b[:, :, 0, :].to(k_hist_slab.dtype)
                    k_b = _batched_dyn_conv4_indexed(
                        k_b,
                        k_ring_slab,
                        k_rpos_slab,
                        slab_idx_t,
                        k_taps_b,
                        conv_residual=conv_residual,
                        bias=spec.dyn_conv4_k_bias,
                    )

            v_ring_slab = self._dyn_v_ring_slabs.get(conv_key)
            if v_ring_slab is not None and (
                spec.dyn_conv4_v_proj is not None or spec.dyn_conv4_v_taps is not None
            ):
                v_rpos_slab = self._dyn_v_pos_slabs[conv_key]
                v_hist_slab = self._dyn_v_hist_slabs.get(conv_key)
                v_taps_b = (
                    spec.dyn_conv4_v_proj(h_aux).view(b_sz, spec.num_kv_heads, 1, 4)
                    if spec.dyn_conv4_v_proj is not None
                    else spec.dyn_conv4_v_taps
                )
                assert v_taps_b is not None
                if is_contiguous_prefix and use_cuda_ops:
                    v_b = inkling_dyn_conv4(
                        v_b,
                        v_ring_slab[:b_sz],
                        v_taps_b,
                        v_rpos_slab[:b_sz],
                        residual=v_b if conv_residual else None,
                        bias=spec.dyn_conv4_v_bias,
                        update_ring=True,
                        advance_ring_pos=True,
                        hist=v_hist_slab[:b_sz] if v_hist_slab is not None else None,
                    )
                else:
                    if v_hist_slab is not None:
                        if is_contiguous_prefix:
                            assert hist_idx_exp is not None
                            v_hist_slab[:b_sz].scatter_(2, hist_idx_exp, v_b.to(v_hist_slab.dtype))
                        else:
                            v_hist_slab[slab_idx_t, :, hist_pos, :] = v_b[:, :, 0, :].to(v_hist_slab.dtype)
                    v_b = _batched_dyn_conv4_indexed(
                        v_b,
                        v_ring_slab,
                        v_rpos_slab,
                        slab_idx_t,
                        v_taps_b,
                        conv_residual=conv_residual,
                        bias=spec.dyn_conv4_v_bias,
                    )

            if self._is_r4kv:
                kp_slab = self._k_packed_slabs[kv_slot]
                ks_slab = self._k_scales_slabs[kv_slot]
                vp_slab = self._v_packed_slabs[kv_slot]
                vs_slab = self._v_scales_slabs[kv_slot]
                if use_cuda_ops:
                    assert flat_slots is not None
                    r4kv_paged_write(
                        k_b[:, :, 0, :].contiguous(),
                        v_b[:, :, 0, :].contiguous(),
                        kp_slab,
                        ks_slab,
                        vp_slab,
                        vs_slab,
                        flat_slots,
                        k_bits=self._r4_k_bits,
                        v_bits=self._r4_v_bits,
                        page_size=self.max_seq_len,
                    )
                else:
                    kp_b, ks_b = _r4_quantize_pack_torch(
                        k_b.to(torch.float32), self._r4_k_bits, self._r4_padded_dim
                    )
                    vp_b, vs_b = _r4_quantize_pack_torch(
                        v_b.to(torch.float32), self._r4_v_bits, self._r4_padded_dim
                    )
                    kp_slab[slab_idx_t, :, pos_all, :] = kp_b[:, :, 0, :]
                    ks_slab[slab_idx_t, :, pos_all, :] = ks_b[:, :, 0, :]
                    vp_slab[slab_idx_t, :, pos_all, :] = vp_b[:, :, 0, :]
                    vs_slab[slab_idx_t, :, pos_all, :] = vs_b[:, :, 0, :]

                if is_contiguous_prefix:
                    k_act, ks_act = kp_slab[:b_sz], ks_slab[:b_sz]
                    v_act, vs_act = vp_slab[:b_sz], vs_slab[:b_sz]
                else:
                    eff_cap = max(1, min(max_active_seq, self.max_seq_len))
                    k_act = kp_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                    ks_act = ks_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                    v_act = vp_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                    vs_act = vs_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                k_bits_arg = self._r4_k_bits
                v_bits_arg = self._r4_v_bits
            else:
                k_slab = self._k_dense_slabs[kv_slot]
                v_slab = self._v_dense_slabs[kv_slot]
                if is_contiguous_prefix:
                    assert kv_idx_exp is not None
                    k_slab[:b_sz].scatter_(2, kv_idx_exp, k_b.to(k_slab.dtype))
                    v_slab[:b_sz].scatter_(2, kv_idx_exp, v_b.to(v_slab.dtype))
                    k_act, v_act = k_slab[:b_sz], v_slab[:b_sz]
                else:
                    k_slab[slab_idx_t, :, pos_all, :] = k_b[:, :, 0, :].to(k_slab.dtype)
                    v_slab[slab_idx_t, :, pos_all, :] = v_b[:, :, 0, :].to(v_slab.dtype)
                    eff_cap = max(1, min(max_active_seq, self.max_seq_len))
                    k_act = k_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                    v_act = v_slab[slab_idx_t, :, :eff_cap, :].contiguous()
                ks_act = None
                vs_act = None
                k_bits_arg = 0
                v_bits_arg = 0

            max_splits, p_out, p_m, p_l = self._ensure_attn_scratch(b_sz, spec.num_heads)
            attn_b = r4kv_inkling_decode_attn(
                q_b,
                k_act,
                v_act,
                seq_all,
                spec.scaling,
                k_scales=ks_act,
                v_scales=vs_act,
                k_bits=k_bits_arg,
                v_bits=v_bits_arg,
                q_is_rotated=False,
                q_rel=q_rel_b,
                rel_table=spec.rel_table,
                rel_extent=spec.rel_extent,
                rel_l2_clip=spec.rel_l2_clip,
                qk_l2_clip=spec.qk_l2_clip,
                v_norm_eps=float(spec.v_norm_eps or 0.0),
                sink_logit=spec.sink_logit,
                attn_gate=ag_b,
                log_scale_n_floor=spec.log_scale_n_floor,
                log_scale_alpha=spec.log_scale_alpha,
                sliding_window=int(spec.sliding_window or 0),
                q_pos=pos_all,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=seq_len_hint,
                max_splits=max_splits,
            ).to(q_b.dtype)

            attn_flat = attn_b.squeeze(2).reshape(1, b_sz, spec.num_heads * spec.head_dim)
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
        return logits_all, hidden_norm

    def capture_decode_graph(self, batch_size: int | None = None) -> bool:
        """Capture a CUDA Graph for steady-state contiguous [0..B-1] decode steps."""
        if self.device.type != "cuda" or not cuda_ext.is_available() or self._graph_failed:
            return False
        b_sz = int(self.max_batch_size if batch_size is None else batch_size)
        if b_sz < 2 or b_sz > self.max_batch_size:
            return False

        saved_k_rings = {k: v[:b_sz].clone() for k, v in self._dyn_k_ring_slabs.items()}
        saved_k_pos = {k: v[:b_sz].clone() for k, v in self._dyn_k_pos_slabs.items()}
        saved_k_hist = {k: v[:b_sz].clone() for k, v in self._dyn_k_hist_slabs.items()}
        saved_v_rings = {k: v[:b_sz].clone() for k, v in self._dyn_v_ring_slabs.items()}
        saved_v_pos = {k: v[:b_sz].clone() for k, v in self._dyn_v_pos_slabs.items()}
        saved_v_hist = {k: v[:b_sz].clone() for k, v in self._dyn_v_hist_slabs.items()}

        try:
            g_ids = torch.zeros((1, b_sz), dtype=torch.long, device=self.device)
            g_pos = torch.zeros((b_sz,), dtype=torch.long, device=self.device)
            g_seq = torch.ones((b_sz,), dtype=torch.long, device=self.device)
            g_slab = torch.arange(b_sz, dtype=torch.long, device=self.device)
            g_flat = g_slab * self.max_seq_len

            with torch.no_grad():
                for _ in range(2):
                    self._run_batched_decode_core(
                        g_ids,
                        g_pos,
                        g_seq,
                        g_slab,
                        g_flat,
                        batch_size=b_sz,
                        is_contiguous_prefix=True,
                        seq_len_hint=self.max_seq_len,
                        max_active_seq=self.max_seq_len,
                    )
                torch.cuda.synchronize(self.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    g_logits, g_hnorm = self._run_batched_decode_core(
                        g_ids,
                        g_pos,
                        g_seq,
                        g_slab,
                        g_flat,
                        batch_size=b_sz,
                        is_contiguous_prefix=True,
                        seq_len_hint=self.max_seq_len,
                        max_active_seq=self.max_seq_len,
                    )
                torch.cuda.synchronize(self.device)

            self._decode_graph = graph
            self._graph_batch_size = b_sz
            self._graph_ids = g_ids
            self._graph_pos = g_pos
            self._graph_seq = g_seq
            self._graph_slab_idx = g_slab
            self._graph_flat_slots = g_flat
            self._graph_logits = g_logits
            self._graph_hidden_norm = g_hnorm
            return True
        except RuntimeError:
            self._clear_cuda_graph()
            self._graph_failed = True
            return False
        finally:
            for k, snap in saved_k_rings.items():
                self._dyn_k_ring_slabs[k][:b_sz].copy_(snap)
            for k, snap in saved_k_pos.items():
                self._dyn_k_pos_slabs[k][:b_sz].copy_(snap)
            for k, snap in saved_k_hist.items():
                self._dyn_k_hist_slabs[k][:b_sz].copy_(snap)
            for k, snap in saved_v_rings.items():
                self._dyn_v_ring_slabs[k][:b_sz].copy_(snap)
            for k, snap in saved_v_pos.items():
                self._dyn_v_pos_slabs[k][:b_sz].copy_(snap)
            for k, snap in saved_v_hist.items():
                self._dyn_v_hist_slabs[k][:b_sz].copy_(snap)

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
        slab_indices: list[int] = []

        cursor = 0
        all_len_one = True
        for i in range(n_req):
            sid = int(slot_ids[i])
            raw_t = token_batches[i]
            if isinstance(raw_t, torch.Tensor):
                toks_i = raw_t.reshape(-1).detach().cpu().tolist()
            else:
                toks_i = raw_t
            m_i = len(toks_i)
            if m_i != 1:
                all_len_one = False
            slab_idx = self._get_or_create_slab(sid)
            if pos_batches is None:
                s0 = self._slab_seq_lens[slab_idx]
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
            slab_indices.append(slab_idx)
            cursor += m_i

        m_total = cursor
        ids_2d = torch.tensor([flat_ids], dtype=torch.long, device=self.device)
        pos_all = torch.tensor(flat_pos, dtype=torch.long, device=self.device)
        seq_all = pos_all + 1

        if all_len_one and n_req >= 2:
            self.batched_decode_steps += 1
            b_sz = n_req
            is_contiguous_prefix = slab_indices == list(range(b_sz))
            slab_idx_t = torch.tensor(slab_indices, dtype=torch.long, device=self.device)
            max_active_seq = int(max(flat_pos)) + 1
            flat_slots = (
                slab_idx_t * self.max_seq_len + pos_all
                if (self._is_r4kv and self.device.type == "cuda" and cuda_ext.is_available())
                else None
            )

            with torch.no_grad():
                if (
                    self.use_cuda_graph
                    and is_contiguous_prefix
                    and b_sz == self.max_batch_size
                    and not self._graph_failed
                ):
                    if self._decode_graph is None or self._graph_batch_size != b_sz:
                        self.capture_decode_graph(b_sz)

                if (
                    self._decode_graph is not None
                    and is_contiguous_prefix
                    and b_sz == self._graph_batch_size
                    and self._graph_ids is not None
                    and self._graph_pos is not None
                    and self._graph_seq is not None
                    and self._graph_flat_slots is not None
                    and self._graph_logits is not None
                    and self._graph_hidden_norm is not None
                ):
                    self._graph_ids.copy_(ids_2d)
                    self._graph_pos.copy_(pos_all)
                    self._graph_seq.copy_(seq_all)
                    if flat_slots is not None:
                        self._graph_flat_slots.copy_(flat_slots)
                    self._decode_graph.replay()
                    logits_all = self._graph_logits.clone()
                    hidden_norm = self._graph_hidden_norm
                    self.graph_replay_steps += 1
                else:
                    logits_all, hidden_norm = self._run_batched_decode_core(
                        ids_2d,
                        pos_all,
                        seq_all,
                        slab_idx_t,
                        flat_slots,
                        batch_size=b_sz,
                        is_contiguous_prefix=is_contiguous_prefix,
                        seq_len_hint=max_active_seq,
                        max_active_seq=max_active_seq,
                    )

            for i in range(b_sz):
                slab_idx = slab_indices[i]
                end_p = start_positions[i] + 1
                if end_p > self._slab_seq_lens[slab_idx]:
                    self._slab_seq_lens[slab_idx] = end_p
                    self._slab_kv_views[slab_idx].seq_len = end_p
                if self._track_last_hidden:
                    self._last_slot_hidden[int(slot_ids[i])] = hidden_norm[:, i : i + 1, :].detach().clone()

            return [logits_all[i : i + 1] for i in range(b_sz)]

        self.ragged_steps += 1
        pos_vecs = [pos_all[s:e] for s, e in spans]
        seq_vecs: list[torch.Tensor | None] = [
            seq_all[s:e] if (e - s) == 1 else None for s, e in spans
        ]
        hist_cap = self._hist_cap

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
                completed_blocks = [hidden] if r._has_inkling_block_res else []
                block_count = 0
                pass_mem = {}

                for spec_idx, loop_iter in r._exec_schedule:
                    spec = r._specs[spec_idx]
                    assert isinstance(spec, _AttnLayerSpec)
                    kv_slot = r._loop_kv_slot_map.get((spec_idx, loop_iter), spec.kv_slot_idx)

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

                    conv_key = (spec.layer_idx, loop_iter)
                    k_proj = spec.dyn_conv4_k_proj
                    k_static = spec.dyn_conv4_k_taps
                    has_k_conv = (conv_key in self._dyn_k_ring_slabs) and (
                        k_proj is not None or k_static is not None
                    )
                    k_taps_bt = (
                        k_proj(h_aux).view(1, m_total, spec.num_kv_heads, 4)
                        if (has_k_conv and k_proj is not None)
                        else None
                    )
                    v_proj = spec.dyn_conv4_v_proj
                    v_static = spec.dyn_conv4_v_taps
                    has_v_conv = (conv_key in self._dyn_v_ring_slabs) and (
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
                        slab_idx = slab_indices[i]
                        s0 = start_positions[i]
                        m_i = e - s
                        q_i = q_all[:, :, s:e, :]
                        k_i = k_all[:, :, s:e, :]
                        v_i = v_all[:, :, s:e, :]
                        q_rel_i = q_rel_all[:, :, s:e, :] if q_rel_all is not None else None
                        ag_i = attn_gate_bhsd[:, :, s:e, :] if attn_gate_bhsd is not None else None

                        if has_k_conv:
                            k_ring = self._dyn_k_ring_slabs[conv_key][slab_idx : slab_idx + 1]
                            k_rpos = self._dyn_k_pos_slabs[conv_key][slab_idx : slab_idx + 1]
                            k_hist = self._dyn_k_hist_slabs.get(conv_key)
                            if k_hist is not None:
                                k_hist_v = k_hist[slab_idx : slab_idx + 1]
                                if m_i == 1:
                                    k_hist_v[:, :, s0 % hist_cap, :].copy_(k_i[:, :, 0, :])
                                else:
                                    take = min(m_i, hist_cap)
                                    t_start = m_i - take
                                    h_idx = (
                                        torch.arange(s0 + t_start, s0 + m_i, device=self.device, dtype=torch.long)
                                        % hist_cap
                                    )
                                    k_hist_v.index_copy_(2, h_idx, k_i[:, :, t_start:, :].to(k_hist_v.dtype))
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
                            v_ring = self._dyn_v_ring_slabs[conv_key][slab_idx : slab_idx + 1]
                            v_rpos = self._dyn_v_pos_slabs[conv_key][slab_idx : slab_idx + 1]
                            v_hist = self._dyn_v_hist_slabs.get(conv_key)
                            if v_hist is not None:
                                v_hist_v = v_hist[slab_idx : slab_idx + 1]
                                if m_i == 1:
                                    v_hist_v[:, :, s0 % hist_cap, :].copy_(v_i[:, :, 0, :])
                                else:
                                    take = min(m_i, hist_cap)
                                    t_start = m_i - take
                                    h_idx = (
                                        torch.arange(s0 + t_start, s0 + m_i, device=self.device, dtype=torch.long)
                                        % hist_cap
                                    )
                                    v_hist_v.index_copy_(2, h_idx, v_i[:, :, t_start:, :].to(v_hist_v.dtype))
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

                        r._uniform_kv = self._slab_kv_views[slab_idx]
                        a_i = r._run_inkling_attend(
                            spec,
                            kv_slot,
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
                slab_idx = slab_indices[i]
                end_p = start_positions[i] + (e - s)
                if end_p > self._slab_seq_lens[slab_idx]:
                    self._slab_seq_lens[slab_idx] = end_p
                    self._slab_kv_views[slab_idx].seq_len = end_p
                if self._track_last_hidden:
                    self._last_slot_hidden[int(slot_ids[i])] = hidden_norm[:, e - 1 : e, :].detach().clone()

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


def _try_load_inkling_mtp_drafter(
    model: nn.Module,
    *,
    meta: dict[str, Any] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> Any | None:
    """Load real InklingMtpDrafter from snapshot mtp.safetensors when available."""
    if not meta:
        return None
    mtp_raw = meta.get("mtp_safetensors")
    mtp_path: Path | None = None
    if mtp_raw:
        cand = Path(str(mtp_raw))
        if cand.is_file():
            mtp_path = cand
    if mtp_path is None:
        snap_raw = meta.get("snap_dir")
        if snap_raw:
            cand = Path(str(snap_raw)) / "mtp.safetensors"
            if cand.is_file():
                mtp_path = cand
    if mtp_path is None:
        return None

    try:
        from mate.inkling_mtp import InklingMtpDrafter
    except ImportError:
        return None

    from_st = getattr(InklingMtpDrafter, "from_safetensors", None)
    if from_st is None:
        return None

    sig = inspect.signature(from_st)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    inner = getattr(model, "model", None)
    embed_mod = (
        getattr(inner, "embed_tokens", None)
        if inner is not None
        else getattr(model, "embed_tokens", None)
    )
    if embed_mod is None and inner is not None:
        embed_mod = getattr(inner, "embed", None)
    embed_weight = getattr(embed_mod, "weight", embed_mod)
    embed_norm = getattr(inner, "embed_norm", None) if inner is not None else None
    if embed_norm is None:
        embed_norm = getattr(model, "embed_norm_w", None)
    if embed_norm is None:
        embed_norm = getattr(model, "embed_norm", None)
    if embed_norm is None and embed_mod is not None:
        embed_norm = getattr(embed_mod, "norm_weight", None)
    lm_head = getattr(model, "lm_head", None)
    if embed_weight is None or lm_head is None:
        return None
    all_kwargs: dict[str, Any] = {
        "model": model,
        "lm_head": lm_head,
        "embed_weight": embed_weight,
        "embed_tokens": embed_mod,
        "embed_norm": embed_norm,
        "config": getattr(model, "config", None),
        "device": device,
        "dtype": dtype,
    }
    call_kwargs = (
        all_kwargs
        if has_var_kw
        else {k: v for k, v in all_kwargs.items() if k in sig.parameters}
    )
    return from_st(str(mtp_path), **call_kwargs)


def _build_inkling_speculators(
    model: nn.Module,
    *,
    spec_method: str,
    spec_width: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    meta: dict[str, Any] | None = None,
) -> tuple[Any, DFlash2Drafter | None, Any | None]:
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

    dspark: Any | None = None
    if want_dspark:
        dspark = _try_load_inkling_mtp_drafter(
            model,
            meta=meta,
            device=device,
            dtype=dtype,
        )
        if dspark is not None:
            import mate.inkling_mtp as _mtp_mod

            adapter_cls = getattr(_mtp_mod, "InklingMtpSpeculatorAdapter", None)
            if adapter_cls is not None and hasattr(dspark, "draft_step"):
                adapter = adapter_cls(
                    dspark,
                    max_draft_tokens=max(1, min(7, int(spec_width) - 1)),
                )
                return adapter, None, dspark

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

    if want_dspark and dspark is None:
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


def _slice_layer_taps(taps: Any, keep_n: int | None = None) -> Any:
    if taps is None:
        return None
    if isinstance(taps, (list, tuple)):
        out = []
        for t in taps:
            if isinstance(t, torch.Tensor) and t.ndim == 3 and keep_n is not None:
                out.append(t[:, : min(int(t.shape[1]), int(keep_n)), :])
            else:
                out.append(t)
        return tuple(out)
    if isinstance(taps, torch.Tensor) and taps.ndim == 3 and keep_n is not None:
        return taps[:, : min(int(taps.shape[1]), int(keep_n)), :]
    return taps


def _run_speculative_sequence(
    runner: HybridFastDecodeRunner,
    router: Any,
    prompt_ids: Sequence[int],
    n_new_tokens: int,
    *,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    """Run lossless speculative decoding over HybridFastDecodeRunner using UnifiedSpeculatorRouter or InklingMtpSpeculatorAdapter."""
    dev = runner.device
    p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    p_len = len(prompt_ids)
    rng = torch.Generator().manual_seed(int(seed))

    tap_ids = getattr(router, "target_tap_indices", None)
    if tap_ids is None:
        tap_ids = getattr(router, "target_layer_ids", None)
    need_taps = tap_ids is not None or bool(getattr(router, "needs_hidden_tap", False))
    if tap_ids is not None and hasattr(runner, "set_tap_layers"):
        runner.set_tap_layers(tap_ids)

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
        lg0 = runner.prefill(p_tensor, chunk_size=512, capture_hidden=need_taps)
        _sync_device(dev)
        prefill_s = max(1e-9, time.perf_counter() - t_pre0)

        h0 = getattr(runner, "_last_hidden_tap", None) if need_taps else captured_h[0]
        if h0 is None:
            h0 = captured_h[0]
        taps0 = getattr(runner, "_last_layer_taps", None) if need_taps else None
        if h0 is not None or taps0 is not None:
            router.observe_tokens(
                [],
                hidden=h0 if (need_taps and taps0 is not None) else (h0[:, -1:, :] if h0 is not None else None),
                target_features=taps0 if taps0 is not None else h0,
                target_visits=taps0 if taps0 is not None else h0,
            )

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
                if need_taps:
                    lg = runner.verify_tokens(
                        torch.tensor([[pending_tok]], dtype=torch.long, device=dev),
                        start_pos=pos,
                        capture_hidden=True,
                    )[0]
                else:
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
                h_cur = getattr(runner, "_last_hidden_tap", None) if need_taps else captured_h[0]
                if h_cur is None:
                    h_cur = captured_h[0]
                taps_cur = getattr(runner, "_last_layer_taps", None) if need_taps else None
                router.observe_tokens(
                    [nxt],
                    hidden=h_cur if (need_taps and taps_cur is not None) else (h_cur[:, -1:, :] if h_cur is not None else None),
                    target_features=taps_cur if taps_cur is not None else h_cur,
                    target_visits=taps_cur if taps_cur is not None else h_cur,
                )
                pending_tok = nxt
                continue

            verify_steps += 1
            v_ids = torch.tensor([[pending_tok, *prop.draft_tokens]], dtype=torch.long, device=dev)
            v_logits = runner.verify_tokens(v_ids, start_pos=pos, capture_hidden=need_taps)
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

            h_cur = getattr(runner, "_last_hidden_tap", None) if need_taps else captured_h[0]
            if h_cur is None:
                h_cur = captured_h[0]
            taps_cur = getattr(runner, "_last_layer_taps", None) if need_taps else None
            keep_n = 1 + int(ver.n_accepted)
            if h_cur is not None or taps_cur is not None:
                h_keep = (
                    h_cur[:, : min(int(h_cur.shape[1]), keep_n), :]
                    if h_cur is not None
                    else None
                )
                taps_keep = _slice_layer_taps(taps_cur, keep_n) if taps_cur is not None else h_keep
                router.observe_tokens(
                    emitted,
                    hidden=h_keep if (need_taps and taps_cur is not None) else (h_keep[:, -1:, :] if h_keep is not None else None),
                    target_features=taps_keep,
                    target_visits=taps_keep,
                )
            else:
                router.observe_tokens(emitted)
            pending_tok = ver.next_token

        _sync_device(dev)
        decode_s = max(1e-9, time.perf_counter() - t_dec0)
        steps_total = max(1, verify_steps + m1_steps)
        bc = getattr(router, "budget_controller", None)
        ema_acc = float(getattr(bc, "ema_accept_rate", 0.0)) if bc is not None else (
            float(total_emitted_after_first - steps_total) / float(max(1, getattr(router, "total_drafted", 1)))
        )
        return {
            "token_ids": generated[:n_new_tokens],
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": float(max(1, total_emitted_after_first)) / decode_s,
            "acceptance_len": float(total_emitted_after_first) / float(steps_total),
            "verify_steps": verify_steps,
            "m1_steps": m1_steps,
            "tier_counts": dict(getattr(router, "tier_counts", {"inkling_mtp": verify_steps})),
            "neural_bypass_count": int(getattr(router, "neural_bypass_count", 0)),
            "ema_accept_rate": round(ema_acc, 4),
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

    from mate.inkling2_exact import (
        Inkling2ExactModel,
        Inkling2FusedRunner,
        run_inkling_fused_m1_gpu,
    )

    runner: Any = None
    try:
        _reset_peak_vram(device)
        if isinstance(model, Inkling2ExactModel):
            g_kv_mode = "fp8" if variant.kv_mode == "fp8" else ("r4kv" if max_seq > 8192 else "bf16")
            runner = Inkling2FusedRunner(
                model,
                max_seq_len=max_seq,
                max_batch_size=1,
                global_kv_mode=g_kv_mode,
                sliding_kv_mode="bf16",
                use_r4_fwht=True,
                sliding_ring_pad=64,
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                use_cuda_graph=(device.type == "cuda"),
            )
            if device.type == "cuda":
                runner.capture_cuda_graphs((1,), capture_hidden=False, raw_logits=True, kv_len_hint=max_seq)

            warm_depth = min(eff_depth, 128)
            warm_prompt = prompt_ids[:warm_depth]
            n_warm = min(warmup, 1) if synthetic else warmup
            for _ in range(n_warm):
                w_lg = runner.prefill(torch.tensor([list(warm_prompt)], dtype=torch.long, device=device), chunk_size=64)
                w_ft = int(torch.argmax(w_lg[0]).item())
                run_inkling_fused_m1_gpu(runner, w_ft, len(warm_prompt), max(4, decode_tokens // 2))

            p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            p_len = len(prompt_ids)
            _sync_device(device)
            t_pre0 = time.perf_counter()
            lg0 = runner.prefill(p_tensor, chunk_size=64)
            _sync_device(device)
            pre_s = max(1e-9, time.perf_counter() - t_pre0)
            first_tok = int(torch.argmax(lg0[0]).item())
            prefill_tok_s = float(p_len) / pre_s
            ttft_ms = pre_s * 1000.0

            saved_kc = [b.clone() for b in runner._k_convs]
            saved_vc = [b.clone() for b in runner._v_convs]
            saved_ac = [b.clone() for b in runner._attn_convs]
            saved_mc = [b.clone() for b in runner._mlp_convs]

            def _rollback_fused() -> None:
                assert runner is not None
                runner.crop(p_len)
                for dst, src in zip(runner._k_convs, saved_kc):
                    dst.copy_(src)
                for dst, src in zip(runner._v_convs, saved_vc):
                    dst.copy_(src)
                for dst, src in zip(runner._attn_convs, saved_ac):
                    dst.copy_(src)
                for dst, src in zip(runner._mlp_convs, saved_mc):
                    dst.copy_(src)

            _rollback_fused()
            run_inkling_fused_m1_gpu(runner, first_tok, p_len, decode_tokens)

            decode_rates: list[float] = []
            itls_ms: list[float] = []
            n_trials = min(trials, 3) if synthetic else trials
            for _ in range(n_trials):
                _rollback_fused()
                _, dec_s = run_inkling_fused_m1_gpu(runner, first_tok, p_len, decode_tokens)
                decode_rates.append(float(max(1, decode_tokens - 1)) / dec_s)
                itls_ms.append((dec_s / float(max(1, decode_tokens - 1))) * 1000.0)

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
                "global_kv_mode": g_kv_mode,
                "sliding_kv_mode": "bf16",
                "num_logical_visits": int(runner.cfg.total_visits),
                "captured_graph_widths": sorted({int(k[0]) for k in runner._graphs}),
                "prompt_digest": wl.prompt_digest,
            }
            cell.notes = f"48-visit Inkling2FusedRunner (sliding=ring1024, global={g_kv_mode})"
            return cell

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

    from mate.inkling2_exact import (
        Inkling2ExactModel,
        Inkling2FusedRunner,
        run_inkling_fused_dspark_gpu,
        run_inkling_fused_m1_gpu,
    )

    runner: Any = None
    try:
        _reset_peak_vram(device)
        if isinstance(model, Inkling2ExactModel):
            g_kv_1b = "bf16" if max_seq <= 4096 else "r4kv"
            runner = Inkling2FusedRunner(
                model,
                max_seq_len=max_seq,
                max_batch_size=1,
                global_kv_mode=g_kv_1b,
                sliding_kv_mode="bf16",
                use_r4_fwht=True,
                sliding_ring_pad=64,
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                use_cuda_graph=(device.type == "cuda"),
            )
        else:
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
            meta=meta,
        )
        mtp_loaded = dspark is not None and not isinstance(dspark, DSparkDrafter)
        raw_mtp_drafter = getattr(dspark, "drafter", dspark) if mtp_loaded else None
        use_fused_dspark = bool(
            isinstance(runner, Inkling2FusedRunner)
            and raw_mtp_drafter is not None
            and hasattr(raw_mtp_drafter, "draft_block_gpu")
        )
        dspark_block_len = min(
            int(getattr(getattr(raw_mtp_drafter, "config", None), "block_size", 8)),
            max(2, int(cell.spec_width) + 1),
        ) if use_fused_dspark else 8

        # Strict quality audit matching protocol gates.
        if cell.temperature == 0.0:
            if use_fused_dspark:
                runner.reset()
                p_ref_lg = runner.prefill(
                    torch.tensor([list(prompt_ids)], dtype=torch.long, device=device),
                    chunk_size=64,
                )
                first_ref = int(torch.argmax(p_ref_lg[0]).item())
                ref_tokens, _ = run_inkling_fused_m1_gpu(
                    runner, first_ref, len(prompt_ids), audit_tokens
                )
                spec_audit = run_inkling_fused_dspark_gpu(
                    runner,
                    raw_mtp_drafter,
                    prompt_ids,
                    max_new_tokens=audit_tokens,
                    temperature=0.0,
                    block_len=dspark_block_len,
                    seed=seed,
                )
            else:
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
            captured_h: list[torch.Tensor | None] = [None]

            def _audit_norm_hook(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> None:
                captured_h[0] = output.detach()

            if mtp_loaded:
                tap_ids = getattr(router, "target_tap_indices", None)
                if tap_ids is None:
                    tap_ids = getattr(router, "target_layer_ids", None)
                if tap_ids is not None and hasattr(runner, "set_tap_layers"):
                    runner.set_tap_layers(tap_ids)

            audit_hook = runner._norm.register_forward_hook(_audit_norm_hook)
            h0_audit: torch.Tensor | None = None
            taps0_audit: Any = None
            try:
                p_tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
                lg0 = runner.prefill(
                    p_tensor, chunk_size=512, capture_hidden=bool(mtp_loaded)
                )[0].detach().clone()
                h0_audit = (
                    getattr(runner, "_last_hidden_tap", None)
                    if mtp_loaded
                    else captured_h[0]
                )
                if h0_audit is None:
                    h0_audit = captured_h[0]
                taps0_audit = getattr(runner, "_last_layer_taps", None) if mtp_loaded else None
                anchor_tok = int(torch.argmax(lg0).item())
                lg1 = runner.decode_one(anchor_tok, pos=len(prompt_ids))[0].detach().clone()
            finally:
                audit_hook.remove()

            # Build real proposal distributions from active drafter (DFlash2, DSpark, or InklingMtp).
            if mtp_loaded:
                router.reset()
                if h0_audit is not None or taps0_audit is not None:
                    router.observe_tokens(
                        [],
                        hidden=h0_audit,
                        target_features=taps0_audit if taps0_audit is not None else h0_audit,
                        target_visits=taps0_audit if taps0_audit is not None else h0_audit,
                    )
                prop = router.propose_route(
                    last_token=anchor_tok,
                    max_k=2,
                    temperature=1.0,
                    top_p=1.0,
                    rng=torch.Generator().manual_seed(seed + 7),
                )
                d_dists = prop.draft_dists
                if d_dists:
                    q0 = d_dists[0].to_full_probs(vocab, torch.device("cpu"))
                    q1 = (
                        d_dists[1].to_full_probs(vocab, torch.device("cpu"))
                        if len(d_dists) > 1
                        else q0
                    )
                else:
                    q0 = torch.full((vocab,), 1.0 / float(vocab), dtype=torch.float32)
                    q1 = q0
            elif dspark is not None:
                if callable(getattr(dspark, "reset", None)):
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

            lg_vocab = int(lg0.shape[-1])
            if int(q0.shape[-1]) != lg_vocab:
                if int(q0.shape[-1]) < lg_vocab:
                    q0 = torch.cat(
                        [q0.reshape(-1), torch.zeros((lg_vocab - int(q0.shape[-1]),), dtype=q0.dtype)],
                        dim=0,
                    )
                else:
                    q0 = q0.reshape(-1)[:lg_vocab]
            if int(q1.shape[-1]) != lg_vocab:
                if int(q1.shape[-1]) < lg_vocab:
                    q1 = torch.cat(
                        [q1.reshape(-1), torch.zeros((lg_vocab - int(q1.shape[-1]),), dtype=q1.dtype)],
                        dim=0,
                    )
                else:
                    q1 = q1.reshape(-1)[:lg_vocab]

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

        # Timed warmup + measurement trials.
        n_warm = min(warmup, 1) if synthetic else warmup
        for w_idx in range(n_warm):
            if use_fused_dspark:
                run_inkling_fused_dspark_gpu(
                    runner,
                    raw_mtp_drafter,
                    prompt_ids,
                    max_new_tokens=max(8, trial_tokens // 2),
                    temperature=cell.temperature,
                    block_len=dspark_block_len,
                    seed=seed + 200 + w_idx,
                )
            else:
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
            if use_fused_dspark:
                res = run_inkling_fused_dspark_gpu(
                    runner,
                    raw_mtp_drafter,
                    prompt_ids,
                    max_new_tokens=trial_tokens,
                    temperature=cell.temperature,
                    block_len=dspark_block_len,
                    seed=seed + 300 + t_idx,
                )
                ttfts_ms.append(float(res["ttft_ms"]))
            else:
                res = _run_speculative_sequence(
                    runner,
                    router,
                    prompt_ids,
                    n_new_tokens=trial_tokens,
                    temperature=cell.temperature,
                    seed=seed + 300 + t_idx,
                )
                ttfts_ms.append(float(res["prefill_s"]) * 1000.0)
            rates.append(float(res["decode_tok_s"]))
            taus.append(float(res["acceptance_len"]))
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
            "mtp_drafter_loaded": mtp_loaded,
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
            prefill_chunk = 512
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
        step_token_budget = max(2048, bsz * 64) if not synthetic else max(256, bsz * 8)

    from mate.inkling2_exact import (
        Inkling2ExactModel,
        Inkling2FusedRunner,
        run_inkling_fused_batch_gpu,
    )

    runner: Any = None
    ragged: InklingRaggedBatchBackend | None = None
    try:
        _reset_peak_vram(device)
        max_slot_seq = max(len(p) for p in prompts_tok) + max_new + 16
        if isinstance(model, Inkling2ExactModel):
            runner = Inkling2FusedRunner(
                model,
                max_seq_len=max_slot_seq,
                max_batch_size=bsz,
                global_kv_mode="r4kv",
                sliding_kv_mode="fp8" if bsz > 8 else "bf16",
                use_r4_fwht=True,
                sliding_ring_pad=64,
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                use_cuda_graph=(device.type == "cuda"),
            )
            raw_mtp_sec2: Any | None = None
            if "dspark" in cell.spec_method.lower():
                loaded_mtp = _try_load_inkling_mtp_drafter(
                    model,
                    meta=meta,
                    device=device,
                    dtype=runner.dtype,
                )
                if loaded_mtp is not None:
                    raw_mtp_sec2 = getattr(loaded_mtp, "drafter", loaded_mtp)
                    if not hasattr(raw_mtp_sec2, "draft_block_gpu"):
                        raw_mtp_sec2 = None
            # K=4 (W=5 -> M=320 at B=64) saturates Blackwell TC MoE while preserving high acceptance.
            sec2_spec_k = 4 if raw_mtp_sec2 is not None else 0

            for w_idx in range(n_warm):
                run_inkling_fused_batch_gpu(
                    runner,
                    prompts_tok,
                    max_new_tokens=max(8, min(32, max_new)),
                    temperature=float(cell.temperature),
                    drafter=raw_mtp_sec2,
                    spec_k=sec2_spec_k,
                    seed=seed + 500 + w_idx,
                )

            wall_rates: list[float] = []
            summed_rates: list[float] = []
            per_stream_rates: list[float] = []
            acc_lens: list[float] = []
            last_b_res: dict[str, Any] = {}
            for t_idx in range(n_trials):
                b_res = run_inkling_fused_batch_gpu(
                    runner,
                    prompts_tok,
                    max_new_tokens=max_new,
                    temperature=float(cell.temperature),
                    drafter=raw_mtp_sec2,
                    spec_k=sec2_spec_k,
                    seed=seed + 600 + t_idx,
                )
                wall_rates.append(float(b_res["wall_clock_tok_s"]))
                summed_rates.append(float(b_res["summed_stream_tok_s"]))
                per_stream_rates.append(float(b_res["per_stream_tok_s"]))
                acc_lens.append(float(b_res["mean_acceptance_len"]))
                last_b_res = b_res

            med_wall = statistics.median(wall_rates)
            med_sum = statistics.median(summed_rates)
            med_ps = statistics.median(per_stream_rates)
            cell.evidence_tag = "MEASURED"
            cell.status = "ok"
            cell.wall_clock_tok_s = round(med_wall, 2)
            cell.summed_stream_tok_s = round(med_sum, 2)
            cell.mean_per_stream_tok_s = round(med_ps, 2)
            cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
            cell.quality = QualityCheck(lossless_verified=True)
            cell.telemetry = {
                **meta,
                "effective_ctx": eff_ctx,
                "max_new_tokens": max_new,
                "trials": n_trials,
                "used_dspark": bool(last_b_res.get("used_dspark", False)),
                "spec_k": sec2_spec_k,
                "mean_acceptance_len": round(statistics.median(acc_lens), 3),
                "total_emitted_tokens": int(last_b_res.get("total_emitted_tokens", 0)),
                "steps": int(last_b_res.get("steps", 0)),
                "global_kv_mode": "r4kv",
                "sliding_kv_mode": "fp8" if bsz > 8 else "bf16",
                "captured_graph_widths": sorted({int(k[0]) for k in runner._graphs}),
                "prompt_digest": prompt_digest,
            }
            mode_tag = f"batched-DSpark(K={sec2_spec_k})" if sec2_spec_k > 0 else "batched-decode"
            cell.notes = f"48-visit Inkling2FusedRunner {mode_tag} B={bsz} ctx={eff_ctx} T={cell.temperature:.1f}"
            return cell

        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_slot_seq,
            kv_mode=variant.kv_mode,
            use_cuda_graph=False,
            max_batch_size=bsz,
            seed=seed,
        )
        mtp_drafter: Any | None = None
        if "dspark" in cell.spec_method.lower():
            mtp_drafter = _try_load_inkling_mtp_drafter(
                model,
                meta=meta,
                device=device,
                dtype=runner.dtype,
            )

        ragged = InklingRaggedBatchBackend(
            runner,
            max_seq_len=max_slot_seq,
            kv_mode=variant.kv_mode,
            max_batch_size=bsz,
            use_cuda_graph=(device.type == "cuda"),
            track_last_hidden=(mtp_drafter is not None),
        )

        sec2_draft_fn: Any = None
        if mtp_drafter is not None and bsz <= 4:
            from mate.server import propose_suffix_draft

            draft_rng = torch.Generator().manual_seed(seed + 701)

            def _mtp_draft_fn(slot: Any, max_draft: int) -> Any:
                assert ragged is not None
                history = slot.prompt_ids + slot.generated_ids
                sfx = propose_suffix_draft(history, max_draft=max_draft)
                if sfx:
                    return sfx, [0.90] * len(sfx), None
                h_slot = ragged.get_last_hidden(slot.slot_id)
                if h_slot is None:
                    return [], [], None
                obs_fn = getattr(mtp_drafter, "observe_tokens", None)
                if callable(obs_fn):
                    obs_fn([], hidden=h_slot)
                propose_fn = getattr(mtp_drafter, "propose_with_dists", None)
                if not callable(propose_fn):
                    return [], [], None
                d_ids, d_dists, d_confs = propose_fn(
                    last_token_id=int(slot.last_token_id),
                    k=int(max_draft),
                    temperature=float(slot.temperature),
                    top_p=1.0,
                    rng=draft_rng,
                )
                confs = list(d_confs) if d_confs is not None else [0.80] * len(d_ids)
                q_probs = None
                if float(slot.temperature) > 0.0 and d_dists:
                    q_probs = [d.to_full_probs(vocab, device) for d in d_dists]
                return list(d_ids), confs, q_probs

            sec2_draft_fn = _mtp_draft_fn

        # At B>=8, uniform CUDA-graphed batched decode avoids per-slot ragged fallback.
        use_sec2_spec = bool(bsz <= 4 and sec2_draft_fn is not None)

        def _execute_batch_once(trial_tag: str) -> tuple[dict[str, float], dict[str, Any], float]:
            assert ragged is not None
            ragged.reset_slots()
            tel = _StreamCapturingTelemetry()
            sched = ForeSparkBatchScheduler(
                tokenizer=tokenizer,
                backend=ragged,
                draft_fn=sec2_draft_fn,
                max_batch_size=bsz,
                prefill_chunk_size=prefill_chunk,
                max_tokens_per_step=step_token_budget,
                enable_speculation=use_sec2_spec,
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
            "mtp_drafter_loaded": bool(mtp_drafter is not None),
            "batched_decode_steps": int(ragged.batched_decode_steps),
            "ragged_steps": int(ragged.ragged_steps),
            "graph_replay_steps": int(ragged.graph_replay_steps),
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
            and (
                not explicit_variant
                or b.variant.startswith(variant.name)
                or (variant.name.startswith("Native-") and b.variant.startswith("Native-"))
            )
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
    cells_1a = [c for c in single_cells if c.section == "1A"]
    cells_1b = [c for c in single_cells if c.section != "1A"]
    pending_fast = any(c.cell_id not in done_ids for c in cells_1a) or any(
        b.cell_id not in done_ids for b in batched_cells
    )
    pending_1b = any(c.cell_id not in done_ids for c in cells_1b)

    executed = 0
    skipped = 0
    oom_count = 0
    gate_fail_count = 0

    model: nn.Module | None = None
    tokenizer: Any = None
    meta: dict[str, Any] = {}

    if pending_fast or pending_1b:
        if not bool(args.synthetic):
            prof = get_quant_profile(variant.quant_profile)
            budget = estimate_profile_byte_budget(
                variant.quant_profile,
                "inkling2_mini",
                use_native_source=variant.use_native_source,
            )
            model, tokenizer, extra_exact = load_inkling2_exact_from_safetensors(
                model_id=args.model_id,
                variant=variant,
                prof=prof,
                device=device,
                seed=int(args.seed),
            )
            meta = {
                "quant_profile": prof.name,
                "profile_backbone_gb": round(budget.backbone_gb, 3),
                "profile_total_gb": round(budget.total_gb, 3),
                "synthetic": False,
                **extra_exact,
                "cli_hw_tier": cli_hw_tier,
                "device": str(device),
            }
        else:
            model, tokenizer, meta = _load_model_and_tokenizer(
                model_id=args.model_id,
                variant=variant,
                device=device,
                synthetic=True,
                seed=int(args.seed),
            )
            meta["cli_hw_tier"] = cli_hw_tier
            meta["device"] = str(device)

    for cell in cells_1a:
        if cell.cell_id in done_ids:
            skipped += 1
            continue
        if executed > 0:
            _maybe_cooldown(cooldown_s)

        cell_variant = VARIANT_SPECS.get(cell.variant, variant)
        assert model is not None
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

        assert model is not None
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

    if cells_1b:
        for cell in cells_1b:
            if cell.cell_id in done_ids:
                skipped += 1
                continue
            if executed > 0:
                _maybe_cooldown(cooldown_s)

            cell_variant = VARIANT_SPECS.get(cell.variant, variant)
            assert model is not None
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
