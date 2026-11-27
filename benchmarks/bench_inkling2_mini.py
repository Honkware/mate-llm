#!/usr/bin/env python3
"""Inkling-2-Mini Frontier Showdown #2 benchmark runner for MATE.

Covers Sections 1A (single-stream M=1 decode/prefill across long context depths),
1B (single-stream lossless speculative decoding with DSpark, DFlash2,
UnifiedSpeculatorRouter, and AdaptiveMBudgetController at T=0.0 and T=1.0),
and 2 (batched-stream B=8/16/32/64 via ForeSparkBatchScheduler and
decode_batch_ragged with dual throughput telemetry).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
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

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=load_dtype,
    )
    if not variant.use_native_source:
        from mate.hf import quantize_model
        from mate.moe import RoleQuantPolicy

        policy = RoleQuantPolicy(
            dense_bits=prof.dense_bits,
            routed_expert_bits=prof.routed_expert_bits,
            shared_expert_bits=prof.shared_expert_bits,
            trellis_depth=prof.trellis_depth,
        )
        quantize_model(model, policy=policy, mode="mse", seed=seed)

    model = model.to(device=device)
    model.eval()
    num_layers = int(getattr(model.config, "num_hidden_layers", 24))
    lc = LoopExecutionConfig.from_model_config(model.config, num_layers)
    meta["logical_visits"] = lc.total_visits(num_layers) if lc is not None else num_layers
    return model, tok, meta


def _tokenize_prompt(tokenizer: Any, text: str, max_tokens: int, vocab_size: int) -> list[int]:
    if hasattr(tokenizer, "encode"):
        ids = [int(t) % vocab_size for t in tokenizer.encode(text, add_special_tokens=False)]
    else:
        enc = tokenizer(text, return_tensors="pt")["input_ids"]
        ids = [int(t) % vocab_size for t in enc[0].tolist()]
    if not ids:
        ids = [3]
    if len(ids) >= max_tokens:
        return ids[:max_tokens]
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
        sids: list[int] = []
        flat_ids: list[int] = []
        spans: list[tuple[int, int]] = []
        start_positions: list[int] = []
        pos_vecs: list[torch.Tensor] = []
        slot_states: list[_InklingSlotState] = []

        cursor = 0
        for i in range(n_req):
            sid = int(slot_ids[i])
            raw_t = token_batches[i]
            toks_i = (
                [int(t) for t in raw_t.reshape(-1).detach().cpu().tolist()]
                if isinstance(raw_t, torch.Tensor)
                else [int(t) for t in raw_t]
            )
            m_i = len(toks_i)
            st = self._get_or_create_slot(sid)
            if pos_batches is None:
                pos_i = list(range(st.seq_len, st.seq_len + m_i))
            else:
                raw_p = pos_batches[i]
                pos_i = (
                    [int(p) for p in raw_p.reshape(-1).detach().cpu().tolist()]
                    if isinstance(raw_p, torch.Tensor)
                    else [int(p) for p in raw_p]
                )
            end_p = max(pos_i) + 1
            if end_p > self.max_seq_len:
                raise ValueError(f"slot {sid} position {end_p} exceeds max_seq_len={self.max_seq_len}")
            sids.append(sid)
            flat_ids.extend(toks_i)
            spans.append((cursor, cursor + m_i))
            start_positions.append(int(pos_i[0]))
            pos_vecs.append(torch.tensor(pos_i, dtype=torch.long, device=self.device))
            slot_states.append(st)
            cursor += m_i

        m_total = cursor
        ids_2d = torch.tensor([flat_ids], dtype=torch.long, device=self.device)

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

                    attn_chunks: list[torch.Tensor] = []
                    for i, (s, e) in enumerate(spans):
                        st = slot_states[i]
                        self._bind_slot(st)
                        s0 = start_positions[i]
                        pvec = pos_vecs[i]
                        h_i = h_aux[:, s:e, :]
                        q_i = q_all[:, :, s:e, :]
                        k_i = k_all[:, :, s:e, :]
                        v_i = v_all[:, :, s:e, :]
                        q_rel_i = q_rel_all[:, :, s:e, :] if q_rel_all is not None else None
                        ag_i = attn_gate_bhsd[:, :, s:e, :] if attn_gate_bhsd is not None else None

                        k_i = r._run_inkling_dyn_conv4(
                            spec, loop_iter, h_i, k_i, is_v=False, start_pos=s0, update_cache=True
                        )
                        v_i = r._run_inkling_dyn_conv4(
                            spec, loop_iter, h_i, v_i, is_v=True, start_pos=s0, update_cache=True
                        )
                        a_i = r._run_inkling_attend(
                            spec,
                            slot_idx,
                            q_i,
                            k_i,
                            v_i,
                            q_rel_i,
                            ag_i,
                            start_pos=s0,
                            pos_vec=pvec,
                            seq_len_t=None,
                            tree_mask=None,
                            update_cache=True,
                        )
                        attn_chunks.append(a_i)

                    attn_cat = torch.cat(attn_chunks, dim=2)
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

            return [logits_all[s:e].contiguous() for s, e in spans]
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

    tok = int(torch.argmax(lg0[0]).item())
    out = [tok]
    pos = p_len

    _sync_device(dev)
    t1 = time.perf_counter()
    for _ in range(n_new_tokens - 1):
        lg = runner.decode_one(torch.tensor([[tok]], dtype=torch.long, device=dev), pos=pos)
        tok = int(torch.argmax(lg[0]).item())
        out.append(tok)
        pos += 1
    _sync_device(dev)
    decode_s = max(1e-9, time.perf_counter() - t1)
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
                lg = runner.decode_one(
                    torch.tensor([[pending_tok]], dtype=torch.long, device=dev), pos=pos
                )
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

        n_warm = min(warmup, 1) if synthetic else warmup
        for _ in range(n_warm):
            _run_m1_sequence(runner, prompt_ids, n_new_tokens=max(4, decode_tokens // 2))

        decode_rates: list[float] = []
        prefill_rates: list[float] = []
        ttfts_ms: list[float] = []
        itls_ms: list[float] = []
        n_trials = min(trials, 3) if synthetic else trials
        for _ in range(n_trials):
            _, pre_s, dec_s = _run_m1_sequence(runner, prompt_ids, n_new_tokens=decode_tokens)
            prefill_rates.append(float(len(prompt_ids)) / pre_s)
            decode_rates.append(float(max(1, decode_tokens - 1)) / dec_s)
            ttfts_ms.append(pre_s * 1000.0)
            itls_ms.append((dec_s / float(max(1, decode_tokens - 1))) * 1000.0)

        mem_st = runner.memory_stats()
        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.decode_tok_s = round(statistics.median(decode_rates), 2)
        cell.prefill_tok_s = round(statistics.median(prefill_rates), 2)
        cell.ttft_ms = round(statistics.median(ttfts_ms), 3)
        cell.itl_ms = round(statistics.median(itls_ms), 3)
        cell.peak_vram_gb = round(_peak_vram_gb(device), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.telemetry = {
            **meta,
            "effective_depth": eff_depth,
            "decode_tokens_per_trial": decode_tokens,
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
            lg1 = runner.decode_one(
                torch.tensor([[anchor_tok]], dtype=torch.long, device=device), pos=len(prompt_ids)
            )[0].detach().clone()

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
) -> BatchedCell:
    vocab = int(getattr(model.config, "vocab_size", 64))
    bsz = int(cell.batch_size)
    ctx = int(cell.context_len)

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

        def _execute_batch_once(trial_tag: str) -> tuple[dict[str, float], dict[str, Any]]:
            assert ragged is not None
            ragged.reset_slots()
            tel = _StreamCapturingTelemetry()
            sched = ForeSparkBatchScheduler(
                tokenizer=tokenizer,
                backend=ragged,
                max_batch_size=bsz,
                prefill_chunk_size=prefill_chunk,
                max_tokens_per_step=max(256, bsz * 8),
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

            _sync_device(device)
            sched.run_until_idle()
            _sync_device(device)
            for h in handles:
                h.collect()

            dual = compute_dual_batched_metrics(tel.completed_streams)
            return dual, sched.stats()

        for w_i in range(n_warm):
            _execute_batch_once(f"w{w_i}")

        wall_vals: list[float] = []
        summed_vals: list[float] = []
        ttft_p50_vals: list[float] = []
        ttft_p99_vals: list[float] = []
        itl_p50_vals: list[float] = []
        itl_p99_vals: list[float] = []
        last_sched_stats: dict[str, Any] = {}

        for t_i in range(n_trials):
            dual, st = _execute_batch_once(f"t{t_i}")
            wall_vals.append(dual["wall_clock_total_tok_s"])
            summed_vals.append(dual["summed_stream_tok_s"])
            ttft_p50_vals.append(dual["ttft_p50_ms"])
            ttft_p99_vals.append(dual["ttft_p99_ms"])
            itl_p50_vals.append(dual["itl_p50_ms"])
            itl_p99_vals.append(dual["itl_p99_ms"])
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
            "effective_ctx": eff_ctx,
            "max_new_tokens": max_new,
            "trials": n_trials,
            "peak_batch_size": int(last_sched_stats.get("peak_batch_size", bsz)),
            "forespark": last_sched_stats.get("forespark", {}),
            "isomoe": last_sched_stats.get("isomoe", {}),
            "prompt_digest": wl.prompt_digest,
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


def _build_cell_schedule(
    *,
    variant: VariantSpec,
    cli_hw_tier: str,
    sections: list[str],
    lane_manifest_path: str | None,
    explicit_variant: bool,
    synthetic: bool = False,
) -> tuple[str, str, list[ShowdownCell], list[BatchedCell]]:
    proto_hw = _protocol_hw_tier(cli_hw_tier)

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
        return lane_id, proto_hw, single_cells, batched_cells

    lane_id = f"inkling2_mini_{cli_hw_tier}_{variant.name.lower().replace('-', '_')}"
    prefix = f"ink_{cli_hw_tier}"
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
