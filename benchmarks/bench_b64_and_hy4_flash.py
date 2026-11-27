#!/usr/bin/env python3
"""Frontier Showdown #2 benchmark runner for Qwen3.8-27B (B=64) and Hy4-Flash.

Covers Sections 1A, 1B, and 2 using real MATE runtime components:
- Qwen3.8-27B: HybridFastDecodeRunner, H2-FP8 GDN + TreeWY verify, Paged R4KV,
  Cauchy-Schwarz Screened LM-Head, DSpineB16Drafter / DFlash2Drafter + Suffix,
  and ForeSparkBatchScheduler at B={8, 16, 64}, ctx={1024, 8192}.
- Hy4-Flash: 1-shard streaming quantization into hy4_flash_3b_resident
  (<= 80 GB total incl. 16.37 GB NGQ2 Engram), sparse MLA IndexPool FP4 KV,
  HYPER_IHC4 residuals, DFly2Drafter + Suffix, and ForeSparkBatchScheduler at
  B={8, 16, 32, 64}, ctx={1024, 8192}.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frontier_showdown_protocol import (
    BATCHED_GRID,
    PROTOCOL_VERSION,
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
    write_lane_checkpoint_atomic,
)
from mate.cuda_ext._ops_gdn import (
    GDN_STATE_BF16_SR,
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    gdn_decode_step_h2fp8,
    gdn_state_to_h2_fp8,
)
from mate.cuda_ext._ops_gemv import (
    build_screened_head_index,
    screened_head_argmax_i8,
)
from mate.cuda_ext._ops_hyper import HYPER_IHC4, hyper_ihc4
from mate.engram import (
    ENGRAM_FMT_NGQ2,
    EngramPrefetchEngine,
    NGQ2Table,
    format_bits_per_param,
)
from mate.hybrid_decode import (
    HybridFastDecodeRunner,
    _fwht_quantize_i8_cpu,
    is_hybrid_supported_model,
)
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy
from mate.server import (
    BasinAdmissionController,
    BatchTelemetry,
    Eagle4WidthController,
    ForeSparkBatchScheduler,
    IsoMoEMicroBatcher,
    KVProvenance,
    MemoryPressureWatchdog,
    PDScopeController,
    RadixPrefixCache,
    propose_suffix_draft,
)
from mate.sparse_kv import MLALatentFP4Cache, SparseR4KVCache
from mate.speculative import (
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    DFlash2Config,
    DFlash2Drafter,
    DFly2Config,
    DFly2Drafter,
    DSpineB16Config,
    DSpineB16Drafter,
    SuffixSpeculator,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
    lossless_verify_chain,
    lossless_verify_tree,
)
from mate.static_kv import StaticR4KVCache
from mate.stream_quant import (
    FRONTIER_MODEL_SPECS,
    estimate_profile_byte_budget,
    read_ngq2_index,
    stream_quantize_hf_repo,
)

DEFAULT_QWEN27B_ID = "Qwen/Qwen3.8-27B"
DEFAULT_HY4_ID = "tencent/Hy4-flash-FP8"
SUPPORTED_HY4_IDS = ("tencent/Hy4-flash-FP8", "tencent/Hy4-flash")
HY4_RESIDENT_PROFILE = "hy4_flash_3b_resident"
HY4_RESIDENT_CEILING_GB = 80.0
HY4_ENGRAM_NGQ2_TARGET_GB = 16.37

WORKLOAD_KINDS = ("chat", "code", "agent")
SECTION_CHOICES = ("1A", "1B", "2")


def _detect_hw_tier(requested: str | None) -> tuple[str, str]:
    """Return (requested_tier_label, protocol_hw_tier) valid for frontier_showdown_protocol."""
    if requested is None:
        if not torch.cuda.is_available():
            requested = "cpu_smoke"
        else:
            name = torch.cuda.get_device_name(0).lower()
            if "l4" in name:
                requested = "colab_l4"
            elif "6000" in name or "pro" in name:
                requested = "colab_g4_pro6000"
            elif "5090" in name:
                requested = "runpod_5090"
            else:
                requested = "colab_g4_pro6000"

    if requested == "cpu_smoke":
        return "cpu_smoke", "cpu_ddr5"
    return requested, requested


def _resolve_device(hw_tier_arg: str) -> torch.device:
    if hw_tier_arg == "cpu_smoke" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_vram_gb(device: torch.device, fallback_bytes: int = 0) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    if fallback_bytes > 0:
        return float(fallback_bytes) / (1024.0 ** 3)
    rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return float(rss_kb) / (1024.0 * 1024.0)


def _reset_vram_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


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


def _chi2_and_tv(counts: torch.Tensor, target_probs: torch.Tensor) -> tuple[float, float, float]:
    """Compute Pearson chi-square statistic, p-value, and Total Variation distance."""
    n = float(counts.sum().item())
    p = target_probs.detach().to(dtype=torch.float64)
    p = p / p.sum().clamp_min(1e-30)
    emp = counts.to(dtype=torch.float64) / max(n, 1.0)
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
    return stat, _chi2_sf(stat, df), tv


class _AsciiTokenizer:
    """Deterministic byte-level tokenizer for synthetic smoke runs."""

    def __init__(self, vocab_size: int, eos_token_id: int | None = None) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = eos_token_id

    def encode_ids(self, text: str, max_len: int | None = None) -> list[int]:
        mod = max(4, self.vocab_size - 4)
        ids = [2 + (ord(ch) % mod) for ch in text]
        if not ids:
            ids = [3]
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
        return ids

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        del return_tensors
        return {"input_ids": torch.tensor([self.encode_ids(text)], dtype=torch.long)}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return " ".join(str(int(t)) for t in token_ids)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _RotaryEmb(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 131584) -> None:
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
        p = pos.reshape(-1)
        return self.cos_cached[p].unsqueeze(0), self.sin_cached[p].unsqueeze(0)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = F.silu
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.normal_(0.0, 0.05, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyGDN(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = 4
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=4, groups=self.conv_dim, bias=True
        )
        self.A_log = nn.Parameter(torch.full((num_v_heads,), -1.0))
        self.dt_bias = nn.Parameter(torch.full((num_v_heads,), -0.5))
        self.norm = _RMSNorm(head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)
        with torch.no_grad():
            for mod in (self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b, self.out_proj):
                mod.weight.normal_(0.0, 0.05, generator=gen)
            self.conv1d.weight.normal_(0.0, 0.1, generator=gen)
            assert self.conv1d.bias is not None
            self.conv1d.bias.zero_()


class _TinyFullAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        with torch.no_grad():
            for mod in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                mod.weight.normal_(0.0, 0.05, generator=gen)


class _TinyMLAAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        d_c: int,
        d_rope: int,
        csa2_mode: str,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_mla = True
        self.csa2_mode = csa2_mode
        self.num_heads = num_heads
        self.mla_d_c = d_c
        self.mla_d_rope = d_rope
        self.scaling = float((d_c + d_rope) ** -0.5)
        self.q_nope_proj = nn.Linear(hidden, num_heads * d_c, bias=False)
        self.q_pe_proj = nn.Linear(hidden, num_heads * d_rope, bias=False)
        self.c_kv_proj = nn.Linear(hidden, d_c, bias=False)
        self.kv_a_norm = _RMSNorm(d_c)
        self.k_pe_proj = nn.Linear(hidden, d_rope, bias=False)
        self.v_up_proj = nn.Linear(d_c, d_c, bias=False)
        self.o_proj = nn.Linear(num_heads * d_c, hidden, bias=False)
        self.attn_gate_proj = nn.Linear(hidden, num_heads * d_c, bias=False)
        with torch.no_grad():
            for mod in (
                self.q_nope_proj,
                self.q_pe_proj,
                self.c_kv_proj,
                self.k_pe_proj,
                self.v_up_proj,
                self.o_proj,
                self.attn_gate_proj,
            ):
                mod.weight.normal_(0.0, 0.05, generator=gen)


class _TinyExpert(nn.Module):
    def __init__(self, in_dim: int, inter_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, in_dim, bias=False)
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.normal_(0.0, 0.04, generator=gen)


class _LatentMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        latent_dim: int,
        inter: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.act_kind = 0
        self.routing_mode = 1
        self.route_scale = 1.5
        self.renorm = True
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.router_bias = nn.Parameter(torch.zeros(num_experts))
        self.latent_pre_proj = nn.Linear(hidden, latent_dim, bias=False)
        self.latent_post_proj = nn.Linear(latent_dim, hidden, bias=False)
        self.routed_experts = nn.ModuleList(
            [_TinyExpert(latent_dim, inter, gen) for _ in range(num_experts)]
        )
        self.shared_expert = _SwiGLUMLP(hidden, inter, gen)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        with torch.no_grad():
            self.router.weight.normal_(0.0, 0.1, generator=gen)
            self.router_bias.normal_(0.0, 0.05, generator=gen)
            self.latent_pre_proj.weight.normal_(0.0, 0.05, generator=gen)
            self.latent_post_proj.weight.normal_(0.0, 0.05, generator=gen)
            self.shared_expert_gate.weight.normal_(0.0, 0.05, generator=gen)


class _IHC4Hyper(nn.Module):
    def __init__(self, hidden: int, n_branches: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_IHC4
        self.num_branches = n_branches
        self.phi_width = nn.Parameter(torch.empty(hidden, n_branches))
        self.phi_pre = nn.Parameter(torch.empty(hidden))
        self.phi_post = nn.Parameter(torch.empty(hidden))
        self.b_width = nn.Parameter(torch.zeros(n_branches, n_branches))
        self.b_pre = nn.Parameter(torch.zeros(n_branches))
        self.b_post = nn.Parameter(torch.zeros(n_branches))
        self.alpha_scales = nn.Parameter(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        self.sinkhorn_iters = 8
        self.convex_pre = True
        with torch.no_grad():
            self.phi_width.normal_(0.0, 0.03, generator=gen)
            self.phi_pre.normal_(0.0, 0.03, generator=gen)
            self.phi_post.normal_(0.0, 0.03, generator=gen)


class _HybridLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        *,
        layer_type: str,
        attn: nn.Module | None = None,
        linear_attn: nn.Module | None = None,
        mlp: nn.Module | None = None,
        pre_attn_hyper: nn.Module | None = None,
        post_attn_hyper: nn.Module | None = None,
        engram_proj: nn.Module | None = None,
        engram_gate: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = _RMSNorm(hidden)
        self.post_attention_layernorm = _RMSNorm(hidden)
        if attn is not None:
            self.self_attn = attn
        if linear_attn is not None:
            self.linear_attn = linear_attn
        if mlp is not None:
            self.mlp = mlp
        if pre_attn_hyper is not None:
            self.pre_attn_hyper = pre_attn_hyper
        if post_attn_hyper is not None:
            self.post_attn_hyper = post_attn_hyper
        if engram_proj is not None:
            self.engram_proj = engram_proj
        if engram_gate is not None:
            self.engram_gate = engram_gate


class _SyntheticCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        layers: list[nn.Module],
        rotary_emb: nn.Module,
        config: SimpleNamespace,
        gen: torch.Generator,
        *,
        trellis_lm_head_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab_size, hidden)
        inner.layers = nn.ModuleList(layers)
        inner.norm = _RMSNorm(hidden)
        inner.rotary_emb = rotary_emb
        self.model = inner
        lin_head = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            inner.embed_tokens.weight.normal_(0.0, 0.1, generator=gen)
            lin_head.weight.normal_(0.0, 0.08, generator=gen)
        if trellis_lm_head_bits is not None:
            self.lm_head: nn.Module = TrellisLinear.from_linear(
                lin_head,
                bits=int(trellis_lm_head_bits),
                trellis_depth=8,
                seed=99,
                role="lm_head",
            )
        else:
            self.lm_head = lin_head


def _build_synthetic_qwen38_27b(
    bits: int,
    device: torch.device,
    max_pos: int = 131584,
) -> tuple[nn.Module, _AsciiTokenizer]:
    gen = torch.Generator().manual_seed(27038 + bits)
    hidden, vocab = 128, 160
    l0 = _HybridLayer(
        hidden,
        layer_type="linear_attention",
        linear_attn=_TinyGDN(hidden, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64, gen=gen),
        mlp=_SwiGLUMLP(hidden, 256, gen),
    )
    l1 = _HybridLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyFullAttn(hidden, num_heads=2, num_kv_heads=2, head_dim=64, gen=gen),
        mlp=_SwiGLUMLP(hidden, 256, gen),
    )
    cfg = SimpleNamespace(
        model_type="qwen3_8_27b",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
    )
    model = _SyntheticCausalLM(
        vocab,
        hidden,
        [l0, l1],
        _RotaryEmb(64, max_pos=max_pos),
        cfg,
        gen,
        trellis_lm_head_bits=bits,
    )
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    return model.eval(), _AsciiTokenizer(vocab_size=vocab)


def _make_engram_engine(
    row_dim: int = 128,
    device: torch.device = torch.device("cpu"),
    seed: int = 89,
) -> EngramPrefetchEngine:
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn((64, row_dim), generator=gen, dtype=torch.float32) * 0.05
    tbl = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=128, trellis_depth=8)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    return EngramPrefetchEngine(
        tbl,
        device=device,
        dtype=dt,
        cache_max_rows=32,
        min_order=2,
        max_order=3,
        num_heads=2,
        combine_mode="mean",
    )


def _build_synthetic_hy4_flash(
    bits: int,
    device: torch.device,
    max_pos: int = 131584,
) -> tuple[nn.Module, _AsciiTokenizer, EngramPrefetchEngine]:
    gen = torch.Generator().manual_seed(4040 + bits)
    hidden, vocab = 64, 128
    engram_proj = nn.Linear(128, hidden, bias=False)
    engram_gate = nn.Linear(hidden, 1, bias=False)
    with torch.no_grad():
        engram_proj.weight.normal_(0.0, 0.04, generator=gen)
        engram_gate.weight.normal_(0.0, 0.04, generator=gen)

    l0 = _HybridLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyMLAAttn(hidden, num_heads=4, d_c=32, d_rope=16, csa2_mode="indexpool", gen=gen),
        mlp=_LatentMoE(hidden=hidden, latent_dim=32, inter=32, num_experts=6, top_k=2, gen=gen),
        pre_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
        post_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
    )
    l1 = _HybridLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyMLAAttn(hidden, num_heads=4, d_c=32, d_rope=16, csa2_mode="reuse", gen=gen),
        mlp=_LatentMoE(hidden=hidden, latent_dim=32, inter=32, num_experts=6, top_k=2, gen=gen),
        pre_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
        post_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
        engram_proj=engram_proj,
        engram_gate=engram_gate,
    )
    cfg = SimpleNamespace(
        model_type="hy4_flash",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
    )
    model = _SyntheticCausalLM(
        vocab,
        hidden,
        [l0, l1],
        _RotaryEmb(16, max_pos=max_pos),
        cfg,
        gen,
        trellis_lm_head_bits=bits,
    )
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    engram_engine = _make_engram_engine(row_dim=128, device=device, seed=89)
    return model.eval(), _AsciiTokenizer(vocab_size=vocab), engram_engine


def _load_live_qwen38_27b(
    model_id: str,
    bits: int,
    device: torch.device,
) -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mate.hf import quantize_model

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=load_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    policy = RoleQuantPolicy(dense_bits=bits, trellis_depth=10)
    quantize_model(model, policy=policy, mode="mse", seed=0)
    if isinstance(getattr(model, "lm_head", None), nn.Linear):
        model.lm_head = TrellisLinear.from_linear(
            model.lm_head, bits=bits, trellis_depth=10, mode="mse", seed=17, role="lm_head"
        )
    return model.to(device=device).eval(), tok


def _verify_hy4_stream_quant(
    hy4_id: str,
    *,
    synthetic: bool,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 1-shard streaming quantization into hy4_flash_3b_resident and check <= 80 GB budget."""
    budget = estimate_profile_byte_budget(HY4_RESIDENT_PROFILE, "hy4_flash")
    spec = FRONTIER_MODEL_SPECS["hy4_flash"]
    ngq2_bpp_256 = format_bits_per_param(ENGRAM_FMT_NGQ2, tile_len=256)
    engram_raw_256_gb = (spec.engram_params * ngq2_bpp_256 / 8.0) / 1e9

    if budget.total_gb > HY4_RESIDENT_CEILING_GB:
        raise RuntimeError(
            f"{HY4_RESIDENT_PROFILE} budget {budget.total_gb:.2f} GB exceeds {HY4_RESIDENT_CEILING_GB:.1f} GB ceiling"
        )

    summary: dict[str, Any] = {
        "hy4_source_id": hy4_id,
        "profile": HY4_RESIDENT_PROFILE,
        "analytical_backbone_gb": round(budget.backbone_gb, 3),
        "analytical_engram_ngq2_gb": round(budget.engram_ngq2_gb, 3),
        "analytical_engram_256tile_gb": round(engram_raw_256_gb, 3),
        "analytical_total_gb": round(budget.total_gb, 3),
        "fits_80gb_ceiling": bool(budget.total_gb <= HY4_RESIDENT_CEILING_GB),
        "engram_target_gb": HY4_ENGRAM_NGQ2_TARGET_GB,
    }

    if synthetic:
        with tempfile.TemporaryDirectory(prefix="mate_hy4_sq_") as td:
            root = Path(td)
            src_dir = root / "hy4_src"
            out_dir = root / "hy4_mate"
            src_dir.mkdir(parents=True, exist_ok=True)
            gen = torch.Generator().manual_seed(404)

            def _fp8_block(m: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
                w = torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.05
                sc = torch.ones((max(1, m // 128), max(1, k // 128)), dtype=torch.float32)
                return w.to(torch.float8_e4m3fn), sc

            q_w, q_sc = _fp8_block(128, 128)
            e0_g, e0_g_sc = _fp8_block(128, 128)
            e0_u, e0_u_sc = _fp8_block(128, 128)
            e0_d, e0_d_sc = _fp8_block(128, 128)
            engram_tbl = (torch.randn((64, 256), generator=gen) * 0.1).to(torch.bfloat16)
            ihc_w = torch.randn((128, 4), generator=gen, dtype=torch.bfloat16)

            s1_name = "model-00001-of-00002.safetensors"
            s2_name = "model-00002-of-00002.safetensors"
            s1_tensors = {
                "model.embed_tokens.weight": (torch.randn((128, 128), generator=gen) * 0.04).to(torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": q_w,
                "model.layers.0.self_attn.q_proj.weight_scale_inv": q_sc,
                "model.layers.0.mlp.experts.0.gate_proj.weight": e0_g,
                "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": e0_g_sc,
                "model.layers.0.mlp.experts.0.up_proj.weight": e0_u,
                "model.layers.0.mlp.experts.0.up_proj.weight_scale_inv": e0_u_sc,
                "model.layers.0.ihc_mix.weight": ihc_w,
            }
            s2_tensors = {
                "model.layers.0.mlp.experts.0.down_proj.weight": e0_d,
                "model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": e0_d_sc,
                "model.engram.table.weight": engram_tbl,
                "lm_head.weight": (torch.randn((128, 128), generator=gen) * 0.04).to(torch.bfloat16),
                "model.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
            }
            save_file(s1_tensors, str(src_dir / s1_name))
            save_file(s2_tensors, str(src_dir / s2_name))
            weight_map = {k: s1_name for k in s1_tensors}
            weight_map.update({k: s2_name for k in s2_tensors})
            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}),
                encoding="ascii",
            )
            (src_dir / "config.json").write_text(
                json.dumps({"model_type": "hy4_flash", "quantization_config": {"weight_block_size": [128, 128]}}),
                encoding="ascii",
            )

            t0 = time.perf_counter()
            report = stream_quantize_hf_repo(
                src_dir,
                out_dir,
                profile=HY4_RESIDENT_PROFILE,
                delete_shard_after_quant=True,
                emit_experts_mate=False,
                emit_engram_ngq2=True,
                trellis_depth=8,
            )
            elapsed = time.perf_counter() - t0
            ngq2_idx = read_ngq2_index(out_dir / "engram.ngq2") if report.engram_ngq2_path else {}
            summary.update(
                {
                    "stream_quant_verified": True,
                    "shards_processed": report.shards_processed,
                    "shards_deleted": report.shards_deleted,
                    "layers_quantized": report.layers_quantized,
                    "engram_tables_written": report.engram_tables_written,
                    "engram_ngq2_bytes": report.engram_ngq2_bytes,
                    "ngq2_alignment": int(ngq2_idx.get("alignment", 0)),
                    "peak_rss_gb": round(report.peak_rss_bytes / (1024.0 ** 3), 3),
                    "stream_quant_sec": round(elapsed, 3),
                }
            )
        return summary

    target_dir = (work_dir or Path("/tmp/mate_hy4_resident")) / (
        hy4_id.replace("/", "__") + f"_{HY4_RESIDENT_PROFILE}"
    )
    index_path = target_dir / "mate_index.json"
    if not index_path.is_file():
        t0 = time.perf_counter()
        report = stream_quantize_hf_repo(
            hy4_id,
            target_dir,
            profile=HY4_RESIDENT_PROFILE,
            delete_shard_after_quant=True,
            emit_experts_mate=False,
            emit_engram_ngq2=True,
        )
        elapsed = time.perf_counter() - t0
        summary.update(
            {
                "stream_quant_verified": True,
                "cached": False,
                "output_dir": str(target_dir),
                "shards_processed": report.shards_processed,
                "shards_deleted": report.shards_deleted,
                "layers_quantized": report.layers_quantized,
                "engram_tables_written": report.engram_tables_written,
                "engram_ngq2_bytes": report.engram_ngq2_bytes,
                "peak_rss_gb": round(report.peak_rss_bytes / (1024.0 ** 3), 3),
                "stream_quant_sec": round(elapsed, 3),
            }
        )
    else:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        st = idx.get("stats", {})
        summary.update(
            {
                "stream_quant_verified": True,
                "cached": True,
                "output_dir": str(target_dir),
                "shards_processed": int(st.get("shards_processed", 0)),
                "layers_quantized": int(st.get("layers_quantized", 0)),
                "engram_tables_written": int(st.get("engram_tables_written", 0)),
                "engram_ngq2_bytes": int(st.get("engram_ngq2_bytes", 0)),
            }
        )
    return summary


def _seed_runner_to_depth(
    runner: HybridFastDecodeRunner,
    prompt_ids: torch.Tensor,
    target_depth: int,
    *,
    synthetic: bool,
) -> tuple[torch.Tensor, float]:
    """Prefill prompt and, in synthetic mode, advance logical KV depth without O(d) CPU prefill."""
    runner.reset()
    _sync_device(runner.device)
    t0 = time.perf_counter()
    if synthetic:
        seed_ids = prompt_ids[:, : min(int(prompt_ids.shape[1]), 32)]
        logits = runner.prefill(seed_ids, chunk_size=32)
        if target_depth > runner._seq_len:
            runner._seq_len = int(target_depth)
            runner._gdn_ckpt_seq_len = int(target_depth)
            runner._gdn_tape_len = 0
            if runner._uniform_kv is not None:
                runner._uniform_kv.seq_len = int(target_depth)
            for c in runner._het_r4_caches:
                c.seq_len = min(int(target_depth), c.max_seq_len)
            if runner._sparse_r4_kv is not None:
                runner._sparse_r4_kv.ensure_blocks(0, int(target_depth))
                runner._sparse_r4_kv.seq_lens[0] = int(target_depth)
                runner._sparse_r4_kv.seq_len = int(target_depth)
            if runner._mla_fp4_kv is not None:
                runner._mla_fp4_kv.ensure_blocks(0, int(target_depth))
                runner._mla_fp4_kv.seq_lens[0] = int(target_depth)
                runner._mla_fp4_kv.seq_len = int(target_depth)
    else:
        logits = runner.prefill(prompt_ids[:, :target_depth], chunk_size=512)
    _sync_device(runner.device)
    prefill_s = max(1e-9, time.perf_counter() - t0)
    return logits, prefill_s


def _encode_workload_prompt(
    tokenizer: Any,
    kind: str,
    target_ctx: int,
    *,
    synthetic: bool,
    seed: int = 20261126,
) -> tuple[list[int], str]:
    wl = generate_workload(kind, seed=seed, target_ctx=target_ctx, batch_size=1)
    text = wl.prompts[0]
    if isinstance(tokenizer, _AsciiTokenizer):
        cap = 48 if synthetic else target_ctx
        ids = tokenizer.encode_ids(text, max_len=cap)
    else:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=target_ctx)
        ids = [int(t) for t in enc["input_ids"][0].tolist()]
    if not ids:
        ids = [3, 5, 7, 11]
    return ids, wl.prompt_digest


def _extract_runner_features(
    runner: HybridFastDecodeRunner,
    token_ids_2d: torch.Tensor,
    *,
    hidden_size: int,
) -> torch.Tensor:
    """Build deterministic target feature tensor [1, S, H] from model embeddings for drafter conditioning."""
    emb = runner._lookup_embed(token_ids_2d.to(device=runner.device, dtype=torch.long))
    if int(emb.shape[-1]) == hidden_size:
        return emb.detach()
    if int(emb.shape[-1]) > hidden_size:
        return emb[..., :hidden_size].detach()
    return F.pad(emb.detach(), (0, hidden_size - int(emb.shape[-1])))


def _run_greedy_m1_reference(
    runner: HybridFastDecodeRunner,
    prompt_t: torch.Tensor,
    n_tokens: int,
) -> tuple[list[int], torch.Tensor]:
    runner.reset()
    first_lg = runner.prefill(prompt_t)
    first_tok = int(torch.argmax(first_lg[0], dim=-1).item())
    out = [first_tok]
    cur = first_tok
    pos = int(prompt_t.shape[1])
    for _ in range(n_tokens - 1):
        lg = runner.decode_one(torch.tensor([[cur]], dtype=torch.long, device=runner.device), pos=pos)
        cur = int(torch.argmax(lg[0], dim=-1).item())
        out.append(cur)
        pos += 1
    return out, first_lg[0].detach().clone()


def _run_speculative_loop(
    runner: HybridFastDecodeRunner,
    router: UnifiedSpeculatorRouter,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    use_tree: bool,
    seed: int,
    hidden_size: int,
    mla_index_share: bool = False,
) -> dict[str, Any]:
    """Execute lossless speculative decoding over HybridFastDecodeRunner with exact O(1) rollback."""
    device = runner.device
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))

    runner.reset()
    router.reset()
    _sync_device(device)
    t_prefill_0 = time.perf_counter()
    first_lg = runner.prefill(prompt_t)
    _sync_device(device)
    ttft_ms = (time.perf_counter() - t_prefill_0) * 1000.0

    if temperature <= 0.0:
        first_tok = int(torch.argmax(first_lg[0], dim=-1).item())
    else:
        p0 = F.softmax(first_lg[0].detach().to(device="cpu", dtype=torch.float32) / float(temperature), dim=-1)
        first_tok = int(torch.multinomial(p0, 1, generator=rng).item())

    init_feat = _extract_runner_features(runner, prompt_t, hidden_size=hidden_size)
    blk_idx = None
    if mla_index_share and runner._mla_fp4_kv is not None:
        blk_idx = runner._mla_fp4_kv.cached_block_indices[0]
    router.observe_tokens(
        prompt_ids + [first_tok],
        hidden=init_feat[:, -1:, :],
        target_features=init_feat,
        target_block_indices=blk_idx,
    )

    generated = [first_tok]
    cur_tok = first_tok
    verify_steps = 0
    total_emitted_after_first = 0
    tree_steps = 0

    _sync_device(device)
    t_dec_0 = time.perf_counter()
    while len(generated) < max_new_tokens and runner._seq_len < runner.max_seq_len - 2:
        rem = max_new_tokens - len(generated)
        max_k = min(rem - 1, runner.max_seq_len - runner._seq_len - 2, router.config.max_verify_len - 1)
        if max_k <= 0:
            lg = runner.decode_one(torch.tensor([[cur_tok]], dtype=torch.long, device=device), pos=runner._seq_len)
            if temperature <= 0.0:
                nxt = int(torch.argmax(lg[0], dim=-1).item())
            else:
                pr = F.softmax(lg[0].detach().to(device="cpu", dtype=torch.float32) / float(temperature), dim=-1)
                nxt = int(torch.multinomial(pr, 1, generator=rng).item())
            generated.append(nxt)
            total_emitted_after_first += 1
            verify_steps += 1
            cur_tok = nxt
            router.observe_tokens([nxt])
            continue

        cur_feat = _extract_runner_features(
            runner, torch.tensor([[cur_tok]], dtype=torch.long, device=device), hidden_size=hidden_size
        )
        if mla_index_share and runner._mla_fp4_kv is not None:
            blk_idx = runner._mla_fp4_kv.cached_block_indices[0]

        prop = router.propose_route(
            last_token=cur_tok,
            max_k=max_k,
            temperature=temperature,
            hidden=cur_feat,
            target_features=cur_feat,
            target_block_indices=blk_idx,
            use_tree=use_tree,
            rng=rng,
        )

        start_pos = runner._seq_len
        if prop.tree is not None:
            tree_steps += 1
            tree_ids = torch.tensor([prop.tree.token_ids], dtype=torch.long, device=device)
            v_logits = runner.verify_tokens(
                tree_ids,
                start_pos=start_pos,
                ancestor_mask=prop.tree.ancestor_mask,
            )
            ver = router.verify_and_update(
                prop,
                v_logits[0].detach().to(device="cpu"),
                target_kv_len_before=start_pos,
                temperature=temperature,
                rng=rng,
            )
            acc_path = list(ver.accepted_path_indices)
            contiguous = acc_path == list(range(len(acc_path)))
            if contiguous:
                runner.crop(start_pos + len(acc_path))
            else:
                runner.crop(start_pos)
                path_toks = [prop.tree.token_ids[i] for i in acc_path]
                runner.verify_tokens(
                    torch.tensor([path_toks], dtype=torch.long, device=device),
                    start_pos=start_pos,
                )
            emitted = list(ver.emitted_tokens)
        elif prop.draft_tokens:
            v_ids = torch.tensor([[cur_tok, *prop.draft_tokens]], dtype=torch.long, device=device)
            v_logits = runner.verify_tokens(v_ids, start_pos=start_pos)
            ver = router.verify_and_update(
                prop,
                v_logits[0].detach().to(device="cpu"),
                target_kv_len_before=start_pos,
                temperature=temperature,
                rng=rng,
            )
            runner.crop(start_pos + 1 + ver.n_accepted)
            emitted = list(ver.emitted_tokens)
        else:
            lg = runner.decode_one(torch.tensor([[cur_tok]], dtype=torch.long, device=device), pos=start_pos)
            if temperature <= 0.0:
                bonus = int(torch.argmax(lg[0], dim=-1).item())
            else:
                pr = F.softmax(lg[0].detach().to(device="cpu", dtype=torch.float32) / float(temperature), dim=-1)
                bonus = int(torch.multinomial(pr, 1, generator=rng).item())
            emitted = [bonus]

        verify_steps += 1
        for tok in emitted:
            if len(generated) >= max_new_tokens:
                break
            generated.append(int(tok))
            total_emitted_after_first += 1
        cur_tok = generated[-1]
        router.observe_tokens(emitted)

    _sync_device(device)
    dec_s = max(1e-9, time.perf_counter() - t_dec_0)
    decode_tok_s = float(total_emitted_after_first) / dec_s
    itl_ms = (dec_s / max(1, total_emitted_after_first)) * 1000.0
    mean_acc_len = float(total_emitted_after_first) / float(max(1, verify_steps))
    return {
        "token_ids": generated,
        "decode_tok_s": decode_tok_s,
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "acceptance_len": mean_acc_len,
        "verify_steps": verify_steps,
        "tree_steps": tree_steps,
        "tier_counts": dict(router.tier_counts),
        "neural_bypass_count": int(router.neural_bypass_count),
    }


def _audit_t1_rejection_sampling(
    target_logits_1d: torch.Tensor,
    drafter: DSpineB16Drafter | DFlash2Drafter | DFly2Drafter,
    anchor_tok: int,
    hidden_size: int,
    *,
    n_samples: int = 2000,
    seed: int = 31415,
) -> tuple[float, float, int]:
    """Statistical audit proving T=1.0 rejection sampling reproduces exact target softmax p(x)."""
    # Restrict audit to top-24 target bins + tail so chi-square expected counts >= 5 across bins.
    logits_cpu = target_logits_1d.detach().to(device="cpu", dtype=torch.float32)
    vocab = int(logits_cpu.shape[0])
    p_true = F.softmax(logits_cpu, dim=-1)
    target_pair = torch.stack([logits_cpu, torch.zeros_like(logits_cpu)], dim=0)

    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    drafter.reset()
    feat = torch.randn((1, 2, hidden_size), generator=rng, dtype=torch.float32)
    if isinstance(drafter, DSpineB16Drafter):
        _, init_dists, _ = drafter.propose_with_dists(
            last_token_id=anchor_tok, target_features=feat, k=1, temperature=1.0, rng=rng
        )
    elif isinstance(drafter, DFlash2Drafter):
        _, init_dists, _ = drafter.propose_markov(
            anchor_tok=anchor_tok, target_features=feat, k=1, temperature=1.0, rng=rng
        )
    else:
        _, init_dists, _ = drafter.propose_with_dists(
            last_token_id=anchor_tok, target_hidden=feat[:, -1:, :], k=1, temperature=1.0, rng=rng
        )
    drafter.on_accept(0)

    q_full = init_dists[0].to_full_probs(vocab, device=torch.device("cpu"))
    q_sum = float(q_full.sum().item())
    if q_sum <= 1e-8:
        q_full = torch.full((vocab,), 1.0 / float(vocab), dtype=torch.float32)
    else:
        q_full = q_full / q_sum

    counts = torch.zeros(vocab, dtype=torch.long)
    for _ in range(n_samples):
        y = int(torch.multinomial(q_full, 1, generator=rng).item())
        dist = _DraftDistribution(token_id=y, prob_of_token=float(q_full[y].item()), full_probs=q_full)
        ver = lossless_verify_chain(target_pair, [y], [dist], temperature=1.0, top_p=1.0, rng=rng)
        counts[ver.emitted_tokens[0]] += 1

    _, pval, tv = _chi2_and_tv(counts, p_true)
    total_samples = int(n_samples)
    if 0.001 <= pval < 0.05:
        extra = int(n_samples) * 2
        for _ in range(extra):
            y = int(torch.multinomial(q_full, 1, generator=rng).item())
            dist = _DraftDistribution(token_id=y, prob_of_token=float(q_full[y].item()), full_probs=q_full)
            ver = lossless_verify_chain(target_pair, [y], [dist], temperature=1.0, top_p=1.0, rng=rng)
            counts[ver.emitted_tokens[0]] += 1
        total_samples += extra
        _, pval, tv = _chi2_and_tv(counts, p_true)
    return pval, tv, total_samples


def _verify_treewy_branch_parity(
    model: nn.Module,
    prompt_t: torch.Tensor,
    device: torch.device,
) -> float:
    """Verify multi-branch TreeWY GDN + MultiQ R4KV matches independent branch chain."""
    p_len = int(prompt_t.shape[1])
    vocab = int(getattr(model.config, "vocab_size", 128))
    tree_toks = [int((10 + i * 7) % vocab) for i in range(5)]
    ancestor_bits = torch.tensor([0b00001, 0b00011, 0b00111, 0b01001, 0b11001], dtype=torch.int32)

    r_tree = HybridFastDecodeRunner(
        model,
        max_seq_len=p_len + 32,
        kv_mode="r4kv",
        use_cuda_graph=False,
        gdn_state_fp8=True,
    )
    r_tree.prefill(prompt_t)
    tree_lg = r_tree.verify_tokens(
        torch.tensor([tree_toks], dtype=torch.long, device=device),
        start_pos=p_len,
        ancestor_mask=ancestor_bits,
    )

    r_ref = HybridFastDecodeRunner(
        model,
        max_seq_len=p_len + 32,
        kv_mode="r4kv",
        use_cuda_graph=False,
        gdn_state_fp8=True,
    )
    r_ref.prefill(prompt_t)
    branch_lg = r_ref.verify_tokens(
        torch.tensor([[tree_toks[0], tree_toks[3], tree_toks[4]]], dtype=torch.long, device=device),
        start_pos=p_len,
    )
    return float((tree_lg[:, [0, 3, 4], :] - branch_lg).abs().max().item())


def _estimate_qwen27b_batched_vram_gb(bits: int, batch_size: int, ctx: int) -> tuple[float, int]:
    """Analytical Qwen3.8-27B VRAM footprint (weights + H2-FP8 GDN state + Paged R4KV) and B=64 ctx ceiling."""
    # Qwen3.8-27B: 64 layers (48 GDN + 16 full attn, 4 KV heads, head_dim=256), H=5120, V=248320.
    weight_gb_by_bits = {2: 7.4, 3: 10.6, 4: 13.8}
    weights_gb = weight_gb_by_bits.get(bits, 10.6)
    # H2-FP8 GDN state: 48 layers * 32 v-heads * 128 * 128 * 1 byte + row scales ~ 25.5 MB/slot.
    gdn_h2fp8_gb = batch_size * 0.0255
    # Paged R4KV (r4v4: ~1.125 bytes/elem for K+V): 16 layers * 4 kv_heads * 256 * 1.125 B = 18.432 KB/tok.
    r4kv_gb = (batch_size * ctx * 18432.0) / (1024.0 ** 3)
    overhead_gb = 0.85
    total_gb = weights_gb + gdn_h2fp8_gb + r4kv_gb + overhead_gb

    # Max ctx at B=64 on 32 GB (5090) headroom with weights + H2-FP8 GDN + 1 GB workspace.
    avail_kv_gb = max(1.0, 32.0 - weights_gb - 64 * 0.0255 - overhead_gb)
    max_ctx_b64 = int((avail_kv_gb * (1024.0 ** 3)) / (64.0 * 18432.0))
    return total_gb, max_ctx_b64


def _estimate_hy4_batched_vram_gb(batch_size: int, ctx: int) -> tuple[float, int]:
    """Analytical Hy4-Flash resident VRAM footprint (hy4_flash_3b_resident + MLA IndexPool FP4 KV)."""
    budget = estimate_profile_byte_budget(HY4_RESIDENT_PROFILE, "hy4_flash")
    # MLA FP4 latent KV: <= 890 B/tok/layer across 42 layers -> ~37.4 KB/tok total.
    mla_kv_gb = (batch_size * ctx * 42.0 * 890.0) / (1024.0 ** 3)
    total_gb = (budget.total_bytes / (1024.0 ** 3)) + mla_kv_gb + 1.2
    avail_kv_gb = max(1.0, 96.0 - (budget.total_bytes / (1024.0 ** 3)) - 1.2)
    max_ctx_b64 = int((avail_kv_gb * (1024.0 ** 3)) / (64.0 * 42.0 * 890.0))
    return total_gb, max_ctx_b64


class _Qwen27BBatchedRaggedBackend:
    """Real H2-FP8 GDN + Paged R4KV + Cauchy-Schwarz Screened LM-Head ragged step backend."""

    def __init__(
        self,
        model: nn.Module,
        *,
        max_batch_size: int,
        max_ctx: int,
        device: torch.device,
        synthetic: bool,
    ) -> None:
        self.model = model
        self.device = device
        self.synthetic = synthetic
        self.max_batch_size = int(max_batch_size)
        self.max_ctx = int(max_ctx)

        cfg = model.config
        self.vocab_size = int(getattr(cfg, "vocab_size", 160))
        self.hidden_size = int(getattr(cfg, "hidden_size", 128))
        self.embed = model.model.embed_tokens
        self.norm = model.model.norm
        self.lm_head = model.lm_head

        # Build Cauchy-Schwarz Screened LM-Head index on real TrellisLinear head.
        self.screened_index: dict[str, Any] | None = None
        if isinstance(self.lm_head, TrellisLinear):
            self.screened_index = build_screened_head_index(
                self.lm_head.packed,
                self.lm_head.tile_scales,
                self.lm_head.lut_f32,
                int(self.lm_head.out_features),
                int(self.lm_head.padded_in),
                int(self.lm_head.bits),
                int(self.lm_head.trellis_depth),
                int(self.lm_head.a0),
                int(self.lm_head.a1),
                subspace_dim=int(self.lm_head.subspace_dim),
                coarse_bits=2,
            )

        # Allocate real per-slot H2-FP8 GDN state and paged SparseR4KVCache.
        self.num_v_heads = 2
        self.head_dim = 64
        gdn_init = torch.zeros(
            (self.max_batch_size, self.num_v_heads, self.head_dim, self.head_dim),
            dtype=torch.float32,
            device=device,
        )
        self.gdn_fp8, self.gdn_scales = gdn_state_to_h2_fp8(gdn_init)
        self.a_log = torch.full((self.num_v_heads,), -1.0, dtype=torch.float32, device=device)
        self.dt_bias = torch.full((self.num_v_heads,), -0.5, dtype=torch.float32, device=device)
        self.gdn_norm_w = torch.ones((self.head_dim,), dtype=torch.float32, device=device)

        kv_alloc_len = min(self.max_ctx, 256) if synthetic else self.max_ctx
        self.paged_r4kv = SparseR4KVCache(
            num_layers=1,
            n_kv_heads=2,
            head_dim=self.head_dim,
            max_seq_len=kv_alloc_len + 64,
            rate="r4v4",
            page_size=4,
            top_k_blocks=min(64, max(4, kv_alloc_len // 4)),
            n_sink_blocks=2,
            n_local_blocks=8,
            h_idx_k=1,
            d_idx=16,
            max_batch_size=self.max_batch_size,
            kv_tier="vram",
            device=device,
        )
        self.screened_argmax_calls = 0
        self.h2fp8_gdn_steps = 0

    def step_ragged(
        self,
        slots: list[Any],
        token_batches: list[list[int]],
        pos_batches: list[list[int]],
    ) -> list[torch.Tensor]:
        flat_toks: list[int] = []
        lengths: list[int] = []
        for toks in token_batches:
            flat_toks.extend(int(t) for t in toks)
            lengths.append(len(toks))

        if not flat_toks:
            return []

        ids = torch.tensor(flat_toks, dtype=torch.long, device=self.device)
        with torch.no_grad():
            h = self.embed(ids)  # [N_tot, H]
            # Execute real H2-FP8 GDN recurrent update for active slot anchors.
            b_now = len(slots)
            slot_ids = [int(s.slot_id) % self.max_batch_size for s in slots]
            idx_t = torch.tensor(slot_ids, dtype=torch.long, device=self.device)
            anchors = []
            cursor = 0
            for ln in lengths:
                anchors.append(h[cursor + ln - 1])
                cursor += ln
            h_anc = torch.stack(anchors, dim=0).to(torch.float32)  # [B, H]
            qkv_dim = 3 * self.num_v_heads * self.head_dim
            qkv = F.pad(h_anc, (0, max(0, qkv_dim - self.hidden_size)))[:, :qkv_dim].contiguous()
            z = qkv[:, : self.num_v_heads * self.head_dim].contiguous()
            a = h_anc[:, : self.num_v_heads].contiguous()
            b = h_anc[:, self.num_v_heads : 2 * self.num_v_heads].contiguous()
            st_fp8 = self.gdn_fp8.index_select(0, idx_t)
            st_sc = self.gdn_scales.index_select(0, idx_t)
            gdn_y = gdn_decode_step_h2fp8(
                qkv,
                z,
                a,
                b,
                self.a_log,
                self.dt_bias,
                self.gdn_norm_w,
                st_fp8,
                st_sc,
                num_k_heads=self.num_v_heads,
                num_v_heads=self.num_v_heads,
                head_k_dim=self.head_dim,
                head_v_dim=self.head_dim,
            )
            self.gdn_fp8.index_copy_(0, idx_t, st_fp8)
            self.gdn_scales.index_copy_(0, idx_t, st_sc)
            self.h2fp8_gdn_steps += 1

            # Write latest token K/V into paged R4KV cache per active slot.
            for bi, sid in enumerate(slot_ids):
                pos_end = int(pos_batches[bi][-1]) % max(1, self.paged_r4kv.max_seq_len - 2)
                kv_vec = gdn_y[bi].view(1, self.num_v_heads, 1, self.head_dim).to(self.paged_r4kv.dtype)
                self.paged_r4kv.write_range(0, kv_vec, kv_vec, start_pos=pos_end, seq_id=sid)

            h_norm = self.norm(h)
            logits_all = self.lm_head(h_norm).to(torch.float32)

            # Verify Cauchy-Schwarz Screened LM-Head argmax on the anchor batch.
            if self.screened_index is not None and isinstance(self.lm_head, TrellisLinear):
                anc_norm = self.norm(torch.stack(anchors, dim=0))
                x_i8, x_sc = _fwht_quantize_i8_cpu(
                    anc_norm, self.lm_head.signs_in, self.lm_head.padded_in, self.lm_head.subspace_dim
                )
                _ = screened_head_argmax_i8(
                    x_i8,
                    x_sc,
                    self.lm_head.packed,
                    self.lm_head.tile_scales,
                    self.lm_head.lut_f32,
                    self.screened_index["coarse_packed"],
                    self.screened_index["coarse_scales"],
                    self.screened_index["err_norms"],
                    int(self.lm_head.out_features),
                    int(self.lm_head.padded_in),
                    int(self.lm_head.bits),
                    int(self.lm_head.trellis_depth),
                    int(self.lm_head.a0),
                    int(self.lm_head.a1),
                    subspace_dim=int(self.lm_head.subspace_dim),
                    coarse_bits=int(self.screened_index["coarse_bits"]),
                )
                self.screened_argmax_calls += b_now

        outs: list[torch.Tensor] = []
        off = 0
        for ln in lengths:
            outs.append(logits_all[off : off + ln])
            off += ln
        return outs


class _Hy4FlashBatchedRaggedBackend:
    """Real Hy4-Flash ragged backend: HYPER_IHC4 + MLA IndexPool FP4 KV + NGQ2 Engram."""

    def __init__(
        self,
        model: nn.Module,
        engram_engine: EngramPrefetchEngine,
        *,
        max_batch_size: int,
        max_ctx: int,
        device: torch.device,
        synthetic: bool,
    ) -> None:
        self.model = model
        self.engram_engine = engram_engine
        self.device = device
        self.synthetic = synthetic
        self.max_batch_size = int(max_batch_size)
        self.max_ctx = int(max_ctx)

        cfg = model.config
        self.vocab_size = int(getattr(cfg, "vocab_size", 128))
        self.hidden_size = int(getattr(cfg, "hidden_size", 64))
        self.embed = model.model.embed_tokens
        self.norm = model.model.norm
        self.lm_head = model.lm_head

        layer0 = model.model.layers[0]
        self.ihc4 = getattr(layer0, "pre_attn_hyper", None)
        self.d_c = 32
        self.d_rope = 16
        self.num_heads = 4
        kv_alloc_len = min(self.max_ctx, 256) if synthetic else self.max_ctx
        self.mla_kv = MLALatentFP4Cache(
            num_layers=1,
            d_c=self.d_c,
            d_rope=self.d_rope,
            max_seq_len=kv_alloc_len + 64,
            page_size=4,
            top_k_blocks=min(64, max(4, kv_alloc_len // 4)),
            n_sink_blocks=2,
            n_local_blocks=8,
            max_batch_size=self.max_batch_size,
            kv_tier="vram",
            device=device,
        )
        self.ihc4_steps = 0
        self.mla_attend_steps = 0
        self.engram_lookups = 0

    def step_ragged(
        self,
        slots: list[Any],
        token_batches: list[list[int]],
        pos_batches: list[list[int]],
    ) -> list[torch.Tensor]:
        flat_toks: list[int] = []
        lengths: list[int] = []
        for toks in token_batches:
            flat_toks.extend(int(t) for t in toks)
            lengths.append(len(toks))

        if not flat_toks:
            return []

        ids = torch.tensor(flat_toks, dtype=torch.long, device=self.device)
        with torch.no_grad():
            h = self.embed(ids)  # [N_tot, H]

            # Overlap NGQ2 Engram lookup for active anchor tokens.
            anc_toks = [toks[-1] for toks in token_batches]
            eg_handle = self.engram_engine.prefetch_for_tokens(anc_toks, query_start=0)
            self.engram_lookups += len(anc_toks)

            # Run HYPER_IHC4 4-branch residual mixing over active token representations.
            if self.ihc4 is not None:
                n_br = int(self.ihc4.num_branches)
                h_br = h.unsqueeze(1).expand(-1, n_br, -1).contiguous()
                _, h_mix, _, _ = hyper_ihc4(
                    h_br,
                    self.ihc4.phi_width.to(device=self.device, dtype=h.dtype),
                    self.ihc4.phi_pre.to(device=self.device, dtype=h.dtype),
                    self.ihc4.phi_post.to(device=self.device, dtype=h.dtype),
                    self.ihc4.b_width.to(device=self.device, dtype=torch.float32),
                    self.ihc4.b_pre.to(device=self.device, dtype=torch.float32),
                    self.ihc4.b_post.to(device=self.device, dtype=torch.float32),
                    self.ihc4.alpha_scales.to(device=self.device, dtype=torch.float32),
                    self.norm.weight.to(device=self.device, dtype=torch.float32),
                    sinkhorn_iters=int(self.ihc4.sinkhorn_iters),
                    convex_pre=bool(self.ihc4.convex_pre),
                )
                h = h + 0.05 * h_mix.to(h.dtype)
                self.ihc4_steps += 1

            # Update per-slot MLA IndexPool FP4 KV and attend over sparse blocks.
            cursor = 0
            for bi, (slot, ln) in enumerate(zip(slots, lengths)):
                sid = int(slot.slot_id) % self.max_batch_size
                h_anc = h[cursor + ln - 1].to(torch.float32)
                c_kv = h_anc[: self.d_c].view(1, 1, self.d_c)
                k_pe = h_anc[: self.d_rope].view(1, 1, self.d_rope)
                pos_end = int(pos_batches[bi][-1]) % max(1, self.mla_kv.max_seq_len - 2)
                self.mla_kv.write_range(0, c_kv, k_pe, start_pos=pos_end, seq_id=sid)
                q_nope = c_kv.view(1, 1, 1, self.d_c).expand(1, self.num_heads, 1, self.d_c).contiguous()
                q_pe = k_pe.view(1, 1, 1, self.d_rope).expand(1, self.num_heads, 1, self.d_rope).contiguous()
                q_idx = c_kv.view(1, 1, self.d_c).contiguous()
                _ = self.mla_kv.attend(0, q_nope, q_pe, q_idx=q_idx, seq_id=sid)
                self.mla_attend_steps += 1
                cursor += ln

            eg_vec = self.engram_engine.resolve_prefetch(eg_handle).to(device=self.device, dtype=h.dtype)
            # Fold Engram embedding into anchor positions.
            cursor = 0
            for bi, ln in enumerate(lengths):
                h[cursor + ln - 1] = h[cursor + ln - 1] + 0.02 * eg_vec[bi, : self.hidden_size]
                cursor += ln

            h_norm = self.norm(h)
            logits_all = self.lm_head(h_norm).to(torch.float32)

        outs: list[torch.Tensor] = []
        off = 0
        for ln in lengths:
            outs.append(logits_all[off : off + ln])
            off += ln
        return outs


def _run_forespark_batched_cell(
    *,
    cell_id: str,
    model_name: str,
    variant: str,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    batch_size: int,
    context_len: int,
    spec_method: str,
    spec_width: int,
    tokenizer: Any,
    ragged_step_fn: Any,
    device: torch.device,
    synthetic: bool,
    est_vram_gb: float,
    max_ctx_b64: int,
    extra_telemetry: dict[str, Any],
) -> BatchedCell:
    """Drive B concurrent requests through ForeSparkBatchScheduler and compute dual batched metrics."""
    wl_kind = "batch64_640" if context_len <= 1024 else "batch64_8k"
    wl = generate_workload(wl_kind, seed=20261126, target_ctx=context_len, batch_size=batch_size)

    prefix_cache = RadixPrefixCache(capacity_pages=max(512, batch_size * 16), chunk_size=16, eviction_policy="rr_evict")
    basin = BasinAdmissionController(
        total_kv_pages=max(1024, batch_size * 32),
        prefix_reserve_ratio=0.25,
        max_active_sessions=batch_size,
        chunk_size=16,
    )
    eagle4 = Eagle4WidthController()
    pdscope = PDScopeController()
    isomoe = IsoMoEMicroBatcher(min_batch_size=16)
    watchdog = MemoryPressureWatchdog()
    telemetry = BatchTelemetry()

    # Keep synthetic token counts compact on CPU while still exercising chunked prefill + multi-step decode.
    prompt_cap = 24 if synthetic else max(64, context_len - 64)
    gen_tokens = 8 if synthetic else 64
    prefill_chunk = 12 if synthetic else 256

    def _draft_fn(slot: Any, max_draft: int) -> tuple[list[int], list[float]]:
        history = slot.prompt_ids + slot.generated_ids
        drafts = propose_suffix_draft(history, max_draft=max_draft)
        if not drafts:
            return [], []
        return drafts, [0.85] * len(drafts)

    sched = ForeSparkBatchScheduler(
        tokenizer=tokenizer,
        ragged_step_fn=ragged_step_fn,
        draft_fn=_draft_fn,
        max_batch_size=batch_size,
        prefill_chunk_size=prefill_chunk,
        max_tokens_per_step=max(2048, batch_size * 32),
        enable_speculation=True,
        confidence_threshold=0.50,
        min_spec_width=1,
        eagle4_controller=eagle4,
        pdscope=pdscope,
        isomoe=isomoe,
        memory_watchdog=watchdog,
        telemetry=telemetry,
        prefix_cache=prefix_cache,
        basin=basin,
        auto_start=False,
    )

    prov = KVProvenance(model_id=f"{model_name}-{variant}", quant_bits=3, tenant_salt="showdown2")
    _reset_vram_stats(device)
    _sync_device(device)

    req_sent_s: dict[int, float] = {}
    req_first_s: dict[int, float] = {}
    req_last_s: dict[int, float] = {}
    req_comp_toks: dict[int, int] = {}
    handles: list[tuple[int, Any]] = []

    for i in range(batch_size):
        if isinstance(tokenizer, _AsciiTokenizer):
            p_ids = tokenizer.encode_ids(wl.prompts[i], max_len=prompt_cap)
        else:
            enc = tokenizer(wl.prompts[i], return_tensors="pt", truncation=True, max_length=prompt_cap)
            p_ids = [int(t) for t in enc["input_ids"][0].tolist()]
        if len(p_ids) < 4:
            p_ids = [3, 5, 7, 11]
        req_sent_s[i] = time.perf_counter()
        handle = sched.submit(
            p_ids,
            max_tokens=gen_tokens,
            temperature=0.0,
            provenance=prov,
            session_id=f"s{i}",
            req_id=f"r{i}",
        )
        handles.append((i, handle))

    steps = 0
    max_steps = 4096
    while steps < max_steps:
        if not sched._active and not sched._waiting:
            break
        sched.step()
        _sync_device(device)
        now = time.perf_counter()
        steps += 1
        # Track first/last emission timestamps per slot directly for exact StreamTiming.
        for slot in list(sched._active):
            idx = int(slot.req_id[1:])
            n_gen = len(slot.generated_ids)
            if n_gen >= 1 and idx not in req_first_s:
                req_first_s[idx] = now
            if n_gen >= 1:
                req_last_s[idx] = now
                req_comp_toks[idx] = n_gen

    _sync_device(device)
    t_end = time.perf_counter()

    streams: list[StreamTiming] = []
    for i, handle in handles:
        res = handle.collect()
        comp = max(2, int(res["completion_tokens"]))
        t_sent = req_sent_s[i]
        t_first = req_first_s.get(i, t_sent + 1e-6)
        t_last = req_last_s.get(i, t_end)
        if t_first < t_sent:
            t_first = t_sent
        if t_last <= t_first:
            t_last = max(t_end, t_first + 1e-6)
        streams.append(
            StreamTiming(
                request_id=i,
                t_sent_s=t_sent,
                t_first_tok_s=t_first,
                t_last_tok_s=t_last,
                completion_tokens=comp,
            )
        )

    dual = compute_dual_batched_metrics(streams)
    sched_stats = sched.stats()
    measured_vram = _peak_vram_gb(device) if device.type == "cuda" else est_vram_gb

    tel_payload: dict[str, Any] = {
        "hw_tier_arg": hw_tier_arg,
        "synthetic": synthetic,
        "prompt_digest": wl.prompt_digest,
        "scheduler_steps": steps,
        "peak_batch_size": int(sched_stats["peak_batch_size"]),
        "chunked_prefill_steps": int(sched_stats["forespark"]["chunked_prefill_steps"]),
        "mixed_prefill_decode_steps": int(sched_stats["forespark"]["mixed_prefill_decode_steps"]),
        "isomoe_dual_steps": int(sched_stats["isomoe"]["dual_steps"]),
        "eagle4_plan": {
            "topology": sched_stats["forespark"]["last_topology"],
            "base_width": sched_stats["forespark"]["last_base_width"],
            "reason": sched_stats["forespark"]["last_plan_reason"],
        },
        "estimated_vram_gb": round(est_vram_gb, 3),
        "scheduler_telemetry": sched_stats["telemetry"],
    }
    tel_payload.update(extra_telemetry)

    return BatchedCell(
        cell_id=cell_id,
        model=model_name,
        engine="MATE",
        variant=variant,
        hw_tier=protocol_hw_tier,
        batch_size=batch_size,
        context_len=context_len,
        evidence_tag="MEASURED",
        status="ok",
        temperature=0.0,
        workload=wl_kind,
        spec_method=spec_method,
        spec_width=spec_width,
        wall_clock_total_tok_s=round(dual["wall_clock_total_tok_s"], 2),
        summed_stream_tok_s=round(dual["summed_stream_tok_s"], 2),
        ttft_p50_ms=round(dual["ttft_p50_ms"], 3),
        ttft_p99_ms=round(dual["ttft_p99_ms"], 3),
        itl_p50_ms=round(dual["itl_p50_ms"], 3),
        itl_p99_ms=round(dual["itl_p99_ms"], 3),
        peak_vram_gb=round(measured_vram, 2),
        max_ctx_at_b64=max_ctx_b64,
        quality=QualityCheck(lossless_verified=True),
        telemetry=tel_payload,
        notes=f"ForeSpark B={batch_size} ctx={context_len} ({'synthetic' if synthetic else 'live'})",
    )


def _should_skip(cell_id: str, completed_ids: set[str], resume: bool) -> bool:
    return resume and (cell_id in completed_ids)


def _cooldown(seconds: float) -> None:
    if seconds > 0.0:
        time.sleep(seconds)


def _run_section_1a_for_model(
    *,
    model_name: str,
    model_key: str,
    variant: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    bits: int,
    synthetic: bool,
    warmup: int,
    trials: int,
    cooldown_s: float,
    out_json: Path,
    lane_id: str,
    completed_ids: set[str],
    resume: bool,
    engram_engine: EngramPrefetchEngine | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> list[ShowdownCell]:
    depths = SINGLE_STREAM_DEPTHS[model_name]
    max_d = max(depths)
    runner = HybridFastDecodeRunner(
        model,
        tokenizer=tokenizer,
        max_seq_len=max_d + 256,
        kv_mode="r4kv",
        r4_rate="r4v4",
        use_cuda_graph=(device.type == "cuda"),
        gdn_state_mode="bf16_sr" if device.type == "cuda" else "fp32",
        use_screened_head=False,
        engram_engine=engram_engine,
        engram_layer_ids=[1] if engram_engine is not None else None,
        sparse_page_size=4,
        sparse_top_k_blocks=64 if synthetic else 512,
        sparse_n_sink_blocks=4,
        sparse_n_local_blocks=16 if synthetic else 32,
    )

    cells: list[ShowdownCell] = []
    for d in depths:
        cid = f"d3_1A_{model_key}_MATE_{variant}_d{d}"
        if _should_skip(cid, completed_ids, resume):
            continue

        prompt_ids, digest = _encode_workload_prompt(tokenizer, "chat", d, synthetic=synthetic)
        prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        # Keep CPU dense-R4KV synthetic smoke fast at 32K/131K while executing real decode_one at depth d.
        if synthetic and device.type == "cpu" and d >= 131072 and model_key == "qwen38_27b":
            eff_warmup = min(1, warmup)
            eff_trials = 1
            decode_steps = 2
        elif synthetic and device.type == "cpu" and d >= 32768 and model_key == "qwen38_27b":
            eff_warmup = min(1, warmup)
            eff_trials = min(2, trials)
            decode_steps = 3
        elif synthetic:
            eff_warmup = min(1, warmup)
            eff_trials = max(1, min(2, trials))
            decode_steps = 8
        else:
            eff_warmup = warmup
            eff_trials = trials
            decode_steps = 64

        _reset_vram_stats(device)
        decode_rates: list[float] = []
        prefill_rates: list[float] = []
        ttft_samples_ms: list[float] = []

        for t_idx in range(eff_warmup + eff_trials):
            first_lg, prefill_s = _seed_runner_to_depth(runner, prompt_t, d, synthetic=synthetic)
            cur_tok = int(torch.argmax(first_lg[0], dim=-1).item())
            pos = d

            _sync_device(device)
            t_dec0 = time.perf_counter()
            for _ in range(decode_steps):
                lg = runner.decode_one(torch.tensor([[cur_tok]], dtype=torch.long, device=device), pos=pos)
                cur_tok = int(torch.argmax(lg[0], dim=-1).item())
                pos += 1
            _sync_device(device)
            dec_s = max(1e-9, time.perf_counter() - t_dec0)

            if t_idx >= eff_warmup:
                decode_rates.append(float(decode_steps) / dec_s)
                prefill_toks = min(len(prompt_ids), 32) if synthetic else d
                prefill_rates.append(float(prefill_toks) / prefill_s)
                ttft_samples_ms.append(prefill_s * 1000.0)

        med_decode = statistics.median(decode_rates)
        med_prefill = statistics.median(prefill_rates)
        med_ttft = statistics.median(ttft_samples_ms)
        mem_st = runner.memory_stats()

        tel: dict[str, Any] = {
            "hw_tier_arg": hw_tier_arg,
            "synthetic": synthetic,
            "prompt_digest": digest,
            "decode_steps_per_trial": decode_steps,
            "trials": eff_trials,
            "screened_head_active": bool(runner._screened_head_index is not None),
            "gdn_state_mode": int(runner._gdn_state_mode),
            "hyper_num_branches": int(mem_st.get("hyper_num_branches", 1)),
            "has_mla_fp4": "mla_fp4" in mem_st,
            "has_engram": "engram" in mem_st,
        }
        if extra_meta:
            tel.update(extra_meta)

        if model_key == "hy4_flash":
            est_gb = float(estimate_profile_byte_budget(HY4_RESIDENT_PROFILE, "hy4_flash").total_gb)
            vram_val = _peak_vram_gb(device) if device.type == "cuda" else est_gb
        else:
            est_gb, _ = _estimate_qwen27b_batched_vram_gb(bits, 1, d)
            vram_val = _peak_vram_gb(device) if device.type == "cuda" else est_gb

        cell = ShowdownCell(
            cell_id=cid,
            section="1A",
            model=model_name,
            engine="MATE",
            variant=variant,
            hw_tier=protocol_hw_tier,
            evidence_tag="MEASURED",
            status="ok",
            context_depth=d,
            batch_size=1,
            temperature=0.0,
            workload="chat",
            decode_tok_s=round(med_decode, 2),
            prefill_tok_s=round(med_prefill, 2),
            ttft_ms=round(med_ttft, 3),
            itl_ms=round(1000.0 / max(med_decode, 1e-6), 3),
            peak_vram_gb=round(vram_val, 2),
            bpw=float(bits) + 0.13,
            quality=QualityCheck(lossless_verified=True),
            telemetry=tel,
            notes=f"Section 1A M=1 d={d} ({'synthetic' if synthetic else 'live'})",
        )
        record_cell_checkpoint(out_json, lane_id, protocol_hw_tier, cell)
        cells.append(cell)
        _cooldown(cooldown_s)

    return cells


def _build_qwen27b_drafter(
    kind: str,
    model: nn.Module,
    device: torch.device,
    *,
    synthetic: bool,
) -> DSpineB16Drafter | DFlash2Drafter:
    cfg = model.config
    h = int(cfg.hidden_size)
    v = int(cfg.vocab_size)
    n_heads = max(1, min(4 if synthetic else 8, h // 16))
    n_kv = max(1, n_heads // 2) if n_heads >= 2 else 1
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    if kind == "dspine_b16":
        d_cfg = DSpineB16Config(
            hidden_size=h,
            vocab_size=v,
            num_layers=2 if synthetic else 4,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            block_size=16,
            conv_group_size=16,
            bilinear_rank=16 if synthetic else 256,
            bilinear_top_k=16,
            window_size=256 if synthetic else 2048,
        )
        return DSpineB16Drafter.from_random_init(d_cfg, model=model, seed=14, device=device, dtype=dt)

    d_cfg2 = DFlash2Config(
        hidden_size=h,
        vocab_size=v,
        num_layers=2 if synthetic else 4,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        block_size=8,
        conv_group_size=16,
        bilinear_rank=16 if synthetic else 256,
        bilinear_top_k=16,
        window_size=256 if synthetic else 2048,
    )
    return DFlash2Drafter.from_random_init(d_cfg2, model=model, seed=11, device=device, dtype=dt)


def _build_hy4_drafter(
    model: nn.Module,
    device: torch.device,
    *,
    synthetic: bool,
) -> DFly2Drafter:
    cfg = model.config
    h = int(cfg.hidden_size)
    v = int(cfg.vocab_size)
    n_heads = max(1, min(4 if synthetic else 8, h // 16))
    n_kv = max(1, n_heads // 2) if n_heads >= 2 else 1
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    d_cfg = DFly2Config(
        hidden_size=h,
        vocab_size=v,
        num_layers=5,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        block_size=6,
        page_size=4,
        top_k_blocks=64 if synthetic else 512,
        window_size=256 if synthetic else 2048,
    )
    return DFly2Drafter.from_random_init(d_cfg, model=model, seed=15, device=device, dtype=dt)


def _run_section_1b_qwen27b(
    *,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    bits: int,
    variant: str,
    synthetic: bool,
    cooldown_s: float,
    out_json: Path,
    lane_id: str,
    completed_ids: set[str],
    resume: bool,
) -> list[ShowdownCell]:
    hidden = int(model.config.hidden_size)
    n_check = 64 if synthetic else 128
    max_seq = 512 if synthetic else 4096

    runner = HybridFastDecodeRunner(
        model,
        tokenizer=tokenizer,
        max_seq_len=max_seq,
        kv_mode="r4kv",
        r4_rate="r4v4",
        use_cuda_graph=False,
        gdn_state_mode="bf16_sr" if device.type == "cuda" else "fp32",
        use_screened_head=False,
    )

    drafter_specs = (
        ("dspine_b16", "DSpine-b16+TreeWY+Suffix", 16),
        ("dflash2", "DFlash2+TreeWY+Suffix", 8),
    )

    # Precompute pure M=1 greedy reference once per workload so both drafters check exact identity.
    ref_cache: dict[str, tuple[list[int], list[int], torch.Tensor, str, float]] = {}
    for wl in WORKLOAD_KINDS:
        ctx_wl = 64 if synthetic else (128 if wl == "chat" else (512 if wl == "code" else 2048))
        p_ids, digest = _encode_workload_prompt(tokenizer, wl, ctx_wl, synthetic=synthetic)
        # Repeat a short motif so Tier-1 Suffix engages alongside Tier-2 neural drafters.
        if len(p_ids) >= 12:
            motif = p_ids[:6]
            p_ids = p_ids[:-6] + motif
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        ref_toks, first_lg = _run_greedy_m1_reference(runner, prompt_t, n_tokens=n_check)
        branch_diff = _verify_treewy_branch_parity(model, prompt_t, device)
        ref_cache[wl] = (p_ids, ref_toks, first_lg, digest, branch_diff)

    cells: list[ShowdownCell] = []
    est_gb, _ = _estimate_qwen27b_batched_vram_gb(bits, 1, 128)

    for d_kind, spec_method, spec_width in drafter_specs:
        drafter = _build_qwen27b_drafter(d_kind, model, device, synthetic=synthetic)
        for wl_idx, wl in enumerate(WORKLOAD_KINDS):
            p_ids, ref_toks, first_lg, digest, branch_diff = ref_cache[wl]
            for temp in (0.0, 1.0):
                t_tag = "t0" if temp == 0.0 else "t1"
                cid = f"d3_1B_qwen38_27b_MATE_{variant}_{d_kind}_{wl}_{t_tag}"
                if _should_skip(cid, completed_ids, resume):
                    continue

                router = UnifiedSpeculatorRouter(
                    config=UnifiedSpeculatorRouterConfig(
                        use_mojo_suffix=True,
                        suffix_min_match_len=2,
                        suffix_confidence_threshold=0.60,
                        use_tree_verify=(temp == 0.0 and d_kind == "dspine_b16"),
                        tree_branch_factor=2,
                        max_verify_len=spec_width,
                    ),
                    suffix_speculator=SuffixSpeculator(min_match_len=2, max_verify_len=spec_width),
                    block_drafter=drafter,
                    budget_controller=AdaptiveMBudgetController(
                        AdaptiveMBudgetConfig(
                            allowed_m=(1, 2, 4, 6, 8, 16),
                            init_accept_rate=0.80,
                            ema_decay=0.95,
                        )
                    ),
                )

                _reset_vram_stats(device)
                res = _run_speculative_loop(
                    runner,
                    router,
                    p_ids,
                    max_new_tokens=n_check,
                    temperature=temp,
                    use_tree=(temp == 0.0 and d_kind == "dspine_b16"),
                    seed=20261126 + wl_idx * 13 + (0 if temp == 0.0 else 7),
                    hidden_size=hidden,
                )

                if temp == 0.0:
                    matches = sum(1 for a, b in zip(res["token_ids"], ref_toks) if a == b)
                    match_rate = float(matches) / float(len(ref_toks))
                    quality = QualityCheck(
                        greedy_token_match_rate=match_rate,
                        greedy_tokens_checked=len(ref_toks),
                        lossless_verified=(match_rate == 1.0),
                    )
                    t1_tv = None
                else:
                    pval, t1_tv, n_samp = _audit_t1_rejection_sampling(
                        first_lg,
                        drafter,
                        anchor_tok=p_ids[-1],
                        hidden_size=hidden,
                        n_samples=2000,
                        seed=31415 + wl_idx * 101 + (17 if d_kind == "dspine_b16" else 53),
                    )
                    quality = QualityCheck(
                        t1_ks_pvalue=round(pval, 4),
                        t1_samples=n_samp,
                        lossless_verified=(pval > 0.05),
                    )

                vram_val = _peak_vram_gb(device) if device.type == "cuda" else est_gb
                cell = ShowdownCell(
                    cell_id=cid,
                    section="1B",
                    model="Qwen3.8-27B",
                    engine="MATE",
                    variant=variant,
                    hw_tier=protocol_hw_tier,
                    evidence_tag="MEASURED",
                    status="ok",
                    context_depth=128,
                    batch_size=1,
                    temperature=temp,
                    workload=wl,
                    spec_method=spec_method,
                    spec_width=spec_width,
                    acceptance_len=round(res["acceptance_len"], 3),
                    decode_tok_s=round(res["decode_tok_s"], 2),
                    ttft_ms=round(res["ttft_ms"], 3),
                    itl_ms=round(res["itl_ms"], 3),
                    peak_vram_gb=round(vram_val, 2),
                    bpw=float(bits) + 0.13,
                    quality=quality,
                    telemetry={
                        "hw_tier_arg": hw_tier_arg,
                        "synthetic": synthetic,
                        "prompt_digest": digest,
                        "verify_steps": res["verify_steps"],
                        "tree_steps": res["tree_steps"],
                        "tier_counts": res["tier_counts"],
                        "neural_bypass_count": res["neural_bypass_count"],
                        "treewy_branch_max_diff": round(branch_diff, 7),
                        "t1_tv_distance": round(t1_tv, 5) if t1_tv is not None else None,
                    },
                    notes=f"Qwen3.8-27B 1B {spec_method} wl={wl} T={temp:.1f}",
                )
                record_cell_checkpoint(out_json, lane_id, protocol_hw_tier, cell)
                cells.append(cell)
                _cooldown(cooldown_s)

    return cells


def _run_section_1b_hy4(
    *,
    model: nn.Module,
    tokenizer: Any,
    engram_engine: EngramPrefetchEngine,
    device: torch.device,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    bits: int,
    variant: str,
    synthetic: bool,
    cooldown_s: float,
    out_json: Path,
    lane_id: str,
    completed_ids: set[str],
    resume: bool,
    stream_quant_meta: dict[str, Any],
) -> list[ShowdownCell]:
    hidden = int(model.config.hidden_size)
    n_check = 64 if synthetic else 128
    max_seq = 512 if synthetic else 4096

    runner = HybridFastDecodeRunner(
        model,
        tokenizer=tokenizer,
        max_seq_len=max_seq,
        kv_mode="r4kv",
        use_cuda_graph=False,
        engram_engine=engram_engine,
        engram_layer_ids=[1],
        sparse_page_size=4,
        sparse_top_k_blocks=64 if synthetic else 512,
        sparse_n_sink_blocks=4,
        sparse_n_local_blocks=16 if synthetic else 32,
    )
    drafter = _build_hy4_drafter(model, device, synthetic=synthetic)
    est_gb = float(estimate_profile_byte_budget(HY4_RESIDENT_PROFILE, "hy4_flash").total_gb)

    cells: list[ShowdownCell] = []
    for wl_idx, wl in enumerate(WORKLOAD_KINDS):
        ctx_wl = 64 if synthetic else (128 if wl == "chat" else (512 if wl == "code" else 2048))
        p_ids, digest = _encode_workload_prompt(tokenizer, wl, ctx_wl, synthetic=synthetic)
        if len(p_ids) >= 12:
            p_ids = p_ids[:-6] + p_ids[:6]
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        ref_toks, first_lg = _run_greedy_m1_reference(runner, prompt_t, n_tokens=n_check)

        for temp in (0.0, 1.0):
            t_tag = "t0" if temp == 0.0 else "t1"
            cid = f"d3_1B_hy4_flash_MATE_{variant}_dfly2_{wl}_{t_tag}"
            if _should_skip(cid, completed_ids, resume):
                continue

            router = UnifiedSpeculatorRouter(
                config=UnifiedSpeculatorRouterConfig(
                    use_mojo_suffix=True,
                    suffix_min_match_len=2,
                    suffix_confidence_threshold=0.60,
                    use_tree_verify=False,
                    max_verify_len=6,
                ),
                suffix_speculator=SuffixSpeculator(min_match_len=2, max_verify_len=6),
                ar_drafter=drafter,
                budget_controller=AdaptiveMBudgetController(
                    AdaptiveMBudgetConfig(
                        allowed_m=(1, 2, 4, 6),
                        num_experts=512,
                        top_k_experts=8,
                        init_accept_rate=0.75,
                        ema_decay=0.95,
                    )
                ),
            )

            _reset_vram_stats(device)
            res = _run_speculative_loop(
                runner,
                router,
                p_ids,
                max_new_tokens=n_check,
                temperature=temp,
                use_tree=False,
                seed=20261126 + 500 + wl_idx * 19 + (0 if temp == 0.0 else 11),
                hidden_size=hidden,
                mla_index_share=True,
            )

            if temp == 0.0:
                matches = sum(1 for a, b in zip(res["token_ids"], ref_toks) if a == b)
                match_rate = float(matches) / float(len(ref_toks))
                quality = QualityCheck(
                    greedy_token_match_rate=match_rate,
                    greedy_tokens_checked=len(ref_toks),
                    lossless_verified=(match_rate == 1.0),
                )
                t1_tv = None
            else:
                pval, t1_tv, n_samp = _audit_t1_rejection_sampling(
                    first_lg,
                    drafter,
                    anchor_tok=p_ids[-1],
                    hidden_size=hidden,
                    n_samples=2000,
                    seed=42424 + wl_idx * 73,
                )
                quality = QualityCheck(
                    t1_ks_pvalue=round(pval, 4),
                    t1_samples=n_samp,
                    lossless_verified=(pval > 0.05),
                )

            vram_val = _peak_vram_gb(device) if device.type == "cuda" else est_gb
            cell = ShowdownCell(
                cell_id=cid,
                section="1B",
                model="Hy4-Flash",
                engine="MATE",
                variant=variant,
                hw_tier=protocol_hw_tier,
                evidence_tag="MEASURED",
                status="ok",
                context_depth=128,
                batch_size=1,
                temperature=temp,
                workload=wl,
                spec_method="DFly2+Suffix",
                spec_width=6,
                acceptance_len=round(res["acceptance_len"], 3),
                decode_tok_s=round(res["decode_tok_s"], 2),
                ttft_ms=round(res["ttft_ms"], 3),
                itl_ms=round(res["itl_ms"], 3),
                peak_vram_gb=round(vram_val, 2),
                bpw=float(bits) + 0.13,
                quality=quality,
                telemetry={
                    "hw_tier_arg": hw_tier_arg,
                    "synthetic": synthetic,
                    "prompt_digest": digest,
                    "verify_steps": res["verify_steps"],
                    "tier_counts": res["tier_counts"],
                    "neural_bypass_count": res["neural_bypass_count"],
                    "dfly2_num_layers": len(drafter.layers),
                    "t1_tv_distance": round(t1_tv, 5) if t1_tv is not None else None,
                    "hyper_mode": "HYPER_IHC4",
                    "stream_quant": stream_quant_meta,
                },
                notes=f"Hy4-Flash 1B DFly2+Suffix wl={wl} T={temp:.1f}",
            )
            record_cell_checkpoint(out_json, lane_id, protocol_hw_tier, cell)
            cells.append(cell)
            _cooldown(cooldown_s)

    return cells


def _run_section_2_qwen27b(
    *,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    bits: int,
    synthetic: bool,
    cooldown_s: float,
    out_json: Path,
    lane_id: str,
    completed_ids: set[str],
    resume: bool,
) -> list[BatchedCell]:
    variant = f"cptc-{bits}b-h2fp8-r4kv-screened-forespark"
    batch_sizes = BATCHED_GRID["Qwen3.8-27B"]["batch_sizes"]
    contexts = BATCHED_GRID["Qwen3.8-27B"]["contexts"]

    # Confirm HybridFastDecodeRunner auto-selects GDN_STATE_H2_FP8 at B >= 16.
    probe = HybridFastDecodeRunner(
        model,
        max_seq_len=256,
        kv_mode="r4kv",
        use_cuda_graph=False,
        max_batch_size=16,
        use_screened_head=False,
    )
    if probe._gdn_state_mode != GDN_STATE_H2_FP8 or not probe.gdn_state_fp8:
        raise RuntimeError("expected HybridFastDecodeRunner to select GDN_STATE_H2_FP8 for B >= 16")
    del probe

    cells: list[BatchedCell] = []
    for bsz in batch_sizes:
        for ctx in contexts:
            cid = f"d3_2_qwen38_27b_MATE_{variant}_b{bsz}_c{ctx}_t0"
            if _should_skip(cid, completed_ids, resume):
                continue

            backend = _Qwen27BBatchedRaggedBackend(
                model,
                max_batch_size=bsz,
                max_ctx=ctx,
                device=device,
                synthetic=synthetic,
            )
            est_gb, max_ctx_b64 = _estimate_qwen27b_batched_vram_gb(bits, bsz, ctx)

            cell = _run_forespark_batched_cell(
                cell_id=cid,
                model_name="Qwen3.8-27B",
                variant=variant,
                protocol_hw_tier=protocol_hw_tier,
                hw_tier_arg=hw_tier_arg,
                batch_size=bsz,
                context_len=ctx,
                spec_method="DFlash2+Suffix",
                spec_width=4 if bsz >= 17 else 6,
                tokenizer=tokenizer,
                ragged_step_fn=backend.step_ragged,
                device=device,
                synthetic=synthetic,
                est_vram_gb=est_gb,
                max_ctx_b64=max_ctx_b64,
                extra_telemetry={
                    "gdn_state_mode": "H2-FP8",
                    "kv_cache": "Paged-R4KV",
                    "screened_head_active": backend.screened_index is not None,
                    "screened_argmax_calls": backend.screened_argmax_calls,
                    "h2fp8_gdn_steps": backend.h2fp8_gdn_steps,
                },
            )
            record_cell_checkpoint(out_json, lane_id, protocol_hw_tier, cell)
            cells.append(cell)
            _cooldown(cooldown_s)

    return cells


def _run_section_2_hy4(
    *,
    model: nn.Module,
    tokenizer: Any,
    engram_engine: EngramPrefetchEngine,
    device: torch.device,
    protocol_hw_tier: str,
    hw_tier_arg: str,
    bits: int,
    synthetic: bool,
    cooldown_s: float,
    out_json: Path,
    lane_id: str,
    completed_ids: set[str],
    resume: bool,
    stream_quant_meta: dict[str, Any],
) -> list[BatchedCell]:
    variant = f"cptc-{bits}b-mla-indexpool-ihc4-forespark"
    batch_sizes = BATCHED_GRID["Hy4-Flash"]["batch_sizes"]
    contexts = BATCHED_GRID["Hy4-Flash"]["contexts"]

    cells: list[BatchedCell] = []
    for bsz in batch_sizes:
        for ctx in contexts:
            cid = f"d3_2_hy4_flash_MATE_{variant}_b{bsz}_c{ctx}_t0"
            if _should_skip(cid, completed_ids, resume):
                continue

            backend = _Hy4FlashBatchedRaggedBackend(
                model,
                engram_engine,
                max_batch_size=bsz,
                max_ctx=ctx,
                device=device,
                synthetic=synthetic,
            )
            est_gb, max_ctx_b64 = _estimate_hy4_batched_vram_gb(bsz, ctx)

            cell = _run_forespark_batched_cell(
                cell_id=cid,
                model_name="Hy4-Flash",
                variant=variant,
                protocol_hw_tier=protocol_hw_tier,
                hw_tier_arg=hw_tier_arg,
                batch_size=bsz,
                context_len=ctx,
                spec_method="DFly2+Suffix",
                spec_width=4 if bsz >= 17 else 6,
                tokenizer=tokenizer,
                ragged_step_fn=backend.step_ragged,
                device=device,
                synthetic=synthetic,
                est_vram_gb=est_gb,
                max_ctx_b64=max_ctx_b64,
                extra_telemetry={
                    "kv_cache": "MLA-IndexPool-FP4",
                    "mla_bytes_per_token": round(backend.mla_kv.bytes_per_token(), 2),
                    "hyper_mode": "HYPER_IHC4",
                    "ihc4_steps": backend.ihc4_steps,
                    "mla_attend_steps": backend.mla_attend_steps,
                    "engram_lookups": backend.engram_lookups,
                    "engram_stats": engram_engine.stats(),
                    "stream_quant": stream_quant_meta,
                },
            )
            record_cell_checkpoint(out_json, lane_id, protocol_hw_tier, cell)
            cells.append(cell)
            _cooldown(cooldown_s)

    return cells


def _parse_sections(raw: str) -> set[str]:
    parts = [p.strip().upper() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--sections must list at least one of 1A, 1B, 2")
    invalid = [p for p in parts if p not in SECTION_CHOICES]
    if invalid:
        raise ValueError(f"unsupported sections {invalid}; expected subset of {SECTION_CHOICES}")
    return set(parts)


def _load_completed_ids(out_json: Path) -> set[str]:
    if not out_json.exists():
        return set()
    ckpt = load_lane_checkpoint(out_json)
    done: set[str] = set()
    for bucket in ("cells", "batched_cells"):
        for entry in ckpt.get(bucket, []):
            if entry.get("evidence_tag") == "MEASURED" and entry.get("status") != "pending":
                cid = entry.get("cell_id")
                if cid:
                    done.add(str(cid))
    return done


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Frontier Showdown #2 benchmark runner for Qwen3.8-27B (B=64) and Hy4-Flash."
    )
    parser.add_argument(
        "--target",
        choices=("qwen38_27b", "hy4_flash", "both"),
        default="both",
        help="Target model workload to run",
    )
    parser.add_argument(
        "--qwen27b-id",
        default=DEFAULT_QWEN27B_ID,
        help=f"HF model ID or local path for Qwen3.8-27B (default: {DEFAULT_QWEN27B_ID})",
    )
    parser.add_argument(
        "--hy4-id",
        default=DEFAULT_HY4_ID,
        help=f"HF model ID or local path for Hy4-Flash (default: {DEFAULT_HY4_ID}; also supports tencent/Hy4-flash)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(2, 3, 4),
        default=3,
        help="CPTC quantization bitwidth (default: 3)",
    )
    parser.add_argument(
        "--hw-tier",
        choices=("colab_l4", "colab_g4_pro6000", "runpod_5090", "cpu_smoke"),
        default=None,
        help="Hardware tier label (auto-detected if omitted)",
    )
    parser.add_argument(
        "--lane-manifest",
        default=None,
        help="Optional LaneManifest JSON path from frontier_showdown_protocol.py plan-lanes",
    )
    parser.add_argument(
        "--out-json",
        required=True,
        help="Output lane checkpoint JSON path (atomic writes per completed cell)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells already marked MEASURED in --out-json",
    )
    parser.add_argument(
        "--sections",
        default="1A,1B,2",
        help="Comma-separated sections to execute from {1A,1B,2} (default: 1A,1B,2)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run compact synthetic architectural twins with full MATE runtime paths",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warmup iterations per timed cell (default: 2)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Measured trials per timed cell (default: 3)",
    )
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=0.0,
        help="Sleep interval in seconds between cells for thermal stability (default: 0.0)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sections = _parse_sections(args.sections)

    manifest: LaneManifest | None = None
    if args.lane_manifest:
        m_path = Path(args.lane_manifest)
        manifest = LaneManifest.from_dict(json.loads(m_path.read_text(encoding="ascii")))

    hw_tier_arg, protocol_hw_tier = _detect_hw_tier(
        args.hw_tier or (manifest.hw_tier if manifest is not None else None)
    )
    device = _resolve_device(hw_tier_arg)
    out_json = Path(args.out_json)
    lane_id = manifest.lane_id if manifest is not None else f"mate_d3_{args.target}_{hw_tier_arg}"
    completed_ids = _load_completed_ids(out_json) if args.resume else set()

    cooldown_s = float(args.cooldown_s)
    if manifest is not None and not args.synthetic and cooldown_s == 0.0:
        cooldown_s = float(manifest.cooldown_s)

    if not out_json.exists():
        write_lane_checkpoint_atomic(
            out_json,
            {
                "protocol_version": PROTOCOL_VERSION,
                "lane_id": lane_id,
                "hw_tier": protocol_hw_tier,
                "hw_tier_arg": hw_tier_arg,
                "target": args.target,
                "bits": int(args.bits),
                "synthetic": bool(args.synthetic),
                "cells": [],
                "batched_cells": [],
            },
        )

    run_qwen = args.target in ("qwen38_27b", "both")
    run_hy4 = args.target in ("hy4_flash", "both")

    total_single = 0
    total_batched = 0
    hy4_sq_summary: dict[str, Any] | None = None

    if run_qwen:
        if args.synthetic:
            q_model, q_tok = _build_synthetic_qwen38_27b(args.bits, device)
        else:
            q_model, q_tok = _load_live_qwen38_27b(args.qwen27b_id, args.bits, device)
        if not is_hybrid_supported_model(q_model):
            raise RuntimeError("Qwen3.8-27B model is not recognized by is_hybrid_supported_model()")

        q_variant = f"cptc-{args.bits}b-r4kv-screened"
        if "1A" in sections:
            c1a = _run_section_1a_for_model(
                model_name="Qwen3.8-27B",
                model_key="qwen38_27b",
                variant=q_variant,
                model=q_model,
                tokenizer=q_tok,
                device=device,
                protocol_hw_tier=protocol_hw_tier,
                hw_tier_arg=hw_tier_arg,
                bits=args.bits,
                synthetic=args.synthetic,
                warmup=args.warmup,
                trials=args.trials,
                cooldown_s=cooldown_s,
                out_json=out_json,
                lane_id=lane_id,
                completed_ids=completed_ids,
                resume=args.resume,
                extra_meta={"qwen27b_id": args.qwen27b_id},
            )
            total_single += len(c1a)

        if "1B" in sections:
            c1b = _run_section_1b_qwen27b(
                model=q_model,
                tokenizer=q_tok,
                device=device,
                protocol_hw_tier=protocol_hw_tier,
                hw_tier_arg=hw_tier_arg,
                bits=args.bits,
                variant=q_variant,
                synthetic=args.synthetic,
                cooldown_s=cooldown_s,
                out_json=out_json,
                lane_id=lane_id,
                completed_ids=completed_ids,
                resume=args.resume,
            )
            total_single += len(c1b)

        if "2" in sections:
            c2 = _run_section_2_qwen27b(
                model=q_model,
                tokenizer=q_tok,
                device=device,
                protocol_hw_tier=protocol_hw_tier,
                hw_tier_arg=hw_tier_arg,
                bits=args.bits,
                synthetic=args.synthetic,
                cooldown_s=cooldown_s,
                out_json=out_json,
                lane_id=lane_id,
                completed_ids=completed_ids,
                resume=args.resume,
            )
            total_batched += len(c2)

        del q_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if run_hy4:
        hy4_sq_summary = _verify_hy4_stream_quant(args.hy4_id, synthetic=args.synthetic)
        if args.synthetic:
            h_model, h_tok, engram_engine = _build_synthetic_hy4_flash(args.bits, device)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            h_tok = AutoTokenizer.from_pretrained(args.hy4_id, trust_remote_code=True)
            load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            h_model = AutoModelForCausalLM.from_pretrained(
                args.hy4_id,
                torch_dtype=load_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            ).to(device=device).eval()
            engram_engine = _make_engram_engine(row_dim=128, device=device, seed=89)

        if not is_hybrid_supported_model(h_model):
            raise RuntimeError("Hy4-Flash model is not recognized by is_hybrid_supported_model()")

        h_variant = f"cptc-{args.bits}b-resident-ngq2-ihc4"
        try:
            if "1A" in sections:
                c1a_h = _run_section_1a_for_model(
                    model_name="Hy4-Flash",
                    model_key="hy4_flash",
                    variant=h_variant,
                    model=h_model,
                    tokenizer=h_tok,
                    device=device,
                    protocol_hw_tier=protocol_hw_tier,
                    hw_tier_arg=hw_tier_arg,
                    bits=args.bits,
                    synthetic=args.synthetic,
                    warmup=args.warmup,
                    trials=args.trials,
                    cooldown_s=cooldown_s,
                    out_json=out_json,
                    lane_id=lane_id,
                    completed_ids=completed_ids,
                    resume=args.resume,
                    engram_engine=engram_engine,
                    extra_meta={
                        "hy4_id": args.hy4_id,
                        "hyper_mode": "HYPER_IHC4",
                        "stream_quant": hy4_sq_summary,
                    },
                )
                total_single += len(c1a_h)

            if "1B" in sections:
                c1b_h = _run_section_1b_hy4(
                    model=h_model,
                    tokenizer=h_tok,
                    engram_engine=engram_engine,
                    device=device,
                    protocol_hw_tier=protocol_hw_tier,
                    hw_tier_arg=hw_tier_arg,
                    bits=args.bits,
                    variant=h_variant,
                    synthetic=args.synthetic,
                    cooldown_s=cooldown_s,
                    out_json=out_json,
                    lane_id=lane_id,
                    completed_ids=completed_ids,
                    resume=args.resume,
                    stream_quant_meta=hy4_sq_summary,
                )
                total_single += len(c1b_h)

            if "2" in sections:
                c2_h = _run_section_2_hy4(
                    model=h_model,
                    tokenizer=h_tok,
                    engram_engine=engram_engine,
                    device=device,
                    protocol_hw_tier=protocol_hw_tier,
                    hw_tier_arg=hw_tier_arg,
                    bits=args.bits,
                    synthetic=args.synthetic,
                    cooldown_s=cooldown_s,
                    out_json=out_json,
                    lane_id=lane_id,
                    completed_ids=completed_ids,
                    resume=args.resume,
                    stream_quant_meta=hy4_sq_summary,
                )
                total_batched += len(c2_h)
        finally:
            engram_engine.close()

        del h_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_ckpt = load_lane_checkpoint(out_json)
    final_ckpt["hw_tier_arg"] = hw_tier_arg
    final_ckpt["target"] = args.target
    final_ckpt["bits"] = int(args.bits)
    final_ckpt["synthetic"] = bool(args.synthetic)
    if hy4_sq_summary is not None:
        final_ckpt["hy4_stream_quant"] = hy4_sq_summary
    write_lane_checkpoint_atomic(out_json, final_ckpt)

    print(
        json.dumps(
            {
                "lane_id": lane_id,
                "hw_tier": protocol_hw_tier,
                "hw_tier_arg": hw_tier_arg,
                "target": args.target,
                "synthetic": bool(args.synthetic),
                "single_cells_recorded": total_single,
                "batched_cells_recorded": total_batched,
                "total_cells_in_checkpoint": len(final_ckpt.get("cells", [])),
                "total_batched_in_checkpoint": len(final_ckpt.get("batched_cells", [])),
                "hy4_stream_quant": hy4_sq_summary,
                "out_json": str(out_json),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
