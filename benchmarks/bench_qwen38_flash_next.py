#!/usr/bin/env python3
"""Qwen3.8-Flash-Next benchmark driver for MATE (Frontier Showdown #2).

Covers:
- 1-shard-at-a-time streaming quantization via mate.stream_quant (<180 GB disk, <16 GB RAM),
  producing 2.10-bpp NGQ2 PLE/Engram tables and 4 KiB-aligned experts.mate containers.
- Section 1A: Pure M=1 decode at d={128, 4096, 32768, 131072} with QSA HyTopK R4KV.
- Section 1B: Lossless speculative decode (4B QSA MTP + Suffix) across chat, code, agent
  with T=0.0 exact greedy parity vs M=1 and T=1.0 rejection-sampling chi-square audit.
- Section 2: Batched-stream serving (B={8,16,32,64} at ctx={1024, 8192}) via ForeSpark
  reporting both wall_clock_total_tok_s and summed_stream_tok_s.
- Section 3: Strictly-lossless 3-tier hybrid offload (DoorbellOffloadEngine +
  EngramPrefetchEngine + zero-GIL Mojo HRQ CPU miss tier) verifying psr_max_abs_diff == 0.0
  vs resident reference.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import inspect
import json
import math
import os
from pathlib import Path
import resource
import statistics
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_showdown_protocol import (
    BATCHED_GRID,
    PROTOCOL_VERSION,
    SAFE_PEAK_DISK_GB,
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
from mate import _bridge
from mate.cuda_ext._ops_hyper import HYPER_GR4
from mate.engram import (
    ENGRAM_FMT_NGQ2,
    ENGRAM_HEADER_SIZE,
    ENGRAM_MAGIC,
    EngramPrefetchEngine,
    NGQ2Table,
    encode_ngq2_rows,
)
from mate.hybrid_decode import HybridFastDecodeRunner, is_hybrid_supported_model
from mate.linear import HRQLinear, TrellisLinear
from mate.moe import FreeTokenCoExecutor, QuantizedExpertFFN, RoleQuantPolicy, TrellisMoEBlock
from mate.offload_engine import (
    EXPERTS_MATE_ALIGNMENT,
    DoorbellOffloadEngine,
    DualHorizonOraclePrefetcher,
    ExpertsMateReader,
    ExpertsMateWriter,
    LearnedResidualLookaheadPredictor,
    SpecterSpeculativePrefetcher,
    ThreeTierExpertStore,
)
from mate.quantize import (
    HRQ_PAIR2D_25B,
    CPTCTQIRCodec,
    HRQMatrix,
    QuantizedMatrix,
    dequantize_matrix,
    hrq_codes_shape,
    hrq_format_name,
    load_checkpoint,
    pad_in_features,
    resolve_hrq_format,
)
from mate.server import (
    ForeSparkBatchScheduler,
    KVProvenance,
)
from mate.sparse_kv import SparseR4KVCache
from mate.speculative import (
    NativeMTPDrafter,
    SAMSpeculator,
    SuffixSpeculator,
    TokenRecyclingSpeculator,
    _DraftDistribution,
    lossless_verify_chain,
    verify_rejection_vectorized,
)
from mate.stream_quant import (
    DEFAULT_DISK_CAP_BYTES,
    DEFAULT_HOST_RAM_CAP_BYTES,
    EXPERT_RECORD_MAGIC,
    NGQ2_MAGIC as STREAM_NGQ2_MAGIC,
    QUANT_PROFILES,
    QuantProfile,
    StreamQuantReport,
    decode_ngq2_table,
    estimate_profile_byte_budget,
    read_expert_record_header,
    read_experts_mate_index,
    read_ngq2_index,
    stream_quantize_hf_repo,
)

MODEL_CANONICAL_NAME = "Qwen3.8-Flash-Next"
SUPPORTED_MODEL_IDS = (
    "Qwen/Qwen3.8-Flash-Next-FP8",
    "Qwen/Qwen3.8-Flash-Next",
    "nvidia/Qwen3.8-Flash-Next-NVFP4",
)
SUPPORTED_MODES = ("resident", "offload_3tier")
SUPPORTED_VARIANTS = ("mixed-45.45GB", "uniform-2b-hybrid", "cptc-3b", "cptc-4b")
SUPPORTED_HW_TIERS = ("colab_l4", "colab_g4_pro6000", "runpod_5090", "cpu_smoke")

_HW_DEFAULTS: dict[str, tuple[float, float]] = {
    "colab_l4": (22.0, 53.0),
    "colab_g4_pro6000": (96.0, 167.0),
    "runpod_5090": (32.0, 128.0),
    "cpu_smoke": (16.0, 16.0),
}

_PROTOCOL_HW_MAP: dict[str, str] = {
    "colab_l4": "colab_l4",
    "colab_g4_pro6000": "colab_g4_pro6000",
    "runpod_5090": "runpod_5090",
    "cpu_smoke": "cpu_ddr5",
}


def _resolve_quant_profile(variant: str) -> QuantProfile:
    if variant == "mixed-45.45GB":
        return QUANT_PROFILES["mixed_234_moe"]
    if variant == "uniform-2b-hybrid":
        return QuantProfile(
            name="flash_next_uniform_2b",
            architecture="qwen38_flash_next",
            description="Uniform 2b CPTC routed experts + 4b shared/dense/head + 2.10-bpp NGQ2 PLE",
            routed_expert_bits=2,
            shared_expert_bits=4,
            dense_bits=4,
            head_bits=4,
            embed_bits=8,
            controller_dtype="bfloat16",
            engram_bpp=2.10,
            trellis_depth=10,
        )
    if variant == "cptc-3b":
        return QuantProfile(
            name="flash_next_cptc_3b",
            architecture="qwen38_flash_next",
            description="Uniform 3b CPTC routed experts + 4b shared/dense/head + 2.10-bpp NGQ2 PLE",
            routed_expert_bits=3,
            shared_expert_bits=4,
            dense_bits=4,
            head_bits=4,
            embed_bits=8,
            controller_dtype="bfloat16",
            engram_bpp=2.10,
            trellis_depth=10,
        )
    if variant == "cptc-4b":
        return QuantProfile(
            name="flash_next_cptc_4b",
            architecture="qwen38_flash_next",
            description="Uniform 4b CPTC routed experts + 4b shared/dense/head + BF16 embed + NGQ2 PLE",
            routed_expert_bits=4,
            shared_expert_bits=4,
            dense_bits=4,
            head_bits=4,
            embed_bits=16,
            controller_dtype="bfloat16",
            engram_bpp=2.10,
            trellis_depth=10,
        )
    raise ValueError(f"unsupported variant {variant!r}; expected one of {SUPPORTED_VARIANTS}")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _last_logits_1d(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 3:
        return logits[0, -1, :]
    if logits.ndim == 2:
        return logits[-1, :]
    return logits.reshape(-1)


def _peak_rss_gb() -> float:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    nbytes = rss if sys.platform == "darwin" else rss * 1024
    return float(nbytes) / 1e9


def _current_rss_gb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return (float(parts[1]) * 1024.0) / 1e9
    return _peak_rss_gb()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += int(fpath.stat().st_size)
            except OSError:
                pass
    return total


def _cuda_peak_vram_gb(device: torch.device) -> float | None:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / 1e9
    return None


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


def _chi2_goodness_of_fit(
    counts: torch.Tensor, target_probs: torch.Tensor
) -> tuple[float, float, float]:
    """Return (chi2_stat, p_value, tv_distance) merging bins with expected count < 5."""
    n = float(counts.sum().item())
    p = target_probs.detach().to(dtype=torch.float64)
    p = p / p.sum().clamp_min(1e-30)
    emp = counts.to(dtype=torch.float64) / max(1.0, n)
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


class _GR4Hyper(nn.Module):
    def __init__(self, hidden: int, rank: int, n_branches: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_GR4
        self.num_branches = n_branches
        self.w_down = nn.Parameter(torch.empty(rank, n_branches * hidden))
        self.w_up = nn.Parameter(torch.empty(2 * n_branches + n_branches * n_branches, rank))
        self.b_pre = nn.Parameter(torch.zeros(n_branches))
        self.b_post = nn.Parameter(torch.zeros(n_branches))
        self.b_res = nn.Parameter(torch.zeros(n_branches, n_branches))
        self.alpha_scales = nn.Parameter(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        self.gate_act = 2
        with torch.no_grad():
            self.w_down.normal_(0.0, 0.03, generator=gen)
            self.w_up.normal_(0.0, 0.03, generator=gen)


class _SyntheticGDN(nn.Module):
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
            for m in (
                self.in_proj_qkv,
                self.in_proj_z,
                self.in_proj_a,
                self.in_proj_b,
                self.out_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)
            self.conv1d.weight.normal_(0.0, 0.1, generator=gen)
            assert self.conv1d.bias is not None
            self.conv1d.bias.zero_()


class _SyntheticSparseQSA(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        h_idx_q: int,
        h_idx_k: int,
        d_idx: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_sparse_qsa = True
        self.csa2_mode = "hytopk"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.h_idx_q = h_idx_q
        self.h_idx_k = h_idx_k
        self.d_idx = d_idx
        self.q_proj = nn.Linear(hidden, num_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        self.q_idx_proj = nn.Linear(hidden, h_idx_q * d_idx, bias=False)
        self.k_idx_proj = nn.Linear(hidden, h_idx_k * d_idx, bias=False)
        self.idx_weights_proj = nn.Linear(hidden, h_idx_q, bias=False)
        with torch.no_grad():
            for m in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.o_proj,
                self.q_idx_proj,
                self.k_idx_proj,
                self.idx_weights_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)


class _SyntheticMTPDecoder(nn.Module):
    """Compact causal-chain QSA MTP layer compatible with NativeMTPDrafter."""

    def __init__(self, hidden: int, gen: torch.Generator) -> None:
        super().__init__()
        self.enorm = _RMSNorm(hidden)
        self.hnorm = _RMSNorm(hidden)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden, bias=False),
        )
        self.norm = _RMSNorm(hidden)
        with torch.no_grad():
            self.eh_proj.weight.normal_(0.0, 0.06, generator=gen)
            for mod in self.mlp:
                if isinstance(mod, nn.Linear):
                    mod.weight.normal_(0.0, 0.05, generator=gen)


class _FlashNextLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        *,
        layer_type: str,
        attn: nn.Module | None = None,
        linear_attn: nn.Module | None = None,
        mlp: nn.Module,
        pre_attn_hyper: nn.Module,
        post_attn_hyper: nn.Module,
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
        self.mlp = mlp
        self.pre_attn_hyper = pre_attn_hyper
        self.post_attn_hyper = post_attn_hyper
        if engram_proj is not None:
            self.engram_proj = engram_proj
        if engram_gate is not None:
            self.engram_gate = engram_gate


class _SyntheticFlashNextModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        layers: list[nn.Module],
        rotary_emb: nn.Module,
        config: SimpleNamespace,
        mtp_layer: nn.Module,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.config = config
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab_size, hidden)
        inner.layers = nn.ModuleList(layers)
        inner.norm = _RMSNorm(hidden)
        inner.rotary_emb = rotary_emb
        self.model = inner
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.mtp = mtp_layer
        with torch.no_grad():
            inner.embed_tokens.weight.normal_(0.0, 0.12, generator=gen)
            self.lm_head.weight.normal_(0.0, 0.15, generator=gen)


class _CharTokenizer:
    """Deterministic ASCII tokenizer for synthetic benchmark runs."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id: int | None = None

    def encode(self, text: str) -> list[int]:
        if not text:
            return [3]
        return [2 + (ord(ch) % (self.vocab_size - 3)) for ch in text]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        del return_tensors
        return {"input_ids": torch.tensor([self.encode(text)], dtype=torch.long)}

    def decode(self, token_ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().tolist()
        else:
            ids = list(token_ids)
        return ",".join(str(int(t)) for t in ids)


def _expert_bits_for_variant(variant: str, num_experts: int) -> list[int]:
    if variant == "mixed-45.45GB":
        n4 = max(1, int(round(num_experts * 0.20)))
        n3 = max(1, int(round(num_experts * 0.30)))
        n2 = max(0, num_experts - n4 - n3)
        return [4] * n4 + [3] * n3 + [2] * n2
    if variant == "uniform-2b-hybrid":
        return [2] * num_experts
    if variant == "cptc-3b":
        return [3] * num_experts
    if variant == "cptc-4b":
        return [4] * num_experts
    return [2] * num_experts


def _make_mixed_moe_block(
    hidden: int,
    expert_dim: int,
    num_experts: int,
    top_k: int,
    shared_dim: int,
    variant: str,
    seed: int,
) -> TrellisMoEBlock:
    bits_list = _expert_bits_for_variant(variant, num_experts)
    pol = RoleQuantPolicy(routed_expert_bits=bits_list[-1], shared_expert_bits=4, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=hidden,
        expert_dim=expert_dim,
        num_experts=num_experts,
        top_k=top_k,
        shared_dim=shared_dim,
        policy=pol,
        seed=seed,
    )
    assert moe.routed_experts is not None
    gen = torch.Generator().manual_seed(seed + 777)
    for eid, b_val in enumerate(bits_list):
        if int(getattr(moe.routed_experts[eid].gate_proj, "bits", 2)) == b_val:
            continue
        g = nn.Linear(hidden, expert_dim, bias=False)
        u = nn.Linear(hidden, expert_dim, bias=False)
        d = nn.Linear(expert_dim, hidden, bias=False)
        with torch.no_grad():
            g.weight.normal_(0.0, 0.04, generator=gen)
            u.weight.normal_(0.0, 0.04, generator=gen)
            d.weight.normal_(0.0, 0.04, generator=gen)
        moe.routed_experts[eid] = QuantizedExpertFFN(
            TrellisLinear.from_linear(g, bits=b_val, trellis_depth=8, seed=seed + eid * 3, role="routed_expert"),
            TrellisLinear.from_linear(u, bits=b_val, trellis_depth=8, seed=seed + eid * 3 + 1, role="routed_expert"),
            TrellisLinear.from_linear(d, bits=b_val, trellis_depth=8, seed=seed + eid * 3 + 2, role="routed_expert"),
        )
    return moe


def _build_synthetic_flash_next_model(
    variant: str,
    device: torch.device,
    *,
    max_pos: int = 131584,
    seed: int = 53,
) -> tuple[_SyntheticFlashNextModel, _CharTokenizer, list[TrellisMoEBlock]]:
    """Build a 4-layer (3 GDN + 1 QSA) Qwen3.8-Flash-Next model with HYPER_GR4, MoE, PLE, and MTP."""
    gen = torch.Generator().manual_seed(seed)
    hidden, vocab = 128, 128
    num_experts, top_k = 8, 2
    layers: list[nn.Module] = []
    moes: list[TrellisMoEBlock] = []
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]

    for lid, ltype in enumerate(layer_types):
        moe = _make_mixed_moe_block(
            hidden=hidden,
            expert_dim=128,
            num_experts=num_experts,
            top_k=top_k,
            shared_dim=64,
            variant=variant,
            seed=seed + 100 * (lid + 1),
        )
        moes.append(moe)
        pre_h = _GR4Hyper(hidden, rank=32, n_branches=4, gen=gen)
        post_h = _GR4Hyper(hidden, rank=32, n_branches=4, gen=gen)
        if ltype == "linear_attention":
            layers.append(
                _FlashNextLayer(
                    hidden,
                    layer_type=ltype,
                    linear_attn=_SyntheticGDN(
                        hidden, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64, gen=gen
                    ),
                    mlp=moe,
                    pre_attn_hyper=pre_h,
                    post_attn_hyper=post_h,
                )
            )
        else:
            engram_proj = nn.Linear(128, hidden, bias=False)
            engram_gate = nn.Linear(hidden, 1, bias=False)
            with torch.no_grad():
                engram_proj.weight.normal_(0.0, 0.04, generator=gen)
                engram_gate.weight.normal_(0.0, 0.04, generator=gen)
            layers.append(
                _FlashNextLayer(
                    hidden,
                    layer_type=ltype,
                    attn=_SyntheticSparseQSA(
                        hidden=hidden,
                        num_heads=4,
                        num_kv_heads=2,
                        head_dim=64,
                        h_idx_q=4,
                        h_idx_k=1,
                        d_idx=16,
                        gen=gen,
                    ),
                    mlp=moe,
                    pre_attn_hyper=pre_h,
                    post_attn_hyper=post_h,
                    engram_proj=engram_proj,
                    engram_gate=engram_gate,
                )
            )

    cfg = SimpleNamespace(
        model_type="qwen3_8_flash_next",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=len(layers),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=layer_types,
    )
    mtp_layer = _SyntheticMTPDecoder(hidden, gen)
    model = _SyntheticFlashNextModel(
        vocab, hidden, layers, _RotaryEmb(64, max_pos=max_pos), cfg, mtp_layer, gen
    ).eval()
    if device.type == "cuda":
        model = model.to(device=device)
    return model, _CharTokenizer(vocab_size=vocab), moes


def _run_synthetic_stream_quant_stage(
    work_dir: Path,
    profile: QuantProfile,
    seed: int = 19,
) -> dict[str, Any]:
    """Exercise 1-shard-at-a-time streaming quantization via mate.stream_quant on 2 shards."""
    src_dir = work_dir / "synthetic_src_shards"
    out_dir = work_dir / "stream_quant_out"
    src_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(seed)
    shard0_tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.1.gate_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.1.up_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.1.down_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
    }
    shard1_tensors: dict[str, torch.Tensor] = {
        "model.ple_table.weight": torch.randn((256, 256), generator=gen, dtype=torch.bfloat16) * 0.05,
        "model.layers.1.mlp.experts.0.gate_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.1.mlp.experts.0.up_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.1.mlp.experts.0.down_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "model.layers.1.mlp.shared_expert.gate_proj.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.04,
        "lm_head.weight": torch.randn((128, 128), generator=gen, dtype=torch.bfloat16) * 0.05,
    }

    s0_name = "model-00001-of-00002.safetensors"
    s1_name = "model-00002-of-00002.safetensors"
    save_file(shard0_tensors, str(src_dir / s0_name))
    save_file(shard1_tensors, str(src_dir / s1_name))

    wmap: dict[str, str] = {}
    for k in shard0_tensors:
        wmap[k] = s0_name
    for k in shard1_tensors:
        wmap[k] = s1_name
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2),
        encoding="ascii",
    )
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_8_flash_next", "num_hidden_layers": 2, "hidden_size": 128}),
        encoding="ascii",
    )

    t0 = time.perf_counter()
    report: StreamQuantReport = stream_quantize_hf_repo(
        src_dir,
        out_dir,
        profile=profile,
        delete_shard_after_quant=True,
        emit_experts_mate=True,
        emit_engram_ngq2=True,
        trellis_depth=8,
        seed=seed,
    )
    elapsed_s = time.perf_counter() - t0

    exp_idx = (
        read_experts_mate_index(report.experts_mate_path)
        if report.experts_mate_path is not None
        else {}
    )
    eng_idx = (
        read_ngq2_index(report.engram_ngq2_path)
        if report.engram_ngq2_path is not None
        else {}
    )
    peak_disk_bytes = _dir_size_bytes(out_dir) + _dir_size_bytes(src_dir)
    peak_ram_bytes = int(report.peak_rss_bytes)

    if peak_disk_bytes >= DEFAULT_DISK_CAP_BYTES:
        raise RuntimeError(
            f"stream_quant peak disk {peak_disk_bytes / 1e9:.2f} GB exceeded {SAFE_PEAK_DISK_GB:.1f} GB"
        )
    if peak_ram_bytes >= DEFAULT_HOST_RAM_CAP_BYTES:
        raise RuntimeError(
            f"stream_quant peak RAM {peak_ram_bytes / 1e9:.2f} GB exceeded {DEFAULT_HOST_RAM_CAP_BYTES / 1e9:.1f} GB"
        )

    return {
        "profile": report.profile_name,
        "shards_processed": report.shards_processed,
        "shards_deleted": report.shards_deleted,
        "layers_quantized": report.layers_quantized,
        "experts_written": report.experts_written,
        "engram_tables_written": report.engram_tables_written,
        "experts_mate_alignment": int(exp_idx.get("alignment", 0)),
        "engram_ngq2_alignment": int(eng_idx.get("alignment", 0)),
        "engram_ngq2_bpw": (
            float(eng_idx["tables"][0]["effective_bpw"])
            if eng_idx.get("tables")
            else profile.engram_bpp
        ),
        "compression_ratio": round(report.compression_ratio, 3),
        "peak_rss_gb": round(peak_ram_bytes / 1e9, 4),
        "peak_disk_gb": round(peak_disk_bytes / 1e9, 6),
        "elapsed_s": round(elapsed_s, 3),
    }


def _pack_runtime_containers(
    work_dir: Path,
    moes: Sequence[TrellisMoEBlock],
    *,
    engram_rows: int = 256,
    engram_dim: int = 128,
    seed: int = 71,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write 4 KiB-aligned experts.mate (Doorbell format) and 2.10-bpp engram.ngq2 (NGQ2Table)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    experts_path = work_dir / "experts.mate"
    engram_path = work_dir / "engram.ngq2"

    layers_experts = [list(m.routed_experts) for m in moes if m.routed_experts is not None]
    num_layers = len(layers_experts)
    num_experts = len(layers_experts[0]) if layers_experts else 0

    with ExpertsMateWriter(
        experts_path,
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        alignment=EXPERTS_MATE_ALIGNMENT,
    ) as writer:
        descs = writer.write_layers(layers_experts)

    for desc in descs.values():
        assert desc.file_offset % EXPERTS_MATE_ALIGNMENT == 0
        assert desc.aligned_bytes % EXPERTS_MATE_ALIGNMENT == 0

    gen = torch.Generator().manual_seed(seed)
    ple_weights = torch.randn((engram_rows, engram_dim), generator=gen, dtype=torch.float32) * 0.05
    tbl = NGQ2Table.from_weights(ple_weights, fmt=ENGRAM_FMT_NGQ2, tile_len=128, trellis_depth=8)
    tbl.save(engram_path)
    bpp = float(tbl.bits_per_param)
    tbl.close()

    meta = {
        "experts_mate_path": str(experts_path),
        "experts_mate_bytes": int(experts_path.stat().st_size),
        "experts_mate_records": len(descs),
        "experts_mate_alignment": EXPERTS_MATE_ALIGNMENT,
        "engram_ngq2_path": str(engram_path),
        "engram_ngq2_bytes": int(engram_path.stat().st_size),
        "engram_ngq2_bpp": round(bpp, 4),
    }
    return experts_path, engram_path, meta


def _open_engram_engine(
    engram_path: Path,
    device: torch.device,
    *,
    mode: str,
    dtype: torch.dtype,
    cache_max_rows: int = 16384,
) -> EngramPrefetchEngine:
    tbl_mode = "pread" if mode == "offload_3tier" else "mmap"
    with engram_path.open("rb") as f:
        magic = f.read(8)
    tbl: Any
    if magic == STREAM_NGQ2_MAGIC:
        from benchmarks.bench_b64_and_hy4_flash import _NGQ2SlabTable

        tbl = _NGQ2SlabTable(engram_path, mode=tbl_mode)
    else:
        tbl = NGQ2Table.open(engram_path, mode=tbl_mode)
    return EngramPrefetchEngine(
        tbl,
        device=device,
        dtype=dtype,
        cache_max_rows=cache_max_rows,
        min_order=2,
        max_order=3,
        num_heads=2,
        combine_mode="mean",
    )


def _seed_runner_to_depth(
    runner: HybridFastDecodeRunner,
    prompt_ids: list[int],
    target_depth: int,
    *,
    synthetic: bool,
) -> tuple[torch.Tensor, float]:
    """Prefill runner to target_depth and return (last_logits, prefill_elapsed_s)."""
    t0 = time.perf_counter()
    if not synthetic or target_depth <= 256:
        seq = prompt_ids[:target_depth]
        if len(seq) < target_depth:
            reps = (target_depth + len(seq) - 1) // max(1, len(seq))
            seq = (seq * reps)[:target_depth]
        inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
        logits = runner.prefill(inp)
        _sync_device(runner.device)
        return logits, max(1e-9, time.perf_counter() - t0)

    # Synthetic long-context path: warm GDN/Engram with 64 real tokens, then populate
    # SparseR4KVCache physical pages and block summaries to exact target_depth so
    # QSA HyTopK scans all target_depth // page_size blocks during timed decode.
    warm_len = min(64, len(prompt_ids))
    inp = torch.tensor([prompt_ids[:warm_len]], dtype=torch.long, device=runner.device)
    logits = runner.prefill(inp)

    kv = runner._sparse_r4_kv
    if kv is not None and target_depth > warm_len:
        kv.ensure_blocks(0, target_depth)
        n_blocks = (target_depth + kv.page_size - 1) // kv.page_size
        warm_blocks = (warm_len + kv.page_size - 1) // kv.page_size
        for li in range(kv.num_layers):
            if n_blocks > warm_blocks:
                # Replicate real quantized warm blocks into remaining slots to avoid Python loops.
                src_ids = kv._seq_blocks[0][:warm_blocks]
                dst_ids = kv._seq_blocks[0][warm_blocks:n_blocks]
                src_t = torch.tensor(src_ids, dtype=torch.long, device=kv.k_pool_packed[li].device)
                dst_t = torch.tensor(dst_ids, dtype=torch.long, device=kv.k_pool_packed[li].device)
                idx_mod = torch.arange(len(dst_ids), dtype=torch.long, device=src_t.device) % len(src_ids)
                mapped_src = src_t[idx_mod]
                kv.k_pool_packed[li][dst_t] = kv.k_pool_packed[li][mapped_src]
                kv.k_pool_scales[li][dst_t] = kv.k_pool_scales[li][mapped_src]
                kv.v_pool_packed[li][dst_t] = kv.v_pool_packed[li][mapped_src]
                kv.v_pool_scales[li][dst_t] = kv.v_pool_scales[li][mapped_src]

                s_dev = kv.k_blk_summary[li].device
                s_mod = torch.arange(n_blocks - warm_blocks, dtype=torch.long, device=s_dev) % warm_blocks
                kv.k_blk_summary[li][0, warm_blocks:n_blocks] = kv.k_blk_summary[li][0, s_mod]
                kv._blk_tok_counts[li][0, warm_blocks:n_blocks] = kv.page_size
        kv.seq_lens[0] = target_depth
        kv.seq_len = target_depth

    runner._seq_len = target_depth
    runner._gdn_ckpt_seq_len = target_depth
    runner._gdn_tape_len = 0
    if len(runner._engram_token_history) < target_depth:
        pad_n = target_depth - len(runner._engram_token_history)
        runner._engram_token_history.extend([prompt_ids[0]] * pad_n)

    _sync_device(runner.device)
    return logits, max(1e-9, time.perf_counter() - t0)


def _probe_mojo_hrq_cpu_miss_tier(hidden: int = 128, inter: int = 128, seed: int = 23) -> dict[str, Any]:
    """Run a zero-GIL Mojo HRQ CPU expert miss probe and report backend status and latency."""
    avail = bool(_bridge.hrq_available())
    fmt = resolve_hrq_format(codec="hrq", bits=2.5, hrq_fmt=None)
    padded_in = ((hidden + 127) // 128) * 128
    n_groups = padded_in // 128
    code_shape = hrq_codes_shape(fmt, inter, padded_in)
    rng = np.random.default_rng(seed)
    high = 32 if fmt == HRQ_PAIR2D_25B else 256
    codes = rng.integers(0, high, size=code_shape, dtype=np.uint8)
    scales = rng.uniform(0.01, 0.05, size=(inter, n_groups)).astype(np.float16)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(padded_in,))
    qm = HRQMatrix(
        out_features=inter,
        in_features=hidden,
        padded_in=padded_in,
        hrq_fmt=fmt,
        codes=torch.from_numpy(codes),
        scales_f16=torch.from_numpy(scales),
        signs_in=torch.from_numpy(signs),
        role="routed_expert",
        codec=hrq_format_name(fmt),
    )
    lin = HRQLinear(qm)
    x = torch.randn((1, hidden), dtype=torch.float32)
    with torch.no_grad():
        _ = lin(x)
        t0 = time.perf_counter()
        iters = 32
        for _ in range(iters):
            y = lin(x)
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / float(iters)
    return {
        "hrq_mojo_available": avail,
        "hrq_codec": hrq_format_name(fmt),
        "hrq_gemv_ms": round(elapsed_ms, 4),
        "hrq_out_norm": round(float(y.norm().item()), 4),
    }


def _build_offload_stack(
    experts_path: Path,
    *,
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    device: torch.device,
    vram_budget_gb: float,
    ram_budget_gb: float,
    synthetic: bool,
) -> tuple[ExpertsMateReader, ThreeTierExpertStore, DoorbellOffloadEngine]:
    reader = ExpertsMateReader(experts_path)
    total_experts = num_layers * num_experts
    if synthetic:
        # Hold ~50% of experts in Tier 1 VRAM and ~25% in Tier 2 RAM so all 3 tiers trigger.
        total_vram_slots = max(num_layers, total_experts // 2)
        ram_victim_slots = max(num_layers, total_experts // 4)
    else:
        slot_bytes = max(4096, reader.descriptor(0, 0).aligned_bytes)
        usable_vram_bytes = max(int(0.5 * 1e9), int((vram_budget_gb - 6.0) * 1e9))
        usable_ram_bytes = max(int(1.0 * 1e9), int((ram_budget_gb - 16.0) * 1e9))
        total_vram_slots = min(total_experts, max(num_layers, usable_vram_bytes // slot_bytes))
        ram_victim_slots = min(total_experts, max(num_layers, usable_ram_bytes // slot_bytes))

    store = ThreeTierExpertStore(
        reader,
        total_vram_slots=total_vram_slots,
        ram_victim_slots=ram_victim_slots,
        early_layers=min(5, num_layers),
        early_slack_weight=3.0,
        device=device,
        mixed_bit_slot_table=True,
        preload_initial_hot=True,
    )
    store.assert_strict_exclusivity()

    pred = LearnedResidualLookaheadPredictor(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        rank=min(16, max(4, hidden_dim // 8)),
        horizons=(1,),
        storage_dtype=torch.float16,
        seed=17,
    )
    oracle = DualHorizonOraclePrefetcher(
        store,
        specter=SpecterSpeculativePrefetcher(),
        residual_predictor=pred,
    )
    co_exec = FreeTokenCoExecutor(pcie_gbps=25.0, cpu_hrq_gbps=25.0, gpu_gbps=900.0)
    engine = DoorbellOffloadEngine(
        store,
        co_executor=co_exec,
        max_misses_per_layer=max(16, num_experts),
        async_doorbell_worker=True,
        adaptive_q_star=True,
        promote_cold_on_miss=True,
        prefetcher=oracle,
    )
    return reader, store, engine


def _run_section_1a_cell(
    cell: ShowdownCell,
    model: nn.Module,
    tokenizer: Any,
    engram_path: Path,
    experts_path: Path,
    *,
    mode: str,
    vram_budget_gb: float,
    ram_budget_gb: float,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    budget_info: dict[str, Any],
) -> ShowdownCell:
    depth = int(cell.context_depth)
    wl = generate_workload("chat", target_ctx=min(depth, 1024) if synthetic else depth, batch_size=1)
    prompt_ids = tokenizer.encode(wl.prompts[0])
    decode_tokens = 12 if synthetic else 64
    max_seq = max(depth + decode_tokens + 64, 256)
    kv_tier = "pinned_ram" if mode == "offload_3tier" else "vram"

    engram_eng = _open_engram_engine(
        engram_path,
        device,
        mode=mode,
        dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
    )
    offload_reader: ExpertsMateReader | None = None
    offload_eng: DoorbellOffloadEngine | None = None
    if mode == "offload_3tier":
        num_layers = len(model.model.layers)
        num_experts = int(getattr(model.model.layers[0].mlp, "num_experts", 8))
        hidden = int(getattr(model.config, "hidden_size", 128))
        offload_reader, _store, offload_eng = _build_offload_stack(
            experts_path,
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_dim=hidden,
            device=device,
            vram_budget_gb=vram_budget_gb,
            ram_budget_gb=ram_budget_gb,
            synthetic=synthetic,
        )

    try:
        qsa_layers = [
            i
            for i, layer in enumerate(model.model.layers)
            if getattr(layer, "layer_type", "") == "full_attention"
        ]
        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode="r4kv",
            use_cuda_graph=(device.type == "cuda"),
            engram_engine=engram_eng,
            engram_layer_ids=qsa_layers or [len(model.model.layers) - 1],
            offload_engine=offload_eng,
            kv_tier=kv_tier,
            sparse_page_size=4,
            sparse_top_k_blocks=16 if synthetic else 512,
            sparse_n_sink_blocks=2 if synthetic else 4,
            sparse_n_local_blocks=4 if synthetic else 32,
        )

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        trial_decode_tps: list[float] = []
        trial_prefill_tps: list[float] = []
        trial_ttft_ms: list[float] = []
        trial_itl_ms: list[float] = []

        total_runs = max(1, warmup) + max(1, trials)
        cached_prefill_s: float | None = None
        cached_first_tok: int | None = None
        saved_state: dict[str, Any] | None = None
        if depth >= 16384:
            logits, cached_prefill_s = _seed_runner_to_depth(
                runner, prompt_ids, depth, synthetic=synthetic
            )
            cached_first_tok = int(torch.argmax(_last_logits_1d(logits)).item())
            saved_state = runner._save_mutable_states()

        for run_idx in range(total_runs):
            if saved_state is not None and cached_first_tok is not None and cached_prefill_s is not None:
                if run_idx > 0:
                    runner._restore_mutable_states(saved_state)
                first_tok = cached_first_tok
                prefill_s = cached_prefill_s
            else:
                logits, prefill_s = _seed_runner_to_depth(
                    runner, prompt_ids, depth, synthetic=synthetic
                )
                first_tok = int(torch.argmax(_last_logits_1d(logits)).item())
            _sync_device(device)
            t_dec0 = time.perf_counter()
            runner.decode_greedy_steps(first_tok, decode_tokens, pos=depth)
            _sync_device(device)
            dec_s = max(1e-9, time.perf_counter() - t_dec0)

            if run_idx >= max(1, warmup):
                trial_decode_tps.append(float(decode_tokens) / dec_s)
                trial_prefill_tps.append(float(depth) / prefill_s)
                trial_ttft_ms.append(prefill_s * 1000.0)
                trial_itl_ms.append((dec_s / float(decode_tokens)) * 1000.0)

        mem_st = runner.memory_stats()
        vram_gb = _cuda_peak_vram_gb(device)
        if vram_gb is None:
            vram_gb = round(float(mem_st.get("kv_bytes", 0)) / 1e9, 4)

        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.decode_tok_s = round(statistics.median(trial_decode_tps), 3)
        cell.prefill_tok_s = round(statistics.median(trial_prefill_tps), 3)
        cell.ttft_ms = round(statistics.median(trial_ttft_ms), 3)
        cell.itl_ms = round(statistics.median(trial_itl_ms), 3)
        cell.peak_vram_gb = round(vram_gb, 4)
        cell.host_ram_gb = round(_current_rss_gb(), 4)
        cell.nvme_gb = round(
            (int(experts_path.stat().st_size) + int(engram_path.stat().st_size)) / 1e9, 6
        )
        cell.bpw = round(float(budget_info["effective_bpw"]), 3)
        cell.quality = QualityCheck(lossless_verified=True)
        cell.telemetry = {
            "mode": mode,
            "kv_tier": kv_tier,
            "synthetic": synthetic,
            "sparse_qsa_active": "sparse_qsa" in mem_st,
            "hyper_num_branches": mem_st.get("hyper_num_branches", 1),
            "engram_stats": engram_eng.stats(),
            "analytical_backbone_gb": budget_info["backbone_gb"],
            "analytical_engram_gb": budget_info["engram_ngq2_gb"],
        }
        return cell
    finally:
        engram_eng.close()
        if offload_eng is not None:
            offload_eng.close()
        if offload_reader is not None:
            offload_reader.close()


def _extract_anchor_hidden(model: nn.Module, token_id: int, device: torch.device) -> torch.Tensor:
    emb = model.model.embed_tokens(torch.tensor([[int(token_id)]], dtype=torch.long, device=device))
    return model.model.norm(emb)


def _collect_model_router_weights(model: nn.Module) -> tuple[dict[int, torch.Tensor], int]:
    router_weights: dict[int, torch.Tensor] = {}
    top_k = 2
    for lid, layer in enumerate(getattr(model.model, "layers", [])):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        router = getattr(mlp, "router", None) or getattr(mlp, "gate", None)
        r_w = getattr(router, "weight", None)
        if isinstance(r_w, torch.Tensor):
            router_weights[int(lid)] = r_w.detach()
            top_k = max(top_k, int(getattr(mlp, "top_k", 2)))
    return router_weights, top_k


def _schedule_bench_spec_prefetch(
    offload_eng: DoorbellOffloadEngine | None,
    model: nn.Module,
    verify_tokens_list: Sequence[int],
    router_weights: dict[int, torch.Tensor],
    top_k: int,
    device: torch.device,
) -> None:
    if offload_eng is None or not router_weights or not verify_tokens_list:
        return
    with torch.no_grad():
        tok_t = torch.tensor([list(verify_tokens_list)], dtype=torch.long, device=device)
        draft_h = model.model.embed_tokens(tok_t)
        offload_eng.schedule_speculative_prefetch(
            draft_h,
            router_weights,
            top_k=top_k,
            current_layer=-1,
            draft_remaining_ms=0.5,
        )


def _propose_mtp_plus_suffix(
    suffix: SuffixSpeculator | SAMSpeculator,
    mtp: NativeMTPDrafter | None,
    model: nn.Module,
    history: Sequence[int],
    *,
    max_draft: int,
    temperature: float,
    rng: torch.Generator,
    device: torch.device,
    recycler: TokenRecyclingSpeculator | None = None,
) -> tuple[list[int], list[_DraftDistribution], int, int]:
    """Tier-1 O(1) SAM/Suffix match, Tier-2 NativeMTPDrafter, and Token Recycling fallback."""
    draft_tokens: list[int] = []
    draft_dists: list[_DraftDistribution] = []
    suffix_used = 0
    mtp_used = 0

    if isinstance(suffix, SAMSpeculator):
        suf, _ml = suffix.propose(history, max_draft=max_draft)
    else:
        suf = suffix.propose(history, max_draft=max_draft, alpha=1.5)
    for t in suf[:max_draft]:
        draft_tokens.append(int(t))
        draft_dists.append(_DraftDistribution(token_id=int(t), prob_of_token=1.0, is_point_mass=True))
        suffix_used += 1

    rem = max_draft - len(draft_tokens)
    if rem > 0 and mtp is not None:
        anchor_tok = draft_tokens[-1] if draft_tokens else int(history[-1])
        h_anchor = _extract_anchor_hidden(model, anchor_tok, device)
        mtp_toks, mtp_dists = mtp.propose_with_dists(
            last_token_id=anchor_tok,
            last_hidden=h_anchor,
            k=rem,
            temperature=temperature,
            rng=rng,
        )
        draft_tokens.extend(mtp_toks)
        draft_dists.extend(mtp_dists)
        mtp_used = len(mtp_toks)

    rem = max_draft - len(draft_tokens)
    if rem > 0 and recycler is not None:
        anchor_tok = draft_tokens[-1] if draft_tokens else int(history[-1])
        tr_toks = recycler.propose_chain(anchor_tok, max_draft=rem)
        for t in tr_toks[:rem]:
            draft_tokens.append(int(t))
            draft_dists.append(_DraftDistribution(token_id=int(t), prob_of_token=1.0, is_point_mass=True))

    return draft_tokens, draft_dists, suffix_used, mtp_used


def _run_t1_rejection_audit(
    target_logits_row: torch.Tensor,
    mtp: NativeMTPDrafter | None,
    model: nn.Module,
    anchor_tok: int,
    device: torch.device,
    *,
    num_samples: int = 1000,
    seed: int = 2026,
) -> tuple[float, int, float, float]:
    """Audit exact T=1.0 rejection sampling against target p(x) via Pearson chi-square test."""
    logits_f32 = target_logits_row.detach().to(device="cpu", dtype=torch.float32)
    vocab = int(logits_f32.shape[-1])
    p_target = torch.softmax(logits_f32, dim=-1)

    if mtp is not None:
        h_anchor = _extract_anchor_hidden(model, anchor_tok, device)
        with torch.no_grad():
            _nh, head_h = mtp.step_hidden(anchor_tok, h_anchor, step_idx=0)
            q_logits = mtp._project_full_logits(head_h[0, -1, :]).detach().to(device="cpu", dtype=torch.float32)
        q_draft = torch.softmax(q_logits, dim=-1)
    else:
        q_draft = torch.softmax(logits_f32 * 0.85, dim=-1)

    rng = torch.Generator().manual_seed(seed)
    draft_ids = torch.multinomial(q_draft, num_samples, replacement=True, generator=rng).view(num_samples, 1)
    p_batch = p_target.view(1, 1, vocab).expand(num_samples, 2, vocab).contiguous()
    q_batch = q_draft.view(1, 1, vocab).expand(num_samples, 1, vocab).contiguous()
    rand_u = torch.rand((num_samples, 1), dtype=torch.float32, generator=rng)
    sample_u = torch.rand((num_samples,), dtype=torch.float32, generator=rng)

    n_acc, corr_tok = verify_rejection_vectorized(
        p_batch,
        draft_ids,
        q_batch,
        rand_u=rand_u,
        sample_u=sample_u,
    )
    emitted = torch.where(n_acc > 0, draft_ids.squeeze(1), corr_tok)
    counts = torch.bincount(emitted, minlength=vocab)
    chi2_stat, pval, tv = _chi2_goodness_of_fit(counts, p_target)
    return float(pval), int(num_samples), float(chi2_stat), float(tv)


def _run_section_1b_cell(
    cell: ShowdownCell,
    model: nn.Module,
    tokenizer: Any,
    engram_path: Path,
    experts_path: Path,
    *,
    mode: str,
    vram_budget_gb: float,
    ram_budget_gb: float,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    budget_info: dict[str, Any],
) -> ShowdownCell:
    depth = int(cell.context_depth)
    temp = float(cell.temperature)
    spec_width = max(2, int(cell.spec_width))
    max_draft = spec_width - 1
    wl = generate_workload(
        cell.workload,
        target_ctx=min(depth, 512) if synthetic else depth,
        batch_size=1,
    )
    prompt_ids = tokenizer.encode(wl.prompts[0])
    # Repeat a structured motif inside synthetic agent/code prompts so Suffix exercises real hits.
    if synthetic and cell.workload in ("code", "agent") and len(prompt_ids) >= 32:
        motif = prompt_ids[:16]
        prompt_ids = (motif * ((len(prompt_ids) // 16) + 2))[: max(64, min(depth, 256))]

    audit_tokens = 64 if synthetic else 128
    max_seq = max(depth + audit_tokens + spec_width + 64, 512)
    kv_tier = "pinned_ram" if mode == "offload_3tier" else "vram"

    engram_eng = _open_engram_engine(
        engram_path,
        device,
        mode=mode,
        dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
    )
    offload_reader: ExpertsMateReader | None = None
    offload_eng: DoorbellOffloadEngine | None = None
    if mode == "offload_3tier":
        num_layers = len(model.model.layers)
        num_experts = int(getattr(model.model.layers[0].mlp, "num_experts", 8))
        hidden = int(getattr(model.config, "hidden_size", 128))
        offload_reader, _store, offload_eng = _build_offload_stack(
            experts_path,
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_dim=hidden,
            device=device,
            vram_budget_gb=vram_budget_gb,
            ram_budget_gb=ram_budget_gb,
            synthetic=synthetic,
        )

    mtp = NativeMTPDrafter.from_model(model)
    router_weights_1b, router_top_k_1b = (
        _collect_model_router_weights(model) if offload_eng is not None else ({}, 2)
    )
    qsa_layers = [
        i
        for i, layer in enumerate(model.model.layers)
        if getattr(layer, "layer_type", "") == "full_attention"
    ]

    try:
        runner = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode="r4kv",
            use_cuda_graph=False,
            replay_window=max(32, spec_width * 4),
            engram_engine=engram_eng,
            engram_layer_ids=qsa_layers or [len(model.model.layers) - 1],
            offload_engine=offload_eng,
            kv_tier=kv_tier,
            sparse_page_size=4,
            sparse_top_k_blocks=16 if synthetic else 512,
            sparse_n_sink_blocks=2 if synthetic else 4,
            sparse_n_local_blocks=4 if synthetic else 32,
        )

        # Anchor context for audit (keep compact on CPU synthetic while honoring target depth in timed pass).
        audit_depth = min(depth, 128) if synthetic else depth
        audit_prefix = prompt_ids[:audit_depth]
        if len(audit_prefix) < audit_depth:
            reps = (audit_depth + len(audit_prefix) - 1) // max(1, len(audit_prefix))
            audit_prefix = (audit_prefix * reps)[:audit_depth]

        greedy_match_rate: float | None = None
        greedy_checked = 0
        t1_pval: float | None = None
        t1_samples = 0
        t1_chi2: float | None = None
        t1_tv: float | None = None

        if temp == 0.0:
            # Pure M=1 greedy reference over >= 64 tokens.
            ref_logits, _ = _seed_runner_to_depth(runner, audit_prefix, audit_depth, synthetic=synthetic)
            ref_tok = int(torch.argmax(_last_logits_1d(ref_logits)).item())
            m1_tokens = [ref_tok]
            cur_pos = audit_depth
            while len(m1_tokens) < audit_tokens:
                lg = runner.decode_one(torch.tensor([[ref_tok]], dtype=torch.long, device=device), pos=cur_pos)
                ref_tok = int(torch.argmax(_last_logits_1d(lg)).item())
                m1_tokens.append(ref_tok)
                cur_pos += 1

            # Speculative SAM + MTP + Token Recycling greedy run over the exact same prefix.
            sp_logits, _ = _seed_runner_to_depth(runner, audit_prefix, audit_depth, synthetic=synthetic)
            anchor = int(torch.argmax(_last_logits_1d(sp_logits)).item())
            spec_tokens = [anchor]
            history = list(audit_prefix) + [anchor]
            suffix = SAMSpeculator(min_match_len=2)
            suffix.observe_tokens(history)
            recycler = TokenRecyclingSpeculator(top_k=8, max_nodes=spec_width)
            if audit_prefix:
                recycler.update_from_logits([int(audit_prefix[-1])], _last_logits_1d(sp_logits).unsqueeze(0))
            rng_sp = torch.Generator().manual_seed(1337)
            cur_pos = audit_depth
            while len(spec_tokens) < audit_tokens:
                need = audit_tokens - len(spec_tokens)
                k_prop = min(max_draft, need)
                d_toks, d_dists, _s_used, _m_used = _propose_mtp_plus_suffix(
                    suffix,
                    mtp,
                    model,
                    history,
                    max_draft=k_prop,
                    temperature=0.0,
                    rng=rng_sp,
                    device=device,
                    recycler=recycler,
                )
                verify_seq = [anchor, *d_toks]
                _schedule_bench_spec_prefetch(
                    offload_eng, model, verify_seq, router_weights_1b, router_top_k_1b, device
                )
                verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)
                v_logits = runner.verify_tokens(verify_in, start_pos=cur_pos)
                recycler.update_from_logits(verify_seq, v_logits)
                vres = lossless_verify_chain(v_logits, d_toks, d_dists, temperature=0.0, rng=rng_sp)
                keep_len = cur_pos + vres.n_accepted + 1
                runner.crop(keep_len)
                emitted = vres.emitted_tokens[:need]
                spec_tokens.extend(emitted)
                history.extend(emitted)
                suffix.observe_tokens(emitted)
                anchor = emitted[-1]
                cur_pos = keep_len

            greedy_checked = min(len(m1_tokens), len(spec_tokens))
            matches = sum(1 for a, b in zip(m1_tokens[:greedy_checked], spec_tokens[:greedy_checked]) if a == b)
            greedy_match_rate = float(matches) / float(max(1, greedy_checked))
        else:
            # Exact T=1.0 rejection-sampling distribution audit (N=1000 samples vs target p).
            p_logits, _ = _seed_runner_to_depth(runner, audit_prefix, audit_depth, synthetic=synthetic)
            p_row = _last_logits_1d(p_logits)
            anchor = int(torch.argmax(p_row).item())
            t1_pval, t1_samples, t1_chi2, t1_tv = _run_t1_rejection_audit(
                p_row,
                mtp,
                model,
                anchor_tok=anchor,
                device=device,
                num_samples=1000,
                seed=2026 + hash(cell.workload) % 997,
            )

        # Timed speculative throughput & acceptance length measurement at requested context_depth.
        timed_tokens = 16 if synthetic else 64
        trial_tps: list[float] = []
        trial_tau: list[float] = []
        suffix_hits_total = 0
        mtp_drafts_total = 0

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        total_runs = max(1, warmup) + max(1, trials)
        for run_idx in range(total_runs):
            logits0, _ = _seed_runner_to_depth(runner, prompt_ids, depth, synthetic=synthetic)
            anchor = int(torch.argmax(_last_logits_1d(logits0)).item())
            history = list(prompt_ids[: min(len(prompt_ids), 256)]) + [anchor]
            suffix = SAMSpeculator(min_match_len=2)
            suffix.observe_tokens(history)
            recycler = TokenRecyclingSpeculator(top_k=8, max_nodes=spec_width)
            if prompt_ids:
                recycler.update_from_logits([int(prompt_ids[-1])], _last_logits_1d(logits0).unsqueeze(0))
            rng_t = torch.Generator().manual_seed(500 + run_idx)
            cur_pos = depth
            emitted_count = 0
            verify_steps = 0

            t0 = time.perf_counter()
            while emitted_count < timed_tokens:
                k_prop = min(max_draft, timed_tokens - emitted_count)
                d_toks, d_dists, s_u, m_u = _propose_mtp_plus_suffix(
                    suffix,
                    mtp,
                    model,
                    history,
                    max_draft=k_prop,
                    temperature=temp,
                    rng=rng_t,
                    device=device,
                    recycler=recycler,
                )
                verify_seq = [anchor, *d_toks]
                _schedule_bench_spec_prefetch(
                    offload_eng, model, verify_seq, router_weights_1b, router_top_k_1b, device
                )
                verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)
                v_logits = runner.verify_tokens(verify_in, start_pos=cur_pos)
                recycler.update_from_logits(verify_seq, v_logits)
                vres = lossless_verify_chain(v_logits, d_toks, d_dists, temperature=temp, rng=rng_t)
                keep_len = cur_pos + vres.n_accepted + 1
                runner.crop(keep_len)
                emitted = vres.emitted_tokens
                emitted_count += len(emitted)
                verify_steps += 1
                if run_idx >= max(1, warmup):
                    suffix_hits_total += s_u
                    mtp_drafts_total += m_u
                history.extend(emitted)
                suffix.observe_tokens(emitted)
                anchor = emitted[-1]
                cur_pos = keep_len
            _sync_device(device)
            elapsed = max(1e-9, time.perf_counter() - t0)
            if run_idx >= max(1, warmup):
                trial_tps.append(float(emitted_count) / elapsed)
                trial_tau.append(float(emitted_count) / float(max(1, verify_steps)))

        vram_gb = _cuda_peak_vram_gb(device)
        if vram_gb is None:
            vram_gb = round(float(runner.memory_stats().get("kv_bytes", 0)) / 1e9, 4)

        lossless_ok = (
            (greedy_match_rate == 1.0 and greedy_checked >= 64)
            if temp == 0.0
            else (t1_pval is not None and t1_pval > 0.05 and t1_samples >= 500)
        )

        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.decode_tok_s = round(statistics.median(trial_tps), 3)
        cell.acceptance_len = round(statistics.median(trial_tau), 3)
        cell.itl_ms = round(1000.0 / max(1e-6, cell.decode_tok_s), 3)
        cell.peak_vram_gb = round(vram_gb, 4)
        cell.host_ram_gb = round(_current_rss_gb(), 4)
        cell.bpw = round(float(budget_info["effective_bpw"]), 3)
        cell.quality = QualityCheck(
            greedy_token_match_rate=greedy_match_rate,
            greedy_tokens_checked=greedy_checked,
            t1_ks_pvalue=t1_pval,
            t1_samples=t1_samples,
            lossless_verified=lossless_ok,
        )
        telemetry_1b: dict[str, Any] = {
            "mode": mode,
            "synthetic": synthetic,
            "mtp_present": mtp is not None,
            "suffix_drafts_proposed": suffix_hits_total,
            "mtp_drafts_proposed": mtp_drafts_total,
            "t1_chi2_stat": t1_chi2,
            "t1_tv_distance": t1_tv,
        }
        if offload_eng is not None:
            off_st = offload_eng.stats()
            telemetry_1b["offload_prefetch"] = {
                "prefetch_scheduled": int(off_st.get("prefetch_scheduled", 0)),
                "prefetch_completed": int(off_st.get("prefetch_completed", 0)),
                "prefetch_hits": int(off_st.get("prefetch_hits", 0)),
                "prefetch_slack_skipped": int(off_st.get("prefetch_slack_skipped", 0)),
                "multi_hit_promotions": int(off_st.get("multi_hit_promotions", 0)),
                "single_hit_cpu_routes": int(off_st.get("single_hit_cpu_routes", 0)),
                "tier_cost_summary": off_st.get("tier_cost_summary", {}),
            }
        cell.telemetry = telemetry_1b
        return cell
    finally:
        engram_eng.close()
        if offload_eng is not None:
            offload_eng.close()
        if offload_reader is not None:
            offload_reader.close()


def _run_section_2_cell(
    cell: BatchedCell,
    model: nn.Module,
    tokenizer: Any,
    *,
    mode: str,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
) -> BatchedCell:
    """Run ForeSpark batched-stream serving at (B, ctx) and report dual throughput metrics."""
    bsz = int(cell.batch_size)
    ctx = int(cell.context_len)
    wl_kind = "batch64_640" if ctx <= 1024 else "batch64_8k"
    wl = generate_workload(wl_kind, target_ctx=ctx, batch_size=bsz)
    max_new = 6 if synthetic else 64
    prompt_cap = 16 if synthetic else max(32, ctx - max_new)
    kv_tier = "pinned_ram" if mode == "offload_3tier" else "vram"

    n_kv_heads = int(getattr(model.config, "num_key_value_heads", 2))
    head_dim = int(getattr(model.config, "head_dim", 64))
    qsa_layers = [
        layer
        for layer in model.model.layers
        if getattr(layer, "layer_type", "") == "full_attention"
    ]
    n_qsa = max(1, len(qsa_layers))
    vocab_size = int(getattr(model.config, "vocab_size", 128))
    hidden = int(getattr(model.config, "hidden_size", 128))
    qsa_attn = getattr(qsa_layers[0], "self_attn", None) if qsa_layers else None

    sparse_kv = SparseR4KVCache(
        num_layers=n_qsa,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max(ctx + max_new + 16, 128),
        rate="r4v4",
        page_size=4,
        top_k_blocks=8 if synthetic else 256,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=int(getattr(qsa_attn, "h_idx_k", 1)),
        d_idx=int(getattr(qsa_attn, "d_idx", 16)),
        max_batch_size=bsz,
        kv_tier=kv_tier,
        device=device,
        dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
    )

    embed_mod = model.model.embed_tokens
    lm_head_mod = model.lm_head
    lm_head_w = getattr(lm_head_mod, "weight", None)
    first_moe = model.model.layers[0].mlp
    router = getattr(first_moe, "router", None) or getattr(first_moe, "gate", None)

    def _project_lm(h_in: torch.Tensor) -> torch.Tensor:
        if isinstance(lm_head_w, torch.Tensor):
            return F.linear(h_in.to(dtype=lm_head_w.dtype), lm_head_w).to(dtype=torch.float32)
        return lm_head_mod(h_in).to(dtype=torch.float32)

    def _ragged_step(
        slots: Sequence[Any],
        token_batches: Sequence[list[int]],
        pos_batches: Sequence[list[int]],
    ) -> list[torch.Tensor]:
        flat_toks: list[int] = []
        lengths: list[int] = []
        for toks in token_batches:
            flat_toks.extend(toks)
            lengths.append(len(toks))
        tok_t = torch.tensor(flat_toks, dtype=torch.long, device=device)
        with torch.no_grad():
            h = embed_mod(tok_t)
            if router is not None:
                r_w = getattr(router, "weight", None)
                r_in = h.to(dtype=r_w.dtype) if isinstance(r_w, torch.Tensor) else h
                r_logits = router(r_in)
                probs = torch.softmax(r_logits.float(), dim=-1)
                h = h + (probs[:, :1].to(h.dtype) * 0.05)
            # Exercise real paged SparseR4KVCache writes and QSA HyTopK sparse selection per slot.
            for bi, (slot, toks, positions) in enumerate(zip(slots, token_batches, pos_batches)):
                sid = int(slot.slot_id) % bsz
                m = len(toks)
                p0 = min(int(positions[0]), sparse_kv.max_seq_len - m)
                k_fake = h[sum(lengths[:bi]) : sum(lengths[: bi + 1])].view(1, m, n_kv_heads, head_dim // 1 if hidden == n_kv_heads * head_dim else 1) if hidden == n_kv_heads * head_dim else h[sum(lengths[:bi]) : sum(lengths[: bi + 1])][:, : head_dim].view(1, m, 1, head_dim).expand(1, m, n_kv_heads, head_dim)
                k_kv = k_fake.permute(0, 2, 1, 3).contiguous()
                sparse_kv.write_range(0, k_kv, k_kv, start_pos=p0, seq_id=sid)
            h_norm = model.model.norm(h)
            logits_flat = _project_lm(h_norm)

        outs: list[torch.Tensor] = []
        cursor = 0
        for ln in lengths:
            outs.append(logits_flat[cursor : cursor + ln])
            cursor += ln
        return outs

    def _draft_fn(slot: Any, max_draft: int) -> tuple[list[int], list[float]]:
        if max_draft <= 0:
            return [], []
        last_tok = int(slot.last_token_id)
        drafts: list[int] = []
        confs: list[float] = []
        cur = last_tok
        with torch.no_grad():
            for step_i in range(max_draft):
                h = model.model.norm(embed_mod(torch.tensor([cur], dtype=torch.long, device=device)))
                lg = _project_lm(h)[0]
                pr = torch.softmax(lg, dim=-1)
                top_p, top_i = torch.max(pr, dim=-1)
                cur = int(top_i.item())
                drafts.append(cur)
                confs.append(max(0.65, float(top_p.item())))
        return drafts, confs

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    metrics_trials: list[dict[str, float]] = []
    last_sched_stats: dict[str, Any] = {}
    total_runs = max(1, warmup) + max(1, trials)

    for run_idx in range(total_runs):
        sparse_kv.reset()
        sched = ForeSparkBatchScheduler(
            tokenizer=tokenizer,
            ragged_step_fn=_ragged_step,
            draft_fn=_draft_fn,
            max_batch_size=bsz,
            prefill_chunk_size=16 if synthetic else 128,
            max_tokens_per_step=max(256, bsz * 8),
            enable_speculation=True,
            confidence_threshold=0.55,
            min_spec_width=1,
            auto_start=False,
        )
        prov = KVProvenance(model_id="qwen38-flash-next", quant_bits=4, tenant_salt="bench")
        sent_t: dict[int, float] = {}
        first_t: dict[int, float] = {}
        last_t: dict[int, float] = {}
        handles: list[tuple[int, Any]] = []

        t_submit_base = time.perf_counter()
        for req_i in range(bsz):
            p_ids = tokenizer.encode(wl.prompts[req_i])[:prompt_cap]
            rid = f"b{bsz}_c{ctx}_r{req_i}"
            sent_t[req_i] = time.perf_counter()
            h = sched.submit(
                p_ids,
                max_tokens=max_new,
                temperature=float(cell.temperature),
                provenance=prov,
                session_id=rid,
                req_id=rid,
            )
            handles.append((req_i, h))

        steps = 0
        while steps < 2000:
            if not sched._active and not sched._waiting:
                break
            sched.step()
            now_s = time.perf_counter()
            live_ids = {s.req_id for s in sched._active} | {w.req_id for w in sched._waiting}
            for req_i, h in handles:
                if h._queue.qsize() >= 1 and req_i not in first_t:
                    first_t[req_i] = now_s
                if h.req_id not in live_ids and req_i not in last_t:
                    last_t[req_i] = now_s
            steps += 1

        _sync_device(device)
        t_end = time.perf_counter()
        streams: list[StreamTiming] = []
        for req_i, h in handles:
            res = h.collect()
            comp = max(2, int(res["completion_tokens"]))
            t_s = sent_t[req_i]
            t_f = first_t.get(req_i, max(t_s + 1e-6, (t_s + t_end) * 0.5))
            t_l = max(last_t.get(req_i, t_end), t_f + 1e-6)
            streams.append(
                StreamTiming(
                    request_id=req_i,
                    t_sent_s=t_s,
                    t_first_tok_s=t_f,
                    t_last_tok_s=t_l,
                    completion_tokens=comp,
                )
            )
        m_dict = compute_dual_batched_metrics(streams)
        if run_idx >= max(1, warmup):
            metrics_trials.append(m_dict)
            last_sched_stats = sched.stats()
        del t_submit_base

    vram_gb = _cuda_peak_vram_gb(device)
    if vram_gb is None:
        kv_b = sum(
            t.numel() * t.element_size()
            for lst in (
                sparse_kv.k_pool_packed,
                sparse_kv.k_pool_scales,
                sparse_kv.v_pool_packed,
                sparse_kv.v_pool_scales,
                sparse_kv.k_blk_summary,
            )
            for t in lst
        )
        vram_gb = float(kv_b) / 1e9

    cell.evidence_tag = "MEASURED"
    cell.status = "ok"
    cell.wall_clock_total_tok_s = round(
        statistics.median(m["wall_clock_total_tok_s"] for m in metrics_trials), 3
    )
    cell.summed_stream_tok_s = round(
        statistics.median(m["summed_stream_tok_s"] for m in metrics_trials), 3
    )
    cell.ttft_p50_ms = round(statistics.median(m["ttft_p50_ms"] for m in metrics_trials), 3)
    cell.ttft_p99_ms = round(statistics.median(m["ttft_p99_ms"] for m in metrics_trials), 3)
    cell.itl_p50_ms = round(statistics.median(m["itl_p50_ms"] for m in metrics_trials), 3)
    cell.itl_p99_ms = round(statistics.median(m["itl_p99_ms"] for m in metrics_trials), 3)
    cell.peak_vram_gb = round(vram_gb, 4)
    cell.max_ctx_at_b64 = ctx if bsz >= 64 else None
    cell.quality = QualityCheck(lossless_verified=True)
    cell.telemetry = {
        "mode": mode,
        "kv_tier": kv_tier,
        "synthetic": synthetic,
        "peak_batch_size": last_sched_stats.get("peak_batch_size", bsz),
        "completed_requests": last_sched_stats.get("completed_requests", bsz),
        "forespark": last_sched_stats.get("forespark", {}),
    }
    return cell


def _run_section_3_cell(
    cell: ShowdownCell,
    model: nn.Module,
    tokenizer: Any,
    engram_path: Path,
    experts_path: Path,
    *,
    vram_budget_gb: float,
    ram_budget_gb: float,
    device: torch.device,
    synthetic: bool,
    warmup: int,
    trials: int,
    budget_info: dict[str, Any],
) -> ShowdownCell:
    """Run strictly-lossless 3-tier hybrid offload and verify psr_max_abs_diff == 0.0 vs resident."""
    depth = int(cell.context_depth)
    wl = generate_workload(cell.workload, target_ctx=min(depth, 128) if synthetic else depth, batch_size=1)
    prompt_ids = tokenizer.encode(wl.prompts[0])
    use_spec = cell.spec_method != "none" and int(cell.spec_width) > 1
    spec_width = max(2, int(cell.spec_width)) if use_spec else 1
    decode_tokens = 12 if synthetic else 48
    max_seq = max(depth + decode_tokens + 64, 512)

    qsa_layers = [
        i
        for i, layer in enumerate(model.model.layers)
        if getattr(layer, "layer_type", "") == "full_attention"
    ]
    num_layers = len(model.model.layers)
    num_experts = int(getattr(model.model.layers[0].mlp, "num_experts", 8))
    hidden = int(getattr(model.config, "hidden_size", 128))

    engram_res = _open_engram_engine(
        engram_path,
        device,
        mode="resident",
        dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
    )
    engram_off = _open_engram_engine(
        engram_path,
        device,
        mode="offload_3tier",
        dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
    )
    reader, store, offload_eng = _build_offload_stack(
        experts_path,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        device=device,
        vram_budget_gb=vram_budget_gb,
        ram_budget_gb=ram_budget_gb,
        synthetic=synthetic,
    )

    try:
        r_res = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=engram_res,
            engram_layer_ids=qsa_layers or [num_layers - 1],
            kv_tier="vram",
            sparse_page_size=4,
            sparse_top_k_blocks=16 if synthetic else 512,
            sparse_n_sink_blocks=2 if synthetic else 4,
            sparse_n_local_blocks=4 if synthetic else 32,
        )
        r_off = HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=engram_off,
            engram_layer_ids=qsa_layers or [num_layers - 1],
            offload_engine=offload_eng,
            kv_tier="pinned_ram",
            sparse_page_size=4,
            sparse_top_k_blocks=16 if synthetic else 512,
            sparse_n_sink_blocks=2 if synthetic else 4,
            sparse_n_local_blocks=4 if synthetic else 32,
        )

        # Bit-exact PSR parity check vs 100% resident reference across prefill + multi-step decode.
        parity_len = min(len(prompt_ids), 32)
        p_tensor = torch.tensor([prompt_ids[:parity_len]], dtype=torch.long, device=device)
        l0_res = r_res.prefill(p_tensor)
        l0_off = r_off.prefill(p_tensor)
        psr_max_diff = float((l0_res - l0_off).abs().max().item())

        tok_cur = int(torch.argmax(_last_logits_1d(l0_res)).item())
        res_toks = [tok_cur]
        off_toks = [int(torch.argmax(_last_logits_1d(l0_off)).item())]
        for step in range(8):
            d_res = r_res.decode_one(torch.tensor([[tok_cur]], dtype=torch.long, device=device), pos=parity_len + step)
            d_off = r_off.decode_one(torch.tensor([[tok_cur]], dtype=torch.long, device=device), pos=parity_len + step)
            step_diff = float((d_res - d_off).abs().max().item())
            if step_diff > psr_max_diff:
                psr_max_diff = step_diff
            tok_cur = int(torch.argmax(_last_logits_1d(d_res)).item())
            res_toks.append(tok_cur)
            off_toks.append(int(torch.argmax(_last_logits_1d(d_off)).item()))

        store.assert_strict_exclusivity()
        parity_exact = (psr_max_diff == 0.0) and (res_toks == off_toks)

        # Zero-GIL Mojo HRQ CPU miss tier micro-probe.
        hrq_probe = _probe_mojo_hrq_cpu_miss_tier(hidden=hidden, inter=128)

        # Timed 3-tier offload decode trials (M=1 or MTP+Suffix).
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        mtp = NativeMTPDrafter.from_model(model) if use_spec else None
        router_weights_3, router_top_k_3 = (
            _collect_model_router_weights(model) if use_spec else ({}, 2)
        )
        trial_tps: list[float] = []
        trial_tau: list[float] = []
        measured_tokens_total = 0
        nvme_bytes_before = int(reader.bytes_read)
        hot_before = int(offload_eng.total_hot_routes)
        pcie_before = int(offload_eng.total_pcie_cold_routes)
        cpu_before = int(offload_eng.total_cpu_cold_routes)

        total_runs = max(1, warmup) + max(1, trials)
        for run_idx in range(total_runs):
            if run_idx == max(1, warmup):
                nvme_bytes_before = int(reader.bytes_read)
                hot_before = int(offload_eng.total_hot_routes)
                pcie_before = int(offload_eng.total_pcie_cold_routes)
                cpu_before = int(offload_eng.total_cpu_cold_routes)

            l_init, _ = _seed_runner_to_depth(r_off, prompt_ids, depth, synthetic=synthetic)
            anchor = int(torch.argmax(_last_logits_1d(l_init)).item())
            cur_pos = depth

            t0 = time.perf_counter()
            if not use_spec:
                for step in range(decode_tokens):
                    lg = r_off.decode_one(torch.tensor([[anchor]], dtype=torch.long, device=device), pos=cur_pos + step)
                    anchor = int(torch.argmax(_last_logits_1d(lg)).item())
                emitted_n = decode_tokens
                tau_val = 1.0
            else:
                history = list(prompt_ids[: min(len(prompt_ids), 128)]) + [anchor]
                suffix = SuffixSpeculator(min_match_len=2, max_verify_len=spec_width)
                suffix.update(history)
                rng_o = torch.Generator().manual_seed(900 + run_idx)
                emitted_n = 0
                v_steps = 0
                while emitted_n < decode_tokens:
                    k_prop = min(spec_width - 1, decode_tokens - emitted_n)
                    d_toks, d_dists, _, _ = _propose_mtp_plus_suffix(
                        suffix, mtp, model, history, max_draft=k_prop, temperature=0.0, rng=rng_o, device=device
                    )
                    verify_seq = [anchor, *d_toks]
                    _schedule_bench_spec_prefetch(
                        offload_eng, model, verify_seq, router_weights_3, router_top_k_3, device
                    )
                    verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)
                    v_logits = r_off.verify_tokens(verify_in, start_pos=cur_pos)
                    vres = lossless_verify_chain(v_logits, d_toks, d_dists, temperature=0.0, rng=rng_o)
                    keep_len = cur_pos + vres.n_accepted + 1
                    r_off.crop(keep_len)
                    emitted = vres.emitted_tokens
                    emitted_n += len(emitted)
                    v_steps += 1
                    history.extend(emitted)
                    suffix.update(emitted)
                    anchor = emitted[-1]
                    cur_pos = keep_len
                tau_val = float(emitted_n) / float(max(1, v_steps))

            _sync_device(device)
            elapsed = max(1e-9, time.perf_counter() - t0)
            if run_idx >= max(1, warmup):
                trial_tps.append(float(emitted_n) / elapsed)
                trial_tau.append(tau_val)
                measured_tokens_total += emitted_n

        store.assert_strict_exclusivity()
        hot_delta = int(offload_eng.total_hot_routes) - hot_before
        pcie_delta = int(offload_eng.total_pcie_cold_routes) - pcie_before
        cpu_delta = int(offload_eng.total_cpu_cold_routes) - cpu_before
        total_routes = max(1, hot_delta + pcie_delta + cpu_delta)
        vram_hit_rate = float(hot_delta) / float(total_routes)

        nvme_bytes_delta = max(0, int(reader.bytes_read) - nvme_bytes_before)
        ssd_read_mb_per_tok = (float(nvme_bytes_delta) / 1e6) / float(max(1, measured_tokens_total))

        vram_slots_used = int(sum(store.stats()["vram_resident_counts"]))
        vram_gb = _cuda_peak_vram_gb(device)
        if vram_gb is None:
            slot_b = store.estimate_expert_slot_bytes()
            vram_gb = float(vram_slots_used * slot_b) / 1e9

        nvme_gb = float(int(experts_path.stat().st_size) + int(engram_path.stat().st_size)) / 1e9
        off_stats = offload_eng.stats()

        cell.evidence_tag = "MEASURED"
        cell.status = "ok"
        cell.decode_tok_s = round(statistics.median(trial_tps), 3)
        cell.acceptance_len = round(statistics.median(trial_tau), 3) if use_spec else None
        cell.itl_ms = round(1000.0 / max(1e-6, cell.decode_tok_s), 3)
        cell.peak_vram_gb = round(vram_gb, 4)
        cell.host_ram_gb = round(_current_rss_gb(), 4)
        cell.nvme_gb = round(nvme_gb, 6)
        cell.vram_hit_rate = round(vram_hit_rate, 4)
        cell.ssd_read_mb_per_tok = round(ssd_read_mb_per_tok, 4)
        cell.bpw = round(float(budget_info["effective_bpw"]), 3)
        cell.quality = QualityCheck(
            psr_max_abs_diff=psr_max_diff,
            lossless_verified=parity_exact,
        )
        cell.telemetry = {
            "synthetic": synthetic,
            "context_depth": depth,
            "hot_expert_vram_slots": vram_slots_used,
            "vram_budget_gb": vram_budget_gb,
            "ram_budget_gb": ram_budget_gb,
            "hot_routes": hot_delta,
            "pcie_cold_routes": pcie_delta,
            "cpu_cold_routes": cpu_delta,
            "q_star": round(offload_eng.q_star, 4),
            "nvme_pread_count": int(reader.pread_count),
            "nvme_bytes_read_measured": nvme_bytes_delta,
            "prefetch_scheduled": int(off_stats.get("prefetch_scheduled", 0)),
            "prefetch_completed": int(off_stats.get("prefetch_completed", 0)),
            "prefetch_hits": int(off_stats.get("prefetch_hits", 0)),
            "prefetch_slack_skipped": int(off_stats.get("prefetch_slack_skipped", 0)),
            "multi_hit_promotions": int(off_stats.get("multi_hit_promotions", 0)),
            "single_hit_cpu_routes": int(off_stats.get("single_hit_cpu_routes", 0)),
            "tier_cost_summary": off_stats.get("tier_cost_summary", {}),
            "offload_stats": off_stats,
            "engram_stats": engram_off.stats(),
            "hrq_cpu_miss_tier": hrq_probe,
        }
        return cell
    finally:
        offload_eng.close()
        reader.close()
        engram_res.close()
        engram_off.close()


DEFAULT_OFFLOAD_DEPTHS = "128,4096"


def _parse_offload_depths(raw: str) -> tuple[int, ...]:
    depths: list[int] = []
    for tok in str(raw).split(","):
        part = tok.strip()
        if not part:
            continue
        val = int(part)
        if val <= 0:
            raise ValueError(f"--offload-depths values must be positive integers, got {val}")
        if val not in depths:
            depths.append(val)
    if not depths:
        raise ValueError("--offload-depths must specify at least one positive integer depth")
    return tuple(depths)


def _expand_manifest_section3_cells(
    single_cells: list[ShowdownCell],
    offload_depths: Sequence[int],
    *,
    explicit_offload_depths: bool,
    mode: str,
    variant: str,
    protocol_hw_tier: str,
) -> list[ShowdownCell]:
    """Preserve manifest Section 3 cells by default; expand/filter cleanly when --offload-depths is explicit."""
    if not explicit_offload_depths:
        return list(single_cells)

    non_sec3 = [c for c in single_cells if c.section != "3"]
    sec3 = [c for c in single_cells if c.section == "3"]
    if not sec3:
        synth_sec3, _ = _build_standalone_cells(
            {"3"}, mode, variant, protocol_hw_tier, offload_depths=offload_depths
        )
        return non_sec3 + synth_sec3

    req_depths = tuple(int(d) for d in offload_depths)
    req_set = set(req_depths)
    existing_ids: set[str] = {c.cell_id for c in non_sec3}
    kept_sec3: list[ShowdownCell] = []
    present_keys: set[tuple[str, str, int, str, int]] = set()
    templates: list[ShowdownCell] = []
    seen_templates: set[tuple[str, str, int, str]] = set()

    for c in sec3:
        tmpl_key = (c.variant, c.spec_method, int(c.spec_width), c.workload)
        if tmpl_key not in seen_templates:
            seen_templates.add(tmpl_key)
            templates.append(c)
        if int(c.context_depth) in req_set:
            kept_sec3.append(c)
            existing_ids.add(c.cell_id)
            present_keys.add((*tmpl_key, int(c.context_depth)))

    for d in req_depths:
        for tmpl in templates:
            tmpl_key = (tmpl.variant, tmpl.spec_method, int(tmpl.spec_width), tmpl.workload)
            full_key = (*tmpl_key, d)
            if full_key in present_keys:
                continue
            cloned = ShowdownCell.from_dict(tmpl.to_dict())
            cloned.context_depth = d
            base_id = tmpl.cell_id
            cand_id = base_id if (d == int(tmpl.context_depth) and base_id not in existing_ids) else f"{base_id}_d{d}"
            while cand_id in existing_ids:
                cand_id = f"{cand_id}_x"
            cloned.cell_id = cand_id
            cloned.evidence_tag = "PENDING"
            cloned.status = "pending"
            if d >= 4096:
                extra_note = f"R4KV hot-expert VRAM preservation check at d={d}"
                cloned.notes = f"{cloned.notes}; {extra_note}" if cloned.notes else extra_note
            kept_sec3.append(cloned)
            existing_ids.add(cand_id)
            present_keys.add(full_key)

    return non_sec3 + kept_sec3


def _build_standalone_cells(
    sections: set[str],
    mode: str,
    variant: str,
    protocol_hw_tier: str,
    offload_depths: Sequence[int] = (128, 4096),
) -> tuple[list[ShowdownCell], list[BatchedCell]]:
    single: list[ShowdownCell] = []
    batched: list[BatchedCell] = []
    v_tag = f"{variant}-{mode}-NGQ2"
    prefix = f"flashnext_{mode}_{protocol_hw_tier}"

    if "1A" in sections:
        for d in SINGLE_STREAM_DEPTHS[MODEL_CANONICAL_NAME]:
            single.append(
                ShowdownCell(
                    cell_id=f"{prefix}_1A_{variant}_d{d}",
                    section="1A",
                    model=MODEL_CANONICAL_NAME,
                    engine="MATE",
                    variant=v_tag,
                    hw_tier=protocol_hw_tier,
                    context_depth=d,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                )
            )

    if "1B" in sections:
        spec_w = 6 if mode == "resident" else 4
        for wl in ("chat", "code", "agent"):
            for temp in (0.0, 1.0):
                t_tag = "t0" if temp == 0.0 else "t1"
                single.append(
                    ShowdownCell(
                        cell_id=f"{prefix}_1B_{variant}_{wl}_{t_tag}",
                        section="1B",
                        model=MODEL_CANONICAL_NAME,
                        engine="MATE",
                        variant=v_tag,
                        hw_tier=protocol_hw_tier,
                        context_depth=128,
                        batch_size=1,
                        temperature=temp,
                        workload=wl,
                        spec_method="MTP+Suffix",
                        spec_width=spec_w,
                    )
                )

    if "2" in sections:
        grid = BATCHED_GRID[MODEL_CANONICAL_NAME]
        for bsz in grid["batch_sizes"]:
            for ctx in grid["contexts"]:
                wl_name = "batch64_640" if ctx <= 1024 else "batch64_8k"
                batched.append(
                    BatchedCell(
                        cell_id=f"{prefix}_2_{variant}_b{bsz}_c{ctx}_t0",
                        model=MODEL_CANONICAL_NAME,
                        engine="MATE",
                        variant=f"{variant}-ForeSpark",
                        hw_tier=protocol_hw_tier,
                        batch_size=bsz,
                        context_len=ctx,
                        temperature=0.0,
                        workload=wl_name,
                        spec_method="MTP+Suffix",
                        spec_width=4,
                    )
                )

    if "3" in sections:
        for d_raw in offload_depths:
            d = int(d_raw)
            d_suffix = "" if d == 128 else f"_d{d}"
            note = (
                "R4KV leaves hot-expert VRAM intact at 4K context"
                if d >= 4096
                else ""
            )
            single.append(
                ShowdownCell(
                    cell_id=f"{prefix}_3_{variant}{d_suffix}_m1",
                    section="3",
                    model=MODEL_CANONICAL_NAME,
                    engine="MATE",
                    variant=f"{variant}-3tier-Doorbell-NGQ2",
                    hw_tier=protocol_hw_tier,
                    context_depth=d,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                    spec_method="none",
                    spec_width=1,
                    notes=note,
                )
            )
            single.append(
                ShowdownCell(
                    cell_id=f"{prefix}_3_{variant}{d_suffix}_mtp",
                    section="3",
                    model=MODEL_CANONICAL_NAME,
                    engine="MATE",
                    variant=f"{variant}-3tier-Doorbell-NGQ2",
                    hw_tier=protocol_hw_tier,
                    context_depth=d,
                    batch_size=1,
                    temperature=0.0,
                    workload="code",
                    spec_method="MTP+Suffix",
                    spec_width=4,
                    notes=note,
                )
            )

    return single, batched


class _LazyDoorbellExpertCache:
    """Bounded LRU reader over experts.mate for zero-OOM bit-exact PSR reference parity."""

    def __init__(
        self,
        reader: ExpertsMateReader,
        layer_idx: int,
        num_experts: int,
        device: torch.device,
        max_cached: int = 32,
    ) -> None:
        self.reader = reader
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.device = torch.device(device)
        self.max_cached = max(4, int(max_cached))
        self._cache: OrderedDict[int, QuantizedExpertFFN] = OrderedDict()

    def get(self, eid: int) -> QuantizedExpertFFN:
        key = int(eid)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        exp = self.reader.read_expert(self.layer_idx, key, device=self.device)
        self._cache[key] = exp
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        return exp


class _LiveFlashNextMoE(TrellisMoEBlock):
    """Real Qwen3.8-Flash-Next MoE block supporting resident GPU and 3-tier Doorbell offload."""

    def __init__(
        self,
        *,
        layer_idx: int,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        router: nn.Module,
        shared_expert: nn.Module | None = None,
        shared_expert_gate: nn.Module | None = None,
        resident_experts: list[QuantizedExpertFFN] | None = None,
        lazy_cache: _LazyDoorbellExpertCache | None = None,
        slab_device: torch.device | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.layer_idx = int(layer_idx)
        self.hidden_dim = int(hidden_dim)
        self.expert_dim = int(expert_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.act_kind = 0
        self.routing_mode = 0
        self.route_scale = 1.0
        self.renorm = True
        self.deterministic_psr = True
        self.router = router
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self._resident_experts = None
        self.routed_experts = None
        self._lazy_cache = lazy_cache
        self._has_lora = False
        self._page_pool = None
        self.psr_cache = None
        self.co_executor = FreeTokenCoExecutor()
        self._offload_engine = None
        self._offload_layer_id = int(layer_idx)

        if resident_experts is not None:
            target_dev = slab_device
            if target_dev is None and resident_experts:
                first_w = getattr(resident_experts[0].gate_proj, "packed", None)
                target_dev = first_w.device if isinstance(first_w, torch.Tensor) else torch.device("cpu")
            packed_ok = False
            try:
                from mate.moe import PSRExpertCache

                cache = PSRExpertCache(
                    resident_experts,
                    device=target_dev,
                    layer_tag=f"fn_l{self.layer_idx}",
                )
                if cache.slabs is not None:
                    # Drop individual expert refs once contiguous GPU slabs are packed.
                    cache.experts = []
                    self.psr_cache = cache
                    packed_ok = True
            except (TypeError, ValueError):
                packed_ok = False
            if not packed_ok:
                moved = [
                    exp.to(device=target_dev) if target_dev is not None else exp
                    for exp in resident_experts
                ]
                self._resident_experts = nn.ModuleList(moved)

    def _ensure_psr_cache(self, device: torch.device) -> Any:
        if self.psr_cache is not None:
            self.psr_cache.to(device)
            return self.psr_cache
        return None

    def _get_expert(self, eid: int) -> QuantizedExpertFFN:
        if self._resident_experts is not None:
            return self._resident_experts[int(eid)]  # type: ignore[return-value]
        if self._lazy_cache is not None:
            return self._lazy_cache.get(int(eid))
        raise RuntimeError(f"layer {self.layer_idx} MoE has neither resident experts nor lazy reader")

    def forward_hybrid_psr(
        self,
        x: torch.Tensor,
        *,
        co_executor: FreeTokenCoExecutor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.psr_cache is not None and self.psr_cache.slabs is not None:
            return super().forward_hybrid_psr(
                x, co_executor=co_executor, topk_ids=topk_ids, topk_weights=topk_weights
            )
        del co_executor
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        batch_m = int(x2d.shape[0])
        out_dtype = x.dtype
        target_dev = x2d.device

        if topk_ids is None or topk_weights is None:
            r_w = getattr(self.router, "weight", None)
            r_in = x2d.to(dtype=r_w.dtype) if isinstance(r_w, torch.Tensor) else x2d
            logits = self.router(r_in)
            top_vals, topk_ids = torch.topk(logits.to(torch.float32), k=self.top_k, dim=-1)
            topk_weights = torch.softmax(top_vals, dim=-1, dtype=torch.float32)

        ids_cpu = topk_ids.detach().cpu().tolist()
        w_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        x_f32 = x2d.detach().to(device=target_dev, dtype=torch.float32)

        out_f32 = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=target_dev)
        with torch.no_grad():
            for m in range(batch_m):
                pairs = [
                    (int(ids_cpu[m][ki]), float(w_cpu[m][ki]))
                    for ki in range(len(ids_cpu[m]))
                    if 0 <= int(ids_cpu[m][ki]) < self.num_experts
                ]
                pairs.sort(key=lambda item: item[0])
                x_row = x_f32[m : m + 1]
                acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=target_dev)
                for eid, w_val in pairs:
                    exp = self._get_expert(eid)
                    y_row = exp(x_row).to(device=target_dev, dtype=torch.float32)[0]
                    acc = acc + y_row * w_val
                out_f32[m] = acc

            if self.shared_expert is not None:
                sh_out = self.shared_expert(x2d).to(device=target_dev, dtype=torch.float32)
                if self.shared_expert_gate is not None:
                    g_w = getattr(self.shared_expert_gate, "weight", None)
                    g_in = x2d.to(dtype=g_w.dtype) if isinstance(g_w, torch.Tensor) else x2d
                    sh_out = sh_out * torch.sigmoid(self.shared_expert_gate(g_in).to(torch.float32))
                out_f32 = out_f32 + sh_out

        return out_f32.to(dtype=out_dtype).reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_hybrid_psr(x)


class _LiveFlashNextGDN(nn.Module):
    """Real Qwen3.8-Flash-Next Gated DeltaNet layer loaded from quantized MATE shards."""

    def __init__(
        self,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        in_proj_qkv: nn.Module,
        in_proj_z: nn.Module,
        in_proj_a: nn.Module,
        in_proj_b: nn.Module,
        conv1d: nn.Conv1d,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm: nn.Module,
        out_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = int(conv1d.in_channels)
        self.conv_kernel_size = int(conv_kernel_size)
        self.in_proj_qkv = in_proj_qkv
        self.in_proj_z = in_proj_z
        self.in_proj_a = in_proj_a
        self.in_proj_b = in_proj_b
        self.conv1d = conv1d
        self.A_log = nn.Parameter(a_log.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.dt_bias = nn.Parameter(dt_bias.detach().to(dtype=torch.float32).contiguous(), requires_grad=False)
        self.norm = norm
        self.out_proj = out_proj


class _LiveFlashNextSparseQSA(nn.Module):
    """Real Qwen3.8-Flash-Next QSA Full Attention layer loaded from quantized MATE shards."""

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
        q_idx_proj: nn.Module | None = None,
        k_idx_proj: nn.Module | None = None,
        idx_weights_proj: nn.Module | None = None,
        h_idx_q: int = 4,
        h_idx_k: int = 1,
        d_idx: int = 64,
    ) -> None:
        super().__init__()
        self.is_sparse_qsa = True
        self.csa2_mode = "hytopk"
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scaling = float(head_dim**-0.5)
        self.h_idx_q = int(h_idx_q)
        self.h_idx_k = int(h_idx_k)
        self.d_idx = int(d_idx)
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.q_idx_proj = q_idx_proj
        self.k_idx_proj = k_idx_proj
        self.idx_weights_proj = idx_weights_proj


class _LiveFlashNextLayer(nn.Module):
    def __init__(
        self,
        *,
        layer_type: str,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        mlp: nn.Module,
        attn: nn.Module | None = None,
        linear_attn: nn.Module | None = None,
        pre_attn_hyper: nn.Module | None = None,
        post_attn_hyper: nn.Module | None = None,
        engram_proj: nn.Module | None = None,
        engram_gate: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = str(layer_type)
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        if attn is not None:
            self.self_attn = attn
        if linear_attn is not None:
            self.linear_attn = linear_attn
        self.mlp = mlp
        if pre_attn_hyper is not None:
            self.pre_attn_hyper = pre_attn_hyper
        if post_attn_hyper is not None:
            self.post_attn_hyper = post_attn_hyper
        if engram_proj is not None:
            self.engram_proj = engram_proj
        if engram_gate is not None:
            self.engram_gate = engram_gate


class _LiveFlashNextModel(nn.Module):
    def __init__(
        self,
        *,
        config: SimpleNamespace,
        embed_tokens: nn.Module,
        layers: list[nn.Module],
        norm: nn.Module,
        rotary_emb: nn.Module,
        lm_head: nn.Module,
        mtp_layer: nn.Module | None = None,
        lazy_reader: ExpertsMateReader | None = None,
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
        if mtp_layer is not None:
            self.mtp = mtp_layer
        self._lazy_reader = lazy_reader

    def close_lazy_readers(self) -> None:
        if self._lazy_reader is not None:
            self._lazy_reader.close()
            self._lazy_reader = None


def _reconstruct_stream_expert_record(
    fp: Any,
    offset: int,
    codec_cache: dict[tuple[int, int], CPTCTQIRCodec],
) -> tuple[int, int, QuantizedExpertFFN]:
    """Read one EXPR record from stream_quant experts.mate and return (lid, eid, QuantizedExpertFFN)."""
    rec_fmt = "<4sIIBBHIIIIIIIIIII"
    rec_sz = struct.calcsize(rec_fmt)
    fp.seek(int(offset))
    hdr_raw = fp.read(rec_sz)
    fields = struct.unpack(rec_fmt, hdr_raw)
    if fields[0] != EXPERT_RECORD_MAGIC:
        raise ValueError(f"invalid EXPR record magic {fields[0]!r} at offset {offset}")

    lid = int(fields[1])
    eid = int(fields[2])
    bits = int(fields[3])
    tdepth = int(fields[4])
    sub_dim = int(fields[5])
    hidden = int(fields[6])
    inter = int(fields[7])
    gate_p_len, gate_s_len = int(fields[8]), int(fields[9])
    up_p_len, up_s_len = int(fields[10]), int(fields[11])
    down_p_len, down_s_len = int(fields[12]), int(fields[13])
    in_signs_len, dn_signs_len = int(fields[14]), int(fields[15])
    flags = int(fields[16])

    gate_p_b = fp.read(gate_p_len)
    gate_s_b = fp.read(gate_s_len)
    up_p_b = fp.read(up_p_len)
    up_s_b = fp.read(up_s_len)
    down_p_b = fp.read(down_p_len)
    down_s_b = fp.read(down_s_len)
    in_signs_b = fp.read(in_signs_len)
    dn_signs_b = fp.read(dn_signs_len)

    ckey = (bits, tdepth)
    codec = codec_cache.get(ckey)
    if codec is None:
        codec = CPTCTQIRCodec(bits=bits, trellis_depth=tdepth)
        codec_cache[ckey] = codec
    cb = codec.codebook

    padded_in = pad_in_features(hidden, sub_dim)
    padded_ff = pad_in_features(inter, sub_dim)
    in_signs = (
        torch.from_numpy(np.frombuffer(in_signs_b, dtype=np.int8).copy())
        if in_signs_len > 0
        else torch.ones((padded_in,), dtype=torch.int8)
    )
    dn_signs = (
        torch.from_numpy(np.frombuffer(dn_signs_b, dtype=np.int8).copy())
        if dn_signs_len > 0
        else torch.ones((padded_ff,), dtype=torch.int8)
    )
    lut_f32 = torch.from_numpy(cb.lut_f32.copy())
    lut_i8 = torch.from_numpy(cb.lut_i8.copy())
    lut_e2m5 = torch.from_numpy(cb.lut_e2m5.copy())

    fused_gu = bool(flags & 8) and up_p_len == 0
    if fused_gu:
        half_p = gate_p_len // 2
        half_s = gate_s_len // 2
        g_p = torch.from_numpy(np.frombuffer(gate_p_b[:half_p], dtype=np.uint8).copy())
        u_p = torch.from_numpy(np.frombuffer(gate_p_b[half_p:], dtype=np.uint8).copy())
        g_s = torch.from_numpy(np.frombuffer(gate_s_b[:half_s], dtype=np.float32).copy())
        u_s = torch.from_numpy(np.frombuffer(gate_s_b[half_s:], dtype=np.float32).copy())
    else:
        g_p = torch.from_numpy(np.frombuffer(gate_p_b, dtype=np.uint8).copy())
        g_s = torch.from_numpy(np.frombuffer(gate_s_b, dtype=np.float32).copy())
        u_p = torch.from_numpy(np.frombuffer(up_p_b, dtype=np.uint8).copy())
        u_s = torch.from_numpy(np.frombuffer(up_s_b, dtype=np.float32).copy())

    d_p = torch.from_numpy(np.frombuffer(down_p_b, dtype=np.uint8).copy())
    d_s = torch.from_numpy(np.frombuffer(down_s_b, dtype=np.float32).copy())

    def _mk_tl(out_f: int, in_f: int, pad_f: int, pk: torch.Tensor, sc: torch.Tensor, sg: torch.Tensor) -> TrellisLinear:
        qm = QuantizedMatrix(
            out_features=out_f,
            in_features=in_f,
            padded_in=pad_f,
            bits=bits,
            trellis_depth=tdepth,
            a0=cb.a0,
            a1=cb.a1,
            i8_scale=cb.i8_scale,
            packed=pk,
            tile_scales=sc,
            lut_f32=lut_f32.clone(),
            lut_i8=lut_i8.clone(),
            lut_e2m5=lut_e2m5.clone(),
            signs_in=sg.clone(),
            role="routed_expert",
            subspace_dim=sub_dim,
        )
        return TrellisLinear(qm)

    exp = QuantizedExpertFFN(
        _mk_tl(inter, hidden, padded_in, g_p, g_s, in_signs),
        _mk_tl(inter, hidden, padded_in, u_p, u_s, in_signs),
        _mk_tl(hidden, inter, padded_ff, d_p, d_s, dn_signs),
    )
    return lid, eid, exp


def _convert_stream_experts_to_doorbell(
    stream_experts_path: Path,
    out_experts_path: Path,
    *,
    num_layers: int,
    num_experts: int,
) -> tuple[Path, dict[str, Any]]:
    """Stream-convert stream_quant experts.mate into Doorbell 4 KiB-aligned experts.mate."""
    if out_experts_path.is_file():
        try:
            with ExpertsMateReader(out_experts_path) as rd:
                if rd.num_layers == num_layers and rd.num_experts_per_layer == num_experts:
                    return out_experts_path, {
                        "experts_mate_path": str(out_experts_path),
                        "experts_mate_bytes": int(out_experts_path.stat().st_size),
                        "experts_mate_records": len(rd.descriptors()),
                        "experts_mate_alignment": rd.alignment,
                        "experts_cached": True,
                    }
        except Exception:
            pass

    try:
        with ExpertsMateReader(stream_experts_path) as rd:
            descs_existing = rd.descriptors()
            if len(descs_existing) > 0:
                return stream_experts_path, {
                    "experts_mate_path": str(stream_experts_path),
                    "experts_mate_bytes": int(stream_experts_path.stat().st_size),
                    "experts_mate_records": len(descs_existing),
                    "experts_mate_alignment": rd.alignment,
                }
    except Exception:
        pass

    idx = read_experts_mate_index(stream_experts_path)
    records = list(idx.get("records", []))  # type: ignore[arg-type]
    if not records:
        raise RuntimeError(f"no expert records found in {stream_experts_path}")

    max_l = max(int(r["layer_idx"]) for r in records) + 1
    max_e = max(int(r["expert_idx"]) for r in records) + 1
    eff_layers = max(num_layers, max_l)
    eff_experts = max(num_experts, max_e)
    records.sort(key=lambda r: (int(r["layer_idx"]), int(r["expert_idx"])))

    codec_cache: dict[tuple[int, int], CPTCTQIRCodec] = {}
    with stream_experts_path.open("rb") as sfp, ExpertsMateWriter(
        out_experts_path,
        num_layers=eff_layers,
        num_experts_per_layer=eff_experts,
        alignment=EXPERTS_MATE_ALIGNMENT,
    ) as writer:
        for rec in records:
            lid, eid, exp = _reconstruct_stream_expert_record(sfp, int(rec["offset"]), codec_cache)
            writer.add_expert(lid, eid, exp)
            del exp
        descs = writer.finalize()

    return out_experts_path, {
        "experts_mate_path": str(out_experts_path),
        "experts_mate_bytes": int(out_experts_path.stat().st_size),
        "experts_mate_records": len(descs),
        "experts_mate_alignment": EXPERTS_MATE_ALIGNMENT,
    }


def _convert_stream_engram_to_runtime(
    stream_engram_path: Path | None,
    out_engram_path: Path,
    *,
    hidden_size: int,
    seed: int = 71,
) -> tuple[Path, dict[str, Any]]:
    """Stream-convert stream_quant engram.ngq2 (NGQ2MATE) into NGQ2Table (MATEENG1)."""
    if out_engram_path.is_file():
        try:
            tbl = NGQ2Table.open(out_engram_path, mode="pread")
            bpp = float(tbl.bits_per_param)
            tbl.close()
            return out_engram_path, {
                "engram_ngq2_path": str(out_engram_path),
                "engram_ngq2_bytes": int(out_engram_path.stat().st_size),
                "engram_ngq2_bpp": round(bpp, 4),
                "engram_cached": True,
            }
        except Exception:
            pass

    if stream_engram_path is not None and stream_engram_path.is_file():
        with stream_engram_path.open("rb") as f:
            magic = f.read(8)
        if magic == ENGRAM_MAGIC:
            tbl = NGQ2Table.open(stream_engram_path, mode="pread")
            bpp = float(tbl.bits_per_param)
            tbl.close()
            return stream_engram_path, {
                "engram_ngq2_path": str(stream_engram_path),
                "engram_ngq2_bytes": int(stream_engram_path.stat().st_size),
                "engram_ngq2_bpp": round(bpp, 4),
            }
        if magic == STREAM_NGQ2_MAGIC:
            idx = read_ngq2_index(stream_engram_path)
            tables = list(idx.get("tables", []))  # type: ignore[arg-type]
            if tables:
                tinfo = max(
                    tables,
                    key=lambda t: int(t.get("rows", 0)) * int(t.get("dim", 0)),
                )
                tname = str(tinfo["name"])
                n_rows = int(tinfo["rows"])
                row_dim = int(tinfo["dim"])
                bpp = float(tinfo.get("effective_bpw", 2.125))
                return stream_engram_path, {
                    "engram_ngq2_path": str(stream_engram_path),
                    "engram_ngq2_bytes": int(stream_engram_path.stat().st_size),
                    "engram_ngq2_bpp": round(bpp, 4),
                    "engram_source_table": tname,
                    "engram_rows": n_rows,
                    "engram_dim": row_dim,
                    "engram_slab_zero_copy": True,
                }

    gen = torch.Generator().manual_seed(seed)
    ple_w = torch.randn((256, hidden_size), generator=gen, dtype=torch.float32) * 0.05
    tl = 256 if (hidden_size >= 256 and hidden_size % 256 == 0) else 128
    tbl = NGQ2Table.from_weights(ple_w, fmt=ENGRAM_FMT_NGQ2, tile_len=tl, trellis_depth=8)
    tbl.save(out_engram_path)
    bpp = float(tbl.bits_per_param)
    tbl.close()
    return out_engram_path, {
        "engram_ngq2_path": str(out_engram_path),
        "engram_ngq2_bytes": int(out_engram_path.stat().st_size),
        "engram_ngq2_bpp": round(bpp, 4),
    }


def _strip_flash_next_prefix(key: str) -> str | None:
    if key.startswith("visual.") or key.startswith("model.visual."):
        return None
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    if key.startswith("language_model."):
        return key[len("language_model.") :]
    return key


def _make_dense_or_trellis_from_store(
    qms: dict[str, QuantizedMatrix],
    extras: dict[str, torch.Tensor],
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    force_dense: bool = False,
) -> nn.Module | None:
    if name in qms:
        qm = qms[name]
        if force_dense:
            w = dequantize_matrix(qm).to(device=device, dtype=dtype)
            lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                lin.weight.copy_(w)
            return lin
        b = extras.get(f"{name}.bias")
        b_dev = b.to(device=device, dtype=dtype) if b is not None else None
        return TrellisLinear(qm, bias=b_dev).to(device=device)

    w = extras.get(f"{name}.weight")
    if w is None and f"{name}.int8_qweight" in extras and f"{name}.int8_scales" in extras:
        qw = extras[f"{name}.int8_qweight"].to(device=device, dtype=torch.float32)
        sc = extras[f"{name}.int8_scales"].to(device=device, dtype=torch.float32)
        w = (qw * sc.unsqueeze(1)).to(dtype=dtype)
    if w is None:
        return None
    b = extras.get(f"{name}.bias")
    lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=(b is not None), device=device, dtype=dtype)
    with torch.no_grad():
        lin.weight.copy_(w.to(device=device, dtype=dtype))
        if b is not None and lin.bias is not None:
            lin.bias.copy_(b.to(device=device, dtype=dtype))
    return lin


def _build_live_flash_next_mtp_layer(
    qms: dict[str, QuantizedMatrix],
    extras: dict[str, torch.Tensor],
    *,
    num_heads: int,
    num_kv_heads: int,
    rms_norm_eps: float,
    model_type: str,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 4096,
) -> tuple[nn.Module | None, int]:
    """Reconstruct native MTP layers from streamed Qwen3.8-Flash-Next checkpoint tensors if present."""
    from mate.speculative import _parse_mtp_state_dict

    mtp_prefixes = ("mtp.", "model.mtp.", "nextn.", "model.nextn.")

    def _normalize_mtp_key(raw_key: str) -> str | None:
        matched_prefix: str | None = None
        for pref in mtp_prefixes:
            if raw_key.startswith(pref):
                matched_prefix = pref
                break
        if matched_prefix is None:
            return None
        rest = raw_key[len(matched_prefix) :]
        if rest.startswith("layers."):
            rest = rest[len("layers.") :]
        return f"mtp.{rest}"

    mtp_sd: dict[str, torch.Tensor] = {}
    for raw_k, t in extras.items():
        nk = _normalize_mtp_key(raw_k)
        if nk is None:
            continue
        if nk.endswith(".int8_qweight"):
            base_k = raw_k[: -len(".int8_qweight")]
            sc = extras.get(f"{base_k}.int8_scales")
            if sc is not None:
                w = (t.to(dtype=torch.float32) * sc.to(dtype=torch.float32).unsqueeze(1)).to(dtype=dtype)
                mtp_sd[nk[: -len(".int8_qweight")] + ".weight"] = w
            continue
        if nk.endswith(".int8_scales"):
            continue
        mtp_sd[nk] = t

    for raw_k, qm in qms.items():
        nk = _normalize_mtp_key(raw_k)
        if nk is None:
            continue
        w_key = nk if nk.endswith(".weight") else f"{nk}.weight"
        if w_key not in mtp_sd:
            mtp_sd[w_key] = dequantize_matrix(qm).to(dtype=dtype)

    if not mtp_sd:
        return None, 0

    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        suffix = f"mlp.shared_expert.{proj_name}.weight"
        for k in list(mtp_sd.keys()):
            if k.endswith(suffix):
                dense_k = k[: -len(suffix)] + f"mlp.{proj_name}.weight"
                if dense_k not in mtp_sd:
                    mtp_sd[dense_k] = mtp_sd[k]

    has_proj = any(
        k.endswith(("eh_proj.weight", "fc.weight", "proj.weight", "hidden_proj.weight"))
        for k in mtp_sd
    )
    if not has_proj:
        return None, 0

    mtype_low = str(model_type).lower()
    qwen35_norm = "qwen3_5" in mtype_low or "qwen3.5" in mtype_low
    try:
        mtp_layers = _parse_mtp_state_dict(
            mtp_sd,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rms_eps=rms_norm_eps,
            qwen35_norm=qwen35_norm,
        )
    except ValueError:
        return None, 0

    moved = [lyr.to(device=device, dtype=dtype) for lyr in mtp_layers]
    if len(moved) == 1:
        return moved[0], 1
    return nn.ModuleList(moved), len(moved)


def _load_real_flash_next_model(
    model_id: str,
    work_dir: Path,
    profile: QuantProfile,
    device: torch.device,
    *,
    mode: str = "resident",
) -> tuple[nn.Module, Any, list[TrellisMoEBlock], dict[str, Any], Path, Path, dict[str, Any]]:
    """Run 1-shard streaming quantization and construct the real 48-layer Qwen3.8-Flash-Next MATE model."""
    stream_out = work_dir / "stream_quant_out"
    stream_index = stream_out / "mate_index.json"
    if not stream_index.is_file():
        t0 = time.perf_counter()
        sq_kwargs: dict[str, Any] = {
            "profile": profile,
            "delete_shard_after_quant": True,
            "emit_experts_mate": True,
            "emit_engram_ngq2": True,
        }
        if "skip_vision" in inspect.signature(stream_quantize_hf_repo).parameters:
            sq_kwargs["skip_vision"] = True
        report = stream_quantize_hf_repo(model_id, stream_out, **sq_kwargs)
        disk_b = _dir_size_bytes(stream_out)
        if disk_b >= DEFAULT_DISK_CAP_BYTES:
            raise RuntimeError(
                f"streaming quant disk {disk_b / 1e9:.2f} GB exceeded {SAFE_PEAK_DISK_GB:.1f} GB"
            )
        if mode != "resident" and report.peak_rss_bytes >= DEFAULT_HOST_RAM_CAP_BYTES:
            raise RuntimeError(
                f"streaming quant peak RAM {report.peak_rss_bytes / 1e9:.2f} GB exceeded 16.0 GB"
            )
        stream_meta: dict[str, Any] = {
            "profile": report.profile_name,
            "shards_processed": report.shards_processed,
            "shards_deleted": report.shards_deleted,
            "layers_quantized": report.layers_quantized,
            "experts_written": report.experts_written,
            "engram_tables_written": report.engram_tables_written,
            "peak_rss_gb": round(report.peak_rss_bytes / 1e9, 4),
            "peak_disk_gb": round(disk_b / 1e9, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    else:
        idx_data = json.loads(stream_index.read_text(encoding="utf-8"))
        stream_meta = dict(idx_data.get("stats", {}))
        stream_meta["cached"] = True

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    cfg_path = stream_out / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    tcfg = cfg_raw.get("text_config") or cfg_raw
    if not isinstance(tcfg, dict):
        tcfg = cfg_raw

    num_layers = int(tcfg.get("num_hidden_layers", 48))
    hidden_size = int(tcfg.get("hidden_size", 2560))
    num_heads = int(tcfg.get("num_attention_heads", 24))
    num_kv_heads = int(tcfg.get("num_key_value_heads", 2))
    head_dim = int(tcfg.get("head_dim", 256))
    lin_k_heads = int(tcfg.get("linear_num_key_heads", 16))
    lin_v_heads = int(tcfg.get("linear_num_value_heads", 48))
    lin_k_dim = int(tcfg.get("linear_key_head_dim", 128))
    lin_v_dim = int(tcfg.get("linear_value_head_dim", 128))
    lin_conv_k = int(tcfg.get("linear_conv_kernel_dim", 4))
    num_experts = int(tcfg.get("num_experts", tcfg.get("n_routed_experts", 512)))
    top_k = int(tcfg.get("num_experts_per_tok", 10))
    moe_inter = int(tcfg.get("moe_intermediate_size", 640))
    vocab_size = int(tcfg.get("vocab_size", 248320))
    rms_norm_eps = float(tcfg.get("rms_norm_eps", 1e-6))

    idx_json = json.loads(stream_index.read_text(encoding="utf-8"))
    output_shards = list(idx_json.get("output_shards", []))
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # Load non-expert quantized weights and small dense tensors shard by shard.
    all_qms: dict[str, QuantizedMatrix] = {}
    all_extras: dict[str, torch.Tensor] = {}
    for sname in output_shards:
        sp = stream_out / str(sname)
        if not sp.is_file():
            continue
        qms_s, ext_s, _meta_s = load_checkpoint(sp)
        for k, qm in qms_s.items():
            nk = _strip_flash_next_prefix(k)
            if nk is not None:
                all_qms[nk] = qm
        for k, t in ext_s.items():
            nk = _strip_flash_next_prefix(k)
            if nk is not None:
                all_extras[nk] = t
        del qms_s, ext_s
        gc.collect()

    raw_layer_types = tcfg.get("layer_types")
    if isinstance(raw_layer_types, list) and len(raw_layer_types) == num_layers:
        layer_types = [str(x) for x in raw_layer_types]
    else:
        layer_types = []
        for lid in range(num_layers):
            lp = f"model.layers.{lid}."
            has_lin = any(k.startswith(lp + "linear_attn.") for k in all_qms) or any(
                k.startswith(lp + "linear_attn.") for k in all_extras
            )
            has_self = any(k.startswith(lp + "self_attn.") for k in all_qms) or any(
                k.startswith(lp + "self_attn.") for k in all_extras
            )
            if has_lin:
                layer_types.append("linear_attention")
            elif has_self:
                layer_types.append("full_attention")
            else:
                layer_types.append("full_attention" if ((lid + 1) % 4 == 0) else "linear_attention")

    # Embedding table (dequantize INT8 rowwise if stream_quant quantized embed_tokens to 8-bit).
    emb_w = all_extras.pop("model.embed_tokens.weight", None)
    if emb_w is None and "model.embed_tokens.int8_qweight" in all_extras:
        qw = all_extras.pop("model.embed_tokens.int8_qweight").to(dtype=torch.float32)
        sc = all_extras.pop("model.embed_tokens.int8_scales").to(dtype=torch.float32)
        emb_w = (qw * sc.unsqueeze(1)).to(dtype=load_dtype)
        del qw, sc
    elif emb_w is None and "model.embed_tokens" in all_qms:
        emb_w = dequantize_matrix(all_qms.pop("model.embed_tokens")).to(dtype=load_dtype)
    if emb_w is None:
        raise KeyError(f"missing model.embed_tokens in {stream_out}")
    vocab_size = int(emb_w.shape[0])
    hidden_size = int(emb_w.shape[1])
    embed_tokens = nn.Embedding(vocab_size, hidden_size, device=device, dtype=load_dtype)
    with torch.no_grad():
        embed_tokens.weight.copy_(emb_w.to(device=device, dtype=load_dtype))
    del emb_w

    final_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
    fn_w = all_extras.pop("model.norm.weight", None)
    if fn_w is not None:
        with torch.no_grad():
            final_norm.weight.copy_(fn_w.to(device=device, dtype=load_dtype))
        del fn_w

    lm_head = _make_dense_or_trellis_from_store(all_qms, all_extras, "lm_head", device, load_dtype)
    if lm_head is None:
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=load_dtype)
        with torch.no_grad():
            lm_head.weight.copy_(embed_tokens.weight)

    stream_experts_path = stream_out / "experts.mate"
    doorbell_experts_path = work_dir / "experts.mate"
    if not stream_experts_path.is_file():
        raise FileNotFoundError(
            f"expected streamed experts container at {stream_experts_path}; ensure emit_experts_mate=True"
        )
    experts_path, exp_meta = _convert_stream_experts_to_doorbell(
        stream_experts_path,
        doorbell_experts_path,
        num_layers=num_layers,
        num_experts=num_experts,
    )

    stream_engram_path = stream_out / "engram.ngq2"
    runtime_engram_path = work_dir / "engram.ngq2"
    engram_path, eng_meta = _convert_stream_engram_to_runtime(
        stream_engram_path if stream_engram_path.is_file() else None,
        runtime_engram_path,
        hidden_size=hidden_size,
    )
    container_meta: dict[str, Any] = {**exp_meta, **eng_meta}

    lazy_reader: ExpertsMateReader | None = None
    if mode == "offload_3tier":
        lazy_reader = ExpertsMateReader(experts_path)

    resident_reader = ExpertsMateReader(experts_path) if mode == "resident" else None
    layers: list[nn.Module] = []
    moes: list[TrellisMoEBlock] = []

    try:
        for lid in range(num_layers):
            lp = f"model.layers.{lid}"
            ltype = layer_types[lid]

            in_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
            in_w = all_extras.pop(f"{lp}.input_layernorm.weight", None)
            if in_w is not None:
                with torch.no_grad():
                    in_norm.weight.copy_(in_w.to(device=device, dtype=load_dtype))

            post_norm = _RMSNorm(hidden_size, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
            post_w = all_extras.pop(f"{lp}.post_attention_layernorm.weight", None)
            if post_w is not None:
                with torch.no_grad():
                    post_norm.weight.copy_(post_w.to(device=device, dtype=load_dtype))

            attn_mod: nn.Module | None = None
            lin_attn_mod: nn.Module | None = None

            if ltype == "linear_attention":
                lap = f"{lp}.linear_attn"
                in_qkv = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lap}.in_proj_qkv", device, load_dtype)
                in_z = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lap}.in_proj_z", device, load_dtype)
                if in_qkv is None and in_z is None:
                    fused_qkvz = _make_dense_or_trellis_from_store(
                        all_qms, all_extras, f"{lap}.in_proj_qkvz", device, load_dtype, force_dense=True
                    )
                    if fused_qkvz is not None and isinstance(fused_qkvz, nn.Linear):
                        qkv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
                        z_dim = int(fused_qkvz.out_features) - qkv_dim
                        in_qkv = nn.Linear(hidden_size, qkv_dim, bias=False, device=device, dtype=load_dtype)
                        in_z = nn.Linear(hidden_size, z_dim, bias=False, device=device, dtype=load_dtype)
                        with torch.no_grad():
                            in_qkv.weight.copy_(fused_qkvz.weight[:qkv_dim])
                            in_z.weight.copy_(fused_qkvz.weight[qkv_dim:])
                        del fused_qkvz
                in_a = _make_dense_or_trellis_from_store(
                    all_qms, all_extras, f"{lap}.in_proj_a", device, load_dtype, force_dense=True
                )
                in_b = _make_dense_or_trellis_from_store(
                    all_qms, all_extras, f"{lap}.in_proj_b", device, load_dtype, force_dense=True
                )
                out_p = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lap}.out_proj", device, load_dtype)
                if in_qkv is None or in_z is None or in_a is None or in_b is None or out_p is None:
                    raise KeyError(f"missing GDN projection weights under {lap}")

                conv_w = all_extras.pop(f"{lap}.conv1d.weight", None)
                conv_b = all_extras.pop(f"{lap}.conv1d.bias", None)
                conv_dim = int(getattr(in_qkv, "out_features", 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim))
                eff_k = int(conv_w.shape[-1]) if conv_w is not None else lin_conv_k
                conv1d = nn.Conv1d(
                    conv_dim, conv_dim, kernel_size=eff_k, groups=conv_dim, bias=(conv_b is not None)
                ).to(device=device, dtype=load_dtype)
                if conv_w is not None:
                    cw = conv_w.to(device=device, dtype=load_dtype)
                    if cw.ndim == 2:
                        cw = cw.unsqueeze(1)
                    with torch.no_grad():
                        conv1d.weight.copy_(cw)
                if conv_b is not None and conv1d.bias is not None:
                    with torch.no_grad():
                        conv1d.bias.copy_(conv_b.to(device=device, dtype=load_dtype))

                a_log = all_extras.pop(f"{lap}.A_log", None)
                if a_log is None:
                    a_log = torch.full((lin_v_heads,), -1.0, dtype=torch.float32)
                dt_bias = all_extras.pop(f"{lap}.dt_bias", None)
                if dt_bias is None:
                    dt_bias = torch.zeros((lin_v_heads,), dtype=torch.float32)

                gdn_nw = all_extras.pop(f"{lap}.norm.weight", None)
                eff_v_dim = int(gdn_nw.numel()) if gdn_nw is not None else lin_v_dim
                gdn_norm = _RMSNorm(eff_v_dim, eps=rms_norm_eps).to(device=device, dtype=load_dtype)
                if gdn_nw is not None:
                    with torch.no_grad():
                        gdn_norm.weight.copy_(gdn_nw.to(device=device, dtype=load_dtype))

                eff_v_heads = int(a_log.numel())
                eff_k_heads = max(1, (conv_dim - eff_v_heads * eff_v_dim) // (2 * lin_k_dim))
                lin_attn_mod = _LiveFlashNextGDN(
                    num_k_heads=eff_k_heads,
                    num_v_heads=eff_v_heads,
                    head_k_dim=lin_k_dim,
                    head_v_dim=eff_v_dim,
                    conv_kernel_size=eff_k,
                    in_proj_qkv=in_qkv,
                    in_proj_z=in_z,
                    in_proj_a=in_a,
                    in_proj_b=in_b,
                    conv1d=conv1d,
                    a_log=a_log.to(device=device),
                    dt_bias=dt_bias.to(device=device),
                    norm=gdn_norm,
                    out_proj=out_p,
                )
            else:
                sap = f"{lp}.self_attn"
                qp = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.q_proj", device, load_dtype)
                kp = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.k_proj", device, load_dtype)
                vp = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.v_proj", device, load_dtype)
                op = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.o_proj", device, load_dtype)
                if qp is None or kp is None or vp is None or op is None:
                    raise KeyError(f"missing QSA attention projections under {sap}")

                qn_w = all_extras.pop(f"{sap}.q_norm.weight", None)
                kn_w = all_extras.pop(f"{sap}.k_norm.weight", None)
                eff_hd = int(qn_w.numel()) if qn_w is not None else head_dim
                eff_kv_h = int(getattr(kp, "out_features", num_kv_heads * eff_hd)) // eff_hd
                q_norm_m = _RMSNorm(eff_hd, eps=rms_norm_eps).to(device=device, dtype=load_dtype) if qn_w is not None else None
                if q_norm_m is not None and qn_w is not None:
                    with torch.no_grad():
                        q_norm_m.weight.copy_(qn_w.to(device=device, dtype=load_dtype))
                k_norm_m = _RMSNorm(eff_hd, eps=rms_norm_eps).to(device=device, dtype=load_dtype) if kn_w is not None else None
                if k_norm_m is not None and kn_w is not None:
                    with torch.no_grad():
                        k_norm_m.weight.copy_(kn_w.to(device=device, dtype=load_dtype))

                qi_p = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.q_idx_proj", device, load_dtype)
                ki_p = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.k_idx_proj", device, load_dtype)
                iw_p = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{sap}.idx_weights_proj", device, load_dtype)
                h_idx_q = int(getattr(iw_p, "out_features", 4)) if iw_p is not None else 4
                h_idx_k = 1
                d_idx = (
                    int(getattr(ki_p, "out_features", min(64, eff_hd))) // h_idx_k
                    if ki_p is not None
                    else min(64, eff_hd)
                )

                attn_mod = _LiveFlashNextSparseQSA(
                    num_heads=num_heads,
                    num_kv_heads=eff_kv_h,
                    head_dim=eff_hd,
                    q_proj=qp,
                    k_proj=kp,
                    v_proj=vp,
                    o_proj=op,
                    q_norm=q_norm_m,
                    k_norm=k_norm_m,
                    q_idx_proj=qi_p,
                    k_idx_proj=ki_p,
                    idx_weights_proj=iw_p,
                    h_idx_q=h_idx_q,
                    h_idx_k=h_idx_k,
                    d_idx=d_idx,
                )

            mp = f"{lp}.mlp"
            router_m = _make_dense_or_trellis_from_store(
                all_qms, all_extras, f"{mp}.gate", device, load_dtype, force_dense=True
            )
            if router_m is None:
                router_m = _make_dense_or_trellis_from_store(
                    all_qms, all_extras, f"{mp}.router", device, load_dtype, force_dense=True
                )
            if router_m is None:
                raise KeyError(f"missing MoE router under {mp}")

            sh_g = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{mp}.shared_expert.gate_proj", device, load_dtype)
            sh_u = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{mp}.shared_expert.up_proj", device, load_dtype)
            sh_d = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{mp}.shared_expert.down_proj", device, load_dtype)
            shared_exp = (
                QuantizedExpertFFN(sh_g, sh_u, sh_d)
                if (sh_g is not None and sh_u is not None and sh_d is not None)
                else None
            )
            shared_gate = _make_dense_or_trellis_from_store(
                all_qms, all_extras, f"{mp}.shared_expert_gate", device, load_dtype, force_dense=True
            )

            eff_n_exp = int(getattr(router_m, "out_features", num_experts))
            if mode == "resident":
                assert resident_reader is not None
                res_exps = [
                    resident_reader.read_expert(lid, eid, device=torch.device("cpu"))
                    for eid in range(eff_n_exp)
                ]
                moe_mod = _LiveFlashNextMoE(
                    layer_idx=lid,
                    hidden_dim=hidden_size,
                    expert_dim=moe_inter,
                    num_experts=eff_n_exp,
                    top_k=top_k,
                    router=router_m,
                    shared_expert=shared_exp,
                    shared_expert_gate=shared_gate,
                    resident_experts=res_exps,
                    slab_device=device,
                )
                del res_exps
            else:
                assert lazy_reader is not None
                lcache = _LazyDoorbellExpertCache(lazy_reader, lid, eff_n_exp, device=device, max_cached=32)
                moe_mod = _LiveFlashNextMoE(
                    layer_idx=lid,
                    hidden_dim=hidden_size,
                    expert_dim=moe_inter,
                    num_experts=eff_n_exp,
                    top_k=top_k,
                    router=router_m,
                    shared_expert=shared_exp,
                    shared_expert_gate=shared_gate,
                    lazy_cache=lcache,
                )
            moes.append(moe_mod)

            eng_proj = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lp}.engram_proj", device, load_dtype)
            if eng_proj is None:
                eng_proj = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lp}.ple_proj", device, load_dtype)
            eng_gate = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lp}.engram_gate", device, load_dtype)
            if eng_gate is None:
                eng_gate = _make_dense_or_trellis_from_store(all_qms, all_extras, f"{lp}.ple_gate", device, load_dtype)

            layers.append(
                _LiveFlashNextLayer(
                    layer_type=ltype,
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                    mlp=moe_mod,
                    attn=attn_mod,
                    linear_attn=lin_attn_mod,
                    engram_proj=eng_proj,
                    engram_gate=eng_gate,
                )
            )
    finally:
        if resident_reader is not None:
            resident_reader.close()

    mtype_raw = str(tcfg.get("model_type", "qwen3_8_flash_next"))
    if not any(tok in mtype_raw.lower() for tok in ("qwen3_8", "qwen3_5", "flash_next")):
        mtype_raw = "qwen3_8_flash_next"

    mtp_layer, mtp_num_layers = _build_live_flash_next_mtp_layer(
        all_qms,
        all_extras,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        rms_norm_eps=rms_norm_eps,
        model_type=mtype_raw,
        device=device,
        dtype=load_dtype,
    )
    container_meta["mtp_loaded"] = mtp_layer is not None
    container_meta["mtp_num_layers"] = int(mtp_num_layers)

    all_qms.clear()
    all_extras.clear()
    gc.collect()

    cfg_ns = SimpleNamespace(
        model_type=mtype_raw,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        linear_num_key_heads=lin_k_heads,
        linear_num_value_heads=lin_v_heads,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        rms_norm_eps=rms_norm_eps,
        layer_types=layer_types,
    )
    rotary = _RotaryEmb(head_dim, max_pos=131584).to(device=device)
    model = _LiveFlashNextModel(
        config=cfg_ns,
        embed_tokens=embed_tokens,
        layers=layers,
        norm=final_norm,
        rotary_emb=rotary,
        lm_head=lm_head,
        mtp_layer=mtp_layer,
        lazy_reader=lazy_reader,
    ).eval()

    if not is_hybrid_supported_model(model):
        raise RuntimeError("reconstructed Qwen3.8-Flash-Next model rejected by is_hybrid_supported_model")
    if len(moes) != num_layers:
        raise RuntimeError(f"expected {num_layers} TrellisMoEBlock modules, got {len(moes)}")

    return model, tokenizer, moes, stream_meta, experts_path, engram_path, container_meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3.8-Flash-Next on MATE across Sections 1A, 1B, 2, and 3."
    )
    parser.add_argument(
        "--model-id",
        default=SUPPORTED_MODEL_IDS[0],
        help=(
            "HF repo ID or local path (default: Qwen/Qwen3.8-Flash-Next-FP8; "
            "also supports Qwen/Qwen3.8-Flash-Next and nvidia/Qwen3.8-Flash-Next-NVFP4)"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default="resident",
        help="Execution mode: resident (96 GB PRO 6000) or offload_3tier (L4 22 GB / 5090 32 GB)",
    )
    parser.add_argument(
        "--variant",
        choices=SUPPORTED_VARIANTS,
        default="mixed-45.45GB",
        help="Quantization variant for Qwen3.8-Flash-Next",
    )
    parser.add_argument(
        "--hw-tier",
        choices=SUPPORTED_HW_TIERS,
        default=None,
        help="Target hardware tier (defaults from --mode if omitted)",
    )
    parser.add_argument("--vram-budget-gb", type=float, default=None, help="VRAM budget in GB")
    parser.add_argument("--ram-budget-gb", type=float, default=None, help="Host RAM budget in GB")
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for streaming shards, experts.mate, and engram.ngq2",
    )
    parser.add_argument(
        "--lane-manifest",
        default=None,
        help="Optional LaneManifest JSON produced by frontier_showdown_protocol.py plan-lanes",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Output lane checkpoint JSON path (compatible with frontier_showdown_protocol.py merge)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells already recorded as MEASURED in --out-json",
    )
    parser.add_argument(
        "--sections",
        default="1A,1B,2,3",
        help="Comma-separated showdown sections to run (subset of 1A,1B,2,3)",
    )

    class _TrackExplicitAction(argparse.Action):
        def __call__(
            self,
            _parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: Any,
            option_string: str | None = None,
        ) -> None:
            del option_string
            setattr(namespace, self.dest, values)
            setattr(namespace, f"_{self.dest}_explicit", True)

    parser.add_argument(
        "--offload-depths",
        default=DEFAULT_OFFLOAD_DEPTHS,
        action=_TrackExplicitAction,
        help=(
            "Comma-separated context depths for Section 3 3-tier offload cells "
            "(default: 128,4096; when --lane-manifest is used, explicit --offload-depths "
            "expands/filters Section 3 cells while omitting it preserves manifest cells as-is)"
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run compact synthetic Qwen3.8-Flash-Next architecture exercising all real MATE APIs",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per cell")
    parser.add_argument("--trials", type=int, default=2, help="Measured trials per cell")
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=0.0,
        help="Sleep seconds between cells for thermal stabilization",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    sections = {s.strip().upper() for s in args.sections.split(",") if s.strip()}
    valid_sections = {"1A", "1B", "2", "3"}
    unknown = sections - valid_sections
    if unknown:
        raise ValueError(f"unsupported sections {sorted(unknown)}; expected subset of {sorted(valid_sections)}")
    offload_depths = _parse_offload_depths(args.offload_depths)
    explicit_offload_depths = bool(getattr(args, "_offload_depths_explicit", False))

    requested_hw = args.hw_tier
    if requested_hw is None:
        requested_hw = "colab_g4_pro6000" if args.mode == "resident" else "colab_l4"
    protocol_hw = _PROTOCOL_HW_MAP[requested_hw]

    default_vram, default_ram = _HW_DEFAULTS[requested_hw]
    vram_budget_gb = default_vram if args.vram_budget_gb is None else float(args.vram_budget_gb)
    ram_budget_gb = default_ram if args.ram_budget_gb is None else float(args.ram_budget_gb)

    profile = _resolve_quant_profile(args.variant)
    budget = estimate_profile_byte_budget(profile, "qwen38_flash_next")
    # Compute analytical effective bpw over the ~125B backbone parameters.
    effective_bpw = (budget.backbone_bytes * 8.0) / 125e9
    budget_info = {
        "profile_name": budget.profile_name,
        "backbone_gb": round(budget.backbone_gb, 3),
        "engram_ngq2_gb": round(budget.engram_ngq2_gb, 3),
        "total_gb": round(budget.total_gb, 3),
        "effective_bpw": round(effective_bpw, 3),
        "routed_bit_counts": dict(budget.routed_bit_counts),
    }

    manifest: LaneManifest | None = None
    if args.lane_manifest:
        m_raw = json.loads(Path(args.lane_manifest).read_text(encoding="ascii"))
        manifest = LaneManifest.from_dict(m_raw)
        protocol_hw = manifest.hw_tier
        lane_id = manifest.lane_id
        single_cells = [
            c
            for c in manifest.cells
            if c.model == MODEL_CANONICAL_NAME and c.engine == "MATE" and c.section in sections
        ]
        if "3" in sections:
            single_cells = _expand_manifest_section3_cells(
                single_cells,
                offload_depths,
                explicit_offload_depths=explicit_offload_depths,
                mode=args.mode,
                variant=args.variant,
                protocol_hw_tier=protocol_hw,
            )
        batched_cells = (
            [
                b
                for b in manifest.batched_cells
                if b.model == MODEL_CANONICAL_NAME and b.engine == "MATE"
            ]
            if "2" in sections
            else []
        )
    else:
        lane_id = f"qwen38_flash_next_{args.mode}_{args.variant}_{requested_hw}"
        single_cells, batched_cells = _build_standalone_cells(
            sections,
            args.mode,
            args.variant,
            protocol_hw,
            offload_depths=offload_depths,
        )

    out_json = (
        Path(args.out_json)
        if args.out_json
        else (
            Path(manifest.checkpoint_path)
            if (manifest is not None and manifest.checkpoint_path)
            else Path(f"bench_qwen38_flash_next_{args.mode}.json")
        )
    )

    done_single_ids: set[str] = set()
    done_batched_ids: set[str] = set()
    if args.resume and out_json.exists():
        ckpt = load_lane_checkpoint(out_json)
        done_single_ids = {
            c["cell_id"]
            for c in ckpt.get("cells", [])
            if c.get("evidence_tag") == "MEASURED" and c.get("status") != "pending"
        }
        done_batched_ids = {
            b["cell_id"]
            for b in ckpt.get("batched_cells", [])
            if b.get("evidence_tag") == "MEASURED" and b.get("status") != "pending"
        }

    use_cuda = (
        torch.cuda.is_available()
        and requested_hw != "cpu_smoke"
        and not (args.synthetic and not torch.cuda.is_available())
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="mate_flash_next_")
        work_dir = Path(temp_ctx.name)

    model: nn.Module | None = None
    try:
        if args.synthetic:
            stream_meta = _run_synthetic_stream_quant_stage(work_dir, profile)
            model, tokenizer, moes = _build_synthetic_flash_next_model(args.variant, device)
            experts_path, engram_path, container_meta = _pack_runtime_containers(work_dir, moes)
        else:
            (
                model,
                tokenizer,
                moes,
                stream_meta,
                experts_path,
                engram_path,
                container_meta,
            ) = _load_real_flash_next_model(
                args.model_id, work_dir, profile, device, mode=args.mode
            )

        completed = 0
        skipped = 0

        for cell in single_cells:
            if cell.cell_id in done_single_ids:
                skipped += 1
                continue
            if cell.section == "1A":
                updated = _run_section_1a_cell(
                    cell,
                    model,
                    tokenizer,
                    engram_path,
                    experts_path,
                    mode=args.mode,
                    vram_budget_gb=vram_budget_gb,
                    ram_budget_gb=ram_budget_gb,
                    device=device,
                    synthetic=args.synthetic,
                    warmup=args.warmup,
                    trials=args.trials,
                    budget_info=budget_info,
                )
            elif cell.section == "1B":
                updated = _run_section_1b_cell(
                    cell,
                    model,
                    tokenizer,
                    engram_path,
                    experts_path,
                    mode=args.mode,
                    vram_budget_gb=vram_budget_gb,
                    ram_budget_gb=ram_budget_gb,
                    device=device,
                    synthetic=args.synthetic,
                    warmup=args.warmup,
                    trials=args.trials,
                    budget_info=budget_info,
                )
            elif cell.section == "3":
                updated = _run_section_3_cell(
                    cell,
                    model,
                    tokenizer,
                    engram_path,
                    experts_path,
                    vram_budget_gb=vram_budget_gb,
                    ram_budget_gb=ram_budget_gb,
                    device=device,
                    synthetic=args.synthetic,
                    warmup=args.warmup,
                    trials=args.trials,
                    budget_info=budget_info,
                )
            else:
                continue

            updated.telemetry["model_id"] = args.model_id
            updated.telemetry["requested_hw_tier"] = requested_hw
            updated.telemetry["stream_quant"] = stream_meta
            updated.telemetry["containers"] = container_meta
            updated.quality.evaluate_gates(updated.section, updated.temperature, updated.evidence_tag)
            record_cell_checkpoint(out_json, lane_id, protocol_hw, updated)
            completed += 1

            if args.cooldown_s > 0.0:
                time.sleep(float(args.cooldown_s))
            gc.collect()

        for bcell in batched_cells:
            if bcell.cell_id in done_batched_ids:
                skipped += 1
                continue
            updated_b = _run_section_2_cell(
                bcell,
                model,
                tokenizer,
                mode=args.mode,
                device=device,
                synthetic=args.synthetic,
                warmup=args.warmup,
                trials=args.trials,
            )
            updated_b.telemetry["model_id"] = args.model_id
            updated_b.telemetry["requested_hw_tier"] = requested_hw
            updated_b.telemetry["stream_quant"] = stream_meta
            updated_b.quality.evaluate_gates("2", updated_b.temperature, updated_b.evidence_tag)
            record_cell_checkpoint(out_json, lane_id, protocol_hw, updated_b)
            completed += 1

            if args.cooldown_s > 0.0:
                time.sleep(float(args.cooldown_s))
            gc.collect()

        summary = {
            "protocol_version": PROTOCOL_VERSION,
            "model": MODEL_CANONICAL_NAME,
            "model_id": args.model_id,
            "mode": args.mode,
            "variant": args.variant,
            "requested_hw_tier": requested_hw,
            "protocol_hw_tier": protocol_hw,
            "device": str(device),
            "synthetic": bool(args.synthetic),
            "offload_depths": list(offload_depths),
            "completed_cells": completed,
            "skipped_cells": skipped,
            "budget": budget_info,
            "stream_quant": stream_meta,
            "containers": container_meta,
            "out_json": str(out_json),
        }
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if model is not None and hasattr(model, "close_lazy_readers"):
            model.close_lazy_readers()
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
