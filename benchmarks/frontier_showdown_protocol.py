#!/usr/bin/env python3
"""Frontier Showdown #2 benchmark protocol, lane dispatcher, and scoreboard compiler.

Self-contained, stdlib-only harness designed to run identically across local dev,
Google Colab L4 / Blackwell G4 VMs, and Track C RunPod RTX 5090 pods without
requiring unmerged engine or kernel code at import time.

All scoreboards enforce strict apples-to-apples comparisons:
- Section 1A: Single-stream pure autoregressive (B=1, M=1)
- Section 1B: Single-stream lossless speculative (B=1, exact target distribution)
- Section 2:  Batched-stream (B=8/16/32/64) against batch-capable engines only,
              reporting both wall-clock total tok/s and summed stream tok/s
- Section 3:  Strictly-lossless hybrid GPU+RAM/NVMe offload (0.000e+00 PSR diff)
- Section 4:  Pure-CPU DDR5 decode and DeepSeek-V4.1 primitive microbenchmarks
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any


PROTOCOL_VERSION = "2.0.0"

SECTIONS = ("1A", "1B", "2", "3", "4")

MODELS = (
    "Inkling-2-Mini",
    "Qwen3.8-Flash-Next",
    "Qwen3.8-27B",
    "Hy4-Flash",
    "DeepSeek-V4.1-Flash",
    "Qwen4-35B-A3B",
)

HW_TIERS = (
    "colab_l4",
    "colab_g4_pro6000",
    "runpod_5090",
    "cpu_ddr5",
    "local_4090",
)

SINGLE_STREAM_DEPTHS: dict[str, tuple[int, ...]] = {
    "Inkling-2-Mini": (128, 4096, 32768, 131072, 254000),
    "Qwen3.8-Flash-Next": (128, 4096, 32768, 131072),
    "Qwen3.8-27B": (128, 4096, 32768, 131072),
    "Hy4-Flash": (128, 4096, 32768, 131072),
    "Qwen4-35B-A3B": (128, 4096, 32768, 65536, 131072),
}

BATCHED_GRID: dict[str, dict[str, tuple[int, ...]]] = {
    "Inkling-2-Mini": {
        "batch_sizes": (8, 16, 32, 64),
        "contexts": (640, 2048, 4096, 8192),
    },
    "Qwen3.8-27B": {
        "batch_sizes": (8, 16, 64),
        "contexts": (1024, 8192),
    },
    "Qwen3.8-Flash-Next": {
        "batch_sizes": (8, 16, 32, 64),
        "contexts": (1024, 8192),
    },
    "Hy4-Flash": {
        "batch_sizes": (8, 16, 32, 64),
        "contexts": (1024, 8192),
    },
}

MODEL_CACHE_FOOTPRINT_GB: dict[str, float] = {
    "Inkling-2-Mini": 22.0,
    "Qwen3.8-27B": 54.0,
    "Qwen3.8-Flash-Next": 135.0,
    "Hy4-Flash": 162.0,
    "DeepSeek-V4.1-Flash": 0.5,  # synthetic primitive tensors only on Colab
    "Qwen4-35B-A3B": 36.1,  # ggml-org Q4_K_M GGUF incl. 20B n-gram table
}

COLAB_DISK_LIMIT_GB = 235.0
SAFE_PEAK_DISK_GB = 180.0
COLAB_DOWNLOAD_POLL_INTERVAL_S = 75
G4_503_BACKOFF_SCHEDULE_S = (30, 60, 120, 240, 300)


@dataclass(frozen=True)
class EngineSpec:
    name: str
    supported_sections: tuple[str, ...]
    supported_models: tuple[str, ...]
    supported_hw: tuple[str, ...]
    supports_batching: bool
    max_batch_size: int | None
    supports_speculative: bool
    supports_offload: bool
    supports_cpu: bool
    lossy: bool = False
    lossy_reason: str = ""
    max_ctx_at_b64: int | None = None
    notes: str = ""


RIVAL_CATALOG: dict[str, EngineSpec] = {
    "MATE": EngineSpec(
        name="MATE",
        supported_sections=("1A", "1B", "2", "3", "4"),
        supported_models=MODELS,
        supported_hw=HW_TIERS,
        supports_batching=True,
        max_batch_size=384,
        supports_speculative=True,
        supports_offload=True,
        supports_cpu=True,
        notes="Unified CUDA + Mojo 1.2 lossless engine (CPTC-TQIR, R4KV, H2-FP8, ForeSpark, 3-tier Doorbell)",
    ),
    "ingine": EngineSpec(
        name="ingine",
        supported_sections=("1A", "1B"),
        supported_models=("Inkling-2-Mini",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="satellitedown sm_120a single-stream Inkling-2-Mini specialist (B=1 only)",
    ),
    "ingine-batch": EngineSpec(
        name="ingine-batch",
        supported_sections=("2",),
        supported_models=("Inkling-2-Mini",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        max_ctx_at_b64=640,
        notes="satellitedown batched Inkling-2-Mini engine; contiguous BF16 KV caps B=64 at ctx=640 on 32 GB",
    ),
    "fngine": EngineSpec(
        name="fngine",
        supported_sections=("1A", "1B", "3"),
        supported_models=("Qwen3.8-Flash-Next",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=True,
        supports_offload=True,
        supports_cpu=False,
        notes="satellitedown 1x5090 + AVX-512 Qwen3.8-Flash-Next engine (concurrency=1 only)",
    ),
    "cinference": EngineSpec(
        name="cinference",
        supported_sections=("1A", "1B"),
        supported_models=("Qwen3.8-27B",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="satellitedown Qwen3.8-27B single-stream engine with DFlash2-15 + verify tree",
    ),
    "CIRU-EXL3-SGLang": EngineSpec(
        name="CIRU-EXL3-SGLang",
        supported_sections=("1A", "1B", "2"),
        supported_models=("Qwen3.8-27B",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="satellitedown EXL3 + NVFP4-KV SGLang fork for Qwen3.8-27B",
    ),
    "Basalt": EngineSpec(
        name="Basalt",
        supported_sections=("1A", "1B", "2"),
        supported_models=("Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next", "Hy4-Flash"),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=16,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="Hard sm_120/sm_121 lock (refuses sm_89 L4); batch_driver caps 27B at B=16, MoE at B=8",
    ),
    "Strata": EngineSpec(
        name="Strata",
        supported_sections=("1A", "2", "3"),
        supported_models=("Inkling-2-Mini", "Qwen3.8-Flash-Next"),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=False,
        notes="Upstream lossless Strata (3-way VRAM/PCIe/RAM co-exec)",
    ),
    "Strata-HotRod": EngineSpec(
        name="Strata-HotRod",
        supported_sections=("3",),
        supported_models=("Qwen3.8-Flash-Next",),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=False,
        lossy=True,
        lossy_reason="Replaces missed ranks 3-9/10 with VRAM stand-in experts and applies learned expert masking",
        notes="Quarantined: violates strictly-lossless execution contract",
    ),
    "SmallTide": EngineSpec(
        name="SmallTide",
        supported_sections=("1A", "3"),
        supported_models=("Qwen3.8-Flash-Next",),
        supported_hw=("runpod_5090",),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=False,
        lossy=True,
        lossy_reason="Lossy expert skipping (~95.9% top-1 agreement)",
        notes="Quarantined: violates strictly-lossless execution contract",
    ),
    "QEngine": EngineSpec(
        name="QEngine",
        supported_sections=("1A", "1B", "2", "3"),
        supported_models=("Qwen3.8-Flash-Next",),
        supported_hw=("runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=16,
        supports_speculative=True,
        supports_offload=True,
        supports_cpu=False,
        notes="bpx03/QEngine with FLASH_KV=ram and AutoRound INT4; requires >=2x5090 or >=64 GB VRAM",
    ),
    "Betelgeuse": EngineSpec(
        name="Betelgeuse",
        supported_sections=("1A", "2", "3"),
        supported_models=("Inkling-2-Mini", "Qwen3.8-Flash-Next"),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=False,
        notes="Byte-exact (0.000e+00 diff) GPU doorbell + exclusive pinned-RAM victim cache offload",
    ),
    "vLLM": EngineSpec(
        name="vLLM",
        supported_sections=("1A", "1B", "2"),
        supported_models=("Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next"),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=256,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="Production continuous-batching baseline; supports DSpark on Inkling-2-Mini",
    ),
    "SGLang": EngineSpec(
        name="SGLang",
        supported_sections=("1A", "1B", "2"),
        supported_models=("Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next", "Hy4-Flash"),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=256,
        supports_speculative=True,
        supports_offload=False,
        supports_cpu=False,
        notes="RadixAttention continuous-batching baseline",
    ),
    "ExLlamaV3": EngineSpec(
        name="ExLlamaV3",
        supported_sections=("1A", "2"),
        supported_models=("Qwen3.8-27B",),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000"),
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=False,
        supports_offload=False,
        supports_cpu=False,
        notes="EXL3 low-bit baseline for Qwen3.8-27B",
    ),
    "llama.cpp": EngineSpec(
        name="llama.cpp",
        supported_sections=("1A", "2", "3", "4"),
        supported_models=MODELS,
        supported_hw=HW_TIERS,
        supports_batching=True,
        max_batch_size=64,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=True,
        notes="Portable GGUF GPU, hybrid offload, and pure-CPU baseline",
    ),
    "ik_llama.cpp": EngineSpec(
        name="ik_llama.cpp",
        supported_sections=("1A", "3", "4"),
        supported_models=("Qwen3.8-Flash-Next", "Inkling-2-Mini", "Qwen3.8-27B"),
        supported_hw=("colab_l4", "runpod_5090", "colab_g4_pro6000", "cpu_ddr5"),
        supports_batching=False,
        max_batch_size=1,
        supports_speculative=False,
        supports_offload=True,
        supports_cpu=True,
        notes="CPU/hybrid IQK MoE offload and DDR5 decode specialist",
    ),
}


@dataclass(frozen=True)
class EligibilityDecision:
    eligible: bool
    quarantined: bool
    reason: str
    suggested_status: str


def check_rival_eligibility(
    engine: str,
    section: str,
    model: str,
    hw_tier: str,
    batch_size: int = 1,
    context_len: int | None = None,
    lossy_override: bool = False,
) -> EligibilityDecision:
    """Enforce strict apples-to-apples rival placement across all showdown sections."""
    if section not in SECTIONS:
        return EligibilityDecision(False, False, f"unknown section {section!r}", "failed_gate")
    if model not in MODELS:
        return EligibilityDecision(False, False, f"unknown model {model!r}", "failed_gate")
    if hw_tier not in HW_TIERS:
        return EligibilityDecision(False, False, f"unknown hw_tier {hw_tier!r}", "failed_gate")
    spec = RIVAL_CATALOG.get(engine)
    if spec is None:
        return EligibilityDecision(False, False, f"unregistered engine {engine!r}", "failed_gate")

    if spec.lossy or lossy_override:
        reason = spec.lossy_reason or "entry marked lossy=True"
        return EligibilityDecision(False, True, f"quarantined lossy engine: {reason}", "quarantined_lossy")

    if model not in spec.supported_models:
        return EligibilityDecision(False, False, f"{engine} does not support model {model}", "unsupported_model")

    if hw_tier not in spec.supported_hw:
        return EligibilityDecision(False, False, f"{engine} does not support hw_tier {hw_tier}", "unsupported_arch")

    if section == "2":
        if not spec.supports_batching or (spec.max_batch_size is not None and spec.max_batch_size <= 1):
            return EligibilityDecision(
                False,
                False,
                f"{engine} is single-stream (B=1) only and cannot compete in Section 2 batched table",
                "unsupported_mode",
            )
        if batch_size < 2:
            return EligibilityDecision(False, False, "Section 2 requires batch_size >= 2", "failed_gate")
        if spec.max_batch_size is not None and batch_size > spec.max_batch_size:
            return EligibilityDecision(
                False,
                False,
                f"{engine} hard row cap is B={spec.max_batch_size} (< requested B={batch_size})",
                "row_cap_exceeded",
            )
        if (
            spec.max_ctx_at_b64 is not None
            and batch_size >= 64
            and context_len is not None
            and context_len > spec.max_ctx_at_b64
        ):
            return EligibilityDecision(
                False,
                False,
                f"{engine} exceeds B=64 context ceiling ({context_len} > {spec.max_ctx_at_b64})",
                "oom",
            )
    elif section in ("1A", "1B") and batch_size != 1:
        return EligibilityDecision(False, False, f"Section {section} requires batch_size == 1", "failed_gate")

    if section == "1B" and not spec.supports_speculative:
        return EligibilityDecision(
            False,
            False,
            f"{engine} does not support lossless speculative decoding for Section 1B",
            "unsupported_mode",
        )

    if section == "3" and not spec.supports_offload:
        return EligibilityDecision(
            False,
            False,
            f"{engine} does not support hybrid GPU+RAM/NVMe offload for Section 3",
            "unsupported_mode",
        )

    if section == "4" and hw_tier == "cpu_ddr5" and not spec.supports_cpu:
        return EligibilityDecision(
            False,
            False,
            f"{engine} does not support pure-CPU DDR5 decode for Section 4",
            "unsupported_mode",
        )

    if section not in spec.supported_sections:
        return EligibilityDecision(
            False,
            False,
            f"{engine} is not eligible for Section {section}",
            "unsupported_mode",
        )

    return EligibilityDecision(True, False, "eligible", "ok")


@dataclass
class QualityCheck:
    greedy_token_match_rate: float | None = None
    greedy_tokens_checked: int = 0
    t1_ks_pvalue: float | None = None
    t1_samples: int = 0
    wikitext2_ppl: float | None = None
    kld_vs_fp16: float | None = None
    top1_agreement: float | None = None
    psr_max_abs_diff: float | None = None
    lossless_verified: bool = True
    gate_failures: list[str] = field(default_factory=list)

    def evaluate_gates(self, section: str, temperature: float, evidence_tag: str) -> list[str]:
        """Run hard protocol gates for measured entries; published refs carry source caveats."""
        failures: list[str] = []
        if evidence_tag != "MEASURED":
            self.gate_failures = failures
            return failures

        if not self.lossless_verified:
            failures.append("lossless_verified is False")

        if section == "1B":
            if temperature == 0.0:
                if self.greedy_token_match_rate is None or self.greedy_tokens_checked < 64:
                    failures.append("missing greedy token-identity audit (>=64 tokens)")
                elif self.greedy_token_match_rate < 1.0:
                    failures.append(
                        f"greedy token identity {self.greedy_token_match_rate:.4f} < 1.0000"
                    )
            else:
                if self.t1_ks_pvalue is None or self.t1_samples < 500:
                    failures.append("missing T>0 lossless rejection-sampling KS/chi-square audit")
                elif self.t1_ks_pvalue <= 0.05:
                    failures.append(f"T>0 distribution test failed (p={self.t1_ks_pvalue:.4f} <= 0.05)")

        if section == "3":
            if self.psr_max_abs_diff is None:
                failures.append("missing PSR bit-exactness diff vs resident")
            elif self.psr_max_abs_diff != 0.0:
                failures.append(f"PSR offload diff {self.psr_max_abs_diff:.3e} != 0.000e+00")

        self.gate_failures = failures
        return failures

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "QualityCheck":
        if not raw:
            return cls()
        return cls(
            greedy_token_match_rate=raw.get("greedy_token_match_rate"),
            greedy_tokens_checked=int(raw.get("greedy_tokens_checked", 0)),
            t1_ks_pvalue=raw.get("t1_ks_pvalue"),
            t1_samples=int(raw.get("t1_samples", 0)),
            wikitext2_ppl=raw.get("wikitext2_ppl"),
            kld_vs_fp16=raw.get("kld_vs_fp16"),
            top1_agreement=raw.get("top1_agreement"),
            psr_max_abs_diff=raw.get("psr_max_abs_diff"),
            lossless_verified=bool(raw.get("lossless_verified", True)),
            gate_failures=list(raw.get("gate_failures", [])),
        )


@dataclass
class ShowdownCell:
    cell_id: str
    section: str
    model: str
    engine: str
    variant: str
    hw_tier: str
    evidence_tag: str = "PENDING"  # MEASURED | PUBLISHED REF | PENDING
    status: str = "pending"        # ok | pending | oom | unsupported_arch | row_cap_exceeded | failed_gate | quarantined_lossy
    context_depth: int = 128
    batch_size: int = 1
    temperature: float = 0.0
    workload: str = "chat"
    spec_method: str = "none"
    spec_width: int = 1
    acceptance_len: float | None = None
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None
    ttft_ms: float | None = None
    itl_ms: float | None = None
    peak_vram_gb: float | None = None
    host_ram_gb: float | None = None
    nvme_gb: float | None = None
    vram_hit_rate: float | None = None
    ssd_read_mb_per_tok: float | None = None
    bpw: float | None = None
    lossy: bool = False
    lossy_reason: str = ""
    quality: QualityCheck = field(default_factory=QualityCheck)
    telemetry: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["quality"] = self.quality.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ShowdownCell":
        data = dict(raw)
        data["quality"] = QualityCheck.from_dict(data.get("quality"))
        return cls(**data)


@dataclass
class BatchedCell:
    cell_id: str
    model: str
    engine: str
    variant: str
    hw_tier: str
    batch_size: int
    context_len: int
    section: str = "2"
    evidence_tag: str = "PENDING"
    status: str = "pending"
    temperature: float = 0.0
    workload: str = "batch64_640"
    spec_method: str = "none"
    spec_width: int = 1
    wall_clock_total_tok_s: float | None = None
    summed_stream_tok_s: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p99_ms: float | None = None
    itl_p50_ms: float | None = None
    itl_p99_ms: float | None = None
    peak_vram_gb: float | None = None
    max_ctx_at_b64: int | None = None
    lossy: bool = False
    lossy_reason: str = ""
    quality: QualityCheck = field(default_factory=QualityCheck)
    telemetry: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["quality"] = self.quality.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BatchedCell":
        data = dict(raw)
        data["quality"] = QualityCheck.from_dict(data.get("quality"))
        return cls(**data)


@dataclass(frozen=True)
class StreamTiming:
    request_id: int
    t_sent_s: float
    t_first_tok_s: float
    t_last_tok_s: float
    completion_tokens: int


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_dual_batched_metrics(streams: list[StreamTiming]) -> dict[str, float]:
    """Compute both wall-clock total tok/s (Strata/ingine-batch protocol) and summed stream tok/s."""
    if not streams:
        raise ValueError("streams must be non-empty")

    t_first_sent = min(s.t_sent_s for s in streams)
    t_last_done = max(s.t_last_tok_s for s in streams)
    wall_elapsed = t_last_done - t_first_sent
    if wall_elapsed <= 0.0:
        raise ValueError("total wall-clock elapsed time must be > 0")

    total_completion_tokens = 0
    summed_stream_tok_s = 0.0
    ttfts_ms: list[float] = []
    itls_ms: list[float] = []

    for s in streams:
        if s.completion_tokens < 2:
            raise ValueError(f"request {s.request_id} needs completion_tokens >= 2 for ITL")
        if s.t_first_tok_s < s.t_sent_s or s.t_last_tok_s <= s.t_first_tok_s:
            raise ValueError(f"invalid timestamps for request {s.request_id}")
        total_completion_tokens += s.completion_tokens
        decode_span = s.t_last_tok_s - s.t_first_tok_s
        summed_stream_tok_s += (s.completion_tokens - 1) / decode_span
        ttfts_ms.append((s.t_first_tok_s - s.t_sent_s) * 1000.0)
        itls_ms.append((decode_span / (s.completion_tokens - 1)) * 1000.0)

    ttfts_ms.sort()
    itls_ms.sort()

    return {
        "wall_clock_total_tok_s": total_completion_tokens / wall_elapsed,
        "summed_stream_tok_s": summed_stream_tok_s,
        "ttft_p50_ms": _percentile(ttfts_ms, 50.0),
        "ttft_p99_ms": _percentile(ttfts_ms, 99.0),
        "itl_p50_ms": _percentile(itls_ms, 50.0),
        "itl_p99_ms": _percentile(itls_ms, 99.0),
        "total_completion_tokens": float(total_completion_tokens),
        "wall_elapsed_s": wall_elapsed,
    }


@dataclass
class WorkloadSpec:
    kind: str
    seed: int
    target_ctx: int
    batch_size: int
    max_new_tokens: int
    prompts: list[str]
    prompt_digest: str


_CHAT_SEEDS = (
    "Explain why memory bandwidth dominates M=1 decode while tensor cores dominate long-context prefill. "
    "Contrast a 27B dense model against a 125B sparse MoE model on a 32 GB GPU with 1.8 TB/s GDDR7.",
    "Derive the exact rejection-sampling acceptance probability for lossless speculative decoding when "
    "the drafter samples token x from q(x) and the target evaluates p(x) at temperature T=1.0.",
    "Compare paged 4-bit KV caches against contiguous BF16 KV caches at batch size 64 and 8K context. "
    "Include the memory footprint per slot and explain why contiguous allocation hits a hard VRAM cliff.",
    "Summarize how deterministic parallel sum reduction guarantees bit-exact parity between a VRAM-resident "
    "MoE layer and a 3-tier hybrid GPU, host RAM, and NVMe offload engine.",
)

_CODE_SEEDS = (
    "Write a self-contained Python module implementing an atomic JSON checkpoint writer using temp files, "
    "fsync, and os.replace, plus pytest unit tests verifying crash safety and corrupt-file rejection.",
    "Implement a Python reference for a radix prefix tree that tracks KV block reference counts, LRU "
    "eviction of unreferenced leaves, and exact prefix hit-rate telemetry, along with thorough unit tests.",
    "Write a deterministic ring buffer for dilated 1D causal convolution rollback during speculative tree "
    "verification, with O(1) commit and rollback operations and unit tests against a full recompute baseline.",
    "Implement a two-stage Cauchy-Schwarz upper-bound screener in Python/NumPy that prunes >95% of rows "
    "before exact dot-product evaluation and verify 0 argmax and top-20 discrepancies against brute force.",
)

_AGENT_FILE_SNIPPET = (
    "--- file: mate/scheduler.py ---\n"
    "class WorkConservingBatcher:\n"
    "    def __init__(self, max_batch: int = 64, max_ctx: int = 8192):\n"
    "        self.max_batch = max_batch\n"
    "        self.max_ctx = max_ctx\n"
    "        self.active = []\n"
    "    def select_draft_width(self, b: int) -> int:\n"
    "        if b <= 4:\n"
    "            return 8\n"
    "        if b <= 64:\n"
    "            return 4\n"
    "        return 3\n"
)

_AGENT_TRACE_TURN = (
    "[tool:rg] mate/scheduler.py:4: class WorkConservingBatcher\n"
    "[tool:pytest] FAILED tests/test_scheduler.py::test_tail_latency - "
    "AssertionError: p99 ITL 48.2ms exceeded budget 35.0ms at B=64 ctx=8192\n"
    "[assistant] Inspecting active slot admission and verifying paged KV block recycling.\n"
)


def _pad_prompt_to_approx_tokens(base: str, target_tokens: int, filler_block: str) -> str:
    # Approximate 4 ASCII characters per token deterministically across tokenizers.
    target_chars = max(len(base), target_tokens * 4)
    if len(base) >= target_chars:
        return base[:target_chars]
    parts = [base, "\n"]
    cur = len(base) + 1
    turn = 0
    while cur < target_chars:
        chunk = f"[turn {turn:04d}]\n{filler_block}\n"
        parts.append(chunk)
        cur += len(chunk)
        turn += 1
    return "".join(parts)[:target_chars]


def generate_workload(
    kind: str,
    seed: int = 20261126,
    target_ctx: int | None = None,
    batch_size: int | None = None,
) -> WorkloadSpec:
    """Build deterministic canonical prompts for chat, code, agent, batch64_640, and batch64_8k."""
    valid_kinds = ("chat", "code", "agent", "batch64_640", "batch64_8k")
    if kind not in valid_kinds:
        raise ValueError(f"unsupported workload kind {kind!r}; expected one of {valid_kinds}")

    if kind == "chat":
        ctx = 128 if target_ctx is None else target_ctx
        bsz = 1 if batch_size is None else batch_size
        max_new = 256
        prompts = [
            _pad_prompt_to_approx_tokens(
                _CHAT_SEEDS[(seed + i) % len(_CHAT_SEEDS)],
                ctx,
                _CHAT_SEEDS[(seed + i + 1) % len(_CHAT_SEEDS)],
            )
            for i in range(bsz)
        ]
    elif kind == "code":
        ctx = 512 if target_ctx is None else target_ctx
        bsz = 1 if batch_size is None else batch_size
        max_new = 512
        prompts = [
            _pad_prompt_to_approx_tokens(
                _CODE_SEEDS[(seed + i) % len(_CODE_SEEDS)],
                ctx,
                _CODE_SEEDS[(seed + i + 2) % len(_CODE_SEEDS)],
            )
            for i in range(bsz)
        ]
    elif kind == "agent":
        # Multi-turn 2K-39K coding-agent replay exercising Suffix + DFlash2 + KV prefix reuse.
        ctx = 8192 if target_ctx is None else max(2048, min(target_ctx, 39000))
        bsz = 1 if batch_size is None else batch_size
        max_new = 512
        filler = _AGENT_FILE_SNIPPET + _AGENT_TRACE_TURN
        prompts = [
            _pad_prompt_to_approx_tokens(
                f"Task #{(seed + i) % 997}: Diagnose B=64 tail latency regression and emit a minimal patch.\n"
                + _AGENT_FILE_SNIPPET,
                ctx,
                filler,
            )
            for i in range(bsz)
        ]
    elif kind == "batch64_640":
        ctx = 640 if target_ctx is None else target_ctx
        bsz = 64 if batch_size is None else batch_size
        max_new = 256
        # Keep prompt lengths within ctx - max_new so total sequence matches ctx=640 parity point.
        prompt_tok = max(64, ctx - max_new)
        prompts = []
        for i in range(bsz):
            pool = _CHAT_SEEDS if (i % 2 == 0) else _CODE_SEEDS
            base = f"[req {i:03d}] {pool[(seed + i) % len(pool)]}"
            prompts.append(_pad_prompt_to_approx_tokens(base, prompt_tok, pool[(seed + i + 1) % len(pool)]))
    else:  # batch64_8k
        ctx = 8192 if target_ctx is None else target_ctx
        bsz = 64 if batch_size is None else batch_size
        max_new = 512
        prompt_tok = max(256, ctx - max_new)
        filler = _AGENT_FILE_SNIPPET + _AGENT_TRACE_TURN
        prompts = []
        for i in range(bsz):
            base = f"[req {i:03d}] Review trace and patch module:\n{_AGENT_FILE_SNIPPET}"
            prompts.append(_pad_prompt_to_approx_tokens(base, prompt_tok, filler))

    h = hashlib.sha256()
    h.update(f"{PROTOCOL_VERSION}|{kind}|{seed}|{ctx}|{bsz}|{max_new}".encode("ascii"))
    for p in prompts:
        h.update(b"\x00")
        h.update(p.encode("ascii"))

    return WorkloadSpec(
        kind=kind,
        seed=seed,
        target_ctx=ctx,
        batch_size=bsz,
        max_new_tokens=max_new,
        prompts=prompts,
        prompt_digest=h.hexdigest()[:16],
    )


def build_published_reference_entries() -> tuple[list[ShowdownCell], list[BatchedCell]]:
    """Return strictly labeled [PUBLISHED REF] competitor reference cells from Stage 1 scouts."""
    single: list[ShowdownCell] = [
        ShowdownCell(
            cell_id="ref_1A_inkling_ingine_5090_d128",
            section="1A",
            model="Inkling-2-Mini",
            engine="ingine",
            variant="native-nvfp4-mx8",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=306.0,
            peak_vram_gb=20.2,
            notes="satellitedown ingine published plain M=1 (301-306 tok/s on 1x RTX 5090)",
        ),
        ShowdownCell(
            cell_id="ref_1A_inkling_ingine_5090_d254k",
            section="1A",
            model="Inkling-2-Mini",
            engine="ingine",
            variant="native-nvfp4-mx8-fp8kv",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=254000,
            decode_tok_s=258.0,
            peak_vram_gb=24.4,
            notes="satellitedown ingine published 254K ctx (24.4 GiB VRAM, FP8 KV)",
        ),
        ShowdownCell(
            cell_id="ref_1A_inkling_basalt_5090_d128",
            section="1A",
            model="Inkling-2-Mini",
            engine="Basalt",
            variant="NVFP4-MX8",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=264.0,
            peak_vram_gb=19.6,
            quality=QualityCheck(kld_vs_fp16=0.00297, lossless_verified=True),
            notes="Basalt published plain M=1 (~264 tok/s; 173@131K, 108@400K)",
        ),
        ShowdownCell(
            cell_id="ref_1A_inkling_strata_5090_d128",
            section="1A",
            model="Inkling-2-Mini",
            engine="Strata",
            variant="SQ-10-lossless",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=250.3,
            peak_vram_gb=20.0,
            notes="Upstream lossless Strata SQ-10 on RTX 5090",
        ),
        ShowdownCell(
            cell_id="ref_1A_inkling_vllm_pro6000_d128",
            section="1A",
            model="Inkling-2-Mini",
            engine="vLLM",
            variant="native-fp8",
            hw_tier="colab_g4_pro6000",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=190.6,
            peak_vram_gb=21.0,
            notes="vLLM plain M=1 on RTX PRO 6000",
        ),
        ShowdownCell(
            cell_id="ref_1A_q27b_basalt_5090_d128",
            section="1A",
            model="Qwen3.8-27B",
            engine="Basalt",
            variant="QUASAR-NVFP4",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=90.0,
            peak_vram_gb=16.0,
            host_ram_gb=2.4,
            bpw=4.5,
            quality=QualityCheck(kld_vs_fp16=0.0262, top1_agreement=0.9282, lossless_verified=True),
            notes="Basalt QUASAR-NVFP4 on RTX 5090 (16 GB VRAM + 2.4 GB RAM embed)",
        ),
        ShowdownCell(
            cell_id="ref_1B_inkling_ingine_5090_t0",
            section="1B",
            model="Inkling-2-Mini",
            engine="ingine",
            variant="native-dspark",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=0.0,
            workload="chat",
            spec_method="DSpark",
            spec_width=8,
            decode_tok_s=561.0,
            peak_vram_gb=20.8,
            notes="satellitedown ingine DSpark published T=0.0 (561) / T=1.0 (487-501)",
        ),
        ShowdownCell(
            cell_id="ref_1B_inkling_ingine_5090_t1",
            section="1B",
            model="Inkling-2-Mini",
            engine="ingine",
            variant="native-dspark",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=1.0,
            workload="chat",
            spec_method="DSpark",
            spec_width=8,
            decode_tok_s=501.0,
            peak_vram_gb=20.8,
            notes="satellitedown ingine DSpark published T=1.0 (487-501 tok/s)",
        ),
        ShowdownCell(
            cell_id="ref_1B_inkling_vllm_pro6000_t0",
            section="1B",
            model="Inkling-2-Mini",
            engine="vLLM",
            variant="native-dspark-m8",
            hw_tier="colab_g4_pro6000",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=0.0,
            workload="chat",
            spec_method="DSpark",
            spec_width=8,
            decode_tok_s=201.0,
            peak_vram_gb=21.6,
            notes="vLLM bundled DSpark fixed M=8 on RTX PRO 6000",
        ),
        ShowdownCell(
            cell_id="ref_1B_q27b_ciru_5090_t0",
            section="1B",
            model="Qwen3.8-27B",
            engine="CIRU-EXL3-SGLang",
            variant="EXL3-NVFP4KV-DFlash2",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=0.0,
            workload="chat",
            spec_method="DFlash2",
            spec_width=16,
            decode_tok_s=405.6,
            notes="satellitedown CIRU-EXL3-SGLang published DFlash2 single-stream reference",
        ),
        ShowdownCell(
            cell_id="ref_1B_q27b_basalt_5090_t0",
            section="1B",
            model="Qwen3.8-27B",
            engine="Basalt",
            variant="QUASAR-NVFP4-DFlash2",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=0.0,
            workload="chat",
            spec_method="DFlash2+Suffix",
            spec_width=16,
            decode_tok_s=262.0,
            peak_vram_gb=16.8,
            notes="Basalt DFlash2 spec16 + suffix 3 (262 conv / 194 prose / 776 struct)",
        ),
        ShowdownCell(
            cell_id="ref_1B_flashnext_fngine_5090_t0",
            section="1B",
            model="Qwen3.8-Flash-Next",
            engine="fngine",
            variant="IQ3_S-MTP-AVX512",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            temperature=0.0,
            workload="code",
            spec_method="MTP",
            spec_width=4,
            decode_tok_s=268.0,
            quality=QualityCheck(kld_vs_fp16=0.144, lossless_verified=True),
            notes="satellitedown fngine 1x5090 + AVX-512 coding chat (254-268; 146-209 general)",
        ),
        ShowdownCell(
            cell_id="ref_3_flashnext_strata_hotrod_quarantine",
            section="3",
            model="Qwen3.8-Flash-Next",
            engine="Strata-HotRod",
            variant="standin-experts-masking",
            hw_tier="runpod_5090",
            evidence_tag="PUBLISHED REF",
            status="quarantined_lossy",
            context_depth=128,
            decode_tok_s=51.6,
            peak_vram_gb=16.0,
            host_ram_gb=32.0,
            lossy=True,
            lossy_reason="Stand-in experts (ranks 3-9/10) + learned expert masking; disqualified from lossless Pareto",
            quality=QualityCheck(lossless_verified=False),
            notes="Explicitly quarantined lossy competitor reference",
        ),
        ShowdownCell(
            cell_id="ref_3_flashnext_betelgeuse_offload",
            section="3",
            model="Qwen3.8-Flash-Next",
            engine="Betelgeuse",
            variant="IQ2_XS-3tier-doorbell",
            hw_tier="colab_l4",
            evidence_tag="PUBLISHED REF",
            status="ok",
            context_depth=128,
            decode_tok_s=22.03,
            peak_vram_gb=12.0,
            host_ram_gb=16.0,
            nvme_gb=68.0,
            ssd_read_mb_per_tok=12.43,
            quality=QualityCheck(psr_max_abs_diff=0.0, lossless_verified=True),
            notes="Published RTX 3060 12 GB + 16 GB RAM + NVMe reference (22.03 warm / 48 peak, 0.000e+00 diff)",
        ),
    ]

    batched: list[BatchedCell] = [
        BatchedCell(
            cell_id="ref_2_inkling_ingine_batch_5090_b64_640_t0",
            model="Inkling-2-Mini",
            engine="ingine-batch",
            variant="native-dspark",
            hw_tier="runpod_5090",
            batch_size=64,
            context_len=640,
            evidence_tag="PUBLISHED REF",
            status="ok",
            temperature=0.0,
            workload="batch64_640",
            spec_method="DSpark",
            spec_width=8,
            wall_clock_total_tok_s=4176.0,
            summed_stream_tok_s=5422.0,
            peak_vram_gb=29.7,
            max_ctx_at_b64=640,
            notes="satellitedown ingine-batch published greedy parity point (contiguous BF16 KV caps ctx at 640)",
        ),
        BatchedCell(
            cell_id="ref_2_inkling_ingine_batch_5090_b64_640_t1",
            model="Inkling-2-Mini",
            engine="ingine-batch",
            variant="native-dspark",
            hw_tier="runpod_5090",
            batch_size=64,
            context_len=640,
            evidence_tag="PUBLISHED REF",
            status="ok",
            temperature=1.0,
            workload="batch64_640",
            spec_method="DSpark",
            spec_width=8,
            wall_clock_total_tok_s=3507.0,
            peak_vram_gb=29.7,
            max_ctx_at_b64=640,
            notes="satellitedown ingine-batch published T=1.0 (-16% collapse vs T=0.0)",
        ),
        BatchedCell(
            cell_id="ref_2_inkling_strata_5090_b64_640_t0",
            model="Inkling-2-Mini",
            engine="Strata",
            variant="batched-lossless",
            hw_tier="runpod_5090",
            batch_size=64,
            context_len=640,
            evidence_tag="PUBLISHED REF",
            status="ok",
            temperature=0.0,
            workload="batch64_640",
            wall_clock_total_tok_s=4089.7,
            notes="Strata published B=64 wall-clock reference",
        ),
        BatchedCell(
            cell_id="ref_2_inkling_betelgeuse_b64",
            model="Inkling-2-Mini",
            engine="Betelgeuse",
            variant="paged-multi-slot",
            hw_tier="colab_g4_pro6000",
            batch_size=64,
            context_len=640,
            evidence_tag="PUBLISHED REF",
            status="ok",
            temperature=0.0,
            workload="batch64_640",
            wall_clock_total_tok_s=3136.0,
            notes="Betelgeuse published multi-slot aggregate (45-47 tok/s/user)",
        ),
        BatchedCell(
            cell_id="ref_2_q27b_ciru_5090_b8_1k",
            model="Qwen3.8-27B",
            engine="CIRU-EXL3-SGLang",
            variant="EXL3-NVFP4KV",
            hw_tier="runpod_5090",
            batch_size=8,
            context_len=1024,
            evidence_tag="PUBLISHED REF",
            status="ok",
            temperature=0.0,
            workload="batch64_640",
            wall_clock_total_tok_s=826.2,
            notes="satellitedown CIRU-EXL3-SGLang published B=8 NVFP4-KV reference",
        ),
    ]
    return single, batched


@dataclass
class LaneManifest:
    lane_id: str
    hw_tier: str
    gpu_name: str
    vram_gb: float
    host_ram_gb: float
    disk_gb: float
    models_in_order: list[str]
    evict_cache_between_models: bool = True
    retry_on_503: bool = False
    poll_interval_s: int = COLAB_DOWNLOAD_POLL_INTERVAL_S
    warmup_iters: int = 3
    measured_trials: int = 5
    cooldown_s: int = 15
    checkpoint_path: str = ""
    cells: list[ShowdownCell] = field(default_factory=list)
    batched_cells: list[BatchedCell] = field(default_factory=list)
    notes: str = ""

    def peak_single_model_cache_gb(self) -> float:
        if not self.models_in_order:
            return 0.0
        if self.evict_cache_between_models:
            return max(MODEL_CACHE_FOOTPRINT_GB.get(m, 0.0) for m in self.models_in_order)
        return sum(MODEL_CACHE_FOOTPRINT_GB.get(m, 0.0) for m in self.models_in_order)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "lane_id": self.lane_id,
            "hw_tier": self.hw_tier,
            "gpu_name": self.gpu_name,
            "vram_gb": self.vram_gb,
            "host_ram_gb": self.host_ram_gb,
            "disk_gb": self.disk_gb,
            "models_in_order": list(self.models_in_order),
            "evict_cache_between_models": self.evict_cache_between_models,
            "retry_on_503": self.retry_on_503,
            "poll_interval_s": self.poll_interval_s,
            "warmup_iters": self.warmup_iters,
            "measured_trials": self.measured_trials,
            "cooldown_s": self.cooldown_s,
            "checkpoint_path": self.checkpoint_path,
            "notes": self.notes,
            "cells": [c.to_dict() for c in self.cells],
            "batched_cells": [b.to_dict() for b in self.batched_cells],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LaneManifest":
        return cls(
            lane_id=str(raw["lane_id"]),
            hw_tier=str(raw["hw_tier"]),
            gpu_name=str(raw["gpu_name"]),
            vram_gb=float(raw["vram_gb"]),
            host_ram_gb=float(raw["host_ram_gb"]),
            disk_gb=float(raw["disk_gb"]),
            models_in_order=list(raw.get("models_in_order", [])),
            evict_cache_between_models=bool(raw.get("evict_cache_between_models", True)),
            retry_on_503=bool(raw.get("retry_on_503", False)),
            poll_interval_s=int(raw.get("poll_interval_s", COLAB_DOWNLOAD_POLL_INTERVAL_S)),
            warmup_iters=int(raw.get("warmup_iters", 3)),
            measured_trials=int(raw.get("measured_trials", 5)),
            cooldown_s=int(raw.get("cooldown_s", 15)),
            checkpoint_path=str(raw.get("checkpoint_path", "")),
            notes=str(raw.get("notes", "")),
            cells=[ShowdownCell.from_dict(c) for c in raw.get("cells", [])],
            batched_cells=[BatchedCell.from_dict(b) for b in raw.get("batched_cells", [])],
        )


def _make_1a_cells(
    prefix: str,
    model: str,
    hw_tier: str,
    engine_variants: list[tuple[str, str]],
    depths: tuple[int, ...],
) -> list[ShowdownCell]:
    out: list[ShowdownCell] = []
    for engine, variant in engine_variants:
        dec = check_rival_eligibility(engine, "1A", model, hw_tier, batch_size=1)
        if not dec.eligible:
            continue
        for d in depths:
            cid = f"{prefix}_1A_{model}_{engine}_{variant}_d{d}"
            out.append(
                ShowdownCell(
                    cell_id=cid,
                    section="1A",
                    model=model,
                    engine=engine,
                    variant=variant,
                    hw_tier=hw_tier,
                    context_depth=d,
                    batch_size=1,
                    temperature=0.0,
                    workload="chat",
                )
            )
    return out


def _make_1b_cells(
    prefix: str,
    model: str,
    hw_tier: str,
    engine_configs: list[tuple[str, str, str, int]],
    depths: tuple[int, ...],
    workloads: tuple[str, ...] = ("chat", "code", "agent"),
    temps: tuple[float, ...] = (0.0, 1.0),
) -> list[ShowdownCell]:
    out: list[ShowdownCell] = []
    for engine, variant, spec_method, width in engine_configs:
        dec = check_rival_eligibility(engine, "1B", model, hw_tier, batch_size=1)
        if not dec.eligible:
            continue
        for d in depths:
            for wl in workloads:
                for temp in temps:
                    t_tag = "t0" if temp == 0.0 else "t1"
                    cid = f"{prefix}_1B_{model}_{engine}_{variant}_{spec_method}_d{d}_{wl}_{t_tag}"
                    out.append(
                        ShowdownCell(
                            cell_id=cid,
                            section="1B",
                            model=model,
                            engine=engine,
                            variant=variant,
                            hw_tier=hw_tier,
                            context_depth=d,
                            batch_size=1,
                            temperature=temp,
                            workload=wl,
                            spec_method=spec_method,
                            spec_width=width,
                        )
                    )
    return out


def _make_batched_cells(
    prefix: str,
    model: str,
    hw_tier: str,
    engine_configs: list[tuple[str, str, str, int]],
    batch_sizes: tuple[int, ...],
    contexts: tuple[int, ...],
    temps: tuple[float, ...] = (0.0, 1.0),
) -> list[BatchedCell]:
    out: list[BatchedCell] = []
    for engine, variant, spec_method, width in engine_configs:
        for bsz in batch_sizes:
            for ctx in contexts:
                dec = check_rival_eligibility(
                    engine, "2", model, hw_tier, batch_size=bsz, context_len=ctx
                )
                # Keep OOM / row_cap cells explicitly recorded with their diagnostic status
                # so scoreboards visibly show Basalt's B=16 cap and ingine-batch's ctx=640 wall.
                if not dec.eligible and dec.suggested_status not in ("oom", "row_cap_exceeded"):
                    continue
                for temp in temps:
                    t_tag = "t0" if temp == 0.0 else "t1"
                    wl = "batch64_640" if ctx <= 1024 else "batch64_8k"
                    cid = f"{prefix}_2_{model}_{engine}_{variant}_b{bsz}_c{ctx}_{t_tag}"
                    out.append(
                        BatchedCell(
                            cell_id=cid,
                            model=model,
                            engine=engine,
                            variant=variant,
                            hw_tier=hw_tier,
                            batch_size=bsz,
                            context_len=ctx,
                            evidence_tag="PENDING",
                            status="pending" if dec.eligible else dec.suggested_status,
                            temperature=temp,
                            workload=wl,
                            spec_method=spec_method,
                            spec_width=width,
                            notes="" if dec.eligible else dec.reason,
                        )
                    )
    return out


def build_default_lane_manifests(output_dir: str | Path) -> list[LaneManifest]:
    """Build the 9-lane parallel swarm DAG: 4 Colab L4, 4 Colab Blackwell G4, 1 RunPod 5090 burst."""
    out_dir = Path(output_dir)

    # --- Colab Ada L4 Lanes (4 parallel VMs, 22 GB VRAM, 53 GB RAM, 235 GB disk) ---
    l4_a = LaneManifest(
        lane_id="mate_lane_l4_a",
        hw_tier="colab_l4",
        gpu_name="NVIDIA L4 (sm_89)",
        vram_gb=22.0,
        host_ram_gb=53.0,
        disk_gb=235.0,
        models_in_order=["Qwen3.8-27B"],
        checkpoint_path=str(out_dir / "lane_mate_lane_l4_a_results.json"),
        notes="L4 lane A: Qwen3.8-27B Sec 1A/1B (MATE 2b/3b/4b vs llama.cpp/ExLlamaV3/vLLM)",
        cells=(
            _make_1a_cells(
                "l4a",
                "Qwen3.8-27B",
                "colab_l4",
                [
                    ("MATE", "cptc-4b-r4kv"),
                    ("MATE", "cptc-3b-r4kv"),
                    ("MATE", "cptc-2b-r4kv"),
                    ("ExLlamaV3", "exl3-3.0bpw"),
                    ("llama.cpp", "Q3_K_M"),
                ],
                SINGLE_STREAM_DEPTHS["Qwen3.8-27B"],
            )
            + _make_1b_cells(
                "l4a",
                "Qwen3.8-27B",
                "colab_l4",
                [
                    ("MATE", "cptc-3b-r4kv", "DFlash2+TreeWY+Suffix", 8),
                    ("MATE", "cptc-3b-r4kv", "DSpine-b16+TreeWY+Suffix", 8),
                ],
                (128, 4096, 32768),
            )
        ),
    )

    l4_b = LaneManifest(
        lane_id="mate_lane_l4_b",
        hw_tier="colab_l4",
        gpu_name="NVIDIA L4 (sm_89)",
        vram_gb=22.0,
        host_ram_gb=53.0,
        disk_gb=235.0,
        models_in_order=["Inkling-2-Mini"],
        checkpoint_path=str(out_dir / "lane_mate_lane_l4_b_results.json"),
        notes="L4 lane B: Inkling-2-Mini L4-8.3GB & L4-13GB Sec 1A/1B + L4 batched B=8/16",
        cells=(
            _make_1a_cells(
                "l4b",
                "Inkling-2-Mini",
                "colab_l4",
                [
                    ("MATE", "L4-8.3GB"),
                    ("MATE", "L4-13GB"),
                    ("llama.cpp", "IQ3_M"),
                ],
                SINGLE_STREAM_DEPTHS["Inkling-2-Mini"],
            )
            + _make_1b_cells(
                "l4b",
                "Inkling-2-Mini",
                "colab_l4",
                [
                    ("MATE", "L4-8.3GB", "DFlash2+Suffix", 6),
                    ("MATE", "L4-13GB", "DFlash2+DSpark+Suffix", 4),
                ],
                (128, 4096, 32768),
            )
        ),
        batched_cells=_make_batched_cells(
            "l4b",
            "Inkling-2-Mini",
            "colab_l4",
            [("MATE", "L4-8.3GB-ForeSpark", "DFlash2+Suffix", 4), ("llama.cpp", "IQ3_M", "none", 1)],
            (8, 16),
            (640, 2048),
            temps=(0.0,),
        ),
    )

    l4_c = LaneManifest(
        lane_id="mate_lane_l4_c",
        hw_tier="colab_l4",
        gpu_name="NVIDIA L4 (sm_89)",
        vram_gb=22.0,
        host_ram_gb=53.0,
        disk_gb=235.0,
        models_in_order=["Qwen3.8-Flash-Next"],
        checkpoint_path=str(out_dir / "lane_mate_lane_l4_c_results.json"),
        notes="L4 lane C: Qwen3.8-Flash-Next Sec 3 strictly-lossless 3-tier hybrid offload (0.000e+00 PSR)",
        cells=[
            ShowdownCell(
                cell_id="l4c_3_flashnext_mate_mixed45_m1",
                section="3",
                model="Qwen3.8-Flash-Next",
                engine="MATE",
                variant="mixed-45.45GB-3tier-NGQ2",
                hw_tier="colab_l4",
                context_depth=128,
                workload="chat",
                notes="15.5 GB VRAM + 37.4 GB RAM + 4.34 GB NVMe; require PSR max diff == 0.0",
            ),
            ShowdownCell(
                cell_id="l4c_3_flashnext_mate_mixed45_mtp",
                section="3",
                model="Qwen3.8-Flash-Next",
                engine="MATE",
                variant="mixed-45.45GB-3tier-NGQ2",
                hw_tier="colab_l4",
                context_depth=128,
                workload="code",
                spec_method="MTP+Suffix",
                spec_width=4,
                notes="Strictly-lossless 3-tier offload with 4B QSA MTP + Suffix",
            ),
            ShowdownCell(
                cell_id="l4c_3_flashnext_mate_2b_hybrid_m1",
                section="3",
                model="Qwen3.8-Flash-Next",
                engine="MATE",
                variant="uniform-2b-hybrid-0ssd",
                hw_tier="colab_l4",
                context_depth=128,
                workload="chat",
                notes="20.7 GB VRAM + 29.5 GB RAM + 0 NVMe on 53 GB Colab host",
            ),
            ShowdownCell(
                cell_id="l4c_3_flashnext_ik_llama_m1",
                section="3",
                model="Qwen3.8-Flash-Next",
                engine="ik_llama.cpp",
                variant="IQ2_XS-hybrid",
                hw_tier="colab_l4",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4c_3_flashnext_llama_m1",
                section="3",
                model="Qwen3.8-Flash-Next",
                engine="llama.cpp",
                variant="IQ2_XS-hybrid",
                hw_tier="colab_l4",
                context_depth=128,
                workload="chat",
            ),
        ],
    )

    l4_d = LaneManifest(
        lane_id="mate_lane_l4_d",
        hw_tier="cpu_ddr5",
        gpu_name="Colab Host CPU + L4 Primitive Verifier",
        vram_gb=22.0,
        host_ram_gb=53.0,
        disk_gb=235.0,
        models_in_order=["Inkling-2-Mini", "Qwen3.8-Flash-Next", "DeepSeek-V4.1-Flash"],
        checkpoint_path=str(out_dir / "lane_mate_lane_l4_d_results.json"),
        notes="L4/CPU lane D: Sec 4 Pure-CPU DDR5 Mojo decode + DeepSeek-V4.1 primitive microbenchmarks",
        cells=[
            ShowdownCell(
                cell_id="l4d_4_inkling_mate_cpu_m1",
                section="4",
                model="Inkling-2-Mini",
                engine="MATE",
                variant="mojo-cpu-cabi-m1",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4d_4_inkling_mate_cpu_spec4",
                section="4",
                model="Inkling-2-Mini",
                engine="MATE",
                variant="mojo-cpu-cabi-m4",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
                spec_method="DSpark",
                spec_width=4,
            ),
            ShowdownCell(
                cell_id="l4d_4_inkling_ik_llama_cpu",
                section="4",
                model="Inkling-2-Mini",
                engine="ik_llama.cpp",
                variant="cpu-ddr5",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4d_4_inkling_llama_cpu",
                section="4",
                model="Inkling-2-Mini",
                engine="llama.cpp",
                variant="cpu-ddr5",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4d_4_flashnext_mate_cpu_m1",
                section="4",
                model="Qwen3.8-Flash-Next",
                engine="MATE",
                variant="mojo-cpu-cabi-m1",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4d_4_flashnext_ik_llama_cpu",
                section="4",
                model="Qwen3.8-Flash-Next",
                engine="ik_llama.cpp",
                variant="cpu-ddr5",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="chat",
            ),
            ShowdownCell(
                cell_id="l4d_4_dsv41_mega_mhc_micro",
                section="4",
                model="DeepSeek-V4.1-Flash",
                engine="MATE",
                variant="primitive-mega-mhc",
                hw_tier="colab_l4",
                context_depth=128,
                workload="chat",
                notes="Single-Pass Mega-mHC CUDA kernel microbenchmark",
            ),
            ShowdownCell(
                cell_id="l4d_4_dsv41_csa2_fp4_mla_micro",
                section="4",
                model="DeepSeek-V4.1-Flash",
                engine="MATE",
                variant="primitive-csa2-fp4-mla",
                hw_tier="colab_l4",
                context_depth=131072,
                workload="agent",
                notes="CSA2 + FP4 MLA 890 B/tok sparse decode microbenchmark",
            ),
            ShowdownCell(
                cell_id="l4d_4_dsv41_ngq2_51gb_micro",
                section="4",
                model="DeepSeek-V4.1-Flash",
                engine="MATE",
                variant="primitive-ngq2-51.6gb",
                hw_tier="cpu_ddr5",
                context_depth=128,
                workload="agent",
                notes="51.6 GB NGQ2 Engram Mojo SIMD + io_uring gather latency microbenchmark",
            ),
        ],
    )

    # --- Colab Blackwell G4 / RTX PRO 6000 Lanes (4 parallel VMs, 96 GB VRAM, 167 GB RAM) ---
    g4_a = LaneManifest(
        lane_id="mate_lane_g4_a",
        hw_tier="colab_g4_pro6000",
        gpu_name="NVIDIA RTX PRO 6000 Server Edition (sm_120a)",
        vram_gb=96.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        models_in_order=["Inkling-2-Mini"],
        retry_on_503=True,
        checkpoint_path=str(out_dir / "lane_mate_lane_g4_a_results.json"),
        notes="G4 lane A: Inkling-2-Mini Sec 1A/1B/2 (Native, CPTC-13GB, CPTC-8.3GB vs vLLM/SGLang/llama.cpp)",
        cells=(
            _make_1a_cells(
                "g4a",
                "Inkling-2-Mini",
                "colab_g4_pro6000",
                [
                    ("MATE", "Native-NVFP4-MX8"),
                    ("MATE", "CPTC-13GB"),
                    ("MATE", "CPTC-8.3GB"),
                    ("vLLM", "native-fp8"),
                    ("llama.cpp", "Q4_K_M"),
                ],
                SINGLE_STREAM_DEPTHS["Inkling-2-Mini"],
            )
            + _make_1b_cells(
                "g4a",
                "Inkling-2-Mini",
                "colab_g4_pro6000",
                [
                    ("MATE", "Native-NVFP4-MX8", "DSpark+Suffix", 4),
                    ("MATE", "Native-NVFP4-MX8", "DFlash2+Suffix", 6),
                    ("MATE", "CPTC-13GB", "DFlash2+Suffix", 6),
                    ("MATE", "CPTC-8.3GB", "DFlash2+Suffix", 6),
                    ("vLLM", "native-dspark", "DSpark", 8),
                ],
                (128, 4096, 32768),
            )
        ),
        batched_cells=_make_batched_cells(
            "g4a",
            "Inkling-2-Mini",
            "colab_g4_pro6000",
            [
                ("MATE", "CPTC-13GB-ForeSpark", "DFlash2+Suffix", 4),
                ("MATE", "Native-ForeSpark", "DFlash2+Suffix", 4),
                ("vLLM", "native-fp8", "none", 1),
                ("SGLang", "native-fp8", "none", 1),
                ("llama.cpp", "Q4_K_M", "none", 1),
            ],
            BATCHED_GRID["Inkling-2-Mini"]["batch_sizes"],
            BATCHED_GRID["Inkling-2-Mini"]["contexts"],
        ),
    )

    g4_b = LaneManifest(
        lane_id="mate_lane_g4_b",
        hw_tier="colab_g4_pro6000",
        gpu_name="NVIDIA RTX PRO 6000 Server Edition (sm_120a)",
        vram_gb=96.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        models_in_order=["Qwen3.8-27B"],
        retry_on_503=True,
        checkpoint_path=str(out_dir / "lane_mate_lane_g4_b_results.json"),
        notes="G4 lane B: Qwen3.8-27B Sec 1A/1B/2 (H2-FP8 GDN + Paged R4KV + ForeSpark vs SGLang/vLLM/ExLlamaV3)",
        cells=(
            _make_1a_cells(
                "g4b",
                "Qwen3.8-27B",
                "colab_g4_pro6000",
                [
                    ("MATE", "cptc-4b-screened"),
                    ("MATE", "cptc-3b-screened"),
                    ("MATE", "cptc-2b-screened"),
                    ("ExLlamaV3", "exl3-3.0bpw"),
                    ("vLLM", "fp8"),
                    ("llama.cpp", "IQ4_XS"),
                ],
                SINGLE_STREAM_DEPTHS["Qwen3.8-27B"],
            )
            + _make_1b_cells(
                "g4b",
                "Qwen3.8-27B",
                "colab_g4_pro6000",
                [
                    ("MATE", "cptc-3b-screened", "DFlash2+TreeWY+Suffix", 16),
                    ("MATE", "cptc-3b-screened", "DSpine-b16+TreeWY+Suffix", 16),
                ],
                (128, 4096, 32768),
            )
        ),
        batched_cells=_make_batched_cells(
            "g4b",
            "Qwen3.8-27B",
            "colab_g4_pro6000",
            [
                ("MATE", "cptc-3b-h2fp8-forespark", "DFlash2+Suffix", 4),
                ("MATE", "cptc-4b-h2fp8-forespark", "DFlash2+Suffix", 4),
                ("SGLang", "fp8", "none", 1),
                ("vLLM", "fp8", "none", 1),
                ("ExLlamaV3", "exl3-3.0bpw", "none", 1),
                ("llama.cpp", "IQ4_XS", "none", 1),
            ],
            BATCHED_GRID["Qwen3.8-27B"]["batch_sizes"],
            BATCHED_GRID["Qwen3.8-27B"]["contexts"],
        ),
    )

    g4_c = LaneManifest(
        lane_id="mate_lane_g4_c",
        hw_tier="colab_g4_pro6000",
        gpu_name="NVIDIA RTX PRO 6000 Server Edition (sm_120a)",
        vram_gb=96.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        models_in_order=["Qwen3.8-Flash-Next"],
        retry_on_503=True,
        checkpoint_path=str(out_dir / "lane_mate_lane_g4_c_results.json"),
        notes="G4 lane C: Qwen3.8-Flash-Next 100% GPU-resident + 13.4 GB NGQ2 PLE Sec 1A/1B/2",
        cells=(
            _make_1a_cells(
                "g4c",
                "Qwen3.8-Flash-Next",
                "colab_g4_pro6000",
                [
                    ("MATE", "mixed-45.45GB-resident-NGQ2"),
                    ("MATE", "cptc-3b-resident-NGQ2"),
                    ("MATE", "cptc-4b-resident-NGQ2"),
                    ("llama.cpp", "IQ3_S"),
                ],
                SINGLE_STREAM_DEPTHS["Qwen3.8-Flash-Next"],
            )
            + _make_1b_cells(
                "g4c",
                "Qwen3.8-Flash-Next",
                "colab_g4_pro6000",
                [
                    ("MATE", "mixed-45.45GB-resident-NGQ2", "MTP+Suffix", 6),
                    ("MATE", "cptc-3b-resident-NGQ2", "MTP+Suffix", 6),
                ],
                (128, 4096, 32768),
            )
        ),
        batched_cells=_make_batched_cells(
            "g4c",
            "Qwen3.8-Flash-Next",
            "colab_g4_pro6000",
            [
                ("MATE", "mixed-45.45GB-ForeSpark", "MTP+Suffix", 4),
                ("vLLM", "fp8", "none", 1),
                ("SGLang", "fp8", "none", 1),
                ("QEngine", "int4-ramkv", "MTP", 4),
                ("llama.cpp", "IQ3_S", "none", 1),
            ],
            BATCHED_GRID["Qwen3.8-Flash-Next"]["batch_sizes"],
            BATCHED_GRID["Qwen3.8-Flash-Next"]["contexts"],
            temps=(0.0,),
        ),
    )

    g4_d = LaneManifest(
        lane_id="mate_lane_g4_d",
        hw_tier="colab_g4_pro6000",
        gpu_name="NVIDIA RTX PRO 6000 Server Edition (sm_120a)",
        vram_gb=96.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        models_in_order=["Hy4-Flash", "DeepSeek-V4.1-Flash"],
        retry_on_503=True,
        checkpoint_path=str(out_dir / "lane_mate_lane_g4_d_results.json"),
        notes="G4 lane D: Hy4-Flash 100% GPU-resident + 17.2 GB NGQ2 Engram + DeepSeek-V4.1 sm_120a primitives",
        cells=(
            _make_1a_cells(
                "g4d",
                "Hy4-Flash",
                "colab_g4_pro6000",
                [
                    ("MATE", "cptc-3b-resident-NGQ2"),
                    ("MATE", "cptc-2b-resident-NGQ2"),
                    ("SGLang", "nvfp4"),
                    ("llama.cpp", "IQ3_S"),
                ],
                SINGLE_STREAM_DEPTHS["Hy4-Flash"],
            )
            + _make_1b_cells(
                "g4d",
                "Hy4-Flash",
                "colab_g4_pro6000",
                [
                    ("MATE", "cptc-3b-resident-NGQ2", "DFly2+Suffix", 6),
                ],
                (128, 4096, 32768),
            )
            + [
                ShowdownCell(
                    cell_id="g4d_4_dsv41_mega_mhc_sm120",
                    section="4",
                    model="DeepSeek-V4.1-Flash",
                    engine="MATE",
                    variant="primitive-mega-mhc-sm120a",
                    hw_tier="colab_g4_pro6000",
                    context_depth=128,
                    workload="chat",
                    notes="sm_120a Single-Pass Mega-mHC latency and zero-spill verification",
                ),
                ShowdownCell(
                    cell_id="g4d_4_dsv41_csa2_fp4_mla_sm120",
                    section="4",
                    model="DeepSeek-V4.1-Flash",
                    engine="MATE",
                    variant="primitive-csa2-fp4-mla-sm120a",
                    hw_tier="colab_g4_pro6000",
                    context_depth=131072,
                    workload="agent",
                    notes="sm_120a CSA2 + FP4 MLA 890 B/tok sparse decode microbenchmark",
                ),
            ]
        ),
        batched_cells=_make_batched_cells(
            "g4d",
            "Hy4-Flash",
            "colab_g4_pro6000",
            [
                ("MATE", "cptc-3b-ForeSpark", "DFly2+Suffix", 4),
                ("SGLang", "nvfp4", "none", 1),
                ("llama.cpp", "IQ3_S", "none", 1),
            ],
            BATCHED_GRID["Hy4-Flash"]["batch_sizes"],
            BATCHED_GRID["Hy4-Flash"]["contexts"],
            temps=(0.0,),
        ),
    )

    # --- Track C Single RunPod RTX 5090 Burst Lane (32 GB VRAM, 1,792 GB/s GDDR7) ---
    runpod_5090 = LaneManifest(
        lane_id="mate_lane_5090_burst",
        hw_tier="runpod_5090",
        gpu_name="NVIDIA GeForce RTX 5090 (sm_120a, 32 GB)",
        vram_gb=32.0,
        host_ram_gb=128.0,
        disk_gb=250.0,
        models_in_order=["Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next"],
        evict_cache_between_models=True,
        retry_on_503=False,
        poll_interval_s=30,
        checkpoint_path=str(out_dir / "lane_mate_lane_5090_burst_results.json"),
        notes=(
            "Single timed RunPod RTX 5090 burst running all 5090-exclusive rivals "
            "(ingine, ingine-batch, cinference, CIRU-EXL3-SGLang, Basalt, Strata, fngine) "
            "with HF cache eviction between stages and immediate pod termination."
        ),
        cells=(
            # Stage 1: Inkling-2-Mini
            _make_1a_cells(
                "r5090_s1",
                "Inkling-2-Mini",
                "runpod_5090",
                [
                    ("MATE", "Native-NVFP4-MX8"),
                    ("MATE", "CPTC-13GB"),
                    ("ingine", "native"),
                    ("Basalt", "NVFP4-MX8"),
                    ("Strata", "SQ-10-lossless"),
                ],
                (128, 4096, 32768, 254000),
            )
            + _make_1b_cells(
                "r5090_s1",
                "Inkling-2-Mini",
                "runpod_5090",
                [
                    ("MATE", "Native-NVFP4-MX8", "DFlash2+DSpark+Suffix", 6),
                    ("MATE", "CPTC-13GB", "DFlash2+Suffix", 6),
                    ("ingine", "native", "DSpark", 8),
                    ("Basalt", "NVFP4-MX8", "DSpark+Lookup", 8),
                ],
                (128, 32768),
            )
            # Stage 2: Qwen3.8-27B
            + _make_1a_cells(
                "r5090_s2",
                "Qwen3.8-27B",
                "runpod_5090",
                [
                    ("MATE", "cptc-3b-r4kv"),
                    ("MATE", "cptc-4b-r4kv"),
                    ("cinference", "native"),
                    ("CIRU-EXL3-SGLang", "EXL3-NVFP4KV"),
                    ("Basalt", "QUASAR-NVFP4"),
                    ("ExLlamaV3", "exl3-3.0bpw"),
                ],
                (128, 4096, 32768),
            )
            + _make_1b_cells(
                "r5090_s2",
                "Qwen3.8-27B",
                "runpod_5090",
                [
                    ("MATE", "cptc-3b-r4kv", "DSpine-b16+TreeWY+Suffix", 16),
                    ("cinference", "native", "DFlash2-15+Tree", 15),
                    ("CIRU-EXL3-SGLang", "EXL3-NVFP4KV", "DFlash2", 16),
                    ("Basalt", "QUASAR-NVFP4", "DFlash2+Suffix", 16),
                ],
                (128, 4096),
            )
            # Stage 3: Qwen3.8-Flash-Next strictly-lossless hybrid offload
            + [
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_mate_mixed45_m1",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="MATE",
                    variant="mixed-45.45GB-Doorbell-MojoHRQ-NGQ2",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="chat",
                    notes="24 GB VRAM (93% hit) + 32 GB RAM + 0 SSD; require PSR max diff == 0.0",
                ),
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_mate_mixed45_mtp",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="MATE",
                    variant="mixed-45.45GB-Doorbell-MojoHRQ-NGQ2",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="code",
                    spec_method="MTP+Suffix",
                    spec_width=6,
                    notes="Strictly-lossless 1x5090 + 32 GB RAM with 4B QSA MTP + Suffix",
                ),
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_fngine_m1",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="fngine",
                    variant="IQ3_S-AVX512",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="chat",
                ),
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_fngine_mtp",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="fngine",
                    variant="IQ3_S-MTP-AVX512",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="code",
                    spec_method="MTP",
                    spec_width=4,
                ),
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_strata_lossless",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="Strata",
                    variant="upstream-lossless-3way",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="chat",
                ),
                ShowdownCell(
                    cell_id="r5090_s3_3_flashnext_ik_llama",
                    section="3",
                    model="Qwen3.8-Flash-Next",
                    engine="ik_llama.cpp",
                    variant="IQ3_S-hybrid",
                    hw_tier="runpod_5090",
                    context_depth=128,
                    workload="chat",
                ),
            ]
        ),
        batched_cells=(
            _make_batched_cells(
                "r5090_s1",
                "Inkling-2-Mini",
                "runpod_5090",
                [
                    ("MATE", "CPTC-13GB-ForeSpark", "DFlash2+Suffix", 4),
                    ("MATE", "Native-ForeSpark", "DFlash2+Suffix", 4),
                    ("ingine-batch", "native-dspark", "DSpark", 8),
                    ("Strata", "batched-lossless", "none", 1),
                    ("Betelgeuse", "paged-multi-slot", "none", 1),
                ],
                (8, 16, 32, 64),
                (640, 2048, 4096, 8192),
            )
            + _make_batched_cells(
                "r5090_s2",
                "Qwen3.8-27B",
                "runpod_5090",
                [
                    ("MATE", "cptc-3b-h2fp8-forespark", "DFlash2+Suffix", 4),
                    ("CIRU-EXL3-SGLang", "EXL3-NVFP4KV", "none", 1),
                    ("Basalt", "QUASAR-NVFP4", "none", 1),
                    ("ExLlamaV3", "exl3-3.0bpw", "none", 1),
                ],
                (8, 16, 64),
                (1024, 8192),
                temps=(0.0,),
            )
        ),
    )

    return [l4_a, l4_b, l4_c, l4_d, g4_a, g4_b, g4_c, g4_d, runpod_5090]


def build_local_4090_lane(output_dir: str | Path) -> LaneManifest:
    """Single RTX 4090 on the dev box: reproduce posted Qwen4 numbers before claiming wins.

    Not part of the Colab swarm. Runs sequentially under benchmarks/gpu_lock.py so
    concurrent jobs on the same card cannot skew timings.
    """
    depths = SINGLE_STREAM_DEPTHS["Qwen4-35B-A3B"]
    return LaneManifest(
        lane_id="mate_lane_local_4090",
        hw_tier="local_4090",
        gpu_name="NVIDIA GeForce RTX 4090 (sm_89)",
        vram_gb=24.0,
        host_ram_gb=64.0,
        disk_gb=0.0,
        models_in_order=["Qwen4-35B-A3B"],
        evict_cache_between_models=False,
        measured_trials=5,
        cooldown_s=10,
        checkpoint_path=str(Path(output_dir) / "lane_mate_lane_local_4090_results.json"),
        notes="Local 4090 lane: Qwen4-35B-A3B Sec 1A, llama.cpp GGUF baseline vs MATE",
        cells=_make_1a_cells(
            "l4090",
            "Qwen4-35B-A3B",
            "local_4090",
            [("llama.cpp", "gguf"), ("MATE", "cptc-4b")],
            depths,
        ),
    )


def write_lane_checkpoint_atomic(path: str | Path, payload: dict[str, Any]) -> None:
    """Write lane checkpoint atomically (temp file + fsync + os.replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    encoded = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    with open(tmp_path, "w", encoding="ascii") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def load_lane_checkpoint(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {"protocol_version": PROTOCOL_VERSION, "cells": [], "batched_cells": []}
    with open(target, "r", encoding="ascii") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"checkpoint {target} must decode to a JSON object")
    data.setdefault("cells", [])
    data.setdefault("batched_cells", [])
    return data


def record_cell_checkpoint(
    checkpoint_path: str | Path,
    lane_id: str,
    hw_tier: str,
    cell: ShowdownCell | BatchedCell,
) -> dict[str, Any]:
    """Append or update one completed cell atomically so preemption loses zero work."""
    state = load_lane_checkpoint(checkpoint_path)
    state["protocol_version"] = PROTOCOL_VERSION
    state["lane_id"] = lane_id
    state["hw_tier"] = hw_tier
    state["updated_at_unix"] = int(time.time())

    bucket = "batched_cells" if isinstance(cell, BatchedCell) else "cells"
    entries = list(state.get(bucket, []))
    replaced = False
    new_dict = cell.to_dict()
    for idx, existing in enumerate(entries):
        if existing.get("cell_id") == cell.cell_id:
            entries[idx] = new_dict
            replaced = True
            break
    if not replaced:
        entries.append(new_dict)
    state[bucket] = entries
    write_lane_checkpoint_atomic(checkpoint_path, state)
    return state


class ColabSwarmDispatcher:
    """Coordinates parallel Colab L4/G4 manifests, 503 backoff plans, and HF cache eviction."""

    def __init__(self, work_dir: str | Path, colab_bin: str = "/home/antigravity/.colab_venv/bin/colab") -> None:
        self.work_dir = Path(work_dir)
        self.colab_bin = colab_bin

    def emit_manifests(self, manifests: list[LaneManifest]) -> list[Path]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        seen_cell_ids: set[str] = set()
        for m in manifests:
            peak_disk = m.peak_single_model_cache_gb()
            if m.hw_tier in ("colab_l4", "colab_g4_pro6000") and peak_disk > SAFE_PEAK_DISK_GB:
                raise ValueError(
                    f"lane {m.lane_id} peak cache {peak_disk:.1f} GB exceeds safe Colab ceiling {SAFE_PEAK_DISK_GB} GB"
                )
            for c in m.cells:
                if c.cell_id in seen_cell_ids:
                    raise ValueError(f"duplicate cell_id across lanes: {c.cell_id}")
                seen_cell_ids.add(c.cell_id)
            for b in m.batched_cells:
                if b.cell_id in seen_cell_ids:
                    raise ValueError(f"duplicate batched cell_id across lanes: {b.cell_id}")
                seen_cell_ids.add(b.cell_id)

            manifest_path = self.work_dir / f"{m.lane_id}.json"
            write_lane_checkpoint_atomic(manifest_path, m.to_dict())
            written.append(manifest_path)
        return written

    def remaining_cells(self, manifest: LaneManifest) -> tuple[list[ShowdownCell], list[BatchedCell]]:
        """Filter out cells already completed in the lane's atomic checkpoint for --resume."""
        ckpt = load_lane_checkpoint(manifest.checkpoint_path) if manifest.checkpoint_path else {}
        done_single = {
            c["cell_id"]
            for c in ckpt.get("cells", [])
            if c.get("evidence_tag") == "MEASURED" and c.get("status") != "pending"
        }
        done_batched = {
            b["cell_id"]
            for b in ckpt.get("batched_cells", [])
            if b.get("evidence_tag") == "MEASURED" and b.get("status") != "pending"
        }
        rem_single = [c for c in manifest.cells if c.cell_id not in done_single]
        rem_batched = [b for b in manifest.batched_cells if b.cell_id not in done_batched]
        return rem_single, rem_batched

    def build_poll_command(self, session_name: str, remote_log: str, remote_ckpt: str) -> list[str]:
        """Build HTTP colab download polling command (immune to WebSocket drops)."""
        local_dir = self.work_dir / "downloads" / session_name
        return [
            self.colab_bin,
            "download",
            "-s",
            session_name,
            remote_log,
            remote_ckpt,
            str(local_dir),
        ]

    @staticmethod
    def next_503_backoff_seconds(attempt: int) -> int:
        if attempt < 0:
            return G4_503_BACKOFF_SCHEDULE_S[0]
        idx = min(attempt, len(G4_503_BACKOFF_SCHEDULE_S) - 1)
        return G4_503_BACKOFF_SCHEDULE_S[idx]

    @staticmethod
    def build_hf_cache_eviction_plan(manifest: LaneManifest) -> list[dict[str, Any]]:
        """Return ordered model stages with explicit HF cache purge actions between stages."""
        plan: list[dict[str, Any]] = []
        for idx, model in enumerate(manifest.models_in_order):
            evict_after = manifest.evict_cache_between_models and (idx + 1 < len(manifest.models_in_order))
            plan.append(
                {
                    "stage": idx + 1,
                    "model": model,
                    "est_cache_gb": MODEL_CACHE_FOOTPRINT_GB.get(model, 0.0),
                    "evict_hf_cache_after_stage": evict_after,
                    "evict_cmd": "rm -rf ~/.cache/huggingface/hub/models--* /tmp/mate_quant_stage"
                    if evict_after
                    else "",
                }
            )
        return plan


@dataclass
class MergedShowdownReport:
    protocol_version: str
    single_cells: list[ShowdownCell]
    batched_cells: list[BatchedCell]
    quarantined_single: list[ShowdownCell]
    quarantined_batched: list[BatchedCell]
    warnings: list[str]
    source_files: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "source_files": list(self.source_files),
            "warnings": list(self.warnings),
            "single_cells": [c.to_dict() for c in self.single_cells],
            "batched_cells": [b.to_dict() for b in self.batched_cells],
            "quarantined_single": [c.to_dict() for c in self.quarantined_single],
            "quarantined_batched": [b.to_dict() for b in self.quarantined_batched],
        }


EXTERNAL_REF_EVIDENCE_TAGS = frozenset(
    {
        "PUBLISHED REF",
        "PUBLISHED",
        "CITED",
        "UNVERIFIED_CITED",
        "EXTERNAL",
        "EXTERNAL REF",
    }
)

MICROBENCHMARK_ONLY_MODELS = frozenset({"DeepSeek-V4.1-Flash"})


def _is_external_reference(evidence_tag: str, status: str) -> bool:
    tag_u = str(evidence_tag or "").strip().upper()
    st_l = str(status or "").strip().lower()
    if st_l in ("cited", "published", "external_ref"):
        return True
    if tag_u in EXTERNAL_REF_EVIDENCE_TAGS:
        return True
    if "PUBLISHED" in tag_u or "CITED" in tag_u:
        return True
    return False


def _is_kernel_microbenchmark_cell(cell: ShowdownCell) -> bool:
    return cell.model in MICROBENCHMARK_ONLY_MODELS


def _evidence_priority(tag: str, status: str) -> int:
    if tag == "MEASURED" and status != "pending" and not _is_external_reference(tag, status):
        return 3
    if _is_external_reference(tag, status):
        return 2
    if status != "pending":
        return 1
    return 0


def merge_lane_results(
    lane_files: list[str | Path],
    include_published_refs: bool = True,
) -> MergedShowdownReport:
    """Merge multi-lane JSON outputs, enforce eligibility + lossless gates, and quarantine violations."""
    single_map: dict[str, ShowdownCell] = {}
    batched_map: dict[str, BatchedCell] = {}
    quarantined_single: list[ShowdownCell] = []
    quarantined_batched: list[BatchedCell] = []
    warnings: list[str] = []
    sources: list[str] = []

    def _ingest_single(cell: ShowdownCell) -> None:
        dec = check_rival_eligibility(
            cell.engine,
            cell.section,
            cell.model,
            cell.hw_tier,
            batch_size=cell.batch_size,
            lossy_override=cell.lossy or (not cell.quality.lossless_verified),
        )
        if dec.quarantined:
            cell.lossy = True
            cell.status = "quarantined_lossy"
            if not cell.lossy_reason:
                cell.lossy_reason = dec.reason
            quarantined_single.append(cell)
            return
        if not dec.eligible:
            if dec.suggested_status in ("oom", "unsupported_arch", "row_cap_exceeded"):
                cell.status = dec.suggested_status
                if not cell.notes:
                    cell.notes = dec.reason
            else:
                warnings.append(f"rejected cell {cell.cell_id}: {dec.reason}")
                return

        if cell.evidence_tag == "MEASURED" and cell.status == "ok":
            failures = cell.quality.evaluate_gates(cell.section, cell.temperature, cell.evidence_tag)
            if failures:
                cell.status = "failed_gate"
                cell.notes = "; ".join(failures)
                quarantined_single.append(cell)
                return

        prev = single_map.get(cell.cell_id)
        if prev is None or _evidence_priority(cell.evidence_tag, cell.status) >= _evidence_priority(
            prev.evidence_tag, prev.status
        ):
            single_map[cell.cell_id] = cell

    def _ingest_batched(cell: BatchedCell) -> None:
        dec = check_rival_eligibility(
            cell.engine,
            "2",
            cell.model,
            cell.hw_tier,
            batch_size=cell.batch_size,
            context_len=cell.context_len,
            lossy_override=cell.lossy or (not cell.quality.lossless_verified),
        )
        if dec.quarantined:
            cell.lossy = True
            cell.status = "quarantined_lossy"
            if not cell.lossy_reason:
                cell.lossy_reason = dec.reason
            quarantined_batched.append(cell)
            return
        if not dec.eligible:
            if dec.suggested_status in ("oom", "unsupported_arch", "row_cap_exceeded"):
                cell.status = dec.suggested_status
                if not cell.notes:
                    cell.notes = dec.reason
            else:
                warnings.append(f"rejected batched cell {cell.cell_id}: {dec.reason}")
                return

        if cell.evidence_tag == "MEASURED" and cell.status == "ok":
            if cell.wall_clock_total_tok_s is None or cell.summed_stream_tok_s is None:
                cell.status = "failed_gate"
                cell.notes = "batched MEASURED entry must report both wall_clock_total_tok_s and summed_stream_tok_s"
                quarantined_batched.append(cell)
                return
            failures = cell.quality.evaluate_gates("2", cell.temperature, cell.evidence_tag)
            if failures:
                cell.status = "failed_gate"
                cell.notes = "; ".join(failures)
                quarantined_batched.append(cell)
                return

        prev = batched_map.get(cell.cell_id)
        if prev is None or _evidence_priority(cell.evidence_tag, cell.status) >= _evidence_priority(
            prev.evidence_tag, prev.status
        ):
            batched_map[cell.cell_id] = cell

    if include_published_refs:
        ref_single, ref_batched = build_published_reference_entries()
        for c in ref_single:
            _ingest_single(c)
        for b in ref_batched:
            _ingest_batched(b)

    for lf in lane_files:
        p = Path(lf)
        sources.append(str(p))
        raw = load_lane_checkpoint(p)
        for c_dict in raw.get("cells", []):
            _ingest_single(ShowdownCell.from_dict(c_dict))
        for b_dict in raw.get("batched_cells", []):
            _ingest_batched(BatchedCell.from_dict(b_dict))

    single_sorted = sorted(
        single_map.values(),
        key=lambda c: (c.section, c.model, c.hw_tier, c.context_depth, c.temperature, c.workload, c.engine, c.variant),
    )
    batched_sorted = sorted(
        batched_map.values(),
        key=lambda b: (b.model, b.hw_tier, b.batch_size, b.context_len, b.temperature, b.engine, b.variant),
    )
    return MergedShowdownReport(
        protocol_version=PROTOCOL_VERSION,
        single_cells=single_sorted,
        batched_cells=batched_sorted,
        quarantined_single=quarantined_single,
        quarantined_batched=quarantined_batched,
        warnings=warnings,
        source_files=sources,
    )


def _fmt_num(val: float | None, decimals: int = 1, pending_if_none: bool = True) -> str:
    if val is None:
        return "pending" if pending_if_none else "-"
    return f"{val:.{decimals}f}"


def _fmt_int(val: int | None, pending_if_none: bool = True) -> str:
    if val is None:
        return "pending" if pending_if_none else "-"
    return str(val)


def _fmt_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _line(vals: list[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [_line(headers), sep]
    if not rows:
        empty = ["pending"] + ["-"] * (len(headers) - 1)
        lines.append(_line(empty))
    else:
        for r in rows:
            lines.append(_line(r))
    return "\n".join(lines)


def _status_value(cell_status: str, formatted_num: str) -> str:
    if cell_status in ("oom", "unsupported_arch", "row_cap_exceeded", "failed_gate", "quarantined_lossy"):
        return cell_status
    if cell_status == "pending":
        return "pending"
    return formatted_num


def render_all_scoreboards(report: MergedShowdownReport) -> str:
    """Compile plain-ASCII Markdown scoreboards with strict separation of microbenchmarks and external refs."""
    parts: list[str] = [
        f"# Frontier Showdown #2 Scoreboards (Protocol v{report.protocol_version})",
        "",
        "Evidence tags: `[MEASURED]` = run on our target GPU/CPU, `[PENDING]` = scheduled cell not yet executed, `[PUBLISHED REF]` / `[CITED]` / `[PUBLISHED]` / `[UNVERIFIED_CITED]` = external separate-host reference (isolated below).",
        "Zero fabricated numbers: unmeasured entries print `pending`. DeepSeek-V4.1-Flash kernel microbenchmarks are isolated in Section 4B, external references are isolated in Published External References (Separate Host), and lossy or gate-failing entries are quarantined at the bottom.",
        "",
    ]

    local_single = [
        c for c in report.single_cells if not _is_external_reference(c.evidence_tag, c.status)
    ]
    external_single = [
        c for c in report.single_cells if _is_external_reference(c.evidence_tag, c.status)
    ]
    local_batched = [
        b for b in report.batched_cells if not _is_external_reference(b.evidence_tag, b.status)
    ]
    external_batched = [
        b for b in report.batched_cells if _is_external_reference(b.evidence_tag, b.status)
    ]

    # Section 1A (same-machine full-model rows only)
    sec_1a = [
        c
        for c in local_single
        if c.section == "1A" and not _is_kernel_microbenchmark_cell(c)
    ]
    rows_1a = [
        [
            c.model,
            c.hw_tier,
            c.engine,
            c.variant,
            str(c.context_depth),
            _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
            _fmt_num(c.peak_vram_gb, 2, pending_if_none=(c.status == "pending")),
            _fmt_num(c.quality.kld_vs_fp16, 4, pending_if_none=False),
            f"[{c.evidence_tag}]",
            c.status,
        ]
        for c in sec_1a
    ]
    parts.extend(
        [
            "## Section 1A: Single-Stream Pure Autoregressive (B=1, M=1)",
            "",
            _fmt_table(
                ["Model", "HW Tier", "Engine", "Variant", "Depth", "Decode tok/s", "VRAM GB", "KLD", "Tag", "Status"],
                rows_1a,
            ),
            "",
        ]
    )

    # Section 1B (same-machine full-model rows only)
    sec_1b = [
        c
        for c in local_single
        if c.section == "1B" and not _is_kernel_microbenchmark_cell(c)
    ]
    rows_1b = [
        [
            c.model,
            c.hw_tier,
            c.engine,
            c.spec_method,
            f"M={c.spec_width}",
            str(c.context_depth),
            c.workload,
            f"T={c.temperature:.1f}",
            _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
            _fmt_num(c.acceptance_len, 2, pending_if_none=False),
            f"[{c.evidence_tag}]",
            c.status,
        ]
        for c in sec_1b
    ]
    parts.extend(
        [
            "## Section 1B: Single-Stream Lossless Speculative (B=1, Exact Target Distribution)",
            "",
            _fmt_table(
                [
                    "Model",
                    "HW Tier",
                    "Engine",
                    "Spec Method",
                    "Width",
                    "Depth",
                    "Workload",
                    "Temp",
                    "Decode tok/s",
                    "Tau",
                    "Tag",
                    "Status",
                ],
                rows_1b,
            ),
            "",
        ]
    )

    # Section 2 (Batched, same-machine full-model rows only)
    sec_2 = [b for b in local_batched if b.model not in MICROBENCHMARK_ONLY_MODELS]
    rows_2 = [
        [
            b.model,
            b.hw_tier,
            b.engine,
            b.variant,
            f"B={b.batch_size}",
            str(b.context_len),
            f"T={b.temperature:.1f}",
            _status_value(b.status, _fmt_num(b.wall_clock_total_tok_s, 1)),
            _status_value(b.status, _fmt_num(b.summed_stream_tok_s, 1)),
            _fmt_num(b.ttft_p50_ms, 1, pending_if_none=False),
            _fmt_num(b.ttft_p99_ms, 1, pending_if_none=False),
            _fmt_num(b.itl_p50_ms, 1, pending_if_none=False),
            _fmt_num(b.itl_p99_ms, 1, pending_if_none=False),
            _fmt_num(b.peak_vram_gb, 2, pending_if_none=(b.status == "pending")),
            _fmt_int(b.max_ctx_at_b64, pending_if_none=False),
            f"[{b.evidence_tag}]",
            b.status,
        ]
        for b in sec_2
    ]
    parts.extend(
        [
            "## Section 2: Batched-Stream (B=8/16/32/64, Dual Throughput Metrics)",
            "",
            _fmt_table(
                [
                    "Model",
                    "HW Tier",
                    "Engine",
                    "Variant",
                    "Batch",
                    "Ctx",
                    "Temp",
                    "Wall tok/s",
                    "Summed tok/s",
                    "TTFT p50",
                    "TTFT p99",
                    "ITL p50",
                    "ITL p99",
                    "VRAM GB",
                    "MaxCtx@B64",
                    "Tag",
                    "Status",
                ],
                rows_2,
            ),
            "",
        ]
    )

    # Section 3 (Strictly-Lossless Hybrid Offload, same-machine full-model rows only)
    sec_3 = [
        c
        for c in local_single
        if c.section == "3" and not _is_kernel_microbenchmark_cell(c)
    ]
    rows_3 = [
        [
            c.model,
            c.hw_tier,
            c.engine,
            c.variant,
            c.spec_method,
            str(c.context_depth),
            _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
            _fmt_num(c.peak_vram_gb, 1, pending_if_none=False),
            _fmt_num(c.host_ram_gb, 1, pending_if_none=False),
            _fmt_num(c.nvme_gb, 1, pending_if_none=False),
            _fmt_num(c.ssd_read_mb_per_tok, 2, pending_if_none=False),
            "0.000e+00"
            if c.quality.psr_max_abs_diff == 0.0
            else (_fmt_num(c.quality.psr_max_abs_diff, 3, pending_if_none=False)),
            f"[{c.evidence_tag}]",
            c.status,
        ]
        for c in sec_3
    ]
    parts.extend(
        [
            "## Section 3: Strictly-Lossless Hybrid GPU+RAM/NVMe Offload (0.000e+00 PSR Diff)",
            "",
            _fmt_table(
                [
                    "Model",
                    "HW Tier",
                    "Engine",
                    "Variant",
                    "Spec",
                    "Depth",
                    "Decode tok/s",
                    "VRAM GB",
                    "RAM GB",
                    "NVMe GB",
                    "SSD MB/tok",
                    "PSR Diff",
                    "Tag",
                    "Status",
                ],
                rows_3,
            ),
            "",
        ]
    )

    # Section 4A (Pure-CPU DDR5 Full-Model Decode) and Section 4B (Kernel Microbenchmarks)
    sec_4a = [
        c
        for c in local_single
        if c.section == "4" and not _is_kernel_microbenchmark_cell(c)
    ]
    rows_4a = [
        [
            c.model,
            c.hw_tier,
            c.engine,
            c.variant,
            c.spec_method,
            str(c.context_depth),
            _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
            f"[{c.evidence_tag}]",
            c.status,
            c.notes or "-",
        ]
        for c in sec_4a
    ]
    sec_4b = [c for c in local_single if _is_kernel_microbenchmark_cell(c)]
    rows_4b = [
        [
            c.model,
            c.hw_tier,
            c.engine,
            c.variant,
            str(c.context_depth),
            _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
            f"[{c.evidence_tag}]",
            c.status,
            c.notes or "-",
        ]
        for c in sec_4b
    ]
    parts.extend(
        [
            "## Section 4: Pure-CPU DDR5 Decode and Kernel Microbenchmarks",
            "",
            "### Section 4A: Pure-CPU DDR5 Full-Model Decode",
            "",
            _fmt_table(
                ["Model", "HW Tier", "Engine", "Variant", "Spec", "Depth", "Decode tok/s", "Tag", "Status", "Notes"],
                rows_4a,
            ),
            "",
            "### Section 4B: Kernel Microbenchmarks (No Public Weights)",
            "",
            "Synthetic primitive kernel microbenchmarks only (no public full-model weights; never comparable to end-to-end tok/s).",
            "",
            _fmt_table(
                ["Model", "HW Tier", "Engine", "Primitive Variant", "Depth", "Kernel Metric", "Tag", "Status", "Notes"],
                rows_4b,
            ),
            "",
        ]
    )

    # Published External References (Separate Host)
    ext_rows: list[list[str]] = []
    for c in external_single:
        cfg_desc = f"d={c.context_depth}"
        if c.spec_method and c.spec_method != "none":
            cfg_desc = f"{cfg_desc}, {c.spec_method} (M={c.spec_width})"
        if c.temperature != 0.0:
            cfg_desc = f"{cfg_desc}, T={c.temperature:.1f}"
        ext_rows.append(
            [
                c.section,
                c.model,
                c.hw_tier,
                c.engine,
                c.variant,
                cfg_desc,
                _status_value(c.status, _fmt_num(c.decode_tok_s, 1)),
                f"[{c.evidence_tag}]",
                c.status,
                c.notes or "-",
            ]
        )
    for b in external_batched:
        cfg_desc = f"B={b.batch_size}, ctx={b.context_len}"
        if b.spec_method and b.spec_method != "none":
            cfg_desc = f"{cfg_desc}, {b.spec_method} (M={b.spec_width})"
        if b.temperature != 0.0:
            cfg_desc = f"{cfg_desc}, T={b.temperature:.1f}"
        wall_s = _fmt_num(b.wall_clock_total_tok_s, 1)
        if b.summed_stream_tok_s is not None:
            metric_s = f"{wall_s} wall / {_fmt_num(b.summed_stream_tok_s, 1)} summed"
        else:
            metric_s = f"{wall_s} wall"
        ext_rows.append(
            [
                "2",
                b.model,
                b.hw_tier,
                b.engine,
                b.variant,
                cfg_desc,
                _status_value(b.status, metric_s),
                f"[{b.evidence_tag}]",
                b.status,
                b.notes or "-",
            ]
        )

    parts.extend(
        [
            "## Published External References (Separate Host)",
            "",
            "External, cited, and published competitor figures measured on separate hosts. Never mixed into same-machine `[MEASURED]` tables above.",
            "",
        ]
    )
    if ext_rows:
        parts.append(
            _fmt_table(
                [
                    "Section",
                    "Model",
                    "HW Tier",
                    "Engine",
                    "Variant",
                    "Config",
                    "Reported tok/s",
                    "Tag",
                    "Status",
                    "Notes",
                ],
                ext_rows,
            )
        )
    else:
        parts.append("No external or cited reference entries included in this report.")
    parts.append("")

    # Quarantine Table
    q_rows: list[list[str]] = []
    for c in report.quarantined_single:
        q_rows.append(
            [
                c.section,
                c.model,
                c.engine,
                c.variant,
                _fmt_num(c.decode_tok_s, 1, pending_if_none=False),
                c.status,
                c.lossy_reason or c.notes or "quarantined",
            ]
        )
    for b in report.quarantined_batched:
        q_rows.append(
            [
                "2",
                b.model,
                b.engine,
                b.variant,
                _fmt_num(b.wall_clock_total_tok_s, 1, pending_if_none=False),
                b.status,
                b.lossy_reason or b.notes or "quarantined",
            ]
        )
    parts.extend(
        [
            "## Quarantined / Disqualified Entries (Lossy or Failed Gate)",
            "",
            _fmt_table(
                ["Section", "Model", "Engine", "Variant", "Reported tok/s", "Status", "Disqualification Reason"],
                q_rows,
            ),
            "",
        ]
    )

    if report.warnings:
        parts.append("## Aggregator Warnings")
        parts.append("")
        for w in report.warnings:
            parts.append(f"- {w}")
        parts.append("")

    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Frontier Showdown #2 multi-lane benchmark protocol and scoreboard compiler."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan-lanes", help="Generate all Colab L4/G4 and RunPod 5090 lane manifests")
    p_plan.add_argument("--out-dir", required=True, help="Directory for lane JSON manifests")
    p_plan.add_argument(
        "--tier",
        choices=("swarm", "local_4090"),
        default="swarm",
        help="swarm = 9 Colab/RunPod lanes, local_4090 = the single dev-box lane",
    )

    p_merge = sub.add_parser("merge", help="Merge lane result JSON files and render scoreboards")
    p_merge.add_argument("--inputs", nargs="+", required=True, help="Input lane checkpoint JSON files")
    p_merge.add_argument("--out-json", required=True, help="Output merged JSON path")
    p_merge.add_argument("--out-md", required=True, help="Output rendered Markdown scoreboard path")
    p_merge.add_argument(
        "--no-published-refs",
        action="store_true",
        help="Omit built-in [PUBLISHED REF] competitor rows",
    )

    args = parser.parse_args(argv)
    if args.cmd == "plan-lanes":
        out_dir = Path(args.out_dir)
        if args.tier == "local_4090":
            manifests = [build_local_4090_lane(out_dir)]
        else:
            manifests = build_default_lane_manifests(out_dir)
        dispatcher = ColabSwarmDispatcher(out_dir)
        paths = dispatcher.emit_manifests(manifests)
        summary = [
            {
                "lane_id": m.lane_id,
                "hw_tier": m.hw_tier,
                "single_cells": len(m.cells),
                "batched_cells": len(m.batched_cells),
                "peak_cache_gb": m.peak_single_model_cache_gb(),
                "manifest": str(p),
            }
            for m, p in zip(manifests, paths)
        ]
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "merge":
        report = merge_lane_results(args.inputs, include_published_refs=not args.no_published_refs)
        write_lane_checkpoint_atomic(args.out_json, report.to_dict())
        md = render_all_scoreboards(report)
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="ascii")
        print(
            json.dumps(
                {
                    "single_cells": len(report.single_cells),
                    "batched_cells": len(report.batched_cells),
                    "quarantined": len(report.quarantined_single) + len(report.quarantined_batched),
                    "warnings": len(report.warnings),
                    "out_json": str(args.out_json),
                    "out_md": str(out_md),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
