"""1-shard-at-a-time streaming quantizer, mixed-bit profiles, NGQ2 slabs, and experts.mate I/O."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import struct
import sys
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from ._import_common import _is_mtp_tensor, _is_preserved_head, _load_config_json
from ._policy import classify_module_role
from .mlx_import import (
    _as_uint8_bytes,
    _decode_e8m0_scales,
    dequantize_fp8_block_scaled,
    dequantize_mxfp4,
    dequantize_nvfp4,
)
from .quantize import (
    TILE_LEN,
    CPTCTQIRCodec,
    QuantizedMatrix,
    choose_subspace_dim,
    pad_in_features,
    quantize_matrix,
    save_checkpoint,
)
from .sensitivity import _extract_layer_index, estimate_layer_bytes

EXPERTS_MATE_MAGIC = b"MATEEXP1"
EXPERT_RECORD_MAGIC = b"EXPR"
EXPERTS_MATE_ALIGNMENT = 4096
EXPERTS_MATE_VERSION = 1

NGQ2_MAGIC = b"NGQ2MATE"
NGQ2_ALIGNMENT = 4096
NGQ2_VERSION = 1
NGQ2_DEFAULT_BPP = 2.10

DEFAULT_HOST_RAM_CAP_BYTES = 16 * 1024 * 1024 * 1024
DEFAULT_DISK_CAP_BYTES = 180 * 1024 * 1024 * 1024

_EXPERT_ID_RE = re.compile(r"(?:^|\.)(?:experts|exps)\.(\d+)(?:\.|$)")
_EXPERT_PROJ_RE = re.compile(
    r"(?:^|\.)(gate_up_proj|gate_proj|up_proj|down_proj|w13|w1|w2|w3)(?:[._]weight)?$"
)
_SHARD_SUFFIX_RE = re.compile(r"\.shard_\d+$")

_VISION_SUBSTRINGS: tuple[str, ...] = (
    "model.visual.",
    "visual.",
    "vit.",
    "vision_tower",
    "vision_model",
)

_CONTROLLER_OR_NORM_KEYWORDS: tuple[str, ...] = (
    "loop_controllers",
    "loop_ctrl",
    "ctrl_",
    "block_attn_res",
    "block_res_",
    "dyn_conv4",
    "attn_conv_",
    "rel_bias",
    "attn_rel_",
    "sink_logit",
    "attn_sink",
    "layernorm",
    "rmsnorm",
    "norm",
    "conv1d",
    "a_log",
    "dt_bias",
    "ihc.mix",
    "ihc_mix",
    "ihc_alpha",
    "gr_mix",
)

_PLE_OR_ENGRAM_KEYWORDS: tuple[str, ...] = (
    "ple.table",
    "ple_embd",
    "ple_embedding",
    "ple_table",
    "per_layer_embed",
    "per_layer_embd",
    "engram.table",
    "engram_table",
    "engram_embd",
    "engram_embedding",
    "engram_layer.multi_head_embedding",
    "ngram_embd",
    "ngram_embedding",
    "ngram_table",
)

_SCALE_COMPANION_SUFFIXES: tuple[str, ...] = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_scale_inv",
    "_weight_scale",
    "_weight_scale_2",
    "_scale_inv",
    "_amax",
    ".amax",
    "_outer_scale_denominator",
    ".outer_scale_denominator",
    ".scales",
    "_scales",
    ".input_scale",
    "_input_scale",
    ".input_global_scale",
    ".activation_scale",
)


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _current_peak_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss
    return rss * 1024


def _extract_expert_index(name: str) -> int | None:
    m = _EXPERT_ID_RE.search(name.lower())
    if m is None:
        return None
    return int(m.group(1))


def _extract_expert_proj_kind(name: str) -> str | None:
    low = name.lower()
    m = _EXPERT_PROJ_RE.search(low)
    if m is None:
        return None
    tok = m.group(1)
    if tok == "w13":
        return "gate_up_proj"
    if tok == "w1":
        return "gate_proj"
    if tok == "w3":
        return "up_proj"
    if tok == "w2":
        return "down_proj"
    return tok


def is_vision_tensor(name: str) -> bool:
    """Return True when a tensor key belongs to a vision encoder / ViT tower."""
    low = name.lower()
    return any(tok in low for tok in _VISION_SUBSTRINGS)


def is_ple_or_engram_tensor(name: str, shape: tuple[int, ...] | None = None) -> bool:
    """Return True when a tensor name refers to a 2D PLE or Engram lookup table."""
    low = name.lower()
    if any(skip in low for skip in ("conv1d", "norm", "gate", "proj", "scale")):
        return False
    matched = any(k in low for k in _PLE_OR_ENGRAM_KEYWORDS)
    if not matched:
        if ("ple" in low or "engram" in low) and ("table" in low or "embd" in low or "embed" in low):
            matched = True
    if not matched:
        return False
    if shape is not None:
        return len(shape) == 2 and min(shape) >= 64
    return True


def is_controller_or_norm_tensor(name: str) -> bool:
    """Return True for rank-64 cross-pass controllers, norms, conv taps, and rel-bias."""
    low = name.lower()
    return any(k in low for k in _CONTROLLER_OR_NORM_KEYWORDS)


@dataclass(frozen=True, slots=True)
class QuantProfile:
    """Mixed-precision quantization profile for streaming frontier model conversion."""

    name: str
    architecture: str
    description: str
    routed_expert_bits: int = 2
    routed_bit_fractions: tuple[tuple[int, float], ...] = ()
    layer_routed_bits: tuple[tuple[int, int, int], ...] = ()
    shared_expert_bits: int = 4
    dense_bits: int = 4
    head_bits: int = 4
    embed_bits: int = 16
    controller_dtype: str = "float32"
    engram_bpp: float = NGQ2_DEFAULT_BPP
    trellis_depth: int = 10
    preserve_native_fp4_fp8: bool = False
    native_l0_19_format: str = ""
    native_l20_23_format: str = ""
    drafter_bits: int = 0
    max_host_ram_gb: float = 16.0
    max_disk_gb: float = 180.0

    def bits_for_layer_expert(self, layer_idx: int | None) -> int:
        if layer_idx is not None and self.layer_routed_bits:
            for lo, hi, bits in self.layer_routed_bits:
                if lo <= layer_idx <= hi:
                    return int(bits)
        return int(self.routed_expert_bits)


QUANT_PROFILES: dict[str, QuantProfile] = {
    "mixed_234_moe": QuantProfile(
        name="mixed_234_moe",
        architecture="qwen38_flash_next",
        description=(
            "20% 4b / 30% 3b / 50% 2b sensitivity-ranked routed MoE experts, "
            "4b/BF16 shared experts, attention, GDN, QSA, and head, plus 2.10-bpp NGQ2 PLE/Engram"
        ),
        routed_expert_bits=2,
        routed_bit_fractions=((4, 0.20), (3, 0.30), (2, 0.50)),
        shared_expert_bits=4,
        dense_bits=4,
        head_bits=4,
        embed_bits=8,
        controller_dtype="bfloat16",
        engram_bpp=2.10,
        trellis_depth=10,
    ),
    "inkling_l4_8gb": QuantProfile(
        name="inkling_l4_8gb",
        architecture="inkling2_loop",
        description=(
            "Inkling-2-Mini compact L4 profile (~8.3 GB weights): L0-19 routed experts 2b CPTC, "
            "L20-23 routed experts 3b CPTC, dense/attn/head 4b, rank-64 controllers and norms FP32/BF16"
        ),
        routed_expert_bits=2,
        layer_routed_bits=((0, 19, 2), (20, 23, 3)),
        shared_expert_bits=4,
        dense_bits=4,
        head_bits=4,
        embed_bits=8,
        controller_dtype="float32",
        engram_bpp=2.10,
        trellis_depth=10,
        drafter_bits=0,
    ),
    "inkling_l4_13gb": QuantProfile(
        name="inkling_l4_13gb",
        architecture="inkling2_loop",
        description=(
            "Inkling-2-Mini high-fidelity L4/5090 profile (~13.0 GB weights): L0-19 routed experts 3b CPTC, "
            "L20-23 routed experts 4b CPTC, dense/attn/head 4b, embed BF16, bundled DSpark preserved"
        ),
        routed_expert_bits=3,
        layer_routed_bits=((0, 19, 3), (20, 23, 4)),
        shared_expert_bits=4,
        dense_bits=4,
        head_bits=4,
        embed_bits=16,
        controller_dtype="float32",
        engram_bpp=2.10,
        trellis_depth=10,
        drafter_bits=16,
    ),
    "inkling_pro6000_native": QuantProfile(
        name="inkling_pro6000_native",
        architecture="inkling2_loop",
        description=(
            "Inkling-2-Mini native pass-through/4b profile for 32-96 GB Blackwell GPUs: "
            "preserves native NVFP4/MXFP8 or falls back to 4b CPTC with BF16 dense/head"
        ),
        routed_expert_bits=4,
        shared_expert_bits=16,
        dense_bits=16,
        head_bits=16,
        embed_bits=16,
        controller_dtype="float32",
        engram_bpp=2.10,
        trellis_depth=10,
        preserve_native_fp4_fp8=True,
        native_l0_19_format="nvfp4",
        native_l20_23_format="mxfp8",
        drafter_bits=16,
    ),
    "hy4_flash_3b_resident": QuantProfile(
        name="hy4_flash_3b_resident",
        architecture="hy4_flash",
        description=(
            "Hy4-Flash 3b CPTC LatentMoE backbone + 17.2 GB NGQ2 Engram fitting 96 GB Blackwell"
        ),
        routed_expert_bits=3,
        shared_expert_bits=4,
        dense_bits=4,
        head_bits=4,
        embed_bits=16,
        controller_dtype="bfloat16",
        engram_bpp=2.10,
        trellis_depth=10,
        drafter_bits=0,
    ),
}


def list_quant_profiles() -> list[str]:
    """Return all built-in quantization profile names."""
    return sorted(QUANT_PROFILES.keys())


def get_quant_profile(profile: str | QuantProfile) -> QuantProfile:
    """Resolve a profile name or return an existing QuantProfile instance."""
    if isinstance(profile, QuantProfile):
        return profile
    key = str(profile).strip().lower()
    if key not in QUANT_PROFILES:
        avail = ", ".join(list_quant_profiles())
        raise ValueError(f"unknown quantization profile {profile!r}; available: {avail}")
    return QUANT_PROFILES[key]


@dataclass(frozen=True, slots=True)
class ModelArchBudgetSpec:
    """Exact architectural shape specification for analytical profile byte-budget calculations."""

    name: str
    architecture: str
    num_layers: int
    hidden_size: int
    expert_in_dim: int
    expert_inter_dim: int
    num_experts: int
    shared_experts_per_layer: int
    vocab_size: int
    dense_proj_shapes: tuple[tuple[int, int, int], ...]  # (count_across_model, out_f, in_f)
    controller_and_norm_params: int
    engram_params: int = 0
    engram_row_dim: int = 512
    engram_row_meta_bytes: int = 2
    drafter_params: int = 0


FRONTIER_MODEL_SPECS: dict[str, ModelArchBudgetSpec] = {
    "inkling2_mini": ModelArchBudgetSpec(
        name="Inkling-2-Mini",
        architecture="inkling2_loop",
        num_layers=24,
        hidden_size=2304,
        expert_in_dim=2304,
        expert_inter_dim=1152,
        num_experts=128,
        shared_experts_per_layer=0,
        vocab_size=201024,
        dense_proj_shapes=(
            (24 * 4, 2304, 2304),
            (24 * 2, 2304, 1536),
            (24, 2304, 2304),
        ),
        controller_and_norm_params=74_000_000,
        engram_params=0,
        drafter_params=320_000_000,
    ),
    "qwen38_flash_next": ModelArchBudgetSpec(
        name="Qwen3.8-Flash-Next",
        architecture="qwen38_flash_next",
        num_layers=48,
        hidden_size=2560,
        expert_in_dim=2560,
        expert_inter_dim=640,
        num_experts=512,
        shared_experts_per_layer=1,
        vocab_size=248320,
        dense_proj_shapes=(
            (36, 10240, 2560),
            (36, 6144, 2560),
            (36, 2560, 6144),
            (12 * 2, 6144, 2560),
            (12 * 2, 512, 2560),
            (12, 1280, 2560),
            (48 * 2, 1280, 2560),
        ),
        controller_and_norm_params=70_000_000,
        engram_params=51_200_000_000,
        engram_row_dim=512,
        engram_row_meta_bytes=2,
        drafter_params=0,
    ),
    "hy4_flash": ModelArchBudgetSpec(
        name="Hy4-Flash",
        architecture="hy4_flash",
        num_layers=42,
        hidden_size=3072,
        expert_in_dim=1536,
        expert_inter_dim=1536,
        num_experts=512,
        shared_experts_per_layer=1,
        vocab_size=128000,
        dense_proj_shapes=(
            (42 * 2, 1536, 3072),
            (42 * 4, 3072, 3072),
            (12 * 2, 3072, 1536),
            (42 * 2, 1536, 3072),
        ),
        controller_and_norm_params=120_000_000,
        engram_params=63_500_000_000,
        engram_row_dim=256,
        engram_row_meta_bytes=4,
        drafter_params=0,
    ),
}


@dataclass(frozen=True, slots=True)
class ProfileByteBudget:
    """Exact analytical storage budget breakdown in bytes and decimal gigabytes."""

    model_name: str
    profile_name: str
    routed_expert_bytes: int
    shared_expert_bytes: int
    dense_attn_bytes: int
    head_bytes: int
    embed_bytes: int
    controller_norm_bytes: int
    drafter_bytes: int
    engram_ngq2_bytes: int
    backbone_bytes: int
    total_bytes: int
    routed_bit_counts: dict[int, int]

    @property
    def backbone_gb(self) -> float:
        return self.backbone_bytes / 1e9

    @property
    def engram_ngq2_gb(self) -> float:
        return self.engram_ngq2_bytes / 1e9

    @property
    def total_gb(self) -> float:
        return self.total_bytes / 1e9


def _estimate_matrix_storage_bytes(out_f: int, in_f: int, bits: int) -> int:
    if bits <= 0:
        return 0
    if bits == 16:
        return out_f * in_f * 2
    if bits == 32:
        return out_f * in_f * 4
    if bits == 8:
        return out_f * in_f + out_f * 4
    return estimate_layer_bytes(out_f, in_f, bits)


def _estimate_native_format_bytes(numel: int, fmt: str) -> int:
    f = fmt.strip().lower()
    if f == "nvfp4":
        return int(round(numel * 4.50 / 8.0))
    if f == "mxfp8":
        return int(round(numel * 8.25 / 8.0))
    return numel * 2


def _estimate_ngq2_slab_bytes(
    total_params: int,
    row_dim: int,
    row_meta_bytes: int = 2,
    bpp_floor: float = 0.0,
) -> int:
    if total_params <= 0:
        return 0
    eff_dim = max(TILE_LEN, int(math.ceil(row_dim / TILE_LEN) * TILE_LEN))
    tiles_per_row = eff_dim // TILE_LEN
    bytes_per_row = tiles_per_row * (64 + 2) + int(row_meta_bytes)
    n_rows = total_params // max(1, row_dim)
    slab_bytes = n_rows * bytes_per_row
    if bpp_floor > 0.0:
        slab_bytes = max(slab_bytes, int(round(total_params * bpp_floor / 8.0)))
    return _align_up(slab_bytes + NGQ2_ALIGNMENT, NGQ2_ALIGNMENT)


def estimate_profile_byte_budget(
    profile: str | QuantProfile,
    model_spec: str | ModelArchBudgetSpec | None = None,
    *,
    use_native_source: bool = False,
) -> ProfileByteBudget:
    """Compute exact CPTC + NGQ2 storage byte budgets for a model and QuantProfile."""
    prof = get_quant_profile(profile)
    if model_spec is None:
        arch_to_key = {
            "inkling2_loop": "inkling2_mini",
            "qwen38_flash_next": "qwen38_flash_next",
            "hy4_flash": "hy4_flash",
        }
        spec_key = arch_to_key.get(prof.architecture, "qwen38_flash_next")
        spec = FRONTIER_MODEL_SPECS[spec_key]
    elif isinstance(model_spec, str):
        key = model_spec.strip().lower().replace("-", "_").replace(".", "")
        alias = {
            "inkling_2_mini": "inkling2_mini",
            "inkling2_mini": "inkling2_mini",
            "inkling2_loop": "inkling2_mini",
            "qwen38_flash_next": "qwen38_flash_next",
            "hy4_flash": "hy4_flash",
        }
        resolved = alias.get(key, key)
        if resolved not in FRONTIER_MODEL_SPECS:
            raise ValueError(f"unknown model_spec {model_spec!r}")
        spec = FRONTIER_MODEL_SPECS[resolved]
    else:
        spec = model_spec

    routed_bytes = 0
    routed_bit_counts: dict[int, int] = {}

    if prof.preserve_native_fp4_fp8 and use_native_source and prof.native_l0_19_format:
        params_per_expert = 3 * spec.expert_in_dim * spec.expert_inter_dim
        for layer_idx in range(spec.num_layers):
            fmt = prof.native_l0_19_format if layer_idx < 20 else prof.native_l20_23_format
            layer_b = _estimate_native_format_bytes(spec.num_experts * params_per_expert, fmt)
            routed_bytes += layer_b
            b_tag = 4 if fmt == "nvfp4" else 8
            routed_bit_counts[b_tag] = routed_bit_counts.get(b_tag, 0) + spec.num_experts
    elif prof.layer_routed_bits:
        for layer_idx in range(spec.num_layers):
            bits = prof.bits_for_layer_expert(layer_idx)
            per_exp = (
                2 * _estimate_matrix_storage_bytes(spec.expert_inter_dim, spec.expert_in_dim, bits)
                + _estimate_matrix_storage_bytes(spec.expert_in_dim, spec.expert_inter_dim, bits)
            )
            routed_bytes += spec.num_experts * per_exp
            routed_bit_counts[bits] = routed_bit_counts.get(bits, 0) + spec.num_experts
    elif prof.routed_bit_fractions:
        total_experts = spec.num_layers * spec.num_experts
        assigned = 0
        sorted_fracs = sorted(prof.routed_bit_fractions, key=lambda kv: -kv[0])
        for idx, (bits, frac) in enumerate(sorted_fracs):
            if idx == len(sorted_fracs) - 1:
                cnt = max(0, total_experts - assigned)
            else:
                cnt = int(round(total_experts * frac))
                cnt = min(cnt, total_experts - assigned)
            assigned += cnt
            per_exp = (
                2 * _estimate_matrix_storage_bytes(spec.expert_inter_dim, spec.expert_in_dim, bits)
                + _estimate_matrix_storage_bytes(spec.expert_in_dim, spec.expert_inter_dim, bits)
            )
            routed_bytes += cnt * per_exp
            routed_bit_counts[bits] = routed_bit_counts.get(bits, 0) + cnt
    else:
        total_experts = spec.num_layers * spec.num_experts
        bits = prof.routed_expert_bits
        per_exp = (
            2 * _estimate_matrix_storage_bytes(spec.expert_inter_dim, spec.expert_in_dim, bits)
            + _estimate_matrix_storage_bytes(spec.expert_in_dim, spec.expert_inter_dim, bits)
        )
        routed_bytes = total_experts * per_exp
        routed_bit_counts[bits] = total_experts

    shared_bytes = 0
    if spec.shared_experts_per_layer > 0:
        per_shared = (
            2 * _estimate_matrix_storage_bytes(spec.expert_inter_dim, spec.expert_in_dim, prof.shared_expert_bits)
            + _estimate_matrix_storage_bytes(spec.expert_in_dim, spec.expert_inter_dim, prof.shared_expert_bits)
        )
        shared_bytes = spec.num_layers * spec.shared_experts_per_layer * per_shared

    dense_bytes = 0
    for count, out_f, in_f in spec.dense_proj_shapes:
        dense_bytes += count * _estimate_matrix_storage_bytes(out_f, in_f, prof.dense_bits)

    head_bytes = _estimate_matrix_storage_bytes(spec.vocab_size, spec.hidden_size, prof.head_bits)
    embed_bytes = _estimate_matrix_storage_bytes(spec.vocab_size, spec.hidden_size, prof.embed_bits)

    ctrl_elem_bytes = 4 if prof.controller_dtype == "float32" else 2
    ctrl_bytes = spec.controller_and_norm_params * ctrl_elem_bytes

    drafter_bytes = 0
    if spec.drafter_params > 0 and prof.drafter_bits > 0:
        if prof.drafter_bits == 16:
            drafter_bytes = spec.drafter_params * 2
        elif prof.drafter_bits == 8:
            drafter_bytes = spec.drafter_params
        else:
            drafter_bytes = int(round(spec.drafter_params * (prof.drafter_bits + 0.13) / 8.0))

    engram_bytes = _estimate_ngq2_slab_bytes(
        spec.engram_params,
        spec.engram_row_dim,
        row_meta_bytes=spec.engram_row_meta_bytes,
        bpp_floor=prof.engram_bpp if spec.engram_row_dim >= 512 else 0.0,
    )

    backbone_bytes = (
        routed_bytes
        + shared_bytes
        + dense_bytes
        + head_bytes
        + embed_bytes
        + ctrl_bytes
        + drafter_bytes
    )
    total_bytes = backbone_bytes + engram_bytes

    return ProfileByteBudget(
        model_name=spec.name,
        profile_name=prof.name,
        routed_expert_bytes=routed_bytes,
        shared_expert_bytes=shared_bytes,
        dense_attn_bytes=dense_bytes,
        head_bytes=head_bytes,
        embed_bytes=embed_bytes,
        controller_norm_bytes=ctrl_bytes,
        drafter_bytes=drafter_bytes,
        engram_ngq2_bytes=engram_bytes,
        backbone_bytes=backbone_bytes,
        total_bytes=total_bytes,
        routed_bit_counts=dict(sorted(routed_bit_counts.items())),
    )


def _depth_priority_score(layer_idx: int, expert_idx: int, total_layers: int) -> float:
    """U-shaped depth priority favoring boundary layers (L0, L1, L_end-1, L_end)."""
    if total_layers <= 1:
        pos_score = 1.0
    else:
        mid = 0.5 * (total_layers - 1)
        dist = abs(layer_idx - mid) / max(mid, 1.0)
        pos_score = 0.5 + 1.5 * (dist * dist)
        if layer_idx == 0 or layer_idx == total_layers - 1:
            pos_score += 1.0
        elif layer_idx == 1 or layer_idx == total_layers - 2:
            pos_score += 0.35
    return pos_score - (expert_idx * 1e-6)


def calibrate_natscale_jeffreys(
    scores: Sequence[float] | torch.Tensor,
    target_tau: float = 1.0,
    max_iters: int = 48,
) -> tuple[list[float], float]:
    """Calibrate expert sensitivity scores to target Jeffreys divergence tau (default 1.0 nat).

    Finds inverse temperature beta >= 0 so Boltzmann weights p_beta(i) = softmax(beta * s_i)
    satisfy J(p_beta || u) = D_KL(p_beta || u) + D_KL(u || p_beta) = target_tau relative to
    the uniform distribution u. Prevents flat or overly peaked scores from collapsing allocation.
    """
    if float(target_tau) <= 0.0:
        raise ValueError(f"target_tau must be positive, got {target_tau}")
    vals = (
        [float(x) for x in scores.detach().reshape(-1).tolist()]
        if isinstance(scores, torch.Tensor)
        else [float(x) for x in scores]
    )
    n = len(vals)
    if n == 0:
        return [], 0.0
    if n == 1:
        return [1.0], 0.0

    mean_v = sum(vals) / float(n)
    centered = [v - mean_v for v in vals]
    span = max(centered) - min(centered)
    if span <= 1e-12:
        return [1.0 / float(n)] * n, 0.0

    norm_s = [c / span for c in centered]

    def _softmax_and_jeffreys(b: float) -> tuple[list[float], float]:
        logits = [b * x for x in norm_s]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        probs = [e / z for e in exps]
        j_div = b * sum(p * x for p, x in zip(probs, norm_s))
        return probs, j_div

    lo = 0.0
    hi = 1.0
    _, j_hi = _softmax_and_jeffreys(hi)
    while j_hi < float(target_tau) and hi < 1e6:
        hi *= 2.0
        _, j_hi = _softmax_and_jeffreys(hi)

    probs = [1.0 / float(n)] * n
    mid = hi
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        probs, j_mid = _softmax_and_jeffreys(mid)
        if abs(j_mid - float(target_tau)) <= 1e-9:
            break
        if j_mid < float(target_tau):
            lo = mid
        else:
            hi = mid

    return probs, mid / span


def assign_routed_expert_bits(
    expert_keys: Sequence[str],
    profile: str | QuantProfile,
    sensitivity_ranks: Mapping[str, float] | None = None,
    total_layers: int | None = None,
    *,
    natscale_contrast: bool = False,
    natscale_target_tau: float = 1.0,
) -> dict[str, int]:
    """Assign bitwidths across routed MoE expert keys by layer range or sensitivity rank.

    All projections belonging to the same (layer_idx, expert_idx) receive the same
    bitwidth so contiguous experts.mate records and slot_table bit tags remain uniform.
    When `natscale_contrast=True`, calibrates expert sensitivity score spread to
    `natscale_target_tau` (default 1.0 nat) via Jeffreys-contrast temperature scaling
    (NatScale, arXiv:2610.20353) and performs rate-distortion bit allocation against
    the profile's average routed bit budget.
    """
    prof = get_quant_profile(profile)
    if not expert_keys:
        return {}

    groups: dict[tuple[int, int, str], list[str]] = {}
    max_layer = -1
    for key in expert_keys:
        l_idx = _extract_layer_index(key)
        e_idx = _extract_expert_index(key)
        if l_idx is not None and l_idx > max_layer:
            max_layer = l_idx
        if l_idx is not None and e_idx is not None:
            gkey = (l_idx, e_idx, "")
        else:
            gkey = (l_idx if l_idx is not None else -1, -1, key)
        groups.setdefault(gkey, []).append(key)

    eff_layers = total_layers if total_layers is not None else max(1, max_layer + 1)

    if prof.layer_routed_bits:
        out: dict[str, int] = {}
        for (l_idx, _e_idx, _raw), keys in groups.items():
            bits = prof.bits_for_layer_expert(l_idx if l_idx >= 0 else None)
            for k in keys:
                out[k] = bits
        return out

    if not prof.routed_bit_fractions:
        return {k: int(prof.routed_expert_bits) for k in expert_keys}

    scored: list[tuple[float, int, int, tuple[int, int, str]]] = []
    for gkey, keys in groups.items():
        l_idx, e_idx, _raw = gkey
        score: float | None = None
        if sensitivity_ranks is not None:
            cand_names = [
                f"L{l_idx}.E{e_idx}",
                f"layers.{l_idx}.experts.{e_idx}",
                *keys,
            ]
            for ck in cand_names:
                if ck in sensitivity_ranks:
                    score = float(sensitivity_ranks[ck])
                    break
        if score is None:
            score = _depth_priority_score(max(0, l_idx), max(0, e_idx), eff_layers)
        scored.append((score, l_idx, e_idx, gkey))

    scored.sort(key=lambda item: (-item[0], item[1], item[2], item[3][2]))

    n_groups = len(scored)
    if natscale_contrast:
        cal_weights, _ = calibrate_natscale_jeffreys(
            [item[0] for item in scored], target_tau=float(natscale_target_tau)
        )
        cand_bits = sorted({int(b) for b, _ in prof.routed_bit_fractions})
        if len(cand_bits) == 1:
            out = {}
            for item in scored:
                for k in groups[item[3]]:
                    out[k] = cand_bits[0]
            return out

        frac_sum = sum(float(f) for _, f in prof.routed_bit_fractions)
        target_bpw = sum(
            float(b) * float(f) for b, f in prof.routed_bit_fractions
        ) / max(frac_sum, 1e-12)
        level_idx = [0] * n_groups
        extra_bits = max(0, int(round((target_bpw - float(cand_bits[0])) * n_groups)))

        while extra_bits > 0:
            best_j = -1
            best_gain = -1.0
            best_step = 0
            for j in range(n_groups):
                lvl = level_idx[j]
                if lvl + 1 >= len(cand_bits):
                    continue
                cur_b = cand_bits[lvl]
                next_b = cand_bits[lvl + 1]
                step = next_b - cur_b
                if step > extra_bits:
                    continue
                gain = cal_weights[j] * ((2.0 ** (-2 * cur_b)) - (2.0 ** (-2 * next_b))) / float(step)
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_j = j
                    best_step = step
            if best_j < 0:
                break
            level_idx[best_j] += 1
            extra_bits -= best_step

        out = {}
        for j, item in enumerate(scored):
            bits = cand_bits[level_idx[j]]
            for k in groups[item[3]]:
                out[k] = int(bits)
        return out

    sorted_fracs = sorted(prof.routed_bit_fractions, key=lambda kv: -kv[0])
    out = {}
    cursor = 0
    for idx, (bits, frac) in enumerate(sorted_fracs):
        if idx == len(sorted_fracs) - 1:
            cnt = max(0, n_groups - cursor)
        else:
            cnt = int(round(n_groups * frac))
            cnt = min(cnt, n_groups - cursor)
        for j in range(cursor, cursor + cnt):
            gkey = scored[j][3]
            for k in groups[gkey]:
                out[k] = int(bits)
        cursor += cnt

    return out


def dequantize_mxfp8(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: int = 32,
    weight_scale_2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 weights (32 FP8 elements per E8M0 block scale) to FP32."""
    if weight_fp8.ndim < 2:
        raise ValueError(f"expected weight_fp8 with ndim >= 2, got shape {tuple(weight_fp8.shape)}")
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    device = weight_fp8.device
    if weight_fp8.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        w_f32 = weight_fp8.to(dtype=torch.float32)
    elif weight_fp8.dtype in (torch.uint8, torch.int8):
        w_f32 = weight_fp8.contiguous().view(torch.float8_e4m3fn).to(dtype=torch.float32)
    else:
        w_f32 = weight_fp8.to(dtype=torch.float32)

    if (
        weight_scale.ndim == w_f32.ndim
        and tuple(weight_scale.shape[:-1]) == tuple(w_f32.shape[:-1])
        and w_f32.shape[-1] == weight_scale.shape[-1] * bs
    ):
        scales = _decode_e8m0_scales(weight_scale, device=device)
        n_blocks = weight_scale.shape[-1]
        out = (w_f32.reshape(*w_f32.shape[:-1], n_blocks, bs) * scales.unsqueeze(-1)).reshape(
            w_f32.shape
        )
    elif (
        weight_scale.ndim == w_f32.ndim
        and tuple(weight_scale.shape[:-1]) == tuple(w_f32.shape[:-1])
        and weight_scale.shape[-1] == math.ceil(w_f32.shape[-1] / bs)
    ):
        scales = _decode_e8m0_scales(weight_scale, device=device)
        sc_full = scales.repeat_interleave(bs, dim=-1)[..., : w_f32.shape[-1]]
        out = w_f32 * sc_full
    else:
        out = dequantize_fp8_block_scaled(w_f32, weight_scale, block_size=(128, 128))

    if weight_scale_2 is not None:
        if isinstance(weight_scale_2, torch.Tensor):
            s2 = weight_scale_2.to(device=device, dtype=torch.float32)
            if s2.ndim == 0 or s2.numel() == 1:
                out = out * s2.reshape(())
            elif s2.ndim == 1 and out.ndim >= 2 and s2.shape[0] == out.shape[0]:
                view_shape = (s2.shape[0],) + (1,) * (out.ndim - 1)
                out = out * s2.reshape(view_shape)
            else:
                out = out * s2
        else:
            out = out * float(weight_scale_2)

    return out.contiguous()


_MAX_GPU_DEQUANT_BYTES = 512 * 1024 * 1024
_MAX_GPU_QUANT_FP32_BYTES = 256 * 1024 * 1024
_MAX_GPU_QUANT_BF16_BYTES = 512 * 1024 * 1024


def _apply_nvfp4_global_scale(
    out: torch.Tensor,
    scale: torch.Tensor | float | None,
) -> torch.Tensor:
    if scale is None:
        return out
    if not isinstance(scale, torch.Tensor):
        return out * float(scale)
    s2 = scale.to(device=out.device, dtype=torch.float32)
    if s2.ndim == 0 or s2.numel() == 1:
        return out * s2.reshape(())
    if s2.ndim == 1 and out.ndim >= 2 and s2.shape[0] == out.shape[0]:
        view_shape = (s2.shape[0],) + (1,) * (out.ndim - 1)
        return out * s2.reshape(view_shape)
    if s2.ndim == 2 and out.ndim == 3 and s2.shape[0] == out.shape[0]:
        if s2.shape[1] == 1:
            return out * s2.reshape(out.shape[0], 1, 1)
        if s2.shape[1] == out.shape[1]:
            return out * s2.unsqueeze(-1)
        if out.shape[1] % s2.shape[1] == 0:
            return out * s2.repeat_interleave(out.shape[1] // s2.shape[1], dim=1).unsqueeze(-1)
    if s2.ndim == out.ndim:
        if (
            out.ndim == 3
            and s2.shape[0] == out.shape[0]
            and s2.shape[2] == 1
            and s2.shape[1] not in (1, out.shape[1])
            and out.shape[1] % s2.shape[1] == 0
        ):
            return out * s2.repeat_interleave(out.shape[1] // s2.shape[1], dim=1)
        return out * s2
    return out * s2


def dequantize_modelopt_nvfp4_3d(
    weight_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    outer_scale_denom: torch.Tensor | float | None = None,
    *,
    weight_amax: torch.Tensor | float | None = None,
    weight_scale_2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Dequantize 2D or 3D TensorRT-ModelOpt NVFP4 weights to FP32.

    ``weight_u8`` packs 2 E2M1 nibbles per byte along the last dim, ``weight_scale``
    holds FP8 E4M3 scales per 16 elements along the last dim, and the global per-expert
    or per-tensor float32 scale is resolved from ``weight_scale_2``,
    ``1.0 / outer_scale_denom``, or ``weight_amax / (6.0 * 448.0)``.
    """
    out = dequantize_nvfp4(weight_u8, weight_scale, weight_scale_2=None)
    global_scale: torch.Tensor | float | None = None
    if weight_scale_2 is not None:
        global_scale = weight_scale_2
    elif outer_scale_denom is not None:
        if isinstance(outer_scale_denom, torch.Tensor):
            denom = outer_scale_denom.to(device=out.device, dtype=torch.float32)
            nz = denom.abs() > 1e-12
            safe_denom = torch.where(nz, denom, torch.ones_like(denom))
            global_scale = torch.where(nz, 1.0 / safe_denom, torch.zeros_like(denom))
        else:
            d_val = float(outer_scale_denom)
            global_scale = (1.0 / d_val) if abs(d_val) > 1e-12 else 0.0
    elif weight_amax is not None:
        inv_max = 1.0 / (6.0 * 448.0)
        if isinstance(weight_amax, torch.Tensor):
            global_scale = weight_amax.to(device=out.device, dtype=torch.float32) * inv_max
        else:
            global_scale = float(weight_amax) * inv_max
    return _apply_nvfp4_global_scale(out, global_scale).contiguous()


def _estimate_dequant_fp32_bytes(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
) -> int:
    if weight.dtype in (torch.uint8, torch.int8, torch.uint32, torch.int32) and weight_scale is not None:
        return int(weight.numel() * weight.element_size() * 2 * 4)
    return int(weight.numel() * 4)


def _slice_scale_range(
    scale: torch.Tensor | None,
    lo: int,
    hi: int,
    n_exp: int,
) -> torch.Tensor | None:
    if scale is None:
        return None
    if scale.ndim == 0 or scale.numel() == 1:
        return scale
    if scale.shape[0] == n_exp:
        return scale[lo:hi]
    return scale


def _slice_scale_for_expert(
    scale: torch.Tensor | None,
    e: int,
    n_exp: int,
) -> torch.Tensor | None:
    if scale is None:
        return None
    if scale.ndim == 0 or scale.numel() == 1:
        return scale
    if scale.shape[0] == n_exp:
        return scale[e]
    return scale


def _dequantize_stream_tensor_core(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
    weight_scale_2: torch.Tensor | None = None,
    weight_scale_inv: torch.Tensor | None = None,
    *,
    outer_scale_denom: torch.Tensor | None = None,
    weight_amax: torch.Tensor | None = None,
    fp8_block_size: tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, str]:
    if weight_scale_inv is not None:
        blk = fp8_block_size
        if (
            weight.ndim >= 2
            and weight_scale_inv.ndim == weight.ndim
            and weight_scale_inv.shape[-2] > 1
            and weight_scale_inv.shape[-1] > 1
        ):
            m_dim, k_dim = int(weight.shape[-2]), int(weight.shape[-1])
            sm, sk = int(weight_scale_inv.shape[-2]), int(weight_scale_inv.shape[-1])
            if (math.ceil(m_dim / blk[0]), math.ceil(k_dim / blk[1])) != (sm, sk):
                if m_dim % sm == 0 and k_dim % sk == 0:
                    blk = (m_dim // sm, k_dim // sk)
        return (
            dequantize_fp8_block_scaled(weight, weight_scale_inv, block_size=blk),
            "fp8",
        )

    if weight_scale is None:
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return weight.to(torch.float32), "fp8"
        return weight, "dense"

    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return (
            dequantize_mxfp8(weight, weight_scale, block_size=32, weight_scale_2=weight_scale_2),
            "mxfp8",
        )

    if weight.dtype == torch.int8 and weight_scale.is_floating_point():
        w_f32 = weight.to(torch.float32)
        sc = weight_scale.to(device=w_f32.device, dtype=torch.float32)
        if sc.ndim == 0 or sc.numel() == 1:
            return (w_f32 * sc.reshape(())).contiguous(), "int8"
        if sc.ndim == w_f32.ndim - 1 and tuple(sc.shape) == tuple(w_f32.shape[:-1]):
            return (w_f32 * sc.unsqueeze(-1)).contiguous(), "int8"
        if (
            sc.ndim == w_f32.ndim
            and sc.shape[-1] in (1, w_f32.shape[-1])
            and tuple(sc.shape[:-1]) == tuple(w_f32.shape[:-1])
        ):
            return (w_f32 * sc).contiguous(), "int8"

    if weight.dtype in (torch.uint8, torch.int8, torch.uint32, torch.int32):
        raw = _as_uint8_bytes(weight)
        if weight_scale.ndim == 0:
            w_f32 = weight.to(torch.float32)
            sc = weight_scale.to(device=w_f32.device, dtype=torch.float32)
            return (w_f32 * sc.reshape(())).contiguous(), "dense"
        s_last = int(weight_scale.shape[-1])
        r_last = int(raw.shape[-1])
        has_outer = outer_scale_denom is not None or weight_amax is not None
        if weight_scale_2 is not None or has_outer:
            if (raw.ndim == weight_scale.ndim + 1 and r_last == 8) or (r_last == s_last * 8):
                return (
                    dequantize_modelopt_nvfp4_3d(
                        weight,
                        weight_scale,
                        outer_scale_denom,
                        weight_amax=weight_amax,
                        weight_scale_2=weight_scale_2,
                    ),
                    "nvfp4",
                )
            if r_last == s_last * 32:
                return (
                    dequantize_mxfp8(weight, weight_scale, block_size=32, weight_scale_2=weight_scale_2),
                    "mxfp8",
                )
        if weight_scale.dtype == torch.float8_e4m3fn or r_last == s_last * 8:
            return (
                dequantize_modelopt_nvfp4_3d(
                    weight,
                    weight_scale,
                    outer_scale_denom,
                    weight_amax=weight_amax,
                    weight_scale_2=weight_scale_2,
                ),
                "nvfp4",
            )
        if raw.ndim == weight_scale.ndim + 1 and r_last == 16:
            return dequantize_mxfp4(weight, weight_scale), "mxfp4"
        if r_last == s_last * 16:
            return dequantize_mxfp4(weight, weight_scale), "mxfp4"
        if r_last == s_last * 32:
            return (
                dequantize_mxfp8(weight, weight_scale, block_size=32, weight_scale_2=weight_scale_2),
                "mxfp8",
            )

    return weight.to(torch.float32), "dense"


def dequantize_stream_tensor(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
    weight_scale_2: torch.Tensor | None = None,
    weight_scale_inv: torch.Tensor | None = None,
    *,
    outer_scale_denom: torch.Tensor | None = None,
    weight_amax: torch.Tensor | None = None,
    fp8_block_size: tuple[int, int] = (128, 128),
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, str]:
    """Dequantize an NVFP4, MXFP8, MXFP4, ModelOpt NVFP4, or block-scaled FP8 source tensor."""
    if device is None:
        return _dequantize_stream_tensor_core(
            weight,
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            weight_scale_inv=weight_scale_inv,
            outer_scale_denom=outer_scale_denom,
            weight_amax=weight_amax,
            fp8_block_size=fp8_block_size,
        )

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        est_bytes = _estimate_dequant_fp32_bytes(weight, weight_scale)
        if est_bytes <= _MAX_GPU_DEQUANT_BYTES:
            return _dequantize_stream_tensor_core(
                weight.to(device=target_dev),
                weight_scale=weight_scale.to(device=target_dev) if weight_scale is not None else None,
                weight_scale_2=weight_scale_2.to(device=target_dev) if weight_scale_2 is not None else None,
                weight_scale_inv=weight_scale_inv.to(device=target_dev) if weight_scale_inv is not None else None,
                outer_scale_denom=outer_scale_denom.to(device=target_dev) if outer_scale_denom is not None else None,
                weight_amax=weight_amax.to(device=target_dev) if weight_amax is not None else None,
                fp8_block_size=fp8_block_size,
            )
        if weight.ndim == 3 and (weight_scale is not None or weight_scale_inv is not None):
            n_exp = int(weight.shape[0])
            per_exp = max(1, est_bytes // max(1, n_exp))
            chunk_e = max(1, (256 * 1024 * 1024) // per_exp)
            out_cpu: torch.Tensor | None = None
            src_fmt = "dense"
            for e0 in range(0, n_exp, chunk_e):
                e1 = min(n_exp, e0 + chunk_e)
                ws_c = _slice_scale_range(weight_scale, e0, e1, n_exp)
                ws2_c = _slice_scale_range(weight_scale_2, e0, e1, n_exp)
                wsi_c = _slice_scale_range(weight_scale_inv, e0, e1, n_exp)
                osd_c = _slice_scale_range(outer_scale_denom, e0, e1, n_exp)
                amx_c = _slice_scale_range(weight_amax, e0, e1, n_exp)
                dec_c, src_fmt = _dequantize_stream_tensor_core(
                    weight[e0:e1].to(device=target_dev),
                    weight_scale=ws_c.to(device=target_dev) if ws_c is not None else None,
                    weight_scale_2=ws2_c.to(device=target_dev) if ws2_c is not None else None,
                    weight_scale_inv=wsi_c.to(device=target_dev) if wsi_c is not None else None,
                    outer_scale_denom=osd_c.to(device=target_dev) if osd_c is not None else None,
                    weight_amax=amx_c.to(device=target_dev) if amx_c is not None else None,
                    fp8_block_size=fp8_block_size,
                )
                if out_cpu is None:
                    out_cpu = torch.empty(
                        (n_exp, dec_c.shape[1], dec_c.shape[2]),
                        dtype=dec_c.dtype,
                        device="cpu",
                    )
                out_cpu[e0:e1].copy_(dec_c.cpu())
                del dec_c
            assert out_cpu is not None
            return out_cpu, src_fmt

    return _dequantize_stream_tensor_core(
        weight.to(device="cpu") if weight.device.type != "cpu" else weight,
        weight_scale=weight_scale.to(device="cpu") if (weight_scale is not None and weight_scale.device.type != "cpu") else weight_scale,
        weight_scale_2=weight_scale_2.to(device="cpu") if (weight_scale_2 is not None and weight_scale_2.device.type != "cpu") else weight_scale_2,
        weight_scale_inv=weight_scale_inv.to(device="cpu") if (weight_scale_inv is not None and weight_scale_inv.device.type != "cpu") else weight_scale_inv,
        outer_scale_denom=outer_scale_denom.to(device="cpu") if (outer_scale_denom is not None and outer_scale_denom.device.type != "cpu") else outer_scale_denom,
        weight_amax=weight_amax.to(device="cpu") if (weight_amax is not None and weight_amax.device.type != "cpu") else weight_amax,
        fp8_block_size=fp8_block_size,
    )


@dataclass(slots=True)
class NGQ2TableEntry:
    """Metadata entry for a single PLE or Engram table stored inside engram.ngq2."""

    name: str
    rows: int
    dim: int
    padded_dim: int
    tile_len: int
    offset: int
    payload_nbytes: int
    aligned_nbytes: int
    effective_bpw: float
    bits: int
    trellis_depth: int
    layer_idx: int | None
    gaterq_1b_offset: int | None = None
    gaterq_1b_nbytes: int = 0
    gaterq_1b_tile_len: int | None = None
    slack_tier: str | None = None

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "name": self.name,
            "rows": self.rows,
            "dim": self.dim,
            "padded_dim": self.padded_dim,
            "tile_len": self.tile_len,
            "offset": self.offset,
            "payload_nbytes": self.payload_nbytes,
            "aligned_nbytes": self.aligned_nbytes,
            "effective_bpw": self.effective_bpw,
            "bits": self.bits,
            "trellis_depth": self.trellis_depth,
            "layer_idx": self.layer_idx,
        }
        if self.gaterq_1b_offset is not None:
            d["gaterq_1b_offset"] = self.gaterq_1b_offset
            d["gaterq_1b_nbytes"] = self.gaterq_1b_nbytes
            d["gaterq_1b_tile_len"] = (
                self.tile_len if self.gaterq_1b_tile_len is None else self.gaterq_1b_tile_len
            )
        if self.slack_tier is not None:
            d["slack_tier"] = self.slack_tier
        return d


class NGQ2SlabWriter:
    """Streaming 2.10-bpp NGQ2 trellis slab writer for PLE and Engram tables."""

    _HEADER_FMT = "<8sIIIQQ"  # magic, version, alignment, num_tables, index_offset, index_size

    def __init__(
        self,
        path: str | Path,
        *,
        trellis_depth: int = 8,
        alignment: int = NGQ2_ALIGNMENT,
        chunk_rows: int = 32768,
        encode_device: torch.device | str | None = None,
        emit_gaterq_1b: bool = False,
        slack_tier_policy: object | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.trellis_depth = int(trellis_depth)
        self.alignment = int(alignment)
        self.chunk_rows = max(1, int(chunk_rows))
        self.emit_gaterq_1b = bool(emit_gaterq_1b)
        self.slack_tier_policy = slack_tier_policy
        self.codec = CPTCTQIRCodec(bits=2, trellis_depth=self.trellis_depth)
        if encode_device is None:
            self._encode_device = (
                torch.device("cuda")
                if (torch.cuda.is_available() and self.codec.can_use_gpu_op())
                else torch.device("cpu")
            )
        else:
            self._encode_device = torch.device(encode_device)
        self.entries: list[NGQ2TableEntry] = []
        self._fp = self.path.open("wb")
        self._closed = False
        self._write_placeholder_header()

    def _write_placeholder_header(self) -> None:
        hdr = struct.pack(
            self._HEADER_FMT,
            NGQ2_MAGIC,
            NGQ2_VERSION,
            self.alignment,
            0,
            0,
            0,
        )
        lut_bytes = np.ascontiguousarray(self.codec.codebook.lut_f32, dtype="<f4").tobytes()
        meta_u32 = struct.pack(
            "<IIII",
            int(self.codec.codebook.bits),
            int(self.codec.codebook.trellis_depth),
            int(self.codec.codebook.a0),
            int(self.codec.codebook.a1),
        )
        blob = hdr + meta_u32 + lut_bytes
        pad = _align_up(len(blob), self.alignment) - len(blob)
        self._fp.write(blob)
        if pad > 0:
            self._fp.write(b"\x00" * pad)

    def add_table(self, name: str, table: torch.Tensor) -> NGQ2TableEntry:
        """Encode a 2D [rows, dim] PLE/Engram table in bounded row chunks."""
        if table.ndim != 2:
            raise ValueError(f"NGQ2 table {name!r} must be 2D, got shape {tuple(table.shape)}")
        rows, dim = int(table.shape[0]), int(table.shape[1])
        padded_dim = int(math.ceil(dim / TILE_LEN) * TILE_LEN)
        tiles_per_row = padded_dim // TILE_LEN

        cur = self._fp.tell()
        aligned_start = _align_up(cur, self.alignment)
        if aligned_start > cur:
            self._fp.write(b"\x00" * (aligned_start - cur))

        use_gpu = self._encode_device.type == "cuda" and self.codec.can_use_gpu_op()
        payload_bytes = 0
        for r0 in range(0, rows, self.chunk_rows):
            r1 = min(rows, r0 + self.chunk_rows)
            n_r = r1 - r0
            if use_gpu:
                chunk_t = table[r0:r1].detach().to(device=self._encode_device, dtype=torch.float32)
                if padded_dim > dim:
                    chunk_t = torch.nn.functional.pad(chunk_t, (0, padded_dim - dim))
                row_rms_t = torch.sqrt(torch.mean(chunk_t * chunk_t, dim=1, keepdim=True))
                row_rms_t = torch.where(row_rms_t > 1e-8, row_rms_t, torch.ones_like(row_rms_t))
                row_scales_f16_t = row_rms_t.squeeze(1).to(torch.float16)
                row_scales_f32_t = row_scales_f16_t.to(torch.float32).unsqueeze(1).clamp(min=1e-8)
                normed_t = (chunk_t / row_scales_f32_t).contiguous()

                tiles_t = normed_t.view(n_r * tiles_per_row, TILE_LEN)
                packed_t, tile_scales_t = self.codec.encode_tiles_gpu(tiles_t)
                tile_scales_f16_t = tile_scales_t.view(n_r, tiles_per_row).to(torch.float16)
                packed_rows_t = packed_t.view(n_r, tiles_per_row * 64).to(torch.uint8)

                if sys.byteorder == "little":
                    rs_u8 = row_scales_f16_t.contiguous().view(torch.uint8).view(n_r, 2)
                    ts_u8 = tile_scales_f16_t.contiguous().view(torch.uint8).view(n_r, tiles_per_row * 2)
                    row_slab = torch.cat([rs_u8, ts_u8, packed_rows_t], dim=1).contiguous().cpu().numpy()
                else:
                    row_scales_f16 = row_scales_f16_t.cpu().numpy().astype("<f2", copy=False)
                    tile_scales_f16 = tile_scales_f16_t.cpu().numpy().astype("<f2", copy=False)
                    packed_rows = packed_rows_t.cpu().numpy()
                    rs_bytes = row_scales_f16.view(np.uint8).reshape(n_r, 2)
                    ts_bytes = tile_scales_f16.view(np.uint8).reshape(n_r, tiles_per_row * 2)
                    row_slab = np.ascontiguousarray(np.concatenate([rs_bytes, ts_bytes, packed_rows], axis=1))
                del chunk_t, row_rms_t, row_scales_f16_t, row_scales_f32_t, normed_t, tiles_t
                del packed_t, tile_scales_t, tile_scales_f16_t, packed_rows_t
            else:
                chunk = table[r0:r1].detach().to(device="cpu", dtype=torch.float32).numpy()
                if padded_dim > dim:
                    chunk = np.pad(chunk, ((0, 0), (0, padded_dim - dim)), mode="constant")
                row_rms = np.sqrt(np.mean(chunk * chunk, axis=1, keepdims=True)).astype(np.float32)
                row_rms = np.where(row_rms > np.float32(1e-8), row_rms, np.float32(1.0))
                row_scales_f16 = row_rms.reshape(n_r).astype("<f2")
                row_scales_f32 = row_scales_f16.astype(np.float32)[:, None]
                normed = np.ascontiguousarray(chunk / np.maximum(row_scales_f32, np.float32(1e-8)), dtype=np.float32)

                tiles = normed.reshape(n_r * tiles_per_row, TILE_LEN)
                packed, tile_scales = self.codec.encode_tiles(tiles)
                tile_scales_f16 = np.ascontiguousarray(tile_scales.reshape(n_r, tiles_per_row), dtype="<f2")
                packed_rows = np.ascontiguousarray(packed.reshape(n_r, tiles_per_row * 64), dtype=np.uint8)

                # Interleave per-row [row_scale_f16 (2B) | tile_scales_f16 (2*T B) | packed_2b (64*T B)]
                # so a single contiguous read fetches any row directly.
                rs_bytes = row_scales_f16.view(np.uint8).reshape(n_r, 2)
                ts_bytes = tile_scales_f16.view(np.uint8).reshape(n_r, tiles_per_row * 2)
                row_slab = np.ascontiguousarray(np.concatenate([rs_bytes, ts_bytes, packed_rows], axis=1))

            raw = row_slab.tobytes()
            self._fp.write(raw)
            payload_bytes += len(raw)

        end_pos = self._fp.tell()
        aligned_end = _align_up(end_pos, self.alignment)
        if aligned_end > end_pos:
            self._fp.write(b"\x00" * (aligned_end - end_pos))
        aligned_nbytes = aligned_end - aligned_start

        layer_idx = _extract_layer_index(name)
        slack_tier: str | None = None
        if self.slack_tier_policy is not None and layer_idx is not None:
            classify_fn = getattr(self.slack_tier_policy, "classify_layer", None)
            if callable(classify_fn):
                placement = classify_fn(layer_idx)
                slack_tier = str(getattr(placement, "tier", placement))

        gaterq_1b_offset: int | None = None
        gaterq_1b_nbytes = 0
        gaterq_1b_tile_len: int | None = None
        if self.emit_gaterq_1b:
            from mate.engram import encode_gaterq1_rows

            gaterq_1b_offset = self._fp.tell()
            gaterq_1b_tile_len = TILE_LEN
            for r0 in range(0, rows, self.chunk_rows):
                r1 = min(rows, r0 + self.chunk_rows)
                chunk = table[r0:r1].detach().to(device="cpu", dtype=torch.float32).numpy()
                if padded_dim > dim:
                    chunk = np.pad(chunk, ((0, 0), (0, padded_dim - dim)), mode="constant")
                g_rows, _ = encode_gaterq1_rows(chunk, tile_len=TILE_LEN)
                g_raw = g_rows.tobytes()
                self._fp.write(g_raw)
                gaterq_1b_nbytes += len(g_raw)
            g_end = self._fp.tell()
            g_aligned_end = _align_up(g_end, self.alignment)
            if g_aligned_end > g_end:
                self._fp.write(b"\x00" * (g_aligned_end - g_end))

        eff_bpw = (payload_bytes * 8.0) / float(max(1, rows * dim))
        entry = NGQ2TableEntry(
            name=name,
            rows=rows,
            dim=dim,
            padded_dim=padded_dim,
            tile_len=TILE_LEN,
            offset=aligned_start,
            payload_nbytes=payload_bytes,
            aligned_nbytes=aligned_nbytes,
            effective_bpw=eff_bpw,
            bits=2,
            trellis_depth=self.trellis_depth,
            layer_idx=layer_idx,
            gaterq_1b_offset=gaterq_1b_offset,
            gaterq_1b_nbytes=gaterq_1b_nbytes,
            gaterq_1b_tile_len=gaterq_1b_tile_len,
            slack_tier=slack_tier,
        )
        self.entries.append(entry)
        return entry

    def finalize(self) -> dict[str, object]:
        if self._closed:
            return self._index_dict()
        index_dict = self._index_dict()
        index_bytes = json.dumps(index_dict, separators=(",", ":")).encode("utf-8")

        cur = self._fp.tell()
        index_offset = _align_up(cur, self.alignment)
        if index_offset > cur:
            self._fp.write(b"\x00" * (index_offset - cur))
        self._fp.write(index_bytes)
        end_pos = self._fp.tell()
        pad = _align_up(end_pos, self.alignment) - end_pos
        if pad > 0:
            self._fp.write(b"\x00" * pad)

        self._fp.seek(0)
        hdr = struct.pack(
            self._HEADER_FMT,
            NGQ2_MAGIC,
            NGQ2_VERSION,
            self.alignment,
            len(self.entries),
            index_offset,
            len(index_bytes),
        )
        self._fp.write(hdr)
        self._fp.close()
        self._closed = True
        return index_dict

    def _index_dict(self) -> dict[str, object]:
        return {
            "format": "mate-ngq2-v1",
            "alignment": self.alignment,
            "bits": 2,
            "trellis_depth": self.trellis_depth,
            "a0": int(self.codec.codebook.a0),
            "a1": int(self.codec.codebook.a1),
            "tables": [e.to_dict() for e in self.entries],
        }


def read_ngq2_index(path: str | Path) -> dict[str, object]:
    """Read the header and JSON table directory from an engram.ngq2 binary slab."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_size = struct.calcsize(NGQ2SlabWriter._HEADER_FMT)
        hdr = f.read(hdr_size)
        magic, version, alignment, num_tables, index_offset, index_size = struct.unpack(
            NGQ2SlabWriter._HEADER_FMT, hdr
        )
        if magic != NGQ2_MAGIC:
            raise ValueError(f"invalid NGQ2 magic {magic!r} in {p}")
        f.seek(index_offset)
        raw_idx = f.read(index_size)
        index = json.loads(raw_idx.decode("utf-8"))
        index["version"] = version
        index["alignment"] = alignment
        index["num_tables"] = num_tables
        return index


def decode_ngq2_table(
    path: str | Path,
    table_name: str,
    row_indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """Decode all or selected rows from an engram.ngq2 table back to FP32."""
    p = Path(path)
    idx = read_ngq2_index(p)
    target = None
    for entry in idx["tables"]:  # type: ignore[index]
        if entry["name"] == table_name:
            target = entry
            break
    if target is None:
        raise KeyError(f"table {table_name!r} not found in {p}")

    rows = int(target["rows"])
    dim = int(target["dim"])
    padded_dim = int(target["padded_dim"])
    tiles_per_row = padded_dim // TILE_LEN
    row_stride = 2 + tiles_per_row * (2 + 64)
    offset = int(target["offset"])
    trellis_depth = int(target["trellis_depth"])
    codec = CPTCTQIRCodec(bits=2, trellis_depth=trellis_depth)

    sel = list(range(rows)) if row_indices is None else [int(r) for r in row_indices]
    n_sel = len(sel)
    raw_rows = np.empty((n_sel, row_stride), dtype=np.uint8)
    with p.open("rb") as f:
        for i, r in enumerate(sel):
            if not (0 <= r < rows):
                raise IndexError(f"row {r} out of bounds for table {table_name!r} ({rows} rows)")
            f.seek(offset + r * row_stride)
            buf = f.read(row_stride)
            raw_rows[i] = np.frombuffer(buf, dtype=np.uint8, count=row_stride)

    row_scales = raw_rows[:, :2].copy().view("<f2").astype(np.float32).reshape(n_sel, 1)
    ts_end = 2 + tiles_per_row * 2
    tile_scales = raw_rows[:, 2:ts_end].copy().view("<f2").astype(np.float32).reshape(n_sel * tiles_per_row)
    packed = np.ascontiguousarray(raw_rows[:, ts_end:].reshape(n_sel * tiles_per_row, 64), dtype=np.uint8)
    dec = codec.decode_tiles(packed, tile_scales).reshape(n_sel, padded_dim)
    out = np.ascontiguousarray((dec * row_scales)[:, :dim], dtype=np.float32)
    return torch.from_numpy(out)


def decode_ngq2_gaterq1_table(
    path: str | Path,
    table_name: str,
    row_indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """Decode all or selected rows from a GateRQ 1-bit side-table inside engram.ngq2."""
    from mate.engram import ENGRAM_FMT_GATERQ1, _decode_rows_numpy_f32, format_row_stride

    p = Path(path)
    idx = read_ngq2_index(p)
    target = None
    for entry in idx["tables"]:  # type: ignore[index]
        if entry["name"] == table_name:
            target = entry
            break
    if target is None:
        raise KeyError(f"table {table_name!r} not found in {p}")
    if target.get("gaterq_1b_offset") is None:
        raise KeyError(f"table {table_name!r} in {p} does not contain a GateRQ 1-bit side-table")

    rows = int(target["rows"])
    dim = int(target["dim"])
    padded_dim = int(target["padded_dim"])
    tile_len = int(target.get("gaterq_1b_tile_len") or target["tile_len"])
    row_stride = format_row_stride(ENGRAM_FMT_GATERQ1, padded_dim, tile_len)
    offset = int(target["gaterq_1b_offset"])

    sel = list(range(rows)) if row_indices is None else [int(r) for r in row_indices]
    n_sel = len(sel)
    if n_sel == 0:
        return torch.empty((0, dim), dtype=torch.float32)

    raw_rows = np.empty((n_sel, row_stride), dtype=np.uint8)
    with p.open("rb") as f:
        for i, r in enumerate(sel):
            if not (0 <= r < rows):
                raise IndexError(f"row {r} out of bounds for table {table_name!r} ({rows} rows)")
            f.seek(offset + r * row_stride)
            buf = f.read(row_stride)
            if len(buf) != row_stride:
                raise IOError(f"short read for GateRQ 1-bit row {r} in {p}")
            raw_rows[i] = np.frombuffer(buf, dtype=np.uint8, count=row_stride)

    dec = _decode_rows_numpy_f32(
        raw_rows,
        ENGRAM_FMT_GATERQ1,
        padded_dim,
        tile_len,
        0,
        0,
        0,
        None,
    )
    out = np.ascontiguousarray(dec[:, :dim], dtype=np.float32)
    return torch.from_numpy(out)


@dataclass(slots=True)
class ExpertMateEntry:
    """Directory entry for one 4 KiB-aligned contiguous MoE expert record."""

    layer_idx: int
    expert_idx: int
    bits: int
    trellis_depth: int
    subspace_dim: int
    hidden_size: int
    inter_size: int
    offset: int
    payload_nbytes: int
    aligned_nbytes: int
    flags: int

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_idx": self.layer_idx,
            "expert_idx": self.expert_idx,
            "bits": self.bits,
            "trellis_depth": self.trellis_depth,
            "subspace_dim": self.subspace_dim,
            "hidden_size": self.hidden_size,
            "inter_size": self.inter_size,
            "offset": self.offset,
            "payload_nbytes": self.payload_nbytes,
            "aligned_nbytes": self.aligned_nbytes,
            "flags": self.flags,
        }


class ExpertsMateWriter:
    """Writer for 4 KiB-aligned contiguous [gate|up|down] experts.mate binary containers."""

    _FILE_HEADER_FMT = "<8sIIIQQ"
    _REC_HEADER_FMT = "<4sIIBBHIIIIIIIIIII"  # 64 bytes exact

    def __init__(
        self,
        path: str | Path,
        *,
        alignment: int = EXPERTS_MATE_ALIGNMENT,
    ) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a power of two, got {alignment}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.alignment = int(alignment)
        self.entries: list[ExpertMateEntry] = []
        self._fp = self.path.open("wb")
        self._closed = False
        hdr = struct.pack(
            self._FILE_HEADER_FMT,
            EXPERTS_MATE_MAGIC,
            EXPERTS_MATE_VERSION,
            self.alignment,
            0,
            0,
            0,
        )
        self._fp.write(hdr)
        self._fp.write(b"\x00" * (self.alignment - len(hdr)))

    def write_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        gate_qm: QuantizedMatrix | None = None,
        up_qm: QuantizedMatrix | None = None,
        down_qm: QuantizedMatrix | None = None,
        fused_gate_up: bool = False,
    ) -> ExpertMateEntry:
        """Append one 4 KiB-aligned contiguous expert record to experts.mate."""
        ref = gate_qm or up_qm or down_qm
        if ref is None:
            raise ValueError("at least one of gate_qm, up_qm, or down_qm must be provided")

        def _bytes_of(t: torch.Tensor | None) -> bytes:
            if t is None:
                return b""
            return t.detach().contiguous().cpu().numpy().tobytes()

        gate_p = _bytes_of(gate_qm.packed if gate_qm is not None else None)
        gate_s = _bytes_of(gate_qm.tile_scales if gate_qm is not None else None)
        up_p = _bytes_of(up_qm.packed if up_qm is not None else None)
        up_s = _bytes_of(up_qm.tile_scales if up_qm is not None else None)
        down_p = _bytes_of(down_qm.packed if down_qm is not None else None)
        down_s = _bytes_of(down_qm.tile_scales if down_qm is not None else None)
        in_signs_qm = gate_qm if gate_qm is not None else up_qm
        in_signs = _bytes_of(in_signs_qm.signs_in if in_signs_qm is not None else None)
        dn_signs = _bytes_of(down_qm.signs_in if down_qm is not None else None)

        flags = 0
        if gate_qm is not None:
            flags |= 1
        if up_qm is not None:
            flags |= 2
        if down_qm is not None:
            flags |= 4
        if fused_gate_up:
            flags |= 8

        hidden_size = int(
            gate_qm.in_features
            if gate_qm is not None
            else (down_qm.out_features if down_qm is not None else ref.in_features)
        )
        inter_size = int(
            (gate_qm.out_features // 2 if fused_gate_up else gate_qm.out_features)
            if gate_qm is not None
            else (down_qm.in_features if down_qm is not None else ref.out_features)
        )

        rec_hdr = struct.pack(
            self._REC_HEADER_FMT,
            EXPERT_RECORD_MAGIC,
            int(layer_idx),
            int(expert_idx),
            int(ref.bits),
            int(ref.trellis_depth),
            int(ref.subspace_dim),
            hidden_size,
            inter_size,
            len(gate_p),
            len(gate_s),
            len(up_p),
            len(up_s),
            len(down_p),
            len(down_s),
            len(in_signs),
            len(dn_signs),
            flags,
        )

        cur = self._fp.tell()
        offset = _align_up(cur, self.alignment)
        if offset > cur:
            self._fp.write(b"\x00" * (offset - cur))

        parts = (rec_hdr, gate_p, gate_s, up_p, up_s, down_p, down_s, in_signs, dn_signs)
        payload_nbytes = 0
        for part in parts:
            if part:
                self._fp.write(part)
                payload_nbytes += len(part)

        aligned_nbytes = _align_up(payload_nbytes, self.alignment)
        pad = aligned_nbytes - payload_nbytes
        if pad > 0:
            self._fp.write(b"\x00" * pad)

        entry = ExpertMateEntry(
            layer_idx=int(layer_idx),
            expert_idx=int(expert_idx),
            bits=int(ref.bits),
            trellis_depth=int(ref.trellis_depth),
            subspace_dim=int(ref.subspace_dim),
            hidden_size=hidden_size,
            inter_size=inter_size,
            offset=offset,
            payload_nbytes=payload_nbytes,
            aligned_nbytes=aligned_nbytes,
            flags=flags,
        )
        self.entries.append(entry)
        return entry

    def finalize(self) -> dict[str, object]:
        if self._closed:
            return self._index_dict()
        idx_dict = self._index_dict()
        idx_bytes = json.dumps(idx_dict, separators=(",", ":")).encode("utf-8")

        cur = self._fp.tell()
        index_offset = _align_up(cur, self.alignment)
        if index_offset > cur:
            self._fp.write(b"\x00" * (index_offset - cur))
        self._fp.write(idx_bytes)
        end_pos = self._fp.tell()
        pad = _align_up(end_pos, self.alignment) - end_pos
        if pad > 0:
            self._fp.write(b"\x00" * pad)

        self._fp.seek(0)
        hdr = struct.pack(
            self._FILE_HEADER_FMT,
            EXPERTS_MATE_MAGIC,
            EXPERTS_MATE_VERSION,
            self.alignment,
            len(self.entries),
            index_offset,
            len(idx_bytes),
        )
        self._fp.write(hdr)
        self._fp.close()
        self._closed = True
        return idx_dict

    def _index_dict(self) -> dict[str, object]:
        return {
            "format": "mate-experts-v1",
            "alignment": self.alignment,
            "num_records": len(self.entries),
            "records": [e.to_dict() for e in self.entries],
        }


def read_experts_mate_index(path: str | Path) -> dict[str, object]:
    """Read header and JSON directory from an experts.mate binary container."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_size = struct.calcsize(ExpertsMateWriter._FILE_HEADER_FMT)
        hdr = f.read(hdr_size)
        magic, version, alignment, num_records, index_offset, index_size = struct.unpack(
            ExpertsMateWriter._FILE_HEADER_FMT, hdr
        )
        if magic != EXPERTS_MATE_MAGIC:
            raise ValueError(f"invalid experts.mate magic {magic!r} in {p}")
        f.seek(index_offset)
        raw_idx = f.read(index_size)
        idx = json.loads(raw_idx.decode("utf-8"))
        idx["version"] = version
        idx["alignment"] = alignment
        idx["num_records"] = num_records
        return idx


def read_expert_record_header(path: str | Path, offset: int) -> dict[str, int]:
    """Read and unpack the 64-byte EXPR header at a record offset in experts.mate."""
    p = Path(path)
    rec_sz = struct.calcsize(ExpertsMateWriter._REC_HEADER_FMT)
    with p.open("rb") as f:
        f.seek(offset)
        raw = f.read(rec_sz)
    fields = struct.unpack(ExpertsMateWriter._REC_HEADER_FMT, raw)
    if fields[0] != EXPERT_RECORD_MAGIC:
        raise ValueError(f"invalid expert record magic {fields[0]!r} at offset {offset}")
    return {
        "layer_idx": fields[1],
        "expert_idx": fields[2],
        "bits": fields[3],
        "trellis_depth": fields[4],
        "subspace_dim": fields[5],
        "hidden_size": fields[6],
        "inter_size": fields[7],
        "gate_packed_bytes": fields[8],
        "gate_scales_bytes": fields[9],
        "up_packed_bytes": fields[10],
        "up_scales_bytes": fields[11],
        "down_packed_bytes": fields[12],
        "down_scales_bytes": fields[13],
        "signs_in_bytes": fields[14],
        "down_signs_bytes": fields[15],
        "flags": fields[16],
    }


@dataclass(slots=True)
class StreamQuantReport:
    """Summary of a 1-shard-at-a-time streaming quantization run."""

    output_dir: Path
    index_path: Path
    profile_name: str
    architecture: str
    shards_processed: int
    shards_deleted: int
    layers_quantized: int
    experts_written: int
    engram_tables_written: int
    original_bytes: int
    quantized_bytes: int
    experts_mate_bytes: int
    engram_ngq2_bytes: int
    by_role: dict[str, int]
    bit_histogram: dict[int, int]
    peak_rss_bytes: int
    output_shards: list[str]
    experts_mate_path: Path | None = None
    engram_ngq2_path: Path | None = None

    @property
    def compression_ratio(self) -> float:
        denom = max(1, self.quantized_bytes + self.experts_mate_bytes + self.engram_ngq2_bytes)
        return self.original_bytes / denom


def _is_companion_scale_key(key: str) -> bool:
    return any(key.endswith(suf) for suf in _SCALE_COMPANION_SUFFIXES)


def _discover_source_shards(
    repo_or_dir: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
    shard_fetcher: Callable[[str], Path] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, object], Callable[[str], Path], bool]:
    """Return (ordered_shard_names, weight_map, config, fetch_shard_fn, is_remote)."""
    p = Path(repo_or_dir)
    if p.exists():
        if p.is_file() and p.suffix == ".safetensors":
            shard_name = p.name
            with safe_open(str(p), framework="pt", device="cpu") as f:
                wmap = {k: shard_name for k in f.keys()}
            cfg = _load_config_json(p.parent)
            return [shard_name], wmap, cfg, (lambda _s: p), False

        if p.is_file() and p.name.endswith(".index.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            wmap = dict(data.get("weight_map", {}))
            ordered = list(dict.fromkeys(wmap.values()))
            cfg = _load_config_json(p.parent)
            root = p.parent
            return ordered, wmap, cfg, (shard_fetcher or (lambda s: root / s)), False

        if p.is_dir():
            cfg = _load_config_json(p)
            idx_file = p / "model.safetensors.index.json"
            if not idx_file.is_file():
                cands = sorted(p.glob("*.safetensors.index.json"))
                idx_file = cands[0] if cands else None
            if idx_file is not None and idx_file.is_file():
                data = json.loads(idx_file.read_text(encoding="utf-8"))
                wmap = dict(data.get("weight_map", {}))
                ordered = list(dict.fromkeys(wmap.values()))
                return ordered, wmap, cfg, (shard_fetcher or (lambda s: p / s)), False

            single = p / "model.safetensors"
            if single.is_file():
                with safe_open(str(single), framework="pt", device="cpu") as f:
                    wmap = {k: single.name for k in f.keys()}
                return [single.name], wmap, cfg, (shard_fetcher or (lambda s: p / s)), False

            shards = sorted(p.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"no .safetensors files found in {p}")
            wmap = {}
            ordered = []
            for sp in shards:
                ordered.append(sp.name)
                with safe_open(str(sp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        wmap[k] = sp.name
            return ordered, wmap, cfg, (shard_fetcher or (lambda s: p / s)), False

    if shard_fetcher is not None:
        idx_path = shard_fetcher("model.safetensors.index.json")
        data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        wmap = dict(data.get("weight_map", {}))
        ordered = list(dict.fromkeys(wmap.values()))
        cfg: dict[str, object] = {}
        try:
            cfg_path = shard_fetcher("config.json")
            if Path(cfg_path).is_file():
                cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        return ordered, wmap, cfg, shard_fetcher, True

    from huggingface_hub import hf_hub_download

    repo_id = str(repo_or_dir)
    dl_kwargs: dict[str, Any] = {}
    if revision is not None:
        dl_kwargs["revision"] = revision
    if token is not None:
        dl_kwargs["token"] = token
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)

    cfg = {}
    try:
        cfg_local = hf_hub_download(repo_id=repo_id, filename="config.json", **dl_kwargs)
        cfg = json.loads(Path(cfg_local).read_text(encoding="utf-8"))
    except Exception:
        cfg = {}

    try:
        idx_local = hf_hub_download(
            repo_id=repo_id, filename="model.safetensors.index.json", **dl_kwargs
        )
        data = json.loads(Path(idx_local).read_text(encoding="utf-8"))
        wmap = dict(data.get("weight_map", {}))
        ordered = list(dict.fromkeys(wmap.values()))

        def _fetch_remote(filename: str) -> Path:
            return Path(hf_hub_download(repo_id=repo_id, filename=filename, **dl_kwargs))

        return ordered, wmap, cfg, _fetch_remote, True
    except Exception:
        single_local = Path(
            hf_hub_download(repo_id=repo_id, filename="model.safetensors", **dl_kwargs)
        )
        with safe_open(str(single_local), framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
        return ["model.safetensors"], wmap, cfg, (lambda _s: single_local), True


def _evict_shard_file(shard_path: Path, *, is_remote: bool) -> bool:
    """Delete a processed source shard (and HF cache blob target when symlinked)."""
    deleted = False
    try:
        if shard_path.is_symlink():
            target = shard_path.resolve()
            shard_path.unlink(missing_ok=True)
            deleted = True
            if is_remote or "blobs" in target.parts:
                target.unlink(missing_ok=True)
        elif shard_path.is_file():
            shard_path.unlink(missing_ok=True)
            deleted = True
    except OSError:
        pass
    return deleted


def _resolve_quant_device(quant_device: str | torch.device | None) -> torch.device:
    if quant_device is None:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(quant_device)


def _quantized_matrix_to_cpu(qm: QuantizedMatrix) -> QuantizedMatrix:
    if (
        qm.packed.device.type == "cpu"
        and qm.tile_scales.device.type == "cpu"
        and qm.lut_f32.device.type == "cpu"
        and qm.lut_i8.device.type == "cpu"
        and qm.lut_e2m5.device.type == "cpu"
        and qm.signs_in.device.type == "cpu"
    ):
        return qm
    return QuantizedMatrix(
        out_features=qm.out_features,
        in_features=qm.in_features,
        padded_in=qm.padded_in,
        bits=qm.bits,
        trellis_depth=qm.trellis_depth,
        a0=qm.a0,
        a1=qm.a1,
        i8_scale=qm.i8_scale,
        packed=qm.packed.detach().cpu(),
        tile_scales=qm.tile_scales.detach().cpu(),
        lut_f32=qm.lut_f32.detach().cpu(),
        lut_i8=qm.lut_i8.detach().cpu(),
        lut_e2m5=qm.lut_e2m5.detach().cpu(),
        signs_in=qm.signs_in.detach().cpu(),
        role=qm.role,
        codec=qm.codec,
        subspace_dim=qm.subspace_dim,
    )


def _quantize_2d_on_device(
    mat: torch.Tensor,
    *,
    bits: int,
    trellis_depth: int,
    mode: str,
    seed: int,
    role: str,
    qdev: torch.device,
    hessian: torch.Tensor | None = None,
) -> QuantizedMatrix:
    if qdev.type == "cuda":
        numel = int(mat.numel())
        if mat.device == qdev:
            w_in = mat if mat.dtype in (torch.float32, torch.bfloat16) else mat.to(torch.float32)
        elif numel * 4 <= _MAX_GPU_QUANT_FP32_BYTES:
            w_in = mat.to(device=qdev, dtype=torch.float32)
        elif numel * 2 <= _MAX_GPU_QUANT_BF16_BYTES and mat.is_floating_point():
            w_in = mat.to(device=qdev, dtype=torch.bfloat16)
        else:
            w_in = mat.detach().to(device="cpu")
        h_in = hessian.to(device=w_in.device, dtype=torch.float32) if hessian is not None else None
        with torch.cuda.device(qdev):
            qm = quantize_matrix(
                w_in,
                bits=bits,
                trellis_depth=trellis_depth,
                mode=mode,
                hessian=h_in,
                seed=seed,
                role=role,
            )
        if w_in is not mat:
            del w_in
        if h_in is not None:
            del h_in
        return _quantized_matrix_to_cpu(qm)

    w_in = mat.detach().to(device="cpu", dtype=torch.float32)
    h_in = hessian.detach().to(device="cpu", dtype=torch.float32) if hessian is not None else None
    qm = quantize_matrix(
        w_in,
        bits=bits,
        trellis_depth=trellis_depth,
        mode=mode,
        hessian=h_in,
        seed=seed,
        role=role,
    )
    return _quantized_matrix_to_cpu(qm)


def _quantize_int8_rowwise(
    tensor: torch.Tensor,
    *,
    qdev: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    use_gpu = (
        qdev is not None
        and qdev.type == "cuda"
        and int(tensor.numel()) * 4 <= _MAX_GPU_DEQUANT_BYTES
    )
    work_dev = qdev if use_gpu else torch.device("cpu")
    w_f32 = tensor.detach().to(device=work_dev, dtype=torch.float32)
    amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
    scales = amax / 127.0
    qw = torch.clamp(torch.round(w_f32 / scales.unsqueeze(1)), -127, 127).to(torch.int8)
    qw_cpu = qw.cpu()
    sc_cpu = scales.cpu()
    del w_f32, amax, scales, qw
    return qw_cpu, sc_cpu, int(qw_cpu.numel() + sc_cpu.numel() * 4)


def stream_quantize_hf_repo(
    repo_or_dir: str | Path,
    output_dir: str | Path,
    *,
    profile: str | QuantProfile = "mixed_234_moe",
    delete_shard_after_quant: bool = False,
    emit_experts_mate: bool = False,
    emit_engram_ngq2: bool = True,
    sensitivity_ranks: Mapping[str, float] | None = None,
    mode: str = "mse",
    seed: int = 0,
    trellis_depth: int | None = None,
    drop_mtp: bool = False,
    quant_device: str | torch.device | None = None,
    skip_vision: bool = False,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
    shard_fetcher: Callable[[str], Path] | None = None,
) -> StreamQuantReport:
    """Convert a sharded HF/NVFP4/MXFP8 repository one shard at a time into a .mate directory.

    Opens or downloads a single shard at a time, quantizes each tensor immediately
    (CPTC trellis for projections, 2.10-bpp NGQ2 slab for PLE/Engram tables, and
    4 KiB-aligned contiguous experts.mate records when emit_experts_mate=True),
    flushes output shard files incrementally, optionally deletes the processed
    source shard, and invokes gc.collect() between shards.
    """
    prof = get_quant_profile(profile)
    eff_depth = int(trellis_depth) if trellis_depth is not None else int(prof.trellis_depth)
    qdev = _resolve_quant_device(quant_device)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ordered_shards, weight_map, config, fetch_shard, is_remote = _discover_source_shards(
        repo_or_dir,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        shard_fetcher=shard_fetcher,
    )

    if config:
        (out_root / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif Path(repo_or_dir).is_dir() and (Path(repo_or_dir) / "config.json").is_file():
        shutil.copy2(Path(repo_or_dir) / "config.json", out_root / "config.json")

    all_keys = list(weight_map.keys())
    all_key_set = set(all_keys)

    routed_keys: list[str] = []
    max_layer_idx = -1
    for k in all_keys:
        if _is_companion_scale_key(k):
            continue
        if skip_vision and is_vision_tensor(k):
            continue
        l_idx = _extract_layer_index(k)
        if l_idx is not None and l_idx > max_layer_idx:
            max_layer_idx = l_idx
        if classify_module_role(k) == "routed_expert":
            routed_keys.append(k)
    total_layers = (max_layer_idx + 1) if max_layer_idx >= 0 else None

    routed_bits_map = assign_routed_expert_bits(
        routed_keys,
        prof,
        sensitivity_ranks=sensitivity_ranks,
        total_layers=total_layers,
    )

    fp8_block_size = (128, 128)
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict):
        wbs = qcfg.get("weight_block_size")
        if isinstance(wbs, (list, tuple)) and len(wbs) == 2:
            fp8_block_size = (int(wbs[0]), int(wbs[1]))

    shard_to_keys: dict[str, list[str]] = {s: [] for s in ordered_shards}
    for k, sname in weight_map.items():
        shard_to_keys.setdefault(sname, []).append(k)

    experts_writer: ExpertsMateWriter | None = (
        ExpertsMateWriter(out_root / "experts.mate") if emit_experts_mate else None
    )
    ngq2_writer: NGQ2SlabWriter | None = None

    # Small staging table for partial MoE experts whose gate/up/down span shard boundaries.
    pending_experts: dict[tuple[int, int], dict[str, QuantizedMatrix]] = {}
    # Small staging cache for companion scale tensors that precede their weight shard.
    deferred_scales: dict[str, torch.Tensor] = {}
    shared_scale_keys: set[str] = set()

    out_weight_map: dict[str, str] = {}
    quantized_layers_meta: dict[str, dict[str, object]] = {}
    output_shards: list[str] = []
    by_role: dict[str, int] = {}
    bit_histogram: dict[int, int] = {}

    shards_processed = 0
    shards_deleted = 0
    layers_quantized = 0
    experts_written = 0
    engram_tables_written = 0
    original_bytes = 0
    quantized_bytes = 0
    global_tensor_idx = 0

    def _flush_expert_if_ready(l_idx: int, e_idx: int, force: bool = False) -> None:
        nonlocal experts_written
        if experts_writer is None:
            return
        bucket = pending_experts.get((l_idx, e_idx))
        if not bucket:
            return
        ready = (
            ("gate_proj" in bucket and "up_proj" in bucket and "down_proj" in bucket)
            or ("gate_up_proj" in bucket and "down_proj" in bucket)
            or force
        )
        if not ready:
            return
        bucket = pending_experts.pop((l_idx, e_idx))
        fused = "gate_up_proj" in bucket and "gate_proj" not in bucket
        experts_writer.write_expert(
            l_idx,
            e_idx,
            gate_qm=bucket.get("gate_up_proj") if fused else bucket.get("gate_proj"),
            up_qm=None if fused else bucket.get("up_proj"),
            down_qm=bucket.get("down_proj"),
            fused_gate_up=fused,
        )
        experts_written += 1

    total_shards = len(ordered_shards)
    for shard_idx, shard_name in enumerate(ordered_shards):
        shard_path = fetch_shard(shard_name)
        shard_keys = shard_to_keys.get(shard_name, [])

        shard_qms: dict[str, QuantizedMatrix] = {}
        shard_extra: dict[str, torch.Tensor] = {}
        shard_moe_3d_shapes: dict[str, list[int]] = {}
        out_shard_name = f"mate-{shard_idx + 1:05d}-of-{total_shards:05d}.safetensors"

        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            available_in_shard = set(sf.keys())
            if not shard_keys:
                shard_keys = list(sf.keys())

            # Stash companion scale tensors whose parent weight lives in a later shard.
            for k in shard_keys:
                if skip_vision and is_vision_tensor(k):
                    continue
                if _is_companion_scale_key(k):
                    base_w = _parent_weight_key_for_scale(k)
                    if base_w is not None:
                        if base_w not in available_in_shard and base_w in all_key_set:
                            deferred_scales[k] = sf.get_tensor(k)
                        elif base_w not in all_key_set and base_w.endswith(".weight"):
                            shard_pref = base_w[: -len(".weight")] + ".shard_"
                            if any(ak.startswith(shard_pref) for ak in all_key_set):
                                deferred_scales[k] = sf.get_tensor(k)
                                shared_scale_keys.add(k)

            consumed_scales: set[str] = set()

            for key in shard_keys:
                if _is_companion_scale_key(key):
                    continue
                if skip_vision and is_vision_tensor(key):
                    continue
                if drop_mtp and _is_mtp_tensor(key):
                    continue

                global_tensor_idx += 1
                raw_t = sf.get_tensor(key)

                ws_key, ws2_key, wsinv_key = _find_companion_scales(
                    key, all_key_set, available_in_shard, deferred_scales
                )
                outer_denom_key, amax_key = _find_modelopt_outer_scales(
                    key, all_key_set, available_in_shard, deferred_scales
                )
                ws_t = _load_scale_tensor(
                    ws_key, sf, available_in_shard, deferred_scales, weight_map, fetch_shard
                )
                ws2_t = _load_scale_tensor(
                    ws2_key, sf, available_in_shard, deferred_scales, weight_map, fetch_shard
                )
                wsinv_t = _load_scale_tensor(
                    wsinv_key, sf, available_in_shard, deferred_scales, weight_map, fetch_shard
                )
                outer_denom_t = _load_scale_tensor(
                    outer_denom_key, sf, available_in_shard, deferred_scales, weight_map, fetch_shard
                )
                amax_t = _load_scale_tensor(
                    amax_key, sf, available_in_shard, deferred_scales, weight_map, fetch_shard
                )
                for sk in (ws_key, ws2_key, wsinv_key, outer_denom_key, amax_key):
                    if sk is not None:
                        consumed_scales.add(sk)

                is_native_quant = ws_t is not None or wsinv_t is not None

                # Native NVFP4/MXFP8 pass-through for Blackwell high-VRAM profiles.
                if prof.preserve_native_fp4_fp8 and is_native_quant:
                    shard_extra[key] = raw_t
                    out_weight_map[key] = out_shard_name
                    nbytes_native = raw_t.numel() * raw_t.element_size()
                    for sk_name, sk_t in (
                        (ws_key, ws_t),
                        (ws2_key, ws2_t),
                        (wsinv_key, wsinv_t),
                        (outer_denom_key, outer_denom_t),
                        (amax_key, amax_t),
                    ):
                        if sk_t is not None and sk_name is not None:
                            shard_extra[sk_name] = sk_t
                            out_weight_map[sk_name] = out_shard_name
                            nbytes_native += sk_t.numel() * sk_t.element_size()
                    quantized_bytes += nbytes_native
                    original_bytes += nbytes_native * 2
                    del raw_t, ws_t, ws2_t, wsinv_t, outer_denom_t, amax_t
                    continue

                is_ple_key = emit_engram_ngq2 and is_ple_or_engram_tensor(key)

                # Per-expert streaming path for 3D routed stacks when writing experts.mate.
                if emit_experts_mate and raw_t.ndim == 3 and not is_ple_key:
                    layer_idx = _extract_layer_index(key)
                    proj_kind = _extract_expert_proj_kind(key)
                    if layer_idx is not None and proj_kind is not None:
                        n_exp = int(raw_t.shape[0])
                        w0, _ = dequantize_stream_tensor(
                            raw_t[0],
                            weight_scale=_slice_scale_for_expert(ws_t, 0, n_exp),
                            weight_scale_2=_slice_scale_for_expert(ws2_t, 0, n_exp),
                            weight_scale_inv=_slice_scale_for_expert(wsinv_t, 0, n_exp),
                            outer_scale_denom=_slice_scale_for_expert(outer_denom_t, 0, n_exp),
                            weight_amax=_slice_scale_for_expert(amax_t, 0, n_exp),
                            fp8_block_size=fp8_block_size,
                            device=qdev,
                        )
                        if w0.ndim == 2 and min(int(w0.shape[0]), int(w0.shape[1])) >= 64:
                            exp_keys = [
                                f"layers.{layer_idx}.experts.{e}.{proj_kind}" for e in range(n_exp)
                            ]
                            e_bits_map = assign_routed_expert_bits(
                                exp_keys,
                                prof,
                                sensitivity_ranks=sensitivity_ranks,
                                total_layers=total_layers,
                            )
                            for e in range(n_exp):
                                if e == 0:
                                    w_e = w0
                                    w0 = None
                                else:
                                    w_e, _ = dequantize_stream_tensor(
                                        raw_t[e],
                                        weight_scale=_slice_scale_for_expert(ws_t, e, n_exp),
                                        weight_scale_2=_slice_scale_for_expert(ws2_t, e, n_exp),
                                        weight_scale_inv=_slice_scale_for_expert(wsinv_t, e, n_exp),
                                        outer_scale_denom=_slice_scale_for_expert(
                                            outer_denom_t, e, n_exp
                                        ),
                                        weight_amax=_slice_scale_for_expert(amax_t, e, n_exp),
                                        fp8_block_size=fp8_block_size,
                                        device=qdev,
                                    )
                                original_bytes += w_e.numel() * 2
                                ebits = e_bits_map[exp_keys[e]]
                                qm_e = _quantize_2d_on_device(
                                    w_e,
                                    bits=ebits,
                                    trellis_depth=eff_depth,
                                    mode=mode,
                                    seed=seed + global_tensor_idx + e,
                                    role="routed_expert",
                                    qdev=qdev,
                                )
                                del w_e
                                bit_histogram[ebits] = bit_histogram.get(ebits, 0) + 1
                                by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
                                layers_quantized += 1
                                pending_experts.setdefault((layer_idx, e), {})[proj_kind] = qm_e
                                _flush_expert_if_ready(layer_idx, e)
                            del raw_t, ws_t, ws2_t, wsinv_t, outer_denom_t, amax_t
                            continue
                        del w0

                if is_ple_key:
                    dequant_dev: torch.device | None = torch.device("cpu")
                elif is_native_quant or raw_t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    dequant_dev = qdev
                else:
                    dequant_dev = None

                tensor, _src_fmt = dequantize_stream_tensor(
                    raw_t,
                    weight_scale=ws_t,
                    weight_scale_2=ws2_t,
                    weight_scale_inv=wsinv_t,
                    outer_scale_denom=outer_denom_t,
                    weight_amax=amax_t,
                    fp8_block_size=fp8_block_size,
                    device=dequant_dev,
                )
                del raw_t, ws_t, ws2_t, wsinv_t, outer_denom_t, amax_t

                if (
                    emit_engram_ngq2
                    and tensor.is_floating_point()
                    and is_ple_or_engram_tensor(key, tuple(tensor.shape))
                ):
                    if ngq2_writer is None:
                        ngq2_writer = NGQ2SlabWriter(
                            out_root / "engram.ngq2",
                            trellis_depth=min(8, eff_depth),
                            encode_device=qdev,
                        )
                    original_bytes += tensor.numel() * 2
                    ngq2_writer.add_table(key, tensor)
                    engram_tables_written += 1
                    by_role["engram"] = by_role.get("engram", 0) + 1
                    del tensor
                    continue

                if (
                    tensor.ndim == 3
                    and tensor.is_floating_point()
                    and min(tensor.shape[1], tensor.shape[2]) >= 64
                ):
                    layer_idx = _extract_layer_index(key)
                    layer_name = key[:-7] if key.endswith(".weight") else key
                    n_exp, out_f, in_f = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
                    original_bytes += tensor.numel() * 2
                    proj_kind = _extract_expert_proj_kind(key)

                    if emit_experts_mate and layer_idx is not None and proj_kind is not None:
                        exp_keys = [f"layers.{layer_idx}.experts.{e}.{proj_kind}" for e in range(n_exp)]
                        e_bits_map = assign_routed_expert_bits(
                            exp_keys,
                            prof,
                            sensitivity_ranks=sensitivity_ranks,
                            total_layers=total_layers,
                        )
                        for e in range(n_exp):
                            ebits = e_bits_map[exp_keys[e]]
                            qm_e = _quantize_2d_on_device(
                                tensor[e],
                                bits=ebits,
                                trellis_depth=eff_depth,
                                mode=mode,
                                seed=seed + global_tensor_idx + e,
                                role="routed_expert",
                                qdev=qdev,
                            )
                            bit_histogram[ebits] = bit_histogram.get(ebits, 0) + 1
                            by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
                            layers_quantized += 1
                            pending_experts.setdefault((layer_idx, e), {})[proj_kind] = qm_e
                            _flush_expert_if_ready(layer_idx, e)
                    else:
                        bits = routed_bits_map.get(key, prof.bits_for_layer_expert(layer_idx))
                        qm = _quantize_2d_on_device(
                            tensor.reshape(n_exp * out_f, in_f),
                            bits=bits,
                            trellis_depth=eff_depth,
                            mode=mode,
                            seed=seed + global_tensor_idx,
                            role="routed_expert",
                            qdev=qdev,
                        )
                        shard_qms[layer_name] = qm
                        shard_moe_3d_shapes[layer_name] = [n_exp, out_f, in_f]
                        out_weight_map[layer_name] = out_shard_name
                        quantized_bytes += qm.compressed_bytes
                        layers_quantized += 1
                        by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
                        bit_histogram[bits] = bit_histogram.get(bits, 0) + 1
                        quantized_layers_meta[layer_name] = {
                            "shard": out_shard_name,
                            "bits": bits,
                            "role": "routed_expert",
                            "out_features": qm.out_features,
                            "in_features": qm.in_features,
                            "compressed_bytes": qm.compressed_bytes,
                        }
                    del tensor
                    continue

                if (
                    tensor.ndim != 2
                    or not tensor.is_floating_point()
                    or min(tensor.shape) < 64
                    or is_controller_or_norm_tensor(key)
                ):
                    if tensor.is_floating_point():
                        target_dt = (
                            torch.float32
                            if prof.controller_dtype == "float32"
                            else torch.bfloat16
                        )
                        saved_t = tensor.detach().to(device="cpu", dtype=target_dt)
                    else:
                        saved_t = tensor.detach().cpu()
                    shard_extra[key] = saved_t
                    out_weight_map[key] = out_shard_name
                    quantized_bytes += saved_t.numel() * saved_t.element_size()
                    original_bytes += tensor.numel() * 2
                    del tensor
                    continue

                role = classify_module_role(key)
                low_key = key.lower()
                is_lm_head = "lm_head" in low_key or low_key in ("output.weight", "output")
                is_embed = "embed_tokens" in low_key or "token_embd" in low_key or "wte" in low_key

                if is_lm_head or is_embed:
                    target_bits = prof.head_bits if is_lm_head else prof.embed_bits
                    layer_name = key[:-7] if key.endswith(".weight") else key
                    original_bytes += tensor.numel() * 2
                    if target_bits >= 16:
                        saved_t = (
                            tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                            if tensor.is_floating_point()
                            else tensor.detach().cpu()
                        )
                        shard_extra[key] = saved_t
                        out_weight_map[key] = out_shard_name
                        quantized_bytes += saved_t.numel() * saved_t.element_size()
                    elif target_bits == 8:
                        qw, sc, q_b = _quantize_int8_rowwise(tensor, qdev=qdev)
                        shard_extra[f"{layer_name}.int8_qweight"] = qw
                        shard_extra[f"{layer_name}.int8_scales"] = sc
                        out_weight_map[f"{layer_name}.int8_qweight"] = out_shard_name
                        out_weight_map[f"{layer_name}.int8_scales"] = out_shard_name
                        quantized_bytes += q_b
                        layers_quantized += 1
                        by_role["head"] = by_role.get("head", 0) + 1
                        bit_histogram[8] = bit_histogram.get(8, 0) + 1
                    else:
                        qm = _quantize_2d_on_device(
                            tensor,
                            bits=target_bits,
                            trellis_depth=eff_depth,
                            mode=mode,
                            seed=seed + global_tensor_idx,
                            role="head",
                            qdev=qdev,
                        )
                        shard_qms[layer_name] = qm
                        out_weight_map[layer_name] = out_shard_name
                        quantized_bytes += qm.compressed_bytes
                        layers_quantized += 1
                        by_role["head"] = by_role.get("head", 0) + 1
                        bit_histogram[target_bits] = bit_histogram.get(target_bits, 0) + 1
                        quantized_layers_meta[layer_name] = {
                            "shard": out_shard_name,
                            "bits": target_bits,
                            "role": "head",
                            "out_features": qm.out_features,
                            "in_features": qm.in_features,
                            "compressed_bytes": qm.compressed_bytes,
                        }
                    del tensor
                    continue

                if _is_preserved_head(key, role):
                    saved_t = (
                        tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                        if tensor.is_floating_point()
                        else tensor.detach().cpu()
                    )
                    shard_extra[key] = saved_t
                    out_weight_map[key] = out_shard_name
                    quantized_bytes += saved_t.numel() * saved_t.element_size()
                    original_bytes += tensor.numel() * 2
                    del tensor
                    continue

                layer_name = key[:-7] if key.endswith(".weight") else key
                original_bytes += tensor.numel() * 2

                if role == "routed_expert":
                    bits = routed_bits_map.get(
                        key, prof.bits_for_layer_expert(_extract_layer_index(key))
                    )
                elif role == "shared_expert":
                    bits = prof.shared_expert_bits
                else:
                    bits = prof.dense_bits

                if bits >= 16:
                    saved_t = (
                        tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                        if tensor.is_floating_point()
                        else tensor.detach().cpu()
                    )
                    shard_extra[key] = saved_t
                    out_weight_map[key] = out_shard_name
                    quantized_bytes += saved_t.numel() * saved_t.element_size()
                    del tensor
                    continue

                if bits == 8:
                    qw, sc, q_b = _quantize_int8_rowwise(tensor, qdev=qdev)
                    shard_extra[f"{layer_name}.int8_qweight"] = qw
                    shard_extra[f"{layer_name}.int8_scales"] = sc
                    out_weight_map[f"{layer_name}.int8_qweight"] = out_shard_name
                    out_weight_map[f"{layer_name}.int8_scales"] = out_shard_name
                    quantized_bytes += q_b
                    layers_quantized += 1
                    by_role[role] = by_role.get(role, 0) + 1
                    bit_histogram[8] = bit_histogram.get(8, 0) + 1
                    del tensor
                    continue

                qm = _quantize_2d_on_device(
                    tensor,
                    bits=bits,
                    trellis_depth=eff_depth,
                    mode=mode,
                    seed=seed + global_tensor_idx,
                    role=role,
                    qdev=qdev,
                )
                del tensor

                layers_quantized += 1
                by_role[role] = by_role.get(role, 0) + 1
                bit_histogram[bits] = bit_histogram.get(bits, 0) + 1

                l_idx = _extract_layer_index(key)
                e_idx = _extract_expert_index(key)
                proj_kind = _extract_expert_proj_kind(key)
                if (
                    emit_experts_mate
                    and role == "routed_expert"
                    and l_idx is not None
                    and e_idx is not None
                    and proj_kind is not None
                ):
                    pending_experts.setdefault((l_idx, e_idx), {})[proj_kind] = qm
                    _flush_expert_if_ready(l_idx, e_idx)
                else:
                    shard_qms[layer_name] = qm
                    out_weight_map[layer_name] = out_shard_name
                    quantized_bytes += qm.compressed_bytes
                    quantized_layers_meta[layer_name] = {
                        "shard": out_shard_name,
                        "bits": bits,
                        "role": role,
                        "out_features": qm.out_features,
                        "in_features": qm.in_features,
                        "compressed_bytes": qm.compressed_bytes,
                    }

            for sk in consumed_scales:
                if sk not in shared_scale_keys:
                    deferred_scales.pop(sk, None)

        if shard_qms or shard_extra:
            shard_meta: dict[str, object] = {
                "source_shard": shard_name,
                "profile": prof.name,
            }
            if shard_moe_3d_shapes:
                shard_meta["moe_3d_shapes"] = shard_moe_3d_shapes
            save_checkpoint(
                out_root / out_shard_name,
                shard_qms,
                extra_tensors=shard_extra,
                model_meta=shard_meta,
            )
            output_shards.append(out_shard_name)

        shard_qms.clear()
        shard_extra.clear()
        shards_processed += 1

        if delete_shard_after_quant:
            if _evict_shard_file(shard_path, is_remote=is_remote):
                shards_deleted += 1

        if (shards_processed % 16) == 0:
            gc.collect()
        if qdev.type == "cuda":
            try:
                free_b, total_b = torch.cuda.mem_get_info(qdev)
                if total_b > 0 and (float(free_b) / float(total_b)) < 0.15:
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Flush any partial routed experts remaining across shards.
    for l_idx, e_idx in sorted(list(pending_experts.keys())):
        _flush_expert_if_ready(l_idx, e_idx, force=True)

    experts_meta: dict[str, object] | None = None
    experts_mate_path: Path | None = None
    experts_mate_bytes = 0
    if experts_writer is not None:
        experts_idx = experts_writer.finalize()
        experts_mate_path = experts_writer.path
        experts_mate_bytes = int(experts_mate_path.stat().st_size) if experts_mate_path.is_file() else 0
        experts_meta = {
            "file": experts_mate_path.name,
            "alignment": experts_writer.alignment,
            "num_records": len(experts_writer.entries),
            "total_bytes": experts_mate_bytes,
            "records": experts_idx["records"],
        }

    engram_meta: dict[str, object] | None = None
    engram_ngq2_path: Path | None = None
    engram_ngq2_bytes = 0
    if ngq2_writer is not None:
        ngq2_idx = ngq2_writer.finalize()
        engram_ngq2_path = ngq2_writer.path
        engram_ngq2_bytes = int(engram_ngq2_path.stat().st_size) if engram_ngq2_path.is_file() else 0
        engram_meta = {
            "file": engram_ngq2_path.name,
            "alignment": ngq2_writer.alignment,
            "num_tables": len(ngq2_writer.entries),
            "total_bytes": engram_ngq2_bytes,
            "tables": ngq2_idx["tables"],
        }

    gc.collect()
    peak_rss = _current_peak_rss_bytes()

    arch_name = str(config.get("model_type") or prof.architecture)
    index_payload: dict[str, object] = {
        "format": "mate-stream-v1",
        "profile": prof.name,
        "architecture": arch_name,
        "output_shards": output_shards,
        "weight_map": out_weight_map,
        "quantized_layers": quantized_layers_meta,
        "experts_mate": experts_meta,
        "engram_ngq2": engram_meta,
        "stats": {
            "shards_processed": shards_processed,
            "shards_deleted": shards_deleted,
            "layers_quantized": layers_quantized,
            "experts_written": experts_written,
            "engram_tables_written": engram_tables_written,
            "original_bytes": original_bytes,
            "quantized_bytes": quantized_bytes,
            "experts_mate_bytes": experts_mate_bytes,
            "engram_ngq2_bytes": engram_ngq2_bytes,
            "by_role": by_role,
            "bit_histogram": {str(k): v for k, v in sorted(bit_histogram.items())},
            "peak_rss_bytes": peak_rss,
        },
    }
    index_path = out_root / "mate_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    return StreamQuantReport(
        output_dir=out_root,
        index_path=index_path,
        profile_name=prof.name,
        architecture=arch_name,
        shards_processed=shards_processed,
        shards_deleted=shards_deleted,
        layers_quantized=layers_quantized,
        experts_written=experts_written,
        engram_tables_written=engram_tables_written,
        original_bytes=original_bytes,
        quantized_bytes=quantized_bytes,
        experts_mate_bytes=experts_mate_bytes,
        engram_ngq2_bytes=engram_ngq2_bytes,
        by_role=by_role,
        bit_histogram=dict(sorted(bit_histogram.items())),
        peak_rss_bytes=peak_rss,
        output_shards=output_shards,
        experts_mate_path=experts_mate_path,
        engram_ngq2_path=engram_ngq2_path,
    )


def _parent_weight_key_for_scale(scale_key: str) -> str | None:
    if scale_key.endswith(".weight_scale_2"):
        return scale_key[: -len(".weight_scale_2")] + ".weight"
    if scale_key.endswith(".weight_scale_inv"):
        return scale_key[: -len(".weight_scale_inv")] + ".weight"
    if scale_key.endswith(".weight_scale"):
        return scale_key[: -len(".weight_scale")] + ".weight"
    if scale_key.endswith("_weight_scale_2"):
        return scale_key[: -len("_scale_2")]
    if scale_key.endswith("_weight_scale"):
        return scale_key[: -len("_scale")]
    if scale_key.endswith("_outer_scale_denominator"):
        return scale_key[: -len("_outer_scale_denominator")]
    if scale_key.endswith(".outer_scale_denominator"):
        return scale_key[: -len(".outer_scale_denominator")] + ".weight"
    if scale_key.endswith("_amax"):
        return scale_key[: -len("_amax")]
    if scale_key.endswith(".amax"):
        return scale_key[: -len(".amax")] + ".weight"
    if scale_key.endswith("_scale_inv"):
        return scale_key[: -len("_scale_inv")]
    if scale_key.endswith(".scales"):
        return scale_key[: -len(".scales")] + ".weight"
    if scale_key.endswith("_scales"):
        return scale_key[: -len("_scales")] + "_blocks"
    return None


def _find_companion_scales(
    key: str,
    all_keys: set[str],
    shard_keys: set[str],
    deferred: dict[str, torch.Tensor],
) -> tuple[str | None, str | None, str | None]:
    def _has(k: str) -> bool:
        return k in shard_keys or k in deferred or k in all_keys

    if key.endswith(".weight"):
        base = key[: -len(".weight")]
        ws_inv = f"{key}_scale_inv"
        if _has(ws_inv):
            return None, None, ws_inv
        ws = f"{base}.weight_scale"
        ws2 = f"{base}.weight_scale_2"
        if _has(ws):
            return ws, (ws2 if _has(ws2) else None), None
        if _SHARD_SUFFIX_RE.search(base):
            shared_base = _SHARD_SUFFIX_RE.sub("", base)
            shared_ws = f"{shared_base}.weight_scale"
            shared_ws2 = f"{shared_base}.weight_scale_2"
            if _has(shared_ws):
                return shared_ws, (shared_ws2 if _has(shared_ws2) else None), None
        sc = f"{base}.scales"
        if _has(sc) and not _has(f"{base}.biases"):
            return sc, None, None
    elif key.endswith("_blocks"):
        sc = key[: -len("_blocks")] + "_scales"
        if _has(sc):
            return sc, None, None
    elif key.endswith(".blocks"):
        sc = key[: -len(".blocks")] + ".scales"
        if _has(sc):
            return sc, None, None
    else:
        ws_inv = f"{key}_scale_inv"
        if _has(ws_inv):
            return None, None, ws_inv
        ws = f"{key}_scale"
        ws2 = f"{key}_scale_2"
        if _has(ws):
            return ws, (ws2 if _has(ws2) else None), None
    return None, None, None


def _find_modelopt_outer_scales(
    key: str,
    all_keys: set[str],
    shard_keys: set[str],
    deferred: dict[str, torch.Tensor],
) -> tuple[str | None, str | None]:
    def _has(k: str) -> bool:
        return k in shard_keys or k in deferred or k in all_keys

    outer_denom_key: str | None = None
    amax_key: str | None = None

    cands_denom = [f"{key}_outer_scale_denominator"]
    cands_amax = [f"{key}_amax"]
    if key.endswith(".weight"):
        base = key[: -len(".weight")]
        cands_denom.append(f"{base}.outer_scale_denominator")
        cands_amax.append(f"{base}.amax")

    for cand in cands_denom:
        if _has(cand):
            outer_denom_key = cand
            break
    for cand in cands_amax:
        if _has(cand):
            amax_key = cand
            break
    return outer_denom_key, amax_key


def _load_scale_tensor(
    scale_key: str | None,
    sf: Any,
    shard_keys: set[str],
    deferred: dict[str, torch.Tensor],
    weight_map: Mapping[str, str] | None = None,
    fetch_shard: Callable[[str], Path] | None = None,
) -> torch.Tensor | None:
    if scale_key is None:
        return None
    if scale_key in shard_keys:
        return sf.get_tensor(scale_key)
    if scale_key in deferred:
        return deferred[scale_key]
    if weight_map is not None and fetch_shard is not None and scale_key in weight_map:
        other_path = fetch_shard(weight_map[scale_key])
        if other_path.is_file():
            with safe_open(str(other_path), framework="pt", device="cpu") as other_sf:
                if scale_key in other_sf.keys():
                    return other_sf.get_tensor(scale_key)
    return None


_MOE_ROUTER_KEYWORDS: tuple[str, ...] = (
    ".mlp.gate.",
    ".block_sparse_moe.gate.",
    ".moe.gate.",
    ".router.",
    "shared_expert_gate",
    "e_score_correction_bias",
)


def _is_moe_router_or_gate_tensor(name: str) -> bool:
    """Return True for MoE router weights, shared expert gates, and routing correction biases."""
    low = name.lower()
    if low.endswith((".mlp.gate", ".block_sparse_moe.gate", ".moe.gate", ".router")):
        return True
    return any(tok in low for tok in _MOE_ROUTER_KEYWORDS)


class _ActivationStreamBuffer:
    """CPU-pinned or disk-memmapped (X_q, X_fp) activation buffer for layer-streaming LDLQ."""

    def __init__(
        self,
        initial_activations: torch.Tensor,
        *,
        mmap_dir: str | Path | None = None,
        pin_memory: bool = True,
    ) -> None:
        x2d = initial_activations.detach().to(device="cpu", dtype=torch.float32)
        if x2d.ndim == 3:
            x2d = x2d.reshape(-1, x2d.shape[-1])
        elif x2d.ndim != 2:
            raise ValueError(
                f"calibration_activations must have shape [N, D] or [B, S, D], got {tuple(x2d.shape)}"
            )
        x2d = x2d.contiguous()
        self.shape = (int(x2d.shape[0]), int(x2d.shape[1]))
        self._mmap_paths: list[Path] = []
        self._xq_mm: np.memmap | None = None
        self._xfp_mm: np.memmap | None = None

        if mmap_dir is not None:
            mroot = Path(mmap_dir)
            mroot.mkdir(parents=True, exist_ok=True)
            xq_path = mroot / "stream_ldlq_xq.f32"
            xfp_path = mroot / "stream_ldlq_xfp.f32"
            arr = x2d.numpy()
            self._xq_mm = np.memmap(xq_path, dtype=np.float32, mode="w+", shape=self.shape)
            self._xfp_mm = np.memmap(xfp_path, dtype=np.float32, mode="w+", shape=self.shape)
            self._xq_mm[:] = arr
            self._xfp_mm[:] = arr
            self._xq_mm.flush()
            self._xfp_mm.flush()
            self._mmap_paths = [xq_path, xfp_path]
            self._xq_cpu: torch.Tensor | None = None
            self._xfp_cpu: torch.Tensor | None = None
        else:
            use_pin = bool(pin_memory and torch.cuda.is_available())
            xq = x2d.clone()
            xfp = x2d.clone()
            if use_pin:
                try:
                    xq = xq.pin_memory()
                    xfp = xfp.pin_memory()
                except Exception:
                    pass
            self._xq_cpu = xq
            self._xfp_cpu = xfp

    def get_xq(self) -> torch.Tensor:
        if self._xq_mm is not None:
            return torch.from_numpy(np.array(self._xq_mm, dtype=np.float32, copy=True))
        assert self._xq_cpu is not None
        return self._xq_cpu

    def get_xfp(self) -> torch.Tensor:
        if self._xfp_mm is not None:
            return torch.from_numpy(np.array(self._xfp_mm, dtype=np.float32, copy=True))
        assert self._xfp_cpu is not None
        return self._xfp_cpu

    def set_xq(self, tensor: torch.Tensor) -> None:
        t = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(self.shape).contiguous()
        if self._xq_mm is not None:
            self._xq_mm[:] = t.numpy()
            self._xq_mm.flush()
        else:
            assert self._xq_cpu is not None
            self._xq_cpu.copy_(t)

    def set_xfp(self, tensor: torch.Tensor) -> None:
        t = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(self.shape).contiguous()
        if self._xfp_mm is not None:
            self._xfp_mm[:] = t.numpy()
            self._xfp_mm.flush()
        else:
            assert self._xfp_cpu is not None
            self._xfp_cpu.copy_(t)

    def close(self) -> None:
        if self._xq_mm is not None:
            self._xq_mm.flush()
            del self._xq_mm
            self._xq_mm = None
        if self._xfp_mm is not None:
            self._xfp_mm.flush()
            del self._xfp_mm
            self._xfp_mm = None
        for p in self._mmap_paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self._mmap_paths.clear()


@dataclass(slots=True)
class ExpertHessianBundle:
    """Routing-weighted per-expert Hessians blended with shared base Hessian H_all."""

    hessians: dict[int, torch.Tensor]
    h_all: torch.Tensor
    routed_counts: list[int]
    weight_sums: list[float]
    moe_affinity_eps: float


def compute_routing_weighted_expert_hessians(
    x: torch.Tensor,
    router_indices: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int,
    *,
    moe_affinity_eps: float = 0.01,
    damp: float = 1e-4,
) -> ExpertHessianBundle:
    """Compute well-conditioned routing-weighted MoE expert Hessians with an affinity prior.

    Implements ExLlamaV3's --moe_affinity_eps blend:
        H_e = eps * H_all + (1 - eps) * sum_{t in routed(e)} (w_{t,e} / Z_e) * x_t x_t^T
    where H_all = (1 / N) * X^T X. Cold or unrouted experts fall back to H_all plus
    diagonal damping so Cholesky/LDLQ never encounters a rank-deficient Hessian.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    eps = float(moe_affinity_eps)
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"moe_affinity_eps must be in [0.0, 1.0], got {moe_affinity_eps}")
    if damp < 0.0:
        raise ValueError(f"damp must be non-negative, got {damp}")

    xf = x.detach().to(dtype=torch.float32)
    if xf.ndim == 3:
        xf = xf.reshape(-1, xf.shape[-1])
    if xf.ndim != 2 or xf.shape[0] <= 0:
        raise ValueError(f"x must have shape [N, D] with N > 0, got {tuple(xf.shape)}")

    n_tokens, d_in = int(xf.shape[0]), int(xf.shape[1])
    idx = router_indices.detach().to(device=xf.device, dtype=torch.long).reshape(n_tokens, -1)
    wts = router_weights.detach().to(device=xf.device, dtype=torch.float32).reshape(n_tokens, -1)
    if idx.shape != wts.shape:
        raise ValueError(
            f"router_indices shape {tuple(idx.shape)} does not match router_weights shape {tuple(wts.shape)}"
        )

    h_all = (xf.T @ xf) / float(n_tokens)
    diag_eye = torch.eye(d_in, dtype=torch.float32, device=xf.device)

    hessians: dict[int, torch.Tensor] = {}
    routed_counts: list[int] = [0] * num_experts
    weight_sums: list[float] = [0.0] * num_experts

    for e in range(num_experts):
        mask = idx == e
        if bool(mask.any().item()):
            tok_weights = (wts * mask.to(torch.float32)).sum(dim=1)
            active = tok_weights > 0.0
            count = int(active.sum().item())
            z_e = float(tok_weights[active].sum().item())
            routed_counts[e] = count
            weight_sums[e] = z_e
            if count > 0 and z_e > 0.0:
                x_e = xf[active]
                w_e = tok_weights[active] / z_e
                h_routed = (x_e * w_e.unsqueeze(1)).T @ x_e
                h_e = eps * h_all + (1.0 - eps) * h_routed
            else:
                h_e = h_all.clone()
        else:
            h_e = h_all.clone()

        h_e = 0.5 * (h_e + h_e.T)
        if damp > 0.0:
            mean_diag = float(h_e.diagonal().mean().item())
            scale_d = damp * mean_diag if mean_diag > 1e-12 else damp
            h_e = h_e + scale_d * diag_eye
        hessians[e] = h_e

    return ExpertHessianBundle(
        hessians=hessians,
        h_all=h_all,
        routed_counts=routed_counts,
        weight_sums=weight_sums,
        moe_affinity_eps=eps,
    )


def align_moe_router_logits(
    router_weight: torch.Tensor,
    x_q: torch.Tensor,
    x_fp: torch.Tensor,
    *,
    router_bias: torch.Tensor | None = None,
    e_score_correction_bias: torch.Tensor | None = None,
    moe_q_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    moe_fp_out: torch.Tensor | None = None,
    steps: int = 40,
    lr: float = 1e-2,
    output_loss_weight: float = 0.0,
    temperature: float = 1.0,
    topk_structure_weight: float = 0.0,
    top_k: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Align quantized-input MoE router logits to FP teacher routing via EAQuant/GEMQ KL steps.

    Runs 30-50 lightweight Adam steps on a float32 copy of the small FP32 router matrix
    (and optional e_score_correction_bias) so upstream quantization drift does not cause
    tokens to switch experts. When `topk_structure_weight > 0.0`, adds a VSRAQ
    (arXiv:2606.05688) top-k routing-structure margin loss preserving the separation
    between the k-th selected expert logit and the (k+1)-th non-selected expert logit.
    Zero extra bytes and zero decode runtime overhead.
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if float(topk_structure_weight) < 0.0:
        raise ValueError(
            f"topk_structure_weight must be non-negative, got {topk_structure_weight}"
        )
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    orig_dtype = router_weight.dtype
    orig_device = router_weight.device

    xq = x_q.detach().to(device=orig_device, dtype=torch.float32)
    xfp = x_fp.detach().to(device=orig_device, dtype=torch.float32)
    if xq.ndim == 3:
        xq = xq.reshape(-1, xq.shape[-1])
    if xfp.ndim == 3:
        xfp = xfp.reshape(-1, xfp.shape[-1])

    w_fp = router_weight.detach().to(device=orig_device, dtype=torch.float32)
    bias_f32 = (
        router_bias.detach().to(device=orig_device, dtype=torch.float32)
        if router_bias is not None
        else None
    )
    corr_fp = (
        e_score_correction_bias.detach().to(device=orig_device, dtype=torch.float32)
        if e_score_correction_bias is not None
        else None
    )

    inv_t = 1.0 / float(temperature)
    k_int = int(top_k)
    n_experts = int(w_fp.shape[0])
    use_topk_structure = float(topk_structure_weight) > 0.0 and n_experts > k_int

    teacher_topk_idx: torch.Tensor | None = None
    teacher_margin: torch.Tensor | None = None
    non_topk_mask: torch.Tensor | None = None
    with torch.no_grad():
        teacher_logits = xfp @ w_fp.T
        if bias_f32 is not None:
            teacher_logits = teacher_logits + bias_f32
        if corr_fp is not None:
            teacher_logits = teacher_logits + corr_fp
        teacher_scaled = teacher_logits * inv_t
        teacher_log_p = torch.nn.functional.log_softmax(teacher_scaled, dim=-1)
        teacher_p = torch.exp(teacher_log_p)
        if use_topk_structure:
            t_top_vals, t_top_idx = torch.topk(
                teacher_scaled, k=k_int + 1, dim=-1, largest=True, sorted=True
            )
            teacher_topk_idx = t_top_idx[:, :k_int]
            teacher_margin = (t_top_vals[:, k_int - 1] - t_top_vals[:, k_int]).clamp(min=0.0)
            non_topk_mask = torch.ones_like(teacher_scaled, dtype=torch.bool)
            non_topk_mask.scatter_(-1, teacher_topk_idx, False)

    w_param = torch.nn.Parameter(w_fp.clone())
    trainable: list[torch.nn.Parameter] = [w_param]
    corr_param: torch.nn.Parameter | None = None
    if corr_fp is not None:
        corr_param = torch.nn.Parameter(corr_fp.clone())
        trainable.append(corr_param)

    def _compute_loss() -> tuple[torch.Tensor, float, float, float, float]:
        logits_q = xq @ w_param.T
        if bias_f32 is not None:
            logits_q = logits_q + bias_f32
        if corr_param is not None:
            logits_q = logits_q + corr_param
        logits_scaled = logits_q * inv_t
        log_q = torch.nn.functional.log_softmax(logits_scaled, dim=-1)
        kl = (teacher_p * (teacher_log_p - log_q)).sum(dim=-1).mean()
        loss = kl
        if moe_q_fn is not None and moe_fp_out is not None and output_loss_weight > 0.0:
            probs_q = torch.softmax(logits_scaled, dim=-1)
            out_q = moe_q_fn(xq, probs_q)
            out_ref = moe_fp_out.detach().to(device=orig_device, dtype=torch.float32).reshape_as(out_q)
            loss = loss + float(output_loss_weight) * torch.nn.functional.mse_loss(out_q, out_ref)

        margin_loss_val = 0.0
        mean_margin_val = 0.0
        exact_match_val = 0.0
        if (
            use_topk_structure
            and teacher_topk_idx is not None
            and teacher_margin is not None
            and non_topk_mask is not None
        ):
            q_topk_min = torch.gather(logits_scaled, dim=-1, index=teacher_topk_idx).amin(dim=-1)
            q_non_topk_max = logits_scaled.masked_fill(~non_topk_mask, float("-inf")).amax(dim=-1)
            q_margin = q_topk_min - q_non_topk_max
            margin_loss = torch.nn.functional.relu(teacher_margin - q_margin).pow(2).mean()
            loss = loss + float(topk_structure_weight) * margin_loss
            margin_loss_val = float(margin_loss.detach().item())
            mean_margin_val = float(q_margin.detach().mean().item())
            exact_match_val = float((q_margin.detach() > 0.0).to(torch.float32).mean().item())

        return loss, float(kl.detach().item()), margin_loss_val, mean_margin_val, exact_match_val

    with torch.no_grad():
        _, kl_start, mloss_start, margin_start, match_start = _compute_loss()

    if steps > 0:
        opt = torch.optim.Adam(trainable, lr=float(lr))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss, _, _, _, _ = _compute_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()

    with torch.no_grad():
        _, kl_end, mloss_end, margin_end, match_end = _compute_loss()

    kl_reduction_pct = ((kl_start - kl_end) / kl_start) * 100.0 if kl_start > 1e-12 else 0.0
    aligned_w = w_param.detach().to(device=orig_device, dtype=orig_dtype)
    aligned_corr = (
        corr_param.detach().to(device=orig_device, dtype=e_score_correction_bias.dtype)
        if corr_param is not None and e_score_correction_bias is not None
        else None
    )
    metrics: dict[str, float] = {
        "kl_start": float(kl_start),
        "kl_end": float(kl_end),
        "kl_reduction_pct": float(kl_reduction_pct),
        "steps": float(steps),
    }
    if use_topk_structure:
        metrics["topk_margin_loss_start"] = float(mloss_start)
        metrics["topk_margin_loss_end"] = float(mloss_end)
        metrics["topk_margin_start"] = float(margin_start)
        metrics["topk_margin_end"] = float(margin_end)
        metrics["topk_exact_match_start"] = float(match_start)
        metrics["topk_exact_match_end"] = float(match_end)
    return aligned_w, aligned_corr, metrics


def allocate_super_expert_bits(
    expert_importance: Mapping[tuple[int, int] | str, float],
    *,
    target_avg_bits: float = 2.5,
    super_expert_frac: float = 0.03,
    super_bits: int = 4,
    mid_bits: int = 3,
    base_bits: int = 2,
    boundary_layers: Sequence[int] = (),
    boundary_min_bits: int = 3,
) -> dict[tuple[int, int] | str, int]:
    """Assign mixed bitwidths to MoE experts, promoting super-experts and boundary layers.

    Ranks experts by descending importance (e.g. layer_kl * sum_t w_{t,e} * ||expert_e(x_t)||_2),
    promotes top super-experts to `super_bits`, protects `boundary_layers` at `boundary_min_bits`,
    and spends remaining budget upgrading the next highest-importance experts to `mid_bits`.
    """
    if not expert_importance:
        return {}
    if base_bits < 2 or mid_bits < base_bits or super_bits < mid_bits:
        raise ValueError(
            f"expected 2 <= base_bits <= mid_bits <= super_bits, got ({base_bits}, {mid_bits}, {super_bits})"
        )

    boundary_set = {int(l) for l in boundary_layers}
    keys = list(expert_importance.keys())
    n_exp = len(keys)
    bits_map: dict[tuple[int, int] | str, int] = {k: int(base_bits) for k in keys}

    def _layer_of(k: tuple[int, int] | str) -> int | None:
        if isinstance(k, tuple) and len(k) >= 1:
            return int(k[0])
        return _extract_layer_index(str(k))

    ranked = sorted(keys, key=lambda k: (-float(expert_importance[k]), str(k)))
    max_total_bits = int(math.floor(float(target_avg_bits) * n_exp + 1e-9))

    # 1. Promote top super-experts within budget.
    n_super = max(1, int(math.ceil(n_exp * max(0.0, float(super_expert_frac)))))
    used_bits = n_exp * int(base_bits)
    for k in ranked[:n_super]:
        delta = int(super_bits) - bits_map[k]
        if delta > 0 and used_bits + delta <= max_total_bits:
            bits_map[k] = int(super_bits)
            used_bits += delta

    # 2. Protect boundary-layer experts up to boundary_min_bits within budget.
    if boundary_set and boundary_min_bits > base_bits:
        for k in ranked:
            l_idx = _layer_of(k)
            if l_idx is not None and l_idx in boundary_set and bits_map[k] < int(boundary_min_bits):
                delta = int(boundary_min_bits) - bits_map[k]
                if used_bits + delta <= max_total_bits:
                    bits_map[k] = int(boundary_min_bits)
                    used_bits += delta

    # 3. Spend remaining budget promoting highest-importance remaining experts to mid_bits.
    for k in ranked:
        if bits_map[k] < int(mid_bits):
            delta = int(mid_bits) - bits_map[k]
            if used_bits + delta <= max_total_bits:
                bits_map[k] = int(mid_bits)
                used_bits += delta

    return bits_map


def _load_layer_tensors_from_shards(
    layer_keys: Sequence[str],
    all_key_set: set[str],
    weight_map: Mapping[str, str],
    fetch_shard: Callable[[str], Path],
    fp8_block_size: tuple[int, int],
    qdev: torch.device,
) -> dict[str, torch.Tensor]:
    """Load and dequantize only the tensors belonging to a single layer from source shards."""
    by_shard: dict[str, list[str]] = {}
    for k in layer_keys:
        if _is_companion_scale_key(k):
            continue
        sname = weight_map.get(k)
        if sname is not None:
            by_shard.setdefault(sname, []).append(k)

    loaded: dict[str, torch.Tensor] = {}
    for sname, keys_in_shard in by_shard.items():
        spath = fetch_shard(sname)
        with safe_open(str(spath), framework="pt", device="cpu") as sf:
            avail = set(sf.keys())
            for key in keys_in_shard:
                if key not in avail:
                    continue
                raw_t = sf.get_tensor(key)
                ws_k, ws2_k, wsinv_k = _find_companion_scales(key, all_key_set, avail, {})
                od_k, amax_k = _find_modelopt_outer_scales(key, all_key_set, avail, {})
                ws_t = _load_scale_tensor(ws_k, sf, avail, {}, weight_map, fetch_shard)
                ws2_t = _load_scale_tensor(ws2_k, sf, avail, {}, weight_map, fetch_shard)
                wsinv_t = _load_scale_tensor(wsinv_k, sf, avail, {}, weight_map, fetch_shard)
                od_t = _load_scale_tensor(od_k, sf, avail, {}, weight_map, fetch_shard)
                amax_t = _load_scale_tensor(amax_k, sf, avail, {}, weight_map, fetch_shard)
                is_native = ws_t is not None or wsinv_t is not None
                deq_dev = qdev if (is_native or raw_t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)) else None
                t, _ = dequantize_stream_tensor(
                    raw_t,
                    weight_scale=ws_t,
                    weight_scale_2=ws2_t,
                    weight_scale_inv=wsinv_t,
                    outer_scale_denom=od_t,
                    weight_amax=amax_t,
                    fp8_block_size=fp8_block_size,
                    device=deq_dev,
                )
                loaded[key] = t.detach().cpu()
                del raw_t, ws_t, ws2_t, wsinv_t, od_t, amax_t
    return loaded


def stream_quantize_hf_repo_ldlq(
    repo_or_dir: str | Path,
    output_dir: str | Path,
    calibration_activations: torch.Tensor | Sequence[torch.Tensor],
    *,
    profile: str | QuantProfile = "mixed_234_moe",
    layer_forward_fn: Callable[
        [int, dict[str, torch.Tensor], torch.Tensor],
        tuple[torch.Tensor, dict[str, Any] | None],
    ]
    | None = None,
    moe_affinity_eps: float = 0.01,
    moe_top_k: int = 2,
    expert_chunk_size: int = 8,
    align_router: bool = True,
    router_align_steps: int = 40,
    router_align_lr: float = 1e-2,
    super_expert_frac: float = 0.03,
    super_expert_bits: int = 4,
    mmap_dir: str | Path | None = None,
    pin_activations: bool = True,
    emit_experts_mate: bool = False,
    emit_engram_ngq2: bool = True,
    sensitivity_ranks: Mapping[str, float] | None = None,
    seed: int = 0,
    trellis_depth: int | None = None,
    drop_mtp: bool = False,
    quant_device: str | torch.device | None = None,
    skip_vision: bool = False,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
    shard_fetcher: Callable[[str], Path] | None = None,
) -> StreamQuantReport:
    """OOM-free layer-grouped streaming LDLQ quantizer for large MoE/dense HF repositories.

    Loads one decoder layer at a time across sharded safetensors, maintains (X_q, X_fp)
    calibration activations in CPU-pinned RAM or disk memmap, computes routing-weighted
    expert Hessians with an `moe_affinity_eps` prior so cold experts stay well-conditioned,
    quantizes routed experts in bounded chunks of `expert_chunk_size`, optionally runs
    EAQuant/GEMQ router logit alignment, and flushes each layer immediately to disk.
    """
    if expert_chunk_size <= 0:
        raise ValueError(f"expert_chunk_size must be positive, got {expert_chunk_size}")
    if moe_top_k <= 0:
        raise ValueError(f"moe_top_k must be positive, got {moe_top_k}")

    prof = get_quant_profile(profile)
    eff_depth = int(trellis_depth) if trellis_depth is not None else int(prof.trellis_depth)
    qdev = _resolve_quant_device(quant_device)

    if isinstance(calibration_activations, torch.Tensor):
        init_act = calibration_activations
    else:
        act_list = [t.detach().to(device="cpu", dtype=torch.float32) for t in calibration_activations]
        if not act_list:
            raise ValueError("calibration_activations must be non-empty")
        init_act = torch.cat(
            [t.reshape(-1, t.shape[-1]) for t in act_list], dim=0
        )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ordered_shards, weight_map, config, fetch_shard, _is_remote = _discover_source_shards(
        repo_or_dir,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        shard_fetcher=shard_fetcher,
    )

    if config:
        (out_root / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif Path(repo_or_dir).is_dir() and (Path(repo_or_dir) / "config.json").is_file():
        shutil.copy2(Path(repo_or_dir) / "config.json", out_root / "config.json")

    all_keys = list(weight_map.keys())
    all_key_set = set(all_keys)

    fp8_block_size = (128, 128)
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict):
        wbs = qcfg.get("weight_block_size")
        if isinstance(wbs, (list, tuple)) and len(wbs) == 2:
            fp8_block_size = (int(wbs[0]), int(wbs[1]))

    layer_keys_map: dict[int, list[str]] = {}
    global_keys: list[str] = []
    for k in all_keys:
        if _is_companion_scale_key(k):
            continue
        if skip_vision and is_vision_tensor(k):
            continue
        if drop_mtp and _is_mtp_tensor(k):
            continue
        l_idx = _extract_layer_index(k)
        if l_idx is not None:
            layer_keys_map.setdefault(l_idx, []).append(k)
        else:
            global_keys.append(k)

    sorted_layers = sorted(layer_keys_map.keys())
    total_layers = (sorted_layers[-1] + 1) if sorted_layers else None

    act_buf = _ActivationStreamBuffer(
        init_act, mmap_dir=mmap_dir, pin_memory=pin_activations
    )

    experts_writer: ExpertsMateWriter | None = (
        ExpertsMateWriter(out_root / "experts.mate") if emit_experts_mate else None
    )
    ngq2_writer: NGQ2SlabWriter | None = None

    out_weight_map: dict[str, str] = {}
    quantized_layers_meta: dict[str, dict[str, object]] = {}
    output_shards: list[str] = []
    by_role: dict[str, int] = {}
    bit_histogram: dict[int, int] = {}
    router_align_metrics: dict[str, dict[str, float]] = {}

    layers_quantized = 0
    experts_written = 0
    engram_tables_written = 0
    original_bytes = 0
    quantized_bytes = 0
    global_tensor_idx = 0

    try:
        for layer_idx in sorted_layers:
            lkeys = layer_keys_map[layer_idx]
            layer_tensors = _load_layer_tensors_from_shards(
                lkeys, all_key_set, weight_map, fetch_shard, fp8_block_size, qdev
            )
            xq = act_buf.get_xq()
            xfp = act_buf.get_xfp()

            n_tokens, d_act = int(xq.shape[0]), int(xq.shape[1])
            h_dense = (xq.T @ xq) / float(max(n_tokens, 1))
            h_dense = 0.5 * (h_dense + h_dense.T)
            mean_d = float(h_dense.diagonal().mean().item())
            h_dense = h_dense + (1e-4 * mean_d if mean_d > 1e-12 else 1e-4) * torch.eye(
                d_act, dtype=torch.float32
            )

            router_key: str | None = None
            corr_bias_key: str | None = None
            for k, t in layer_tensors.items():
                if _is_moe_router_or_gate_tensor(k):
                    low_k = k.lower()
                    if "e_score_correction_bias" in low_k:
                        corr_bias_key = k
                    elif t.ndim == 2 and t.shape[1] == d_act and "shared_expert_gate" not in low_k:
                        router_key = k

            # Optional caller-provided layer forward hook for exact sequential (X_q, X_fp) propagation.
            next_xq: torch.Tensor | None = None
            next_xfp: torch.Tensor | None = None
            routing_info: dict[str, Any] | None = None
            if layer_forward_fn is not None:
                next_xq, routing_info = layer_forward_fn(layer_idx, layer_tensors, xq)
                next_xfp, _ = layer_forward_fn(layer_idx, layer_tensors, xfp)

            expert_hessians: dict[int, torch.Tensor] = {}
            expert_importance: dict[tuple[int, int] | str, float] = {}
            routed_layer_keys = [
                k for k in lkeys if k in layer_tensors and classify_module_role(k) == "routed_expert"
            ]
            expert_ids_in_layer = sorted(
                {
                    e
                    for k in routed_layer_keys
                    if (e := _extract_expert_index(k)) is not None
                }
            )
            num_exp_in_layer = (
                int(layer_tensors[router_key].shape[0])
                if router_key is not None
                else (max(expert_ids_in_layer) + 1 if expert_ids_in_layer else 0)
            )

            if num_exp_in_layer > 0 and (router_key is not None or routing_info is not None):
                if (
                    routing_info is not None
                    and "router_indices" in routing_info
                    and "router_weights" in routing_info
                ):
                    r_idx = routing_info["router_indices"]
                    r_wts = routing_info["router_weights"]
                else:
                    assert router_key is not None
                    w_router = layer_tensors[router_key].to(dtype=torch.float32)
                    logits = xq @ w_router.T
                    if corr_bias_key is not None and corr_bias_key in layer_tensors:
                        logits = logits + layer_tensors[corr_bias_key].to(dtype=torch.float32)
                    k_eff = min(int(moe_top_k), int(w_router.shape[0]))
                    top_vals, r_idx = torch.topk(logits, k=k_eff, dim=-1)
                    r_wts = torch.softmax(top_vals, dim=-1)

                bundle = compute_routing_weighted_expert_hessians(
                    xq,
                    r_idx,
                    r_wts,
                    num_experts=num_exp_in_layer,
                    moe_affinity_eps=moe_affinity_eps,
                )
                expert_hessians = bundle.hessians
                for e_id in expert_ids_in_layer:
                    w_sum = bundle.weight_sums[e_id] if e_id < len(bundle.weight_sums) else 0.0
                    expert_importance[(layer_idx, e_id)] = float(w_sum) + 1e-6

            # Determine per-expert bitwidth (super-expert allocation or profile default).
            layer_expert_bits: dict[int, int] = {}
            if expert_importance and sensitivity_ranks is None:
                boundary = (0, total_layers - 1) if total_layers is not None and total_layers > 1 else (0,)
                target_e_bits = float(prof.bits_for_layer_expert(layer_idx)) + 0.25
                alloc = allocate_super_expert_bits(
                    expert_importance,
                    target_avg_bits=target_e_bits,
                    super_expert_frac=super_expert_frac,
                    super_bits=max(int(super_expert_bits), int(prof.routed_expert_bits)),
                    mid_bits=min(int(super_expert_bits), max(3, int(prof.routed_expert_bits))),
                    base_bits=max(2, int(prof.routed_expert_bits)),
                    boundary_layers=boundary,
                )
                for k_id, b_val in alloc.items():
                    if isinstance(k_id, tuple):
                        layer_expert_bits[int(k_id[1])] = int(b_val)
            elif routed_layer_keys:
                routed_bits_map = assign_routed_expert_bits(
                    routed_layer_keys,
                    prof,
                    sensitivity_ranks=sensitivity_ranks,
                    total_layers=total_layers,
                )
                for rk, b_val in routed_bits_map.items():
                    e_id = _extract_expert_index(rk)
                    if e_id is not None:
                        layer_expert_bits[e_id] = int(b_val)

            shard_qms: dict[str, QuantizedMatrix] = {}
            shard_extra: dict[str, torch.Tensor] = {}
            out_shard_name = f"mate-layer-{layer_idx:05d}.safetensors"

            # 1. Quantize dense / attention / shared-expert tensors and preserve routers/norms.
            routed_by_expert: dict[int, list[str]] = {}
            for key in lkeys:
                if key not in layer_tensors:
                    continue
                tensor = layer_tensors[key]
                role = classify_module_role(key)

                if role == "routed_expert":
                    e_id = _extract_expert_index(key)
                    if e_id is not None:
                        routed_by_expert.setdefault(e_id, []).append(key)
                        continue

                if (
                    tensor.ndim != 2
                    or not tensor.is_floating_point()
                    or min(tensor.shape) < 64
                    or is_controller_or_norm_tensor(key)
                    or _is_moe_router_or_gate_tensor(key)
                ):
                    target_dt = (
                        torch.float32
                        if (prof.controller_dtype == "float32" or _is_moe_router_or_gate_tensor(key))
                        else torch.bfloat16
                    )
                    saved_t = (
                        tensor.detach().to(device="cpu", dtype=target_dt)
                        if tensor.is_floating_point()
                        else tensor.detach().cpu()
                    )
                    shard_extra[key] = saved_t
                    out_weight_map[key] = out_shard_name
                    quantized_bytes += saved_t.numel() * saved_t.element_size()
                    original_bytes += tensor.numel() * 2
                    continue

                global_tensor_idx += 1
                layer_name = key[:-7] if key.endswith(".weight") else key
                original_bytes += tensor.numel() * 2
                bits = prof.shared_expert_bits if role == "shared_expert" else prof.dense_bits
                h_use = h_dense if int(tensor.shape[1]) == d_act else None
                q_mode = "ldlq" if h_use is not None else "mse"
                qm = _quantize_2d_on_device(
                    tensor,
                    bits=bits,
                    trellis_depth=eff_depth,
                    mode=q_mode,
                    seed=seed + global_tensor_idx,
                    role=role,
                    qdev=qdev,
                    hessian=h_use,
                )
                shard_qms[layer_name] = qm
                out_weight_map[layer_name] = out_shard_name
                quantized_bytes += qm.compressed_bytes
                layers_quantized += 1
                by_role[role] = by_role.get(role, 0) + 1
                bit_histogram[bits] = bit_histogram.get(bits, 0) + 1
                quantized_layers_meta[layer_name] = {
                    "shard": out_shard_name,
                    "bits": bits,
                    "role": role,
                    "out_features": qm.out_features,
                    "in_features": qm.in_features,
                    "compressed_bytes": qm.compressed_bytes,
                }

            # 2. Quantize routed experts in bounded chunks of `expert_chunk_size`.
            sorted_exp_ids = sorted(routed_by_expert.keys())
            for c0 in range(0, len(sorted_exp_ids), expert_chunk_size):
                chunk_ids = sorted_exp_ids[c0 : c0 + expert_chunk_size]
                for e_id in chunk_ids:
                    e_keys = routed_by_expert[e_id]
                    e_bits = layer_expert_bits.get(e_id, prof.bits_for_layer_expert(layer_idx))
                    h_exp = expert_hessians.get(e_id)
                    exp_bucket: dict[str, QuantizedMatrix] = {}
                    for key in e_keys:
                        tensor = layer_tensors[key]
                        if tensor.ndim != 2 or not tensor.is_floating_point() or min(tensor.shape) < 64:
                            saved_t = tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                            shard_extra[key] = saved_t
                            out_weight_map[key] = out_shard_name
                            quantized_bytes += saved_t.numel() * saved_t.element_size()
                            original_bytes += tensor.numel() * 2
                            continue
                        global_tensor_idx += 1
                        layer_name = key[:-7] if key.endswith(".weight") else key
                        original_bytes += tensor.numel() * 2
                        h_use = h_exp if (h_exp is not None and int(tensor.shape[1]) == int(h_exp.shape[0])) else None
                        q_mode = "ldlq" if h_use is not None else "mse"
                        qm = _quantize_2d_on_device(
                            tensor,
                            bits=e_bits,
                            trellis_depth=eff_depth,
                            mode=q_mode,
                            seed=seed + global_tensor_idx,
                            role="routed_expert",
                            qdev=qdev,
                            hessian=h_use,
                        )
                        layers_quantized += 1
                        by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
                        bit_histogram[e_bits] = bit_histogram.get(e_bits, 0) + 1
                        proj_kind = _extract_expert_proj_kind(key)
                        if emit_experts_mate and experts_writer is not None and proj_kind is not None:
                            exp_bucket[proj_kind] = qm
                        else:
                            shard_qms[layer_name] = qm
                            out_weight_map[layer_name] = out_shard_name
                            quantized_bytes += qm.compressed_bytes
                            quantized_layers_meta[layer_name] = {
                                "shard": out_shard_name,
                                "bits": e_bits,
                                "role": "routed_expert",
                                "out_features": qm.out_features,
                                "in_features": qm.in_features,
                                "compressed_bytes": qm.compressed_bytes,
                            }
                    if emit_experts_mate and experts_writer is not None and exp_bucket:
                        fused = "gate_up_proj" in exp_bucket and "gate_proj" not in exp_bucket
                        experts_writer.write_expert(
                            layer_idx,
                            e_id,
                            gate_qm=exp_bucket.get("gate_up_proj") if fused else exp_bucket.get("gate_proj"),
                            up_qm=None if fused else exp_bucket.get("up_proj"),
                            down_qm=exp_bucket.get("down_proj"),
                            fused_gate_up=fused,
                        )
                        experts_written += 1

            # 3. Optional EAQuant/GEMQ router logit alignment on the preserved FP32 router.
            if align_router and router_key is not None and router_key in shard_extra:
                corr_t = shard_extra.get(corr_bias_key) if corr_bias_key is not None else None
                aligned_w, aligned_corr, r_metrics = align_moe_router_logits(
                    shard_extra[router_key],
                    xq,
                    xfp,
                    e_score_correction_bias=corr_t,
                    steps=router_align_steps,
                    lr=router_align_lr,
                )
                shard_extra[router_key] = aligned_w.detach().cpu()
                if aligned_corr is not None and corr_bias_key is not None:
                    shard_extra[corr_bias_key] = aligned_corr.detach().cpu()
                router_align_metrics[f"layer_{layer_idx}"] = r_metrics

            if shard_qms or shard_extra:
                save_checkpoint(
                    out_root / out_shard_name,
                    shard_qms,
                    extra_tensors=shard_extra,
                    model_meta={
                        "layer_idx": layer_idx,
                        "profile": prof.name,
                        "mode": "ldlq",
                        "moe_affinity_eps": float(moe_affinity_eps),
                    },
                )
                output_shards.append(out_shard_name)

            if next_xq is not None:
                act_buf.set_xq(next_xq)
            if next_xfp is not None:
                act_buf.set_xfp(next_xfp)

            layer_tensors.clear()
            shard_qms.clear()
            shard_extra.clear()
            expert_hessians.clear()
            gc.collect()

        # Process non-layer global tensors (embeddings, final norm, lm_head, engram tables).
        if global_keys:
            global_tensors = _load_layer_tensors_from_shards(
                global_keys, all_key_set, weight_map, fetch_shard, fp8_block_size, qdev
            )
            g_qms: dict[str, QuantizedMatrix] = {}
            g_extra: dict[str, torch.Tensor] = {}
            g_shard = "mate-global.safetensors"
            for key in global_keys:
                if key not in global_tensors:
                    continue
                tensor = global_tensors[key]
                if (
                    emit_engram_ngq2
                    and tensor.is_floating_point()
                    and is_ple_or_engram_tensor(key, tuple(tensor.shape))
                ):
                    if ngq2_writer is None:
                        ngq2_writer = NGQ2SlabWriter(
                            out_root / "engram.ngq2",
                            trellis_depth=min(8, eff_depth),
                            encode_device=qdev,
                        )
                    original_bytes += tensor.numel() * 2
                    ngq2_writer.add_table(key, tensor)
                    engram_tables_written += 1
                    by_role["engram"] = by_role.get("engram", 0) + 1
                    continue

                saved_t = (
                    tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                    if tensor.is_floating_point()
                    else tensor.detach().cpu()
                )
                g_extra[key] = saved_t
                out_weight_map[key] = g_shard
                quantized_bytes += saved_t.numel() * saved_t.element_size()
                original_bytes += tensor.numel() * 2

            if g_qms or g_extra:
                save_checkpoint(
                    out_root / g_shard,
                    g_qms,
                    extra_tensors=g_extra,
                    model_meta={"profile": prof.name, "mode": "ldlq"},
                )
                output_shards.append(g_shard)
            global_tensors.clear()
    finally:
        act_buf.close()

    experts_meta: dict[str, object] | None = None
    experts_mate_path: Path | None = None
    experts_mate_bytes = 0
    if experts_writer is not None:
        experts_idx = experts_writer.finalize()
        experts_mate_path = experts_writer.path
        experts_mate_bytes = int(experts_mate_path.stat().st_size) if experts_mate_path.is_file() else 0
        experts_meta = {
            "file": experts_mate_path.name,
            "alignment": experts_writer.alignment,
            "num_records": len(experts_writer.entries),
            "total_bytes": experts_mate_bytes,
            "records": experts_idx["records"],
        }

    engram_meta: dict[str, object] | None = None
    engram_ngq2_path: Path | None = None
    engram_ngq2_bytes = 0
    if ngq2_writer is not None:
        ngq2_idx = ngq2_writer.finalize()
        engram_ngq2_path = ngq2_writer.path
        engram_ngq2_bytes = int(engram_ngq2_path.stat().st_size) if engram_ngq2_path.is_file() else 0
        engram_meta = {
            "file": engram_ngq2_path.name,
            "alignment": ngq2_writer.alignment,
            "num_tables": len(ngq2_writer.entries),
            "total_bytes": engram_ngq2_bytes,
            "tables": ngq2_idx["tables"],
        }

    gc.collect()
    peak_rss = _current_peak_rss_bytes()
    arch_name = str(config.get("model_type") or prof.architecture)
    index_payload: dict[str, object] = {
        "format": "mate-stream-ldlq-v1",
        "profile": prof.name,
        "architecture": arch_name,
        "output_shards": output_shards,
        "weight_map": out_weight_map,
        "quantized_layers": quantized_layers_meta,
        "experts_mate": experts_meta,
        "engram_ngq2": engram_meta,
        "router_alignment": router_align_metrics,
        "stats": {
            "shards_processed": len(ordered_shards),
            "shards_deleted": 0,
            "layers_quantized": layers_quantized,
            "experts_written": experts_written,
            "engram_tables_written": engram_tables_written,
            "original_bytes": original_bytes,
            "quantized_bytes": quantized_bytes,
            "experts_mate_bytes": experts_mate_bytes,
            "engram_ngq2_bytes": engram_ngq2_bytes,
            "moe_affinity_eps": float(moe_affinity_eps),
            "by_role": by_role,
            "bit_histogram": {str(k): v for k, v in sorted(bit_histogram.items())},
            "peak_rss_bytes": peak_rss,
        },
    }
    index_path = out_root / "mate_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    return StreamQuantReport(
        output_dir=out_root,
        index_path=index_path,
        profile_name=prof.name,
        architecture=arch_name,
        shards_processed=len(ordered_shards),
        shards_deleted=0,
        layers_quantized=layers_quantized,
        experts_written=experts_written,
        engram_tables_written=engram_tables_written,
        original_bytes=original_bytes,
        quantized_bytes=quantized_bytes,
        experts_mate_bytes=experts_mate_bytes,
        engram_ngq2_bytes=engram_ngq2_bytes,
        by_role=by_role,
        bit_histogram=dict(sorted(bit_histogram.items())),
        peak_rss_bytes=peak_rss,
        output_shards=output_shards,
        experts_mate_path=experts_mate_path,
        engram_ngq2_path=engram_ngq2_path,
    )
