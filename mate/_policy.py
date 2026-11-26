"""Shared quantization role policy, skip lists, and module tree helpers."""
from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn


@dataclass(slots=True)
class RoleQuantPolicy:
    """Bitwidth policy by architectural role (RotaryQuant / CPTC-TQIR defaults)."""

    dense_bits: int = 3
    routed_expert_bits: int = 2
    shared_expert_bits: int = 8  # per-channel INT8 for high-kurtosis shared experts
    trellis_depth: int = 12
    beam_width: int = 0
    compute_mode: str = "fp32"


def classify_module_role(name: str) -> str:
    low = name.lower()
    if "lm_head" in low or "embed" in low:
        return "head"
    if "shared_expert" in low or "shared_mlp" in low:
        return "shared_expert"
    if "experts." in low or "block_sparse_moe.experts" in low or "routed" in low:
        return "routed_expert"
    return "dense"


DEFAULT_SKIP_NAMES: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "wte",
    "wpe",
    "vision_tower",
    "vision_model",
    "visual",
    "mmproj",
    "mm_projector",
    "multi_modal_projector",
    "audio_tower",
    "mtp",
    "drafter",
    "dspark",
    "nextn",
    "in_proj_a",
    "in_proj_b",
)


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)
