"""Shared quantization role policy, skip lists, and module tree helpers."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

import torch.nn as nn

_POLICY_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)(?:\.|$)")
_GDN_MARKERS: tuple[str, ...] = (
    "linear_attn",
    "gdn",
    "deltanet",
    "gated_delta",
)
_GLOBAL_ATTN_PROJS: tuple[str, ...] = ("q_proj", "k_proj", "o_proj")
_LATENT_MOE_SHARED_MARKERS: tuple[str, ...] = (
    "latent_down",
    "latent_up",
    "shared_down",
    "shared_up",
)
_MINIMA_SEALED_NAMES: tuple[str, ...] = (
    "conv1d",
    "A_log",
    "dt_bias",
    "norm",
)
_GDN_RELAXABLE_GATE_NAMES: tuple[str, ...] = (
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
)


def is_latent_moe_shared_proj(name: str) -> bool:
    """Return True if name is a LatentMoE shared latent down/up projection."""
    low = name.lower()
    return any(marker in low for marker in _LATENT_MOE_SHARED_MARKERS)


@dataclass(slots=True)
class RoleQuantPolicy:
    """Bitwidth policy by architectural role (RotaryQuant / CPTC-TQIR defaults)."""

    dense_bits: int = 3
    routed_expert_bits: int = 2
    shared_expert_bits: int = 8  # per-channel INT8 for high-kurtosis shared experts
    trellis_depth: int = 12
    beam_width: int = 0
    compute_mode: str = "fp32"
    latent_shared_bits: int = 8  # LatentMoE shared down/up projection protection (8 or 16-bit)

    def bits_for_module(self, name: str) -> int:
        """Resolve target quantization bitwidth for a module name."""
        if is_latent_moe_shared_proj(name):
            return int(self.latent_shared_bits)
        role = classify_module_role(name)
        if role == "head":
            return 16
        if role == "shared_expert":
            return int(self.shared_expert_bits)
        if role == "routed_expert":
            return int(self.routed_expert_bits)
        return int(self.dense_bits)


def classify_module_role(name: str) -> str:
    low = name.lower()
    if "lm_head" in low or "embed" in low:
        return "head"
    if (
        "shared_expert" in low
        or "shared_mlp" in low
        or is_latent_moe_shared_proj(low)
    ):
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
    "in_proj_ba",
)


def minima_skip_names(
    target_bpw: float = 4.0,
    base_skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    gate_skip_bpw_threshold: float = 2.5,
) -> tuple[str, ...]:
    """Build Minima GDN skip list: seal conv1d/A_log/dt_bias/norm, relax in_proj_a/b/ba above 2.5 bpw."""
    relax_gates = float(target_bpw) > float(gate_skip_bpw_threshold)
    out: list[str] = []
    seen: set[str] = set()
    for name in base_skip_names:
        if relax_gates and name in _GDN_RELAXABLE_GATE_NAMES:
            continue
        if name not in seen:
            out.append(name)
            seen.add(name)
    if not relax_gates:
        for name in _GDN_RELAXABLE_GATE_NAMES:
            if name not in seen:
                out.append(name)
                seen.add(name)
    for name in _MINIMA_SEALED_NAMES:
        if name not in seen:
            out.append(name)
            seen.add(name)
    return tuple(out)


def _extract_policy_layer_index(name: str) -> int | None:
    match = _POLICY_LAYER_IDX_RE.search(name.lower())
    if match is None:
        return None
    return int(match.group(1))


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def is_gdn_out_proj(name: str) -> bool:
    """Return True if name is a Gated DeltaNet linear_attn.out_proj projection."""
    low = name.lower()
    leaf = low.rsplit(".", 1)[-1]
    if leaf == "ssm_out" or leaf.endswith("_ssm_out"):
        return True
    if not any(marker in low for marker in _GDN_MARKERS):
        return False
    return leaf == "out_proj" or leaf.endswith("_out_proj")


def is_gdn_qkvz_proj(name: str) -> bool:
    """Return True if name is a fused Gated DeltaNet in_proj_qkvz projection."""
    leaf = name.lower().rsplit(".", 1)[-1]
    return leaf == "in_proj_qkvz" or leaf.endswith("_in_proj_qkvz")


def is_gemma4_global_attn_layer(
    layer_idx: int | None,
    config: Any | None = None,
    *,
    layer_module: nn.Module | None = None,
    module_names: Iterable[str] | None = None,
) -> bool:
    """Return True if a transformer block is a Gemma-4 global-attention (k_eq_v) layer."""
    if layer_module is not None:
        attn = getattr(layer_module, "self_attn", layer_module)
        if bool(getattr(layer_module, "k_eq_v", False)) or bool(getattr(attn, "k_eq_v", False)):
            return True
        if (
            hasattr(attn, "k_proj")
            and hasattr(attn, "q_proj")
            and not hasattr(attn, "v_proj")
        ):
            return True

    if config is not None and layer_idx is not None:
        layer_types = _config_get(config, "layer_types", None)
        k_eq_v_cfg = bool(_config_get(config, "attention_k_eq_v", False))
        model_type = str(_config_get(config, "model_type", "") or "").lower()
        if (
            isinstance(layer_types, Sequence)
            and not isinstance(layer_types, (str, bytes))
            and 0 <= layer_idx < len(layer_types)
        ):
            cur_type = str(layer_types[layer_idx]).lower()
            if cur_type == "full_attention":
                has_sliding = any(
                    str(lt).lower() == "sliding_attention" for lt in layer_types
                )
                if has_sliding or k_eq_v_cfg or "gemma4" in model_type or "gemma_4" in model_type:
                    return True
        elif k_eq_v_cfg:
            pattern = _config_get(config, "sliding_window_pattern", None)
            if isinstance(pattern, int) and pattern > 0:
                if (layer_idx + 1) % pattern == 0:
                    return True
            else:
                return True

    if module_names is not None and layer_idx is not None:
        has_q = False
        has_k = False
        has_v = False
        for mod_name in module_names:
            if _extract_policy_layer_index(mod_name) != layer_idx:
                continue
            leaf = mod_name.lower().rsplit(".", 1)[-1]
            if leaf == "q_proj" or leaf.endswith("_q_proj"):
                has_q = True
            elif leaf == "k_proj" or leaf.endswith("_k_proj"):
                has_k = True
            elif leaf == "v_proj" or leaf.endswith("_v_proj"):
                has_v = True
        if has_q and has_k and not has_v:
            return True

    return False


def is_gemma4_global_attn_proj(
    name: str,
    config: Any | None = None,
    *,
    layer_module: nn.Module | None = None,
    module_names: Iterable[str] | None = None,
) -> bool:
    """Return True if name is a q/k/o projection inside a Gemma-4 global-attention layer."""
    low = name.lower()
    leaf = low.rsplit(".", 1)[-1]
    is_attn_proj = leaf in _GLOBAL_ATTN_PROJS or any(
        leaf.endswith(f"_{p}") for p in _GLOBAL_ATTN_PROJS
    )
    if not is_attn_proj:
        return False
    if "k_eq_v" in low:
        return True
    layer_idx = _extract_policy_layer_index(name)
    return is_gemma4_global_attn_layer(
        layer_idx,
        config=config,
        layer_module=layer_module,
        module_names=module_names,
    )


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)
