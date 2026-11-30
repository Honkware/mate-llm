"""Per-layer sensitivity mixed-precision bit allocation and multi-domain calibration."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import re
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._policy import (
    DEFAULT_SKIP_NAMES,
    RoleQuantPolicy,
    classify_module_role,
    is_gdn_out_proj,
    is_gdn_qkvz_proj,
    is_gemma4_global_attn_layer,
    is_gemma4_global_attn_proj,
    minima_skip_names,
)
from .quantize import (
    TILE_LEN,
    choose_subspace_dim,
    dequantize_matrix,
    pad_in_features,
    quantize_matrix,
)

CPTC_OVERHEAD_BPW = 0.13
CPTC_RD_RATIO_PER_BIT = 3.9
_BUDGET_TOLERANCE_BPW = 0.03
_MAX_KNAPSACK_CAP = 4096
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)(?:\.|$)")
_GEMMA4_GLOBAL_ATTN_BOOST = 2.5
_GDN_OUT_PROJ_MULTIPLIER = 3.5

_ROLE_MULTIPLIERS: dict[str, float] = {
    "head": 3.0,
    "shared_expert": 2.0,
    "dense": 1.0,
    "routed_expert": 0.20,
}

_GDN_GATE_PROJECTIONS: tuple[str, ...] = (
    "a_proj",
    "b_proj",
    "dt_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
)


@dataclass(slots=True)
class LayerSpec:
    """Quantization target descriptor for a single linear layer."""

    name: str
    out_features: int
    in_features: int
    role: str
    sensitivity: float
    bits: int = 2
    distortion_by_bit: dict[int, float] | None = None

    @property
    def num_params(self) -> int:
        return self.out_features * self.in_features


@dataclass(slots=True)
class SensitivityPlan:
    """Output of mixed-precision bit allocation across a model's layers."""

    bits_by_layer: dict[str, int]
    expected_bpw: float
    bit_histogram: dict[int, int]


@dataclass(slots=True)
class LMHeadBandPlan:
    """Probability-ranked band bitwidth plan for lm_head vocabulary rows."""

    vocab_size: int
    n_bands: int
    band_bits: list[int]
    row_bits: torch.Tensor
    sorted_vocab_indices: torch.Tensor
    band_ranges: list[tuple[int, int]]
    band_prob_mass: list[float]
    expected_bpw: float


@dataclass(slots=True)
class RowBlockBitPlan:
    """CTA-aligned 2-band row-block mixed-precision plan for a linear layer (AlignQuant)."""

    out_features: int
    cta_block_rows: int
    high_bits: int
    low_bits: int
    high_row_indices: torch.Tensor
    low_row_indices: torch.Tensor
    perm: torch.Tensor
    inv_perm: torch.Tensor
    expected_bpw: float
    block_scores: torch.Tensor | None = None



def estimate_layer_bytes(out_features: int, in_features: int, bits: int) -> int:
    """Compute exact CPTC-TQIR storage bytes (packed tiles, scales, 64B LUT, input signs)."""
    subspace_dim = choose_subspace_dim(in_features)
    padded_in = pad_in_features(in_features, subspace_dim=subspace_dim)
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_features + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    n_tiles = n_blocks * n_groups
    packed_bytes = n_tiles * ((TILE_LEN * bits) // 8)
    scale_bytes = n_tiles * 4
    lut_bytes = 64
    sign_bytes = padded_in
    return packed_bytes + scale_bytes + lut_bytes + sign_bytes


def _extract_layer_index(name: str) -> int | None:
    match = _LAYER_IDX_RE.search(name.lower())
    if match is None:
        return None
    return int(match.group(1))


def _projection_multiplier(name: str) -> float:
    low = name.lower()
    leaf = low.rsplit(".", 1)[-1]

    # Minima-GDN (arXiv:2609.04098): Gated DeltaNet decay/write gates pass through
    # smooth saturating nonlinearities and tolerate aggressive low-bit quantization.
    if leaf in _GDN_GATE_PROJECTIONS or any(
        leaf.endswith(f"_{g}") for g in _GDN_GATE_PROJECTIONS
    ):
        return 0.45
    if is_gdn_out_proj(name):
        return _GDN_OUT_PROJ_MULTIPLIER
    if is_gdn_qkvz_proj(name):
        return 1.80
    if leaf in ("down_proj", "w2", "fc2") or leaf.endswith("_down_proj") or ("mlp" in low and leaf == "c_proj"):
        return 1.65
    if leaf == "v_proj" or leaf.endswith("_v_proj"):
        return 1.60
    if leaf in ("o_proj", "out_proj", "c_proj") or leaf.endswith("_o_proj") or leaf.endswith("_out_proj"):
        return 1.50
    if leaf == "k_proj" or leaf.endswith("_k_proj"):
        return 1.15
    if leaf in ("q_proj", "qkv_proj", "c_attn") or leaf.endswith("_q_proj"):
        return 1.10
    if (
        leaf in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1")
        or leaf.endswith("_gate_proj")
        or leaf.endswith("_up_proj")
    ):
        return 0.75
    return 1.0


def _block_position_multiplier(
    layer_idx: int | None,
    total_layers: int | None,
    role: str,
) -> float:
    if layer_idx is None:
        return 1.0

    base = 1.0
    if layer_idx == 0:
        base = 2.3
    elif total_layers is not None and total_layers > 1 and layer_idx == total_layers - 1:
        base = 2.3
    elif total_layers is not None and total_layers >= 6 and (
        layer_idx == 1 or layer_idx == total_layers - 2
    ):
        base = 1.25

    # Keep routed experts strictly below dense blocks while preserving edge preference among experts.
    if role == "routed_expert" and base > 1.0:
        return 1.0 + 0.25 * (base - 1.0)
    return base


def score_layer_sensitivity(
    name: str,
    weight: torch.Tensor,
    role: str,
    hessian_diag: torch.Tensor | None = None,
    total_layers: int | None = None,
    *,
    model_config: Any | None = None,
    is_global_attn: bool = False,
    module_names: Iterable[str] | None = None,
    h_out_diag: torch.Tensor | None = None,
    h_out_trace: float | None = None,
) -> float:
    """Score per-layer quantization sensitivity using normalized Hessian alignment, outliers, and role.

    Uses parameter-count baseline (scale-invariant across RMSNorm blocks so layers with large
    raw activation magnitudes do not starve attention projections) modulated by normalized
    Hessian-weight channel alignment, optional KronQ output-gradient sensitivity (tr(H_G) * tr(H_X)
    via h_out_diag / h_out_trace), weight outlier crest factor, role, projection, block
    position, and Gemma-4 global-attention (k_eq_v) boost. Because the score scales linearly
    with parameter count, marginal distortion per byte (delta_score / delta_bytes) is size-invariant.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")

    w = weight.detach().to(dtype=torch.float32)
    col_norm_sq = (w * w).sum(dim=0)
    w_energy = float(col_norm_sq.sum().item())
    if w_energy <= 0.0:
        return 0.0

    # Scale-invariant baseline proportional to parameter count.
    base_energy = float(w.numel())

    hess_factor = 1.0
    if hessian_diag is not None:
        h = hessian_diag.detach().to(device=w.device, dtype=torch.float32)
        if h.ndim == 2 and h.shape[0] == h.shape[1]:
            h = h.diagonal()
        else:
            h = h.reshape(-1)
        if h.numel() != w.shape[1]:
            raise ValueError(
                f"hessian_diag length {h.numel()} does not match in_features {w.shape[1]}"
            )
        h_pos = h.clamp(min=0.0)
        h_mean = float(h_pos.mean().item())
        if h_mean <= 0.0:
            return 0.0
        h_norm = h_pos / h_mean
        col_mean = max(float(col_norm_sq.mean().item()), 1e-12)
        w_col_norm = col_norm_sq / col_mean
        # Mean product is 1.0 for independent channels and >1.0 when heavy weight columns
        # align with high-activation outlier input channels.
        align = float((h_norm * w_col_norm).mean().item())
        hess_factor = min(2.5, max(0.65, 0.55 + 0.45 * align))

    out_factor = 1.0
    if h_out_diag is not None:
        hg = h_out_diag.detach().to(device=w.device, dtype=torch.float32)
        if hg.ndim == 2 and hg.shape[0] == hg.shape[1]:
            hg = hg.diagonal()
        else:
            hg = hg.reshape(-1)
        if hg.numel() != w.shape[0]:
            raise ValueError(
                f"h_out_diag length {hg.numel()} does not match out_features {w.shape[0]}"
            )
        hg_pos = hg.clamp(min=0.0)
        hg_mean = float(hg_pos.mean().item())
        if hg_mean <= 0.0:
            return 0.0
        h_out_norm = hg_pos / hg_mean
        row_norm_sq = (w * w).sum(dim=1)
        row_mean = max(float(row_norm_sq.mean().item()), 1e-12)
        row_norm_sq_norm = row_norm_sq / row_mean
        # KronQ output-gradient alignment and trace modulation differentiate sibling
        # projections (q/k/v, gate/up) that share identical input Hessian H_X.
        out_align = float((h_out_norm * row_norm_sq_norm).mean().item())
        out_align_factor = min(2.5, max(0.65, 0.55 + 0.45 * out_align))
        trace_val = (
            float(h_out_trace)
            if h_out_trace is not None
            else float(hg_pos.sum().item())
        )
        if trace_val <= 0.0:
            return 0.0
        out_trace_mod = trace_val / float(w.shape[0])
        out_factor = out_align_factor * out_trace_mod
    elif h_out_trace is not None:
        if float(h_out_trace) <= 0.0:
            return 0.0
        out_factor = float(h_out_trace) / float(w.shape[0])

    rms = math.sqrt(w_energy / float(w.numel()))
    w_max = float(w.abs().max().item())
    crest = w_max / max(rms, 1e-12)
    outlier_factor = 1.0 + 0.15 * min(crest, 20.0)

    role_mult = _ROLE_MULTIPLIERS.get(role, 1.0)
    proj_mult = _projection_multiplier(name)
    layer_idx = _extract_layer_index(name)
    pos_mult = _block_position_multiplier(layer_idx, total_layers, role)

    global_attn_mult = 1.0
    if is_global_attn or is_gemma4_global_attn_proj(
        name, config=model_config, module_names=module_names
    ):
        global_attn_mult = _GEMMA4_GLOBAL_ATTN_BOOST

    return float(
        base_energy
        * hess_factor
        * out_factor
        * outlier_factor
        * role_mult
        * proj_mult
        * pos_mult
        * global_attn_mult
    )


def collect_layer_specs(
    model: nn.Module,
    hessian_diags: dict[str, torch.Tensor] | None = None,
    skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    *,
    h_out_diags: dict[str, torch.Tensor] | None = None,
) -> list[LayerSpec]:
    """Inspect quantizable nn.Linear layers in a model and score their sensitivity."""
    candidates: list[tuple[str, nn.Linear, str]] = []
    all_linear_names: list[str] = []
    parent_modules: dict[str, nn.Module] = {}
    max_layer_idx = -1

    for name, mod in model.named_modules():
        parent_modules[name] = mod
        if not isinstance(mod, nn.Linear):
            continue
        all_linear_names.append(name)
        if any(s in name for s in skip_names):
            continue
        role = classify_module_role(name)
        if role == "head":
            continue
        idx = _extract_layer_index(name)
        if idx is not None and idx > max_layer_idx:
            max_layer_idx = idx
        candidates.append((name, mod, role))

    model_config = getattr(model, "config", None)
    total_layers = (max_layer_idx + 1) if max_layer_idx >= 0 else None
    specs: list[LayerSpec] = []
    for name, mod, role in candidates:
        h_diag = hessian_diags.get(name) if hessian_diags is not None else None
        hg_diag = h_out_diags.get(name) if h_out_diags is not None else None
        parent_prefix = name.rsplit(".", 1)[0] if "." in name else ""
        parent_mod = parent_modules.get(parent_prefix)
        is_global = is_gemma4_global_attn_proj(
            name,
            config=model_config,
            layer_module=parent_mod,
            module_names=all_linear_names,
        )
        sens = score_layer_sensitivity(
            name=name,
            weight=mod.weight,
            role=role,
            hessian_diag=h_diag,
            total_layers=total_layers,
            model_config=model_config,
            is_global_attn=is_global,
            module_names=all_linear_names,
            h_out_diag=hg_diag,
        )
        specs.append(
            LayerSpec(
                name=name,
                out_features=mod.out_features,
                in_features=mod.in_features,
                role=role,
                sensitivity=sens,
            )
        )
    return specs


def _layer_distortion_at_bit(spec: LayerSpec, bits: int) -> float:
    if spec.distortion_by_bit is not None and bits in spec.distortion_by_bit:
        return max(0.0, float(spec.distortion_by_bit[bits]))
    return max(0.0, float(spec.sensitivity)) * (2.0 ** (-2 * bits))


def _greedy_allocate_levels(
    layer_costs: list[list[int]],
    layer_vals: list[list[float]],
    sensitivities: list[float],
    extra_budget: int,
    init_levels: list[int] | None = None,
) -> list[int]:
    """Greedy marginal distortion reduction per byte under exact extra_budget."""
    n_layers = len(layer_costs)
    n_levels = len(layer_costs[0])
    level_idx = list(init_levels) if init_levels is not None else [0] * n_layers
    used_extra = sum(layer_costs[i][level_idx[i]] for i in range(n_layers))
    heap: list[tuple[float, float, int, int]] = []

    def _push_upgrade(i: int, cur_l: int) -> None:
        nxt_l = cur_l + 1
        if nxt_l >= n_levels:
            return
        d_bytes = layer_costs[i][nxt_l] - layer_costs[i][cur_l]
        if d_bytes <= 0:
            return
        d_val = max(0.0, layer_vals[i][nxt_l] - layer_vals[i][cur_l])
        gain = d_val / float(d_bytes)
        heapq.heappush(heap, (-gain, -sensitivities[i], i, nxt_l))

    for i in range(n_layers):
        _push_upgrade(i, level_idx[i])

    while heap and used_extra < extra_budget:
        _, _, i, nxt_l = heapq.heappop(heap)
        cur_l = level_idx[i]
        if nxt_l != cur_l + 1:
            continue
        d_bytes = layer_costs[i][nxt_l] - layer_costs[i][cur_l]
        if used_extra + d_bytes > extra_budget:
            continue
        level_idx[i] = nxt_l
        used_extra += d_bytes
        _push_upgrade(i, nxt_l)

    return level_idx


def _knapsack_allocate_levels(
    layer_costs: list[list[int]],
    layer_vals: list[list[float]],
    sensitivities: list[float],
    extra_budget: int,
    max_cap: int = _MAX_KNAPSACK_CAP,
) -> list[int]:
    """Exact Multiple-Choice Knapsack DP (with GCD reduction) maximizing distortion reduction."""
    n_layers = len(layer_costs)
    n_levels = len(layer_costs[0])
    if extra_budget <= 0:
        return [0] * n_layers

    nonzero_costs = [c for row in layer_costs for c in row[1:] if c > 0]
    if not nonzero_costs:
        return [0] * n_layers

    g = math.gcd(*nonzero_costs)
    raw_cap = extra_budget // g
    exact_units = raw_cap <= max_cap

    if exact_units:
        unit = g
        cap = raw_cap
        w_units = [[c // unit for c in row] for row in layer_costs]
    else:
        unit = max(1, (extra_budget + max_cap - 1) // max_cap)
        cap = extra_budget // unit
        w_units = [
            [0 if c == 0 else (c + unit - 1) // unit for c in row]
            for row in layer_costs
        ]

    max_w = [max(row) for row in w_units]
    target_c = min(cap, sum(max_w))
    if target_c <= 0:
        return [0] * n_layers

    # Exact suffix capacity bounds so each layer only updates reachable states.
    rem_max = [0] * n_layers
    acc = 0
    for i in range(n_layers - 1, -1, -1):
        rem_max[i] = acc
        acc += max_w[i]

    dp = np.zeros(target_c + 1, dtype=np.float64)
    best = np.zeros(target_c + 1, dtype=np.float64)
    cand = np.empty(target_c + 1, dtype=np.float64)
    mask = np.empty(target_c + 1, dtype=np.bool_)
    choice = np.empty((n_layers, target_c + 1), dtype=np.uint8)
    level_u8 = [np.uint8(l) for l in range(n_levels)]

    pref_max = 0
    for i in range(n_layers):
        prev_hi = min(target_c, pref_max)
        pref_max += max_w[i]
        hi = min(target_c, pref_max)
        lo = max(0, target_c - rem_max[i])
        if hi > prev_hi:
            dp[prev_hi + 1 : hi + 1] = dp[prev_hi]
        best[lo : hi + 1] = dp[lo : hi + 1]
        ch_i = choice[i]
        ch_i[lo : hi + 1] = 0
        w_row = w_units[i]
        v_row = layer_vals[i]
        for l in range(1, n_levels):
            w_il = w_row[l]
            v_il = v_row[l]
            if w_il > hi or v_il <= 0.0:
                continue
            dst_lo = max(lo, w_il)
            dst_hi = hi
            if dst_lo > dst_hi:
                continue
            src_lo = dst_lo - w_il
            src_hi = dst_hi - w_il
            n = dst_hi - dst_lo + 1
            c_view = cand[:n]
            m_view = mask[:n]
            b_view = best[dst_lo : dst_hi + 1]
            np.add(dp[src_lo : src_hi + 1], v_il, out=c_view)
            np.greater(c_view, b_view, out=m_view)
            np.copyto(b_view, c_view, where=m_view)
            np.copyto(ch_i[dst_lo : dst_hi + 1], level_u8[l], where=m_view)
        dp, best = best, dp

    level_idx = [0] * n_layers
    c = target_c
    for i in range(n_layers - 1, -1, -1):
        l = int(choice[i, c])
        level_idx[i] = l
        c -= w_units[i][l]

    if not exact_units:
        # Fill any leftover exact slack bytes after conservative unit rounding,
        # and guarantee >= greedy objective even under coarse discretization.
        level_idx = _greedy_allocate_levels(
            layer_costs, layer_vals, sensitivities, extra_budget, init_levels=level_idx
        )
        greedy_idx = _greedy_allocate_levels(
            layer_costs, layer_vals, sensitivities, extra_budget
        )
        dp_obj = sum(layer_vals[i][level_idx[i]] for i in range(n_layers))
        gr_obj = sum(layer_vals[i][greedy_idx[i]] for i in range(n_layers))
        if gr_obj > dp_obj:
            return greedy_idx

    return level_idx


def infer_fusion_groups(
    specs_or_names: Sequence[LayerSpec] | Sequence[str],
) -> list[tuple[str, ...]]:
    """Group fused sibling projections per transformer block: (q,k,v) and (gate,up).

    Sibling projections that share the same input activation can be fused into a single
    FusedTrellisProjection GEMV launch only when they receive identical bitwidths.
    """
    qkv_buckets: dict[str, dict[str, str]] = {}
    mlp_buckets: dict[str, dict[str, str]] = {}

    for item in specs_or_names:
        name = item.name if isinstance(item, LayerSpec) else str(item)
        if "." in name:
            prefix, leaf_raw = name.rsplit(".", 1)
        else:
            prefix, leaf_raw = "", name
        leaf = leaf_raw.lower()
        if leaf in ("q_proj", "k_proj", "v_proj"):
            qkv_buckets.setdefault(prefix, {})[leaf] = name
        elif leaf in ("gate_proj", "up_proj"):
            mlp_buckets.setdefault(prefix, {})[leaf] = name
        elif leaf in ("w1", "w3"):
            mlp_buckets.setdefault(prefix, {})[leaf] = name

    groups: list[tuple[str, ...]] = []
    for bucket in qkv_buckets.values():
        members = [bucket[k] for k in ("q_proj", "k_proj", "v_proj") if k in bucket]
        if len(members) >= 2:
            groups.append(tuple(members))
    for bucket in mlp_buckets.values():
        if "gate_proj" in bucket and "up_proj" in bucket:
            groups.append((bucket["gate_proj"], bucket["up_proj"]))
        elif "w1" in bucket and "w3" in bucket:
            groups.append((bucket["w1"], bucket["w3"]))
    return groups


def _spec_min_bit_floor(spec: LayerSpec, target_bpw: float, levels: list[int]) -> int:
    floor_bits = levels[0]
    if target_bpw >= 3.0 and is_gdn_out_proj(spec.name):
        for b in levels:
            if b >= 4:
                floor_bits = b
                break
        else:
            floor_bits = levels[-1]
    return floor_bits


def allocate_mixed_precision(
    specs: list[LayerSpec],
    target_bpw: float,
    candidate_bits: tuple[int, ...] = (2, 3, 4),
    min_bits: int = 2,
    max_bits: int = 4,
    method: str = "knapsack",
    fusion_groups: Sequence[Sequence[str]] | bool | None = None,
) -> SensitivityPlan:
    """Allocate per-layer bitwidths via exact Multiple-Choice Knapsack DP (or greedy).

    Enforces min_bits >= 2 for linear layers (NariQ showed 1-bit linear layers break
    quadratic error assumptions) and maximizes total distortion reduction under the
    exact CPTC-TQIR byte budget (including tile scales, 64B LUT, and input signs).
    When fusion_groups is provided (or True to auto-infer (q,k,v) and (gate,up) per
    block), sibling projections in each group are allocated atomically so they always
    receive identical bitwidths and preserve FusedTrellisProjection.can_fuse().
    """
    if method not in ("knapsack", "greedy"):
        raise ValueError(f"method must be 'knapsack' or 'greedy', got {method!r}")

    eff_min_bits = max(2, int(min_bits))
    eff_max_bits = int(max_bits)
    levels = sorted(
        {int(b) for b in candidate_bits if eff_min_bits <= int(b) <= eff_max_bits}
    )
    if not levels:
        raise ValueError(
            f"no candidate_bits {candidate_bits} within [{eff_min_bits}, {eff_max_bits}]"
        )
    if not specs:
        return SensitivityPlan(bits_by_layer={}, expected_bpw=0.0, bit_histogram={})

    spec_by_name: dict[str, LayerSpec] = {}
    for spec in specs:
        if spec.name in spec_by_name:
            raise ValueError(f"duplicate layer name in specs: {spec.name!r}")
        spec_by_name[spec.name] = spec

    total_params = sum(s.out_features * s.in_features for s in specs)
    if total_params <= 0:
        raise ValueError("total parameter count across specs must be positive")

    resolved_groups: list[tuple[str, ...]] = []
    if fusion_groups is True:
        resolved_groups = infer_fusion_groups(specs)
    elif fusion_groups:
        for grp in fusion_groups:
            members = tuple(n for n in grp if n in spec_by_name)
            if len(members) >= 2:
                resolved_groups.append(members)

    # Partition specs into atomic knapsack items (grouped siblings + singletons).
    items: list[list[LayerSpec]] = []
    assigned: set[str] = set()
    for grp in resolved_groups:
        grp_specs: list[LayerSpec] = []
        for name in grp:
            if name in assigned:
                raise ValueError(f"layer {name!r} appears in multiple fusion_groups")
            assigned.add(name)
            grp_specs.append(spec_by_name[name])
        items.append(grp_specs)
    for spec in specs:
        if spec.name not in assigned:
            items.append([spec])

    n_items = len(items)
    n_levels = len(levels)

    # Each atomic item respects the strictest bitwidth floor among its members
    # (e.g. GDN linear_attn.out_proj >= 4b when target_bpw >= 3.0).
    item_eff_bits: list[list[int]] = []
    item_bytes: list[list[int]] = []
    item_vals: list[list[float]] = []
    item_sens: list[float] = []

    for grp_specs in items:
        floor_b = max(_spec_min_bit_floor(s, target_bpw, levels) for s in grp_specs)
        eff_bits_row = [max(b, floor_b) for b in levels]
        item_eff_bits.append(eff_bits_row)

        bytes_row = [
            sum(estimate_layer_bytes(s.out_features, s.in_features, b) for s in grp_specs)
            for b in eff_bits_row
        ]
        item_bytes.append(bytes_row)

        d0 = sum(_layer_distortion_at_bit(s, eff_bits_row[0]) for s in grp_specs)
        vals_row = [
            max(0.0, d0 - sum(_layer_distortion_at_bit(s, b) for s in grp_specs))
            for b in eff_bits_row
        ]
        item_vals.append(vals_row)
        item_sens.append(sum(float(s.sensitivity) for s in grp_specs))

    min_bytes = sum(row[0] for row in item_bytes)
    max_bytes = sum(row[-1] for row in item_bytes)
    min_bpw = (min_bytes * 8.0) / float(total_params)
    max_bpw = (max_bytes * 8.0) / float(total_params)

    if target_bpw <= min_bpw or n_levels == 1:
        bits_by_layer: dict[str, int] = {}
        for grp_specs, eff_row in zip(items, item_eff_bits):
            b0 = eff_row[0]
            for s in grp_specs:
                bits_by_layer[s.name] = b0
        hist: dict[int, int] = {}
        for b in bits_by_layer.values():
            hist[b] = hist.get(b, 0) + 1
        return SensitivityPlan(
            bits_by_layer=bits_by_layer,
            expected_bpw=min_bpw,
            bit_histogram=dict(sorted(hist.items())),
        )

    if target_bpw >= max_bpw:
        bits_by_layer = {s.name: levels[-1] for s in specs}
        return SensitivityPlan(
            bits_by_layer=bits_by_layer,
            expected_bpw=max_bpw,
            bit_histogram={levels[-1]: len(specs)},
        )

    target_bytes = int(math.floor((target_bpw * float(total_params)) / 8.0 + 1e-9))
    extra_budget = max(0, target_bytes - min_bytes)

    item_costs = [
        [row[l] - row[0] for l in range(n_levels)]
        for row in item_bytes
    ]

    if method == "knapsack":
        level_idx = _knapsack_allocate_levels(
            item_costs, item_vals, item_sens, extra_budget
        )
    else:
        level_idx = _greedy_allocate_levels(
            item_costs, item_vals, item_sens, extra_budget
        )

    cur_bytes = sum(item_bytes[i][level_idx[i]] for i in range(n_items))
    bits_by_layer = {}
    for i, grp_specs in enumerate(items):
        chosen_b = item_eff_bits[i][level_idx[i]]
        for s in grp_specs:
            bits_by_layer[s.name] = chosen_b
    hist = {}
    for b in bits_by_layer.values():
        hist[b] = hist.get(b, 0) + 1
    expected_bpw = (cur_bytes * 8.0) / float(total_params)

    return SensitivityPlan(
        bits_by_layer=bits_by_layer,
        expected_bpw=expected_bpw,
        bit_histogram=dict(sorted(hist.items())),
    )


# Alias exposed for callers expecting NariQ's allocate_layer_bits entrypoint.
allocate_layer_bits = allocate_mixed_precision

_GDN_MODULE_MARKERS: tuple[str, ...] = (
    "linear_attn",
    "gdn",
    "deltanet",
    "gated_delta",
)

_GDN_INPUT_PROJECTIONS: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_qkvz",
    "in_proj_z",
    "in_proj_ba",
    "in_proj_a",
    "in_proj_b",
    "a_proj",
    "b_proj",
    "dt_proj",
)


def is_gdn_gate_projection(name: str) -> bool:
    """Return True if layer name is a Gated DeltaNet decay/write gate projection."""
    leaf = name.lower().rsplit(".", 1)[-1]
    return leaf in _GDN_GATE_PROJECTIONS or any(
        leaf.endswith(f"_{g}") for g in _GDN_GATE_PROJECTIONS
    )


def is_gdn_projection(name: str) -> bool:
    """Return True if layer name belongs to a Gated DeltaNet / linear-attention block."""
    low = name.lower()
    leaf = low.rsplit(".", 1)[-1]
    if leaf in _GDN_INPUT_PROJECTIONS or any(
        leaf.endswith(f"_{p}") for p in _GDN_INPUT_PROJECTIONS
    ):
        return True
    return any(marker in low for marker in _GDN_MODULE_MARKERS)


@dataclass(slots=True)
class MinimaGDNPolicy:
    """Minima (arXiv:2609.04098) all-GDN 4-bit quantization policy.

    Seals conv1d, A_log, dt_bias, and norm layers in BF16/FP32 while allowing
    Gated DeltaNet projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b,
    in_proj_ba, out_proj) to quantize at 4-bit when target_bpw > 2.5 (skipping
    gate projections in_proj_a/in_proj_b/in_proj_ba only at <= 2.5 bpw).
    """

    gdn_bits: int = 4
    gdn_gate_bits: int = 4
    gdn_out_bits: int = 4
    max_gdn_bits: int = 4
    gdn_sensitivity_scale: float = 0.65
    align_global_scales: bool = True
    pin_gdn_4b: bool = True
    gate_skip_bpw_threshold: float = 2.5
    sealed_patterns: tuple[str, ...] = ("conv1d", "a_log", "dt_bias", "norm")

    def is_sealed_fp(self, name: str) -> bool:
        """Return True if module/parameter must remain sealed in BF16/FP32."""
        low = name.lower()
        return any(pat.lower() in low for pat in self.sealed_patterns)

    def should_skip(self, name: str, target_bpw: float = 4.0) -> bool:
        """Return True if layer should be kept in BF16/FP32 under this Minima policy."""
        if self.is_sealed_fp(name):
            return True
        if is_gdn_gate_projection(name):
            return float(target_bpw) <= float(self.gate_skip_bpw_threshold)
        return False

    def skip_names_for_bpw(
        self,
        target_bpw: float = 4.0,
        base_skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    ) -> tuple[str, ...]:
        """Return effective skip patterns for collect_layer_specs / quantizers at target_bpw."""
        return minima_skip_names(
            target_bpw=target_bpw,
            base_skip_names=base_skip_names,
            gate_skip_bpw_threshold=self.gate_skip_bpw_threshold,
        )

    def target_bits_for(self, name: str, target_bpw: float | None = None) -> int:
        if self.is_sealed_fp(name):
            return 16
        if target_bpw is not None and self.should_skip(name, target_bpw=target_bpw):
            return 16
        low = name.lower()
        leaf = low.rsplit(".", 1)[-1]
        if is_gdn_gate_projection(name):
            return min(self.max_gdn_bits, self.gdn_gate_bits)
        if leaf == "out_proj" or leaf.endswith("_out_proj"):
            return min(self.max_gdn_bits, self.gdn_out_bits)
        return min(self.max_gdn_bits, self.gdn_bits)


def minima_gdn_policy(
    *,
    gdn_bits: int = 4,
    gdn_gate_bits: int = 4,
    gdn_out_bits: int = 4,
    max_gdn_bits: int = 4,
    gdn_sensitivity_scale: float = 0.65,
    align_global_scales: bool = True,
    pin_gdn_4b: bool = True,
    gate_skip_bpw_threshold: float = 2.5,
) -> MinimaGDNPolicy:
    """Construct a Minima GDN-safe all-4b quantization policy."""
    if gdn_bits < 2 or gdn_gate_bits < 2 or gdn_out_bits < 2 or max_gdn_bits < 2:
        raise ValueError("Minima GDN bitwidths must be >= 2")
    if gdn_sensitivity_scale <= 0.0:
        raise ValueError(f"gdn_sensitivity_scale must be positive, got {gdn_sensitivity_scale}")
    if gate_skip_bpw_threshold < 0.0:
        raise ValueError(
            f"gate_skip_bpw_threshold must be non-negative, got {gate_skip_bpw_threshold}"
        )
    return MinimaGDNPolicy(
        gdn_bits=int(gdn_bits),
        gdn_gate_bits=int(gdn_gate_bits),
        gdn_out_bits=int(gdn_out_bits),
        max_gdn_bits=int(max_gdn_bits),
        gdn_sensitivity_scale=float(gdn_sensitivity_scale),
        align_global_scales=bool(align_global_scales),
        pin_gdn_4b=bool(pin_gdn_4b),
        gate_skip_bpw_threshold=float(gate_skip_bpw_threshold),
    )


def apply_minima_gdn_policy(
    specs: list[LayerSpec],
    target_bpw: float = 4.0,
    policy: MinimaGDNPolicy | None = None,
    candidate_bits: tuple[int, ...] = (2, 3, 4),
    min_bits: int = 2,
    max_bits: int = 4,
    method: str = "knapsack",
    fusion_groups: Sequence[Sequence[str]] | bool | None = None,
) -> SensitivityPlan:
    """Allocate per-layer bitwidths using Minima's GDN-safe 4-bit policy.

    Always seals conv1d, A_log, dt_bias, and norm layers in BF16/FP32 (16-bit),
    and skips GDN gate projections (in_proj_a/in_proj_b/in_proj_ba) only when
    target_bpw <= policy.gate_skip_bpw_threshold (default 2.5 bpw).
    When policy.pin_gdn_4b is True and target_bpw >= 3.85 (all-4b GDN regime),
    every active GDN projection is pinned to its 4-bit Minima target while remaining
    bytes are allocated across non-GDN attention and MLP layers. At lower mixed-
    precision budgets, GDN sensitivities are scaled by policy.gdn_sensitivity_scale
    and capped at policy.max_gdn_bits so softmax attention and MLP layers receive
    adequate precision.
    """
    if not specs:
        return SensitivityPlan(bits_by_layer={}, expected_bpw=0.0, bit_histogram={})

    pol = minima_gdn_policy() if policy is None else policy
    sealed_specs: list[LayerSpec] = []
    gdn_specs: list[LayerSpec] = []
    other_specs: list[LayerSpec] = []
    for s in specs:
        if pol.should_skip(s.name, target_bpw=target_bpw):
            sealed_specs.append(s)
        elif is_gdn_projection(s.name):
            gdn_specs.append(s)
        else:
            other_specs.append(s)

    total_params = sum(s.out_features * s.in_features for s in specs)
    if total_params <= 0:
        raise ValueError("total parameter count across specs must be positive")

    sealed_bits: dict[str, int] = {s.name: 16 for s in sealed_specs}
    sealed_bytes = sum(s.out_features * s.in_features * 2 for s in sealed_specs)
    active_specs = gdn_specs + other_specs

    if not active_specs:
        hist = {16: len(sealed_specs)} if sealed_specs else {}
        return SensitivityPlan(
            bits_by_layer=sealed_bits,
            expected_bpw=(sealed_bytes * 8.0) / float(total_params),
            bit_histogram=hist,
        )

    if pol.pin_gdn_4b and gdn_specs and target_bpw >= 3.85:
        bits_by_layer: dict[str, int] = dict(sealed_bits)
        gdn_bytes = 0
        for s in gdn_specs:
            b = max(
                max(2, int(min_bits)),
                min(int(max_bits), pol.target_bits_for(s.name, target_bpw=target_bpw)),
            )
            bits_by_layer[s.name] = b
            gdn_bytes += estimate_layer_bytes(s.out_features, s.in_features, b)

        other_bytes = 0
        if other_specs:
            other_params = sum(s.out_features * s.in_features for s in other_specs)
            total_target_bytes = (float(target_bpw) * float(total_params)) / 8.0
            rem_bytes = max(0.0, total_target_bytes - float(gdn_bytes + sealed_bytes))
            other_target_bpw = (rem_bytes * 8.0) / float(other_params)
            other_plan = allocate_mixed_precision(
                other_specs,
                target_bpw=other_target_bpw,
                candidate_bits=candidate_bits,
                min_bits=min_bits,
                max_bits=max_bits,
                method=method,
                fusion_groups=fusion_groups,
            )
            bits_by_layer.update(other_plan.bits_by_layer)
            other_bytes = sum(
                estimate_layer_bytes(s.out_features, s.in_features, bits_by_layer[s.name])
                for s in other_specs
            )

        hist: dict[int, int] = {}
        for b in bits_by_layer.values():
            hist[b] = hist.get(b, 0) + 1
        expected_bpw = ((sealed_bytes + gdn_bytes + other_bytes) * 8.0) / float(total_params)
        return SensitivityPlan(
            bits_by_layer=bits_by_layer,
            expected_bpw=expected_bpw,
            bit_histogram=dict(sorted(hist.items())),
        )

    adjusted_specs: list[LayerSpec] = []
    for s in active_specs:
        if is_gdn_projection(s.name):
            adj_dist = None
            if s.distortion_by_bit is not None:
                adj_dist = {
                    b: (v * pol.gdn_sensitivity_scale if b <= pol.max_gdn_bits else v)
                    for b, v in s.distortion_by_bit.items()
                }
            adjusted_specs.append(
                LayerSpec(
                    name=s.name,
                    out_features=s.out_features,
                    in_features=s.in_features,
                    role=s.role,
                    sensitivity=s.sensitivity * pol.gdn_sensitivity_scale,
                    bits=s.bits,
                    distortion_by_bit=adj_dist,
                )
            )
        else:
            adjusted_specs.append(s)

    plan = allocate_mixed_precision(
        adjusted_specs,
        target_bpw=target_bpw,
        candidate_bits=candidate_bits,
        min_bits=min_bits,
        max_bits=max_bits,
        method=method,
        fusion_groups=fusion_groups,
    )
    capped = False
    for s in gdn_specs:
        if plan.bits_by_layer[s.name] > pol.max_gdn_bits:
            plan.bits_by_layer[s.name] = pol.max_gdn_bits
            capped = True
    if capped or sealed_specs:
        bits_by_layer = dict(sealed_bits)
        bits_by_layer.update(plan.bits_by_layer)
        active_bytes = sum(
            estimate_layer_bytes(s.out_features, s.in_features, bits_by_layer[s.name])
            for s in active_specs
        )
        hist = {}
        for b in bits_by_layer.values():
            hist[b] = hist.get(b, 0) + 1
        return SensitivityPlan(
            bits_by_layer=bits_by_layer,
            expected_bpw=((sealed_bytes + active_bytes) * 8.0) / float(total_params),
            bit_histogram=dict(sorted(hist.items())),
        )
    return plan


def compute_minima_aligned_gdn_scales(
    weights: dict[str, torch.Tensor],
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute per-projection global alignment scales across sibling GDN projections.

    Groups GDN projections by their parent block prefix (e.g. layers.3.linear_attn)
    and returns scale multipliers aligning sibling RMS magnitudes to their block
    geometric mean so 4-bit GDN quantization preserves recurrent gain balance.
    """
    groups: dict[str, list[tuple[str, float]]] = {}
    for name, w in weights.items():
        if not is_gdn_projection(name):
            continue
        prefix = name.rsplit(".", 1)[0] if "." in name else ""
        wf = w.detach().to(dtype=torch.float32)
        rms = math.sqrt(max(float((wf * wf).mean().item()), eps * eps))
        groups.setdefault(prefix, []).append((name, rms))

    scales: dict[str, float] = {}
    for entries in groups.values():
        log_mean = sum(math.log(r) for _, r in entries) / float(len(entries))
        geo_rms = math.exp(log_mean)
        for name, rms in entries:
            scales[name] = float(geo_rms / max(rms, eps))
    return scales


def _infer_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
    if isinstance(batch, tuple):
        return tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in batch)
    if isinstance(batch, list):
        return [v.to(device) if isinstance(v, torch.Tensor) else v for v in batch]
    return batch


def _forward_logits(model: nn.Module, batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        out = model(**batch)
    elif isinstance(batch, (tuple, list)):
        out = model(*batch)
    else:
        out = model(batch)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def score_modules_kl_grad(
    ref_model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    probe_bits: int = 2,
    candidate_bits: tuple[int, ...] = (2, 3, 4),
    trellis_depth: int = 10,
    rd_ratio_per_bit: float = CPTC_RD_RATIO_PER_BIT,
    quantized_weights: dict[str, torch.Tensor] | None = None,
    skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    seed: int = 0,
    temperature: float = 1.0,
) -> dict[str, dict[int, float]]:
    """Score per-module own-loss via NariQ's trellis-valid KL-gradient estimator.

    Evaluates forward KL gradient G_m = dL_KL / dW_m at probe quantized weights W_c
    (from CPTC-TQIR at `probe_bits` or pre-supplied `quantized_weights`), computes the
    quadratic own-loss estimate ell_c = 0.5 * <G_m, W_c - W_ref>, and scales across
    candidate bitwidths using CPTC's empirical rate-distortion ratio (~3.9x MSE/bit).
    Restores ref_model weights and flags completely before returning.
    """
    if probe_bits < 2:
        raise ValueError(f"probe_bits must be >= 2, got {probe_bits}")
    if rd_ratio_per_bit <= 1.0:
        raise ValueError(f"rd_ratio_per_bit must be > 1.0, got {rd_ratio_per_bit}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    cand_bits = sorted({int(b) for b in candidate_bits if int(b) >= 2})
    if not cand_bits:
        raise ValueError(f"candidate_bits must contain at least one bitwidth >= 2, got {candidate_bits}")

    batch_list = list(batches)
    if not batch_list:
        raise ValueError("batches must be non-empty")

    dev = _infer_device(ref_model)

    targets: list[tuple[str, nn.Linear]] = []
    if quantized_weights is not None:
        for name, mod in ref_model.named_modules():
            if isinstance(mod, nn.Linear) and name in quantized_weights:
                targets.append((name, mod))
    else:
        for name, mod in ref_model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if any(s in name for s in skip_names):
                continue
            if classify_module_role(name) == "head":
                continue
            targets.append((name, mod))

    if not targets:
        return {}

    was_training = ref_model.training
    has_use_cache = hasattr(ref_model, "config") and hasattr(ref_model.config, "use_cache")
    prev_use_cache = getattr(ref_model.config, "use_cache", None) if has_use_cache else None
    saved_req_grad = [(p, p.requires_grad) for p in ref_model.parameters()]
    saved_weights: dict[str, torch.Tensor] = {
        name: mod.weight.detach().clone() for name, mod in targets
    }

    inv_t = 1.0 / float(temperature)
    ref_log_probs: list[torch.Tensor] = []
    total_tokens = 0.0

    try:
        ref_model.eval()
        if has_use_cache:
            ref_model.config.use_cache = False

        # 1. Cache reference FP32 log-probs on clean ref_model.
        with torch.no_grad():
            for batch in batch_list:
                mb = _move_batch_to_device(batch, dev)
                logits = _forward_logits(ref_model, mb).to(torch.float32) * inv_t
                log_p = F.log_softmax(logits, dim=-1)
                ref_log_probs.append(log_p.detach())
                total_tokens += float(math.prod(log_p.shape[:-1]))

        if total_tokens <= 0.0:
            raise ValueError("Calibration batches produced zero tokens")

        # 2. Swap target linear weights to probe quantized weights W_c.
        probe_deltas: dict[str, torch.Tensor] = {}
        for p, _ in saved_req_grad:
            p.requires_grad = False

        with torch.no_grad():
            for idx, (name, mod) in enumerate(targets):
                w_ref = saved_weights[name]
                if quantized_weights is not None:
                    w_q = quantized_weights[name].detach().to(
                        device=w_ref.device, dtype=w_ref.dtype
                    )
                else:
                    qm = quantize_matrix(
                        w_ref,
                        bits=probe_bits,
                        trellis_depth=trellis_depth,
                        mode="mse",
                        seed=seed + idx,
                    )
                    w_q = dequantize_matrix(qm).to(device=w_ref.device, dtype=w_ref.dtype)
                probe_deltas[name] = (w_q.to(torch.float32) - w_ref.to(torch.float32)).detach()
                mod.weight.copy_(w_q)

        for _, mod in targets:
            mod.weight.requires_grad = True
            mod.weight.grad = None

        # 3. Single forward/backward pass accumulating KL gradient G_m at W_c.
        for batch, ref_lp in zip(batch_list, ref_log_probs):
            mb = _move_batch_to_device(batch, dev)
            logits = _forward_logits(ref_model, mb).to(torch.float32) * inv_t
            log_q = F.log_softmax(logits, dim=-1)
            p = torch.exp(ref_lp)
            kl_sum = (p * (ref_lp - log_q)).sum()
            (kl_sum / total_tokens).backward()

        # 4. NariQ trellis-valid own-loss: ell_c = 0.5 * <G_m, W_c - W_ref>.
        scores: dict[str, dict[int, float]] = {}
        ratio = float(rd_ratio_per_bit)
        for name, mod in targets:
            g_m = mod.weight.grad
            if g_m is None:
                ell_probe = 0.0
            else:
                delta_w = probe_deltas[name]
                raw_ell = 0.5 * float(
                    (g_m.detach().to(torch.float32) * delta_w).sum().item()
                )
                ell_probe = max(0.0, raw_ell)
            scores[name] = {
                b: float(ell_probe * (ratio ** (probe_bits - b)))
                for b in cand_bits
            }
        return scores
    finally:
        with torch.no_grad():
            for name, mod in targets:
                mod.weight.copy_(saved_weights[name])
                mod.weight.grad = None
        for p, req in saved_req_grad:
            p.requires_grad = req
        if has_use_cache:
            ref_model.config.use_cache = prev_use_cache
        ref_model.train(was_training)


def build_probability_banded_lm_head_plan(
    token_probs: torch.Tensor,
    target_bpw: float = 3.0,
    n_bands: int = 16,
    min_bits: int = 2,
    max_bits: int = 8,
    *,
    min_rare_bits: int = 2,
) -> LMHeadBandPlan:
    """Build NariQ's probability-ranked multi-band lm_head quantization plan.

    Sorts vocabulary rows by descending mean predicted probability, partitions them
    into `n_bands` contiguous bands (default 16), and solves a Multiple-Choice
    Knapsack DP to allocate bitwidths in [eff_min, max_bits] minimizing
    probability-weighted logit MSE while enforcing the rare-token floor
    `min_rare_bits` (never dropping rare tokens below 2-bit when min_rare_bits >= 2).
    """
    if token_probs.ndim == 0:
        raise ValueError("token_probs must have at least 1 dimension")
    if n_bands <= 0:
        raise ValueError(f"n_bands must be positive, got {n_bands}")
    if int(min_rare_bits) <= 0:
        raise ValueError(f"min_rare_bits must be positive, got {min_rare_bits}")

    rare_floor = max(2, int(min_rare_bits)) if int(min_rare_bits) >= 2 else int(min_rare_bits)
    eff_min = max(rare_floor, int(min_bits))
    eff_max = int(max_bits)
    if eff_max < eff_min:
        raise ValueError(
            f"max_bits ({eff_max}) must be >= effective min_bits ({eff_min}, min_rare_bits={min_rare_bits})"
        )

    device = token_probs.device
    if token_probs.ndim == 1:
        probs = token_probs.detach().to(dtype=torch.float64)
    else:
        probs = token_probs.detach().to(dtype=torch.float64).reshape(-1, token_probs.shape[-1]).mean(dim=0)

    vocab_size = int(probs.numel())
    if vocab_size <= 0:
        raise ValueError("token_probs must be non-empty")

    probs = probs.clamp(min=0.0)
    total_mass = float(probs.sum().item())
    if total_mass > 0.0:
        probs = probs / total_mass
    else:
        probs = torch.full((vocab_size,), 1.0 / float(vocab_size), dtype=torch.float64, device=device)

    sorted_idx = torch.argsort(probs, descending=True, stable=True)
    sorted_probs = probs[sorted_idx]

    eff_bands = min(int(n_bands), vocab_size)
    band_ranges: list[tuple[int, int]] = []
    band_counts: list[int] = []
    band_mass: list[float] = []
    for k in range(eff_bands):
        lo = (k * vocab_size) // eff_bands
        hi = ((k + 1) * vocab_size) // eff_bands
        band_ranges.append((lo, hi))
        band_counts.append(hi - lo)
        band_mass.append(float(sorted_probs[lo:hi].sum().item()))

    levels = list(range(eff_min, eff_max + 1))

    if target_bpw <= float(eff_min) or len(levels) == 1:
        band_bits = [eff_min] * eff_bands
    elif target_bpw >= float(eff_max):
        band_bits = [eff_max] * eff_bands
    else:
        total_bit_budget = int(math.floor(float(target_bpw) * vocab_size + 1e-9))
        extra_bit_rows = max(0, total_bit_budget - eff_min * vocab_size)
        band_costs = [
            [band_counts[k] * (b - eff_min) for b in levels]
            for k in range(eff_bands)
        ]
        d0_factor = 2.0 ** (-2 * eff_min)
        band_vals = [
            [band_mass[k] * (d0_factor - (2.0 ** (-2 * b))) for b in levels]
            for k in range(eff_bands)
        ]
        level_idx = _knapsack_allocate_levels(
            band_costs, band_vals, band_mass, extra_bit_rows, max_cap=_MAX_KNAPSACK_CAP
        )
        band_bits = [levels[l] for l in level_idx]

    row_bits = torch.empty((vocab_size,), dtype=torch.long, device=device)
    for (lo, hi), b in zip(band_ranges, band_bits):
        row_bits[sorted_idx[lo:hi]] = int(b)

    expected_bpw = float(row_bits.to(torch.float64).mean().item())
    return LMHeadBandPlan(
        vocab_size=vocab_size,
        n_bands=eff_bands,
        band_bits=band_bits,
        row_bits=row_bits,
        sorted_vocab_indices=sorted_idx,
        band_ranges=band_ranges,
        band_prob_mass=band_mass,
        expected_bpw=expected_bpw,
    )


def build_row_block_bit_plan(
    row_scores: torch.Tensor,
    target_bpw: float,
    high_bits: int = 4,
    low_bits: int = 2,
    cta_block_rows: int = 64,
    *,
    min_high_blocks: int = 0,
    max_high_blocks: int | None = None,
) -> RowBlockBitPlan:
    """Build an AlignQuant CTA-aligned 2-band row-block mixed-precision plan.

    Partitions output rows into contiguous CTA-aligned blocks of ``cta_block_rows``
    (default 64, matching the CTA N-tile of GEMV kernels), ranks blocks by mean
    row sensitivity (invariant to positive RMSNorm rescaling), assigns the top-k
    blocks to ``high_bits`` within ``target_bpw``, and emits contiguous ``perm``
    and ``inv_perm`` index tensors for branch-free 2-band execution.
    """
    if row_scores.ndim != 1:
        raise ValueError(f"row_scores must be 1D, got shape {tuple(row_scores.shape)}")
    out_features = int(row_scores.numel())
    if out_features <= 0:
        raise ValueError("row_scores must be non-empty")

    blk_rows = int(cta_block_rows)
    if blk_rows <= 0:
        raise ValueError(f"cta_block_rows must be positive, got {cta_block_rows}")

    hi_b = int(high_bits)
    lo_b = int(low_bits)
    if not (1 <= lo_b <= hi_b <= 8):
        raise ValueError(
            f"Require 1 <= low_bits <= high_bits <= 8, got low_bits={lo_b}, high_bits={hi_b}"
        )
    if not math.isfinite(float(target_bpw)):
        raise ValueError(f"target_bpw must be finite, got {target_bpw}")
    min_hb = int(min_high_blocks)
    if min_hb < 0:
        raise ValueError(f"min_high_blocks must be non-negative, got {min_high_blocks}")
    if max_high_blocks is not None and int(max_high_blocks) < min_hb:
        raise ValueError(
            f"max_high_blocks ({max_high_blocks}) must be >= min_high_blocks ({min_hb})"
        )

    device = row_scores.device
    scores = row_scores.detach().to(dtype=torch.float64).clamp(min=0.0)

    n_full_blocks = out_features // blk_rows
    if n_full_blocks > 0:
        eff_block_rows = blk_rows
        n_selectable = n_full_blocks
        block_scores = scores[: n_full_blocks * blk_rows].reshape(n_full_blocks, blk_rows).mean(dim=1)
        tail_start = n_full_blocks * blk_rows
    else:
        eff_block_rows = out_features
        n_selectable = 1
        block_scores = scores.mean().unsqueeze(0)
        tail_start = out_features

    max_hb_eff = n_selectable if max_high_blocks is None else min(n_selectable, int(max_high_blocks))
    min_hb_eff = min(min_hb, max_hb_eff)

    if hi_b == lo_b:
        n_high_blocks = min_hb_eff
    elif float(target_bpw) <= float(lo_b):
        n_high_blocks = min_hb_eff
    elif float(target_bpw) >= float(hi_b):
        n_high_blocks = max_hb_eff
    else:
        extra_bit_rows = (float(target_bpw) - float(lo_b)) * float(out_features)
        cost_per_block = float((hi_b - lo_b) * eff_block_rows)
        n_high_blocks = int(math.floor((extra_bit_rows + 1e-9) / cost_per_block))
        n_high_blocks = max(min_hb_eff, min(max_hb_eff, n_high_blocks))

    ranked_blocks = torch.argsort(block_scores, descending=True, stable=True)
    selected_mask = torch.zeros((n_selectable,), dtype=torch.bool, device=device)
    if n_high_blocks > 0:
        selected_mask[ranked_blocks[:n_high_blocks]] = True

    high_chunks: list[torch.Tensor] = []
    low_chunks: list[torch.Tensor] = []
    for b_idx in range(n_selectable):
        lo = b_idx * eff_block_rows
        hi = lo + eff_block_rows
        span = torch.arange(lo, hi, dtype=torch.long, device=device)
        if bool(selected_mask[b_idx].item()):
            high_chunks.append(span)
        else:
            low_chunks.append(span)
    if tail_start < out_features:
        low_chunks.append(torch.arange(tail_start, out_features, dtype=torch.long, device=device))

    if high_chunks:
        high_row_indices = torch.cat(high_chunks, dim=0).contiguous()
    else:
        high_row_indices = torch.empty((0,), dtype=torch.long, device=device)
    if low_chunks:
        low_row_indices = torch.cat(low_chunks, dim=0).contiguous()
    else:
        low_row_indices = torch.empty((0,), dtype=torch.long, device=device)

    perm = torch.cat([high_row_indices, low_row_indices], dim=0).contiguous()
    inv_perm = torch.empty((out_features,), dtype=torch.long, device=device)
    inv_perm[perm] = torch.arange(out_features, dtype=torch.long, device=device)

    expected_bpw = (
        float(high_row_indices.numel() * hi_b + low_row_indices.numel() * lo_b)
        / float(out_features)
    )
    return RowBlockBitPlan(
        out_features=out_features,
        cta_block_rows=blk_rows,
        high_bits=hi_b,
        low_bits=lo_b,
        high_row_indices=high_row_indices,
        low_row_indices=low_row_indices,
        perm=perm,
        inv_perm=inv_perm,
        expected_bpw=expected_bpw,
        block_scores=block_scores.to(dtype=torch.float32),
    )


# Multi-domain offline calibration corpus (plain ASCII, zero network dependency).
_BUILTIN_CALIBRATION_CORPUS: dict[str, tuple[str, ...]] = {
    "code": (
        (
            "from __future__ import annotations\n"
            "from collections import OrderedDict\n"
            "from dataclasses import dataclass\n"
            "import math\n"
            "from typing import Generic, TypeVar\n\n"
            "K = TypeVar('K')\n"
            "V = TypeVar('V')\n\n"
            "@dataclass(slots=True)\n"
            "class CacheStats:\n"
            "    hits: int = 0\n"
            "    misses: int = 0\n"
            "    evictions: int = 0\n\n"
            "    def hit_rate(self) -> float:\n"
            "        total = self.hits + self.misses\n"
            "        return self.hits / total if total > 0 else 0.0\n\n"
            "class BoundedLRU(Generic[K, V]):\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self._cap = capacity\n"
            "        self._items: OrderedDict[K, V] = OrderedDict()\n"
            "        self.stats = CacheStats()\n\n"
            "    def get(self, key: K) -> V | None:\n"
            "        val = self._items.get(key)\n"
            "        if val is None:\n"
            "            self.stats.misses += 1\n"
            "            return None\n"
            "        self.stats.hits += 1\n"
            "        self._items.move_to_end(key)\n"
            "        return val\n\n"
            "    def put(self, key: K, value: V) -> None:\n"
            "        if key in self._items:\n"
            "            self._items.move_to_end(key)\n"
            "            self._items[key] = value\n"
            "            return\n"
            "        while len(self._items) >= self._cap:\n"
            "            self._items.popitem(last=False)\n"
            "            self.stats.evictions += 1\n"
            "        self._items[key] = value\n\n"
            "def cholesky_solve(matrix: list[list[float]], rhs: list[float], damp: float = 1e-4) -> list[float]:\n"
            "    n = len(matrix)\n"
            "    lower = [[0.0] * n for _ in range(n)]\n"
            "    for i in range(n):\n"
            "        for j in range(i + 1):\n"
            "            acc = matrix[i][j] + (damp if i == j else 0.0)\n"
            "            for k in range(j):\n"
            "                acc -= lower[i][k] * lower[j][k]\n"
            "            if i == j:\n"
            "                lower[i][j] = math.sqrt(max(acc, 1e-12))\n"
            "            else:\n"
            "                lower[i][j] = acc / lower[j][j]\n"
            "    y = [0.0] * n\n"
            "    for i in range(n):\n"
            "        y[i] = (rhs[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]\n"
            "    x = [0.0] * n\n"
            "    for i in range(n - 1, -1, -1):\n"
            "        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]\n"
            "    return x\n"
        ),
        (
            "use std::collections::VecDeque;\n"
            "use std::fmt;\n\n"
            "#[derive(Debug, Clone, PartialEq)]\n"
            "pub enum CodecError {\n"
            "    InvalidBitWidth(u8),\n"
            "    BufferTooShort { expected: usize, actual: usize },\n"
            "}\n\n"
            "impl fmt::Display for CodecError {\n"
            "    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n"
            "        match self {\n"
            "            Self::InvalidBitWidth(b) => write!(f, \"unsupported bit width: {}\", b),\n"
            "            Self::BufferTooShort { expected, actual } => {\n"
            "                write!(f, \"buffer too short: need {} bytes, got {}\", expected, actual)\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n\n"
            "pub struct BitPacker {\n"
            "    bits: u8,\n"
            "    scratch: VecDeque<u64>,\n"
            "}\n\n"
            "impl BitPacker {\n"
            "    pub fn new(bits: u8) -> Result<Self, CodecError> {\n"
            "        if !(1..=8).contains(&bits) {\n"
            "            return Err(CodecError::InvalidBitWidth(bits));\n"
            "        }\n"
            "        Ok(Self { bits, scratch: VecDeque::with_capacity(64) })\n"
            "    }\n\n"
            "    pub fn pack_block(&mut self, symbols: &[u8], out: &mut [u8]) -> Result<usize, CodecError> {\n"
            "        let needed = (symbols.len() * usize::from(self.bits) + 7) / 8;\n"
            "        if out.len() < needed {\n"
            "            return Err(CodecError::BufferTooShort { expected: needed, actual: out.len() });\n"
            "        }\n"
            "        let mask: u64 = (1u64 << self.bits) - 1;\n"
            "        let mut acc: u64 = 0;\n"
            "        let mut filled: u32 = 0;\n"
            "        let mut pos: usize = 0;\n"
            "        for &sym in symbols {\n"
            "            acc |= (u64::from(sym) & mask) << filled;\n"
            "            filled += u32::from(self.bits);\n"
            "            while filled >= 8 {\n"
            "                out[pos] = (acc & 0xFF) as u8;\n"
            "                acc >>= 8;\n"
            "                filled -= 8;\n"
            "                pos += 1;\n"
            "            }\n"
            "        }\n"
            "        if filled > 0 {\n"
            "            out[pos] = (acc & 0xFF) as u8;\n"
            "            pos += 1;\n"
            "        }\n"
            "        self.scratch.push_back(pos as u64);\n"
            "        Ok(pos)\n"
            "    }\n"
            "}\n"
        ),
        (
            "WITH daily_metrics AS (\n"
            "    SELECT\n"
            "        DATE_TRUNC('day', e.recorded_at) AS metric_day,\n"
            "        e.model_id,\n"
            "        e.quant_scheme,\n"
            "        COUNT(*) AS request_count,\n"
            "        AVG(e.tokens_per_sec) AS mean_tps,\n"
            "        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY e.ttft_ms) AS p95_ttft_ms,\n"
            "        AVG(e.eval_perplexity) AS mean_ppl\n"
            "    FROM inference_telemetry AS e\n"
            "    INNER JOIN model_registry AS m ON m.id = e.model_id\n"
            "    WHERE e.recorded_at >= CURRENT_DATE - INTERVAL '30 days'\n"
            "      AND e.status_code = 200\n"
            "      AND m.parameter_billions BETWEEN 4.0 AND 72.0\n"
            "    GROUP BY 1, 2, 3\n"
            "),\n"
            "ranked_schemes AS (\n"
            "    SELECT\n"
            "        metric_day,\n"
            "        model_id,\n"
            "        quant_scheme,\n"
            "        request_count,\n"
            "        ROUND(mean_tps::numeric, 2) AS mean_tps,\n"
            "        ROUND(p95_ttft_ms::numeric, 1) AS p95_ttft_ms,\n"
            "        ROUND(mean_ppl::numeric, 4) AS mean_ppl,\n"
            "        ROW_NUMBER() OVER (\n"
            "            PARTITION BY model_id, metric_day\n"
            "            ORDER BY mean_ppl ASC, mean_tps DESC\n"
            "        ) AS quality_rank\n"
            "    FROM daily_metrics\n"
            "    HAVING SUM(request_count) >= 100\n"
            ")\n"
            "SELECT model_id, quant_scheme, metric_day, mean_tps, p95_ttft_ms, mean_ppl\n"
            "FROM ranked_schemes\n"
            "WHERE quality_rank <= 3\n"
            "ORDER BY metric_day DESC, model_id ASC, quality_rank ASC;\n"
        ),
    ),
    "math": (
        (
            "Problem: Minimize the total weighted quantization distortion across L linear layers "
            "subject to a storage budget B. Let layer i have N_i parameters, Hessian-weighted sensitivity "
            "S_i = sum_j H_{jj}^{(i)} * ||W_{:,j}^{(i)}||_2^2, and assigned bitwidth b_i. Under "
            "Hadamard-rotated Gaussianized weights, the mean squared distortion scales as "
            "D_i(b_i) = c * S_i * 2^(-2 * b_i), where c is a codebook constant independent of b_i.\n\n"
            "Step 1: Form the Lagrangian L(b, lambda) = sum_i c * S_i * 2^(-2 * b_i) + lambda * "
            "(sum_i N_i * b_i / 8 - B). Differentiating with respect to b_i gives:\n"
            "dL / db_i = -2 * ln(2) * c * S_i * 2^(-2 * b_i) + lambda * N_i / 8 = 0.\n\n"
            "Step 2: Solving for b_i yields the continuous optimal allocation:\n"
            "b_i* = 0.5 * log2((16 * ln(2) * c / lambda) * (S_i / N_i)).\n"
            "Notice that b_i* depends only on the per-parameter sensitivity density S_i / N_i. "
            "Doubling the parameter count of a uniform layer doubles both S_i and N_i, leaving "
            "the ratio S_i / N_i unchanged. When b_i is restricted to a discrete set such as "
            "{2, 3, 4}, convexity of 2^(-2 * b) implies that the marginal distortion reduction per "
            "byte, Delta D_i / Delta B_i = S_i * (2^(-2*b) - 2^(-2*(b+1))) / Delta B_i, is strictly "
            "decreasing in b. Therefore, a greedy algorithm that upgrades the highest marginal gain "
            "step at each iteration traces the exact convex Pareto frontier of distortion vs size.\n"
        ),
        (
            "Theorem (Frobenius Error Bound for Block Cholesky Feedback): Let H = (1/N) X^T X be "
            "the positive definite input Gram matrix of a linear projection W in R^{m x n}, with "
            "damped Cholesky factorization H + damp * I = L L^T and upper triangular factor R = L^T. "
            "For any quantized weight matrix W_hat = W + E, the expected squared activation error is:\n"
            "E_x[||W_hat x - W x||_2^2] = tr(E H E^T) = ||E L||_F^2 = ||E R^T||_F^2.\n\n"
            "Proof by block induction: Partition columns into blocks g = 0, 1, ..., G - 1. When block g "
            "is quantized with error E_g = W_g - Q(W_g), propagating the correction "
            "Delta W_{<g} = -E_g (R_{<g, g} R_{<g, <g}^{-1})^T to the remaining unquantized columns "
            "cancels the off-diagonal cross term E_g R_{<g, g}^T in the product E R^T. By induction "
            "from g = G - 1 down to 0, the residual output error reduces to sum_g ||E_g R_{g,g}^T||_F^2, "
            "which depends only on the diagonal Cholesky blocks R_{g,g} rather than the full condition "
            "number of H. When columns have correlated activations, this feedback reduces perplexity "
            "degradation dramatically at 2 to 3 bits per weight.\n"
        ),
        (
            "Combinatorics and Probability Exercise: A sparse Mixture-of-Experts layer has E = 64 "
            "routed experts and selects top-k = 8 experts per token. Suppose routing probabilities "
            "follow a mild Zipf distribution over experts, while the shared expert processes 100% "
            "of tokens. Over a sequence of T = 512 tokens, the expected number of tokens visiting "
            "an average routed expert is T * k / E = 64, whereas the shared expert sees all 512 "
            "tokens. Because each token's residual update sums the shared expert output with a "
            "convex combination of k routed experts whose weights sum to 1, an error variance sigma^2 "
            "in the shared expert contributes directly with weight 1.0, while independent error "
            "variance sigma_r^2 across k equally weighted routed experts contributes sigma_r^2 / k. "
            "Consequently, allocating 8 bits to the shared expert and 2 bits to routed experts "
            "matches the variance contribution of each branch while saving over 70% of total memory.\n"
        ),
    ),
    "prose": (
        (
            "Modern large language model inference during autoregressive decoding is overwhelmingly "
            "memory-bandwidth bound. Generating a single token at batch size one requires streaming "
            "every active weight matrix from high-bandwidth memory into on-chip registers and SRAM, "
            "performing only two floating-point operations per loaded parameter. On an accelerator "
            "with 3 TB/s of HBM bandwidth and 1000 TFLOP/s of FP16 tensor core throughput, the "
            "arithmetic intensity ridge point sits above 300 FLOPs per byte. Standard FP16 weights "
            "deliver less than 1 FLOP per byte at batch size one, leaving more than 99% of compute "
            "units idle while waiting on memory transfers. Compressing weights from 16 bits down to "
            "2.5 bits per weight cuts memory traffic by more than 6x, shifting decoding throughput "
            "upward in near-linear proportion to the compression ratio provided that dequantization "
            "runs fused inside register tiles without spilling back to global memory.\n"
        ),
        (
            "Within a pre-norm transformer decoder, quantization sensitivity is far from uniform "
            "across depth or projection type. Early transformer blocks transform discrete token "
            "embeddings into contextual representations before residual accumulation smooths out "
            "local perturbations, while the final block feeds directly into the vocabulary projection "
            "where small logit shifts alter top-token rankings. Inside each block, the SwiGLU "
            "down-projection aggregates heavy-tailed elementwise products from the gated hidden "
            "state, creating extreme channel outliers that amplify rounding errors. Similarly, "
            "grouped-query attention compresses keys and values into fewer heads than queries, so "
            "each value projection weight affects multiple query heads simultaneously. In hybrid "
            "linear-attention architectures, recurrent state updates pass through linear_attn.out_proj "
            "at every step, compounding distortion over long contexts. Allocating 3 to 4 bits to "
            "these sensitive projections while holding middle gate and up projections at 2 bits "
            "preserves reasoning accuracy and code generation quality at sub-3-bit average budgets.\n"
        ),
        (
            "Calibration dataset diversity plays a decisive role in Hessian-guided post-training "
            "quantization. When input Gram matrices are estimated exclusively from encyclopedic prose, "
            "activation channels specialized for indentation syntax, mathematical symbols, JSON "
            "punctuation, and structured tool schemas receive systematically underestimated curvature. "
            "During quantization, LDLQ error feedback then shifts rounding distortion onto those "
            "under-observed subspaces, causing brittle failures on coding benchmarks and function "
            "calling even when WikiText-2 perplexity looks acceptable. Mixing balanced chunks of "
            "source code, symbolic derivations, technical exposition, and multi-turn tool transcripts "
            "stabilizes the empirical Hessian spectrum across all functional heads and MLP neurons.\n"
        ),
    ),
    "reasoning": (
        (
            "Question: A 36-layer hybrid decoder alternates 3 Gated DeltaNet layers and 1 full "
            "softmax attention layer. If each GDN linear_attn.out_proj stays at 4 bits while "
            "middle MLP gate/up projections drop to 2 bits, compute the net bit delta per block.\n"
            "Reasoning:\n"
            "1. In every 4-layer group there are 3 GDN blocks and 1 full-attention block.\n"
            "2. Suppose hidden_size = 4096 and intermediate_size = 12288. Each MLP gate_proj and "
            "up_proj has 4096 * 12288 = 50,331,648 params, so dropping both from 3b to 2b saves "
            "100,663,296 bits per block.\n"
            "3. Each linear_attn.out_proj has 4096 * 4096 = 16,777,216 params, so raising it from "
            "3b to 4b costs only 16,777,216 bits, less than one sixth of the MLP savings.\n"
            "4. Check: net savings per GDN block = 100.66M - 16.78M = 83.89M bits (~10.49 MB).\n"
            "Answer: Protecting linear_attn.out_proj at 4 bits is easily funded by middle gate/up "
            "compression while preserving recurrent state fidelity across long contexts.\n"
        ),
        (
            "Question: Prove that for any orthogonal matrix Q and vector x in R^d, standard "
            "weight-free RMSNorm satisfies RMSNorm(x Q) = RMSNorm(x) Q, and explain why a "
            "post-norm weight vector g does not commute with Q.\n"
            "Reasoning:\n"
            "1. Since Q^T Q = I, ||x Q||_2^2 = x Q Q^T x^T = ||x||_2^2, so rms(x Q) = rms(x).\n"
            "2. Dividing by the scalar rms(x) commutes with right-multiplication by Q, hence "
            "(x Q) / rms(x Q) = (x / rms(x)) Q.\n"
            "3. When a diagonal gain diag(g) multiplies after RMS division, (y Q) diag(g) equals "
            "(y diag(g)) Q only if Q diag(g) = diag(g) Q, which fails whenever g is non-constant.\n"
            "Answer: Pre-norm weights can be folded into the next linear layer before applying Q, "
            "whereas post-norm architectures skip global residual rotation and use per-head V-O "
            "folding or epilogue row scales instead.\n"
        ),
    ),
    "chat": (
        (
            "<|im_start|>system\n"
            "You are a systems engineering assistant with access to repository search and benchmark "
            "tools. Call tools with valid JSON arguments before summarizing measurements.<|im_end|>\n"
            "<|im_start|>user\n"
            "Check the current mixed-precision allocation plan for our 32-layer Qwen3 checkpoint at "
            "2.6 bits per weight and compare the expected storage footprint against 3.0 bpw.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<tool_call>\n"
            "{\"name\": \"plan_quantization\", \"arguments\": {\"model_id\": \"qwen3-8b\", "
            "\"target_bpw\": [2.6, 3.0], \"candidate_bits\": [2, 3, 4], \"overhead_bpw\": 0.13}}\n"
            "</tool_call><|im_end|>\n"
            "<|im_start|>tool\n"
            "{\"results\": [{\"target_bpw\": 2.6, \"expected_bpw\": 2.601, \"histogram\": "
            "{\"2\": 62, \"3\": 154, \"4\": 8}, \"est_gb\": 2.41}, {\"target_bpw\": 3.0, "
            "\"expected_bpw\": 2.999, \"histogram\": {\"2\": 18, \"3\": 192, \"4\": 14}, "
            "\"est_gb\": 2.78}]}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "At 2.6 bpw the allocator keeps middle gate_proj and up_proj matrices at 2-bit while "
            "promoting down_proj, v_proj, o_proj, and boundary blocks (layers 0 and 31) to 3-bit "
            "and 4-bit. Total weight storage drops from 2.78 GB at 3.0 bpw to 2.41 GB at 2.6 bpw, "
            "saving 370 MB while keeping all high-kurtosis projections protected.<|im_end|>\n"
        ),
        (
            "<|im_start|>system\n"
            "You are a database reliability engineer. Inspect query plans and propose safe index "
            "changes using structured tool calls.<|im_end|>\n"
            "<|im_start|>user\n"
            "Our telemetry aggregation query on inference_telemetry regressed from 80 ms to 2.4 s "
            "after table growth passed 40 million rows. Diagnose the bottleneck.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<tool_call>\n"
            "{\"name\": \"explain_query\", \"arguments\": {\"table\": \"inference_telemetry\", "
            "\"filters\": [\"recorded_at >= now() - interval '30 days'\", \"status_code = 200\"], "
            "\"group_by\": [\"model_id\", \"quant_scheme\"]}}\n"
            "</tool_call><|im_end|>\n"
            "<|im_start|>tool\n"
            "{\"plan_node\": \"Parallel Seq Scan\", \"rows_scanned\": 41820410, \"rows_filtered\": "
            "38110200, \"buffers_shared_read\": 612480, \"execution_time_ms\": 2418.6, "
            "\"existing_indexes\": [\"inference_telemetry_pkey (id)\"]}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "The planner is falling back to a full sequential scan over 41.8M rows because no "
            "composite index covers status_code and recorded_at. Create a concurrent covering index:\n"
            "CREATE INDEX CONCURRENTLY idx_telemetry_status_time ON inference_telemetry "
            "(status_code, recorded_at DESC) INCLUDE (model_id, quant_scheme, tokens_per_sec, "
            "ttft_ms, eval_perplexity);\n"
            "This turns the 30-day window into an index-only scan and eliminates heap fetches.<|im_end|>\n"
        ),
    ),
}

_BUILTIN_CHAT_CONVERSATIONS: tuple[tuple[dict[str, str], ...], ...] = (
    (
        {
            "role": "system",
            "content": "You are a concise numerical algorithms assistant. Show brief reasoning before the final answer.",
        },
        {
            "role": "user",
            "content": (
                "Explain why sibling projections (q_proj, k_proj, v_proj) and (gate_proj, up_proj) "
                "must share the same bitwidth when fused into a single GEMV kernel."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "Fused sibling projections read the same rotated input vector once and iterate over "
                "concatenated packed weight tiles with a single bit-unpacking stride. Assigning "
                "identical bitwidths and signs_in preserves FusedTrellisProjection.can_fuse() so "
                "mixed-precision allocation adds zero extra kernel launches during decode."
            ),
        },
    ),
    (
        {
            "role": "user",
            "content": (
                "Write a Python function to compute a damped positive-definite Hessian "
                "H = eps * H_all + (1 - eps) * H_routed for a sparse MoE expert."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "def blend_expert_hessian(h_all, h_routed, eps=0.01, damp=1e-4):\n"
                "    h = eps * h_all + (1.0 - eps) * h_routed\n"
                "    diag_mean = max(float(h.diagonal().mean().item()), 1e-8)\n"
                "    idx = range(h.shape[0])\n"
                "    h[idx, idx] += damp * diag_mean\n"
                "    return h\n"
            ),
        },
    ),
)


def format_calibration_chat(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    enable_thinking: bool = True,
) -> str:
    """Format chat messages with tokenizer.apply_chat_template when available, else safe ASCII fallback."""
    msg_list = [dict(m) for m in messages]
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        # Some HF tokenizers expose apply_chat_template but have chat_template=None.
        has_template = getattr(tokenizer, "chat_template", None) is not None
        if has_template or not hasattr(tokenizer, "chat_template"):
            try:
                rendered = apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=enable_thinking,
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except TypeError:
                try:
                    rendered = apply_fn(
                        msg_list,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    if isinstance(rendered, str) and rendered.strip():
                        return rendered
                except Exception:
                    pass
            except Exception:
                pass

    lines: list[str] = []
    for msg in msg_list:
        role = str(msg.get("role", "user")).strip() or "user"
        content = str(msg.get("content", "")).strip()
        lines.append(f"{role}:\n{content}\n")
    return "\n".join(lines)


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
    elif callable(tokenizer):
        try:
            out = tokenizer(text, add_special_tokens=False)
        except TypeError:
            out = tokenizer(text)
        if isinstance(out, dict) or hasattr(out, "__getitem__"):
            ids = out["input_ids"]
        else:
            ids = out
    else:
        raise TypeError("tokenizer must expose an encode() method or be callable")

    if isinstance(ids, torch.Tensor):
        return [int(x) for x in ids.reshape(-1).tolist()]
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        return [int(x) for x in ids[0]]
    return [int(x) for x in ids]


def _try_load_local_wikitext(max_chars: int = 24000) -> list[str]:
    """Load cached WikiText-2 passages strictly offline; return [] if unavailable."""
    try:
        from datasets import DownloadConfig, load_dataset
    except Exception:
        return []

    try:
        ds = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="train",
            download_config=DownloadConfig(local_files_only=True),
        )
    except Exception:
        return []

    passages: list[str] = []
    total_chars = 0
    for row in ds:
        text = str(row.get("text", "")).strip()
        if len(text) < 120 or text.startswith("="):
            continue
        passages.append(text)
        total_chars += len(text)
        if total_chars >= max_chars:
            break
    return passages


_CHATML_TURN_RE = re.compile(r"<\|im_start\|>([a-zA-Z0-9_-]+)\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL)


def _encode_chat_with_weights(
    tokenizer: Any,
    conv: Sequence[dict[str, str]],
    *,
    enable_thinking: bool,
    prompt_token_weight: float,
) -> tuple[list[int], list[float]]:
    """Encode a structured chat conversation with assistant-only token weights."""
    full_text = format_calibration_chat(tokenizer, conv, enable_thinking=enable_thinking)
    full_toks = _encode_text(tokenizer, full_text)
    if not full_toks:
        return [], []

    weights = [float(prompt_token_weight)] * len(full_toks)
    prev_len = 0
    for idx, msg in enumerate(conv):
        prefix_text = format_calibration_chat(
            tokenizer, conv[: idx + 1], enable_thinking=enable_thinking
        )
        prefix_toks = _encode_text(tokenizer, prefix_text)
        cur_len = min(len(prefix_toks), len(full_toks))
        if cur_len > prev_len:
            role = str(msg.get("role", "user")).strip().lower()
            w_val = 1.0 if role == "assistant" else float(prompt_token_weight)
            for pos in range(prev_len, cur_len):
                weights[pos] = w_val
            prev_len = cur_len
    return full_toks, weights


def _encode_chatml_text_with_weights(
    tokenizer: Any,
    text: str,
    *,
    prompt_token_weight: float,
) -> tuple[list[int], list[float]]:
    """Encode raw ChatML text with assistant turns weighted 1.0 and prompt/tool turns masked."""
    matches = list(_CHATML_TURN_RE.finditer(text))
    if not matches:
        toks = _encode_text(tokenizer, text)
        return toks, [1.0] * len(toks)

    toks: list[int] = []
    weights: list[float] = []
    for match in matches:
        role = match.group(1).strip().lower()
        seg_toks = _encode_text(tokenizer, match.group(0))
        if seg_toks:
            w_val = 1.0 if role == "assistant" else float(prompt_token_weight)
            toks.extend(seg_toks)
            weights.extend([w_val] * len(seg_toks))
    return toks, weights


def build_calibration_mixture(
    tokenizer: Any,
    seq_len: int = 512,
    n_chunks: int = 8,
    use_wikitext: bool = True,
    enable_thinking: bool = True,
    *,
    agent_mask_tokens: bool = False,
    prompt_token_weight: float = 0.0,
) -> list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]:
    """Build a multi-domain calibration batch list of shape [1, seq_len] token ID tensors.

    Mixes code (Python, Rust, SQL), math, technical prose, step-by-step reasoning, and
    chat/tool-calling transcripts (rendered via tokenizer.apply_chat_template with
    enable_thinking when supported, falling back safely to plain ASCII). If WikiText-2
    is already cached locally it is added as an extra domain; otherwise runs completely
    offline with zero network calls.

    When `agent_mask_tokens=True`, returns `(input_ids, token_weights)` pairs where
    assistant tokens in chat/agentic turns have weight 1.0 and user/system/tool prompt
    tokens receive `prompt_token_weight` (default 0.0 for assistant-only weighting).
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if n_chunks < 0:
        raise ValueError(f"n_chunks must be non-negative, got {n_chunks}")
    if float(prompt_token_weight) < 0.0:
        raise ValueError(
            f"prompt_token_weight must be non-negative, got {prompt_token_weight}"
        )
    if n_chunks == 0:
        return []

    domain_texts: dict[str, list[str]] = {
        domain: list(passages) for domain, passages in _BUILTIN_CALIBRATION_CORPUS.items()
    }
    if not agent_mask_tokens:
        templated_chats = [
            format_calibration_chat(tokenizer, conv, enable_thinking=enable_thinking)
            for conv in _BUILTIN_CHAT_CONVERSATIONS
        ]
        if templated_chats:
            domain_texts["chat"] = templated_chats + domain_texts.get("chat", [])

    if use_wikitext:
        wt_passages = _try_load_local_wikitext()
        if wt_passages:
            domain_texts["wikitext"] = wt_passages

    eos_id = getattr(tokenizer, "eos_token_id", None)
    sep = [int(eos_id)] if isinstance(eos_id, int) else []

    domain_streams: list[list[int]] = []
    domain_weight_streams: list[list[float]] = []
    for domain, passages in domain_texts.items():
        stream: list[int] = []
        w_stream: list[float] = []
        if agent_mask_tokens and domain == "chat":
            sep_w = [float(prompt_token_weight)] * len(sep)
            for conv in _BUILTIN_CHAT_CONVERSATIONS:
                toks, w_toks = _encode_chat_with_weights(
                    tokenizer,
                    conv,
                    enable_thinking=enable_thinking,
                    prompt_token_weight=float(prompt_token_weight),
                )
                if toks:
                    if stream and sep:
                        stream.extend(sep)
                        w_stream.extend(sep_w)
                    stream.extend(toks)
                    w_stream.extend(w_toks)
            for text in passages:
                toks, w_toks = _encode_chatml_text_with_weights(
                    tokenizer,
                    text,
                    prompt_token_weight=float(prompt_token_weight),
                )
                if toks:
                    if stream and sep:
                        stream.extend(sep)
                        w_stream.extend(sep_w)
                    stream.extend(toks)
                    w_stream.extend(w_toks)
        else:
            sep_w = [1.0] * len(sep)
            for text in passages:
                toks = _encode_text(tokenizer, text)
                if toks:
                    if stream and sep:
                        stream.extend(sep)
                        if agent_mask_tokens:
                            w_stream.extend(sep_w)
                    stream.extend(toks)
                    if agent_mask_tokens:
                        w_stream.extend([1.0] * len(toks))
        if stream:
            domain_streams.append(stream)
            if agent_mask_tokens:
                domain_weight_streams.append(w_stream)

    if not domain_streams:
        raise ValueError("tokenizer produced zero tokens for all calibration passages")

    n_domains = len(domain_streams)
    cursors = [0] * n_domains
    if not agent_mask_tokens:
        chunks: list[torch.Tensor] = []
        for chunk_idx in range(n_chunks):
            d_idx = chunk_idx % n_domains
            stream = domain_streams[d_idx]
            stream_len = len(stream)
            pos = cursors[d_idx]

            buf: list[int] = []
            while len(buf) < seq_len:
                take = min(seq_len - len(buf), stream_len - pos)
                buf.extend(stream[pos : pos + take])
                pos = (pos + take) % stream_len

            cursors[d_idx] = pos
            chunks.append(torch.tensor(buf, dtype=torch.long).unsqueeze(0))
        return chunks

    weighted_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for chunk_idx in range(n_chunks):
        d_idx = chunk_idx % n_domains
        stream = domain_streams[d_idx]
        w_stream = domain_weight_streams[d_idx]
        stream_len = len(stream)
        pos = cursors[d_idx]

        buf = []
        w_buf: list[float] = []
        while len(buf) < seq_len:
            take = min(seq_len - len(buf), stream_len - pos)
            buf.extend(stream[pos : pos + take])
            w_buf.extend(w_stream[pos : pos + take])
            pos = (pos + take) % stream_len

        cursors[d_idx] = pos
        weighted_chunks.append(
            (
                torch.tensor(buf, dtype=torch.long).unsqueeze(0),
                torch.tensor(w_buf, dtype=torch.float32).unsqueeze(0),
            )
        )
    return weighted_chunks
