"""Hugging Face / PyTorch model quantizer and Trellis-QLoRA patcher."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn

from ._int8 import Int8Linear
from ._policy import DEFAULT_SKIP_NAMES, RoleQuantPolicy, _set_submodule, classify_module_role
from .linear import HRQLinear, TrellisLinear, TrellisQLoRALinear
from . import quantize as _quantize_mod
from .quantize import QuantizedMatrix, load_checkpoint, resolve_hrq_format, save_checkpoint


@dataclass(slots=True)
class QuantReport:
    layers_quantized: int
    original_bytes: int
    quantized_bytes: int
    by_role: dict[str, int]
    bit_histogram: dict[int, int] | None = None

    @property
    def compression_ratio(self) -> float:
        return self.original_bytes / max(1, self.quantized_bytes)

    @property
    def avg_bpw(self) -> float:
        # Original weights counted at FP16 (2 bytes/param) baseline.
        n_params = max(1, self.original_bytes // 2)
        return (self.quantized_bytes * 8.0) / float(n_params)


MTP_SKIP_NAMES: tuple[str, ...] = (
    "mtp",
    "drafter",
    "dspark",
    "nextn",
)


def collect_hessians(
    model: nn.Module,
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    target_names: set[str],
) -> dict[str, torch.Tensor]:
    """Run forward hooks to accumulate per-layer input Hessians H = (1/N) X^T X.

    Layers that receive the exact same input tensor in a batch (e.g. q/k/v or gate/up)
    share a single Gram matrix to cut calibration memory and compute by >2x.
    """
    group_sums: dict[int, torch.Tensor] = {}
    group_counts: dict[int, int] = {}
    name_to_group: dict[str, int] = {}
    batch_ptr_to_group: dict[tuple[str, int, int], int] = {}
    cur_parent: list[str] = [""]
    cur_live_tensors: list[torch.Tensor] = []
    next_group_id = 0
    handles = []

    def make_hook(layer_name: str):
        parent_prefix = layer_name.rsplit(".", 1)[0] if "." in layer_name else ""

        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            nonlocal next_group_id
            t = inp[0].detach()
            if parent_prefix != cur_parent[0]:
                cur_parent[0] = parent_prefix
                cur_live_tensors.clear()
            key = (parent_prefix, t.data_ptr(), t.numel())
            gid = name_to_group.get(layer_name)
            if gid is None:
                existing = batch_ptr_to_group.get(key)
                if existing is not None:
                    name_to_group[layer_name] = existing
                    return
                gid = next_group_id
                next_group_id += 1
                name_to_group[layer_name] = gid
                batch_ptr_to_group[key] = gid
                cur_live_tensors.append(t)
            else:
                if batch_ptr_to_group.get(key) == gid:
                    return
                batch_ptr_to_group[key] = gid
                cur_live_tensors.append(t)

            x = t.to(torch.float32).reshape(-1, t.shape[-1])
            gram = (x.T @ x).cpu()
            if gid not in group_sums:
                group_sums[gid] = gram
                group_counts[gid] = x.shape[0]
            else:
                group_sums[gid] += gram
                group_counts[gid] += x.shape[0]
        return _hook

    for name, mod in model.named_modules():
        if name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                batch_ptr_to_group.clear()
                cur_parent[0] = ""
                cur_live_tensors.clear()
                if isinstance(batch, dict):
                    model(**batch)
                else:
                    model(batch)
    finally:
        cur_live_tensors.clear()
        for h in handles:
            h.remove()
        model.train(was_training)

    group_h: dict[int, torch.Tensor] = {}
    for gid in list(group_sums.keys()):
        t = group_sums.pop(gid)
        t.div_(float(max(1, group_counts[gid])))
        group_h[gid] = t
    return {name: group_h[gid] for name, gid in name_to_group.items() if gid in group_h}


def _collect_calibration_inputs(
    model: nn.Module,
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    target_names: set[str],
) -> tuple[dict[str, int], dict[int, list[torch.Tensor]], dict[int, int]]:
    """Collect compact per-sibling-group input activations on CPU for on-the-fly Hessian formation."""
    group_chunks: dict[int, list[torch.Tensor]] = {}
    name_to_group: dict[str, int] = {}
    batch_ptr_to_group: dict[tuple[str, int, int], int] = {}
    cur_parent: list[str] = [""]
    cur_live_tensors: list[torch.Tensor] = []
    next_group_id = 0
    handles = []

    def make_hook(layer_name: str):
        parent_prefix = layer_name.rsplit(".", 1)[0] if "." in layer_name else ""

        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            nonlocal next_group_id
            t = inp[0].detach()
            if parent_prefix != cur_parent[0]:
                cur_parent[0] = parent_prefix
                cur_live_tensors.clear()
            key = (parent_prefix, t.data_ptr(), t.numel())
            gid = name_to_group.get(layer_name)
            if gid is None:
                existing = batch_ptr_to_group.get(key)
                if existing is not None:
                    name_to_group[layer_name] = existing
                    return
                gid = next_group_id
                next_group_id += 1
                name_to_group[layer_name] = gid
                batch_ptr_to_group[key] = gid
                cur_live_tensors.append(t)
            else:
                if batch_ptr_to_group.get(key) == gid:
                    return
                batch_ptr_to_group[key] = gid
                cur_live_tensors.append(t)

            x_cpu = t.reshape(-1, t.shape[-1]).to(device="cpu", non_blocking=False).clone()
            group_chunks.setdefault(gid, []).append(x_cpu)

        return _hook

    for name, mod in model.named_modules():
        if name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(name)))

    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                batch_ptr_to_group.clear()
                cur_parent[0] = ""
                cur_live_tensors.clear()
                b_dev = _move_nested(batch, model_dev)
                if isinstance(b_dev, dict):
                    model(**b_dev)
                else:
                    model(b_dev)
    finally:
        cur_live_tensors.clear()
        for h in handles:
            h.remove()
        model.train(was_training)

    ref_counts: dict[int, int] = {}
    for gid in name_to_group.values():
        ref_counts[gid] = ref_counts.get(gid, 0) + 1
    return name_to_group, group_chunks, ref_counts


def _collect_hessian_diags(
    model: nn.Module,
    calibration_batches: Iterable[Any],
    target_names: set[str],
) -> dict[str, torch.Tensor]:
    """Accumulate per-layer input Hessian diagonals (1/N) sum(x^2) on device without buffering activations."""
    diag_sums: dict[str, torch.Tensor] = {}
    diag_counts: dict[str, int] = {}
    handles: list[Any] = []

    def make_hook(name: str):
        def _hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            x = inp[0].detach()
            if x.ndim < 2:
                return
            x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.float32)
            sq = (x2d * x2d).sum(dim=0)
            if name not in diag_sums:
                diag_sums[name] = sq
                diag_counts[name] = int(x2d.shape[0])
            else:
                diag_sums[name].add_(sq)
                diag_counts[name] += int(x2d.shape[0])

        return _hook

    for name, mod in model.named_modules():
        if name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(name)))

    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                b_dev = _move_nested(batch, model_dev)
                if isinstance(b_dev, dict):
                    model(**b_dev)
                else:
                    model(b_dev)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return {
        name: (s / float(max(1, diag_counts.get(name, 1)))).cpu()
        for name, s in diag_sums.items()
    }


def _collect_output_grad_cov(
    model: nn.Module,
    calibration_batches: Iterable[Any],
    target_names: set[str],
) -> dict[str, torch.Tensor]:
    """Collect per-layer output-gradient covariance diag(H_G) = (1/N) sum(g_y^2) via 1 backward pass."""
    grad_sums: dict[str, torch.Tensor] = {}
    grad_counts: dict[str, int] = {}
    handles: list[Any] = []

    def make_tensor_hook(name: str):
        def _hook(grad_out: torch.Tensor) -> None:
            if not isinstance(grad_out, torch.Tensor) or grad_out.ndim < 2:
                return
            g2d = grad_out.detach().reshape(-1, grad_out.shape[-1]).to(dtype=torch.float32)
            sq = (g2d * g2d).sum(dim=0).cpu()
            if name not in grad_sums:
                grad_sums[name] = sq
                grad_counts[name] = int(g2d.shape[0])
            else:
                grad_sums[name].add_(sq)
                grad_counts[name] += int(g2d.shape[0])

        return _hook

    def make_fwd_hook(name: str):
        bwd_fn = make_tensor_hook(name)

        def _fwd(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                if not out.requires_grad:
                    out = out.requires_grad_(True)
                out.register_hook(bwd_fn)
                return out
            return out

        return _fwd

    def _embed_fwd_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and out.is_floating_point() and not out.requires_grad:
            return out.requires_grad_(True)
        return out

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            handles.append(mod.register_forward_hook(_embed_fwd_hook))
        elif name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_fwd_hook(name)))

    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    enabled_gc = False
    if not was_gc and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled_gc = True
        except Exception:
            try:
                model.gradient_checkpointing_enable()
                enabled_gc = True
            except Exception:
                pass
    model.eval()
    try:
        for batch in calibration_batches:
            b_dev = _move_nested(batch, model_dev)
            if isinstance(b_dev, dict):
                input_ids = b_dev.get("input_ids")
                kw = dict(b_dev)
                kw.setdefault("use_cache", False)
                try:
                    out = model(**kw)
                except TypeError:
                    out = model(**b_dev)
            else:
                input_ids = b_dev if isinstance(b_dev, torch.Tensor) else None
                out = model(b_dev)
            logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
            if not isinstance(logits, torch.Tensor) or not logits.requires_grad:
                continue
            if input_ids is not None and logits.ndim == 3 and logits.shape[1] >= 2:
                shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
                shift_labels = input_ids[:, 1:].reshape(-1).long()
                loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels)
            else:
                loss = (logits.float() ** 2).mean()
            loss.backward()
            del out, logits, loss
    finally:
        if enabled_gc and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        for h in handles:
            h.remove()
        for p, rg in saved_req_grad:
            p.requires_grad_(rg)
        model.train(was_training)

    return {
        name: (s / float(max(1, grad_counts.get(name, 1)))).cpu()
        for name, s in grad_sums.items()
    }


def collect_yaqa_kl_hessians(
    model: nn.Module,
    calibration_batches: Iterable[Any],
    target_names: set[str],
    *,
    top_k_logits: int = 64,
    fastkron_rank: int = 0,
    block_size: int = 128,
    n_probes: int = 1,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Collect YAQA full-model KL-divergence Fisher output Hessians with FastKron O(m+n) sketches.

    Uses unbiased softmax-Fisher Hutchinson probes g ~ N(0, diag(p) - p p^T) on top-k logits
    (avoiding ground-truth label bias) and stores per-layer PSD sketches in O(m * B) block-diagonal
    form (fastkron_rank == 0) or O(m * r) low-rank factor form (fastkron_rank > 0).
    """
    diag_sums: dict[str, torch.Tensor] = {}
    block_sums: dict[str, torch.Tensor] = {}
    lr_sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles: list[Any] = []
    use_low_rank = int(fastkron_rank) > 0
    blk_sz_cfg = max(1, int(block_size))
    rank_cfg = max(1, int(fastkron_rank)) if use_low_rank else 0
    gen_cpu = torch.Generator(device="cpu")
    gen_cpu.manual_seed(int(seed))

    def make_tensor_hook(name: str):
        def _hook(grad_out: torch.Tensor) -> None:
            if not isinstance(grad_out, torch.Tensor) or grad_out.ndim < 2:
                return
            g2d = grad_out.detach().reshape(-1, grad_out.shape[-1]).to(dtype=torch.float32)
            n_tok, out_dim = int(g2d.shape[0]), int(g2d.shape[1])
            sq = (g2d * g2d).sum(dim=0).cpu()
            if name not in diag_sums:
                diag_sums[name] = sq
                counts[name] = n_tok
            else:
                diag_sums[name].add_(sq)
                counts[name] += n_tok

            if use_low_rank:
                r = min(rank_cfg, out_dim)
                # Rademacher projection R in {-1/sqrt(r), +1/sqrt(r)} satisfies E[R R^T] = I.
                r_mat = (
                    torch.randint(0, 2, (n_tok, r), generator=gen_cpu, dtype=torch.int8)
                    .to(device=g2d.device, dtype=torch.float32)
                    .mul_(2.0)
                    .sub_(1.0)
                    .mul_(1.0 / math.sqrt(float(r)))
                )
                proj = (g2d.T @ r_mat).cpu()  # [out_dim, r]
                if name not in lr_sums:
                    lr_sums[name] = proj
                else:
                    lr_sums[name].add_(proj)
            else:
                b = min(blk_sz_cfg, out_dim)
                n_blk = (out_dim + b - 1) // b
                padded_dim = n_blk * b
                if padded_dim > out_dim:
                    g_pad = torch.cat(
                        [g2d, torch.zeros((n_tok, padded_dim - out_dim), dtype=torch.float32, device=g2d.device)],
                        dim=1,
                    )
                else:
                    g_pad = g2d
                g_blk = g_pad.view(n_tok, n_blk, b)
                blk_gram = torch.einsum("nbi,nbj->bij", g_blk, g_blk).cpu()
                if name not in block_sums:
                    block_sums[name] = blk_gram
                else:
                    block_sums[name].add_(blk_gram)

        return _hook

    def make_fwd_hook(name: str):
        bwd_fn = make_tensor_hook(name)

        def _fwd(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                if not out.requires_grad:
                    out = out.requires_grad_(True)
                out.register_hook(bwd_fn)
                return out
            return out

        return _fwd

    def _embed_fwd_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and out.is_floating_point() and not out.requires_grad:
            return out.requires_grad_(True)
        return out

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            handles.append(mod.register_forward_hook(_embed_fwd_hook))
        elif name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_fwd_hook(name)))

    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    enabled_gc = False
    if not was_gc and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled_gc = True
        except Exception:
            try:
                model.gradient_checkpointing_enable()
                enabled_gc = True
            except Exception:
                pass
    model.eval()
    probes = max(1, int(n_probes))
    try:
        for batch in calibration_batches:
            b_dev = _move_nested(batch, model_dev)
            for _ in range(probes):
                if isinstance(b_dev, dict):
                    kw = dict(b_dev)
                    kw.setdefault("use_cache", False)
                    try:
                        out = model(**kw)
                    except TypeError:
                        out = model(**b_dev)
                else:
                    out = model(b_dev)
                logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
                if not isinstance(logits, torch.Tensor) or not logits.requires_grad:
                    continue
                logits2d = logits.reshape(-1, logits.shape[-1]).float()
                vocab = int(logits2d.shape[-1])
                if top_k_logits > 0 and top_k_logits < vocab:
                    probe_logits, _ = torch.topk(logits2d, k=int(top_k_logits), dim=-1)
                else:
                    probe_logits = logits2d
                probs = torch.softmax(probe_logits.detach(), dim=-1)
                z = (
                    torch.randint(0, 2, probe_logits.shape, generator=gen_cpu, dtype=torch.int8)
                    .to(device=probs.device, dtype=torch.float32)
                    .mul_(2.0)
                    .sub_(1.0)
                )
                v = torch.sqrt(probs.clamp_min(0.0)) * z
                g_kl = v - probs * v.sum(dim=-1, keepdim=True)
                loss = (probe_logits * g_kl.detach()).sum()
                loss.backward()
                del out, logits, logits2d, probe_logits, probs, z, v, g_kl, loss
    finally:
        if enabled_gc and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        for h in handles:
            h.remove()
        for p, rg in saved_req_grad:
            p.requires_grad_(rg)
        model.train(was_training)

    result: dict[str, dict[str, torch.Tensor]] = {}
    for name, d_sum in diag_sums.items():
        denom = float(max(1, counts.get(name, 1)))
        entry: dict[str, torch.Tensor] = {
            "diag": (d_sum / denom).cpu().clamp_min(0.0),
        }
        if use_low_rank and name in lr_sums:
            entry["low_rank"] = (lr_sums[name] / math.sqrt(denom)).cpu()
        elif name in block_sums:
            blk = (block_sums[name] / denom).cpu()
            entry["blocks"] = 0.5 * (blk + blk.transpose(-1, -2))
        result[name] = entry
    return result


def _materialize_hessian(chunks: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Compute H = (1/N) X^T X on the target device directly from compact activation chunks."""
    d_in = chunks[0].shape[-1]
    dev = device if device.type == "cuda" else torch.device("cpu")
    try:
        h_sum = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
        n_tok = 0
        for ch in chunks:
            x = ch.to(device=dev, dtype=torch.float32)
            h_sum.addmm_(x.T, x)
            n_tok += x.shape[0]
            del x
        h_sum.div_(float(max(1, n_tok)))
        return h_sum
    except RuntimeError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        h_sum = torch.zeros((d_in, d_in), dtype=torch.float32)
        n_tok = 0
        for ch in chunks:
            x = ch.to(dtype=torch.float32)
            h_sum.addmm_(x.T, x)
            n_tok += x.shape[0]
        h_sum.div_(float(max(1, n_tok)))
        return h_sum


def _hessian_diag_from_chunks(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Compute diag(H) = (1/N) sum_i x_i^2 directly from compact activation chunks."""
    d_in = chunks[0].shape[-1]
    diag = torch.zeros(d_in, dtype=torch.float32)
    n_tok = 0
    for ch in chunks:
        x = ch.to(dtype=torch.float32)
        diag += (x * x).sum(dim=0)
        n_tok += x.shape[0]
    diag.div_(float(max(1, n_tok)))
    return diag


TOWER_SKIP_NAMES: tuple[str, ...] = (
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
)

_QKV_SIBLINGS: frozenset[str] = frozenset(("q_proj", "k_proj", "v_proj"))
_GATE_UP_SIBLINGS: frozenset[str] = frozenset(("gate_proj", "up_proj"))
_GDN_QKVZ_SIBLINGS: frozenset[str] = frozenset(("in_proj_qkv", "in_proj_z"))


def _sibling_seed_key(name: str) -> tuple[str, str] | None:
    """Group sibling projections sharing identical inputs so they receive one signs_in seed."""
    if "." in name:
        parent, leaf = name.rsplit(".", 1)
    else:
        parent, leaf = "", name
    if leaf in _QKV_SIBLINGS:
        return (parent, "qkv")
    if leaf in _GATE_UP_SIBLINGS:
        return (parent, "gate_up")
    if leaf in _GDN_QKVZ_SIBLINGS:
        return (parent, "gdn_qkvz")
    return None


def harmonize_in_proj_qkvz_scales(
    weight: torch.Tensor,
    qkvz_splits: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equalize RMS magnitudes across fused GDN in_proj_qkvz sub-blocks before quantization.

    Fused in_proj_qkvz projections exhibit large scale disparities between qkv and z
    slices. This helper normalizes each sub-block to the geometric-mean RMS and returns
    (harmonized_weight, svh) such that harmonized_weight * svh.unsqueeze(1) == weight.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    splits = [int(s) for s in qkvz_splits]
    if not splits or any(s <= 0 for s in splits):
        raise ValueError(f"qkvz_splits must contain positive integers, got {qkvz_splits!r}")
    out_features = int(weight.shape[0])
    if sum(splits) != out_features:
        raise ValueError(
            f"sum(qkvz_splits)={sum(splits)} does not match weight.shape[0]={out_features}"
        )

    w_f32 = weight.detach().to(torch.float32)
    block_rms: list[torch.Tensor] = []
    off = 0
    for sz in splits:
        sub = w_f32[off : off + sz]
        rms = sub.pow(2).mean().sqrt().clamp(min=1e-8)
        block_rms.append(rms)
        off += sz

    rms_vec = torch.stack(block_rms)
    target_rms = torch.exp(rms_vec.log().mean()).clamp(min=1e-8)

    w_norm = torch.empty_like(w_f32)
    svh = torch.empty((out_features,), dtype=torch.float32, device=weight.device)
    off = 0
    for sz, rms in zip(splits, block_rms):
        scale = rms / target_rms
        w_norm[off : off + sz] = w_f32[off : off + sz] / scale
        svh[off : off + sz] = scale
        off += sz
    return w_norm.to(dtype=weight.dtype), svh


def _materialize_gptaq_cross_hessian(
    fp_chunks: list[torch.Tensor],
    q_chunks: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute asymmetric GPTAQ cross-Hessian dX_X = (1/N) (X_fp - X_q)^T X_q."""
    d_in = q_chunks[0].shape[-1]
    dev = device if device.type == "cuda" else torch.device("cpu")
    try:
        cross = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
        n_tok = 0
        for ch_fp, ch_q in zip(fp_chunks, q_chunks):
            xf = ch_fp.to(device=dev, dtype=torch.float32)
            xq = ch_q.to(device=dev, dtype=torch.float32)
            cross.addmm_((xf - xq).T, xq)
            n_tok += int(xq.shape[0])
            del xf, xq
        cross.div_(float(max(1, n_tok)))
        return cross
    except RuntimeError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        cross = torch.zeros((d_in, d_in), dtype=torch.float32)
        n_tok = 0
        for ch_fp, ch_q in zip(fp_chunks, q_chunks):
            xf = ch_fp.to(dtype=torch.float32)
            xq = ch_q.to(dtype=torch.float32)
            cross.addmm_((xf - xq).T, xq)
            n_tok += int(xq.shape[0])
        cross.div_(float(max(1, n_tok)))
        return cross


def _find_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList] | None:
    """Locate the ordered decoder block list and its dotted prefix on common HF models."""
    inner = getattr(model, "model", None)
    if inner is not None:
        layers = getattr(inner, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return "model.layers", layers
        dec = getattr(inner, "decoder", None)
        if dec is not None:
            layers = getattr(dec, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return "model.decoder.layers", layers
    layers = getattr(model, "layers", None)
    if isinstance(layers, nn.ModuleList) and len(layers) > 0:
        return "layers", layers
    transformer = getattr(model, "transformer", None)
    if transformer is not None:
        h = getattr(transformer, "h", None)
        if isinstance(h, nn.ModuleList) and len(h) > 0:
            return "transformer.h", h
    return None


def _move_nested(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if isinstance(obj, tuple):
        return tuple(_move_nested(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_nested(v, device) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_nested(v, device) for k, v in obj.items()}
    return obj


def _capture_decoder_layer_io(
    model: nn.Module,
    layers: nn.ModuleList,
    calibration_batches: Sequence[dict[str, torch.Tensor] | torch.Tensor],
) -> tuple[list[torch.Tensor], list[bool], list[list[tuple[tuple[Any, ...], dict[str, Any]]]]]:
    """Run one teacher pass to capture layer-0 hidden states and per-layer auxiliary kwargs."""
    n_layers = len(layers)
    layer0_inputs: list[torch.Tensor] = []
    layer0_passed_as_kw: list[bool] = []
    layer_aux: list[list[tuple[tuple[Any, ...], dict[str, Any]]]] = [[] for _ in range(n_layers)]
    handles = []

    def _make_pre_hook(layer_idx: int):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            passed_kw = len(args) == 0 and "hidden_states" in kwargs
            if layer_idx == 0:
                h = kwargs["hidden_states"] if passed_kw else args[0]
                layer0_inputs.append(h.detach().cpu().clone())
                layer0_passed_as_kw.append(passed_kw)
            extra_args = () if passed_kw else tuple(
                a.detach().cpu().clone() if isinstance(a, torch.Tensor) else a for a in args[1:]
            )
            extra_kwargs: dict[str, Any] = {}
            for k, v in kwargs.items():
                if k in ("hidden_states", "past_key_values", "past_key_value"):
                    continue
                if k == "use_cache":
                    extra_kwargs[k] = False
                else:
                    extra_kwargs[k] = _move_nested(v, torch.device("cpu"))
            layer_aux[layer_idx].append((extra_args, extra_kwargs))

        return _pre_hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(_make_pre_hook(idx), with_kwargs=True))

    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                batch_dev = _move_nested(batch, model_dev)
                if isinstance(batch_dev, dict):
                    model(**batch_dev)
                else:
                    model(batch_dev)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return layer0_inputs, layer0_passed_as_kw, layer_aux


def _run_decoder_block(
    block: nn.Module,
    block_inputs: list[torch.Tensor],
    passed_as_kw: list[bool],
    aux_list: list[tuple[tuple[Any, ...], dict[str, Any]]],
    hook_targets: dict[str, nn.Linear] | None = None,
    *,
    return_outputs: bool = True,
    keep_acts_on_device: bool = False,
) -> tuple[list[torch.Tensor], dict[str, list[torch.Tensor]]]:
    """Run a single decoder block across calibration batches, optionally capturing linear inputs."""
    block_dev = next(block.parameters()).device if any(True for _ in block.parameters()) else torch.device("cpu")
    acts: dict[str, list[torch.Tensor]] = {name: [] for name in (hook_targets or ())}
    handles = []
    batch_seen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    if hook_targets:
        def _make_hook(lname: str):
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                inp_t = inp[0]
                key = id(inp_t)
                entry = batch_seen.get(key)
                if entry is None:
                    flat = inp_t.detach().reshape(-1, inp_t.shape[-1])
                    if keep_acts_on_device and block_dev.type == "cuda":
                        cached = flat.clone()
                    else:
                        cached = flat.to(device="cpu", non_blocking=False)
                    # Hold a reference to inp_t until batch_seen.clear() so neither
                    # id(inp_t) nor its underlying storage can be recycled mid-block.
                    batch_seen[key] = (inp_t, cached)
                else:
                    cached = entry[1]
                acts[lname].append(cached)

            return _hook

        for lname, mod in hook_targets.items():
            handles.append(mod.register_forward_hook(_make_hook(lname)))

    outputs: list[torch.Tensor] = []
    was_training = block.training
    block.eval()
    try:
        with torch.no_grad():
            for h_cpu, as_kw, (extra_args, extra_kwargs) in zip(block_inputs, passed_as_kw, aux_list):
                batch_seen.clear()
                h_dev = h_cpu.to(device=block_dev)
                args_dev = _move_nested(extra_args, block_dev)
                kwargs_dev = _move_nested(extra_kwargs, block_dev)
                if as_kw:
                    out = block(hidden_states=h_dev, **kwargs_dev)
                else:
                    out = block(h_dev, *args_dev, **kwargs_dev)
                if return_outputs:
                    out_h = out[0] if isinstance(out, tuple) else out
                    outputs.append(out_h.detach().cpu())
    finally:
        batch_seen.clear()
        for h in handles:
            h.remove()
        block.train(was_training)

    return outputs, acts


def _quantize_trellis_with_optional_gptaq(
    lin: nn.Linear,
    *,
    bits: int,
    trellis_depth: int,
    mode: str,
    hessian: torch.Tensor | None,
    dX_X: torch.Tensor | None,
    beam_width: int,
    seed: int,
    role: str,
    compute_mode: str,
    auto_svh: bool = False,
    subspace_dim: int | None = None,
    h_out: torch.Tensor | None = None,
    jarq_iters: int = 1,
    grad_w: torch.Tensor | None = None,
    tr_alpha: float = 0.25,
) -> TrellisLinear:
    """Quantize an nn.Linear to TrellisLinear, forwarding dX_X, svh, h_out, jarq_iters, grad_w, and subspace_dim."""
    input_rotated = bool(getattr(lin, "input_already_rotated", False))
    svh_np = None
    if auto_svh and lin.weight.shape[0] >= 256:
        svh_fn = getattr(_quantize_mod, "compute_svh_scales", None)
        if callable(svh_fn):
            svh_np = svh_fn(lin.weight.data, h_out=h_out)

    if mode == "ldlq" and hessian is not None:
        ldlq_fn = getattr(_quantize_mod, "quantize_matrix_ldlq", None)
        if callable(ldlq_fn):
            sig = inspect.signature(ldlq_fn)
            params = sig.parameters
            dx_key = next((k for k in ("dX_X", "dx_x", "delta_h") if k in params), None)
            call_kw: dict[str, Any] = {
                "bits": bits,
                "trellis_depth": trellis_depth,
                "hessian": hessian,
                "beam_width": beam_width,
                "seed": seed,
                "role": role,
                "curvature_weight": False,
                "skip_input_rotation": input_rotated,
                "svh": svh_np,
                "subspace_dim": subspace_dim,
                "h_out": h_out,
                "jarq_iters": jarq_iters,
                "grad_w": grad_w,
                "tr_alpha": tr_alpha,
            }
            if dX_X is not None and dx_key is not None:
                call_kw[dx_key] = dX_X
            filtered_kw = {k: v for k, v in call_kw.items() if k in params}
            qm = ldlq_fn(lin.weight.data, **filtered_kw)
            return TrellisLinear(
                qm,
                bias=lin.bias,
                compute_mode=compute_mode,
                input_already_rotated=input_rotated,
                svh=qm.svh,
            )

        qm_sig = inspect.signature(_quantize_mod.quantize_matrix)
        qm_params = qm_sig.parameters
        dx_key = next((k for k in ("dX_X", "dx_x", "delta_h") if k in qm_params), None)
        extra_kw: dict[str, Any] = {}
        if dX_X is not None and dx_key is not None:
            extra_kw[dx_key] = dX_X
        if "svh" in qm_params:
            extra_kw["svh"] = svh_np
        if "subspace_dim" in qm_params:
            extra_kw["subspace_dim"] = subspace_dim
        if "h_out" in qm_params and h_out is not None:
            extra_kw["h_out"] = h_out
        if "jarq_iters" in qm_params:
            extra_kw["jarq_iters"] = jarq_iters
        if "grad_w" in qm_params and grad_w is not None:
            extra_kw["grad_w"] = grad_w
            if "tr_alpha" in qm_params:
                extra_kw["tr_alpha"] = tr_alpha
        qm = _quantize_mod.quantize_matrix(
            lin.weight.data,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
            skip_input_rotation=input_rotated,
            **extra_kw,
        )
        return TrellisLinear(
            qm,
            bias=lin.bias,
            compute_mode=compute_mode,
            input_already_rotated=input_rotated,
            svh=qm.svh,
        )

    return TrellisLinear.from_linear(
        lin,
        bits=bits,
        trellis_depth=trellis_depth,
        mode=mode,
        hessian=hessian,
        beam_width=beam_width,
        seed=seed,
        role=role,
        compute_mode=compute_mode,
        input_already_rotated=input_rotated,
        subspace_dim=subspace_dim,
        svh=torch.from_numpy(svh_np) if svh_np is not None else None,
    )


def quantize_model(
    model: nn.Module,
    policy: RoleQuantPolicy | None = None,
    mode: str = "mse",
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor] | None = None,
    skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    layer_filter: Callable[[str], bool] | None = None,
    seed: int = 0,
    verbose: bool = False,
    target_bpw: float | None = None,
    double_hadamard: bool = False,
    min_bits: int = 2,
    max_bits: int = 4,
    quantize_towers: bool = False,
    tower_bits: int = 4,
    lm_head_mode: str = "skip",
    codec: str = "cptc",
    bits: int | float | None = None,
    lm_head_bits: int | float | None = None,
    hrq_fmt: int | None = None,
    sequential: bool = False,
    gptaq: bool = False,
    banded_top_k: int | None = None,
    auto_svh: bool = False,
    subspace_dim: int | None = None,
    awq_mlp_smooth: bool = False,
    kronq_h_out: bool = False,
    jarq_iters: int = 1,
    g2ptq_alpha: float = 0.0,
    yaqa_kl_hessian: bool = False,
    yaqa_fastkron_rank: int = 0,
) -> QuantReport:
    """Replace eligible nn.Linear layers in-place using CPTC-TQIR, HRQ, or INT8.

    Vision/audio/MTP/drafter towers are preserved in BF16/FP16 by default. Set
    quantize_towers=True to quantize tower linear layers at tower_bits (default 4).
    When target_bpw is specified, per-layer bitwidths are allocated dynamically via
    sensitivity-weighted marginal distortion per byte (mate.sensitivity).
    When double_hadamard=True, layers use DoubleHadamardTrellisLinear (U W V^T).
    Set codec="hrq" (or "hrq25", "hrq_bp2b", "hrq_pair2b") with bits=2|2.5|3|4
    and optional lm_head_bits=4 to quantize layers into HRQLinear.
    Set lm_head_mode to "nf12", "trellis4", "trellis5", "trellis6", "int8", or
    "banded" to also compress lm_head (default "skip" leaves lm_head untouched).
    Set sequential=True (and optionally gptaq=True) with calibration_batches to
    propagate teacher X_fp and quantized X_q layer-by-layer through decoder blocks.
    """
    if lm_head_mode not in ("skip", "nf12", "trellis4", "trellis5", "trellis6", "int8", "banded"):
        raise ValueError(
            "lm_head_mode must be 'skip', 'nf12', 'trellis4', 'trellis5', 'trellis6', "
            f"'int8', or 'banded', got {lm_head_mode!r}"
        )
    codec_norm = codec.strip().lower()
    use_hrq = codec_norm.startswith("hrq") or hrq_fmt is not None
    if use_hrq:
        # Validate HRQ format specification up front.
        resolve_hrq_format(
            codec=codec,
            bits=bits if bits is not None else (policy.dense_bits if policy else 3),
            hrq_fmt=hrq_fmt,
        )
    pol = policy or RoleQuantPolicy()
    eff_skip = (
        tuple(s for s in skip_names if s not in TOWER_SKIP_NAMES)
        if quantize_towers
        else skip_names
    )
    targets: list[tuple[str, str]] = []
    tower_layers: set[str] = set()
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in eff_skip):
            continue
        if layer_filter is not None and not layer_filter(name):
            continue
        role = classify_module_role(name)
        if role == "head":
            continue
        if quantize_towers and any(t in name for t in TOWER_SKIP_NAMES):
            tower_layers.add(name)
        targets.append((name, role))

    need_batch_list = (
        calibration_batches is not None
        and (lm_head_mode == "banded" or sequential or gptaq or yaqa_kl_hessian)
    )
    cal_batches = list(calibration_batches) if need_batch_list else calibration_batches
    use_sequential = bool(sequential or gptaq) and cal_batches is not None and len(targets) > 0
    decoder_info = _find_decoder_layers(model) if use_sequential else None
    if decoder_info is None:
        use_sequential = False

    name_to_group: dict[str, int] = {}
    group_chunks: dict[int, list[torch.Tensor]] = {}
    group_refs: dict[int, int] = {}
    seq_hess_diags: dict[str, torch.Tensor] | None = None
    if mode == "ldlq" and not use_sequential and cal_batches is not None:
        t_h0 = time.perf_counter()
        name_to_group, group_chunks, group_refs = _collect_calibration_inputs(
            model, cal_batches, {n for n, _ in targets}
        )
        if verbose:
            act_mb = sum(c.numel() * c.element_size() for cs in group_chunks.values() for c in cs) / (1024 * 1024)
            print(
                f"  collected calibration inputs for {len(name_to_group)} layers "
                f"({len(group_chunks)} unique groups, {act_mb:.1f} MB) "
                f"in {time.perf_counter() - t_h0:.1f}s",
                flush=True,
            )
    elif use_sequential and target_bpw is not None and cal_batches is not None:
        t_h0 = time.perf_counter()
        sens_batches = cal_batches[:8] if len(cal_batches) > 8 else cal_batches
        seq_hess_diags = _collect_hessian_diags(
            model, sens_batches, {n for n, _ in targets}
        )
        if verbose:
            print(
                f"  collected streaming Hessian diags for {len(seq_hess_diags)} layers "
                f"({len(sens_batches)} batches) in {time.perf_counter() - t_h0:.1f}s",
                flush=True,
            )

    h_out_diags: dict[str, torch.Tensor] = {}
    yaqa_h_g: dict[str, torch.Tensor] = {}
    if yaqa_kl_hessian and cal_batches is not None and targets:
        t_hg0 = time.perf_counter()
        hg_batches = cal_batches[:8] if (isinstance(cal_batches, list) and len(cal_batches) > 8) else cal_batches
        yaqa_map = collect_yaqa_kl_hessians(
            model,
            hg_batches,
            {n for n, _ in targets},
            fastkron_rank=yaqa_fastkron_rank,
            block_size=subspace_dim if subspace_dim is not None else 128,
            seed=seed,
        )
        for k_name, entry in yaqa_map.items():
            h_out_diags[k_name] = entry["diag"]
            if "blocks" in entry:
                yaqa_h_g[k_name] = entry["blocks"]
            else:
                yaqa_h_g[k_name] = entry["diag"]
        if verbose:
            print(
                f"  collected YAQA KL-Hessians + FastKron sketches for {len(h_out_diags)} layers "
                f"in {time.perf_counter() - t_hg0:.1f}s",
                flush=True,
            )
    elif kronq_h_out and cal_batches is not None and targets:
        t_hg0 = time.perf_counter()
        hg_batches = cal_batches[:8] if (isinstance(cal_batches, list) and len(cal_batches) > 8) else cal_batches
        h_out_diags = _collect_output_grad_cov(model, hg_batches, {n for n, _ in targets})
        if verbose:
            print(
                f"  collected KronQ output-gradient cov diag(H_G) for {len(h_out_diags)} layers "
                f"in {time.perf_counter() - t_hg0:.1f}s",
                flush=True,
            )

    bits_by_layer: dict[str, int] | None = None
    bit_histogram: dict[int, int] | None = None
    if target_bpw is not None and targets:
        from .sensitivity import LayerSpec, _extract_layer_index, allocate_mixed_precision, score_layer_sensitivity

        group_diags: dict[int, torch.Tensor] = {}
        for gid, chs in group_chunks.items():
            group_diags[gid] = _hessian_diag_from_chunks(chs)

        max_idx = -1
        for name, _ in targets:
            idx_l = _extract_layer_index(name)
            if idx_l is not None and idx_l > max_idx:
                max_idx = idx_l
        total_layers = (max_idx + 1) if max_idx >= 0 else None

        plan_h_out_diags: dict[str, torch.Tensor] = {}
        if h_out_diags:
            layer_means: list[float] = []
            for hg in h_out_diags.values():
                if hg.ndim >= 2:
                    m = float(hg.diagonal().float().clamp(min=0.0).mean().item())
                else:
                    m = float(hg.reshape(-1).float().clamp(min=0.0).mean().item())
                if m > 0.0:
                    layer_means.append(m)
            if layer_means:
                layer_means.sort()
                med_mean = layer_means[len(layer_means) // 2]
                for name_k, hg in h_out_diags.items():
                    hg_1d = hg.diagonal() if hg.ndim >= 2 else hg.reshape(-1)
                    hg_pos = hg_1d.float().clamp(min=0.0)
                    m = float(hg_pos.mean().item())
                    if m > 0.0 and med_mean > 0.0:
                        damped_mean = max(0.4, min(3.0, (m / med_mean) ** 0.35))
                        plan_h_out_diags[name_k] = hg_pos * (damped_mean / m)
                    else:
                        plan_h_out_diags[name_k] = hg_pos

        specs: list[LayerSpec] = []
        for name, role in targets:
            if role == "shared_expert" and pol.shared_expert_bits >= 8:
                continue
            lin = model.get_submodule(name)
            assert isinstance(lin, nn.Linear)
            if seq_hess_diags is not None:
                h_diag = seq_hess_diags.get(name)
            else:
                gid = name_to_group.get(name)
                h_diag = group_diags.get(gid) if gid is not None else None
            sens = score_layer_sensitivity(
                name=name,
                weight=lin.weight,
                role=role,
                hessian_diag=h_diag,
                total_layers=total_layers,
                h_out_diag=plan_h_out_diags.get(name),
            )
            specs.append(
                LayerSpec(
                    name=name,
                    out_features=lin.out_features,
                    in_features=lin.in_features,
                    role=role,
                    sensitivity=sens,
                )
            )
        del group_diags
        del plan_h_out_diags
        seq_hess_diags = None
        cand_bits = tuple(range(max(2, int(min_bits)), max(int(min_bits), int(max_bits)) + 1))
        plan = allocate_mixed_precision(
            specs,
            target_bpw=target_bpw,
            candidate_bits=cand_bits,
            min_bits=min_bits,
            max_bits=max_bits,
            fusion_groups=True,
        )
        bits_by_layer = plan.bits_by_layer
        bit_histogram = dict(plan.bit_histogram)
        if verbose:
            print(
                f"  mixed-precision plan: target={target_bpw:.2f} bpw, "
                f"expected={plan.expected_bpw:.3f} bpw, hist={bit_histogram}",
                flush=True,
            )

    double_cls = None
    if double_hadamard:
        from .double_hadamard import DoubleHadamardTrellisLinear

        double_cls = DoubleHadamardTrellisLinear

    orig_bytes = 0
    quant_bytes = 0
    by_role: dict[str, int] = {}
    t_q0 = time.perf_counter()
    n_total = len(targets)
    log_every = max(1, n_total // 10)
    cached_gid: int | None = None
    cached_hess: torch.Tensor | None = None

    first_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    offload_cuda = first_dev.type == "cuda" and n_total >= 32 and not use_sequential
    if offload_cuda:
        model.to("cpu")
        torch.cuda.empty_cache()

    sibling_seeds: dict[tuple[str, str], int] = {}
    quantized_so_far = 0

    def _quantize_one_target(
        idx_pos: int,
        name: str,
        role: str,
        hess: torch.Tensor | None,
        dx_x: torch.Tensor | None = None,
        grad_w: torch.Tensor | None = None,
    ) -> None:
        nonlocal orig_bytes, quant_bytes, quantized_so_far
        lin = model.get_submodule(name)
        assert isinstance(lin, nn.Linear)
        # Measure FP16 baseline bytes (2 bytes/param) matching standard LLM serving.
        orig_bytes += lin.weight.numel() * 2
        orig_dev = first_dev if offload_cuda else lin.weight.device
        by_role[role] = by_role.get(role, 0) + 1

        sib_key = _sibling_seed_key(name)
        if sib_key is not None:
            layer_seed = sibling_seeds.setdefault(sib_key, seed + idx_pos)
        else:
            layer_seed = seed + idx_pos

        if (role == "shared_expert" and pol.shared_expert_bits >= 8) or (
            name in tower_layers and tower_bits >= 8
        ):
            repl: nn.Module = Int8Linear.from_linear(lin)
            quant_bytes += repl.weight_bytes()
        else:
            if name in tower_layers:
                layer_bits: int | float = tower_bits
            elif bits_by_layer is not None and name in bits_by_layer:
                layer_bits = bits_by_layer[name]
            elif bits is not None:
                layer_bits = bits
            else:
                layer_bits = pol.routed_expert_bits if role == "routed_expert" else pol.dense_bits
            if use_hrq:
                repl = HRQLinear.from_linear(
                    lin,
                    bits=layer_bits,
                    codec=codec,
                    hrq_fmt=hrq_fmt,
                    mode=mode,
                    hessian=hess,
                    seed=layer_seed,
                    role=role,
                )
            elif double_cls is not None:
                repl = double_cls.from_linear(
                    lin,
                    bits=int(layer_bits),
                    trellis_depth=pol.trellis_depth,
                    mode=mode,
                    hessian=hess,
                    beam_width=pol.beam_width,
                    seed=layer_seed,
                    role=role,
                    compute_mode=pol.compute_mode,
                    subspace_dim_in=subspace_dim,
                    subspace_dim_out=subspace_dim,
                    dX_X=dx_x,
                    jarq_iters=jarq_iters,
                    grad_w=grad_w,
                    tr_alpha=g2ptq_alpha if g2ptq_alpha > 0.0 else 0.25,
                    h_g=yaqa_h_g.get(name),
                )
            else:
                repl = _quantize_trellis_with_optional_gptaq(
                    lin,
                    bits=int(layer_bits),
                    trellis_depth=pol.trellis_depth,
                    mode=mode,
                    hessian=hess,
                    dX_X=dx_x,
                    beam_width=pol.beam_width,
                    seed=layer_seed,
                    role=role,
                    compute_mode=pol.compute_mode,
                    auto_svh=auto_svh,
                    subspace_dim=subspace_dim,
                    h_out=h_out_diags.get(name),
                    jarq_iters=jarq_iters,
                    grad_w=grad_w,
                    tr_alpha=g2ptq_alpha if g2ptq_alpha > 0.0 else 0.25,
                )
            quant_bytes += repl.weight_bytes()

        if orig_dev.type != "cpu":
            repl = repl.to(orig_dev)
        _set_submodule(model, name, repl)
        del lin
        quantized_so_far += 1
        if verbose and (quantized_so_far % log_every == 0 or quantized_so_far == n_total):
            elapsed = time.perf_counter() - t_q0
            print(
                f"  [{quantized_so_far:4d}/{n_total}] {name} ({elapsed:.1f}s elapsed)",
                flush=True,
            )

    if use_sequential and decoder_info is not None and cal_batches is not None:
        layers_prefix, decoder_layers = decoder_info
        seq_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
        block_in_fp, passed_as_kw, layer_aux = _capture_decoder_layer_io(
            model, decoder_layers, cal_batches
        )
        # Stage unquantized decoder blocks on CPU so only one BF16 block + its Hessians
        # occupy VRAM at a time during sequential GPTAQ quantization.
        offload_seq_blocks = seq_dev.type == "cuda" and len(decoder_layers) > 1
        if offload_seq_blocks:
            for blk in decoder_layers:
                blk.to("cpu")
            torch.cuda.empty_cache()

        block_in_q = list(block_in_fp)
        target_index = {name: i for i, (name, _) in enumerate(targets)}
        handled_targets: set[str] = set()
        eff_seq_mode = "ldlq" if (mode == "ldlq" or gptaq) else mode

        for l_idx, block in enumerate(decoder_layers):
            if offload_seq_blocks:
                block.to(seq_dev)
            blk_prefix = f"{layers_prefix}.{l_idx}."
            blk_targets = [(n, r) for n, r in targets if n.startswith(blk_prefix)]
            if not blk_targets:
                if l_idx + 1 < len(decoder_layers):
                    if gptaq:
                        block_in_fp, _ = _run_decoder_block(
                            block, block_in_fp, passed_as_kw, layer_aux[l_idx], None
                        )
                    block_in_q, _ = _run_decoder_block(
                        block, block_in_q, passed_as_kw, layer_aux[l_idx], None
                    )
                continue

            hook_mods: dict[str, nn.Linear] = {}
            for name, _ in blk_targets:
                sub = model.get_submodule(name)
                if isinstance(sub, nn.Linear):
                    hook_mods[name] = sub

            keep_on_gpu = False
            if seq_dev.type == "cuda":
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(seq_dev)
                    keep_on_gpu = free_bytes > 4 * (1024**3)
                except Exception:
                    keep_on_gpu = False

            n_cal = len(block_in_q)
            chunk_bs = 16
            next_block_in_fp: list[torch.Tensor] = []
            hess_by_name: dict[str, torch.Tensor] = {}
            dx_by_name: dict[str, torch.Tensor] = {}
            tok_by_name: dict[str, int] = {}
            # Map each target name to its canonical sibling representative (dedup q/k/v, gate/up).
            canon_map: dict[str, str] = {}

            for b0 in range(0, n_cal, chunk_bs):
                b1 = min(n_cal, b0 + chunk_bs)
                fp_acts_ch: dict[str, list[torch.Tensor]] = {}
                if gptaq:
                    out_fp_ch, fp_acts_ch = _run_decoder_block(
                        block,
                        block_in_fp[b0:b1],
                        passed_as_kw[b0:b1],
                        layer_aux[l_idx][b0:b1],
                        hook_mods,
                        return_outputs=(l_idx + 1 < len(decoder_layers)),
                        keep_acts_on_device=keep_on_gpu,
                    )
                    if l_idx + 1 < len(decoder_layers):
                        next_block_in_fp.extend(out_fp_ch)

                if l_idx == 0 and gptaq:
                    q_acts_ch = fp_acts_ch
                else:
                    _, q_acts_ch = _run_decoder_block(
                        block,
                        block_in_q[b0:b1],
                        passed_as_kw[b0:b1],
                        layer_aux[l_idx][b0:b1],
                        hook_mods,
                        return_outputs=False,
                        keep_acts_on_device=keep_on_gpu,
                    )

                if eff_seq_mode == "ldlq":
                    seen_id_to_canon: dict[int, str] = {}
                    for name, _ in blk_targets:
                        if name not in q_acts_ch or not q_acts_ch[name]:
                            continue
                        first_id = id(q_acts_ch[name][0])
                        if first_id in seen_id_to_canon:
                            canon_map[name] = seen_id_to_canon[first_id]
                            continue
                        canon_name = canon_map.get(name, name)
                        seen_id_to_canon[first_id] = canon_name
                        canon_map[name] = canon_name
                        lin_dev = hook_mods[name].weight.device if name in hook_mods else seq_dev
                        dev_acc = lin_dev if lin_dev.type == "cuda" else torch.device("cpu")
                        d_in = int(q_acts_ch[name][0].shape[-1])
                        if canon_name not in hess_by_name:
                            hess_by_name[canon_name] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev_acc)
                            tok_by_name[canon_name] = 0
                        h_acc = hess_by_name[canon_name]
                        has_fp_ch = gptaq and l_idx > 0 and name in fp_acts_ch and bool(fp_acts_ch[name])
                        if has_fp_ch and canon_name not in dx_by_name:
                            dx_by_name[canon_name] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev_acc)
                        dx_acc = dx_by_name.get(canon_name) if has_fp_ch else None
                        for idx_c, ch_q in enumerate(q_acts_ch[name]):
                            xq = ch_q.to(device=dev_acc, dtype=torch.float32)
                            h_acc.addmm_(xq.T, xq)
                            tok_by_name[canon_name] += int(xq.shape[0])
                            if dx_acc is not None:
                                xf = fp_acts_ch[name][idx_c].to(device=dev_acc, dtype=torch.float32)
                                dx_acc.addmm_((xf - xq).T, xq)
                                del xf
                            del xq

                fp_acts_ch.clear()
                q_acts_ch.clear()

            for cname, h_acc in hess_by_name.items():
                inv_n = 1.0 / float(max(1, tok_by_name.get(cname, 1)))
                h_acc.mul_(inv_n)
                if cname in dx_by_name:
                    dx_by_name[cname].mul_(inv_n)

            if awq_mlp_smooth:
                mlp_mod = getattr(block, "mlp", None)
                up_proj = getattr(mlp_mod, "up_proj", None) if mlp_mod is not None else None
                down_proj = getattr(mlp_mod, "down_proj", None) if mlp_mod is not None else None
                down_name = f"{blk_prefix}mlp.down_proj"
                down_canon = canon_map.get(down_name, down_name)
                if (
                    isinstance(up_proj, nn.Linear)
                    and isinstance(down_proj, nn.Linear)
                    and up_proj.bias is None
                    and up_proj.out_features == down_proj.in_features
                    and down_canon in hess_by_name
                ):
                    with torch.no_grad():
                        h_down = hess_by_name[down_canon]
                        dev_m = down_proj.weight.device
                        act_rms = h_down.diagonal().to(device=dev_m, dtype=torch.float32).clamp_min(1e-12).sqrt()
                        w_rms = down_proj.weight.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
                        s = (act_rms.pow(0.5) / w_rms.pow(0.5)).clamp(0.25, 4.0)
                        s = s / torch.exp(s.log().mean()).clamp_min(1e-6)
                        up_proj.weight.data.div_(s.to(up_proj.weight.dtype).unsqueeze(1))
                        down_proj.weight.data.mul_(s.to(down_proj.weight.dtype).unsqueeze(0))
                        inv_s = (1.0 / s).to(device=h_down.device, dtype=torch.float32)
                        h_down.mul_(inv_s.unsqueeze(1)).mul_(inv_s.unsqueeze(0))
                        if down_canon in dx_by_name:
                            dx_by_name[down_canon].mul_(inv_s.unsqueeze(1)).mul_(inv_s.unsqueeze(0))

            grad_w_by_name: dict[str, torch.Tensor] = {}
            if g2ptq_alpha > 0.0 and gptaq and l_idx > 0 and next_block_in_fp and eff_seq_mode == "ldlq":
                blk_dev = next(block.parameters()).device if any(True for _ in block.parameters()) else seq_dev
                saved_blk_rg = [(p, p.requires_grad) for p in block.parameters()]
                for p, _ in saved_blk_rg:
                    p.requires_grad_(False)
                for name, _ in blk_targets:
                    lin_m = model.get_submodule(name)
                    if isinstance(lin_m, nn.Linear):
                        lin_m.weight.requires_grad_(True)
                n_g2 = min(8, len(block_in_q), len(next_block_in_fp))
                try:
                    block.zero_grad(set_to_none=True)
                    for b_i in range(n_g2):
                        h_q = block_in_q[b_i].to(device=blk_dev)
                        h_fp_out = next_block_in_fp[b_i].to(device=blk_dev, dtype=torch.float32)
                        extra_args, extra_kwargs = layer_aux[l_idx][b_i]
                        args_d = _move_nested(extra_args, blk_dev)
                        kwargs_d = _move_nested(extra_kwargs, blk_dev)
                        if passed_as_kw[b_i]:
                            out_q = block(hidden_states=h_q, **kwargs_d)
                        else:
                            out_q = block(h_q, *args_d, **kwargs_d)
                        out_q_h = (out_q[0] if isinstance(out_q, tuple) else out_q).float()
                        loss_g2 = 0.5 * torch.nn.functional.mse_loss(out_q_h, h_fp_out) / float(max(1, n_g2))
                        loss_g2.backward()
                        del h_q, h_fp_out, out_q, out_q_h, loss_g2
                    for name, _ in blk_targets:
                        lin_m = model.get_submodule(name)
                        if isinstance(lin_m, nn.Linear) and lin_m.weight.grad is not None:
                            grad_w_by_name[name] = lin_m.weight.grad.detach().clone()
                finally:
                    block.zero_grad(set_to_none=True)
                    for p, rg in saved_blk_rg:
                        p.requires_grad_(rg)

            for name, role in blk_targets:
                lin = model.get_submodule(name)
                assert isinstance(lin, nn.Linear)
                cname = canon_map.get(name, name)
                hess = hess_by_name.get(cname) if eff_seq_mode == "ldlq" else None
                dx_x = dx_by_name.get(cname) if (gptaq and l_idx > 0 and eff_seq_mode == "ldlq") else None
                gw = grad_w_by_name.pop(name, None)
                saved_mode = mode
                if eff_seq_mode != mode:
                    mode = eff_seq_mode
                try:
                    _quantize_one_target(target_index[name], name, role, hess, dx_x=dx_x, grad_w=gw)
                finally:
                    mode = saved_mode
                del gw
                handled_targets.add(name)

            grad_w_by_name.clear()
            hess_by_name.clear()
            dx_by_name.clear()

            if l_idx + 1 < len(decoder_layers):
                block_in_q, _ = _run_decoder_block(
                    block,
                    block_in_q,
                    passed_as_kw,
                    layer_aux[l_idx],
                    None,
                    return_outputs=True,
                )
                if gptaq:
                    block_in_fp = next_block_in_fp

        for idx, (name, role) in enumerate(targets):
            if name in handled_targets:
                continue
            _quantize_one_target(idx, name, role, hess=None, dx_x=None)
    else:
        for idx, (name, role) in enumerate(targets):
            lin = model.get_submodule(name)
            assert isinstance(lin, nn.Linear)
            orig_dev = first_dev if offload_cuda else lin.weight.device

            gid = name_to_group.pop(name, None)
            hess: torch.Tensor | None = None
            if mode == "ldlq" and gid is not None and gid in group_chunks:
                if cached_gid == gid and cached_hess is not None:
                    hess = cached_hess
                else:
                    cached_hess = None
                    cached_gid = None
                    hess = _materialize_hessian(group_chunks[gid], orig_dev)
                    if group_refs.get(gid, 1) > 1:
                        cached_gid = gid
                        cached_hess = hess

            _quantize_one_target(idx, name, role, hess=hess, dx_x=None)
            del lin, hess
            if gid is not None:
                rem = group_refs.get(gid, 1) - 1
                group_refs[gid] = rem
                if rem <= 0:
                    group_chunks.pop(gid, None)
                    if cached_gid == gid:
                        cached_hess = None
                        cached_gid = None

    cached_hess = None
    if offload_cuda:
        model.to(first_dev)
        torch.cuda.empty_cache()

    if use_hrq and lm_head_bits is not None:
        lm_head = getattr(model, "lm_head", None)
        if isinstance(lm_head, nn.Linear):
            lm_dev = lm_head.weight.device
            lm_orig_bytes = lm_head.weight.numel() * 2
            lm_repl = HRQLinear.from_linear(
                lm_head,
                bits=lm_head_bits,
                codec="hrq",
                mode="mse",
                seed=seed + n_total,
                role="head",
            )
            if lm_dev.type != "cpu":
                lm_repl = lm_repl.to(lm_dev)
            model.lm_head = lm_repl
            n_total += 1
            orig_bytes += lm_orig_bytes
            quant_bytes += lm_repl.weight_bytes()
            by_role["head"] = by_role.get("head", 0) + 1
    elif lm_head_mode != "skip":
        from .fused_proj import quantize_lm_head

        lm_orig_bytes, lm_quant_bytes, lm_repl = quantize_lm_head(
            model,
            mode=lm_head_mode,
            calibration_batches=cal_batches,
            trellis_depth=pol.trellis_depth,
            beam_width=pol.beam_width,
            seed=seed + n_total,
            compute_mode=pol.compute_mode,
            allow_missing=True,
            return_stats=True,
            banded_top_k=banded_top_k,
        )
        if lm_repl is not None:
            n_total += 1
            orig_bytes += lm_orig_bytes
            quant_bytes += lm_quant_bytes
            by_role["head"] = by_role.get("head", 0) + 1

    return QuantReport(
        layers_quantized=n_total,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
        bit_histogram=bit_histogram,
    )


def _is_qlora_base(mod: nn.Module) -> bool:
    if isinstance(mod, TrellisLinear):
        return True
    cls_name = type(mod).__name__
    return cls_name in ("DoubleHadamardTrellisLinear", "EXL3Linear") and hasattr(mod, "weight_bytes")


def attach_trellis_qlora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] | None = None,
    adapter_dtype: torch.dtype = torch.float32,
) -> tuple[int, int]:
    """Freeze all base weights and wrap quantized linear layers with trainable LoRA adapters.

    Supports TrellisLinear, DoubleHadamardTrellisLinear, and EXL3Linear bases.
    Returns (trainable_params, total_quantized_weight_bytes).
    """
    for p in model.parameters():
        p.requires_grad = False

    targets: list[tuple[str, nn.Module]] = []
    seen_prefixes: list[str] = []
    for name, mod in list(model.named_modules()):
        if not _is_qlora_base(mod):
            continue
        # Avoid wrapping the inner TrellisLinear of a DoubleHadamardTrellisLinear twice.
        if any(name.startswith(pref + ".") for pref in seen_prefixes):
            continue
        if target_suffixes is not None and not any(name.endswith(s) for s in target_suffixes):
            continue
        targets.append((name, mod))
        seen_prefixes.append(name)

    for name, base in targets:
        wrapped = TrellisQLoRALinear(
            base, r=r, alpha=alpha, dropout=dropout, adapter_dtype=adapter_dtype
        )
        _set_submodule(model, name, wrapped)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    q_bytes = sum(
        m.base.weight_bytes() for m in model.modules() if isinstance(m, TrellisQLoRALinear)
    )
    return trainable, q_bytes


def _parse_torch_dtype(name: str, default: torch.dtype) -> torch.dtype:
    key = name.replace("torch.", "").strip()
    dt = getattr(torch, key, None)
    return dt if isinstance(dt, torch.dtype) else default


def export_quantized_model(
    model: nn.Module,
    path: str,
    include_unquantized: bool = False,
    drop_mtp: bool = False,
) -> int:
    """Export quantized layers (and optionally preserved vision/audio/MTP/head weights) to Safetensors."""
    from .fused_proj import BandedLMHeadLinear
    from .nf12 import NF12Embedding, NF12Linear

    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    quantized_prefixes: set[str] = set()
    special_layers: dict[str, dict[str, object]] = {}
    rotated_input_layers: list[str] = []
    double_hadamard_subspace_dim_out: dict[str, int] = {}

    for name, mod in model.named_modules():
        if any(name.startswith(p + ".") for p in quantized_prefixes):
            continue
        if isinstance(mod, BandedLMHeadLinear):
            quantized_prefixes.add(name)
            extra[f"{name}.perm"] = mod.perm.detach().cpu()
            extra[f"{name}.inv_perm"] = mod.inv_perm.detach().cpu()
            band_specs: list[dict[str, object]] = []
            for b_idx, sub_mod in enumerate(mod.bands):
                b_key = f"{name}.bands.{b_idx}"
                if isinstance(sub_mod, TrellisLinear):
                    qms[b_key] = sub_mod.to_quantized_matrix()
                    if sub_mod.bias is not None:
                        extra[f"{b_key}.bias"] = sub_mod.bias.data
                    if sub_mod.svh is not None:
                        extra[f"{b_key}.svh"] = sub_mod.svh.detach().cpu()
                    band_specs.append({"type": "trellis", "key": b_key})
                elif isinstance(sub_mod, Int8Linear):
                    extra[f"{b_key}.qweight"] = sub_mod.qweight.detach().cpu()
                    extra[f"{b_key}.scales"] = sub_mod.scales.detach().cpu()
                    if sub_mod.bias is not None:
                        extra[f"{b_key}.bias"] = sub_mod.bias.data
                    band_specs.append({"type": "int8", "key": b_key})
                elif isinstance(sub_mod, NF12Linear):
                    extra[f"{b_key}.low_bytes"] = sub_mod.low_bytes.detach().cpu()
                    extra[f"{b_key}.meta"] = sub_mod.meta.detach().cpu()
                    extra[f"{b_key}.escapes"] = sub_mod.escapes.detach().cpu()
                    if sub_mod.bias is not None:
                        extra[f"{b_key}.bias"] = sub_mod.bias.data
                    band_specs.append(
                        {
                            "type": "nf12_linear",
                            "key": b_key,
                            "out_features": sub_mod.out_features,
                            "in_features": sub_mod.in_features,
                            "exp_base": sub_mod.exp_base,
                            "row_chunk": sub_mod.row_chunk,
                        }
                    )
                elif isinstance(sub_mod, nn.Linear):
                    extra[f"{b_key}.weight"] = sub_mod.weight.detach().cpu()
                    if sub_mod.bias is not None:
                        extra[f"{b_key}.bias"] = sub_mod.bias.data
                    band_specs.append(
                        {
                            "type": "linear",
                            "key": b_key,
                            "out_features": sub_mod.out_features,
                            "in_features": sub_mod.in_features,
                            "dtype": str(sub_mod.weight.dtype),
                        }
                    )
            special_layers[name] = {
                "type": "banded_lm_head",
                "out_features": mod.out_features,
                "in_features": mod.in_features,
                "band_bits": list(mod.band_bits),
                "band_sizes": list(mod.band_sizes),
                "bands": band_specs,
            }
        elif isinstance(mod, TrellisLinear):
            qms[name] = mod.to_quantized_matrix()
            quantized_prefixes.add(name)
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
            if mod.svh is not None:
                extra[f"{name}.svh"] = mod.svh.detach().cpu()
            if getattr(mod, "input_already_rotated", False):
                rotated_input_layers.append(name)
        elif type(mod).__name__ == "DoubleHadamardTrellisLinear" and hasattr(mod, "inner"):
            qms[name] = mod.inner.to_quantized_matrix()
            quantized_prefixes.add(name)
            extra[f"{name}.signs_out"] = mod.signs_out.detach().cpu()
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
            if hasattr(mod, "subspace_dim_out"):
                double_hadamard_subspace_dim_out[name] = int(mod.subspace_dim_out)
            if getattr(mod, "input_already_rotated", False):
                rotated_input_layers.append(name)
        elif isinstance(mod, Int8Linear):
            quantized_prefixes.add(name)
            extra[f"{name}.qweight"] = mod.qweight.detach().cpu()
            extra[f"{name}.scales"] = mod.scales.detach().cpu()
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
            special_layers[name] = {
                "type": "int8",
                "role": str(getattr(mod, "role", "shared_expert")),
            }
        elif isinstance(mod, NF12Linear):
            quantized_prefixes.add(name)
            extra[f"{name}.low_bytes"] = mod.low_bytes.detach().cpu()
            extra[f"{name}.meta"] = mod.meta.detach().cpu()
            extra[f"{name}.escapes"] = mod.escapes.detach().cpu()
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
            special_layers[name] = {
                "type": "nf12_linear",
                "out_features": mod.out_features,
                "in_features": mod.in_features,
                "exp_base": mod.exp_base,
                "row_chunk": mod.row_chunk,
            }
        elif isinstance(mod, NF12Embedding):
            quantized_prefixes.add(name)
            extra[f"{name}.low_bytes"] = mod.low_bytes.detach().cpu()
            extra[f"{name}.meta"] = mod.meta.detach().cpu()
            extra[f"{name}.escapes"] = mod.escapes.detach().cpu()
            special_layers[name] = {
                "type": "nf12_embedding",
                "num_embeddings": mod.num_embeddings,
                "embedding_dim": mod.embedding_dim,
                "exp_base": mod.exp_base,
                "padding_idx": mod.padding_idx,
            }
        elif isinstance(mod, TrellisQLoRALinear):
            extra[f"{name}.lora_A"] = mod.lora_A.data
            extra[f"{name}.lora_B"] = mod.lora_B.data

    if include_unquantized:
        for pname, param in model.named_parameters():
            if any(pname == p or pname.startswith(p + ".") for p in quantized_prefixes):
                continue
            if drop_mtp and any(k in pname.lower() for k in MTP_SKIP_NAMES):
                continue
            if pname not in extra:
                t = param.detach().cpu()
                if t.is_floating_point() and t.dtype == torch.float32 and t.numel() >= 1_000_000:
                    t = t.to(torch.bfloat16)
                extra[pname] = t
        for bname, buf in model.named_buffers():
            if buf is None or buf.device.type == "meta":
                continue
            if any(bname == p or bname.startswith(p + ".") for p in quantized_prefixes):
                continue
            if drop_mtp and any(k in bname.lower() for k in MTP_SKIP_NAMES):
                continue
            parent_name, attr = bname.rsplit(".", 1) if "." in bname else ("", bname)
            parent = model.get_submodule(parent_name) if parent_name else model
            if attr in getattr(parent, "_non_persistent_buffers_set", ()):
                continue
            if "inv_freq" in attr or attr == "attention_scaling":
                continue
            if bname not in extra:
                extra[bname] = buf.detach().cpu()

    model_meta: dict[str, object] = {}
    if special_layers:
        model_meta["special_layers"] = special_layers
    if rotated_input_layers:
        model_meta["rotated_input_layers"] = rotated_input_layers
    if double_hadamard_subspace_dim_out:
        model_meta["double_hadamard_subspace_dim_out"] = double_hadamard_subspace_dim_out
    folded_meta = getattr(model, "_mate_folded_hadamard", None)
    if isinstance(folded_meta, dict) and folded_meta:
        model_meta["folded_hadamard"] = dict(folded_meta)

    save_checkpoint(path, qms, extra_tensors=extra, model_meta=model_meta or None)
    return len(qms)


def _find_mate_checkpoint_in_dir(
    directory: Path,
    checkpoint_file: str = "model.mate.safetensors",
) -> Path | None:
    direct = directory / checkpoint_file
    if direct.is_file():
        return direct
    matches = sorted(directory.glob("*.mate.safetensors"))
    if len(matches) == 1:
        return matches[0]
    return None


def is_mate_repo(
    repo_or_dir: str | Path,
    checkpoint_file: str = "model.mate.safetensors",
    offline: bool = False,
) -> bool:
    """Return True if repo_or_dir is a local directory or HF Hub repo holding a MATE checkpoint."""
    from .model_resolver import is_offline_mode, normalize_model_spec

    local = Path(repo_or_dir).expanduser()
    if local.is_dir():
        if (local / "mate_index.json").is_file():
            return True
        return _find_mate_checkpoint_in_dir(local, checkpoint_file=checkpoint_file) is not None
    if local.exists():
        return local.name.endswith(".mate.safetensors")

    repo_id = normalize_model_spec(str(repo_or_dir))
    if "/" not in repo_id:
        return False
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        return False

    try:
        cached = Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=[checkpoint_file, "*.mate.safetensors", "mate_index.json"],
                local_files_only=True,
            )
        )
        if (cached / "mate_index.json").is_file():
            return True
        if _find_mate_checkpoint_in_dir(cached, checkpoint_file=checkpoint_file) is not None:
            return True
    except Exception:
        pass

    if is_offline_mode(offline):
        return False

    try:
        api = HfApi()
        return bool(
            api.file_exists(repo_id=repo_id, filename=checkpoint_file, repo_type="model")
            or api.file_exists(repo_id=repo_id, filename="mate_index.json", repo_type="model")
        )
    except Exception:
        return False


def _instantiate_meta_causal_lm(cfg: Any, *, trust_remote_code: bool = True) -> nn.Module:
    import transformers
    from transformers import AutoModelForCausalLM

    try:
        from transformers import GenerationMixin  # noqa: F401
    except Exception:
        pass

    text_cfg = getattr(cfg, "text_config", cfg)
    # Trigger lazy model-class imports before entering torch.device("meta") so
    # transformers/torch._dynamo import-time probes do not run on the meta device.
    try:
        _ = AutoModelForCausalLM._model_mapping[type(text_cfg)]
    except Exception:
        pass

    archs = list(getattr(text_cfg, "architectures", None) or getattr(cfg, "architectures", None) or ())
    resolved_arch_classes: list[Any] = []
    for arch in archs:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            resolved_arch_classes.append(cls)

    with torch.device("meta"):
        try:
            return AutoModelForCausalLM.from_config(text_cfg, trust_remote_code=trust_remote_code)
        except ValueError:
            for cls in resolved_arch_classes:
                return cls.from_config(text_cfg) if hasattr(cls, "from_config") else cls(text_cfg)
            raise


def _reinit_rotary_embeddings(model: nn.Module, target_dev: torch.device) -> None:
    """Re-instantiate rotary embedding modules on target_dev so meta inv_freq buffers are populated."""
    for mname, mod in list(model.named_modules()):
        if not any("inv_freq" in bname for bname in mod._buffers):
            continue
        if hasattr(mod, "config") and len(list(mod.parameters(recurse=False))) == 0:
            try:
                fresh = type(mod)(mod.config).to(target_dev)
                _set_submodule(model, mname, fresh)
                continue
            except Exception:
                pass
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
            inv_freq, attention_scaling = mod.rope_init_fn(mod.config, device=target_dev)
            mod._buffers["inv_freq"] = inv_freq
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv_freq
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attention_scaling


def _to_target(
    t: torch.Tensor,
    target_dev: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if t.device == target_dev and (dtype is None or t.dtype == dtype):
        return t
    if dtype is None:
        return t.to(device=target_dev)
    return t.to(device=target_dev, dtype=dtype)


def _ensure_module_device(mod: nn.Module, target_dev: torch.device) -> nn.Module:
    needs_move = any(p.device != target_dev for p in mod.parameters()) or any(
        b.device != target_dev for b in mod.buffers()
    )
    return mod.to(target_dev) if needs_move else mod


def load_quantized_model(
    repo_or_dir: str | Path,
    *,
    device: str | torch.device = "auto",
    dtype: torch.dtype = torch.bfloat16,
    checkpoint_file: str = "model.mate.safetensors",
    trust_remote_code: bool = True,
    local_files_only: bool = False,
    include_mtp: bool = False,
) -> tuple[nn.Module, Any]:
    """Load a self-contained MATE directory or Hugging Face repo without downloading BF16 weights."""
    from .model_resolver import is_offline_mode

    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required to load MATE Hugging Face repos (install mate-llm[hf])"
        ) from exc

    local_only = is_offline_mode(local_files_only)

    local_path = Path(repo_or_dir)
    if local_path.is_file():
        raise ValueError(
            f"Expected a directory or HF repo id, got file: {local_path}. "
            "Pass the parent directory or use mate.load_checkpoint()."
        )
    if local_path.is_dir():
        local_dir = local_path
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download MATE repos (install mate-llm[hf])"
            ) from exc
        dl_kwargs: dict[str, Any] = {
            "repo_id": str(repo_or_dir),
            "local_files_only": local_only,
        }
        if not include_mtp:
            dl_kwargs["ignore_patterns"] = ["*mtp_drafter*"]
        local_dir = None
        # Fast-path: probe local HF cache silently first to avoid noisy 0.00B Xet
        # progress bars and unnecessary HF Hub round-trips when already cached.
        try:
            from huggingface_hub.utils import (
                are_progress_bars_disabled,
                disable_progress_bars,
                enable_progress_bars,
            )
            _was_disabled = are_progress_bars_disabled()
            if not _was_disabled:
                disable_progress_bars()
            try:
                _cached = Path(
                    snapshot_download(
                        **{**dl_kwargs, "local_files_only": True},
                    )
                )
                if (_cached / "config.json").is_file() and (
                    (_cached / "mate_index.json").is_file()
                    or _find_mate_checkpoint_in_dir(
                        _cached, checkpoint_file=checkpoint_file
                    )
                    is not None
                ):
                    local_dir = _cached
            except Exception:
                local_dir = None
            finally:
                if not _was_disabled:
                    enable_progress_bars()
        except Exception:
            local_dir = None
        if local_dir is None:
            local_dir = Path(snapshot_download(**dl_kwargs))

    is_inkling_slab = (local_dir / "inkling_buffers.safetensors").is_file()
    if not is_inkling_slab:
        mate_cfg_path = local_dir / "mate_config.json"
        if mate_cfg_path.is_file():
            try:
                mate_cfg = json.loads(mate_cfg_path.read_text(encoding="utf-8"))
                if isinstance(mate_cfg, dict) and "inkling_moe_slab_meta" in mate_cfg:
                    is_inkling_slab = True
            except (OSError, ValueError):
                pass
    if is_inkling_slab:
        raise NotImplementedError(
            f"{local_dir} is an Inkling-2 slab checkpoint; load it via Inkling2ExactModel "
            "instead of load_quantized_model()."
        )

    ckpt_path = _find_mate_checkpoint_in_dir(local_dir, checkpoint_file=checkpoint_file)
    if ckpt_path is None:
        raise FileNotFoundError(f"No {checkpoint_file} found in {local_dir}")

    if isinstance(device, str) and device == "auto":
        target_dev = torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )
    else:
        target_dev = torch.device(device)
        if target_dev.type == "cuda" and target_dev.index is None and torch.cuda.is_available():
            target_dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    cfg = AutoConfig.from_pretrained(
        str(local_dir), trust_remote_code=trust_remote_code, local_files_only=local_only
    )
    if getattr(cfg, "quantization_config", None) is not None:
        cfg.quantization_config = None
    model = _instantiate_meta_causal_lm(cfg, trust_remote_code=trust_remote_code)
    model.eval()

    _t_load = time.perf_counter()
    print(
        f"[mate] Loading checkpoint {ckpt_path.name} onto {target_dev}...",
        file=sys.stderr,
        flush=True,
    )
    qms, extra, model_meta = load_checkpoint(str(ckpt_path), device=target_dev)
    special_layers = model_meta.get("special_layers", {}) if isinstance(model_meta, dict) else {}
    rotated_input_layers = set(
        model_meta.get("rotated_input_layers", ()) if isinstance(model_meta, dict) else ()
    )

    if isinstance(special_layers, dict) and special_layers:
        from .fused_proj import BandedLMHeadLinear
        from .nf12 import NF12Embedding, NF12Linear, NF12Tensor
        from .sensitivity import LMHeadBandPlan

        for name, spec in special_layers.items():
            if not isinstance(spec, dict):
                continue
            ltype = str(spec.get("type", ""))
            if ltype == "int8":
                qw = extra.pop(f"{name}.qweight")
                sc = extra.pop(f"{name}.scales")
                bias = extra.pop(f"{name}.bias", None)
                b_dev = _to_target(bias, target_dev, dtype) if bias is not None else None
                repl_s: nn.Module = _ensure_module_device(
                    Int8Linear(qw, sc, bias=b_dev), target_dev
                )
                repl_s.role = str(spec.get("role", "shared_expert"))
                _set_submodule(model, name, repl_s)
            elif ltype == "nf12_linear":
                nf12_t = NF12Tensor(
                    low_bytes=extra.pop(f"{name}.low_bytes"),
                    meta=extra.pop(f"{name}.meta"),
                    escapes=extra.pop(f"{name}.escapes"),
                    exp_base=int(spec["exp_base"]),
                    orig_shape=(int(spec["out_features"]), int(spec["in_features"])),
                )
                bias = extra.pop(f"{name}.bias", None)
                b_dev = _to_target(bias, target_dev, dtype) if bias is not None else None
                repl_s = _ensure_module_device(
                    NF12Linear(
                        nf12_t,
                        bias=b_dev,
                        row_chunk=int(spec.get("row_chunk", 512)),
                    ),
                    target_dev,
                )
                _set_submodule(model, name, repl_s)
            elif ltype == "nf12_embedding":
                nf12_t = NF12Tensor(
                    low_bytes=extra.pop(f"{name}.low_bytes"),
                    meta=extra.pop(f"{name}.meta"),
                    escapes=extra.pop(f"{name}.escapes"),
                    exp_base=int(spec["exp_base"]),
                    orig_shape=(int(spec["num_embeddings"]), int(spec["embedding_dim"])),
                )
                repl_s = _ensure_module_device(
                    NF12Embedding(
                        nf12_t,
                        padding_idx=spec.get("padding_idx", None),
                    ),
                    target_dev,
                )
                _set_submodule(model, name, repl_s)
            elif ltype == "banded_lm_head":
                perm = _to_target(extra.pop(f"{name}.perm"), target_dev, torch.long)
                inv_perm = _to_target(extra.pop(f"{name}.inv_perm"), target_dev, torch.long)
                band_bits = [int(b) for b in spec.get("band_bits", ())]
                band_sizes = tuple(int(sz) for sz in spec.get("band_sizes", ()))
                out_features = int(spec["out_features"])
                in_features = int(spec["in_features"])
                bands_list: list[nn.Module] = []
                for b_spec in spec.get("bands", ()):
                    b_type = str(b_spec["type"])
                    b_key = str(b_spec["key"])
                    b_bias = extra.pop(f"{b_key}.bias", None)
                    b_bias_dev = (
                        _to_target(b_bias, target_dev, dtype) if b_bias is not None else None
                    )
                    if b_type == "trellis":
                        b_qm = qms.pop(b_key)
                        b_svh = extra.pop(f"{b_key}.svh", None)
                        b_svh_dev = (
                            _to_target(b_svh, target_dev, torch.float32)
                            if b_svh is not None
                            else None
                        )
                        bands_list.append(
                            _ensure_module_device(
                                TrellisLinear(b_qm, bias=b_bias_dev, svh=b_svh_dev),
                                target_dev,
                            )
                        )
                    elif b_type == "int8":
                        qw = extra.pop(f"{b_key}.qweight")
                        sc = extra.pop(f"{b_key}.scales")
                        bands_list.append(
                            _ensure_module_device(
                                Int8Linear(qw, sc, bias=b_bias_dev), target_dev
                            )
                        )
                    elif b_type == "nf12_linear":
                        nf12_t = NF12Tensor(
                            low_bytes=extra.pop(f"{b_key}.low_bytes"),
                            meta=extra.pop(f"{b_key}.meta"),
                            escapes=extra.pop(f"{b_key}.escapes"),
                            exp_base=int(b_spec["exp_base"]),
                            orig_shape=(int(b_spec["out_features"]), int(b_spec["in_features"])),
                        )
                        bands_list.append(
                            _ensure_module_device(
                                NF12Linear(
                                    nf12_t,
                                    bias=b_bias_dev,
                                    row_chunk=int(b_spec.get("row_chunk", 512)),
                                ),
                                target_dev,
                            )
                        )
                    elif b_type == "linear":
                        w_lin = extra.pop(f"{b_key}.weight")
                        lin_dt = _parse_torch_dtype(str(b_spec.get("dtype", "")), dtype)
                        sub_lin = nn.Linear(
                            int(b_spec["in_features"]),
                            int(b_spec["out_features"]),
                            bias=(b_bias_dev is not None),
                            device=target_dev,
                            dtype=lin_dt,
                        )
                        with torch.no_grad():
                            sub_lin.weight.copy_(_to_target(w_lin, target_dev, lin_dt))
                            if b_bias_dev is not None and sub_lin.bias is not None:
                                sub_lin.bias.copy_(_to_target(b_bias_dev, target_dev, lin_dt))
                        bands_list.append(sub_lin)

                row_bits = torch.empty((out_features,), dtype=torch.int64)
                band_ranges: list[tuple[int, int]] = []
                off = 0
                perm_cpu = perm.detach().cpu()
                for b_val, sz in zip(band_bits, band_sizes):
                    row_bits[perm_cpu[off : off + sz]] = b_val
                    band_ranges.append((off, off + sz))
                    off += sz
                exp_bpw = (
                    float(sum(b_val * sz for b_val, sz in zip(band_bits, band_sizes)))
                    / float(max(1, out_features))
                )
                plan = LMHeadBandPlan(
                    vocab_size=out_features,
                    n_bands=len(band_bits),
                    band_bits=list(band_bits),
                    row_bits=row_bits,
                    sorted_vocab_indices=perm_cpu,
                    band_ranges=band_ranges,
                    band_prob_mass=[0.0] * len(band_bits),
                    expected_bpw=exp_bpw,
                )
                repl_s = _ensure_module_device(
                    BandedLMHeadLinear(
                        out_features=out_features,
                        in_features=in_features,
                        bands=nn.ModuleList(bands_list),
                        band_bits=band_bits,
                        band_sizes=band_sizes,
                        perm=perm,
                        inv_perm=inv_perm,
                        plan=plan,
                    ),
                    target_dev,
                )
                _set_submodule(model, name, repl_s)

    double_cls = None
    for name, qm in qms.items():
        bias = extra.pop(f"{name}.bias", None)
        b_dev = _to_target(bias, target_dev, dtype) if bias is not None else None
        signs_out = extra.pop(f"{name}.signs_out", None)
        svh = extra.pop(f"{name}.svh", None)
        if signs_out is not None:
            if double_cls is None:
                from .double_hadamard import DoubleHadamardTrellisLinear

                double_cls = DoubleHadamardTrellisLinear
            try:
                orig_mod = model.get_submodule(name)
                orig_out = int(getattr(orig_mod, "out_features", qm.out_features))
            except AttributeError:
                orig_out = qm.out_features
            b_out_meta = (
                model_meta.get("double_hadamard_subspace_dim_out", {}).get(name)
                if isinstance(model_meta, dict)
                else None
            )
            subspace_dim_out = (
                int(b_out_meta)
                if b_out_meta is not None
                else (qm.subspace_dim if qm.subspace_dim in (64, 128) and (qm.out_features % qm.subspace_dim == 0) else None)
            )
            repl: nn.Module = _ensure_module_device(
                double_cls(
                    qm,
                    signs_out=signs_out,
                    out_features=orig_out,
                    subspace_dim_out=subspace_dim_out,
                    bias=b_dev,
                    input_already_rotated=(name in rotated_input_layers),
                ),
                target_dev,
            )
        else:
            svh_dev = _to_target(svh, target_dev, torch.float32) if svh is not None else None
            repl = _ensure_module_device(
                TrellisLinear(
                    qm,
                    bias=b_dev,
                    svh=svh_dev,
                    input_already_rotated=(name in rotated_input_layers),
                ),
                target_dev,
            )
        _set_submodule(model, name, repl)

    # remove_duplicate=False ensures tied weights (such as lm_head.weight) are rebound too.
    loaded_params: dict[str, nn.Parameter] = {}
    for pname, param in list(model.named_parameters(remove_duplicate=False)):
        if param.device.type != "meta":
            loaded_params[pname] = param
            continue
        parent_name, attr = pname.rsplit(".", 1) if "." in pname else ("", pname)
        parent = model.get_submodule(parent_name) if parent_name else model
        t = extra.get(pname)
        if t is None and pname == "lm_head.weight":
            embed_param = loaded_params.get("model.embed_tokens.weight")
            if embed_param is not None:
                parent._parameters[attr] = embed_param
                loaded_params[pname] = embed_param
                continue
            t = extra.get("model.embed_tokens.weight")
        if t is None:
            t = torch.ones(param.shape, dtype=dtype, device=target_dev)
        # Preserve Gemma-4 layer_scalar dtype and float32 state-space decay parameters.
        if "layer_scalar" in pname and t.is_floating_point():
            dt = t.dtype
        elif t.dtype == torch.float32 and ("A_log" in pname or "dt_bias" in pname):
            dt = torch.float32
        else:
            dt = dtype
        new_p = nn.Parameter(_to_target(t, target_dev, dt), requires_grad=False)
        parent._parameters[attr] = new_p
        loaded_params[pname] = new_p

    _reinit_rotary_embeddings(model, target_dev)

    for bname, buf in list(model.named_buffers(remove_duplicate=False)):
        if buf.device.type != "meta":
            continue
        t = extra.get(bname)
        parent_name, attr = bname.rsplit(".", 1) if "." in bname else ("", bname)
        parent = model.get_submodule(parent_name) if parent_name else model
        if t is not None:
            parent._buffers[attr] = _to_target(t, target_dev)
        elif attr == "embed_scale" and hasattr(parent, "scalar_embed_scale"):
            parent._buffers[attr] = torch.full(
                buf.shape, float(parent.scalar_embed_scale), dtype=buf.dtype, device=target_dev
            )
        else:
            parent._buffers[attr] = torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev)

    if isinstance(model_meta, dict) and isinstance(model_meta.get("folded_hadamard"), dict):
        model._mate_folded_hadamard = dict(model_meta["folded_hadamard"])

    model._mate_repo_dir = str(local_dir)
    if include_mtp:
        for mtp_name in ("mtp_drafter.safetensors", "mtp.safetensors"):
            mtp_candidate = local_dir / mtp_name
            if mtp_candidate.is_file():
                model._mate_mtp_path = str(mtp_candidate)
                break

    tokenizer = AutoTokenizer.from_pretrained(
        str(local_dir), trust_remote_code=trust_remote_code, local_files_only=local_only
    )
    model.eval()
    print(
        f"[mate] Loaded {len(qms)} quantized layers in {time.perf_counter() - _t_load:.1f}s.",
        file=sys.stderr,
        flush=True,
    )
    return model, tokenizer
