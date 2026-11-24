"""Hugging Face / PyTorch model quantizer and Trellis-QLoRA patcher."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable

import torch
import torch.nn as nn

from .linear import TrellisLinear, TrellisQLoRALinear
from .moe import Int8Linear, RoleQuantPolicy, classify_module_role
from .quantize import QuantizedMatrix, save_checkpoint


@dataclass(slots=True)
class QuantReport:
    layers_quantized: int
    original_bytes: int
    quantized_bytes: int
    by_role: dict[str, int]

    @property
    def compression_ratio(self) -> float:
        return self.original_bytes / max(1, self.quantized_bytes)

    @property
    def avg_bpw(self) -> float:
        # Original weights counted at FP16 (2 bytes/param) baseline.
        n_params = max(1, self.original_bytes // 2)
        return (self.quantized_bytes * 8.0) / float(n_params)


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


DEFAULT_SKIP_NAMES: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "wte",
    "wpe",
    "vision_tower",
    "vision_model",
    "visual",
    "mm_projector",
    "multi_modal_projector",
    "audio_tower",
    "mtp",
    "drafter",
    "dspark",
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
    batch_ptr_to_group: dict[tuple[int, int], int] = {}
    next_group_id = 0
    handles = []

    def make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            nonlocal next_group_id
            t = inp[0].detach()
            key = (t.data_ptr(), t.numel())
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
            else:
                if batch_ptr_to_group.get(key) == gid:
                    return
                batch_ptr_to_group[key] = gid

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
                if isinstance(batch, dict):
                    model(**batch)
                else:
                    model(batch)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    group_h = {
        gid: group_sums[gid] / float(max(1, group_counts[gid]))
        for gid in group_sums
    }
    return {name: group_h[gid] for name, gid in name_to_group.items() if gid in group_h}


def quantize_model(
    model: nn.Module,
    policy: RoleQuantPolicy | None = None,
    mode: str = "mse",
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor] | None = None,
    skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
    layer_filter: Callable[[str], bool] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> QuantReport:
    """Replace eligible nn.Linear layers in-place using role-based CPTC-TQIR / INT8."""
    pol = policy or RoleQuantPolicy()
    targets: list[tuple[str, nn.Linear, str]] = []

    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip_names):
            continue
        if layer_filter is not None and not layer_filter(name):
            continue
        role = classify_module_role(name)
        if role == "head":
            continue
        targets.append((name, mod, role))

    hessians: dict[str, torch.Tensor] = {}
    if mode == "ldlq" and calibration_batches is not None:
        t_h0 = time.perf_counter()
        hessians = collect_hessians(model, calibration_batches, {n for n, _, _ in targets})
        if verbose:
            uniq = len({id(v) for v in hessians.values()})
            print(
                f"  collected Hessians for {len(hessians)} layers ({uniq} unique) "
                f"in {time.perf_counter() - t_h0:.1f}s",
                flush=True,
            )

    orig_bytes = 0
    quant_bytes = 0
    by_role: dict[str, int] = {}
    t_q0 = time.perf_counter()
    n_total = len(targets)
    log_every = max(1, n_total // 10)

    for idx, (name, lin, role) in enumerate(targets):
        # Measure FP16 baseline bytes (2 bytes/param) matching standard LLM serving.
        orig_bytes += lin.weight.numel() * 2
        orig_dev = lin.weight.device
        by_role[role] = by_role.get(role, 0) + 1
        hess = hessians.pop(name, None)

        if role == "shared_expert" and pol.shared_expert_bits >= 8:
            repl: nn.Module = Int8Linear.from_linear(lin)
            quant_bytes += repl.weight_bytes()
        else:
            bits = pol.routed_expert_bits if role == "routed_expert" else pol.dense_bits
            repl = TrellisLinear.from_linear(
                lin,
                bits=bits,
                trellis_depth=pol.trellis_depth,
                mode=mode,
                hessian=hess,
                beam_width=pol.beam_width,
                seed=seed + idx,
                role=role,
                compute_mode=pol.compute_mode,
            )
            quant_bytes += repl.weight_bytes()

        if orig_dev.type != "cpu":
            repl = repl.to(orig_dev)
        _set_submodule(model, name, repl)
        del hess

        if verbose and ((idx + 1) % log_every == 0 or (idx + 1) == n_total):
            elapsed = time.perf_counter() - t_q0
            print(
                f"  [{idx + 1:4d}/{n_total}] {name} ({elapsed:.1f}s elapsed)",
                flush=True,
            )

    return QuantReport(
        layers_quantized=n_total,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )


def attach_trellis_qlora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] | None = None,
    adapter_dtype: torch.dtype = torch.float32,
) -> tuple[int, int]:
    """Freeze all base weights and wrap TrellisLinear layers with trainable LoRA adapters.

    Returns (trainable_params, total_quantized_weight_bytes).
    """
    for p in model.parameters():
        p.requires_grad = False

    targets: list[tuple[str, TrellisLinear]] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, TrellisLinear):
            continue
        if target_suffixes is not None and not any(name.endswith(s) for s in target_suffixes):
            continue
        targets.append((name, mod))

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


def export_quantized_model(model: nn.Module, path: str) -> int:
    """Export all TrellisLinear (and TrellisQLoRALinear base) layers to one Safetensors file."""
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, TrellisLinear):
            qms[name] = mod.to_quantized_matrix()
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
        elif isinstance(mod, TrellisQLoRALinear):
            extra[f"{name}.lora_A"] = mod.lora_A.data
            extra[f"{name}.lora_B"] = mod.lora_B.data

    save_checkpoint(path, qms, extra_tensors=extra)
    return len(qms)
