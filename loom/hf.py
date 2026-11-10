"""Hugging Face / PyTorch model quantizer and Trellis-QLoRA patcher."""
from __future__ import annotations

from dataclasses import dataclass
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


def collect_hessians(
    model: nn.Module,
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
    target_names: set[str],
) -> dict[str, torch.Tensor]:
    """Run forward hooks to accumulate per-layer input Hessians H = (1/N) X^T X."""
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            x = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
            gram = x.T @ x
            if layer_name not in sums:
                sums[layer_name] = gram.cpu()
                counts[layer_name] = x.shape[0]
            else:
                sums[layer_name] += gram.cpu()
                counts[layer_name] += x.shape[0]
        return _hook

    for name, mod in model.named_modules():
        if name in target_names and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                if isinstance(batch, dict):
                    model(**batch)
                else:
                    model(batch)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return {k: sums[k] / float(max(1, counts[k])) for k in sums}


def quantize_model(
    model: nn.Module,
    policy: RoleQuantPolicy | None = None,
    mode: str = "mse",
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor] | None = None,
    skip_names: tuple[str, ...] = ("lm_head", "embed_tokens", "wte", "wpe"),
    layer_filter: Callable[[str], bool] | None = None,
    seed: int = 0,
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
        hessians = collect_hessians(model, calibration_batches, {n for n, _, _ in targets})

    orig_bytes = 0
    quant_bytes = 0
    by_role: dict[str, int] = {}

    for idx, (name, lin, role) in enumerate(targets):
        # Measure FP16 baseline bytes (2 bytes/param) matching standard LLM serving.
        orig_bytes += lin.weight.numel() * 2
        by_role[role] = by_role.get(role, 0) + 1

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
                hessian=hessians.get(name),
                beam_width=pol.beam_width,
                seed=seed + idx,
                role=role,
                compute_mode=pol.compute_mode,
            )
            quant_bytes += repl.weight_bytes()

        _set_submodule(model, name, repl)

    return QuantReport(
        layers_quantized=len(targets),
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
