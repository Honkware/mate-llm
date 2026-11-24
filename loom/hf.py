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

    ref_counts: dict[int, int] = {}
    for gid in name_to_group.values():
        ref_counts[gid] = ref_counts.get(gid, 0) + 1
    return name_to_group, group_chunks, ref_counts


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
    targets: list[tuple[str, str]] = []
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
        targets.append((name, role))

    name_to_group: dict[str, int] = {}
    group_chunks: dict[int, list[torch.Tensor]] = {}
    group_refs: dict[int, int] = {}
    if mode == "ldlq" and calibration_batches is not None:
        t_h0 = time.perf_counter()
        name_to_group, group_chunks, group_refs = _collect_calibration_inputs(
            model, calibration_batches, {n for n, _ in targets}
        )
        if verbose:
            act_mb = sum(c.numel() * c.element_size() for cs in group_chunks.values() for c in cs) / (1024 * 1024)
            print(
                f"  collected calibration inputs for {len(name_to_group)} layers "
                f"({len(group_chunks)} unique groups, {act_mb:.1f} MB) "
                f"in {time.perf_counter() - t_h0:.1f}s",
                flush=True,
            )

    orig_bytes = 0
    quant_bytes = 0
    by_role: dict[str, int] = {}
    t_q0 = time.perf_counter()
    n_total = len(targets)
    log_every = max(1, n_total // 10)
    cached_gid: int | None = None
    cached_hess: torch.Tensor | None = None

    first_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    offload_cuda = first_dev.type == "cuda" and n_total >= 32
    if offload_cuda:
        model.to("cpu")
        torch.cuda.empty_cache()

    for idx, (name, role) in enumerate(targets):
        lin = model.get_submodule(name)
        assert isinstance(lin, nn.Linear)
        # Measure FP16 baseline bytes (2 bytes/param) matching standard LLM serving.
        orig_bytes += lin.weight.numel() * 2
        orig_dev = first_dev if offload_cuda else lin.weight.device
        by_role[role] = by_role.get(role, 0) + 1

        gid = name_to_group.pop(name, None)
        hess: torch.Tensor | None = None
        if gid is not None and gid in group_chunks:
            if cached_gid == gid and cached_hess is not None:
                hess = cached_hess
            else:
                cached_hess = None
                cached_gid = None
                hess = _materialize_hessian(group_chunks[gid], orig_dev)
                if group_refs.get(gid, 1) > 1:
                    cached_gid = gid
                    cached_hess = hess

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
        del lin, hess
        if gid is not None:
            rem = group_refs.get(gid, 1) - 1
            group_refs[gid] = rem
            if rem <= 0:
                group_chunks.pop(gid, None)
                if cached_gid == gid:
                    cached_hess = None
                    cached_gid = None

        if verbose and ((idx + 1) % log_every == 0 or (idx + 1) == n_total):
            elapsed = time.perf_counter() - t_q0
            print(
                f"  [{idx + 1:4d}/{n_total}] {name} ({elapsed:.1f}s elapsed)",
                flush=True,
            )

    cached_hess = None
    if offload_cuda:
        model.to(first_dev)
        torch.cuda.empty_cache()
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
