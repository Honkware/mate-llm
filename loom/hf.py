"""Hugging Face / PyTorch model quantizer and Trellis-QLoRA patcher."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable

import torch
import torch.nn as nn

from ._int8 import Int8Linear
from ._policy import DEFAULT_SKIP_NAMES, RoleQuantPolicy, _set_submodule, classify_module_role
from .linear import HRQLinear, TrellisLinear, TrellisQLoRALinear
from .quantize import QuantizedMatrix, resolve_hrq_format, save_checkpoint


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
    return None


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
) -> QuantReport:
    """Replace eligible nn.Linear layers in-place using CPTC-TQIR, HRQ, or INT8.

    Vision/audio/MTP/drafter towers are preserved in BF16/FP16 by default. Set
    quantize_towers=True to quantize tower linear layers at tower_bits (default 4).
    When target_bpw is specified, per-layer bitwidths are allocated dynamically via
    sensitivity-weighted marginal distortion per byte (loom.sensitivity).
    When double_hadamard=True, layers use DoubleHadamardTrellisLinear (U W V^T).
    Set codec="hrq" (or "hrq25", "hrq_bp2b", "hrq_pair2b") with bits=2|2.5|3|4
    and optional lm_head_bits=4 to quantize layers into HRQLinear.
    Set lm_head_mode to "nf12", "trellis4", or "banded" to also compress lm_head
    (default "skip" leaves lm_head untouched).
    """
    if lm_head_mode not in ("skip", "nf12", "trellis4", "banded"):
        raise ValueError(
            f"lm_head_mode must be 'skip', 'nf12', 'trellis4', or 'banded', got {lm_head_mode!r}"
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

    cal_batches = (
        list(calibration_batches)
        if (lm_head_mode == "banded" and calibration_batches is not None)
        else calibration_batches
    )

    name_to_group: dict[str, int] = {}
    group_chunks: dict[int, list[torch.Tensor]] = {}
    group_refs: dict[int, int] = {}
    if (mode == "ldlq" or target_bpw is not None) and cal_batches is not None:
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

        specs: list[LayerSpec] = []
        for name, role in targets:
            if role == "shared_expert" and pol.shared_expert_bits >= 8:
                continue
            lin = model.get_submodule(name)
            assert isinstance(lin, nn.Linear)
            gid = name_to_group.get(name)
            h_diag = group_diags.get(gid) if gid is not None else None
            sens = score_layer_sensitivity(
                name=name,
                weight=lin.weight,
                role=role,
                hessian_diag=h_diag,
                total_layers=total_layers,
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
        plan = allocate_mixed_precision(
            specs,
            target_bpw=target_bpw,
            min_bits=min_bits,
            max_bits=max_bits,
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
    offload_cuda = first_dev.type == "cuda" and n_total >= 32
    if offload_cuda:
        model.to("cpu")
        torch.cuda.empty_cache()

    sibling_seeds: dict[tuple[str, str], int] = {}

    for idx, (name, role) in enumerate(targets):
        lin = model.get_submodule(name)
        assert isinstance(lin, nn.Linear)
        # Measure FP16 baseline bytes (2 bytes/param) matching standard LLM serving.
        orig_bytes += lin.weight.numel() * 2
        orig_dev = first_dev if offload_cuda else lin.weight.device
        by_role[role] = by_role.get(role, 0) + 1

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

        sib_key = _sibling_seed_key(name)
        if sib_key is not None:
            layer_seed = sibling_seeds.setdefault(sib_key, seed + idx)
        else:
            layer_seed = seed + idx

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
                )
            else:
                repl = TrellisLinear.from_linear(
                    lin,
                    bits=int(layer_bits),
                    trellis_depth=pol.trellis_depth,
                    mode=mode,
                    hessian=hess,
                    beam_width=pol.beam_width,
                    seed=layer_seed,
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


def export_quantized_model(
    model: nn.Module,
    path: str,
    include_unquantized: bool = False,
    drop_mtp: bool = False,
) -> int:
    """Export quantized layers (and optionally preserved vision/audio/MTP/head weights) to Safetensors."""
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    quantized_prefixes: set[str] = set()

    for name, mod in model.named_modules():
        if isinstance(mod, TrellisLinear):
            if any(name.startswith(p + ".") for p in quantized_prefixes):
                continue
            qms[name] = mod.to_quantized_matrix()
            quantized_prefixes.add(name)
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
        elif type(mod).__name__ == "DoubleHadamardTrellisLinear" and hasattr(mod, "inner"):
            qms[name] = mod.inner.to_quantized_matrix()
            quantized_prefixes.add(name)
            extra[f"{name}.signs_out"] = mod.signs_out.detach().cpu()
            if mod.bias is not None:
                extra[f"{name}.bias"] = mod.bias.data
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

    save_checkpoint(path, qms, extra_tensors=extra)
    return len(qms)
