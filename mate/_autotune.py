"""Per-shape, per-GPU autotuner for batched M=2..16 Trellis linear kernels."""
from __future__ import annotations

import json
import os
import re
import statistics
import tempfile
from pathlib import Path
from typing import Any

import torch

from . import cuda_ext

AUTOTUNE_BUCKETS: tuple[int, ...] = (4, 8, 16)
IMMA_MODE_AUTO = 0
IMMA_MODE_STREAMK = 1
IMMA_MODE_NO_STREAMK = 2
IMMA_MODE_COAL = 3
VALID_MODES: tuple[str, ...] = ("streamk", "no_streamk", "coal", "dp4a", "true_t2tc")

_MODE_TO_IMMA_KERNEL_MODE: dict[str, int] = {
    "streamk": IMMA_MODE_STREAMK,
    "no_streamk": IMMA_MODE_NO_STREAMK,
    "coal": IMMA_MODE_COAL,
}
_MANUAL_OVERRIDE_ENVS: tuple[str, ...] = (
    "MATE_USE_IMMA_M8",
    "MATE_BATCHED_KERNEL",
    "MATE_IMMA_STREAMK",
    "MATE_IMMA_COAL",
    "MATE_IMMA_PAIRLUT",
)


def autotune_enabled() -> bool:
    """Return True when automatic per-shape kernel tuning is active."""
    raw = os.environ.get("MATE_AUTOTUNE", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if os.environ.get("MATE_FORCE_T2TC", "0").strip() == "1":
        return False
    for name in _MANUAL_OVERRIDE_ENVS:
        if os.environ.get(name, "").strip() != "":
            return False
    return True


def bucket_for_m(m_rows: int) -> int:
    """Map actual M row count in 2..16 onto its tuned representative M bucket."""
    if m_rows <= 4:
        return 4
    if m_rows <= 8:
        return 8
    return 16


def _sanitize_gpu_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "gpu"


def cache_path_for_device(device: torch.device | int | None = None) -> Path:
    """Return per-GPU autotune cache JSON path."""
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    else:
        dev_idx = int(device)
    props = torch.cuda.get_device_properties(dev_idx)
    slug = _sanitize_gpu_slug(props.name)
    sm_count = int(props.multi_processor_count)
    env_dir = os.environ.get("MATE_AUTOTUNE_CACHE_DIR", "").strip()
    cache_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "mate_cuda_ext")
    return cache_dir / f"autotune_{slug}_cc{props.major}{props.minor}_sm{sm_count}_v1.json"


def _shape_group_id(layer: Any) -> tuple[int, int, int, int, int, bool]:
    return (
        int(layer.out_features),
        int(layer.padded_in),
        int(layer.bits),
        int(layer.trellis_depth),
        int(layer.subspace_dim),
        getattr(layer, "svh", None) is not None,
    )


def shape_key(layer: Any, out_dtype_code: int, bucket: int) -> str:
    """Build deterministic string cache key for a layer shape, dtype code, and M bucket."""
    out_f, pad_in, bits, depth, sdim, has_svh = _shape_group_id(layer)
    return (
        f"{out_f}x{pad_in}_b{bits}_l{depth}_s{sdim}"
        f"_svh{int(has_svh)}_dt{int(out_dtype_code)}_m{int(bucket)}"
    )


def load_cache(path: Path) -> dict[str, str]:
    """Read cached mode table from JSON, returning {} on missing or invalid data."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, str) and val in VALID_MODES:
            out[key] = val
    return out


def save_cache(path: Path, entries: dict[str, str]) -> None:
    """Atomically write cached mode table to JSON, ignoring filesystem errors."""
    tmp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".tmp.",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(entries, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def collect_trellis_linears(root: Any) -> list[Any]:
    """Collect unique TrellisLinear modules recursively, including fused runner specs."""
    from .linear import TrellisLinear

    found: list[Any] = []
    seen_ids: set[int] = set()
    found_ids: set[int] = set()
    stack: list[Any] = [root]

    while stack:
        obj = stack.pop()
        if obj is None:
            continue
        if isinstance(obj, (bool, int, float, str, bytes, bytearray, torch.Tensor)):
            continue
        oid = id(obj)
        if oid in seen_ids:
            continue
        seen_ids.add(oid)

        if isinstance(obj, TrellisLinear):
            if oid not in found_ids:
                found_ids.add(oid)
                found.append(obj)
            continue

        if isinstance(obj, torch.nn.Module):
            for mod in obj.modules():
                if isinstance(mod, TrellisLinear):
                    mid = id(mod)
                    if mid not in found_ids:
                        found_ids.add(mid)
                        found.append(mod)
            continue

        if isinstance(obj, (list, tuple, set)):
            stack.extend(reversed(list(obj)))
            continue

        if isinstance(obj, dict):
            stack.extend(reversed(list(obj.values())))
            continue

        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            stack.extend(reversed(list(obj_dict.values())))

    return found


def _is_layer_eligible(layer: Any) -> bool:
    packed = getattr(layer, "packed", None)
    if not isinstance(packed, torch.Tensor) or not packed.is_cuda:
        return False
    if not bool(getattr(layer, "_is_poly_alu", False)):
        return False
    bits = int(getattr(layer, "bits", 0))
    depth = int(getattr(layer, "trellis_depth", 0))
    sdim = int(getattr(layer, "subspace_dim", 0))
    if sdim not in (64, 128):
        return False
    if bits == 3:
        return depth == 10
    if bits == 4:
        return 6 <= depth <= 12
    return False


def dispatch_batched_mode(
    layer: Any,
    x2d: torch.Tensor,
    sc2d: torch.Tensor,
    x_bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    mode: str,
) -> tuple[torch.Tensor, bool]:
    """Execute one batched TrellisLinear projection under a selected autotuned mode."""
    m_rows = int(x2d.shape[0])
    out_features = int(layer.out_features)
    padded_in = int(layer.padded_in)
    bits = int(layer.bits)
    trellis_depth = int(layer.trellis_depth)
    a0 = int(layer.a0)
    a1 = int(layer.a1)
    subspace_dim = int(layer.subspace_dim)
    svh = getattr(layer, "svh", None)

    imma_kmode = _MODE_TO_IMMA_KERNEL_MODE.get(mode)
    if imma_kmode is not None:
        n_blocks_64 = padded_in // 64
        imma_xb = (
            x_bias
            if (
                x_bias is not None
                and x_bias.dtype == torch.int32
                and x_bias.numel() >= m_rows * n_blocks_64
            )
            else None
        )
        y = cuda_ext._ops_gemv.trellis_ih4_imma_m8(
            x2d,
            sc2d,
            layer.packed,
            layer.tile_scales,
            layer.lut_f32,
            out_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim=subspace_dim,
            out_dtype=out_dtype,
            svh=svh,
            x_bias=imma_xb,
            kernel_mode=imma_kmode,
        )
        return y, (svh is not None)

    ext = cuda_ext.get_cuda_ext()
    code = int(cuda_ext._ops_gemv.dtype_to_code(out_dtype))
    if mode == "dp4a":
        n_blocks_64 = padded_in // 64
        dp4a_xb = (
            x_bias
            if (
                x_bias is not None
                and x_bias.dtype == torch.int32
                and x_bias.numel() >= m_rows * n_blocks_64
            )
            else None
        )
        fn = getattr(
            ext,
            "mate_cuda_trellis_gemv_v3_i8_batched_preq",
            ext.mate_cuda_trellis_gemv_v3_i8_preq,
        )
        y = fn(
            x2d,
            sc2d,
            layer.packed,
            layer.tile_scales,
            layer.lut_f32,
            out_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
            code,
            None,
            dp4a_xb,
            svh,
        )
        return y, (svh is not None)

    if mode == "true_t2tc":
        y = ext.mate_cuda_trellis_gemm_t2tc(
            x2d,
            sc2d,
            layer.packed,
            layer.tile_scales,
            layer.lut_f32,
            None,
            out_features,
            padded_in,
            subspace_dim,
            bits,
            trellis_depth,
            a0,
            a1,
            code,
            False,
            False,
            0,
        )
        return y, False

    raise ValueError(f"Unknown batched autotune mode: {mode!r}")


def _candidate_modes(ext: Any, layer: Any) -> list[str]:
    modes = ["streamk", "no_streamk"]
    if int(layer.bits) == 3 and int(layer.subspace_dim) == 64:
        modes.append("coal")
    if hasattr(ext, "mate_cuda_trellis_gemv_v3_i8_batched_preq") and int(layer.trellis_depth) <= 10:
        modes.append("dp4a")
    modes.append("true_t2tc")
    return modes


def _benchmark_mode_us(
    layer: Any,
    x2d: torch.Tensor,
    sc2d: torch.Tensor,
    xb: torch.Tensor,
    out_dtype: torch.dtype,
    mode: str,
    *,
    warmup: int = 2,
    iters: int = 7,
) -> float:
    svh = getattr(layer, "svh", None)
    svh_f32 = svh.to(dtype=torch.float32) if svh is not None else None

    def _run_once() -> None:
        y, svh_fused = dispatch_batched_mode(layer, x2d, sc2d, xb, out_dtype, mode)
        if svh_f32 is not None and not svh_fused:
            _ = (y.to(torch.float32) * svh_f32).to(out_dtype)

    for _ in range(warmup):
        _run_once()
    torch.cuda.synchronize(x2d.device)

    dts_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _run_once()
        end.record()
        torch.cuda.synchronize(x2d.device)
        dts_ms.append(float(start.elapsed_time(end)))
    return statistics.median(dts_ms) * 1000.0


def autotune_trellis_linears(
    root: Any,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, str]:
    """Tune batched M=4/8/16 kernel mode per unique shape on GPU, cached to disk."""
    if not autotune_enabled():
        return {}
    if not torch.cuda.is_available() or not cuda_ext.is_available():
        return {}
    if torch.cuda.is_current_stream_capturing():
        return {}

    try:
        ext = cuda_ext.get_cuda_ext()
    except Exception:
        return {}
    if not hasattr(ext, "mate_cuda_trellis_ih4_imma_m8") or not hasattr(
        ext, "mate_cuda_trellis_gemm_t2tc"
    ):
        return {}

    eligible = [mod for mod in collect_trellis_linears(root) if _is_layer_eligible(mod)]
    if not eligible:
        return {}

    groups: dict[tuple[int, int, int, int, int, bool], list[Any]] = {}
    for layer in eligible:
        groups.setdefault(_shape_group_id(layer), []).append(layer)

    dev = eligible[0].packed.device
    cpath = cache_path_for_device(dev)
    cached = load_cache(cpath)
    out_dtype_code = int(cuda_ext._ops_gemv.dtype_to_code(out_dtype))

    dirty = False
    selected: dict[str, str] = {}
    group_winners: dict[tuple[int, int, int, int, int, bool], dict[int, str]] = {}

    for gid, group_layers in groups.items():
        rep = group_layers[0]
        cands = _candidate_modes(ext, rep)
        bucket_map: dict[int, str] = {}
        layer_dev = rep.packed.device
        pad_in = int(rep.padded_in)
        sdim = int(rep.subspace_dim)
        n_groups = pad_in // sdim
        n_blk64 = pad_in // 64

        for bucket in AUTOTUNE_BUCKETS:
            key = shape_key(rep, out_dtype_code, bucket)
            cached_mode = cached.get(key)
            if cached_mode is not None and cached_mode in cands:
                bucket_map[bucket] = cached_mode
                selected[key] = cached_mode
                continue

            x2d = torch.randint(-64, 64, (bucket, pad_in), dtype=torch.int8, device=layer_dev)
            sc2d = torch.full((bucket, n_groups), 0.02, dtype=torch.float32, device=layer_dev)
            xb = torch.zeros((bucket, n_blk64), dtype=torch.int32, device=layer_dev)
            timings: dict[str, float] = {}
            try:
                for mode in cands:
                    timings[mode] = _benchmark_mode_us(
                        rep, x2d, sc2d, xb, out_dtype, mode
                    )
            except TypeError:
                # Older prebuilt binary without kernel_mode support: fall back cleanly.
                del x2d, sc2d, xb
                return {}
            del x2d, sc2d, xb

            best_mode = min(timings, key=lambda m: timings[m])
            bucket_map[bucket] = best_mode
            selected[key] = best_mode
            cached[key] = best_mode
            dirty = True

        group_winners[gid] = bucket_map

    if dirty:
        save_cache(cpath, cached)

    for gid, group_layers in groups.items():
        bmap = group_winners[gid]
        for layer in group_layers:
            layer._batched_mode_by_bucket = dict(bmap)

    return selected
