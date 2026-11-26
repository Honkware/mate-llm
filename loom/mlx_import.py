"""Pure-PyTorch MLX affine, FP8 block-scaled, and FP4 (MXFP4/NVFP4) checkpoint importers.

Zero dependency on Apple ``mlx`` -- works on Linux/CUDA/ROCm/CPU using PyTorch + Safetensors.
Provides unified format detection (``detect_checkpoint_format``) and direct Loom CPTC-TQIR
converters for MLX, FP8, MXFP4, and NVFP4 checkpoints (both single and sharded).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from ._import_common import (
    GGUF_MAGIC,
    _SafetensorsShardReader,
    _load_config_json,
    _store_or_quantize_tensor,
)
from ._policy import RoleQuantPolicy, classify_module_role
from .hf import QuantReport
from .quantize import QuantizedMatrix, save_checkpoint

FP4_E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_FP4_LUT_CACHE: dict[str, torch.Tensor] = {}


def _fp4_e2m1_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32, device=device)
        _FP4_LUT_CACHE[key] = lut
    return lut


def _as_uint8_bytes(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.uint8:
        return t.contiguous()
    if t.dtype in (torch.uint32, torch.int32, torch.uint16, torch.int16, torch.int8):
        return t.contiguous().view(torch.uint8)
    raise TypeError(f"expected packed integer tensor (uint8/uint32/int32), got {t.dtype}")


def pack_mlx_affine(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integer codes ``[..., D]`` into little-endian ``uint32`` words matching MLX."""
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"MLX affine bits must be one of (2, 3, 4, 6, 8), got {bits}")
    if q.ndim < 1:
        raise ValueError(f"expected tensor with ndim >= 1, got shape {tuple(q.shape)}")
    d_dim = q.shape[-1]
    if (d_dim * bits) % 32 != 0:
        raise ValueError(f"last dim {d_dim} * bits {bits} must be divisible by 32")

    leading = q.shape[:-1]
    mask = (1 << bits) - 1
    codes = (q.to(torch.int64) & mask).reshape(-1, d_dim)
    rows = codes.shape[0]

    if bits in (2, 4, 8):
        per_word = 32 // bits
        shifts = torch.arange(per_word, dtype=torch.int64, device=q.device) * bits
        grouped = codes.reshape(rows, d_dim // per_word, per_word)
        words = (grouped << shifts).sum(dim=-1)
        out = words.to(torch.uint32)
        return out.reshape(*leading, d_dim // per_word).contiguous()

    if bits == 3:
        # 8 x 3-bit values pack contiguously into 3 bytes (LSB-first).
        g = codes.reshape(rows, d_dim // 8, 8)
        b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 0x3) << 6)
        b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 0x1) << 7)
        b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
        raw = torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).reshape(rows, -1).contiguous()
        return raw.view(torch.uint32).reshape(*leading, (d_dim * 3) // 32).contiguous()

    # bits == 6: 4 x 6-bit values pack contiguously into 3 bytes (LSB-first).
    g = codes.reshape(rows, d_dim // 4, 4)
    b0 = g[..., 0] | ((g[..., 1] & 0x3) << 6)
    b1 = (g[..., 1] >> 2) | ((g[..., 2] & 0xF) << 4)
    b2 = (g[..., 2] >> 4) | (g[..., 3] << 2)
    raw = torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).reshape(rows, -1).contiguous()
    return raw.view(torch.uint32).reshape(*leading, (d_dim * 6) // 32).contiguous()


def dequantize_mlx_affine(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor | None,
    bits: int,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize MLX affine quantized weights (bits in 2, 3, 4, 6, 8) in pure PyTorch.

    Matches ``mlx.core.quantize`` little-endian ``uint32`` bit packing:
    - 2/4/8-bit: ``32 // bits`` values per ``uint32`` word (LSB-first)
    - 3/6-bit: contiguous little-endian bit-stream across ``uint32`` words
      (8 values per 3 bytes for 3-bit, 4 values per 3 bytes for 6-bit)

    Applies ``w = q * scale + bias`` per group of ``group_size`` along the last axis.
    """
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"MLX affine bits must be one of (2, 3, 4, 6, 8), got {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if qweight.ndim < 1:
        raise ValueError(f"expected qweight with ndim >= 1, got shape {tuple(qweight.shape)}")
    if qweight.dtype not in (torch.uint32, torch.int32):
        raise TypeError(f"expected uint32 or int32 qweight, got {qweight.dtype}")

    leading = qweight.shape[:-1]
    packed_words = qweight.shape[-1]
    total_bits = packed_words * 32
    if total_bits % bits != 0:
        raise ValueError(f"packed width {packed_words} uint32 words is not divisible by {bits} bits")
    out_dim = total_bits // bits
    if out_dim % group_size != 0:
        raise ValueError(f"unpacked last dim {out_dim} is not divisible by group_size={group_size}")
    n_groups = out_dim // group_size
    expected_scale_shape = (*leading, n_groups)
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"scales shape {tuple(scales.shape)} does not match expected {expected_scale_shape}"
        )
    if biases is not None and tuple(biases.shape) != expected_scale_shape:
        raise ValueError(
            f"biases shape {tuple(biases.shape)} does not match expected {expected_scale_shape}"
        )

    device = qweight.device
    raw_bytes = qweight.contiguous().view(torch.uint8).reshape(-1, packed_words * 4).to(torch.int32)
    rows = raw_bytes.shape[0]

    if bits == 8:
        q = raw_bytes.to(torch.float32)
    elif bits == 4:
        lo = raw_bytes & 0x0F
        hi = (raw_bytes >> 4) & 0x0F
        q = torch.stack((lo, hi), dim=-1).reshape(rows, out_dim).to(torch.float32)
    elif bits == 2:
        q0 = raw_bytes & 0x03
        q1 = (raw_bytes >> 2) & 0x03
        q2 = (raw_bytes >> 4) & 0x03
        q3 = (raw_bytes >> 6) & 0x03
        q = torch.stack((q0, q1, q2, q3), dim=-1).reshape(rows, out_dim).to(torch.float32)
    elif bits == 3:
        # 3 bytes -> 8 x 3-bit little-endian values.
        triples = raw_bytes.reshape(rows, -1, 3)
        b0 = triples[..., 0]
        b1 = triples[..., 1]
        b2 = triples[..., 2]
        q0 = b0 & 0x07
        q1 = (b0 >> 3) & 0x07
        q2 = ((b0 >> 6) | (b1 << 2)) & 0x07
        q3 = (b1 >> 1) & 0x07
        q4 = (b1 >> 4) & 0x07
        q5 = ((b1 >> 7) | (b2 << 1)) & 0x07
        q6 = (b2 >> 2) & 0x07
        q7 = (b2 >> 5) & 0x07
        q = torch.stack((q0, q1, q2, q3, q4, q5, q6, q7), dim=-1).reshape(rows, out_dim).to(
            torch.float32
        )
    else:
        # bits == 6: 3 bytes -> 4 x 6-bit little-endian values.
        triples = raw_bytes.reshape(rows, -1, 3)
        b0 = triples[..., 0]
        b1 = triples[..., 1]
        b2 = triples[..., 2]
        q0 = b0 & 0x3F
        q1 = ((b0 >> 6) | (b1 << 2)) & 0x3F
        q2 = ((b1 >> 4) | (b2 << 4)) & 0x3F
        q3 = (b2 >> 2) & 0x3F
        q = torch.stack((q0, q1, q2, q3), dim=-1).reshape(rows, out_dim).to(torch.float32)

    q = q.reshape(*leading, n_groups, group_size)
    sc = scales.to(device=device, dtype=torch.float32).unsqueeze(-1)
    w = q * sc
    if biases is not None:
        w = w + biases.to(device=device, dtype=torch.float32).unsqueeze(-1)
    return w.reshape(*leading, out_dim).contiguous()


def dequantize_fp8_block_scaled(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Dequantize DeepSeek / Qwen3-FP8 / Qwen3.6-FP8 block-scaled FP8 weights to FP32.

    Supports 2D ``[M, K]`` and 3D ``[E, M, K]`` FP8 tensors with ``scale_inv`` of shape
    ``[..., ceil(M / bm), ceil(K / bk)]``, as well as scalar or per-row scales.
    """
    if weight_fp8.ndim < 2:
        raise ValueError(f"expected weight_fp8 with ndim >= 2, got shape {tuple(weight_fp8.shape)}")
    bm, bk = int(block_size[0]), int(block_size[1])
    if bm <= 0 or bk <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    w_f32 = weight_fp8.to(torch.float32)
    sc = scale_inv.to(device=w_f32.device, dtype=torch.float32)

    if sc.ndim == 0 or sc.numel() == 1:
        return (w_f32 * sc.reshape(())).contiguous()

    m_dim, k_dim = w_f32.shape[-2], w_f32.shape[-1]
    if sc.ndim == w_f32.ndim - 1 and sc.shape == w_f32.shape[:-1]:
        return (w_f32 * sc.unsqueeze(-1)).contiguous()
    if sc.shape == w_f32.shape or (
        sc.ndim == w_f32.ndim and sc.shape[:-2] == w_f32.shape[:-2] and (sc.shape[-2] in (1, m_dim) and sc.shape[-1] in (1, k_dim))
    ):
        return (w_f32 * sc).contiguous()

    exp_m = math.ceil(m_dim / bm)
    exp_k = math.ceil(k_dim / bk)
    expected_shape = (*w_f32.shape[:-2], exp_m, exp_k)
    if tuple(sc.shape) != expected_shape:
        raise ValueError(
            f"scale_inv shape {tuple(sc.shape)} does not match expected {expected_shape} "
            f"for weight shape {tuple(w_f32.shape)} and block_size={block_size}"
        )

    sc_full = sc.repeat_interleave(bm, dim=-2).repeat_interleave(bk, dim=-1)
    return (w_f32 * sc_full[..., :m_dim, :k_dim]).contiguous()


def pack_fp4_e2m1_nibbles(indices: torch.Tensor) -> torch.Tensor:
    """Pack FP4 E2M1 nibble indices ``[..., 2 * M]`` (0..15) into ``[..., M]`` uint8 bytes."""
    if indices.ndim < 1 or indices.shape[-1] % 2 != 0:
        raise ValueError(f"expected even last dimension, got shape {tuple(indices.shape)}")
    idx = (indices.to(torch.uint8) & 0x0F).reshape(*indices.shape[:-1], indices.shape[-1] // 2, 2)
    return (idx[..., 0] | (idx[..., 1] << 4)).contiguous()


def _unpack_fp4_e2m1_bytes(packed_u8: torch.Tensor) -> torch.Tensor:
    lut = _fp4_e2m1_lut(packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)
    return lut[nibbles]


def _decode_e8m0_scales(scales_e8m0: torch.Tensor, device: torch.device) -> torch.Tensor:
    if hasattr(torch, "float8_e8m0fnu") and scales_e8m0.dtype == torch.float8_e8m0fnu:
        return scales_e8m0.to(device=device, dtype=torch.float32)
    if scales_e8m0.dtype == torch.uint8:
        exp = scales_e8m0.to(device=device, dtype=torch.int32)
        return torch.ldexp(torch.ones(exp.shape, dtype=torch.float32, device=device), exp - 127)
    if scales_e8m0.dtype == torch.int8:
        exp = scales_e8m0.contiguous().view(torch.uint8).to(device=device, dtype=torch.int32)
        return torch.ldexp(torch.ones(exp.shape, dtype=torch.float32, device=device), exp - 127)
    if scales_e8m0.is_floating_point():
        return scales_e8m0.to(device=device, dtype=torch.float32)
    raise TypeError(f"unsupported E8M0 scale dtype {scales_e8m0.dtype}")


def dequantize_mxfp4(
    blocks_u8: torch.Tensor,
    scales_e8m0: torch.Tensor,
) -> torch.Tensor:
    """Dequantize OCP MXFP4 weights (32 FP4 E2M1 weights per E8M0 scale) to FP32.

    Supports both:
    - Blocked ``gpt-oss`` / ``Mxfp4Config`` layout: ``blocks_u8`` of shape
      ``[..., num_blocks, 16]`` and ``scales_e8m0`` of shape ``[..., num_blocks]``.
    - Flat packed layout: ``blocks_u8`` of shape ``[..., K // 2]`` (uint8, or uint32/int32)
      and ``scales_e8m0`` of shape ``[..., K // 32]``.
    """
    raw = _as_uint8_bytes(blocks_u8)
    device = raw.device

    if (
        raw.ndim == scales_e8m0.ndim + 1
        and raw.shape[-1] == 16
        and tuple(raw.shape[:-1]) == tuple(scales_e8m0.shape)
    ):
        blocks = raw  # [..., num_blocks, 16]
        leading = scales_e8m0.shape[:-1]
        num_blocks = scales_e8m0.shape[-1]
    else:
        if raw.ndim != scales_e8m0.ndim:
            raise ValueError(
                f"incompatible MXFP4 shapes: blocks={tuple(raw.shape)}, scales={tuple(scales_e8m0.shape)}"
            )
        if tuple(raw.shape[:-1]) != tuple(scales_e8m0.shape[:-1]):
            raise ValueError(
                f"leading dims mismatch: blocks={tuple(raw.shape)}, scales={tuple(scales_e8m0.shape)}"
            )
        num_blocks = scales_e8m0.shape[-1]
        if raw.shape[-1] != num_blocks * 16:
            raise ValueError(
                f"expected {num_blocks * 16} packed bytes for {num_blocks} MXFP4 blocks, got {raw.shape[-1]}"
            )
        leading = scales_e8m0.shape[:-1]
        blocks = raw.reshape(*leading, num_blocks, 16)

    vals = _unpack_fp4_e2m1_bytes(blocks)  # [..., num_blocks, 32]
    scales = _decode_e8m0_scales(scales_e8m0, device=device)  # [..., num_blocks]
    out = vals * scales.unsqueeze(-1)
    return out.reshape(*leading, num_blocks * 32).contiguous()


def _decode_fp8_e4m3_scales(weight_scale_fp8: torch.Tensor, device: torch.device) -> torch.Tensor:
    if weight_scale_fp8.dtype == torch.float8_e4m3fn:
        return weight_scale_fp8.to(device=device, dtype=torch.float32)
    if weight_scale_fp8.dtype in (torch.uint8, torch.int8):
        return weight_scale_fp8.contiguous().view(torch.float8_e4m3fn).to(
            device=device, dtype=torch.float32
        )
    if weight_scale_fp8.is_floating_point():
        return weight_scale_fp8.to(device=device, dtype=torch.float32)
    raise TypeError(f"unsupported NVFP4 scale dtype {weight_scale_fp8.dtype}")


def dequantize_nvfp4(
    weight_u8: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_scale_2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Dequantize NVIDIA NVFP4 weights (16 FP4 E2M1 weights per FP8 E4M3 scale) to FP32.

    Accepts ``weight_scale_fp8`` as ``float8_e4m3fn``, raw ``uint8``/``int8`` E4M3 bytes,
    or floating-point tensors, multiplied by optional per-tensor or per-expert FP32
    ``weight_scale_2`` (ModelOpt / compressed-tensors NVFP4 layout).
    """
    raw = _as_uint8_bytes(weight_u8)
    device = raw.device

    if (
        raw.ndim == weight_scale_fp8.ndim + 1
        and raw.shape[-1] == 8
        and tuple(raw.shape[:-1]) == tuple(weight_scale_fp8.shape)
    ):
        blocks = raw
        leading = weight_scale_fp8.shape[:-1]
        num_blocks = weight_scale_fp8.shape[-1]
    else:
        if raw.ndim != weight_scale_fp8.ndim:
            raise ValueError(
                f"incompatible NVFP4 shapes: weight={tuple(raw.shape)}, scale={tuple(weight_scale_fp8.shape)}"
            )
        if tuple(raw.shape[:-1]) != tuple(weight_scale_fp8.shape[:-1]):
            raise ValueError(
                f"leading dims mismatch: weight={tuple(raw.shape)}, scale={tuple(weight_scale_fp8.shape)}"
            )
        num_blocks = weight_scale_fp8.shape[-1]
        if raw.shape[-1] != num_blocks * 8:
            raise ValueError(
                f"expected {num_blocks * 8} packed bytes for {num_blocks} NVFP4 blocks, got {raw.shape[-1]}"
            )
        leading = weight_scale_fp8.shape[:-1]
        blocks = raw.reshape(*leading, num_blocks, 8)

    vals = _unpack_fp4_e2m1_bytes(blocks)  # [..., num_blocks, 16]
    scales = _decode_fp8_e4m3_scales(weight_scale_fp8, device=device)  # [..., num_blocks]
    out = (vals * scales.unsqueeze(-1)).reshape(*leading, num_blocks * 16)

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


def _collect_safetensors_header_info(
    path: Path,
) -> tuple[dict[str, str], dict[str, tuple[tuple[int, ...], str]], Path]:
    """Read only safetensors headers (zero tensor payload I/O) for format detection."""
    shard_paths: list[Path] = []
    root_dir = path.parent if path.is_file() else path

    if path.is_file() and path.suffix == ".safetensors":
        shard_paths = [path]
    elif path.is_file() and path.name.endswith(".index.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        seen: list[Path] = []
        for rel in data.get("weight_map", {}).values():
            sp = path.parent / rel
            if sp not in seen and sp.is_file():
                seen.append(sp)
        shard_paths = seen
    elif path.is_dir():
        idx = path / "model.safetensors.index.json"
        if not idx.is_file():
            idxs = sorted(path.glob("*.safetensors.index.json"))
            idx = idxs[0] if idxs else None
        if idx is not None and idx.is_file():
            data = json.loads(idx.read_text(encoding="utf-8"))
            seen = []
            for rel in data.get("weight_map", {}).values():
                sp = path / rel
                if sp not in seen and sp.is_file():
                    seen.append(sp)
            shard_paths = seen
        else:
            shard_paths = sorted(path.glob("*.safetensors"))

    metadata: dict[str, str] = {}
    tensor_info: dict[str, tuple[tuple[int, ...], str]] = {}
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            if not metadata:
                metadata = dict(f.metadata() or {})
            for k in f.keys():
                sl = f.get_slice(k)
                tensor_info[k] = (tuple(sl.get_shape()), str(sl.get_dtype()))
    return metadata, tensor_info, root_dir


def detect_checkpoint_format(path: str | Path) -> str:
    """Detect checkpoint format from file or directory without loading weight payloads.

    Returns one of: ``"loom"``, ``"gguf"``, ``"exl3"``, ``"mlx"``, ``"fp8"``,
    ``"nvfp4"``, ``"mxfp4"``, ``"hf"``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint path not found: {p}")

    if p.is_file():
        if p.suffix.lower() == ".gguf":
            return "gguf"
        with p.open("rb") as f:
            if f.read(4) == GGUF_MAGIC:
                return "gguf"

    if p.is_dir():
        st_files = list(p.glob("*.safetensors"))
        idx_files = list(p.glob("*.safetensors.index.json"))
        gguf_files = list(p.glob("*.gguf"))
        if gguf_files and not st_files and not idx_files:
            return "gguf"

    metadata, tensor_info, root_dir = _collect_safetensors_header_info(p)
    if str(metadata.get("format", "")).startswith("loom"):
        return "loom"

    config = _load_config_json(root_dir)
    keys = set(tensor_info.keys())

    # 1. EXL3: *.trellis tensors or explicit exl3 quantization_config.
    qcfg = config.get("quantization_config") if isinstance(config.get("quantization_config"), dict) else {}
    q_mlx = config.get("quantization") if isinstance(config.get("quantization"), dict) else {}

    q_method = str(qcfg.get("quant_method", "")).lower()
    q_format = str(qcfg.get("format", "")).lower()
    q_algo = str(qcfg.get("quant_algo", "")).lower()
    mlx_mode = str(q_mlx.get("mode", "")).lower()

    if q_method == "exl3" or any(k.endswith(".trellis") for k in keys):
        return "exl3"

    # 2. NVFP4: config signals or *.weight_scale_2 marker tensor.
    if (
        "nvfp4" in q_method
        or "nvfp4" in q_format
        or "nvfp4" in q_algo
        or mlx_mode == "nvfp4"
        or any(k.endswith(".weight_scale_2") for k in keys)
    ):
        return "nvfp4"

    # 3. MXFP4: config signals, *_blocks/*_scales, *.blocks/*.scales, or uint8 weight + uint8 E8M0 scale.
    if (
        "mxfp4" in q_method
        or "mxfp4" in q_format
        or "mxfp4" in q_algo
        or mlx_mode == "mxfp4"
    ):
        return "mxfp4"
    for k in keys:
        if k.endswith("_blocks") and (k[: -len("_blocks")] + "_scales") in keys:
            return "mxfp4"
        if k.endswith(".blocks") and (k[: -len(".blocks")] + ".scales") in keys:
            return "mxfp4"
        if k.endswith(".weight"):
            prefix = k[: -len(".weight")]
            ws = f"{prefix}.weight_scale"
            if ws in keys:
                w_shape, w_dtype = tensor_info[k]
                s_shape, s_dtype = tensor_info[ws]
                if w_dtype == "U8" and s_dtype in ("U8", "F8_E8M0") and len(w_shape) >= 2 and len(s_shape) >= 2:
                    if w_shape[-1] == s_shape[-1] * 16:
                        return "mxfp4"
                    if w_shape[-1] == s_shape[-1] * 8:
                        return "nvfp4"
                if w_dtype == "U8" and s_dtype == "F8_E4M3":
                    return "nvfp4"

    # 4. AWQ / GPTQ: *.qweight + *.scales (+ *.qzeros).
    if q_method == "awq":
        return "awq"
    if q_method in ("gptq", "gptq_marlin", "exl2_gptq"):
        return "gptq"
    if any(k.endswith(".qweight") for k in keys):
        # Distinguish AWQ vs GPTQ from packing geometry or g_idx presence.
        if any(k.endswith(".g_idx") for k in keys):
            return "gptq"
        for k in keys:
            if k.endswith(".qweight"):
                pref = k[: -len(".qweight")]
                sc_k = f"{pref}.scales"
                if sc_k in tensor_info:
                    qw_sh, _ = tensor_info[k]
                    sc_sh, _ = tensor_info[sc_k]
                    if len(qw_sh) == 2 and len(sc_sh) == 2:
                        if qw_sh[1] == sc_sh[1]:
                            return "gptq"
                        return "awq"
        return "awq"

    # 5. bitsandbytes NF4: *.quant_state.bitsandbytes__nf4 or *.absmax.
    if q_method == "bitsandbytes" or any("bitsandbytes__nf4" in k for k in keys):
        return "bnb_nf4"
    for k in keys:
        if k.endswith(".weight.absmax") and k[: -len(".absmax")] in keys:
            return "bnb_nf4"

    # 6. MLX affine: config["quantization"] with bits/group_size, or uint32/int32 weights with scales/biases.
    if q_method == "mlx" or ("bits" in q_mlx and "group_size" in q_mlx and mlx_mode in ("", "affine")):
        return "mlx"
    for k in keys:
        if k.endswith(".scales"):
            prefix = k[: -len(".scales")]
            w_key = f"{prefix}.weight"
            b_key = f"{prefix}.biases"
            if w_key in keys:
                _, w_dtype = tensor_info[w_key]
                _, s_dtype = tensor_info[k]
                if w_dtype in ("U32", "I32") and (b_key in keys or s_dtype in ("F16", "BF16", "F32")):
                    return "mlx"

    # 7. FP8: config signals, *_scale_inv tensors, or F8_E4M3 / F8_E5M2 weights.
    if (
        "fp8" in q_method
        or "fp8" in q_format
        or "fp8" in q_algo
        or any(k.endswith("_scale_inv") for k in keys)
        or any(dt in ("F8_E4M3", "F8_E5M2") for _, dt in tensor_info.values())
    ):
        return "fp8"

    return "hf"


def _resolve_mlx_layer_params(
    prefix: str,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    config: dict[str, object],
) -> tuple[int, int]:
    """Determine (bits, group_size) for an MLX affine layer, supporting mixed-precision overrides."""
    q_cfg = config.get("quantization")
    if not isinstance(q_cfg, dict):
        q_cfg = config.get("quantization_config")
    if not isinstance(q_cfg, dict):
        q_cfg = {}

    default_gs = int(q_cfg.get("group_size", 64))
    default_bits = q_cfg.get("bits")

    layer_override = q_cfg.get(prefix)
    if not isinstance(layer_override, dict) and prefix.startswith("model."):
        layer_override = q_cfg.get(prefix[len("model.") :])
    if isinstance(layer_override, dict):
        gs = int(layer_override.get("group_size", default_gs))
        bits_val = layer_override.get("bits", default_bits)
    else:
        gs = default_gs
        bits_val = default_bits

    # Always verify/infer exact bits from packed tensor geometry for mixed-precision MLX models.
    s_groups = scales.shape[-1]
    w_words = qweight.shape[-1]
    denom = s_groups * gs
    if denom > 0 and (w_words * 32) % denom == 0:
        inferred = (w_words * 32) // denom
        if inferred in (2, 3, 4, 6, 8):
            return inferred, gs

    if bits_val is not None:
        return int(bits_val), gs
    raise ValueError(
        f"could not infer MLX bits for {prefix!r}: qweight={tuple(qweight.shape)}, "
        f"scales={tuple(scales.shape)}, group_size={gs}"
    )


def convert_mlx_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    seed: int = 0,
    mode: str = "mse",
) -> QuantReport:
    """Convert an MLX affine Safetensors checkpoint directory into a Loom CPTC-TQIR checkpoint."""
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)

        mlx_prefixes: list[str] = []
        consumed: set[str] = set()
        for key in all_keys:
            if key.endswith(".scales"):
                prefix = key[: -len(".scales")]
                if f"{prefix}.weight" in key_set:
                    mlx_prefixes.append(prefix)

        for idx, prefix in enumerate(mlx_prefixes):
            w_key = f"{prefix}.weight"
            s_key = f"{prefix}.scales"
            b_key = f"{prefix}.biases"

            qw = reader.get_tensor(w_key)
            sc = reader.get_tensor(s_key)
            bi = reader.get_tensor(b_key) if b_key in key_set else None
            consumed.add(w_key)
            consumed.add(s_key)
            if b_key in key_set:
                consumed.add(b_key)

            if qw.dtype in (torch.uint32, torch.int32):
                bits, group_size = _resolve_mlx_layer_params(prefix, qw, sc, config)
                weight = dequantize_mlx_affine(qw, sc, bi, bits=bits, group_size=group_size)
            else:
                weight = qw.to(torch.float32)
            del qw, sc, bi

            n_q, ob, qb = _store_or_quantize_tensor(
                w_key,
                weight,
                pol,
                mode,
                seed + idx,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del weight

        base_idx = len(mlx_prefixes)
        for offset, key in enumerate(all_keys):
            if key in consumed:
                continue
            tensor = reader.get_tensor(key)
            n_q, ob, qb = _store_or_quantize_tensor(
                key,
                tensor,
                pol,
                mode,
                seed + base_idx + offset,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del tensor

    model_meta: dict[str, object] = {"source_format": "mlx"}
    if moe_3d_shapes:
        model_meta["moe_3d_shapes"] = moe_3d_shapes
    if "model_type" in config:
        model_meta["model_type"] = config["model_type"]

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )


def _resolve_fp8_block_size(config: dict[str, object]) -> tuple[int, int]:
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict):
        bs = qcfg.get("weight_block_size")
        if isinstance(bs, (list, tuple)) and len(bs) == 2:
            return int(bs[0]), int(bs[1])
    return (128, 128)


def convert_fp8_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    seed: int = 0,
    mode: str = "mse",
) -> QuantReport:
    """Convert an FP8 block-scaled Safetensors checkpoint directory into Loom CPTC-TQIR."""
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)
        block_size = _resolve_fp8_block_size(config)

        consumed: set[str] = set()
        fp8_pairs: list[tuple[str, str]] = []
        for key in all_keys:
            if key.endswith("_scale_inv"):
                weight_key = key[: -len("_scale_inv")]
                if weight_key in key_set:
                    fp8_pairs.append((weight_key, key))
                    consumed.add(weight_key)
                    consumed.add(key)

        for idx, (w_key, s_key) in enumerate(fp8_pairs):
            w_fp8 = reader.get_tensor(w_key)
            sc_inv = reader.get_tensor(s_key)
            weight = dequantize_fp8_block_scaled(w_fp8, sc_inv, block_size=block_size)
            del w_fp8, sc_inv

            n_q, ob, qb = _store_or_quantize_tensor(
                w_key,
                weight,
                pol,
                mode,
                seed + idx,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del weight

        base_idx = len(fp8_pairs)
        for offset, key in enumerate(all_keys):
            if key in consumed:
                continue
            if key.endswith(".input_scale") or key.endswith(".activation_scale"):
                continue
            tensor = reader.get_tensor(key)
            if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                tensor = tensor.to(torch.float32)
            n_q, ob, qb = _store_or_quantize_tensor(
                key,
                tensor,
                pol,
                mode,
                seed + base_idx + offset,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del tensor

    model_meta: dict[str, object] = {
        "source_format": "fp8",
        "fp8_block_size": list(block_size),
    }
    if moe_3d_shapes:
        model_meta["moe_3d_shapes"] = moe_3d_shapes
    if "model_type" in config:
        model_meta["model_type"] = config["model_type"]

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )


def convert_fp4_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    seed: int = 0,
    mode: str = "mse",
) -> QuantReport:
    """Convert an MXFP4 or NVFP4 Safetensors checkpoint directory into Loom CPTC-TQIR.

    Handles both 2D dense and 3D MoE expert FP4 tensors across naming conventions:
    - MXFP4: ``*_blocks`` / ``*_scales`` (gpt-oss), ``*.blocks`` / ``*.scales``,
      ``*.weight`` + ``*.weight_scale`` (uint8 E8M0, 32 weights/scale)
    - NVFP4: ``*.weight`` + ``*.weight_scale`` (FP8 E4M3, 16 weights/scale) +
      optional ``*.weight_scale_2`` (ModelOpt / compressed-tensors)
    """
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0
    fp4_modes_seen: set[str] = set()

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)

        consumed: set[str] = set()
        fp4_entries: list[tuple[str, str, str, str, str | None]] = []
        # Tuple fields: (kind, logical_weight_name, data_key, scale_key, scale2_key)

        for key in all_keys:
            if key in consumed:
                continue
            if key.endswith("_blocks"):
                base = key[: -len("_blocks")]
                s_key = f"{base}_scales"
                if s_key in key_set:
                    fp4_entries.append(("mxfp4", f"{base}.weight", key, s_key, None))
                    consumed.update((key, s_key))
            elif key.endswith(".blocks"):
                base = key[: -len(".blocks")]
                s_key = f"{base}.scales"
                if s_key in key_set:
                    fp4_entries.append(("mxfp4", f"{base}.weight", key, s_key, None))
                    consumed.update((key, s_key))
            elif key.endswith(".weight"):
                base = key[: -len(".weight")]
                ws_key = f"{base}.weight_scale"
                ws2_key = f"{base}.weight_scale_2"
                sc_key = f"{base}.scales"
                if ws_key in key_set:
                    if ws2_key in key_set:
                        fp4_entries.append(("nvfp4", key, key, ws_key, ws2_key))
                        consumed.update((key, ws_key, ws2_key))
                    else:
                        fp4_entries.append(("auto_ws", key, key, ws_key, None))
                        consumed.update((key, ws_key))
                elif sc_key in key_set and f"{base}.biases" not in key_set:
                    fp4_entries.append(("auto_ws", key, key, sc_key, None))
                    consumed.update((key, sc_key))

        for idx, (kind, logical_name, data_key, scale_key, scale2_key) in enumerate(fp4_entries):
            data_t = reader.get_tensor(data_key)
            scale_t = reader.get_tensor(scale_key)
            scale2_t = reader.get_tensor(scale2_key) if scale2_key is not None else None

            resolved_kind = kind
            if kind == "auto_ws":
                raw_bytes_last = _as_uint8_bytes(data_t).shape[-1]
                s_last = scale_t.shape[-1]
                if scale_t.dtype == torch.float8_e4m3fn or raw_bytes_last == s_last * 8:
                    resolved_kind = "nvfp4"
                elif raw_bytes_last == s_last * 16:
                    resolved_kind = "mxfp4"
                else:
                    raise ValueError(
                        f"cannot distinguish MXFP4 vs NVFP4 for {data_key!r}: "
                        f"data={tuple(data_t.shape)} ({data_t.dtype}), "
                        f"scale={tuple(scale_t.shape)} ({scale_t.dtype})"
                    )

            if resolved_kind == "mxfp4":
                weight = dequantize_mxfp4(data_t, scale_t)
            else:
                weight = dequantize_nvfp4(data_t, scale_t, scale2_t)
            fp4_modes_seen.add(resolved_kind)
            del data_t, scale_t, scale2_t

            n_q, ob, qb = _store_or_quantize_tensor(
                logical_name,
                weight,
                pol,
                mode,
                seed + idx,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del weight

        base_idx = len(fp4_entries)
        for offset, key in enumerate(all_keys):
            if key in consumed:
                continue
            if (
                key.endswith(".input_scale")
                or key.endswith(".input_global_scale")
                or key.endswith(".weight_scale_2")
            ):
                continue
            tensor = reader.get_tensor(key)
            n_q, ob, qb = _store_or_quantize_tensor(
                key,
                tensor,
                pol,
                mode,
                seed + base_idx + offset,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del tensor

    src_fmt = sorted(fp4_modes_seen)[0] if len(fp4_modes_seen) == 1 else "fp4"
    model_meta: dict[str, object] = {
        "source_format": src_fmt,
        "fp4_modes": sorted(fp4_modes_seen),
    }
    if moe_3d_shapes:
        model_meta["moe_3d_shapes"] = moe_3d_shapes
    if "model_type" in config:
        model_meta["model_type"] = config["model_type"]

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )


_AWQ_ORDER_MAP = (0, 2, 4, 6, 1, 3, 5, 7)

_BNB_NF4_TABLE = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def dequantize_awq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int = 4,
    group_size: int | None = None,
) -> torch.Tensor:
    """Dequantize an AutoAWQ GEMM-packed 4-bit layer to FP32 [out_features, in_features]."""
    if bits != 4:
        raise ValueError(f"dequantize_awq currently supports bits=4, got {bits}")
    qw_u32 = qweight.detach().to(device="cpu", dtype=torch.int64) & 0xFFFFFFFF
    qz_u32 = qzeros.detach().to(device="cpu", dtype=torch.int64) & 0xFFFFFFFF
    sc = scales.detach().to(device="cpu", dtype=torch.float32)

    in_features = qw_u32.shape[0]
    pack = 32 // bits
    out_features = qw_u32.shape[1] * pack
    n_groups = sc.shape[0]
    gs = group_size if group_size is not None else (in_features // max(1, n_groups))

    shifts = torch.tensor([o * bits for o in _AWQ_ORDER_MAP], dtype=torch.int64)
    w_unpacked = ((qw_u32.unsqueeze(-1) >> shifts) & 0xF).reshape(in_features, out_features)
    z_unpacked = ((qz_u32.unsqueeze(-1) >> shifts) & 0xF).reshape(n_groups, out_features)

    sc_exp = sc.repeat_interleave(gs, dim=0)[:in_features]
    z_exp = z_unpacked.to(torch.float32).repeat_interleave(gs, dim=0)[:in_features]
    w_in_out = (w_unpacked.to(torch.float32) - z_exp) * sc_exp
    return w_in_out.transpose(0, 1).contiguous()


def dequantize_gptq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor | None,
    scales: torch.Tensor,
    g_idx: torch.Tensor | None = None,
    bits: int = 4,
    group_size: int | None = None,
    sym: bool = False,
) -> torch.Tensor:
    """Dequantize a GPTQ int32-packed layer to FP32 [out_features, in_features]."""
    if bits not in (2, 4, 8):
        raise ValueError(f"dequantize_gptq supports bits in (2, 4, 8), got {bits}")
    qw_u32 = qweight.detach().to(device="cpu", dtype=torch.int64) & 0xFFFFFFFF
    sc = scales.detach().to(device="cpu", dtype=torch.float32)
    pack = 32 // bits
    mask = (1 << bits) - 1

    in_features = qw_u32.shape[0] * pack
    out_features = qw_u32.shape[1]
    n_groups = sc.shape[0]
    gs = group_size if group_size is not None else (in_features // max(1, n_groups))

    shifts = torch.arange(pack, dtype=torch.int64) * bits
    w_unpacked = (
        ((qw_u32.unsqueeze(1) >> shifts.view(1, pack, 1)) & mask)
        .reshape(in_features, out_features)
        .to(torch.float32)
    )

    if sym or qzeros is None:
        zeros = torch.full((n_groups, out_features), float(1 << (bits - 1)), dtype=torch.float32)
    else:
        qz_u32 = qzeros.detach().to(device="cpu", dtype=torch.int64) & 0xFFFFFFFF
        zeros = (
            (((qz_u32.unsqueeze(-1) >> shifts) & mask).reshape(n_groups, out_features) + 1)
            .to(torch.float32)
        )

    if g_idx is not None:
        idx = g_idx.detach().to(device="cpu", dtype=torch.long)
        sc_exp = sc[idx]
        z_exp = zeros[idx]
    else:
        sc_exp = sc.repeat_interleave(gs, dim=0)[:in_features]
        z_exp = zeros.repeat_interleave(gs, dim=0)[:in_features]

    w_in_out = (w_unpacked - z_exp) * sc_exp
    return w_in_out.transpose(0, 1).contiguous()


def dequantize_bnb_nf4(
    weight_u8: torch.Tensor,
    absmax: torch.Tensor,
    shape: tuple[int, int],
    blocksize: int = 64,
    nested_absmax: torch.Tensor | None = None,
    nested_quant_map: torch.Tensor | None = None,
    nested_blocksize: int = 256,
    nested_offset: float = 0.0,
) -> torch.Tensor:
    """Dequantize a bitsandbytes 4-bit NF4 weight tensor (single or double quantized) to FP32."""
    raw = _as_uint8_bytes(weight_u8).reshape(-1)
    # bitsandbytes packs high nibble first, then low nibble.
    hi = (raw >> 4).to(torch.long)
    lo = (raw & 0x0F).to(torch.long)
    nibbles = torch.stack((hi, lo), dim=-1).reshape(-1)
    total = int(shape[0]) * int(shape[1])
    nibbles = nibbles[:total]

    vals = _BNB_NF4_TABLE[nibbles]
    if nested_absmax is not None and nested_quant_map is not None:
        qmap = nested_quant_map.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        am_q = absmax.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        nam = nested_absmax.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        sc_outer = nam.repeat_interleave(nested_blocksize)[: am_q.numel()]
        eff_absmax = qmap[am_q] * sc_outer + float(nested_offset)
    else:
        eff_absmax = absmax.detach().to(device="cpu", dtype=torch.float32).reshape(-1)

    scales_exp = eff_absmax.repeat_interleave(blocksize)[:total]
    return (vals * scales_exp).reshape(shape).contiguous()


def convert_awq_gptq_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    seed: int = 0,
    mode: str = "mse",
    fmt: str | None = None,
) -> QuantReport:
    """Convert an AWQ or GPTQ Safetensors checkpoint directory into Loom CPTC-TQIR."""
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)
        qcfg = config.get("quantization_config") if isinstance(config.get("quantization_config"), dict) else {}
        bits = int(qcfg.get("bits", 4))
        group_size = int(qcfg.get("group_size", 128)) if "group_size" in qcfg else None
        sym = bool(qcfg.get("sym", False))

        resolved_fmt = fmt or detect_checkpoint_format(model_dir)
        if resolved_fmt not in ("awq", "gptq"):
            resolved_fmt = "gptq" if any(k.endswith(".g_idx") for k in all_keys) else "awq"

        prefixes = [k[: -len(".qweight")] for k in all_keys if k.endswith(".qweight")]
        consumed: set[str] = set()

        for idx, prefix in enumerate(prefixes):
            qw_k = f"{prefix}.qweight"
            qz_k = f"{prefix}.qzeros"
            sc_k = f"{prefix}.scales"
            gi_k = f"{prefix}.g_idx"
            if sc_k not in key_set:
                continue

            qw = reader.get_tensor(qw_k)
            sc = reader.get_tensor(sc_k)
            qz = reader.get_tensor(qz_k) if qz_k in key_set else None
            gi = reader.get_tensor(gi_k) if gi_k in key_set else None
            consumed.update(k for k in (qw_k, qz_k, sc_k, gi_k) if k in key_set)

            if resolved_fmt == "awq":
                assert qz is not None, f"AWQ layer {prefix!r} missing qzeros"
                weight = dequantize_awq(qw, qz, sc, bits=bits, group_size=group_size)
            else:
                weight = dequantize_gptq(qw, qz, sc, g_idx=gi, bits=bits, group_size=group_size, sym=sym)
            del qw, qz, sc, gi

            n_q, ob, qb = _store_or_quantize_tensor(
                f"{prefix}.weight",
                weight,
                pol,
                mode,
                seed + idx,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del weight

        base_idx = len(prefixes)
        for offset, key in enumerate(all_keys):
            if key in consumed:
                continue
            tensor = reader.get_tensor(key)
            n_q, ob, qb = _store_or_quantize_tensor(
                key,
                tensor,
                pol,
                mode,
                seed + base_idx + offset,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del tensor

    model_meta: dict[str, object] = {"source_format": resolved_fmt, "source_bits": bits}
    if moe_3d_shapes:
        model_meta["moe_3d_shapes"] = moe_3d_shapes
    if "model_type" in config:
        model_meta["model_type"] = config["model_type"]

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )


def convert_bnb_nf4_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    seed: int = 0,
    mode: str = "mse",
) -> QuantReport:
    """Convert a bitsandbytes NF4 Safetensors checkpoint directory into Loom CPTC-TQIR."""
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)

        nf4_weights = [
            k[: -len(".absmax")]
            for k in all_keys
            if k.endswith(".weight.absmax") and k[: -len(".absmax")] in key_set
        ]
        consumed: set[str] = set()

        for idx, w_key in enumerate(nf4_weights):
            am_key = f"{w_key}.absmax"
            qs_key = f"{w_key}.quant_state.bitsandbytes__nf4"
            qm_key = f"{w_key}.quant_map"
            nam_key = f"{w_key}.nested_absmax"
            nqm_key = f"{w_key}.nested_quant_map"

            w_u8 = reader.get_tensor(w_key)
            absmax = reader.get_tensor(am_key)
            nam = reader.get_tensor(nam_key) if nam_key in key_set else None
            nqm = reader.get_tensor(nqm_key) if nqm_key in key_set else None

            qstate: dict[str, object] = {}
            if qs_key in key_set:
                raw_qs = reader.get_tensor(qs_key).to(torch.uint8).cpu().numpy().tobytes()
                try:
                    qstate = json.loads(raw_qs.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    qstate = {}

            for k in (w_key, am_key, qs_key, qm_key, nam_key, nqm_key):
                if k in key_set:
                    consumed.add(k)

            raw_shape = qstate.get("shape")
            if isinstance(raw_shape, list) and len(raw_shape) == 2:
                shape = (int(raw_shape[0]), int(raw_shape[1]))
            else:
                raise ValueError(f"bitsandbytes NF4 layer {w_key!r} missing valid 2D shape in quant_state")

            blocksize = int(qstate.get("blocksize", 64))
            nested_bs = int(qstate.get("nested_blocksize", 256))
            nested_off = float(qstate.get("nested_offset", 0.0))

            weight = dequantize_bnb_nf4(
                w_u8,
                absmax,
                shape=shape,
                blocksize=blocksize,
                nested_absmax=nam,
                nested_quant_map=nqm,
                nested_blocksize=nested_bs,
                nested_offset=nested_off,
            )
            del w_u8, absmax, nam, nqm

            n_q, ob, qb = _store_or_quantize_tensor(
                w_key,
                weight,
                pol,
                mode,
                seed + idx,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del weight

        base_idx = len(nf4_weights)
        for offset, key in enumerate(all_keys):
            if key in consumed:
                continue
            tensor = reader.get_tensor(key)
            n_q, ob, qb = _store_or_quantize_tensor(
                key,
                tensor,
                pol,
                mode,
                seed + base_idx + offset,
                qms,
                extra,
                moe_3d_shapes,
                by_role,
            )
            layers_quantized += n_q
            orig_bytes += ob
            quant_bytes += qb
            del tensor

    model_meta: dict[str, object] = {"source_format": "bnb_nf4"}
    if moe_3d_shapes:
        model_meta["moe_3d_shapes"] = moe_3d_shapes
    if "model_type" in config:
        model_meta["model_type"] = config["model_type"]

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )
