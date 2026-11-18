"""Offline CPTC-TQIR quantizer (data-free MSE & Hessian-aware LDLQ) + Safetensors I/O."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ._bridge import get_lib, np_ptr
from .cptc import CPTCCodebook, make_codebook

SUBSPACE_DIM = 128
TILE_LEN = 256  # Always 256 weights per CPTC tile: 2x128 for B=128, 4x64 for B=64.


class TrellisCodec(Protocol):
    """Pluggable codec interface so EXL3 or custom codebooks drop in cleanly."""

    name: str

    def encode_tiles(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def decode_tiles(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray: ...


class CPTCTQIRCodec:
    """Native CPTC 64-byte LUT + TQIR subspace-aligned trellis codec backed by Mojo."""

    name = "cptc-tqir-v1"

    def __init__(
        self,
        bits: int = 3,
        trellis_depth: int = 12,
        beam_width: int = 0,
        quantize_lut_to_i8: bool = True,
    ):
        self.codebook: CPTCCodebook = make_codebook(
            bits=bits,
            trellis_depth=trellis_depth,
            quantize_lut_to_i8=quantize_lut_to_i8,
        )
        self.beam_width = beam_width

    def encode_tiles(self, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.ascontiguousarray(tiles, dtype=np.float32)
        assert w.ndim == 2 and w.shape[1] == TILE_LEN
        num_tiles = w.shape[0]
        bpt = (TILE_LEN * self.codebook.bits) // 8
        packed = np.zeros((num_tiles, bpt), dtype=np.uint8)
        scales = np.zeros((num_tiles,), dtype=np.float32)
        lib = get_lib()
        lib.loom_cptc_encode_tiles(
            np_ptr(w),
            np_ptr(self.codebook.lut_f32),
            np_ptr(packed),
            np_ptr(scales),
            num_tiles,
            TILE_LEN,
            self.codebook.bits,
            self.codebook.trellis_depth,
            self.codebook.a0,
            self.codebook.a1,
            self.beam_width,
        )
        return packed, scales

    def decode_tiles(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        sc = np.ascontiguousarray(scales, dtype=np.float32)
        num_tiles = p.shape[0]
        out = np.zeros((num_tiles, TILE_LEN), dtype=np.float32)
        lib = get_lib()
        lib.loom_cptc_decode_tiles_f32(
            np_ptr(p),
            np_ptr(sc),
            np_ptr(self.codebook.lut_f32),
            np_ptr(out),
            num_tiles,
            TILE_LEN,
            self.codebook.bits,
            self.codebook.trellis_depth,
            self.codebook.a0,
            self.codebook.a1,
        )
        return out


@dataclass(slots=True)
class QuantizedMatrix:
    """Packed CPTC-TQIR weight tensor ready for TrellisLinear or Safetensors export."""

    out_features: int
    in_features: int
    padded_in: int
    bits: int
    trellis_depth: int
    a0: int
    a1: int
    i8_scale: float
    packed: torch.Tensor       # uint8, shape [n_tiles * bytes_per_tile]
    tile_scales: torch.Tensor  # float32, shape [n_tiles]
    lut_f32: torch.Tensor      # float32, shape [64]
    lut_i8: torch.Tensor       # int8, shape [64]
    lut_e2m5: torch.Tensor     # uint8, shape [64]
    signs_in: torch.Tensor     # int8, shape [padded_in]
    role: str = "dense"
    codec: str = CPTCTQIRCodec.name
    subspace_dim: int = SUBSPACE_DIM

    @property
    def compressed_bytes(self) -> int:
        return (
            self.packed.numel()
            + self.tile_scales.numel() * 4
            + self.lut_i8.numel()
            + self.signs_in.numel()
        )

    @property
    def effective_bpw(self) -> float:
        return (self.compressed_bytes * 8.0) / float(self.out_features * self.in_features)


def choose_subspace_dim(in_features: int) -> int:
    """Pick 128 when divisible by 128; otherwise 64 to eliminate padding on 64-aligned models."""
    return 128 if (in_features % 128 == 0) else 64


def pad_in_features(in_features: int, subspace_dim: int | None = None) -> int:
    b = choose_subspace_dim(in_features) if subspace_dim is None else subspace_dim
    return int(math.ceil(in_features / b) * b)


def _signed_fwht_np(
    x: np.ndarray, signs: np.ndarray, subspace_dim: int, inverse: bool = False
) -> np.ndarray:
    src = np.ascontiguousarray(x, dtype=np.float32)
    sg = np.ascontiguousarray(signs, dtype=np.int8)
    dst = np.empty_like(src)
    lib = get_lib()
    lib.loom_signed_fwht_rows(
        np_ptr(src), np_ptr(sg), np_ptr(dst),
        src.shape[0], src.shape[1], subspace_dim, 1 if inverse else 0,
    )
    return dst


def _pack_to_tiles(w_rot: np.ndarray, subspace_dim: int) -> tuple[np.ndarray, int, int]:
    """Reshape [out_n, padded_in] into subspace-aligned [n_blocks * n_groups, 256] tiles."""
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_pad = np.vstack([w_rot, np.zeros((pad_rows, padded_in), dtype=np.float32)])
    else:
        w_pad = w_rot
    tiles = w_pad.reshape(n_blocks, tile_rows, n_groups, subspace_dim).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tiles.reshape(n_blocks * n_groups, TILE_LEN)), n_blocks, n_groups


def _unpack_from_tiles(tiles: np.ndarray, out_n: int, padded_in: int, subspace_dim: int) -> np.ndarray:
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    arr = tiles.reshape(n_blocks, n_groups, tile_rows, subspace_dim).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(arr.reshape(n_blocks * tile_rows, padded_in)[:out_n])


def _ldlq_group_quantize(
    w_rot: np.ndarray,
    hessian_rot: np.ndarray,
    codec: CPTCTQIRCodec,
    subspace_dim: int,
    damp: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Hessian-aware LDLQ error feedback across subspace groups + Mojo Viterbi."""
    out_n, padded_in = w_rot.shape
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    pad_rows = n_blocks * tile_rows - out_n
    if pad_rows > 0:
        w_work = np.vstack([w_rot.copy(), np.zeros((pad_rows, padded_in), dtype=np.float32)])
    else:
        w_work = w_rot.copy()

    h = hessian_rot.astype(np.float64, copy=True)
    diag_mean = float(np.mean(np.diag(h)))
    if diag_mean <= 0.0:
        diag_mean = 1.0
    h[np.diag_indices_from(h)] += damp * diag_mean

    try:
        r_mat = np.linalg.cholesky(h).T
    except np.linalg.LinAlgError:
        h[np.diag_indices_from(h)] += 0.1 * diag_mean
        r_mat = np.linalg.cholesky(h).T

    bpt = (TILE_LEN * codec.codebook.bits) // 8
    packed_grid = np.zeros((n_blocks, n_groups, bpt), dtype=np.uint8)
    scales_grid = np.zeros((n_blocks, n_groups), dtype=np.float32)

    for g in range(n_groups - 1, -1, -1):
        c0 = g * subspace_dim
        c1 = c0 + subspace_dim
        block = w_work[:, c0:c1]
        tiles_g = np.ascontiguousarray(block.reshape(n_blocks, TILE_LEN), dtype=np.float32)
        p_g, s_g = codec.encode_tiles(tiles_g)
        packed_grid[:, g, :] = p_g
        scales_grid[:, g] = s_g

        if g > 0:
            dec_g = codec.decode_tiles(p_g, s_g).reshape(n_blocks * tile_rows, subspace_dim)
            err_g = (block - dec_g).astype(np.float64)
            r_prev = r_mat[:c0, :c0]
            r_cross = r_mat[:c0, c0:c1]
            fb = np.linalg.solve(r_prev, r_cross).T
            w_work[:, :c0] += (err_g @ fb).astype(np.float32)

    return (
        np.ascontiguousarray(packed_grid.reshape(n_blocks * n_groups, bpt)),
        np.ascontiguousarray(scales_grid.reshape(n_blocks * n_groups)),
    )


def quantize_matrix(
    weight: torch.Tensor,
    bits: int = 3,
    trellis_depth: int = 12,
    mode: str = "mse",
    hessian: torch.Tensor | None = None,
    beam_width: int = 0,
    seed: int = 0,
    role: str = "dense",
    damp: float = 0.01,
    subspace_dim: int | None = None,
) -> QuantizedMatrix:
    """Quantize a 2D [out_features, in_features] matrix into CPTC-TQIR format."""
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if mode not in ("mse", "ldlq"):
        raise ValueError(f"mode must be 'mse' or 'ldlq', got {mode!r}")

    out_features, in_features = weight.shape
    b = choose_subspace_dim(in_features) if subspace_dim is None else subspace_dim
    if b not in (64, 128):
        raise ValueError(f"subspace_dim must be 64 or 128, got {b}")
    padded_in = pad_in_features(in_features, subspace_dim=b)

    w_np = weight.detach().to(torch.float32).cpu().numpy()
    if padded_in > in_features:
        w_np = np.pad(w_np, ((0, 0), (0, padded_in - in_features)), mode="constant")

    rng = np.random.default_rng(seed)
    signs_in = rng.choice(np.array([-1, 1], dtype=np.int8), size=padded_in)
    w_rot = _signed_fwht_np(w_np, signs_in, b, inverse=False)

    codec = CPTCTQIRCodec(bits=bits, trellis_depth=trellis_depth, beam_width=beam_width)

    if mode == "ldlq" and hessian is not None:
        h_np = hessian.detach().to(torch.float32).cpu().numpy()
        if padded_in > in_features:
            h_pad = np.eye(padded_in, dtype=np.float32)
            h_pad[:in_features, :in_features] = h_np
            h_np = h_pad
        h_rot = _signed_fwht_np(h_np, signs_in, b, inverse=False)
        h_rot = _signed_fwht_np(h_rot.T, signs_in, b, inverse=False).T
        packed_2d, scales_1d = _ldlq_group_quantize(w_rot, h_rot, codec, b, damp=damp)
    else:
        tiles, _, _ = _pack_to_tiles(w_rot, b)
        packed_2d, scales_1d = codec.encode_tiles(tiles)

    cb = codec.codebook
    return QuantizedMatrix(
        out_features=out_features,
        in_features=in_features,
        padded_in=padded_in,
        bits=bits,
        trellis_depth=trellis_depth,
        a0=cb.a0,
        a1=cb.a1,
        i8_scale=cb.i8_scale,
        packed=torch.from_numpy(packed_2d.reshape(-1).copy()),
        tile_scales=torch.from_numpy(scales_1d.copy()),
        lut_f32=torch.from_numpy(cb.lut_f32.copy()),
        lut_i8=torch.from_numpy(cb.lut_i8.copy()),
        lut_e2m5=torch.from_numpy(cb.lut_e2m5.copy()),
        signs_in=torch.from_numpy(signs_in.copy()),
        role=role,
        subspace_dim=b,
    )


def dequantize_matrix(qm: QuantizedMatrix) -> torch.Tensor:
    """Reconstruct dense FP32 weight matrix (for quality evaluation and unit tests)."""
    n_tiles = qm.tile_scales.numel()
    bpt = (TILE_LEN * qm.bits) // 8
    packed = np.ascontiguousarray(qm.packed.cpu().numpy().reshape(n_tiles, bpt), dtype=np.uint8)
    scales = np.ascontiguousarray(qm.tile_scales.cpu().numpy(), dtype=np.float32)
    lut = np.ascontiguousarray(qm.lut_f32.cpu().numpy(), dtype=np.float32)

    out_tiles = np.zeros((n_tiles, TILE_LEN), dtype=np.float32)
    lib = get_lib()
    lib.loom_cptc_decode_tiles_f32(
        np_ptr(packed), np_ptr(scales), np_ptr(lut), np_ptr(out_tiles),
        n_tiles, TILE_LEN, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
    )
    w_rot = _unpack_from_tiles(out_tiles, qm.out_features, qm.padded_in, qm.subspace_dim)
    w_rec = _signed_fwht_np(w_rot, qm.signs_in.cpu().numpy(), qm.subspace_dim, inverse=True)
    return torch.from_numpy(w_rec[:, : qm.in_features].copy())


def save_checkpoint(
    path: str | Path,
    quantized: dict[str, QuantizedMatrix],
    extra_tensors: dict[str, torch.Tensor] | None = None,
    model_meta: dict[str, object] | None = None,
) -> None:
    """Save a mixed-precision CPTC-TQIR model checkpoint to Safetensors."""
    tensors: dict[str, torch.Tensor] = {}
    layers_meta: dict[str, dict[str, object]] = {}

    for name, qm in quantized.items():
        tensors[f"{name}.packed"] = qm.packed.contiguous().cpu()
        tensors[f"{name}.tile_scales"] = qm.tile_scales.contiguous().cpu()
        tensors[f"{name}.lut_f32"] = qm.lut_f32.contiguous().cpu()
        tensors[f"{name}.lut_i8"] = qm.lut_i8.contiguous().cpu()
        tensors[f"{name}.lut_e2m5"] = qm.lut_e2m5.contiguous().cpu()
        tensors[f"{name}.signs_in"] = qm.signs_in.contiguous().cpu()
        layers_meta[name] = {
            "out_features": qm.out_features,
            "in_features": qm.in_features,
            "padded_in": qm.padded_in,
            "bits": qm.bits,
            "trellis_depth": qm.trellis_depth,
            "a0": qm.a0,
            "a1": qm.a1,
            "i8_scale": qm.i8_scale,
            "role": qm.role,
            "codec": qm.codec,
            "subspace_dim": qm.subspace_dim,
        }

    if extra_tensors:
        for k, t in extra_tensors.items():
            tensors[f"__extra__.{k}"] = t.detach().contiguous().cpu()

    metadata = {
        "format": "loom-cptc-tqir-v1",
        "layers": json.dumps(layers_meta),
        "model": json.dumps(model_meta or {}),
    }
    save_file(tensors, str(path), metadata=metadata)


def load_checkpoint(
    path: str | Path,
) -> tuple[dict[str, QuantizedMatrix], dict[str, torch.Tensor], dict[str, object]]:
    """Load a CPTC-TQIR Safetensors checkpoint back into QuantizedMatrix objects."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
    tensors = load_file(str(path), device="cpu")
    layers_meta = json.loads(raw_meta.get("layers", "{}"))
    model_meta = json.loads(raw_meta.get("model", "{}"))

    quantized: dict[str, QuantizedMatrix] = {}
    for name, info in layers_meta.items():
        quantized[name] = QuantizedMatrix(
            out_features=int(info["out_features"]),
            in_features=int(info["in_features"]),
            padded_in=int(info["padded_in"]),
            bits=int(info["bits"]),
            trellis_depth=int(info["trellis_depth"]),
            a0=int(info["a0"]),
            a1=int(info["a1"]),
            i8_scale=float(info["i8_scale"]),
            packed=tensors[f"{name}.packed"],
            tile_scales=tensors[f"{name}.tile_scales"],
            lut_f32=tensors[f"{name}.lut_f32"],
            lut_i8=tensors[f"{name}.lut_i8"],
            lut_e2m5=tensors[f"{name}.lut_e2m5"],
            signs_in=tensors[f"{name}.signs_in"],
            role=str(info.get("role", "dense")),
            codec=str(info.get("codec", CPTCTQIRCodec.name)),
            subspace_dim=int(info.get("subspace_dim", SUBSPACE_DIM)),
        )

    extra: dict[str, torch.Tensor] = {}
    prefix = "__extra__."
    for k, t in tensors.items():
        if k.startswith(prefix):
            extra[k[len(prefix) :]] = t

    return quantized, extra, model_meta
