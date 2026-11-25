"""Native ExLlamaV3 (EXL3) tile decoder, EXL3Linear module, and Loom converter.

Implements the official ExLlamaV3 (MIT, Turboderp) binary checkpoint format:
- Packed trellis tiles: ``*.trellis`` of shape ``[K // 16, N // 16, 16 * bits]`` (int16/uint16)
- Side sign/scale vectors: ``*.suh`` (length K) and ``*.svh`` (length N)
- Procedural codebooks: ``mcg`` (``*.mcg`` marker), ``mul1`` (``*.mul1`` marker),
  or ``3inst`` (no marker)
- Effective weight reconstruction:
  ``W_kn = diag(suh) @ H128_blockdiag @ C @ H128_blockdiag @ diag(svh)``
  (PyTorch ``nn.Linear`` weight is ``W_kn.T`` of shape ``[N, K]``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open

from .gguf_import import _is_preserved_head, _quantize_3d_expert_stack
from .hf import QuantReport
from .moe import RoleQuantPolicy, classify_module_role
from .quantize import QuantizedMatrix, quantize_matrix, save_checkpoint

EXL3_3INST_MULT = 89226354
EXL3_3INST_ADD = 64248484
EXL3_MCG_MULT = 0xCBAC1FED
EXL3_MUL1_MULT = 0x83DCD12D
EXL3_FP16_MASK = 0x8FFF8FFF
EXL3_FP16_XOR = 0x3B603B60
EXL3_MUL1_SCALE_F16_BITS = 0x1EEE
EXL3_MUL1_BIAS_F16_BITS = 0xC931
EXL3_HADAMARD_BLOCK = 128

_CODEBOOK_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_TILE_PERM_CACHE: dict[str, torch.Tensor] = {}
_BIT_EXTRACT_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_codebook_table_np(codebook: str) -> np.ndarray:
    """Build the exact 65536-entry FP32 lookup table for an ExLlamaV3 codebook."""
    states = np.arange(65536, dtype=np.uint64)
    if codebook == "3inst":
        h = ((states * np.uint64(EXL3_3INST_MULT) + np.uint64(EXL3_3INST_ADD)) & np.uint64(0xFFFFFFFF)).astype(
            np.uint32
        )
        x = (h & np.uint32(EXL3_FP16_MASK)) ^ np.uint32(EXL3_FP16_XOR)
        lo = (x & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        hi = ((x >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        return (lo + hi).astype(np.float32)

    if codebook == "mcg":
        h = ((states * np.uint64(EXL3_MCG_MULT)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        x = (h & np.uint32(EXL3_FP16_MASK)) ^ np.uint32(EXL3_FP16_XOR)
        lo = (x & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        hi = ((x >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        return (lo + hi).astype(np.float32)

    if codebook == "mul1":
        h = ((states * np.uint64(EXL3_MUL1_MULT)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        byte_sum = (
            (h & np.uint32(0xFF))
            + ((h >> np.uint32(8)) & np.uint32(0xFF))
            + ((h >> np.uint32(16)) & np.uint32(0xFF))
            + ((h >> np.uint32(24)) & np.uint32(0xFF))
        )
        # 0x6400 is FP16 1024.0; adding byte_sum in [0, 1020] encodes (1024 + byte_sum) exactly.
        u = (np.uint32(0x6400) + byte_sum).astype(np.uint16).view(np.float16).astype(np.float32)
        scale = np.uint16(EXL3_MUL1_SCALE_F16_BITS).view(np.float16).astype(np.float32)
        bias = np.uint16(EXL3_MUL1_BIAS_F16_BITS).view(np.float16).astype(np.float32)
        return (scale * u + bias).astype(np.float16).astype(np.float32)

    raise ValueError(f"unsupported EXL3 codebook {codebook!r}; expected 'mcg', 'mul1', or '3inst'")


def exl3_codebook_table(
    codebook: str = "mcg",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return cached [65536] FP32 codebook table on the requested device."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (codebook, str(dev))
    table = _CODEBOOK_CACHE.get(key)
    if table is None:
        arr = _build_codebook_table_np(codebook)
        table = torch.from_numpy(arr.copy()).to(device=dev, dtype=torch.float32).contiguous()
        _CODEBOOK_CACHE[key] = table
    return table


def decode_exl3_codebook(states: torch.Tensor, codebook: str = "mcg") -> torch.Tensor:
    """Map 16-bit trellis state integers to EXL3 codebook FP32 values."""
    table = exl3_codebook_table(codebook=codebook, device=states.device)
    idx = states.to(torch.int64) & 0xFFFF
    return table[idx]


def exl3_tile_permutation(device: torch.device | str | None = None) -> torch.Tensor:
    """Return [256] gather indices mapping stream index j=8*t+n into row-major 16x16 tiles.

    In ExLlamaV3's tensor-core tile layout, stream index ``j = 8 * t + n``
    (``t = 0..31``, ``n = 0..7``) corresponds to tile coordinate ``(row, col)``:
    ``r0 = 2 * (t % 4)``, ``c0 = t // 4``, with the 8 positions:
    ``(r0, c0), (r0+1, c0), (r0+8, c0), (r0+9, c0),
      (r0, c0+8), (r0+1, c0+8), (r0+8, c0+8), (r0+9, c0+8)``.

    The returned tensor ``inv_perm`` satisfies ``tile[row, col] = stream[inv_perm[row * 16 + col]]``.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = str(dev)
    perm = _TILE_PERM_CACHE.get(key)
    if perm is None:
        inv_perm = [0] * 256
        for t in range(32):
            r0 = 2 * (t % 4)
            c0 = t // 4
            positions = (
                (r0, c0),
                (r0 + 1, c0),
                (r0 + 8, c0),
                (r0 + 9, c0),
                (r0, c0 + 8),
                (r0 + 1, c0 + 8),
                (r0 + 8, c0 + 8),
                (r0 + 9, c0 + 8),
            )
            for n, (r, c) in enumerate(positions):
                inv_perm[r * 16 + c] = 8 * t + n
        perm = torch.tensor(inv_perm, dtype=torch.int64, device=dev)
        _TILE_PERM_CACHE[key] = perm
    return perm


def _bit_extract_plan(
    bits: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (bits, str(device))
    plan = _BIT_EXTRACT_CACHE.get(key)
    if plan is None:
        total_bits = 256 * bits
        n_words = 16 * bits
        i_idx = torch.arange(256, dtype=torch.int64, device=device)
        start_bit = ((i_idx + 1) * bits - 16) % total_bits
        w0 = start_bit // 16
        w1 = (w0 + 1) % n_words
        shift = 16 - (start_bit % 16)
        plan = (w0, w1, shift)
        _BIT_EXTRACT_CACHE[key] = plan
    return plan


def pack_exl3_symbols(symbols: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack [..., 256] K-bit symbols MSB-first into ExLlamaV3 int16 trellis words [..., 16 * bits]."""
    if not (1 <= bits <= 8):
        raise ValueError(f"EXL3 bits must be in [1, 8], got {bits}")
    if symbols.shape[-1] != 256:
        raise ValueError(f"expected last dim 256, got shape {tuple(symbols.shape)}")

    leading = symbols.shape[:-1]
    sym = (symbols.to(torch.int64) & ((1 << bits) - 1)).reshape(-1, 256)
    bit_shifts = torch.arange(bits - 1, -1, -1, dtype=torch.int64, device=symbols.device)
    bitstream = ((sym.unsqueeze(-1) >> bit_shifts) & 1).reshape(-1, 16 * bits, 16)
    word_weights = 1 << torch.arange(15, -1, -1, dtype=torch.int64, device=symbols.device)
    swapped_u16 = (bitstream * word_weights).sum(dim=-1)
    # Undo the adjacent int16 pair swap so stored format matches ExLlamaV3 uint32 little-endian layout.
    u16 = swapped_u16.reshape(-1, 8 * bits, 2).flip(-1).reshape(-1, 16 * bits)
    # Reinterpret 0..65535 unsigned values as signed int16 bit patterns.
    i16 = u16.to(torch.uint16).view(torch.int16)
    return i16.reshape(*leading, 16 * bits).contiguous()


def decode_exl3_tiles(trellis: torch.Tensor, codebook: str = "mcg") -> torch.Tensor:
    """Decode ExLlamaV3 trellis tiles ``[K_tiles, N_tiles, 16 * bits]`` into ``[K, N]`` FP32."""
    if trellis.ndim != 3:
        raise ValueError(f"expected 3D trellis [K//16, N//16, 16*bits], got shape {tuple(trellis.shape)}")
    k_tiles, n_tiles, words_per_tile = trellis.shape
    if words_per_tile % 16 != 0 or words_per_tile == 0:
        raise ValueError(f"trellis last dim must be a positive multiple of 16, got {words_per_tile}")
    bits = words_per_tile // 16
    if not (1 <= bits <= 8):
        raise ValueError(f"unsupported EXL3 bits={bits}; expected 1..8")

    device = trellis.device
    num_tiles = k_tiles * n_tiles
    u16 = trellis.reshape(num_tiles, words_per_tile).to(torch.int64) & 0xFFFF
    # Swap adjacent 16-bit halves per 32-bit word to restore MSB-first 32-bit bitstream order.
    swapped = u16.reshape(num_tiles, 8 * bits, 2).flip(-1).reshape(num_tiles, words_per_tile)

    w0, w1, shift = _bit_extract_plan(bits, device)
    pair32 = (swapped[:, w0] << 16) | swapped[:, w1]
    states = (pair32 >> shift) & 0xFFFF

    table = exl3_codebook_table(codebook=codebook, device=device)
    vals = table[states]

    inv_perm = exl3_tile_permutation(device=device)
    tiles = vals[:, inv_perm].reshape(k_tiles, n_tiles, 16, 16)
    return tiles.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def fwht_block128(x: torch.Tensor, block_size: int = EXL3_HADAMARD_BLOCK) -> torch.Tensor:
    """Apply normalized block-diagonal Sylvester Hadamard transform along the last dimension.

    Uses ``block_size`` (128 by default) when the last dimension is divisible by
    ``block_size``, and otherwise uses the largest power-of-two divisor capped at
    ``block_size`` so smaller test shapes remain orthogonal.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    dim = orig_shape[-1]
    if dim <= 0:
        raise ValueError(f"expected positive last dimension, got {dim}")
    block = block_size if (dim % block_size == 0) else min(block_size, dim & -dim)

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    y = x.to(work_dtype)
    if block == 1:
        return y.to(orig_dtype)

    y = y.reshape(-1, dim // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h <<= 1
    y = y.reshape(orig_shape) * (1.0 / math.sqrt(float(block)))
    return y.to(orig_dtype)


def reconstruct_exl3_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook: str = "mcg",
    transpose_to_nk: bool = True,
) -> torch.Tensor:
    """Reconstruct dense FP32 EXL3 weight matrix.

    Effective weight in EXL3 convention is:
    ``W_kn = diag(suh) @ H128_blockdiag @ C @ H128_blockdiag @ diag(svh)`` of shape ``[K, N]``.
    When ``transpose_to_nk=True`` (default), returns PyTorch Linear weight ``W_kn.T`` of shape ``[N, K]``.
    """
    c_mat = decode_exl3_tiles(trellis, codebook=codebook)  # [K, N]
    k_dim, n_dim = c_mat.shape
    if suh.numel() != k_dim:
        raise ValueError(f"suh length {suh.numel()} does not match K={k_dim}")
    if svh.numel() != n_dim:
        raise ValueError(f"svh length {svh.numel()} does not match N={n_dim}")

    suh_f = suh.reshape(k_dim).to(device=c_mat.device, dtype=torch.float32)
    svh_f = svh.reshape(n_dim).to(device=c_mat.device, dtype=torch.float32)

    # Apply right Hadamard along N (last dim), then left Hadamard along K (transpose -> last dim).
    w_kn = fwht_block128(c_mat) * svh_f.unsqueeze(0)
    w_kn = (fwht_block128(w_kn.transpose(0, 1).contiguous()) * suh_f.unsqueeze(0)).transpose(0, 1)
    if transpose_to_nk:
        return w_kn.transpose(0, 1).contiguous()
    return w_kn.contiguous()


class _EXL3LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        codebook: str,
        tile_chunk: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        k_tiles, n_tiles, _ = trellis.shape
        k_dim = k_tiles * 16
        n_dim = n_tiles * 16

        x2d = x.reshape(-1, k_dim).to(torch.float32)
        batch_m = x2d.shape[0]
        suh_f = suh.to(device=x.device, dtype=torch.float32)
        svh_f = svh.to(device=x.device, dtype=torch.float32)

        # Stage 1: x_rot = (x * suh) @ H_K
        x_rot = fwht_block128(x2d * suh_f.unsqueeze(0))

        # Stage 2: chunked tile decode + matmul z = x_rot @ C (never materializes full [K, N])
        z = torch.zeros((batch_m, n_dim), dtype=torch.float32, device=x.device)
        chunk = max(1, int(tile_chunk))
        for n0 in range(0, n_tiles, chunk):
            n1 = min(n_tiles, n0 + chunk)
            for k0 in range(0, k_tiles, chunk):
                k1 = min(k_tiles, k0 + chunk)
                c_blk = decode_exl3_tiles(trellis[k0:k1, n0:n1], codebook=codebook)
                z[:, n0 * 16 : n1 * 16].addmm_(x_rot[:, k0 * 16 : k1 * 16], c_blk)

        # Stage 3: y = (z @ H_N) * svh
        y = fwht_block128(z) * svh_f.unsqueeze(0)

        ctx.save_for_backward(trellis, suh, svh)
        ctx.meta = (orig_shape, orig_dtype, codebook, chunk)
        return y.reshape(*orig_shape[:-1], n_dim).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        trellis, suh, svh = ctx.saved_tensors
        orig_shape, orig_dtype, codebook, chunk = ctx.meta
        k_tiles, n_tiles, _ = trellis.shape
        k_dim = k_tiles * 16
        n_dim = n_tiles * 16

        dy2d = grad_output.reshape(-1, n_dim).to(torch.float32)
        batch_m = dy2d.shape[0]
        suh_f = suh.to(device=grad_output.device, dtype=torch.float32)
        svh_f = svh.to(device=grad_output.device, dtype=torch.float32)

        # dx = dy @ W_kn.T = dy @ diag(svh) @ H_N @ C.T @ H_K @ diag(suh)
        dy_rot = fwht_block128(dy2d * svh_f.unsqueeze(0))

        dx_rot = torch.zeros((batch_m, k_dim), dtype=torch.float32, device=grad_output.device)
        for k0 in range(0, k_tiles, chunk):
            k1 = min(k_tiles, k0 + chunk)
            for n0 in range(0, n_tiles, chunk):
                n1 = min(n_tiles, n0 + chunk)
                c_blk = decode_exl3_tiles(trellis[k0:k1, n0:n1], codebook=codebook)
                dx_rot[:, k0 * 16 : k1 * 16].addmm_(dy_rot[:, n0 * 16 : n1 * 16], c_blk.transpose(0, 1))

        dx = fwht_block128(dx_rot) * suh_f.unsqueeze(0)
        return dx.reshape(orig_shape).to(orig_dtype), None, None, None, None, None


class EXL3Linear(nn.Module):
    """Native frozen ExLlamaV3 linear layer with chunked forward and QLoRA backward dX."""

    def __init__(
        self,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        codebook: str = "mcg",
        bias: torch.Tensor | None = None,
        tile_chunk: int = 16,
    ):
        super().__init__()
        if trellis.ndim != 3 or trellis.shape[2] % 16 != 0 or trellis.shape[2] == 0:
            raise ValueError(f"invalid EXL3 trellis shape {tuple(trellis.shape)}")
        if codebook not in ("mcg", "mul1", "3inst"):
            raise ValueError(f"unsupported EXL3 codebook {codebook!r}")
        if tile_chunk <= 0:
            raise ValueError(f"tile_chunk must be positive, got {tile_chunk}")

        k_dim = trellis.shape[0] * 16
        n_dim = trellis.shape[1] * 16
        if suh.numel() != k_dim:
            raise ValueError(f"suh length {suh.numel()} != in_features {k_dim}")
        if svh.numel() != n_dim:
            raise ValueError(f"svh length {svh.numel()} != out_features {n_dim}")

        self.in_features = k_dim
        self.out_features = n_dim
        self.bits = trellis.shape[2] // 16
        self.codebook = codebook
        self.tile_chunk = tile_chunk

        self.register_buffer("trellis", trellis.detach().contiguous())
        self.register_buffer("suh", suh.detach().reshape(k_dim).contiguous())
        self.register_buffer("svh", svh.detach().reshape(n_dim).contiguous())

        if bias is not None:
            self.bias = nn.Parameter(
                bias.detach().to(device=trellis.device).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_spec(cls, spec: EXL3LayerSpec, tile_chunk: int = 16) -> EXL3Linear:
        return cls(
            trellis=spec.trellis,
            suh=spec.suh,
            svh=spec.svh,
            codebook=spec.codebook,
            bias=spec.bias,
            tile_chunk=tile_chunk,
        )

    def dequantize(self) -> torch.Tensor:
        """Reconstruct the exact dense [out_features, in_features] FP32 weight matrix."""
        return reconstruct_exl3_weight(
            self.trellis, self.suh, self.svh, codebook=self.codebook, transpose_to_nk=True
        )

    def weight_bytes(self) -> int:
        return (
            self.trellis.numel() * self.trellis.element_size()
            + self.suh.numel() * self.suh.element_size()
            + self.svh.numel() * self.svh.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _EXL3LinearFn.apply(
            x, self.trellis, self.suh, self.svh, self.codebook, self.tile_chunk
        )
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


@dataclass(slots=True)
class EXL3LayerSpec:
    name: str
    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    codebook: str
    bits: int
    in_features: int
    out_features: int
    bias: torch.Tensor | None = None


@dataclass(slots=True)
class EXL3Checkpoint:
    layers: dict[str, EXL3LayerSpec]
    extra_tensors: dict[str, torch.Tensor]
    config: dict[str, object]


class _SafetensorsShardReader:
    """Lazy reader across single or sharded Hugging Face Safetensors files."""

    def __init__(self, path: str | Path):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"checkpoint path not found: {p}")

        self.root_dir = p.parent if p.is_file() else p
        self.key_to_shard: dict[str, Path] = {}
        self._handles: dict[Path, object] = {}

        if p.is_file() and p.suffix == ".safetensors":
            self._index_shard(p)
        else:
            index_file: Path | None = None
            if p.is_file() and p.name.endswith(".index.json"):
                index_file = p
            elif p.is_dir():
                cand = p / "model.safetensors.index.json"
                if cand.is_file():
                    index_file = cand
                else:
                    idx_files = sorted(p.glob("*.safetensors.index.json"))
                    if idx_files:
                        index_file = idx_files[0]

            if index_file is not None:
                data = json.loads(index_file.read_text(encoding="utf-8"))
                wmap = data.get("weight_map", {})
                for key, shard_name in wmap.items():
                    self.key_to_shard[key] = index_file.parent / shard_name
            else:
                single = p / "model.safetensors"
                if single.is_file():
                    self._index_shard(single)
                else:
                    shards = sorted(p.glob("*.safetensors"))
                    if not shards:
                        raise FileNotFoundError(f"no .safetensors files found in {p}")
                    for shard in shards:
                        self._index_shard(shard)

    def _index_shard(self, shard_path: Path) -> None:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                self.key_to_shard[k] = shard_path

    def keys(self) -> list[str]:
        return list(self.key_to_shard.keys())

    def has(self, key: str) -> bool:
        return key in self.key_to_shard

    def get_tensor(self, key: str) -> torch.Tensor:
        shard = self.key_to_shard[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(str(shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> _SafetensorsShardReader:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _load_config_json(root_dir: Path) -> dict[str, object]:
    cfg_path = root_dir / "config.json"
    if cfg_path.is_file():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def read_exl3_dir(model_dir: str | Path) -> EXL3Checkpoint:
    """Read an ExLlamaV3 directory (single or sharded safetensors) into EXL3LayerSpec objects."""
    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)

        trellis_prefixes: list[str] = []
        consumed: set[str] = set()
        for key in all_keys:
            if key.endswith(".trellis"):
                trellis_prefixes.append(key[: -len(".trellis")])

        layers: dict[str, EXL3LayerSpec] = {}
        for prefix in trellis_prefixes:
            t_key = f"{prefix}.trellis"
            suh_key = f"{prefix}.suh"
            svh_key = f"{prefix}.svh"
            if suh_key not in key_set or svh_key not in key_set:
                raise KeyError(
                    f"EXL3 layer {prefix!r} is missing {suh_key!r} or {svh_key!r}"
                )

            trellis = reader.get_tensor(t_key)
            suh = reader.get_tensor(suh_key)
            svh = reader.get_tensor(svh_key)
            consumed.update((t_key, suh_key, svh_key))

            mcg_key = f"{prefix}.mcg"
            mul1_key = f"{prefix}.mul1"
            if mul1_key in key_set:
                codebook = "mul1"
                consumed.add(mul1_key)
            elif mcg_key in key_set:
                codebook = "mcg"
                consumed.add(mcg_key)
            else:
                codebook = "3inst"
            if mcg_key in key_set:
                consumed.add(mcg_key)

            bias: torch.Tensor | None = None
            bias_key = f"{prefix}.bias"
            if bias_key in key_set:
                bias = reader.get_tensor(bias_key)
                consumed.add(bias_key)

            if trellis.ndim != 3 or trellis.shape[2] % 16 != 0:
                raise ValueError(f"invalid EXL3 trellis shape for {prefix!r}: {tuple(trellis.shape)}")
            layers[prefix] = EXL3LayerSpec(
                name=prefix,
                trellis=trellis,
                suh=suh,
                svh=svh,
                codebook=codebook,
                bits=trellis.shape[2] // 16,
                in_features=trellis.shape[0] * 16,
                out_features=trellis.shape[1] * 16,
                bias=bias,
            )

        extra_tensors: dict[str, torch.Tensor] = {}
        for key in all_keys:
            if key not in consumed:
                extra_tensors[key] = reader.get_tensor(key)

    return EXL3Checkpoint(layers=layers, extra_tensors=extra_tensors, config=config)


def _store_or_quantize_tensor(
    name: str,
    tensor: torch.Tensor,
    pol: RoleQuantPolicy,
    mode: str,
    seed: int,
    qms: dict[str, QuantizedMatrix],
    extra: dict[str, torch.Tensor],
    moe_3d_shapes: dict[str, list[int]],
    by_role: dict[str, int],
) -> tuple[int, int, int]:
    """Quantize a 2D/3D weight or preserve heads/embeddings (BF16) and 1D norms (original dtype)."""
    if tensor.ndim == 3 and min(tensor.shape[1], tensor.shape[2]) >= 64:
        layer_name = name[:-7] if name.endswith(".weight") else name
        orig_b = tensor.numel() * 2
        by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
        qm = _quantize_3d_expert_stack(
            tensor.to(torch.float32),
            bits=pol.routed_expert_bits,
            trellis_depth=pol.trellis_depth,
            mode=mode,
            beam_width=pol.beam_width,
            seed=seed,
        )
        qms[layer_name] = qm
        moe_3d_shapes[layer_name] = list(tensor.shape)
        return 1, orig_b, qm.compressed_bytes

    if tensor.ndim != 2 or min(tensor.shape) < 64:
        extra[name] = tensor
        return 0, 0, 0

    role = classify_module_role(name)
    if _is_preserved_head(name, role):
        extra[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        return 0, 0, 0

    layer_name = name[:-7] if name.endswith(".weight") else name
    orig_b = tensor.numel() * 2
    by_role[role] = by_role.get(role, 0) + 1

    if role == "shared_expert" and pol.shared_expert_bits >= 8:
        w_f32 = tensor.to(torch.float32)
        amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
        scales = amax / 127.0
        qw = torch.clamp(torch.round(w_f32 / scales.unsqueeze(1)), -127, 127).to(torch.int8)
        extra[f"{layer_name}.int8_qweight"] = qw
        extra[f"{layer_name}.int8_scales"] = scales
        return 1, orig_b, qw.numel() + scales.numel() * 4

    if role == "routed_expert":
        bits = pol.routed_expert_bits
    elif role == "shared_expert":
        bits = pol.shared_expert_bits
    else:
        bits = pol.dense_bits

    qm = quantize_matrix(
        tensor.to(torch.float32),
        bits=bits,
        trellis_depth=pol.trellis_depth,
        mode=mode,
        beam_width=pol.beam_width,
        seed=seed,
        role=role,
    )
    qms[layer_name] = qm
    return 1, orig_b, qm.compressed_bytes


def convert_exl3_to_loom(
    model_dir: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    mode: str = "mse",
    seed: int = 0,
) -> QuantReport:
    """Convert an ExLlamaV3 checkpoint directory into a Loom CPTC-TQIR Safetensors checkpoint."""
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    by_role: dict[str, int] = {}
    layers_quantized = 0
    orig_bytes = 0
    quant_bytes = 0
    codebooks_seen: set[str] = set()

    with _SafetensorsShardReader(model_dir) as reader:
        all_keys = reader.keys()
        key_set = set(all_keys)
        config = _load_config_json(reader.root_dir)

        trellis_prefixes = [k[: -len(".trellis")] for k in all_keys if k.endswith(".trellis")]
        consumed: set[str] = set()

        for idx, prefix in enumerate(trellis_prefixes):
            t_key = f"{prefix}.trellis"
            suh_key = f"{prefix}.suh"
            svh_key = f"{prefix}.svh"
            if suh_key not in key_set or svh_key not in key_set:
                raise KeyError(
                    f"EXL3 layer {prefix!r} is missing {suh_key!r} or {svh_key!r}"
                )

            trellis = reader.get_tensor(t_key)
            suh = reader.get_tensor(suh_key)
            svh = reader.get_tensor(svh_key)
            consumed.update((t_key, suh_key, svh_key))

            mcg_key = f"{prefix}.mcg"
            mul1_key = f"{prefix}.mul1"
            if mul1_key in key_set:
                codebook = "mul1"
                consumed.add(mul1_key)
            elif mcg_key in key_set:
                codebook = "mcg"
                consumed.add(mcg_key)
            else:
                codebook = "3inst"
            if mcg_key in key_set:
                consumed.add(mcg_key)
            codebooks_seen.add(codebook)

            weight_nk = reconstruct_exl3_weight(
                trellis, suh, svh, codebook=codebook, transpose_to_nk=True
            )
            del trellis, suh, svh

            n_q, ob, qb = _store_or_quantize_tensor(
                f"{prefix}.weight",
                weight_nk,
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
            del weight_nk

            bias_key = f"{prefix}.bias"
            if bias_key in key_set:
                extra[bias_key] = reader.get_tensor(bias_key)
                consumed.add(bias_key)

        base_idx = len(trellis_prefixes)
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

    model_meta: dict[str, object] = {
        "source_format": "exl3",
        "exl3_codebooks": sorted(codebooks_seen),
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
