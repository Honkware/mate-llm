"""Lossless 12-bit BF16 compression (NF12 / NyoomFloat12) for weights and tied embeddings.

Encodes arbitrary bfloat16 tensors in blocks of 8 values along the last dimension:
- Each in-window value (normal finite BF16 with exponent in [2*B, 2*B + 15]) stores:
  - Its low byte verbatim (E0 | M6..M0) in low_bytes[..., 8] (uint8).
  - Its 4-bit header (sign << 3 | ((exp - 2*B) >> 1)) packed 8-per-word into meta (uint32).
  Total in-window storage: 12 bytes per 8 weights = 12.0 bits/weight (25.0% VRAM reduction).
- Any group containing an out-of-window value, +/-0.0, subnormal, Inf, NaN, or all-zero
  metadata word uses sentinel meta = 0, stores a 32-bit little-endian escape index in
  low_bytes[..., :4], and keeps all 8 verbatim 16-bit BF16 bit patterns in escapes[idx].
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext


_MAX_EXP_BASE = 120
_GROUP_SIZE = 8


@dataclass(slots=True)
class NF12Tensor:
    """Bit-exact NF12 compressed representation of a bfloat16 tensor."""

    low_bytes: torch.Tensor      # uint8, shape (*leading, n_groups, 8)
    meta: torch.Tensor           # uint32, shape (*leading, n_groups)
    escapes: torch.Tensor        # uint16, shape (n_esc, 8)
    exp_base: int                # B in [0, 120]
    orig_shape: tuple[int, ...]

    @property
    def in_features(self) -> int:
        return int(self.orig_shape[-1]) if self.orig_shape else 0

    @property
    def n_groups(self) -> int:
        return int(self.meta.shape[-1]) if self.meta.ndim >= 1 else 0

    @property
    def padded_in(self) -> int:
        return self.n_groups * _GROUP_SIZE

    @property
    def n_escapes(self) -> int:
        return int(self.escapes.shape[0])

    @property
    def escape_rate(self) -> float:
        total = int(self.meta.numel())
        return float(self.n_escapes) / float(max(1, total))

    def storage_bytes(self) -> int:
        return (
            int(self.low_bytes.numel()) * int(self.low_bytes.element_size())
            + int(self.meta.numel()) * int(self.meta.element_size())
            + int(self.escapes.numel()) * int(self.escapes.element_size())
        )

    def original_bytes(self) -> int:
        return int(math.prod(self.orig_shape)) * 2 if self.orig_shape else 0

    def compression_ratio(self) -> float:
        return float(self.original_bytes()) / float(max(1, self.storage_bytes()))

    def effective_bpw(self) -> float:
        n_elem = int(math.prod(self.orig_shape)) if self.orig_shape else 0
        if n_elem == 0:
            return 0.0
        return (float(self.storage_bytes()) * 8.0) / float(n_elem)

    def to(self, device: torch.device | str) -> NF12Tensor:
        return NF12Tensor(
            low_bytes=self.low_bytes.to(device=device),
            meta=self.meta.to(device=device),
            escapes=self.escapes.to(device=device),
            exp_base=self.exp_base,
            orig_shape=self.orig_shape,
        )


_PACK_GROUP_CHUNK = 262144


def _select_optimal_exp_base(w_i16_groups: torch.Tensor) -> int:
    """Select exp_base B in [0, 120] maximizing in-window non-zero-meta groups in O(N)."""
    total_groups = int(w_i16_groups.shape[0])
    if total_groups == 0:
        return 0

    device = w_i16_groups.device
    counts = torch.zeros((_MAX_EXP_BASE + 1,), dtype=torch.long, device=device)

    for start in range(0, total_groups, _PACK_GROUP_CHUNK):
        end = min(total_groups, start + _PACK_GROUP_CHUNK)
        u16 = w_i16_groups[start:end].to(torch.int32) & 0xFFFF
        sign = (u16 >> 15) & 1
        exp = (u16 >> 7) & 0xFF
        valid_grp = ((exp >= 1) & (exp <= 254)).all(dim=-1)

        e_hi = exp >> 1
        min_e = e_hi.amin(dim=-1)
        max_e = e_hi.amax(dim=-1)
        lo = (max_e - 7).clamp(min=0)
        hi = min_e.clamp(max=_MAX_EXP_BASE)
        eligible = valid_grp & (lo <= hi)
        if not bool(eligible.any().item()):
            continue

        lo_e = lo[eligible].to(torch.long)
        hi_e = hi[eligible].to(torch.long)
        starts = torch.bincount(lo_e, minlength=_MAX_EXP_BASE + 2)
        ends = torch.bincount(hi_e + 1, minlength=_MAX_EXP_BASE + 2)
        counts = counts + (starts - ends).cumsum(dim=0)[: _MAX_EXP_BASE + 1]

        all_pos = (sign == 0).all(dim=-1)
        const_e = (min_e == max_e) & (min_e <= _MAX_EXP_BASE)
        zero_meta_mask = eligible & all_pos & const_e
        if bool(zero_meta_mask.any().item()):
            zero_b = min_e[zero_meta_mask].to(torch.long)
            counts = counts - torch.bincount(zero_b, minlength=_MAX_EXP_BASE + 1)

    if int(counts.max().item()) <= 0:
        return 0
    return int(torch.argmax(counts).item())


def nf12_pack(weight: torch.Tensor, exp_base: int | None = None) -> NF12Tensor:
    """Losslessly pack an arbitrary BF16 tensor into NF12 format (12.0 bpw in-window)."""
    if weight.ndim < 1:
        raise ValueError(f"nf12_pack expects a tensor with ndim >= 1, got shape {tuple(weight.shape)}")
    if exp_base is not None and not (0 <= int(exp_base) <= _MAX_EXP_BASE):
        raise ValueError(f"exp_base must be in [0, {_MAX_EXP_BASE}], got {exp_base}")

    w_bf16 = weight.detach().to(dtype=torch.bfloat16).contiguous()
    device = w_bf16.device
    orig_shape = tuple(int(d) for d in w_bf16.shape)
    leading = orig_shape[:-1]
    k = orig_shape[-1]

    if w_bf16.numel() == 0:
        n_groups = (k + _GROUP_SIZE - 1) // _GROUP_SIZE
        return NF12Tensor(
            low_bytes=torch.empty((*leading, n_groups, _GROUP_SIZE), dtype=torch.uint8, device=device),
            meta=torch.empty((*leading, n_groups), dtype=torch.uint32, device=device),
            escapes=torch.empty((0, _GROUP_SIZE), dtype=torch.uint16, device=device),
            exp_base=0 if exp_base is None else int(exp_base),
            orig_shape=orig_shape,
        )

    padded_k = ((k + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE
    n_groups = padded_k // _GROUP_SIZE

    if padded_k > k:
        pad_n = padded_k - k
        # Replicate the last real column so tail padding preserves the exponent distribution
        # instead of injecting zeros that would force every row's final group to escape.
        pad_vals = w_bf16[..., -1:].expand(*leading, pad_n)
        w_pad = torch.cat([w_bf16, pad_vals], dim=-1).contiguous()
    else:
        w_pad = w_bf16

    w_i16 = w_pad.view(torch.int16).reshape(-1, _GROUP_SIZE)
    total_groups = int(w_i16.shape[0])

    best_b = _select_optimal_exp_base(w_i16) if exp_base is None else int(exp_base)
    exp_lo = 2 * best_b
    exp_hi = exp_lo + 15

    low_bytes = torch.empty((total_groups, _GROUP_SIZE), dtype=torch.uint8, device=device)
    meta_u32 = torch.empty((total_groups,), dtype=torch.uint32, device=device)
    shifts = torch.arange(_GROUP_SIZE, device=device, dtype=torch.int64) * 4

    esc_chunks: list[torch.Tensor] = []
    esc_offset = 0

    for start in range(0, total_groups, _PACK_GROUP_CHUNK):
        end = min(total_groups, start + _PACK_GROUP_CHUNK)
        w_c = w_i16[start:end]
        u16 = w_c.to(torch.int32) & 0xFFFF
        sign = (u16 >> 15) & 1
        exp = (u16 >> 7) & 0xFF
        in_range = (exp >= 1) & (exp <= 254) & (exp >= exp_lo) & (exp <= exp_hi)
        group_ok = in_range.all(dim=-1)

        e_off = ((exp - exp_lo) >> 1).clamp(0, 7)
        nibble = ((sign << 3) | e_off).to(torch.int64)
        meta_i64 = (nibble << shifts).sum(dim=-1)

        is_escape = (~group_ok) | (meta_i64 == 0)
        lb_c = (u16 & 0xFF).to(torch.uint8)

        esc_positions = torch.nonzero(is_escape, as_tuple=False).squeeze(-1)
        n_esc = int(esc_positions.numel())
        if n_esc > 0:
            esc_chunks.append(w_c[esc_positions].contiguous().view(torch.uint16))
            meta_i64[esc_positions] = 0
            esc_id = torch.arange(esc_offset, esc_offset + n_esc, device=device, dtype=torch.int64)
            lb_c[esc_positions, 0] = (esc_id & 0xFF).to(torch.uint8)
            lb_c[esc_positions, 1] = ((esc_id >> 8) & 0xFF).to(torch.uint8)
            lb_c[esc_positions, 2] = ((esc_id >> 16) & 0xFF).to(torch.uint8)
            lb_c[esc_positions, 3] = ((esc_id >> 24) & 0xFF).to(torch.uint8)
            lb_c[esc_positions, 4:] = 0
            esc_offset += n_esc

        low_bytes[start:end].copy_(lb_c)
        meta_u32[start:end].copy_(meta_i64.to(torch.uint32))

    if esc_chunks:
        escapes = torch.cat(esc_chunks, dim=0).contiguous()
    else:
        escapes = torch.empty((0, _GROUP_SIZE), dtype=torch.uint16, device=device)

    return NF12Tensor(
        low_bytes=low_bytes.reshape(*leading, n_groups, _GROUP_SIZE).contiguous(),
        meta=meta_u32.reshape(*leading, n_groups).contiguous(),
        escapes=escapes,
        exp_base=best_b,
        orig_shape=orig_shape,
    )


def _nf12_unpack_groups(
    low_bytes_g: torch.Tensor,
    meta_g: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
) -> torch.Tensor:
    """Unpack [num_groups, 8] uint8 + [num_groups] uint32 into [num_groups, 8] bfloat16."""
    device = low_bytes_g.device
    num_groups = int(meta_g.shape[0])
    if num_groups == 0:
        return torch.empty((0, _GROUP_SIZE), dtype=torch.bfloat16, device=device)

    meta_i64 = meta_g.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(_GROUP_SIZE, device=device, dtype=torch.int64) * 4
    nibbles = (meta_i64.unsqueeze(-1) >> shifts) & 0xF
    sign = (nibbles >> 3) & 1
    e_hi = (nibbles & 0x7) + int(exp_base)
    high_byte = (sign << 7) | e_hi
    u16_i64 = (high_byte << 8) | low_bytes_g.to(torch.int64)
    out_i16 = u16_i64.to(torch.uint16).view(torch.int16)

    if int(escapes.shape[0]) > 0:
        is_esc = meta_i64 == 0
        lb = low_bytes_g[:, :4].to(torch.int64)
        esc_id = lb[:, 0] | (lb[:, 1] << 8) | (lb[:, 2] << 16) | (lb[:, 3] << 24)
        safe_id = torch.where(is_esc, esc_id, torch.zeros_like(esc_id))
        esc_vals = escapes.view(torch.int16)[safe_id]
        out_i16 = torch.where(is_esc.unsqueeze(-1), esc_vals, out_i16)

    return out_i16.view(torch.bfloat16)


def nf12_unpack(t: NF12Tensor) -> torch.Tensor:
    """Bit-exact unpack of an NF12Tensor back to its original bfloat16 shape."""
    if not t.orig_shape or math.prod(t.orig_shape) == 0:
        return torch.empty(t.orig_shape, dtype=torch.bfloat16, device=t.low_bytes.device)

    leading = t.orig_shape[:-1]
    k = t.orig_shape[-1]
    n_groups = t.n_groups
    low_flat = t.low_bytes.reshape(-1, _GROUP_SIZE)
    meta_flat = t.meta.reshape(-1)
    unpacked = _nf12_unpack_groups(low_flat, meta_flat, t.escapes, t.exp_base)
    padded = unpacked.reshape(*leading, n_groups * _GROUP_SIZE)
    if n_groups * _GROUP_SIZE > k:
        return padded[..., :k].contiguous()
    return padded.contiguous()


def nf12_unpack_rows(
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    row_start: int,
    row_end: int,
    in_features: int,
) -> torch.Tensor:
    """Unpack a contiguous slice of 2D rows [row_start:row_end, :in_features] into bfloat16."""
    n_rows = row_end - row_start
    n_groups = int(meta.shape[1])
    low_slice = low_bytes[row_start:row_end].reshape(n_rows * n_groups, _GROUP_SIZE)
    meta_slice = meta[row_start:row_end].reshape(n_rows * n_groups)
    vals = _nf12_unpack_groups(low_slice, meta_slice, escapes, exp_base)
    w = vals.reshape(n_rows, n_groups * _GROUP_SIZE)
    if n_groups * _GROUP_SIZE > in_features:
        return w[:, :in_features]
    return w


def nf12_unpack_indices(
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    indices: torch.Tensor,
    in_features: int,
) -> torch.Tensor:
    """Unpack arbitrary indexed 2D rows for zero-materialization embedding lookup."""
    orig_idx_shape = indices.shape
    flat_idx = indices.reshape(-1).to(dtype=torch.long)
    n_rows = int(flat_idx.numel())
    n_groups = int(meta.shape[1])
    if n_rows == 0:
        return torch.empty((*orig_idx_shape, in_features), dtype=torch.bfloat16, device=low_bytes.device)

    low_sel = low_bytes.index_select(0, flat_idx).reshape(n_rows * n_groups, _GROUP_SIZE)
    meta_sel = meta.index_select(0, flat_idx).reshape(n_rows * n_groups)
    vals = _nf12_unpack_groups(low_sel, meta_sel, escapes, exp_base)
    w = vals.reshape(n_rows, n_groups * _GROUP_SIZE)
    if n_groups * _GROUP_SIZE > in_features:
        w = w[:, :in_features]
    return w.reshape(*orig_idx_shape, in_features)


class NF12Linear(nn.Module):
    """Lossless 12-bit BF16 linear layer with chunked row-unpack matmul (25% VRAM savings)."""

    def __init__(
        self,
        nf12: NF12Tensor,
        bias: torch.Tensor | None = None,
        row_chunk: int = 512,
        cuda_kernel: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if len(nf12.orig_shape) != 2:
            raise ValueError(f"NF12Linear expects a 2D weight, got shape {nf12.orig_shape}")
        if row_chunk <= 0:
            raise ValueError(f"row_chunk must be positive, got {row_chunk}")

        self.out_features = int(nf12.orig_shape[0])
        self.in_features = int(nf12.orig_shape[1])
        self.padded_in = nf12.padded_in
        self.exp_base = int(nf12.exp_base)
        self.row_chunk = int(row_chunk)
        self._cuda_kernel = cuda_kernel

        # Keep exact underlying tensors when already contiguous so tied embeddings share memory.
        self.register_buffer("low_bytes", nf12.low_bytes.contiguous())
        self.register_buffer("meta", nf12.meta.contiguous())
        self.register_buffer("escapes", nf12.escapes.contiguous())

        if bias is not None:
            self.bias = nn.Parameter(
                bias.detach().to(device=self.low_bytes.device).clone(),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        row_chunk: int = 512,
        exp_base: int | None = None,
        cuda_kernel: Callable[..., torch.Tensor] | None = None,
    ) -> NF12Linear:
        nf12 = nf12_pack(linear.weight.data, exp_base=exp_base)
        return cls(nf12, bias=linear.bias, row_chunk=row_chunk, cuda_kernel=cuda_kernel)

    def to_nf12_tensor(self) -> NF12Tensor:
        return NF12Tensor(
            low_bytes=self.low_bytes,
            meta=self.meta,
            escapes=self.escapes,
            exp_base=self.exp_base,
            orig_shape=(self.out_features, self.in_features),
        )

    def dequantize(self) -> torch.Tensor:
        return nf12_unpack(self.to_nf12_tensor())

    def weight_bytes(self) -> int:
        return self.to_nf12_tensor().storage_bytes()

    def compression_ratio(self) -> float:
        return self.to_nf12_tensor().compression_ratio()

    def escape_rate(self) -> float:
        return self.to_nf12_tensor().escape_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)

        if x2d.device.type == "cuda" and int(x2d.shape[0]) <= 16:
            kernel = self._cuda_kernel
            if kernel is not None:
                y = kernel(
                    x2d,
                    self.low_bytes,
                    self.meta,
                    self.escapes,
                    self.exp_base,
                    self.out_features,
                    self.in_features,
                )
                out = y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)
                if self.bias is not None:
                    out = out + self.bias.to(out.dtype)
                return out
            if cuda_ext.is_available():
                nf12_fn = getattr(cuda_ext, "nf12_gemv", None)
                if nf12_fn is not None:
                    y = nf12_fn(
                        x2d,
                        self.low_bytes,
                        self.meta,
                        self.escapes,
                        self.exp_base,
                        self.out_features,
                        self.in_features,
                        bias=self.bias,
                        out_dtype=x.dtype,
                    )
                    return y.reshape(*orig_shape[:-1], self.out_features)

        bias_cast = self.bias.to(x.dtype) if self.bias is not None else None
        if self.out_features <= self.row_chunk:
            w = nf12_unpack_rows(
                self.low_bytes,
                self.meta,
                self.escapes,
                self.exp_base,
                0,
                self.out_features,
                self.in_features,
            )
            if w.dtype != x.dtype:
                w = w.to(x.dtype)
            out2d = F.linear(x2d, w, bias_cast)
            return out2d.reshape(*orig_shape[:-1], self.out_features)

        out2d = torch.empty((x2d.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        for r0 in range(0, self.out_features, self.row_chunk):
            r1 = min(self.out_features, r0 + self.row_chunk)
            w_chunk = nf12_unpack_rows(
                self.low_bytes,
                self.meta,
                self.escapes,
                self.exp_base,
                r0,
                r1,
                self.in_features,
            )
            if w_chunk.dtype != x.dtype:
                w_chunk = w_chunk.to(x.dtype)
            b_chunk = bias_cast[r0:r1] if bias_cast is not None else None
            out2d[:, r0:r1] = F.linear(x2d, w_chunk, b_chunk)
        return out2d.reshape(*orig_shape[:-1], self.out_features)


class NF12Embedding(nn.Module):
    """Lossless 12-bit BF16 embedding table supporting zero-copy tied NF12Linear lm_head."""

    def __init__(
        self,
        nf12: NF12Tensor,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        if len(nf12.orig_shape) != 2:
            raise ValueError(f"NF12Embedding expects a 2D weight, got shape {nf12.orig_shape}")

        self.num_embeddings = int(nf12.orig_shape[0])
        self.embedding_dim = int(nf12.orig_shape[1])
        self.padded_in = nf12.padded_in
        self.exp_base = int(nf12.exp_base)
        self.padding_idx = padding_idx

        self.register_buffer("low_bytes", nf12.low_bytes.contiguous())
        self.register_buffer("meta", nf12.meta.contiguous())
        self.register_buffer("escapes", nf12.escapes.contiguous())

    @classmethod
    def from_embedding(
        cls,
        embedding: nn.Embedding,
        exp_base: int | None = None,
    ) -> NF12Embedding:
        nf12 = nf12_pack(embedding.weight.data, exp_base=exp_base)
        return cls(nf12, padding_idx=embedding.padding_idx)

    def to_nf12_tensor(self) -> NF12Tensor:
        return NF12Tensor(
            low_bytes=self.low_bytes,
            meta=self.meta,
            escapes=self.escapes,
            exp_base=self.exp_base,
            orig_shape=(self.num_embeddings, self.embedding_dim),
        )

    def as_tied_linear(
        self,
        bias: torch.Tensor | None = None,
        row_chunk: int = 512,
        cuda_kernel: Callable[..., torch.Tensor] | None = None,
    ) -> NF12Linear:
        """Return an NF12Linear sharing the exact same compressed buffers as this embedding."""
        return NF12Linear(
            self.to_nf12_tensor(),
            bias=bias,
            row_chunk=row_chunk,
            cuda_kernel=cuda_kernel,
        )

    def dequantize(self) -> torch.Tensor:
        return nf12_unpack(self.to_nf12_tensor())

    def weight_bytes(self) -> int:
        return self.to_nf12_tensor().storage_bytes()

    def compression_ratio(self) -> float:
        return self.to_nf12_tensor().compression_ratio()

    def escape_rate(self) -> float:
        return self.to_nf12_tensor().escape_rate

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nf12_unpack_indices(
            self.low_bytes,
            self.meta,
            self.escapes,
            self.exp_base,
            input_ids,
            self.embedding_dim,
        )
