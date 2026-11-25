"""Huawei CSL KVarN dual-scaled affine KV cache backend (arXiv:2606.03458).

Three-stage tiled compression per KV head:
  1. Channel orthonormal Walsh-Hadamard transform (FWHT) along head_dim.
  2. 8-iteration log-domain Sinkhorn-Knopp variance normalization (VarN)
     equalizing per-token and per-channel RMS across each completed B-token tile.
  3. Asymmetric uniform RTN quantization (per-channel K, per-token V) with
     algebraic scale absorption so decode folds K channel scales into Q once per
     tile and folds V token scales into softmax weights P.

Supports unquantized FP16 attention sinks (n_sink), an FP16 tail pool for the
active incomplete tile (< tile_size tokens), Layer-0 FP16 bypass (bypass_quant),
multi-query causal verify (M >= 1), exact crop() rollback, and native CUDA
dispatch via loom_cuda_kvarn_decode_attn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import cuda_ext
from .e8_kv import _fwht_last_dim
from .kv_cache import _next_pow2


@dataclass(frozen=True, slots=True)
class KVarNConfig:
    """Bit-width and VarN configuration for a KVarN KV cache preset."""

    name: str
    k_bits: int
    v_bits: int
    varn_iters: int = 8


KVARN_PRESETS: dict[str, KVarNConfig] = {
    "k4v2": KVarNConfig(name="k4v2", k_bits=4, v_bits=2, varn_iters=8),
    "k4v4": KVarNConfig(name="k4v4", k_bits=4, v_bits=4, varn_iters=8),
    "k2v2": KVarNConfig(name="k2v2", k_bits=2, v_bits=2, varn_iters=8),
}


def log_sinkhorn_varn(
    x: torch.Tensor,
    n_iters: int = 8,
    eps: float = 1e-6,
    damping: float = 0.9,
    step_clamp: float = 4.0,
    log_clamp: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Log-domain Sinkhorn-Knopp variance normalization (VarN) on [..., B, D].

    Alternates damped, clamped log-scale updates across channel and token axes
    so the normalized tile ``x_norm = x / (s_tok[..., None] * s_ch[..., None, :])``
    has balanced per-token and per-channel RMS while keeping ``s_tok`` centered
    around 1.0 for safe FP16 storage.

    Returns:
        Tuple ``(x_norm, s_tok, s_ch)`` with shapes ``[..., B, D]``, ``[..., B]``,
        and ``[..., D]`` in float32.
    """
    if x.ndim < 2:
        raise ValueError(f"log_sinkhorn_varn expects at least 2D input, got {tuple(x.shape)}")
    if n_iters < 0:
        raise ValueError(f"n_iters must be non-negative, got {n_iters}")

    xf = x.to(torch.float32)
    u = torch.zeros((*xf.shape[:-1], 1), dtype=torch.float32, device=xf.device)
    v = torch.zeros((*xf.shape[:-2], 1, xf.shape[-1]), dtype=torch.float32, device=xf.device)

    for _ in range(n_iters):
        # Channel step: equalize column RMS across the B tokens in the tile.
        x_scaled = xf * torch.exp(-(u + v))
        rms_ch = torch.sqrt(x_scaled.square().mean(dim=-2, keepdim=True) + eps)
        dv = (damping * torch.log(rms_ch)).clamp(-step_clamp, step_clamp)
        v = (v + dv).clamp(-log_clamp, log_clamp)

        # Token step: equalize row RMS across the D channels.
        x_scaled = xf * torch.exp(-(u + v))
        rms_tok = torch.sqrt(x_scaled.square().mean(dim=-1, keepdim=True) + eps)
        du = (damping * torch.log(rms_tok)).clamp(-step_clamp, step_clamp)
        u = (u + du).clamp(-log_clamp, log_clamp)

        # Shift gauge so log(s_tok) stays centered around zero (avoids FP16 overflow).
        u_mean = u.mean(dim=-2, keepdim=True)
        u = (u - u_mean).clamp(-log_clamp, log_clamp)
        v = (v + u_mean).clamp(-log_clamp, log_clamp)

    s_tok = torch.exp(u)
    s_ch = torch.exp(v)
    x_norm = xf * torch.exp(-(u + v))
    return x_norm, s_tok.squeeze(-1), s_ch.squeeze(-2)


def _pack_u_bits(q_int: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes in [0, 2^bits - 1] along last dim into uint8 bytes."""
    q_u8 = q_int.to(torch.uint8)
    prefix = q_u8.shape[:-1]
    dim = q_u8.shape[-1]
    if bits == 4:
        pairs = q_u8.reshape(*prefix, dim // 2, 2)
        return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    if bits == 2:
        quads = q_u8.reshape(*prefix, dim // 4, 4)
        return (
            quads[..., 0]
            | (quads[..., 1] << 2)
            | (quads[..., 2] << 4)
            | (quads[..., 3] << 6)
        ).contiguous()
    raise ValueError(f"unsupported KVarN bit width {bits}; expected 2 or 4")


def _unpack_u_bits(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack uint8 bytes back into float32 integer codes in [0, 2^bits - 1]."""
    prefix = packed.shape[:-1]
    n_bytes = packed.shape[-1]
    p = packed.to(torch.int32)
    if bits == 4:
        lo = p & 0xF
        hi = (p >> 4) & 0xF
        return torch.stack((lo, hi), dim=-1).reshape(*prefix, n_bytes * 2).to(torch.float32)
    if bits == 2:
        c0 = p & 0x3
        c1 = (p >> 2) & 0x3
        c2 = (p >> 4) & 0x3
        c3 = (p >> 6) & 0x3
        return (
            torch.stack((c0, c1, c2, c3), dim=-1)
            .reshape(*prefix, n_bytes * 4)
            .to(torch.float32)
        )
    raise ValueError(f"unsupported KVarN bit width {bits}; expected 2 or 4")


def _quantize_affine_rtn(
    x: torch.Tensor,
    bits: int,
    reduce_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric uniform RTN with MSE-optimal range shrink along ``reduce_dim``.

    Searches a small set of symmetric range shrinks around the midpoint on tile
    flush (zero decode cost, zero extra metadata) to avoid 1-2 extreme tail draws
    inflating quantization step size, especially at 2-bit precision.

    Returns:
        ``(q_int, delta, zero_pt)`` where ``x_hat = delta * q_int + zero_pt`` and
        ``delta`` / ``zero_pt`` have ``reduce_dim`` squeezed out.
    """
    q_max = float((1 << bits) - 1)
    x_min = x.amin(dim=reduce_dim, keepdim=True)
    x_max = x.amax(dim=reduce_dim, keepdim=True)
    mid = 0.5 * (x_min + x_max)
    half_span = (0.5 * (x_max - x_min)).clamp_min(1e-6)

    alphas = (0.55, 0.65, 0.75, 0.85, 1.0) if bits == 2 else (0.85, 0.92, 1.0)
    best_err: torch.Tensor | None = None
    best_q: torch.Tensor | None = None
    best_delta: torch.Tensor | None = None
    best_z: torch.Tensor | None = None

    for alpha in alphas:
        r = half_span * alpha
        z = mid - r
        delta = (2.0 * r / q_max).clamp_min(1e-6)
        q = torch.round((x - z) / delta).clamp(0.0, q_max)
        err = (x - (delta * q + z)).square().mean(dim=reduce_dim, keepdim=True)
        if best_err is None:
            best_err = err
            best_q = q
            best_delta = delta
            best_z = z
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
            best_delta = torch.where(better, delta, best_delta)
            best_z = torch.where(better, z, best_z)

    assert best_q is not None and best_delta is not None and best_z is not None
    return (
        best_q.to(torch.uint8),
        best_delta.squeeze(reduce_dim),
        best_z.squeeze(reduce_dim),
    )


class KVarNKVCache:
    """Huawei CSL KVarN tiled dual-scaled affine KV cache (arXiv:2606.03458).

    Accepts ``[batch, seq_add, n_kv_heads, head_dim]`` or
    ``[seq_add, n_kv_heads, head_dim]`` in ``append``, buffers recent tokens in
    an unquantized FP16 tail pool, flushes each completed ``tile_size``-token
    page through FWHT + 8-iter Log-Sinkhorn VarN + asymmetric RTN with algebraic
    scale absorption, and preserves ``n_sink`` initial tokens in FP16.
    """

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        preset: str = "k4v2",
        tile_size: int = 128,
        n_sink: int = 4,
        bypass_quant: bool = False,
        varn_iters: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if preset not in KVARN_PRESETS:
            raise ValueError(
                f"unknown KVarN preset {preset!r}; choose from {sorted(KVARN_PRESETS)}"
            )
        if n_kv_heads < 1 or head_dim < 1 or max_seq_len < 1 or batch_size < 1:
            raise ValueError(
                f"invalid geometry: batch={batch_size}, kv_heads={n_kv_heads}, "
                f"head_dim={head_dim}, max_seq_len={max_seq_len}"
            )
        if tile_size < 1:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        if n_sink < 0:
            raise ValueError(f"n_sink must be non-negative, got {n_sink}")

        self.cfg = KVARN_PRESETS[preset]
        self.preset = preset
        self.k_bits = self.cfg.k_bits
        self.v_bits = self.cfg.v_bits
        self.varn_iters = self.cfg.varn_iters if varn_iters is None else int(varn_iters)
        self.batch_size = int(batch_size)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.padded_dim = max(8, _next_pow2(head_dim))
        self.max_seq_len = int(max_seq_len)
        self.tile_size = int(tile_size)
        self.n_sink = 0 if bypass_quant else min(int(n_sink), self.max_seq_len)
        self.bypass_quant = bool(bypass_quant)
        self.device = torch.device(device)

        self.k_packed_bytes = (self.padded_dim * self.k_bits) // 8
        self.v_packed_bytes = (self.padded_dim * self.v_bits) // 8

        self.seq_len = 0
        self._sink_len = 0
        self._n_tiles = 0
        self._tail_len = 0

        if self.bypass_quant:
            self.max_tiles = 0
            self.k_packed = torch.empty((0,), dtype=torch.uint8, device=self.device)
            self.k_s_abs = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.k_z_abs = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.k_s2 = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.v_packed = torch.empty((0,), dtype=torch.uint8, device=self.device)
            self.v_s_abs = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.v_z_abs = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.v_s2 = torch.empty((0,), dtype=torch.float16, device=self.device)
            self.k_sink: torch.Tensor | None = None
            self.v_sink: torch.Tensor | None = None
            self.k_tail = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_tail = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim),
                dtype=torch.float16,
                device=self.device,
            )
        else:
            self.max_tiles = max(0, (self.max_seq_len - self.n_sink) // self.tile_size)
            self.k_packed = torch.zeros(
                (
                    self.batch_size,
                    self.n_kv_heads,
                    self.max_tiles,
                    self.tile_size,
                    self.k_packed_bytes,
                ),
                dtype=torch.uint8,
                device=self.device,
            )
            self.k_s_abs = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.padded_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.k_z_abs = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.padded_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.k_s2 = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.tile_size),
                dtype=torch.float16,
                device=self.device,
            )

            self.v_packed = torch.zeros(
                (
                    self.batch_size,
                    self.n_kv_heads,
                    self.max_tiles,
                    self.tile_size,
                    self.v_packed_bytes,
                ),
                dtype=torch.uint8,
                device=self.device,
            )
            self.v_s_abs = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.tile_size),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_z_abs = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.tile_size),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_s2 = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.max_tiles, self.padded_dim),
                dtype=torch.float16,
                device=self.device,
            )

            self.k_sink = (
                torch.zeros(
                    (self.batch_size, self.n_kv_heads, self.n_sink, self.head_dim),
                    dtype=torch.float16,
                    device=self.device,
                )
                if self.n_sink > 0
                else None
            )
            self.v_sink = (
                torch.zeros(
                    (self.batch_size, self.n_kv_heads, self.n_sink, self.head_dim),
                    dtype=torch.float16,
                    device=self.device,
                )
                if self.n_sink > 0
                else None
            )
            self.k_tail = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.tile_size, self.head_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_tail = torch.zeros(
                (self.batch_size, self.n_kv_heads, self.tile_size, self.head_dim),
                dtype=torch.float16,
                device=self.device,
            )

    def _pad_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded_dim == self.head_dim:
            return x
        return F.pad(x, (0, self.padded_dim - self.head_dim))

    def _quantize_and_store_tiles(
        self,
        k_tiles: torch.Tensor,
        v_tiles: torch.Tensor,
        tile_start: int,
    ) -> None:
        """Compress [B, H_kv, n_new, tile_size, head_dim] tiles through all 3 stages."""
        n_new = int(k_tiles.shape[2])
        if n_new == 0:
            return
        tile_end = tile_start + n_new

        # Stage 1: Orthonormal channel FWHT along padded_dim.
        k_fwht = _fwht_last_dim(self._pad_last_dim(k_tiles.to(torch.float32)))
        v_fwht = _fwht_last_dim(self._pad_last_dim(v_tiles.to(torch.float32)))

        # Stage 2: 8-iter log-domain Sinkhorn-Knopp variance normalization (VarN).
        k_norm, k_s_tok, k_s_ch = log_sinkhorn_varn(k_fwht, n_iters=self.varn_iters)
        v_norm, v_s_tok, v_s_ch = log_sinkhorn_varn(v_fwht, n_iters=self.varn_iters)

        # Stage 3: Asymmetric uniform RTN + algebraic scale absorption.
        # Keys: per-channel quantization (reduce over token axis -2), absorb s_ch into (delta, z).
        k_q, k_delta, k_z = _quantize_affine_rtn(k_norm, self.k_bits, reduce_dim=-2)
        self.k_packed[:, :, tile_start:tile_end, :, :] = _pack_u_bits(k_q, self.k_bits)
        self.k_s_abs[:, :, tile_start:tile_end, :] = (k_s_ch * k_delta).to(torch.float16)
        self.k_z_abs[:, :, tile_start:tile_end, :] = (k_s_ch * k_z).to(torch.float16)
        self.k_s2[:, :, tile_start:tile_end, :] = k_s_tok.to(torch.float16)

        # Values: per-token quantization (reduce over channel axis -1), absorb s_tok into (delta, z).
        v_q, v_delta, v_z = _quantize_affine_rtn(v_norm, self.v_bits, reduce_dim=-1)
        self.v_packed[:, :, tile_start:tile_end, :, :] = _pack_u_bits(v_q, self.v_bits)
        self.v_s_abs[:, :, tile_start:tile_end, :] = (v_s_tok * v_delta).to(torch.float16)
        self.v_z_abs[:, :, tile_start:tile_end, :] = (v_s_tok * v_z).to(torch.float16)
        self.v_s2[:, :, tile_start:tile_end, :] = v_s_ch.to(torch.float16)

    def _reconstruct_tile_range(
        self,
        tile_start: int,
        tile_end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize tiles [tile_start, tile_end) back to original [B, H_kv, S, D] float32."""
        k_q = _unpack_u_bits(self.k_packed[:, :, tile_start:tile_end, :, :], self.k_bits)
        k_s_abs = self.k_s_abs[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-2)
        k_z_abs = self.k_z_abs[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-2)
        k_s2 = self.k_s2[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-1)
        k_fwht = k_s2 * (k_s_abs * k_q + k_z_abs)
        k_orig = _fwht_last_dim(k_fwht)[..., : self.head_dim]

        v_q = _unpack_u_bits(self.v_packed[:, :, tile_start:tile_end, :, :], self.v_bits)
        v_s_abs = self.v_s_abs[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-1)
        v_z_abs = self.v_z_abs[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-1)
        v_s2 = self.v_s2[:, :, tile_start:tile_end, :].to(torch.float32).unsqueeze(-2)
        v_fwht = v_s2 * (v_s_abs * v_q + v_z_abs)
        v_orig = _fwht_last_dim(v_fwht)[..., : self.head_dim]

        n_t = tile_end - tile_start
        return (
            k_orig.reshape(self.batch_size, self.n_kv_heads, n_t * self.tile_size, self.head_dim),
            v_orig.reshape(self.batch_size, self.n_kv_heads, n_t * self.tile_size, self.head_dim),
        )

    def reset(self) -> None:
        """Reset sequence position without reallocating buffers."""
        self.seq_len = 0
        self._sink_len = 0
        self._n_tiles = 0
        self._tail_len = 0

    def crop(self, new_len: int) -> None:
        """Roll back cache to ``new_len`` tokens (supports negative relative rollback)."""
        if new_len < 0:
            target = max(0, self.seq_len - abs(int(new_len)))
        else:
            target = max(0, min(self.seq_len, int(new_len)))

        if self.bypass_quant:
            self._tail_len = target
            self.seq_len = target
            return

        if target <= self._sink_len:
            self._sink_len = target
            self._n_tiles = 0
            self._tail_len = 0
            self.seq_len = target
            return

        rem = target - self._sink_len
        full_tiles = rem // self.tile_size
        new_tail = rem % self.tile_size

        if full_tiles == self._n_tiles:
            self._tail_len = new_tail
            self.seq_len = target
            return

        # Cropped back inside a previously quantized tile: restore its prefix to the FP16 tail.
        if new_tail > 0:
            k_tile, v_tile = self._reconstruct_tile_range(full_tiles, full_tiles + 1)
            self.k_tail[:, :, :new_tail, :] = k_tile[:, :, :new_tail, :].to(torch.float16)
            self.v_tail[:, :, :new_tail, :] = v_tile[:, :, :new_tail, :].to(torch.float16)
        self._n_tiles = full_tiles
        self._tail_len = new_tail
        self.seq_len = target

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Append K/V tensors of shape [B, seq_add, H_kv, D] or [seq_add, H_kv, D]."""
        if k.ndim == 3:
            if self.batch_size != 1:
                raise ValueError(
                    f"3D K/V requires batch_size=1, cache has batch_size={self.batch_size}"
                )
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        b_sz, seq_add, n_h, dim = k.shape
        if b_sz != self.batch_size or n_h != self.n_kv_heads or dim != self.head_dim:
            raise ValueError(
                f"expected ({self.batch_size}, *, {self.n_kv_heads}, {self.head_dim}), "
                f"got {tuple(k.shape)}"
            )
        if self.seq_len + seq_add > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {self.seq_len} + {seq_add} > max_seq_len={self.max_seq_len}"
            )
        if seq_add == 0:
            return

        k_bhsd = k.detach().permute(0, 2, 1, 3).to(device=self.device, dtype=torch.float16)
        v_bhsd = v.detach().permute(0, 2, 1, 3).to(device=self.device, dtype=torch.float16)

        if self.bypass_quant:
            pos = self._tail_len
            self.k_tail[:, :, pos : pos + seq_add, :] = k_bhsd
            self.v_tail[:, :, pos : pos + seq_add, :] = v_bhsd
            self._tail_len = pos + seq_add
            self.seq_len += seq_add
            return

        cursor = 0
        # 1. Fill FP16 attention sinks first.
        if self._sink_len < self.n_sink:
            assert self.k_sink is not None and self.v_sink is not None
            take = min(seq_add, self.n_sink - self._sink_len)
            self.k_sink[:, :, self._sink_len : self._sink_len + take, :] = k_bhsd[:, :, :take, :]
            self.v_sink[:, :, self._sink_len : self._sink_len + take, :] = v_bhsd[:, :, :take, :]
            self._sink_len += take
            cursor += take

        rem = seq_add - cursor
        if rem > 0:
            k_rem = k_bhsd[:, :, cursor:, :]
            v_rem = v_bhsd[:, :, cursor:, :]

            # 2. Complete the in-progress tail tile if enough tokens arrive.
            if self._tail_len > 0 and self._tail_len + rem >= self.tile_size:
                need = self.tile_size - self._tail_len
                self.k_tail[:, :, self._tail_len : self.tile_size, :] = k_rem[:, :, :need, :]
                self.v_tail[:, :, self._tail_len : self.tile_size, :] = v_rem[:, :, :need, :]
                self._quantize_and_store_tiles(
                    self.k_tail.unsqueeze(2),
                    self.v_tail.unsqueeze(2),
                    self._n_tiles,
                )
                self._n_tiles += 1
                self._tail_len = 0
                k_rem = k_rem[:, :, need:, :]
                v_rem = v_rem[:, :, need:, :]
                rem -= need

            # 3. Bulk-quantize any full tiles directly (fast prefill path).
            n_full = rem // self.tile_size
            if n_full > 0:
                bulk_len = n_full * self.tile_size
                k_bulk = k_rem[:, :, :bulk_len, :].reshape(
                    self.batch_size, self.n_kv_heads, n_full, self.tile_size, self.head_dim
                )
                v_bulk = v_rem[:, :, :bulk_len, :].reshape(
                    self.batch_size, self.n_kv_heads, n_full, self.tile_size, self.head_dim
                )
                self._quantize_and_store_tiles(k_bulk, v_bulk, self._n_tiles)
                self._n_tiles += n_full
                k_rem = k_rem[:, :, bulk_len:, :]
                v_rem = v_rem[:, :, bulk_len:, :]
                rem -= bulk_len

            # 4. Store remaining (< tile_size) tokens in the unquantized FP16 tail pool.
            if rem > 0:
                self.k_tail[:, :, self._tail_len : self._tail_len + rem, :] = k_rem
                self.v_tail[:, :, self._tail_len : self._tail_len + rem, :] = v_rem
                self._tail_len += rem

        self.seq_len += seq_add

    def reconstruct_kv(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct [batch, n_kv_heads, seq_len, head_dim] K and V tensors."""
        out_dev = device or self.device
        if self.seq_len == 0:
            empty = torch.empty(
                (self.batch_size, self.n_kv_heads, 0, self.head_dim),
                device=out_dev,
                dtype=dtype,
            )
            return empty, empty.clone()

        if self.bypass_quant:
            k_out = self.k_tail[:, :, : self._tail_len, :]
            v_out = self.v_tail[:, :, : self._tail_len, :]
            return k_out.to(device=out_dev, dtype=dtype), v_out.to(device=out_dev, dtype=dtype)

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []

        if self._sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            k_parts.append(self.k_sink[:, :, : self._sink_len, :].to(torch.float32))
            v_parts.append(self.v_sink[:, :, : self._sink_len, :].to(torch.float32))

        if self._n_tiles > 0:
            kt, vt = self._reconstruct_tile_range(0, self._n_tiles)
            k_parts.append(kt)
            v_parts.append(vt)

        if self._tail_len > 0:
            k_parts.append(self.k_tail[:, :, : self._tail_len, :].to(torch.float32))
            v_parts.append(self.v_tail[:, :, : self._tail_len, :].to(torch.float32))

        k_cat = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_cat = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_cat.to(device=out_dev, dtype=dtype), v_cat.to(device=out_dev, dtype=dtype)

    def _try_cuda_decode_attn(
        self,
        q_4d: torch.Tensor,
        scale: float,
        start_pos: int,
    ) -> torch.Tensor | None:
        if (
            self.device.type != "cuda"
            or q_4d.shape[2] > 8
            or self.padded_dim not in (64, 128, 256)
            or not cuda_ext.is_available()
        ):
            return None
        try:
            ext = cuda_ext.get_cuda_ext()
        except Exception:
            return None
        fn = getattr(ext, "loom_cuda_kvarn_decode_attn", None)
        if fn is None:
            return None

        seq_t = getattr(self, "_cuda_seq_t", None)
        pos_t = getattr(self, "_cuda_pos_t", None)
        if seq_t is None or seq_t.device != q_4d.device:
            seq_t = torch.tensor([self.seq_len], dtype=torch.int64, device=q_4d.device)
            pos_t = torch.tensor([start_pos], dtype=torch.int64, device=q_4d.device)
            self._cuda_seq_t = seq_t
            self._cuda_pos_t = pos_t
        elif not torch.cuda.is_current_stream_capturing():
            seq_t.fill_(int(self.seq_len))
            pos_t.fill_(int(start_pos))

        b_sz, n_q_heads, m_q, padded_d = q_4d.shape
        max_splits = 1 if self.seq_len <= 256 else 32
        p_out = p_m = p_l = None
        if max_splits > 1:
            scratch = getattr(self, "_cuda_split_scratch", None)
            need_key = (b_sz, n_q_heads, m_q, max_splits, padded_d)
            if scratch is None or scratch[0] != need_key:
                p_out = torch.empty(
                    (b_sz, n_q_heads, m_q, max_splits, padded_d),
                    dtype=torch.float32,
                    device=self.device,
                )
                p_m = torch.empty(
                    (b_sz, n_q_heads, m_q, max_splits),
                    dtype=torch.float32,
                    device=self.device,
                )
                p_l = torch.empty(
                    (b_sz, n_q_heads, m_q, max_splits),
                    dtype=torch.float32,
                    device=self.device,
                )
                self._cuda_split_scratch = (need_key, p_out, p_m, p_l)
            else:
                _, p_out, p_m, p_l = scratch

        return fn(
            q_4d.contiguous(),
            self.k_packed,
            self.k_s_abs,
            self.k_z_abs,
            self.k_s2,
            self.v_packed,
            self.v_s_abs,
            self.v_z_abs,
            self.v_s2,
            self.k_sink,
            self.v_sink,
            self.k_tail,
            self.v_tail,
            seq_t,
            int(self.k_bits),
            int(self.v_bits),
            int(self.tile_size),
            int(self.max_seq_len),
            float(scale),
            bool(self.bypass_quant),
            pos_t,
            p_out,
            p_m,
            p_l,
            -1 if max_splits > 1 else int(self.seq_len),
            max_splits,
        )

    @staticmethod
    def _online_merge_fp16_chunk(
        q_bhgmd: torch.Tensor,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        global_start: int,
        start_pos: int,
        scale: float,
        running_max: torch.Tensor,
        running_sum: torch.Tensor,
        acc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_q = int(q_bhgmd.shape[3])
        chunk_len = int(k_fp16.shape[2])
        scores = torch.einsum("bhgmd,bhsd->bhgms", q_bhgmd, k_fp16.to(torch.float32)) * scale

        t_pos = torch.arange(global_start, global_start + chunk_len, device=q_bhgmd.device)
        q_pos = torch.arange(start_pos, start_pos + m_q, device=q_bhgmd.device)
        causal_mask = t_pos.view(1, 1, 1, 1, chunk_len) <= q_pos.view(1, 1, 1, m_q, 1)
        valid_any = causal_mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~causal_mask, -1e30)

        blk_max = scores.amax(dim=-1, keepdim=True)
        new_max = torch.where(valid_any, torch.maximum(running_max, blk_max), running_max)
        corr = torch.where(valid_any, torch.exp(running_max - new_max), torch.ones_like(running_max))
        w = torch.where(causal_mask, torch.exp(scores - new_max), torch.zeros_like(scores))

        running_sum = running_sum * corr + w.sum(dim=-1, keepdim=True)
        acc = acc * corr + torch.einsum("bhgms,bhsd->bhgmd", w, v_fp16.to(torch.float32))
        return new_max, running_sum, acc

    def decode_attention(
        self,
        q: torch.Tensor,
        attn_scale: float | None = None,
        use_native: bool = True,
        start_pos: int | None = None,
    ) -> torch.Tensor:
        """Online-softmax decode / multi-query causal verify attention.

        Supports ``q`` of shape:
          - ``[n_q_heads, head_dim]`` (2D, batch=1, M=1)
          - ``[batch, n_q_heads, head_dim]`` (3D, M=1)
          - ``[batch, n_q_heads, m_q, head_dim]`` (4D, causal verify M >= 1)

        Returns a tensor with the same shape, device, and dtype as ``q``.
        """
        if self.seq_len == 0:
            raise ValueError("cannot attend over empty KV cache")

        orig_ndim = q.ndim
        orig_device = q.device
        orig_dtype = q.dtype

        if orig_ndim == 2:
            if self.batch_size != 1:
                raise ValueError(
                    f"2D query requires batch_size=1, cache has batch_size={self.batch_size}"
                )
            q_4d = q.unsqueeze(0).unsqueeze(2)
        elif orig_ndim == 3:
            q_4d = q.unsqueeze(2)
        elif orig_ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"expected 2D, 3D, or 4D query, got shape {tuple(q.shape)}")

        b_sz, n_q_heads, m_q, dim = q_4d.shape
        if b_sz != self.batch_size or dim != self.head_dim or n_q_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"invalid query shape {tuple(q.shape)} for batch={self.batch_size}, "
                f"kv_heads={self.n_kv_heads}, dim={self.head_dim}"
            )

        scale = (1.0 / math.sqrt(float(self.head_dim))) if attn_scale is None else float(attn_scale)
        eff_start_pos = (self.seq_len - m_q) if start_pos is None else int(start_pos)

        q_dev = q_4d.to(device=self.device)
        if use_native:
            native_out = self._try_cuda_decode_attn(q_dev, scale, eff_start_pos)
            if native_out is not None:
                out_t = native_out.to(device=orig_device, dtype=orig_dtype)
                if orig_ndim == 2:
                    return out_t.squeeze(2).squeeze(0)
                if orig_ndim == 3:
                    return out_t.squeeze(2)
                return out_t

        gqa_ratio = n_q_heads // self.n_kv_heads
        q_orig = q_dev.to(torch.float32).reshape(b_sz, self.n_kv_heads, gqa_ratio, m_q, dim)

        running_max = torch.full(
            (b_sz, self.n_kv_heads, gqa_ratio, m_q, 1),
            -1e30,
            dtype=torch.float32,
            device=self.device,
        )
        running_sum = torch.zeros(
            (b_sz, self.n_kv_heads, gqa_ratio, m_q, 1),
            dtype=torch.float32,
            device=self.device,
        )
        acc_orig = torch.zeros(
            (b_sz, self.n_kv_heads, gqa_ratio, m_q, dim),
            dtype=torch.float32,
            device=self.device,
        )

        # 1. Quantized KVarN tiles using exact algebraic scale absorption in FWHT space.
        if not self.bypass_quant and self._n_tiles > 0:
            q_fwht = _fwht_last_dim(self._pad_last_dim(q_orig))  # [B, H_kv, G, M, padded_D]
            acc_fwht = torch.zeros(
                (b_sz, self.n_kv_heads, gqa_ratio, m_q, self.padded_dim),
                dtype=torch.float32,
                device=self.device,
            )
            q_pos = torch.arange(eff_start_pos, eff_start_pos + m_q, device=self.device)

            for ti in range(self._n_tiles):
                t_base = self._sink_len + ti * self.tile_size
                if t_base > eff_start_pos + m_q - 1:
                    break

                # Fold per-channel K scale into Q and precompute zero-point bias once per tile.
                ks_abs = self.k_s_abs[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.padded_dim
                )
                kz_abs = self.k_z_abs[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.padded_dim
                )
                ks2 = self.k_s2[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.tile_size
                )

                q_tilde = q_fwht * ks_abs
                b_q = (q_fwht * kz_abs).sum(dim=-1, keepdim=True)  # [B, H_kv, G, M, 1]

                k_q = _unpack_u_bits(self.k_packed[:, :, ti, :, :], self.k_bits)  # [B, H_kv, S, D]
                dot = torch.einsum("bhgmd,bhsd->bhgms", q_tilde, k_q)
                scores = (dot + b_q) * (ks2 * scale)

                t_pos = torch.arange(t_base, t_base + self.tile_size, device=self.device)
                causal_mask = t_pos.view(1, 1, 1, 1, self.tile_size) <= q_pos.view(1, 1, 1, m_q, 1)
                valid_any = causal_mask.any(dim=-1, keepdim=True)
                scores = scores.masked_fill(~causal_mask, -1e30)

                blk_max = scores.amax(dim=-1, keepdim=True)
                new_max = torch.where(valid_any, torch.maximum(running_max, blk_max), running_max)
                corr = torch.where(
                    valid_any, torch.exp(running_max - new_max), torch.ones_like(running_max)
                )
                w = torch.where(causal_mask, torch.exp(scores - new_max), torch.zeros_like(scores))

                # Fold per-token V scale into softmax weights P; multiply v_s2 once per tile.
                vs_abs = self.v_s_abs[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.tile_size
                )
                vz_abs = self.v_z_abs[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.tile_size
                )
                vs2 = self.v_s2[:, :, ti, :].to(torch.float32).view(
                    b_sz, self.n_kv_heads, 1, 1, self.padded_dim
                )

                v_q = _unpack_u_bits(self.v_packed[:, :, ti, :, :], self.v_bits)
                w_scaled = w * vs_abs
                z_term = (w * vz_abs).sum(dim=-1, keepdim=True)
                tile_v = (torch.einsum("bhgms,bhsd->bhgmd", w_scaled, v_q) + z_term) * vs2

                running_sum = running_sum * corr + w.sum(dim=-1, keepdim=True)
                acc_fwht = acc_fwht * corr + tile_v
                running_max = new_max

            # Linearity of FWHT: unrotate aggregated quantized V accumulator once.
            acc_orig = _fwht_last_dim(acc_fwht)[..., :dim]

        # 2. Merge FP16 attention sinks in original space.
        if not self.bypass_quant and self._sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            running_max, running_sum, acc_orig = self._online_merge_fp16_chunk(
                q_orig,
                self.k_sink[:, :, : self._sink_len, :],
                self.v_sink[:, :, : self._sink_len, :],
                0,
                eff_start_pos,
                scale,
                running_max,
                running_sum,
                acc_orig,
            )

        # 3. Merge FP16 tail pool (or entire FP16 buffer when bypass_quant=True).
        if self._tail_len > 0:
            tail_base = 0 if self.bypass_quant else (self._sink_len + self._n_tiles * self.tile_size)
            running_max, running_sum, acc_orig = self._online_merge_fp16_chunk(
                q_orig,
                self.k_tail[:, :, : self._tail_len, :],
                self.v_tail[:, :, : self._tail_len, :],
                tail_base,
                eff_start_pos,
                scale,
                running_max,
                running_sum,
                acc_orig,
            )

        out_full = acc_orig / running_sum.clamp_min(1e-12)
        out_4d = out_full.reshape(b_sz, n_q_heads, m_q, dim).to(
            device=orig_device, dtype=orig_dtype
        )
        if orig_ndim == 2:
            return out_4d.squeeze(2).squeeze(0)
        if orig_ndim == 3:
            return out_4d.squeeze(2)
        return out_4d

    def memory_bytes(self) -> int:
        """Active memory footprint in bytes for the currently populated tokens."""
        if self.seq_len == 0:
            return 0
        if self.bypass_quant:
            return self.batch_size * self.n_kv_heads * self._tail_len * self.head_dim * 2 * 2

        sink_bytes = self.batch_size * self.n_kv_heads * self._sink_len * self.head_dim * 2 * 2
        tail_bytes = self.batch_size * self.n_kv_heads * self._tail_len * self.head_dim * 2 * 2

        per_tile_packed = self.tile_size * (self.k_packed_bytes + self.v_packed_bytes)
        per_tile_scales = (
            (2 * self.padded_dim + self.tile_size) + (2 * self.tile_size + self.padded_dim)
        ) * 2
        tile_bytes = self.batch_size * self.n_kv_heads * self._n_tiles * (
            per_tile_packed + per_tile_scales
        )
        return sink_bytes + tile_bytes + tail_bytes

    def fp16_equivalent_bytes(self) -> int:
        """Uncompressed FP16 K+V memory footprint for the current sequence length."""
        return self.batch_size * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2

    def compression_ratio(self) -> float:
        """Return FP16 equivalent bytes divided by active KVarN bytes."""
        mem = self.memory_bytes()
        if mem <= 0:
            return 1.0
        return float(self.fp16_equivalent_bytes()) / float(mem)
