"""Pre-allocated CUDA-Graph-safe static, paged, and residual-loop KV caches for MATE."""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from . import cuda_ext
from ._hadamard import _fwht_last_dim, _get_hadamard_mat, _next_pow2
from ._protocols import KVCacheProtocol, PagePoolProtocol
from .cuda_ext import _ops_kv
from .e8_kv import (
    E8_RATE_CONFIGS,
    E8LatticeKVCache,
    E8RateConfig,
    _e8_bytes_per_vec,
    _rotate_forward,
    _rotate_inverse,
)
from .kvarn_kv import KVARN_PRESETS, KVarNKVCache


def _e8_rotate_forward(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and hasattr(cuda_ext, "e8_rotate") and cuda_ext.is_available():
        return cuda_ext.e8_rotate(x, quats, inverse=False)
    return _rotate_forward(x, quats)


def _e8_rotate_inverse(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and hasattr(cuda_ext, "e8_rotate") and cuda_ext.is_available():
        return cuda_ext.e8_rotate(x, quats, inverse=True)
    return _rotate_inverse(x, quats)


def _pad_betas_8(betas: torch.Tensor) -> torch.Tensor:
    if betas.numel() >= 8:
        return betas[:8].contiguous()
    reps = (8 + betas.numel() - 1) // betas.numel()
    return betas.repeat(reps)[:8].contiguous()


def _sdpa_attend_range(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    scaling: float,
    sliding_window: int | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Causal SDPA over [0 .. start_pos + M - 1] with optional GQA, window, and softcap."""
    m = int(q.shape[2])
    total_len = int(k.shape[2])
    use_gqa = q.shape[1] != k.shape[1]

    if softcap is None:
        if m == 1 and sliding_window is None:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=False, scale=scaling, enable_gqa=use_gqa
            )
        if start_pos == 0 and m == total_len and sliding_window is None:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=True, scale=scaling, enable_gqa=use_gqa
            )
        q_pos = torch.arange(start_pos, start_pos + m, device=q.device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos
        if sliding_window is not None:
            mask = mask & (k_pos > (q_pos - sliding_window))
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            is_causal=False,
            scale=scaling,
            enable_gqa=use_gqa,
        )

    k_use = k
    v_use = v
    if use_gqa:
        gqa_ratio = q.shape[1] // k.shape[1]
        k_use = k.repeat_interleave(gqa_ratio, dim=1)
        v_use = v.repeat_interleave(gqa_ratio, dim=1)
    scores = torch.matmul(q, k_use.transpose(-2, -1)) * scaling
    scores = torch.tanh(scores / softcap) * softcap
    if m > 1 or sliding_window is not None:
        q_pos = torch.arange(start_pos, start_pos + m, device=q.device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos
        if sliding_window is not None:
            mask = mask & (k_pos > (q_pos - sliding_window))
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q.dtype)
    return torch.matmul(weights, v_use)


class StaticFP16KVCache:
    """Pre-allocated static-shape FP16/BF16/FP32 KV cache compatible with torch.cuda.CUDAGraph."""

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        if num_layers < 1 or n_kv_heads < 1 or head_dim < 1 or max_seq_len < 1:
            raise ValueError(
                f"invalid StaticFP16KVCache geometry: layers={num_layers}, "
                f"kv_heads={n_kv_heads}, head_dim={head_dim}, max_seq_len={max_seq_len}"
            )
        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        self.k_bufs: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_bufs: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.arange_t: torch.Tensor = torch.arange(
            self.max_seq_len, dtype=torch.long, device=self.device
        )

    @property
    def supports_cuda_graph(self) -> bool:
        return self.device.type == "cuda"

    def reset(self) -> None:
        self.seq_len = 0

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(new_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def compact_range(self, start_pos: int, path_indices: list[int] | tuple[int, ...]) -> None:
        """Compact accepted topological tree KV slots into contiguous [start_pos : start_pos + L]."""
        s0 = int(start_pos)
        n_keep = len(path_indices)
        if n_keep > 0 and list(path_indices) != list(range(n_keep)):
            for dst_i, src_i in enumerate(path_indices):
                if dst_i != src_i:
                    d_slot = s0 + dst_i
                    s_slot = s0 + int(src_i)
                    for idx in range(self.num_layers):
                        self.k_bufs[idx][:, :, d_slot, :].copy_(self.k_bufs[idx][:, :, s_slot, :])
                        self.v_bufs[idx][:, :, d_slot, :].copy_(self.v_bufs[idx][:, :, s_slot, :])
        self.crop(s0 + n_keep)

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        m = int(k.shape[2])
        end_pos = start_pos + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        self.k_bufs[layer_idx][:, :, start_pos:end_pos, :] = k
        self.v_bufs[layer_idx][:, :, start_pos:end_pos, :] = v

    def write_m_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_vec: torch.Tensor,
    ) -> None:
        """Graph-safe M>=1 KV write using in-place index_copy_ with zero host sync."""
        self.k_bufs[layer_idx].index_copy_(2, pos_vec, k)
        self.v_bufs[layer_idx].index_copy_(2, pos_vec, v)

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        """Graph-safe M=1 KV write using in-place index_copy_ with zero host sync."""
        self.write_m_graph(layer_idx, k, v, pos_t)

    def attend_m_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_vec: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        """Graph-safe M>=1 causal attention over static KV buffers with zero host sync."""
        del seq_len_t
        k_buf = self.k_bufs[layer_idx]
        v_buf = self.v_bufs[layer_idx]
        m_q = int(q.shape[2])
        q_pos = pos_vec.view(m_q, 1)
        k_pos = self.arange_t.view(1, self.max_seq_len)
        mask = k_pos <= q_pos
        if sliding_window is not None:
            mask = mask & (k_pos > (q_pos - sliding_window))
        attn_mask = mask.view(1, 1, m_q, self.max_seq_len)
        use_gqa = q.shape[1] != k_buf.shape[1]

        if softcap is None:
            return F.scaled_dot_product_attention(
                q,
                k_buf,
                v_buf,
                attn_mask=attn_mask,
                is_causal=False,
                scale=scaling,
                enable_gqa=use_gqa,
            )

        k_use = k_buf
        v_use = v_buf
        if use_gqa:
            gqa_ratio = q.shape[1] // k_buf.shape[1]
            k_use = k_buf.repeat_interleave(gqa_ratio, dim=1)
            v_use = v_buf.repeat_interleave(gqa_ratio, dim=1)
        scores = torch.matmul(q, k_use.transpose(-2, -1)) * scaling
        scores = torch.tanh(scores / softcap) * softcap
        scores = scores.masked_fill(~attn_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q.dtype)
        return torch.matmul(weights, v_use)

    def attend_m1_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        """Graph-safe M=1 attention over [0 .. pos_t] with static-shape mask."""
        return self.attend_m_graph(
            layer_idx,
            q,
            pos_vec=pos_t,
            seq_len_t=seq_len_t,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        m = int(q.shape[2])
        total_len = start_pos + m
        k = self.k_bufs[layer_idx][:, :, :total_len, :]
        v = self.v_bufs[layer_idx][:, :, :total_len, :]
        return _sdpa_attend_range(
            q,
            k,
            v,
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def memory_stats(self) -> dict[str, int | float]:
        fp16_bytes = self.num_layers * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2
        elem_bytes = self.dtype.itemsize
        actual_bytes = (
            self.num_layers * self.n_kv_heads * self.seq_len * self.head_dim * elem_bytes * 2
        )
        ratio = (fp16_bytes / actual_bytes) if actual_bytes > 0 else 1.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": actual_bytes,
            "compression_ratio": ratio,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
        }


class StaticE8KVCache:
    """Pre-allocated static-shape 8D E8 nested-lattice KV cache (100% CUDA-Graph safe)."""

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rate: str = "3.375",
        rate_k: str | None = None,
        rate_v: str | None = None,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        if num_layers < 1 or n_kv_heads < 1 or head_dim < 1 or max_seq_len < 1:
            raise ValueError(
                f"invalid StaticE8KVCache geometry: layers={num_layers}, "
                f"kv_heads={n_kv_heads}, head_dim={head_dim}, max_seq_len={max_seq_len}"
            )
        eff_rate_k = rate if rate_k is None else rate_k
        eff_rate_v = rate if rate_v is None else rate_v
        if eff_rate_k not in E8_RATE_CONFIGS:
            raise ValueError(
                f"unknown E8 rate_k {eff_rate_k!r}; choose from {sorted(E8_RATE_CONFIGS)}"
            )
        if eff_rate_v not in E8_RATE_CONFIGS:
            raise ValueError(
                f"unknown E8 rate_v {eff_rate_v!r}; choose from {sorted(E8_RATE_CONFIGS)}"
            )

        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.padded_dim = _next_pow2(self.head_dim)
        self.n_blocks = self.padded_dim // 8
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.rate_k = eff_rate_k
        self.rate_v = eff_rate_v
        self.cfg_k: E8RateConfig = E8_RATE_CONFIGS[eff_rate_k]
        self.cfg_v: E8RateConfig = E8_RATE_CONFIGS[eff_rate_v]
        self.bpv_k = _e8_bytes_per_vec(self.n_blocks, self.cfg_k.bits_per_block)
        self.bpv_v = _e8_bytes_per_vec(self.n_blocks, self.cfg_v.bits_per_block)
        self.seq_len = 0

        # Allocate per-layer E8 caches sharing read-only rotation tables and betas.
        self._layers: list[E8LatticeKVCache] = []
        first = E8LatticeKVCache(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            max_seq_len=self.max_seq_len,
            batch_size=1,
            rate=eff_rate_k,
            rate_k=eff_rate_k,
            rate_v=eff_rate_v,
            device=self.device,
            seed=self.seed,
        )
        self._layers.append(first)
        self.quats_k = first.quats_k
        self.quats_v = first.quats_v
        self.betas_k_raw = first.betas_k
        self.betas_v_raw = first.betas_v
        self.betas_k = _pad_betas_8(first.betas_k)
        self.betas_v = self.betas_k if self.cfg_v == self.cfg_k else _pad_betas_8(first.betas_v)

        for _ in range(1, self.num_layers):
            layer = E8LatticeKVCache(
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                batch_size=1,
                rate=eff_rate_k,
                rate_k=eff_rate_k,
                rate_v=eff_rate_v,
                device=self.device,
                seed=self.seed,
            )
            layer.quats_k = first.quats_k
            layer.quats_v = first.quats_v
            layer.betas_k = first.betas_k
            layer.betas_v = first.betas_v
            layer.betas_t = first.betas_t
            layer.g_mat = first.g_mat
            layer.g_inv = first.g_inv
            self._layers.append(layer)

        self.k_packed: list[torch.Tensor] = [layer.k_packed for layer in self._layers]
        self.v_packed: list[torch.Tensor] = [layer.v_packed for layer in self._layers]
        self.k_rms: list[torch.Tensor] = [layer.k_rms for layer in self._layers]
        self.v_rms: list[torch.Tensor] = [layer.v_rms for layer in self._layers]

        # Pre-warm GPU Hadamard matrix cache so CUDA-Graph capture never allocates it.
        if self.device.type != "cpu" and self.padded_dim <= 256:
            _get_hadamard_mat(self.padded_dim, self.device)

    @property
    def _use_cuda_e8(self) -> bool:
        return (
            self.device.type == "cuda"
            and self.padded_dim <= 256
            and cuda_ext.is_available()
        )

    @property
    def supports_cuda_graph(self) -> bool:
        return self._use_cuda_e8

    def _pad_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded_dim == self.head_dim:
            return x
        return F.pad(x, (0, self.padded_dim - self.head_dim))

    def _sync_layer_lengths(self, target_len: int) -> None:
        for layer in self._layers:
            layer.seq_len = target_len
            layer._comp_len = target_len

    def reset(self) -> None:
        self.seq_len = 0
        self._sync_layer_lengths(0)

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            target = max(0, self.seq_len - abs(int(new_len)))
        else:
            target = max(0, min(self.seq_len, int(new_len)))
        self.seq_len = target
        self._sync_layer_lengths(target)

    def compact_range(self, start_pos: int, path_indices: list[int] | tuple[int, ...]) -> None:
        """Compact accepted topological tree KV slots into contiguous [start_pos : start_pos + L]."""
        s0 = int(start_pos)
        n_keep = len(path_indices)
        if n_keep > 0 and list(path_indices) != list(range(n_keep)):
            for dst_i, src_i in enumerate(path_indices):
                if dst_i != src_i:
                    d_slot = s0 + dst_i
                    s_slot = s0 + int(src_i)
                    for idx in range(self.num_layers):
                        self.k_packed[idx][:, :, d_slot, :].copy_(self.k_packed[idx][:, :, s_slot, :])
                        self.v_packed[idx][:, :, d_slot, :].copy_(self.v_packed[idx][:, :, s_slot, :])
                        self.k_rms[idx][:, :, d_slot].copy_(self.k_rms[idx][:, :, s_slot])
                        self.v_rms[idx][:, :, d_slot].copy_(self.v_rms[idx][:, :, s_slot])
        self.crop(s0 + n_keep)

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        m = int(k.shape[2])
        end_pos = start_pos + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        layer = self._layers[layer_idx]
        layer.seq_len = start_pos
        layer._comp_len = start_pos

        if self._use_cuda_e8 and m <= 65535:
            k_f32 = self._pad_last_dim(k.to(device=self.device, dtype=torch.float32))
            v_f32 = self._pad_last_dim(v.to(device=self.device, dtype=torch.float32))
            k_rot = _e8_rotate_forward(k_f32, self.quats_k)
            v_rot = _e8_rotate_forward(v_f32, self.quats_v)
            cuda_ext.e8_pack_token(
                k_rot,
                self.betas_k,
                self.k_packed[layer_idx],
                self.k_rms[layer_idx],
                start_pos,
                self.cfg_k.q,
                self.cfg_k.bits_per_block,
            )
            cuda_ext.e8_pack_token(
                v_rot,
                self.betas_v,
                self.v_packed[layer_idx],
                self.v_rms[layer_idx],
                start_pos,
                self.cfg_v.q,
                self.cfg_v.bits_per_block,
            )
            layer.seq_len = end_pos
            layer._comp_len = end_pos
            return

        # E8LatticeKVCache.append expects [B, S, H_kv, D].
        layer.append(k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))

    def _ensure_v2_scratch(
        self, n_q_heads: int, m_q: int
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        max_splits = 16 if self.max_seq_len <= 4096 else 32
        q4_lut: torch.Tensor | None = None
        if self._use_cuda_e8 and (self.cfg_k.q == 4 or self.cfg_v.q == 4):
            q4_lut = cuda_ext.get_e8_q4_lut(self.device)
        if max_splits <= 1:
            return 1, None, None, None, q4_lut
        cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = getattr(
            self, "_v2_scratch_by_shape", None
        )
        if cache is None:
            cache = {}
            self._v2_scratch_by_shape = cache
        key = (int(n_q_heads), int(m_q))
        entry = cache.get(key)
        if entry is None:
            if m_q == 1:
                p_out = torch.empty(
                    (1, n_q_heads, max_splits, self.padded_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                p_m = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
                p_l = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            else:
                p_out = torch.empty(
                    (1, n_q_heads, m_q, max_splits, self.padded_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                p_m = torch.empty((1, n_q_heads, m_q, max_splits), dtype=torch.float32, device=self.device)
                p_l = torch.empty((1, n_q_heads, m_q, max_splits), dtype=torch.float32, device=self.device)
            entry = (p_out, p_m, p_l)
            cache[key] = entry
        return max_splits, entry[0], entry[1], entry[2], q4_lut

    def can_use_fused_qk_rope_e8(self) -> bool:
        return self._use_cuda_e8 and self.padded_dim in (64, 128, 256)

    def fused_qk_norm_rope_pack_and_attend(
        self,
        layer_idx: int,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        q_norm_params: tuple[torch.Tensor, float, float] | None,
        k_norm_params: tuple[torch.Tensor, float, float] | None,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        keep_f32: bool = False,
    ) -> torch.Tensor:
        """2-launch fused QK-Norm + RoPE + E8 K/V pack + E8 v2 causal attention (M=1,2,4,8)."""
        m_q = int(q_raw.shape[1])
        n_q_heads = int(q_raw.shape[2])
        q_nw = q_norm_params[0] if q_norm_params is not None else None
        k_nw = k_norm_params[0] if k_norm_params is not None else None
        norm_eps = q_norm_params[1] if q_norm_params is not None else (
            k_norm_params[1] if k_norm_params is not None else 1e-6
        )
        weight_offset = q_norm_params[2] if q_norm_params is not None else (
            k_norm_params[2] if k_norm_params is not None else 0.0
        )
        max_splits, p_out, p_m, p_l, q4_lut = self._ensure_v2_scratch(n_q_heads, m_q)

        q_rot_4d = cuda_ext.qk_norm_rope_e8_pack(
            q_raw.contiguous(),
            k_raw.contiguous(),
            v_raw.contiguous(),
            q_nw,
            k_nw,
            cos_cache,
            sin_cache,
            pos_t,
            self.quats_k,
            self.quats_v,
            self.betas_k,
            self.betas_v,
            self.k_packed[layer_idx],
            self.k_rms[layer_idx],
            self.v_packed[layer_idx],
            self.v_rms[layer_idx],
            self.cfg_k.q,
            self.cfg_k.bits_per_block,
            self.cfg_v.q,
            self.cfg_v.bits_per_block,
            norm_eps=norm_eps,
            weight_offset=weight_offset,
            rotate_q=True,
            q4_lut=q4_lut,
        )
        q_for_attn = q_rot_4d[:, :, 0, :].contiguous() if m_q == 1 else q_rot_4d
        if m_q == 1:
            out = cuda_ext.e8_decode_attn_v3(
                q_for_attn,
                self.k_packed[layer_idx],
                self.k_rms[layer_idx],
                self.v_packed[layer_idx],
                self.v_rms[layer_idx],
                self.betas_k,
                seq_len_t,
                self.cfg_k.q,
                self.cfg_k.bits_per_block,
                self.cfg_v.q,
                self.cfg_v.bits_per_block,
                float(scaling),
                v_betas=self.betas_v,
                pos_tensor=None,
                q4_lut=q4_lut,
                quats_k=None,
                quats_v=self.quats_v,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=self.max_seq_len,
                max_splits=max_splits,
            )
        else:
            out = cuda_ext.e8_decode_attn_v2(
                q_for_attn,
                self.k_packed[layer_idx],
                self.k_rms[layer_idx],
                self.v_packed[layer_idx],
                self.v_rms[layer_idx],
                self.betas_k,
                seq_len_t,
                self.cfg_k.q,
                self.cfg_k.bits_per_block,
                self.cfg_v.q,
                self.cfg_v.bits_per_block,
                float(scaling),
                v_betas=self.betas_v,
                pos_tensor=pos_t,
                q4_lut=q4_lut,
                quats_k=None,
                quats_v=self.quats_v,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=self.max_seq_len,
                max_splits=max_splits,
            )
        if m_q == 1:
            res = out[:, :, : self.head_dim].unsqueeze(2)
            return res if keep_f32 else res.to(dtype=q_raw.dtype)
        res = out[:, :, :, : self.head_dim]
        return res if keep_f32 else res.to(dtype=q_raw.dtype)

    def write_m_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        """Graph-safe M>=1 compressed E8 write using GPU pos tensor (zero host sync on CUDA)."""
        if self._use_cuda_e8:
            k_f32 = self._pad_last_dim(k.to(dtype=torch.float32))
            v_f32 = self._pad_last_dim(v.to(dtype=torch.float32))
            k_rot = _e8_rotate_forward(k_f32, self.quats_k)
            v_rot = _e8_rotate_forward(v_f32, self.quats_v)
            cuda_ext.e8_pack_token(
                k_rot,
                self.betas_k,
                self.k_packed[layer_idx],
                self.k_rms[layer_idx],
                pos_t,
                self.cfg_k.q,
                self.cfg_k.bits_per_block,
            )
            cuda_ext.e8_pack_token(
                v_rot,
                self.betas_v,
                self.v_packed[layer_idx],
                self.v_rms[layer_idx],
                pos_t,
                self.cfg_v.q,
                self.cfg_v.bits_per_block,
            )
            return

        pos_int = int(pos_t.item())
        self.write_range(layer_idx, k, v, pos_int)

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        self.write_m_graph(layer_idx, k, v, pos_t)

    def _cuda_e8_attend_m(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor | None,
        seq_len_t: torch.Tensor | int,
        scaling: float,
    ) -> torch.Tensor:
        n_q_heads = int(q.shape[1])
        m_q = int(q.shape[2])
        if self.padded_dim in (64, 128, 256) and m_q in (1, 2, 4, 8):
            q_pad = self._pad_last_dim(q.to(dtype=torch.float32))
            q_in = q_pad[:, :, 0, :].contiguous() if m_q == 1 else q_pad.contiguous()
            max_splits, p_out, p_m, p_l, q4_lut = self._ensure_v2_scratch(n_q_heads, m_q)
            e8_fn = cuda_ext.e8_decode_attn_v3 if m_q == 1 else cuda_ext.e8_decode_attn_v2
            out = e8_fn(
                q_in,
                self.k_packed[layer_idx],
                self.k_rms[layer_idx],
                self.v_packed[layer_idx],
                self.v_rms[layer_idx],
                self.betas_k,
                seq_len_t,
                self.cfg_k.q,
                self.cfg_k.bits_per_block,
                self.cfg_v.q,
                self.cfg_v.bits_per_block,
                float(scaling),
                v_betas=self.betas_v,
                pos_tensor=pos_t if m_q > 1 else None,
                q4_lut=q4_lut,
                quats_k=self.quats_k,
                quats_v=self.quats_v,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=self.max_seq_len,
                max_splits=max_splits,
            )
            if m_q == 1:
                return out[:, :, : self.head_dim].unsqueeze(2).to(dtype=q.dtype)
            return out[:, :, :, : self.head_dim].to(dtype=q.dtype)

        gqa_ratio = n_q_heads // self.n_kv_heads
        q_g = q[:, :, 0, :].to(dtype=torch.float32).reshape(
            1, self.n_kv_heads, gqa_ratio, self.head_dim
        )
        q_pad = self._pad_last_dim(q_g)
        q_rot = _e8_rotate_forward(q_pad, self.quats_k)
        q_rot_3d = q_rot.reshape(1, n_q_heads, self.padded_dim).contiguous()
        out_3d = cuda_ext.e8_decode_attn(
            q_rot_3d,
            self.k_packed[layer_idx],
            self.k_rms[layer_idx],
            self.v_packed[layer_idx],
            self.v_rms[layer_idx],
            self.betas_k,
            seq_len_t,
            self.cfg_k.q,
            self.cfg_k.bits_per_block,
            self.cfg_v.q,
            self.cfg_v.bits_per_block,
            float(scaling),
            v_betas=self.betas_v,
        )
        out_rot = out_3d.reshape(1, self.n_kv_heads, gqa_ratio, self.padded_dim)
        out_full = _e8_rotate_inverse(out_rot, self.quats_v)[..., : self.head_dim]
        return out_full.reshape(1, n_q_heads, 1, self.head_dim).to(dtype=q.dtype)

    def attend_m_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        """Graph-safe M=1,2,4,8 compressed E8 causal attention (zero host sync on CUDA)."""
        m_q = int(q.shape[2])
        if (
            self._use_cuda_e8
            and sliding_window is None
            and softcap is None
            and m_q in (1, 2, 4, 8)
        ):
            return self._cuda_e8_attend_m(layer_idx, q, pos_t, seq_len_t, scaling)

        pos_int = int(pos_t.item())
        return self.attend_range(
            layer_idx,
            q,
            start_pos=pos_int,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def attend_m1_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        return self.attend_m_graph(
            layer_idx, q, pos_t, seq_len_t, scaling, sliding_window, softcap
        )

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        m = int(q.shape[2])
        total_len = start_pos + m
        layer = self._layers[layer_idx]
        layer.seq_len = total_len
        layer._comp_len = total_len

        if (
            self._use_cuda_e8
            and sliding_window is None
            and softcap is None
            and m in (1, 2, 4, 8)
            and self.padded_dim in (64, 128, 256)
        ):
            pos_t = (
                torch.tensor([start_pos], dtype=torch.int64, device=self.device)
                if m > 1
                else None
            )
            return self._cuda_e8_attend_m(layer_idx, q, pos_t, total_len, scaling)

        if m == 1 and sliding_window is None and softcap is None:
            out = layer.decode_attention(q[:, :, 0, :], attn_scale=scaling)
            return out.unsqueeze(2)

        k_rec, v_rec = layer.reconstruct_kv(device=q.device, dtype=q.dtype)
        return _sdpa_attend_range(
            q,
            k_rec,
            v_rec,
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def memory_stats(self) -> dict[str, int | float]:
        fp16_bytes = self.num_layers * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2
        compressed_bytes = (
            self.num_layers * self.n_kv_heads * self.seq_len * (self.bpv_k + self.bpv_v)
            + self.num_layers * self.n_kv_heads * self.seq_len * 2 * 2
        )
        if self.seq_len > 0:
            compressed_bytes += int(
                self.quats_k.numel() * self.quats_k.element_size()
                + self.quats_v.numel() * self.quats_v.element_size()
                + self.betas_k_raw.numel() * self.betas_k_raw.element_size()
            )
            if self.betas_v_raw is not self.betas_k_raw:
                compressed_bytes += int(
                    self.betas_v_raw.numel() * self.betas_v_raw.element_size()
                )
        ratio = (fp16_bytes / compressed_bytes) if compressed_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": ratio,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
        }


_R4KV_RATES: dict[str, tuple[int, int]] = {
    "r4v4": (4, 4),
    "r4v2": (4, 2),
    "r2v2": (2, 2),
}

_R4_2BIT_RMS_SCALE = 0.9957


def _fwht_last_dim_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal FWHT along the last power-of-2 dimension (pure PyTorch helper for prefill)."""
    return _fwht_last_dim(x.to(torch.float32))


def _r4_padded_dim(head_dim: int) -> int:
    padded_dim = 64
    while padded_dim < head_dim:
        padded_dim <<= 1
    if padded_dim not in (64, 128, 256, 512):
        raise ValueError(f"R4KV requires head_dim <= 512, got {head_dim}")
    return padded_dim


def _r4_fwht_padded(x: torch.Tensor, padded_dim: int) -> torch.Tensor:
    """Apply R4KV orthonormal FWHT (block-diagonal diag(H_256, H_256) when padded_dim == 512)."""
    xf = x.to(torch.float32)
    cur_d = int(xf.shape[-1])
    if cur_d < padded_dim:
        xf = F.pad(xf, (0, padded_dim - cur_d))
    elif cur_d > padded_dim:
        xf = xf[..., :padded_dim]
    if padded_dim == 512:
        lead = xf.shape[:-1]
        return _fwht_last_dim_torch(xf.reshape(*lead, 2, 256)).reshape(*lead, 512)
    return _fwht_last_dim_torch(xf)


def _r4_quantize_pack_torch(
    x: torch.Tensor,
    bits: int,
    padded_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch R4KV FWHT + group-32 INT4/INT2 quantize+pack matching mate_r4kv.cu."""
    if bits not in (2, 4):
        raise ValueError(f"R4KV supports 2 or 4 bits, got {bits}")
    rot = _r4_fwht_padded(x, padded_dim)
    lead = rot.shape[:-1]
    n_groups = padded_dim // 32
    grp = rot.reshape(*lead, n_groups, 32)
    if bits == 4:
        amax = grp.abs().amax(dim=-1)
        sc = torch.where(amax > 1e-8, amax / 7.0, torch.zeros_like(amax))
        inv = torch.where(sc > 1e-8, 1.0 / sc.clamp(min=1e-8), torch.zeros_like(sc))
        q = torch.round(grp * inv.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int32) + 8
        q_flat = q.reshape(*lead, padded_dim)
        lo = q_flat[..., 0::2]
        hi = q_flat[..., 1::2]
        packed = (lo | (hi << 4)).to(torch.uint8)
        return packed, sc.to(torch.float16)

    rms = torch.sqrt((grp * grp).mean(dim=-1) + 1e-12)
    sc = rms * _R4_2BIT_RMS_SCALE
    inv = torch.where(sc > 1e-8, 1.0 / sc.clamp(min=1e-8), torch.zeros_like(sc))
    u = grp * inv.unsqueeze(-1)
    q = torch.floor(u + 2.0).clamp(0.0, 3.0).to(torch.int32)
    q_flat = q.reshape(*lead, padded_dim)
    b0 = q_flat[..., 0::4]
    b1 = q_flat[..., 1::4]
    b2 = q_flat[..., 2::4]
    b3 = q_flat[..., 3::4]
    packed = (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).to(torch.uint8)
    return packed, sc.to(torch.float16)


def _r4_dequantize_unpack_torch(
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    head_dim: int,
    padded_dim: int,
) -> torch.Tensor:
    """Pure-PyTorch R4KV unpack + inverse FWHT matching mate_r4kv.cu."""
    lead = packed.shape[:-1]
    n_groups = padded_dim // 32
    sc = scales.to(torch.float32)
    if bits == 4:
        lo = (packed & 0x0F).to(torch.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
        vals = torch.stack((lo, hi), dim=-1).reshape(*lead, n_groups, 32)
    elif bits == 2:
        b0 = (packed & 0x03).to(torch.float32) - 1.5
        b1 = ((packed >> 2) & 0x03).to(torch.float32) - 1.5
        b2 = ((packed >> 4) & 0x03).to(torch.float32) - 1.5
        b3 = ((packed >> 6) & 0x03).to(torch.float32) - 1.5
        vals = torch.stack((b0, b1, b2, b3), dim=-1).reshape(*lead, n_groups, 32)
    else:
        raise ValueError(f"R4KV supports 2 or 4 bits, got {bits}")
    rot = (vals * sc.unsqueeze(-1)).reshape(*lead, padded_dim)
    unrot = _r4_fwht_padded(rot, padded_dim)
    return unrot[..., :head_dim]


def apply_rope_split_half(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Apply HuggingFace split-half RoPE (j, j + half) with optional partial-RoPE passthrough.

    Args:
        x: Tensor with last dim D and sequence dim matching ``positions`` (e.g. ``[..., S, D]``
            or ``[..., D]`` when ``positions`` is scalar).
        positions: Position indices broadcastable to ``x.shape[:-1]``.
        inv_freq: 1D float32 inverse frequencies of shape ``[D_rope // 2]``.
    """
    half = int(inv_freq.numel())
    rope_dim = 2 * half
    head_dim = int(x.shape[-1])
    if rope_dim == 0:
        return x
    if rope_dim > head_dim:
        raise ValueError(f"rope_dim={rope_dim} exceeds head_dim={head_dim}")
    xf = x.to(torch.float32)
    theta = inv_freq.to(device=x.device, dtype=torch.float32).reshape(-1)
    pos_f = positions.to(device=x.device, dtype=torch.float32)
    angles = pos_f.unsqueeze(-1) * theta
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    x0 = xf[..., :half]
    x1 = xf[..., half:rope_dim]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    if rope_dim < head_dim:
        out = torch.cat((y0, y1, xf[..., rope_dim:]), dim=-1)
    else:
        out = torch.cat((y0, y1), dim=-1)
    return out.to(dtype=x.dtype)


def carrier_kv_recurrence_dots(
    q_post_rope: torch.Tensor,
    carrier_bk: torch.Tensor,
    inv_freq: torch.Tensor,
    seq_len: int,
    start_pos: int = 0,
    stride: int = 1,
    renorm_every: int = 64,
    include_nope: bool = False,
) -> torch.Tensor:
    """Exact zero-memory CarrierKV complex recurrence for ``q^T RoPE(t, b_K)``.

    Advances ``(cos(t * theta_j), sin(t * theta_j))`` strictly via complex
    multiplication by ``(cos(stride * theta_j), sin(stride * theta_j))`` with
    periodic ``rsqrt`` renormalization every ``renorm_every`` steps.

    Non-RoPE dimensions (``j >= 2 * len(inv_freq)``) contribute a constant
    offset ``q_nope^T b_{K,nope}`` across all ``t`` that cancels identically in
    softmax; set ``include_nope=True`` only when comparing raw unshifted dots.

    Args:
        q_post_rope: Post-RoPE query of shape ``[..., H_q, D]``.
        carrier_bk: Pre-RoPE mean key ``b_K`` of shape ``[H_kv, D]``.
        inv_freq: RoPE inverse frequencies of shape ``[D_rope // 2]``.
        seq_len: Exclusive upper position bound.
        start_pos: Starting token position ``t_0``.
        stride: Step size in token positions between recurrence iterations.
        renorm_every: Renormalize ``(cos, sin)`` with ``rsqrt`` every N steps
            (0 disables renormalization).
        include_nope: If True, add the constant ``q_nope^T b_{K,nope}`` term.

    Returns:
        Float32 tensor of shape ``[..., H_q, n_steps]``.
    """
    if stride <= 0:
        raise ValueError(f"stride must be >= 1, got {stride}")
    qf = q_post_rope.to(torch.float32)
    bf = carrier_bk.to(device=qf.device, dtype=torch.float32)
    theta = inv_freq.to(device=qf.device, dtype=torch.float32).reshape(-1)
    half = int(theta.numel())
    rope_dim = 2 * half
    h_q = int(qf.shape[-2])
    h_kv = int(bf.shape[0])
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if h_q != h_kv:
        bf = bf.repeat_interleave(h_q // h_kv, dim=0)

    n_steps = max(0, (int(seq_len) - int(start_pos) + int(stride) - 1) // int(stride))
    if n_steps == 0:
        return torch.empty((*qf.shape[:-1], 0), dtype=torch.float32, device=qf.device)

    q0 = qf[..., :half]
    q1 = qf[..., half:rope_dim]
    b0 = bf[:, :half]
    b1 = bf[:, half:rope_dim]
    # Split-half RoPE(t, b) = (b0*cos - b1*sin, b1*cos + b0*sin):
    # q^T RoPE(t, b) = sum_j [ (q0*b0 + q1*b1)*cos + (q1*b0 - q0*b1)*sin ]
    c_coeff = q0 * b0 + q1 * b1
    s_coeff = q1 * b0 - q0 * b1

    with torch.no_grad():
        cos_cur = torch.cos(float(start_pos) * theta)
        sin_cur = torch.sin(float(start_pos) * theta)
        cos_step = torch.cos(float(stride) * theta)
        sin_step = torch.sin(float(stride) * theta)
        cos_table = torch.empty((n_steps, half), dtype=torch.float32, device=qf.device)
        sin_table = torch.empty((n_steps, half), dtype=torch.float32, device=qf.device)
        for step in range(n_steps):
            cos_table[step] = cos_cur
            sin_table[step] = sin_cur
            nc = cos_cur * cos_step - sin_cur * sin_step
            ns = sin_cur * cos_step + cos_cur * sin_step
            if renorm_every > 0 and ((step + 1) % renorm_every == 0):
                inv_r = torch.rsqrt(nc * nc + ns * ns)
                nc = nc * inv_r
                ns = ns * inv_r
            cos_cur = nc
            sin_cur = ns

    dots = torch.matmul(c_coeff, cos_table.transpose(0, 1)) + torch.matmul(
        s_coeff, sin_table.transpose(0, 1)
    )
    if include_nope and rope_dim < int(qf.shape[-1]):
        nope_dot = (qf[..., rope_dim:] * bf[:, rope_dim:]).sum(dim=-1, keepdim=True)
        dots = dots + nope_dot
    return dots


def dual_residual_quantize_q(
    q_rot: torch.Tensor,
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """BitDecoding Dual-Residual Query Quantization: ``q = q_hi * sc_hi + q_lo * sc_lo``.

    Quantizes each ``block_size``-element slice into two INT8 vectors (coarse
    ``q_hi`` plus residual ``q_lo``) matching ``r4_quantize_q16_dual`` in
    ``mate_r4kv.cu``.
    """
    dim = int(q_rot.shape[-1])
    if dim % block_size != 0:
        raise ValueError(f"last dim {dim} must be divisible by block_size={block_size}")
    qf = q_rot.to(torch.float32)
    lead = qf.shape[:-1]
    n_blk = dim // block_size
    blk = qf.reshape(*lead, n_blk, block_size)

    amax_hi = blk.abs().amax(dim=-1, keepdim=True)
    sc_hi = torch.where(amax_hi > 1e-8, amax_hi / 127.0, torch.zeros_like(amax_hi))
    inv_hi = torch.where(sc_hi > 1e-8, 1.0 / sc_hi.clamp(min=1e-8), torch.zeros_like(sc_hi))
    q_hi = torch.round(blk * inv_hi).clamp(-127.0, 127.0).to(torch.int8)

    rem = blk - q_hi.to(torch.float32) * sc_hi
    amax_lo = rem.abs().amax(dim=-1, keepdim=True)
    sc_lo = torch.where(amax_lo > 1e-10, amax_lo / 127.0, torch.zeros_like(amax_lo))
    inv_lo = torch.where(sc_lo > 1e-10, 1.0 / sc_lo.clamp(min=1e-10), torch.zeros_like(sc_lo))
    q_lo = torch.round(rem * inv_lo).clamp(-127.0, 127.0).to(torch.int8)

    return (
        q_hi.reshape(*lead, dim),
        sc_hi.squeeze(-1),
        q_lo.reshape(*lead, dim),
        sc_lo.squeeze(-1),
    )


def dual_residual_dequantize_q(
    q_hi: torch.Tensor,
    sc_hi: torch.Tensor,
    q_lo: torch.Tensor,
    sc_lo: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """Reconstruct FP32 query from ``dual_residual_quantize_q`` outputs."""
    lead = q_hi.shape[:-1]
    dim = int(q_hi.shape[-1])
    n_blk = dim // block_size
    hi = q_hi.to(torch.float32).reshape(*lead, n_blk, block_size) * sc_hi.unsqueeze(-1)
    lo = q_lo.to(torch.float32).reshape(*lead, n_blk, block_size) * sc_lo.unsqueeze(-1)
    return (hi + lo).reshape(*lead, dim)


def _apply_carrier_strip_cpu(
    k: torch.Tensor,
    positions: torch.Tensor,
    carrier_bk: torch.Tensor,
    rope_inv_freq: torch.Tensor | None,
    k_is_pre_rope: bool,
    cos_cache: torch.Tensor | None = None,
    sin_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU reference for Carrier-R4KV pre-RoPE or post-RoPE carrier subtraction.

    Expects ``k`` of shape ``[B, H_kv, S, D]`` and ``positions`` of shape ``[S]``
    (or ``[B, S]``).
    """
    kf = k.to(torch.float32)
    bk = carrier_bk.to(device=kf.device, dtype=torch.float32)
    if k_is_pre_rope:
        # Subtract b_K BEFORE RoPE, then rotate residual r_t = k_t - b_K.
        r = kf - bk.unsqueeze(0).unsqueeze(2)
        if cos_cache is not None and sin_cache is not None and cos_cache.numel() > 0:
            half = int(cos_cache.shape[-1])
            rope_dim = 2 * half
            pos_idx = positions.to(device=cos_cache.device, dtype=torch.long)
            c = cos_cache.index_select(0, pos_idx.reshape(-1)).reshape(*pos_idx.shape, half).to(torch.float32)
            s = sin_cache.index_select(0, pos_idx.reshape(-1)).reshape(*pos_idx.shape, half).to(torch.float32)
            while c.ndim < r.ndim:
                c = c.unsqueeze(1)
                s = s.unsqueeze(1)
            r0 = r[..., :half]
            r1 = r[..., half:rope_dim]
            y0 = r0 * c - r1 * s
            y1 = r1 * c + r0 * s
            if rope_dim < int(r.shape[-1]):
                return torch.cat((y0, y1, r[..., rope_dim:]), dim=-1)
            return torch.cat((y0, y1), dim=-1)
        if rope_inv_freq is not None and rope_inv_freq.numel() > 0:
            pos_b = positions.unsqueeze(0).unsqueeze(0) if positions.ndim == 1 else positions.unsqueeze(1)
            return apply_rope_split_half(r, pos_b, rope_inv_freq)
        return r

    # Post-RoPE key: subtract RoPE(t, b_K) = RoPE(t, k_t) - RoPE(t, b_K) = RoPE(t, k_t - b_K).
    if rope_inv_freq is not None and rope_inv_freq.numel() > 0:
        b_exp = bk.unsqueeze(0).unsqueeze(2).expand_as(kf)
        pos_b = positions.unsqueeze(0).unsqueeze(0) if positions.ndim == 1 else positions.unsqueeze(1)
        b_rope = apply_rope_split_half(b_exp, pos_b, rope_inv_freq)
        return kf - b_rope
    return kf - bk.unsqueeze(0).unsqueeze(2)


def _cpu_r4kv_decode_attn(
    q: torch.Tensor,
    k_rec: torch.Tensor,
    v_rec: torch.Tensor,
    seq_lens: list[int],
    scaling: float,
    padded_dim: int,
    q_is_rotated: bool = False,
    carrier_bk: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    dual_res_q: bool = False,
) -> torch.Tensor:
    """Exact CPU reference for R4KV decode attention with optional CarrierKV and Dual-Res Q.

    Args:
        q: ``[B, H_q, D]`` (or ``[B, H_q, padded_dim]`` if ``q_is_rotated=True``).
        k_rec: ``[B, H_kv, S_max, D]`` reconstructed R4KV keys (stripped if CarrierKV active).
        v_rec: ``[B, H_kv, S_max, D]`` reconstructed R4KV values.
        seq_lens: Per-batch active sequence lengths.
    """
    bsz, h_q = int(q.shape[0]), int(q.shape[1])
    h_kv = int(k_rec.shape[1])
    head_dim = int(k_rec.shape[-1])
    gqa = h_q // h_kv

    qf = q.to(torch.float32)
    if q_is_rotated:
        q_rot_full = qf
        q_unrot = _r4_fwht_padded(qf, padded_dim)[..., :head_dim]
    else:
        q_unrot = qf[..., :head_dim]
        q_rot_full = _r4_fwht_padded(q_unrot, padded_dim)

    if dual_res_q:
        q_hi, sc_hi, q_lo, sc_lo = dual_residual_quantize_q(q_rot_full, block_size=16)
        q_eff_rot = dual_residual_dequantize_q(q_hi, sc_hi, q_lo, sc_lo, block_size=16)
        q_eff = _r4_fwht_padded(q_eff_rot, padded_dim)[..., :head_dim]
    else:
        q_eff = q_unrot

    out = torch.zeros((bsz, h_q, head_dim), dtype=torch.float32, device=q.device)
    for b in range(bsz):
        s_len = int(seq_lens[b])
        if s_len <= 0:
            continue
        kb = k_rec[b, :, :s_len, :].to(torch.float32)
        vb = v_rec[b, :, :s_len, :].to(torch.float32)
        if gqa > 1:
            kb = kb.repeat_interleave(gqa, dim=0)
            vb = vb.repeat_interleave(gqa, dim=0)
        # [H_q, S_b]
        dots = torch.einsum("hd,hsd->hs", q_eff[b], kb)
        if carrier_bk is not None and rope_inv_freq is not None and rope_inv_freq.numel() > 0:
            dots = dots + carrier_kv_recurrence_dots(
                q_unrot[b], carrier_bk, rope_inv_freq, seq_len=s_len, start_pos=0, stride=1
            )
        scores = dots * float(scaling)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32)
        out[b] = torch.einsum("hs,hsd->hd", weights, vb)
    return out


class StaticR4KVCache:
    """Pre-allocated CUDA-Graph-safe FWHT-rotated group-32 INT4/INT2 KV cache (R4KV).

    Supports optional Carrier-R4KV pre-RoPE carrier stripping with zero-memory
    complex recurrence, BitDecoding Dual-Residual Query quantization, and
    Flide ForkAttention multi-token tree verification.

    Rates:
      - ``r4v4`` (4b K / 4b V, 4.5 bpc, 3.56x compression vs FP16)
      - ``r4v2`` (4b K / 2b V, 3.5 bpc, 4.57x compression vs FP16)
      - ``r2v2`` (2b K / 2b V, 2.5 bpc, 6.40x compression vs FP16)
    """

    supports_paged: bool = False

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rate: str = "r4v4",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        carrier_enabled: bool = False,
        dual_res_q: bool = False,
        rope_inv_freq: torch.Tensor | None = None,
        layer_softcaps: Sequence[float | None] | None = None,
    ) -> None:
        if rate not in _R4KV_RATES:
            raise ValueError(f"unknown r4kv rate {rate!r}; choose from {sorted(_R4KV_RATES)}")
        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.rate = rate
        self.k_bits, self.v_bits = _R4KV_RATES[rate]
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        self.padded_dim = _r4_padded_dim(self.head_dim)
        self.n_groups = self.padded_dim // 32
        self.k_bpt = (self.padded_dim * self.k_bits) // 8
        self.v_bpt = (self.padded_dim * self.v_bits) // 8

        self.k_packed: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.k_bpt),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.k_scales: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.n_groups),
                dtype=torch.float16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_packed: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.v_bpt),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_scales: list[torch.Tensor] = [
            torch.zeros(
                (1, self.n_kv_heads, self.max_seq_len, self.n_groups),
                dtype=torch.float16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.carrier_enabled = bool(carrier_enabled)
        self.dual_res_q = bool(dual_res_q)
        if layer_softcaps is not None:
            if len(layer_softcaps) != self.num_layers:
                raise ValueError(
                    f"layer_softcaps length {len(layer_softcaps)} != num_layers {self.num_layers}"
                )
            self._layer_allow_key_centering: list[bool] = [
                should_allow_key_centering(sc) for sc in layer_softcaps
            ]
        else:
            self._layer_allow_key_centering = [True] * self.num_layers
        self.rope_inv_freq: torch.Tensor | None = (
            rope_inv_freq.to(device=self.device, dtype=torch.float32).contiguous()
            if rope_inv_freq is not None
            else None
        )
        # Pre-allocate static [H_kv, head_dim] float32 carrier buffers (1 KB/layer at H_kv=2, D=128)
        # so CUDA Graphs see fixed addresses after extract_carrier() copies in-place.
        self.carrier_bk: list[torch.Tensor] = (
            [
                torch.zeros((self.n_kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
                for _ in range(self.num_layers)
            ]
            if self.carrier_enabled
            else []
        )
        self._carrier_valid: list[bool] = [False] * self.num_layers

        self._use_cuda = bool(self.device.type == "cuda" and cuda_ext.is_available())
        self.supports_cuda_graph = self._use_cuda
        self._scratch_by_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._o_i8_scratch: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._prefill_fast_kv: tuple[int, int, torch.Tensor, torch.Tensor] | None = None
        self._compact_cuda_key: Any = None
        self._compact_cuda_meta: tuple[Any, ...] | None = None
        self._compact_host_ring: torch.Tensor | None = None
        self._compact_host_cursor: int = 0
        self._compact_dev_path: torch.Tensor | None = None

    def set_rope_inv_freq(self, inv_freq: torch.Tensor) -> None:
        self.rope_inv_freq = inv_freq.to(device=self.device, dtype=torch.float32).contiguous()

    def extract_carrier(
        self,
        layer_idx: int,
        k_pre_rope: torch.Tensor,
        attn_softcap: float | None = None,
    ) -> torch.Tensor | None:
        """Extract static pre-RoPE mean key ``b_K`` [H_kv, D] from prefill keys in-place.

        Automatically disables carrier key-centering when ``attn_softcap`` is active
        (either on the layer or passed explicitly), because ``cap * tanh(s / cap)`` is
        not shift-invariant.
        """
        if not self._layer_allow_key_centering[layer_idx] or not should_allow_key_centering(attn_softcap):
            self._carrier_valid[layer_idx] = False
            return None
        if not self.carrier_bk:
            self.carrier_bk = [
                torch.zeros((self.n_kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
                for _ in range(self.num_layers)
            ]
            self.carrier_enabled = True
        kf = k_pre_rope.to(device=self.device, dtype=torch.float32)
        if kf.ndim == 4:
            # [B, H_kv, S, D] -> [H_kv, D]
            mean_k = kf.mean(dim=(0, 2))
        elif kf.ndim == 3:
            # [H_kv, S, D] -> [H_kv, D]
            mean_k = kf.mean(dim=1)
        else:
            raise ValueError(f"k_pre_rope must be 3D or 4D, got shape {tuple(kf.shape)}")
        self.carrier_bk[layer_idx].copy_(mean_k[..., : self.head_dim])
        self._carrier_valid[layer_idx] = True
        return self.carrier_bk[layer_idx]

    def _active_carrier(
        self,
        layer_idx: int,
        attn_softcap: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self._layer_allow_key_centering[layer_idx] or not should_allow_key_centering(attn_softcap):
            return None, None
        if self.carrier_enabled and self._carrier_valid[layer_idx] and self.carrier_bk:
            return self.carrier_bk[layer_idx], self.rope_inv_freq
        return None, None

    def reset(self) -> None:
        self.seq_len = 0
        self._prefill_fast_kv = None
        for idx in range(self.num_layers):
            self._carrier_valid[idx] = False

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(new_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def _try_compact_range_cuda(
        self, s0: int, path_indices: list[int] | tuple[int, ...]
    ) -> bool:
        n_keep = len(path_indices)
        if (
            self.device.type != "cuda"
            or n_keep <= 0
            or n_keep > 16
            or self.num_layers <= 0
            or self.n_kv_heads <= 0
            or self.max_seq_len <= 0
            or not cuda_ext.is_available()
        ):
            return False
        compact_fn = getattr(cuda_ext.get_cuda_ext(), "mate_cuda_r4kv_compact_batched", None)
        if compact_fn is None:
            return False
        if (
            len(self.k_packed) != self.num_layers
            or len(self.v_packed) != self.num_layers
            or len(self.k_scales) != self.num_layers
            or len(self.v_scales) != self.num_layers
        ):
            return False

        key = (
            tuple(t.data_ptr() for t in self.k_packed),
            tuple(t.data_ptr() for t in self.v_packed),
            tuple(t.data_ptr() for t in self.k_scales),
            tuple(t.data_ptr() for t in self.v_scales),
        )
        meta = self._compact_cuda_meta
        if key != self._compact_cuda_key or meta is None:
            kp0 = self.k_packed[0]
            vp0 = self.v_packed[0]
            ks0 = self.k_scales[0]
            vs0 = self.v_scales[0]
            kp_eb = int(kp0.element_size())
            vp_eb = int(vp0.element_size())
            ks_eb = int(ks0.element_size())
            vs_eb = int(vs0.element_size())
            if (
                kp0.ndim != 4
                or vp0.ndim != 4
                or ks0.ndim != 4
                or vs0.ndim != 4
                or kp_eb != vp_eb
                or kp_eb not in (1, 2, 4)
                or ks_eb != vs_eb
                or ks_eb not in (2, 4)
                or int(ks0.shape[3]) != int(vs0.shape[3])
            ):
                self._compact_cuda_key = None
                self._compact_cuda_meta = None
                return False
            kp_stride = int(kp0.shape[3])
            vp_stride = int(vp0.shape[3])
            ks_stride = int(ks0.shape[3])
            exp_kp = (1, self.n_kv_heads, self.max_seq_len, kp_stride)
            exp_vp = (1, self.n_kv_heads, self.max_seq_len, vp_stride)
            exp_ks = (1, self.n_kv_heads, self.max_seq_len, ks_stride)
            for idx in range(self.num_layers):
                kp = self.k_packed[idx]
                vp = self.v_packed[idx]
                ks = self.k_scales[idx]
                vs = self.v_scales[idx]
                if (
                    kp.device != self.device
                    or vp.device != self.device
                    or ks.device != self.device
                    or vs.device != self.device
                    or not (
                        kp.is_contiguous()
                        and vp.is_contiguous()
                        and ks.is_contiguous()
                        and vs.is_contiguous()
                    )
                    or tuple(kp.shape) != exp_kp
                    or tuple(vp.shape) != exp_vp
                    or tuple(ks.shape) != exp_ks
                    or tuple(vs.shape) != exp_ks
                    or int(kp.element_size()) != kp_eb
                    or int(vp.element_size()) != kp_eb
                    or int(ks.element_size()) != ks_eb
                    or int(vs.element_size()) != ks_eb
                ):
                    self._compact_cuda_key = None
                    self._compact_cuda_meta = None
                    return False

            kp_ptrs = torch.tensor(key[0], dtype=torch.int64, device=self.device)
            vp_ptrs = torch.tensor(key[1], dtype=torch.int64, device=self.device)
            ks_ptrs = torch.tensor(key[2], dtype=torch.int64, device=self.device)
            vs_ptrs = torch.tensor(key[3], dtype=torch.int64, device=self.device)
            meta = (
                kp_ptrs,
                vp_ptrs,
                ks_ptrs,
                vs_ptrs,
                kp_stride,
                vp_stride,
                ks_stride,
                kp_eb,
                ks_eb,
            )
            self._compact_cuda_key = key
            self._compact_cuda_meta = meta

        if self._compact_host_ring is None:
            self._compact_host_ring = torch.empty(
                (8, 16), dtype=torch.int32, pin_memory=torch.cuda.is_available()
            )
            self._compact_host_cursor = 0
        if self._compact_dev_path is None or self._compact_dev_path.device != self.device:
            self._compact_dev_path = torch.empty((16,), dtype=torch.int32, device=self.device)

        slot = self._compact_host_cursor
        self._compact_host_cursor = (slot + 1) & 7
        host_row = self._compact_host_ring[slot]
        for j in range(n_keep):
            host_row[j] = int(path_indices[j])
        dev_path = self._compact_dev_path[:n_keep]
        dev_path.copy_(host_row[:n_keep], non_blocking=True)

        kp_ptrs, vp_ptrs, ks_ptrs, vs_ptrs, kp_stride, vp_stride, ks_stride, kp_eb, ks_eb = meta
        compact_fn(
            kp_ptrs,
            vp_ptrs,
            ks_ptrs,
            vs_ptrs,
            dev_path,
            s0,
            self.max_seq_len,
            self.n_kv_heads,
            kp_stride,
            ks_stride,
            kp_eb,
            ks_eb,
            vp_stride,
        )
        return True

    def compact_range(self, start_pos: int, path_indices: list[int] | tuple[int, ...]) -> None:
        """Compact accepted topological tree KV slots into contiguous [start_pos : start_pos + L]."""
        s0 = int(start_pos)
        n_keep = len(path_indices)
        if n_keep > 0 and list(path_indices) != list(range(n_keep)):
            if not self._try_compact_range_cuda(s0, path_indices):
                moves = [
                    ((s0 + dst_i) % self.max_seq_len, (s0 + int(src_i)) % self.max_seq_len)
                    for dst_i, src_i in enumerate(path_indices)
                    if dst_i != int(src_i)
                ]
                if len(moves) == 1:
                    d_slot, s_slot = moves[0]
                    for idx in range(self.num_layers):
                        self.k_packed[idx][:, :, d_slot, :].copy_(self.k_packed[idx][:, :, s_slot, :])
                        self.v_packed[idx][:, :, d_slot, :].copy_(self.v_packed[idx][:, :, s_slot, :])
                        self.k_scales[idx][:, :, d_slot, :].copy_(self.k_scales[idx][:, :, s_slot, :])
                        self.v_scales[idx][:, :, d_slot, :].copy_(self.v_scales[idx][:, :, s_slot, :])
                elif moves:
                    dst_t = torch.tensor([m[0] for m in moves], dtype=torch.long, device=self.device)
                    src_t = torch.tensor([m[1] for m in moves], dtype=torch.long, device=self.device)
                    for idx in range(self.num_layers):
                        kp = self.k_packed[idx]
                        vp = self.v_packed[idx]
                        ks = self.k_scales[idx]
                        vs = self.v_scales[idx]
                        kp.index_copy_(2, dst_t, kp.index_select(2, src_t))
                        vp.index_copy_(2, dst_t, vp.index_select(2, src_t))
                        ks.index_copy_(2, dst_t, ks.index_select(2, src_t))
                        vs.index_copy_(2, dst_t, vs.index_select(2, src_t))
        self.crop(min(s0 + n_keep, self.max_seq_len))

    def can_use_fused_qk_rope_r4(self) -> bool:
        return self._use_cuda and self.padded_dim in (64, 128, 256, 512)

    def _ensure_scratch(self, n_q_heads: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.max_seq_len < 512:
            max_splits = 1
        else:
            sm_count = getattr(self, "_sm_count", None)
            if sm_count is None:
                if self.device.type == "cuda":
                    props = torch.cuda.get_device_properties(self.device)
                    sm_count = int(getattr(props, "multi_processor_count", 58))
                else:
                    sm_count = 58
                self._sm_count = sm_count
            if self.max_seq_len <= 4352:
                max_splits = max(1, min(384, (sm_count * 2) // max(1, self.n_kv_heads)))
            else:
                max_splits = max(1, min(384, (sm_count * 4) // max(1, self.n_kv_heads)))
        entry = self._scratch_by_q.get(n_q_heads)
        if entry is None:
            p_out = torch.empty((1, n_q_heads, max_splits, self.padded_dim), dtype=torch.float16, device=self.device)
            p_m = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            p_l = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            entry = (p_out, p_m, p_l)
            self._scratch_by_q[n_q_heads] = entry
        return max_splits, entry[0], entry[1], entry[2]

    def _ensure_multiq_scratch(
        self, n_q_heads: int, m_tok: int
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.max_seq_len < 512:
            return 1, None, None, None
        sm_count = getattr(self, "_sm_count", None)
        if sm_count is None:
            if self.device.type == "cuda":
                props = torch.cuda.get_device_properties(self.device)
                sm_count = int(getattr(props, "multi_processor_count", 58))
            else:
                sm_count = 58
            self._sm_count = sm_count
        target_ctas = (sm_count * 4) if self.max_seq_len >= 8192 else (sm_count * 2)
        max_splits = max(1, min(384, target_ctas // max(1, int(n_q_heads))))
        if max_splits <= 1:
            return 1, None, None, None
        key = (int(n_q_heads), int(m_tok))
        entry = self._scratch_by_q.get(key)
        if entry is None:
            p_out = torch.empty(
                (1, int(n_q_heads), int(m_tok), max_splits, self.padded_dim),
                dtype=torch.float16,
                device=self.device,
            )
            p_m = torch.empty(
                (1, int(n_q_heads), int(m_tok), max_splits),
                dtype=torch.float32,
                device=self.device,
            )
            p_l = torch.empty(
                (1, int(n_q_heads), int(m_tok), max_splits),
                dtype=torch.float32,
                device=self.device,
            )
            entry = (p_out, p_m, p_l)
            self._scratch_by_q[key] = entry
        return max_splits, entry[0], entry[1], entry[2]

    def _ensure_o_i8_scratch(
        self, n_q_heads: int, sub_d: int, m_tok: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_i = int(m_tok)
        key = (int(n_q_heads), int(sub_d)) if m_i == 1 else (int(n_q_heads), int(sub_d), m_i)
        entry = self._o_i8_scratch.get(key)
        if entry is None:
            total_d = int(n_q_heads) * self.padded_dim
            n_groups = total_d // int(sub_d)
            o_i8 = torch.empty((1, m_i, total_d), dtype=torch.int8, device=self.device)
            o_sc = torch.empty((1, m_i, n_groups), dtype=torch.float32, device=self.device)
            entry = (o_i8, o_sc)
            self._o_i8_scratch[key] = entry
        return entry

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
        *,
        k_is_pre_rope: bool = False,
        cos_cache: torch.Tensor | None = None,
        sin_cache: torch.Tensor | None = None,
    ) -> None:
        m = int(k.shape[2])
        end_pos = start_pos + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        if self._use_cuda:
            _ops_kv.r4_pack_range(
                k, v,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                start_pos, self.k_bits, self.v_bits,
                carrier_bk=bk_opt,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                rope_inv_freq=inv_freq_opt,
                k_is_pre_rope=k_is_pre_rope,
            )
            if start_pos == 0 and not k_is_pre_rope:
                self._prefill_fast_kv = (layer_idx, m, k, v)
            else:
                self._prefill_fast_kv = None
            return

        k_to_pack = k.to(device=self.device, dtype=torch.float32)
        v_to_pack = v.to(device=self.device, dtype=torch.float32)
        if bk_opt is not None:
            positions = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long)
            k_to_pack = _apply_carrier_strip_cpu(
                k_to_pack, positions, bk_opt, inv_freq_opt, k_is_pre_rope, cos_cache, sin_cache
            )
        elif k_is_pre_rope and self.rope_inv_freq is not None:
            positions = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long)
            k_to_pack = apply_rope_split_half(
                k_to_pack, positions.unsqueeze(0).unsqueeze(0), self.rope_inv_freq
            )

        kp, ks = _r4_quantize_pack_torch(k_to_pack, self.k_bits, self.padded_dim)
        vp, vs = _r4_quantize_pack_torch(v_to_pack, self.v_bits, self.padded_dim)
        self.k_packed[layer_idx][:, :, start_pos:end_pos, :] = kp
        self.k_scales[layer_idx][:, :, start_pos:end_pos, :] = ks
        self.v_packed[layer_idx][:, :, start_pos:end_pos, :] = vp
        self.v_scales[layer_idx][:, :, start_pos:end_pos, :] = vs
        if start_pos == 0 and not k_is_pre_rope and bk_opt is None:
            self._prefill_fast_kv = (layer_idx, m, k, v)
        else:
            self._prefill_fast_kv = None

    def write_range_sliding(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> None:
        """Pack the latest <= max_seq_len tokens from [1, H_kv, m, D] into ring-buffer slots."""
        m = int(k.shape[2])
        if m == 0:
            return
        cap = self.max_seq_len
        take = min(m, cap)
        eff_start = start_pos + (m - take)
        k_tail = k[:, :, m - take :, :]
        v_tail = v[:, :, m - take :, :]
        pos0 = eff_start % cap
        first = min(take, cap - pos0)
        self.write_range(layer_idx, k_tail[:, :, :first, :].contiguous(), v_tail[:, :, :first, :].contiguous(), pos0)
        if first < take:
            self.write_range(layer_idx, k_tail[:, :, first:, :].contiguous(), v_tail[:, :, first:, :].contiguous(), 0)
        self._prefill_fast_kv = None

    def _unpack_packed(self, p: torch.Tensor, sc_h: torch.Tensor, bits: int) -> torch.Tensor:
        return _r4_dequantize_unpack_torch(p, sc_h, bits, self.head_dim, self.padded_dim)

    def _unpack_prefix(self, packed: torch.Tensor, scales: torch.Tensor, length: int, bits: int) -> torch.Tensor:
        return self._unpack_packed(packed[:, :, :length, :], scales[:, :, :length, :], bits)

    def unpack_slots(self, layer_idx: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kp = self.k_packed[layer_idx].index_select(2, slot_indices)
        ks = self.k_scales[layer_idx].index_select(2, slot_indices)
        vp = self.v_packed[layer_idx].index_select(2, slot_indices)
        vs = self.v_scales[layer_idx].index_select(2, slot_indices)
        return self._unpack_packed(kp, ks, self.k_bits), self._unpack_packed(vp, vs, self.v_bits)

    def _restore_carrier_keys(
        self,
        layer_idx: int,
        k_rec: torch.Tensor,
        start_pos: int = 0,
        attn_softcap: float | None = None,
    ) -> torch.Tensor:
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx, attn_softcap=attn_softcap)
        if bk_opt is None:
            return k_rec
        length = int(k_rec.shape[2])
        bk = bk_opt.to(device=k_rec.device, dtype=torch.float32).unsqueeze(0).unsqueeze(2).expand_as(k_rec)
        if inv_freq_opt is not None and inv_freq_opt.numel() > 0:
            positions = torch.arange(start_pos, start_pos + length, device=k_rec.device, dtype=torch.long)
            bk = apply_rope_split_half(bk, positions.unsqueeze(0).unsqueeze(0), inv_freq_opt)
        return (k_rec.to(torch.float32) + bk).to(dtype=k_rec.dtype)

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        del sliding_window
        m = int(q.shape[2])
        end_pos = start_pos + m
        if self._prefill_fast_kv is not None and self._prefill_fast_kv[0] == layer_idx and start_pos == 0:
            _, _, k_full, v_full = self._prefill_fast_kv
            self._prefill_fast_kv = None
        elif self.device.type == "cuda" and cuda_ext.is_available():
            k_full, v_full = _ops_kv.r4_unpack_range(
                self.k_packed[layer_idx],
                self.k_scales[layer_idx],
                self.v_packed[layer_idx],
                self.v_scales[layer_idx],
                0,
                end_pos,
                self.k_bits,
                self.v_bits,
                out_dtype=q.dtype,
            )
            if self.head_dim != self.padded_dim:
                k_full = k_full[..., : self.head_dim]
                v_full = v_full[..., : self.head_dim]
            k_full = self._restore_carrier_keys(layer_idx, k_full, start_pos=0, attn_softcap=softcap)
        else:
            k_full = self._unpack_prefix(self.k_packed[layer_idx], self.k_scales[layer_idx], end_pos, self.k_bits).to(q.dtype)
            k_full = self._restore_carrier_keys(layer_idx, k_full, start_pos=0, attn_softcap=softcap)
            v_full = self._unpack_prefix(self.v_packed[layer_idx], self.v_scales[layer_idx], end_pos, self.v_bits).to(q.dtype)
        use_gqa = q.shape[1] != k_full.shape[1]
        if start_pos == 0:
            return F.scaled_dot_product_attention(
                q, k_full, v_full, is_causal=True, scale=scaling, enable_gqa=use_gqa
            )
        q_pos = torch.arange(start_pos, end_pos, device=q.device).view(m, 1)
        k_pos = torch.arange(end_pos, device=q.device).view(1, end_pos)
        mask = (k_pos <= q_pos).view(1, 1, m, end_pos)
        return F.scaled_dot_product_attention(
            q, k_full, v_full, attn_mask=mask, is_causal=False, scale=scaling, enable_gqa=use_gqa
        )

    def fused_qk_norm_rope_pack_and_attend(
        self,
        layer_idx: int,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        q_norm_params: tuple[torch.Tensor, float, float] | None,
        k_norm_params: tuple[torch.Tensor, float, float] | None,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        keep_f32: bool = False,
        o_signs: torch.Tensor | None = None,
        o_quant_i8: bool = False,
        o_subspace_dim: int | None = None,
        v_norm_eps: float = 0.0,
        attn_gate: torch.Tensor | None = None,
        dual_res_q: bool | None = None,
        skip_o_fwht: bool = False,
        seq_len_hint: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b_sz = int(q_raw.shape[0])
        n_q_heads = int(q_raw.shape[2])
        eff_seq_hint = self.max_seq_len if seq_len_hint is None else int(seq_len_hint)
        q_nw = q_norm_params[0] if q_norm_params is not None else None
        k_nw = k_norm_params[0] if k_norm_params is not None else None
        norm_eps = q_norm_params[1] if q_norm_params is not None else (k_norm_params[1] if k_norm_params is not None else 1e-6)
        weight_offset = q_norm_params[2] if q_norm_params is not None else (k_norm_params[2] if k_norm_params is not None else 0.0)
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        use_dual_res = self.dual_res_q if dual_res_q is None else bool(dual_res_q)
        eff_skip_o_fwht = bool(skip_o_fwht) and (attn_gate is None)

        q_rot_4d = _ops_kv.qk_norm_rope_r4_pack(
            q_raw.contiguous(), k_raw.contiguous(), v_raw.contiguous(),
            q_nw, k_nw, cos_cache, sin_cache, pos_t,
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            self.k_bits, self.v_bits, norm_eps=norm_eps, weight_offset=weight_offset,
            rotate_q=True, v_norm_eps=float(v_norm_eps),
            carrier_bk=bk_opt,
        )
        max_splits, p_out, p_m, p_l = self._ensure_scratch(n_q_heads)
        q_for_attn = q_rot_4d[:, :, 0, :].contiguous()
        if o_quant_i8 and (o_signs is not None or eff_skip_o_fwht):
            sub_d = self.padded_dim if o_subspace_dim is None else int(o_subspace_dim)
            if b_sz == 1:
                o_i8, o_sc = self._ensure_o_i8_scratch(n_q_heads, sub_d)
            else:
                total_d = n_q_heads * self.padded_dim
                n_groups = total_d // sub_d
                o_i8 = torch.empty((b_sz, 1, total_d), dtype=torch.int8, device=self.device)
                o_sc = torch.empty((b_sz, 1, n_groups), dtype=torch.float32, device=self.device)
            _ops_kv.r4kv_decode_attn(
                q_for_attn,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                seq_len_t, self.k_bits, self.v_bits, float(scaling),
                q_is_rotated=True,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=eff_seq_hint, max_splits=max_splits,
                o_signs=o_signs, out_i8=o_i8, out_sc=o_sc,
                attn_gate=attn_gate,
                skip_o_fwht=eff_skip_o_fwht,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=use_dual_res,
            )
            return o_i8, o_sc
        if o_signs is not None:
            out = _ops_kv.r4kv_decode_attn(
                q_for_attn,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                seq_len_t, self.k_bits, self.v_bits, float(scaling),
                q_is_rotated=True,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=eff_seq_hint, max_splits=max_splits,
                o_signs=o_signs,
                attn_gate=attn_gate,
                skip_o_fwht=eff_skip_o_fwht,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=use_dual_res,
            )
            return out.view(b_sz, 1, n_q_heads * self.padded_dim)
        out = _ops_kv.r4kv_decode_attn(
            q_for_attn,
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            seq_len_t, self.k_bits, self.v_bits, float(scaling),
            q_is_rotated=True,
            partial_out=p_out, partial_m=p_m, partial_l=p_l,
            seq_len_hint=eff_seq_hint, max_splits=max_splits,
            attn_gate=attn_gate,
            skip_o_fwht=eff_skip_o_fwht,
            carrier_bk=bk_opt,
            rope_inv_freq=inv_freq_opt,
            dual_res_q=use_dual_res,
        )
        res = out[:, :, : self.head_dim].unsqueeze(2)
        return res if keep_f32 else res.to(dtype=q_raw.dtype)

    def write_m_graph(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, pos_t: torch.Tensor) -> None:
        bk_opt, _ = self._active_carrier(layer_idx)
        if k.device.type == "cuda" and cuda_ext.is_available():
            # CUDA-Graph-safe path: zero host sync via qk_norm_rope_r4_pack with empty cos/sin
            k_bshd = k.transpose(1, 2).contiguous()
            v_bshd = v.transpose(1, 2).contiguous()
            empty_cs = torch.empty((0,), dtype=k.dtype, device=k.device)
            _ops_kv.qk_norm_rope_r4_pack(
                k_bshd, k_bshd, v_bshd,
                None, None, empty_cs, empty_cs, pos_t,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                self.k_bits, self.v_bits, rotate_q=False,
                carrier_bk=bk_opt,
            )
            return
        pos_int = int(pos_t.item())
        self.write_range(layer_idx, k, v, pos_int)

    def attend_m_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
        dual_res_q: bool | None = None,
    ) -> torch.Tensor:
        del sliding_window, softcap
        if int(q.shape[2]) > 1:
            return self.tree_verify_attend(
                layer_idx,
                q,
                prefix_len=pos_t,
                scaling=scaling,
                ancestor_mask=None,
                q_is_rotated=False,
                dual_res_q=dual_res_q,
            )
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        use_dual_res = self.dual_res_q if dual_res_q is None else bool(dual_res_q)
        if self._use_cuda:
            n_q_heads = int(q.shape[1])
            max_splits, p_out, p_m, p_l = self._ensure_scratch(n_q_heads)
            q_in = q[:, :, 0, :].to(torch.float32).contiguous()
            out = _ops_kv.r4kv_decode_attn(
                q_in,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                seq_len_t, self.k_bits, self.v_bits, float(scaling),
                q_is_rotated=False,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=self.max_seq_len, max_splits=max_splits,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=use_dual_res,
            )
            return out[:, :, : self.head_dim].unsqueeze(2).to(dtype=q.dtype)

        s_len = int(seq_len_t.item()) if isinstance(seq_len_t, torch.Tensor) else int(seq_len_t)
        k_rec = self._unpack_prefix(self.k_packed[layer_idx], self.k_scales[layer_idx], s_len, self.k_bits)
        v_rec = self._unpack_prefix(self.v_packed[layer_idx], self.v_scales[layer_idx], s_len, self.v_bits)
        q_in = q[:, :, 0, :]
        out = _cpu_r4kv_decode_attn(
            q_in, k_rec, v_rec, [s_len], scaling, self.padded_dim,
            q_is_rotated=False, carrier_bk=bk_opt, rope_inv_freq=inv_freq_opt,
            dual_res_q=use_dual_res,
        )
        return out.unsqueeze(2).to(dtype=q.dtype)

    def tree_verify_attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        prefix_len: torch.Tensor | int,
        scaling: float,
        ancestor_mask: torch.Tensor | None = None,
        k_tree: torch.Tensor | None = None,
        v_tree: torch.Tensor | None = None,
        tree_pos: torch.Tensor | None = None,
        q_is_rotated: bool = False,
        dual_res_q: bool | None = None,
    ) -> torch.Tensor:
        """Flide ForkAttention multi-token tree verify over R4KV prefix + ancestor mask.

        Args:
            q: ``[1, H_q, M, D]`` candidate queries (``M in 1..16``).
            prefix_len: Number of committed prefix tokens ``[0..prefix_len-1]``.
            ancestor_mask: Optional ``[M]`` int32 bitmask (bit ``j`` set if candidate
                ``j`` is an ancestor of candidate ``i``, including ``j == i``).
            k_tree, v_tree: Optional ``[1, H_kv, M, D]`` candidate keys/values. When
                omitted, reads candidate KV from cache slots ``[prefix_len..prefix_len+M-1]``.
        """
        m_tok = int(q.shape[2])
        if m_tok < 1 or m_tok > 16:
            raise ValueError(f"tree_verify_attend supports M in 1..16, got {m_tok}")
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        use_dual_res = self.dual_res_q if dual_res_q is None else bool(dual_res_q)

        if self._use_cuda:
            out = _ops_kv.r4kv_tree_verify_attn(
                q.to(torch.float32).contiguous(),
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                prefix_len, self.k_bits, self.v_bits, float(scaling),
                q_is_rotated=q_is_rotated,
                ancestor_mask=ancestor_mask,
                k_tree=k_tree,
                v_tree=v_tree,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                tree_pos=tree_pos,
                dual_res_q=use_dual_res,
            )
            return out[:, :, :, : self.head_dim].to(dtype=q.dtype)

        pref = int(prefix_len.item()) if isinstance(prefix_len, torch.Tensor) else int(prefix_len)
        qf = q.to(torch.float32)
        if q_is_rotated:
            qf = _r4_fwht_padded(qf, self.padded_dim)[..., : self.head_dim]
        h_q = int(qf.shape[1])
        gqa = h_q // self.n_kv_heads

        k_pref = self._unpack_prefix(self.k_packed[layer_idx], self.k_scales[layer_idx], pref, self.k_bits)
        v_pref = self._unpack_prefix(self.v_packed[layer_idx], self.v_scales[layer_idx], pref, self.v_bits)
        if bk_opt is not None:
            k_pref = self._restore_carrier_keys(layer_idx, k_pref, start_pos=0)

        if k_tree is not None and v_tree is not None:
            kt = k_tree.to(device=qf.device, dtype=torch.float32)
            vt = v_tree.to(device=qf.device, dtype=torch.float32)
        else:
            slots = torch.arange(pref, pref + m_tok, device=qf.device, dtype=torch.long)
            kt, vt = self.unpack_slots(layer_idx, slots)
            if bk_opt is not None:
                if tree_pos is not None:
                    bk = bk_opt.to(device=qf.device, dtype=torch.float32).unsqueeze(0).unsqueeze(2).expand_as(kt)
                    if inv_freq_opt is not None and inv_freq_opt.numel() > 0:
                        bk = apply_rope_split_half(bk, tree_pos.to(qf.device).unsqueeze(0).unsqueeze(0), inv_freq_opt)
                    kt = kt + bk
                else:
                    kt = self._restore_carrier_keys(layer_idx, kt, start_pos=pref)

        k_all = torch.cat((k_pref, kt), dim=2)
        v_all = torch.cat((v_pref, vt), dim=2)
        if gqa > 1:
            k_all = k_all.repeat_interleave(gqa, dim=1)
            v_all = v_all.repeat_interleave(gqa, dim=1)

        total_len = pref + m_tok
        mask = torch.zeros((m_tok, total_len), dtype=torch.bool, device=qf.device)
        if pref > 0:
            mask[:, :pref] = True
        if ancestor_mask is None:
            for i in range(m_tok):
                mask[i, pref : pref + i + 1] = True
        else:
            am = ancestor_mask.to("cpu").tolist()
            for i in range(m_tok):
                bits_i = int(am[i]) | (1 << i)
                for j in range(m_tok):
                    if (bits_i >> j) & 1:
                        mask[i, pref + j] = True

        scores = torch.matmul(qf, k_all.transpose(-2, -1)) * float(scaling)
        scores = scores.masked_fill(~mask.view(1, 1, m_tok, total_len), float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.matmul(weights, v_all)
        return out.to(dtype=q.dtype)

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        *,
        k_is_pre_rope: bool = False,
        cos_cache: torch.Tensor | None = None,
        sin_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """KVCacheProtocol prefill entry: pack [start_pos..start_pos+S-1] and attend."""
        eff_scale = (1.0 / math.sqrt(self.head_dim)) if scaling is None else float(scaling)
        self.write_range(
            layer_idx, k, v, start_pos,
            k_is_pre_rope=k_is_pre_rope, cos_cache=cos_cache, sin_cache=sin_cache,
        )
        self.seq_len = max(self.seq_len, start_pos + int(k.shape[2]))
        return self.attend_range(layer_idx, q, start_pos=start_pos, scaling=eff_scale)

    def decode_step_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        """KVCacheProtocol graph-safe decode step: write at pos_t and attend."""
        self.write_m_graph(layer_idx, k, v, pos_t)
        return self.attend_m_graph(layer_idx, q, pos_t, seq_len_t, scaling)

    def memory_stats(self) -> dict[str, Any]:
        fp16_bytes = self.num_layers * 2 * self.n_kv_heads * self.seq_len * self.head_dim * 2
        per_tok = self.k_bpt + self.v_bpt + 2 * self.n_groups * 2
        comp_bytes = self.num_layers * self.n_kv_heads * self.seq_len * per_tok
        carrier_bytes = (
            self.num_layers * self.n_kv_heads * self.head_dim * 4
            if self.carrier_enabled and self.carrier_bk
            else 0
        )
        total_bytes = comp_bytes + carrier_bytes
        ratio = (fp16_bytes / total_bytes) if total_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": total_bytes,
            "carrier_bytes": carrier_bytes,
            "compression_ratio": ratio,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
        }


class StaticKVarNKVCache:
    """Multi-layer KVarN dual-scaled affine KV cache (K4/V2, K4/V4, K2/V2) with Layer-0 bypass."""

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        preset: str = "k4v2",
        tile_size: int = 128,
        n_sink: int = 4,
        bypass_layer0: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        if preset not in KVARN_PRESETS:
            raise ValueError(f"unknown KVarN preset {preset!r}; choose from {sorted(KVARN_PRESETS)}")
        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.preset = preset
        self.tile_size = int(tile_size)
        self.n_sink = int(n_sink)
        self.bypass_layer0 = bool(bypass_layer0)
        self.device = torch.device(device)
        self.seq_len = 0

        self._layers: list[KVarNKVCache] = [
            KVarNKVCache(
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                batch_size=1,
                preset=self.preset,
                tile_size=self.tile_size,
                n_sink=self.n_sink,
                bypass_quant=(self.bypass_layer0 and idx == 0),
                device=self.device,
            )
            for idx in range(self.num_layers)
        ]

    @property
    def supports_cuda_graph(self) -> bool:
        # Tile flush triggers once every tile_size tokens; eager decode uses CUDA kvarn_decode_attn.
        return False

    def reset(self) -> None:
        self.seq_len = 0
        for layer in self._layers:
            layer.reset()

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            target = max(0, self.seq_len - abs(int(new_len)))
        else:
            target = max(0, min(self.seq_len, int(new_len)))
        self.seq_len = target
        for layer in self._layers:
            layer.crop(target)

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        layer = self._layers[layer_idx]
        if layer.seq_len != start_pos:
            layer.crop(start_pos)
        layer.append(k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))

    def write_m_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        self.write_range(layer_idx, k, v, int(pos_t.item()))

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        self.write_m_graph(layer_idx, k, v, pos_t)

    def attend_m_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        del seq_len_t
        return self.attend_range(
            layer_idx,
            q,
            start_pos=int(pos_t.item()),
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def attend_m1_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        return self.attend_m_graph(
            layer_idx, q, pos_t, seq_len_t, scaling, sliding_window, softcap
        )

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        m = int(q.shape[2])
        layer = self._layers[layer_idx]
        if sliding_window is None and softcap is None and m <= 8:
            out = layer.decode_attention(q, attn_scale=scaling, use_native=True, start_pos=start_pos)
            return out.to(dtype=q.dtype)
        k_rec, v_rec = layer.reconstruct_kv(device=q.device, dtype=q.dtype)
        return _sdpa_attend_range(
            q,
            k_rec,
            v_rec,
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def memory_stats(self) -> dict[str, int | float]:
        fp16_bytes = sum(layer.fp16_equivalent_bytes() for layer in self._layers)
        comp_bytes = sum(layer.memory_bytes() for layer in self._layers)
        ratio = (fp16_bytes / comp_bytes) if comp_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": comp_bytes,
            "compression_ratio": ratio,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
        }


class PagedR4KVCache:
    """Block-paged FWHT-rotated group-32 INT4/INT2 KV cache (PagedR4KV).

    Conforms to :class:`~mate._protocols.KVCacheProtocol` and optionally borrows
    and returns physical block IDs from any :class:`~mate._protocols.PagePoolProtocol`
    implementation without importing MoE modules.
    """

    supports_paged: bool = True

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rate: str = "r4v4",
        page_size: int = 16,
        num_blocks: int | None = None,
        max_batch_size: int = 1,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        page_pool: PagePoolProtocol | None = None,
        pool_owner: str = "kv_cache",
        pool_priority: float = 1.0,
        carrier_enabled: bool = False,
        dual_res_q: bool = False,
        rope_inv_freq: torch.Tensor | None = None,
    ) -> None:
        if rate not in _R4KV_RATES:
            raise ValueError(f"unknown r4kv rate {rate!r}; choose from {sorted(_R4KV_RATES)}")
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if page_pool is not None and not isinstance(page_pool, PagePoolProtocol):
            raise TypeError("page_pool must conform to PagePoolProtocol")

        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.rate = rate
        self.k_bits, self.v_bits = _R4KV_RATES[rate]
        self.page_size = int(page_size)
        self.max_batch_size = int(max_batch_size)
        self.max_blocks_per_seq = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        self._page_pool: PagePoolProtocol | None = page_pool
        self._pool_owner = str(pool_owner)
        self._pool_priority = float(pool_priority)

        if num_blocks is None:
            pool_total = 0
            if page_pool is not None:
                p_stats = page_pool.stats()
                pool_total = int(p_stats.get("total_pages", 0))
            self.num_blocks = (
                pool_total if pool_total > 0 else self.max_batch_size * self.max_blocks_per_seq
            )
        else:
            self.num_blocks = int(num_blocks)
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")

        self.padded_dim = _r4_padded_dim(self.head_dim)
        self.n_groups = self.padded_dim // 32
        self.k_bpt = (self.padded_dim * self.k_bits) // 8
        self.v_bpt = (self.padded_dim * self.v_bits) // 8

        # Physical block pools: [num_blocks, H_kv, page_size, bytes_or_groups]
        self.k_pool_packed: list[torch.Tensor] = [
            torch.zeros(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.k_bpt),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.k_pool_scales: list[torch.Tensor] = [
            torch.zeros(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.n_groups),
                dtype=torch.float16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_pool_packed: list[torch.Tensor] = [
            torch.zeros(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.v_bpt),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_pool_scales: list[torch.Tensor] = [
            torch.zeros(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.n_groups),
                dtype=torch.float16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        self.block_table = torch.full(
            (self.max_batch_size, self.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.seq_lens = torch.zeros(
            (self.max_batch_size,), dtype=torch.int32, device=self.device
        )
        self._seq_blocks: list[list[int]] = [[] for _ in range(self.max_batch_size)]
        self._free_blocks: list[int] = (
            [] if page_pool is not None else list(range(self.num_blocks - 1, -1, -1))
        )

        self.carrier_enabled = bool(carrier_enabled)
        self.dual_res_q = bool(dual_res_q)
        self.rope_inv_freq: torch.Tensor | None = (
            rope_inv_freq.to(device=self.device, dtype=torch.float32).contiguous()
            if rope_inv_freq is not None
            else None
        )
        self.carrier_bk: list[torch.Tensor] = (
            [
                torch.zeros((self.n_kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
                for _ in range(self.num_layers)
            ]
            if self.carrier_enabled
            else []
        )
        self._carrier_valid: list[bool] = [False] * self.num_layers

        self._use_cuda = bool(self.device.type == "cuda" and cuda_ext.is_available())
        self.supports_cuda_graph = self._use_cuda
        self._scratch_by_shape: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def set_rope_inv_freq(self, inv_freq: torch.Tensor) -> None:
        self.rope_inv_freq = inv_freq.to(device=self.device, dtype=torch.float32).contiguous()

    def extract_carrier(self, layer_idx: int, k_pre_rope: torch.Tensor) -> torch.Tensor:
        """Extract static pre-RoPE mean key ``b_K`` [H_kv, D] in-place."""
        if not self.carrier_bk:
            self.carrier_bk = [
                torch.zeros((self.n_kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
                for _ in range(self.num_layers)
            ]
            self.carrier_enabled = True
        kf = k_pre_rope.to(device=self.device, dtype=torch.float32)
        if kf.ndim == 4:
            mean_k = kf.mean(dim=(0, 2))
        elif kf.ndim == 3:
            mean_k = kf.mean(dim=1)
        else:
            raise ValueError(f"k_pre_rope must be 3D or 4D, got shape {tuple(kf.shape)}")
        self.carrier_bk[layer_idx].copy_(mean_k[..., : self.head_dim])
        self._carrier_valid[layer_idx] = True
        return self.carrier_bk[layer_idx]

    def _active_carrier(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.carrier_enabled and self._carrier_valid[layer_idx] and self.carrier_bk:
            return self.carrier_bk[layer_idx], self.rope_inv_freq
        return None, None

    def _alloc_blocks(self, n: int) -> list[int]:
        if n <= 0:
            return []
        if self._page_pool is not None:
            got = list(self._page_pool.alloc_pages(n, self._pool_owner, self._pool_priority))
            if len(got) < n:
                deficit = n - len(got)
                evicted = list(self._page_pool.evict_donatable_pages(deficit, self._pool_owner))
                got.extend(evicted)
            if len(got) < n:
                if got:
                    self._page_pool.free_pages(got)
                raise RuntimeError(
                    f"PagePool exhausted: requested {n} blocks, got {len(got)}"
                )
            for bid in got:
                if bid < 0 or bid >= self.num_blocks:
                    self._page_pool.free_pages(got)
                    raise ValueError(
                        f"PagePool returned out-of-range block id {bid} for num_blocks={self.num_blocks}"
                    )
            return got
        if len(self._free_blocks) < n:
            raise RuntimeError(
                f"PagedR4KVCache out of physical blocks: requested {n}, free {len(self._free_blocks)}"
            )
        return [self._free_blocks.pop() for _ in range(n)]

    def _release_blocks(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        if self._page_pool is not None:
            self._page_pool.free_pages(block_ids)
        else:
            self._free_blocks.extend(reversed(block_ids))

    def ensure_blocks(self, seq_id: int, num_tokens: int) -> None:
        """Allocate physical blocks for ``seq_id`` up to ``num_tokens`` tokens."""
        if seq_id < 0 or seq_id >= self.max_batch_size:
            raise ValueError(f"seq_id={seq_id} out of range [0, {self.max_batch_size})")
        if num_tokens < 0 or num_tokens > self.max_seq_len:
            raise ValueError(f"num_tokens={num_tokens} exceeds max_seq_len={self.max_seq_len}")
        needed = (int(num_tokens) + self.page_size - 1) // self.page_size
        cur_blocks = self._seq_blocks[seq_id]
        if needed <= len(cur_blocks):
            return
        new_ids = self._alloc_blocks(needed - len(cur_blocks))
        start_idx = len(cur_blocks)
        cur_blocks.extend(new_ids)
        self.block_table[seq_id, start_idx:needed] = torch.tensor(
            new_ids, dtype=torch.int32, device=self.device
        )

    def slot_mapping_for_positions(
        self,
        seq_id: int,
        positions: torch.Tensor | list[int],
    ) -> torch.Tensor:
        """Map logical token positions of ``seq_id`` to flat physical pool slot indices."""
        pos_list = positions.to("cpu").tolist() if isinstance(positions, torch.Tensor) else [int(p) for p in positions]
        if not pos_list:
            return torch.empty((0,), dtype=torch.int32, device=self.device)
        max_pos = max(pos_list)
        self.ensure_blocks(seq_id, max_pos + 1)
        blocks = self._seq_blocks[seq_id]
        slots = [blocks[p // self.page_size] * self.page_size + (p % self.page_size) for p in pos_list]
        return torch.tensor(slots, dtype=torch.int32, device=self.device)

    def crop(self, new_len: int, seq_id: int = 0) -> None:
        if seq_id < 0 or seq_id >= self.max_batch_size:
            raise ValueError(f"seq_id={seq_id} out of range [0, {self.max_batch_size})")
        cur_len = int(self.seq_lens[seq_id].item())
        if new_len < 0:
            target = max(0, cur_len - abs(int(new_len)))
        else:
            target = max(0, min(cur_len, int(new_len)))
        self.seq_lens[seq_id] = target
        keep_blocks = (target + self.page_size - 1) // self.page_size
        cur_blocks = self._seq_blocks[seq_id]
        if len(cur_blocks) > keep_blocks:
            released = cur_blocks[keep_blocks:]
            del cur_blocks[keep_blocks:]
            self.block_table[seq_id, keep_blocks : keep_blocks + len(released)] = -1
            self._release_blocks(released)
        if seq_id == 0:
            self.seq_len = target

    def free_sequence(self, seq_id: int) -> None:
        """Release all physical blocks owned by ``seq_id``."""
        self.crop(0, seq_id=seq_id)

    def reset(self) -> None:
        for seq_id in range(self.max_batch_size):
            if self._seq_blocks[seq_id]:
                self._release_blocks(list(self._seq_blocks[seq_id]))
                self._seq_blocks[seq_id].clear()
        self.block_table.fill_(-1)
        self.seq_lens.zero_()
        self.seq_len = 0
        for idx in range(self.num_layers):
            self._carrier_valid[idx] = False

    def allocated_block_count(self) -> int:
        return sum(len(b) for b in self._seq_blocks)

    def _ensure_scratch(self, batch_size: int, n_q_heads: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        max_splits = 1 if self.max_seq_len < 512 else 32
        key = (int(batch_size), int(n_q_heads))
        entry = self._scratch_by_shape.get(key)
        if entry is None:
            p_out = torch.empty(
                (batch_size, n_q_heads, max_splits, self.padded_dim),
                dtype=torch.float16,
                device=self.device,
            )
            p_m = torch.empty((batch_size, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            p_l = torch.empty((batch_size, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            entry = (p_out, p_m, p_l)
            self._scratch_by_shape[key] = entry
        return max_splits, entry[0], entry[1], entry[2]

    def write_tokens(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        pos_t: torch.Tensor | None = None,
        k_is_pre_rope: bool = False,
        cos_cache: torch.Tensor | None = None,
        sin_cache: torch.Tensor | None = None,
    ) -> None:
        """Write ``[N, H_kv, D]`` K/V tokens into flat physical pool slots."""
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        if self._use_cuda:
            _ops_kv.r4kv_paged_write(
                k.contiguous(), v.contiguous(),
                self.k_pool_packed[layer_idx], self.k_pool_scales[layer_idx],
                self.v_pool_packed[layer_idx], self.v_pool_scales[layer_idx],
                slot_mapping.to(device=self.device, dtype=torch.int32).contiguous(),
                self.k_bits, self.v_bits, self.page_size,
                carrier_bk=bk_opt,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                pos_t=pos_t,
                rope_inv_freq=inv_freq_opt,
                k_is_pre_rope=k_is_pre_rope,
            )
            return

        # k, v: [N, H_kv, D] -> transpose to [1, H_kv, N, D] for unified carrier/quant helper.
        k_4d = k.to(device=self.device, dtype=torch.float32).transpose(0, 1).unsqueeze(0)
        v_4d = v.to(device=self.device, dtype=torch.float32).transpose(0, 1).unsqueeze(0)
        n_tok = int(k.shape[0])
        if bk_opt is not None:
            positions = (
                pos_t.to(device=self.device, dtype=torch.long).reshape(-1)
                if pos_t is not None
                else torch.arange(n_tok, device=self.device, dtype=torch.long)
            )
            k_4d = _apply_carrier_strip_cpu(
                k_4d, positions, bk_opt, inv_freq_opt, k_is_pre_rope, cos_cache, sin_cache
            )
        elif k_is_pre_rope and self.rope_inv_freq is not None and pos_t is not None:
            positions = pos_t.to(device=self.device, dtype=torch.long).reshape(-1)
            k_4d = apply_rope_split_half(k_4d, positions.unsqueeze(0).unsqueeze(0), self.rope_inv_freq)

        kp, ks = _r4_quantize_pack_torch(k_4d, self.k_bits, self.padded_dim)
        vp, vs = _r4_quantize_pack_torch(v_4d, self.v_bits, self.padded_dim)
        # kp: [1, H_kv, N, bpt] -> scatter token i into (slot // page_size, :, slot % page_size, :)
        slots = slot_mapping.to("cpu").tolist()
        for i, slot in enumerate(slots):
            s_int = int(slot)
            if s_int < 0:
                continue
            blk = s_int // self.page_size
            off = s_int % self.page_size
            self.k_pool_packed[layer_idx][blk, :, off, :] = kp[0, :, i, :]
            self.k_pool_scales[layer_idx][blk, :, off, :] = ks[0, :, i, :]
            self.v_pool_packed[layer_idx][blk, :, off, :] = vp[0, :, i, :]
            self.v_pool_scales[layer_idx][blk, :, off, :] = vs[0, :, i, :]

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
        seq_id: int = 0,
        *,
        k_is_pre_rope: bool = False,
        cos_cache: torch.Tensor | None = None,
        sin_cache: torch.Tensor | None = None,
    ) -> None:
        """Write ``[1, H_kv, M, D]`` K/V tokens into paged blocks for ``seq_id``."""
        m = int(k.shape[2])
        end_pos = start_pos + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"Paged KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        positions = torch.arange(start_pos, end_pos, dtype=torch.int64, device=self.device)
        slots = self.slot_mapping_for_positions(seq_id, positions)
        # [1, H_kv, M, D] -> [M, H_kv, D]
        k_tok = k[0].transpose(0, 1).contiguous()
        v_tok = v[0].transpose(0, 1).contiguous()
        self.write_tokens(
            layer_idx, k_tok, v_tok, slots,
            pos_t=positions, k_is_pre_rope=k_is_pre_rope,
            cos_cache=cos_cache, sin_cache=sin_cache,
        )
        cur = int(self.seq_lens[seq_id].item())
        if end_pos > cur:
            self.seq_lens[seq_id] = end_pos
        if seq_id == 0:
            self.seq_len = int(self.seq_lens[0].item())

    def _gather_sequence_raw(
        self,
        layer_idx: int,
        block_row: torch.Tensor,
        s_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack [H_kv, s_len, D] K and V from paged pool without carrier restoration."""
        if s_len <= 0:
            empty = torch.empty((self.n_kv_heads, 0, self.head_dim), dtype=torch.float32, device=self.device)
            return empty, empty
        n_blocks = (s_len + self.page_size - 1) // self.page_size
        blk_ids = block_row[:n_blocks].to(dtype=torch.long, device=self.device)
        kp = self.k_pool_packed[layer_idx].index_select(0, blk_ids).permute(1, 0, 2, 3).reshape(
            self.n_kv_heads, n_blocks * self.page_size, self.k_bpt
        )[:, :s_len, :]
        ks = self.k_pool_scales[layer_idx].index_select(0, blk_ids).permute(1, 0, 2, 3).reshape(
            self.n_kv_heads, n_blocks * self.page_size, self.n_groups
        )[:, :s_len, :]
        vp = self.v_pool_packed[layer_idx].index_select(0, blk_ids).permute(1, 0, 2, 3).reshape(
            self.n_kv_heads, n_blocks * self.page_size, self.v_bpt
        )[:, :s_len, :]
        vs = self.v_pool_scales[layer_idx].index_select(0, blk_ids).permute(1, 0, 2, 3).reshape(
            self.n_kv_heads, n_blocks * self.page_size, self.n_groups
        )[:, :s_len, :]
        k_rec = _r4_dequantize_unpack_torch(kp, ks, self.k_bits, self.head_dim, self.padded_dim)
        v_rec = _r4_dequantize_unpack_torch(vp, vs, self.v_bits, self.head_dim, self.padded_dim)
        return k_rec, v_rec

    def reconstruct_sequence_kv(
        self,
        layer_idx: int,
        seq_id: int = 0,
        length: int | None = None,
        restore_carrier: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``[1, H_kv, S, D]`` K and V for ``seq_id`` from paged blocks."""
        s_len = int(self.seq_lens[seq_id].item()) if length is None else int(length)
        k_rec, v_rec = self._gather_sequence_raw(layer_idx, self.block_table[seq_id], s_len)
        k_4d = k_rec.unsqueeze(0)
        v_4d = v_rec.unsqueeze(0)
        if restore_carrier:
            bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
            if bk_opt is not None and s_len > 0:
                bk = bk_opt.to(device=k_4d.device, dtype=torch.float32).unsqueeze(0).unsqueeze(2).expand_as(k_4d)
                if inv_freq_opt is not None and inv_freq_opt.numel() > 0:
                    positions = torch.arange(s_len, device=k_4d.device, dtype=torch.long)
                    bk = apply_rope_split_half(bk, positions.unsqueeze(0).unsqueeze(0), inv_freq_opt)
                k_4d = k_4d + bk
        return k_4d, v_4d

    def decode_attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        scaling: float,
        seq_lens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        q_is_rotated: bool = False,
        dual_res_q: bool | None = None,
    ) -> torch.Tensor:
        """Batched paged decode attention over ``block_table`` and ``seq_lens``.

        Args:
            q: ``[B, H_q, D]`` or ``[B, H_q, 1, D]`` query tensor.
        """
        was_4d = q.ndim == 4
        q_3d = q[:, :, 0, :] if was_4d else q
        bsz, n_q_heads = int(q_3d.shape[0]), int(q_3d.shape[1])
        bt = self.block_table[:bsz] if block_table is None else block_table
        sl = self.seq_lens[:bsz] if seq_lens is None else seq_lens
        bk_opt, inv_freq_opt = self._active_carrier(layer_idx)
        use_dual_res = self.dual_res_q if dual_res_q is None else bool(dual_res_q)

        if self._use_cuda:
            max_splits, p_out, p_m, p_l = self._ensure_scratch(bsz, n_q_heads)
            out = _ops_kv.r4kv_paged_decode_attn(
                q_3d.to(torch.float32).contiguous(),
                self.k_pool_packed[layer_idx], self.k_pool_scales[layer_idx],
                self.v_pool_packed[layer_idx], self.v_pool_scales[layer_idx],
                bt.to(device=self.device, dtype=torch.int32).contiguous(),
                sl.to(device=self.device, dtype=torch.int32).contiguous(),
                self.k_bits, self.v_bits, float(scaling),
                page_size=self.page_size,
                q_is_rotated=q_is_rotated,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=use_dual_res,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=self.max_seq_len, max_splits=max_splits,
            )
            res = out[:, :, : self.head_dim].to(dtype=q.dtype)
            return res.unsqueeze(2) if was_4d else res

        sl_list = [int(x) for x in sl.to("cpu").tolist()]
        s_max = max(sl_list) if sl_list else 0
        k_rec = torch.zeros((bsz, self.n_kv_heads, max(1, s_max), self.head_dim), dtype=torch.float32, device=self.device)
        v_rec = torch.zeros_like(k_rec)
        for b in range(bsz):
            sb = sl_list[b]
            if sb > 0:
                kb, vb = self._gather_sequence_raw(layer_idx, bt[b], sb)
                k_rec[b, :, :sb, :] = kb
                v_rec[b, :, :sb, :] = vb
        out = _cpu_r4kv_decode_attn(
            q_3d, k_rec, v_rec, sl_list, scaling, self.padded_dim,
            q_is_rotated=q_is_rotated, carrier_bk=bk_opt, rope_inv_freq=inv_freq_opt,
            dual_res_q=use_dual_res,
        ).to(dtype=q.dtype)
        return out.unsqueeze(2) if was_4d else out

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        seq_id: int = 0,
        *,
        k_is_pre_rope: bool = False,
        cos_cache: torch.Tensor | None = None,
        sin_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """KVCacheProtocol prefill entry: pack into paged blocks and attend."""
        eff_scale = (1.0 / math.sqrt(self.head_dim)) if scaling is None else float(scaling)
        self.write_range(
            layer_idx, k, v, start_pos, seq_id=seq_id,
            k_is_pre_rope=k_is_pre_rope, cos_cache=cos_cache, sin_cache=sin_cache,
        )
        end_pos = start_pos + int(k.shape[2])
        k_full, v_full = self.reconstruct_sequence_kv(layer_idx, seq_id=seq_id, length=end_pos, restore_carrier=True)
        return _sdpa_attend_range(
            q,
            k_full.to(dtype=q.dtype),
            v_full.to(dtype=q.dtype),
            start_pos=start_pos,
            scaling=eff_scale,
        )

    def decode_step_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        scaling: float,
        seq_lens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        pos_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """KVCacheProtocol graph-safe paged decode step: write slot_mapping and attend."""
        self.write_tokens(layer_idx, k, v, slot_mapping, pos_t=pos_t)
        return self.decode_attend(
            layer_idx, q, scaling=scaling, seq_lens=seq_lens, block_table=block_table
        )

    def memory_stats(self) -> dict[str, Any]:
        total_tokens = int(self.seq_lens.sum().item())
        alloc_blocks = self.allocated_block_count()
        fp16_bytes = self.num_layers * 2 * self.n_kv_heads * total_tokens * self.head_dim * 2
        per_tok = self.k_bpt + self.v_bpt + 2 * self.n_groups * 2
        comp_bytes = self.num_layers * self.n_kv_heads * alloc_blocks * self.page_size * per_tok
        carrier_bytes = (
            self.num_layers * self.n_kv_heads * self.head_dim * 4
            if self.carrier_enabled and self.carrier_bk
            else 0
        )
        total_bytes = comp_bytes + carrier_bytes
        ratio = (fp16_bytes / total_bytes) if total_bytes > 0 else 0.0
        stats: dict[str, Any] = {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": total_bytes,
            "carrier_bytes": carrier_bytes,
            "compression_ratio": ratio,
            "allocated_blocks": alloc_blocks,
            "total_blocks": self.num_blocks,
            "page_size": self.page_size,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
            "total_tokens": total_tokens,
        }
        if self._page_pool is not None:
            stats["pool_stats"] = dict(self._page_pool.stats())
        return stats


class ResidualQuantLoopKVCache:
    """ResidualQuant (2610.10381) 2-bit inter-loop KV delta cache for looped transformers.

    Stores a reference loop (default ``loop_idx=0``) in higher precision
    (``ref_bits=4`` R4KV or ``ref_bits=16`` FP16) and encodes every other loop
    ``l != ref_loop_idx`` as a 2-bit FWHT-rotated residual relative to the
    reconstructed reference loop::

        alpha = clamp(dot(X^(l), X_hat^(ref)) / (||X_hat^(ref)||^2 + eps), -2, 2)
        Delta^(l) = X^(l) - alpha * X_hat^(ref)
        X_hat^(l) = alpha * X_hat^(ref) + R4KV_2b(Delta^(l))

    Cuts total loop-KV memory by >= 60% vs FP16 while preserving high SNR
    across correlated recurrent iterations (e.g. Inkling-2-Mini).
    """

    supports_paged: bool = False
    supports_cuda_graph: bool = False

    def __init__(
        self,
        num_layers: int,
        num_loops: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        ref_loop_idx: int = 0,
        ref_bits: int = 4,
        delta_bits: int = 2,
        use_alpha_proj: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if num_loops < 2:
            raise ValueError(f"ResidualQuantLoopKVCache requires num_loops >= 2, got {num_loops}")
        if ref_loop_idx < 0 or ref_loop_idx >= num_loops:
            raise ValueError(f"ref_loop_idx={ref_loop_idx} out of range [0, {num_loops})")
        if ref_bits not in (2, 4, 16):
            raise ValueError(f"ref_bits must be 2, 4, or 16, got {ref_bits}")
        if delta_bits not in (2, 4):
            raise ValueError(f"delta_bits must be 2 or 4, got {delta_bits}")

        self.num_layers = int(num_layers)
        self.num_loops = int(num_loops)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.ref_loop_idx = int(ref_loop_idx)
        self.ref_bits = int(ref_bits)
        self.delta_bits = int(delta_bits)
        self.use_alpha_proj = bool(use_alpha_proj)
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        self.padded_dim = _r4_padded_dim(self.head_dim)
        self.n_groups = self.padded_dim // 32
        self.ref_bpt = (self.padded_dim * self.ref_bits) // 8 if self.ref_bits < 16 else self.head_dim * 2
        self.delta_bpt = (self.padded_dim * self.delta_bits) // 8

        # Reference loop buffers (per layer).
        self.ref_k_fp16: list[torch.Tensor] = []
        self.ref_v_fp16: list[torch.Tensor] = []
        self.ref_k_packed: list[torch.Tensor] = []
        self.ref_k_scales: list[torch.Tensor] = []
        self.ref_v_packed: list[torch.Tensor] = []
        self.ref_v_scales: list[torch.Tensor] = []
        if self.ref_bits == 16:
            for _ in range(self.num_layers):
                self.ref_k_fp16.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.head_dim), dtype=torch.float16, device=self.device)
                )
                self.ref_v_fp16.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.head_dim), dtype=torch.float16, device=self.device)
                )
        else:
            for _ in range(self.num_layers):
                self.ref_k_packed.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.ref_bpt), dtype=torch.uint8, device=self.device)
                )
                self.ref_k_scales.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.n_groups), dtype=torch.float16, device=self.device)
                )
                self.ref_v_packed.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.ref_bpt), dtype=torch.uint8, device=self.device)
                )
                self.ref_v_scales.append(
                    torch.zeros((1, self.n_kv_heads, self.max_seq_len, self.n_groups), dtype=torch.float16, device=self.device)
                )

        # Delta loop buffers indexed by [layer_idx][loop_idx] for l != ref_loop_idx.
        self.delta_k_packed: list[dict[int, torch.Tensor]] = []
        self.delta_k_scales: list[dict[int, torch.Tensor]] = []
        self.delta_v_packed: list[dict[int, torch.Tensor]] = []
        self.delta_v_scales: list[dict[int, torch.Tensor]] = []
        self.alpha_k: list[dict[int, torch.Tensor]] = []
        self.alpha_v: list[dict[int, torch.Tensor]] = []
        for _ in range(self.num_layers):
            dkp: dict[int, torch.Tensor] = {}
            dks: dict[int, torch.Tensor] = {}
            dvp: dict[int, torch.Tensor] = {}
            dvs: dict[int, torch.Tensor] = {}
            ak: dict[int, torch.Tensor] = {}
            av: dict[int, torch.Tensor] = {}
            for loop_idx in range(self.num_loops):
                if loop_idx == self.ref_loop_idx:
                    continue
                dkp[loop_idx] = torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.delta_bpt), dtype=torch.uint8, device=self.device
                )
                dks[loop_idx] = torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.n_groups), dtype=torch.float16, device=self.device
                )
                dvp[loop_idx] = torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.delta_bpt), dtype=torch.uint8, device=self.device
                )
                dvs[loop_idx] = torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.n_groups), dtype=torch.float16, device=self.device
                )
                if self.use_alpha_proj:
                    ak[loop_idx] = torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len), dtype=torch.float16, device=self.device
                    )
                    av[loop_idx] = torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len), dtype=torch.float16, device=self.device
                    )
            self.delta_k_packed.append(dkp)
            self.delta_k_scales.append(dks)
            self.delta_v_packed.append(dvp)
            self.delta_v_scales.append(dvs)
            self.alpha_k.append(ak)
            self.alpha_v.append(av)

    def reset(self) -> None:
        self.seq_len = 0

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(new_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def _reconstruct_ref_slice(
        self, layer_idx: int, start_pos: int, end_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ref_bits == 16:
            return (
                self.ref_k_fp16[layer_idx][:, :, start_pos:end_pos, :].to(torch.float32),
                self.ref_v_fp16[layer_idx][:, :, start_pos:end_pos, :].to(torch.float32),
            )
        k_ref = _r4_dequantize_unpack_torch(
            self.ref_k_packed[layer_idx][:, :, start_pos:end_pos, :],
            self.ref_k_scales[layer_idx][:, :, start_pos:end_pos, :],
            self.ref_bits,
            self.head_dim,
            self.padded_dim,
        )
        v_ref = _r4_dequantize_unpack_torch(
            self.ref_v_packed[layer_idx][:, :, start_pos:end_pos, :],
            self.ref_v_scales[layer_idx][:, :, start_pos:end_pos, :],
            self.ref_bits,
            self.head_dim,
            self.padded_dim,
        )
        return k_ref, v_ref

    @staticmethod
    def _compute_alpha(x: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
        num = (x * x_ref).sum(dim=-1)
        den = (x_ref * x_ref).sum(dim=-1) + 1e-8
        return (num / den).clamp(-2.0, 2.0).to(torch.float16)

    def write_loop_range(
        self,
        layer_idx: int,
        loop_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        """Write ``[1, H_kv, M, D]`` K/V for a given ``(layer_idx, loop_idx)``."""
        if loop_idx < 0 or loop_idx >= self.num_loops:
            raise ValueError(f"loop_idx={loop_idx} out of range [0, {self.num_loops})")
        m = int(k.shape[2])
        end_pos = start_pos + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"Loop KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        kf = k.to(device=self.device, dtype=torch.float32)
        vf = v.to(device=self.device, dtype=torch.float32)

        if loop_idx == self.ref_loop_idx:
            if self.ref_bits == 16:
                self.ref_k_fp16[layer_idx][:, :, start_pos:end_pos, :] = kf.to(torch.float16)
                self.ref_v_fp16[layer_idx][:, :, start_pos:end_pos, :] = vf.to(torch.float16)
            else:
                kp, ks = _r4_quantize_pack_torch(kf, self.ref_bits, self.padded_dim)
                vp, vs = _r4_quantize_pack_torch(vf, self.ref_bits, self.padded_dim)
                self.ref_k_packed[layer_idx][:, :, start_pos:end_pos, :] = kp
                self.ref_k_scales[layer_idx][:, :, start_pos:end_pos, :] = ks
                self.ref_v_packed[layer_idx][:, :, start_pos:end_pos, :] = vp
                self.ref_v_scales[layer_idx][:, :, start_pos:end_pos, :] = vs
        else:
            k_ref, v_ref = self._reconstruct_ref_slice(layer_idx, start_pos, end_pos)
            if self.use_alpha_proj:
                ak_h = self._compute_alpha(kf, k_ref)
                av_h = self._compute_alpha(vf, v_ref)
                self.alpha_k[layer_idx][loop_idx][:, :, start_pos:end_pos] = ak_h
                self.alpha_v[layer_idx][loop_idx][:, :, start_pos:end_pos] = av_h
                dk = kf - ak_h.to(torch.float32).unsqueeze(-1) * k_ref
                dv = vf - av_h.to(torch.float32).unsqueeze(-1) * v_ref
            else:
                dk = kf - k_ref
                dv = vf - v_ref
            dkp, dks = _r4_quantize_pack_torch(dk, self.delta_bits, self.padded_dim)
            dvp, dvs = _r4_quantize_pack_torch(dv, self.delta_bits, self.padded_dim)
            self.delta_k_packed[layer_idx][loop_idx][:, :, start_pos:end_pos, :] = dkp
            self.delta_k_scales[layer_idx][loop_idx][:, :, start_pos:end_pos, :] = dks
            self.delta_v_packed[layer_idx][loop_idx][:, :, start_pos:end_pos, :] = dvp
            self.delta_v_scales[layer_idx][loop_idx][:, :, start_pos:end_pos, :] = dvs

        if end_pos > self.seq_len:
            self.seq_len = end_pos

    def reconstruct_loop_kv(
        self,
        layer_idx: int,
        loop_idx: int,
        length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``[1, H_kv, S, D]`` FP32 K and V for ``(layer_idx, loop_idx)``."""
        s_len = self.seq_len if length is None else int(length)
        k_ref, v_ref = self._reconstruct_ref_slice(layer_idx, 0, s_len)
        if loop_idx == self.ref_loop_idx:
            return k_ref, v_ref
        dk_hat = _r4_dequantize_unpack_torch(
            self.delta_k_packed[layer_idx][loop_idx][:, :, :s_len, :],
            self.delta_k_scales[layer_idx][loop_idx][:, :, :s_len, :],
            self.delta_bits,
            self.head_dim,
            self.padded_dim,
        )
        dv_hat = _r4_dequantize_unpack_torch(
            self.delta_v_packed[layer_idx][loop_idx][:, :, :s_len, :],
            self.delta_v_scales[layer_idx][loop_idx][:, :, :s_len, :],
            self.delta_bits,
            self.head_dim,
            self.padded_dim,
        )
        if self.use_alpha_proj:
            ak = self.alpha_k[layer_idx][loop_idx][:, :, :s_len].to(torch.float32).unsqueeze(-1)
            av = self.alpha_v[layer_idx][loop_idx][:, :, :s_len].to(torch.float32).unsqueeze(-1)
            return ak * k_ref + dk_hat, av * v_ref + dv_hat
        return k_ref + dk_hat, v_ref + dv_hat

    def attend_loop_range(
        self,
        layer_idx: int,
        loop_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        end_pos = start_pos + int(q.shape[2])
        k_rec, v_rec = self.reconstruct_loop_kv(layer_idx, loop_idx, length=end_pos)
        return _sdpa_attend_range(
            q,
            k_rec.to(dtype=q.dtype),
            v_rec.to(dtype=q.dtype),
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """KVCacheProtocol prefill entry for looped transformers."""
        eff_scale = (1.0 / math.sqrt(self.head_dim)) if scaling is None else float(scaling)
        self.write_loop_range(layer_idx, loop_idx, k, v, start_pos)
        return self.attend_loop_range(layer_idx, loop_idx, q, start_pos=start_pos, scaling=eff_scale)

    def decode_step_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """KVCacheProtocol decode step entry for looped transformers."""
        del seq_len_t
        pos_int = int(pos_t.item()) if isinstance(pos_t, torch.Tensor) else int(pos_t)
        self.write_loop_range(layer_idx, loop_idx, k, v, pos_int)
        return self.attend_loop_range(layer_idx, loop_idx, q, start_pos=pos_int, scaling=scaling)

    def memory_stats(self) -> dict[str, Any]:
        fp16_bytes = (
            self.num_layers * self.num_loops * 2 * self.n_kv_heads * self.seq_len * self.head_dim * 2
        )
        if self.ref_bits == 16:
            ref_per_tok = 2 * self.head_dim * 2
        else:
            ref_per_tok = 2 * (self.ref_bpt + self.n_groups * 2)
        alpha_per_tok = 2 if self.use_alpha_proj else 0
        delta_per_tok = 2 * (self.delta_bpt + self.n_groups * 2 + alpha_per_tok)
        comp_bytes = (
            self.num_layers
            * self.n_kv_heads
            * self.seq_len
            * (ref_per_tok + (self.num_loops - 1) * delta_per_tok)
        )
        ratio = (fp16_bytes / comp_bytes) if comp_bytes > 0 else 0.0
        reduction_pct = ((1.0 - comp_bytes / fp16_bytes) * 100.0) if fp16_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": comp_bytes,
            "compression_ratio": ratio,
            "memory_reduction_pct": reduction_pct,
            "num_layers": self.num_layers,
            "num_loops": self.num_loops,
            "seq_len": self.seq_len,
        }


def loopvq_init_codebook(
    num_codes: int,
    subvec_dim: int,
    *,
    seed: int = 2026,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a deterministic unit-norm codebook ``[num_codes, subvec_dim]`` with orthogonal blocks."""
    k_codes = int(num_codes)
    d_sub = int(subvec_dim)
    if k_codes < 1:
        raise ValueError(f"num_codes must be >= 1, got {k_codes}")
    if d_sub < 1:
        raise ValueError(f"subvec_dim must be >= 1, got {d_sub}")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    blocks: list[torch.Tensor] = []
    remaining = k_codes
    while remaining > 0:
        mat = torch.randn((d_sub, d_sub), generator=gen, dtype=torch.float32)
        q_orth, _ = torch.linalg.qr(mat)
        take = min(remaining, d_sub)
        blocks.append(q_orth[:take])
        remaining -= take
        if remaining > 0:
            take_neg = min(remaining, d_sub)
            blocks.append(-q_orth[:take_neg])
            remaining -= take_neg
    cb = torch.cat(blocks, dim=0)[:k_codes]
    norms = torch.linalg.vector_norm(cb, dim=-1, keepdim=True).clamp(min=1e-8)
    cb = (cb / norms).to(device=device, dtype=dtype).contiguous()
    return cb


def loopvq_fit_codebook(
    samples: torch.Tensor,
    num_codes: int,
    subvec_dim: int,
    *,
    n_iters: int = 12,
    seed: int = 2026,
) -> torch.Tensor:
    """Fit a LoopVQ codebook ``[num_codes, subvec_dim]`` via deterministic Lloyd K-means."""
    k_codes = int(num_codes)
    d_sub = int(subvec_dim)
    if k_codes < 1:
        raise ValueError(f"num_codes must be >= 1, got {k_codes}")
    if d_sub < 1:
        raise ValueError(f"subvec_dim must be >= 1, got {d_sub}")
    if samples.ndim < 1 or int(samples.shape[-1]) % d_sub != 0:
        raise ValueError(
            f"samples last dim {int(samples.shape[-1]) if samples.ndim >= 1 else 0} "
            f"must be divisible by subvec_dim={d_sub}"
        )

    dev = samples.device
    n_subvecs = int(samples.shape[-1]) // d_sub
    xf = samples.detach().to(torch.float32)
    norm_sq = (xf * xf).sum(dim=-1)
    scale = torch.sqrt(norm_sq / float(n_subvecs)).clamp(min=1e-6)
    x_sub = (xf / scale.unsqueeze(-1)).reshape(-1, d_sub).contiguous()
    n_pts = int(x_sub.shape[0])

    if n_pts == 0:
        return loopvq_init_codebook(k_codes, d_sub, seed=seed, device=dev, dtype=torch.float32)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    if n_pts >= k_codes:
        perm = torch.randperm(n_pts, generator=gen)[:k_codes].to(device=dev)
        centroids = x_sub.index_select(0, perm).clone()
    else:
        base = loopvq_init_codebook(k_codes, d_sub, seed=seed, device=dev, dtype=torch.float32)
        base[:n_pts].copy_(x_sub)
        centroids = base

    x_sq = (x_sub * x_sub).sum(dim=-1, keepdim=True)
    for _ in range(max(1, int(n_iters))):
        c_sq = (centroids * centroids).sum(dim=-1).unsqueeze(0)
        dists = (x_sq + c_sq - 2.0 * torch.matmul(x_sub, centroids.t())).clamp(min=0.0)
        min_d, assign = torch.min(dists, dim=-1)

        counts = torch.bincount(assign, minlength=k_codes)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, x_sub)
        non_empty = counts > 0
        if bool(non_empty.any()):
            centroids[non_empty] = sums[non_empty] / counts[non_empty].to(torch.float32).unsqueeze(-1)

        empty_idx = torch.nonzero(~non_empty, as_tuple=False).flatten()
        if int(empty_idx.numel()) > 0:
            n_empty = int(empty_idx.numel())
            top_k = min(n_empty, n_pts)
            worst_pts = torch.topk(min_d, k=top_k, largest=True).indices
            centroids[empty_idx[:top_k]] = x_sub.index_select(0, worst_pts)

    return centroids.contiguous()


def loopvq_encode_torch(
    x: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``[..., D]`` tensor to LoopVQ packed ``uint8`` codes and FP16 scales."""
    from .cuda_ext._ops_inkling import inkling_loopvq_encode_ref

    return inkling_loopvq_encode_ref(x, codebook, codebook_bits=codebook_bits)


def loopvq_decode_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    *,
    codebook_bits: int = 8,
) -> torch.Tensor:
    """Decode LoopVQ packed ``uint8`` codes and FP16 scales to FP32 ``[..., D]``."""
    from .cuda_ext._ops_inkling import inkling_loopvq_decode_ref

    return inkling_loopvq_decode_ref(codes, scales, codebook, codebook_bits=codebook_bits)


class LoopVQLoopKVCache:
    """Sub-1-bit (0.25-0.50 bpe) vector-quantized KV cache for looped transformers.

    Stores per-subvector codebook indices (4-bit or 8-bit) plus 1 FP16 vector scale
    per ``(head, token, loop)`` using shared per-layer K and V codebooks. Cleanly
    coexists with ``ResidualQuantLoopKVCache`` and implements ``KVCacheProtocol``.
    """

    supports_paged: bool = False
    supports_cuda_graph: bool = False

    def __init__(
        self,
        num_layers: int,
        num_loops: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        *,
        subvec_dim: int = 16,
        codebook_bits: int = 8,
        use_loop_residual: bool = False,
        ref_loop_idx: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 2026,
    ) -> None:
        if int(num_loops) < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if int(codebook_bits) not in (4, 8):
            raise ValueError(f"codebook_bits must be 4 or 8, got {codebook_bits}")
        if int(subvec_dim) < 1 or int(head_dim) % int(subvec_dim) != 0:
            raise ValueError(f"head_dim={head_dim} must be divisible by subvec_dim={subvec_dim}")
        n_subvecs = int(head_dim) // int(subvec_dim)
        if int(codebook_bits) == 4 and (n_subvecs % 2) != 0:
            raise ValueError(f"n_subvecs={n_subvecs} must be even when codebook_bits=4")
        if not (0 <= int(ref_loop_idx) < int(num_loops)):
            raise ValueError(f"ref_loop_idx={ref_loop_idx} out of range for num_loops={num_loops}")

        self.num_layers = int(num_layers)
        self.num_loops = int(num_loops)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.subvec_dim = int(subvec_dim)
        self.codebook_bits = int(codebook_bits)
        self.num_codes = 1 << self.codebook_bits
        self.n_subvecs = n_subvecs
        self.bytes_per_vec = n_subvecs if self.codebook_bits == 8 else (n_subvecs // 2)
        self.use_loop_residual = bool(use_loop_residual)
        self.ref_loop_idx = int(ref_loop_idx)
        self.device = torch.device(device)
        self.dtype = dtype
        self.seed = int(seed)
        self.seq_len = 0

        self.k_codebooks: list[torch.Tensor] = [
            loopvq_init_codebook(
                self.num_codes,
                self.subvec_dim,
                seed=self.seed + 2 * lid,
                device=self.device,
                dtype=torch.float32,
            )
            for lid in range(self.num_layers)
        ]
        self.v_codebooks: list[torch.Tensor] = [
            loopvq_init_codebook(
                self.num_codes,
                self.subvec_dim,
                seed=self.seed + 2 * lid + 1,
                device=self.device,
                dtype=torch.float32,
            )
            for lid in range(self.num_layers)
        ]

        self.k_codes: list[list[torch.Tensor]] = []
        self.v_codes: list[list[torch.Tensor]] = []
        self.k_scales: list[list[torch.Tensor]] = []
        self.v_scales: list[list[torch.Tensor]] = []
        self.alpha_k: list[dict[int, torch.Tensor]] = []
        self.alpha_v: list[dict[int, torch.Tensor]] = []

        for _ in range(self.num_layers):
            lk_c: list[torch.Tensor] = []
            lv_c: list[torch.Tensor] = []
            lk_s: list[torch.Tensor] = []
            lv_s: list[torch.Tensor] = []
            ak_map: dict[int, torch.Tensor] = {}
            av_map: dict[int, torch.Tensor] = {}
            for lp in range(self.num_loops):
                lk_c.append(
                    torch.zeros(
                        (1, self.n_kv_heads, self.max_seq_len, self.bytes_per_vec),
                        device=self.device,
                        dtype=torch.uint8,
                    )
                )
                lv_c.append(
                    torch.zeros(
                        (1, self.n_kv_heads, self.max_seq_len, self.bytes_per_vec),
                        device=self.device,
                        dtype=torch.uint8,
                    )
                )
                lk_s.append(
                    torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len),
                        device=self.device,
                        dtype=torch.float16,
                    )
                )
                lv_s.append(
                    torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len),
                        device=self.device,
                        dtype=torch.float16,
                    )
                )
                if self.use_loop_residual and lp != self.ref_loop_idx:
                    ak_map[lp] = torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len),
                        device=self.device,
                        dtype=torch.float16,
                    )
                    av_map[lp] = torch.ones(
                        (1, self.n_kv_heads, self.max_seq_len),
                        device=self.device,
                        dtype=torch.float16,
                    )
            self.k_codes.append(lk_c)
            self.v_codes.append(lv_c)
            self.k_scales.append(lk_s)
            self.v_scales.append(lv_s)
            self.alpha_k.append(ak_map)
            self.alpha_v.append(av_map)

    @property
    def index_bits_per_elem(self) -> float:
        """Index payload bits per KV element (e.g., 0.25 or 0.50 bpe)."""
        return float(self.codebook_bits) / float(self.subvec_dim)

    def fit_codebooks(
        self,
        layer_idx: int,
        k_samples: torch.Tensor,
        v_samples: torch.Tensor,
        *,
        n_iters: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit shared K and V codebooks for ``layer_idx`` using Lloyd K-means."""
        lid = int(layer_idx)
        cb_k = loopvq_fit_codebook(
            k_samples.to(device=self.device),
            self.num_codes,
            self.subvec_dim,
            n_iters=n_iters,
            seed=self.seed + 2 * lid,
        )
        cb_v = loopvq_fit_codebook(
            v_samples.to(device=self.device),
            self.num_codes,
            self.subvec_dim,
            n_iters=n_iters,
            seed=self.seed + 2 * lid + 1,
        )
        self.k_codebooks[lid] = cb_k
        self.v_codebooks[lid] = cb_v
        return cb_k, cb_v

    def reset(self) -> None:
        self.seq_len = 0

    def crop(self, new_len: int) -> None:
        self.seq_len = max(0, min(int(new_len), self.seq_len))

    def _encode_tensor(self, x: torch.Tensor, codebook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.is_cuda:
            from .cuda_ext._ops_inkling import inkling_loopvq_encode

            return inkling_loopvq_encode(x, codebook, codebook_bits=self.codebook_bits)
        return loopvq_encode_torch(x, codebook, codebook_bits=self.codebook_bits)

    def _decode_tensor(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        codebook: torch.Tensor,
    ) -> torch.Tensor:
        if codes.is_cuda:
            from .cuda_ext._ops_inkling import inkling_loopvq_decode

            return inkling_loopvq_decode(codes, scales, codebook, codebook_bits=self.codebook_bits)
        return loopvq_decode_torch(codes, scales, codebook, codebook_bits=self.codebook_bits)

    def _reconstruct_slice_raw(
        self,
        layer_idx: int,
        loop_idx: int,
        start_pos: int,
        end_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_hat = self._decode_tensor(
            self.k_codes[layer_idx][loop_idx][:, :, start_pos:end_pos, :],
            self.k_scales[layer_idx][loop_idx][:, :, start_pos:end_pos],
            self.k_codebooks[layer_idx],
        )
        v_hat = self._decode_tensor(
            self.v_codes[layer_idx][loop_idx][:, :, start_pos:end_pos, :],
            self.v_scales[layer_idx][loop_idx][:, :, start_pos:end_pos],
            self.v_codebooks[layer_idx],
        )
        return k_hat, v_hat

    def write_loop_range(
        self,
        layer_idx: int,
        loop_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        """Encode and store ``[1, H_kv, S, D]`` K and V for ``(layer_idx, loop_idx)``."""
        lid = int(layer_idx)
        lp = int(loop_idx)
        s_len = int(k.shape[2])
        end_pos = int(start_pos) + s_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}")

        k_in = k.to(device=self.device, dtype=torch.float32)
        v_in = v.to(device=self.device, dtype=torch.float32)

        if self.use_loop_residual and lp != self.ref_loop_idx:
            k_ref, v_ref = self._reconstruct_slice_raw(lid, self.ref_loop_idx, int(start_pos), end_pos)
            k_ref_sq = (k_ref * k_ref).sum(dim=-1).clamp(min=1e-8)
            v_ref_sq = (v_ref * v_ref).sum(dim=-1).clamp(min=1e-8)
            ak = ((k_in * k_ref).sum(dim=-1) / k_ref_sq).clamp(-4.0, 4.0).to(torch.float16)
            av = ((v_in * v_ref).sum(dim=-1) / v_ref_sq).clamp(-4.0, 4.0).to(torch.float16)
            self.alpha_k[lid][lp][:, :, start_pos:end_pos] = ak
            self.alpha_v[lid][lp][:, :, start_pos:end_pos] = av
            k_target = k_in - ak.to(torch.float32).unsqueeze(-1) * k_ref
            v_target = v_in - av.to(torch.float32).unsqueeze(-1) * v_ref
        else:
            k_target = k_in
            v_target = v_in

        kc, ks = self._encode_tensor(k_target, self.k_codebooks[lid])
        vc, vs = self._encode_tensor(v_target, self.v_codebooks[lid])
        self.k_codes[lid][lp][:, :, start_pos:end_pos, :] = kc
        self.k_scales[lid][lp][:, :, start_pos:end_pos] = ks
        self.v_codes[lid][lp][:, :, start_pos:end_pos, :] = vc
        self.v_scales[lid][lp][:, :, start_pos:end_pos] = vs

        if end_pos > self.seq_len:
            self.seq_len = end_pos

    def reconstruct_loop_kv(
        self,
        layer_idx: int,
        loop_idx: int,
        length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``[1, H_kv, S, D]`` FP32 K and V for ``(layer_idx, loop_idx)``."""
        lid = int(layer_idx)
        lp = int(loop_idx)
        s_len = self.seq_len if length is None else int(length)
        k_hat, v_hat = self._reconstruct_slice_raw(lid, lp, 0, s_len)
        if self.use_loop_residual and lp != self.ref_loop_idx:
            k_ref, v_ref = self._reconstruct_slice_raw(lid, self.ref_loop_idx, 0, s_len)
            ak = self.alpha_k[lid][lp][:, :, :s_len].to(torch.float32).unsqueeze(-1)
            av = self.alpha_v[lid][lp][:, :, :s_len].to(torch.float32).unsqueeze(-1)
            return ak * k_ref + k_hat, av * v_ref + v_hat
        return k_hat, v_hat

    def attend_loop_range(
        self,
        layer_idx: int,
        loop_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        end_pos = int(start_pos) + int(q.shape[2])
        k_rec, v_rec = self.reconstruct_loop_kv(layer_idx, loop_idx, length=end_pos)
        return _sdpa_attend_range(
            q,
            k_rec.to(dtype=q.dtype),
            v_rec.to(dtype=q.dtype),
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
        )

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """KVCacheProtocol prefill entry for looped transformers."""
        eff_scale = (1.0 / math.sqrt(self.head_dim)) if scaling is None else float(scaling)
        self.write_loop_range(layer_idx, loop_idx, k, v, start_pos)
        return self.attend_loop_range(layer_idx, loop_idx, q, start_pos=start_pos, scaling=eff_scale)

    def decode_step_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """KVCacheProtocol decode step entry for looped transformers."""
        del seq_len_t
        pos_int = int(pos_t.item()) if isinstance(pos_t, torch.Tensor) else int(pos_t)
        self.write_loop_range(layer_idx, loop_idx, k, v, pos_int)
        return self.attend_loop_range(layer_idx, loop_idx, q, start_pos=pos_int, scaling=scaling)

    def memory_stats(self) -> dict[str, Any]:
        total_elems = (
            self.num_layers * self.num_loops * 2 * self.n_kv_heads * self.seq_len * self.head_dim
        )
        fp16_bytes = total_elems * 2
        per_vec_bytes = self.bytes_per_vec + 2  # packed codes + FP16 vector scale
        ref_per_tok = 2 * per_vec_bytes
        alpha_per_tok = 2 if self.use_loop_residual else 0
        other_per_tok = 2 * (per_vec_bytes + alpha_per_tok)
        comp_bytes = (
            self.num_layers
            * self.n_kv_heads
            * self.seq_len
            * (ref_per_tok + (self.num_loops - 1) * other_per_tok)
        )
        codebook_bytes = self.num_layers * 2 * self.num_codes * self.subvec_dim * 4
        ratio = (fp16_bytes / comp_bytes) if comp_bytes > 0 else 0.0
        reduction_pct = ((1.0 - comp_bytes / fp16_bytes) * 100.0) if fp16_bytes > 0 else 0.0
        eff_bpe = (
            (comp_bytes * 8.0 / total_elems)
            if total_elems > 0
            else (self.index_bits_per_elem + 16.0 / float(self.head_dim))
        )
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": comp_bytes,
            "codebook_bytes": codebook_bytes,
            "compression_ratio": ratio,
            "memory_reduction_pct": reduction_pct,
            "index_bpe": self.index_bits_per_elem,
            "effective_bpe": eff_bpe,
            "num_layers": self.num_layers,
            "num_loops": self.num_loops,
            "seq_len": self.seq_len,
        }


def should_allow_key_centering(attn_softcap: float | None) -> bool:
    """Return True iff key mean-offset centering is mathematically safe.

    Attention logit soft-capping ``cap * tanh(s / cap)`` is not shift-invariant,
    so key-centering must be disabled whenever ``attn_softcap`` is active (> 0).
    """
    return attn_softcap is None or float(attn_softcap) <= 0.0


def resolve_kv_shared_layer_owners(
    num_layers: int,
    num_kv_shared_layers: int,
    layer_types: Sequence[str] | None = None,
) -> list[int]:
    """Resolve KV owner layer index for each layer in a Gemma-4 shared-KV stack.

    Non-shared layers own their own KV buffers (``owners[l] == l``). The trailing
    ``num_kv_shared_layers`` layers alias the last non-shared layer of the same
    ``layer_types`` entry (or the last non-shared layer when ``layer_types`` is omitted).
    """
    n_layers = int(num_layers)
    if n_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    n_shared = max(0, min(int(num_kv_shared_layers), n_layers))
    if n_shared == 0:
        return list(range(n_layers))
    n_owned = n_layers - n_shared
    if n_owned < 1:
        raise ValueError(
            f"num_kv_shared_layers ({num_kv_shared_layers}) must be < num_layers ({num_layers})"
        )

    owners = list(range(n_layers))
    use_types = layer_types is not None and len(layer_types) >= n_layers
    for layer_idx in range(n_owned, n_layers):
        owner_idx = n_owned - 1
        if use_types:
            assert layer_types is not None
            target_type = str(layer_types[layer_idx])
            for cand in range(n_owned - 1, -1, -1):
                if str(layer_types[cand]) == target_type:
                    owner_idx = cand
                    break
        owners[layer_idx] = owner_idx
    return owners


def fp8_e4m3_dynamic_row_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension of ``x`` to FP8 E4M3FN using ``scale = max(|row|) / 448.0``.

    Returns ``(q_u8, scales_f32)`` where ``q_u8`` has dtype ``torch.uint8`` (raw E4M3FN bits)
    and ``scales_f32`` has shape ``x.shape[:-1]`` and dtype ``torch.float32``.
    Zero rows safely receive ``scale = 1.0`` and zero quantized codes.
    """
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1)
    scales = torch.where(amax > 1e-12, amax / 448.0, torch.ones_like(amax))
    inv_scales = torch.where(amax > 1e-12, 448.0 / amax, torch.zeros_like(amax))
    scaled = (xf * inv_scales.unsqueeze(-1)).clamp(-448.0, 448.0)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    return q_u8, scales.to(torch.float32)


def fp8_e4m3_dynamic_row_dequantize(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize ``uint8`` FP8 E4M3FN rows with per-row ``float32`` scales."""
    if q.dtype == torch.uint8:
        qf = q.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        qf = q.to(torch.float32)
    return qf * scales.to(torch.float32).unsqueeze(-1)


class StaticGemma4CompactKVCache:
    """Pre-allocated Gemma-4 640-row ``k_eq_v`` compact KV cache with dynamic per-row FP8.

    For ``k_eq_v`` layers with ``head_dim`` (e.g. 512) and partial RoPE ``rot_dim`` (e.g. 128),
    stores a single compact row ``[k_rot (rot_dim), shared_unrot (head_dim - rot_dim), v_rot (rot_dim)]``
    of width ``compact_dim = head_dim + rot_dim`` (640 vs 1024, 1.60x per-layer reduction).

    Supports:
      - ``storage_dtype="fp8"``: dynamic per-row FP8 E4M3FN (``scale = max|row| / 448.0``)
      - ``storage_dtype="fp16" | "bf16" | "fp32"``: lossless floating-point compact storage
      - Strict owner buffer AND scale aliasing for ``num_kv_shared_layers``:
        ``compact_bufs[shared] is compact_bufs[owner]`` and
        ``compact_scales[shared] is compact_scales[owner]``, with no-op writes on shared layers
      - Soft-cap key-centering guard (``should_allow_key_centering``).
    """

    supports_paged: bool = False

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rot_dim: int | None = None,
        k_eq_v_layers: Sequence[bool] | None = None,
        layer_kv_owners: Sequence[int] | None = None,
        storage_dtype: str = "fp8",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        layer_softcaps: Sequence[float | None] | None = None,
    ) -> None:
        if num_layers < 1 or n_kv_heads < 1 or head_dim < 2 or max_seq_len < 1:
            raise ValueError(
                f"invalid StaticGemma4CompactKVCache geometry: layers={num_layers}, "
                f"kv_heads={n_kv_heads}, head_dim={head_dim}, max_seq_len={max_seq_len}"
            )
        storage_key = str(storage_dtype).lower()
        if storage_key not in ("fp8", "fp16", "bf16", "fp32"):
            raise ValueError(
                f"storage_dtype must be 'fp8', 'fp16', 'bf16', or 'fp32', got {storage_dtype!r}"
            )

        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.rot_dim = int(rot_dim) if rot_dim is not None else (self.head_dim // 4)
        if self.rot_dim <= 0 or self.rot_dim > self.head_dim:
            raise ValueError(
                f"rot_dim must be in (0, head_dim], got rot_dim={self.rot_dim}, head_dim={self.head_dim}"
            )
        self.unrot_dim = self.head_dim - self.rot_dim
        self.compact_dim = self.head_dim + self.rot_dim
        self.storage_dtype = storage_key
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        if k_eq_v_layers is not None:
            if len(k_eq_v_layers) != self.num_layers:
                raise ValueError(
                    f"k_eq_v_layers length {len(k_eq_v_layers)} != num_layers {self.num_layers}"
                )
            self.k_eq_v_layers: list[bool] = [bool(v) for v in k_eq_v_layers]
        else:
            self.k_eq_v_layers = [True] * self.num_layers

        if layer_kv_owners is not None:
            if len(layer_kv_owners) != self.num_layers:
                raise ValueError(
                    f"layer_kv_owners length {len(layer_kv_owners)} != num_layers {self.num_layers}"
                )
            owners = [int(o) for o in layer_kv_owners]
            for idx, owner in enumerate(owners):
                if owner < 0 or owner > idx:
                    raise ValueError(
                        f"invalid owner {owner} for layer {idx} (must satisfy 0 <= owner <= layer)"
                    )
                # Flatten any chained owner references so owner always owns its own storage.
                while owners[owner] != owner:
                    owner = owners[owner]
                owners[idx] = owner
            self.layer_kv_owners: list[int] = owners
        else:
            self.layer_kv_owners = list(range(self.num_layers))

        if layer_softcaps is not None:
            if len(layer_softcaps) != self.num_layers:
                raise ValueError(
                    f"layer_softcaps length {len(layer_softcaps)} != num_layers {self.num_layers}"
                )
            self.layer_softcaps: list[float | None] = [
                (float(sc) if sc is not None else None) for sc in layer_softcaps
            ]
        else:
            self.layer_softcaps = [None] * self.num_layers
        self.layer_allow_key_centering: list[bool] = [
            should_allow_key_centering(sc) for sc in self.layer_softcaps
        ]

        buf_torch_dtype = {
            "fp8": torch.uint8,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[self.storage_dtype]
        self._buf_torch_dtype = buf_torch_dtype

        self.compact_bufs: list[torch.Tensor] = []
        self.compact_scales: list[torch.Tensor] = []
        for idx in range(self.num_layers):
            owner = self.layer_kv_owners[idx]
            if owner == idx:
                row_dim = self.compact_dim if self.k_eq_v_layers[idx] else (2 * self.head_dim)
                buf = torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, row_dim),
                    dtype=buf_torch_dtype,
                    device=self.device,
                )
                scales = torch.ones(
                    (1, self.n_kv_heads, self.max_seq_len),
                    dtype=torch.float32,
                    device=self.device,
                )
                self.compact_bufs.append(buf)
                self.compact_scales.append(scales)
            else:
                # Strict owner buffer and scale aliasing (prevents uninitialized scale reads).
                self.compact_bufs.append(self.compact_bufs[owner])
                self.compact_scales.append(self.compact_scales[owner])

        self.arange_t: torch.Tensor = torch.arange(
            self.max_seq_len, dtype=torch.long, device=self.device
        )

    @property
    def supports_cuda_graph(self) -> bool:
        return self.device.type == "cuda" and self.storage_dtype == "fp8" and all(self.k_eq_v_layers)

    def is_shared_layer(self, layer_idx: int) -> bool:
        return self.layer_kv_owners[layer_idx] != layer_idx

    def allow_key_centering(self, layer_idx: int, softcap: float | None = None) -> bool:
        return self.layer_allow_key_centering[layer_idx] and should_allow_key_centering(softcap)

    def reset(self) -> None:
        self.seq_len = 0

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(new_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def compact_range(self, start_pos: int, path_indices: list[int] | tuple[int, ...]) -> None:
        """Compact accepted topological tree KV slots on owned layers only."""
        s0 = int(start_pos)
        n_keep = len(path_indices)
        if n_keep > 0 and list(path_indices) != list(range(n_keep)):
            for dst_i, src_i in enumerate(path_indices):
                if dst_i != src_i:
                    d_slot = s0 + dst_i
                    s_slot = s0 + int(src_i)
                    for idx in range(self.num_layers):
                        if self.layer_kv_owners[idx] != idx:
                            continue
                        self.compact_bufs[idx][:, :, d_slot, :].copy_(
                            self.compact_bufs[idx][:, :, s_slot, :]
                        )
                        self.compact_scales[idx][:, :, d_slot].copy_(
                            self.compact_scales[idx][:, :, s_slot]
                        )
        self.crop(s0 + n_keep)

    def _pack_row(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.k_eq_v_layers[layer_idx]:
            return torch.cat((k, v[..., : self.rot_dim]), dim=-1)
        return torch.cat((k, v), dim=-1)

    def _reconstruct_kv(
        self,
        layer_idx: int,
        end_pos: int,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf_slice = self.compact_bufs[layer_idx][:, :, :end_pos, :]
        if self.storage_dtype == "fp8":
            sc_slice = self.compact_scales[layer_idx][:, :, :end_pos]
            row = fp8_e4m3_dynamic_row_dequantize(buf_slice, sc_slice).to(dtype=out_dtype)
        else:
            row = buf_slice.to(dtype=out_dtype)
        k_full = row[..., : self.head_dim]
        if self.k_eq_v_layers[layer_idx]:
            v_rot = row[..., self.head_dim : self.head_dim + self.rot_dim]
            v_unrot = row[..., self.rot_dim : self.head_dim]
            v_full = torch.cat((v_rot, v_unrot), dim=-1)
        else:
            v_full = row[..., self.head_dim : 2 * self.head_dim]
        return k_full, v_full

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        if self.is_shared_layer(layer_idx):
            return
        m = int(k.shape[2])
        end_pos = int(start_pos) + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"KV write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )
        if self.storage_dtype == "fp8" and self.k_eq_v_layers[layer_idx]:
            _ops_kv.gemma4_compact_fp8_pack(
                k,
                v,
                self.compact_bufs[layer_idx],
                self.compact_scales[layer_idx],
                int(start_pos),
                self.rot_dim,
            )
            return
        row = self._pack_row(layer_idx, k, v)
        if self.storage_dtype == "fp8":
            q_u8, scales = fp8_e4m3_dynamic_row_quantize(row)
            self.compact_bufs[layer_idx][:, :, start_pos:end_pos, :] = q_u8
            self.compact_scales[layer_idx][:, :, start_pos:end_pos] = scales
        else:
            self.compact_bufs[layer_idx][:, :, start_pos:end_pos, :] = row.to(
                dtype=self._buf_torch_dtype
            )

    def write_m_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_vec: torch.Tensor,
    ) -> None:
        """Graph-safe M>=1 compact KV write (no-op on shared layers)."""
        if self.is_shared_layer(layer_idx):
            return
        if self.storage_dtype == "fp8" and self.k_eq_v_layers[layer_idx]:
            _ops_kv.gemma4_compact_fp8_pack(
                k,
                v,
                self.compact_bufs[layer_idx],
                self.compact_scales[layer_idx],
                pos_vec,
                self.rot_dim,
            )
            return
        pos_idx = pos_vec.to(device=self.device, dtype=torch.long).reshape(-1)
        row = self._pack_row(layer_idx, k, v)
        if self.storage_dtype == "fp8":
            q_u8, scales = fp8_e4m3_dynamic_row_quantize(row)
            self.compact_bufs[layer_idx].index_copy_(2, pos_idx, q_u8)
            self.compact_scales[layer_idx].index_copy_(2, pos_idx, scales)
        else:
            self.compact_bufs[layer_idx].index_copy_(
                2, pos_idx, row.to(dtype=self._buf_torch_dtype)
            )

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        self.write_m_graph(layer_idx, k, v, pos_t)

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        m = int(q.shape[2])
        end_pos = int(start_pos) + m
        eff_softcap = softcap if softcap is not None else self.layer_softcaps[layer_idx]
        if self.storage_dtype == "fp8" and self.k_eq_v_layers[layer_idx]:
            pos_t = torch.tensor([int(start_pos)], dtype=torch.int64, device=q.device)
            return _ops_kv.gemma4_compact_fp8_decode_attn(
                q,
                self.compact_bufs[layer_idx],
                self.compact_scales[layer_idx],
                end_pos,
                self.rot_dim,
                float(scaling),
                attn_softcap=float(eff_softcap) if eff_softcap is not None else 0.0,
                sliding_window=int(sliding_window) if sliding_window is not None else 0,
                pos_tensor=pos_t,
            )
        k_full, v_full = self._reconstruct_kv(layer_idx, end_pos, out_dtype=q.dtype)
        return _sdpa_attend_range(
            q,
            k_full,
            v_full,
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=eff_softcap,
        )

    def attend_m_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        pos_vec: torch.Tensor,
        seq_len_t: torch.Tensor,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        eff_softcap = softcap if softcap is not None else self.layer_softcaps[layer_idx]
        if self.storage_dtype == "fp8" and self.k_eq_v_layers[layer_idx]:
            return _ops_kv.gemma4_compact_fp8_decode_attn(
                q,
                self.compact_bufs[layer_idx],
                self.compact_scales[layer_idx],
                seq_len_t,
                self.rot_dim,
                float(scaling),
                attn_softcap=float(eff_softcap) if eff_softcap is not None else 0.0,
                sliding_window=int(sliding_window) if sliding_window is not None else 0,
                pos_tensor=pos_vec,
            )
        end_pos = int(seq_len_t.reshape(-1)[0].item()) if isinstance(seq_len_t, torch.Tensor) else int(seq_len_t)
        start_pos = int(pos_vec.reshape(-1)[0].item()) if isinstance(pos_vec, torch.Tensor) else int(pos_vec)
        k_full, v_full = self._reconstruct_kv(layer_idx, max(end_pos, start_pos + int(q.shape[2])), out_dtype=q.dtype)
        return _sdpa_attend_range(
            q,
            k_full,
            v_full,
            start_pos=start_pos,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=eff_softcap,
        )

    def memory_stats(self) -> dict[str, Any]:
        seen_bufs: set[int] = set()
        seen_scales: set[int] = set()
        compact_bytes = 0
        owned_layers = 0
        shared_layers = 0
        for idx in range(self.num_layers):
            if self.layer_kv_owners[idx] == idx:
                owned_layers += 1
            else:
                shared_layers += 1
            buf = self.compact_bufs[idx]
            if id(buf) not in seen_bufs:
                seen_bufs.add(id(buf))
                compact_bytes += int(buf.numel() * buf.element_size())
            if self.storage_dtype == "fp8":
                sc = self.compact_scales[idx]
                if id(sc) not in seen_scales:
                    seen_scales.add(id(sc))
                    compact_bytes += int(sc.numel() * sc.element_size())
        fp16_bytes = self.num_layers * 2 * self.n_kv_heads * self.max_seq_len * self.head_dim * 2
        ratio = (fp16_bytes / compact_bytes) if compact_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compact_bytes": compact_bytes,
            "compression_ratio": ratio,
            "head_dim": self.head_dim,
            "rot_dim": self.rot_dim,
            "compact_dim": self.compact_dim,
            "storage_dtype": self.storage_dtype,
            "owned_layers": owned_layers,
            "shared_layers": shared_layers,
        }


__all__ = [
    "KVCacheProtocol",
    "LoopVQLoopKVCache",
    "PagePoolProtocol",
    "PagedR4KVCache",
    "ResidualQuantLoopKVCache",
    "StaticE8KVCache",
    "StaticFP16KVCache",
    "StaticGemma4CompactKVCache",
    "StaticKVarNKVCache",
    "StaticR4KVCache",
    "apply_rope_split_half",
    "carrier_kv_recurrence_dots",
    "dual_residual_dequantize_q",
    "dual_residual_quantize_q",
    "fp8_e4m3_dynamic_row_dequantize",
    "fp8_e4m3_dynamic_row_quantize",
    "loopvq_decode_torch",
    "loopvq_encode_torch",
    "loopvq_fit_codebook",
    "loopvq_init_codebook",
    "resolve_kv_shared_layer_owners",
    "should_allow_key_centering",
]
