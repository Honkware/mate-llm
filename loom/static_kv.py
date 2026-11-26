"""Pre-allocated CUDA-Graph-safe static KV caches for loom (FP16, E8, R4KV, KVarN)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import cuda_ext
from ._hadamard import _fwht_last_dim, _get_hadamard_mat, _next_pow2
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


def _fwht_last_dim_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal FWHT along the last power-of-2 dimension (pure PyTorch helper for prefill)."""
    return _fwht_last_dim(x.to(torch.float32))


class StaticR4KVCache:
    """Pre-allocated CUDA-Graph-safe FWHT-rotated group-32 INT4/INT2 KV cache (R4KV).

    Rates:
      - ``r4v4`` (4b K / 4b V, 4.5 bpc, 3.56x compression vs FP16)
      - ``r4v2`` (4b K / 2b V, 3.5 bpc, 4.57x compression vs FP16)
      - ``r2v2`` (2b K / 2b V, 2.5 bpc, 6.40x compression vs FP16)
    """

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rate: str = "r4v4",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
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

        padded_dim = 64
        while padded_dim < self.head_dim:
            padded_dim <<= 1
        if padded_dim not in (64, 128, 256, 512):
            raise ValueError(f"StaticR4KVCache requires head_dim <= 512, got {head_dim}")
        self.padded_dim = padded_dim
        self.n_groups = padded_dim // 32
        self.k_bpt = (padded_dim * self.k_bits) // 8
        self.v_bpt = (padded_dim * self.v_bits) // 8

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
        self._use_cuda = bool(self.device.type == "cuda" and cuda_ext.is_available())
        self.supports_cuda_graph = self._use_cuda
        self._scratch_by_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._prefill_fast_kv: tuple[int, int, torch.Tensor, torch.Tensor] | None = None

    def reset(self) -> None:
        self.seq_len = 0
        self._prefill_fast_kv = None

    def crop(self, new_len: int) -> None:
        if new_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(new_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(new_len)))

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
                max_splits = max(1, min(128, (sm_count * 2) // max(1, self.n_kv_heads)))
            else:
                max_splits = max(1, min(128, (sm_count * 4) // max(1, self.n_kv_heads)))
        entry = self._scratch_by_q.get(n_q_heads)
        if entry is None:
            p_out = torch.empty((1, n_q_heads, max_splits, self.padded_dim), dtype=torch.float32, device=self.device)
            p_m = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            p_l = torch.empty((1, n_q_heads, max_splits), dtype=torch.float32, device=self.device)
            entry = (p_out, p_m, p_l)
            self._scratch_by_q[n_q_heads] = entry
        return max_splits, entry[0], entry[1], entry[2]

    def write_range(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> None:
        if self._use_cuda:
            cuda_ext.r4_pack_range(
                k, v,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                start_pos, self.k_bits, self.v_bits,
            )
            if start_pos == 0:
                self._prefill_fast_kv = (layer_idx, int(k.shape[2]), k, v)
            else:
                self._prefill_fast_kv = None
            return
        raise RuntimeError("StaticR4KVCache requires CUDA extension")

    def write_range_sliding(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> None:
        """Pack the latest <= max_seq_len tokens from [1, H_kv, m, D] into ring-buffer slots."""
        if not self._use_cuda:
            raise RuntimeError("StaticR4KVCache requires CUDA extension")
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
        cuda_ext.r4_pack_range(
            k_tail[:, :, :first, :].contiguous(),
            v_tail[:, :, :first, :].contiguous(),
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            pos0, self.k_bits, self.v_bits,
        )
        if first < take:
            cuda_ext.r4_pack_range(
                k_tail[:, :, first:, :].contiguous(),
                v_tail[:, :, first:, :].contiguous(),
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                0, self.k_bits, self.v_bits,
            )
        self._prefill_fast_kv = None

    def _unpack_packed(self, p: torch.Tensor, sc_h: torch.Tensor, bits: int) -> torch.Tensor:
        length = int(p.shape[2])
        sc = sc_h.to(torch.float32)
        if bits == 4:
            lo = (p & 0x0F).to(torch.float32) - 8.0
            hi = ((p >> 4) & 0x0F).to(torch.float32) - 8.0
            vals = torch.stack((lo, hi), dim=-1).reshape(1, self.n_kv_heads, length, self.n_groups, 32)
        else:
            b0 = (p & 0x03).to(torch.float32) - 1.5
            b1 = ((p >> 2) & 0x03).to(torch.float32) - 1.5
            b2 = ((p >> 4) & 0x03).to(torch.float32) - 1.5
            b3 = ((p >> 6) & 0x03).to(torch.float32) - 1.5
            vals = torch.stack((b0, b1, b2, b3), dim=-1).reshape(1, self.n_kv_heads, length, self.n_groups, 32)
        rot = (vals * sc.unsqueeze(-1)).reshape(1, self.n_kv_heads, length, self.padded_dim)
        if self.padded_dim == 512:
            unrot = _fwht_last_dim_torch(rot.reshape(1, self.n_kv_heads, length, 2, 256)).reshape(
                1, self.n_kv_heads, length, 512
            )
            return unrot[..., : self.head_dim]
        return _fwht_last_dim_torch(rot)[..., : self.head_dim]

    def _unpack_prefix(self, packed: torch.Tensor, scales: torch.Tensor, length: int, bits: int) -> torch.Tensor:
        return self._unpack_packed(packed[:, :, :length, :], scales[:, :, :length, :], bits)

    def unpack_slots(self, layer_idx: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kp = self.k_packed[layer_idx].index_select(2, slot_indices)
        ks = self.k_scales[layer_idx].index_select(2, slot_indices)
        vp = self.v_packed[layer_idx].index_select(2, slot_indices)
        vs = self.v_scales[layer_idx].index_select(2, slot_indices)
        return self._unpack_packed(kp, ks, self.k_bits), self._unpack_packed(vp, vs, self.v_bits)

    def attend_range(
        self,
        layer_idx: int,
        q: torch.Tensor,
        start_pos: int,
        scaling: float,
        sliding_window: int | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        del sliding_window, softcap
        m = int(q.shape[2])
        end_pos = start_pos + m
        if self._prefill_fast_kv is not None and self._prefill_fast_kv[0] == layer_idx and start_pos == 0:
            _, _, k_full, v_full = self._prefill_fast_kv
            self._prefill_fast_kv = None
        elif self.device.type == "cuda" and cuda_ext.is_available():
            k_full, v_full = cuda_ext.r4_unpack_range(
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
        else:
            k_full = self._unpack_prefix(self.k_packed[layer_idx], self.k_scales[layer_idx], end_pos, self.k_bits).to(q.dtype)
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        n_q_heads = int(q_raw.shape[2])
        q_nw = q_norm_params[0] if q_norm_params is not None else None
        k_nw = k_norm_params[0] if k_norm_params is not None else None
        norm_eps = q_norm_params[1] if q_norm_params is not None else (k_norm_params[1] if k_norm_params is not None else 1e-6)
        weight_offset = q_norm_params[2] if q_norm_params is not None else (k_norm_params[2] if k_norm_params is not None else 0.0)
        q_rot_4d = cuda_ext.qk_norm_rope_r4_pack(
            q_raw.contiguous(), k_raw.contiguous(), v_raw.contiguous(),
            q_nw, k_nw, cos_cache, sin_cache, pos_t,
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            self.k_bits, self.v_bits, norm_eps=norm_eps, weight_offset=weight_offset,
            rotate_q=True, v_norm_eps=float(v_norm_eps),
        )
        max_splits, p_out, p_m, p_l = self._ensure_scratch(n_q_heads)
        q_for_attn = q_rot_4d[:, :, 0, :].contiguous()
        if o_signs is not None:
            if o_quant_i8:
                sub_d = self.padded_dim if o_subspace_dim is None else int(o_subspace_dim)
                n_groups = (n_q_heads * self.padded_dim) // sub_d
                o_i8 = torch.empty((1, 1, n_q_heads * self.padded_dim), dtype=torch.int8, device=self.device)
                o_sc = torch.empty((1, 1, n_groups), dtype=torch.float32, device=self.device)
                cuda_ext.r4kv_decode_attn(
                    q_for_attn,
                    self.k_packed[layer_idx], self.k_scales[layer_idx],
                    self.v_packed[layer_idx], self.v_scales[layer_idx],
                    seq_len_t, self.k_bits, self.v_bits, float(scaling),
                    q_is_rotated=True,
                    partial_out=p_out, partial_m=p_m, partial_l=p_l,
                    seq_len_hint=self.max_seq_len, max_splits=max_splits,
                    o_signs=o_signs, out_i8=o_i8, out_sc=o_sc,
                    attn_gate=attn_gate,
                )
                return o_i8, o_sc
            out = cuda_ext.r4kv_decode_attn(
                q_for_attn,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                seq_len_t, self.k_bits, self.v_bits, float(scaling),
                q_is_rotated=True,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=self.max_seq_len, max_splits=max_splits,
                o_signs=o_signs,
                attn_gate=attn_gate,
            )
            return out.view(1, 1, n_q_heads * self.padded_dim)
        out = cuda_ext.r4kv_decode_attn(
            q_for_attn,
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            seq_len_t, self.k_bits, self.v_bits, float(scaling),
            q_is_rotated=True,
            partial_out=p_out, partial_m=p_m, partial_l=p_l,
            seq_len_hint=self.max_seq_len, max_splits=max_splits,
            attn_gate=attn_gate,
        )
        res = out[:, :, : self.head_dim].unsqueeze(2)
        return res if keep_f32 else res.to(dtype=q_raw.dtype)

    def write_m_graph(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, pos_t: torch.Tensor) -> None:
        if k.device.type == "cuda" and cuda_ext.is_available():
            # CUDA-Graph-safe path: zero host sync via qk_norm_rope_r4_pack with empty cos/sin
            k_bshd = k.transpose(1, 2).contiguous()
            v_bshd = v.transpose(1, 2).contiguous()
            empty_cs = torch.empty((0,), dtype=k.dtype, device=k.device)
            cuda_ext.qk_norm_rope_r4_pack(
                k_bshd, k_bshd, v_bshd,
                None, None, empty_cs, empty_cs, pos_t,
                self.k_packed[layer_idx], self.k_scales[layer_idx],
                self.v_packed[layer_idx], self.v_scales[layer_idx],
                self.k_bits, self.v_bits, rotate_q=False,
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
    ) -> torch.Tensor:
        del pos_t, sliding_window, softcap
        n_q_heads = int(q.shape[1])
        max_splits, p_out, p_m, p_l = self._ensure_scratch(n_q_heads)
        q_in = q[:, :, 0, :].to(torch.float32).contiguous()
        out = cuda_ext.r4kv_decode_attn(
            q_in,
            self.k_packed[layer_idx], self.k_scales[layer_idx],
            self.v_packed[layer_idx], self.v_scales[layer_idx],
            seq_len_t, self.k_bits, self.v_bits, float(scaling),
            q_is_rotated=False,
            partial_out=p_out, partial_m=p_m, partial_l=p_l,
            seq_len_hint=self.max_seq_len, max_splits=max_splits,
        )
        return out[:, :, : self.head_dim].unsqueeze(2).to(dtype=q.dtype)

    def memory_stats(self) -> dict[str, Any]:
        fp16_bytes = self.num_layers * 2 * self.n_kv_heads * self.seq_len * self.head_dim * 2
        per_tok = self.k_bpt + self.v_bpt + 2 * self.n_groups * 2
        comp_bytes = self.num_layers * self.n_kv_heads * self.seq_len * per_tok
        ratio = (fp16_bytes / comp_bytes) if comp_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": comp_bytes,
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


__all__ = [
    "StaticE8KVCache",
    "StaticFP16KVCache",
    "StaticKVarNKVCache",
    "StaticR4KVCache",
]
