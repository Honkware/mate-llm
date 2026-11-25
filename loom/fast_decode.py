"""Zero-Python-overhead CUDA-Graph static decode engine for loom.

Captures the entire M=1 autoregressive transformer decode step (embedding,
all decoder layers with RoPE and static FP16 or compressed 8D E8 KV cache,
final RMSNorm, lm_head, and greedy argmax) into a single torch.cuda.CUDAGraph,
plus fast M=1..8 batched verification for speculative decoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from .e8_kv import (
    E8_RATE_CONFIGS,
    E8LatticeKVCache,
    E8RateConfig,
    _e8_bytes_per_vec,
    _get_e8_hadamard,
    _rotate_forward,
    _rotate_inverse,
)
from .hf_cache import _infer_model_device
from .kv_cache import _next_pow2
from .server import _is_eos, _sample_next_token
from .speculative import SuffixSpeculator, _logits_to_probs


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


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


@dataclass(slots=True)
class _ExtractedLayer:
    input_layernorm: nn.Module
    post_attention_layernorm: nn.Module
    pre_feedforward_layernorm: nn.Module | None
    post_feedforward_layernorm: nn.Module | None
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    o_proj: nn.Module
    q_norm: nn.Module | None
    k_norm: nn.Module | None
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module
    act_fn: Any
    num_heads: int
    num_kv_heads: int
    head_dim: int
    attn_out_dim: int
    scaling: float
    sliding_window: int | None
    attn_softcap: float | None
    has_gemma_norms: bool
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor


def _infer_layer_geometry(
    attn: Any,
    config: Any,
) -> tuple[int, int, int] | None:
    head_dim = getattr(attn, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0:
        cfg_hd = getattr(config, "head_dim", None) if config is not None else None
        if isinstance(cfg_hd, int) and cfg_hd > 0:
            head_dim = cfg_hd
        elif config is not None:
            h_sz = getattr(config, "hidden_size", None)
            n_h = getattr(config, "num_attention_heads", None)
            if isinstance(h_sz, int) and isinstance(n_h, int) and n_h > 0:
                head_dim = h_sz // n_h
    if not isinstance(head_dim, int) or head_dim <= 0:
        return None

    q_out = getattr(attn.q_proj, "out_features", None)
    k_out = getattr(attn.k_proj, "out_features", None)
    if isinstance(q_out, int) and q_out > 0 and q_out % head_dim == 0:
        num_heads = q_out // head_dim
    else:
        num_heads = getattr(config, "num_attention_heads", 0) if config is not None else 0

    if isinstance(k_out, int) and k_out > 0 and k_out % head_dim == 0:
        num_kv_heads = k_out // head_dim
    else:
        num_kv_heads = (
            getattr(config, "num_key_value_heads", num_heads) if config is not None else num_heads
        )

    if (
        not isinstance(num_heads, int)
        or not isinstance(num_kv_heads, int)
        or num_heads <= 0
        or num_kv_heads <= 0
        or num_heads % num_kv_heads != 0
    ):
        return None
    return num_heads, num_kv_heads, head_dim


def is_supported_model(model: Any) -> bool:
    """Return True if model matches a standard HF causal decoder stack supported by FastDecodeRunner."""
    if model is None:
        return False
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if backbone is None or not callable(lm_head):
        return False

    embed_tokens = getattr(backbone, "embed_tokens", None)
    layers = getattr(backbone, "layers", None)
    norm = getattr(backbone, "norm", None)
    if not callable(embed_tokens) or not callable(norm):
        return False
    if layers is None:
        return False
    try:
        n_layers = len(layers)
    except TypeError:
        return False
    if n_layers < 1:
        return False

    backbone_rotary = getattr(backbone, "rotary_emb", None)
    config = getattr(model, "config", None)
    ref_kv_geom: tuple[int, int] | None = None

    for layer in layers:
        in_norm = getattr(layer, "input_layernorm", None)
        post_norm = getattr(layer, "post_attention_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if not (callable(in_norm) and callable(post_norm) and attn is not None and mlp is not None):
            return False

        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if not callable(getattr(attn, proj_name, None)):
                return False
        for mlp_name in ("gate_proj", "up_proj", "down_proj", "act_fn"):
            if not callable(getattr(mlp, mlp_name, None)):
                return False

        rotary = backbone_rotary if backbone_rotary is not None else getattr(attn, "rotary_emb", None)
        if not callable(rotary):
            return False

        geom = _infer_layer_geometry(attn, config)
        if geom is None:
            return False
        _, n_kv_heads, head_dim = geom
        if ref_kv_geom is None:
            ref_kv_geom = (n_kv_heads, head_dim)
        elif ref_kv_geom != (n_kv_heads, head_dim):
            return False

    return True


def _rotary_accepts_layer_type(rotary_emb: Any) -> bool:
    fn = rotary_emb.forward if hasattr(rotary_emb, "forward") else rotary_emb
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "layer_type" in params


def _precompute_rope_tables(
    rotary_emb: Any,
    max_seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dummy_x = torch.empty((1, 1, head_dim), dtype=dtype, device=device)
    pos_ids = torch.arange(max_seq_len, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        if layer_type is not None and _rotary_accepts_layer_type(rotary_emb):
            cos, sin = rotary_emb(dummy_x, pos_ids, layer_type=layer_type)
        else:
            cos, sin = rotary_emb(dummy_x, pos_ids)
    cos_cache = cos.squeeze(0).to(device=device, dtype=dtype).contiguous()
    sin_cache = sin.squeeze(0).to(device=device, dtype=dtype).contiguous()
    return cos_cache, sin_cache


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

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        """Graph-safe M=1 KV write using in-place index_copy_ with zero host sync."""
        self.k_bufs[layer_idx].index_copy_(2, pos_t, k)
        self.v_bufs[layer_idx].index_copy_(2, pos_t, v)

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
        del seq_len_t
        k_buf = self.k_bufs[layer_idx]
        v_buf = self.v_bufs[layer_idx]
        mask = self.arange_t <= pos_t
        if sliding_window is not None:
            mask = mask & (self.arange_t > (pos_t - sliding_window))
        attn_mask = mask.view(1, 1, 1, self.max_seq_len)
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
            _get_e8_hadamard(self.padded_dim, self.device)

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

    def write_m1_graph(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_t: torch.Tensor,
    ) -> None:
        """Graph-safe M=1 compressed E8 write using GPU pos tensor (zero host sync on CUDA)."""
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

    def _cuda_e8_attend_m1(
        self,
        layer_idx: int,
        q: torch.Tensor,
        seq_len_t: torch.Tensor | int,
        scaling: float,
    ) -> torch.Tensor:
        n_q_heads = int(q.shape[1])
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
        """Graph-safe M=1 compressed E8 attention (zero host sync on CUDA)."""
        del pos_t
        if self._use_cuda_e8 and sliding_window is None and softcap is None:
            return self._cuda_e8_attend_m1(layer_idx, q, seq_len_t, scaling)

        seq_len_int = int(seq_len_t.item())
        return self.attend_range(
            layer_idx,
            q,
            start_pos=seq_len_int - 1,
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
        layer = self._layers[layer_idx]
        layer.seq_len = total_len
        layer._comp_len = total_len

        if m == 1 and sliding_window is None and softcap is None:
            if self._use_cuda_e8:
                return self._cuda_e8_attend_m1(layer_idx, q, total_len, scaling)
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


class FastDecodeRunner:
    """Static-graph transformer decode engine with FP16 or compressed E8 KV cache.

    Eliminates per-token Python/HF dispatch overhead by capturing the full M=1
    decode forward pass into a single torch.cuda.CUDAGraph on CUDA GPUs, while
    also exposing fast M=1..8 batched verification for speculative decoding.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any = None,
        max_seq_len: int = 4096,
        kv_mode: str = "e8",
        e8_rate: str = "3.375",
        e8_rate_k: str | None = None,
        e8_rate_v: str | None = None,
        use_cuda_graph: bool = True,
        seed: int = 0,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if kv_mode not in ("e8", "fp16"):
            raise ValueError(f"kv_mode must be 'e8' or 'fp16', got {kv_mode!r}")
        if not is_supported_model(model):
            raise ValueError(
                f"model of type {type(model).__name__} is not supported by FastDecodeRunner "
                "(expected standard decoder stack with model.embed_tokens, model.layers, "
                "model.norm, rotary_emb, and lm_head)"
            )

        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.e8_rate = e8_rate
        self.e8_rate_k = e8_rate_k
        self.e8_rate_v = e8_rate_v
        self.seed = int(seed)

        backbone = model.model
        self._embed_tokens: nn.Module = backbone.embed_tokens
        self._norm: nn.Module = backbone.norm
        self._lm_head: nn.Module = model.lm_head

        embed_w = getattr(self._embed_tokens, "weight", None)
        if isinstance(embed_w, torch.Tensor):
            self.device = embed_w.device
            self.dtype = embed_w.dtype
        else:
            self.device = _infer_model_device(model)
            self.dtype = torch.float32

        config = getattr(model, "config", None)
        self._final_logit_softcapping: float | None = None
        if config is not None:
            fls = getattr(config, "final_logit_softcapping", None)
            if fls is not None:
                self._final_logit_softcapping = float(fls)

        backbone_rotary = getattr(backbone, "rotary_emb", None)
        layer_types = getattr(config, "layer_types", None) if config is not None else None
        rope_cache_by_key: dict[tuple[int, str | None], tuple[torch.Tensor, torch.Tensor]] = {}

        extracted_layers: list[_ExtractedLayer] = []
        n_kv_heads_ref = 0
        head_dim_ref = 0
        any_layer_special_attn = False

        for idx, layer in enumerate(backbone.layers):
            attn = layer.self_attn
            mlp = layer.mlp
            geom = _infer_layer_geometry(attn, config)
            assert geom is not None
            num_heads, num_kv_heads, head_dim = geom
            if idx == 0:
                n_kv_heads_ref = num_kv_heads
                head_dim_ref = head_dim

            rotary = (
                backbone_rotary
                if backbone_rotary is not None
                else getattr(attn, "rotary_emb")
            )
            ltype: str | None = None
            if (
                isinstance(layer_types, (list, tuple))
                and idx < len(layer_types)
                and _rotary_accepts_layer_type(rotary)
            ):
                ltype = str(layer_types[idx])

            rope_key = (id(rotary), ltype)
            rope_pair = rope_cache_by_key.get(rope_key)
            if rope_pair is None:
                rope_pair = _precompute_rope_tables(
                    rotary,
                    max_seq_len=self.max_seq_len,
                    head_dim=head_dim,
                    dtype=self.dtype,
                    device=self.device,
                    layer_type=ltype,
                )
                rope_cache_by_key[rope_key] = rope_pair
            cos_cache, sin_cache = rope_pair

            raw_scaling = getattr(attn, "scaling", None)
            scaling = (
                float(raw_scaling)
                if isinstance(raw_scaling, (int, float))
                else (1.0 / math.sqrt(float(head_dim)))
            )

            sliding_window = getattr(attn, "sliding_window", None)
            if sliding_window is not None:
                sliding_window = int(sliding_window)

            attn_softcap = getattr(attn, "attn_logit_softcapping", None)
            if attn_softcap is None and config is not None:
                attn_softcap = getattr(config, "attn_logit_softcapping", None)
            if attn_softcap is not None:
                attn_softcap = float(attn_softcap)

            if sliding_window is not None or attn_softcap is not None:
                any_layer_special_attn = True

            pre_ffn_norm = getattr(layer, "pre_feedforward_layernorm", None)
            post_ffn_norm = getattr(layer, "post_feedforward_layernorm", None)
            has_gemma_norms = callable(pre_ffn_norm) and callable(post_ffn_norm)

            extracted_layers.append(
                _ExtractedLayer(
                    input_layernorm=layer.input_layernorm,
                    post_attention_layernorm=layer.post_attention_layernorm,
                    pre_feedforward_layernorm=pre_ffn_norm if has_gemma_norms else None,
                    post_feedforward_layernorm=post_ffn_norm if has_gemma_norms else None,
                    q_proj=attn.q_proj,
                    k_proj=attn.k_proj,
                    v_proj=attn.v_proj,
                    o_proj=attn.o_proj,
                    q_norm=getattr(attn, "q_norm", None),
                    k_norm=getattr(attn, "k_norm", None),
                    gate_proj=mlp.gate_proj,
                    up_proj=mlp.up_proj,
                    down_proj=mlp.down_proj,
                    act_fn=mlp.act_fn,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    attn_out_dim=num_heads * head_dim,
                    scaling=scaling,
                    sliding_window=sliding_window,
                    attn_softcap=attn_softcap,
                    has_gemma_norms=has_gemma_norms,
                    cos_cache=cos_cache,
                    sin_cache=sin_cache,
                )
            )

        self._layers: list[_ExtractedLayer] = extracted_layers
        self.num_layers = len(extracted_layers)
        self.n_kv_heads = n_kv_heads_ref
        self.head_dim = head_dim_ref

        if kv_mode == "fp16":
            self.kv_cache: StaticFP16KVCache | StaticE8KVCache = StaticFP16KVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            self.kv_cache = StaticE8KVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                rate=self.e8_rate,
                rate_k=self.e8_rate_k,
                rate_v=self.e8_rate_v,
                device=self.device,
                seed=self.seed,
            )

        # In E8 mode, sliding_window/softcap layers need dynamic reconstruction (not graph-safe).
        e8_graph_ok = (kv_mode != "e8") or (not any_layer_special_attn)
        self.use_cuda_graph = bool(
            use_cuda_graph
            and self.device.type == "cuda"
            and self.kv_cache.supports_cuda_graph
            and e8_graph_ok
        )

        # Static M=1 graph I/O buffers.
        self._static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_seq_len = torch.ones((1,), dtype=torch.long, device=self.device)
        self._static_logits: torch.Tensor | None = None
        self._static_next_token: torch.Tensor | None = None
        self._graph: Any = None
        self._graph_captured: bool = False

    @property
    def cuda_graph_active(self) -> bool:
        return self._graph_captured

    def reset_cache(self) -> None:
        """Reset KV cache sequence position without reallocating static buffers."""
        self.kv_cache.reset()

    def _forward_m1_step_body(
        self,
        token_id_2d: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._embed_tokens(token_id_2d)
        for idx, layer in enumerate(self._layers):
            residual = hidden
            h = layer.input_layernorm(hidden)

            q = layer.q_proj(h).view(1, 1, layer.num_heads, layer.head_dim)
            k = layer.k_proj(h).view(1, 1, layer.num_kv_heads, layer.head_dim)
            v = layer.v_proj(h).view(1, 1, layer.num_kv_heads, layer.head_dim)
            if layer.q_norm is not None:
                q = layer.q_norm(q)
            if layer.k_norm is not None:
                k = layer.k_norm(k)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            cos = layer.cos_cache.index_select(0, pos_t).view(1, 1, 1, layer.head_dim)
            sin = layer.sin_cache.index_select(0, pos_t).view(1, 1, 1, layer.head_dim)
            q, k = _apply_rope(q, k, cos, sin)

            self.kv_cache.write_m1_graph(idx, k, v, pos_t)
            attn_out = self.kv_cache.attend_m1_graph(
                idx,
                q,
                pos_t=pos_t,
                seq_len_t=seq_len_t,
                scaling=layer.scaling,
                sliding_window=layer.sliding_window,
                softcap=layer.attn_softcap,
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, 1, layer.attn_out_dim)
            attn_out = layer.o_proj(attn_out)

            if layer.has_gemma_norms:
                attn_out = layer.post_attention_layernorm(attn_out)
                hidden = residual + attn_out

                residual = hidden
                assert layer.pre_feedforward_layernorm is not None
                assert layer.post_feedforward_layernorm is not None
                h_mlp = layer.pre_feedforward_layernorm(hidden)
                mlp_out = layer.down_proj(
                    layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                )
                mlp_out = layer.post_feedforward_layernorm(mlp_out)
                hidden = residual + mlp_out
            else:
                hidden = residual + attn_out

                residual = hidden
                h_mlp = layer.post_attention_layernorm(hidden)
                mlp_out = layer.down_proj(
                    layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                )
                hidden = residual + mlp_out

        hidden = self._norm(hidden)
        logits = self._lm_head(hidden)[:, 0, :]
        if self._final_logit_softcapping is not None:
            cap = self._final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        next_token = torch.argmax(logits, dim=-1)
        return logits, next_token

    def _capture_m1_graph(self, pos: int) -> None:
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    _ = self._forward_m1_step_body(
                        self._static_token_id,
                        self._static_pos,
                        self._static_seq_len,
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.no_grad():
                logits, next_tok = self._forward_m1_step_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                )

        self._graph = graph
        self._static_logits = logits
        self._static_next_token = next_tok
        self._graph_captured = True

    def _load_static_token_id(self, token_id: torch.Tensor | int) -> None:
        if isinstance(token_id, int):
            self._static_token_id.fill_(token_id)
            return
        if token_id.numel() != 1:
            raise ValueError(
                f"decode_step_m1 expects a single token ID, got shape {tuple(token_id.shape)}"
            )
        src = token_id.view(1, 1)
        if src.dtype != torch.long:
            src = src.to(dtype=torch.long)
        self._static_token_id.copy_(src)

    def decode_step_m1(
        self,
        token_id: torch.Tensor | int,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a single M=1 decode step at slot `pos`, returning `(logits [1, V], next_token [1])`."""
        pos_i = int(pos)
        if pos_i < 0 or pos_i >= self.max_seq_len:
            raise ValueError(
                f"decode position {pos_i} out of bounds for max_seq_len={self.max_seq_len}"
            )

        self._load_static_token_id(token_id)
        if self.use_cuda_graph:
            if not self._graph_captured:
                self._capture_m1_graph(pos_i)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            assert self._graph is not None
            assert self._static_logits is not None and self._static_next_token is not None
            self._graph.replay()
            self.kv_cache.seq_len = pos_i + 1
            return self._static_logits, self._static_next_token

        self._static_pos.fill_(pos_i)
        self._static_seq_len.fill_(pos_i + 1)
        with torch.no_grad():
            logits, next_tok = self._forward_m1_step_body(
                self._static_token_id,
                self._static_pos,
                self._static_seq_len,
            )
        self.kv_cache.seq_len = pos_i + 1
        return logits, next_tok

    def _normalize_ids_2d(self, token_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
        if isinstance(token_ids, torch.Tensor):
            t = token_ids
            if t.ndim == 1:
                t = t.unsqueeze(0)
            if t.ndim != 2 or int(t.shape[0]) != 1:
                raise ValueError(
                    f"expected token_ids of shape [1, S] or [S], got {tuple(token_ids.shape)}"
                )
            return t.to(device=self.device, dtype=torch.long)
        return torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)

    def _forward_range(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        last_only: bool = False,
    ) -> torch.Tensor:
        ids_2d = self._normalize_ids_2d(token_ids)
        m = int(ids_2d.shape[1])
        if m < 1:
            raise ValueError("token_ids must be non-empty")
        end_pos = int(start_pos) + m
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"token range [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}"
            )

        with torch.no_grad():
            hidden = self._embed_tokens(ids_2d)
            for idx, layer in enumerate(self._layers):
                residual = hidden
                h = layer.input_layernorm(hidden)

                q = layer.q_proj(h).view(1, m, layer.num_heads, layer.head_dim)
                k = layer.k_proj(h).view(1, m, layer.num_kv_heads, layer.head_dim)
                v = layer.v_proj(h).view(1, m, layer.num_kv_heads, layer.head_dim)
                if layer.q_norm is not None:
                    q = layer.q_norm(q)
                if layer.k_norm is not None:
                    k = layer.k_norm(k)
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

                cos = layer.cos_cache[start_pos:end_pos].view(1, 1, m, layer.head_dim)
                sin = layer.sin_cache[start_pos:end_pos].view(1, 1, m, layer.head_dim)
                q, k = _apply_rope(q, k, cos, sin)

                self.kv_cache.write_range(idx, k, v, start_pos)
                attn_out = self.kv_cache.attend_range(
                    idx,
                    q,
                    start_pos=start_pos,
                    scaling=layer.scaling,
                    sliding_window=layer.sliding_window,
                    softcap=layer.attn_softcap,
                )
                attn_out = attn_out.transpose(1, 2).reshape(1, m, layer.attn_out_dim)
                attn_out = layer.o_proj(attn_out)

                if layer.has_gemma_norms:
                    attn_out = layer.post_attention_layernorm(attn_out)
                    hidden = residual + attn_out

                    residual = hidden
                    assert layer.pre_feedforward_layernorm is not None
                    assert layer.post_feedforward_layernorm is not None
                    h_mlp = layer.pre_feedforward_layernorm(hidden)
                    mlp_out = layer.down_proj(
                        layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                    )
                    mlp_out = layer.post_feedforward_layernorm(mlp_out)
                    hidden = residual + mlp_out
                else:
                    hidden = residual + attn_out

                    residual = hidden
                    h_mlp = layer.post_attention_layernorm(hidden)
                    mlp_out = layer.down_proj(
                        layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                    )
                    hidden = residual + mlp_out

            self.kv_cache.seq_len = end_pos
            if last_only:
                hidden = self._norm(hidden[:, -1:, :])
                logits = self._lm_head(hidden)[:, 0, :]
            else:
                hidden = self._norm(hidden)
                logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap = self._final_logit_softcapping
                logits = torch.tanh(logits / cap) * cap
            return logits

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Reset KV cache, prefill input_ids [1, P] into slots 0..P-1, return last-token logits [1, V]."""
        self.kv_cache.reset()
        return self._forward_range(input_ids, start_pos=0, last_only=True)

    def forward_tokens(self, token_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run batched forward for M >= 1 tokens at slots start_pos..start_pos+M-1, returning [1, M, V]."""
        return self._forward_range(token_ids, start_pos=int(start_pos), last_only=False)

    def _prepare_prompt_ids(
        self, prompt_or_ids: str | torch.Tensor | Sequence[int]
    ) -> torch.Tensor:
        if isinstance(prompt_or_ids, str):
            if self.tokenizer is None:
                raise ValueError("tokenizer is required when prompt_or_ids is a str")
            encoded = self.tokenizer(prompt_or_ids, return_tensors="pt")
            return self._normalize_ids_2d(encoded["input_ids"])
        return self._normalize_ids_2d(prompt_or_ids)

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def generate(
        self,
        prompt_or_ids: str | torch.Tensor | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        speculative: str | None = None,
        max_draft_tokens: int = 6,
    ) -> dict[str, Any]:
        """Generate up to max_new_tokens using CUDA-Graph M=1 decode and optional suffix speculation."""
        if speculative not in (None, "suffix"):
            raise ValueError(
                f"unsupported speculative mode {speculative!r}; expected None or 'suffix'"
            )
        if max_draft_tokens < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens}")

        if isinstance(stop, str):
            stop_seqs = [stop] if stop else []
        elif stop:
            stop_seqs = [s for s in stop if s]
        else:
            stop_seqs = []

        input_ids = self._prepare_prompt_ids(prompt_or_ids)
        prompt_tokens = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None

        if max_new_tokens <= 0:
            self.kv_cache.reset()
            return {
                "text": "",
                "token_ids": [],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 0,
                "elapsed_sec": 0.0,
                "prefill_ms": 0.0,
                "decode_ms": 0.0,
                "tok_per_sec": 0.0,
                "kv_compression_ratio": float(self.kv_cache.memory_stats()["compression_ratio"]),
                "cuda_graph_active": self._graph_captured,
                "speculative_stats": None,
            }

        self._sync_device()
        t_start = time.perf_counter()

        prefill_logits = self.prefill(input_ids)
        greedy = temperature <= 0.0
        if greedy:
            first_tok_t = torch.argmax(prefill_logits[0], dim=-1)
            first_tok = int(first_tok_t.item())
        else:
            first_tok = _sample_next_token(prefill_logits[0], temperature, top_p)
            first_tok_t = None

        self._sync_device()
        t_prefill_end = time.perf_counter()

        generated_ids: list[int] = []
        context_ids: list[int] = [int(t) for t in input_ids[0].detach().cpu().tolist()]
        clipped_text: str | None = None

        speculator: SuffixSpeculator | None = None
        spec_drafted = 0
        spec_accepted = 0
        spec_verify_steps = 0
        spec_m1_steps = 0
        spec_emitted_decode = 0

        def _check_stop_seqs() -> bool:
            nonlocal clipped_text
            if not stop_seqs or self.tokenizer is None:
                return False
            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            hits = [decoded.find(s) for s in stop_seqs if s in decoded]
            if hits:
                clipped_text = decoded[: min(hits)]
                return True
            return False

        stopped = False
        if _is_eos(first_tok, eos_id):
            stopped = True
        else:
            generated_ids.append(first_tok)
            context_ids.append(first_tok)
            if _check_stop_seqs() or len(generated_ids) >= max_new_tokens:
                stopped = True

        if speculative == "suffix":
            speculator = SuffixSpeculator(
                max_verify_len=min(8, max(2, int(max_draft_tokens) + 1)),
                enable_session_memory=False,
            )
            speculator.update(context_ids)

        pending_tok: int = first_tok
        pending_tok_t: torch.Tensor | None = first_tok_t

        while not stopped and len(generated_ids) < max_new_tokens:
            cur_pos = len(context_ids) - 1
            if cur_pos >= self.max_seq_len:
                break

            remaining = max_new_tokens - len(generated_ids)
            draft: list[int] = []
            if speculator is not None:
                max_space = self.max_seq_len - cur_pos - 1
                draft_budget = min(int(max_draft_tokens), remaining - 1, max_space, 7)
                if draft_budget >= 1:
                    draft = speculator.propose(context_ids, max_draft=draft_budget)

            if not draft:
                tok_arg: torch.Tensor | int = (
                    pending_tok_t if (greedy and pending_tok_t is not None) else pending_tok
                )
                step_logits, next_tok_t = self.decode_step_m1(tok_arg, cur_pos)
                if greedy:
                    next_tok = int(next_tok_t.item())
                else:
                    next_tok = _sample_next_token(step_logits[0], temperature, top_p)
                if speculator is not None:
                    spec_m1_steps += 1
                    spec_emitted_decode += 1

                if _is_eos(next_tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(next_tok)
                context_ids.append(next_tok)
                if speculator is not None:
                    speculator.update([next_tok])
                pending_tok = next_tok
                pending_tok_t = next_tok_t if greedy else None
                if _check_stop_seqs():
                    stopped = True
                    break
                continue

            # Speculative multi-token verification (M = len(draft) + 1 <= 8).
            k_draft = len(draft)
            verify_ids = [pending_tok] + draft
            verify_t = torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            verify_logits = self.forward_tokens(verify_t, start_pos=cur_pos)

            n_accepted = 0
            bonus_tok: int | None = None
            if greedy:
                for i in range(k_draft):
                    target_tok = int(torch.argmax(verify_logits[0, i], dim=-1).item())
                    if target_tok == draft[i]:
                        n_accepted += 1
                    else:
                        bonus_tok = target_tok
                        break
                if bonus_tok is None:
                    bonus_tok = int(torch.argmax(verify_logits[0, k_draft], dim=-1).item())
            else:
                for i in range(k_draft):
                    p_i = _logits_to_probs(verify_logits[0, i], temperature, top_p)
                    r = float(torch.rand((), device=p_i.device).item())
                    if r < float(p_i[draft[i]].item()):
                        n_accepted += 1
                    else:
                        residual = p_i.clone()
                        residual[draft[i]] = 0.0
                        rem_sum = float(residual.sum().item())
                        if rem_sum > 1e-12:
                            residual = residual / rem_sum
                            bonus_tok = int(torch.multinomial(residual, 1).item())
                        else:
                            bonus_tok = draft[i]
                        break
                if bonus_tok is None:
                    bonus_tok = _sample_next_token(verify_logits[0, k_draft], temperature, top_p)

            # Roll back KV cache to keep pending_tok + accepted draft tokens only.
            self.kv_cache.crop(cur_pos + 1 + n_accepted)

            spec_verify_steps += 1
            spec_drafted += k_draft
            spec_accepted += n_accepted
            spec_emitted_decode += n_accepted + 1

            emitted_batch = draft[:n_accepted] + [bonus_tok]
            for tok in emitted_batch:
                if _is_eos(tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(tok)
                context_ids.append(tok)
                if speculator is not None:
                    speculator.update([tok])
                if _check_stop_seqs() or len(generated_ids) >= max_new_tokens:
                    stopped = True
                    break

            pending_tok = bonus_tok
            pending_tok_t = None

        self._sync_device()
        t_end = time.perf_counter()

        prefill_ms = (t_prefill_end - t_start) * 1000.0
        decode_ms = (t_end - t_prefill_end) * 1000.0
        elapsed_sec = max(1e-9, t_end - t_start)
        completion_tokens = len(generated_ids)
        tok_per_sec = (completion_tokens / elapsed_sec) if completion_tokens > 0 else 0.0

        if clipped_text is not None:
            text = clipped_text
        elif self.tokenizer is not None:
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        else:
            text = ""

        spec_stats: dict[str, Any] | None = None
        if speculative is not None:
            total_steps = spec_verify_steps + spec_m1_steps
            spec_stats = {
                "mode": speculative,
                "drafted_tokens": spec_drafted,
                "accepted_tokens": spec_accepted,
                "verify_steps": spec_verify_steps,
                "m1_steps": spec_m1_steps,
                "acceptance_rate": (spec_accepted / spec_drafted) if spec_drafted > 0 else 0.0,
                "mean_tokens_per_step": (
                    (spec_emitted_decode / total_steps) if total_steps > 0 else 0.0
                ),
            }

        return {
            "text": text,
            "token_ids": generated_ids,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_sec": elapsed_sec,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tok_per_sec": tok_per_sec,
            "kv_compression_ratio": float(self.kv_cache.memory_stats()["compression_ratio"]),
            "cuda_graph_active": self._graph_captured,
            "speculative_stats": spec_stats,
        }
