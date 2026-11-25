"""Hugging Face transformers Cache adapter backed by 3-bit IsoQuant KV compression."""
from __future__ import annotations

import inspect
import threading
import time
from typing import Any

import numpy as np
import torch

from ._bridge import get_lib, np_ptr
from .kv_cache import IsoQuantKVCache

_ACTIVE_E8_DECODE = threading.local()
_E8_ATTN_REGISTERED = False


def _loom_e8_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    position_bias: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Zero-copy E8 compressed decode attention with seamless SDPA fallback for prefill."""
    layer = getattr(_ACTIVE_E8_DECODE, "layer", None)
    key_id = getattr(_ACTIVE_E8_DECODE, "key_id", None)
    if layer is not None and id(key) == key_id:
        _ACTIVE_E8_DECODE.layer = None
        _ACTIVE_E8_DECODE.key_id = None
        can_fuse = (
            query.shape[2] == 1
            and getattr(module, "sliding_window", None) is None
            and kwargs.get("softcap") is None
            and position_bias is None
            and (query.shape[0] == 1 or attention_mask is None)
        )
        if can_fuse:
            out = layer.decode_attention(query[:, :, 0, :], attn_scale=scaling)
            return out.unsqueeze(1), None
        # Fallback if a special mask/window requires dense K/V reconstruction.
        key, value = layer.reconstruct_kv(device=query.device, dtype=query.dtype)

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    q_len = int(query.shape[2])
    kv_len = int(key.shape[2])
    causal_flag = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    if (
        attention_mask is None
        and position_bias is None
        and causal_flag
        and q_len > 1
        and kv_len > q_len
    ):
        past_len = kv_len - q_len
        q_pos = torch.arange(past_len, kv_len, device=query.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
        attention_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        is_causal = False

    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        position_bias=position_bias,
        **kwargs,
    )


def register_e8_attention() -> bool:
    """Register the zero-copy 'loom_e8' attention backend with transformers."""
    global _E8_ATTN_REGISTERED
    if _E8_ATTN_REGISTERED:
        return True
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        return False
    ALL_ATTENTION_FUNCTIONS["loom_e8"] = _loom_e8_attention_forward
    _E8_ATTN_REGISTERED = True
    return True


def enable_fast_e8_attention(model: Any) -> bool:
    """Switch a Hugging Face model's attention implementation to zero-copy 'loom_e8'."""
    if not register_e8_attention():
        return False
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "loom_e8"
    for sub in (getattr(cfg, "text_config", None),):
        if sub is not None and hasattr(sub, "_attn_implementation"):
            sub._attn_implementation = "loom_e8"
    return True


try:
    import transformers
    from transformers.cache_utils import Cache as _HFCacheBase

    _TRANSFORMERS_MAJOR = int(transformers.__version__.split(".", 1)[0])
except ImportError:
    _TRANSFORMERS_MAJOR = 0

    class _HFCacheBase:  # type: ignore[no-redef]
        """Fallback base when transformers is not installed."""


_SHIFTS_3BIT = np.arange(0, 24, 3, dtype=np.uint32)


def _reconstruct_side(
    packed: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    codebook: np.ndarray,
    seq_len: int,
    head_dim: int,
    padded_dim: int,
) -> np.ndarray:
    """Unpack 3-bit IsoQuant vectors and apply inverse SO(4) + FWHT rotation."""
    b_sz, n_heads = packed.shape[0], packed.shape[1]
    if seq_len == 0:
        return np.empty((b_sz, n_heads, 0, head_dim), dtype=np.float32)

    n_groups = padded_dim // 8
    raw = packed[:, :, :seq_len, :].reshape(b_sz, n_heads, seq_len, n_groups, 3).astype(np.uint32)
    bits24 = raw[..., 0] | (raw[..., 1] << np.uint32(8)) | (raw[..., 2] << np.uint32(16))
    codes = (bits24[..., None] >> _SHIFTS_3BIT) & np.uint32(7)
    rot = codebook[codes].reshape(b_sz, n_heads, seq_len, padded_dim)
    rot = rot * scales[:, :, :seq_len, None]

    # Inverse block-diagonal SO(4): conj(q_L) * v * q_R on each 4-vector block.
    n_blocks = padded_dim // 4
    q_view = quats.reshape(1, n_heads, 1, n_blocks, 8)
    l0 = q_view[..., 0]
    l1 = -q_view[..., 1]
    l2 = -q_view[..., 2]
    l3 = -q_view[..., 3]
    r0 = q_view[..., 4]
    r1 = q_view[..., 5]
    r2 = q_view[..., 6]
    r3 = q_view[..., 7]

    v = rot.reshape(b_sz, n_heads, seq_len, n_blocks, 4)
    v0, v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]

    t0 = l0 * v0 - l1 * v1 - l2 * v2 - l3 * v3
    t1 = l0 * v1 + l1 * v0 + l2 * v3 - l3 * v2
    t2 = l0 * v2 - l1 * v3 + l2 * v0 + l3 * v1
    t3 = l0 * v3 + l1 * v2 - l2 * v1 + l3 * v0

    o0 = t0 * r0 - t1 * r1 - t2 * r2 - t3 * r3
    o1 = t0 * r1 + t1 * r0 + t2 * r3 - t3 * r2
    o2 = t0 * r2 - t1 * r3 + t2 * r0 + t3 * r1
    o3 = t0 * r3 + t1 * r2 - t2 * r1 + t3 * r0

    unrot = np.ascontiguousarray(
        np.stack((o0, o1, o2, o3), axis=-1).reshape(b_sz * n_heads * seq_len, padded_dim),
        dtype=np.float32,
    )
    get_lib().loom_fwht_rows(np_ptr(unrot), unrot.shape[0], padded_dim, padded_dim)
    out = unrot.reshape(b_sz, n_heads, seq_len, padded_dim)
    if head_dim == padded_dim:
        return out
    return np.ascontiguousarray(out[..., :head_dim])


def _reconstruct_layer_kv(
    layer: IsoQuantKVCache,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if layer.seq_len == 0:
        empty = torch.empty((layer.batch_size, layer.n_kv_heads, 0, layer.head_dim), device=device, dtype=dtype)
        return empty, empty.clone()

    if not layer.compressed:
        assert layer._dense_k is not None and layer._dense_v is not None
        k = layer._dense_k[:, :, : layer.seq_len, :].to(device=device, dtype=dtype)
        v = layer._dense_v[:, :, : layer.seq_len, :].to(device=device, dtype=dtype)
        return k, v

    assert layer.k_packed is not None and layer.k_scales is not None
    assert layer.v_packed is not None and layer.v_scales is not None
    k_np = _reconstruct_side(
        layer.k_packed, layer.k_scales, layer.quats_k, layer.codebook,
        layer.seq_len, layer.head_dim, layer.padded_dim,
    )
    v_np = _reconstruct_side(
        layer.v_packed, layer.v_scales, layer.quats_v, layer.codebook,
        layer.seq_len, layer.head_dim, layer.padded_dim,
    )
    return (
        torch.from_numpy(k_np).to(device=device, dtype=dtype),
        torch.from_numpy(v_np).to(device=device, dtype=dtype),
    )


class IsoQuantHFCache(_HFCacheBase):
    """Hugging Face Cache storing compressed IsoQuant 3-bit or 8D E8 lattice KV states per layer.

    Accepts standard HF `[batch, n_kv_heads, seq_len, head_dim]` tensors in `update`,
    stores them compressed in per-layer `IsoQuantKVCache` or `E8LatticeKVCache` buffers,
    and either returns reconstructed `(k, v)` tensors or dispatches zero-copy compressed
    decode attention when `zero_copy_decode=True` with `enable_fast_e8_attention(model)`.
    """

    def __init__(
        self,
        max_seq_len: int = 4096,
        fp16_token_budget: int = 0,
        seed: int = 0,
        backend: str = "isoquant",
        e8_rate: str = "3.375",
        zero_copy_decode: bool = False,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if backend not in ("isoquant", "e8"):
            raise ValueError(f"unsupported KV cache backend {backend!r}; expected 'isoquant' or 'e8'")
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()
        self.max_seq_len = max_seq_len
        self.fp16_token_budget = max(0, fp16_token_budget)
        self.seed = seed
        self.backend = backend
        self.e8_rate = e8_rate
        self.zero_copy_decode = bool(zero_copy_decode and backend == "e8")
        self._layers: list[Any] = []
        self._shared_rot: dict[tuple[int, int], tuple[Any, ...]] = {}

    def _get_or_create_layer(
        self,
        layer_idx: int,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device | None = None,
    ) -> Any:
        while len(self._layers) <= layer_idx:
            self._layers.append(None)
        layer = self._layers[layer_idx]
        if layer is None:
            if self.backend == "e8":
                from .e8_kv import E8LatticeKVCache

                layer = E8LatticeKVCache(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    max_seq_len=self.max_seq_len,
                    batch_size=batch_size,
                    rate=self.e8_rate,
                    device=device or torch.device("cpu"),
                    seed=self.seed,
                )
                rot_key = (n_kv_heads, layer.padded_dim)
                shared = self._shared_rot.get(rot_key)
                if shared is None:
                    self._shared_rot[rot_key] = (layer.quats_k, layer.quats_v, layer.betas_t)
                else:
                    layer.quats_k, layer.quats_v, layer.betas_t = shared
            else:
                layer = IsoQuantKVCache(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    max_seq_len=self.max_seq_len,
                    batch_size=batch_size,
                    fp16_token_budget=self.fp16_token_budget,
                    seed=self.seed,
                )
                # Share read-only rotation tables across layers with matching geometry.
                rot_key = (n_kv_heads, layer.padded_dim)
                shared = self._shared_rot.get(rot_key)
                if shared is None:
                    self._shared_rot[rot_key] = (layer.quats_k, layer.quats_v, layer.codebook)
                else:
                    layer.quats_k, layer.quats_v, layer.codebook = shared
            self._layers[layer_idx] = layer
        return layer

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                f"expected 4D [batch, n_kv_heads, seq_len, head_dim] tensors, "
                f"got {tuple(key_states.shape)} and {tuple(value_states.shape)}"
            )
        b_sz, n_kv_heads, seq_add, head_dim = key_states.shape
        layer = self._get_or_create_layer(
            layer_idx, b_sz, n_kv_heads, head_dim, device=key_states.device
        )
        if seq_add > 0:
            # HF layout [B, H, S, D] -> cache layout [B, S, H, D].
            layer.append(key_states.permute(0, 2, 1, 3), value_states.permute(0, 2, 1, 3))
        if self.backend == "e8":
            if self.zero_copy_decode:
                if seq_add == 1:
                    _ACTIVE_E8_DECODE.layer = layer
                    _ACTIVE_E8_DECODE.key_id = id(key_states)
                    return key_states, value_states
                _ACTIVE_E8_DECODE.layer = None
                _ACTIVE_E8_DECODE.key_id = None
                if seq_add == layer.seq_len:
                    return key_states, value_states
            return layer.reconstruct_kv(device=key_states.device, dtype=key_states.dtype)
        return _reconstruct_layer_kv(layer, device=key_states.device, dtype=key_states.dtype)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return 0
        layer = self._layers[layer_idx]
        return 0 if layer is None else layer.seq_len

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> int:
        return self.max_seq_len

    def get_max_length(self) -> int:
        return self.max_seq_len

    def get_mask_sizes(
        self,
        cache_position: torch.Tensor | int,
        layer_idx: int = 0,
    ) -> tuple[int, int]:
        q_len = cache_position if isinstance(cache_position, int) else int(cache_position.shape[0])
        return self.get_seq_length(layer_idx) + q_len, 0

    def crop(self, max_length: int) -> None:
        for layer in self._layers:
            if layer is None:
                continue
            if max_length < 0:
                layer.seq_len = max(0, layer.seq_len - abs(max_length))
            else:
                layer.seq_len = min(layer.seq_len, max_length)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        idx_np = indices.detach().cpu().numpy().astype(np.int64)
        new_b = int(idx_np.shape[0])
        for layer in self._layers:
            if layer is None:
                continue
            layer.batch_size = new_b
            if self.backend == "e8":
                idx_t = indices.to(device=layer.device, dtype=torch.long)
                layer.k_packed = layer.k_packed[idx_t].contiguous()
                layer.k_rms = layer.k_rms[idx_t].contiguous()
                layer.v_packed = layer.v_packed[idx_t].contiguous()
                layer.v_rms = layer.v_rms[idx_t].contiguous()
            elif layer.compressed:
                assert layer.k_packed is not None and layer.k_scales is not None
                assert layer.v_packed is not None and layer.v_scales is not None
                layer.k_packed = np.ascontiguousarray(layer.k_packed[idx_np])
                layer.k_scales = np.ascontiguousarray(layer.k_scales[idx_np])
                layer.v_packed = np.ascontiguousarray(layer.v_packed[idx_np])
                layer.v_scales = np.ascontiguousarray(layer.v_scales[idx_np])
            else:
                assert layer._dense_k is not None and layer._dense_v is not None
                idx_t = torch.as_tensor(idx_np, dtype=torch.long)
                layer._dense_k = layer._dense_k[idx_t].contiguous()
                layer._dense_v = layer._dense_v[idx_t].contiguous()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)

    def batch_repeat_interleave(self, repeats: int) -> None:
        for layer in self._layers:
            if layer is None:
                continue
            layer.batch_size *= repeats
            if self.backend == "e8":
                layer.k_packed = layer.k_packed.repeat_interleave(repeats, dim=0).contiguous()
                layer.k_rms = layer.k_rms.repeat_interleave(repeats, dim=0).contiguous()
                layer.v_packed = layer.v_packed.repeat_interleave(repeats, dim=0).contiguous()
                layer.v_rms = layer.v_rms.repeat_interleave(repeats, dim=0).contiguous()
            elif layer.compressed:
                assert layer.k_packed is not None and layer.k_scales is not None
                assert layer.v_packed is not None and layer.v_scales is not None
                layer.k_packed = np.ascontiguousarray(np.repeat(layer.k_packed, repeats, axis=0))
                layer.k_scales = np.ascontiguousarray(np.repeat(layer.k_scales, repeats, axis=0))
                layer.v_packed = np.ascontiguousarray(np.repeat(layer.v_packed, repeats, axis=0))
                layer.v_scales = np.ascontiguousarray(np.repeat(layer.v_scales, repeats, axis=0))
            else:
                assert layer._dense_k is not None and layer._dense_v is not None
                layer._dense_k = layer._dense_k.repeat_interleave(repeats, dim=0).contiguous()
                layer._dense_v = layer._dense_v.repeat_interleave(repeats, dim=0).contiguous()

    def reset(self) -> None:
        self._layers.clear()

    def __len__(self) -> int:
        return len(self._layers)

    @property
    def batch_size(self) -> int:
        for layer in self._layers:
            if layer is not None:
                return layer.batch_size
        return -1

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_initialized(self) -> bool:
        return any(layer is not None and layer.seq_len > 0 for layer in self._layers)

    @property
    def is_croppable(self) -> bool:
        return True

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self._layers)

    @property
    def is_linear(self) -> list[bool]:
        return [False] * len(self._layers)

    @property
    def is_dummy(self) -> list[bool]:
        return [False] * len(self._layers)

    def memory_stats(self) -> dict[str, int | float]:
        fp16_bytes = 0
        compressed_bytes = 0
        seen_meta: set[int] = set()
        active_layers = 0

        for layer in self._layers:
            if layer is None:
                continue
            active_layers += 1
            fp16_bytes += layer.fp16_equivalent_bytes()
            if self.backend == "e8":
                compressed_bytes += layer.batch_size * layer.n_kv_heads * layer.seq_len * layer.bytes_per_vec * 2
                compressed_bytes += layer.batch_size * layer.n_kv_heads * layer.seq_len * 2 * 2
                if layer.seq_len > 0:
                    for t in (layer.quats_k, layer.quats_v, layer.betas_t):
                        tid = id(t)
                        if tid not in seen_meta:
                            seen_meta.add(tid)
                            compressed_bytes += int(t.numel() * t.element_size())
                continue
            if not layer.compressed:
                compressed_bytes += layer.fp16_equivalent_bytes()
                continue
            compressed_bytes += layer.batch_size * layer.n_kv_heads * layer.seq_len * layer.bytes_per_vec * 2
            compressed_bytes += layer.batch_size * layer.n_kv_heads * layer.seq_len * 4 * 2
            if layer.seq_len > 0:
                for arr in (layer.quats_k, layer.quats_v, layer.codebook):
                    arr_id = id(arr)
                    if arr_id not in seen_meta:
                        seen_meta.add(arr_id)
                        compressed_bytes += int(arr.nbytes)

        ratio = (fp16_bytes / compressed_bytes) if compressed_bytes > 0 else 0.0
        return {
            "fp16_bytes": fp16_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": ratio,
            "num_layers": active_layers,
            "seq_len": self.get_seq_length(0),
        }


def _infer_model_device(model: Any) -> torch.device:
    params = getattr(model, "parameters", None)
    if callable(params):
        first = next(params(), None)
        if first is not None:
            return first.device
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str):
        return torch.device(dev)
    return torch.device("cpu")


def _cache_kwarg_name(fn: Any, model: Any) -> str:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "past_key_values" in params and "cache" not in params:
        return "past_key_values"
    if "cache" in params:
        return "cache"
    if _TRANSFORMERS_MAJOR >= 5 and hasattr(model, "_prepare_cache_for_generation"):
        return "cache"
    return "past_key_values"


def generate_with_isoquant(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    max_seq_len: int = 4096,
    temperature: float = 0.0,
    **gen_kwargs: Any,
) -> dict[str, Any]:
    """Run HF model.generate backed by IsoQuantHFCache and return text, throughput, and KV stats."""
    device = _infer_model_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    prompt_len = int(input_ids.shape[1])

    kv_cache = IsoQuantHFCache(max_seq_len=max_seq_len)
    kwargs = dict(gen_kwargs)
    kwargs.setdefault("max_new_tokens", max_new_tokens)
    kwargs.setdefault("use_cache", True)
    if "attention_mask" in encoded and "attention_mask" not in kwargs:
        kwargs["attention_mask"] = encoded["attention_mask"].to(device)

    if temperature > 0.0:
        kwargs.setdefault("do_sample", True)
        kwargs["temperature"] = temperature
    else:
        kwargs.setdefault("do_sample", False)

    cache_key = _cache_kwarg_name(model.generate, model)
    kwargs[cache_key] = kv_cache

    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(input_ids, **kwargs)
    elapsed = max(1e-9, time.perf_counter() - t0)

    new_tokens = out_ids[0, prompt_len:]
    n_new = int(new_tokens.shape[0])
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return {
        "text": text,
        "prompt_tokens": prompt_len,
        "completion_tokens": n_new,
        "elapsed_sec": elapsed,
        "tokens_per_sec": n_new / elapsed,
        "kv_stats": kv_cache.memory_stats(),
    }
