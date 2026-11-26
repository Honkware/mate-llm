"""Zero-Python-overhead CUDA-Graph static decode engine for MATE.

Captures the entire M=1 autoregressive transformer decode step (embedding,
all decoder layers with RoPE and static FP16 or compressed 8D E8 KV cache,
final RMSNorm, lm_head, and greedy argmax) into a single torch.cuda.CUDAGraph,
plus fast M=1..8 batched verification for speculative decoding.
"""
from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._hf_utils import (
    _apply_rope,
    _extract_rmsnorm_params,
    _infer_model_device,
    _is_gelu_tanh_activation,
    _is_silu_activation,
    _precompute_rope_tables,
    _rotary_accepts_layer_type,
)
from ._protocols import EngineStepBackend, SpeculatorProtocol
from ._sampling import _is_eos, _logits_to_probs, _sample_next_token
from .fused_proj import FusedTrellisProjection
from .linear import TrellisLinear, maybe_pack_fp16_tile_scales
from .static_kv import (
    StaticE8KVCache,
    StaticFP16KVCache,
    StaticKVarNKVCache,
    StaticR4KVCache,
    _fwht_last_dim_torch,
    _sdpa_attend_range,
)


def _verify_greedy_prefix(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless greedy prefix verification for [k + 1, V] logits and [k] drafts."""
    target_toks = torch.argmax(target_logits, dim=-1)
    k = int(draft_ids.shape[0])
    if k == 0:
        return torch.zeros((), dtype=torch.long, device=target_toks.device), target_toks[0]
    drafts_dev = draft_ids.to(device=target_toks.device, dtype=target_toks.dtype)
    matches = target_toks[:k] == drafts_dev
    prefix_ok = torch.cumsum((~matches).to(torch.int64), dim=-1) == 0
    n_accepted = prefix_ok.to(torch.int64).sum()
    bonus_tok = target_toks[n_accepted]
    return n_accepted, bonus_tok


class _BuiltinSuffixSpeculator:
    """Minimal DP7-local suffix drafter implementing SpeculatorProtocol without importing speculative.py."""

    def __init__(
        self,
        min_match_len: int = 2,
        max_ngram: int = 32,
        max_verify_len: int = 8,
        max_positions_per_key: int = 64,
    ) -> None:
        self.min_match_len = max(1, int(min_match_len))
        self.max_ngram = max(self.min_match_len, int(max_ngram))
        self.max_verify_len = max(2, int(max_verify_len))
        self.max_positions_per_key = max(1, int(max_positions_per_key))
        self._key_len = min(self.min_match_len, 2)
        self._buf: array[int] = array("q")
        self._index: dict[tuple[int, ...], deque[int]] = {}

    def reset(self) -> None:
        self._buf = array("q")
        self._index.clear()

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
    ) -> None:
        del hidden
        for raw_tid in token_ids:
            tid = int(raw_tid)
            pos = len(self._buf)
            self._buf.append(tid)
            if self._key_len == 1:
                key: tuple[int, ...] = (tid,)
            else:
                if pos == 0:
                    continue
                key = (self._buf[pos - 1], tid)
            bucket = self._index.get(key)
            if bucket is None:
                bucket = deque(maxlen=self.max_positions_per_key)
                self._index[key] = bucket
            bucket.append(pos)

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], Any]:
        del last_token, hidden, dice_seed
        buf = self._buf
        buf_len = len(buf)
        if max_k <= 0 or buf_len < self.min_match_len:
            return [], None
        draft_cap = min(int(max_k), self.max_verify_len - 1)
        n_tail = min(buf_len, self.max_ngram)
        tail = [int(buf[buf_len - n_tail + i]) for i in range(n_tail)]
        key: tuple[int, ...] = (tail[-1],) if self._key_len == 1 else (tail[-2], tail[-1])
        bucket = self._index.get(key)
        if not bucket:
            return [], None

        best_len = 0
        best_avail = 0
        best_pos = -1
        for pos in reversed(bucket):
            if pos + 1 >= buf_len:
                continue
            matched = self._key_len
            while matched < n_tail:
                idx = pos - matched
                if idx < 0 or buf[idx] != tail[n_tail - 1 - matched]:
                    break
                matched += 1
            avail = min(draft_cap, buf_len - 1 - pos)
            if matched > best_len or (matched == best_len and avail > best_avail):
                best_len = matched
                best_avail = avail
                best_pos = pos
                if best_len == n_tail and best_avail >= draft_cap:
                    break

        if best_pos < 0 or best_len < self.min_match_len:
            return [], None
        k = min(draft_cap, max(1, int(1.5 * best_len)))
        start = best_pos + 1
        end = min(buf_len, start + k)
        return [int(buf[i]) for i in range(start, end)], {"source": "suffix"}

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        del accepted_count, new_seq_len


def _ancestor_mask_to_bool_2d(
    ancestor_mask: torch.Tensor,
    m: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize [M, M] bool or [M] int bitmask ancestor_mask into [M, M] bool tensor."""
    if ancestor_mask.ndim == 2:
        if ancestor_mask.shape != (m, m):
            raise ValueError(
                f"2D ancestor_mask must have shape ({m}, {m}), got {tuple(ancestor_mask.shape)}"
            )
        return ancestor_mask.to(device=device, dtype=torch.bool)
    if ancestor_mask.ndim == 1:
        if ancestor_mask.shape[0] != m:
            raise ValueError(
                f"1D ancestor_mask must have length {m}, got {ancestor_mask.shape[0]}"
            )
        bits = ancestor_mask.to(device=device, dtype=torch.int64).unsqueeze(1)
        shifts = torch.arange(m, device=device, dtype=torch.int64).unsqueeze(0)
        return ((bits >> shifts) & 1).ne(0)
    raise ValueError(f"ancestor_mask must be 1D or 2D, got ndim={ancestor_mask.ndim}")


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
    qkv_fused: FusedTrellisProjection | None = None
    gate_up_fused: FusedTrellisProjection | None = None
    in_norm_params: tuple[torch.Tensor, float, float] | None = None
    post_attn_norm_params: tuple[torch.Tensor, float, float] | None = None
    q_norm_params: tuple[torch.Tensor, float, float] | None = None
    k_norm_params: tuple[torch.Tensor, float, float] | None = None
    is_silu: bool = False
    down_is_trellis: bool = False
    o_is_trellis: bool = False
    skip_o_fwht: bool = False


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
        kvarn_preset: str = "k4v2",
        kvarn_tile_size: int = 128,
        kvarn_n_sink: int = 4,
        kvarn_bypass_layer0: bool = True,
        r4_rate: str = "r4v4",
        use_cuda_graph: bool = True,
        fuse_projections: bool = True,
        seed: int = 0,
        pin_embed_tokens: bool = False,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if kv_mode not in ("e8", "fp16", "kvarn", "r4kv"):
            raise ValueError(f"kv_mode must be 'e8', 'fp16', 'kvarn', or 'r4kv', got {kv_mode!r}")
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
        self.kvarn_preset = kvarn_preset
        self.r4_rate = r4_rate
        self.seed = int(seed)
        self.pin_embed_tokens = bool(pin_embed_tokens)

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

        self._pinned_embed_weight: torch.Tensor | None = None
        self._pinned_embed_padding_idx: int | None = getattr(self._embed_tokens, "padding_idx", None)
        self._embed_vram_saved_bytes: int = 0
        self._static_embed_buf: torch.Tensor | None = None
        if self.pin_embed_tokens and isinstance(embed_w, torch.Tensor):
            w_cpu = embed_w.detach().to(device="cpu", dtype=self.dtype).contiguous()
            if self.device.type == "cuda" and torch.cuda.is_available():
                w_cpu = w_cpu.pin_memory()
                lm_w = getattr(self._lm_head, "weight", None)
                is_tied = (
                    isinstance(lm_w, torch.Tensor)
                    and lm_w.device == embed_w.device
                    and lm_w.data_ptr() == embed_w.data_ptr()
                )
                if not is_tied:
                    self._embed_tokens.weight.data = w_cpu
            self._pinned_embed_weight = w_cpu
            self._embed_vram_saved_bytes = int(w_cpu.numel() * w_cpu.element_size())
            self._static_embed_buf = torch.empty(
                (1, 1, int(w_cpu.shape[1])), dtype=self.dtype, device=self.device
            )

        if self.device.type == "cuda":
            maybe_pack_fp16_tile_scales(model)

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

            qkv_fused: FusedTrellisProjection | None = None
            gate_up_fused: FusedTrellisProjection | None = None
            if fuse_projections:
                qkv_sibs = (attn.q_proj, attn.k_proj, attn.v_proj)
                if FusedTrellisProjection.can_fuse(qkv_sibs, require_shared_signs=True):
                    qkv_fused = FusedTrellisProjection.from_trellis_linears(qkv_sibs)
                gu_sibs = (mlp.gate_proj, mlp.up_proj)
                if FusedTrellisProjection.can_fuse(gu_sibs, require_shared_signs=True):
                    gate_up_fused = FusedTrellisProjection.from_trellis_linears(gu_sibs)

            q_norm_mod = getattr(attn, "q_norm", None)
            k_norm_mod = getattr(attn, "k_norm", None)
            o_is_trellis = isinstance(attn.o_proj, TrellisLinear)
            skip_o_fwht = False
            if (
                o_is_trellis
                and head_dim in (64, 128)
                and attn.o_proj.subspace_dim == head_dim
                and attn.o_proj.padded_in == num_heads * head_dim
                and hasattr(attn.o_proj, "signs_in")
                and isinstance(attn.o_proj.signs_in, torch.Tensor)
            ):
                skip_o_fwht = bool(torch.all(attn.o_proj.signs_in == 1).item())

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
                    q_norm=q_norm_mod,
                    k_norm=k_norm_mod,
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
                    qkv_fused=qkv_fused,
                    gate_up_fused=gate_up_fused,
                    in_norm_params=_extract_rmsnorm_params(layer.input_layernorm),
                    post_attn_norm_params=_extract_rmsnorm_params(layer.post_attention_layernorm),
                    q_norm_params=_extract_rmsnorm_params(q_norm_mod),
                    k_norm_params=_extract_rmsnorm_params(k_norm_mod),
                    is_silu=_is_silu_activation(mlp.act_fn),
                    down_is_trellis=isinstance(mlp.down_proj, TrellisLinear),
                    o_is_trellis=o_is_trellis,
                    skip_o_fwht=skip_o_fwht,
                )
            )

        self._layers: list[_ExtractedLayer] = extracted_layers
        self._final_norm_params = _extract_rmsnorm_params(self._norm)
        self.num_layers = len(extracted_layers)
        self.n_kv_heads = n_kv_heads_ref
        self.head_dim = head_dim_ref

        if kv_mode == "fp16":
            self.kv_cache: StaticFP16KVCache | StaticE8KVCache | StaticKVarNKVCache | StaticR4KVCache = StaticFP16KVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                device=self.device,
                dtype=self.dtype,
            )
        elif kv_mode == "kvarn":
            self.kv_cache = StaticKVarNKVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                preset=self.kvarn_preset,
                tile_size=kvarn_tile_size,
                n_sink=kvarn_n_sink,
                bypass_layer0=kvarn_bypass_layer0,
                device=self.device,
            )
        elif kv_mode == "r4kv":
            self.kv_cache = StaticR4KVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                rate=self.r4_rate,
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

        # In E8/R4KV mode, sliding_window/softcap layers need dynamic reconstruction (not graph-safe).
        e8_graph_ok = (kv_mode not in ("e8", "r4kv")) or (not any_layer_special_attn)
        self.use_cuda_graph = bool(
            use_cuda_graph
            and self.device.type == "cuda"
            and self.kv_cache.supports_cuda_graph
            and e8_graph_ok
        )
        self._use_cuda_v2_fusions = bool(
            self.device.type == "cuda" and cuda_ext.is_available()
        )
        self._r4_fused_has_skip_o_fwht = (
            "skip_o_fwht"
            in inspect.signature(StaticR4KVCache.fused_qk_norm_rope_pack_and_attend).parameters
        )

        # Static M=1 graph I/O buffers + shared graph pool for M=1,2,4,8 buckets.
        self._graph_pool = (
            torch.cuda.graphs.graph_pool_handle() if self.use_cuda_graph else None
        )
        self._static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_seq_len = torch.ones((1,), dtype=torch.long, device=self.device)
        self._static_logits: torch.Tensor | None = None
        self._static_next_token: torch.Tensor | None = None
        self._graph: Any = None
        self._graph_captured: bool = False
        self._graph_has_step_advance: bool = False
        self._greedy_graph: Any = None
        self._greedy_graph_captured: bool = False
        self._greedy_next_token: torch.Tensor | None = None
        self._greedy_has_step_advance: bool = False

        self._verify_graphs: dict[int, Any] = {}
        self._verify_static_ids: dict[int, torch.Tensor] = {}
        self._verify_static_pos: dict[int, torch.Tensor] = {}
        self._verify_static_pos_vec: dict[int, torch.Tensor] = {}
        self._verify_static_seq_len: dict[int, torch.Tensor] = {}
        self._verify_static_logits: dict[int, torch.Tensor] = {}
        self._verify_arange: dict[int, torch.Tensor] = {}

    @property
    def cuda_graph_active(self) -> bool:
        return bool(self._graph_captured or self._greedy_graph_captured)

    def reset_cache(self) -> None:
        """Reset KV cache sequence position without reallocating static buffers."""
        self.kv_cache.reset()

    def reset(self) -> None:
        """EngineStepBackend.reset: clear KV cache state."""
        self.reset_cache()

    def crop(self, seq_len: int) -> None:
        """EngineStepBackend.crop: roll back KV cache to seq_len."""
        self.kv_cache.crop(int(seq_len))

    def memory_stats(self) -> dict[str, Any]:
        """EngineStepBackend.memory_stats: KV cache stats plus host-pinned embed savings."""
        stats = dict(self.kv_cache.memory_stats())
        stats["embed_pinned"] = bool(self._pinned_embed_weight is not None)
        stats["embed_vram_saved_bytes"] = int(self._embed_vram_saved_bytes)
        return stats

    def _lookup_embed(self, token_ids_2d: torch.Tensor) -> torch.Tensor:
        if self._pinned_embed_weight is None:
            return self._embed_tokens(token_ids_2d)
        ids_cpu = token_ids_2d.detach().to(device="cpu", dtype=torch.long)
        emb_cpu = F.embedding(
            ids_cpu,
            self._pinned_embed_weight,
            padding_idx=self._pinned_embed_padding_idx,
        )
        if self.device.type == "cuda":
            return emb_cpu.to(device=self.device, dtype=self.dtype, non_blocking=True)
        return emb_cpu.to(device=self.device, dtype=self.dtype)

    def _stage_pinned_embed_m1(self, token_id: torch.Tensor | int) -> None:
        if self._pinned_embed_weight is None or self._static_embed_buf is None:
            return
        tid = int(token_id) if isinstance(token_id, int) else int(token_id.item())
        row_cpu = self._pinned_embed_weight[tid].view(1, 1, -1)
        self._static_embed_buf.copy_(row_cpu, non_blocking=(self.device.type == "cuda"))

    def _forward_m_step_body(
        self,
        token_ids_2d: torch.Tensor,
        pos_t: torch.Tensor,
        pos_vec: torch.Tensor,
        seq_len_t: torch.Tensor,
        m_tok: int,
        hidden_override: torch.Tensor | None = None,
        greedy_argmax_only: bool = False,
        advance_token_id: torch.Tensor | None = None,
        advance_pos: torch.Tensor | None = None,
        advance_seq_len: torch.Tensor | None = None,
        next_token_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        use_fusions = self._use_cuda_v2_fusions and m_tok <= 8
        use_fused_e8 = (
            use_fusions
            and isinstance(self.kv_cache, StaticE8KVCache)
            and self.kv_cache.can_use_fused_qk_rope_e8()
            and m_tok in (1, 2, 4, 8)
        )
        use_fused_r4 = (
            use_fusions
            and isinstance(self.kv_cache, StaticR4KVCache)
            and self.kv_cache.can_use_fused_qk_rope_r4()
            and m_tok == 1
        )

        hidden = hidden_override if hidden_override is not None else self._lookup_embed(token_ids_2d)
        pending_mlp_out: torch.Tensor | None = None
        has_bhsd_fwht = use_fusions and hasattr(cuda_ext, "bhsd_to_fwht")

        for idx, layer in enumerate(self._layers):
            # 1) Cross-layer residual carry + Input RMSNorm + Q/K/V projections.
            if (
                use_fusions
                and layer.qkv_fused is not None
                and layer.qkv_fused.shared_signs
                and layer.in_norm_params is not None
            ):
                nw, n_eps, n_off = layer.in_norm_params
                use_qkv_i8 = (m_tok == 1) and layer.qkv_fused.uses_dp4a_i8(hidden.dtype)
                if use_qkv_i8:
                    if pending_mlp_out is not None:
                        x_i8, x_sc, hidden = cuda_ext.residual_rmsnorm_fwht_i8(
                            pending_mlp_out,
                            hidden,
                            nw,
                            layer.qkv_fused.signs_in,
                            eps=n_eps,
                            padded_in=layer.qkv_fused.padded_in,
                            subspace_dim=layer.qkv_fused.subspace_dim,
                            weight_offset=n_off,
                        )
                        pending_mlp_out = None
                    else:
                        x_i8, x_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
                            hidden,
                            None,
                            nw,
                            layer.qkv_fused.signs_in,
                            eps=n_eps,
                            padded_in=layer.qkv_fused.padded_in,
                            subspace_dim=layer.qkv_fused.subspace_dim,
                            weight_offset=n_off,
                        )
                    residual = hidden
                    q_lin, k_lin, v_lin = layer.qkv_fused.forward_from_rotated_i8(
                        x_i8, x_sc, out_dtype=hidden.dtype
                    )
                else:
                    if pending_mlp_out is not None:
                        x_rot, hidden = cuda_ext.residual_rmsnorm_fwht(
                            pending_mlp_out,
                            hidden,
                            nw,
                            layer.qkv_fused.signs_in,
                            eps=n_eps,
                            padded_in=layer.qkv_fused.padded_in,
                            subspace_dim=layer.qkv_fused.subspace_dim,
                            weight_offset=n_off,
                        )
                        pending_mlp_out = None
                    else:
                        x_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                            hidden,
                            None,
                            nw,
                            layer.qkv_fused.signs_in,
                            eps=n_eps,
                            padded_in=layer.qkv_fused.padded_in,
                            subspace_dim=layer.qkv_fused.subspace_dim,
                            weight_offset=n_off,
                        )
                    residual = hidden
                    q_lin, k_lin, v_lin = layer.qkv_fused.forward_from_rotated(
                        x_rot, out_dtype=hidden.dtype
                    )
                q_raw = q_lin.view(1, m_tok, layer.num_heads, layer.head_dim)
                k_raw = k_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                v_raw = v_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
            else:
                if pending_mlp_out is not None:
                    hidden = hidden + pending_mlp_out
                    pending_mlp_out = None
                residual = hidden
                h = layer.input_layernorm(hidden)
                if layer.qkv_fused is not None and layer.qkv_fused.shared_signs:
                    q_lin, k_lin, v_lin = layer.qkv_fused(h)
                    q_raw = q_lin.view(1, m_tok, layer.num_heads, layer.head_dim)
                    k_raw = k_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                    v_raw = v_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                else:
                    q_raw = layer.q_proj(h).view(1, m_tok, layer.num_heads, layer.head_dim)
                    k_raw = layer.k_proj(h).view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                    v_raw = layer.v_proj(h).view(1, m_tok, layer.num_kv_heads, layer.head_dim)

            # 2) QK-Norm + RoPE + KV write + causal attention.
            can_fuse_qk = (
                (use_fused_e8 or use_fused_r4)
                and layer.sliding_window is None
                and layer.attn_softcap is None
                and (layer.q_norm is None or layer.q_norm_params is not None)
                and (layer.k_norm is None or layer.k_norm_params is not None)
            )
            o_done = False
            if (
                can_fuse_qk
                and isinstance(self.kv_cache, StaticR4KVCache)
                and m_tok == 1
                and has_bhsd_fwht
                and layer.o_is_trellis
                and layer.head_dim in (64, 128, 256, 512)
                and self.kv_cache.padded_dim == layer.head_dim
                and isinstance(layer.o_proj, TrellisLinear)
                and layer.o_proj.padded_in == layer.num_heads * layer.head_dim
                and layer.o_proj.signs_in.dtype == torch.int8
                and (
                    layer.o_proj.subspace_dim == layer.head_dim
                    or (
                        layer.head_dim in (128, 256, 512)
                        and layer.o_proj.subspace_dim in (64, 128)
                        and layer.o_proj.uses_dp4a_i8(hidden.dtype)
                    )
                )
            ):
                o_lin = layer.o_proj
                use_skip_o_fwht = layer.skip_o_fwht
                if o_lin.uses_dp4a_i8(hidden.dtype):
                    if self._r4_fused_has_skip_o_fwht:
                        o_i8, o_sc = self.kv_cache.fused_qk_norm_rope_pack_and_attend(
                            idx,
                            q_raw,
                            k_raw,
                            v_raw,
                            layer.q_norm_params,
                            layer.k_norm_params,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            scaling=layer.scaling,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=True,
                            o_subspace_dim=o_lin.subspace_dim,
                            skip_o_fwht=use_skip_o_fwht,
                        )
                    elif use_skip_o_fwht:
                        r4_cache = self.kv_cache
                        q_nw = layer.q_norm_params[0] if layer.q_norm_params is not None else None
                        k_nw = layer.k_norm_params[0] if layer.k_norm_params is not None else None
                        n_eps = (
                            layer.q_norm_params[1]
                            if layer.q_norm_params is not None
                            else (layer.k_norm_params[1] if layer.k_norm_params is not None else 1e-6)
                        )
                        w_off = (
                            layer.q_norm_params[2]
                            if layer.q_norm_params is not None
                            else (layer.k_norm_params[2] if layer.k_norm_params is not None else 0.0)
                        )
                        q_rot_4d = cuda_ext.qk_norm_rope_r4_pack(
                            q_raw.contiguous(),
                            k_raw.contiguous(),
                            v_raw.contiguous(),
                            q_nw,
                            k_nw,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t,
                            r4_cache.k_packed[idx],
                            r4_cache.k_scales[idx],
                            r4_cache.v_packed[idx],
                            r4_cache.v_scales[idx],
                            r4_cache.k_bits,
                            r4_cache.v_bits,
                            norm_eps=n_eps,
                            weight_offset=w_off,
                            rotate_q=True,
                        )
                        max_splits, p_out, p_m, p_l = r4_cache._ensure_scratch(layer.num_heads)
                        n_groups = (layer.num_heads * r4_cache.padded_dim) // int(o_lin.subspace_dim)
                        o_i8 = torch.empty(
                            (1, 1, layer.num_heads * r4_cache.padded_dim),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        o_sc = torch.empty(
                            (1, 1, n_groups), dtype=torch.float32, device=self.device
                        )
                        cuda_ext.r4kv_decode_attn(
                            q_rot_4d[:, :, 0, :].contiguous(),
                            r4_cache.k_packed[idx],
                            r4_cache.k_scales[idx],
                            r4_cache.v_packed[idx],
                            r4_cache.v_scales[idx],
                            seq_len_t,
                            r4_cache.k_bits,
                            r4_cache.v_bits,
                            float(layer.scaling),
                            q_is_rotated=True,
                            partial_out=p_out,
                            partial_m=p_m,
                            partial_l=p_l,
                            seq_len_hint=r4_cache.max_seq_len,
                            max_splits=max_splits,
                            o_signs=o_lin.signs_in,
                            out_i8=o_i8,
                            out_sc=o_sc,
                            skip_o_fwht=True,
                        )
                    else:
                        o_i8, o_sc = self.kv_cache.fused_qk_norm_rope_pack_and_attend(
                            idx,
                            q_raw,
                            k_raw,
                            v_raw,
                            layer.q_norm_params,
                            layer.k_norm_params,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            scaling=layer.scaling,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=True,
                            o_subspace_dim=o_lin.subspace_dim,
                        )
                    attn_out = o_lin.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
                else:
                    if self._r4_fused_has_skip_o_fwht:
                        o_rot = self.kv_cache.fused_qk_norm_rope_pack_and_attend(
                            idx,
                            q_raw,
                            k_raw,
                            v_raw,
                            layer.q_norm_params,
                            layer.k_norm_params,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            scaling=layer.scaling,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=False,
                            skip_o_fwht=use_skip_o_fwht,
                        )
                    elif use_skip_o_fwht:
                        r4_cache = self.kv_cache
                        q_nw = layer.q_norm_params[0] if layer.q_norm_params is not None else None
                        k_nw = layer.k_norm_params[0] if layer.k_norm_params is not None else None
                        n_eps = (
                            layer.q_norm_params[1]
                            if layer.q_norm_params is not None
                            else (layer.k_norm_params[1] if layer.k_norm_params is not None else 1e-6)
                        )
                        w_off = (
                            layer.q_norm_params[2]
                            if layer.q_norm_params is not None
                            else (layer.k_norm_params[2] if layer.k_norm_params is not None else 0.0)
                        )
                        q_rot_4d = cuda_ext.qk_norm_rope_r4_pack(
                            q_raw.contiguous(),
                            k_raw.contiguous(),
                            v_raw.contiguous(),
                            q_nw,
                            k_nw,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t,
                            r4_cache.k_packed[idx],
                            r4_cache.k_scales[idx],
                            r4_cache.v_packed[idx],
                            r4_cache.v_scales[idx],
                            r4_cache.k_bits,
                            r4_cache.v_bits,
                            norm_eps=n_eps,
                            weight_offset=w_off,
                            rotate_q=True,
                        )
                        max_splits, p_out, p_m, p_l = r4_cache._ensure_scratch(layer.num_heads)
                        o_rot = cuda_ext.r4kv_decode_attn(
                            q_rot_4d[:, :, 0, :].contiguous(),
                            r4_cache.k_packed[idx],
                            r4_cache.k_scales[idx],
                            r4_cache.v_packed[idx],
                            r4_cache.v_scales[idx],
                            seq_len_t,
                            r4_cache.k_bits,
                            r4_cache.v_bits,
                            float(layer.scaling),
                            q_is_rotated=True,
                            partial_out=p_out,
                            partial_m=p_m,
                            partial_l=p_l,
                            seq_len_hint=r4_cache.max_seq_len,
                            max_splits=max_splits,
                            o_signs=o_lin.signs_in,
                            skip_o_fwht=True,
                        ).view(1, 1, layer.num_heads * r4_cache.padded_dim)
                    else:
                        o_rot = self.kv_cache.fused_qk_norm_rope_pack_and_attend(
                            idx,
                            q_raw,
                            k_raw,
                            v_raw,
                            layer.q_norm_params,
                            layer.k_norm_params,
                            layer.cos_cache,
                            layer.sin_cache,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            scaling=layer.scaling,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=False,
                        )
                    assert isinstance(o_rot, torch.Tensor)
                    attn_out = o_lin.forward_from_rotated(o_rot, out_dtype=hidden.dtype)
                o_done = True
            elif can_fuse_qk:
                assert isinstance(self.kv_cache, (StaticE8KVCache, StaticR4KVCache))
                attn_out = self.kv_cache.fused_qk_norm_rope_pack_and_attend(
                    idx,
                    q_raw,
                    k_raw,
                    v_raw,
                    layer.q_norm_params,
                    layer.k_norm_params,
                    layer.cos_cache,
                    layer.sin_cache,
                    pos_t=pos_t,
                    seq_len_t=seq_len_t,
                    scaling=layer.scaling,
                    keep_f32=(has_bhsd_fwht and layer.o_is_trellis),
                )
            else:
                q = layer.q_norm(q_raw) if layer.q_norm is not None else q_raw
                k = layer.k_norm(k_raw) if layer.k_norm is not None else k_raw
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v_raw.transpose(1, 2)

                cos = layer.cos_cache.index_select(0, pos_vec).view(1, 1, m_tok, layer.head_dim)
                sin = layer.sin_cache.index_select(0, pos_vec).view(1, 1, m_tok, layer.head_dim)
                q, k = _apply_rope(q, k, cos, sin)

                write_pos = pos_vec if isinstance(self.kv_cache, StaticFP16KVCache) else pos_t
                self.kv_cache.write_m_graph(idx, k, v, write_pos)
                attn_out = self.kv_cache.attend_m_graph(
                    idx,
                    q,
                    pos_vec if isinstance(self.kv_cache, StaticFP16KVCache) else pos_t,
                    seq_len_t=seq_len_t,
                    scaling=layer.scaling,
                    sliding_window=layer.sliding_window,
                    softcap=layer.attn_softcap,
                )

            if o_done:
                pass
            elif has_bhsd_fwht and layer.o_is_trellis:
                o_lin = layer.o_proj
                assert isinstance(o_lin, TrellisLinear)
                if m_tok == 1 and o_lin.uses_dp4a_i8(hidden.dtype):
                    o_i8, o_sc = cuda_ext.bhsd_to_fwht_i8(
                        attn_out,
                        o_lin.signs_in,
                        padded_in=o_lin.padded_in,
                        subspace_dim=o_lin.subspace_dim,
                    )
                    attn_out = o_lin.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
                else:
                    o_rot = cuda_ext.bhsd_to_fwht(
                        attn_out,
                        o_lin.signs_in,
                        padded_in=o_lin.padded_in,
                        subspace_dim=o_lin.subspace_dim,
                    )
                    attn_out = o_lin.forward_from_rotated(o_rot, out_dtype=hidden.dtype)
            else:
                attn_out = attn_out.transpose(1, 2).reshape(1, m_tok, layer.attn_out_dim)
                attn_out = layer.o_proj(attn_out)

            # 3) Post-attention residual + norm + MLP (fused for standard Llama/Qwen3/Mistral).
            if layer.has_gemma_norms:
                attn_out = layer.post_attention_layernorm(attn_out)
                hidden = residual + attn_out

                residual = hidden
                assert layer.pre_feedforward_layernorm is not None
                assert layer.post_feedforward_layernorm is not None
                h_mlp = layer.pre_feedforward_layernorm(hidden)
                if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                    gate_o, up_o = layer.gate_up_fused(h_mlp)
                    mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                else:
                    mlp_out = layer.down_proj(
                        layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                    )
                mlp_out = layer.post_feedforward_layernorm(mlp_out)
                hidden = residual + mlp_out
            elif (
                use_fusions
                and layer.gate_up_fused is not None
                and layer.gate_up_fused.shared_signs
                and layer.post_attn_norm_params is not None
            ):
                nw, n_eps, n_off = layer.post_attn_norm_params
                use_gu_i8 = (m_tok == 1) and layer.gate_up_fused.uses_dp4a_i8(hidden.dtype)
                if use_gu_i8:
                    mlp_i8, mlp_sc, hidden = cuda_ext.residual_rmsnorm_fwht_i8(
                        attn_out,
                        residual,
                        nw,
                        layer.gate_up_fused.signs_in,
                        eps=n_eps,
                        padded_in=layer.gate_up_fused.padded_in,
                        subspace_dim=layer.gate_up_fused.subspace_dim,
                        weight_offset=n_off,
                    )
                else:
                    mlp_rot, hidden = cuda_ext.residual_rmsnorm_fwht(
                        attn_out,
                        residual,
                        nw,
                        layer.gate_up_fused.signs_in,
                        eps=n_eps,
                        padded_in=layer.gate_up_fused.padded_in,
                        subspace_dim=layer.gate_up_fused.subspace_dim,
                        weight_offset=n_off,
                    )
                if (
                    layer.is_silu
                    and layer.down_is_trellis
                    and layer.gate_up_fused.has_contiguous_packed
                ):
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, TrellisLinear)
                    if use_gu_i8:
                        gate_up = layer.gate_up_fused.forward_packed_from_rotated_i8(
                            mlp_i8, mlp_sc, out_dtype=hidden.dtype
                        )
                    else:
                        gate_up = layer.gate_up_fused.forward_packed_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    if m_tok == 1 and down_lin.uses_dp4a_i8(hidden.dtype):
                        down_i8, down_sc = cuda_ext.swiglu_packed_fwht_i8(
                            gate_up,
                            down_lin.signs_in,
                            padded_in=down_lin.padded_in,
                            subspace_dim=down_lin.subspace_dim,
                        )
                        mlp_out = down_lin.forward_from_rotated_i8(
                            down_i8, down_sc, out_dtype=hidden.dtype
                        )
                    else:
                        down_rot = cuda_ext.swiglu_packed_fwht(
                            gate_up,
                            down_lin.signs_in,
                            padded_in=down_lin.padded_in,
                            subspace_dim=down_lin.subspace_dim,
                        )
                        mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
                elif layer.is_silu and layer.down_is_trellis:
                    if use_gu_i8:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated_i8(
                            mlp_i8, mlp_sc, out_dtype=hidden.dtype
                        )
                    else:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, TrellisLinear)
                    down_rot = cuda_ext.swiglu_fwht(
                        gate_o,
                        up_o,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
                else:
                    if use_gu_i8:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated_i8(
                            mlp_i8, mlp_sc, out_dtype=hidden.dtype
                        )
                    else:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                # Carry mlp_out into the next layer's residual_rmsnorm_fwht (saves 35 add launches).
                pending_mlp_out = mlp_out
            else:
                hidden = residual + attn_out
                residual = hidden
                h_mlp = layer.post_attention_layernorm(hidden)
                if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                    gate_o, up_o = layer.gate_up_fused(h_mlp)
                else:
                    gate_o = layer.gate_proj(h_mlp)
                    up_o = layer.up_proj(h_mlp)
                if use_fusions and layer.is_silu and layer.down_is_trellis:
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, TrellisLinear)
                    down_rot = cuda_ext.swiglu_fwht(
                        gate_o,
                        up_o,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
                else:
                    mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                hidden = residual + mlp_out

        if (
            use_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
        ):
            nw, n_eps, n_off = self._final_norm_params
            lm_lin = self._lm_head
            if m_tok == 1 and lm_lin.uses_dp4a_i8(hidden.dtype):
                if pending_mlp_out is not None:
                    lm_i8, lm_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
                        pending_mlp_out,
                        hidden,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                    )
                else:
                    lm_i8, lm_sc, _ = cuda_ext.residual_rmsnorm_fwht_i8(
                        hidden,
                        None,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                    )
                if (
                    greedy_argmax_only
                    and lm_lin.bias is None
                    and lm_lin.bits in (2, 3, 4)
                    and lm_lin.trellis_depth <= 10
                    and lm_lin.subspace_dim in (64, 128)
                    and cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
                ):
                    next_token = cuda_ext.trellis_gemv_v3_i8_argmax_preq(
                        lm_i8,
                        lm_sc,
                        lm_lin.packed,
                        lm_lin.tile_scales,
                        lm_lin.lut_f32,
                        lm_lin.out_features,
                        lm_lin.padded_in,
                        lm_lin.bits,
                        lm_lin.trellis_depth,
                        lm_lin.a0,
                        lm_lin.a1,
                        lm_lin.subspace_dim,
                        next_token_out=next_token_out,
                        token_id_opt=advance_token_id,
                        pos_opt=advance_pos,
                        seq_len_opt=advance_seq_len,
                        max_seq_len=self.max_seq_len,
                    )
                    return None, next_token
                logits = lm_lin.forward_from_rotated_i8(lm_i8, lm_sc, out_dtype=hidden.dtype)
            else:
                if pending_mlp_out is not None:
                    lm_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                        pending_mlp_out,
                        hidden,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                    )
                else:
                    lm_rot, _ = cuda_ext.residual_rmsnorm_fwht(
                        hidden,
                        None,
                        nw,
                        lm_lin.signs_in,
                        eps=n_eps,
                        padded_in=lm_lin.padded_in,
                        subspace_dim=lm_lin.subspace_dim,
                        weight_offset=n_off,
                    )
                logits = lm_lin.forward_from_rotated(lm_rot, out_dtype=hidden.dtype)
        else:
            if pending_mlp_out is not None:
                hidden = hidden + pending_mlp_out
            hidden = self._norm(hidden)
            logits = self._lm_head(hidden)
        if self._final_logit_softcapping is not None:
            cap = self._final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        if m_tok == 1:
            logits_2d = logits[:, 0, :]
            next_token = torch.argmax(logits_2d, dim=-1)
            return logits_2d, next_token
        next_tokens = torch.argmax(logits[0], dim=-1)
        return logits, next_tokens

    def _can_use_fused_greedy_argmax(self) -> bool:
        if not (
            self._use_cuda_v2_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
            and self._pinned_embed_weight is None
        ):
            return False
        lm_lin = self._lm_head
        return bool(
            lm_lin.uses_dp4a_i8(self.dtype)
            and lm_lin.bias is None
            and lm_lin.bits in (2, 3, 4)
            and lm_lin.trellis_depth <= 10
            and lm_lin.subspace_dim in (64, 128)
            and cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
        )

    def _forward_m1_step_body(
        self,
        token_id_2d: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        hidden_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, next_tok = self._forward_m_step_body(
            token_id_2d, pos_t, pos_t, seq_len_t, m_tok=1, hidden_override=hidden_override
        )
        assert logits is not None
        return logits, next_tok

    def _capture_m1_graph(self, pos: int) -> None:
        saved_tok = self._static_token_id.clone()
        use_pinned = self._pinned_embed_weight is not None and self._static_embed_buf is not None
        use_step_advance = bool(
            self.device.type == "cuda" and cuda_ext.is_available() and not use_pinned
        )
        if use_pinned:
            self._stage_pinned_embed_m1(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    self._static_token_id.copy_(saved_tok)
                    self._static_pos.fill_(pos)
                    self._static_seq_len.fill_(pos + 1)
                    _, next_tok_w = self._forward_m1_step_body(
                        self._static_token_id,
                        self._static_pos,
                        self._static_seq_len,
                        hidden_override=self._static_embed_buf if use_pinned else None,
                    )
                    if use_step_advance:
                        cuda_ext.step_advance(
                            self._static_token_id,
                            next_tok_w,
                            self._static_pos,
                            self._static_seq_len,
                            self.max_seq_len,
                        )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                logits, next_tok = self._forward_m1_step_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_seq_len,
                    hidden_override=self._static_embed_buf if use_pinned else None,
                )
                if use_step_advance:
                    cuda_ext.step_advance(
                        self._static_token_id,
                        next_tok,
                        self._static_pos,
                        self._static_seq_len,
                        self.max_seq_len,
                    )

        self._graph = graph
        self._static_logits = logits
        self._static_next_token = next_tok
        self._graph_captured = True
        self._graph_has_step_advance = use_step_advance
        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

    def _capture_m1_greedy_graph(self, pos: int) -> None:
        saved_tok = self._static_token_id.clone()
        next_out = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    self._static_token_id.copy_(saved_tok)
                    self._static_pos.fill_(pos)
                    self._static_seq_len.fill_(pos + 1)
                    self._forward_m_step_body(
                        self._static_token_id,
                        self._static_pos,
                        self._static_pos,
                        self._static_seq_len,
                        m_tok=1,
                        greedy_argmax_only=True,
                        advance_token_id=self._static_token_id,
                        advance_pos=self._static_pos,
                        advance_seq_len=self._static_seq_len,
                        next_token_out=next_out,
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                _, next_tok = self._forward_m_step_body(
                    self._static_token_id,
                    self._static_pos,
                    self._static_pos,
                    self._static_seq_len,
                    m_tok=1,
                    greedy_argmax_only=True,
                    advance_token_id=self._static_token_id,
                    advance_pos=self._static_pos,
                    advance_seq_len=self._static_seq_len,
                    next_token_out=next_out,
                )

        self._greedy_graph = graph
        self._greedy_next_token = next_tok
        self._greedy_graph_captured = True
        self._greedy_has_step_advance = True
        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

    def _capture_verify_graph(self, bucket_m: int, pos: int) -> None:
        ids_buf = torch.zeros((1, bucket_m), dtype=torch.long, device=self.device)
        pos_buf = torch.tensor([pos], dtype=torch.long, device=self.device)
        arange_buf = torch.arange(bucket_m, dtype=torch.long, device=self.device)
        pos_vec_buf = pos_buf + arange_buf
        seq_len_buf = torch.tensor([pos + bucket_m], dtype=torch.long, device=self.device)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    pos_vec_buf.copy_(pos_buf + arange_buf)
                    _ = self._forward_m_step_body(
                        ids_buf, pos_buf, pos_vec_buf, seq_len_buf, m_tok=bucket_m
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                pos_vec_buf.copy_(pos_buf + arange_buf)
                logits, _ = self._forward_m_step_body(
                    ids_buf, pos_buf, pos_vec_buf, seq_len_buf, m_tok=bucket_m
                )

        self._verify_graphs[bucket_m] = graph
        self._verify_static_ids[bucket_m] = ids_buf
        self._verify_static_pos[bucket_m] = pos_buf
        self._verify_static_pos_vec[bucket_m] = pos_vec_buf
        self._verify_static_seq_len[bucket_m] = seq_len_buf
        self._verify_static_logits[bucket_m] = logits
        self._verify_arange[bucket_m] = arange_buf

    def _forward_verify_bucket(
        self, verify_ids: list[int], start_pos: int
    ) -> torch.Tensor:
        """Run M=2..8 speculative verify via bucketed CUDA Graph (M in {2, 4, 8}) when active."""
        m_eff = len(verify_ids)
        if (
            not self.use_cuda_graph
            or self._pinned_embed_weight is not None
            or m_eff > 8
            or (start_pos + 8) > self.max_seq_len
        ):
            verify_t = torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            return self.forward_tokens(verify_t, start_pos=start_pos)

        bucket_m = 2 if m_eff <= 2 else (4 if m_eff <= 4 else 8)
        if (start_pos + bucket_m) > self.max_seq_len:
            verify_t = torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            return self.forward_tokens(verify_t, start_pos=start_pos)

        if bucket_m not in self._verify_graphs:
            self._capture_verify_graph(bucket_m, start_pos)

        padded_ids = verify_ids + [0] * (bucket_m - m_eff)
        self._verify_static_ids[bucket_m].copy_(
            torch.tensor([padded_ids], dtype=torch.long, device=self.device)
        )
        self._verify_static_pos[bucket_m].fill_(int(start_pos))
        self._verify_static_seq_len[bucket_m].fill_(int(start_pos + bucket_m))
        self._verify_graphs[bucket_m].replay()
        self.kv_cache.seq_len = int(start_pos + bucket_m)
        return self._verify_static_logits[bucket_m][:, :m_eff, :]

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
        if self._pinned_embed_weight is not None:
            self._stage_pinned_embed_m1(token_id)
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
                hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
            )
        self.kv_cache.seq_len = pos_i + 1
        return logits, next_tok

    def decode_one(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        """EngineStepBackend.decode_one: run a single M=1 decode step and return [1, V] logits."""
        logits, _ = self.decode_step_m1(token_ids, int(pos))
        return logits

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

    def _attend_tree_range(
        self,
        layer_idx: int,
        layer: _ExtractedLayer,
        q: torch.Tensor,
        k_tree: torch.Tensor,
        v_tree: torch.Tensor,
        start_pos: int,
        tree_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact tree-masked attention over prefix [0:start_pos] plus tree slots [start_pos:start_pos+M]."""
        m = int(q.shape[2])
        end_pos = start_pos + m
        if isinstance(self.kv_cache, StaticFP16KVCache):
            k_all = self.kv_cache.k_bufs[layer_idx][:, :, :end_pos, :].to(q.dtype)
            v_all = self.kv_cache.v_bufs[layer_idx][:, :, :end_pos, :].to(q.dtype)
        elif isinstance(self.kv_cache, StaticR4KVCache):
            k_pre = self.kv_cache._unpack_prefix(
                self.kv_cache.k_packed[layer_idx], self.kv_cache.k_scales[layer_idx], start_pos, self.kv_cache.k_bits
            )
            v_pre = self.kv_cache._unpack_prefix(
                self.kv_cache.v_packed[layer_idx], self.kv_cache.v_scales[layer_idx], start_pos, self.kv_cache.v_bits
            )
            k_all = torch.cat([k_pre.to(q.dtype), k_tree.to(q.dtype)], dim=2) if start_pos > 0 else k_tree.to(q.dtype)
            v_all = torch.cat([v_pre.to(q.dtype), v_tree.to(q.dtype)], dim=2) if start_pos > 0 else v_tree.to(q.dtype)
        else:
            # Generic fallback for E8/KVarN: unpack prefix via temporary attend or layer state.
            if isinstance(self.kv_cache, StaticE8KVCache) and start_pos > 0:
                k_pre, v_pre = self.kv_cache._layers[layer_idx].get_kv()
                k_pre = k_pre[:, :, :start_pos, : layer.head_dim].to(q.dtype)
                v_pre = v_pre[:, :, :start_pos, : layer.head_dim].to(q.dtype)
                k_all = torch.cat([k_pre, k_tree.to(q.dtype)], dim=2)
                v_all = torch.cat([v_pre, v_tree.to(q.dtype)], dim=2)
            else:
                k_all = k_tree.to(q.dtype)
                v_all = v_tree.to(q.dtype)

        prefix_mask = torch.ones((m, start_pos), dtype=torch.bool, device=q.device)
        full_mask = torch.cat([prefix_mask, tree_mask], dim=1) if start_pos > 0 else tree_mask
        gqa = layer.num_heads // layer.num_kv_heads
        if layer.attn_softcap is not None:
            k_exp = k_all.repeat_interleave(gqa, dim=1) if gqa > 1 else k_all
            v_exp = v_all.repeat_interleave(gqa, dim=1) if gqa > 1 else v_all
            scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * float(layer.scaling)
            scores = torch.tanh(scores / float(layer.attn_softcap)) * float(layer.attn_softcap)
            scores = scores.masked_fill(~full_mask.view(1, 1, m, end_pos), float("-inf"))
            weights = torch.softmax(scores, dim=-1).to(v_exp.dtype)
            return torch.matmul(weights, v_exp)
        return F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=full_mask.view(1, 1, m, end_pos),
            scale=float(layer.scaling),
            enable_gqa=(gqa > 1),
        )

    def _forward_range(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        last_only: bool = False,
        skip_lm_head: bool = False,
        ancestor_mask: torch.Tensor | None = None,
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

        tree_mask: torch.Tensor | None = None
        rope_pos: torch.Tensor | None = None
        if ancestor_mask is not None:
            tree_mask = _ancestor_mask_to_bool_2d(ancestor_mask, m, self.device)
            depths = (tree_mask.to(torch.long).sum(dim=-1) - 1).clamp_min(0)
            rope_pos = (int(start_pos) + depths).clamp(max=self.max_seq_len - 1)

        with torch.no_grad():
            hidden = self._lookup_embed(ids_2d)
            for idx, layer in enumerate(self._layers):
                residual = hidden
                h = layer.input_layernorm(hidden)

                if layer.qkv_fused is not None and layer.qkv_fused.shared_signs:
                    q_lin, k_lin, v_lin = layer.qkv_fused(h)
                    q = q_lin.view(1, m, layer.num_heads, layer.head_dim)
                    k = k_lin.view(1, m, layer.num_kv_heads, layer.head_dim)
                    v = v_lin.view(1, m, layer.num_kv_heads, layer.head_dim)
                else:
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

                if rope_pos is not None:
                    cos = layer.cos_cache.index_select(0, rope_pos).view(1, 1, m, layer.head_dim)
                    sin = layer.sin_cache.index_select(0, rope_pos).view(1, 1, m, layer.head_dim)
                else:
                    cos = layer.cos_cache[start_pos:end_pos].view(1, 1, m, layer.head_dim)
                    sin = layer.sin_cache[start_pos:end_pos].view(1, 1, m, layer.head_dim)
                q, k = _apply_rope(q, k, cos, sin)

                self.kv_cache.write_range(idx, k, v, start_pos)
                if tree_mask is not None:
                    attn_out = self._attend_tree_range(
                        idx, layer, q, k, v, start_pos=start_pos, tree_mask=tree_mask
                    )
                else:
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
                    if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                        gate_o, up_o = layer.gate_up_fused(h_mlp)
                        mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                    else:
                        mlp_out = layer.down_proj(
                            layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                        )
                    mlp_out = layer.post_feedforward_layernorm(mlp_out)
                    hidden = residual + mlp_out
                else:
                    hidden = residual + attn_out

                    residual = hidden
                    h_mlp = layer.post_attention_layernorm(hidden)
                    if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                        gate_o, up_o = layer.gate_up_fused(h_mlp)
                        mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                    else:
                        mlp_out = layer.down_proj(
                            layer.act_fn(layer.gate_proj(h_mlp)) * layer.up_proj(h_mlp)
                        )
                    hidden = residual + mlp_out

            self.kv_cache.seq_len = end_pos
            if skip_lm_head:
                return hidden[:, -1:, :]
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

    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        """Reset KV cache, prefill input_ids [1, P] into slots 0..P-1, return last-token logits [1, V]."""
        self.kv_cache.reset()
        ids_2d = self._normalize_ids_2d(input_ids)
        seq_len = int(ids_2d.shape[1])
        if seq_len <= chunk_size or chunk_size <= 0:
            return self._forward_range(ids_2d, start_pos=0, last_only=True)
        logits: torch.Tensor | None = None
        for s0 in range(0, seq_len, chunk_size):
            s1 = min(seq_len, s0 + chunk_size)
            is_last = s1 == seq_len
            out = self._forward_range(
                ids_2d[:, s0:s1],
                start_pos=s0,
                last_only=True,
                skip_lm_head=not is_last,
            )
            if is_last:
                logits = out
        assert logits is not None
        return logits

    def forward_tokens(self, token_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run batched forward for M >= 1 tokens at slots start_pos..start_pos+M-1, returning [1, M, V]."""
        return self._forward_range(token_ids, start_pos=int(start_pos), last_only=False)

    def verify_tokens(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        ancestor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """EngineStepBackend.verify_tokens: verify M=1..16 chain or tree tokens, returning [1, M, V]."""
        ids_2d = self._normalize_ids_2d(token_ids)
        m_eff = int(ids_2d.shape[1])
        if ancestor_mask is None and self.use_cuda_graph and 2 <= m_eff <= 8:
            return self._forward_verify_bucket(
                [int(t) for t in ids_2d[0].detach().cpu().tolist()],
                start_pos=int(start_pos),
            )
        return self._forward_range(
            ids_2d,
            start_pos=int(start_pos),
            last_only=False,
            ancestor_mask=ancestor_mask,
        )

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
        speculative: str | SpeculatorProtocol | None = None,
        max_draft_tokens: int = 6,
        speculator: SpeculatorProtocol | None = None,
    ) -> dict[str, Any]:
        """Generate up to max_new_tokens using CUDA-Graph M=1 decode and optional speculation."""
        injected_spec: SpeculatorProtocol | None = speculator
        spec_mode_label: str | None = None
        if isinstance(speculative, SpeculatorProtocol):
            injected_spec = speculative
            spec_mode_label = type(speculative).__name__
        elif speculative not in (None, "suffix"):
            raise ValueError(
                f"unsupported speculative mode {speculative!r}; expected None, 'suffix', or SpeculatorProtocol"
            )
        elif speculative == "suffix":
            spec_mode_label = "suffix"
        elif injected_spec is not None:
            spec_mode_label = type(injected_spec).__name__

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
                "decode_tok_per_sec": 0.0,
                "kv_compression_ratio": float(self.kv_cache.memory_stats()["compression_ratio"]),
                "cuda_graph_active": self.cuda_graph_active,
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

        active_spec: SpeculatorProtocol | None = None
        spec_drafted = 0
        spec_accepted = 0
        spec_verify_steps = 0
        spec_m1_steps = 0
        spec_emitted_decode = 0

        max_stop_len = max((len(s) for s in stop_seqs), default=0)
        stop_window = max(32, max_stop_len * 4 + 8)

        def _check_stop_seqs() -> bool:
            nonlocal clipped_text
            if not stop_seqs or self.tokenizer is None:
                return False
            if len(generated_ids) > stop_window:
                tail_decoded = self.tokenizer.decode(
                    generated_ids[-stop_window:], skip_special_tokens=True
                )
                if len(tail_decoded) >= max_stop_len and not any(
                    s in tail_decoded for s in stop_seqs
                ):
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

        if injected_spec is not None:
            active_spec = injected_spec
            active_spec.reset()
            active_spec.observe_tokens(context_ids)
        elif speculative == "suffix":
            active_spec = _BuiltinSuffixSpeculator(
                max_verify_len=min(8, max(2, int(max_draft_tokens) + 1)),
            )
            active_spec.observe_tokens(context_ids)

        pending_tok: int = first_tok
        pending_tok_t: torch.Tensor | None = first_tok_t

        # Fast 1-step async pipelined greedy CUDA-Graph loop (zero per-token CPU-GPU stall).
        if (
            not stopped
            and greedy
            and self.use_cuda_graph
            and self._pinned_embed_weight is None
            and active_spec is None
            and not stop_seqs
            and len(generated_ids) < max_new_tokens
        ):
            cur_pos = len(context_ids) - 1
            if cur_pos < self.max_seq_len:
                if self._can_use_fused_greedy_argmax():
                    if not self._greedy_graph_captured:
                        self._capture_m1_greedy_graph(cur_pos)
                    active_graph = self._greedy_graph
                    active_next_tok = self._greedy_next_token
                    active_has_advance = self._greedy_has_step_advance
                else:
                    if not self._graph_captured:
                        self._capture_m1_graph(cur_pos)
                    active_graph = self._graph
                    active_next_tok = self._static_next_token
                    active_has_advance = self._graph_has_step_advance
                assert active_graph is not None and active_next_tok is not None
                host_bufs = (
                    torch.empty((1,), dtype=torch.long, pin_memory=True),
                    torch.empty((1,), dtype=torch.long, pin_memory=True),
                )
                evs = (torch.cuda.Event(), torch.cuda.Event())
                # Enqueue step 0
                self._load_static_token_id(pending_tok_t if pending_tok_t is not None else pending_tok)
                self._static_pos.fill_(cur_pos)
                self._static_seq_len.fill_(cur_pos + 1)
                active_graph.replay()
                host_bufs[0].copy_(active_next_tok, non_blocking=True)
                evs[0].record()
                slot = 0
                in_flight_pos = cur_pos
                emitted_limit = max_new_tokens - len(generated_ids)
                enqueued = 1

                while not stopped and len(generated_ids) < max_new_tokens:
                    next_pos = in_flight_pos + 1
                    can_lookahead = (
                        enqueued < emitted_limit and next_pos < self.max_seq_len
                    )
                    next_slot = 1 - slot
                    if can_lookahead:
                        if not active_has_advance:
                            # Feed GPU-resident active_next_tok straight into next graph replay.
                            self._static_token_id.copy_(active_next_tok.view(1, 1))
                            self._static_pos.fill_(next_pos)
                            self._static_seq_len.fill_(next_pos + 1)
                        active_graph.replay()
                        host_bufs[next_slot].copy_(active_next_tok, non_blocking=True)
                        evs[next_slot].record()
                        enqueued += 1

                    evs[slot].synchronize()
                    tok_val = int(host_bufs[slot].item())
                    if _is_eos(tok_val, eos_id):
                        if can_lookahead:
                            evs[next_slot].synchronize()
                        stopped = True
                        self.kv_cache.crop(in_flight_pos + 1)
                        break
                    generated_ids.append(tok_val)
                    context_ids.append(tok_val)
                    self.kv_cache.seq_len = in_flight_pos + 1
                    if not can_lookahead:
                        break
                    slot = next_slot
                    in_flight_pos = next_pos

        while not stopped and len(generated_ids) < max_new_tokens:
            cur_pos = len(context_ids) - 1
            if cur_pos >= self.max_seq_len:
                break

            remaining = max_new_tokens - len(generated_ids)
            draft: list[int] = []
            if active_spec is not None:
                max_space = self.max_seq_len - cur_pos - 1
                draft_budget = min(int(max_draft_tokens), remaining - 1, max_space, 7)
                if draft_budget >= 1:
                    draft, _ = active_spec.propose(pending_tok, draft_budget)

            if not draft:
                tok_arg: torch.Tensor | int = (
                    pending_tok_t if (greedy and pending_tok_t is not None) else pending_tok
                )
                step_logits, next_tok_t = self.decode_step_m1(tok_arg, cur_pos)
                if greedy:
                    next_tok = int(next_tok_t.item())
                else:
                    next_tok = _sample_next_token(step_logits[0], temperature, top_p)
                if active_spec is not None:
                    spec_m1_steps += 1
                    spec_emitted_decode += 1

                if _is_eos(next_tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(next_tok)
                context_ids.append(next_tok)
                if active_spec is not None:
                    active_spec.observe_tokens([next_tok])
                pending_tok = next_tok
                pending_tok_t = next_tok_t if greedy else None
                if _check_stop_seqs():
                    stopped = True
                    break
                continue

            # Bucketed CUDA-Graph speculative multi-token verification (M = len(draft) + 1 <= 8).
            k_draft = len(draft)
            verify_ids = [pending_tok] + draft
            verify_logits = self._forward_verify_bucket(verify_ids, start_pos=cur_pos)

            n_accepted = 0
            bonus_tok: int | None = None
            if greedy:
                draft_t = torch.tensor(draft, dtype=torch.long, device=verify_logits.device)
                n_acc_t, bonus_t = _verify_greedy_prefix(verify_logits[0], draft_t)
                n_accepted = int(n_acc_t.item())
                bonus_tok = int(bonus_t.item())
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
            new_seq_len = cur_pos + 1 + n_accepted
            self.kv_cache.crop(new_seq_len)

            spec_verify_steps += 1
            spec_drafted += k_draft
            spec_accepted += n_accepted
            spec_emitted_decode += n_accepted + 1

            emitted_batch = draft[:n_accepted] + [bonus_tok]
            committed_toks: list[int] = []
            for tok in emitted_batch:
                if _is_eos(tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(tok)
                context_ids.append(tok)
                committed_toks.append(tok)
                if _check_stop_seqs() or len(generated_ids) >= max_new_tokens:
                    stopped = True
                    break

            if active_spec is not None:
                active_spec.on_verify(n_accepted, new_seq_len)
                if committed_toks:
                    active_spec.observe_tokens(committed_toks)

            pending_tok = bonus_tok
            pending_tok_t = None

        self._sync_device()
        t_end = time.perf_counter()

        prefill_ms = (t_prefill_end - t_start) * 1000.0
        decode_ms = (t_end - t_prefill_end) * 1000.0
        elapsed_sec = max(1e-9, t_end - t_start)
        decode_sec = max(1e-9, t_end - t_prefill_end)
        completion_tokens = len(generated_ids)
        tok_per_sec = (completion_tokens / elapsed_sec) if completion_tokens > 0 else 0.0
        decode_tok_per_sec = (
            (max(0, completion_tokens - 1) / decode_sec) if completion_tokens > 1 else tok_per_sec
        )

        if clipped_text is not None:
            text = clipped_text
        elif self.tokenizer is not None:
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        else:
            text = ""

        spec_stats: dict[str, Any] | None = None
        if spec_mode_label is not None:
            total_steps = spec_verify_steps + spec_m1_steps
            spec_stats = {
                "mode": spec_mode_label,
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
            "decode_tok_per_sec": decode_tok_per_sec,
            "kv_compression_ratio": float(self.kv_cache.memory_stats()["compression_ratio"]),
            "cuda_graph_active": self.cuda_graph_active,
            "speculative_stats": spec_stats,
        }
