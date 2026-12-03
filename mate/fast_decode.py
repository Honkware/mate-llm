"""Zero-Python-overhead CUDA-Graph static decode engine for MATE.

Captures the entire M=1 autoregressive transformer decode step (embedding,
all decoder layers with RoPE and static FP16 or compressed 8D E8 KV cache,
final RMSNorm, lm_head, and greedy argmax) into a single torch.cuda.CUDAGraph,
plus fast M=1..8 batched verification for speculative decoding.
"""
from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._hadamard import _fwht_torch_subspace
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
from ._trellis_dispatch import quantize_rotated_group_i8
from .double_hadamard import _is_k_eq_v_attention
from .fused_proj import FusedTrellisProjection
from .linear import TrellisLinear, maybe_pack_fp16_tile_scales
from .static_kv import (
    PagedR4KVCache,
    StaticE8KVCache,
    StaticFP16KVCache,
    StaticGemma4CompactKVCache,
    StaticKVarNKVCache,
    StaticR4KVCache,
    _fwht_last_dim_torch,
    _sdpa_attend_range,
    resolve_kv_shared_layer_owners,
    should_allow_key_centering,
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


def _verify_stochastic_prefix(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    temperature: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless stochastic speculative prefix verification for [k + 1, V] logits and [k] drafts."""
    raw = torch.nan_to_num(
        target_logits.detach().to(dtype=torch.float32),
        nan=-1e9,
        posinf=1e4,
        neginf=-1e9,
    )
    scaled = torch.nan_to_num(
        raw / float(temperature),
        nan=-1e9,
        posinf=1e4,
        neginf=-1e9,
    )
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs_all = torch.zeros_like(scaled)
        probs_all.scatter_(-1, sorted_idx, filtered)
    else:
        probs_all = torch.softmax(scaled, dim=-1)

    k = int(draft_ids.shape[0])
    dev = probs_all.device
    if k == 0:
        tok0 = torch.multinomial(probs_all[0], 1).squeeze(0)
        return torch.zeros((), dtype=torch.long, device=dev), tok0

    drafts_dev = draft_ids.to(device=dev, dtype=torch.long)
    row_idx = torch.arange(k, dtype=torch.long, device=dev)
    p_draft = probs_all[row_idx, drafts_dev]
    u = torch.rand((k,), device=dev, dtype=torch.float32)
    accept = u < p_draft
    prefix_ok = torch.cumsum((~accept).to(torch.int64), dim=0) == 0
    n_accepted = prefix_ok.to(torch.int64).sum()

    sel_probs = probs_all[n_accepted]
    rej_idx = n_accepted.clamp_max(k - 1)
    rej_tok = drafts_dev[rej_idx]
    is_reject = n_accepted < k

    rej_mask = torch.zeros_like(sel_probs)
    rej_mask.scatter_(0, rej_tok.unsqueeze(0), 1.0)
    residual = torch.where(is_reject & (rej_mask > 0.0), torch.zeros_like(sel_probs), sel_probs)
    rem_sum = residual.sum()
    has_mass = rem_sum > 1e-12
    safe_probs = torch.where(has_mass, residual / rem_sum.clamp_min(1e-12), sel_probs)
    sampled_tok = torch.multinomial(safe_probs, 1).squeeze(0)
    bonus_tok = torch.where(is_reject & (~has_mass), rej_tok, sampled_tok)
    return n_accepted, bonus_tok


_AUTO_ROUTER_FACTORY: Any = None
_DRAFT_MODEL_LOADER: Any = None


def register_auto_router_factory(factory: Any) -> None:
    """Register the default lossless router factory used by speculative='auto'."""
    global _AUTO_ROUTER_FACTORY
    _AUTO_ROUTER_FACTORY = factory


def register_draft_model_loader(loader: Any) -> None:
    """Register the optional draft-model loader used by FastDecodeRunner(draft_model=...)."""
    global _DRAFT_MODEL_LOADER
    _DRAFT_MODEL_LOADER = loader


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


def compute_x_bias_i8(x_i8: torch.Tensor) -> torch.Tensor:
    """Compute per-64-element IH4-DP4A activation bias x_bias[blk] = -255 * sum_64(x_i8)."""
    if x_i8.dtype != torch.int8:
        raise ValueError(f"x_i8 must have dtype torch.int8, got {x_i8.dtype}")
    if x_i8.numel() % 64 != 0:
        raise ValueError(f"x_i8 numel must be divisible by 64, got {x_i8.numel()}")
    if x_i8.is_cuda:
        fn = getattr(cuda_ext, "compute_x_bias_i8", None)
        if callable(fn):
            return fn(x_i8)
    blocks = x_i8.contiguous().reshape(*x_i8.shape[:-1], -1, 64)
    return (-255 * blocks.to(torch.int32).sum(dim=-1)).to(torch.int32).contiguous()


def _unpack_residual_rmsnorm_fwht_i8_result(
    res: tuple[Any, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if len(res) == 4:
        return res[0], res[1], res[2], res[3]
    return res[0], res[1], None, res[2]


def _unpack_swiglu_packed_fwht_i8_result(
    res: tuple[Any, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if len(res) == 3:
        return res[0], res[1], res[2]
    return res[0], res[1], None


def _forward_from_rotated_i8_with_bias(
    proj: Any,
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    x_bias: torch.Tensor | None = None,
    packed: bool = False,
) -> Any:
    fn = proj.forward_packed_from_rotated_i8 if packed else proj.forward_from_rotated_i8
    if x_bias is not None:
        try:
            return fn(x_i8, x_sc, out_dtype=out_dtype, x_bias=x_bias)
        except TypeError:
            pass
    return fn(x_i8, x_sc, out_dtype=out_dtype)


def _propagate_fused_sibling_metadata(
    fused: FusedTrellisProjection,
    siblings: Sequence[nn.Module],
) -> bool:
    """Propagate input_already_rotated and svh buffers onto fused_linear; reject mixed rotation."""
    rot_flags = [bool(getattr(m, "input_already_rotated", False)) for m in siblings]
    if any(rot_flags) and not all(rot_flags):
        return False
    fused_lin = fused.fused_linear
    if fused_lin is not None:
        fused_lin.input_already_rotated = bool(all(rot_flags))
        sib_svh = [getattr(m, "svh", None) for m in siblings]
        if any(s is not None for s in sib_svh):
            dev = fused_lin.packed.device
            fused_svh = torch.ones((fused_lin.out_features,), dtype=torch.float32, device=dev)
            for s, (r0, r1) in zip(sib_svh, fused._row_slices):
                if s is not None:
                    fused_svh[r0:r1] = s.detach().to(device=dev, dtype=torch.float32)
            fused_lin.register_buffer("svh", fused_svh.contiguous())
    return True


from .double_hadamard import DoubleHadamardTrellisLinear, signed_fwht as _dh_signed_fwht

_TRELLIS_LIKE = (TrellisLinear, DoubleHadamardTrellisLinear)


def _finish_dh_tensor(
    z: torch.Tensor, signs_out: torch.Tensor, subspace_dim_out: int
) -> torch.Tensor:
    if z.is_cuda and cuda_ext.is_available() and subspace_dim_out in (64, 128):
        try:
            y = cuda_ext.signed_fwht(
                z, signs_out, subspace_dim_out, inverse=True, out_dtype=z.dtype
            )
        except TypeError:
            y = cuda_ext.signed_fwht(z, signs_out, subspace_dim_out, inverse=True)
        return y if y.dtype == z.dtype else y.to(z.dtype)
    y = _dh_signed_fwht(z, signs_out, subspace_dim_out, inverse=True)
    return y if y.dtype == z.dtype else y.to(z.dtype)


def _can_defer_dh_linear(mod: nn.Module) -> bool:
    return (
        isinstance(mod, DoubleHadamardTrellisLinear)
        and mod.bias is None
        and mod.out_features == mod.inner.out_features
        and mod.subspace_dim_out in (64, 128)
    )


class _FusedDoubleHadamardProjection(nn.Module):
    """Fused sibling DoubleHadamardTrellisLinear (e.g. QKV or Gate+Up): 1 GEMV + 1 inverse FWHT."""

    def __init__(
        self,
        inner_fused: FusedTrellisProjection,
        signs_out: torch.Tensor,
        subspace_dim_out: int,
        splits: tuple[int, ...],
        biases: tuple[torch.Tensor | None, ...],
    ) -> None:
        super().__init__()
        self.inner_fused = inner_fused
        self.register_buffer("signs_out", signs_out.contiguous())
        self.subspace_dim_out = int(subspace_dim_out)
        self._splits = splits
        self._biases = biases
        self._signs_out_splits: tuple[torch.Tensor, ...] | None = None

    @property
    def fused_linear(self) -> TrellisLinear | None:
        return self.inner_fused.fused_linear

    @property
    def shared_signs(self) -> bool:
        return self.inner_fused.shared_signs

    @property
    def has_no_bias(self) -> bool:
        return all(b is None for b in self._biases)

    @property
    def signs_out_splits(self) -> tuple[torch.Tensor, ...]:
        if self._signs_out_splits is None or self._signs_out_splits[0].device != self.signs_out.device:
            self._signs_out_splits = tuple(
                s.contiguous() for s in torch.split(self.signs_out, self._splits, dim=0)
            )
        return self._signs_out_splits

    @property
    def has_contiguous_packed(self) -> bool:
        return self.inner_fused.has_contiguous_packed and self.has_no_bias

    @property
    def signs_in(self) -> torch.Tensor:
        return self.inner_fused.signs_in

    @property
    def padded_in(self) -> int:
        return self.inner_fused.padded_in

    @property
    def subspace_dim(self) -> int:
        return self.inner_fused.subspace_dim

    def uses_dp4a_i8(self, out_dtype: torch.dtype) -> bool:
        return self.inner_fused.uses_dp4a_i8(out_dtype)

    def _finish_packed(self, z: torch.Tensor) -> torch.Tensor:
        return _finish_dh_tensor(z, self.signs_out, self.subspace_dim_out)

    def _split_and_bias(self, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        parts = list(torch.split(y, self._splits, dim=-1))
        for i, b in enumerate(self._biases):
            if b is not None:
                parts[i] = parts[i] + b.to(parts[i].dtype)
        return tuple(parts)

    def _split_output(self, z: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self._split_and_bias(self._finish_packed(z))

    def forward_packed_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
        x_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = _forward_from_rotated_i8_with_bias(
            self.inner_fused, x_i8, x_scales, out_dtype=out_dtype, x_bias=x_bias, packed=True
        )
        return self._finish_packed(z)

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
        x_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        y = self.forward_packed_from_rotated_i8(x_i8, x_scales, out_dtype=out_dtype, x_bias=x_bias)
        return self._split_and_bias(y)

    def forward_packed_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        z = self.inner_fused.forward_packed_from_rotated(x_rot, out_dtype=out_dtype)
        return self._finish_packed(z)

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, ...]:
        y = self.forward_packed_from_rotated(x_rot, out_dtype=out_dtype)
        return self._split_and_bias(y)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if hasattr(self.inner_fused, "forward_packed"):
            z = self.inner_fused.forward_packed(x)
        elif self.inner_fused.has_contiguous_packed and self.inner_fused.fused_linear is not None:
            z = self.inner_fused.fused_linear(x)
        else:
            z = torch.cat(self.inner_fused(x), dim=-1)
        return self._split_and_bias(self._finish_packed(z))


def _try_fuse_siblings(siblings: Sequence[nn.Module]) -> Any:
    if FusedTrellisProjection.can_fuse(siblings, require_shared_signs=True):
        cand = FusedTrellisProjection.from_trellis_linears(siblings)
        if _propagate_fused_sibling_metadata(cand, siblings):
            return cand
    if all(isinstance(m, DoubleHadamardTrellisLinear) for m in siblings):
        dhs = [m for m in siblings if isinstance(m, DoubleHadamardTrellisLinear)]
        b_out = dhs[0].subspace_dim_out
        if all(
            m.subspace_dim_out == b_out and (m.out_features % b_out == 0)
            for m in dhs
        ):
            inners = [m.inner for m in dhs]
            if FusedTrellisProjection.can_fuse(inners, require_shared_signs=True):
                cand = FusedTrellisProjection.from_trellis_linears(inners)
                if _propagate_fused_sibling_metadata(cand, inners) and cand.has_contiguous_packed:
                    dev = cand.fused_linear.packed.device if cand.fused_linear is not None else dhs[0].signs_out.device
                    signs_out = torch.cat([m.signs_out.to(device=dev) for m in dhs], dim=0)
                    splits = tuple(int(m.out_features) for m in dhs)
                    biases = tuple(m.bias for m in dhs)
                    return _FusedDoubleHadamardProjection(cand, signs_out, b_out, splits, biases)
    return None


@dataclass(slots=True)
class _ExtractedLayer:
    input_layernorm: nn.Module
    post_attention_layernorm: nn.Module
    pre_feedforward_layernorm: nn.Module | None
    post_feedforward_layernorm: nn.Module | None
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module | None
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
    qkv_input_already_rotated: bool = False
    gate_up_input_already_rotated: bool = False
    down_input_already_rotated: bool = False
    k_eq_v: bool = False
    kv_owner_layer: int | None = None
    allow_key_centering: bool = True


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

        for proj_name in ("q_proj", "k_proj", "o_proj"):
            if not callable(getattr(attn, proj_name, None)):
                return False
        v_proj = getattr(attn, "v_proj", None)
        if v_proj is None:
            if not _is_k_eq_v_attention(attn, model):
                return False
        elif not callable(v_proj):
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
        use_screened_head: bool | str = False,
        screened_head_min_vocab: int = 131072,
        screened_head_coarse_bits: int = 2,
        draft_model: Any | None = None,
        draft_bits: int | None = None,
        gemma4_rot_dim: int | None = None,
        gemma4_kv_storage: str = "fp8",
        use_polygraph: bool = False,
        polygraph_max_m: int | None = None,
        ostinato_spec_cold_budget: int | None = None,
        ostinato_spec_min_horizon: int = 1,
        ostinato_prefetch_cb: Callable[[int, Sequence[int]], Any] | None = None,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if polygraph_max_m is not None and int(polygraph_max_m) < 1:
            raise ValueError(f"polygraph_max_m must be >= 1, got {polygraph_max_m}")
        if ostinato_spec_cold_budget is not None and int(ostinato_spec_cold_budget) < 0:
            raise ValueError(
                f"ostinato_spec_cold_budget must be >= 0, got {ostinato_spec_cold_budget}"
            )
        if int(ostinato_spec_min_horizon) < 1:
            raise ValueError(
                f"ostinato_spec_min_horizon must be >= 1, got {ostinato_spec_min_horizon}"
            )
        if kv_mode == "r4":
            kv_mode = "r4kv"
        if kv_mode not in ("e8", "fp16", "kvarn", "r4kv", "gemma4_compact"):
            raise ValueError(
                f"kv_mode must be 'e8', 'fp16', 'kvarn', 'r4kv', or 'gemma4_compact', got {kv_mode!r}"
            )
        if not is_supported_model(model):
            raise ValueError(
                f"model of type {type(model).__name__} is not supported by FastDecodeRunner "
                "(expected standard decoder stack with model.embed_tokens, model.layers, "
                "model.norm, rotary_emb, and lm_head)"
            )
        if not isinstance(use_screened_head, bool) and use_screened_head != "auto":
            raise ValueError(
                f"use_screened_head must be bool or 'auto', got {use_screened_head!r}"
            )
        if int(screened_head_coarse_bits) not in (1, 2):
            raise ValueError(
                f"screened_head_coarse_bits must be 1 or 2, got {screened_head_coarse_bits}"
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
        self.gemma4_rot_dim = gemma4_rot_dim
        self.gemma4_kv_storage = str(gemma4_kv_storage)
        self.use_polygraph = bool(use_polygraph)
        self._polygraph_max_m_arg = int(polygraph_max_m) if polygraph_max_m is not None else None
        self.ostinato_spec_cold_budget: int | None = (
            int(ostinato_spec_cold_budget) if ostinato_spec_cold_budget is not None else None
        )
        self.ostinato_spec_min_horizon: int = int(ostinato_spec_min_horizon)
        self.ostinato_prefetch_cb: Callable[[int, Sequence[int]], Any] | None = ostinato_prefetch_cb
        self._ostinato_staged_count: int = 0
        self.seed = int(seed)
        self.pin_embed_tokens = bool(pin_embed_tokens)
        self._screened_head_mode = use_screened_head
        self._screened_head_min_vocab = int(screened_head_min_vocab)
        self._screened_head_coarse_bits = int(screened_head_coarse_bits)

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
        num_kv_shared_layers = int(getattr(config, "num_kv_shared_layers", 0) or 0) if config is not None else 0
        layer_kv_owners = resolve_kv_shared_layer_owners(
            len(backbone.layers), num_kv_shared_layers, layer_types=layer_types
        )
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

            is_k_eq_v = _is_k_eq_v_attention(attn, model)
            owner_idx = layer_kv_owners[idx]
            kv_owner_layer = None if owner_idx == idx else owner_idx
            allow_key_centering = should_allow_key_centering(attn_softcap)
            v_proj_mod = getattr(attn, "v_proj", None)

            pre_ffn_norm = getattr(layer, "pre_feedforward_layernorm", None)
            post_ffn_norm = getattr(layer, "post_feedforward_layernorm", None)
            has_gemma_norms = callable(pre_ffn_norm) and callable(post_ffn_norm)

            qkv_fused: Any = None
            gate_up_fused: Any = None
            if fuse_projections:
                if v_proj_mod is not None:
                    qkv_fused = _try_fuse_siblings((attn.q_proj, attn.k_proj, v_proj_mod))
                gate_up_fused = _try_fuse_siblings((mlp.gate_proj, mlp.up_proj))

            q_norm_mod = getattr(attn, "q_norm", None)
            k_norm_mod = getattr(attn, "k_norm", None)
            o_is_trellis = isinstance(attn.o_proj, _TRELLIS_LIKE)
            o_already_rotated = bool(getattr(attn.o_proj, "input_already_rotated", False))
            skip_o_fwht = o_already_rotated
            if (
                not skip_o_fwht
                and o_is_trellis
                and head_dim in (64, 128)
                and attn.o_proj.subspace_dim == head_dim
                and attn.o_proj.padded_in == num_heads * head_dim
                and hasattr(attn.o_proj, "signs_in")
                and isinstance(attn.o_proj.signs_in, torch.Tensor)
            ):
                skip_o_fwht = bool(torch.all(attn.o_proj.signs_in == 1).item())

            qkv_input_already_rotated = bool(
                qkv_fused is not None
                and qkv_fused.fused_linear is not None
                and getattr(qkv_fused.fused_linear, "input_already_rotated", False)
            )
            gate_up_input_already_rotated = bool(
                gate_up_fused is not None
                and gate_up_fused.fused_linear is not None
                and getattr(gate_up_fused.fused_linear, "input_already_rotated", False)
            )
            down_input_already_rotated = bool(
                getattr(mlp.down_proj, "input_already_rotated", False)
            )

            extracted_layers.append(
                _ExtractedLayer(
                    input_layernorm=layer.input_layernorm,
                    post_attention_layernorm=layer.post_attention_layernorm,
                    pre_feedforward_layernorm=pre_ffn_norm if has_gemma_norms else None,
                    post_feedforward_layernorm=post_ffn_norm if has_gemma_norms else None,
                    q_proj=attn.q_proj,
                    k_proj=attn.k_proj,
                    v_proj=v_proj_mod,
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
                    down_is_trellis=isinstance(mlp.down_proj, _TRELLIS_LIKE),
                    o_is_trellis=o_is_trellis,
                    skip_o_fwht=skip_o_fwht,
                    qkv_input_already_rotated=qkv_input_already_rotated,
                    gate_up_input_already_rotated=gate_up_input_already_rotated,
                    down_input_already_rotated=down_input_already_rotated,
                    k_eq_v=is_k_eq_v,
                    kv_owner_layer=kv_owner_layer,
                    allow_key_centering=allow_key_centering,
                )
            )

        self._layers: list[_ExtractedLayer] = extracted_layers
        self._final_norm_params = _extract_rmsnorm_params(self._norm)
        self.num_layers = len(extracted_layers)
        self.n_kv_heads = n_kv_heads_ref
        self.head_dim = head_dim_ref

        embed_dim = getattr(self._embed_tokens, "embedding_dim", None)
        lm_in = getattr(self._lm_head, "in_features", None)
        cfg_hidden = getattr(config, "hidden_size", None) if config is not None else None
        if isinstance(embed_w, torch.Tensor) and embed_w.ndim == 2:
            self._hidden_size = int(embed_w.shape[1])
        elif isinstance(embed_dim, int) and embed_dim > 0:
            self._hidden_size = int(embed_dim)
        elif isinstance(lm_in, int) and lm_in > 0:
            self._hidden_size = int(lm_in)
        elif isinstance(cfg_hidden, int) and cfg_hidden > 0:
            self._hidden_size = int(cfg_hidden)
        else:
            self._hidden_size = int(self._layers[0].attn_out_dim)

        lm_out = getattr(self._lm_head, "out_features", None)
        lm_w = getattr(self._lm_head, "weight", None)
        embed_num = getattr(self._embed_tokens, "num_embeddings", None)
        cfg_vocab = getattr(config, "vocab_size", None) if config is not None else None
        if isinstance(lm_out, int) and lm_out > 0:
            self._vocab_size = int(lm_out)
        elif isinstance(lm_w, torch.Tensor) and lm_w.ndim == 2:
            self._vocab_size = int(lm_w.shape[0])
        elif isinstance(embed_w, torch.Tensor) and embed_w.ndim == 2:
            self._vocab_size = int(embed_w.shape[0])
        elif isinstance(embed_num, int) and embed_num > 0:
            self._vocab_size = int(embed_num)
        elif isinstance(cfg_vocab, int) and cfg_vocab > 0:
            self._vocab_size = int(cfg_vocab)
        else:
            self._vocab_size = 0

        if kv_mode == "fp16":
            self.kv_cache: (
                StaticFP16KVCache
                | StaticE8KVCache
                | StaticKVarNKVCache
                | StaticR4KVCache
                | StaticGemma4CompactKVCache
            ) = StaticFP16KVCache(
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
                layer_softcaps=[layer.attn_softcap for layer in extracted_layers],
            )
        elif kv_mode == "gemma4_compact":
            self.kv_cache = StaticGemma4CompactKVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                rot_dim=self.gemma4_rot_dim,
                k_eq_v_layers=[layer.k_eq_v for layer in extracted_layers],
                layer_kv_owners=layer_kv_owners,
                storage_dtype=self.gemma4_kv_storage,
                device=self.device,
                dtype=self.dtype,
                layer_softcaps=[layer.attn_softcap for layer in extracted_layers],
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
        self._has_r4_pack_dh = False
        if self._use_cuda_v2_fusions:
            try:
                self._has_r4_pack_dh = hasattr(
                    cuda_ext.get_cuda_ext(), "mate_cuda_qk_norm_rope_r4_pack_dh"
                )
            except Exception:
                self._has_r4_pack_dh = False
        _res_norm_params = inspect.signature(cuda_ext.residual_rmsnorm_fwht_i8).parameters
        self._res_rmsnorm_i8_has_dh = "dh_out_signs" in _res_norm_params
        self._res_rmsnorm_i8_dh_sub_kw = (
            "dh_subspace_dim"
            if "dh_subspace_dim" in _res_norm_params
            else ("dh_subspace_dim_out" if "dh_subspace_dim_out" in _res_norm_params else None)
        )
        _swiglu_params = inspect.signature(cuda_ext.swiglu_packed_fwht_i8).parameters
        self._swiglu_packed_i8_has_dh = "dh_out_signs" in _swiglu_params
        self._swiglu_packed_i8_dh_sub_kw = (
            "dh_subspace_dim"
            if "dh_subspace_dim" in _swiglu_params
            else ("dh_subspace_dim_out" if "dh_subspace_dim_out" in _swiglu_params else None)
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
        self._graph_r4_short: bool = False
        self._greedy_graph: Any = None
        self._greedy_graph_captured: bool = False
        self._greedy_next_token: torch.Tensor | None = None
        self._greedy_has_step_advance: bool = False
        self._greedy_graph_r4_short: bool = False
        self._pin_tok_bufs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._pin_tok_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None

        self._verify_graphs: dict[int, Any] = {}
        self._verify_static_ids: dict[int, torch.Tensor] = {}
        self._verify_host_ids: dict[int, torch.Tensor] = {}
        self._verify_static_pos: dict[int, torch.Tensor] = {}
        self._verify_static_pos_vec: dict[int, torch.Tensor] = {}
        self._verify_static_seq_len: dict[int, torch.Tensor] = {}
        self._verify_static_logits: dict[int, torch.Tensor] = {}
        self._verify_arange: dict[int, torch.Tensor] = {}
        self._verify_tap_bufs: dict[int, tuple[torch.Tensor, ...]] = {}
        self._verify_last_hidden_buf: dict[int, torch.Tensor] = {}

        self._verify_tree_graphs: dict[int, Any] = {}
        self._verify_tree_static_ids: dict[int, torch.Tensor] = {}
        self._verify_tree_host_ids: dict[int, torch.Tensor] = {}
        self._verify_tree_static_pos: dict[int, torch.Tensor] = {}
        self._verify_tree_static_pos_vec: dict[int, torch.Tensor] = {}
        self._verify_tree_host_pos_vec: dict[int, torch.Tensor] = {}
        self._verify_tree_static_seq_len: dict[int, torch.Tensor] = {}
        self._verify_tree_static_mask: dict[int, torch.Tensor] = {}
        self._verify_tree_host_mask: dict[int, torch.Tensor] = {}
        self._verify_tree_static_logits: dict[int, torch.Tensor] = {}
        self._verify_tree_tap_bufs: dict[int, tuple[torch.Tensor, ...]] = {}
        self._verify_tree_last_hidden_buf: dict[int, torch.Tensor] = {}

        default_poly_max_m = 16 if isinstance(self.kv_cache, StaticR4KVCache) else 8
        self._polygraph_max_m: int = (
            self._polygraph_max_m_arg
            if self._polygraph_max_m_arg is not None
            else default_poly_max_m
        )
        from .cuda_ext._ops_spec import OSTINATO_PLAN_SIZE

        plan_elems = (
            OSTINATO_PLAN_SIZE
            if self.ostinato_spec_cold_budget is not None
            else cuda_ext.POLYGRAPH_PLAN_SIZE
        )
        self._polygraph_plan_buf: torch.Tensor = torch.zeros(
            (plan_elems,), dtype=torch.int32, device=self.device
        )
        self._polygraph_verify_graph: Any = None
        self._polygraph_capture_count: int = 0
        self._polygraph_replay_count: int = 0
        self._polygraph_plan_generation: int = 0
        self._polygraph_last_plan: dict[str, int] = {
            "active_batch": 0,
            "max_batch": 1,
            "active_tokens": 0,
            "max_tokens": self._polygraph_max_m,
            "active_tiles": 0,
            "max_tiles": self._polygraph_max_m,
            "start_pos": 0,
            "seq_len": 0,
        }
        self._polygraph_static_ids: torch.Tensor | None = None
        self._polygraph_host_ids: torch.Tensor | None = None
        self._polygraph_static_pos: torch.Tensor | None = None
        self._polygraph_static_pos_vec: torch.Tensor | None = None
        self._polygraph_static_seq_len: torch.Tensor | None = None
        self._polygraph_static_logits: torch.Tensor | None = None
        self._polygraph_arange: torch.Tensor | None = None
        self._polygraph_tap_bufs: tuple[torch.Tensor, ...] | None = None
        self._polygraph_last_hidden_buf: torch.Tensor | None = None
        if self.use_polygraph:
            self._alloc_polygraph_io_buffers()

        self._custom_tap_layers: tuple[int, ...] | None = None
        self._last_hidden_tap: torch.Tensor | None = None
        self._last_layer_taps: tuple[torch.Tensor, ...] | None = None
        self._m1_tap_bufs: tuple[torch.Tensor, ...] | None = None
        self._m1_last_hidden_buf: torch.Tensor | None = None

        self._use_screened_head: bool = False
        self._screened_head_index: dict[str, torch.Tensor | int] | None = None
        if self._is_screened_head_eligible():
            if self._screened_head_mode is True or (
                self._screened_head_mode == "auto"
                and int(self._lm_head.out_features) >= self._screened_head_min_vocab
            ):
                lm_lin = self._lm_head
                assert isinstance(lm_lin, TrellisLinear)
                self._screened_head_index = cuda_ext.build_screened_head_index(
                    lm_lin.packed,
                    lm_lin.tile_scales,
                    lm_lin.lut_f32,
                    lm_lin.out_features,
                    lm_lin.padded_in,
                    lm_lin.bits,
                    lm_lin.trellis_depth,
                    lm_lin.a0,
                    lm_lin.a1,
                    subspace_dim=lm_lin.subspace_dim,
                    coarse_bits=self._screened_head_coarse_bits,
                )
                self._use_screened_head = True

        self._ragged_paged_kv: PagedR4KVCache | None = None
        self._ragged_fp16_k: dict[int, list[torch.Tensor]] = {}
        self._ragged_fp16_v: dict[int, list[torch.Tensor]] = {}
        self._ragged_slot_lens: dict[int, int] = {}

        self._draft_model_spec: Any = draft_model
        self._draft_bits: int | None = draft_bits
        self._default_draft_router: Any = None
        if draft_model is not None and _DRAFT_MODEL_LOADER is not None:
            try:
                self._default_draft_router = _DRAFT_MODEL_LOADER(
                    draft_model, self, draft_bits=draft_bits
                )
            except Exception as exc:
                import sys

                print(
                    f"[mate] Warning: could not load draft model {draft_model!r} ({exc}); "
                    "continuing without speculative drafter.",
                    file=sys.stderr,
                    flush=True,
                )
                self._default_draft_router = None

        from ._autotune import autotune_trellis_linears

        autotune_trellis_linears(self, out_dtype=self.dtype)

    def _is_screened_head_eligible(self) -> bool:
        if not isinstance(self._lm_head, TrellisLinear):
            return False
        lm_lin = self._lm_head
        return bool(
            lm_lin.bias is None
            and getattr(lm_lin, "svh", None) is None
            and not bool(getattr(lm_lin, "input_already_rotated", False))
            and lm_lin.bits in (2, 3, 4)
            and lm_lin.trellis_depth <= 10
            and lm_lin.subspace_dim in (64, 128)
        )

    @property
    def embed_tokens_module(self) -> nn.Module:
        return self._embed_tokens

    @property
    def lm_head_module(self) -> nn.Module:
        return self._lm_head

    @property
    def final_norm_module(self) -> nn.Module:
        return self._norm

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def screened_head_active(self) -> bool:
        return bool(self._use_screened_head and self._screened_head_index is not None)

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

    def compact_kv_path(self, start_pos: int, path_indices: Sequence[int]) -> None:
        """Compact accepted topological tree KV slots into contiguous [start_pos : start_pos + L]."""
        p_list = [int(i) for i in path_indices]
        if hasattr(self.kv_cache, "compact_range"):
            self.kv_cache.compact_range(int(start_pos), p_list)
        else:
            self.kv_cache.crop(int(start_pos) + len(p_list))

    def set_tap_layers(self, layer_ids: Sequence[int] | None) -> None:
        """Configure exact decoder layer indices tapped into hidden-state buffers."""
        if layer_ids is None:
            normalized: tuple[int, ...] | None = None
        else:
            resolved: list[int] = []
            for raw_idx in layer_ids:
                idx = int(raw_idx)
                if idx < 0:
                    idx += self.num_layers
                if idx < 0 or idx >= self.num_layers:
                    raise ValueError(
                        f"tap layer index {raw_idx} out of range for num_layers={self.num_layers}"
                    )
                resolved.append(idx)
            normalized = tuple(sorted(set(resolved)))

        if normalized == self._custom_tap_layers:
            return
        self._custom_tap_layers = normalized
        self._graph = None
        self._graph_captured = False
        self._static_logits = None
        self._static_next_token = None
        self._m1_tap_bufs = None
        self._m1_last_hidden_buf = None
        self._verify_graphs.clear()
        self._verify_static_ids.clear()
        self._verify_host_ids.clear()
        self._verify_static_pos.clear()
        self._verify_static_pos_vec.clear()
        self._verify_static_seq_len.clear()
        self._verify_static_logits.clear()
        self._verify_arange.clear()
        self._verify_tap_bufs.clear()
        self._verify_last_hidden_buf.clear()
        self._verify_tree_graphs.clear()
        self._verify_tree_static_ids.clear()
        self._verify_tree_host_ids.clear()
        self._verify_tree_static_pos.clear()
        self._verify_tree_static_pos_vec.clear()
        self._verify_tree_host_pos_vec.clear()
        self._verify_tree_static_seq_len.clear()
        self._verify_tree_static_mask.clear()
        self._verify_tree_host_mask.clear()
        self._verify_tree_static_logits.clear()
        self._verify_tree_tap_bufs.clear()
        self._verify_tree_last_hidden_buf.clear()
        self._polygraph_verify_graph = None
        self._polygraph_static_logits = None
        self._polygraph_tap_bufs = None
        self._polygraph_last_hidden_buf = None

    def _alloc_tap_buffers(
        self, bucket_m: int
    ) -> tuple[dict[int, int] | None, list[torch.Tensor] | None, torch.Tensor | None]:
        tap_ids = self._custom_tap_layers
        if not tap_ids:
            return None, None, None
        tap_layer_map = {layer_idx: slot for slot, layer_idx in enumerate(tap_ids)}
        tap_bufs = [
            torch.empty((1, bucket_m, self.hidden_size), dtype=self.dtype, device=self.device)
            for _ in tap_ids
        ]
        last_hidden_buf = torch.empty(
            (1, bucket_m, self.hidden_size), dtype=self.dtype, device=self.device
        )
        return tap_layer_map, tap_bufs, last_hidden_buf

    @staticmethod
    def _resolve_spec_tap_layers(spec: Any) -> Sequence[int] | None:
        for candidate in (
            spec,
            getattr(spec, "block_drafter", None),
            getattr(spec, "ar_drafter", None),
        ):
            if candidate is None:
                continue
            tids = getattr(candidate, "target_layer_ids", None)
            if tids is not None:
                return tids
            cfg = getattr(candidate, "config", None)
            if cfg is not None:
                tids = getattr(cfg, "target_layer_ids", None)
                if tids is not None:
                    return tids
        return None

    def _resolve_tap_layers(self, num_taps: int = 5) -> set[int]:
        if self._custom_tap_layers is not None:
            return set(self._custom_tap_layers)
        n_l = len(self._layers)
        if n_l <= 0:
            return set()
        if n_l <= num_taps:
            return set(range(n_l))
        return {int(round(i * (n_l - 1) / float(max(1, num_taps - 1)))) for i in range(num_taps)}

    def memory_stats(self) -> dict[str, Any]:
        """EngineStepBackend.memory_stats: KV cache stats plus host-pinned embed savings."""
        stats = dict(self.kv_cache.memory_stats())
        stats["embed_pinned"] = bool(self._pinned_embed_weight is not None)
        stats["embed_vram_saved_bytes"] = int(self._embed_vram_saved_bytes)
        stats["screened_head_active"] = self.screened_head_active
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

    def _call_residual_rmsnorm_fwht_i8_dh(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        signs_in: torch.Tensor,
        *,
        eps: float,
        padded_in: int,
        subspace_dim: int,
        weight_offset: float,
        dh_info: tuple[torch.Tensor, int] | None = None,
    ) -> Any:
        if dh_info is not None and self._res_rmsnorm_i8_has_dh:
            kwargs: dict[str, Any] = {
                "eps": eps,
                "padded_in": padded_in,
                "subspace_dim": subspace_dim,
                "weight_offset": weight_offset,
                "dh_out_signs": dh_info[0],
            }
            if self._res_rmsnorm_i8_dh_sub_kw is not None:
                kwargs[self._res_rmsnorm_i8_dh_sub_kw] = dh_info[1]
            return cuda_ext.residual_rmsnorm_fwht_i8(x, residual, weight, signs_in, **kwargs)
        if dh_info is not None:
            x = _finish_dh_tensor(x, dh_info[0], dh_info[1])
        return cuda_ext.residual_rmsnorm_fwht_i8(
            x,
            residual,
            weight,
            signs_in,
            eps=eps,
            padded_in=padded_in,
            subspace_dim=subspace_dim,
            weight_offset=weight_offset,
        )

    def _call_swiglu_packed_fwht_i8_dh(
        self,
        gate_up: torch.Tensor,
        signs_in: torch.Tensor,
        *,
        padded_in: int,
        subspace_dim: int,
        dh_info: tuple[torch.Tensor, int] | None = None,
    ) -> Any:
        if dh_info is not None and self._swiglu_packed_i8_has_dh:
            kwargs: dict[str, Any] = {
                "padded_in": padded_in,
                "subspace_dim": subspace_dim,
                "dh_out_signs": dh_info[0],
            }
            if self._swiglu_packed_i8_dh_sub_kw is not None:
                kwargs[self._swiglu_packed_i8_dh_sub_kw] = dh_info[1]
            return cuda_ext.swiglu_packed_fwht_i8(gate_up, signs_in, **kwargs)
        if dh_info is not None:
            gate_up = _finish_dh_tensor(gate_up, dh_info[0], dh_info[1])
        return cuda_ext.swiglu_packed_fwht_i8(
            gate_up,
            signs_in,
            padded_in=padded_in,
            subspace_dim=subspace_dim,
        )

    def _r4kv_pack_and_attend_dh(
        self,
        r4_cache: StaticR4KVCache,
        layer_idx: int,
        layer: _ExtractedLayer,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        m_tok: int,
        qkv_dh_splits: tuple[torch.Tensor, ...],
        dh_subspace_dim: int,
        o_signs: torch.Tensor | None = None,
        o_quant_i8: bool = False,
        o_subspace_dim: int | None = None,
        skip_o_fwht: bool = False,
        keep_f32: bool = False,
        seq_len_hint: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
        bk_opt, inv_freq_opt = r4_cache._active_carrier(layer_idx)
        ext = cuda_ext.get_cuda_ext()
        q_rot_4d = ext.mate_cuda_qk_norm_rope_r4_pack_dh(
            q_raw.contiguous(),
            k_raw.contiguous(),
            v_raw.contiguous(),
            q_nw,
            k_nw,
            layer.cos_cache,
            layer.sin_cache,
            pos_t,
            r4_cache.k_packed[layer_idx],
            r4_cache.k_scales[layer_idx],
            r4_cache.v_packed[layer_idx],
            r4_cache.v_scales[layer_idx],
            r4_cache.k_bits,
            r4_cache.v_bits,
            n_eps,
            w_off,
            True,
            0.0,
            bk_opt,
            qkv_dh_splits[0],
            qkv_dh_splits[1],
            qkv_dh_splits[2],
            int(dh_subspace_dim),
        )
        if m_tok > 1:
            return self._r4kv_multiq_pack_and_attend(
                r4_cache,
                layer_idx,
                layer,
                q_raw,
                k_raw,
                v_raw,
                pos_t=pos_t,
                pos_vec=None,
                m_tok=m_tok,
                ancestor_mask=None,
                qkv_dh_splits=qkv_dh_splits,
                dh_subspace_dim=dh_subspace_dim,
                o_signs=o_signs,
                o_quant_i8=o_quant_i8,
                o_subspace_dim=o_subspace_dim,
                skip_o_fwht=skip_o_fwht,
                keep_f32=keep_f32,
                seq_len_hint=seq_len_hint,
            )
        eff_seq_hint = r4_cache.max_seq_len if seq_len_hint is None else int(seq_len_hint)
        max_splits, p_out, p_m, p_l = r4_cache._ensure_scratch(layer.num_heads)
        q_for_attn = q_rot_4d[:, :, 0, :].contiguous()
        if o_quant_i8 and (o_signs is not None or skip_o_fwht):
            sub_d = r4_cache.padded_dim if o_subspace_dim is None else int(o_subspace_dim)
            o_i8, o_sc = r4_cache._ensure_o_i8_scratch(layer.num_heads, sub_d)
            cuda_ext.r4kv_decode_attn(
                q_for_attn,
                r4_cache.k_packed[layer_idx],
                r4_cache.k_scales[layer_idx],
                r4_cache.v_packed[layer_idx],
                r4_cache.v_scales[layer_idx],
                seq_len_t,
                r4_cache.k_bits,
                r4_cache.v_bits,
                float(layer.scaling),
                q_is_rotated=True,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=eff_seq_hint,
                max_splits=max_splits,
                o_signs=o_signs,
                out_i8=o_i8,
                out_sc=o_sc,
                skip_o_fwht=skip_o_fwht,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=r4_cache.dual_res_q,
            )
            return o_i8, o_sc
        if o_signs is not None:
            out = cuda_ext.r4kv_decode_attn(
                q_for_attn,
                r4_cache.k_packed[layer_idx],
                r4_cache.k_scales[layer_idx],
                r4_cache.v_packed[layer_idx],
                r4_cache.v_scales[layer_idx],
                seq_len_t,
                r4_cache.k_bits,
                r4_cache.v_bits,
                float(layer.scaling),
                q_is_rotated=True,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                seq_len_hint=eff_seq_hint,
                max_splits=max_splits,
                o_signs=o_signs,
                skip_o_fwht=skip_o_fwht,
                carrier_bk=bk_opt,
                rope_inv_freq=inv_freq_opt,
                dual_res_q=r4_cache.dual_res_q,
            )
            return out.view(1, 1, layer.num_heads * r4_cache.padded_dim)
        out = cuda_ext.r4kv_decode_attn(
            q_for_attn,
            r4_cache.k_packed[layer_idx],
            r4_cache.k_scales[layer_idx],
            r4_cache.v_packed[layer_idx],
            r4_cache.v_scales[layer_idx],
            seq_len_t,
            r4_cache.k_bits,
            r4_cache.v_bits,
            float(layer.scaling),
            q_is_rotated=True,
            partial_out=p_out,
            partial_m=p_m,
            partial_l=p_l,
            seq_len_hint=eff_seq_hint,
            max_splits=max_splits,
            carrier_bk=bk_opt,
            rope_inv_freq=inv_freq_opt,
            dual_res_q=r4_cache.dual_res_q,
        )
        out_4d = out.unsqueeze(2)
        if r4_cache.padded_dim > layer.head_dim:
            out_4d = out_4d[..., : layer.head_dim]
        return out_4d if keep_f32 else out_4d.to(q_raw.dtype)

    def _r4kv_multiq_pack_and_attend(
        self,
        r4_cache: StaticR4KVCache,
        layer_idx: int,
        layer: _ExtractedLayer,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        pos_t: torch.Tensor,
        pos_vec: torch.Tensor | None,
        m_tok: int,
        ancestor_mask: torch.Tensor | None = None,
        qkv_dh_splits: tuple[torch.Tensor, ...] | None = None,
        dh_subspace_dim: int = 0,
        o_signs: torch.Tensor | None = None,
        o_quant_i8: bool = False,
        o_subspace_dim: int | None = None,
        skip_o_fwht: bool = False,
        keep_f32: bool = False,
        seq_len_hint: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
        bk_opt, _ = r4_cache._active_carrier(layer_idx)
        q_rot_4d = cuda_ext.qk_norm_rope_r4_pack(
            q_raw,
            k_raw,
            v_raw,
            q_nw,
            k_nw,
            layer.cos_cache,
            layer.sin_cache,
            pos_t,
            r4_cache.k_packed[layer_idx],
            r4_cache.k_scales[layer_idx],
            r4_cache.v_packed[layer_idx],
            r4_cache.v_scales[layer_idx],
            r4_cache.k_bits,
            r4_cache.v_bits,
            norm_eps=n_eps,
            weight_offset=w_off,
            rotate_q=True,
            carrier_bk=bk_opt,
            q_dh_signs=qkv_dh_splits[0] if qkv_dh_splits is not None else None,
            k_dh_signs=qkv_dh_splits[1] if qkv_dh_splits is not None else None,
            v_dh_signs=qkv_dh_splits[2] if qkv_dh_splits is not None else None,
            dh_subspace_dim=int(dh_subspace_dim) if qkv_dh_splits is not None else 0,
            rope_pos_vec=pos_vec,
        )
        if bk_opt is not None:
            return r4_cache.tree_verify_attend(
                layer_idx,
                q_rot_4d,
                prefix_len=pos_t,
                scaling=layer.scaling,
                ancestor_mask=ancestor_mask,
                tree_pos=pos_vec if ancestor_mask is not None else None,
                q_is_rotated=True,
            )
        eff_seq_hint = r4_cache.max_seq_len if seq_len_hint is None else int(seq_len_hint)
        max_splits, p_out, p_m, p_l = r4_cache._ensure_multiq_scratch(layer.num_heads, m_tok)
        if o_quant_i8 and (o_signs is not None or skip_o_fwht):
            sub_d = r4_cache.padded_dim if o_subspace_dim is None else int(o_subspace_dim)
            o_i8, o_sc = r4_cache._ensure_o_i8_scratch(layer.num_heads, sub_d, m_tok=m_tok)
            cuda_ext.r4kv_multiq_tree_verify(
                q_rot_4d,
                r4_cache.k_packed[layer_idx],
                r4_cache.k_scales[layer_idx],
                r4_cache.v_packed[layer_idx],
                r4_cache.v_scales[layer_idx],
                pos_t,
                r4_cache.k_bits,
                r4_cache.v_bits,
                float(layer.scaling),
                q_is_rotated=True,
                tree_mask=ancestor_mask,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                prefix_len_hint=eff_seq_hint,
                max_splits=max_splits,
                o_signs=o_signs,
                out_i8=o_i8,
                out_sc=o_sc,
                skip_o_fwht=skip_o_fwht,
            )
            return o_i8, o_sc
        if o_signs is not None:
            out = cuda_ext.r4kv_multiq_tree_verify(
                q_rot_4d,
                r4_cache.k_packed[layer_idx],
                r4_cache.k_scales[layer_idx],
                r4_cache.v_packed[layer_idx],
                r4_cache.v_scales[layer_idx],
                pos_t,
                r4_cache.k_bits,
                r4_cache.v_bits,
                float(layer.scaling),
                q_is_rotated=True,
                tree_mask=ancestor_mask,
                partial_out=p_out,
                partial_m=p_m,
                partial_l=p_l,
                prefix_len_hint=eff_seq_hint,
                max_splits=max_splits,
                o_signs=o_signs,
                skip_o_fwht=skip_o_fwht,
            )
            return out.view(1, m_tok, layer.num_heads * r4_cache.padded_dim)
        out = cuda_ext.r4kv_multiq_tree_verify(
            q_rot_4d,
            r4_cache.k_packed[layer_idx],
            r4_cache.k_scales[layer_idx],
            r4_cache.v_packed[layer_idx],
            r4_cache.v_scales[layer_idx],
            pos_t,
            r4_cache.k_bits,
            r4_cache.v_bits,
            float(layer.scaling),
            q_is_rotated=True,
            tree_mask=ancestor_mask,
            partial_out=p_out,
            partial_m=p_m,
            partial_l=p_l,
            prefix_len_hint=eff_seq_hint,
            max_splits=max_splits,
        )
        if r4_cache.padded_dim > layer.head_dim:
            out = out[..., : layer.head_dim]
        return out if keep_f32 else out.to(q_raw.dtype)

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
        r4_seq_len_hint: int | None = None,
        ancestor_mask: torch.Tensor | None = None,
        tap_layer_map: dict[int, int] | None = None,
        tap_bufs: list[torch.Tensor] | None = None,
        last_hidden_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        use_fusions = self._use_cuda_v2_fusions and m_tok <= 16
        use_fused_e8 = (
            use_fusions
            and ancestor_mask is None
            and isinstance(self.kv_cache, StaticE8KVCache)
            and self.kv_cache.can_use_fused_qk_rope_e8()
            and m_tok in (1, 2, 4, 8)
        )
        use_fused_r4 = (
            use_fusions
            and isinstance(self.kv_cache, StaticR4KVCache)
            and self.kv_cache.can_use_fused_qk_rope_r4()
            and (m_tok == 1 or (m_tok <= 16 and (ancestor_mask is None or ancestor_mask.ndim == 1)))
        )

        hidden = hidden_override if hidden_override is not None else self._lookup_embed(token_ids_2d)
        pending_mlp_out: torch.Tensor | None = None
        pending_mlp_dh: tuple[torch.Tensor, int] | None = None
        has_bhsd_fwht = use_fusions and hasattr(cuda_ext, "bhsd_to_fwht")

        for idx, layer in enumerate(self._layers):
            can_fuse_qk = (
                (use_fused_e8 or use_fused_r4)
                and layer.sliding_window is None
                and layer.attn_softcap is None
                and layer.kv_owner_layer is None
                and not isinstance(self.kv_cache, StaticGemma4CompactKVCache)
                and (layer.q_norm is None or layer.q_norm_params is not None)
                and (layer.k_norm is None or layer.k_norm_params is not None)
            )
            defer_qkv_dh = (
                can_fuse_qk
                and use_fused_r4
                and self._has_r4_pack_dh
                and isinstance(layer.qkv_fused, _FusedDoubleHadamardProjection)
                and layer.qkv_fused.has_no_bias
                and layer.qkv_fused.subspace_dim_out in (64, 128)
                and (layer.head_dim % layer.qkv_fused.subspace_dim_out == 0)
            )
            qkv_dh_args: tuple[tuple[torch.Tensor, ...], int] | None = None

            # 1) Cross-layer residual carry + Input RMSNorm + Q/K/V projections.
            if (
                use_fusions
                and layer.qkv_fused is not None
                and layer.qkv_fused.shared_signs
                and not layer.qkv_input_already_rotated
                and layer.in_norm_params is not None
            ):
                nw, n_eps, n_off = layer.in_norm_params
                use_qkv_i8 = layer.qkv_fused.uses_dp4a_i8(hidden.dtype)
                if use_qkv_i8:
                    if pending_mlp_out is not None:
                        x_i8, x_sc, x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                            self._call_residual_rmsnorm_fwht_i8_dh(
                                pending_mlp_out,
                                hidden,
                                nw,
                                layer.qkv_fused.signs_in,
                                eps=n_eps,
                                padded_in=layer.qkv_fused.padded_in,
                                subspace_dim=layer.qkv_fused.subspace_dim,
                                weight_offset=n_off,
                                dh_info=pending_mlp_dh,
                            )
                        )
                        assert hidden_new is not None
                        hidden = hidden_new
                        pending_mlp_out = None
                        pending_mlp_dh = None
                    else:
                        x_i8, x_sc, x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                            cuda_ext.residual_rmsnorm_fwht_i8(
                                hidden,
                                None,
                                nw,
                                layer.qkv_fused.signs_in,
                                eps=n_eps,
                                padded_in=layer.qkv_fused.padded_in,
                                subspace_dim=layer.qkv_fused.subspace_dim,
                                weight_offset=n_off,
                            )
                        )
                    residual = hidden
                    if defer_qkv_dh:
                        assert isinstance(layer.qkv_fused, _FusedDoubleHadamardProjection)
                        q_lin, k_lin, v_lin = _forward_from_rotated_i8_with_bias(
                            layer.qkv_fused.inner_fused,
                            x_i8,
                            x_sc,
                            out_dtype=hidden.dtype,
                            x_bias=x_bias,
                        )
                        qkv_dh_args = (
                            layer.qkv_fused.signs_out_splits,
                            layer.qkv_fused.subspace_dim_out,
                        )
                    else:
                        q_lin, k_lin, v_lin = _forward_from_rotated_i8_with_bias(
                            layer.qkv_fused, x_i8, x_sc, out_dtype=hidden.dtype, x_bias=x_bias
                        )
                else:
                    if pending_mlp_out is not None:
                        if pending_mlp_dh is not None:
                            pending_mlp_out = _finish_dh_tensor(
                                pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                            )
                            pending_mlp_dh = None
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
                    if defer_qkv_dh:
                        assert isinstance(layer.qkv_fused, _FusedDoubleHadamardProjection)
                        q_lin, k_lin, v_lin = layer.qkv_fused.inner_fused.forward_from_rotated(
                            x_rot, out_dtype=hidden.dtype
                        )
                        qkv_dh_args = (
                            layer.qkv_fused.signs_out_splits,
                            layer.qkv_fused.subspace_dim_out,
                        )
                    else:
                        q_lin, k_lin, v_lin = layer.qkv_fused.forward_from_rotated(
                            x_rot, out_dtype=hidden.dtype
                        )
                q_raw = q_lin.view(1, m_tok, layer.num_heads, layer.head_dim)
                k_raw = k_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                v_raw = v_lin.view(1, m_tok, layer.num_kv_heads, layer.head_dim)
            else:
                if pending_mlp_out is not None:
                    if pending_mlp_dh is not None:
                        pending_mlp_out = _finish_dh_tensor(
                            pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                        )
                        pending_mlp_dh = None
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
                    if layer.v_proj is not None:
                        v_raw = layer.v_proj(h).view(1, m_tok, layer.num_kv_heads, layer.head_dim)
                    else:
                        v_raw = k_raw

            # 2) QK-Norm + RoPE + KV write + causal attention.
            o_done = False
            attn_out_dh: tuple[torch.Tensor, int] | None = None
            if (
                can_fuse_qk
                and isinstance(self.kv_cache, StaticR4KVCache)
                and (m_tok == 1 or (m_tok <= 16 and self.kv_cache._active_carrier(idx)[0] is None))
                and has_bhsd_fwht
                and layer.o_is_trellis
                and layer.head_dim in (64, 128, 256, 512)
                and self.kv_cache.padded_dim == layer.head_dim
                and isinstance(layer.o_proj, _TRELLIS_LIKE)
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
                can_defer_o_dh = (
                    self._res_rmsnorm_i8_has_dh
                    and _can_defer_dh_linear(o_lin)
                    and layer.pre_feedforward_layernorm is None
                    and use_fusions
                    and layer.gate_up_fused is not None
                    and layer.gate_up_fused.shared_signs
                    and not layer.gate_up_input_already_rotated
                    and layer.post_attn_norm_params is not None
                    and layer.gate_up_fused.uses_dp4a_i8(hidden.dtype)
                )
                if o_lin.uses_dp4a_i8(hidden.dtype):
                    if m_tok > 1:
                        o_res = self._r4kv_multiq_pack_and_attend(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            pos_vec=pos_vec,
                            m_tok=m_tok,
                            ancestor_mask=ancestor_mask,
                            qkv_dh_splits=qkv_dh_args[0] if qkv_dh_args is not None else None,
                            dh_subspace_dim=qkv_dh_args[1] if qkv_dh_args is not None else 0,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=True,
                            o_subspace_dim=o_lin.subspace_dim,
                            skip_o_fwht=use_skip_o_fwht,
                            seq_len_hint=r4_seq_len_hint,
                        )
                        assert isinstance(o_res, tuple)
                        o_i8, o_sc = o_res
                    elif qkv_dh_args is not None:
                        o_res = self._r4kv_pack_and_attend_dh(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            m_tok=m_tok,
                            qkv_dh_splits=qkv_dh_args[0],
                            dh_subspace_dim=qkv_dh_args[1],
                            o_signs=o_lin.signs_in,
                            o_quant_i8=True,
                            o_subspace_dim=o_lin.subspace_dim,
                            skip_o_fwht=use_skip_o_fwht,
                            seq_len_hint=r4_seq_len_hint,
                        )
                        assert isinstance(o_res, tuple)
                        o_i8, o_sc = o_res
                    elif self._r4_fused_has_skip_o_fwht:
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
                            seq_len_hint=r4_seq_len_hint,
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
                            seq_len_hint=(r4_cache.max_seq_len if r4_seq_len_hint is None else int(r4_seq_len_hint)),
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
                            seq_len_hint=r4_seq_len_hint,
                        )
                    if can_defer_o_dh:
                        assert isinstance(o_lin, DoubleHadamardTrellisLinear)
                        attn_out = o_lin.inner.forward_from_rotated_i8(
                            o_i8, o_sc, out_dtype=hidden.dtype
                        )
                        attn_out_dh = (o_lin.signs_out, o_lin.subspace_dim_out)
                    else:
                        attn_out = o_lin.forward_from_rotated_i8(o_i8, o_sc, out_dtype=hidden.dtype)
                else:
                    if m_tok > 1:
                        o_rot = self._r4kv_multiq_pack_and_attend(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            pos_vec=pos_vec,
                            m_tok=m_tok,
                            ancestor_mask=ancestor_mask,
                            qkv_dh_splits=qkv_dh_args[0] if qkv_dh_args is not None else None,
                            dh_subspace_dim=qkv_dh_args[1] if qkv_dh_args is not None else 0,
                            o_signs=o_lin.signs_in,
                            o_quant_i8=False,
                            skip_o_fwht=use_skip_o_fwht,
                            seq_len_hint=r4_seq_len_hint,
                        )
                    elif qkv_dh_args is not None:
                        o_rot = self._r4kv_pack_and_attend_dh(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            m_tok=m_tok,
                            qkv_dh_splits=qkv_dh_args[0],
                            dh_subspace_dim=qkv_dh_args[1],
                            o_signs=o_lin.signs_in,
                            o_quant_i8=False,
                            skip_o_fwht=use_skip_o_fwht,
                            seq_len_hint=r4_seq_len_hint,
                        )
                    elif self._r4_fused_has_skip_o_fwht:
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
                            seq_len_hint=r4_seq_len_hint,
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
                            seq_len_hint=(r4_cache.max_seq_len if r4_seq_len_hint is None else int(r4_seq_len_hint)),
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
                            seq_len_hint=r4_seq_len_hint,
                        )
                    assert isinstance(o_rot, torch.Tensor)
                    if can_defer_o_dh:
                        assert isinstance(o_lin, DoubleHadamardTrellisLinear)
                        attn_out = o_lin.inner.forward_from_rotated(o_rot, out_dtype=hidden.dtype)
                        attn_out_dh = (o_lin.signs_out, o_lin.subspace_dim_out)
                    else:
                        attn_out = o_lin.forward_from_rotated(o_rot, out_dtype=hidden.dtype)
                o_done = True
            elif can_fuse_qk:
                assert isinstance(self.kv_cache, (StaticE8KVCache, StaticR4KVCache))
                if isinstance(self.kv_cache, StaticR4KVCache):
                    if m_tok > 1:
                        attn_out = self._r4kv_multiq_pack_and_attend(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            pos_vec=pos_vec,
                            m_tok=m_tok,
                            ancestor_mask=ancestor_mask,
                            qkv_dh_splits=qkv_dh_args[0] if qkv_dh_args is not None else None,
                            dh_subspace_dim=qkv_dh_args[1] if qkv_dh_args is not None else 0,
                            keep_f32=(has_bhsd_fwht and layer.o_is_trellis),
                            seq_len_hint=r4_seq_len_hint,
                        )
                    elif qkv_dh_args is not None:
                        attn_out = self._r4kv_pack_and_attend_dh(
                            self.kv_cache,
                            idx,
                            layer,
                            q_raw,
                            k_raw,
                            v_raw,
                            pos_t=pos_t,
                            seq_len_t=seq_len_t,
                            m_tok=m_tok,
                            qkv_dh_splits=qkv_dh_args[0],
                            dh_subspace_dim=qkv_dh_args[1],
                            keep_f32=(has_bhsd_fwht and layer.o_is_trellis),
                            seq_len_hint=r4_seq_len_hint,
                        )
                    else:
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
                            seq_len_hint=r4_seq_len_hint,
                        )
                else:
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

                write_pos = (
                    pos_vec
                    if isinstance(self.kv_cache, (StaticFP16KVCache, StaticGemma4CompactKVCache))
                    else pos_t
                )
                read_idx = layer.kv_owner_layer if layer.kv_owner_layer is not None else idx
                if layer.kv_owner_layer is None:
                    self.kv_cache.write_m_graph(idx, k, v, write_pos)
                if ancestor_mask is not None and isinstance(self.kv_cache, StaticR4KVCache):
                    attn_out = self.kv_cache.tree_verify_attend(
                        read_idx,
                        q,
                        prefix_len=pos_t,
                        scaling=layer.scaling,
                        ancestor_mask=ancestor_mask,
                        tree_pos=pos_vec,
                        q_is_rotated=False,
                    )
                else:
                    attn_out = self.kv_cache.attend_m_graph(
                        read_idx,
                        q,
                        pos_vec
                        if isinstance(self.kv_cache, (StaticFP16KVCache, StaticGemma4CompactKVCache))
                        else pos_t,
                        seq_len_t=seq_len_t,
                        scaling=layer.scaling,
                        sliding_window=layer.sliding_window,
                        softcap=layer.attn_softcap,
                    )

            if o_done:
                pass
            elif has_bhsd_fwht and layer.o_is_trellis and not layer.skip_o_fwht:
                o_lin = layer.o_proj
                assert isinstance(o_lin, _TRELLIS_LIKE)
                if o_lin.uses_dp4a_i8(hidden.dtype):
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
                and not layer.gate_up_input_already_rotated
                and layer.post_attn_norm_params is not None
            ):
                nw, n_eps, n_off = layer.post_attn_norm_params
                use_gu_i8 = layer.gate_up_fused.uses_dp4a_i8(hidden.dtype)
                mlp_x_bias: torch.Tensor | None = None
                if use_gu_i8:
                    mlp_i8, mlp_sc, mlp_x_bias, hidden_new = _unpack_residual_rmsnorm_fwht_i8_result(
                        self._call_residual_rmsnorm_fwht_i8_dh(
                            attn_out,
                            residual,
                            nw,
                            layer.gate_up_fused.signs_in,
                            eps=n_eps,
                            padded_in=layer.gate_up_fused.padded_in,
                            subspace_dim=layer.gate_up_fused.subspace_dim,
                            weight_offset=n_off,
                            dh_info=attn_out_dh,
                        )
                    )
                    attn_out_dh = None
                    assert hidden_new is not None
                    hidden = hidden_new
                else:
                    if attn_out_dh is not None:
                        attn_out = _finish_dh_tensor(attn_out, attn_out_dh[0], attn_out_dh[1])
                        attn_out_dh = None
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
                    and not layer.down_input_already_rotated
                    and layer.gate_up_fused.has_contiguous_packed
                ):
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, _TRELLIS_LIKE)
                    use_down_i8 = down_lin.uses_dp4a_i8(hidden.dtype)
                    defer_gu_dh = (
                        use_down_i8
                        and self._swiglu_packed_i8_has_dh
                        and isinstance(layer.gate_up_fused, _FusedDoubleHadamardProjection)
                        and layer.gate_up_fused.has_no_bias
                        and layer.gate_up_fused.subspace_dim_out in (64, 128)
                    )
                    gu_dh_info: tuple[torch.Tensor, int] | None = None
                    if defer_gu_dh:
                        assert isinstance(layer.gate_up_fused, _FusedDoubleHadamardProjection)
                        gu_target = layer.gate_up_fused.inner_fused
                        gu_dh_info = (
                            layer.gate_up_fused.signs_out,
                            layer.gate_up_fused.subspace_dim_out,
                        )
                    else:
                        gu_target = layer.gate_up_fused
                    if use_gu_i8:
                        gate_up = _forward_from_rotated_i8_with_bias(
                            gu_target,
                            mlp_i8,
                            mlp_sc,
                            out_dtype=hidden.dtype,
                            x_bias=mlp_x_bias,
                            packed=True,
                        )
                    else:
                        gate_up = gu_target.forward_packed_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    defer_down_dh = self._res_rmsnorm_i8_has_dh and _can_defer_dh_linear(down_lin)
                    if use_down_i8:
                        down_i8, down_sc, down_x_bias = _unpack_swiglu_packed_fwht_i8_result(
                            self._call_swiglu_packed_fwht_i8_dh(
                                gate_up,
                                down_lin.signs_in,
                                padded_in=down_lin.padded_in,
                                subspace_dim=down_lin.subspace_dim,
                                dh_info=gu_dh_info,
                            )
                        )
                        if defer_down_dh:
                            assert isinstance(down_lin, DoubleHadamardTrellisLinear)
                            mlp_out = _forward_from_rotated_i8_with_bias(
                                down_lin.inner,
                                down_i8,
                                down_sc,
                                out_dtype=hidden.dtype,
                                x_bias=down_x_bias,
                            )
                            pending_mlp_dh = (down_lin.signs_out, down_lin.subspace_dim_out)
                        else:
                            mlp_out = _forward_from_rotated_i8_with_bias(
                                down_lin,
                                down_i8,
                                down_sc,
                                out_dtype=hidden.dtype,
                                x_bias=down_x_bias,
                            )
                            pending_mlp_dh = None
                    else:
                        down_rot = cuda_ext.swiglu_packed_fwht(
                            gate_up,
                            down_lin.signs_in,
                            padded_in=down_lin.padded_in,
                            subspace_dim=down_lin.subspace_dim,
                        )
                        if defer_down_dh:
                            assert isinstance(down_lin, DoubleHadamardTrellisLinear)
                            mlp_out = down_lin.inner.forward_from_rotated(
                                down_rot, out_dtype=hidden.dtype
                            )
                            pending_mlp_dh = (down_lin.signs_out, down_lin.subspace_dim_out)
                        else:
                            mlp_out = down_lin.forward_from_rotated(
                                down_rot, out_dtype=hidden.dtype
                            )
                            pending_mlp_dh = None
                elif layer.is_silu and layer.down_is_trellis and not layer.down_input_already_rotated:
                    if use_gu_i8:
                        gate_o, up_o = _forward_from_rotated_i8_with_bias(
                            layer.gate_up_fused,
                            mlp_i8,
                            mlp_sc,
                            out_dtype=hidden.dtype,
                            x_bias=mlp_x_bias,
                        )
                    else:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, _TRELLIS_LIKE)
                    down_rot = cuda_ext.swiglu_fwht(
                        gate_o,
                        up_o,
                        down_lin.signs_in,
                        padded_in=down_lin.padded_in,
                        subspace_dim=down_lin.subspace_dim,
                    )
                    mlp_out = down_lin.forward_from_rotated(down_rot, out_dtype=hidden.dtype)
                    pending_mlp_dh = None
                else:
                    if use_gu_i8:
                        gate_o, up_o = _forward_from_rotated_i8_with_bias(
                            layer.gate_up_fused,
                            mlp_i8,
                            mlp_sc,
                            out_dtype=hidden.dtype,
                            x_bias=mlp_x_bias,
                        )
                    else:
                        gate_o, up_o = layer.gate_up_fused.forward_from_rotated(
                            mlp_rot, out_dtype=hidden.dtype
                        )
                    mlp_out = layer.down_proj(layer.act_fn(gate_o) * up_o)
                    pending_mlp_dh = None
                # Carry mlp_out into the next layer's residual_rmsnorm_fwht (saves 35 add launches).
                pending_mlp_out = mlp_out
            else:
                if attn_out_dh is not None:
                    attn_out = _finish_dh_tensor(attn_out, attn_out_dh[0], attn_out_dh[1])
                    attn_out_dh = None
                hidden = residual + attn_out
                residual = hidden
                h_mlp = layer.post_attention_layernorm(hidden)
                if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                    gate_o, up_o = layer.gate_up_fused(h_mlp)
                else:
                    gate_o = layer.gate_proj(h_mlp)
                    up_o = layer.up_proj(h_mlp)
                if (
                    use_fusions
                    and layer.is_silu
                    and layer.down_is_trellis
                    and not layer.down_input_already_rotated
                ):
                    down_lin = layer.down_proj
                    assert isinstance(down_lin, _TRELLIS_LIKE)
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

            want_layer_tap = (
                tap_layer_map is not None
                and tap_bufs is not None
                and idx in tap_layer_map
            )
            want_last_tap = last_hidden_buf is not None and idx == len(self._layers) - 1
            if want_layer_tap or want_last_tap:
                if pending_mlp_out is not None and pending_mlp_dh is not None:
                    pending_mlp_out = _finish_dh_tensor(
                        pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                    )
                    pending_mlp_dh = None
                layer_out_h = (
                    hidden + pending_mlp_out if pending_mlp_out is not None else hidden
                )
                if want_layer_tap:
                    assert tap_layer_map is not None and tap_bufs is not None
                    tap_bufs[tap_layer_map[idx]].copy_(layer_out_h)
                if want_last_tap:
                    assert last_hidden_buf is not None
                    last_hidden_buf.copy_(layer_out_h)

        if (
            use_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and not bool(getattr(self._lm_head, "input_already_rotated", False))
            and self._final_norm_params is not None
        ):
            nw, n_eps, n_off = self._final_norm_params
            lm_lin = self._lm_head
            if lm_lin.uses_dp4a_i8(hidden.dtype):
                if pending_mlp_out is not None:
                    lm_i8, lm_sc, lm_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                        self._call_residual_rmsnorm_fwht_i8_dh(
                            pending_mlp_out,
                            hidden,
                            nw,
                            lm_lin.signs_in,
                            eps=n_eps,
                            padded_in=lm_lin.padded_in,
                            subspace_dim=lm_lin.subspace_dim,
                            weight_offset=n_off,
                            dh_info=pending_mlp_dh,
                        )
                    )
                    pending_mlp_dh = None
                else:
                    lm_i8, lm_sc, lm_x_bias, _ = _unpack_residual_rmsnorm_fwht_i8_result(
                        cuda_ext.residual_rmsnorm_fwht_i8(
                            hidden,
                            None,
                            nw,
                            lm_lin.signs_in,
                            eps=n_eps,
                            padded_in=lm_lin.padded_in,
                            subspace_dim=lm_lin.subspace_dim,
                            weight_offset=n_off,
                        )
                    )
                if (
                    greedy_argmax_only
                    and m_tok == 1
                    and lm_lin.bias is None
                    and getattr(lm_lin, "svh", None) is None
                    and lm_lin.bits in (2, 3, 4)
                    and lm_lin.trellis_depth <= 10
                    and lm_lin.subspace_dim in (64, 128)
                ):
                    if (
                        self._use_screened_head
                        and self._screened_head_index is not None
                        and cuda_ext.has_screened_head_ops()
                    ):
                        sh_idx = self._screened_head_index
                        next_token = cuda_ext.screened_head_argmax_i8(
                            lm_i8,
                            lm_sc,
                            lm_lin.packed,
                            lm_lin.tile_scales,
                            lm_lin.lut_f32,
                            sh_idx["coarse_packed"],
                            sh_idx["coarse_scales"],
                            sh_idx["err_norms"],
                            lm_lin.out_features,
                            lm_lin.padded_in,
                            lm_lin.bits,
                            lm_lin.trellis_depth,
                            lm_lin.a0,
                            lm_lin.a1,
                            subspace_dim=lm_lin.subspace_dim,
                            coarse_bits=int(sh_idx["coarse_bits"]),
                            final_logit_softcapping=float(self._final_logit_softcapping or 0.0),
                            next_token_out=next_token_out,
                            token_id_opt=advance_token_id,
                            pos_opt=advance_pos,
                            seq_len_opt=advance_seq_len,
                            max_seq_len=self.max_seq_len,
                        )
                        return None, next_token
                    if cuda_ext.has_trellis_gemv_v3_i8_argmax_preq():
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
                logits = _forward_from_rotated_i8_with_bias(
                    lm_lin, lm_i8, lm_sc, out_dtype=hidden.dtype, x_bias=lm_x_bias
                )
            else:
                if pending_mlp_out is not None:
                    if pending_mlp_dh is not None:
                        pending_mlp_out = _finish_dh_tensor(
                            pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                        )
                        pending_mlp_dh = None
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
                if pending_mlp_dh is not None:
                    pending_mlp_out = _finish_dh_tensor(
                        pending_mlp_out, pending_mlp_dh[0], pending_mlp_dh[1]
                    )
                    pending_mlp_dh = None
                hidden = hidden + pending_mlp_out
            hidden = self._norm(hidden)
            if (
                greedy_argmax_only
                and m_tok == 1
                and self._use_screened_head
                and self._screened_head_index is not None
                and isinstance(self._lm_head, TrellisLinear)
            ):
                next_token = self._screened_head_argmax_from_normed(
                    hidden[:, 0, :],
                    next_token_out=next_token_out,
                    token_id_opt=advance_token_id,
                    pos_opt=advance_pos,
                    seq_len_opt=advance_seq_len,
                )
                return None, next_token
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

    def _screened_head_argmax_from_normed(
        self,
        normed_2d: torch.Tensor,
        *,
        next_token_out: torch.Tensor | None = None,
        token_id_opt: torch.Tensor | None = None,
        pos_opt: torch.Tensor | None = None,
        seq_len_opt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lm_lin = self._lm_head
        assert isinstance(lm_lin, TrellisLinear)
        assert self._screened_head_index is not None
        sh_idx = self._screened_head_index
        h_f32 = normed_2d.reshape(-1, lm_lin.in_features).to(torch.float32)
        if lm_lin.padded_in > lm_lin.in_features:
            h_f32 = F.pad(h_f32, (0, lm_lin.padded_in - lm_lin.in_features))
        if h_f32.is_cuda and cuda_ext.is_available():
            x_rot = cuda_ext.signed_fwht(h_f32.contiguous(), lm_lin.signs_in, lm_lin.subspace_dim, False)
        else:
            x_rot = _fwht_torch_subspace(h_f32.contiguous(), lm_lin.signs_in, lm_lin.subspace_dim, inverse=False)
        x_i8, x_sc = quantize_rotated_group_i8(x_rot, subspace_dim=lm_lin.subspace_dim)
        return cuda_ext.screened_head_argmax_i8(
            x_i8,
            x_sc,
            lm_lin.packed,
            lm_lin.tile_scales,
            lm_lin.lut_f32,
            sh_idx["coarse_packed"],
            sh_idx["coarse_scales"],
            sh_idx["err_norms"],
            lm_lin.out_features,
            lm_lin.padded_in,
            lm_lin.bits,
            lm_lin.trellis_depth,
            lm_lin.a0,
            lm_lin.a1,
            subspace_dim=lm_lin.subspace_dim,
            coarse_bits=int(sh_idx["coarse_bits"]),
            final_logit_softcapping=float(self._final_logit_softcapping or 0.0),
            next_token_out=next_token_out,
            token_id_opt=token_id_opt,
            pos_opt=pos_opt,
            seq_len_opt=seq_len_opt,
            max_seq_len=self.max_seq_len,
        )

    def _can_use_fused_greedy_argmax(self) -> bool:
        if not (
            self._use_cuda_v2_fusions
            and isinstance(self._lm_head, TrellisLinear)
            and self._final_norm_params is not None
            and self._pinned_embed_weight is None
        ):
            return False
        lm_lin = self._lm_head
        has_head_op = bool(
            (
                self._use_screened_head
                and self._screened_head_index is not None
                and cuda_ext.has_screened_head_ops()
            )
            or cuda_ext.has_trellis_gemv_v3_i8_argmax_preq()
        )
        return bool(
            lm_lin.uses_dp4a_i8(self.dtype)
            and lm_lin.bias is None
            and getattr(lm_lin, "svh", None) is None
            and not bool(getattr(lm_lin, "input_already_rotated", False))
            and lm_lin.bits in (2, 3, 4)
            and lm_lin.trellis_depth <= 10
            and lm_lin.subspace_dim in (64, 128)
            and has_head_op
        )

    def _forward_m1_step_body(
        self,
        token_id_2d: torch.Tensor,
        pos_t: torch.Tensor,
        seq_len_t: torch.Tensor,
        hidden_override: torch.Tensor | None = None,
        r4_seq_len_hint: int | None = None,
        tap_layer_map: dict[int, int] | None = None,
        tap_bufs: list[torch.Tensor] | None = None,
        last_hidden_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, next_tok = self._forward_m_step_body(
            token_id_2d,
            pos_t,
            pos_t,
            seq_len_t,
            m_tok=1,
            hidden_override=hidden_override,
            r4_seq_len_hint=r4_seq_len_hint,
            tap_layer_map=tap_layer_map,
            tap_bufs=tap_bufs,
            last_hidden_buf=last_hidden_buf,
        )
        assert logits is not None
        return logits, next_tok

    def _capture_m1_graph(self, pos: int, r4_short: bool | None = None) -> None:
        saved_tok = self._static_token_id.clone()
        use_pinned = self._pinned_embed_weight is not None and self._static_embed_buf is not None
        use_step_advance = bool(
            self.device.type == "cuda" and cuda_ext.is_available() and not use_pinned
        )
        use_r4_short = isinstance(self.kv_cache, StaticR4KVCache) and bool(r4_short)
        r4_hint = 511 if use_r4_short else self.max_seq_len
        tap_layer_map, tap_bufs, last_hidden_buf = self._alloc_tap_buffers(1)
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
                        r4_seq_len_hint=r4_hint,
                        tap_layer_map=tap_layer_map,
                        tap_bufs=tap_bufs,
                        last_hidden_buf=last_hidden_buf,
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
                    r4_seq_len_hint=r4_hint,
                    tap_layer_map=tap_layer_map,
                    tap_bufs=tap_bufs,
                    last_hidden_buf=last_hidden_buf,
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
        self._m1_tap_bufs = tuple(tap_bufs) if tap_bufs is not None else None
        self._m1_last_hidden_buf = last_hidden_buf
        self._graph_captured = True
        self._graph_has_step_advance = use_step_advance
        self._graph_r4_short = use_r4_short
        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

    def _capture_m1_greedy_graph(self, pos: int, r4_short: bool | None = None) -> None:
        saved_tok = self._static_token_id.clone()
        next_out = torch.zeros((1,), dtype=torch.long, device=self.device)
        use_r4_short = isinstance(self.kv_cache, StaticR4KVCache) and bool(r4_short)
        r4_hint = 511 if use_r4_short else self.max_seq_len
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
                        r4_seq_len_hint=r4_hint,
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
                    r4_seq_len_hint=r4_hint,
                )

        self._greedy_graph = graph
        self._greedy_next_token = next_tok
        self._greedy_graph_captured = True
        self._greedy_has_step_advance = True
        self._greedy_graph_r4_short = use_r4_short
        self._static_token_id.copy_(saved_tok)
        self._static_pos.fill_(pos)
        self._static_seq_len.fill_(pos + 1)

    def _capture_verify_graph(self, bucket_m: int, pos: int) -> None:
        ids_buf = torch.zeros((1, bucket_m), dtype=torch.long, device=self.device)
        pos_buf = torch.tensor([pos], dtype=torch.long, device=self.device)
        arange_buf = torch.arange(bucket_m, dtype=torch.long, device=self.device)
        pos_vec_buf = pos_buf + arange_buf
        seq_len_buf = torch.tensor([pos + bucket_m], dtype=torch.long, device=self.device)
        tap_layer_map, tap_bufs, last_hidden_buf = self._alloc_tap_buffers(bucket_m)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    pos_vec_buf.copy_(pos_buf + arange_buf)
                    _ = self._forward_m_step_body(
                        ids_buf,
                        pos_buf,
                        pos_vec_buf,
                        seq_len_buf,
                        m_tok=bucket_m,
                        tap_layer_map=tap_layer_map,
                        tap_bufs=tap_bufs,
                        last_hidden_buf=last_hidden_buf,
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                pos_vec_buf.copy_(pos_buf + arange_buf)
                logits, _ = self._forward_m_step_body(
                    ids_buf,
                    pos_buf,
                    pos_vec_buf,
                    seq_len_buf,
                    m_tok=bucket_m,
                    tap_layer_map=tap_layer_map,
                    tap_bufs=tap_bufs,
                    last_hidden_buf=last_hidden_buf,
                )

        pin = self.device.type == "cuda"
        self._verify_graphs[bucket_m] = graph
        self._verify_static_ids[bucket_m] = ids_buf
        self._verify_host_ids[bucket_m] = torch.zeros(
            (1, bucket_m), dtype=torch.long, pin_memory=pin
        )
        self._verify_static_pos[bucket_m] = pos_buf
        self._verify_static_pos_vec[bucket_m] = pos_vec_buf
        self._verify_static_seq_len[bucket_m] = seq_len_buf
        self._verify_static_logits[bucket_m] = logits
        self._verify_arange[bucket_m] = arange_buf
        if tap_bufs is not None:
            self._verify_tap_bufs[bucket_m] = tuple(tap_bufs)
        else:
            self._verify_tap_bufs.pop(bucket_m, None)
        if last_hidden_buf is not None:
            self._verify_last_hidden_buf[bucket_m] = last_hidden_buf
        else:
            self._verify_last_hidden_buf.pop(bucket_m, None)

    def _alloc_polygraph_io_buffers(self) -> None:
        max_m = self._polygraph_max_m
        pin = self.device.type == "cuda"
        self._polygraph_static_ids = torch.zeros((1, max_m), dtype=torch.long, device=self.device)
        self._polygraph_host_ids = torch.zeros((1, max_m), dtype=torch.long, pin_memory=pin)
        self._polygraph_static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._polygraph_arange = torch.arange(max_m, dtype=torch.long, device=self.device)
        self._polygraph_static_pos_vec = self._polygraph_arange.clone()
        self._polygraph_static_seq_len = torch.zeros((1,), dtype=torch.long, device=self.device)

    def _update_polygraph_plan(self, m_eff: int, start_pos: int) -> None:
        max_m = self._polygraph_max_m
        eff = int(m_eff)
        pos_i = int(start_pos)
        seq_len = pos_i + eff
        cuda_ext.polygraph_update_plan(
            self._polygraph_plan_buf,
            active_batch=1,
            max_batch=1,
            active_tokens=eff,
            max_tokens=max_m,
            active_tiles=eff,
            max_tiles=max_m,
            start_pos=pos_i,
            seq_len=seq_len,
        )
        self._polygraph_plan_generation += 1
        self._polygraph_last_plan = {
            "active_batch": 1,
            "max_batch": 1,
            "active_tokens": eff,
            "max_tokens": max_m,
            "active_tiles": eff,
            "max_tiles": max_m,
            "start_pos": pos_i,
            "seq_len": seq_len,
        }

    def polygraph_stats(self) -> dict[str, Any]:
        """Return PolyGraph single-graph verify state and last PlanBuffer fields."""
        plan_vals = [int(v) for v in self._polygraph_plan_buf.detach().cpu().tolist()]
        return {
            "enabled": bool(self.use_polygraph),
            "max_m": int(self._polygraph_max_m),
            "graph_captured": bool(self._polygraph_verify_graph is not None),
            "capture_count": int(self._polygraph_capture_count),
            "replay_count": int(self._polygraph_replay_count),
            "plan_generation": int(self._polygraph_plan_generation),
            "last_plan": dict(self._polygraph_last_plan),
            "plan_buf": plan_vals,
        }

    def compute_ostinato_spec_horizon(
        self,
        router_topk_ids: torch.Tensor,
        hot_expert_mask: torch.Tensor,
        *,
        max_horizon: int | None = None,
        cold_budget: int | None = None,
        min_horizon: int | None = None,
    ) -> int:
        """Compute router-budgeted adaptive speculative horizon inside _polygraph_plan_buf.

        Updates plan_buf[2] (active_tokens), plan_buf[4] (active_tiles), and extended
        slots plan_buf[8..11] (when len(plan_buf) >= 12) via zero-host-sync CUDA kernel
        when on GPU or exact CPU fallback.
        """
        from .cuda_ext._ops_spec import (
            OSTINATO_PLAN_SIZE,
            OSTINATO_SLOT_ADAPTIVE_HORIZON,
            OSTINATO_SLOT_COLD_BUDGET,
            OSTINATO_SLOT_PREDICTED_COLD,
            OSTINATO_SLOT_STAGING_EPOCH,
            POLYGRAPH_SLOT_ACTIVE_TOKENS,
            ostinato_budget_horizon,
        )

        eff_max = self._polygraph_max_m if max_horizon is None else min(self._polygraph_max_m, int(max_horizon))
        eff_budget = (
            int(cold_budget)
            if cold_budget is not None
            else (int(self.ostinato_spec_cold_budget) if self.ostinato_spec_cold_budget is not None else 0)
        )
        eff_min = int(min_horizon) if min_horizon is not None else int(self.ostinato_spec_min_horizon)
        ostinato_budget_horizon(
            self._polygraph_plan_buf,
            router_topk_ids,
            hot_expert_mask,
            max_horizon=eff_max,
            cold_budget=eff_budget,
            min_horizon=eff_min,
        )
        horizon = int(self._polygraph_plan_buf[POLYGRAPH_SLOT_ACTIVE_TOKENS].item())
        self._polygraph_last_plan["active_tokens"] = horizon
        self._polygraph_last_plan["active_tiles"] = horizon
        if self._polygraph_plan_buf.numel() >= OSTINATO_PLAN_SIZE:
            self._polygraph_last_plan["adaptive_horizon"] = int(
                self._polygraph_plan_buf[OSTINATO_SLOT_ADAPTIVE_HORIZON].item()
            )
            self._polygraph_last_plan["predicted_cold_experts"] = int(
                self._polygraph_plan_buf[OSTINATO_SLOT_PREDICTED_COLD].item()
            )
            self._polygraph_last_plan["cold_expert_budget"] = int(
                self._polygraph_plan_buf[OSTINATO_SLOT_COLD_BUDGET].item()
            )
            self._polygraph_last_plan["staging_epoch"] = int(
                self._polygraph_plan_buf[OSTINATO_SLOT_STAGING_EPOCH].item()
            )
        return horizon

    def stage_draft_window_cold_experts(
        self,
        predicted_experts_by_layer: dict[int, Sequence[int]],
        *,
        hot_experts_by_layer: dict[int, set[int] | Sequence[int]] | None = None,
        prefetch_cb: Callable[[int, Sequence[int]], Any] | None = None,
    ) -> dict[int, list[int]]:
        """Stage cold experts predicted across the speculative draft window asynchronously.

        Filters out experts already resident in ``hot_experts_by_layer``, deduplicates
        preserving order, and invokes ``prefetch_cb(layer_id, cold_ids)`` (or
        ``self.ostinato_prefetch_cb``) to overlap cold-expert staging with drafting.
        """
        cb = prefetch_cb if prefetch_cb is not None else self.ostinato_prefetch_cb
        staged: dict[int, list[int]] = {}
        for lid, raw_ids in predicted_experts_by_layer.items():
            layer_id = int(lid)
            hot_set: set[int] = set()
            if hot_experts_by_layer is not None and layer_id in hot_experts_by_layer:
                hot_set = {int(e) for e in hot_experts_by_layer[layer_id]}
            seen: set[int] = set()
            cold_ids: list[int] = []
            for raw_e in raw_ids:
                eid = int(raw_e)
                if eid in hot_set or eid in seen:
                    continue
                seen.add(eid)
                cold_ids.append(eid)
            if cold_ids:
                staged[layer_id] = cold_ids
                self._ostinato_staged_count += len(cold_ids)
                if cb is not None:
                    cb(layer_id, cold_ids)
        return staged

    def _capture_polygraph_verify(self, pos: int) -> None:
        max_m = self._polygraph_max_m
        if self._polygraph_static_ids is None:
            self._alloc_polygraph_io_buffers()
        assert self._polygraph_static_ids is not None
        assert self._polygraph_static_pos is not None
        assert self._polygraph_static_pos_vec is not None
        assert self._polygraph_static_seq_len is not None
        assert self._polygraph_arange is not None

        ids_buf = self._polygraph_static_ids
        pos_buf = self._polygraph_static_pos
        arange_buf = self._polygraph_arange
        pos_vec_buf = self._polygraph_static_pos_vec
        seq_len_buf = self._polygraph_static_seq_len
        pos_buf.fill_(int(pos))
        seq_len_buf.fill_(int(pos + max_m))
        tap_layer_map, tap_bufs, last_hidden_buf = self._alloc_tap_buffers(max_m)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    pos_vec_buf.copy_(pos_buf + arange_buf)
                    _ = self._forward_m_step_body(
                        ids_buf,
                        pos_buf,
                        pos_vec_buf,
                        seq_len_buf,
                        m_tok=max_m,
                        tap_layer_map=tap_layer_map,
                        tap_bufs=tap_bufs,
                        last_hidden_buf=last_hidden_buf,
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                pos_vec_buf.copy_(pos_buf + arange_buf)
                logits, _ = self._forward_m_step_body(
                    ids_buf,
                    pos_buf,
                    pos_vec_buf,
                    seq_len_buf,
                    m_tok=max_m,
                    tap_layer_map=tap_layer_map,
                    tap_bufs=tap_bufs,
                    last_hidden_buf=last_hidden_buf,
                )

        self._polygraph_verify_graph = graph
        self._polygraph_capture_count += 1
        self._polygraph_static_logits = logits
        self._polygraph_tap_bufs = tuple(tap_bufs) if tap_bufs is not None else None
        self._polygraph_last_hidden_buf = last_hidden_buf

    def _forward_verify_bucket(
        self,
        verify_ids: Sequence[int] | torch.Tensor,
        start_pos: int,
        *,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        """Run M=2..16 speculative chain verify via bucketed CUDA Graph or single PolyGraph."""
        is_dev_tensor = isinstance(verify_ids, torch.Tensor) and verify_ids.device == self.device
        ids_row = verify_ids.reshape(1, -1) if isinstance(verify_ids, torch.Tensor) else None
        m_eff = int(ids_row.shape[1]) if ids_row is not None else len(verify_ids)
        want_tap = bool(capture_hidden or self._custom_tap_layers)
        if self.use_polygraph:
            max_m = self._polygraph_max_m
            self._update_polygraph_plan(m_eff, int(start_pos))
            if (
                not self.use_cuda_graph
                or self._pinned_embed_weight is not None
                or m_eff > max_m
                or (start_pos + max_m) > self.max_seq_len
            ):
                verify_t = (
                    ids_row.to(device=self.device, dtype=torch.long)
                    if ids_row is not None
                    else torch.tensor([verify_ids], dtype=torch.long, device=self.device)
                )
                return self._forward_range(
                    verify_t, start_pos=start_pos, last_only=False, capture_hidden=want_tap
                )

            if self._polygraph_verify_graph is None:
                self._capture_polygraph_verify(start_pos)

            assert self._polygraph_host_ids is not None
            assert self._polygraph_static_ids is not None
            assert self._polygraph_static_pos is not None
            assert self._polygraph_static_seq_len is not None
            assert self._polygraph_static_logits is not None
            if is_dev_tensor:
                assert ids_row is not None
                self._polygraph_static_ids[:, :m_eff].copy_(ids_row)
                if m_eff < max_m:
                    self._polygraph_static_ids[:, m_eff:].zero_()
            else:
                host_ids = self._polygraph_host_ids
                if ids_row is not None:
                    host_ids[0, :m_eff].copy_(ids_row[0])
                else:
                    for j in range(m_eff):
                        host_ids[0, j] = int(verify_ids[j])
                if m_eff < max_m:
                    host_ids[0, m_eff:].zero_()
                self._polygraph_static_ids.copy_(
                    host_ids, non_blocking=(self.device.type == "cuda")
                )
            self._polygraph_static_pos.fill_(int(start_pos))
            self._polygraph_static_seq_len.fill_(int(start_pos + max_m))
            self._polygraph_verify_graph.replay()
            self._polygraph_replay_count += 1
            self.kv_cache.seq_len = int(start_pos + m_eff)
            if self._polygraph_tap_bufs is not None:
                self._last_layer_taps = tuple(b[:, :m_eff, :] for b in self._polygraph_tap_bufs)
            if self._polygraph_last_hidden_buf is not None:
                self._last_hidden_tap = self._polygraph_last_hidden_buf[:, :m_eff, :]
            return self._polygraph_static_logits[:, :m_eff, :]

        max_b = 16 if isinstance(self.kv_cache, StaticR4KVCache) else 8
        if (
            not self.use_cuda_graph
            or self._pinned_embed_weight is not None
            or m_eff > max_b
            or (start_pos + m_eff) > self.max_seq_len
        ):
            verify_t = (
                ids_row.to(device=self.device, dtype=torch.long)
                if ids_row is not None
                else torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            )
            return self._forward_range(
                verify_t, start_pos=start_pos, last_only=False, capture_hidden=want_tap
            )

        bucket_m = 2 if m_eff <= 2 else (4 if m_eff <= 4 else (8 if m_eff <= 8 else 16))
        if (start_pos + bucket_m) > self.max_seq_len:
            verify_t = (
                ids_row.to(device=self.device, dtype=torch.long)
                if ids_row is not None
                else torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            )
            return self._forward_range(
                verify_t, start_pos=start_pos, last_only=False, capture_hidden=want_tap
            )

        if bucket_m not in self._verify_graphs:
            self._capture_verify_graph(bucket_m, start_pos)

        if is_dev_tensor:
            assert ids_row is not None
            self._verify_static_ids[bucket_m][:, :m_eff].copy_(ids_row)
            if m_eff < bucket_m:
                self._verify_static_ids[bucket_m][:, m_eff:].zero_()
        else:
            host_ids = self._verify_host_ids[bucket_m]
            if ids_row is not None:
                host_ids[0, :m_eff].copy_(ids_row[0])
            else:
                for j in range(m_eff):
                    host_ids[0, j] = int(verify_ids[j])
            if m_eff < bucket_m:
                host_ids[0, m_eff:].zero_()
            self._verify_static_ids[bucket_m].copy_(
                host_ids, non_blocking=(self.device.type == "cuda")
            )
        self._verify_static_pos[bucket_m].fill_(int(start_pos))
        self._verify_static_seq_len[bucket_m].fill_(int(start_pos + bucket_m))
        self._verify_graphs[bucket_m].replay()
        self.kv_cache.seq_len = int(start_pos + bucket_m)
        tap_bufs = self._verify_tap_bufs.get(bucket_m)
        if tap_bufs is not None:
            self._last_layer_taps = tuple(b[:, :m_eff, :] for b in tap_bufs)
        last_buf = self._verify_last_hidden_buf.get(bucket_m)
        if last_buf is not None:
            self._last_hidden_tap = last_buf[:, :m_eff, :]
        return self._verify_static_logits[bucket_m][:, :m_eff, :]

    def _capture_verify_tree_graph(self, bucket_m: int, pos: int) -> None:
        ids_buf = torch.zeros((1, bucket_m), dtype=torch.long, device=self.device)
        pos_buf = torch.tensor([pos], dtype=torch.long, device=self.device)
        pos_vec_buf = torch.full((bucket_m,), pos, dtype=torch.long, device=self.device)
        seq_len_buf = torch.tensor([pos + bucket_m], dtype=torch.long, device=self.device)
        mask_buf = torch.ones((bucket_m,), dtype=torch.int32, device=self.device)
        tap_layer_map, tap_bufs, last_hidden_buf = self._alloc_tap_buffers(bucket_m)

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(2):
                    _ = self._forward_m_step_body(
                        ids_buf,
                        pos_buf,
                        pos_vec_buf,
                        seq_len_buf,
                        m_tok=bucket_m,
                        ancestor_mask=mask_buf,
                        tap_layer_map=tap_layer_map,
                        tap_bufs=tap_bufs,
                        last_hidden_buf=last_hidden_buf,
                    )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            with torch.no_grad():
                logits, _ = self._forward_m_step_body(
                    ids_buf,
                    pos_buf,
                    pos_vec_buf,
                    seq_len_buf,
                    m_tok=bucket_m,
                    ancestor_mask=mask_buf,
                    tap_layer_map=tap_layer_map,
                    tap_bufs=tap_bufs,
                    last_hidden_buf=last_hidden_buf,
                )

        pin = self.device.type == "cuda"
        self._verify_tree_graphs[bucket_m] = graph
        self._verify_tree_static_ids[bucket_m] = ids_buf
        self._verify_tree_host_ids[bucket_m] = torch.zeros(
            (1, bucket_m), dtype=torch.long, pin_memory=pin
        )
        self._verify_tree_static_pos[bucket_m] = pos_buf
        self._verify_tree_static_pos_vec[bucket_m] = pos_vec_buf
        self._verify_tree_host_pos_vec[bucket_m] = torch.zeros(
            (bucket_m,), dtype=torch.long, pin_memory=pin
        )
        self._verify_tree_static_seq_len[bucket_m] = seq_len_buf
        self._verify_tree_static_mask[bucket_m] = mask_buf
        self._verify_tree_host_mask[bucket_m] = torch.ones(
            (bucket_m,), dtype=torch.int32, pin_memory=pin
        )
        self._verify_tree_static_logits[bucket_m] = logits
        if tap_bufs is not None:
            self._verify_tree_tap_bufs[bucket_m] = tuple(tap_bufs)
        else:
            self._verify_tree_tap_bufs.pop(bucket_m, None)
        if last_hidden_buf is not None:
            self._verify_tree_last_hidden_buf[bucket_m] = last_hidden_buf
        else:
            self._verify_tree_last_hidden_buf.pop(bucket_m, None)

    def _forward_verify_tree_bucket(
        self,
        verify_ids: Sequence[int] | torch.Tensor,
        start_pos: int,
        ancestor_mask: torch.Tensor,
        *,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        """Run M=2..16 speculative tree verify via bucketed CUDA Graph (M in {4, 8, 16})."""
        is_dev_tensor = isinstance(verify_ids, torch.Tensor) and verify_ids.device == self.device
        ids_row = verify_ids.reshape(1, -1) if isinstance(verify_ids, torch.Tensor) else None
        m_eff = int(ids_row.shape[1]) if ids_row is not None else len(verify_ids)
        bucket_m = 4 if m_eff <= 4 else (8 if m_eff <= 8 else 16)
        want_tap = bool(capture_hidden or self._custom_tap_layers)
        if (
            not self.use_cuda_graph
            or self._pinned_embed_weight is not None
            or not isinstance(self.kv_cache, StaticR4KVCache)
            or m_eff > 16
            or (start_pos + bucket_m) > self.max_seq_len
        ):
            verify_t = (
                ids_row.to(device=self.device, dtype=torch.long)
                if ids_row is not None
                else torch.tensor([verify_ids], dtype=torch.long, device=self.device)
            )
            return self._forward_range(
                verify_t,
                start_pos=start_pos,
                last_only=False,
                ancestor_mask=ancestor_mask,
                capture_hidden=want_tap,
            )

        if ancestor_mask.ndim == 1:
            am_cpu = ancestor_mask.detach()
            if am_cpu.device.type != "cpu":
                am_cpu = am_cpu.cpu()
            mask_list = [int(v) for v in am_cpu.tolist()]
        else:
            b2d = _ancestor_mask_to_bool_2d(ancestor_mask, m_eff, torch.device("cpu"))
            mask_list = []
            for row in b2d.tolist():
                bits = 0
                for j, flag in enumerate(row):
                    if flag:
                        bits |= 1 << j
                mask_list.append(bits)

        depths = [max(0, int(b).bit_count() - 1) for b in mask_list]
        if bucket_m not in self._verify_tree_graphs:
            self._capture_verify_tree_graph(bucket_m, start_pos)

        max_p = self.max_seq_len - 1
        pad_pos_val = min(max_p, start_pos)
        host_pos_vec = self._verify_tree_host_pos_vec[bucket_m]
        host_mask = self._verify_tree_host_mask[bucket_m]
        for j in range(m_eff):
            host_pos_vec[j] = min(max_p, start_pos + depths[j])
            host_mask[j] = int(mask_list[j])
        if m_eff < bucket_m:
            host_pos_vec[m_eff:].fill_(pad_pos_val)
            host_mask[m_eff:].fill_(1)

        nb = self.device.type == "cuda"
        if is_dev_tensor:
            assert ids_row is not None
            self._verify_tree_static_ids[bucket_m][:, :m_eff].copy_(ids_row)
            if m_eff < bucket_m:
                self._verify_tree_static_ids[bucket_m][:, m_eff:].zero_()
        else:
            host_ids = self._verify_tree_host_ids[bucket_m]
            if ids_row is not None:
                host_ids[0, :m_eff].copy_(ids_row[0])
            else:
                for j in range(m_eff):
                    host_ids[0, j] = int(verify_ids[j])
            if m_eff < bucket_m:
                host_ids[0, m_eff:].zero_()
            self._verify_tree_static_ids[bucket_m].copy_(host_ids, non_blocking=nb)
        self._verify_tree_static_pos[bucket_m].fill_(int(start_pos))
        self._verify_tree_static_pos_vec[bucket_m].copy_(host_pos_vec, non_blocking=nb)
        self._verify_tree_static_seq_len[bucket_m].fill_(int(start_pos + bucket_m))
        self._verify_tree_static_mask[bucket_m].copy_(host_mask, non_blocking=nb)
        self._verify_tree_graphs[bucket_m].replay()
        self.kv_cache.seq_len = int(start_pos + bucket_m)
        tap_bufs = self._verify_tree_tap_bufs.get(bucket_m)
        if tap_bufs is not None:
            self._last_layer_taps = tuple(b[:, :m_eff, :] for b in tap_bufs)
        last_buf = self._verify_tree_last_hidden_buf.get(bucket_m)
        if last_buf is not None:
            self._last_hidden_tap = last_buf[:, :m_eff, :]
        return self._verify_tree_static_logits[bucket_m][:, :m_eff, :]

    def warmup_verify_graphs(
        self,
        buckets: Sequence[int] = (2, 4, 8),
        *,
        include_tree: bool = False,
        tree_buckets: Sequence[int] = (4, 8),
    ) -> None:
        """Pre-capture bucketed verify CUDA graphs (or single PolyGraph) before serving."""
        if not self.use_cuda_graph or self._pinned_embed_weight is not None:
            return
        saved_len = int(self.kv_cache.seq_len)
        if self.use_polygraph:
            warm_pos = max(1, min(saved_len, self.max_seq_len - self._polygraph_max_m))
            if (
                self._polygraph_verify_graph is None
                and (warm_pos + self._polygraph_max_m) <= self.max_seq_len
            ):
                self._capture_polygraph_verify(warm_pos)
        else:
            warm_pos = max(1, min(saved_len, self.max_seq_len - 16))
            for b in buckets:
                bi = int(b)
                if bi not in self._verify_graphs and (warm_pos + bi) <= self.max_seq_len:
                    self._capture_verify_graph(bi, warm_pos)
        if include_tree and isinstance(self.kv_cache, StaticR4KVCache):
            tree_warm_pos = max(1, min(saved_len, self.max_seq_len - 16))
            for tb in tree_buckets:
                tbi = int(tb)
                if tbi not in self._verify_tree_graphs and (tree_warm_pos + tbi) <= self.max_seq_len:
                    self._capture_verify_tree_graph(tbi, tree_warm_pos)
        self.kv_cache.crop(saved_len)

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
            if (not self._graph_captured) or (self._graph_r4_short and (pos_i + 1 >= 512)):
                self._capture_m1_graph(pos_i, r4_short=False)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            assert self._graph is not None
            assert self._static_logits is not None and self._static_next_token is not None
            self._graph.replay()
            self.kv_cache.seq_len = pos_i + 1
            if self._m1_tap_bufs is not None:
                self._last_layer_taps = tuple(b[:, :1, :] for b in self._m1_tap_bufs)
            if self._m1_last_hidden_buf is not None:
                self._last_hidden_tap = self._m1_last_hidden_buf[:, :1, :]
            return self._static_logits, self._static_next_token

        self._static_pos.fill_(pos_i)
        self._static_seq_len.fill_(pos_i + 1)
        tap_layer_map, tap_bufs, last_hidden_buf = self._alloc_tap_buffers(1)
        with torch.no_grad():
            logits, next_tok = self._forward_m1_step_body(
                self._static_token_id,
                self._static_pos,
                self._static_seq_len,
                hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
                tap_layer_map=tap_layer_map,
                tap_bufs=tap_bufs,
                last_hidden_buf=last_hidden_buf,
            )
        if tap_bufs is not None:
            self._last_layer_taps = tuple(tap_bufs)
        if last_hidden_buf is not None:
            self._last_hidden_tap = last_hidden_buf
        self.kv_cache.seq_len = pos_i + 1
        return logits, next_tok

    def decode_one(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        """EngineStepBackend.decode_one: run a single M=1 decode step and return [1, V] logits."""
        logits, _ = self.decode_step_m1(token_ids, int(pos))
        return logits

    def decode_step_m1_greedy(
        self,
        token_id: torch.Tensor | int,
        pos: int,
    ) -> torch.Tensor:
        """Run a single M=1 greedy argmax step (uses screened LM-head when active), returning [1]."""
        pos_i = int(pos)
        if pos_i < 0 or pos_i >= self.max_seq_len:
            raise ValueError(
                f"decode position {pos_i} out of bounds for max_seq_len={self.max_seq_len}"
            )
        self._load_static_token_id(token_id)
        if self._pinned_embed_weight is not None:
            self._stage_pinned_embed_m1(token_id)
        if (
            self.use_cuda_graph
            and self._pinned_embed_weight is None
            and self._can_use_fused_greedy_argmax()
        ):
            if (not self._greedy_graph_captured) or (self._greedy_graph_r4_short and (pos_i + 1 >= 512)):
                self._capture_m1_greedy_graph(pos_i, r4_short=False)
            self._static_pos.fill_(pos_i)
            self._static_seq_len.fill_(pos_i + 1)
            assert self._greedy_graph is not None and self._greedy_next_token is not None
            self._greedy_graph.replay()
            self.kv_cache.seq_len = pos_i + 1
            return self._greedy_next_token

        self._static_pos.fill_(pos_i)
        self._static_seq_len.fill_(pos_i + 1)
        with torch.no_grad():
            _, next_tok = self._forward_m_step_body(
                self._static_token_id,
                self._static_pos,
                self._static_pos,
                self._static_seq_len,
                m_tok=1,
                hidden_override=self._static_embed_buf if self._pinned_embed_weight is not None else None,
                greedy_argmax_only=True,
            )
        self.kv_cache.seq_len = pos_i + 1
        return next_tok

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
                k_pre, v_pre = self.kv_cache._layers[layer_idx].reconstruct_kv(
                    device=q.device, dtype=q.dtype
                )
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
        capture_hidden: bool = False,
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

        tap_set = self._resolve_tap_layers() if capture_hidden else None
        layer_taps: list[torch.Tensor] = []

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
                    if layer.v_proj is not None:
                        v = layer.v_proj(h).view(1, m, layer.num_kv_heads, layer.head_dim)
                    else:
                        v = k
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

                read_idx = layer.kv_owner_layer if layer.kv_owner_layer is not None else idx
                if layer.kv_owner_layer is None:
                    self.kv_cache.write_range(idx, k, v, start_pos)
                if tree_mask is not None:
                    attn_out = self._attend_tree_range(
                        read_idx, layer, q, k, v, start_pos=start_pos, tree_mask=tree_mask
                    )
                else:
                    attn_out = self.kv_cache.attend_range(
                        read_idx,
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

                if tap_set is not None and idx in tap_set:
                    layer_taps.append(hidden.detach())

            self.kv_cache.seq_len = end_pos
            if skip_lm_head:
                if capture_hidden:
                    normed_h = self._norm(hidden)
                    self._last_hidden_tap = normed_h.detach()
                    self._last_layer_taps = (
                        tuple(layer_taps) if layer_taps else (self._last_hidden_tap,)
                    )
                return hidden[:, -1:, :]
            if last_only:
                if capture_hidden:
                    normed_h = self._norm(hidden)
                    self._last_hidden_tap = normed_h.detach()
                    self._last_layer_taps = (
                        tuple(layer_taps) if layer_taps else (self._last_hidden_tap,)
                    )
                    hidden = normed_h[:, -1:, :]
                else:
                    hidden = self._norm(hidden[:, -1:, :])
                logits = self._lm_head(hidden)[:, 0, :]
            else:
                hidden = self._norm(hidden)
                if capture_hidden:
                    self._last_hidden_tap = hidden.detach()
                    self._last_layer_taps = (
                        tuple(layer_taps) if layer_taps else (self._last_hidden_tap,)
                    )
                logits = self._lm_head(hidden)
            if self._final_logit_softcapping is not None:
                cap = self._final_logit_softcapping
                logits = torch.tanh(logits / cap) * cap
            return logits

    def prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 512,
        *,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        """Reset KV cache, prefill input_ids [1, P] into slots 0..P-1, return last-token logits [1, V]."""
        self.kv_cache.reset()
        ids_2d = self._normalize_ids_2d(input_ids)
        seq_len = int(ids_2d.shape[1])
        if seq_len <= chunk_size or chunk_size <= 0:
            return self._forward_range(
                ids_2d, start_pos=0, last_only=True, capture_hidden=bool(capture_hidden)
            )
        logits: torch.Tensor | None = None
        acc_hidden: list[torch.Tensor] = []
        acc_layer_taps: list[list[torch.Tensor]] | None = None
        for s0 in range(0, seq_len, chunk_size):
            s1 = min(seq_len, s0 + chunk_size)
            is_last = s1 == seq_len
            out = self._forward_range(
                ids_2d[:, s0:s1],
                start_pos=s0,
                last_only=True,
                skip_lm_head=not is_last,
                capture_hidden=bool(capture_hidden),
            )
            if capture_hidden:
                if self._last_hidden_tap is not None:
                    acc_hidden.append(self._last_hidden_tap)
                if self._last_layer_taps is not None:
                    if acc_layer_taps is None:
                        acc_layer_taps = [[t] for t in self._last_layer_taps]
                    else:
                        for i, t in enumerate(self._last_layer_taps):
                            acc_layer_taps[i].append(t)
            if is_last:
                logits = out
        if capture_hidden:
            if acc_hidden:
                self._last_hidden_tap = (
                    acc_hidden[0] if len(acc_hidden) == 1 else torch.cat(acc_hidden, dim=1)
                )
            if acc_layer_taps is not None:
                self._last_layer_taps = tuple(
                    chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
                    for chunks in acc_layer_taps
                )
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
        *,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        """EngineStepBackend.verify_tokens: verify M=1..16 chain or tree tokens, returning [1, M, V]."""
        ids_2d = self._normalize_ids_2d(token_ids)
        m_eff = int(ids_2d.shape[1])
        graph_tap_ok = (not capture_hidden) or bool(self._custom_tap_layers)
        if self.use_polygraph and ancestor_mask is None:
            if graph_tap_ok and 1 <= m_eff <= self._polygraph_max_m:
                return self._forward_verify_bucket(
                    ids_2d,
                    start_pos=int(start_pos),
                    capture_hidden=bool(capture_hidden),
                )
            self._update_polygraph_plan(m_eff, int(start_pos))
            return self._forward_range(
                ids_2d,
                start_pos=int(start_pos),
                last_only=False,
                ancestor_mask=ancestor_mask,
                capture_hidden=bool(capture_hidden),
            )
        if graph_tap_ok and self.use_cuda_graph and 2 <= m_eff <= 16:
            if ancestor_mask is None:
                max_b = 16 if isinstance(self.kv_cache, StaticR4KVCache) else 8
                if m_eff <= max_b:
                    return self._forward_verify_bucket(
                        ids_2d,
                        start_pos=int(start_pos),
                        capture_hidden=bool(capture_hidden),
                    )
            elif isinstance(self.kv_cache, StaticR4KVCache):
                return self._forward_verify_tree_bucket(
                    ids_2d,
                    start_pos=int(start_pos),
                    ancestor_mask=ancestor_mask,
                    capture_hidden=bool(capture_hidden),
                )
        return self._forward_range(
            ids_2d,
            start_pos=int(start_pos),
            last_only=False,
            ancestor_mask=ancestor_mask,
            capture_hidden=bool(capture_hidden),
        )

    def _project_batched_linear(
        self,
        mod: nn.Module,
        x: torch.Tensor,
        *,
        fp4_act_mode: int = 0,
    ) -> torch.Tensor:
        if (
            x.device.type == "cuda"
            and isinstance(mod, TrellisLinear)
            and mod.subspace_dim in (64, 128)
            and 8 <= mod.trellis_depth <= 16
            and 1 <= mod.bits <= 6
            and cuda_ext.is_available()
        ):
            orig_shape = x.shape
            x2d = x.reshape(-1, mod.in_features)
            if int(x2d.shape[0]) >= 2:
                if mod.padded_in > mod.in_features:
                    x_in = F.pad(x2d, (0, mod.padded_in - mod.in_features)).contiguous()
                else:
                    x_in = x2d.contiguous()
                x_rot = cuda_ext.signed_fwht(x_in, mod.signs_in, mod.subspace_dim, False)
                x_i8, x_sc = quantize_rotated_group_i8(x_rot, subspace_dim=mod.subspace_dim)
                y = cuda_ext.trellis_gemm_t2tc(
                    x_i8,
                    x_sc,
                    mod.packed,
                    mod.tile_scales,
                    mod.lut_f32,
                    mod.out_features,
                    mod.padded_in,
                    mod.bits,
                    mod.trellis_depth,
                    mod.a0,
                    mod.a1,
                    subspace_dim=mod.subspace_dim,
                    out_dtype=x.dtype,
                    fp4_act_mode=int(fp4_act_mode),
                )
                out = y.reshape(*orig_shape[:-1], mod.out_features)
                if mod.bias is not None:
                    out = out + mod.bias.to(out.dtype)
                return out
        return mod(x)

    def _project_batched_fused(
        self,
        fused: FusedTrellisProjection,
        x: torch.Tensor,
        *,
        fp4_act_mode: int = 0,
    ) -> tuple[torch.Tensor, ...]:
        if fused.shared_signs and fused.fused_linear is not None:
            y = self._project_batched_linear(
                fused.fused_linear, x, fp4_act_mode=fp4_act_mode
            )
            return fused._split_output(y)
        return fused(x)

    def _ensure_ragged_paged_kv(self, min_slots: int) -> PagedR4KVCache:
        need = max(64, int(min_slots))
        if self._ragged_paged_kv is None or self._ragged_paged_kv.max_batch_size < need:
            self._ragged_paged_kv = PagedR4KVCache(
                num_layers=self.num_layers,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                rate=self.r4_rate,
                page_size=16,
                max_batch_size=need,
                device=self.device,
                dtype=self.dtype,
            )
        return self._ragged_paged_kv

    def _ensure_ragged_fp16_slot(self, slot_id: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        sid = int(slot_id)
        if sid not in self._ragged_fp16_k:
            self._ragged_fp16_k[sid] = [
                torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.num_layers)
            ]
            self._ragged_fp16_v[sid] = [
                torch.zeros(
                    (1, self.n_kv_heads, self.max_seq_len, self.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.num_layers)
            ]
        return self._ragged_fp16_k[sid], self._ragged_fp16_v[sid]

    def crop_slot(self, slot_id: int, new_len: int) -> None:
        """Roll back KV cache length for a specific multi-slot request."""
        sid = int(slot_id)
        cur = self._ragged_slot_lens.get(sid, 0)
        target = max(0, cur - abs(int(new_len))) if int(new_len) < 0 else max(0, min(cur, int(new_len)))
        self._ragged_slot_lens[sid] = target
        if self._ragged_paged_kv is not None and 0 <= sid < self._ragged_paged_kv.max_batch_size:
            self._ragged_paged_kv.crop(target, seq_id=sid)

    def free_slot(self, slot_id: int) -> None:
        """Release all KV state associated with a completed multi-slot request."""
        sid = int(slot_id)
        self._ragged_slot_lens.pop(sid, None)
        self._ragged_fp16_k.pop(sid, None)
        self._ragged_fp16_v.pop(sid, None)
        if self._ragged_paged_kv is not None and 0 <= sid < self._ragged_paged_kv.max_batch_size:
            self._ragged_paged_kv.free_sequence(sid)

    def reset_slots(self) -> None:
        """Clear all multi-slot ragged decode KV buffers."""
        self._ragged_slot_lens.clear()
        self._ragged_fp16_k.clear()
        self._ragged_fp16_v.clear()
        if self._ragged_paged_kv is not None:
            self._ragged_paged_kv.reset()

    def decode_batch_ragged(
        self,
        slot_ids: Sequence[int],
        token_batches: Sequence[Sequence[int] | torch.Tensor],
        pos_batches: Sequence[Sequence[int] | torch.Tensor] | None = None,
        *,
        fp4_act_mode: int = 0,
        use_paged_r4kv: bool | None = None,
        ancestor_masks: Sequence[torch.Tensor | None] | None = None,
        skip_lm_head: bool = False,
        last_token_only: bool = False,
        logit_modes: Sequence[str] | None = None,
    ) -> list[torch.Tensor]:
        """Execute a ragged B=1..64 multi-request step through batched T2TC + Paged R4KV.

        Each request i in ``slot_ids`` supplies ``m_i >= 1`` tokens (prefill chunk,
        M=1 decode, or speculative verify chain/tree). All ``M_total = sum(m_i)``
        tokens are projected in single batched GEMMs (``trellis_gemm_t2tc`` with
        ``fp4_act_mode=0`` auto Two-Term FP4 on sm_120a) with per-slot Paged R4KV
        (or per-slot FP16 KV when ``kv_mode=='fp16'`` and ``use_paged_r4kv`` is False).

        ``logit_modes`` may specify ``"all"``, ``"last"``, or ``"none"`` per request so
        chunked prefill rows that are never sampled skip final norm and ``lm_head``.
        ``skip_lm_head=True`` is equivalent to ``"none"`` for all requests and
        ``last_token_only=True`` is equivalent to ``"last"`` for all requests.
        """
        n_req = len(slot_ids)
        if n_req != len(token_batches):
            raise ValueError(
                f"slot_ids length ({n_req}) != token_batches length ({len(token_batches)})"
            )
        if pos_batches is not None and len(pos_batches) != n_req:
            raise ValueError(
                f"pos_batches length ({len(pos_batches)}) != slot_ids length ({n_req})"
            )
        if ancestor_masks is not None and len(ancestor_masks) != n_req:
            raise ValueError(
                f"ancestor_masks length ({len(ancestor_masks)}) != slot_ids length ({n_req})"
            )
        if logit_modes is not None and len(logit_modes) != n_req:
            raise ValueError(
                f"logit_modes length ({len(logit_modes)}) != slot_ids length ({n_req})"
            )
        if n_req == 0:
            return []

        if skip_lm_head:
            eff_logit_modes = ["none"] * n_req
        elif logit_modes is not None:
            eff_logit_modes = [str(m).strip().lower() for m in logit_modes]
            for m_mode in eff_logit_modes:
                if m_mode not in ("all", "last", "none"):
                    raise ValueError(
                        f"unsupported logit_mode={m_mode!r}; expected 'all', 'last', or 'none'"
                    )
        elif last_token_only:
            eff_logit_modes = ["last"] * n_req
        else:
            eff_logit_modes = ["all"] * n_req

        sids: list[int] = []
        flat_ids: list[int] = []
        flat_rope_pos: list[int] = []
        write_pos_per_req: list[list[int]] = []
        spans: list[tuple[int, int]] = []
        tree_masks: list[torch.Tensor | None] = []
        end_pos_per_req: list[int] = []

        cursor = 0
        for i in range(n_req):
            sid = int(slot_ids[i])
            if sid < 0:
                raise ValueError(f"slot_id must be non-negative, got {sid}")
            raw_toks = token_batches[i]
            if isinstance(raw_toks, torch.Tensor):
                toks_i = [int(t) for t in raw_toks.reshape(-1).detach().cpu().tolist()]
            else:
                toks_i = [int(t) for t in raw_toks]
            m_i = len(toks_i)
            if m_i < 1:
                raise ValueError(f"request {i} (slot {sid}) has empty token batch")

            if pos_batches is None:
                base_pos = self._ragged_slot_lens.get(sid, 0)
                pos_i = list(range(base_pos, base_pos + m_i))
            else:
                raw_pos = pos_batches[i]
                if isinstance(raw_pos, torch.Tensor):
                    pos_i = [int(p) for p in raw_pos.reshape(-1).detach().cpu().tolist()]
                else:
                    pos_i = [int(p) for p in raw_pos]
                if len(pos_i) != m_i:
                    raise ValueError(
                        f"request {i} pos_batches length ({len(pos_i)}) != token count ({m_i})"
                    )

            amask = ancestor_masks[i] if ancestor_masks is not None else None
            if amask is not None:
                tmask = _ancestor_mask_to_bool_2d(amask, m_i, self.device)
                start_p = pos_i[0]
                write_p = list(range(start_p, start_p + m_i))
                depths = (tmask.to(torch.long).sum(dim=-1) - 1).clamp_min(0)
                rope_p = [min(self.max_seq_len - 1, start_p + int(d)) for d in depths.tolist()]
            else:
                tmask = None
                write_p = pos_i
                rope_p = pos_i

            end_p = max(write_p) + 1
            if min(write_p) < 0 or end_p > self.max_seq_len:
                raise ValueError(
                    f"slot {sid} positions {write_p} exceed max_seq_len={self.max_seq_len}"
                )

            sids.append(sid)
            flat_ids.extend(toks_i)
            flat_rope_pos.extend(rope_p)
            write_pos_per_req.append(write_p)
            spans.append((cursor, cursor + m_i))
            tree_masks.append(tmask)
            end_pos_per_req.append(max(self._ragged_slot_lens.get(sid, 0), end_p))
            cursor += m_i

        m_total = cursor
        use_paged = (self.kv_mode != "fp16") if use_paged_r4kv is None else bool(use_paged_r4kv)
        paged_kv: PagedR4KVCache | None = None
        if use_paged:
            paged_kv = self._ensure_ragged_paged_kv(max(sids) + 1)

        all_m1 = all((e - s) == 1 for s, e in spans)
        any_tree = any(tm is not None for tm in tree_masks)

        ids_2d = torch.tensor([flat_ids], dtype=torch.long, device=self.device)
        rope_pos_t = torch.tensor(flat_rope_pos, dtype=torch.long, device=self.device)
        write_pos_ts = [
            torch.tensor(wp, dtype=torch.long, device=self.device) for wp in write_pos_per_req
        ]

        paged_slots_per_req: list[torch.Tensor] | None = None
        paged_all_slots_t: torch.Tensor | None = None
        paged_bt_b: torch.Tensor | None = None
        paged_sl_b: torch.Tensor | None = None
        if use_paged and paged_kv is not None:
            paged_slots_per_req = [
                paged_kv.slot_mapping_for_positions(sid, write_pos_per_req[i])
                for i, sid in enumerate(sids)
            ]
            if all_m1 and not any_tree:
                paged_all_slots_t = torch.cat(paged_slots_per_req, dim=0)
                sid_idx_t = torch.tensor(sids, dtype=torch.long, device=self.device)
                paged_bt_b = paged_kv.block_table.index_select(0, sid_idx_t)
                paged_sl_b = torch.tensor(end_pos_per_req, dtype=torch.int32, device=self.device)

        with torch.no_grad():
            hidden = self._lookup_embed(ids_2d)

            for idx, layer in enumerate(self._layers):
                residual = hidden
                h = layer.input_layernorm(hidden)

                if layer.qkv_fused is not None and layer.qkv_fused.shared_signs:
                    q_lin, k_lin, v_lin = self._project_batched_fused(
                        layer.qkv_fused, h, fp4_act_mode=fp4_act_mode
                    )
                    q = q_lin.view(1, m_total, layer.num_heads, layer.head_dim)
                    k = k_lin.view(1, m_total, layer.num_kv_heads, layer.head_dim)
                    v = v_lin.view(1, m_total, layer.num_kv_heads, layer.head_dim)
                else:
                    q = self._project_batched_linear(
                        layer.q_proj, h, fp4_act_mode=fp4_act_mode
                    ).view(1, m_total, layer.num_heads, layer.head_dim)
                    k = self._project_batched_linear(
                        layer.k_proj, h, fp4_act_mode=fp4_act_mode
                    ).view(1, m_total, layer.num_kv_heads, layer.head_dim)
                    v = self._project_batched_linear(
                        layer.v_proj, h, fp4_act_mode=fp4_act_mode
                    ).view(1, m_total, layer.num_kv_heads, layer.head_dim)

                if layer.q_norm is not None:
                    q = layer.q_norm(q)
                if layer.k_norm is not None:
                    k = layer.k_norm(k)

                q = q.transpose(1, 2)  # [1, H_q, M_total, D]
                k = k.transpose(1, 2)  # [1, H_kv, M_total, D]
                v = v.transpose(1, 2)  # [1, H_kv, M_total, D]

                cos = layer.cos_cache.index_select(0, rope_pos_t).view(
                    1, 1, m_total, layer.head_dim
                )
                sin = layer.sin_cache.index_select(0, rope_pos_t).view(
                    1, 1, m_total, layer.head_dim
                )
                q, k = _apply_rope(q, k, cos, sin)

                if (
                    use_paged
                    and paged_kv is not None
                    and all_m1
                    and not any_tree
                    and layer.sliding_window is None
                    and layer.attn_softcap is None
                    and paged_all_slots_t is not None
                    and paged_bt_b is not None
                    and paged_sl_b is not None
                ):
                    k_all = k[0].transpose(0, 1)
                    if not k_all.is_contiguous():
                        k_all = k_all.contiguous()
                    v_all = v[0].transpose(0, 1)
                    if not v_all.is_contiguous():
                        v_all = v_all.contiguous()
                    paged_kv.write_tokens(
                        idx, k_all, v_all, paged_all_slots_t, pos_t=rope_pos_t
                    )
                    q_b = q[0].transpose(0, 1)  # [B, H_q, D]
                    if not q_b.is_contiguous():
                        q_b = q_b.contiguous()
                    attn_b = paged_kv.decode_attend(
                        idx, q_b, scaling=layer.scaling, seq_lens=paged_sl_b, block_table=paged_bt_b
                    )  # [B, H_q, D]
                    attn_flat = attn_b.reshape(1, m_total, layer.attn_out_dim)
                else:
                    attn_chunks: list[torch.Tensor] = []
                    gqa = layer.num_heads // layer.num_kv_heads
                    for i, sid in enumerate(sids):
                        s0, s1 = spans[i]
                        m_i = s1 - s0
                        q_i = q[:, :, s0:s1, :]
                        k_i = k[:, :, s0:s1, :]
                        v_i = v[:, :, s0:s1, :]
                        end_i = end_pos_per_req[i]
                        wp_i = write_pos_per_req[i]

                        if use_paged and paged_kv is not None:
                            assert paged_slots_per_req is not None
                            slots_i = paged_slots_per_req[i]
                            k_tok = k_i[0].transpose(0, 1)
                            if not k_tok.is_contiguous():
                                k_tok = k_tok.contiguous()
                            v_tok = v_i[0].transpose(0, 1)
                            if not v_tok.is_contiguous():
                                v_tok = v_tok.contiguous()
                            paged_kv.write_tokens(idx, k_tok, v_tok, slots_i, pos_t=write_pos_ts[i])
                            k_full, v_full = paged_kv.reconstruct_sequence_kv(
                                idx, seq_id=sid, length=end_i, restore_carrier=True
                            )
                            k_full = k_full.to(dtype=q_i.dtype)
                            v_full = v_full.to(dtype=q_i.dtype)
                        else:
                            k_bufs, v_bufs = self._ensure_ragged_fp16_slot(sid)
                            k_bufs[idx].index_copy_(2, write_pos_ts[i], k_i.to(dtype=self.dtype))
                            v_bufs[idx].index_copy_(2, write_pos_ts[i], v_i.to(dtype=self.dtype))
                            k_full = k_bufs[idx][:, :, :end_i, :].to(dtype=q_i.dtype)
                            v_full = v_bufs[idx][:, :, :end_i, :].to(dtype=q_i.dtype)

                        tmask = tree_masks[i]
                        if tmask is not None:
                            start_p = wp_i[0]
                            pre_mask = torch.ones((m_i, start_p), dtype=torch.bool, device=self.device)
                            full_mask = torch.cat([pre_mask, tmask], dim=1) if start_p > 0 else tmask
                            if full_mask.shape[1] < end_i:
                                tail = torch.zeros(
                                    (m_i, end_i - int(full_mask.shape[1])),
                                    dtype=torch.bool,
                                    device=self.device,
                                )
                                full_mask = torch.cat([full_mask, tail], dim=1)
                            if layer.attn_softcap is not None:
                                k_exp = k_full.repeat_interleave(gqa, dim=1) if gqa > 1 else k_full
                                v_exp = v_full.repeat_interleave(gqa, dim=1) if gqa > 1 else v_full
                                sc = torch.matmul(q_i.float(), k_exp.float().transpose(-2, -1)) * float(layer.scaling)
                                sc = torch.tanh(sc / float(layer.attn_softcap)) * float(layer.attn_softcap)
                                sc = sc.masked_fill(~full_mask.view(1, 1, m_i, end_i), float("-inf"))
                                a_i = torch.matmul(torch.softmax(sc, dim=-1).to(v_exp.dtype), v_exp)
                            else:
                                a_i = F.scaled_dot_product_attention(
                                    q_i,
                                    k_full,
                                    v_full,
                                    attn_mask=full_mask.view(1, 1, m_i, end_i),
                                    scale=float(layer.scaling),
                                    enable_gqa=(gqa > 1),
                                )
                        else:
                            is_contig = (
                                wp_i[-1] - wp_i[0] + 1 == m_i
                                and all(wp_i[j] == wp_i[0] + j for j in range(m_i))
                                and (wp_i[-1] + 1 == end_i)
                            )
                            if is_contig:
                                a_i = _sdpa_attend_range(
                                    q_i,
                                    k_full,
                                    v_full,
                                    start_pos=wp_i[0],
                                    scaling=layer.scaling,
                                    sliding_window=layer.sliding_window,
                                    softcap=layer.attn_softcap,
                                )
                            else:
                                k_pos = torch.arange(end_i, device=self.device).unsqueeze(0)
                                q_pos_col = write_pos_ts[i].unsqueeze(1)
                                mask = k_pos <= q_pos_col
                                if layer.sliding_window is not None:
                                    mask = mask & (k_pos > (q_pos_col - layer.sliding_window))
                                a_i = F.scaled_dot_product_attention(
                                    q_i,
                                    k_full,
                                    v_full,
                                    attn_mask=mask.view(1, 1, m_i, end_i),
                                    scale=float(layer.scaling),
                                    enable_gqa=(gqa > 1),
                                )
                        attn_chunks.append(a_i.transpose(1, 2).reshape(1, m_i, layer.attn_out_dim))
                    attn_flat = torch.cat(attn_chunks, dim=1)

                attn_out = self._project_batched_linear(
                    layer.o_proj, attn_flat, fp4_act_mode=fp4_act_mode
                )

                if layer.has_gemma_norms:
                    attn_out = layer.post_attention_layernorm(attn_out)
                    hidden = residual + attn_out
                    residual = hidden
                    assert layer.pre_feedforward_layernorm is not None
                    assert layer.post_feedforward_layernorm is not None
                    h_mlp = layer.pre_feedforward_layernorm(hidden)
                    if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                        gate_o, up_o = self._project_batched_fused(
                            layer.gate_up_fused, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                    else:
                        gate_o = self._project_batched_linear(
                            layer.gate_proj, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                        up_o = self._project_batched_linear(
                            layer.up_proj, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                    mlp_out = self._project_batched_linear(
                        layer.down_proj, layer.act_fn(gate_o) * up_o, fp4_act_mode=fp4_act_mode
                    )
                    mlp_out = layer.post_feedforward_layernorm(mlp_out)
                    hidden = residual + mlp_out
                else:
                    hidden = residual + attn_out
                    residual = hidden
                    h_mlp = layer.post_attention_layernorm(hidden)
                    if layer.gate_up_fused is not None and layer.gate_up_fused.shared_signs:
                        gate_o, up_o = self._project_batched_fused(
                            layer.gate_up_fused, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                    else:
                        gate_o = self._project_batched_linear(
                            layer.gate_proj, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                        up_o = self._project_batched_linear(
                            layer.up_proj, h_mlp, fp4_act_mode=fp4_act_mode
                        )
                    mlp_out = self._project_batched_linear(
                        layer.down_proj, layer.act_fn(gate_o) * up_o, fp4_act_mode=fp4_act_mode
                    )
                    hidden = residual + mlp_out

            need_all_rows = all(m_mode == "all" for m_mode in eff_logit_modes)
            if need_all_rows:
                hidden = self._norm(hidden)
                logits_flat = self._project_batched_linear(
                    self._lm_head, hidden, fp4_act_mode=fp4_act_mode
                )[0]
                if self._final_logit_softcapping is not None:
                    cap = self._final_logit_softcapping
                    logits_flat = torch.tanh(logits_flat / cap) * cap
                out_logits = [logits_flat[s0:s1] for s0, s1 in spans]
            else:
                sel_indices: list[int] = []
                out_spans: list[tuple[int, int]] = []
                out_cur = 0
                for (s0, s1), m_mode in zip(spans, eff_logit_modes):
                    if m_mode == "none":
                        out_spans.append((out_cur, out_cur))
                    elif m_mode == "last":
                        sel_indices.append(s1 - 1)
                        out_spans.append((out_cur, out_cur + 1))
                        out_cur += 1
                    else:
                        sel_indices.extend(range(s0, s1))
                        cnt = s1 - s0
                        out_spans.append((out_cur, out_cur + cnt))
                        out_cur += cnt
                if not sel_indices:
                    empty_lg = torch.empty(
                        (0, self._vocab_size), dtype=hidden.dtype, device=self.device
                    )
                    out_logits = [empty_lg for _ in range(n_req)]
                else:
                    idx_t = torch.tensor(sel_indices, dtype=torch.long, device=self.device)
                    h_sel = self._norm(hidden.index_select(1, idx_t))
                    logits_sel = self._project_batched_linear(
                        self._lm_head, h_sel, fp4_act_mode=fp4_act_mode
                    )[0]
                    if self._final_logit_softcapping is not None:
                        cap = self._final_logit_softcapping
                        logits_sel = torch.tanh(logits_sel / cap) * cap
                    out_logits = [logits_sel[o0:o1] for o0, o1 in out_spans]

        for i, sid in enumerate(sids):
            self._ragged_slot_lens[sid] = end_pos_per_req[i]
            if use_paged and paged_kv is not None:
                paged_kv.seq_lens[sid] = end_pos_per_req[i]

        return out_logits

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
        max_draft_tokens: int | None = None,
        speculator: SpeculatorProtocol | None = None,
        on_token: Any | None = None,
    ) -> dict[str, Any]:
        """Generate up to max_new_tokens using CUDA-Graph M=1 decode and optional speculation."""
        if max_draft_tokens is not None and int(max_draft_tokens) < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens}")
        req_max_draft = 6 if max_draft_tokens is None else int(max_draft_tokens)

        injected_spec: SpeculatorProtocol | None = speculator
        spec_mode_label: str | None = None
        if isinstance(speculative, SpeculatorProtocol) or (
            speculative is not None and hasattr(speculative, "propose_route")
        ):
            injected_spec = speculative
            spec_mode_label = type(speculative).__name__
        elif speculative in ("auto", "router"):
            if (
                self._default_draft_router is None
                and self._draft_model_spec is not None
                and _DRAFT_MODEL_LOADER is not None
            ):
                self._default_draft_router = _DRAFT_MODEL_LOADER(
                    self._draft_model_spec, self, draft_bits=self._draft_bits
                )
            if self._default_draft_router is not None:
                injected_spec = self._default_draft_router
            elif _AUTO_ROUTER_FACTORY is not None:
                injected_spec = _AUTO_ROUTER_FACTORY(min(16, max(2, req_max_draft + 1)))
            else:
                injected_spec = _BuiltinSuffixSpeculator(
                    min_match_len=2,
                    max_verify_len=min(8, max(2, req_max_draft + 1)),
                )
            spec_mode_label = str(speculative)
        elif speculative not in (None, "suffix"):
            raise ValueError(
                f"unsupported speculative mode {speculative!r}; expected None, 'suffix', 'auto', 'router', or SpeculatorProtocol"
            )
        elif speculative == "suffix":
            spec_mode_label = "suffix"
        elif injected_spec is not None:
            spec_mode_label = type(injected_spec).__name__

        if isinstance(stop, str):
            stop_seqs = [stop] if stop else []
        elif stop:
            stop_seqs = [s for s in stop if s]
        else:
            stop_seqs = []

        input_ids = self._prepare_prompt_ids(prompt_or_ids)
        prompt_tokens = int(input_ids.shape[1])
        from ._sampling import _collect_eos_ids

        eos_id = _collect_eos_ids(self.tokenizer, getattr(self, "model", None))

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

        is_routed_spec = bool(
            injected_spec is not None
            and hasattr(injected_spec, "propose_route")
            and hasattr(injected_spec, "verify_and_update")
        )
        if max_draft_tokens is None:
            spec_cfg = getattr(injected_spec, "config", None) if is_routed_spec else None
            cfg_max_v = getattr(spec_cfg, "max_verify_len", None) if spec_cfg is not None else None
            eff_max_draft = max(1, int(cfg_max_v) - 1) if cfg_max_v is not None else 6
        else:
            eff_max_draft = int(max_draft_tokens)

        need_hidden_tap = bool(is_routed_spec and getattr(injected_spec, "needs_hidden_states", False))
        if injected_spec is not None:
            spec_tap_ids = self._resolve_spec_tap_layers(injected_spec)
            if spec_tap_ids:
                self.set_tap_layers(spec_tap_ids)

        self._sync_device()
        t_start = time.perf_counter()

        prefill_logits = self.prefill(input_ids, capture_hidden=need_hidden_tap)
        greedy = temperature <= 0.0
        if greedy:
            first_tok_t = torch.argmax(prefill_logits[0], dim=-1)
            first_tok = int(first_tok_t.item())
        else:
            first_tok = _sample_next_token(prefill_logits[0], temperature, top_p)
            first_tok_t = None

        self._sync_device()
        t_prefill_end = time.perf_counter()
        t_decode_start = t_prefill_end

        generated_ids: list[int] = []
        context_ids: list[int] = [int(t) for t in input_ids[0].detach().cpu().tolist()]
        clipped_text: str | None = None

        active_spec: Any = None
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
            if on_token is not None:
                on_token(first_tok)
            context_ids.append(first_tok)
            if _check_stop_seqs() or len(generated_ids) >= max_new_tokens:
                stopped = True

        if injected_spec is not None:
            active_spec = injected_spec
            active_spec.reset()
            if is_routed_spec:
                if need_hidden_tap:
                    active_spec.observe_tokens(
                        context_ids,
                        hidden=getattr(self, "_last_hidden_tap", None),
                        target_features=getattr(self, "_last_layer_taps", None),
                        target_visits=getattr(self, "_last_layer_taps", None),
                    )
                else:
                    active_spec.observe_tokens(context_ids)
                if hasattr(active_spec, "observe_logits") and prompt_tokens > 0:
                    active_spec.observe_logits([context_ids[prompt_tokens - 1]], prefill_logits)
            else:
                active_spec.observe_tokens(context_ids)
        elif speculative == "suffix":
            active_spec = _BuiltinSuffixSpeculator(
                max_verify_len=min(8, max(2, eff_max_draft + 1)),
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
                captured_now = False
                if self._can_use_fused_greedy_argmax():
                    if (not self._greedy_graph_captured) or self._greedy_graph_r4_short:
                        self._capture_m1_greedy_graph(cur_pos, r4_short=False)
                        captured_now = True
                    active_graph = self._greedy_graph
                    active_next_tok = self._greedy_next_token
                    active_has_advance = self._greedy_has_step_advance
                else:
                    if (not self._graph_captured) or self._graph_r4_short:
                        self._capture_m1_graph(cur_pos, r4_short=False)
                        captured_now = True
                    active_graph = self._graph
                    active_next_tok = self._static_next_token
                    active_has_advance = self._graph_has_step_advance
                if captured_now:
                    self._sync_device()
                    t_decode_start = time.perf_counter()
                assert active_graph is not None and active_next_tok is not None
                if self._pin_tok_bufs is None:
                    self._pin_tok_bufs = (
                        torch.empty((1,), dtype=torch.long, pin_memory=True),
                        torch.empty((1,), dtype=torch.long, pin_memory=True),
                    )
                if self._pin_tok_evs is None:
                    self._pin_tok_evs = (torch.cuda.Event(), torch.cuda.Event())
                host_bufs = self._pin_tok_bufs
                evs = self._pin_tok_evs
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
                    if on_token is not None:
                        on_token(tok_val)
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
            routed_prop: Any = None
            if active_spec is not None:
                max_space = self.max_seq_len - cur_pos - 1
                max_cap = 15 if is_routed_spec else 7
                draft_budget = min(eff_max_draft, remaining - 1, max_space, max_cap)
                if draft_budget >= 1:
                    if is_routed_spec:
                        routed_prop = active_spec.propose_route(
                            last_token=pending_tok,
                            max_k=draft_budget,
                            temperature=temperature,
                            top_p=top_p,
                        )
                        draft = routed_prop.draft_tokens
                    else:
                        draft, _ = active_spec.propose(pending_tok, draft_budget)

            if not draft:
                need_m1_logits = bool(
                    (not greedy)
                    or (
                        is_routed_spec
                        and getattr(active_spec, "token_recycler", None) is not None
                        and hasattr(active_spec, "observe_logits")
                    )
                )
                step_logits: torch.Tensor | None = None
                use_graph_m1_tap = bool(
                    need_hidden_tap and self.use_cuda_graph and bool(self._custom_tap_layers)
                )
                if need_hidden_tap and not use_graph_m1_tap:
                    step_ids = torch.tensor([[pending_tok]], dtype=torch.long, device=self.device)
                    step_logits = self._forward_range(
                        step_ids, start_pos=cur_pos, last_only=True, capture_hidden=True
                    )
                    next_tok_t = torch.argmax(step_logits[0], dim=-1) if greedy else None
                elif greedy and not need_m1_logits and not need_hidden_tap:
                    tok_arg: torch.Tensor | int = (
                        pending_tok_t if pending_tok_t is not None else pending_tok
                    )
                    next_tok_t = self.decode_step_m1_greedy(tok_arg, cur_pos)
                else:
                    tok_arg = (
                        pending_tok_t if (greedy and pending_tok_t is not None) else pending_tok
                    )
                    step_logits, next_tok_t = self.decode_step_m1(tok_arg, cur_pos)
                if greedy:
                    assert next_tok_t is not None
                    next_tok = int(next_tok_t.item())
                else:
                    assert step_logits is not None
                    next_tok = _sample_next_token(step_logits[0], temperature, top_p)
                if active_spec is not None:
                    spec_m1_steps += 1
                    spec_emitted_decode += 1
                    if (
                        step_logits is not None
                        and is_routed_spec
                        and hasattr(active_spec, "observe_logits")
                    ):
                        active_spec.observe_logits([pending_tok], step_logits)

                if _is_eos(next_tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(next_tok)
                if on_token is not None:
                    on_token(next_tok)
                context_ids.append(next_tok)
                if active_spec is not None:
                    if is_routed_spec and need_hidden_tap:
                        active_spec.observe_tokens(
                            [next_tok],
                            hidden=getattr(self, "_last_hidden_tap", None),
                            target_features=getattr(self, "_last_layer_taps", None),
                            target_visits=getattr(self, "_last_layer_taps", None),
                        )
                    else:
                        active_spec.observe_tokens([next_tok])
                pending_tok = next_tok
                pending_tok_t = next_tok_t if (greedy and not need_hidden_tap) else None
                if _check_stop_seqs():
                    stopped = True
                    break
                continue

            if is_routed_spec and routed_prop is not None:
                if routed_prop.tree is not None:
                    tree = routed_prop.tree
                    k_draft = tree.num_draft_nodes
                    v_ids_t = tree.token_tensor(device=self.device)
                    verify_logits = self.verify_tokens(
                        v_ids_t,
                        start_pos=cur_pos,
                        ancestor_mask=tree.ancestor_mask,
                        capture_hidden=need_hidden_tap,
                    )
                else:
                    k_draft = len(draft)
                    verify_ids = [pending_tok] + draft
                    max_b = 16 if isinstance(self.kv_cache, StaticR4KVCache) else 8
                    if (
                        self.use_cuda_graph
                        and 2 <= len(verify_ids) <= max_b
                        and ((not need_hidden_tap) or bool(self._custom_tap_layers))
                    ):
                        verify_logits = self._forward_verify_bucket(
                            verify_ids,
                            start_pos=cur_pos,
                            capture_hidden=need_hidden_tap,
                        )
                    else:
                        n_v = len(verify_ids)
                        if self.device.type == "cuda" and n_v <= 16:
                            pin_ids = getattr(self, "_gen_verify_pin_ids", None)
                            gpu_ids = getattr(self, "_gen_verify_gpu_ids", None)
                            if pin_ids is None or gpu_ids is None or gpu_ids.device != self.device:
                                pin_ids = torch.empty((1, 16), dtype=torch.long, pin_memory=True)
                                gpu_ids = torch.empty((1, 16), dtype=torch.long, device=self.device)
                                self._gen_verify_pin_ids = pin_ids
                                self._gen_verify_gpu_ids = gpu_ids
                            for j in range(n_v):
                                pin_ids[0, j] = int(verify_ids[j])
                            v_ids_t = gpu_ids[:, :n_v]
                            v_ids_t.copy_(pin_ids[:, :n_v], non_blocking=True)
                        else:
                            v_ids_t = torch.tensor([verify_ids], dtype=torch.long, device=self.device)
                        verify_logits = self.verify_tokens(
                            v_ids_t,
                            start_pos=cur_pos,
                            ancestor_mask=None,
                            capture_hidden=need_hidden_tap,
                        )

                ver = active_spec.verify_and_update(
                    routed_prop,
                    verify_logits[0],
                    target_kv_len_before=cur_pos,
                    temperature=temperature,
                    top_p=top_p,
                    anchor_token=pending_tok,
                )
                n_accepted = ver.n_accepted
                bonus_tok = ver.next_token
                new_seq_len = cur_pos + len(ver.accepted_path_indices)
                self.compact_kv_path(cur_pos, ver.accepted_path_indices)

                spec_verify_steps += 1
                spec_drafted += k_draft
                spec_accepted += n_accepted
                spec_emitted_decode += n_accepted + 1

                emitted_batch = list(ver.emitted_tokens)
                committed_toks: list[int] = []
                for tok in emitted_batch:
                    if _is_eos(tok, eos_id):
                        stopped = True
                        break
                    generated_ids.append(tok)
                    if on_token is not None:
                        on_token(tok)
                    context_ids.append(tok)
                    committed_toks.append(tok)
                    if _check_stop_seqs() or len(generated_ids) >= max_new_tokens:
                        stopped = True
                        break

                if committed_toks:
                    if need_hidden_tap:
                        acc_idx = ver.accepted_path_indices
                        n_keep = len(acc_idx)
                        last_h = getattr(self, "_last_hidden_tap", None)
                        layer_taps = getattr(self, "_last_layer_taps", None)
                        if n_keep > 0:
                            last_idx = int(acc_idx[-1])
                            kept_h = (
                                last_h[:, last_idx : last_idx + 1, :]
                                if last_h is not None
                                else None
                            )
                            if layer_taps is not None:
                                if list(acc_idx) == list(range(n_keep)):
                                    kept_taps = tuple(t[:, :n_keep, :] for t in layer_taps)
                                else:
                                    path_t = torch.tensor(
                                        acc_idx, dtype=torch.long, device=self.device
                                    )
                                    kept_taps = tuple(
                                        t.index_select(1, path_t) for t in layer_taps
                                    )
                            else:
                                kept_taps = None
                        else:
                            kept_h = last_h[:, :0, :] if last_h is not None else None
                            kept_taps = (
                                tuple(t[:, :0, :] for t in layer_taps)
                                if layer_taps is not None
                                else None
                            )
                        active_spec.observe_tokens(
                            committed_toks,
                            hidden=kept_h,
                            target_features=kept_taps,
                            target_visits=kept_taps,
                        )
                    else:
                        active_spec.observe_tokens(committed_toks)
                if (
                    not stopped
                    and getattr(active_spec.config, "enable_async_tier1", False)
                    and hasattr(active_spec, "prefetch_tier1_async")
                ):
                    active_spec.prefetch_tier1_async(bonus_tok, eff_max_draft)
                pending_tok = bonus_tok
                pending_tok_t = None
                continue

            # Bucketed CUDA-Graph speculative multi-token verification (M = len(draft) + 1 <= 8).
            k_draft = len(draft)
            verify_ids = [pending_tok] + draft
            verify_logits = self._forward_verify_bucket(verify_ids, start_pos=cur_pos)

            draft_t = torch.tensor(draft, dtype=torch.long, device=verify_logits.device)
            if greedy:
                n_acc_t, bonus_t = _verify_greedy_prefix(verify_logits[0], draft_t)
            else:
                n_acc_t, bonus_t = _verify_stochastic_prefix(
                    verify_logits[0], draft_t, temperature, top_p
                )
            n_accepted_val, bonus_tok_val = torch.stack((n_acc_t, bonus_t)).tolist()
            n_accepted = int(n_accepted_val)
            bonus_tok = int(bonus_tok_val)

            # Roll back KV cache to keep pending_tok + accepted draft tokens only.
            new_seq_len = cur_pos + 1 + n_accepted
            self.kv_cache.crop(new_seq_len)

            spec_verify_steps += 1
            spec_drafted += k_draft
            spec_accepted += n_accepted
            spec_emitted_decode += n_accepted + 1

            emitted_batch = draft[:n_accepted] + [bonus_tok]
            committed_toks = []
            for tok in emitted_batch:
                if _is_eos(tok, eos_id):
                    stopped = True
                    break
                generated_ids.append(tok)
                if on_token is not None:
                    on_token(tok)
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
        decode_ms = (t_end - t_decode_start) * 1000.0
        elapsed_sec = max(1e-9, t_end - t_start)
        decode_sec = max(1e-9, t_end - t_decode_start)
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
