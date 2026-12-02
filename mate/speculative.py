"""Speculative decoding (CPU SuffixDecoding, FR-Spec vocab shortlist, native MTP).

Integrates with MateEngine and IsoQuantHFCache.crop() for O(1) KV rollback
while keeping verification batches within M <= 8 tokens.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ._hf_utils import (
    _apply_partial_rope,
    _extract_past_kv,
    _get_callable_signature_info,
    _infer_model_device,
    _resolve_cache_kwarg,
)
from ._protocols import EngineStepBackend, SpeculatorProtocol
from ._sampling import (
    _IncrementalDetokenizer,
    _is_eos,
    _logits_to_probs,
    _mask_padding_logits,
    _sample_from_probs,
    _sample_next_token,
    _sample_with_generator,
)
from .hf_cache import IsoQuantHFCache

_SENTINEL = -1


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    qwen35_norm: bool = False,
) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * inv_rms
    if weight is not None:
        wf = weight.to(device=x.device, dtype=torch.float32)
        scale = (1.0 + wf) if qwen35_norm else wf
        normed = normed * scale
    return normed.to(dtype=x.dtype)


@contextmanager
def _causal_sdpa_if_mate_e8(model: Any, active: bool) -> Iterator[None]:
    """Use HF sdpa causal masking for multi-token verify passes on mate_e8 models."""
    if not active:
        yield
        return
    cfg = getattr(model, "config", None)
    saved: list[tuple[Any, str]] = []
    for sub in (cfg, getattr(cfg, "text_config", None) if cfg is not None else None):
        if sub is not None and getattr(sub, "_attn_implementation", None) == "mate_e8":
            saved.append((sub, "mate_e8"))
            sub._attn_implementation = "sdpa"
    try:
        yield
    finally:
        for sub, prev in saved:
            sub._attn_implementation = prev


def _spec_forward_step(
    model: Any,
    input_ids: torch.Tensor,
    kv_cache: Any,
    output_hidden_states: bool = False,
) -> Any:
    target = model.forward if hasattr(model, "forward") else model
    param_names, has_var_kw = _get_callable_signature_info(target)

    kwargs: dict[str, Any] = {}
    if has_var_kw or "use_cache" in param_names:
        kwargs["use_cache"] = True
    if output_hidden_states and (has_var_kw or "output_hidden_states" in param_names):
        kwargs["output_hidden_states"] = True
    if kv_cache is not None:
        cache_key = _resolve_cache_kwarg(param_names, model)
        if has_var_kw or cache_key in param_names:
            kwargs[cache_key] = kv_cache
        elif "past_key_values" in param_names:
            kwargs["past_key_values"] = kv_cache
        elif "cache" in param_names:
            kwargs["cache"] = kv_cache

    is_multi_verify = (
        input_ids.ndim >= 2
        and int(input_ids.shape[1]) > 1
        and _get_cache_seq_len(kv_cache) > 0
    )
    with _causal_sdpa_if_mate_e8(model, active=is_multi_verify):
        if has_var_kw or "input_ids" in param_names:
            return model(input_ids=input_ids, **kwargs)
        return model(input_ids, **kwargs)


def _extract_last_hidden(output: Any) -> torch.Tensor | None:
    h_states = getattr(output, "hidden_states", None)
    if h_states:
        return h_states[-1]
    last_h = getattr(output, "last_hidden_state", None)
    if isinstance(last_h, torch.Tensor):
        return last_h
    return None


def _get_cache_seq_len(kv_cache: Any) -> int:
    if kv_cache is None:
        return 0
    fn = getattr(kv_cache, "get_seq_length", None)
    if callable(fn):
        return int(fn())
    if isinstance(kv_cache, (tuple, list)) and kv_cache and isinstance(kv_cache[0], (tuple, list)):
        return int(kv_cache[0][0].shape[-2])
    return 0


def _get_cache_max_len(kv_cache: Any) -> int | None:
    if kv_cache is None:
        return None
    for attr in ("max_seq_len",):
        val = getattr(kv_cache, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    fn = getattr(kv_cache, "get_max_cache_shape", None)
    if callable(fn):
        val = fn()
        if isinstance(val, int) and val > 0:
            return val
    return None


def _crop_kv_cache(kv_cache: Any, target_len: int) -> Any:
    if kv_cache is None:
        return None
    cur_len = _get_cache_seq_len(kv_cache)
    crop_fn = getattr(kv_cache, "crop", None)
    if callable(crop_fn):
        if cur_len > 0 and target_len >= cur_len:
            return kv_cache
        try:
            crop_fn(target_len)
        except ValueError:
            if cur_len > target_len:
                crop_fn(-(cur_len - target_len))
            else:
                raise
        return kv_cache
    if isinstance(kv_cache, tuple):
        return tuple(
            (layer[0][..., :target_len, :], layer[1][..., :target_len, :])
            for layer in kv_cache
        )
    raise TypeError(f"KV cache of type {type(kv_cache).__name__} does not support crop()")


class SuffixSpeculator:
    """Zero-VRAM CPU suffix-matching drafter with optional cross-request session memory.

    Indexes small anchor n-grams into bounded recent position deques so suffix lookup
    stays under ~50 us per token without GPU memory overhead.
    """

    def __init__(
        self,
        min_match_len: int = 2,
        max_ngram: int = 32,
        max_verify_len: int = 8,
        enable_session_memory: bool = True,
        max_positions_per_key: int = 64,
        max_session_tokens: int = 262144,
    ) -> None:
        if min_match_len < 1:
            raise ValueError(f"min_match_len must be >= 1, got {min_match_len}")
        if max_ngram < min_match_len:
            raise ValueError(f"max_ngram ({max_ngram}) must be >= min_match_len ({min_match_len})")
        if max_verify_len < 2:
            raise ValueError(f"max_verify_len must be >= 2, got {max_verify_len}")

        self.min_match_len = min_match_len
        self.max_ngram = max_ngram
        self.max_verify_len = max_verify_len
        self.enable_session_memory = enable_session_memory
        self.max_positions_per_key = max(1, max_positions_per_key)
        self.max_session_tokens = max(1024, max_session_tokens)
        self._key_len = min(min_match_len, 2)

        self._req_buf: array[int] = array("q")
        self._req_index: dict[tuple[int, ...], deque[int]] = {}

        self._session_buf: array[int] = array("q")
        self._session_index: dict[tuple[int, ...], deque[int]] = {}

    @property
    def request_length(self) -> int:
        return len(self._req_buf)

    @property
    def session_length(self) -> int:
        return len(self._session_buf)

    def _append_to_store(
        self,
        buf: array[int],
        index: dict[tuple[int, ...], deque[int]],
        token_ids: Sequence[int],
    ) -> None:
        key_len = self._key_len
        max_pos = self.max_positions_per_key
        for raw_tid in token_ids:
            tid = int(raw_tid)
            pos = len(buf)
            buf.append(tid)
            if tid == _SENTINEL:
                continue
            if key_len == 1:
                key: tuple[int, ...] = (tid,)
            else:
                if pos == 0:
                    continue
                prev = buf[pos - 1]
                if prev == _SENTINEL:
                    continue
                key = (prev, tid)
            bucket = index.get(key)
            if bucket is None:
                bucket = deque(maxlen=max_pos)
                index[key] = bucket
            bucket.append(pos)

    def _compact_session_if_needed(self) -> None:
        if len(self._session_buf) <= self.max_session_tokens:
            return
        keep_from = len(self._session_buf) - (self.max_session_tokens // 2)
        tail = list(self._session_buf[keep_from:])
        self._session_buf = array("q")
        self._session_index.clear()
        self._append_to_store(self._session_buf, self._session_index, tail)

    def update(self, token_ids: Sequence[int]) -> None:
        """Ingest prompt or newly committed tokens into the active request index."""
        if not token_ids:
            return
        self._append_to_store(self._req_buf, self._req_index, token_ids)

    def reset_request(self, commit_to_session: bool = True) -> None:
        """Finish the active request, optionally archiving its tokens into session memory."""
        if commit_to_session and self.enable_session_memory and self._req_buf:
            if self._session_buf:
                self._session_buf.append(_SENTINEL)
            self._append_to_store(self._session_buf, self._session_index, self._req_buf)
            self._compact_session_if_needed()
        self._req_buf = array("q")
        self._req_index.clear()

    def clear_session(self) -> None:
        """Clear cross-request session memory."""
        self._session_buf = array("q")
        self._session_index.clear()

    def _count_continuation(self, buf: array[int], pos: int, limit: int) -> int:
        buf_len = len(buf)
        avail = 0
        idx = pos + 1
        while avail < limit and idx < buf_len and buf[idx] != _SENTINEL:
            avail += 1
            idx += 1
        return avail

    def _search_store(
        self,
        buf: array[int],
        index: dict[tuple[int, ...], deque[int]],
        tail: list[int],
        key: tuple[int, ...],
        draft_cap: int,
    ) -> tuple[int, int, int]:
        bucket = index.get(key)
        if not bucket:
            return 0, 0, -1

        tail_len = len(tail)
        buf_len = len(buf)
        key_len = self._key_len
        best_len = 0
        best_avail = 0
        best_pos = -1

        # Iterate newest-first so ties with sufficient continuation prefer the latest match.
        for pos in reversed(bucket):
            nxt = pos + 1
            if nxt >= buf_len or buf[nxt] == _SENTINEL:
                continue
            matched = key_len
            while matched < tail_len:
                idx = pos - matched
                if idx < 0:
                    break
                tok = buf[idx]
                if tok == _SENTINEL or tok != tail[tail_len - 1 - matched]:
                    break
                matched += 1
            if matched > best_len:
                best_len = matched
                best_avail = self._count_continuation(buf, pos, draft_cap)
                best_pos = pos
                if best_len == tail_len and best_avail >= draft_cap:
                    break
            elif matched == best_len and best_avail < draft_cap:
                avail = self._count_continuation(buf, pos, draft_cap)
                if avail > best_avail:
                    best_avail = avail
                    best_pos = pos
                    if best_len == tail_len and best_avail >= draft_cap:
                        break

        return best_len, best_avail, best_pos

    def propose(
        self,
        context_ids: Sequence[int],
        max_draft: int = 7,
        alpha: float = 1.5,
    ) -> list[int]:
        """Return up to k continuation token IDs from the longest suffix match."""
        if max_draft <= 0 or len(context_ids) < self.min_match_len:
            return []

        # Clamp so verify_len = k + 1 stays inside MATE's M <= max_verify_len budget.
        draft_cap = min(max_draft, self.max_verify_len - 1)
        n_tail = min(len(context_ids), self.max_ngram)
        tail = [int(t) for t in context_ids[-n_tail:]]
        if self._key_len == 1:
            key: tuple[int, ...] = (tail[-1],)
        else:
            key = (tail[-2], tail[-1])

        req_len, req_avail, req_pos = self._search_store(
            self._req_buf, self._req_index, tail, key, draft_cap
        )
        best_buf: array[int] | None = self._req_buf if req_pos >= 0 else None
        best_len = req_len
        best_avail = req_avail
        best_pos = req_pos

        if self.enable_session_memory and self._session_buf:
            sess_len, sess_avail, sess_pos = self._search_store(
                self._session_buf, self._session_index, tail, key, draft_cap
            )
            if sess_len > best_len or (sess_len == best_len and sess_avail > best_avail):
                best_len = sess_len
                best_avail = sess_avail
                best_pos = sess_pos
                best_buf = self._session_buf

        if best_buf is None or best_len < self.min_match_len:
            return []

        k = min(draft_cap, max(1, int(alpha * best_len)))
        out: list[int] = []
        buf_len = len(best_buf)
        start = best_pos + 1
        end = min(buf_len, start + k)
        for i in range(start, end):
            tok = best_buf[i]
            if tok == _SENTINEL:
                break
            out.append(int(tok))
        return out


class FRSpecVocabHead(nn.Module):
    """Frequency-ranked vocabulary shortlist head (FR-Spec, arXiv:2502.14856).

    Pre-slices frequent token rows from a full lm_head into a contiguous [V_sub, H]
    matrix and maps draft indices back to full vocabulary IDs.
    """

    sub_weight: torch.Tensor
    sub_bias: torch.Tensor | None
    top_token_ids: torch.Tensor

    def __init__(
        self,
        lm_head: nn.Module | torch.Tensor,
        top_token_ids: Sequence[int] | torch.Tensor,
        bias: torch.Tensor | None = None,
        valid_vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(lm_head, torch.Tensor):
            weight = lm_head.detach()
            head_bias = bias.detach() if bias is not None else None
        else:
            w = getattr(lm_head, "weight", None)
            if not isinstance(w, torch.Tensor):
                raise TypeError(f"lm_head must be a Tensor or module with .weight, got {type(lm_head).__name__}")
            weight = w.detach()
            b = getattr(lm_head, "bias", None)
            head_bias = bias.detach() if bias is not None else (b.detach() if isinstance(b, torch.Tensor) else None)

        if weight.ndim != 2:
            raise ValueError(f"lm_head weight must be 2D [V, H], got {tuple(weight.shape)}")

        full_vocab_size = int(weight.shape[0])
        effective_vocab = min(full_vocab_size, valid_vocab_size) if valid_vocab_size is not None else full_vocab_size

        raw_ids = top_token_ids.detach().cpu().tolist() if isinstance(top_token_ids, torch.Tensor) else list(top_token_ids)
        seen: set[int] = set()
        clean_ids: list[int] = []
        for raw_id in raw_ids:
            tid = int(raw_id)
            if 0 <= tid < effective_vocab and tid not in seen:
                seen.add(tid)
                clean_ids.append(tid)

        if not clean_ids:
            raise ValueError("top_token_ids must contain at least one valid token ID")

        ids_t = torch.tensor(clean_ids, dtype=torch.long, device=weight.device)
        sub_w = weight.index_select(0, ids_t).contiguous()
        sub_b = head_bias.index_select(0, ids_t).contiguous() if head_bias is not None else None

        self.full_vocab_size = full_vocab_size
        self.valid_vocab_size = effective_vocab
        self.shortlist_size = len(clean_ids)
        self.hidden_size = int(weight.shape[1])

        self.register_buffer("sub_weight", sub_w, persistent=True)
        if sub_b is not None:
            self.register_buffer("sub_bias", sub_b, persistent=True)
        else:
            self.sub_bias = None
        self.register_buffer("top_token_ids", ids_t, persistent=True)

        self._id_to_sub_idx: dict[int, int] = {tid: idx for idx, tid in enumerate(clean_ids)}
        full_to_sub = torch.full((full_vocab_size,), -1, dtype=torch.long, device=weight.device)
        full_to_sub[ids_t] = torch.arange(len(clean_ids), dtype=torch.long, device=weight.device)
        self.register_buffer("_full_to_sub", full_to_sub, persistent=False)

    @property
    def memory_reduction_ratio(self) -> float:
        return self.full_vocab_size / max(1, self.shortlist_size)

    @classmethod
    def from_lm_head(
        cls,
        lm_head: nn.Module | torch.Tensor,
        vocab_limit: int = 32768,
        token_ids: Sequence[int] | torch.Tensor | None = None,
        valid_vocab_size: int | None = None,
    ) -> FRSpecVocabHead:
        if vocab_limit < 1:
            raise ValueError(f"vocab_limit must be >= 1, got {vocab_limit}")
        w = lm_head if isinstance(lm_head, torch.Tensor) else lm_head.weight
        full_v = int(w.shape[0])
        eff_v = min(full_v, valid_vocab_size) if valid_vocab_size is not None else full_v

        if token_ids is None:
            selected: Sequence[int] | torch.Tensor = range(min(vocab_limit, eff_v))
        else:
            raw = token_ids.detach().cpu().tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
            selected = raw[:vocab_limit]
        return cls(lm_head=lm_head, top_token_ids=selected, valid_vocab_size=valid_vocab_size)

    @classmethod
    def from_token_frequencies(
        cls,
        lm_head: nn.Module | torch.Tensor,
        token_frequencies: Mapping[int, float | int] | Sequence[float | int] | torch.Tensor,
        vocab_limit: int = 32768,
        valid_vocab_size: int | None = None,
    ) -> FRSpecVocabHead:
        if vocab_limit < 1:
            raise ValueError(f"vocab_limit must be >= 1, got {vocab_limit}")
        w = lm_head if isinstance(lm_head, torch.Tensor) else lm_head.weight
        full_v = int(w.shape[0])
        eff_v = min(full_v, valid_vocab_size) if valid_vocab_size is not None else full_v
        limit = min(vocab_limit, eff_v)

        if isinstance(token_frequencies, Mapping):
            ranked = sorted(
                ((int(tid), float(freq)) for tid, freq in token_frequencies.items() if 0 <= int(tid) < eff_v),
                key=lambda item: (-item[1], item[0]),
            )
            top_ids = [tid for tid, _ in ranked[:limit]]
        else:
            freqs = (
                token_frequencies.detach().to(dtype=torch.float32, device="cpu")
                if isinstance(token_frequencies, torch.Tensor)
                else torch.tensor(list(token_frequencies), dtype=torch.float32)
            )
            if freqs.ndim != 1:
                raise ValueError(f"token_frequencies must be 1D, got shape {tuple(freqs.shape)}")
            n = min(int(freqs.shape[0]), eff_v)
            k = min(limit, n)
            _, idx = torch.topk(freqs[:n], k=k, largest=True, sorted=True)
            top_ids = idx.tolist()

        return cls(lm_head=lm_head, top_token_ids=top_ids, valid_vocab_size=valid_vocab_size)

    def draft_logits(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute compact [..., V_sub] logits and return (sub_logits, top_token_ids)."""
        sub_w = self.sub_weight
        sub_b = self.sub_bias
        top_ids = self.top_token_ids
        if sub_w.device != hidden.device:
            sub_w = sub_w.to(device=hidden.device)
            if sub_b is not None:
                sub_b = sub_b.to(device=hidden.device)
            top_ids = top_ids.to(device=hidden.device)
        inp = hidden.to(dtype=sub_w.dtype)
        return F.linear(inp, sub_w, sub_b), top_ids

    def map_to_full_ids(self, sub_indices: torch.Tensor) -> torch.Tensor:
        return self.top_token_ids.to(device=sub_indices.device)[sub_indices]

    def shortlist_prob(
        self,
        probs_sub: torch.Tensor,
        token_id: int | torch.Tensor,
    ) -> float | torch.Tensor:
        """Look up q(token_id) directly from shortlist probabilities without expanding to [V].

        Returns 0.0 (or zero tensor) when token_id lies outside the shortlist.
        """
        if isinstance(token_id, torch.Tensor):
            dev = probs_sub.device
            tok_t = token_id.to(device=dev, dtype=torch.long)
            in_bounds = (tok_t >= 0) & (tok_t < self.full_vocab_size)
            safe_tok = tok_t.clamp(0, self.full_vocab_size - 1)
            lut = self._full_to_sub
            if lut.device != dev:
                lut = lut.to(device=dev)
            sub_idx = lut[safe_tok]
            valid = in_bounds & (sub_idx >= 0)
            safe_sub = sub_idx.clamp_min(0)
            if probs_sub.ndim == 1:
                gathered = probs_sub[safe_sub]
            else:
                gathered = probs_sub.gather(-1, safe_sub.unsqueeze(-1)).squeeze(-1)
            return torch.where(valid, gathered, torch.zeros_like(gathered))

        sub_idx = self._id_to_sub_idx.get(int(token_id), -1)
        if sub_idx < 0:
            return 0.0
        val = probs_sub[..., sub_idx]
        return float(val.item()) if val.ndim == 0 else float(val.reshape(-1)[0].item())

    def expand_probs_to_full(self, sub_probs: torch.Tensor) -> torch.Tensor:
        """Scatter shortlist probabilities [V_sub] into full vocabulary [V] (0 outside shortlist)."""
        full = torch.zeros(self.full_vocab_size, dtype=sub_probs.dtype, device=sub_probs.device)
        full.index_copy_(0, self.top_token_ids.to(device=sub_probs.device), sub_probs)
        return full


@dataclass(slots=True)
class _DraftDistribution:
    """Compact representation of a single draft step's sampling distribution q."""

    token_id: int
    prob_of_token: float
    full_probs: torch.Tensor | None = None
    sub_probs: torch.Tensor | None = None
    top_token_ids: torch.Tensor | None = None
    fr_spec_head: FRSpecVocabHead | None = None
    is_point_mass: bool = False

    def prob_of(self, token_id: int) -> float:
        """Return q(token_id) without expanding shortlist probabilities to full [V]."""
        tid = int(token_id)
        if tid == self.token_id:
            return float(self.prob_of_token)
        if self.is_point_mass:
            return 0.0
        if self.sub_probs is not None and self.fr_spec_head is not None:
            return float(self.fr_spec_head.shortlist_prob(self.sub_probs, tid))
        if self.full_probs is not None:
            if 0 <= tid < int(self.full_probs.shape[-1]):
                return float(self.full_probs[tid].item())
            return 0.0
        if self.sub_probs is not None and self.top_token_ids is not None:
            matches = (self.top_token_ids == tid).nonzero(as_tuple=False)
            if matches.numel() > 0:
                return float(self.sub_probs[int(matches[0].item())].item())
            return 0.0
        return 0.0

    def to_full_probs(self, full_vocab_size: int, device: torch.device) -> torch.Tensor:
        if self.full_probs is not None:
            p = self.full_probs.to(device=device, dtype=torch.float32).reshape(-1)
            cur_v = int(p.shape[0])
            if cur_v == full_vocab_size:
                return p
            if cur_v < full_vocab_size:
                out = torch.zeros(full_vocab_size, dtype=torch.float32, device=device)
                out[:cur_v] = p
                return out
            return p[:full_vocab_size]
        out = torch.zeros(full_vocab_size, dtype=torch.float32, device=device)
        if self.is_point_mass:
            if 0 <= self.token_id < full_vocab_size:
                out[self.token_id] = 1.0
            return out
        if self.sub_probs is not None and self.top_token_ids is not None:
            out.index_copy_(
                0,
                self.top_token_ids.to(device=device, dtype=torch.long),
                self.sub_probs.to(device=device, dtype=torch.float32),
            )
            return out
        if 0 <= self.token_id < full_vocab_size:
            out[self.token_id] = float(self.prob_of_token)
        return out


def should_stop_adaptive_draft(
    top1_prob: float,
    drafted_count: int,
    threshold: float = 0.0,
    min_tokens: int = 1,
) -> bool:
    """Return True when confidence-gated speculative drafting should stop early.

    Disabled whenever ``threshold <= 0.0``. Never stops before ``min_tokens``
    draft tokens have been produced.
    """
    thresh = float(threshold)
    if thresh <= 0.0:
        return False
    min_k = max(0, int(min_tokens))
    if int(drafted_count) < min_k:
        return False
    return float(top1_prob) < thresh


@dataclass(slots=True)
class AdaptiveDraftGate:
    """Confidence-gated early stopping controller for speculative drafting.

    Stops drafting once the draft distribution's top-1 probability drops below
    ``threshold`` after at least ``min_tokens`` tokens have been drafted.
    """

    threshold: float = 0.0
    min_tokens: int = 1

    def __post_init__(self) -> None:
        self.threshold = float(self.threshold)
        self.min_tokens = max(0, int(self.min_tokens))

    @property
    def enabled(self) -> bool:
        return self.threshold > 0.0

    def should_stop(self, top1_prob: float, drafted_count: int) -> bool:
        return should_stop_adaptive_draft(
            top1_prob=top1_prob,
            drafted_count=drafted_count,
            threshold=self.threshold,
            min_tokens=self.min_tokens,
        )

    def effective_length(
        self,
        top1_probs: Sequence[float],
        max_k: int | None = None,
    ) -> int:
        """Return draft prefix length kept before confidence drops below threshold."""
        n = len(top1_probs)
        cap = n if max_k is None else min(n, max(0, int(max_k)))
        if cap == 0 or not self.enabled:
            return cap
        kept = 0
        for i in range(cap):
            kept = i + 1
            if self.should_stop(float(top1_probs[i]), kept):
                break
        return kept


def _draft_dist_top1_prob(dist: _DraftDistribution) -> float:
    if dist.full_probs is not None and dist.full_probs.numel() > 0:
        return float(dist.full_probs.max().item())
    if dist.sub_probs is not None and dist.sub_probs.numel() > 0:
        return float(dist.sub_probs.max().item())
    return float(dist.prob_of_token)


class _SlidingWindowKVRing:
    """Compact static sliding-window KV ring buffer with O(1) crop() rollback."""

    def __init__(self, window_size: int = 2048) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = int(window_size)
        self._k_buf: torch.Tensor | None = None
        self._v_buf: torch.Tensor | None = None
        self._total_len: int = 0
        self._start_pos: int = 0

    @property
    def seq_len(self) -> int:
        return self._total_len

    @property
    def valid_len(self) -> int:
        return self._total_len - self._start_pos

    def reset(self) -> None:
        self._total_len = 0
        self._start_pos = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        self._total_len = min(self._total_len, target)
        self._start_pos = min(self._start_pos, self._total_len)

    def _ensure_buf(self, k: torch.Tensor) -> None:
        b, n_kv, _, d = k.shape
        if (
            self._k_buf is None
            or self._k_buf.shape[0] != b
            or self._k_buf.shape[1] != n_kv
            or self._k_buf.shape[3] != d
            or self._k_buf.device != k.device
            or self._k_buf.dtype != k.dtype
        ):
            self._k_buf = torch.zeros((b, n_kv, self.window_size, d), device=k.device, dtype=k.dtype)
            self._v_buf = torch.zeros((b, n_kv, self.window_size, d), device=k.device, dtype=k.dtype)
            self._total_len = 0
            self._start_pos = 0

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append [B, n_kv, S, D] keys/values into the ring and return chronological valid (K, V)."""
        self._ensure_buf(k)
        assert self._k_buf is not None and self._v_buf is not None
        s = int(k.shape[2])
        if s == 0:
            res = self.get()
            assert res is not None
            return res

        w = self.window_size
        if s >= w:
            k_tail = k[:, :, -w:, :]
            v_tail = v[:, :, -w:, :]
            new_start = self._total_len + s - w
            p0 = new_start % w
            if p0 == 0:
                self._k_buf.copy_(k_tail)
                self._v_buf.copy_(v_tail)
            else:
                first = w - p0
                self._k_buf[:, :, p0:, :].copy_(k_tail[:, :, :first, :])
                self._k_buf[:, :, :p0, :].copy_(k_tail[:, :, first:, :])
                self._v_buf[:, :, p0:, :].copy_(v_tail[:, :, :first, :])
                self._v_buf[:, :, :p0, :].copy_(v_tail[:, :, first:, :])
            self._total_len += s
            self._start_pos = self._total_len - w
        else:
            p = self._total_len % w
            if p + s <= w:
                self._k_buf[:, :, p : p + s, :].copy_(k)
                self._v_buf[:, :, p : p + s, :].copy_(v)
            else:
                first = w - p
                self._k_buf[:, :, p:, :].copy_(k[:, :, :first, :])
                self._k_buf[:, :, : s - first, :].copy_(k[:, :, first:, :])
                self._v_buf[:, :, p:, :].copy_(v[:, :, :first, :])
                self._v_buf[:, :, : s - first, :].copy_(v[:, :, first:, :])
            self._total_len += s
            if self._total_len - self._start_pos > w:
                self._start_pos = self._total_len - w

        res = self.get()
        assert res is not None
        return res

    def get(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return chronological (K, V) over the active window, or None if empty."""
        n = self._total_len - self._start_pos
        if self._k_buf is None or self._v_buf is None or n <= 0:
            return None
        w = self.window_size
        p0 = self._start_pos % w
        if p0 + n <= w:
            return self._k_buf[:, :, p0 : p0 + n, :], self._v_buf[:, :, p0 : p0 + n, :]
        rem = (p0 + n) - w
        k_out = torch.cat([self._k_buf[:, :, p0:, :], self._k_buf[:, :, :rem, :]], dim=2)
        v_out = torch.cat([self._v_buf[:, :, p0:, :], self._v_buf[:, :, :rem, :]], dim=2)
        return k_out, v_out


_ZERO_CENTERED_NORM_MODEL_TOKENS = (
    "qwen3_5",
    "qwen3.5",
    "qwen3_8",
    "qwen3.8",
    "qwen3_next",
    "qwen4_exp",
)


def _is_zero_centered_norm_model(model_type: str | None) -> bool:
    """Return True if model_type uses Gemma/Qwen3.5/Qwen3.8 (1.0 + weight) RMSNorm."""
    mtype = str(model_type or "").strip().lower()
    return any(tok in mtype for tok in _ZERO_CENTERED_NORM_MODEL_TOKENS)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _extract_mtp_config_fields(config: Any) -> dict[str, Any]:
    """Extract normalized MTP architecture fields from a dict or HF PretrainedConfig."""
    if config is None:
        return {}
    text_cfg = _cfg_get(config, "text_config", None)
    src = text_cfg if text_cfg is not None else config

    model_type = _cfg_get(src, "model_type", None) or _cfg_get(config, "model_type", "")
    qwen35_norm = _is_zero_centered_norm_model(model_type)

    rope_params = _cfg_get(src, "rope_parameters", None)
    if not isinstance(rope_params, Mapping):
        rope_params = _cfg_get(config, "rope_parameters", None)
    rope_scaling = _cfg_get(src, "rope_scaling", None)
    if not isinstance(rope_scaling, Mapping):
        rope_scaling = _cfg_get(config, "rope_scaling", None)

    partial_rotary_factor = _cfg_get(src, "partial_rotary_factor", None)
    if partial_rotary_factor is None and isinstance(rope_params, Mapping):
        partial_rotary_factor = rope_params.get("partial_rotary_factor")
    if partial_rotary_factor is None and isinstance(rope_scaling, Mapping):
        partial_rotary_factor = rope_scaling.get("partial_rotary_factor")

    rotary_dim = _cfg_get(src, "rotary_dim", None)
    if rotary_dim is None and isinstance(rope_params, Mapping):
        rotary_dim = rope_params.get("rotary_dim")

    rope_theta = _cfg_get(src, "rope_theta", None)
    if rope_theta is None and isinstance(rope_params, Mapping):
        rope_theta = rope_params.get("rope_theta")
    if rope_theta is None and isinstance(rope_scaling, Mapping):
        rope_theta = rope_scaling.get("rope_theta")
    if rope_theta is None and (
        partial_rotary_factor is not None or rotary_dim is not None or qwen35_norm
    ):
        rope_theta = 1000000.0

    rms_eps = _cfg_get(src, "rms_norm_eps", None)
    if rms_eps is None:
        rms_eps = _cfg_get(config, "rms_norm_eps", 1e-6)

    num_heads = _cfg_get(src, "num_attention_heads", None)
    num_kv_heads = _cfg_get(src, "num_key_value_heads", None)
    head_dim = _cfg_get(src, "head_dim", None)
    vocab_size = _cfg_get(src, "vocab_size", None) or _cfg_get(config, "vocab_size", None)

    return {
        "model_type": str(model_type or ""),
        "qwen35_norm": bool(qwen35_norm),
        "rms_eps": float(rms_eps),
        "num_heads": int(num_heads) if num_heads is not None else None,
        "num_kv_heads": int(num_kv_heads) if num_kv_heads is not None else None,
        "head_dim": int(head_dim) if head_dim is not None else None,
        "partial_rotary_factor": (
            float(partial_rotary_factor) if partial_rotary_factor is not None else None
        ),
        "rotary_dim": int(rotary_dim) if rotary_dim is not None else None,
        "rope_theta": float(rope_theta) if rope_theta is not None else None,
        "vocab_size": int(vocab_size) if vocab_size is not None else None,
    }


def _build_mtp_rope_tables(
    rotary_dim: int,
    max_seq_len: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute NeoX-style RoPE cos/sin tables of shape [max_seq_len, rotary_dim]."""
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class Int4ScratchWorkspace:
    """Per-device pre-allocated CUDA scratch buffers for bare-metal INT4 GEMM/GEMV."""

    __slots__ = (
        "_retired",
        "argmax_out",
        "cta_idx",
        "cta_vals",
        "device",
        "topk_idx_out",
        "topk_vals_out",
        "x_q8_u32",
        "x_scale",
        "x_sum8",
    )

    def __init__(
        self,
        device: torch.device,
        *,
        init_m: int = 32,
        init_k_pad: int = 32768,
        init_vocab: int = 262144,
    ) -> None:
        self.device = device
        self._retired: list[torch.Tensor] = []
        max_groups = max(1, init_k_pad // 32)
        max_ctas = max(1, (init_vocab + 63) // 64)
        max_topk_elems = max(init_m * max_ctas, init_m * ((init_vocab + 255) // 256) * 16)
        max_splitk_elems = 8 * min(max(1, init_m), 16) * min(max(1, init_vocab), 8192)
        self.x_q8_u32 = torch.empty((init_m * (init_k_pad // 4),), dtype=torch.int32, device=device)
        self.x_scale = torch.empty((init_m * max_groups,), dtype=torch.float32, device=device)
        self.x_sum8 = torch.empty((init_m * max_groups,), dtype=torch.int32, device=device)
        self.cta_vals = torch.empty((max(max_topk_elems, max_splitk_elems),), dtype=torch.float32, device=device)
        self.cta_idx = torch.empty((max_topk_elems,), dtype=torch.int32, device=device)
        self.argmax_out = torch.empty((32,), dtype=torch.int64, device=device)
        self.topk_vals_out = torch.empty((32, 16), dtype=torch.float32, device=device)
        self.topk_idx_out = torch.empty((32, 16), dtype=torch.int64, device=device)

    def get_buffers(
        self,
        m: int,
        k_pad: int,
        group_size: int,
        out_features: int,
        epilogue_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return workspace buffers without freeing graph-captured tensors on oversize eager calls."""
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        req_q8 = max(1, m * (k_pad // 4))
        req_grp = max(1, m * (k_pad // group_size))
        x_q8 = (
            self.x_q8_u32
            if (capturing or self.x_q8_u32.numel() >= req_q8)
            else torch.empty((req_q8,), dtype=torch.int32, device=self.device)
        )
        x_sc = (
            self.x_scale
            if (capturing or self.x_scale.numel() >= req_grp)
            else torch.empty((req_grp,), dtype=torch.float32, device=self.device)
        )
        x_s8 = (
            self.x_sum8
            if (capturing or self.x_sum8.numel() >= req_grp)
            else torch.empty((req_grp,), dtype=torch.int32, device=self.device)
        )
        if epilogue_mode == 0:
            if 2 <= m <= 32 and out_features < 16384:
                linear_ctas = (out_features + 63) // 64
                m_blocks = (m + 15) // 16
                total_ctas = linear_ctas * m_blocks
                if total_ctas < 256:
                    split_k = 8 if total_ctas < 128 else 2
                    req_lin = max(1, split_k * m * out_features)
                    c_vals_lin = (
                        self.cta_vals
                        if (capturing or self.cta_vals.numel() >= req_lin)
                        else torch.empty((req_lin,), dtype=torch.float32, device=self.device)
                    )
                    return x_q8, x_sc, x_s8, c_vals_lin, None
            return x_q8, x_sc, x_s8, None, None
        req_ctas = ((out_features + 63) // 64) if epilogue_mode == 1 else ((out_features + 255) // 256)
        req_cta_elems = max(1, m * req_ctas * (16 if epilogue_mode == 2 else 1))
        c_vals = (
            self.cta_vals
            if (capturing or self.cta_vals.numel() >= req_cta_elems)
            else torch.empty((req_cta_elems,), dtype=torch.float32, device=self.device)
        )
        c_idx = (
            self.cta_idx
            if (capturing or self.cta_idx.numel() >= req_cta_elems)
            else torch.empty((req_cta_elems,), dtype=torch.int32, device=self.device)
        )
        return x_q8, x_sc, x_s8, c_vals, c_idx

    def ensure(self, m: int, k_pad: int, group_size: int, out_features: int, epilogue_mode: int) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        req_q8 = max(1, m * (k_pad // 4))
        if self.x_q8_u32.numel() < req_q8:
            self._retired.append(self.x_q8_u32)
            self.x_q8_u32 = torch.empty((req_q8,), dtype=torch.int32, device=self.device)
        req_grp = max(1, m * (k_pad // group_size))
        if self.x_scale.numel() < req_grp:
            self._retired.append(self.x_scale)
            self.x_scale = torch.empty((req_grp,), dtype=torch.float32, device=self.device)
        if self.x_sum8.numel() < req_grp:
            self._retired.append(self.x_sum8)
            self.x_sum8 = torch.empty((req_grp,), dtype=torch.int32, device=self.device)
        if epilogue_mode == 0:
            if m >= 2:
                req_lin_elems = max(1, 8 * m * out_features)
                if self.cta_vals.numel() < req_lin_elems:
                    self._retired.append(self.cta_vals)
                    self.cta_vals = torch.empty((req_lin_elems,), dtype=torch.float32, device=self.device)
        else:
            req_ctas = ((out_features + 63) // 64) if epilogue_mode == 1 else ((out_features + 255) // 256)
            req_cta_elems = max(1, m * req_ctas * (16 if epilogue_mode == 2 else 1))
            if self.cta_vals.numel() < req_cta_elems:
                self._retired.append(self.cta_vals)
                self.cta_vals = torch.empty((req_cta_elems,), dtype=torch.float32, device=self.device)
            if self.cta_idx.numel() < req_cta_elems:
                self._retired.append(self.cta_idx)
                self.cta_idx = torch.empty((req_cta_elems,), dtype=torch.int32, device=self.device)


_INT4_WORKSPACES: dict[torch.device, Int4ScratchWorkspace] = {}


def get_int4_scratch_workspace(device: torch.device) -> Int4ScratchWorkspace:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    ws = _INT4_WORKSPACES.get(dev)
    if ws is None:
        ws = Int4ScratchWorkspace(dev)
        _INT4_WORKSPACES[dev] = ws
    return ws


class Int4MtpLinear(nn.Module):
    """Group-32/64/128 32-element half-split INT4 linear layer with fused Argmax/Top-16 epilogues."""

    def __init__(
        self,
        qweight: torch.Tensor,
        qscale: torch.Tensor,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
        *,
        group_size: int | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        k_pad = int(qweight.shape[1]) * 2
        if group_size is None:
            num_g = max(1, int(qscale.shape[1])) if qscale.ndim == 2 else 1
            inferred_g = k_pad // num_g
            self.group_size = inferred_g if inferred_g in (32, 64, 128) else 128
        else:
            self.group_size = int(group_size)
        self.k_pad = k_pad
        self._out_dtype = qscale.dtype if out_dtype is None else out_dtype
        self.register_buffer("qweight", qweight.detach().contiguous())
        self.register_buffer("qscale", qscale.detach().contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().contiguous())
        else:
            self.bias = None

    @property
    def dtype(self) -> torch.dtype:
        return self._out_dtype

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 128,
    ) -> Int4MtpLinear:
        """Quantize a 2D [out_features, in_features] weight into Group-32/64/128 half-split INT4."""
        if weight.ndim != 2:
            raise ValueError(f"Int4MtpLinear weight must be 2D, got shape {tuple(weight.shape)}")
        from mate.cuda_ext._ops_spec import pack_int4_half_split

        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        qweight, qscale, eff_g = pack_int4_half_split(weight, group_size=group_size)
        return cls(
            qweight=qweight,
            qscale=qscale,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            group_size=eff_g,
            out_dtype=weight.dtype,
        )

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        from mate.cuda_ext._ops_spec import unpack_int4_half_split

        eff_dtype = self._out_dtype if dtype is None else dtype
        return unpack_int4_half_split(
            self.qweight,
            self.qscale,
            self.in_features,
            self.group_size,
            dtype=eff_dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        cap = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0

        if x_2d.is_cuda and self.qweight.is_cuda:
            from mate.cuda_ext._ops_spec import (
                INT4_EPI_LINEAR,
                has_dflash_int4_ops,
                int4_gemm,
            )

            if has_dflash_int4_ops():
                ws = get_int4_scratch_workspace(x_2d.device)
                x_q8, x_sc, x_s8, c_vals, _ = ws.get_buffers(
                    m, self.k_pad, self.group_size, self.out_features, INT4_EPI_LINEAR
                )
                out_2d = (
                    out.reshape(m, self.out_features)
                    if out is not None
                    else torch.empty((m, self.out_features), dtype=x.dtype, device=x.device)
                )
                int4_gemm(
                    x_2d,
                    self.qweight,
                    self.qscale,
                    self.group_size,
                    bias=self.bias,
                    softcap=cap,
                    epilogue_mode=INT4_EPI_LINEAR,
                    x_q8_u32=x_q8,
                    x_scale=x_sc,
                    x_sum8=x_s8,
                    cta_vals=c_vals,
                    out_y=out_2d,
                )
                return out_2d.reshape(*orig_shape[:-1], self.out_features)

        w = self.dequantize(x.dtype)
        b = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        y = F.linear(x_2d, w, b)
        if cap > 0.0:
            y = (torch.tanh(y.to(torch.float32) / cap) * cap).to(dtype=x.dtype)
        if out is not None:
            out.reshape(m, self.out_features).copy_(y)
            return out
        return y.reshape(*orig_shape[:-1], self.out_features)

    def forward_argmax(
        self,
        x: torch.Tensor,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        d2t: torch.Tensor | None = None,
        out_tok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from mate.cuda_ext._ops_spec import (
            INT4_EPI_ARGMAX,
            has_dflash_int4_ops,
            int4_gemm,
        )

        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        cap = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0
        eff_v = int(valid_vocab_size) if (valid_vocab_size is not None and valid_vocab_size > 0) else 0

        if x_2d.is_cuda and self.qweight.is_cuda and m <= 16 and has_dflash_int4_ops():
            ws = get_int4_scratch_workspace(x_2d.device)
            x_q8, x_sc, x_s8, c_vals, c_idx = ws.get_buffers(
                m, self.k_pad, self.group_size, self.out_features, INT4_EPI_ARGMAX
            )
            target_out = out_tok if out_tok is not None else ws.argmax_out[:m]
            int4_gemm(
                x_2d,
                self.qweight,
                self.qscale,
                self.group_size,
                bias=self.bias,
                softcap=cap,
                epilogue_mode=INT4_EPI_ARGMAX,
                valid_vocab_size=eff_v,
                x_q8_u32=x_q8,
                x_scale=x_sc,
                x_sum8=x_s8,
                cta_vals=c_vals,
                cta_idx=c_idx,
                out_idx=target_out,
                d2t=d2t,
            )
            return target_out if out_tok is not None else target_out.clone()

        logits = self.forward(x_2d, softcap=softcap).to(torch.float32)
        if 0 < eff_v < self.out_features:
            logits = logits[:, :eff_v]
        toks = torch.argmax(logits, dim=-1).to(dtype=torch.int64)
        if d2t is not None and d2t.numel() >= self.out_features:
            toks = toks + d2t.to(device=toks.device, dtype=torch.int64)[toks]
        if out_tok is not None:
            out_tok.view(-1)[:m].copy_(toks.to(dtype=out_tok.dtype))
            return out_tok
        return toks

    def forward_topk(
        self,
        x: torch.Tensor,
        k: int = 16,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        out_vals: torch.Tensor | None = None,
        out_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from mate.cuda_ext._ops_spec import (
            INT4_EPI_TOPK16,
            has_dflash_int4_ops,
            int4_gemm,
        )

        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        tk = int(k)
        cap = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0
        eff_v = int(valid_vocab_size) if (valid_vocab_size is not None and valid_vocab_size > 0) else 0

        if (
            x_2d.is_cuda
            and self.qweight.is_cuda
            and m <= 16
            and 1 <= tk <= 16
            and has_dflash_int4_ops()
        ):
            ws = get_int4_scratch_workspace(x_2d.device)
            x_q8, x_sc, x_s8, c_vals, c_idx = ws.get_buffers(
                m, self.k_pad, self.group_size, self.out_features, INT4_EPI_TOPK16
            )
            tv = (
                out_vals
                if out_vals is not None
                else torch.empty((m, tk), dtype=torch.float32, device=x_2d.device)
            )
            ti = (
                out_idx
                if out_idx is not None
                else torch.empty((m, tk), dtype=torch.int64, device=x_2d.device)
            )
            int4_gemm(
                x_2d,
                self.qweight,
                self.qscale,
                self.group_size,
                bias=self.bias,
                softcap=cap,
                epilogue_mode=INT4_EPI_TOPK16,
                valid_vocab_size=eff_v,
                top_k=tk,
                x_q8_u32=x_q8,
                x_scale=x_sc,
                x_sum8=x_s8,
                cta_vals=c_vals,
                cta_idx=c_idx,
                out_vals=tv,
                out_idx=ti,
            )
            return tv, ti

        logits = self.forward(x_2d, softcap=softcap).to(torch.float32)
        lim = eff_v if (0 < eff_v < self.out_features) else self.out_features
        k_avail = min(tk, lim)
        vals, idx = torch.topk(logits[:, :lim], k_avail, dim=-1, largest=True, sorted=True)
        idx = idx.to(dtype=torch.int64)
        if k_avail < tk:
            vals = torch.cat(
                (vals, torch.full((m, tk - k_avail), float("-inf"), dtype=torch.float32, device=x_2d.device)),
                dim=-1,
            )
            idx = torch.cat(
                (idx, torch.zeros((m, tk - k_avail), dtype=torch.int64, device=x_2d.device)),
                dim=-1,
            )
        if out_vals is not None:
            out_vals.view(-1)[: m * tk].view(m, tk).copy_(vals)
            vals = out_vals
        if out_idx is not None:
            out_idx.view(-1)[: m * tk].view(m, tk).copy_(idx.to(dtype=out_idx.dtype))
            idx = out_idx
        return vals, idx


def _infer_attn_head_layout(
    q_out: int,
    k_out: int,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
) -> tuple[int, int, int]:
    """Resolve (num_heads, num_kv_heads, head_dim) from projection dimensions."""
    if head_dim is not None and head_dim > 0:
        hd = int(head_dim)
        nh = int(num_heads) if num_heads is not None else max(1, q_out // hd)
        nkv = int(num_kv_heads) if num_kv_heads is not None else max(1, k_out // hd)
        if q_out == nh * hd and k_out == nkv * hd:
            return nh, nkv, hd

    if num_heads is not None and num_kv_heads is not None:
        if q_out % num_heads != 0:
            raise ValueError(f"q_out ({q_out}) must be divisible by num_heads ({num_heads})")
        hd = q_out // num_heads
        if k_out != num_kv_heads * hd:
            raise ValueError(f"k_out ({k_out}) must equal num_kv_heads * head_dim ({num_kv_heads * hd})")
        return num_heads, num_kv_heads, hd

    if num_heads is not None:
        hd = q_out // num_heads
        kv_h = max(1, k_out // hd)
        return num_heads, kv_h, hd

    for d in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if q_out % d == 0 and k_out % d == 0:
            nh = q_out // d
            nkv = k_out // d
            if nh >= nkv and nh % nkv == 0:
                return nh, nkv, d
    return 1, 1, q_out


class _StaticCausalSelfAttn(nn.Module):
    """Single-layer causal self-attention with compact static KV ring for Native MTP.

    Supports Qwen3.5/Qwen3.8 features when present: QK-Norm, gated Q-projection
    (2 * num_heads * head_dim), partial RoPE, zero-centered (1 + w) RMSNorm,
    optional Int4 weight quantization, and CUDA-graphable 1-step static decode.
    """

    def __init__(
        self,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        o_proj: torch.Tensor,
        *,
        q_bias: torch.Tensor | None = None,
        k_bias: torch.Tensor | None = None,
        v_bias: torch.Tensor | None = None,
        o_bias: torch.Tensor | None = None,
        attn_norm_weight: torch.Tensor | None = None,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        max_seq_len: int = 2048,
        rms_eps: float = 1e-6,
        qwen35_norm: bool = False,
        rope_theta: float | None = None,
        partial_rotary_factor: float | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("q_w", q_proj.detach().clone())
        self.register_buffer("k_w", k_proj.detach().clone())
        self.register_buffer("v_w", v_proj.detach().clone())
        self.register_buffer("o_w", o_proj.detach().clone())
        if q_bias is not None:
            self.register_buffer("q_b", q_bias.detach().clone())
        else:
            self.q_b = None
        if k_bias is not None:
            self.register_buffer("k_b", k_bias.detach().clone())
        else:
            self.k_b = None
        if v_bias is not None:
            self.register_buffer("v_b", v_bias.detach().clone())
        else:
            self.v_b = None
        if o_bias is not None:
            self.register_buffer("o_b", o_bias.detach().clone())
        else:
            self.o_b = None
        if attn_norm_weight is not None:
            self.register_buffer("attn_norm_w", attn_norm_weight.detach().clone())
        else:
            self.attn_norm_w = None
        if q_norm_weight is not None:
            self.register_buffer("q_norm_w", q_norm_weight.detach().clone())
        else:
            self.q_norm_w = None
        if k_norm_weight is not None:
            self.register_buffer("k_norm_w", k_norm_weight.detach().clone())
        else:
            self.k_norm_w = None

        self.q_q4: Int4MtpLinear | None = None
        self.k_q4: Int4MtpLinear | None = None
        self.v_q4: Int4MtpLinear | None = None
        self.o_q4: Int4MtpLinear | None = None
        self.quantized_4bit: bool = False

        q_out = int(q_proj.shape[0])
        k_out = int(k_proj.shape[0])
        o_in = int(o_proj.shape[1])

        inferred_hd = head_dim
        if inferred_hd is None and q_norm_weight is not None and q_norm_weight.ndim == 1:
            inferred_hd = int(q_norm_weight.shape[0])
        elif inferred_hd is None and k_norm_weight is not None and k_norm_weight.ndim == 1:
            inferred_hd = int(k_norm_weight.shape[0])

        # Detect Qwen3.5/Qwen3.8 gated Q-projection: q_proj emits [q, gate] -> 2 * num_heads * head_dim.
        if q_out == 2 * o_in:
            self.has_q_gate = True
            eff_q_out = o_in
        elif (
            num_heads is not None
            and inferred_hd is not None
            and q_out == 2 * int(num_heads) * int(inferred_hd)
        ):
            self.has_q_gate = True
            eff_q_out = q_out // 2
        else:
            self.has_q_gate = False
            eff_q_out = q_out

        self.num_heads, self.num_kv_heads, self.head_dim = _infer_attn_head_layout(
            eff_q_out, k_out, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=inferred_hd
        )
        self.rms_eps = float(rms_eps)
        self.qwen35_norm = bool(qwen35_norm)
        self.max_seq_len = int(max_seq_len)
        self.kv_ring = _SlidingWindowKVRing(window_size=self.max_seq_len)

        # Partial or full RoPE tables (enabled whenever rotary_dim, partial_rotary_factor, or rope_theta is set).
        if rotary_dim is not None:
            eff_rot = int(rotary_dim)
        elif partial_rotary_factor is not None:
            eff_rot = round(self.head_dim * float(partial_rotary_factor))
            eff_rot -= eff_rot % 2
        elif rope_theta is not None:
            eff_rot = self.head_dim
        else:
            eff_rot = 0
        eff_rot = max(0, min(self.head_dim, eff_rot))
        self.rotary_dim = eff_rot
        self.rope_theta = float(rope_theta) if rope_theta is not None else 1000000.0
        if self.rotary_dim > 0:
            cos_t, sin_t = _build_mtp_rope_tables(
                self.rotary_dim, self.max_seq_len, self.rope_theta, device=q_proj.device
            )
            self.register_buffer("rope_cos", cos_t, persistent=False)
            self.register_buffer("rope_sin", sin_t, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

    @property
    def seq_len(self) -> int:
        return self.kv_ring.seq_len

    def _compute_dtype(self, fallback: torch.dtype) -> torch.dtype:
        if self.quantized_4bit and self.q_q4 is not None:
            return self.q_q4.dtype
        if self.q_w.numel() > 0:
            return self.q_w.dtype
        return fallback

    def _proj_q(self, inp: torch.Tensor) -> torch.Tensor:
        if self.quantized_4bit and self.q_q4 is not None:
            return self.q_q4(inp)
        return F.linear(inp, self.q_w, self.q_b)

    def _proj_k(self, inp: torch.Tensor) -> torch.Tensor:
        if self.quantized_4bit and self.k_q4 is not None:
            return self.k_q4(inp)
        return F.linear(inp, self.k_w, self.k_b)

    def _proj_v(self, inp: torch.Tensor) -> torch.Tensor:
        if self.quantized_4bit and self.v_q4 is not None:
            return self.v_q4(inp)
        return F.linear(inp, self.v_w, self.v_b)

    def _proj_o(self, inp: torch.Tensor) -> torch.Tensor:
        if self.quantized_4bit and self.o_q4 is not None:
            return self.o_q4(inp)
        return F.linear(inp, self.o_w, self.o_b)

    @torch.no_grad()
    def quantize_4bit_(self, group_size: int = 128) -> None:
        if self.quantized_4bit:
            return
        self.q_q4 = Int4MtpLinear.from_weight(self.q_w, self.q_b, group_size=group_size)
        self.k_q4 = Int4MtpLinear.from_weight(self.k_w, self.k_b, group_size=group_size)
        self.v_q4 = Int4MtpLinear.from_weight(self.v_w, self.v_b, group_size=group_size)
        self.o_q4 = Int4MtpLinear.from_weight(self.o_w, self.o_b, group_size=group_size)
        empty = torch.empty((0,), dtype=self.q_w.dtype, device=self.q_w.device)
        self.q_w = empty
        self.k_w = empty
        self.v_w = empty
        self.o_w = empty
        self.q_b = None
        self.k_b = None
        self.v_b = None
        self.o_b = None
        self.quantized_4bit = True

    def crop(self, new_len: int) -> None:
        self.kv_ring.crop(new_len)

    def reset(self) -> None:
        self.kv_ring.reset()

    def _prepare_qkv(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        h = (
            _rms_norm(x, self.attn_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
            if self.attn_norm_w is not None
            else x
        )
        inp = h.to(dtype=self._compute_dtype(x.dtype))
        b, s, _ = inp.shape

        q_raw = self._proj_q(inp)
        gate: torch.Tensor | None = None
        if self.has_q_gate:
            q_4d = q_raw.view(b, s, self.num_heads, self.head_dim * 2)
            q_heads = q_4d[..., : self.head_dim]
            gate = q_4d[..., self.head_dim :].transpose(1, 2)
        else:
            q_heads = q_raw.view(b, s, self.num_heads, self.head_dim)

        k_heads = self._proj_k(inp).view(b, s, self.num_kv_heads, self.head_dim)
        v_heads = self._proj_v(inp).view(b, s, self.num_kv_heads, self.head_dim)

        if self.q_norm_w is not None:
            q_heads = _rms_norm(q_heads, self.q_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
        if self.k_norm_w is not None:
            k_heads = _rms_norm(k_heads, self.k_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)

        return q_heads.transpose(1, 2), k_heads.transpose(1, 2), v_heads.transpose(1, 2), gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        q, k, v, gate = self._prepare_qkv(x)
        b, _, s, _ = q.shape

        if self.rotary_dim > 0 and self.rope_cos is not None and self.rope_sin is not None:
            pos_start = self.kv_ring.seq_len
            pos_ids = (torch.arange(s, device=q.device, dtype=torch.long) + pos_start) % self.max_seq_len
            cos = self.rope_cos.index_select(0, pos_ids).view(1, 1, s, self.rotary_dim).to(dtype=q.dtype)
            sin = self.rope_sin.index_select(0, pos_ids).view(1, 1, s, self.rotary_dim).to(dtype=q.dtype)
            q, k = _apply_partial_rope(q, k, cos, sin)

        k_all, v_all = self.kv_ring.update(k, v)
        kv_len = int(k_all.shape[2])

        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_att = k_all.repeat_interleave(rep, dim=1)
            v_att = v_all.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_all, v_all

        if s == 1:
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            q_pos = torch.arange(s, device=q.device) + max(0, kv_len - s)
            k_pos = torch.arange(kv_len, device=q.device)
            causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=causal_mask)

        if gate is not None:
            attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(dtype=attn_out.dtype)

        merged = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        out = self._proj_o(merged).to(dtype=residual.dtype)
        return residual + out

    def append_kv_only(self, x: torch.Tensor) -> None:
        """Populate kv_ring keys and values for x without running Q/SDPA/O projections."""
        h = (
            _rms_norm(x, self.attn_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
            if self.attn_norm_w is not None
            else x
        )
        inp = h.to(dtype=self._compute_dtype(x.dtype))
        b, s, _ = inp.shape
        k_heads = self._proj_k(inp).view(b, s, self.num_kv_heads, self.head_dim)
        v_heads = self._proj_v(inp).view(b, s, self.num_kv_heads, self.head_dim)
        if self.k_norm_w is not None:
            k_heads = _rms_norm(k_heads, self.k_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
        k = k_heads.transpose(1, 2)
        v = v_heads.transpose(1, 2)
        if self.rotary_dim > 0 and self.rope_cos is not None and self.rope_sin is not None:
            pos_start = self.kv_ring.seq_len
            pos_ids = (torch.arange(s, device=k.device, dtype=torch.long) + pos_start) % self.max_seq_len
            cos = self.rope_cos.index_select(0, pos_ids).view(1, 1, s, self.rotary_dim).to(dtype=k.dtype)
            sin = self.rope_sin.index_select(0, pos_ids).view(1, 1, s, self.rotary_dim).to(dtype=k.dtype)
            _, k = _apply_partial_rope(k, k, cos, sin)
        self.kv_ring.update(k, v)

    def forward_static_step(
        self,
        x: torch.Tensor,
        pos_buf: torch.Tensor,
        k_pos_buf: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape 1-token attention step safe for CUDA graph capture."""
        residual = x
        q, k, v, gate = self._prepare_qkv(x)
        b = int(q.shape[0])
        pos_mod = torch.remainder(pos_buf, self.max_seq_len)

        if self.rotary_dim > 0 and self.rope_cos is not None and self.rope_sin is not None:
            cos = self.rope_cos.index_select(0, pos_mod).view(1, 1, 1, self.rotary_dim).to(dtype=q.dtype)
            sin = self.rope_sin.index_select(0, pos_mod).view(1, 1, 1, self.rotary_dim).to(dtype=q.dtype)
            q, k = _apply_partial_rope(q, k, cos, sin)

        assert self.kv_ring._k_buf is not None and self.kv_ring._v_buf is not None
        self.kv_ring._k_buf.index_copy_(2, pos_mod, k)
        self.kv_ring._v_buf.index_copy_(2, pos_mod, v)

        k_all = self.kv_ring._k_buf
        v_all = self.kv_ring._v_buf
        attn_mask = (k_pos_buf <= pos_buf).view(1, 1, 1, self.max_seq_len)
        if self.num_heads != self.num_kv_heads:
            try:
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=attn_mask, enable_gqa=True
                )
            except TypeError:
                rep = self.num_heads // self.num_kv_heads
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_all.repeat_interleave(rep, dim=1),
                    v_all.repeat_interleave(rep, dim=1),
                    attn_mask=attn_mask,
                )
        else:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)

        if gate is not None:
            attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(dtype=attn_out.dtype)

        merged = attn_out.transpose(1, 2).contiguous().view(b, 1, self.num_heads * self.head_dim)
        out = self._proj_o(merged).to(dtype=residual.dtype)
        return residual + out


class _StateDictMTPLayer(nn.Module):
    """Lightweight MTP layer reconstructed directly from a preserved state_dict."""

    def __init__(
        self,
        enorm_weight: torch.Tensor | None,
        hnorm_weight: torch.Tensor | None,
        eh_proj_weight: torch.Tensor,
        eh_proj_bias: torch.Tensor | None = None,
        out_norm_weight: torch.Tensor | None = None,
        gate_proj: torch.Tensor | None = None,
        up_proj: torch.Tensor | None = None,
        down_proj: torch.Tensor | None = None,
        q_proj: torch.Tensor | None = None,
        k_proj: torch.Tensor | None = None,
        v_proj: torch.Tensor | None = None,
        o_proj: torch.Tensor | None = None,
        q_bias: torch.Tensor | None = None,
        k_bias: torch.Tensor | None = None,
        v_bias: torch.Tensor | None = None,
        o_bias: torch.Tensor | None = None,
        attn_norm_weight: torch.Tensor | None = None,
        mlp_norm_weight: torch.Tensor | None = None,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        max_seq_len: int = 2048,
        rms_eps: float = 1e-6,
        qwen35_norm: bool = False,
        rope_theta: float | None = None,
        partial_rotary_factor: float | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.enorm = nn.Parameter(enorm_weight.detach().clone(), requires_grad=False) if enorm_weight is not None else None
        self.hnorm = nn.Parameter(hnorm_weight.detach().clone(), requires_grad=False) if hnorm_weight is not None else None
        self.eh_proj: nn.Module = nn.Linear(
            eh_proj_weight.shape[1],
            eh_proj_weight.shape[0],
            bias=eh_proj_bias is not None,
            device=eh_proj_weight.device,
            dtype=eh_proj_weight.dtype,
        )
        with torch.no_grad():
            self.eh_proj.weight.copy_(eh_proj_weight)
            if eh_proj_bias is not None and self.eh_proj.bias is not None:
                self.eh_proj.bias.copy_(eh_proj_bias)
        self.eh_proj.requires_grad_(False)
        self.norm = (
            nn.Parameter(out_norm_weight.detach().clone(), requires_grad=False)
            if out_norm_weight is not None
            else None
        )
        self.rms_eps = float(rms_eps)
        self.qwen35_norm = bool(qwen35_norm)

        self.self_attn: _StaticCausalSelfAttn | None = None
        if q_proj is not None and k_proj is not None and v_proj is not None and o_proj is not None:
            self.self_attn = _StaticCausalSelfAttn(
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                o_proj=o_proj,
                q_bias=q_bias,
                k_bias=k_bias,
                v_bias=v_bias,
                o_bias=o_bias,
                attn_norm_weight=attn_norm_weight,
                q_norm_weight=q_norm_weight,
                k_norm_weight=k_norm_weight,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
                rope_theta=rope_theta,
                partial_rotary_factor=partial_rotary_factor,
                rotary_dim=rotary_dim,
            )

        if mlp_norm_weight is not None:
            self.register_buffer("mlp_norm_w", mlp_norm_weight.detach().clone())
        else:
            self.mlp_norm_w = None

        self.mlp: _SwiGLUFFN | None = None
        if gate_proj is not None and up_proj is not None and down_proj is not None:
            self.mlp = _SwiGLUFFN(gate_proj, up_proj, down_proj)

    @property
    def kv_seq_len(self) -> int:
        return self.self_attn.seq_len if self.self_attn is not None else 0

    @torch.no_grad()
    def quantize_4bit_(self, group_size: int = 128) -> None:
        if isinstance(self.eh_proj, nn.Linear):
            self.eh_proj = Int4MtpLinear.from_weight(
                self.eh_proj.weight, self.eh_proj.bias, group_size=group_size
            )
        if self.self_attn is not None:
            self.self_attn.quantize_4bit_(group_size=group_size)
        if self.mlp is not None:
            self.mlp.quantize_4bit_(group_size=group_size)

    def crop(self, new_len: int) -> None:
        if self.self_attn is not None:
            self.self_attn.crop(new_len)

    def reset(self) -> None:
        if self.self_attn is not None:
            self.self_attn.reset()

    def run_decoder(self, x: torch.Tensor) -> torch.Tensor:
        if self.self_attn is not None:
            x = self.self_attn(x)
        if self.mlp is not None:
            if self.mlp_norm_w is not None:
                h = _rms_norm(x, self.mlp_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
                x = x + self.mlp.delta(h)
            else:
                x = self.mlp(x)
        return x

    def run_decoder_static_step(
        self,
        x: torch.Tensor,
        pos_buf: torch.Tensor,
        k_pos_buf: torch.Tensor,
    ) -> torch.Tensor:
        if self.self_attn is not None:
            x = self.self_attn.forward_static_step(x, pos_buf, k_pos_buf)
        if self.mlp is not None:
            if self.mlp_norm_w is not None:
                h = _rms_norm(x, self.mlp_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
                x = x + self.mlp.delta(h)
            else:
                x = self.mlp(x)
        return x


class _SwiGLUFFN(nn.Module):
    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("gate_w", gate_w.detach().clone())
        self.register_buffer("up_w", up_w.detach().clone())
        self.register_buffer("down_w", down_w.detach().clone())
        self.gate_up_q4: Int4MtpLinear | None = None
        self.gate_q4: Int4MtpLinear | None = None
        self.up_q4: Int4MtpLinear | None = None
        self.down_q4: Int4MtpLinear | None = None
        self.quantized_4bit: bool = False

    @torch.no_grad()
    def quantize_4bit_(self, group_size: int = 128) -> None:
        if self.quantized_4bit:
            return
        if self.gate_w.shape == self.up_w.shape:
            fused_w = torch.cat((self.gate_w, self.up_w), dim=0)
            self.gate_up_q4 = Int4MtpLinear.from_weight(fused_w, group_size=group_size)
        else:
            self.gate_q4 = Int4MtpLinear.from_weight(self.gate_w, group_size=group_size)
            self.up_q4 = Int4MtpLinear.from_weight(self.up_w, group_size=group_size)
        self.down_q4 = Int4MtpLinear.from_weight(self.down_w, group_size=group_size)
        empty = torch.empty((0,), dtype=self.gate_w.dtype, device=self.gate_w.device)
        self.gate_w = empty
        self.up_w = empty
        self.down_w = empty
        self.quantized_4bit = True

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized_4bit and self.down_q4 is not None:
            if self.gate_up_q4 is not None:
                inp = x.to(dtype=self.gate_up_q4.dtype)
                gate, up = self.gate_up_q4(inp).chunk(2, dim=-1)
                return self.down_q4(F.silu(gate) * up).to(x.dtype)
            if self.gate_q4 is not None and self.up_q4 is not None:
                inp = x.to(dtype=self.gate_q4.dtype)
                return self.down_q4(F.silu(self.gate_q4(inp)) * self.up_q4(inp)).to(x.dtype)
        inp = x.to(dtype=self.gate_w.dtype)
        return F.linear(F.silu(F.linear(inp, self.gate_w)) * F.linear(inp, self.up_w), self.down_w).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x)


def _find_attr(obj: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _detect_mtp_module(model: Any) -> Any:
    if model is None:
        return None
    candidates = [model]
    for sub_name in ("model", "language_model"):
        sub = getattr(model, sub_name, None)
        if sub is not None:
            candidates.append(sub)
            nested = getattr(sub, "language_model", None)
            if nested is not None:
                candidates.append(nested)
    for host in candidates:
        found = _find_attr(host, ("mtp", "mtp_layers", "nextn", "drafter"))
        if found is not None:
            return found
    return None


def _detect_final_norm(model: Any) -> nn.Module | None:
    if model is None:
        return None
    candidates = []
    for sub_name in ("model", "language_model", "transformer"):
        sub = getattr(model, sub_name, None)
        if sub is not None:
            nested = getattr(sub, "model", None)
            if nested is not None:
                candidates.append(nested)
            candidates.append(sub)
    candidates.append(model)
    for host in candidates:
        norm = _find_attr(host, ("norm", "final_layernorm", "ln_f"))
        if isinstance(norm, nn.Module):
            return norm
    return None


def _detect_embed_tokens(model: Any) -> Any:
    if model is None:
        return None
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        emb = getter()
        if emb is not None:
            return emb
    for host in (model, getattr(model, "model", None)):
        if host is None:
            continue
        emb = _find_attr(host, ("embed_tokens", "wte", "tok_embeddings"))
        if emb is not None:
            return emb
    return None


def _detect_lm_head(model: Any) -> Any:
    if model is None:
        return None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        head = getter()
        if head is not None:
            return head
    for host in (model, getattr(model, "model", None)):
        if host is None:
            continue
        head = _find_attr(host, ("lm_head", "output"))
        if head is not None:
            return head
    return None


def _first_tensor(sd: Mapping[str, torch.Tensor], keys: tuple[str, ...]) -> torch.Tensor | None:
    for key in keys:
        val = sd.get(key)
        if val is not None:
            return val
    return None


def _parse_mtp_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    max_seq_len: int = 2048,
    rms_eps: float = 1e-6,
    qwen35_norm: bool = False,
    rope_theta: float | None = None,
    partial_rotary_factor: float | None = None,
    rotary_dim: int | None = None,
) -> list[nn.Module]:
    grouped: dict[int, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in state_dict.items():
        key = raw_key
        for prefix in ("model.mtp.", "mtp.", "model.nextn.", "nextn."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        parts = key.split(".", 1)
        if len(parts) == 2 and parts[0].isdigit():
            idx = int(parts[0])
            subkey = parts[1]
        else:
            idx = 0
            subkey = key
        # Unwrap Qwen3.5 / Qwen3.8 `layers.0.*` block prefix inside an MTP module.
        if subkey.startswith("layers."):
            lparts = subkey.split(".", 2)
            if len(lparts) == 3 and lparts[1].isdigit():
                subkey = lparts[2]
        grouped.setdefault(idx, {})[subkey] = tensor

    layers: list[nn.Module] = []
    for idx in sorted(grouped):
        sd = grouped[idx]
        eh_w = _first_tensor(sd, ("eh_proj.weight", "fc.weight", "proj.weight", "hidden_proj.weight"))
        if eh_w is None:
            raise ValueError(
                f"mtp_state_dict layer {idx} is missing projection weight "
                "(expected eh_proj.weight, fc.weight, or proj.weight)"
            )
        eh_b = _first_tensor(sd, ("eh_proj.bias", "fc.bias", "proj.bias"))
        enorm_w = _first_tensor(
            sd, ("enorm.weight", "pre_fc_norm_embedding.weight", "embed_norm.weight", "enorm")
        )
        hnorm_w = _first_tensor(
            sd, ("hnorm.weight", "pre_fc_norm_hidden.weight", "hidden_norm.weight", "hnorm")
        )
        out_norm_w = _first_tensor(
            sd, ("shared_head.norm.weight", "norm.weight", "final_layernorm.weight", "norm")
        )
        gate_w = _first_tensor(sd, ("mlp.gate_proj.weight", "decoder_layer.mlp.gate_proj.weight"))
        up_w = _first_tensor(sd, ("mlp.up_proj.weight", "decoder_layer.mlp.up_proj.weight"))
        down_w = _first_tensor(sd, ("mlp.down_proj.weight", "decoder_layer.mlp.down_proj.weight"))

        q_w = _first_tensor(
            sd,
            (
                "self_attn.q_proj.weight",
                "attn.q_proj.weight",
                "attention.q_proj.weight",
                "decoder_layer.self_attn.q_proj.weight",
                "q_proj.weight",
            ),
        )
        k_w = _first_tensor(
            sd,
            (
                "self_attn.k_proj.weight",
                "attn.k_proj.weight",
                "attention.k_proj.weight",
                "decoder_layer.self_attn.k_proj.weight",
                "k_proj.weight",
            ),
        )
        v_w = _first_tensor(
            sd,
            (
                "self_attn.v_proj.weight",
                "attn.v_proj.weight",
                "attention.v_proj.weight",
                "decoder_layer.self_attn.v_proj.weight",
                "v_proj.weight",
            ),
        )
        o_w = _first_tensor(
            sd,
            (
                "self_attn.o_proj.weight",
                "attn.o_proj.weight",
                "attention.o_proj.weight",
                "decoder_layer.self_attn.o_proj.weight",
                "o_proj.weight",
            ),
        )
        q_b = _first_tensor(sd, ("self_attn.q_proj.bias", "attn.q_proj.bias", "q_proj.bias"))
        k_b = _first_tensor(sd, ("self_attn.k_proj.bias", "attn.k_proj.bias", "k_proj.bias"))
        v_b = _first_tensor(sd, ("self_attn.v_proj.bias", "attn.v_proj.bias", "v_proj.bias"))
        o_b = _first_tensor(sd, ("self_attn.o_proj.bias", "attn.o_proj.bias", "o_proj.bias"))
        q_norm_w = _first_tensor(
            sd,
            (
                "self_attn.q_norm.weight",
                "attn.q_norm.weight",
                "attention.q_norm.weight",
                "decoder_layer.self_attn.q_norm.weight",
                "q_norm.weight",
            ),
        )
        k_norm_w = _first_tensor(
            sd,
            (
                "self_attn.k_norm.weight",
                "attn.k_norm.weight",
                "attention.k_norm.weight",
                "decoder_layer.self_attn.k_norm.weight",
                "k_norm.weight",
            ),
        )
        attn_norm_w = _first_tensor(
            sd,
            (
                "input_layernorm.weight",
                "attn_norm.weight",
                "self_attn_norm.weight",
                "decoder_layer.input_layernorm.weight",
            ),
        )
        mlp_norm_w = _first_tensor(
            sd,
            (
                "post_attention_layernorm.weight",
                "mlp_norm.weight",
                "ffn_norm.weight",
                "decoder_layer.post_attention_layernorm.weight",
            ),
        )
        layers.append(
            _StateDictMTPLayer(
                enorm_weight=enorm_w,
                hnorm_weight=hnorm_w,
                eh_proj_weight=eh_w,
                eh_proj_bias=eh_b,
                out_norm_weight=out_norm_w,
                gate_proj=gate_w,
                up_proj=up_w,
                down_proj=down_w,
                q_proj=q_w,
                k_proj=k_w,
                v_proj=v_w,
                o_proj=o_w,
                q_bias=q_b,
                k_bias=k_b,
                v_bias=v_b,
                o_bias=o_b,
                attn_norm_weight=attn_norm_w,
                mlp_norm_weight=mlp_norm_w,
                q_norm_weight=q_norm_w,
                k_norm_weight=k_norm_w,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
                rope_theta=rope_theta,
                partial_rotary_factor=partial_rotary_factor,
                rotary_dim=rotary_dim,
            )
        )
    if not layers:
        raise ValueError("mtp_state_dict is empty")
    return layers


class NativeMTPDrafter:
    """Sequential causal-chain Multi-Token Prediction drafter (DeepSeek-V3, Qwen3.5/3.8, MiMo).

    Runs the verified causal-chain projection:
      concat([RMSNorm(embed(tok)), RMSNorm(prev_hidden)], dim=-1) -> eh_proj -> layer
    with embedding FIRST and previous hidden state SECOND.
    """

    def __init__(
        self,
        model: Any = None,
        *,
        mtp_module: nn.Module | Sequence[nn.Module] | None = None,
        mtp_state_dict: Mapping[str, torch.Tensor] | None = None,
        embed_tokens: nn.Module | torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None,
        lm_head: nn.Module | torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None,
        screened_lm_head: Any = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        qwen35_norm: bool = False,
        valid_vocab_size: int | None = None,
        rms_eps: float = 1e-6,
        pre_norm_hidden: bool = False,
        max_seq_len: int = 2048,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        rope_theta: float | None = None,
        partial_rotary_factor: float | None = None,
        rotary_dim: int | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        if mtp_module is None and mtp_state_dict is None:
            mtp_module = _detect_mtp_module(model)

        if mtp_state_dict is not None:
            self.mtp_layers: list[nn.Module] = _parse_mtp_state_dict(
                mtp_state_dict,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
                rope_theta=rope_theta,
                partial_rotary_factor=partial_rotary_factor,
                rotary_dim=rotary_dim,
            )
        elif mtp_module is not None:
            if isinstance(mtp_module, (nn.ModuleList, list, tuple)):
                self.mtp_layers = list(mtp_module)
            else:
                self.mtp_layers = [mtp_module]
        else:
            raise ValueError(
                "no native MTP module found on model and neither mtp_module nor mtp_state_dict was supplied"
            )

        self.embed_tokens = embed_tokens if embed_tokens is not None else _detect_embed_tokens(model)
        if self.embed_tokens is None:
            raise ValueError("could not resolve embed_tokens from model; pass embed_tokens explicitly")

        self.fr_spec_head = fr_spec_head
        self.screened_lm_head = screened_lm_head
        self.lm_head = lm_head if lm_head is not None else _detect_lm_head(model)
        if self.fr_spec_head is None and self.lm_head is None and self.screened_lm_head is None:
            raise ValueError(
                "could not resolve lm_head from model; pass lm_head, screened_lm_head, or fr_spec_head"
            )

        self.qwen35_norm = bool(qwen35_norm)
        self.valid_vocab_size = valid_vocab_size
        self.rms_eps = float(rms_eps)
        self.pre_norm_hidden = bool(pre_norm_hidden)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.quantized_4bit = False
        self.int4_lm_head: Int4MtpLinear | None = None
        self._tapped_pre_norm_hidden: torch.Tensor | None = None

        # Optional 1-step and k-step CUDA-graph capture state.
        self._step_graph: Any = None
        self._k_step_graphs: dict[int, Any] = {}
        self._cg_pool: Any = None
        self._cuda_graph_failed: bool = False
        self._cg_embed_in_graph: bool = False
        self._cg_tok_in: torch.Tensor | None = None
        self._cg_emb_in: torch.Tensor | None = None
        self._cg_hidden_in: torch.Tensor | None = None
        self._cg_pos_in: torch.Tensor | None = None
        self._cg_k_pos: torch.Tensor | None = None
        self._cg_one: torch.Tensor | None = None
        self._cg_work_tok: torch.Tensor | None = None
        self._cg_work_hidden: torch.Tensor | None = None
        self._cg_work_pos: torch.Tensor | None = None
        self._cg_draft_out: torch.Tensor | None = None
        self._cg_out_logit: torch.Tensor | None = None
        self._cg_surv_count: torch.Tensor | None = None
        self._cg_next_hidden_out: torch.Tensor | None = None
        self._cg_head_hidden_out: torch.Tensor | None = None
        self._cg_dtype: torch.dtype | None = None
        self._cg_device: torch.device | None = None

        # Infer full vocabulary size for stochastic rejection sampling.
        if self.fr_spec_head is not None:
            self.full_vocab_size = self.fr_spec_head.full_vocab_size
        elif isinstance(self.lm_head, torch.Tensor):
            self.full_vocab_size = int(self.lm_head.shape[0])
        elif self.lm_head is not None and isinstance(getattr(self.lm_head, "weight", None), torch.Tensor):
            self.full_vocab_size = int(self.lm_head.weight.shape[0])
        elif self.screened_lm_head is not None and getattr(self.screened_lm_head, "vocab_size", None) is not None:
            self.full_vocab_size = int(self.screened_lm_head.vocab_size)
        elif self.screened_lm_head is not None and isinstance(
            getattr(self.screened_lm_head, "weight", None), torch.Tensor
        ):
            self.full_vocab_size = int(self.screened_lm_head.weight.shape[0])
        else:
            self.full_vocab_size = valid_vocab_size or 0

        if (
            self.screened_lm_head is None
            and self.fr_spec_head is None
            and os.environ.get("MATE_DRAFTER_INT4", "1").strip() != "0"
        ):
            head_w = self._dense_lm_head_weight_bias()[0]
            if (
                head_w is not None
                and head_w.is_cuda
                and (head_w.numel() * head_w.element_size()) >= 64 * 1024 * 1024
            ):
                self.quantize_lm_head_4bit_(group_size=128)

    def _dense_lm_head_weight_bias(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if isinstance(self.lm_head, torch.Tensor):
            if self.lm_head.ndim == 2 and self.lm_head.is_floating_point():
                return self.lm_head, None
            return None, None
        if isinstance(self.lm_head, nn.Linear):
            w = self.lm_head.weight
            if isinstance(w, torch.Tensor) and w.ndim == 2 and w.is_floating_point():
                return w, self.lm_head.bias
        return None, None

    def _invalidate_cuda_graph(self) -> None:
        self._step_graph = None
        self._k_step_graphs.clear()
        self._cg_pool = None
        self._cuda_graph_failed = False
        self._cg_embed_in_graph = False
        self._cg_tok_in = None
        self._cg_emb_in = None
        self._cg_hidden_in = None
        self._cg_pos_in = None
        self._cg_k_pos = None
        self._cg_one = None
        self._cg_work_tok = None
        self._cg_work_hidden = None
        self._cg_work_pos = None
        self._cg_draft_out = None
        self._cg_out_logit = None
        self._cg_surv_count = None
        self._cg_next_hidden_out = None
        self._cg_head_hidden_out = None
        self._cg_dtype = None
        self._cg_device = None

    @property
    def has_kv_cache(self) -> bool:
        return any(getattr(layer, "self_attn", None) is not None for layer in getattr(self, "mtp_layers", ()))

    @property
    def kv_seq_len(self) -> int:
        for layer in getattr(self, "mtp_layers", ()):
            if hasattr(layer, "kv_seq_len"):
                return int(layer.kv_seq_len)
        return 0

    def crop(self, new_len: int) -> None:
        """Roll back internal MTP self-attention KV buffers to new_len in O(1)."""
        for layer in getattr(self, "mtp_layers", ()):
            crop_fn = getattr(layer, "crop", None)
            if callable(crop_fn):
                crop_fn(new_len)

    def reset(self) -> None:
        """Reset internal MTP self-attention KV buffers and tapped hidden state."""
        self._tapped_pre_norm_hidden = None
        self._kv_len_before_propose = 0
        self._last_proposed_k = 0
        self._last_accepted_n = 0
        self._need_post_accept_kv = False
        for layer in self.mtp_layers:
            reset_fn = getattr(layer, "reset", None)
            if callable(reset_fn):
                reset_fn()

    @torch.no_grad()
    def _append_kv_batch(self, token_ids: Sequence[int], prev_hidden: torch.Tensor) -> None:
        if not self.has_kv_cache or not token_ids:
            return
        layer0 = self.mtp_layers[0]
        layer_dev = _infer_model_device(layer0)
        h_in = prev_hidden.detach().to(device=layer_dev)
        if h_in.ndim == 2:
            h_in = h_in.unsqueeze(0)
        n = min(len(token_ids), int(h_in.shape[1]))
        if n <= 0:
            return
        h_in = h_in[:, :n, :]
        if layer_dev.type == "cuda" and n <= 16:
            host_buf = getattr(self, "_kv_sync_host", None)
            if host_buf is None:
                host_buf = torch.empty((1, 16), dtype=torch.long, pin_memory=True)
                self._kv_sync_host = host_buf
            dev_buf = getattr(self, "_kv_sync_dev", None)
            if dev_buf is None or dev_buf.device != layer_dev:
                dev_buf = torch.empty((1, 16), dtype=torch.long, device=layer_dev)
                self._kv_sync_dev = dev_buf
            for i_tok, tok_v in enumerate(token_ids[:n]):
                host_buf[0, i_tok] = int(tok_v)
            idx = dev_buf[:, :n]
            idx.copy_(host_buf[:, :n], non_blocking=True)
        else:
            idx = torch.tensor([list(token_ids[:n])], dtype=torch.long, device=layer_dev)
        emb = self._embed_ids_on_device(idx, h_in.dtype)
        enorm = _find_attr(layer0, ("enorm", "pre_fc_norm_embedding", "embed_norm", "input_embed_norm"))
        hnorm = _find_attr(layer0, ("hnorm", "pre_fc_norm_hidden", "hidden_norm", "input_hidden_norm"))
        eh_proj = _find_attr(layer0, ("eh_proj", "fc", "proj", "hidden_proj"))
        if eh_proj is None:
            return
        e_normed = self._apply_norm(emb, enorm)
        h_normed = self._apply_norm(h_in, hnorm)
        fused = torch.cat([e_normed, h_normed], dim=-1)
        w_proj = getattr(eh_proj, "weight", None)
        if isinstance(w_proj, torch.Tensor):
            fused = fused.to(dtype=w_proj.dtype)
        elif isinstance(eh_proj, Int4MtpLinear):
            fused = fused.to(dtype=eh_proj.dtype)
        proj_out = eh_proj(fused)
        if len(self.mtp_layers) == 1 and isinstance(layer0, _StateDictMTPLayer):
            if layer0.self_attn is not None:
                layer0.self_attn.append_kv_only(proj_out)
        elif isinstance(layer0, _StateDictMTPLayer):
            _ = layer0.run_decoder(proj_out)
        else:
            decoder = _find_attr(
                layer0,
                ("layers", "layer", "decoder_layer", "transformer_layer", "block", "mlp"),
            )
            _ = self._apply_decoder(proj_out, decoder)

    def on_accept(self, n_accepted: int) -> None:
        n_acc = max(0, int(n_accepted))
        prop_k = int(getattr(self, "_last_proposed_k", 0))
        kv_base = int(getattr(self, "_kv_len_before_propose", 0))
        self._last_accepted_n = n_acc
        if self.has_kv_cache and prop_k > 0:
            self.crop(kv_base + min(prop_k, 1 + n_acc))
            self._need_post_accept_kv = n_acc > 0
        else:
            self._need_post_accept_kv = False
        self._last_proposed_k = 0

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        *,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
    ) -> None:
        del target_features
        if not self.has_kv_cache or hidden is None or not token_ids:
            self._need_post_accept_kv = False
            return
        if hidden.ndim == 1:
            h3 = hidden.view(1, 1, -1)
        elif hidden.ndim == 2:
            h3 = hidden.unsqueeze(0)
        else:
            h3 = hidden
        h_len = int(h3.shape[1])
        ids = [int(t) for t in token_ids]
        if getattr(self, "_need_post_accept_kv", False):
            self._need_post_accept_kv = False
            n_acc = int(getattr(self, "_last_accepted_n", 0))
            kv_base = int(getattr(self, "_kv_len_before_propose", 0))
            if n_acc > 0 and h_len >= n_acc + 1 and len(ids) >= n_acc:
                self.crop(kv_base + 1)
                self._append_kv_batch(ids[:n_acc], h3[:, :n_acc, :])

    @torch.no_grad()
    def quantize_backbone_4bit_(self, group_size: int = 128) -> NativeMTPDrafter:
        """Quantize MTP backbone projections (fc, q/k/v/o, gate/up/down) to Group-32/64/128 INT4."""
        self._invalidate_cuda_graph()
        for layer in self.mtp_layers:
            if isinstance(layer, _StateDictMTPLayer):
                layer.quantize_4bit_(group_size=group_size)
                continue
            for attr in ("eh_proj", "fc", "proj", "hidden_proj"):
                sub = getattr(layer, attr, None)
                if isinstance(sub, nn.Linear):
                    setattr(
                        layer,
                        attr,
                        Int4MtpLinear.from_weight(sub.weight, sub.bias, group_size=group_size),
                    )
            for container_attr, proj_names in (
                ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
            ):
                container = getattr(layer, container_attr, None)
                if container is None:
                    continue
                for pname in proj_names:
                    sub = getattr(container, pname, None)
                    if isinstance(sub, nn.Linear):
                        setattr(
                            container,
                            pname,
                            Int4MtpLinear.from_weight(sub.weight, sub.bias, group_size=group_size),
                        )
        self.quantized_4bit = True
        return self

    @torch.no_grad()
    def quantize_lm_head_4bit_(self, group_size: int = 128) -> NativeMTPDrafter:
        """Build a Group-32/64/128 INT4 draft LM-head with fused argmax epilogue."""
        self._invalidate_cuda_graph()
        if isinstance(self.lm_head, Int4MtpLinear):
            self.int4_lm_head = self.lm_head
            return self
        head_w, head_b = self._dense_lm_head_weight_bias()
        if head_w is not None:
            self.int4_lm_head = Int4MtpLinear.from_weight(
                head_w, head_b, group_size=group_size
            )
        return self

    @contextmanager
    def tap_pre_norm_hidden(self, model: Any) -> Iterator[None]:
        """Capture pre-final-norm hidden states from model.norm when pre_norm_hidden=True."""
        self._tapped_pre_norm_hidden = None
        if not self.pre_norm_hidden or model is None:
            yield
            return
        final_norm = _detect_final_norm(model)
        if final_norm is None:
            yield
            return

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if args and isinstance(args[0], torch.Tensor):
                self._tapped_pre_norm_hidden = args[0].detach()

        handle = final_norm.register_forward_pre_hook(_pre_hook)
        try:
            yield
        finally:
            handle.remove()

    def extract_hidden(self, output: Any) -> torch.Tensor | None:
        """Extract target hidden states, preferring pre-final-norm tensors when enabled."""
        if self.pre_norm_hidden:
            if self._tapped_pre_norm_hidden is not None:
                return self._tapped_pre_norm_hidden
            pre_h = getattr(output, "pre_norm_hidden_state", None)
            if isinstance(pre_h, torch.Tensor):
                return pre_h
            h_states = getattr(output, "hidden_states", None)
            if h_states and len(h_states) >= 2:
                return h_states[-2]
        return _extract_last_hidden(output)

    @staticmethod
    def detect(model: Any) -> bool:
        """Return True if a preserved MTP module is attached to model."""
        return _detect_mtp_module(model) is not None

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        screened_lm_head: Any = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        qwen35_norm: bool | None = None,
        valid_vocab_size: int | None = None,
        rms_eps: float | None = None,
        pre_norm_hidden: bool = False,
        max_seq_len: int = 2048,
        use_cuda_graph: bool = True,
    ) -> NativeMTPDrafter | None:
        if not cls.detect(model):
            return None
        cfg = getattr(model, "config", None)
        fields = _extract_mtp_config_fields(cfg)
        if qwen35_norm is None:
            qwen35_norm = bool(fields.get("qwen35_norm", False))
        eps = rms_eps if rms_eps is not None else float(fields.get("rms_eps", 1e-6))
        return cls(
            model=model,
            screened_lm_head=screened_lm_head,
            fr_spec_head=fr_spec_head,
            qwen35_norm=bool(qwen35_norm),
            valid_vocab_size=valid_vocab_size,
            rms_eps=eps,
            pre_norm_hidden=pre_norm_hidden,
            max_seq_len=max_seq_len,
            use_cuda_graph=use_cuda_graph,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        config: Any = None,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        embed_tokens: nn.Module | torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None,
        lm_head: nn.Module | torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None,
        screened_lm_head: Any = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        quantize_4bit: bool = False,
        max_seq_len: int = 2048,
        use_cuda_graph: bool = True,
        valid_vocab_size: int | None = None,
        pre_norm_hidden: bool = False,
    ) -> NativeMTPDrafter:
        """Load a standalone native MTP safetensors file (e.g. Qwen3.8-27B mtp_drafter.safetensors)."""
        from safetensors.torch import load_file as st_load_file

        p = Path(path)
        cfg_json_path: Path | None = None
        if p.is_dir():
            cand_drafter = p / "mtp_drafter.safetensors"
            cand_mtp = p / "mtp.safetensors"
            weights_path = cand_drafter if cand_drafter.is_file() else cand_mtp
            cand_cfg = p / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg
        else:
            weights_path = p
            cand_cfg = p.parent / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg

        if not weights_path.is_file():
            raise FileNotFoundError(f"MTP safetensors file not found at {weights_path}")

        eff_config = config
        if eff_config is None and cfg_json_path is not None:
            try:
                eff_config = json.loads(cfg_json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                eff_config = None

        fields = _extract_mtp_config_fields(eff_config)
        eff_device = torch.device(device)
        stage_dev = torch.device("cpu") if quantize_4bit else eff_device
        raw_sd = st_load_file(str(weights_path), device="cpu")
        cast_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if v.is_floating_point():
                cast_sd[k] = v.to(device=stage_dev, dtype=dtype)
            else:
                cast_sd[k] = v.to(device=stage_dev)
        del raw_sd

        eff_valid_vocab = (
            valid_vocab_size if valid_vocab_size is not None else fields.get("vocab_size")
        )
        drafter = cls(
            mtp_state_dict=cast_sd,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            screened_lm_head=screened_lm_head,
            fr_spec_head=fr_spec_head,
            qwen35_norm=bool(fields.get("qwen35_norm", False)),
            valid_vocab_size=eff_valid_vocab,
            rms_eps=float(fields.get("rms_eps", 1e-6)),
            pre_norm_hidden=pre_norm_hidden,
            max_seq_len=max_seq_len,
            num_heads=fields.get("num_heads"),
            num_kv_heads=fields.get("num_kv_heads"),
            head_dim=fields.get("head_dim"),
            rope_theta=fields.get("rope_theta"),
            partial_rotary_factor=fields.get("partial_rotary_factor"),
            rotary_dim=fields.get("rotary_dim"),
            use_cuda_graph=use_cuda_graph,
        )
        del cast_sd
        if quantize_4bit:
            drafter.quantize_backbone_4bit_()
            if eff_device.type != "cpu":
                for layer in drafter.mtp_layers:
                    layer.to(device=eff_device)
            if drafter.screened_lm_head is None and drafter.fr_spec_head is None and drafter.int4_lm_head is None:
                drafter.quantize_lm_head_4bit_()
        return drafter

    def _embed_ids(self, token_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        if isinstance(self.embed_tokens, torch.Tensor):
            w = self.embed_tokens
            idx = token_ids.to(device=w.device, dtype=torch.long)
            return F.embedding(idx, w).to(device=device)
        if isinstance(self.embed_tokens, nn.Module):
            emb_dev = _infer_model_device(self.embed_tokens)
            idx = token_ids.to(device=emb_dev, dtype=torch.long)
            return self.embed_tokens(idx).to(device=device)
        idx = token_ids.to(device=device, dtype=torch.long)
        return self.embed_tokens(idx).to(device=device)

    def _embed(self, token_id: int, device: torch.device) -> torch.Tensor:
        idx = torch.tensor([[int(token_id)]], dtype=torch.long)
        return self._embed_ids(idx, device=device)

    def _apply_norm(self, x: torch.Tensor, norm_obj: Any) -> torch.Tensor:
        if norm_obj is None:
            return _rms_norm(x, None, eps=self.rms_eps, qwen35_norm=False)
        if isinstance(norm_obj, torch.Tensor):
            return _rms_norm(x, norm_obj, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
        weight = getattr(norm_obj, "weight", None)
        if isinstance(weight, torch.Tensor):
            eps = float(getattr(norm_obj, "eps", getattr(norm_obj, "variance_epsilon", self.rms_eps)))
            return _rms_norm(x, weight, eps=eps, qwen35_norm=self.qwen35_norm)
        if callable(norm_obj):
            return norm_obj(x)
        return x

    def _apply_decoder(self, h: torch.Tensor, decoder_obj: Any) -> torch.Tensor:
        if decoder_obj is None:
            return h
        if isinstance(decoder_obj, (nn.ModuleList, list, tuple)):
            for sub in decoder_obj:
                out = sub(h)
                h = out[0] if isinstance(out, tuple) else out
            return h
        out = decoder_obj(h)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def sync_prefill_kv(
        self,
        token_ids: torch.Tensor | Sequence[int],
        hidden_states: torch.Tensor,
    ) -> None:
        """Reset and populate internal MTP self-attention KV cache from prefill tokens & hiddens."""
        self.reset()
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().to(dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            if not token_ids:
                return
            ids = torch.tensor([int(t) for t in token_ids], dtype=torch.long).unsqueeze(0)
        if ids.numel() == 0:
            return

        h = hidden_states.detach()
        if h.ndim == 2:
            h = h.unsqueeze(0)
        seq_len = min(int(ids.shape[1]), int(h.shape[1]))
        if seq_len <= 0:
            return
        ids = ids[:, :seq_len]
        h = h[:, :seq_len, :]

        for layer in self.mtp_layers:
            layer_dev = _infer_model_device(layer)
            h_in = h.to(device=layer_dev)
            emb = self._embed_ids(ids, device=layer_dev).to(dtype=h_in.dtype)
            enorm = _find_attr(layer, ("enorm", "pre_fc_norm_embedding", "embed_norm", "input_embed_norm"))
            hnorm = _find_attr(layer, ("hnorm", "pre_fc_norm_hidden", "hidden_norm", "input_hidden_norm"))
            eh_proj = _find_attr(layer, ("eh_proj", "fc", "proj", "hidden_proj"))
            if eh_proj is not None:
                e_normed = self._apply_norm(emb, enorm)
                h_normed = self._apply_norm(h_in, hnorm)
                fused = torch.cat([e_normed, h_normed], dim=-1)
                w_proj = getattr(eh_proj, "weight", None)
                if isinstance(w_proj, torch.Tensor):
                    fused = fused.to(dtype=w_proj.dtype)
                elif isinstance(eh_proj, Int4MtpLinear):
                    fused = fused.to(dtype=eh_proj.dtype)
                proj_out = eh_proj(fused)
                if isinstance(layer, _StateDictMTPLayer):
                    layer.run_decoder(proj_out)
                else:
                    decoder = _find_attr(
                        layer,
                        ("layers", "layer", "decoder_layer", "transformer_layer", "block", "mlp"),
                    )
                    self._apply_decoder(proj_out, decoder)

    def _embed_is_on_device(self, device: torch.device) -> bool:
        if isinstance(self.embed_tokens, torch.Tensor):
            return self.embed_tokens.device == device
        if isinstance(self.embed_tokens, nn.Module):
            return _infer_model_device(self.embed_tokens) == device
        return False

    def _embed_ids_on_device(self, token_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        if isinstance(self.embed_tokens, torch.Tensor):
            out = F.embedding(token_ids, self.embed_tokens)
        else:
            out = self.embed_tokens(token_ids)
        return out if out.dtype == target_dtype else out.to(dtype=target_dtype)

    def _can_use_screened_lm_head(self) -> bool:
        if self.fr_spec_head is not None or self.screened_lm_head is None:
            return False
        if not callable(getattr(self.screened_lm_head, "forward_argmax", None)):
            return False
        if self.valid_vocab_size is not None and self.valid_vocab_size > 0:
            sv = getattr(self.screened_lm_head, "vocab_size", None)
            if sv is None:
                w = getattr(self.screened_lm_head, "weight", None)
                if isinstance(w, torch.Tensor) and w.ndim >= 1:
                    sv = int(w.shape[0])
            if sv is not None and int(sv) > int(self.valid_vocab_size):
                return False
        return True

    def _screened_argmax_into(
        self,
        head_hidden_2d: torch.Tensor,
        out_tok_1d: torch.Tensor,
    ) -> torch.Tensor:
        assert self.screened_lm_head is not None
        argmax_fn = self.screened_lm_head.forward_argmax
        h_in = head_hidden_2d
        if isinstance(self.screened_lm_head, nn.Module):
            head_dev = _infer_model_device(self.screened_lm_head)
            if h_in.device != head_dev:
                h_in = h_in.to(device=head_dev)
        use_out = h_in.device == out_tok_1d.device
        try:
            if (
                use_out
                and self._cg_out_logit is not None
                and self._cg_surv_count is not None
                and self._cg_out_logit.device == out_tok_1d.device
            ):
                res = argmax_fn(
                    h_in,
                    out_tok=out_tok_1d,
                    out_logit=self._cg_out_logit,
                    survivor_count_out=self._cg_surv_count,
                )
            elif use_out:
                res = argmax_fn(h_in, out_tok=out_tok_1d)
            else:
                res = argmax_fn(h_in)
        except TypeError:
            res = argmax_fn(h_in)
        tok = res[0] if isinstance(res, tuple) else res
        if not isinstance(tok, torch.Tensor):
            out_tok_1d.fill_(int(tok))
            return out_tok_1d
        tok_1d = tok.reshape(1)
        if tok_1d.data_ptr() != out_tok_1d.data_ptr() or tok_1d.device != out_tok_1d.device:
            out_tok_1d.copy_(tok_1d.to(device=out_tok_1d.device, dtype=out_tok_1d.dtype))
        return out_tok_1d

    def _screened_argmax_token(self, vec_h: torch.Tensor) -> int:
        assert self.screened_lm_head is not None
        h_2d = vec_h.reshape(1, -1)
        if isinstance(self.screened_lm_head, nn.Module):
            head_dev = _infer_model_device(self.screened_lm_head)
            if h_2d.device != head_dev:
                h_2d = h_2d.to(device=head_dev)
        res = self.screened_lm_head.forward_argmax(h_2d)
        tok = res[0] if isinstance(res, tuple) else res
        if isinstance(tok, torch.Tensor):
            return int(tok.reshape(-1)[0].item())
        return int(tok)

    def _run_layer_static_step(
        self,
        layer: _StateDictMTPLayer,
        emb: torch.Tensor,
        h_in: torch.Tensor,
        pos_buf: torch.Tensor,
        k_pos_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_normed = self._apply_norm(emb, layer.enorm)
        h_normed = self._apply_norm(h_in, layer.hnorm)
        fused = torch.cat([e_normed, h_normed], dim=-1)
        eh_proj = layer.eh_proj
        w_proj = getattr(eh_proj, "weight", None)
        if isinstance(w_proj, torch.Tensor):
            fused = fused.to(dtype=w_proj.dtype)
        elif isinstance(eh_proj, Int4MtpLinear):
            fused = fused.to(dtype=eh_proj.dtype)
        proj_out = eh_proj(fused)
        next_hidden = layer.run_decoder_static_step(proj_out, pos_buf, k_pos_buf)
        head_hidden = self._apply_norm(next_hidden, layer.norm) if layer.norm is not None else next_hidden
        return next_hidden, head_hidden

    def _run_layer_static_step_tok(
        self,
        layer: _StateDictMTPLayer,
        tok_buf: torch.Tensor,
        h_in: torch.Tensor,
        pos_buf: torch.Tensor,
        k_pos_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self._embed_ids_on_device(tok_buf, h_in.dtype)
        return self._run_layer_static_step(layer, emb, h_in, pos_buf, k_pos_buf)

    def _int4_argmax_into(
        self,
        head_hidden_2d: torch.Tensor,
        out_tok_1d: torch.Tensor,
    ) -> torch.Tensor:
        assert self.int4_lm_head is not None
        h_in = head_hidden_2d
        head_dev = self.int4_lm_head.qweight.device
        if h_in.device != head_dev:
            h_in = h_in.to(device=head_dev)
        if h_in.device == out_tok_1d.device:
            self.int4_lm_head.forward_argmax(
                h_in,
                valid_vocab_size=self.valid_vocab_size,
                out_tok=out_tok_1d,
            )
            return out_tok_1d
        tok = self.int4_lm_head.forward_argmax(h_in, valid_vocab_size=self.valid_vocab_size)
        out_tok_1d.copy_(tok.reshape(1).to(device=out_tok_1d.device, dtype=out_tok_1d.dtype))
        return out_tok_1d

    def _run_greedy_step_head_into(
        self,
        head_h_2d: torch.Tensor,
        tok_1d: torch.Tensor,
        *,
        use_screened: bool,
    ) -> None:
        if use_screened:
            self._screened_argmax_into(head_h_2d, tok_1d)
            return
        if self.int4_lm_head is not None:
            self._int4_argmax_into(head_h_2d, tok_1d)
            return
        logits = self._project_full_logits(head_h_2d)
        logits_f32 = logits.reshape(1, -1).to(torch.float32)
        if logits_f32.device == tok_1d.device:
            torch.argmax(logits_f32, dim=-1, out=tok_1d)
        else:
            tok_1d.copy_(torch.argmax(logits_f32, dim=-1))

    def _head_is_on_device(self, device: torch.device, *, use_screened: bool) -> bool:
        if use_screened:
            if isinstance(self.screened_lm_head, nn.Module):
                return _infer_model_device(self.screened_lm_head) == device
            w = getattr(self.screened_lm_head, "weight", None)
            return isinstance(w, torch.Tensor) and w.device == device
        if self.int4_lm_head is not None:
            return self.int4_lm_head.qweight.device == device
        head = self.lm_head if self.lm_head is not None else self.screened_lm_head
        if isinstance(head, torch.Tensor):
            return head.device == device
        if isinstance(head, nn.Module):
            return _infer_model_device(head) == device
        return False

    def _capture_step_graph(
        self,
        tok_sample: int,
        h_sample: torch.Tensor,
        emb_sample: torch.Tensor | None = None,
    ) -> bool:
        """Capture a 1-step CUDA graph for single-layer _StateDictMTPLayer decode."""
        if not self.use_cuda_graph or self._cuda_graph_failed:
            return False
        if len(self.mtp_layers) != 1:
            return False
        layer = self.mtp_layers[0]
        if not isinstance(layer, _StateDictMTPLayer):
            return False
        device = h_sample.device
        if device.type != "cuda" or not torch.cuda.is_available():
            return False

        try:
            attn = layer.self_attn
            kv_backup: tuple[int, torch.Tensor, torch.Tensor] | None = None
            max_seq = attn.max_seq_len if attn is not None else 1
            if attn is not None:
                kv_dtype = attn._compute_dtype(h_sample.dtype)
                if (
                    attn.kv_ring._k_buf is None
                    or attn.kv_ring._k_buf.device != device
                    or attn.kv_ring._k_buf.dtype != kv_dtype
                    or attn.kv_ring._k_buf.shape != (1, attn.num_kv_heads, max_seq, attn.head_dim)
                ):
                    attn.kv_ring._k_buf = torch.zeros(
                        (1, attn.num_kv_heads, max_seq, attn.head_dim),
                        device=device,
                        dtype=kv_dtype,
                    )
                    attn.kv_ring._v_buf = torch.zeros(
                        (1, attn.num_kv_heads, max_seq, attn.head_dim),
                        device=device,
                        dtype=kv_dtype,
                    )
                    attn.kv_ring._total_len = 0
                    attn.kv_ring._start_pos = 0
                scratch_slot = attn.kv_ring.seq_len % max_seq
                assert attn.kv_ring._k_buf is not None and attn.kv_ring._v_buf is not None
                kv_backup = (
                    scratch_slot,
                    attn.kv_ring._k_buf[:, :, scratch_slot : scratch_slot + 1, :].clone(),
                    attn.kv_ring._v_buf[:, :, scratch_slot : scratch_slot + 1, :].clone(),
                )

            tok_buf = torch.full((1, 1), int(tok_sample), dtype=torch.long, device=device)
            embed_in_graph = self._embed_is_on_device(device)
            if (
                not embed_in_graph
                and callable(self.embed_tokens)
                and not isinstance(self.embed_tokens, (torch.Tensor, nn.Module))
            ):
                try:
                    probe = self.embed_tokens(tok_buf)
                    if isinstance(probe, torch.Tensor) and probe.device == device:
                        embed_in_graph = True
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    embed_in_graph = False

            h_buf = torch.empty_like(h_sample)
            h_buf.copy_(h_sample)
            pos_val = attn.kv_ring.seq_len if attn is not None else 0
            pos_buf = torch.tensor([pos_val], dtype=torch.long, device=device)
            k_pos_buf = torch.arange(max_seq, dtype=torch.long, device=device)
            one_buf = torch.ones((1,), dtype=torch.long, device=device)
            draft_out_buf = torch.empty((16,), dtype=torch.long, device=device)
            out_logit_buf = torch.empty((1,), dtype=torch.float32, device=device)
            surv_count_buf = torch.empty((1,), dtype=torch.int32, device=device)

            emb_buf: torch.Tensor | None = None
            if not embed_in_graph:
                if emb_sample is None:
                    emb_sample = self._embed(tok_sample, device=device).to(dtype=h_sample.dtype)
                emb_buf = torch.empty_like(emb_sample)
                emb_buf.copy_(emb_sample)

            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()

            # Warmup on side stream before CUDA graph capture.
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    if embed_in_graph:
                        self._run_layer_static_step_tok(layer, tok_buf, h_buf, pos_buf, k_pos_buf)
                    else:
                        assert emb_buf is not None
                        self._run_layer_static_step(layer, emb_buf, h_buf, pos_buf, k_pos_buf)
            torch.cuda.current_stream(device=device).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._cg_pool):
                if embed_in_graph:
                    nh_out, hh_out = self._run_layer_static_step_tok(layer, tok_buf, h_buf, pos_buf, k_pos_buf)
                else:
                    assert emb_buf is not None
                    nh_out, hh_out = self._run_layer_static_step(layer, emb_buf, h_buf, pos_buf, k_pos_buf)

            # Restore KV slot touched during warmup/capture so live state is untouched.
            if attn is not None and kv_backup is not None:
                slot, k_saved, v_saved = kv_backup
                assert attn.kv_ring._k_buf is not None and attn.kv_ring._v_buf is not None
                attn.kv_ring._k_buf[:, :, slot : slot + 1, :].copy_(k_saved)
                attn.kv_ring._v_buf[:, :, slot : slot + 1, :].copy_(v_saved)

            self._step_graph = graph
            self._cg_embed_in_graph = embed_in_graph
            self._cg_tok_in = tok_buf
            self._cg_emb_in = emb_buf
            self._cg_hidden_in = h_buf
            self._cg_pos_in = pos_buf
            self._cg_k_pos = k_pos_buf
            self._cg_one = one_buf
            self._cg_draft_out = draft_out_buf
            self._cg_out_logit = out_logit_buf
            self._cg_surv_count = surv_count_buf
            self._cg_next_hidden_out = nh_out
            self._cg_head_hidden_out = hh_out
            self._cg_dtype = h_sample.dtype
            self._cg_device = device
            return True
        except (RuntimeError, TypeError, ValueError, AttributeError):
            self._invalidate_cuda_graph()
            self._cuda_graph_failed = True
            return False

    def _capture_k_step_graph(
        self,
        k: int,
        tok_sample: int,
        h_sample: torch.Tensor,
    ) -> bool:
        """Capture all k greedy MTP + LM-head steps into a single CUDA graph."""
        if k <= 0 or k > 16 or not self.use_cuda_graph or self._cuda_graph_failed:
            return False
        if len(self.mtp_layers) != 1:
            return False
        layer = self.mtp_layers[0]
        if not isinstance(layer, _StateDictMTPLayer):
            return False
        device = h_sample.device
        if device.type != "cuda" or not torch.cuda.is_available():
            return False

        if (
            self._step_graph is None
            or self._cg_dtype != h_sample.dtype
            or self._cg_device != device
        ):
            if self._step_graph is not None:
                self._invalidate_cuda_graph()
            if not self._capture_step_graph(tok_sample, h_sample):
                return False

        if (
            not self._cg_embed_in_graph
            or self._cg_tok_in is None
            or self._cg_hidden_in is None
            or self._cg_pos_in is None
            or self._cg_k_pos is None
            or self._cg_one is None
            or self._cg_draft_out is None
        ):
            return False

        use_screened = self._can_use_screened_lm_head()
        if not self._head_is_on_device(device, use_screened=use_screened):
            return False

        try:
            attn = layer.self_attn
            max_seq = attn.max_seq_len if attn is not None else 1
            pos_val = attn.kv_ring.seq_len if attn is not None else 0
            saved_slots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if attn is not None:
                assert attn.kv_ring._k_buf is not None and attn.kv_ring._v_buf is not None
                for step in range(k):
                    slot = (pos_val + step) % max_seq
                    if slot not in saved_slots:
                        saved_slots[slot] = (
                            attn.kv_ring._k_buf[:, :, slot : slot + 1, :].clone(),
                            attn.kv_ring._v_buf[:, :, slot : slot + 1, :].clone(),
                        )

            if self._cg_work_tok is None or self._cg_work_tok.device != device:
                self._cg_work_tok = torch.empty((1, 1), dtype=torch.long, device=device)
            if (
                self._cg_work_hidden is None
                or self._cg_work_hidden.device != device
                or self._cg_work_hidden.dtype != h_sample.dtype
                or self._cg_work_hidden.shape != h_sample.shape
            ):
                self._cg_work_hidden = torch.empty_like(h_sample)
            if self._cg_work_pos is None or self._cg_work_pos.device != device:
                self._cg_work_pos = torch.empty((1,), dtype=torch.long, device=device)

            tok_in = self._cg_tok_in
            h_in_buf = self._cg_hidden_in
            pos_in = self._cg_pos_in
            k_pos = self._cg_k_pos
            one = self._cg_one
            work_tok = self._cg_work_tok
            work_h = self._cg_work_hidden
            work_pos = self._cg_work_pos
            draft_out = self._cg_draft_out

            tok_in.fill_(int(tok_sample))
            h_in_buf.copy_(h_sample)
            pos_in.fill_(pos_val)

            def _run_k_chain() -> None:
                work_pos.copy_(pos_in)
                for step in range(k):
                    cur_tok = tok_in if step == 0 else work_tok
                    cur_h = h_in_buf if step == 0 else work_h
                    nh, hh = self._run_layer_static_step_tok(layer, cur_tok, cur_h, work_pos, k_pos)
                    out_slot = draft_out[step : step + 1]
                    self._run_greedy_step_head_into(hh.view(1, -1), out_slot, use_screened=use_screened)
                    if step + 1 < k:
                        work_tok.copy_(out_slot.view(1, 1))
                        work_h.copy_(nh)
                        work_pos.add_(one)

            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()

            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _run_k_chain()
            torch.cuda.current_stream(device=device).wait_stream(s)

            k_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(k_graph, pool=self._cg_pool):
                _run_k_chain()

            if attn is not None and saved_slots:
                assert attn.kv_ring._k_buf is not None and attn.kv_ring._v_buf is not None
                for slot, (k_saved, v_saved) in saved_slots.items():
                    attn.kv_ring._k_buf[:, :, slot : slot + 1, :].copy_(k_saved)
                    attn.kv_ring._v_buf[:, :, slot : slot + 1, :].copy_(v_saved)

            self._k_step_graphs[k] = k_graph
            return True
        except (RuntimeError, TypeError, ValueError, AttributeError):
            if attn is not None and saved_slots:
                assert attn.kv_ring._k_buf is not None and attn.kv_ring._v_buf is not None
                for slot, (k_saved, v_saved) in saved_slots.items():
                    attn.kv_ring._k_buf[:, :, slot : slot + 1, :].copy_(k_saved)
                    attn.kv_ring._v_buf[:, :, slot : slot + 1, :].copy_(v_saved)
            return False

    def step_hidden(
        self,
        token_id: int,
        prev_hidden: torch.Tensor,
        step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one causal-chain MTP step returning (next_hidden, head_hidden)."""
        layer = self.mtp_layers[min(step_idx, len(self.mtp_layers) - 1)]
        layer_dev = _infer_model_device(layer)
        h_in = prev_hidden.detach().to(device=layer_dev)
        if h_in.ndim == 1:
            h_in = h_in.view(1, 1, -1)
        elif h_in.ndim == 2:
            h_in = h_in[-1:].unsqueeze(0)
        elif h_in.ndim == 3 and h_in.shape[1] > 1:
            h_in = h_in[:, -1:, :]

        # Fast 1-step CUDA-graph replay for single-layer _StateDictMTPLayer on CUDA.
        if (
            self.use_cuda_graph
            and not self._cuda_graph_failed
            and layer_dev.type == "cuda"
            and len(self.mtp_layers) == 1
            and isinstance(layer, _StateDictMTPLayer)
            and h_in.shape[0] == 1
        ):
            if (
                self._step_graph is None
                or self._cg_dtype != h_in.dtype
                or self._cg_device != layer_dev
            ):
                if self._step_graph is not None:
                    self._invalidate_cuda_graph()
                self._capture_step_graph(token_id, h_in)
            if (
                self._step_graph is not None
                and self._cg_hidden_in is not None
                and self._cg_pos_in is not None
                and self._cg_next_hidden_out is not None
                and self._cg_head_hidden_out is not None
                and (
                    (self._cg_embed_in_graph and self._cg_tok_in is not None)
                    or (not self._cg_embed_in_graph and self._cg_emb_in is not None)
                )
            ):
                attn = layer.self_attn
                cur_pos = attn.kv_ring.seq_len if attn is not None else 0
                if self._cg_embed_in_graph:
                    assert self._cg_tok_in is not None
                    self._cg_tok_in.fill_(int(token_id))
                else:
                    assert self._cg_emb_in is not None
                    emb_step = self._embed(token_id, device=layer_dev).to(dtype=h_in.dtype)
                    self._cg_emb_in.copy_(emb_step)
                self._cg_hidden_in.copy_(h_in)
                self._cg_pos_in.fill_(cur_pos)
                self._step_graph.replay()
                if attn is not None:
                    attn.kv_ring._total_len += 1
                    if attn.kv_ring._total_len - attn.kv_ring._start_pos > attn.kv_ring.window_size:
                        attn.kv_ring._start_pos = attn.kv_ring._total_len - attn.kv_ring.window_size
                return self._cg_next_hidden_out.clone(), self._cg_head_hidden_out.clone()

        emb = self._embed(token_id, device=layer_dev).to(dtype=h_in.dtype)

        enorm = _find_attr(layer, ("enorm", "pre_fc_norm_embedding", "embed_norm", "input_embed_norm"))
        hnorm = _find_attr(layer, ("hnorm", "pre_fc_norm_hidden", "hidden_norm", "input_hidden_norm"))
        eh_proj = _find_attr(layer, ("eh_proj", "fc", "proj", "hidden_proj"))

        if eh_proj is not None:
            e_normed = self._apply_norm(emb, enorm)
            h_normed = self._apply_norm(h_in, hnorm)
            # Verified DeepSeek-V3 / Qwen3.5 concat order: embedding FIRST, hidden SECOND.
            fused = torch.cat([e_normed, h_normed], dim=-1)
            w_proj = getattr(eh_proj, "weight", None)
            if isinstance(w_proj, torch.Tensor):
                fused = fused.to(dtype=w_proj.dtype)
            elif isinstance(eh_proj, Int4MtpLinear):
                fused = fused.to(dtype=eh_proj.dtype)
            proj_out = eh_proj(fused)
            if isinstance(layer, _StateDictMTPLayer):
                next_hidden = layer.run_decoder(proj_out)
            else:
                decoder = _find_attr(
                    layer,
                    ("layers", "layer", "decoder_layer", "transformer_layer", "block", "mlp"),
                )
                next_hidden = self._apply_decoder(proj_out, decoder)
            shared_head = getattr(layer, "shared_head", None)
            out_norm = (
                getattr(shared_head, "norm", None)
                if shared_head is not None
                else _find_attr(layer, ("norm", "final_layernorm", "final_norm"))
            )
            head_hidden = self._apply_norm(next_hidden, out_norm) if out_norm is not None else next_hidden
            return next_hidden, head_hidden

        # Fallback for custom MTP modules implementing forward(embed, prev_hidden).
        out = layer(emb, h_in)
        next_hidden = out[0] if isinstance(out, tuple) else out
        return next_hidden, next_hidden

    def _project_full_logits(self, head_hidden: torch.Tensor) -> torch.Tensor:
        head = self.lm_head if self.lm_head is not None else self.screened_lm_head
        assert head is not None
        if isinstance(head, torch.Tensor):
            w = head.to(device=head_hidden.device)
            logits = F.linear(head_hidden.to(dtype=w.dtype), w)
        elif isinstance(head, nn.Module):
            head_dev = _infer_model_device(head)
            w = getattr(head, "weight", None)
            inp = head_hidden.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else head_hidden.dtype)
            logits = head(inp)
        else:
            logits = head(head_hidden)
        return _mask_padding_logits(logits, self.valid_vocab_size)

    def _run_greedy_graph_loop(
        self,
        layer: _StateDictMTPLayer,
        last_token_id: int,
        h_in: torch.Tensor,
        k: int,
    ) -> tuple[list[int], list[_DraftDistribution]]:
        """Execute k chained greedy steps on static buffers with a single D2H sync."""
        assert self._step_graph is not None
        assert self._cg_tok_in is not None
        assert self._cg_hidden_in is not None
        assert self._cg_pos_in is not None
        assert self._cg_one is not None
        assert self._cg_next_hidden_out is not None
        assert self._cg_head_hidden_out is not None

        device = self._cg_tok_in.device
        if (
            self._cg_draft_out is None
            or self._cg_draft_out.shape[0] < k
            or self._cg_draft_out.device != device
        ):
            self._cg_draft_out = torch.empty((max(16, k),), dtype=torch.long, device=device)

        attn = layer.self_attn
        cur_pos = attn.kv_ring.seq_len if attn is not None else 0

        # Write initial token, hidden state, and position ONCE before the k-step loop.
        self._cg_tok_in.fill_(int(last_token_id))
        self._cg_hidden_in.copy_(h_in)
        self._cg_pos_in.fill_(cur_pos)

        tok_1d = self._cg_tok_in.view(1)
        head_h_2d = self._cg_head_hidden_out.view(1, -1)
        use_screened = self._can_use_screened_lm_head()

        for step in range(k):
            self._step_graph.replay()
            self._run_greedy_step_head_into(head_h_2d, tok_1d, use_screened=use_screened)
            self._cg_draft_out[step : step + 1].copy_(tok_1d)
            if step + 1 < k:
                self._cg_hidden_in.copy_(self._cg_next_hidden_out)
                self._cg_pos_in.add_(self._cg_one)

        if attn is not None:
            attn.kv_ring._total_len += k
            if attn.kv_ring._total_len - attn.kv_ring._start_pos > attn.kv_ring.window_size:
                attn.kv_ring._start_pos = attn.kv_ring._total_len - attn.kv_ring.window_size

        # Single D2H transfer for all k drafted tokens.
        draft_tokens = [int(t) for t in self._cg_draft_out[:k].tolist()]
        draft_dists = [
            _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
            for t in draft_tokens
        ]
        return draft_tokens, draft_dists

    def _propose_greedy_gpu(
        self,
        last_token_id: int,
        last_hidden: torch.Tensor,
        k: int,
    ) -> tuple[list[int], list[_DraftDistribution]] | None:
        """Zero-sync GPU-resident greedy k-step draft loop for single-layer _StateDictMTPLayer."""
        if k <= 0 or not self.use_cuda_graph or self._cuda_graph_failed:
            return None
        if self.fr_spec_head is not None or len(self.mtp_layers) != 1:
            return None
        layer = self.mtp_layers[0]
        if not isinstance(layer, _StateDictMTPLayer):
            return None
        layer_dev = _infer_model_device(layer)
        if layer_dev.type != "cuda":
            return None

        h_in = last_hidden.detach().to(device=layer_dev)
        if h_in.ndim == 1:
            h_in = h_in.view(1, 1, -1)
        elif h_in.ndim == 2:
            h_in = h_in[-1:].unsqueeze(0)
        elif h_in.ndim == 3 and h_in.shape[1] > 1:
            h_in = h_in[:, -1:, :]
        if h_in.shape[0] != 1:
            return None

        if (
            self._step_graph is not None
            and (self._cg_dtype != h_in.dtype or self._cg_device != layer_dev)
        ):
            self._invalidate_cuda_graph()

        # Single-graph k-step replay (1 graph replay + 1 .tolist() for all k steps).
        if 1 <= k <= 16:
            k_graph = self._k_step_graphs.get(k)
            if k_graph is None and self._capture_k_step_graph(k, int(last_token_id), h_in):
                k_graph = self._k_step_graphs.get(k)
            if (
                k_graph is not None
                and self._cg_tok_in is not None
                and self._cg_hidden_in is not None
                and self._cg_pos_in is not None
                and self._cg_draft_out is not None
            ):
                attn = layer.self_attn
                cur_pos = attn.kv_ring.seq_len if attn is not None else 0
                self._cg_tok_in.fill_(int(last_token_id))
                self._cg_hidden_in.copy_(h_in)
                self._cg_pos_in.fill_(cur_pos)
                k_graph.replay()
                if attn is not None:
                    attn.kv_ring._total_len += k
                    if attn.kv_ring._total_len - attn.kv_ring._start_pos > attn.kv_ring.window_size:
                        attn.kv_ring._start_pos = attn.kv_ring._total_len - attn.kv_ring.window_size
                draft_tokens = [int(t) for t in self._cg_draft_out[:k].tolist()]
                draft_dists = [
                    _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                    for t in draft_tokens
                ]
                return draft_tokens, draft_dists

        if self._step_graph is None:
            self._capture_step_graph(last_token_id, h_in)

        if (
            self._step_graph is None
            or not self._cg_embed_in_graph
            or self._cg_tok_in is None
            or self._cg_hidden_in is None
            or self._cg_pos_in is None
            or self._cg_one is None
            or self._cg_next_hidden_out is None
            or self._cg_head_hidden_out is None
        ):
            return None

        return self._run_greedy_graph_loop(layer, int(last_token_id), h_in, k)

    def propose_with_dists(
        self,
        last_token_id: int,
        last_hidden: torch.Tensor,
        k: int = 3,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        adaptive_gate: AdaptiveDraftGate | None = None,
    ) -> tuple[list[int], list[_DraftDistribution]]:
        """Run up to k recursive MTP steps, returning draft tokens and their sampling distributions."""
        if k <= 0:
            self._last_proposed_k = 0
            return [], []

        self._kv_len_before_propose = self.kv_seq_len
        self._need_post_accept_kv = False
        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        cur_tok = int(last_token_id)
        cur_hidden = last_hidden
        gate_active = adaptive_gate is not None and adaptive_gate.enabled

        with torch.no_grad():
            if temperature <= 0.0 and not gate_active:
                fast_out = self._propose_greedy_gpu(cur_tok, cur_hidden, k)
                if fast_out is not None:
                    self._last_proposed_k = len(fast_out[0])
                    return fast_out

            use_screened_greedy = temperature <= 0.0 and not gate_active and self._can_use_screened_lm_head()
            use_int4_greedy = (
                temperature <= 0.0
                and not gate_active
                and not use_screened_greedy
                and self.int4_lm_head is not None
            )
            for step in range(k):
                next_hidden, head_hidden = self.step_hidden(cur_tok, cur_hidden, step_idx=step)
                vec_h = head_hidden[0, -1, :]
                top1_prob = 1.0

                if self.fr_spec_head is not None:
                    sub_logits, top_ids = self.fr_spec_head.draft_logits(vec_h)
                    if temperature <= 0.0:
                        sub_f32 = sub_logits.to(torch.float32)
                        sub_idx = int(torch.argmax(sub_f32).item())
                        next_tok = int(top_ids[sub_idx].item())
                        if gate_active:
                            top1_prob = float(torch.softmax(sub_f32, dim=-1).max().item())
                        dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                    else:
                        sub_probs = _logits_to_probs(sub_logits, temperature, top_p)
                        sub_idx = _sample_from_probs(sub_probs, rng=rng)
                        next_tok = int(top_ids[sub_idx].item())
                        if gate_active:
                            top1_prob = float(sub_probs.max().item())
                        q_prob = float(self.fr_spec_head.shortlist_prob(sub_probs, next_tok))
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=q_prob,
                            sub_probs=sub_probs,
                            top_token_ids=top_ids,
                            fr_spec_head=self.fr_spec_head,
                        )
                elif use_screened_greedy:
                    next_tok = self._screened_argmax_token(vec_h)
                    dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                elif use_int4_greedy and self.int4_lm_head is not None:
                    tok_t = self.int4_lm_head.forward_argmax(
                        vec_h.reshape(1, -1),
                        valid_vocab_size=self.valid_vocab_size,
                    )
                    next_tok = int(tok_t.reshape(-1)[0].item())
                    dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                else:
                    logits = self._project_full_logits(vec_h)
                    if temperature <= 0.0:
                        logits_f32 = logits.to(torch.float32)
                        next_tok = int(torch.argmax(logits_f32).item())
                        if gate_active:
                            top1_prob = float(torch.softmax(logits_f32, dim=-1).max().item())
                        dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                    else:
                        probs = _logits_to_probs(logits, temperature, top_p)
                        next_tok = _sample_from_probs(probs, rng=rng)
                        if gate_active:
                            top1_prob = float(probs.max().item())
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=float(probs[next_tok].item()),
                            full_probs=probs,
                        )

                draft_tokens.append(next_tok)
                draft_dists.append(dist)
                if gate_active and adaptive_gate is not None and adaptive_gate.should_stop(top1_prob, len(draft_tokens)):
                    break
                cur_tok = next_tok
                cur_hidden = next_hidden

        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists

    def propose(
        self,
        last_token_id: int,
        last_hidden: torch.Tensor,
        k: int = 3,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> list[int]:
        """Run k recursive MTP steps and return proposed token IDs."""
        tokens, _ = self.propose_with_dists(
            last_token_id=last_token_id,
            last_hidden=last_hidden,
            k=k,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
        return tokens


def verify_greedy_vectorized(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless CUDA-graph-safe greedy speculative verification.

    Uses pure tensor ops with zero host-device syncs (no .item() calls).
    Supports unbatched ([k + 1, V], [k]) and batched ([B, k + 1, V], [B, k]) inputs.

    Returns (n_accepted, bonus_tok, target_toks).
    """
    unbatched = target_logits.ndim == 2
    logits = target_logits.unsqueeze(0) if unbatched else target_logits
    drafts = draft_ids.unsqueeze(0) if unbatched else draft_ids
    if logits.ndim != 3:
        raise ValueError(f"target_logits must be 2D or 3D, got shape {tuple(target_logits.shape)}")
    if drafts.ndim != 2:
        raise ValueError(f"draft_ids must be 1D or 2D, got shape {tuple(draft_ids.shape)}")

    b, m, _ = logits.shape
    k = int(drafts.shape[1])
    if m < k + 1:
        raise ValueError(f"target_logits length ({m}) must be >= len(draft_ids) + 1 ({k + 1})")

    target_toks = torch.argmax(logits, dim=-1)
    drafts_dev = drafts.to(device=target_toks.device, dtype=target_toks.dtype)

    if k == 0:
        n_accepted = torch.zeros((b,), dtype=torch.long, device=target_toks.device)
        bonus_tok = target_toks[:, 0]
    else:
        matches = target_toks[:, :k] == drafts_dev
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(0) if unbatched and valid_mask.ndim == 1 else valid_mask
            matches = matches & vm.to(device=matches.device, dtype=torch.bool)
        prefix_ok = torch.cumsum((~matches).to(torch.int64), dim=-1) == 0
        n_accepted = prefix_ok.to(torch.int64).sum(dim=-1)
        bonus_tok = target_toks.gather(dim=-1, index=n_accepted.unsqueeze(-1)).squeeze(-1)

    if unbatched:
        return n_accepted.squeeze(0), bonus_tok.squeeze(0), target_toks.squeeze(0)
    return n_accepted, bonus_tok, target_toks


def verify_rejection_vectorized(
    target_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    rand_u: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    *,
    sample_u: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless vectorized Leviathan/Chen rejection sampling with zero Python loop over k.

    Uses exact residual distribution clamp(p - q, min=0) on rejection and target_probs[n_accepted]
    on full acceptance (or padded valid_mask boundary). Supports unbatched ([k + 1, V], [k], [k, V])
    and batched ([B, k + 1, V], [B, k], [B, k, V]) inputs.

    Returns (n_accepted, bonus_or_resampled_tok).
    """
    unbatched = target_probs.ndim == 2
    p = (target_probs.unsqueeze(0) if unbatched else target_probs).to(dtype=torch.float32)
    q = (draft_probs.unsqueeze(0) if unbatched else draft_probs).to(dtype=torch.float32)
    d = (draft_ids.unsqueeze(0) if unbatched else draft_ids).to(device=p.device, dtype=torch.long)

    if p.ndim != 3:
        raise ValueError(f"target_probs must be 2D or 3D, got shape {tuple(target_probs.shape)}")
    if d.ndim != 2:
        raise ValueError(f"draft_ids must be 1D or 2D, got shape {tuple(draft_ids.shape)}")
    if q.ndim != 3:
        raise ValueError(f"draft_probs must be 2D or 3D, got shape {tuple(draft_probs.shape)}")

    b, m, vocab = p.shape
    k = int(d.shape[1])
    if m < k + 1:
        raise ValueError(f"target_probs length ({m}) must be >= len(draft_ids) + 1 ({k + 1})")
    if int(q.shape[1]) != k or int(q.shape[2]) != vocab:
        raise ValueError(
            f"draft_probs shape {tuple(q.shape)} must match (B={b}, k={k}, V={vocab})"
        )

    def _draw_from_dist(dist: torch.Tensor) -> torch.Tensor:
        if sample_u is not None:
            su = sample_u.to(device=dist.device, dtype=torch.float32)
            if su.ndim == 0:
                su = su.view(1).expand(b)
            cdf = torch.cumsum(dist, dim=-1)
            cdf[..., -1] = 1.0
            return torch.searchsorted(cdf, su.unsqueeze(-1), right=False).squeeze(-1).clamp(0, vocab - 1)
        if rng is not None and dist.device.type != "cpu":
            return torch.multinomial(dist.cpu(), 1, generator=rng).squeeze(-1).to(device=dist.device)
        return torch.multinomial(dist, 1, generator=rng).squeeze(-1)

    if k == 0:
        n_accepted = torch.zeros((b,), dtype=torch.long, device=p.device)
        p0 = p[:, 0, :]
        p0_norm = p0 / p0.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        tok = _draw_from_dist(p0_norm)
        if unbatched:
            return n_accepted.squeeze(0), tok.squeeze(0)
        return n_accepted, tok

    d_safe = d.clamp(0, vocab - 1).unsqueeze(-1)
    in_range = (d >= 0) & (d < vocab)
    zeros_bk = torch.zeros((b, k), device=p.device, dtype=torch.float32)
    p_d = torch.where(in_range, p[:, :k, :].gather(-1, d_safe).squeeze(-1), zeros_bk)
    q_d = torch.where(in_range, q.gather(-1, d_safe).squeeze(-1), zeros_bk)

    ratio = torch.where(q_d > 0.0, p_d / q_d.clamp_min(1e-30), zeros_bk)
    accept_prob = ratio.clamp(0.0, 1.0)

    if rand_u is None:
        if rng is not None and p.device.type != "cpu":
            u = torch.rand((b, k), dtype=torch.float32, generator=rng).to(device=p.device)
        else:
            u = torch.rand((b, k), device=p.device, dtype=torch.float32, generator=rng)
    else:
        u = rand_u.to(device=p.device, dtype=torch.float32)
        if unbatched and u.ndim == 1:
            u = u.unsqueeze(0)

    accepted_mask = u < accept_prob
    vm: torch.Tensor | None = None
    if valid_mask is not None:
        vm = valid_mask.unsqueeze(0) if unbatched and valid_mask.ndim == 1 else valid_mask
        vm = vm.to(device=p.device, dtype=torch.bool)
        accepted_mask = accepted_mask & vm

    prefix_ok = torch.cumsum((~accepted_mask).to(torch.int64), dim=-1) == 0
    n_accepted = prefix_ok.to(torch.int64).sum(dim=-1)

    idx_p = n_accepted.view(b, 1, 1).expand(b, 1, vocab)
    p_sel = p.gather(dim=1, index=idx_p).squeeze(1)

    clamped_idx = n_accepted.clamp(max=k - 1)
    idx_q = clamped_idx.view(b, 1, 1).expand(b, 1, vocab)
    q_sel = q.gather(dim=1, index=idx_q).squeeze(1)

    is_rej = n_accepted < k
    if vm is not None:
        slot_valid = vm.gather(dim=1, index=clamped_idx.unsqueeze(-1)).squeeze(-1)
        is_rej = is_rej & slot_valid

    residual = torch.clamp(p_sel - q_sel, min=0.0)
    res_sum = residual.sum(dim=-1, keepdim=True)
    use_residual = is_rej.unsqueeze(-1) & (res_sum > 1e-12)

    p_norm = p_sel / p_sel.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    res_norm = residual / res_sum.clamp_min(1e-12)
    sample_dist = torch.where(use_residual, res_norm, p_norm)

    tok = _draw_from_dist(sample_dist)
    if unbatched:
        return n_accepted.squeeze(0), tok.squeeze(0)
    return n_accepted, tok


class FeatureSink(nn.Module):
    """Lightweight target-feature collector for DFlash 2 with sliding-window ring and O(1) crop().

    Taps hidden states from target_layer_ids, concatenates them along the channel axis, and
    projects H_ctx = RMSNorm(W_c [H^(l_1); ...; H^(l_m)]) into a bounded sliding-window ring.
    """

    def __init__(
        self,
        hidden_size: int,
        target_layer_ids: Sequence[int] = (0, -1),
        window_size: int = 2048,
        rms_eps: float = 1e-6,
        qwen35_norm: bool = False,
    ) -> None:
        super().__init__()
        layer_ids = tuple(int(i) for i in target_layer_ids)
        if not layer_ids:
            raise ValueError("target_layer_ids must contain at least one layer index")
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        self.hidden_size = int(hidden_size)
        self.target_layer_ids = layer_ids
        self.window_size = int(window_size)
        self.rms_eps = float(rms_eps)
        self.qwen35_norm = bool(qwen35_norm)

        in_dim = len(layer_ids) * self.hidden_size
        self.proj = nn.Linear(in_dim, self.hidden_size, bias=False)
        norm_init = torch.zeros(self.hidden_size) if qwen35_norm else torch.ones(self.hidden_size)
        self.norm_weight = nn.Parameter(norm_init)

        self._ring: torch.Tensor | None = None
        self._total_len: int = 0
        self._start_pos: int = 0

    @property
    def seq_len(self) -> int:
        return self._total_len

    @property
    def valid_len(self) -> int:
        return self._total_len - self._start_pos

    def reset(self) -> None:
        """Reset sliding-window ring pointers in O(1)."""
        self._total_len = 0
        self._start_pos = 0

    def crop(self, new_len: int) -> None:
        """Roll back ring logical length to new_len in O(1)."""
        target = max(0, int(new_len))
        self._total_len = min(self._total_len, target)
        self._start_pos = min(self._start_pos, self._total_len)

    def extract_features(self, target_features: Any) -> torch.Tensor:
        """Normalize raw model output / layer hidden states into [B, M, len(target_layer_ids) * H]."""
        if hasattr(target_features, "hidden_states") and target_features.hidden_states is not None:
            target_features = target_features.hidden_states

        expected_in = len(self.target_layer_ids) * self.hidden_size
        if isinstance(target_features, torch.Tensor):
            t = target_features
            if t.ndim == 2:
                t = t.unsqueeze(0)
            if int(t.shape[-1]) == expected_in:
                return t
            if int(t.shape[-1]) == self.hidden_size:
                if len(self.target_layer_ids) == 1:
                    return t
                return t.repeat(1, 1, len(self.target_layer_ids))
            raise ValueError(
                f"target_features last dim {int(t.shape[-1])} does not match hidden_size "
                f"{self.hidden_size} or concatenated dim {expected_in}"
            )

        if isinstance(target_features, Mapping):
            tapped = [target_features[lid] for lid in self.target_layer_ids]
        elif isinstance(target_features, (tuple, list)):
            n_avail = len(target_features)
            if n_avail == 0:
                raise ValueError("target_features sequence is empty")
            tapped = []
            for lid in self.target_layer_ids:
                idx = lid if -n_avail <= lid < n_avail else (-1 if lid < 0 else n_avail - 1)
                tapped.append(target_features[idx])
        else:
            raise TypeError(f"unsupported target_features type: {type(target_features).__name__}")

        normed_taps: list[torch.Tensor] = []
        for h in tapped:
            normed_taps.append(h.unsqueeze(0) if h.ndim == 2 else h)
        return torch.cat(normed_taps, dim=-1)

    def project(self, target_features: Any) -> torch.Tensor:
        """Compute H_ctx = RMSNorm(W_c [H^(l_1); ...; H^(l_m)])."""
        cat_h = self.extract_features(target_features)
        w = self.proj.weight
        inp = cat_h.to(device=w.device, dtype=w.dtype)
        projected = self.proj(inp)
        return _rms_norm(projected, self.norm_weight, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)

    def _ensure_ring(self, h_ctx: torch.Tensor) -> None:
        b, _, d = h_ctx.shape
        if (
            self._ring is None
            or self._ring.shape[0] != b
            or self._ring.shape[2] != d
            or self._ring.device != h_ctx.device
            or self._ring.dtype != h_ctx.dtype
        ):
            self._ring = torch.empty((b, self.window_size, d), device=h_ctx.device, dtype=h_ctx.dtype)
            self._total_len = 0
            self._start_pos = 0

    def update(self, target_features: Any) -> torch.Tensor:
        """Project target features into H_ctx, append to the sliding-window ring, and return H_ctx."""
        h_ctx = self.project(target_features).detach()
        self._ensure_ring(h_ctx)
        assert self._ring is not None
        m = int(h_ctx.shape[1])
        if m == 0:
            return h_ctx

        w = self.window_size
        if m >= w:
            tail = h_ctx[:, -w:, :]
            new_start = self._total_len + m - w
            p0 = new_start % w
            if p0 == 0:
                self._ring.copy_(tail)
            else:
                first = w - p0
                self._ring[:, p0:, :].copy_(tail[:, :first, :])
                self._ring[:, :p0, :].copy_(tail[:, first:, :])
            self._total_len += m
            self._start_pos = self._total_len - w
        else:
            p = self._total_len % w
            if p + m <= w:
                self._ring[:, p : p + m, :].copy_(h_ctx)
            else:
                first = w - p
                self._ring[:, p:, :].copy_(h_ctx[:, :first, :])
                self._ring[:, : m - first, :].copy_(h_ctx[:, first:, :])
            self._total_len += m
            if self._total_len - self._start_pos > w:
                self._start_pos = self._total_len - w
        return h_ctx

    def get_context(self) -> torch.Tensor | None:
        """Return chronological valid H_ctx [B, valid_len, H] from the sliding-window ring."""
        n = self._total_len - self._start_pos
        if self._ring is None or n <= 0:
            return None
        w = self.window_size
        p0 = self._start_pos % w
        if p0 + n <= w:
            return self._ring[:, p0 : p0 + n, :]
        rem = (p0 + n) - w
        return torch.cat([self._ring[:, p0:, :], self._ring[:, :rem, :]], dim=1)

    def last_state(self) -> torch.Tensor | None:
        """Return the most recent committed H_ctx vector [B, 1, H], or None if empty."""
        if self._ring is None or self._total_len <= self._start_pos:
            return None
        idx = (self._total_len - 1) % self.window_size
        return self._ring[:, idx : idx + 1, :]


class DynamicDepthwiseConv2Tap(nn.Module):
    """Block-local causal 2-tap grouped dynamic depthwise convolution for DFlash 2.

    Computes Conv_k(x)_t = k_{t,0} * x_t + k_{t,1} * x_{t-1}, where position 0 reads the
    anchor/last verified state and (k_{t,0}, k_{t,1}) are predicted linearly per channel
    group (group_size=16 for DFlash2 checkpoints, group_size=1 for per-channel depthwise).
    """

    def __init__(self, hidden_size: int, group_size: int = 1) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.hidden_size = int(hidden_size)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size
        self.gate_proj = nn.Linear(self.hidden_size, self.num_groups * 2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
            self.gate_proj.bias[: self.num_groups].fill_(1.0)
            self.gate_proj.bias[self.num_groups :].zero_()

    def forward(
        self,
        x: torch.Tensor,
        anchor_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        unbatched = x.ndim == 2
        inp = x.unsqueeze(0) if unbatched else x
        if inp.ndim != 3:
            raise ValueError(f"DynamicDepthwiseConv2Tap expects 2D or 3D input, got {tuple(x.shape)}")

        b, t, h = inp.shape
        gates = self.gate_proj(inp.to(dtype=self.gate_proj.weight.dtype)).to(dtype=inp.dtype)
        k0, k1 = gates.chunk(2, dim=-1)

        if anchor_state is not None:
            anc = anchor_state.to(device=inp.device, dtype=inp.dtype)
            if anc.ndim == 1:
                anc = anc.view(1, 1, h).expand(b, 1, h)
            elif anc.ndim == 2:
                anc = anc.unsqueeze(1)
            elif anc.shape[1] > 1:
                anc = anc[:, -1:, :]
            prev0 = anc
        else:
            prev0 = torch.zeros((b, 1, h), device=inp.device, dtype=inp.dtype)

        if t == 1:
            x_prev = prev0
        else:
            x_prev = torch.cat([prev0, inp[:, :-1, :]], dim=1)

        if self.group_size == 1:
            out = k0 * inp + k1 * x_prev
        else:
            ng = self.num_groups
            gs = self.group_size
            inp_g = inp.view(b, t, ng, gs)
            prev_g = x_prev.view(b, t, ng, gs)
            out = (k0.unsqueeze(-1) * inp_g + k1.unsqueeze(-1) * prev_g).reshape(b, t, h)
        return out.squeeze(0) if unbatched else out


@dataclass(slots=True)
class SpeculativeTree:
    """Topological multi-branch speculative verify tree with causal ancestor masks."""

    token_ids: list[int]
    parent_indices: list[int]
    depths: list[int]
    scores: list[float]
    children: list[list[int]]
    ancestor_mask: torch.Tensor
    strict_ancestor_mask: torch.Tensor
    node_dists: list[_DraftDistribution | None] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    @property
    def num_draft_nodes(self) -> int:
        return max(0, len(self.token_ids) - 1)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    def parent_tensor(self, device: torch.device | None = None) -> torch.Tensor:
        return torch.tensor(self.parent_indices, dtype=torch.int32, device=device)

    def token_tensor(self, device: torch.device | None = None) -> torch.Tensor:
        return torch.tensor([self.token_ids], dtype=torch.long, device=device)

    def path_to_node(self, node_idx: int) -> list[int]:
        path: list[int] = []
        cur = int(node_idx)
        while cur >= 0:
            path.append(cur)
            cur = self.parent_indices[cur]
        path.reverse()
        return path

    @classmethod
    def from_chain(
        cls,
        anchor_tok: int,
        draft_tokens: Sequence[int],
        draft_dists: Sequence[_DraftDistribution | None] | None = None,
        device: torch.device | None = None,
    ) -> SpeculativeTree:
        toks = [int(anchor_tok)] + [int(t) for t in draft_tokens]
        n = len(toks)
        parents = [-1] + list(range(n - 1))
        depths = list(range(n))
        scores = [0.0] * n
        children: list[list[int]] = [[i + 1] if i + 1 < n else [] for i in range(n)]
        anc, sanc = _build_tree_ancestor_masks(parents, device=device)
        dists: list[_DraftDistribution | None] = [None]
        if draft_dists is not None:
            dists.extend(list(draft_dists))
        else:
            dists.extend([None] * (n - 1))
        return cls(
            token_ids=toks,
            parent_indices=parents,
            depths=depths,
            scores=scores,
            children=children,
            ancestor_mask=anc,
            strict_ancestor_mask=sanc,
            node_dists=dists,
        )


def _build_tree_ancestor_masks(
    parent_indices: Sequence[int],
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [N, N] inclusive and strict boolean ancestor masks for a topological tree."""
    n = len(parent_indices)
    anc = torch.zeros((n, n), dtype=torch.bool, device=device)
    sanc = torch.zeros((n, n), dtype=torch.bool, device=device)
    for i in range(n):
        anc[i, i] = True
        p = int(parent_indices[i])
        while p >= 0:
            anc[i, p] = True
            sanc[i, p] = True
            p = int(parent_indices[p])
    return anc, sanc


def build_ddtree_from_log_probs(
    step_log_probs: torch.Tensor,
    anchor_tok: int,
    *,
    candidate_vocab_ids: torch.Tensor | None = None,
    max_nodes: int = 16,
    branch_factor: int = 4,
    draft_cost: float = 0.0,
    verify_cost_fn: Callable[[int], float] | None = None,
    device: torch.device | None = None,
) -> SpeculativeTree:
    """Build an optimal prefix-closed draft tree via DDTree/CaDDTree best-first log-prob heap.

    Maximizes cumulative path probability surrogate Phi(T) = sum_{s in T} prod_{i<=d} q_i(s_i)
    using O(M log M) lazy sibling expansion (arXiv:2606.01813). Every parent precedes its
    children in topological order and all siblings under a parent carry distinct token IDs.
    """
    if step_log_probs.ndim != 2:
        raise ValueError(f"step_log_probs must be 2D [L, V], got shape {tuple(step_log_probs.shape)}")
    seq_len, vocab_dim = int(step_log_probs.shape[0]), int(step_log_probs.shape[1])
    node_cap = max(1, min(16, int(max_nodes)))
    dev = device if device is not None else step_log_probs.device

    token_ids: list[int] = [int(anchor_tok)]
    parent_indices: list[int] = [-1]
    depths: list[int] = [0]
    scores: list[float] = [0.0]
    children: list[list[int]] = [[]]
    node_dists: list[_DraftDistribution | None] = [None]

    if seq_len == 0 or vocab_dim == 0 or node_cap <= 1:
        anc, sanc = _build_tree_ancestor_masks(parent_indices, device=dev)
        return SpeculativeTree(
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            scores=scores,
            children=children,
            ancestor_mask=anc,
            strict_ancestor_mask=sanc,
            node_dists=node_dists,
        )

    bf = max(1, min(int(branch_factor), vocab_dim))
    lp = step_log_probs.detach().to(dtype=torch.float32)
    top_vals, top_local = torch.topk(lp, k=bf, dim=-1, largest=True, sorted=True)
    top_vals = top_vals.clamp_max(0.0)
    if candidate_vocab_ids is not None:
        cids = candidate_vocab_ids.detach().to(device=top_local.device, dtype=torch.long)
        if cids.ndim == 1:
            top_toks = cids[top_local]
        else:
            top_toks = cids.gather(1, top_local)
    else:
        top_toks = top_local

    top_vals_cpu = top_vals.cpu().tolist()
    top_toks_cpu = top_toks.cpu().tolist()

    frontier: list[tuple[float, int, int, int, int]] = []
    tie = 0
    heapq.heappush(frontier, (-float(top_vals_cpu[0][0]), tie, 0, 1, 0))
    tie += 1
    sibling_seen: dict[int, set[int]] = {0: set()}
    phi_surrogate = 0.0

    while frontier and len(token_ids) < node_cap:
        neg_lp, _, parent_node, depth, rank = heapq.heappop(frontier)
        cum_lp = -neg_lp
        tid = int(top_toks_cpu[depth - 1][rank])

        if rank + 1 < bf:
            sib_lp = scores[parent_node] + float(top_vals_cpu[depth - 1][rank + 1])
            heapq.heappush(frontier, (-sib_lp, tie, parent_node, depth, rank + 1))
            tie += 1

        ps = sibling_seen.setdefault(parent_node, set())
        if tid in ps:
            continue

        delta_prob = math.exp(max(-80.0, cum_lp))
        if verify_cost_fn is not None and len(token_ids) >= 2:
            cur_n = len(token_ids)
            c_cur = max(1e-9, float(draft_cost) + float(verify_cost_fn(cur_n)))
            c_nxt = max(1e-9, float(draft_cost) + float(verify_cost_fn(cur_n + 1)))
            if (1.0 + phi_surrogate + delta_prob) / c_nxt <= (1.0 + phi_surrogate) / c_cur:
                break

        ps.add(tid)
        node_idx = len(token_ids)
        token_ids.append(tid)
        parent_indices.append(parent_node)
        depths.append(depth)
        scores.append(cum_lp)
        children.append([])
        children[parent_node].append(node_idx)
        node_dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
        phi_surrogate += delta_prob

        if depth < seq_len and len(token_ids) < node_cap:
            child_lp = cum_lp + float(top_vals_cpu[depth][0])
            heapq.heappush(frontier, (-child_lp, tie, node_idx, depth + 1, 0))
            tie += 1

    anc, sanc = _build_tree_ancestor_masks(parent_indices, device=dev)
    return SpeculativeTree(
        token_ids=token_ids,
        parent_indices=parent_indices,
        depths=depths,
        scores=scores,
        children=children,
        ancestor_mask=anc,
        strict_ancestor_mask=sanc,
        node_dists=node_dists,
    )


class BilinearPathSelector(nn.Module):
    """Low-rank top-K pairwise transition scorer, DP/Markov sampler, and subtree extractor.

    Scores candidate token pairs in parallel over [L - 1, K, K]:
      S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
    Supports exact Viterbi DP, exact Markov sequential sampling over top-K candidates
    (returning exact proposal probabilities q_d for lossless T > 0 verification), and
    zero-extra-FLOP Top-K candidate subtree extraction.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        rank: int = 256,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.top_k = int(top_k)

        self.proj_a = nn.Embedding(self.vocab_size, self.rank)
        self.proj_b = nn.Embedding(self.vocab_size, self.rank)
        self.proj_h = nn.Linear(self.hidden_size, self.rank, bias=False)

        with torch.no_grad():
            scale = 0.02
            nn.init.normal_(self.proj_a.weight, mean=0.0, std=scale)
            nn.init.normal_(self.proj_b.weight, mean=0.0, std=scale)
            nn.init.normal_(self.proj_h.weight, mean=0.0, std=scale)

    def score_transitions(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        candidate_vocab_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute top-K candidate IDs [L, K], unary log-probs [L, K], and pair scores [L-1, K, K]."""
        lg = logits[0] if logits.ndim == 3 else logits
        hs = hidden_states[0] if hidden_states.ndim == 3 else hidden_states
        if lg.ndim != 2 or hs.ndim != 2:
            raise ValueError(
                f"expected 2D/3D logits and hidden_states, got {tuple(logits.shape)} and {tuple(hidden_states.shape)}"
            )

        seq_len, v_out = int(lg.shape[0]), int(lg.shape[1])
        k = min(self.top_k, v_out)
        lg_f32 = torch.nan_to_num(lg.to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9)
        top_logits, top_local = torch.topk(lg_f32, k=k, dim=-1, largest=True, sorted=True)
        lse = torch.logsumexp(lg_f32, dim=-1, keepdim=True)
        top_unary = top_logits - lse

        if candidate_vocab_ids is not None:
            top_ids = candidate_vocab_ids.to(device=top_local.device, dtype=torch.long)[top_local]
        else:
            top_ids = top_local

        if seq_len <= 1:
            empty_pairs = torch.empty((0, k, k), device=lg.device, dtype=torch.float32)
            return top_ids, top_unary, empty_pairs

        dev = self.proj_a.weight.device
        a_ids = top_ids[:-1].to(device=dev)
        b_ids = top_ids[1:].to(device=dev)
        a_emb = self.proj_a(a_ids).to(dtype=torch.float32)  # [L-1, K, r]
        b_emb = self.proj_b(b_ids).to(dtype=torch.float32)  # [L-1, K, r]
        h_w = self.proj_h.weight
        h_in = torch.nan_to_num(
            hs[1:].to(device=dev, dtype=h_w.dtype), nan=0.0, posinf=1e4, neginf=-1e4
        )
        h_emb = F.linear(h_in, h_w, self.proj_h.bias).to(dtype=torch.float32).unsqueeze(1)  # [L-1, 1, r]

        bilinear = torch.matmul(a_emb * h_emb, b_emb.transpose(-1, -2)).to(device=lg.device, dtype=torch.float32)  # [L-1, K, K]
        bilinear = torch.nan_to_num(bilinear, nan=0.0, posinf=1e4, neginf=-1e4)
        pair_scores = torch.nan_to_num(
            top_unary[1:].unsqueeze(1) + bilinear, nan=-1e9, posinf=1e4, neginf=-1e9
        )
        return top_ids, top_unary, pair_scores

    def _compute_init_scores(
        self,
        top_ids: torch.Tensor,
        top_unary: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_id: int | None,
    ) -> torch.Tensor:
        hs = hidden_states[0] if hidden_states.ndim == 3 else hidden_states
        init_scores = top_unary[0].to(dtype=torch.float32)
        if anchor_id is not None and 0 <= int(anchor_id) < self.vocab_size:
            dev = self.proj_a.weight.device
            a0 = self.proj_a(torch.tensor([int(anchor_id)], dtype=torch.long, device=dev)).to(torch.float32)
            h_w = self.proj_h.weight
            h0_in = torch.nan_to_num(
                hs[:1].to(device=dev, dtype=h_w.dtype), nan=0.0, posinf=1e4, neginf=-1e4
            )
            h0 = F.linear(h0_in, h_w, self.proj_h.bias).to(dtype=torch.float32)
            b0 = self.proj_b(top_ids[0].to(device=dev)).to(torch.float32)
            anc_bonus = torch.matmul(a0 * h0, b0.transpose(-1, -2)).squeeze(0).to(
                device=init_scores.device, dtype=torch.float32
            )
            anc_bonus = torch.nan_to_num(anc_bonus, nan=0.0, posinf=1e4, neginf=-1e4)
            init_scores = init_scores + anc_bonus
        return torch.nan_to_num(init_scores, nan=-1e9, posinf=1e4, neginf=-1e9)

    def select(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        anchor_id: int | None = None,
        candidate_vocab_ids: torch.Tensor | None = None,
        mode: str = "dp",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select highest-scoring coherent sequence of token IDs via DP or greedy walk.

        Returns (selected_ids [L], pair_scores [L-1, K, K], total_score ()).
        """
        if mode not in ("dp", "greedy"):
            raise ValueError(f"mode must be 'dp' or 'greedy', got {mode!r}")

        top_ids, top_unary, pair_scores = self.score_transitions(
            logits, hidden_states, candidate_vocab_ids=candidate_vocab_ids
        )
        seq_len = int(top_ids.shape[0])
        if seq_len == 0:
            empty_ids = torch.empty((0,), dtype=torch.long, device=top_ids.device)
            return empty_ids, pair_scores, torch.zeros((), dtype=torch.float32, device=top_ids.device)

        init_scores = self._compute_init_scores(top_ids, top_unary, hidden_states, anchor_id)

        if seq_len == 1:
            best_idx = torch.argmax(init_scores)
            return top_ids[0, best_idx].unsqueeze(0), pair_scores, init_scores[best_idx]

        if mode == "greedy":
            chosen: list[torch.Tensor] = []
            cur_k = torch.argmax(init_scores)
            total = init_scores[cur_k]
            chosen.append(top_ids[0, cur_k])
            for t in range(seq_len - 1):
                row = pair_scores[t, cur_k]
                cur_k = torch.argmax(row)
                total = total + row[cur_k]
                chosen.append(top_ids[t + 1, cur_k])
            return torch.stack(chosen, dim=0), pair_scores, total

        dp = init_scores  # [K]
        backptrs: list[torch.Tensor] = []
        for t in range(seq_len - 1):
            cand = dp.unsqueeze(1) + pair_scores[t]  # [K_prev, K_cur]
            dp, bp = cand.max(dim=0)  # [K_cur]
            backptrs.append(bp)

        best_k = torch.argmax(dp)
        best_score = dp[best_k]
        path_k = [best_k]
        cur = best_k
        for t in range(seq_len - 2, -1, -1):
            cur = backptrs[t][cur]
            path_k.append(cur)
        path_k.reverse()

        idx_t = torch.stack(path_k, dim=0)
        pos_t = torch.arange(seq_len, device=top_ids.device, dtype=torch.long)
        selected_ids = top_ids[pos_t, idx_t]
        return selected_ids, pair_scores, best_score

    def sample_markov(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        anchor_id: int | None = None,
        candidate_vocab_ids: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor, list[float], list[float]]:
        """Exact sequential Markov sampling over the top-K candidate tables.

        At step 0, samples y_0 from q_0 = softmax(init_scores / T) over top_ids[0].
        At step t >= 1, samples y_t from q_t(. | y_{t-1}) = softmax(pair_scores[t-1, idx_{t-1}] / T)
        over top_ids[t]. Returns:
          (sampled_ids, step_q_probs [L, K], top_ids [L, K], chosen_q_probs, step_confidences).
        """
        top_ids, top_unary, pair_scores = self.score_transitions(
            logits, hidden_states, candidate_vocab_ids=candidate_vocab_ids
        )
        seq_len, k = int(top_ids.shape[0]), int(top_ids.shape[1])
        if seq_len == 0:
            empty_q = torch.empty((0, k), dtype=torch.float32, device=top_ids.device)
            return [], empty_q, top_ids, [], []

        init_scores = self._compute_init_scores(top_ids, top_unary, hidden_states, anchor_id)
        sampled_ids: list[int] = []
        step_q_rows: list[torch.Tensor] = []
        chosen_q: list[float] = []
        confidences: list[float] = []

        temp = float(temperature)
        if temp <= 0.0:
            cur_k = int(torch.argmax(init_scores).item())
            q0 = F.softmax(init_scores, dim=-1)
            for t in range(seq_len):
                if t == 0:
                    q_row = q0
                    idx_t = cur_k
                else:
                    row = pair_scores[t - 1, cur_k]
                    q_row = F.softmax(row, dim=-1)
                    idx_t = int(torch.argmax(row).item())
                    cur_k = idx_t
                sampled_ids.append(int(top_ids[t, idx_t].item()))
                step_q_rows.append(q_row)
                chosen_q.append(1.0)
                confidences.append(float(q_row[idx_t].item()))
            return sampled_ids, torch.stack(step_q_rows, dim=0), top_ids, chosen_q, confidences

        cur_k = 0
        for t in range(seq_len):
            scores_t = init_scores if t == 0 else pair_scores[t - 1, cur_k]
            q_row = _logits_to_probs(scores_t, temperature=temp, top_p=top_p)
            idx_t = _sample_from_probs(q_row, rng=rng)
            cur_k = idx_t
            tid = int(top_ids[t, idx_t].item())
            sampled_ids.append(tid)
            step_q_rows.append(q_row)
            chosen_q.append(float(q_row[idx_t].item()))
            confidences.append(float(q_row.max().item()))

        return sampled_ids, torch.stack(step_q_rows, dim=0), top_ids, chosen_q, confidences

    def extract_candidate_subtree(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        anchor_id: int,
        candidate_vocab_ids: torch.Tensor | None = None,
        max_nodes: int = 8,
        branch_factor: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        topology: str = "ddtree",
        draft_cost: float = 0.0,
        verify_cost_fn: Callable[[int], float] | None = None,
    ) -> SpeculativeTree:
        """Build a multi-branch speculative verify tree from already-computed bilinear scores.

        Uses zero extra drafter forward passes. Default topology="ddtree" runs a DDTree /
        CaDDTree best-first cumulative log-probability product heap (arXiv:2606.01813) with
        O(M log M) lazy sibling expansion. Every parent's children carry distinct token IDs
        and nodes are emitted in topological order (parent_indices[i] < i).
        """
        if topology not in ("ddtree", "legacy"):
            raise ValueError(f"topology must be 'ddtree' or 'legacy', got {topology!r}")
        top_ids, top_unary, pair_scores = self.score_transitions(
            logits, hidden_states, candidate_vocab_ids=candidate_vocab_ids
        )
        seq_len, k = int(top_ids.shape[0]), int(top_ids.shape[1])
        node_cap = max(1, int(max_nodes))
        bf = max(1, min(int(branch_factor), k))
        dev = top_ids.device

        token_ids: list[int] = [int(anchor_id)]
        parent_indices: list[int] = [-1]
        depths: list[int] = [0]
        scores: list[float] = [0.0]
        children: list[list[int]] = [[]]
        node_dists: list[_DraftDistribution | None] = [None]

        if seq_len == 0 or node_cap <= 1:
            anc, sanc = _build_tree_ancestor_masks(parent_indices, device=dev)
            return SpeculativeTree(
                token_ids=token_ids,
                parent_indices=parent_indices,
                depths=depths,
                scores=scores,
                children=children,
                ancestor_mask=anc,
                strict_ancestor_mask=sanc,
                node_dists=node_dists,
            )

        init_scores = self._compute_init_scores(top_ids, top_unary, hidden_states, anchor_id)
        top_ids_cpu = top_ids.detach().cpu().tolist()
        temp_eff = float(temperature) if temperature > 0.0 else 1.0

        if topology == "ddtree":
            log_q0 = F.log_softmax(init_scores.to(dtype=torch.float32) / temp_eff, dim=-1).clamp_max(0.0)
            log_q0_cpu = log_q0.detach().cpu().tolist()
            order0 = sorted(range(k), key=lambda j: log_q0_cpu[j], reverse=True)
            log_pair_cpu = (
                F.log_softmax(pair_scores.to(dtype=torch.float32) / temp_eff, dim=-1)
                .clamp_max(0.0)
                .detach()
                .cpu()
                .tolist()
                if seq_len > 1
                else []
            )
            parent_orders: dict[int, list[tuple[int, float]]] = {}
            root_list: list[tuple[int, float]] = []
            seen_r0: set[int] = set()
            for j in order0:
                tid0 = int(top_ids_cpu[0][j])
                if tid0 in seen_r0:
                    continue
                seen_r0.add(tid0)
                root_list.append((j, float(log_q0_cpu[j])))
                if len(root_list) >= bf:
                    break
            parent_orders[0] = root_list

            frontier_dd: list[tuple[float, int, int, int, int]] = []
            tie = 0
            if root_list:
                heapq.heappush(frontier_dd, (-root_list[0][1], tie, 0, 1, 0))
                tie += 1
            sibling_seen: dict[int, set[int]] = {0: set()}
            phi_surrogate = 0.0

            while frontier_dd and len(token_ids) < node_cap:
                neg_lp, _, parent_node, depth, rank = heapq.heappop(frontier_dd)
                cum_lp = -neg_lp
                p_ord = parent_orders[parent_node]
                cand_k, _ = p_ord[rank]
                tid = int(top_ids_cpu[depth - 1][cand_k])

                if rank + 1 < len(p_ord):
                    sib_lp = scores[parent_node] + p_ord[rank + 1][1]
                    heapq.heappush(frontier_dd, (-sib_lp, tie, parent_node, depth, rank + 1))
                    tie += 1

                ps = sibling_seen.setdefault(parent_node, set())
                if tid in ps:
                    continue

                delta_prob = math.exp(max(-80.0, cum_lp))
                if verify_cost_fn is not None and len(token_ids) >= 2:
                    cur_n = len(token_ids)
                    c_cur = max(1e-9, float(draft_cost) + float(verify_cost_fn(cur_n)))
                    c_nxt = max(1e-9, float(draft_cost) + float(verify_cost_fn(cur_n + 1)))
                    if (1.0 + phi_surrogate + delta_prob) / c_nxt <= (1.0 + phi_surrogate) / c_cur:
                        break

                ps.add(tid)
                node_idx = len(token_ids)
                token_ids.append(tid)
                parent_indices.append(parent_node)
                depths.append(depth)
                scores.append(cum_lp)
                children.append([])
                children[parent_node].append(node_idx)
                # Deterministic subtree candidate -> point mass yields exact maximal lossless tree verify.
                node_dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
                phi_surrogate += delta_prob

                if depth < seq_len and len(token_ids) < node_cap:
                    row = log_pair_cpu[depth - 1][cand_k]
                    order_next = sorted(range(k), key=lambda j: row[j], reverse=True)
                    ch_list: list[tuple[int, float]] = []
                    seen_ch: set[int] = set()
                    for j in order_next:
                        nxt_tid = int(top_ids_cpu[depth][j])
                        if nxt_tid in seen_ch:
                            continue
                        seen_ch.add(nxt_tid)
                        ch_list.append((j, float(row[j])))
                        if len(ch_list) >= bf:
                            break
                    parent_orders[node_idx] = ch_list
                    if ch_list:
                        heapq.heappush(frontier_dd, (-(cum_lp + ch_list[0][1]), tie, node_idx, depth + 1, 0))
                        tie += 1

            _ = top_p
            anc, sanc = _build_tree_ancestor_masks(parent_indices, device=dev)
            return SpeculativeTree(
                token_ids=token_ids,
                parent_indices=parent_indices,
                depths=depths,
                scores=scores,
                children=children,
                ancestor_mask=anc,
                strict_ancestor_mask=sanc,
                node_dists=node_dists,
            )

        init_scores_cpu = init_scores.detach().cpu().tolist()
        pair_scores_cpu = pair_scores.detach().cpu().tolist() if seq_len > 1 else []

        # Heap items: (-cum_score, tie_breaker, parent_node, depth, cand_k_idx, tok_id)
        frontier: list[tuple[float, int, int, int, int, int]] = []
        tie = 0
        order0 = sorted(range(k), key=lambda j: init_scores_cpu[j], reverse=True)
        seen_root: set[int] = set()
        pushed0 = 0
        for j in order0:
            tid = int(top_ids_cpu[0][j])
            if tid in seen_root:
                continue
            seen_root.add(tid)
            heapq.heappush(frontier, (-float(init_scores_cpu[j]), tie, 0, 1, j, tid))
            tie += 1
            pushed0 += 1
            if pushed0 >= bf:
                break

        sibling_seen_leg: dict[int, set[int]] = {0: set()}

        while frontier and len(token_ids) < node_cap:
            neg_sc, _, parent_node, depth, cand_k, tid = heapq.heappop(frontier)
            ps = sibling_seen_leg.setdefault(parent_node, set())
            if tid in ps:
                continue
            ps.add(tid)

            node_idx = len(token_ids)
            cum_sc = -neg_sc
            token_ids.append(tid)
            parent_indices.append(parent_node)
            depths.append(depth)
            scores.append(cum_sc)
            children.append([])
            children[parent_node].append(node_idx)
            # Deterministic subtree candidate -> point mass yields exact maximal lossless tree verify.
            node_dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))

            if depth < seq_len and len(token_ids) < node_cap:
                row = pair_scores_cpu[depth - 1][cand_k]
                order_next = sorted(range(k), key=lambda j: row[j], reverse=True)
                seen_ch_leg: set[int] = set()
                pushed = 0
                for j in order_next:
                    nxt_tid = int(top_ids_cpu[depth][j])
                    if nxt_tid in seen_ch_leg:
                        continue
                    seen_ch_leg.add(nxt_tid)
                    nxt_score = cum_sc + float(row[j])
                    heapq.heappush(frontier, (-nxt_score, tie, node_idx, depth + 1, j, nxt_tid))
                    tie += 1
                    pushed += 1
                    if pushed >= bf:
                        break

        _ = (temperature, top_p)
        anc, sanc = _build_tree_ancestor_masks(parent_indices, device=dev)
        return SpeculativeTree(
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            scores=scores,
            children=children,
            ancestor_mask=anc,
            strict_ancestor_mask=sanc,
            node_dists=node_dists,
        )

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        anchor_id: int | None = None,
        candidate_vocab_ids: torch.Tensor | None = None,
        mode: str = "dp",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.select(
            logits,
            hidden_states,
            anchor_id=anchor_id,
            candidate_vocab_ids=candidate_vocab_ids,
            mode=mode,
        )


@dataclass(slots=True)
class DFlash2Config:
    """Configuration for DFlash2Drafter (single-pass parallel block-diffusion drafter)."""

    hidden_size: int
    vocab_size: int
    num_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    intermediate_size: int | None = None
    block_size: int = 4  # B in {2, 4, 6, 8, 16}; defaults to 4 for quantized targets
    conv_group_size: int = 16
    target_layer_ids: tuple[int, ...] = (0, -1)
    window_size: int = 2048
    bilinear_rank: int = 256
    bilinear_top_k: int = 16
    mask_token_id: int | None = None
    rms_eps: float = 1e-6
    qwen35_norm: bool = False
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.block_size not in (2, 4, 6, 8, 16):
            raise ValueError(f"block_size must be in (2, 4, 6, 8, 16), got {self.block_size}")
        if self.conv_group_size < 1:
            raise ValueError(f"conv_group_size must be >= 1, got {self.conv_group_size}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
            )
        kv_h = self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads
        if kv_h < 1 or self.num_attention_heads % kv_h != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_key_value_heads ({kv_h})"
            )
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if not self.target_layer_ids:
            raise ValueError("target_layer_ids must be non-empty")

    @property
    def resolved_kv_heads(self) -> int:
        return self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads

    @property
    def resolved_intermediate_size(self) -> int:
        return self.hidden_size * 2 if self.intermediate_size is None else self.intermediate_size

    @property
    def resolved_conv_group_size(self) -> int:
        if self.hidden_size % self.conv_group_size == 0:
            return self.conv_group_size
        return math.gcd(self.hidden_size, self.conv_group_size)


class DFlash2DraftBlock(nn.Module):
    """Lightweight DFlash 2 block with grouped 2-tap dynamic convs and sliding-window context KV."""

    def __init__(self, config: DFlash2Config) -> None:
        super().__init__()
        h = config.hidden_size
        n_heads = config.num_attention_heads
        n_kv = config.resolved_kv_heads
        head_dim = h // n_heads
        inter = config.resolved_intermediate_size
        conv_gs = config.resolved_conv_group_size

        self.hidden_size = h
        self.num_heads = n_heads
        self.num_kv_heads = n_kv
        self.head_dim = head_dim
        self.conv_group_size = conv_gs
        self.rms_eps = float(config.rms_eps)
        self.qwen35_norm = bool(config.qwen35_norm)

        self.conv_pre_attn = DynamicDepthwiseConv2Tap(h, group_size=conv_gs)
        norm_init = torch.zeros(h) if config.qwen35_norm else torch.ones(h)
        self.input_norm_weight = nn.Parameter(norm_init.clone())

        self.q_proj = nn.Linear(h, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, h, bias=False)
        self.conv_post_attn = DynamicDepthwiseConv2Tap(h, group_size=conv_gs)

        self.post_attn_norm_weight = nn.Parameter(norm_init.clone())
        self.conv_pre_mlp = DynamicDepthwiseConv2Tap(h, group_size=conv_gs)
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)
        self.conv_post_mlp = DynamicDepthwiseConv2Tap(h, group_size=conv_gs)

        self.kv_ring = _SlidingWindowKVRing(window_size=config.window_size)

    def update_context_kv(self, h_ctx: torch.Tensor) -> None:
        """Project target context H_ctx [B, M, H] into K/V and append to the sliding-window KV ring."""
        inp = h_ctx.to(device=self.k_proj.weight.device, dtype=self.k_proj.weight.dtype)
        b, m, _ = inp.shape
        k_ctx = self.k_proj(inp).view(b, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_ctx = self.v_proj(inp).view(b, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        self.kv_ring.update(k_ctx.detach(), v_ctx.detach())

    def crop(self, new_len: int) -> None:
        self.kv_ring.crop(new_len)

    def reset(self) -> None:
        self.kv_ring.reset()

    def forward(
        self,
        x: torch.Tensor,
        anchor_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape

        h_conv = self.conv_pre_attn(x, anchor_state=anchor_state)
        h_norm = _rms_norm(h_conv, self.input_norm_weight, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
        inp = h_norm.to(dtype=self.q_proj.weight.dtype)

        q = self.q_proj(inp).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k_blk = self.k_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_blk = self.v_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        ctx_kv = self.kv_ring.get()
        if ctx_kv is not None:
            k_ctx, v_ctx = ctx_kv
            k_all = torch.cat([k_ctx.to(device=k_blk.device, dtype=k_blk.dtype), k_blk], dim=2)
            v_all = torch.cat([v_ctx.to(device=v_blk.device, dtype=v_blk.dtype), v_blk], dim=2)
        else:
            k_all, v_all = k_blk, v_blk

        attn_out = F.scaled_dot_product_attention(
            q, k_all, v_all, is_causal=False, enable_gqa=(self.num_heads != self.num_kv_heads)
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn_merged).to(dtype=x.dtype)
        x = self.conv_post_attn(x, anchor_state=anchor_state)

        m_in = self.conv_pre_mlp(x, anchor_state=anchor_state)
        m_norm = _rms_norm(m_in, self.post_attn_norm_weight, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
        m_inp = m_norm.to(dtype=self.gate_proj.weight.dtype)
        mlp_out = self.down_proj(F.silu(self.gate_proj(m_inp)) * self.up_proj(m_inp)).to(dtype=x.dtype)
        x = x + mlp_out
        x = self.conv_post_mlp(x, anchor_state=anchor_state)
        return x


def _project_shared_lm_head(
    head: nn.Module | torch.Tensor | None,
    draft_h: torch.Tensor,
    valid_vocab_size: int | None,
) -> torch.Tensor:
    """Project draft hidden states [K, H] through a shared lm_head with fused FWHT-i8 on CUDA TrellisLinear."""
    assert head is not None
    if isinstance(head, torch.Tensor):
        w = head.to(device=draft_h.device)
        logits = F.linear(draft_h.to(dtype=w.dtype), w)
        return _mask_padding_logits(logits, valid_vocab_size)
    if (
        draft_h.is_cuda
        and hasattr(head, "forward_from_rotated_i8")
        and hasattr(head, "uses_dp4a_i8")
        and hasattr(head, "signs_in")
        and hasattr(head, "padded_in")
        and hasattr(head, "subspace_dim")
        and head.uses_dp4a_i8(draft_h.dtype)
        and int(head.subspace_dim) in (64, 128)
        and head.signs_in.device == draft_h.device
    ):
        from . import cuda_ext

        if cuda_ext.is_available():
            inp_2d = draft_h.reshape(-1, draft_h.shape[-1]).contiguous()
            m_k, h_dim = int(inp_2d.shape[0]), int(inp_2d.shape[1])
            if int(head.padded_in) >= h_dim:
                x_i8, x_sc = cuda_ext.bhsd_to_fwht_i8(
                    inp_2d.view(1, 1, m_k, h_dim),
                    head.signs_in,
                    int(head.padded_in),
                    int(head.subspace_dim),
                )
                logits = head.forward_from_rotated_i8(
                    x_i8.squeeze(0), x_sc.squeeze(0), out_dtype=draft_h.dtype
                )
                return _mask_padding_logits(logits, valid_vocab_size)
    head_dev = _infer_model_device(head)
    w = getattr(head, "weight", None)
    inp = draft_h.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else draft_h.dtype)
    logits = head(inp).to(device=draft_h.device)
    return _mask_padding_logits(logits, valid_vocab_size)


class DFlash2Drafter(nn.Module):
    """DFlash 2 O(1) single-pass parallel block-diffusion drafter (Inco AI, Aug 2026).

    Shares the target model's embed_tokens and lm_head (or optional FRSpecVocabHead),
    runs [anchor_tok, <mask>, ..., <mask>] in ONE parallel forward pass conditioned on
    FeatureSink target features, and decodes a coherent sequence via BilinearPathSelector.
    """

    def __init__(
        self,
        config: DFlash2Config,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        feature_sink: FeatureSink | None = None,
        blocks: Sequence[DFlash2DraftBlock] | None = None,
        path_selector: BilinearPathSelector | None = None,
    ) -> None:
        super().__init__()
        if lm_head is None and fr_spec_head is None:
            raise ValueError("DFlash2Drafter requires lm_head or fr_spec_head")

        self.config = config
        # Keep shared target embeddings/head outside _modules so state_dict() stays lightweight.
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_shared_fr_spec_head", fr_spec_head)

        self.feature_sink = feature_sink or FeatureSink(
            hidden_size=config.hidden_size,
            target_layer_ids=config.target_layer_ids,
            window_size=config.window_size,
            rms_eps=config.rms_eps,
            qwen35_norm=config.qwen35_norm,
        )
        self.blocks = nn.ModuleList(
            list(blocks) if blocks is not None else [DFlash2DraftBlock(config) for _ in range(config.num_layers)]
        )
        norm_init = torch.zeros(config.hidden_size) if config.qwen35_norm else torch.ones(config.hidden_size)
        self.final_norm_weight = nn.Parameter(norm_init)
        self.mask_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.path_selector = path_selector or BilinearPathSelector(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            rank=config.bilinear_rank,
            top_k=config.bilinear_top_k,
        )

        self._pre_ingest_len: int = 0
        self._last_ingest_len: int = 0
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0
        self.steps: int = 0

    @property
    def embed_tokens(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head(self) -> nn.Module | torch.Tensor | None:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def fr_spec_head(self) -> FRSpecVocabHead | None:
        return object.__getattribute__(self, "_shared_fr_spec_head")

    @property
    def seq_len(self) -> int:
        return self.feature_sink.seq_len

    @property
    def valid_len(self) -> int:
        return self.feature_sink.valid_len

    @classmethod
    def from_random_init(
        cls,
        config: DFlash2Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DFlash2Drafter:
        """Construct a freshly initialized DFlash2Drafter for testing or training."""
        if model is not None:
            if embed_tokens is None:
                embed_tokens = _detect_embed_tokens(model)
            if lm_head is None and fr_spec_head is None:
                lm_head = _detect_lm_head(model)

        if embed_tokens is None:
            emb = nn.Embedding(config.vocab_size, config.hidden_size)
            embed_tokens = emb
        if lm_head is None and fr_spec_head is None:
            lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                drafter = cls(
                    config,
                    embed_tokens=embed_tokens,
                    lm_head=lm_head,
                    fr_spec_head=fr_spec_head,
                )
                with torch.no_grad():
                    nn.init.normal_(drafter.mask_embedding, mean=0.0, std=0.02)
        else:
            drafter = cls(
                config,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                fr_spec_head=fr_spec_head,
            )
            with torch.no_grad():
                nn.init.normal_(drafter.mask_embedding, mean=0.0, std=0.02)

        if device is not None or dtype is not None:
            drafter = drafter.to(device=device, dtype=dtype)
        return drafter.eval()

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        config: DFlash2Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        strict: bool = False,
    ) -> DFlash2Drafter:
        """Construct a DFlash2Drafter and load weights from a state_dict."""
        cleaned: dict[str, torch.Tensor] = {}
        for raw_k, v in state_dict.items():
            k = raw_k
            for prefix in ("dflash2.", "drafter.", "model.dflash2."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    break
            cleaned[k] = v

        eff_cfg = config
        conv_w = cleaned.get("blocks.0.conv_pre_attn.gate_proj.weight")
        if isinstance(conv_w, torch.Tensor) and conv_w.ndim == 2:
            out_dim = int(conv_w.shape[0])
            if out_dim >= 2 and out_dim % 2 == 0:
                n_groups = out_dim // 2
                if n_groups > 0 and config.hidden_size % n_groups == 0:
                    inferred_gs = config.hidden_size // n_groups
                    if inferred_gs != config.resolved_conv_group_size:
                        eff_cfg = DFlash2Config(
                            hidden_size=config.hidden_size,
                            vocab_size=config.vocab_size,
                            num_layers=config.num_layers,
                            num_attention_heads=config.num_attention_heads,
                            num_key_value_heads=config.num_key_value_heads,
                            intermediate_size=config.intermediate_size,
                            block_size=config.block_size,
                            conv_group_size=inferred_gs,
                            target_layer_ids=config.target_layer_ids,
                            window_size=config.window_size,
                            bilinear_rank=config.bilinear_rank,
                            bilinear_top_k=config.bilinear_top_k,
                            mask_token_id=config.mask_token_id,
                            rms_eps=config.rms_eps,
                            qwen35_norm=config.qwen35_norm,
                            valid_vocab_size=config.valid_vocab_size,
                        )

        drafter = cls.from_random_init(
            eff_cfg,
            model=model,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            fr_spec_head=fr_spec_head,
        )
        drafter.load_state_dict(cleaned, strict=strict)
        return drafter.eval()

    def reset(self) -> None:
        """Clear FeatureSink and all draft-block sliding-window KV rings."""
        self.feature_sink.reset()
        for block in self.blocks:
            block.reset()
        self._pre_ingest_len = 0
        self._last_ingest_len = 0
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        """O(1) rollback of FeatureSink and every draft block's sliding-window KV ring."""
        self.feature_sink.crop(new_len)
        for block in self.blocks:
            block.crop(new_len)

    def ingest_target_features(self, target_features: Any) -> torch.Tensor:
        """Project target layer hidden states and append them to FeatureSink + block KV rings."""
        self._pre_ingest_len = self.feature_sink.seq_len
        with torch.no_grad():
            h_ctx = self.feature_sink.update(target_features)
            for block in self.blocks:
                block.update_context_kv(h_ctx)
        self._last_ingest_len = int(h_ctx.shape[1])
        return h_ctx

    def on_accept(self, n_accepted: int, *, total_verified: int | None = None) -> int:
        """Record accepted count and roll back rejected KV ring entries if full verify block was ingested."""
        n_acc = max(0, int(n_accepted))
        self.steps += 1
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)

        if total_verified is not None:
            drop = int(total_verified) - (1 + n_acc)
            if drop > 0:
                self.crop(max(0, self.seq_len - drop))
        elif (
            self._last_ingest_len > 1 + n_acc
            and self._last_proposed_k > 0
            and self._last_ingest_len == self._last_proposed_k + 1
        ):
            self.crop(self._pre_ingest_len + 1 + n_acc)

        self._last_ingest_len = 0
        return self.seq_len

    def _embed_ids(self, ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        emb = self.embed_tokens
        if isinstance(emb, torch.Tensor):
            out = F.embedding(ids.to(device=emb.device), emb)
        else:
            emb_dev = _infer_model_device(emb)
            out = emb(ids.to(device=emb_dev))
        return out.to(device=device, dtype=dtype)

    def _build_block_embeddings(self, anchor_tok: int, draft_k: int) -> torch.Tensor:
        dev = self.final_norm_weight.device
        dtype = self.final_norm_weight.dtype
        if self.config.mask_token_id is not None and 0 <= self.config.mask_token_id < self.config.vocab_size:
            toks = [int(anchor_tok)] + [int(self.config.mask_token_id)] * draft_k
            ids = torch.tensor([toks], dtype=torch.long, device=dev)
            return self._embed_ids(ids, device=dev, dtype=dtype)

        anc_ids = torch.tensor([[int(anchor_tok)]], dtype=torch.long, device=dev)
        anc_emb = self._embed_ids(anc_ids, device=dev, dtype=dtype)
        masks = self.mask_embedding.to(device=dev, dtype=dtype).expand(1, draft_k, -1)
        return torch.cat([anc_emb, masks], dim=1)

    def _project_logits(self, draft_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fr_spec_head is not None:
            sub_logits, top_ids = self.fr_spec_head.draft_logits(draft_h)
            return sub_logits, top_ids
        return _project_shared_lm_head(self.lm_head, draft_h, self.config.valid_vocab_size), None

    def _forward_block(
        self,
        anchor_tok: int,
        draft_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x = self._build_block_embeddings(anchor_tok, draft_k)
        anchor_state = self.feature_sink.last_state()
        for block in self.blocks:
            x = block(x, anchor_state=anchor_state)
        h_out = _rms_norm(
            x,
            self.final_norm_weight,
            eps=self.config.rms_eps,
            qwen35_norm=self.config.qwen35_norm,
        )
        draft_h = h_out[0, 1:, :]  # [k, H]
        logits, top_ids = self._project_logits(draft_h)
        return draft_h, logits, top_ids

    def propose_markov(
        self,
        anchor_tok: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        conf_threshold: float = 0.0,
        min_drafts: int = 1,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """Run ONE parallel block forward pass + exact top-K Markov sequential sampling.

        Returns (draft_ids, draft_dists, confidences) where each _DraftDistribution carries
        the exact conditional proposal probabilities q_d(. | y_{<t}) over the top-K candidates
        so T > 0 Leviathan/Chen rejection sampling is 100% lossless.
        """
        if target_features is not None:
            self.ingest_target_features(target_features)

        draft_k = (self.config.block_size - 1) if k is None else int(k)
        if draft_k <= 0:
            self._last_proposed_k = 0
            return [], [], []

        with torch.no_grad():
            draft_h, logits, top_ids = self._forward_block(anchor_tok, draft_k)
            if self.path_selector is not None:
                draft_ids, step_q, step_cands, chosen_q, confs = self.path_selector.sample_markov(
                    logits,
                    draft_h,
                    anchor_id=int(anchor_tok),
                    candidate_vocab_ids=top_ids,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                dists: list[_DraftDistribution] = []
                for i, tid in enumerate(draft_ids):
                    if temperature <= 0.0:
                        dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
                    else:
                        dists.append(
                            _DraftDistribution(
                                token_id=tid,
                                prob_of_token=float(chosen_q[i]),
                                sub_probs=step_q[i],
                                top_token_ids=step_cands[i],
                            )
                        )
            else:
                draft_ids = []
                dists = []
                confs = []
                for i in range(draft_k):
                    if temperature <= 0.0:
                        p_row = F.softmax(logits[i].to(dtype=torch.float32), dim=-1)
                        local_idx = int(torch.argmax(p_row).item())
                        tid = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                        draft_ids.append(tid)
                        dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
                        confs.append(float(p_row[local_idx].item()))
                    else:
                        p_row = _logits_to_probs(logits[i], temperature=temperature, top_p=top_p)
                        local_idx = _sample_from_probs(p_row, rng=rng)
                        tid = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                        draft_ids.append(tid)
                        if self.fr_spec_head is not None:
                            dists.append(
                                _DraftDistribution(
                                    token_id=tid,
                                    prob_of_token=float(p_row[local_idx].item()),
                                    sub_probs=p_row,
                                    top_token_ids=self.fr_spec_head.top_token_ids,
                                    fr_spec_head=self.fr_spec_head,
                                )
                            )
                        else:
                            dists.append(
                                _DraftDistribution(
                                    token_id=tid,
                                    prob_of_token=float(p_row[tid].item()),
                                    full_probs=p_row,
                                )
                            )
                        confs.append(float(p_row.max().item()))

        if conf_threshold > 0.0 and draft_ids:
            keep_n = truncate_by_confidence(
                draft_ids, confs, conf_threshold=conf_threshold, min_drafts=min_drafts
            )
            draft_ids = draft_ids[:keep_n]
            dists = dists[:keep_n]
            confs = confs[:keep_n]

        self._last_proposed_k = len(draft_ids)
        return draft_ids, dists, confs

    def propose_tree(
        self,
        anchor_tok: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        max_nodes: int = 8,
        branch_factor: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        topology: str = "ddtree",
        draft_cost: float = 0.0,
        verify_cost_fn: Callable[[int], float] | None = None,
    ) -> SpeculativeTree:
        """Build a Top-K candidate verify tree from ONE parallel pass with zero extra drafter FLOPs."""
        if target_features is not None:
            self.ingest_target_features(target_features)

        draft_k = (self.config.block_size - 1) if k is None else int(k)
        node_cap = min(16, max(1, int(max_nodes)))
        dev = self.final_norm_weight.device
        if draft_k <= 0 or node_cap <= 1:
            self._last_proposed_k = 0
            return SpeculativeTree.from_chain(anchor_tok, [], device=dev)

        with torch.no_grad():
            draft_h, logits, top_ids = self._forward_block(anchor_tok, draft_k)
            if self.path_selector is not None:
                tree = self.path_selector.extract_candidate_subtree(
                    logits,
                    draft_h,
                    anchor_id=int(anchor_tok),
                    candidate_vocab_ids=top_ids,
                    max_nodes=node_cap,
                    branch_factor=branch_factor,
                    temperature=temperature,
                    top_p=top_p,
                    topology=topology,
                    draft_cost=draft_cost,
                    verify_cost_fn=verify_cost_fn,
                )
            else:
                temp_eff = float(temperature) if temperature > 0.0 else 1.0
                log_p = F.log_softmax(logits.to(dtype=torch.float32) / temp_eff, dim=-1)
                tree = build_ddtree_from_log_probs(
                    log_p,
                    anchor_tok=int(anchor_tok),
                    candidate_vocab_ids=top_ids,
                    max_nodes=node_cap,
                    branch_factor=branch_factor,
                    draft_cost=draft_cost,
                    verify_cost_fn=verify_cost_fn,
                    device=dev,
                )

        self._last_proposed_k = tree.num_draft_nodes
        return tree

    def propose(
        self,
        anchor_tok: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_path_selector: bool = True,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Run ONE parallel block-diffusion forward pass and return (draft_ids, draft_probs)."""
        if target_features is not None:
            self.ingest_target_features(target_features)

        draft_k = (self.config.block_size - 1) if k is None else int(k)
        v_out = self.fr_spec_head.shortlist_size if self.fr_spec_head is not None else self.config.vocab_size
        if draft_k <= 0:
            self._last_proposed_k = 0
            return [], torch.empty((0, v_out), dtype=torch.float32, device=self.final_norm_weight.device)

        with torch.no_grad():
            draft_h, logits, top_ids = self._forward_block(anchor_tok, draft_k)

            if temperature <= 0.0:
                draft_probs = F.softmax(logits.to(dtype=torch.float32), dim=-1)
                if use_path_selector and self.path_selector is not None:
                    sel_ids, _, _ = self.path_selector.select(
                        logits,
                        draft_h,
                        anchor_id=int(anchor_tok),
                        candidate_vocab_ids=top_ids,
                        mode="dp",
                    )
                    draft_ids = [int(t) for t in sel_ids.tolist()]
                else:
                    idx = torch.argmax(logits.to(dtype=torch.float32), dim=-1)
                    mapped = top_ids[idx] if top_ids is not None else idx
                    draft_ids = [int(t) for t in mapped.tolist()]
            elif use_path_selector and self.path_selector is not None:
                draft_ids, step_q, step_cands, _, _ = self.path_selector.sample_markov(
                    logits,
                    draft_h,
                    anchor_id=int(anchor_tok),
                    candidate_vocab_ids=top_ids,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                draft_probs = torch.zeros((draft_k, v_out), dtype=torch.float32, device=logits.device)
                for i in range(draft_k):
                    if self.fr_spec_head is not None:
                        sub_idx = self.fr_spec_head._full_to_sub.to(device=logits.device)[
                            step_cands[i].clamp(0, self.fr_spec_head.full_vocab_size - 1)
                        ]
                        valid = sub_idx >= 0
                        if bool(valid.any().item()):
                            draft_probs[i].index_copy_(0, sub_idx[valid], step_q[i][valid])
                    else:
                        draft_probs[i].index_copy_(0, step_cands[i], step_q[i])
            else:
                prob_rows = [
                    _logits_to_probs(logits[i], temperature=temperature, top_p=top_p) for i in range(draft_k)
                ]
                draft_probs = torch.stack(prob_rows, dim=0)
                draft_ids = []
                for i in range(draft_k):
                    local_idx = _sample_from_probs(prob_rows[i], rng=rng)
                    tid = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                    draft_ids.append(tid)

        self._last_proposed_k = draft_k
        return draft_ids, draft_probs

    def propose_with_dists(
        self,
        last_token_id: int,
        target_features: Any = None,
        k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_path_selector: bool = True,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution]]:
        """Propose draft tokens with _DraftDistribution objects for SpeculativeDecoder."""
        if temperature <= 0.0:
            if target_features is not None:
                self.ingest_target_features(target_features)
            draft_k = (self.config.block_size - 1) if k is None else int(k)
            if draft_k <= 0:
                self._last_proposed_k = 0
                return [], []
            with torch.no_grad():
                draft_h, logits, top_ids = self._forward_block(last_token_id, draft_k)
                if use_path_selector and self.path_selector is not None:
                    sel_ids, _, _ = self.path_selector.select(
                        logits,
                        draft_h,
                        anchor_id=int(last_token_id),
                        candidate_vocab_ids=top_ids,
                        mode="dp",
                    )
                    draft_ids = [int(t) for t in sel_ids.tolist()]
                else:
                    idx = torch.argmax(logits, dim=-1)
                    mapped = top_ids[idx] if top_ids is not None else idx
                    draft_ids = [int(t) for t in mapped.tolist()]
            self._last_proposed_k = draft_k
            dists = [_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True) for tid in draft_ids]
            return draft_ids, dists

        if temperature > 0.0 and use_path_selector and self.path_selector is not None:
            draft_ids, dists, _ = self.propose_markov(
                anchor_tok=last_token_id,
                target_features=target_features,
                k=k,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
            )
            return draft_ids, dists

        draft_ids, draft_probs = self.propose(
            anchor_tok=last_token_id,
            target_features=target_features,
            k=k,
            temperature=temperature,
            top_p=top_p,
            use_path_selector=use_path_selector,
            rng=rng,
        )
        dists = []
        for i, tid in enumerate(draft_ids):
            if temperature <= 0.0:
                dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
            elif self.fr_spec_head is not None:
                sub_p = draft_probs[i]
                q_prob = float(self.fr_spec_head.shortlist_prob(sub_p, tid))
                dists.append(
                    _DraftDistribution(
                        token_id=tid,
                        prob_of_token=q_prob,
                        sub_probs=sub_p,
                        top_token_ids=self.fr_spec_head.top_token_ids,
                        fr_spec_head=self.fr_spec_head,
                    )
                )
            else:
                full_p = draft_probs[i]
                dists.append(
                    _DraftDistribution(
                        token_id=tid,
                        prob_of_token=float(full_p[tid].item()),
                        full_probs=full_p,
                    )
                )
        return draft_ids, dists


def profile_sps(
    step_fn: Callable[[int], Any],
    buckets: Sequence[int] = (1, 2, 4, 8),
    *,
    warmup: int = 2,
    iters: int = 5,
    sync_fn: Callable[[], None] | None = None,
) -> dict[int, float]:
    """Measure engine steps-per-second (SPS) for each verify width M in buckets."""
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    results: dict[int, float] = {}
    for raw_m in buckets:
        m = int(raw_m)
        if m < 1:
            raise ValueError(f"bucket verify width must be >= 1, got {m}")
        for _ in range(max(0, warmup)):
            step_fn(m)
        if sync_fn is not None:
            sync_fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            step_fn(m)
        if sync_fn is not None:
            sync_fn()
        elapsed = max(1e-9, time.perf_counter() - t0)
        results[m] = float(iters) / elapsed
    return results


class DSparkBucketScheduler:
    """Throughput-optimal verify-width bucket scheduler (DSpark, DeepSeek-AI arXiv:2607.05147).

    Combines profiled steps-per-second SPS(M) for verify buckets M in {1, 2, 4, 8} with
    calibrated per-position survival probabilities (EMA or Sequential Temperature Scaling)
    to maximize E[tau(M)] * SPS(M), automatically dropping to M=1 whenever E[tau(M)] * SPS(M) <= SPS(1).
    """

    def __init__(
        self,
        sps_by_bucket: Mapping[int, float] | None = None,
        *,
        buckets: Sequence[int] = (1, 2, 4, 8),
        ema_decay: float = 0.85,
        init_accept_prob: float = 0.5,
        use_temp_scaling: bool = False,
        temperature: float = 1.0,
        temp_lr: float = 0.05,
    ) -> None:
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}")
        if not (0.0 <= init_accept_prob <= 1.0):
            raise ValueError(f"init_accept_prob must be in [0, 1], got {init_accept_prob}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        if sps_by_bucket is not None:
            resolved_sps = {int(k): float(v) for k, v in sps_by_bucket.items()}
            resolved_buckets = tuple(sorted(set(resolved_sps.keys()) | {1}))
            if 1 not in resolved_sps:
                resolved_sps[1] = max(resolved_sps.values()) if resolved_sps else 100.0
        else:
            resolved_buckets = tuple(sorted({int(b) for b in buckets} | {1}))
            # Default conservative relative throughput profile if caller has not profiled yet.
            default_rel = {1: 100.0, 2: 96.0, 4: 90.0, 8: 75.0}
            resolved_sps = {m: default_rel.get(m, 100.0 / (1.0 + 0.05 * (m - 1))) for m in resolved_buckets}

        for m, sps in resolved_sps.items():
            if m < 1 or sps <= 0.0:
                raise ValueError(f"invalid bucket/SPS entry ({m}: {sps})")

        self.buckets: tuple[int, ...] = resolved_buckets
        self.sps_by_bucket: dict[int, float] = resolved_sps
        self.ema_decay = float(ema_decay)
        self.init_accept_prob = float(init_accept_prob)
        self.use_temp_scaling = bool(use_temp_scaling)
        self.temperature = float(temperature)
        self.temp_lr = float(temp_lr)

        max_k = max(0, max(self.buckets) - 1)
        self._pos_accept_ema: list[float] = [self.init_accept_prob for _ in range(max_k)]
        self._pos_observed: list[bool] = [False for _ in range(max_k)]
        self.observations: int = 0

    @staticmethod
    def profile_sps(
        step_fn: Callable[[int], Any],
        buckets: Sequence[int] = (1, 2, 4, 8),
        *,
        warmup: int = 2,
        iters: int = 5,
        sync_fn: Callable[[], None] | None = None,
    ) -> dict[int, float]:
        return profile_sps(step_fn, buckets=buckets, warmup=warmup, iters=iters, sync_fn=sync_fn)

    @classmethod
    def from_profiler(
        cls,
        step_fn: Callable[[int], Any],
        buckets: Sequence[int] = (1, 2, 4, 8),
        *,
        warmup: int = 2,
        iters: int = 5,
        sync_fn: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> DSparkBucketScheduler:
        measured = profile_sps(step_fn, buckets=buckets, warmup=warmup, iters=iters, sync_fn=sync_fn)
        return cls(sps_by_bucket=measured, buckets=buckets, **kwargs)

    @property
    def pos_accept_probs(self) -> tuple[float, ...]:
        return tuple(self._pos_accept_ema)

    def reset(self) -> None:
        max_k = max(0, max(self.buckets) - 1)
        self._pos_accept_ema = [self.init_accept_prob for _ in range(max_k)]
        self._pos_observed = [False for _ in range(max_k)]
        self.observations = 0

    def update_sps(self, sps_by_bucket: Mapping[int, float]) -> None:
        for k, v in sps_by_bucket.items():
            m = int(k)
            val = float(v)
            if m < 1 or val <= 0.0:
                raise ValueError(f"invalid bucket/SPS entry ({m}: {val})")
            self.sps_by_bucket[m] = val
        self.buckets = tuple(sorted(self.sps_by_bucket.keys()))
        need_k = max(0, max(self.buckets) - 1)
        while len(self._pos_accept_ema) < need_k:
            fill = self._pos_accept_ema[-1] if self._pos_accept_ema else self.init_accept_prob
            self._pos_accept_ema.append(fill)
            self._pos_observed.append(False)

    def _calibrate_confidence(self, conf: float) -> float:
        c = min(1.0 - 1e-6, max(1e-6, float(conf)))
        if not self.use_temp_scaling:
            return c
        logit = math.log(c / (1.0 - c))
        z = max(-40.0, min(40.0, logit / self.temperature))
        return 1.0 / (1.0 + math.exp(-z))

    def survival_probs(
        self,
        max_k: int | None = None,
        draft_confidences: Sequence[float] | None = None,
    ) -> list[float]:
        """Return cumulative survival probabilities [S_1, S_2, ..., S_{max_k}]."""
        k_len = (max(self.buckets) - 1) if max_k is None else max(0, int(max_k))
        if k_len == 0:
            return []

        if draft_confidences is not None and len(draft_confidences) > 0:
            cond = [self._calibrate_confidence(c) for c in draft_confidences]
            last_p = cond[-1]
            while len(cond) < k_len:
                cond.append(last_p)
        else:
            cond = []
            last_obs = self.init_accept_prob
            for j in range(k_len):
                if j < len(self._pos_accept_ema):
                    if self._pos_observed[j]:
                        p_j = self._pos_accept_ema[j]
                        last_obs = p_j
                    else:
                        p_j = last_obs if any(self._pos_observed[:j]) else self._pos_accept_ema[j]
                else:
                    p_j = last_obs
                cond.append(min(1.0, max(0.0, p_j)))

        surv: list[float] = []
        prod = 1.0
        for p_j in cond[:k_len]:
            prod *= p_j
            surv.append(prod)
        return surv

    def expected_tau(
        self,
        bucket: int,
        draft_confidences: Sequence[float] | None = None,
    ) -> float:
        """Return expected emitted tokens E[tau(M)] = 1 + sum_{j=1}^{M-1} S_j for verify width M."""
        m = int(bucket)
        if m <= 1:
            return 1.0
        surv = self.survival_probs(max_k=m - 1, draft_confidences=draft_confidences)
        return 1.0 + sum(surv)

    def expected_throughput(
        self,
        bucket: int,
        draft_confidences: Sequence[float] | None = None,
    ) -> float:
        """Return expected token throughput E[tau(M)] * SPS(M)."""
        m = int(bucket)
        sps = float(self.sps_by_bucket[m])
        return self.expected_tau(m, draft_confidences=draft_confidences) * sps

    def select_bucket(
        self,
        *,
        max_verify_len: int | None = None,
        draft_confidences: Sequence[float] | None = None,
    ) -> int:
        """Choose verify bucket M maximizing E[tau(M)] * SPS(M); drops to M=1 when <= SPS(1)."""
        baseline_tps = float(self.sps_by_bucket[1])
        best_m = 1
        best_tps = baseline_tps
        for m in self.buckets:
            if m == 1:
                continue
            if max_verify_len is not None and m > max_verify_len:
                continue
            tps = self.expected_throughput(m, draft_confidences=draft_confidences)
            if tps > best_tps:
                best_tps = tps
                best_m = m
        return best_m

    def select_draft_k(
        self,
        *,
        max_verify_len: int | None = None,
        draft_confidences: Sequence[float] | None = None,
    ) -> int:
        """Return optimal draft count k = M - 1 (0 when dropping to M=1)."""
        return self.select_bucket(
            max_verify_len=max_verify_len,
            draft_confidences=draft_confidences,
        ) - 1

    def observe(
        self,
        k_drafted: int,
        n_accepted: int,
        draft_confidences: Sequence[float] | None = None,
    ) -> None:
        """Update per-position EMA acceptance rates (and optional Sequential Temperature Scaling)."""
        k = max(0, int(k_drafted))
        n_acc = max(0, min(k, int(n_accepted)))
        if k == 0:
            return

        self.observations += 1
        decay = self.ema_decay
        reached = min(k, n_acc + 1)
        if reached > len(self._pos_accept_ema):
            fill = self._pos_accept_ema[-1] if self._pos_accept_ema else self.init_accept_prob
            while len(self._pos_accept_ema) < reached:
                self._pos_accept_ema.append(fill)
                self._pos_observed.append(False)

        log_t = math.log(self.temperature)
        for j in range(reached):
            outcome = 1.0 if j < n_acc else 0.0
            self._pos_accept_ema[j] = decay * self._pos_accept_ema[j] + (1.0 - decay) * outcome
            self._pos_observed[j] = True

            if self.use_temp_scaling and draft_confidences is not None and j < len(draft_confidences):
                c = min(1.0 - 1e-6, max(1e-6, float(draft_confidences[j])))
                logit = math.log(c / (1.0 - c))
                z = max(-40.0, min(40.0, logit / math.exp(log_t)))
                p_cal = 1.0 / (1.0 + math.exp(-z))
                grad_log_t = (outcome - p_cal) * z
                log_t = max(math.log(0.1), min(math.log(10.0), log_t - self.temp_lr * grad_log_t))

        if self.use_temp_scaling:
            self.temperature = math.exp(log_t)


@dataclass(slots=True)
class SpeculativeConfig:
    """Configuration for SpeculativeDecoder."""

    mode: str = "auto"  # "suffix", "mtp", "dflash2", "hybrid", or "auto"
    max_draft_tokens: int = 7
    mtp_draft_tokens: int = 3
    max_verify_len: int = 8
    suffix_alpha: float = 1.5
    suffix_min_match_len: int = 2
    suffix_max_ngram: int = 32
    suffix_session_memory: bool = True
    # Dynamic EMA tau guard: backs off to K=0 on high-entropy streams and probes periodically.
    enable_tau_guard: bool = True
    ema_decay: float = 0.75
    min_tau: float = 0.4
    probe_interval: int = 8
    # Opt-in relaxed verification strictly inside <think>...</think> reasoning blocks.
    relaxed_thinking: bool = False
    relaxed_topk: int = 10
    relaxed_delta: float = 0.6
    think_open_tag: str = "<think>"
    think_close_tag: str = "</think>"
    think_open_token_ids: tuple[int, ...] | None = None
    think_close_token_ids: tuple[int, ...] | None = None
    valid_vocab_size: int | None = None
    pre_norm_hidden: bool = False
    dflash2_block_size: int = 4
    batch_spec_threshold: float = 0.0
    batch_spec_min: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("suffix", "mtp", "dflash2", "hybrid", "auto"):
            raise ValueError(
                f"unsupported speculative mode {self.mode!r}; "
                "expected 'suffix', 'mtp', 'dflash2', 'hybrid', or 'auto'"
            )
        if self.max_verify_len < 2:
            raise ValueError(f"max_verify_len must be >= 2, got {self.max_verify_len}")
        if self.max_draft_tokens < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {self.max_draft_tokens}")
        if self.mtp_draft_tokens < 1:
            raise ValueError(f"mtp_draft_tokens must be >= 1, got {self.mtp_draft_tokens}")
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}")
        if self.probe_interval < 1:
            raise ValueError(f"probe_interval must be >= 1, got {self.probe_interval}")
        if self.relaxed_topk < 1:
            raise ValueError(f"relaxed_topk must be >= 1, got {self.relaxed_topk}")
        if not (0.0 <= self.batch_spec_threshold <= 1.0):
            raise ValueError(
                f"batch_spec_threshold must be in [0.0, 1.0], got {self.batch_spec_threshold}"
            )
        if self.batch_spec_min < 1:
            raise ValueError(f"batch_spec_min must be >= 1, got {self.batch_spec_min}")


@dataclass(slots=True)
class SpeculativeStats:
    """Telemetry for a single speculative decoding generation run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    draft_steps: int = 0
    verify_steps: int = 0
    total_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    suffix_draft_steps: int = 0
    mtp_draft_steps: int = 0
    dflash2_draft_steps: int = 0
    tau_guard_skips: int = 0
    relaxed_accepts: int = 0
    elapsed_sec: float = 0.0
    ema_tau: float = 0.0
    kv_compression_ratio: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def mean_accepted_tokens(self) -> float:
        return self.total_accepted_tokens / self.draft_steps if self.draft_steps > 0 else 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted_tokens / self.total_draft_tokens if self.total_draft_tokens > 0 else 0.0

    @property
    def tok_per_sec(self) -> float:
        if self.completion_tokens <= 0:
            return 0.0
        return self.completion_tokens / max(1e-9, self.elapsed_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "draft_steps": self.draft_steps,
            "verify_steps": self.verify_steps,
            "total_draft_tokens": self.total_draft_tokens,
            "total_accepted_tokens": self.total_accepted_tokens,
            "mean_accepted_tokens": self.mean_accepted_tokens,
            "acceptance_rate": self.acceptance_rate,
            "suffix_draft_steps": self.suffix_draft_steps,
            "mtp_draft_steps": self.mtp_draft_steps,
            "dflash2_draft_steps": self.dflash2_draft_steps,
            "tau_guard_skips": self.tau_guard_skips,
            "relaxed_accepts": self.relaxed_accepts,
            "ema_tau": self.ema_tau,
            "elapsed_sec": self.elapsed_sec,
            "tok_per_sec": self.tok_per_sec,
            "kv_compression_ratio": self.kv_compression_ratio,
        }


@dataclass(slots=True)
class SpeculativeChunk:
    """Streaming output chunk compatible with mate.server.StreamChunk."""

    text: str
    token_ids: tuple[int, ...] = ()
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tok_per_sec: float = 0.0
    kv_compression_ratio: float = 0.0
    stats: SpeculativeStats | None = None


class _ThinkStateTracker:
    """Tracks whether the active generation position is inside <think>...</think>."""

    def __init__(
        self,
        tokenizer: Any,
        open_tag: str,
        close_tag: str,
        open_token_ids: tuple[int, ...] | None,
        close_token_ids: tuple[int, ...] | None,
        prompt_text: str,
        prompt_ids: Sequence[int],
    ) -> None:
        self._tokenizer = tokenizer
        self._open_tag = open_tag
        self._close_tag = close_tag
        self._open_ids = set(open_token_ids) if open_token_ids is not None else set()
        self._close_ids = set(close_token_ids) if close_token_ids is not None else set()
        self._token_id_mode = bool(self._open_ids or self._close_ids)
        self._tail_keep = max(0, max(len(open_tag), len(close_tag)) - 1)
        self._tail = ""
        self._detok = (
            _IncrementalDetokenizer(tokenizer, skip_special_tokens=False)
            if (tokenizer is not None and not self._token_id_mode)
            else None
        )
        self.in_think = False

        if self._token_id_mode:
            for tid in prompt_ids:
                self._apply_token_id(int(tid))
        elif prompt_text:
            self._update_from_text(prompt_text)

    def _apply_token_id(self, tid: int) -> None:
        if tid in self._open_ids:
            self.in_think = True
        elif tid in self._close_ids:
            self.in_think = False

    def _update_from_text(self, text: str) -> None:
        if not text:
            return
        buf = self._tail + text
        open_pos = buf.rfind(self._open_tag) if self._open_tag else -1
        close_pos = buf.rfind(self._close_tag) if self._close_tag else -1
        if open_pos >= 0 or close_pos >= 0:
            if open_pos > close_pos:
                self.in_think = True
                start = open_pos + 1
            else:
                self.in_think = False
                start = close_pos + 1
            self._tail = buf[max(start, len(buf) - self._tail_keep) :] if self._tail_keep > 0 else ""
        elif self._tail_keep > 0:
            self._tail = buf[-self._tail_keep :]
        else:
            self._tail = ""

    def advance(self, token_id: int) -> None:
        tid = int(token_id)
        if self._token_id_mode:
            self._apply_token_id(tid)
            return
        if self._detok is None:
            return
        delta = self._detok.step(tid)
        if delta:
            self._update_from_text(delta)


def _check_relaxed_accept(
    target_logits: torch.Tensor,
    draft_token: int,
    topk: int,
    delta: float,
    temperature: float,
    valid_vocab_size: int | None,
) -> bool:
    temp = float(temperature) if temperature > 0.0 else 1.0
    probs = _logits_to_probs(target_logits, temperature=temp, top_p=1.0, valid_vocab_size=valid_vocab_size)
    k = min(topk, int(probs.shape[0]))
    top_vals, top_idx = torch.topk(probs, k=k, largest=True, sorted=True)
    top1_prob = float(top_vals[0].item())
    draft_prob = float(probs[draft_token].item())
    if draft_prob < top1_prob - delta:
        return False
    return bool((top_idx == draft_token).any().item())


def _verify_draft_step(
    target_logits: torch.Tensor,
    draft_tokens: list[int],
    draft_dists: list[_DraftDistribution],
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None,
    rng: torch.Generator | None,
    relaxed_thinking: bool,
    relaxed_topk: int,
    relaxed_delta: float,
    think_tracker: _ThinkStateTracker | None,
) -> tuple[list[int], int, int, int]:
    """Verify k draft tokens against target_logits[0..k].

    Returns (accepted_tokens, next_token, n_accepted, relaxed_accepts).
    """
    k = len(draft_tokens)
    accepted: list[int] = []
    relaxed_accepts = 0
    vocab_size = int(target_logits.shape[-1])

    for i in range(k):
        logits_i = target_logits[i]
        d_tok = draft_tokens[i]
        in_think = bool(relaxed_thinking and think_tracker is not None and think_tracker.in_think)

        if temperature <= 0.0:
            masked_i = _mask_padding_logits(logits_i, valid_vocab_size)
            target_tok = int(torch.argmax(masked_i.detach().to(torch.float32)).item())
            if d_tok == target_tok:
                accepted.append(d_tok)
                if think_tracker is not None:
                    think_tracker.advance(d_tok)
                continue
            if in_think and _check_relaxed_accept(
                logits_i, d_tok, relaxed_topk, relaxed_delta, temperature, valid_vocab_size
            ):
                accepted.append(d_tok)
                relaxed_accepts += 1
                if think_tracker is not None:
                    think_tracker.advance(d_tok)
                continue
            if think_tracker is not None:
                think_tracker.advance(target_tok)
            return accepted, target_tok, i, relaxed_accepts

        # Stochastic exact Leviathan/Chen speculative rejection sampling.
        p = _logits_to_probs(logits_i, temperature, top_p, valid_vocab_size=valid_vocab_size)
        dist = draft_dists[i]
        p_d = float(p[d_tok].item()) if 0 <= d_tok < vocab_size else 0.0
        q_d = float(dist.prob_of_token)
        accept_prob = min(1.0, p_d / q_d) if q_d > 0.0 else 0.0
        r = float(torch.rand((), generator=rng).item())

        if r < accept_prob:
            accepted.append(d_tok)
            if think_tracker is not None:
                think_tracker.advance(d_tok)
            continue

        if in_think and _check_relaxed_accept(
            logits_i, d_tok, relaxed_topk, relaxed_delta, temperature, valid_vocab_size
        ):
            accepted.append(d_tok)
            relaxed_accepts += 1
            if think_tracker is not None:
                think_tracker.advance(d_tok)
            continue

        q_full = dist.to_full_probs(vocab_size, device=p.device)
        residual = torch.clamp(p - q_full, min=0.0)
        rsum = float(residual.sum().item())
        if rsum > 1e-12:
            correction = _sample_from_probs(residual / rsum, rng=rng)
        else:
            correction = _sample_from_probs(p, rng=rng)
        if think_tracker is not None:
            think_tracker.advance(correction)
        return accepted, correction, i, relaxed_accepts

    # All k draft tokens accepted: sample the bonus token from target_logits[k].
    bonus = _sample_with_generator(
        target_logits[k],
        temperature=temperature,
        top_p=top_p,
        valid_vocab_size=valid_vocab_size,
        rng=rng,
    )
    if think_tracker is not None:
        think_tracker.advance(bonus)
    return accepted, bonus, k, relaxed_accepts


class SpeculativeDecoder:
    """Lossless speculative decoder supporting SuffixDecoding, Native MTP, DFlash 2, and Hybrid modes."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any = None,
        config: SpeculativeConfig | None = None,
        *,
        suffix_speculator: SuffixSpeculator | None = None,
        mtp_drafter: NativeMTPDrafter | None = None,
        dflash2_drafter: DFlash2Drafter | None = None,
        bucket_scheduler: DSparkBucketScheduler | None = None,
        kv_cache_factory: Callable[[], Any] | None = None,
        use_isoquant_kv: bool = True,
        max_seq_len: int = 4096,
        kv_backend: str = "e8",
        e8_rate: str = "3.375",
        state_snapshot_fn: Callable[[], Any] | None = None,
        state_replay_fn: Callable[[Any, torch.Tensor], None] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SpeculativeConfig()
        self.use_isoquant_kv = use_isoquant_kv
        self.max_seq_len = max_seq_len
        self.kv_backend = kv_backend
        self.e8_rate = e8_rate
        self._kv_cache_factory = kv_cache_factory
        self.state_snapshot_fn = state_snapshot_fn
        self.state_replay_fn = state_replay_fn
        self.dflash2_drafter: DFlash2Drafter | None = dflash2_drafter
        self.bucket_scheduler: DSparkBucketScheduler | None = bucket_scheduler
        self.adaptive_gate = AdaptiveDraftGate(
            threshold=self.config.batch_spec_threshold,
            min_tokens=self.config.batch_spec_min,
        )
        self._lock = threading.Lock()

        self.suffix_speculator = suffix_speculator or SuffixSpeculator(
            min_match_len=self.config.suffix_min_match_len,
            max_ngram=self.config.suffix_max_ngram,
            max_verify_len=self.config.max_verify_len,
            enable_session_memory=self.config.suffix_session_memory,
        )

        if mtp_drafter is not None:
            self.mtp_drafter: NativeMTPDrafter | None = mtp_drafter
        elif self.config.mode in ("mtp", "hybrid", "auto"):
            self.mtp_drafter = NativeMTPDrafter.from_model(
                model,
                valid_vocab_size=self.config.valid_vocab_size,
                pre_norm_hidden=self.config.pre_norm_hidden,
            )
        else:
            self.mtp_drafter = None

        if self.config.mode == "mtp" and self.mtp_drafter is None:
            raise ValueError("mode='mtp' requires a NativeMTPDrafter or model with preserved MTP weights")
        if self.config.mode == "dflash2" and self.dflash2_drafter is None:
            raise ValueError("mode='dflash2' requires a DFlash2Drafter instance")

        if self.config.mode == "auto":
            if self.dflash2_drafter is not None or self.mtp_drafter is not None:
                self.active_mode = "hybrid"
            else:
                self.active_mode = "suffix"
        else:
            self.active_mode = self.config.mode

    @classmethod
    def from_engine(
        cls,
        engine: Any,
        config: SpeculativeConfig | None = None,
        **kwargs: Any,
    ) -> SpeculativeDecoder:
        """Wrap an existing MateEngine with speculative decoding using its KV cache setup."""
        kwargs.setdefault("kv_cache_factory", engine._make_kv_cache)
        kwargs.setdefault("use_isoquant_kv", engine.use_isoquant_kv)
        kwargs.setdefault("max_seq_len", engine.max_seq_len)
        kwargs.setdefault("kv_backend", engine.kv_backend)
        kwargs.setdefault("e8_rate", engine.e8_rate)
        return cls(model=engine.model, tokenizer=engine.tokenizer, config=config, **kwargs)

    def _make_kv_cache(self) -> Any:
        if self._kv_cache_factory is not None:
            return self._kv_cache_factory()
        if not self.use_isoquant_kv:
            return None
        return IsoQuantHFCache(
            max_seq_len=self.max_seq_len,
            backend=self.kv_backend,
            e8_rate=self.e8_rate,
            zero_copy_decode=False,
        )

    def _encode_prompt(self, prompt: str | Sequence[int] | torch.Tensor, device: torch.device) -> tuple[torch.Tensor, str]:
        if isinstance(prompt, torch.Tensor):
            ids = prompt.to(device=device, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            prompt_text = ""
            if self.tokenizer is not None:
                try:
                    prompt_text = self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
                except TypeError:
                    prompt_text = self.tokenizer.decode(ids[0].tolist())
            return ids, prompt_text
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("a tokenizer is required when prompt is a string")
            encoded = self.tokenizer(prompt, return_tensors="pt")
            return encoded["input_ids"].to(device=device, dtype=torch.long), prompt
        ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        prompt_text = ""
        if self.tokenizer is not None:
            try:
                prompt_text = self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            except TypeError:
                prompt_text = self.tokenizer.decode(ids[0].tolist())
        return ids, prompt_text

    def _propose_draft(
        self,
        context_ids: list[int],
        last_token_id: int,
        last_hidden: torch.Tensor | None,
        k_budget: int,
        temperature: float,
        top_p: float,
        rng: torch.Generator | None,
    ) -> tuple[list[int], list[_DraftDistribution], str]:
        if k_budget <= 0:
            return [], [], "none"

        cfg = self.config
        if self.active_mode in ("suffix", "hybrid"):
            suffix_draft = self.suffix_speculator.propose(
                context_ids,
                max_draft=k_budget,
                alpha=cfg.suffix_alpha,
            )
            if suffix_draft:
                dists = [
                    _DraftDistribution(token_id=tok, prob_of_token=1.0, is_point_mass=True)
                    for tok in suffix_draft
                ]
                return suffix_draft, dists, "suffix"

        if self.active_mode in ("dflash2", "hybrid") and self.dflash2_drafter is not None:
            dflash_k = min(k_budget, max(1, self.dflash2_drafter.config.block_size - 1))
            dflash_draft, dflash_dists = self.dflash2_drafter.propose_with_dists(
                last_token_id=last_token_id,
                target_features=None,
                k=dflash_k,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
            )
            if dflash_draft:
                if self.adaptive_gate.enabled and dflash_dists:
                    top1_probs = [_draft_dist_top1_prob(d) for d in dflash_dists]
                    keep_k = self.adaptive_gate.effective_length(top1_probs, max_k=len(dflash_draft))
                    dflash_draft = dflash_draft[:keep_k]
                    dflash_dists = dflash_dists[:keep_k]
                return dflash_draft, dflash_dists, "dflash2"

        if self.active_mode in ("mtp", "hybrid") and self.mtp_drafter is not None and last_hidden is not None:
            mtp_k = min(k_budget, cfg.mtp_draft_tokens)
            mtp_draft, mtp_dists = self.mtp_drafter.propose_with_dists(
                last_token_id=last_token_id,
                last_hidden=last_hidden,
                k=mtp_k,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                adaptive_gate=self.adaptive_gate,
            )
            if mtp_draft:
                return mtp_draft, mtp_dists, "mtp"

        return [], [], "none"

    @staticmethod
    def _slice_output_features(out: Any, tail_len: int | None = None) -> Any:
        h_states = getattr(out, "hidden_states", None)
        if h_states is not None:
            if tail_len is None:
                return h_states
            return tuple(h[:, -tail_len:, :] for h in h_states)
        last_h = _extract_last_hidden(out)
        if last_h is not None and tail_len is not None:
            return last_h[:, -tail_len:, :]
        return last_h

    def stream_generate(
        self,
        prompt: str | Sequence[int] | torch.Tensor,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        kv_cache: Any = None,
        seed: int | None = None,
        commit_session: bool = True,
    ) -> Iterator[SpeculativeChunk]:
        if isinstance(stop, str):
            stop_seqs = [stop] if stop else []
        elif stop:
            stop_seqs = [s for s in stop if s]
        else:
            stop_seqs = []

        device = _infer_model_device(self.model)
        input_ids, prompt_text = self._encode_prompt(prompt, device=device)
        prompt_list = [int(t) for t in input_ids[0].tolist()]
        prompt_tokens = len(prompt_list)

        if max_tokens <= 0:
            stats = SpeculativeStats(prompt_tokens=prompt_tokens, completion_tokens=0)
            yield SpeculativeChunk(
                text="",
                finish_reason="length",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                stats=stats,
            )
            return

        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        cfg = self.config
        use_dflash2 = self.active_mode in ("dflash2", "hybrid") and self.dflash2_drafter is not None
        use_mtp = self.active_mode in ("mtp", "hybrid") and self.mtp_drafter is not None
        need_hidden = use_mtp or use_dflash2
        use_pre_norm_hook = bool(
            use_mtp
            and self.mtp_drafter is not None
            and getattr(self.mtp_drafter, "pre_norm_hidden", False)
            and hasattr(self.mtp_drafter, "tap_pre_norm_hidden")
        )
        from ._sampling import _collect_eos_ids

        eos_id = _collect_eos_ids(self.tokenizer, getattr(self, "model", None))
        holdback = max((len(s) - 1 for s in stop_seqs), default=0)

        def _run_target(ids: torch.Tensor, kv: Any) -> Any:
            if use_pre_norm_hook and self.mtp_drafter is not None:
                with self.mtp_drafter.tap_pre_norm_hidden(self.model):
                    return _spec_forward_step(self.model, ids, kv, output_hidden_states=need_hidden)
            return _spec_forward_step(self.model, ids, kv, output_hidden_states=need_hidden)

        def _extract_mtp_hidden(out_obj: Any) -> torch.Tensor | None:
            if use_mtp and self.mtp_drafter is not None and hasattr(self.mtp_drafter, "extract_hidden"):
                return self.mtp_drafter.extract_hidden(out_obj)
            return _extract_last_hidden(out_obj)

        with self._lock:
            cache = kv_cache if kv_cache is not None else self._make_kv_cache()
            stats = SpeculativeStats(prompt_tokens=prompt_tokens)
            self.suffix_speculator.reset_request(commit_to_session=False)
            self.suffix_speculator.update(prompt_list)
            if use_dflash2 and self.dflash2_drafter is not None:
                self.dflash2_drafter.reset()
            if use_mtp and self.mtp_drafter is not None and hasattr(self.mtp_drafter, "reset"):
                self.mtp_drafter.reset()

            think_tracker: _ThinkStateTracker | None = None
            if cfg.relaxed_thinking:
                think_tracker = _ThinkStateTracker(
                    tokenizer=self.tokenizer,
                    open_tag=cfg.think_open_tag,
                    close_tag=cfg.think_close_tag,
                    open_token_ids=cfg.think_open_token_ids,
                    close_token_ids=cfg.think_close_token_ids,
                    prompt_text=prompt_text,
                    prompt_ids=prompt_list,
                )

            t0 = time.perf_counter()
            with torch.no_grad():
                out = _run_target(input_ids, cache)

            past_kv = cache if cache is not None else _extract_past_kv(out)
            if use_dflash2 and self.dflash2_drafter is not None:
                prefill_feats = self._slice_output_features(out, tail_len=None)
                if prefill_feats is not None:
                    self.dflash2_drafter.ingest_target_features(prefill_feats)

            cur_ids = input_ids
            generated_ids: list[int] = []
            context_ids: list[int] = list(prompt_list)
            detok = (
                _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
                if self.tokenizer is not None
                else None
            )
            pending_text = ""
            stopped_by_seq = False
            finish_reason = "length"

            # Emit first token from prefill logits.
            first_tok = _sample_with_generator(
                out.logits[0, -1, :],
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=cfg.valid_vocab_size,
                rng=rng,
            )
            if think_tracker is not None:
                think_tracker.advance(first_tok)

            unemitted_tids: list[int] = []

            def _commit_and_yield(new_tokens: list[int]) -> tuple[list[SpeculativeChunk], bool, int]:
                nonlocal pending_text, stopped_by_seq, finish_reason
                chunks: list[SpeculativeChunk] = []
                stopped = False
                committed: list[int] = []

                for tok in new_tokens:
                    if _is_eos(tok, eos_id):
                        finish_reason = "stop"
                        stopped = True
                        break
                    generated_ids.append(tok)
                    context_ids.append(tok)
                    committed.append(tok)
                    unemitted_tids.append(tok)

                    if detok is not None:
                        piece = detok.step(tok)
                        if piece:
                            pending_text += piece
                        if stop_seqs:
                            hits = [pending_text.find(s) for s in stop_seqs if s in pending_text]
                            if hits:
                                clipped = pending_text[: min(hits)]
                                if clipped or unemitted_tids:
                                    chunks.append(SpeculativeChunk(text=clipped, token_ids=tuple(unemitted_tids)))
                                    unemitted_tids.clear()
                                pending_text = ""
                                finish_reason = "stop"
                                stopped_by_seq = True
                                stopped = True
                                break
                            if len(pending_text) > holdback:
                                emit_len = len(pending_text) - holdback
                                delta = pending_text[:emit_len]
                                pending_text = pending_text[emit_len:]
                                chunks.append(SpeculativeChunk(text=delta, token_ids=tuple(unemitted_tids)))
                                unemitted_tids.clear()
                        elif pending_text:
                            chunks.append(SpeculativeChunk(text=pending_text, token_ids=tuple(unemitted_tids)))
                            unemitted_tids.clear()
                            pending_text = ""
                    else:
                        chunks.append(SpeculativeChunk(text="", token_ids=tuple(unemitted_tids)))
                        unemitted_tids.clear()

                    if len(generated_ids) >= max_tokens:
                        stopped = True
                        break

                if committed:
                    self.suffix_speculator.update(committed)
                return chunks, stopped, len(committed)

            init_chunks, done, _ = _commit_and_yield([first_tok])
            for ch in init_chunks:
                yield ch

            pending_tok = first_tok
            pending_hidden = _extract_mtp_hidden(out)
            if pending_hidden is not None:
                pending_hidden = pending_hidden[:, -1:, :]

            max_k_cap = min(cfg.max_draft_tokens, cfg.max_verify_len - 1)
            dynamic_k = max_k_cap
            ema_tau = 1.0
            steps_since_probe = 0

            while not done and len(generated_ids) < max_tokens:
                remaining = max_tokens - len(generated_ids)
                step_k = min(max_k_cap, remaining - 1)

                # Enforce KV cache capacity so speculative tails cannot overflow max_seq_len.
                kv_len_before = _get_cache_seq_len(past_kv)
                max_cache_len = _get_cache_max_len(past_kv)
                if max_cache_len is not None:
                    room = max_cache_len - kv_len_before - 1
                    step_k = min(step_k, max(0, room))

                # Optional DSpark bucket scheduler overrides verify width M = step_k + 1.
                if self.bucket_scheduler is not None and step_k > 0:
                    sched_k = self.bucket_scheduler.select_draft_k(max_verify_len=step_k + 1)
                    step_k = min(step_k, max(0, sched_k))

                # Dynamic EMA tau guard: back off to K=0 when drafter yields too few accepts.
                is_probe = False
                if cfg.enable_tau_guard and step_k > 0:
                    if dynamic_k <= 0:
                        steps_since_probe += 1
                        if steps_since_probe >= cfg.probe_interval:
                            step_k = 1
                            steps_since_probe = 0
                            is_probe = True
                        else:
                            step_k = 0
                            stats.tau_guard_skips += 1
                    else:
                        step_k = min(step_k, dynamic_k)

                mtp_kv_before = (
                    self.mtp_drafter.kv_seq_len
                    if (use_mtp and self.mtp_drafter is not None and hasattr(self.mtp_drafter, "kv_seq_len"))
                    else 0
                )

                draft_tokens, draft_dists, source = self._propose_draft(
                    context_ids=context_ids,
                    last_token_id=pending_tok,
                    last_hidden=pending_hidden,
                    k_budget=step_k,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )

                if not draft_tokens:
                    # Standard M=1 target step.
                    step_ids = torch.tensor([[pending_tok]], dtype=torch.long, device=device)
                    with torch.no_grad():
                        if past_kv is not None:
                            out = _run_target(step_ids, past_kv)
                            if cache is None:
                                past_kv = _extract_past_kv(out)
                        else:
                            cur_ids = torch.cat([cur_ids, step_ids], dim=1)
                            out = _run_target(cur_ids, None)
                    stats.verify_steps += 1
                    if use_dflash2 and self.dflash2_drafter is not None:
                        step_feats = self._slice_output_features(out, tail_len=1)
                        if step_feats is not None:
                            self.dflash2_drafter.ingest_target_features(step_feats)
                    next_tok = _sample_with_generator(
                        out.logits[0, -1, :],
                        temperature=temperature,
                        top_p=top_p,
                        valid_vocab_size=cfg.valid_vocab_size,
                        rng=rng,
                    )
                    if think_tracker is not None:
                        think_tracker.advance(next_tok)
                    step_chunks, done, _ = _commit_and_yield([next_tok])
                    for ch in step_chunks:
                        yield ch
                    pending_tok = next_tok
                    pending_hidden = _extract_mtp_hidden(out)
                    if pending_hidden is not None:
                        pending_hidden = pending_hidden[:, -1:, :]
                    continue

                # Multi-token speculative verification pass (M = k + 1 <= max_verify_len).
                k = len(draft_tokens)
                saved_state = self.state_snapshot_fn() if self.state_snapshot_fn is not None else None
                verify_ids = torch.tensor([[pending_tok, *draft_tokens]], dtype=torch.long, device=device)

                with torch.no_grad():
                    if past_kv is not None:
                        out = _run_target(verify_ids, past_kv)
                        if cache is None:
                            past_kv = _extract_past_kv(out)
                    else:
                        full_verify = torch.cat([cur_ids, verify_ids], dim=1)
                        out = _run_target(full_verify, None)

                stats.verify_steps += 1
                stats.draft_steps += 1
                stats.total_draft_tokens += k
                if source == "suffix":
                    stats.suffix_draft_steps += 1
                elif source == "mtp":
                    stats.mtp_draft_steps += 1
                elif source == "dflash2":
                    stats.dflash2_draft_steps += 1

                verify_logits = out.logits[0, -(k + 1) :, :]
                accepted, next_tok, n_accepted, relaxed_n = _verify_draft_step(
                    target_logits=verify_logits,
                    draft_tokens=draft_tokens,
                    draft_dists=draft_dists,
                    temperature=temperature,
                    top_p=top_p,
                    valid_vocab_size=cfg.valid_vocab_size,
                    rng=rng,
                    relaxed_thinking=cfg.relaxed_thinking,
                    relaxed_topk=cfg.relaxed_topk,
                    relaxed_delta=cfg.relaxed_delta,
                    think_tracker=think_tracker,
                )

                stats.total_accepted_tokens += n_accepted
                stats.relaxed_accepts += relaxed_n

                step_emitted = [*accepted, next_tok]
                step_chunks, done, n_committed = _commit_and_yield(step_emitted)

                # Roll back rejected (or post-EOS) draft positions from KV cache in O(1).
                kept_drafts = min(n_accepted, max(0, n_committed - 1)) if done else n_accepted
                target_kv_len = kv_len_before + 1 + kept_drafts
                if past_kv is not None:
                    if kept_drafts < k:
                        past_kv = _crop_kv_cache(past_kv, target_kv_len)
                else:
                    cur_ids = torch.cat([cur_ids, verify_ids[:, : 1 + kept_drafts]], dim=1)

                if use_dflash2 and self.dflash2_drafter is not None:
                    verify_feats = self._slice_output_features(out, tail_len=k + 1)
                    if verify_feats is not None:
                        self.dflash2_drafter.ingest_target_features(verify_feats)
                        self.dflash2_drafter.on_accept(kept_drafts, total_verified=k + 1)

                if (
                    source == "mtp"
                    and use_mtp
                    and self.mtp_drafter is not None
                    and getattr(self.mtp_drafter, "has_kv_cache", False)
                    and hasattr(self.mtp_drafter, "crop")
                ):
                    self.mtp_drafter.crop(mtp_kv_before + kept_drafts)

                if self.bucket_scheduler is not None:
                    self.bucket_scheduler.observe(k, n_accepted)

                if kept_drafts < k and self.state_replay_fn is not None and saved_state is not None:
                    self.state_replay_fn(saved_state, verify_ids[:, : 1 + kept_drafts])

                # Update EMA tau guard.
                ema_tau = cfg.ema_decay * ema_tau + (1.0 - cfg.ema_decay) * float(n_accepted)
                if cfg.enable_tau_guard:
                    if is_probe:
                        if n_accepted >= 1:
                            ema_tau = max(ema_tau, cfg.min_tau)
                            dynamic_k = min(max_k_cap, max(1, n_accepted + 1))
                        else:
                            dynamic_k = 0
                    elif ema_tau < cfg.min_tau:
                        if ema_tau < 0.5 * cfg.min_tau:
                            dynamic_k = 0
                        else:
                            dynamic_k = max(0, dynamic_k // 2)
                    else:
                        dynamic_k = min(max_k_cap, max(1, dynamic_k + 1))
                stats.ema_tau = ema_tau

                for ch in step_chunks:
                    yield ch

                pending_tok = next_tok
                raw_h = _extract_mtp_hidden(out)
                if raw_h is not None:
                    verify_h = raw_h[:, -(k + 1) :, :]
                    pending_hidden = verify_h[:, n_accepted : n_accepted + 1, :]
                else:
                    pending_hidden = None

            if detok is not None and not stopped_by_seq:
                flushed = detok.flush()
                if flushed:
                    pending_text += flushed
                if stop_seqs and pending_text:
                    hits = [pending_text.find(s) for s in stop_seqs if s in pending_text]
                    if hits:
                        pending_text = pending_text[: min(hits)]
                        finish_reason = "stop"
                if pending_text or unemitted_tids:
                    yield SpeculativeChunk(text=pending_text, token_ids=tuple(unemitted_tids))
                    unemitted_tids.clear()
                    pending_text = ""
            elif unemitted_tids:
                yield SpeculativeChunk(text="", token_ids=tuple(unemitted_tids))
                unemitted_tids.clear()

            elapsed = max(1e-9, time.perf_counter() - t0)
            stats.completion_tokens = len(generated_ids)
            stats.elapsed_sec = elapsed
            stats.ema_tau = ema_tau if stats.draft_steps > 0 else 0.0
            if cache is not None and hasattr(cache, "memory_stats"):
                stats.kv_compression_ratio = float(cache.memory_stats().get("compression_ratio", 1.0))
            else:
                stats.kv_compression_ratio = 1.0

            if commit_session and cfg.suffix_session_memory:
                self.suffix_speculator.reset_request(commit_to_session=True)

            yield SpeculativeChunk(
                text="",
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=stats.completion_tokens,
                tok_per_sec=stats.tok_per_sec,
                kv_compression_ratio=stats.kv_compression_ratio,
                stats=stats,
            )

    def generate(
        self,
        prompt: str | Sequence[int] | torch.Tensor,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        kv_cache: Any = None,
        seed: int | None = None,
        commit_session: bool = True,
    ) -> dict[str, Any]:
        parts: list[str] = []
        token_ids: list[int] = []
        last: SpeculativeChunk | None = None
        for chunk in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            kv_cache=kv_cache,
            seed=seed,
            commit_session=commit_session,
        ):
            if chunk.text:
                parts.append(chunk.text)
            if chunk.token_ids:
                token_ids.extend(chunk.token_ids)
            last = chunk

        assert last is not None and last.stats is not None
        stats = last.stats
        return {
            "text": "".join(parts),
            "token_ids": token_ids,
            "finish_reason": last.finish_reason or "stop",
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "total_tokens": stats.total_tokens,
            "tok_per_sec": stats.tok_per_sec,
            "kv_compression_ratio": stats.kv_compression_ratio,
            "mean_accepted_tokens": stats.mean_accepted_tokens,
            "acceptance_rate": stats.acceptance_rate,
            "draft_steps": stats.draft_steps,
            "verify_steps": stats.verify_steps,
            "stats": stats,
        }


# DICE Synchronized RNG (2611.27891), GaaD Zero-Logit Grammar Drafter
# (2611.28349), CopyLoop Training-Free Looped Speculator (2610.38822),
# and Unified EngineStepBackend + SpeculatorProtocol Driver.


def _dice_splitmix64_scalar(seed: int, idx: int) -> float:
    """Deterministic SplitMix64 uniform draw in (0, 1), matching gdn_dice_u01 in mate_gdn.cu."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    z = ((idx + seed) & mask64) ^ 0x517CC1B727220A95
    z = ((z ^ (z >> 30)) * 0x1CE4E5B958476D1D) & mask64
    z = ((z ^ (z >> 27)) * 0x2545F4914F6CDD1D) & mask64
    z = z ^ (z >> 31)
    return ((z & 0xFFFFFF) + 0.5) * (1.0 / 16777216.0)


def _dice_splitmix64_vec(seed: int, n: int, device: torch.device) -> torch.Tensor:
    """Vectorized SplitMix64 uniform draws in (0, 1) of length n (CPU & CUDA bit-identical)."""
    idx = torch.arange(n, dtype=torch.int64, device=device)
    z = (idx + int(seed)) ^ 0x517CC1B727220A95
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * 0x1CE4E5B958476D1D
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * 0x2545F4914F6CDD1D
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    mant = (z & 0xFFFFFF).to(torch.float32)
    return (mant + 0.5) * (1.0 / 16777216.0)


class DICESampler:
    """DICE synchronized-RNG speculative sampler (2611.27891).

    Pre-samples deterministic per-position (seed_k, u_k) draws shared between
    drafter and verifier. Under Gumbel-Max coupling, both drafter and verifier
    evaluate argmax_v(log p(v) + g_v(seed_k)), guaranteeing an exact unbiased
    target distribution at any T > 0 with zero drafter retraining.
    """

    def __init__(self, base_seed: int = 42) -> None:
        self.base_seed = int(base_seed)
        self._step_counter = 0

    def reset(self, base_seed: int | None = None) -> None:
        if base_seed is not None:
            self.base_seed = int(base_seed)
        self._step_counter = 0

    def next_seeds(self, n_positions: int) -> tuple[list[int], list[float]]:
        """Pre-sample synchronized (seed_k, u_k) pairs for the next n_positions tokens."""
        seeds, u_draws = self.pre_sample(n_positions, start_step=self._step_counter)
        self._step_counter += max(0, int(n_positions))
        return seeds, u_draws

    def pre_sample(
        self,
        n_positions: int,
        start_step: int = 0,
    ) -> tuple[list[int], list[float]]:
        """Derive deterministic per-position (seed_k, u_k) draws without mutating internal counter."""
        mask63 = 0x7FFFFFFFFFFFFFFF
        seeds: list[int] = []
        u_draws: list[float] = []
        for k in range(max(0, int(n_positions))):
            pos = int(start_step) + k
            raw = ((self.base_seed + 1) * 0x1CE4E5B958476D1D + (pos + 1) * 0x2545F4914F6CDD1D) & mask63
            raw = (raw ^ (raw >> 29)) & mask63
            seeds.append(int(raw))
            u_draws.append(_dice_splitmix64_scalar(raw, -1))
        return seeds, u_draws

    def sample_from_probs(self, probs: torch.Tensor, seed: int) -> int:
        """Exact Gumbel-Max draw from probability vector probs [V] using synchronized seed."""
        p = probs.detach().to(dtype=torch.float32)
        vocab = int(p.shape[-1])
        u = _dice_splitmix64_vec(int(seed), vocab, p.device)
        g = -torch.log(-torch.log(u))
        scores = torch.where(p > 1e-30, torch.log(p.clamp_min(1e-30)) + g, -1e30 + g)
        return int(torch.argmax(scores).item())

    def sample_from_logits(
        self,
        logits: torch.Tensor,
        seed: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        valid_vocab_size: int | None = None,
    ) -> int:
        """Sample token from logits [V] with synchronized Gumbel-Max noise (exact target distribution)."""
        masked = _mask_padding_logits(logits.detach().to(dtype=torch.float32), valid_vocab_size)
        if temperature <= 0.0:
            return int(torch.argmax(masked).item())
        if 0.0 < top_p < 1.0:
            probs = _logits_to_probs(masked, temperature=temperature, top_p=top_p)
            return self.sample_from_probs(probs, seed)
        vocab = int(masked.shape[-1])
        u = _dice_splitmix64_vec(int(seed), vocab, masked.device)
        g = -torch.log(-torch.log(u))
        return int(torch.argmax(masked / float(temperature) + g).item())

    def verify_synchronized(
        self,
        target_logits: torch.Tensor,
        draft_tokens: Sequence[int],
        seeds: Sequence[int],
        temperature: float = 1.0,
        top_p: float = 1.0,
        valid_vocab_size: int | None = None,
    ) -> tuple[list[int], int, int]:
        """Exact Gumbel-Max synchronized verification.

        target_logits has shape [k + 1, V]. Returns (accepted_tokens, bonus_token, n_accepted).
        Because every emitted token equals y_i = GumbelMax(p_i, seed_i), the marginal
        distribution at every position is provably identical to p_i.
        """
        k = len(draft_tokens)
        if int(target_logits.shape[0]) < k + 1:
            raise ValueError(
                f"target_logits length ({target_logits.shape[0]}) must be >= k + 1 ({k + 1})"
            )
        if len(seeds) < k + 1:
            extra_seeds, _ = self.pre_sample(k + 1 - len(seeds), start_step=self._step_counter + len(seeds))
            use_seeds = list(seeds) + extra_seeds
        else:
            use_seeds = list(seeds)

        accepted: list[int] = []
        for i in range(k):
            y_i = self.sample_from_logits(
                target_logits[i],
                seed=use_seeds[i],
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=valid_vocab_size,
            )
            if int(draft_tokens[i]) == y_i:
                accepted.append(y_i)
            else:
                return accepted, y_i, len(accepted)

        bonus = self.sample_from_logits(
            target_logits[k],
            seed=use_seeds[k],
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=valid_vocab_size,
        )
        return accepted, bonus, k

    def verify_coupled_rejection(
        self,
        target_probs: torch.Tensor,
        draft_tokens: Sequence[int],
        draft_probs: torch.Tensor,
        seeds: Sequence[int],
        u_draws: Sequence[float] | None = None,
    ) -> tuple[list[int], int, int]:
        """Exact maximal Leviathan/Chen rejection coupling using synchronized (seed_k, u_k)."""
        k = len(draft_tokens)
        p = target_probs.detach().to(dtype=torch.float32)
        q = draft_probs.detach().to(dtype=torch.float32)
        accepted: list[int] = []
        for i in range(k):
            d_i = int(draft_tokens[i])
            p_d = float(p[i, d_i].item())
            q_d = float(q[i, d_i].item())
            u_i = float(u_draws[i]) if u_draws is not None else _dice_splitmix64_scalar(int(seeds[i]), -1)
            if q_d > 0.0 and (u_i * q_d < p_d):
                accepted.append(d_i)
            else:
                res = torch.clamp(p[i] - q[i], min=0.0)
                rsum = float(res.sum().item())
                dist = (res / rsum) if rsum > 1e-12 else (p[i] / p[i].sum().clamp_min(1e-12))
                bonus = self.sample_from_probs(dist, int(seeds[i]) ^ 0x4B1D3F5A7C9E2013)
                return accepted, bonus, len(accepted)
        p_bonus = p[k] / p[k].sum().clamp_min(1e-12)
        bonus_seed = int(seeds[k]) if len(seeds) > k else (int(seeds[-1]) ^ 0x3A5C7E91B2D4F608 if seeds else 1)
        bonus = self.sample_from_probs(p_bonus, bonus_seed)
        return accepted, bonus, k


# GaaD: Grammar-as-a-Drafter (2611.28349)

_JSON_STRING_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-./:+=@!?()[]"
)
_DIGIT_CHARS = "0123456789"


class _CharDFABuilder:
    """Lightweight deterministic character-level automaton builder for JSON Schema / regex."""

    def __init__(self) -> None:
        self.transitions: dict[int, dict[str, int]] = {0: {}}
        self.accept_states: set[int] = set()
        self._next_id = 1

    def new_state(self) -> int:
        s = self._next_id
        self._next_id += 1
        self.transitions[s] = {}
        return s

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        self.transitions.setdefault(src, {})[ch] = dst

    def add_literal(self, start: int, text: str, end: int | None = None) -> int:
        cur = start
        n = len(text)
        for i, ch in enumerate(text):
            existing = self.transitions.setdefault(cur, {}).get(ch)
            if existing is not None and (i < n - 1 or end is None):
                cur = existing
            else:
                nxt = end if (i == n - 1 and end is not None) else self.new_state()
                self.add_edge(cur, ch, nxt)
                cur = nxt
        return cur

    def add_trie(self, start: int, words: Sequence[str], end: int) -> None:
        """Insert a finite set of words into the DFA deterministically leading to end."""
        for word in words:
            if not word:
                continue
            cur = start
            for i, ch in enumerate(word):
                if i == len(word) - 1:
                    self.add_edge(cur, ch, end)
                else:
                    nxt = self.transitions.setdefault(cur, {}).get(ch)
                    if nxt is None or nxt == end:
                        nxt = self.new_state()
                        self.add_edge(cur, ch, nxt)
                    cur = nxt

    def compile_json_schema(
        self,
        schema: Mapping[str, Any],
        start: int,
        end: int,
        *,
        follow_char: str | None = None,
        follow_target: int | None = None,
        max_string_len: int = 32,
        max_num_digits: int = 8,
        max_array_len: int = 4,
    ) -> None:
        """Compile a JSON Schema subset into deterministic character DFA edges."""
        if "const" in schema:
            lit = json.dumps(schema["const"], separators=(",", ":"))
            cur = self.add_literal(start, lit, end if follow_char is None else None)
            if follow_char is not None and follow_target is not None:
                self.add_edge(cur, follow_char, follow_target)
            return

        if "enum" in schema:
            lits = [json.dumps(v, separators=(",", ":")) for v in schema["enum"]]
            if len(lits) == 1:
                cur = self.add_literal(start, lits[0], end if follow_char is None else None)
                if follow_char is not None and follow_target is not None:
                    self.add_edge(cur, follow_char, follow_target)
            else:
                mid = end if follow_char is None else self.new_state()
                self.add_trie(start, lits, mid)
                if follow_char is not None and follow_target is not None:
                    self.add_edge(mid, follow_char, follow_target)
            return

        stype = str(schema.get("type", "string"))

        if stype == "null":
            cur = self.add_literal(start, "null", end if follow_char is None else None)
            if follow_char is not None and follow_target is not None:
                self.add_edge(cur, follow_char, follow_target)
            return

        if stype == "boolean":
            mid = end if follow_char is None else self.new_state()
            self.add_trie(start, ("true", "false"), mid)
            if follow_char is not None and follow_target is not None:
                self.add_edge(mid, follow_char, follow_target)
            return

        if stype == "string":
            open_q = self.new_state()
            self.add_edge(start, '"', open_q)
            close_target = end if follow_char is None else self.new_state()
            # Bounded chain of string body states to prevent unbounded generation.
            steps = max(1, int(max_string_len))
            cur = open_q
            for step_i in range(steps):
                if step_i > 0:
                    self.add_edge(cur, '"', close_target)
                nxt = self.new_state() if step_i < steps - 1 else None
                if nxt is not None:
                    for ch in _JSON_STRING_CHARS:
                        self.add_edge(cur, ch, nxt)
                    cur = nxt
                else:
                    self.add_edge(cur, '"', close_target)
            if follow_char is not None and follow_target is not None:
                self.add_edge(close_target, follow_char, follow_target)
            return

        if stype in ("integer", "number"):
            after_sign = self.new_state()
            self.add_edge(start, "-", after_sign)
            d_cap = max(1, int(max_num_digits))
            d_states = [self.new_state() for _ in range(d_cap)]
            for ch in _DIGIT_CHARS:
                self.add_edge(start, ch, d_states[0])
                self.add_edge(after_sign, ch, d_states[0])
            for i in range(d_cap - 1):
                for ch in _DIGIT_CHARS:
                    self.add_edge(d_states[i], ch, d_states[i + 1])
            frac_start: int | None = None
            frac_states: list[int] = []
            if stype == "number":
                frac_start = self.new_state()
                frac_states = [self.new_state(), self.new_state(), self.new_state()]
                for ch in _DIGIT_CHARS:
                    self.add_edge(frac_start, ch, frac_states[0])
                for i in range(len(frac_states) - 1):
                    for ch in _DIGIT_CHARS:
                        self.add_edge(frac_states[i], ch, frac_states[i + 1])
            for ds in d_states:
                if frac_start is not None:
                    self.add_edge(ds, ".", frac_start)
                if follow_char is not None and follow_target is not None:
                    self.add_edge(ds, follow_char, follow_target)
                else:
                    self.accept_states.add(ds)
            for fs in frac_states:
                if follow_char is not None and follow_target is not None:
                    self.add_edge(fs, follow_char, follow_target)
                else:
                    self.accept_states.add(fs)
            return

        if stype == "array":
            item_schema = schema.get("items", {"type": "string"})
            open_b = self.new_state()
            self.add_edge(start, "[", open_b)
            close_target = end if follow_char is None else self.new_state()
            n_items = max(1, int(max_array_len))
            cur = open_b
            for i in range(n_items):
                if i == n_items - 1:
                    self.compile_json_schema(
                        item_schema,
                        cur,
                        close_target,
                        follow_char="]",
                        follow_target=close_target,
                        max_string_len=max_string_len,
                        max_num_digits=max_num_digits,
                        max_array_len=max_array_len,
                    )
                else:
                    nxt = self.new_state()
                    self.compile_json_schema(
                        item_schema,
                        cur,
                        close_target,
                        follow_char=",",
                        follow_target=nxt,
                        max_string_len=max_string_len,
                        max_num_digits=max_num_digits,
                        max_array_len=max_array_len,
                    )
                    cur = nxt
            if follow_char is not None and follow_target is not None:
                self.add_edge(close_target, follow_char, follow_target)
            return

        if stype == "object":
            props: Mapping[str, Any] = schema.get("properties", {})
            req = list(schema.get("required", []))
            ordered_keys = [k for k in req if k in props] + [k for k in props if k not in req]
            close_target = end if follow_char is None else self.new_state()
            if not ordered_keys:
                self.add_literal(start, "{}", close_target)
                if follow_char is not None and follow_target is not None:
                    self.add_edge(close_target, follow_char, follow_target)
                return

            cur = self.add_literal(start, "{")
            for i, key in enumerate(ordered_keys):
                val_start = self.add_literal(cur, f'"{key}":')
                is_last = i == len(ordered_keys) - 1
                f_char = "}" if is_last else ","
                f_dst = close_target if is_last else self.new_state()
                self.compile_json_schema(
                    props[key],
                    val_start,
                    f_dst,
                    follow_char=f_char,
                    follow_target=f_dst,
                    max_string_len=max_string_len,
                    max_num_digits=max_num_digits,
                    max_array_len=max_array_len,
                )
                cur = f_dst
            if follow_char is not None and follow_target is not None:
                self.add_edge(close_target, follow_char, follow_target)
            return

        raise ValueError(f"unsupported JSON schema type {stype!r}")


def _compile_simple_regex_dfa(pattern: str) -> tuple[dict[int, dict[str, int]], int, set[int]]:
    """Compile a practical regex subset (literals, char classes [...], \\d/\\w, ?, *, +, |) to a char DFA."""
    # Parse into NFA via Thompson construction, then subset-construct into a clean DFA.
    nfa_eps: dict[int, set[int]] = {}
    nfa_ch: dict[int, dict[str, set[int]]] = {}
    nid = [0]

    def new_n() -> int:
        s = nid[0]
        nid[0] += 1
        nfa_eps[s] = set()
        nfa_ch[s] = {}
        return s

    def add_eps(a: int, b: int) -> None:
        nfa_eps[a].add(b)

    def add_ch(a: int, ch: str, b: int) -> None:
        nfa_ch[a].setdefault(ch, set()).add(b)

    pos = [0]
    n = len(pattern)

    def parse_alt() -> tuple[int, int]:
        parts = [parse_concat()]
        while pos[0] < n and pattern[pos[0]] == "|":
            pos[0] += 1
            parts.append(parse_concat())
        if len(parts) == 1:
            return parts[0]
        s, e = new_n(), new_n()
        for ps, pe in parts:
            add_eps(s, ps)
            add_eps(pe, e)
        return s, e

    def parse_concat() -> tuple[int, int]:
        items: list[tuple[int, int]] = []
        while pos[0] < n and pattern[pos[0]] not in "|)":
            items.append(parse_repeat())
        if not items:
            s = new_n()
            return s, s
        s, e = items[0]
        for ns, ne in items[1:]:
            add_eps(e, ns)
            e = ne
        return s, e

    def parse_repeat() -> tuple[int, int]:
        s, e = parse_atom()
        while pos[0] < n and pattern[pos[0]] in "*+?":
            op = pattern[pos[0]]
            pos[0] += 1
            ns, ne = new_n(), new_n()
            if op == "*":
                add_eps(ns, s)
                add_eps(ns, ne)
                add_eps(e, s)
                add_eps(e, ne)
            elif op == "+":
                add_eps(ns, s)
                add_eps(e, s)
                add_eps(e, ne)
            else:  # '?'
                add_eps(ns, s)
                add_eps(ns, ne)
                add_eps(e, ne)
            s, e = ns, ne
        return s, e

    def parse_atom() -> tuple[int, int]:
        ch = pattern[pos[0]]
        if ch == "(":
            pos[0] += 1
            s, e = parse_alt()
            if pos[0] < n and pattern[pos[0]] == ")":
                pos[0] += 1
            return s, e
        if ch == "[":
            pos[0] += 1
            chars: list[str] = []
            while pos[0] < n and pattern[pos[0]] != "]":
                c0 = pattern[pos[0]]
                if pos[0] + 2 < n and pattern[pos[0] + 1] == "-" and pattern[pos[0] + 2] != "]":
                    c1 = pattern[pos[0] + 2]
                    chars.extend(chr(code) for code in range(ord(c0), ord(c1) + 1))
                    pos[0] += 3
                else:
                    chars.append(c0)
                    pos[0] += 1
            if pos[0] < n and pattern[pos[0]] == "]":
                pos[0] += 1
            s, e = new_n(), new_n()
            for c in chars:
                add_ch(s, c, e)
            return s, e
        if ch == "\\" and pos[0] + 1 < n:
            pos[0] += 1
            esc = pattern[pos[0]]
            pos[0] += 1
            s, e = new_n(), new_n()
            if esc == "d":
                for c in _DIGIT_CHARS:
                    add_ch(s, c, e)
            elif esc == "w":
                for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_":
                    add_ch(s, c, e)
            elif esc == "s":
                add_ch(s, " ", e)
            else:
                add_ch(s, esc, e)
            return s, e
        pos[0] += 1
        s, e = new_n(), new_n()
        if ch == ".":
            for c in _JSON_STRING_CHARS:
                add_ch(s, c, e)
        else:
            add_ch(s, ch, e)
        return s, e

    nfa_start, nfa_accept = parse_alt()

    def eps_closure(states: set[int]) -> frozenset[int]:
        stack = list(states)
        seen = set(states)
        while stack:
            cur = stack.pop()
            for nxt in nfa_eps[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return frozenset(seen)

    start_set = eps_closure({nfa_start})
    dfa_ids: dict[frozenset[int], int] = {start_set: 0}
    dfa_trans: dict[int, dict[str, int]] = {0: {}}
    dfa_accept: set[int] = set()
    if nfa_accept in start_set:
        dfa_accept.add(0)
    queue: deque[frozenset[int]] = deque([start_set])
    while queue:
        cur_set = queue.popleft()
        cur_id = dfa_ids[cur_set]
        by_char: dict[str, set[int]] = {}
        for ns in cur_set:
            for ch, dsts in nfa_ch[ns].items():
                by_char.setdefault(ch, set()).update(dsts)
        for ch, dsts in by_char.items():
            nxt_set = eps_closure(dsts)
            nxt_id = dfa_ids.get(nxt_set)
            if nxt_id is None:
                nxt_id = len(dfa_ids)
                dfa_ids[nxt_set] = nxt_id
                dfa_trans[nxt_id] = {}
                if nfa_accept in nxt_set:
                    dfa_accept.add(nxt_id)
                queue.append(nxt_set)
            dfa_trans[cur_id][ch] = nxt_id
    return dfa_trans, 0, dfa_accept


class GaaDGrammarDrafter:
    """Grammar-as-a-Drafter (2611.28349) zero-logit speculative drafter.

    Tracks an incremental JSON/regex/FSM automaton, detects deterministic
    single-valid-token / canonical forced spans, and emits them as zero-logit
    speculative drafts. Composes cleanly with SuffixSpeculator, NativeMTPDrafter,
    DFlash2Drafter, or CopyLoopSpeculator via SpeculatorProtocol.
    """

    def __init__(
        self,
        transitions: Mapping[int, Mapping[str, int]],
        start_state: int,
        accept_states: set[int],
        tokenizer: Any,
        *,
        gaad_mode: str = "verify",
        fallback_speculator: SpeculatorProtocol | None = None,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        if gaad_mode not in ("verify", "fast_accept"):
            raise ValueError(f"gaad_mode must be 'verify' or 'fast_accept', got {gaad_mode!r}")
        self.transitions: dict[int, dict[str, int]] = {
            int(s): dict(edges) for s, edges in transitions.items()
        }
        self.start_state = int(start_state)
        self.accept_states = {int(s) for s in accept_states}
        self.tokenizer = tokenizer
        self.gaad_mode = gaad_mode
        self.fallback_speculator = fallback_speculator
        self.eos_token_id = (
            eos_token_id
            if eos_token_id is not None
            else getattr(tokenizer, "eos_token_id", None)
        )

        # Build compact piece <-> token_id index once at construction.
        self._id_to_piece: dict[int, str] = {}
        self._piece_to_id: dict[str, int] = {}
        self._max_piece_len: int = 1
        self._build_vocab_index(vocab_size)

        self._state: int = self.start_state
        self._state_history: list[int] = [self.start_state]
        self._allowed_cache: dict[int, list[int]] = {}
        self._emitted_text: list[str] = []
        self._prompt_observed: bool = False

    def _build_vocab_index(self, vocab_size: int | None) -> None:
        v_sz = vocab_size
        if v_sz is None:
            v_sz = getattr(self.tokenizer, "vocab_size", None)
        if v_sz is None and hasattr(self.tokenizer, "get_vocab"):
            v_sz = len(self.tokenizer.get_vocab())
        if v_sz is None:
            raise ValueError("unable to infer vocab_size from tokenizer")
        self.vocab_size = int(v_sz)

        for tid in range(self.vocab_size):
            if self.eos_token_id is not None and tid == int(self.eos_token_id):
                continue
            try:
                piece = self.tokenizer.decode([tid], skip_special_tokens=True)
            except TypeError:
                piece = self.tokenizer.decode([tid])
            if not piece:
                continue
            self._id_to_piece[tid] = piece
            if piece not in self._piece_to_id:
                self._piece_to_id[piece] = tid
            self._max_piece_len = max(self._max_piece_len, len(piece))

    @classmethod
    def from_fsm(
        cls,
        transitions: Mapping[int, Mapping[str, int]],
        start_state: int,
        accept_states: set[int],
        tokenizer: Any,
        *,
        gaad_mode: str = "verify",
        fallback_speculator: SpeculatorProtocol | None = None,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> GaaDGrammarDrafter:
        return cls(
            transitions=transitions,
            start_state=start_state,
            accept_states=accept_states,
            tokenizer=tokenizer,
            gaad_mode=gaad_mode,
            fallback_speculator=fallback_speculator,
            vocab_size=vocab_size,
            eos_token_id=eos_token_id,
        )

    @classmethod
    def from_json_schema(
        cls,
        schema: Mapping[str, Any],
        tokenizer: Any,
        *,
        gaad_mode: str = "verify",
        fallback_speculator: SpeculatorProtocol | None = None,
        max_string_len: int = 32,
        max_num_digits: int = 8,
        max_array_len: int = 4,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> GaaDGrammarDrafter:
        builder = _CharDFABuilder()
        end_s = builder.new_state()
        builder.accept_states.add(end_s)
        builder.compile_json_schema(
            schema,
            start=0,
            end=end_s,
            max_string_len=max_string_len,
            max_num_digits=max_num_digits,
            max_array_len=max_array_len,
        )
        return cls(
            transitions=builder.transitions,
            start_state=0,
            accept_states=builder.accept_states,
            tokenizer=tokenizer,
            gaad_mode=gaad_mode,
            fallback_speculator=fallback_speculator,
            vocab_size=vocab_size,
            eos_token_id=eos_token_id,
        )

    @classmethod
    def from_regex(
        cls,
        pattern: str,
        tokenizer: Any,
        *,
        gaad_mode: str = "verify",
        fallback_speculator: SpeculatorProtocol | None = None,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> GaaDGrammarDrafter:
        trans, start, accept = _compile_simple_regex_dfa(pattern)
        return cls(
            transitions=trans,
            start_state=start,
            accept_states=accept,
            tokenizer=tokenizer,
            gaad_mode=gaad_mode,
            fallback_speculator=fallback_speculator,
            vocab_size=vocab_size,
            eos_token_id=eos_token_id,
        )

    @property
    def is_complete(self) -> bool:
        return self._state in self.accept_states and not self.transitions.get(self._state)

    @property
    def is_accepting(self) -> bool:
        return self._state in self.accept_states

    def _step_string(self, state: int, text: str) -> int | None:
        cur = state
        for ch in text:
            nxt = self.transitions.get(cur, {}).get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def reset(self) -> None:
        self._state = self.start_state
        self._state_history = [self.start_state]
        self._emitted_text = []
        self._prompt_observed = False
        if self.fallback_speculator is not None:
            self.fallback_speculator.reset()

    def observe_prompt(self, prompt_ids: Sequence[int]) -> None:
        """Feed prompt tokens to the fallback speculator without advancing the output grammar."""
        self._prompt_observed = True
        if self.fallback_speculator is not None:
            self.fallback_speculator.observe_tokens(prompt_ids)

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
    ) -> None:
        """Advance the incremental grammar state across committed generated tokens."""
        for tid in token_ids:
            tid_i = int(tid)
            if self.eos_token_id is not None and tid_i == int(self.eos_token_id):
                continue
            piece = self._id_to_piece.get(tid_i, "")
            if not piece:
                continue
            nxt = self._step_string(self._state, piece)
            if nxt is not None:
                self._state = nxt
                self._state_history.append(nxt)
                self._emitted_text.append(piece)
        if self.fallback_speculator is not None:
            self.fallback_speculator.observe_tokens(token_ids, hidden=hidden)

    def forced_span(self, max_chars: int = 128) -> str:
        """Collect the longest deterministic single-transition forced character span from current state."""
        cur = self._state
        chars: list[str] = []
        while len(chars) < max_chars:
            edges = self.transitions.get(cur, {})
            if len(edges) != 1 or cur in self.accept_states:
                break
            ch, nxt = next(iter(edges.items()))
            chars.append(ch)
            cur = nxt
        return "".join(chars)

    def _tokenize_forced_span(self, span: str, max_k: int) -> list[int]:
        """Greedily tokenize forced span into canonical valid token IDs (zero logits)."""
        if not span or max_k <= 0:
            return []
        tokens: list[int] = []
        idx = 0
        n = len(span)
        cur_state = self._state
        while idx < n and len(tokens) < max_k:
            matched_tid: int | None = None
            matched_len = 0
            upper = min(self._max_piece_len, n - idx)
            for length in range(upper, 0, -1):
                cand = span[idx : idx + length]
                tid = self._piece_to_id.get(cand)
                if tid is not None:
                    nxt = self._step_string(cur_state, cand)
                    if nxt is not None:
                        matched_tid = tid
                        matched_len = length
                        cur_state = nxt
                        break
            if matched_tid is None:
                break
            tokens.append(matched_tid)
            idx += matched_len
        return tokens

    def allowed_token_ids(self, state: int | None = None) -> list[int]:
        """Return all token IDs valid from the given (or current) FSM state."""
        st = self._state if state is None else int(state)
        cached = self._allowed_cache.get(st)
        if cached is not None:
            return cached
        allowed: list[int] = []
        if st in self.accept_states and self.eos_token_id is not None:
            allowed.append(int(self.eos_token_id))
        edges = self.transitions.get(st, {})
        if edges:
            valid_first = set(edges.keys())
            for tid, piece in self._id_to_piece.items():
                if piece[0] in valid_first and self._step_string(st, piece) is not None:
                    allowed.append(tid)
        self._allowed_cache[st] = allowed
        return allowed

    def apply_logit_mask(self, logits: torch.Tensor, state: int | None = None) -> torch.Tensor:
        """Mask out grammar-invalid token logits in-place on a cloned [V] or [..., V] tensor."""
        allowed = self.allowed_token_ids(state=state)
        if not allowed:
            return logits
        masked = torch.full_like(logits, float("-inf"))
        idx_t = torch.tensor(allowed, dtype=torch.long, device=logits.device)
        idx_t = idx_t[(idx_t >= 0) & (idx_t < logits.shape[-1])]
        if idx_t.numel() == 0:
            return logits
        masked[..., idx_t] = logits[..., idx_t]
        return masked

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Emit zero-logit deterministic grammar span drafts, or filtered fallback drafts."""
        if max_k <= 0 or self.is_complete:
            return [], {"source": "gaad", "fast_accept": False}

        span = self.forced_span(max_chars=max_k * max(1, self._max_piece_len))
        if span:
            draft = self._tokenize_forced_span(span, max_k=max_k)
            if draft:
                return draft, {
                    "source": "gaad",
                    "forced_span": span,
                    "fast_accept": (self.gaad_mode == "fast_accept"),
                    "gaad_mode": self.gaad_mode,
                }

        # Non-deterministic branch point: compose with fallback speculator and filter to grammar-valid prefix.
        if self.fallback_speculator is not None:
            fb_draft, fb_meta = self.fallback_speculator.propose(
                last_token, max_k, hidden=hidden, dice_seed=dice_seed
            )
            valid_prefix: list[int] = []
            sim_state = self._state
            for tok in fb_draft:
                piece = self._id_to_piece.get(int(tok), "")
                if not piece:
                    break
                nxt = self._step_string(sim_state, piece)
                if nxt is None:
                    break
                valid_prefix.append(int(tok))
                sim_state = nxt
            if valid_prefix:
                return valid_prefix, {
                    "source": "gaad_fallback",
                    "fast_accept": False,
                    "fallback_meta": fb_meta,
                }

        return [], {"source": "gaad", "fast_accept": False}

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        if self.fallback_speculator is not None:
            self.fallback_speculator.on_verify(accepted_count, new_seq_len)


# CopyLoop: Training-Free Looped Speculator (2610.38822)


class CopyLoopSpeculator:
    """Zero-retraining context-copy + shallow-loop screening drafter (2610.38822).

    Designed for looped transformers (Inkling-2-Mini, Ouro, Huginn). Stage 1
    extracts candidate continuations via suffix context copying; Stage 2 screens
    candidates (or drafts directly when no suffix hits) using a shallow-loop
    early-exit forward pass with zero learned adapter weights.
    """

    def __init__(
        self,
        shallow_logits_fn: Callable[[int, torch.Tensor | None], torch.Tensor] | None = None,
        *,
        min_match_len: int = 2,
        max_verify_len: int = 8,
        screen_threshold: float = 0.05,
        shallow_draft_k: int = 2,
        dice_sampler: DICESampler | None = None,
    ) -> None:
        self.shallow_logits_fn = shallow_logits_fn
        self.screen_threshold = float(screen_threshold)
        self.shallow_draft_k = max(1, int(shallow_draft_k))
        self.dice_sampler = dice_sampler
        self._suffix = SuffixSpeculator(
            min_match_len=min_match_len,
            max_verify_len=max_verify_len,
            enable_session_memory=True,
        )
        self._context: list[int] = []
        self._ema_accept: float = 2.0

    def reset(self) -> None:
        self._suffix.reset_request(commit_to_session=False)
        self._context = []
        self._ema_accept = 2.0

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
    ) -> None:
        del hidden
        ids = [int(t) for t in token_ids]
        if not ids:
            return
        self._context.extend(ids)
        self._suffix.update(ids)

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        if max_k <= 0:
            return [], {"source": "copyloop"}

        # Stage 1: Context-copy candidate extraction.
        copy_cands = self._suffix.propose(self._context, max_draft=int(max_k))

        # Stage 2: Optional shallow-loop probability screening / fallback drafting.
        if self.shallow_logits_fn is not None:
            shallow_logits = self.shallow_logits_fn(int(last_token), hidden)
            if shallow_logits.ndim > 1:
                shallow_logits = shallow_logits.reshape(-1)
            probs = torch.softmax(shallow_logits.detach().to(torch.float32), dim=-1)
            if copy_cands:
                # Screen the leading copy candidate against shallow-loop confidence.
                first_cand = int(copy_cands[0])
                p0 = float(probs[first_cand].item()) if 0 <= first_cand < probs.shape[-1] else 0.0
                if p0 >= self.screen_threshold:
                    return copy_cands, {"source": "copyloop_copy", "shallow_p0": p0}
                # Low-confidence copy rejected by shallow-loop screen -> emit shallow top token.
                tok = (
                    self.dice_sampler.sample_from_probs(probs, dice_seed)
                    if (self.dice_sampler is not None and dice_seed is not None)
                    else int(torch.argmax(probs).item())
                )
                return [tok], {"source": "copyloop_screen_override", "shallow_p0": p0}
            # No suffix hit -> shallow-loop zero-retraining draft.
            tok = (
                self.dice_sampler.sample_from_probs(probs, dice_seed)
                if (self.dice_sampler is not None and dice_seed is not None)
                else int(torch.argmax(probs).item())
            )
            return [tok], {"source": "copyloop_shallow"}

        if copy_cands:
            return copy_cands, {"source": "copyloop_copy"}
        return [], {"source": "copyloop_none"}

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        del new_seq_len
        self._ema_accept = 0.8 * self._ema_accept + 0.2 * float(accepted_count)


# Unified SpeculatorProtocol Adapter & EngineStepBackend Driver


class SuffixProtocolSpeculator:
    """SpeculatorProtocol-compliant adapter wrapping SuffixSpeculator."""

    def __init__(
        self,
        suffix: SuffixSpeculator | None = None,
        *,
        min_match_len: int = 2,
        max_ngram: int = 32,
        max_verify_len: int = 8,
        enable_session_memory: bool = True,
        alpha: float = 1.5,
    ) -> None:
        self.suffix = suffix or SuffixSpeculator(
            min_match_len=min_match_len,
            max_ngram=max_ngram,
            max_verify_len=max_verify_len,
            enable_session_memory=enable_session_memory,
        )
        self.alpha = float(alpha)
        self._context: list[int] = []

    def reset(self) -> None:
        self.suffix.reset_request(commit_to_session=False)
        self._context = []

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
    ) -> None:
        del hidden
        ids = [int(t) for t in token_ids]
        if not ids:
            return
        self._context.extend(ids)
        self.suffix.update(ids)

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        del last_token, hidden, dice_seed
        draft = self.suffix.propose(self._context, max_draft=int(max_k), alpha=self.alpha)
        return draft, {"source": "suffix"}

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        del accepted_count, new_seq_len


class SpeculativeEngineDriver:
    """Unified speculative driver executing ANY SpeculatorProtocol over ANY EngineStepBackend.

    Supports FastDecodeRunner, HybridFastDecodeRunner, and CpuFastDecodeRunner
    with optional DICESampler (exact unbiased T > 0) and GaaDGrammarDrafter
    (100% schema-valid constrained drafting in 'verify' or 'fast_accept' mode).
    """

    def __init__(
        self,
        backend: EngineStepBackend,
        speculator: SpeculatorProtocol,
        *,
        dice_sampler: DICESampler | None = None,
        tokenizer: Any = None,
        max_draft_tokens: int = 6,
        batch_spec_threshold: float = 0.0,
        batch_spec_min: int = 1,
    ) -> None:
        self.backend = backend
        self.speculator = speculator
        self.dice_sampler = dice_sampler
        self.tokenizer = tokenizer
        self.max_draft_tokens = max(1, int(max_draft_tokens))
        self.batch_spec_threshold = float(batch_spec_threshold)
        self.batch_spec_min = max(1, int(batch_spec_min))
        self.adaptive_gate = AdaptiveDraftGate(
            threshold=self.batch_spec_threshold,
            min_tokens=self.batch_spec_min,
        )

    def generate(
        self,
        prompt_ids: torch.Tensor | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        if isinstance(prompt_ids, torch.Tensor):
            ids = prompt_ids.to(dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(prompt_ids)], dtype=torch.long)

        prompt_list = [int(t) for t in ids[0].detach().cpu().tolist()]
        cur_pos = len(prompt_list)
        from ._sampling import _collect_eos_ids

        eos_id = _collect_eos_ids(self.tokenizer, getattr(self, "model", None))
        is_gaad = isinstance(self.speculator, GaaDGrammarDrafter)

        self.speculator.reset()
        if self.dice_sampler is not None:
            self.dice_sampler.reset()
        if is_gaad:
            assert isinstance(self.speculator, GaaDGrammarDrafter)
            self.speculator.observe_prompt(prompt_list)
        else:
            self.speculator.observe_tokens(prompt_list)

        prefill_logits = self.backend.prefill(ids)
        first_logits = prefill_logits[0]
        if is_gaad:
            assert isinstance(self.speculator, GaaDGrammarDrafter)
            first_logits = self.speculator.apply_logit_mask(first_logits)

        if temperature <= 0.0:
            first_tok = int(torch.argmax(first_logits).item())
        elif self.dice_sampler is not None:
            seeds, _ = self.dice_sampler.next_seeds(1)
            first_tok = self.dice_sampler.sample_from_logits(
                first_logits, seeds[0], temperature=temperature, top_p=top_p
            )
        else:
            first_tok = _sample_next_token(first_logits, temperature, top_p)

        generated: list[int] = []
        if not _is_eos(first_tok, eos_id):
            generated.append(first_tok)
            self.speculator.observe_tokens([first_tok])
        else:
            return {
                "token_ids": [],
                "text": "",
                "drafted_tokens": 0,
                "accepted_tokens": 0,
                "verify_steps": 0,
                "mean_accepted_length": 0.0,
            }

        pending_tok = first_tok
        drafted_total = 0
        accepted_total = 0
        verify_steps = 0
        m1_steps = 0

        while len(generated) < max_new_tokens:
            if is_gaad and isinstance(self.speculator, GaaDGrammarDrafter) and self.speculator.is_complete:
                break
            remaining = max_new_tokens - len(generated)
            budget = min(self.max_draft_tokens, remaining - 1, 15)
            seeds_step: list[int] = []
            if self.dice_sampler is not None and temperature > 0.0:
                seeds_step, _ = self.dice_sampler.next_seeds(max(1, budget + 1))
            dice_seed_0 = seeds_step[0] if seeds_step else None
            draft, meta = (
                self.speculator.propose(pending_tok, budget, dice_seed=dice_seed_0)
                if budget >= 1
                else ([], None)
            )
            if draft and self.adaptive_gate.enabled and isinstance(meta, dict):
                raw_probs = meta.get("top1_probs")
                if raw_probs is None:
                    raw_probs = meta.get("confidences")
                if raw_probs is not None:
                    keep_k = self.adaptive_gate.effective_length(raw_probs, max_k=len(draft))
                    draft = draft[:keep_k]

            if not draft:
                step_logits = self.backend.decode_one(
                    torch.tensor([[pending_tok]], dtype=torch.long), cur_pos
                )[0]
                cur_pos += 1
                m1_steps += 1
                if is_gaad:
                    assert isinstance(self.speculator, GaaDGrammarDrafter)
                    step_logits = self.speculator.apply_logit_mask(step_logits)
                if temperature <= 0.0:
                    nxt = int(torch.argmax(step_logits).item())
                elif self.dice_sampler is not None:
                    sd = seeds_step[0] if seeds_step else self.dice_sampler.next_seeds(1)[0][0]
                    nxt = self.dice_sampler.sample_from_logits(
                        step_logits, sd, temperature=temperature, top_p=top_p
                    )
                else:
                    nxt = _sample_next_token(step_logits, temperature, top_p)
                if _is_eos(nxt, eos_id):
                    break
                generated.append(nxt)
                self.speculator.observe_tokens([nxt])
                pending_tok = nxt
                continue

            k = len(draft)
            verify_ids = torch.tensor([[pending_tok, *draft]], dtype=torch.long)
            v_logits = self.backend.verify_tokens(verify_ids, start_pos=cur_pos)[0]
            verify_steps += 1
            drafted_total += k

            # Apply incremental grammar masks across verified positions when GaaD is active.
            if is_gaad:
                assert isinstance(self.speculator, GaaDGrammarDrafter)
                masked_rows: list[torch.Tensor] = []
                sim_state = self.speculator._state
                for pos_i in range(k + 1):
                    masked_rows.append(self.speculator.apply_logit_mask(v_logits[pos_i], state=sim_state))
                    if pos_i < k:
                        piece = self.speculator._id_to_piece.get(int(draft[pos_i]), "")
                        nxt_st = self.speculator._step_string(sim_state, piece) if piece else None
                        if nxt_st is not None:
                            sim_state = nxt_st
                v_logits = torch.stack(masked_rows, dim=0)

            fast_accept = isinstance(meta, dict) and bool(meta.get("fast_accept", False))
            if fast_accept:
                n_acc = k
                if temperature <= 0.0:
                    bonus = int(torch.argmax(v_logits[k]).item())
                elif self.dice_sampler is not None:
                    bonus = self.dice_sampler.sample_from_logits(
                        v_logits[k], seeds_step[k], temperature=temperature, top_p=top_p
                    )
                else:
                    bonus = _sample_next_token(v_logits[k], temperature, top_p)
            elif temperature <= 0.0:
                draft_t = torch.tensor(draft, dtype=torch.long, device=v_logits.device)
                n_acc_t, bonus_t, _ = verify_greedy_vectorized(v_logits, draft_t)
                n_acc = int(n_acc_t.item())
                bonus = int(bonus_t.item())
            elif self.dice_sampler is not None:
                _, bonus, n_acc = self.dice_sampler.verify_synchronized(
                    v_logits, draft, seeds_step, temperature=temperature, top_p=top_p
                )
            else:
                n_acc = 0
                bonus = -1
                for i in range(k):
                    p_i = _logits_to_probs(v_logits[i], temperature, top_p)
                    r = float(torch.rand((), device=p_i.device).item())
                    if r < float(p_i[draft[i]].item()):
                        n_acc += 1
                    else:
                        res = p_i.clone()
                        res[draft[i]] = 0.0
                        rsum = float(res.sum().item())
                        bonus = (
                            int(torch.multinomial(res / rsum, 1).item())
                            if rsum > 1e-12
                            else draft[i]
                        )
                        break
                if bonus < 0:
                    bonus = _sample_next_token(v_logits[k], temperature, top_p)

            accepted_total += n_acc
            new_pos = cur_pos + 1 + n_acc
            self.backend.crop(new_pos)
            cur_pos = new_pos
            self.speculator.on_verify(n_acc, new_pos)

            emitted = list(draft[:n_acc]) + [bonus]
            committed: list[int] = []
            stopped = False
            for tok in emitted:
                if _is_eos(tok, eos_id):
                    stopped = True
                    break
                generated.append(tok)
                committed.append(tok)
                if len(generated) >= max_new_tokens:
                    stopped = True
                    break
            if committed:
                self.speculator.observe_tokens(committed)
            if stopped:
                break
            pending_tok = bonus

        text = ""
        if self.tokenizer is not None:
            try:
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
            except TypeError:
                text = self.tokenizer.decode(generated)
        total_rounds = verify_steps + m1_steps
        return {
            "token_ids": generated,
            "text": text,
            "drafted_tokens": drafted_total,
            "accepted_tokens": accepted_total,
            "verify_steps": verify_steps,
            "m1_steps": m1_steps,
            "mean_accepted_length": (len(generated) / total_rounds) if total_rounds > 0 else 0.0,
        }


# Wave C2: Lossless Speculator Trifecta, Exact Verifiers, Rollback Hooks,
# Adaptive-M Controller, and 3-Tier UnifiedSpeculatorRouter


def truncate_by_confidence(
    draft_tokens: Sequence[int],
    confidences: Sequence[float],
    *,
    conf_threshold: float = 0.0,
    min_drafts: int = 1,
    max_drafts: int | None = None,
) -> int:
    """Return confident draft prefix length where prod(conf_i) >= conf_threshold.

    Truncation only shortens the speculative draft length and never alters verification
    acceptance criteria, preserving exact target output distributions.
    """
    n = len(draft_tokens)
    if n == 0:
        return 0
    cap = n if max_drafts is None else min(n, max(0, int(max_drafts)))
    if cap == 0:
        return 0
    thresh = float(conf_threshold)
    if thresh <= 0.0:
        return cap
    min_k = min(cap, max(0, int(min_drafts)))
    prod = 1.0
    keep = 0
    for i in range(cap):
        c = float(confidences[i]) if i < len(confidences) else 1.0
        c = min(1.0, max(0.0, c))
        prod *= c
        if prod >= thresh or (i + 1) <= min_k:
            keep = i + 1
        else:
            break
    return max(min_k, keep)


@dataclass(slots=True)
class LosslessVerifyResult:
    """Result of strictly lossless chain or tree speculative verification."""

    accepted_tokens: list[int]
    next_token: int
    accepted_path_indices: list[int]
    n_accepted: int
    emitted_tokens: list[int]


def _batched_logits_to_probs(
    logits_2d: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    """Convert [M, V] logits to [M, V] float32 probabilities in one batched op."""
    mat = _mask_padding_logits(logits_2d.detach().to(dtype=torch.float32), valid_vocab_size)
    scaled = mat / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.zeros_like(mat)
        out.scatter_(-1, sorted_idx, filtered)
        return out
    return torch.softmax(scaled, dim=-1)


def _tree_all_point_mass(tree: SpeculativeTree) -> bool:
    """Return True when every draft node in tree carries a deterministic point-mass dist."""
    n = tree.num_nodes
    for u in range(1, n):
        dist = tree.node_dists[u] if u < len(tree.node_dists) else None
        if dist is not None and not dist.is_point_mass:
            return False
    return True


class _GreedyVerifyScratch:
    """Per-device static buffers for zero-alloc greedy speculative verification."""

    __slots__ = (
        "device",
        "draft_ids_flat",
        "max_k",
        "out_n_acc",
        "out_next",
        "out_tokens_flat",
        "pair_gpu",
        "scratch_argmax_flat",
        "seq_lens",
    )

    def __init__(self, device: torch.device, max_k: int = 32) -> None:
        cap = max(32, int(max_k))
        self.device = device
        self.max_k = cap
        self.draft_ids_flat = torch.empty((cap,), dtype=torch.int64, device=device)
        self.seq_lens = torch.zeros((1,), dtype=torch.int32, device=device)
        self.out_tokens_flat = torch.empty((cap + 1,), dtype=torch.int64, device=device)
        self.out_n_acc = torch.empty((1,), dtype=torch.int32, device=device)
        self.out_next = torch.empty((1,), dtype=torch.int64, device=device)
        self.scratch_argmax_flat = torch.empty((cap + 1,), dtype=torch.int64, device=device)
        self.pair_gpu = torch.empty((2,), dtype=torch.int64, device=device)

    def ensure(self, k: int) -> None:
        if k <= self.max_k:
            return
        cap = max(self.max_k * 2, int(k))
        self.max_k = cap
        self.draft_ids_flat = torch.empty((cap,), dtype=torch.int64, device=self.device)
        self.out_tokens_flat = torch.empty((cap + 1,), dtype=torch.int64, device=self.device)
        self.scratch_argmax_flat = torch.empty((cap + 1,), dtype=torch.int64, device=self.device)


_GREEDY_VERIFY_SCRATCH: dict[torch.device, _GreedyVerifyScratch] = {}


def _get_greedy_verify_scratch(device: torch.device, k: int) -> _GreedyVerifyScratch:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    ws = _GREEDY_VERIFY_SCRATCH.get(dev)
    if ws is None:
        ws = _GreedyVerifyScratch(dev, max_k=k)
        _GREEDY_VERIFY_SCRATCH[dev] = ws
    else:
        ws.ensure(k)
    return ws


def lossless_verify_chain(
    target_logits: torch.Tensor,
    draft_tokens: Sequence[int],
    draft_dists: Sequence[_DraftDistribution | None] | None = None,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
    use_block_verify: bool = True,
) -> LosslessVerifyResult:
    """Strictly lossless chain verification for greedy (T=0) and stochastic (T>0) decoding.

    target_logits has shape [k + 1, V] (or [1, k + 1, V]). Position i verifies draft_tokens[i],
    and position k supplies the bonus token when all k draft tokens are accepted.
    When temperature > 0.0, use_block_verify=True, and draft_dists include non-point-mass
    stochastic distributions, executes Joint Block Verification (Sun et al., ICLR 2025,
    arXiv:2403.10444), preserving the exact target joint law while maximizing accepted length.
    """
    logits = target_logits[0] if target_logits.ndim == 3 else target_logits
    if logits.ndim != 2:
        raise ValueError(f"target_logits must be 2D or 3D, got shape {tuple(target_logits.shape)}")

    k = len(draft_tokens)
    if int(logits.shape[0]) < k + 1:
        raise ValueError(f"target_logits length ({int(logits.shape[0])}) must be >= k + 1 ({k + 1})")

    vocab_size = int(logits.shape[-1])
    accepted: list[int] = []
    path_indices: list[int] = [0]

    if k == 0 and temperature > 0.0:
        bonus = _sample_with_generator(
            logits[0],
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=valid_vocab_size,
            rng=rng,
        )
        return LosslessVerifyResult(
            accepted_tokens=[],
            next_token=bonus,
            accepted_path_indices=[0],
            n_accepted=0,
            emitted_tokens=[bonus],
        )

    if temperature <= 0.0:
        sub = logits[: k + 1]
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < vocab_size:
            sub = sub[:, : int(valid_vocab_size)]
        if sub.is_cuda and k > 0:
            try:
                from mate.cuda_ext._ops_spec import has_spec_gpu_ops, spec_verify_greedy

                if has_spec_gpu_ops():
                    ws = _get_greedy_verify_scratch(sub.device, k)
                    d_ids = ws.draft_ids_flat[:k].view(1, k)
                    d_ids[0].copy_(torch.tensor([int(x) for x in draft_tokens], dtype=torch.int64))
                    ws.seq_lens.zero_()
                    out_toks = ws.out_tokens_flat[: k + 1].view(1, k + 1)
                    scratch_argmax = ws.scratch_argmax_flat[: k + 1].view(1, k + 1)
                    spec_verify_greedy(
                        sub.detach().unsqueeze(0),
                        d_ids,
                        ws.seq_lens,
                        out_tokens=out_toks,
                        out_n_accepted=ws.out_n_acc,
                        out_next_token=ws.out_next,
                        scratch_argmax=scratch_argmax,
                    )
                    # Single packed 2-element D2H transfer with zero GPU tensor allocations.
                    ws.pair_gpu[0] = ws.out_n_acc[0]
                    ws.pair_gpu[1] = ws.out_next[0]
                    pair = ws.pair_gpu.cpu().tolist()
                    n_acc = int(pair[0])
                    next_tok = int(pair[1])
                    acc_list = [int(draft_tokens[i]) for i in range(n_acc)]
                    path_idx = list(range(n_acc + 1))
                    emitted = [*acc_list, next_tok]
                    return LosslessVerifyResult(
                        accepted_tokens=acc_list,
                        next_token=next_tok,
                        accepted_path_indices=path_idx,
                        n_accepted=n_acc,
                        emitted_tokens=emitted,
                    )
            except (RuntimeError, TypeError, ValueError, AttributeError, OSError, ImportError):
                pass
        argm = torch.argmax(sub.detach(), dim=-1).cpu().tolist()
        for i in range(k):
            d_tok = int(draft_tokens[i])
            target_tok = int(argm[i])
            if d_tok == target_tok:
                accepted.append(d_tok)
                path_indices.append(i + 1)
                continue
            emitted = [*accepted, target_tok]
            return LosslessVerifyResult(
                accepted_tokens=accepted,
                next_token=target_tok,
                accepted_path_indices=path_indices,
                n_accepted=len(accepted),
                emitted_tokens=emitted,
            )
        bonus = int(argm[k])
        emitted = [*accepted, bonus]
        return LosslessVerifyResult(
            accepted_tokens=accepted,
            next_token=bonus,
            accepted_path_indices=path_indices,
            n_accepted=len(accepted),
            emitted_tokens=emitted,
        )

    resolved_dists: list[_DraftDistribution] = [
        draft_dists[i]
        if (draft_dists is not None and i < len(draft_dists) and draft_dists[i] is not None)
        else _DraftDistribution(token_id=int(draft_tokens[i]), prob_of_token=1.0, is_point_mass=True)
        for i in range(k)
    ]

    # Joint Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444) for stochastic drafts.
    if use_block_verify and any(not d.is_point_mass for d in resolved_dists):
        p_all = _batched_logits_to_probs(
            logits[: k + 1],
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=valid_vocab_size,
        )
        # Forward prefix acceptance caps pi_0 = 1.0, pi_i = min(pi_{i-1} * p_{i-1}(x_i) / q_{i-1}(x_i), 1.0).
        pi_caps: list[float] = [1.0] * (k + 1)
        for i in range(k):
            d_tok = int(draft_tokens[i])
            p_d = float(p_all[i, d_tok].item()) if 0 <= d_tok < vocab_size else 0.0
            q_d = float(resolved_dists[i].prob_of(d_tok))
            if q_d > 0.0 and pi_caps[i] > 0.0:
                pi_caps[i + 1] = min(1.0, pi_caps[i] * (p_d / q_d))
            else:
                pi_caps[i + 1] = 0.0

        # Single-uniform lazy backward scan (exact inverse-CDF equivalence to eta_1..eta_k ~ U(0, 1)).
        u = float(torch.rand((), generator=rng).item())
        if u < pi_caps[k]:
            acc_all = [int(t) for t in draft_tokens]
            bonus = _sample_from_probs(p_all[k], rng=rng)
            return LosslessVerifyResult(
                accepted_tokens=acc_all,
                next_token=bonus,
                accepted_path_indices=list(range(k + 1)),
                n_accepted=k,
                emitted_tokens=[*acc_all, bonus],
            )
        u = (u - pi_caps[k]) / max(1e-12, 1.0 - pi_caps[k])

        for i in range(k - 1, 0, -1):
            pi_i = pi_caps[i]
            if pi_i <= 0.0:
                continue
            q_full = resolved_dists[i].to_full_probs(vocab_size, device=p_all.device)
            r_i = torch.clamp(pi_i * p_all[i] - q_full, min=0.0)
            d_i = float(r_i.sum().item())
            denom = d_i + (1.0 - pi_i)
            h_i = (d_i / denom) if denom > 1e-12 else 0.0
            if u < h_i and d_i > 1e-12:
                corr = _sample_from_probs(r_i / d_i, rng=rng)
                acc_prefix = [int(t) for t in draft_tokens[:i]]
                return LosslessVerifyResult(
                    accepted_tokens=acc_prefix,
                    next_token=corr,
                    accepted_path_indices=list(range(i + 1)),
                    n_accepted=i,
                    emitted_tokens=[*acc_prefix, corr],
                )
            if h_i > 0.0:
                u = min(1.0, max(0.0, (u - h_i) / max(1e-12, 1.0 - h_i)))

        # Fallback tau = 0: sample from root residual max(p_0 - q_0, 0).
        q0_full = resolved_dists[0].to_full_probs(vocab_size, device=p_all.device)
        r0 = torch.clamp(p_all[0] - q0_full, min=0.0)
        d0 = float(r0.sum().item())
        if d0 > 1e-12:
            corr0 = _sample_from_probs(r0 / d0, rng=rng)
        else:
            corr0 = _sample_from_probs(p_all[0], rng=rng)
        return LosslessVerifyResult(
            accepted_tokens=[],
            next_token=corr0,
            accepted_path_indices=[0],
            n_accepted=0,
            emitted_tokens=[corr0],
        )

    # Token-wise rejection fast path (point-mass drafts or use_block_verify=False).
    for i in range(k):
        d_tok = int(draft_tokens[i])
        p = _logits_to_probs(logits[i], temperature, top_p, valid_vocab_size=valid_vocab_size)
        dist = resolved_dists[i]
        p_d = float(p[d_tok].item()) if 0 <= d_tok < vocab_size else 0.0
        q_d = float(dist.prob_of(d_tok))
        accept_prob = min(1.0, p_d / q_d) if q_d > 0.0 else 0.0
        r = float(torch.rand((), generator=rng).item())

        if r < accept_prob:
            accepted.append(d_tok)
            path_indices.append(i + 1)
            continue

        q_full = dist.to_full_probs(vocab_size, device=p.device)
        residual = torch.clamp(p - q_full, min=0.0)
        rsum = float(residual.sum().item())
        if rsum > 1e-12:
            correction = _sample_from_probs(residual / rsum, rng=rng)
        else:
            correction = _sample_from_probs(p, rng=rng)
        emitted = [*accepted, correction]
        return LosslessVerifyResult(
            accepted_tokens=accepted,
            next_token=correction,
            accepted_path_indices=path_indices,
            n_accepted=len(accepted),
            emitted_tokens=emitted,
        )

    bonus = _sample_with_generator(
        logits[k],
        temperature=temperature,
        top_p=top_p,
        valid_vocab_size=valid_vocab_size,
        rng=rng,
    )
    emitted = [*accepted, bonus]
    return LosslessVerifyResult(
        accepted_tokens=accepted,
        next_token=bonus,
        accepted_path_indices=path_indices,
        n_accepted=len(accepted),
        emitted_tokens=emitted,
    )


def _verify_tree_tev(
    logits: torch.Tensor,
    tree: SpeculativeTree,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None,
    rng: torch.Generator | None,
) -> LosslessVerifyResult:
    """Tree Exit Verification (TEV, arXiv:2610.11750) for deterministic/point-mass trees at T > 0.

    Computes all node probabilities in one batched op, gathers edge probabilities once,
    samples a single exit node V ~ Categorical(P * rho), and draws one masked bonus token at V.
    """
    n_nodes = tree.num_nodes
    vocab_size = int(logits.shape[-1])
    p_all = _batched_logits_to_probs(
        logits[:n_nodes],
        temperature=temperature,
        top_p=top_p,
        valid_vocab_size=valid_vocab_size,
    )
    if n_nodes <= 1:
        bonus = _sample_from_probs(p_all[0], rng=rng)
        return LosslessVerifyResult(
            accepted_tokens=[],
            next_token=bonus,
            accepted_path_indices=[0],
            n_accepted=0,
            emitted_tokens=[bonus],
        )

    dev = p_all.device
    parents_list = [int(tree.parent_indices[u]) for u in range(1, n_nodes)]
    toks_list = [int(tree.token_ids[u]) for u in range(1, n_nodes)]
    # Defensively zero duplicate sibling edges if any caller supplied non-distinct siblings.
    dup_mask_list: list[bool] = []
    seen_per_parent: dict[int, set[int]] = {}
    for par, tok in zip(parents_list, toks_list):
        ps = seen_per_parent.setdefault(par, set())
        if tok in ps or tok < 0 or tok >= vocab_size:
            dup_mask_list.append(False)
        else:
            ps.add(tok)
            dup_mask_list.append(True)

    parents_t = torch.tensor(parents_list, dtype=torch.long, device=dev)
    toks_t = torch.tensor(toks_list, dtype=torch.long, device=dev)
    valid_t = torch.tensor(dup_mask_list, dtype=torch.bool, device=dev)
    safe_toks = toks_t.clamp(0, vocab_size - 1)
    e_edges = torch.where(valid_t, p_all[parents_t, safe_toks], torch.zeros(n_nodes - 1, dtype=torch.float32, device=dev))

    child_e_sum = torch.zeros(n_nodes, dtype=torch.float32, device=dev)
    child_e_sum.scatter_add_(0, parents_t, e_edges)
    rho = (1.0 - child_e_sum).clamp_min(0.0)

    e_full = torch.ones(n_nodes, dtype=torch.float32, device=dev)
    e_full[1:] = e_edges
    prefix_flow = torch.ones(n_nodes, dtype=torch.float32, device=dev)
    by_depth: dict[int, list[int]] = {}
    for u in range(1, n_nodes):
        by_depth.setdefault(int(tree.depths[u]), []).append(u)
    for d in sorted(by_depth):
        nodes_d = by_depth[d]
        idx_d = torch.tensor(nodes_d, dtype=torch.long, device=dev)
        par_d = torch.tensor([int(tree.parent_indices[u]) for u in nodes_d], dtype=torch.long, device=dev)
        prefix_flow[idx_d] = prefix_flow[par_d] * e_full[idx_d]

    exit_weights = (prefix_flow * rho).clamp_min(0.0)
    w_sum = float(exit_weights.sum().item())
    if w_sum > 1e-12:
        exit_probs = exit_weights / w_sum
        exit_node = _sample_from_probs(exit_probs, rng=rng)
    else:
        exit_node = 0

    path_indices = tree.path_to_node(exit_node)
    accepted = [int(tree.token_ids[idx]) for idx in path_indices[1:]]

    p_exit = p_all[exit_node].clone()
    exit_children = tree.children[exit_node] if exit_node < len(tree.children) else []
    for child_u in exit_children:
        c_tok = int(tree.token_ids[child_u])
        if 0 <= c_tok < vocab_size:
            p_exit[c_tok] = 0.0
    rsum = float(p_exit.sum().item())
    if rsum > 1e-12:
        bonus = _sample_from_probs(p_exit / rsum, rng=rng)
    else:
        bonus = _sample_from_probs(p_all[exit_node], rng=rng)

    return LosslessVerifyResult(
        accepted_tokens=accepted,
        next_token=bonus,
        accepted_path_indices=path_indices,
        n_accepted=len(accepted),
        emitted_tokens=[*accepted, bonus],
    )


def _verify_tree_univer(
    logits: torch.Tensor,
    tree: SpeculativeTree,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None,
    rng: torch.Generator | None,
) -> LosslessVerifyResult:
    """UniVer Conditional Optimal Transport tree verifier (Weng et al., arXiv:2605.04543).

    Executes Phase 1 top-down closed-form O(V) conditional OT allocation (with WoR draft
    zeroing over preceding siblings) followed by Phase 2 single-pass post-order decision.
    Strictly lossless at all temperatures T > 0 for both mixed Top_{m-1}+1 and WoR trees.
    """
    n_nodes = tree.num_nodes
    vocab_size = int(logits.shape[-1])
    p_all = _batched_logits_to_probs(
        logits[:n_nodes],
        temperature=temperature,
        top_p=top_p,
        valid_vocab_size=valid_vocab_size,
    )
    if n_nodes <= 1:
        bonus = _sample_from_probs(p_all[0], rng=rng)
        return LosslessVerifyResult(
            accepted_tokens=[],
            next_token=bonus,
            accepted_path_indices=[0],
            n_accepted=0,
            emitted_tokens=[bonus],
        )

    dev = p_all.device
    p_tilde: list[float] = [0.0] * n_nodes
    p_tilde[0] = 1.0
    p_tilde_res: list[float] = [0.0] * n_nodes
    ordered_children: list[list[int]] = [[] for _ in range(n_nodes)]
    res_dists: list[torch.Tensor | None] = [None] * n_nodes

    # Phase 1: Top-down allocation in topological order (parents always precede children).
    for v in range(n_nodes):
        ch = tree.children[v] if v < len(tree.children) else []
        if not ch:
            continue
        pt_v = p_tilde[v]
        p_v = p_all[v]

        pm_ch: list[int] = []
        st_ch: list[int] = []
        for u in ch:
            dist_u = tree.node_dists[u] if u < len(tree.node_dists) else None
            if dist_u is None or dist_u.is_point_mass:
                pm_ch.append(int(u))
            else:
                st_ch.append(int(u))

        if not st_ch:
            ord_ch = pm_ch
            ordered_children[v] = ord_ch
            p_ch_masses: list[float] = []
            seen_t: set[int] = set()
            for u in ord_ch:
                tk = int(tree.token_ids[u])
                if 0 <= tk < vocab_size and tk not in seen_t:
                    seen_t.add(tk)
                    p_ch_masses.append(pt_v * float(p_v[tk].item()))
                else:
                    p_ch_masses.append(0.0)
            diff_v = (pt_v * p_v).clone()
            for tk in seen_t:
                diff_v[tk] = 0.0
            p_not_v = max(0.0, 1.0 - pt_v)
        else:
            ord_ch = [*pm_ch, *st_ch]
            ordered_children[v] = ord_ch
            u_m = ord_ch[-1]
            tok_m = int(tree.token_ids[u_m])
            dist_m = tree.node_dists[u_m]
            assert dist_m is not None
            q_not = dist_m.to_full_probs(vocab_size, device=dev).clone()
            # WoR draft zeroing: remove mass on all preceding siblings {u_1, ..., u_{m-1}}.
            for u_prev in ord_ch[:-1]:
                tp = int(tree.token_ids[u_prev])
                if 0 <= tp < vocab_size:
                    q_not[tp] = 0.0
            q_sum = float(q_not.sum().item())
            if q_sum > 1e-12:
                q_not = q_not / q_sum
            else:
                q_not.zero_()
                if 0 <= tok_m < vocab_size:
                    q_not[tok_m] = 1.0

            diff_full = torch.clamp(pt_v * p_v - q_not, min=0.0)
            z_v = (1.0 - pt_v) + float(diff_full.sum().item())
            p_vm_tok = float(p_v[tok_m].item()) if 0 <= tok_m < vocab_size else 0.0
            q_vm_tok = float(q_not[tok_m].item()) if 0 <= tok_m < vocab_size else 0.0
            p_u_m = min(1.0, (pt_v * p_vm_tok) / q_vm_tok) if (q_vm_tok > 0.0 and pt_v > 0.0) else 0.0
            scale_v = ((1.0 - p_u_m) / z_v) if z_v > 1e-12 else 0.0

            p_ch_masses = []
            seen_prev: set[int] = set()
            for u_k in ord_ch[:-1]:
                tk = int(tree.token_ids[u_k])
                if 0 <= tk < vocab_size and tk not in seen_prev:
                    seen_prev.add(tk)
                    p_ch_masses.append(pt_v * float(p_v[tk].item()) * scale_v)
                else:
                    p_ch_masses.append(0.0)
            p_ch_masses.append(p_u_m)
            p_not_v = ((1.0 - p_u_m) * (1.0 - pt_v) / z_v) if z_v > 1e-12 else 0.0

            diff_v = diff_full.clone()
            for u_c in ord_ch:
                tc = int(tree.token_ids[u_c])
                if 0 <= tc < vocab_size:
                    diff_v[tc] = 0.0

        cum_p = 0.0
        for u_j, mass_j in zip(ord_ch, p_ch_masses):
            rem = 1.0 - cum_p
            p_tilde[u_j] = min(1.0, max(0.0, mass_j / rem)) if rem > 1e-12 else 0.0
            cum_p += mass_j

        rem_after = 1.0 - cum_p
        if v == 0:
            p_tilde_res[v] = 1.0
        elif rem_after > 1e-12:
            p_tilde_res[v] = min(1.0, max(0.0, 1.0 - p_not_v / rem_after))
        else:
            p_tilde_res[v] = 0.0 if p_not_v > 1e-12 else 1.0
        res_dists[v] = diff_v

    # Phase 2: Single-pass post-order decision (children in exact ord_ch order before parent).
    post_order: list[int] = []
    stack: list[tuple[int, bool]] = [(0, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            post_order.append(node)
        else:
            stack.append((node, True))
            for child_u in reversed(ordered_children[node]):
                stack.append((child_u, False))

    etas_uv = torch.rand((n_nodes,), generator=rng).tolist()
    for v in post_order:
        eta = float(etas_uv[v])
        if not ordered_children[v]:
            if eta < p_tilde[v]:
                path_indices = tree.path_to_node(v)
                accepted = [int(tree.token_ids[idx]) for idx in path_indices[1:]]
                bonus = _sample_from_probs(p_all[v], rng=rng)
                return LosslessVerifyResult(
                    accepted_tokens=accepted,
                    next_token=bonus,
                    accepted_path_indices=path_indices,
                    n_accepted=len(accepted),
                    emitted_tokens=[*accepted, bonus],
                )
        else:
            if eta < p_tilde_res[v]:
                path_indices = tree.path_to_node(v)
                accepted = [int(tree.token_ids[idx]) for idx in path_indices[1:]]
                dv = res_dists[v]
                dsum = float(dv.sum().item()) if dv is not None else 0.0
                if dv is not None and dsum > 1e-12:
                    bonus = _sample_from_probs(dv / dsum, rng=rng)
                else:
                    bonus = _sample_from_probs(p_all[v], rng=rng)
                return LosslessVerifyResult(
                    accepted_tokens=accepted,
                    next_token=bonus,
                    accepted_path_indices=path_indices,
                    n_accepted=len(accepted),
                    emitted_tokens=[*accepted, bonus],
                )

    bonus0 = _sample_from_probs(p_all[0], rng=rng)
    return LosslessVerifyResult(
        accepted_tokens=[],
        next_token=bonus0,
        accepted_path_indices=[0],
        n_accepted=0,
        emitted_tokens=[bonus0],
    )


def _verify_tree_rrs(
    logits: torch.Tensor,
    tree: SpeculativeTree,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None,
    rng: torch.Generator | None,
) -> LosslessVerifyResult:
    """Sequential top-down Recursive Rejection Sampling (RRSw) with WoR draft zeroing."""
    vocab_size = int(logits.shape[-1])
    cur_node = 0
    accepted: list[int] = []
    path_indices: list[int] = [0]

    while True:
        children = tree.children[cur_node] if cur_node < len(tree.children) else []
        p_rem = _logits_to_probs(logits[cur_node], temperature, top_p, valid_vocab_size=valid_vocab_size)
        if not children:
            bonus = _sample_from_probs(p_rem, rng=rng)
            return LosslessVerifyResult(
                accepted_tokens=accepted,
                next_token=bonus,
                accepted_path_indices=path_indices,
                n_accepted=len(accepted),
                emitted_tokens=[*accepted, bonus],
            )

        accepted_child = -1
        rejected_toks: list[int] = []
        for child_idx in children:
            c_tok = int(tree.token_ids[child_idx])
            c_dist = (
                tree.node_dists[child_idx]
                if (child_idx < len(tree.node_dists) and tree.node_dists[child_idx] is not None)
                else _DraftDistribution(token_id=c_tok, prob_of_token=1.0, is_point_mass=True)
            )
            p_c = float(p_rem[c_tok].item()) if 0 <= c_tok < vocab_size else 0.0
            if c_dist.is_point_mass:
                q_full = c_dist.to_full_probs(vocab_size, device=p_rem.device)
                q_c = float(c_dist.prob_of(c_tok))
            else:
                q_full = c_dist.to_full_probs(vocab_size, device=p_rem.device).clone()
                if rejected_toks:
                    for rt in rejected_toks:
                        if 0 <= rt < vocab_size:
                            q_full[rt] = 0.0
                    qsum = float(q_full.sum().item())
                    if qsum > 1e-12:
                        q_full = q_full / qsum
                q_c = float(q_full[c_tok].item()) if 0 <= c_tok < vocab_size else 0.0

            accept_prob = min(1.0, p_c / q_c) if q_c > 0.0 else 0.0
            r = float(torch.rand((), generator=rng).item())

            if r < accept_prob:
                accepted_child = int(child_idx)
                break

            rejected_toks.append(c_tok)
            residual = torch.clamp(p_rem - q_full, min=0.0)
            rsum = float(residual.sum().item())
            if rsum > 1e-12:
                p_rem = residual / rsum
            else:
                break

        if accepted_child >= 0:
            tok = int(tree.token_ids[accepted_child])
            accepted.append(tok)
            path_indices.append(accepted_child)
            cur_node = accepted_child
            continue

        correction = _sample_from_probs(p_rem, rng=rng)
        return LosslessVerifyResult(
            accepted_tokens=accepted,
            next_token=correction,
            accepted_path_indices=path_indices,
            n_accepted=len(accepted),
            emitted_tokens=[*accepted, correction],
        )


def lossless_verify_tree(
    target_logits: torch.Tensor,
    tree: SpeculativeTree,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
    verifier_mode: str = "auto",
) -> LosslessVerifyResult:
    """Strictly lossless multi-branch speculative tree verifier (greedy T=0 and exact T>0).

    target_logits has shape [N, V] (or [1, N, V]) where N == tree.num_nodes and node 0
    is the anchor token. At T == 0 runs exact greedy tree walk. At T > 0 supports:
      - "auto": TEV direct exit sampling (arXiv:2610.11750) for point-mass trees, or
        UniVer Conditional OT (arXiv:2605.04543) for stochastic multi-branch trees.
      - "tev": TEV batched exit sampling (1 exit draw + 1 masked bonus draw).
      - "univer": UniVer Conditional OT top-down allocation + post-order decision.
      - "rrs": sequential top-down Recursive Rejection Sampling with WoR draft zeroing.
    """
    if verifier_mode not in ("auto", "tev", "univer", "rrs"):
        raise ValueError(f"verifier_mode must be 'auto', 'tev', 'univer', or 'rrs', got {verifier_mode!r}")
    logits = target_logits[0] if target_logits.ndim == 3 else target_logits
    if logits.ndim != 2:
        raise ValueError(f"target_logits must be 2D or 3D, got shape {tuple(target_logits.shape)}")
    if int(logits.shape[0]) < tree.num_nodes:
        raise ValueError(
            f"target_logits nodes ({int(logits.shape[0])}) must be >= tree.num_nodes ({tree.num_nodes})"
        )

    if temperature <= 0.0:
        sub = logits[: tree.num_nodes]
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(sub.shape[-1]):
            sub = sub[:, : int(valid_vocab_size)]
        argm = torch.argmax(sub.detach(), dim=-1).cpu().tolist()
        cur_node = 0
        accepted: list[int] = []
        path_indices: list[int] = [0]
        while True:
            children = tree.children[cur_node] if cur_node < len(tree.children) else []
            target_tok = int(argm[cur_node])
            matched_child = -1
            for child_idx in children:
                if int(tree.token_ids[child_idx]) == target_tok:
                    matched_child = int(child_idx)
                    break
            if matched_child >= 0:
                accepted.append(target_tok)
                path_indices.append(matched_child)
                cur_node = matched_child
                continue
            emitted = [*accepted, target_tok]
            return LosslessVerifyResult(
                accepted_tokens=accepted,
                next_token=target_tok,
                accepted_path_indices=path_indices,
                n_accepted=len(accepted),
                emitted_tokens=emitted,
            )

    if verifier_mode == "rrs":
        return _verify_tree_rrs(
            logits,
            tree,
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=valid_vocab_size,
            rng=rng,
        )

    all_pm = _tree_all_point_mass(tree)
    if verifier_mode == "tev" or (verifier_mode == "auto" and all_pm):
        return _verify_tree_tev(
            logits,
            tree,
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=valid_vocab_size,
            rng=rng,
        )

    return _verify_tree_univer(
        logits,
        tree,
        temperature=temperature,
        top_p=top_p,
        valid_vocab_size=valid_vocab_size,
        rng=rng,
    )


def _lazy_gdn_ops():
    from .cuda_ext._ops_gdn import (
        conv1d_ring_commit,
        conv1d_ring_verify_rollback,
        gdn_treewy_commit,
    )

    return conv1d_ring_verify_rollback, conv1d_ring_commit, gdn_treewy_commit


class SpeculativeRollbackManager:
    """O(1) rollback coordinator for KV caches, ReplaySSM GDN states, and PLE dilated conv1d rings."""

    def __init__(
        self,
        *,
        kv_crop_fn: Callable[[int], None] | None = None,
        ssm_snapshot_fn: Callable[[], Any] | None = None,
        ssm_rollback_fn: Callable[[Any, list[int]], None] | None = None,
    ) -> None:
        self.kv_crop_fn = kv_crop_fn
        self.ssm_snapshot_fn = ssm_snapshot_fn
        self.ssm_rollback_fn = ssm_rollback_fn
        self._conv1d_rings: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._gdn_states: list[dict[str, Any]] = []
        self._last_ssm_snapshot: Any = None
        self._last_conv1d_positions: list[torch.Tensor] = []

    def register_conv1d_ring(
        self,
        ring_state: torch.Tensor,
        ring_pos_t: torch.Tensor,
        dilation: int = 1,
    ) -> int:
        """Register a PLE/GDN dilated conv1d ring buffer for O(1) verify/commit rollback."""
        idx = len(self._conv1d_rings)
        self._conv1d_rings.append((ring_state, ring_pos_t, int(dilation)))
        return idx

    def register_gdn_state(
        self,
        state: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        state_row_scale: torch.Tensor | None = None,
        state_mode: int = -1,
        pace_clip_alpha: float = 0.0,
    ) -> int:
        """Register a GDN/ReplaySSM recurrent state for O(1) TreeWY path commit or rollback."""
        idx = len(self._gdn_states)
        self._gdn_states.append(
            {
                "state": state,
                "state_row_scale": state_row_scale,
                "A_log": A_log,
                "dt_bias": dt_bias,
                "num_k_heads": int(num_k_heads),
                "num_v_heads": int(num_v_heads),
                "head_k_dim": int(head_k_dim),
                "head_v_dim": int(head_v_dim),
                "state_mode": int(state_mode),
                "pace_clip_alpha": float(pace_clip_alpha),
            }
        )
        return idx

    def snapshot(self) -> dict[str, Any]:
        """Capture O(1) state checkpoint before speculative verification."""
        self._last_ssm_snapshot = self.ssm_snapshot_fn() if self.ssm_snapshot_fn is not None else None
        self._last_conv1d_positions = [pos_t.detach().clone() for _, pos_t, _ in self._conv1d_rings]
        return {
            "ssm": self._last_ssm_snapshot,
            "conv1d_pos": [p.clone() for p in self._last_conv1d_positions],
        }

    def verify_conv1d_ring(
        self,
        ring_idx: int,
        x_spec: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        parent_idx_opt: torch.Tensor | None = None,
        apply_silu: bool = True,
    ) -> torch.Tensor:
        """Speculatively evaluate a registered dilated conv1d ring without mutating ring state."""
        conv1d_verify, _, _ = _lazy_gdn_ops()
        ring_state, ring_pos_t, dilation = self._conv1d_rings[ring_idx]
        return conv1d_verify(
            x_spec,
            ring_state,
            ring_pos_t,
            weight,
            bias=bias,
            parent_idx_opt=parent_idx_opt,
            accept_len_opt=None,
            accept_path_opt=None,
            dilation=dilation,
            apply_silu=apply_silu,
        )

    def commit_conv1d_ring(
        self,
        ring_idx: int,
        x_spec: torch.Tensor,
        accepted_path_indices: Sequence[int],
    ) -> None:
        """Selectively commit only accepted path tokens to a registered dilated conv1d ring in O(1)."""
        _, conv1d_commit, _ = _lazy_gdn_ops()
        ring_state, ring_pos_t, _ = self._conv1d_rings[ring_idx]
        bs = int(x_spec.shape[0])
        acc_len = len(accepted_path_indices)
        acc_len_t = torch.full((bs,), acc_len, dtype=torch.int32, device=ring_pos_t.device)
        path_t = torch.tensor(list(accepted_path_indices), dtype=torch.int32, device=ring_pos_t.device)
        conv1d_commit(x_spec, ring_state, ring_pos_t, acc_len_t, accept_path_opt=path_t)

    def commit_gdn_path(
        self,
        gdn_idx: int,
        qkv_tree: torch.Tensor,
        a_tree: torch.Tensor,
        b_tree: torch.Tensor,
        accepted_path_indices: Sequence[int],
    ) -> None:
        """Commit accepted tree/chain path directly to a registered GDN state in O(1) memory."""
        _, _, gdn_commit = _lazy_gdn_ops()
        meta = self._gdn_states[gdn_idx]
        state = meta["state"]
        bs = int(state.shape[0])
        path_row = torch.tensor(list(accepted_path_indices), dtype=torch.int32, device=state.device)
        path_t = path_row.unsqueeze(0).expand(bs, -1).contiguous()
        gdn_commit(
            qkv_tree,
            a_tree,
            b_tree,
            meta["A_log"],
            meta["dt_bias"],
            state,
            path_t,
            meta["num_k_heads"],
            meta["num_v_heads"],
            meta["head_k_dim"],
            meta["head_v_dim"],
            state_row_scale_opt=meta["state_row_scale"],
            state_mode=meta["state_mode"],
            pace_clip_alpha=meta["pace_clip_alpha"],
        )

    def rollback_to_snapshot(self, snapshot: dict[str, Any] | None = None) -> None:
        """Restore O(1) conv1d ring positions and optional SSM snapshot."""
        snap = snapshot if snapshot is not None else {
            "ssm": self._last_ssm_snapshot,
            "conv1d_pos": self._last_conv1d_positions,
        }
        saved_pos = snap.get("conv1d_pos", [])
        for idx, (_, pos_t, _) in enumerate(self._conv1d_rings):
            if idx < len(saved_pos):
                pos_t.copy_(saved_pos[idx].to(device=pos_t.device, dtype=pos_t.dtype))
        if self.ssm_rollback_fn is not None and snap.get("ssm") is not None:
            self.ssm_rollback_fn(snap["ssm"], [])

    def on_verify(
        self,
        target_kv_len: int,
        accepted_path_indices: Sequence[int],
        *,
        conv1d_specs: Sequence[torch.Tensor] | None = None,
        gdn_tree_inputs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Apply unified O(1) commit/rollback across KV cache, conv1d rings, and ReplaySSM states."""
        if self.kv_crop_fn is not None:
            self.kv_crop_fn(int(target_kv_len))

        if conv1d_specs is not None:
            for idx, x_spec in enumerate(conv1d_specs):
                if idx < len(self._conv1d_rings):
                    self.commit_conv1d_ring(idx, x_spec, accepted_path_indices)

        if gdn_tree_inputs is not None:
            for idx, (qkv_t, a_t, b_t) in enumerate(gdn_tree_inputs):
                if idx < len(self._gdn_states):
                    self.commit_gdn_path(idx, qkv_t, a_t, b_t, accepted_path_indices)
        elif self.ssm_rollback_fn is not None:
            ssm_snap = snapshot.get("ssm") if snapshot is not None else self._last_ssm_snapshot
            if ssm_snap is not None:
                self.ssm_rollback_fn(ssm_snap, list(accepted_path_indices))


def _apply_rope_half_split(
    x: torch.Tensor,
    start_pos: int,
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    """Apply standard half-split RoPE to [B, H, S, D] tensor starting at start_pos."""
    d = int(x.shape[-1])
    if d < 2 or (d % 2) != 0:
        return x
    s = int(x.shape[-2])
    half = d // 2
    dev = x.device
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, d, 2, device=dev, dtype=torch.float32) / float(d)))
    pos = torch.arange(int(start_pos), int(start_pos) + s, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, s, half)
    sin = freqs.sin().view(1, 1, s, half)
    xf = x.to(torch.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(dtype=x.dtype)


# DSparkDrafter (Inkling-2-Mini 3-Layer RoPE Dense + Rank-256 Markov Head)


@dataclass(slots=True)
class DSparkConfig:
    """Configuration for DSparkDrafter (3L RoPE dense + rnn_hidden rank-256 Markov head)."""

    hidden_size: int
    vocab_size: int
    num_layers: int = 3
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    intermediate_size: int | None = None
    local_layer_indices: tuple[int, ...] = (0, 2)
    full_layer_indices: tuple[int, ...] = (1,)
    local_window_size: int = 1024
    full_window_size: int = 4096
    rope_theta: float = 10000.0
    block_size: int = 8
    markov_rank: int = 256
    tap_visit_indices: tuple[int, ...] = (5, 23, 41, 48)
    confidence_threshold: float = 0.0
    min_drafts: int = 1
    rms_eps: float = 1e-6
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
            )
        kv_h = self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads
        if kv_h < 1 or self.num_attention_heads % kv_h != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_key_value_heads ({kv_h})"
            )
        if self.markov_rank < 1:
            raise ValueError(f"markov_rank must be >= 1, got {self.markov_rank}")
        if not self.tap_visit_indices:
            raise ValueError("tap_visit_indices must be non-empty")

    @property
    def resolved_kv_heads(self) -> int:
        return self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads

    @property
    def resolved_intermediate_size(self) -> int:
        return self.hidden_size * 4 if self.intermediate_size is None else self.intermediate_size


class _DSparkRoPELayer(nn.Module):
    """Single RoPE dense transformer layer for DSparkDrafter with O(1) KV ring rollback."""

    def __init__(self, config: DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        h = config.hidden_size
        n_heads = config.num_attention_heads
        n_kv = config.resolved_kv_heads
        head_dim = h // n_heads
        inter = config.resolved_intermediate_size
        is_local = layer_idx in config.local_layer_indices and layer_idx not in config.full_layer_indices
        win = config.local_window_size if is_local else config.full_window_size

        self.layer_idx = int(layer_idx)
        self.is_local = bool(is_local)
        self.hidden_size = h
        self.num_heads = n_heads
        self.num_kv_heads = n_kv
        self.head_dim = head_dim
        self.rope_theta = float(config.rope_theta)
        self.rms_eps = float(config.rms_eps)

        self.attn_norm_weight = nn.Parameter(torch.ones(h))
        self.q_proj = nn.Linear(h, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, h, bias=False)

        self.mlp_norm_weight = nn.Parameter(torch.ones(h))
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

        self.kv_ring = _SlidingWindowKVRing(window_size=win)

    @property
    def seq_len(self) -> int:
        return self.kv_ring.seq_len

    def crop(self, new_len: int) -> None:
        self.kv_ring.crop(new_len)

    def reset(self) -> None:
        self.kv_ring.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        start_pos = self.kv_ring.seq_len

        h_norm = _rms_norm(x, self.attn_norm_weight, eps=self.rms_eps)
        inp = h_norm.to(dtype=self.q_proj.weight.dtype)

        q = self.q_proj(inp).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_half_split(q, start_pos=start_pos, rope_theta=self.rope_theta)
        k = _apply_rope_half_split(k, start_pos=start_pos, rope_theta=self.rope_theta)

        k_all, v_all = self.kv_ring.update(k.detach(), v.detach())
        kv_len = int(k_all.shape[2])
        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_att = k_all.repeat_interleave(rep, dim=1)
            v_att = v_all.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_all, v_all

        if s == 1:
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            q_pos = torch.arange(s, device=q.device) + max(0, kv_len - s)
            k_pos = torch.arange(kv_len, device=q.device)
            causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=causal_mask)

        merged = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        x = x + self.o_proj(merged).to(dtype=x.dtype)

        m_norm = _rms_norm(x, self.mlp_norm_weight, eps=self.rms_eps)
        m_inp = m_norm.to(dtype=self.gate_proj.weight.dtype)
        x = x + self.down_proj(F.silu(self.gate_proj(m_inp)) * self.up_proj(m_inp)).to(dtype=x.dtype)
        return x


class _DSparkMarkovHead(nn.Module):
    """Rank-256 recurrent Markov head (rnn_hidden) refining DSpark draft hidden states."""

    def __init__(self, hidden_size: int, rank: int = 256) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.h_in_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.tok_in_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.gate_proj = nn.Linear(self.rank * 2, self.rank, bias=True)
        self.cand_proj = nn.Linear(self.rank * 2, self.rank, bias=True)
        self.out_proj = nn.Linear(self.rank, self.hidden_size, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
            self.gate_proj.bias.fill_(-1.0)

    def step(
        self,
        h_vec: torch.Tensor,
        tok_emb: torch.Tensor,
        rnn_hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update rank-256 rnn_hidden and return (refined_hidden, next_rnn_hidden)."""
        w_dtype = self.h_in_proj.weight.dtype
        dev = self.h_in_proj.weight.device
        h_in = h_vec.to(device=dev, dtype=w_dtype)
        e_in = tok_emb.to(device=dev, dtype=w_dtype)
        u = self.h_in_proj(h_in) + self.tok_in_proj(e_in)
        if rnn_hidden is None:
            r_prev = torch.zeros_like(u)
        else:
            r_prev = rnn_hidden.to(device=dev, dtype=w_dtype)
        cat_ur = torch.cat([u, r_prev], dim=-1)
        z = torch.sigmoid(self.gate_proj(cat_ur))
        cand = torch.tanh(self.cand_proj(cat_ur))
        r_next = (1.0 - z) * r_prev + z * cand
        delta = self.out_proj(r_next).to(device=h_vec.device, dtype=h_vec.dtype)
        return h_vec + delta, r_next.detach()


class DSparkDrafter(nn.Module):
    """Inkling-2-Mini / DeepSeek DSpark lossless drafter.

    3-layer RoPE dense transformer (local=[0,2], full=[1]) + rank-256 rnn_hidden Markov head
    tapping logical visits [5, 23, 41, 48], with exact T > 0 proposal distributions,
    per-draft confidence scores for confidence-gated truncation, and O(1) rollback.
    """

    def __init__(
        self,
        config: DSparkConfig,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
    ) -> None:
        super().__init__()
        if lm_head is None and fr_spec_head is None:
            raise ValueError("DSparkDrafter requires lm_head or fr_spec_head")

        self.config = config
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_shared_fr_spec_head", fr_spec_head)

        h = config.hidden_size
        n_taps = len(config.tap_visit_indices)
        self.tap_proj = nn.Linear(n_taps * h, h, bias=False)
        self.tap_norm_weight = nn.Parameter(torch.ones(h))
        self.eh_proj = nn.Linear(h * 2, h, bias=False)
        self.enorm_weight = nn.Parameter(torch.ones(h))
        self.hnorm_weight = nn.Parameter(torch.ones(h))

        self.layers = nn.ModuleList([_DSparkRoPELayer(config, i) for i in range(config.num_layers)])
        self.markov_head = _DSparkMarkovHead(h, rank=config.markov_rank)
        self.final_norm_weight = nn.Parameter(torch.ones(h))

        self._rnn_hidden: torch.Tensor | None = None
        self._step_rnn_snapshots: list[torch.Tensor | None] = []
        self._last_tap_hidden: torch.Tensor | None = None
        self._committed_kv_len: int = 0
        self._pre_draft_kv_len: int = 0
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0
        self.steps: int = 0

    @property
    def embed_tokens(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head(self) -> nn.Module | torch.Tensor | None:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def fr_spec_head(self) -> FRSpecVocabHead | None:
        return object.__getattribute__(self, "_shared_fr_spec_head")

    @property
    def kv_seq_len(self) -> int:
        return self.layers[0].seq_len if len(self.layers) > 0 else 0

    @property
    def rnn_hidden(self) -> torch.Tensor | None:
        return self._rnn_hidden

    @classmethod
    def from_random_init(
        cls,
        config: DSparkConfig,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DSparkDrafter:
        if model is not None:
            if embed_tokens is None:
                embed_tokens = _detect_embed_tokens(model)
            if lm_head is None and fr_spec_head is None:
                lm_head = _detect_lm_head(model)
        if embed_tokens is None:
            embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        if lm_head is None and fr_spec_head is None:
            lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)
        else:
            drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)

        if device is not None or dtype is not None:
            drafter = drafter.to(device=device, dtype=dtype)
        return drafter.eval()

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        config: DSparkConfig,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        strict: bool = False,
    ) -> DSparkDrafter:
        drafter = cls.from_random_init(
            config,
            model=model,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            fr_spec_head=fr_spec_head,
        )
        cleaned: dict[str, torch.Tensor] = {}
        for raw_k, v in state_dict.items():
            k = raw_k
            for prefix in ("dspark.", "mtp.", "drafter.", "model.mtp."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    break
            cleaned[k] = v
        drafter.load_state_dict(cleaned, strict=strict)
        return drafter.eval()

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
        self._rnn_hidden = None
        self._step_rnn_snapshots = []
        self._last_tap_hidden = None
        self._committed_kv_len = 0
        self._pre_draft_kv_len = 0
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        for layer in self.layers:
            layer.crop(target)
        self._committed_kv_len = min(self._committed_kv_len, target)
        if target == 0:
            self._rnn_hidden = None

    def extract_visit_taps(self, target_visits: Any) -> torch.Tensor:
        """Tap logical visits [5, 23, 41, 48] (or fallback indices) and fuse into [B, S, H]."""
        if hasattr(target_visits, "hidden_states") and target_visits.hidden_states is not None:
            target_visits = target_visits.hidden_states

        h = self.config.hidden_size
        n_taps = len(self.config.tap_visit_indices)
        expected_in = n_taps * h

        if isinstance(target_visits, torch.Tensor):
            t = target_visits
            if t.ndim == 1:
                t = t.view(1, 1, -1)
            elif t.ndim == 2:
                t = t.unsqueeze(0)
            if int(t.shape[-1]) == expected_in:
                cat_h = t
            elif int(t.shape[-1]) == h:
                cat_h = t.repeat(1, 1, n_taps)
            else:
                raise ValueError(
                    f"DSpark target_visits last dim {int(t.shape[-1])} incompatible with hidden_size {h}"
                )
        elif isinstance(target_visits, Mapping):
            avail_keys = sorted(int(k) for k in target_visits)
            if not avail_keys:
                raise ValueError("DSpark target_visits mapping is empty")
            taps: list[torch.Tensor] = []
            for vid in self.config.tap_visit_indices:
                if vid in target_visits:
                    v_t = target_visits[vid]
                elif (vid - 1) in target_visits:
                    v_t = target_visits[vid - 1]
                else:
                    nearest = min(avail_keys, key=lambda k: abs(k - vid))
                    v_t = target_visits[nearest]
                taps.append(v_t.unsqueeze(0) if v_t.ndim == 2 else v_t)
            cat_h = torch.cat(taps, dim=-1)
        elif isinstance(target_visits, (tuple, list)):
            n_avail = len(target_visits)
            if n_avail == 0:
                raise ValueError("DSpark target_visits sequence is empty")
            taps = []
            for vid in self.config.tap_visit_indices:
                if vid < n_avail:
                    idx = vid
                elif vid - 1 < n_avail:
                    idx = vid - 1
                else:
                    # Proportionally map visit indices [5, 23, 41, 48] into shorter test models.
                    idx = min(n_avail - 1, max(0, round((vid / max(1, max(self.config.tap_visit_indices))) * (n_avail - 1))))
                v_t = target_visits[idx]
                taps.append(v_t.unsqueeze(0) if v_t.ndim == 2 else v_t)
            cat_h = torch.cat(taps, dim=-1)
        else:
            raise TypeError(f"unsupported target_visits type: {type(target_visits).__name__}")

        w = self.tap_proj.weight
        proj = self.tap_proj(cat_h.to(device=w.device, dtype=w.dtype))
        return _rms_norm(proj, self.tap_norm_weight, eps=self.config.rms_eps).detach()

    def ingest_target_visits(self, target_visits: Any) -> torch.Tensor:
        """Fuse tapped logical visits and store the latest verified context hidden vector."""
        with torch.no_grad():
            fused = self.extract_visit_taps(target_visits)
        self._last_tap_hidden = fused[:, -1:, :].detach()
        return fused

    def _embed_token(self, token_id: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        emb = self.embed_tokens
        if isinstance(emb, torch.Tensor):
            ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=emb.device)
            out = F.embedding(ids, emb)
        else:
            emb_dev = _infer_model_device(emb)
            ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=emb_dev)
            out = emb(ids)
        return out.to(device=device, dtype=dtype)

    def _project_logits(self, h_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fr_spec_head is not None:
            return self.fr_spec_head.draft_logits(h_vec)
        head = self.lm_head
        assert head is not None
        if isinstance(head, torch.Tensor):
            w = head.to(device=h_vec.device)
            logits = F.linear(h_vec.to(dtype=w.dtype), w)
        else:
            head_dev = _infer_model_device(head)
            w = getattr(head, "weight", None)
            inp = h_vec.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else h_vec.dtype)
            logits = head(inp).to(device=h_vec.device)
        return _mask_padding_logits(logits, self.config.valid_vocab_size), None

    def on_accept(self, n_accepted: int) -> int:
        """Commit n_accepted draft steps and roll back rejected KV + rnn_hidden state in O(1)."""
        n_acc = max(0, int(n_accepted))
        self.steps += 1
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)

        new_kv_len = self._pre_draft_kv_len + n_acc
        for layer in self.layers:
            layer.crop(new_kv_len)
        self._committed_kv_len = new_kv_len

        if self._step_rnn_snapshots:
            snap_idx = min(n_acc, len(self._step_rnn_snapshots) - 1)
            snap = self._step_rnn_snapshots[snap_idx]
            self._rnn_hidden = snap.clone() if snap is not None else None
        self._step_rnn_snapshots = []
        return self.kv_seq_len

    def propose_with_dists(
        self,
        last_token_id: int,
        target_visits: Any = None,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """Autoregressively propose up to k tokens with exact q_d and per-draft confidences."""
        if target_visits is not None:
            self.ingest_target_visits(target_visits)

        draft_k = (self.config.block_size - 1) if k is None else int(k)
        if draft_k <= 0:
            self._last_proposed_k = 0
            return [], [], []

        # Ensure any unconfirmed speculative draft KV entries are rolled back before drafting.
        if self.kv_seq_len != self._committed_kv_len:
            for layer in self.layers:
                layer.crop(self._committed_kv_len)

        dev = self.final_norm_weight.device
        dtype = self.final_norm_weight.dtype
        cur_tok = int(last_token_id)
        cur_h = (
            self._last_tap_hidden.to(device=dev, dtype=dtype)
            if self._last_tap_hidden is not None
            else self._embed_token(cur_tok, device=dev, dtype=dtype)
        )
        self._pre_draft_kv_len = self._committed_kv_len
        rnn_state = self._rnn_hidden.clone() if self._rnn_hidden is not None else None
        self._step_rnn_snapshots = [rnn_state.clone() if rnn_state is not None else None]

        eff_thresh = self.config.confidence_threshold if conf_threshold is None else float(conf_threshold)
        eff_min = self.config.min_drafts if min_drafts is None else max(1, int(min_drafts))

        draft_ids: list[int] = []
        dists: list[_DraftDistribution] = []
        confidences: list[float] = []
        cum_conf = 1.0

        with torch.no_grad():
            for _ in range(draft_k):
                tok_emb = self._embed_token(cur_tok, device=dev, dtype=dtype)
                e_norm = _rms_norm(tok_emb, self.enorm_weight, eps=self.config.rms_eps)
                h_norm = _rms_norm(cur_h, self.hnorm_weight, eps=self.config.rms_eps)
                fused = self.eh_proj(torch.cat([e_norm, h_norm], dim=-1).to(dtype=self.eh_proj.weight.dtype)).to(dtype=dtype)

                x = fused
                for layer in self.layers:
                    x = layer(x)

                x_refined, rnn_state = self.markov_head.step(x, tok_emb, rnn_state)
                self._step_rnn_snapshots.append(rnn_state.clone() if rnn_state is not None else None)
                h_out = _rms_norm(x_refined, self.final_norm_weight, eps=self.config.rms_eps)
                vec_h = h_out[0, -1, :]

                logits, top_ids = self._project_logits(vec_h)
                if temperature <= 0.0:
                    probs = F.softmax(logits.to(dtype=torch.float32), dim=-1)
                    local_idx = int(torch.argmax(probs).item())
                    next_tok = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                    conf = float(probs[local_idx].item())
                    dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                else:
                    probs = _logits_to_probs(logits, temperature=temperature, top_p=top_p)
                    local_idx = _sample_from_probs(probs, rng=rng)
                    next_tok = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                    conf = float(probs.max().item())
                    if self.fr_spec_head is not None:
                        q_prob = float(self.fr_spec_head.shortlist_prob(probs, next_tok))
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=q_prob,
                            sub_probs=probs,
                            top_token_ids=self.fr_spec_head.top_token_ids,
                            fr_spec_head=self.fr_spec_head,
                        )
                    else:
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=float(probs[next_tok].item()),
                            full_probs=probs,
                        )

                draft_ids.append(next_tok)
                dists.append(dist)
                confidences.append(conf)
                cur_tok = next_tok
                cur_h = x_refined

                cum_conf *= conf
                if eff_thresh > 0.0 and len(draft_ids) >= eff_min and cum_conf < eff_thresh:
                    break

        self._last_proposed_k = len(draft_ids)
        return draft_ids, dists, confidences

    def propose(
        self,
        anchor_tok: int,
        target_visits: Any = None,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[float]]:
        """Propose draft tokens and per-step confidences."""
        ids, _, confs = self.propose_with_dists(
            last_token_id=anchor_tok,
            target_visits=target_visits,
            k=k,
            temperature=temperature,
            top_p=top_p,
            conf_threshold=conf_threshold,
            min_drafts=min_drafts,
            rng=rng,
        )
        return ids, confs


# DSpineB16Drafter (Block-16 Parallel Drafter with Dynamic Prefix / Tree)


@dataclass(slots=True)
class DSpineB16Config:
    """Configuration for DSpineB16Drafter (block-16 parallel drafter with spine highway)."""

    hidden_size: int
    vocab_size: int
    num_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    intermediate_size: int | None = None
    block_size: int = 16
    conv_group_size: int = 16
    target_layer_ids: tuple[int, ...] = (0, -1)
    window_size: int = 2048
    bilinear_rank: int = 256
    bilinear_top_k: int = 16
    confidence_threshold: float = 0.0
    min_drafts: int = 1
    rms_eps: float = 1e-6
    qwen35_norm: bool = False
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not (2 <= self.block_size <= 16):
            raise ValueError(f"block_size must be in [2, 16], got {self.block_size}")
        if self.conv_group_size < 1:
            raise ValueError(f"conv_group_size must be >= 1, got {self.conv_group_size}")

    def to_dflash2_config(self) -> DFlash2Config:
        valid_b = self.block_size if self.block_size in (2, 4, 6, 8, 16) else 16
        return DFlash2Config(
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            num_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            intermediate_size=self.intermediate_size,
            block_size=valid_b,
            conv_group_size=self.conv_group_size,
            target_layer_ids=self.target_layer_ids,
            window_size=self.window_size,
            bilinear_rank=self.bilinear_rank,
            bilinear_top_k=self.bilinear_top_k,
            rms_eps=self.rms_eps,
            qwen35_norm=self.qwen35_norm,
            valid_vocab_size=self.valid_vocab_size,
        )


class DSpineB16Drafter(nn.Module):
    """Block-16 parallel spine-conditioned drafter with dynamic prefix & tree extraction.

    Adds learned per-slot spine positional embeddings and a gated cross-layer spine
    residual highway over grouped 2-tap dynamic-conv parallel blocks, supporting up to
    15 parallel draft tokens per pass with dynamic confidence prefix truncation and
    zero-extra-FLOP multi-branch tree extraction.
    """

    def __init__(
        self,
        config: DSpineB16Config,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
    ) -> None:
        super().__init__()
        if lm_head is None and fr_spec_head is None:
            raise ValueError("DSpineB16Drafter requires lm_head or fr_spec_head")

        self.config = config
        d2_cfg = config.to_dflash2_config()
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_shared_fr_spec_head", fr_spec_head)

        h = config.hidden_size
        self.feature_sink = FeatureSink(
            hidden_size=h,
            target_layer_ids=config.target_layer_ids,
            window_size=config.window_size,
            rms_eps=config.rms_eps,
            qwen35_norm=config.qwen35_norm,
        )
        self.blocks = nn.ModuleList([DFlash2DraftBlock(d2_cfg) for _ in range(config.num_layers)])
        self.spine_pos_embed = nn.Parameter(torch.zeros(1, config.block_size, h))
        self.spine_gates = nn.Parameter(torch.full((config.num_layers, 1, 1, h), 0.1))
        self.mask_embedding = nn.Parameter(torch.zeros(1, 1, h))
        norm_init = torch.zeros(h) if config.qwen35_norm else torch.ones(h)
        self.final_norm_weight = nn.Parameter(norm_init)
        self.path_selector = BilinearPathSelector(
            vocab_size=config.vocab_size,
            hidden_size=h,
            rank=config.bilinear_rank,
            top_k=config.bilinear_top_k,
        )

        self._pre_ingest_len: int = 0
        self._last_ingest_len: int = 0
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0
        self.steps: int = 0

    @property
    def embed_tokens(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head(self) -> nn.Module | torch.Tensor | None:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def fr_spec_head(self) -> FRSpecVocabHead | None:
        return object.__getattribute__(self, "_shared_fr_spec_head")

    @property
    def seq_len(self) -> int:
        return self.feature_sink.seq_len

    @classmethod
    def from_random_init(
        cls,
        config: DSpineB16Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DSpineB16Drafter:
        if model is not None:
            if embed_tokens is None:
                embed_tokens = _detect_embed_tokens(model)
            if lm_head is None and fr_spec_head is None:
                lm_head = _detect_lm_head(model)
        if embed_tokens is None:
            embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        if lm_head is None and fr_spec_head is None:
            lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)
                with torch.no_grad():
                    nn.init.normal_(drafter.spine_pos_embed, mean=0.0, std=0.02)
                    nn.init.normal_(drafter.mask_embedding, mean=0.0, std=0.02)
        else:
            drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)
            with torch.no_grad():
                nn.init.normal_(drafter.spine_pos_embed, mean=0.0, std=0.02)
                nn.init.normal_(drafter.mask_embedding, mean=0.0, std=0.02)

        if device is not None or dtype is not None:
            drafter = drafter.to(device=device, dtype=dtype)
        return drafter.eval()

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        config: DSpineB16Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        strict: bool = False,
    ) -> DSpineB16Drafter:
        drafter = cls.from_random_init(
            config,
            model=model,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            fr_spec_head=fr_spec_head,
        )
        cleaned: dict[str, torch.Tensor] = {}
        for raw_k, v in state_dict.items():
            k = raw_k
            for prefix in ("dspine.", "dspine_b16.", "drafter."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    break
            cleaned[k] = v
        drafter.load_state_dict(cleaned, strict=strict)
        return drafter.eval()

    def reset(self) -> None:
        self.feature_sink.reset()
        for block in self.blocks:
            block.reset()
        self._pre_ingest_len = 0
        self._last_ingest_len = 0
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        self.feature_sink.crop(new_len)
        for block in self.blocks:
            block.crop(new_len)

    def ingest_target_features(self, target_features: Any) -> torch.Tensor:
        self._pre_ingest_len = self.feature_sink.seq_len
        with torch.no_grad():
            h_ctx = self.feature_sink.update(target_features)
            for block in self.blocks:
                block.update_context_kv(h_ctx)
        self._last_ingest_len = int(h_ctx.shape[1])
        return h_ctx

    def on_accept(self, n_accepted: int, *, total_verified: int | None = None) -> int:
        n_acc = max(0, int(n_accepted))
        self.steps += 1
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if total_verified is not None:
            drop = int(total_verified) - (1 + n_acc)
            if drop > 0:
                self.crop(max(0, self.seq_len - drop))
        elif self._last_ingest_len > 1 + n_acc:
            self.crop(self._pre_ingest_len + 1 + n_acc)
        self._last_ingest_len = 0
        return self.seq_len

    def _embed_anchor(self, anchor_tok: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        emb = self.embed_tokens
        if isinstance(emb, torch.Tensor):
            ids = torch.tensor([[int(anchor_tok)]], dtype=torch.long, device=emb.device)
            out = F.embedding(ids, emb)
        else:
            emb_dev = _infer_model_device(emb)
            ids = torch.tensor([[int(anchor_tok)]], dtype=torch.long, device=emb_dev)
            out = emb(ids)
        return out.to(device=device, dtype=dtype)

    def _project_logits(self, draft_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fr_spec_head is not None:
            return self.fr_spec_head.draft_logits(draft_h)
        return _project_shared_lm_head(self.lm_head, draft_h, self.config.valid_vocab_size), None

    def _forward_spine(self, anchor_tok: int, draft_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        dev = self.final_norm_weight.device
        dtype = self.final_norm_weight.dtype
        anc_emb = self._embed_anchor(anchor_tok, device=dev, dtype=dtype)
        masks = self.mask_embedding.to(device=dev, dtype=dtype).expand(1, draft_k, -1)
        x0 = torch.cat([anc_emb, masks], dim=1)
        slot_len = min(int(x0.shape[1]), int(self.spine_pos_embed.shape[1]))
        pos_emb = self.spine_pos_embed[:, :slot_len, :].to(device=dev, dtype=dtype)
        if slot_len == int(x0.shape[1]):
            spine_base = x0 + pos_emb
        else:
            spine_base = x0.clone()
            spine_base[:, :slot_len, :] = spine_base[:, :slot_len, :] + pos_emb

        x = spine_base
        anchor_state = self.feature_sink.last_state()
        for layer_idx, block in enumerate(self.blocks):
            x = block(x, anchor_state=anchor_state)
            gate = torch.tanh(self.spine_gates[layer_idx]).to(device=dev, dtype=dtype)
            x = x + gate * spine_base

        h_out = _rms_norm(x, self.final_norm_weight, eps=self.config.rms_eps, qwen35_norm=self.config.qwen35_norm)
        draft_h = h_out[0, 1:, :]
        logits, top_ids = self._project_logits(draft_h)
        return draft_h, logits, top_ids

    def propose_with_dists(
        self,
        last_token_id: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """Run one block-16 parallel pass with dynamic confidence prefix and exact q_d."""
        if target_features is not None:
            self.ingest_target_features(target_features)

        draft_k = (self.config.block_size - 1) if k is None else min(int(k), self.config.block_size - 1)
        if draft_k <= 0:
            self._last_proposed_k = 0
            return [], [], []

        with torch.no_grad():
            draft_h, logits, top_ids = self._forward_spine(last_token_id, draft_k)
            if temperature <= 0.0:
                sel_ids, _, _ = self.path_selector.select(
                    logits,
                    draft_h,
                    anchor_id=int(last_token_id),
                    candidate_vocab_ids=top_ids,
                    mode="dp",
                )
                lg_f32 = logits.to(dtype=torch.float32)
                max_probs = torch.exp(lg_f32.amax(dim=-1) - torch.logsumexp(lg_f32, dim=-1))
                draft_ids = [int(t) for t in sel_ids.tolist()]
                confs = [float(c) for c in max_probs.cpu().tolist()]
                dists = [_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True) for tid in draft_ids]
            else:
                draft_ids, step_q, step_cands, chosen_q, confs = self.path_selector.sample_markov(
                    logits,
                    draft_h,
                    anchor_id=int(last_token_id),
                    candidate_vocab_ids=top_ids,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                dists = [
                    _DraftDistribution(
                        token_id=tid,
                        prob_of_token=float(chosen_q[i]),
                        sub_probs=step_q[i],
                        top_token_ids=step_cands[i],
                    )
                    for i, tid in enumerate(draft_ids)
                ]

        eff_thresh = self.config.confidence_threshold if conf_threshold is None else float(conf_threshold)
        eff_min = self.config.min_drafts if min_drafts is None else max(1, int(min_drafts))
        if eff_thresh > 0.0 and draft_ids:
            keep = truncate_by_confidence(draft_ids, confs, conf_threshold=eff_thresh, min_drafts=eff_min)
            draft_ids = draft_ids[:keep]
            dists = dists[:keep]
            confs = confs[:keep]

        self._last_proposed_k = len(draft_ids)
        return draft_ids, dists, confs

    def propose(
        self,
        anchor_tok: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[float]]:
        ids, _, confs = self.propose_with_dists(
            last_token_id=anchor_tok,
            target_features=target_features,
            k=k,
            temperature=temperature,
            top_p=top_p,
            conf_threshold=conf_threshold,
            min_drafts=min_drafts,
            rng=rng,
        )
        return ids, confs

    def propose_tree(
        self,
        anchor_tok: int,
        target_features: Any = None,
        k: int | None = None,
        *,
        max_nodes: int = 16,
        branch_factor: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        topology: str = "ddtree",
        draft_cost: float = 0.0,
        verify_cost_fn: Callable[[int], float] | None = None,
    ) -> SpeculativeTree:
        """Extract a dynamic multi-branch verify tree from one block-16 forward pass."""
        if target_features is not None:
            self.ingest_target_features(target_features)
        draft_k = (self.config.block_size - 1) if k is None else min(int(k), self.config.block_size - 1)
        node_cap = min(16, max(1, int(max_nodes)))
        dev = self.final_norm_weight.device
        if draft_k <= 0 or node_cap <= 1:
            self._last_proposed_k = 0
            return SpeculativeTree.from_chain(anchor_tok, [], device=dev)

        with torch.no_grad():
            draft_h, logits, top_ids = self._forward_spine(anchor_tok, draft_k)
            tree = self.path_selector.extract_candidate_subtree(
                logits,
                draft_h,
                anchor_id=int(anchor_tok),
                candidate_vocab_ids=top_ids,
                max_nodes=node_cap,
                branch_factor=branch_factor,
                temperature=temperature,
                top_p=top_p,
                topology=topology,
                draft_cost=draft_cost,
                verify_cost_fn=verify_cost_fn,
            )
        self._last_proposed_k = tree.num_draft_nodes
        return tree


# DFly2Drafter (Hy4-Flash 5-Layer KV + Index-Share Drafter)


@dataclass(slots=True)
class DFly2Config:
    """Configuration for DFly2Drafter (5-layer KV + sparse Index-Share drafter)."""

    hidden_size: int
    vocab_size: int
    num_layers: int = 5
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    intermediate_size: int | None = None
    block_size: int = 6
    page_size: int = 4
    top_k_blocks: int = 512
    window_size: int = 2048
    confidence_threshold: float = 0.0
    min_drafts: int = 1
    rms_eps: float = 1e-6
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
            )
        kv_h = self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads
        if kv_h < 1 or self.num_attention_heads % kv_h != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_key_value_heads ({kv_h})"
            )

    @property
    def resolved_kv_heads(self) -> int:
        return self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads

    @property
    def resolved_intermediate_size(self) -> int:
        return self.hidden_size * 2 if self.intermediate_size is None else self.intermediate_size


class _DFly2SharedLayer(nn.Module):
    """DFly2 layer reusing target sparse block indices (IndexPool/QSA) with O(1) KV rollback."""

    def __init__(self, config: DFly2Config) -> None:
        super().__init__()
        h = config.hidden_size
        n_heads = config.num_attention_heads
        n_kv = config.resolved_kv_heads
        head_dim = h // n_heads
        inter = config.resolved_intermediate_size

        self.hidden_size = h
        self.num_heads = n_heads
        self.num_kv_heads = n_kv
        self.head_dim = head_dim
        self.page_size = int(config.page_size)
        self.top_k_blocks = int(config.top_k_blocks)
        self.rms_eps = float(config.rms_eps)

        self.attn_norm_weight = nn.Parameter(torch.ones(h))
        self.q_proj = nn.Linear(h, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, h, bias=False)

        self.mlp_norm_weight = nn.Parameter(torch.ones(h))
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

        self.kv_ring = _SlidingWindowKVRing(window_size=config.window_size)

    @property
    def seq_len(self) -> int:
        return self.kv_ring.seq_len

    def crop(self, new_len: int) -> None:
        self.kv_ring.crop(new_len)

    def reset(self) -> None:
        self.kv_ring.reset()

    def _gather_sparse_kv(
        self,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        block_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_len = int(k_all.shape[2])
        if block_indices is None or block_indices.numel() == 0 or kv_len <= self.page_size:
            return k_all, v_all

        blk = block_indices.reshape(-1).to(device=k_all.device, dtype=torch.long)
        if blk.numel() > self.top_k_blocks:
            blk = blk[: self.top_k_blocks]
        offsets = torch.arange(self.page_size, device=k_all.device, dtype=torch.long)
        pos = (blk.unsqueeze(1) * self.page_size + offsets.unsqueeze(0)).reshape(-1)
        pos = pos[(pos >= 0) & (pos < kv_len)]
        # Always retain the trailing local page so newly appended draft tokens stay visible.
        local_tail = torch.arange(max(0, kv_len - self.page_size), kv_len, device=k_all.device, dtype=torch.long)
        pos = torch.unique(torch.cat([pos, local_tail], dim=0), sorted=True)
        if pos.numel() == 0:
            return k_all, v_all
        return k_all.index_select(2, pos), v_all.index_select(2, pos)

    def forward(
        self,
        x: torch.Tensor,
        *,
        block_indices: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        h_norm = _rms_norm(x, self.attn_norm_weight, eps=self.rms_eps)
        inp = h_norm.to(dtype=self.q_proj.weight.dtype)

        q = self.q_proj(inp).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(inp).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k_local, v_local = self.kv_ring.update(k.detach(), v.detach())
        if shared_kv is not None:
            k_sh, v_sh = shared_kv
            k_all = torch.cat([k_sh.to(device=k.device, dtype=k.dtype), k], dim=2)
            v_all = torch.cat([v_sh.to(device=v.device, dtype=v.dtype), v], dim=2)
        else:
            k_all, v_all = k_local, v_local

        k_sel, v_sel = self._gather_sparse_kv(k_all, v_all, block_indices)
        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_att = k_sel.repeat_interleave(rep, dim=1)
            v_att = v_sel.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_sel, v_sel

        attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        merged = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        x = x + self.o_proj(merged).to(dtype=x.dtype)

        m_norm = _rms_norm(x, self.mlp_norm_weight, eps=self.rms_eps)
        m_inp = m_norm.to(dtype=self.gate_proj.weight.dtype)
        x = x + self.down_proj(F.silu(self.gate_proj(m_inp)) * self.up_proj(m_inp)).to(dtype=x.dtype)
        return x


class DFly2Drafter(nn.Module):
    """Hy4-Flash 5-layer KV + sparse Index-Share lossless drafter with O(1) rollback."""

    def __init__(
        self,
        config: DFly2Config,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
    ) -> None:
        super().__init__()
        if lm_head is None and fr_spec_head is None:
            raise ValueError("DFly2Drafter requires lm_head or fr_spec_head")

        self.config = config
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_shared_fr_spec_head", fr_spec_head)

        h = config.hidden_size
        self.enorm_weight = nn.Parameter(torch.ones(h))
        self.hnorm_weight = nn.Parameter(torch.ones(h))
        self.eh_proj = nn.Linear(h * 2, h, bias=False)
        self.layers = nn.ModuleList([_DFly2SharedLayer(config) for _ in range(config.num_layers)])
        self.final_norm_weight = nn.Parameter(torch.ones(h))

        self._last_target_hidden: torch.Tensor | None = None
        self._target_block_indices: torch.Tensor | None = None
        self._shared_target_kv: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None
        self._committed_kv_len: int = 0
        self._pre_draft_kv_len: int = 0
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0
        self.steps: int = 0

    @property
    def embed_tokens(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head(self) -> nn.Module | torch.Tensor | None:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def fr_spec_head(self) -> FRSpecVocabHead | None:
        return object.__getattribute__(self, "_shared_fr_spec_head")

    @property
    def kv_seq_len(self) -> int:
        return self.layers[0].seq_len if len(self.layers) > 0 else 0

    @property
    def target_block_indices(self) -> torch.Tensor | None:
        return self._target_block_indices

    @classmethod
    def from_random_init(
        cls,
        config: DFly2Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DFly2Drafter:
        if model is not None:
            if embed_tokens is None:
                embed_tokens = _detect_embed_tokens(model)
            if lm_head is None and fr_spec_head is None:
                lm_head = _detect_lm_head(model)
        if embed_tokens is None:
            embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        if lm_head is None and fr_spec_head is None:
            lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)
        else:
            drafter = cls(config, embed_tokens=embed_tokens, lm_head=lm_head, fr_spec_head=fr_spec_head)

        if device is not None or dtype is not None:
            drafter = drafter.to(device=device, dtype=dtype)
        return drafter.eval()

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        config: DFly2Config,
        *,
        model: Any = None,
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        strict: bool = False,
    ) -> DFly2Drafter:
        drafter = cls.from_random_init(
            config,
            model=model,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            fr_spec_head=fr_spec_head,
        )
        cleaned: dict[str, torch.Tensor] = {}
        for raw_k, v in state_dict.items():
            k = raw_k
            for prefix in ("dfly2.", "drafter."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    break
            cleaned[k] = v
        drafter.load_state_dict(cleaned, strict=strict)
        return drafter.eval()

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
        self._last_target_hidden = None
        self._target_block_indices = None
        self._shared_target_kv = None
        self._committed_kv_len = 0
        self._pre_draft_kv_len = 0
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        """O(1) rollback of KV rings and sparse target block indices."""
        target = max(0, int(new_len))
        for layer in self.layers:
            layer.crop(target)
        self._committed_kv_len = min(self._committed_kv_len, target)
        if self._target_block_indices is not None:
            max_blk = (target + self.config.page_size - 1) // self.config.page_size
            if max_blk <= 0:
                self._target_block_indices = self._target_block_indices[:0]
            else:
                flat = self._target_block_indices.reshape(-1)
                self._target_block_indices = flat[flat < max_blk]

    def ingest_target_state(
        self,
        target_hidden: torch.Tensor | None = None,
        *,
        target_block_indices: torch.Tensor | Sequence[int] | None = None,
        target_kv: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> None:
        """Ingest target hidden state, sparse block indices (IndexPool), and optional shared KV."""
        if target_hidden is not None:
            h = target_hidden.detach()
            if h.ndim == 1:
                h = h.view(1, 1, -1)
            elif h.ndim == 2:
                h = h[-1:].unsqueeze(0)
            elif h.ndim == 3 and int(h.shape[1]) > 1:
                h = h[:, -1:, :]
            self._last_target_hidden = h
        if target_block_indices is not None:
            if isinstance(target_block_indices, torch.Tensor):
                self._target_block_indices = target_block_indices.detach().to(dtype=torch.long).reshape(-1)
            else:
                self._target_block_indices = torch.tensor(list(target_block_indices), dtype=torch.long)
        if target_kv is not None:
            self._shared_target_kv = list(target_kv)

    def on_accept(self, n_accepted: int) -> int:
        n_acc = max(0, int(n_accepted))
        self.steps += 1
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        new_kv_len = self._pre_draft_kv_len + n_acc
        self.crop(new_kv_len)
        self._committed_kv_len = new_kv_len
        return self.kv_seq_len

    def _embed_token(self, token_id: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        emb = self.embed_tokens
        if isinstance(emb, torch.Tensor):
            ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=emb.device)
            out = F.embedding(ids, emb)
        else:
            emb_dev = _infer_model_device(emb)
            ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=emb_dev)
            out = emb(ids)
        return out.to(device=device, dtype=dtype)

    def _project_logits(self, h_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fr_spec_head is not None:
            return self.fr_spec_head.draft_logits(h_vec)
        head = self.lm_head
        assert head is not None
        if isinstance(head, torch.Tensor):
            w = head.to(device=h_vec.device)
            logits = F.linear(h_vec.to(dtype=w.dtype), w)
        else:
            head_dev = _infer_model_device(head)
            w = getattr(head, "weight", None)
            inp = h_vec.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else h_vec.dtype)
            logits = head(inp).to(device=h_vec.device)
        return _mask_padding_logits(logits, self.config.valid_vocab_size), None

    def propose_with_dists(
        self,
        last_token_id: int,
        target_hidden: torch.Tensor | None = None,
        k: int | None = None,
        *,
        target_block_indices: torch.Tensor | Sequence[int] | None = None,
        target_kv: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """Autoregressively draft up to k tokens reusing target sparse block indices & KV."""
        if target_hidden is not None or target_block_indices is not None or target_kv is not None:
            self.ingest_target_state(
                target_hidden, target_block_indices=target_block_indices, target_kv=target_kv
            )

        draft_k = (self.config.block_size - 1) if k is None else int(k)
        if draft_k <= 0:
            self._last_proposed_k = 0
            return [], [], []

        if self.kv_seq_len != self._committed_kv_len:
            for layer in self.layers:
                layer.crop(self._committed_kv_len)

        dev = self.final_norm_weight.device
        dtype = self.final_norm_weight.dtype
        cur_tok = int(last_token_id)
        cur_h = (
            self._last_target_hidden.to(device=dev, dtype=dtype)
            if self._last_target_hidden is not None
            else self._embed_token(cur_tok, device=dev, dtype=dtype)
        )
        self._pre_draft_kv_len = self._committed_kv_len

        eff_thresh = self.config.confidence_threshold if conf_threshold is None else float(conf_threshold)
        eff_min = self.config.min_drafts if min_drafts is None else max(1, int(min_drafts))

        draft_ids: list[int] = []
        dists: list[_DraftDistribution] = []
        confidences: list[float] = []
        cum_conf = 1.0

        with torch.no_grad():
            for _ in range(draft_k):
                tok_emb = self._embed_token(cur_tok, device=dev, dtype=dtype)
                e_norm = _rms_norm(tok_emb, self.enorm_weight, eps=self.config.rms_eps)
                h_norm = _rms_norm(cur_h, self.hnorm_weight, eps=self.config.rms_eps)
                x = self.eh_proj(torch.cat([e_norm, h_norm], dim=-1).to(dtype=self.eh_proj.weight.dtype)).to(dtype=dtype)

                for l_idx, layer in enumerate(self.layers):
                    sh_kv = (
                        self._shared_target_kv[l_idx]
                        if (self._shared_target_kv is not None and l_idx < len(self._shared_target_kv))
                        else None
                    )
                    x = layer(x, block_indices=self._target_block_indices, shared_kv=sh_kv)

                h_out = _rms_norm(x, self.final_norm_weight, eps=self.config.rms_eps)
                vec_h = h_out[0, -1, :]
                logits, top_ids = self._project_logits(vec_h)

                if temperature <= 0.0:
                    probs = F.softmax(logits.to(dtype=torch.float32), dim=-1)
                    local_idx = int(torch.argmax(probs).item())
                    next_tok = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                    conf = float(probs[local_idx].item())
                    dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                else:
                    probs = _logits_to_probs(logits, temperature=temperature, top_p=top_p)
                    local_idx = _sample_from_probs(probs, rng=rng)
                    next_tok = int(top_ids[local_idx].item()) if top_ids is not None else local_idx
                    conf = float(probs.max().item())
                    if self.fr_spec_head is not None:
                        q_prob = float(self.fr_spec_head.shortlist_prob(probs, next_tok))
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=q_prob,
                            sub_probs=probs,
                            top_token_ids=self.fr_spec_head.top_token_ids,
                            fr_spec_head=self.fr_spec_head,
                        )
                    else:
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=float(probs[next_tok].item()),
                            full_probs=probs,
                        )

                draft_ids.append(next_tok)
                dists.append(dist)
                confidences.append(conf)
                cur_tok = next_tok
                cur_h = x

                cum_conf *= conf
                if eff_thresh > 0.0 and len(draft_ids) >= eff_min and cum_conf < eff_thresh:
                    break

        self._last_proposed_k = len(draft_ids)
        return draft_ids, dists, confidences

    def propose(
        self,
        anchor_tok: int,
        target_hidden: torch.Tensor | None = None,
        k: int | None = None,
        *,
        target_block_indices: torch.Tensor | Sequence[int] | None = None,
        target_kv: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[float]]:
        ids, _, confs = self.propose_with_dists(
            last_token_id=anchor_tok,
            target_hidden=target_hidden,
            k=k,
            target_block_indices=target_block_indices,
            target_kv=target_kv,
            temperature=temperature,
            top_p=top_p,
            conf_threshold=conf_threshold,
            min_drafts=min_drafts,
            rng=rng,
        )
        return ids, confs


# Cohere Temporal-Overlap Adaptive M Controller (M in {1, 2, 4, 6, 8, 16})


# Zero-VRAM Tier 1 & Tier 1.5 Speculators: SAM, AgSpec, and Token Recycling


class _SAMAutomaton:
    """Online Suffix Automaton supporting O(1) amortized append and O(1) cursor transition."""

    __slots__ = ("cur_len", "cur_state", "end_pos", "last", "length", "link", "max_tokens", "next", "tokens")

    def __init__(self, max_tokens: int = 131072) -> None:
        self.max_tokens = max(256, int(max_tokens))
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.end_pos: list[int] = [-1]
        self.tokens: list[int] = []
        self.last: int = 0
        self.cur_state: int = 0
        self.cur_len: int = 0

    def reset(self) -> None:
        self.next = [{}]
        self.link = [-1]
        self.length = [0]
        self.end_pos = [-1]
        self.tokens = []
        self.last = 0
        self.cur_state = 0
        self.cur_len = 0

    def reset_cursor(self) -> None:
        self.cur_state = 0
        self.cur_len = 0

    def advance_cursor(self, token_id: int) -> tuple[int, int]:
        """Advance the match cursor by one token in amortized O(1); returns (state, match_len)."""
        tok = int(token_id)
        st = self.cur_state
        ml = self.cur_len
        while st != -1 and tok not in self.next[st]:
            st = self.link[st]
            ml = self.length[st] if st != -1 else 0
        if st == -1:
            self.cur_state = 0
            self.cur_len = 0
        else:
            self.cur_state = self.next[st][tok]
            self.cur_len = ml + 1
        return self.cur_state, self.cur_len

    def extend(self, token_id: int) -> None:
        """Append one token to the suffix automaton in amortized O(1)."""
        if len(self.tokens) >= self.max_tokens:
            # Keep the most recent half so long sessions stay bounded in RAM.
            tail = self.tokens[-(self.max_tokens // 2) :]
            self.reset()
            for t in tail:
                self.extend(t)
        tok = int(token_id)
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.next)
        self.next.append({})
        self.link.append(0)
        self.length.append(self.length[self.last] + 1)
        self.end_pos.append(pos)

        p = self.last
        while p != -1 and tok not in self.next[p]:
            self.next[p][tok] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next[p][tok]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.next)
                self.next.append(dict(self.next[q]))
                self.link.append(self.link[q])
                self.length.append(self.length[p] + 1)
                self.end_pos.append(self.end_pos[q])
                while p != -1 and self.next[p].get(tok) == q:
                    self.next[p][tok] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone
        self.last = cur

    def query_suffix(self, history: Sequence[int], max_probe: int = 32) -> tuple[int, int]:
        """Match the longest suffix of history that has a valid continuation inside this SAM."""
        n = len(history)
        if n == 0 or not self.tokens:
            return -1, 0
        # Walk backwards from the most recent tokens up to max_probe to find longest matching state.
        # For a dynamic SAM matching the same stream, we exclude the very end position of the stream.
        start_idx = max(0, n - int(max_probe))
        st = 0
        ml = 0
        for idx in range(start_idx, n):
            tok = int(history[idx])
            while st != -1 and tok not in self.next[st]:
                st = self.link[st]
                ml = self.length[st] if st != -1 else 0
            if st == -1:
                st = 0
                ml = 0
            else:
                st = self.next[st][tok]
                ml += 1
        return st, ml

    def continuation_from_state(
        self,
        state: int,
        match_len: int,
        *,
        max_draft: int,
        min_match_len: int = 2,
        exclude_tail: bool = False,
    ) -> tuple[list[int], int]:
        """Extract up to max_draft continuation tokens from a matched SAM state."""
        if state <= 0 or match_len < min_match_len or max_draft <= 0:
            return [], 0
        n_toks = len(self.tokens)
        st = state
        eff_len = match_len
        while st > 0 and eff_len >= min_match_len:
            ep = self.end_pos[st]
            if ep >= 0 and ep + 1 < n_toks and (not exclude_tail or ep < n_toks - 1):
                end_slice = min(n_toks, ep + 1 + int(max_draft))
                draft = self.tokens[ep + 1 : end_slice]
                if draft:
                    return draft, eff_len
            st = self.link[st]
            eff_len = self.length[st] if st > 0 else 0
        return [], 0


class SAMSpeculator:
    """O(1) Suffix Automaton drafter (SAM-Decoding, arXiv:2411.10666).

    Maintains a dynamic SAM over the active prompt/generation stream plus an optional
    static SAM over session/workspace context so longest-suffix retrieval runs in O(1)
    per token without linear history scans.
    """

    def __init__(
        self,
        *,
        min_match_len: int = 2,
        max_probe: int = 32,
        max_dynamic_tokens: int = 65536,
        max_static_tokens: int = 262144,
    ) -> None:
        self.min_match_len = max(1, int(min_match_len))
        self.max_probe = max(2, int(max_probe))
        self._dyn = _SAMAutomaton(max_tokens=max_dynamic_tokens)
        self._static = _SAMAutomaton(max_tokens=max_static_tokens)
        self._has_static = False

    def reset_request(self, *, clear_static: bool = False) -> None:
        self._dyn.reset()
        self._static.reset_cursor()
        if clear_static:
            self._static.reset()
            self._has_static = False

    def reset(self) -> None:
        self.reset_request(clear_static=False)

    def add_static_tokens(self, token_ids: Sequence[int]) -> None:
        """Index static reference/workspace tokens into the persistent static SAM."""
        if not token_ids:
            return
        for tok in token_ids:
            self._static.extend(int(tok))
        self._static.reset_cursor()
        self._has_static = True

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        for tok in token_ids:
            ti = int(tok)
            self._dyn.extend(ti)
            if self._has_static:
                self._static.advance_cursor(ti)

    def propose(
        self,
        history: Sequence[int] | None = None,
        *,
        max_draft: int = 8,
    ) -> tuple[list[int], int]:
        """Return (draft_tokens, match_len) using dynamic + static SAM lookup."""
        k_cap = max(0, int(max_draft))
        if k_cap <= 0:
            return [], 0

        best_draft: list[int] = []
        best_match = 0

        # Dynamic SAM: walk suffix link from the current stream end so we match prior occurrences.
        if self._dyn.tokens:
            if history is not None and len(history) != len(self._dyn.tokens):
                st, ml = self._dyn.query_suffix(history, max_probe=self.max_probe)
                d_dyn, m_dyn = self._dyn.continuation_from_state(
                    st,
                    ml,
                    max_draft=k_cap,
                    min_match_len=self.min_match_len,
                    exclude_tail=True,
                )
            else:
                st = self._dyn.link[self._dyn.last]
                ml = self._dyn.length[st] if st > 0 else 0
                d_dyn, m_dyn = self._dyn.continuation_from_state(
                    st,
                    ml,
                    max_draft=k_cap,
                    min_match_len=self.min_match_len,
                    exclude_tail=True,
                )
            if d_dyn and m_dyn > best_match:
                best_draft, best_match = d_dyn, m_dyn

        # Static SAM: O(1) cursor lookup (or fallback query if history supplied out-of-band).
        if self._has_static:
            if history is not None and not self._dyn.tokens:
                st_s, ml_s = self._static.query_suffix(history, max_probe=self.max_probe)
            else:
                st_s, ml_s = self._static.cur_state, self._static.cur_len
            d_stat, m_stat = self._static.continuation_from_state(
                st_s,
                ml_s,
                max_draft=k_cap,
                min_match_len=self.min_match_len,
                exclude_tail=False,
            )
            if d_stat and m_stat > best_match:
                best_draft, best_match = d_stat, m_stat

        return best_draft, best_match


class AgSpecIndex:
    """Emission-form workspace/diff retrieval speculator (AgSpec, arXiv:2610.01108).

    Indexes workspace files and tool outputs both verbatim and in unified-diff emission
    format ('+' and ' ' line-prefixed variants) into a SAMSpeculator, and scales the
    draft length cap online from verification acceptance feedback.
    """

    def __init__(
        self,
        *,
        min_match_len: int = 2,
        min_cap: int = 2,
        max_cap: int = 16,
        init_cap: int = 6,
        alpha: float = 1.5,
    ) -> None:
        self.sam = SAMSpeculator(min_match_len=min_match_len)
        self.min_cap = max(1, int(min_cap))
        self.max_cap = max(self.min_cap, int(max_cap))
        self.current_cap = max(self.min_cap, min(self.max_cap, int(init_cap)))
        self.alpha = max(0.5, float(alpha))
        self._ema_accept = 0.65
        self._indexed_docs = 0

    def reset_request(self) -> None:
        self.sam.reset_request(clear_static=False)

    def reset(self) -> None:
        self.reset_request()

    @staticmethod
    def _format_diff_variants(text: str) -> tuple[str, str]:
        lines = text.splitlines(keepends=True)
        plus_lines = "".join("+" + ln for ln in lines)
        ctx_lines = "".join(" " + ln for ln in lines)
        return plus_lines, ctx_lines

    def add_workspace_text(
        self,
        text: str,
        encode_fn: Callable[[str], Sequence[int]],
        *,
        emit_diff_variants: bool = True,
        separator_token: int | None = None,
    ) -> int:
        """Index text (and optional unified-diff emission variants) into the static SAM."""
        if not text:
            return 0
        chunks: list[str] = [text]
        if emit_diff_variants:
            plus_v, ctx_v = self._format_diff_variants(text)
            chunks.append(plus_v)
            chunks.append(ctx_v)
        added = 0
        for idx, chunk in enumerate(chunks):
            toks = [int(t) for t in encode_fn(chunk)]
            if toks:
                if separator_token is not None and (self._indexed_docs > 0 or idx > 0):
                    self.sam.add_static_tokens([int(separator_token)])
                self.sam.add_static_tokens(toks)
                added += len(toks)
        self._indexed_docs += 1
        return added

    def add_workspace_tokens(self, token_ids: Sequence[int]) -> None:
        self.sam.add_static_tokens(token_ids)
        self._indexed_docs += 1

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        self.sam.observe_tokens(token_ids)

    def on_verify(self, k_drafted: int, n_accepted: int) -> None:
        """Online verification-feedback cap scaling (AgSpec)."""
        k = int(k_drafted)
        if k <= 0:
            return
        ratio = float(max(0, min(k, int(n_accepted)))) / float(k)
        self._ema_accept = 0.70 * self._ema_accept + 0.30 * ratio
        if self._ema_accept >= 0.72 and int(n_accepted) == k:
            self.current_cap = min(self.max_cap, self.current_cap + 2)
        elif self._ema_accept >= 0.65:
            self.current_cap = min(self.max_cap, self.current_cap + 1)
        elif self._ema_accept < 0.35:
            self.current_cap = max(self.min_cap, self.current_cap - 1)

    def propose(
        self,
        history: Sequence[int] | None = None,
        *,
        max_draft: int | None = None,
    ) -> tuple[list[int], int]:
        eff_cap = self.current_cap if max_draft is None else min(self.current_cap, int(max_draft))
        if eff_cap <= 0:
            return [], 0
        draft, match_len = self.sam.propose(history, max_draft=eff_cap)
        if not draft:
            return [], 0
        scaled_k = min(len(draft), eff_cap, max(1, round(self.alpha * match_len)))
        return draft[:scaled_k], match_len


class TokenRecyclingSpeculator:
    """Zero-VRAM <2.3 MB Token Recycling adjacency drafter (ACL 2025, arXiv:2408.08696)
    with Goose anisotropic spine tree topology (COLM 2026, arXiv:2604.02047).

    Maintains a tag-checked direct-mapped top-k (k=8) successor table plus a compact
    bounded bigram cache updated directly from target verification/decode logits, and
    emits Goose anisotropic spine trees (or BFS fallback trees / top-1 chains) within
    max_nodes <= 16.
    """

    def __init__(
        self,
        *,
        top_k: int = 8,
        table_slots: int = 65536,
        max_nodes: int = 8,
        max_depth: int = 4,
        branch_profile: Sequence[int] = (3, 2, 1, 1),
        max_bigram_entries: int = 1024,
    ) -> None:
        self.top_k = max(1, min(16, int(top_k)))
        # Power-of-two direct-mapped table keeps RAM <= 2.25 MB even for 262K vocabs.
        slots = 1
        target = max(256, int(table_slots))
        while slots < target:
            slots <<= 1
        self.table_slots = slots
        self._slot_mask = slots - 1
        self.max_nodes = max(2, int(max_nodes))
        self.max_depth = max(1, int(max_depth))
        self.branch_profile = tuple(max(1, int(b)) for b in branch_profile)
        self._max_bigram_entries = max(0, int(max_bigram_entries))
        self._keys = array("i", [-1]) * slots
        self._adj = array("i", [-1]) * (slots * self.top_k)
        self._bigram_adj: dict[tuple[int, int], tuple[int, ...]] = {}
        self.updates: int = 0

    @property
    def ram_bytes(self) -> int:
        bigram_bytes = len(self._bigram_adj) * (2 + self.top_k) * 4
        return (len(self._keys) + len(self._adj)) * 4 + bigram_bytes

    def reset(self) -> None:
        self._keys = array("i", [-1]) * self.table_slots
        self._adj = array("i", [-1]) * (self.table_slots * self.top_k)
        self._bigram_adj.clear()
        self.updates = 0

    def update_row(self, token_id: int, successors: Sequence[int]) -> None:
        tok = int(token_id)
        if tok < 0 or not successors:
            return
        slot = tok & self._slot_mask
        self._keys[slot] = tok
        base = slot * self.top_k
        limit = min(self.top_k, len(successors))
        for i in range(limit):
            self._adj[base + i] = int(successors[i])
        for i in range(limit, self.top_k):
            self._adj[base + i] = -1
        self.updates += 1

    def update_bigram_row(self, prev_token_id: int, token_id: int, successors: Sequence[int]) -> None:
        """Record a bounded bigram transition (prev_tok, cur_tok) -> top-k successors."""
        p_tok = int(prev_token_id)
        tok = int(token_id)
        if self._max_bigram_entries <= 0 or p_tok < 0 or tok < 0 or not successors:
            return
        key = (p_tok, tok)
        if key not in self._bigram_adj and len(self._bigram_adj) >= self._max_bigram_entries:
            oldest = next(iter(self._bigram_adj))
            del self._bigram_adj[oldest]
        self._bigram_adj[key] = tuple(int(s) for s in successors[: self.top_k])

    def get_successors(self, token_id: int, prev_token_id: int | None = None) -> list[int]:
        tok = int(token_id)
        if tok < 0:
            return []
        if prev_token_id is not None and self._bigram_adj:
            b_row = self._bigram_adj.get((int(prev_token_id), tok))
            if b_row:
                return list(b_row)
        slot = tok & self._slot_mask
        if self._keys[slot] != tok:
            return []
        base = slot * self.top_k
        out: list[int] = []
        for i in range(self.top_k):
            v = self._adj[base + i]
            if v < 0:
                break
            out.append(v)
        return out

    def update_from_logits(
        self,
        prev_tokens: Sequence[int],
        target_logits: torch.Tensor,
        *,
        valid_vocab_size: int | None = None,
    ) -> None:
        """Update adjacency rows from [M, V] or [1, M, V] target logits in one topk call."""
        if not prev_tokens or target_logits.numel() == 0:
            return
        logits = target_logits[0] if target_logits.ndim == 3 else target_logits
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        n_rows = min(len(prev_tokens), int(logits.shape[0]))
        if n_rows <= 0:
            return
        sub = logits[:n_rows]
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(sub.shape[-1]):
            sub = sub[:, : int(valid_vocab_size)]
        k_eff = min(self.top_k, int(sub.shape[-1]))
        if k_eff <= 0:
            return
        with torch.no_grad():
            top_idx = torch.topk(sub.detach(), k=k_eff, dim=-1).indices
            rows = top_idx.cpu().tolist()
        for i in range(n_rows):
            tok_i = int(prev_tokens[i])
            self.update_row(tok_i, rows[i])
            if i >= 1:
                self.update_bigram_row(int(prev_tokens[i - 1]), tok_i, rows[i])

    def propose_tree(
        self,
        anchor_tok: int,
        *,
        max_nodes: int | None = None,
        max_depth: int | None = None,
        device: torch.device | None = None,
        topology: str = "goose",
        spine_tokens: Sequence[int] | None = None,
        prev_tok: int | None = None,
    ) -> SpeculativeTree:
        """Construct a draft tree rooted at anchor_tok using recycled successor rows.

        Supports topology="goose" (COLM 2026, arXiv:2604.02047: deep anisotropic top-1/top-2
        spine plus root-concentrated shallow high-rank side branches within max_nodes <= 16)
        and fallback topology="bfs" (static isotropic branch_profile BFS).
        """
        if topology not in ("goose", "bfs"):
            raise ValueError(f"topology must be 'goose' or 'bfs', got {topology!r}")
        raw_cap = self.max_nodes if max_nodes is None else max(1, int(max_nodes))
        node_cap = min(16, raw_cap) if topology == "goose" else raw_cap

        token_ids: list[int] = [int(anchor_tok)]
        parent_indices: list[int] = [-1]
        depths: list[int] = [0]
        scores: list[float] = [0.0]
        children: list[list[int]] = [[]]
        node_dists: list[_DraftDistribution | None] = [None]

        if node_cap <= 1:
            anc, sanc = _build_tree_ancestor_masks(parent_indices, device=device)
            return SpeculativeTree(
                token_ids=token_ids,
                parent_indices=parent_indices,
                depths=depths,
                scores=scores,
                children=children,
                ancestor_mask=anc,
                strict_ancestor_mask=sanc,
                node_dists=node_dists,
            )

        if topology == "bfs":
            depth_cap = self.max_depth if max_depth is None else max(1, int(max_depth))
            frontier: deque[int] = deque([0])
            while frontier and len(token_ids) < node_cap:
                u = frontier.popleft()
                d_u = depths[u]
                if d_u >= depth_cap:
                    continue
                p_u = prev_tok if u == 0 else token_ids[parent_indices[u]]
                succs = self.get_successors(token_ids[u], prev_token_id=p_u)
                if not succs:
                    continue
                b_lim = self.branch_profile[min(d_u, len(self.branch_profile) - 1)]
                seen_siblings: set[int] = set()
                added = 0
                for rank, nxt_tok in enumerate(succs):
                    if len(token_ids) >= node_cap or added >= b_lim:
                        break
                    if nxt_tok in seen_siblings:
                        continue
                    seen_siblings.add(nxt_tok)
                    child_id = len(token_ids)
                    token_ids.append(nxt_tok)
                    parent_indices.append(u)
                    depths.append(d_u + 1)
                    scores.append(scores[u] - 0.1 * float(rank + 1))
                    children.append([])
                    children[u].append(child_id)
                    node_dists.append(_DraftDistribution(token_id=nxt_tok, prob_of_token=1.0, is_point_mass=True))
                    frontier.append(child_id)
                    added += 1

            anc, sanc = _build_tree_ancestor_masks(parent_indices, device=device)
            return SpeculativeTree(
                token_ids=token_ids,
                parent_indices=parent_indices,
                depths=depths,
                scores=scores,
                children=children,
                ancestor_mask=anc,
                strict_ancestor_mask=sanc,
                node_dists=node_dists,
            )

        # Goose anisotropic spine tree (COLM 2026, arXiv:2604.02047).
        if max_depth is not None:
            depth_cap = max(1, int(max_depth))
        else:
            depth_cap = max(self.max_depth, min(node_cap - 1, max(6, (node_cap * 2) // 3)))

        if spine_tokens:
            spine_target = min(len(spine_tokens), depth_cap, max(1, (node_cap * 2) // 3))
        else:
            spine_target = min(depth_cap, max(2, (node_cap + 1) // 2))

        spine_nodes: list[int] = [0]
        sibling_sets: dict[int, set[int]] = {0: set()}
        spine_visited: set[int] = {int(anchor_tok)}

        # Phase 1: Deep primary spine (suffix/SAM spine if supplied, else top-1 recycled chain).
        cur_node = 0
        for step in range(spine_target):
            if len(token_ids) >= node_cap or depths[cur_node] >= depth_cap:
                break
            if spine_tokens is not None and step < len(spine_tokens):
                nxt_tok = int(spine_tokens[step])
            else:
                p_cur = prev_tok if cur_node == 0 else token_ids[parent_indices[cur_node]]
                succs = self.get_successors(token_ids[cur_node], prev_token_id=p_cur)
                if not succs:
                    break
                nxt_tok = -1
                for cand in succs:
                    if cand not in spine_visited:
                        nxt_tok = int(cand)
                        break
                if nxt_tok < 0:
                    nxt_tok = int(succs[0])
                    if nxt_tok in sibling_sets.setdefault(cur_node, set()):
                        break
            if nxt_tok in sibling_sets.setdefault(cur_node, set()):
                break
            child_id = len(token_ids)
            token_ids.append(nxt_tok)
            parent_indices.append(cur_node)
            depths.append(depths[cur_node] + 1)
            scores.append(scores[cur_node] - 0.05)
            children.append([])
            children[cur_node].append(child_id)
            sibling_sets[cur_node].add(nxt_tok)
            sibling_sets[child_id] = set()
            node_dists.append(_DraftDistribution(token_id=nxt_tok, prob_of_token=1.0, is_point_mass=True))
            spine_nodes.append(child_id)
            spine_visited.add(nxt_tok)
            cur_node = child_id

        # Phase 2: Root-concentrated monotone-decreasing side branches off spine nodes (1/i harmonic).
        w0 = max(3, min(self.top_k, max(3, node_cap // 3)))
        side_queue: deque[int] = deque()
        for sp_idx, u in enumerate(spine_nodes):
            if len(token_ids) >= node_cap:
                break
            d_u = depths[u]
            if d_u >= depth_cap:
                continue
            p_u = prev_tok if u == 0 else token_ids[parent_indices[u]]
            succs = self.get_successors(token_ids[u], prev_token_id=p_u)
            if not succs:
                continue
            width_lim = max(1, round(float(w0) / float(sp_idx + 1)))
            if sp_idx == 1:
                width_lim = max(2, width_lim)
            seen_u = sibling_sets.setdefault(u, set())
            for rank, nxt_tok in enumerate(succs):
                if len(token_ids) >= node_cap or len(children[u]) >= width_lim:
                    break
                if nxt_tok in seen_u:
                    continue
                seen_u.add(nxt_tok)
                child_id = len(token_ids)
                token_ids.append(nxt_tok)
                parent_indices.append(u)
                depths.append(d_u + 1)
                scores.append(scores[u] - 0.15 * float(rank + 1))
                children.append([])
                children[u].append(child_id)
                sibling_sets[child_id] = set()
                node_dists.append(_DraftDistribution(token_id=nxt_tok, prob_of_token=1.0, is_point_mass=True))
                side_queue.append(child_id)

        # Phase 3: Shallow continuation off side branches if budget remains (e.g., short spine).
        while side_queue and len(token_ids) < node_cap:
            u = side_queue.popleft()
            d_u = depths[u]
            if d_u >= depth_cap:
                continue
            p_u = token_ids[parent_indices[u]] if parent_indices[u] >= 0 else prev_tok
            succs = self.get_successors(token_ids[u], prev_token_id=p_u)
            if not succs:
                continue
            b_lim = self.branch_profile[min(d_u, len(self.branch_profile) - 1)]
            seen_u = sibling_sets.setdefault(u, set())
            for rank, nxt_tok in enumerate(succs):
                if len(token_ids) >= node_cap or len(children[u]) >= b_lim:
                    break
                if nxt_tok in seen_u:
                    continue
                seen_u.add(nxt_tok)
                child_id = len(token_ids)
                token_ids.append(nxt_tok)
                parent_indices.append(u)
                depths.append(d_u + 1)
                scores.append(scores[u] - 0.15 * float(rank + 1))
                children.append([])
                children[u].append(child_id)
                sibling_sets[child_id] = set()
                node_dists.append(_DraftDistribution(token_id=nxt_tok, prob_of_token=1.0, is_point_mass=True))
                side_queue.append(child_id)

        anc, sanc = _build_tree_ancestor_masks(parent_indices, device=device)
        return SpeculativeTree(
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            scores=scores,
            children=children,
            ancestor_mask=anc,
            strict_ancestor_mask=sanc,
            node_dists=node_dists,
        )

    def propose_chain(self, anchor_tok: int, max_draft: int = 4, prev_tok: int | None = None) -> list[int]:
        """Follow top-1 recycled transitions for chain-only backends."""
        k_cap = max(0, int(max_draft))
        if k_cap <= 0:
            return []
        cur = int(anchor_tok)
        prev = prev_tok
        out: list[int] = []
        visited: set[int] = {cur}
        for _ in range(k_cap):
            succs = self.get_successors(cur, prev_token_id=prev)
            if not succs:
                break
            nxt = succs[0]
            out.append(nxt)
            if nxt in visited:
                break
            visited.add(nxt)
            prev = cur
            cur = nxt
        return out


def _resolve_node_experts(
    token_ids: Sequence[int],
    predicted_experts: Mapping[int, Sequence[int]] | None,
) -> list[set[int]]:
    """Map predicted_experts (keyed either by node index or token ID) to per-node expert sets."""
    n = len(token_ids)
    if not predicted_experts or n == 0:
        return [set() for _ in range(n)]
    use_node_idx = all(i in predicted_experts for i in range(n))
    out: list[set[int]] = []
    for i, tid in enumerate(token_ids):
        if use_node_idx:
            raw = predicted_experts.get(i, ())
        elif int(tid) in predicted_experts:
            raw = predicted_experts[int(tid)]
        else:
            raw = predicted_experts.get(i, ())
        out.append({int(e) for e in raw})
    return out


def _tier_extra_expert_unit_cost(tier_cost_summary: Mapping[str, float] | None) -> float:
    """Return normalized marginal cost multiplier for a newly activated expert."""
    if not tier_cost_summary:
        return 1.0
    hot_ms = max(1e-6, float(tier_cost_summary.get("hot_ms", 1.0)))
    pcie_ms = max(0.0, float(tier_cost_summary.get("pcie_ms", 0.0)))
    cold_ms = max(0.0, float(tier_cost_summary.get("cold_miss_ms", pcie_ms)))
    return max(1.0, (hot_ms + max(cold_ms, pcie_ms)) / hot_ms)


def evict_prune_tree(
    tree: SpeculativeTree,
    *,
    expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
    predicted_experts: Mapping[int, Sequence[int]] | None = None,
    tier_cost_summary: Mapping[str, float] | None = None,
    node_probs: Sequence[float] | None = None,
    allowed_buckets: Sequence[int] | None = None,
    routing_penalty_alpha: float = 0.5,
    moe_weight_frac: float = 0.45,
    dense_m_slope: float = 0.03,
    max_unique_experts: int | None = None,
    min_nodes: int = 1,
) -> tuple[SpeculativeTree, dict[int, list[int]] | None]:
    """Pure draft-side EVICT ancestor-closed tree truncation (arXiv:2605.00342) combined
    with S2-MoE Component-1 routing-similarity branch pruning (arXiv:2608.15018).

    100% strictly lossless: only prunes candidate draft nodes before target verification
    while preserving ancestor closure, distinct sibling tokens, and topological ordering.
    Returns (pruned_tree, pruned_predicted_experts).
    """
    n_orig = tree.num_nodes
    if n_orig <= 1:
        pred_map = (
            dict(predicted_experts)
            if predicted_experts is not None
            else (expert_predictor(tree.token_ids) if expert_predictor is not None else None)
        )
        return tree, {int(k): [int(e) for e in v] for k, v in pred_map.items()} if pred_map is not None else None

    raw_pred = (
        predicted_experts
        if predicted_experts is not None
        else (expert_predictor(tree.token_ids) if expert_predictor is not None else None)
    )
    node_exps = _resolve_node_experts(tree.token_ids, raw_pred)
    has_exps = any(bool(s) for s in node_exps)
    unit_extra = _tier_extra_expert_unit_cost(tier_cost_summary)
    alpha = max(0.0, float(routing_penalty_alpha))
    min_keep = max(1, min(n_orig, int(min_nodes)))

    # Derive cumulative node survival probabilities p_cum(v) in (0, 1].
    p_cum: list[float] = [1.0] * n_orig
    for u in range(1, n_orig):
        if node_probs is not None and u < len(node_probs):
            p_cum[u] = min(1.0, max(0.0, float(node_probs[u])))
        elif u < len(tree.scores) and float(tree.scores[u]) < 0.0:
            p_cum[u] = min(1.0, max(1e-6, math.exp(max(-40.0, float(tree.scores[u])))))
        else:
            p_cum[u] = 0.75 ** max(1, int(tree.depths[u]))

    # S2-MoE Component-1 routing-similarity ancestor-closed ordering.
    selected: list[int] = [0]
    activated: set[int] = set(node_exps[0])
    frontier: list[int] = list(tree.children[0]) if tree.children else []

    while frontier:
        best_pos = -1
        best_prio = -1.0
        for idx, v in enumerate(frontier):
            new_exps = node_exps[v] - activated
            delta_c = float(len(new_exps)) * unit_extra if has_exps else 0.0
            prio = p_cum[v] / (1.0 + alpha * delta_c)
            if prio > best_prio:
                best_prio = prio
                best_pos = idx
        if best_pos < 0:
            break
        v_star = frontier.pop(best_pos)
        if (
            max_unique_experts is not None
            and len(selected) >= min_keep
            and len(activated | node_exps[v_star]) > int(max_unique_experts)
        ):
            continue
        selected.append(v_star)
        activated |= node_exps[v_star]
        if v_star < len(tree.children):
            frontier.extend(tree.children[v_star])

    k_avail = len(selected)
    # EVICT ancestor-closed prefix truncation maximizing E[tau(T_k)] / C_hat(T_k).
    if allowed_buckets is not None:
        cand_ks = sorted({b for b in (int(x) for x in allowed_buckets) if min_keep <= b <= k_avail})
        if min_keep not in cand_ks:
            cand_ks.insert(0, min_keep)
        if not cand_ks:
            cand_ks = [min_keep]
    else:
        cand_ks = list(range(min_keep, k_avail + 1))

    prefix_tau: list[float] = [1.0] * (k_avail + 1)
    prefix_uniq: list[int] = [0] * (k_avail + 1)
    run_exps: set[int] = set()
    for pos in range(k_avail):
        u = selected[pos]
        run_exps |= node_exps[u]
        prefix_uniq[pos + 1] = len(run_exps)
        if pos == 0:
            prefix_tau[1] = 1.0
        else:
            prefix_tau[pos + 1] = prefix_tau[pos] + p_cum[u]

    u0 = max(1, prefix_uniq[1])
    best_k = cand_ks[0]
    best_obj = -1.0
    for k in cand_ks:
        dense_part = 1.0 + float(dense_m_slope) * float(k - 1)
        if has_exps:
            extra_u = max(0, prefix_uniq[k] - u0)
            moe_cost = 1.0 + (float(extra_u) / float(u0)) * unit_extra
            c_hat = (1.0 - float(moe_weight_frac)) * dense_part + float(moe_weight_frac) * moe_cost
        else:
            c_hat = dense_part
        obj = prefix_tau[k] / max(1e-6, c_hat)
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_k = k

    kept_old = selected[:best_k]
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old)}

    new_tokens: list[int] = []
    new_parents: list[int] = []
    new_depths: list[int] = []
    new_scores: list[float] = []
    new_children: list[list[int]] = [[] for _ in range(best_k)]
    new_dists: list[_DraftDistribution | None] = []

    for new_id, old_id in enumerate(kept_old):
        new_tokens.append(int(tree.token_ids[old_id]))
        old_p = int(tree.parent_indices[old_id])
        new_p = -1 if old_p < 0 else old_to_new[old_p]
        new_parents.append(new_p)
        new_depths.append(0 if new_p < 0 else new_depths[new_p] + 1)
        new_scores.append(float(tree.scores[old_id]) if old_id < len(tree.scores) else 0.0)
        if new_p >= 0:
            new_children[new_p].append(new_id)
        dist_u = tree.node_dists[old_id] if old_id < len(tree.node_dists) else None
        new_dists.append(dist_u)

    anc, sanc = _build_tree_ancestor_masks(new_parents, device=tree.ancestor_mask.device)
    pruned_tree = SpeculativeTree(
        token_ids=new_tokens,
        parent_indices=new_parents,
        depths=new_depths,
        scores=new_scores,
        children=new_children,
        ancestor_mask=anc,
        strict_ancestor_mask=sanc,
        node_dists=new_dists,
    )
    if has_exps:
        pruned_pred: dict[int, list[int]] | None = {
            new_id: sorted(node_exps[old_id]) for new_id, old_id in enumerate(kept_old)
        }
    else:
        pruned_pred = None
    return pruned_tree, pruned_pred


def evict_prune_chain(
    anchor_tok: int,
    draft_tokens: Sequence[int],
    confidences: Sequence[float],
    *,
    expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
    predicted_experts: Mapping[int, Sequence[int]] | None = None,
    tier_cost_summary: Mapping[str, float] | None = None,
    allowed_buckets: Sequence[int] | None = None,
    moe_weight_frac: float = 0.45,
    dense_m_slope: float = 0.03,
    max_unique_experts: int | None = None,
    min_drafts: int = 0,
) -> tuple[int, dict[int, list[int]] | None]:
    """Pure draft-side EVICT prefix truncation for linear chains.

    Returns (kept_draft_count, predicted_experts_for_kept_nodes).
    """
    k_total = len(draft_tokens)
    full_toks = [int(anchor_tok), *[int(t) for t in draft_tokens]]
    raw_pred = (
        predicted_experts
        if predicted_experts is not None
        else (expert_predictor(full_toks) if expert_predictor is not None else None)
    )
    node_exps = _resolve_node_experts(full_toks, raw_pred)
    has_exps = any(bool(s) for s in node_exps)
    if k_total == 0:
        pred_out = {0: sorted(node_exps[0])} if has_exps else None
        return 0, pred_out

    unit_extra = _tier_extra_expert_unit_cost(tier_cost_summary)
    min_m = max(1, min(k_total + 1, int(min_drafts) + 1))

    # Build cumulative survival and unique-expert counts along prefix [0..m-1].
    prefix_tau: list[float] = [1.0] * (k_total + 2)
    prefix_uniq: list[int] = [0] * (k_total + 2)
    run_exps: set[int] = set(node_exps[0])
    prefix_uniq[1] = len(run_exps)
    surv = 1.0
    max_feasible_m = k_total + 1
    for j in range(k_total):
        c_j = min(1.0, max(0.0, float(confidences[j]))) if j < len(confidences) else 0.75
        surv *= c_j
        prefix_tau[j + 2] = prefix_tau[j + 1] + surv
        run_exps |= node_exps[j + 1]
        prefix_uniq[j + 2] = len(run_exps)
        if (
            max_unique_experts is not None
            and (j + 2) > min_m
            and len(run_exps) > int(max_unique_experts)
            and max_feasible_m == k_total + 1
        ):
            max_feasible_m = j + 1

    if allowed_buckets is not None:
        cand_ms = sorted({b for b in (int(x) for x in allowed_buckets) if min_m <= b <= max_feasible_m})
        if min_m not in cand_ms:
            cand_ms.insert(0, min_m)
    else:
        cand_ms = list(range(min_m, max_feasible_m + 1))

    u0 = max(1, prefix_uniq[1])
    best_m = cand_ms[0]
    best_obj = -1.0
    for m in cand_ms:
        dense_part = 1.0 + float(dense_m_slope) * float(m - 1)
        if has_exps:
            extra_u = max(0, prefix_uniq[m] - u0)
            moe_cost = 1.0 + (float(extra_u) / float(u0)) * unit_extra
            c_hat = (1.0 - float(moe_weight_frac)) * dense_part + float(moe_weight_frac) * moe_cost
        else:
            c_hat = dense_part
        obj = prefix_tau[m] / max(1e-6, c_hat)
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_m = m

    kept_k = max(0, best_m - 1)
    pred_out = {i: sorted(node_exps[i]) for i in range(kept_k + 1)} if has_exps else None
    return kept_k, pred_out


@dataclass(slots=True)
class AdaptiveMBudgetConfig:
    """Configuration for Cohere temporal-overlap adaptive verify-width M budgeting."""

    allowed_m: tuple[int, ...] = (1, 2, 4, 6, 8, 16)
    ema_decay: float = 0.80
    init_accept_rate: float = 0.65
    # MoE routing & Cohere temporal overlap parameters (set num_experts=1 for dense models).
    num_experts: int = 1
    top_k_experts: int = 1
    moe_weight_frac: float = 0.45
    temporal_overlap: float = 0.55
    overlap_decay: float = 0.60
    dense_m_slope: float = 0.03
    # MoE expert-union guard (arXiv:2609.22156): clamp M when unique-expert ratio diverges.
    moe_divergence_cap: int = 6
    moe_divergence_ratio_threshold: float = 2.2
    # Batch-slot pressure caps for ForeSpark integration.
    max_slots: int = 64
    high_pressure_ratio: float = 0.75
    mid_pressure_ratio: float = 0.25
    # Confidence-gated draft truncation.
    conf_threshold: float = 0.0
    min_drafts: int = 1

    def __post_init__(self) -> None:
        clean = tuple(sorted({int(m) for m in self.allowed_m} | {1}))
        if any(m < 1 for m in clean):
            raise ValueError(f"all allowed_m entries must be >= 1, got {self.allowed_m}")
        self.allowed_m = clean
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}")
        if not (0.0 <= self.init_accept_rate <= 1.0):
            raise ValueError(f"init_accept_rate must be in [0, 1], got {self.init_accept_rate}")
        if self.num_experts < 1 or self.top_k_experts < 1:
            raise ValueError("num_experts and top_k_experts must be >= 1")


class AdaptiveMBudgetController:
    """Cohere temporal-overlap adaptive M in {1, 2, 4, 6, 8, 16} verify-width controller.

    Balances expected emitted tokens E[tau(M)] against MoE unique-expert read amplification
    (including optional 3-tier cold-miss/PCIe offload penalties), enforces the MoE expert-union
    divergence guard (arXiv:2609.22156), supports EVICT ancestor-closed tree/chain pruning
    (arXiv:2605.00342), and supports D-Cut cross-request prefix-product verify pruning.
    """

    def __init__(self, config: AdaptiveMBudgetConfig | None = None) -> None:
        self.config = config or AdaptiveMBudgetConfig()
        self.ema_accept_rate: float = float(self.config.init_accept_rate)
        self.ema_tau: float = 1.0
        self.observations: int = 0
        self._ema_unique_experts: dict[int, float] = {}
        self._ema_cold_misses: dict[int, float] = {}
        self._tier_cost_summary: dict[str, float] | None = None

    def reset(self) -> None:
        self.ema_accept_rate = float(self.config.init_accept_rate)
        self.ema_tau = 1.0
        self.observations = 0
        self._ema_unique_experts.clear()
        self._ema_cold_misses.clear()
        self._tier_cost_summary = None

    def update_tier_costs(self, tier_cost_summary: Mapping[str, float] | None) -> None:
        """Record live 3-tier offload cost telemetry (hot_ms, pcie_ms, cold_miss_ms)."""
        if tier_cost_summary is None:
            self._tier_cost_summary = None
        else:
            self._tier_cost_summary = {str(k): float(v) for k, v in tier_cost_summary.items()}

    def estimated_unique_experts(self, m: int) -> float:
        """Estimate unique routed experts read for verify width M using temporal overlap."""
        m_i = max(1, int(m))
        cfg = self.config
        if cfg.num_experts <= 1:
            return 1.0
        if m_i in self._ema_unique_experts:
            return self._ema_unique_experts[m_i]
        u = float(min(cfg.top_k_experts, cfg.num_experts))
        for step in range(1, m_i):
            overlap = cfg.temporal_overlap * (cfg.overlap_decay ** (step - 1))
            p_unseen = max(0.0, 1.0 - (u / float(cfg.num_experts)))
            u = min(float(cfg.num_experts), u + float(cfg.top_k_experts) * (1.0 - overlap) * p_unseen)
        return u

    def relative_step_cost(
        self,
        m: int,
        *,
        tier_cost_summary: Mapping[str, float] | None = None,
    ) -> float:
        """Normalized verify step latency relative to M=1 (1.0), optionally weighted by offload tiers."""
        m_i = max(1, int(m))
        cfg = self.config
        dense_part = 1.0 + cfg.dense_m_slope * float(m_i - 1)
        if cfg.num_experts <= 1:
            return dense_part
        uniq = self.estimated_unique_experts(m_i)
        top_k_f = max(1.0, float(cfg.top_k_experts))
        eff_tiers = tier_cost_summary if tier_cost_summary is not None else self._tier_cost_summary
        if eff_tiers is not None:
            unit_extra = _tier_extra_expert_unit_cost(eff_tiers)
            extra_experts = max(0.0, uniq - top_k_f)
            moe_ratio = 1.0 + (extra_experts / top_k_f) * unit_extra
        else:
            moe_ratio = uniq / top_k_f
        return (1.0 - cfg.moe_weight_frac) * dense_part + cfg.moe_weight_frac * moe_ratio

    def expected_tau(
        self,
        m: int,
        *,
        draft_confidences: Sequence[float] | None = None,
    ) -> float:
        """Expected emitted tokens E[tau(M)] = 1 + sum_{j=1}^{M-1} prod_{i<=j} p_i."""
        m_i = max(1, int(m))
        if m_i <= 1:
            return 1.0
        p_ema = min(0.995, max(0.0, self.ema_accept_rate))
        total = 1.0
        surv = 1.0
        for j in range(m_i - 1):
            if draft_confidences is not None and j < len(draft_confidences):
                c_j = min(1.0, max(0.0, float(draft_confidences[j])))
                p_j = 0.5 * p_ema + 0.5 * c_j
            else:
                p_j = p_ema
            surv *= p_j
            total += surv
        return total

    def slot_pressure_cap(self, active_slots: int = 1, max_slots: int | None = None) -> int:
        """Cap M based on ForeSpark batch-slot utilization active_slots / max_slots."""
        slots = max(1, int(active_slots))
        cap_slots = max(1, int(self.config.max_slots if max_slots is None else max_slots))
        pressure = float(slots) / float(cap_slots)
        if slots >= 384 or pressure >= 0.90:
            return 2
        if slots >= 16 or pressure >= self.config.high_pressure_ratio:
            return 4
        if slots > 4 or pressure >= self.config.mid_pressure_ratio:
            return 6
        return max(self.config.allowed_m)

    def moe_expert_union_cap(self) -> int:
        """Return max safe verify width M under MoE expert-union divergence (arXiv:2609.22156)."""
        cfg = self.config
        if cfg.num_experts <= 1:
            return max(cfg.allowed_m)
        best = 1
        for m in cfg.allowed_m:
            ratio = self.estimated_unique_experts(m) / max(1.0, float(cfg.top_k_experts))
            if ratio <= cfg.moe_divergence_ratio_threshold:
                best = max(best, m)
        return max(min(cfg.moe_divergence_cap, max(cfg.allowed_m)), best)

    def select_m(
        self,
        *,
        max_m: int | None = None,
        active_slots: int = 1,
        max_slots: int | None = None,
        draft_confidences: Sequence[float] | None = None,
        suffix_hit: bool = False,
        tier_cost_summary: Mapping[str, float] | None = None,
    ) -> int:
        """Select optimal verify width M in allowed_m maximizing E[tau(M)] / relative_step_cost(M)."""
        pressure_cap = self.slot_pressure_cap(active_slots=active_slots, max_slots=max_slots)
        eff_max = pressure_cap if max_m is None else min(int(max_m), pressure_cap)
        if self.config.num_experts > 1:
            moe_cap = self.moe_expert_union_cap()
            if not suffix_hit:
                eff_max = min(eff_max, moe_cap)
            else:
                eff_max = min(eff_max, max(moe_cap, self.config.moe_divergence_cap))

        best_m = 1
        best_score = 1.0
        for m in self.config.allowed_m:
            if m > eff_max:
                continue
            if m == 1:
                continue
            if suffix_hit:
                # Near-certain suffix copy chains have high continuation survival.
                p_suf = max(self.ema_accept_rate, 0.92)
                tau = 1.0 + sum(p_suf ** (j + 1) for j in range(m - 1))
            else:
                tau = self.expected_tau(m, draft_confidences=draft_confidences)
            score = tau / max(1e-6, self.relative_step_cost(m, tier_cost_summary=tier_cost_summary))
            if score > best_score:
                best_score = score
                best_m = m
        return best_m

    def evict_prune_tree(
        self,
        tree: SpeculativeTree,
        *,
        expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
        predicted_experts: Mapping[int, Sequence[int]] | None = None,
        tier_cost_summary: Mapping[str, float] | None = None,
        node_probs: Sequence[float] | None = None,
        routing_penalty_alpha: float = 0.5,
        max_unique_experts: int | None = None,
        min_nodes: int = 1,
        snap_to_buckets: bool = False,
    ) -> tuple[SpeculativeTree, dict[int, list[int]] | None]:
        """Run EVICT ancestor-closed tree truncation + S2-MoE routing-similarity pruning."""
        eff_tiers = tier_cost_summary if tier_cost_summary is not None else self._tier_cost_summary
        buckets = self.config.allowed_m if snap_to_buckets else None
        return evict_prune_tree(
            tree,
            expert_predictor=expert_predictor,
            predicted_experts=predicted_experts,
            tier_cost_summary=eff_tiers,
            node_probs=node_probs,
            allowed_buckets=buckets,
            routing_penalty_alpha=routing_penalty_alpha,
            moe_weight_frac=self.config.moe_weight_frac,
            dense_m_slope=self.config.dense_m_slope,
            max_unique_experts=max_unique_experts,
            min_nodes=min_nodes,
        )

    def evict_prune_chain(
        self,
        anchor_tok: int,
        draft_tokens: Sequence[int],
        confidences: Sequence[float],
        *,
        expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
        predicted_experts: Mapping[int, Sequence[int]] | None = None,
        tier_cost_summary: Mapping[str, float] | None = None,
        max_unique_experts: int | None = None,
        min_drafts: int = 0,
        snap_to_buckets: bool = False,
    ) -> tuple[int, dict[int, list[int]] | None]:
        """Run EVICT prefix truncation for linear draft chains."""
        eff_tiers = tier_cost_summary if tier_cost_summary is not None else self._tier_cost_summary
        buckets = self.config.allowed_m if snap_to_buckets else None
        return evict_prune_chain(
            anchor_tok,
            draft_tokens,
            confidences,
            expert_predictor=expert_predictor,
            predicted_experts=predicted_experts,
            tier_cost_summary=eff_tiers,
            allowed_buckets=buckets,
            moe_weight_frac=self.config.moe_weight_frac,
            dense_m_slope=self.config.dense_m_slope,
            max_unique_experts=max_unique_experts,
            min_drafts=min_drafts,
        )

    @staticmethod
    def prune_batch_dcut(
        request_confidences: Sequence[Sequence[float]],
        total_verify_token_budget: int,
        *,
        min_per_request: int = 1,
    ) -> list[int]:
        """D-Cut cross-request prefix-product verify pruning (Tencent AngelSlim).

        Each request r gets at least min_per_request (1 = anchor token only), and remaining
        hardware verify budget is allocated to draft positions across requests in descending
        order of prefix-product survival probability S_{r,j} = prod_{i<=j} c_{r,i}.
        Returns per-request verify widths M_r = 1 + kept_drafts_r summing <= budget.
        """
        n_req = len(request_confidences)
        if n_req == 0:
            return []
        base = max(1, int(min_per_request))
        budget = max(n_req * base, int(total_verify_token_budget))
        widths = [base] * n_req
        remaining = budget - n_req * base
        if remaining <= 0:
            return widths

        # Precompute monotonic prefix-product survival probabilities per request.
        prefix_scores: list[list[float]] = []
        heap: list[tuple[float, int, int]] = []
        for r_idx, confs in enumerate(request_confidences):
            surv = 1.0
            row: list[float] = []
            for c in confs:
                surv *= min(1.0, max(0.0, float(c)))
                row.append(surv)
            prefix_scores.append(row)
            start_pos = base - 1
            if start_pos < len(row):
                heapq.heappush(heap, (-row[start_pos], r_idx, start_pos))

        while remaining > 0 and heap:
            neg_score, r_idx, pos = heapq.heappop(heap)
            if -neg_score <= 0.0:
                break
            widths[r_idx] += 1
            remaining -= 1
            nxt = pos + 1
            if nxt < len(prefix_scores[r_idx]):
                heapq.heappush(heap, (-prefix_scores[r_idx][nxt], r_idx, nxt))
        return widths

    def apply_confidence_gate(
        self,
        draft_tokens: Sequence[int],
        confidences: Sequence[float],
        *,
        conf_threshold: float | None = None,
        min_drafts: int | None = None,
    ) -> int:
        thresh = self.config.conf_threshold if conf_threshold is None else float(conf_threshold)
        min_d = self.config.min_drafts if min_drafts is None else int(min_drafts)
        return truncate_by_confidence(
            draft_tokens,
            confidences,
            conf_threshold=thresh,
            min_drafts=min_d,
        )

    def observe(
        self,
        k_drafted: int,
        n_accepted: int,
        *,
        unique_experts_observed: int | None = None,
        cold_misses_observed: int | None = None,
    ) -> None:
        """Update EMA acceptance rate and optional observed MoE unique-expert/cold-miss counts."""
        k = max(0, int(k_drafted))
        acc = max(0, min(k, int(n_accepted)))
        if k == 0:
            return
        self.observations += 1
        decay = self.config.ema_decay
        # Exact geometric MLE update per observed draft positions (up to first rejection).
        reached = min(k, acc + 1)
        step_rate = float(acc) / float(max(1, reached))
        self.ema_accept_rate = decay * self.ema_accept_rate + (1.0 - decay) * step_rate
        self.ema_tau = decay * self.ema_tau + (1.0 - decay) * float(acc)
        if unique_experts_observed is not None and unique_experts_observed > 0:
            m_obs = k + 1
            prev = self._ema_unique_experts.get(m_obs, float(unique_experts_observed))
            self._ema_unique_experts[m_obs] = decay * prev + (1.0 - decay) * float(unique_experts_observed)
        if cold_misses_observed is not None and cold_misses_observed >= 0:
            m_obs = k + 1
            prev_c = self._ema_cold_misses.get(m_obs, float(cold_misses_observed))
            self._ema_cold_misses[m_obs] = decay * prev_c + (1.0 - decay) * float(cold_misses_observed)


# Tier 1 Mojo Suffix Helper & 3-Tier UnifiedSpeculatorRouter


def _try_mojo_suffix_propose(history: Sequence[int], max_draft: int) -> tuple[list[int], int] | None:
    """Invoke zero-GIL Mojo mate_cpu_suffix_propose when available; returns (draft, match_len) or None."""
    if max_draft <= 0 or len(history) < 2:
        return None
    try:
        import numpy as np

        from ._bridge import cpu_suffix_propose
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None

    try:
        arr = np.asarray(history, dtype=np.int32)
        out = cpu_suffix_propose(arr, max_draft=int(max_draft))
    except (RuntimeError, OSError, TypeError, ValueError):
        return None
    if out.size == 0:
        return [], 0
    draft = [int(t) for t in out.tolist()]
    # Measure exact matched suffix length for confidence gating in O(L) C/SIMD.
    n = int(arr.size)
    max_probe = min(32, n - 1)
    best_match = 0
    if max_probe >= 1:
        first_draft = np.int32(draft[0])
        last_tok = arr[n - 1]
        cand_ends = np.flatnonzero((arr[1:] == first_draft) & (arr[:-1] == last_tok)) + 1
        if cand_ends.size > 0:
            best_match = 1
            for ml in range(2, max_probe + 1):
                valid = cand_ends >= ml
                if not np.any(valid):
                    break
                cand_ends = cand_ends[valid]
                match_mask = arr[cand_ends - ml] == arr[n - ml]
                if not np.any(match_mask):
                    break
                cand_ends = cand_ends[match_mask]
                best_match = ml
    return draft, max(1, best_match)


@dataclass(slots=True)
class UnifiedSpeculatorRouterConfig:
    """Configuration for 3-tier zero-loss UnifiedSpeculatorRouter."""

    use_mojo_suffix: bool = True
    use_sam_suffix: bool = True
    enable_tier1_suffix: bool = True
    use_token_recycling: bool = True
    token_recycling_top_k: int = 8
    token_recycling_max_nodes: int = 8
    token_recycling_topology: str = "goose"
    suffix_min_match_len: int = 2
    suffix_max_ngram: int = 32
    suffix_alpha: float = 1.5
    suffix_confidence_threshold: float = 0.60
    suffix_session_memory: bool = True
    use_tree_verify: bool = False
    tree_branch_factor: int = 2
    max_verify_len: int = 16
    conf_threshold: float = 0.0
    min_drafts: int = 1
    valid_vocab_size: int | None = None
    # Verifier controls: Joint Block Verification for chains, TEV/UniVer/RRS for trees.
    verifier_mode: str = "auto"
    use_block_verify: bool = True
    # Pure draft-side EVICT + S2-MoE Component-1 pruning (100% lossless).
    enable_evict_pruning: bool = True
    evict_routing_alpha: float = 0.5
    # DLoop (arXiv:2610.07659): zero-parameter confidence-gated multi-stage drafting.
    enable_dloop: bool = True
    dloop_max_extra_stages: int = 2
    dloop_conf_threshold: float = 0.72
    # Lightweight single-GPU SSD/Saguaro: async CPU Tier 1 pre-drafting during target verify.
    enable_async_tier1: bool = False


@dataclass(slots=True)
class RoutedProposal:
    """Draft proposal emitted by UnifiedSpeculatorRouter."""

    tier: int
    source: str
    draft_tokens: list[int]
    draft_dists: list[_DraftDistribution]
    confidences: list[float]
    verify_m: int
    neural_bypassed: bool = False
    tree: SpeculativeTree | None = None
    gpu_tree: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    skip_draft_kv_update: bool = False
    predicted_experts: dict[int, list[int]] | None = None
    verifier_mode: str = "auto"


class UnifiedSpeculatorRouter:
    """3-tier strictly lossless speculative router with Cohere adaptive M budgeting.

    Tier 1 (<20 us): Zero-GIL Mojo cpu_suffix_propose + O(1) SAMSpeculator / AgSpecIndex
            (with SuffixSpeculator fallback) and <2.3 MB TokenRecyclingSpeculator (Tier 1.5,
            Goose anisotropic spine tree) when suffix matching misses.
    Tier 2: Parallel block drafter (DFlash2Drafter or DSpineB16Drafter) with DDTree/CaDDTree
            best-first candidate subtree extraction, DLoop multi-stage unrolling, and exact q_d.
    Tier 2.5: Optional zero-extra-weight self-speculation drafter hook (resident MoE / tight-TopK
            sparse KV) when no neural drafter produces drafts.
    Tier 3: Autoregressive / Markov drafter (DSparkDrafter, DFly2Drafter, NativeMTPDrafter)
            with optional DLoop confidence-gated multi-stage drafting.
    """

    def __init__(
        self,
        *,
        config: UnifiedSpeculatorRouterConfig | None = None,
        suffix_speculator: SuffixSpeculator | None = None,
        sam_speculator: SAMSpeculator | None = None,
        agspec_index: AgSpecIndex | None = None,
        token_recycler: TokenRecyclingSpeculator | None = None,
        block_drafter: DFlash2Drafter | DSpineB16Drafter | Any | None = None,
        ar_drafter: DSparkDrafter | DFly2Drafter | NativeMTPDrafter | Any | None = None,
        self_spec_drafter: Any | None = None,
        budget_controller: AdaptiveMBudgetController | None = None,
        rollback_manager: SpeculativeRollbackManager | None = None,
        expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
        offload_prefetch_cb: Callable[[Sequence[int]], Any] | None = None,
    ) -> None:
        self.config = config or UnifiedSpeculatorRouterConfig()
        self.suffix_speculator = suffix_speculator or SuffixSpeculator(
            min_match_len=self.config.suffix_min_match_len,
            max_ngram=self.config.suffix_max_ngram,
            max_verify_len=max(2, self.config.max_verify_len),
            enable_session_memory=self.config.suffix_session_memory,
        )
        self.agspec_index = agspec_index
        self.sam_speculator = sam_speculator or (
            agspec_index.sam
            if agspec_index is not None
            else (
                SAMSpeculator(min_match_len=self.config.suffix_min_match_len)
                if (self.config.enable_tier1_suffix and self.config.use_sam_suffix)
                else None
            )
        )
        self.token_recycler = token_recycler or (
            TokenRecyclingSpeculator(
                top_k=self.config.token_recycling_top_k,
                max_nodes=min(self.config.max_verify_len, self.config.token_recycling_max_nodes),
            )
            if self.config.use_token_recycling
            else None
        )
        self.block_drafter = block_drafter
        self.ar_drafter = ar_drafter
        self.self_spec_drafter = self_spec_drafter
        self.budget_controller = budget_controller or AdaptiveMBudgetController()
        self.rollback_manager = rollback_manager
        self.expert_predictor = expert_predictor
        self.offload_prefetch_cb = offload_prefetch_cb

        self._history: list[int] = []
        self._last_hidden: torch.Tensor | None = None
        self._last_tier: int = 0
        self._last_source: str = "none"
        self._last_k: int = 0
        self.tier_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.neural_bypass_count: int = 0
        self.mojo_suffix_hits: int = 0
        self.sam_suffix_hits: int = 0
        self.token_recycling_hits: int = 0
        self.self_spec_hits: int = 0
        self.evict_pruned_nodes: int = 0
        self.dloop_extra_stages: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0
        self._cpp_suffix_trie: Any | None = None
        if self.config.enable_tier1_suffix:
            try:
                from mate.cuda_ext._ops_spec import CppSuffixTrie, has_cpp_suffix_trie

                if has_cpp_suffix_trie():
                    self._cpp_suffix_trie = CppSuffixTrie()
            except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
                self._cpp_suffix_trie = None
        self._async_lock = threading.Lock()
        self._async_thread: threading.Thread | None = None
        self._async_cached: tuple[int, list[int], float, str] | None = None

    @staticmethod
    def _extract_drafter_layer_ids(drafter: Any) -> tuple[int, ...] | None:
        if drafter is None:
            return None
        lids = getattr(drafter, "target_layer_ids", None)
        if lids is None:
            cfg = getattr(drafter, "config", None)
            lids = getattr(cfg, "target_layer_ids", None) if cfg is not None else None
        if lids:
            return tuple(int(i) for i in lids)
        return None

    @classmethod
    def _drafter_needs_hidden_tap(cls, drafter: Any) -> bool:
        if drafter is None:
            return False
        explicit = getattr(drafter, "needs_hidden_tap", None)
        if explicit is not None:
            return bool(explicit)
        if isinstance(
            drafter,
            (DFlash2Drafter, DSpineB16Drafter, DSparkDrafter, DFly2Drafter, NativeMTPDrafter),
        ):
            return True
        return cls._extract_drafter_layer_ids(drafter) is not None

    @property
    def target_layer_ids(self) -> tuple[int, ...] | None:
        for drafter in (self.block_drafter, self.ar_drafter, getattr(self, "chat_drafter", None)):
            lids = self._extract_drafter_layer_ids(drafter)
            if lids is not None:
                return lids
        return None

    @property
    def needs_hidden_tap(self) -> bool:
        return (
            self._drafter_needs_hidden_tap(self.block_drafter)
            or self._drafter_needs_hidden_tap(self.ar_drafter)
            or self._drafter_needs_hidden_tap(getattr(self, "chat_drafter", None))
        )

    @property
    def needs_hidden_states(self) -> bool:
        return self.needs_hidden_tap

    def reset_request(self, commit_to_session: bool = False) -> None:
        self._join_async_tier1()
        self._async_cached = None
        self._history = []
        self._last_hidden = None
        self._last_tier = 0
        self._last_source = "none"
        self._last_k = 0
        self.suffix_speculator.reset_request(commit_to_session=commit_to_session)
        if self._cpp_suffix_trie is not None:
            self._cpp_suffix_trie.reset()
        if self.agspec_index is not None:
            self.agspec_index.reset_request()
        elif self.sam_speculator is not None:
            self.sam_speculator.reset_request(clear_static=False)
        if self.token_recycler is not None:
            self.token_recycler.reset()
        if self.block_drafter is not None and callable(getattr(self.block_drafter, "reset", None)):
            self.block_drafter.reset()
        if self.ar_drafter is not None and callable(getattr(self.ar_drafter, "reset", None)):
            self.ar_drafter.reset()
        if self.self_spec_drafter is not None and callable(getattr(self.self_spec_drafter, "reset", None)):
            self.self_spec_drafter.reset()
        self.budget_controller.reset()

    def reset(self) -> None:
        self.reset_request(commit_to_session=False)

    def _join_async_tier1(self) -> None:
        thr = self._async_thread
        if thr is not None:
            thr.join(timeout=0.05)
            self._async_thread = None

    def prefetch_tier1_async(self, expected_next_token: int, max_draft: int) -> None:
        """Optionally pre-run Tier 1 lookup on a host CPU thread while GPU target verifies."""
        if (
            not self.config.enable_tier1_suffix
            or not self.config.enable_async_tier1
            or max_draft <= 0
        ):
            return
        self._join_async_tier1()
        hist_snap = list(self._history)
        hist_snap.append(int(expected_next_token))

        def _worker() -> None:
            draft, conf, src = self._tier1_suffix_propose(max_draft, history_override=hist_snap)
            with self._async_lock:
                self._async_cached = (int(expected_next_token), draft, conf, src)

        t = threading.Thread(target=_worker, daemon=True)
        self._async_thread = t
        t.start()

    @staticmethod
    def _forward_observe_to_drafter(
        drafter: Any,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None,
        target_features: Any,
    ) -> None:
        if drafter is None:
            return
        obs_fn = getattr(drafter, "observe_tokens", None)
        if callable(obs_fn):
            param_names, has_var_kw = _get_callable_signature_info(obs_fn)
            kw: dict[str, Any] = {}
            if has_var_kw or "target_features" in param_names:
                kw["target_features"] = target_features
            if has_var_kw or "hidden" in param_names:
                kw["hidden"] = hidden
            has_payload = bool(token_ids) or (
                target_features is not None and "target_features" in kw
            ) or (hidden is not None and "hidden" in kw)
            if has_payload:
                obs_fn(token_ids, **kw)
            return
        if target_features is not None:
            ingest_fn = getattr(drafter, "ingest_target_features", None)
            if callable(ingest_fn):
                ingest_fn(target_features)

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
        *,
        target_features: Any = None,
        target_visits: Any = None,
        target_block_indices: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        ids = [int(t) for t in token_ids]
        if ids:
            self._history.extend(ids)
            if self.config.enable_tier1_suffix or self.agspec_index is not None:
                if self._cpp_suffix_trie is not None:
                    self._cpp_suffix_trie.observe(ids)
                if self._cpp_suffix_trie is None or self.config.suffix_session_memory:
                    self.suffix_speculator.update(ids)
                if self.agspec_index is not None:
                    self.agspec_index.observe_tokens(ids)
                elif self.sam_speculator is not None:
                    self.sam_speculator.observe_tokens(ids)
        if hidden is not None:
            self._last_hidden = (
                hidden[:, -1:, :]
                if (hidden.ndim == 3 and hidden.shape[1] > 1)
                else hidden
            )
        if self.block_drafter is not None:
            self._forward_observe_to_drafter(self.block_drafter, ids, hidden, target_features)
        if isinstance(self.ar_drafter, DSparkDrafter):
            if target_visits is not None:
                self.ar_drafter.ingest_target_visits(target_visits)
            elif target_features is not None:
                self.ar_drafter.ingest_target_visits(target_features)
        elif isinstance(self.ar_drafter, DFly2Drafter):
            if hidden is not None or target_block_indices is not None:
                self.ar_drafter.ingest_target_state(hidden, target_block_indices=target_block_indices)
        elif self.ar_drafter is not None:
            self._forward_observe_to_drafter(self.ar_drafter, ids, hidden, target_features)

    def observe_logits(
        self,
        prev_tokens: Sequence[int],
        target_logits: torch.Tensor,
    ) -> None:
        """Feed target decode/verify logits into the <2.3 MB Token Recycling table."""
        if self.token_recycler is not None and prev_tokens:
            self.token_recycler.update_from_logits(
                prev_tokens,
                target_logits,
                valid_vocab_size=self.config.valid_vocab_size,
            )

    def _tier1_suffix_propose(
        self,
        max_draft: int,
        *,
        history_override: Sequence[int] | None = None,
    ) -> tuple[list[int], float, str]:
        hist = self._history if history_override is None else history_override
        if max_draft <= 0 or len(hist) < self.config.suffix_min_match_len:
            return [], 0.0, "none"

        # AgSpec / O(1) SAM lookup first when workspace/diff index is populated.
        if self.agspec_index is not None and history_override is None:
            ag_draft, ag_ml = self.agspec_index.propose(hist, max_draft=max_draft)
            if ag_draft and ag_ml >= self.config.suffix_min_match_len:
                conf = 1.0 - math.exp(-float(ag_ml) / 2.5)
                self.sam_suffix_hits += 1
                return ag_draft, conf, "agspec_sam"

        if self._cpp_suffix_trie is not None and history_override is None:
            cpp_draft = self._cpp_suffix_trie.propose(
                max_k=max_draft,
                min_match_len=self.config.suffix_min_match_len,
                max_match_len=min(self.config.suffix_max_ngram, 32),
            )
            if cpp_draft:
                est_ml = max(
                    self.config.suffix_min_match_len,
                    round(len(cpp_draft) / max(0.5, self.config.suffix_alpha)),
                )
                conf = 1.0 - math.exp(-float(est_ml) / 2.5)
                return cpp_draft, conf, "suffix_cpp"

        if self.config.use_mojo_suffix:
            mojo_res = _try_mojo_suffix_propose(hist, max_draft=max_draft)
            if mojo_res is not None:
                draft, match_len = mojo_res
                if draft and match_len >= self.config.suffix_min_match_len:
                    conf = 1.0 - math.exp(-float(match_len) / 2.5)
                    self.mojo_suffix_hits += 1
                    return draft, conf, "suffix_mojo"

        if self.sam_speculator is not None:
            sam_draft, sam_ml = self.sam_speculator.propose(hist, max_draft=max_draft)
            if sam_draft and sam_ml >= self.config.suffix_min_match_len:
                conf = 1.0 - math.exp(-float(sam_ml) / 2.5)
                self.sam_suffix_hits += 1
                return sam_draft, conf, "suffix_sam"

        py_draft = self.suffix_speculator.propose(
            hist,
            max_draft=max_draft,
            alpha=self.config.suffix_alpha,
        )
        if py_draft:
            est_match = max(
                self.config.suffix_min_match_len,
                round(len(py_draft) / max(0.5, self.config.suffix_alpha)),
            )
            conf = 1.0 - math.exp(-float(est_match) / 2.5)
            return py_draft, conf, "suffix_py"
        return [], 0.0, "none"

    def _dloop_extend_chain(
        self,
        *,
        drafter: Any,
        d_ids: list[int],
        d_dists: list[_DraftDistribution],
        d_confs: list[float],
        k_budget: int,
        temperature: float,
        top_p: float,
        rng: torch.Generator | None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """DLoop (arXiv:2610.07659): confidence-gated extra draft stages before 1 target verify."""
        if (
            not self.config.enable_dloop
            or self.config.dloop_max_extra_stages <= 0
            or not d_ids
            or len(d_ids) >= k_budget
        ):
            return d_ids, d_dists, d_confs

        cur_ids = list(d_ids)
        cur_dists = list(d_dists)
        cur_confs = list(d_confs)
        stage_confs = cur_confs

        for _ in range(int(self.config.dloop_max_extra_stages)):
            rem = k_budget - len(cur_ids)
            if rem <= 0 or not stage_confs:
                break
            mean_c = sum(stage_confs) / float(len(stage_confs))
            if mean_c < self.config.dloop_conf_threshold:
                break
            anchor = int(cur_ids[-1])
            if isinstance(drafter, DSpineB16Drafter):
                step_cap = min(rem, max(1, drafter.config.block_size - 1))
                n_ids, n_dists, n_confs = drafter.propose_with_dists(
                    last_token_id=anchor,
                    k=step_cap,
                    temperature=temperature,
                    top_p=top_p,
                    conf_threshold=self.config.conf_threshold,
                    min_drafts=1,
                    rng=rng,
                )
            elif isinstance(drafter, DFlash2Drafter):
                step_cap = min(rem, max(1, drafter.config.block_size - 1))
                if temperature > 0.0:
                    n_ids, n_dists, n_confs = drafter.propose_markov(
                        anchor_tok=anchor,
                        k=step_cap,
                        temperature=temperature,
                        top_p=top_p,
                        conf_threshold=self.config.conf_threshold,
                        min_drafts=1,
                        rng=rng,
                    )
                else:
                    n_ids, n_dists = drafter.propose_with_dists(
                        last_token_id=anchor,
                        k=step_cap,
                        temperature=0.0,
                        top_p=top_p,
                        rng=rng,
                    )
                    n_confs = [float(d.prob_of_token) for d in n_dists]
            elif isinstance(drafter, (DSparkDrafter, DFly2Drafter)):
                step_cap = min(rem, max(1, drafter.config.block_size - 1))
                n_ids, n_dists, n_confs = drafter.propose_with_dists(
                    last_token_id=anchor,
                    k=step_cap,
                    temperature=temperature,
                    top_p=top_p,
                    conf_threshold=self.config.conf_threshold,
                    min_drafts=1,
                    rng=rng,
                )
            elif isinstance(drafter, NativeMTPDrafter) and self._last_hidden is not None:
                n_ids, n_dists = drafter.propose_with_dists(
                    last_token_id=anchor,
                    last_hidden=self._last_hidden,
                    k=rem,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                n_confs = [float(d.prob_of_token) for d in n_dists]
            else:
                break

            if not n_ids:
                break
            cur_ids.extend(n_ids[:rem])
            cur_dists.extend(n_dists[:rem])
            stage_confs = list(n_confs[:rem])
            cur_confs.extend(stage_confs)
            self.dloop_extra_stages += 1
        return cur_ids, cur_dists, cur_confs

    def _invoke_self_spec_drafter(
        self,
        *,
        last_token: int,
        k_budget: int,
        temperature: float,
        top_p: float,
        want_tree: bool,
        rng: torch.Generator | None,
    ) -> RoutedProposal | None:
        """Invoke Tier 2.5 self_spec_drafter hook (callback or drafter object)."""
        hook = self.self_spec_drafter
        if hook is None or k_budget <= 0:
            return None

        fn: Any = None
        if want_tree and callable(getattr(hook, "propose_tree", None)):
            fn = hook.propose_tree
        elif callable(getattr(hook, "propose_with_dists", None)):
            fn = hook.propose_with_dists
        elif callable(getattr(hook, "propose", None)):
            fn = hook.propose
        elif callable(getattr(hook, "draft", None)):
            fn = hook.draft
        elif callable(hook):
            fn = hook
        if fn is None:
            return None

        param_names, has_var_kw = _get_callable_signature_info(fn)
        kw: dict[str, Any] = {}
        used_pos = False
        if "last_token_id" in param_names:
            kw["last_token_id"] = int(last_token)
        elif "last_token" in param_names:
            kw["last_token"] = int(last_token)
        elif "anchor_tok" in param_names:
            kw["anchor_tok"] = int(last_token)
        else:
            used_pos = True

        if "max_k" in param_names:
            kw["max_k"] = int(k_budget)
        elif "k" in param_names:
            kw["k"] = int(k_budget)
        elif "max_draft" in param_names:
            kw["max_draft"] = int(k_budget)
        elif "max_nodes" in param_names:
            kw["max_nodes"] = int(k_budget) + 1

        if "temperature" in param_names or has_var_kw:
            kw["temperature"] = float(temperature)
        if "top_p" in param_names or has_var_kw:
            kw["top_p"] = float(top_p)
        if "hidden" in param_names and self._last_hidden is not None:
            kw["hidden"] = self._last_hidden
        if "rng" in param_names:
            kw["rng"] = rng

        if used_pos:
            res = fn(int(last_token), int(k_budget))
        else:
            res = fn(**kw)

        if res is None:
            return None
        if isinstance(res, RoutedProposal):
            return res
        if isinstance(res, SpeculativeTree):
            if res.num_draft_nodes <= 0:
                return None
            return RoutedProposal(
                tier=2,
                source="self_spec_tree",
                draft_tokens=list(res.token_ids[1:]),
                draft_dists=[
                    d if d is not None else _DraftDistribution(int(t), 1.0, is_point_mass=True)
                    for t, d in zip(res.token_ids[1:], res.node_dists[1:])
                ],
                confidences=[0.6] * res.num_draft_nodes,
                verify_m=res.num_nodes,
                tree=res,
            )

        if isinstance(res, tuple):
            if len(res) >= 3:
                raw_ids, raw_dists, raw_confs = res[0], res[1], res[2]
            elif len(res) == 2:
                raw_ids, raw_dists = res[0], res[1]
                raw_confs = None
            else:
                raw_ids = res[0] if res else []
                raw_dists, raw_confs = None, None
        else:
            raw_ids = res
            raw_dists, raw_confs = None, None

        ids = [int(t) for t in raw_ids][:k_budget] if raw_ids else []
        if not ids:
            return None
        if raw_dists is not None and isinstance(raw_dists, Sequence) and not isinstance(raw_dists, (str, bytes)):
            dists = [
                d if isinstance(d, _DraftDistribution) else _DraftDistribution(t, 1.0, is_point_mass=True)
                for t, d in zip(ids, list(raw_dists)[: len(ids)])
            ]
            while len(dists) < len(ids):
                dists.append(_DraftDistribution(ids[len(dists)], 1.0, is_point_mass=True))
        else:
            dists = [_DraftDistribution(t, 1.0, is_point_mass=True) for t in ids]

        if raw_confs is not None and isinstance(raw_confs, Sequence) and not isinstance(raw_confs, (str, bytes)):
            confs = [float(c) for c in list(raw_confs)[: len(ids)]]
            while len(confs) < len(ids):
                confs.append(0.6)
        else:
            confs = [float(d.prob_of_token) if not d.is_point_mass else 0.6 for d in dists]

        return RoutedProposal(
            tier=2,
            source="self_spec",
            draft_tokens=ids,
            draft_dists=dists,
            confidences=confs,
            verify_m=len(ids) + 1,
        )

    def _finalize_proposal(
        self,
        proposal: RoutedProposal,
        *,
        anchor_tok: int,
        expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None,
        tier_cost_summary: Mapping[str, float] | None,
        offload_prefetch_cb: Callable[[Sequence[int]], Any] | None,
    ) -> RoutedProposal:
        """Apply optional lossless draft-side EVICT pruning, set verifier_mode, and trigger async prefetch."""
        proposal.verifier_mode = self.config.verifier_mode
        eff_pred = expert_predictor if expert_predictor is not None else self.expert_predictor
        eff_tiers = tier_cost_summary if tier_cost_summary is not None else self.budget_controller._tier_cost_summary
        eff_prefetch = offload_prefetch_cb if offload_prefetch_cb is not None else self.offload_prefetch_cb

        if eff_pred is not None and proposal.draft_tokens:
            if self.config.enable_evict_pruning:
                if proposal.tree is not None:
                    orig_nodes = proposal.tree.num_nodes
                    pruned_tree, pred_map = self.budget_controller.evict_prune_tree(
                        proposal.tree,
                        expert_predictor=eff_pred,
                        tier_cost_summary=eff_tiers,
                        routing_penalty_alpha=self.config.evict_routing_alpha,
                        min_nodes=1,
                    )
                    self.evict_pruned_nodes += max(0, orig_nodes - pruned_tree.num_nodes)
                    proposal.tree = pruned_tree if pruned_tree.num_draft_nodes > 0 else None
                    proposal.draft_tokens = list(pruned_tree.token_ids[1:])
                    proposal.draft_dists = [
                        d if d is not None else _DraftDistribution(int(t), 1.0, is_point_mass=True)
                        for t, d in zip(pruned_tree.token_ids[1:], pruned_tree.node_dists[1:])
                    ]
                    proposal.confidences = [
                        min(1.0, max(1e-6, math.exp(max(-40.0, float(s))))) if float(s) < 0.0 else 0.75
                        for s in pruned_tree.scores[1:]
                    ]
                    proposal.verify_m = pruned_tree.num_nodes
                    proposal.predicted_experts = pred_map
                else:
                    orig_k = len(proposal.draft_tokens)
                    kept_k, pred_map = self.budget_controller.evict_prune_chain(
                        anchor_tok,
                        proposal.draft_tokens,
                        proposal.confidences,
                        expert_predictor=eff_pred,
                        tier_cost_summary=eff_tiers,
                        min_drafts=0,
                    )
                    self.evict_pruned_nodes += max(0, orig_k - kept_k)
                    proposal.draft_tokens = proposal.draft_tokens[:kept_k]
                    proposal.draft_dists = proposal.draft_dists[:kept_k]
                    proposal.confidences = proposal.confidences[:kept_k]
                    proposal.verify_m = kept_k + 1
                    proposal.predicted_experts = pred_map

                if not proposal.draft_tokens:
                    proposal.skip_draft_kv_update = True
            else:
                full_ids = proposal.tree.token_ids if proposal.tree is not None else [anchor_tok, *proposal.draft_tokens]
                proposal.predicted_experts = eff_pred(full_ids)

        self._last_k = len(proposal.draft_tokens)
        if eff_prefetch is not None and proposal.draft_tokens:
            eff_prefetch(proposal.draft_tokens)
        return proposal

    def _invoke_duck_drafter(
        self,
        drafter: Any,
        *,
        last_token: int,
        k_cap: int,
        temperature: float,
        top_p: float,
        rng: torch.Generator | None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        fn = getattr(drafter, "propose", None)
        if not callable(fn):
            fn = getattr(drafter, "propose_with_dists", None)
        if not callable(fn) or k_cap <= 0:
            return [], [], []

        param_names, has_var_kw = _get_callable_signature_info(fn)
        kw: dict[str, Any] = {}
        pass_pos_tok = False
        if "last_token" in param_names:
            kw["last_token"] = int(last_token)
        elif "last_token_id" in param_names:
            kw["last_token_id"] = int(last_token)
        elif "anchor_tok" in param_names:
            kw["anchor_tok"] = int(last_token)
        else:
            pass_pos_tok = True

        if "max_k" in param_names:
            kw["max_k"] = int(k_cap)
        elif "k" in param_names:
            kw["k"] = int(k_cap)
        elif "max_draft" in param_names:
            kw["max_draft"] = int(k_cap)
        elif has_var_kw:
            kw["max_k"] = int(k_cap)

        if "temperature" in param_names or has_var_kw:
            kw["temperature"] = float(temperature)
        if "top_p" in param_names or has_var_kw:
            kw["top_p"] = float(top_p)
        if "rng" in param_names:
            kw["rng"] = rng
        if "hidden" in param_names and self._last_hidden is not None:
            kw["hidden"] = self._last_hidden
        elif "last_hidden" in param_names and self._last_hidden is not None:
            kw["last_hidden"] = self._last_hidden

        res = fn(int(last_token), **kw) if pass_pos_tok else fn(**kw)
        if res is None:
            return [], [], []

        raw_ids: Any
        raw_dists: Any = None
        raw_confs: Any = None
        if isinstance(res, tuple):
            if len(res) >= 3:
                raw_ids, raw_dists, raw_confs = res[0], res[1], res[2]
            elif len(res) == 2:
                raw_ids, raw_dists = res[0], res[1]
            elif len(res) == 1:
                raw_ids = res[0]
            else:
                raw_ids = []
        else:
            raw_ids = res

        ids = [int(t) for t in raw_ids][:k_cap] if raw_ids else []
        if not ids:
            return [], [], []

        dists: list[_DraftDistribution] = []
        if isinstance(raw_dists, torch.Tensor) and raw_dists.ndim == 2:
            for idx, tid in enumerate(ids):
                if idx < int(raw_dists.shape[0]):
                    row = raw_dists[idx]
                    p_tok = float(row[tid].item()) if 0 <= tid < int(row.shape[0]) else 0.0
                    dists.append(_DraftDistribution(token_id=tid, prob_of_token=p_tok, full_probs=row))
                else:
                    dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
        elif raw_dists is not None and isinstance(raw_dists, Sequence) and not isinstance(raw_dists, (str, bytes)):
            for tid, d in zip(ids, list(raw_dists)[: len(ids)]):
                if isinstance(d, _DraftDistribution):
                    dists.append(d)
                elif isinstance(d, torch.Tensor):
                    p_tok = float(d[tid].item()) if d.ndim == 1 and 0 <= tid < int(d.shape[0]) else 0.0
                    dists.append(_DraftDistribution(token_id=tid, prob_of_token=p_tok, full_probs=d))
                else:
                    dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
            while len(dists) < len(ids):
                dists.append(_DraftDistribution(token_id=ids[len(dists)], prob_of_token=1.0, is_point_mass=True))
        else:
            dists = [_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True) for tid in ids]

        if raw_confs is not None and isinstance(raw_confs, Sequence) and not isinstance(raw_confs, (str, bytes)):
            confs = [float(c) for c in list(raw_confs)[: len(ids)]]
            while len(confs) < len(ids):
                confs.append(float(dists[len(confs)].prob_of_token))
        else:
            confs = [float(d.prob_of_token) if not d.is_point_mass else 1.0 for d in dists]

        return ids, dists, confs

    def propose_route(
        self,
        last_token: int,
        *,
        max_k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        active_slots: int = 1,
        max_slots: int | None = None,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
        target_visits: Any = None,
        target_block_indices: torch.Tensor | Sequence[int] | None = None,
        use_tree: bool | None = None,
        allow_gpu_tree: bool = False,
        rng: torch.Generator | None = None,
        tier_cost_summary: Mapping[str, float] | None = None,
        expert_predictor: Callable[[Sequence[int]], dict[int, list[int]]] | None = None,
        offload_prefetch_cb: Callable[[Sequence[int]], Any] | None = None,
    ) -> RoutedProposal:
        """Select optimal verify width M and route across Tiers 1 -> 2 -> 3 -> 2.5 -> 1.5."""
        if hidden is not None:
            self._last_hidden = hidden
        if target_features is not None and self.block_drafter is not None:
            self._forward_observe_to_drafter(self.block_drafter, (), hidden, target_features)
        if target_visits is not None and isinstance(self.ar_drafter, DSparkDrafter):
            self.ar_drafter.ingest_target_visits(target_visits)
        if isinstance(self.ar_drafter, DFly2Drafter) and (
            hidden is not None or target_block_indices is not None
        ):
            self.ar_drafter.ingest_target_state(hidden, target_block_indices=target_block_indices)
        elif (
            target_features is not None
            and self.ar_drafter is not None
            and not isinstance(self.ar_drafter, (DSparkDrafter, DFly2Drafter))
        ):
            self._forward_observe_to_drafter(self.ar_drafter, (), hidden, target_features)

        max_m_cap = self.config.max_verify_len if max_k is None else min(self.config.max_verify_len, int(max_k) + 1)
        if max_m_cap <= 1:
            self._last_tier = 0
            self._last_source = "none"
            self._last_k = 0
            return RoutedProposal(
                tier=0,
                source="none",
                draft_tokens=[],
                draft_dists=[],
                confidences=[],
                verify_m=1,
                skip_draft_kv_update=True,
                verifier_mode=self.config.verifier_mode,
            )

        # Tier 1: Zero-GIL Mojo suffix / AgSpec / O(1) SAM (bypasses neural drafters on high-conf hit).
        suf_m = self.budget_controller.select_m(
            max_m=max_m_cap,
            active_slots=active_slots,
            max_slots=max_slots,
            suffix_hit=True,
            tier_cost_summary=tier_cost_summary,
        )
        suf_k = max(0, suf_m - 1)
        has_neural = (self.block_drafter is not None) or (self.ar_drafter is not None)
        if (self.config.enable_tier1_suffix or self.agspec_index is not None) and suf_k > 0:
            suf_draft: list[int] = []
            suf_conf = 0.0
            suf_src = "none"
            if self.config.enable_async_tier1:
                self._join_async_tier1()
                with self._async_lock:
                    cached = self._async_cached
                    self._async_cached = None
                if cached is not None and cached[0] == int(last_token):
                    suf_draft, suf_conf, suf_src = cached[1][:suf_k], cached[2], cached[3]
            if not suf_draft:
                suf_draft, suf_conf, suf_src = self._tier1_suffix_propose(max_draft=suf_k)
            if suf_draft and (suf_conf >= self.config.suffix_confidence_threshold or not has_neural):
                dists = [_DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True) for t in suf_draft]
                confs = [suf_conf] * len(suf_draft)
                self._last_tier = 1
                self._last_source = suf_src
                self._last_k = len(suf_draft)
                self.tier_counts[1] += 1
                if has_neural:
                    self.neural_bypass_count += 1
                return self._finalize_proposal(
                    RoutedProposal(
                        tier=1,
                        source=suf_src,
                        draft_tokens=suf_draft,
                        draft_dists=dists,
                        confidences=confs,
                        verify_m=len(suf_draft) + 1,
                        neural_bypassed=True,
                    ),
                    anchor_tok=int(last_token),
                    expert_predictor=expert_predictor,
                    tier_cost_summary=tier_cost_summary,
                    offload_prefetch_cb=offload_prefetch_cb,
                )

        is_parallel_fixed_block = False
        fixed_block_k_cap = 0
        if self.block_drafter is not None and not isinstance(
            self.block_drafter, (DFlash2Drafter, DSpineB16Drafter)
        ):
            raw_bs = getattr(self.block_drafter, "block_size", None)
            if raw_bs is None:
                b_cfg = getattr(self.block_drafter, "config", None)
                raw_bs = getattr(b_cfg, "block_size", None) if b_cfg is not None else None
            if bool(getattr(self.block_drafter, "is_fixed_block_drafter", False)) or (
                raw_bs is not None and int(raw_bs) > 1
            ):
                is_parallel_fixed_block = True
                max_k_cap = max(0, max_m_cap - 1)
                if raw_bs is not None and int(raw_bs) > 1:
                    fixed_block_k_cap = min(max_k_cap, int(raw_bs) - 1)
                else:
                    fixed_block_k_cap = max_k_cap

        target_m = self.budget_controller.select_m(
            max_m=max_m_cap,
            active_slots=active_slots,
            max_slots=max_slots,
            suffix_hit=False,
            tier_cost_summary=tier_cost_summary,
        )
        k_budget = max(0, target_m - 1)
        if k_budget <= 0 and not (is_parallel_fixed_block and fixed_block_k_cap > 0):
            # TableTune true k=0 off-switch: skip draft KV maintenance when M <= 1.
            self._last_tier = 0
            self._last_source = "m1_fallback"
            self._last_k = 0
            return RoutedProposal(
                tier=0,
                source="m1_fallback",
                draft_tokens=[],
                draft_dists=[],
                confidences=[],
                verify_m=1,
                skip_draft_kv_update=True,
                verifier_mode=self.config.verifier_mode,
            )

        want_tree = (self.config.use_tree_verify if use_tree is None else bool(use_tree)) and (active_slots <= 4)

        # Tier 2: Parallel block drafter (DFlash2 / DSpine-b16 / HF block drafter) + optional DLoop.
        if self.block_drafter is not None:
            is_builtin_block = isinstance(self.block_drafter, (DFlash2Drafter, DSpineB16Drafter))
            if is_builtin_block:
                blk_cap = min(k_budget, max(1, self.block_drafter.config.block_size - 1))
                src_name = "dspine_b16" if isinstance(self.block_drafter, DSpineB16Drafter) else "dflash2"
                if want_tree:
                    tree = self.block_drafter.propose_tree(
                        anchor_tok=int(last_token),
                        k=blk_cap,
                        max_nodes=target_m,
                        branch_factor=self.config.tree_branch_factor,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    if tree.num_draft_nodes > 0:
                        self._last_tier = 2
                        self._last_source = f"{src_name}_tree"
                        self._last_k = tree.num_draft_nodes
                        self.tier_counts[2] += 1
                        return self._finalize_proposal(
                            RoutedProposal(
                                tier=2,
                                source=f"{src_name}_tree",
                                draft_tokens=list(tree.token_ids[1:]),
                                draft_dists=[
                                    d if d is not None else _DraftDistribution(t, 1.0, is_point_mass=True)
                                    for t, d in zip(tree.token_ids[1:], tree.node_dists[1:])
                                ],
                                confidences=[1.0] * tree.num_draft_nodes,
                                verify_m=tree.num_nodes,
                                tree=tree,
                            ),
                            anchor_tok=int(last_token),
                            expert_predictor=expert_predictor,
                            tier_cost_summary=tier_cost_summary,
                            offload_prefetch_cb=offload_prefetch_cb,
                        )
                else:
                    if isinstance(self.block_drafter, DSpineB16Drafter):
                        d_ids, d_dists, d_confs = self.block_drafter.propose_with_dists(
                            last_token_id=int(last_token),
                            k=blk_cap,
                            temperature=temperature,
                            top_p=top_p,
                            conf_threshold=self.config.conf_threshold,
                            min_drafts=self.config.min_drafts,
                            rng=rng,
                        )
                    else:
                        if temperature > 0.0:
                            d_ids, d_dists, d_confs = self.block_drafter.propose_markov(
                                anchor_tok=int(last_token),
                                k=blk_cap,
                                temperature=temperature,
                                top_p=top_p,
                                conf_threshold=self.config.conf_threshold,
                                min_drafts=self.config.min_drafts,
                                rng=rng,
                            )
                        else:
                            d_ids, d_dists = self.block_drafter.propose_with_dists(
                                last_token_id=int(last_token),
                                k=blk_cap,
                                temperature=0.0,
                                top_p=top_p,
                                rng=rng,
                            )
                            d_confs = [float(d.prob_of_token) for d in d_dists]

                    d_ids, d_dists, d_confs = self._dloop_extend_chain(
                        drafter=self.block_drafter,
                        d_ids=d_ids,
                        d_dists=d_dists,
                        d_confs=d_confs,
                        k_budget=k_budget,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )

                    if self.config.conf_threshold > 0.0 and d_ids:
                        keep_n = self.budget_controller.apply_confidence_gate(
                            d_ids, d_confs, conf_threshold=self.config.conf_threshold, min_drafts=self.config.min_drafts
                        )
                        d_ids = d_ids[:keep_n]
                        d_dists = d_dists[:keep_n]
                        d_confs = d_confs[:keep_n]

                    if d_ids:
                        self._last_tier = 2
                        self._last_source = src_name
                        self._last_k = len(d_ids)
                        self.tier_counts[2] += 1
                        return self._finalize_proposal(
                            RoutedProposal(
                                tier=2,
                                source=src_name,
                                draft_tokens=d_ids,
                                draft_dists=d_dists,
                                confidences=d_confs,
                                verify_m=len(d_ids) + 1,
                            ),
                            anchor_tok=int(last_token),
                            expert_predictor=expert_predictor,
                            tier_cost_summary=tier_cost_summary,
                            offload_prefetch_cb=offload_prefetch_cb,
                        )
            else:
                src_name = str(
                    getattr(self.block_drafter, "name", None)
                    or getattr(self.block_drafter, "source_name", None)
                    or type(self.block_drafter).__name__.lower()
                )
                if want_tree and temperature <= 0.0 and max_m_cap >= 4:
                    tree_nodes = min(16, max_m_cap)
                    if allow_gpu_tree and callable(getattr(self.block_drafter, "propose_tree_gpu", None)):
                        gpu_tree = self.block_drafter.propose_tree_gpu(
                            int(last_token), max_nodes=tree_nodes
                        )
                        if gpu_tree is not None and int(gpu_tree[0].shape[0]) >= 2:
                            n_tot = int(gpu_tree[0].shape[0])
                            self._last_tier = 2
                            self._last_source = f"{src_name}_tree"
                            self._last_k = n_tot - 1
                            self.tier_counts[2] += 1
                            return RoutedProposal(
                                tier=2,
                                source=f"{src_name}_tree",
                                draft_tokens=[],
                                draft_dists=[],
                                confidences=[],
                                verify_m=n_tot,
                                gpu_tree=gpu_tree,
                                verifier_mode=self.config.verifier_mode,
                            )
                    if callable(getattr(self.block_drafter, "propose_tree", None)):
                        ext_tree = self.block_drafter.propose_tree(
                            int(last_token), max_nodes=tree_nodes
                        )
                        if ext_tree is not None and ext_tree.num_draft_nodes > 0:
                            self._last_tier = 2
                            self._last_source = f"{src_name}_tree"
                            self._last_k = ext_tree.num_draft_nodes
                            self.tier_counts[2] += 1
                            return self._finalize_proposal(
                                RoutedProposal(
                                    tier=2,
                                    source=f"{src_name}_tree",
                                    draft_tokens=list(ext_tree.token_ids[1:]),
                                    draft_dists=[
                                        d if d is not None else _DraftDistribution(t, 1.0, is_point_mass=True)
                                        for t, d in zip(ext_tree.token_ids[1:], ext_tree.node_dists[1:])
                                    ],
                                    confidences=[1.0] * ext_tree.num_draft_nodes,
                                    verify_m=ext_tree.num_nodes,
                                    tree=ext_tree,
                                ),
                                anchor_tok=int(last_token),
                                expert_predictor=expert_predictor,
                                tier_cost_summary=tier_cost_summary,
                                offload_prefetch_cb=offload_prefetch_cb,
                            )
                if is_parallel_fixed_block:
                    blk_cap = fixed_block_k_cap
                else:
                    max_cfg_k = max(1, self.config.max_verify_len - 1)
                    blk_cap = min(k_budget, max_cfg_k)
                d_ids, d_dists, d_confs = self._invoke_duck_drafter(
                    self.block_drafter,
                    last_token=int(last_token),
                    k_cap=blk_cap,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                if self.config.conf_threshold > 0.0 and d_ids:
                    keep_n = self.budget_controller.apply_confidence_gate(
                        d_ids, d_confs, conf_threshold=self.config.conf_threshold, min_drafts=self.config.min_drafts
                    )
                    d_ids = d_ids[:keep_n]
                    d_dists = d_dists[:keep_n]
                    d_confs = d_confs[:keep_n]
                if d_ids:
                    self._last_tier = 2
                    self._last_source = src_name
                    self._last_k = len(d_ids)
                    self.tier_counts[2] += 1
                    return self._finalize_proposal(
                        RoutedProposal(
                            tier=2,
                            source=src_name,
                            draft_tokens=d_ids,
                            draft_dists=d_dists,
                            confidences=d_confs,
                            verify_m=len(d_ids) + 1,
                        ),
                        anchor_tok=int(last_token),
                        expert_predictor=expert_predictor,
                        tier_cost_summary=tier_cost_summary,
                        offload_prefetch_cb=offload_prefetch_cb,
                    )

        # Tier 3: Autoregressive / Markov drafter (DSpark / DFly2 / NativeMTP / HF AR drafter).
        if self.ar_drafter is not None:
            is_builtin_ar = isinstance(self.ar_drafter, (DSparkDrafter, DFly2Drafter, NativeMTPDrafter))
            if isinstance(self.ar_drafter, DSparkDrafter):
                ar_cap = min(k_budget, max(1, self.ar_drafter.config.block_size - 1))
                d_ids, d_dists, d_confs = self.ar_drafter.propose_with_dists(
                    last_token_id=int(last_token),
                    k=ar_cap,
                    temperature=temperature,
                    top_p=top_p,
                    conf_threshold=self.config.conf_threshold,
                    min_drafts=self.config.min_drafts,
                    rng=rng,
                )
                src_name = "dspark"
            elif isinstance(self.ar_drafter, DFly2Drafter):
                ar_cap = min(k_budget, max(1, self.ar_drafter.config.block_size - 1))
                d_ids, d_dists, d_confs = self.ar_drafter.propose_with_dists(
                    last_token_id=int(last_token),
                    k=ar_cap,
                    temperature=temperature,
                    top_p=top_p,
                    conf_threshold=self.config.conf_threshold,
                    min_drafts=self.config.min_drafts,
                    rng=rng,
                )
                src_name = "dfly2"
            elif isinstance(self.ar_drafter, NativeMTPDrafter):
                if self._last_hidden is None:
                    d_ids, d_dists, d_confs = [], [], []
                else:
                    d_ids, d_dists = self.ar_drafter.propose_with_dists(
                        last_token_id=int(last_token),
                        last_hidden=self._last_hidden,
                        k=k_budget,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
                    d_confs = [float(d.prob_of_token) for d in d_dists]
                src_name = "mtp"
            else:
                raw_bs = getattr(self.ar_drafter, "block_size", None)
                if raw_bs is None:
                    a_cfg = getattr(self.ar_drafter, "config", None)
                    raw_bs = getattr(a_cfg, "block_size", None) if a_cfg is not None else None
                max_cfg_k = max(1, self.config.max_verify_len - 1)
                if raw_bs is not None and int(raw_bs) > 1:
                    ar_cap = min(k_budget, int(raw_bs) - 1, max_cfg_k)
                else:
                    ar_cap = min(k_budget, max_cfg_k)
                src_name = str(
                    getattr(self.ar_drafter, "name", None)
                    or getattr(self.ar_drafter, "source_name", None)
                    or type(self.ar_drafter).__name__.lower()
                )
                d_ids, d_dists, d_confs = self._invoke_duck_drafter(
                    self.ar_drafter,
                    last_token=int(last_token),
                    k_cap=ar_cap,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
                if self.config.conf_threshold > 0.0 and d_ids:
                    keep_n = self.budget_controller.apply_confidence_gate(
                        d_ids, d_confs, conf_threshold=self.config.conf_threshold, min_drafts=self.config.min_drafts
                    )
                    d_ids = d_ids[:keep_n]
                    d_dists = d_dists[:keep_n]
                    d_confs = d_confs[:keep_n]

            if d_ids:
                if is_builtin_ar:
                    d_ids, d_dists, d_confs = self._dloop_extend_chain(
                        drafter=self.ar_drafter,
                        d_ids=d_ids,
                        d_dists=d_dists,
                        d_confs=d_confs,
                        k_budget=k_budget,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
                self._last_tier = 3
                self._last_source = src_name
                self._last_k = len(d_ids)
                self.tier_counts[3] += 1
                return self._finalize_proposal(
                    RoutedProposal(
                        tier=3,
                        source=src_name,
                        draft_tokens=d_ids,
                        draft_dists=d_dists,
                        confidences=d_confs,
                        verify_m=len(d_ids) + 1,
                    ),
                    anchor_tok=int(last_token),
                    expert_predictor=expert_predictor,
                    tier_cost_summary=tier_cost_summary,
                    offload_prefetch_cb=offload_prefetch_cb,
                )

        # Tier 2.5: Zero-extra-weight self-speculation hook (before Token Recycling fallback).
        if self.self_spec_drafter is not None:
            ss_prop = self._invoke_self_spec_drafter(
                last_token=int(last_token),
                k_budget=k_budget,
                temperature=temperature,
                top_p=top_p,
                want_tree=want_tree,
                rng=rng,
            )
            if ss_prop is not None and ss_prop.draft_tokens:
                self._last_tier = ss_prop.tier
                self._last_source = ss_prop.source
                self._last_k = len(ss_prop.draft_tokens)
                self.tier_counts[ss_prop.tier] = self.tier_counts.get(ss_prop.tier, 0) + 1
                self.self_spec_hits += 1
                return self._finalize_proposal(
                    ss_prop,
                    anchor_tok=int(last_token),
                    expert_predictor=expert_predictor,
                    tier_cost_summary=tier_cost_summary,
                    offload_prefetch_cb=offload_prefetch_cb,
                )

        # Tier 1.5 fallback: <2.3 MB Token Recycling (Goose anisotropic spine tree / chain).
        if self.token_recycler is not None and self.token_recycler.updates > 0:
            prev_t = self._history[-2] if len(self._history) >= 2 else None
            if want_tree:
                tr_nodes = min(target_m, self.config.token_recycling_max_nodes)
                tr_tree = self.token_recycler.propose_tree(
                    anchor_tok=int(last_token),
                    max_nodes=tr_nodes,
                    topology=self.config.token_recycling_topology,
                    prev_tok=prev_t,
                )
                if tr_tree.num_draft_nodes > 0:
                    self._last_tier = 1
                    self._last_source = "token_recycling_tree"
                    self._last_k = tr_tree.num_draft_nodes
                    self.tier_counts[1] += 1
                    self.token_recycling_hits += 1
                    return self._finalize_proposal(
                        RoutedProposal(
                            tier=1,
                            source="token_recycling_tree",
                            draft_tokens=list(tr_tree.token_ids[1:]),
                            draft_dists=[
                                d if d is not None else _DraftDistribution(t, 1.0, is_point_mass=True)
                                for t, d in zip(tr_tree.token_ids[1:], tr_tree.node_dists[1:])
                            ],
                            confidences=[0.5] * tr_tree.num_draft_nodes,
                            verify_m=tr_tree.num_nodes,
                            neural_bypassed=True,
                            tree=tr_tree,
                        ),
                        anchor_tok=int(last_token),
                        expert_predictor=expert_predictor,
                        tier_cost_summary=tier_cost_summary,
                        offload_prefetch_cb=offload_prefetch_cb,
                    )
            else:
                tr_chain = self.token_recycler.propose_chain(int(last_token), max_draft=k_budget, prev_tok=prev_t)
                if tr_chain:
                    dists = [
                        _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                        for t in tr_chain
                    ]
                    self._last_tier = 1
                    self._last_source = "token_recycling_chain"
                    self._last_k = len(tr_chain)
                    self.tier_counts[1] += 1
                    self.token_recycling_hits += 1
                    return self._finalize_proposal(
                        RoutedProposal(
                            tier=1,
                            source="token_recycling_chain",
                            draft_tokens=tr_chain,
                            draft_dists=dists,
                            confidences=[0.5] * len(tr_chain),
                            verify_m=len(tr_chain) + 1,
                            neural_bypassed=True,
                        ),
                        anchor_tok=int(last_token),
                        expert_predictor=expert_predictor,
                        tier_cost_summary=tier_cost_summary,
                        offload_prefetch_cb=offload_prefetch_cb,
                    )

        self._last_tier = 0
        self._last_source = "none"
        self._last_k = 0
        return RoutedProposal(
            tier=0,
            source="none",
            draft_tokens=[],
            draft_dists=[],
            confidences=[],
            verify_m=1,
            verifier_mode=self.config.verifier_mode,
        )

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """SpeculatorProtocol-compliant propose() adapter."""
        del dice_seed
        res = self.propose_route(last_token=last_token, max_k=max_k, hidden=hidden, use_tree=False)
        return res.draft_tokens, {
            "tier": res.tier,
            "source": res.source,
            "verify_m": res.verify_m,
            "neural_bypassed": res.neural_bypassed,
            "confidences": res.confidences,
            "dists": res.draft_dists,
            "skip_draft_kv_update": res.skip_draft_kv_update,
            "predicted_experts": res.predicted_experts,
            "verifier_mode": res.verifier_mode,
        }

    def on_verify(
        self,
        accepted_count: int,
        new_seq_len: int,
        *,
        unique_experts_observed: int | None = None,
        cold_misses_observed: int | None = None,
    ) -> None:
        """Update budget controller, AgSpec cap, and roll back drafter states in O(1)."""
        n_acc = max(0, int(accepted_count))
        self.total_drafted += self._last_k
        self.total_accepted += n_acc
        self.budget_controller.observe(
            self._last_k,
            n_acc,
            unique_experts_observed=unique_experts_observed,
            cold_misses_observed=cold_misses_observed,
        )
        if self._last_source == "agspec_sam" and self.agspec_index is not None:
            self.agspec_index.on_verify(self._last_k, n_acc)
        if self._last_source.startswith("self_spec") and self.self_spec_drafter is not None:
            if callable(getattr(self.self_spec_drafter, "on_accept", None)):
                self.self_spec_drafter.on_accept(n_acc)
        elif self._last_tier == 2 and self.block_drafter is not None:
            if callable(getattr(self.block_drafter, "on_accept", None)):
                self.block_drafter.on_accept(n_acc)
        elif self._last_tier == 3 and self.ar_drafter is not None:
            if isinstance(self.ar_drafter, (DSparkDrafter, DFly2Drafter)) or callable(getattr(self.ar_drafter, "on_accept", None)):
                self.ar_drafter.on_accept(n_acc)
            elif isinstance(self.ar_drafter, NativeMTPDrafter) and callable(getattr(self.ar_drafter, "crop", None)):
                self.ar_drafter.crop(new_seq_len)

    def record_verified_path(
        self,
        n_accepted: int,
        accepted_path_indices: Sequence[int],
        *,
        target_kv_len_before: int = 0,
        unique_experts_observed: int | None = None,
        cold_misses_observed: int | None = None,
        conv1d_specs: Sequence[torch.Tensor] | None = None,
        gdn_tree_inputs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        rollback_snapshot: dict[str, Any] | None = None,
    ) -> int:
        accepted_steps = len(accepted_path_indices) if accepted_path_indices else (1 + int(n_accepted))
        new_kv_len = int(target_kv_len_before) + accepted_steps
        self.on_verify(
            int(n_accepted),
            new_kv_len,
            unique_experts_observed=unique_experts_observed,
            cold_misses_observed=cold_misses_observed,
        )
        # Keep duck-typed neural drafter KV caches aligned with the target's accepted prefix.
        for drafter in (self.block_drafter, self.ar_drafter):
            if drafter is None:
                continue
            if isinstance(drafter, (DFlash2Drafter, DSpineB16Drafter, DSparkDrafter, DFly2Drafter)):
                continue
            if isinstance(drafter, NativeMTPDrafter) and self._last_tier == 3:
                continue
            crop_fn = getattr(drafter, "crop", None)
            if callable(crop_fn):
                crop_fn(new_kv_len)
            else:
                rollback_fn = getattr(drafter, "rollback", None)
                if callable(rollback_fn):
                    rollback_fn(new_kv_len)
        if self.rollback_manager is not None:
            self.rollback_manager.on_verify(
                target_kv_len=new_kv_len,
                accepted_path_indices=list(accepted_path_indices),
                conv1d_specs=conv1d_specs,
                gdn_tree_inputs=gdn_tree_inputs,
                snapshot=rollback_snapshot,
            )
        return new_kv_len

    def verify_and_update(
        self,
        proposal: RoutedProposal,
        target_logits: torch.Tensor,
        *,
        target_kv_len_before: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        unique_experts_observed: int | None = None,
        cold_misses_observed: int | None = None,
        conv1d_specs: Sequence[torch.Tensor] | None = None,
        gdn_tree_inputs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        rollback_snapshot: dict[str, Any] | None = None,
        anchor_token: int | None = None,
    ) -> LosslessVerifyResult:
        """Run exact lossless chain/tree verification, update controller, and trigger O(1) rollback."""
        # Avoid [M, V] topk + D2H sync in token_recycler when a neural drafter owns proposals.
        _need_tr_obs = (
            self.token_recycler is not None
            and (
                (self.block_drafter is None and self.ar_drafter is None)
                or str(proposal.source).startswith("token_recycling")
            )
        )
        if proposal.tree is not None:
            if _need_tr_obs:
                self.observe_logits(proposal.tree.token_ids, target_logits)
            ver = lossless_verify_tree(
                target_logits,
                proposal.tree,
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=self.config.valid_vocab_size,
                rng=rng,
                verifier_mode=proposal.verifier_mode,
            )
        else:
            root_tok = int(anchor_token) if anchor_token is not None else (int(self._history[-1]) if self._history else None)
            if _need_tr_obs and root_tok is not None:
                self.observe_logits([root_tok, *proposal.draft_tokens], target_logits)
            ver = lossless_verify_chain(
                target_logits,
                proposal.draft_tokens,
                proposal.draft_dists,
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=self.config.valid_vocab_size,
                rng=rng,
                use_block_verify=self.config.use_block_verify,
            )

        self.record_verified_path(
            ver.n_accepted,
            ver.accepted_path_indices,
            target_kv_len_before=target_kv_len_before,
            unique_experts_observed=unique_experts_observed,
            cold_misses_observed=cold_misses_observed,
            conv1d_specs=conv1d_specs,
            gdn_tree_inputs=gdn_tree_inputs,
            rollback_snapshot=rollback_snapshot,
        )
        return ver

    def generate_with_model(
        self,
        model: Any,
        prompt_ids: Sequence[int] | torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_tree: bool | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """End-to-end strictly lossless generation over a causal LM (supports chain & tree verify)."""
        device = _infer_model_device(model)
        if isinstance(prompt_ids, torch.Tensor):
            inp = prompt_ids.to(device=device, dtype=torch.long)
            if inp.ndim == 1:
                inp = inp.unsqueeze(0)
        else:
            inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

        prompt_list = [int(t) for t in inp[0].detach().cpu().tolist()]
        rng = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        need_hidden = self.needs_hidden_tap

        self.reset()
        self.observe_tokens(prompt_list)

        with torch.no_grad():
            out = _spec_forward_step(model, inp, None, output_hidden_states=need_hidden)

        past_kv = _extract_past_kv(out)
        if need_hidden:
            h_states = getattr(out, "hidden_states", None)
            last_h = _extract_last_hidden(out)
            self.observe_tokens(
                [],
                hidden=last_h[:, -1:, :] if last_h is not None else None,
                target_features=h_states if h_states is not None else last_h,
                target_visits=h_states if h_states is not None else last_h,
            )

        first_tok = _sample_with_generator(
            out.logits[0, -1, :],
            temperature=temperature,
            top_p=top_p,
            valid_vocab_size=self.config.valid_vocab_size,
            rng=rng,
        )
        if prompt_list:
            self.observe_logits([prompt_list[-1]], out.logits[0, -1:, :])
        generated: list[int] = [first_tok]
        self.observe_tokens([first_tok])
        pending_tok = first_tok
        verify_steps = 0
        m1_steps = 0

        def _compact_kv_to_path(kv: Any, kv_before: int, path_indices: Sequence[int]) -> Any:
            if kv is None:
                return None
            # Fast O(1) path when accepted indices are contiguous [0, 1, ..., L-1].
            if list(path_indices) == list(range(len(path_indices))):
                return _crop_kv_cache(kv, kv_before + len(path_indices))
            keep_idx = list(range(kv_before)) + [kv_before + int(i) for i in path_indices]
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
            if isinstance(kv, tuple):
                return tuple(
                    (layer[0].index_select(-2, idx_t), layer[1].index_select(-2, idx_t))
                    for layer in kv
                )
            # DynamicCache (transformers >= 4.45) supports layers list or key_cache/value_cache.
            layers_attr = getattr(kv, "layers", None)
            if isinstance(layers_attr, list) and layers_attr and hasattr(layers_attr[0], "keys"):
                for lyr in layers_attr:
                    lyr.keys = lyr.keys.index_select(-2, idx_t)
                    lyr.values = lyr.values.index_select(-2, idx_t)
                return kv
            k_cache = getattr(kv, "key_cache", None)
            v_cache = getattr(kv, "value_cache", None)
            if isinstance(k_cache, list) and isinstance(v_cache, list):
                for idx_l in range(len(k_cache)):
                    k_cache[idx_l] = k_cache[idx_l].index_select(-2, idx_t)
                    v_cache[idx_l] = v_cache[idx_l].index_select(-2, idx_t)
                return kv
            return _crop_kv_cache(kv, kv_before + len(path_indices))

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            kv_before = _get_cache_seq_len(past_kv)
            prop = self.propose_route(
                last_token=pending_tok,
                max_k=max(0, remaining - 1),
                temperature=temperature,
                top_p=top_p,
                use_tree=use_tree,
                rng=rng,
            )

            if not prop.draft_tokens:
                step_ids = torch.tensor([[pending_tok]], dtype=torch.long, device=device)
                want_h = need_hidden and not prop.skip_draft_kv_update
                with torch.no_grad():
                    out = _spec_forward_step(model, step_ids, past_kv, output_hidden_states=want_h)
                past_kv = _extract_past_kv(out) if _extract_past_kv(out) is not None else past_kv
                m1_steps += 1
                self.observe_logits([pending_tok], out.logits[0, -1:, :])
                nxt = _sample_with_generator(
                    out.logits[0, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    valid_vocab_size=self.config.valid_vocab_size,
                    rng=rng,
                )
                generated.append(nxt)
                if want_h:
                    h_states = getattr(out, "hidden_states", None)
                    last_h = _extract_last_hidden(out)
                    self.observe_tokens(
                        [nxt],
                        hidden=last_h[:, -1:, :] if last_h is not None else None,
                        target_features=h_states if h_states is not None else last_h,
                        target_visits=h_states if h_states is not None else last_h,
                    )
                else:
                    self.observe_tokens([nxt])
                pending_tok = nxt
                continue

            verify_steps += 1
            if prop.tree is not None:
                tree = prop.tree
                n_nodes = tree.num_nodes
                v_ids = tree.token_tensor(device=device)
                pos_ids = torch.tensor(
                    [[kv_before + d for d in tree.depths]], dtype=torch.long, device=device
                )
                mask = torch.full(
                    (1, 1, n_nodes, kv_before + n_nodes),
                    torch.finfo(torch.float32).min,
                    dtype=torch.float32,
                    device=device,
                )
                if kv_before > 0:
                    mask[:, :, :, :kv_before] = 0.0
                anc = tree.ancestor_mask.to(device=device)
                mask[:, :, :, kv_before:] = torch.where(
                    anc.view(1, 1, n_nodes, n_nodes),
                    torch.zeros((1, 1, n_nodes, n_nodes), dtype=torch.float32, device=device),
                    mask[:, :, :, kv_before:],
                )
                tree_target = model.forward if hasattr(model, "forward") else model
                tree_params, _ = _get_callable_signature_info(tree_target)
                tree_cache_kw = _resolve_cache_kwarg(tree_params, model)
                with torch.no_grad():
                    out = model(
                        input_ids=v_ids,
                        attention_mask=mask,
                        position_ids=pos_ids,
                        **{tree_cache_kw: past_kv},
                        use_cache=True,
                        output_hidden_states=need_hidden,
                    )
                past_kv = _extract_past_kv(out) if _extract_past_kv(out) is not None else past_kv
                v_logits = out.logits[0, -n_nodes:, :]
            else:
                v_ids = torch.tensor([[pending_tok, *prop.draft_tokens]], dtype=torch.long, device=device)
                with torch.no_grad():
                    out = _spec_forward_step(model, v_ids, past_kv, output_hidden_states=need_hidden)
                past_kv = _extract_past_kv(out) if _extract_past_kv(out) is not None else past_kv
                v_logits = out.logits[0, -(len(prop.draft_tokens) + 1) :, :]

            ver = self.verify_and_update(
                prop,
                v_logits,
                target_kv_len_before=kv_before,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                anchor_token=pending_tok,
            )

            past_kv = _compact_kv_to_path(past_kv, kv_before, ver.accepted_path_indices)
            emitted = ver.emitted_tokens[:remaining]
            generated.extend(emitted)

            if need_hidden:
                h_states = getattr(out, "hidden_states", None)
                last_h = _extract_last_hidden(out)
                path_t = torch.tensor(ver.accepted_path_indices, dtype=torch.long, device=device)
                if h_states is not None:
                    kept_hs = tuple(h.index_select(1, path_t) for h in h_states)
                    last_vec = kept_hs[-1][:, -1:, :]
                elif last_h is not None:
                    kept_hs = last_h.index_select(1, path_t)
                    last_vec = kept_hs[:, -1:, :]
                else:
                    kept_hs = None
                    last_vec = None
                self.observe_tokens(
                    emitted,
                    hidden=last_vec,
                    target_features=kept_hs,
                    target_visits=kept_hs,
                )
                if (
                    self.block_drafter is not None
                    and hasattr(self.block_drafter, "seq_len")
                    and callable(getattr(self.block_drafter, "crop", None))
                    and self.block_drafter.seq_len > kv_before + len(ver.accepted_path_indices)
                ):
                    self.block_drafter.crop(kv_before + len(ver.accepted_path_indices))
            else:
                self.observe_tokens(emitted)

            pending_tok = ver.next_token

        return {
            "token_ids": generated[:max_new_tokens],
            "verify_steps": verify_steps,
            "m1_steps": m1_steps,
            "tier_counts": dict(self.tier_counts),
            "neural_bypass_count": self.neural_bypass_count,
            "sam_suffix_hits": self.sam_suffix_hits,
            "token_recycling_hits": self.token_recycling_hits,
            "self_spec_hits": self.self_spec_hits,
            "evict_pruned_nodes": self.evict_pruned_nodes,
            "dloop_extra_stages": self.dloop_extra_stages,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
        }


# Vegas Collect-2-Query lossless sparse self-speculative drafter (arXiv:2602.07223).


@dataclass(slots=True)
class VegasCollect2QueryConfig:
    """Configuration for Vegas Collect-2-Query lossless sparse self-speculation."""

    max_draft: int = 8
    top_k_pages: int = 16
    page_size: int = 16
    local_window: int = 32
    refresh_interval: int = 2
    min_confidence: float = 0.0
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.max_draft < 1:
            raise ValueError(f"max_draft must be >= 1, got {self.max_draft}")
        if self.top_k_pages < 1:
            raise ValueError(f"top_k_pages must be >= 1, got {self.top_k_pages}")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        if self.local_window < 1:
            raise ValueError(f"local_window must be >= 1, got {self.local_window}")
        if self.refresh_interval < 1:
            raise ValueError(f"refresh_interval must be >= 1, got {self.refresh_interval}")


class VegasSelfSpecDrafter:
    """Zero-extra-weight Vegas Collect-2-Query sparse self-speculative drafter (Tier 2.5).

    Operates in two phases:
      1. Collect phase: ``collect_kv_importance(...)`` ingests per-token or per-page
         importance scores/norms produced during full-KV target forward passes and
         retains the top-k KV page indices per layer.
      2. 2-Query phase: ``propose(...)`` drafts up to ``max_k`` tokens by calling
         ``sparse_step_fn(token_id, active_page_indices, step_idx)`` with the union of
         the recent local KV pages and the top-k collected pages, refreshing the sparse
         index every ``refresh_interval`` (default 2) draft queries.

    100% Lossless Guarantee: draft outputs are always verified against the exact full-KV
    target model via ``lossless_verify_chain`` or ``lossless_verify_tree``.
    """

    def __init__(
        self,
        sparse_step_fn: Callable[[int, tuple[int, ...], int], torch.Tensor],
        *,
        config: VegasCollect2QueryConfig | None = None,
    ) -> None:
        if not callable(sparse_step_fn):
            raise TypeError("sparse_step_fn must be callable")
        self.config = config or VegasCollect2QueryConfig()
        self.sparse_step_fn = sparse_step_fn
        self._collected_pages: dict[int, list[int]] = {}
        self._merged_top_pages: tuple[int, ...] = ()
        self._active_pages: tuple[int, ...] = ()
        self._seq_len: int = 0
        self._query_counter: int = 0
        self.collect_count: int = 0
        self.draft_queries: int = 0
        self.sparse_index_refreshes: int = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def active_pages(self) -> tuple[int, ...]:
        return self._active_pages

    def reset(self) -> None:
        """Reset collected page indices and query counters for a new request."""
        self._collected_pages.clear()
        self._merged_top_pages = ()
        self._active_pages = ()
        self._seq_len = 0
        self._query_counter = 0

    def crop(self, new_len: int) -> None:
        """Roll back logical sequence length and drop pages beyond new_len."""
        target = max(0, int(new_len))
        self._seq_len = target
        max_valid_page = (target + self.config.page_size - 1) // self.config.page_size
        for lid in list(self._collected_pages.keys()):
            self._collected_pages[lid] = [p for p in self._collected_pages[lid] if p < max_valid_page]
        self._rebuild_merged_pages()
        self._active_pages = self._build_active_pages(self._seq_len)

    def collect_kv_importance(
        self,
        importance_scores: torch.Tensor | Sequence[float],
        *,
        layer_id: int = 0,
        seq_len: int | None = None,
        is_page_level: bool = False,
    ) -> tuple[int, ...]:
        """Collect phase: record top-k important KV page indices from target attention/norms.

        Args:
            importance_scores: 1D/ND tensor or sequence of token-level or page-level scores.
                Multi-dimensional tensors are reduced by max over leading dims (batch/head).
            layer_id: Target layer identifier for per-layer page tracking.
            seq_len: Optional logical sequence length (inferred from token-level scores if None).
            is_page_level: If True, last dim is already indexed by page; otherwise grouped by page_size.
        """
        if isinstance(importance_scores, torch.Tensor):
            sc = importance_scores.detach().to(dtype=torch.float32)
            while sc.ndim > 1:
                sc = sc.max(dim=0).values
        else:
            sc = torch.tensor(list(importance_scores), dtype=torch.float32)

        n_elems = int(sc.numel())
        if n_elems == 0:
            self._collected_pages[int(layer_id)] = []
            self._rebuild_merged_pages()
            return ()

        ps = int(self.config.page_size)
        if is_page_level:
            page_scores = sc
            inferred_len = n_elems * ps
        else:
            inferred_len = n_elems
            n_pages = (n_elems + ps - 1) // ps
            pad = n_pages * ps - n_elems
            if pad > 0:
                sc_pad = F.pad(sc, (0, pad), value=float("-inf"))
            else:
                sc_pad = sc
            page_scores = sc_pad.view(n_pages, ps).max(dim=-1).values

        if seq_len is not None:
            self._seq_len = max(self._seq_len, int(seq_len))
        else:
            self._seq_len = max(self._seq_len, inferred_len)

        k_take = min(int(self.config.top_k_pages), int(page_scores.numel()))
        top_idx = torch.topk(page_scores, k=k_take, largest=True, sorted=True).indices.tolist()
        pages_sorted = sorted(int(p) for p in top_idx)
        self._collected_pages[int(layer_id)] = pages_sorted
        self.collect_count += 1
        self._rebuild_merged_pages()
        self._active_pages = self._build_active_pages(self._seq_len)
        return self._active_pages

    def _rebuild_merged_pages(self) -> None:
        if not self._collected_pages:
            self._merged_top_pages = ()
            return
        freq: dict[int, int] = {}
        for pages in self._collected_pages.values():
            for p in pages:
                freq[p] = freq.get(p, 0) + 1
        ranked = sorted(freq.keys(), key=lambda p: (-freq[p], p))
        self._merged_top_pages = tuple(sorted(ranked[: int(self.config.top_k_pages)]))

    def _build_active_pages(self, seq_len: int) -> tuple[int, ...]:
        ps = int(self.config.page_size)
        total_pages = (max(0, int(seq_len)) + ps - 1) // ps
        if total_pages <= 0:
            return ()
        local_pages = (int(self.config.local_window) + ps - 1) // ps
        start_local = max(0, total_pages - local_pages)
        union_set = set(range(start_local, total_pages))
        for p in self._merged_top_pages:
            if 0 <= p < total_pages:
                union_set.add(p)
        return tuple(sorted(union_set))

    def propose(
        self,
        last_token: int,
        *,
        max_k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """2-Query phase: draft up to max_k tokens over the collected sparse KV page set."""
        k_cap = int(self.config.max_draft) if max_k is None else min(int(self.config.max_draft), int(max_k))
        if k_cap <= 0:
            return [], [], []

        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        confidences: list[float] = []
        cur_tok = int(last_token)
        temp = float(temperature)
        tp = float(top_p)
        v_cap = self.config.valid_vocab_size

        for step_idx in range(k_cap):
            # 2-Query refresh cadence: amortize sparse page union update every refresh_interval queries.
            if (self._query_counter % int(self.config.refresh_interval)) == 0 or not self._active_pages:
                self._active_pages = self._build_active_pages(self._seq_len + step_idx)
                self.sparse_index_refreshes += 1

            raw_logits = self.sparse_step_fn(cur_tok, self._active_pages, step_idx)
            self._query_counter += 1
            self.draft_queries += 1

            if raw_logits.ndim == 3:
                logits_1d = raw_logits[0, -1, :]
            elif raw_logits.ndim == 2:
                logits_1d = raw_logits[-1, :]
            else:
                logits_1d = raw_logits

            logits_f = _mask_padding_logits(logits_1d.detach().to(dtype=torch.float32), v_cap)
            if temp <= 0.0:
                probs = torch.softmax(logits_f, dim=-1)
                tok_id = int(torch.argmax(logits_f).item())
                conf = float(probs[tok_id].item())
                dist = _DraftDistribution(token_id=tok_id, prob_of_token=1.0, is_point_mass=True)
            else:
                probs = _batched_logits_to_probs(logits_f.unsqueeze(0), temp, tp, valid_vocab_size=v_cap)[0]
                if rng is not None:
                    tok_id = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
                else:
                    tok_id = int(torch.multinomial(probs, num_samples=1).item())
                conf = float(probs[tok_id].item())
                dist = _DraftDistribution(
                    token_id=tok_id,
                    prob_of_token=conf,
                    full_probs=probs,
                    is_point_mass=False,
                )

            if self.config.min_confidence > 0.0 and conf < self.config.min_confidence and draft_tokens:
                break

            draft_tokens.append(tok_id)
            draft_dists.append(dist)
            confidences.append(conf)
            cur_tok = tok_id

        return draft_tokens, draft_dists, confidences


# P-EAGLE / MFD block-diffusion drafter for UnifiedSpeculatorRouter Tier 2.


@dataclass(slots=True)
class PEagleMFDConfig:
    """Configuration for U36 P-EAGLE / MFD one-pass parallel block drafter."""

    hidden_size: int
    vocab_size: int
    num_attention_heads: int = 8
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    num_layers: int = 2
    block_size: int = 8
    target_layer_ids: tuple[int, ...] = (0, -1)
    mask_token_id: int = 0
    mfd_conf_threshold: float = 0.35
    mfd_min_span: int = 1
    window_size: int = 2048
    rms_eps: float = 1e-6
    qwen35_norm: bool = False
    valid_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {self.block_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.mfd_min_span < 1:
            raise ValueError(f"mfd_min_span must be >= 1, got {self.mfd_min_span}")

    def to_dflash2_config(self) -> DFlash2Config:
        eff_blk = int(self.block_size)
        if eff_blk not in (2, 4, 6, 8, 16):
            eff_blk = min((2, 4, 6, 8, 16), key=lambda b: abs(b - eff_blk))
        return DFlash2Config(
            hidden_size=int(self.hidden_size),
            vocab_size=int(self.vocab_size),
            num_attention_heads=int(self.num_attention_heads),
            num_key_value_heads=self.num_kv_heads,
            intermediate_size=self.intermediate_size,
            num_layers=int(self.num_layers),
            block_size=eff_blk,
            target_layer_ids=tuple(int(i) for i in self.target_layer_ids),
            window_size=int(self.window_size),
            rms_eps=float(self.rms_eps),
            qwen35_norm=bool(self.qwen35_norm),
            valid_vocab_size=self.valid_vocab_size,
        )


def select_mfd_draft_span(
    confidences: Sequence[float],
    *,
    conf_threshold: float = 0.35,
    min_span: int = 1,
    max_span: int | None = None,
) -> int:
    """Select the contiguous prefix of MFD unmasked draft slots passing conf_threshold."""
    n = len(confidences)
    if n == 0:
        return 0
    cap = n if max_span is None else min(n, max(0, int(max_span)))
    if cap <= 0:
        return 0
    floor = min(cap, max(1, int(min_span)))
    thresh = float(conf_threshold)
    if thresh <= 0.0:
        return cap
    span = 0
    for c in confidences[:cap]:
        if float(c) >= thresh:
            span += 1
        else:
            break
    return max(floor, span)


class PEagleMFDDrafter(nn.Module):
    """U36 P-EAGLE / MFD one-pass block-diffusion drafter for UnifiedSpeculatorRouter Tier 2.

    Combines:
      1. P-EAGLE parallel multi-step feature conditioning via ``FeatureSink`` +
         fused anchor-embedding/feature projection (``eagle_fuse``) + per-slot
         diffusion embeddings (``slot_embed``, ``mask_embed``).
      2. One-pass MFD (Masked Feature Diffusion) denoising through a stack of
         ``DFlash2DraftBlock`` layers and shared target ``lm_head`` projection via
         ``_project_shared_lm_head``.
      3. Confidence-guided unmask span selection via ``select_mfd_draft_span``.
    """

    is_fixed_block_drafter: bool = True
    needs_hidden_tap: bool = True

    def __init__(
        self,
        config: PEagleMFDConfig,
        *,
        embed_tokens: nn.Embedding | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        h = int(config.hidden_size)
        b_sz = int(config.block_size)
        self.block_size = b_sz
        self.target_layer_ids = tuple(int(i) for i in config.target_layer_ids)

        self.feature_sink = FeatureSink(
            hidden_size=h,
            target_layer_ids=config.target_layer_ids,
            window_size=config.window_size,
            rms_eps=config.rms_eps,
            qwen35_norm=config.qwen35_norm,
        )
        # P-EAGLE fusion: combines target context feature + anchor token embedding.
        self.eagle_fuse = nn.Linear(2 * h, h, bias=False)
        self.slot_embed = nn.Embedding(b_sz, h)
        self.mask_embed = nn.Parameter(torch.zeros(h))

        dflash_cfg = config.to_dflash2_config()
        self.blocks = nn.ModuleList([DFlash2DraftBlock(dflash_cfg) for _ in range(int(config.num_layers))])
        norm_init = torch.zeros(h) if config.qwen35_norm else torch.ones(h)
        self.final_norm_weight = nn.Parameter(norm_init)

        self._embed_tokens: nn.Embedding = (
            embed_tokens if embed_tokens is not None else nn.Embedding(int(config.vocab_size), h)
        )
        self._lm_head: nn.Module | torch.Tensor = (
            lm_head if lm_head is not None else nn.Linear(h, int(config.vocab_size), bias=False)
        )
        self._last_ctx_h: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return self.feature_sink.seq_len

    def reset(self) -> None:
        self.feature_sink.reset()
        for blk in self.blocks:
            blk.reset()
        self._last_ctx_h = None

    def crop(self, new_len: int) -> None:
        self.feature_sink.crop(new_len)
        for blk in self.blocks:
            blk.crop(new_len)

    def observe_context(self, target_features: Any) -> torch.Tensor:
        """Ingest target hidden taps into FeatureSink and update block context KV rings."""
        h_ctx = self.feature_sink.update(target_features)
        for blk in self.blocks:
            blk.update_context_kv(h_ctx)
        self._last_ctx_h = h_ctx[:, -1:, :].detach()
        return h_ctx

    def forward_block_logits(
        self,
        anchor_token: int | torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        num_slots: int | None = None,
    ) -> torch.Tensor:
        """Run one-pass P-EAGLE + MFD denoising and return logits [K, V] for K = num_slots - 1."""
        dev = self.eagle_fuse.weight.device
        dt = self.eagle_fuse.weight.dtype
        n_slots = self.block_size if num_slots is None else max(2, min(self.block_size, int(num_slots)))

        if isinstance(anchor_token, torch.Tensor):
            tok_t = anchor_token.reshape(1).to(device=self._embed_tokens.weight.device, dtype=torch.long)
        else:
            tok_t = torch.tensor([int(anchor_token)], device=self._embed_tokens.weight.device, dtype=torch.long)
        anchor_emb = self._embed_tokens(tok_t).to(device=dev, dtype=dt)  # [1, H]

        if hidden is not None:
            ctx = hidden.detach().to(device=dev, dtype=dt)
            if ctx.ndim == 3:
                ctx = ctx[:, -1, :]
            elif ctx.ndim == 1:
                ctx = ctx.unsqueeze(0)
            else:
                ctx = ctx[-1:, :]
        elif self._last_ctx_h is not None:
            ctx = self._last_ctx_h[:, -1, :].to(device=dev, dtype=dt)
        else:
            ctx = torch.zeros_like(anchor_emb)

        # Parallel EAGLE conditioning: slot 0 is anchor, slots 1..n_slots-1 are masked diffusion slots.
        fused_anchor = self.eagle_fuse(torch.cat([ctx, anchor_emb], dim=-1))  # [1, H]
        slot_ids = torch.arange(n_slots, device=dev, dtype=torch.long)
        pos_emb = self.slot_embed(slot_ids).unsqueeze(0).to(dtype=dt)  # [1, n_slots, H]

        mask_vec = self.mask_embed.to(device=dev, dtype=dt).view(1, 1, -1)
        x = mask_vec.expand(1, n_slots, -1).clone()
        x[:, 0, :] = fused_anchor
        x[:, 1:, :] = x[:, 1:, :] + fused_anchor.unsqueeze(1)
        x = x + pos_emb

        anchor_state = fused_anchor.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, anchor_state=anchor_state)

        draft_h = _rms_norm(
            x[:, 1:, :],
            self.final_norm_weight,
            eps=self.config.rms_eps,
            qwen35_norm=self.config.qwen35_norm,
        ).squeeze(0)  # [n_slots - 1, H]
        return _project_shared_lm_head(self._lm_head, draft_h, self.config.valid_vocab_size)

    @torch.inference_mode()
    def propose(
        self,
        last_token: int,
        *,
        max_k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        hidden: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        """One-pass P-EAGLE/MFD block proposal compatible with UnifiedSpeculatorRouter Tier 2."""
        max_slots_k = self.block_size - 1
        k_cap = max_slots_k if max_k is None else min(max_slots_k, max(0, int(max_k)))
        if k_cap <= 0:
            return [], [], []

        logits = self.forward_block_logits(last_token, hidden=hidden, num_slots=k_cap + 1)
        logits_f = logits.detach().to(dtype=torch.float32)
        temp = float(temperature)
        tp = float(top_p)
        v_cap = self.config.valid_vocab_size

        raw_tokens: list[int] = []
        raw_dists: list[_DraftDistribution] = []
        raw_confs: list[float] = []

        if temp <= 0.0:
            probs_2d = torch.softmax(logits_f, dim=-1)
            tok_ids = torch.argmax(logits_f, dim=-1).tolist()
            for idx, tid in enumerate(tok_ids):
                t_int = int(tid)
                conf = float(probs_2d[idx, t_int].item())
                raw_tokens.append(t_int)
                raw_dists.append(_DraftDistribution(token_id=t_int, prob_of_token=1.0, is_point_mass=True))
                raw_confs.append(conf)
        else:
            probs_2d = _batched_logits_to_probs(logits_f, temp, tp, valid_vocab_size=v_cap)
            for idx in range(int(probs_2d.shape[0])):
                row = probs_2d[idx]
                if rng is not None:
                    t_int = int(torch.multinomial(row, num_samples=1, generator=rng).item())
                else:
                    t_int = int(torch.multinomial(row, num_samples=1).item())
                conf = float(row[t_int].item())
                raw_tokens.append(t_int)
                raw_dists.append(
                    _DraftDistribution(
                        token_id=t_int,
                        prob_of_token=conf,
                        full_probs=row,
                        is_point_mass=False,
                    )
                )
                raw_confs.append(conf)

        keep_n = select_mfd_draft_span(
            raw_confs,
            conf_threshold=self.config.mfd_conf_threshold,
            min_span=self.config.mfd_min_span,
            max_span=k_cap,
        )
        return raw_tokens[:keep_n], raw_dists[:keep_n], raw_confs[:keep_n]

    propose_with_dists = propose


__all__ = [
    "AdaptiveMBudgetConfig",
    "AdaptiveMBudgetController",
    "AgSpecIndex",
    "BilinearPathSelector",
    "CopyLoopSpeculator",
    "DFlash2Config",
    "DFlash2DraftBlock",
    "DFlash2Drafter",
    "DFly2Config",
    "DFly2Drafter",
    "DICESampler",
    "DSparkBucketScheduler",
    "DSparkConfig",
    "DSparkDrafter",
    "DSpineB16Config",
    "DSpineB16Drafter",
    "DynamicDepthwiseConv2Tap",
    "FRSpecVocabHead",
    "FeatureSink",
    "GaaDGrammarDrafter",
    "Int4MtpLinear",
    "LosslessVerifyResult",
    "NativeMTPDrafter",
    "PEagleMFDConfig",
    "PEagleMFDDrafter",
    "RoutedProposal",
    "SAMSpeculator",
    "SpeculativeChunk",
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeEngineDriver",
    "SpeculativeRollbackManager",
    "SpeculativeStats",
    "SpeculativeTree",
    "SuffixProtocolSpeculator",
    "SuffixSpeculator",
    "TokenRecyclingSpeculator",
    "UnifiedSpeculatorRouter",
    "UnifiedSpeculatorRouterConfig",
    "VegasCollect2QueryConfig",
    "VegasSelfSpecDrafter",
    "build_ddtree_from_log_probs",
    "evict_prune_chain",
    "evict_prune_tree",
    "lossless_verify_chain",
    "lossless_verify_tree",
    "profile_sps",
    "select_mfd_draft_span",
    "truncate_by_confidence",
    "verify_greedy_vectorized",
    "verify_rejection_vectorized",
]


def _default_use_token_recycling_for_device(device: torch.device | str | int | None = None) -> bool:
    """Disable token recycling on high-SM CUDA GPUs (>= 100 SMs) where vocab topk adds cold-chat overhead."""
    dev: Any = None
    if device is not None:
        if isinstance(device, (str, torch.device)):
            dev_obj = torch.device(device)
            if dev_obj.type != "cuda":
                return True
            dev = dev_obj.index
        else:
            dev = int(device)

    if not torch.cuda.is_available():
        return True
    if dev is None:
        try:
            dev = torch.cuda.current_device()
        except (RuntimeError, AssertionError):
            dev = 0
    try:
        props = torch.cuda.get_device_properties(dev)
        sm_count = int(getattr(props, "multi_processor_count", 0))
        return sm_count < 100
    except (RuntimeError, AssertionError, ValueError, TypeError):
        return True


def _make_default_auto_router(
    max_verify_len: int = 8,
    model: Any = None,
    *,
    device: torch.device | str | int | None = None,
    use_token_recycling: bool | None = None,
    use_tree_verify: bool | None = None,
    **kwargs: Any,
) -> UnifiedSpeculatorRouter:
    target_runner = kwargs.get("target_runner")
    if model is None and target_runner is not None:
        model = getattr(target_runner, "model", None)
    eff_device = device
    if eff_device is None and target_runner is not None:
        eff_device = getattr(target_runner, "device", None)
    if eff_device is None and model is not None:
        try:
            eff_device = _infer_model_device(model)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            eff_device = None

    eff_tr = (
        bool(use_token_recycling)
        if use_token_recycling is not None
        else _default_use_token_recycling_for_device(eff_device)
    )
    eff_tree = True if use_tree_verify is None else bool(use_tree_verify)

    ar_drafter: NativeMTPDrafter | None = None
    if model is not None:
        try:
            ar_drafter = NativeMTPDrafter.from_model(model)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            ar_drafter = None

    return UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            max_verify_len=min(16, max(2, int(max_verify_len))),
            enable_tier1_suffix=(ar_drafter is None),
            use_token_recycling=eff_tr,
            use_tree_verify=eff_tree,
        ),
        ar_drafter=ar_drafter,
    )


from . import fast_decode as _fd

_fd.register_auto_router_factory(_make_default_auto_router)
