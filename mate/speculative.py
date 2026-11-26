"""Speculative decoding (CPU SuffixDecoding, FR-Spec vocab shortlist, native MTP).

Integrates with MateEngine and IsoQuantHFCache.crop() for O(1) KV rollback
while keeping verification batches within M <= 8 tokens.
"""
from __future__ import annotations

from array import array
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._hf_utils import (
    _cache_kwarg_name,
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
    crop_fn = getattr(kv_cache, "crop", None)
    if callable(crop_fn):
        crop_fn(target_len)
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
        w = lm_head if isinstance(lm_head, torch.Tensor) else getattr(lm_head, "weight")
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
        w = lm_head if isinstance(lm_head, torch.Tensor) else getattr(lm_head, "weight")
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
            return self.full_probs.to(device=device, dtype=torch.float32)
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
        if target < self._total_len:
            self._total_len = target
        if self._total_len < self._start_pos:
            self._start_pos = self._total_len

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
            self._k_buf = torch.empty((b, n_kv, self.window_size, d), device=k.device, dtype=k.dtype)
            self._v_buf = torch.empty((b, n_kv, self.window_size, d), device=k.device, dtype=k.dtype)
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


def _infer_attn_head_layout(
    q_out: int,
    k_out: int,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
) -> tuple[int, int, int]:
    """Resolve (num_heads, num_kv_heads, head_dim) from projection dimensions."""
    if num_heads is not None and num_kv_heads is not None:
        if q_out % num_heads != 0:
            raise ValueError(f"q_out ({q_out}) must be divisible by num_heads ({num_heads})")
        head_dim = q_out // num_heads
        if k_out != num_kv_heads * head_dim:
            raise ValueError(f"k_out ({k_out}) must equal num_kv_heads * head_dim ({num_kv_heads * head_dim})")
        return num_heads, num_kv_heads, head_dim

    if num_heads is not None:
        head_dim = q_out // num_heads
        kv_h = max(1, k_out // head_dim)
        return num_heads, kv_h, head_dim

    for d in (128, 64, 32, 16, 8, 4, 2, 1):
        if q_out % d == 0 and k_out % d == 0:
            nh = q_out // d
            nkv = k_out // d
            if nh >= nkv and nh % nkv == 0:
                return nh, nkv, d
    return 1, 1, q_out


class _StaticCausalSelfAttn(nn.Module):
    """Single-layer causal self-attention with compact static KV ring for Native MTP."""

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
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        max_seq_len: int = 2048,
        rms_eps: float = 1e-6,
        qwen35_norm: bool = False,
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

        q_out = int(q_proj.shape[0])
        k_out = int(k_proj.shape[0])
        self.num_heads, self.num_kv_heads, self.head_dim = _infer_attn_head_layout(
            q_out, k_out, num_heads=num_heads, num_kv_heads=num_kv_heads
        )
        self.rms_eps = float(rms_eps)
        self.qwen35_norm = bool(qwen35_norm)
        self.kv_ring = _SlidingWindowKVRing(window_size=max_seq_len)

    @property
    def seq_len(self) -> int:
        return self.kv_ring.seq_len

    def crop(self, new_len: int) -> None:
        self.kv_ring.crop(new_len)

    def reset(self) -> None:
        self.kv_ring.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = (
            _rms_norm(x, self.attn_norm_w, eps=self.rms_eps, qwen35_norm=self.qwen35_norm)
            if self.attn_norm_w is not None
            else x
        )
        inp = h.to(dtype=self.q_w.dtype)
        b, s, _ = inp.shape

        q = F.linear(inp, self.q_w, self.q_b).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(inp, self.k_w, self.k_b).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(inp, self.v_w, self.v_b).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        prev_valid = self.kv_ring.valid_len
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

        merged = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        out = F.linear(merged, self.o_w, self.o_b).to(dtype=residual.dtype)
        _ = prev_valid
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
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        max_seq_len: int = 2048,
        rms_eps: float = 1e-6,
        qwen35_norm: bool = False,
    ) -> None:
        super().__init__()
        self.enorm = nn.Parameter(enorm_weight.detach().clone(), requires_grad=False) if enorm_weight is not None else None
        self.hnorm = nn.Parameter(hnorm_weight.detach().clone(), requires_grad=False) if hnorm_weight is not None else None
        self.eh_proj = nn.Linear(eh_proj_weight.shape[1], eh_proj_weight.shape[0], bias=eh_proj_bias is not None)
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
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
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


class _SwiGLUFFN(nn.Module):
    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("gate_w", gate_w.detach().clone())
        self.register_buffer("up_w", up_w.detach().clone())
        self.register_buffer("down_w", down_w.detach().clone())

    def delta(self, x: torch.Tensor) -> torch.Tensor:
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
    max_seq_len: int = 2048,
    rms_eps: float = 1e-6,
    qwen35_norm: bool = False,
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
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
            )
        )
    if not layers:
        raise ValueError("mtp_state_dict is empty")
    return layers


class NativeMTPDrafter:
    """Sequential causal-chain Multi-Token Prediction drafter (DeepSeek-V3, Qwen3.5, MiMo).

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
        embed_tokens: nn.Module | torch.Tensor | None = None,
        lm_head: nn.Module | torch.Tensor | None = None,
        fr_spec_head: FRSpecVocabHead | None = None,
        qwen35_norm: bool = False,
        valid_vocab_size: int | None = None,
        rms_eps: float = 1e-6,
        pre_norm_hidden: bool = False,
        max_seq_len: int = 2048,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
    ) -> None:
        if mtp_module is None and mtp_state_dict is None:
            mtp_module = _detect_mtp_module(model)

        if mtp_state_dict is not None:
            self.mtp_layers: list[nn.Module] = _parse_mtp_state_dict(
                mtp_state_dict,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                max_seq_len=max_seq_len,
                rms_eps=rms_eps,
                qwen35_norm=qwen35_norm,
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
        self.lm_head = lm_head if lm_head is not None else _detect_lm_head(model)
        if self.fr_spec_head is None and self.lm_head is None:
            raise ValueError("could not resolve lm_head from model; pass lm_head or fr_spec_head")

        self.qwen35_norm = bool(qwen35_norm)
        self.valid_vocab_size = valid_vocab_size
        self.rms_eps = float(rms_eps)
        self.pre_norm_hidden = bool(pre_norm_hidden)
        self._tapped_pre_norm_hidden: torch.Tensor | None = None

        # Infer full vocabulary size for stochastic rejection sampling.
        if self.fr_spec_head is not None:
            self.full_vocab_size = self.fr_spec_head.full_vocab_size
        elif isinstance(self.lm_head, torch.Tensor):
            self.full_vocab_size = int(self.lm_head.shape[0])
        elif self.lm_head is not None and isinstance(getattr(self.lm_head, "weight", None), torch.Tensor):
            self.full_vocab_size = int(self.lm_head.weight.shape[0])
        else:
            self.full_vocab_size = valid_vocab_size or 0

    @property
    def has_kv_cache(self) -> bool:
        return any(getattr(layer, "self_attn", None) is not None for layer in self.mtp_layers)

    @property
    def kv_seq_len(self) -> int:
        for layer in self.mtp_layers:
            if hasattr(layer, "kv_seq_len"):
                return int(layer.kv_seq_len)
        return 0

    def crop(self, new_len: int) -> None:
        """Roll back internal MTP self-attention KV buffers to new_len in O(1)."""
        for layer in self.mtp_layers:
            crop_fn = getattr(layer, "crop", None)
            if callable(crop_fn):
                crop_fn(new_len)

    def reset(self) -> None:
        """Reset internal MTP self-attention KV buffers and tapped hidden state."""
        self._tapped_pre_norm_hidden = None
        for layer in self.mtp_layers:
            reset_fn = getattr(layer, "reset", None)
            if callable(reset_fn):
                reset_fn()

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
        fr_spec_head: FRSpecVocabHead | None = None,
        qwen35_norm: bool | None = None,
        valid_vocab_size: int | None = None,
        rms_eps: float | None = None,
        pre_norm_hidden: bool = False,
        max_seq_len: int = 2048,
    ) -> NativeMTPDrafter | None:
        if not cls.detect(model):
            return None
        cfg = getattr(model, "config", None)
        if qwen35_norm is None:
            mtype = str(getattr(cfg, "model_type", "")).lower()
            qwen35_norm = "qwen3_5" in mtype or "qwen3.5" in mtype
        eps = rms_eps if rms_eps is not None else float(getattr(cfg, "rms_norm_eps", 1e-6))
        return cls(
            model=model,
            fr_spec_head=fr_spec_head,
            qwen35_norm=bool(qwen35_norm),
            valid_vocab_size=valid_vocab_size,
            rms_eps=eps,
            pre_norm_hidden=pre_norm_hidden,
            max_seq_len=max_seq_len,
        )

    def _embed(self, token_id: int, device: torch.device) -> torch.Tensor:
        if isinstance(self.embed_tokens, torch.Tensor):
            w = self.embed_tokens
            idx = torch.tensor([[token_id]], dtype=torch.long, device=w.device)
            return F.embedding(idx, w).to(device=device)
        emb_dev = _infer_model_device(self.embed_tokens)
        idx = torch.tensor([[token_id]], dtype=torch.long, device=emb_dev)
        return self.embed_tokens(idx).to(device=device)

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
        assert self.lm_head is not None
        if isinstance(self.lm_head, torch.Tensor):
            w = self.lm_head.to(device=head_hidden.device)
            logits = F.linear(head_hidden.to(dtype=w.dtype), w)
        else:
            head_dev = _infer_model_device(self.lm_head)
            w = getattr(self.lm_head, "weight", None)
            inp = head_hidden.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else head_hidden.dtype)
            logits = self.lm_head(inp)
        return _mask_padding_logits(logits, self.valid_vocab_size)

    def propose_with_dists(
        self,
        last_token_id: int,
        last_hidden: torch.Tensor,
        k: int = 3,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution]]:
        """Run k recursive MTP steps, returning draft tokens and their sampling distributions."""
        if k <= 0:
            return [], []

        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        cur_tok = int(last_token_id)
        cur_hidden = last_hidden

        with torch.no_grad():
            for step in range(k):
                next_hidden, head_hidden = self.step_hidden(cur_tok, cur_hidden, step_idx=step)
                vec_h = head_hidden[0, -1, :]

                if self.fr_spec_head is not None:
                    sub_logits, top_ids = self.fr_spec_head.draft_logits(vec_h)
                    if temperature <= 0.0:
                        sub_idx = int(torch.argmax(sub_logits.to(torch.float32)).item())
                        next_tok = int(top_ids[sub_idx].item())
                        dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                    else:
                        sub_probs = _logits_to_probs(sub_logits, temperature, top_p)
                        sub_idx = _sample_from_probs(sub_probs, rng=rng)
                        next_tok = int(top_ids[sub_idx].item())
                        q_prob = float(self.fr_spec_head.shortlist_prob(sub_probs, next_tok))
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=q_prob,
                            sub_probs=sub_probs,
                            top_token_ids=top_ids,
                            fr_spec_head=self.fr_spec_head,
                        )
                else:
                    logits = self._project_full_logits(vec_h)
                    if temperature <= 0.0:
                        next_tok = int(torch.argmax(logits.to(torch.float32)).item())
                        dist = _DraftDistribution(token_id=next_tok, prob_of_token=1.0, is_point_mass=True)
                    else:
                        probs = _logits_to_probs(logits, temperature, top_p)
                        next_tok = _sample_from_probs(probs, rng=rng)
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=float(probs[next_tok].item()),
                            full_probs=probs,
                        )

                draft_tokens.append(next_tok)
                draft_dists.append(dist)
                cur_tok = next_tok
                cur_hidden = next_hidden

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
        if target < self._total_len:
            self._total_len = target
        if self._total_len < self._start_pos:
            self._start_pos = self._total_len

    def extract_features(self, target_features: Any) -> torch.Tensor:
        """Normalize raw model output / layer hidden states into [B, M, len(target_layer_ids) * H]."""
        if hasattr(target_features, "hidden_states") and getattr(target_features, "hidden_states") is not None:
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
    """Block-local causal 2-tap dynamic depthwise convolution for DFlash 2.

    Computes Conv_k(x)_t = k_{t,0} * x_t + k_{t,1} * x_{t-1}, where position 0 reads the
    anchor/last verified state and (k_{t,0}, k_{t,1}) are predicted linearly from x_t.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        self.hidden_size = int(hidden_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.hidden_size * 2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
            self.gate_proj.bias[: self.hidden_size].fill_(1.0)
            self.gate_proj.bias[self.hidden_size :].zero_()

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

        out = k0 * inp + k1 * x_prev
        return out.squeeze(0) if unbatched else out


class BilinearPathSelector(nn.Module):
    """Low-rank top-K pairwise transition scorer and DP/greedy path selector for DFlash 2.

    Scores candidate token pairs in parallel over [L - 1, K, K]:
      S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
    and runs an exact DP (or greedy) walk over the [K, K] tables to pick a coherent sequence.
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
        unary = F.log_softmax(lg.to(dtype=torch.float32), dim=-1)
        top_unary, top_local = torch.topk(unary, k=k, dim=-1, largest=True, sorted=True)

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
        h_in = hs[1:].to(device=self.proj_h.weight.device, dtype=self.proj_h.weight.dtype)
        h_emb = self.proj_h(h_in).to(device=dev, dtype=torch.float32).unsqueeze(1)  # [L-1, 1, r]

        bilinear = torch.matmul(a_emb * h_emb, b_emb.transpose(-1, -2)).to(device=lg.device)  # [L-1, K, K]
        pair_scores = top_unary[1:].unsqueeze(1) + bilinear
        return top_ids, top_unary, pair_scores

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
        seq_len, k = int(top_ids.shape[0]), int(top_ids.shape[1])
        if seq_len == 0:
            empty_ids = torch.empty((0,), dtype=torch.long, device=top_ids.device)
            return empty_ids, pair_scores, torch.zeros((), dtype=torch.float32, device=top_ids.device)

        hs = hidden_states[0] if hidden_states.ndim == 3 else hidden_states
        init_scores = top_unary[0]  # [K]
        if anchor_id is not None and 0 <= int(anchor_id) < self.vocab_size:
            dev = self.proj_a.weight.device
            a0 = self.proj_a(torch.tensor([int(anchor_id)], dtype=torch.long, device=dev)).to(torch.float32)  # [1, r]
            h0 = self.proj_h(hs[:1].to(device=self.proj_h.weight.device, dtype=self.proj_h.weight.dtype)).to(
                device=dev, dtype=torch.float32
            )  # [1, r]
            b0 = self.proj_b(top_ids[0].to(device=dev)).to(torch.float32)  # [K, r]
            anc_bonus = torch.matmul(a0 * h0, b0.transpose(-1, -2)).squeeze(0).to(device=init_scores.device)
            init_scores = init_scores + anc_bonus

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

        # Exact Viterbi DP over [L - 1, K, K] transition tables.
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
    block_size: int = 4  # B in {2, 4, 8}; defaults to 4 for quantized targets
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
        if self.block_size not in (2, 4, 8):
            raise ValueError(f"block_size must be in (2, 4, 8), got {self.block_size}")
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


class DFlash2DraftBlock(nn.Module):
    """Lightweight DFlash 2 block with 2-tap dynamic depthwise convs and sliding-window context KV."""

    def __init__(self, config: DFlash2Config) -> None:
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
        self.rms_eps = float(config.rms_eps)
        self.qwen35_norm = bool(config.qwen35_norm)

        self.conv_pre_attn = DynamicDepthwiseConv2Tap(h)
        norm_init = torch.zeros(h) if config.qwen35_norm else torch.ones(h)
        self.input_norm_weight = nn.Parameter(norm_init.clone())

        self.q_proj = nn.Linear(h, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(h, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, h, bias=False)
        self.conv_post_attn = DynamicDepthwiseConv2Tap(h)

        self.post_attn_norm_weight = nn.Parameter(norm_init.clone())
        self.conv_pre_mlp = DynamicDepthwiseConv2Tap(h)
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)
        self.conv_post_mlp = DynamicDepthwiseConv2Tap(h)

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

        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_att = k_all.repeat_interleave(rep, dim=1)
            v_att = v_all.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_all, v_all

        attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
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
            for prefix in ("dflash2.", "drafter.", "model.dflash2."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    break
            cleaned[k] = v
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

        head = self.lm_head
        assert head is not None
        if isinstance(head, torch.Tensor):
            w = head.to(device=draft_h.device)
            logits = F.linear(draft_h.to(dtype=w.dtype), w)
        else:
            head_dev = _infer_model_device(head)
            w = getattr(head, "weight", None)
            inp = draft_h.to(device=head_dev, dtype=w.dtype if isinstance(w, torch.Tensor) else draft_h.dtype)
            logits = head(inp).to(device=draft_h.device)
        return _mask_padding_logits(logits, self.config.valid_vocab_size), None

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
        if draft_k <= 0:
            self._last_proposed_k = 0
            v_out = self.fr_spec_head.shortlist_size if self.fr_spec_head is not None else self.config.vocab_size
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
        draft_ids, draft_probs = self.propose(
            anchor_tok=last_token_id,
            target_features=target_features,
            k=k,
            temperature=temperature,
            top_p=top_p,
            use_path_selector=use_path_selector,
            rng=rng,
        )
        dists: list[_DraftDistribution] = []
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
            resolved_buckets = tuple(sorted(set(int(b) for b in buckets) | {1}))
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
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None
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


# ---------------------------------------------------------------------------
# DICE Synchronized RNG (2611.27891), GaaD Zero-Logit Grammar Drafter
# (2611.28349), CopyLoop Training-Free Looped Speculator (2610.38822),
# and Unified EngineStepBackend + SpeculatorProtocol Driver.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# GaaD: Grammar-as-a-Drafter (2611.28349)
# ---------------------------------------------------------------------------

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
            if len(piece) > self._max_piece_len:
                self._max_piece_len = len(piece)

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


# ---------------------------------------------------------------------------
# CopyLoop: Training-Free Looped Speculator (2610.38822)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Unified SpeculatorProtocol Adapter & EngineStepBackend Driver
# ---------------------------------------------------------------------------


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
    ) -> None:
        self.backend = backend
        self.speculator = speculator
        self.dice_sampler = dice_sampler
        self.tokenizer = tokenizer
        self.max_draft_tokens = max(1, int(max_draft_tokens))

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
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None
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


__all__ = [
    "BilinearPathSelector",
    "CopyLoopSpeculator",
    "DFlash2Config",
    "DFlash2DraftBlock",
    "DFlash2Drafter",
    "DICESampler",
    "DSparkBucketScheduler",
    "DynamicDepthwiseConv2Tap",
    "FRSpecVocabHead",
    "FeatureSink",
    "GaaDGrammarDrafter",
    "NativeMTPDrafter",
    "SpeculativeChunk",
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeEngineDriver",
    "SpeculativeStats",
    "SuffixProtocolSpeculator",
    "SuffixSpeculator",
    "profile_sps",
    "verify_greedy_vectorized",
    "verify_rejection_vectorized",
]
