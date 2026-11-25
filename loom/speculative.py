"""Speculative decoding (CPU SuffixDecoding, FR-Spec vocab shortlist, native MTP).

Integrates with LoomEngine and IsoQuantHFCache.crop() for O(1) KV rollback
while keeping verification batches within M <= 8 tokens.
"""
from __future__ import annotations

from array import array
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_cache import IsoQuantHFCache, _cache_kwarg_name, _infer_model_device
from .server import _extract_past_kv, _is_eos, _sample_next_token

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


def _mask_padding_logits(logits: torch.Tensor, valid_vocab_size: int | None) -> torch.Tensor:
    if valid_vocab_size is None or valid_vocab_size >= logits.shape[-1]:
        return logits
    out = logits.clone()
    out[..., valid_vocab_size:] = float("-inf")
    return out


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    vec = _mask_padding_logits(logits.detach().to(dtype=torch.float32), valid_vocab_size)
    if temperature <= 0.0:
        probs = torch.zeros_like(vec)
        probs[int(torch.argmax(vec).item())] = 1.0
        return probs

    scaled = vec / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        out = torch.zeros_like(vec)
        out.scatter_(0, sorted_idx, filtered)
        return out

    return torch.softmax(scaled, dim=-1)


def _sample_from_probs(probs: torch.Tensor, rng: torch.Generator | None = None) -> int:
    if rng is not None and probs.device.type != "cpu":
        # Draw on CPU when caller supplies a CPU Generator so tests stay deterministic.
        return int(torch.multinomial(probs.cpu(), 1, generator=rng).item())
    return int(torch.multinomial(probs, 1, generator=rng).item())


def _sample_with_generator(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> int:
    masked = _mask_padding_logits(logits, valid_vocab_size)
    if temperature <= 0.0:
        return int(torch.argmax(masked.detach().to(torch.float32)).item())
    if rng is None:
        return _sample_next_token(masked, temperature, top_p)
    probs = _logits_to_probs(masked, temperature, top_p)
    return _sample_from_probs(probs, rng=rng)


@contextmanager
def _causal_sdpa_if_loom_e8(model: Any, active: bool) -> Iterator[None]:
    """Use HF sdpa causal masking for multi-token verify passes on loom_e8 models."""
    if not active:
        yield
        return
    cfg = getattr(model, "config", None)
    saved: list[tuple[Any, str]] = []
    for sub in (cfg, getattr(cfg, "text_config", None) if cfg is not None else None):
        if sub is not None and getattr(sub, "_attn_implementation", None) == "loom_e8":
            saved.append((sub, "loom_e8"))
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
    try:
        params = inspect.signature(target).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    kwargs: dict[str, Any] = {}
    if has_var_kw or "use_cache" in params:
        kwargs["use_cache"] = True
    if output_hidden_states and (has_var_kw or "output_hidden_states" in params):
        kwargs["output_hidden_states"] = True
    if kv_cache is not None:
        cache_key = _cache_kwarg_name(target, model)
        if has_var_kw or cache_key in params:
            kwargs[cache_key] = kv_cache
        elif "past_key_values" in params:
            kwargs["past_key_values"] = kv_cache
        elif "cache" in params:
            kwargs["cache"] = kv_cache

    is_multi_verify = (
        input_ids.ndim >= 2
        and int(input_ids.shape[1]) > 1
        and _get_cache_seq_len(kv_cache) > 0
    )
    with _causal_sdpa_if_loom_e8(model, active=is_multi_verify):
        if has_var_kw or "input_ids" in params:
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

        # Clamp so verify_len = k + 1 stays inside loom's M <= max_verify_len budget.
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
    is_point_mass: bool = False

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
        self.mlp: nn.Module | None = None
        if gate_proj is not None and up_proj is not None and down_proj is not None:
            self.mlp = _SwiGLUFFN(gate_proj, up_proj, down_proj)


class _SwiGLUFFN(nn.Module):
    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("gate_w", gate_w.detach().clone())
        self.register_buffer("up_w", up_w.detach().clone())
        self.register_buffer("down_w", down_w.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x.to(dtype=self.gate_w.dtype)
        return x + F.linear(F.silu(F.linear(inp, self.gate_w)) * F.linear(inp, self.up_w), self.down_w).to(x.dtype)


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


def _parse_mtp_state_dict(state_dict: Mapping[str, torch.Tensor]) -> list[nn.Module]:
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
        gate_w = sd.get("mlp.gate_proj.weight")
        up_w = sd.get("mlp.up_proj.weight")
        down_w = sd.get("mlp.down_proj.weight")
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
    ) -> None:
        if mtp_module is None and mtp_state_dict is None:
            mtp_module = _detect_mtp_module(model)

        if mtp_state_dict is not None:
            self.mtp_layers: list[nn.Module] = _parse_mtp_state_dict(mtp_state_dict)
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

        # Infer full vocabulary size for stochastic rejection sampling.
        if self.fr_spec_head is not None:
            self.full_vocab_size = self.fr_spec_head.full_vocab_size
        elif isinstance(self.lm_head, torch.Tensor):
            self.full_vocab_size = int(self.lm_head.shape[0])
        elif self.lm_head is not None and isinstance(getattr(self.lm_head, "weight", None), torch.Tensor):
            self.full_vocab_size = int(self.lm_head.weight.shape[0])
        else:
            self.full_vocab_size = valid_vocab_size or 0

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
                        dist = _DraftDistribution(
                            token_id=next_tok,
                            prob_of_token=float(sub_probs[sub_idx].item()),
                            sub_probs=sub_probs,
                            top_token_ids=top_ids,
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


@dataclass(slots=True)
class SpeculativeConfig:
    """Configuration for SpeculativeDecoder."""

    mode: str = "auto"  # "suffix", "mtp", "hybrid", or "auto"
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

    def __post_init__(self) -> None:
        if self.mode not in ("suffix", "mtp", "hybrid", "auto"):
            raise ValueError(
                f"unsupported speculative mode {self.mode!r}; expected 'suffix', 'mtp', 'hybrid', or 'auto'"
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
            "tau_guard_skips": self.tau_guard_skips,
            "relaxed_accepts": self.relaxed_accepts,
            "ema_tau": self.ema_tau,
            "elapsed_sec": self.elapsed_sec,
            "tok_per_sec": self.tok_per_sec,
            "kv_compression_ratio": self.kv_compression_ratio,
        }


@dataclass(slots=True)
class SpeculativeChunk:
    """Streaming output chunk compatible with loom.server.StreamChunk."""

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
        self._prompt_text = prompt_text
        self._gen_ids: list[int] = []
        self.in_think = False

        if self._token_id_mode:
            for tid in prompt_ids:
                self._apply_token_id(int(tid))
        elif prompt_text:
            self.in_think = self._scan_text(prompt_text)

    def _apply_token_id(self, tid: int) -> None:
        if tid in self._open_ids:
            self.in_think = True
        elif tid in self._close_ids:
            self.in_think = False

    def _scan_text(self, text: str) -> bool:
        open_pos = text.rfind(self._open_tag)
        close_pos = text.rfind(self._close_tag)
        return open_pos > close_pos

    def advance(self, token_id: int) -> None:
        tid = int(token_id)
        self._gen_ids.append(tid)
        if self._token_id_mode:
            self._apply_token_id(tid)
            return
        if self._tokenizer is None:
            return
        try:
            decoded = self._tokenizer.decode(self._gen_ids, skip_special_tokens=False)
        except TypeError:
            decoded = self._tokenizer.decode(self._gen_ids)
        self.in_think = self._scan_text(self._prompt_text + decoded)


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
    """Lossless speculative decoder supporting SuffixDecoding, Native MTP, and Hybrid modes."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any = None,
        config: SpeculativeConfig | None = None,
        *,
        suffix_speculator: SuffixSpeculator | None = None,
        mtp_drafter: NativeMTPDrafter | None = None,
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
            )
        else:
            self.mtp_drafter = None

        if self.config.mode == "mtp" and self.mtp_drafter is None:
            raise ValueError("mode='mtp' requires a NativeMTPDrafter or model with preserved MTP weights")

        if self.config.mode == "auto":
            self.active_mode = "hybrid" if self.mtp_drafter is not None else "suffix"
        else:
            self.active_mode = self.config.mode

    @classmethod
    def from_engine(
        cls,
        engine: Any,
        config: SpeculativeConfig | None = None,
        **kwargs: Any,
    ) -> SpeculativeDecoder:
        """Wrap an existing LoomEngine with speculative decoding using its KV cache setup."""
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
        need_hidden = self.active_mode in ("mtp", "hybrid") and self.mtp_drafter is not None
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None
        holdback = max((len(s) - 1 for s in stop_seqs), default=0)

        with self._lock:
            cache = kv_cache if kv_cache is not None else self._make_kv_cache()
            stats = SpeculativeStats(prompt_tokens=prompt_tokens)
            self.suffix_speculator.reset_request(commit_to_session=False)
            self.suffix_speculator.update(prompt_list)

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
                out = _spec_forward_step(self.model, input_ids, cache, output_hidden_states=need_hidden)

            past_kv = cache if cache is not None else _extract_past_kv(out)
            cur_ids = input_ids
            generated_ids: list[int] = []
            context_ids: list[int] = list(prompt_list)
            emitted_text = ""
            full_text = ""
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
                nonlocal emitted_text, full_text, finish_reason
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

                    if self.tokenizer is not None:
                        full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                        if stop_seqs:
                            hits = [full_text.find(s) for s in stop_seqs if s in full_text]
                            if hits:
                                clipped = full_text[: min(hits)]
                                delta = clipped[len(emitted_text) :]
                                if delta or unemitted_tids:
                                    chunks.append(SpeculativeChunk(text=delta, token_ids=tuple(unemitted_tids)))
                                    unemitted_tids.clear()
                                emitted_text = clipped
                                finish_reason = "stop"
                                stopped = True
                                break
                            safe_end = max(len(emitted_text), len(full_text) - holdback)
                            delta = full_text[len(emitted_text) : safe_end]
                            if delta:
                                chunks.append(SpeculativeChunk(text=delta, token_ids=tuple(unemitted_tids)))
                                unemitted_tids.clear()
                                emitted_text = full_text[:safe_end]
                        else:
                            delta = full_text[len(emitted_text) :]
                            if delta:
                                chunks.append(SpeculativeChunk(text=delta, token_ids=tuple(unemitted_tids)))
                                unemitted_tids.clear()
                                emitted_text = full_text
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
            pending_hidden = _extract_last_hidden(out)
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
                            out = _spec_forward_step(
                                self.model, step_ids, past_kv, output_hidden_states=need_hidden
                            )
                            if cache is None:
                                past_kv = _extract_past_kv(out)
                        else:
                            cur_ids = torch.cat([cur_ids, step_ids], dim=1)
                            out = _spec_forward_step(
                                self.model, cur_ids, None, output_hidden_states=need_hidden
                            )
                    stats.verify_steps += 1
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
                    pending_hidden = _extract_last_hidden(out)
                    if pending_hidden is not None:
                        pending_hidden = pending_hidden[:, -1:, :]
                    continue

                # Multi-token speculative verification pass (M = k + 1 <= max_verify_len).
                k = len(draft_tokens)
                saved_state = self.state_snapshot_fn() if self.state_snapshot_fn is not None else None
                verify_ids = torch.tensor([[pending_tok, *draft_tokens]], dtype=torch.long, device=device)

                with torch.no_grad():
                    if past_kv is not None:
                        out = _spec_forward_step(
                            self.model, verify_ids, past_kv, output_hidden_states=need_hidden
                        )
                        if cache is None:
                            past_kv = _extract_past_kv(out)
                    else:
                        full_verify = torch.cat([cur_ids, verify_ids], dim=1)
                        out = _spec_forward_step(
                            self.model, full_verify, None, output_hidden_states=need_hidden
                        )

                stats.verify_steps += 1
                stats.draft_steps += 1
                stats.total_draft_tokens += k
                if source == "suffix":
                    stats.suffix_draft_steps += 1
                elif source == "mtp":
                    stats.mtp_draft_steps += 1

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
                raw_h = _extract_last_hidden(out)
                if raw_h is not None:
                    verify_h = raw_h[:, -(k + 1) :, :]
                    pending_hidden = verify_h[:, n_accepted : n_accepted + 1, :]
                else:
                    pending_hidden = None

            if finish_reason != "stop" and self.tokenizer is not None and len(emitted_text) < len(full_text):
                tail = full_text[len(emitted_text) :]
                if tail or unemitted_tids:
                    yield SpeculativeChunk(text=tail, token_ids=tuple(unemitted_tids))
                    unemitted_tids.clear()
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


__all__ = [
    "FRSpecVocabHead",
    "NativeMTPDrafter",
    "SpeculativeChunk",
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeStats",
    "SuffixSpeculator",
]
