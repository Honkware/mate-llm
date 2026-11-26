"""Stdlib OpenAI-compatible HTTP server, B=64 continuous batching, RR-Evict, Basin, and KV Provenance."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import uuid

import torch

from ._hf_utils import (
    _cache_kwarg_name,
    _extract_past_kv,
    _get_callable_signature_info,
    _infer_model_device,
    _resolve_cache_kwarg,
)
from ._protocols import EngineStepBackend
from ._sampling import (
    _IncrementalDetokenizer,
    _is_eos,
    _sample_next_token,
)
from .hf_cache import (
    IsoQuantHFCache,
    enable_fast_e8_attention,
)


@dataclass(slots=True)
class StreamChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tok_per_sec: float = 0.0
    kv_compression_ratio: float = 0.0


def compute_kv_provenance_hash(
    model_id: str,
    quant_bits: int,
    adapter_id: str = "",
    tenant_salt: str = "",
    kv_bits: int = 3,
) -> int:
    """Compute a 64-bit injective SHA-256 provenance hash bound into radix cache keys.

    Length-prefixes every field so distinct tuples of (model_id, quant_bits, adapter_id,
    tenant_salt, kv_bits) map injectively into disjoint cache namespaces with zero
    cross-tenant or cross-adapter prefix leaks.
    """
    hasher = hashlib.sha256()
    fields = (
        str(model_id),
        str(int(quant_bits)),
        str(adapter_id),
        str(tenant_salt),
        str(int(kv_bits)),
    )
    for item in fields:
        encoded = item.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "big"))
        hasher.update(encoded)
    return int.from_bytes(hasher.digest()[:8], "big")


@dataclass(frozen=True, slots=True)
class KVProvenance:
    """Immutable 64-bit KV provenance identity for multi-tenant/multi-adapter isolation."""

    model_id: str
    quant_bits: int = 4
    adapter_id: str = ""
    tenant_salt: str = ""
    kv_bits: int = 3

    @property
    def hash64(self) -> int:
        return compute_kv_provenance_hash(
            self.model_id,
            self.quant_bits,
            self.adapter_id,
            self.tenant_salt,
            self.kv_bits,
        )


def _resolve_provenance_hash(provenance: KVProvenance | int) -> int:
    if isinstance(provenance, KVProvenance):
        return provenance.hash64
    return int(provenance) & 0xFFFFFFFFFFFFFFFF


def _chunk_tokens(token_ids: Sequence[int], chunk_size: int) -> list[tuple[int, ...]]:
    step = max(1, int(chunk_size))
    ids = [int(t) for t in token_ids]
    return [tuple(ids[i : i + step]) for i in range(0, len(ids), step)]


@dataclass(eq=False)
class _RadixNode:
    prov_hash: int
    chunk: tuple[int, ...]
    parent: _RadixNode | None
    depth: int
    session_id: str
    kv_handle: Any = None
    ref_count: int = 0
    last_access: int = 0
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return len(self.chunk)


@dataclass(slots=True)
class PrefixMatch:
    matched_tokens: int
    matched_pages: int
    leaf: _RadixNode | None
    kv_handles: list[Any]
    provenance_hash: int


class RadixPrefixCache:
    """Chunked radix prefix cache with RR-Evict and 64-bit KV Provenance isolation.

    Supports ``eviction_policy="rr_evict"`` (round-robin tail-chunk eviction across
    idle sessions, eliminating LRU recency-synchronization wipes) as well as
    ``"lru"`` for direct comparison and ablation tests.
    """

    def __init__(
        self,
        capacity_pages: int = 4096,
        chunk_size: int = 16,
        eviction_policy: str = "rr_evict",
    ) -> None:
        if int(capacity_pages) <= 0:
            raise ValueError(f"capacity_pages must be positive, got {capacity_pages}")
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        policy = str(eviction_policy).strip().lower()
        if policy not in ("rr_evict", "lru"):
            raise ValueError(f"unsupported eviction_policy {eviction_policy!r}; expected 'rr_evict' or 'lru'")

        self.capacity_pages = int(capacity_pages)
        self.chunk_size = int(chunk_size)
        self.eviction_policy = policy

        self._lock = threading.RLock()
        self._roots: dict[int, _RadixNode] = {}
        self._nodes: set[_RadixNode] = set()
        self._rr_sessions: list[str] = []
        self._rr_session_set: set[str] = set()
        self._rr_cursor = 0
        self._clock = 0

        self.used_pages = 0
        self.lookup_count = 0
        self.hit_count = 0
        self.total_prompt_tokens = 0
        self.matched_prompt_tokens = 0
        self.evicted_pages = 0

    def _get_or_create_root(self, prov_hash: int) -> _RadixNode:
        root = self._roots.get(prov_hash)
        if root is None:
            root = _RadixNode(
                prov_hash=prov_hash,
                chunk=(),
                parent=None,
                depth=0,
                session_id="",
            )
            self._roots[prov_hash] = root
        return root

    def _register_session(self, session_id: str) -> None:
        if session_id and session_id not in self._rr_session_set:
            self._rr_session_set.add(session_id)
            self._rr_sessions.append(session_id)

    def _remove_leaf_node(self, node: _RadixNode) -> None:
        parent = node.parent
        if parent is not None:
            parent.children.pop(node.chunk, None)
        node.parent = None
        if node in self._nodes:
            self._nodes.remove(node)
            self.used_pages -= 1
            self.evicted_pages += 1

    def _evict_one_lru(self) -> bool:
        victim: _RadixNode | None = None
        for node in self._nodes:
            if node.children or node.ref_count > 0:
                continue
            if victim is None or (node.last_access, -node.depth) < (victim.last_access, -victim.depth):
                victim = node
        if victim is None:
            return False
        self._remove_leaf_node(victim)
        return True

    def _evict_one_rr(self) -> bool:
        leaves_by_session: dict[str, list[_RadixNode]] = {}
        for node in self._nodes:
            if node.children or node.ref_count > 0:
                continue
            leaves_by_session.setdefault(node.session_id, []).append(node)
        if not leaves_by_session:
            return False

        # Ensure every session with an evictable leaf is tracked in the circular ring.
        for sid in sorted(leaves_by_session.keys()):
            self._register_session(sid)

        n_sess = len(self._rr_sessions)
        if n_sess == 0:
            return self._evict_one_lru()

        chosen_sid: str | None = None
        for offset in range(n_sess):
            idx = (self._rr_cursor + offset) % n_sess
            cand_sid = self._rr_sessions[idx]
            if cand_sid in leaves_by_session:
                chosen_sid = cand_sid
                self._rr_cursor = (idx + 1) % n_sess
                break

        if chosen_sid is None:
            # Fallback for unnamed/root-session leaves if any exist.
            chosen_sid = next(iter(leaves_by_session.keys()))

        # Evict only the deepest tail chunk from this session, preserving its earlier prefix.
        session_leaves = leaves_by_session[chosen_sid]
        victim = max(session_leaves, key=lambda n: (n.depth, -n.last_access))
        self._remove_leaf_node(victim)
        return True

    def evict(self, needed_pages: int) -> int:
        """Evict up to needed_pages unpinned tail chunks according to eviction_policy."""
        need = int(needed_pages)
        if need <= 0:
            return 0
        evicted = 0
        with self._lock:
            while evicted < need:
                ok = self._evict_one_rr() if self.eviction_policy == "rr_evict" else self._evict_one_lru()
                if not ok:
                    break
                evicted += 1
        return evicted

    def pin_chain(self, leaf: _RadixNode | None) -> None:
        with self._lock:
            cur = leaf
            while cur is not None and cur.parent is not None:
                cur.ref_count += 1
                cur = cur.parent

    def unpin_chain(self, leaf: _RadixNode | None) -> None:
        with self._lock:
            cur = leaf
            while cur is not None and cur.parent is not None:
                if cur.ref_count > 0:
                    cur.ref_count -= 1
                cur = cur.parent

    def match_prefix(
        self,
        token_ids: Sequence[int],
        provenance: KVProvenance | int,
        *,
        pin: bool = False,
        record_stats: bool = True,
    ) -> PrefixMatch:
        """Find longest cached prefix matching token_ids under the exact 64-bit provenance."""
        prov_hash = _resolve_provenance_hash(provenance)
        chunks = _chunk_tokens(token_ids, self.chunk_size)

        with self._lock:
            if record_stats:
                self.lookup_count += 1
                self.total_prompt_tokens += len(token_ids)

            root = self._roots.get(prov_hash)
            if root is None or not chunks:
                return PrefixMatch(0, 0, None, [], prov_hash)

            cur = root
            matched_tokens = 0
            matched_pages = 0
            handles: list[Any] = []
            for ch in chunks:
                nxt = cur.children.get(ch)
                if nxt is None:
                    break
                self._clock += 1
                nxt.last_access = self._clock
                cur = nxt
                matched_tokens += nxt.n_tokens
                matched_pages += 1
                handles.append(nxt.kv_handle)

            leaf = None if cur is root else cur
            if pin and leaf is not None:
                self.pin_chain(leaf)

            if record_stats and matched_tokens > 0:
                self.hit_count += 1
                self.matched_prompt_tokens += matched_tokens

            return PrefixMatch(matched_tokens, matched_pages, leaf, handles, prov_hash)

    def insert_prefix(
        self,
        token_ids: Sequence[int],
        provenance: KVProvenance | int,
        session_id: str,
        *,
        kv_handles: Sequence[Any] | None = None,
        pin: bool = False,
    ) -> _RadixNode | None:
        """Insert token_ids chunks under provenance, evicting tail chunks when at capacity."""
        prov_hash = _resolve_provenance_hash(provenance)
        chunks = _chunk_tokens(token_ids, self.chunk_size)
        if not chunks:
            return None

        sid = str(session_id)
        with self._lock:
            self._register_session(sid)
            root = self._get_or_create_root(prov_hash)
            cur = root
            for idx, ch in enumerate(chunks):
                nxt = cur.children.get(ch)
                if nxt is not None:
                    self._clock += 1
                    nxt.last_access = self._clock
                    cur = nxt
                    continue

                if self.used_pages >= self.capacity_pages:
                    if self.evict(1) == 0:
                        break

                self._clock += 1
                handle = kv_handles[idx] if (kv_handles is not None and idx < len(kv_handles)) else None
                nxt = _RadixNode(
                    prov_hash=prov_hash,
                    chunk=ch,
                    parent=cur,
                    depth=cur.depth + 1,
                    session_id=sid,
                    kv_handle=handle,
                    ref_count=0,
                    last_access=self._clock,
                )
                cur.children[ch] = nxt
                self._nodes.add(nxt)
                self.used_pages += 1
                cur = nxt

            leaf = None if cur is root else cur
            if pin and leaf is not None:
                self.pin_chain(leaf)
            return leaf

    def token_hit_rate(self) -> float:
        with self._lock:
            if self.total_prompt_tokens == 0:
                return 0.0
            return float(self.matched_prompt_tokens) / float(self.total_prompt_tokens)

    def request_hit_rate(self) -> float:
        with self._lock:
            if self.lookup_count == 0:
                return 0.0
            return float(self.hit_count) / float(self.lookup_count)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pinned = sum(1 for n in self._nodes if n.ref_count > 0)
            return {
                "eviction_policy": self.eviction_policy,
                "capacity_pages": self.capacity_pages,
                "used_pages": self.used_pages,
                "pinned_pages": pinned,
                "lookup_count": self.lookup_count,
                "hit_count": self.hit_count,
                "request_hit_rate": self.request_hit_rate(),
                "token_hit_rate": self.token_hit_rate(),
                "evicted_pages": self.evicted_pages,
                "provenance_namespaces": len(self._roots),
            }


@dataclass(slots=True)
class _BasinSession:
    req_id: str
    peak_pages: int
    matched_prefix_pages: int
    progress_tokens: int = 0
    priority: float = 0.0


class BasinAdmissionController:
    """Basin anti-metastability KV admission controller with peak-context budgeting.

    Reserves a protected prefix-cache basin (``prefix_reserve_ratio`` of total KV pages)
    and admits concurrent active sessions only while their cumulative peak-context KV
    demand fits inside the active budget, gracefully deferring or suspending bursts so
    warm prefix caches never suffer metastable collapse.
    """

    def __init__(
        self,
        total_kv_pages: int = 4096,
        prefix_reserve_ratio: float = 0.35,
        max_active_sessions: int = 64,
        chunk_size: int = 16,
    ) -> None:
        if int(total_kv_pages) <= 0:
            raise ValueError(f"total_kv_pages must be positive, got {total_kv_pages}")
        if not (0.0 <= float(prefix_reserve_ratio) < 1.0):
            raise ValueError(f"prefix_reserve_ratio must be in [0, 1), got {prefix_reserve_ratio}")
        if int(max_active_sessions) <= 0:
            raise ValueError(f"max_active_sessions must be positive, got {max_active_sessions}")

        self.total_kv_pages = int(total_kv_pages)
        self.prefix_reserve_ratio = float(prefix_reserve_ratio)
        self.prefix_reserve_pages = int(math.floor(self.total_kv_pages * self.prefix_reserve_ratio))
        self.active_budget_pages = max(1, self.total_kv_pages - self.prefix_reserve_pages)
        self.max_active_sessions = int(max_active_sessions)
        self.chunk_size = max(1, int(chunk_size))

        self._lock = threading.RLock()
        self._active: dict[str, _BasinSession] = {}
        self.active_reserved_pages = 0
        self.admitted_count = 0
        self.deferred_count = 0
        self.suspended_count = 0
        self.completed_count = 0

    def estimate_peak_pages(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        matched_prefix_tokens: int = 0,
    ) -> int:
        uncached = max(0, int(prompt_tokens) - int(matched_prefix_tokens))
        total_new = uncached + max(0, int(max_new_tokens))
        return max(1, int(math.ceil(total_new / float(self.chunk_size))))

    def can_admit(self, peak_pages: int) -> bool:
        with self._lock:
            if not self._active:
                return True
            if len(self._active) >= self.max_active_sessions:
                return False
            return (self.active_reserved_pages + int(peak_pages)) <= self.active_budget_pages

    def try_admit(
        self,
        req_id: str,
        prompt_tokens: int,
        max_new_tokens: int,
        *,
        matched_prefix_tokens: int = 0,
        priority: float = 0.0,
    ) -> bool:
        peak = self.estimate_peak_pages(prompt_tokens, max_new_tokens, matched_prefix_tokens)
        matched_pages = int(matched_prefix_tokens) // self.chunk_size
        with self._lock:
            if not self.can_admit(peak):
                self.deferred_count += 1
                return False
            self._active[str(req_id)] = _BasinSession(
                req_id=str(req_id),
                peak_pages=peak,
                matched_prefix_pages=matched_pages,
                progress_tokens=0,
                priority=float(priority),
            )
            self.active_reserved_pages += peak
            self.admitted_count += 1
            return True

    def on_step(self, req_id: str, generated_tokens: int) -> None:
        with self._lock:
            sess = self._active.get(str(req_id))
            if sess is not None:
                sess.progress_tokens = int(generated_tokens)

    def maybe_suspend_for_pressure(self, extra_pages_needed: int) -> list[str]:
        """Suspend lowest-progress active sessions if active demand threatens the prefix reserve."""
        need = int(extra_pages_needed)
        if need <= 0:
            return []
        suspended: list[str] = []
        with self._lock:
            while (
                len(self._active) > 1
                and (self.active_reserved_pages + need) > self.active_budget_pages
            ):
                victim = min(
                    self._active.values(),
                    key=lambda s: (s.progress_tokens, s.priority, -s.peak_pages),
                )
                del self._active[victim.req_id]
                self.active_reserved_pages = max(0, self.active_reserved_pages - victim.peak_pages)
                self.suspended_count += 1
                suspended.append(victim.req_id)
        return suspended

    def release(self, req_id: str) -> None:
        with self._lock:
            sess = self._active.pop(str(req_id), None)
            if sess is not None:
                self.active_reserved_pages = max(0, self.active_reserved_pages - sess.peak_pages)
                self.completed_count += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_kv_pages": self.total_kv_pages,
                "prefix_reserve_pages": self.prefix_reserve_pages,
                "active_budget_pages": self.active_budget_pages,
                "active_sessions": len(self._active),
                "active_reserved_pages": self.active_reserved_pages,
                "max_active_sessions": self.max_active_sessions,
                "admitted_count": self.admitted_count,
                "deferred_count": self.deferred_count,
                "suspended_count": self.suspended_count,
                "completed_count": self.completed_count,
            }


def _forward_step(model: Any, input_ids: torch.Tensor, kv_cache: Any) -> Any:
    target = model.forward if hasattr(model, "forward") else model
    param_names, has_var_kw = _get_callable_signature_info(target)

    kwargs: dict[str, Any] = {}
    if has_var_kw or "use_cache" in param_names:
        kwargs["use_cache"] = True
    if kv_cache is not None:
        cache_key = _resolve_cache_kwarg(param_names, model)
        if has_var_kw or cache_key in param_names:
            kwargs[cache_key] = kv_cache
        elif "past_key_values" in param_names:
            kwargs["past_key_values"] = kv_cache
        elif "cache" in param_names:
            kwargs["cache"] = kv_cache

    return (
        model(input_ids=input_ids, **kwargs)
        if (has_var_kw or "input_ids" in param_names)
        else model(input_ids, **kwargs)
    )


def _format_chat_fallback(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        parts.append(f"{role}: {content}")
    parts.append("assistant:")
    return "\n".join(parts)


def _extract_logits_1d(out: Any) -> torch.Tensor:
    logits = out.logits if hasattr(out, "logits") else out
    if logits.ndim == 3:
        return logits[0, -1, :]
    if logits.ndim == 2:
        return logits[-1, :]
    return logits


def _backend_reset(backend: Any) -> None:
    if hasattr(backend, "reset") and callable(backend.reset):
        backend.reset()
    elif hasattr(backend, "reset_cache") and callable(backend.reset_cache):
        backend.reset_cache()


def _backend_decode_one(backend: Any, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
    if hasattr(backend, "decode_one") and callable(backend.decode_one):
        return _extract_logits_1d(backend.decode_one(token_ids, pos))
    if hasattr(backend, "decode_step_m1") and callable(backend.decode_step_m1):
        return _extract_logits_1d(backend.decode_step_m1(token_ids, pos))
    if hasattr(backend, "decode_step") and callable(backend.decode_step):
        return _extract_logits_1d(backend.decode_step(int(token_ids.reshape(-1)[0].item())))
    raise TypeError(f"backend {type(backend)!r} does not expose decode_one/decode_step_m1/decode_step")


def _backend_kv_ratio(backend: Any) -> float:
    if hasattr(backend, "memory_stats") and callable(backend.memory_stats):
        try:
            st = backend.memory_stats()
            if isinstance(st, dict):
                return float(st.get("compression_ratio", 1.0))
        except Exception:
            pass
    return 1.0


def create_step_backend(
    model: Any,
    *,
    backend: EngineStepBackend | str | None = None,
    tokenizer: Any = None,
    max_seq_len: int = 4096,
    kv_backend: str = "isoquant",
    e8_rate: str = "3.375",
) -> Any | None:
    """Resolve an EngineStepBackend (FastDecodeRunner / HybridFastDecodeRunner / CpuFastDecodeRunner)."""
    if backend is None:
        if isinstance(model, EngineStepBackend):
            return model
        return None
    if isinstance(backend, EngineStepBackend) or (
        not isinstance(backend, str) and hasattr(backend, "prefill")
    ):
        return backend

    mode = str(backend).strip().lower()
    if mode == "fast":
        from .fast_decode import FastDecodeRunner

        return FastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            kv_mode="e8" if kv_backend == "e8" else "r4",
            e8_rate=e8_rate,
        )
    if mode == "hybrid":
        from .hybrid_decode import HybridFastDecodeRunner

        return HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            kv_mode="e8" if kv_backend == "e8" else "r4",
            e8_rate=e8_rate,
        )
    if mode == "cpu":
        from .cpu_runner import CpuFastDecodeRunner

        return CpuFastDecodeRunner(model, max_seq_len=max_seq_len)
    if mode in ("hf", "eager", "auto"):
        return None
    raise ValueError(f"unsupported backend {backend!r}; expected None, 'fast', 'hybrid', 'cpu', or EngineStepBackend")


_STREAM_SENTINEL = object()


class ScheduledRequest:
    """Thread-safe streaming handle returned by ContinuousBatchScheduler.submit()."""

    def __init__(self, req_id: str) -> None:
        self.req_id = req_id
        self._queue: queue.Queue[Any] = queue.Queue()
        self._cancelled = threading.Event()
        self._error: BaseException | None = None

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _put(self, chunk: StreamChunk) -> None:
        self._queue.put(chunk)

    def _finish(self, error: BaseException | None = None) -> None:
        self._error = error
        self._queue.put(_STREAM_SENTINEL)

    def __iter__(self) -> Iterator[StreamChunk]:
        while True:
            item = self._queue.get()
            if item is _STREAM_SENTINEL:
                if self._error is not None:
                    raise self._error
                return
            yield item

    def collect(self) -> dict[str, Any]:
        parts: list[str] = []
        last: StreamChunk | None = None
        for chunk in self:
            if chunk.text:
                parts.append(chunk.text)
            last = chunk
        assert last is not None
        return {
            "text": "".join(parts),
            "finish_reason": last.finish_reason or "stop",
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": last.completion_tokens,
            "total_tokens": last.prompt_tokens + last.completion_tokens,
            "tok_per_sec": last.tok_per_sec,
            "kv_compression_ratio": last.kv_compression_ratio,
        }


@dataclass
class _ActiveSlot:
    req_id: str
    handle: ScheduledRequest
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    stop_seqs: list[str]
    provenance: KVProvenance
    session_id: str
    detok: _IncrementalDetokenizer
    eos_id: Any
    holdback: int
    matched_prefix_tokens: int = 0
    pinned_leaf: _RadixNode | None = None
    kv_cache: Any = None
    past_kv: Any = None
    cur_ids: torch.Tensor | None = None
    generated_ids: list[int] = field(default_factory=list)
    pending_text: str = ""
    stopped_by_seq: bool = False
    finish_reason: str = "length"
    prefilled: bool = False
    last_token_id: int = 0
    pos: int = 0
    t0: float = 0.0
    kv_ratio: float = 1.0


class ContinuousBatchScheduler:
    """Production B=1..64 continuous-batching scheduler with RR-Evict, Basin, and KV Provenance.

    Replaces single-request global locking with continuous slot-level admission,
    iteration-level batching (up to ``max_batch_size=64``), 64-bit provenance-isolated
    prefix caching, and Basin peak-context anti-metastability control.
    """

    def __init__(
        self,
        *,
        model: Any = None,
        tokenizer: Any = None,
        backend: Any | None = None,
        make_kv_cache: Callable[[], Any] | None = None,
        batch_step_fn: Callable[[list[_ActiveSlot], torch.Tensor], torch.Tensor] | None = None,
        max_batch_size: int = 64,
        prefix_cache: RadixPrefixCache | None = None,
        basin: BasinAdmissionController | None = None,
        auto_start: bool = True,
    ) -> None:
        if int(max_batch_size) <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")

        self.model = model
        self.tokenizer = tokenizer
        self.backend = backend
        self._make_kv_cache = make_kv_cache
        self._batch_step_fn = batch_step_fn
        self.max_batch_size = int(max_batch_size)

        self.prefix_cache = prefix_cache or RadixPrefixCache(
            capacity_pages=4096, chunk_size=16, eviction_policy="rr_evict"
        )
        self.basin = basin or BasinAdmissionController(
            total_kv_pages=self.prefix_cache.capacity_pages,
            prefix_reserve_ratio=0.35,
            max_active_sessions=self.max_batch_size,
            chunk_size=self.prefix_cache.chunk_size,
        )

        self._lock = threading.Lock()
        self._wakeup = threading.Condition(self._lock)
        self._waiting: deque[_ActiveSlot] = deque()
        self._active: list[_ActiveSlot] = []
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._auto_start = bool(auto_start)

        self.total_steps = 0
        self.peak_batch_size = 0
        self.completed_requests = 0

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._run_loop, name="loom_batch_scheduler", daemon=True
            )
            self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._wakeup:
            self._wakeup.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)
        self._worker = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._wakeup:
                while not self._waiting and not self._active and not self._stop_event.is_set():
                    self._wakeup.wait(timeout=0.05)
            if self._stop_event.is_set():
                break
            self.step()

    def submit(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_seqs: Sequence[str] = (),
        provenance: KVProvenance | None = None,
        session_id: str | None = None,
        req_id: str | None = None,
    ) -> ScheduledRequest:
        rid = req_id or f"req-{uuid.uuid4().hex[:16]}"
        sid = session_id or rid
        prov = provenance or KVProvenance(model_id="default")
        handle = ScheduledRequest(rid)
        prompt_list = [int(t) for t in prompt_ids]
        stops = [str(s) for s in stop_seqs if s]

        if int(max_tokens) <= 0:
            handle._put(
                StreamChunk(
                    text="",
                    finish_reason="length",
                    prompt_tokens=len(prompt_list),
                    completion_tokens=0,
                    tok_per_sec=0.0,
                    kv_compression_ratio=0.0,
                )
            )
            handle._finish()
            return handle

        detok = _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        holdback = max((len(s) - 1 for s in stops), default=0)

        slot = _ActiveSlot(
            req_id=rid,
            handle=handle,
            prompt_ids=prompt_list,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            stop_seqs=stops,
            provenance=prov,
            session_id=sid,
            detok=detok,
            eos_id=eos_id,
            holdback=holdback,
        )

        with self._wakeup:
            self._waiting.append(slot)
            if self._auto_start and (self._worker is None or not self._worker.is_alive()):
                self._stop_event.clear()
                self._worker = threading.Thread(
                    target=self._run_loop, name="loom_batch_scheduler", daemon=True
                )
                self._worker.start()
            self._wakeup.notify_all()
        return handle

    def _emit_token(self, slot: _ActiveSlot, next_id: int) -> bool:
        """Process one sampled token for slot. Returns True if slot is now finished."""
        if _is_eos(next_id, slot.eos_id):
            slot.finish_reason = "stop"
            return True

        slot.generated_ids.append(next_id)
        slot.last_token_id = next_id
        piece = slot.detok.step(next_id)
        if piece:
            slot.pending_text += piece

        if slot.stop_seqs:
            hits = [slot.pending_text.find(s) for s in slot.stop_seqs if s in slot.pending_text]
            if hits:
                clipped = slot.pending_text[: min(hits)]
                if clipped:
                    slot.handle._put(StreamChunk(text=clipped))
                slot.pending_text = ""
                slot.finish_reason = "stop"
                slot.stopped_by_seq = True
                return True
            if len(slot.pending_text) > slot.holdback:
                emit_len = len(slot.pending_text) - slot.holdback
                slot.handle._put(StreamChunk(text=slot.pending_text[:emit_len]))
                slot.pending_text = slot.pending_text[emit_len:]
        elif slot.pending_text:
            slot.handle._put(StreamChunk(text=slot.pending_text))
            slot.pending_text = ""

        if len(slot.generated_ids) >= slot.max_tokens:
            slot.finish_reason = "length"
            return True
        return False

    def _finalize_slot(self, slot: _ActiveSlot, error: BaseException | None = None) -> None:
        final_error = error
        try:
            if final_error is None:
                if not slot.stopped_by_seq:
                    flushed = slot.detok.flush()
                    if flushed:
                        slot.pending_text += flushed
                    if slot.stop_seqs and slot.pending_text:
                        hits = [
                            slot.pending_text.find(s)
                            for s in slot.stop_seqs
                            if s in slot.pending_text
                        ]
                        if hits:
                            slot.pending_text = slot.pending_text[: min(hits)]
                            slot.finish_reason = "stop"
                    if slot.pending_text:
                        slot.handle._put(StreamChunk(text=slot.pending_text))

                elapsed = max(1e-9, time.perf_counter() - slot.t0)
                n_comp = len(slot.generated_ids)
                if slot.kv_cache is not None and hasattr(slot.kv_cache, "memory_stats"):
                    try:
                        slot.kv_ratio = float(
                            slot.kv_cache.memory_stats().get("compression_ratio", 1.0)
                        )
                    except Exception:
                        pass
                slot.handle._put(
                    StreamChunk(
                        text="",
                        finish_reason=slot.finish_reason,
                        prompt_tokens=len(slot.prompt_ids),
                        completion_tokens=n_comp,
                        tok_per_sec=n_comp / elapsed,
                        kv_compression_ratio=slot.kv_ratio,
                    )
                )

            if slot.pinned_leaf is not None:
                self.prefix_cache.unpin_chain(slot.pinned_leaf)
                slot.pinned_leaf = None

            if final_error is None:
                full_seq = slot.prompt_ids + slot.generated_ids
                self.prefix_cache.insert_prefix(
                    full_seq, slot.provenance, session_id=slot.session_id, pin=False
                )
        except BaseException as exc:
            if final_error is None:
                final_error = exc
        finally:
            if slot.pinned_leaf is not None:
                try:
                    self.prefix_cache.unpin_chain(slot.pinned_leaf)
                except Exception:
                    pass
                slot.pinned_leaf = None
            self.basin.release(slot.req_id)
            self.completed_requests += 1
            slot.handle._finish(error=final_error)

    def _admit_from_waiting(self) -> None:
        # Single-stream EngineStepBackend without batch_step_fn runs 1 active slot at a time;
        # batched backends and HF models admit up to max_batch_size (B=64) concurrently.
        single_stream_backend = (
            self.backend is not None
            and self._batch_step_fn is None
            and not hasattr(self.backend, "decode_batch")
        )
        effective_max_batch = 1 if single_stream_backend else self.max_batch_size

        with self._lock:
            n_try = len(self._waiting)
            deferred_back: list[_ActiveSlot] = []
            for _ in range(n_try):
                if len(self._active) >= effective_max_batch:
                    break
                cand = self._waiting.popleft()
                if cand.handle.is_cancelled:
                    cand.handle._finish()
                    continue

                match = self.prefix_cache.match_prefix(
                    cand.prompt_ids, cand.provenance, pin=False, record_stats=False
                )
                admitted = self.basin.try_admit(
                    cand.req_id,
                    prompt_tokens=len(cand.prompt_ids),
                    max_new_tokens=cand.max_tokens,
                    matched_prefix_tokens=match.matched_tokens,
                )
                if admitted:
                    pinned = self.prefix_cache.match_prefix(
                        cand.prompt_ids, cand.provenance, pin=True, record_stats=True
                    )
                    cand.matched_prefix_tokens = pinned.matched_tokens
                    cand.pinned_leaf = pinned.leaf
                    cand.t0 = time.perf_counter()
                    self._active.append(cand)
                else:
                    deferred_back.append(cand)

            for cand in reversed(deferred_back):
                self._waiting.appendleft(cand)

    def _prefill_slot(self, slot: _ActiveSlot) -> bool:
        """Prefill one newly admitted slot and sample its first token. Returns True if finished."""
        device = _infer_model_device(self.model) if self.model is not None else torch.device("cpu")
        input_ids = torch.tensor([slot.prompt_ids], dtype=torch.long, device=device)

        if self.backend is not None:
            _backend_reset(self.backend)
            with torch.no_grad():
                logits = _extract_logits_1d(self.backend.prefill(input_ids))
            slot.pos = len(slot.prompt_ids)
            slot.kv_ratio = _backend_kv_ratio(self.backend)
            slot.prefilled = True
            next_id = _sample_next_token(logits, slot.temperature, slot.top_p)
            return self._emit_token(slot, next_id)

        if self._batch_step_fn is not None:
            with torch.no_grad():
                logits_b = self._batch_step_fn([slot], input_ids)
            logits = _extract_logits_1d(logits_b)
            slot.pos = len(slot.prompt_ids)
            slot.prefilled = True
            next_id = _sample_next_token(logits, slot.temperature, slot.top_p)
            return self._emit_token(slot, next_id)

        kv_cache = self._make_kv_cache() if self._make_kv_cache is not None else None
        slot.kv_cache = kv_cache
        slot.cur_ids = input_ids
        with torch.no_grad():
            out = _forward_step(self.model, input_ids, kv_cache)
        if not hasattr(out, "logits"):
            raise RuntimeError("model forward did not return logits")
        slot.past_kv = kv_cache if kv_cache is not None else _extract_past_kv(out)
        slot.pos = len(slot.prompt_ids)
        slot.prefilled = True
        next_id = _sample_next_token(out.logits[0, -1, :], slot.temperature, slot.top_p)
        return self._emit_token(slot, next_id)

    def _decode_batch(self, slots: list[_ActiveSlot]) -> list[tuple[_ActiveSlot, bool]]:
        """Advance all prefilled active slots by 1 decode token (B=1..64)."""
        if not slots:
            return []

        device = _infer_model_device(self.model) if self.model is not None else torch.device("cpu")

        if self._batch_step_fn is not None:
            tok_batch = torch.tensor(
                [[s.last_token_id] for s in slots], dtype=torch.long, device=device
            )
            with torch.no_grad():
                logits_b = self._batch_step_fn(slots, tok_batch)
            results: list[tuple[_ActiveSlot, bool]] = []
            for idx, slot in enumerate(slots):
                row_logits = logits_b[idx, -1, :] if logits_b.ndim == 3 else logits_b[idx]
                next_id = _sample_next_token(row_logits, slot.temperature, slot.top_p)
                slot.pos += 1
                done = self._emit_token(slot, next_id)
                self.basin.on_step(slot.req_id, len(slot.generated_ids))
                results.append((slot, done))
            return results

        if self.backend is not None and hasattr(self.backend, "decode_batch"):
            tok_batch = torch.tensor(
                [[s.last_token_id] for s in slots], dtype=torch.long, device=device
            )
            positions = [s.pos for s in slots]
            with torch.no_grad():
                logits_b = self.backend.decode_batch(tok_batch, positions)
            results = []
            for idx, slot in enumerate(slots):
                row_logits = logits_b[idx, -1, :] if logits_b.ndim == 3 else logits_b[idx]
                next_id = _sample_next_token(row_logits, slot.temperature, slot.top_p)
                slot.pos += 1
                done = self._emit_token(slot, next_id)
                self.basin.on_step(slot.req_id, len(slot.generated_ids))
                results.append((slot, done))
            return results

        results = []
        for slot in slots:
            next_tok = torch.tensor([[slot.last_token_id]], dtype=torch.long, device=device)
            if self.backend is not None:
                with torch.no_grad():
                    logits = _backend_decode_one(self.backend, next_tok, slot.pos)
                slot.pos += 1
                next_id = _sample_next_token(logits, slot.temperature, slot.top_p)
            else:
                with torch.no_grad():
                    if slot.past_kv is not None:
                        out = _forward_step(self.model, next_tok, slot.past_kv)
                        if slot.kv_cache is None:
                            slot.past_kv = _extract_past_kv(out)
                    else:
                        assert slot.cur_ids is not None
                        slot.cur_ids = torch.cat([slot.cur_ids, next_tok], dim=1)
                        out = _forward_step(self.model, slot.cur_ids, None)
                slot.pos += 1
                next_id = _sample_next_token(out.logits[0, -1, :], slot.temperature, slot.top_p)
            done = self._emit_token(slot, next_id)
            self.basin.on_step(slot.req_id, len(slot.generated_ids))
            results.append((slot, done))
        return results

    def step(self) -> int:
        """Execute one continuous-batching iteration across up to B=64 active requests."""
        self._admit_from_waiting()
        with self._lock:
            active_snapshot = list(self._active)
        if not active_snapshot:
            return 0

        self.total_steps += 1
        self.peak_batch_size = max(self.peak_batch_size, len(active_snapshot))

        finished: list[tuple[_ActiveSlot, BaseException | None]] = []
        to_decode: list[_ActiveSlot] = []

        for slot in active_snapshot:
            if slot.handle.is_cancelled:
                finished.append((slot, None))
                continue
            if not slot.prefilled:
                try:
                    done = self._prefill_slot(slot)
                    if done:
                        finished.append((slot, None))
                except BaseException as exc:
                    finished.append((slot, exc))
            else:
                to_decode.append(slot)

        if to_decode:
            try:
                stepped = self._decode_batch(to_decode)
                for slot, done in stepped:
                    if done:
                        finished.append((slot, None))
            except BaseException as exc:
                for slot in to_decode:
                    finished.append((slot, exc))

        if finished:
            finished_ids = {s.req_id for s, _ in finished}
            with self._lock:
                self._active = [s for s in self._active if s.req_id not in finished_ids]
            for slot, err in finished:
                self._finalize_slot(slot, error=err)

        return len(active_snapshot)

    def run_until_idle(self, max_steps: int = 100_000) -> int:
        steps = 0
        while steps < max_steps:
            with self._lock:
                has_work = bool(self._waiting or self._active)
            if not has_work:
                break
            self.step()
            steps += 1
        return steps

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active_n = len(self._active)
            waiting_n = len(self._waiting)
        return {
            "active_requests": active_n,
            "waiting_requests": waiting_n,
            "completed_requests": self.completed_requests,
            "max_batch_size": self.max_batch_size,
            "peak_batch_size": self.peak_batch_size,
            "total_steps": self.total_steps,
            "prefix_cache": self.prefix_cache.stats(),
            "basin": self.basin.stats(),
        }


class LoomEngine:
    """Production local inference engine with B=64 continuous batching, RR-Evict, Basin, and KV Provenance."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        model_name: str,
        use_isoquant_kv: bool = True,
        max_seq_len: int = 4096,
        kv_backend: str = "isoquant",
        e8_rate: str = "3.375",
        speculative: str | None = None,
        *,
        backend: EngineStepBackend | str | None = None,
        max_batch_size: int = 64,
        prefix_cache_pages: int = 4096,
        chunk_size: int = 16,
        prefix_reserve_ratio: float = 0.35,
        quant_bits: int = 4,
        kv_bits: int = 3,
        enable_continuous_batching: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.use_isoquant_kv = use_isoquant_kv
        self.max_seq_len = max_seq_len
        self.kv_backend = kv_backend
        self.e8_rate = e8_rate
        self.speculative = speculative
        self.quant_bits = int(quant_bits)
        self.kv_bits = int(kv_bits)
        self.enable_continuous_batching = bool(enable_continuous_batching)

        self._zero_copy_e8 = bool(
            use_isoquant_kv and kv_backend == "e8" and enable_fast_e8_attention(model)
        )
        self._spec_lock = threading.Lock()
        self._created = int(time.time())

        self.step_backend = create_step_backend(
            model,
            backend=backend,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            kv_backend=kv_backend,
            e8_rate=e8_rate,
        )
        self.prefix_cache = RadixPrefixCache(
            capacity_pages=prefix_cache_pages,
            chunk_size=chunk_size,
            eviction_policy="rr_evict",
        )
        self.basin = BasinAdmissionController(
            total_kv_pages=prefix_cache_pages,
            prefix_reserve_ratio=prefix_reserve_ratio,
            max_active_sessions=max_batch_size,
            chunk_size=chunk_size,
        )
        self.scheduler = ContinuousBatchScheduler(
            model=model,
            tokenizer=tokenizer,
            backend=self.step_backend,
            make_kv_cache=self._make_kv_cache,
            max_batch_size=max_batch_size,
            prefix_cache=self.prefix_cache,
            basin=self.basin,
            auto_start=True,
        )

    def _make_kv_cache(self) -> IsoQuantHFCache | None:
        if not self.use_isoquant_kv:
            return None
        return IsoQuantHFCache(
            max_seq_len=self.max_seq_len,
            backend=self.kv_backend,
            e8_rate=self.e8_rate,
            zero_copy_decode=self._zero_copy_e8,
        )

    def _make_provenance(self, tenant_id: str = "", adapter_id: str = "") -> KVProvenance:
        return KVProvenance(
            model_id=self.model_name,
            quant_bits=self.quant_bits,
            adapter_id=str(adapter_id),
            tenant_salt=str(tenant_id),
            kv_bits=self.kv_bits,
        )

    def format_chat(self, messages: list[dict[str, Any]]) -> str:
        apply_fn = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
                if isinstance(rendered, str):
                    return rendered
            except (ValueError, NotImplementedError, AttributeError, TypeError):
                pass
        return _format_chat_fallback(messages)

    def _stream_via_generate_fallback(
        self,
        input_ids: torch.Tensor,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_seqs: list[str],
    ) -> Iterator[StreamChunk]:
        prompt_tokens = int(input_ids.shape[1])
        kv_cache = self._make_kv_cache()
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "use_cache": True}
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            if 0.0 < top_p < 1.0:
                gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False
        if kv_cache is not None:
            gen_kwargs[_cache_kwarg_name(self.model.generate, self.model)] = kv_cache

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(input_ids, **gen_kwargs)
        elapsed = max(1e-9, time.perf_counter() - t0)

        new_ids = out_ids[0, prompt_tokens:].tolist()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        finish_reason = "length"
        if new_ids and _is_eos(int(new_ids[-1]), eos_id):
            new_ids = new_ids[:-1]
            finish_reason = "stop"
        elif len(new_ids) < max_tokens:
            finish_reason = "stop"

        detok = _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
        pending = ""
        holdback = max((len(s) - 1 for s in stop_seqs), default=0)
        stopped_by_seq = False
        kept_ids: list[int] = []
        for tid in new_ids:
            kept_ids.append(int(tid))
            piece = detok.step(int(tid))
            if piece:
                pending += piece
            if stop_seqs:
                hit = [pending.find(s) for s in stop_seqs if s in pending]
                if hit:
                    clipped = pending[: min(hit)]
                    if clipped:
                        yield StreamChunk(text=clipped)
                    pending = ""
                    finish_reason = "stop"
                    stopped_by_seq = True
                    break
                if len(pending) > holdback:
                    emit_len = len(pending) - holdback
                    yield StreamChunk(text=pending[:emit_len])
                    pending = pending[emit_len:]
            elif pending:
                yield StreamChunk(text=pending)
                pending = ""

        if not stopped_by_seq:
            flushed = detok.flush()
            if flushed:
                pending += flushed
            if stop_seqs and pending:
                hit = [pending.find(s) for s in stop_seqs if s in pending]
                if hit:
                    pending = pending[: min(hit)]
                    finish_reason = "stop"
            if pending:
                yield StreamChunk(text=pending)

        n_comp = len(kept_ids)
        kv_ratio = kv_cache.memory_stats()["compression_ratio"] if kv_cache is not None else 1.0
        yield StreamChunk(
            text="",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_comp,
            tok_per_sec=n_comp / elapsed,
            kv_compression_ratio=kv_ratio,
        )

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> Iterator[StreamChunk]:
        if isinstance(stop, str):
            stop_seqs = [stop] if stop else []
        elif stop:
            stop_seqs = [s for s in stop if s]
        else:
            stop_seqs = []

        device = _infer_model_device(self.model) if self.model is not None else torch.device("cpu")
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        prompt_tokens = int(input_ids.shape[1])

        if max_tokens <= 0:
            yield StreamChunk(
                text="",
                finish_reason="length",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                tok_per_sec=0.0,
                kv_compression_ratio=0.0,
            )
            return

        if self.speculative is not None and callable(self.model):
            from .speculative import SpeculativeConfig, SpeculativeDecoder

            decoder = getattr(self, "_spec_decoder", None)
            if decoder is None or decoder.config.mode != self.speculative:
                decoder = SpeculativeDecoder.from_engine(
                    self, config=SpeculativeConfig(mode=self.speculative)
                )
                self._spec_decoder = decoder
            with self._spec_lock:
                for chunk in decoder.stream_generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    yield StreamChunk(
                        text=chunk.text,
                        finish_reason=chunk.finish_reason,
                        prompt_tokens=chunk.prompt_tokens,
                        completion_tokens=chunk.completion_tokens,
                        tok_per_sec=chunk.tok_per_sec,
                        kv_compression_ratio=chunk.kv_compression_ratio,
                    )
            return

        if self.step_backend is None and not callable(self.model):
            yield from self._stream_via_generate_fallback(
                input_ids, max_tokens, temperature, top_p, stop_seqs
            )
            return

        if self.enable_continuous_batching:
            prompt_list = [int(t) for t in input_ids[0].detach().cpu().tolist()]
            prov = self._make_provenance(tenant_id=tenant_id, adapter_id=adapter_id)
            req = self.scheduler.submit(
                prompt_list,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_seqs=stop_seqs,
                provenance=prov,
                session_id=session_id,
            )
            try:
                yield from req
                return
            except RuntimeError as exc:
                if "did not return logits" not in str(exc):
                    raise
                yield from self._stream_via_generate_fallback(
                    input_ids, max_tokens, temperature, top_p, stop_seqs
                )
                return

        # Direct non-batched fallback when enable_continuous_batching=False.
        kv_cache = self._make_kv_cache()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        holdback = max((len(s) - 1 for s in stop_seqs), default=0)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = _forward_step(self.model, input_ids, kv_cache)

        if not hasattr(out, "logits"):
            yield from self._stream_via_generate_fallback(
                input_ids, max_tokens, temperature, top_p, stop_seqs
            )
            return

        past_kv = kv_cache if kv_cache is not None else _extract_past_kv(out)
        generated_ids: list[int] = []
        detok = _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
        pending_text = ""
        stopped_by_seq = False
        finish_reason = "length"
        cur_ids = input_ids

        for step_idx in range(max_tokens):
            next_id = _sample_next_token(out.logits[0, -1, :], temperature, top_p)
            if _is_eos(next_id, eos_id):
                finish_reason = "stop"
                break

            generated_ids.append(next_id)
            piece = detok.step(next_id)
            if piece:
                pending_text += piece

            if stop_seqs:
                hits = [pending_text.find(s) for s in stop_seqs if s in pending_text]
                if hits:
                    clipped = pending_text[: min(hits)]
                    if clipped:
                        yield StreamChunk(text=clipped)
                    pending_text = ""
                    finish_reason = "stop"
                    stopped_by_seq = True
                    break
                if len(pending_text) > holdback:
                    emit_len = len(pending_text) - holdback
                    yield StreamChunk(text=pending_text[:emit_len])
                    pending_text = pending_text[emit_len:]
            elif pending_text:
                yield StreamChunk(text=pending_text)
                pending_text = ""

            if step_idx + 1 >= max_tokens:
                break

            next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
            with torch.no_grad():
                if past_kv is not None:
                    out = _forward_step(self.model, next_tok, past_kv)
                    if kv_cache is None:
                        past_kv = _extract_past_kv(out)
                else:
                    cur_ids = torch.cat([cur_ids, next_tok], dim=1)
                    out = _forward_step(self.model, cur_ids, None)

        if not stopped_by_seq:
            flushed = detok.flush()
            if flushed:
                pending_text += flushed
            if stop_seqs and pending_text:
                hits = [pending_text.find(s) for s in stop_seqs if s in pending_text]
                if hits:
                    pending_text = pending_text[: min(hits)]
                    finish_reason = "stop"
            if pending_text:
                yield StreamChunk(text=pending_text)

        elapsed = max(1e-9, time.perf_counter() - t0)
        n_comp = len(generated_ids)
        kv_ratio = kv_cache.memory_stats()["compression_ratio"] if kv_cache is not None else 1.0
        yield StreamChunk(
            text="",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_comp,
            tok_per_sec=n_comp / elapsed,
            kv_compression_ratio=kv_ratio,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        parts: list[str] = []
        last: StreamChunk | None = None
        for chunk in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
        ):
            if chunk.text:
                parts.append(chunk.text)
            last = chunk

        assert last is not None
        return {
            "text": "".join(parts),
            "finish_reason": last.finish_reason or "stop",
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": last.completion_tokens,
            "total_tokens": last.prompt_tokens + last.completion_tokens,
            "tok_per_sec": last.tok_per_sec,
            "kv_compression_ratio": last.kv_compression_ratio,
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> Iterator[StreamChunk]:
        prompt = self.format_chat(messages)
        yield from self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        prompt = self.format_chat(messages)
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
        )

    def stats(self) -> dict[str, Any]:
        return self.scheduler.stats()

    def close(self) -> None:
        self.scheduler.stop()


class LoomHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        engine: LoomEngine,
        verbose: bool = False,
    ) -> None:
        self.engine = engine
        self.verbose = verbose
        super().__init__(server_address, handler_cls)

    def server_close(self) -> None:
        try:
            self.engine.close()
        finally:
            super().server_close()


class _LoomRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: LoomHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Tenant-Id")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _start_sse(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, data: str | dict[str, Any]) -> None:
        text = data if isinstance(data, str) else json.dumps(data)
        self.wfile.write(f"data: {text}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_error_json(400, "missing Content-Length header")
            return None
        try:
            n_bytes = int(raw_len)
        except ValueError:
            self._send_error_json(400, "invalid Content-Length header")
            return None
        raw = self.rfile.read(max(0, n_bytes))
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(400, f"invalid JSON body: {exc}")
            return None
        if not isinstance(obj, dict):
            self._send_error_json(400, "JSON body must be an object")
            return None
        return obj

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        engine = self.server.engine
        if path == "/health":
            self._send_json(200, {"status": "ok", "model": engine.model_name, "backend": "loom"})
            return
        if path == "/v1/stats":
            self._send_json(200, engine.stats())
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": engine.model_name,
                            "object": "model",
                            "created": engine._created,
                            "owned_by": "loom",
                        }
                    ],
                },
            )
            return
        self._send_error_json(404, f"unknown route: {path}")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/completions":
            self._handle_completions()
            return
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
            return
        self._send_error_json(404, f"unknown route: {path}")

    def _handle_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, list):
            prompt = "".join(str(p) for p in raw_prompt)
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            self._send_error_json(400, "field 'prompt' must be a string or list of strings")
            return

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        stop = body.get("stop")
        stream = bool(body.get("stream", False))
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        adapter_id = str(body.get("adapter_id") or "")
        session_id = body.get("session_id")

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not stream:
            res = engine.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                session_id=str(session_id) if session_id is not None else None,
            )
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": res["text"],
                            "logprobs": None,
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["total_tokens"],
                    },
                    "loom_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        self._start_sse()
        try:
            for chunk in engine.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                session_id=str(session_id) if session_id is not None else None,
            ):
                if chunk.finish_reason is None:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.text,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                else:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": "",
                                    "logprobs": None,
                                    "finish_reason": chunk.finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": chunk.prompt_tokens,
                                "completion_tokens": chunk.completion_tokens,
                                "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                            },
                            "loom_stats": {
                                "tok_per_sec": round(chunk.tok_per_sec, 3),
                                "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                            },
                        }
                    )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "field 'messages' must be a non-empty list")
            return

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        stop = body.get("stop")
        stream = bool(body.get("stream", False))
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        adapter_id = str(body.get("adapter_id") or "")
        session_id = body.get("session_id")

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not stream:
            res = engine.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                session_id=str(session_id) if session_id is not None else None,
            )
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res["text"]},
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["total_tokens"],
                    },
                    "loom_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        self._start_sse()
        sent_role = False
        try:
            for chunk in engine.stream_chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                session_id=str(session_id) if session_id is not None else None,
            ):
                if chunk.finish_reason is None:
                    delta: dict[str, str] = {"content": chunk.text}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )
                else:
                    if not sent_role:
                        self._write_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                                ],
                            }
                        )
                        sent_role = True
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": chunk.finish_reason}],
                            "usage": {
                                "prompt_tokens": chunk.prompt_tokens,
                                "completion_tokens": chunk.completion_tokens,
                                "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                            },
                            "loom_stats": {
                                "tok_per_sec": round(chunk.tok_per_sec, 3),
                                "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                            },
                        }
                    )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(
    engine: LoomEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
    verbose: bool = False,
) -> LoomHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible endpoints for engine."""
    return LoomHTTPServer((host, port), _LoomRequestHandler, engine=engine, verbose=verbose)


def _resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if dtype.lower() not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}; expected auto, fp32, fp16, or bf16")
    return mapping[dtype.lower()]


def _load_model_and_tokenizer(
    model_id_or_path: str,
    quantize_bits: int | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    dtype: str = "auto",
) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required to load Hugging Face models (install loom-quant[hf])"
        ) from exc

    target_dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = _resolve_dtype(dtype, target_dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, dtype=torch_dtype)
    if checkpoint is not None:
        from ._policy import _set_submodule
        from .linear import TrellisLinear
        from .quantize import load_checkpoint

        qms, extra, _ = load_checkpoint(checkpoint)
        for name, qm in qms.items():
            bias = extra.get(f"{name}.bias")
            _set_submodule(model, name, TrellisLinear(qm, bias=bias))
    elif quantize_bits is not None:
        from .hf import quantize_model
        from .moe import RoleQuantPolicy

        quantize_model(model, policy=RoleQuantPolicy(dense_bits=quantize_bits), mode="mse")
    model.to(target_dev)
    model.eval()
    return model, tokenizer


def serve_model(
    model_id_or_path: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    use_isoquant_kv: bool = True,
    max_seq_len: int = 4096,
    quantize_bits: int | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    dtype: str = "auto",
    verbose: bool = True,
    kv_backend: str = "isoquant",
    e8_rate: str = "3.375",
    max_batch_size: int = 64,
    backend: EngineStepBackend | str | None = None,
) -> None:
    """Load a Hugging Face model (or loom checkpoint) and serve OpenAI-compatible HTTP endpoints."""
    model, tokenizer = _load_model_and_tokenizer(
        model_id_or_path,
        quantize_bits=quantize_bits,
        checkpoint=checkpoint,
        device=device,
        dtype=dtype,
    )
    engine = LoomEngine(
        model=model,
        tokenizer=tokenizer,
        model_name=model_id_or_path,
        use_isoquant_kv=use_isoquant_kv,
        max_seq_len=max_seq_len,
        kv_backend=kv_backend,
        e8_rate=e8_rate,
        backend=backend,
        max_batch_size=max_batch_size,
    )
    server = create_server(engine, host=host, port=port, verbose=verbose)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"serving {model_id_or_path} on http://{bound_host}:{bound_port} "
        f"(kv_cache={use_isoquant_kv}, backend={kv_backend}, max_seq_len={max_seq_len}, "
        f"max_batch_size={max_batch_size})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run_interactive_chat(
    engine: LoomEngine,
    system_prompt: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> None:
    """Run an interactive terminal chat session against a LoomEngine."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    print(
        f"loom chat ({engine.model_name}, isoquant_kv={engine.use_isoquant_kv}). "
        "Type /clear to reset or /exit to quit.",
        flush=True,
    )
    while True:
        try:
            user_text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break
        if user_text in ("/clear", "/reset"):
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("history cleared", flush=True)
            continue

        messages.append({"role": "user", "content": user_text})
        reply_parts: list[str] = []
        last_chunk: StreamChunk | None = None
        for chunk in engine.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            if chunk.text:
                sys.stdout.write(chunk.text)
                sys.stdout.flush()
                reply_parts.append(chunk.text)
            last_chunk = chunk
        sys.stdout.write("\n")
        if last_chunk is not None:
            print(
                f"[{last_chunk.completion_tokens} tok, {last_chunk.tok_per_sec:.1f} tok/s, "
                f"kv {last_chunk.kv_compression_ratio:.2f}x]",
                flush=True,
            )
        messages.append({"role": "assistant", "content": "".join(reply_parts)})
