"""Stdlib OpenAI-compatible HTTP server, B=64 continuous batching, RR-Evict, Basin, and KV Provenance."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import heapq
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
import uuid

import numpy as np
import torch

from . import _bridge
from . import _sampling as _sampling_mod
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
    _collect_eos_ids,
    _is_eos,
    _logits_to_probs,
    _sample_next_token,
)
from .anthropic_api import (
    AnthropicRequestError,
    ThinkingBudgetEnforcer,
    count_anthropic_tokens,
    format_tools_system_prompt,
    handle_anthropic_messages,
    stream_anthropic_messages,
)
from .hf_cache import (
    IsoQuantHFCache,
    enable_fast_e8_attention,
)
from .stream_parser import (
    StreamParser,
    TextDelta,
    ThinkDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    detect_prompt_thinking_state,
)


@dataclass(slots=True)
class StreamChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tok_per_sec: float = 0.0
    kv_compression_ratio: float = 0.0
    stop_sequence: str | None = None
    cached_tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    reasoning_tokens: int = 0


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
    ssm_checkpoint: Any = None
    ssm_checkpoint_bytes: int = 0
    is_frontier_checkpoint: bool = False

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
    frontier_node: _RadixNode | None = None
    frontier_matched_tokens: int = 0
    replay_tokens: int = 0
    ssm_checkpoint: Any = None


class RadixPrefixCache:
    """Chunked radix prefix cache with RR-Evict, FrontierReplay, and 64-bit KV Provenance isolation.

    Supports ``eviction_policy="rr_evict"`` (round-robin tail-chunk eviction across
    idle sessions, eliminating LRU recency-synchronization wipes) as well as
    ``"lru"`` for direct comparison and ablation tests. When ``enable_frontier_replay=True``,
    supports attaching hybrid GDN/SSM state checkpoints on radix frontier nodes and
    computing exact ``replay_tokens`` from the deepest cached checkpoint.
    """

    def __init__(
        self,
        capacity_pages: int = 4096,
        chunk_size: int = 16,
        eviction_policy: str = "rr_evict",
        *,
        enable_frontier_replay: bool = False,
        frontier_checkpoint_stride: int = 4,
        max_ssm_checkpoint_bytes: int = 0,
        max_ssm_checkpoints: int = 0,
    ) -> None:
        if int(capacity_pages) <= 0:
            raise ValueError(f"capacity_pages must be positive, got {capacity_pages}")
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        policy = str(eviction_policy).strip().lower()
        if policy not in ("rr_evict", "lru"):
            raise ValueError(f"unsupported eviction_policy {eviction_policy!r}; expected 'rr_evict' or 'lru'")
        if int(frontier_checkpoint_stride) <= 0:
            raise ValueError(
                f"frontier_checkpoint_stride must be positive, got {frontier_checkpoint_stride}"
            )
        if int(max_ssm_checkpoint_bytes) < 0:
            raise ValueError(
                f"max_ssm_checkpoint_bytes must be >= 0, got {max_ssm_checkpoint_bytes}"
            )
        if int(max_ssm_checkpoints) < 0:
            raise ValueError(
                f"max_ssm_checkpoints must be >= 0, got {max_ssm_checkpoints}"
            )

        self.capacity_pages = int(capacity_pages)
        self.chunk_size = int(chunk_size)
        self.eviction_policy = policy
        self.enable_frontier_replay = bool(enable_frontier_replay)
        self.frontier_checkpoint_stride = int(frontier_checkpoint_stride)
        self.max_ssm_checkpoint_bytes = int(max_ssm_checkpoint_bytes)
        self.max_ssm_checkpoints = int(max_ssm_checkpoints)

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
        self._ssm_checkpoint_bytes = 0
        self._ssm_checkpoint_count = 0
        self.frontier_hits = 0
        self.frontier_replay_tokens = 0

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

    def _clear_node_ssm_checkpoint(self, node: _RadixNode) -> int:
        freed = 0
        if node.ssm_checkpoint is not None:
            freed = max(0, int(node.ssm_checkpoint_bytes))
            self._ssm_checkpoint_bytes = max(0, self._ssm_checkpoint_bytes - freed)
            self._ssm_checkpoint_count = max(0, self._ssm_checkpoint_count - 1)
            node.ssm_checkpoint = None
            node.ssm_checkpoint_bytes = 0
            node.is_frontier_checkpoint = False
        return freed

    def _remove_leaf_node(self, node: _RadixNode) -> None:
        self._clear_node_ssm_checkpoint(node)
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

    def attach_ssm_checkpoint(
        self,
        node: _RadixNode,
        checkpoint: Any,
        nbytes: int = 0,
        *,
        is_frontier: bool = True,
    ) -> None:
        """Attach an SSM/GDN state checkpoint to a radix node for FrontierReplay."""
        nb = max(0, int(nbytes))
        with self._lock:
            self._clear_node_ssm_checkpoint(node)
            if (
                self.max_ssm_checkpoint_bytes > 0
                and self._ssm_checkpoint_bytes + nb > self.max_ssm_checkpoint_bytes
            ):
                target = max(0, self.max_ssm_checkpoint_bytes - nb)
                self.evict_ssm_checkpoints(target)
            if (
                self.max_ssm_checkpoints > 0
                and self._ssm_checkpoint_count >= self.max_ssm_checkpoints
            ):
                self.evict_ssm_checkpoints_to_count(self.max_ssm_checkpoints - 1)
            self._clock += 1
            node.last_access = self._clock
            node.ssm_checkpoint = checkpoint
            node.ssm_checkpoint_bytes = nb
            node.is_frontier_checkpoint = bool(is_frontier)
            self._ssm_checkpoint_bytes += nb
            self._ssm_checkpoint_count += 1

    def evict_ssm_checkpoints_to_count(self, max_count: int) -> int:
        """Evict oldest unpinned SSM checkpoints until count <= max_count."""
        target = max(0, int(max_count))
        evicted = 0
        with self._lock:
            if self._ssm_checkpoint_count <= target:
                return 0
            candidates = [
                n for n in self._nodes
                if n.ssm_checkpoint is not None and n.ref_count == 0
            ]
            candidates.sort(
                key=lambda n: (1 if n.is_frontier_checkpoint else 0, n.last_access, n.depth)
            )
            for node in candidates:
                if self._ssm_checkpoint_count <= target:
                    break
                self._clear_node_ssm_checkpoint(node)
                evicted += 1
        return evicted

    def evict_ssm_checkpoints(self, target_bytes: int) -> int:
        """Evict SSM checkpoints until total bytes <= target_bytes (non-frontier first)."""
        target = max(0, int(target_bytes))
        freed_total = 0
        with self._lock:
            if self._ssm_checkpoint_bytes <= target:
                return 0
            # Prioritize evicting non-frontier checkpoints before frontier checkpoints,
            # ordered by oldest last_access and shallower depth.
            candidates = [
                n for n in self._nodes
                if n.ssm_checkpoint is not None and n.ref_count == 0
            ]
            candidates.sort(
                key=lambda n: (1 if n.is_frontier_checkpoint else 0, n.last_access, n.depth)
            )
            for node in candidates:
                if self._ssm_checkpoint_bytes <= target:
                    break
                freed_total += self._clear_node_ssm_checkpoint(node)
        return freed_total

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

    def match_prefix_frontier(
        self,
        token_ids: Sequence[int],
        provenance: KVProvenance | int,
        *,
        pin: bool = False,
        record_stats: bool = True,
    ) -> PrefixMatch:
        """Match prefix and locate deepest attached FrontierReplay SSM checkpoint.

        Returns a :class:`PrefixMatch` populated with ``frontier_node``,
        ``frontier_matched_tokens``, ``replay_tokens = matched_tokens - frontier_matched_tokens``,
        and ``ssm_checkpoint``.
        """
        chunks = _chunk_tokens(token_ids, self.chunk_size)
        with self._lock:
            match = self.match_prefix(
                token_ids,
                provenance,
                pin=pin,
                record_stats=record_stats,
            )

            # Check if a prior turn ended mid-chunk (strict prefix of next query chunk)
            # with an attached SSM/GDN checkpoint.
            parent_node = match.leaf if match.leaf is not None else self._roots.get(match.provenance_hash)
            if parent_node is not None and match.matched_pages < len(chunks):
                next_ch = chunks[match.matched_pages]
                best_partial: _RadixNode | None = None
                for ch_key, child in parent_node.children.items():
                    if (
                        child.ssm_checkpoint is not None
                        and 0 < len(ch_key) < len(next_ch)
                        and next_ch[: len(ch_key)] == ch_key
                    ):
                        if best_partial is None or len(ch_key) > best_partial.n_tokens:
                            best_partial = child
                if best_partial is not None:
                    self._clock += 1
                    best_partial.last_access = self._clock
                    match.frontier_node = best_partial
                    match.frontier_matched_tokens = match.matched_tokens + best_partial.n_tokens
                    match.replay_tokens = 0
                    match.ssm_checkpoint = best_partial.ssm_checkpoint
                    if record_stats:
                        self.frontier_hits += 1
                    return match

            if match.leaf is None:
                return match

            # Walk from matched leaf toward root to locate deepest attached SSM checkpoint.
            cur: _RadixNode | None = match.leaf
            frontier: _RadixNode | None = None
            skipped_tokens = 0
            while cur is not None and cur.parent is not None:
                if cur.ssm_checkpoint is not None:
                    frontier = cur
                    break
                skipped_tokens += cur.n_tokens
                cur = cur.parent

            if frontier is not None:
                self._clock += 1
                frontier.last_access = self._clock
                frontier_tokens = max(0, match.matched_tokens - skipped_tokens)
                replay_tokens = skipped_tokens
                match.frontier_node = frontier
                match.frontier_matched_tokens = frontier_tokens
                match.replay_tokens = replay_tokens
                match.ssm_checkpoint = frontier.ssm_checkpoint
                if record_stats:
                    self.frontier_hits += 1
                    self.frontier_replay_tokens += replay_tokens
            else:
                match.frontier_node = None
                match.frontier_matched_tokens = 0
                match.replay_tokens = match.matched_tokens
                match.ssm_checkpoint = None
            return match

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
            frontier_nodes = sum(1 for n in self._nodes if n.ssm_checkpoint is not None)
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
                "frontier_replay_enabled": self.enable_frontier_replay,
                "frontier_checkpoint_nodes": frontier_nodes,
                "ssm_checkpoint_count": self._ssm_checkpoint_count,
                "ssm_checkpoint_bytes": self._ssm_checkpoint_bytes,
                "frontier_hits": self.frontier_hits,
                "frontier_replay_tokens": self.frontier_replay_tokens,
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
        raw_content = msg.get("content", "")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, list):
            chunks: list[str] = []
            for item in raw_content:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    txt = item.get("text")
                    if isinstance(txt, str):
                        chunks.append(txt)
            content = "\n".join(chunks)
        else:
            content = str(raw_content)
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


def _resolve_runner_kv_mode(kv_backend: str, *, mode: str) -> str:
    kv = str(kv_backend or "auto").strip().lower()
    if kv in ("r4", "r4kv"):
        return "r4kv"
    if kv == "kvarn":
        return "kvarn" if mode == "fast" else "r4kv"
    if kv == "e8":
        return "e8"
    if kv == "fp16":
        return "fp16"
    if kv == "auto":
        return "r4kv" if torch.cuda.is_available() else "e8"
    return "r4kv"


def _build_fast_decode_kwargs(
    runner_cls: type[Any],
    *,
    tokenizer: Any,
    max_seq_len: int,
    kv_backend: str,
    e8_rate: str,
    draft_model: str | Any | None,
    draft_bits: int | None,
) -> dict[str, Any]:
    fast_kw: dict[str, Any] = {
        "tokenizer": tokenizer,
        "max_seq_len": max_seq_len,
        "kv_mode": _resolve_runner_kv_mode(kv_backend, mode="fast"),
        "e8_rate": e8_rate,
    }
    if draft_model is not None or draft_bits is not None:
        fd_params = inspect.signature(runner_cls.__init__).parameters
        if "draft_model" in fd_params:
            fast_kw["draft_model"] = draft_model
        if "draft_bits" in fd_params:
            fast_kw["draft_bits"] = draft_bits
    return fast_kw


def create_step_backend(
    model: Any,
    *,
    backend: EngineStepBackend | str | None = None,
    tokenizer: Any = None,
    max_seq_len: int = 4096,
    kv_backend: str = "isoquant",
    e8_rate: str = "3.375",
    draft_model: str | Any | None = None,
    draft_bits: int | None = None,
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
    if mode in ("auto", "inkling"):
        try:
            from .inkling2_exact import Inkling2ExactModel, Inkling2ExactRunner, Inkling2FusedRunner

            if isinstance(model, Inkling2ExactModel):
                model_dev = _infer_model_device(model)
                if model_dev.type == "cuda" and torch.cuda.is_available():
                    try:
                        return Inkling2FusedRunner(
                            model,
                            max_seq_len=max_seq_len,
                            device=model_dev,
                        )
                    except Exception:
                        pass
                return Inkling2ExactRunner(
                    model,
                    max_seq_len=max_seq_len,
                    device=model_dev,
                )
        except Exception:
            if mode == "inkling":
                raise
        if mode == "inkling":
            return None

    if mode == "auto":
        from .fast_decode import FastDecodeRunner, is_supported_model
        from .hybrid_decode import HybridFastDecodeRunner, is_hybrid_supported_model

        if is_hybrid_supported_model(model):
            return HybridFastDecodeRunner(
                model,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                kv_mode=_resolve_runner_kv_mode(kv_backend, mode="hybrid"),
                e8_rate=e8_rate,
                draft_model=draft_model,
                draft_bits=draft_bits,
            )
        if is_supported_model(model) and torch.cuda.is_available():
            fast_kw = _build_fast_decode_kwargs(
                FastDecodeRunner,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                kv_backend=kv_backend,
                e8_rate=e8_rate,
                draft_model=draft_model,
                draft_bits=draft_bits,
            )
            return FastDecodeRunner(model, **fast_kw)
        if is_supported_model(model):
            try:
                from .cpu_runner import CpuFastDecodeRunner

                return CpuFastDecodeRunner(model, max_seq_len=max_seq_len)
            except Exception:
                return None
        return None
    if mode == "fast":
        from .fast_decode import FastDecodeRunner

        fast_kw = _build_fast_decode_kwargs(
            FastDecodeRunner,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            kv_backend=kv_backend,
            e8_rate=e8_rate,
            draft_model=draft_model,
            draft_bits=draft_bits,
        )
        return FastDecodeRunner(model, **fast_kw)
    if mode == "hybrid":
        from .hybrid_decode import HybridFastDecodeRunner

        return HybridFastDecodeRunner(
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            kv_mode=_resolve_runner_kv_mode(kv_backend, mode="hybrid"),
            e8_rate=e8_rate,
            draft_model=draft_model,
            draft_bits=draft_bits,
        )
    if mode == "cpu":
        try:
            from .cpu_runner import CpuFastDecodeRunner

            return CpuFastDecodeRunner(model, max_seq_len=max_seq_len)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            from .hybrid_decode import HybridFastDecodeRunner, is_hybrid_supported_model

            if is_hybrid_supported_model(model):
                return HybridFastDecodeRunner(
                    model,
                    tokenizer=tokenizer,
                    max_seq_len=max_seq_len,
                    kv_mode=_resolve_runner_kv_mode(kv_backend, mode="hybrid"),
                    e8_rate=e8_rate,
                    draft_model=draft_model,
                    draft_bits=draft_bits,
                )
            return None
    if mode in ("hf", "eager"):
        return None
    raise ValueError(
        f"unsupported backend {backend!r}; expected None, 'auto', 'fast', 'hybrid', 'inkling', 'cpu', 'eager', or EngineStepBackend"
    )


def _supports_gdn_prefix_cache(runner: Any) -> bool:
    """Return True if runner exposes duck-typed GDN checkpoint export/restore hooks."""
    return (
        runner is not None
        and callable(getattr(runner, "export_gdn_checkpoint", None))
        and callable(getattr(runner, "restore_gdn_checkpoint", None))
    )


def _estimate_checkpoint_bytes(obj: Any) -> int:
    """Estimate memory footprint in bytes for an exported GDN/SSM checkpoint."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    if isinstance(obj, dict):
        if "nbytes" in obj and isinstance(obj["nbytes"], (int, float)):
            return max(0, int(obj["nbytes"]))
        return sum(_estimate_checkpoint_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_checkpoint_bytes(v) for v in obj)
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, (int, float)):
        return max(0, int(nb))
    return 0


def _checkpoint_recorded_len(ckpt: Any) -> int | None:
    """Extract optional prefix/sequence length metadata from a checkpoint if present."""
    if isinstance(ckpt, dict):
        for key in ("seq_len", "prefix_len", "pos"):
            val = ckpt.get(key)
            if isinstance(val, int):
                return val
    else:
        for attr in ("seq_len", "prefix_len", "pos"):
            val = getattr(ckpt, attr, None)
            if isinstance(val, int):
                return val
    return None


def _export_gdn_checkpoint_safe(runner: Any) -> Any | None:
    """Safely export a GDN/SSM checkpoint to pinned CPU RAM when supported."""
    if not _supports_gdn_prefix_cache(runner):
        return None
    try:
        fn = runner.export_gdn_checkpoint
        params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "to_cpu_pinned" in params or has_var_kw:
            return fn(to_cpu_pinned=True)
        return fn()
    except Exception:
        return None


def _try_prefill_with_gdn_prefix_cache(
    runner: Any,
    prefix_cache: RadixPrefixCache,
    token_ids: Sequence[int],
    input_ids: torch.Tensor,
    provenance: KVProvenance | int,
    *,
    min_prefix_tokens: int = 16,
) -> tuple[torch.Tensor | None, int]:
    """Attempt to restore a cached GDN/SSM prefix frontier and prefill only the suffix.

    Returns ``(logits_1d, matched_len)`` on hit, or ``(None, 0)`` to fall back to full prefill.
    """
    if not _supports_gdn_prefix_cache(runner):
        return None, 0
    total_len = len(token_ids)
    if total_len <= min_prefix_tokens:
        return None, 0

    try:
        fm = prefix_cache.match_prefix_frontier(
            token_ids, provenance, pin=False, record_stats=True
        )
        matched_len = int(fm.frontier_matched_tokens)
        if fm.ssm_checkpoint is None or matched_len < min_prefix_tokens or matched_len >= total_len:
            return None, 0

        ckpt_len = _checkpoint_recorded_len(fm.ssm_checkpoint)
        if ckpt_len is not None and ckpt_len != matched_len:
            return None, 0

        restored = runner.restore_gdn_checkpoint(fm.ssm_checkpoint)
        if restored is False:
            return None, 0

        # Ensure KV cache length is aligned to matched_len (fallback if evicted/mismatched).
        kv_len_val: int | None = None
        if callable(getattr(runner, "get_kv_len", None)):
            kv_len_val = int(runner.get_kv_len())
        elif isinstance(getattr(runner, "kv_seq_len", None), int):
            kv_len_val = int(runner.kv_seq_len)
        if kv_len_val is not None:
            if kv_len_val < matched_len:
                return None, 0
            if kv_len_val > matched_len and callable(getattr(runner, "truncate_kv", None)):
                runner.truncate_kv(matched_len)

        suffix_ids = input_ids[:, matched_len:]
        prefill_suffix = getattr(runner, "prefill_suffix", None)
        with torch.no_grad():
            if callable(prefill_suffix):
                ps_params = inspect.signature(prefill_suffix).parameters
                ps_kw: dict[str, Any] = {}
                if "start_pos" in ps_params:
                    ps_kw["start_pos"] = matched_len
                raw = prefill_suffix(suffix_ids, **ps_kw)
            else:
                pf_params = inspect.signature(runner.prefill).parameters
                pf_kw: dict[str, Any] = {}
                if "start_pos" in pf_params:
                    pf_kw["start_pos"] = matched_len
                elif "prefix_len" in pf_params:
                    pf_kw["prefix_len"] = matched_len
                if "reset_cache" in pf_params:
                    pf_kw["reset_cache"] = False
                raw = runner.prefill(suffix_ids, **pf_kw)
        return _extract_logits_1d(raw), matched_len
    except Exception:
        return None, 0


def _save_gdn_prefix_checkpoint(
    runner: Any,
    prefix_cache: RadixPrefixCache,
    token_ids: Sequence[int],
    provenance: KVProvenance | int,
    session_id: str,
) -> bool:
    """Snapshot runner GDN/SSM state and store it on the matching radix frontier node."""
    if not _supports_gdn_prefix_cache(runner) or not token_ids:
        return False
    ckpt = _export_gdn_checkpoint_safe(runner)
    if ckpt is None:
        return False
    try:
        leaf = prefix_cache.insert_prefix(
            token_ids, provenance, session_id=session_id, pin=False
        )
        if leaf is None:
            return False
        prefix_cache.attach_ssm_checkpoint(
            leaf,
            ckpt,
            nbytes=_estimate_checkpoint_bytes(ckpt),
            is_frontier=True,
        )
        return True
    except Exception:
        return False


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


@dataclass(slots=True)
class DRYPenaltyConfig:
    """Opt-in DRY continuation-repetition penalty (arXiv:2608.22761).

    Disabled by default (multiplier=0.0) so default decoding is strictly bit-identical.
    """

    multiplier: float = 0.0
    base: float = 1.75
    allowed_length: int = 2
    penalty_last_n: int = 256
    sequence_breakers: tuple[str, ...] = ("\n", ":", '"', "*")
    sequence_breaker_ids: tuple[int, ...] = ()


def resolve_dry_breaker_ids(
    tokenizer: Any,
    sequence_breakers: Sequence[str] = ("\n", ":", '"', "*"),
    extra_ids: Sequence[int] = (),
) -> frozenset[int]:
    """Resolve sequence breaker strings and explicit IDs into a frozenset of token IDs."""
    ids_out: set[int] = {int(t) for t in extra_ids if int(t) >= 0}
    if tokenizer is None or not sequence_breakers:
        return frozenset(ids_out)

    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        return frozenset(ids_out)

    def _enc(text: str) -> list[int]:
        try:
            toks = encode_fn(text, add_special_tokens=False)
        except TypeError:
            toks = encode_fn(text)
        if isinstance(toks, torch.Tensor):
            toks = toks.reshape(-1).tolist()
        return [int(t) for t in toks]

    for brk in sequence_breakers:
        if not brk:
            continue
        toks = _enc(brk)
        if len(toks) == 1 and toks[0] >= 0:
            ids_out.add(toks[0])
        spaced = _enc(" " + brk)
        if len(spaced) == 1 and spaced[0] >= 0:
            ids_out.add(spaced[0])
    return frozenset(ids_out)


def apply_dry_repetition_penalty(
    logits_1d: torch.Tensor,
    history_ids: Sequence[int],
    config: DRYPenaltyConfig | None,
    breaker_ids: frozenset[int] | set[int] | Sequence[int] = frozenset(),
    *,
    in_place: bool = False,
) -> torch.Tensor:
    """Apply DRY continuation-repetition penalty to 1D (or [..., V]) logits.

    Strict no-op returning ``logits_1d`` unchanged when ``config is None`` or
    ``config.multiplier <= 0.0`` or when no suffix of length >= ``allowed_length``
    matches without crossing a sequence breaker.
    For each continuation token ``v`` following a prior suffix match of maximal
    length ``L >= allowed_length``, subtracts ``multiplier * base^(L - allowed_length)``.
    """
    if config is None or float(config.multiplier) <= 0.0:
        return logits_1d

    mult = float(config.multiplier)
    base = float(config.base)
    allowed_len = int(config.allowed_length)
    last_n = int(config.penalty_last_n)
    if not math.isfinite(mult):
        raise ValueError(f"DRY multiplier must be finite, got {config.multiplier}")
    if not math.isfinite(base) or base <= 0.0:
        raise ValueError(f"DRY base must be finite and positive, got {config.base}")
    if allowed_len < 1:
        raise ValueError(f"DRY allowed_length must be >= 1, got {config.allowed_length}")

    hist_len = len(history_ids)
    if hist_len < allowed_len:
        return logits_1d

    if last_n > 0 and hist_len > last_n:
        window = [int(t) for t in history_ids[-last_n:]]
    else:
        window = [int(t) for t in history_ids]

    n = len(window)
    if n < allowed_len:
        return logits_1d

    breakers: set[int] = {int(b) for b in breaker_ids}
    if config.sequence_breaker_ids:
        breakers.update(int(b) for b in config.sequence_breaker_ids)

    last_tok = window[n - 1]
    if last_tok in breakers:
        return logits_1d

    max_match_by_tok: dict[int, int] = {}
    for i in range(n - 1):
        if window[i] != last_tok:
            continue
        cont_tok = window[i + 1]
        if cont_tok in breakers:
            continue
        match_len = 1
        while i - match_len >= 0 and (n - 1) - match_len >= 0:
            prev_tok = window[(n - 1) - match_len]
            if prev_tok in breakers:
                break
            if window[i - match_len] != prev_tok:
                break
            match_len += 1
        if match_len >= allowed_len:
            prev_best = max_match_by_tok.get(cont_tok, 0)
            if match_len > prev_best:
                max_match_by_tok[cont_tok] = match_len

    if not max_match_by_tok:
        return logits_1d

    vocab_size = int(logits_1d.shape[-1])
    max_penalty = 1e4
    max_exp: int | None = None
    if base > 1.0:
        if mult >= max_penalty:
            max_exp = 0
        else:
            max_exp = int(math.log(max_penalty / mult) / math.log(base)) + 1

    valid_toks: list[int] = []
    valid_pens: list[float] = []
    for tok, match_len in max_match_by_tok.items():
        if 0 <= tok < vocab_size:
            valid_toks.append(tok)
            raw_exp = match_len - allowed_len
            if max_exp is not None and raw_exp >= max_exp:
                pen = max_penalty
            else:
                pen = min(mult * (base ** raw_exp), max_penalty)
            valid_pens.append(pen)

    if not valid_toks:
        return logits_1d

    out = logits_1d if in_place else logits_1d.clone()
    idx_t = torch.tensor(valid_toks, dtype=torch.long, device=out.device)
    pen_t = torch.tensor(valid_pens, dtype=torch.float32, device=out.device)
    out[..., idx_t] = (out[..., idx_t].to(torch.float32) - pen_t).to(out.dtype)
    return out


def _build_timings(
    *,
    cache_n: int,
    prompt_n: int,
    prompt_ms: float,
    predicted_n: int,
    predicted_ms: float,
    tok_per_sec: float = 0.0,
) -> dict[str, Any]:
    """Build a llama-server compatible timings telemetry payload."""
    c_n = max(0, int(cache_n))
    p_n = max(0, int(prompt_n) - c_n)
    p_ms = max(0.0, float(prompt_ms))
    d_n = max(0, int(predicted_n))
    d_ms = max(0.0, float(predicted_ms))
    prompt_per_sec = (p_n / (p_ms / 1000.0)) if (p_ms > 0.0 and p_n > 0) else 0.0
    if d_ms > 0.0 and d_n > 0:
        predicted_per_sec = d_n / (d_ms / 1000.0)
    else:
        predicted_per_sec = float(tok_per_sec or 0.0)
    return {
        "cache_n": c_n,
        "prompt_n": p_n,
        "prompt_ms": round(p_ms, 3),
        "prompt_per_second": round(prompt_per_sec, 3),
        "predicted_n": d_n,
        "predicted_ms": round(d_ms, 3),
        "predicted_per_second": round(predicted_per_sec, 3),
    }


def _encode_tokens_safe(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> list[int]:
    if not text or tokenizer is None:
        return []
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            res = encode_fn(text, add_special_tokens=add_special_tokens)
            return [int(t) for t in res]
        except TypeError:
            try:
                res = encode_fn(text)
                return [int(t) for t in res]
            except Exception:
                pass
        except Exception:
            pass
    if callable(tokenizer):
        try:
            out = tokenizer(text, return_tensors="pt")
            ids = out["input_ids"]
            if hasattr(ids, "detach"):
                ids = ids.detach().cpu().tolist()
            if isinstance(ids, list) and ids and isinstance(ids[0], list):
                return [int(t) for t in ids[0]]
            return [int(t) for t in ids]
        except Exception:
            pass
    return []


def _decode_tokens_safe(
    tokenizer: Any,
    token_ids: Sequence[int],
    *,
    skip_special_tokens: bool = True,
) -> str:
    if not token_ids or tokenizer is None:
        return ""
    ids = [int(t) for t in token_ids]
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            return str(decode_fn(ids, skip_special_tokens=skip_special_tokens))
        except TypeError:
            return str(decode_fn(ids))
    return ""


def _infer_vocab_size(engine: Any) -> int:
    tok = getattr(engine, "tokenizer", None)
    if tok is not None:
        vs = getattr(tok, "vocab_size", None)
        if isinstance(vs, int) and vs > 0:
            return int(vs)
        try:
            n = len(tok)
            if isinstance(n, int) and n > 0:
                return int(n)
        except Exception:
            pass
    model = getattr(engine, "model", None)
    if model is not None:
        cfg = getattr(model, "config", None) or getattr(model, "cfg", None)
        if cfg is not None:
            for attr in ("vocab_size",):
                v = getattr(cfg, attr, None)
                if isinstance(v, int) and v > 0:
                    return int(v)
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                v = getattr(text_cfg, "vocab_size", None)
                if isinstance(v, int) and v > 0:
                    return int(v)
    return 0


_SUPPORTED_API_STYLES: tuple[str, ...] = (
    "openai",
    "qwen",
    "dashscope",
    "anthropic",
    "responses",
    "gemini",
    "ollama",
)

_SUPPORTED_THINKING_PARAMS: tuple[str, ...] = (
    "enable_thinking",
    "thinking_budget",
    "reasoning_effort",
    "thinking",
    "think",
    "reasoning",
    "thinking_config",
    "chat_template_kwargs",
)


def _infer_model_api_profile(engine: Any) -> dict[str, Any]:
    """Infer model family, thinking capabilities, and exposed API styles."""
    model_name = str(getattr(engine, "model_name", "") or "")
    name_low = model_name.lower()

    model_type = ""
    model = getattr(engine, "model", None)
    if model is not None:
        cfg = getattr(model, "config", None) or getattr(model, "cfg", None)
        if cfg is not None:
            model_type = str(getattr(cfg, "model_type", "") or "").lower()

    tok = getattr(engine, "tokenizer", None)
    chat_template = str(getattr(tok, "chat_template", "") or "")
    tmpl_low = chat_template.lower()

    if "qwen" in name_low or "qwq" in name_low or "qwen" in model_type:
        family = "qwen"
        native_style = "qwen"
    elif "gemma" in name_low or "gemini" in name_low or "gemma" in model_type:
        family = "gemma"
        native_style = "gemini"
    elif "deepseek" in name_low or "deepseek" in model_type:
        family = "deepseek"
        native_style = "openai"
    elif "inkling" in name_low or "inkling" in model_type:
        family = "inkling"
        native_style = "openai"
    elif "hy4" in name_low or "hunyuan" in name_low or "hunyuan" in model_type:
        family = "hy4"
        native_style = "openai"
    elif "llama" in name_low or "llama" in model_type:
        family = "llama"
        native_style = "openai"
    elif "claude" in name_low:
        family = "anthropic"
        native_style = "anthropic"
    else:
        family = "generic"
        native_style = "openai"

    if "<|channel>thought" in chat_template or (
        family == "gemma" and ("gemma-4" in name_low or "gemma4" in name_low)
    ):
        thinking_tags = ["<|channel>thought", "<channel|>"]
    elif "<|thought|>" in chat_template:
        thinking_tags = ["<|thought|>", "<|/thought|>"]
    elif "<thought>" in chat_template:
        thinking_tags = ["<thought>", "</thought>"]
    elif "<|begin_of_thought|>" in chat_template:
        thinking_tags = ["<|begin_of_thought|>", "<|end_of_thought|>"]
    elif "<|channel|>analysis<|message|>" in chat_template:
        thinking_tags = ["<|channel|>analysis<|message|>", "<|end|>"]
    else:
        thinking_tags = ["<think>", "</think>"]

    template_has_thinking = any(
        marker in tmpl_low
        for marker in (
            "enable_thinking",
            "reasoning_effort",
            "<think>",
            "<|channel>thought",
            "<thought>",
            "<|thought|>",
            "<thinking>",
            "<|begin_of_thought|>",
        )
    )
    name_is_thinking_model = any(
        tok_hint in name_low
        for tok_hint in (
            "qwen3",
            "qwen-3",
            "qwq",
            "gemma-4",
            "gemma4",
            "deepseek-r1",
            "deepseek-reasoner",
            "inkling",
            "hy4",
            "thinking",
            "reason",
            "r1",
            "o1",
            "o3",
            "gpt-oss",
        )
    )
    supports_thinking = bool(template_has_thinking or name_is_thinking_model)

    return {
        "family": family,
        "native_api_style": native_style,
        "api_styles": list(_SUPPORTED_API_STYLES),
        "supports_thinking": supports_thinking,
        "thinking_tags": thinking_tags,
        "supported_parameters": [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "seed",
            "tools",
            "tool_choice",
            "response_format",
            *_SUPPORTED_THINKING_PARAMS,
        ],
        "capabilities": {
            "completion": True,
            "chat": True,
            "tools": True,
            "thinking": supports_thinking,
            "reasoning": supports_thinking,
        },
    }


def _build_fsm_from_response_format(
    response_format: dict[str, Any] | None,
    tokenizer: Any,
) -> Any:
    if not isinstance(response_format, dict):
        return None
    rf_type = response_format.get("type")
    if rf_type in (None, "text"):
        return None
    try:
        from .json_fsm import build_response_format_fsm
    except ImportError:
        return None
    return build_response_format_fsm(response_format, tokenizer)


def _make_loop_detector(loop_detect: bool) -> Any:
    if not loop_detect:
        return None
    cls = getattr(_sampling_mod, "OnlineLoopDetector", None)
    if cls is None:
        return None
    try:
        return cls()
    except Exception:
        return None


def _loop_detector_triggered(detector: Any, token_id: int) -> bool:
    if detector is None:
        return False
    for method_name in ("push", "update", "feed", "observe", "step", "check"):
        fn = getattr(detector, method_name, None)
        if callable(fn):
            res = fn(int(token_id))
            if isinstance(res, bool):
                return res
            if res:
                return True
            if getattr(detector, "is_looping", False) or getattr(detector, "triggered", False):
                return True
            return False
    if callable(detector):
        return bool(detector(int(token_id)))
    return False


def _reset_loop_detector(detector: Any) -> Any:
    if detector is not None and callable(getattr(detector, "reset", None)):
        detector.reset()
        return detector
    return _make_loop_detector(True)


def _encode_think_close_tokens(tokenizer: Any) -> list[int]:
    ids = _encode_tokens_safe(tokenizer, "</think>\n", add_special_tokens=False)
    if not ids:
        ids = _encode_tokens_safe(tokenizer, "</think>", add_special_tokens=False)
    return ids


def _call_sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    *,
    min_p: float = 0.0,
    top_k: int = 0,
    seed: int | None = None,
    rng: torch.Generator | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    token_history: Sequence[int] | None = None,
) -> int:
    param_names, has_var_kw = _get_callable_signature_info(_sample_next_token)
    l_use = logits_1d

    # Apply fallback repetition/presence/frequency penalties only when _sample_next_token
    # does not handle them natively.
    handles_rep = has_var_kw or "repetition_penalty" in param_names
    handles_pres = has_var_kw or "presence_penalty" in param_names
    handles_freq = has_var_kw or "frequency_penalty" in param_names
    handles_topk = has_var_kw or "top_k" in param_names

    if token_history and (
        (repetition_penalty != 1.0 and not handles_rep)
        or (presence_penalty != 0.0 and not handles_pres)
        or (frequency_penalty != 0.0 and not handles_freq)
    ):
        l_use = l_use.clone().to(dtype=torch.float32)
        vocab = int(l_use.shape[-1])
        counts: dict[int, int] = {}
        for tid in token_history:
            itid = int(tid)
            if 0 <= itid < vocab:
                counts[itid] = counts.get(itid, 0) + 1
        for tid, cnt in counts.items():
            val = float(l_use[tid].item())
            if repetition_penalty != 1.0 and not handles_rep:
                val = val / repetition_penalty if val > 0.0 else val * repetition_penalty
            if presence_penalty != 0.0 and not handles_pres:
                val -= presence_penalty
            if frequency_penalty != 0.0 and not handles_freq:
                val -= frequency_penalty * cnt
            l_use[tid] = val

    if top_k > 0 and temperature > 0.0 and not handles_topk:
        vocab = int(l_use.shape[-1])
        k = min(int(top_k), vocab)
        if 0 < k < vocab:
            l_use = l_use.clone()
            topk_vals, _ = torch.topk(l_use, k)
            thresh = topk_vals[-1]
            l_use = torch.where(l_use < thresh, torch.full_like(l_use, float("-inf")), l_use)

    kw: dict[str, Any] = {}
    if has_var_kw or "min_p" in param_names:
        kw["min_p"] = float(min_p)
    if has_var_kw or "top_k" in param_names:
        kw["top_k"] = int(top_k)
    if seed is not None and (has_var_kw or "seed" in param_names):
        kw["seed"] = int(seed)
    if rng is not None and (has_var_kw or "rng" in param_names):
        kw["rng"] = rng
    if has_var_kw or "repetition_penalty" in param_names:
        kw["repetition_penalty"] = float(repetition_penalty)
    if has_var_kw or "presence_penalty" in param_names:
        kw["presence_penalty"] = float(presence_penalty)
    if has_var_kw or "frequency_penalty" in param_names:
        kw["frequency_penalty"] = float(frequency_penalty)
    if token_history is not None:
        for hist_kw in ("generated_ids", "recent_tokens", "past_tokens", "token_ids"):
            if hist_kw in param_names:
                kw[hist_kw] = token_history
                break

    return _sample_next_token(l_use, temperature, top_p, **kw)


def _apply_slot_logit_processors(slot: _ActiveSlot, logits_1d: torch.Tensor) -> torch.Tensor:
    """Apply composable logit processors in strict order: overthinking -> DRY -> FSM."""
    l_use = logits_1d
    if slot.overthinking_logit_bias:
        from .scale_tune import apply_overthinking_penalty

        l_use = apply_overthinking_penalty(l_use, slot.overthinking_logit_bias, in_place=False)
    if slot.dry_config is not None and float(slot.dry_config.multiplier) > 0.0:
        history = slot.prompt_ids + slot.generated_ids
        l_use = apply_dry_repetition_penalty(
            l_use, history, slot.dry_config, slot.dry_breaker_ids, in_place=False
        )
    if slot.fsm is not None and hasattr(slot.fsm, "allowed_bitset"):
        bitset = slot.fsm.allowed_bitset(int(l_use.shape[-1]))
        l_use = apply_fsm_logits_mask(l_use, bitset)
    return l_use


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
    cached_tokens: int = 0
    pinned_leaf: _RadixNode | None = None
    kv_cache: Any = None
    past_kv: Any = None
    cur_ids: torch.Tensor | None = None
    generated_ids: list[int] = field(default_factory=list)
    pending_text: str = ""
    stopped_by_seq: bool = False
    matched_stop_seq: str | None = None
    finish_reason: str = "length"
    prefilled: bool = False
    last_token_id: int = 0
    pos: int = 0
    t0: float = 0.0
    t_prefill_done: float = 0.0
    kv_ratio: float = 1.0
    slot_id: int = -1
    prefill_offset: int = 0
    kv_tier: str = "vram"
    last_verify_width: int = 1
    last_active_step: int = 0
    fsm: Any = None
    verify_width_history: list[int] = field(default_factory=list)
    t_sent: float = 0.0
    draft_k_scheduled: int = 0
    last_q_probs: Any = None
    dry_config: DRYPenaltyConfig | None = None
    dry_breaker_ids: frozenset[int] = frozenset()
    overthinking_logit_bias: dict[int, float] | None = None
    min_p: float = 0.0
    top_k: int = 0
    seed: int | None = None
    rng: torch.Generator | None = None
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    loop_detect: bool = True
    loop_detector: Any = None
    in_thinking: bool = False
    think_loop_escaped: bool = False
    think_tail: str = ""
    injected_token_queue: deque[int] = field(default_factory=deque)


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
                target=self._run_loop, name="mate_batch_scheduler", daemon=True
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

    def _on_slot_submitted(self, slot: _ActiveSlot) -> None:
        del slot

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
        fsm: Any = None,
        dry_config: DRYPenaltyConfig | None = None,
        overthinking_logit_bias: dict[int, float] | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        loop_detect: bool = True,
        starts_in_thinking: bool = False,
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
        eos_id = _collect_eos_ids(self.tokenizer, self.model)
        holdback = max((len(s) - 1 for s in stops), default=0)
        dry_breakers = (
            resolve_dry_breaker_ids(
                self.tokenizer,
                dry_config.sequence_breakers,
                dry_config.sequence_breaker_ids,
            )
            if (dry_config is not None and float(dry_config.multiplier) > 0.0)
            else frozenset()
        )
        rng: torch.Generator | None = None
        if seed is not None:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(int(seed))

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
            fsm=fsm,
            t_sent=time.perf_counter(),
            dry_config=dry_config,
            dry_breaker_ids=dry_breakers,
            overthinking_logit_bias=overthinking_logit_bias,
            min_p=float(min_p),
            top_k=int(top_k),
            seed=int(seed) if seed is not None else None,
            rng=rng,
            repetition_penalty=float(repetition_penalty),
            presence_penalty=float(presence_penalty),
            frequency_penalty=float(frequency_penalty),
            loop_detect=bool(loop_detect),
            loop_detector=_make_loop_detector(bool(loop_detect)),
            in_thinking=bool(starts_in_thinking),
        )
        self._on_slot_submitted(slot)

        with self._wakeup:
            self._waiting.append(slot)
            if self._auto_start and (self._worker is None or not self._worker.is_alive()):
                self._stop_event.clear()
                self._worker = threading.Thread(
                    target=self._run_loop, name="mate_batch_scheduler", daemon=True
                )
                self._worker.start()
            self._wakeup.notify_all()
        return handle

    def _emit_token(self, slot: _ActiveSlot, next_id: int) -> bool:
        """Process one sampled token for slot. Returns True if slot is now finished."""
        if _is_eos(next_id, slot.eos_id):
            slot.finish_reason = "stop"
            return True

        escaped_now = False
        if slot.loop_detector is not None and _loop_detector_triggered(slot.loop_detector, next_id):
            if slot.in_thinking and not slot.think_loop_escaped:
                slot.think_loop_escaped = True
                slot.in_thinking = False
                slot.loop_detector = _reset_loop_detector(slot.loop_detector)
                close_ids = _encode_think_close_tokens(self.tokenizer)
                if close_ids:
                    next_id = int(close_ids[0])
                    for cid in close_ids[1:]:
                        slot.injected_token_queue.append(int(cid))
                    escaped_now = True
                else:
                    slot.pending_text += "</think>\n"
                    escaped_now = True
            else:
                slot.generated_ids.append(next_id)
                slot.last_token_id = next_id
                slot.finish_reason = "repetition"
                return True

        slot.generated_ids.append(next_id)
        slot.last_token_id = next_id
        piece = slot.detok.step(next_id)
        if piece:
            slot.pending_text += piece
            if not escaped_now:
                think_buf = slot.think_tail + piece
                if "<think>" in think_buf:
                    slot.in_thinking = True
                if "</think>" in think_buf:
                    slot.in_thinking = False
                slot.think_tail = think_buf[-16:]

        if slot.stop_seqs:
            hit_pairs = [
                (slot.pending_text.find(s), s) for s in slot.stop_seqs if s in slot.pending_text
            ]
            if hit_pairs:
                hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                clipped = slot.pending_text[:hit_pos]
                if clipped:
                    slot.handle._put(StreamChunk(text=clipped))
                slot.pending_text = ""
                slot.finish_reason = "stop"
                slot.stopped_by_seq = True
                slot.matched_stop_seq = hit_seq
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
                        hit_pairs = [
                            (slot.pending_text.find(s), s)
                            for s in slot.stop_seqs
                            if s in slot.pending_text
                        ]
                        if hit_pairs:
                            hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                            slot.pending_text = slot.pending_text[:hit_pos]
                            slot.finish_reason = "stop"
                            slot.stopped_by_seq = True
                            slot.matched_stop_seq = hit_seq
                    if slot.pending_text:
                        slot.handle._put(StreamChunk(text=slot.pending_text))

                t_end = time.perf_counter()
                elapsed = max(1e-9, t_end - slot.t0)
                t_pf = slot.t_prefill_done if slot.t_prefill_done >= slot.t0 else t_end
                prompt_ms = max(0.0, (t_pf - slot.t0) * 1000.0)
                predicted_ms = max(0.0, (t_end - t_pf) * 1000.0)
                cached_tokens = max(int(slot.cached_tokens), int(slot.matched_prefix_tokens))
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
                        stop_sequence=slot.matched_stop_seq,
                        cached_tokens=cached_tokens,
                        prompt_ms=prompt_ms,
                        predicted_ms=predicted_ms,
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
                if (
                    self.backend is not None
                    and _supports_gdn_prefix_cache(self.backend)
                    and slot.pos > len(slot.prompt_ids)
                ):
                    _save_gdn_prefix_checkpoint(
                        self.backend,
                        self.prefix_cache,
                        full_seq[: slot.pos],
                        slot.provenance,
                        slot.session_id,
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
                    cand.cached_tokens = pinned.matched_tokens
                    cand.pinned_leaf = pinned.leaf
                    cand.t0 = time.perf_counter()
                    self._active.append(cand)
                else:
                    deferred_back.append(cand)

            for cand in reversed(deferred_back):
                self._waiting.appendleft(cand)

    def _sample_for_slot(self, slot: _ActiveSlot, logits_1d: torch.Tensor) -> int:
        if slot.injected_token_queue:
            return int(slot.injected_token_queue.popleft())
        l_use = _apply_slot_logit_processors(slot, logits_1d)
        return _call_sample_next_token(
            l_use,
            slot.temperature,
            slot.top_p,
            min_p=slot.min_p,
            top_k=slot.top_k,
            seed=slot.seed,
            rng=slot.rng,
            repetition_penalty=slot.repetition_penalty,
            presence_penalty=slot.presence_penalty,
            frequency_penalty=slot.frequency_penalty,
            token_history=slot.generated_ids,
        )

    def _prefill_slot(self, slot: _ActiveSlot) -> bool:
        """Prefill one newly admitted slot and sample its first token. Returns True if finished."""
        device = _infer_model_device(self.model) if self.model is not None else torch.device("cpu")
        input_ids = torch.tensor([slot.prompt_ids], dtype=torch.long, device=device)

        if self.backend is not None:
            logits: torch.Tensor | None = None
            if _supports_gdn_prefix_cache(self.backend):
                logits, gdn_matched = _try_prefill_with_gdn_prefix_cache(
                    self.backend,
                    self.prefix_cache,
                    slot.prompt_ids,
                    input_ids,
                    slot.provenance,
                )
                if gdn_matched > 0:
                    slot.cached_tokens = max(int(slot.cached_tokens), int(gdn_matched))
                    slot.matched_prefix_tokens = max(
                        int(slot.matched_prefix_tokens), int(gdn_matched)
                    )
            if logits is None:
                _backend_reset(self.backend)
                with torch.no_grad():
                    logits = _extract_logits_1d(self.backend.prefill(input_ids))
            if _supports_gdn_prefix_cache(self.backend):
                _save_gdn_prefix_checkpoint(
                    self.backend,
                    self.prefix_cache,
                    slot.prompt_ids,
                    slot.provenance,
                    slot.session_id,
                )
            slot.t_prefill_done = time.perf_counter()
            slot.pos = len(slot.prompt_ids)
            slot.kv_ratio = _backend_kv_ratio(self.backend)
            slot.prefilled = True
            next_id = self._sample_for_slot(slot, logits)
            return self._emit_token(slot, next_id)

        if self._batch_step_fn is not None:
            with torch.no_grad():
                logits_b = self._batch_step_fn([slot], input_ids)
            logits = _extract_logits_1d(logits_b)
            slot.t_prefill_done = time.perf_counter()
            slot.pos = len(slot.prompt_ids)
            slot.prefilled = True
            next_id = self._sample_for_slot(slot, logits)
            return self._emit_token(slot, next_id)

        kv_cache = self._make_kv_cache() if self._make_kv_cache is not None else None
        slot.kv_cache = kv_cache
        slot.cur_ids = input_ids
        with torch.no_grad():
            out = _forward_step(self.model, input_ids, kv_cache)
        if not hasattr(out, "logits"):
            raise RuntimeError("model forward did not return logits")
        slot.t_prefill_done = time.perf_counter()
        slot.past_kv = kv_cache if kv_cache is not None else _extract_past_kv(out)
        slot.pos = len(slot.prompt_ids)
        slot.prefilled = True
        next_id = self._sample_for_slot(slot, out.logits[0, -1, :])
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
                next_id = self._sample_for_slot(slot, row_logits)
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
                next_id = self._sample_for_slot(slot, row_logits)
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
                next_id = self._sample_for_slot(slot, logits)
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
                next_id = self._sample_for_slot(slot, out.logits[0, -1, :])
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


# Zero-overhead structured output FSM + CPU suffix proposal hooks


def pack_allowed_tokens_bitset(
    allowed_token_ids: Sequence[int],
    vocab_size: int,
) -> np.ndarray:
    """Pack allowed token IDs into a little-endian uint8 bitset of length ceil(vocab_size / 8)."""
    v = max(0, int(vocab_size))
    n_bytes = max(1, (v + 7) // 8)
    bitset = np.zeros((n_bytes,), dtype=np.uint8)
    for raw_tid in allowed_token_ids:
        tid = int(raw_tid)
        if 0 <= tid < v:
            bitset[tid >> 3] |= np.uint8(1 << (tid & 7))
    return bitset


def apply_fsm_logits_mask(
    logits: torch.Tensor,
    allowed_bitset: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Apply a packed uint8 FSM token bitmask to [V] or [M, V] logits.

    Uses mate._bridge.cpu_fsm_mask_logits (zero-GIL Mojo kernel) on CPU when
    exported by libmate.so, with an exact PyTorch fallback on CUDA or when the
    native symbol is unavailable.
    """
    if logits.numel() == 0:
        return logits
    orig_shape = logits.shape
    orig_dtype = logits.dtype
    v = int(orig_shape[-1])
    n_bytes = (v + 7) // 8

    if isinstance(allowed_bitset, torch.Tensor):
        bs_np = np.ascontiguousarray(
            allowed_bitset.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).numpy()
        )
    else:
        bs_np = np.ascontiguousarray(allowed_bitset, dtype=np.uint8).reshape(-1)
    if bs_np.size < n_bytes:
        padded = np.zeros((n_bytes,), dtype=np.uint8)
        padded[: bs_np.size] = bs_np
        bs_np = padded

    if logits.device.type == "cpu":
        try:
            l2d = logits.detach().to(dtype=torch.float32).reshape(-1, v).contiguous()
            out_rows: list[np.ndarray] = []
            for row_idx in range(int(l2d.shape[0])):
                row_np = np.array(l2d[row_idx].numpy(), dtype=np.float32, copy=True)
                masked_np = _bridge.cpu_fsm_mask_logits(row_np, bs_np)
                out_rows.append(masked_np)
            stacked = np.stack(out_rows, axis=0) if len(out_rows) > 1 else out_rows[0]
            return torch.from_numpy(stacked).reshape(orig_shape).to(dtype=orig_dtype)
        except (RuntimeError, OSError, FileNotFoundError, AttributeError):
            pass

    unpacked_np = np.unpackbits(bs_np[:n_bytes], bitorder="little")[:v].astype(bool)
    allow_mask = torch.from_numpy(unpacked_np).to(device=logits.device)
    return logits.masked_fill(~allow_mask, float("-inf"))


class BitsetFSM:
    """Stateful bitset-backed finite-state machine for constrained JSON/tool-call decoding."""

    def __init__(
        self,
        vocab_size: int,
        allowed_by_state: dict[int, Sequence[int]] | Sequence[int],
        transitions: dict[int, dict[int, int]] | None = None,
        initial_state: int = 0,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.state = int(initial_state)
        self._transitions = dict(transitions) if transitions is not None else {}
        self._bitsets: dict[int, np.ndarray] = {}
        if isinstance(allowed_by_state, dict):
            for st, toks in allowed_by_state.items():
                self._bitsets[int(st)] = pack_allowed_tokens_bitset(toks, self.vocab_size)
        else:
            self._bitsets[self.state] = pack_allowed_tokens_bitset(
                allowed_by_state, self.vocab_size
            )
        self._all_allowed = np.full((max(1, (self.vocab_size + 7) // 8),), 0xFF, dtype=np.uint8)

    def allowed_bitset(self, vocab_size: int | None = None) -> np.ndarray:
        del vocab_size
        return self._bitsets.get(self.state, self._all_allowed)

    def advance(self, token_id: int) -> None:
        nxt_map = self._transitions.get(self.state)
        if nxt_map is not None:
            tid = int(token_id)
            if tid in nxt_map:
                self.state = int(nxt_map[tid])
            elif -1 in nxt_map:
                self.state = int(nxt_map[-1])

    def snapshot(self) -> int:
        return self.state

    def restore(self, saved_state: int) -> None:
        self.state = int(saved_state)


def propose_suffix_draft(history: Sequence[int], max_draft: int = 8) -> list[int]:
    """Propose up to max_draft continuation tokens using Mojo cpu_suffix_propose or Python fallback."""
    cap = int(max_draft)
    n = len(history)
    if n < 2 or cap <= 0:
        return []
    try:
        hist_arr = np.ascontiguousarray(np.asarray(history, dtype=np.int32).reshape(-1))
        draft_arr = _bridge.cpu_suffix_propose(hist_arr, max_draft=cap)
        return [int(t) for t in draft_arr.tolist()]
    except (RuntimeError, OSError, FileNotFoundError, AttributeError):
        pass

    seq = [int(t) for t in history]
    best_len = 0
    best_avail = 0
    best_pos = -1
    for pos in range(n - 2, -1, -1):
        m = 0
        while pos - m >= 0 and seq[pos - m] == seq[n - 1 - m]:
            m += 1
        if m > 0:
            avail = min(cap, n - 1 - pos)
            if m > best_len or (m == best_len and best_avail < cap and avail > best_avail):
                best_len = m
                best_avail = avail
                best_pos = pos
    if best_pos < 0:
        return []
    return seq[best_pos + 1 : best_pos + 1 + best_avail]


# EAGLE-4 dynamic width table + ragged confidence-gated per-request width


@dataclass(frozen=True, slots=True)
class Eagle4SpecPlan:
    topology: str
    max_verify_width: int
    max_draft_tokens: int
    reason: str


class StepCostModel:
    """Measured hardware step-latency model C(B, total_tokens) and C_draft(draft_tokens).

    Supports empirical calibration tables (from TableTune/D-Cut startup timing) with
    bilinear/nearest lookup plus a roofline fallback for dense and MoE targets.
    Draft latency is strictly 0.0 when total_draft_tokens == 0 (true k=0 off-switch).
    """

    def __init__(
        self,
        *,
        verify_table: dict[tuple[int, int], float] | None = None,
        draft_table: dict[int, float] | None = None,
        base_ms: float = 1.0,
        per_token_ms: float = 0.012,
        ridge_tokens: int = 128,
        post_ridge_per_token_ms: float = 0.045,
        draft_base_ms: float = 0.15,
        draft_per_token_ms: float = 0.008,
        moe_amortized: bool = False,
    ) -> None:
        self.verify_table: dict[tuple[int, int], float] = (
            {(int(b), int(n)): float(v) for (b, n), v in verify_table.items()}
            if verify_table is not None
            else {}
        )
        self.draft_table: dict[int, float] = (
            {int(n): float(v) for n, v in draft_table.items()}
            if draft_table is not None
            else {}
        )
        self.base_ms = max(1e-6, float(base_ms))
        self.per_token_ms = max(0.0, float(per_token_ms))
        self.ridge_tokens = max(1, int(ridge_tokens))
        self.post_ridge_per_token_ms = max(0.0, float(post_ridge_per_token_ms))
        self.draft_base_ms = max(0.0, float(draft_base_ms))
        self.draft_per_token_ms = max(0.0, float(draft_per_token_ms))
        self.moe_amortized = bool(moe_amortized)

    def record_verify(self, batch_size: int, total_tokens: int, latency_ms: float) -> None:
        self.verify_table[(max(1, int(batch_size)), max(1, int(total_tokens)))] = max(
            1e-6, float(latency_ms)
        )

    def record_draft(self, total_draft_tokens: int, latency_ms: float) -> None:
        n = max(0, int(total_draft_tokens))
        self.draft_table[n] = 0.0 if n == 0 else max(0.0, float(latency_ms))

    def calibrate_verify(
        self,
        timer_fn: Callable[[int, int], float],
        batch_sizes: Sequence[int],
        token_counts_by_batch: dict[int, Sequence[int]],
        *,
        repeats: int = 3,
    ) -> dict[tuple[int, int], float]:
        reps = max(1, int(repeats))
        for b_raw in batch_sizes:
            b = max(1, int(b_raw))
            for n_raw in token_counts_by_batch.get(b, (b,)):
                n = max(b, int(n_raw))
                samples = sorted(float(timer_fn(b, n)) for _ in range(reps))
                med = samples[len(samples) // 2]
                self.record_verify(b, n, med)
        return dict(self.verify_table)

    def _interp_1d(self, points: list[tuple[int, float]], x: int) -> float:
        points.sort(key=lambda kv: kv[0])
        if x <= points[0][0]:
            return points[0][1]
        if x >= points[-1][0]:
            if len(points) == 1:
                return points[-1][1]
            x0, y0 = points[-2]
            x1, y1 = points[-1]
            slope = (y1 - y0) / float(max(1, x1 - x0))
            return max(1e-6, y1 + max(0.0, slope) * float(x - x1))
        for i in range(len(points) - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            if x0 <= x <= x1:
                if x1 == x0:
                    return y0
                alpha = float(x - x0) / float(x1 - x0)
                return y0 * (1.0 - alpha) + y1 * alpha
        return points[-1][1]

    def verify_latency_ms(self, batch_size: int, total_tokens: int) -> float:
        b = max(1, int(batch_size))
        n = max(b, int(total_tokens))
        if (b, n) in self.verify_table:
            return self.verify_table[(b, n)]
        if self.verify_table:
            same_b = [(nt, lat) for (bt, nt), lat in self.verify_table.items() if bt == b]
            if same_b:
                return self._interp_1d(same_b, n)
            avail_bs = sorted({bt for bt, _ in self.verify_table.keys()})
            nearest_b = min(avail_bs, key=lambda bt: abs(bt - b))
            near_pts = [(nt, lat) for (bt, nt), lat in self.verify_table.items() if bt == nearest_b]
            if near_pts:
                return self._interp_1d(near_pts, n)

        pre_ridge = min(n, self.ridge_tokens)
        over_ridge = max(0, n - self.ridge_tokens)
        post_slope = (
            self.post_ridge_per_token_ms * 0.55
            if self.moe_amortized
            else self.post_ridge_per_token_ms
        )
        return self.base_ms + self.per_token_ms * float(pre_ridge) + post_slope * float(over_ridge)

    def draft_latency_ms(self, total_draft_tokens: int) -> float:
        n = max(0, int(total_draft_tokens))
        if n == 0:
            return 0.0
        if n in self.draft_table:
            return self.draft_table[n]
        if self.draft_table:
            pts = [(nt, lat) for nt, lat in self.draft_table.items() if nt > 0]
            if pts:
                return self._interp_1d(pts, n)
        return self.draft_base_ms + self.draft_per_token_ms * float(n)

    def step_latency_ms(self, batch_size: int, total_verify_tokens: int) -> float:
        b = max(1, int(batch_size))
        n = max(b, int(total_verify_tokens))
        d_tot = max(0, n - b)
        return self.draft_latency_ms(d_tot) + self.verify_latency_ms(b, n)


class Eagle4WidthController:
    """EAGLE-4 concurrency-adaptive speculative width table with TableTune measured-cost control.

    Base width cap by active concurrency B:
      - B <= 4:    tree verify (W = 8..16)
      - B = 5..16: chain verify (W = 6)
      - B = 17..64: chain verify (W = 4)
      - B >= 65:   chain verify (W = 3)
    Automatically falls back to W=1 (k=0 drafts) whenever EMA acceptance drops below
    ``break_even_acceptance``, supports optional TableTune measured-cost k selection
    with online per-position survival tracking and edge hysteresis, and honors optional
    memory-pressure width caps.
    """

    def __init__(
        self,
        *,
        tree_max_batch: int = 4,
        tree_width_min: int = 8,
        tree_width_max: int = 16,
        mid_max_batch: int = 16,
        mid_chain_width: int = 6,
        high_max_batch: int = 64,
        high_chain_width: int = 4,
        ultra_chain_width: int = 3,
        break_even_acceptance: float = 0.15,
        ema_alpha: float = 0.20,
        min_samples_for_fallback: int = 4,
        probe_interval_steps: int = 16,
        cost_model: StepCostModel | None = None,
        enable_tabletune: bool = False,
        tabletune_prior_weight: float = 4.0,
        tabletune_hysteresis: float = 0.02,
        tabletune_prior_decay: float = 0.995,
        tabletune_probe_interval: int = 50,
        tabletune_max_k: int = 16,
    ) -> None:
        self.tree_max_batch = max(1, int(tree_max_batch))
        self.tree_width_min = max(2, int(tree_width_min))
        self.tree_width_max = max(self.tree_width_min, int(tree_width_max))
        self.mid_max_batch = max(self.tree_max_batch + 1, int(mid_max_batch))
        self.mid_chain_width = max(2, int(mid_chain_width))
        self.high_max_batch = max(self.mid_max_batch + 1, int(high_max_batch))
        self.high_chain_width = max(2, int(high_chain_width))
        self.ultra_chain_width = max(2, int(ultra_chain_width))
        self.break_even_acceptance = float(break_even_acceptance)
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.min_samples_for_fallback = max(1, int(min_samples_for_fallback))
        self.probe_interval_steps = max(0, int(probe_interval_steps))

        self.cost_model = cost_model
        self.enable_tabletune = bool(enable_tabletune)
        self.tabletune_prior_weight = max(1e-3, float(tabletune_prior_weight))
        self.tabletune_hysteresis = max(0.0, float(tabletune_hysteresis))
        self.tabletune_prior_decay = max(0.5, min(1.0, float(tabletune_prior_decay)))
        self.tabletune_probe_interval = max(0, int(tabletune_probe_interval))
        self.tabletune_max_k = max(1, int(tabletune_max_k))

        self.acceptance_ema: float = 1.0
        self.num_verify_samples: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0
        self.fallback_steps: int = 0
        self.k0_off_steps: int = 0

        self._pos_prior: list[float] = [0.75 ** (j + 1) for j in range(self.tabletune_max_k)]
        self._pos_drafted: list[float] = [0.0] * self.tabletune_max_k
        self._pos_accepted: list[float] = [0.0] * self.tabletune_max_k
        self._last_k_by_batch: dict[int, int] = {}

    def _base_table_plan(self, active_batch_size: int) -> Eagle4SpecPlan:
        b = max(1, int(active_batch_size))
        if b <= self.tree_max_batch:
            if b <= 1:
                w = self.tree_width_max
            elif b == 2:
                w = min(self.tree_width_max, max(self.tree_width_min, 12))
            elif b == 3:
                w = min(self.tree_width_max, max(self.tree_width_min, 10))
            else:
                w = self.tree_width_min
            return Eagle4SpecPlan(
                topology="tree",
                max_verify_width=w,
                max_draft_tokens=max(0, w - 1),
                reason="tree_low_b",
            )
        if b <= self.mid_max_batch:
            w = self.mid_chain_width
            return Eagle4SpecPlan(
                topology="chain",
                max_verify_width=w,
                max_draft_tokens=max(0, w - 1),
                reason="chain_mid_b",
            )
        if b <= self.high_max_batch:
            w = self.high_chain_width
            return Eagle4SpecPlan(
                topology="chain",
                max_verify_width=w,
                max_draft_tokens=max(0, w - 1),
                reason="chain_b64",
            )
        w = self.ultra_chain_width
        return Eagle4SpecPlan(
            topology="chain",
            max_verify_width=w,
            max_draft_tokens=max(0, w - 1),
            reason="chain_high_b",
        )

    def estimated_position_survival(self, max_k: int | None = None) -> list[float]:
        """Return monotonically non-increasing online per-position survival estimates a_hat_k."""
        limit = self.tabletune_max_k if max_k is None else min(self.tabletune_max_k, max(0, int(max_k)))
        w = self.tabletune_prior_weight
        out: list[float] = []
        prev = 1.0
        for j in range(limit):
            raw = (w * self._pos_prior[j] + self._pos_accepted[j]) / (w + self._pos_drafted[j])
            val = min(prev, max(0.0, min(1.0, raw)))
            out.append(val)
            prev = val
        return out

    def expected_tokens_curve(self, max_k: int) -> list[float]:
        """Return expected emitted tokens tau(k) = 1 + sum_{j=0}^{k-1} a_hat_j for k=0..max_k."""
        surv = self.estimated_position_survival(max_k)
        curve = [1.0]
        acc = 1.0
        for s in surv:
            acc += s
            curve.append(acc)
        return curve

    def tabletune_select_k(
        self,
        active_batch_size: int,
        max_k: int,
        *,
        step_index: int = 0,
    ) -> int:
        """Select optimal draft length k in [0, max_k] maximizing B * tau(k) / T(B, k)."""
        b = max(1, int(active_batch_size))
        cap = max(0, min(int(max_k), self.tabletune_max_k))
        if cap == 0:
            return 0
        cost = self.cost_model or StepCostModel()
        tau = self.expected_tokens_curve(cap)

        best_k = 0
        best_goodput = -1.0
        goodputs: list[float] = []
        for k in range(cap + 1):
            t_ms = max(1e-6, cost.step_latency_ms(b, b * (1 + k)))
            gp = (float(b) * tau[k]) / t_ms
            goodputs.append(gp)
            if gp > best_goodput:
                best_goodput = gp
                best_k = k

        prev_k = self._last_k_by_batch.get(b)
        if prev_k is not None and 0 <= prev_k <= cap and prev_k != best_k:
            if best_goodput <= goodputs[prev_k] * (1.0 + self.tabletune_hysteresis):
                best_k = prev_k

        if (
            best_k == 0
            and self.tabletune_probe_interval > 0
            and int(step_index) > 0
            and (int(step_index) % self.tabletune_probe_interval) == 0
        ):
            best_k = 1

        self._last_k_by_batch[b] = best_k
        return best_k

    def plan_for_batch(
        self,
        active_batch_size: int,
        *,
        pressure_width_cap: int | None = None,
        step_index: int = 0,
    ) -> Eagle4SpecPlan:
        plan = self._base_table_plan(active_batch_size)
        if self.enable_tabletune and self.cost_model is not None:
            max_w = plan.max_verify_width
            if pressure_width_cap is not None:
                max_w = min(max_w, max(1, int(pressure_width_cap)))
            max_k = max(0, max_w - 1)
            k_opt = self.tabletune_select_k(active_batch_size, max_k, step_index=step_index)
            if k_opt <= 0:
                self.k0_off_steps += 1
                return Eagle4SpecPlan(
                    topology="greedy_m1",
                    max_verify_width=1,
                    max_draft_tokens=0,
                    reason="tabletune_k0_off",
                )
            w_opt = 1 + k_opt
            topo = "tree" if (plan.topology == "tree" and w_opt >= self.tree_width_min) else "chain"
            return Eagle4SpecPlan(
                topology=topo,
                max_verify_width=w_opt,
                max_draft_tokens=k_opt,
                reason="tabletune_measured",
            )

        if (
            self.num_verify_samples >= self.min_samples_for_fallback
            and self.acceptance_ema < self.break_even_acceptance
        ):
            is_probe = (
                self.probe_interval_steps > 0
                and int(step_index) > 0
                and (int(step_index) % self.probe_interval_steps) == 0
            )
            if not is_probe:
                self.fallback_steps += 1
                self.k0_off_steps += 1
                return Eagle4SpecPlan(
                    topology="greedy_m1",
                    max_verify_width=1,
                    max_draft_tokens=0,
                    reason="low_acceptance_fallback",
                )

        if pressure_width_cap is not None and int(pressure_width_cap) < plan.max_verify_width:
            w_cap = max(1, int(pressure_width_cap))
            topo = "greedy_m1" if w_cap == 1 else ("chain" if w_cap < self.tree_width_min else plan.topology)
            if w_cap == 1:
                self.k0_off_steps += 1
            return Eagle4SpecPlan(
                topology=topo,
                max_verify_width=w_cap,
                max_draft_tokens=max(0, w_cap - 1),
                reason="memory_pressure_throttle",
            )
        return plan

    def observe_verification(self, drafted: int, accepted: int) -> None:
        d = int(drafted)
        a = max(0, min(d, int(accepted)))
        if d <= 0:
            return
        rate = float(a) / float(d)
        if self.num_verify_samples == 0:
            self.acceptance_ema = rate
        else:
            self.acceptance_ema = (
                (1.0 - self.ema_alpha) * self.acceptance_ema + self.ema_alpha * rate
            )
        self.num_verify_samples += 1
        self.total_drafted += d
        self.total_accepted += a

    def observe_position_outcomes(self, drafted: int, accepted: int) -> None:
        """Update online TableTune per-position survival counters and aggregate acceptance EMA."""
        d = max(0, int(drafted))
        a = max(0, min(d, int(accepted)))
        if d <= 0:
            return
        decay = self.tabletune_prior_decay
        for j in range(self.tabletune_max_k):
            self._pos_drafted[j] *= decay
            self._pos_accepted[j] *= decay
        lim = min(d, self.tabletune_max_k)
        for j in range(lim):
            self._pos_drafted[j] += 1.0
            if j < a:
                self._pos_accepted[j] += 1.0
        self.observe_verification(d, a)

    def stats(self) -> dict[str, Any]:
        overall = (
            float(self.total_accepted) / float(self.total_drafted)
            if self.total_drafted > 0
            else 0.0
        )
        return {
            "acceptance_ema": self.acceptance_ema,
            "overall_acceptance_rate": overall,
            "num_verify_samples": self.num_verify_samples,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "break_even_acceptance": self.break_even_acceptance,
            "fallback_steps": self.fallback_steps,
            "k0_off_steps": self.k0_off_steps,
            "tabletune_enabled": self.enable_tabletune and self.cost_model is not None,
        }


@dataclass(slots=True)
class S2MoEPlan:
    """Lossless S2-MoE adaptive speculative width and shared-KV candidate grouping plan."""

    draft_width: int
    expert_overlap_ratio: float
    shared_kv_groups: tuple[tuple[int, ...], ...]
    reason: str


class S2MoEAdaptiveSpecController:
    """Thin strictly-lossless S2-MoE adaptive speculative expansion controller (U18).

    Adapts speculative verify width based on cross-position MoE expert overlap (expanding
    when draft tokens share routed experts to amortize expert weight reads, contracting
    when cold-expert fanout exceeds budget) and aggregates draft candidates sharing a
    common token prefix for shared-KV verification with exact index restoration.

    Strictly lossless: NEVER drops routed experts and NEVER modifies target logits.
    Optionally wraps an ``S2MoELosslessSpecHelper`` instance via ``s2_moe_helper`` without
    requiring an eager or circular import of ``mate.offload_engine``.
    """

    def __init__(
        self,
        *,
        expand_overlap_threshold: float = 0.50,
        contract_cold_ratio: float = 0.50,
        min_width: int = 1,
        max_width: int = 16,
        s2_moe_helper: Any = None,
    ) -> None:
        self.expand_overlap_threshold = float(expand_overlap_threshold)
        self.contract_cold_ratio = float(contract_cold_ratio)
        self.min_width = max(1, int(min_width))
        self.max_width = max(self.min_width, int(max_width))
        self.s2_moe_helper = s2_moe_helper
        self.total_plans: int = 0
        self.expanded_plans: int = 0
        self.contracted_plans: int = 0
        self.shared_kv_batches: int = 0
        self.last_plan: S2MoEPlan | None = None

    def plan_adaptive_width(
        self,
        candidate_expert_sets: Sequence[Sequence[int] | set[int]],
        base_width: int,
        *,
        hot_experts: set[int] | Sequence[int] | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
    ) -> S2MoEPlan:
        """Compute a strictly-lossless draft width plan from candidate expert sets."""
        lo = self.min_width if min_width is None else max(1, int(min_width))
        hi = self.max_width if max_width is None else max(lo, int(max_width))
        bw = max(lo, min(hi, int(base_width)))
        self.total_plans += 1

        sets = [set(int(e) for e in s) for s in candidate_expert_sets if len(s) > 0]
        if not sets:
            plan = S2MoEPlan(bw, 0.0, (), "empty_routing")
            self.last_plan = plan
            return plan

        total_mentions = sum(len(s) for s in sets)
        union_experts: set[int] = set().union(*sets)
        # Overlap ratio in [0, 1]: 0 when all positions route to disjoint experts,
        # approaches 1 when all positions reuse the same experts.
        if total_mentions > 0 and len(sets) > 1:
            overlap = 1.0 - (
                float(len(union_experts) - min(len(s) for s in sets))
                / float(max(1, total_mentions - min(len(s) for s in sets)))
            )
            overlap = max(0.0, min(1.0, overlap))
        else:
            overlap = 1.0

        cold_ratio = 0.0
        if hot_experts is not None and union_experts:
            hot_set = set(int(e) for e in hot_experts)
            cold_count = sum(1 for e in union_experts if e not in hot_set)
            cold_ratio = float(cold_count) / float(len(union_experts))

        if cold_ratio > self.contract_cold_ratio and overlap < self.expand_overlap_threshold:
            new_w = max(lo, bw - max(1, bw // 3))
            reason = "cold_fanout_contract"
            self.contracted_plans += 1
        elif overlap >= self.expand_overlap_threshold and cold_ratio <= self.contract_cold_ratio:
            boost = max(1, int(round(bw * 0.5 * overlap)))
            new_w = min(hi, bw + boost)
            reason = "high_overlap_expand"
            if new_w > bw:
                self.expanded_plans += 1
        else:
            new_w = bw
            reason = "keep_base_width"

        plan = S2MoEPlan(new_w, overlap, (), reason)
        self.last_plan = plan
        return plan

    def aggregate_shared_kv_candidates(
        self,
        candidate_token_seqs: Sequence[Sequence[int]],
        *,
        prefix_len: int | None = None,
    ) -> list[dict[str, Any]]:
        """Group candidates sharing an identical token prefix for shared-KV verify.

        Preserves exact ``orig_indices`` mapping so verification outputs restore
        losslessly to the original candidate order.
        """
        self.shared_kv_batches += 1
        if not candidate_token_seqs:
            return []
        groups_by_key: dict[tuple[int, ...], list[int]] = {}
        order_keys: list[tuple[int, ...]] = []
        for idx, seq in enumerate(candidate_token_seqs):
            t_seq = tuple(int(t) for t in seq)
            if prefix_len is not None:
                key = t_seq[: max(0, int(prefix_len))]
            else:
                key = t_seq[:-1] if len(t_seq) > 1 else t_seq
            if key not in groups_by_key:
                groups_by_key[key] = []
                order_keys.append(key)
            groups_by_key[key].append(idx)

        result: list[dict[str, Any]] = []
        for key in order_keys:
            orig_indices = tuple(groups_by_key[key])
            suffixes = [
                tuple(int(t) for t in candidate_token_seqs[i])[len(key) :]
                for i in orig_indices
            ]
            result.append(
                {
                    "shared_prefix": key,
                    "orig_indices": orig_indices,
                    "suffixes": suffixes,
                }
            )
        return result

    @staticmethod
    def restore_candidate_outputs(
        aggregated_groups: Sequence[dict[str, Any]],
        group_outputs: Sequence[Sequence[Any]],
    ) -> list[Any]:
        """Restore per-group verification outputs back to original candidate index order."""
        total = sum(len(g["orig_indices"]) for g in aggregated_groups)
        restored: list[Any] = [None] * total
        for grp, outs in zip(aggregated_groups, group_outputs):
            orig_indices = grp["orig_indices"]
            if len(orig_indices) != len(outs):
                raise ValueError(
                    f"group output length {len(outs)} != orig_indices length {len(orig_indices)}"
                )
            for orig_idx, val in zip(orig_indices, outs):
                restored[int(orig_idx)] = val
        return restored

    def stats(self) -> dict[str, Any]:
        return {
            "total_plans": self.total_plans,
            "expanded_plans": self.expanded_plans,
            "contracted_plans": self.contracted_plans,
            "shared_kv_batches": self.shared_kv_batches,
            "has_external_helper": self.s2_moe_helper is not None,
            "last_draft_width": self.last_plan.draft_width if self.last_plan is not None else 0,
            "last_overlap_ratio": (
                self.last_plan.expert_overlap_ratio if self.last_plan is not None else 0.0
            ),
            "last_reason": self.last_plan.reason if self.last_plan is not None else "init",
        }


def compute_ragged_draft_width(
    confidences: Sequence[float],
    *,
    active_slots: int,
    max_slots: int,
    base_verify_width: int,
    confidence_threshold: float = 0.50,
    min_spec_width: int = 1,
) -> int:
    """Compute per-request ragged draft count under concurrency-scaled cumulative confidence gating.

    Verifies drafts k whose cumulative confidence ``prod_{j <= k} conf_j`` satisfies
    ``>= confidence_threshold * (active_slots / max_slots)``, bounded below by
    ``min_spec_width - 1`` (when drafts exist and ``base_verify_width >= 2``) and
    above by ``base_verify_width - 1``. Returns the number of draft tokens to keep
    (total verify width is ``1 + returned_count``).
    """
    if int(base_verify_width) <= 1 or not confidences:
        return 0
    max_drafts = min(len(confidences), int(base_verify_width) - 1)
    min_drafts = min(max_drafts, max(0, int(min_spec_width) - 1))
    load_ratio = float(max(1, int(active_slots))) / float(max(1, int(max_slots)))
    eff_threshold = float(confidence_threshold) * load_ratio

    cum = 1.0
    kept = 0
    for idx in range(max_drafts):
        c = max(0.0, min(1.0, float(confidences[idx])))
        cum *= c
        if cum >= eff_threshold:
            kept = idx + 1
        else:
            break
    return max(min_drafts, kept)


def compute_causal_confidence(
    q_probs: torch.Tensor | Sequence[float],
    *,
    stochastic: bool = False,
    mode: str = "max_q",
) -> list[float]:
    """Compute strictly causal draft confidences (D-Cut Appendix B).

    When ``q_probs`` is a 2D distribution tensor ``[K, V]``, returns pre-sample
    distribution-level confidence (``max_v q_t(v)`` or normalized negative entropy
    ``1 - H(q_t) / log(V)``), which is conditionally independent of the realized
    stochastic draw ``z_t ~ q_t`` so pruning suffixes introduces zero selection bias.
    """
    del stochastic
    if isinstance(q_probs, torch.Tensor):
        if q_probs.numel() == 0:
            return []
        qf = q_probs.detach().to(dtype=torch.float32)
        if qf.ndim == 2:
            v = int(qf.shape[-1])
            if mode == "entropy" and v > 1:
                q_safe = qf.clamp_min(1e-12)
                ent = -(q_safe * q_safe.log()).sum(dim=-1)
                conf = (1.0 - ent / math.log(float(v))).clamp(0.0, 1.0)
            else:
                conf = qf.amax(dim=-1).clamp(0.0, 1.0)
            return [float(x) for x in conf.to(device="cpu").tolist()]
        flat = qf.reshape(-1).clamp(0.0, 1.0)
        return [float(x) for x in flat.to(device="cpu").tolist()]
    return [max(0.0, min(1.0, float(c))) for c in q_probs]


@dataclass(frozen=True, slots=True)
class DCutAllocation:
    widths: list[int]
    selected_budget: int
    selected_ratio: float
    expected_tokens: float
    estimated_latency_ms: float
    goodput_tok_per_ms: float


def dcut_select_ragged_widths(
    slot_confidences: Sequence[Sequence[float]],
    *,
    cost_model: StepCostModel | None = None,
    cost_fn: Callable[[int, int], float] | None = None,
    ratios: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    max_tokens_budget: int | None = None,
    shifted_causal: bool = False,
    allow_zero_budget: bool = True,
) -> DCutAllocation:
    """Measured-cost D-Cut cross-request draft pruning (arXiv:2607.14647).

    Scores every draft position (i, k) by its causal prefix-product survival
    score ``s_{i,k} = prod_{t=1}^k c_{i,t}`` (or shifted ``prod_{t=1}^{k-1} c_{i,t}``
    when ``shifted_causal=True``), globally sorts all draft candidates across B
    requests, and picks the budget ratio maximizing ``expected_tokens / C(B, N)``.
    Because ``s_{i,k}`` is monotonically non-increasing in k, top-N selection
    automatically yields contiguous draft prefixes for every request.
    """
    b = len(slot_confidences)
    if b == 0:
        return DCutAllocation([], 0, 0.0, 0.0, 0.0, 0.0)

    cm = cost_model or StepCostModel()
    latency_fn = cost_fn if cost_fn is not None else cm.verify_latency_ms

    # Build globally pooled draft entries: (score, slot_idx, pos_k_1based)
    pool: list[tuple[float, int, int]] = []
    max_total_drafts = 0
    for i, confs in enumerate(slot_confidences):
        cum = 1.0
        for t, raw_c in enumerate(confs):
            c = max(0.0, min(1.0, float(raw_c)))
            if shifted_causal:
                score = cum
                cum *= c
            else:
                cum *= c
                score = cum
            pool.append((score, i, t + 1))
            max_total_drafts += 1

    # Sort descending by score; break ties by smaller k then smaller slot index
    # to preserve strict prefix contiguity per request.
    pool.sort(key=lambda item: (-item[0], item[2], item[1]))

    prefix_sums = [0.0] * (len(pool) + 1)
    running = 0.0
    for idx, (sc, _, _) in enumerate(pool):
        running += sc
        prefix_sums[idx + 1] = running

    n_max = b + max_total_drafts
    cap = n_max if max_tokens_budget is None else max(b, min(n_max, int(max_tokens_budget)))

    candidates: list[tuple[int, float]] = []
    seen_n: set[int] = set()
    if allow_zero_budget:
        candidates.append((b, 0.0))
        seen_n.add(b)
    for raw_rho in ratios:
        rho = max(0.0, min(1.0, float(raw_rho)))
        n_cand = max(b, min(cap, int(math.ceil(rho * float(n_max)))))
        if n_cand not in seen_n:
            candidates.append((n_cand, rho))
            seen_n.add(n_cand)
    if not candidates:
        candidates.append((b, 0.0))

    best_n = b
    best_rho = 0.0
    best_exp = float(b)
    best_lat = max(1e-6, float(latency_fn(b, b)))
    best_gp = best_exp / best_lat

    for n_cand, rho in candidates:
        take_drafts = max(0, min(len(pool), n_cand - b))
        exp_tok = float(b) + prefix_sums[take_drafts]
        lat = max(1e-6, float(latency_fn(b, b + take_drafts)))
        gp = exp_tok / lat
        if gp > best_gp + 1e-12:
            best_gp = gp
            best_n = b + take_drafts
            best_rho = rho
            best_exp = exp_tok
            best_lat = lat

    widths = [0] * b
    take_best = max(0, min(len(pool), best_n - b))
    for idx in range(take_best):
        _, slot_i, _ = pool[idx]
        widths[slot_i] += 1

    return DCutAllocation(
        widths=widths,
        selected_budget=b + sum(widths),
        selected_ratio=best_rho,
        expected_tokens=best_exp,
        estimated_latency_ms=best_lat,
        goodput_tok_per_ms=best_gp,
    )


def upper_concave_envelope(curve: Sequence[float]) -> tuple[list[float], list[int]]:
    """Compute exact upper concave envelope of (d, curve[d]) for d = 0 .. K.

    Clean-room monotone-chain hull returning ``(envelope_values, hull_indices)``.
    The resulting envelope has monotonically non-increasing marginal gains.
    """
    n = len(curve)
    if n == 0:
        return [], []
    vals = [float(v) for v in curve]
    if n == 1:
        return vals, [0]

    hull: list[int] = [0]
    for d in range(1, n):
        while len(hull) >= 2:
            a = hull[-2]
            b = hull[-1]
            # Remove b if slope(a->b) <= slope(b->d) (not strictly concave).
            lhs = (vals[b] - vals[a]) * float(d - b)
            rhs = (vals[d] - vals[b]) * float(b - a)
            if lhs <= rhs + 1e-12:
                hull.pop()
            else:
                break
        hull.append(d)

    env = [0.0] * n
    for seg_idx in range(len(hull) - 1):
        a = hull[seg_idx]
        b = hull[seg_idx + 1]
        span = float(b - a)
        va = vals[a]
        vb = vals[b]
        for d in range(a, b + 1):
            alpha = float(d - a) / span
            env[d] = va * (1.0 - alpha) + vb * alpha
    return env, hull


@dataclass(frozen=True, slots=True)
class WCSPreDraftPlan:
    draft_lengths: list[int]
    total_draft_tokens: int
    verify_budget: int
    expected_tokens: float
    estimated_latency_ms: float
    goodput_tok_per_ms: float


def wcs_concave_envelope_sizing(
    expected_accept_curves: Sequence[Sequence[float]],
    *,
    cost_model: StepCostModel | None = None,
    draft_cost_fn: Callable[[int], float] | None = None,
    verify_cost_fn: Callable[[int, int], float] | None = None,
    max_total_drafts: int | None = None,
) -> WCSPreDraftPlan:
    """Clean-room Work-Conserving Speculation (WCS) concave-envelope pre-draft sizing.

    Given per-request expected-token curves ``E_i[d]`` (for ``d = 0..K_i`` with
    ``E_i[0] = 1.0``), replaces each curve with its upper concave envelope, pools
    concave marginal gains in one global sort, and sweeps total draft count
    ``D_tot`` to jointly choose per-request draft lengths ``(d_1, ..., d_B)`` and
    verification budget ``B_ver = B + sum(d_i)`` maximizing goodput
    ``sum_i E_i[d_i] / (C_draft(D_tot) + C_ver(B, B_ver))``.
    """
    b = len(expected_accept_curves)
    if b == 0:
        return WCSPreDraftPlan([], 0, 0, 0.0, 0.0, 0.0)

    cm = cost_model or StepCostModel()
    d_cost = draft_cost_fn if draft_cost_fn is not None else cm.draft_latency_ms
    v_cost = verify_cost_fn if verify_cost_fn is not None else cm.verify_latency_ms

    true_curves: list[list[float]] = []
    marginal_pool: list[tuple[float, int, int]] = []
    for i, raw_curve in enumerate(expected_accept_curves):
        if not raw_curve:
            true_curves.append([1.0])
            continue
        c_list = [float(v) for v in raw_curve]
        true_curves.append(c_list)
        env, _ = upper_concave_envelope(c_list)
        for d in range(1, len(env)):
            gain = max(0.0, env[d] - env[d - 1])
            marginal_pool.append((gain, i, d))

    # Global descending sort by concave marginal gain; tie-break by smaller d then i.
    marginal_pool.sort(key=lambda item: (-item[0], item[2], item[1]))

    d_cap = len(marginal_pool)
    if max_total_drafts is not None:
        d_cap = max(0, min(d_cap, int(max_total_drafts)))

    cur_d = [0] * b
    cur_exp = sum(c[0] for c in true_curves)

    best_d = list(cur_d)
    best_tot = 0
    best_exp = cur_exp
    best_lat = max(1e-6, float(d_cost(0)) + float(v_cost(b, b)))
    best_gp = best_exp / best_lat

    for step_idx in range(d_cap):
        _, slot_i, _ = marginal_pool[step_idx]
        old_di = cur_d[slot_i]
        new_di = old_di + 1
        cur_d[slot_i] = new_di
        cur_exp += true_curves[slot_i][new_di] - true_curves[slot_i][old_di]
        d_tot = step_idx + 1
        lat = max(1e-6, float(d_cost(d_tot)) + float(v_cost(b, b + d_tot)))
        gp = cur_exp / lat
        if gp > best_gp + 1e-12:
            best_gp = gp
            best_d = list(cur_d)
            best_tot = d_tot
            best_exp = cur_exp
            best_lat = lat

    return WCSPreDraftPlan(
        draft_lengths=best_d,
        total_draft_tokens=best_tot,
        verify_budget=b + best_tot,
        expected_tokens=best_exp,
        estimated_latency_ms=best_lat,
        goodput_tok_per_ms=best_gp,
    )


def _apply_fsm_masks_2d(
    logits_2d: torch.Tensor,
    bitsets: Sequence[np.ndarray],
) -> torch.Tensor:
    """Apply per-row uint8 FSM bitmasks to [R, V] logits in one vectorized tensor op."""
    n_rows = int(logits_2d.shape[0])
    v = int(logits_2d.shape[-1])
    if n_rows == 0 or v == 0:
        return logits_2d
    n_bytes = (v + 7) // 8
    mask_rows = np.empty((n_rows, v), dtype=bool)
    for r in range(n_rows):
        bs = np.asarray(bitsets[r], dtype=np.uint8).reshape(-1)
        if bs.size < n_bytes:
            padded = np.zeros((n_bytes,), dtype=np.uint8)
            padded[: bs.size] = bs
            bs = padded
        mask_rows[r] = np.unpackbits(bs[:n_bytes], bitorder="little")[:v].astype(bool)
    allow_t = torch.from_numpy(mask_rows).to(device=logits_2d.device)
    return logits_2d.masked_fill(~allow_t, float("-inf"))


def _logits_to_probs_batched(
    logits_3d: torch.Tensor,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
) -> torch.Tensor:
    """Vectorized batched logits -> probability conversion for [B, L, V] tensors."""
    dev = logits_3d.device
    b_sz = int(logits_3d.shape[0])
    temps = torch.tensor(
        [max(1e-6, float(t)) for t in temperatures],
        dtype=torch.float32,
        device=dev,
    ).view(b_sz, 1, 1)
    scaled = logits_3d.detach().to(dtype=torch.float32) / temps
    # Guard completely masked rows (-inf everywhere) so softmax stays finite.
    all_neg_inf = torch.isneginf(scaled).all(dim=-1, keepdim=True)
    if bool(all_neg_inf.any()):
        scaled = torch.where(all_neg_inf, torch.zeros_like(scaled), scaled)

    needs_top_p = any(0.0 < float(tp) < 1.0 for tp in top_ps)
    if not needs_top_p:
        return torch.softmax(scaled, dim=-1)

    full_probs = torch.softmax(scaled, dim=-1)
    sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    tp_t = torch.tensor(
        [float(tp) if (0.0 < float(tp) < 1.0) else 1.0 for tp in top_ps],
        dtype=torch.float32,
        device=dev,
    ).view(b_sz, 1, 1)
    keep = (cumprobs - sorted_probs) < tp_t
    keep[..., 0] = True
    filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    top_p_probs = torch.zeros_like(full_probs)
    top_p_probs.scatter_(-1, sorted_idx, filtered)
    use_tp_mask = (tp_t < 1.0).expand_as(full_probs)
    return torch.where(use_tp_mask, top_p_probs, full_probs)


def verify_batch_vectorized(
    logits_list: Sequence[torch.Tensor],
    drafts_list: Sequence[Sequence[int]],
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    *,
    draft_probs_list: Sequence[torch.Tensor | Sequence[float] | None] | None = None,
    fsm_masks_list: Sequence[Sequence[np.ndarray] | None] | None = None,
    rng: torch.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """Vectorized non-blocking speculative verification across B ragged slots.

    Eliminates per-token ``.item()`` host sync loops:
      - Greedy slots (T <= 0): single batched argmax + vectorized cumprod prefix match.
      - Stochastic slots (T > 0): exact rejection sampling ``min(1, p(d)/q(d))`` with
        residual ``norm(max(0, p - q))`` using real ``draft_probs`` (or point mass
        ``q = one_hot(d)`` when ``draft_probs`` is None).
      - Transfers all ``(n_accepted, bonus_token)`` pairs to host in ONE batched
        ``.cpu().tolist()`` call.
    """
    b_total = len(logits_list)
    if b_total == 0:
        return [], []

    first_dev = logits_list[0].device
    out_dev = torch.zeros((b_total, 2), dtype=torch.int64, device=first_dev)

    greedy_idx: list[int] = []
    stoch_idx: list[int] = []
    for i in range(b_total):
        if float(temperatures[i]) <= 0.0:
            greedy_idx.append(i)
        else:
            stoch_idx.append(i)

    # 1. Batched greedy verification (single concatenated argmax + vectorized prefix match)
    if greedy_idx:
        g_dev = logits_list[greedy_idx[0]].device
        g_chunks: list[torch.Tensor] = []
        g_lens: list[int] = []
        g_kmax = 0
        for idx in greedy_idx:
            k_i = len(drafts_list[idx])
            g_kmax = max(g_kmax, k_i)
            lg_i = logits_list[idx]
            if lg_i.ndim == 3:
                lg_i = lg_i[0]
            elif lg_i.ndim == 1:
                lg_i = lg_i.unsqueeze(0)
            lg_use = lg_i[: k_i + 1]
            if fsm_masks_list is not None and fsm_masks_list[idx] is not None:
                lg_use = _apply_fsm_masks_2d(lg_use, fsm_masks_list[idx])
            if lg_use.device != g_dev:
                lg_use = lg_use.to(device=g_dev)
            g_chunks.append(lg_use)
            g_lens.append(k_i + 1)

        all_arg = torch.argmax(torch.cat(g_chunks, dim=0), dim=-1)  # [sum(k_i + 1)]
        b_g = len(greedy_idx)
        target_toks = torch.zeros((b_g, g_kmax + 1), dtype=torch.int64, device=g_dev)
        offset = 0
        for gi, ln in enumerate(g_lens):
            target_toks[gi, :ln] = all_arg[offset : offset + ln]
            offset += ln

        if g_kmax == 0:
            n_acc_g = torch.zeros((b_g,), dtype=torch.int64, device=g_dev)
            bonus_g = target_toks[:, 0]
        else:
            draft_pad = [[0] * g_kmax for _ in range(b_g)]
            valid_pad = [[False] * g_kmax for _ in range(b_g)]
            for gi, idx in enumerate(greedy_idx):
                d_row = drafts_list[idx]
                for j, tok in enumerate(d_row):
                    draft_pad[gi][j] = int(tok)
                    valid_pad[gi][j] = True
            draft_t = torch.tensor(draft_pad, dtype=torch.int64, device=g_dev)
            valid_t = torch.tensor(valid_pad, dtype=torch.bool, device=g_dev)
            matches = (target_toks[:, :g_kmax] == draft_t) & valid_t
            prefix_ok = torch.cumprod(matches.to(torch.int64), dim=1)
            n_acc_g = prefix_ok.sum(dim=1)
            bonus_g = target_toks.gather(1, n_acc_g.unsqueeze(1)).squeeze(1)

        g_idx_t = torch.tensor(greedy_idx, dtype=torch.int64, device=first_dev)
        out_dev[g_idx_t, 0] = n_acc_g.to(device=first_dev)
        out_dev[g_idx_t, 1] = bonus_g.to(device=first_dev)

    # 2. Batched stochastic verification with exact q_probs rejection sampling
    if stoch_idx:
        s_dev = logits_list[stoch_idx[0]].device
        b_s = len(stoch_idx)
        s_kmax = max(len(drafts_list[idx]) for idx in stoch_idx)
        v_size = int(logits_list[stoch_idx[0]].shape[-1])
        logits_pad = torch.zeros((b_s, s_kmax + 1, v_size), dtype=torch.float32, device=s_dev)
        s_temps: list[float] = []
        s_top_ps: list[float] = []
        k_lens_s: list[int] = []

        for si, idx in enumerate(stoch_idx):
            k_i = len(drafts_list[idx])
            k_lens_s.append(k_i)
            s_temps.append(float(temperatures[idx]))
            s_top_ps.append(float(top_ps[idx]))
            lg_i = logits_list[idx]
            if lg_i.ndim == 3:
                lg_i = lg_i[0]
            elif lg_i.ndim == 1:
                lg_i = lg_i.unsqueeze(0)
            lg_use = lg_i[: k_i + 1]
            if fsm_masks_list is not None and fsm_masks_list[idx] is not None:
                lg_use = _apply_fsm_masks_2d(lg_use, fsm_masks_list[idx])
            logits_pad[si, : k_i + 1, :] = lg_use.detach().to(device=s_dev, dtype=torch.float32)

        p_all = _logits_to_probs_batched(logits_pad, s_temps, s_top_ps)  # [B_s, s_kmax+1, V]
        if s_kmax == 0:
            n_acc_s = torch.zeros((b_s,), dtype=torch.int64, device=s_dev)
            bonus_dist = p_all[:, 0, :]
        else:
            draft_pad = [[0] * s_kmax for _ in range(b_s)]
            valid_pad = [[False] * s_kmax for _ in range(b_s)]
            for si, idx in enumerate(stoch_idx):
                for j, tok in enumerate(drafts_list[idx]):
                    draft_pad[si][j] = int(tok)
                    valid_pad[si][j] = True
            draft_t = torch.tensor(draft_pad, dtype=torch.int64, device=s_dev)
            valid_t = torch.tensor(valid_pad, dtype=torch.bool, device=s_dev)
            k_lens_t = torch.tensor(k_lens_s, dtype=torch.int64, device=s_dev)

            q_all = torch.zeros((b_s, s_kmax, v_size), dtype=torch.float32, device=s_dev)
            q_d = torch.ones((b_s, s_kmax), dtype=torch.float32, device=s_dev)

            for si, idx in enumerate(stoch_idx):
                k_i = k_lens_s[si]
                if k_i <= 0:
                    continue
                qp_raw = draft_probs_list[idx] if draft_probs_list is not None else None
                if qp_raw is None:
                    # Deterministic/greedy draft proposal: q_j = one_hot(d_j)
                    d_slice = draft_t[si, :k_i].unsqueeze(-1)
                    q_all[si, :k_i, :].scatter_(1, d_slice, 1.0)
                    q_d[si, :k_i] = 1.0
                elif isinstance(qp_raw, torch.Tensor) and qp_raw.ndim == 2:
                    qp_t = qp_raw[:k_i, :v_size].detach().to(device=s_dev, dtype=torch.float32)
                    q_all[si, :k_i, :] = qp_t
                    q_d[si, :k_i] = qp_t.gather(1, draft_t[si, :k_i].unsqueeze(-1)).squeeze(-1)
                else:
                    if isinstance(qp_raw, torch.Tensor):
                        qd_vec = qp_raw.reshape(-1)[:k_i].detach().to(device=s_dev, dtype=torch.float32)
                    else:
                        qd_vec = torch.tensor(
                            [float(x) for x in list(qp_raw)[:k_i]],
                            dtype=torch.float32,
                            device=s_dev,
                        )
                    qd_vec = qd_vec.clamp(0.0, 1.0)
                    q_d[si, :k_i] = qd_vec
                    q_all[si, :k_i, :].scatter_(1, draft_t[si, :k_i].unsqueeze(-1), qd_vec.unsqueeze(-1))

            p_d = p_all[:, :s_kmax, :].gather(2, draft_t.unsqueeze(-1)).squeeze(-1)
            acc_prob = torch.where(
                valid_t,
                (p_d / q_d.clamp_min(1e-12)).clamp(min=0.0, max=1.0),
                torch.zeros_like(p_d),
            )
            if rng is not None and s_dev.type != "cpu":
                u = torch.rand((b_s, s_kmax), dtype=torch.float32, generator=rng).to(device=s_dev)
            else:
                u = torch.rand((b_s, s_kmax), dtype=torch.float32, device=s_dev, generator=rng)
            accepted = (u < acc_prob) & valid_t
            prefix_ok = torch.cumprod(accepted.to(torch.int64), dim=1)
            n_acc_s = prefix_ok.sum(dim=1)

            gather_p_idx = n_acc_s.view(b_s, 1, 1).expand(b_s, 1, v_size)
            p_at = p_all.gather(1, gather_p_idx).squeeze(1)

            gather_q_idx = n_acc_s.clamp(max=s_kmax - 1).view(b_s, 1, 1).expand(b_s, 1, v_size)
            q_at = q_all.gather(1, gather_q_idx).squeeze(1)

            res = torch.clamp(p_at - q_at, min=0.0)
            res_sum = res.sum(dim=-1, keepdim=True)
            res_norm = torch.where(res_sum > 1e-12, res / res_sum.clamp_min(1e-12), p_at)
            all_acc_mask = (n_acc_s >= k_lens_t).unsqueeze(-1)
            bonus_dist = torch.where(all_acc_mask, p_at, res_norm)

        bonus_dist = bonus_dist.clamp_min(0.0)
        row_sums = bonus_dist.sum(dim=-1, keepdim=True)
        bonus_dist = torch.where(
            row_sums > 1e-12,
            bonus_dist / row_sums.clamp_min(1e-12),
            torch.full_like(bonus_dist, 1.0 / float(max(1, v_size))),
        )
        if rng is not None and s_dev.type != "cpu":
            bonus_s = torch.multinomial(bonus_dist.cpu(), 1, generator=rng).squeeze(1).to(device=s_dev)
        else:
            bonus_s = torch.multinomial(bonus_dist, 1, generator=rng).squeeze(1)

        s_idx_t = torch.tensor(stoch_idx, dtype=torch.int64, device=first_dev)
        out_dev[s_idx_t, 0] = n_acc_s.to(device=first_dev)
        out_dev[s_idx_t, 1] = bonus_s.to(device=first_dev)

    # Single batched host transfer for all slots in the step.
    rows = out_dev.detach().to(device="cpu").tolist()
    return [int(r[0]) for r in rows], [int(r[1]) for r in rows]


@dataclass
class AsyncOverlapState:
    """1-step-ahead optimistic CPU-GPU overlap state with post-verify fixup counters."""

    prepared_step: int = 0
    optimistic_anchors: dict[str, int] = field(default_factory=dict)
    optimistic_positions: dict[str, int] = field(default_factory=dict)
    optimistic_drafts: dict[str, tuple[list[int], list[float], Any]] = field(default_factory=dict)
    prefetched_prefix_tokens: dict[str, int] = field(default_factory=dict)
    overlap_steps: int = 0
    optimistic_hits: int = 0
    optimistic_fixups: int = 0

    def clear_slot(self, req_id: str) -> None:
        self.optimistic_anchors.pop(req_id, None)
        self.optimistic_positions.pop(req_id, None)
        self.optimistic_drafts.pop(req_id, None)
        self.prefetched_prefix_tokens.pop(req_id, None)

    def stats(self) -> dict[str, Any]:
        return {
            "prepared_step": self.prepared_step,
            "buffered_slots": len(self.optimistic_drafts),
            "overlap_steps": self.overlap_steps,
            "optimistic_hits": self.optimistic_hits,
            "optimistic_fixups": self.optimistic_fixups,
        }


# Dual batched telemetry (wall-clock total vs summed stream + TTFT/ITL p50/p99)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pct = max(0.0, min(100.0, float(q))) / 100.0
    pos = pct * float(len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - float(lo)
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass(slots=True)
class _ReqTiming:
    t_sent: float
    prompt_tokens: int
    t_first_token: float | None = None
    t_last_token: float | None = None
    completion_tokens: int = 0


class BatchTelemetry:
    """Dual batched serving telemetry tracking wall-clock and summed-stream tok/s plus TTFT/ITL."""

    def __init__(self, clock_fn: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._in_flight: dict[str, _ReqTiming] = {}
        self._t_first_sent: float | None = None
        self._t_last_done: float | None = None
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._summed_stream_tok_s: float = 0.0
        self._completed_requests: int = 0
        self._ttft_ms: list[float] = []
        self._itl_ms: list[float] = []
        self._spec_drafted: int = 0
        self._spec_accepted: int = 0
        self._verify_width_sum: int = 0
        self._verify_width_count: int = 0

    def reset(self) -> None:
        with self._lock:
            self._in_flight.clear()
            self._t_first_sent = None
            self._t_last_done = None
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._summed_stream_tok_s = 0.0
            self._completed_requests = 0
            self._ttft_ms.clear()
            self._itl_ms.clear()
            self._spec_drafted = 0
            self._spec_accepted = 0
            self._verify_width_sum = 0
            self._verify_width_count = 0

    def on_request_submit(
        self,
        req_id: str,
        prompt_tokens: int,
        now: float | None = None,
    ) -> None:
        t = float(self._clock() if now is None else now)
        with self._lock:
            self._in_flight[str(req_id)] = _ReqTiming(t_sent=t, prompt_tokens=int(prompt_tokens))
            if self._t_first_sent is None or t < self._t_first_sent:
                self._t_first_sent = t

    def on_token_emitted(self, req_id: str, now: float | None = None) -> None:
        t = float(self._clock() if now is None else now)
        with self._lock:
            rec = self._in_flight.get(str(req_id))
            if rec is None:
                return
            if rec.t_first_token is None:
                rec.t_first_token = t
                self._ttft_ms.append(max(0.0, (t - rec.t_sent) * 1000.0))
            elif rec.t_last_token is not None:
                self._itl_ms.append(max(0.0, (t - rec.t_last_token) * 1000.0))
            rec.t_last_token = t
            rec.completion_tokens += 1

    def on_request_complete(
        self,
        req_id: str,
        completion_tokens: int | None = None,
        now: float | None = None,
    ) -> None:
        t = float(self._clock() if now is None else now)
        with self._lock:
            rec = self._in_flight.pop(str(req_id), None)
            if rec is None:
                return
            comp = rec.completion_tokens if completion_tokens is None else int(completion_tokens)
            dur = max(1e-9, t - rec.t_sent)
            self._total_prompt_tokens += rec.prompt_tokens
            self._total_completion_tokens += comp
            self._summed_stream_tok_s += float(comp) / dur
            self._completed_requests += 1
            if self._t_last_done is None or t > self._t_last_done:
                self._t_last_done = t

    def on_spec_step(
        self,
        drafted: int,
        accepted: int,
        verify_widths: Sequence[int] = (),
    ) -> None:
        with self._lock:
            self._spec_drafted += max(0, int(drafted))
            self._spec_accepted += max(0, int(accepted))
            for w in verify_widths:
                self._verify_width_sum += int(w)
                self._verify_width_count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            wall_tok_s = 0.0
            if (
                self._t_first_sent is not None
                and self._t_last_done is not None
                and self._total_completion_tokens > 0
            ):
                wall_span = max(1e-9, self._t_last_done - self._t_first_sent)
                wall_tok_s = float(self._total_completion_tokens) / wall_span
            acc_rate = (
                float(self._spec_accepted) / float(self._spec_drafted)
                if self._spec_drafted > 0
                else 0.0
            )
            mean_w = (
                float(self._verify_width_sum) / float(self._verify_width_count)
                if self._verify_width_count > 0
                else 1.0
            )
            return {
                "wall_clock_total_tok_s": wall_tok_s,
                "summed_stream_tok_s": self._summed_stream_tok_s,
                "ttft_ms_p50": _percentile(self._ttft_ms, 50.0),
                "ttft_ms_p99": _percentile(self._ttft_ms, 99.0),
                "itl_ms_p50": _percentile(self._itl_ms, 50.0),
                "itl_ms_p99": _percentile(self._itl_ms, 99.0),
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "completed_requests": self._completed_requests,
                "in_flight_requests": len(self._in_flight),
                "spec_drafted_tokens": self._spec_drafted,
                "spec_accepted_tokens": self._spec_accepted,
                "spec_acceptance_rate": acc_rate,
                "mean_verify_width": mean_w,
            }

    def to_prometheus(self, extra_gauges: dict[str, float] | None = None) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP mate_wall_clock_total_tok_s Aggregate wall-clock completion throughput (tok/s)",
            "# TYPE mate_wall_clock_total_tok_s gauge",
            f"mate_wall_clock_total_tok_s {snap['wall_clock_total_tok_s']:.6f}",
            "# HELP mate_summed_stream_tok_s Sum of per-request stream throughputs (tok/s)",
            "# TYPE mate_summed_stream_tok_s gauge",
            f"mate_summed_stream_tok_s {snap['summed_stream_tok_s']:.6f}",
            "# HELP mate_ttft_ms_p50 Median time to first token in milliseconds",
            "# TYPE mate_ttft_ms_p50 gauge",
            f"mate_ttft_ms_p50 {snap['ttft_ms_p50']:.6f}",
            "# HELP mate_ttft_ms_p99 99th percentile time to first token in milliseconds",
            "# TYPE mate_ttft_ms_p99 gauge",
            f"mate_ttft_ms_p99 {snap['ttft_ms_p99']:.6f}",
            "# HELP mate_itl_ms_p50 Median inter-token latency in milliseconds",
            "# TYPE mate_itl_ms_p50 gauge",
            f"mate_itl_ms_p50 {snap['itl_ms_p50']:.6f}",
            "# HELP mate_itl_ms_p99 99th percentile inter-token latency in milliseconds",
            "# TYPE mate_itl_ms_p99 gauge",
            f"mate_itl_ms_p99 {snap['itl_ms_p99']:.6f}",
            "# HELP mate_completed_requests_total Completed inference requests",
            "# TYPE mate_completed_requests_total counter",
            f"mate_completed_requests_total {snap['completed_requests']}",
            "# HELP mate_in_flight_requests Currently in-flight requests",
            "# TYPE mate_in_flight_requests gauge",
            f"mate_in_flight_requests {snap['in_flight_requests']}",
            "# HELP mate_completion_tokens_total Total emitted completion tokens",
            "# TYPE mate_completion_tokens_total counter",
            f"mate_completion_tokens_total {snap['total_completion_tokens']}",
            "# HELP mate_spec_acceptance_rate Speculative token acceptance rate",
            "# TYPE mate_spec_acceptance_rate gauge",
            f"mate_spec_acceptance_rate {snap['spec_acceptance_rate']:.6f}",
            "# HELP mate_mean_verify_width Mean speculative verification width per slot",
            "# TYPE mate_mean_verify_width gauge",
            f"mate_mean_verify_width {snap['mean_verify_width']:.6f}",
        ]
        if extra_gauges:
            for k, v in sorted(extra_gauges.items()):
                lines.append(f"{k} {float(v):.6f}")
        return "\n".join(lines) + "\n"


# PDScope phase switcher + IsoMoE dual micro-batching hook


@dataclass(frozen=True, slots=True)
class PDScopeDecision:
    phase: str
    layer_major_stream: bool
    use_isomoe_microbatch: bool
    prefill_tokens: int
    decode_tokens: int
    decode_slots: int


class PDScopeController:
    """Phase-aware prefill/decode mode selector (PDScope).

    Switches cleanly between ``prefill_chunked`` (enabling layer-major weight
    streaming for offloaded prefill) and ``decode_batched`` (enabling IsoMoE
    dual micro-batching for B >= 16 MoE decode).
    """

    def __init__(
        self,
        *,
        prefill_dominance_ratio: float = 2.0,
        isomoe_min_batch: int = 16,
    ) -> None:
        self.prefill_dominance_ratio = max(0.1, float(prefill_dominance_ratio))
        self.isomoe_min_batch = max(2, int(isomoe_min_batch))
        self.prefill_steps: int = 0
        self.decode_steps: int = 0
        self.layer_major_steps: int = 0
        self.isomoe_steps: int = 0
        self.last_phase: str = "decode_batched"

    def select_phase(
        self,
        prefill_tokens: int,
        decode_tokens: int,
        decode_slots: int,
        *,
        is_offloaded: bool = False,
    ) -> PDScopeDecision:
        p_tok = max(0, int(prefill_tokens))
        d_tok = max(0, int(decode_tokens))
        d_slots = max(0, int(decode_slots))

        if p_tok > 0 and (d_tok == 0 or float(p_tok) >= self.prefill_dominance_ratio * float(d_tok)):
            phase = "prefill_chunked"
            layer_major = bool(is_offloaded)
            use_isomoe = False
            self.prefill_steps += 1
            if layer_major:
                self.layer_major_steps += 1
        else:
            phase = "decode_batched"
            layer_major = False
            use_isomoe = d_slots >= self.isomoe_min_batch
            self.decode_steps += 1
            if use_isomoe:
                self.isomoe_steps += 1

        self.last_phase = phase
        return PDScopeDecision(
            phase=phase,
            layer_major_stream=layer_major,
            use_isomoe_microbatch=use_isomoe,
            prefill_tokens=p_tok,
            decode_tokens=d_tok,
            decode_slots=d_slots,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "last_phase": self.last_phase,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "layer_major_steps": self.layer_major_steps,
            "isomoe_steps": self.isomoe_steps,
            "isomoe_min_batch": self.isomoe_min_batch,
        }


class IsoMoEMicroBatcher:
    """Dual micro-batching partitioner for B >= 16 MoE decode interleaving."""

    def __init__(self, min_batch_size: int = 16) -> None:
        self.min_batch_size = max(2, int(min_batch_size))
        self.dual_steps: int = 0
        self.single_steps: int = 0

    def split_dual_indices(
        self,
        n_items: int,
        weights: Sequence[int] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Partition [0 .. n_items - 1] into two balanced micro-batches."""
        n = int(n_items)
        if n <= 1:
            return list(range(n)), []
        if weights is None:
            mid = (n + 1) // 2
            return list(range(0, mid)), list(range(mid, n))

        order = sorted(range(n), key=lambda i: (-int(weights[i]), i))
        mb_a: list[int] = []
        mb_b: list[int] = []
        load_a = 0
        load_b = 0
        for idx in order:
            w = max(1, int(weights[idx]))
            if load_a <= load_b:
                mb_a.append(idx)
                load_a += w
            else:
                mb_b.append(idx)
                load_b += w
        mb_a.sort()
        mb_b.sort()
        return mb_a, mb_b

    def execute(
        self,
        n_items: int,
        exec_indices_fn: Callable[[list[int]], list[Any]],
        *,
        weights: Sequence[int] | None = None,
        enable_dual: bool = True,
        hook: Callable[[list[int], list[int], Callable[[list[int]], list[Any]]], tuple[list[Any], list[Any]]] | None = None,
    ) -> list[Any]:
        """Run single batch or dual micro-batches and restore outputs in exact original order."""
        n = int(n_items)
        if n == 0:
            return []
        if not enable_dual or n < self.min_batch_size:
            self.single_steps += 1
            return exec_indices_fn(list(range(n)))

        idx_a, idx_b = self.split_dual_indices(n, weights=weights)
        if not idx_b:
            self.single_steps += 1
            return exec_indices_fn(idx_a)

        self.dual_steps += 1
        if hook is not None:
            out_a, out_b = hook(idx_a, idx_b, exec_indices_fn)
        else:
            out_a = exec_indices_fn(idx_a)
            out_b = exec_indices_fn(idx_b)

        merged: list[Any] = [None] * n
        for pos_i, orig_idx in enumerate(idx_a):
            merged[orig_idx] = out_a[pos_i]
        for pos_i, orig_idx in enumerate(idx_b):
            merged[orig_idx] = out_b[pos_i]
        return merged

    def stats(self) -> dict[str, Any]:
        return {
            "min_batch_size": self.min_batch_size,
            "dual_steps": self.dual_steps,
            "single_steps": self.single_steps,
        }


# QE_MEMP-style Memory-Pressure Watchdog (vram <-> pinned_ram KV tier balancing)


def migrate_kv_cache_tier(kv_cache: Any, target_tier: str) -> bool:
    """Move a SparseR4KVCache or tier-aware KV cache between 'vram' and 'pinned_ram'."""
    tier = str(target_tier)
    if tier not in ("vram", "pinned_ram"):
        raise ValueError(f"target_tier must be 'vram' or 'pinned_ram', got {target_tier!r}")
    if kv_cache is None:
        return False

    cur_tier = getattr(kv_cache, "kv_tier", None)
    if cur_tier == tier:
        return False

    if hasattr(kv_cache, "set_kv_tier") and callable(kv_cache.set_kv_tier):
        kv_cache.set_kv_tier(tier)
        return True

    # Direct tier migration for SparseR4KVCache / MLALatentFP4Cache pools.
    pool_attrs = (
        "k_pool_packed",
        "k_pool_scales",
        "v_pool_packed",
        "v_pool_scales",
        "c_pool_packed",
        "c_pool_scales",
        "k_pe_pool",
    )
    migrated_any = False
    target_dev = torch.device("cpu") if tier == "pinned_ram" else torch.device(getattr(kv_cache, "device", "cpu"))
    pin_mem = bool(tier == "pinned_ram" and torch.cuda.is_available())
    for attr in pool_attrs:
        tensors = getattr(kv_cache, attr, None)
        if not isinstance(tensors, list) or not tensors:
            continue
        moved: list[torch.Tensor] = []
        for t in tensors:
            if tier == "pinned_ram":
                t_cpu = t.detach().to(device="cpu").contiguous()
                if pin_mem:
                    t_cpu = t_cpu.pin_memory()
                moved.append(t_cpu)
            else:
                moved.append(t.detach().to(device=target_dev, non_blocking=(target_dev.type == "cuda")).contiguous())
        setattr(kv_cache, attr, moved)
        migrated_any = True

    if migrated_any:
        kv_cache.kv_tier = tier
        if tier == "pinned_ram" and hasattr(kv_cache, "_init_staging_slab"):
            if getattr(kv_cache, "_stage_k_packed", None) is None and getattr(kv_cache, "_stage_c_packed", None) is None:
                kv_cache._init_staging_slab(int(getattr(kv_cache, "max_staging_blocks", 64)))
        if hasattr(kv_cache, "supports_cuda_graph"):
            kv_cache.supports_cuda_graph = bool(
                tier == "vram" and getattr(kv_cache, "device", torch.device("cpu")).type == "cuda"
            )
        return True
    return False


@dataclass(slots=True)
class SlotTierState:
    slot_id: int
    kv_tier: str = "vram"
    vram_bytes: int = 0
    last_active_step: int = 0
    is_idle: bool = False
    kv_cache: Any = None


class MemoryPressureWatchdog:
    """QE_MEMP-style VRAM watchdog migrating cold/idle slots between 'vram' and 'pinned_ram'.

    Monitors real CUDA VRAM headroom (or an injectable ``vram_probe_fn`` / tracked
    slot footprint for deterministic 32 GB RTX 5090 and 22 GB Ada L4 enforcement),
    automatically demotes cold/idle slots to ``kv_tier='pinned_ram'`` above
    ``high_watermark``, throttles speculative draft width before OOM, and promotes
    slots back to ``kv_tier='vram'`` when pressure recedes below ``low_watermark``.
    """

    def __init__(
        self,
        *,
        total_vram_bytes: int | None = None,
        base_vram_bytes: int = 0,
        high_watermark: float = 0.85,
        critical_watermark: float = 0.92,
        low_watermark: float = 0.72,
        high_pressure_width_cap: int = 2,
        vram_probe_fn: Callable[[], tuple[int, int]] | None = None,
        on_tier_change: Callable[[int, str, str], None] | None = None,
    ) -> None:
        if not (0.0 < float(low_watermark) < float(high_watermark) < float(critical_watermark) <= 1.0):
            raise ValueError(
                "watermarks must satisfy 0 < low_watermark < high_watermark < critical_watermark <= 1"
            )
        if total_vram_bytes is None:
            if torch.cuda.is_available():
                _, tot = torch.cuda.mem_get_info()
                total_vram_bytes = int(tot)
            else:
                total_vram_bytes = 32 * (1024**3)
        self.total_vram_bytes = max(1, int(total_vram_bytes))
        self.base_vram_bytes = max(0, int(base_vram_bytes))
        self.high_watermark = float(high_watermark)
        self.critical_watermark = float(critical_watermark)
        self.low_watermark = float(low_watermark)
        self.high_pressure_width_cap = max(1, int(high_pressure_width_cap))
        self._vram_probe_fn = vram_probe_fn
        self._on_tier_change = on_tier_change

        self._lock = threading.Lock()
        self._slots: dict[int, SlotTierState] = {}
        self.draft_width_cap: int | None = None
        self.current_utilization: float = 0.0
        self.current_used_bytes: int = 0
        self.migrations_to_pinned_ram: int = 0
        self.migrations_to_vram: int = 0
        self.draft_throttle_events: int = 0
        self.oom_preventions: int = 0

    def register_slot(
        self,
        slot_id: int,
        *,
        vram_bytes: int = 0,
        kv_tier: str = "vram",
        kv_cache: Any = None,
        step_index: int = 0,
        is_idle: bool = False,
    ) -> None:
        if kv_tier not in ("vram", "pinned_ram"):
            raise ValueError(f"kv_tier must be 'vram' or 'pinned_ram', got {kv_tier!r}")
        with self._lock:
            self._slots[int(slot_id)] = SlotTierState(
                slot_id=int(slot_id),
                kv_tier=kv_tier,
                vram_bytes=max(0, int(vram_bytes)),
                last_active_step=int(step_index),
                is_idle=bool(is_idle),
                kv_cache=kv_cache,
            )

    def update_slot(
        self,
        slot_id: int,
        *,
        vram_bytes: int | None = None,
        step_index: int | None = None,
        is_idle: bool | None = None,
    ) -> None:
        with self._lock:
            rec = self._slots.get(int(slot_id))
            if rec is None:
                return
            if vram_bytes is not None:
                rec.vram_bytes = max(0, int(vram_bytes))
            if step_index is not None:
                rec.last_active_step = int(step_index)
            if is_idle is not None:
                rec.is_idle = bool(is_idle)

    def unregister_slot(self, slot_id: int) -> None:
        with self._lock:
            self._slots.pop(int(slot_id), None)

    def slot_tier(self, slot_id: int) -> str:
        with self._lock:
            rec = self._slots.get(int(slot_id))
            return rec.kv_tier if rec is not None else "vram"

    def _measure_vram(self) -> tuple[int, int]:
        if self._vram_probe_fn is not None:
            used, tot = self._vram_probe_fn()
            return max(0, int(used)), max(1, int(tot))
        if torch.cuda.is_available() and self.base_vram_bytes == 0 and not self._slots:
            free_b, tot_b = torch.cuda.mem_get_info()
            return max(0, int(tot_b) - int(free_b)), max(1, int(tot_b))
        slot_vram = sum(s.vram_bytes for s in self._slots.values() if s.kv_tier == "vram")
        return self.base_vram_bytes + slot_vram, self.total_vram_bytes

    def _apply_slot_tier(self, rec: SlotTierState, new_tier: str) -> None:
        old_tier = rec.kv_tier
        if old_tier == new_tier:
            return
        if rec.kv_cache is not None:
            migrate_kv_cache_tier(rec.kv_cache, new_tier)
        rec.kv_tier = new_tier
        if new_tier == "pinned_ram":
            self.migrations_to_pinned_ram += 1
        else:
            self.migrations_to_vram += 1
        if self._on_tier_change is not None:
            self._on_tier_change(rec.slot_id, old_tier, new_tier)

    def poll_and_adapt(self, step_index: int = 0) -> dict[str, Any]:
        """Inspect VRAM pressure, migrate slots between vram/pinned_ram, and adjust draft width cap."""
        del step_index
        demoted: list[int] = []
        promoted: list[int] = []
        with self._lock:
            used_b, tot_b = self._measure_vram()
            self.total_vram_bytes = tot_b
            util = float(used_b) / float(tot_b)

            if util >= self.high_watermark:
                # Prioritize idle slots first, then least-recently-active slots, then largest VRAM.
                vram_candidates = sorted(
                    (s for s in self._slots.values() if s.kv_tier == "vram"),
                    key=lambda s: (0 if s.is_idle else 1, s.last_active_step, -s.vram_bytes, s.slot_id),
                )
                target_ratio = self.low_watermark + 0.5 * (self.high_watermark - self.low_watermark)
                target_bytes = int(target_ratio * float(tot_b))
                freed_this_poll = 0
                for cand in vram_candidates:
                    eff_used = max(0, used_b - freed_this_poll)
                    if eff_used <= target_bytes:
                        break
                    self._apply_slot_tier(cand, "pinned_ram")
                    demoted.append(cand.slot_id)
                    freed_this_poll += cand.vram_bytes
                    if self._vram_probe_fn is not None:
                        used_b, tot_b = self._measure_vram()
                        freed_this_poll = 0

                if self._vram_probe_fn is None:
                    used_b, tot_b = self._measure_vram()
                else:
                    used_b = max(0, used_b - freed_this_poll)
                util = float(used_b) / float(tot_b)

                if util >= self.critical_watermark:
                    self.draft_width_cap = 1
                    self.draft_throttle_events += 1
                    self.oom_preventions += 1
                elif util >= self.high_watermark:
                    self.draft_width_cap = self.high_pressure_width_cap
                    self.draft_throttle_events += 1
                else:
                    if demoted:
                        self.oom_preventions += 1
                    self.draft_width_cap = self.high_pressure_width_cap if demoted else None
            elif util <= self.low_watermark:
                self.draft_width_cap = None
                # Promote hottest active pinned_ram slots back into VRAM while staying below high_watermark.
                ram_candidates = sorted(
                    (s for s in self._slots.values() if s.kv_tier == "pinned_ram"),
                    key=lambda s: (0 if not s.is_idle else 1, -s.last_active_step, s.vram_bytes, s.slot_id),
                )
                max_bytes = int((self.high_watermark - 0.02) * float(tot_b))
                added_this_poll = 0
                for cand in ram_candidates:
                    eff_used = used_b + added_this_poll
                    if (eff_used + cand.vram_bytes) > max_bytes:
                        continue
                    self._apply_slot_tier(cand, "vram")
                    promoted.append(cand.slot_id)
                    added_this_poll += cand.vram_bytes
                    if self._vram_probe_fn is not None:
                        used_b, tot_b = self._measure_vram()
                        added_this_poll = 0

                if self._vram_probe_fn is None:
                    used_b, tot_b = self._measure_vram()
                else:
                    used_b = used_b + added_this_poll
                util = float(used_b) / float(tot_b)

            self.current_used_bytes = used_b
            self.current_utilization = util
            return {
                "used_bytes": used_b,
                "total_bytes": tot_b,
                "utilization": util,
                "draft_width_cap": self.draft_width_cap,
                "demoted_slots": demoted,
                "promoted_slots": promoted,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            vram_slots = sum(1 for s in self._slots.values() if s.kv_tier == "vram")
            ram_slots = sum(1 for s in self._slots.values() if s.kv_tier == "pinned_ram")
            return {
                "total_vram_bytes": self.total_vram_bytes,
                "current_used_bytes": self.current_used_bytes,
                "current_utilization": self.current_utilization,
                "high_watermark": self.high_watermark,
                "critical_watermark": self.critical_watermark,
                "low_watermark": self.low_watermark,
                "draft_width_cap": self.draft_width_cap,
                "vram_slots": vram_slots,
                "pinned_ram_slots": ram_slots,
                "migrations_to_pinned_ram": self.migrations_to_pinned_ram,
                "migrations_to_vram": self.migrations_to_vram,
                "draft_throttle_events": self.draft_throttle_events,
                "oom_preventions": self.oom_preventions,
            }


# ForeSpark Work-Conserving Joint Draft+Verify Continuous Batching Scheduler


class ForeSparkBatchScheduler(ContinuousBatchScheduler):
    """ForeSpark B=64+ work-conserving joint chunked-prefill + ragged draft+verify scheduler.

    Extends ContinuousBatchScheduler with:
      - Work-conserving slot reuse across up to ``max_batch_size`` (64+) concurrent slots.
      - Chunked prefill interleaved in the same ragged step as decode/verify (zero prefill stalls).
      - Vectorized non-blocking batched verification (greedy prefix match + exact stochastic
        rejection sampling using real draft q_probs) with a single host transfer per step.
      - Optional 1-step-ahead async CPU-GPU overlap with post-verify position/KV fixup.
      - EAGLE-4 / TableTune dynamic width control with true k=0 off-switch (skipping draft
        forward and draft KV updates when k == 0), measured-cost D-Cut cross-request causal
        pruning, and clean-room WCS concave-envelope pre-draft sizing.
      - PDScope phase-aware prefill/decode selection and IsoMoE dual micro-batching for B >= 16.
      - QE_MEMP-style MemoryPressureWatchdog for automatic vram <-> pinned_ram KV tier balancing.
      - Dual batched telemetry (wall-clock total + summed stream tok/s, TTFT/ITL p50/p99).
      - Zero-overhead structured output FSM logit masking (Mojo cpu_fsm_mask_logits + PyTorch fallback).
    """

    def __init__(
        self,
        *,
        model: Any = None,
        tokenizer: Any = None,
        backend: Any | None = None,
        make_kv_cache: Callable[[], Any] | None = None,
        batch_step_fn: Callable[[list[_ActiveSlot], torch.Tensor], torch.Tensor] | None = None,
        ragged_step_fn: Callable[[list[_ActiveSlot], list[list[int]], list[list[int]]], list[torch.Tensor]] | None = None,
        draft_fn: Callable[[_ActiveSlot, int], Any] | None = None,
        draft_kv_update_fn: Callable[[_ActiveSlot, list[int]], None] | None = None,
        accept_curve_fn: Callable[[_ActiveSlot, int], Sequence[float]] | None = None,
        max_batch_size: int = 64,
        prefill_chunk_size: int = 256,
        max_tokens_per_step: int = 2048,
        enable_speculation: bool = True,
        confidence_threshold: float = 0.50,
        min_spec_width: int = 1,
        batch_spec_threshold: float = 0.0,
        batch_spec_min: int = 1,
        eagle4_controller: Eagle4WidthController | None = None,
        cost_model: StepCostModel | None = None,
        enable_dcut: bool = False,
        dcut_ratios: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
        dcut_shifted_causal: bool = False,
        enable_wcs_predraft: bool = False,
        enable_async_overlap: bool = False,
        verify_rng: torch.Generator | None = None,
        pdscope: PDScopeController | None = None,
        isomoe: IsoMoEMicroBatcher | None = None,
        isomoe_microbatch_hook: Callable[..., Any] | None = None,
        is_offloaded: bool = False,
        memory_watchdog: MemoryPressureWatchdog | None = None,
        telemetry: BatchTelemetry | None = None,
        slot_vram_bytes: int = 0,
        prefix_cache: RadixPrefixCache | None = None,
        basin: BasinAdmissionController | None = None,
        auto_start: bool = True,
        s2_moe_controller: S2MoEAdaptiveSpecController | None = None,
    ) -> None:
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            backend=backend,
            make_kv_cache=make_kv_cache,
            batch_step_fn=batch_step_fn,
            max_batch_size=max_batch_size,
            prefix_cache=prefix_cache,
            basin=basin,
            auto_start=auto_start,
        )
        self._ragged_step_fn = ragged_step_fn
        self._draft_fn = draft_fn
        self._draft_kv_update_fn = draft_kv_update_fn
        self._accept_curve_fn = accept_curve_fn
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))
        self.max_tokens_per_step = max(self.prefill_chunk_size, int(max_tokens_per_step))
        self.enable_speculation = bool(enable_speculation)
        self.confidence_threshold = float(confidence_threshold)
        self.min_spec_width = max(1, int(min_spec_width))
        self.batch_spec_threshold = float(batch_spec_threshold)
        self.batch_spec_min = max(1, int(batch_spec_min))
        from .speculative import AdaptiveDraftGate

        self.adaptive_gate = AdaptiveDraftGate(
            threshold=self.batch_spec_threshold,
            min_tokens=self.batch_spec_min,
        )
        self.cost_model = cost_model or (
            eagle4_controller.cost_model if (eagle4_controller is not None and eagle4_controller.cost_model is not None) else StepCostModel()
        )
        self.eagle4 = eagle4_controller or Eagle4WidthController()
        self.s2_moe_controller = s2_moe_controller
        self.enable_dcut = bool(enable_dcut)
        self.dcut_ratios = tuple(float(r) for r in dcut_ratios)
        self.dcut_shifted_causal = bool(dcut_shifted_causal)
        self.enable_wcs_predraft = bool(enable_wcs_predraft)
        self.enable_async_overlap = bool(enable_async_overlap)
        self._verify_rng = verify_rng
        self.pdscope = pdscope or PDScopeController()
        self.isomoe = isomoe or IsoMoEMicroBatcher(min_batch_size=self.pdscope.isomoe_min_batch)
        self._isomoe_hook = isomoe_microbatch_hook
        self.is_offloaded = bool(is_offloaded)
        self.memory_watchdog = memory_watchdog or MemoryPressureWatchdog()
        self.telemetry = telemetry or BatchTelemetry()
        self._default_slot_vram_bytes = max(0, int(slot_vram_bytes))

        self._free_slot_ids: list[int] = list(range(self.max_batch_size))
        heapq.heapify(self._free_slot_ids)
        self.slot_reuses: int = 0
        self._allocated_once: set[int] = set()
        self.chunked_prefill_steps: int = 0
        self.mixed_prefill_decode_steps: int = 0
        self.draft_kv_skipped_slots: int = 0
        self.draft_kv_updated_slots: int = 0
        self.last_dcut: DCutAllocation | None = None
        self.last_wcs: WCSPreDraftPlan | None = None
        self.async_overlap = AsyncOverlapState()
        self.last_plan: Eagle4SpecPlan = Eagle4SpecPlan("greedy_m1", 1, 0, "init")
        self.last_decision: PDScopeDecision = PDScopeDecision(
            "decode_batched", False, False, 0, 0, 0
        )
        self._backend_supports_logit_modes: bool = False
        if self.backend is not None and hasattr(self.backend, "decode_batch_ragged"):
            try:
                sig = inspect.signature(self.backend.decode_batch_ragged)
                self._backend_supports_logit_modes = "logit_modes" in sig.parameters
            except (TypeError, ValueError):
                self._backend_supports_logit_modes = False

    def _on_slot_submitted(self, slot: _ActiveSlot) -> None:
        self.telemetry.on_request_submit(slot.req_id, len(slot.prompt_ids), now=slot.t_sent)

    def _can_use_ragged_path(self) -> bool:
        return bool(
            self._ragged_step_fn is not None
            or (self.backend is not None and hasattr(self.backend, "decode_batch_ragged"))
        )

    def _alloc_slot_id(self) -> int:
        if self._free_slot_ids:
            sid = heapq.heappop(self._free_slot_ids)
            if sid in self._allocated_once:
                self.slot_reuses += 1
            else:
                self._allocated_once.add(sid)
            return sid
        # Expand dynamically if max_batch_size > initial pool
        sid = len(self._allocated_once)
        self._allocated_once.add(sid)
        return sid

    def _release_slot_id(self, slot_id: int) -> None:
        if slot_id >= 0:
            heapq.heappush(self._free_slot_ids, int(slot_id))
            self.memory_watchdog.unregister_slot(int(slot_id))
            if self.backend is not None and hasattr(self.backend, "free_slot"):
                try:
                    self.backend.free_slot(int(slot_id))
                except Exception:
                    pass

    def _admit_from_waiting(self) -> None:
        single_stream_backend = (
            self.backend is not None
            and self._batch_step_fn is None
            and not self._can_use_ragged_path()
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
                    self.telemetry.on_request_complete(cand.req_id, completion_tokens=0)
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
                    cand.cached_tokens = pinned.matched_tokens
                    cand.pinned_leaf = pinned.leaf
                    cand.t0 = time.perf_counter()
                    cand.slot_id = self._alloc_slot_id()
                    cand.last_active_step = self.total_steps
                    self.memory_watchdog.register_slot(
                        cand.slot_id,
                        vram_bytes=self._default_slot_vram_bytes,
                        kv_tier=cand.kv_tier,
                        kv_cache=cand.kv_cache,
                        step_index=self.total_steps,
                        is_idle=False,
                    )
                    self._active.append(cand)
                else:
                    deferred_back.append(cand)

            for cand in reversed(deferred_back):
                self._waiting.appendleft(cand)

    def _emit_token(self, slot: _ActiveSlot, next_id: int) -> bool:
        prev_len = len(slot.generated_ids)
        done = super()._emit_token(slot, next_id)
        if len(slot.generated_ids) > prev_len:
            self.telemetry.on_token_emitted(slot.req_id)
            if slot.fsm is not None and hasattr(slot.fsm, "advance"):
                slot.fsm.advance(next_id)
        return done

    def _finalize_slot(self, slot: _ActiveSlot, error: BaseException | None = None) -> None:
        try:
            self.async_overlap.clear_slot(slot.req_id)
            self.telemetry.on_request_complete(
                slot.req_id, completion_tokens=len(slot.generated_ids)
            )
            super()._finalize_slot(slot, error=error)
        finally:
            self._release_slot_id(slot.slot_id)
            slot.slot_id = -1

    def _sample_with_fsm(self, slot: _ActiveSlot, logits_1d: torch.Tensor) -> int:
        if slot.injected_token_queue:
            return int(slot.injected_token_queue.popleft())
        l_use = _apply_slot_logit_processors(slot, logits_1d)
        return _call_sample_next_token(
            l_use,
            slot.temperature,
            slot.top_p,
            min_p=slot.min_p,
            top_k=slot.top_k,
            seed=slot.seed,
            rng=slot.rng,
            repetition_penalty=slot.repetition_penalty,
            presence_penalty=slot.presence_penalty,
            frequency_penalty=slot.frequency_penalty,
            token_history=slot.generated_ids,
        )

    def _build_fsm_masks_for_slot(
        self,
        slot: _ActiveSlot,
        drafts: Sequence[int],
        vocab_size: int,
    ) -> list[np.ndarray] | None:
        if slot.fsm is None or not hasattr(slot.fsm, "allowed_bitset"):
            return None
        fsm_snap = slot.fsm.snapshot() if hasattr(slot.fsm, "snapshot") else None
        masks: list[np.ndarray] = []
        try:
            for d_tok in drafts:
                masks.append(slot.fsm.allowed_bitset(vocab_size))
                if hasattr(slot.fsm, "advance"):
                    slot.fsm.advance(int(d_tok))
            masks.append(slot.fsm.allowed_bitset(vocab_size))
        finally:
            if fsm_snap is not None and hasattr(slot.fsm, "restore"):
                slot.fsm.restore(fsm_snap)
        return masks

    def _unpack_draft_result(
        self,
        raw_res: Any,
        max_draft: int,
        stochastic: bool,
    ) -> tuple[list[int], list[float], Any]:
        q_probs: Any = None
        if isinstance(raw_res, tuple) and len(raw_res) == 3:
            raw_drafts, raw_confs, q_probs = raw_res
        else:
            raw_drafts, raw_confs = raw_res
        drafts = [int(t) for t in raw_drafts][:max_draft]
        if not drafts:
            return [], [], None
        k_len = len(drafts)
        if isinstance(q_probs, torch.Tensor):
            q_probs = q_probs[:k_len]
        elif q_probs is not None:
            q_probs = list(q_probs)[:k_len]

        if raw_confs is None:
            if q_probs is not None:
                confs = compute_causal_confidence(q_probs, stochastic=stochastic)
            else:
                confs = [0.85] * k_len
        else:
            confs = [float(c) for c in raw_confs][:k_len]
            if len(confs) < k_len:
                confs.extend([0.85] * (k_len - len(confs)))
        return drafts, confs, q_probs

    def _propose_raw_for_slot(
        self,
        slot: _ActiveSlot,
        max_draft: int,
    ) -> tuple[list[int], list[float], Any]:
        """Generate raw (drafts, causal_confs, q_probs) for a slot with scheduled k > 0.

        Strictly skips draft_fn and draft_kv_update_fn when max_draft <= 0 (TableTune k=0).
        """
        if max_draft <= 0:
            slot.draft_k_scheduled = 0
            slot.last_q_probs = None
            self.draft_kv_skipped_slots += 1
            return [], [], None

        slot.draft_k_scheduled = int(max_draft)
        if self.enable_async_overlap:
            cached = self.async_overlap.optimistic_drafts.get(slot.req_id)
            if (
                cached is not None
                and self.async_overlap.optimistic_anchors.get(slot.req_id) == slot.last_token_id
                and self.async_overlap.optimistic_positions.get(slot.req_id) == slot.pos
            ):
                c_drafts, c_confs, c_q = cached
                self.async_overlap.optimistic_drafts.pop(slot.req_id, None)
                drafts = list(c_drafts)[:max_draft]
                confs = list(c_confs)[: len(drafts)]
                q_probs = c_q[: len(drafts)] if isinstance(c_q, torch.Tensor) else (
                    list(c_q)[: len(drafts)] if c_q is not None else None
                )
                slot.last_q_probs = q_probs
                if drafts and self._draft_kv_update_fn is not None:
                    self._draft_kv_update_fn(slot, drafts)
                    self.draft_kv_updated_slots += 1
                return drafts, confs, q_probs

        if self._draft_fn is not None:
            raw_res = self._draft_fn(slot, max_draft)
            drafts, confs, q_probs = self._unpack_draft_result(
                raw_res, max_draft, stochastic=(slot.temperature > 0.0)
            )
        else:
            history = slot.prompt_ids + slot.generated_ids
            drafts = propose_suffix_draft(history, max_draft=max_draft)
            confs = [0.90] * len(drafts)
            q_probs = None

        slot.last_q_probs = q_probs
        if drafts and self._draft_kv_update_fn is not None:
            self._draft_kv_update_fn(slot, drafts)
            self.draft_kv_updated_slots += 1
        return drafts, confs, q_probs

    def _propose_for_slot(
        self,
        slot: _ActiveSlot,
        plan: Eagle4SpecPlan,
        active_slots: int,
    ) -> list[int]:
        if not self.enable_speculation or plan.max_verify_width <= 1:
            slot.draft_k_scheduled = 0
            slot.last_q_probs = None
            self.draft_kv_skipped_slots += 1
            return []
        remaining_after_anchor = slot.max_tokens - len(slot.generated_ids) - 1
        if remaining_after_anchor <= 0:
            slot.draft_k_scheduled = 0
            slot.last_q_probs = None
            self.draft_kv_skipped_slots += 1
            return []
        max_draft = min(plan.max_draft_tokens, remaining_after_anchor)
        if max_draft <= 0:
            slot.draft_k_scheduled = 0
            slot.last_q_probs = None
            self.draft_kv_skipped_slots += 1
            return []

        drafts, confs, q_probs = self._propose_raw_for_slot(slot, max_draft)
        if not drafts:
            return []

        keep_k = compute_ragged_draft_width(
            confs,
            active_slots=active_slots,
            max_slots=self.max_batch_size,
            base_verify_width=plan.max_verify_width,
            confidence_threshold=self.confidence_threshold,
            min_spec_width=self.min_spec_width,
        )
        if self.adaptive_gate.enabled:
            if isinstance(q_probs, torch.Tensor) and q_probs.ndim >= 2:
                top1_probs = [float(v) for v in q_probs.max(dim=-1).values.tolist()]
            elif isinstance(q_probs, torch.Tensor) and q_probs.ndim == 1:
                top1_probs = [float(v) for v in q_probs.tolist()]
            else:
                top1_probs = confs
            gate_k = self.adaptive_gate.effective_length(top1_probs, max_k=len(drafts))
            keep_k = min(keep_k, gate_k)
        if keep_k < len(drafts):
            drafts = drafts[:keep_k]
            if isinstance(q_probs, torch.Tensor):
                slot.last_q_probs = q_probs[:keep_k]
            elif q_probs is not None:
                slot.last_q_probs = list(q_probs)[:keep_k]
        return drafts

    def _verify_slot_logits(
        self,
        slot: _ActiveSlot,
        logits_2d: torch.Tensor,
        drafts: list[int],
        draft_probs: torch.Tensor | Sequence[float] | None = None,
    ) -> tuple[int, int]:
        """Losslessly verify draft tokens against [1 + K, V] target logits (vectorized).

        Returns ``(n_accepted, bonus_token_id)`` using ``verify_batch_vectorized``
        with zero per-token ``.item()`` host sync loops and exact stochastic
        rejection sampling when ``draft_probs`` is provided.
        """
        vocab_size = int(logits_2d.shape[-1])
        fsm_masks = self._build_fsm_masks_for_slot(slot, drafts, vocab_size)
        n_acc_list, bonus_list = verify_batch_vectorized(
            [logits_2d],
            [drafts],
            [slot.temperature],
            [slot.top_p],
            draft_probs_list=[draft_probs],
            fsm_masks_list=[fsm_masks],
            rng=self._verify_rng,
        )
        return n_acc_list[0], bonus_list[0]

    def _prepare_async_overlap_step(
        self,
        step_slots: list[_ActiveSlot],
        step_kinds: list[str],
        step_drafts: list[list[int]],
        plan: Eagle4SpecPlan,
    ) -> dict[str, tuple[int, int, tuple[list[int], list[float], Any]]]:
        """CPU background prep for step N+1 while GPU target verify executes step N."""
        prepared: dict[str, tuple[int, int, tuple[list[int], list[float], Any]]] = {}
        # 1) Read-only prefix-cache prefetch for waiting candidates
        with self._lock:
            wait_snap = list(self._waiting)[:8]
        for cand in wait_snap:
            m = self.prefix_cache.match_prefix(
                cand.prompt_ids, cand.provenance, pin=False, record_stats=False
            )
            self.async_overlap.prefetched_prefix_tokens[cand.req_id] = m.matched_tokens

        # 2) Optimistic next-step suffix draft prep (assuming full acceptance of current drafts)
        max_k = max(0, plan.max_draft_tokens)
        if not self.enable_speculation or max_k <= 0 or self._draft_fn is not None:
            return prepared

        for slot, kind, drafts in zip(step_slots, step_kinds, step_drafts):
            if kind != "verify" or not drafts:
                continue
            rem_next = slot.max_tokens - (len(slot.generated_ids) + len(drafts) + 1) - 1
            k_next = min(max_k, rem_next)
            if k_next <= 0:
                continue
            opt_pos = slot.pos + 1 + len(drafts)
            opt_anchor = int(drafts[-1])
            opt_hist = slot.prompt_ids + slot.generated_ids + list(drafts)
            next_drafts = propose_suffix_draft(opt_hist, max_draft=k_next)
            if next_drafts:
                prepared[slot.req_id] = (
                    opt_anchor,
                    opt_pos,
                    (next_drafts, [0.90] * len(next_drafts), None),
                )
        return prepared

    def _fixup_async_overlap_state(
        self,
        prepared: dict[str, tuple[int, int, tuple[list[int], list[float], Any]]],
        verified_slots: list[_ActiveSlot],
        step_num: int,
    ) -> None:
        """Reconcile optimistic step N+1 metadata against true post-verify (anchor, pos)."""
        self.async_overlap.prepared_step = step_num
        self.async_overlap.overlap_steps += 1
        for slot in verified_slots:
            rec = prepared.get(slot.req_id)
            if rec is None:
                self.async_overlap.clear_slot(slot.req_id)
                continue
            opt_anchor, opt_pos, payload = rec
            if slot.pos == opt_pos and slot.last_token_id == opt_anchor:
                self.async_overlap.optimistic_anchors[slot.req_id] = opt_anchor
                self.async_overlap.optimistic_positions[slot.req_id] = opt_pos
                self.async_overlap.optimistic_drafts[slot.req_id] = payload
                self.async_overlap.optimistic_hits += 1
            else:
                self.async_overlap.clear_slot(slot.req_id)
                self.async_overlap.optimistic_fixups += 1

    def _exec_ragged_subset(
        self,
        slots: list[_ActiveSlot],
        token_batches: list[list[int]],
        pos_batches: list[list[int]],
        logit_modes: list[str] | None = None,
    ) -> list[torch.Tensor]:
        if self._ragged_step_fn is not None:
            with torch.no_grad():
                return self._ragged_step_fn(slots, token_batches, pos_batches)
        assert self.backend is not None and hasattr(self.backend, "decode_batch_ragged")
        slot_ids = [s.slot_id for s in slots]
        with torch.no_grad():
            if logit_modes is not None and self._backend_supports_logit_modes:
                return self.backend.decode_batch_ragged(
                    slot_ids, token_batches, pos_batches, logit_modes=logit_modes
                )
            return self.backend.decode_batch_ragged(slot_ids, token_batches, pos_batches)

    def step(self) -> int:
        """Execute one ForeSpark work-conserving joint prefill + ragged verify/decode iteration."""
        self.memory_watchdog.poll_and_adapt(step_index=self.total_steps)
        if not self._can_use_ragged_path():
            return super().step()

        self._admit_from_waiting()
        with self._lock:
            active_snapshot = list(self._active)
        if not active_snapshot:
            return 0

        self.total_steps += 1
        self.peak_batch_size = max(self.peak_batch_size, len(active_snapshot))

        finished: list[tuple[_ActiveSlot, BaseException | None]] = []
        live_slots: list[_ActiveSlot] = []
        for slot in active_snapshot:
            if slot.handle.is_cancelled:
                finished.append((slot, None))
            else:
                slot.kv_tier = self.memory_watchdog.slot_tier(slot.slot_id)
                live_slots.append(slot)

        if live_slots:
            decode_slots = [s for s in live_slots if s.prefilled]
            prefill_slots = [s for s in live_slots if not s.prefilled]
            active_count = len(live_slots)

            plan = self.eagle4.plan_for_batch(
                max(1, len(decode_slots) if decode_slots else active_count),
                pressure_width_cap=self.memory_watchdog.draft_width_cap,
                step_index=self.total_steps,
            )
            self.last_plan = plan

            step_slots: list[_ActiveSlot] = []
            step_toks: list[list[int]] = []
            step_pos: list[list[int]] = []
            step_kinds: list[str] = []
            step_drafts: list[list[int]] = []
            step_q_probs: list[Any] = []
            step_logit_modes: list[str] = []

            token_budget = self.max_tokens_per_step
            decode_tok_count = 0
            prefill_tok_count = 0

            # 1) Schedule all decode/verify slots first so decode ITL never stalls behind prefill.
            #    Optional WCS concave-envelope pre-draft sizing chooses per-slot draft depth k_i
            #    before drafting; k_i == 0 activates TableTune true off-switch (zero draft KV work).
            scheduled_ks: list[int] = []
            if decode_slots:
                if not self.enable_speculation or plan.max_verify_width <= 1:
                    scheduled_ks = [0] * len(decode_slots)
                elif self.enable_wcs_predraft:
                    curves: list[list[float]] = []
                    per_slot_cap: list[int] = []
                    for slot in decode_slots:
                        rem_after = max(0, slot.max_tokens - len(slot.generated_ids) - 1)
                        cap_i = min(plan.max_draft_tokens, rem_after)
                        per_slot_cap.append(cap_i)
                        if cap_i <= 0:
                            curves.append([1.0])
                        elif self._accept_curve_fn is not None:
                            curves.append([float(v) for v in self._accept_curve_fn(slot, cap_i)])
                        else:
                            curves.append(self.eagle4.expected_tokens_curve(cap_i))
                    wcs_plan = wcs_concave_envelope_sizing(
                        curves,
                        cost_model=self.cost_model,
                        max_total_drafts=max(0, token_budget - len(decode_slots)),
                    )
                    self.last_wcs = wcs_plan
                    scheduled_ks = [
                        min(per_slot_cap[i], wcs_plan.draft_lengths[i])
                        for i in range(len(decode_slots))
                    ]
                else:
                    for slot in decode_slots:
                        rem_after = max(0, slot.max_tokens - len(slot.generated_ids) - 1)
                        scheduled_ks.append(min(plan.max_draft_tokens, rem_after))

            raw_drafts_list: list[list[int]] = []
            raw_confs_list: list[list[float]] = []
            raw_qprobs_list: list[Any] = []

            for slot, sched_k in zip(decode_slots, scheduled_ks):
                if sched_k <= 0:
                    slot.draft_k_scheduled = 0
                    slot.last_q_probs = None
                    self.draft_kv_skipped_slots += 1
                    raw_drafts_list.append([])
                    raw_confs_list.append([])
                    raw_qprobs_list.append(None)
                else:
                    d_i, c_i, q_i = self._propose_raw_for_slot(slot, sched_k)
                    raw_drafts_list.append(d_i)
                    raw_confs_list.append(c_i)
                    raw_qprobs_list.append(q_i)

            # Apply either measured-cost D-Cut cross-request causal pruning or per-slot confidence gating.
            kept_widths: list[int] = []
            if decode_slots:
                if self.enable_dcut and any(raw_drafts_list):
                    dcut_alloc = dcut_select_ragged_widths(
                        raw_confs_list,
                        cost_model=self.cost_model,
                        ratios=self.dcut_ratios,
                        max_tokens_budget=token_budget,
                        shifted_causal=self.dcut_shifted_causal,
                        allow_zero_budget=True,
                    )
                    self.last_dcut = dcut_alloc
                    kept_widths = dcut_alloc.widths
                else:
                    for c_i in raw_confs_list:
                        if not c_i:
                            kept_widths.append(0)
                        elif self.enable_wcs_predraft:
                            kept_widths.append(len(c_i))
                        else:
                            kept_widths.append(
                                compute_ragged_draft_width(
                                    c_i,
                                    active_slots=active_count,
                                    max_slots=self.max_batch_size,
                                    base_verify_width=plan.max_verify_width,
                                    confidence_threshold=self.confidence_threshold,
                                    min_spec_width=self.min_spec_width,
                                )
                            )

            for idx, slot in enumerate(decode_slots):
                keep_k = kept_widths[idx]
                drafts = raw_drafts_list[idx][:keep_k]
                q_i = raw_qprobs_list[idx]
                if q_i is not None:
                    q_i = q_i[: len(drafts)] if isinstance(q_i, torch.Tensor) else list(q_i)[: len(drafts)]
                toks = [slot.last_token_id] + drafts
                if len(toks) > token_budget and token_budget >= 1:
                    drafts = drafts[: max(0, token_budget - 1)]
                    if q_i is not None:
                        q_i = q_i[: len(drafts)] if isinstance(q_i, torch.Tensor) else list(q_i)[: len(drafts)]
                    toks = [slot.last_token_id] + drafts
                slot.last_q_probs = q_i
                pos_list = [slot.pos + j for j in range(len(toks))]
                slot.last_verify_width = len(toks)
                slot.verify_width_history.append(len(toks))
                slot.last_active_step = self.total_steps
                self.memory_watchdog.update_slot(slot.slot_id, step_index=self.total_steps, is_idle=False)

                step_slots.append(slot)
                step_toks.append(toks)
                step_pos.append(pos_list)
                step_kinds.append("verify" if drafts else "decode")
                step_drafts.append(drafts)
                step_q_probs.append(q_i)
                step_logit_modes.append("all" if drafts else "last")
                decode_tok_count += len(toks)
                token_budget = max(0, token_budget - len(toks))

            # 2) Interleave chunked prefill slices in the exact same step (zero single-request stall).
            for slot in prefill_slots:
                rem = len(slot.prompt_ids) - slot.prefill_offset
                if rem <= 0:
                    slot.prefilled = True
                    continue
                if token_budget <= 0 and step_slots:
                    break
                take = min(rem, self.prefill_chunk_size, max(1, token_budget))
                chunk = slot.prompt_ids[slot.prefill_offset : slot.prefill_offset + take]
                pos_list = list(range(slot.prefill_offset, slot.prefill_offset + take))
                slot.last_active_step = self.total_steps
                self.memory_watchdog.update_slot(slot.slot_id, step_index=self.total_steps, is_idle=False)

                step_slots.append(slot)
                step_toks.append(chunk)
                step_pos.append(pos_list)
                step_kinds.append("prefill")
                step_drafts.append([])
                step_q_probs.append(None)
                step_logit_modes.append(
                    "last" if (slot.prefill_offset + take >= len(slot.prompt_ids)) else "none"
                )
                prefill_tok_count += take
                token_budget = max(0, token_budget - take)

            if prefill_tok_count > 0:
                self.chunked_prefill_steps += 1
                if decode_tok_count > 0:
                    self.mixed_prefill_decode_steps += 1

            decision = self.pdscope.select_phase(
                prefill_tokens=prefill_tok_count,
                decode_tokens=decode_tok_count,
                decode_slots=len(decode_slots),
                is_offloaded=self.is_offloaded,
            )
            self.last_decision = decision

            if step_slots:
                try:
                    weights = [len(t) for t in step_toks]

                    def _run_subset(indices: list[int]) -> list[torch.Tensor]:
                        sub_s = [step_slots[i] for i in indices]
                        sub_t = [step_toks[i] for i in indices]
                        sub_p = [step_pos[i] for i in indices]
                        sub_m = [step_logit_modes[i] for i in indices]
                        return self._exec_ragged_subset(sub_s, sub_t, sub_p, logit_modes=sub_m)

                    # Optional 1-step-ahead CPU overlap concurrently with target forward/verify
                    overlap_box: list[dict[str, Any]] = []
                    overlap_thread: threading.Thread | None = None
                    if self.enable_async_overlap:
                        def _overlap_worker() -> None:
                            overlap_box.append(
                                self._prepare_async_overlap_step(
                                    step_slots, step_kinds, step_drafts, plan
                                )
                            )

                        overlap_thread = threading.Thread(
                            target=_overlap_worker, daemon=True
                        )
                        overlap_thread.start()

                    logits_list = self.isomoe.execute(
                        len(step_slots),
                        _run_subset,
                        weights=weights,
                        enable_dual=decision.use_isomoe_microbatch,
                        hook=self._isomoe_hook,
                    )

                    if overlap_thread is not None:
                        overlap_thread.join()

                    # 3) Single batched non-blocking verification across all emitting slots
                    #    (ONE .cpu().tolist() transfer per step, zero per-token .item() stalls).
                    emit_step_indices: list[int] = []
                    v_logits: list[torch.Tensor] = []
                    v_drafts: list[list[int]] = []
                    v_temps: list[float] = []
                    v_top_ps: list[float] = []
                    v_qprobs: list[Any] = []
                    v_fsm_masks: list[list[np.ndarray] | None] = []

                    for i, slot in enumerate(step_slots):
                        kind = step_kinds[i]
                        lg_i = logits_list[i]
                        if lg_i.ndim == 3:
                            lg_i = lg_i[0]
                        elif lg_i.ndim == 1:
                            lg_i = lg_i.unsqueeze(0)

                        if kind == "prefill":
                            chunk_len = len(step_toks[i])
                            slot.prefill_offset += chunk_len
                            slot.pos = slot.prefill_offset
                            if slot.prefill_offset >= len(slot.prompt_ids):
                                slot.prefilled = True
                                slot.t_prefill_done = time.perf_counter()
                                if self.backend is not None:
                                    slot.kv_ratio = _backend_kv_ratio(self.backend)
                                emit_step_indices.append(i)
                                v_logits.append(lg_i[-1:])
                                v_drafts.append([])
                                v_temps.append(slot.temperature)
                                v_top_ps.append(slot.top_p)
                                v_qprobs.append(None)
                                v_fsm_masks.append(
                                    self._build_fsm_masks_for_slot(slot, (), int(lg_i.shape[-1]))
                                )
                        elif kind == "decode":
                            emit_step_indices.append(i)
                            v_logits.append(lg_i[-1:])
                            v_drafts.append([])
                            v_temps.append(slot.temperature)
                            v_top_ps.append(slot.top_p)
                            v_qprobs.append(None)
                            v_fsm_masks.append(
                                self._build_fsm_masks_for_slot(slot, (), int(lg_i.shape[-1]))
                            )
                        else:
                            drafts = step_drafts[i]
                            emit_step_indices.append(i)
                            v_logits.append(lg_i)
                            v_drafts.append(drafts)
                            v_temps.append(slot.temperature)
                            v_top_ps.append(slot.top_p)
                            v_qprobs.append(step_q_probs[i])
                            v_fsm_masks.append(
                                self._build_fsm_masks_for_slot(slot, drafts, int(lg_i.shape[-1]))
                            )

                    n_acc_all, bonus_all = verify_batch_vectorized(
                        v_logits,
                        v_drafts,
                        v_temps,
                        v_top_ps,
                        draft_probs_list=v_qprobs,
                        fsm_masks_list=v_fsm_masks,
                        rng=self._verify_rng,
                    )

                    step_drafted_total = 0
                    step_accepted_total = 0
                    step_verify_widths: list[int] = []
                    verified_slots_for_fixup: list[_ActiveSlot] = []

                    for batch_pos, i in enumerate(emit_step_indices):
                        slot = step_slots[i]
                        kind = step_kinds[i]
                        n_acc = n_acc_all[batch_pos]
                        bonus_tok = bonus_all[batch_pos]

                        if kind == "prefill":
                            done = self._emit_token(slot, bonus_tok)
                            self.basin.on_step(slot.req_id, len(slot.generated_ids))
                            if done:
                                finished.append((slot, None))
                        elif kind == "decode":
                            slot.pos += 1
                            done = self._emit_token(slot, bonus_tok)
                            self.basin.on_step(slot.req_id, len(slot.generated_ids))
                            step_verify_widths.append(1)
                            if done:
                                finished.append((slot, None))
                        else:
                            drafts = step_drafts[i]
                            k_d = len(drafts)
                            # Batch Speculative Decoding Done Right invariants:
                            # exact position advance, exact KV crop to old_pos + 1 + n_acc,
                            # bonus token strictly from target distribution at index n_acc.
                            new_seq_len = slot.pos + 1 + n_acc
                            if self.backend is not None and hasattr(self.backend, "crop_slot"):
                                self.backend.crop_slot(slot.slot_id, new_seq_len)
                            slot.pos = new_seq_len

                            step_drafted_total += k_d
                            step_accepted_total += n_acc
                            step_verify_widths.append(1 + k_d)

                            # Update TableTune per-position counters without changing step-level EMA count.
                            decay = self.eagle4.tabletune_prior_decay
                            for j_pos in range(self.eagle4.tabletune_max_k):
                                self.eagle4._pos_drafted[j_pos] *= decay
                                self.eagle4._pos_accepted[j_pos] *= decay
                            for j_pos in range(min(k_d, self.eagle4.tabletune_max_k)):
                                self.eagle4._pos_drafted[j_pos] += 1.0
                                if j_pos < n_acc:
                                    self.eagle4._pos_accepted[j_pos] += 1.0

                            emitted_seq = drafts[:n_acc] + [bonus_tok]
                            done = False
                            for tok in emitted_seq:
                                done = self._emit_token(slot, tok)
                                self.basin.on_step(slot.req_id, len(slot.generated_ids))
                                if done:
                                    break
                            if done:
                                finished.append((slot, None))
                            else:
                                verified_slots_for_fixup.append(slot)

                    if self.enable_async_overlap:
                        prep_map = overlap_box[0] if overlap_box else {}
                        self._fixup_async_overlap_state(
                            prep_map, verified_slots_for_fixup, self.total_steps
                        )

                    if step_drafted_total > 0:
                        self.eagle4.observe_verification(step_drafted_total, step_accepted_total)
                    if step_verify_widths:
                        self.telemetry.on_spec_step(
                            step_drafted_total, step_accepted_total, step_verify_widths
                        )
                except BaseException as exc:
                    for slot in step_slots:
                        finished.append((slot, exc))

        if finished:
            finished_ids = {s.req_id for s, _ in finished}
            with self._lock:
                self._active = [s for s in self._active if s.req_id not in finished_ids]
            for slot, err in finished:
                self._finalize_slot(slot, error=err)

        return len(active_snapshot)

    def metrics_prometheus(self) -> str:
        st = self.stats()
        wd = st["memory_watchdog"]
        extra = {
            "mate_active_requests": float(st["active_requests"]),
            "mate_waiting_requests": float(st["waiting_requests"]),
            "mate_peak_batch_size": float(st["peak_batch_size"]),
            "mate_vram_utilization": float(wd["current_utilization"]),
            "mate_vram_slots": float(wd["vram_slots"]),
            "mate_pinned_ram_slots": float(wd["pinned_ram_slots"]),
            "mate_kv_migrations_to_pinned_ram_total": float(wd["migrations_to_pinned_ram"]),
            "mate_kv_migrations_to_vram_total": float(wd["migrations_to_vram"]),
        }
        return self.telemetry.to_prometheus(extra_gauges=extra)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        tel = self.telemetry.snapshot()
        base.update(
            {
                "wall_clock_total_tok_s": tel["wall_clock_total_tok_s"],
                "summed_stream_tok_s": tel["summed_stream_tok_s"],
                "ttft_ms_p50": tel["ttft_ms_p50"],
                "ttft_ms_p99": tel["ttft_ms_p99"],
                "itl_ms_p50": tel["itl_ms_p50"],
                "itl_ms_p99": tel["itl_ms_p99"],
                "telemetry": tel,
                "forespark": {
                    "eagle4": self.eagle4.stats(),
                    "last_topology": self.last_plan.topology,
                    "last_base_width": self.last_plan.max_verify_width,
                    "last_plan_reason": self.last_plan.reason,
                    "prefill_chunk_size": self.prefill_chunk_size,
                    "max_tokens_per_step": self.max_tokens_per_step,
                    "chunked_prefill_steps": self.chunked_prefill_steps,
                    "mixed_prefill_decode_steps": self.mixed_prefill_decode_steps,
                    "slot_reuses": self.slot_reuses,
                    "draft_kv_skipped_slots": self.draft_kv_skipped_slots,
                    "draft_kv_updated_slots": self.draft_kv_updated_slots,
                    "dcut_enabled": self.enable_dcut,
                    "wcs_predraft_enabled": self.enable_wcs_predraft,
                    "async_overlap_enabled": self.enable_async_overlap,
                    "async_overlap": self.async_overlap.stats(),
                },
                "pdscope": self.pdscope.stats(),
                "isomoe": self.isomoe.stats(),
                "memory_watchdog": self.memory_watchdog.stats(),
                "s2_moe": self.s2_moe_controller.stats() if self.s2_moe_controller is not None else None,
            }
        )
        return base



class MateEngine:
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
        prefill_chunk_size: int = 256,
        max_tokens_per_step: int = 2048,
        enable_forespark_speculation: bool | None = None,
        memory_watchdog: MemoryPressureWatchdog | None = None,
        telemetry: BatchTelemetry | None = None,
        draft_model: str | Any | None = None,
        draft_bits: int | None = None,
        batch_spec_threshold: float = 0.0,
        batch_spec_min: int = 1,
        enable_frontier_replay: bool = False,
        s2_moe_controller: S2MoEAdaptiveSpecController | None = None,
        default_enable_thinking: bool | None = None,
        default_reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.use_isoquant_kv = use_isoquant_kv
        self.max_seq_len = max_seq_len
        self.kv_backend = kv_backend
        self.e8_rate = e8_rate
        self.speculative = speculative
        self.draft_model = draft_model
        self.draft_bits = draft_bits
        self.batch_spec_threshold = float(batch_spec_threshold)
        self.batch_spec_min = max(1, int(batch_spec_min))
        self.quant_bits = int(quant_bits)
        self.kv_bits = int(kv_bits)
        self.enable_continuous_batching = bool(enable_continuous_batching)
        self.enable_frontier_replay = bool(enable_frontier_replay)
        self.s2_moe_controller = s2_moe_controller
        self.default_enable_thinking = default_enable_thinking
        self.default_reasoning_effort = default_reasoning_effort

        self._zero_copy_e8 = bool(
            use_isoquant_kv and kv_backend == "e8" and enable_fast_e8_attention(model)
        )
        self._spec_lock = threading.Lock()
        self._swap_lock = threading.RLock()
        self._unloaded: bool = False
        self._last_activity: float = time.monotonic()
        self._created = int(time.time())
        self._backend_arg = backend
        self._max_batch_size = int(max_batch_size)
        self._prefix_cache_pages = int(prefix_cache_pages)
        self._chunk_size = int(chunk_size)
        self._prefix_reserve_ratio = float(prefix_reserve_ratio)
        self._prefill_chunk_size = int(prefill_chunk_size)
        self._max_tokens_per_step = int(max_tokens_per_step)
        self._enable_forespark_speculation = enable_forespark_speculation
        self._load_kwargs: dict[str, Any] = {}
        self.telemetry = telemetry or BatchTelemetry()
        self.memory_watchdog = memory_watchdog or MemoryPressureWatchdog()
        self.pdscope = PDScopeController()
        self._init_runtime_components(backend=backend)

    def _init_runtime_components(self, *, backend: EngineStepBackend | str | None = None) -> None:
        self._zero_copy_e8 = bool(
            self.use_isoquant_kv
            and self.kv_backend == "e8"
            and self.model is not None
            and enable_fast_e8_attention(self.model)
        )
        self.step_backend = create_step_backend(
            self.model,
            backend=backend,
            tokenizer=self.tokenizer,
            max_seq_len=self.max_seq_len,
            kv_backend=("fp16" if not self.use_isoquant_kv else self.kv_backend),
            e8_rate=self.e8_rate,
            draft_model=self.draft_model,
            draft_bits=self.draft_bits,
        )
        if (
            self.step_backend is not None
            and self.speculative in ("auto", "router", "native_mtp", "mtp")
            and self.draft_model is None
            and hasattr(self.step_backend, "_maybe_auto_attach_native_mtp")
        ):
            try:
                self.step_backend._maybe_auto_attach_native_mtp()
            except Exception:
                pass
        eff_frontier_replay = bool(
            self.enable_frontier_replay or _supports_gdn_prefix_cache(self.step_backend)
        )
        self.enable_frontier_replay = eff_frontier_replay
        self.prefix_cache = RadixPrefixCache(
            capacity_pages=self._prefix_cache_pages,
            chunk_size=self._chunk_size,
            eviction_policy="rr_evict",
            enable_frontier_replay=eff_frontier_replay,
            max_ssm_checkpoint_bytes=int(1.5 * 1024**3),
            max_ssm_checkpoints=8,
        )
        self.basin = BasinAdmissionController(
            total_kv_pages=self._prefix_cache_pages,
            prefix_reserve_ratio=self._prefix_reserve_ratio,
            max_active_sessions=self._max_batch_size,
            chunk_size=self._chunk_size,
        )
        eff_spec = (
            bool(self._enable_forespark_speculation)
            if self._enable_forespark_speculation is not None
            else (self.speculative is not None)
        )
        self.scheduler = ForeSparkBatchScheduler(
            model=self.model,
            tokenizer=self.tokenizer,
            backend=self.step_backend,
            make_kv_cache=self._make_kv_cache,
            max_batch_size=self._max_batch_size,
            prefill_chunk_size=self._prefill_chunk_size,
            max_tokens_per_step=self._max_tokens_per_step,
            enable_speculation=eff_spec,
            batch_spec_threshold=self.batch_spec_threshold,
            batch_spec_min=self.batch_spec_min,
            pdscope=self.pdscope,
            memory_watchdog=self.memory_watchdog,
            telemetry=self.telemetry,
            prefix_cache=self.prefix_cache,
            basin=self.basin,
            auto_start=True,
            s2_moe_controller=self.s2_moe_controller,
        )

    def ensure_loaded(self) -> None:
        """Transparently reload the model if it was previously unloaded (e.g., on idle timeout)."""
        with self._swap_lock:
            self._last_activity = time.monotonic()
            if self._unloaded:
                self.reload(self.model_name)

    def unload(self) -> dict[str, Any]:
        """Thread-safely unload the active model, runner, and KV caches to reclaim GPU/CPU memory."""
        with self._swap_lock:
            if self._unloaded:
                return {"status": "already_unloaded", "model": self.model_name}
            sched = getattr(self, "scheduler", None)
            if sched is not None:
                try:
                    sched.stop()
                except Exception:
                    pass
                sched.model = None
                sched.backend = None
            self.model = None
            self.step_backend = None
            if hasattr(self, "_spec_decoder"):
                self._spec_decoder = None
            if hasattr(self, "_step_spec_router"):
                self._step_spec_router = None
            self.prefix_cache = RadixPrefixCache(
                capacity_pages=self._prefix_cache_pages,
                chunk_size=self._chunk_size,
                eviction_policy="rr_evict",
                enable_frontier_replay=self.enable_frontier_replay,
                max_ssm_checkpoint_bytes=int(1.5 * 1024**3),
                max_ssm_checkpoints=8,
            )
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            self._unloaded = True
            return {"status": "unloaded", "model": self.model_name}

    def reload(
        self,
        model_id: str | None = None,
        *,
        quantize_bits: int | None = None,
        checkpoint: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        offline: bool | None = None,
        include_mtp: bool | None = None,
        model: Any = None,
        tokenizer: Any = None,
        backend: EngineStepBackend | str | None = None,
        loader: Callable[..., tuple[Any, Any]] | None = None,
    ) -> dict[str, Any]:
        """Thread-safely unload any current model and load/attach a new model into this engine."""
        with self._swap_lock:
            if not self._unloaded:
                self.unload()
            target_id = str(model_id or self.model_name)
            if model is not None or tokenizer is not None:
                new_model = model
                new_tokenizer = tokenizer if tokenizer is not None else self.tokenizer
            else:
                load_kw = dict(self._load_kwargs)
                if quantize_bits is not None:
                    load_kw["quantize_bits"] = quantize_bits
                if checkpoint is not None:
                    load_kw["checkpoint"] = checkpoint
                if device is not None:
                    load_kw["device"] = device
                if dtype is not None:
                    load_kw["dtype"] = dtype
                if offline is not None:
                    load_kw["offline"] = offline
                if include_mtp is not None:
                    load_kw["include_mtp"] = include_mtp
                elif "include_mtp" not in load_kw:
                    load_kw["include_mtp"] = self.speculative not in ("off", "none", False)
                load_fn = loader or _load_model_and_tokenizer
                new_model, new_tokenizer = load_fn(target_id, **load_kw)
                self._load_kwargs = load_kw

            self.model = new_model
            self.tokenizer = new_tokenizer
            self.model_name = target_id
            self._created = int(time.time())
            eff_backend = backend if backend is not None else self._backend_arg
            self._init_runtime_components(backend=eff_backend)
            self._unloaded = False
            self._last_activity = time.monotonic()
            return {"status": "loaded", "model": self.model_name}

    def _make_kv_cache(self) -> IsoQuantHFCache | None:
        if not self.use_isoquant_kv:
            return None
        from .hybrid_decode import is_hybrid_supported_model

        if is_hybrid_supported_model(self.model):
            return None
        backbone = getattr(self.model, "model", self.model)
        backbone = getattr(backbone, "language_model", backbone)
        layers = getattr(backbone, "layers", None)
        if layers is not None:
            try:
                if any(hasattr(layer, "linear_attn") for layer in layers):
                    return None
            except TypeError:
                pass
        hf_kv_backend = self.kv_backend if self.kv_backend in ("isoquant", "e8") else "e8"
        return IsoQuantHFCache(
            max_seq_len=self.max_seq_len,
            backend=hf_kv_backend,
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

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        apply_fn = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply_fn):
            tmpl_kwargs: dict[str, Any] = (
                dict(chat_template_kwargs) if isinstance(chat_template_kwargs, dict) else {}
            )
            eff_reasoning_effort = (
                reasoning_effort
                if reasoning_effort is not None
                else tmpl_kwargs.pop("reasoning_effort", None)
            )
            if eff_reasoning_effort is None:
                eff_reasoning_effort = self.default_reasoning_effort

            eff_enable_thinking = (
                enable_thinking
                if enable_thinking is not None
                else tmpl_kwargs.pop("enable_thinking", None)
            )
            if eff_enable_thinking is None:
                eff_enable_thinking = self.default_enable_thinking
            if eff_reasoning_effort == "none" and eff_enable_thinking is None:
                eff_enable_thinking = False
            elif (
                eff_reasoning_effort in ("minimal", "low", "medium", "high", "xhigh")
                and eff_enable_thinking is None
            ):
                eff_enable_thinking = True
            elif eff_enable_thinking is False and eff_reasoning_effort is None:
                eff_reasoning_effort = "none"

            extra_kw: dict[str, Any] = {}
            if (
                tools
                or eff_enable_thinking is not None
                or eff_reasoning_effort is not None
                or tmpl_kwargs
            ):
                param_names, has_var_kw = _get_callable_signature_info(apply_fn)
                if tools and (has_var_kw or "tools" in param_names):
                    extra_kw["tools"] = tools
                if eff_enable_thinking is not None and (
                    has_var_kw or "enable_thinking" in param_names
                ):
                    extra_kw["enable_thinking"] = eff_enable_thinking
                if eff_reasoning_effort is not None and (
                    has_var_kw or "reasoning_effort" in param_names
                ):
                    extra_kw["reasoning_effort"] = eff_reasoning_effort
                for k, v in tmpl_kwargs.items():
                    if k not in ("tokenize", "add_generation_prompt") and (
                        has_var_kw or k in param_names
                    ):
                        extra_kw[k] = v

            if extra_kw:
                candidate_kwargs: list[dict[str, Any]] = [extra_kw]
                if "reasoning_effort" in extra_kw:
                    no_effort = {k: v for k, v in extra_kw.items() if k != "reasoning_effort"}
                    if no_effort:
                        candidate_kwargs.append(no_effort)
                if "enable_thinking" in extra_kw:
                    no_think = {
                        k: v
                        for k, v in extra_kw.items()
                        if k not in ("reasoning_effort", "enable_thinking")
                    }
                    if no_think:
                        candidate_kwargs.append(no_think)
                if "tools" in extra_kw and len(extra_kw) > 1:
                    candidate_kwargs.append({"tools": extra_kw["tools"]})
                for cand in candidate_kwargs:
                    try:
                        rendered = apply_fn(
                            messages, tokenize=False, add_generation_prompt=True, **cand
                        )
                        if isinstance(rendered, str):
                            return rendered
                    except Exception:
                        pass
            try:
                rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
                if isinstance(rendered, str):
                    return rendered
            except Exception:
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
        eos_id = _collect_eos_ids(self.tokenizer, self.model)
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
        matched_stop_seq: str | None = None
        kept_ids: list[int] = []
        for tid in new_ids:
            kept_ids.append(int(tid))
            piece = detok.step(int(tid))
            if piece:
                pending += piece
            if stop_seqs:
                hit_pairs = [(pending.find(s), s) for s in stop_seqs if s in pending]
                if hit_pairs:
                    hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                    clipped = pending[:hit_pos]
                    if clipped:
                        yield StreamChunk(text=clipped)
                    pending = ""
                    finish_reason = "stop"
                    stopped_by_seq = True
                    matched_stop_seq = hit_seq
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
                hit_pairs = [(pending.find(s), s) for s in stop_seqs if s in pending]
                if hit_pairs:
                    hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                    pending = pending[:hit_pos]
                    finish_reason = "stop"
                    matched_stop_seq = hit_seq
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
            stop_sequence=matched_stop_seq,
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
        fsm: Any = None,
        dry_config: DRYPenaltyConfig | None = None,
        overthinking_logit_bias: dict[int, float] | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: Sequence[str] | None = None,
        loop_detect: bool = True,
        response_format: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        self.ensure_loaded()
        if dry_config is None and float(dry_multiplier) > 0.0:
            dry_config = DRYPenaltyConfig(
                multiplier=float(dry_multiplier),
                base=float(dry_base),
                allowed_length=int(dry_allowed_length),
                sequence_breakers=(
                    tuple(dry_sequence_breakers)
                    if dry_sequence_breakers is not None
                    else DRYPenaltyConfig().sequence_breakers
                ),
            )
        if fsm is None and response_format is not None:
            fsm = _build_fsm_from_response_format(response_format, self.tokenizer)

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

        if (
            self.step_backend is not None
            and (
                hasattr(self.step_backend, "stream_generate")
                or hasattr(self.step_backend, "generate")
            )
            and (
                self.speculative in ("auto", "router", "suffix", "inkling_mtp", "native_mtp")
                or self.draft_model is not None
            )
        ):
            router = getattr(self, "_step_spec_router", None)
            if router is None:
                if (
                    self.speculative in ("auto", "router", "native_mtp", "mtp")
                    and self.draft_model is None
                    and hasattr(self.step_backend, "_maybe_auto_attach_native_mtp")
                ):
                    try:
                        self.step_backend._maybe_auto_attach_native_mtp()
                    except Exception:
                        pass
                backend_router = (
                    getattr(self.step_backend, "_draft_router", None)
                    or getattr(self.step_backend, "_default_draft_router", None)
                )
                if backend_router is not None:
                    router = backend_router
                elif self.draft_model is not None:
                    from .chat_drafters import load_draft_model_router

                    router = load_draft_model_router(
                        self.draft_model,
                        self.step_backend,
                        draft_bits=self.draft_bits,
                        max_seq_len=self.max_seq_len,
                    )
                elif self.speculative == "inkling_mtp":
                    attached_drafter = getattr(self.model, "_mate_mtp_drafter", None)
                    if attached_drafter is not None:
                        if hasattr(attached_drafter, "propose_route"):
                            router = attached_drafter
                        else:
                            from .inkling_mtp import InklingMtpSpeculatorAdapter

                            router = InklingMtpSpeculatorAdapter(attached_drafter)
                    else:
                        from .speculative import _make_default_auto_router

                        router = _make_default_auto_router(
                            max_verify_len=8,
                            model=self.model,
                            device=getattr(self.step_backend, "device", None),
                        )
                elif self.speculative == "suffix":
                    from .speculative import UnifiedSpeculatorRouter, UnifiedSpeculatorRouterConfig

                    router = UnifiedSpeculatorRouter(
                        config=UnifiedSpeculatorRouterConfig(
                            use_token_recycling=False,
                            use_tree_verify=False,
                            max_verify_len=8,
                        )
                    )
                else:
                    # No neural drafter found: use lightweight suffix-only matching so
                    # greedy decode stays on the fast M=1 CUDA Graph instead of running
                    # expensive M=4/M=8 tree-verify with empty token-recycling drafts.
                    from .speculative import UnifiedSpeculatorRouter, UnifiedSpeculatorRouterConfig

                    router = UnifiedSpeculatorRouter(
                        config=UnifiedSpeculatorRouterConfig(
                            use_token_recycling=False,
                            use_tree_verify=False,
                            max_verify_len=8,
                        )
                    )
                self._step_spec_router = router

            with self._spec_lock:
                spec_req_id = f"spec-{uuid.uuid4().hex[:12]}"
                t_s = time.perf_counter()
                self.telemetry.on_request_submit(spec_req_id, prompt_tokens, now=t_s)
                stream_fn = getattr(self.step_backend, "stream_generate", None)
                holdback = max((len(s) - 1 for s in stop_seqs), default=0)

                if callable(stream_fn):
                    stream_params = inspect.signature(stream_fn).parameters
                    stream_kw: dict[str, Any] = {}
                    if "max_new_tokens" in stream_params:
                        stream_kw["max_new_tokens"] = int(max_tokens)
                    elif "max_tokens" in stream_params:
                        stream_kw["max_tokens"] = int(max_tokens)
                    if "temperature" in stream_params:
                        stream_kw["temperature"] = float(temperature)
                    if "speculator" in stream_params:
                        stream_kw["speculator"] = router
                    if "top_p" in stream_params:
                        stream_kw["top_p"] = float(top_p)
                    if "stop" in stream_params:
                        stream_kw["stop"] = stop

                    detok = _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
                    pending_text = ""
                    emitted_tokens = 0
                    emitted_first = False
                    stopped_by_seq = False
                    matched_stop_seq: str | None = None
                    saw_finish = False
                    finish_reason = "length"
                    kv_ratio = 1.0
                    spec_drafted = 0
                    spec_accepted = 0
                    completed_tel = False
                    stream_iter: Any = None
                    try:
                        stream_iter = stream_fn(input_ids, **stream_kw)
                        for item in stream_iter:
                            if isinstance(item, StreamChunk) or (
                                hasattr(item, "text") and hasattr(item, "finish_reason")
                            ):
                                piece = getattr(item, "text", "") or ""
                                if piece:
                                    if not emitted_first:
                                        self.telemetry.on_token_emitted(spec_req_id)
                                        emitted_first = True
                                    pending_text += piece
                                    if stop_seqs and "stop" not in stream_params:
                                        hit_pairs = [
                                            (pending_text.find(s), s)
                                            for s in stop_seqs
                                            if s in pending_text
                                        ]
                                        if hit_pairs:
                                            hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                                            clipped = pending_text[:hit_pos]
                                            if clipped:
                                                yield StreamChunk(text=clipped)
                                            pending_text = ""
                                            finish_reason = "stop"
                                            stopped_by_seq = True
                                            matched_stop_seq = hit_seq
                                            break
                                        if len(pending_text) > holdback:
                                            emit_len = len(pending_text) - holdback
                                            yield StreamChunk(text=pending_text[:emit_len])
                                            pending_text = pending_text[emit_len:]
                                    else:
                                        yield StreamChunk(text=pending_text)
                                        pending_text = ""
                                c_toks = getattr(item, "completion_tokens", 0) or 0
                                if c_toks > emitted_tokens:
                                    emitted_tokens = int(c_toks)
                                c_kv = getattr(item, "kv_compression_ratio", 0.0)
                                if c_kv:
                                    kv_ratio = float(c_kv)
                                c_fr = getattr(item, "finish_reason", None)
                                if c_fr is not None:
                                    if pending_text:
                                        yield StreamChunk(text=pending_text)
                                        pending_text = ""
                                    saw_finish = True
                                    finish_reason = str(c_fr)
                                    t_e = time.perf_counter()
                                    elapsed = max(1e-9, t_e - t_s)
                                    self.telemetry.on_request_complete(
                                        spec_req_id, completion_tokens=emitted_tokens, now=t_e
                                    )
                                    completed_tel = True
                                    yield StreamChunk(
                                        text="",
                                        finish_reason=finish_reason,
                                        prompt_tokens=prompt_tokens,
                                        completion_tokens=emitted_tokens,
                                        tok_per_sec=(
                                            getattr(item, "tok_per_sec", 0.0)
                                            or ((emitted_tokens / elapsed) if emitted_tokens else 0.0)
                                        ),
                                        predicted_ms=elapsed * 1000.0,
                                        kv_compression_ratio=kv_ratio,
                                        stop_sequence=getattr(item, "stop_sequence", None),
                                    )
                                    break
                                continue

                            new_tids: list[int] = []
                            item_text = ""
                            item_fr: str | None = None
                            if isinstance(item, dict):
                                if "kv_compression_ratio" in item and item["kv_compression_ratio"] is not None:
                                    kv_ratio = float(item["kv_compression_ratio"])
                                d_val = item.get("drafted_tokens", item.get("spec_drafted"))
                                a_val = item.get("accepted_tokens", item.get("spec_accepted"))
                                if d_val is not None:
                                    spec_drafted = int(d_val)
                                if a_val is not None:
                                    spec_accepted = int(a_val)
                                if "token_ids" in item and item["token_ids"] is not None:
                                    new_tids = [int(t) for t in item["token_ids"]]
                                elif "token_id" in item and item["token_id"] is not None:
                                    new_tids = [int(item["token_id"])]
                                elif item.get("text"):
                                    item_text = str(item["text"])
                                if "completion_tokens" in item and item["completion_tokens"] is not None:
                                    emitted_tokens = max(emitted_tokens, int(item["completion_tokens"]))
                                if item.get("finish_reason") is not None:
                                    item_fr = str(item["finish_reason"])
                            elif isinstance(item, (int, np.integer)):
                                new_tids = [int(item)]
                            elif isinstance(item, (list, tuple)):
                                new_tids = [int(t) for t in item]
                            elif isinstance(item, str):
                                item_text = item

                            for tid in new_tids:
                                emitted_tokens += 1
                                self.telemetry.on_token_emitted(spec_req_id)
                                emitted_first = True
                                piece = detok.step(tid)
                                if piece:
                                    pending_text += piece
                            if item_text:
                                if not emitted_first:
                                    self.telemetry.on_token_emitted(spec_req_id)
                                    emitted_first = True
                                pending_text += item_text

                            if pending_text:
                                if stop_seqs:
                                    hit_pairs = [
                                        (pending_text.find(s), s)
                                        for s in stop_seqs
                                        if s in pending_text
                                    ]
                                    if hit_pairs:
                                        hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                                        clipped = pending_text[:hit_pos]
                                        if clipped:
                                            yield StreamChunk(text=clipped)
                                        pending_text = ""
                                        finish_reason = "stop"
                                        stopped_by_seq = True
                                        matched_stop_seq = hit_seq
                                        break
                                    if len(pending_text) > holdback:
                                        emit_len = len(pending_text) - holdback
                                        yield StreamChunk(text=pending_text[:emit_len])
                                        pending_text = pending_text[emit_len:]
                                else:
                                    yield StreamChunk(text=pending_text)
                                    pending_text = ""

                            if item_fr is not None:
                                finish_reason = item_fr
                                break

                        if not saw_finish:
                            if not stopped_by_seq:
                                flushed = detok.flush()
                                if flushed:
                                    pending_text += flushed
                                if stop_seqs and pending_text:
                                    hit_pairs = [
                                        (pending_text.find(s), s)
                                        for s in stop_seqs
                                        if s in pending_text
                                    ]
                                    if hit_pairs:
                                        hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                                        pending_text = pending_text[:hit_pos]
                                        finish_reason = "stop"
                                        stopped_by_seq = True
                                        matched_stop_seq = hit_seq
                                if pending_text:
                                    yield StreamChunk(text=pending_text)
                                if not stopped_by_seq:
                                    finish_reason = "length" if emitted_tokens >= max_tokens else "stop"
                            if spec_drafted > 0:
                                self.telemetry.on_spec_step(
                                    drafted=spec_drafted, accepted=spec_accepted
                                )
                            t_e = time.perf_counter()
                            elapsed = max(1e-9, t_e - t_s)
                            self.telemetry.on_request_complete(
                                spec_req_id, completion_tokens=emitted_tokens, now=t_e
                            )
                            completed_tel = True
                            yield StreamChunk(
                                text="",
                                finish_reason=finish_reason,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=emitted_tokens,
                                tok_per_sec=(emitted_tokens / elapsed) if emitted_tokens else 0.0,
                                kv_compression_ratio=kv_ratio,
                                stop_sequence=matched_stop_seq,
                            )
                    finally:
                        if stream_iter is not None and hasattr(stream_iter, "close"):
                            try:
                                stream_iter.close()
                            except Exception:
                                pass
                        if not completed_tel:
                            self.telemetry.on_request_complete(
                                spec_req_id, completion_tokens=emitted_tokens
                            )
                    return

                gen_fn = self.step_backend.generate
                fn_key = getattr(gen_fn, "__func__", None)
                sig_cache: dict[Any, tuple[frozenset[str], str | None]] | None = getattr(
                    type(self), "_step_gen_sig_cache", None
                )
                if sig_cache is None:
                    sig_cache = {}
                    setattr(type(self), "_step_gen_sig_cache", sig_cache)
                cache_key = (type(self.step_backend), fn_key) if fn_key is not None else None
                sig_info = sig_cache.get(cache_key) if cache_key is not None else None
                if sig_info is None:
                    raw_params = inspect.signature(gen_fn).parameters
                    p_names = frozenset(raw_params.keys())
                    cb_name = next(
                        (
                            name
                            for name in ("on_token", "token_callback", "on_tokens")
                            if name in p_names
                        ),
                        None,
                    )
                    sig_info = (p_names, cb_name)
                    if cache_key is not None and len(sig_cache) < 256:
                        sig_cache[cache_key] = sig_info
                gen_params, cb_param = sig_info
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "speculator": router,
                }
                if "top_p" in gen_params:
                    gen_kw["top_p"] = float(top_p)
                if "stop" in gen_params:
                    gen_kw["stop"] = stop

                if cb_param is not None:
                    tok_q: queue.Queue[Any] = queue.Queue()
                    done_sentinel = object()
                    result_box: dict[str, Any] = {}
                    err_box: list[BaseException] = []
                    stop_ev = threading.Event()

                    def _on_backend_token(payload: Any) -> None:
                        if not stop_ev.is_set():
                            tok_q.put(payload)

                    gen_kw[cb_param] = _on_backend_token

                    def _run_generate() -> None:
                        try:
                            result_box["res"] = self.step_backend.generate(input_ids, **gen_kw)
                        except BaseException as exc:
                            err_box.append(exc)
                        finally:
                            tok_q.put(done_sentinel)

                    worker = threading.Thread(target=_run_generate, daemon=True)
                    worker.start()

                    detok = _IncrementalDetokenizer(self.tokenizer, skip_special_tokens=True)
                    pending_text = ""
                    streamed_toks = 0
                    emitted_first = False
                    stopped_by_seq = False
                    matched_stop_seq = None
                    completed_tel = False
                    saw_done = False
                    try:
                        while not saw_done:
                            item = tok_q.get()
                            if item is done_sentinel:
                                break
                            batch_items = [item]
                            while not tok_q.empty():
                                try:
                                    nxt_item = tok_q.get_nowait()
                                except queue.Empty:
                                    break
                                if nxt_item is done_sentinel:
                                    saw_done = True
                                    break
                                batch_items.append(nxt_item)
                            if stopped_by_seq:
                                continue
                            batch_tids: list[int] = []
                            for cur_item in batch_items:
                                if isinstance(cur_item, str):
                                    if batch_tids:
                                        piece = detok.step_batch(batch_tids)
                                        if piece:
                                            pending_text += piece
                                        batch_tids.clear()
                                    if cur_item:
                                        if not emitted_first:
                                            self.telemetry.on_token_emitted(spec_req_id)
                                            emitted_first = True
                                        pending_text += cur_item
                                elif isinstance(cur_item, (list, tuple)):
                                    for t in cur_item:
                                        batch_tids.append(int(t))
                                        streamed_toks += 1
                                        self.telemetry.on_token_emitted(spec_req_id)
                                        emitted_first = True
                                else:
                                    batch_tids.append(int(cur_item))
                                    streamed_toks += 1
                                    self.telemetry.on_token_emitted(spec_req_id)
                                    emitted_first = True
                            if batch_tids:
                                piece = detok.step_batch(batch_tids)
                                if piece:
                                    pending_text += piece

                            if pending_text:
                                if stop_seqs:
                                    hit_pairs = [
                                        (pending_text.find(s), s)
                                        for s in stop_seqs
                                        if s in pending_text
                                    ]
                                    if hit_pairs:
                                        hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                                        clipped = pending_text[:hit_pos]
                                        if clipped:
                                            yield StreamChunk(text=clipped)
                                        pending_text = ""
                                        stopped_by_seq = True
                                        matched_stop_seq = hit_seq
                                        stop_ev.set()
                                        continue
                                    if len(pending_text) > holdback:
                                        emit_len = len(pending_text) - holdback
                                        yield StreamChunk(text=pending_text[:emit_len])
                                        pending_text = pending_text[emit_len:]
                                else:
                                    yield StreamChunk(text=pending_text)
                                    pending_text = ""

                        worker.join()
                        if err_box:
                            raise err_box[0]

                        res = result_box.get("res") or {}
                        toks = res.get("token_ids", []) if isinstance(res, dict) else []
                        n_comp = len(toks) if toks else streamed_toks
                        if not stopped_by_seq:
                            flushed = detok.flush()
                            if flushed:
                                pending_text += flushed
                            if streamed_toks == 0 and not emitted_first and isinstance(res, dict):
                                fallback_text = res.get("text") or self.tokenizer.decode(
                                    toks, skip_special_tokens=True
                                )
                                if fallback_text:
                                    pending_text += fallback_text
                                    self.telemetry.on_token_emitted(spec_req_id)
                                    emitted_first = True
                            if stop_seqs and pending_text:
                                hit_pairs = [
                                    (pending_text.find(s), s)
                                    for s in stop_seqs
                                    if s in pending_text
                                ]
                                if hit_pairs:
                                    hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                                    pending_text = pending_text[:hit_pos]
                                    stopped_by_seq = True
                                    matched_stop_seq = hit_seq
                            if pending_text:
                                yield StreamChunk(text=pending_text)

                        t_e = time.perf_counter()
                        elapsed = max(1e-9, t_e - t_s)
                        self.telemetry.on_request_complete(
                            spec_req_id, completion_tokens=n_comp, now=t_e
                        )
                        completed_tel = True
                        spec_drafted = int(
                            res.get("drafted_tokens", res.get("spec_drafted", 0)) or 0
                        ) if isinstance(res, dict) else 0
                        spec_accepted = int(
                            res.get("accepted_tokens", res.get("spec_accepted", 0)) or 0
                        ) if isinstance(res, dict) else 0
                        if spec_drafted > 0:
                            self.telemetry.on_spec_step(
                                drafted=spec_drafted, accepted=spec_accepted
                            )
                        kv_ratio = (
                            float(res.get("kv_compression_ratio", 1.0))
                            if isinstance(res, dict)
                            else 1.0
                        )
                        finish_reason = (
                            "stop" if stopped_by_seq else ("length" if n_comp >= max_tokens else "stop")
                        )
                        yield StreamChunk(
                            text="",
                            finish_reason=finish_reason,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=n_comp,
                            tok_per_sec=(n_comp / elapsed) if n_comp else 0.0,
                            kv_compression_ratio=kv_ratio,
                            stop_sequence=matched_stop_seq,
                        )
                    finally:
                        stop_ev.set()
                        worker.join(timeout=5.0)
                        if not completed_tel:
                            self.telemetry.on_request_complete(
                                spec_req_id, completion_tokens=streamed_toks
                            )
                    return

                try:
                    res = self.step_backend.generate(input_ids, **gen_kw)
                except Exception:
                    self.telemetry.on_request_complete(spec_req_id, completion_tokens=0)
                    raise
                t_e = time.perf_counter()
                elapsed = max(1e-9, t_e - t_s)
                toks = res.get("token_ids", [])
                if toks:
                    self.telemetry.on_token_emitted(spec_req_id, now=t_e)
                self.telemetry.on_request_complete(spec_req_id, completion_tokens=len(toks), now=t_e)
                spec_drafted = int(res.get("drafted_tokens", res.get("spec_drafted", 0)) or 0)
                spec_accepted = int(res.get("accepted_tokens", res.get("spec_accepted", 0)) or 0)
                if spec_drafted > 0:
                    self.telemetry.on_spec_step(drafted=spec_drafted, accepted=spec_accepted)
                out_text = res.get("text") or self.tokenizer.decode(toks, skip_special_tokens=True)
                kv_ratio = float(res.get("kv_compression_ratio", 1.0))
                finish_reason = "length" if len(toks) >= max_tokens else "stop"
                if out_text:
                    yield StreamChunk(text=out_text)
                yield StreamChunk(
                    text="",
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(toks),
                    tok_per_sec=(len(toks) / elapsed) if toks else 0.0,
                    kv_compression_ratio=kv_ratio,
                )
            return

        use_eager_spec = (
            self.speculative is not None
            and callable(self.model)
            and (self.step_backend is None or self.speculative != "auto")
        )
        if use_eager_spec:
            from .speculative import SpeculativeConfig, SpeculativeDecoder

            decoder = getattr(self, "_spec_decoder", None)
            if (
                decoder is None
                or decoder.config.mode != self.speculative
                or decoder.config.batch_spec_threshold != self.batch_spec_threshold
                or decoder.config.batch_spec_min != self.batch_spec_min
            ):
                decoder = SpeculativeDecoder.from_engine(
                    self,
                    config=SpeculativeConfig(
                        mode=self.speculative,
                        batch_spec_threshold=self.batch_spec_threshold,
                        batch_spec_min=self.batch_spec_min,
                    ),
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

        starts_in_thinking = prompt.rstrip().endswith("<think>")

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
                fsm=fsm,
                dry_config=dry_config,
                overthinking_logit_bias=overthinking_logit_bias,
                min_p=min_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                loop_detect=loop_detect,
                starts_in_thinking=starts_in_thinking,
            )
            completed = False
            cancelled = False
            try:
                for chunk in req:
                    yield chunk
                completed = True
                return
            except RuntimeError as exc:
                if "did not return logits" not in str(exc):
                    raise
                if not cancelled:
                    req.cancel()
                    cancelled = True
                completed = True
                yield from self._stream_via_generate_fallback(
                    input_ids, max_tokens, temperature, top_p, stop_seqs
                )
                return
            except (BrokenPipeError, ConnectionResetError):
                if not cancelled:
                    req.cancel()
                    cancelled = True
                raise
            finally:
                if not completed and not cancelled:
                    req.cancel()
                    cancelled = True

        # Direct non-batched fallback when enable_continuous_batching=False.
        kv_cache = self._make_kv_cache()
        eos_id = _collect_eos_ids(self.tokenizer, self.model)
        holdback = max((len(s) - 1 for s in stop_seqs), default=0)
        prompt_list_direct = [int(t) for t in input_ids[0].detach().cpu().tolist()]
        dry_breakers_direct = (
            resolve_dry_breaker_ids(
                self.tokenizer,
                dry_config.sequence_breakers,
                dry_config.sequence_breaker_ids,
            )
            if (dry_config is not None and float(dry_config.multiplier) > 0.0)
            else frozenset()
        )
        direct_rng: torch.Generator | None = None
        if seed is not None:
            direct_rng = torch.Generator(device="cpu")
            direct_rng.manual_seed(int(seed))
        loop_detector = _make_loop_detector(bool(loop_detect))
        in_thinking = bool(starts_in_thinking)
        think_loop_escaped = False
        think_tail = ""
        injected_tokens: deque[int] = deque()

        t0 = time.perf_counter()
        with torch.no_grad():
            out = _forward_step(self.model, input_ids, kv_cache)
        t_prefill_done = time.perf_counter()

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
        matched_stop_seq: str | None = None
        finish_reason = "length"
        cur_ids = input_ids

        for step_idx in range(max_tokens):
            if injected_tokens:
                next_id = int(injected_tokens.popleft())
            else:
                l_use = out.logits[0, -1, :]
                if overthinking_logit_bias:
                    from .scale_tune import apply_overthinking_penalty

                    l_use = apply_overthinking_penalty(l_use, overthinking_logit_bias, in_place=False)
                if dry_config is not None and float(dry_config.multiplier) > 0.0:
                    l_use = apply_dry_repetition_penalty(
                        l_use,
                        prompt_list_direct + generated_ids,
                        dry_config,
                        dry_breakers_direct,
                        in_place=False,
                    )
                if fsm is not None and hasattr(fsm, "allowed_bitset"):
                    bitset = fsm.allowed_bitset(int(l_use.shape[-1]))
                    l_use = apply_fsm_logits_mask(l_use, bitset)
                next_id = _call_sample_next_token(
                    l_use,
                    temperature,
                    top_p,
                    min_p=min_p,
                    top_k=top_k,
                    seed=seed,
                    rng=direct_rng,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    token_history=generated_ids,
                )
            if _is_eos(next_id, eos_id):
                finish_reason = "stop"
                break

            escaped_now = False
            if loop_detector is not None and _loop_detector_triggered(loop_detector, next_id):
                if in_thinking and not think_loop_escaped:
                    think_loop_escaped = True
                    in_thinking = False
                    loop_detector = _reset_loop_detector(loop_detector)
                    close_ids = _encode_think_close_tokens(self.tokenizer)
                    if close_ids:
                        next_id = int(close_ids[0])
                        for cid in close_ids[1:]:
                            injected_tokens.append(int(cid))
                        escaped_now = True
                    else:
                        pending_text += "</think>\n"
                        escaped_now = True
                else:
                    generated_ids.append(next_id)
                    finish_reason = "repetition"
                    break

            generated_ids.append(next_id)
            if fsm is not None and hasattr(fsm, "advance"):
                fsm.advance(next_id)
            piece = detok.step(next_id)
            if piece:
                pending_text += piece
                if not escaped_now:
                    think_buf = think_tail + piece
                    if "<think>" in think_buf:
                        in_thinking = True
                    if "</think>" in think_buf:
                        in_thinking = False
                    think_tail = think_buf[-16:]

            if stop_seqs:
                hit_pairs = [(pending_text.find(s), s) for s in stop_seqs if s in pending_text]
                if hit_pairs:
                    hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                    clipped = pending_text[:hit_pos]
                    if clipped:
                        yield StreamChunk(text=clipped)
                    pending_text = ""
                    finish_reason = "stop"
                    stopped_by_seq = True
                    matched_stop_seq = hit_seq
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
                hit_pairs = [(pending_text.find(s), s) for s in stop_seqs if s in pending_text]
                if hit_pairs:
                    hit_pos, hit_seq = min(hit_pairs, key=lambda pair: pair[0])
                    pending_text = pending_text[:hit_pos]
                    finish_reason = "stop"
                    matched_stop_seq = hit_seq
            if pending_text:
                yield StreamChunk(text=pending_text)

        t_end = time.perf_counter()
        elapsed = max(1e-9, t_end - t0)
        prompt_ms = max(0.0, (t_prefill_done - t0) * 1000.0)
        predicted_ms = max(0.0, (t_end - t_prefill_done) * 1000.0)
        n_comp = len(generated_ids)
        kv_ratio = kv_cache.memory_stats()["compression_ratio"] if kv_cache is not None else 1.0
        yield StreamChunk(
            text="",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_comp,
            tok_per_sec=n_comp / elapsed,
            kv_compression_ratio=kv_ratio,
            stop_sequence=matched_stop_seq,
            cached_tokens=0,
            prompt_ms=prompt_ms,
            predicted_ms=predicted_ms,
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
        fsm: Any = None,
        dry_config: DRYPenaltyConfig | None = None,
        overthinking_logit_bias: dict[int, float] | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: Sequence[str] | None = None,
        loop_detect: bool = True,
        response_format: dict[str, Any] | None = None,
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
            fsm=fsm,
            dry_config=dry_config,
            overthinking_logit_bias=overthinking_logit_bias,
            min_p=min_p,
            top_k=top_k,
            seed=seed,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_sequence_breakers=dry_sequence_breakers,
            loop_detect=loop_detect,
            response_format=response_format,
        ):
            if chunk.text:
                parts.append(chunk.text)
            last = chunk

        assert last is not None
        return {
            "text": "".join(parts),
            "finish_reason": last.finish_reason or "stop",
            "stop_sequence": last.stop_sequence,
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": last.completion_tokens,
            "total_tokens": last.prompt_tokens + last.completion_tokens,
            "tok_per_sec": last.tok_per_sec,
            "kv_compression_ratio": last.kv_compression_ratio,
            "cached_tokens": int(getattr(last, "cached_tokens", 0) or 0),
            "prompt_ms": float(getattr(last, "prompt_ms", 0.0) or 0.0),
            "predicted_ms": float(getattr(last, "predicted_ms", 0.0) or 0.0),
            "reasoning_tokens": int(getattr(last, "reasoning_tokens", 0) or 0),
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
        fsm: Any = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: Sequence[str] | None = None,
        loop_detect: bool = True,
        response_format: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        prompt = self.format_chat(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=chat_template_kwargs,
        )
        yield from self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
            fsm=fsm,
            min_p=min_p,
            top_k=top_k,
            seed=seed,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_sequence_breakers=dry_sequence_breakers,
            loop_detect=loop_detect,
            response_format=response_format,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
        fsm: Any = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: Sequence[str] | None = None,
        loop_detect: bool = True,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt = self.format_chat(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=chat_template_kwargs,
        )
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
            fsm=fsm,
            min_p=min_p,
            top_k=top_k,
            seed=seed,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_sequence_breakers=dry_sequence_breakers,
            loop_detect=loop_detect,
            response_format=response_format,
        )

    def stats(self) -> dict[str, Any]:
        return self.scheduler.stats()

    def metrics_prometheus(self) -> str:
        if hasattr(self.scheduler, "metrics_prometheus"):
            return self.scheduler.metrics_prometheus()
        return self.telemetry.to_prometheus()

    def close(self) -> None:
        self.scheduler.stop()


class MateHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        engine: MateEngine,
        verbose: bool = False,
        *,
        api_key: str | None = None,
        idle_unload_seconds: float = 0.0,
    ) -> None:
        self.engine = engine
        self.verbose = verbose
        resolved_key = api_key if api_key is not None else os.environ.get("MATE_API_KEY")
        self.api_key: str | None = str(resolved_key) if resolved_key else None
        self.idle_unload_seconds: float = max(0.0, float(idle_unload_seconds or 0.0))
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        super().__init__(server_address, handler_cls)
        if self.idle_unload_seconds > 0.0:
            self._watchdog_thread = threading.Thread(
                target=self._idle_watchdog_loop,
                name="mate_idle_unload_watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _idle_watchdog_loop(self) -> None:
        interval = min(5.0, max(0.05, self.idle_unload_seconds / 4.0))
        while not self._watchdog_stop.wait(timeout=interval):
            eng = self.engine
            if getattr(eng, "_unloaded", False):
                continue
            last_act = getattr(eng, "_last_activity", None)
            if last_act is None:
                continue
            if (time.monotonic() - float(last_act)) >= self.idle_unload_seconds:
                unload_fn = getattr(eng, "unload", None)
                if callable(unload_fn):
                    try:
                        unload_fn()
                    except Exception:
                        pass

    def server_close(self) -> None:
        self._watchdog_stop.set()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=2.0)
        try:
            self.engine.close()
        finally:
            super().server_close()


class _MateRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: MateHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _check_auth(self, path: str) -> bool:
        expected = getattr(self.server, "api_key", None)
        protected_prefixes = (
            "/v1/",
            "/compatible-mode/v1/",
            "/api/v1/",
            "/v1beta/",
            "/api/",
        )
        if not expected or not path.startswith(protected_prefixes):
            return True
        provided: str | None = None
        auth_header = self.headers.get("Authorization") if self.headers else None
        if isinstance(auth_header, str):
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                provided = parts[1].strip()
        if provided is None and self.headers:
            for header_name in ("x-api-key", "x-goog-api-key"):
                x_key = self.headers.get(header_name)
                if isinstance(x_key, str) and x_key.strip():
                    provided = x_key.strip()
                    break
        if provided is None:
            qs = parse_qs(urlsplit(self.path).query)
            q_keys = qs.get("key")
            if q_keys and q_keys[0].strip():
                provided = q_keys[0].strip()
        if provided is None or not hmac.compare_digest(provided, str(expected)):
            self._send_error_json(401, "invalid or missing API key", err_type="authentication_error")
            return False
        return True

    def _send_cors_headers(self) -> None:
        allow_headers = [
            "Content-Type",
            "Authorization",
            "X-Tenant-Id",
            "x-api-key",
            "x-goog-api-key",
            "anthropic-version",
            "anthropic-beta",
            "X-DashScope-SSE",
            "X-DashScope-Async",
            "X-DashScope-DataInspection",
        ]
        req_headers = self.headers.get("Access-Control-Request-Headers") if self.headers else None
        if req_headers:
            seen = {h.lower() for h in allow_headers}
            for raw_h in req_headers.split(","):
                header_name = raw_h.strip()
                if header_name and header_name.lower() not in seen:
                    allow_headers.append(header_name)
                    seen.add(header_name.lower())
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", ", ".join(allow_headers))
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

    def _send_text(
        self,
        status: int,
        text: str,
        content_type: str = "text/plain; version=0.0.4; charset=utf-8",
    ) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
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

    def _write_sse_event(self, event: str, data: str | dict[str, Any]) -> None:
        text = data if isinstance(data, str) else json.dumps(data)
        self.wfile.write(f"event: {event}\ndata: {text}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _read_chunked_body(self) -> bytes | None:
        chunks: list[bytes] = []
        while True:
            line = self.rfile.readline()
            if not line:
                self._send_error_json(400, "unexpected EOF in chunked body")
                return None
            size_part = line.split(b";", 1)[0].strip()
            try:
                chunk_size = int(size_part, 16)
            except ValueError:
                self._send_error_json(400, "invalid chunk size in chunked body")
                return None
            if chunk_size < 0:
                self._send_error_json(400, "invalid chunk size in chunked body")
                return None
            if chunk_size == 0:
                while True:
                    trailer = self.rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            data = self.rfile.read(chunk_size)
            if len(data) < chunk_size:
                self._send_error_json(400, "truncated chunk in chunked body")
                return None
            chunks.append(data)
            crlf = self.rfile.readline()
            if crlf not in (b"\r\n", b"\n"):
                self._send_error_json(400, "malformed chunk delimiter in chunked body")
                return None
        return b"".join(chunks)

    def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        transfer_encoding = str(self.headers.get("Transfer-Encoding") or "").lower()
        if raw_len is not None:
            try:
                n_bytes = int(raw_len)
            except ValueError:
                self._send_error_json(400, "invalid Content-Length header")
                return None
            raw = self.rfile.read(max(0, n_bytes))
            if allow_empty and not raw.strip():
                return {}
        elif "chunked" in transfer_encoding:
            chunked_raw = self._read_chunked_body()
            if chunked_raw is None:
                return None
            raw = chunked_raw
            if allow_empty and not raw.strip():
                return {}
        else:
            if allow_empty:
                return {}
            self._send_error_json(400, "missing Content-Length header")
            return None
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(400, f"invalid JSON body: {exc}")
            return None
        if not isinstance(obj, dict):
            self._send_error_json(400, "JSON body must be an object")
            return None
        return obj

    def _parse_sampling_params(self, body: dict[str, Any]) -> dict[str, Any] | None:
        raw_max = body.get("max_completion_tokens")
        max_field = "max_completion_tokens"
        if raw_max is None:
            raw_max = body.get("max_tokens")
            max_field = "max_tokens"
        if raw_max is None:
            engine = getattr(self.server, "engine", None)
            max_seq = int(getattr(engine, "max_seq_len", 2048) or 2048)
            max_tokens = min(2048, max(1, max_seq))
        elif isinstance(raw_max, bool) or not isinstance(raw_max, int):
            self._send_error_json(400, f"field '{max_field}' must be an integer")
            return None
        else:
            max_tokens = int(raw_max)

        raw_temp = body.get("temperature")
        if raw_temp is None:
            temperature = 0.0
        elif isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            self._send_error_json(400, "field 'temperature' must be a number")
            return None
        else:
            temperature = float(raw_temp)

        raw_top_p = body.get("top_p")
        if raw_top_p is None:
            top_p = 1.0
        elif isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            self._send_error_json(400, "field 'top_p' must be a number")
            return None
        else:
            top_p = float(raw_top_p)

        stop = body.get("stop")
        if stop is not None:
            if isinstance(stop, str):
                pass
            elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
                pass
            else:
                self._send_error_json(400, "field 'stop' must be a string, list of strings, or null")
                return None

        raw_min_p = body.get("min_p")
        if raw_min_p is None:
            min_p = 0.0
        elif isinstance(raw_min_p, bool) or not isinstance(raw_min_p, (int, float)):
            self._send_error_json(400, "field 'min_p' must be a number")
            return None
        else:
            min_p = float(raw_min_p)
            if min_p < 0.0 or min_p > 1.0:
                self._send_error_json(400, "field 'min_p' must be between 0.0 and 1.0")
                return None

        raw_top_k = body.get("top_k")
        if raw_top_k is None:
            top_k = 0
        elif isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 0:
            self._send_error_json(400, "field 'top_k' must be a non-negative integer")
            return None
        else:
            top_k = int(raw_top_k)

        raw_seed = body.get("seed")
        if raw_seed is None:
            seed: int | None = None
        elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            self._send_error_json(400, "field 'seed' must be an integer or null")
            return None
        else:
            seed = int(raw_seed)

        raw_rep = body.get("repetition_penalty")
        if raw_rep is None:
            repetition_penalty = 1.0
        elif isinstance(raw_rep, bool) or not isinstance(raw_rep, (int, float)) or float(raw_rep) <= 0.0:
            self._send_error_json(400, "field 'repetition_penalty' must be a positive number")
            return None
        else:
            repetition_penalty = float(raw_rep)

        raw_pres = body.get("presence_penalty")
        if raw_pres is None:
            presence_penalty = 0.0
        elif isinstance(raw_pres, bool) or not isinstance(raw_pres, (int, float)):
            self._send_error_json(400, "field 'presence_penalty' must be a number")
            return None
        else:
            presence_penalty = float(raw_pres)

        raw_freq = body.get("frequency_penalty")
        if raw_freq is None:
            frequency_penalty = 0.0
        elif isinstance(raw_freq, bool) or not isinstance(raw_freq, (int, float)):
            self._send_error_json(400, "field 'frequency_penalty' must be a number")
            return None
        else:
            frequency_penalty = float(raw_freq)

        raw_dry_mult = body.get("dry_multiplier")
        if raw_dry_mult is None:
            dry_multiplier = 0.0
        elif isinstance(raw_dry_mult, bool) or not isinstance(raw_dry_mult, (int, float)) or float(raw_dry_mult) < 0.0:
            self._send_error_json(400, "field 'dry_multiplier' must be a non-negative number")
            return None
        else:
            dry_multiplier = float(raw_dry_mult)

        raw_dry_base = body.get("dry_base")
        if raw_dry_base is None:
            dry_base = 1.75
        elif isinstance(raw_dry_base, bool) or not isinstance(raw_dry_base, (int, float)) or float(raw_dry_base) <= 0.0:
            self._send_error_json(400, "field 'dry_base' must be a positive number")
            return None
        else:
            dry_base = float(raw_dry_base)

        raw_dry_al = body.get("dry_allowed_length")
        if raw_dry_al is None:
            dry_allowed_length = 2
        elif isinstance(raw_dry_al, bool) or not isinstance(raw_dry_al, int) or raw_dry_al < 0:
            self._send_error_json(400, "field 'dry_allowed_length' must be a non-negative integer")
            return None
        else:
            dry_allowed_length = int(raw_dry_al)

        raw_dry_breakers = body.get("dry_sequence_breakers")
        if raw_dry_breakers is None:
            dry_sequence_breakers: list[str] | None = None
        elif isinstance(raw_dry_breakers, list) and all(isinstance(s, str) for s in raw_dry_breakers):
            dry_sequence_breakers = list(raw_dry_breakers)
        else:
            self._send_error_json(400, "field 'dry_sequence_breakers' must be a list of strings or null")
            return None

        raw_loop_detect = body.get("loop_detect")
        if raw_loop_detect is None:
            loop_detect = True
        elif not isinstance(raw_loop_detect, bool):
            self._send_error_json(400, "field 'loop_detect' must be a boolean")
            return None
        else:
            loop_detect = raw_loop_detect

        raw_rf = body.get("response_format")
        if raw_rf is None:
            response_format: dict[str, Any] | None = None
        elif isinstance(raw_rf, dict):
            response_format = dict(raw_rf)
        else:
            self._send_error_json(400, "field 'response_format' must be an object or null")
            return None

        return {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop,
            "min_p": min_p,
            "top_k": top_k,
            "seed": seed,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "dry_multiplier": dry_multiplier,
            "dry_base": dry_base,
            "dry_allowed_length": dry_allowed_length,
            "dry_sequence_breakers": dry_sequence_breakers,
            "loop_detect": loop_detect,
            "response_format": response_format,
        }

    def _filter_engine_sampling_kwargs(
        self,
        fn: Any,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Pass only the extended sampling kwargs that target engine callable accepts."""
        param_names, has_var_kw = _get_callable_signature_info(fn)
        extra_keys = (
            "min_p",
            "top_k",
            "seed",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_sequence_breakers",
            "loop_detect",
            "response_format",
        )
        out: dict[str, Any] = {}
        for k in extra_keys:
            if has_var_kw or k in param_names:
                out[k] = params[k]
        return out

    def _parse_thinking_controls(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Parse thinking/reasoning controls across OpenAI, Qwen/DashScope, Anthropic, Gemini, and Ollama styles."""
        merged: dict[str, Any] = dict(body)
        raw_extra = body.get("extra_body")
        if raw_extra is not None:
            if not isinstance(raw_extra, dict):
                self._send_error_json(400, "field 'extra_body' must be an object")
                return None
            for ek, ev in raw_extra.items():
                if ek not in merged or merged[ek] is None:
                    merged[ek] = ev

        def _norm_effort(raw_val: Any, field_name: str) -> tuple[bool, str | None]:
            if not isinstance(raw_val, str):
                self._send_error_json(
                    400,
                    f"field '{field_name}' must be one of 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'auto'",
                )
                return False, None
            val = raw_val.strip().lower()
            if val in ("off", "disabled", "none"):
                return True, "none"
            if val == "max":
                return True, "xhigh"
            if val in ("minimal", "low", "medium", "high", "xhigh", "auto"):
                return True, val
            self._send_error_json(
                400,
                f"field '{field_name}' must be one of 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'auto'",
            )
            return False, None

        enable_thinking: bool | None = None
        reasoning_effort: str | None = None
        thinking_budget: int | None = None
        include_thoughts: bool = True
        chat_template_kwargs: dict[str, Any] | None = None

        raw_ctk = merged.get("chat_template_kwargs")
        if raw_ctk is not None:
            if not isinstance(raw_ctk, dict):
                self._send_error_json(400, "field 'chat_template_kwargs' must be an object")
                return None
            chat_template_kwargs = dict(raw_ctk)
            if "enable_thinking" in chat_template_kwargs and chat_template_kwargs["enable_thinking"] is not None:
                if not isinstance(chat_template_kwargs["enable_thinking"], bool):
                    self._send_error_json(
                        400, "field 'chat_template_kwargs.enable_thinking' must be a boolean"
                    )
                    return None
                enable_thinking = chat_template_kwargs["enable_thinking"]
            if "reasoning_effort" in chat_template_kwargs and chat_template_kwargs["reasoning_effort"] is not None:
                ok, eff = _norm_effort(
                    chat_template_kwargs["reasoning_effort"], "chat_template_kwargs.reasoning_effort"
                )
                if not ok:
                    return None
                reasoning_effort = eff

        raw_thinking_cfg = merged.get("thinking_config", merged.get("thinkingConfig"))
        if raw_thinking_cfg is not None:
            if not isinstance(raw_thinking_cfg, dict):
                self._send_error_json(400, "field 'thinking_config' must be an object")
                return None
            raw_cfg_budget = raw_thinking_cfg.get(
                "thinking_budget", raw_thinking_cfg.get("thinkingBudget")
            )
            if raw_cfg_budget is not None:
                if isinstance(raw_cfg_budget, bool) or not isinstance(raw_cfg_budget, int):
                    self._send_error_json(400, "field 'thinking_config.thinkingBudget' must be an integer")
                    return None
                if raw_cfg_budget == 0:
                    enable_thinking = False
                    thinking_budget = 0
                elif raw_cfg_budget > 0:
                    enable_thinking = True
                    thinking_budget = int(raw_cfg_budget)
                else:
                    enable_thinking = True
            raw_cfg_level = raw_thinking_cfg.get(
                "thinking_level", raw_thinking_cfg.get("thinkingLevel")
            )
            if raw_cfg_level is not None:
                ok, eff = _norm_effort(raw_cfg_level, "thinking_config.thinkingLevel")
                if not ok:
                    return None
                reasoning_effort = eff
            raw_inc = raw_thinking_cfg.get(
                "include_thoughts", raw_thinking_cfg.get("includeThoughts")
            )
            if isinstance(raw_inc, bool):
                include_thoughts = raw_inc

        raw_reasoning = merged.get("reasoning")
        if raw_reasoning is not None:
            if isinstance(raw_reasoning, bool):
                enable_thinking = raw_reasoning
            elif isinstance(raw_reasoning, dict):
                if raw_reasoning.get("effort") is not None:
                    ok, eff = _norm_effort(raw_reasoning["effort"], "reasoning.effort")
                    if not ok:
                        return None
                    reasoning_effort = eff
                if raw_reasoning.get("enabled") is not None:
                    if not isinstance(raw_reasoning["enabled"], bool):
                        self._send_error_json(400, "field 'reasoning.enabled' must be a boolean")
                        return None
                    enable_thinking = raw_reasoning["enabled"]
                if raw_reasoning.get("max_tokens") is not None:
                    rmax = raw_reasoning["max_tokens"]
                    if isinstance(rmax, bool) or not isinstance(rmax, int) or rmax < 0:
                        self._send_error_json(
                            400, "field 'reasoning.max_tokens' must be a non-negative integer"
                        )
                        return None
                    thinking_budget = int(rmax)
                    if enable_thinking is None:
                        enable_thinking = thinking_budget > 0
                if isinstance(raw_reasoning.get("exclude"), bool) and raw_reasoning["exclude"]:
                    include_thoughts = False
            else:
                self._send_error_json(400, "field 'reasoning' must be an object or boolean")
                return None

        raw_thinking = merged.get("thinking")
        if raw_thinking is not None:
            if isinstance(raw_thinking, bool):
                enable_thinking = raw_thinking
            elif isinstance(raw_thinking, dict):
                tt = str(raw_thinking.get("type", "enabled")).strip().lower()
                if tt in ("disabled", "none", "off"):
                    enable_thinking = False
                elif tt in ("enabled", "adaptive", "auto"):
                    enable_thinking = True
                else:
                    self._send_error_json(
                        400,
                        f"unsupported thinking.type {tt!r}; expected 'enabled', 'adaptive', or 'disabled'",
                    )
                    return None
                raw_bt = raw_thinking.get("budget_tokens")
                if raw_bt is not None:
                    if isinstance(raw_bt, bool) or not isinstance(raw_bt, int) or raw_bt < 0:
                        self._send_error_json(
                            400, "field 'thinking.budget_tokens' must be a non-negative integer"
                        )
                        return None
                    thinking_budget = int(raw_bt)
            else:
                self._send_error_json(400, "field 'thinking' must be an object or boolean")
                return None

        raw_think = merged.get("think")
        if raw_think is not None:
            if isinstance(raw_think, bool):
                enable_thinking = raw_think
            elif isinstance(raw_think, str):
                ok, eff = _norm_effort(raw_think, "think")
                if not ok:
                    return None
                reasoning_effort = eff
            else:
                self._send_error_json(400, "field 'think' must be a boolean or effort string")
                return None

        raw_reasoning_effort = merged.get("reasoning_effort")
        if raw_reasoning_effort is not None:
            ok, eff = _norm_effort(raw_reasoning_effort, "reasoning_effort")
            if not ok:
                return None
            reasoning_effort = eff

        raw_enable_thinking = merged.get("enable_thinking")
        if raw_enable_thinking is not None:
            if not isinstance(raw_enable_thinking, bool):
                self._send_error_json(400, "field 'enable_thinking' must be a boolean")
                return None
            enable_thinking = raw_enable_thinking

        raw_budget = merged.get("thinking_budget")
        if raw_budget is not None:
            if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 0:
                self._send_error_json(400, "field 'thinking_budget' must be a non-negative integer")
                return None
            thinking_budget = int(raw_budget)
            if enable_thinking is None:
                enable_thinking = thinking_budget > 0

        if reasoning_effort == "none" and enable_thinking is None:
            enable_thinking = False
        elif reasoning_effort in ("minimal", "low", "medium", "high", "xhigh") and enable_thinking is None:
            enable_thinking = True
        elif enable_thinking is False and reasoning_effort is None:
            reasoning_effort = "none"

        return {
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "thinking_budget": thinking_budget,
            "include_thoughts": include_thoughts,
            "chat_template_kwargs": chat_template_kwargs,
        }

    def _normalize_chat_messages(self, raw_messages: Any) -> list[dict[str, Any]] | None:
        if not isinstance(raw_messages, list) or not raw_messages:
            self._send_error_json(400, "field 'messages' must be a non-empty list")
            return None
        messages: list[dict[str, Any]] = []
        for entry in raw_messages:
            if not isinstance(entry, dict):
                self._send_error_json(400, "each entry in 'messages' must be an object")
                return None
            msg = dict(entry)
            if msg.get("role") == "developer":
                msg["role"] = "system"
            if msg.get("role") == "assistant" and "reasoning_content" in entry:
                rc = entry["reasoning_content"]
                if rc is not None:
                    msg["reasoning_content"] = rc if isinstance(rc, str) else str(rc)
            raw_content = msg.get("content")
            if raw_content is None:
                content_str = ""
            elif isinstance(raw_content, str):
                content_str = raw_content
            elif isinstance(raw_content, list):
                parts: list[str] = []
                for item in raw_content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict) and item.get("type") == "text":
                        txt = item.get("text")
                        if isinstance(txt, str):
                            parts.append(txt)
                content_str = "\n".join(parts)
            else:
                content_str = str(raw_content)

            if (
                msg.get("role") == "assistant"
                and not content_str
                and isinstance(msg.get("tool_calls"), list)
                and msg["tool_calls"]
            ):
                tc_blocks: list[str] = []
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        tc_name = fn.get("name")
                        tc_args = fn.get("arguments", {})
                    else:
                        tc_name = tc.get("name")
                        tc_args = tc.get("arguments", {})
                    if not isinstance(tc_name, str) or not tc_name.strip():
                        continue
                    if isinstance(tc_args, str):
                        try:
                            parsed_args: Any = json.loads(tc_args) if tc_args.strip() else {}
                        except json.JSONDecodeError:
                            parsed_args = {"raw": tc_args}
                    elif isinstance(tc_args, dict):
                        parsed_args = tc_args
                    else:
                        parsed_args = {}
                    payload = json.dumps(
                        {"name": tc_name.strip(), "arguments": parsed_args},
                        ensure_ascii=False,
                    )
                    tc_blocks.append(f"<tool_call>{payload}</tool_call>")
                if tc_blocks:
                    content_str = "\n".join(tc_blocks)

            msg["content"] = content_str
            messages.append(msg)
        return messages

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if not self._check_auth(path):
            return
        engine = self.server.engine
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": engine.model_name,
                    "backend": "mate",
                    "loaded": not bool(getattr(engine, "_unloaded", False)),
                },
            )
            return
        if path == "/props":
            n_ctx = int(getattr(engine, "max_seq_len", 4096) or 4096)
            sched = getattr(engine, "scheduler", None)
            total_slots = int(getattr(sched, "max_batch_size", 1) or 1)
            tok = getattr(engine, "tokenizer", None)
            chat_template = getattr(tok, "chat_template", None) or ""
            profile = _infer_model_api_profile(engine)
            self._send_json(
                200,
                {
                    "default_generation_settings": {"n_ctx": n_ctx},
                    "total_slots": total_slots,
                    "model_alias": engine.model_name,
                    "chat_template": chat_template,
                    "api_style": profile["native_api_style"],
                    "api_styles": profile["api_styles"],
                    "capabilities": profile["capabilities"],
                    "supported_parameters": profile["supported_parameters"],
                },
            )
            return
        if path == "/metrics":
            self._send_text(200, engine.metrics_prometheus())
            return
        if path == "/v1/stats":
            self._send_json(200, engine.stats())
            return
        if path in ("/v1/models", "/compatible-mode/v1/models"):
            n_ctx = int(getattr(engine, "max_seq_len", 4096) or 4096)
            n_vocab = _infer_vocab_size(engine)
            profile = _infer_model_api_profile(engine)
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": engine.model_name,
                            "object": "model",
                            "created": engine._created,
                            "owned_by": "mate",
                            "max_model_len": n_ctx,
                            "context_length": n_ctx,
                            "api_style": profile["native_api_style"],
                            "api_styles": profile["api_styles"],
                            "family": profile["family"],
                            "thinking_tags": profile["thinking_tags"],
                            "capabilities": profile["capabilities"],
                            "supported_parameters": profile["supported_parameters"],
                            "meta": {
                                "n_ctx": n_ctx,
                                "n_vocab": n_vocab,
                            },
                        }
                    ],
                },
            )
            return
        if path == "/v1beta/models" or path.startswith("/v1beta/models/"):
            self._handle_gemini_models(path)
            return
        if path == "/api/tags":
            self._handle_ollama_tags()
            return
        self._send_error_json(404, f"unknown route: {path}")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if not self._check_auth(path):
            return
        if path in ("/v1/completions", "/compatible-mode/v1/completions"):
            self._handle_completions()
            return
        if path in ("/v1/chat/completions", "/compatible-mode/v1/chat/completions"):
            self._handle_chat_completions()
            return
        if path == "/api/v1/services/aigc/text-generation/generation":
            self._handle_dashscope_generation()
            return
        if path.startswith("/v1beta/models/") and (
            path.endswith(":generateContent") or path.endswith(":streamGenerateContent")
        ):
            self._handle_gemini_generate(path)
            return
        if path == "/api/chat":
            self._handle_ollama_chat()
            return
        if path == "/api/show":
            self._handle_ollama_show()
            return
        if path == "/v1/messages":
            self._handle_anthropic_messages()
            return
        if path == "/v1/messages/count_tokens":
            self._handle_anthropic_count_tokens()
            return
        if path == "/v1/responses":
            self._handle_responses()
            return
        if path in ("/v1/token/encode", "/tokenize"):
            self._handle_token_encode()
            return
        if path in ("/v1/token/decode", "/detokenize"):
            self._handle_token_decode()
            return
        if path == "/v1/apply-template":
            self._handle_apply_template()
            return
        if path == "/v1/model/load":
            self._handle_model_load()
            return
        if path == "/v1/model/unload":
            self._handle_model_unload()
            return
        self._send_error_json(404, f"unknown route: {path}")

    def _handle_token_encode(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        text = body.get("content")
        if text is None:
            text = body.get("text")
        if text is None:
            text = body.get("prompt")
        if not isinstance(text, str):
            self._send_error_json(400, "field 'content' (or 'text') must be a string")
            return
        add_special = bool(body.get("add_special", body.get("add_special_tokens", False)))
        engine = self.server.engine
        tokens = _encode_tokens_safe(
            getattr(engine, "tokenizer", None), text, add_special_tokens=add_special
        )
        self._send_json(200, {"tokens": tokens, "count": len(tokens)})

    def _handle_token_decode(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        tokens = body.get("tokens")
        if not isinstance(tokens, list) or not all(
            isinstance(t, int) and not isinstance(t, bool) for t in tokens
        ):
            self._send_error_json(400, "field 'tokens' must be a list of integers")
            return
        skip_special = bool(body.get("skip_special_tokens", True))
        engine = self.server.engine
        text = _decode_tokens_safe(
            getattr(engine, "tokenizer", None), tokens, skip_special_tokens=skip_special
        )
        self._send_json(200, {"content": text, "text": text})

    def _handle_apply_template(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        messages = self._normalize_chat_messages(body.get("messages"))
        if messages is None:
            return
        tools = body.get("tools")
        if tools is not None and not isinstance(tools, list):
            self._send_error_json(400, "field 'tools' must be a list or null")
            return
        thinking_ctrl = self._parse_thinking_controls(body)
        if thinking_ctrl is None:
            return
        engine = self.server.engine
        format_chat_fn = getattr(engine, "format_chat", None)
        if callable(format_chat_fn):
            prompt = format_chat_fn(
                messages,
                tools=tools,
                enable_thinking=thinking_ctrl["enable_thinking"],
                reasoning_effort=thinking_ctrl["reasoning_effort"],
                chat_template_kwargs=thinking_ctrl["chat_template_kwargs"],
            )
        else:
            prompt = _format_chat_fallback(messages)
        self._send_json(200, {"prompt": prompt})

    def _handle_model_unload(self) -> None:
        engine = self.server.engine
        unload_fn = getattr(engine, "unload", None)
        if not callable(unload_fn):
            self._send_error_json(501, "engine does not support model unload", err_type="not_implemented_error")
            return
        try:
            res = unload_fn()
        except Exception as exc:
            self._send_error_json(500, f"failed to unload model: {exc}", err_type="api_error")
            return
        self._send_json(200, res if isinstance(res, dict) else {"status": "unloaded", "model": engine.model_name})

    def _handle_model_load(self) -> None:
        body = self._read_json_body(allow_empty=True)
        if body is None:
            return
        engine = self.server.engine
        reload_fn = getattr(engine, "reload", None)
        if not callable(reload_fn):
            self._send_error_json(501, "engine does not support model reload", err_type="not_implemented_error")
            return
        model_id = body.get("model") or body.get("model_id") or engine.model_name
        reload_kw: dict[str, Any] = {}
        for k in ("quantize_bits", "checkpoint", "device", "dtype", "offline", "include_mtp"):
            if k in body and body[k] is not None:
                reload_kw[k] = body[k]
        try:
            res = reload_fn(str(model_id), **reload_kw)
        except Exception as exc:
            self._send_error_json(500, f"failed to load model: {exc}", err_type="api_error")
            return
        self._send_json(200, res if isinstance(res, dict) else {"status": "loaded", "model": engine.model_name})

    def _handle_responses(self) -> None:
        try:
            from .responses_api import (
                ResponsesStreamEmitter,
                build_responses_object,
                parse_responses_request,
            )
        except ImportError:
            self._send_error_json(
                501,
                "OpenAI /v1/responses API is not available in this build",
                err_type="not_implemented_error",
            )
            return

        body = self._read_json_body()
        if body is None:
            return
        engine = self.server.engine
        try:
            p_names, has_var_kw = _get_callable_signature_info(parse_responses_request)
            parse_kw: dict[str, Any] = {}
            if has_var_kw or "default_model" in p_names:
                parse_kw["default_model"] = engine.model_name
            parsed = parse_responses_request(body, **parse_kw)
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        except Exception as exc:
            self._send_error_json(400, f"invalid responses request: {exc}")
            return

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        messages = _get(parsed, "messages")
        prompt = _get(parsed, "prompt")
        if prompt is None:
            if isinstance(messages, list) and messages:
                fmt_kw: dict[str, Any] = {
                    "tools": _get(parsed, "tools"),
                    "enable_thinking": _get(parsed, "enable_thinking"),
                    "reasoning_effort": _get(parsed, "reasoning_effort"),
                }
                ctk = _get(parsed, "chat_template_kwargs")
                if ctk is not None:
                    fmt_p, fmt_vkw = _get_callable_signature_info(engine.format_chat)
                    if fmt_vkw or "chat_template_kwargs" in fmt_p:
                        fmt_kw["chat_template_kwargs"] = ctk
                prompt = engine.format_chat(messages, **fmt_kw)
            else:
                raw_in = _get(parsed, "input", body.get("input", ""))
                prompt = raw_in if isinstance(raw_in, str) else json.dumps(raw_in)

        max_tokens = int(
            _get(parsed, "max_output_tokens")
            or _get(parsed, "max_tokens")
            or min(2048, max(1, int(getattr(engine, "max_seq_len", 2048) or 2048)))
        )
        temperature = float(_get(parsed, "temperature", 0.0) or 0.0)
        top_p = float(_get(parsed, "top_p", 1.0) or 1.0)
        stop = _get(parsed, "stop")
        stream = bool(_get(parsed, "stream", body.get("stream", False)))
        model_id = str(_get(parsed, "model") or engine.model_name)
        tenant_id = str(_get(parsed, "tenant_id") or self.headers.get("X-Tenant-Id") or "")
        thinking_budget = _get(parsed, "thinking_budget")
        start_in_thinking, initial_think_tag = detect_prompt_thinking_state(prompt)

        if not stream:
            try:
                res = engine.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    tenant_id=tenant_id,
                )
                parser = StreamParser(
                    start_in_thinking=start_in_thinking,
                    initial_think_tag=initial_think_tag,
                    call_id_factory=lambda _idx: f"call_{uuid.uuid4().hex[:24]}",
                )
                events = parser.feed(str(res.get("text", "")))
                events.extend(parser.flush())
                budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
                text_parts: list[str] = []
                think_parts: list[str] = []
                tool_calls_out: list[dict[str, Any]] = []
                for ev in events:
                    if isinstance(ev, TextDelta):
                        text_parts.append(ev.text)
                    elif isinstance(ev, ThinkDelta):
                        if not budget_enforcer.exceeded:
                            think_parts.append(ev.text)
                            budget_enforcer.consume_reasoning(ev.text, n_tokens=max(1, len(ev.text.split())))
                    elif isinstance(ev, ToolCallEnd):
                        tool_calls_out.append(
                            {
                                "id": ev.id,
                                "type": "function",
                                "function": {"name": ev.name, "arguments": ev.raw_arguments},
                            }
                        )
                think_text = "".join(think_parts)
                tokenizer = getattr(engine, "tokenizer", None)
                reasoning_tokens = int(res.get("reasoning_tokens", 0) or 0)
                if think_text and reasoning_tokens == 0:
                    reasoning_tokens = len(_encode_tokens_safe(tokenizer, think_text)) or len(
                        think_text.split()
                    )
                status = "incomplete" if res.get("finish_reason") == "length" else "completed"
                payload = build_responses_object(
                    model=model_id,
                    text="".join(text_parts),
                    reasoning=think_text,
                    tool_calls=tool_calls_out or None,
                    input_tokens=int(res.get("prompt_tokens", 0) or 0),
                    output_tokens=int(res.get("completion_tokens", 0) or 0),
                    cached_tokens=int(res.get("cached_tokens", 0) or 0),
                    reasoning_tokens=reasoning_tokens,
                    status=status,
                )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            self._send_json(200, payload)
            return

        try:
            emitter = ResponsesStreamEmitter(model=model_id)
            parser = StreamParser(
                start_in_thinking=start_in_thinking,
                initial_think_tag=initial_think_tag,
                call_id_factory=lambda _idx: f"call_{uuid.uuid4().hex[:24]}",
            )
            budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
            gen = engine.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
            )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        self._start_sse()
        last_chunk: Any = None
        think_parts_s: list[str] = []
        tokenizer = getattr(engine, "tokenizer", None)
        try:
            def _emit_events(evs: Any) -> None:
                if not evs:
                    return
                for ev in evs:
                    if isinstance(ev, tuple) and len(ev) == 2:
                        self._write_sse_event(str(ev[0]), ev[1])
                    elif isinstance(ev, dict):
                        ev_type = ev.get("type")
                        if isinstance(ev_type, str):
                            self._write_sse_event(ev_type, ev)
                        else:
                            self._write_sse(ev)

            def _filter_budget(pevs: list[Any]) -> list[Any]:
                kept: list[Any] = []
                for pev in pevs:
                    if isinstance(pev, ThinkDelta):
                        if not pev.text or budget_enforcer.exceeded:
                            continue
                        think_parts_s.append(pev.text)
                        budget_enforcer.consume_reasoning(pev.text, n_tokens=1)
                    kept.append(pev)
                return kept

            def _process_chunk(chunk: Any) -> None:
                nonlocal last_chunk
                last_chunk = chunk
                if chunk.text:
                    pevs = _filter_budget(parser.feed(chunk.text))
                    _emit_events(emitter.feed_stream_events(pevs))

            _emit_events(emitter.start())
            if first_chunk is not None:
                _process_chunk(first_chunk)
                for chunk in gen:
                    _process_chunk(chunk)
            flushed_evs = _filter_budget(parser.flush())
            _emit_events(emitter.feed_stream_events(flushed_evs))
            in_tok = int(getattr(last_chunk, "prompt_tokens", 0) or 0) if last_chunk else 0
            out_tok = int(getattr(last_chunk, "completion_tokens", 0) or 0) if last_chunk else 0
            cached_tok = int(getattr(last_chunk, "cached_tokens", 0) or 0) if last_chunk else 0
            reason_tok = int(getattr(last_chunk, "reasoning_tokens", 0) or 0) if last_chunk else 0
            if think_parts_s and reason_tok == 0:
                think_s = "".join(think_parts_s)
                reason_tok = len(_encode_tokens_safe(tokenizer, think_s)) or len(think_s.split())
            _emit_events(
                emitter.complete(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    reasoning_tokens=reason_tok,
                )
            )
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()

    def _handle_anthropic_messages(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        engine = self.server.engine
        tenant_id = str(self.headers.get("X-Tenant-Id") or "")
        stream = bool(body.get("stream", False))

        if not stream:
            try:
                h_params, h_var_kw = _get_callable_signature_info(handle_anthropic_messages)
                h_kw: dict[str, Any] = {"default_tenant_id": tenant_id}
                if h_var_kw or "cache_read_input_tokens" in h_params:
                    h_kw["cache_read_input_tokens"] = True
                payload = handle_anthropic_messages(engine, body, **h_kw)
            except AnthropicRequestError as exc:
                self._send_json(exc.status_code, exc.to_payload())
                return
            except Exception as exc:
                self._send_json(
                    500,
                    AnthropicRequestError(
                        f"internal server error: {exc}", status_code=500, error_type="api_error"
                    ).to_payload(),
                )
                return
            self._send_json(200, payload)
            return

        s_params, s_var_kw = _get_callable_signature_info(stream_anthropic_messages)
        s_kw: dict[str, Any] = {"default_tenant_id": tenant_id}
        if s_var_kw or "cache_read_input_tokens" in s_params:
            s_kw["cache_read_input_tokens"] = True
        sse_gen = stream_anthropic_messages(engine, body, **s_kw)
        try:
            first_pair = next(sse_gen)
        except AnthropicRequestError as exc:
            self._send_json(exc.status_code, exc.to_payload())
            return
        except StopIteration:
            self._send_json(
                500,
                AnthropicRequestError("empty message stream", status_code=500, error_type="api_error").to_payload(),
            )
            return
        except Exception as exc:
            self._send_json(
                500,
                AnthropicRequestError(
                    f"internal server error: {exc}", status_code=500, error_type="api_error"
                ).to_payload(),
            )
            return

        self._start_sse()
        try:
            self._write_sse_event(first_pair[0], first_pair[1])
            for event_name, payload in sse_gen:
                self._write_sse_event(event_name, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(sse_gen, "close"):
                sse_gen.close()

    def _handle_anthropic_count_tokens(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        engine = self.server.engine
        tenant_id = str(self.headers.get("X-Tenant-Id") or "")
        try:
            payload = count_anthropic_tokens(engine, body, default_tenant_id=tenant_id)
        except AnthropicRequestError as exc:
            self._send_json(exc.status_code, exc.to_payload())
            return
        except Exception as exc:
            self._send_json(
                500,
                AnthropicRequestError(
                    f"internal server error: {exc}", status_code=500, error_type="api_error"
                ).to_payload(),
            )
            return
        self._send_json(200, payload)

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

        parsed_params = self._parse_sampling_params(body)
        if parsed_params is None:
            return
        max_tokens = parsed_params["max_tokens"]
        temperature = parsed_params["temperature"]
        top_p = parsed_params["top_p"]
        stop = parsed_params["stop"]

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options")
        include_usage = isinstance(stream_options, dict) and bool(
            stream_options.get("include_usage", False)
        )
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        adapter_id = str(body.get("adapter_id") or "")
        session_id = body.get("session_id")

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not stream:
            try:
                res = engine.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    tenant_id=tenant_id,
                    adapter_id=adapter_id,
                    session_id=str(session_id) if session_id is not None else None,
                    **self._filter_engine_sampling_kwargs(engine.generate, parsed_params),
                )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            cached_tokens = int(res.get("cached_tokens", 0) or 0)
            reasoning_tokens = int(res.get("reasoning_tokens", 0) or 0)
            timings = _build_timings(
                cache_n=cached_tokens,
                prompt_n=int(res["prompt_tokens"]),
                prompt_ms=float(res.get("prompt_ms", 0.0) or 0.0),
                predicted_n=int(res["completion_tokens"]),
                predicted_ms=float(res.get("predicted_ms", 0.0) or 0.0),
                tok_per_sec=float(res.get("tok_per_sec", 0.0) or 0.0),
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
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    },
                    "timings": timings,
                    "mate_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        try:
            gen = engine.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                session_id=str(session_id) if session_id is not None else None,
                **self._filter_engine_sampling_kwargs(engine.stream_generate, parsed_params),
            )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        final_usage_payload: dict[str, Any] | None = None
        final_timings_payload: dict[str, Any] | None = None
        final_mate_stats_payload: dict[str, Any] | None = None

        def _emit_completion_chunk(chunk: Any) -> None:
            nonlocal final_usage_payload, final_timings_payload, final_mate_stats_payload
            if chunk.text:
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
            if chunk.finish_reason is not None:
                cached_tokens = int(getattr(chunk, "cached_tokens", 0) or 0)
                reasoning_tokens = int(getattr(chunk, "reasoning_tokens", 0) or 0)
                usage = {
                    "prompt_tokens": chunk.prompt_tokens,
                    "completion_tokens": chunk.completion_tokens,
                    "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                }
                timings = _build_timings(
                    cache_n=cached_tokens,
                    prompt_n=int(chunk.prompt_tokens),
                    prompt_ms=float(getattr(chunk, "prompt_ms", 0.0) or 0.0),
                    predicted_n=int(chunk.completion_tokens),
                    predicted_ms=float(getattr(chunk, "predicted_ms", 0.0) or 0.0),
                    tok_per_sec=float(getattr(chunk, "tok_per_sec", 0.0) or 0.0),
                )
                mate_stats = {
                    "tok_per_sec": round(chunk.tok_per_sec, 3),
                    "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                }
                final_usage_payload = usage
                final_timings_payload = timings
                final_mate_stats_payload = mate_stats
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
                        "usage": usage,
                        "timings": timings,
                        "mate_stats": mate_stats,
                    }
                )

        self._start_sse()
        try:
            if first_chunk is not None:
                _emit_completion_chunk(first_chunk)
                for chunk in gen:
                    _emit_completion_chunk(chunk)
            if include_usage and final_usage_payload is not None:
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": final_usage_payload,
                        "timings": final_timings_payload,
                        "mate_stats": final_mate_stats_payload,
                    }
                )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        messages = self._normalize_chat_messages(body.get("messages"))
        if messages is None:
            return

        raw_tools = body.get("tools")
        raw_tool_choice = body.get("tool_choice")
        suppress_tools = (
            isinstance(raw_tool_choice, str) and raw_tool_choice.strip().lower() == "none"
        )
        effective_tools: list[dict[str, Any]] | None = (
            raw_tools if (isinstance(raw_tools, list) and raw_tools and not suppress_tools) else None
        )

        parsed_params = self._parse_sampling_params(body)
        if parsed_params is None:
            return
        max_tokens = parsed_params["max_tokens"]
        temperature = parsed_params["temperature"]
        top_p = parsed_params["top_p"]
        stop = parsed_params["stop"]

        thinking_ctrl = self._parse_thinking_controls(body)
        if thinking_ctrl is None:
            return
        reasoning_effort: str | None = thinking_ctrl["reasoning_effort"]
        enable_thinking: bool | None = thinking_ctrl["enable_thinking"]
        thinking_budget: int | None = thinking_ctrl["thinking_budget"]
        include_thoughts: bool = bool(thinking_ctrl["include_thoughts"])
        chat_template_kwargs: dict[str, Any] | None = thinking_ctrl["chat_template_kwargs"]

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options")
        include_usage = isinstance(stream_options, dict) and bool(
            stream_options.get("include_usage", False)
        )
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        adapter_id = str(body.get("adapter_id") or "")
        session_id = body.get("session_id")
        session_id_str = str(session_id) if session_id is not None else None

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        call_id_fn = lambda _idx: f"call_{uuid.uuid4().hex[:24]}"

        rendered_prompt: str | None = None
        start_in_thinking = False
        initial_think_tag: str | None = None
        used_native_tools = False
        format_chat_fn = getattr(engine, "format_chat", None)
        tokenizer = getattr(engine, "tokenizer", None)
        apply_tmpl_fn = getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None

        eff_enable_thinking = (
            enable_thinking
            if enable_thinking is not None
            else getattr(engine, "default_enable_thinking", None)
        )
        eff_reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else getattr(engine, "default_reasoning_effort", None)
        )

        if effective_tools and callable(apply_tmpl_fn):
            # Try native tokenizer.apply_chat_template(..., tools=...) first; fall back
            # to format_tools_system_prompt() if TypeError or if template ignores tools.
            try:
                base_kw: dict[str, Any] = dict(chat_template_kwargs or {})
                if eff_enable_thinking is not None:
                    base_kw["enable_thinking"] = eff_enable_thinking
                if eff_reasoning_effort is not None:
                    base_kw["reasoning_effort"] = eff_reasoning_effort
                t_params, t_var_kw = _get_callable_signature_info(apply_tmpl_fn)
                filtered_base = {
                    k: v
                    for k, v in base_kw.items()
                    if k not in ("tokenize", "add_generation_prompt", "tools")
                    and (t_var_kw or k in t_params)
                }
                rendered_with_tools = apply_tmpl_fn(
                    messages,
                    tools=effective_tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    **filtered_base,
                )
                if isinstance(rendered_with_tools, str):
                    rendered_without_tools = apply_tmpl_fn(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **filtered_base,
                    )
                    if rendered_with_tools != rendered_without_tools:
                        rendered_prompt = rendered_with_tools
                        start_in_thinking, initial_think_tag = detect_prompt_thinking_state(
                            rendered_prompt
                        )
                        used_native_tools = True
            except TypeError:
                used_native_tools = False
            except Exception:
                used_native_tools = False

        if effective_tools and not used_native_tools:
            tool_prompt = format_tools_system_prompt(effective_tools, raw_tool_choice)
            if tool_prompt:
                if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                    existing = str(messages[0].get("content", ""))
                    messages[0]["content"] = f"{existing}\n\n{tool_prompt}" if existing else tool_prompt
                else:
                    messages.insert(0, {"role": "system", "content": tool_prompt})

        if rendered_prompt is None and callable(format_chat_fn):
            try:
                fmt_params, fmt_var_kw = _get_callable_signature_info(format_chat_fn)
                fmt_kwargs: dict[str, Any] = {}
                if enable_thinking is not None and (fmt_var_kw or "enable_thinking" in fmt_params):
                    fmt_kwargs["enable_thinking"] = enable_thinking
                if reasoning_effort is not None and (fmt_var_kw or "reasoning_effort" in fmt_params):
                    fmt_kwargs["reasoning_effort"] = reasoning_effort
                if chat_template_kwargs is not None and (
                    fmt_var_kw or "chat_template_kwargs" in fmt_params
                ):
                    fmt_kwargs["chat_template_kwargs"] = chat_template_kwargs
                rendered = format_chat_fn(messages, **fmt_kwargs)
                if isinstance(rendered, str):
                    rendered_prompt = rendered
                    start_in_thinking, initial_think_tag = detect_prompt_thinking_state(
                        rendered_prompt
                    )
            except Exception:
                rendered_prompt = None
                start_in_thinking = False
                initial_think_tag = None

        def _filter_chat_kwargs(fn: Any) -> dict[str, Any]:
            c_params, c_var_kw = _get_callable_signature_info(fn)
            extra: dict[str, Any] = self._filter_engine_sampling_kwargs(fn, parsed_params)
            if enable_thinking is not None and (c_var_kw or "enable_thinking" in c_params):
                extra["enable_thinking"] = enable_thinking
            if reasoning_effort is not None and (c_var_kw or "reasoning_effort" in c_params):
                extra["reasoning_effort"] = reasoning_effort
            if chat_template_kwargs is not None and (c_var_kw or "chat_template_kwargs" in c_params):
                extra["chat_template_kwargs"] = chat_template_kwargs
            return extra

        if not stream:
            try:
                gen_fn = getattr(engine, "generate", None)
                if rendered_prompt is not None and callable(gen_fn):
                    res = gen_fn(
                        rendered_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                        tenant_id=tenant_id,
                        adapter_id=adapter_id,
                        session_id=session_id_str,
                        **self._filter_engine_sampling_kwargs(gen_fn, parsed_params),
                    )
                else:
                    res = engine.chat(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                        tenant_id=tenant_id,
                        adapter_id=adapter_id,
                        session_id=session_id_str,
                        **_filter_chat_kwargs(engine.chat),
                    )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            parser = StreamParser(
                start_in_thinking=start_in_thinking,
                initial_think_tag=initial_think_tag,
                call_id_factory=call_id_fn,
            )
            events = parser.feed(res["text"])
            events.extend(parser.flush())
            budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            for ev in events:
                if isinstance(ev, TextDelta):
                    text_parts.append(ev.text)
                elif isinstance(ev, ThinkDelta):
                    if not budget_enforcer.exceeded:
                        think_parts.append(ev.text)
                        budget_enforcer.consume_reasoning(
                            ev.text, n_tokens=max(1, len(ev.text.split()))
                        )
                elif isinstance(ev, ToolCallEnd):
                    tool_calls_out.append(
                        {
                            "id": ev.id,
                            "type": "function",
                            "function": {
                                "name": ev.name,
                                "arguments": ev.raw_arguments,
                            },
                        }
                    )

            msg_payload: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            think_text = "".join(think_parts)
            if think_text and include_thoughts:
                msg_payload["reasoning_content"] = think_text
            finish_reason = res["finish_reason"]
            if tool_calls_out:
                msg_payload["tool_calls"] = tool_calls_out
                finish_reason = "tool_calls"

            cached_tokens = int(res.get("cached_tokens", 0) or 0)
            reasoning_tokens = int(res.get("reasoning_tokens", 0) or 0)
            if think_text and reasoning_tokens == 0:
                reasoning_tokens = len(_encode_tokens_safe(tokenizer, think_text)) or len(
                    think_text.split()
                )
            timings = _build_timings(
                cache_n=cached_tokens,
                prompt_n=int(res["prompt_tokens"]),
                prompt_ms=float(res.get("prompt_ms", 0.0) or 0.0),
                predicted_n=int(res["completion_tokens"]),
                predicted_ms=float(res.get("predicted_ms", 0.0) or 0.0),
                tok_per_sec=float(res.get("tok_per_sec", 0.0) or 0.0),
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
                            "message": msg_payload,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["total_tokens"],
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    },
                    "timings": timings,
                    "mate_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        try:
            stream_gen_fn = getattr(engine, "stream_generate", None)
            if rendered_prompt is not None and callable(stream_gen_fn):
                gen = stream_gen_fn(
                    rendered_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    tenant_id=tenant_id,
                    adapter_id=adapter_id,
                    session_id=session_id_str,
                    **self._filter_engine_sampling_kwargs(stream_gen_fn, parsed_params),
                )
            else:
                gen = engine.stream_chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    tenant_id=tenant_id,
                    adapter_id=adapter_id,
                    session_id=session_id_str,
                    **_filter_chat_kwargs(engine.stream_chat),
                )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        self._start_sse()
        sent_role = False
        saw_tool_calls = False
        stream_think_parts: list[str] = []
        final_usage_payload: dict[str, Any] | None = None
        final_timings_payload: dict[str, Any] | None = None
        final_mate_stats_payload: dict[str, Any] | None = None
        parser = StreamParser(
            start_in_thinking=start_in_thinking,
            initial_think_tag=initial_think_tag,
            call_id_factory=call_id_fn,
        )
        budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)

        def _emit_chat_events(parsed_events: list[Any]) -> None:
            nonlocal sent_role, saw_tool_calls
            for ev in parsed_events:
                delta: dict[str, Any] | None = None
                if isinstance(ev, TextDelta) and ev.text:
                    delta = {"content": ev.text}
                elif isinstance(ev, ThinkDelta) and ev.text:
                    if not budget_enforcer.exceeded:
                        stream_think_parts.append(ev.text)
                        budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
                        if include_thoughts:
                            delta = {"reasoning_content": ev.text}
                elif isinstance(ev, ToolCallStart):
                    saw_tool_calls = True
                    delta = {
                        "tool_calls": [
                            {
                                "index": ev.index,
                                "id": ev.id,
                                "type": "function",
                                "function": {"name": ev.name, "arguments": ""},
                            }
                        ]
                    }
                elif isinstance(ev, ToolCallDelta) and ev.arguments_delta:
                    saw_tool_calls = True
                    delta = {
                        "tool_calls": [
                            {
                                "index": ev.index,
                                "function": {"arguments": ev.arguments_delta},
                            }
                        ]
                    }
                elif isinstance(ev, ToolCallEnd):
                    saw_tool_calls = True

                if delta is not None:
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

        def _emit_chat_chunk(chunk: Any) -> None:
            nonlocal sent_role, final_usage_payload, final_timings_payload, final_mate_stats_payload
            if chunk.text:
                _emit_chat_events(parser.feed(chunk.text))
            if chunk.finish_reason is not None:
                _emit_chat_events(parser.flush())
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
                final_reason = "tool_calls" if saw_tool_calls else chunk.finish_reason
                cached_tokens = int(getattr(chunk, "cached_tokens", 0) or 0)
                reasoning_tokens = int(getattr(chunk, "reasoning_tokens", 0) or 0)
                if stream_think_parts and reasoning_tokens == 0:
                    think_text = "".join(stream_think_parts)
                    reasoning_tokens = len(_encode_tokens_safe(tokenizer, think_text)) or len(
                        think_text.split()
                    )
                usage = {
                    "prompt_tokens": chunk.prompt_tokens,
                    "completion_tokens": chunk.completion_tokens,
                    "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                }
                timings = _build_timings(
                    cache_n=cached_tokens,
                    prompt_n=int(chunk.prompt_tokens),
                    prompt_ms=float(getattr(chunk, "prompt_ms", 0.0) or 0.0),
                    predicted_n=int(chunk.completion_tokens),
                    predicted_ms=float(getattr(chunk, "predicted_ms", 0.0) or 0.0),
                    tok_per_sec=float(getattr(chunk, "tok_per_sec", 0.0) or 0.0),
                )
                mate_stats = {
                    "tok_per_sec": round(chunk.tok_per_sec, 3),
                    "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                }
                final_usage_payload = usage
                final_timings_payload = timings
                final_mate_stats_payload = mate_stats
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": final_reason}],
                        "usage": usage,
                        "timings": timings,
                        "mate_stats": mate_stats,
                    }
                )

        try:
            if first_chunk is not None:
                _emit_chat_chunk(first_chunk)
                for chunk in gen:
                    _emit_chat_chunk(chunk)
            if include_usage and final_usage_payload is not None:
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": final_usage_payload,
                        "timings": final_timings_payload,
                        "mate_stats": final_mate_stats_payload,
                    }
                )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()

    def _render_provider_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, bool, str | None]:
        """Render messages via engine.format_chat and detect multi-model initial thinking state."""
        engine = self.server.engine
        msgs = [dict(m) for m in messages]
        suppress_tools = isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"
        eff_tools = tools if (isinstance(tools, list) and tools and not suppress_tools) else None

        format_chat_fn = getattr(engine, "format_chat", None)
        rendered_prompt: str | None = None
        if eff_tools:
            tokenizer = getattr(engine, "tokenizer", None)
            apply_tmpl_fn = (
                getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None
            )
            eff_et = (
                enable_thinking
                if enable_thinking is not None
                else getattr(engine, "default_enable_thinking", None)
            )
            eff_re = (
                reasoning_effort
                if reasoning_effort is not None
                else getattr(engine, "default_reasoning_effort", None)
            )
            if callable(apply_tmpl_fn):
                try:
                    base_kw: dict[str, Any] = dict(chat_template_kwargs or {})
                    if eff_et is not None:
                        base_kw["enable_thinking"] = eff_et
                    if eff_re is not None:
                        base_kw["reasoning_effort"] = eff_re
                    t_params, t_var_kw = _get_callable_signature_info(apply_tmpl_fn)
                    filtered = {
                        k: v
                        for k, v in base_kw.items()
                        if k not in ("tokenize", "add_generation_prompt", "tools")
                        and (t_var_kw or k in t_params)
                    }
                    with_t = apply_tmpl_fn(
                        msgs, tools=eff_tools, tokenize=False, add_generation_prompt=True, **filtered
                    )
                    if isinstance(with_t, str):
                        without_t = apply_tmpl_fn(
                            msgs, tokenize=False, add_generation_prompt=True, **filtered
                        )
                        if with_t != without_t:
                            rendered_prompt = with_t
                except Exception:
                    rendered_prompt = None
            if rendered_prompt is None:
                tool_prompt = format_tools_system_prompt(eff_tools, tool_choice)
                if tool_prompt:
                    if msgs and msgs[0].get("role") == "system":
                        existing = str(msgs[0].get("content", ""))
                        msgs[0]["content"] = f"{existing}\n\n{tool_prompt}" if existing else tool_prompt
                    else:
                        msgs.insert(0, {"role": "system", "content": tool_prompt})

        if rendered_prompt is None and callable(format_chat_fn):
            fmt_params, fmt_var_kw = _get_callable_signature_info(format_chat_fn)
            fmt_kw: dict[str, Any] = {}
            if enable_thinking is not None and (fmt_var_kw or "enable_thinking" in fmt_params):
                fmt_kw["enable_thinking"] = enable_thinking
            if reasoning_effort is not None and (fmt_var_kw or "reasoning_effort" in fmt_params):
                fmt_kw["reasoning_effort"] = reasoning_effort
            if chat_template_kwargs is not None and (
                fmt_var_kw or "chat_template_kwargs" in fmt_params
            ):
                fmt_kw["chat_template_kwargs"] = chat_template_kwargs
            rendered = format_chat_fn(msgs, **fmt_kw)
            if isinstance(rendered, str):
                rendered_prompt = rendered

        if rendered_prompt is None:
            rendered_prompt = _format_chat_fallback(msgs)
        start_in_thinking, initial_think_tag = detect_prompt_thinking_state(rendered_prompt)
        return rendered_prompt, start_in_thinking, initial_think_tag

    def _handle_dashscope_generation(self) -> None:
        """Native Qwen / DashScope API: POST /api/v1/services/aigc/text-generation/generation."""
        body = self._read_json_body()
        if body is None:
            return
        raw_input = body.get("input")
        if not isinstance(raw_input, dict):
            self._send_error_json(400, "field 'input' must be an object")
            return
        raw_params = body.get("parameters")
        if raw_params is None:
            params_obj: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params_obj = dict(raw_params)
        else:
            self._send_error_json(400, "field 'parameters' must be an object")
            return

        # Merge top-level and parameters thinking/sampling controls so both styles work.
        merged_params = dict(params_obj)
        for k in (
            "enable_thinking",
            "thinking_budget",
            "reasoning_effort",
            "thinking",
            "chat_template_kwargs",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "stop",
            "seed",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "tools",
            "tool_choice",
        ):
            if k not in merged_params and k in body:
                merged_params[k] = body[k]

        parsed_params = self._parse_sampling_params(merged_params)
        if parsed_params is None:
            return
        thinking_ctrl = self._parse_thinking_controls(merged_params)
        if thinking_ctrl is None:
            return

        engine = self.server.engine
        raw_messages = raw_input.get("messages")
        if raw_messages is not None:
            messages = self._normalize_chat_messages(raw_messages)
            if messages is None:
                return
            prompt, start_in_thinking, initial_think_tag = self._render_provider_prompt(
                messages,
                tools=merged_params.get("tools"),
                tool_choice=merged_params.get("tool_choice"),
                enable_thinking=thinking_ctrl["enable_thinking"],
                reasoning_effort=thinking_ctrl["reasoning_effort"],
                chat_template_kwargs=thinking_ctrl["chat_template_kwargs"],
            )
        elif isinstance(raw_input.get("prompt"), str):
            prompt = raw_input["prompt"]
            start_in_thinking, initial_think_tag = detect_prompt_thinking_state(prompt)
        else:
            self._send_error_json(400, "field 'input.messages' or 'input.prompt' is required")
            return

        sse_hdr = str(self.headers.get("X-DashScope-SSE") or "").strip().lower()
        accept_hdr = str(self.headers.get("Accept") or "").strip().lower()
        stream = bool(
            params_obj.get("stream", body.get("stream", False))
            or sse_hdr == "enable"
            or "text/event-stream" in accept_hdr
        )
        incremental_output = bool(params_obj.get("incremental_output", False))
        include_thoughts = bool(thinking_ctrl["include_thoughts"])
        thinking_budget = thinking_ctrl["thinking_budget"]
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        req_id = uuid.uuid4().hex
        call_id_fn = lambda _idx: f"call_{uuid.uuid4().hex[:24]}"
        tokenizer = getattr(engine, "tokenizer", None)

        if not stream:
            try:
                res = engine.generate(
                    prompt,
                    max_tokens=parsed_params["max_tokens"],
                    temperature=parsed_params["temperature"],
                    top_p=parsed_params["top_p"],
                    stop=parsed_params["stop"],
                    tenant_id=tenant_id,
                    **self._filter_engine_sampling_kwargs(engine.generate, parsed_params),
                )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            parser = StreamParser(
                start_in_thinking=start_in_thinking,
                initial_think_tag=initial_think_tag,
                call_id_factory=call_id_fn,
            )
            events = parser.feed(str(res.get("text", "")))
            events.extend(parser.flush())
            budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            for ev in events:
                if isinstance(ev, TextDelta):
                    text_parts.append(ev.text)
                elif isinstance(ev, ThinkDelta):
                    if not budget_enforcer.exceeded:
                        think_parts.append(ev.text)
                        budget_enforcer.consume_reasoning(
                            ev.text, n_tokens=max(1, len(ev.text.split()))
                        )
                elif isinstance(ev, ToolCallEnd):
                    tool_calls_out.append(
                        {
                            "id": ev.id,
                            "type": "function",
                            "function": {"name": ev.name, "arguments": ev.raw_arguments},
                        }
                    )
            think_text = "".join(think_parts)
            content_text = "".join(text_parts)
            msg_out: dict[str, Any] = {"role": "assistant", "content": content_text}
            if think_text and include_thoughts:
                msg_out["reasoning_content"] = think_text
            if tool_calls_out:
                msg_out["tool_calls"] = tool_calls_out
            finish_reason = "tool_calls" if tool_calls_out else str(res.get("finish_reason") or "stop")
            reasoning_tokens = int(res.get("reasoning_tokens", 0) or 0)
            if think_text and reasoning_tokens == 0:
                reasoning_tokens = len(_encode_tokens_safe(tokenizer, think_text)) or len(
                    think_text.split()
                )
            self._send_json(
                200,
                {
                    "request_id": req_id,
                    "output": {
                        "choices": [{"finish_reason": finish_reason, "message": msg_out}],
                    },
                    "usage": {
                        "input_tokens": int(res.get("prompt_tokens", 0) or 0),
                        "output_tokens": int(res.get("completion_tokens", 0) or 0),
                        "total_tokens": int(res.get("total_tokens", 0) or 0),
                        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    },
                },
            )
            return

        try:
            gen = engine.stream_generate(
                prompt,
                max_tokens=parsed_params["max_tokens"],
                temperature=parsed_params["temperature"],
                top_p=parsed_params["top_p"],
                stop=parsed_params["stop"],
                tenant_id=tenant_id,
                **self._filter_engine_sampling_kwargs(engine.stream_generate, parsed_params),
            )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        self._start_sse()
        parser = StreamParser(
            start_in_thinking=start_in_thinking,
            initial_think_tag=initial_think_tag,
            call_id_factory=call_id_fn,
        )
        budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
        acc_text: list[str] = []
        acc_think: list[str] = []
        seq_id = 0

        def _emit_ds_frame(
            *,
            content_val: str,
            think_val: str,
            finish_reason: str,
            in_tok: int,
            out_tok: int,
        ) -> None:
            nonlocal seq_id
            seq_id += 1
            msg_out: dict[str, Any] = {"role": "assistant", "content": content_val}
            if think_val and include_thoughts:
                msg_out["reasoning_content"] = think_val
            payload = {
                "request_id": req_id,
                "output": {
                    "choices": [{"finish_reason": finish_reason, "message": msg_out}],
                },
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            }
            self.wfile.write(
                f"id:{seq_id}\nevent:result\n:HTTP_STATUS/200\ndata:{json.dumps(payload, ensure_ascii=False)}\n\n".encode(
                    "utf-8"
                )
            )
            self.wfile.flush()

        def _process_ds_chunk(chunk: Any) -> None:
            delta_text: list[str] = []
            delta_think: list[str] = []
            if chunk.text:
                for ev in parser.feed(chunk.text):
                    if isinstance(ev, TextDelta) and ev.text:
                        delta_text.append(ev.text)
                        acc_text.append(ev.text)
                    elif isinstance(ev, ThinkDelta) and ev.text:
                        if not budget_enforcer.exceeded:
                            delta_think.append(ev.text)
                            acc_think.append(ev.text)
                            budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
            if chunk.finish_reason is not None:
                for ev in parser.flush():
                    if isinstance(ev, TextDelta) and ev.text:
                        delta_text.append(ev.text)
                        acc_text.append(ev.text)
                    elif isinstance(ev, ThinkDelta) and ev.text:
                        if not budget_enforcer.exceeded:
                            delta_think.append(ev.text)
                            acc_think.append(ev.text)
                            budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
            in_tok = int(getattr(chunk, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(chunk, "completion_tokens", 0) or 0)
            if delta_text or delta_think or chunk.finish_reason is not None:
                c_out = "".join(delta_text) if incremental_output else "".join(acc_text)
                t_out = "".join(delta_think) if incremental_output else "".join(acc_think)
                fr = str(chunk.finish_reason) if chunk.finish_reason is not None else "null"
                _emit_ds_frame(
                    content_val=c_out,
                    think_val=t_out,
                    finish_reason=fr,
                    in_tok=in_tok,
                    out_tok=out_tok,
                )

        try:
            if first_chunk is not None:
                _process_ds_chunk(first_chunk)
                for chunk in gen:
                    _process_ds_chunk(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()

    def _handle_gemini_models(self, path: str) -> None:
        """Gemini / Gemma API style: GET /v1beta/models and /v1beta/models/{model}."""
        engine = self.server.engine
        n_ctx = int(getattr(engine, "max_seq_len", 4096) or 4096)
        profile = _infer_model_api_profile(engine)
        model_entry = {
            "name": f"models/{engine.model_name}",
            "displayName": engine.model_name,
            "inputTokenLimit": n_ctx,
            "outputTokenLimit": min(8192, n_ctx),
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
            "thinking": profile["supports_thinking"],
        }
        if path == "/v1beta/models":
            self._send_json(200, {"models": [model_entry]})
            return
        self._send_json(200, model_entry)

    def _handle_gemini_generate(self, path: str) -> None:
        """Gemini / Gemma API style: POST /v1beta/models/{model}:generateContent / :streamGenerateContent."""
        body = self._read_json_body()
        if body is None:
            return
        is_stream = path.endswith(":streamGenerateContent")
        raw_contents = body.get("contents")
        if not isinstance(raw_contents, list) or not raw_contents:
            self._send_error_json(400, "field 'contents' must be a non-empty list")
            return

        messages: list[dict[str, Any]] = []
        sys_inst = body.get("systemInstruction", body.get("system_instruction"))
        if isinstance(sys_inst, dict):
            sys_parts = [
                str(p.get("text", ""))
                for p in (sys_inst.get("parts") or [])
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ]
            if any(sys_parts):
                messages.append({"role": "system", "content": "\n".join(sys_parts)})
        elif isinstance(sys_inst, str) and sys_inst:
            messages.append({"role": "system", "content": sys_inst})

        for item in raw_contents:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "user")).strip().lower()
            if role == "model":
                role = "assistant"
            parts = item.get("parts")
            text_chunks: list[str] = []
            if isinstance(parts, list):
                for p in parts:
                    if isinstance(p, str):
                        text_chunks.append(p)
                    elif isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought"):
                        text_chunks.append(p["text"])
            messages.append({"role": role, "content": "\n".join(text_chunks)})

        gen_cfg = body.get("generationConfig", body.get("generation_config"))
        if not isinstance(gen_cfg, dict):
            gen_cfg = {}

        sampling_in: dict[str, Any] = {}
        if "maxOutputTokens" in gen_cfg:
            sampling_in["max_tokens"] = gen_cfg["maxOutputTokens"]
        elif "max_output_tokens" in gen_cfg:
            sampling_in["max_tokens"] = gen_cfg["max_output_tokens"]
        if "temperature" in gen_cfg:
            sampling_in["temperature"] = gen_cfg["temperature"]
        if "topP" in gen_cfg:
            sampling_in["top_p"] = gen_cfg["topP"]
        elif "top_p" in gen_cfg:
            sampling_in["top_p"] = gen_cfg["top_p"]
        if "topK" in gen_cfg:
            sampling_in["top_k"] = gen_cfg["topK"]
        elif "top_k" in gen_cfg:
            sampling_in["top_k"] = gen_cfg["top_k"]
        if "stopSequences" in gen_cfg:
            sampling_in["stop"] = gen_cfg["stopSequences"]
        elif "stop_sequences" in gen_cfg:
            sampling_in["stop"] = gen_cfg["stop_sequences"]

        parsed_params = self._parse_sampling_params(sampling_in)
        if parsed_params is None:
            return

        think_in: dict[str, Any] = {}
        if "thinkingConfig" in gen_cfg:
            think_in["thinkingConfig"] = gen_cfg["thinkingConfig"]
        elif "thinking_config" in gen_cfg:
            think_in["thinking_config"] = gen_cfg["thinking_config"]
        for k in ("enable_thinking", "thinking_budget", "reasoning_effort", "thinking", "chat_template_kwargs"):
            if k in body:
                think_in[k] = body[k]
        thinking_ctrl = self._parse_thinking_controls(think_in)
        if thinking_ctrl is None:
            return

        prompt, start_in_thinking, initial_think_tag = self._render_provider_prompt(
            messages,
            enable_thinking=thinking_ctrl["enable_thinking"],
            reasoning_effort=thinking_ctrl["reasoning_effort"],
            chat_template_kwargs=thinking_ctrl["chat_template_kwargs"],
        )

        engine = self.server.engine
        include_thoughts = bool(thinking_ctrl["include_thoughts"])
        thinking_budget = thinking_ctrl["thinking_budget"]
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        tokenizer = getattr(engine, "tokenizer", None)

        if not is_stream:
            try:
                res = engine.generate(
                    prompt,
                    max_tokens=parsed_params["max_tokens"],
                    temperature=parsed_params["temperature"],
                    top_p=parsed_params["top_p"],
                    stop=parsed_params["stop"],
                    tenant_id=tenant_id,
                    **self._filter_engine_sampling_kwargs(engine.generate, parsed_params),
                )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            parser = StreamParser(
                start_in_thinking=start_in_thinking,
                initial_think_tag=initial_think_tag,
            )
            events = parser.feed(str(res.get("text", "")))
            events.extend(parser.flush())
            budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
            text_parts: list[str] = []
            think_parts: list[str] = []
            for ev in events:
                if isinstance(ev, TextDelta):
                    text_parts.append(ev.text)
                elif isinstance(ev, ThinkDelta):
                    if not budget_enforcer.exceeded:
                        think_parts.append(ev.text)
                        budget_enforcer.consume_reasoning(
                            ev.text, n_tokens=max(1, len(ev.text.split()))
                        )
            think_text = "".join(think_parts)
            content_text = "".join(text_parts)
            out_parts: list[dict[str, Any]] = []
            if think_text and include_thoughts:
                out_parts.append({"text": think_text, "thought": True})
            out_parts.append({"text": content_text})
            in_tok = int(res.get("prompt_tokens", 0) or 0)
            out_tok = int(res.get("completion_tokens", 0) or 0)
            thought_tok = int(res.get("reasoning_tokens", 0) or 0)
            if think_text and thought_tok == 0:
                thought_tok = len(_encode_tokens_safe(tokenizer, think_text)) or len(
                    think_text.split()
                )
            fr = "MAX_TOKENS" if res.get("finish_reason") == "length" else "STOP"
            self._send_json(
                200,
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": out_parts},
                            "finishReason": fr,
                            "index": 0,
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": in_tok,
                        "candidatesTokenCount": out_tok,
                        "thoughtsTokenCount": thought_tok,
                        "totalTokenCount": in_tok + out_tok,
                    },
                },
            )
            return

        try:
            gen = engine.stream_generate(
                prompt,
                max_tokens=parsed_params["max_tokens"],
                temperature=parsed_params["temperature"],
                top_p=parsed_params["top_p"],
                stop=parsed_params["stop"],
                tenant_id=tenant_id,
                **self._filter_engine_sampling_kwargs(engine.stream_generate, parsed_params),
            )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        self._start_sse()
        parser = StreamParser(
            start_in_thinking=start_in_thinking,
            initial_think_tag=initial_think_tag,
        )
        budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
        stream_think_parts: list[str] = []

        def _emit_gem_chunk(chunk: Any) -> None:
            parts_out: list[dict[str, Any]] = []
            if chunk.text:
                for ev in parser.feed(chunk.text):
                    if isinstance(ev, ThinkDelta) and ev.text:
                        if not budget_enforcer.exceeded:
                            stream_think_parts.append(ev.text)
                            budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
                            if include_thoughts:
                                parts_out.append({"text": ev.text, "thought": True})
                    elif isinstance(ev, TextDelta) and ev.text:
                        parts_out.append({"text": ev.text})
            if chunk.finish_reason is not None:
                for ev in parser.flush():
                    if isinstance(ev, ThinkDelta) and ev.text:
                        if not budget_enforcer.exceeded:
                            stream_think_parts.append(ev.text)
                            budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
                            if include_thoughts:
                                parts_out.append({"text": ev.text, "thought": True})
                    elif isinstance(ev, TextDelta) and ev.text:
                        parts_out.append({"text": ev.text})
            if parts_out or chunk.finish_reason is not None:
                cand: dict[str, Any] = {
                    "content": {"role": "model", "parts": parts_out or [{"text": ""}]},
                    "index": 0,
                }
                payload: dict[str, Any] = {"candidates": [cand]}
                if chunk.finish_reason is not None:
                    cand["finishReason"] = (
                        "MAX_TOKENS" if chunk.finish_reason == "length" else "STOP"
                    )
                    in_tok = int(getattr(chunk, "prompt_tokens", 0) or 0)
                    out_tok = int(getattr(chunk, "completion_tokens", 0) or 0)
                    think_s = "".join(stream_think_parts)
                    thought_tok = int(getattr(chunk, "reasoning_tokens", 0) or 0)
                    if think_s and thought_tok == 0:
                        thought_tok = len(_encode_tokens_safe(tokenizer, think_s)) or len(
                            think_s.split()
                        )
                    payload["usageMetadata"] = {
                        "promptTokenCount": in_tok,
                        "candidatesTokenCount": out_tok,
                        "thoughtsTokenCount": thought_tok,
                        "totalTokenCount": in_tok + out_tok,
                    }
                self._write_sse(payload)

        try:
            if first_chunk is not None:
                _emit_gem_chunk(first_chunk)
                for chunk in gen:
                    _emit_gem_chunk(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()

    def _handle_ollama_tags(self) -> None:
        """Ollama API style: GET /api/tags."""
        engine = self.server.engine
        profile = _infer_model_api_profile(engine)
        self._send_json(
            200,
            {
                "models": [
                    {
                        "name": engine.model_name,
                        "model": engine.model_name,
                        "details": {
                            "family": profile["family"],
                            "format": "mate",
                        },
                    }
                ]
            },
        )

    def _handle_ollama_show(self) -> None:
        """Ollama API style: POST /api/show."""
        body = self._read_json_body(allow_empty=True)
        if body is None:
            return
        engine = self.server.engine
        profile = _infer_model_api_profile(engine)
        tok = getattr(engine, "tokenizer", None)
        caps = ["completion", "tools"]
        if profile["supports_thinking"]:
            caps.append("thinking")
        self._send_json(
            200,
            {
                "template": str(getattr(tok, "chat_template", "") or ""),
                "capabilities": caps,
                "details": {
                    "family": profile["family"],
                    "format": "mate",
                },
                "model_info": {
                    "general.architecture": profile["family"],
                    "context_length": int(getattr(engine, "max_seq_len", 4096) or 4096),
                },
            },
        )

    def _handle_ollama_chat(self) -> None:
        """Ollama API style: POST /api/chat (supports think: bool | effort string)."""
        body = self._read_json_body()
        if body is None:
            return
        messages = self._normalize_chat_messages(body.get("messages"))
        if messages is None:
            return
        opts = body.get("options") if isinstance(body.get("options"), dict) else {}
        sampling_in: dict[str, Any] = {}
        if "num_predict" in opts:
            sampling_in["max_tokens"] = opts["num_predict"]
        elif "max_tokens" in body:
            sampling_in["max_tokens"] = body["max_tokens"]
        for opt_k, mate_k in (
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("min_p", "min_p"),
            ("seed", "seed"),
            ("stop", "stop"),
            ("repeat_penalty", "repetition_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
        ):
            if opt_k in opts:
                sampling_in[mate_k] = opts[opt_k]
            elif mate_k in body:
                sampling_in[mate_k] = body[mate_k]
        parsed_params = self._parse_sampling_params(sampling_in)
        if parsed_params is None:
            return
        thinking_ctrl = self._parse_thinking_controls(body)
        if thinking_ctrl is None:
            return

        prompt, start_in_thinking, initial_think_tag = self._render_provider_prompt(
            messages,
            tools=body.get("tools"),
            tool_choice=body.get("tool_choice"),
            enable_thinking=thinking_ctrl["enable_thinking"],
            reasoning_effort=thinking_ctrl["reasoning_effort"],
            chat_template_kwargs=thinking_ctrl["chat_template_kwargs"],
        )

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        stream = bool(body.get("stream", True))
        include_thoughts = bool(thinking_ctrl["include_thoughts"])
        thinking_budget = thinking_ctrl["thinking_budget"]
        tenant_id = str(body.get("tenant_id") or self.headers.get("X-Tenant-Id") or "")
        call_id_fn = lambda _idx: f"call_{uuid.uuid4().hex[:24]}"

        if not stream:
            try:
                res = engine.generate(
                    prompt,
                    max_tokens=parsed_params["max_tokens"],
                    temperature=parsed_params["temperature"],
                    top_p=parsed_params["top_p"],
                    stop=parsed_params["stop"],
                    tenant_id=tenant_id,
                    **self._filter_engine_sampling_kwargs(engine.generate, parsed_params),
                )
            except Exception as exc:
                self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
                return
            parser = StreamParser(
                start_in_thinking=start_in_thinking,
                initial_think_tag=initial_think_tag,
                call_id_factory=call_id_fn,
            )
            events = parser.feed(str(res.get("text", "")))
            events.extend(parser.flush())
            budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            for ev in events:
                if isinstance(ev, TextDelta):
                    text_parts.append(ev.text)
                elif isinstance(ev, ThinkDelta):
                    if not budget_enforcer.exceeded:
                        think_parts.append(ev.text)
                        budget_enforcer.consume_reasoning(
                            ev.text, n_tokens=max(1, len(ev.text.split()))
                        )
                elif isinstance(ev, ToolCallEnd):
                    tool_calls_out.append(
                        {"function": {"name": ev.name, "arguments": ev.arguments}}
                    )
            msg_out: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            think_text = "".join(think_parts)
            if think_text and include_thoughts:
                msg_out["thinking"] = think_text
            if tool_calls_out:
                msg_out["tool_calls"] = tool_calls_out
            self._send_json(
                200,
                {
                    "model": model_id,
                    "message": msg_out,
                    "done": True,
                    "done_reason": str(res.get("finish_reason") or "stop"),
                    "prompt_eval_count": int(res.get("prompt_tokens", 0) or 0),
                    "eval_count": int(res.get("completion_tokens", 0) or 0),
                },
            )
            return

        try:
            gen = engine.stream_generate(
                prompt,
                max_tokens=parsed_params["max_tokens"],
                temperature=parsed_params["temperature"],
                top_p=parsed_params["top_p"],
                stop=parsed_params["stop"],
                tenant_id=tenant_id,
                **self._filter_engine_sampling_kwargs(engine.stream_generate, parsed_params),
            )
            first_chunk = next(gen, None)
        except Exception as exc:
            self._send_error_json(500, f"internal server error: {exc}", err_type="api_error")
            return

        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        parser = StreamParser(
            start_in_thinking=start_in_thinking,
            initial_think_tag=initial_think_tag,
            call_id_factory=call_id_fn,
        )
        budget_enforcer = ThinkingBudgetEnforcer(thinking_budget)

        def _write_ndjson(obj: dict[str, Any]) -> None:
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        def _emit_ol_events(evs: list[Any]) -> None:
            for ev in evs:
                if isinstance(ev, TextDelta) and ev.text:
                    _write_ndjson(
                        {
                            "model": model_id,
                            "message": {"role": "assistant", "content": ev.text},
                            "done": False,
                        }
                    )
                elif isinstance(ev, ThinkDelta) and ev.text:
                    if not budget_enforcer.exceeded:
                        budget_enforcer.consume_reasoning(ev.text, n_tokens=1)
                        if include_thoughts:
                            _write_ndjson(
                                {
                                    "model": model_id,
                                    "message": {"role": "assistant", "content": "", "thinking": ev.text},
                                    "done": False,
                                }
                            )

        def _process_ol_chunk(chunk: Any) -> None:
            if chunk.text:
                _emit_ol_events(parser.feed(chunk.text))
            if chunk.finish_reason is not None:
                _emit_ol_events(parser.flush())
                _write_ndjson(
                    {
                        "model": model_id,
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": str(chunk.finish_reason),
                        "prompt_eval_count": int(getattr(chunk, "prompt_tokens", 0) or 0),
                        "eval_count": int(getattr(chunk, "completion_tokens", 0) or 0),
                    }
                )

        try:
            if first_chunk is not None:
                _process_ol_chunk(first_chunk)
                for chunk in gen:
                    _process_ol_chunk(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if hasattr(gen, "close"):
                gen.close()


def create_server(
    engine: MateEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
    verbose: bool = False,
    *,
    api_key: str | None = None,
    idle_unload_seconds: float = 0.0,
) -> MateHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible endpoints for engine."""
    return MateHTTPServer(
        (host, port),
        _MateRequestHandler,
        engine=engine,
        verbose=verbose,
        api_key=api_key,
        idle_unload_seconds=idle_unload_seconds,
    )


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


def _is_inkling2_checkpoint_dir(path_or_id: str) -> tuple[bool, Path | None]:
    """Return (is_inkling2, local_dir) if path_or_id is a local Inkling-2 checkpoint."""
    p = Path(path_or_id)
    if not p.is_dir():
        return False, None
    if (p / "inkling_buffers.safetensors").is_file():
        return True, p
    cfg_path = p / "config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                mtype = str(raw.get("model_type", "")).strip().lower()
                archs = [str(a).lower() for a in (raw.get("architectures") or ())]
                if (
                    mtype in ("inkling2", "inkling_2", "inkling2_loop")
                    or "inkling2" in mtype
                    or any("inkling2" in a for a in archs)
                ):
                    return True, p
        except (OSError, ValueError):
            pass
    return False, p


def _attach_inkling_mtp_if_present(
    model: Any,
    local_dir: Path | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Attach InklingMtpDrafter to model._mate_mtp_drafter if an MTP checkpoint exists."""
    if local_dir is None or not local_dir.is_dir():
        return
    mtp_path: Path | None = None
    for fname in ("mtp_drafter.safetensors", "mtp.safetensors"):
        cand = local_dir / fname
        if cand.is_file():
            mtp_path = cand
            break
    if mtp_path is None:
        return
    model._mate_mtp_path = str(mtp_path)
    try:
        from safetensors.torch import load_file as _st_load_file
        from .inkling_mtp import InklingMtpConfig, InklingMtpDrafter

        sd = _st_load_file(str(mtp_path), device=str(device))
        cfg_obj = getattr(model, "cfg", None) or getattr(model, "config", None)
        if cfg_obj is not None and hasattr(InklingMtpConfig, "from_target_config"):
            mtp_cfg = InklingMtpConfig.from_target_config(cfg_obj)
        else:
            mtp_cfg = InklingMtpConfig(
                vocab_size=int(getattr(cfg_obj, "vocab_size", 65536)),
                hidden_size=int(getattr(cfg_obj, "hidden_size", 2048)),
            )
        drafter = InklingMtpDrafter(mtp_cfg).to(device=device, dtype=dtype)
        drafter.load_mtp_state_dict(sd)
        drafter.eval()
        model._mate_mtp_drafter = drafter
    except Exception:
        pass


def _load_model_and_tokenizer(
    model_id_or_path: str,
    quantize_bits: int | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    dtype: str = "auto",
    offline: bool = False,
    include_mtp: bool = False,
    speculative: str | bool | None = None,
) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required to load Hugging Face models (install mate-llm[hf])"
        ) from exc

    from .model_resolver import is_offline_mode, normalize_model_spec

    local_candidate = Path(str(model_id_or_path)).expanduser()
    resolved_id = str(local_candidate) if local_candidate.exists() else normalize_model_spec(model_id_or_path)
    local_only = is_offline_mode(offline)
    eff_include_mtp = bool(include_mtp) or (
        speculative is not None and speculative not in ("off", "none", False)
    )

    target_dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = _resolve_dtype(dtype, target_dev)
    is_inkling2, local_dir = _is_inkling2_checkpoint_dir(resolved_id)

    if checkpoint is None:
        from .hf import is_mate_repo, load_quantized_model

        if is_mate_repo(resolved_id, offline=local_only):
            try:
                return load_quantized_model(
                    resolved_id,
                    device=target_dev,
                    dtype=torch_dtype,
                    local_files_only=local_only,
                    include_mtp=eff_include_mtp,
                )
            except NotImplementedError:
                # Inkling-2 slab checkpoints delegate to Inkling2ExactModel below.
                is_inkling2 = True

    load_kwargs: dict[str, Any] = {}
    if local_only:
        load_kwargs["local_files_only"] = True
    if is_inkling2:
        load_kwargs["trust_remote_code"] = True

    if is_inkling2:
        try:
            from .inkling2_exact import Inkling2ExactModel

            from_pre = getattr(Inkling2ExactModel, "from_pretrained", None)
            if callable(from_pre):
                tokenizer = AutoTokenizer.from_pretrained(resolved_id, **load_kwargs)
                model = from_pre(
                    resolved_id,
                    device=target_dev,
                    dtype=torch_dtype,
                    local_files_only=local_only,
                )
                if eff_include_mtp:
                    _attach_inkling_mtp_if_present(
                        model, local_dir, device=target_dev, dtype=torch_dtype
                    )
                model.eval()
                return model, tokenizer
        except Exception:
            pass

    tokenizer = AutoTokenizer.from_pretrained(resolved_id, **load_kwargs)
    try:
        model = AutoModelForCausalLM.from_pretrained(resolved_id, dtype=torch_dtype, **load_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            resolved_id, dtype=torch_dtype, **load_kwargs
        )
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
    if is_inkling2 and eff_include_mtp:
        _attach_inkling_mtp_if_present(model, local_dir, device=target_dev, dtype=torch_dtype)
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
    kv_backend: str = "auto",
    e8_rate: str = "3.375",
    max_batch_size: int = 64,
    backend: EngineStepBackend | str | None = "auto",
    speculative: str | None = "auto",
    draft_model: str | None = None,
    draft_bits: int | None = None,
    batch_spec_threshold: float = 0.0,
    batch_spec_min: int = 1,
    offline: bool = False,
    default_enable_thinking: bool | None = None,
    default_reasoning_effort: str | None = None,
    api_key: str | None = None,
    idle_unload_seconds: float = 0.0,
) -> None:
    """Load a Hugging Face model (or MATE checkpoint) and serve OpenAI-compatible HTTP endpoints."""
    include_mtp = speculative not in ("off", "none", False)
    model, tokenizer = _load_model_and_tokenizer(
        model_id_or_path,
        quantize_bits=quantize_bits,
        checkpoint=checkpoint,
        device=device,
        dtype=dtype,
        offline=offline,
        include_mtp=include_mtp,
    )
    if verbose:
        print(
            f"[mate] Initializing inference engine and KV cache (max_seq_len={max_seq_len})...",
            file=sys.stderr,
            flush=True,
        )
    engine = MateEngine(
        model=model,
        tokenizer=tokenizer,
        model_name=model_id_or_path,
        use_isoquant_kv=use_isoquant_kv,
        max_seq_len=max_seq_len,
        kv_backend=kv_backend,
        e8_rate=e8_rate,
        speculative=speculative,
        backend=backend,
        max_batch_size=max_batch_size,
        draft_model=draft_model,
        draft_bits=draft_bits,
        batch_spec_threshold=batch_spec_threshold,
        batch_spec_min=batch_spec_min,
        default_enable_thinking=default_enable_thinking,
        default_reasoning_effort=default_reasoning_effort,
    )
    engine._load_kwargs = {
        "quantize_bits": quantize_bits,
        "checkpoint": checkpoint,
        "device": device,
        "dtype": dtype,
        "offline": offline,
        "include_mtp": include_mtp,
    }
    server = create_server(
        engine,
        host=host,
        port=port,
        verbose=verbose,
        api_key=api_key,
        idle_unload_seconds=idle_unload_seconds,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"serving {model_id_or_path} on http://{bound_host}:{bound_port} "
        f"(kv_cache={use_isoquant_kv}, kv_backend={kv_backend}, backend={backend}, "
        f"speculative={speculative}, max_seq_len={max_seq_len}, max_batch_size={max_batch_size})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run_interactive_chat(
    engine: MateEngine,
    system_prompt: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> None:
    """Run an interactive terminal chat session against a MateEngine."""
    try:
        import readline  # noqa: F401
    except Exception:
        pass

    cur_system: str | None = system_prompt
    cur_temp: float = float(temperature)
    cur_max_tokens: int = max(1, int(max_tokens))
    enable_thinking: bool | None = getattr(engine, "default_enable_thinking", None)
    reasoning_effort: str | None = getattr(engine, "default_reasoning_effort", None)
    messages: list[dict[str, str]] = []
    if cur_system:
        messages.append({"role": "system", "content": cur_system})

    total_turns = 0
    total_completion_tokens = 0
    last_tok_per_sec = 0.0
    last_cached_tokens = 0

    dim_start = "\x1b[2m"
    ansi_reset = "\x1b[0m"

    help_text = (
        "Commands:\n"
        "  /think                  Enable thinking mode\n"
        "  /nothink                Disable thinking mode\n"
        "  /effort <level>         Set reasoning effort (none|low|medium|high|xhigh)\n"
        "  /temp <float>           Set sampling temperature\n"
        "  /max-tokens <int>       Set max completion tokens per turn\n"
        "  /system <text>          Update system prompt\n"
        "  /stats                  Show session and engine stats\n"
        "  /clear                  Reset conversation history\n"
        "  /help                   Show this help message\n"
        "  /exit                   Quit chat\n"
        '  """ ... """             Multiline input delimiters'
    )

    print(
        f"mate chat ({engine.model_name}, isoquant_kv={engine.use_isoquant_kv}). "
        "Type /help for commands, /clear to reset, or /exit to quit.",
        flush=True,
    )
    while True:
        try:
            raw_line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        user_text = raw_line.strip()
        if not user_text:
            continue

        # Multiline input via """ delimiters.
        if user_text.startswith('"""'):
            rest = user_text[3:]
            if rest.endswith('"""') and len(rest) >= 3:
                user_text = rest[:-3].strip()
            else:
                ml_lines: list[str] = []
                if rest:
                    ml_lines.append(rest)
                while True:
                    try:
                        nxt = input("... ")
                    except (EOFError, KeyboardInterrupt):
                        break
                    if nxt.rstrip().endswith('"""'):
                        before = nxt.rstrip()[:-3]
                        if before:
                            ml_lines.append(before)
                        break
                    ml_lines.append(nxt)
                user_text = "\n".join(ml_lines).strip()
            if not user_text:
                continue

        if user_text in ("/exit", "/quit"):
            break
        if user_text == "/help":
            print(help_text, flush=True)
            continue
        if user_text in ("/clear", "/reset"):
            messages = [{"role": "system", "content": cur_system}] if cur_system else []
            print("history cleared", flush=True)
            continue
        if user_text == "/think":
            enable_thinking = True
            if reasoning_effort == "none":
                reasoning_effort = None
            print("thinking enabled", flush=True)
            continue
        if user_text == "/nothink":
            enable_thinking = False
            print("thinking disabled", flush=True)
            continue
        if user_text.startswith("/effort"):
            parts = user_text.split(None, 1)
            val = parts[1].strip().lower() if len(parts) > 1 else ""
            if val not in ("none", "low", "medium", "high", "xhigh"):
                print("usage: /effort <none|low|medium|high|xhigh>", flush=True)
            else:
                reasoning_effort = val
                if val == "none":
                    enable_thinking = False
                print(f"reasoning_effort={reasoning_effort}", flush=True)
            continue
        if user_text.startswith("/temp"):
            parts = user_text.split(None, 1)
            try:
                if len(parts) < 2:
                    raise ValueError("missing value")
                new_t = float(parts[1].strip())
                if new_t < 0.0:
                    raise ValueError("negative")
                cur_temp = new_t
                print(f"temperature={cur_temp}", flush=True)
            except ValueError:
                print("usage: /temp <non-negative float>", flush=True)
            continue
        if user_text.startswith("/max-tokens"):
            parts = user_text.split(None, 1)
            try:
                if len(parts) < 2:
                    raise ValueError("missing value")
                new_mt = int(parts[1].strip())
                if new_mt <= 0:
                    raise ValueError("non-positive")
                cur_max_tokens = new_mt
                print(f"max_tokens={cur_max_tokens}", flush=True)
            except ValueError:
                print("usage: /max-tokens <positive int>", flush=True)
            continue
        if user_text.startswith("/system"):
            parts = user_text.split(None, 1)
            new_sys = parts[1].strip() if len(parts) > 1 else ""
            cur_system = new_sys or None
            if messages and messages[0].get("role") == "system":
                if cur_system:
                    messages[0]["content"] = cur_system
                else:
                    messages.pop(0)
            elif cur_system:
                messages.insert(0, {"role": "system", "content": cur_system})
            print(f"system prompt updated ({'set' if cur_system else 'cleared'})", flush=True)
            continue
        if user_text == "/stats":
            print(
                f"turns={total_turns} completion_tokens={total_completion_tokens} "
                f"last={last_tok_per_sec:.1f} tok/s cached={last_cached_tokens} "
                f"temp={cur_temp} max_tokens={cur_max_tokens} think={enable_thinking} effort={reasoning_effort}",
                flush=True,
            )
            continue

        messages.append({"role": "user", "content": user_text})
        reply_parts: list[str] = []
        last_chunk: StreamChunk | None = None
        parser = StreamParser(parse_thinking=(enable_thinking is not False), parse_tool_calls=False)
        in_thinking = False

        def _render_events(events: list[Any]) -> None:
            nonlocal in_thinking
            for ev in events:
                if isinstance(ev, ThinkDelta) and ev.text:
                    if not in_thinking:
                        sys.stdout.write(f"{dim_start}[thinking]\n")
                        in_thinking = True
                    sys.stdout.write(ev.text)
                    sys.stdout.flush()
                elif isinstance(ev, TextDelta) and ev.text:
                    if in_thinking:
                        sys.stdout.write(f"{ansi_reset}\n")
                        in_thinking = False
                    sys.stdout.write(ev.text)
                    sys.stdout.flush()
                    reply_parts.append(ev.text)

        sc_params, sc_var_kw = _get_callable_signature_info(engine.stream_chat)
        sc_kw: dict[str, Any] = {}
        if enable_thinking is not None and (sc_var_kw or "enable_thinking" in sc_params):
            sc_kw["enable_thinking"] = enable_thinking
        if reasoning_effort is not None and (sc_var_kw or "reasoning_effort" in sc_params):
            sc_kw["reasoning_effort"] = reasoning_effort

        try:
            for chunk in engine.stream_chat(
                messages,
                max_tokens=cur_max_tokens,
                temperature=cur_temp,
                top_p=top_p,
                **sc_kw,
            ):
                if chunk.text:
                    _render_events(parser.feed(chunk.text))
                last_chunk = chunk
            _render_events(parser.flush())
        except KeyboardInterrupt:
            if in_thinking:
                sys.stdout.write(ansi_reset)
                in_thinking = False
            sys.stdout.write("\n[interrupted]\n")
            sys.stdout.flush()
            if reply_parts:
                messages.append({"role": "assistant", "content": "".join(reply_parts)})
            else:
                messages.pop()
            continue

        if in_thinking:
            sys.stdout.write(ansi_reset)
        sys.stdout.write("\n")
        sys.stdout.flush()

        total_turns += 1
        if last_chunk is not None:
            last_tok_per_sec = float(last_chunk.tok_per_sec)
            last_cached_tokens = int(getattr(last_chunk, "cached_tokens", 0) or 0)
            total_completion_tokens += int(last_chunk.completion_tokens)
            print(
                f"[{last_tok_per_sec:.1f} tok/s | cached: {last_cached_tokens}]",
                flush=True,
            )
        messages.append({"role": "assistant", "content": "".join(reply_parts)})

