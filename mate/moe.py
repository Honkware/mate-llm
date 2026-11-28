"""Role-based MoE mixed precision, Rimuru elastic pool, FreeToken co-execution, PSR cache, and GEMQ."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import tempfile
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _bridge, cuda_ext
from ._hadamard import _fwht_torch_subspace
from ._int8 import Int8Linear
from ._policy import RoleQuantPolicy, classify_module_role
from ._protocols import GroupedMoEProtocol, PagePoolProtocol
from .fused import fused_swiglu
from .linear import TrellisLinear, TrellisQLoRALinear
from .quantize import QuantizedMatrix, load_checkpoint, save_checkpoint


class QuantizedExpertFFN(nn.Module):
    """SwiGLU expert MLP using either 2-bit CPTC-TQIR (routed) or 8-bit INT8 (shared)."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self._shared_trellis_signs = bool(
            isinstance(gate_proj, TrellisLinear)
            and isinstance(up_proj, TrellisLinear)
            and gate_proj.padded_in == up_proj.padded_in
            and gate_proj.subspace_dim == up_proj.subspace_dim
            and gate_proj.subspace_dim in (64, 128)
            and torch.equal(gate_proj.signs_in.detach().cpu(), up_proj.signs_in.detach().cpu())
        )

    def forward_from_rotated_i8(
        self,
        x_rot_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run gate_proj + up_proj + SwiGLU + down_proj directly from pre-rotated INT8 activations."""
        assert isinstance(self.gate_proj, TrellisLinear) and isinstance(self.up_proj, TrellisLinear)
        g = self.gate_proj.forward_from_rotated_i8(x_rot_i8, x_scales, out_dtype=out_dtype)
        u = self.up_proj.forward_from_rotated_i8(x_rot_i8, x_scales, out_dtype=out_dtype)
        return self.down_proj(fused_swiglu(g, u))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._shared_trellis_signs
            and x.is_cuda
            and cuda_ext.is_available()
            and not (torch.is_grad_enabled() and x.requires_grad)
            and isinstance(self.gate_proj, TrellisLinear)
            and isinstance(self.up_proj, TrellisLinear)
            and self.gate_proj.uses_dp4a_i8(x.dtype)
            and self.up_proj.uses_dp4a_i8(x.dtype)
        ):
            orig_prefix = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1])
            m_c, d_c = int(x2d.shape[0]), int(x2d.shape[1])
            if m_c <= 16:
                if not x2d.is_contiguous():
                    x2d = x2d.contiguous()
                pad = self.gate_proj.padded_in
                sub = self.gate_proj.subspace_dim
                q_3d, sc_3d = cuda_ext.bhsd_to_fwht_i8(
                    x2d.view(1, 1, m_c, d_c), self.gate_proj.signs_in, pad, sub
                )
                x_i8 = q_3d.reshape(*orig_prefix, pad)
                x_sc = sc_3d.reshape(*orig_prefix, pad // sub)
                return self.forward_from_rotated_i8(x_i8, x_sc, out_dtype=x.dtype)
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj(fused_swiglu(g, u))

    def weight_bytes(self) -> int:
        total = 0
        for m in (self.gate_proj, self.up_proj, self.down_proj):
            if hasattr(m, "total_bytes"):
                total += m.total_bytes()
            elif hasattr(m, "weight_bytes"):
                total += m.weight_bytes()
        return total


class LRUExpertPager:
    """LRU cache paging cold routed experts to Safetensors files on disk.

    Automatically bypassed when resident_budget >= num_experts so resident models
    never pay serialization or I/O overhead.
    """

    def __init__(
        self,
        experts: list[QuantizedExpertFFN],
        resident_budget: int | None = None,
        backing_dir: str | Path | None = None,
    ):
        self.num_experts = len(experts)
        self.resident_budget = self.num_experts if resident_budget is None else max(1, resident_budget)
        self.bypassed = self.resident_budget >= self.num_experts
        self.hits = 0
        self.misses = 0
        self.evictions = 0

        self._resident: OrderedDict[int, QuantizedExpertFFN] = OrderedDict()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._paths: dict[int, Path] = {}

        if self.bypassed:
            for idx, exp in enumerate(experts):
                self._resident[idx] = exp
            return

        if backing_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="mate_experts_")
            root = Path(self._tmp_dir.name)
        else:
            root = Path(backing_dir)
            root.mkdir(parents=True, exist_ok=True)

        # Spill all experts to compact Safetensors files, keeping only resident_budget hot.
        for idx, exp in enumerate(experts):
            path = root / f"expert_{idx:04d}.safetensors"
            self._save_expert(exp, path)
            self._paths[idx] = path
            if idx < self.resident_budget:
                self._resident[idx] = exp

    @staticmethod
    def _save_expert(exp: QuantizedExpertFFN, path: Path) -> None:
        qms: dict[str, QuantizedMatrix] = {}
        extra: dict[str, torch.Tensor] = {}
        meta: dict[str, object] = {}
        for sub_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(exp, sub_name)
            if isinstance(mod, TrellisLinear):
                qms[sub_name] = mod.to_quantized_matrix()
                meta[sub_name] = {"kind": "trellis", "compute_mode": mod.compute_mode}
            else:
                raise TypeError(f"LRUExpertPager expects TrellisLinear projections, got {type(mod)}")
        save_checkpoint(path, qms, extra_tensors=extra, model_meta=meta)

    @staticmethod
    def _load_expert(path: Path) -> QuantizedExpertFFN:
        qms, _, meta = load_checkpoint(path)
        mods: dict[str, TrellisLinear] = {}
        for sub_name in ("gate_proj", "up_proj", "down_proj"):
            cm = str(meta.get(sub_name, {}).get("compute_mode", "fp32"))  # type: ignore[union-attr]
            mods[sub_name] = TrellisLinear(qms[sub_name], compute_mode=cm)
        return QuantizedExpertFFN(mods["gate_proj"], mods["up_proj"], mods["down_proj"])

    def get(self, expert_idx: int) -> QuantizedExpertFFN:
        if self.bypassed:
            self.hits += 1
            return self._resident[expert_idx]

        if expert_idx in self._resident:
            self.hits += 1
            self._resident.move_to_end(expert_idx)
            return self._resident[expert_idx]

        self.misses += 1
        while len(self._resident) >= self.resident_budget:
            self._resident.popitem(last=False)
            self.evictions += 1

        loaded = self._load_expert(self._paths[expert_idx])
        self._resident[expert_idx] = loaded
        return loaded

    def resident_bytes(self) -> int:
        return sum(e.weight_bytes() for e in self._resident.values())

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


def _page_owner_kind(owner: str) -> str:
    low = str(owner).strip().lower()
    if low == "kv" or low.startswith("kv:") or low.startswith("kv_"):
        return "kv"
    if low == "moe" or low.startswith("moe:") or low.startswith("moe_"):
        return "moe"
    return "other"


@dataclass(slots=True)
class _RimuruPageMeta:
    owner: str | None = None
    kind: str = "free"
    priority: float = 0.0
    donatable: bool = True
    last_touch: int = 0


class RimuruPagePool:
    """Unified elastic 2 MB VRAM page slab shared between KV caches and hot MoE experts.

    Conforms to ``PagePoolProtocol`` (``mate._protocols``). At short context, idle
    KV pages can be dynamically lent to hot MoE expert slabs; under long-context KV
    pressure, cold or lower-priority MoE expert pages are transparently reclaimed
    without static partitioning waste.
    """

    def __init__(
        self,
        total_pages: int,
        page_bytes: int = 2 * 1024 * 1024,
        *,
        min_kv_pages: int = 0,
        min_moe_pages: int = 0,
    ) -> None:
        if int(total_pages) <= 0:
            raise ValueError(f"total_pages must be positive, got {total_pages}")
        if int(page_bytes) <= 0:
            raise ValueError(f"page_bytes must be positive, got {page_bytes}")
        if int(min_kv_pages) < 0 or int(min_moe_pages) < 0:
            raise ValueError("min_kv_pages and min_moe_pages must be non-negative")
        if int(min_kv_pages) + int(min_moe_pages) > int(total_pages):
            raise ValueError(
                f"min_kv_pages ({min_kv_pages}) + min_moe_pages ({min_moe_pages}) "
                f"exceeds total_pages ({total_pages})"
            )

        self.total_pages = int(total_pages)
        self.page_bytes = int(page_bytes)
        self.min_kv_pages = int(min_kv_pages)
        self.min_moe_pages = int(min_moe_pages)

        self._lock = threading.RLock()
        self._pages: list[_RimuruPageMeta] = [_RimuruPageMeta() for _ in range(self.total_pages)]
        self._free: list[int] = list(range(self.total_pages - 1, -1, -1))
        self._owner_pages: dict[str, set[int]] = {}
        self._callbacks: list[tuple[str, Callable[[list[int]], None]]] = []
        self._clock = 0

        self._kv_pages = 0
        self._moe_pages = 0
        self._other_pages = 0
        self._evictions = 0
        self._donations_kv_to_moe = 0
        self._donations_moe_to_kv = 0
        self._alloc_count = 0
        self._free_count = 0
        self._base_total_pages = self.total_pages
        self._lent_prefill_pages: list[int] = []

    def register_eviction_callback(
        self,
        owner_prefix: str,
        callback: Callable[[list[int]], None],
    ) -> None:
        """Register a callback notified whenever pages matching owner_prefix are evicted."""
        with self._lock:
            self._callbacks.append((str(owner_prefix), callback))

    def set_donatable(self, page_ids: Sequence[int], donatable: bool) -> None:
        """Mark specific allocated pages as donatable (evictable) or pinned."""
        with self._lock:
            flag = bool(donatable)
            for pid in page_ids:
                idx = int(pid)
                if not (0 <= idx < self.total_pages):
                    raise IndexError(f"page_id {idx} out of range [0, {self.total_pages})")
                if self._pages[idx].owner is not None:
                    self._pages[idx].donatable = flag

    def set_owner_priority(
        self,
        owner: str,
        priority: float,
        *,
        donatable: bool | None = None,
    ) -> None:
        """Update priority (and optionally donatable status) for all pages of owner."""
        with self._lock:
            pids = self._owner_pages.get(str(owner))
            if not pids:
                return
            prio = float(priority)
            for pid in pids:
                meta = self._pages[pid]
                meta.priority = prio
                if donatable is not None:
                    meta.donatable = bool(donatable)

    def touch_pages(self, page_ids: Sequence[int]) -> None:
        """Refresh recency timestamps on active pages."""
        with self._lock:
            for pid in page_ids:
                idx = int(pid)
                if 0 <= idx < self.total_pages and self._pages[idx].owner is not None:
                    self._clock += 1
                    self._pages[idx].last_touch = self._clock

    def pages_for_owner(self, owner: str) -> list[int]:
        with self._lock:
            return sorted(self._owner_pages.get(str(owner), set()))

    def _dec_kind(self, kind: str) -> None:
        if kind == "kv":
            self._kv_pages -= 1
        elif kind == "moe":
            self._moe_pages -= 1
        elif kind == "other":
            self._other_pages -= 1

    def _inc_kind(self, kind: str) -> None:
        if kind == "kv":
            self._kv_pages += 1
        elif kind == "moe":
            self._moe_pages += 1
        elif kind == "other":
            self._other_pages += 1

    def evict_donatable_pages(self, n: int, requester: str) -> list[int]:
        """Evict up to n lowest-priority donatable pages to satisfy requester demand."""
        need = int(n)
        if need <= 0:
            return []

        req_owner = str(requester)
        req_kind = _page_owner_kind(req_owner)
        evicted: list[int] = []
        evicted_by_owner: dict[str, list[int]] = {}
        callbacks_snapshot: list[tuple[str, Callable[[list[int]], None]]] = []

        with self._lock:
            candidates: list[tuple[int, float, int, int]] = []
            for pid, meta in enumerate(self._pages):
                if meta.owner is None or not meta.donatable:
                    continue
                same_owner = 1 if meta.owner == req_owner else 0
                candidates.append((same_owner, meta.priority, meta.last_touch, pid))
            candidates.sort()

            for same_owner, _prio, _touch, pid in candidates:
                if len(evicted) >= need:
                    break
                if same_owner == 1:
                    # Prefer cross-owner donation; never evict requester's own pages here.
                    continue
                meta = self._pages[pid]
                if meta.owner is None:
                    continue
                if meta.kind == "kv" and self._kv_pages <= self.min_kv_pages:
                    continue
                if meta.kind == "moe" and self._moe_pages <= self.min_moe_pages:
                    continue

                old_owner = meta.owner
                old_kind = meta.kind
                owner_set = self._owner_pages.get(old_owner)
                if owner_set is not None:
                    owner_set.discard(pid)
                    if not owner_set:
                        del self._owner_pages[old_owner]

                self._dec_kind(old_kind)
                if old_kind == "kv" and req_kind == "moe":
                    self._donations_kv_to_moe += 1
                elif old_kind == "moe" and req_kind == "kv":
                    self._donations_moe_to_kv += 1

                meta.owner = None
                meta.kind = "free"
                meta.priority = 0.0
                meta.donatable = True
                meta.last_touch = 0
                self._free.append(pid)
                self._evictions += 1

                evicted.append(pid)
                evicted_by_owner.setdefault(old_owner, []).append(pid)

            callbacks_snapshot = list(self._callbacks)

        for owner_key, pids in evicted_by_owner.items():
            for prefix, cb in callbacks_snapshot:
                if not prefix or owner_key == prefix or owner_key.startswith(prefix):
                    cb(list(pids))

        return evicted

    def alloc_pages(self, n: int, owner: str, priority: float = 0.0) -> list[int]:
        """Allocate n pages for owner, elastically reclaiming donatable pages if needed."""
        need = int(n)
        if need < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if need == 0:
            return []

        owner_str = str(owner)
        kind = _page_owner_kind(owner_str)
        prio = float(priority)

        with self._lock:
            deficit = need - len(self._free)
            if deficit > 0:
                self.evict_donatable_pages(deficit, requester=owner_str)
            if len(self._free) < need:
                raise MemoryError(
                    f"RimuruPagePool exhausted: requested {need} pages for {owner_str!r}, "
                    f"only {len(self._free)} available after eviction"
                )

            allocated: list[int] = []
            owner_set = self._owner_pages.setdefault(owner_str, set())
            for _ in range(need):
                pid = self._free.pop()
                self._clock += 1
                meta = self._pages[pid]
                meta.owner = owner_str
                meta.kind = kind
                meta.priority = prio
                meta.donatable = True
                meta.last_touch = self._clock
                owner_set.add(pid)
                self._inc_kind(kind)
                allocated.append(pid)
            self._alloc_count += need
            return allocated

    def free_pages(self, page_ids: Sequence[int]) -> None:
        """Return previously allocated pages back to the unified free list."""
        with self._lock:
            for pid in page_ids:
                idx = int(pid)
                if not (0 <= idx < self.total_pages):
                    raise IndexError(f"page_id {idx} out of range [0, {self.total_pages})")
                meta = self._pages[idx]
                if meta.owner is None:
                    continue
                owner_set = self._owner_pages.get(meta.owner)
                if owner_set is not None:
                    owner_set.discard(idx)
                    if not owner_set:
                        del self._owner_pages[meta.owner]
                self._dec_kind(meta.kind)
                meta.owner = None
                meta.kind = "free"
                meta.priority = 0.0
                meta.donatable = True
                meta.last_touch = 0
                self._free.append(idx)
                self._free_count += 1

    def lend_prefill_scratch_bytes(self, nbytes: int) -> int:
        """Temporarily convert idle prefill workspace bytes into extra decode VRAM pages."""
        n = int(nbytes)
        if n < 0:
            raise ValueError(f"nbytes must be non-negative, got {nbytes}")
        extra_pages = n // self.page_bytes
        if extra_pages <= 0:
            return 0
        with self._lock:
            start_pid = len(self._pages)
            for offset in range(extra_pages):
                pid = start_pid + offset
                self._pages.append(_RimuruPageMeta())
                self._free.append(pid)
                self._lent_prefill_pages.append(pid)
            self.total_pages = len(self._pages)
            return extra_pages

    def reclaim_prefill_scratch_bytes(self) -> int:
        """Reclaim previously lent prefill scratch pages before the next prefill pass."""
        evicted_by_owner: dict[str, list[int]] = {}
        callbacks_snapshot: list[tuple[str, Callable[[list[int]], None]]] = []
        with self._lock:
            if not self._lent_prefill_pages:
                return 0
            lent_set = set(self._lent_prefill_pages)
            reclaimed = len(self._lent_prefill_pages)
            for pid in sorted(self._lent_prefill_pages):
                meta = self._pages[pid]
                if meta.owner is not None:
                    old_owner = meta.owner
                    owner_set = self._owner_pages.get(old_owner)
                    if owner_set is not None:
                        owner_set.discard(pid)
                        if not owner_set:
                            del self._owner_pages[old_owner]
                    self._dec_kind(meta.kind)
                    self._evictions += 1
                    evicted_by_owner.setdefault(old_owner, []).append(pid)
            self._free = [pid for pid in self._free if pid not in lent_set]
            del self._pages[self._base_total_pages :]
            self.total_pages = self._base_total_pages
            self._lent_prefill_pages.clear()
            callbacks_snapshot = list(self._callbacks)

        for owner_key, pids in evicted_by_owner.items():
            for prefix, cb in callbacks_snapshot:
                if not prefix or owner_key == prefix or owner_key.startswith(prefix):
                    cb(list(pids))
        return reclaimed

    def stats(self) -> dict[str, int]:
        with self._lock:
            free_n = len(self._free)
            used_n = self.total_pages - free_n
            return {
                "total_pages": self.total_pages,
                "free_pages": free_n,
                "used_pages": used_n,
                "kv_pages": self._kv_pages,
                "moe_pages": self._moe_pages,
                "other_pages": self._other_pages,
                "page_bytes": self.page_bytes,
                "total_bytes": self.total_pages * self.page_bytes,
                "evictions": self._evictions,
                "donations_kv_to_moe": self._donations_kv_to_moe,
                "donations_moe_to_kv": self._donations_moe_to_kv,
                "alloc_count": self._alloc_count,
                "free_count": self._free_count,
                "lent_prefill_pages": len(self._lent_prefill_pages),
            }


def compute_freetoken_q_star(
    pcie_gbps: float,
    cpu_hrq_gbps: float,
    gpu_gbps: float,
) -> float:
    """Analytical FreeToken optimal PCIe-vs-CPU cold-expert split ratio q* in [0, 1].

    Balances the pipelined PCIe+GPU transfer-and-compute path against concurrent
    in-place CPU HRQ execution:
        R_pcie_gpu = (pcie * gpu) / (pcie + gpu)
        q* = R_pcie_gpu / (R_pcie_gpu + cpu_hrq)
    """
    pcie = float(pcie_gbps)
    cpu = float(cpu_hrq_gbps)
    gpu = float(gpu_gbps)
    if pcie < 0.0 or cpu < 0.0 or gpu < 0.0:
        raise ValueError(
            f"bandwidths must be non-negative, got pcie={pcie}, cpu={cpu}, gpu={gpu}"
        )
    if pcie == 0.0 or gpu == 0.0:
        return 0.0
    if cpu == 0.0:
        return 1.0
    r_pcie_gpu = (pcie * gpu) / (pcie + gpu)
    return float(r_pcie_gpu / (r_pcie_gpu + cpu))


class FreeTokenCoExecutor:
    """FreeToken CPU-GPU cold-expert router with Mojo HRQ C-ABI hook and pre-attn prefetch.

    Splits cold-expert misses analytically via q* between PCIe H2D + GPU execution
    and overlapped Mojo CPU HRQ execution (``mate._bridge.hrq_moe_cold_experts_pool``
    when available, with deterministic PyTorch FP32 fallback).
    """

    def __init__(
        self,
        pcie_gbps: float = 25.0,
        cpu_hrq_gbps: float = 90.0,
        gpu_gbps: float = 1792.0,
        *,
        pool_ptr: int = 0,
        hrq_fmt: int = 0,
        act_kind: int = 0,
    ) -> None:
        self.pcie_gbps = float(pcie_gbps)
        self.cpu_hrq_gbps = float(cpu_hrq_gbps)
        self.gpu_gbps = float(gpu_gbps)
        self.pool_ptr = int(pool_ptr)
        self.hrq_fmt = int(hrq_fmt)
        self.act_kind = int(act_kind)
        self.native_dispatches = 0
        self.torch_fallback_dispatches = 0
        self.prefetch_calls = 0

    @staticmethod
    def compute_freetoken_q_star(
        pcie_gbps: float,
        cpu_hrq_gbps: float,
        gpu_gbps: float,
    ) -> float:
        return compute_freetoken_q_star(pcie_gbps, cpu_hrq_gbps, gpu_gbps)

    @property
    def q_star(self) -> float:
        return compute_freetoken_q_star(self.pcie_gbps, self.cpu_hrq_gbps, self.gpu_gbps)

    def split_cold_experts(
        self,
        cold_expert_ids: Sequence[int],
        q_star: float | None = None,
    ) -> tuple[list[int], list[int]]:
        """Deterministically partition unique cold expert IDs into (pcie_gpu_ids, cpu_hrq_ids)."""
        unique_sorted = sorted({int(e) for e in cold_expert_ids if int(e) >= 0})
        if not unique_sorted:
            return [], []
        q = self.q_star if q_star is None else max(0.0, min(1.0, float(q_star)))
        n_pcie = int(round(q * len(unique_sorted)))
        n_pcie = max(0, min(len(unique_sorted), n_pcie))
        return unique_sorted[:n_pcie], unique_sorted[n_pcie:]

    def execute_cold_experts(
        self,
        x_f32: torch.Tensor,
        cold_tok_ids: Sequence[int] | torch.Tensor,
        cold_expert_ids: Sequence[int] | torch.Tensor,
        cold_weights: Sequence[float] | torch.Tensor,
        experts: Sequence[nn.Module] | Callable[[int], nn.Module],
        *,
        hrq_buffers: Mapping[str, Any] | None = None,
        deterministic_psr: bool = True,
    ) -> torch.Tensor:
        """Execute cold (token, expert) jobs on CPU using Mojo HRQ pool or PyTorch fallback.

        Always accumulates in deterministic ascending logical expert_id order when
        ``deterministic_psr=True``.
        """
        x_cpu = x_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if x_cpu.ndim != 2:
            x_cpu = x_cpu.reshape(-1, x_cpu.shape[-1])
        batch_m, hidden_size = int(x_cpu.shape[0]), int(x_cpu.shape[1])

        tok_list = (
            [int(v) for v in cold_tok_ids.detach().cpu().reshape(-1).tolist()]
            if isinstance(cold_tok_ids, torch.Tensor)
            else [int(v) for v in cold_tok_ids]
        )
        exp_list = (
            [int(v) for v in cold_expert_ids.detach().cpu().reshape(-1).tolist()]
            if isinstance(cold_expert_ids, torch.Tensor)
            else [int(v) for v in cold_expert_ids]
        )
        w_list = (
            [float(v) for v in cold_weights.detach().cpu().reshape(-1).tolist()]
            if isinstance(cold_weights, torch.Tensor)
            else [float(v) for v in cold_weights]
        )

        n_jobs = len(tok_list)
        if n_jobs != len(exp_list) or n_jobs != len(w_list):
            raise ValueError("cold_tok_ids, cold_expert_ids, and cold_weights must have equal length")

        out_f32 = torch.zeros((batch_m, hidden_size), dtype=torch.float32, device="cpu")
        if n_jobs == 0 or batch_m == 0:
            return out_f32

        order = list(range(n_jobs))
        if deterministic_psr:
            order.sort(key=lambda idx: (exp_list[idx], tok_list[idx], idx))

        # Fast path: native Mojo C-ABI batched cold-expert pool (W1-5) when attached.
        native_fn = getattr(_bridge, "hrq_moe_cold_experts_pool", None)
        if callable(native_fn) and hrq_buffers is not None:
            ordered_toks = torch.tensor([tok_list[i] for i in order], dtype=torch.int32)
            ordered_exps = torch.tensor([exp_list[i] for i in order], dtype=torch.int32)
            ordered_ws = torch.tensor([w_list[i] for i in order], dtype=torch.float32)
            rc = native_fn(
                hrq_buffers.get("pool_ptr", self.pool_ptr),
                x_cpu,
                ordered_toks,
                ordered_exps,
                ordered_ws,
                hrq_buffers["gate_up_ptrs"],
                hrq_buffers["gate_up_sc"],
                hrq_buffers["down_ptrs"],
                hrq_buffers["down_sc"],
                hrq_buffers["signs_in"],
                hrq_buffers["down_signs"],
                int(hrq_buffers.get("hrq_fmt", self.hrq_fmt)),
                hidden_size,
                int(hrq_buffers["inter_size"]),
                int(hrq_buffers.get("act_kind", self.act_kind)),
                out_f32,
            )
            if rc == 0:
                self.native_dispatches += 1
                return out_f32

        # Graceful deterministic PyTorch CPU reference fallback.
        self.torch_fallback_dispatches += 1
        get_exp: Callable[[int], nn.Module] = (
            experts if callable(experts) else (lambda eid: experts[eid])
        )
        with torch.no_grad():
            for idx in order:
                tok_i = tok_list[idx]
                exp_i = exp_list[idx]
                w_i = w_list[idx]
                exp_mod = get_exp(exp_i)
                exp_dev = _module_device(exp_mod)
                x_row = x_cpu[tok_i : tok_i + 1].to(device=exp_dev)
                y_row = exp_mod(x_row).to(device="cpu", dtype=torch.float32)
                out_f32[tok_i] = out_f32[tok_i] + (y_row[0] * w_i)
        return out_f32

    def predict_and_prefetch_experts(
        self,
        x_pre_attn: torch.Tensor,
        router_weight: torch.Tensor,
        top_k: int = 2,
        *,
        prefetch_fn: Callable[[list[int]], None] | None = None,
    ) -> torch.Tensor:
        """Training-free pre-attention router prefetch using the pre-attention residual stream.

        Projects ``x_pre_attn`` against the next MoE layer's router weight to predict
        likely top-k expert IDs ahead of attention completion and optionally triggers
        a non-blocking prefetch callback.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        self.prefetch_calls += 1
        with torch.no_grad():
            w = router_weight.to(device=x_pre_attn.device, dtype=x_pre_attn.dtype)
            logits = F.linear(x_pre_attn, w)
            k_eff = min(int(top_k), int(logits.shape[-1]))
            _, predicted_ids = torch.topk(logits, k=k_eff, dim=-1)

        if prefetch_fn is not None:
            is_capturing = (
                x_pre_attn.is_cuda
                and hasattr(torch.cuda, "is_current_stream_capturing")
                and torch.cuda.is_current_stream_capturing()
            )
            if not is_capturing:
                unique_ids = sorted({int(v) for v in predicted_ids.detach().cpu().reshape(-1).tolist()})
                prefetch_fn(unique_ids)

        return predicted_ids

    def submit_cold_experts_async(
        self,
        x_f32: torch.Tensor,
        cold_tok_ids: Sequence[int] | torch.Tensor,
        cold_expert_ids: Sequence[int] | torch.Tensor,
        cold_weights: Sequence[float] | torch.Tensor,
        experts: Sequence[nn.Module] | Callable[[int], nn.Module],
        *,
        hrq_buffers: Mapping[str, Any] | None = None,
        deterministic_psr: bool = True,
    ) -> dict[str, Any]:
        """Submit cold experts to Mojo async spin-pool when available, else compute deterministically."""
        submit_fn = getattr(_bridge, "hrq_moe_submit_async", None)
        wait_fn = getattr(_bridge, "hrq_moe_wait", None)
        if callable(submit_fn) and callable(wait_fn) and hrq_buffers is not None:
            x_cpu = x_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if x_cpu.ndim != 2:
                x_cpu = x_cpu.reshape(-1, x_cpu.shape[-1])
            batch_m, hidden_size = int(x_cpu.shape[0]), int(x_cpu.shape[1])
            out_f32 = torch.zeros((batch_m, hidden_size), dtype=torch.float32, device="cpu")
            tok_t = (
                cold_tok_ids.detach().to(device="cpu", dtype=torch.int32).reshape(-1).contiguous()
                if isinstance(cold_tok_ids, torch.Tensor)
                else torch.tensor([int(v) for v in cold_tok_ids], dtype=torch.int32)
            )
            exp_t = (
                cold_expert_ids.detach().to(device="cpu", dtype=torch.int32).reshape(-1).contiguous()
                if isinstance(cold_expert_ids, torch.Tensor)
                else torch.tensor([int(v) for v in cold_expert_ids], dtype=torch.int32)
            )
            w_t = (
                cold_weights.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
                if isinstance(cold_weights, torch.Tensor)
                else torch.tensor([float(v) for v in cold_weights], dtype=torch.float32)
            )
            handle = submit_fn(
                hrq_buffers.get("pool_ptr", self.pool_ptr),
                x_cpu,
                tok_t,
                exp_t,
                w_t,
                hrq_buffers["gate_up_ptrs"],
                hrq_buffers["gate_up_sc"],
                hrq_buffers["down_ptrs"],
                hrq_buffers["down_sc"],
                hrq_buffers["signs_in"],
                hrq_buffers["down_signs"],
                int(hrq_buffers.get("hrq_fmt", self.hrq_fmt)),
                hidden_size,
                int(hrq_buffers["inter_size"]),
                int(hrq_buffers.get("act_kind", self.act_kind)),
                out_f32,
            )
            if handle is not None and handle != -1:
                self.native_dispatches += 1
                return {"kind": "native_async", "handle": handle, "out_f32": out_f32}

        out_sync = self.execute_cold_experts(
            x_f32,
            cold_tok_ids,
            cold_expert_ids,
            cold_weights,
            experts,
            hrq_buffers=hrq_buffers,
            deterministic_psr=deterministic_psr,
        )
        return {"kind": "sync", "out_f32": out_sync}

    def wait_cold_experts_async(self, ticket: Mapping[str, Any]) -> torch.Tensor:
        """Await a ticket returned by ``submit_cold_experts_async`` and return the FP32 partial sum."""
        if ticket.get("kind") == "native_async":
            wait_fn = getattr(_bridge, "hrq_moe_wait", None)
            if callable(wait_fn):
                wait_fn(ticket["handle"])
        return ticket["out_f32"]


def _pack_expert_pair_slabs(
    experts: Sequence[QuantizedExpertFFN],
    hot_slot_to_expert: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    """Pack hot experts' gate/up/down CPTC-TQIR buffers into contiguous slab tensors."""
    if not hot_slot_to_expert:
        raise ValueError("hot_slot_to_expert must be non-empty")

    first = experts[hot_slot_to_expert[0]]
    g0, u0, d0 = first.gate_proj, first.up_proj, first.down_proj
    if not (isinstance(g0, TrellisLinear) and isinstance(u0, TrellisLinear) and isinstance(d0, TrellisLinear)):
        raise TypeError("PSRExpertCache requires TrellisLinear gate/up/down projections")

    subspace_dim = int(g0.subspace_dim)
    bits = int(g0.bits)
    trellis_depth = int(g0.trellis_depth)
    a0 = int(g0.a0)
    a1 = int(g0.a1)
    hidden_size = int(g0.in_features)
    inter_size = int(g0.out_features)
    padded_in = int(g0.padded_in)
    padded_ff = int(d0.padded_in)
    tile_rows = 256 // subspace_dim
    if inter_size % tile_rows != 0:
        raise ValueError(f"inter_size ({inter_size}) must be divisible by tile_rows ({tile_rows})")

    gu_packed_list: list[torch.Tensor] = []
    gu_scales_list: list[torch.Tensor] = []
    dn_packed_list: list[torch.Tensor] = []
    dn_scales_list: list[torch.Tensor] = []
    dn_signs_list: list[torch.Tensor] = []
    slot_bits_list: list[int] = []

    for eid in hot_slot_to_expert:
        exp = experts[eid]
        g, u, d = exp.gate_proj, exp.up_proj, exp.down_proj
        if not (isinstance(g, TrellisLinear) and isinstance(u, TrellisLinear) and isinstance(d, TrellisLinear)):
            raise TypeError(f"expert {eid} projections must be TrellisLinear")
        ebits = int(g.bits)
        if int(u.bits) != ebits or int(d.bits) != ebits:
            raise ValueError(
                f"expert {eid} has mismatched projection bit-widths ({g.bits}, {u.bits}, {d.bits})"
            )
        gu_p = torch.cat([g.packed.detach().reshape(-1), u.packed.detach().reshape(-1)], dim=0)
        gu_s = torch.cat([g.tile_scales.detach().reshape(-1), u.tile_scales.detach().reshape(-1)], dim=0)
        dn_p = d.packed.detach().reshape(-1)
        dn_s = d.tile_scales.detach().reshape(-1)
        dn_sg = d.signs_in.detach().to(dtype=torch.int8).reshape(padded_ff)
        gu_packed_list.append(gu_p)
        gu_scales_list.append(gu_s)
        dn_packed_list.append(dn_p)
        dn_scales_list.append(dn_s)
        dn_signs_list.append(dn_sg)
        slot_bits_list.append(ebits)

    mixed_bits = len(set(slot_bits_list)) > 1
    if mixed_bits:
        max_gu = max(int(t.numel()) for t in gu_packed_list)
        max_dn = max(int(t.numel()) for t in dn_packed_list)
        gu_packed_list = [
            t if int(t.numel()) == max_gu else F.pad(t, (0, max_gu - int(t.numel())))
            for t in gu_packed_list
        ]
        dn_packed_list = [
            t if int(t.numel()) == max_dn else F.pad(t, (0, max_dn - int(t.numel())))
            for t in dn_packed_list
        ]

    out_slabs: dict[str, Any] = {
        "gate_up_packed": torch.stack(gu_packed_list, dim=0).to(device=device).contiguous(),
        "gate_up_scales": torch.stack(gu_scales_list, dim=0).to(device=device, dtype=torch.float32).contiguous(),
        "down_packed": torch.stack(dn_packed_list, dim=0).to(device=device).contiguous(),
        "down_scales": torch.stack(dn_scales_list, dim=0).to(device=device, dtype=torch.float32).contiguous(),
        "down_signs_in": torch.stack(dn_signs_list, dim=0).to(device=device, dtype=torch.int8).contiguous(),
        "input_signs_in": g0.signs_in.detach().to(device=device, dtype=torch.int8).contiguous(),
        "lut_f32": g0.lut_f32.detach().to(device=device, dtype=torch.float32).contiguous(),
        "hidden_size": hidden_size,
        "inter_size": inter_size,
        "padded_in": padded_in,
        "padded_ff": padded_ff,
        "subspace_dim": subspace_dim,
        "bits": max(slot_bits_list) if mixed_bits else bits,
        "trellis_depth": trellis_depth,
        "a0": a0,
        "a1": a1,
    }
    if mixed_bits:
        out_slabs["slot_bits"] = torch.tensor(slot_bits_list, dtype=torch.int8, device=device)
    return out_slabs


class PSRExpertCache:
    """PSR deterministic logical expert cache backed by a device-side slot_table and Rimuru pages.

    Maintains a stable device ``slot_table[num_experts]`` mapping each logical
    ``expert_id`` to its physical slab slot (or ``-1`` when cold/offloaded) so
    grouped CUDA-Graph MoE kernels never sync to host and always reduce outputs
    in deterministic ascending logical ``expert_id`` order.
    """

    def __init__(
        self,
        experts: Sequence[QuantizedExpertFFN],
        hot_experts: Sequence[int] | None = None,
        *,
        device: str | torch.device | None = None,
        layer_tag: str = "moe",
    ) -> None:
        self.experts = list(experts)
        self.num_experts = len(self.experts)
        self.layer_tag = str(layer_tag)
        self.device = torch.device(device) if device is not None else _module_device(self.experts[0])

        self.slot_table = torch.full(
            (self.num_experts,), -1, dtype=torch.int32, device=self.device
        )
        self.slot_to_expert: list[int] = []
        self.slabs: dict[str, Any] | None = None

        self._pool: PagePoolProtocol | None = None
        self._pages_per_expert = 1
        self._expert_pages: dict[int, list[int]] = {}
        self._page_to_expert: dict[int, int] = {}

        initial = list(range(self.num_experts)) if hot_experts is None else [int(e) for e in hot_experts]
        self.set_hot_experts(initial)

    def _owner_key(self, expert_id: int) -> str:
        return f"moe:{self.layer_tag}:e{expert_id}"

    def _on_pool_evict(self, evicted_pages: list[int]) -> None:
        evicted_experts: set[int] = set()
        for pid in evicted_pages:
            eid = self._page_to_expert.pop(int(pid), None)
            if eid is not None:
                evicted_experts.add(eid)
                pages = self._expert_pages.get(eid)
                if pages is not None and int(pid) in pages:
                    pages.remove(int(pid))
                    if not pages:
                        del self._expert_pages[eid]
        for eid in sorted(evicted_experts):
            self.slot_table[eid] = -1

    def attach_page_pool(
        self,
        pool: PagePoolProtocol,
        *,
        pages_per_expert: int = 1,
        priority: float = 1.0,
    ) -> None:
        """Bind this expert cache to a RimuruPagePool and reserve pages for resident hot slots."""
        if int(pages_per_expert) <= 0:
            raise ValueError(f"pages_per_expert must be positive, got {pages_per_expert}")
        self._pool = pool
        self._pages_per_expert = int(pages_per_expert)
        if hasattr(pool, "register_eviction_callback"):
            pool.register_eviction_callback(f"moe:{self.layer_tag}:", self._on_pool_evict)

        # Allocate pages for currently resident hot experts (evicting or marking cold if tight).
        for eid in list(self.slot_to_expert):
            if eid in self._expert_pages:
                continue
            try:
                pids = pool.alloc_pages(
                    self._pages_per_expert,
                    owner=self._owner_key(eid),
                    priority=float(priority),
                )
            except MemoryError:
                self.slot_table[eid] = -1
                continue
            self._expert_pages[eid] = list(pids)
            for pid in pids:
                self._page_to_expert[int(pid)] = eid

    def set_slot_mapping(self, logical_to_slot: Mapping[int, int]) -> None:
        """Configure an explicit logical expert_id -> physical slab slot mapping (in-place)."""
        cleaned: dict[int, int] = {}
        for eid_raw, slot_raw in logical_to_slot.items():
            eid = int(eid_raw)
            slot = int(slot_raw)
            if not (0 <= eid < self.num_experts):
                raise ValueError(f"expert_id {eid} out of range [0, {self.num_experts})")
            if slot >= 0:
                cleaned[eid] = slot

        if not cleaned:
            self.slot_table.fill_(-1)
            self.slot_to_expert = []
            self.slabs = None
            return

        max_slot = max(cleaned.values())
        slot_to_exp = [-1] * (max_slot + 1)
        for eid, slot in cleaned.items():
            if slot_to_exp[slot] != -1:
                raise ValueError(f"duplicate physical slot {slot} in slot mapping")
            slot_to_exp[slot] = eid
        if any(e < 0 for e in slot_to_exp):
            raise ValueError("physical slots must be contiguous [0..n_hot_slots-1]")

        self.slot_to_expert = slot_to_exp
        self.slabs = _pack_expert_pair_slabs(self.experts, self.slot_to_expert, self.device)
        new_table = torch.full((self.num_experts,), -1, dtype=torch.int32, device=self.device)
        for slot, eid in enumerate(self.slot_to_expert):
            new_table[eid] = slot
        self.slot_table.copy_(new_table)

    def set_hot_experts(self, hot_ids: Sequence[int]) -> None:
        """Pack the given logical expert IDs into physical slots [0..len-1] in order."""
        unique_ordered: list[int] = []
        seen: set[int] = set()
        for raw_id in hot_ids:
            eid = int(raw_id)
            if not (0 <= eid < self.num_experts):
                raise ValueError(f"expert_id {eid} out of range [0, {self.num_experts})")
            if eid not in seen:
                seen.add(eid)
                unique_ordered.append(eid)
        self.set_slot_mapping({eid: slot for slot, eid in enumerate(unique_ordered)})

    def is_hot(self, expert_id: int) -> bool:
        eid = int(expert_id)
        return 0 <= eid < self.num_experts and int(self.slot_table[eid].item()) >= 0

    def to(self, device: str | torch.device) -> PSRExpertCache:
        dev = torch.device(device)
        if dev != self.device:
            self.device = dev
            self.slot_table = self.slot_table.to(device=dev)
            if self.slabs is not None:
                for k, v in list(self.slabs.items()):
                    if isinstance(v, torch.Tensor):
                        self.slabs[k] = v.to(device=dev)
        return self

    @staticmethod
    def psr_reduce_contributions(
        contributions_by_expert: Mapping[int, torch.Tensor],
        out_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Accumulate per-expert FP32 tensors strictly in ascending logical expert_id order."""
        acc = torch.zeros(out_shape, dtype=torch.float32, device=device)
        for eid in sorted(contributions_by_expert.keys()):
            acc = acc + contributions_by_expert[eid].to(device=device, dtype=torch.float32)
        return acc.to(dtype=dtype)


def _quantize_rot_i8(
    x2d: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    padded_in: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate x2d via signed FWHT and quantize per subspace_dim group to (int8, float32 scales)."""
    x_f32 = x2d.to(dtype=torch.float32)
    if padded_in > x_f32.shape[1]:
        x_f32 = F.pad(x_f32, (0, padded_in - x_f32.shape[1]))
    x_rot = _fwht_torch_subspace(
        x_f32, signs_in.to(device=x_f32.device, dtype=torch.float32), subspace_dim, inverse=False
    )
    n_groups = padded_in // subspace_dim
    x_g = x_rot.reshape(x_rot.shape[0], n_groups, subspace_dim)
    amax = x_g.abs().amax(dim=-1)
    scales = torch.where(amax > 1e-8, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv = torch.where(amax > 1e-8, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(x_g * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(x_rot.shape[0], padded_in).contiguous(), scales.to(torch.float32).contiguous()


class TrellisMoEBlock(nn.Module):
    """Sparse MoE FFN conforming to GroupedMoEProtocol with PSR cache, Rimuru pool, and FreeToken.

    Routes CUDA inference through the CUDA-Graph-safe ``mate_cuda_grouped_moe_trellis_ffn``
    kernel (zero ``.unique().tolist()`` host syncs) while preserving deterministic PSR
    ascending logical expert-ID accumulation across both resident and hybrid CPU-GPU paths.
    """

    def __init__(
        self,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int = 2,
        shared_dim: int | None = None,
        policy: RoleQuantPolicy | None = None,
        resident_budget: int | None = None,
        seed: int = 0,
        act_kind: int = 0,
        deterministic_psr: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.expert_dim = expert_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.policy = policy or RoleQuantPolicy()
        self.act_kind = int(act_kind)
        self.deterministic_psr = bool(deterministic_psr)
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)

        gen = torch.Generator().manual_seed(seed)
        routed_list: list[QuantizedExpertFFN] = []
        # Share input FWHT sign vector across all experts' gate_proj and up_proj so a
        # single rotated x_rot_i8 serves every active expert in grouped_moe_trellis_ffn.
        shared_in_seed = int(seed)
        for idx in range(num_experts):
            g_lin = nn.Linear(hidden_dim, expert_dim, bias=False)
            u_lin = nn.Linear(hidden_dim, expert_dim, bias=False)
            d_lin = nn.Linear(expert_dim, hidden_dim, bias=False)
            with torch.no_grad():
                g_lin.weight.normal_(0.0, 0.02, generator=gen)
                u_lin.weight.normal_(0.0, 0.02, generator=gen)
                d_lin.weight.normal_(0.0, 0.02, generator=gen)
            routed_list.append(
                QuantizedExpertFFN(
                    TrellisLinear.from_linear(
                        g_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=shared_in_seed,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        u_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=shared_in_seed,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        d_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx + 1,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                )
            )

        self.pager = LRUExpertPager(routed_list, resident_budget=resident_budget)
        # Register resident experts as submodules when not paging so LoRA / state_dict work cleanly.
        self.routed_experts = nn.ModuleList(routed_list) if self.pager.bypassed else None
        self._has_lora = False
        self._page_pool: PagePoolProtocol | None = None
        self.psr_cache: PSRExpertCache | None = None
        self.co_executor = FreeTokenCoExecutor()
        self._offload_engine: Any = None
        self._offload_layer_id: int = 0

        if self.routed_experts is not None:
            try:
                self.psr_cache = PSRExpertCache(list(self.routed_experts))
            except (TypeError, ValueError):
                self.psr_cache = None

        self.shared_expert: QuantizedExpertFFN | None = None
        if shared_dim is not None and shared_dim > 0:
            sg = nn.Linear(hidden_dim, shared_dim, bias=False)
            su = nn.Linear(hidden_dim, shared_dim, bias=False)
            sd = nn.Linear(shared_dim, hidden_dim, bias=False)
            with torch.no_grad():
                sg.weight.normal_(0.0, 0.02, generator=gen)
                su.weight.normal_(0.0, 0.02, generator=gen)
                sd.weight.normal_(0.0, 0.02, generator=gen)
            self.shared_expert = QuantizedExpertFFN(
                Int8Linear.from_linear(sg),
                Int8Linear.from_linear(su),
                Int8Linear.from_linear(sd),
            )

    def _ensure_psr_cache(self, device: torch.device) -> PSRExpertCache | None:
        if self.routed_experts is None or self._has_lora:
            return None
        if self.psr_cache is None:
            try:
                self.psr_cache = PSRExpertCache(list(self.routed_experts), device=device)
            except (TypeError, ValueError):
                return None
        else:
            self.psr_cache.to(device)
        return self.psr_cache

    def set_page_pool(self, pool: PagePoolProtocol) -> None:
        """Attach an elastic RimuruPagePool (GroupedMoEProtocol)."""
        self._page_pool = pool
        if self.psr_cache is not None:
            self.psr_cache.attach_page_pool(pool)

    def attach_offload_engine(self, engine: Any, layer_id: int = 0) -> None:
        """Attach a 3-tier strictly-lossless DoorbellOffloadEngine for this MoE layer."""
        self._offload_engine = engine
        self._offload_layer_id = int(layer_id)

    def detach_offload_engine(self) -> None:
        """Detach any attached DoorbellOffloadEngine and restore default resident/paged execution."""
        self._offload_engine = None
        self._offload_layer_id = 0

    def compute_freetoken_q_star(
        self,
        pcie_gbps: float,
        cpu_hrq_gbps: float,
        gpu_gbps: float,
    ) -> float:
        """Compute optimal FreeToken cold-expert split ratio q* (GroupedMoEProtocol)."""
        return compute_freetoken_q_star(pcie_gbps, cpu_hrq_gbps, gpu_gbps)

    def attach_lora(self, r: int = 4, alpha: float = 8.0) -> None:
        if self.routed_experts is None:
            raise RuntimeError("LoRA attachment requires resident experts (disable disk paging)")
        for exp in self.routed_experts:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(exp, attr)
                if isinstance(sub, TrellisLinear):
                    setattr(exp, attr, TrellisQLoRALinear(sub, r=r, alpha=alpha))
        self._has_lora = True
        self.psr_cache = None

    def forward_graph(
        self,
        x_rot_i8: torch.Tensor,
        x_scales: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe grouped MoE FFN (GroupedMoEProtocol, zero host sync on CUDA)."""
        device = x_rot_i8.device
        cache = self._ensure_psr_cache(device)
        if cache is None or cache.slabs is None:
            target_dtype = torch.float32 if out_dtype is None else out_dtype
            return torch.zeros((x_rot_i8.shape[0], self.hidden_dim), dtype=target_dtype, device=device)

        slabs = cache.slabs
        target_dtype = (
            (torch.bfloat16 if device.type == "cuda" else torch.float32)
            if out_dtype is None
            else out_dtype
        )

        if device.type == "cuda" and cuda_ext.is_available():
            return cuda_ext.grouped_moe_trellis_ffn(
                x_rot_i8,
                x_scales,
                topk_ids,
                topk_weights,
                cache.slot_table,
                slabs["gate_up_packed"],
                slabs["gate_up_scales"],
                slabs["down_packed"],
                slabs["down_scales"],
                slabs["down_signs_in"],
                slabs["lut_f32"],
                slabs["hidden_size"],
                slabs["inter_size"],
                slabs["subspace_dim"],
                slabs["bits"],
                slabs["trellis_depth"],
                slabs["a0"],
                slabs["a1"],
                act_kind=self.act_kind,
                out_dtype=target_dtype,
                deterministic_psr=self.deterministic_psr,
            )

        # Deterministic CPU/fallback equivalent matching grouped_moe_trellis_ffn semantics:
        # skips cold experts (slot_table[eid] < 0) and reduces hot experts in ascending logical ID.
        sub_dim = slabs["subspace_dim"]
        padded_in = slabs["padded_in"]
        n_groups = padded_in // sub_dim
        x_rot_f32 = (
            x_rot_i8.to(torch.float32).reshape(x_rot_i8.shape[0], n_groups, sub_dim)
            * x_scales.to(torch.float32).reshape(x_rot_i8.shape[0], n_groups, 1)
        ).reshape(x_rot_i8.shape[0], padded_in)
        x_reconstructed = _fwht_torch_subspace(
            x_rot_f32,
            slabs["input_signs_in"].to(device=device, dtype=torch.float32),
            sub_dim,
            inverse=True,
        )[:, : self.hidden_dim]

        batch_m = int(x_rot_i8.shape[0])
        top_k = int(topk_ids.shape[1])
        slot_cpu = cache.slot_table.detach().cpu().tolist()
        ids_cpu = topk_ids.detach().cpu().tolist()
        w_cpu = topk_weights.detach().cpu().to(torch.float32)
        out = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=device)

        for m in range(batch_m):
            pairs: list[tuple[int, int]] = []
            for k_idx in range(top_k):
                eid = int(ids_cpu[m][k_idx])
                if 0 <= eid < self.num_experts and slot_cpu[eid] >= 0:
                    pairs.append((eid, k_idx))
            if self.deterministic_psr:
                pairs.sort(key=lambda item: (item[0], item[1]))
            x_tok = x_reconstructed[m : m + 1]
            acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=device)
            for eid, k_idx in pairs:
                assert self.routed_experts is not None
                y_tok = self.routed_experts[eid](x_tok).to(torch.float32)[0]
                acc = acc + (y_tok * float(w_cpu[m, k_idx].item()))
            out[m] = acc
        return out.to(dtype=target_dtype)

    def forward_hybrid_psr(
        self,
        x: torch.Tensor,
        *,
        co_executor: FreeTokenCoExecutor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hybrid hot-GPU + cold-CPU MoE forward with bit-exact PSR logical-ID reduction.

        Produces bit-for-bit identical output across any hot/cold residency split
        in ``self.psr_cache.slot_table`` because per-expert FP32 contributions are
        always accumulated in strictly ascending logical ``expert_id`` order.
        """
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        batch_m = int(x2d.shape[0])

        if topk_ids is None or topk_weights is None:
            logits = self.router(x2d)
            top_vals, topk_ids = torch.topk(logits, k=self.top_k, dim=-1)
            topk_weights = torch.softmax(top_vals, dim=-1, dtype=torch.float32)
        else:
            topk_weights = topk_weights.to(device=x2d.device, dtype=torch.float32)

        cache = self._ensure_psr_cache(x2d.device)
        exec_helper = co_executor or self.co_executor
        slot_list = (
            cache.slot_table.detach().cpu().tolist()
            if cache is not None
            else [-1] * self.num_experts
        )
        ids_list = topk_ids.detach().cpu().tolist()
        w_list = topk_weights.detach().cpu().tolist()
        get_exp: Callable[[int], nn.Module] = (
            (lambda eid: self.routed_experts[eid])
            if self.routed_experts is not None
            else self.pager.get
        )

        # Evaluate hot and cold experts independently, storing per-(m, eid, k) FP32 vectors
        # so the final reduction order is strictly ascending logical expert_id regardless of
        # which experts were hot vs cold.
        contrib_by_tok: list[list[tuple[int, int, torch.Tensor]]] = [[] for _ in range(batch_m)]
        cold_jobs: list[tuple[int, int, int, float]] = []

        for m in range(batch_m):
            for k_idx in range(len(ids_list[m])):
                eid = int(ids_list[m][k_idx])
                if not (0 <= eid < self.num_experts):
                    continue
                w_val = float(w_list[m][k_idx])
                if slot_list[eid] >= 0:
                    exp = get_exp(eid)
                    y_hot = exp(x2d[m : m + 1].to(dtype=torch.float32)).to(
                        device=x2d.device, dtype=torch.float32
                    )[0] * w_val
                    contrib_by_tok[m].append((eid, k_idx, y_hot))
                else:
                    cold_jobs.append((m, eid, k_idx, w_val))

        if cold_jobs:
            # Execute each cold job through FreeTokenCoExecutor (CPU HRQ or PyTorch fallback).
            x_f32_cpu = x2d.detach().to(device="cpu", dtype=torch.float32)
            for m, eid, k_idx, w_val in cold_jobs:
                y_cold_mat = exec_helper.execute_cold_experts(
                    x_f32_cpu[m : m + 1],
                    [0],
                    [eid],
                    [w_val],
                    get_exp,
                    deterministic_psr=True,
                )
                contrib_by_tok[m].append(
                    (eid, k_idx, y_cold_mat[0].to(device=x2d.device, dtype=torch.float32))
                )

        out = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=x2d.device)
        for m in range(batch_m):
            items = contrib_by_tok[m]
            items.sort(key=lambda item: (item[0], item[1]))
            acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=x2d.device)
            for _eid, _k_idx, vec in items:
                acc = acc + vec
            out[m] = acc

        if self.shared_expert is not None:
            out = out + self.shared_expert(x2d).to(torch.float32)
        return out.to(dtype=x.dtype).reshape(orig_shape)

    def forward_doorbell_offload(
        self,
        x: torch.Tensor,
        *,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        update_prefetch_predictor: bool = False,
        prev_layer_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute MoE layer through the attached 3-tier strictly-lossless DoorbellOffloadEngine."""
        if self._offload_engine is None:
            raise RuntimeError("no DoorbellOffloadEngine attached; call attach_offload_engine() first")
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        if topk_ids is None or topk_weights is None:
            logits = self.router(x2d)
            top_vals, topk_ids = torch.topk(logits, k=self.top_k, dim=-1)
            topk_weights = torch.softmax(top_vals, dim=-1, dtype=torch.float32)
        else:
            topk_weights = topk_weights.to(device=x2d.device, dtype=torch.float32)
        out = self._offload_engine.forward_layer(
            self._offload_layer_id,
            x2d,
            topk_ids.to(torch.int32),
            topk_weights,
            shared_expert=self.shared_expert,
            update_prefetch_predictor=update_prefetch_predictor,
            prev_layer_residual=prev_layer_residual,
        )
        return out.reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._offload_engine is not None
            and not self._has_lora
            and not (torch.is_grad_enabled() and x.requires_grad)
        ):
            return self.forward_doorbell_offload(x)

        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        logits = self.router(x2d)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = torch.softmax(top_vals, dim=-1, dtype=torch.float32)

        # CUDA-Graph-safe native grouped path: zero .unique().tolist() host syncs.
        if (
            x2d.is_cuda
            and self.routed_experts is not None
            and not self._has_lora
            and not (torch.is_grad_enabled() and x.requires_grad)
            and cuda_ext.is_available()
        ):
            cache = self._ensure_psr_cache(x2d.device)
            if cache is not None and cache.slabs is not None:
                slabs = cache.slabs
                x_rot_i8, x_scales = _quantize_rot_i8(
                    x2d, slabs["input_signs_in"], slabs["subspace_dim"], slabs["padded_in"]
                )
                out = self.forward_graph(
                    x_rot_i8,
                    x_scales,
                    top_idx.to(torch.int32),
                    probs,
                    out_dtype=x.dtype,
                )
                if self.shared_expert is not None:
                    out = out + self.shared_expert(x2d).to(x.dtype)
                return out.reshape(orig_shape)

        # Deterministic PSR ascending logical expert_id accumulation (CPU / paged / LoRA).
        # Evaluate each (m, eid, k_slot) per-row in float32 and accumulate in strictly
        # ascending (eid, k_slot) order so resident forward is bit-identical to
        # forward_hybrid_psr() and DoorbellOffloadEngine.forward_layer().
        batch_m = int(x2d.shape[0])
        if self.deterministic_psr and not (torch.is_grad_enabled() and x.requires_grad):
            ids_list = top_idx.detach().cpu().tolist()
            w_list = probs.detach().cpu().to(torch.float32).tolist()
            out = torch.zeros((batch_m, self.hidden_dim), dtype=torch.float32, device=x2d.device)
            for m in range(batch_m):
                x_row = x2d[m : m + 1].to(dtype=torch.float32)
                contribs: list[tuple[int, int, torch.Tensor]] = []
                for k_slot in range(self.top_k):
                    exp_id = int(ids_list[m][k_slot])
                    if not (0 <= exp_id < self.num_experts):
                        continue
                    exp = (
                        self.routed_experts[exp_id]
                        if self.routed_experts is not None
                        else self.pager.get(exp_id)
                    )
                    y_row = exp(x_row).to(device=x2d.device, dtype=torch.float32)[0]
                    w_val = float(w_list[m][k_slot])
                    contribs.append((exp_id, k_slot, y_row * w_val))
                contribs.sort(key=lambda item: (item[0], item[1]))
                acc = torch.zeros((self.hidden_dim,), dtype=torch.float32, device=x2d.device)
                for _eid, _k_slot, vec in contribs:
                    acc = acc + vec
                out[m] = acc
            if self.shared_expert is not None:
                out = out + self.shared_expert(x2d).to(torch.float32)
            return out.to(dtype=x.dtype).reshape(orig_shape)

        probs_cast = probs.to(x.dtype)
        out_cast = torch.zeros_like(x2d)
        for k_slot in range(self.top_k):
            idxs = top_idx[:, k_slot]
            weights = probs_cast[:, k_slot].unsqueeze(-1)
            for exp_id in sorted(idxs.unique().tolist()):
                mask = idxs == exp_id
                exp = (
                    self.routed_experts[exp_id]
                    if self.routed_experts is not None
                    else self.pager.get(exp_id)
                )
                out_cast[mask] = out_cast[mask] + exp(x2d[mask]) * weights[mask]

        if self.shared_expert is not None:
            out_cast = out_cast + self.shared_expert(x2d)
        return out_cast.reshape(orig_shape)


class LRCExpertCachePolicy:
    """Fudan DISC LRC 2x cache sizing and EMA hotness expert cache policy.

    Recommends gpu_cache_slots = max(2 * top_k, min_slots) per MoE layer, tracks an
    exponential moving average (EMA) of routed expert activation frequency, and
    promotes hot experts while evicting the coldest resident experts.
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        gpu_cache_slots: int | None = None,
        min_slots: int = 1,
        ema_decay: float = 0.95,
        promotion_threshold: float = 1.05,
        initial_hot: Sequence[int] | None = None,
    ):
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if promotion_threshold < 1.0:
            raise ValueError(f"promotion_threshold must be >= 1.0, got {promotion_threshold}")

        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.min_slots = max(0, int(min_slots))
        self.ema_decay = float(ema_decay)
        self.promotion_threshold = float(promotion_threshold)

        if gpu_cache_slots is None:
            self.gpu_cache_slots = self.recommend_cache_slots(
                self.num_experts, self.top_k, min_slots=self.min_slots
            )
        else:
            self.gpu_cache_slots = max(0, min(self.num_experts, int(gpu_cache_slots)))

        self.ema_freq: list[float] = [0.0] * self.num_experts
        self.hot_experts: set[int] = set()
        if initial_hot is not None:
            for eid in initial_hot:
                idx = int(eid)
                if not (0 <= idx < self.num_experts):
                    raise ValueError(f"initial_hot expert id {idx} out of range [0, {self.num_experts})")
                if len(self.hot_experts) < self.gpu_cache_slots:
                    self.hot_experts.add(idx)
        else:
            self.hot_experts.update(range(self.gpu_cache_slots))

        self.hits = 0
        self.misses = 0
        self.promotions = 0
        self.evictions = 0
        self.steps = 0

    @staticmethod
    def recommend_cache_slots(num_experts: int, top_k: int, min_slots: int = 1) -> int:
        """LRC 2x rule: reserve max(2 * top_k, min_slots) resident slots, capped by num_experts."""
        if num_experts <= 0:
            return 0
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        return min(int(num_experts), max(2 * int(top_k), int(min_slots)))

    def is_hot(self, expert_id: int) -> bool:
        return int(expert_id) in self.hot_experts

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / float(total) if total > 0 else 0.0

    def ranked_experts(self) -> list[int]:
        """Return expert IDs sorted descending by EMA hotness."""
        return sorted(range(self.num_experts), key=lambda i: (-self.ema_freq[i], i))

    def promote(self, expert_id: int) -> int | None:
        """Promote expert_id into the hot cache; evicts coldest resident expert if full."""
        eid = int(expert_id)
        if not (0 <= eid < self.num_experts):
            raise ValueError(f"expert_id {eid} out of range [0, {self.num_experts})")
        if self.gpu_cache_slots <= 0 or eid in self.hot_experts:
            return None

        evicted_id: int | None = None
        if len(self.hot_experts) >= self.gpu_cache_slots:
            evicted_id = min(self.hot_experts, key=lambda i: (self.ema_freq[i], -i))
            self.hot_experts.remove(evicted_id)
            self.evictions += 1

        self.hot_experts.add(eid)
        self.promotions += 1
        return evicted_id

    def evict(self, expert_id: int) -> bool:
        """Evict expert_id from the hot cache if present."""
        eid = int(expert_id)
        if eid in self.hot_experts:
            self.hot_experts.remove(eid)
            self.evictions += 1
            return True
        return False

    def rebalance(self) -> tuple[list[int], list[int]]:
        """Promote hotter cold experts and evict colder hot experts under hysteresis."""
        promoted: list[int] = []
        evicted: list[int] = []

        if self.gpu_cache_slots <= 0:
            for eid in sorted(self.hot_experts):
                self.hot_experts.remove(eid)
                self.evictions += 1
                evicted.append(eid)
            return promoted, evicted

        while len(self.hot_experts) < self.gpu_cache_slots:
            cold = [i for i in range(self.num_experts) if i not in self.hot_experts]
            if not cold:
                break
            best_cold = max(cold, key=lambda i: (self.ema_freq[i], -i))
            self.hot_experts.add(best_cold)
            self.promotions += 1
            promoted.append(best_cold)

        while True:
            cold = [i for i in range(self.num_experts) if i not in self.hot_experts]
            if not cold or not self.hot_experts:
                break
            best_cold = max(cold, key=lambda i: (self.ema_freq[i], -i))
            worst_hot = min(self.hot_experts, key=lambda i: (self.ema_freq[i], -i))
            cold_score = self.ema_freq[best_cold]
            hot_score = self.ema_freq[worst_hot]
            if cold_score > 0.0 and cold_score > hot_score * self.promotion_threshold:
                self.hot_experts.remove(worst_hot)
                self.hot_experts.add(best_cold)
                self.evictions += 1
                self.promotions += 1
                evicted.append(worst_hot)
                promoted.append(best_cold)
            else:
                break

        return promoted, evicted

    def record_routing(
        self,
        expert_ids: Sequence[int] | torch.Tensor,
        update_cache: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Record one routing step (batch of selected expert IDs), update EMA, and optionally rebalance."""
        if isinstance(expert_ids, torch.Tensor):
            flat_ids = [int(v) for v in expert_ids.detach().reshape(-1).tolist()]
        else:
            flat_ids = [int(v) for v in expert_ids]

        self.steps += 1
        total = len(flat_ids)
        if total == 0:
            return [], []

        counts = [0] * self.num_experts
        for eid in flat_ids:
            if not (0 <= eid < self.num_experts):
                raise ValueError(f"expert_id {eid} out of range [0, {self.num_experts})")
            if eid in self.hot_experts:
                self.hits += 1
            else:
                self.misses += 1
            counts[eid] += 1

        inv_total = 1.0 / float(total)
        decay = self.ema_decay
        one_minus = 1.0 - decay
        for i in range(self.num_experts):
            self.ema_freq[i] = decay * self.ema_freq[i] + one_minus * (counts[i] * inv_total)

        if update_cache:
            return self.rebalance()
        return [], []

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.promotions = 0
        self.evictions = 0
        self.steps = 0

    def stats(self) -> dict[str, float | int]:
        return {
            "gpu_cache_slots": self.gpu_cache_slots,
            "hot_count": len(self.hot_experts),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate(),
            "promotions": self.promotions,
            "evictions": self.evictions,
            "steps": self.steps,
        }


@dataclass
class DeferredColdResidual:
    """Async handle for KTransformers 1-layer Expert Deferral cold-expert residuals."""

    future: Future[torch.Tensor] | None
    target_device: torch.device
    target_dtype: torch.dtype
    orig_shape: tuple[int, ...]
    cold_expert_ids: tuple[int, ...] = ()
    _cached: torch.Tensor | None = None

    @property
    def is_pending(self) -> bool:
        return self.future is not None

    def resolve(self) -> torch.Tensor | None:
        """Wait for the background CPU cold-expert task and return its residual on target_device."""
        if self._cached is not None:
            return self._cached
        if self.future is None:
            return None
        res_cpu = self.future.result()
        res = res_cpu.to(device=self.target_device, dtype=self.target_dtype).reshape(self.orig_shape)
        self._cached = res
        return res

    def apply_to(self, hidden: torch.Tensor) -> torch.Tensor:
        """Wait for the deferred cold-expert residual and add it to hidden."""
        delta = self.resolve()
        if delta is None:
            return hidden
        return hidden + delta


def _module_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


class HybridMoERouterRunner(nn.Module):
    """KTransformers-style hybrid CPU-GPU MoE executor with optional 1-layer Expert Deferral.

    Hot experts live on target_device (CUDA or CPU); cold experts remain pinned on CPU as
    TrellisLinear modules backed by native Mojo libmate.so kernels. On a decode cache miss,
    only the tiny [n_tok, hidden] activation slice is sent to CPU rather than migrating
    multi-MB expert weights over PCIe.
    """

    def __init__(
        self,
        experts: Sequence[nn.Module],
        top_k: int = 2,
        router: nn.Module | None = None,
        shared_expert: nn.Module | None = None,
        cache_policy: LRCExpertCachePolicy | None = None,
        gpu_cache_slots: int | None = None,
        target_device: str | torch.device | None = None,
        defer_cold_experts: bool = False,
        max_cpu_workers: int = 1,
        auto_rebalance: bool = False,
    ):
        super().__init__()
        if len(experts) == 0:
            raise ValueError("experts must be non-empty")
        if top_k <= 0 or top_k > len(experts):
            raise ValueError(f"top_k must be in [1, {len(experts)}], got {top_k}")
        if max_cpu_workers <= 0:
            raise ValueError(f"max_cpu_workers must be positive, got {max_cpu_workers}")

        self.experts = nn.ModuleList(list(experts))
        self.num_experts = len(self.experts)
        self.top_k = int(top_k)
        self.router = router
        self.shared_expert = shared_expert
        self.defer_cold_experts = bool(defer_cold_experts)
        self.auto_rebalance = bool(auto_rebalance)
        self._max_cpu_workers = int(max_cpu_workers)

        if target_device is None:
            if router is not None:
                self.target_device = _module_device(router)
            else:
                self.target_device = _module_device(self.experts[0])
        else:
            self.target_device = torch.device(target_device)

        if cache_policy is None:
            self.cache_policy = LRCExpertCachePolicy(
                num_experts=self.num_experts,
                top_k=self.top_k,
                gpu_cache_slots=gpu_cache_slots,
            )
        else:
            if cache_policy.num_experts != self.num_experts:
                raise ValueError(
                    f"cache_policy.num_experts ({cache_policy.num_experts}) != len(experts) ({self.num_experts})"
                )
            self.cache_policy = cache_policy

        self.hot_dispatches = 0
        self.cold_cpu_dispatches = 0
        self.weight_migrations = 0

        self._executor: ThreadPoolExecutor | None = None
        self._pending_deferred: DeferredColdResidual | None = None

        # Initial placement: hot experts on target_device, cold experts pinned on CPU.
        for idx, exp in enumerate(self.experts):
            want = self.target_device if self.cache_policy.is_hot(idx) else torch.device("cpu")
            if _module_device(exp) != want:
                exp.to(want)
        if self.router is not None and _module_device(self.router) != self.target_device:
            self.router.to(self.target_device)
        if self.shared_expert is not None and _module_device(self.shared_expert) != self.target_device:
            self.shared_expert.to(self.target_device)

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_cpu_workers,
                thread_name_prefix="mate_moe_cold",
            )
        return self._executor

    def sync_cache_placement(self) -> int:
        """Align expert module devices with cache_policy.hot_experts; returns number of migrations."""
        moved = 0
        for idx, exp in enumerate(self.experts):
            want = self.target_device if self.cache_policy.is_hot(idx) else torch.device("cpu")
            if _module_device(exp) != want:
                exp.to(want)
                moved += 1
        self.weight_migrations += moved
        return moved

    def _exec_cold_cpu_jobs(
        self,
        cold_jobs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
        n_tokens: int,
        hidden_dim: int,
        use_no_grad: bool,
    ) -> torch.Tensor:
        if use_no_grad:
            with torch.no_grad():
                cold_out = torch.zeros((n_tokens, hidden_dim), dtype=torch.float32, device="cpu")
                for exp_id, tok_rows_cpu, x_slice_cpu, w_slice_cpu in cold_jobs:
                    y_cpu = self.experts[exp_id](x_slice_cpu).to(torch.float32) * w_slice_cpu
                    cold_out.index_add_(0, tok_rows_cpu, y_cpu)
                return cold_out

        cold_out = torch.zeros((n_tokens, hidden_dim), dtype=torch.float32, device="cpu")
        for exp_id, tok_rows_cpu, x_slice_cpu, w_slice_cpu in cold_jobs:
            y_cpu = self.experts[exp_id](x_slice_cpu).to(torch.float32) * w_slice_cpu
            cold_out = cold_out.index_add(0, tok_rows_cpu, y_cpu)
        return cold_out

    def forward(
        self,
        x: torch.Tensor,
        top_idx: torch.Tensor | None = None,
        top_weights: torch.Tensor | None = None,
        *,
        return_deferred: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, DeferredColdResidual]:
        orig_shape = tuple(x.shape)
        orig_dtype = x.dtype
        out_device = x.device
        hidden_dim = x.shape[-1]
        x2d = x.reshape(-1, hidden_dim)
        n_tokens = x2d.shape[0]

        if top_idx is None or top_weights is None:
            if self.router is None:
                raise ValueError("router must be provided when top_idx/top_weights are omitted")
            logits = self.router(x2d)
            top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
            top_weights = torch.softmax(top_vals, dim=-1, dtype=torch.float32).to(orig_dtype)
        else:
            k = top_idx.shape[-1]
            top_idx = top_idx.reshape(n_tokens, k)
            top_weights = top_weights.reshape(n_tokens, k).to(device=out_device, dtype=orig_dtype)

        top_idx_cpu = top_idx.detach().to(device="cpu")
        unique_eids = sorted({int(v) for v in top_idx_cpu.reshape(-1).tolist()})

        out = torch.zeros((n_tokens, hidden_dim), dtype=orig_dtype, device=out_device)
        cold_jobs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        cold_ids: list[int] = []

        use_no_grad_cold = self.defer_cold_experts or not (torch.is_grad_enabled() and x.requires_grad)

        for exp_id in unique_eids:
            tok_rows_cpu, slot_cols_cpu = torch.where(top_idx_cpu == exp_id)
            if tok_rows_cpu.numel() == 0:
                continue
            tok_rows_dev = tok_rows_cpu.to(device=out_device)
            slot_cols_dev = slot_cols_cpu.to(device=out_device)
            x_slice = x2d.index_select(0, tok_rows_dev)
            w_slice = top_weights[tok_rows_dev, slot_cols_dev].unsqueeze(-1)

            if self.cache_policy.is_hot(exp_id):
                y_slice = self.experts[exp_id](x_slice) * w_slice
                out = out.index_add(0, tok_rows_dev, y_slice.to(orig_dtype))
                self.hot_dispatches += 1
            else:
                if use_no_grad_cold:
                    x_cpu = x_slice.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    w_cpu = w_slice.detach().to(device="cpu", dtype=torch.float32).contiguous()
                else:
                    x_cpu = x_slice.to(device="cpu", dtype=torch.float32).contiguous()
                    w_cpu = w_slice.to(device="cpu", dtype=torch.float32).contiguous()
                cold_jobs.append((exp_id, tok_rows_cpu.contiguous(), x_cpu, w_cpu))
                cold_ids.append(exp_id)
                self.cold_cpu_dispatches += 1

        if self.shared_expert is not None:
            out = out + self.shared_expert(x2d).to(orig_dtype)

        # Update EMA and hit/miss counters; defer device placement moves if async cold work is running.
        self.cache_policy.record_routing(top_idx_cpu, update_cache=False)

        if not cold_jobs:
            if self.auto_rebalance:
                self.cache_policy.rebalance()
                self.sync_cache_placement()
            handle = DeferredColdResidual(
                future=None,
                target_device=out_device,
                target_dtype=orig_dtype,
                orig_shape=orig_shape,
                cold_expert_ids=(),
            )
            self._pending_deferred = None
            res = out.reshape(orig_shape)
            return (res, handle) if return_deferred else res

        if self.defer_cold_experts:
            fut = self._get_executor().submit(
                self._exec_cold_cpu_jobs, cold_jobs, n_tokens, hidden_dim, True
            )
            handle = DeferredColdResidual(
                future=fut,
                target_device=out_device,
                target_dtype=orig_dtype,
                orig_shape=orig_shape,
                cold_expert_ids=tuple(cold_ids),
            )
            self._pending_deferred = handle
            res = out.reshape(orig_shape)
            return (res, handle) if return_deferred else res

        cold_out_cpu = self._exec_cold_cpu_jobs(cold_jobs, n_tokens, hidden_dim, use_no_grad_cold)
        out = out + cold_out_cpu.to(device=out_device, dtype=orig_dtype)
        if self.auto_rebalance:
            self.cache_policy.rebalance()
            self.sync_cache_placement()

        handle = DeferredColdResidual(
            future=None,
            target_device=out_device,
            target_dtype=orig_dtype,
            orig_shape=orig_shape,
            cold_expert_ids=tuple(cold_ids),
        )
        self._pending_deferred = None
        res = out.reshape(orig_shape)
        return (res, handle) if return_deferred else res

    def collect_deferred(self) -> torch.Tensor | None:
        """Await and return the pending deferred cold-expert residual, if any."""
        pending = self._pending_deferred
        self._pending_deferred = None
        if pending is None:
            return None
        delta = pending.resolve()
        if self.auto_rebalance:
            self.cache_policy.rebalance()
            self.sync_cache_placement()
        return delta

    def apply_deferred(self, hidden: torch.Tensor) -> torch.Tensor:
        """Await pending deferred cold-expert residual and add it to hidden at the layer boundary."""
        delta = self.collect_deferred()
        if delta is None:
            return hidden
        return hidden + delta

    def close(self) -> None:
        if self._pending_deferred is not None:
            self.collect_deferred()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


@dataclass(slots=True)
class MoEExpertStat:
    """Per-expert routing frequency and sensitivity descriptor for GEMQ / EAQuant allocation."""

    name: str
    activation_freq: float
    sensitivity_score: float
    num_params: int = 1
    role: str = "routed_expert"
    layer_idx: int | None = None
    expert_idx: int | None = None


def _resolve_moe_stat_role(name: str, role: str | None) -> str:
    if role is not None:
        r = str(role).lower().strip()
        if r in ("router", "gate", "router_gate"):
            return "router"
        if r in ("shared_expert", "shared", "shared_mlp"):
            return "shared_expert"
        if r in ("routed_expert", "routed", "expert"):
            return "routed_expert"

    low = name.lower()
    if "router" in low or low == "gate" or low.endswith(".gate") or "moe.gate" in low:
        return "router"
    if "shared_expert" in low or "shared_mlp" in low or "shared" in low:
        return "shared_expert"
    return "routed_expert"


def _normalize_expert_stats(
    expert_stats: Sequence[MoEExpertStat | Mapping[str, Any]] | Mapping[Any, MoEExpertStat | Mapping[str, Any]],
) -> list[tuple[Any, MoEExpertStat]]:
    items: list[tuple[Any, MoEExpertStat]] = []

    if isinstance(expert_stats, Mapping):
        raw_iter = list(expert_stats.items())
    else:
        raw_iter = [(None, entry) for entry in expert_stats]

    for idx, (map_key, entry) in enumerate(raw_iter):
        if isinstance(entry, MoEExpertStat):
            key = entry.name if map_key is None else map_key
            role = _resolve_moe_stat_role(entry.name, entry.role)
            stat = MoEExpertStat(
                name=entry.name,
                activation_freq=float(entry.activation_freq),
                sensitivity_score=float(entry.sensitivity_score),
                num_params=int(entry.num_params),
                role=role,
                layer_idx=entry.layer_idx,
                expert_idx=entry.expert_idx,
            )
        elif isinstance(entry, Mapping):
            name = str(entry.get("name", map_key if map_key is not None else f"expert_{idx}"))
            key = (
                map_key
                if map_key is not None
                else entry.get("name", entry.get("id", entry.get("expert_id", idx)))
            )
            role = _resolve_moe_stat_role(name, entry.get("role"))
            stat = MoEExpertStat(
                name=name,
                activation_freq=float(entry.get("activation_freq", 0.0)),
                sensitivity_score=float(entry.get("sensitivity_score", 0.0)),
                num_params=int(entry.get("num_params", 1)),
                role=role,
                layer_idx=entry.get("layer_idx"),
                expert_idx=entry.get("expert_idx"),
            )
        else:
            raise TypeError(f"unsupported expert_stats entry type: {type(entry)}")

        if stat.num_params <= 0:
            raise ValueError(f"num_params must be positive for {key!r}, got {stat.num_params}")
        items.append((key, stat))
    return items


def allocate_moe_expert_bits(
    expert_stats: Sequence[MoEExpertStat | Mapping[str, Any]] | Mapping[Any, MoEExpertStat | Mapping[str, Any]],
    target_bpw: float,
    min_bits: int = 2,
    max_bits: int = 4,
    *,
    candidate_bits: tuple[int, ...] | None = None,
    shared_expert_bits: int = 8,
    router_bits: int = 16,
    overhead_bpw: float = 0.0,
) -> dict[Any, int]:
    """GEMQ / EAQuant global per-expert mixed-precision bitwidth allocation.

    Allocates bitwidths in [min_bits, max_bits] (default {2, 3, 4}) across routed experts
    proportionally to activation_freq * sensitivity_score under rate-distortion scaling
    D(b) = importance * 2^(-2*b), using exact multiple-choice knapsack / marginal-gain
    optimization while preserving shared experts and router gates at high precision.
    """
    if min_bits > max_bits:
        raise ValueError(f"min_bits ({min_bits}) cannot exceed max_bits ({max_bits})")
    raw_levels = tuple(range(int(min_bits), int(max_bits) + 1)) if candidate_bits is None else candidate_bits
    levels = sorted({int(b) for b in raw_levels if int(min_bits) <= int(b) <= int(max_bits)})
    if not levels:
        raise ValueError(f"no candidate bitwidths in [{min_bits}, {max_bits}]")

    parsed = _normalize_expert_stats(expert_stats)
    result: dict[Any, int] = {}
    routed: list[tuple[Any, MoEExpertStat]] = []

    for key, stat in parsed:
        if stat.role == "router":
            result[key] = int(router_bits)
        elif stat.role == "shared_expert":
            result[key] = int(shared_expert_bits)
        else:
            routed.append((key, stat))

    if not routed:
        return result

    n_routed = len(routed)
    min_b = levels[0]
    max_b = levels[-1]
    effective_target = float(target_bpw) - float(overhead_bpw)

    if effective_target <= float(min_b) or len(levels) == 1:
        for key, _ in routed:
            result[key] = min_b
        return result

    if effective_target >= float(max_b):
        for key, _ in routed:
            result[key] = max_b
        return result

    param_counts = [stat.num_params for _, stat in routed]
    total_params = sum(param_counts)
    raw_importances = [
        max(0.0, stat.activation_freq) * max(0.0, stat.sensitivity_score)
        for _, stat in routed
    ]
    max_imp = max(raw_importances) if raw_importances else 0.0
    imp_floor = max(max_imp * 1e-12, 1e-15)
    importances = [imp + imp_floor for imp in raw_importances]

    g = math.gcd(*param_counts)
    unit_costs = [p // g for p in param_counts]
    max_extra_units = sum(unit_costs) * (max_b - min_b)
    extra_budget_units = int(round((effective_target - float(min_b)) * float(total_params) / float(g)))
    extra_budget_units = max(0, min(max_extra_units, extra_budget_units))

    contiguous_unit_steps = all(levels[j + 1] - levels[j] == 1 for j in range(len(levels) - 1))
    uniform_sizes = all(u == 1 for u in unit_costs)

    if uniform_sizes and contiguous_unit_steps:
        # Convex rate-distortion on uniform expert sizes: greedy marginal-gain is globally exact.
        level_idx = [0] * n_routed
        heap: list[tuple[float, float, float, int, int]] = []

        def _push_uniform(i: int, cur_l: int) -> None:
            nxt_l = cur_l + 1
            if nxt_l >= len(levels):
                return
            b_cur = levels[cur_l]
            b_nxt = levels[nxt_l]
            gain = importances[i] * ((2.0 ** (-2 * b_cur)) - (2.0 ** (-2 * b_nxt)))
            stat = routed[i][1]
            heapq.heappush(heap, (-gain, -stat.activation_freq, -stat.sensitivity_score, i, nxt_l))

        for i in range(n_routed):
            _push_uniform(i, 0)

        used_units = 0
        while heap and used_units < extra_budget_units:
            _, _, _, i, nxt_l = heapq.heappop(heap)
            if nxt_l != level_idx[i] + 1:
                continue
            level_idx[i] = nxt_l
            used_units += 1
            _push_uniform(i, nxt_l)

        for i, (key, _) in enumerate(routed):
            result[key] = levels[level_idx[i]]
        return result

    if n_routed * (extra_budget_units + 1) <= 500_000:
        # Exact multiple-choice knapsack DP for heterogeneous expert sizes or gapped bit levels.
        neg_inf = -1e300
        dp = [neg_inf] * (extra_budget_units + 1)
        dp[0] = 0.0
        backptr: list[list[int]] = []

        for i in range(n_routed):
            u_cost = unit_costs[i]
            imp = importances[i]
            base_d = 2.0 ** (-2 * min_b)
            options = [
                (
                    (b - min_b) * u_cost,
                    imp * (base_d - (2.0 ** (-2 * b))) + 1e-18 * float(b - min_b),
                    l_idx,
                )
                for l_idx, b in enumerate(levels)
            ]

            new_dp = [neg_inf] * (extra_budget_units + 1)
            choice_row = [0] * (extra_budget_units + 1)
            for c in range(extra_budget_units + 1):
                best_val = neg_inf
                best_l = 0
                for opt_cost, opt_val, l_idx in options:
                    if opt_cost <= c and dp[c - opt_cost] > neg_inf * 0.5:
                        cand = dp[c - opt_cost] + opt_val
                        if cand > best_val:
                            best_val = cand
                            best_l = l_idx
                new_dp[c] = best_val
                choice_row[c] = best_l
            dp = new_dp
            backptr.append(choice_row)

        best_c = max(range(extra_budget_units + 1), key=lambda c: dp[c])
        chosen_levels = [0] * n_routed
        rem_c = best_c
        for i in range(n_routed - 1, -1, -1):
            l_idx = backptr[i][rem_c]
            chosen_levels[i] = l_idx
            rem_c -= (levels[l_idx] - min_b) * unit_costs[i]

        for i, (key, _) in enumerate(routed):
            result[key] = levels[chosen_levels[i]]
        return result

    # Large heterogeneous pool fallback: greedy marginal distortion reduction per parameter-bit.
    target_param_bits = effective_target * float(total_params)
    cur_param_bits = float(min_b * total_params)
    level_idx = [0] * n_routed
    heap_g: list[tuple[float, float, float, int, int]] = []

    def _push_hetero(i: int, cur_l: int) -> None:
        nxt_l = cur_l + 1
        if nxt_l >= len(levels):
            return
        b_cur = levels[cur_l]
        b_nxt = levels[nxt_l]
        d_bits = float((b_nxt - b_cur) * param_counts[i])
        d_dist = importances[i] * ((2.0 ** (-2 * b_cur)) - (2.0 ** (-2 * b_nxt)))
        gain = d_dist / d_bits
        stat = routed[i][1]
        heapq.heappush(heap_g, (-gain, -stat.activation_freq, -stat.sensitivity_score, i, nxt_l))

    for i in range(n_routed):
        _push_hetero(i, 0)

    while heap_g and cur_param_bits < target_param_bits:
        _, _, _, i, nxt_l = heapq.heappop(heap_g)
        cur_l = level_idx[i]
        if nxt_l != cur_l + 1:
            continue
        delta_pb = float((levels[nxt_l] - levels[cur_l]) * param_counts[i])
        cand_pb = cur_param_bits + delta_pb
        if cand_pb > target_param_bits and (cand_pb - target_param_bits) > (target_param_bits - cur_param_bits):
            continue
        level_idx[i] = nxt_l
        cur_param_bits = cand_pb
        _push_hetero(i, nxt_l)

    for i, (key, _) in enumerate(routed):
        result[key] = levels[level_idx[i]]
    return result

