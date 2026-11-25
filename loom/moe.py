"""Role-based MoE mixed precision, LRC caching, hybrid CPU-GPU cold experts, and GEMQ bit allocation."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import tempfile
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fused import fused_swiglu
from .linear import TrellisLinear, TrellisQLoRALinear
from .quantize import QuantizedMatrix, load_checkpoint, save_checkpoint


@dataclass(slots=True)
class RoleQuantPolicy:
    """Bitwidth policy by architectural role (RotaryQuant / CPTC-TQIR defaults)."""

    dense_bits: int = 3
    routed_expert_bits: int = 2
    shared_expert_bits: int = 8  # per-channel INT8 for high-kurtosis shared experts
    trellis_depth: int = 12
    beam_width: int = 0
    compute_mode: str = "fp32"


def classify_module_role(name: str) -> str:
    low = name.lower()
    if "lm_head" in low or "embed" in low:
        return "head"
    if "shared_expert" in low or "shared_mlp" in low:
        return "shared_expert"
    if "experts." in low or "block_sparse_moe.experts" in low or "routed" in low:
        return "routed_expert"
    return "dense"


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8 linear layer for high-kurtosis shared experts."""

    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.role = "shared_expert"
        self.register_buffer("qweight", qweight.to(torch.int8).contiguous())
        self.register_buffer("scales", scales.to(torch.float32).contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8Linear:
        w = linear.weight.detach().to(torch.float32)
        amax = w.abs().amax(dim=1).clamp(min=1e-8)
        scales = amax / 127.0
        qw = torch.clamp(torch.round(w / scales.unsqueeze(1)), -127, 127).to(torch.int8)
        return cls(qw, scales, bias=linear.bias)

    def weight_bytes(self) -> int:
        return self.qweight.numel() + self.scales.numel() * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scales.to(x.dtype).unsqueeze(1)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class QuantizedExpertFFN(nn.Module):
    """SwiGLU expert MLP using either 2-bit CPTC-TQIR (routed) or 8-bit INT8 (shared)."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="loom_experts_")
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


class TrellisMoEBlock(nn.Module):
    """Sparse MoE FFN with 2-bit CPTC-TQIR routed experts, 8-bit shared expert, and LRU paging."""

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
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.expert_dim = expert_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.policy = policy or RoleQuantPolicy()
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)

        gen = torch.Generator().manual_seed(seed)
        routed_list: list[QuantizedExpertFFN] = []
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
                        seed=seed + idx * 3 + 1,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        u_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx * 3 + 2,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        d_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx * 3 + 3,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                )
            )

        self.pager = LRUExpertPager(routed_list, resident_budget=resident_budget)
        # Register resident experts as submodules when not paging so LoRA / state_dict work cleanly.
        self.routed_experts = nn.ModuleList(routed_list) if self.pager.bypassed else None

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

    def attach_lora(self, r: int = 4, alpha: float = 8.0) -> None:
        if self.routed_experts is None:
            raise RuntimeError("LoRA attachment requires resident experts (disable disk paging)")
        for exp in self.routed_experts:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(exp, attr)
                if isinstance(sub, TrellisLinear):
                    setattr(exp, attr, TrellisQLoRALinear(sub, r=r, alpha=alpha))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        logits = self.router(x2d)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = torch.softmax(top_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        out = torch.zeros_like(x2d)
        for k_slot in range(self.top_k):
            idxs = top_idx[:, k_slot]
            weights = probs[:, k_slot].unsqueeze(-1)
            for exp_id in idxs.unique().tolist():
                mask = idxs == exp_id
                exp = self.routed_experts[exp_id] if self.routed_experts is not None else self.pager.get(exp_id)
                out[mask] = out[mask] + exp(x2d[mask]) * weights[mask]

        if self.shared_expert is not None:
            out = out + self.shared_expert(x2d)
        return out.reshape(orig_shape)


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
    TrellisLinear modules backed by native Mojo libloom.so kernels. On a decode cache miss,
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
                thread_name_prefix="loom_moe_cold",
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

