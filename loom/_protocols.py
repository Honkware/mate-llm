"""Zero-cost runtime-checkable typing protocols for loom module boundaries.

Layer DP2: imports only standard-library typing primitives at runtime so lower
and middle layers (MoE, KV caches, decode runners, speculators) can share
contracts without introducing circular or upper-triangular dependencies.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from torch import Tensor


@runtime_checkable
class PagePoolProtocol(Protocol):
    """Unified elastic VRAM page pool shared by paged KV caches and MoE slabs."""

    def alloc_pages(self, n: int, owner: str, priority: float) -> list[int]:
        ...

    def free_pages(self, page_ids: Sequence[int]) -> None:
        ...

    def evict_donatable_pages(self, n: int, requester: str) -> list[int]:
        ...

    def stats(self) -> dict[str, int]:
        ...


@runtime_checkable
class KVCacheProtocol(Protocol):
    """Contract implemented by static, paged, and residual-compressed KV caches."""

    max_seq_len: int
    supports_cuda_graph: bool
    supports_paged: bool

    def reset(self) -> None:
        ...

    def crop(self, new_len: int) -> None:
        ...

    def write_and_attend_prefill(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def decode_step_graph(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def memory_stats(self) -> dict[str, Any]:
        ...


@runtime_checkable
class EngineStepBackend(Protocol):
    """Unified decode/verify step backend shared by GPU and CPU runners."""

    def reset(self) -> None:
        ...

    def crop(self, seq_len: int) -> None:
        ...

    def prefill(self, input_ids: Tensor) -> Tensor:
        ...

    def decode_one(self, token_ids: Tensor, pos: int) -> Tensor:
        ...

    def verify_tokens(
        self,
        token_ids: Tensor,
        start_pos: int,
        ancestor_mask: Tensor | None = None,
    ) -> Tensor:
        ...

    def memory_stats(self) -> dict[str, Any]:
        ...


@runtime_checkable
class SpeculatorProtocol(Protocol):
    """Draft-proposal and verification-feedback contract for speculative decoders."""

    def reset(self) -> None:
        ...

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: Tensor | None = None,
    ) -> None:
        ...

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], Any]:
        ...

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        ...


@runtime_checkable
class GroupedMoEProtocol(Protocol):
    """CUDA-Graph-safe grouped MoE execution and elastic page-pool contract."""

    def forward_graph(
        self,
        x_rot_i8: Tensor,
        x_scales: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
    ) -> Tensor:
        ...

    def set_page_pool(self, pool: PagePoolProtocol) -> None:
        ...

    def compute_freetoken_q_star(
        self,
        pcie_gbps: float,
        cpu_hrq_gbps: float,
        gpu_gbps: float,
    ) -> float:
        ...


__all__ = [
    "EngineStepBackend",
    "GroupedMoEProtocol",
    "KVCacheProtocol",
    "PagePoolProtocol",
    "SpeculatorProtocol",
]
