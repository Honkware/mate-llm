"""Sparse QSA R4KV and CSA2/IndexPool FP4 MLA KV caches with VRAM and pinned Host-RAM tiers."""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from . import cuda_ext
from .cuda_ext import _ops_sparse_kv as _sparse_ops
from .cuda_ext._ops_sparse_kv import (
    CSA2_FULL,
    CSA2_REINDEX,
    CSA2_REUSE,
    _select_topk_with_forced_ref,
    has_sparse_kv_ops,
    mla_fp4_decode,
    mla_fp4_pack,
    mla_fp4_unpack_ref,
    mla_indexpool_select,
    mla_sparse_decode,
    qsa_hytopk_select,
    r4kv_sparse_block_decode,
)
from .static_kv import (
    _R4KV_RATES,
    _r4_dequantize_unpack_torch,
    _r4_padded_dim,
    _r4_quantize_pack_torch,
)

_VALID_TIERS = frozenset({"vram", "pinned_ram"})


def score_vase_eviction(
    attn_scores: torch.Tensor,
    v_states: torch.Tensor,
    value_norm_weight: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute VaSE Value-Norm protected KV eviction importance scores.

    Modulates per-token (or per-block) attention importance scores by each entry's
    relative Value L2 norm so high-norm Value tokens are protected from eviction,
    preventing chain-of-thought repetition loops under aggressive KV compression.

    Args:
        attn_scores: Attention importance tensor with sequence/block axis last
            (e.g. ``[B, H, S]``, ``[B, H, Q, S]``, ``[B, S]``, or ``[S]``).
        v_states: Value states tensor with head_dim last and matching sequence/block
            axis at ``-2`` (e.g. ``[B, H_kv, S, D]``, ``[B, S, D]``, or ``[S, D]``).
        value_norm_weight: Non-negative weight controlling Value L2 norm protection.
            ``0.0`` returns ``attn_scores`` unchanged in FP32.
        eps: Numerical floor for scale normalization.

    Returns:
        FP32 tensor with the same shape as ``attn_scores``.
    """
    w = float(value_norm_weight)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f"value_norm_weight must be finite and >= 0.0, got {value_norm_weight}")
    attn_f = attn_scores.to(torch.float32)
    if w == 0.0:
        return attn_f
    if v_states.ndim < 2:
        raise ValueError(
            f"v_states must have at least 2 dimensions [..., S, D], got shape {tuple(v_states.shape)}"
        )

    v_norm = torch.linalg.vector_norm(
        v_states.to(device=attn_f.device, dtype=torch.float32), ord=2, dim=-1
    )
    if v_norm.shape[-1] != attn_f.shape[-1]:
        raise ValueError(
            f"v_states sequence dim ({v_norm.shape[-1]}) does not match attn_scores last dim "
            f"({attn_f.shape[-1]})"
        )

    if v_norm.shape != attn_f.shape:
        if attn_f.ndim == 4 and v_norm.ndim == 3:
            h_q = int(attn_f.shape[1])
            h_kv = int(v_norm.shape[1])
            if h_q != h_kv:
                if h_kv == 1:
                    v_norm = v_norm.expand(v_norm.shape[0], h_q, v_norm.shape[2])
                elif h_q % h_kv == 0:
                    v_norm = v_norm.repeat_interleave(h_q // h_kv, dim=1)
                else:
                    v_norm = v_norm.mean(dim=1, keepdim=True).expand(
                        v_norm.shape[0], h_q, v_norm.shape[2]
                    )
            v_norm = v_norm.unsqueeze(2)
        elif attn_f.ndim == 3 and v_norm.ndim == 3:
            h_q = int(attn_f.shape[1])
            h_kv = int(v_norm.shape[1])
            if h_q != h_kv:
                if h_kv == 1:
                    v_norm = v_norm.expand(v_norm.shape[0], h_q, v_norm.shape[2])
                elif h_q % h_kv == 0:
                    v_norm = v_norm.repeat_interleave(h_q // h_kv, dim=1)
                else:
                    v_norm = v_norm.mean(dim=1, keepdim=True)
        elif attn_f.ndim == 3 and v_norm.ndim == 2:
            v_norm = v_norm.unsqueeze(1)
        elif attn_f.ndim == 2 and v_norm.ndim == 3:
            v_norm = v_norm.mean(dim=1)
        elif attn_f.ndim == 1 and v_norm.ndim >= 2:
            v_norm = v_norm.reshape(-1, v_norm.shape[-1]).mean(dim=0)
        elif attn_f.ndim == 2 and v_norm.ndim == 1:
            v_norm = v_norm.unsqueeze(0)
        elif attn_f.ndim == 4 and v_norm.ndim == 2:
            v_norm = v_norm.unsqueeze(1).unsqueeze(2)

    eps_f = float(eps)
    v_norm_mean = v_norm.mean(dim=-1, keepdim=True).clamp(min=eps_f)
    v_norm_rel = v_norm / v_norm_mean

    finite = torch.isfinite(attn_f)
    finite_cnt = finite.to(torch.float32).sum(dim=-1, keepdim=True).clamp(min=1.0)
    attn_abs_sum = torch.where(finite, attn_f.abs(), torch.zeros_like(attn_f)).sum(
        dim=-1, keepdim=True
    )
    attn_scale = (attn_abs_sum / finite_cnt).clamp(min=eps_f)

    modulated = attn_f + w * attn_scale * v_norm_rel
    return torch.where(finite, modulated, attn_f)


def _alloc_pool_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    kv_tier: str,
) -> torch.Tensor:
    if kv_tier == "pinned_ram":
        use_pin = torch.cuda.is_available()
        return torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=use_pin)
    return torch.zeros(shape, dtype=dtype, device=device)


def _alloc_pinned_host(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    use_pin = torch.cuda.is_available()
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pin)


def _compute_csa2_reuse_sources(
    num_layers: int,
    layer_csa2_modes: list[int],
    layer_reuse_source: Sequence[int] | None,
) -> list[int]:
    if layer_reuse_source is not None:
        if len(layer_reuse_source) != num_layers:
            raise ValueError(
                f"layer_reuse_source length {len(layer_reuse_source)} != num_layers {num_layers}"
            )
        return [int(x) for x in layer_reuse_source]
    sources: list[int] = []
    last_reindex = 0
    for idx, mode in enumerate(layer_csa2_modes):
        if mode == CSA2_REINDEX:
            last_reindex = idx
            sources.append(idx)
        elif mode == CSA2_REUSE:
            sources.append(last_reindex)
        else:
            sources.append(idx)
    return sources


class SparseR4KVCache:
    """Block-sparse R4KV (4b/2b) cache with QSA HyTopK 4Q/1K indexer and VRAM/pinned_ram tiers.

    In ``kv_tier="vram"``, all physical R4KV pages reside on ``device``.
    In ``kv_tier="pinned_ram"``, full 1M-context R4KV page pools reside in pinned host RAM
    while compact block summary keys stay on ``device``; each decode/verify step
    asynchronously stages ONLY the top-K_blk selected blocks (~1.28 MB/step) into a small
    GPU staging slab over a dedicated CUDA DMA stream.
    """

    supports_paged: bool = True

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rate: str = "r4v4",
        page_size: int = 4,
        top_k_blocks: int = 512,
        n_sink_blocks: int = 4,
        n_local_blocks: int = 32,
        h_idx_k: int = 1,
        d_idx: int = 64,
        num_blocks: int | None = None,
        max_batch_size: int = 1,
        max_staging_blocks: int | None = None,
        kv_tier: str = "vram",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        summary_dtype: torch.dtype = torch.float16,
        layer_csa2_modes: Sequence[int] | None = None,
        layer_reuse_source: Sequence[int] | None = None,
        max_spec_tokens: int = 16,
        vase_value_norm_weight: float = 0.0,
        enable_slack_kv: bool = False,
    ) -> None:
        if rate not in _R4KV_RATES:
            raise ValueError(f"unknown r4kv rate {rate!r}; choose from {sorted(_R4KV_RATES)}")
        if kv_tier not in _VALID_TIERS:
            raise ValueError(f"kv_tier must be one of {sorted(_VALID_TIERS)}, got {kv_tier!r}")
        if num_layers < 1 or n_kv_heads < 1 or head_dim < 1 or max_seq_len < 1:
            raise ValueError("invalid SparseR4KVCache geometry")
        if page_size < 1 or top_k_blocks < 1:
            raise ValueError(f"page_size={page_size} and top_k_blocks={top_k_blocks} must be >= 1")
        vase_w = float(vase_value_norm_weight)
        if not math.isfinite(vase_w) or vase_w < 0.0:
            raise ValueError(
                f"vase_value_norm_weight must be finite and >= 0.0, got {vase_value_norm_weight}"
            )
        self.vase_value_norm_weight = vase_w

        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.rate = rate
        self.k_bits, self.v_bits = _R4KV_RATES[rate]
        self.page_size = int(page_size)
        self.top_k_blocks = int(top_k_blocks)
        self.n_sink_blocks = int(n_sink_blocks)
        self.n_local_blocks = int(n_local_blocks)
        self.h_idx_k = int(h_idx_k)
        self.d_idx = int(d_idx)
        self.max_batch_size = int(max_batch_size)
        self.kv_tier = kv_tier
        self.device = torch.device(device)
        self.dtype = dtype
        self.summary_dtype = summary_dtype

        self.padded_dim = _r4_padded_dim(self.head_dim)
        self.n_groups = self.padded_dim // 32
        self.k_bpt = (self.padded_dim * self.k_bits) // 8
        self.v_bpt = (self.padded_dim * self.v_bits) // 8
        self.max_blocks_per_seq = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.num_blocks = (
            int(num_blocks)
            if num_blocks is not None
            else self.max_batch_size * self.max_blocks_per_seq
        )
        self.seq_len = 0

        if layer_csa2_modes is None:
            self.layer_csa2_modes = [CSA2_REINDEX] * self.num_layers
        else:
            if len(layer_csa2_modes) != self.num_layers:
                raise ValueError("layer_csa2_modes length mismatch")
            self.layer_csa2_modes = [int(m) for m in layer_csa2_modes]
        self.layer_reuse_source = _compute_csa2_reuse_sources(
            self.num_layers, self.layer_csa2_modes, layer_reuse_source
        )

        # Physical R4KV page pools (VRAM or pinned Host-RAM)
        self.k_pool_packed: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.k_bpt),
                torch.uint8,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]
        self.k_pool_scales: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.n_groups),
                torch.float16,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]
        self.v_pool_packed: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.v_bpt),
                torch.uint8,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]
        self.v_pool_scales: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.n_kv_heads, self.page_size, self.n_groups),
                torch.float16,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]

        # Compact block summaries always stay on compute device for zero-host-sync GPU indexing.
        self.k_blk_summary: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq, self.h_idx_k, self.d_idx),
                dtype=self.summary_dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self._blk_tok_counts: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq),
                dtype=torch.int32,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_blk_norm: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq),
                dtype=torch.float32,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        # Paging metadata on compute device
        self.block_table = torch.full(
            (self.max_batch_size, self.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.seq_lens = torch.zeros(
            (self.max_batch_size,), dtype=torch.int32, device=self.device
        )
        self._host_seq_lens: list[int] = [0] * self.max_batch_size
        self._seq_blocks: list[list[int]] = [[] for _ in range(self.max_batch_size)]
        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))

        # Cached selected block indices per layer for cross-layer sharing / CSA2
        self.cached_block_indices: list[torch.Tensor | None] = [None] * self.num_layers
        self._m1_cached_block_indices: list[torch.Tensor] = [
            torch.full((1, 1, self.top_k_blocks), -1, dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._head_page_offsets = (
            torch.arange(self.n_kv_heads, dtype=torch.long, device=self.device) * self.page_size
        )
        self._full_blocks_arange = (
            torch.arange(self.max_blocks_per_seq, dtype=torch.int32, device=self.device).view(1, 1, -1)
        )

        # Staging slab + async CUDA DMA stream for kv_tier="pinned_ram"
        self.max_staging_blocks = int(
            max_staging_blocks
            if max_staging_blocks is not None
            else max(self.top_k_blocks, self.max_batch_size * self.top_k_blocks)
        )
        self._dma_stream: Any = None
        self._stage_k_packed: torch.Tensor | None = None
        self._stage_k_scales: torch.Tensor | None = None
        self._stage_v_packed: torch.Tensor | None = None
        self._stage_v_scales: torch.Tensor | None = None
        self._host_stage_k_packed: torch.Tensor | None = None
        self._host_stage_k_scales: torch.Tensor | None = None
        self._host_stage_v_packed: torch.Tensor | None = None
        self._host_stage_v_scales: torch.Tensor | None = None
        if self.kv_tier == "pinned_ram":
            self._init_staging_slab(self.max_staging_blocks)
            if self.device.type == "cuda":
                self._dma_stream = torch.cuda.Stream(device=self.device)

        self.supports_cuda_graph: bool = bool(
            self.device.type == "cuda" and self.kv_tier == "vram" and has_sparse_kv_ops()
        )
        self.last_staged_block_count: int = 0
        self.last_staged_bytes: int = 0
        # Exact per-slot indexer keys and host validity bitmask for recent tail blocks so
        # speculative crop/overwrite recomputes partial-page summaries with zero GPU->CPU sync.
        self._tail_k_idx: dict[tuple[int, int, int], tuple[torch.Tensor, int]] = {}

        # Rank 3B: GPU-local uncommitted speculative tail slab (zero pinned-RAM churn on reject)
        # plus bounded VRAM-resident mirror of sink+local pages when kv_tier="pinned_ram".
        self.max_spec_tokens: int = max(1, int(max_spec_tokens))
        self._tail_k: list[torch.Tensor | None] = [None] * self.num_layers
        self._tail_v: list[torch.Tensor | None] = [None] * self.num_layers
        self._tail_k_idx_slab: list[torch.Tensor | None] = [None] * self.num_layers
        self._tail_layer_len: list[list[int]] = [
            [0] * self.max_batch_size for _ in range(self.num_layers)
        ]
        self._tail_base_pos: list[int] = [-1] * self.max_batch_size
        self._vram_mirror_max_local: int = max(self.n_local_blocks, 32)
        self._vram_mirror: list[
            dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = [{} for _ in range(self.num_layers)]
        self.enable_slack_kv: bool = bool(enable_slack_kv)
        self.gaterq_sign_index: GateRQKeySignIndex | None = (
            GateRQKeySignIndex(
                num_layers=self.num_layers,
                max_blocks_per_seq=self.max_blocks_per_seq,
                h_idx_k=self.h_idx_k,
                d_idx=self.d_idx,
                max_batch_size=self.max_batch_size,
                device=self.device,
            )
            if self.enable_slack_kv
            else None
        )
        self.draft_tight_topk_calls: int = 0
        self.draft_pinned_ram_transfers: int = 0

    def _init_staging_slab(self, cap_blocks: int) -> None:
        self.max_staging_blocks = int(cap_blocks)
        self._stage_k_packed = torch.zeros(
            (cap_blocks, self.n_kv_heads, self.page_size, self.k_bpt),
            dtype=torch.uint8,
            device=self.device,
        )
        self._stage_k_scales = torch.zeros(
            (cap_blocks, self.n_kv_heads, self.page_size, self.n_groups),
            dtype=torch.float16,
            device=self.device,
        )
        self._stage_v_packed = torch.zeros(
            (cap_blocks, self.n_kv_heads, self.page_size, self.v_bpt),
            dtype=torch.uint8,
            device=self.device,
        )
        self._stage_v_scales = torch.zeros(
            (cap_blocks, self.n_kv_heads, self.page_size, self.n_groups),
            dtype=torch.float16,
            device=self.device,
        )
        self._host_stage_k_packed = _alloc_pinned_host(
            (cap_blocks, self.n_kv_heads, self.page_size, self.k_bpt), torch.uint8
        )
        self._host_stage_k_scales = _alloc_pinned_host(
            (cap_blocks, self.n_kv_heads, self.page_size, self.n_groups), torch.float16
        )
        self._host_stage_v_packed = _alloc_pinned_host(
            (cap_blocks, self.n_kv_heads, self.page_size, self.v_bpt), torch.uint8
        )
        self._host_stage_v_scales = _alloc_pinned_host(
            (cap_blocks, self.n_kv_heads, self.page_size, self.n_groups), torch.float16
        )

    def _ensure_staging_capacity(self, needed_blocks: int) -> None:
        if needed_blocks > self.max_staging_blocks:
            self._init_staging_slab(needed_blocks)

    def ensure_blocks(self, seq_id: int, num_tokens: int) -> None:
        if seq_id < 0 or seq_id >= self.max_batch_size:
            raise ValueError(f"seq_id={seq_id} out of range [0, {self.max_batch_size})")
        if num_tokens < 0 or num_tokens > self.max_seq_len:
            raise ValueError(f"num_tokens={num_tokens} exceeds max_seq_len={self.max_seq_len}")
        needed = (int(num_tokens) + self.page_size - 1) // self.page_size
        cur = self._seq_blocks[seq_id]
        if needed <= len(cur):
            return
        delta = needed - len(cur)
        if len(self._free_blocks) < delta:
            raise RuntimeError(
                f"SparseR4KVCache out of blocks: requested {delta}, free {len(self._free_blocks)}"
            )
        new_ids = [self._free_blocks.pop() for _ in range(delta)]
        start_idx = len(cur)
        cur.extend(new_ids)
        if delta == 1:
            self.block_table[seq_id, start_idx] = new_ids[0]
        else:
            self.block_table[seq_id, start_idx:needed] = torch.tensor(
                new_ids, dtype=torch.int32, device=self.device
            )

    def reset(self) -> None:
        for seq_id in range(self.max_batch_size):
            if self._seq_blocks[seq_id]:
                self._free_blocks.extend(reversed(self._seq_blocks[seq_id]))
                self._seq_blocks[seq_id].clear()
            self._tail_base_pos[seq_id] = -1
            self._host_seq_lens[seq_id] = 0
        self.block_table.fill_(-1)
        self.seq_lens.zero_()
        self.seq_len = 0
        for idx in range(self.num_layers):
            self.k_blk_summary[idx].zero_()
            self._blk_tok_counts[idx].zero_()
            self.v_blk_norm[idx].zero_()
            self.cached_block_indices[idx] = None
            self._m1_cached_block_indices[idx].fill_(-1)
            self._vram_mirror[idx].clear()
            for sid in range(self.max_batch_size):
                self._tail_layer_len[idx][sid] = 0
        self.last_staged_block_count = 0
        self.last_staged_bytes = 0
        self._tail_k_idx.clear()
        if self.gaterq_sign_index is not None:
            self.gaterq_sign_index.reset()

    def sync_host_seq_len(self, new_len: int, seq_id: int = 0) -> None:
        """Update host-side sequence length mirrors after CUDA Graph replay with zero GPU sync."""
        nl = max(0, min(int(new_len), self.max_seq_len))
        if nl > self._host_seq_lens[seq_id]:
            self._host_seq_lens[seq_id] = nl
        if seq_id == 0 and nl > self.seq_len:
            self.seq_len = nl

    def crop(self, new_len: int, seq_id: int = 0) -> None:
        cur_len = self._host_seq_lens[seq_id]
        target = (
            max(0, cur_len - abs(int(new_len)))
            if new_len < 0
            else max(0, min(cur_len, int(new_len)))
        )
        self._host_seq_lens[seq_id] = target
        self.seq_lens[seq_id] = target
        keep_blocks = (target + self.page_size - 1) // self.page_size
        cur = self._seq_blocks[seq_id]
        if len(cur) > keep_blocks:
            released = cur[keep_blocks:]
            del cur[keep_blocks:]
            self.block_table[seq_id, keep_blocks : keep_blocks + len(released)] = -1
            self._free_blocks.extend(reversed(released))
        partial_rem = target % self.page_size
        partial_blk = target // self.page_size
        keep_mask = (1 << partial_rem) - 1
        self._tail_base_pos[seq_id] = -1
        for idx in range(self.num_layers):
            self._tail_layer_len[idx][seq_id] = 0
            if self._vram_mirror[idx]:
                drop_m = [
                    mk
                    for mk in self._vram_mirror[idx]
                    if mk[0] == seq_id and mk[1] >= keep_blocks
                ]
                for mk in drop_m:
                    del self._vram_mirror[idx][mk]
            if keep_blocks < self.max_blocks_per_seq:
                self.k_blk_summary[idx][seq_id, keep_blocks:].zero_()
                self._blk_tok_counts[idx][seq_id, keep_blocks:].zero_()
                self.v_blk_norm[idx][seq_id, keep_blocks:].zero_()
            stale_keys = [
                k for k in self._tail_k_idx
                if k[0] == idx and k[1] == seq_id and k[2] >= keep_blocks
            ]
            for k in stale_keys:
                del self._tail_k_idx[k]
            if partial_rem > 0:
                key = (idx, seq_id, partial_blk)
                entry = self._tail_k_idx.get(key)
                if entry is not None:
                    buf, valid_mask = entry
                    valid_mask &= keep_mask
                    buf[partial_rem:].zero_()
                    self._tail_k_idx[key] = (buf, valid_mask)
                    cnt = valid_mask.bit_count()
                    if cnt > 0:
                        self.k_blk_summary[idx][seq_id, partial_blk] = (
                            buf.sum(dim=0) / float(cnt)
                        ).to(self.summary_dtype)
                    else:
                        self.k_blk_summary[idx][seq_id, partial_blk].zero_()
                    self._blk_tok_counts[idx][seq_id, partial_blk] = cnt
        if seq_id == 0:
            self.seq_len = target

    def _default_indexer_keys(self, k: torch.Tensor) -> torch.Tensor:
        # Derive compact [B, M, H_idx_k, D_idx] indexer keys from K [B, H_kv, M, D].
        kf = k.to(torch.float32).permute(0, 2, 1, 3)  # [B, M, H_kv, D]
        bsz, m_tok, h_kv, d = kf.shape
        if h_kv >= self.h_idx_k and (h_kv % self.h_idx_k) == 0:
            kf = kf.reshape(bsz, m_tok, self.h_idx_k, h_kv // self.h_idx_k, d).mean(dim=3)
        else:
            kf = kf.mean(dim=2, keepdim=True).expand(bsz, m_tok, self.h_idx_k, d)
        if d >= self.d_idx:
            return kf[..., : self.d_idx]
        return torch.nn.functional.pad(kf, (0, self.d_idx - d))

    def _update_block_summaries(
        self,
        layer_idx: int,
        k_idx: torch.Tensor,
        start_pos: int,
        seq_id: int,
    ) -> None:
        # k_idx: [M, H_idx_k, D_idx] on self.device
        m_tok = int(k_idx.shape[0])
        if m_tok == 0:
            return
        k_idx_f = k_idx.to(device=self.device, dtype=torch.float32)
        summary = self.k_blk_summary[layer_idx][seq_id]
        ps = self.page_size
        end_pos = start_pos + m_tok
        first_blk = start_pos // ps
        last_blk = (end_pos - 1) // ps
        evict_before = last_blk - 4

        blk_counts = self._blk_tok_counts[layer_idx][seq_id]
        if m_tok == 1:
            ub = first_blk
            s_off = start_pos - ub * ps
            key = (layer_idx, seq_id, ub)
            entry = self._tail_k_idx.get(key)
            if entry is None:
                buf = torch.zeros(
                    (ps, self.h_idx_k, self.d_idx),
                    dtype=torch.float32,
                    device=self.device,
                )
                valid_mask = 0
            else:
                buf, valid_mask = entry
            buf[s_off] = k_idx_f[0]
            valid_mask |= 1 << s_off
            self._tail_k_idx[key] = (buf, valid_mask)
            cnt = valid_mask.bit_count()
            if cnt == 1:
                summary[ub] = k_idx_f[0].to(self.summary_dtype)
            else:
                summary[ub] = (buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
            blk_counts[ub] = cnt
        else:
            for ub in range(first_blk, last_blk + 1):
                blk_lo = ub * ps
                tok_lo = start_pos if start_pos > blk_lo else blk_lo
                blk_hi = blk_lo + ps
                tok_hi = end_pos if end_pos < blk_hi else blk_hi
                s_lo = tok_lo - blk_lo
                s_hi = tok_hi - blk_lo
                src_lo = tok_lo - start_pos
                src_hi = tok_hi - start_pos

                # Fast path for completely written interior blocks that will be evicted immediately.
                if s_lo == 0 and s_hi == ps and ub < evict_before:
                    summary[ub] = (k_idx_f[src_lo:src_hi].sum(dim=0) / float(ps)).to(
                        self.summary_dtype
                    )
                    blk_counts[ub] = ps
                    continue

                key = (layer_idx, seq_id, ub)
                entry = self._tail_k_idx.get(key)
                if entry is None:
                    buf = torch.zeros(
                        (ps, self.h_idx_k, self.d_idx),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    valid_mask = 0
                else:
                    buf, valid_mask = entry
                buf[s_lo:s_hi] = k_idx_f[src_lo:src_hi]
                valid_mask |= ((1 << (s_hi - s_lo)) - 1) << s_lo
                self._tail_k_idx[key] = (buf, valid_mask)
                cnt = valid_mask.bit_count()
                if cnt == 1 and (s_hi - s_lo) == 1:
                    summary[ub] = k_idx_f[src_lo].to(self.summary_dtype)
                else:
                    summary[ub] = (buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
                blk_counts[ub] = cnt

        # Retain only the trailing window of blocks for speculative rollback.
        if evict_before > 0:
            drop_keys = [
                k for k in self._tail_k_idx
                if k[0] == layer_idx and k[1] == seq_id and k[2] < evict_before
            ]
            for k in drop_keys:
                del self._tail_k_idx[k]

        if self.gaterq_sign_index is not None:
            blk_ids = list(range(first_blk, last_blk + 1))
            self.gaterq_sign_index.update_blocks(
                layer_idx,
                blk_ids,
                summary[first_blk : last_blk + 1],
                seq_id=seq_id,
            )

    def write_range(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        seq_id: int = 0,
        k_idx: torch.Tensor | None = None,
    ) -> None:
        """Pack and store K/V [1_or_B, H_kv, M, D] into paged R4KV and update block summaries."""
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("k and v must be 4D [B, H_kv, M, D]")
        bsz = int(k.shape[0])
        m_tok = int(k.shape[2])
        end_pos = int(start_pos) + m_tok
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(f"write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}")
        if bsz == 1:
            seq_ids = [int(seq_id)]
        else:
            if seq_id != 0 or bsz > self.max_batch_size:
                raise ValueError(f"batched write_range requires seq_id=0 and B<={self.max_batch_size}")
            seq_ids = list(range(bsz))

        k_idx_use = self._default_indexer_keys(k) if k_idx is None else k_idx
        if k_idx_use.ndim == 4 and k_idx_use.shape[1] == self.h_idx_k and k_idx_use.shape[2] == m_tok:
            # Accept [B, H_idx_k, M, D_idx] as well as [B, M, H_idx_k, D_idx]
            if self.h_idx_k != m_tok:
                k_idx_use = k_idx_use.permute(0, 2, 1, 3)

        kp_pool = self.k_pool_packed[layer_idx]
        ks_pool = self.k_pool_scales[layer_idx]
        vp_pool = self.v_pool_packed[layer_idx]
        vs_pool = self.v_pool_scales[layer_idx]
        pool_dev = kp_pool.device

        use_cuda_pack = bool(
            self.kv_tier == "vram"
            and k.is_cuda
            and kp_pool.is_cuda
            and cuda_ext.is_available()
            and self.padded_dim <= 512
        )

        for bi, sid in enumerate(seq_ids):
            self.ensure_blocks(sid, end_pos)
            k_one = k[bi].permute(1, 0, 2).contiguous()  # [M, H_kv, D]
            v_one = v[bi].permute(1, 0, 2).contiguous()
            blocks = self._seq_blocks[sid]
            if use_cuda_pack:
                slots = [
                    blocks[p // self.page_size] * self.page_size + (p % self.page_size)
                    for p in range(start_pos, end_pos)
                ]
                slot_t = torch.tensor(slots, dtype=torch.int32, device=self.device)
                cuda_ext.r4kv_paged_write(
                    k_one,
                    v_one,
                    kp_pool,
                    ks_pool,
                    vp_pool,
                    vs_pool,
                    slot_t,
                    k_bits=self.k_bits,
                    v_bits=self.v_bits,
                    page_size=self.page_size,
                )
            else:
                kp, ks = _r4_quantize_pack_torch(k_one, self.k_bits, self.padded_dim)
                vp, vs = _r4_quantize_pack_torch(v_one, self.v_bits, self.padded_dim)

                # Group contiguous writes per logical block for speed.
                mirror_map = self._vram_mirror[layer_idx] if self.kv_tier == "pinned_ram" else None
                pos = start_pos
                tok_off = 0
                max_l_blk = -1
                while tok_off < m_tok:
                    l_blk = pos // self.page_size
                    p_off = pos % self.page_size
                    take = min(self.page_size - p_off, m_tok - tok_off)
                    p_blk = blocks[l_blk]
                    kp_slice = kp[tok_off : tok_off + take].permute(1, 0, 2)
                    ks_slice = ks[tok_off : tok_off + take].permute(1, 0, 2)
                    vp_slice = vp[tok_off : tok_off + take].permute(1, 0, 2)
                    vs_slice = vs[tok_off : tok_off + take].permute(1, 0, 2)
                    kp_pool[p_blk, :, p_off : p_off + take, :] = kp_slice.to(pool_dev)
                    ks_pool[p_blk, :, p_off : p_off + take, :] = ks_slice.to(pool_dev)
                    vp_pool[p_blk, :, p_off : p_off + take, :] = vp_slice.to(pool_dev)
                    vs_pool[p_blk, :, p_off : p_off + take, :] = vs_slice.to(pool_dev)
                    if mirror_map is not None:
                        m_key = (sid, l_blk)
                        entry = mirror_map.get(m_key)
                        if entry is None:
                            entry = (
                                torch.zeros(
                                    (self.n_kv_heads, self.page_size, self.k_bpt),
                                    dtype=torch.uint8,
                                    device=self.device,
                                ),
                                torch.zeros(
                                    (self.n_kv_heads, self.page_size, self.n_groups),
                                    dtype=torch.float16,
                                    device=self.device,
                                ),
                                torch.zeros(
                                    (self.n_kv_heads, self.page_size, self.v_bpt),
                                    dtype=torch.uint8,
                                    device=self.device,
                                ),
                                torch.zeros(
                                    (self.n_kv_heads, self.page_size, self.n_groups),
                                    dtype=torch.float16,
                                    device=self.device,
                                ),
                            )
                            mirror_map[m_key] = entry
                        entry[0][:, p_off : p_off + take, :] = kp_slice.to(self.device)
                        entry[1][:, p_off : p_off + take, :] = ks_slice.to(self.device)
                        entry[2][:, p_off : p_off + take, :] = vp_slice.to(self.device)
                        entry[3][:, p_off : p_off + take, :] = vs_slice.to(self.device)
                    if l_blk > max_l_blk:
                        max_l_blk = l_blk
                    pos += take
                    tok_off += take

                if mirror_map is not None and max_l_blk >= 0:
                    keep_local_from = max_l_blk - self._vram_mirror_max_local + 1
                    if keep_local_from > self.n_sink_blocks:
                        evict_m = [
                            mk
                            for mk in mirror_map
                            if mk[0] == sid
                            and self.n_sink_blocks <= mk[1] < keep_local_from
                        ]
                        for mk in evict_m:
                            del mirror_map[mk]

            self._update_block_summaries(layer_idx, k_idx_use[bi], start_pos, sid)
            self._update_v_block_norms(layer_idx, v_one, start_pos, sid)
            if end_pos > self._host_seq_lens[sid]:
                self._host_seq_lens[sid] = end_pos
                self.seq_lens[sid] = end_pos
            if sid == 0 and end_pos > self.seq_len:
                self.seq_len = end_pos

    def _update_v_block_norms(
        self,
        layer_idx: int,
        v_one: torch.Tensor,
        start_pos: int,
        seq_id: int,
    ) -> None:
        # v_one: [M, H_kv, D]
        m_tok = int(v_one.shape[0])
        if m_tok == 0:
            return
        tok_norm = torch.linalg.vector_norm(
            v_one.to(device=self.device, dtype=torch.float32), ord=2, dim=-1
        ).mean(dim=1)  # [M]
        v_row = self.v_blk_norm[layer_idx][seq_id]
        ps = self.page_size
        end_pos = start_pos + m_tok
        first_blk = start_pos // ps
        last_blk = (end_pos - 1) // ps
        for ub in range(first_blk, last_blk + 1):
            blk_lo = ub * ps
            tok_lo = start_pos if start_pos > blk_lo else blk_lo
            blk_hi = blk_lo + ps
            tok_hi = end_pos if end_pos < blk_hi else blk_hi
            s_lo = tok_lo - blk_lo
            s_hi = tok_hi - blk_lo
            src_lo = tok_lo - start_pos
            src_hi = tok_hi - start_pos
            seg_mean = tok_norm[src_lo:src_hi].mean()
            if s_lo == 0:
                v_row[ub] = seg_mean
            else:
                prev_cnt = float(s_lo)
                add_cnt = float(s_hi - s_lo)
                v_row[ub] = (v_row[ub] * prev_cnt + seg_mean * add_cnt) / (prev_cnt + add_cnt)

    def write_one_gpu(
        self,
        layer_idx: int,
        pos_t: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_id: int = 0,
        k_idx: torch.Tensor | None = None,
    ) -> None:
        """CUDA-Graph-safe single-token R4KV write using static GPU scalar pos_t ([1], int32/int64).

        Performs zero .item() calls, zero host syncs, and zero Python branching on pos_t.
        Caller must ensure block_table[seq_id, pos // page_size] is allocated beforehand.
        """
        if self.kv_tier != "vram":
            raise RuntimeError("SparseR4KVCache.write_one_gpu requires kv_tier='vram'")
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("k and v must be 4D [1, H_kv, 1, D]")

        pos_i64 = pos_t.reshape(1).to(device=self.device, dtype=torch.long)
        pos_i32 = pos_i64.to(dtype=torch.int32)
        blk_i64 = torch.div(pos_i64, self.page_size, rounding_mode="floor")
        slot_in_blk = pos_i64 - blk_i64 * self.page_size

        p_blk_i32 = self.block_table[seq_id].index_select(0, blk_i64)
        flat_slot_i32 = p_blk_i32 * self.page_size + slot_in_blk.to(dtype=torch.int32)

        k_one = k[0, :, :1, :].transpose(0, 1).contiguous()  # [1, H_kv, D]
        v_one = v[0, :, :1, :].transpose(0, 1).contiguous()
        kp_pool = self.k_pool_packed[layer_idx]
        ks_pool = self.k_pool_scales[layer_idx]
        vp_pool = self.v_pool_packed[layer_idx]
        vs_pool = self.v_pool_scales[layer_idx]

        if k_one.is_cuda and kp_pool.is_cuda and cuda_ext.is_available() and self.padded_dim <= 512:
            cuda_ext.r4kv_paged_write(
                k_one,
                v_one,
                kp_pool,
                ks_pool,
                vp_pool,
                vs_pool,
                flat_slot_i32,
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                page_size=self.page_size,
            )
        else:
            kp, ks = _r4_quantize_pack_torch(k_one, self.k_bits, self.padded_dim)
            vp, vs = _r4_quantize_pack_torch(v_one, self.v_bits, self.padded_dim)
            p_blk_i64 = p_blk_i32.to(dtype=torch.long)
            flat_idx = p_blk_i64 * (self.n_kv_heads * self.page_size) + self._head_page_offsets + slot_in_blk
            kp_pool.view(-1, self.k_bpt).index_copy_(0, flat_idx, kp[0].to(kp_pool.device))
            ks_pool.view(-1, self.n_groups).index_copy_(0, flat_idx, ks[0].to(ks_pool.device))
            vp_pool.view(-1, self.v_bpt).index_copy_(0, flat_idx, vp[0].to(vp_pool.device))
            vs_pool.view(-1, self.n_groups).index_copy_(0, flat_idx, vs[0].to(vs_pool.device))

        new_len_i32 = pos_i32 + 1
        cur_len_i32 = self.seq_lens[seq_id : seq_id + 1]
        self.seq_lens[seq_id : seq_id + 1].copy_(torch.maximum(cur_len_i32, new_len_i32))

        k_idx_use = self._default_indexer_keys(k[:, :, :1, :]) if k_idx is None else k_idx
        new_val = k_idx_use.reshape(1, self.h_idx_k, self.d_idx).to(
            device=self.device, dtype=torch.float32
        )
        cnt_f = slot_in_blk.to(dtype=torch.float32).view(1, 1, 1)
        inv_cnt1 = 1.0 / (cnt_f + 1.0)
        is_first = (slot_in_blk == 0).view(1, 1, 1)

        summary_row = self.k_blk_summary[layer_idx][seq_id]
        old_val = summary_row.index_select(0, blk_i64).to(dtype=torch.float32)
        upd_val = torch.where(is_first, new_val, (old_val * cnt_f + new_val) * inv_cnt1)
        summary_row.index_copy_(0, blk_i64, upd_val.to(dtype=self.summary_dtype))

        v_tok_norm = torch.linalg.vector_norm(
            v_one.to(device=self.device, dtype=torch.float32), ord=2, dim=-1
        ).mean(dim=1)  # [1]
        v_row = self.v_blk_norm[layer_idx][seq_id]
        old_vn = v_row.index_select(0, blk_i64)
        cnt_1d = slot_in_blk.to(dtype=torch.float32)
        upd_vn = torch.where(
            slot_in_blk == 0,
            v_tok_norm,
            (old_vn * cnt_1d + v_tok_norm) / (cnt_1d + 1.0),
        )
        v_row.index_copy_(0, blk_i64, upd_vn)

        self._blk_tok_counts[layer_idx][seq_id].index_copy_(
            0, blk_i64, (slot_in_blk + 1).to(dtype=torch.int32)
        )

    def _select_blocks_vase(
        self,
        q_dev: torch.Tensor,
        k_sum: torch.Tensor,
        v_norms: torch.Tensor,
        seq_t: torch.Tensor,
        top_k_blocks: int,
        n_sink_blocks: int,
        n_local_blocks: int,
        idx_weights: torch.Tensor | None,
        idx_scale: float,
        relu_scores: bool,
        value_norm_weight: float,
        out_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeezed_m = q_dev.ndim == 3
        q4 = q_dev.unsqueeze(1) if squeezed_m else q_dev
        k4 = k_sum.unsqueeze(0) if k_sum.ndim == 3 else k_sum
        batch_size, m_q, h_idx_q, d_idx = q4.shape
        _, n_blk_cap, h_idx_k, _ = k4.shape
        if k4.shape[0] == 1 and batch_size > 1:
            k4 = k4.expand(batch_size, -1, -1, -1)

        qf = q4.to(torch.float32)
        kf = k4.to(torch.float32)
        if h_idx_q != h_idx_k:
            kf = kf.repeat_interleave(h_idx_q // h_idx_k, dim=2)

        scale = float(idx_scale) if idx_scale > 0.0 else (1.0 / math.sqrt(float(d_idx)))
        dots = torch.einsum("bmhd,bnhd->bmhn", qf, kf) * scale
        if relu_scores:
            dots = torch.relu(dots)
        if idx_weights is not None and idx_weights.numel() > 0:
            wf = idx_weights.to(device=qf.device, dtype=torch.float32)
            if wf.numel() == h_idx_q:
                wf = wf.reshape(1, 1, h_idx_q, 1)
            else:
                wf = wf.reshape(batch_size, m_q, h_idx_q, 1)
            scores = (dots * wf).sum(dim=2)
        else:
            scores = dots.sum(dim=2)

        seq_flat = seq_t.reshape(-1)
        mod_scores = scores.clone()
        for b in range(batch_size):
            s_len = int(seq_flat[b if seq_flat.numel() > 1 else 0].item())
            num_valid = min(n_blk_cap, (s_len + self.page_size - 1) // self.page_size) if s_len > 0 else 0
            if num_valid > 0:
                vn_b = v_norms[b, :num_valid].unsqueeze(-1)  # [num_valid, 1]
                mod_scores[b, :, :num_valid] = score_vase_eviction(
                    scores[b, :, :num_valid],
                    vn_b,
                    value_norm_weight=value_norm_weight,
                )

        sel_idx, sel_sc = _select_topk_with_forced_ref(
            mod_scores,
            seq_len_tensor=seq_t,
            page_size=self.page_size,
            top_k_blocks=int(top_k_blocks),
            n_sink_blocks=int(n_sink_blocks),
            n_local_blocks=int(n_local_blocks),
        )
        if squeezed_m:
            sel_idx = sel_idx.squeeze(1)
            sel_sc = sel_sc.squeeze(1)
        if out_indices is not None and out_indices.numel() == sel_idx.numel():
            out_indices.reshape_as(sel_idx).copy_(sel_idx)
            sel_idx = out_indices
        return sel_idx, sel_sc

    def select_blocks(
        self,
        layer_idx: int,
        q_idx: torch.Tensor,
        seq_id: int = 0,
        top_k_blocks: int | None = None,
        n_sink_blocks: int | None = None,
        n_local_blocks: int | None = None,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
        q_pos: torch.Tensor | None = None,
        vase_value_norm_weight: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run QSA HyTopK 4Q/1K block selection over block summaries on compute device."""
        q_dev = q_idx.to(self.device)
        bsz = int(q_dev.shape[0])
        m_q = int(q_dev.shape[1]) if q_dev.ndim == 4 else 1
        if bsz == 1:
            k_sum = self.k_blk_summary[layer_idx][seq_id : seq_id + 1]
            v_norms = self.v_blk_norm[layer_idx][seq_id : seq_id + 1]
            seq_t = self.seq_lens[seq_id : seq_id + 1]
        else:
            k_sum = self.k_blk_summary[layer_idx][:bsz]
            v_norms = self.v_blk_norm[layer_idx][:bsz]
            seq_t = self.seq_lens[:bsz]

        eff_top_k = self.top_k_blocks if top_k_blocks is None else int(top_k_blocks)
        eff_sink = self.n_sink_blocks if n_sink_blocks is None else int(n_sink_blocks)
        eff_local = self.n_local_blocks if n_local_blocks is None else int(n_local_blocks)
        eff_vase = (
            self.vase_value_norm_weight
            if vase_value_norm_weight is None
            else float(vase_value_norm_weight)
        )
        if not math.isfinite(eff_vase) or eff_vase < 0.0:
            raise ValueError(
                f"vase_value_norm_weight must be finite and >= 0.0, got {eff_vase}"
            )

        # During multi-token speculative verify, each query m at q_pos[m] must only see
        # causal blocks <= q_pos[m] // page_size so its local window and top-K match M=1 decode.
        if q_pos is not None and bsz == 1:
            qp = q_pos.reshape(-1).to(device=self.device, dtype=torch.int32)
            if int(qp.numel()) >= m_q:
                qp = qp[:m_q]
                if m_q == 1:
                    seq_t = (qp + 1).clamp(min=1)
                else:
                    blk_end = torch.div(qp, self.page_size, rounding_mode="floor")
                    cur_blk_end = max(0, (self._host_seq_lens[seq_id] - 1) // self.page_size)
                    if int(blk_end.min().item()) != cur_blk_end or int(blk_end.max().item()) != cur_blk_end:
                        sel_parts = []
                        sc_parts = []
                        for qi in range(m_q):
                            q_slice = q_dev[:, qi : qi + 1]
                            st_i = (qp[qi : qi + 1] + 1).clamp(min=1)
                            iw_i = (
                                idx_weights[:, qi : qi + 1]
                                if (
                                    idx_weights is not None
                                    and idx_weights.ndim >= 3
                                    and int(idx_weights.shape[1]) == m_q
                                )
                                else idx_weights
                            )
                            if eff_vase > 0.0:
                                si, sci = self._select_blocks_vase(
                                    q_dev=q_slice,
                                    k_sum=k_sum,
                                    v_norms=v_norms,
                                    seq_t=st_i,
                                    top_k_blocks=eff_top_k,
                                    n_sink_blocks=eff_sink,
                                    n_local_blocks=eff_local,
                                    idx_weights=iw_i,
                                    idx_scale=idx_scale,
                                    relu_scores=relu_scores,
                                    value_norm_weight=eff_vase,
                                )
                            else:
                                si, sci = qsa_hytopk_select(
                                    q_idx=q_slice,
                                    k_blk_summary=k_sum,
                                    seq_len_tensor=st_i,
                                    page_size=self.page_size,
                                    top_k_blocks=eff_top_k,
                                    n_sink_blocks=eff_sink,
                                    n_local_blocks=eff_local,
                                    idx_weights=iw_i,
                                    idx_scale=idx_scale,
                                    relu_scores=relu_scores,
                                )
                            sel_parts.append(si)
                            sc_parts.append(sci)
                        sel_idx = torch.cat(sel_parts, dim=1)
                        sel_sc = torch.cat(sc_parts, dim=1)
                        self.cached_block_indices[layer_idx] = sel_idx
                        return sel_idx, sel_sc

        out_idx_buf: torch.Tensor | None = None
        if bsz == 1 and m_q == 1 and eff_top_k == self.top_k_blocks and self.kv_tier == "vram":
            static_buf = self._m1_cached_block_indices[layer_idx]
            out_idx_buf = static_buf.squeeze(1) if q_dev.ndim == 3 else static_buf

        if eff_vase > 0.0:
            sel_idx, sel_sc = self._select_blocks_vase(
                q_dev=q_dev,
                k_sum=k_sum,
                v_norms=v_norms,
                seq_t=seq_t,
                top_k_blocks=eff_top_k,
                n_sink_blocks=eff_sink,
                n_local_blocks=eff_local,
                idx_weights=idx_weights,
                idx_scale=idx_scale,
                relu_scores=relu_scores,
                value_norm_weight=eff_vase,
                out_indices=out_idx_buf,
            )
        else:
            sel_idx, sel_sc = qsa_hytopk_select(
                q_idx=q_dev,
                k_blk_summary=k_sum,
                seq_len_tensor=seq_t,
                page_size=self.page_size,
                top_k_blocks=eff_top_k,
                n_sink_blocks=eff_sink,
                n_local_blocks=eff_local,
                idx_weights=idx_weights,
                idx_scale=idx_scale,
                relu_scores=relu_scores,
                out_indices=out_idx_buf,
            )
        self.cached_block_indices[layer_idx] = sel_idx
        return sel_idx, sel_sc

    def select_blocks_gaterq_1bit(
        self,
        layer_idx: int,
        q_idx: torch.Tensor,
        *,
        seq_id: int = 0,
        top_k_blocks: int | None = None,
        n_sink_blocks: int | None = None,
        n_local_blocks: int | None = None,
        relu_scores: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-K KV blocks using the 1-bit GateRQ key-sign index (requires enable_slack_kv=True)."""
        if self.gaterq_sign_index is None:
            raise RuntimeError(
                "SparseR4KVCache.select_blocks_gaterq_1bit requires enable_slack_kv=True"
            )
        eff_top_k = self.top_k_blocks if top_k_blocks is None else int(top_k_blocks)
        eff_sink = self.n_sink_blocks if n_sink_blocks is None else int(n_sink_blocks)
        eff_local = self.n_local_blocks if n_local_blocks is None else int(n_local_blocks)
        valid_blocks = (self._host_seq_lens[seq_id] + self.page_size - 1) // self.page_size
        return self.gaterq_sign_index.score_blocks(
            layer_idx=layer_idx,
            q=q_idx,
            seq_id=seq_id,
            num_valid_blocks=valid_blocks,
            top_k=eff_top_k,
            n_sink_blocks=eff_sink,
            n_local_blocks=eff_local,
            relu_scores=relu_scores,
        )

    def stage_selected_blocks(
        self,
        layer_idx: int,
        selected_blocks: torch.Tensor,
        seq_id: int = 0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Stage ONLY top-K_blk selected pages from pinned host RAM into GPU staging slab.

        Returns ``(sel_for_kernel, block_table_for_kernel, logical_blocks_for_kernel,
        k_packed, k_scales, v_packed, v_scales)``.
        """
        bsz = int(selected_blocks.shape[0])
        if self.kv_tier == "vram":
            bt = self.block_table[seq_id : seq_id + 1] if bsz == 1 else self.block_table[:bsz]
            return (
                selected_blocks,
                bt,
                None,
                self.k_pool_packed[layer_idx],
                self.k_pool_scales[layer_idx],
                self.v_pool_packed[layer_idx],
                self.v_pool_scales[layer_idx],
            )

        sel3 = selected_blocks.unsqueeze(1) if selected_blocks.ndim == 2 else selected_blocks
        sel_cpu = sel3.to("cpu", dtype=torch.int64)
        bt_cpu = (
            self.block_table[seq_id : seq_id + 1].to("cpu", dtype=torch.int64)
            if bsz == 1
            else self.block_table[:bsz].to("cpu", dtype=torch.int64)
        )
        max_l_blk = int(bt_cpu.shape[1])

        # Resolve physical block IDs and deduplicate across M_q/B for minimal DMA volume.
        phys_map: dict[int, int] = {}
        uniq_phys: list[int] = []
        staged_sel_cpu = torch.full_like(sel_cpu, -1, dtype=torch.int32)

        for b in range(bsz):
            bt_row = bt_cpu[b]
            for m in range(int(sel_cpu.shape[1])):
                row = sel_cpu[b, m].tolist()
                dst_row = staged_sel_cpu[b, m]
                for ki, l_blk in enumerate(row):
                    if l_blk < 0 or l_blk >= max_l_blk:
                        continue
                    p_blk = int(bt_row[l_blk].item())
                    if p_blk < 0:
                        continue
                    slot = phys_map.get(p_blk)
                    if slot is None:
                        slot = len(uniq_phys)
                        phys_map[p_blk] = slot
                        uniq_phys.append(p_blk)
                    dst_row[ki] = slot

        n_stage = len(uniq_phys)
        self.last_staged_block_count = n_stage
        bytes_per_blk = (
            self.n_kv_heads
            * self.page_size
            * (self.k_bpt + self.v_bpt + 2 * self.n_groups * 2)
        )
        self.last_staged_bytes = n_stage * bytes_per_blk

        if n_stage == 0:
            staged_out = staged_sel_cpu.to(self.device)
            if selected_blocks.ndim == 2:
                staged_out = staged_out.squeeze(1)
            assert self._stage_k_packed is not None
            assert self._stage_k_scales is not None
            assert self._stage_v_packed is not None
            assert self._stage_v_scales is not None
            return (
                staged_out,
                None,
                selected_blocks,
                self._stage_k_packed,
                self._stage_k_scales,
                self._stage_v_packed,
                self._stage_v_scales,
            )

        self._ensure_staging_capacity(n_stage)
        assert self._stage_k_packed is not None
        assert self._stage_k_scales is not None
        assert self._stage_v_packed is not None
        assert self._stage_v_scales is not None
        assert self._host_stage_k_packed is not None
        assert self._host_stage_k_scales is not None
        assert self._host_stage_v_packed is not None
        assert self._host_stage_v_scales is not None

        idx_t = torch.tensor(uniq_phys, dtype=torch.long)
        torch.index_select(
            self.k_pool_packed[layer_idx], 0, idx_t, out=self._host_stage_k_packed[:n_stage]
        )
        torch.index_select(
            self.k_pool_scales[layer_idx], 0, idx_t, out=self._host_stage_k_scales[:n_stage]
        )
        torch.index_select(
            self.v_pool_packed[layer_idx], 0, idx_t, out=self._host_stage_v_packed[:n_stage]
        )
        torch.index_select(
            self.v_pool_scales[layer_idx], 0, idx_t, out=self._host_stage_v_scales[:n_stage]
        )

        if self.device.type == "cuda" and self._dma_stream is not None:
            with torch.cuda.stream(self._dma_stream):
                self._stage_k_packed[:n_stage].copy_(
                    self._host_stage_k_packed[:n_stage], non_blocking=True
                )
                self._stage_k_scales[:n_stage].copy_(
                    self._host_stage_k_scales[:n_stage], non_blocking=True
                )
                self._stage_v_packed[:n_stage].copy_(
                    self._host_stage_v_packed[:n_stage], non_blocking=True
                )
                self._stage_v_scales[:n_stage].copy_(
                    self._host_stage_v_scales[:n_stage], non_blocking=True
                )
            torch.cuda.current_stream(self.device).wait_stream(self._dma_stream)
        else:
            self._stage_k_packed[:n_stage].copy_(self._host_stage_k_packed[:n_stage])
            self._stage_k_scales[:n_stage].copy_(self._host_stage_k_scales[:n_stage])
            self._stage_v_packed[:n_stage].copy_(self._host_stage_v_packed[:n_stage])
            self._stage_v_scales[:n_stage].copy_(self._host_stage_v_scales[:n_stage])

        staged_out = staged_sel_cpu.to(self.device)
        if selected_blocks.ndim == 2:
            staged_out = staged_out.squeeze(1)

        return (
            staged_out,
            None,
            selected_blocks,
            self._stage_k_packed[:n_stage],
            self._stage_k_scales[:n_stage],
            self._stage_v_packed[:n_stage],
            self._stage_v_scales[:n_stage],
        )

    def attend_sparse(
        self,
        layer_idx: int,
        q: torch.Tensor,
        q_idx: torch.Tensor | None = None,
        selected_blocks: torch.Tensor | None = None,
        scaling: float | None = None,
        seq_id: int = 0,
        q_pos: torch.Tensor | None = None,
        attn_gate: torch.Tensor | None = None,
        csa2_mode: int | None = None,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
        q_is_rotated: bool = False,
        graph_mode: bool = False,
    ) -> torch.Tensor:
        """Attend over selected sparse R4KV blocks (with automatic pinned_ram DMA staging)."""
        eff_scale = (1.0 / math.sqrt(float(self.head_dim))) if scaling is None else float(scaling)
        mode = self.layer_csa2_modes[layer_idx] if csa2_mode is None else int(csa2_mode)
        bsz = int(q.shape[0])
        m_q = 1 if q.ndim == 3 else int(q.shape[2])
        seq_t = self.seq_lens[seq_id : seq_id + 1] if bsz == 1 else self.seq_lens[:bsz]

        sel = selected_blocks
        if sel is None:
            if mode == CSA2_REUSE:
                src_layer = self.layer_reuse_source[layer_idx]
                if graph_mode and bsz == 1 and m_q == 1 and self.kv_tier == "vram":
                    sel = self._m1_cached_block_indices[src_layer]
                else:
                    sel = self.cached_block_indices[src_layer]
                if sel is None:
                    raise RuntimeError(
                        f"CSA2_REUSE on layer {layer_idx} has no cached indices from layer {src_layer}"
                    )
            elif mode == CSA2_FULL:
                if graph_mode and self.kv_tier == "vram":
                    sel = self._full_blocks_arange.expand(bsz, m_q, self.max_blocks_per_seq)
                else:
                    max_len = (
                        self._host_seq_lens[seq_id]
                        if bsz == 1
                        else max(self._host_seq_lens[:bsz])
                    )
                    n_valid = max(1, (max_len + self.page_size - 1) // self.page_size)
                    sel = (
                        torch.arange(n_valid, dtype=torch.int32, device=self.device)
                        .view(1, 1, n_valid)
                        .expand(bsz, m_q, n_valid)
                        .contiguous()
                    )
            else:
                if q_idx is None:
                    raise ValueError("attend_sparse requires q_idx or selected_blocks")
                sel, _ = self.select_blocks(
                    layer_idx=layer_idx,
                    q_idx=q_idx,
                    seq_id=seq_id,
                    idx_weights=idx_weights,
                    idx_scale=idx_scale,
                    relu_scores=relu_scores,
                    q_pos=q_pos,
                )

        sel_kern, bt_kern, lblk_kern, kp, ks, vp, vs = self.stage_selected_blocks(
            layer_idx, sel, seq_id=seq_id
        )
        return r4kv_sparse_block_decode(
            q_in=q.to(self.device),
            k_pool_packed=kp,
            k_pool_scales=ks,
            v_pool_packed=vp,
            v_pool_scales=vs,
            selected_blocks=sel_kern,
            seq_len_tensor=seq_t,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            attn_scale=eff_scale,
            page_size=self.page_size,
            q_is_rotated=q_is_rotated,
            block_table=bt_kern,
            logical_blocks=lblk_kern,
            q_pos=q_pos,
            attn_gate=attn_gate,
        )

    def unpack_sequence_r4kv(self, layer_idx: int, seq_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack full [1, H_kv, S, D] R4KV sequence for dense-masked reference verification."""
        s_len = self._host_seq_lens[seq_id]
        if s_len <= 0:
            empty = torch.empty((1, self.n_kv_heads, 0, self.head_dim), dtype=torch.float32, device=self.device)
            return empty, empty
        n_blk = (s_len + self.page_size - 1) // self.page_size
        phys_ids = self._seq_blocks[seq_id][:n_blk]
        pool_dev = self.k_pool_packed[layer_idx].device
        idx_t = torch.tensor(phys_ids, dtype=torch.long, device=pool_dev)

        kp = self.k_pool_packed[layer_idx].index_select(0, idx_t).to(self.device)
        ks = self.k_pool_scales[layer_idx].index_select(0, idx_t).to(self.device)
        vp = self.v_pool_packed[layer_idx].index_select(0, idx_t).to(self.device)
        vs = self.v_pool_scales[layer_idx].index_select(0, idx_t).to(self.device)

        k_dec = _r4_dequantize_unpack_torch(kp, ks, self.k_bits, self.head_dim, self.padded_dim)
        v_dec = _r4_dequantize_unpack_torch(vp, vs, self.v_bits, self.head_dim, self.padded_dim)
        # [n_blk, H_kv, page_size, D] -> [1, H_kv, n_blk * page_size, D]
        k_seq = k_dec.permute(1, 0, 2, 3).reshape(1, self.n_kv_heads, n_blk * self.page_size, self.head_dim)
        v_seq = v_dec.permute(1, 0, 2, 3).reshape(1, self.n_kv_heads, n_blk * self.page_size, self.head_dim)
        return k_seq[:, :, :s_len, :], v_seq[:, :, :s_len, :]

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        k_idx: torch.Tensor | None = None,
        q_idx: torch.Tensor | None = None,
        seq_id: int = 0,
    ) -> torch.Tensor:
        self.write_range(layer_idx, k, v, start_pos=start_pos, seq_id=seq_id, k_idx=k_idx)
        m_q = int(q.shape[2])
        q_pos = torch.arange(start_pos, start_pos + m_q, dtype=torch.int32, device=self.device).unsqueeze(0)
        return self.attend_sparse(
            layer_idx=layer_idx,
            q=q,
            q_idx=q_idx,
            scaling=scaling,
            seq_id=seq_id,
            q_pos=q_pos,
            csa2_mode=CSA2_FULL if q_idx is None else None,
        )

    def decode_step_graph(
        self,
        layer_idx: int,
        q: torch.Tensor,
        q_idx: torch.Tensor | None = None,
        selected_blocks: torch.Tensor | None = None,
        scaling: float | None = None,
        q_pos: torch.Tensor | None = None,
        attn_gate: torch.Tensor | None = None,
        seq_id: int = 0,
    ) -> torch.Tensor:
        return self.attend_sparse(
            layer_idx=layer_idx,
            q=q,
            q_idx=q_idx,
            selected_blocks=selected_blocks,
            scaling=scaling,
            seq_id=seq_id,
            q_pos=q_pos,
            attn_gate=attn_gate,
        )

    def _ensure_tail_slab(self, layer_idx: int) -> None:
        if self._tail_k[layer_idx] is None:
            self._tail_k[layer_idx] = torch.zeros(
                (self.max_batch_size, self.max_spec_tokens, self.n_kv_heads, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self._tail_v[layer_idx] = torch.zeros(
                (self.max_batch_size, self.max_spec_tokens, self.n_kv_heads, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self._tail_k_idx_slab[layer_idx] = torch.zeros(
                (self.max_batch_size, self.max_spec_tokens, self.h_idx_k, self.d_idx),
                dtype=self.summary_dtype,
                device=self.device,
            )

    def tail_slab_len(self, seq_id: int = 0, layer_idx: int | None = None) -> int:
        """Return current number of uncommitted speculative tokens in the GPU tail slab."""
        sid = int(seq_id)
        if layer_idx is not None:
            return int(self._tail_layer_len[int(layer_idx)][sid])
        return max(int(self._tail_layer_len[li][sid]) for li in range(self.num_layers))

    def write_tail_slab(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        seq_id: int = 0,
        k_idx: torch.Tensor | None = None,
    ) -> int:
        """Append speculative draft K/V [1, H_kv, M, D] into the GPU-local uncommitted tail slab.

        Never touches pinned host RAM pools, block_table, or committed seq_lens so rejected
        draft tokens roll back in O(1) with zero host traffic.
        """
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("k and v must be 4D [B, H_kv, M, D]")
        lid = int(layer_idx)
        sid = int(seq_id)
        if sid < 0 or sid >= self.max_batch_size:
            raise ValueError(f"seq_id={sid} out of range [0, {self.max_batch_size})")
        m_tok = int(k.shape[2])
        if m_tok == 0:
            return self._tail_layer_len[lid][sid]
        cur_t = self._tail_layer_len[lid][sid]
        if cur_t + m_tok > self.max_spec_tokens:
            raise ValueError(
                f"tail slab overflow: cur={cur_t} + m={m_tok} > max_spec_tokens={self.max_spec_tokens}"
            )
        self._ensure_tail_slab(lid)
        if self._tail_base_pos[sid] < 0:
            self._tail_base_pos[sid] = self._host_seq_lens[sid]

        tk = self._tail_k[lid]
        tv = self._tail_v[lid]
        tki = self._tail_k_idx_slab[lid]
        assert tk is not None and tv is not None and tki is not None

        tk[sid, cur_t : cur_t + m_tok] = (
            k[0].permute(1, 0, 2).to(device=self.device, dtype=self.dtype)
        )
        tv[sid, cur_t : cur_t + m_tok] = (
            v[0].permute(1, 0, 2).to(device=self.device, dtype=self.dtype)
        )
        k_idx_use = self._default_indexer_keys(k) if k_idx is None else k_idx
        if (
            k_idx_use.ndim == 4
            and k_idx_use.shape[1] == self.h_idx_k
            and k_idx_use.shape[2] == m_tok
            and self.h_idx_k != m_tok
        ):
            k_idx_use = k_idx_use.permute(0, 2, 1, 3)
        tki[sid, cur_t : cur_t + m_tok] = k_idx_use[0].to(
            device=self.device, dtype=self.summary_dtype
        )
        self._tail_layer_len[lid][sid] = cur_t + m_tok
        return self._tail_layer_len[lid][sid]

    def rollback_tail_slab(self, seq_id: int = 0) -> int:
        """O(1) rollback of uncommitted speculative draft KV with zero pinned-RAM writes."""
        sid = int(seq_id)
        for li in range(self.num_layers):
            self._tail_layer_len[li][sid] = 0
        self._tail_base_pos[sid] = -1
        return self._host_seq_lens[sid]

    def commit_tail_slab(
        self,
        n_accept: int | None = None,
        *,
        seq_id: int = 0,
    ) -> int:
        """Commit the first ``n_accept`` tokens from the GPU tail slab into persistent R4KV."""
        sid = int(seq_id)
        avail = self.tail_slab_len(seq_id=sid)
        take = avail if n_accept is None else max(0, min(int(n_accept), avail))
        base_pos = (
            self._tail_base_pos[sid]
            if self._tail_base_pos[sid] >= 0
            else self._host_seq_lens[sid]
        )
        if take > 0:
            for li in range(self.num_layers):
                if self._tail_layer_len[li][sid] < take:
                    continue
                tk = self._tail_k[li]
                tv = self._tail_v[li]
                tki = self._tail_k_idx_slab[li]
                if tk is None or tv is None:
                    continue
                k_acc = tk[sid, :take].permute(1, 0, 2).unsqueeze(0).contiguous()
                v_acc = tv[sid, :take].permute(1, 0, 2).unsqueeze(0).contiguous()
                k_idx_acc = tki[sid, :take].unsqueeze(0).contiguous() if tki is not None else None
                self.write_range(
                    li,
                    k_acc,
                    v_acc,
                    start_pos=base_pos,
                    seq_id=sid,
                    k_idx=k_idx_acc,
                )
        for li in range(self.num_layers):
            self._tail_layer_len[li][sid] = 0
        self._tail_base_pos[sid] = -1
        return self._host_seq_lens[sid]

    def draft_attend_tight_topk(
        self,
        layer_idx: int,
        q: torch.Tensor,
        q_idx: torch.Tensor | None = None,
        *,
        draft_topk_pages: int = 8,
        scaling: float | None = None,
        seq_id: int = 0,
        q_pos: torch.Tensor | None = None,
        attn_gate: torch.Tensor | None = None,
        k_new: torch.Tensor | None = None,
        v_new: torch.Tensor | None = None,
        k_idx_new: torch.Tensor | None = None,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
    ) -> torch.Tensor:
        """Mode 3B tight-TopK VRAM-only sparse KV draft attention + GPU uncommitted tail slab.

        Attends strictly over at most ``draft_topk_pages`` VRAM-resident summary pages plus
        the GPU-local uncommitted tail slab with ZERO pinned-RAM transfers during drafting.
        Full target verification continues to use unmodified ``attend_sparse`` (100% lossless).
        """
        lid = int(layer_idx)
        sid = int(seq_id)
        if k_new is not None and v_new is not None:
            self.write_tail_slab(lid, k_new, v_new, seq_id=sid, k_idx=k_idx_new)

        was_3d = q.ndim == 3
        q4 = q.unsqueeze(2) if was_3d else q
        bsz, h_q, m_q, _d = q4.shape
        if bsz != 1:
            raise ValueError(f"draft_attend_tight_topk currently expects B=1, got B={bsz}")
        eff_scale = (1.0 / math.sqrt(float(self.head_dim))) if scaling is None else float(scaling)
        k_pages = max(1, int(draft_topk_pages))

        s_committed = self._host_seq_lens[sid]
        t_len = int(self._tail_layer_len[lid][sid])
        base_pos = self._tail_base_pos[sid] if self._tail_base_pos[sid] >= 0 else s_committed

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []

        if s_committed > 0:
            n_valid = (s_committed + self.page_size - 1) // self.page_size
            chosen_lblks: list[int] = []
            if self.kv_tier == "vram":
                if q_idx is not None:
                    n_s = min(self.n_sink_blocks, k_pages)
                    n_l = min(self.n_local_blocks, max(0, k_pages - n_s))
                    sel_idx, _ = self.select_blocks(
                        layer_idx=lid,
                        q_idx=q_idx,
                        seq_id=sid,
                        top_k_blocks=k_pages,
                        n_sink_blocks=n_s,
                        n_local_blocks=n_l,
                        idx_weights=idx_weights,
                        idx_scale=idx_scale,
                        relu_scores=relu_scores,
                        q_pos=q_pos,
                    )
                    uniq = sorted(
                        {
                            int(b)
                            for b in sel_idx[0].detach().cpu().reshape(-1).tolist()
                            if 0 <= int(b) < n_valid
                        }
                    )
                    chosen_lblks = uniq[:k_pages]
                else:
                    if n_valid <= k_pages:
                        chosen_lblks = list(range(n_valid))
                    else:
                        n_s = min(self.n_sink_blocks, k_pages)
                        n_l = k_pages - n_s
                        chosen_lblks = sorted(
                            set(range(n_s)) | set(range(max(n_s, n_valid - n_l), n_valid))
                        )

                if chosen_lblks:
                    phys_ids = [self._seq_blocks[sid][lb] for lb in chosen_lblks]
                    idx_t = torch.tensor(phys_ids, dtype=torch.long, device=self.device)
                    kp = self.k_pool_packed[lid].index_select(0, idx_t)
                    ks = self.k_pool_scales[lid].index_select(0, idx_t)
                    vp = self.v_pool_packed[lid].index_select(0, idx_t)
                    vs = self.v_pool_scales[lid].index_select(0, idx_t)
                    k_dec = _r4_dequantize_unpack_torch(kp, ks, self.k_bits, self.head_dim, self.padded_dim)
                    v_dec = _r4_dequantize_unpack_torch(vp, vs, self.v_bits, self.head_dim, self.padded_dim)
            else:
                # kv_tier == "pinned_ram": strictly read ONLY VRAM-resident mirrored pages (0 host DMA!).
                mirror_map = self._vram_mirror[lid]
                avail_lblks = sorted(
                    lb for (s_k, lb) in mirror_map.keys() if s_k == sid and 0 <= lb < n_valid
                )
                if len(avail_lblks) <= k_pages:
                    chosen_lblks = avail_lblks
                else:
                    n_s = min(self.n_sink_blocks, k_pages)
                    sink_sel = [lb for lb in avail_lblks if lb < n_s][:n_s]
                    rem_pool = [lb for lb in avail_lblks if lb not in sink_sel]
                    rem_k = k_pages - len(sink_sel)
                    if q_idx is not None and rem_k > 0 and rem_pool:
                        q_idx_f = q_idx.to(device=self.device, dtype=torch.float32)
                        if q_idx_f.ndim == 3:
                            q_idx_f = q_idx_f.unsqueeze(1)
                        q_vec = q_idx_f[0, -1]  # [H_idx_q, D_idx]
                        rem_t = torch.tensor(rem_pool, dtype=torch.long, device=self.device)
                        k_sum_sub = (
                            self.k_blk_summary[lid][sid]
                            .index_select(0, rem_t)
                            .to(torch.float32)
                        )  # [R, H_idx_k, D_idx]
                        h_q_idx = int(q_vec.shape[0])
                        k_sum_rep = k_sum_sub.repeat_interleave(
                            max(1, h_q_idx // self.h_idx_k), dim=1
                        )[:, :h_q_idx, :]
                        sc = torch.einsum("hd,rhd->rh", q_vec, k_sum_rep)
                        if relu_scores:
                            sc = torch.relu(sc)
                        blk_scores = sc.sum(dim=-1).detach().cpu().tolist()
                        ranked = [
                            lb
                            for _, lb in sorted(
                                zip(blk_scores, rem_pool),
                                key=lambda p: (-p[0], -p[1]),
                            )
                        ]
                        chosen_lblks = sorted(sink_sel + ranked[:rem_k])
                    else:
                        chosen_lblks = sorted(sink_sel + rem_pool[-rem_k:])

                if chosen_lblks:
                    kp = torch.stack([mirror_map[(sid, lb)][0] for lb in chosen_lblks], dim=0)
                    ks = torch.stack([mirror_map[(sid, lb)][1] for lb in chosen_lblks], dim=0)
                    vp = torch.stack([mirror_map[(sid, lb)][2] for lb in chosen_lblks], dim=0)
                    vs = torch.stack([mirror_map[(sid, lb)][3] for lb in chosen_lblks], dim=0)
                    k_dec = _r4_dequantize_unpack_torch(kp, ks, self.k_bits, self.head_dim, self.padded_dim)
                    v_dec = _r4_dequantize_unpack_torch(vp, vs, self.v_bits, self.head_dim, self.padded_dim)

            if chosen_lblks:
                # k_dec, v_dec: [N_blk, H_kv, page_size, D] -> [1, H_kv, N_blk*page_size, D]
                n_b = len(chosen_lblks)
                k_flat = k_dec.permute(1, 0, 2, 3).reshape(1, self.n_kv_heads, n_b * self.page_size, self.head_dim)
                v_flat = v_dec.permute(1, 0, 2, 3).reshape(1, self.n_kv_heads, n_b * self.page_size, self.head_dim)
                pos_list = [
                    lb * self.page_size + off
                    for lb in chosen_lblks
                    for off in range(self.page_size)
                ]
                pos_t = torch.tensor(pos_list, dtype=torch.int64, device=self.device)
                valid_tok = pos_t < s_committed
                k_parts.append(k_flat[:, :, valid_tok, :].to(torch.float32))
                v_parts.append(v_flat[:, :, valid_tok, :].to(torch.float32))
                pos_parts.append(pos_t[valid_tok])

        if t_len > 0:
            tk = self._tail_k[lid]
            tv = self._tail_v[lid]
            assert tk is not None and tv is not None
            k_parts.append(tk[sid, :t_len].permute(1, 0, 2).unsqueeze(0).to(torch.float32))
            v_parts.append(tv[sid, :t_len].permute(1, 0, 2).unsqueeze(0).to(torch.float32))
            pos_parts.append(
                torch.arange(base_pos, base_pos + t_len, dtype=torch.int64, device=self.device)
            )

        self.draft_tight_topk_calls += 1

        if not k_parts:
            out_zero = torch.zeros_like(q4, device=self.device)
            return out_zero.squeeze(2) if was_3d else out_zero

        k_cat = torch.cat(k_parts, dim=2)
        v_cat = torch.cat(v_parts, dim=2)
        key_pos = torch.cat(pos_parts, dim=0)

        q_f32 = q4.to(device=self.device, dtype=torch.float32)
        rep = max(1, h_q // self.n_kv_heads)
        k_rep = k_cat.repeat_interleave(rep, dim=1)
        v_rep = v_cat.repeat_interleave(rep, dim=1)

        total_end = (base_pos + t_len) if t_len > 0 else s_committed
        if q_pos is not None:
            qp = q_pos.reshape(-1)[:m_q].to(device=self.device, dtype=torch.int64)
        else:
            qp = torch.arange(total_end - m_q, total_end, dtype=torch.int64, device=self.device)

        causal_mask = key_pos.unsqueeze(0) <= qp.unsqueeze(1)  # [M_q, N_tok]
        scores = torch.matmul(q_f32, k_rep.transpose(-2, -1)) * eff_scale
        scores = scores.masked_fill(~causal_mask.view(1, 1, m_q, -1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        out = torch.matmul(weights, v_rep)

        if attn_gate is not None:
            g = attn_gate.to(device=self.device, dtype=torch.float32)
            if g.numel() == out.numel():
                g = g.reshape_as(out)
            else:
                g = g.reshape(*out.shape[:-1], 1)
            out = out * torch.sigmoid(g)

        out = out.to(dtype=q.dtype)
        return out.squeeze(2) if was_3d else out

    def bytes_per_token(self) -> float:
        kv_bytes = self.n_kv_heads * (self.k_bpt + self.v_bpt + 2 * self.n_groups * 2)
        sum_bytes = (self.h_idx_k * self.d_idx * self.summary_dtype.itemsize) / float(self.page_size)
        return float(kv_bytes) + sum_bytes

    def estimated_step_read_bytes(self) -> int:
        kv_per_tok = self.n_kv_heads * (self.k_bpt + self.v_bpt + 2 * self.n_groups * 2)
        attended_toks = self.top_k_blocks * self.page_size
        return int(self.num_layers * attended_toks * kv_per_tok)

    def memory_stats(self) -> dict[str, Any]:
        pool_bytes = self.num_layers * (
            self.k_pool_packed[0].numel() * self.k_pool_packed[0].element_size()
            + self.k_pool_scales[0].numel() * self.k_pool_scales[0].element_size()
            + self.v_pool_packed[0].numel() * self.v_pool_packed[0].element_size()
            + self.v_pool_scales[0].numel() * self.v_pool_scales[0].element_size()
        )
        summary_bytes = self.num_layers * (
            self.k_blk_summary[0].numel() * self.k_blk_summary[0].element_size()
        )
        staging_bytes = 0
        if self._stage_k_packed is not None:
            staging_bytes = (
                self._stage_k_packed.numel() * self._stage_k_packed.element_size()
                + self._stage_k_scales.numel() * self._stage_k_scales.element_size()
                + self._stage_v_packed.numel() * self._stage_v_packed.element_size()
                + self._stage_v_scales.numel() * self._stage_v_scales.element_size()
            )
        vram_bytes = (
            pool_bytes + summary_bytes
            if self.kv_tier == "vram"
            else summary_bytes + staging_bytes
        )
        host_ram_bytes = pool_bytes if self.kv_tier == "pinned_ram" else 0
        return {
            "kv_tier": self.kv_tier,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
            "page_size": self.page_size,
            "top_k_blocks": self.top_k_blocks,
            "bytes_per_token": self.bytes_per_token(),
            "estimated_step_read_bytes": self.estimated_step_read_bytes(),
            "vram_bytes": vram_bytes,
            "host_ram_bytes": host_ram_bytes,
            "staging_bytes": staging_bytes,
            "last_staged_block_count": self.last_staged_block_count,
            "last_staged_bytes": self.last_staged_bytes,
            "tail_slab_len": self.tail_slab_len(seq_id=0),
            "draft_tight_topk_calls": self.draft_tight_topk_calls,
            "draft_pinned_ram_transfers": self.draft_pinned_ram_transfers,
        }


_VALID_MLA_QUANT_MODES = frozenset({"fp4", "raq_2p5b"})
_DUAL2P5_FP4_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_DUAL2P5_2B_LUT = (-1.5, -0.5, 0.5, 1.5)


def _align_high_channels(d_c: int, high_ratio: float, group_size: int) -> int:
    if not math.isfinite(high_ratio) or high_ratio < 0.0 or high_ratio > 1.0:
        raise ValueError(f"high_ratio must be in [0.0, 1.0], got {high_ratio}")
    if d_c % group_size != 0:
        raise ValueError(f"d_c={d_c} must be divisible by group_size={group_size}")
    raw = int(round(d_c * float(high_ratio)))
    aligned = (raw // group_size) * group_size
    if aligned == 0 and high_ratio > 0.0 and d_c >= group_size:
        aligned = group_size
    return max(0, min(d_c, aligned))


def compute_raq_mla_dual_role_transform(
    c_kv_calib: torch.Tensor,
    *,
    high_ratio: float = 0.25,
    group_size: int = 16,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute offline-fusible RAQ-MLA / QuantMLA dual-role latent transform A_c and A_c^-1.

    Ranks latent channels by calibration outlier/RMS energy, permutes the top
    ``high_channels`` (default 25%, quantized at 4-bit E2M1) ahead of the remaining
    low-precision channels (quantized at 2-bit symmetric, yielding 2.50 bpe), and
    applies invertible per-channel RMS whitening ``A_c = P @ diag(s)`` with exact
    inverse ``A_c_inv = diag(1/s) @ P^T`` so ``W_UK`` and ``W_UV`` absorb ``A_c_inv``
    offline with zero online rotation overhead.

    Args:
        c_kv_calib: Calibration latent activations of shape ``[..., D_c]``.
        high_ratio: Fraction of channels assigned to 4-bit E2M1 (default 0.25 -> 2.50 bpe).
        group_size: Quantization group size (16 or 32) for channel-count alignment.
        eps: Numerical floor for RMS whitening scales.

    Returns:
        Dict with ``A_c`` (``[D_c, D_c]``), ``A_c_inv`` (``[D_c, D_c]``),
        ``perm`` (``[D_c]``), ``channel_scales`` (``[D_c]``),
        ``high_channels`` (int), and ``effective_bpe`` (float).
    """
    if c_kv_calib.ndim < 2:
        raise ValueError(f"c_kv_calib must be at least 2D [..., D_c], got {tuple(c_kv_calib.shape)}")
    if group_size not in (16, 32):
        raise ValueError(f"group_size must be 16 or 32, got {group_size}")
    x = c_kv_calib.detach().reshape(-1, c_kv_calib.shape[-1]).to(torch.float32)
    d_c = int(x.shape[-1])
    high_channels = _align_high_channels(d_c, high_ratio, group_size)

    # Channel importance: RMS energy + peak outlier weighting.
    rms = torch.sqrt(torch.mean(x * x, dim=0) + float(eps))
    peak = torch.amax(torch.abs(x), dim=0)
    importance = rms + 0.25 * peak
    perm = torch.argsort(importance, descending=True)

    # Per-channel whitening scale on original channels so transformed channels have ~unit RMS.
    # For row-vector latent c_kv: c_tilde = c_kv @ A_c, where A_c[:, j] = e_{perm[j]} * inv_rms[perm[j]].
    inv_rms = (1.0 / torch.clamp(rms, min=float(eps))).to(torch.float32)
    eye = torch.eye(d_c, dtype=torch.float32, device=x.device)
    a_c = eye.index_select(1, perm) * inv_rms.index_select(0, perm).unsqueeze(0)
    # Exact inverse: A_c @ A_c_inv = I.
    a_c_inv = eye.index_select(0, perm) * rms.index_select(0, perm).unsqueeze(1)
    effective_bpe = (4.0 * high_channels + 2.0 * (d_c - high_channels)) / float(d_c)

    return {
        "A_c": a_c,
        "A_c_inv": a_c_inv,
        "perm": perm,
        "channel_scales": inv_rms,
        "high_channels": int(high_channels),
        "effective_bpe": float(effective_bpe),
    }


def fuse_raq_mla_weights(
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    a_c_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline-fold A_c^-1 into MLA absorbed projection weights W_UK and W_UV.

    Given ``c_tilde = c_kv @ A_c`` (row vectors):
      - Absorbed key score: ``q_nope @ c_kv^T = (q_nope @ A_c_inv^T) @ c_tilde^T``.
        Since ``q_nope = h_q @ W_UK`` with ``W_UK`` having last dim ``D_c`` (e.g.
        ``[..., D_c]``), folding ``W_UK_fused = W_UK @ A_c_inv^T`` produces
        ``q_nope_fused = h_q @ W_UK_fused = q_nope @ A_c_inv^T`` with zero online rotation.
      - Absorbed value projection: ``(p @ c_kv) @ W_UV = (p @ c_tilde) @ (A_c_inv @ W_UV)``
        when ``W_UV`` has input dim ``D_c`` on axis ``-2`` (``[..., D_c, D_out]``),
        or ``W_UV @ A_c_inv^T`` when ``W_UV`` is stored in ``nn.Linear`` layout
        ``[D_out, D_c]`` (last dim == ``D_c`` and ``D_out != D_c``).

    Args:
        w_uk: Key up-projection weight with last dimension ``D_c`` (``[..., D_c]``).
        w_uv: Value up-projection weight with either axis ``-2`` or axis ``-1`` equal to ``D_c``.
        a_c_inv: Inverse latent transform ``[D_c, D_c]`` from
            :func:`compute_raq_mla_dual_role_transform`.

    Returns:
        Tuple ``(w_uk_fused, w_uv_fused)`` preserving input dtypes and shapes.
    """
    d_c = int(a_c_inv.shape[0])
    if a_c_inv.ndim != 2 or a_c_inv.shape != (d_c, d_c):
        raise ValueError(f"a_c_inv must be square [D_c, D_c], got {tuple(a_c_inv.shape)}")
    if int(w_uk.shape[-1]) != d_c:
        raise ValueError(f"w_uk last dim {w_uk.shape[-1]} must match D_c={d_c}")

    inv_f32 = a_c_inv.to(device=w_uk.device, dtype=torch.float32)
    w_uk_fused = torch.matmul(w_uk.to(torch.float32), inv_f32.transpose(0, 1)).to(w_uk.dtype)

    inv_uv = a_c_inv.to(device=w_uv.device, dtype=torch.float32)
    if w_uv.ndim >= 2 and int(w_uv.shape[-2]) == d_c:
        w_uv_fused = torch.matmul(inv_uv, w_uv.to(torch.float32)).to(w_uv.dtype)
    elif int(w_uv.shape[-1]) == d_c:
        w_uv_fused = torch.matmul(w_uv.to(torch.float32), inv_uv.transpose(0, 1)).to(w_uv.dtype)
    else:
        raise ValueError(
            f"w_uv shape {tuple(w_uv.shape)} must have D_c={d_c} on axis -2 or -1"
        )
    return w_uk_fused, w_uv_fused


def _fp4_e2m1_quantize_tensor(x: torch.Tensor) -> torch.Tensor:
    ax = torch.abs(x)
    mag = torch.zeros_like(ax, dtype=torch.uint8)
    mag = torch.where(ax >= 0.25, torch.full_like(mag, 1), mag)
    mag = torch.where(ax >= 0.75, torch.full_like(mag, 2), mag)
    mag = torch.where(ax >= 1.25, torch.full_like(mag, 3), mag)
    mag = torch.where(ax >= 1.75, torch.full_like(mag, 4), mag)
    mag = torch.where(ax >= 2.50, torch.full_like(mag, 5), mag)
    mag = torch.where(ax >= 3.50, torch.full_like(mag, 6), mag)
    mag = torch.where(ax >= 5.00, torch.full_like(mag, 7), mag)
    sign = torch.where((x < 0.0) & (mag > 0), torch.full_like(mag, 8), torch.zeros_like(mag))
    return (sign | mag).to(torch.uint8)


def mla_dual2p5_pack_ref(
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    *,
    high_channels: int,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/GPU reference packer for RAQ-MLA / QuantMLA 2.5-bit dual-role latents.

    Matches ``mla_dual2p5_pack_kernel`` bit-for-bit:
      - First ``high_channels``: 4-bit E2M1 nibbles (2 values per byte).
      - Remaining ``d_c - high_channels``: 2-bit symmetric codes ``{-1.5, -0.5, +0.5, +1.5}``
        (4 values per byte).
      - Per-group FP16 scales of shape ``[..., d_c // group_size]``.
    """
    if group_size not in (16, 32):
        raise ValueError(f"group_size must be 16 or 32, got {group_size}")
    orig_prefix = c_kv.shape[:-1]
    d_c = int(c_kv.shape[-1])
    if d_c % group_size != 0:
        raise ValueError(f"d_c={d_c} must be divisible by group_size={group_size}")
    if high_channels < 0 or high_channels > d_c or (high_channels % group_size) != 0:
        raise ValueError(
            f"high_channels={high_channels} must be in [0, {d_c}] and divisible by {group_size}"
        )

    c_flat = c_kv.reshape(-1, d_c).to(torch.float32)
    n_tok = int(c_flat.shape[0])
    n_groups = d_c // group_size
    high_groups = high_channels // group_size
    low_channels = d_c - high_channels
    low_groups = low_channels // group_size
    c_bpt = (high_channels // 2) + (low_channels // 4)

    packed = torch.zeros((n_tok, c_bpt), dtype=torch.uint8, device=c_kv.device)
    scales = torch.zeros((n_tok, n_groups), dtype=torch.float16, device=c_kv.device)

    if high_channels > 0:
        c_hi = c_flat[:, :high_channels].reshape(n_tok, high_groups, group_size)
        amax_hi = torch.amax(torch.abs(c_hi), dim=-1)
        sc_hi = torch.where(amax_hi > 1e-8, amax_hi / 6.0, torch.zeros_like(amax_hi))
        sc_hi_f16 = sc_hi.to(torch.float16)
        scales[:, :high_groups] = sc_hi_f16
        sc_hi_eff = sc_hi_f16.to(torch.float32)
        inv_hi = torch.where(sc_hi_eff > 1e-8, 1.0 / sc_hi_eff, torch.zeros_like(sc_hi_eff))
        q_hi = _fp4_e2m1_quantize_tensor(c_hi * inv_hi.unsqueeze(-1)).reshape(n_tok, high_channels)
        packed[:, : high_channels // 2] = q_hi[:, 0::2] | (q_hi[:, 1::2] << 4)

    if low_channels > 0:
        c_lo = c_flat[:, high_channels:].reshape(n_tok, low_groups, group_size)
        amax_lo = torch.amax(torch.abs(c_lo), dim=-1)
        sc_lo = torch.where(amax_lo > 1e-8, amax_lo / 1.5, torch.zeros_like(amax_lo))
        sc_lo_f16 = sc_lo.to(torch.float16)
        scales[:, high_groups:] = sc_lo_f16
        sc_lo_eff = sc_lo_f16.to(torch.float32)
        inv_lo = torch.where(sc_lo_eff > 1e-8, 1.0 / sc_lo_eff, torch.zeros_like(sc_lo_eff))
        xn = (c_lo * inv_lo.unsqueeze(-1)).reshape(n_tok, low_channels)
        q_lo = torch.zeros_like(xn, dtype=torch.uint8)
        q_lo = torch.where(xn >= -1.0, torch.full_like(q_lo, 1), q_lo)
        q_lo = torch.where(xn >= 0.0, torch.full_like(q_lo, 2), q_lo)
        q_lo = torch.where(xn >= 1.0, torch.full_like(q_lo, 3), q_lo)
        packed[:, high_channels // 2 :] = (
            q_lo[:, 0::4] | (q_lo[:, 1::4] << 2) | (q_lo[:, 2::4] << 4) | (q_lo[:, 3::4] << 6)
        )

    return (
        packed.reshape(*orig_prefix, c_bpt),
        scales.reshape(*orig_prefix, n_groups),
        k_pe,
    )


def mla_dual2p5_unpack_ref(
    c_packed: torch.Tensor,
    c_scales: torch.Tensor,
    *,
    d_c: int,
    high_channels: int,
    group_size: int = 16,
) -> torch.Tensor:
    """Exact CPU/GPU reference unpacker for RAQ-MLA / QuantMLA 2.5-bit dual-role latents."""
    if group_size not in (16, 32):
        raise ValueError(f"group_size must be 16 or 32, got {group_size}")
    orig_prefix = c_packed.shape[:-1]
    n_groups = d_c // group_size
    high_groups = high_channels // group_size
    low_channels = d_c - high_channels
    low_groups = low_channels // group_size
    c_bpt = (high_channels // 2) + (low_channels // 4)

    p_flat = c_packed.reshape(-1, c_bpt)
    s_flat = c_scales.reshape(-1, n_groups).to(torch.float32)
    n_tok = int(p_flat.shape[0])
    out = torch.zeros((n_tok, d_c), dtype=torch.float32, device=c_packed.device)

    if high_channels > 0:
        lut4 = torch.tensor(_DUAL2P5_FP4_LUT, dtype=torch.float32, device=c_packed.device)
        p_hi = p_flat[:, : high_channels // 2]
        lo_n = (p_hi & 0x0F).to(torch.long)
        hi_n = ((p_hi >> 4) & 0x0F).to(torch.long)
        nibs = torch.stack([lo_n, hi_n], dim=-1).reshape(n_tok, high_groups, group_size)
        out[:, :high_channels] = (lut4[nibs] * s_flat[:, :high_groups].unsqueeze(-1)).reshape(
            n_tok, high_channels
        )

    if low_channels > 0:
        lut2 = torch.tensor(_DUAL2P5_2B_LUT, dtype=torch.float32, device=c_packed.device)
        p_lo = p_flat[:, high_channels // 2 :]
        c0 = (p_lo & 0x03).to(torch.long)
        c1 = ((p_lo >> 2) & 0x03).to(torch.long)
        c2 = ((p_lo >> 4) & 0x03).to(torch.long)
        c3 = ((p_lo >> 6) & 0x03).to(torch.long)
        codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(n_tok, low_groups, group_size)
        out[:, high_channels:] = (lut2[codes] * s_flat[:, high_groups:].unsqueeze(-1)).reshape(
            n_tok, low_channels
        )

    return out.reshape(*orig_prefix, d_c)


def mla_dual2p5_pack(
    c_kv_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    high_channels: int,
    page_size: int = 4,
    group_size: int = 16,
) -> None:
    """Pack c_kv into dual-role 2.5-bit pool using CUDA kernel if available, else PyTorch ref."""
    if c_kv_in.is_cuda and c_pool_packed.is_cuda and cuda_ext.is_available():
        fn = getattr(cuda_ext.get_cuda_ext(), "mate_cuda_mla_dual2p5_pack", None)
        if fn is not None:
            fn(
                c_kv_in,
                k_pe_in,
                c_pool_packed,
                c_pool_scales,
                k_pe_pool,
                slot_mapping,
                int(high_channels),
                int(page_size),
                int(group_size),
            )
            return

    packed, scales, _ = mla_dual2p5_pack_ref(
        c_kv_in, k_pe_in, high_channels=int(high_channels), group_size=int(group_size)
    )
    slots = slot_mapping.reshape(-1).to(torch.long)
    p_flat = packed.reshape(-1, packed.shape[-1]).to(c_pool_packed.device)
    s_flat = scales.reshape(-1, scales.shape[-1]).to(c_pool_scales.device)
    k_flat = k_pe_in.reshape(-1, k_pe_in.shape[-1]).to(device=k_pe_pool.device, dtype=k_pe_pool.dtype)

    cp_view = c_pool_packed.reshape(-1, c_pool_packed.shape[-1])
    cs_view = c_pool_scales.reshape(-1, c_pool_scales.shape[-1])
    kp_view = k_pe_pool.reshape(-1, k_pe_pool.shape[-1])
    cp_view.index_copy_(0, slots.to(cp_view.device), p_flat)
    cs_view.index_copy_(0, slots.to(cs_view.device), s_flat)
    kp_view.index_copy_(0, slots.to(kp_view.device), k_flat)


def mla_dual2p5_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_pool_packed: torch.Tensor,
    c_pool_scales: torch.Tensor,
    k_pe_pool: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    attn_scale: float,
    *,
    high_channels: int,
    csa2_mode: int = CSA2_FULL,
    page_size: int = 4,
    group_size: int = 16,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    block_table: torch.Tensor | None = None,
    logical_blocks: torch.Tensor | None = None,
    cached_block_indices: torch.Tensor | None = None,
    q_idx: torch.Tensor | None = None,
    k_pool_summary: torch.Tensor | None = None,
    q_pe_idx: torch.Tensor | None = None,
    k_pe_summary: torch.Tensor | None = None,
    idx_weights: torch.Tensor | None = None,
    idx_scale: float = -1.0,
    relu_scores: bool = True,
    q_pos: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Absorbed MLA attention over dual-role 2.5-bit packed pool (CUDA op or PyTorch ref)."""
    if q_nope.is_cuda and c_pool_packed.is_cuda and cuda_ext.is_available():
        fn = getattr(cuda_ext.get_cuda_ext(), "mate_cuda_mla_dual2p5_decode", None)
        if fn is not None:
            return fn(
                q_nope,
                q_pe,
                c_pool_packed,
                c_pool_scales,
                k_pe_pool,
                seq_len_tensor,
                float(attn_scale),
                int(high_channels),
                int(csa2_mode),
                int(page_size),
                int(group_size),
                int(top_k_blocks),
                int(n_sink_blocks),
                int(n_local_blocks),
                block_table,
                logical_blocks,
                cached_block_indices,
                q_idx,
                k_pool_summary,
                q_pe_idx,
                k_pe_summary,
                idx_weights,
                float(idx_scale),
                bool(relu_scores),
                None,
                q_pos,
                attn_gate,
                None,
            )

    squeezed_m = q_nope.ndim == 3
    qn = q_nope.unsqueeze(2) if squeezed_m else q_nope
    qp = q_pe.unsqueeze(2) if squeezed_m else q_pe
    bsz, n_q_heads, m_q, d_c = qn.shape

    active_idx = cached_block_indices
    if int(csa2_mode) == CSA2_REINDEX:
        if q_idx is None or k_pool_summary is None:
            raise ValueError("CSA2_REINDEX requires q_idx and k_pool_summary")
        sel_idx, _ = mla_indexpool_select(
            q_idx=q_idx,
            k_pool_summary=k_pool_summary,
            seq_len_tensor=seq_len_tensor,
            page_size=page_size,
            top_k_blocks=top_k_blocks,
            n_sink_blocks=n_sink_blocks,
            n_local_blocks=n_local_blocks,
            q_pe_idx=q_pe_idx,
            k_pe_summary=k_pe_summary,
            idx_weights=idx_weights,
            idx_scale=idx_scale,
            relu_scores=relu_scores,
            out_indices=cached_block_indices,
        )
        active_idx = sel_idx

    c_all = mla_dual2p5_unpack_ref(
        c_pool_packed,
        c_pool_scales,
        d_c=int(d_c),
        high_channels=int(high_channels),
        group_size=int(group_size),
    )
    kpe_all = k_pe_pool.to(torch.float32)
    out = torch.zeros((bsz, n_q_heads, m_q, d_c), dtype=torch.float32, device=qn.device)
    seq_lens_flat = seq_len_tensor.reshape(-1)
    num_blocks = int(c_pool_packed.shape[0])

    for b in range(bsz):
        s_len = int(seq_lens_flat[b if seq_lens_flat.numel() > 1 else 0].item())
        if s_len <= 0:
            continue
        n_valid_blk = (s_len + page_size - 1) // page_size
        bt_b = block_table[b] if block_table is not None else None
        for m in range(m_q):
            qp_m = (
                int(q_pos.reshape(bsz, m_q)[b, m].item())
                if q_pos is not None
                else ((s_len - 1) if m_q == 1 else (s_len - m_q + m))
            )
            if int(csa2_mode) == CSA2_FULL:
                blk_pairs = [
                    (lb, int(bt_b[lb].item()) if bt_b is not None else lb)
                    for lb in range(n_valid_blk)
                ]
            else:
                assert active_idx is not None
                sel_row = active_idx[b, m].tolist()
                blk_pairs = []
                for ki, sid in enumerate(sel_row):
                    if sid < 0:
                        continue
                    if bt_b is not None:
                        if sid < bt_b.shape[-1]:
                            blk_pairs.append((sid, int(bt_b[sid].item())))
                    else:
                        lb = int(logical_blocks[b, m, ki].item()) if logical_blocks is not None else sid
                        blk_pairs.append((lb, sid))

            tok_c: list[torch.Tensor] = []
            tok_kpe: list[torch.Tensor] = []
            for lb, pb in blk_pairs:
                if pb < 0 or pb >= num_blocks or lb < 0:
                    continue
                for off in range(page_size):
                    t = lb * page_size + off
                    if t >= s_len or t > qp_m:
                        continue
                    tok_c.append(c_all[pb, off])
                    tok_kpe.append(kpe_all[pb, off])
            if not tok_c:
                continue
            c_mat = torch.stack(tok_c, dim=0)  # [T, D_c]
            kpe_mat = torch.stack(tok_kpe, dim=0)  # [T, D_rope]
            q_n_m = qn[b, :, m, :].to(torch.float32)  # [H, D_c]
            q_p_m = qp[b, :, m, :].to(torch.float32)  # [H, D_rope]
            logits = (torch.matmul(q_n_m, c_mat.T) + torch.matmul(q_p_m, kpe_mat.T)) * float(attn_scale)
            probs = torch.softmax(logits, dim=-1)
            o_m = torch.matmul(probs, c_mat)
            if attn_gate is not None:
                g = attn_gate.to(torch.float32)
                if g.ndim == 3 and not squeezed_m:
                    g = g.unsqueeze(2)
                elif g.ndim == 3 and squeezed_m:
                    g = g.unsqueeze(2)
                if g.numel() == bsz * n_q_heads * m_q:
                    o_m = o_m * torch.sigmoid(g.reshape(bsz, n_q_heads, m_q)[b, :, m]).unsqueeze(-1)
                else:
                    o_m = o_m * torch.sigmoid(g.reshape(bsz, n_q_heads, m_q, d_c)[b, :, m, :])
            out[b, :, m, :] = o_m

    out = out.to(q_nope.dtype)
    return out.squeeze(2) if squeezed_m else out


class MLALatentFP4Cache:
    """DeepSeek-V4.1 CSA2 (Full/Reindex/Reuse) + FP4 / RAQ-MLA 2.5b MLA latent KV cache.

    Packs 512-dim compressed latent ``c_kv`` in 4-bit E2M1 (default ``quant_mode="fp4"``)
    or offline-fusible dual-role 2.5-bit (``quant_mode="raq_2p5b"``: 25% 4-bit E2M1 +
    75% 2-bit symmetric = 160 B/tok for ``d_c=512``) + FP16 block scales + 64-dim
    ``k_pe``, with cross-layer CSA2 block-index sharing, optional MLI concurrent DSA
    indexing inside CUDA Graphs, and adaptive ``kv_tier in {"vram", "pinned_ram"}``.
    """

    supports_paged: bool = True

    def __init__(
        self,
        num_layers: int,
        d_c: int = 512,
        d_rope: int = 64,
        max_seq_len: int = 4096,
        page_size: int = 4,
        group_size: int = 16,
        top_k_blocks: int = 512,
        n_sink_blocks: int = 4,
        n_local_blocks: int = 32,
        d_pool: int | None = None,
        store_k_pe_summary: bool = False,
        num_blocks: int | None = None,
        max_batch_size: int = 1,
        max_staging_blocks: int | None = None,
        kv_tier: str = "vram",
        device: str | torch.device = "cpu",
        k_pe_dtype: torch.dtype = torch.float16,
        summary_dtype: torch.dtype = torch.float16,
        layer_csa2_modes: Sequence[int] | None = None,
        layer_reuse_source: Sequence[int] | None = None,
        quant_mode: str = "fp4",
        raq_high_ratio: float = 0.25,
        mli_concurrent_indexer: bool = False,
        indexcache_reuse_interval: int = 1,
    ) -> None:
        if kv_tier not in _VALID_TIERS:
            raise ValueError(f"kv_tier must be one of {sorted(_VALID_TIERS)}, got {kv_tier!r}")
        if group_size not in (16, 32):
            raise ValueError(f"group_size must be 16 or 32, got {group_size}")
        if d_c % group_size != 0:
            raise ValueError(f"d_c={d_c} must be divisible by group_size={group_size}")
        if num_layers < 1 or max_seq_len < 1 or page_size < 1 or top_k_blocks < 1:
            raise ValueError("invalid MLALatentFP4Cache geometry")
        qmode = str(quant_mode).strip().lower()
        if qmode not in _VALID_MLA_QUANT_MODES:
            raise ValueError(
                f"quant_mode must be one of {sorted(_VALID_MLA_QUANT_MODES)}, got {quant_mode!r}"
            )
        if int(indexcache_reuse_interval) < 1:
            raise ValueError(
                f"indexcache_reuse_interval must be >= 1, got {indexcache_reuse_interval}"
            )

        self.num_layers = int(num_layers)
        self.d_c = int(d_c)
        self.d_rope = int(d_rope)
        self.max_seq_len = int(max_seq_len)
        self.page_size = int(page_size)
        self.group_size = int(group_size)
        self.n_groups = self.d_c // self.group_size
        self.quant_mode = qmode
        self.raq_high_ratio = float(raq_high_ratio)
        if self.quant_mode == "raq_2p5b":
            self.raq_high_channels = _align_high_channels(
                self.d_c, self.raq_high_ratio, self.group_size
            )
            self.c_bpt = (self.raq_high_channels // 2) + ((self.d_c - self.raq_high_channels) // 4)
        else:
            self.raq_high_channels = self.d_c
            self.c_bpt = self.d_c // 2
        self.mli_concurrent_indexer = bool(mli_concurrent_indexer)
        self.indexcache_reuse_interval = int(indexcache_reuse_interval)
        self.top_k_blocks = int(top_k_blocks)
        self.n_sink_blocks = int(n_sink_blocks)
        self.n_local_blocks = int(n_local_blocks)
        self.d_pool = int(d_c if d_pool is None else d_pool)
        self.store_k_pe_summary = bool(store_k_pe_summary)
        self.max_batch_size = int(max_batch_size)
        self.kv_tier = kv_tier
        self.device = torch.device(device)
        self.k_pe_dtype = k_pe_dtype
        self.summary_dtype = summary_dtype

        self.max_blocks_per_seq = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.num_blocks = (
            int(num_blocks)
            if num_blocks is not None
            else self.max_batch_size * self.max_blocks_per_seq
        )
        self.seq_len = 0

        if layer_csa2_modes is None:
            self.layer_csa2_modes = [CSA2_REINDEX] * self.num_layers
        else:
            if len(layer_csa2_modes) != self.num_layers:
                raise ValueError("layer_csa2_modes length mismatch")
            self.layer_csa2_modes = [int(m) for m in layer_csa2_modes]
        self.layer_reuse_source = _compute_csa2_reuse_sources(
            self.num_layers, self.layer_csa2_modes, layer_reuse_source
        )

        # Physical FP4 / RAQ-2.5b MLA page pools (VRAM or pinned Host-RAM)
        self.c_pool_packed: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.page_size, self.c_bpt),
                torch.uint8,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]
        self.c_pool_scales: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.page_size, self.n_groups),
                torch.float16,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]
        self.k_pe_pool: list[torch.Tensor] = [
            _alloc_pool_tensor(
                (self.num_blocks, self.page_size, self.d_rope),
                self.k_pe_dtype,
                self.device,
                self.kv_tier,
            )
            for _ in range(self.num_layers)
        ]

        # Pooled latent block summaries on compute device
        self.k_pool_summary: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq, self.d_pool),
                dtype=self.summary_dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.k_pe_summary: list[torch.Tensor] = (
            [
                torch.zeros(
                    (self.max_batch_size, self.max_blocks_per_seq, self.d_rope),
                    dtype=self.summary_dtype,
                    device=self.device,
                )
                for _ in range(self.num_layers)
            ]
            if self.store_k_pe_summary
            else []
        )
        self._blk_tok_counts: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq),
                dtype=torch.int32,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        self.block_table = torch.full(
            (self.max_batch_size, self.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.seq_lens = torch.zeros(
            (self.max_batch_size,), dtype=torch.int32, device=self.device
        )
        self._host_seq_lens: list[int] = [0] * self.max_batch_size
        self._zero_slot_t = torch.zeros(
            (1,), dtype=torch.int32, device=self.c_pool_packed[0].device
        )
        self._seq_blocks: list[list[int]] = [[] for _ in range(self.max_batch_size)]
        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self.cached_block_indices: list[torch.Tensor | None] = [None] * self.num_layers
        self._m1_cached_block_indices: list[torch.Tensor] = [
            torch.full((1, 1, self.top_k_blocks), -1, dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._mli_stream: Any = None
        self._mli_fork_ev: Any = None
        self._mli_join_ev: Any = None
        self._mli_pending_indices: list[torch.Tensor | None] = [None] * self.num_layers
        self._mli_step_counters: list[int] = [0] * self.num_layers
        self.mli_indexer_reuses: int = 0
        self.mli_indexer_launches: int = 0
        if self.mli_concurrent_indexer and self.device.type == "cuda" and torch.cuda.is_available():
            self._mli_stream = torch.cuda.Stream(device=self.device)
            self._mli_fork_ev = torch.cuda.Event()
            self._mli_join_ev = torch.cuda.Event()

        # Staging slab + async CUDA DMA stream for kv_tier="pinned_ram"
        self.max_staging_blocks = int(
            max_staging_blocks
            if max_staging_blocks is not None
            else max(self.top_k_blocks, self.max_batch_size * self.top_k_blocks)
        )
        self._dma_stream: Any = None
        self._stage_c_packed: torch.Tensor | None = None
        self._stage_c_scales: torch.Tensor | None = None
        self._stage_k_pe: torch.Tensor | None = None
        self._host_stage_c_packed: torch.Tensor | None = None
        self._host_stage_c_scales: torch.Tensor | None = None
        self._host_stage_k_pe: torch.Tensor | None = None
        if self.kv_tier == "pinned_ram":
            self._init_staging_slab(self.max_staging_blocks)
            if self.device.type == "cuda":
                self._dma_stream = torch.cuda.Stream(device=self.device)

        self.supports_cuda_graph: bool = bool(
            self.device.type == "cuda" and self.kv_tier == "vram" and has_sparse_kv_ops()
        )
        self.last_staged_block_count: int = 0
        self.last_staged_bytes: int = 0
        # Exact per-slot pool/PE summaries and host validity bitmask for trailing blocks so
        # speculative crop/overwrite recomputes partial-page summaries with zero GPU->CPU sync.
        self._tail_pool_sum: dict[
            tuple[int, int, int], tuple[torch.Tensor, torch.Tensor | None, int]
        ] = {}

    def _init_staging_slab(self, cap_blocks: int) -> None:
        self.max_staging_blocks = int(cap_blocks)
        self._stage_c_packed = torch.zeros(
            (cap_blocks, self.page_size, self.c_bpt), dtype=torch.uint8, device=self.device
        )
        self._stage_c_scales = torch.zeros(
            (cap_blocks, self.page_size, self.n_groups), dtype=torch.float16, device=self.device
        )
        self._stage_k_pe = torch.zeros(
            (cap_blocks, self.page_size, self.d_rope), dtype=self.k_pe_dtype, device=self.device
        )
        self._host_stage_c_packed = _alloc_pinned_host(
            (cap_blocks, self.page_size, self.c_bpt), torch.uint8
        )
        self._host_stage_c_scales = _alloc_pinned_host(
            (cap_blocks, self.page_size, self.n_groups), torch.float16
        )
        self._host_stage_k_pe = _alloc_pinned_host(
            (cap_blocks, self.page_size, self.d_rope), self.k_pe_dtype
        )

    def _ensure_staging_capacity(self, needed_blocks: int) -> None:
        if needed_blocks > self.max_staging_blocks:
            self._init_staging_slab(needed_blocks)

    def csa2_mode_for_layer(self, layer_idx: int) -> int:
        return self.layer_csa2_modes[layer_idx]

    def reuse_source_for_layer(self, layer_idx: int) -> int:
        return self.layer_reuse_source[layer_idx]

    def ensure_blocks(self, seq_id: int, num_tokens: int) -> None:
        if seq_id < 0 or seq_id >= self.max_batch_size:
            raise ValueError(f"seq_id={seq_id} out of range [0, {self.max_batch_size})")
        if num_tokens < 0 or num_tokens > self.max_seq_len:
            raise ValueError(f"num_tokens={num_tokens} exceeds max_seq_len={self.max_seq_len}")
        needed = (int(num_tokens) + self.page_size - 1) // self.page_size
        cur = self._seq_blocks[seq_id]
        if needed <= len(cur):
            return
        delta = needed - len(cur)
        if len(self._free_blocks) < delta:
            raise RuntimeError(
                f"MLALatentFP4Cache out of blocks: requested {delta}, free {len(self._free_blocks)}"
            )
        new_ids = [self._free_blocks.pop() for _ in range(delta)]
        start_idx = len(cur)
        cur.extend(new_ids)
        if delta == 1:
            self.block_table[seq_id, start_idx] = new_ids[0]
        else:
            self.block_table[seq_id, start_idx:needed] = torch.tensor(
                new_ids, dtype=torch.int32, device=self.device
            )

    def reset(self) -> None:
        for seq_id in range(self.max_batch_size):
            if self._seq_blocks[seq_id]:
                self._free_blocks.extend(reversed(self._seq_blocks[seq_id]))
                self._seq_blocks[seq_id].clear()
            self._host_seq_lens[seq_id] = 0
        self.block_table.fill_(-1)
        self.seq_lens.zero_()
        self.seq_len = 0
        for idx in range(self.num_layers):
            self.k_pool_summary[idx].zero_()
            if self.store_k_pe_summary:
                self.k_pe_summary[idx].zero_()
            self._blk_tok_counts[idx].zero_()
            self.cached_block_indices[idx] = None
            self._m1_cached_block_indices[idx].fill_(-1)
        self.last_staged_block_count = 0
        self.last_staged_bytes = 0
        self._tail_pool_sum.clear()

    def sync_host_seq_len(self, new_len: int, seq_id: int = 0) -> None:
        """Update host-side sequence length mirrors after CUDA Graph replay with zero GPU sync."""
        nl = max(0, min(int(new_len), self.max_seq_len))
        if nl > self._host_seq_lens[seq_id]:
            self._host_seq_lens[seq_id] = nl
        if seq_id == 0 and nl > self.seq_len:
            self.seq_len = nl

    def crop(self, new_len: int, seq_id: int = 0) -> None:
        cur_len = self._host_seq_lens[seq_id]
        target = (
            max(0, cur_len - abs(int(new_len)))
            if new_len < 0
            else max(0, min(cur_len, int(new_len)))
        )
        self._host_seq_lens[seq_id] = target
        self.seq_lens[seq_id] = target
        keep_blocks = (target + self.page_size - 1) // self.page_size
        cur = self._seq_blocks[seq_id]
        if len(cur) > keep_blocks:
            released = cur[keep_blocks:]
            del cur[keep_blocks:]
            self.block_table[seq_id, keep_blocks : keep_blocks + len(released)] = -1
            self._free_blocks.extend(reversed(released))
        partial_rem = target % self.page_size
        partial_blk = target // self.page_size
        keep_mask = (1 << partial_rem) - 1
        for idx in range(self.num_layers):
            if keep_blocks < self.max_blocks_per_seq:
                self.k_pool_summary[idx][seq_id, keep_blocks:].zero_()
                if self.store_k_pe_summary:
                    self.k_pe_summary[idx][seq_id, keep_blocks:].zero_()
                self._blk_tok_counts[idx][seq_id, keep_blocks:].zero_()
            stale_keys = [
                k for k in self._tail_pool_sum
                if k[0] == idx and k[1] == seq_id and k[2] >= keep_blocks
            ]
            for k in stale_keys:
                del self._tail_pool_sum[k]
            if partial_rem > 0:
                key = (idx, seq_id, partial_blk)
                entry = self._tail_pool_sum.get(key)
                if entry is not None:
                    ks_buf, pe_buf, valid_mask = entry
                    valid_mask &= keep_mask
                    ks_buf[partial_rem:].zero_()
                    if pe_buf is not None:
                        pe_buf[partial_rem:].zero_()
                    self._tail_pool_sum[key] = (ks_buf, pe_buf, valid_mask)
                    cnt = valid_mask.bit_count()
                    if cnt > 0:
                        self.k_pool_summary[idx][seq_id, partial_blk] = (
                            ks_buf.sum(dim=0) / float(cnt)
                        ).to(self.summary_dtype)
                        if self.store_k_pe_summary and pe_buf is not None:
                            self.k_pe_summary[idx][seq_id, partial_blk] = (
                                pe_buf.sum(dim=0) / float(cnt)
                            ).to(self.summary_dtype)
                    else:
                        self.k_pool_summary[idx][seq_id, partial_blk].zero_()
                        if self.store_k_pe_summary:
                            self.k_pe_summary[idx][seq_id, partial_blk].zero_()
                    self._blk_tok_counts[idx][seq_id, partial_blk] = cnt
        if seq_id == 0:
            self.seq_len = target

    def _update_pool_summaries(
        self,
        layer_idx: int,
        k_sum_tok: torch.Tensor,
        k_pe_tok: torch.Tensor,
        start_pos: int,
        seq_id: int,
    ) -> None:
        m_tok = int(k_sum_tok.shape[0])
        if m_tok == 0:
            return
        ks_f = k_sum_tok.to(device=self.device, dtype=torch.float32)
        kpe_f = k_pe_tok.to(device=self.device, dtype=torch.float32) if self.store_k_pe_summary else None
        summary = self.k_pool_summary[layer_idx][seq_id]
        pe_summary = self.k_pe_summary[layer_idx][seq_id] if self.store_k_pe_summary else None
        ps = self.page_size
        end_pos = start_pos + m_tok
        first_blk = start_pos // ps
        last_blk = (end_pos - 1) // ps
        evict_before = last_blk - 4

        blk_counts = self._blk_tok_counts[layer_idx][seq_id]
        if m_tok == 1:
            ub = first_blk
            s_off = start_pos - ub * ps
            key = (layer_idx, seq_id, ub)
            entry = self._tail_pool_sum.get(key)
            if entry is None:
                ks_buf = torch.zeros(
                    (ps, self.d_pool), dtype=torch.float32, device=self.device
                )
                pe_buf = (
                    torch.zeros((ps, self.d_rope), dtype=torch.float32, device=self.device)
                    if self.store_k_pe_summary
                    else None
                )
                valid_mask = 0
            else:
                ks_buf, pe_buf, valid_mask = entry
            ks_buf[s_off] = ks_f[0]
            if pe_buf is not None and kpe_f is not None:
                pe_buf[s_off] = kpe_f[0]
            valid_mask |= 1 << s_off
            self._tail_pool_sum[key] = (ks_buf, pe_buf, valid_mask)
            cnt = valid_mask.bit_count()
            if cnt == 1:
                summary[ub] = ks_f[0].to(self.summary_dtype)
                if pe_summary is not None and kpe_f is not None:
                    pe_summary[ub] = kpe_f[0].to(self.summary_dtype)
            else:
                summary[ub] = (ks_buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
                if pe_summary is not None and pe_buf is not None:
                    pe_summary[ub] = (pe_buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
            blk_counts[ub] = cnt
        else:
            for ub in range(first_blk, last_blk + 1):
                blk_lo = ub * ps
                tok_lo = start_pos if start_pos > blk_lo else blk_lo
                blk_hi = blk_lo + ps
                tok_hi = end_pos if end_pos < blk_hi else blk_hi
                s_lo = tok_lo - blk_lo
                s_hi = tok_hi - blk_lo
                src_lo = tok_lo - start_pos
                src_hi = tok_hi - start_pos

                if s_lo == 0 and s_hi == ps and ub < evict_before:
                    summary[ub] = (ks_f[src_lo:src_hi].sum(dim=0) / float(ps)).to(
                        self.summary_dtype
                    )
                    if pe_summary is not None and kpe_f is not None:
                        pe_summary[ub] = (kpe_f[src_lo:src_hi].sum(dim=0) / float(ps)).to(
                            self.summary_dtype
                        )
                    blk_counts[ub] = ps
                    continue

                key = (layer_idx, seq_id, ub)
                entry = self._tail_pool_sum.get(key)
                if entry is None:
                    ks_buf = torch.zeros(
                        (ps, self.d_pool), dtype=torch.float32, device=self.device
                    )
                    pe_buf = (
                        torch.zeros((ps, self.d_rope), dtype=torch.float32, device=self.device)
                        if self.store_k_pe_summary
                        else None
                    )
                    valid_mask = 0
                else:
                    ks_buf, pe_buf, valid_mask = entry
                ks_buf[s_lo:s_hi] = ks_f[src_lo:src_hi]
                if pe_buf is not None and kpe_f is not None:
                    pe_buf[s_lo:s_hi] = kpe_f[src_lo:src_hi]
                valid_mask |= ((1 << (s_hi - s_lo)) - 1) << s_lo
                self._tail_pool_sum[key] = (ks_buf, pe_buf, valid_mask)
                cnt = valid_mask.bit_count()
                if cnt == 1 and (s_hi - s_lo) == 1:
                    summary[ub] = ks_f[src_lo].to(self.summary_dtype)
                    if pe_summary is not None and kpe_f is not None:
                        pe_summary[ub] = kpe_f[src_lo].to(self.summary_dtype)
                else:
                    summary[ub] = (ks_buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
                    if pe_summary is not None and pe_buf is not None:
                        pe_summary[ub] = (pe_buf.sum(dim=0) / float(cnt)).to(self.summary_dtype)
                blk_counts[ub] = cnt

        if evict_before > 0:
            drop_keys = [
                k for k in self._tail_pool_sum
                if k[0] == layer_idx and k[1] == seq_id and k[2] < evict_before
            ]
            for k in drop_keys:
                del self._tail_pool_sum[k]

    def write_range(
        self,
        layer_idx: int,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        start_pos: int = 0,
        seq_id: int = 0,
        k_summary_tokens: torch.Tensor | None = None,
    ) -> None:
        """Pack c_kv [B, M, D_c] into FP4 E2M1 + FP16 scales and store k_pe [B, M, D_rope]."""
        if c_kv.ndim == 2:
            c_kv = c_kv.unsqueeze(0)
            k_pe = k_pe.unsqueeze(0)
        bsz, m_tok, d_c = c_kv.shape
        if d_c != self.d_c or int(k_pe.shape[-1]) != self.d_rope:
            raise ValueError(
                f"shape mismatch: got c_kv={tuple(c_kv.shape)}, k_pe={tuple(k_pe.shape)}"
            )
        end_pos = int(start_pos) + m_tok
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(f"write [{start_pos}:{end_pos}] exceeds max_seq_len={self.max_seq_len}")
        seq_ids = [int(seq_id)] if bsz == 1 else list(range(bsz))

        cp_pool = self.c_pool_packed[layer_idx]
        cs_pool = self.c_pool_scales[layer_idx]
        kpe_pool = self.k_pe_pool[layer_idx]
        pool_dev = cp_pool.device

        for bi, sid in enumerate(seq_ids):
            self.ensure_blocks(sid, end_pos)
            blocks = self._seq_blocks[sid]
            if m_tok == 1:
                p_blk = blocks[start_pos // self.page_size]
                p_off = start_pos % self.page_size
                if self.quant_mode == "raq_2p5b":
                    mla_dual2p5_pack(
                        c_kv[bi].to(pool_dev),
                        k_pe[bi].to(pool_dev),
                        cp_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        cs_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        kpe_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        self._zero_slot_t,
                        high_channels=self.raq_high_channels,
                        page_size=1,
                        group_size=self.group_size,
                    )
                else:
                    mla_fp4_pack(
                        c_kv[bi].to(pool_dev),
                        k_pe[bi].to(pool_dev),
                        cp_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        cs_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        kpe_pool[p_blk : p_blk + 1, p_off : p_off + 1, :],
                        self._zero_slot_t,
                        page_size=1,
                        group_size=self.group_size,
                    )
            else:
                slots = [
                    blocks[p // self.page_size] * self.page_size + (p % self.page_size)
                    for p in range(start_pos, end_pos)
                ]
                slot_t = torch.tensor(slots, dtype=torch.int32, device=pool_dev)
                if self.quant_mode == "raq_2p5b":
                    mla_dual2p5_pack(
                        c_kv[bi].to(pool_dev),
                        k_pe[bi].to(pool_dev),
                        cp_pool,
                        cs_pool,
                        kpe_pool,
                        slot_t,
                        high_channels=self.raq_high_channels,
                        page_size=self.page_size,
                        group_size=self.group_size,
                    )
                else:
                    mla_fp4_pack(
                        c_kv[bi].to(pool_dev),
                        k_pe[bi].to(pool_dev),
                        cp_pool,
                        cs_pool,
                        kpe_pool,
                        slot_t,
                        page_size=self.page_size,
                        group_size=self.group_size,
                    )

            if k_summary_tokens is not None:
                sum_tok = k_summary_tokens[bi] if k_summary_tokens.ndim == 3 else k_summary_tokens
            else:
                sum_tok = (
                    c_kv[bi, :, : self.d_pool]
                    if self.d_c >= self.d_pool
                    else torch.nn.functional.pad(c_kv[bi], (0, self.d_pool - self.d_c))
                )
            self._update_pool_summaries(layer_idx, sum_tok, k_pe[bi], start_pos, sid)

            if end_pos > self._host_seq_lens[sid]:
                self._host_seq_lens[sid] = end_pos
                self.seq_lens[sid] = end_pos
            if sid == 0 and end_pos > self.seq_len:
                self.seq_len = end_pos

    def write_one_gpu(
        self,
        layer_idx: int,
        pos_t: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        seq_id: int = 0,
        k_summary_tokens: torch.Tensor | None = None,
    ) -> None:
        """CUDA-Graph-safe single-token FP4 / RAQ-2.5b MLA write using static GPU scalar pos_t.

        Performs zero .item() calls, zero host syncs, and zero Python branching on pos_t.
        Caller must ensure block_table[seq_id, pos // page_size] is allocated beforehand.
        """
        if self.kv_tier != "vram":
            raise RuntimeError("MLALatentFP4Cache.write_one_gpu requires kv_tier='vram'")
        if c_kv.ndim == 2:
            c_1 = c_kv[:1]
            k_pe_1 = k_pe[:1]
        else:
            c_1 = c_kv[0, :1]
            k_pe_1 = k_pe[0, :1]

        pos_i64 = pos_t.reshape(1).to(device=self.device, dtype=torch.long)
        pos_i32 = pos_i64.to(dtype=torch.int32)
        blk_i64 = torch.div(pos_i64, self.page_size, rounding_mode="floor")
        slot_in_blk = pos_i64 - blk_i64 * self.page_size

        p_blk_i32 = self.block_table[seq_id].index_select(0, blk_i64)
        flat_slot_i32 = p_blk_i32 * self.page_size + slot_in_blk.to(dtype=torch.int32)

        if self.quant_mode == "raq_2p5b":
            mla_dual2p5_pack(
                c_1.to(self.device),
                k_pe_1.to(self.device),
                self.c_pool_packed[layer_idx],
                self.c_pool_scales[layer_idx],
                self.k_pe_pool[layer_idx],
                flat_slot_i32,
                high_channels=self.raq_high_channels,
                page_size=self.page_size,
                group_size=self.group_size,
            )
        else:
            mla_fp4_pack(
                c_1.to(self.device),
                k_pe_1.to(self.device),
                self.c_pool_packed[layer_idx],
                self.c_pool_scales[layer_idx],
                self.k_pe_pool[layer_idx],
                flat_slot_i32,
                page_size=self.page_size,
                group_size=self.group_size,
            )

        new_len_i32 = pos_i32 + 1
        cur_len_i32 = self.seq_lens[seq_id : seq_id + 1]
        self.seq_lens[seq_id : seq_id + 1].copy_(torch.maximum(cur_len_i32, new_len_i32))

        if k_summary_tokens is not None:
            sum_tok = k_summary_tokens[0, :1] if k_summary_tokens.ndim == 3 else k_summary_tokens[:1]
        else:
            sum_tok = (
                c_1[:, : self.d_pool]
                if self.d_c >= self.d_pool
                else torch.nn.functional.pad(c_1, (0, self.d_pool - self.d_c))
            )
        new_val = sum_tok.to(device=self.device, dtype=torch.float32)
        cnt_f = slot_in_blk.to(dtype=torch.float32).unsqueeze(-1)
        inv_cnt1 = 1.0 / (cnt_f + 1.0)
        is_first = (slot_in_blk == 0).unsqueeze(-1)

        summary_row = self.k_pool_summary[layer_idx][seq_id]
        old_val = summary_row.index_select(0, blk_i64).to(dtype=torch.float32)
        upd_val = torch.where(is_first, new_val, (old_val * cnt_f + new_val) * inv_cnt1)
        summary_row.index_copy_(0, blk_i64, upd_val.to(dtype=self.summary_dtype))

        if self.store_k_pe_summary:
            pe_new = k_pe_1.to(device=self.device, dtype=torch.float32)
            pe_row = self.k_pe_summary[layer_idx][seq_id]
            pe_old = pe_row.index_select(0, blk_i64).to(dtype=torch.float32)
            pe_upd = torch.where(is_first, pe_new, (pe_old * cnt_f + pe_new) * inv_cnt1)
            pe_row.index_copy_(0, blk_i64, pe_upd.to(dtype=self.summary_dtype))

        self._blk_tok_counts[layer_idx][seq_id].index_copy_(
            0, blk_i64, (slot_in_blk + 1).to(dtype=torch.int32)
        )

    def launch_mli_indexer_async(
        self,
        layer_idx: int,
        q_idx: torch.Tensor,
        q_pe_idx: torch.Tensor | None = None,
        *,
        seq_id: int = 0,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
        q_pos: torch.Tensor | None = None,
        graph_mode: bool = False,
    ) -> torch.Tensor | None:
        """Launch MLI concurrent DSA block indexer on side CUDA stream (or CPU fallback).

        Overlaps DSA block selection with ``q_nope`` / ``q_pe`` / RoPE projections inside
        a CUDA Graph using static event fork/join (zero host syncs, zero ``.item()`` calls).
        When ``indexcache_reuse_interval > 1`` and valid cached indices already exist for
        ``layer_idx``, reuses them on intermediate steps without re-running the indexer.
        """
        mode = self.layer_csa2_modes[layer_idx]
        if mode == CSA2_FULL:
            self._mli_pending_indices[layer_idx] = None
            return None
        if mode == CSA2_REUSE:
            src_layer = self.layer_reuse_source[layer_idx]
            idx = (
                self._m1_cached_block_indices[src_layer]
                if graph_mode
                else self.cached_block_indices[src_layer]
            )
            self._mli_pending_indices[layer_idx] = idx
            return idx

        step = self._mli_step_counters[layer_idx]
        self._mli_step_counters[layer_idx] = step + 1
        prev_idx = (
            self._m1_cached_block_indices[layer_idx]
            if graph_mode
            else self.cached_block_indices[layer_idx]
        )
        if (
            self.indexcache_reuse_interval > 1
            and step % self.indexcache_reuse_interval != 0
            and prev_idx is not None
            and self.cached_block_indices[layer_idx] is not None
        ):
            self.mli_indexer_reuses += 1
            self._mli_pending_indices[layer_idx] = prev_idx
            return prev_idx

        self.mli_indexer_launches += 1
        out_buf = self._m1_cached_block_indices[layer_idx] if graph_mode else None
        q_dev = q_idx.to(self.device)
        q_pe_dev = q_pe_idx.to(self.device) if q_pe_idx is not None else None
        bsz = int(q_dev.shape[0])
        k_sum = (
            self.k_pool_summary[layer_idx][seq_id : seq_id + 1]
            if bsz == 1
            else self.k_pool_summary[layer_idx][:bsz]
        )
        k_pe_sum = (
            (
                self.k_pe_summary[layer_idx][seq_id : seq_id + 1]
                if bsz == 1
                else self.k_pe_summary[layer_idx][:bsz]
            )
            if self.store_k_pe_summary
            else None
        )
        seq_t = self.seq_lens[seq_id : seq_id + 1] if bsz == 1 else self.seq_lens[:bsz]

        if self._mli_stream is not None and self.device.type == "cuda":
            cur_stream = torch.cuda.current_stream(self.device)
            self._mli_fork_ev.record(cur_stream)
            with torch.cuda.stream(self._mli_stream):
                self._mli_stream.wait_event(self._mli_fork_ev)
                idx, _ = mla_indexpool_select(
                    q_idx=q_dev,
                    k_pool_summary=k_sum,
                    seq_len_tensor=seq_t,
                    page_size=self.page_size,
                    top_k_blocks=self.top_k_blocks,
                    n_sink_blocks=self.n_sink_blocks,
                    n_local_blocks=self.n_local_blocks,
                    q_pe_idx=q_pe_dev,
                    k_pe_summary=k_pe_sum,
                    idx_weights=idx_weights,
                    idx_scale=idx_scale,
                    relu_scores=relu_scores,
                    out_indices=out_buf,
                )
                self._mli_join_ev.record(self._mli_stream)
        else:
            idx, _ = mla_indexpool_select(
                q_idx=q_dev,
                k_pool_summary=k_sum,
                seq_len_tensor=seq_t,
                page_size=self.page_size,
                top_k_blocks=self.top_k_blocks,
                n_sink_blocks=self.n_sink_blocks,
                n_local_blocks=self.n_local_blocks,
                q_pe_idx=q_pe_dev,
                k_pe_summary=k_pe_sum,
                idx_weights=idx_weights,
                idx_scale=idx_scale,
                relu_scores=relu_scores,
                out_indices=out_buf,
            )

        self.cached_block_indices[layer_idx] = idx
        self._mli_pending_indices[layer_idx] = idx
        return idx

    def wait_mli_indexer(self, layer_idx: int) -> torch.Tensor | None:
        """Join the MLI concurrent DSA indexer stream onto the current stream and return indices."""
        if self._mli_stream is not None and self.device.type == "cuda":
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_event(self._mli_join_ev)
        idx = self._mli_pending_indices[layer_idx]
        self._mli_pending_indices[layer_idx] = None
        return idx

    def select_blocks(
        self,
        layer_idx: int,
        q_idx: torch.Tensor,
        q_pe_idx: torch.Tensor | None = None,
        seq_id: int = 0,
        top_k_blocks: int | None = None,
        n_sink_blocks: int | None = None,
        n_local_blocks: int | None = None,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
        q_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Hy4/CSA2 MLA IndexPool selection over block summaries."""
        q_dev = q_idx.to(self.device)
        q_pe_dev = q_pe_idx.to(self.device) if q_pe_idx is not None else None
        bsz = int(q_dev.shape[0])
        m_q = int(q_dev.shape[1]) if q_dev.ndim == 4 else 1
        if bsz == 1:
            k_sum = self.k_pool_summary[layer_idx][seq_id : seq_id + 1]
            k_pe_sum = self.k_pe_summary[layer_idx][seq_id : seq_id + 1] if self.store_k_pe_summary else None
            seq_t = self.seq_lens[seq_id : seq_id + 1]
        else:
            k_sum = self.k_pool_summary[layer_idx][:bsz]
            k_pe_sum = self.k_pe_summary[layer_idx][:bsz] if self.store_k_pe_summary else None
            seq_t = self.seq_lens[:bsz]

        eff_top_k = self.top_k_blocks if top_k_blocks is None else int(top_k_blocks)
        eff_sink = self.n_sink_blocks if n_sink_blocks is None else int(n_sink_blocks)
        eff_local = self.n_local_blocks if n_local_blocks is None else int(n_local_blocks)

        if q_pos is not None and bsz == 1:
            qp = q_pos.reshape(-1).to(device=self.device, dtype=torch.int32)
            if int(qp.numel()) >= m_q:
                qp = qp[:m_q]
                if m_q == 1:
                    seq_t = (qp + 1).clamp(min=1)
                else:
                    blk_end = torch.div(qp, self.page_size, rounding_mode="floor")
                    cur_blk_end = max(0, (self._host_seq_lens[seq_id] - 1) // self.page_size)
                    if int(blk_end.min().item()) != cur_blk_end or int(blk_end.max().item()) != cur_blk_end:
                        sel_parts = []
                        sc_parts = []
                        for qi in range(m_q):
                            q_slice = q_dev[:, qi : qi + 1]
                            qpe_slice = q_pe_dev[:, qi : qi + 1] if q_pe_dev is not None else None
                            st_i = (qp[qi : qi + 1] + 1).clamp(min=1)
                            iw_i = (
                                idx_weights[:, qi : qi + 1]
                                if (
                                    idx_weights is not None
                                    and idx_weights.ndim >= 3
                                    and int(idx_weights.shape[1]) == m_q
                                )
                                else idx_weights
                            )
                            si, sci = mla_indexpool_select(
                                q_idx=q_slice,
                                k_pool_summary=k_sum,
                                seq_len_tensor=st_i,
                                page_size=self.page_size,
                                top_k_blocks=eff_top_k,
                                n_sink_blocks=eff_sink,
                                n_local_blocks=eff_local,
                                q_pe_idx=qpe_slice,
                                k_pe_summary=k_pe_sum,
                                idx_weights=iw_i,
                                idx_scale=idx_scale,
                                relu_scores=relu_scores,
                            )
                            sel_parts.append(si)
                            sc_parts.append(sci)
                        sel_idx = torch.cat(sel_parts, dim=1)
                        sel_sc = torch.cat(sc_parts, dim=1)
                        self.cached_block_indices[layer_idx] = sel_idx
                        return sel_idx, sel_sc

        out_idx_buf: torch.Tensor | None = None
        if bsz == 1 and m_q == 1 and eff_top_k == self.top_k_blocks and self.kv_tier == "vram":
            static_buf = self._m1_cached_block_indices[layer_idx]
            out_idx_buf = static_buf.squeeze(1) if q_dev.ndim == 3 else static_buf

        sel_idx, sel_sc = mla_indexpool_select(
            q_idx=q_dev,
            k_pool_summary=k_sum,
            seq_len_tensor=seq_t,
            page_size=self.page_size,
            top_k_blocks=eff_top_k,
            n_sink_blocks=eff_sink,
            n_local_blocks=eff_local,
            q_pe_idx=q_pe_dev,
            k_pe_summary=k_pe_sum,
            idx_weights=idx_weights,
            idx_scale=idx_scale,
            relu_scores=relu_scores,
            out_indices=out_idx_buf,
        )
        self.cached_block_indices[layer_idx] = sel_idx
        return sel_idx, sel_sc

    def stage_selected_blocks(
        self,
        layer_idx: int,
        selected_blocks: torch.Tensor,
        seq_id: int = 0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Stage ONLY selected FP4 MLA blocks from pinned host RAM into GPU staging slab."""
        bsz = int(selected_blocks.shape[0])
        if self.kv_tier == "vram":
            bt = self.block_table[seq_id : seq_id + 1] if bsz == 1 else self.block_table[:bsz]
            return (
                selected_blocks,
                bt,
                None,
                self.c_pool_packed[layer_idx],
                self.c_pool_scales[layer_idx],
                self.k_pe_pool[layer_idx],
            )

        sel3 = selected_blocks.unsqueeze(1) if selected_blocks.ndim == 2 else selected_blocks
        sel_cpu = sel3.to("cpu", dtype=torch.int64)
        bt_cpu = (
            self.block_table[seq_id : seq_id + 1].to("cpu", dtype=torch.int64)
            if bsz == 1
            else self.block_table[:bsz].to("cpu", dtype=torch.int64)
        )
        max_l_blk = int(bt_cpu.shape[1])

        phys_map: dict[int, int] = {}
        uniq_phys: list[int] = []
        staged_sel_cpu = torch.full_like(sel_cpu, -1, dtype=torch.int32)

        for b in range(bsz):
            bt_row = bt_cpu[b]
            for m in range(int(sel_cpu.shape[1])):
                row = sel_cpu[b, m].tolist()
                dst_row = staged_sel_cpu[b, m]
                for ki, l_blk in enumerate(row):
                    if l_blk < 0 or l_blk >= max_l_blk:
                        continue
                    p_blk = int(bt_row[l_blk].item())
                    if p_blk < 0:
                        continue
                    slot = phys_map.get(p_blk)
                    if slot is None:
                        slot = len(uniq_phys)
                        phys_map[p_blk] = slot
                        uniq_phys.append(p_blk)
                    dst_row[ki] = slot

        n_stage = len(uniq_phys)
        self.last_staged_block_count = n_stage
        bytes_per_blk = self.page_size * (
            self.c_bpt + self.n_groups * 2 + self.d_rope * self.k_pe_dtype.itemsize
        )
        self.last_staged_bytes = n_stage * bytes_per_blk

        if n_stage == 0:
            staged_out = staged_sel_cpu.to(self.device)
            if selected_blocks.ndim == 2:
                staged_out = staged_out.squeeze(1)
            assert self._stage_c_packed is not None
            assert self._stage_c_scales is not None
            assert self._stage_k_pe is not None
            return (
                staged_out,
                None,
                selected_blocks,
                self._stage_c_packed,
                self._stage_c_scales,
                self._stage_k_pe,
            )

        self._ensure_staging_capacity(n_stage)
        assert self._stage_c_packed is not None
        assert self._stage_c_scales is not None
        assert self._stage_k_pe is not None
        assert self._host_stage_c_packed is not None
        assert self._host_stage_c_scales is not None
        assert self._host_stage_k_pe is not None

        idx_t = torch.tensor(uniq_phys, dtype=torch.long)
        torch.index_select(
            self.c_pool_packed[layer_idx], 0, idx_t, out=self._host_stage_c_packed[:n_stage]
        )
        torch.index_select(
            self.c_pool_scales[layer_idx], 0, idx_t, out=self._host_stage_c_scales[:n_stage]
        )
        torch.index_select(
            self.k_pe_pool[layer_idx], 0, idx_t, out=self._host_stage_k_pe[:n_stage]
        )

        if self.device.type == "cuda" and self._dma_stream is not None:
            with torch.cuda.stream(self._dma_stream):
                self._stage_c_packed[:n_stage].copy_(
                    self._host_stage_c_packed[:n_stage], non_blocking=True
                )
                self._stage_c_scales[:n_stage].copy_(
                    self._host_stage_c_scales[:n_stage], non_blocking=True
                )
                self._stage_k_pe[:n_stage].copy_(
                    self._host_stage_k_pe[:n_stage], non_blocking=True
                )
            torch.cuda.current_stream(self.device).wait_stream(self._dma_stream)
        else:
            self._stage_c_packed[:n_stage].copy_(self._host_stage_c_packed[:n_stage])
            self._stage_c_scales[:n_stage].copy_(self._host_stage_c_scales[:n_stage])
            self._stage_k_pe[:n_stage].copy_(self._host_stage_k_pe[:n_stage])

        staged_out = staged_sel_cpu.to(self.device)
        if selected_blocks.ndim == 2:
            staged_out = staged_out.squeeze(1)

        return (
            staged_out,
            None,
            selected_blocks,
            self._stage_c_packed[:n_stage],
            self._stage_c_scales[:n_stage],
            self._stage_k_pe[:n_stage],
        )

    def attend(
        self,
        layer_idx: int,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        scaling: float | None = None,
        csa2_mode: int | None = None,
        q_idx: torch.Tensor | None = None,
        q_pe_idx: torch.Tensor | None = None,
        selected_blocks: torch.Tensor | None = None,
        idx_weights: torch.Tensor | None = None,
        idx_scale: float = -1.0,
        relu_scores: bool = True,
        q_pos: torch.Tensor | None = None,
        attn_gate: torch.Tensor | None = None,
        seq_id: int = 0,
        graph_mode: bool = False,
    ) -> torch.Tensor:
        """Execute CSA2 (FULL / REINDEX / REUSE) FP4 absorbed MLA attention."""
        eff_scale = (
            (1.0 / math.sqrt(float(self.d_c + self.d_rope))) if scaling is None else float(scaling)
        )
        mode = self.layer_csa2_modes[layer_idx] if csa2_mode is None else int(csa2_mode)
        bsz = int(q_nope.shape[0])
        m_q = 1 if q_nope.ndim == 3 else int(q_nope.shape[2])
        seq_t = self.seq_lens[seq_id : seq_id + 1] if bsz == 1 else self.seq_lens[:bsz]

        if self.kv_tier == "vram":
            bt = self.block_table[seq_id : seq_id + 1] if bsz == 1 else self.block_table[:bsz]
            k_sum = (
                self.k_pool_summary[layer_idx][seq_id : seq_id + 1]
                if bsz == 1
                else self.k_pool_summary[layer_idx][:bsz]
            )
            k_pe_sum = (
                (
                    self.k_pe_summary[layer_idx][seq_id : seq_id + 1]
                    if bsz == 1
                    else self.k_pe_summary[layer_idx][:bsz]
                )
                if self.store_k_pe_summary
                else None
            )

            cached_idx: torch.Tensor | None = None
            eff_mode = mode
            if selected_blocks is not None and mode != CSA2_FULL:
                cached_idx = selected_blocks
                self.cached_block_indices[layer_idx] = selected_blocks
                eff_mode = CSA2_REUSE
            elif mode == CSA2_REINDEX:
                if q_idx is not None and q_pos is not None and bsz == 1 and m_q > 1:
                    qp = q_pos.reshape(-1)[:m_q]
                    blk_end = torch.div(qp.to(torch.int64), self.page_size, rounding_mode="floor")
                    cur_blk_end = max(0, (self._host_seq_lens[seq_id] - 1) // self.page_size)
                    if int(blk_end.min().item()) != cur_blk_end or int(blk_end.max().item()) != cur_blk_end:
                        cached_idx, _ = self.select_blocks(
                            layer_idx=layer_idx,
                            q_idx=q_idx,
                            q_pe_idx=q_pe_idx,
                            seq_id=seq_id,
                            idx_weights=idx_weights,
                            idx_scale=idx_scale,
                            relu_scores=relu_scores,
                            q_pos=q_pos,
                        )
                        eff_mode = CSA2_REUSE
                if eff_mode == CSA2_REINDEX:
                    want_shape = (bsz, m_q, self.top_k_blocks)
                    if bsz == 1 and m_q == 1:
                        cached_idx = self._m1_cached_block_indices[layer_idx]
                        self.cached_block_indices[layer_idx] = cached_idx
                    else:
                        prev_idx = self.cached_block_indices[layer_idx]
                        if (
                            prev_idx is not None
                            and prev_idx.shape == want_shape
                            and prev_idx.dtype == torch.int32
                            and prev_idx.device == self.device
                        ):
                            cached_idx = prev_idx
                        else:
                            cached_idx = torch.empty(
                                want_shape, dtype=torch.int32, device=self.device
                            )
                            self.cached_block_indices[layer_idx] = cached_idx
            elif mode == CSA2_REUSE:
                src_layer = self.layer_reuse_source[layer_idx]
                if graph_mode and bsz == 1 and m_q == 1:
                    cached_idx = self._m1_cached_block_indices[src_layer]
                else:
                    cached_idx = self.cached_block_indices[src_layer]
                if cached_idx is None:
                    raise RuntimeError(
                        f"CSA2_REUSE on layer {layer_idx} has no cached indices from layer {src_layer}"
                    )

            if self.quant_mode == "raq_2p5b":
                return mla_dual2p5_decode(
                    q_nope=q_nope.to(self.device),
                    q_pe=q_pe.to(self.device),
                    c_pool_packed=self.c_pool_packed[layer_idx],
                    c_pool_scales=self.c_pool_scales[layer_idx],
                    k_pe_pool=self.k_pe_pool[layer_idx],
                    seq_len_tensor=seq_t,
                    attn_scale=eff_scale,
                    high_channels=self.raq_high_channels,
                    csa2_mode=eff_mode,
                    page_size=self.page_size,
                    group_size=self.group_size,
                    top_k_blocks=self.top_k_blocks,
                    n_sink_blocks=self.n_sink_blocks,
                    n_local_blocks=self.n_local_blocks,
                    block_table=bt,
                    cached_block_indices=cached_idx,
                    q_idx=q_idx.to(self.device) if q_idx is not None else None,
                    k_pool_summary=k_sum,
                    q_pe_idx=q_pe_idx.to(self.device) if q_pe_idx is not None else None,
                    k_pe_summary=k_pe_sum,
                    idx_weights=idx_weights,
                    idx_scale=idx_scale,
                    relu_scores=relu_scores,
                    q_pos=q_pos,
                    attn_gate=attn_gate,
                )

            return mla_fp4_decode(
                q_nope=q_nope.to(self.device),
                q_pe=q_pe.to(self.device),
                c_pool_packed=self.c_pool_packed[layer_idx],
                c_pool_scales=self.c_pool_scales[layer_idx],
                k_pe_pool=self.k_pe_pool[layer_idx],
                seq_len_tensor=seq_t,
                attn_scale=eff_scale,
                csa2_mode=eff_mode,
                page_size=self.page_size,
                group_size=self.group_size,
                top_k_blocks=self.top_k_blocks,
                n_sink_blocks=self.n_sink_blocks,
                n_local_blocks=self.n_local_blocks,
                block_table=bt,
                cached_block_indices=cached_idx,
                q_idx=q_idx.to(self.device) if q_idx is not None else None,
                k_pool_summary=k_sum,
                q_pe_idx=q_pe_idx.to(self.device) if q_pe_idx is not None else None,
                k_pe_summary=k_pe_sum,
                idx_weights=idx_weights,
                idx_scale=idx_scale,
                relu_scores=relu_scores,
                q_pos=q_pos,
                attn_gate=attn_gate,
            )

        # kv_tier == "pinned_ram": resolve active logical blocks, stage ONLY those pages via DMA.
        if mode == CSA2_FULL:
            max_len = (
                self._host_seq_lens[seq_id]
                if bsz == 1
                else max(self._host_seq_lens[:bsz])
            )
            n_valid = max(1, (max_len + self.page_size - 1) // self.page_size)
            logical_sel = (
                torch.arange(n_valid, dtype=torch.int32, device=self.device)
                .view(1, 1, n_valid)
                .expand(bsz, m_q, n_valid)
                .contiguous()
            )
        elif selected_blocks is not None:
            logical_sel = selected_blocks
            self.cached_block_indices[layer_idx] = selected_blocks
        elif mode == CSA2_REINDEX:
            if q_idx is None:
                raise ValueError("CSA2_REINDEX requires q_idx")
            logical_sel, _ = self.select_blocks(
                layer_idx=layer_idx,
                q_idx=q_idx,
                q_pe_idx=q_pe_idx,
                seq_id=seq_id,
                idx_weights=idx_weights,
                idx_scale=idx_scale,
                relu_scores=relu_scores,
                q_pos=q_pos,
            )
        else:
            src_layer = self.layer_reuse_source[layer_idx]
            logical_sel = self.cached_block_indices[src_layer]
            if logical_sel is None:
                raise RuntimeError(
                    f"CSA2_REUSE on layer {layer_idx} has no cached indices from layer {src_layer}"
                )

        staged_sel, bt_kern, lblk_kern, cp, cs, kpe = self.stage_selected_blocks(
            layer_idx, logical_sel, seq_id=seq_id
        )
        if self.quant_mode == "raq_2p5b":
            return mla_dual2p5_decode(
                q_nope=q_nope.to(self.device),
                q_pe=q_pe.to(self.device),
                c_pool_packed=cp,
                c_pool_scales=cs,
                k_pe_pool=kpe,
                seq_len_tensor=seq_t,
                attn_scale=eff_scale,
                high_channels=self.raq_high_channels,
                csa2_mode=CSA2_REUSE,
                page_size=self.page_size,
                group_size=self.group_size,
                top_k_blocks=int(staged_sel.shape[-1]),
                block_table=bt_kern,
                logical_blocks=lblk_kern,
                cached_block_indices=staged_sel,
                q_pos=q_pos,
                attn_gate=attn_gate,
            )
        return mla_fp4_decode(
            q_nope=q_nope.to(self.device),
            q_pe=q_pe.to(self.device),
            c_pool_packed=cp,
            c_pool_scales=cs,
            k_pe_pool=kpe,
            seq_len_tensor=seq_t,
            attn_scale=eff_scale,
            csa2_mode=CSA2_REUSE,
            page_size=self.page_size,
            group_size=self.group_size,
            top_k_blocks=int(staged_sel.shape[-1]),
            block_table=bt_kern,
            logical_blocks=lblk_kern,
            cached_block_indices=staged_sel,
            q_pos=q_pos,
            attn_gate=attn_gate,
        )

    def unpack_sequence(self, layer_idx: int, seq_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack stored FP4 or RAQ-2.5b c_kv [S, D_c] and k_pe [S, D_rope] for verification."""
        s_len = self._host_seq_lens[seq_id]
        if s_len <= 0:
            return (
                torch.empty((0, self.d_c), dtype=torch.float32, device=self.device),
                torch.empty((0, self.d_rope), dtype=torch.float32, device=self.device),
            )
        n_blk = (s_len + self.page_size - 1) // self.page_size
        phys_ids = self._seq_blocks[seq_id][:n_blk]
        pool_dev = self.c_pool_packed[layer_idx].device
        idx_t = torch.tensor(phys_ids, dtype=torch.long, device=pool_dev)
        cp = self.c_pool_packed[layer_idx].index_select(0, idx_t).to(self.device)
        cs = self.c_pool_scales[layer_idx].index_select(0, idx_t).to(self.device)
        kpe = self.k_pe_pool[layer_idx].index_select(0, idx_t).to(self.device).to(torch.float32)
        if self.quant_mode == "raq_2p5b":
            c_dec = mla_dual2p5_unpack_ref(
                cp,
                cs,
                d_c=self.d_c,
                high_channels=self.raq_high_channels,
                group_size=self.group_size,
            ).reshape(n_blk * self.page_size, self.d_c)
        else:
            c_dec = mla_fp4_unpack_ref(cp, cs, group_size=self.group_size).reshape(
                n_blk * self.page_size, self.d_c
            )
        kpe_flat = kpe.reshape(n_blk * self.page_size, self.d_rope)
        return c_dec[:s_len], kpe_flat[:s_len]

    def write_and_attend_prefill(
        self,
        layer_idx: int,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        start_pos: int = 0,
        scaling: float | None = None,
        k_summary_tokens: torch.Tensor | None = None,
        attn_gate: torch.Tensor | None = None,
        seq_id: int = 0,
    ) -> torch.Tensor:
        self.write_range(
            layer_idx,
            c_kv,
            k_pe,
            start_pos=start_pos,
            seq_id=seq_id,
            k_summary_tokens=k_summary_tokens,
        )
        m_q = 1 if q_nope.ndim == 3 else int(q_nope.shape[2])
        q_pos = torch.arange(start_pos, start_pos + m_q, dtype=torch.int32, device=self.device).unsqueeze(0)
        return self.attend(
            layer_idx=layer_idx,
            q_nope=q_nope,
            q_pe=q_pe,
            scaling=scaling,
            csa2_mode=CSA2_FULL,
            q_pos=q_pos,
            attn_gate=attn_gate,
            seq_id=seq_id,
        )

    def decode_step_graph(
        self,
        layer_idx: int,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        q_idx: torch.Tensor | None = None,
        q_pe_idx: torch.Tensor | None = None,
        scaling: float | None = None,
        attn_gate: torch.Tensor | None = None,
        seq_id: int = 0,
    ) -> torch.Tensor:
        return self.attend(
            layer_idx=layer_idx,
            q_nope=q_nope,
            q_pe=q_pe,
            scaling=scaling,
            q_idx=q_idx,
            q_pe_idx=q_pe_idx,
            attn_gate=attn_gate,
            seq_id=seq_id,
        )

    def raw_latent_bytes_per_token(self) -> int:
        """Exact per-token bytes for packed c_kv + FP16 block scales + k_pe."""
        return int(self.c_bpt + self.n_groups * 2 + self.d_rope * self.k_pe_dtype.itemsize)

    def summary_bytes_per_token(self) -> float:
        """Amortized per-token bytes for pooled block summaries."""
        sum_b = self.d_pool * self.summary_dtype.itemsize
        if self.store_k_pe_summary:
            sum_b += self.d_rope * self.summary_dtype.itemsize
        return float(sum_b) / float(self.page_size)

    def bytes_per_token(self) -> float:
        """Total per-token MLA footprint (latent KV + amortized block summaries)."""
        return float(self.raw_latent_bytes_per_token()) + self.summary_bytes_per_token()

    def memory_stats(self) -> dict[str, Any]:
        pool_bytes = self.num_layers * (
            self.c_pool_packed[0].numel() * self.c_pool_packed[0].element_size()
            + self.c_pool_scales[0].numel() * self.c_pool_scales[0].element_size()
            + self.k_pe_pool[0].numel() * self.k_pe_pool[0].element_size()
        )
        summary_bytes = self.num_layers * (
            self.k_pool_summary[0].numel() * self.k_pool_summary[0].element_size()
            + (
                self.k_pe_summary[0].numel() * self.k_pe_summary[0].element_size()
                if self.store_k_pe_summary
                else 0
            )
        )
        staging_bytes = 0
        if self._stage_c_packed is not None:
            staging_bytes = (
                self._stage_c_packed.numel() * self._stage_c_packed.element_size()
                + self._stage_c_scales.numel() * self._stage_c_scales.element_size()
                + self._stage_k_pe.numel() * self._stage_k_pe.element_size()
            )
        vram_bytes = (
            pool_bytes + summary_bytes
            if self.kv_tier == "vram"
            else summary_bytes + staging_bytes
        )
        host_ram_bytes = pool_bytes if self.kv_tier == "pinned_ram" else 0
        return {
            "kv_tier": self.kv_tier,
            "quant_mode": self.quant_mode,
            "raq_high_channels": self.raq_high_channels,
            "mli_concurrent_indexer": self.mli_concurrent_indexer,
            "indexcache_reuse_interval": self.indexcache_reuse_interval,
            "mli_indexer_launches": self.mli_indexer_launches,
            "mli_indexer_reuses": self.mli_indexer_reuses,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
            "page_size": self.page_size,
            "group_size": self.group_size,
            "top_k_blocks": self.top_k_blocks,
            "raw_latent_bytes_per_token": self.raw_latent_bytes_per_token(),
            "summary_bytes_per_token": self.summary_bytes_per_token(),
            "total_bytes_per_token": self.bytes_per_token(),
            "vram_bytes": vram_bytes,
            "host_ram_bytes": host_ram_bytes,
            "staging_bytes": staging_bytes,
            "last_staged_block_count": self.last_staged_block_count,
            "last_staged_bytes": self.last_staged_bytes,
        }


# SlackKV: 1-Bit GateRQ Key-Sign Index + Cross-Layer Residual Q-Lookahead


def pack_gaterq_key_signs(k_summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [..., D] key summaries into 1-bit little-endian uint8 signs + FP16 mean-abs scales.

    Matches ``mate/engram.py:encode_gaterq1_rows``: bit b of byte j is 1 iff
    ``k[..., 8*j + b] >= 0.0`` (little-endian), and the L2-optimal symmetric
    1-bit scale per row is ``mean(|k|)`` stored in FP16.
    """
    if k_summary.ndim < 1:
        raise ValueError(f"k_summary must have ndim >= 1, got shape {tuple(k_summary.shape)}")
    dim = int(k_summary.shape[-1])
    if dim < 1:
        raise ValueError(f"k_summary last dim must be >= 1, got {dim}")

    k_f = k_summary.detach().to(dtype=torch.float32)
    scales_f16 = k_f.abs().mean(dim=-1).clamp(0.0, 65504.0).to(dtype=torch.float16)

    bits = (k_f >= 0.0).to(dtype=torch.uint8)
    pad = (8 - (dim % 8)) % 8
    if pad > 0:
        bits = F.pad(bits, (0, pad), value=0)
    n_bytes = (dim + pad) // 8
    bits_8 = bits.reshape(*k_f.shape[:-1], n_bytes, 8)
    bit_weights = torch.tensor(
        [1, 2, 4, 8, 16, 32, 64, 128],
        dtype=torch.uint8,
        device=k_f.device,
    )
    sign_packed = (bits_8 * bit_weights).sum(dim=-1, dtype=torch.int16).to(dtype=torch.uint8)
    return sign_packed.contiguous(), scales_f16.contiguous()


def score_gaterq_key_signs(
    q: torch.Tensor,
    sign_packed: torch.Tensor,
    scales_f16: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Compute 1-bit GateRQ key-sign dot-product scores sum_d q_d * (scale * sign(k_d))."""
    d = int(dim)
    if d < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    expected_bytes = (d + 7) // 8
    if int(sign_packed.shape[-1]) != expected_bytes:
        raise ValueError(
            f"sign_packed last dim {sign_packed.shape[-1]} != expected {expected_bytes} for dim={d}"
        )
    if int(q.shape[-1]) != d:
        raise ValueError(f"q last dim {q.shape[-1]} != dim={d}")

    shifts = torch.arange(8, dtype=torch.uint8, device=sign_packed.device)
    unpacked_bits = ((sign_packed.unsqueeze(-1) >> shifts) & 1).reshape(
        *sign_packed.shape[:-1], expected_bytes * 8
    )[..., :d]
    signs_f32 = unpacked_bits.to(dtype=torch.float32) * 2.0 - 1.0
    k_hat = signs_f32 * scales_f16.to(device=sign_packed.device, dtype=torch.float32).unsqueeze(-1)
    q_f32 = q.to(device=sign_packed.device, dtype=torch.float32)
    return (q_f32 * k_hat).sum(dim=-1)


class GateRQKeySignIndex:
    """Compact per-layer 1-bit GateRQ key-sign block index (~12.8x-15.5x smaller than FP16)."""

    def __init__(
        self,
        num_layers: int,
        max_blocks_per_seq: int,
        h_idx_k: int,
        d_idx: int,
        *,
        max_batch_size: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_layers < 1 or max_blocks_per_seq < 1 or h_idx_k < 1 or d_idx < 1 or max_batch_size < 1:
            raise ValueError("GateRQKeySignIndex geometry dimensions must all be >= 1")
        self.num_layers = int(num_layers)
        self.max_blocks_per_seq = int(max_blocks_per_seq)
        self.h_idx_k = int(h_idx_k)
        self.d_idx = int(d_idx)
        self.max_batch_size = int(max_batch_size)
        self.device = torch.device(device)
        self.packed_bytes = (self.d_idx + 7) // 8

        self.sign_packed: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq, self.h_idx_k, self.packed_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.scales_f16: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, self.max_blocks_per_seq, self.h_idx_k),
                dtype=torch.float16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

    def reset(self) -> None:
        for lid in range(self.num_layers):
            self.sign_packed[lid].zero_()
            self.scales_f16[lid].zero_()

    def update_blocks(
        self,
        layer_idx: int,
        block_ids: torch.Tensor | Sequence[int],
        k_summary: torch.Tensor,
        *,
        seq_id: int = 0,
    ) -> None:
        """Encode and store 1-bit GateRQ signs and FP16 scales for given block IDs."""
        lid = int(layer_idx)
        sid = int(seq_id)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"layer_idx {lid} out of range [0, {self.num_layers})")
        if not (0 <= sid < self.max_batch_size):
            raise ValueError(f"seq_id {sid} out of range [0, {self.max_batch_size})")

        if isinstance(block_ids, torch.Tensor):
            idx_t = block_ids.detach().to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            idx_t = torch.tensor(list(block_ids), dtype=torch.long, device=self.device).reshape(-1)
        if idx_t.numel() == 0:
            return

        k_dev = k_summary.detach().to(device=self.device)
        if k_dev.ndim == 2:
            k_dev = k_dev.unsqueeze(1)
        if k_dev.ndim != 3 or int(k_dev.shape[0]) != int(idx_t.numel()):
            raise ValueError(
                f"k_summary must have shape [N_blk, H_idx_k, D_idx] matching {idx_t.numel()} blocks, "
                f"got {tuple(k_dev.shape)}"
            )
        if int(k_dev.shape[1]) != self.h_idx_k or int(k_dev.shape[2]) != self.d_idx:
            raise ValueError(
                f"k_summary head/dim {(int(k_dev.shape[1]), int(k_dev.shape[2]))} != "
                f"({self.h_idx_k}, {self.d_idx})"
            )

        packed, scales = pack_gaterq_key_signs(k_dev)
        self.sign_packed[lid][sid].index_copy_(0, idx_t, packed)
        self.scales_f16[lid][sid].index_copy_(0, idx_t, scales)

    def score_blocks(
        self,
        layer_idx: int,
        q: torch.Tensor,
        *,
        seq_id: int = 0,
        num_valid_blocks: int | None = None,
        top_k: int | None = None,
        n_sink_blocks: int = 0,
        n_local_blocks: int = 0,
        relu_scores: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score valid blocks via 1-bit GateRQ index and optionally select top-K with sink/local protection."""
        lid = int(layer_idx)
        sid = int(seq_id)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"layer_idx {lid} out of range [0, {self.num_layers})")
        if not (0 <= sid < self.max_batch_size):
            raise ValueError(f"seq_id {sid} out of range [0, {self.max_batch_size})")

        n_valid = (
            self.max_blocks_per_seq
            if num_valid_blocks is None
            else max(0, min(int(num_valid_blocks), self.max_blocks_per_seq))
        )
        if n_valid == 0:
            return (
                torch.empty((0,), dtype=torch.int32, device=self.device),
                torch.empty((0,), dtype=torch.float32, device=self.device),
            )

        q_dev = q.detach().to(device=self.device, dtype=torch.float32)
        if q_dev.ndim == 1:
            q_h = q_dev.view(1, 1, self.d_idx)
        elif q_dev.ndim == 2:
            q_h = q_dev.unsqueeze(0)
        else:
            q_h = q_dev.reshape(-1, q_dev.shape[-1]).unsqueeze(0)

        h_q = int(q_h.shape[1])
        packed_valid = self.sign_packed[lid][sid, :n_valid]  # [N_valid, H_k, packed_bytes]
        scales_valid = self.scales_f16[lid][sid, :n_valid]   # [N_valid, H_k]

        if h_q == self.h_idx_k:
            k_p = packed_valid
            k_s = scales_valid
        elif self.h_idx_k == 1:
            k_p = packed_valid.expand(n_valid, h_q, self.packed_bytes)
            k_s = scales_valid.expand(n_valid, h_q)
        elif h_q % self.h_idx_k == 0:
            rep = h_q // self.h_idx_k
            k_p = packed_valid.repeat_interleave(rep, dim=1)
            k_s = scales_valid.repeat_interleave(rep, dim=1)
        else:
            q_h = q_h.mean(dim=1, keepdim=True).expand(1, self.h_idx_k, self.d_idx)
            k_p = packed_valid
            k_s = scales_valid

        raw_scores = score_gaterq_key_signs(q_h, k_p, k_s, self.d_idx)  # [N_valid, H]
        if relu_scores:
            raw_scores = F.relu(raw_scores)
        blk_scores = raw_scores.mean(dim=-1)  # [N_valid]

        if top_k is None:
            all_idx = torch.arange(n_valid, dtype=torch.int32, device=self.device)
            return all_idx, blk_scores

        eff_k = max(0, min(int(top_k), n_valid))
        if eff_k == 0:
            return (
                torch.empty((0,), dtype=torch.int32, device=self.device),
                torch.empty((0,), dtype=torch.float32, device=self.device),
            )

        sink_end = max(0, min(int(n_sink_blocks), n_valid))
        local_start = max(0, n_valid - max(0, int(n_local_blocks)))
        protected_set: set[int] = set(range(0, sink_end)) | set(range(local_start, n_valid))

        if len(protected_set) >= eff_k:
            # Keep sink blocks first, then most recent local blocks up to eff_k.
            sink_list = list(range(0, min(sink_end, eff_k)))
            rem = eff_k - len(sink_list)
            local_only = [b for b in range(local_start, n_valid) if b >= sink_end]
            chosen = sorted(sink_list + local_only[-rem:] if rem > 0 else sink_list)
            sel_idx = torch.tensor(chosen, dtype=torch.int32, device=self.device)
            return sel_idx, blk_scores[sel_idx.long()]

        sel_scores = blk_scores.clone()
        if protected_set:
            prot_t = torch.tensor(sorted(protected_set), dtype=torch.long, device=self.device)
            sel_scores[prot_t] = float("inf")

        top_idx = torch.topk(sel_scores, k=eff_k, largest=True, sorted=False).indices
        top_idx_sorted = torch.sort(top_idx).values.to(dtype=torch.int32)
        return top_idx_sorted, blk_scores[top_idx_sorted.long()]

    def memory_bytes(self) -> int:
        total = 0
        for lid in range(self.num_layers):
            total += self.sign_packed[lid].numel() * self.sign_packed[lid].element_size()
            total += self.scales_f16[lid].numel() * self.scales_f16[lid].element_size()
        return int(total)

    def fp16_equivalent_bytes(self) -> int:
        return int(
            self.num_layers
            * self.max_batch_size
            * self.max_blocks_per_seq
            * self.h_idx_k
            * self.d_idx
            * 2
        )

    def compression_ratio_vs_fp16(self) -> float:
        mem = self.memory_bytes()
        if mem <= 0:
            return 0.0
        return float(self.fp16_equivalent_bytes()) / float(mem)


class SlackKVLookaheadController:
    """Cross-layer residual Q-Lookahead controller with online normalized LMS updates."""

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        d_idx: int,
        *,
        lookahead_horizon: int = 1,
        lr: float = 0.05,
        slack_min_layer: int = 2,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_layers < 1 or hidden_dim < 1 or d_idx < 1:
            raise ValueError("SlackKVLookaheadController dimensions must be >= 1")
        if lookahead_horizon < 1:
            raise ValueError(f"lookahead_horizon must be >= 1, got {lookahead_horizon}")
        lr_f = float(lr)
        if not math.isfinite(lr_f) or lr_f <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {lr}")

        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.d_idx = int(d_idx)
        self.lookahead_horizon = int(lookahead_horizon)
        self.lr = lr_f
        self.slack_min_layer = int(slack_min_layer)
        self.device = torch.device(device)

        # Initialize each layer predictor to identity slice so cold-start preserves query direction.
        self.weights: list[torch.Tensor] = []
        diag_n = min(self.d_idx, self.hidden_dim)
        for _ in range(self.num_layers):
            w = torch.zeros((self.d_idx, self.hidden_dim), dtype=torch.float32, device=self.device)
            w[:diag_n, :diag_n] = torch.eye(diag_n, dtype=torch.float32, device=self.device)
            self.weights.append(w)

        self.update_steps: list[int] = [0] * self.num_layers

    def predict_next_query(self, src_layer: int, residual_or_q: torch.Tensor) -> torch.Tensor:
        """Predict target query direction for layer ``src_layer + lookahead_horizon``."""
        lid = int(src_layer)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"src_layer {lid} out of range [0, {self.num_layers})")
        x = residual_or_q.detach().to(device=self.device, dtype=torch.float32)
        if int(x.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"residual_or_q last dim {x.shape[-1]} != hidden_dim={self.hidden_dim}"
            )
        return F.linear(x, self.weights[lid])

    def online_update(
        self,
        src_layer: int,
        prev_residual: torch.Tensor,
        actual_target_q: torch.Tensor,
    ) -> float:
        """Single-step normalized LMS update returning mean cosine similarity before update."""
        lid = int(src_layer)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"src_layer {lid} out of range [0, {self.num_layers})")

        x = prev_residual.detach().to(device=self.device, dtype=torch.float32).reshape(
            -1, self.hidden_dim
        )
        y = actual_target_q.detach().to(device=self.device, dtype=torch.float32).reshape(
            -1, self.d_idx
        )
        if int(x.shape[0]) != int(y.shape[0]) or int(x.shape[0]) == 0:
            raise ValueError("prev_residual and actual_target_q must have matching non-empty batch size")

        q_hat = F.linear(x, self.weights[lid])
        cos_before = float(
            F.cosine_similarity(q_hat, y, dim=-1, eps=1e-8).mean().item()
        )

        err = y - q_hat
        x_norm_sq = (x * x).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        grad = (err / x_norm_sq).T @ x / float(x.shape[0])
        self.weights[lid].add_(self.lr * grad)
        self.update_steps[lid] += 1
        return cos_before

    def plan_prefetch_blocks(
        self,
        src_layer: int,
        residual_or_q: torch.Tensor,
        sign_index: GateRQKeySignIndex,
        *,
        top_k_blocks: int,
        seq_id: int = 0,
        n_sink_blocks: int = 4,
        n_local_blocks: int = 32,
        num_valid_blocks: int = 0,
    ) -> tuple[int, torch.Tensor]:
        """Plan asynchronous KV block prefetch for slack target layer using 1-bit GateRQ index."""
        target_layer = int(src_layer) + self.lookahead_horizon
        if (
            target_layer < self.slack_min_layer
            or target_layer >= self.num_layers
            or target_layer >= sign_index.num_layers
            or int(num_valid_blocks) <= 0
        ):
            return -1, torch.empty((0,), dtype=torch.int32, device=sign_index.device)

        q_hat = self.predict_next_query(src_layer, residual_or_q)
        pred_blocks, _scores = sign_index.score_blocks(
            layer_idx=target_layer,
            q=q_hat,
            seq_id=seq_id,
            num_valid_blocks=int(num_valid_blocks),
            top_k=int(top_k_blocks),
            n_sink_blocks=int(n_sink_blocks),
            n_local_blocks=int(n_local_blocks),
        )
        return target_layer, pred_blocks


__all__ = [
    "CSA2_FULL",
    "CSA2_REINDEX",
    "CSA2_REUSE",
    "GateRQKeySignIndex",
    "MLALatentFP4Cache",
    "SlackKVLookaheadController",
    "SparseR4KVCache",
    "compute_raq_mla_dual_role_transform",
    "fuse_raq_mla_weights",
    "has_sparse_kv_ops",
    "mla_dual2p5_decode",
    "mla_dual2p5_pack",
    "mla_dual2p5_pack_ref",
    "mla_dual2p5_unpack_ref",
    "mla_fp4_decode",
    "mla_fp4_pack",
    "mla_indexpool_select",
    "mla_sparse_decode",
    "pack_gaterq_key_signs",
    "qsa_hytopk_select",
    "r4kv_sparse_block_decode",
    "score_gaterq_key_signs",
    "score_vase_eviction",
]
