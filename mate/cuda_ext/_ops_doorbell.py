"""GPU doorbell (KICK/WAIT) and deterministic PSR partial-merge wrappers for mate.cuda_ext."""
from __future__ import annotations

import time
from typing import Any

import torch

from ._build import _use_direct_ext, dtype_to_code, get_cuda_ext, is_available

DOORBELL_MAILBOX_HEADER_WORDS: int = 8
DOORBELL_OFF_KICK_SEQ: int = 0
DOORBELL_OFF_DONE_SEQ: int = 1
DOORBELL_OFF_MISS_COUNT: int = 2
DOORBELL_OFF_LAYER_ID: int = 3
DOORBELL_OFF_STATUS_FLAGS: int = 4
DOORBELL_OFF_MAX_MISSES: int = 5
DOORBELL_OFF_MISS_EIDS: int = 8

DOORBELL_FLAG_HAS_MISSES: int = 1
DOORBELL_FLAG_TIMEOUT: int = 2


def has_doorbell_ops() -> bool:
    """Return True if the compiled CUDA extension exports mate_doorbell kernels."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return (
        hasattr(ext, "mate_cuda_doorbell_kick")
        and hasattr(ext, "mate_cuda_doorbell_wait")
        and hasattr(ext, "mate_cuda_psr_merge_partials")
    )


def alloc_doorbell_mailbox(
    max_misses: int = 64,
    *,
    device: str | torch.device = "cpu",
    pinned: bool = True,
) -> torch.Tensor:
    """Allocate a zero-initialized int32 doorbell mailbox tensor of length 8 + max_misses."""
    if int(max_misses) < 0:
        raise ValueError(f"max_misses must be non-negative, got {max_misses}")
    n_words = DOORBELL_MAILBOX_HEADER_WORDS + int(max_misses)
    dev = torch.device(device)
    if dev.type == "cpu" and pinned and torch.cuda.is_available():
        mb = torch.zeros((n_words,), dtype=torch.int32, pin_memory=True)
    else:
        mb = torch.zeros((n_words,), dtype=torch.int32, device=dev)
    mb[DOORBELL_OFF_MAX_MISSES] = int(max_misses)
    return mb


def read_mailbox_misses(mailbox: torch.Tensor) -> tuple[int, int, list[int]]:
    """Read (kick_seq, layer_id, miss_eids) from a doorbell mailbox."""
    mb = mailbox.detach().cpu() if mailbox.is_cuda else mailbox
    kick_seq = int(mb[DOORBELL_OFF_KICK_SEQ].item())
    miss_count = int(mb[DOORBELL_OFF_MISS_COUNT].item())
    layer_id = int(mb[DOORBELL_OFF_LAYER_ID].item())
    max_cap = max(0, int(mb.numel()) - DOORBELL_MAILBOX_HEADER_WORDS)
    n_read = max(0, min(miss_count, max_cap))
    eids = [int(v) for v in mb[DOORBELL_OFF_MISS_EIDS : DOORBELL_OFF_MISS_EIDS + n_read].tolist()]
    return kick_seq, layer_id, eids


def complete_mailbox_seq(mailbox: torch.Tensor, seq: int) -> None:
    """Publish done_seq = seq to release a waiting GPU or CPU doorbell_wait caller."""
    mailbox[DOORBELL_OFF_DONE_SEQ] = int(seq)


def _i32_wrap_ge(a: int, b: int) -> bool:
    diff = (int(a) - int(b)) & 0xFFFFFFFF
    if diff >= 0x80000000:
        diff -= 0x100000000
    return diff >= 0


def doorbell_kick(
    mailbox: torch.Tensor,
    topk_ids: torch.Tensor,
    slot_table: torch.Tensor,
    *,
    layer_id: int = 0,
    expected_seq: int = -1,
    skip_if_no_miss: bool = False,
    zero_slot_id: int = -1,
) -> int:
    """Publish cold expert misses to the doorbell mailbox before VRAM hot compute.

    Dispatches to the 1-thread CUDA-Graph-safe ``mate_cuda_doorbell_kick`` kernel when
    running on CUDA with the compiled extension; otherwise executes the bit-identical
    PyTorch fallback.
    """
    if mailbox.dtype != torch.int32:
        raise ValueError(f"mailbox must be int32, got {mailbox.dtype}")
    if mailbox.numel() < DOORBELL_MAILBOX_HEADER_WORDS:
        raise ValueError(
            f"mailbox must have at least {DOORBELL_MAILBOX_HEADER_WORDS} words, got {mailbox.numel()}"
        )

    if (
        topk_ids.is_cuda
        and slot_table.is_cuda
        and (mailbox.is_cuda or mailbox.is_pinned())
        and _use_direct_ext()
        and has_doorbell_ops()
    ):
        ext = get_cuda_ext()
        if int(zero_slot_id) >= 0:
            ext.mate_cuda_doorbell_kick(
                mailbox,
                topk_ids.to(dtype=torch.int32).contiguous(),
                slot_table.to(dtype=torch.int32).contiguous(),
                int(layer_id),
                int(expected_seq),
                bool(skip_if_no_miss),
                int(zero_slot_id),
            )
        else:
            ext.mate_cuda_doorbell_kick(
                mailbox,
                topk_ids.to(dtype=torch.int32).contiguous(),
                slot_table.to(dtype=torch.int32).contiguous(),
                int(layer_id),
                int(expected_seq),
                bool(skip_if_no_miss),
            )
        return int(expected_seq)

    # Exact PyTorch CPU/GPU fallback preserving identical mailbox layout and ordering.
    mb_cpu = mailbox.detach().cpu() if mailbox.is_cuda else mailbox
    ids_flat = topk_ids.detach().cpu().reshape(-1).tolist()
    slots_cpu = slot_table.detach().cpu().tolist()
    num_experts = len(slots_cpu)
    max_cap = int(mb_cpu.numel()) - DOORBELL_MAILBOX_HEADER_WORDS
    z_id = int(zero_slot_id)

    cold_set: set[int] = set()
    for raw_eid in ids_flat:
        eid = int(raw_eid)
        if 0 <= eid < num_experts:
            slot_val = int(slots_cpu[eid])
            if slot_val < 0 or (z_id >= 0 and (slot_val & 0x1FFFFFFF) == z_id):
                cold_set.add(eid)
    cold_unique = sorted(cold_set)
    if len(cold_unique) > max_cap:
        cold_unique = cold_unique[:max_cap]
    n_miss = len(cold_unique)

    if n_miss > 0:
        mb_cpu[DOORBELL_OFF_MISS_EIDS : DOORBELL_OFF_MISS_EIDS + n_miss] = torch.tensor(
            cold_unique, dtype=torch.int32
        )
    mb_cpu[DOORBELL_OFF_MISS_COUNT] = n_miss
    mb_cpu[DOORBELL_OFF_LAYER_ID] = int(layer_id)
    mb_cpu[DOORBELL_OFF_STATUS_FLAGS] = DOORBELL_FLAG_HAS_MISSES if n_miss > 0 else 0

    next_seq = (
        int(expected_seq)
        if int(expected_seq) >= 0
        else (int(mb_cpu[DOORBELL_OFF_KICK_SEQ].item()) + 1)
    )
    if skip_if_no_miss and n_miss == 0:
        mb_cpu[DOORBELL_OFF_DONE_SEQ] = next_seq
    mb_cpu[DOORBELL_OFF_KICK_SEQ] = next_seq

    if mailbox.is_cuda:
        mailbox.copy_(mb_cpu.to(device=mailbox.device))
    return next_seq


def build_graph_slot_ids(
    topk_ids: torch.Tensor,
    slot_table: torch.Tensor,
    zero_slot_id: int,
) -> torch.Tensor:
    """Map logical topk_ids to VRAM slab slot indices, remapping cold experts to zero_slot_id."""
    z_id = int(zero_slot_id)
    if z_id < 0:
        raise ValueError(f"zero_slot_id must be >= 0, got {zero_slot_id}")

    if (
        topk_ids.is_cuda
        and slot_table.is_cuda
        and _use_direct_ext()
        and has_doorbell_ops()
        and hasattr(get_cuda_ext(), "mate_cuda_build_graph_slot_ids")
    ):
        ext = get_cuda_ext()
        return ext.mate_cuda_build_graph_slot_ids(
            topk_ids.to(dtype=torch.int32).contiguous(),
            slot_table.to(dtype=torch.int32).contiguous(),
            z_id,
        )

    ids_i32 = topk_ids.to(dtype=torch.int32)
    table_i32 = slot_table.to(device=ids_i32.device, dtype=torch.int32)
    num_experts = int(table_i32.numel())
    valid = (ids_i32 >= 0) & (ids_i32 < num_experts)
    safe_ids = torch.where(valid, ids_i32, torch.zeros_like(ids_i32))
    raw_slots = table_i32[safe_ids.long()] if num_experts > 0 else torch.full_like(ids_i32, -1)
    phys_slots = raw_slots & 0x1FFFFFFF
    is_cold = (~valid) | (raw_slots < 0) | (phys_slots == z_id)
    zero_fill = torch.full_like(ids_i32, z_id)
    return torch.where(is_cold, zero_fill, phys_slots)


def doorbell_wait(
    mailbox: torch.Tensor,
    *,
    expected_seq: int = -1,
    sleep_ns: int = 64,
    max_spins: int = 0,
) -> bool:
    """Wait until mailbox[done_seq] reaches kick_seq (or expected_seq when >= 0).

    Dispatches to the 1-thread CUDA-Graph-safe ``mate_cuda_doorbell_wait`` kernel when
    running on CUDA with the compiled extension; otherwise polls in Python with
    optional bounded spin timeout.
    """
    if mailbox.dtype != torch.int32:
        raise ValueError(f"mailbox must be int32, got {mailbox.dtype}")
    if mailbox.numel() < DOORBELL_MAILBOX_HEADER_WORDS:
        raise ValueError(
            f"mailbox must have at least {DOORBELL_MAILBOX_HEADER_WORDS} words, got {mailbox.numel()}"
        )
    if int(sleep_ns) < 0 or int(max_spins) < 0:
        raise ValueError("sleep_ns and max_spins must be non-negative")

    if (
        (mailbox.is_cuda or (mailbox.is_pinned() and torch.cuda.is_available()))
        and _use_direct_ext()
        and has_doorbell_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_doorbell_wait(
            mailbox,
            int(expected_seq),
            int(sleep_ns),
            int(max_spins),
        )
        return True

    target = (
        int(expected_seq)
        if int(expected_seq) >= 0
        else int(mailbox[DOORBELL_OFF_KICK_SEQ].item())
    )
    spins = 0
    sleep_sec = max(0.0, float(sleep_ns) * 1e-9)
    while True:
        done = int(mailbox[DOORBELL_OFF_DONE_SEQ].item())
        if _i32_wrap_ge(done, target):
            return True
        if int(max_spins) > 0 and spins >= int(max_spins):
            cur_flags = int(mailbox[DOORBELL_OFF_STATUS_FLAGS].item())
            mailbox[DOORBELL_OFF_STATUS_FLAGS] = cur_flags | DOORBELL_FLAG_TIMEOUT
            return False
        spins += 1
        if sleep_sec > 0.0:
            time.sleep(min(sleep_sec, 0.001))


def psr_merge_partials(
    hot_partials: torch.Tensor | None = None,
    hot_eids: torch.Tensor | None = None,
    pcie_partials: torch.Tensor | None = None,
    pcie_eids: torch.Tensor | None = None,
    cpu_partials: torch.Tensor | None = None,
    cpu_eids: torch.Tensor | None = None,
    *,
    hot_weights: torch.Tensor | None = None,
    pcie_weights: torch.Tensor | None = None,
    cpu_weights: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Deterministically merge VRAM-hot, PCIe-cold, and CPU-HRQ-cold partials in ascending logical expert_id order.

    Accumulates FP32 vectors strictly in ascending ``(expert_id, source_id, k_idx)``
    order so any partition of experts across VRAM, PCIe DMA, and CPU Mojo HRQ produces
    ``0.000e+00`` max absolute difference against 100% VRAM-resident execution.
    """
    ref_tensor: torch.Tensor | None = None
    for cand in (hot_partials, pcie_partials, cpu_partials, shared_out, out):
        if cand is not None and cand.numel() > 0:
            ref_tensor = cand
            break
    if ref_tensor is None:
        raise ValueError("at least one non-empty partial, shared_out, or out tensor must be provided")

    target_dtype = (
        out.dtype
        if (out is not None and out.numel() > 0)
        else (out_dtype if out_dtype is not None else ref_tensor.dtype)
    )
    out_code = dtype_to_code(target_dtype)

    # Use native CUDA PSR merge kernel when any source or output is on CUDA and extension is loaded.
    use_cuda = (
        any(
            t is not None and t.is_cuda
            for t in (hot_partials, pcie_partials, cpu_partials, shared_out, out)
        )
        and _use_direct_ext()
        and has_doorbell_ops()
    )
    if use_cuda:
        ext = get_cuda_ext()
        return ext.mate_cuda_psr_merge_partials(
            hot_partials,
            hot_eids.to(dtype=torch.int32) if hot_eids is not None else None,
            pcie_partials,
            pcie_eids.to(dtype=torch.int32) if pcie_eids is not None else None,
            cpu_partials,
            cpu_eids.to(dtype=torch.int32) if cpu_eids is not None else None,
            hot_weights.to(dtype=torch.float32) if hot_weights is not None else None,
            pcie_weights.to(dtype=torch.float32) if pcie_weights is not None else None,
            cpu_weights.to(dtype=torch.float32) if cpu_weights is not None else None,
            shared_out,
            out,
            out_code,
        )

    # Exact PyTorch CPU/GPU reference fallback matching the CUDA kernel's IEEE-754 order.
    sources: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    batch_m: int | None = None
    hidden_size: int | None = None
    target_device = out.device if (out is not None and out.numel() > 0) else ref_tensor.device

    for src_id, (p, e, w) in enumerate(
        (
            (hot_partials, hot_eids, hot_weights),
            (pcie_partials, pcie_eids, pcie_weights),
            (cpu_partials, cpu_eids, cpu_weights),
        )
    ):
        if p is None or p.numel() == 0:
            continue
        if e is None:
            raise ValueError(f"eids must be provided for non-empty source {src_id}")
        if p.ndim != 3 or e.ndim != 2:
            raise ValueError(f"source {src_id} expects partials [M, K, H] and eids [M, K]")
        if p.shape[0] != e.shape[0] or p.shape[1] != e.shape[1]:
            raise ValueError(f"source {src_id} partials/eids shape mismatch")
        if batch_m is None:
            batch_m = int(p.shape[0])
            hidden_size = int(p.shape[2])
        elif int(p.shape[0]) != batch_m or int(p.shape[2]) != hidden_size:
            raise ValueError(f"source {src_id} batch/hidden dimension mismatch")
        if w is not None and w.numel() > 0:
            if w.ndim != 2 or tuple(w.shape) != (batch_m, int(p.shape[1])):
                raise ValueError(f"source {src_id} weights must have shape [M, K]")
        sources.append(
            (
                src_id,
                p.detach().to(device=target_device, dtype=torch.float32),
                e.detach().to(device="cpu", dtype=torch.int32),
                w.detach().to(device="cpu", dtype=torch.float32)
                if (w is not None and w.numel() > 0)
                else None,
            )
        )

    if shared_out is not None and shared_out.numel() > 0:
        if shared_out.ndim != 2:
            raise ValueError(f"shared_out must have shape [M, H], got {tuple(shared_out.shape)}")
        if batch_m is None:
            batch_m = int(shared_out.shape[0])
            hidden_size = int(shared_out.shape[1])
        elif int(shared_out.shape[0]) != batch_m or int(shared_out.shape[1]) != hidden_size:
            raise ValueError("shared_out shape mismatch")

    assert batch_m is not None and hidden_size is not None
    acc_mat = torch.zeros((batch_m, hidden_size), dtype=torch.float32, device=target_device)

    for m in range(batch_m):
        schedule: list[tuple[int, int, int, torch.Tensor, float | None]] = []
        for src_id, p_f32, e_cpu, w_cpu in sources:
            k_len = int(e_cpu.shape[1])
            row_eids = e_cpu[m].tolist()
            for k_idx in range(k_len):
                eid = int(row_eids[k_idx])
                if eid < 0:
                    continue
                w_val = float(w_cpu[m, k_idx].item()) if w_cpu is not None else None
                schedule.append((eid, src_id, k_idx, p_f32[m, k_idx], w_val))
        schedule.sort(key=lambda item: (item[0], item[1], item[2]))
        row_acc = torch.zeros((hidden_size,), dtype=torch.float32, device=target_device)
        for _eid, _src, _k, vec, w_val in schedule:
            contrib = vec if w_val is None else (vec * w_val)
            row_acc = row_acc + contrib
        if shared_out is not None and shared_out.numel() > 0:
            row_acc = row_acc + shared_out[m].to(device=target_device, dtype=torch.float32)
        acc_mat[m] = row_acc

    result = acc_mat.to(dtype=target_dtype)
    if out is not None and out.numel() > 0:
        out.copy_(result)
        return out
    return result


__all__ = [
    "DOORBELL_FLAG_HAS_MISSES",
    "DOORBELL_FLAG_TIMEOUT",
    "DOORBELL_MAILBOX_HEADER_WORDS",
    "DOORBELL_OFF_DONE_SEQ",
    "DOORBELL_OFF_KICK_SEQ",
    "DOORBELL_OFF_LAYER_ID",
    "DOORBELL_OFF_MAX_MISSES",
    "DOORBELL_OFF_MISS_COUNT",
    "DOORBELL_OFF_MISS_EIDS",
    "DOORBELL_OFF_STATUS_FLAGS",
    "alloc_doorbell_mailbox",
    "build_graph_slot_ids",
    "complete_mailbox_seq",
    "doorbell_kick",
    "doorbell_wait",
    "has_doorbell_ops",
    "psr_merge_partials",
    "read_mailbox_misses",
]
