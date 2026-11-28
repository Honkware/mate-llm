"""Grouped MoE CPTC-TQIR CUDA op wrappers and pure-PyTorch fallbacks for mate.cuda_ext."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._hadamard import _fwht_torch_subspace
from ._build import _use_direct_ext, code_to_dtype, dtype_to_code, get_cuda_ext, is_available
from ._ops_gemv import bhsd_to_fwht_i8

MOE_SLOT_MASK = 0x1FFFFFFF
MOE_BITS_SHIFT = 29

_BITS_TO_SLOT_CODE = {0: 0, 2: 1, 3: 2, 4: 3}
_SLOT_CODE_TO_BITS = {0: 0, 1: 2, 2: 3, 3: 4}


def encode_slot_table_entry(slot: int, bits: int = 0) -> int:
    """Pack a physical slot index and optional {2, 3, 4}b code into an int32 slot_table entry."""
    s = int(slot)
    if s < 0:
        return -1
    if s > MOE_SLOT_MASK:
        raise ValueError(f"slot index {s} exceeds 29-bit limit {MOE_SLOT_MASK}")
    b = int(bits)
    if b not in _BITS_TO_SLOT_CODE:
        raise ValueError(f"bits must be 0 (default), 2, 3, or 4, got {bits}")
    return s | (_BITS_TO_SLOT_CODE[b] << MOE_BITS_SHIFT)


def decode_slot_table_entry(raw: int, default_bits: int) -> tuple[int, int]:
    """Decode an int32 slot_table entry into (slot_id, bitwidth); returns (-1, default_bits) if cold."""
    v = int(raw)
    if v < 0:
        return -1, int(default_bits)
    slot = v & MOE_SLOT_MASK
    code = (v >> MOE_BITS_SHIFT) & 0x3
    b = _SLOT_CODE_TO_BITS[code]
    return slot, (int(default_bits) if b == 0 else b)


def moe_activation_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    act_kind: int = 0,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Compute gated MLP activation product for act_kind in {0=SiLU, 1=GeLU, 2=SiTU_clamp, 3=SiTU_tanh}."""
    kind = int(act_kind)
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if kind == 0:
        return F.silu(g) * u
    if kind == 1:
        return F.gelu(g, approximate="tanh") * u
    if kind == 2:
        gc = g.clamp(-float(gate_cap), float(gate_cap))
        uc = u.clamp(-float(up_cap), float(up_cap))
        return F.silu(gc) * uc
    if kind == 3:
        g_cap = float(gate_cap)
        u_cap = float(up_cap)
        gc = g_cap * torch.tanh(g / g_cap) if g_cap > 0.0 else g
        uc = u_cap * torch.tanh(u / u_cap) if u_cap > 0.0 else u
        return gc * torch.sigmoid(g) * uc
    raise ValueError(f"unsupported act_kind {act_kind}; expected 0, 1, 2, or 3")


def _apply_latent_hook(
    x: torch.Tensor,
    proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None,
) -> torch.Tensor:
    if proj is None:
        return x
    if isinstance(proj, torch.Tensor):
        w = proj.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w)
    return proj(x)


def _as_u32_words_2d(packed: torch.Tensor) -> torch.Tensor:
    if packed.dtype == torch.uint8:
        packed = packed.contiguous().view(torch.int32)
    else:
        packed = packed.contiguous()
    if packed.ndim == 1:
        return packed.unsqueeze(0)
    return packed.reshape(packed.shape[0], -1)


def _build_trellis_state_lut_f32(
    lut_f32: torch.Tensor,
    trellis_depth: int,
    a0: int,
    a1: int,
) -> torch.Tensor:
    device = lut_f32.device
    lut = lut_f32.to(torch.float32).reshape(-1)
    n_states = 1 << int(trellis_depth)
    q = torch.arange(n_states, device=device, dtype=torch.int64)
    lut0 = float(lut[0].item())
    if lut0 > 0.0:
        ih4_mult = ((int(a1) & 0xFFFF) << 16) | (int(a0) & 0xFFFF)
        h = (q * ih4_mult) & 0xFFFFFFFF
        bsum = (
            (h & 0xFF)
            + ((h >> 8) & 0xFF)
            + ((h >> 16) & 0xFF)
            + ((h >> 24) & 0xFF)
        )
        return (bsum.to(torch.float32) - 510.0) * lut0
    x0 = ((q * int(a0)) & 0xFFFF) >> 10
    x1 = ((q * int(a1)) & 0xFFFF) >> 10
    idx = x0 + x1
    is_neg = idx >= 64
    lut_i = torch.where(is_neg, 126 - idx, idx).clamp(0, 63)
    vals = lut[lut_i]
    return torch.where(is_neg, -vals, vals)


def _decode_trellis_slot_matrix_f32(
    slot_words_i32: torch.Tensor,
    slot_scales: torch.Tensor,
    state_lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
) -> torch.Tensor:
    tile_rows = 256 // int(subspace_dim)
    n_row_blocks = (int(out_features) + tile_rows - 1) // tile_rows
    n_groups = int(padded_in) // int(subspace_dim)
    n_tiles = n_row_blocks * n_groups
    words_per_tile = 8 * int(bits)
    total_bits = 256 * int(bits)
    m_bits = int(trellis_depth) - int(bits)
    u_mask = (1 << int(trellis_depth)) - 1
    device = slot_words_i32.device

    words = (
        slot_words_i32[: n_tiles * words_per_tile]
        .to(torch.int64)
        .bitwise_and(0xFFFFFFFF)
        .reshape(n_tiles, words_per_tile)
    )
    elem_idx = torch.arange(256, device=device, dtype=torch.int64)
    bit_pos = (elem_idx * int(bits) - m_bits) % total_bits
    w0_idx = bit_pos >> 5
    w1_idx = (w0_idx + 1) % words_per_tile
    b_off = bit_pos & 31

    lo = words[:, w0_idx]
    hi = words[:, w1_idx]
    win = (lo >> b_off) | (hi << (32 - b_off))
    q = win & u_mask

    sc = slot_scales[:n_tiles].to(torch.float32).unsqueeze(-1)
    decoded = state_lut_f32[q] * sc
    mat = (
        decoded.reshape(n_row_blocks, n_groups, tile_rows, int(subspace_dim))
        .permute(0, 2, 1, 3)
        .reshape(n_row_blocks * tile_rows, int(padded_in))
    )
    return mat[: int(out_features), :]


def _quantize_rot_groups_i8(
    x_rot: torch.Tensor,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, padded = x_rot.shape
    n_groups = padded // int(subspace_dim)
    xg = x_rot.to(torch.float32).reshape(m, n_groups, int(subspace_dim))
    amax = xg.abs().amax(dim=-1, keepdim=True)
    active = amax > 1e-8
    scales = torch.where(active, amax / 127.0, torch.ones_like(amax))
    inv = torch.where(active, 127.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    q = torch.round(xg * inv).clamp(-127.0, 127.0).to(torch.int8).reshape(m, padded)
    return q, scales.squeeze(-1).contiguous()


def moe_route_topk_ref(
    router_logits: torch.Tensor,
    top_k: int,
    routing_mode: int = 0,
    router_bias: torch.Tensor | None = None,
    route_scale: float = 1.0,
    renorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference top-k MoE router (softmax or sigmoid + router_bias + route_scale)."""
    if router_logits.ndim != 2:
        raise ValueError(f"router_logits must be 2D [M, E], got shape {tuple(router_logits.shape)}")
    m, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    k = int(top_k)
    if k < 1 or k > num_experts:
        raise ValueError(f"top_k ({k}) must be in [1, {num_experts}]")
    mode = int(routing_mode)
    if mode not in (0, 1):
        raise ValueError(f"routing_mode must be 0 or 1, got {routing_mode}")

    logits_f32 = router_logits.to(torch.float32)
    if m == 0:
        return (
            torch.empty((0, k), dtype=torch.int32, device=router_logits.device),
            torch.empty((0, k), dtype=torch.float32, device=router_logits.device),
        )

    if mode == 0:
        top_vals, top_idx = torch.topk(logits_f32, k=k, dim=-1, largest=True, sorted=True)
        if renorm:
            weights = torch.softmax(top_vals, dim=-1) * float(route_scale)
        else:
            probs = torch.softmax(logits_f32, dim=-1)
            weights = probs.gather(-1, top_idx) * float(route_scale)
        return top_idx.to(torch.int32).contiguous(), weights.to(torch.float32).contiguous()

    raw_scores = torch.sigmoid(logits_f32)
    if router_bias is not None:
        bias_f32 = router_bias.to(device=router_logits.device, dtype=torch.float32).reshape(1, -1)
        if bias_f32.shape[1] != num_experts:
            raise ValueError(
                f"router_bias size ({bias_f32.shape[1]}) must match num_experts ({num_experts})"
            )
        sel_scores = raw_scores + bias_f32
    else:
        sel_scores = raw_scores

    _, top_idx = torch.topk(sel_scores, k=k, dim=-1, largest=True, sorted=True)
    # Auxiliary-loss-free bias routing gathers unbiased sigmoid scores for gating weights.
    gathered = raw_scores.gather(-1, top_idx)
    if renorm:
        denom = gathered.sum(dim=-1, keepdim=True)
        weights = torch.where(denom > 1e-20, gathered / denom.clamp(min=1e-20), torch.zeros_like(gathered))
        weights = weights * float(route_scale)
    else:
        weights = gathered * float(route_scale)
    return top_idx.to(torch.int32).contiguous(), weights.to(torch.float32).contiguous()


def moe_group_sort_ref(
    topk_ids: torch.Tensor,
    slot_table: torch.Tensor,
    n_hot_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference counting sort grouping active (m, k) jobs by physical slot_id."""
    device = topk_ids.device
    ids_flat = topk_ids.reshape(-1).detach().cpu().tolist()
    slot_cpu = slot_table.reshape(-1).detach().cpu().tolist()
    num_experts = len(slot_cpu)
    total_jobs = len(ids_flat)
    n_slots = int(n_hot_slots)

    buckets: list[list[int]] = [[] for _ in range(n_slots)]
    for job_idx, eid in enumerate(ids_flat):
        e = int(eid)
        if 0 <= e < num_experts:
            raw_s = int(slot_cpu[e])
            if raw_s >= 0:
                slot = raw_s & MOE_SLOT_MASK
                if slot < n_slots:
                    buckets[slot].append(job_idx)

    sorted_jobs = [-1] * total_jobs
    offsets = [0] * (n_slots + 1)
    active = [-1] * n_slots
    running = 0
    n_act = 0
    for s in range(n_slots):
        offsets[s] = running
        if buckets[s]:
            active[n_act] = s
            n_act += 1
            for j in buckets[s]:
                sorted_jobs[running] = j
                running += 1
    offsets[n_slots] = running

    return (
        torch.tensor(sorted_jobs, dtype=torch.int32, device=device),
        torch.tensor(offsets, dtype=torch.int32, device=device),
        torch.tensor(active, dtype=torch.int32, device=device),
        torch.tensor([n_act], dtype=torch.int32, device=device),
    )


def grouped_moe_trellis_i8_ref(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    slot_bits: torch.Tensor | None = None,
    act_kind: int = 0,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch expert-centric grouped CPTC-TQIR MoE reference (CPU/GPU)."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, orig_shape[-1])
    x_sc_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(x_2d.shape[0], -1)
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)

    batch_m, padded_in = int(x_2d.shape[0]), int(x_2d.shape[1])
    top_k = int(ids_2d.shape[1])
    device = x_2d.device
    target_dtype = (
        (torch.bfloat16 if device.type == "cuda" else torch.float32)
        if out_dtype is None
        else out_dtype
    )

    gu_words = _as_u32_words_2d(gate_up_packed)
    dn_words = _as_u32_words_2d(down_packed)
    n_hot_slots = int(gu_words.shape[0])
    if batch_m == 0 or top_k == 0 or n_hot_slots == 0:
        y_empty = torch.zeros((batch_m, int(hidden_size)), dtype=target_dtype, device=device)
        return y_empty if len(orig_shape) <= 2 else y_empty.reshape(*orig_shape[:-1], int(hidden_size))

    gu_scales = gate_up_scales.reshape(n_hot_slots, -1).to(torch.float32)
    dn_scales = down_scales.reshape(n_hot_slots, -1).to(torch.float32)

    sub_dim = int(subspace_dim)
    n_groups_in = padded_in // sub_dim
    padded_ff = ((int(inter_size) + sub_dim - 1) // sub_dim) * sub_dim
    signs_per_slot = down_signs_in.ndim == 2 and int(down_signs_in.shape[0]) == n_hot_slots

    x_f32 = (
        x_2d.to(torch.float32).reshape(batch_m, n_groups_in, sub_dim)
        * x_sc_2d.to(torch.float32).reshape(batch_m, n_groups_in, 1)
    ).reshape(batch_m, padded_in)

    state_lut = _build_trellis_state_lut_f32(lut_f32, int(trellis_depth), int(a0), int(a1))
    sorted_jobs, slot_offsets, active_slots, num_active = moe_group_sort_ref(
        ids_2d, slot_table, n_hot_slots
    )

    slot_cpu = slot_table.reshape(-1).detach().cpu().tolist()
    slot_bits_cpu = (
        slot_bits.reshape(-1).detach().cpu().tolist()
        if (slot_bits is not None and slot_bits.numel() > 0)
        else None
    )
    ids_flat = ids_2d.reshape(-1).detach().cpu().tolist()
    sorted_jobs_cpu = sorted_jobs.detach().cpu().tolist()
    offsets_cpu = slot_offsets.detach().cpu().tolist()
    active_cpu = active_slots.detach().cpu().tolist()
    n_act = int(num_active.item())

    total_jobs = batch_m * top_k
    job_out = torch.zeros((total_jobs, int(hidden_size)), dtype=torch.float32, device=device)

    for act_idx in range(n_act):
        slot = active_cpu[act_idx]
        j_start = offsets_cpu[slot]
        j_end = offsets_cpu[slot + 1]
        if j_end <= j_start:
            continue
        jobs = sorted_jobs_cpu[j_start:j_end]
        first_eid = int(ids_flat[jobs[0]])
        if slot_bits_cpu is not None:
            sb = int(slot_bits_cpu[slot])
            slot_b = sb if sb in (2, 3, 4) else int(bits)
        else:
            _, slot_b = decode_slot_table_entry(slot_cpu[first_eid], int(bits))

        w_gu = _decode_trellis_slot_matrix_f32(
            gu_words[slot],
            gu_scales[slot],
            state_lut,
            2 * int(inter_size),
            padded_in,
            sub_dim,
            slot_b,
            int(trellis_depth),
        )
        w_dn = _decode_trellis_slot_matrix_f32(
            dn_words[slot],
            dn_scales[slot],
            state_lut,
            int(hidden_size),
            padded_ff,
            sub_dim,
            slot_b,
            int(trellis_depth),
        )

        tok_indices = torch.tensor([j // top_k for j in jobs], dtype=torch.long, device=device)
        x_slot = x_f32.index_select(0, tok_indices)
        gu_out = F.linear(x_slot, w_gu)
        gate_part = gu_out[:, : int(inter_size)]
        up_part = gu_out[:, int(inter_size) :]
        act_out = moe_activation_mul(
            gate_part, up_part, act_kind=int(act_kind), gate_cap=float(gate_cap), up_cap=float(up_cap)
        )

        if padded_ff > int(inter_size):
            act_pad = F.pad(act_out, (0, padded_ff - int(inter_size)))
        else:
            act_pad = act_out

        signs = (
            down_signs_in[slot, :padded_ff]
            if signs_per_slot
            else down_signs_in.reshape(-1)[:padded_ff]
        ).to(device=device, dtype=torch.float32)

        rot_ff = _fwht_torch_subspace(act_pad, signs, sub_dim, inverse=False)
        mid_i8, mid_sc = _quantize_rot_groups_i8(rot_ff, sub_dim)
        n_groups_ff = padded_ff // sub_dim
        mid_deq = (
            mid_i8.to(torch.float32).reshape(len(jobs), n_groups_ff, sub_dim)
            * mid_sc.to(torch.float32).reshape(len(jobs), n_groups_ff, 1)
        ).reshape(len(jobs), padded_ff)
        dn_out = F.linear(mid_deq, w_dn)

        job_indices = torch.tensor(jobs, dtype=torch.long, device=device)
        job_out.index_copy_(0, job_indices, dn_out)

    # Stage 4: deterministic PSR (ascending logical expert_id) or slot-order weighted reduction.
    w_cpu = w_2d.detach().cpu().to(torch.float32)
    ids_cpu = ids_2d.detach().cpu().tolist()
    num_experts = len(slot_cpu)
    y_out = torch.zeros((batch_m, int(hidden_size)), dtype=torch.float32, device=device)

    for m in range(batch_m):
        pairs: list[tuple[int, int]] = []
        for k_idx in range(top_k):
            eid = int(ids_cpu[m][k_idx])
            if 0 <= eid < num_experts:
                raw_s = int(slot_cpu[eid])
                if raw_s >= 0 and (raw_s & MOE_SLOT_MASK) < n_hot_slots:
                    pairs.append((eid, k_idx))
        if deterministic_psr:
            pairs.sort(key=lambda item: (item[0], item[1]))
        acc = torch.zeros((int(hidden_size),), dtype=torch.float32, device=device)
        for _, k_idx in pairs:
            acc = acc + job_out[m * top_k + k_idx] * float(w_cpu[m, k_idx].item())
        y_out[m] = acc

    y_typed = y_out.to(dtype=target_dtype)
    if len(orig_shape) <= 2:
        return y_typed
    return y_typed.reshape(*orig_shape[:-1], int(hidden_size))


# torch.library custom_op registrations (CUDA Graph & torch.compile safe)


@torch.library.custom_op("mate::grouped_moe_trellis_ffn", mutates_args=())
def _op_grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_grouped_moe_trellis_ffn(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        gate_up_packed,
        gate_up_scales,
        down_packed,
        down_scales,
        down_signs_in,
        lut_f32,
        int(hidden_size),
        int(inter_size),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(act_kind),
        int(out_dtype_code),
        bool(deterministic_psr),
    )


@_op_grouped_moe_trellis_ffn.register_fake
def _fake_grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    return torch.empty(
        (x_rot_i8.shape[0], int(hidden_size)),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot_i8.device,
    )


@torch.library.custom_op("mate::grouped_moe_trellis_i8", mutates_args=())
def _op_grouped_moe_trellis_i8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    slot_bits: torch.Tensor | None,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
    mixed_slot_table: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        gate_up_packed,
        gate_up_scales,
        down_packed,
        down_scales,
        down_signs_in,
        lut_f32,
        slot_bits,
        int(hidden_size),
        int(inter_size),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(act_kind),
        float(gate_cap),
        float(up_cap),
        int(out_dtype_code),
        bool(deterministic_psr),
        bool(mixed_slot_table),
    )


@_op_grouped_moe_trellis_i8.register_fake
def _fake_grouped_moe_trellis_i8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    slot_bits: torch.Tensor | None,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
    mixed_slot_table: bool,
) -> torch.Tensor:
    return torch.empty(
        (x_rot_i8.shape[0], int(hidden_size)),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot_i8.device,
    )


@torch.library.custom_op("mate::moe_route_topk", mutates_args=())
def _op_moe_route_topk(
    router_logits: torch.Tensor,
    top_k: int,
    routing_mode: int,
    router_bias: torch.Tensor | None,
    route_scale: float,
    renorm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.mate_cuda_moe_route_topk(
        router_logits,
        int(top_k),
        int(routing_mode),
        router_bias,
        float(route_scale),
        bool(renorm),
    )


@_op_moe_route_topk.register_fake
def _fake_moe_route_topk(
    router_logits: torch.Tensor,
    top_k: int,
    routing_mode: int,
    router_bias: torch.Tensor | None,
    route_scale: float,
    renorm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = router_logits.shape[0]
    k = int(top_k)
    return (
        torch.empty((m, k), dtype=torch.int32, device=router_logits.device),
        torch.empty((m, k), dtype=torch.float32, device=router_logits.device),
    )


# Public Python dispatch wrappers


def moe_route_topk(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    routing_mode: int = 0,
    router_bias: torch.Tensor | None = None,
    route_scale: float = 1.0,
    renorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route tokens to top-k experts via softmax (mode=0) or sigmoid+bias+scale (mode=1)."""
    orig_shape = router_logits.shape
    logits_2d = router_logits if router_logits.ndim == 2 else router_logits.reshape(-1, orig_shape[-1])

    if not logits_2d.is_meta and (not logits_2d.is_cuda or not is_available()):
        ids_2d, w_2d = moe_route_topk_ref(
            logits_2d,
            int(top_k),
            routing_mode=int(routing_mode),
            router_bias=router_bias,
            route_scale=float(route_scale),
            renorm=bool(renorm),
        )
    elif _use_direct_ext() and not logits_2d.is_meta:
        ext = get_cuda_ext()
        ids_2d, w_2d = ext.mate_cuda_moe_route_topk(
            logits_2d,
            int(top_k),
            int(routing_mode),
            router_bias,
            float(route_scale),
            bool(renorm),
        )
    else:
        ids_2d, w_2d = torch.ops.mate.moe_route_topk(
            logits_2d,
            int(top_k),
            int(routing_mode),
            router_bias,
            float(route_scale),
            bool(renorm),
        )

    if len(orig_shape) <= 2:
        return ids_2d, w_2d
    return (
        ids_2d.reshape(*orig_shape[:-1], int(top_k)),
        w_2d.reshape(*orig_shape[:-1], int(top_k)),
    )


def moe_group_sort(
    topk_ids: torch.Tensor,
    slot_table: torch.Tensor,
    n_hot_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group active (m, k) expert jobs by physical slot_id (CUDA kernel or CPU fallback)."""
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(-1, topk_ids.shape[-1])
    if ids_2d.is_cuda and is_available():
        ext = get_cuda_ext()
        return ext.mate_cuda_moe_group_sort(ids_2d, slot_table, int(n_hot_slots))
    return moe_group_sort_ref(ids_2d, slot_table, int(n_hot_slots))


def moe_prealloc_workspace(
    max_jobs: int,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    max_slots: int,
    device_index: int = -1,
) -> None:
    """Preallocate per-stream CUDA-Graph-safe MoE scratch workspace (no-op without CUDA ext)."""
    if is_available():
        ext = get_cuda_ext()
        ext.mate_cuda_moe_prealloc_workspace(
            int(max_jobs),
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(max_slots),
            int(device_index),
        )


def grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int = 0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
) -> torch.Tensor:
    """CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN dispatch wrapper."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, orig_shape[-1])
    x_sc_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(x_2d.shape[0], -1)
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)
    if gate_up_packed.dtype == torch.uint8:
        gate_up_packed = gate_up_packed.contiguous().view(torch.int32)
    if down_packed.dtype == torch.uint8:
        down_packed = down_packed.contiguous().view(torch.int32)
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)

    if not x_2d.is_meta and (not x_2d.is_cuda or not is_available()):
        y_2d = grouped_moe_trellis_i8_ref(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            act_kind=int(act_kind),
            out_dtype=code_to_dtype(int(code)),
            deterministic_psr=bool(deterministic_psr),
        )
    elif _use_direct_ext() and not x_2d.is_meta:
        ext = get_cuda_ext()
        y_2d = ext.mate_cuda_grouped_moe_trellis_ffn(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            int(code),
            bool(deterministic_psr),
        )
    else:
        y_2d = torch.ops.mate.grouped_moe_trellis_ffn(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            int(code),
            bool(deterministic_psr),
        )

    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(hidden_size))


def grouped_moe_trellis_i8(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    *,
    slot_bits: torch.Tensor | None = None,
    act_kind: int = 0,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
    mixed_slot_table: bool = False,
    router_logits: torch.Tensor | None = None,
    top_k: int | None = None,
    routing_mode: int = 0,
    router_bias: torch.Tensor | None = None,
    route_scale: float = 1.0,
    renorm: bool = True,
    latent_post_proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None = None,
) -> torch.Tensor:
    """Expert-centric grouped T2TC/DP4A MoE FFN with mixed-bit slots, SiTU, routing, and LatentMoE hook."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, orig_shape[-1])
    x_sc_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(x_2d.shape[0], -1)

    if topk_ids is None or topk_weights is None:
        if router_logits is None or top_k is None:
            raise ValueError(
                "must provide either (topk_ids, topk_weights) or (router_logits, top_k)"
            )
        topk_ids, topk_weights = moe_route_topk(
            router_logits,
            int(top_k),
            routing_mode=int(routing_mode),
            router_bias=router_bias,
            route_scale=float(route_scale),
            renorm=bool(renorm),
        )

    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)
    if gate_up_packed.dtype == torch.uint8:
        gate_up_packed = gate_up_packed.contiguous().view(torch.int32)
    if down_packed.dtype == torch.uint8:
        down_packed = down_packed.contiguous().view(torch.int32)
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)

    if not x_2d.is_meta and (not x_2d.is_cuda or not is_available()):
        y_2d = grouped_moe_trellis_i8_ref(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            slot_bits=slot_bits,
            act_kind=int(act_kind),
            gate_cap=float(gate_cap),
            up_cap=float(up_cap),
            out_dtype=code_to_dtype(int(code)),
            deterministic_psr=bool(deterministic_psr),
        )
    elif _use_direct_ext() and not x_2d.is_meta:
        ext = get_cuda_ext()
        y_2d = ext.mate_cuda_grouped_moe_trellis_i8(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            slot_bits,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            float(gate_cap),
            float(up_cap),
            int(code),
            bool(deterministic_psr),
            bool(mixed_slot_table),
        )
    else:
        y_2d = torch.ops.mate.grouped_moe_trellis_i8(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            slot_bits,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            float(gate_cap),
            float(up_cap),
            int(code),
            bool(deterministic_psr),
            bool(mixed_slot_table),
        )

    y_2d = _apply_latent_hook(y_2d, latent_post_proj)
    out_dim = int(y_2d.shape[-1])
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_dim)


def latent_moe_trellis_i8(
    x: torch.Tensor,
    input_signs_in: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    expert_dim_out: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    *,
    topk_ids: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    router_logits: torch.Tensor | None = None,
    router_proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None = None,
    top_k: int | None = None,
    routing_mode: int = 0,
    router_bias: torch.Tensor | None = None,
    route_scale: float = 1.0,
    renorm: bool = True,
    latent_pre_proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None = None,
    latent_post_proj: Callable[[torch.Tensor], torch.Tensor] | nn.Module | torch.Tensor | None = None,
    route_on_latent: bool = False,
    slot_bits: torch.Tensor | None = None,
    act_kind: int = 0,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
    mixed_slot_table: bool = False,
) -> torch.Tensor:
    """LatentMoE wrapper: optional pre-projection (H -> D_lat), FWHT+INT8, grouped MoE, post-projection."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    x_lat = _apply_latent_hook(x_2d, latent_pre_proj)

    if topk_ids is None or topk_weights is None:
        if router_logits is None:
            if router_proj is None:
                raise ValueError(
                    "must provide (topk_ids, topk_weights), router_logits, or router_proj"
                )
            route_in = x_lat if route_on_latent else x_2d
            router_logits = _apply_latent_hook(route_in, router_proj)
        if top_k is None:
            raise ValueError("top_k is required when routing from router_logits or router_proj")
        topk_ids, topk_weights = moe_route_topk(
            router_logits,
            int(top_k),
            routing_mode=int(routing_mode),
            router_bias=router_bias,
            route_scale=float(route_scale),
            renorm=bool(renorm),
        )

    sub_dim = int(subspace_dim)
    in_dim = int(x_lat.shape[-1])
    padded_in = ((in_dim + sub_dim - 1) // sub_dim) * sub_dim
    if (
        x_lat.is_cuda
        and is_available()
        and sub_dim in (64, 128)
        and x_lat.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and padded_in > 0
        and input_signs_in.numel() >= padded_in
    ):
        signs_1d = input_signs_in.reshape(-1)[:padded_in]
        if signs_1d.device != x_lat.device or signs_1d.dtype not in (torch.int8, torch.float32):
            signs_1d = signs_1d.to(device=x_lat.device, dtype=torch.float32)
        x_i8_3d, x_sc_3d = bhsd_to_fwht_i8(
            x_lat.unsqueeze(0).unsqueeze(0),
            signs_1d,
            padded_in,
            sub_dim,
        )
        x_rot_i8 = x_i8_3d.squeeze(0)
        x_scales = x_sc_3d.squeeze(0)
    else:
        x_pad = F.pad(x_lat.to(torch.float32), (0, padded_in - in_dim)) if padded_in > in_dim else x_lat.to(torch.float32)
        signs = input_signs_in.reshape(-1)[:padded_in].to(device=x_lat.device, dtype=torch.float32)
        x_rot = _fwht_torch_subspace(x_pad, signs, sub_dim, inverse=False)
        x_rot_i8, x_scales = _quantize_rot_groups_i8(x_rot, sub_dim)

    y_2d = grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        gate_up_packed,
        gate_up_scales,
        down_packed,
        down_scales,
        down_signs_in,
        lut_f32,
        int(expert_dim_out),
        int(inter_size),
        sub_dim,
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        slot_bits=slot_bits,
        act_kind=int(act_kind),
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        out_dtype=out_dtype,
        deterministic_psr=bool(deterministic_psr),
        mixed_slot_table=bool(mixed_slot_table),
        latent_post_proj=latent_post_proj,
    )
    out_dim = int(y_2d.shape[-1])
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_dim)


_NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _apply_moe_act_mul_optcap(
    gate: torch.Tensor,
    up: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    kind = int(act_kind)
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if kind == 0:
        return F.silu(g) * u
    if kind == 1:
        return F.gelu(g, approximate="tanh") * u
    if kind == 2:
        gc = g.clamp(-float(gate_cap), float(gate_cap)) if float(gate_cap) > 0.0 else g
        uc = u.clamp(-float(up_cap), float(up_cap)) if float(up_cap) > 0.0 else u
        return F.silu(gc) * uc
    if kind == 3:
        g_cap = float(gate_cap)
        u_cap = float(up_cap)
        gc = (g_cap * torch.tanh(g / g_cap)) if g_cap > 0.0 else g
        uc = (u_cap * torch.tanh(u / u_cap)) if u_cap > 0.0 else u
        return gc * torch.sigmoid(g) * uc
    raise ValueError(f"unsupported act_kind {act_kind}; expected 0, 1, 2, or 3")


def _decode_e4m3fn_to_f32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float8_e4m3fn:
        return t.to(torch.float32)
    if t.dtype in (torch.uint8, torch.int8):
        return t.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    if t.is_floating_point():
        return t.to(torch.float32)
    raise TypeError(f"unsupported FP8 E4M3FN tensor dtype {t.dtype}")


def _decode_ue8m0_to_f32(t: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "float8_e8m0fnu") and t.dtype == torch.float8_e8m0fnu:
        raw = t.contiguous().view(torch.uint8)
    elif t.dtype == torch.uint8:
        raw = t.contiguous()
    elif t.dtype == torch.int8:
        raw = t.contiguous().view(torch.uint8)
    elif t.is_floating_point():
        return t.to(torch.float32)
    else:
        raise TypeError(f"unsupported UE8M0 scale dtype {t.dtype}")
    exp = raw.to(torch.int32)
    vals = torch.ldexp(torch.ones(exp.shape, dtype=torch.float32, device=t.device), exp - 127)
    return torch.where(raw == 255, torch.zeros_like(vals), vals)


def _dequantize_nvfp4_expert_f32(
    packed_e: torch.Tensor,
    scale_e: torch.Tensor,
    outer_scale_val: float,
    lut: torch.Tensor,
) -> torch.Tensor:
    lo = (packed_e & 0x0F).to(torch.int64)
    hi = ((packed_e >> 4) & 0x0F).to(torch.int64)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(packed_e.shape[0], packed_e.shape[1] * 2)
    vals = lut[nibbles]
    sc = _decode_e4m3fn_to_f32(scale_e)
    n_blocks = sc.shape[-1]
    out = (vals.reshape(packed_e.shape[0], n_blocks, 16) * sc.unsqueeze(-1)).reshape(
        packed_e.shape[0], n_blocks * 16
    )
    return out * float(outer_scale_val)


def _dequantize_mxfp8_expert_f32(
    w_fp8_e: torch.Tensor,
    scale_e: torch.Tensor,
) -> torch.Tensor:
    w_f32 = _decode_e4m3fn_to_f32(w_fp8_e)
    sc = _decode_ue8m0_to_f32(scale_e)
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    exp_cols = (cols + 31) // 32
    rows_2d = (rows + 31) // 32
    if int(sc.shape[1]) != exp_cols:
        raise ValueError(
            f"MXFP8 scale last dim {sc.shape[1]} does not match ceil({cols}/32)={exp_cols}"
        )
    if int(sc.shape[0]) == rows:
        sc_full = sc.repeat_interleave(32, dim=1)[:, :cols]
    elif int(sc.shape[0]) == rows_2d:
        sc_full = sc.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)[:rows, :cols]
    else:
        raise ValueError(
            f"MXFP8 scale dim 0 ({sc.shape[0]}) must be {rows} (1D [1,32]) or {rows_2d} (2D [32,32])"
        )
    return w_f32 * sc_full


def _psr_reduce_job_out(
    job_out: torch.Tensor,
    ids_2d: torch.Tensor,
    w_2d: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    batch_m = int(ids_2d.shape[0])
    top_k = int(ids_2d.shape[1])
    device = job_out.device
    ids_cpu = ids_2d.detach().cpu().tolist()
    w_cpu = w_2d.detach().cpu().to(torch.float32)
    y_out = torch.zeros((batch_m, int(hidden_size)), dtype=torch.float32, device=device)

    for m in range(batch_m):
        pairs: list[tuple[int, int]] = []
        for k_idx in range(top_k):
            eid = int(ids_cpu[m][k_idx])
            if 0 <= eid < num_experts:
                pairs.append((eid, k_idx))
        if deterministic_psr:
            pairs.sort(key=lambda item: (item[0], item[1]))
        acc = torch.zeros((int(hidden_size),), dtype=torch.float32, device=device)
        for _, k_idx in pairs:
            acc = acc + job_out[m * top_k + k_idx] * float(w_cpu[m, k_idx].item())
        y_out[m] = acc
    return y_out


def grouped_moe_nvfp4_ref(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_outer_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_outer_scale: torch.Tensor,
    *,
    act_kind: int = 0,
    gate_cap: float = 0.0,
    up_cap: float = 0.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
    bf16_mid: bool = False,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for grouped top-k NVFP4 MoE FFN (CPU/GPU)."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)

    batch_m, hidden_size = int(x_2d.shape[0]), int(x_2d.shape[1])
    top_k = int(ids_2d.shape[1])
    num_experts = int(w13_packed.shape[0])
    two_inter = int(w13_packed.shape[1])
    if two_inter <= 0 or (two_inter % 2) != 0:
        raise ValueError(f"w13_packed dim 1 must be even 2*F, got {two_inter}")
    inter_size = two_inter // 2

    target_dtype = x.dtype if out_dtype is None else out_dtype
    device = x_2d.device
    if batch_m == 0 or top_k == 0 or num_experts == 0:
        y_empty = torch.zeros((batch_m, hidden_size), dtype=target_dtype, device=device)
        return y_empty if len(orig_shape) <= 2 else y_empty.reshape(*orig_shape[:-1], hidden_size)

    x_f32 = x_2d.to(torch.float32)
    lut = torch.tensor(_NVFP4_E2M1_TABLE, dtype=torch.float32, device=device)
    w13_os = w13_outer_scale.to(device=device, dtype=torch.float32).reshape(-1)
    w2_os = w2_outer_scale.to(device=device, dtype=torch.float32).reshape(-1)
    if w13_os.numel() == 1 and num_experts > 1:
        w13_os = w13_os.expand(num_experts)
    if w2_os.numel() == 1 and num_experts > 1:
        w2_os = w2_os.expand(num_experts)

    ids_flat = ids_2d.reshape(-1).detach().cpu().tolist()
    buckets: dict[int, list[int]] = {}
    for job_idx, eid_raw in enumerate(ids_flat):
        eid = int(eid_raw)
        if 0 <= eid < num_experts:
            buckets.setdefault(eid, []).append(job_idx)

    total_jobs = batch_m * top_k
    job_out = torch.zeros((total_jobs, hidden_size), dtype=torch.float32, device=device)

    for eid, jobs in buckets.items():
        w13_e = _dequantize_nvfp4_expert_f32(
            w13_packed[eid], w13_scale[eid], float(w13_os[eid].item()), lut
        )
        w2_e = _dequantize_nvfp4_expert_f32(
            w2_packed[eid], w2_scale[eid], float(w2_os[eid].item()), lut
        )
        tok_idx = torch.tensor([j // top_k for j in jobs], dtype=torch.long, device=device)
        x_e = x_f32.index_select(0, tok_idx)
        gu = F.linear(x_e, w13_e)
        mid = _apply_moe_act_mul_optcap(
            gu[:, :inter_size], gu[:, inter_size:], int(act_kind), float(gate_cap), float(up_cap)
        )
        if bf16_mid:
            mid = mid.to(torch.bfloat16).to(torch.float32)
        dn = F.linear(mid, w2_e)
        job_idx_t = torch.tensor(jobs, dtype=torch.long, device=device)
        job_out.index_copy_(0, job_idx_t, dn)

    y_f32 = _psr_reduce_job_out(
        job_out, ids_2d, w_2d, num_experts, hidden_size, bool(deterministic_psr)
    )
    y_typed = y_f32.to(dtype=target_dtype)
    if len(orig_shape) <= 2:
        return y_typed
    return y_typed.reshape(*orig_shape[:-1], hidden_size)


def grouped_moe_mxfp8_ref(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    act_kind: int = 0,
    gate_cap: float = 0.0,
    up_cap: float = 0.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
    bf16_mid: bool = False,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for grouped top-k MXFP8 MoE FFN (2D [32,32] and 1D [1,32] scales)."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)

    batch_m, hidden_size = int(x_2d.shape[0]), int(x_2d.shape[1])
    top_k = int(ids_2d.shape[1])
    num_experts = int(w13_fp8.shape[0])
    two_inter = int(w13_fp8.shape[1])
    if two_inter <= 0 or (two_inter % 2) != 0:
        raise ValueError(f"w13_fp8 dim 1 must be even 2*F, got {two_inter}")
    inter_size = two_inter // 2

    target_dtype = x.dtype if out_dtype is None else out_dtype
    device = x_2d.device
    if batch_m == 0 or top_k == 0 or num_experts == 0:
        y_empty = torch.zeros((batch_m, hidden_size), dtype=target_dtype, device=device)
        return y_empty if len(orig_shape) <= 2 else y_empty.reshape(*orig_shape[:-1], hidden_size)

    x_f32 = x_2d.to(torch.float32)
    ids_flat = ids_2d.reshape(-1).detach().cpu().tolist()
    buckets: dict[int, list[int]] = {}
    for job_idx, eid_raw in enumerate(ids_flat):
        eid = int(eid_raw)
        if 0 <= eid < num_experts:
            buckets.setdefault(eid, []).append(job_idx)

    total_jobs = batch_m * top_k
    job_out = torch.zeros((total_jobs, hidden_size), dtype=torch.float32, device=device)

    for eid, jobs in buckets.items():
        w13_e = _dequantize_mxfp8_expert_f32(w13_fp8[eid], w13_scale[eid])
        w2_e = _dequantize_mxfp8_expert_f32(w2_fp8[eid], w2_scale[eid])
        tok_idx = torch.tensor([j // top_k for j in jobs], dtype=torch.long, device=device)
        x_e = x_f32.index_select(0, tok_idx)
        gu = F.linear(x_e, w13_e)
        mid = _apply_moe_act_mul_optcap(
            gu[:, :inter_size], gu[:, inter_size:], int(act_kind), float(gate_cap), float(up_cap)
        )
        if bf16_mid:
            mid = mid.to(torch.bfloat16).to(torch.float32)
        dn = F.linear(mid, w2_e)
        job_idx_t = torch.tensor(jobs, dtype=torch.long, device=device)
        job_out.index_copy_(0, job_idx_t, dn)

    y_f32 = _psr_reduce_job_out(
        job_out, ids_2d, w_2d, num_experts, hidden_size, bool(deterministic_psr)
    )
    y_typed = y_f32.to(dtype=target_dtype)
    if len(orig_shape) <= 2:
        return y_typed
    return y_typed.reshape(*orig_shape[:-1], hidden_size)


@torch.library.custom_op("mate::grouped_moe_nvfp4", mutates_args=())
def _op_grouped_moe_nvfp4(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_outer_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_outer_scale: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_grouped_moe_nvfp4(
        x,
        topk_ids,
        topk_weights,
        w13_packed,
        w13_scale,
        w13_outer_scale,
        w2_packed,
        w2_scale,
        w2_outer_scale,
        int(act_kind),
        float(gate_cap),
        float(up_cap),
        int(out_dtype_code),
        bool(deterministic_psr),
    )


@_op_grouped_moe_nvfp4.register_fake
def _fake_grouped_moe_nvfp4(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_outer_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_outer_scale: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], x.shape[1]),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x.device,
    )


@torch.library.custom_op("mate::grouped_moe_mxfp8", mutates_args=())
def _op_grouped_moe_mxfp8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_grouped_moe_mxfp8(
        x,
        topk_ids,
        topk_weights,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        int(act_kind),
        float(gate_cap),
        float(up_cap),
        int(out_dtype_code),
        bool(deterministic_psr),
    )


@_op_grouped_moe_mxfp8.register_fake
def _fake_grouped_moe_mxfp8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], x.shape[1]),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x.device,
    )


def grouped_moe_nvfp4(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_outer_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_outer_scale: torch.Tensor,
    *,
    act_kind: int = 0,
    gate_cap: float = 0.0,
    up_cap: float = 0.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
) -> torch.Tensor:
    """Native CUDA-Graph-safe grouped top-k NVFP4 MoE FFN with pure-PyTorch CPU fallback."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)
    target_dtype = x.dtype if out_dtype is None else out_dtype
    code = dtype_to_code(target_dtype)

    num_experts = int(w13_packed.shape[0])
    w13_os = w13_outer_scale.to(device=x_2d.device, dtype=torch.float32).reshape(-1)
    w2_os = w2_outer_scale.to(device=x_2d.device, dtype=torch.float32).reshape(-1)
    if w13_os.numel() == 1 and num_experts > 1:
        w13_os = w13_os.expand(num_experts).contiguous()
    if w2_os.numel() == 1 and num_experts > 1:
        w2_os = w2_os.expand(num_experts).contiguous()

    if not x_2d.is_meta and (not x_2d.is_cuda or not is_available()):
        y_2d = grouped_moe_nvfp4_ref(
            x_2d,
            ids_2d,
            w_2d,
            w13_packed,
            w13_scale,
            w13_os,
            w2_packed,
            w2_scale,
            w2_os,
            act_kind=int(act_kind),
            gate_cap=float(gate_cap),
            up_cap=float(up_cap),
            out_dtype=target_dtype,
            deterministic_psr=bool(deterministic_psr),
        )
    elif _use_direct_ext() and not x_2d.is_meta:
        ext = get_cuda_ext()
        if hasattr(ext, "mate_cuda_grouped_moe_nvfp4"):
            w13_sc_u8 = w13_scale.contiguous().view(torch.uint8)
            w2_sc_u8 = w2_scale.contiguous().view(torch.uint8)
            y_2d = ext.mate_cuda_grouped_moe_nvfp4(
                x_2d,
                ids_2d,
                w_2d,
                w13_packed,
                w13_sc_u8,
                w13_os,
                w2_packed,
                w2_sc_u8,
                w2_os,
                int(act_kind),
                float(gate_cap),
                float(up_cap),
                int(code),
                bool(deterministic_psr),
            )
        else:
            y_2d = grouped_moe_nvfp4_ref(
                x_2d,
                ids_2d,
                w_2d,
                w13_packed,
                w13_scale,
                w13_os,
                w2_packed,
                w2_scale,
                w2_os,
                act_kind=int(act_kind),
                gate_cap=float(gate_cap),
                up_cap=float(up_cap),
                out_dtype=target_dtype,
                deterministic_psr=bool(deterministic_psr),
            )
    else:
        w13_sc_u8 = w13_scale.contiguous().view(torch.uint8)
        w2_sc_u8 = w2_scale.contiguous().view(torch.uint8)
        y_2d = torch.ops.mate.grouped_moe_nvfp4(
            x_2d,
            ids_2d,
            w_2d,
            w13_packed,
            w13_sc_u8,
            w13_os,
            w2_packed,
            w2_sc_u8,
            w2_os,
            int(act_kind),
            float(gate_cap),
            float(up_cap),
            int(code),
            bool(deterministic_psr),
        )

    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(y_2d.shape[-1]))


def grouped_moe_mxfp8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    act_kind: int = 0,
    gate_cap: float = 0.0,
    up_cap: float = 0.0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
) -> torch.Tensor:
    """Native CUDA-Graph-safe grouped top-k MXFP8 MoE FFN with pure-PyTorch CPU fallback."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)
    target_dtype = x.dtype if out_dtype is None else out_dtype
    code = dtype_to_code(target_dtype)

    if not x_2d.is_meta and (not x_2d.is_cuda or not is_available()):
        y_2d = grouped_moe_mxfp8_ref(
            x_2d,
            ids_2d,
            w_2d,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            act_kind=int(act_kind),
            gate_cap=float(gate_cap),
            up_cap=float(up_cap),
            out_dtype=target_dtype,
            deterministic_psr=bool(deterministic_psr),
        )
    elif _use_direct_ext() and not x_2d.is_meta:
        ext = get_cuda_ext()
        if hasattr(ext, "mate_cuda_grouped_moe_mxfp8"):
            w13_u8 = w13_fp8.contiguous().view(torch.uint8)
            w13_sc_u8 = w13_scale.contiguous().view(torch.uint8)
            w2_u8 = w2_fp8.contiguous().view(torch.uint8)
            w2_sc_u8 = w2_scale.contiguous().view(torch.uint8)
            y_2d = ext.mate_cuda_grouped_moe_mxfp8(
                x_2d,
                ids_2d,
                w_2d,
                w13_u8,
                w13_sc_u8,
                w2_u8,
                w2_sc_u8,
                int(act_kind),
                float(gate_cap),
                float(up_cap),
                int(code),
                bool(deterministic_psr),
            )
        else:
            y_2d = grouped_moe_mxfp8_ref(
                x_2d,
                ids_2d,
                w_2d,
                w13_fp8,
                w13_scale,
                w2_fp8,
                w2_scale,
                act_kind=int(act_kind),
                gate_cap=float(gate_cap),
                up_cap=float(up_cap),
                out_dtype=target_dtype,
                deterministic_psr=bool(deterministic_psr),
            )
    else:
        w13_u8 = w13_fp8.contiguous().view(torch.uint8)
        w13_sc_u8 = w13_scale.contiguous().view(torch.uint8)
        w2_u8 = w2_fp8.contiguous().view(torch.uint8)
        w2_sc_u8 = w2_scale.contiguous().view(torch.uint8)
        y_2d = torch.ops.mate.grouped_moe_mxfp8(
            x_2d,
            ids_2d,
            w_2d,
            w13_u8,
            w13_sc_u8,
            w2_u8,
            w2_sc_u8,
            int(act_kind),
            float(gate_cap),
            float(up_cap),
            int(code),
            bool(deterministic_psr),
        )

    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(y_2d.shape[-1]))


mate_cuda_grouped_moe_trellis_ffn = grouped_moe_trellis_ffn
mate_cuda_grouped_moe_trellis_i8 = grouped_moe_trellis_i8
mate_cuda_moe_route_topk = moe_route_topk
mate_cuda_moe_group_sort = moe_group_sort
mate_cuda_moe_prealloc_workspace = moe_prealloc_workspace

__all__ = [
    "MOE_BITS_SHIFT",
    "MOE_SLOT_MASK",
    "_fake_grouped_moe_mxfp8",
    "_fake_grouped_moe_nvfp4",
    "_fake_grouped_moe_trellis_ffn",
    "_fake_grouped_moe_trellis_i8",
    "_fake_moe_route_topk",
    "_op_grouped_moe_mxfp8",
    "_op_grouped_moe_nvfp4",
    "_op_grouped_moe_trellis_ffn",
    "_op_grouped_moe_trellis_i8",
    "_op_moe_route_topk",
    "code_to_dtype",
    "decode_slot_table_entry",
    "dtype_to_code",
    "encode_slot_table_entry",
    "grouped_moe_mxfp8",
    "grouped_moe_mxfp8_ref",
    "grouped_moe_nvfp4",
    "grouped_moe_nvfp4_ref",
    "grouped_moe_trellis_ffn",
    "grouped_moe_trellis_i8",
    "grouped_moe_trellis_i8_ref",
    "latent_moe_trellis_i8",
    "mate_cuda_grouped_moe_trellis_ffn",
    "mate_cuda_grouped_moe_trellis_i8",
    "mate_cuda_moe_group_sort",
    "mate_cuda_moe_prealloc_workspace",
    "mate_cuda_moe_route_topk",
    "moe_activation_mul",
    "moe_group_sort",
    "moe_group_sort_ref",
    "moe_prealloc_workspace",
    "moe_route_topk",
    "moe_route_topk_ref",
]
