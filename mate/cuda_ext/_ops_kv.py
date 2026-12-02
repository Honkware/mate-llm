"""R4KV, E8, and KVarN KV-cache pack/unpack/decode attention ops for mate.cuda_ext."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .._hadamard import _fwht_last_dim
from ._build import _use_direct_ext, dtype_to_code, get_cuda_ext, is_available as _cuda_ext_available

_Q4_LUT_CACHE: dict[int, torch.Tensor] = {}

_E8_V3_SUPPORTED_RATES = frozenset(
    {
        (8, 27, 8, 27),
        (4, 19, 4, 19),
        (4, 16, 4, 16),
        (6, 24, 6, 24),
        (6, 24, 4, 16),
        (12, 32, 12, 32),
    }
)


# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)


@torch.library.custom_op("mate::e8_decode_attn", mutates_args=())
def _op_e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_e8_decode_attn(
        q_rot,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
    )


@_op_e8_decode_attn.register_fake
def _fake_e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
) -> torch.Tensor:
    return torch.empty(q_rot.shape, dtype=torch.float32, device=q_rot.device)


@torch.library.custom_op("mate::e8_pack_token", mutates_args=("dst_packed", "dst_rms"))
def _op_e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int,
    pos_tensor: Optional[torch.Tensor],
    q_mod: int,
    bpb: int,
) -> None:
    ext = get_cuda_ext()
    ext.mate_cuda_e8_pack_token(
        x_rot,
        betas,
        dst_packed,
        dst_rms,
        int(pos),
        pos_tensor,
        int(q_mod),
        int(bpb),
    )


@_op_e8_pack_token.register_fake
def _fake_e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int,
    pos_tensor: Optional[torch.Tensor],
    q_mod: int,
    bpb: int,
) -> None:
    return None


@torch.library.custom_op("mate::e8_rotate", mutates_args=())
def _op_e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_e8_rotate(x, quats, bool(inverse))


@_op_e8_rotate.register_fake
def _fake_e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


@torch.library.custom_op("mate::e8_decode_attn_v2", mutates_args=())
def _op_e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_e8_decode_attn_v2(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        q4_lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


@_op_e8_decode_attn_v2.register_fake
def _fake_e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::e8_decode_attn_v3", mutates_args=())
def _op_e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
    g_tile_mode: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_e8_decode_attn_v3(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        q4_lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
        int(g_tile_mode),
    )


@_op_e8_decode_attn_v3.register_fake
def _fake_e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
    g_tile_mode: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op(
    "mate::qk_norm_rope_r4_pack",
    mutates_args=("k_packed", "k_scales", "v_packed", "v_scales"),
)
def _op_qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int,
    v_bits: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    v_norm_eps: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_qk_norm_rope_r4_pack(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales,
        int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
        float(v_norm_eps),
    )


@_op_qk_norm_rope_r4_pack.register_fake
def _fake_qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int,
    v_bits: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    v_norm_eps: float,
) -> torch.Tensor:
    padded_dim = int(k_scales.shape[3]) * 32
    return torch.empty(
        (q_in.shape[0], q_in.shape[2], q_in.shape[1], padded_dim),
        dtype=torch.float32,
        device=q_in.device,
    )


@torch.library.custom_op("mate::r4kv_decode_attn", mutates_args=())
def _op_r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_decode_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, seq_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
        None, None, None, None,
    )


@_op_r4kv_decode_attn.register_fake
def _fake_r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::r4kv_tree_verify_attn", mutates_args=())
def _op_r4kv_tree_verify_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    ancestor_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    carrier_bk: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    tree_pos: Optional[torch.Tensor],
    dual_res_q: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_tree_verify_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, prefix_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        ancestor_mask, k_tree, v_tree, carrier_bk, rope_inv_freq, tree_pos,
        bool(dual_res_q),
    )


@_op_r4kv_tree_verify_attn.register_fake
def _fake_r4kv_tree_verify_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    ancestor_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    carrier_bk: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    tree_pos: Optional[torch.Tensor],
    dual_res_q: bool,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op(
    "mate::r4kv_paged_write",
    mutates_args=("k_pool_packed", "k_pool_scales", "v_pool_packed", "v_pool_scales"),
)
def _op_r4kv_paged_write(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_bits: int,
    v_bits: int,
    page_size: int,
    carrier_bk: Optional[torch.Tensor],
    cos_cache: Optional[torch.Tensor],
    sin_cache: Optional[torch.Tensor],
    pos_t: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    k_is_pre_rope: bool,
) -> None:
    ext = get_cuda_ext()
    ext.mate_cuda_r4kv_paged_write(
        k_in, v_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
        slot_mapping, int(k_bits), int(v_bits), int(page_size),
        carrier_bk, cos_cache, sin_cache, pos_t, rope_inv_freq, bool(k_is_pre_rope),
    )


@_op_r4kv_paged_write.register_fake
def _fake_r4kv_paged_write(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_bits: int,
    v_bits: int,
    page_size: int,
    carrier_bk: Optional[torch.Tensor],
    cos_cache: Optional[torch.Tensor],
    sin_cache: Optional[torch.Tensor],
    pos_t: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    k_is_pre_rope: bool,
) -> None:
    return None


@torch.library.custom_op("mate::r4kv_paged_decode_attn", mutates_args=())
def _op_r4kv_paged_decode_attn(
    q_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    page_size: int,
    q_is_rotated: bool,
    carrier_bk: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    dual_res_q: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_paged_decode_attn(
        q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
        block_table, seq_lens, int(k_bits), int(v_bits), float(attn_scale),
        int(page_size), bool(q_is_rotated), carrier_bk, rope_inv_freq, bool(dual_res_q),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
    )


@_op_r4kv_paged_decode_attn.register_fake
def _fake_r4kv_paged_decode_attn(
    q_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    page_size: int,
    q_is_rotated: bool,
    carrier_bk: Optional[torch.Tensor],
    rope_inv_freq: Optional[torch.Tensor],
    dual_res_q: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::r4kv_multiq_tree_verify", mutates_args=())
def _op_r4kv_multiq_tree_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    tree_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    page_size: int,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    prefix_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_multiq_tree_verify(
        q_in, k_packed, k_scales, v_packed, v_scales, prefix_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        tree_mask, k_tree, v_tree, block_table, int(page_size),
        partial_out, partial_m, partial_l, int(prefix_len_hint), int(max_splits),
    )


@_op_r4kv_multiq_tree_verify.register_fake
def _fake_r4kv_multiq_tree_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    tree_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    page_size: int,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    prefix_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::r4kv_tensorspec_verify", mutates_args=())
def _op_r4kv_tensorspec_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    tree_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    page_size: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_tensorspec_verify(
        q_in, k_packed, k_scales, v_packed, v_scales, prefix_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        tree_mask, k_tree, v_tree, block_table, int(page_size),
    )


@_op_r4kv_tensorspec_verify.register_fake
def _fake_r4kv_tensorspec_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    tree_mask: Optional[torch.Tensor],
    k_tree: Optional[torch.Tensor],
    v_tree: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    page_size: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::r4kv_inkling_decode_attn", mutates_args=())
def _op_r4kv_inkling_decode_attn(
    q_in: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: Optional[torch.Tensor],
    v_cache: torch.Tensor,
    v_scales: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    q_rel: Optional[torch.Tensor],
    rel_table: Optional[torch.Tensor],
    rel_extent: int,
    rel_l2_clip: float,
    qk_l2_clip: float,
    rel_scale: float,
    v_norm_eps: float,
    sink_logit: Optional[torch.Tensor],
    attn_gate: Optional[torch.Tensor],
    log_scale_n_floor: int,
    log_scale_alpha: float,
    sliding_window: int,
    q_pos: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_r4kv_inkling_decode_attn(
        q_in, k_cache, k_scales, v_cache, v_scales, seq_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        q_rel, rel_table, int(rel_extent), float(rel_l2_clip),
        float(qk_l2_clip), float(rel_scale), float(v_norm_eps),
        sink_logit, attn_gate, int(log_scale_n_floor), float(log_scale_alpha),
        int(sliding_window), q_pos, partial_out, partial_m, partial_l,
        int(seq_len_hint), int(max_splits),
    )


@_op_r4kv_inkling_decode_attn.register_fake
def _fake_r4kv_inkling_decode_attn(
    q_in: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: Optional[torch.Tensor],
    v_cache: torch.Tensor,
    v_scales: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    q_rel: Optional[torch.Tensor],
    rel_table: Optional[torch.Tensor],
    rel_extent: int,
    rel_l2_clip: float,
    qk_l2_clip: float,
    rel_scale: float,
    v_norm_eps: float,
    sink_logit: Optional[torch.Tensor],
    attn_gate: Optional[torch.Tensor],
    log_scale_n_floor: int,
    log_scale_alpha: float,
    sliding_window: int,
    q_pos: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op(
    "mate::inkling_dyn_conv4",
    mutates_args=("ring_buf", "ring_pos", "hist"),
)
def _op_inkling_dyn_conv4(
    x_in: torch.Tensor,
    ring_buf: torch.Tensor,
    taps: torch.Tensor,
    ring_pos: torch.Tensor,
    residual: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    update_ring: bool,
    advance_ring_pos: bool,
    hist: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = get_cuda_ext()
    if hist is None:
        return ext.mate_cuda_inkling_dyn_conv4(
            x_in, ring_buf, taps, ring_pos, residual, bias,
            bool(update_ring), bool(advance_ring_pos),
        )
    return ext.mate_cuda_inkling_dyn_conv4(
        x_in, ring_buf, taps, ring_pos, residual, bias,
        bool(update_ring), bool(advance_ring_pos), hist,
    )


@_op_inkling_dyn_conv4.register_fake
def _fake_inkling_dyn_conv4(
    x_in: torch.Tensor,
    ring_buf: torch.Tensor,
    taps: torch.Tensor,
    ring_pos: torch.Tensor,
    residual: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    update_ring: bool,
    advance_ring_pos: bool,
    hist: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.empty(x_in.shape, dtype=x_in.dtype, device=x_in.device)


@torch.library.custom_op(
    "mate::qk_norm_rope_e8_pack",
    mutates_args=("k_packed", "k_rms", "v_packed", "v_rms"),
)
def _op_qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    q4_lut: Optional[torch.Tensor],
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_qk_norm_rope_e8_pack(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        cos_cache,
        sin_cache,
        pos_t,
        quats_k,
        quats_v,
        betas_k,
        betas_v,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(norm_eps),
        float(weight_offset),
        bool(rotate_q),
        q4_lut,
        None,
    )


@_op_qk_norm_rope_e8_pack.register_fake
def _fake_qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    q4_lut: Optional[torch.Tensor],
) -> torch.Tensor:
    b_sz, m_tok, h_q, head_dim = q_in.shape
    padded_d = 1
    while padded_d < head_dim:
        padded_d <<= 1
    if padded_d < 8:
        padded_d = 8
    return torch.empty((b_sz, h_q, m_tok, padded_d), dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("mate::kvarn_decode_attn", mutates_args=())
def _op_kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    k_sink: Optional[torch.Tensor],
    v_sink: Optional[torch.Tensor],
    k_tail: Optional[torch.Tensor],
    v_tail: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    bypass_quant: bool,
    pos_tensor: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.mate_cuda_kvarn_decode_attn(
        q_in,
        k_packed,
        k_s_abs,
        k_z_abs,
        k_s2,
        v_packed,
        v_s_abs,
        v_z_abs,
        v_s2,
        k_sink,
        v_sink,
        k_tail,
        v_tail,
        seq_len,
        int(k_bits),
        int(v_bits),
        int(tile_size),
        int(max_seq_len),
        float(attn_scale),
        bool(bypass_quant),
        pos_tensor,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


@_op_kvarn_decode_attn.register_fake
def _fake_kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    k_sink: Optional[torch.Tensor],
    v_sink: Optional[torch.Tensor],
    k_tail: Optional[torch.Tensor],
    v_tail: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    bypass_quant: bool,
    pos_tensor: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


# High-level Python dispatch wrappers


def e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-KV GQA E8 KV decode attention on CUDA (supports CUDA-Graph seq_len tensor)."""
    if v_betas is not None:
        betas_k = betas
        betas_v = v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k = flat_b[:8]
        betas_v = flat_b[8:16]
    else:
        betas_k = betas
        betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_rot.device)

    return torch.ops.mate.e8_decode_attn(
        q_rot,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
    )


def e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int | torch.Tensor,
    q_mod: int,
    bpb: int,
) -> None:
    """Single-launch GPU E8 token encoder and bit-packer (supports int or GPU tensor pos)."""
    if isinstance(pos, torch.Tensor):
        pos_int = 0
        pos_t: Optional[torch.Tensor] = pos
    else:
        pos_int = int(pos)
        pos_t = None

    torch.ops.mate.e8_pack_token(
        x_rot,
        betas,
        dst_packed,
        dst_rms,
        pos_int,
        pos_t,
        int(q_mod),
        int(bpb),
    )


def e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Fused warp-register FWHT + SO(4) E8 KV rotation on CUDA (D=64/128/256 -> FP32)."""
    return torch.ops.mate.e8_rotate(x, quats, bool(inverse))


def get_e8_q4_lut(device: torch.device | int | None = None) -> torch.Tensor:
    """Return cached 512 KB L2-resident int8[65536, 8] LUT (2*v_hat) for q=4 E8 on CUDA."""
    if isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    elif isinstance(device, int):
        dev_idx = int(device)
    else:
        dev_idx = int(torch.cuda.current_device())
    lut = _Q4_LUT_CACHE.get(dev_idx)
    if lut is None:
        ext = get_cuda_ext()
        lut = ext.mate_cuda_e8_build_q4_lut(dev_idx)
        _Q4_LUT_CACHE[dev_idx] = lut
    return lut


def e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
    pos_tensor: torch.Tensor | None = None,
    q4_lut: torch.Tensor | None = None,
    quats_k: torch.Tensor | None = None,
    quats_v: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """Templated E8 v2 decode and M_Q=1..8 causal verify attention on CUDA."""
    if v_betas is not None:
        betas_k, betas_v = betas, v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k, betas_v = flat_b[:8], flat_b[8:16]
    else:
        betas_k = betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)

    lut = q4_lut
    if lut is None and (int(q_k) == 4 or int(q_v) == 4):
        lut = get_e8_q4_lut(q_in.device)

    return torch.ops.mate.e8_decode_attn_v2(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


def e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
    pos_tensor: torch.Tensor | None = None,
    q4_lut: torch.Tensor | None = None,
    quats_k: torch.Tensor | None = None,
    quats_v: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
    g_tile_mode: int = 0,
) -> torch.Tensor:
    """Warp-coalesced pure-ALU E8 v3 decode attention (delegates M_Q > 1 or exotic rates to v2)."""
    m_q = int(q_in.shape[2]) if q_in.dim() == 4 else 1
    dim = int(q_in.shape[-1])
    rate_key = (int(q_k), int(bpb_k), int(q_v), int(bpb_v))
    if m_q != 1 or dim not in (64, 128, 256) or rate_key not in _E8_V3_SUPPORTED_RATES:
        return e8_decode_attn_v2(
            q_in,
            k_packed,
            k_rms,
            v_packed,
            v_rms,
            betas,
            seq_len,
            q_k,
            bpb_k,
            q_v,
            bpb_v,
            attn_scale,
            v_betas=v_betas,
            pos_tensor=pos_tensor,
            q4_lut=q4_lut,
            quats_k=quats_k,
            quats_v=quats_v,
            partial_out=partial_out,
            partial_m=partial_m,
            partial_l=partial_l,
            seq_len_hint=seq_len_hint,
            max_splits=max_splits,
        )

    if v_betas is not None:
        betas_k, betas_v = betas, v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k, betas_v = flat_b[:8], flat_b[8:16]
    else:
        betas_k = betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)

    return torch.ops.mate.e8_decode_attn_v3(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        None,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
        int(g_tile_mode),
    )


def qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int = 4,
    v_bits: int = 4,
    norm_eps: float = 1e-6,
    weight_offset: float = 0.0,
    rotate_q: bool = True,
    v_norm_eps: float = 0.0,
    carrier_bk: torch.Tensor | None = None,
    q_dh_signs: torch.Tensor | None = None,
    k_dh_signs: torch.Tensor | None = None,
    v_dh_signs: torch.Tensor | None = None,
    dh_subspace_dim: int = 0,
    rope_pos_vec: torch.Tensor | None = None,
    q_head_stride: int = 0,
) -> torch.Tensor:
    """Single-launch fused QK-RMSNorm + optional Carrier-R4KV b_K strip + RoPE + FWHT + R4KV pack."""
    if (
        carrier_bk is not None
        or q_dh_signs is not None
        or k_dh_signs is not None
        or v_dh_signs is not None
        or dh_subspace_dim > 0
        or rope_pos_vec is not None
        or q_head_stride > 0
    ):
        return get_cuda_ext().mate_cuda_qk_norm_rope_r4_pack_ext(
            q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
            k_packed, k_scales, v_packed, v_scales,
            int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
            float(v_norm_eps), carrier_bk,
            q_dh_signs, k_dh_signs, v_dh_signs, int(dh_subspace_dim),
            rope_pos_vec, int(q_head_stride),
        )
    if _use_direct_ext():
        return get_cuda_ext().mate_cuda_qk_norm_rope_r4_pack(
            q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
            k_packed, k_scales, v_packed, v_scales,
            int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
            float(v_norm_eps),
        )
    return torch.ops.mate.qk_norm_rope_r4_pack(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales,
        int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
        float(v_norm_eps),
    )


def r4_pack_range(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    start_pos: int,
    k_bits: int = 4,
    v_bits: int = 4,
    carrier_bk: torch.Tensor | None = None,
    cos_cache: torch.Tensor | None = None,
    sin_cache: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    k_is_pre_rope: bool = False,
) -> None:
    """Batch prefill FWHT + R4KV (4b/2b) K/V packer with optional Carrier-R4KV stripping."""
    ext = get_cuda_ext()
    if (
        carrier_bk is not None
        or cos_cache is not None
        or sin_cache is not None
        or rope_inv_freq is not None
        or k_is_pre_rope
    ):
        ext.mate_cuda_r4_pack_range_ext(
            k_in, v_in, k_packed, k_scales, v_packed, v_scales,
            int(start_pos), int(k_bits), int(v_bits),
            carrier_bk, cos_cache, sin_cache, rope_inv_freq, bool(k_is_pre_rope),
        )
        return
    ext.mate_cuda_r4_pack_range(
        k_in, v_in, k_packed, k_scales, v_packed, v_scales,
        int(start_pos), int(k_bits), int(v_bits),
    )


def r4_unpack_range(
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    start_pos: int,
    end_pos: int,
    k_bits: int = 4,
    v_bits: int = 4,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch FWHT-inverse + R4KV (4b/2b) K/V range unpacker -> (k_out, v_out)."""
    ext = get_cuda_ext()
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)
    k_out, v_out = ext.mate_cuda_r4_unpack_range(
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        int(start_pos),
        int(end_pos),
        int(k_bits),
        int(v_bits),
        int(code),
    )
    return k_out, v_out


def r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
    o_signs: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    skip_o_fwht: bool = False,
    carrier_bk: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    dual_res_q: bool = False,
) -> torch.Tensor:
    """High-bandwidth FWHT-rotated R4KV (4b/2b) split-KV decode attention with optional CarrierKV and Dual-Res Q."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    if carrier_bk is not None or rope_inv_freq is not None or dual_res_q:
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_decode_attn_ext(
            q_in, k_packed, k_scales, v_packed, v_scales, seq_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
            o_signs, out_i8, out_sc, attn_gate, bool(skip_o_fwht),
            carrier_bk, rope_inv_freq, bool(dual_res_q),
        )
    if _use_direct_ext() or o_signs is not None or attn_gate is not None or skip_o_fwht:
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_decode_attn(
            q_in, k_packed, k_scales, v_packed, v_scales, seq_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
            o_signs, out_i8, out_sc, attn_gate, bool(skip_o_fwht),
        )
    return torch.ops.mate.r4kv_decode_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, seq_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
    )


def r4kv_tree_verify_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    ancestor_mask: torch.Tensor | None = None,
    k_tree: torch.Tensor | None = None,
    v_tree: torch.Tensor | None = None,
    carrier_bk: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    tree_pos: torch.Tensor | None = None,
    dual_res_q: bool = False,
) -> torch.Tensor:
    """Flide ForkAttention multi-token tree verify over R4KV prefix + ancestor mask (M <= 16)."""
    if isinstance(prefix_len, torch.Tensor):
        pref_t = prefix_len
    else:
        pref_t = torch.tensor([int(prefix_len)], dtype=torch.int64, device=q_in.device)
    if _use_direct_ext():
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_tree_verify_attn(
            q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            ancestor_mask, k_tree, v_tree, carrier_bk, rope_inv_freq, tree_pos,
            bool(dual_res_q),
        )
    return torch.ops.mate.r4kv_tree_verify_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        ancestor_mask, k_tree, v_tree, carrier_bk, rope_inv_freq, tree_pos,
        bool(dual_res_q),
    )


def r4kv_paged_write(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_bits: int = 4,
    v_bits: int = 4,
    page_size: int = 16,
    carrier_bk: torch.Tensor | None = None,
    cos_cache: torch.Tensor | None = None,
    sin_cache: torch.Tensor | None = None,
    pos_t: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    k_is_pre_rope: bool = False,
) -> None:
    """PagedR4KV slot-mapped block pool write with optional Carrier-R4KV stripping."""
    if _use_direct_ext():
        ext = get_cuda_ext()
        ext.mate_cuda_r4kv_paged_write(
            k_in, v_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            slot_mapping, int(k_bits), int(v_bits), int(page_size),
            carrier_bk, cos_cache, sin_cache, pos_t, rope_inv_freq, bool(k_is_pre_rope),
        )
        return
    torch.ops.mate.r4kv_paged_write(
        k_in, v_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
        slot_mapping, int(k_bits), int(v_bits), int(page_size),
        carrier_bk, cos_cache, sin_cache, pos_t, rope_inv_freq, bool(k_is_pre_rope),
    )


def r4kv_paged_decode_attn(
    q_in: torch.Tensor,
    k_pool_packed: torch.Tensor,
    k_pool_scales: torch.Tensor,
    v_pool_packed: torch.Tensor,
    v_pool_scales: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    page_size: int = 16,
    q_is_rotated: bool = True,
    carrier_bk: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    dual_res_q: bool = False,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """PagedR4KV batched block-table decode attention with optional CarrierKV and Dual-Res Q."""
    if _use_direct_ext():
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_paged_decode_attn(
            q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            block_table, seq_lens, int(k_bits), int(v_bits), float(attn_scale),
            int(page_size), bool(q_is_rotated), carrier_bk, rope_inv_freq, bool(dual_res_q),
            partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
        )
    return torch.ops.mate.r4kv_paged_decode_attn(
        q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
        block_table, seq_lens, int(k_bits), int(v_bits), float(attn_scale),
        int(page_size), bool(q_is_rotated), carrier_bk, rope_inv_freq, bool(dual_res_q),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
    )


def qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float = 1e-6,
    weight_offset: float = 0.0,
    rotate_q: bool = True,
    q4_lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused QK-RMSNorm + RoPE + FWHT+SO(4) + E8 K/V pack on CUDA."""
    return torch.ops.mate.qk_norm_rope_e8_pack(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        cos_cache,
        sin_cache,
        pos_t,
        quats_k,
        quats_v,
        betas_k,
        betas_v,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(norm_eps),
        float(weight_offset),
        bool(rotate_q),
        q4_lut,
    )


def kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    seq_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    k_sink: torch.Tensor | None = None,
    v_sink: torch.Tensor | None = None,
    k_tail: torch.Tensor | None = None,
    v_tail: torch.Tensor | None = None,
    bypass_quant: bool = False,
    pos_tensor: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """Split-KV GQA KVarN (K4/V2, K4/V4, K2/V2) + FP16 sink/tail decode attention on CUDA."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    return torch.ops.mate.kvarn_decode_attn(
        q_in,
        k_packed,
        k_s_abs,
        k_z_abs,
        k_s2,
        v_packed,
        v_s_abs,
        v_z_abs,
        v_s2,
        k_sink,
        v_sink,
        k_tail,
        v_tail,
        seq_t,
        int(k_bits),
        int(v_bits),
        int(tile_size),
        int(max_seq_len),
        float(attn_scale),
        bool(bypass_quant),
        pos_tensor,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


# Exact PyTorch reference helpers for Multi-Query R4KV Tree Verify & Inkling


def _r4_fwht_ref(x: torch.Tensor, padded_dim: int) -> torch.Tensor:
    xf = x.to(torch.float32)
    cur_d = int(xf.shape[-1])
    if cur_d < padded_dim:
        xf = F.pad(xf, (0, padded_dim - cur_d))
    elif cur_d > padded_dim:
        xf = xf[..., :padded_dim]
    if padded_dim == 512:
        lead = xf.shape[:-1]
        return _fwht_last_dim(xf.reshape(*lead, 2, 256)).reshape(*lead, 512)
    return _fwht_last_dim(xf)


def _r4_unpack_tokens_ref(
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    dim: int,
) -> torch.Tensor:
    lead = packed.shape[:-1]
    n_groups = dim // 32
    sc = scales.to(torch.float32)
    if bits == 4:
        lo = (packed & 0x0F).to(torch.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
        vals = torch.stack((lo, hi), dim=-1).reshape(*lead, n_groups, 32)
    elif bits == 2:
        b0 = (packed & 0x03).to(torch.float32) - 1.5
        b1 = ((packed >> 2) & 0x03).to(torch.float32) - 1.5
        b2 = ((packed >> 4) & 0x03).to(torch.float32) - 1.5
        b3 = ((packed >> 6) & 0x03).to(torch.float32) - 1.5
        vals = torch.stack((b0, b1, b2, b3), dim=-1).reshape(*lead, n_groups, 32)
    else:
        raise ValueError(f"R4KV supports 2 or 4 bits, got {bits}")
    rot = (vals * sc.unsqueeze(-1)).reshape(*lead, dim)
    return _r4_fwht_ref(rot, dim)


def _r4_gather_paged_ref(
    pool_packed: torch.Tensor,
    pool_scales: torch.Tensor,
    bt_row: torch.Tensor,
    start_t: int,
    end_t: int,
    page_size: int,
    bits: int,
    dim: int,
) -> torch.Tensor:
    n_kv_heads = int(pool_packed.shape[1])
    length = max(0, end_t - start_t)
    if length == 0:
        return torch.empty((n_kv_heads, 0, dim), dtype=torch.float32, device=pool_packed.device)
    t_idx = torch.arange(start_t, end_t, device=pool_packed.device, dtype=torch.long)
    l_blk = torch.div(t_idx, page_size, rounding_mode="floor")
    p_off = t_idx - l_blk * page_size
    phys_blk = bt_row[l_blk].to(torch.long)
    # pool_packed: [num_blocks, H_kv, page_size, bpt] -> gather [length, H_kv, bpt] -> [H_kv, length, bpt]
    pk = pool_packed[phys_blk, :, p_off, :].transpose(0, 1).contiguous()
    sc = pool_scales[phys_blk, :, p_off, :].transpose(0, 1).contiguous()
    return _r4_unpack_tokens_ref(pk, sc, bits, dim)


def _l2_clip_last_dim(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    if max_norm <= 0.0:
        return x
    norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-12)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale


def _r4kv_multiq_tree_verify_ref(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    tree_mask: torch.Tensor | None = None,
    k_tree: torch.Tensor | None = None,
    v_tree: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    page_size: int = 16,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for multi-query tree-masked R4KV verify (contiguous or paged)."""
    b_sz, n_q_heads, m_tok, dim = q_in.shape
    n_kv_heads = int(k_packed.shape[1])
    gqa_ratio = n_q_heads // n_kv_heads
    qf = q_in.to(torch.float32)
    if q_is_rotated:
        qf = _r4_fwht_ref(qf, dim)

    pref_flat = prefix_len.reshape(-1)
    out = torch.zeros((b_sz, n_q_heads, m_tok, dim), dtype=torch.float32, device=q_in.device)

    for b in range(b_sz):
        p_idx = b if (pref_flat.numel() >= b_sz and b_sz > 1) else 0
        pref_len = int(pref_flat[p_idx].item())
        if block_table is not None:
            max_logical = int(block_table.shape[1]) * int(page_size)
            pref_len = max(0, min(pref_len, max_logical))
            bt_row = block_table[b]
            k_pref = _r4_gather_paged_ref(
                k_packed, k_scales, bt_row, 0, pref_len, int(page_size), int(k_bits), dim
            )
            v_pref = _r4_gather_paged_ref(
                v_packed, v_scales, bt_row, 0, pref_len, int(page_size), int(v_bits), dim
            )
            if k_tree is not None and v_tree is not None:
                kt = k_tree[b].to(torch.float32)
                vt = v_tree[b].to(torch.float32)
                if int(kt.shape[-1]) < dim:
                    kt = F.pad(kt, (0, dim - int(kt.shape[-1])))
                    vt = F.pad(vt, (0, dim - int(vt.shape[-1])))
            else:
                kt = _r4_gather_paged_ref(
                    k_packed, k_scales, bt_row, pref_len, pref_len + m_tok, int(page_size), int(k_bits), dim
                )
                vt = _r4_gather_paged_ref(
                    v_packed, v_scales, bt_row, pref_len, pref_len + m_tok, int(page_size), int(v_bits), dim
                )
        else:
            max_seq = int(k_packed.shape[2])
            pref_len = max(0, min(pref_len, max_seq))
            if pref_len > 0:
                k_pref = _r4_unpack_tokens_ref(
                    k_packed[b, :, :pref_len, :], k_scales[b, :, :pref_len, :], int(k_bits), dim
                )
                v_pref = _r4_unpack_tokens_ref(
                    v_packed[b, :, :pref_len, :], v_scales[b, :, :pref_len, :], int(v_bits), dim
                )
            else:
                k_pref = torch.empty((n_kv_heads, 0, dim), dtype=torch.float32, device=q_in.device)
                v_pref = torch.empty((n_kv_heads, 0, dim), dtype=torch.float32, device=q_in.device)
            if k_tree is not None and v_tree is not None:
                kt = k_tree[b].to(torch.float32)
                vt = v_tree[b].to(torch.float32)
                if int(kt.shape[-1]) < dim:
                    kt = F.pad(kt, (0, dim - int(kt.shape[-1])))
                    vt = F.pad(vt, (0, dim - int(vt.shape[-1])))
            else:
                kt = _r4_unpack_tokens_ref(
                    k_packed[b, :, pref_len : pref_len + m_tok, :],
                    k_scales[b, :, pref_len : pref_len + m_tok, :],
                    int(k_bits),
                    dim,
                )
                vt = _r4_unpack_tokens_ref(
                    v_packed[b, :, pref_len : pref_len + m_tok, :],
                    v_scales[b, :, pref_len : pref_len + m_tok, :],
                    int(v_bits),
                    dim,
                )

        k_all = torch.cat((k_pref, kt), dim=1)
        v_all = torch.cat((v_pref, vt), dim=1)
        if gqa_ratio > 1:
            k_all = k_all.repeat_interleave(gqa_ratio, dim=0)
            v_all = v_all.repeat_interleave(gqa_ratio, dim=0)

        tot_len = pref_len + m_tok
        mask_bool = torch.zeros((m_tok, tot_len), dtype=torch.bool, device=q_in.device)
        if pref_len > 0:
            mask_bool[:, :pref_len] = True
        if tree_mask is not None:
            m_row = tree_mask[b] if (tree_mask.dim() == 2 and tree_mask.size(0) == b_sz) else tree_mask.reshape(-1)
            m_vals = [int(m_row[p].item()) & 0xFFFFFFFF for p in range(m_tok)]
        else:
            m_vals = [(1 << (p + 1)) - 1 for p in range(m_tok)]
        for p in range(m_tok):
            bits_p = m_vals[p]
            for j in range(m_tok):
                if (bits_p >> j) & 1:
                    mask_bool[p, pref_len + j] = True

        qb = qf[b].unsqueeze(0)
        kb = k_all.unsqueeze(0)
        vb = v_all.unsqueeze(0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * float(attn_scale)
        scores = scores.masked_fill(~mask_bool.unsqueeze(0).unsqueeze(0), float("-inf"))
        has_any = mask_bool.any(dim=-1)
        weights = torch.where(
            has_any.view(1, 1, m_tok, 1),
            F.softmax(scores, dim=-1, dtype=torch.float32),
            torch.zeros_like(scores),
        )
        out[b] = torch.matmul(weights, vb)[0]

    return out


_R4_TENSORSPEC_LOG2E: float = 1.44269504088896340736
_R4_TENSORSPEC_VSKIP_LOG2: float = -16.591  # -11.5 * log2(e), matches R4_VSKIP_LOG2 in mate_r4kv.cu


def _r4kv_tensorspec_verify_ref(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    tree_mask: torch.Tensor | None = None,
    k_tree: torch.Tensor | None = None,
    v_tree: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    page_size: int = 16,
    *,
    enable_block_blasst: bool = True,
    vskip_log2: float = _R4_TENSORSPEC_VSKIP_LOG2,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, int]]:
    """Exact CPU reference for R4-TensorSpec verify with 16-token Block-BLASST V-tile skipping."""
    b_sz, n_q_heads, m_tok, dim = q_in.shape
    n_kv_heads = int(k_packed.shape[1])
    gqa_ratio = n_q_heads // n_kv_heads
    qf = q_in.to(torch.float32)
    if q_is_rotated:
        qf = _r4_fwht_ref(qf, dim)

    pref_flat = prefix_len.reshape(-1)
    out = torch.zeros((b_sz, n_q_heads, m_tok, dim), dtype=torch.float32, device=q_in.device)
    total_tiles = 0
    skipped_tiles = 0
    scale_log2 = float(attn_scale) * _R4_TENSORSPEC_LOG2E

    for b in range(b_sz):
        p_idx = b if (pref_flat.numel() >= b_sz and b_sz > 1) else 0
        pref_len = int(pref_flat[p_idx].item())
        if block_table is not None:
            max_logical = int(block_table.shape[1]) * int(page_size)
            pref_len = max(0, min(pref_len, max_logical))
            bt_row = block_table[b]
            k_pref = _r4_gather_paged_ref(
                k_packed, k_scales, bt_row, 0, pref_len, int(page_size), int(k_bits), dim
            )
            v_pref = _r4_gather_paged_ref(
                v_packed, v_scales, bt_row, 0, pref_len, int(page_size), int(v_bits), dim
            )
            if k_tree is not None and v_tree is not None:
                kt = k_tree[b].to(torch.float32)
                vt = v_tree[b].to(torch.float32)
                if int(kt.shape[-1]) < dim:
                    kt = F.pad(kt, (0, dim - int(kt.shape[-1])))
                    vt = F.pad(vt, (0, dim - int(vt.shape[-1])))
            else:
                kt = _r4_gather_paged_ref(
                    k_packed, k_scales, bt_row, pref_len, pref_len + m_tok, int(page_size), int(k_bits), dim
                )
                vt = _r4_gather_paged_ref(
                    v_packed, v_scales, bt_row, pref_len, pref_len + m_tok, int(page_size), int(v_bits), dim
                )
        else:
            max_seq = int(k_packed.shape[2])
            pref_len = max(0, min(pref_len, max_seq))
            if pref_len > 0:
                k_pref = _r4_unpack_tokens_ref(
                    k_packed[b, :, :pref_len, :], k_scales[b, :, :pref_len, :], int(k_bits), dim
                )
                v_pref = _r4_unpack_tokens_ref(
                    v_packed[b, :, :pref_len, :], v_scales[b, :, :pref_len, :], int(v_bits), dim
                )
            else:
                k_pref = torch.empty((n_kv_heads, 0, dim), dtype=torch.float32, device=q_in.device)
                v_pref = torch.empty((n_kv_heads, 0, dim), dtype=torch.float32, device=q_in.device)
            if k_tree is not None and v_tree is not None:
                kt = k_tree[b].to(torch.float32)
                vt = v_tree[b].to(torch.float32)
                if int(kt.shape[-1]) < dim:
                    kt = F.pad(kt, (0, dim - int(kt.shape[-1])))
                    vt = F.pad(vt, (0, dim - int(vt.shape[-1])))
            else:
                kt = _r4_unpack_tokens_ref(
                    k_packed[b, :, pref_len : pref_len + m_tok, :],
                    k_scales[b, :, pref_len : pref_len + m_tok, :],
                    int(k_bits),
                    dim,
                )
                vt = _r4_unpack_tokens_ref(
                    v_packed[b, :, pref_len : pref_len + m_tok, :],
                    v_scales[b, :, pref_len : pref_len + m_tok, :],
                    int(v_bits),
                    dim,
                )

        if tree_mask is not None:
            m_row = tree_mask[b] if (tree_mask.dim() == 2 and tree_mask.size(0) == b_sz) else tree_mask.reshape(-1)
            m_vals = [int(m_row[p].item()) & 0xFFFFFFFF for p in range(m_tok)]
        else:
            m_vals = [(1 << (p + 1)) - 1 for p in range(m_tok)]
        tree_mask_bool = torch.zeros((m_tok, m_tok), dtype=torch.bool, device=q_in.device)
        for p in range(m_tok):
            bits_p = m_vals[p]
            for j in range(m_tok):
                if (bits_p >> j) & 1:
                    tree_mask_bool[p, j] = True

        # Process each KV head with packed (gqa_ratio * m_tok) rows in 16-row MMA groups.
        for kvh in range(n_kv_heads):
            q_grp = qf[b, kvh * gqa_ratio : (kvh + 1) * gqa_ratio].reshape(gqa_ratio * m_tok, dim)
            n_total_rows = int(q_grp.shape[0])
            row_m = torch.full((n_total_rows,), float("-inf"), dtype=torch.float32, device=q_in.device)
            row_l = torch.zeros((n_total_rows,), dtype=torch.float32, device=q_in.device)
            row_o = torch.zeros((n_total_rows, dim), dtype=torch.float32, device=q_in.device)

            # Prefix 16-token KV tiles with warp-uniform Block-BLASST across 16-row MMA tiles.
            for r0 in range(0, n_total_rows, 16):
                r1 = min(n_total_rows, r0 + 16)
                q_tile = q_grp[r0:r1]
                m_cur = row_m[r0:r1]
                l_cur = row_l[r0:r1]
                o_cur = row_o[r0:r1]

                for t0 in range(0, pref_len, 16):
                    t1 = min(pref_len, t0 + 16)
                    total_tiles += 1
                    k_tile = k_pref[kvh, t0:t1, :]  # [tv, D]
                    scores_log2 = torch.matmul(q_tile, k_tile.transpose(0, 1)) * scale_log2  # [nr, tv]
                    tile_max = scores_log2.max(dim=-1).values

                    if enable_block_blasst:
                        lane_active = (l_cur <= 0.0) | ((tile_max - m_cur) > float(vskip_log2))
                        if not bool(lane_active.any().item()):
                            skipped_tiles += 1
                            continue

                    m_new = torch.maximum(m_cur, tile_max)
                    alpha = torch.where(l_cur > 0.0, torch.exp2(m_cur - m_new), torch.zeros_like(m_new))
                    probs = torch.exp2(torch.clamp(scores_log2 - m_new.unsqueeze(-1), min=-24.0))
                    v_tile = v_pref[kvh, t0:t1, :]  # [tv, D]
                    o_cur = o_cur * alpha.unsqueeze(-1) + torch.matmul(probs, v_tile)
                    l_cur = l_cur * alpha + probs.sum(dim=-1)
                    m_cur = m_new

                # Candidate tree tokens for this 16-row group.
                if m_tok > 0:
                    k_cand = kt[kvh]  # [m_tok, D]
                    v_cand = vt[kvh]  # [m_tok, D]
                    tree_scores = torch.matmul(q_tile, k_cand.transpose(0, 1)) * scale_log2  # [nr, m_tok]
                    m_indices = torch.arange(r0, r1, device=q_in.device) % m_tok
                    cand_mask = tree_mask_bool[m_indices]  # [nr, m_tok]
                    tree_scores = tree_scores.masked_fill(~cand_mask, float("-inf"))
                    has_cand = cand_mask.any(dim=-1)
                    cand_max = torch.where(has_cand, tree_scores.max(dim=-1).values, m_cur)
                    m_new = torch.maximum(m_cur, cand_max)
                    alpha = torch.where(l_cur > 0.0, torch.exp2(m_cur - m_new), torch.zeros_like(m_new))
                    probs = torch.where(
                        cand_mask,
                        torch.exp2(torch.clamp(tree_scores - m_new.unsqueeze(-1), min=-126.0)),
                        torch.zeros_like(tree_scores),
                    )
                    o_cur = o_cur * alpha.unsqueeze(-1) + torch.matmul(probs, v_cand)
                    l_cur = l_cur * alpha + probs.sum(dim=-1)
                    m_cur = m_new

                row_m[r0:r1] = m_cur
                row_l[r0:r1] = l_cur
                row_o[r0:r1] = o_cur

            inv_l = torch.where(row_l > 0.0, 1.0 / row_l, torch.zeros_like(row_l))
            o_norm = (row_o * inv_l.unsqueeze(-1)).reshape(gqa_ratio, m_tok, dim)
            out[b, kvh * gqa_ratio : (kvh + 1) * gqa_ratio] = o_norm

    if return_stats:
        return out, {
            "total_tiles": int(total_tiles),
            "skipped_tiles": int(skipped_tiles),
            "skip_ratio": float(skipped_tiles) / float(max(1, total_tiles)),
        }
    return out


def _r4kv_inkling_decode_attn_ref(
    q_in: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor | None,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor | None,
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = False,
    q_rel: torch.Tensor | None = None,
    rel_table: torch.Tensor | None = None,
    rel_extent: int = 1024,
    rel_l2_clip: float = 8.0,
    qk_l2_clip: float = 22.627416997969522,
    rel_scale: float = -1.0,
    v_norm_eps: float = 0.0,
    sink_logit: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    log_scale_n_floor: int = 8192,
    log_scale_alpha: float = 0.1,
    sliding_window: int = 0,
    q_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for Inkling-2-Mini decode attention (dense or R4KV)."""
    squeeze_m = q_in.dim() == 3
    q_4d = q_in.unsqueeze(2) if squeeze_m else q_in
    b_sz, n_q_heads, _, dim = q_4d.shape
    n_kv_heads = int(k_cache.shape[1])
    max_seq_len = int(k_cache.shape[2])
    gqa_ratio = n_q_heads // n_kv_heads
    is_dense = int(k_bits) == 0 and int(v_bits) == 0

    qf = q_4d.to(torch.float32)
    if (not is_dense) and q_is_rotated:
        qf = _r4_fwht_ref(qf, dim)
    qf = _l2_clip_last_dim(qf, float(qk_l2_clip))

    seq_flat = seq_len.reshape(-1)
    qpos_flat = q_pos.reshape(-1) if q_pos is not None else None

    if attn_gate is not None:
        if attn_gate.dim() == 4 and attn_gate.shape[2] == 1:
            gate_3d = attn_gate.squeeze(2).to(torch.float32)
        elif attn_gate.dim() == 4 and attn_gate.shape[1] == 1:
            gate_3d = attn_gate.squeeze(1).to(torch.float32)
        elif attn_gate.dim() == 3:
            gate_3d = attn_gate.to(torch.float32)
        else:
            gate_3d = attn_gate.reshape(b_sz, n_q_heads, dim).to(torch.float32)
    else:
        gate_3d = None

    if q_rel is not None and rel_table is not None:
        qr_3d = q_rel.squeeze(2).to(torch.float32) if q_rel.dim() == 4 else q_rel.to(torch.float32)
        qr_3d = _l2_clip_last_dim(qr_3d, float(rel_l2_clip))
        rt_f = rel_table.to(torch.float32)
        eff_ext = int(rel_extent) if (rel_extent > 0 and rel_extent <= int(rt_f.shape[-2])) else int(rt_f.shape[-2])
    else:
        qr_3d = None
        rt_f = None
        eff_ext = 0

    out = torch.zeros((b_sz, n_q_heads, 1, dim), dtype=torch.float32, device=q_in.device)

    for b in range(b_sz):
        s_idx = b if (seq_flat.numel() >= b_sz and b_sz > 1) else 0
        eff_seq = max(0, min(int(seq_flat[s_idx].item()), max_seq_len))
        if eff_seq == 0:
            continue

        if qpos_flat is not None:
            qp_idx = b if (qpos_flat.numel() >= b_sz and b_sz > 1) else 0
            cur_qpos = int(qpos_flat[qp_idx].item())
        else:
            cur_qpos = eff_seq - 1

        eff_scale = float(attn_scale)
        if log_scale_alpha != 0.0 and log_scale_n_floor > 0 and eff_seq > int(log_scale_n_floor):
            eff_scale = eff_scale * (1.0 + float(log_scale_alpha) * math.log(float(eff_seq) / float(log_scale_n_floor)))
        eff_rel_scale = float(rel_scale) if rel_scale >= 0.0 else eff_scale

        t_min = max(0, eff_seq - int(sliding_window)) if (sliding_window > 0 and eff_seq > int(sliding_window)) else 0
        if is_dense:
            kb = k_cache[b, :, t_min:eff_seq, :].to(torch.float32)
            vb = v_cache[b, :, t_min:eff_seq, :].to(torch.float32)
        else:
            assert k_scales is not None and v_scales is not None
            kb = _r4_unpack_tokens_ref(
                k_cache[b, :, t_min:eff_seq, :], k_scales[b, :, t_min:eff_seq, :], int(k_bits), dim
            )
            vb = _r4_unpack_tokens_ref(
                v_cache[b, :, t_min:eff_seq, :], v_scales[b, :, t_min:eff_seq, :], int(v_bits), dim
            )

        kb = _l2_clip_last_dim(kb, float(qk_l2_clip))
        if v_norm_eps > 0.0:
            v_rms = torch.rsqrt((vb * vb).mean(dim=-1, keepdim=True) + float(v_norm_eps))
            vb = vb * v_rms

        if gqa_ratio > 1:
            kb_q = kb.repeat_interleave(gqa_ratio, dim=0)
            vb_q = vb.repeat_interleave(gqa_ratio, dim=0)
        else:
            kb_q = kb
            vb_q = vb

        # logits: [H_q, 1, L]
        logits = torch.matmul(qf[b], kb_q.transpose(-2, -1)) * eff_scale

        if qr_3d is not None and rt_f is not None:
            t_pos = torch.arange(t_min, eff_seq, device=q_in.device, dtype=torch.long)
            dist = (cur_qpos - t_pos).clamp(0, eff_ext - 1)
            if rt_f.dim() == 2:
                r_vec = _l2_clip_last_dim(rt_f[dist], float(rel_l2_clip))  # [L, d_rel]
                rel_bias = torch.einsum("hd,ld->hl", qr_3d[b], r_vec).unsqueeze(1)
            elif int(rt_f.shape[0]) == 1:
                r_vec = _l2_clip_last_dim(rt_f[0, dist], float(rel_l2_clip))
                rel_bias = torch.einsum("hd,ld->hl", qr_3d[b], r_vec).unsqueeze(1)
            elif int(rt_f.shape[0]) == n_q_heads:
                r_vec = _l2_clip_last_dim(rt_f[:, dist, :], float(rel_l2_clip))  # [H_q, L, d_rel]
                rel_bias = torch.einsum("hd,hld->hl", qr_3d[b], r_vec).unsqueeze(1)
            else:
                r_kv = _l2_clip_last_dim(rt_f[:, dist, :], float(rel_l2_clip))  # [H_kv, L, d_rel]
                r_vec = r_kv.repeat_interleave(gqa_ratio, dim=0)
                rel_bias = torch.einsum("hd,hld->hl", qr_3d[b], r_vec).unsqueeze(1)
            logits = logits + rel_bias * eff_rel_scale

        if sink_logit is not None:
            s_vec = sink_logit.to(torch.float32).reshape(-1)[:n_q_heads].view(n_q_heads, 1, 1)
            m_all = torch.maximum(logits.amax(dim=-1, keepdim=True), s_vec)
            exp_real = torch.exp(logits - m_all)
            exp_sink = torch.exp(s_vec - m_all)
            denom = exp_real.sum(dim=-1, keepdim=True) + exp_sink
            weights = exp_real / denom.clamp(min=1e-12)
        else:
            weights = F.softmax(logits, dim=-1, dtype=torch.float32)

        ob = torch.matmul(weights, vb_q)  # [H_q, 1, D]
        if gate_3d is not None:
            ob = ob * torch.sigmoid(gate_3d[b]).unsqueeze(1)
        out[b] = ob

    return out.squeeze(2) if squeeze_m else out


def _inkling_dyn_conv4_ref(
    x_in: torch.Tensor,
    ring_buf: torch.Tensor,
    taps: torch.Tensor,
    ring_pos: torch.Tensor,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    update_ring: bool = True,
    advance_ring_pos: bool = True,
    hist: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference for 4-tap dynamic causal conv with ring buffer."""
    squeeze_m = x_in.dim() == 3
    x_4d = x_in.unsqueeze(2) if squeeze_m else x_in
    b_sz, n_heads, m_tok, dim = x_4d.shape
    xf = x_4d.to(torch.float32)
    tf = taps.to(torch.float32)
    res_f = (
        (residual.unsqueeze(2) if squeeze_m else residual).to(torch.float32)
        if residual is not None
        else None
    )
    bias_f = bias.to(torch.float32) if bias is not None else None

    if tf.dim() == 2 and tf.shape[0] == n_heads:
        tap_mode = 1
    elif tf.dim() == 3 and tf.shape[0] == n_heads and tf.shape[1] == dim:
        tap_mode = 2
    elif tf.dim() == 3 and tf.shape[0] == b_sz and tf.shape[1] == n_heads and m_tok == 1:
        tap_mode = 0
        tf = tf.unsqueeze(2)
    elif tf.dim() == 4 and tf.shape[0] == b_sz and tf.shape[1] == n_heads and tf.shape[2] == m_tok:
        tap_mode = 0
    elif tf.dim() == 4 and tf.shape[0] == b_sz and tf.shape[1] == n_heads and tf.shape[2] == dim and m_tok == 1:
        tap_mode = 3
        tf = tf.unsqueeze(2)
    elif tf.dim() == 5 and tf.shape[:4] == (b_sz, n_heads, m_tok, dim):
        tap_mode = 3
    else:
        raise ValueError(f"unsupported taps shape {tuple(taps.shape)} for inkling_dyn_conv4")

    pos_flat = ring_pos.reshape(-1)
    y_out = torch.empty((b_sz, n_heads, m_tok, dim), dtype=torch.float32, device=x_in.device)

    for b in range(b_sz):
        p_idx = b if (pos_flat.numel() >= b_sz and b_sz > 1) else 0
        pos0 = int(pos_flat[p_idx].item())
        wslot0 = pos0 & 3
        v0 = ring_buf[b, :, (wslot0 + 1) & 3, :].to(torch.float32).clone()
        v1 = ring_buf[b, :, (wslot0 + 2) & 3, :].to(torch.float32).clone()
        v2 = ring_buf[b, :, (wslot0 + 3) & 3, :].to(torch.float32).clone()

        for m in range(m_tok):
            xm = xf[b, :, m, :]
            if tap_mode == 0:
                w = tf[b, :, m, :]  # [H, 4]
                w0, w1, w2, w3 = w[:, 0:1], w[:, 1:2], w[:, 2:3], w[:, 3:4]
            elif tap_mode == 1:
                w = tf  # [H, 4]
                w0, w1, w2, w3 = w[:, 0:1], w[:, 1:2], w[:, 2:3], w[:, 3:4]
            elif tap_mode == 2:
                w = tf  # [H, D, 4]
                w0, w1, w2, w3 = w[:, :, 0], w[:, :, 1], w[:, :, 2], w[:, :, 3]
            else:
                w = tf[b, :, m, :, :]  # [H, D, 4]
                w0, w1, w2, w3 = w[:, :, 0], w[:, :, 1], w[:, :, 2], w[:, :, 3]

            acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * xm
            if bias_f is not None:
                acc = acc + (bias_f if bias_f.dim() == 2 else bias_f.unsqueeze(-1))
            if res_f is not None:
                acc = acc + res_f[b, :, m, :]
            y_out[b, :, m, :] = acc

            if update_ring:
                ring_buf[b, :, (wslot0 + m) & 3, :] = x_4d[b, :, m, :].to(dtype=ring_buf.dtype)
                if hist is not None and hist.shape[2] > 0:
                    hist_cap = int(hist.shape[2])
                    hist[b, :, (pos0 + m) % hist_cap, :] = x_4d[b, :, m, :].to(dtype=hist.dtype)
            v0, v1, v2 = v1, v2, xm

    if update_ring and advance_ring_pos:
        ring_pos.add_(m_tok)

    y_cast = y_out.to(dtype=x_in.dtype)
    return y_cast.squeeze(2) if squeeze_m else y_cast


def r4kv_multiq_tree_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    tree_mask: torch.Tensor | None = None,
    k_tree: torch.Tensor | None = None,
    v_tree: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    page_size: int = 16,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    prefix_len_hint: int = -1,
    max_splits: int = 32,
    o_signs: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    skip_o_fwht: bool = False,
) -> torch.Tensor:
    """Multi-query (M_q in {2,4,8,16}) tree-mask contiguous/paged R4KV verify attention."""
    if isinstance(prefix_len, torch.Tensor):
        pref_t = prefix_len
    else:
        pref_t = torch.tensor([int(prefix_len)], dtype=torch.int64, device=q_in.device)
    if not (q_in.is_cuda and _cuda_ext_available()):
        out_ref = _r4kv_multiq_tree_verify_ref(
            q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            tree_mask=tree_mask, k_tree=k_tree, v_tree=v_tree,
            block_table=block_table, page_size=int(page_size),
        )
        eff_skip = bool(skip_o_fwht) and (attn_gate is None)
        if attn_gate is not None:
            g = attn_gate
            if g.dim() == 4 and g.size(3) == 2 * int(q_in.shape[3]):
                g = g.narrow(3, int(q_in.shape[3]), int(q_in.shape[3])).transpose(1, 2)
            elif g.dim() == 4 and g.size(1) == int(q_in.shape[2]) and g.size(2) == int(q_in.shape[1]) and int(q_in.shape[1]) != int(q_in.shape[2]):
                g = g.transpose(1, 2)
            elif g.dim() == 3:
                g = g.unsqueeze(2)
            out_ref = out_ref * torch.sigmoid(g.to(torch.float32))
        if eff_skip or o_signs is not None:
            b_sz, n_q_heads, m_tok, dim = out_ref.shape
            bshd = out_ref.transpose(1, 2).contiguous()
            if not eff_skip and o_signs is not None:
                sub_d = 64 if (out_sc is not None and out_sc.numel() == b_sz * m_tok * n_q_heads * (dim // 64)) else min(dim, 128)
                sg = o_signs.to(torch.float32).view(1, 1, n_q_heads, dim)
                bshd = _r4_fwht_ref(bshd * sg, sub_d)
            flat = bshd.view(b_sz, m_tok, n_q_heads * dim)
            if out_i8 is not None and out_sc is not None:
                n_grp = int(out_sc.shape[-1])
                grp_d = (n_q_heads * dim) // n_grp
                xg = flat.view(b_sz, m_tok, n_grp, grp_d)
                amax = xg.abs().amax(dim=-1)
                sc = torch.where(amax > 1e-8, amax / 127.0, torch.ones_like(amax))
                inv = torch.where(amax > 1e-8, 127.0 / amax, torch.zeros_like(amax))
                qi8 = torch.round(xg * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                out_i8.copy_(qi8.view_as(out_i8))
                out_sc.copy_(sc.view_as(out_sc))
                return out_i8
            return bshd
        return out_ref
    if (
        _use_direct_ext()
        or o_signs is not None
        or out_i8 is not None
        or attn_gate is not None
        or skip_o_fwht
    ):
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_multiq_tree_verify(
            q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            tree_mask, k_tree, v_tree, block_table, int(page_size),
            partial_out, partial_m, partial_l, int(prefix_len_hint), int(max_splits),
            o_signs, out_i8, out_sc, attn_gate, bool(skip_o_fwht),
        )
    return torch.ops.mate.r4kv_multiq_tree_verify(
        q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        tree_mask, k_tree, v_tree, block_table, int(page_size),
        partial_out, partial_m, partial_l, int(prefix_len_hint), int(max_splits),
    )


def r4kv_tensorspec_verify(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    prefix_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    tree_mask: torch.Tensor | None = None,
    k_tree: torch.Tensor | None = None,
    v_tree: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    page_size: int = 16,
) -> torch.Tensor:
    """R4-TensorSpec fused GQA x SpecTree m16n8k16 MMA verify with warp-uniform Block-BLASST."""
    if isinstance(prefix_len, torch.Tensor):
        pref_t = prefix_len
    else:
        pref_t = torch.tensor([int(prefix_len)], dtype=torch.int64, device=q_in.device)
    if not (q_in.is_cuda and _cuda_ext_available()):
        out = _r4kv_tensorspec_verify_ref(
            q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            tree_mask=tree_mask, k_tree=k_tree, v_tree=v_tree,
            block_table=block_table, page_size=int(page_size),
        )
        assert isinstance(out, torch.Tensor)
        return out
    if _use_direct_ext():
        ext = get_cuda_ext()
        if hasattr(ext, "mate_cuda_r4kv_tensorspec_verify"):
            return ext.mate_cuda_r4kv_tensorspec_verify(
                q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
                int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
                tree_mask, k_tree, v_tree, block_table, int(page_size),
            )
        return ext.mate_cuda_r4kv_multiq_tree_verify(
            q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            tree_mask, k_tree, v_tree, block_table, int(page_size),
            None, None, None, -1, 32,
        )
    return torch.ops.mate.r4kv_tensorspec_verify(
        q_in, k_packed, k_scales, v_packed, v_scales, pref_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        tree_mask, k_tree, v_tree, block_table, int(page_size),
    )


def r4kv_inkling_decode_attn(
    q_in: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_len: torch.Tensor | int,
    attn_scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    k_bits: int = 0,
    v_bits: int = 0,
    q_is_rotated: bool = False,
    q_rel: torch.Tensor | None = None,
    rel_table: torch.Tensor | None = None,
    rel_extent: int = 1024,
    rel_l2_clip: float = 8.0,
    qk_l2_clip: float = 22.627416997969522,
    rel_scale: float = -1.0,
    v_norm_eps: float = 0.0,
    sink_logit: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    log_scale_n_floor: int = 8192,
    log_scale_alpha: float = 0.1,
    sliding_window: int = 0,
    q_pos: torch.Tensor | int | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """Inkling-2-Mini decode attention (no-RoPE d_rel bias, qk_l2_clip, v_norm, sink logit, gate, log scaling)."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    if isinstance(q_pos, torch.Tensor):
        qpos_t: Optional[torch.Tensor] = q_pos
    elif q_pos is not None:
        qpos_t = torch.tensor([int(q_pos)], dtype=torch.int64, device=q_in.device)
    else:
        qpos_t = None

    if not (q_in.is_cuda and _cuda_ext_available()):
        return _r4kv_inkling_decode_attn_ref(
            q_in, k_cache, k_scales, v_cache, v_scales, seq_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            q_rel=q_rel, rel_table=rel_table, rel_extent=int(rel_extent),
            rel_l2_clip=float(rel_l2_clip), qk_l2_clip=float(qk_l2_clip),
            rel_scale=float(rel_scale), v_norm_eps=float(v_norm_eps),
            sink_logit=sink_logit, attn_gate=attn_gate,
            log_scale_n_floor=int(log_scale_n_floor), log_scale_alpha=float(log_scale_alpha),
            sliding_window=int(sliding_window), q_pos=qpos_t,
        )
    if _use_direct_ext():
        ext = get_cuda_ext()
        return ext.mate_cuda_r4kv_inkling_decode_attn(
            q_in, k_cache, k_scales, v_cache, v_scales, seq_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            q_rel, rel_table, int(rel_extent), float(rel_l2_clip),
            float(qk_l2_clip), float(rel_scale), float(v_norm_eps),
            sink_logit, attn_gate, int(log_scale_n_floor), float(log_scale_alpha),
            int(sliding_window), qpos_t, partial_out, partial_m, partial_l,
            int(seq_len_hint), int(max_splits),
        )
    return torch.ops.mate.r4kv_inkling_decode_attn(
        q_in, k_cache, k_scales, v_cache, v_scales, seq_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        q_rel, rel_table, int(rel_extent), float(rel_l2_clip),
        float(qk_l2_clip), float(rel_scale), float(v_norm_eps),
        sink_logit, attn_gate, int(log_scale_n_floor), float(log_scale_alpha),
        int(sliding_window), qpos_t, partial_out, partial_m, partial_l,
        int(seq_len_hint), int(max_splits),
    )


def inkling_dyn_conv4(
    x_in: torch.Tensor,
    ring_buf: torch.Tensor,
    taps: torch.Tensor,
    ring_pos: torch.Tensor | int,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    update_ring: bool = True,
    advance_ring_pos: bool = True,
    hist: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inkling-2-Mini 4-tap dynamic causal convolution with graph-safe ring buffer update."""
    if isinstance(ring_pos, torch.Tensor):
        pos_t = ring_pos
    else:
        pos_t = torch.tensor([int(ring_pos)], dtype=torch.int64, device=x_in.device)
    if not (x_in.is_cuda and _cuda_ext_available()):
        return _inkling_dyn_conv4_ref(
            x_in, ring_buf, taps, pos_t,
            residual=residual, bias=bias,
            update_ring=bool(update_ring), advance_ring_pos=bool(advance_ring_pos),
            hist=hist,
        )
    if _use_direct_ext():
        ext = get_cuda_ext()
        if hist is None:
            return ext.mate_cuda_inkling_dyn_conv4(
                x_in, ring_buf, taps, pos_t, residual, bias,
                bool(update_ring), bool(advance_ring_pos),
            )
        return ext.mate_cuda_inkling_dyn_conv4(
            x_in, ring_buf, taps, pos_t, residual, bias,
            bool(update_ring), bool(advance_ring_pos), hist,
        )
    return torch.ops.mate.inkling_dyn_conv4(
        x_in, ring_buf, taps, pos_t, residual, bias,
        bool(update_ring), bool(advance_ring_pos), hist,
    )


def _gemma4_compact_fp8_pack_ref(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    compact_buf: torch.Tensor,
    compact_scales: torch.Tensor,
    pos_t: torch.Tensor,
    rot_dim: int,
) -> None:
    """Exact PyTorch CPU/fallback reference for Gemma-4 compact dynamic per-row FP8 pack."""
    b, h_kv, m_tok, head_dim = k_in.shape
    if rot_dim <= 0 or rot_dim > head_dim:
        raise ValueError(f"rot_dim must be in (0, head_dim], got rot_dim={rot_dim}, head_dim={head_dim}")
    row = torch.cat((k_in.to(torch.float32), v_in[..., :rot_dim].to(torch.float32)), dim=-1)
    amax = row.abs().amax(dim=-1)
    scales = torch.where(amax > 1e-12, amax / 448.0, torch.ones_like(amax))
    inv_scales = torch.where(amax > 1e-12, 448.0 / amax, torch.zeros_like(amax))
    scaled = (row * inv_scales.unsqueeze(-1)).clamp(-448.0, 448.0)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)

    if pos_t.numel() == m_tok and m_tok > 1:
        pos_idx = pos_t.to(device=compact_buf.device, dtype=torch.long).reshape(m_tok)
    else:
        base = int(pos_t.reshape(-1)[0].item())
        pos_idx = torch.arange(base, base + m_tok, device=compact_buf.device, dtype=torch.long)

    max_seq = int(compact_buf.shape[2])
    valid = (pos_idx >= 0) & (pos_idx < max_seq)
    if bool(valid.all().item()):
        compact_buf.index_copy_(2, pos_idx, q_u8.to(device=compact_buf.device))
        compact_scales.index_copy_(2, pos_idx, scales.to(device=compact_scales.device, dtype=torch.float32))
    else:
        for i in range(m_tok):
            p = int(pos_idx[i].item())
            if 0 <= p < max_seq:
                compact_buf[:, :, p, :].copy_(q_u8[:, :, i, :].to(device=compact_buf.device))
                compact_scales[:, :, p].copy_(scales[:, :, i].to(device=compact_scales.device, dtype=torch.float32))


def gemma4_compact_fp8_pack(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    compact_buf: torch.Tensor,
    compact_scales: torch.Tensor,
    pos_tensor: torch.Tensor | int,
    rot_dim: int,
) -> None:
    """Pack Gemma-4 k_eq_v [k_rot, shared_unrot, v_rot] rows with dynamic per-row FP8 (max|row|/448)."""
    if isinstance(pos_tensor, torch.Tensor):
        pos_t = pos_tensor
    else:
        pos_t = torch.tensor([int(pos_tensor)], dtype=torch.int64, device=k_in.device)
    if not (k_in.is_cuda and _cuda_ext_available()):
        _gemma4_compact_fp8_pack_ref(k_in, v_in, compact_buf, compact_scales, pos_t, int(rot_dim))
        return
    ext = get_cuda_ext()
    ext.mate_cuda_gemma4_compact_fp8_pack(
        k_in, v_in, compact_buf, compact_scales, pos_t, int(rot_dim)
    )


def _gemma4_compact_fp8_decode_attn_ref(
    q_in: torch.Tensor,
    compact_buf: torch.Tensor,
    compact_scales: torch.Tensor,
    seq_len_t: torch.Tensor,
    rot_dim: int,
    attn_scale: float,
    attn_softcap: float = 0.0,
    sliding_window: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch CPU/fallback reference for Gemma-4 compact dynamic per-row FP8 decode attention."""
    b, h_q, m_q, head_dim = q_in.shape
    h_kv = int(compact_buf.shape[1])
    max_seq = int(compact_buf.shape[2])
    total_seq = min(int(seq_len_t.reshape(-1)[0].item()), max_seq)
    if total_seq <= 0:
        return torch.zeros_like(q_in)

    raw_u8 = compact_buf[:, :, :total_seq, :]
    sc = compact_scales[:, :, :total_seq].to(torch.float32).unsqueeze(-1)
    deq = raw_u8.view(torch.float8_e4m3fn).to(torch.float32) * sc

    k_full = deq[..., :head_dim]
    v_full = torch.cat((deq[..., head_dim : head_dim + rot_dim], deq[..., rot_dim:head_dim]), dim=-1)

    if pos_tensor is not None:
        if pos_tensor.numel() == m_q and m_q > 1:
            q_pos = pos_tensor.to(device=q_in.device, dtype=torch.long).reshape(m_q, 1)
        else:
            base = int(pos_tensor.reshape(-1)[0].item())
            q_pos = torch.arange(base, base + m_q, device=q_in.device, dtype=torch.long).reshape(m_q, 1)
    else:
        base = max(0, total_seq - m_q)
        q_pos = torch.arange(base, base + m_q, device=q_in.device, dtype=torch.long).reshape(m_q, 1)

    k_pos = torch.arange(total_seq, device=q_in.device, dtype=torch.long).reshape(1, total_seq)
    mask = k_pos <= q_pos
    if sliding_window > 0:
        mask = mask & (k_pos > (q_pos - int(sliding_window)))

    gqa = h_q // h_kv
    if gqa > 1:
        k_exp = k_full.repeat_interleave(gqa, dim=1)
        v_exp = v_full.repeat_interleave(gqa, dim=1)
    else:
        k_exp = k_full
        v_exp = v_full

    qf = q_in.to(torch.float32)
    scores = torch.matmul(qf, k_exp.transpose(-2, -1)) * float(attn_scale)
    if attn_softcap > 0.0:
        cap = float(attn_softcap)
        scores = cap * torch.tanh(scores / cap)
    scores = scores.masked_fill(~mask.view(1, 1, m_q, total_seq), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    out = torch.matmul(probs, v_exp)
    return out.to(dtype=q_in.dtype)


def gemma4_compact_fp8_decode_attn(
    q_in: torch.Tensor,
    compact_buf: torch.Tensor,
    compact_scales: torch.Tensor,
    seq_len: torch.Tensor | int,
    rot_dim: int,
    attn_scale: float,
    attn_softcap: float = 0.0,
    sliding_window: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode/verify attention over Gemma-4 compact dynamic per-row FP8 KV buffers."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    if not (q_in.is_cuda and _cuda_ext_available()):
        return _gemma4_compact_fp8_decode_attn_ref(
            q_in,
            compact_buf,
            compact_scales,
            seq_t,
            int(rot_dim),
            float(attn_scale),
            attn_softcap=float(attn_softcap),
            sliding_window=int(sliding_window),
            pos_tensor=pos_tensor,
        )
    ext = get_cuda_ext()
    return ext.mate_cuda_gemma4_compact_fp8_decode_attn(
        q_in,
        compact_buf,
        compact_scales,
        seq_t,
        int(rot_dim),
        float(attn_scale),
        float(attn_softcap),
        int(sliding_window),
        pos_tensor,
    )


# Direct C++-name aliases for callers matching kernel names verbatim
mate_cuda_e8_decode_attn = e8_decode_attn
mate_cuda_e8_decode_attn_v2 = e8_decode_attn_v2
mate_cuda_e8_decode_attn_v3 = e8_decode_attn_v3
mate_cuda_e8_pack_token = e8_pack_token
mate_cuda_e8_rotate = e8_rotate
mate_cuda_qk_norm_rope_e8_pack = qk_norm_rope_e8_pack
mate_cuda_kvarn_decode_attn = kvarn_decode_attn
mate_cuda_gemma4_compact_fp8_pack = gemma4_compact_fp8_pack
mate_cuda_gemma4_compact_fp8_decode_attn = gemma4_compact_fp8_decode_attn
mate_cuda_qk_norm_rope_r4_pack = qk_norm_rope_r4_pack
mate_cuda_r4_pack_range = r4_pack_range
mate_cuda_r4_unpack_range = r4_unpack_range
mate_cuda_r4kv_decode_attn = r4kv_decode_attn
mate_cuda_r4kv_tree_verify_attn = r4kv_tree_verify_attn
mate_cuda_r4kv_paged_write = r4kv_paged_write
mate_cuda_r4kv_paged_decode_attn = r4kv_paged_decode_attn
mate_cuda_r4kv_multiq_tree_verify = r4kv_multiq_tree_verify
mate_cuda_r4kv_inkling_decode_attn = r4kv_inkling_decode_attn
mate_cuda_inkling_dyn_conv4 = inkling_dyn_conv4
