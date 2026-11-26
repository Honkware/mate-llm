"""R4KV, E8, and KVarN KV-cache pack/unpack/decode attention ops for mate.cuda_ext."""
from __future__ import annotations

from typing import Optional

import torch

from ._build import _use_direct_ext, dtype_to_code, get_cuda_ext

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


# ---------------------------------------------------------------------------
# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# High-level Python dispatch wrappers
# ---------------------------------------------------------------------------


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
) -> torch.Tensor:
    """Single-launch fused QK-RMSNorm + optional Carrier-R4KV b_K strip + RoPE + FWHT + R4KV pack."""
    if carrier_bk is not None:
        return get_cuda_ext().mate_cuda_qk_norm_rope_r4_pack_ext(
            q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
            k_packed, k_scales, v_packed, v_scales,
            int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
            float(v_norm_eps), carrier_bk,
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


# Direct C++-name aliases for callers matching kernel names verbatim
mate_cuda_e8_decode_attn = e8_decode_attn
mate_cuda_e8_decode_attn_v2 = e8_decode_attn_v2
mate_cuda_e8_decode_attn_v3 = e8_decode_attn_v3
mate_cuda_e8_pack_token = e8_pack_token
mate_cuda_e8_rotate = e8_rotate
mate_cuda_qk_norm_rope_e8_pack = qk_norm_rope_e8_pack
mate_cuda_kvarn_decode_attn = kvarn_decode_attn
mate_cuda_qk_norm_rope_r4_pack = qk_norm_rope_r4_pack
mate_cuda_r4_pack_range = r4_pack_range
mate_cuda_r4_unpack_range = r4_unpack_range
mate_cuda_r4kv_decode_attn = r4kv_decode_attn
mate_cuda_r4kv_tree_verify_attn = r4kv_tree_verify_attn
mate_cuda_r4kv_paged_write = r4kv_paged_write
mate_cuda_r4kv_paged_decode_attn = r4kv_paged_decode_attn
