"""Zero-overhead JIT-compiled native PyTorch CUDA C++ decode kernels for mate.

Provides lazy JIT compilation of ``mate/csrc/mate_cuda_kernels.cu`` and its
companion translation units via ``torch.utils.cpp_extension.load`` (cached
under ``~/.cache/mate_cuda_ext``) and registers functional
``torch.library.custom_op`` wrappers with fake implementations so
``torch.cuda.CUDAGraph`` and ``torch.compile`` capture cleanly without
Python-eager dispatch overhead.
"""
from __future__ import annotations

from typing import Any

import torch

from . import (
    _build,
    _ops_doorbell,
    _ops_gdn,
    _ops_gemv,
    _ops_hyper,
    _ops_inkling,
    _ops_kv,
    _ops_moe,
    _ops_offload,
    _ops_sparse_kv,
    _ops_spec,
)
from ._build import (
    _CODE_TO_DTYPE,
    _CSRC_PATH,
    _DEFAULT_CACHE_DIR,
    _DTYPE_TO_CODE,
    _PKG_DIR,
    _cache_build_dir,
    _extra_cuda_cflags,
    _find_nvcc,
    _is_disabled_by_env,
    _parse_arch_list_sm120_targets,
    _strip_cpp_comments_and_strings,
    _use_direct_ext,
    code_to_dtype,
    cuda_source_path,
    dtype_to_code,
    get_cuda_ext,
    get_last_error,
    is_available,
    verify_cuda_source_syntax,
)
from ._ops_gdn import (
    GDN_STATE_BF16_SR,
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    _fake_bf16_skinny_gemv,
    _fake_causal_conv1d_update,
    _fake_gdn_decode_step,
    _fake_gdn_decode_step_fwht_i8,
    _op_bf16_skinny_gemv,
    _op_causal_conv1d_update,
    _op_gdn_decode_step,
    _op_gdn_decode_step_fwht_i8,
    ancestor_mask_to_parent_idx,
    bf16_skinny_gemv,
    causal_conv1d_update,
    conv1d_gdn_ab_decode_step_fwht_i8,
    conv1d_gdn_decode_step_fwht_i8,
    conv1d_ring_commit,
    conv1d_ring_commit_ref,
    conv1d_ring_verify_rollback,
    conv1d_ring_verify_rollback_ref,
    e4m3fn_dequantize_rows,
    e4m3fn_quantize_rows,
    gdn_decode_step,
    gdn_decode_step_fwht_i8,
    gdn_decode_step_h2fp8,
    gdn_decode_step_h2fp8_ref,
    gdn_decode_step_ref,
    gdn_decode_step_unified,
    gdn_bole_tree_verify,
    gdn_bole_tree_verify_ref,
    gdn_prefill_chunk,
    gdn_replay_fold_h2_fp8,
    gdn_replay_fold_h2_fp8_ref,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_fwht_i8,
    gdn_tree_verify_ref,
    gdn_treewy_commit,
    gdn_treewy_commit_ref,
    gdn_treewy_verify,
    gdn_treewy_verify_ref,
    has_conv1d_gdn_ab_decode_step_fwht_i8,
    has_gdn_bole_tree_verify,
    mate_cuda_bf16_skinny_gemv,
    mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8,
    mate_cuda_conv1d_gdn_decode_step_fwht_i8,
    mate_cuda_conv1d_ring_commit,
    mate_cuda_conv1d_ring_verify_rollback,
    mate_cuda_gdn_bole_tree_verify,
    mate_cuda_gdn_decode_step_h2fp8,
    mate_cuda_gdn_prefill_chunk,
    mate_cuda_gdn_replay_fold_h2_fp8,
    mate_cuda_gdn_tree_verify_fwht_i8,
    mate_cuda_gdn_treewy_commit,
    mate_cuda_gdn_treewy_verify,
    mate_cuda_spec_verify_and_advance,
    mate_cuda_step_advance,
    parent_idx_to_ancestor_mask,
    precompute_ab_rot_i8,
    spec_verify_and_advance,
    spec_verify_and_advance_ref,
    step_advance,
)
from ._ops_gemv import (
    _fake_bhsd_to_fwht,
    _fake_gemma_postnorm_res_rmsnorm_fwht_i8,
    _fake_head_sample_trellis,
    _fake_nf12_gemv,
    _fake_residual_rmsnorm_fwht,
    _fake_residual_rmsnorm_fwht_multi,
    _fake_rmsnorm_fwht,
    _fake_signed_fwht,
    _fake_swiglu_fwht,
    _fake_trellis_gemm_t2tc,
    _fake_trellis_gemv,
    _fake_trellis_gemv_tc,
    _fake_trellis_gemv_tc_v3,
    _fake_trellis_gemv_v2,
    _fake_trellis_gemv_v3,
    _fake_trellis_gemv_v3_i8,
    _op_bhsd_to_fwht,
    _op_gemma_postnorm_res_rmsnorm_fwht_i8,
    _op_head_sample_trellis,
    _op_nf12_gemv,
    _op_residual_rmsnorm_fwht,
    _op_residual_rmsnorm_fwht_multi,
    _op_rmsnorm_fwht,
    _op_signed_fwht,
    _op_swiglu_fwht,
    _op_trellis_gemm_t2tc,
    _op_trellis_gemv,
    _op_trellis_gemv_tc,
    _op_trellis_gemv_tc_v3,
    _op_trellis_gemv_v2,
    _op_trellis_gemv_v3,
    _op_trellis_gemv_v3_i8,
    bhsd_to_fwht,
    bhsd_to_fwht_i8,
    build_screened_head_index,
    compute_screened_head_intervals_ref,
    cptc_decode_tiles,
    cptc_encode_tiles,
    dequantize_two_term_fp4_act,
    geglu_packed_fwht_i8,
    gemma_postnorm_res_rmsnorm_fwht_i8,
    has_quantize_rotated_i8,
    has_screened_head_ops,
    has_signed_fwht_i8,
    has_trellis_gemv_v3_i8_argmax_preq,
    has_trellis_gemv_v3_i8_batched_preq,
    has_trellis_ih4_imma_m8,
    head_sample_trellis,
    mate_cuda_bhsd_to_fwht,
    mate_cuda_bhsd_to_fwht_i8,
    mate_cuda_build_screened_head_index,
    mate_cuda_cptc_decode_tiles,
    mate_cuda_cptc_encode_tiles,
    mate_cuda_geglu_packed_fwht_i8,
    mate_cuda_head_sample_trellis,
    mate_cuda_nf12_gemv,
    mate_cuda_quantize_rotated_i8,
    mate_cuda_residual_rmsnorm_fwht,
    mate_cuda_residual_rmsnorm_fwht_i8,
    mate_cuda_residual_rmsnorm_fwht_multi,
    mate_cuda_rmsnorm_fwht,
    mate_cuda_screened_head_argmax_i8,
    mate_cuda_screened_head_topk_i8,
    mate_cuda_signed_fwht,
    mate_cuda_signed_fwht_i8,
    mate_cuda_swiglu_fwht,
    mate_cuda_swiglu_packed_fwht,
    mate_cuda_swiglu_packed_fwht_i8,
    mate_cuda_trellis_gemm_t2tc,
    mate_cuda_trellis_gemv,
    mate_cuda_trellis_gemv_tc,
    mate_cuda_trellis_gemv_tc_v3,
    mate_cuda_trellis_gemv_v2,
    mate_cuda_trellis_gemv_v3,
    mate_cuda_trellis_gemv_v3_i8_argmax_preq,
    mate_cuda_trellis_gemv_v3_i8_batched_preq,
    mate_cuda_trellis_gemv_v3_i8_preq,
    mate_cuda_trellis_ih4_imma_m8,
    nf12_gemv,
    quantize_rotated_i8,
    quantize_two_term_fp4_act,
    residual_rmsnorm_fwht,
    residual_rmsnorm_fwht_i8,
    residual_rmsnorm_fwht_multi,
    rmsnorm_fwht,
    screened_head_argmax_i8,
    screened_head_topk_i8,
    signed_fwht,
    signed_fwht_i8,
    swiglu_fwht,
    swiglu_packed_fwht,
    swiglu_packed_fwht_i8,
    trellis_gemm_t2tc,
    trellis_gemv,
    trellis_gemv_tc,
    trellis_gemv_tc_v3,
    trellis_gemv_v2,
    trellis_gemv_v3,
    trellis_gemv_v3_i8,
    trellis_gemv_v3_i8_argmax_preq,
    trellis_gemv_v3_i8_batched_preq,
    trellis_gemv_v3_i8_preq,
    trellis_ih4_imma_m8,
)
from ._ops_hyper import (
    HYPER_GR4,
    HYPER_IHC4,
    HYPER_INKLING_CTRL,
    HYPER_MEGA_MHC,
    has_hyper_res_ops,
    hyper_gr4,
    hyper_gr4_ref,
    hyper_ihc4,
    hyper_ihc4_ref,
    hyper_mega_mhc,
    hyper_mega_mhc_ref,
    hyper_res_forward,
    inkling_block_attn_res,
    inkling_block_attn_res_ref,
    inkling_ctrl,
    inkling_ctrl_ref,
    inkling_recurrence_nofma_ref,
    mate_cuda_hyper_gr4,
    mate_cuda_hyper_ihc4,
    mate_cuda_hyper_mega_mhc,
    mate_cuda_inkling_block_attn_res,
    mate_cuda_inkling_ctrl,
)
from ._ops_kv import (
    _E8_V3_SUPPORTED_RATES,
    _Q4_LUT_CACHE,
    _fake_e8_decode_attn,
    _fake_e8_decode_attn_v2,
    _fake_e8_decode_attn_v3,
    _fake_e8_pack_token,
    _fake_e8_rotate,
    _fake_kvarn_decode_attn,
    _fake_qk_norm_rope_e8_pack,
    _fake_qk_norm_rope_r4_pack,
    _fake_r4kv_decode_attn,
    _fake_r4kv_paged_decode_attn,
    _fake_r4kv_paged_write,
    _fake_r4kv_tree_verify_attn,
    _op_e8_decode_attn,
    _op_e8_decode_attn_v2,
    _op_e8_decode_attn_v3,
    _op_e8_pack_token,
    _op_e8_rotate,
    _op_kvarn_decode_attn,
    _op_qk_norm_rope_e8_pack,
    _op_qk_norm_rope_r4_pack,
    _op_r4kv_decode_attn,
    _op_r4kv_paged_decode_attn,
    _op_r4kv_paged_write,
    _op_r4kv_tree_verify_attn,
    e8_decode_attn,
    e8_decode_attn_v2,
    e8_decode_attn_v3,
    e8_pack_token,
    e8_rotate,
    gemma4_compact_fp8_decode_attn,
    gemma4_compact_fp8_pack,
    get_e8_q4_lut,
    inkling_dyn_conv4,
    kvarn_decode_attn,
    mate_cuda_e8_decode_attn,
    mate_cuda_e8_decode_attn_v2,
    mate_cuda_e8_decode_attn_v3,
    mate_cuda_e8_pack_token,
    mate_cuda_e8_rotate,
    mate_cuda_inkling_dyn_conv4,
    mate_cuda_kvarn_decode_attn,
    mate_cuda_qk_norm_rope_e8_pack,
    mate_cuda_qk_norm_rope_r4_pack,
    mate_cuda_r4_pack_range,
    mate_cuda_r4_unpack_range,
    mate_cuda_r4kv_decode_attn,
    mate_cuda_r4kv_inkling_decode_attn,
    mate_cuda_r4kv_multiq_tree_verify,
    mate_cuda_r4kv_paged_decode_attn,
    mate_cuda_r4kv_paged_write,
    mate_cuda_r4kv_tree_verify_attn,
    qk_norm_rope_e8_pack,
    qk_norm_rope_r4_pack,
    r4_pack_range,
    r4_unpack_range,
    r4kv_decode_attn,
    r4kv_inkling_decode_attn,
    r4kv_multiq_tree_verify,
    r4kv_paged_decode_attn,
    r4kv_paged_write,
    r4kv_tree_verify_attn,
)
from ._ops_moe import (
    MOE_BITS_SHIFT,
    MOE_SLOT_MASK,
    _fake_grouped_moe_trellis_ffn,
    _op_grouped_moe_trellis_ffn,
    decode_slot_table_entry,
    encode_slot_table_entry,
    grouped_moe_mxfp8,
    grouped_moe_mxfp8_ref,
    grouped_moe_nvfp4,
    grouped_moe_nvfp4_ref,
    grouped_moe_trellis_ffn,
    grouped_moe_trellis_i8,
    grouped_moe_trellis_i8_ref,
    latent_moe_trellis_i8,
    mate_cuda_grouped_moe_trellis_ffn,
    mate_cuda_grouped_moe_trellis_i8,
    mate_cuda_moe_group_sort,
    mate_cuda_moe_prealloc_workspace,
    mate_cuda_moe_route_topk,
    moe_activation_mul,
    moe_group_sort,
    moe_group_sort_ref,
    moe_prealloc_workspace,
    moe_route_topk,
    moe_route_topk_ref,
)
from ._ops_doorbell import (
    DOORBELL_FLAG_HAS_MISSES,
    DOORBELL_FLAG_TIMEOUT,
    DOORBELL_MAILBOX_HEADER_WORDS,
    DOORBELL_OFF_DONE_SEQ,
    DOORBELL_OFF_KICK_SEQ,
    DOORBELL_OFF_LAYER_ID,
    DOORBELL_OFF_MAX_MISSES,
    DOORBELL_OFF_MISS_COUNT,
    DOORBELL_OFF_MISS_EIDS,
    DOORBELL_OFF_STATUS_FLAGS,
    alloc_doorbell_mailbox,
    complete_mailbox_seq,
    doorbell_kick,
    doorbell_wait,
    has_doorbell_ops,
    psr_merge_partials,
    read_mailbox_misses,
)
from ._ops_sparse_kv import (
    CSA2_FULL,
    CSA2_REINDEX,
    CSA2_REUSE,
    FP4_E2M1_LUT,
    has_sparse_kv_ops,
    mla_fp4_decode,
    mla_fp4_decode_ref,
    mla_fp4_pack,
    mla_fp4_pack_ref,
    mla_fp4_quantize_tensor,
    mla_fp4_unpack_ref,
    mla_indexpool_select,
    mla_indexpool_select_ref,
    mla_sparse_decode,
    mla_sparse_decode_ref,
    qsa_hytopk_select,
    qsa_hytopk_select_ref,
    r4kv_sparse_block_decode,
    r4kv_sparse_block_decode_ref,
)
from ._ops_spec import (
    POLYGRAPH_PLAN_SIZE,
    POLYGRAPH_SLOT_ACTIVE_BATCH,
    POLYGRAPH_SLOT_ACTIVE_TILES,
    POLYGRAPH_SLOT_ACTIVE_TOKENS,
    POLYGRAPH_SLOT_MAX_BATCH,
    POLYGRAPH_SLOT_MAX_TILES,
    POLYGRAPH_SLOT_MAX_TOKENS,
    POLYGRAPH_SLOT_SEQ_LEN,
    POLYGRAPH_SLOT_START_POS,
    CppSuffixTrie,
    choose_int4_group_size,
    damoe_select_switch_bucket,
    dflash2_candidate_selector,
    dflash2_grouped_dynamic_conv,
    dflash_gqa_attn,
    dflash_rope_kv_append,
    gpu_sample_top_p_min_p,
    has_cpp_suffix_trie,
    has_dflash_int4_ops,
    has_polygraph_ops,
    has_spec_gpu_ops,
    int4_gemm,
    pack_int4_half_split,
    polygraph_tile_guard_copy,
    polygraph_update_plan,
    spec_verify_greedy,
    spec_verify_stochastic,
    unpack_int4_half_split,
)
from ._ops_inkling import (
    KV_MODE_FP8_E4M3,
    KV_MODE_R4KV_4BIT,
    KV_MODE_UNCOMPRESSED,
    has_inkling_engine_ops,
    inkling_bf16_gemv_fused,
    inkling_bf16_gemv_fused_ref,
    inkling_post_attn_mlp_pre,
    inkling_post_attn_mlp_pre_ref,
    inkling_post_mlp_res,
    inkling_post_mlp_res_ref,
    inkling_pre_attn_fused,
    inkling_pre_attn_fused_ref,
    inkling_qkv_sconv_clip_write,
    inkling_qkv_sconv_clip_write_ref,
    inkling_reset_l2_persistence,
    inkling_set_l2_persistence,
    inkling_splitk_attn_gate,
    inkling_splitk_attn_gate_ref,
)
from ._ops_offload import (
    OFFLOAD_TIER_NONE,
    OFFLOAD_TIER_NVME,
    OFFLOAD_TIER_RAM,
    OFFLOAD_TIER_VRAM,
    MateAsyncOffloadManager,
    create_async_offload_manager,
    has_offload_async_ops,
)

@torch.library.custom_op("mate::signed_fwht_typed", mutates_args=())
def _op_signed_fwht_typed(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    try:
        return ext.mate_cuda_signed_fwht(
            x, signs_in, int(subspace_dim), bool(inverse), int(out_dtype_code)
        )
    except TypeError:
        out = ext.mate_cuda_signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))
        return out.to(code_to_dtype(int(out_dtype_code)))


@_op_signed_fwht_typed.register_fake
def _fake_signed_fwht_typed(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=code_to_dtype(int(out_dtype_code)), device=x.device)


def signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int = 128,
    inverse: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Warp-butterfly signed FWHT on CUDA (BF16/FP16/FP32 -> FP32/FP16/BF16)."""
    if out_dtype is None or out_dtype == torch.float32:
        return torch.ops.mate.signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))
    code = dtype_to_code(out_dtype)
    return torch.ops.mate.signed_fwht_typed(
        x, signs_in, int(subspace_dim), bool(inverse), int(code)
    )


mate_cuda_signed_fwht = signed_fwht


def has_sample_logits() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_sample_logits."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "mate_cuda_sample_logits")


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    out_token: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-block sorting-free GPU top-k/top-p/temperature sampler -> int64[1]."""
    if logits.ndim not in (1, 2) or (logits.ndim == 2 and logits.shape[0] != 1):
        raise ValueError(
            f"logits must have shape [V] or [1, V], got {tuple(logits.shape)}"
        )
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    if logits.is_cuda and _use_direct_ext() and has_sample_logits():
        ext = get_cuda_ext()
        return ext.mate_cuda_sample_logits(
            logits,
            float(temperature),
            float(top_p),
            int(top_k),
            seed_u64,
            out_token,
        )
    lg = logits.reshape(-1).to(dtype=torch.float32)
    lg = torch.nan_to_num(lg, nan=-1e30, posinf=1e30, neginf=-1e30).clamp(-1e30, 1e30)
    if float(temperature) <= 0.0 or int(top_k) == 1:
        tok = torch.argmax(lg, dim=-1, keepdim=True).to(dtype=torch.int64)
    else:
        scaled = lg / float(temperature)
        vocab = int(scaled.shape[0])
        if 0 < int(top_k) < vocab:
            vals, _ = torch.topk(scaled, int(top_k))
            kth = vals[-1]
            scaled = torch.where(scaled >= kth, scaled, torch.full_like(scaled, -1e30))
        if 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove = (cum_probs - probs) > float(top_p)
            remove[0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -1e30)
            scaled = torch.empty_like(scaled).scatter_(0, sorted_idx, sorted_logits)
        probs = torch.softmax(scaled, dim=-1)
        gen = torch.Generator(device=probs.device)
        gen.manual_seed(seed_u64 & 0x7FFFFFFFFFFFFFFF)
        tok = torch.multinomial(probs, num_samples=1, generator=gen).to(dtype=torch.int64)
    if out_token is not None:
        out_token.reshape(-1)[0].copy_(tok[0])
        return out_token
    return tok


mate_cuda_sample_logits = sample_logits


def residual_rmsnorm_fwht_i8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
    normed_out: torch.Tensor | None = None,
    dh_out_signs: torch.Tensor | None = None,
    dh_subspace_dim: int = 0,
    return_x_bias: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused residual add + RMSNorm + signed FWHT + INT8 quant (+ optional DH inverse FWHT & x_bias)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    res_t = residual if residual is not None else torch.empty(0, dtype=x.dtype, device=x.device)
    fn = (
        ext.mate_cuda_residual_rmsnorm_fwht_i8_xbias
        if (return_x_bias and hasattr(ext, "mate_cuda_residual_rmsnorm_fwht_i8_xbias"))
        else ext.mate_cuda_residual_rmsnorm_fwht_i8
    )
    if dh_out_signs is not None and int(dh_subspace_dim) > 0:
        return fn(
            x,
            res_t,
            norm_weight,
            signs_in,
            float(eps),
            pad_in,
            int(subspace_dim),
            float(weight_offset),
            normed_out,
            dh_out_signs,
            int(dh_subspace_dim),
        )
    return fn(
        x,
        res_t,
        norm_weight,
        signs_in,
        float(eps),
        pad_in,
        int(subspace_dim),
        float(weight_offset),
        normed_out,
    )


mate_cuda_residual_rmsnorm_fwht_i8 = residual_rmsnorm_fwht_i8


def swiglu_packed_fwht_i8(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    dh_out_signs: torch.Tensor | None = None,
    dh_subspace_dim: int = 0,
    return_x_bias: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused packed gate_up SwiGLU + signed FWHT + INT8 quant (+ optional DH inverse FWHT & x_bias)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    fn = (
        ext.mate_cuda_swiglu_packed_fwht_i8_xbias
        if (return_x_bias and hasattr(ext, "mate_cuda_swiglu_packed_fwht_i8_xbias"))
        else ext.mate_cuda_swiglu_packed_fwht_i8
    )
    if dh_out_signs is not None and int(dh_subspace_dim) > 0:
        return fn(
            gate_up,
            signs_in,
            pad_in,
            int(subspace_dim),
            dh_out_signs,
            int(dh_subspace_dim),
        )
    return fn(
        gate_up,
        signs_in,
        pad_in,
        int(subspace_dim),
    )


mate_cuda_swiglu_packed_fwht_i8 = swiglu_packed_fwht_i8


_DYNAMIC_BUILD_STATE: dict[str, str] = {
    "_EXT": "_EXT_MOD",
    "_EXT_MOD": "_EXT_MOD",
    "_EXT_FAILED": "_EXT_BUILD_FAILED",
    "_EXT_BUILD_FAILED": "_EXT_BUILD_FAILED",
    "_FRONTIER_MOD": "_FRONTIER_MOD",
    "_FRONTIER_BUILD_FAILED": "_FRONTIER_BUILD_FAILED",
    "_LAST_ERROR": "_LAST_ERROR",
    "_IS_AVAILABLE_CACHE": "_IS_AVAILABLE_CACHE",
}


def __getattr__(name: str) -> Any:
    target = _DYNAMIC_BUILD_STATE.get(name)
    if target is not None:
        return getattr(_build, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_DYNAMIC_BUILD_STATE))
