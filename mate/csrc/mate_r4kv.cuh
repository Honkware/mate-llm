#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <vector>

namespace mate_r4kv {

torch::Tensor mate_cuda_qk_norm_rope_r4_pack(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t k_bits,
    int64_t v_bits,
    double norm_eps = 1e-6,
    double weight_offset = 0.0,
    bool rotate_q = true,
    double v_norm_eps = 0.0);

void mate_cuda_r4_pack_range(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t k_bits,
    int64_t v_bits);

std::vector<torch::Tensor> mate_cuda_r4_unpack_range(
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t end_pos,
    int64_t k_bits,
    int64_t v_bits,
    int64_t out_dtype_code = 2);

torch::Tensor mate_cuda_r4kv_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated = true,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32,
    c10::optional<torch::Tensor> o_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_i8_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_sc_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    bool skip_o_fwht = false);

torch::Tensor mate_cuda_qk_norm_rope_r4_pack_ext(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t k_bits,
    int64_t v_bits,
    double norm_eps = 1e-6,
    double weight_offset = 0.0,
    bool rotate_q = true,
    double v_norm_eps = 0.0,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt);

void mate_cuda_r4_pack_range_ext(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t k_bits,
    int64_t v_bits,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> cos_cache_opt = c10::nullopt,
    c10::optional<torch::Tensor> sin_cache_opt = c10::nullopt,
    c10::optional<torch::Tensor> rope_inv_freq_opt = c10::nullopt,
    bool k_is_pre_rope = false);

torch::Tensor mate_cuda_r4kv_decode_attn_ext(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated = true,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32,
    c10::optional<torch::Tensor> o_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_i8_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_sc_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    bool skip_o_fwht = false,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> rope_inv_freq_opt = c10::nullopt,
    bool dual_res_q = false);

torch::Tensor mate_cuda_r4kv_tree_verify_attn(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor prefix_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated = true,
    c10::optional<torch::Tensor> ancestor_mask_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_tree_opt = c10::nullopt,
    c10::optional<torch::Tensor> v_tree_opt = c10::nullopt,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> rope_inv_freq_opt = c10::nullopt,
    c10::optional<torch::Tensor> tree_pos_opt = c10::nullopt,
    bool dual_res_q = false);

void mate_cuda_r4kv_paged_write(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor slot_mapping,
    int64_t k_bits,
    int64_t v_bits,
    int64_t page_size = 16,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> cos_cache_opt = c10::nullopt,
    c10::optional<torch::Tensor> sin_cache_opt = c10::nullopt,
    c10::optional<torch::Tensor> pos_t_opt = c10::nullopt,
    c10::optional<torch::Tensor> rope_inv_freq_opt = c10::nullopt,
    bool k_is_pre_rope = false);

torch::Tensor mate_cuda_r4kv_paged_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    int64_t page_size = 16,
    bool q_is_rotated = true,
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> rope_inv_freq_opt = c10::nullopt,
    bool dual_res_q = false,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32);

void register_r4kv_ops(pybind11::module_& m);

}  // namespace mate_r4kv
