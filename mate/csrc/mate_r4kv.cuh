#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <vector>

namespace mate_r4kv {

// 32-token interleaved SOA KV page for D=128 4-bit K/V with group-32 FP16 scales.
// Layout keeps nibbles and scales in the same DRAM page for 128-bit streaming loads.
struct alignas(128) R4KVPage32 {
    static constexpr int TOKENS = 32;
    static constexpr int BYTES_PER_TOK = 64;
    static constexpr int SCALE_GROUPS = 4;

    uint8_t k_packed[TOKENS * BYTES_PER_TOK];
    uint16_t k_scales[TOKENS * SCALE_GROUPS];
    uint8_t v_packed[TOKENS * BYTES_PER_TOK];
    uint16_t v_scales[TOKENS * SCALE_GROUPS];
};
static_assert(sizeof(R4KVPage32) == 4608, "R4KVPage32 size must stay 4608 bytes");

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
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_dh_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_dh_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> v_dh_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0,
    c10::optional<torch::Tensor> rope_pos_vec_opt = c10::nullopt,
    int64_t q_head_stride = 0);

torch::Tensor mate_cuda_qk_norm_rope_r4_pack_dh(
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
    c10::optional<torch::Tensor> carrier_bk_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_dh_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_dh_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> v_dh_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0,
    c10::optional<torch::Tensor> rope_pos_vec_opt = c10::nullopt,
    int64_t q_head_stride = 0);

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

torch::Tensor mate_cuda_r4kv_multiq_tree_verify(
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
    c10::optional<torch::Tensor> tree_mask_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_tree_opt = c10::nullopt,
    c10::optional<torch::Tensor> v_tree_opt = c10::nullopt,
    c10::optional<torch::Tensor> block_table_opt = c10::nullopt,
    int64_t page_size = 16,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t prefix_len_hint = -1,
    int64_t max_splits = 32,
    c10::optional<torch::Tensor> o_signs_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_i8_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_sc_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    bool skip_o_fwht = false);

torch::Tensor mate_cuda_r4kv_inkling_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_cache,
    c10::optional<torch::Tensor> k_scales_opt,
    torch::Tensor v_cache,
    c10::optional<torch::Tensor> v_scales_opt,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated = false,
    c10::optional<torch::Tensor> q_rel_opt = c10::nullopt,
    c10::optional<torch::Tensor> rel_table_opt = c10::nullopt,
    int64_t rel_extent = 1024,
    double rel_l2_clip = 8.0,
    double qk_l2_clip = 22.627416997969522,
    double rel_scale = -1.0,
    double v_norm_eps = 0.0,
    c10::optional<torch::Tensor> sink_logit_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    int64_t log_scale_n_floor = 8192,
    double log_scale_alpha = 0.1,
    int64_t sliding_window = 0,
    c10::optional<torch::Tensor> q_pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32);

torch::Tensor mate_cuda_inkling_dyn_conv4(
    torch::Tensor x_in,
    torch::Tensor ring_buf,
    torch::Tensor taps,
    torch::Tensor ring_pos,
    c10::optional<torch::Tensor> residual_opt = c10::nullopt,
    c10::optional<torch::Tensor> bias_opt = c10::nullopt,
    bool update_ring = true,
    bool advance_ring_pos = true,
    c10::optional<torch::Tensor> hist_opt = c10::nullopt);

void register_r4kv_ops(pybind11::module_& m);

}  // namespace mate_r4kv
