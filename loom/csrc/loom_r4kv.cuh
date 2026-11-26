#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <vector>

namespace loom_r4kv {

torch::Tensor loom_cuda_qk_norm_rope_r4_pack(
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

void loom_cuda_r4_pack_range(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t k_bits,
    int64_t v_bits);

std::vector<torch::Tensor> loom_cuda_r4_unpack_range(
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t end_pos,
    int64_t k_bits,
    int64_t v_bits,
    int64_t out_dtype_code = 2);

torch::Tensor loom_cuda_r4kv_decode_attn(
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

void register_r4kv_ops(pybind11::module_& m);

}  // namespace loom_r4kv
