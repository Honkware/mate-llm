#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

namespace loom_gdn {

torch::Tensor loom_cuda_causal_conv1d_update(
    torch::Tensor x_new,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    bool apply_silu = true);

torch::Tensor loom_cuda_gdn_decode_step(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps = 1e-6);

torch::Tensor loom_cuda_gdn_prefill_chunk(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps = 1e-6);

std::vector<torch::Tensor> loom_cuda_gdn_decode_step_fwht_i8(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t subspace_dim,
    double norm_eps = 1e-6);

std::vector<torch::Tensor> loom_cuda_conv1d_gdn_decode_step_fwht_i8(
    torch::Tensor qkv_raw,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor pos_t,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t subspace_dim,
    double norm_eps = 1e-6);

torch::Tensor loom_cuda_bf16_skinny_gemv(
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    c10::optional<torch::Tensor> out_bf16_opt = c10::nullopt);

void loom_cuda_gdn_replay_fold_h2_fp8(
    torch::Tensor tape_qkv,
    torch::Tensor tape_a,
    torch::Tensor tape_b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state_fp8,
    torch::Tensor state_row_scale,
    torch::Tensor tape_len_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    double pace_clip_alpha = 0.0);

std::vector<torch::Tensor> loom_cuda_gdn_tree_verify_fwht_i8(
    torch::Tensor qkv_tree,
    torch::Tensor z_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    torch::Tensor tape_qkv,
    torch::Tensor tape_a,
    torch::Tensor tape_b,
    torch::Tensor tape_len_t,
    torch::Tensor parent_idx_t,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t subspace_dim,
    double norm_eps);

void loom_cuda_spec_verify_and_advance(
    torch::Tensor draft_tokens,
    torch::Tensor target_logits_or_toks,
    torch::Tensor draft_probs_opt,
    torch::Tensor dice_seeds_i64,
    torch::Tensor pos_t,
    torch::Tensor seq_len_t,
    torch::Tensor tape_len_t,
    torch::Tensor out_accepted_toks,
    torch::Tensor out_n_accepted,
    double temperature);

void register_gdn_ops(pybind11::module_& m);

}  // namespace loom_gdn
