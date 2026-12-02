#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <cuda_runtime_api.h>
#include <cstddef>

namespace mate_gdn {

torch::Tensor mate_cuda_causal_conv1d_update(
    torch::Tensor x_new,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    bool apply_silu = true);

torch::Tensor mate_cuda_gdn_decode_step(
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

torch::Tensor mate_cuda_gdn_prefill_chunk(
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

std::vector<torch::Tensor> mate_cuda_gdn_decode_step_fwht_i8(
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

std::vector<torch::Tensor> mate_cuda_conv1d_gdn_decode_step_fwht_i8(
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

std::vector<torch::Tensor> mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8(
    torch::Tensor qkv_raw,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor pos_t,
    torch::Tensor z,
    torch::Tensor x_i8,
    torch::Tensor x_sc,
    torch::Tensor ab_w_rot_i8,
    torch::Tensor ab_row_sc,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t ab_subspace_dim,
    int64_t out_subspace_dim,
    double norm_eps = 1e-6,
    c10::optional<torch::Tensor> qkv_dh_signs = c10::nullopt,
    int64_t dh_subspace_dim = 0);

torch::Tensor mate_cuda_bf16_skinny_gemv(
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    c10::optional<torch::Tensor> out_bf16_opt = c10::nullopt);

void mate_cuda_gdn_replay_fold_h2_fp8(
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

std::vector<torch::Tensor> mate_cuda_gdn_tree_verify_fwht_i8(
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
    double norm_eps,
    bool append_tape_ab = false);

void mate_cuda_spec_verify_and_advance(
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

torch::Tensor mate_cuda_gdn_decode_step_h2fp8(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_fp8,
    torch::Tensor state_row_scale,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps = 1e-6,
    double pace_clip_alpha = 0.0,
    bool use_sr = false);

torch::Tensor mate_cuda_gdn_treewy_verify(
    torch::Tensor qkv_tree,
    torch::Tensor z_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    c10::optional<torch::Tensor> tape_qkv_opt,
    c10::optional<torch::Tensor> tape_a_opt,
    c10::optional<torch::Tensor> tape_b_opt,
    c10::optional<torch::Tensor> tape_len_t_opt,
    torch::Tensor parent_idx_t,
    c10::optional<torch::Tensor> accept_path_opt,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode = -1,
    double norm_eps = 1e-6,
    double pace_clip_alpha = 0.0);

void mate_cuda_gdn_treewy_commit(
    torch::Tensor qkv_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state,
    c10::optional<torch::Tensor> state_row_scale_opt,
    torch::Tensor accept_path_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode = -1,
    double pace_clip_alpha = 0.0);

void mate_cuda_gdn_treewy_commit_batched(
    torch::Tensor qkv_ptrs,
    torch::Tensor a_ptrs,
    torch::Tensor b_ptrs,
    torch::Tensor alog_ptrs,
    torch::Tensor dt_ptrs,
    torch::Tensor state_ptrs,
    c10::optional<torch::Tensor> scale_ptrs_opt,
    torch::Tensor accept_path_t,
    c10::optional<torch::Tensor> conv_ckpt_ptrs_opt,
    c10::optional<torch::Tensor> tape_raw_ptrs_opt,
    c10::optional<torch::Tensor> conv_idx_opt,
    int64_t m_tok,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t qkv_dim,
    int64_t conv_kernel_size,
    int64_t state_mode,
    int64_t qkv_dtype,
    int64_t a_dtype,
    int64_t b_dtype,
    int64_t alog_dtype,
    int64_t dt_dtype,
    int64_t scale_dtype = 0,
    int64_t conv_dtype = 2,
    double pace_clip_alpha = 0.0,
    int64_t pos_base = 0);

torch::Tensor mate_cuda_conv1d_ring_verify_rollback(
    torch::Tensor x_spec,
    torch::Tensor ring_state,
    torch::Tensor ring_pos_t,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    c10::optional<torch::Tensor> parent_idx_opt = c10::nullopt,
    c10::optional<torch::Tensor> accept_len_opt = c10::nullopt,
    c10::optional<torch::Tensor> accept_path_opt = c10::nullopt,
    int64_t dilation = 1,
    bool apply_silu = true,
    c10::optional<torch::Tensor> tape_raw_opt = c10::nullopt,
    c10::optional<torch::Tensor> tape_len_opt = c10::nullopt,
    c10::optional<torch::Tensor> write_tape_qkv_opt = c10::nullopt,
    bool append_tape_raw = false);

void mate_cuda_conv1d_ring_commit(
    torch::Tensor x_spec,
    torch::Tensor ring_state,
    torch::Tensor ring_pos_t,
    torch::Tensor accept_len_t,
    c10::optional<torch::Tensor> accept_path_opt = c10::nullopt);

torch::Tensor mate_cuda_gdn_bole_tree_verify(
    torch::Tensor qkv_forest,
    torch::Tensor z_forest,
    torch::Tensor a_forest,
    torch::Tensor b_forest,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    c10::optional<torch::Tensor> tape_qkv_opt,
    c10::optional<torch::Tensor> tape_a_opt,
    c10::optional<torch::Tensor> tape_b_opt,
    c10::optional<torch::Tensor> tape_len_t_opt,
    torch::Tensor parent_idx_t,
    c10::optional<torch::Tensor> cu_req_nodes_opt,
    c10::optional<torch::Tensor> accept_path_opt,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode = -1,
    double norm_eps = 1e-6,
    double pace_clip_alpha = 0.0,
    int64_t neumann_max_depth = 8);

torch::Tensor mate_cuda_gdn_deltalog_append(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_base,
    torch::Tensor log_k,
    torch::Tensor log_delta,
    torch::Tensor log_g,
    torch::Tensor log_cursor,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps = 1e-6,
    bool use_sigmoid_gate = false);

void mate_cuda_gdn_deltalog_merge(
    torch::Tensor state_base,
    torch::Tensor log_k,
    torch::Tensor log_delta,
    torch::Tensor log_g,
    torch::Tensor log_cursor,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim);

cudaError_t mate_gdn_set_l2_persistence(
    cudaStream_t stream,
    void* state_ptr,
    size_t n_bytes,
    float hit_ratio = 1.0f);

cudaError_t mate_gdn_reset_l2_persistence(cudaStream_t stream);

void mate_cuda_gdn_set_l2_persistence(
    torch::Tensor state,
    double hit_ratio = 1.0);

void mate_cuda_gdn_reset_l2_persistence();

void register_gdn_ops(pybind11::module_& m);

}  // namespace mate_gdn

