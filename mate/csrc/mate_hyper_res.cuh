#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

#include <cstdint>
#include <vector>

namespace mate_hyper {

enum HyperResMode : int64_t {
    HYPER_GR4 = 0,
    HYPER_IHC4 = 1,
    HYPER_MEGA_MHC = 2,
    HYPER_INKLING_CTRL = 3,
};

// Single-launch 4-branch Gated Residual (Qwen3.8-Flash-Next, rank r=320 dynamic
// projection) + state update + branch combine + RMSNorm + optional signed-FWHT-INT8.
// Returns [h_state_out, x_norm_out, x_i8, x_scales].
std::vector<torch::Tensor> mate_cuda_hyper_gr4(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor w_down,
    torch::Tensor w_up,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor b_res,
    torch::Tensor alpha_scales,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in = c10::nullopt,
    double eps = 1e-6,
    double weight_offset = 0.0,
    int64_t padded_in = 0,
    int64_t subspace_dim = 128,
    int64_t gate_act = 2,
    bool combine_after_update = true,
    c10::optional<torch::Tensor> h_state_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_norm_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_i8_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_scales_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> gates_out_opt = c10::nullopt);

// Single-launch 4-branch implicit Hyper-Connections (Hy4-Flash: Sinkhorn/convex
// branch mix + depth/width residual combine) + RMSNorm + optional signed-FWHT-INT8.
// Returns [h_state_out, x_norm_out, x_i8, x_scales].
std::vector<torch::Tensor> mate_cuda_hyper_ihc4(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor phi_width,
    torch::Tensor phi_pre,
    torch::Tensor phi_post,
    torch::Tensor b_width,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor alpha_scales,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in = c10::nullopt,
    double eps = 1e-6,
    double weight_offset = 0.0,
    int64_t sinkhorn_iters = 20,
    double sinkhorn_eps = 1e-6,
    bool convex_pre = true,
    int64_t padded_in = 0,
    int64_t subspace_dim = 128,
    bool combine_after_update = true,
    c10::optional<torch::Tensor> h_state_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_norm_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_i8_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_scales_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> gates_out_opt = c10::nullopt);

// Single-launch DeepSeek-V4.1 Mega-mHC (doubly-stochastic Sinkhorn-projected
// n x n branch mixing + pre/post dynamic gates) + RMSNorm + optional signed-FWHT-INT8.
// Returns [h_state_out, x_norm_out, x_i8, x_scales].
std::vector<torch::Tensor> mate_cuda_hyper_mega_mhc(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor phi_all,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor b_res,
    torch::Tensor alpha_scales,
    c10::optional<torch::Tensor> phi_rms_weight,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in = c10::nullopt,
    double eps = 1e-6,
    double weight_offset = 0.0,
    int64_t sinkhorn_iters = 20,
    double sinkhorn_eps = 1e-6,
    int64_t padded_in = 0,
    int64_t subspace_dim = 128,
    bool combine_after_update = true,
    c10::optional<torch::Tensor> h_state_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_norm_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_i8_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_scales_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> gates_out_opt = c10::nullopt);

// Single-launch Inkling-2-Mini 6-layer Block Attention Residual over depth history
// + optional RMSNorm + optional signed-FWHT-INT8.
// Returns [h_res_out, x_norm_out, x_i8, x_scales].
std::vector<torch::Tensor> mate_cuda_inkling_block_attn_res(
    torch::Tensor depth_hist,
    torch::Tensor q_proj,
    c10::optional<torch::Tensor> key_norm_weight = c10::nullopt,
    c10::optional<torch::Tensor> out_norm_weight = c10::nullopt,
    c10::optional<torch::Tensor> signs_in = c10::nullopt,
    double attn_scale = 1.0,
    double eps = 1e-6,
    double weight_offset = 0.0,
    int64_t padded_in = 0,
    int64_t subspace_dim = 128,
    c10::optional<torch::Tensor> h_res_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_norm_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_i8_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_scales_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_weights_out_opt = c10::nullopt);

// Single-launch Inkling-2-Mini rank-64 strict IEEE-754 non-FMA FP32 cross-pass
// controllers ((1 - tanh(f)) * x + tanh(g) * m) with optional fused Block Attention
// Residual input, optional RMSNorm, and optional signed-FWHT-INT8 output.
// Returns [y_ctrl_out, x_norm_out, x_i8, x_scales].
std::vector<torch::Tensor> mate_cuda_inkling_ctrl(
    c10::optional<torch::Tensor> x_in,
    torch::Tensor m_in,
    torch::Tensor w_f_down,
    torch::Tensor w_f_up,
    torch::Tensor w_g_down,
    torch::Tensor w_g_up,
    c10::optional<torch::Tensor> b_f_down = c10::nullopt,
    c10::optional<torch::Tensor> b_f_up = c10::nullopt,
    c10::optional<torch::Tensor> b_g_down = c10::nullopt,
    c10::optional<torch::Tensor> b_g_up = c10::nullopt,
    c10::optional<torch::Tensor> depth_hist = c10::nullopt,
    c10::optional<torch::Tensor> q_proj = c10::nullopt,
    c10::optional<torch::Tensor> key_norm_weight = c10::nullopt,
    c10::optional<torch::Tensor> out_norm_weight = c10::nullopt,
    c10::optional<torch::Tensor> signs_in = c10::nullopt,
    double attn_scale = 1.0,
    double eps = 1e-6,
    double weight_offset = 0.0,
    int64_t padded_in = 0,
    int64_t subspace_dim = 128,
    c10::optional<torch::Tensor> y_ctrl_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_norm_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_i8_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> x_scales_out_opt = c10::nullopt);

void register_hyper_res_ops(pybind11::module_& m);

}  // namespace mate_hyper
