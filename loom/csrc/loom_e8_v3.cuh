#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

namespace loom_e8_v3 {

// Warp-coalesced pure-ALU E8 v3 decode attention with SM120 N64/N64 register recycling.
torch::Tensor loom_cuda_e8_decode_attn_v3(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_rms,
    torch::Tensor v_packed,
    torch::Tensor v_rms,
    torch::Tensor betas_k,
    torch::Tensor betas_v,
    torch::Tensor seq_len_tensor,
    int64_t q_k,
    int64_t bpb_k,
    int64_t q_v,
    int64_t bpb_v,
    double attn_scale,
    c10::optional<torch::Tensor> pos_tensor = c10::nullopt,
    c10::optional<torch::Tensor> q4_lut = c10::nullopt,
    c10::optional<torch::Tensor> quats_k = c10::nullopt,
    c10::optional<torch::Tensor> quats_v = c10::nullopt,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32,
    int64_t g_tile_mode = 0);

}  // namespace loom_e8_v3
