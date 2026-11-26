#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

#include <cstdint>
#include <vector>

namespace mate_screened_head {

// Build coarse 2-bit (or 1-bit sign) plane + per-row/per-group FP16 scale and
// rounded-up FP16 Cauchy-Schwarz residual L2 norm index from CPTC trellis weights.
// Returns {coarse_packed (uint8), coarse_scales (float16), err_norms (float16)}.
std::vector<torch::Tensor> mate_cuda_build_screened_head_index(
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim = 128,
    int64_t coarse_bits = 2);

// Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head argmax.
// CUDA-Graph safe (zero host-device sync) with optional monotonic final_logit_softcapping
// and optional fused step_advance (token_id, pos, seq_len).
torch::Tensor mate_cuda_screened_head_argmax_i8(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    torch::Tensor coarse_packed,
    torch::Tensor coarse_scales,
    torch::Tensor err_norms,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim = 128,
    int64_t coarse_bits = 2,
    double final_logit_softcapping = 0.0,
    c10::optional<torch::Tensor> next_token_out = c10::nullopt,
    c10::optional<torch::Tensor> token_id_opt = c10::nullopt,
    c10::optional<torch::Tensor> pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> seq_len_opt = c10::nullopt,
    int64_t max_seq_len = 0,
    c10::optional<torch::Tensor> cand_counts_out = c10::nullopt);

// Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head top-K (K <= 64).
// Returns {top_vals [M, K] float32, top_idxs [M, K] int64, cand_counts [M] int32}.
std::vector<torch::Tensor> mate_cuda_screened_head_topk_i8(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    torch::Tensor coarse_packed,
    torch::Tensor coarse_scales,
    torch::Tensor err_norms,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t k = 1,
    int64_t subspace_dim = 128,
    int64_t coarse_bits = 2,
    double final_logit_softcapping = 0.0);

void register_screened_head_ops(pybind11::module_& m);

}  // namespace mate_screened_head
