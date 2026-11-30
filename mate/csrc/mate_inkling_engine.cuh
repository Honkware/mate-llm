#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace mate_inkling {

// KV cache storage modes shared by qkv_sconv_clip_write and splitk_attn_gate:
//   0 = BF16 / FP16 / FP32 uncompressed (sliding window sw=1024 ring or global)
//   1 = FP8 E4M3FN (optional per-head or per-group32 scale)
//   2 = R4KV 4-bit symmetric mid-tread packed nibbles + FP16 group-32 scales
//   3 = R4K/R2V 4-bit keys + 2-bit values with FP16 group-32 scales
//   4 = LoopVQ 0.25-0.50 bpe sub-vector VQ codes + FP16 vector scales
constexpr int64_t KV_MODE_UNCOMPRESSED = 0;
constexpr int64_t KV_MODE_FP8_E4M3 = 1;
constexpr int64_t KV_MODE_R4KV_4BIT = 2;
constexpr int64_t KV_MODE_R4K_R2V = 3;
constexpr int64_t KV_MODE_LOOPVQ = 4;

// 1. Fused per-visit pre-attention stage (1 CTA per token m in [0..M)):
//    - Optional BlockAttentionResidual (1 query for sliding, 3 queries [q,k,v] for full)
//    - Optional MessageAttentionResidual (4 queries [q,k,v,mlp] over prev_blocks + prev_hidden)
//    - Optional 3x Inkling2LoopMessageGate ((1 - tanh(forget)) * h + tanh(gain) * msg)
//    - Weighted RMSNorm (input_layernorm for sliding or q/k/v_input_layernorm for full)
// Returns:
//   - [out_q] when is_sliding && !has_messages (unless out_k_opt/out_v_opt are provided)
//   - [out_q, out_k, out_v] when !is_sliding && !has_messages
//   - [out_q, out_k, out_v, out_mlp_msg] when has_messages
std::vector<torch::Tensor> mate_cuda_inkling_pre_attn_fused(
    torch::Tensor hidden,
    torch::Tensor block_states,
    int64_t n_blocks,
    c10::optional<torch::Tensor> attn_res_query_opt,
    torch::Tensor q_norm_w,
    c10::optional<torch::Tensor> k_norm_w_opt,
    c10::optional<torch::Tensor> v_norm_w_opt,
    bool is_sliding,
    c10::optional<torch::Tensor> prev_blocks_opt = c10::nullopt,
    int64_t n_prev_blocks = -1,
    c10::optional<torch::Tensor> prev_hidden_opt = c10::nullopt,
    c10::optional<torch::Tensor> message_query_opt = c10::nullopt,
    c10::optional<torch::Tensor> msg_down_w_opt = c10::nullopt,
    c10::optional<torch::Tensor> msg_forget_w_opt = c10::nullopt,
    c10::optional<torch::Tensor> msg_gain_w_opt = c10::nullopt,
    double rms_norm_eps = 1e-6,
    int64_t out_dtype_code = -1,
    c10::optional<torch::Tensor> out_q_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_k_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_v_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_mlp_msg_opt = c10::nullopt);

// 2. Warp-parallel BF16 GEMV for M in [1..8] using vectorized uint4 (8x BF16) loads,
//    4 warps/CTA, 2 rows/warp; dispatches to at::mm_out (cuBLAS BF16 Tensor Cores) for M >= 9.
torch::Tensor mate_cuda_inkling_bf16_gemv_fused(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

// 2b. Single-launch 3-branch BF16 GEMV for Q/K/V projections when M in [1..8];
//     dispatches to cuBLAS at::mm_out for M >= 9.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_inkling_bf16_gemv_qkv3(
    torch::Tensor q_in,
    torch::Tensor w_q,
    torch::Tensor k_in,
    torch::Tensor w_k,
    torch::Tensor v_in,
    torch::Tensor w_v);

// 2c. Per-row FP8 E4M3FN GEMV for M in [1..8] (1 warp/row, 4 rows/CTA, 2x unrolled uint4
//     pipelined loads, cooperative sh_x cache for K<=4096, PTX cvt.rn.f16x2.e4m3x2 decode on
//     sm_89+); dispatches to FP8 TC _scaled_mm for M >= 9.
torch::Tensor mate_cuda_inkling_fp8_gemv_fused(
    torch::Tensor x,
    torch::Tensor w_fp8,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

// 2d. Single-launch 3-branch per-row FP8 E4M3FN GEMV for Q/K/V projections when M in [1..8]
//     (1 warp/row, 2x unrolled uint4 pipelined loads, cooperative sh_x cache);
//     dispatches to FP8 TC _scaled_mm for M >= 9.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_inkling_fp8_gemv_qkv3(
    torch::Tensor q_in,
    torch::Tensor w_q_fp8,
    torch::Tensor s_q,
    torch::Tensor k_in,
    torch::Tensor w_k_fp8,
    torch::Tensor s_k,
    torch::Tensor v_in,
    torch::Tensor w_v_fp8,
    torch::Tensor s_v);

// 3. Fused Q/Rel ScaledL2Clip (+ LogScale on full layers), K/V static or dynamic 4-tap
//    short convolution + rollbackable conv ring update, K L2Clip, V UnweightedRMSNorm,
//    and KV cache write (BF16/FP16/FP32, FP8 E4M3FN, or R4KV 4-bit packed+scale).
//    Returns [q_out [M, H_q, D], rel_out [M, H_q, d_rel]].
std::vector<torch::Tensor> mate_cuda_inkling_qkv_sconv_clip_write(
    torch::Tensor q_raw,
    torch::Tensor k_raw,
    torch::Tensor v_raw,
    torch::Tensor rel_raw,
    torch::Tensor q_clip_scale,
    torch::Tensor rel_clip_scale,
    torch::Tensor k_sconv_w_lag,
    torch::Tensor v_sconv_w_lag,
    c10::optional<torch::Tensor> k_dyn_w_opt,
    c10::optional<torch::Tensor> v_dyn_w_opt,
    torch::Tensor k_conv_buf,
    torch::Tensor v_conv_buf,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    c10::optional<torch::Tensor> k_scales_opt,
    c10::optional<torch::Tensor> v_scales_opt,
    torch::Tensor slot_ids,
    torch::Tensor pos_ids,
    int64_t kv_mode = KV_MODE_UNCOMPRESSED,
    bool is_sliding = true,
    bool is_ring_cache = true,
    bool update_cache = true,
    bool use_r4_fwht = false,
    double qk_clip_threshold = 22.627416997969522,
    double rel_clip_threshold = 8.0,
    int64_t log_n_floor = 8192,
    double log_alpha = 0.1,
    double rms_norm_eps = 1e-6,
    c10::optional<torch::Tensor> q_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> rel_out_opt = c10::nullopt,
    bool slots_grouped = false,
    int64_t max_tokens_per_slot = 0);

// 4. Split-K FlashDecoding attention with on-the-fly relative position bias
//    (rel_states . rel_table[:, dist]), exact per-token sink logit, sliding sw=1024 ring
//    or long-context global KV (BF16/FP8/R4KV), grouped-slot query sharing, and fused sigmoid gate.
torch::Tensor mate_cuda_inkling_splitk_attn_gate(
    torch::Tensor q,
    torch::Tensor rel_states,
    torch::Tensor rel_table,
    torch::Tensor sinks,
    c10::optional<torch::Tensor> gate_attn_opt,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    c10::optional<torch::Tensor> k_scales_opt,
    c10::optional<torch::Tensor> v_scales_opt,
    torch::Tensor slot_ids,
    torch::Tensor pos_ids,
    int64_t kv_mode = KV_MODE_UNCOMPRESSED,
    int64_t sliding_window = 1024,
    bool is_ring_cache = true,
    bool rel_table_transposed = false,
    bool use_r4_fwht = false,
    double attn_scale = -1.0,
    int64_t num_splits = 0,
    int64_t kv_len_hint = -1,
    int64_t max_splits = 32,
    int64_t out_dtype_code = -1,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt,
    bool slots_grouped = false,
    int64_t max_tokens_per_slot = 0);

// 5. Fused post-attention short convolution + ring update + exact is_block_boundary
//    residual and block_states write + mlp_input BlockAttentionResidual + optional
//    mlp_message_gate + post_attn_norm.
//    Returns [out_mlp_in [M, H] (out_dtype), out_residual [M, H] (float32)].
std::vector<torch::Tensor> mate_cuda_inkling_post_attn_mlp_pre(
    torch::Tensor attn_out,
    torch::Tensor block_residual,
    torch::Tensor block_states,
    int64_t n_blocks,
    torch::Tensor sconv_w_lag,
    torch::Tensor conv_buf,
    torch::Tensor slot_ids,
    torch::Tensor pos_ids,
    torch::Tensor mlp_res_query,
    torch::Tensor post_attn_norm_w,
    bool is_block_boundary,
    bool update_cache = true,
    c10::optional<torch::Tensor> mlp_msg_opt = c10::nullopt,
    c10::optional<torch::Tensor> mlp_msg_down_w_opt = c10::nullopt,
    c10::optional<torch::Tensor> mlp_msg_forget_w_opt = c10::nullopt,
    c10::optional<torch::Tensor> mlp_msg_gain_w_opt = c10::nullopt,
    double rms_norm_eps = 1e-6,
    int64_t out_dtype_code = -1,
    c10::optional<torch::Tensor> out_mlp_in_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_residual_opt = c10::nullopt,
    bool slots_grouped = false,
    int64_t max_tokens_per_slot = 0);

// 6. Fused post-MLP short convolution + ring update + residual addition.
torch::Tensor mate_cuda_inkling_post_mlp_res(
    torch::Tensor mlp_out,
    torch::Tensor residual,
    torch::Tensor sconv_w_lag,
    torch::Tensor conv_buf,
    torch::Tensor slot_ids,
    torch::Tensor pos_ids,
    bool update_cache = true,
    int64_t out_dtype_code = -1,
    c10::optional<torch::Tensor> out_opt = c10::nullopt,
    bool slots_grouped = false,
    int64_t max_tokens_per_slot = 0);

// 7. Fused deterministic router projection + sigmoid top-K with bit-exact M=1..8 parity.
std::tuple<torch::Tensor, torch::Tensor> mate_cuda_inkling_router_topk(
    torch::Tensor x,
    torch::Tensor gate_w,
    c10::optional<torch::Tensor> router_bias_opt = c10::nullopt,
    int64_t top_k = 8,
    double route_scale = 8.0,
    bool renorm = true);

// 8. L2 cache persistence window pinning for hot Inkling state tensors.
cudaError_t mate_inkling_set_l2_persistence(
    cudaStream_t stream,
    void* ptr,
    size_t n_bytes,
    float hit_ratio = 1.0f);

cudaError_t mate_inkling_reset_l2_persistence(cudaStream_t stream);

void mate_cuda_inkling_set_l2_persistence(
    torch::Tensor tensor,
    double hit_ratio = 1.0);

void mate_cuda_inkling_reset_l2_persistence();

// 9. LoopQuant LCTC/ILPA per-loop conditioned svh scaling and symmetric activation clipping.
torch::Tensor mate_cuda_inkling_loopquant_svh_clip(
    torch::Tensor x,
    torch::Tensor svh_table,
    int64_t loop_pass,
    c10::optional<torch::Tensor> clip_thresh_table_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

// 10a. LoopVQ sub-vector VQ encoder (0.25-0.50 bpe packed uint8 codes + FP16 vector scales).
std::tuple<torch::Tensor, torch::Tensor> mate_cuda_inkling_loopvq_encode(
    torch::Tensor x,
    torch::Tensor codebook,
    int64_t codebook_bits = 8,
    c10::optional<torch::Tensor> out_codes_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_scales_opt = c10::nullopt);

// 10b. LoopVQ sub-vector VQ decoder (unpacks 4-bit/8-bit codes and rescales by FP16 vector scales).
torch::Tensor mate_cuda_inkling_loopvq_decode(
    torch::Tensor codes,
    torch::Tensor scales,
    torch::Tensor codebook,
    int64_t codebook_bits = 8,
    int64_t out_dtype_code = -1,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

void register_inkling_engine_ops(pybind11::module_& m);

}  // namespace mate_inkling
