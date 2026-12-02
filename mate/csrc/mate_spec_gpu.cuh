#pragma once

#include <c10/util/Optional.h>
#include <torch/extension.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mate_spec_gpu {

constexpr int64_t kInt4EpiLinear = 0;
constexpr int64_t kInt4EpiArgmax = 1;
constexpr int64_t kInt4EpiTopK16 = 2;
constexpr int64_t kDFlashAttnSplits = 16;

// Zero-host-sync GPU greedy speculative verification for B>=1 and draft width K>=1.
// Inputs:
//   target_logits:  [B, K+1, V] float32/bfloat16/float16 CUDA tensor
//   draft_ids:      [B, K] int32 or int64 CUDA tensor
//   seq_lens:       [B] int32 CUDA tensor (updated in-place: seq_lens[b] += 1 + n_accepted[b])
//   scratch_argmax: optional pre-allocated [>= B*(K+1)] int64 CUDA tensor
// Outputs (written in-place, CUDA-Graph-safe, zero host sync):
//   out_tokens:     [B, K+1] int64 CUDA tensor (valid prefix is [0 .. n_accepted[b]])
//   out_n_accepted: [B] int32 CUDA tensor (number of accepted draft tokens in [0..K])
//   out_next_token: [B] int64 CUDA tensor (bonus or correction token at index n_accepted[b])
void mate_cuda_spec_verify_greedy(
    torch::Tensor target_logits,
    torch::Tensor draft_ids,
    torch::Tensor seq_lens,
    torch::Tensor out_tokens,
    torch::Tensor out_n_accepted,
    torch::Tensor out_next_token,
    c10::optional<torch::Tensor> scratch_argmax = c10::nullopt);

// Zero-host-sync GPU lossless stochastic rejection sampling (Leviathan/Chen) for B>=1, K>=1.
// Inputs:
//   target_logits: [B, K+1, V] float32/bfloat16/float16 CUDA tensor
//   draft_logits:  [B, K, V] float32/bfloat16/float16 CUDA tensor
//   draft_ids:     [B, K] int32 or int64 CUDA tensor
//   seq_lens:      [B] int32 CUDA tensor (updated in-place: seq_lens[b] += 1 + n_accepted[b])
//   temperature:   > 0.0
//   seed:          base Philox RNG seed
//   step_counter:  [1] int64 CUDA tensor (incremented in-place on GPU in a 1-thread epilogue)
// Outputs (written in-place, CUDA-Graph-safe, zero host sync):
//   out_tokens:     [B, K+1] int64 CUDA tensor
//   out_n_accepted: [B] int32 CUDA tensor
//   out_next_token: [B] int64 CUDA tensor
void mate_cuda_spec_verify_stochastic(
    torch::Tensor target_logits,
    torch::Tensor draft_logits,
    torch::Tensor draft_ids,
    torch::Tensor seq_lens,
    double temperature,
    int64_t seed,
    torch::Tensor step_counter,
    torch::Tensor out_tokens,
    torch::Tensor out_n_accepted,
    torch::Tensor out_next_token);

// Zero-host-sync GPU Top-P / Min-P / Temperature sampler for B>=1.
// Inputs:
//   logits:         [B, V] float32/bfloat16/float16 CUDA tensor
//   temperature:    <= 0.0 for greedy argmax, > 0.0 for stochastic sampling
//   top_p:          in (0.0, 1.0] (1.0 disables nucleus truncation)
//   min_p:          in [0.0, 1.0] (0.0 disables min-p truncation)
//   seed:           base Philox seed
//   step_counter:   [1] int64 CUDA tensor (incremented in-place on GPU in a 1-thread epilogue)
// Outputs:
//   out_tokens:     [B] int64 CUDA tensor
void mate_cuda_gpu_sample_top_p_min_p(
    torch::Tensor logits,
    double temperature,
    double top_p,
    double min_p,
    int64_t seed,
    torch::Tensor step_counter,
    torch::Tensor out_tokens);

// Fast C++ rolling 64-bit hash-map suffix trie with O(1) lookup and exact crop() rollback.
class MateCppSuffixTrie {
public:
    static constexpr int64_t kMaxIndexLen = 16;

    MateCppSuffixTrie() = default;

    void reset();
    void observe(const std::vector<int64_t>& tokens);
    void crop(int64_t new_len);
    std::vector<int64_t> propose(
        int64_t max_k,
        int64_t min_match_len = 2,
        int64_t max_match_len = 16) const;
    int64_t size() const;

private:
    static uint64_t mix_token(int64_t tok);
    static uint64_t make_key(uint64_t hash_val, int64_t len);
    bool suffix_equals(int64_t end_a, int64_t end_b, int64_t len) const;

    std::vector<int64_t> history_;
    std::unordered_map<uint64_t, std::vector<int64_t>> table_;
};

// Zero-host-sync GPU update of fixed-address int32[8] PolyGraph PlanBuffer.
// Layout: [0]=active_batch, [1]=max_batch, [2]=active_tokens, [3]=max_tokens,
//         [4]=active_tiles, [5]=max_tiles, [6]=start_pos, [7]=seq_len.
void mate_cuda_polygraph_update_plan(
    torch::Tensor plan_buf,
    int64_t active_batch,
    int64_t max_batch,
    int64_t active_tokens,
    int64_t max_tokens,
    int64_t active_tiles,
    int64_t max_tiles,
    int64_t start_pos,
    int64_t seq_len);

// CUDA-Graph-safe tile-guarded copy kernel reading active_tiles from plan_buf[4].
// Inactive tiles (blockIdx.x >= plan_buf[4]) exit immediately without touching dst.
void mate_cuda_polygraph_tile_guard_copy(
    torch::Tensor src,
    torch::Tensor dst,
    torch::Tensor plan_buf);

// Compute DA-MoE SWITCH bucket index (0=sparse, 1=medium, 2=dense) on GPU
// from active_experts int32 tensor and total_experts count.
void mate_cuda_damoe_select_switch_bucket(
    torch::Tensor active_experts,
    int64_t total_experts,
    torch::Tensor out_bucket);

// Group-32/64/128 32-element half-split INT4 linear + fused Top-16 / Argmax epilogue.
// 100% CUDA-Graph-capture safe when pre-allocated workspace tensors are supplied.
void mate_cuda_int4_gemm(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qscale,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    double softcap,
    int64_t epilogue_mode,
    int64_t valid_vocab_size,
    int64_t top_k,
    torch::Tensor x_q8_u32,
    torch::Tensor x_scale,
    torch::Tensor x_sum8,
    c10::optional<torch::Tensor> cta_vals_opt,
    c10::optional<torch::Tensor> cta_idx_opt,
    c10::optional<torch::Tensor> out_y_opt,
    c10::optional<torch::Tensor> out_vals_opt,
    c10::optional<torch::Tensor> out_idx_opt,
    c10::optional<torch::Tensor> d2t_opt = c10::nullopt);

// Fused DFlash2 grouped dynamic causal conv (+ optional residual add) in FP32 registers.
void mate_cuda_dflash2_grouped_dynamic_conv(
    torch::Tensor hidden,
    torch::Tensor dyn,
    torch::Tensor base_kernel,
    int64_t group_size,
    int64_t tap_idx,
    c10::optional<torch::Tensor> residual_opt,
    torch::Tensor out);

// Single-CTA (<<<1, 128>>>) zero-sync DFlash2 candidate path selector.
void mate_cuda_dflash2_candidate_selector(
    torch::Tensor h_proj,
    torch::Tensor unary_logits,
    torch::Tensor candidates,
    torch::Tensor pred_codebook,
    torch::Tensor succ_codebook,
    torch::Tensor anchor_id_buf,
    double temperature,
    c10::optional<torch::Tensor> u_rand_opt,
    int64_t seed,
    c10::optional<torch::Tensor> step_counter_opt,
    torch::Tensor out_tokens,
    torch::Tensor out_probs,
    torch::Tensor out_sub_probs);

// Static CUDA-Graph half-split RoPE + valid-context/block KV cache writer for HFDFlashDrafter.
void mate_cuda_dflash_rope_kv_append(
    torch::Tensor q,
    torch::Tensor k_cat,
    torch::Tensor v_cat,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor state_i32,
    int64_t max_ctx);

// Split-KV (NUM_SPLITS=16) static CUDA-Graph non-causal GQA attention for HFDFlashDrafter.
void mate_cuda_dflash_gqa_attn(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor state_i32,
    double scale,
    int64_t sliding_window,
    torch::Tensor partial_out,
    torch::Tensor partial_m,
    torch::Tensor partial_l,
    torch::Tensor out);

// Single-CTA (<<<1, 128>>>) best-first DFlash2 lattice verify tree builder.
void mate_cuda_dflash2_selector_tree(
    torch::Tensor h_proj,
    torch::Tensor unary_logits,
    torch::Tensor candidates,
    torch::Tensor pred_codebook,
    torch::Tensor succ_codebook,
    torch::Tensor anchor_id_buf,
    double tree_temperature,
    int64_t max_nodes,
    torch::Tensor out_tokens,
    torch::Tensor out_parent_idx,
    torch::Tensor out_pos_offsets,
    torch::Tensor out_mask_bits);

// Two-level exact BF16/FP16 candidate rescore over INT4 top-k + draft tree IDs.
void mate_cuda_two_level_bf16_rescore(
    torch::Tensor hidden,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor cand_ids,
    c10::optional<torch::Tensor> extra_ids_opt,
    int64_t valid_vocab_size,
    double softcap,
    torch::Tensor scratch_scores,
    torch::Tensor scratch_ids,
    torch::Tensor out_argmax);

// Batched all-layers alias-safe R4KV slot compaction in a single CUDA launch.
void mate_cuda_r4kv_compact_batched(
    torch::Tensor kp_ptrs,
    torch::Tensor vp_ptrs,
    torch::Tensor ks_ptrs,
    torch::Tensor vs_ptrs,
    torch::Tensor path_idx,
    int64_t start_pos,
    int64_t max_seq_len,
    int64_t n_kv_heads,
    int64_t kp_stride_elem,
    int64_t ks_stride_elem,
    int64_t kp_elem_bytes,
    int64_t ks_elem_bytes,
    int64_t vp_stride_elem = -1,
    c10::optional<torch::Tensor> n_keep_dev = c10::nullopt);

// Single-launch zero-allocation gather + concat of target layer taps into out_ctx_buf.
// Reads src = tap_ptrs_i64[t][0, path_idx_i32[k], :] and writes
// out_ctx_buf[0, k, t * hidden_dim : (t + 1) * hidden_dim].
// Supports bfloat16, float16, and float32.
void mate_cuda_gather_layer_taps(
    torch::Tensor tap_ptrs_i64,
    torch::Tensor path_idx_i32,
    int64_t n_keep,
    int64_t n_taps,
    int64_t hidden_dim,
    torch::Tensor out_ctx_buf,
    c10::optional<torch::Tensor> n_keep_dev = c10::nullopt);

// Exact full-K INT4 candidate rescore + sorted Top-K (top_k <= 16) over C <= 256 candidates.
// CUDA-Graph safe with pre-allocated scratch_scores [M, >= C] and scratch_ids [M, >= C].
void mate_cuda_int4_rescore_topk(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qscale,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor cand_ids,
    int64_t valid_vocab_size,
    double softcap,
    int64_t top_k,
    torch::Tensor scratch_scores,
    torch::Tensor scratch_ids,
    torch::Tensor out_vals,
    torch::Tensor out_idx);

// Single-kernel CUDA-Graph-safe RMSNorm for BF16/FP16/FP32 with optional weight_offset.
void mate_cuda_rmsnorm(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    double weight_offset,
    torch::Tensor out);

// Single-warp (<<<1, 32>>>) zero-host-sync GPU speculative verify tree acceptance walk.
// Outputs:
//   out_acc_path_i32 [>= m_tok]: accepted node indices [0, c1, c2, ...], -1 padded.
//   out_emitted_i64  [>= m_tok]: emitted tokens including bonus/correction token, -1 padded.
//   out_meta_i64     [>= 3]:     [n_keep, n_acc (n_keep - 1), next_root_tok].
//   out_packed_i64   [>= 3 + 2 * m_tok] (optional): packed [meta, emitted, acc_path].
//   out_n_keep_i32   [>= 1] (optional): scalar int32 n_keep for GPU-side consumers.
void mate_cuda_tree_accept(
    torch::Tensor tree_tokens,
    torch::Tensor tree_parent,
    torch::Tensor verify_argmax,
    int64_t m_tok,
    torch::Tensor out_acc_path_i32,
    torch::Tensor out_emitted_i64,
    torch::Tensor out_meta_i64,
    c10::optional<torch::Tensor> out_packed_i64 = c10::nullopt,
    c10::optional<torch::Tensor> out_n_keep_i32 = c10::nullopt);

void register_spec_gpu_ops(pybind11::module_& m);

}  // namespace mate_spec_gpu
