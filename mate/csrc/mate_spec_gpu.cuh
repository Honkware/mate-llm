#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mate_spec_gpu {

// Zero-host-sync GPU greedy speculative verification for B>=1 and draft width K>=1.
// Inputs:
//   target_logits: [B, K+1, V] float32/bfloat16/float16 CUDA tensor
//   draft_ids:     [B, K] int32 or int64 CUDA tensor
//   seq_lens:      [B] int32 CUDA tensor (updated in-place: seq_lens[b] += 1 + n_accepted[b])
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
    torch::Tensor out_next_token);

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

void register_spec_gpu_ops(pybind11::module_& m);

}  // namespace mate_spec_gpu
