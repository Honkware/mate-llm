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

void register_spec_gpu_ops(pybind11::module_& m);

}  // namespace mate_spec_gpu
