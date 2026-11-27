#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

#include <cstdint>
#include <vector>

namespace mate_sparse_kv {

enum CSA2Mode : int64_t {
    CSA2_FULL = 0,
    CSA2_REINDEX = 1,
    CSA2_REUSE = 2,
};

// QSA HyTopK 4Q/1K block indexer with forced sink/local blocks and zero host sync.
// q_idx: [B, M_q, H_idx_q, D_idx] or [B, H_idx_q, D_idx]
// k_blk_summary: [B, N_blk_cap, H_idx_k, D_idx] or [N_blk_cap, H_idx_k, D_idx]
// Returns [selected_blocks (int32 [B, M_q, top_k_blocks]), selected_scores (fp32 [B, M_q, top_k_blocks])].
std::vector<torch::Tensor> mate_cuda_qsa_hytopk_select(
    torch::Tensor q_idx,
    torch::Tensor k_blk_summary,
    torch::Tensor seq_len_tensor,
    int64_t page_size = 4,
    int64_t top_k_blocks = 512,
    int64_t n_sink_blocks = 4,
    int64_t n_local_blocks = 32,
    c10::optional<torch::Tensor> idx_weights_opt = c10::nullopt,
    double idx_scale = -1.0,
    bool relu_scores = true,
    c10::optional<torch::Tensor> scores_buf_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_indices_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_scores_opt = c10::nullopt);

// Block-sparse R4KV (4b/2b) decode & verify attention over selected K_blk pages.
// q_in: [B, H_q, M_q, D] or [B, H_q, D], M_q in {1..16}.
// k_pool_packed/v_pool_packed: [num_blocks, H_kv, page_size, bpt] uint8
// k_pool_scales/v_pool_scales: [num_blocks, H_kv, page_size, n_groups] float16
// selected_blocks: [B, M_q, K_blk] int32 (logical block IDs if block_table_opt given, else physical)
std::vector<torch::Tensor> mate_cuda_r4kv_sparse_block_decode_ex(
    torch::Tensor q_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor selected_blocks,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    int64_t page_size = 4,
    bool q_is_rotated = false,
    c10::optional<torch::Tensor> block_table_opt = c10::nullopt,
    c10::optional<torch::Tensor> logical_blocks_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

torch::Tensor mate_cuda_r4kv_sparse_block_decode(
    torch::Tensor q_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor selected_blocks,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    int64_t page_size = 4,
    bool q_is_rotated = false,
    c10::optional<torch::Tensor> block_table_opt = c10::nullopt,
    c10::optional<torch::Tensor> logical_blocks_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

// Hy4-Flash pooled latent MLA block indexer.
// q_idx: [B, M_q, H_idx, D_pool] or [B, M_q, D_pool]
// k_pool_summary: [B, N_blk_cap, D_pool] or [N_blk_cap, D_pool]
// Returns [selected_blocks (int32 [B, M_q, top_k_blocks]), selected_scores (fp32 [B, M_q, top_k_blocks])].
std::vector<torch::Tensor> mate_cuda_mla_indexpool_select(
    torch::Tensor q_idx,
    torch::Tensor k_pool_summary,
    torch::Tensor seq_len_tensor,
    int64_t page_size = 4,
    int64_t top_k_blocks = 512,
    int64_t n_sink_blocks = 4,
    int64_t n_local_blocks = 32,
    c10::optional<torch::Tensor> q_pe_idx_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_pe_summary_opt = c10::nullopt,
    c10::optional<torch::Tensor> idx_weights_opt = c10::nullopt,
    double idx_scale = -1.0,
    bool relu_scores = true,
    c10::optional<torch::Tensor> scores_buf_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_indices_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_scores_opt = c10::nullopt);

// Hy4-Flash gated absorbed MLA sparse decode over selected blocks of uncompressed latent pool.
// q_nope: [B, H_q, M_q, D_c], q_pe: [B, H_q, M_q, D_rope]
// c_kv_pool: [num_blocks, page_size, D_c], k_pe_pool: [num_blocks, page_size, D_rope]
torch::Tensor mate_cuda_mla_sparse_decode(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor c_kv_pool,
    torch::Tensor k_pe_pool,
    torch::Tensor selected_blocks,
    torch::Tensor seq_len_tensor,
    double attn_scale,
    int64_t page_size = 4,
    c10::optional<torch::Tensor> block_table_opt = c10::nullopt,
    c10::optional<torch::Tensor> logical_blocks_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

// DeepSeek-V4.1 FP4 (E2M1) MLA latent KV packer (512-dim c_kv in 4b + fp16 scales + 64-dim k_pe).
// c_kv_in: [N_tok, D_c], k_pe_in: [N_tok, D_rope]
// c_pool_packed: [num_blocks, page_size, D_c / 2] uint8
// c_pool_scales: [num_blocks, page_size, D_c / group_size] float16
// k_pe_pool: [num_blocks, page_size, D_rope] float16/bfloat16
// slot_mapping: [N_tok] int32/int64 physical token slots (phys_blk * page_size + off)
void mate_cuda_mla_fp4_pack(
    torch::Tensor c_kv_in,
    torch::Tensor k_pe_in,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor slot_mapping,
    int64_t page_size = 4,
    int64_t group_size = 16);

// DeepSeek-V4.1 CSA2 (0=FULL, 1=REINDEX, 2=REUSE) + FP4 (E2M1) absorbed MLA decode.
// csa2_mode == 0 (FULL): dense causal attention over [0, seq_len).
// csa2_mode == 1 (REINDEX): scores k_pool_summary via IndexPool, writes cached_block_indices, attends selected.
// csa2_mode == 2 (REUSE): skips indexer, attends cached_block_indices directly.
torch::Tensor mate_cuda_mla_fp4_decode(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor seq_len_tensor,
    double attn_scale,
    int64_t csa2_mode = 0,
    int64_t page_size = 4,
    int64_t group_size = 16,
    int64_t top_k_blocks = 512,
    int64_t n_sink_blocks = 4,
    int64_t n_local_blocks = 32,
    c10::optional<torch::Tensor> block_table_opt = c10::nullopt,
    c10::optional<torch::Tensor> logical_blocks_opt = c10::nullopt,
    c10::optional<torch::Tensor> cached_block_indices_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_idx_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_pool_summary_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_pe_idx_opt = c10::nullopt,
    c10::optional<torch::Tensor> k_pe_summary_opt = c10::nullopt,
    c10::optional<torch::Tensor> idx_weights_opt = c10::nullopt,
    double idx_scale = -1.0,
    bool relu_scores = true,
    c10::optional<torch::Tensor> scores_buf_opt = c10::nullopt,
    c10::optional<torch::Tensor> q_pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> attn_gate_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt);

void register_sparse_kv_ops(pybind11::module_& m);

}  // namespace mate_sparse_kv
