#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <tuple>

namespace mate_moe {

// CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN (zero host sync).
// Executes hot experts mapped via device-side slot_table[expert_id] >= 0 and
// skips cold experts (slot < 0) without any host-device synchronization.
// When deterministic_psr is true, accumulates expert outputs per token in
// strictly ascending logical expert_id order.
torch::Tensor mate_cuda_grouped_moe_trellis_ffn(
    torch::Tensor x_rot_i8,          // [M, padded_in] int8
    torch::Tensor x_scales,          // [M, n_groups] float32 or float16
    torch::Tensor topk_ids,          // [M, top_k] int32 (-1 => skip/cold)
    torch::Tensor topk_weights,      // [M, top_k] float32
    torch::Tensor slot_table,        // [num_experts] int32 (expert_id -> slot, or -1)
    torch::Tensor gate_up_packed,    // [n_hot_slots, ...] uint32 or int32
    torch::Tensor gate_up_scales,    // [n_hot_slots, ...] float32 or float16
    torch::Tensor down_packed,       // [n_hot_slots, ...] uint32 or int32
    torch::Tensor down_scales,       // [n_hot_slots, ...] float32 or float16
    torch::Tensor down_signs_in,     // [n_hot_slots, padded_ff] or [1, padded_ff] int8
    torch::Tensor lut_f32,           // [64] float32 (lut_f32[0] > 0 => IH4)
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t act_kind = 0,            // 0=silu, 1=gelu_tanh, 2=situ_clamp, 3=situ_tanh
    int64_t out_dtype_code = 2,      // 0=f32, 1=f16, 2=bf16
    bool deterministic_psr = true);

// Expert-centric grouped T2TC/DP4A MoE FFN with optional per-slot mixed-bit
// {2, 3, 4}b dispatch, SiLU/GeLU/SiTU activations, static CUDA-Graph workspace,
// and deterministic PSR reduction.
torch::Tensor mate_cuda_grouped_moe_trellis_i8(
    torch::Tensor x_rot_i8,                        // [M, padded_in] int8
    torch::Tensor x_scales,                        // [M, n_groups] float32 or float16
    torch::Tensor topk_ids,                        // [M, top_k] int32 (-1 => skip/cold)
    torch::Tensor topk_weights,                    // [M, top_k] float32
    torch::Tensor slot_table,                      // [num_experts] int32 (slot | (bits_code << 29), or -1)
    torch::Tensor gate_up_packed,                  // [n_hot_slots, ...] uint32 or int32
    torch::Tensor gate_up_scales,                  // [n_hot_slots, ...] float32 or float16
    torch::Tensor down_packed,                     // [n_hot_slots, ...] uint32 or int32
    torch::Tensor down_scales,                     // [n_hot_slots, ...] float32 or float16
    torch::Tensor down_signs_in,                   // [n_hot_slots, padded_ff] or [1, padded_ff] int8
    torch::Tensor lut_f32,                         // [64] float32 (lut_f32[0] > 0 => IH4)
    c10::optional<torch::Tensor> slot_bits_opt = c10::nullopt, // [n_hot_slots] int8/int32 in {2,3,4}
    int64_t hidden_size = 0,
    int64_t inter_size = 0,
    int64_t subspace_dim = 128,
    int64_t bits = 2,
    int64_t trellis_depth = 8,
    int64_t a0 = 1,
    int64_t a1 = 1,
    int64_t act_kind = 0,                          // 0=silu, 1=gelu_tanh, 2=situ_clamp, 3=situ_tanh
    double gate_cap = 4.0,
    double up_cap = 25.0,
    int64_t out_dtype_code = 2,                    // 0=f32, 1=f16, 2=bf16
    bool deterministic_psr = true,
    bool mixed_slot_table = false);

// Device-side top-k MoE router supporting softmax top-k (routing_mode=0) and
// sigmoid + router_bias + route_scale (routing_mode=1).
std::tuple<torch::Tensor, torch::Tensor> mate_cuda_moe_route_topk(
    torch::Tensor router_logits,                   // [M, num_experts] f32/f16/bf16
    int64_t top_k,
    int64_t routing_mode = 0,                      // 0=softmax_topk, 1=sigmoid_bias_topk
    c10::optional<torch::Tensor> router_bias_opt = c10::nullopt, // [num_experts]
    double route_scale = 1.0,
    bool renorm = true);

// Device-side counting sort grouping active (m, k) jobs by physical slot_id.
// Returns (sorted_job_ids, slot_offsets, active_slots, num_active_slots).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_moe_group_sort(
    torch::Tensor topk_ids,                        // [M, top_k] int32
    torch::Tensor slot_table,                      // [num_experts] int32
    int64_t n_hot_slots);

// Preallocates the per-stream CUDA-Graph-safe MoE scratch workspace.
void mate_cuda_moe_prealloc_workspace(
    int64_t max_jobs,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t max_slots,
    int64_t device_index = -1);

void register_moe_ops(pybind11::module_& m);

}  // namespace mate_moe
