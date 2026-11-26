#pragma once

#include <torch/extension.h>

#include <cstdint>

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
    int64_t act_kind = 0,            // 0=silu, 1=gelu_tanh
    int64_t out_dtype_code = 2,      // 0=f32, 1=f16, 2=bf16
    bool deterministic_psr = true);

void register_moe_ops(pybind11::module_& m);

}  // namespace mate_moe
