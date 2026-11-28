#pragma once

#include <torch/extension.h>

#include <cstdint>

namespace mate_nvfp4_moe {

// Native CUDA-Graph-safe grouped top-k NVFP4 MoE FFN (zero host sync).
// Supports:
//   - M == 1 fused gate_up + activation + 2-row warp-parallel down+PSR fast path (pair bar.sync + PDL)
//   - 2 <= M <= 8 FP32-mid zero-idle-lane grouped path (exact M=1 parity for spec verify)
//   - M >= 9 persistent active-tile double-buffered cp.async Swap-AB m16n8k16 BF16 TC grouped path
// E2M1 nibble order: low nibble = even column, high nibble = odd column.
// Scale layout: 1 FP8 E4M3FN byte per 16 elements along K, times per-expert FP32 outer_scale.
torch::Tensor mate_cuda_grouped_moe_nvfp4(
    torch::Tensor x,                  // [M, H] float32 / float16 / bfloat16
    torch::Tensor topk_ids,           // [M, K] int32 or int64
    torch::Tensor topk_weights,       // [M, K] float32
    torch::Tensor w13_packed,         // [E, 2*F, H/2] uint8 (first F = gate, next F = up)
    torch::Tensor w13_scale,          // [E, 2*F, H/16] uint8 or float8_e4m3fn
    torch::Tensor w13_outer_scale,    // [E] float32
    torch::Tensor w2_packed,          // [E, H, F/2] uint8
    torch::Tensor w2_scale,           // [E, H, F/16] uint8 or float8_e4m3fn
    torch::Tensor w2_outer_scale,     // [E] float32
    int64_t act_kind = 0,             // 0=silu, 1=gelu_tanh, 2=situ_clamp, 3=situ_tanh
    double gate_cap = 0.0,
    double up_cap = 0.0,
    int64_t out_dtype_code = 2,       // 0=f32, 1=f16, 2=bf16
    bool deterministic_psr = true);

// Native CUDA-Graph-safe grouped top-k MXFP8 MoE FFN (zero host sync).
// Supports both 2D [32, 32] block scales [E, ceil(R/32), ceil(K/32)] and
// 1D [1, 32] block scales [E, R, ceil(K/32)] in UE8M0 uint8 format.
torch::Tensor mate_cuda_grouped_moe_mxfp8(
    torch::Tensor x,                  // [M, H] float32 / float16 / bfloat16
    torch::Tensor topk_ids,           // [M, K] int32 or int64
    torch::Tensor topk_weights,       // [M, K] float32
    torch::Tensor w13_fp8,            // [E, 2*F, H] float8_e4m3fn or uint8
    torch::Tensor w13_scale,          // [E, ceil(2*F/32), ceil(H/32)] or [E, 2*F, ceil(H/32)] uint8
    torch::Tensor w2_fp8,             // [E, H, F] float8_e4m3fn or uint8
    torch::Tensor w2_scale,           // [E, ceil(H/32), ceil(F/32)] or [E, H, ceil(F/32)] uint8
    int64_t act_kind = 0,             // 0=silu, 1=gelu_tanh, 2=situ_clamp, 3=situ_tanh
    double gate_cap = 0.0,
    double up_cap = 0.0,
    int64_t out_dtype_code = 2,       // 0=f32, 1=f16, 2=bf16
    bool deterministic_psr = true);

void register_nvfp4_moe_ops(pybind11::module_& m);

}  // namespace mate_nvfp4_moe
