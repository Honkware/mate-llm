// CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN kernels.
// Separate translation unit for parallel ninja builds.
//
// Pipeline (100% device-side, zero host-device syncs):
//   1. grouped_moe_trellis_proj_kernel (gate_up): reads topk_ids[m, k] and
//      slot_table[eid] on device; exits immediately when slot < 0 (cold expert).
//   2. grouped_moe_act_fwht_i8_kernel: fused SiLU (act_kind=0) or GeLU_tanh
//      (act_kind=1) + down_signs_in + warp FWHT (64/128) + per-group INT8 quant.
//   3. grouped_moe_trellis_proj_kernel (down): computes per-(m, k) FP32 output.
//   4. grouped_moe_psr_reduce_kernel: weighted reduction per (m, h). When
//      deterministic_psr is true (PSR), accumulates in strictly ascending
//      logical expert_id order with zero atomicAdd and zero local stack arrays.

#include "mate_moe_gemv.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace mate_moe {

static constexpr int MOE_WARPS_PER_BLOCK = 4;
static constexpr int MOE_BLOCK_THREADS = 128;

static inline c10::ScalarType moe_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

__device__ __forceinline__ void moe_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ float moe_load_scale(
    const void* __restrict__ ptr, int64_t idx, bool is_fp16) {
    if (is_fp16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
        uint16_t h;
        asm("ld.global.nc.u16 %0, [%1];\n"
            : "=h"(h)
            : "l"(reinterpret_cast<const uint16_t*>(ptr) + idx));
        return __half2float(*reinterpret_cast<const __half*>(&h));
#else
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
#endif
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    float out;
    asm("ld.global.nc.f32 %0, [%1];\n"
        : "=f"(out)
        : "l"(reinterpret_cast<const float*>(ptr) + idx));
    return out;
#else
    return reinterpret_cast<const float*>(ptr)[idx];
#endif
}

__device__ __forceinline__ uint32_t moe_ldg_weight_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint32_t out;
    asm("ld.global.nc.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t moe_funnelshift_r(
    uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    shift &= 31u;
    return (shift == 0u) ? lo : ((lo >> shift) | (hi << (32u - shift)));
#endif
}

__device__ __forceinline__ float moe_decode_ih4_dp4a(uint32_t q, uint32_t mult) {
    const uint32_t h = q * mult;
    uint32_t fbits;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    asm("dp4a.u32.u32 %0, %1, %2, %3;"
        : "=r"(fbits)
        : "r"(h), "r"(0x01010101u), "r"(0x4B000000u));
#else
    fbits = 0x4B000000u + ((h & 0xFFu) + ((h >> 8) & 0xFFu) +
                           ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu));
#endif
    return __uint_as_float(fbits) - 8389118.0f;
}

__device__ __forceinline__ float moe_decode_cptc_lut64(
    uint32_t q, uint32_t a0, uint32_t a1, const float* __restrict__ lut64) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;
    const uint32_t is_neg = static_cast<uint32_t>(idx >= 64u);
    const uint32_t lut_i = is_neg ? (126u - idx) : idx;
    const uint32_t bits_v = __float_as_uint(lut64[lut_i]) ^ (is_neg << 31);
    return __uint_as_float(bits_v);
}

__device__ __forceinline__ float moe_silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float moe_gelu_tanh_mul_f32(float g, float u) {
    const float x = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return (0.5f * g * (1.0f + tanhf(x))) * u;
}

__device__ __forceinline__ void moe_fwht_64(float& v0, float& v1, int lane) {
    const float a = v0 + v1;
    const float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        const bool hi = (lane & delta) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
    }
    constexpr float INV_SQRT_64 = 0.125f;
    v0 *= INV_SQRT_64;
    v1 *= INV_SQRT_64;
}

__device__ __forceinline__ void moe_fwht_128(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, delta);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, delta);
        const bool hi = (lane & delta) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ int8_t moe_quant_i8(float v, float inv_scale) {
    int q = static_cast<int>(rintf(v * inv_scale));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

// LUT storage specializations:
//   LUT_MODE == 0: L <= 10 -> 4 KB FP32 state_lut[1024] in SMEM (handles both IH4 and LUT64)
//   LUT_MODE == 1: L > 10  -> 256 B lut64[64] in SMEM (handles both IH4 and LUT64 on device)
template <int LUT_MODE>
struct MoeLutStorage;

template <>
struct MoeLutStorage<0> {
    float state_f32[1024];
};

template <>
struct MoeLutStorage<1> {
    float lut64[64];
};

template <int LUT_MODE>
__device__ __forceinline__ float moe_lookup_weight(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    const MoeLutStorage<LUT_MODE>& lut_smem) {
    if constexpr (LUT_MODE == 0) {
        (void)a0;
        (void)a1;
        (void)ih4_mult;
        (void)is_ih4;
        return lut_smem.state_f32[q];
    } else {
        if (is_ih4) {
            return moe_decode_ih4_dp4a(q, ih4_mult);
        }
        return moe_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
    }
}

__device__ __forceinline__ float moe_unpack_i8_lane(uint32_t packed4, int byte_idx) {
    const int32_t s = static_cast<int32_t>(static_cast<int8_t>((packed4 >> (byte_idx * 8)) & 0xFFu));
    return static_cast<float>(s);
}

// Stage 1 & Stage 3: Grouped top-k CPTC-TQIR INT8-input projection kernel.
// When IS_GATE_UP is true: reads x_rot_i8[m, :] (shared across top_k slots for token m).
// When IS_GATE_UP is false: reads mid_i8[job_idx, :] (unique per (m, k) job).
// Writes FP32 [total_jobs, out_features] for active hot jobs; skips slot < 0 cleanly.
template <int SUBSPACE_DIM, int BITS, int LUT_MODE, bool IS_GATE_UP>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_trellis_proj_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ w_scales,
    const float* __restrict__ lut_f32,
    float* __restrict__ out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;          // 2 for 128, 4 for 64
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;        // 16 for 128, 8 for 64
    constexpr int WORDS_PER_TILE = 8 * BITS;               // 16 (2b), 24 (3b), 32 (4b)
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr bool NEED_WIN_HI = (BITS == 4) || (BITS == 3 && LUT_MODE != 0);

    __shared__ MoeLutStorage<LUT_MODE> lut_smem;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);

    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += MOE_BLOCK_THREADS) {
            lut_smem.state_f32[q] = is_ih4
                ? (moe_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : moe_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
        }
        __syncthreads();
    } else {
        if (!is_ih4 && tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
        __syncthreads();
    }

    const float scale_mul = (LUT_MODE == 1 && is_ih4) ? lut0_val : 1.0f;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int p_init = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + warp_id;
    const int p_stride = static_cast<int>(gridDim.x) * MOE_WARPS_PER_BLOCK;

    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const int w2_idx = (w1_idx + 1 < WORDS_PER_TILE) ? (w1_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);

    const int rr_lane = lane / LANES_PER_ROW;
    const int col_in_group = (lane & (LANES_PER_ROW - 1)) * 8;

    for (int job_idx = static_cast<int>(blockIdx.y);
         job_idx < total_jobs;
         job_idx += static_cast<int>(gridDim.y)) {
        const int eid = static_cast<int>(topk_ids[job_idx]);
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        const int slot = static_cast<int>(slot_table[eid]);
        if (slot < 0 || slot >= n_hot_slots) {
            continue;
        }

        const int x_row_idx = IS_GATE_UP ? (job_idx / top_k) : job_idx;
        const int8_t* __restrict__ x_row =
            x_i8 + static_cast<int64_t>(x_row_idx) * padded_in;
        const int64_t x_sc_base = static_cast<int64_t>(x_row_idx) * n_groups;

        const uint32_t* __restrict__ slot_packed =
            w_packed + static_cast<int64_t>(slot) * packed_slot_stride;
        const int64_t slot_sc_base = static_cast<int64_t>(slot) * scale_slot_stride;

        for (int p = p_init; p < n_row_blocks; p += p_stride) {
            const int64_t p_tile_base = static_cast<int64_t>(p) * n_groups;
            float acc = 0.0f;

            for (int g = 0; g < n_groups; ++g) {
                const uint32_t* __restrict__ tile_ptr =
                    slot_packed + (p_tile_base + g) * WORDS_PER_TILE;

                const uint32_t tw =
                    (lane < WORDS_PER_TILE) ? moe_ldg_weight_u32(tile_ptr + lane) : 0u;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, tw, w0_idx);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, tw, w1_idx);
                uint32_t w2 = 0u;
                if constexpr (NEED_WIN_HI) {
                    w2 = __shfl_sync(0xFFFFFFFFu, tw, w2_idx);
                }

                const float w_sc = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g, w_sc_f16);
                const float x_sc = moe_load_scale(x_scales, x_sc_base + g, x_sc_f16);
                const float eff_scale = (w_sc * scale_mul) * x_sc;

                const int x_col = g * SUBSPACE_DIM + col_in_group;
                const uint32_t xi0 = *reinterpret_cast<const uint32_t*>(x_row + x_col);
                const uint32_t xi1 = *reinterpret_cast<const uint32_t*>(x_row + x_col + 4);

                const uint32_t win_lo = moe_funnelshift_r(w0, w1, b_off);
                uint32_t win2 = 0u;
                if constexpr (NEED_WIN_HI) {
                    const uint32_t win_hi = moe_funnelshift_r(w1, w2, b_off);
                    win2 = moe_funnelshift_r(win_lo, win_hi, 4u * BITS);
                }

                float dot_a = 0.0f;
                float dot_b = 0.0f;

                // Lower 4 weights (always in win_lo).
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qi = (win_lo >> (i * BITS)) & u_mask;
                    const float wv = moe_lookup_weight<LUT_MODE>(
                        qi, a0, a1, ih4_mult, is_ih4, lut_smem);
                    const float xv = moe_unpack_i8_lane(xi0, i);
                    if ((i & 1) == 0) {
                        dot_a = fmaf(xv, wv, dot_a);
                    } else {
                        dot_b = fmaf(xv, wv, dot_b);
                    }
                }

                // Upper 4 weights (in win_lo when !NEED_WIN_HI, else win2).
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qi = NEED_WIN_HI
                        ? ((win2 >> (i * BITS)) & u_mask)
                        : ((win_lo >> ((i + 4) * BITS)) & u_mask);
                    const float wv = moe_lookup_weight<LUT_MODE>(
                        qi, a0, a1, ih4_mult, is_ih4, lut_smem);
                    const float xv = moe_unpack_i8_lane(xi1, i);
                    if ((i & 1) == 0) {
                        dot_a = fmaf(xv, wv, dot_a);
                    } else {
                        dot_b = fmaf(xv, wv, dot_b);
                    }
                }

                acc = fmaf(dot_a + dot_b, eff_scale, acc);
            }

            // Warp sub-group reduction across LANES_PER_ROW lanes (16 for 128, 8 for 64).
            #pragma unroll
            for (int off = LANES_PER_ROW >> 1; off >= 1; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }

            if ((lane & (LANES_PER_ROW - 1)) == 0) {
                const int out_row = p * TILE_ROWS + rr_lane;
                if (out_row < out_features) {
                    out_f32[static_cast<int64_t>(job_idx) * out_features + out_row] = acc;
                }
            }
        }
    }
}

// Stage 2: Fused activation (SiLU or GeLU_tanh) + down_signs_in + FWHT + INT8 quant.
template <int SUBSPACE_DIM, bool USE_GELU>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_act_fwht_i8_kernel(
    const float* __restrict__ mid_gu,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const int8_t* __restrict__ down_signs_in,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_sc,
    int total_jobs,
    int num_experts,
    int n_hot_slots,
    int inter_size,
    int padded_ff,
    int n_groups_ff,
    bool signs_per_slot) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int g_init = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + warp_id;
    const int g_stride = static_cast<int>(gridDim.x) * MOE_WARPS_PER_BLOCK;

    for (int job_idx = static_cast<int>(blockIdx.y);
         job_idx < total_jobs;
         job_idx += static_cast<int>(gridDim.y)) {
        const int eid = static_cast<int>(topk_ids[job_idx]);
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        const int slot = static_cast<int>(slot_table[eid]);
        if (slot < 0 || slot >= n_hot_slots) {
            continue;
        }

        const float* __restrict__ row_gate =
            mid_gu + static_cast<int64_t>(job_idx) * (2 * inter_size);
        const float* __restrict__ row_up = row_gate + inter_size;
        const int8_t* __restrict__ signs =
            down_signs_in + (signs_per_slot ? (static_cast<int64_t>(slot) * padded_ff) : 0);

        for (int g = g_init; g < n_groups_ff; g += g_stride) {
            const int group_col = g * SUBSPACE_DIM;
            const int64_t out_off = static_cast<int64_t>(job_idx) * padded_ff + group_col;
            const int64_t sc_off = static_cast<int64_t>(job_idx) * n_groups_ff + g;

            if constexpr (SUBSPACE_DIM == 64) {
                const int c0 = group_col + lane * 2;
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (c0 < inter_size) {
                    const float gv = row_gate[c0];
                    const float uv = row_up[c0];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v0 = av * static_cast<float>(signs[c0]);
                }
                if (c0 + 1 < inter_size) {
                    const float gv = row_gate[c0 + 1];
                    const float uv = row_up[c0 + 1];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v1 = av * static_cast<float>(signs[c0 + 1]);
                }
                moe_fwht_64(v0, v1, lane);

                float amax = fmaxf(fabsf(v0), fabsf(v1));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mid_sc[sc_off] = sc;
                }
                mid_i8[out_off + lane * 2 + 0] = moe_quant_i8(v0, inv);
                mid_i8[out_off + lane * 2 + 1] = moe_quant_i8(v1, inv);
            } else {
                const int c0 = group_col + lane * 4;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (c0 + 0 < inter_size) {
                    const float gv = row_gate[c0 + 0], uv = row_up[c0 + 0];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v0 = av * static_cast<float>(signs[c0 + 0]);
                }
                if (c0 + 1 < inter_size) {
                    const float gv = row_gate[c0 + 1], uv = row_up[c0 + 1];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v1 = av * static_cast<float>(signs[c0 + 1]);
                }
                if (c0 + 2 < inter_size) {
                    const float gv = row_gate[c0 + 2], uv = row_up[c0 + 2];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v2 = av * static_cast<float>(signs[c0 + 2]);
                }
                if (c0 + 3 < inter_size) {
                    const float gv = row_gate[c0 + 3], uv = row_up[c0 + 3];
                    const float av = USE_GELU ? moe_gelu_tanh_mul_f32(gv, uv) : moe_silu_mul_f32(gv, uv);
                    v3 = av * static_cast<float>(signs[c0 + 3]);
                }
                moe_fwht_128(v0, v1, v2, v3, lane);

                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mid_sc[sc_off] = sc;
                }
                mid_i8[out_off + lane * 4 + 0] = moe_quant_i8(v0, inv);
                mid_i8[out_off + lane * 4 + 1] = moe_quant_i8(v1, inv);
                mid_i8[out_off + lane * 4 + 2] = moe_quant_i8(v2, inv);
                mid_i8[out_off + lane * 4 + 3] = moe_quant_i8(v3, inv);
            }
        }
    }
}

// Stage 4: Deterministic PSR (ascending logical expert_id) or fast slot-order
// weighted reduction into final output buffer (zero atomicAdd, zero local arrays).
template <bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_psr_reduce_kernel(
    const float* __restrict__ job_out,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ slot_table,
    void* __restrict__ y_out,
    int batch_m,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int hidden_size,
    int out_dtype_code) {
    const int h = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (h >= hidden_size) {
        return;
    }

    for (int m = static_cast<int>(blockIdx.y);
         m < batch_m;
         m += static_cast<int>(gridDim.y)) {
        const int64_t row_base = static_cast<int64_t>(m) * top_k;
        float acc = 0.0f;

        if constexpr (DETERMINISTIC_PSR) {
            int prev_eid = -1;
            int prev_k = -1;
            for (int step = 0; step < top_k; ++step) {
                int best_eid = INT_MAX;
                int best_k = -1;
                for (int k = 0; k < top_k; ++k) {
                    const int eid = static_cast<int>(topk_ids[row_base + k]);
                    if (eid < 0 || eid >= num_experts) {
                        continue;
                    }
                    const int slot = static_cast<int>(slot_table[eid]);
                    if (slot < 0 || slot >= n_hot_slots) {
                        continue;
                    }
                    const bool after_prev =
                        (eid > prev_eid) || (eid == prev_eid && k > prev_k);
                    if (!after_prev) {
                        continue;
                    }
                    if (eid < best_eid || (eid == best_eid && k < best_k)) {
                        best_eid = eid;
                        best_k = k;
                    }
                }
                if (best_k < 0) {
                    break;
                }
                const float w = topk_weights[row_base + best_k];
                const float v = job_out[(row_base + best_k) * hidden_size + h];
                acc += w * v;
                prev_eid = best_eid;
                prev_k = best_k;
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                const int eid = static_cast<int>(topk_ids[row_base + k]);
                if (eid < 0 || eid >= num_experts) {
                    continue;
                }
                const int slot = static_cast<int>(slot_table[eid]);
                if (slot < 0 || slot >= n_hot_slots) {
                    continue;
                }
                const float w = topk_weights[row_base + k];
                const float v = job_out[(row_base + k) * hidden_size + h];
                acc += w * v;
            }
        }

        moe_store_typed(y_out, static_cast<int64_t>(m) * hidden_size + h, acc, out_dtype_code);
    }
}

template <int SUBSPACE_DIM, int BITS, bool IS_GATE_UP>
static void dispatch_moe_proj_lut(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const uint32_t* w_packed,
    const void* w_scales,
    const float* lut_f32,
    float* out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    int lut_mode,
    cudaStream_t stream) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int grid_x = (n_row_blocks + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK;
    const int grid_y = (total_jobs < 65535) ? total_jobs : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const dim3 block(MOE_BLOCK_THREADS);

    if (lut_mode == 0) {
        grouped_moe_trellis_proj_kernel<SUBSPACE_DIM, BITS, 0, IS_GATE_UP>
            <<<grid, block, 0, stream>>>(
                x_i8, x_scales, topk_ids, slot_table, w_packed, w_scales, lut_f32, out_f32,
                total_jobs, top_k, num_experts, n_hot_slots, out_features, padded_in, n_groups,
                trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride, x_sc_f16, w_sc_f16);
    } else {
        grouped_moe_trellis_proj_kernel<SUBSPACE_DIM, BITS, 1, IS_GATE_UP>
            <<<grid, block, 0, stream>>>(
                x_i8, x_scales, topk_ids, slot_table, w_packed, w_scales, lut_f32, out_f32,
                total_jobs, top_k, num_experts, n_hot_slots, out_features, padded_in, n_groups,
                trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride, x_sc_f16, w_sc_f16);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM, bool IS_GATE_UP>
static void dispatch_moe_proj_bits(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const uint32_t* w_packed,
    const void* w_scales,
    const float* lut_f32,
    float* out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int out_features,
    int padded_in,
    int n_groups,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    int lut_mode,
    cudaStream_t stream) {
    if (bits == 2) {
        dispatch_moe_proj_lut<SUBSPACE_DIM, 2, IS_GATE_UP>(
            x_i8, x_scales, topk_ids, slot_table, w_packed, w_scales, lut_f32, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride, x_sc_f16, w_sc_f16,
            lut_mode, stream);
    } else if (bits == 3) {
        dispatch_moe_proj_lut<SUBSPACE_DIM, 3, IS_GATE_UP>(
            x_i8, x_scales, topk_ids, slot_table, w_packed, w_scales, lut_f32, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride, x_sc_f16, w_sc_f16,
            lut_mode, stream);
    } else {
        dispatch_moe_proj_lut<SUBSPACE_DIM, 4, IS_GATE_UP>(
            x_i8, x_scales, topk_ids, slot_table, w_packed, w_scales, lut_f32, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride, x_sc_f16, w_sc_f16,
            lut_mode, stream);
    }
}

torch::Tensor mate_cuda_grouped_moe_trellis_ffn(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor slot_table,
    torch::Tensor gate_up_packed,
    torch::Tensor gate_up_scales,
    torch::Tensor down_packed,
    torch::Tensor down_scales,
    torch::Tensor down_signs_in,
    torch::Tensor lut_f32,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t act_kind,
    int64_t out_dtype_code,
    bool deterministic_psr) {
    TORCH_CHECK(x_rot_i8.is_cuda() && x_rot_i8.scalar_type() == torch::kInt8,
                "x_rot_i8 must be CUDA int8");
    TORCH_CHECK(x_rot_i8.dim() == 2, "x_rot_i8 must be 2D [M, padded_in]");
    TORCH_CHECK(x_scales.is_cuda() &&
                (x_scales.scalar_type() == torch::kFloat32 || x_scales.scalar_type() == torch::kFloat16),
                "x_scales must be CUDA float32 or float16");
    TORCH_CHECK(topk_ids.is_cuda() &&
                (topk_ids.scalar_type() == torch::kInt32 || topk_ids.scalar_type() == torch::kInt64),
                "topk_ids must be CUDA int32 or int64");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D [M, top_k]");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be CUDA");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.sizes() == topk_ids.sizes(),
                "topk_weights must match topk_ids shape [M, top_k]");
    TORCH_CHECK(slot_table.is_cuda() && slot_table.dim() == 1 &&
                (slot_table.scalar_type() == torch::kInt32 || slot_table.scalar_type() == torch::kInt64),
                "slot_table must be 1D CUDA int32 or int64");
    TORCH_CHECK(gate_up_packed.is_cuda() &&
                (gate_up_packed.scalar_type() == torch::kUInt32 || gate_up_packed.scalar_type() == torch::kInt32),
                "gate_up_packed must be CUDA uint32 or int32");
    TORCH_CHECK(down_packed.is_cuda() &&
                (down_packed.scalar_type() == torch::kUInt32 || down_packed.scalar_type() == torch::kInt32),
                "down_packed must be CUDA uint32 or int32");
    TORCH_CHECK(gate_up_scales.is_cuda() &&
                (gate_up_scales.scalar_type() == torch::kFloat32 || gate_up_scales.scalar_type() == torch::kFloat16),
                "gate_up_scales must be CUDA float32 or float16");
    TORCH_CHECK(down_scales.is_cuda() &&
                (down_scales.scalar_type() == torch::kFloat32 || down_scales.scalar_type() == torch::kFloat16),
                "down_scales must be CUDA float32 or float16");
    TORCH_CHECK(down_signs_in.is_cuda() && down_signs_in.scalar_type() == torch::kInt8,
                "down_signs_in must be CUDA int8");
    TORCH_CHECK(lut_f32.is_cuda() && lut_f32.scalar_type() == torch::kFloat32 && lut_f32.numel() >= 64,
                "lut_f32 must be CUDA float32 with at least 64 entries");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(bits == 2 || bits == 3 || bits == 4,
                "bits must be 2, 3, or 4");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(act_kind == 0 || act_kind == 1,
                "act_kind must be 0 (silu) or 1 (gelu_tanh)");
    TORCH_CHECK(hidden_size > 0 && inter_size > 0, "hidden_size and inter_size must be positive");

    const int64_t batch_m = x_rot_i8.size(0);
    const int64_t padded_in = x_rot_i8.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t num_experts = slot_table.size(0);
    const int64_t n_hot_slots = gate_up_packed.size(0);

    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    TORCH_CHECK(topk_ids.size(0) == batch_m, "topk_ids batch dimension mismatch");
    TORCH_CHECK(down_packed.size(0) == n_hot_slots, "down_packed slot count mismatch");

    const int64_t n_groups_in = padded_in / subspace_dim;
    const int64_t padded_ff = ((inter_size + subspace_dim - 1) / subspace_dim) * subspace_dim;
    const int64_t n_groups_ff = padded_ff / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t words_per_tile = 8 * bits;

    const int64_t n_tiles_gu = ((2 * inter_size + tile_rows - 1) / tile_rows) * n_groups_in;
    const int64_t n_tiles_down = ((hidden_size + tile_rows - 1) / tile_rows) * n_groups_ff;

    TORCH_CHECK(x_scales.numel() == batch_m * n_groups_in, "x_scales numel mismatch");

    c10::cuda::CUDAGuard device_guard(x_rot_i8.device());
    const c10::ScalarType out_st = moe_code_to_scalar_type(out_dtype_code);

    if (batch_m == 0 || top_k == 0 || n_hot_slots == 0) {
        return torch::zeros({batch_m, hidden_size}, x_rot_i8.options().dtype(out_st));
    }

    const int64_t gu_packed_stride = gate_up_packed.numel() / n_hot_slots;
    const int64_t gu_scale_stride = gate_up_scales.numel() / n_hot_slots;
    const int64_t dn_packed_stride = down_packed.numel() / n_hot_slots;
    const int64_t dn_scale_stride = down_scales.numel() / n_hot_slots;

    TORCH_CHECK(gu_packed_stride >= n_tiles_gu * words_per_tile,
                "gate_up_packed per-slot size too small");
    TORCH_CHECK(gu_scale_stride >= n_tiles_gu,
                "gate_up_scales per-slot size too small");
    TORCH_CHECK(dn_packed_stride >= n_tiles_down * words_per_tile,
                "down_packed per-slot size too small");
    TORCH_CHECK(dn_scale_stride >= n_tiles_down,
                "down_scales per-slot size too small");

    const bool signs_per_slot =
        (down_signs_in.dim() == 2 && down_signs_in.size(0) == n_hot_slots);
    TORCH_CHECK(
        (signs_per_slot && down_signs_in.size(1) >= padded_ff) ||
            (!signs_per_slot && down_signs_in.numel() >= padded_ff),
        "down_signs_in shape mismatch");

    auto x_i8_c = x_rot_i8.contiguous();
    auto x_sc_c = x_scales.contiguous();
    auto topk_ids_c = (topk_ids.scalar_type() == torch::kInt32)
        ? topk_ids.contiguous()
        : topk_ids.to(torch::kInt32).contiguous();
    auto topk_w_c = (topk_weights.scalar_type() == torch::kFloat32)
        ? topk_weights.contiguous()
        : topk_weights.to(torch::kFloat32).contiguous();
    auto slot_c = (slot_table.scalar_type() == torch::kInt32)
        ? slot_table.contiguous()
        : slot_table.to(torch::kInt32).contiguous();
    auto gu_p_c = gate_up_packed.contiguous();
    auto gu_s_c = gate_up_scales.contiguous();
    auto dn_p_c = down_packed.contiguous();
    auto dn_s_c = down_scales.contiguous();
    auto dn_signs_c = down_signs_in.contiguous();
    auto lut_c = lut_f32.contiguous();

    // Select LUT mode strictly from host-side trellis_depth (zero D2H sync; both modes
    // handle IH4 and LUT64 codebooks on-device via lut_f32[0] > 0.0f).
    const int lut_mode = (trellis_depth <= 10) ? 0 : 1;

    const int64_t total_jobs = batch_m * top_k;
    const auto f32_opts = x_i8_c.options().dtype(torch::kFloat32);
    const auto i8_opts = x_i8_c.options().dtype(torch::kInt8);

    auto mid_gu = torch::empty({total_jobs, 2 * inter_size}, f32_opts);
    auto mid_i8 = torch::empty({total_jobs, padded_ff}, i8_opts);
    auto mid_sc = torch::empty({total_jobs, n_groups_ff}, f32_opts);
    auto job_out = torch::empty({total_jobs, hidden_size}, f32_opts);
    auto y_out = torch::empty({batch_m, hidden_size}, x_i8_c.options().dtype(out_st));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool x_sc_f16 = (x_sc_c.scalar_type() == torch::kFloat16);
    const bool gu_sc_f16 = (gu_s_c.scalar_type() == torch::kFloat16);
    const bool dn_sc_f16 = (dn_s_c.scalar_type() == torch::kFloat16);

    const uint32_t* gu_p_ptr = reinterpret_cast<const uint32_t*>(gu_p_c.data_ptr());
    const uint32_t* dn_p_ptr = reinterpret_cast<const uint32_t*>(dn_p_c.data_ptr());
    const int32_t* topk_ids_ptr = topk_ids_c.data_ptr<int32_t>();
    const float* topk_w_ptr = topk_w_c.data_ptr<float>();
    const int32_t* slot_ptr = slot_c.data_ptr<int32_t>();
    const float* lut_ptr = lut_c.data_ptr<float>();

    // Stage 1: gate_up projection.
    if (subspace_dim == 128) {
        dispatch_moe_proj_bits<128, true>(
            x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
            gu_p_ptr, gu_s_c.data_ptr(), lut_ptr, mid_gu.data_ptr<float>(),
            static_cast<int>(total_jobs), static_cast<int>(top_k),
            static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
            static_cast<int>(2 * inter_size), static_cast<int>(padded_in),
            static_cast<int>(n_groups_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), static_cast<uint32_t>(a0), static_cast<uint32_t>(a1),
            gu_packed_stride, gu_scale_stride, x_sc_f16, gu_sc_f16, lut_mode, stream);
    } else {
        dispatch_moe_proj_bits<64, true>(
            x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
            gu_p_ptr, gu_s_c.data_ptr(), lut_ptr, mid_gu.data_ptr<float>(),
            static_cast<int>(total_jobs), static_cast<int>(top_k),
            static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
            static_cast<int>(2 * inter_size), static_cast<int>(padded_in),
            static_cast<int>(n_groups_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), static_cast<uint32_t>(a0), static_cast<uint32_t>(a1),
            gu_packed_stride, gu_scale_stride, x_sc_f16, gu_sc_f16, lut_mode, stream);
    }

    // Stage 2: fused activation + down_signs_in + FWHT + INT8 quant.
    {
        const int act_grid_x =
            static_cast<int>((n_groups_ff + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK);
        const int act_grid_y =
            (total_jobs < 65535) ? static_cast<int>(total_jobs) : 65535;
        const dim3 grid(static_cast<unsigned int>(act_grid_x), static_cast<unsigned int>(act_grid_y));
        const dim3 block(MOE_BLOCK_THREADS);
        if (subspace_dim == 128) {
            if (act_kind == 1) {
                grouped_moe_act_fwht_i8_kernel<128, true><<<grid, block, 0, stream>>>(
                    mid_gu.data_ptr<float>(), topk_ids_ptr, slot_ptr,
                    dn_signs_c.data_ptr<int8_t>(), mid_i8.data_ptr<int8_t>(),
                    mid_sc.data_ptr<float>(), static_cast<int>(total_jobs),
                    static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                    static_cast<int>(inter_size), static_cast<int>(padded_ff),
                    static_cast<int>(n_groups_ff), signs_per_slot);
            } else {
                grouped_moe_act_fwht_i8_kernel<128, false><<<grid, block, 0, stream>>>(
                    mid_gu.data_ptr<float>(), topk_ids_ptr, slot_ptr,
                    dn_signs_c.data_ptr<int8_t>(), mid_i8.data_ptr<int8_t>(),
                    mid_sc.data_ptr<float>(), static_cast<int>(total_jobs),
                    static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                    static_cast<int>(inter_size), static_cast<int>(padded_ff),
                    static_cast<int>(n_groups_ff), signs_per_slot);
            }
        } else {
            if (act_kind == 1) {
                grouped_moe_act_fwht_i8_kernel<64, true><<<grid, block, 0, stream>>>(
                    mid_gu.data_ptr<float>(), topk_ids_ptr, slot_ptr,
                    dn_signs_c.data_ptr<int8_t>(), mid_i8.data_ptr<int8_t>(),
                    mid_sc.data_ptr<float>(), static_cast<int>(total_jobs),
                    static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                    static_cast<int>(inter_size), static_cast<int>(padded_ff),
                    static_cast<int>(n_groups_ff), signs_per_slot);
            } else {
                grouped_moe_act_fwht_i8_kernel<64, false><<<grid, block, 0, stream>>>(
                    mid_gu.data_ptr<float>(), topk_ids_ptr, slot_ptr,
                    dn_signs_c.data_ptr<int8_t>(), mid_i8.data_ptr<int8_t>(),
                    mid_sc.data_ptr<float>(), static_cast<int>(total_jobs),
                    static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                    static_cast<int>(inter_size), static_cast<int>(padded_ff),
                    static_cast<int>(n_groups_ff), signs_per_slot);
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Stage 3: down projection.
    if (subspace_dim == 128) {
        dispatch_moe_proj_bits<128, false>(
            mid_i8.data_ptr<int8_t>(), mid_sc.data_ptr(), topk_ids_ptr, slot_ptr,
            dn_p_ptr, dn_s_c.data_ptr(), lut_ptr, job_out.data_ptr<float>(),
            static_cast<int>(total_jobs), static_cast<int>(top_k),
            static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
            static_cast<int>(hidden_size), static_cast<int>(padded_ff),
            static_cast<int>(n_groups_ff), static_cast<int>(bits),
            static_cast<int>(trellis_depth), static_cast<uint32_t>(a0), static_cast<uint32_t>(a1),
            dn_packed_stride, dn_scale_stride, false, dn_sc_f16, lut_mode, stream);
    } else {
        dispatch_moe_proj_bits<64, false>(
            mid_i8.data_ptr<int8_t>(), mid_sc.data_ptr(), topk_ids_ptr, slot_ptr,
            dn_p_ptr, dn_s_c.data_ptr(), lut_ptr, job_out.data_ptr<float>(),
            static_cast<int>(total_jobs), static_cast<int>(top_k),
            static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
            static_cast<int>(hidden_size), static_cast<int>(padded_ff),
            static_cast<int>(n_groups_ff), static_cast<int>(bits),
            static_cast<int>(trellis_depth), static_cast<uint32_t>(a0), static_cast<uint32_t>(a1),
            dn_packed_stride, dn_scale_stride, false, dn_sc_f16, lut_mode, stream);
    }

    // Stage 4: weighted reduction (PSR ascending logical expert_id order when deterministic_psr).
    {
        const int red_grid_x =
            static_cast<int>((hidden_size + MOE_BLOCK_THREADS - 1) / MOE_BLOCK_THREADS);
        const int red_grid_y =
            (batch_m < 65535) ? static_cast<int>(batch_m) : 65535;
        const dim3 grid(static_cast<unsigned int>(red_grid_x), static_cast<unsigned int>(red_grid_y));
        const dim3 block(MOE_BLOCK_THREADS);
        if (deterministic_psr) {
            grouped_moe_psr_reduce_kernel<true><<<grid, block, 0, stream>>>(
                job_out.data_ptr<float>(), topk_ids_ptr, topk_w_ptr, slot_ptr,
                y_out.data_ptr(), static_cast<int>(batch_m), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(hidden_size), static_cast<int>(out_dtype_code));
        } else {
            grouped_moe_psr_reduce_kernel<false><<<grid, block, 0, stream>>>(
                job_out.data_ptr<float>(), topk_ids_ptr, topk_w_ptr, slot_ptr,
                y_out.data_ptr(), static_cast<int>(batch_m), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(hidden_size), static_cast<int>(out_dtype_code));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y_out;
}

void register_moe_ops(pybind11::module_& m) {
    m.def(
        "mate_cuda_grouped_moe_trellis_ffn",
        &mate_cuda_grouped_moe_trellis_ffn,
        "CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN with PSR deterministic reduction",
        pybind11::arg("x_rot_i8"),
        pybind11::arg("x_scales"),
        pybind11::arg("topk_ids"),
        pybind11::arg("topk_weights"),
        pybind11::arg("slot_table"),
        pybind11::arg("gate_up_packed"),
        pybind11::arg("gate_up_scales"),
        pybind11::arg("down_packed"),
        pybind11::arg("down_scales"),
        pybind11::arg("down_signs_in"),
        pybind11::arg("lut_f32"),
        pybind11::arg("hidden_size"),
        pybind11::arg("inter_size"),
        pybind11::arg("subspace_dim"),
        pybind11::arg("bits"),
        pybind11::arg("trellis_depth"),
        pybind11::arg("a0"),
        pybind11::arg("a1"),
        pybind11::arg("act_kind") = 0,
        pybind11::arg("out_dtype_code") = 2,
        pybind11::arg("deterministic_psr") = true);
}

}  // namespace mate_moe
