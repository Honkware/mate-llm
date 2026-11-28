// Fused C++/CUDA engine kernels for exact 48-visit Inkling-2-Mini inference
// and Split-K R4KV/FP8/BF16 FlashDecoding attention on sm_80..sm_120 (Blackwell).
//
// Kernels:
//   1. mate_cuda_inkling_pre_attn_fused
//   2. mate_cuda_inkling_bf16_gemv_fused
//   3. mate_cuda_inkling_qkv_sconv_clip_write
//   4. mate_cuda_inkling_splitk_attn_gate
//   5. mate_cuda_inkling_post_attn_mlp_pre
//   6. mate_cuda_inkling_post_mlp_res

#include "mate_inkling_engine.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mate_inkling {
namespace {

constexpr int kWarpSize = 32;
constexpr int kPrePostThreads = 256;
constexpr int kPrePostWarps = kPrePostThreads / kWarpSize;
constexpr int kGemvThreads = 128;
constexpr int kGemvWarps = kGemvThreads / kWarpSize;
constexpr int kAttnThreads = 128;
constexpr int kAttnWarps = kAttnThreads / kWarpSize;
constexpr int kMaxAttnResBlocks = 64;
constexpr int kMaxConvKernel = 8;
constexpr int kMaxHeadDim = 256;
constexpr int kMaxRelDim = 64;

// ---------------------------------------------------------------------------
// Scalar, vector, FP8 E4M3FN, FWHT, and R4KV helpers (uses rintf only)
// ---------------------------------------------------------------------------

static inline int ink_scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported floating dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType ink_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

static inline bool ink_is_index_tensor(const torch::Tensor& t) {
    return t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64;
}

static inline bool ink_is_byte_or_fp8(const torch::Tensor& t) {
    return t.element_size() == 1 && !t.is_complex() && t.scalar_type() != torch::kBool;
}

__device__ __forceinline__ float ink_load_f32(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void ink_store_f32(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ float ink_round_dtype(float val, int dtype_code) {
    if (dtype_code == 0) {
        return val;
    }
    if (dtype_code == 1) {
        return __half2float(__float2half(val));
    }
    return __bfloat162float(__float2bfloat16(val));
}

__device__ __forceinline__ int64_t ink_load_index(
    const void* __restrict__ ptr, int64_t idx, bool is_i64) {
    if (is_i64) {
        return reinterpret_cast<const int64_t*>(ptr)[idx];
    }
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float ink_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ink_warp_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, delta);
    }
    return v;
}

__device__ __forceinline__ float ink_warp_max(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, delta));
    }
    return v;
}

__device__ __forceinline__ float ink_block_sum(
    float val, float* __restrict__ sh_warp, int tid, int n_warps) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    val = ink_warp_sum(val);
    if (lane == 0) {
        sh_warp[warp_id] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        total = ink_warp_sum(total);
        if (lane == 0) {
            sh_warp[0] = total;
        }
    }
    __syncthreads();
    const float res = sh_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint4 ink_ldg_noalloc_u4(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint4 out;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float ink_bf16x2_dot_f32(
    uint32_t a_u32, uint32_t b_u32, float acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&a_u32);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b_u32);
    const float2 af = __bfloat1622float2(a2);
    const float2 bf = __bfloat1622float2(b2);
    acc = fmaf(af.x, bf.x, acc);
    acc = fmaf(af.y, bf.y, acc);
    return acc;
#else
    const float a0 = __uint_as_float(a_u32 << 16);
    const float b0 = __uint_as_float(b_u32 << 16);
    const float a1 = __uint_as_float(a_u32 & 0xFFFF0000u);
    const float b1 = __uint_as_float(b_u32 & 0xFFFF0000u);
    acc = fmaf(a0, b0, acc);
    acc = fmaf(a1, b1, acc);
    return acc;
#endif
}

// Pure IEEE bit-level FP8 E4M3FN decode/encode (uses rintf, sm_75..sm_120 safe).
__device__ __forceinline__ float ink_fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        const float mag = static_cast<float>(mant) * 0.001953125f;
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t ink_f32_to_fp8_e4m3fn(float x) {
    if (!(x == x)) {
        return 0u;
    }
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (ax < 0.015625f) {
        int q = static_cast<int>(rintf(ax * 512.0f));
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(q));
    }
    const uint32_t bits = __float_as_uint(ax);
    const uint32_t f_exp = (bits >> 23) & 0xFFu;
    const uint32_t f_mant = bits & 0x7FFFFFu;
    const uint32_t lsb = (f_mant >> 20) & 1u;
    const uint32_t rounded = f_mant + (0x7FFFFu + lsb);
    uint32_t e8 = f_exp - 120u;
    uint32_t m8 = rounded >> 20;
    if (m8 >= 8u) {
        m8 = 0u;
        e8 += 1u;
    }
    if (e8 >= 15u && m8 >= 7u) {
        e8 = 15u;
        m8 = 6u;
    }
    return static_cast<uint8_t>(sign | ((e8 & 0x0Fu) << 3) | (m8 & 0x07u));
}

// Orthonormal self-inverse warp FWHT for D in {64, 128, 256}.
template <int MAX_DELTA>
__device__ __forceinline__ void ink_fwht_warp_4(
    float& v0, float& v1, float& v2, float& v3, int lane, float inv_sqrt_d) {
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    #pragma unroll
    for (int delta = 1; delta <= MAX_DELTA; delta <<= 1) {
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

    v0 *= inv_sqrt_d;
    v1 *= inv_sqrt_d;
    v2 *= inv_sqrt_d;
    v3 *= inv_sqrt_d;
}

__device__ __forceinline__ void ink_fwht_warp_8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7,
    int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    const float a4 = v4 + v5, a5 = v4 - v5;
    const float a6 = v6 + v7, a7 = v6 - v7;

    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;

    v0 = b0 + b4; v4 = b0 - b4;
    v1 = b1 + b5; v5 = b1 - b5;
    v2 = b2 + b6; v6 = b2 - b6;
    v3 = b3 + b7; v7 = b3 - b7;

    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, delta);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, delta);
        const float p4 = __shfl_xor_sync(0xFFFFFFFFu, v4, delta);
        const float p5 = __shfl_xor_sync(0xFFFFFFFFu, v5, delta);
        const float p6 = __shfl_xor_sync(0xFFFFFFFFu, v6, delta);
        const float p7 = __shfl_xor_sync(0xFFFFFFFFu, v7, delta);
        const bool hi = (lane & delta) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
        v4 = hi ? (p4 - v4) : (v4 + p4);
        v5 = hi ? (p5 - v5) : (v5 + p5);
        v6 = hi ? (p6 - v6) : (v6 + p6);
        v7 = hi ? (p7 - v7) : (v7 + p7);
    }

    constexpr float kInvSqrt256 = 0.0625f;
    v0 *= kInvSqrt256; v1 *= kInvSqrt256; v2 *= kInvSqrt256; v3 *= kInvSqrt256;
    v4 *= kInvSqrt256; v5 *= kInvSqrt256; v6 *= kInvSqrt256; v7 *= kInvSqrt256;
}

__device__ __forceinline__ void ink_fwht_warp_smem(
    float* __restrict__ vec_smem, int dim, int lane) {
    if (dim == 64) {
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        }
        ink_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
        if (active) {
            reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        ink_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
    } else if (dim == 256) {
        float4* f4 = reinterpret_cast<float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        ink_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
    __syncwarp();
}

// Group-32 symmetric mid-tread R4KV 4-bit packer (matches mate_r4kv.cu format).
__device__ __forceinline__ void ink_r4_pack_warp(
    const float* __restrict__ vec_smem,
    uint8_t* __restrict__ dst_packed,
    void* __restrict__ dst_scales,
    int scale_dtype_code,
    int dim,
    int lane) {
    const int n_groups = dim >> 5;
    for (int g = 0; g < n_groups; ++g) {
        const float x = vec_smem[g * 32 + lane];
        float amax = ink_warp_max(fabsf(x));
        const float scale = (amax > 1e-8f) ? (amax * (1.0f / 7.0f)) : 1.0f;
        const float inv_scale = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
        if (lane == 0) {
            ink_store_f32(dst_scales, g, scale, scale_dtype_code);
        }
        int q = static_cast<int>(rintf(x * inv_scale));
        if (q < -7) q = -7;
        if (q > 7) q = 7;
        const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
        uint32_t word = nib << ((lane & 7) * 4);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
        if ((lane & 7) == 0) {
            const int blk = g * 4 + (lane >> 3);
            reinterpret_cast<uint32_t*>(dst_packed)[blk] = word;
        }
    }
}

// Causal batch lag search: returns j in [0..m-1] if token j in batch matches (slot_m, p_lag),
// -1 if p_lag >= 0 must be fetched from conv_buf, or -2 if p_lag < 0 (zero).
__device__ __forceinline__ int ink_find_lag_source(
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    int m,
    int64_t slot_m,
    int64_t p_lag) {
    if (p_lag < 0) {
        return -2;
    }
    for (int j = m - 1; j >= 0; --j) {
        if (ink_load_index(slot_ids, j, is_slot_i64) == slot_m &&
            ink_load_index(pos_ids, j, is_pos_i64) == p_lag) {
            return j;
        }
    }
    return -1;
}

__device__ __forceinline__ bool ink_is_last_ring_writer(
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    int m,
    int M,
    int64_t slot_m,
    int64_t pos_m,
    int64_t conv_cap) {
    const int64_t ring_m = pos_m % conv_cap;
    for (int j = m + 1; j < M; ++j) {
        if (ink_load_index(slot_ids, j, is_slot_i64) == slot_m) {
            const int64_t pj = ink_load_index(pos_ids, j, is_pos_i64);
            if (pj >= 0 && (pj % conv_cap) == ring_m) {
                return false;
            }
        }
    }
    return true;
}

// Race-free conv ring update kernel used only for large prefill chunks (M > conv_cap - K_conv).
__global__ void inkling_update_conv_ring_kernel(
    const void* __restrict__ x_raw,
    int x_dtype_code,
    float* __restrict__ conv_buf,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    int M,
    int C,
    int conv_cap) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || c >= C) return;

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t pos_m = ink_load_index(pos_ids, m, is_pos_i64);
    if (pos_m < 0) return;

    __shared__ int sh_should_write;
    if (threadIdx.x == 0) {
        sh_should_write = ink_is_last_ring_writer(
            slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, M, slot_m, pos_m, conv_cap) ? 1 : 0;
    }
    __syncthreads();
    if (sh_should_write == 0) return;

    const int64_t ring_idx = pos_m % static_cast<int64_t>(conv_cap);
    const int64_t dst_off = (slot_m * static_cast<int64_t>(conv_cap) + ring_idx) * static_cast<int64_t>(C) + c;
    conv_buf[dst_off] = ink_load_f32(x_raw, static_cast<int64_t>(m) * C + c, x_dtype_code);
}

static inline void ink_ensure_smem(const void* func_ptr, size_t smem_bytes) {
    if (smem_bytes > 48u * 1024u) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            func_ptr,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }
}

// ===========================================================================
// Kernel 1: mate_cuda_inkling_pre_attn_fused
// ===========================================================================

__global__ void inkling_pre_attn_fused_kernel(
    const void* __restrict__ hidden,
    int hidden_dtype,
    const void* __restrict__ block_states,
    int blk_dtype,
    int blk_cap,
    int n_blocks,
    const void* __restrict__ attn_res_q,
    int attn_res_q_dtype,
    int attn_res_q_rows,
    const void* __restrict__ q_norm_w,
    int q_norm_dtype,
    const void* __restrict__ k_norm_w,
    int k_norm_dtype,
    const void* __restrict__ v_norm_w,
    int v_norm_dtype,
    bool is_sliding,
    bool has_messages,
    const void* __restrict__ prev_blocks,
    int prev_blk_dtype,
    int prev_blk_cap,
    int n_prev_blocks,
    const void* __restrict__ prev_hidden,
    int prev_h_dtype,
    const void* __restrict__ msg_query,
    int msg_q_dtype,
    const void* __restrict__ msg_down_w,
    int msg_down_dtype,
    const void* __restrict__ msg_forget_w,
    int msg_forget_dtype,
    const void* __restrict__ msg_gain_w,
    int msg_gain_dtype,
    int gate_rank,
    float eps,
    void* __restrict__ out_q,
    void* __restrict__ out_k,
    void* __restrict__ out_v,
    int out_dtype,
    float* __restrict__ out_mlp_msg,
    int M,
    int H) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_sqrt_H = rsqrtf(static_cast<float>(H));

    extern __shared__ float dyn_smem[];
    float* s_h = dyn_smem;
    float* s_msg = has_messages ? (dyn_smem + H) : nullptr;
    float* s_down = has_messages ? (dyn_smem + 2 * H) : nullptr;

    __shared__ float sh_warp[kPrePostWarps];
    __shared__ float sh_w_scaled[3][kMaxAttnResBlocks];
    __shared__ float sh_wp_scaled[4][kMaxAttnResBlocks];

    const bool has_attn_res = (attn_res_q != nullptr && attn_res_q_rows > 0);
    const int n_total_blk = n_blocks + 1;
    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;

    // Step 1: BlockAttentionResidual weights (Pass 1 streams each block once).
    if (has_attn_res) {
        const int n_q = is_sliding ? 1 : 3;
        __shared__ float sh_inv_rms[kMaxAttnResBlocks];
        __shared__ float sh_scores[3][kMaxAttnResBlocks];

        for (int b = 0; b < n_total_blk; ++b) {
            float sq = 0.0f;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
            const bool is_cur = (b == n_blocks);
            const int64_t b_off = is_cur ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H);
            for (int d = tid; d < H; d += kPrePostThreads) {
                const float x = is_cur
                    ? ink_load_f32(hidden, b_off + d, hidden_dtype)
                    : ink_load_f32(block_states, b_off + d, blk_dtype);
                sq = fmaf(x, x, sq);
                dot0 = fmaf(x, ink_load_f32(attn_res_q, d, attn_res_q_dtype), dot0);
                if (n_q > 1) {
                    dot1 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(H) + d, attn_res_q_dtype), dot1);
                    dot2 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(2 * H) + d, attn_res_q_dtype), dot2);
                }
            }
            const float tot_sq = ink_block_sum(sq, sh_warp, tid, kPrePostWarps);
            const float inv_rms = rsqrtf(tot_sq * inv_H + eps);
            const float tot_d0 = ink_block_sum(dot0, sh_warp, tid, kPrePostWarps);
            float tot_d1 = 0.0f, tot_d2 = 0.0f;
            if (n_q > 1) {
                tot_d1 = ink_block_sum(dot1, sh_warp, tid, kPrePostWarps);
                tot_d2 = ink_block_sum(dot2, sh_warp, tid, kPrePostWarps);
            }
            if (tid == 0) {
                sh_inv_rms[b] = inv_rms;
                sh_scores[0][b] = tot_d0 * inv_rms * inv_sqrt_H;
                if (n_q > 1) {
                    sh_scores[1][b] = tot_d1 * inv_rms * inv_sqrt_H;
                    sh_scores[2][b] = tot_d2 * inv_rms * inv_sqrt_H;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            for (int q = 0; q < n_q; ++q) {
                float mx = -FLT_MAX;
                for (int b = 0; b < n_total_blk; ++b) {
                    mx = fmaxf(mx, sh_scores[q][b]);
                }
                float sum_e = 0.0f;
                for (int b = 0; b < n_total_blk; ++b) {
                    const float e = expf(sh_scores[q][b] - mx);
                    sh_w_scaled[q][b] = e;
                    sum_e += e;
                }
                const float inv_se = 1.0f / fmaxf(sum_e, 1e-12f);
                for (int b = 0; b < n_total_blk; ++b) {
                    sh_w_scaled[q][b] = sh_w_scaled[q][b] * inv_se * sh_inv_rms[b];
                }
            }
        }
        __syncthreads();
    }

    // Step 2: MessageAttentionResidual + 3x MessageGate + weighted RMSNorm (loop_iter >= 1).
    if (has_messages) {
        const int n_total_prev = n_prev_blocks + 1;
        const int64_t m_pblk_base = static_cast<int64_t>(m) * prev_blk_cap * H;

        __shared__ float sh_p_inv_rms[kMaxAttnResBlocks];
        __shared__ float sh_p_scores[4][kMaxAttnResBlocks];

        for (int b = 0; b < n_total_prev; ++b) {
            float sq = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const bool is_cur = (b == n_prev_blocks);
            const int64_t b_off = is_cur ? m_h_off : (m_pblk_base + static_cast<int64_t>(b) * H);
            for (int d = tid; d < H; d += kPrePostThreads) {
                const float x = is_cur
                    ? ink_load_f32(prev_hidden, b_off + d, prev_h_dtype)
                    : ink_load_f32(prev_blocks, b_off + d, prev_blk_dtype);
                sq = fmaf(x, x, sq);
                d0 = fmaf(x, ink_load_f32(msg_query, d, msg_q_dtype), d0);
                d1 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(H) + d, msg_q_dtype), d1);
                d2 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(2 * H) + d, msg_q_dtype), d2);
                d3 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(3 * H) + d, msg_q_dtype), d3);
            }
            const float tot_sq = ink_block_sum(sq, sh_warp, tid, kPrePostWarps);
            const float inv_rms = rsqrtf(tot_sq * inv_H + eps);
            const float td0 = ink_block_sum(d0, sh_warp, tid, kPrePostWarps);
            const float td1 = ink_block_sum(d1, sh_warp, tid, kPrePostWarps);
            const float td2 = ink_block_sum(d2, sh_warp, tid, kPrePostWarps);
            const float td3 = ink_block_sum(d3, sh_warp, tid, kPrePostWarps);
            if (tid == 0) {
                sh_p_inv_rms[b] = inv_rms;
                sh_p_scores[0][b] = td0 * inv_rms * inv_sqrt_H;
                sh_p_scores[1][b] = td1 * inv_rms * inv_sqrt_H;
                sh_p_scores[2][b] = td2 * inv_rms * inv_sqrt_H;
                sh_p_scores[3][b] = td3 * inv_rms * inv_sqrt_H;
            }
            __syncthreads();
        }

        if (tid == 0) {
            for (int q = 0; q < 4; ++q) {
                float mx = -FLT_MAX;
                for (int b = 0; b < n_total_prev; ++b) {
                    mx = fmaxf(mx, sh_p_scores[q][b]);
                }
                float sum_e = 0.0f;
                for (int b = 0; b < n_total_prev; ++b) {
                    const float e = expf(sh_p_scores[q][b] - mx);
                    sh_wp_scaled[q][b] = e;
                    sum_e += e;
                }
                const float inv_se = 1.0f / fmaxf(sum_e, 1e-12f);
                for (int b = 0; b < n_total_prev; ++b) {
                    sh_wp_scaled[q][b] = sh_wp_scaled[q][b] * inv_se * sh_p_inv_rms[b];
                }
            }
        }
        __syncthreads();

        // Output mlp_msg (query 3) directly to global memory.
        if (out_mlp_msg != nullptr) {
            for (int d = tid; d < H; d += kPrePostThreads) {
                float acc = 0.0f;
                for (int b = 0; b < n_prev_blocks; ++b) {
                    acc = fmaf(
                        sh_wp_scaled[3][b],
                        ink_load_f32(prev_blocks, m_pblk_base + static_cast<int64_t>(b) * H + d, prev_blk_dtype),
                        acc);
                }
                acc = fmaf(
                    sh_wp_scaled[3][n_prev_blocks],
                    ink_load_f32(prev_hidden, m_h_off + d, prev_h_dtype),
                    acc);
                out_mlp_msg[m_h_off + d] = acc;
            }
        }

        void* out_ptrs[3] = {out_q, out_k, out_v};
        const void* norm_ptrs[3] = {
            q_norm_w,
            (k_norm_w != nullptr) ? k_norm_w : q_norm_w,
            (v_norm_w != nullptr) ? v_norm_w : q_norm_w
        };
        const int norm_dtypes[3] = {
            q_norm_dtype,
            (k_norm_w != nullptr) ? k_norm_dtype : q_norm_dtype,
            (v_norm_w != nullptr) ? v_norm_dtype : q_norm_dtype
        };

        float inv_rms_h = 1.0f;
        const int64_t down_gate_stride = static_cast<int64_t>(gate_rank) * (2 * H);
        const int64_t fg_gate_stride = static_cast<int64_t>(H) * gate_rank;

        for (int g = 0; g < 3; ++g) {
            // Fill s_h[d] once for sliding layers, or per-branch for full layers.
            if (g == 0 || !is_sliding) {
                float sq_h = 0.0f;
                const int q_idx = is_sliding ? 0 : g;
                for (int d = tid; d < H; d += kPrePostThreads) {
                    float hv = 0.0f;
                    if (has_attn_res) {
                        for (int b = 0; b < n_blocks; ++b) {
                            hv = fmaf(
                                sh_w_scaled[q_idx][b],
                                ink_load_f32(block_states, m_blk_base + static_cast<int64_t>(b) * H + d, blk_dtype),
                                hv);
                        }
                        hv = fmaf(
                            sh_w_scaled[q_idx][n_blocks],
                            ink_load_f32(hidden, m_h_off + d, hidden_dtype),
                            hv);
                    } else {
                        hv = ink_load_f32(hidden, m_h_off + d, hidden_dtype);
                    }
                    s_h[d] = hv;
                    sq_h = fmaf(hv, hv, sq_h);
                }
                const float tot_sq_h = ink_block_sum(sq_h, sh_warp, tid, kPrePostWarps);
                inv_rms_h = rsqrtf(tot_sq_h * inv_H + eps);
            }

            // Fill s_msg[d] for branch g.
            float sq_m = 0.0f;
            for (int d = tid; d < H; d += kPrePostThreads) {
                float mv = 0.0f;
                for (int b = 0; b < n_prev_blocks; ++b) {
                    mv = fmaf(
                        sh_wp_scaled[g][b],
                        ink_load_f32(prev_blocks, m_pblk_base + static_cast<int64_t>(b) * H + d, prev_blk_dtype),
                        mv);
                }
                mv = fmaf(
                    sh_wp_scaled[g][n_prev_blocks],
                    ink_load_f32(prev_hidden, m_h_off + d, prev_h_dtype),
                    mv);
                s_msg[d] = mv;
                sq_m = fmaf(mv, mv, sq_m);
            }
            const float tot_sq_m = ink_block_sum(sq_m, sh_warp, tid, kPrePostWarps);
            const float inv_rms_m = rsqrtf(tot_sq_m * inv_H + eps);
            __syncthreads();

            // Down projection: s_down[r] = dot(down_w[g, r, :], [rms(h), rms(msg)]).
            const int64_t down_base = static_cast<int64_t>(g) * down_gate_stride;
            for (int r = warp_id; r < gate_rank; r += kPrePostWarps) {
                const int64_t row_off = down_base + static_cast<int64_t>(r) * (2 * H);
                float acc = 0.0f;
                for (int d = lane; d < H; d += kWarpSize) {
                    const float hn = ink_round_dtype(s_h[d] * inv_rms_h, msg_down_dtype);
                    const float mn = ink_round_dtype(s_msg[d] * inv_rms_m, msg_down_dtype);
                    acc = fmaf(hn, ink_load_f32(msg_down_w, row_off + d, msg_down_dtype), acc);
                    acc = fmaf(mn, ink_load_f32(msg_down_w, row_off + H + d, msg_down_dtype), acc);
                }
                acc = ink_warp_sum(acc);
                if (lane == 0) {
                    s_down[r] = acc;
                }
            }
            __syncthreads();

            // Forget/gain gates + (1 - tanh(f)) * h + tanh(g) * msg -> store into s_msg[d].
            const int64_t fg_base = static_cast<int64_t>(g) * fg_gate_stride;
            float sq_out = 0.0f;
            for (int d = tid; d < H; d += kPrePostThreads) {
                const int64_t row_off = fg_base + static_cast<int64_t>(d) * gate_rank;
                float f_acc = 0.0f;
                float g_acc = 0.0f;
                for (int r = 0; r < gate_rank; ++r) {
                    const float dr = s_down[r];
                    f_acc = fmaf(dr, ink_load_f32(msg_forget_w, row_off + r, msg_forget_dtype), f_acc);
                    g_acc = fmaf(dr, ink_load_f32(msg_gain_w, row_off + r, msg_gain_dtype), g_acc);
                }
                const float gated = (1.0f - tanhf(f_acc)) * s_h[d] + tanhf(g_acc) * s_msg[d];
                s_msg[d] = gated;
                sq_out = fmaf(gated, gated, sq_out);
            }
            const float tot_sq_out = ink_block_sum(sq_out, sh_warp, tid, kPrePostWarps);
            const float inv_rms_out = rsqrtf(tot_sq_out * inv_H + eps);
            __syncthreads();

            // Weighted RMSNorm write.
            void* dst = out_ptrs[g];
            const void* nw = norm_ptrs[g];
            const int ndt = norm_dtypes[g];
            for (int d = tid; d < H; d += kPrePostThreads) {
                const float val = s_msg[d] * inv_rms_out * ink_load_f32(nw, d, ndt);
                ink_store_f32(dst, m_h_off + d, val, out_dtype);
            }
            __syncthreads();
        }
        return;
    }

    // Step 3: No messages path (pass 0 or non-loop layers).
    const int n_branches = is_sliding ? 1 : 3;
    void* out_ptrs[3] = {out_q, out_k, out_v};
    const void* norm_ptrs[3] = {
        q_norm_w,
        (k_norm_w != nullptr) ? k_norm_w : q_norm_w,
        (v_norm_w != nullptr) ? v_norm_w : q_norm_w
    };
    const int norm_dtypes[3] = {
        q_norm_dtype,
        (k_norm_w != nullptr) ? k_norm_dtype : q_norm_dtype,
        (v_norm_w != nullptr) ? v_norm_dtype : q_norm_dtype
    };

    for (int g = 0; g < n_branches; ++g) {
        float sq = 0.0f;
        for (int d = tid; d < H; d += kPrePostThreads) {
            float hv = 0.0f;
            if (has_attn_res) {
                for (int b = 0; b < n_blocks; ++b) {
                    hv = fmaf(
                        sh_w_scaled[g][b],
                        ink_load_f32(block_states, m_blk_base + static_cast<int64_t>(b) * H + d, blk_dtype),
                        hv);
                }
                hv = fmaf(
                    sh_w_scaled[g][n_blocks],
                    ink_load_f32(hidden, m_h_off + d, hidden_dtype),
                    hv);
            } else {
                hv = ink_load_f32(hidden, m_h_off + d, hidden_dtype);
            }
            s_h[d] = hv;
            sq = fmaf(hv, hv, sq);
        }
        const float tot_sq = ink_block_sum(sq, sh_warp, tid, kPrePostWarps);
        const float inv_rms = rsqrtf(tot_sq * inv_H + eps);
        __syncthreads();

        void* dst = out_ptrs[g];
        const void* nw = norm_ptrs[g];
        const int ndt = norm_dtypes[g];
        for (int d = tid; d < H; d += kPrePostThreads) {
            const float val = s_h[d] * inv_rms * ink_load_f32(nw, d, ndt);
            ink_store_f32(dst, m_h_off + d, val, out_dtype);
            if (is_sliding) {
                if (out_k != nullptr) {
                    ink_store_f32(out_k, m_h_off + d, val, out_dtype);
                }
                if (out_v != nullptr) {
                    ink_store_f32(out_v, m_h_off + d, val, out_dtype);
                }
            }
        }
        __syncthreads();
    }
}

// ===========================================================================
// Kernel 2: mate_cuda_inkling_bf16_gemv_fused
//   4 warps/CTA, 2 rows/warp = 8 output rows/CTA, vectorized uint4 (8x BF16)
//   for M in [1..8]. Dispatches to cuBLAS at::mm_out for M >= 9.
// ===========================================================================

template <int M_STATIC>
__global__ void __launch_bounds__(kGemvThreads, 4)
inkling_bf16_gemv_vec_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * kGemvWarps + warp_id) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_row1 = (row1 < N);

    const int k8 = K >> 3;
    const uint4* __restrict__ w0_u4 =
        reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(row0) * K);
    const uint4* __restrict__ w1_u4 = has_row1
        ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(row1) * K)
        : nullptr;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if constexpr (M_STATIC == 1) {
        float acc0_b = 0.0f;
        float acc1_b = 0.0f;
        int k = lane;
        for (; k + 32 < k8; k += 64) {
            const uint4 wa0 = ink_ldg_noalloc_u4(w0_u4 + k);
            const uint4 xa0 = x_u4[k];
            const uint4 wa1 = ink_ldg_noalloc_u4(w0_u4 + k + 32);
            const uint4 xa1 = x_u4[k + 32];
            acc0[0] = ink_bf16x2_dot_f32(wa0.x, xa0.x, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.y, xa0.y, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.z, xa0.z, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.w, xa0.w, acc0[0]);
            acc0_b = ink_bf16x2_dot_f32(wa1.x, xa1.x, acc0_b);
            acc0_b = ink_bf16x2_dot_f32(wa1.y, xa1.y, acc0_b);
            acc0_b = ink_bf16x2_dot_f32(wa1.z, xa1.z, acc0_b);
            acc0_b = ink_bf16x2_dot_f32(wa1.w, xa1.w, acc0_b);
            if (has_row1) {
                const uint4 wb0 = ink_ldg_noalloc_u4(w1_u4 + k);
                const uint4 wb1 = ink_ldg_noalloc_u4(w1_u4 + k + 32);
                acc1[0] = ink_bf16x2_dot_f32(wb0.x, xa0.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.y, xa0.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.z, xa0.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.w, xa0.w, acc1[0]);
                acc1_b = ink_bf16x2_dot_f32(wb1.x, xa1.x, acc1_b);
                acc1_b = ink_bf16x2_dot_f32(wb1.y, xa1.y, acc1_b);
                acc1_b = ink_bf16x2_dot_f32(wb1.z, xa1.z, acc1_b);
                acc1_b = ink_bf16x2_dot_f32(wb1.w, xa1.w, acc1_b);
            }
        }
        for (; k < k8; k += 32) {
            const uint4 wa0 = ink_ldg_noalloc_u4(w0_u4 + k);
            const uint4 xa0 = x_u4[k];
            acc0[0] = ink_bf16x2_dot_f32(wa0.x, xa0.x, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.y, xa0.y, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.z, xa0.z, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa0.w, xa0.w, acc0[0]);
            if (has_row1) {
                const uint4 wb0 = ink_ldg_noalloc_u4(w1_u4 + k);
                acc1[0] = ink_bf16x2_dot_f32(wb0.x, xa0.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.y, xa0.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.z, xa0.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.w, xa0.w, acc1[0]);
            }
        }
        acc0[0] += acc0_b;
        acc1[0] += acc1_b;
    } else {
        for (int k = lane; k < k8; k += 32) {
            const uint4 w0 = ink_ldg_noalloc_u4(w0_u4 + k);
            uint4 w1;
            if (has_row1) {
                w1 = ink_ldg_noalloc_u4(w1_u4 + k);
            }
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const uint4 xv = x_u4[static_cast<int64_t>(m) * k8 + k];
                acc0[m] = ink_bf16x2_dot_f32(w0.x, xv.x, acc0[m]);
                acc0[m] = ink_bf16x2_dot_f32(w0.y, xv.y, acc0[m]);
                acc0[m] = ink_bf16x2_dot_f32(w0.z, xv.z, acc0[m]);
                acc0[m] = ink_bf16x2_dot_f32(w0.w, xv.w, acc0[m]);
                if (has_row1) {
                    acc1[m] = ink_bf16x2_dot_f32(w1.x, xv.x, acc1[m]);
                    acc1[m] = ink_bf16x2_dot_f32(w1.y, xv.y, acc1[m]);
                    acc1[m] = ink_bf16x2_dot_f32(w1.z, xv.z, acc1[m]);
                    acc1[m] = ink_bf16x2_dot_f32(w1.w, xv.w, acc1[m]);
                }
            }
        }
    }

    const float b0 = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row0, bias_dtype) : 0.0f;
    const float b1 = (bias_ptr != nullptr && has_row1 && lane == 0) ? ink_load_f32(bias_ptr, row1, bias_dtype) : 0.0f;

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float s0 = ink_warp_sum(acc0[m]);
        const float s1 = has_row1 ? ink_warp_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row0] = __float2bfloat16(s0 + b0);
            if (has_row1) {
                out_bf16[static_cast<int64_t>(m) * N + row1] = __float2bfloat16(s1 + b1);
            }
        }
    }
}

__global__ void inkling_bf16_gemv_scalar_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int N,
    int K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * kGemvWarps + warp_id) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_row1 = (row1 < N);

    const __nv_bfloat16* __restrict__ w0 = w_bf16 + static_cast<int64_t>(row0) * K;
    const __nv_bfloat16* __restrict__ w1 = has_row1 ? (w_bf16 + static_cast<int64_t>(row1) * K) : nullptr;
    const float b0 = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row0, bias_dtype) : 0.0f;
    const float b1 = (bias_ptr != nullptr && has_row1 && lane == 0) ? ink_load_f32(bias_ptr, row1, bias_dtype) : 0.0f;

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* __restrict__ xm = x_bf16 + static_cast<int64_t>(m) * K;
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (int k = lane; k < K; k += kWarpSize) {
            const float xv = __bfloat162float(xm[k]);
            a0 = fmaf(__bfloat162float(w0[k]), xv, a0);
            if (has_row1) {
                a1 = fmaf(__bfloat162float(w1[k]), xv, a1);
            }
        }
        const float s0 = ink_warp_sum(a0);
        const float s1 = has_row1 ? ink_warp_sum(a1) : 0.0f;
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row0] = __float2bfloat16(s0 + b0);
            if (has_row1) {
                out_bf16[static_cast<int64_t>(m) * N + row1] = __float2bfloat16(s1 + b1);
            }
        }
    }
}

// ===========================================================================
// Kernel 3: mate_cuda_inkling_qkv_sconv_clip_write
//   Grid: (H_q + 2 * H_kv, M), Block: 32 (1 warp per head per token).
// ===========================================================================

__global__ void inkling_qkv_sconv_clip_write_kernel(
    const void* __restrict__ q_raw,
    int q_dtype,
    const void* __restrict__ k_raw,
    int k_dtype,
    const void* __restrict__ v_raw,
    int v_dtype,
    const void* __restrict__ rel_raw,
    int rel_dtype,
    const void* __restrict__ q_clip_scale,
    int q_clip_dtype,
    const void* __restrict__ rel_clip_scale,
    int rel_clip_dtype,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    const void* __restrict__ k_dyn_w,
    int k_dyn_dtype,
    const void* __restrict__ v_dyn_w,
    int v_dyn_dtype,
    float* __restrict__ k_conv_buf,
    float* __restrict__ v_conv_buf,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int cache_dtype,
    void* __restrict__ k_scales,
    void* __restrict__ v_scales,
    int scale_dtype,
    bool scale_per_group32,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    void* __restrict__ q_out,
    void* __restrict__ rel_out,
    int M,
    int H_q,
    int H_kv,
    int D,
    int d_rel,
    int K_conv,
    int conv_cap,
    int64_t cache_len,
    int kv_mode,
    bool is_sliding,
    bool is_ring_cache,
    bool update_cache,
    bool write_conv_inline,
    bool use_r4_fwht,
    float qk_clip_thresh,
    float rel_clip_thresh,
    int log_n_floor,
    float log_alpha,
    float eps) {
    const int work_id = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t pos_m = ink_load_index(pos_ids, m, is_pos_i64);

    // Branch A: Q and Rel ScaledL2Clip (+ LogScale on full layers).
    if (work_id < H_q) {
        const int h = work_id;
        float tau = 1.0f;
        if (!is_sliding) {
            const float ratio = fmaxf(static_cast<float>(pos_m + 1) / static_cast<float>(log_n_floor), 1.0f);
            tau = 1.0f + log_alpha * logf(ratio);
        }

        // Q ScaledL2Clip + LogScale
        const int64_t q_base = (static_cast<int64_t>(m) * H_q + h) * D;
        const int64_t q_sc_base = static_cast<int64_t>(h) * D;
        float q_sq = 0.0f;
        for (int d = lane; d < D; d += kWarpSize) {
            const float v = ink_load_f32(q_raw, q_base + d, q_dtype) *
                            ink_load_f32(q_clip_scale, q_sc_base + d, q_clip_dtype);
            q_sq = fmaf(v, v, q_sq);
        }
        const float q_norm = sqrtf(ink_warp_sum(q_sq));
        const float q_mult = fminf(qk_clip_thresh / (q_norm + 1e-6f), 1.0f);
        for (int d = lane; d < D; d += kWarpSize) {
            const float v = ink_load_f32(q_raw, q_base + d, q_dtype) *
                            ink_load_f32(q_clip_scale, q_sc_base + d, q_clip_dtype);
            const float clipped = ink_round_dtype(v * q_mult, q_dtype);
            ink_store_f32(q_out, q_base + d, clipped * tau, q_dtype);
        }

        // Rel ScaledL2Clip + LogScale
        const int64_t r_base = (static_cast<int64_t>(m) * H_q + h) * d_rel;
        const int64_t r_sc_base = static_cast<int64_t>(h) * d_rel;
        float r_sq = 0.0f;
        for (int r = lane; r < d_rel; r += kWarpSize) {
            const float v = ink_load_f32(rel_raw, r_base + r, rel_dtype) *
                            ink_load_f32(rel_clip_scale, r_sc_base + r, rel_clip_dtype);
            r_sq = fmaf(v, v, r_sq);
        }
        const float r_norm = sqrtf(ink_warp_sum(r_sq));
        const float r_mult = fminf(rel_clip_thresh / (r_norm + 1e-6f), 1.0f);
        for (int r = lane; r < d_rel; r += kWarpSize) {
            const float v = ink_load_f32(rel_raw, r_base + r, rel_dtype) *
                            ink_load_f32(rel_clip_scale, r_sc_base + r, rel_clip_dtype);
            const float clipped = ink_round_dtype(v * r_mult, rel_dtype);
            ink_store_f32(rel_out, r_base + r, clipped * tau, rel_dtype);
        }
        return;
    }

    // Branch B: K or V head -> 4-tap static/dynamic sconv + L2Clip (K) / RMSNorm (V) + KV cache write.
    const bool is_v = (work_id >= H_q + H_kv);
    const int h_kv = is_v ? (work_id - H_q - H_kv) : (work_id - H_q);
    if (h_kv >= H_kv) return;

    const void* kv_raw = is_v ? v_raw : k_raw;
    const int kv_dtype = is_v ? v_dtype : k_dtype;
    const float* sconv_w = is_v ? v_sconv_w : k_sconv_w;
    const void* dyn_w = is_v ? v_dyn_w : k_dyn_w;
    const int dyn_dtype = is_v ? v_dyn_dtype : k_dyn_dtype;
    float* conv_buf = is_v ? v_conv_buf : k_conv_buf;
    void* kv_cache = is_v ? v_cache : k_cache;
    void* kv_scales = is_v ? v_scales : k_scales;
    const bool has_dyn = (dyn_w != nullptr);

    int src_tok[kMaxConvKernel];
    src_tok[0] = m;
    for (int l = 1; l < K_conv; ++l) {
        int s_val = 0;
        if (lane == 0) {
            s_val = ink_find_lag_source(
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m - l);
        }
        src_tok[l] = __shfl_sync(0xFFFFFFFFu, s_val, 0);
    }

    const float out_scale = has_dyn
        ? rsqrtf(static_cast<float>(2 * K_conv + 1))
        : rsqrtf(static_cast<float>(K_conv + 1));

    const int C_kv = H_kv * D;
    const int64_t dyn_base = (static_cast<int64_t>(m) * H_kv + h_kv) * K_conv;

    __shared__ float sh_vec[kMaxHeadDim];
    float sq = 0.0f;

    for (int d = lane; d < D; d += kWarpSize) {
        const int c = h_kv * D + d;
        const float x0 = ink_load_f32(kv_raw, static_cast<int64_t>(m) * C_kv + c, kv_dtype);
        float w0 = sconv_w[static_cast<int64_t>(c) * K_conv + 0];
        if (has_dyn) {
            w0 += ink_load_f32(dyn_w, dyn_base + 0, dyn_dtype);
        }
        float acc = w0 * x0;
        for (int l = 1; l < K_conv; ++l) {
            float xl = 0.0f;
            const int st = src_tok[l];
            if (st >= 0) {
                xl = ink_load_f32(kv_raw, static_cast<int64_t>(st) * C_kv + c, kv_dtype);
            } else if (st == -1) {
                const int64_t p_lag = pos_m - l;
                const int64_t ring_lag = p_lag % static_cast<int64_t>(conv_cap);
                xl = conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * C_kv + c];
            }
            float wl = sconv_w[static_cast<int64_t>(c) * K_conv + l];
            if (has_dyn) {
                wl += ink_load_f32(dyn_w, dyn_base + l, dyn_dtype);
            }
            acc = fmaf(wl, xl, acc);
        }
        const float conv_val = ink_round_dtype((acc + x0) * out_scale, kv_dtype);
        sh_vec[d] = conv_val;
        sq = fmaf(conv_val, conv_val, sq);

        if (write_conv_inline && pos_m >= 0) {
            const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
            conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * C_kv + c] = x0;
        }
    }

    const float tot_sq = ink_warp_sum(sq);
    const float mult = is_v
        ? rsqrtf(tot_sq / static_cast<float>(D) + eps)
        : fminf(qk_clip_thresh / (sqrtf(tot_sq) + 1e-6f), 1.0f);

    for (int d = lane; d < D; d += kWarpSize) {
        sh_vec[d] = ink_round_dtype(sh_vec[d] * mult, kv_dtype);
    }
    __syncwarp();

    if (!update_cache || pos_m < 0) return;

    const int64_t write_pos = is_ring_cache ? (pos_m % cache_len) : pos_m;
    const int64_t token_head_idx = (slot_m * H_kv + h_kv) * cache_len + write_pos;

    if (kv_mode == KV_MODE_UNCOMPRESSED) {
        const int64_t dst_base = token_head_idx * D;
        for (int d = lane; d < D; d += kWarpSize) {
            ink_store_f32(kv_cache, dst_base + d, sh_vec[d], cache_dtype);
        }
    } else if (kv_mode == KV_MODE_FP8_E4M3) {
        uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(kv_cache) + token_head_idx * D;
        if (kv_scales == nullptr) {
            for (int d = lane; d < D; d += kWarpSize) {
                dst_u8[d] = ink_f32_to_fp8_e4m3fn(sh_vec[d]);
            }
        } else if (scale_per_group32) {
            const int n_groups = D >> 5;
            const int64_t sc_base = token_head_idx * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const float x = sh_vec[g * 32 + lane];
                const float amax = ink_warp_max(fabsf(x));
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv_sc = (amax > 1e-8f) ? (448.0f / amax) : 0.0f;
                if (lane == 0) {
                    ink_store_f32(kv_scales, sc_base + g, sc, scale_dtype);
                }
                dst_u8[g * 32 + lane] = ink_f32_to_fp8_e4m3fn(x * inv_sc);
            }
        } else {
            float local_amax = 0.0f;
            for (int d = lane; d < D; d += kWarpSize) {
                local_amax = fmaxf(local_amax, fabsf(sh_vec[d]));
            }
            const float amax = ink_warp_max(local_amax);
            const float sc = (amax > 1e-8f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sc = (amax > 1e-8f) ? (448.0f / amax) : 0.0f;
            if (lane == 0) {
                ink_store_f32(kv_scales, token_head_idx, sc, scale_dtype);
            }
            for (int d = lane; d < D; d += kWarpSize) {
                dst_u8[d] = ink_f32_to_fp8_e4m3fn(sh_vec[d] * inv_sc);
            }
        }
    } else if (kv_mode == KV_MODE_R4KV_4BIT) {
        if (use_r4_fwht) {
            ink_fwht_warp_smem(sh_vec, D, lane);
        }
        uint8_t* dst_packed = reinterpret_cast<uint8_t*>(kv_cache) + token_head_idx * (D >> 1);
        const int n_groups = D >> 5;
        void* dst_scales = (scale_dtype == 0)
            ? static_cast<void*>(reinterpret_cast<float*>(kv_scales) + token_head_idx * n_groups)
            : (scale_dtype == 1)
                ? static_cast<void*>(reinterpret_cast<__half*>(kv_scales) + token_head_idx * n_groups)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(kv_scales) + token_head_idx * n_groups);
        ink_r4_pack_warp(sh_vec, dst_packed, dst_scales, scale_dtype, D, lane);
    }
}

// ===========================================================================
// Kernel 4: mate_cuda_inkling_splitk_attn_gate
//   Split-K FlashDecoding with on-the-fly relative position bias,
//   exact per-token sink logit, BF16/FP8/R4KV KV, and fused sigmoid gate.
// ===========================================================================

__device__ __forceinline__ float ink_compute_rel_bias_warp(
    const float* __restrict__ sh_rel,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    int d_rel,
    int rel_extent,
    int64_t dist,
    int lane) {
    if (dist < 0 || dist >= rel_extent) {
        return 0.0f;
    }
    float partial = 0.0f;
    for (int r = lane; r < d_rel; r += kWarpSize) {
        const int64_t t_idx = rel_table_transposed
            ? (dist * static_cast<int64_t>(d_rel) + r)
            : (static_cast<int64_t>(r) * rel_extent + dist);
        partial = fmaf(sh_rel[r], ink_load_f32(rel_table, t_idx, rel_table_dtype), partial);
    }
    return ink_warp_sum(partial);
}

__device__ __forceinline__ float ink_decode_kv_elem(
    const void* __restrict__ cache,
    int cache_dtype,
    const void* __restrict__ scales,
    int scale_dtype,
    bool scale_per_group32,
    int kv_mode,
    int64_t token_head_idx,
    int D,
    int d) {
    if (kv_mode == KV_MODE_UNCOMPRESSED) {
        return ink_load_f32(cache, token_head_idx * D + d, cache_dtype);
    }
    if (kv_mode == KV_MODE_FP8_E4M3) {
        const uint8_t b = reinterpret_cast<const uint8_t*>(cache)[token_head_idx * D + d];
        float v = ink_fp8_e4m3fn_to_f32(b);
        if (scales != nullptr) {
            const int64_t sc_idx = scale_per_group32
                ? (token_head_idx * (D >> 5) + (d >> 5))
                : token_head_idx;
            v *= ink_load_f32(scales, sc_idx, scale_dtype);
        }
        return v;
    }
    // KV_MODE_R4KV_4BIT
    const uint8_t packed = reinterpret_cast<const uint8_t*>(cache)[token_head_idx * (D >> 1) + (d >> 1)];
    const uint32_t nib = (d & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
    const float q_val = static_cast<float>(static_cast<int>(nib) - 8);
    const float sc = ink_load_f32(scales, token_head_idx * (D >> 5) + (d >> 5), scale_dtype);
    return q_val * sc;
}

__global__ void inkling_splitk_attn_gate_kernel(
    const void* __restrict__ q_ptr,
    int q_dtype,
    const void* __restrict__ rel_states,
    int rel_dtype,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    const void* __restrict__ sinks,
    int sink_dtype,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    int cache_dtype,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    int scale_dtype,
    bool scale_per_group32,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    void* __restrict__ final_out,
    int out_dtype,
    int M,
    int H_q,
    int H_kv,
    int D,
    int d_rel,
    int rel_extent,
    int64_t cache_len,
    int64_t sliding_window,
    int kv_mode,
    bool is_ring_cache,
    bool use_r4_fwht,
    float attn_scale,
    int S) {
    const int s = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.z);
    if (s >= S || h >= H_q || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int num_kv_groups = H_q / H_kv;
    const int h_kv = h / num_kv_groups;

    __shared__ float sh_q[kMaxHeadDim];
    __shared__ float sh_rel[kMaxRelDim];
    __shared__ float sh_warp_m[kAttnWarps];
    __shared__ float sh_warp_l[kAttnWarps];
    __shared__ float sh_warp_o[kAttnWarps][kMaxHeadDim];

    const int64_t q_base = (static_cast<int64_t>(m) * H_q + h) * D;
    for (int d = tid; d < D; d += kAttnThreads) {
        sh_q[d] = ink_load_f32(q_ptr, q_base + d, q_dtype);
    }
    const int64_t r_base = (static_cast<int64_t>(m) * H_q + h) * d_rel;
    for (int r = tid; r < d_rel; r += kAttnThreads) {
        sh_rel[r] = ink_load_f32(rel_states, r_base + r, rel_dtype);
    }
    __syncthreads();

    if (kv_mode == KV_MODE_R4KV_4BIT && use_r4_fwht && warp_id == 0) {
        ink_fwht_warp_smem(sh_q, D, lane);
    }
    __syncthreads();

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t q_pos = ink_load_index(pos_ids, m, is_pos_i64);
    const int64_t p_start = (sliding_window > 0 && (q_pos - sliding_window + 1) > 0)
        ? (q_pos - sliding_window + 1)
        : 0;
    const int64_t p_end = (q_pos >= 0) ? (q_pos + 1) : 0;
    const int64_t kv_len = (p_end > p_start) ? (p_end - p_start) : 0;

    const int64_t chunk = (kv_len + S - 1) / S;
    const int64_t p0 = p_start + static_cast<int64_t>(s) * chunk;
    const int64_t p1 = (p0 + chunk < p_end) ? (p0 + chunk) : p_end;

    const int64_t slot_head_base = (slot_m * H_kv + h_kv) * cache_len;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    if (D == 128) {
        // Specialized register-resident D=128 path (4 elements/lane across 32 lanes).
        const int d0 = lane * 4;
        const float q0 = sh_q[d0 + 0];
        const float q1 = sh_q[d0 + 1];
        const float q2 = sh_q[d0 + 2];
        const float q3 = sh_q[d0 + 3];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int64_t p = p0 + warp_id; p < p1; p += kAttnWarps) {
            const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
            const int64_t th_idx = slot_head_base + cache_idx;

            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            if (kv_mode == KV_MODE_UNCOMPRESSED && cache_dtype == 2) {
                const uint2 kr = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __nv_bfloat16*>(k_cache) + th_idx * 128 + d0);
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
                k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
                const uint2 vr = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __nv_bfloat16*>(v_cache) + th_idx * 128 + d0);
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
                v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
            } else if (kv_mode == KV_MODE_FP8_E4M3) {
                const uint32_t kr = *reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(k_cache) + th_idx * 128 + d0);
                const uint32_t vr = *reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(v_cache) + th_idx * 128 + d0);
                float ksc = 1.0f;
                float vsc = 1.0f;
                if (k_scales != nullptr) {
                    const int64_t sc_idx = scale_per_group32 ? (th_idx * 4 + (d0 >> 5)) : th_idx;
                    ksc = ink_load_f32(k_scales, sc_idx, scale_dtype);
                }
                if (v_scales != nullptr) {
                    const int64_t sc_idx = scale_per_group32 ? (th_idx * 4 + (d0 >> 5)) : th_idx;
                    vsc = ink_load_f32(v_scales, sc_idx, scale_dtype);
                }
                k0 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>(kr & 0xFFu)) * ksc;
                k1 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((kr >> 8) & 0xFFu)) * ksc;
                k2 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((kr >> 16) & 0xFFu)) * ksc;
                k3 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((kr >> 24) & 0xFFu)) * ksc;
                v0 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>(vr & 0xFFu)) * vsc;
                v1 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((vr >> 8) & 0xFFu)) * vsc;
                v2 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((vr >> 16) & 0xFFu)) * vsc;
                v3 = ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((vr >> 24) & 0xFFu)) * vsc;
            } else if (kv_mode == KV_MODE_R4KV_4BIT) {
                const uint16_t kp = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(k_cache) + th_idx * 64 + (d0 >> 1));
                const uint16_t vp = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(v_cache) + th_idx * 64 + (d0 >> 1));
                const int64_t sc_idx = th_idx * 4 + (d0 >> 5);
                const float ksc = ink_load_f32(k_scales, sc_idx, scale_dtype);
                const float vsc = ink_load_f32(v_scales, sc_idx, scale_dtype);
                k0 = static_cast<float>(static_cast<int>(kp & 0xFu) - 8) * ksc;
                k1 = static_cast<float>(static_cast<int>((kp >> 4) & 0xFu) - 8) * ksc;
                k2 = static_cast<float>(static_cast<int>((kp >> 8) & 0xFu) - 8) * ksc;
                k3 = static_cast<float>(static_cast<int>((kp >> 12) & 0xFu) - 8) * ksc;
                v0 = static_cast<float>(static_cast<int>(vp & 0xFu) - 8) * vsc;
                v1 = static_cast<float>(static_cast<int>((vp >> 4) & 0xFu) - 8) * vsc;
                v2 = static_cast<float>(static_cast<int>((vp >> 8) & 0xFu) - 8) * vsc;
                v3 = static_cast<float>(static_cast<int>((vp >> 12) & 0xFu) - 8) * vsc;
            } else {
                k0 = ink_decode_kv_elem(k_cache, cache_dtype, k_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 0);
                k1 = ink_decode_kv_elem(k_cache, cache_dtype, k_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 1);
                k2 = ink_decode_kv_elem(k_cache, cache_dtype, k_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 2);
                k3 = ink_decode_kv_elem(k_cache, cache_dtype, k_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 3);
                v0 = ink_decode_kv_elem(v_cache, cache_dtype, v_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 0);
                v1 = ink_decode_kv_elem(v_cache, cache_dtype, v_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 1);
                v2 = ink_decode_kv_elem(v_cache, cache_dtype, v_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 2);
                v3 = ink_decode_kv_elem(v_cache, cache_dtype, v_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, 128, d0 + 3);
            }

            const float qk = ink_warp_sum(
                fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * attn_scale;
            const float rb = ink_compute_rel_bias_warp(
                sh_rel, rel_table, rel_table_dtype, rel_table_transposed,
                d_rel, rel_extent, q_pos - p, lane);
            const float score = qk + rb;

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p_wt = expf(score - m_new);
            l_w = l_w * alpha + p_wt;
            a0 = fmaf(p_wt, v0, a0 * alpha);
            a1 = fmaf(p_wt, v1, a1 * alpha);
            a2 = fmaf(p_wt, v2, a2 * alpha);
            a3 = fmaf(p_wt, v3, a3 * alpha);
            m_w = m_new;
        }

        sh_warp_o[warp_id][d0 + 0] = a0;
        sh_warp_o[warp_id][d0 + 1] = a1;
        sh_warp_o[warp_id][d0 + 2] = a2;
        sh_warp_o[warp_id][d0 + 3] = a3;
    } else {
        // General D <= 256 path.
        for (int d = lane; d < D; d += kWarpSize) {
            sh_warp_o[warp_id][d] = 0.0f;
        }
        for (int64_t p = p0 + warp_id; p < p1; p += kAttnWarps) {
            const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
            const int64_t th_idx = slot_head_base + cache_idx;
            float dot = 0.0f;
            for (int d = lane; d < D; d += kWarpSize) {
                const float kv = ink_decode_kv_elem(
                    k_cache, cache_dtype, k_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, D, d);
                dot = fmaf(sh_q[d], kv, dot);
            }
            const float qk = ink_warp_sum(dot) * attn_scale;
            const float rb = ink_compute_rel_bias_warp(
                sh_rel, rel_table, rel_table_dtype, rel_table_transposed,
                d_rel, rel_extent, q_pos - p, lane);
            const float score = qk + rb;

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p_wt = expf(score - m_new);
            l_w = l_w * alpha + p_wt;
            for (int d = lane; d < D; d += kWarpSize) {
                const float vv = ink_decode_kv_elem(
                    v_cache, cache_dtype, v_scales, scale_dtype, scale_per_group32, kv_mode, th_idx, D, d);
                sh_warp_o[warp_id][d] = fmaf(p_wt, vv, sh_warp_o[warp_id][d] * alpha);
            }
            m_w = m_new;
        }
    }

    if (lane == 0) {
        sh_warp_m[warp_id] = m_w;
        sh_warp_l[warp_id] = l_w;
    }
    __syncthreads();

    // Merge the 4 warps in this split.
    float m_blk = -FLT_MAX;
    for (int w = 0; w < kAttnWarps; ++w) {
        if (sh_warp_l[w] > 0.0f) {
            m_blk = fmaxf(m_blk, sh_warp_m[w]);
        }
    }
    float w_scale[kAttnWarps];
    float l_blk = 0.0f;
    for (int w = 0; w < kAttnWarps; ++w) {
        if (sh_warp_l[w] > 0.0f) {
            const float sc = expf(sh_warp_m[w] - m_blk);
            w_scale[w] = sc;
            l_blk += sh_warp_l[w] * sc;
        } else {
            w_scale[w] = 0.0f;
        }
    }

    if (S > 1) {
        const int64_t part_idx = (static_cast<int64_t>(m) * H_q + h) * S + s;
        if (tid == 0) {
            partial_m[part_idx] = m_blk;
            partial_l[part_idx] = l_blk;
        }
        float* dst_o = partial_out + part_idx * D;
        for (int d = tid; d < D; d += kAttnThreads) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                acc = fmaf(w_scale[w], sh_warp_o[w][d], acc);
            }
            dst_o[d] = acc;
        }
        return;
    }

    // S == 1 fused epilogue: exact sink merge + optional inverse FWHT + sigmoid gate.
    const float sink = ink_load_f32(sinks, static_cast<int64_t>(m) * H_q + h, sink_dtype);
    const float m_tot = (l_blk > 0.0f) ? fmaxf(sink, m_blk) : sink;
    const float sink_wt = expf(sink - m_tot);
    const float blk_wt = (l_blk > 0.0f) ? expf(m_blk - m_tot) : 0.0f;
    const float l_tot = sink_wt + l_blk * blk_wt;
    const float inv_l = blk_wt / fmaxf(l_tot, 1e-12f);

    for (int d = tid; d < D; d += kAttnThreads) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            acc = fmaf(w_scale[w], sh_warp_o[w][d], acc);
        }
        sh_q[d] = acc * inv_l;
    }
    __syncthreads();

    if (kv_mode == KV_MODE_R4KV_4BIT && use_r4_fwht && warp_id == 0) {
        ink_fwht_warp_smem(sh_q, D, lane);
    }
    __syncthreads();

    const int64_t out_base = (static_cast<int64_t>(m) * H_q + h) * D;
    for (int d = tid; d < D; d += kAttnThreads) {
        float val = sh_q[d];
        if (gate_attn != nullptr) {
            val *= ink_sigmoid(ink_load_f32(gate_attn, out_base + d, gate_dtype));
        }
        ink_store_f32(final_out, out_base + d, val, out_dtype);
    }
}

__global__ void inkling_splitk_reduce_gate_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const void* __restrict__ sinks,
    int sink_dtype,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    void* __restrict__ final_out,
    int out_dtype,
    int M,
    int H_q,
    int D,
    int S,
    bool do_inv_fwht) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (h >= H_q || m >= M) return;

    const int64_t mh_idx = static_cast<int64_t>(m) * H_q + h;
    const int64_t part_base = mh_idx * S;
    const float sink = ink_load_f32(sinks, mh_idx, sink_dtype);

    float m_tot = sink;
    for (int s = lane; s < S; s += kWarpSize) {
        const float ls = partial_l[part_base + s];
        if (ls > 0.0f) {
            m_tot = fmaxf(m_tot, partial_m[part_base + s]);
        }
    }
    m_tot = ink_warp_max(m_tot);

    float l_sum = 0.0f;
    for (int s = lane; s < S; s += kWarpSize) {
        const float ls = partial_l[part_base + s];
        if (ls > 0.0f) {
            l_sum += ls * expf(partial_m[part_base + s] - m_tot);
        }
    }
    const float l_tot = expf(sink - m_tot) + ink_warp_sum(l_sum);
    const float inv_l = 1.0f / fmaxf(l_tot, 1e-12f);

    __shared__ float sh_out[kMaxHeadDim];
    for (int d = lane; d < D; d += kWarpSize) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float ls = partial_l[part_base + s];
            if (ls > 0.0f) {
                const float sc = expf(partial_m[part_base + s] - m_tot);
                acc = fmaf(sc, partial_out[(part_base + s) * D + d], acc);
            }
        }
        sh_out[d] = acc * inv_l;
    }
    __syncwarp();

    if (do_inv_fwht) {
        ink_fwht_warp_smem(sh_out, D, lane);
    }

    const int64_t out_base = mh_idx * D;
    for (int d = lane; d < D; d += kWarpSize) {
        float val = sh_out[d];
        if (gate_attn != nullptr) {
            val *= ink_sigmoid(ink_load_f32(gate_attn, out_base + d, gate_dtype));
        }
        ink_store_f32(final_out, out_base + d, val, out_dtype);
    }
}

// ===========================================================================
// Kernel 5: mate_cuda_inkling_post_attn_mlp_pre
//   Fuses post_attn_sconv + ring update + is_block_boundary residual/block write
//   + mlp_input BlockAttentionResidual + optional mlp_message_gate + mlp_norm.
// ===========================================================================

__global__ void inkling_post_attn_mlp_pre_kernel(
    const void* __restrict__ attn_out,
    int attn_dtype,
    const void* __restrict__ block_residual,
    int res_in_dtype,
    void* __restrict__ block_states,
    int blk_dtype,
    int blk_cap,
    int n_blocks,
    const float* __restrict__ sconv_w,
    float* __restrict__ conv_buf,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    const void* __restrict__ mlp_res_q,
    int mlp_q_dtype,
    const void* __restrict__ post_attn_norm_w,
    int norm_dtype,
    bool is_block_boundary,
    bool write_conv_inline,
    bool has_mlp_msg,
    const void* __restrict__ mlp_msg,
    int mlp_msg_dtype,
    const void* __restrict__ mlp_down_w,
    int mlp_down_dtype,
    const void* __restrict__ mlp_forget_w,
    int mlp_forget_dtype,
    const void* __restrict__ mlp_gain_w,
    int mlp_gain_dtype,
    int gate_rank,
    float eps,
    void* __restrict__ out_mlp_in,
    int out_dtype,
    float* __restrict__ out_residual,
    int M,
    int H,
    int K_conv,
    int conv_cap) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_sqrt_H = rsqrtf(static_cast<float>(H));
    const float conv_out_scale = rsqrtf(static_cast<float>(K_conv + 1));

    extern __shared__ float dyn_smem[];
    float* s_h = dyn_smem;
    float* s_msg = has_mlp_msg ? (dyn_smem + H) : nullptr;
    float* s_down = has_mlp_msg ? (dyn_smem + 2 * H) : nullptr;

    __shared__ float sh_warp[kPrePostWarps];
    __shared__ int sh_src_tok[kMaxConvKernel];
    __shared__ float sh_inv_rms[kMaxAttnResBlocks];
    __shared__ float sh_scores[kMaxAttnResBlocks];
    __shared__ float sh_w_scaled[kMaxAttnResBlocks];

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t pos_m = ink_load_index(pos_ids, m, is_pos_i64);

    if (tid == 0) {
        sh_src_tok[0] = m;
        for (int l = 1; l < K_conv; ++l) {
            sh_src_tok[l] = ink_find_lag_source(
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m - l);
        }
    }
    __syncthreads();

    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;

    // Step 1: post_attention_convolution + exact is_block_boundary residual + optional block_states write.
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float x0 = ink_load_f32(attn_out, m_h_off + d, attn_dtype);
        float acc = sconv_w[static_cast<int64_t>(d) * K_conv + 0] * x0;
        for (int l = 1; l < K_conv; ++l) {
            float xl = 0.0f;
            const int st = sh_src_tok[l];
            if (st >= 0) {
                xl = ink_load_f32(attn_out, static_cast<int64_t>(st) * H + d, attn_dtype);
            } else if (st == -1) {
                const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                xl = conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H + d];
            }
            acc = fmaf(sconv_w[static_cast<int64_t>(d) * K_conv + l], xl, acc);
        }
        const float conv_val = ink_round_dtype((acc + x0) * conv_out_scale, attn_dtype);
        if (write_conv_inline && pos_m >= 0) {
            const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
            conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * H + d] = x0;
        }

        const float br = ink_load_f32(block_residual, m_h_off + d, res_in_dtype);
        float h_mid = conv_val;
        if (is_block_boundary) {
            if (blk_cap > n_blocks) {
                ink_store_f32(
                    block_states,
                    m_blk_base + static_cast<int64_t>(n_blocks) * H + d,
                    br,
                    blk_dtype);
            }
        } else {
            h_mid = br + conv_val;
        }
        out_residual[m_h_off + d] = h_mid;
        s_h[d] = h_mid;
    }
    __syncthreads();

    // Step 2: mlp_input BlockAttentionResidual over [block_states[0..n_blocks-1], (block_residual if boundary), h_mid].
    const int n_total = n_blocks + (is_block_boundary ? 2 : 1);
    for (int b = 0; b < n_total; ++b) {
        float sq = 0.0f;
        float dot = 0.0f;
        const bool is_h_mid = (b == n_total - 1);
        const bool is_boundary_blk = (is_block_boundary && b == n_blocks);
        const int64_t b_off = m_blk_base + static_cast<int64_t>(b) * H;
        for (int d = tid; d < H; d += kPrePostThreads) {
            float x;
            if (is_h_mid) {
                x = s_h[d];
            } else if (is_boundary_blk) {
                x = ink_load_f32(block_residual, m_h_off + d, res_in_dtype);
            } else {
                x = ink_load_f32(block_states, b_off + d, blk_dtype);
            }
            sq = fmaf(x, x, sq);
            dot = fmaf(x, ink_load_f32(mlp_res_q, d, mlp_q_dtype), dot);
        }
        const float tot_sq = ink_block_sum(sq, sh_warp, tid, kPrePostWarps);
        const float inv_rms = rsqrtf(tot_sq * inv_H + eps);
        const float tot_dot = ink_block_sum(dot, sh_warp, tid, kPrePostWarps);
        if (tid == 0) {
            sh_inv_rms[b] = inv_rms;
            sh_scores[b] = tot_dot * inv_rms * inv_sqrt_H;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -FLT_MAX;
        for (int b = 0; b < n_total; ++b) {
            mx = fmaxf(mx, sh_scores[b]);
        }
        float sum_e = 0.0f;
        for (int b = 0; b < n_total; ++b) {
            const float e = expf(sh_scores[b] - mx);
            sh_w_scaled[b] = e;
            sum_e += e;
        }
        const float inv_se = 1.0f / fmaxf(sum_e, 1e-12f);
        for (int b = 0; b < n_total; ++b) {
            sh_w_scaled[b] = sh_w_scaled[b] * inv_se * sh_inv_rms[b];
        }
    }
    __syncthreads();

    float sq_h = 0.0f;
    for (int d = tid; d < H; d += kPrePostThreads) {
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            acc = fmaf(
                sh_w_scaled[b],
                ink_load_f32(block_states, m_blk_base + static_cast<int64_t>(b) * H + d, blk_dtype),
                acc);
        }
        if (is_block_boundary) {
            acc = fmaf(
                sh_w_scaled[n_blocks],
                ink_load_f32(block_residual, m_h_off + d, res_in_dtype),
                acc);
        }
        acc = fmaf(sh_w_scaled[n_total - 1], s_h[d], acc);
        s_h[d] = acc;
        sq_h = fmaf(acc, acc, sq_h);
    }
    const float tot_sq_h = ink_block_sum(sq_h, sh_warp, tid, kPrePostWarps);
    const float inv_rms_h = rsqrtf(tot_sq_h * inv_H + eps);
    __syncthreads();

    // Step 3: Optional mlp_message_gate.
    float inv_rms_out = inv_rms_h;
    if (has_mlp_msg) {
        float sq_m = 0.0f;
        for (int d = tid; d < H; d += kPrePostThreads) {
            const float mv = ink_load_f32(mlp_msg, m_h_off + d, mlp_msg_dtype);
            s_msg[d] = mv;
            sq_m = fmaf(mv, mv, sq_m);
        }
        const float tot_sq_m = ink_block_sum(sq_m, sh_warp, tid, kPrePostWarps);
        const float inv_rms_m = rsqrtf(tot_sq_m * inv_H + eps);
        __syncthreads();

        for (int r = warp_id; r < gate_rank; r += kPrePostWarps) {
            const int64_t row_off = static_cast<int64_t>(r) * (2 * H);
            float acc = 0.0f;
            for (int d = lane; d < H; d += kWarpSize) {
                const float hn = ink_round_dtype(s_h[d] * inv_rms_h, mlp_down_dtype);
                const float mn = ink_round_dtype(s_msg[d] * inv_rms_m, mlp_down_dtype);
                acc = fmaf(hn, ink_load_f32(mlp_down_w, row_off + d, mlp_down_dtype), acc);
                acc = fmaf(mn, ink_load_f32(mlp_down_w, row_off + H + d, mlp_down_dtype), acc);
            }
            acc = ink_warp_sum(acc);
            if (lane == 0) {
                s_down[r] = acc;
            }
        }
        __syncthreads();

        float sq_out = 0.0f;
        for (int d = tid; d < H; d += kPrePostThreads) {
            const int64_t row_off = static_cast<int64_t>(d) * gate_rank;
            float f_acc = 0.0f;
            float g_acc = 0.0f;
            for (int r = 0; r < gate_rank; ++r) {
                const float dr = s_down[r];
                f_acc = fmaf(dr, ink_load_f32(mlp_forget_w, row_off + r, mlp_forget_dtype), f_acc);
                g_acc = fmaf(dr, ink_load_f32(mlp_gain_w, row_off + r, mlp_gain_dtype), g_acc);
            }
            const float gated = (1.0f - tanhf(f_acc)) * s_h[d] + tanhf(g_acc) * s_msg[d];
            s_h[d] = gated;
            sq_out = fmaf(gated, gated, sq_out);
        }
        const float tot_sq_out = ink_block_sum(sq_out, sh_warp, tid, kPrePostWarps);
        inv_rms_out = rsqrtf(tot_sq_out * inv_H + eps);
        __syncthreads();
    }

    // Step 4: post_attn_norm write.
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float val = s_h[d] * inv_rms_out * ink_load_f32(post_attn_norm_w, d, norm_dtype);
        ink_store_f32(out_mlp_in, m_h_off + d, val, out_dtype);
    }
}

// ===========================================================================
// Kernel 6: mate_cuda_inkling_post_mlp_res
//   Fuses post_mlp_convolution + ring update + residual addition.
// ===========================================================================

__global__ void inkling_post_mlp_res_kernel(
    const void* __restrict__ mlp_out,
    int mlp_dtype,
    const void* __restrict__ residual,
    int res_dtype,
    const float* __restrict__ sconv_w,
    float* __restrict__ conv_buf,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    void* __restrict__ out_ptr,
    int out_dtype,
    int M,
    int H,
    int K_conv,
    int conv_cap,
    bool write_conv_inline) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t pos_m = ink_load_index(pos_ids, m, is_pos_i64);

    __shared__ int sh_src_tok[kMaxConvKernel];
    if (threadIdx.x == 0) {
        sh_src_tok[0] = m;
        for (int l = 1; l < K_conv; ++l) {
            sh_src_tok[l] = ink_find_lag_source(
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m - l);
        }
    }
    __syncthreads();

    if (d >= H) return;

    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const float x0 = ink_load_f32(mlp_out, m_h_off + d, mlp_dtype);
    float acc = sconv_w[static_cast<int64_t>(d) * K_conv + 0] * x0;
    for (int l = 1; l < K_conv; ++l) {
        float xl = 0.0f;
        const int st = sh_src_tok[l];
        if (st >= 0) {
            xl = ink_load_f32(mlp_out, static_cast<int64_t>(st) * H + d, mlp_dtype);
        } else if (st == -1) {
            const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
            xl = conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H + d];
        }
        acc = fmaf(sconv_w[static_cast<int64_t>(d) * K_conv + l], xl, acc);
    }
    const float out_scale = rsqrtf(static_cast<float>(K_conv + 1));
    const float conv_val = ink_round_dtype((acc + x0) * out_scale, mlp_dtype);

    if (write_conv_inline && pos_m >= 0) {
        const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
        conv_buf[(slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * H + d] = x0;
    }

    const float res_val = ink_load_f32(residual, m_h_off + d, res_dtype);
    ink_store_f32(out_ptr, m_h_off + d, res_val + conv_val, out_dtype);
}

}  // namespace

// ===========================================================================
// Host entry points (CUDA-Graph-safe, zero host syncs)
// ===========================================================================

std::vector<torch::Tensor> mate_cuda_inkling_pre_attn_fused(
    torch::Tensor hidden,
    torch::Tensor block_states,
    int64_t n_blocks,
    c10::optional<torch::Tensor> attn_res_query_opt,
    torch::Tensor q_norm_w,
    c10::optional<torch::Tensor> k_norm_w_opt,
    c10::optional<torch::Tensor> v_norm_w_opt,
    bool is_sliding,
    c10::optional<torch::Tensor> prev_blocks_opt,
    int64_t n_prev_blocks,
    c10::optional<torch::Tensor> prev_hidden_opt,
    c10::optional<torch::Tensor> message_query_opt,
    c10::optional<torch::Tensor> msg_down_w_opt,
    c10::optional<torch::Tensor> msg_forget_w_opt,
    c10::optional<torch::Tensor> msg_gain_w_opt,
    double rms_norm_eps,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> out_q_opt,
    c10::optional<torch::Tensor> out_k_opt,
    c10::optional<torch::Tensor> out_v_opt,
    c10::optional<torch::Tensor> out_mlp_msg_opt) {
    TORCH_CHECK(hidden.is_cuda() && block_states.is_cuda() && q_norm_w.is_cuda(),
                "mate_cuda_inkling_pre_attn_fused requires CUDA tensors");
    TORCH_CHECK(hidden.dim() == 2, "hidden must have shape [M, H]");
    TORCH_CHECK(block_states.dim() == 3, "block_states must have shape [M, cap_blk, H]");

    const int64_t M = hidden.size(0);
    const int64_t H = hidden.size(1);
    const int64_t blk_cap = block_states.size(1);
    TORCH_CHECK(block_states.size(0) == M && block_states.size(2) == H, "block_states shape mismatch");
    const int64_t eff_n_blocks = (n_blocks < 0) ? blk_cap : n_blocks;
    TORCH_CHECK(eff_n_blocks >= 0 && eff_n_blocks <= blk_cap, "n_blocks out of range");
    TORCH_CHECK(eff_n_blocks + 1 <= kMaxAttnResBlocks, "n_blocks exceeds kMaxAttnResBlocks");

    auto h_c = hidden.contiguous();
    auto blk_c = block_states.contiguous();
    auto qnw_c = q_norm_w.contiguous();
    const int h_dt = ink_scalar_type_to_code(h_c.scalar_type());
    const int blk_dt = ink_scalar_type_to_code(blk_c.scalar_type());
    const int qnw_dt = ink_scalar_type_to_code(qnw_c.scalar_type());

    torch::Tensor knw_c, vnw_c;
    const void* knw_ptr = nullptr;
    const void* vnw_ptr = nullptr;
    int knw_dt = qnw_dt, vnw_dt = qnw_dt;
    if (k_norm_w_opt.has_value() && k_norm_w_opt->defined()) {
        knw_c = k_norm_w_opt->contiguous();
        knw_ptr = knw_c.data_ptr();
        knw_dt = ink_scalar_type_to_code(knw_c.scalar_type());
    }
    if (v_norm_w_opt.has_value() && v_norm_w_opt->defined()) {
        vnw_c = v_norm_w_opt->contiguous();
        vnw_ptr = vnw_c.data_ptr();
        vnw_dt = ink_scalar_type_to_code(vnw_c.scalar_type());
    }

    torch::Tensor arq_c;
    const void* arq_ptr = nullptr;
    int arq_dt = 0;
    int arq_rows = 0;
    if (attn_res_query_opt.has_value() && attn_res_query_opt->defined()) {
        arq_c = attn_res_query_opt->contiguous();
        arq_ptr = arq_c.data_ptr();
        arq_dt = ink_scalar_type_to_code(arq_c.scalar_type());
        arq_rows = static_cast<int>(arq_c.numel() / H);
        TORCH_CHECK(arq_rows == (is_sliding ? 1 : 3), "attn_res_query row count mismatch");
    }

    const bool has_messages = message_query_opt.has_value() && message_query_opt->defined();
    torch::Tensor pblk_c, ph_c, mq_c, mdw_c, mfw_c, mgw_c;
    int pblk_dt = 0, ph_dt = 0, mq_dt = 0, mdw_dt = 0, mfw_dt = 0, mgw_dt = 0;
    int64_t pblk_cap = 0, eff_n_prev = 0, gate_rank = 0;
    if (has_messages) {
        TORCH_CHECK(prev_blocks_opt.has_value() && prev_hidden_opt.has_value() &&
                    msg_down_w_opt.has_value() && msg_forget_w_opt.has_value() && msg_gain_w_opt.has_value(),
                    "message tensors must all be provided when message_query is set");
        pblk_c = prev_blocks_opt->contiguous();
        ph_c = prev_hidden_opt->contiguous();
        mq_c = message_query_opt->contiguous();
        mdw_c = msg_down_w_opt->contiguous();
        mfw_c = msg_forget_w_opt->contiguous();
        mgw_c = msg_gain_w_opt->contiguous();
        pblk_dt = ink_scalar_type_to_code(pblk_c.scalar_type());
        ph_dt = ink_scalar_type_to_code(ph_c.scalar_type());
        mq_dt = ink_scalar_type_to_code(mq_c.scalar_type());
        mdw_dt = ink_scalar_type_to_code(mdw_c.scalar_type());
        mfw_dt = ink_scalar_type_to_code(mfw_c.scalar_type());
        mgw_dt = ink_scalar_type_to_code(mgw_c.scalar_type());
        pblk_cap = pblk_c.size(1);
        eff_n_prev = (n_prev_blocks < 0) ? pblk_cap : n_prev_blocks;
        TORCH_CHECK(eff_n_prev >= 0 && eff_n_prev <= pblk_cap, "n_prev_blocks out of range");
        TORCH_CHECK(eff_n_prev + 1 <= kMaxAttnResBlocks, "n_prev_blocks exceeds kMaxAttnResBlocks");
        gate_rank = mdw_c.size(1);
        TORCH_CHECK(mdw_c.size(0) == 3 && mdw_c.size(2) == 2 * H, "msg_down_w must be [3, R, 2*H]");
        TORCH_CHECK(mfw_c.size(0) == 3 && mfw_c.size(1) == H && mfw_c.size(2) == gate_rank,
                    "msg_forget_w must be [3, H, R]");
        TORCH_CHECK(mgw_c.size(0) == 3 && mgw_c.size(1) == H && mgw_c.size(2) == gate_rank,
                    "msg_gain_w must be [3, H, R]");
    }

    const int eff_out_dt = (out_dtype_code < 0) ? h_dt : static_cast<int>(out_dtype_code);
    const auto out_st = ink_code_to_scalar_type(eff_out_dt);
    const auto opts = h_c.options().dtype(out_st);
    const bool need_kv_out = (!is_sliding) || has_messages ||
                             (out_k_opt.has_value() && out_k_opt->defined());

    torch::Tensor out_q = (out_q_opt.has_value() && out_q_opt->defined())
        ? *out_q_opt : torch::empty({M, H}, opts);
    torch::Tensor out_k, out_v, out_mlp_msg;
    if (need_kv_out) {
        out_k = (out_k_opt.has_value() && out_k_opt->defined())
            ? *out_k_opt : torch::empty({M, H}, opts);
        out_v = (out_v_opt.has_value() && out_v_opt->defined())
            ? *out_v_opt : torch::empty({M, H}, opts);
    }
    if (has_messages) {
        out_mlp_msg = (out_mlp_msg_opt.has_value() && out_mlp_msg_opt->defined())
            ? *out_mlp_msg_opt : torch::empty({M, H}, h_c.options().dtype(torch::kFloat32));
    }

    c10::cuda::CUDAGuard guard(h_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t smem_floats = has_messages
        ? static_cast<size_t>(2 * H + gate_rank)
        : static_cast<size_t>(H);
    const size_t smem_bytes = smem_floats * sizeof(float);
    ink_ensure_smem(reinterpret_cast<const void*>(inkling_pre_attn_fused_kernel), smem_bytes);

    if (M > 0) {
        inkling_pre_attn_fused_kernel<<<static_cast<unsigned int>(M), kPrePostThreads, smem_bytes, stream>>>(
            h_c.data_ptr(), h_dt,
            blk_c.data_ptr(), blk_dt, static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
            arq_ptr, arq_dt, arq_rows,
            qnw_c.data_ptr(), qnw_dt,
            knw_ptr, knw_dt,
            vnw_ptr, vnw_dt,
            is_sliding,
            has_messages,
            has_messages ? pblk_c.data_ptr() : nullptr, pblk_dt,
            static_cast<int>(pblk_cap), static_cast<int>(eff_n_prev),
            has_messages ? ph_c.data_ptr() : nullptr, ph_dt,
            has_messages ? mq_c.data_ptr() : nullptr, mq_dt,
            has_messages ? mdw_c.data_ptr() : nullptr, mdw_dt,
            has_messages ? mfw_c.data_ptr() : nullptr, mfw_dt,
            has_messages ? mgw_c.data_ptr() : nullptr, mgw_dt,
            static_cast<int>(gate_rank),
            static_cast<float>(rms_norm_eps),
            out_q.data_ptr(),
            need_kv_out ? out_k.data_ptr() : nullptr,
            need_kv_out ? out_v.data_ptr() : nullptr,
            eff_out_dt,
            has_messages ? out_mlp_msg.data_ptr<float>() : nullptr,
            static_cast<int>(M),
            static_cast<int>(H));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (has_messages) {
        return {out_q, out_k, out_v, out_mlp_msg};
    }
    if (need_kv_out) {
        return {out_q, out_k, out_v};
    }
    return {out_q};
}

torch::Tensor mate_cuda_inkling_bf16_gemv_fused(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "bf16_gemv_fused requires CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
                "bf16_gemv_fused requires bfloat16 x and weight");
    TORCH_CHECK(weight.dim() == 2, "weight must have shape [N, K]");

    const bool squeeze_1d = (x.dim() == 1);
    auto x_2d = squeeze_1d ? x.contiguous().unsqueeze(0) : x.contiguous().reshape({-1, x.size(-1)});
    auto w_c = weight.contiguous();
    const int64_t M = x_2d.size(0);
    const int64_t K = x_2d.size(1);
    const int64_t N = w_c.size(0);
    TORCH_CHECK(w_c.size(1) == K, "weight K dimension mismatch");

    torch::Tensor out;
    if (out_opt.has_value() && out_opt->defined()) {
        out = *out_opt;
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16,
                    "out_opt must be contiguous CUDA bfloat16");
    } else {
        out = squeeze_1d ? torch::empty({N}, x.options()) : torch::empty({M, N}, x.options());
    }
    auto out_2d = out.reshape({M, N});

    if (M == 0 || N == 0) {
        return out;
    }

    c10::cuda::CUDAGuard guard(x.device());
    if (M >= 9) {
        at::mm_out(out_2d, x_2d, w_c.t());
        if (bias_opt.has_value() && bias_opt->defined()) {
            out_2d.add_(bias_opt->to(torch::kBFloat16));
        }
        return out;
    }

    torch::Tensor b_c;
    const void* b_ptr = nullptr;
    int b_dt = 0;
    if (bias_opt.has_value() && bias_opt->defined()) {
        b_c = bias_opt->contiguous();
        b_ptr = b_c.data_ptr();
        b_dt = ink_scalar_type_to_code(b_c.scalar_type());
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned int grid_x = static_cast<unsigned int>((N + 7) / 8);
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>());
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>());

    if ((K & 7) == 0) {
        switch (M) {
            case 1:
                inkling_bf16_gemv_vec_kernel<1><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 2:
                inkling_bf16_gemv_vec_kernel<2><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 3:
                inkling_bf16_gemv_vec_kernel<3><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 4:
                inkling_bf16_gemv_vec_kernel<4><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 5:
                inkling_bf16_gemv_vec_kernel<5><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 6:
                inkling_bf16_gemv_vec_kernel<6><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            case 7:
                inkling_bf16_gemv_vec_kernel<7><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
            default:
                inkling_bf16_gemv_vec_kernel<8><<<grid_x, kGemvThreads, 0, stream>>>(
                    x_ptr, w_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K));
                break;
        }
    } else {
        inkling_bf16_gemv_scalar_kernel<<<grid_x, kGemvThreads, 0, stream>>>(
            x_ptr, w_ptr, b_ptr, b_dt, o_ptr,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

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
    int64_t kv_mode,
    bool is_sliding,
    bool is_ring_cache,
    bool update_cache,
    bool use_r4_fwht,
    double qk_clip_threshold,
    double rel_clip_threshold,
    int64_t log_n_floor,
    double log_alpha,
    double rms_norm_eps,
    c10::optional<torch::Tensor> q_out_opt,
    c10::optional<torch::Tensor> rel_out_opt) {
    TORCH_CHECK(q_raw.is_cuda() && k_raw.is_cuda() && v_raw.is_cuda() && rel_raw.is_cuda(),
                "qkv_sconv_clip_write requires CUDA tensors");
    TORCH_CHECK(ink_is_index_tensor(slot_ids) && ink_is_index_tensor(pos_ids),
                "slot_ids and pos_ids must be int32 or int64");

    auto q_c = q_raw.contiguous();
    auto k_c = k_raw.contiguous();
    auto v_c = v_raw.contiguous();
    auto r_c = rel_raw.contiguous();
    auto qsc_c = q_clip_scale.contiguous();
    auto rsc_c = rel_clip_scale.contiguous();
    auto kw_c = k_sconv_w_lag.to(torch::kFloat32).contiguous();
    auto vw_c = v_sconv_w_lag.to(torch::kFloat32).contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();

    const int64_t M = q_c.size(0);
    const int64_t H_q = qsc_c.size(0);
    const int64_t D = qsc_c.size(1);
    const int64_t d_rel = rsc_c.size(1);
    const int64_t H_kv = k_cache.size(1);
    const int64_t cache_len = k_cache.size(2);
    const int64_t K_conv = kw_c.size(1);
    const int64_t conv_cap = k_conv_buf.size(1);

    TORCH_CHECK(D <= kMaxHeadDim, "head_dim exceeds kMaxHeadDim");
    TORCH_CHECK(K_conv >= 1 && K_conv <= kMaxConvKernel, "K_conv out of supported range [1..8]");
    if (kv_mode == KV_MODE_R4KV_4BIT) {
        TORCH_CHECK((D & 31) == 0, "R4KV requires head_dim divisible by 32");
        if (use_r4_fwht) {
            TORCH_CHECK(D == 64 || D == 128 || D == 256, "R4KV FWHT requires D in {64, 128, 256}");
        }
        TORCH_CHECK(k_scales_opt.has_value() && v_scales_opt.has_value(),
                    "R4KV mode requires k_scales and v_scales");
    }

    torch::Tensor kdyn_c, vdyn_c;
    const void* kdyn_ptr = nullptr;
    const void* vdyn_ptr = nullptr;
    int kdyn_dt = 0, vdyn_dt = 0;
    if (k_dyn_w_opt.has_value() && k_dyn_w_opt->defined()) {
        kdyn_c = k_dyn_w_opt->contiguous();
        kdyn_ptr = kdyn_c.data_ptr();
        kdyn_dt = ink_scalar_type_to_code(kdyn_c.scalar_type());
    }
    if (v_dyn_w_opt.has_value() && v_dyn_w_opt->defined()) {
        vdyn_c = v_dyn_w_opt->contiguous();
        vdyn_ptr = vdyn_c.data_ptr();
        vdyn_dt = ink_scalar_type_to_code(vdyn_c.scalar_type());
    }

    const int cache_dt = (kv_mode == KV_MODE_UNCOMPRESSED)
        ? ink_scalar_type_to_code(k_cache.scalar_type()) : 0;
    if (kv_mode == KV_MODE_FP8_E4M3 || kv_mode == KV_MODE_R4KV_4BIT) {
        TORCH_CHECK(ink_is_byte_or_fp8(k_cache) && ink_is_byte_or_fp8(v_cache),
                    "FP8/R4KV cache must be 1-byte dtype");
    }

    void* ksc_ptr = nullptr;
    void* vsc_ptr = nullptr;
    int sc_dt = 1;
    bool scale_per_group32 = false;
    if (k_scales_opt.has_value() && k_scales_opt->defined()) {
        TORCH_CHECK(v_scales_opt.has_value() && v_scales_opt->defined(), "v_scales required with k_scales");
        ksc_ptr = k_scales_opt->data_ptr();
        vsc_ptr = v_scales_opt->data_ptr();
        sc_dt = ink_scalar_type_to_code(k_scales_opt->scalar_type());
        scale_per_group32 = (k_scales_opt->dim() == 4);
    }

    torch::Tensor q_out = (q_out_opt.has_value() && q_out_opt->defined())
        ? *q_out_opt : torch::empty({M, H_q, D}, q_c.options());
    torch::Tensor rel_out = (rel_out_opt.has_value() && rel_out_opt->defined())
        ? *rel_out_opt : torch::empty({M, H_q, d_rel}, r_c.options());

    c10::cuda::CUDAGuard guard(q_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool write_conv_inline = update_cache && (M <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);

    if (M > 0) {
        dim3 grid(static_cast<unsigned int>(H_q + 2 * H_kv), static_cast<unsigned int>(M));
        inkling_qkv_sconv_clip_write_kernel<<<grid, kWarpSize, 0, stream>>>(
            q_c.data_ptr(), ink_scalar_type_to_code(q_c.scalar_type()),
            k_c.data_ptr(), ink_scalar_type_to_code(k_c.scalar_type()),
            v_c.data_ptr(), ink_scalar_type_to_code(v_c.scalar_type()),
            r_c.data_ptr(), ink_scalar_type_to_code(r_c.scalar_type()),
            qsc_c.data_ptr(), ink_scalar_type_to_code(qsc_c.scalar_type()),
            rsc_c.data_ptr(), ink_scalar_type_to_code(rsc_c.scalar_type()),
            kw_c.data_ptr<float>(), vw_c.data_ptr<float>(),
            kdyn_ptr, kdyn_dt, vdyn_ptr, vdyn_dt,
            k_conv_buf.data_ptr<float>(), v_conv_buf.data_ptr<float>(),
            k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,
            ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,
            s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
            q_out.data_ptr(), rel_out.data_ptr(),
            static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(D), static_cast<int>(d_rel), static_cast<int>(K_conv),
            static_cast<int>(conv_cap), cache_len, static_cast<int>(kv_mode),
            is_sliding, is_ring_cache, update_cache, write_conv_inline, use_r4_fwht,
            static_cast<float>(qk_clip_threshold), static_cast<float>(rel_clip_threshold),
            static_cast<int>(log_n_floor), static_cast<float>(log_alpha),
            static_cast<float>(rms_norm_eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (update_cache && !write_conv_inline) {
            const int C_kv = static_cast<int>(H_kv * D);
            dim3 ugrid(static_cast<unsigned int>((C_kv + 255) / 256), static_cast<unsigned int>(M));
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                k_c.data_ptr(), ink_scalar_type_to_code(k_c.scalar_type()),
                k_conv_buf.data_ptr<float>(),
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), C_kv, static_cast<int>(conv_cap));
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                v_c.data_ptr(), ink_scalar_type_to_code(v_c.scalar_type()),
                v_conv_buf.data_ptr<float>(),
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), C_kv, static_cast<int>(conv_cap));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return {q_out, rel_out};
}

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
    int64_t kv_mode,
    int64_t sliding_window,
    bool is_ring_cache,
    bool rel_table_transposed,
    bool use_r4_fwht,
    double attn_scale,
    int64_t num_splits,
    int64_t kv_len_hint,
    int64_t max_splits,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q.is_cuda() && rel_states.is_cuda() && rel_table.is_cuda() &&
                sinks.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
                "splitk_attn_gate requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3, "q must have shape [M, H_q, D]");
    TORCH_CHECK(ink_is_index_tensor(slot_ids) && ink_is_index_tensor(pos_ids),
                "slot_ids and pos_ids must be int32 or int64");

    auto q_c = q.contiguous();
    auto rel_c = rel_states.contiguous();
    auto rtab_c = rel_table.contiguous();
    auto sink_c = sinks.contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();

    const int64_t M = q_c.size(0);
    const int64_t H_q = q_c.size(1);
    const int64_t D = q_c.size(2);
    const int64_t d_rel = rel_c.size(2);
    const int64_t rel_extent = rel_table_transposed ? rtab_c.size(0) : rtab_c.size(1);
    const int64_t H_kv = k_cache.size(1);
    const int64_t cache_len = k_cache.size(2);

    TORCH_CHECK(D <= kMaxHeadDim && d_rel <= kMaxRelDim, "D or d_rel exceeds supported limit");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be a multiple of H_kv");
    if (kv_mode == KV_MODE_R4KV_4BIT && use_r4_fwht) {
        TORCH_CHECK(D == 64 || D == 128 || D == 256, "R4KV FWHT requires D in {64, 128, 256}");
    }

    torch::Tensor gate_c;
    const void* gate_ptr = nullptr;
    int gate_dt = 0;
    if (gate_attn_opt.has_value() && gate_attn_opt->defined()) {
        gate_c = gate_attn_opt->contiguous();
        gate_ptr = gate_c.data_ptr();
        gate_dt = ink_scalar_type_to_code(gate_c.scalar_type());
    }

    const int cache_dt = (kv_mode == KV_MODE_UNCOMPRESSED)
        ? ink_scalar_type_to_code(k_cache.scalar_type()) : 0;
    const void* ksc_ptr = nullptr;
    const void* vsc_ptr = nullptr;
    int sc_dt = 1;
    bool scale_per_group32 = false;
    if (k_scales_opt.has_value() && k_scales_opt->defined()) {
        TORCH_CHECK(v_scales_opt.has_value() && v_scales_opt->defined(), "v_scales required with k_scales");
        ksc_ptr = k_scales_opt->data_ptr();
        vsc_ptr = v_scales_opt->data_ptr();
        sc_dt = ink_scalar_type_to_code(k_scales_opt->scalar_type());
        scale_per_group32 = (k_scales_opt->dim() == 4);
    }

    const int q_dt = ink_scalar_type_to_code(q_c.scalar_type());
    const int eff_out_dt = (out_dtype_code < 0) ? q_dt : static_cast<int>(out_dtype_code);
    const auto out_st = ink_code_to_scalar_type(eff_out_dt);
    torch::Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt : torch::empty({M, H_q * D}, q_c.options().dtype(out_st));

    if (M == 0) {
        return out;
    }

    // CUDA-Graph-safe host-only split selection (zero GPU sync).
    const int64_t cap_s = std::max<int64_t>(1, max_splits);
    int64_t S = 1;
    if (num_splits > 0) {
        S = std::min<int64_t>(num_splits, cap_s);
    } else {
        const int64_t total_heads = M * H_q;
        if (total_heads < 192) {
            const int64_t est_kv = (sliding_window > 0)
                ? sliding_window
                : ((kv_len_hint > 0) ? kv_len_hint : std::min<int64_t>(cache_len, 4096));
            const int64_t target_s = (256 + total_heads - 1) / total_heads;
            const int64_t max_useful = std::max<int64_t>(1, est_kv / 64);
            S = std::max<int64_t>(1, std::min<int64_t>(cap_s, std::min<int64_t>(target_s, max_useful)));
        }
    }

    torch::Tensor p_out, p_m, p_l;
    if (S > 1) {
        const auto f32_opts = q_c.options().dtype(torch::kFloat32);
        p_out = (partial_out_opt.has_value() && partial_out_opt->defined())
            ? *partial_out_opt : torch::empty({M, H_q, S, D}, f32_opts);
        p_m = (partial_m_opt.has_value() && partial_m_opt->defined())
            ? *partial_m_opt : torch::empty({M, H_q, S}, f32_opts);
        p_l = (partial_l_opt.has_value() && partial_l_opt->defined())
            ? *partial_l_opt : torch::empty({M, H_q, S}, f32_opts);
    }

    const float eff_scale = (attn_scale > 0.0)
        ? static_cast<float>(attn_scale)
        : (1.0f / std::sqrt(static_cast<float>(D)));

    c10::cuda::CUDAGuard guard(q_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(H_q), static_cast<unsigned int>(M));
    inkling_splitk_attn_gate_kernel<<<grid, kAttnThreads, 0, stream>>>(
        q_c.data_ptr(), q_dt,
        rel_c.data_ptr(), ink_scalar_type_to_code(rel_c.scalar_type()),
        rtab_c.data_ptr(), ink_scalar_type_to_code(rtab_c.scalar_type()),
        rel_table_transposed,
        sink_c.data_ptr(), ink_scalar_type_to_code(sink_c.scalar_type()),
        gate_ptr, gate_dt,
        k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,
        ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,
        s_c.data_ptr(), p_c.data_ptr(),
        s_c.scalar_type() == torch::kInt64, p_c.scalar_type() == torch::kInt64,
        (S > 1) ? p_out.data_ptr<float>() : nullptr,
        (S > 1) ? p_m.data_ptr<float>() : nullptr,
        (S > 1) ? p_l.data_ptr<float>() : nullptr,
        out.data_ptr(), eff_out_dt,
        static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(D), static_cast<int>(d_rel), static_cast<int>(rel_extent),
        cache_len, sliding_window, static_cast<int>(kv_mode),
        is_ring_cache, use_r4_fwht, eff_scale, static_cast<int>(S));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (S > 1) {
        dim3 rgrid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(M));
        inkling_splitk_reduce_gate_kernel<<<rgrid, kWarpSize, 0, stream>>>(
            p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            sink_c.data_ptr(), ink_scalar_type_to_code(sink_c.scalar_type()),
            gate_ptr, gate_dt,
            out.data_ptr(), eff_out_dt,
            static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(D),
            static_cast<int>(S),
            (kv_mode == KV_MODE_R4KV_4BIT && use_r4_fwht));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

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
    bool update_cache,
    c10::optional<torch::Tensor> mlp_msg_opt,
    c10::optional<torch::Tensor> mlp_msg_down_w_opt,
    c10::optional<torch::Tensor> mlp_msg_forget_w_opt,
    c10::optional<torch::Tensor> mlp_msg_gain_w_opt,
    double rms_norm_eps,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> out_mlp_in_opt,
    c10::optional<torch::Tensor> out_residual_opt) {
    TORCH_CHECK(attn_out.is_cuda() && block_residual.is_cuda() && block_states.is_cuda(),
                "post_attn_mlp_pre requires CUDA tensors");
    TORCH_CHECK(attn_out.dim() == 2 && block_residual.dim() == 2 && block_states.dim() == 3,
                "invalid tensor ranks for post_attn_mlp_pre");

    const int64_t M = attn_out.size(0);
    const int64_t H = attn_out.size(1);
    const int64_t blk_cap = block_states.size(1);
    const int64_t eff_n_blocks = (n_blocks < 0) ? blk_cap : n_blocks;
    const int64_t K_conv = sconv_w_lag.size(1);
    const int64_t conv_cap = conv_buf.size(1);
    TORCH_CHECK(eff_n_blocks + (is_block_boundary ? 2 : 1) <= kMaxAttnResBlocks,
                "block count exceeds kMaxAttnResBlocks");
    TORCH_CHECK(K_conv >= 1 && K_conv <= kMaxConvKernel, "K_conv out of supported range [1..8]");

    auto ao_c = attn_out.contiguous();
    auto br_c = block_residual.contiguous();
    auto sw_c = sconv_w_lag.to(torch::kFloat32).contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();
    auto mq_c = mlp_res_query.contiguous();
    auto nw_c = post_attn_norm_w.contiguous();

    const bool has_mlp_msg = mlp_msg_opt.has_value() && mlp_msg_opt->defined();
    torch::Tensor mm_c, md_c, mf_c, mg_c;
    int mm_dt = 0, md_dt = 0, mf_dt = 0, mg_dt = 0;
    int64_t gate_rank = 0;
    if (has_mlp_msg) {
        TORCH_CHECK(mlp_msg_down_w_opt.has_value() && mlp_msg_forget_w_opt.has_value() &&
                    mlp_msg_gain_w_opt.has_value(),
                    "mlp message gate weights required when mlp_msg is set");
        mm_c = mlp_msg_opt->contiguous();
        md_c = mlp_msg_down_w_opt->contiguous();
        mf_c = mlp_msg_forget_w_opt->contiguous();
        mg_c = mlp_msg_gain_w_opt->contiguous();
        mm_dt = ink_scalar_type_to_code(mm_c.scalar_type());
        md_dt = ink_scalar_type_to_code(md_c.scalar_type());
        mf_dt = ink_scalar_type_to_code(mf_c.scalar_type());
        mg_dt = ink_scalar_type_to_code(mg_c.scalar_type());
        gate_rank = md_c.size(0);
    }

    const int ao_dt = ink_scalar_type_to_code(ao_c.scalar_type());
    const int eff_out_dt = (out_dtype_code < 0) ? ao_dt : static_cast<int>(out_dtype_code);
    const auto out_st = ink_code_to_scalar_type(eff_out_dt);

    torch::Tensor out_mlp_in = (out_mlp_in_opt.has_value() && out_mlp_in_opt->defined())
        ? *out_mlp_in_opt : torch::empty({M, H}, ao_c.options().dtype(out_st));
    torch::Tensor out_res = (out_residual_opt.has_value() && out_residual_opt->defined())
        ? *out_residual_opt : torch::empty({M, H}, ao_c.options().dtype(torch::kFloat32));

    c10::cuda::CUDAGuard guard(ao_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool write_conv_inline = update_cache && (M <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);

    const size_t smem_floats = has_mlp_msg
        ? static_cast<size_t>(2 * H + gate_rank)
        : static_cast<size_t>(H);
    const size_t smem_bytes = smem_floats * sizeof(float);
    ink_ensure_smem(reinterpret_cast<const void*>(inkling_post_attn_mlp_pre_kernel), smem_bytes);

    if (M > 0) {
        inkling_post_attn_mlp_pre_kernel<<<static_cast<unsigned int>(M), kPrePostThreads, smem_bytes, stream>>>(
            ao_c.data_ptr(), ao_dt,
            br_c.data_ptr(), ink_scalar_type_to_code(br_c.scalar_type()),
            block_states.data_ptr(), ink_scalar_type_to_code(block_states.scalar_type()),
            static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
            sw_c.data_ptr<float>(), conv_buf.data_ptr<float>(),
            s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
            mq_c.data_ptr(), ink_scalar_type_to_code(mq_c.scalar_type()),
            nw_c.data_ptr(), ink_scalar_type_to_code(nw_c.scalar_type()),
            is_block_boundary, write_conv_inline,
            has_mlp_msg,
            has_mlp_msg ? mm_c.data_ptr() : nullptr, mm_dt,
            has_mlp_msg ? md_c.data_ptr() : nullptr, md_dt,
            has_mlp_msg ? mf_c.data_ptr() : nullptr, mf_dt,
            has_mlp_msg ? mg_c.data_ptr() : nullptr, mg_dt,
            static_cast<int>(gate_rank),
            static_cast<float>(rms_norm_eps),
            out_mlp_in.data_ptr(), eff_out_dt,
            out_res.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(H),
            static_cast<int>(K_conv), static_cast<int>(conv_cap));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (update_cache && !write_conv_inline) {
            dim3 ugrid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(M));
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                ao_c.data_ptr(), ao_dt,
                conv_buf.data_ptr<float>(),
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), static_cast<int>(H), static_cast<int>(conv_cap));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return {out_mlp_in, out_res};
}

torch::Tensor mate_cuda_inkling_post_mlp_res(
    torch::Tensor mlp_out,
    torch::Tensor residual,
    torch::Tensor sconv_w_lag,
    torch::Tensor conv_buf,
    torch::Tensor slot_ids,
    torch::Tensor pos_ids,
    bool update_cache,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(mlp_out.is_cuda() && residual.is_cuda() && conv_buf.is_cuda(),
                "post_mlp_res requires CUDA tensors");
    TORCH_CHECK(mlp_out.dim() == 2 && residual.dim() == 2, "mlp_out and residual must be [M, H]");

    const int64_t M = mlp_out.size(0);
    const int64_t H = mlp_out.size(1);
    const int64_t K_conv = sconv_w_lag.size(1);
    const int64_t conv_cap = conv_buf.size(1);
    TORCH_CHECK(K_conv >= 1 && K_conv <= kMaxConvKernel, "K_conv out of supported range [1..8]");

    auto mo_c = mlp_out.contiguous();
    auto res_c = residual.contiguous();
    auto sw_c = sconv_w_lag.to(torch::kFloat32).contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();

    const int mo_dt = ink_scalar_type_to_code(mo_c.scalar_type());
    const int eff_out_dt = (out_dtype_code < 0) ? mo_dt : static_cast<int>(out_dtype_code);
    const auto out_st = ink_code_to_scalar_type(eff_out_dt);

    torch::Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt : torch::empty({M, H}, mo_c.options().dtype(out_st));

    c10::cuda::CUDAGuard guard(mo_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool write_conv_inline = update_cache && (M <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);

    if (M > 0) {
        dim3 grid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(M));
        inkling_post_mlp_res_kernel<<<grid, 256, 0, stream>>>(
            mo_c.data_ptr(), mo_dt,
            res_c.data_ptr(), ink_scalar_type_to_code(res_c.scalar_type()),
            sw_c.data_ptr<float>(), conv_buf.data_ptr<float>(),
            s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
            out.data_ptr(), eff_out_dt,
            static_cast<int>(M), static_cast<int>(H),
            static_cast<int>(K_conv), static_cast<int>(conv_cap),
            write_conv_inline);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (update_cache && !write_conv_inline) {
            inkling_update_conv_ring_kernel<<<grid, 256, 0, stream>>>(
                mo_c.data_ptr(), mo_dt,
                conv_buf.data_ptr<float>(),
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), static_cast<int>(H), static_cast<int>(conv_cap));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return out;
}

void register_inkling_engine_ops(pybind11::module_& m) {
    namespace py = pybind11;

    m.def(
        "mate_cuda_inkling_pre_attn_fused",
        &mate_cuda_inkling_pre_attn_fused,
        "Fused Inkling pre-attention BlockAttnRes + MessageAttnRes + 3x MessageGate + RMSNorm",
        py::arg("hidden"),
        py::arg("block_states"),
        py::arg("n_blocks") = -1,
        py::arg("attn_res_query") = py::none(),
        py::arg("q_norm_w"),
        py::arg("k_norm_w") = py::none(),
        py::arg("v_norm_w") = py::none(),
        py::arg("is_sliding") = true,
        py::arg("prev_blocks") = py::none(),
        py::arg("n_prev_blocks") = -1,
        py::arg("prev_hidden") = py::none(),
        py::arg("message_query") = py::none(),
        py::arg("msg_down_w") = py::none(),
        py::arg("msg_forget_w") = py::none(),
        py::arg("msg_gain_w") = py::none(),
        py::arg("rms_norm_eps") = 1e-6,
        py::arg("out_dtype_code") = -1,
        py::arg("out_q") = py::none(),
        py::arg("out_k") = py::none(),
        py::arg("out_v") = py::none(),
        py::arg("out_mlp_msg") = py::none());

    m.def(
        "mate_cuda_inkling_bf16_gemv_fused",
        &mate_cuda_inkling_bf16_gemv_fused,
        "Warp-parallel uint4 BF16 GEMV for M=1..8 and cuBLAS TC dispatch for M>=9",
        py::arg("x"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("out") = py::none());

    m.def(
        "mate_cuda_inkling_qkv_sconv_clip_write",
        &mate_cuda_inkling_qkv_sconv_clip_write,
        "Fused Inkling Q/Rel ScaledL2Clip+LogScale, K/V sconv+clip/norm, and BF16/FP8/R4KV cache write",
        py::arg("q_raw"),
        py::arg("k_raw"),
        py::arg("v_raw"),
        py::arg("rel_raw"),
        py::arg("q_clip_scale"),
        py::arg("rel_clip_scale"),
        py::arg("k_sconv_w_lag"),
        py::arg("v_sconv_w_lag"),
        py::arg("k_dyn_w") = py::none(),
        py::arg("v_dyn_w") = py::none(),
        py::arg("k_conv_buf"),
        py::arg("v_conv_buf"),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("k_scales") = py::none(),
        py::arg("v_scales") = py::none(),
        py::arg("slot_ids"),
        py::arg("pos_ids"),
        py::arg("kv_mode") = KV_MODE_UNCOMPRESSED,
        py::arg("is_sliding") = true,
        py::arg("is_ring_cache") = true,
        py::arg("update_cache") = true,
        py::arg("use_r4_fwht") = false,
        py::arg("qk_clip_threshold") = 22.627416997969522,
        py::arg("rel_clip_threshold") = 8.0,
        py::arg("log_n_floor") = 8192,
        py::arg("log_alpha") = 0.1,
        py::arg("rms_norm_eps") = 1e-6,
        py::arg("q_out") = py::none(),
        py::arg("rel_out") = py::none());

    m.def(
        "mate_cuda_inkling_splitk_attn_gate",
        &mate_cuda_inkling_splitk_attn_gate,
        "Split-K FlashDecoding attention with on-the-fly rel bias, sink logit, BF16/FP8/R4KV, and sigmoid gate",
        py::arg("q"),
        py::arg("rel_states"),
        py::arg("rel_table"),
        py::arg("sinks"),
        py::arg("gate_attn") = py::none(),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("k_scales") = py::none(),
        py::arg("v_scales") = py::none(),
        py::arg("slot_ids"),
        py::arg("pos_ids"),
        py::arg("kv_mode") = KV_MODE_UNCOMPRESSED,
        py::arg("sliding_window") = 1024,
        py::arg("is_ring_cache") = true,
        py::arg("rel_table_transposed") = false,
        py::arg("use_r4_fwht") = false,
        py::arg("attn_scale") = -1.0,
        py::arg("num_splits") = 0,
        py::arg("kv_len_hint") = -1,
        py::arg("max_splits") = 32,
        py::arg("out_dtype_code") = -1,
        py::arg("partial_out") = py::none(),
        py::arg("partial_m") = py::none(),
        py::arg("partial_l") = py::none(),
        py::arg("out") = py::none());

    m.def(
        "mate_cuda_inkling_post_attn_mlp_pre",
        &mate_cuda_inkling_post_attn_mlp_pre,
        "Fused Inkling post-attn sconv + block boundary residual + mlp BlockAttnRes + msg gate + norm",
        py::arg("attn_out"),
        py::arg("block_residual"),
        py::arg("block_states"),
        py::arg("n_blocks") = -1,
        py::arg("sconv_w_lag"),
        py::arg("conv_buf"),
        py::arg("slot_ids"),
        py::arg("pos_ids"),
        py::arg("mlp_res_query"),
        py::arg("post_attn_norm_w"),
        py::arg("is_block_boundary") = false,
        py::arg("update_cache") = true,
        py::arg("mlp_msg") = py::none(),
        py::arg("mlp_msg_down_w") = py::none(),
        py::arg("mlp_msg_forget_w") = py::none(),
        py::arg("mlp_msg_gain_w") = py::none(),
        py::arg("rms_norm_eps") = 1e-6,
        py::arg("out_dtype_code") = -1,
        py::arg("out_mlp_in") = py::none(),
        py::arg("out_residual") = py::none());

    m.def(
        "mate_cuda_inkling_post_mlp_res",
        &mate_cuda_inkling_post_mlp_res,
        "Fused Inkling post-MLP short convolution + ring update + residual add",
        py::arg("mlp_out"),
        py::arg("residual"),
        py::arg("sconv_w_lag"),
        py::arg("conv_buf"),
        py::arg("slot_ids"),
        py::arg("pos_ids"),
        py::arg("update_cache") = true,
        py::arg("out_dtype_code") = -1,
        py::arg("out") = py::none());
}

}  // namespace mate_inkling
