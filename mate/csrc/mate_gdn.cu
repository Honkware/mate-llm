// CUDA-Graph-safe Gated DeltaNet single-token decode kernels for hybrid architectures
// (e.g., Qwen3.5 / Qwen3.8 linear_attention layers).
// Separate compilation unit for parallel ninja builds.

#include "mate_gdn.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace mate_gdn {

__device__ __forceinline__ float gdn_load_typed(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

__device__ __forceinline__ void gdn_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

static inline int gdn_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ uint16_t gdn_bf16_sr_u16(float val, uint32_t seed) {
    uint32_t x = seed;
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    uint32_t u = __float_as_uint(val);
    // Handle NaN/Inf safely without corrupting exponent
    if ((u & 0x7F800000u) != 0x7F800000u) {
        u += (x & 0xFFFFu);
    }
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ __nv_bfloat16 gdn_bf16_sr_store(float val, uint32_t seed) {
    return __ushort_as_bfloat16(gdn_bf16_sr_u16(val, seed));
}

__global__ void causal_conv1d_update_kernel(
    const void* __restrict__ x_new,
    void* __restrict__ conv_state,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ y_out,
    int batch_sz,
    int channels,
    int kernel_size,
    int x_dtype,
    int state_dtype,
    int w_dtype,
    int bias_dtype,
    int apply_silu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(batch_sz) * channels;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % channels);
    const int64_t st_base = idx * kernel_size;
    const int64_t w_base = static_cast<int64_t>(c) * kernel_size;

    float acc = (bias != nullptr) ? gdn_load_typed(bias, c, bias_dtype) : 0.0f;
    for (int k = 0; k < kernel_size - 1; ++k) {
        const float sv = gdn_load_typed(conv_state, st_base + k + 1, state_dtype);
        gdn_store_typed(conv_state, st_base + k, sv, state_dtype);
        const float wv = gdn_load_typed(weight, w_base + k, w_dtype);
        acc = fmaf(sv, wv, acc);
    }
    const float xv = gdn_load_typed(x_new, idx, x_dtype);
    gdn_store_typed(conv_state, st_base + (kernel_size - 1), xv, state_dtype);
    const float w_last = gdn_load_typed(weight, w_base + (kernel_size - 1), w_dtype);
    acc = fmaf(xv, w_last, acc);

    if (apply_silu) {
        acc = gdn_silu(acc);
    }
    gdn_store_typed(y_out, idx, acc, x_dtype);
}

// Single-token Gated DeltaNet recurrent step + RMSNormGated.
// Grid: (num_v_heads, batch_sz), Block: head_v_dim threads (supported up to 256, multiple of 32).
__global__ void gdn_decode_step_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state,
    void* __restrict__ out,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int state_is_bf16) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t qkv_base = static_cast<int64_t>(bs) * qkv_stride;

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    // 1. Load q and k for head hk and compute L2-norm + q scale in FP32.
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
        const float qv = gdn_load_typed(qkv, qkv_base + static_cast<int64_t>(hk) * head_k_dim + i, qkv_dtype);
        const float kv = gdn_load_typed(qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + i, qkv_dtype);
        sh_q[i] = qv;
        sh_k[i] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, delta);
        k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, delta);
    }
    if (lane == 0) {
        sh_reduce[warp_id] = q_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_q = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot_q += sh_reduce[w];
        sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
    }
    __syncthreads();
    const float q_scale = sh_reduce[0];
    __syncthreads();

    if (lane == 0) {
        sh_reduce[warp_id] = k_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_k = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot_k += sh_reduce[w];
        sh_reduce[0] = rsqrtf(tot_k + 1e-6f);

        const int64_t h_idx = static_cast<int64_t>(bs) * num_v_heads + hv;
        const float a_val = gdn_load_typed(a_in, h_idx, a_dtype);
        const float b_val = gdn_load_typed(b_in, h_idx, b_dtype);
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        const float g_val = -expf(alog_val) * gdn_softplus(a_val + dt_val);
        sh_decay = expf(g_val);
        sh_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();
    const float k_scale = sh_reduce[0];
    const float decay = sh_decay;
    const float beta = sh_beta;

    for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
        sh_q[i] *= q_scale;
        sh_k[i] *= k_scale;
    }
    __syncthreads();

    // 2. Coalesced column streaming over S[head_k_dim, head_v_dim] (64 KB fits in L1 cache).
    const int64_t s_head_off =
        (static_cast<int64_t>(bs) * num_v_heads + hv) *
        static_cast<int64_t>(head_k_dim) * head_v_dim;
    float* __restrict__ s_head_f32 = reinterpret_cast<float*>(state) + s_head_off;
    __nv_bfloat16* __restrict__ s_head_bf16 =
        reinterpret_cast<__nv_bfloat16*>(state) + s_head_off;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state);
    const uint32_t layer_salt =
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(bs) * 0x85ebca6bu);

    const int64_t v_off =
        qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid;
    const int64_t z_off =
        static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * head_v_dim + tid;

    const float v_j = (tid < head_v_dim) ? gdn_load_typed(qkv, v_off, qkv_dtype) : 0.0f;

    float kv_mem = 0.0f;
    if (tid < head_v_dim) {
        for (int i = 0; i < head_k_dim; ++i) {
            const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
            const float s_cur = state_is_bf16
                ? __bfloat162float(s_head_bf16[pos])
                : s_head_f32[pos];
            const float s_ij = s_cur * decay;
            kv_mem = fmaf(s_ij, sh_k[i], kv_mem);
        }
    }

    const float delta_j = (v_j - kv_mem) * beta;

    float out_j = 0.0f;
    if (tid < head_v_dim) {
        const uint32_t base_seed =
            layer_salt ^ (static_cast<uint32_t>(hv) << 14) ^ static_cast<uint32_t>(tid);
        for (int i = 0; i < head_k_dim; ++i) {
            const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
            const float s_cur = state_is_bf16
                ? __bfloat162float(s_head_bf16[pos])
                : s_head_f32[pos];
            const float s_new = fmaf(s_cur, decay, sh_k[i] * delta_j);
            if (state_is_bf16) {
                s_head_bf16[pos] =
                    gdn_bf16_sr_store(s_new, base_seed ^ (static_cast<uint32_t>(i) << 7));
            } else {
                s_head_f32[pos] = s_new;
            }
            out_j = fmaf(s_new, sh_q[i], out_j);
        }
    }

    // 3. Fused Qwen3_5RMSNormGated(out_j, z_j)
    float out_sq = (tid < head_v_dim) ? (out_j * out_j) : 0.0f;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, delta);
    }
    if (lane == 0) {
        sh_reduce[warp_id] = out_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += sh_reduce[w];
        sh_reduce[0] = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
    }
    __syncthreads();

    if (tid < head_v_dim) {
        const float inv_rms = sh_reduce[0];
        const float nw = gdn_load_typed(norm_w, tid, nw_dtype);
        const float zv = gdn_load_typed(z, z_off, z_dtype);
        const float normed = out_j * inv_rms * nw * gdn_silu(zv);
        gdn_store_typed(out, z_off, normed, qkv_dtype);
    }
}

template <int MAX_D>
__device__ __forceinline__ void gdn_fwht_warp_4(
    float& v0, float& v1, float& v2, float& v3, int lane, float scale) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    #pragma unroll
    for (int d = 1; d <= MAX_D; d <<= 1) {
        const float s = (lane & d) ? -1.0f : 1.0f;
        v0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d) + s * v0;
        v1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d) + s * v1;
        v2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d) + s * v2;
        v3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d) + s * v3;
    }
    v0 *= scale; v1 *= scale; v2 *= scale; v3 *= scale;
}

__device__ __forceinline__ float gdn_conv1d_ring_silu(
    const void* __restrict__ qkv,
    void* __restrict__ conv_state,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    int64_t bs,
    int64_t channels,
    int64_t c,
    int kernel_size,
    int write_slot,
    int qkv_dtype,
    int conv_st_dtype,
    int conv_w_dtype,
    int conv_bias_dtype,
    bool do_write) {
    const int64_t idx = bs * channels + c;
    const int64_t st_base = idx * kernel_size;
    const int64_t w_base = c * kernel_size;
    float acc = (conv_bias != nullptr) ? gdn_load_typed(conv_bias, c, conv_bias_dtype) : 0.0f;
    for (int k = 0; k < kernel_size - 1; ++k) {
        int rslot = write_slot + 1 + k;
        if (rslot >= kernel_size) {
            rslot -= kernel_size;
        }
        acc = fmaf(
            gdn_load_typed(conv_state, st_base + rslot, conv_st_dtype),
            gdn_load_typed(conv_weight, w_base + k, conv_w_dtype),
            acc);
    }
    const float xv = gdn_load_typed(qkv, idx, qkv_dtype);
    acc = fmaf(xv, gdn_load_typed(conv_weight, w_base + (kernel_size - 1), conv_w_dtype), acc);
    if (do_write) {
        gdn_store_typed(conv_state, st_base + write_slot, xv, conv_st_dtype);
    }
    return gdn_silu(acc);
}

static constexpr int GDN_MAX_HEAD_SLOTS = 256;
__device__ float g_gdn_tmp_o[GDN_MAX_HEAD_SLOTS * 128];
__device__ int g_gdn_done[GDN_MAX_HEAD_SLOTS];

static constexpr int GDN_GEMV_MAX_SPLIT_N = 256;
__device__ float g_gemv_part[GDN_GEMV_MAX_SPLIT_N * 2];
__device__ int g_gemv_done[GDN_GEMV_MAX_SPLIT_N];

__device__ __forceinline__ void gdn_st_cg_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ float gdn_ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 gdn_ldg_noalloc_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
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
    return *ptr;
#endif
}

__device__ __forceinline__ float4 gdn_ldg_noalloc_f4(const float4* __restrict__ ptr) {
    const uint4 raw = gdn_ldg_noalloc_u4(reinterpret_cast<const uint4*>(ptr));
    return make_float4(
        __uint_as_float(raw.x),
        __uint_as_float(raw.y),
        __uint_as_float(raw.z),
        __uint_as_float(raw.w));
}

__device__ __forceinline__ void gdn_stg_cs_u4(uint4* __restrict__ ptr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stg_cs_f4(float4* __restrict__ ptr, float4 val) {
    const uint4 raw = make_uint4(
        __float_as_uint(val.x),
        __float_as_uint(val.y),
        __float_as_uint(val.z),
        __float_as_uint(val.w));
    gdn_stg_cs_u4(reinterpret_cast<uint4*>(ptr), raw);
}

__device__ __forceinline__ float2 gdn_u32_to_bf16x2_f32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v);
    return __bfloat1622float2(b2);
#else
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
#endif
}

__device__ __forceinline__ void gdn_unpack_bf16_u4(
    uint4 raw, float4& lo, float4& hi) {
    const float2 p0 = gdn_u32_to_bf16x2_f32(raw.x);
    const float2 p1 = gdn_u32_to_bf16x2_f32(raw.y);
    const float2 p2 = gdn_u32_to_bf16x2_f32(raw.z);
    const float2 p3 = gdn_u32_to_bf16x2_f32(raw.w);
    lo = make_float4(p0.x, p0.y, p1.x, p1.y);
    hi = make_float4(p2.x, p2.y, p3.x, p3.y);
}

__device__ __forceinline__ uint4 gdn_pack_bf16_sr_u4(
    float4 lo, float4 hi, uint32_t row_col_seed) {
    const uint32_t b0 = gdn_bf16_sr_u16(lo.x, row_col_seed ^ 0u);
    const uint32_t b1 = gdn_bf16_sr_u16(lo.y, row_col_seed ^ 1u);
    const uint32_t b2 = gdn_bf16_sr_u16(lo.z, row_col_seed ^ 2u);
    const uint32_t b3 = gdn_bf16_sr_u16(lo.w, row_col_seed ^ 3u);
    const uint32_t b4 = gdn_bf16_sr_u16(hi.x, row_col_seed ^ 4u);
    const uint32_t b5 = gdn_bf16_sr_u16(hi.y, row_col_seed ^ 5u);
    const uint32_t b6 = gdn_bf16_sr_u16(hi.z, row_col_seed ^ 6u);
    const uint32_t b7 = gdn_bf16_sr_u16(hi.w, row_col_seed ^ 7u);
    return make_uint4(
        b0 | (b1 << 16),
        b2 | (b3 << 16),
        b4 | (b5 << 16),
        b6 | (b7 << 16));
}

__device__ __forceinline__ int32_t gdn_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
#endif
}

__device__ __forceinline__ float gdn_bf16x2_dot_f32(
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

__device__ __forceinline__ void gdn_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Multi-CTA-per-head single-pass register-cached 128x128 GDN decode kernel.
// S_SPLITS in {1, 2, 4} partitions the 128 state columns into COL_CHUNK = 128 / S_SPLITS
// disjoint columns per CTA (512 / S_SPLITS threads).
// STATE_BF16=false: 16 row-groups x (COL_CHUNK/4) float4s (8 rows x 4 cols = 32 regs).
// STATE_BF16=true:  32 row-groups x (COL_CHUNK/8) uint4s  (4 rows x 8 cols = 32 regs,
//   all recurrence math in FP32 registers, lowbias32 stochastic rounding on store).
// FUSE_AB=true: computes orthogonal-FWHT-rotated INT8 in_proj_ab inside prologue idle warps
//   in parallel with conv1d, eliminating separate bf16_skinny_gemv launches and normed_out writes.
template <bool FUSE_CONV1D, bool STATE_BF16, bool FUSE_AB, int S_SPLITS>
__global__ void __launch_bounds__(512 / S_SPLITS, S_SPLITS)
gdn_decode_step_128_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state,
    void* __restrict__ out,
    const int8_t* __restrict__ out_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    void* __restrict__ conv_state,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    const void* __restrict__ pos_ptr,
    const int8_t* __restrict__ ab_x_i8,
    const float* __restrict__ ab_x_sc,
    const int8_t* __restrict__ ab_w_rot_i8,
    const float* __restrict__ ab_row_sc,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int out_sub64,
    int conv_kernel_size,
    int conv_st_dtype,
    int conv_w_dtype,
    int conv_bias_dtype,
    int pos_is_i64,
    int ab_hidden_dim,
    int ab_sub64) {
    static constexpr int COL_CHUNK = 128 / S_SPLITS;
    static constexpr int VEC_ELEMS = STATE_BF16 ? 8 : 4;
    static constexpr int COL_VECS = COL_CHUNK / VEC_ELEMS;
    static constexpr int ROW_GROUPS = STATE_BF16 ? 32 : 16;
    static constexpr int ROWS_PER_THREAD = 128 / ROW_GROUPS;
    static constexpr int BLOCK_THREADS = 512 / S_SPLITS;
    static constexpr int AB_WARP_BASE = (S_SPLITS == 4) ? 0 : 4;
    static constexpr int AB_N_WARPS = (S_SPLITS == 4) ? 4 : ((BLOCK_THREADS >> 5) - 4);

    const int hv = static_cast<int>(blockIdx.x) / S_SPLITS;
    const int split_id = static_cast<int>(blockIdx.x) - hv * S_SPLITS;
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t qkv_base = static_cast<int64_t>(bs) * qkv_stride;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    uint32_t pos_val = 0u;
    int write_slot = 0;
    if constexpr (FUSE_CONV1D || STATE_BF16) {
        if (pos_ptr != nullptr) {
            const int64_t pos_raw = pos_is_i64
                ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
            pos_val = static_cast<uint32_t>(pos_raw);
            if constexpr (FUSE_CONV1D) {
                write_slot = static_cast<int>(pos_raw % conv_kernel_size);
                if (write_slot < 0) {
                    write_slot += conv_kernel_size;
                }
            }
        }
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_buf[ROW_GROUPS * COL_CHUNK];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_ab_a[12];
    __shared__ float sh_ab_b[12];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ int sh_is_last;

    // 1. Load & L2-normalize q and k using tid < 128 (warps 0..3).
    // Ring-buffer conv1d reads only slots != write_slot; only (hv % kv_repeat == 0 && split_id == 0)
    // writes conv_state[write_slot] for Q/K, making multi-CTA conv1d strictly race-free.
    // In parallel (for S_SPLITS in {1, 2}), idle warps 4..(N_WARPS-1) compute fused
    // orthogonal-FWHT-rotated INT8 in_proj_ab via dp4a.s32.s32 before the single barrier.
    if (tid < 128) {
        float qv;
        float kv;
        if constexpr (FUSE_CONV1D) {
            const bool write_qk = ((hv % kv_repeat) == 0) && (split_id == 0);
            const int64_t q_c = static_cast<int64_t>(hk) * 128 + tid;
            const int64_t k_c = key_dim + static_cast<int64_t>(hk) * 128 + tid;
            qv = gdn_conv1d_ring_silu(
                qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, q_c,
                conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                conv_w_dtype, conv_bias_dtype, write_qk);
            kv = gdn_conv1d_ring_silu(
                qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, k_c,
                conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                conv_w_dtype, conv_bias_dtype, write_qk);
        } else {
            qv = gdn_load_typed(qkv, qkv_base + static_cast<int64_t>(hk) * 128 + tid, qkv_dtype);
            kv = gdn_load_typed(qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * 128 + tid, qkv_dtype);
        }
        sh_q[tid] = qv;
        sh_k[tid] = kv;
        float q_sq = qv * qv;
        float k_sq = kv * kv;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
        }
        if (lane == 0) {
            sh_reduce[warp_id] = q_sq;
            sh_reduce[4 + warp_id] = k_sq;
        }
    }
    if constexpr (FUSE_AB) {
        if (warp_id >= AB_WARP_BASE) {
            const int ab_wid = warp_id - AB_WARP_BASE;
            const int n_chunks128 = ab_hidden_dim >> 7;
            const int n_sc_groups = ab_sub64 ? (ab_hidden_dim >> 6) : n_chunks128;
            const uint32_t* __restrict__ x_u32 =
                reinterpret_cast<const uint32_t*>(ab_x_i8 + static_cast<int64_t>(bs) * ab_hidden_dim);
            const float* __restrict__ x_sc_row =
                ab_x_sc + static_cast<int64_t>(bs) * n_sc_groups;
            const uint32_t* __restrict__ w_a_u32 =
                reinterpret_cast<const uint32_t*>(
                    ab_w_rot_i8 + (static_cast<int64_t>(hv) * 2 + 0) * ab_hidden_dim);
            const uint32_t* __restrict__ w_b_u32 =
                reinterpret_cast<const uint32_t*>(
                    ab_w_rot_i8 + (static_cast<int64_t>(hv) * 2 + 1) * ab_hidden_dim);
            float acc_a = 0.0f;
            float acc_b = 0.0f;
            for (int c = ab_wid; c < n_chunks128; c += AB_N_WARPS) {
                const int off = c * 32 + lane;
                const uint32_t xv = __ldg(x_u32 + off);
                const uint32_t wa = __ldg(w_a_u32 + off);
                const uint32_t wb = __ldg(w_b_u32 + off);
                const int32_t da = gdn_dp4a_s8(wa, xv, 0);
                const int32_t db = gdn_dp4a_s8(wb, xv, 0);
                const float xs = __ldg(x_sc_row + (ab_sub64 ? (c * 2 + (lane >> 4)) : c));
                acc_a = fmaf(static_cast<float>(da), xs, acc_a);
                acc_b = fmaf(static_cast<float>(db), xs, acc_b);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                acc_a += __shfl_xor_sync(0xFFFFFFFFu, acc_a, d);
                acc_b += __shfl_xor_sync(0xFFFFFFFFu, acc_b, d);
            }
            if (lane == 0) {
                sh_ab_a[ab_wid] = acc_a;
                sh_ab_b[ab_wid] = acc_b;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float tot_q = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
        const float tot_k = sh_reduce[4] + sh_reduce[5] + sh_reduce[6] + sh_reduce[7];
        sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(128)
        sh_reduce[1] = rsqrtf(tot_k + 1e-6f);
        float a_val;
        float b_val;
        if constexpr (FUSE_AB) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            #pragma unroll
            for (int w = 0; w < AB_N_WARPS; ++w) {
                sum_a += sh_ab_a[w];
                sum_b += sh_ab_b[w];
            }
            a_val = sum_a * ab_row_sc[hv * 2 + 0];
            b_val = sum_b * ab_row_sc[hv * 2 + 1];
        } else {
            a_val = gdn_load_typed(a_in, head_slot, a_dtype);
            b_val = gdn_load_typed(b_in, head_slot, b_dtype);
        }
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        const float g_val = -expf(alog_val) * gdn_softplus(a_val + dt_val);
        sh_decay = expf(g_val);
        sh_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();
    if (tid < 128) {
        sh_q[tid] *= sh_reduce[0];
        sh_k[tid] *= sh_reduce[1];
    }
    __syncthreads();

    const float decay = sh_decay;
    const float beta = sh_beta;

    // 2. Single-pass coalesced 16-byte streaming read of S[hv, 128, col_base : col_base + COL_CHUNK].
    const int64_t s_head_off = head_slot * static_cast<int64_t>(128 * 128);
    const int rg = tid / COL_VECS;
    const int cv = tid & (COL_VECS - 1);
    const int col_base = split_id * COL_CHUNK;
    const int col_local = cv * VEC_ELEMS;
    const int col_global = col_base + col_local;
    const int row0 = rg * ROWS_PER_THREAD;

    float4 s_reg[8];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* __restrict__ s_head_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(state) + s_head_off;
        float pkv0 = 0.0f, pkv1 = 0.0f, pkv2 = 0.0f, pkv3 = 0.0f;
        float pkv4 = 0.0f, pkv5 = 0.0f, pkv6 = 0.0f, pkv7 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = row0 + r;
            const uint4 raw = gdn_ldg_noalloc_u4(
                reinterpret_cast<const uint4*>(s_head_bf16 + i * 128 + col_global));
            float4 sv_lo, sv_hi;
            gdn_unpack_bf16_u4(raw, sv_lo, sv_hi);
            sv_lo.x *= decay; sv_lo.y *= decay; sv_lo.z *= decay; sv_lo.w *= decay;
            sv_hi.x *= decay; sv_hi.y *= decay; sv_hi.z *= decay; sv_hi.w *= decay;
            s_reg[r * 2 + 0] = sv_lo;
            s_reg[r * 2 + 1] = sv_hi;
            const float ki = sh_k[i];
            pkv0 = fmaf(sv_lo.x, ki, pkv0);
            pkv1 = fmaf(sv_lo.y, ki, pkv1);
            pkv2 = fmaf(sv_lo.z, ki, pkv2);
            pkv3 = fmaf(sv_lo.w, ki, pkv3);
            pkv4 = fmaf(sv_hi.x, ki, pkv4);
            pkv5 = fmaf(sv_hi.y, ki, pkv5);
            pkv6 = fmaf(sv_hi.z, ki, pkv6);
            pkv7 = fmaf(sv_hi.w, ki, pkv7);
        }
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local) =
            make_float4(pkv0, pkv1, pkv2, pkv3);
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local + 4) =
            make_float4(pkv4, pkv5, pkv6, pkv7);
    } else {
        const float* __restrict__ s_head_f32 =
            reinterpret_cast<const float*>(state) + s_head_off;
        float pkv0 = 0.0f, pkv1 = 0.0f, pkv2 = 0.0f, pkv3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = row0 + r;
            float4 sv = gdn_ldg_noalloc_f4(
                reinterpret_cast<const float4*>(s_head_f32 + i * 128 + col_global));
            sv.x *= decay;
            sv.y *= decay;
            sv.z *= decay;
            sv.w *= decay;
            s_reg[r] = sv;
            const float ki = sh_k[i];
            pkv0 = fmaf(sv.x, ki, pkv0);
            pkv1 = fmaf(sv.y, ki, pkv1);
            pkv2 = fmaf(sv.z, ki, pkv2);
            pkv3 = fmaf(sv.w, ki, pkv3);
        }
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local) =
            make_float4(pkv0, pkv1, pkv2, pkv3);
    }
    __syncthreads();

    // 3. Reduce kv_mem and compute delta for this split's disjoint COL_CHUNK V channels.
    if (tid < COL_CHUNK) {
        float kv_mem = 0.0f;
        #pragma unroll
        for (int g = 0; g < ROW_GROUPS; ++g) {
            kv_mem += sh_buf[g * COL_CHUNK + tid];
        }
        const int col_g = col_base + tid;
        float v_j;
        if constexpr (FUSE_CONV1D) {
            const int64_t v_c = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col_g;
            v_j = gdn_conv1d_ring_silu(
                qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, v_c,
                conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                conv_w_dtype, conv_bias_dtype, true);
        } else {
            const int64_t v_off = qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * 128 + col_g;
            v_j = gdn_load_typed(qkv, v_off, qkv_dtype);
        }
        sh_delta[tid] = (v_j - kv_mem) * beta;
    }
    __syncthreads();

    // 4. Rank-1 state update, coalesced 16-byte streaming writeback, and partial out accumulation.
    if constexpr (STATE_BF16) {
        __nv_bfloat16* __restrict__ s_head_bf16 =
            reinterpret_cast<__nv_bfloat16*>(state) + s_head_off;
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state);
        const uint32_t layer_salt =
            (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
            (static_cast<uint32_t>(bs) * 0x85ebca6bu);
        const uint32_t base_seed =
            (pos_val * 2654435761u) ^ layer_salt ^ (static_cast<uint32_t>(hv) << 14);
        const float4 d4_lo = *reinterpret_cast<const float4*>(sh_delta + col_local);
        const float4 d4_hi = *reinterpret_cast<const float4*>(sh_delta + col_local + 4);
        float pout0 = 0.0f, pout1 = 0.0f, pout2 = 0.0f, pout3 = 0.0f;
        float pout4 = 0.0f, pout5 = 0.0f, pout6 = 0.0f, pout7 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = row0 + r;
            const float ki = sh_k[i];
            const float qi = sh_q[i];
            float4 sv_lo = s_reg[r * 2 + 0];
            float4 sv_hi = s_reg[r * 2 + 1];
            sv_lo.x = fmaf(ki, d4_lo.x, sv_lo.x);
            sv_lo.y = fmaf(ki, d4_lo.y, sv_lo.y);
            sv_lo.z = fmaf(ki, d4_lo.z, sv_lo.z);
            sv_lo.w = fmaf(ki, d4_lo.w, sv_lo.w);
            sv_hi.x = fmaf(ki, d4_hi.x, sv_hi.x);
            sv_hi.y = fmaf(ki, d4_hi.y, sv_hi.y);
            sv_hi.z = fmaf(ki, d4_hi.z, sv_hi.z);
            sv_hi.w = fmaf(ki, d4_hi.w, sv_hi.w);
            const uint32_t row_col_seed =
                base_seed ^ (static_cast<uint32_t>(i) << 7) ^ static_cast<uint32_t>(col_global);
            const uint4 packed = gdn_pack_bf16_sr_u4(sv_lo, sv_hi, row_col_seed);
            gdn_stg_cs_u4(
                reinterpret_cast<uint4*>(s_head_bf16 + i * 128 + col_global), packed);
            pout0 = fmaf(sv_lo.x, qi, pout0);
            pout1 = fmaf(sv_lo.y, qi, pout1);
            pout2 = fmaf(sv_lo.z, qi, pout2);
            pout3 = fmaf(sv_lo.w, qi, pout3);
            pout4 = fmaf(sv_hi.x, qi, pout4);
            pout5 = fmaf(sv_hi.y, qi, pout5);
            pout6 = fmaf(sv_hi.z, qi, pout6);
            pout7 = fmaf(sv_hi.w, qi, pout7);
        }
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local) =
            make_float4(pout0, pout1, pout2, pout3);
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local + 4) =
            make_float4(pout4, pout5, pout6, pout7);
    } else {
        float* __restrict__ s_head_f32 =
            reinterpret_cast<float*>(state) + s_head_off;
        const float4 d4 = *reinterpret_cast<const float4*>(sh_delta + col_local);
        float pout0 = 0.0f, pout1 = 0.0f, pout2 = 0.0f, pout3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = row0 + r;
            const float ki = sh_k[i];
            const float qi = sh_q[i];
            float4 sv = s_reg[r];
            sv.x = fmaf(ki, d4.x, sv.x);
            sv.y = fmaf(ki, d4.y, sv.y);
            sv.z = fmaf(ki, d4.z, sv.z);
            sv.w = fmaf(ki, d4.w, sv.w);
            gdn_stg_cs_f4(
                reinterpret_cast<float4*>(s_head_f32 + i * 128 + col_global), sv);
            pout0 = fmaf(sv.x, qi, pout0);
            pout1 = fmaf(sv.y, qi, pout1);
            pout2 = fmaf(sv.z, qi, pout2);
            pout3 = fmaf(sv.w, qi, pout3);
        }
        *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local) =
            make_float4(pout0, pout1, pout2, pout3);
    }
    __syncthreads();

    // 5. Assemble full 128-element head output out_j in tid < 128.
    float out_j = 0.0f;
    if constexpr (S_SPLITS == 1) {
        if (tid < 128) {
            #pragma unroll
            for (int g = 0; g < ROW_GROUPS; ++g) {
                out_j += sh_buf[g * 128 + tid];
            }
        }
    } else {
        if (tid < COL_CHUNK) {
            float out_part = 0.0f;
            #pragma unroll
            for (int g = 0; g < ROW_GROUPS; ++g) {
                out_part += sh_buf[g * COL_CHUNK + tid];
            }
            gdn_st_cg_f32(&g_gdn_tmp_o[head_slot * 128 + col_base + tid], out_part);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const int prev = atomicAdd(&g_gdn_done[head_slot], 1);
            sh_is_last = (prev == S_SPLITS - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_is_last == 0) {
            return;
        }
        if (tid == 0) {
            atomicExch(&g_gdn_done[head_slot], 0);
        }
        if (tid < 128) {
            out_j = gdn_ld_cg_f32(&g_gdn_tmp_o[head_slot * 128 + tid]);
        }
    }

    // 6. Fused Qwen3_5RMSNormGated(out_j, z_j) in tid < 128 (4 warps).
    if (tid < 128) {
        float out_sq = out_j * out_j;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, d);
        }
        if (lane == 0) {
            sh_reduce[warp_id] = out_sq;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
        sh_reduce[0] = rsqrtf(tot * 0.0078125f + norm_eps);
    }
    __syncthreads();

    if (tid < 128) {
        const int64_t z_off = static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * 128 + tid;
        const float inv_rms = sh_reduce[0];
        const float nw = gdn_load_typed(norm_w, tid, nw_dtype);
        const float zv = gdn_load_typed(z, z_off, z_dtype);
        const float normed = out_j * inv_rms * nw * gdn_silu(zv);
        if (out_i8 != nullptr) {
            sh_delta[tid] = normed;
        } else {
            gdn_store_typed(out, z_off, normed, qkv_dtype);
        }
    }
    if (out_i8 == nullptr) {
        __syncthreads();
        gdn_pdl_trigger();
        return;
    }
    __syncthreads();

    // 7. Optional fused signs + FWHT + INT8 quantization for out_proj (warp 0).
    if (tid < 32) {
        const int64_t head_base = static_cast<int64_t>(hv) * 128;
        const int c0 = lane * 4;
        const float4 r = reinterpret_cast<const float4*>(sh_delta)[lane];
        float v0 = r.x * static_cast<float>(out_signs[head_base + c0 + 0]);
        float v1 = r.y * static_cast<float>(out_signs[head_base + c0 + 1]);
        float v2 = r.z * static_cast<float>(out_signs[head_base + c0 + 2]);
        float v3 = r.w * static_cast<float>(out_signs[head_base + c0 + 3]);

        int8_t* dst_i8 = out_i8 + head_slot * 128;
        if (out_sub64 != 0) {
            gdn_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            }
            const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) out_sc[head_slot * 2 + 0] = sc;
            if (lane == 16) out_sc[head_slot * 2 + 1] = sc;
            int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
            int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
            int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
            int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
            reinterpret_cast<uint32_t*>(dst_i8)[lane] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        } else {
            gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            }
            const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) out_sc[head_slot] = sc;
            int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
            int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
            int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
            int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
            reinterpret_cast<uint32_t*>(dst_i8)[lane] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
    }
    __syncthreads();
    gdn_pdl_trigger();
}

// Coalesced BF16 skinny GEMV for M=1: y[n] = sum_k w[n, k] * x[k] with K % 8 == 0.
// Grid: (N * SPLIT_K), Block: 128 threads (4 warps). Streams w with L1::no_allocate uint4
// while keeping x hot in L1 cache across all output rows.
template <int SPLIT_K>
__global__ void __launch_bounds__(128, 4)
bf16_skinny_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int k_in) {
    const int n = static_cast<int>(blockIdx.x) / SPLIT_K;
    const int split_id = static_cast<int>(blockIdx.x) - n * SPLIT_K;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k8 = k_in >> 3;
    int k_start = 0;
    int k_end = k8;
    if constexpr (SPLIT_K == 2) {
        const int k_half = k8 >> 1;
        k_start = (split_id == 0) ? 0 : k_half;
        k_end = (split_id == 0) ? k_half : k8;
    }

    const uint4* __restrict__ w_row =
        reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(n) * k_in);
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int k = k_start + tid;
    for (; k + 128 < k_end; k += 256) {
        const uint4 w0 = gdn_ldg_noalloc_u4(w_row + k);
        const uint4 x0 = x_u4[k];
        const uint4 w1 = gdn_ldg_noalloc_u4(w_row + k + 128);
        const uint4 x1 = x_u4[k + 128];
        acc0 = gdn_bf16x2_dot_f32(w0.x, x0.x, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.y, x0.y, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.z, x0.z, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.w, x0.w, acc0);
        acc1 = gdn_bf16x2_dot_f32(w1.x, x1.x, acc1);
        acc1 = gdn_bf16x2_dot_f32(w1.y, x1.y, acc1);
        acc1 = gdn_bf16x2_dot_f32(w1.z, x1.z, acc1);
        acc1 = gdn_bf16x2_dot_f32(w1.w, x1.w, acc1);
    }
    for (; k < k_end; k += 128) {
        const uint4 w0 = gdn_ldg_noalloc_u4(w_row + k);
        const uint4 x0 = x_u4[k];
        acc0 = gdn_bf16x2_dot_f32(w0.x, x0.x, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.y, x0.y, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.z, x0.z, acc0);
        acc0 = gdn_bf16x2_dot_f32(w0.w, x0.w, acc0);
    }

    float sum = acc0 + acc1;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, delta);
    }

    __shared__ float sh_warp[4];
    if (lane == 0) {
        sh_warp[warp_id] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        const float tot = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        if constexpr (SPLIT_K == 1) {
            out_bf16[n] = __float2bfloat16(tot);
        } else {
            gdn_st_cg_f32(&g_gemv_part[n * 2 + split_id], tot);
            __threadfence();
            const int prev = atomicAdd(&g_gemv_done[n], 1);
            if (prev == 1) {
                atomicExch(&g_gemv_done[n], 0);
                const float p0 = gdn_ld_cg_f32(&g_gemv_part[n * 2 + 0]);
                const float p1 = gdn_ld_cg_f32(&g_gemv_part[n * 2 + 1]);
                out_bf16[n] = __float2bfloat16(p0 + p1);
            }
        }
    }
    __syncthreads();
    gdn_pdl_trigger();
}

// Single-launch register-resident 128x128 GDN prefill chunk kernel.
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols).
// Loads state[bs, hv, 128, 128] into FP32 s_reg[32] ONCE at kernel entry, loops over
// t = 0..seq_m-1 keeping s_reg[32] entirely in registers, and writes back ONCE at exit
// (with lowbias32 stochastic rounding when STATE_BF16 is true).
template <bool STATE_BF16>
__global__ void gdn_prefill_chunk_128_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state,
    void* __restrict__ out,
    int seq_m,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;      // 0..3
    const int col = tid & 127;    // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;

    const int64_t bs_seq_base = static_cast<int64_t>(bs) * seq_m;
    const int64_t q_head_off = static_cast<int64_t>(hk) * 128 + col;
    const int64_t k_head_off = key_dim + q_head_off;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;
    const int64_t z_head_off = static_cast<int64_t>(hv) * 128 + col;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_buf[512];   // [4, 128]
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ float sh_inv_rms;

    // Load recurrent state S[bs, hv, 128, 128] into 32 registers ONCE at entry.
    const int64_t s_head_off =
        (static_cast<int64_t>(bs) * num_v_heads + hv) * static_cast<int64_t>(128 * 128);

    float s_reg[32];
    const int row0 = rg * 32;
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* __restrict__ s_head_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(state) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = __bfloat162float(s_head_bf16[(row0 + r) * 128 + col]);
        }
    } else {
        const float* __restrict__ s_head_f32 =
            reinterpret_cast<const float*>(state) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = s_head_f32[(row0 + r) * 128 + col];
        }
    }

    // Cache token-invariant head parameters once before the sequence loop.
    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    if (tid == 0) {
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        neg_exp_alog = -expf(alog_val);
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
    }

    float nw = 0.0f;
    if (rg == 0) {
        nw = gdn_load_typed(norm_w, col, nw_dtype);
    }

    for (int t = 0; t < seq_m; ++t) {
        const int64_t tok_idx = bs_seq_base + t;
        const int64_t qkv_base = tok_idx * qkv_stride;

        // 1. Load & L2-normalize q and k using row-group 0 (tid < 128, 4 warps).
        if (rg == 0) {
            const float qv = gdn_load_typed(qkv, qkv_base + q_head_off, qkv_dtype);
            const float kv = gdn_load_typed(qkv, qkv_base + k_head_off, qkv_dtype);
            sh_q[col] = qv;
            sh_k[col] = kv;
            float q_sq = qv * qv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (lane == 0) {
                sh_reduce[warp_id] = q_sq;
                sh_reduce[4 + warp_id] = k_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_q = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            const float tot_k = sh_reduce[4] + sh_reduce[5] + sh_reduce[6] + sh_reduce[7];
            sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(128)
            sh_reduce[1] = rsqrtf(tot_k + 1e-6f);
            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_in, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_in, h_idx, b_dtype);
            const float g_val = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_decay = expf(g_val);
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        if (rg == 0) {
            sh_q[col] *= sh_reduce[0];
            sh_k[col] *= sh_reduce[1];
        }
        __syncthreads();

        const float decay = sh_decay;
        const float beta = sh_beta;

        // 2. Decay s_reg in registers and accumulate kv_mem = S^T k.
        float partial_kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int i = row0 + r;
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            partial_kv = fmaf(sv, sh_k[i], partial_kv);
        }
        sh_buf[rg * 128 + col] = partial_kv;
        __syncthreads();

        if (rg == 0) {
            const float kv_mem =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            const float v_j = gdn_load_typed(qkv, qkv_base + v_head_off, qkv_dtype);
            sh_delta[col] = (v_j - kv_mem) * beta;
        }
        __syncthreads();

        // 3. Rank-1 state update IN REGISTERS and accumulate out = S^T q.
        const float delta_j = sh_delta[col];
        float partial_out = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int i = row0 + r;
            const float s_new = fmaf(sh_k[i], delta_j, s_reg[r]);
            s_reg[r] = s_new;
            partial_out = fmaf(s_new, sh_q[i], partial_out);
        }
        sh_buf[rg * 128 + col] = partial_out;
        __syncthreads();

        // 4. Fused Qwen3_5RMSNormGated(out_j, z_j) in row-group 0 (tid < 128).
        float out_j = 0.0f;
        if (rg == 0) {
            out_j = sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            float out_sq = out_j * out_j;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, d);
            }
            if (lane == 0) {
                sh_reduce[warp_id] = out_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            sh_inv_rms = rsqrtf(tot * 0.0078125f + norm_eps);
        }
        __syncthreads();

        if (rg == 0) {
            const int64_t z_off = tok_idx * val_dim + z_head_off;
            const float inv_rms = sh_inv_rms;
            const float zv = gdn_load_typed(z, z_off, z_dtype);
            const float normed = out_j * inv_rms * nw * gdn_silu(zv);
            gdn_store_typed(out, z_off, normed, qkv_dtype);
        }
        __syncthreads();
    }

    // Write updated recurrent state S[bs, hv, 128, 128] back to HBM ONCE at exit.
    if constexpr (STATE_BF16) {
        __nv_bfloat16* __restrict__ s_head_bf16 =
            reinterpret_cast<__nv_bfloat16*>(state) + s_head_off;
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state);
        const uint32_t layer_salt =
            (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
            (static_cast<uint32_t>(bs) * 0x85ebca6bu);
        const uint32_t base_seed =
            (static_cast<uint32_t>(seq_m) * 2654435761u) ^
            layer_salt ^
            (static_cast<uint32_t>(hv) << 14) ^
            static_cast<uint32_t>(col);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int i = row0 + r;
            s_head_bf16[i * 128 + col] =
                gdn_bf16_sr_store(s_reg[r], base_seed ^ (static_cast<uint32_t>(i) << 7));
        }
    } else {
        float* __restrict__ s_head_f32 =
            reinterpret_cast<float*>(state) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_head_f32[(row0 + r) * 128 + col] = s_reg[r];
        }
    }
}

// General single-launch GDN prefill chunk kernel for head_k_dim <= 256, head_v_dim <= 256.
// Grid: (num_v_heads, batch_sz), Block: power-of-2 threads >= head_v_dim (up to 256).
__global__ void gdn_prefill_chunk_general_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state,
    void* __restrict__ out,
    int seq_m,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int state_is_bf16) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t bs_seq_base = static_cast<int64_t>(bs) * seq_m;

    const int64_t s_head_off =
        (static_cast<int64_t>(bs) * num_v_heads + hv) *
        static_cast<int64_t>(head_k_dim) * head_v_dim;
    float* __restrict__ s_head_f32 = reinterpret_cast<float*>(state) + s_head_off;
    __nv_bfloat16* __restrict__ s_head_bf16 =
        reinterpret_cast<__nv_bfloat16*>(state) + s_head_off;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state);
    const uint32_t layer_salt =
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(bs) * 0x85ebca6bu);

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ float sh_inv_rms;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    float inv_sqrt_dk = 0.0f;
    if (tid == 0) {
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        neg_exp_alog = -expf(alog_val);
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        inv_sqrt_dk = rsqrtf(static_cast<float>(head_k_dim));
    }
    const float nw = (tid < head_v_dim) ? gdn_load_typed(norm_w, tid, nw_dtype) : 0.0f;

    for (int t = 0; t < seq_m; ++t) {
        const int64_t tok_idx = bs_seq_base + t;
        const int64_t qkv_base = tok_idx * qkv_stride;

        // 1. Load q and k for head hk and compute L2-norm + q scale in FP32.
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
            const float qv = gdn_load_typed(
                qkv, qkv_base + static_cast<int64_t>(hk) * head_k_dim + i, qkv_dtype);
            const float kv = gdn_load_typed(
                qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + i, qkv_dtype);
            sh_q[i] = qv;
            sh_k[i] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
        }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, delta);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, delta);
        }
        if (lane == 0) {
            sh_reduce[warp_id] = q_sq;
        }
        __syncthreads();
        if (tid == 0) {
            float tot_q = 0.0f;
            for (int w = 0; w < n_warps; ++w) tot_q += sh_reduce[w];
            sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * inv_sqrt_dk;
        }
        __syncthreads();
        const float q_scale = sh_reduce[0];
        __syncthreads();

        if (lane == 0) {
            sh_reduce[warp_id] = k_sq;
        }
        __syncthreads();
        if (tid == 0) {
            float tot_k = 0.0f;
            for (int w = 0; w < n_warps; ++w) tot_k += sh_reduce[w];
            sh_reduce[0] = rsqrtf(tot_k + 1e-6f);

            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_in, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_in, h_idx, b_dtype);
            const float g_val = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_decay = expf(g_val);
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        const float k_scale = sh_reduce[0];
        const float decay = sh_decay;
        const float beta = sh_beta;

        for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
            sh_q[i] *= q_scale;
            sh_k[i] *= k_scale;
        }
        __syncthreads();

        // 2. Coalesced column streaming over S[head_k_dim, head_v_dim].
        const int64_t v_off =
            qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid;
        const int64_t z_off =
            tok_idx * val_dim + static_cast<int64_t>(hv) * head_v_dim + tid;

        const float v_j = (tid < head_v_dim) ? gdn_load_typed(qkv, v_off, qkv_dtype) : 0.0f;

        float kv_mem = 0.0f;
        if (tid < head_v_dim) {
            for (int i = 0; i < head_k_dim; ++i) {
                const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
                const float s_cur = state_is_bf16
                    ? __bfloat162float(s_head_bf16[pos])
                    : s_head_f32[pos];
                const float s_ij = s_cur * decay;
                kv_mem = fmaf(s_ij, sh_k[i], kv_mem);
            }
        }

        const float delta_j = (v_j - kv_mem) * beta;

        float out_j = 0.0f;
        if (tid < head_v_dim) {
            const uint32_t base_seed =
                (static_cast<uint32_t>(t) * 2654435761u) ^
                layer_salt ^
                (static_cast<uint32_t>(hv) << 14) ^
                static_cast<uint32_t>(tid);
            for (int i = 0; i < head_k_dim; ++i) {
                const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
                const float s_cur = state_is_bf16
                    ? __bfloat162float(s_head_bf16[pos])
                    : s_head_f32[pos];
                const float s_new = fmaf(s_cur, decay, sh_k[i] * delta_j);
                if (state_is_bf16) {
                    s_head_bf16[pos] =
                        gdn_bf16_sr_store(s_new, base_seed ^ (static_cast<uint32_t>(i) << 7));
                } else {
                    s_head_f32[pos] = s_new;
                }
                out_j = fmaf(s_new, sh_q[i], out_j);
            }
        }

        // 3. Fused Qwen3_5RMSNormGated(out_j, z_j)
        float out_sq = (tid < head_v_dim) ? (out_j * out_j) : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, delta);
        }
        if (lane == 0) {
            sh_reduce[warp_id] = out_sq;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < n_warps; ++w) tot += sh_reduce[w];
            sh_inv_rms = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
        }
        __syncthreads();

        if (tid < head_v_dim) {
            const float zv = gdn_load_typed(z, z_off, z_dtype);
            const float normed = out_j * sh_inv_rms * nw * gdn_silu(zv);
            gdn_store_typed(out, z_off, normed, qkv_dtype);
        }
        __syncthreads();
    }
}

torch::Tensor mate_cuda_causal_conv1d_update(
    torch::Tensor x_new,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    bool apply_silu) {
    TORCH_CHECK(x_new.is_cuda() && conv_state.is_cuda() && weight.is_cuda(),
                "causal_conv1d_update inputs must be CUDA tensors");
    TORCH_CHECK(conv_state.dim() == 3, "conv_state must have shape [B, C, K]");
    const int64_t batch_sz = conv_state.size(0);
    const int64_t channels = conv_state.size(1);
    const int64_t kernel_size = conv_state.size(2);
    TORCH_CHECK(x_new.numel() == batch_sz * channels, "x_new numel mismatch");
    TORCH_CHECK(weight.numel() == channels * kernel_size, "weight numel mismatch");
    TORCH_CHECK(conv_state.is_contiguous(), "conv_state must be contiguous for in-place update");

    c10::cuda::CUDAGuard device_guard(x_new.device());
    auto x_c = x_new.contiguous();
    auto w_c = weight.contiguous();
    auto y_out = torch::empty_like(x_c);

    torch::Tensor b_c;
    const void* b_ptr = nullptr;
    int b_dtype = 0;
    if (bias.has_value() && bias.value().defined() && bias.value().numel() > 0) {
        b_c = bias.value().contiguous();
        TORCH_CHECK(b_c.is_cuda() && b_c.numel() == channels, "bias numel mismatch");
        b_ptr = b_c.data_ptr();
        b_dtype = gdn_dtype_to_code(b_c.scalar_type());
    }

    const int64_t total = batch_sz * channels;
    const int threads = 256;
    const int grid = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    causal_conv1d_update_kernel<<<grid, threads, 0, stream>>>(
        x_c.data_ptr(),
        conv_state.data_ptr(),
        w_c.data_ptr(),
        b_ptr,
        y_out.data_ptr(),
        static_cast<int>(batch_sz),
        static_cast<int>(channels),
        static_cast<int>(kernel_size),
        gdn_dtype_to_code(x_c.scalar_type()),
        gdn_dtype_to_code(conv_state.scalar_type()),
        gdn_dtype_to_code(w_c.scalar_type()),
        b_dtype,
        apply_silu ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_out;
}

static inline int gdn_select_splits_128(int64_t batch_sz, int64_t num_v_heads) {
    const int64_t head_slots = batch_sz * num_v_heads;
    if (head_slots <= 0 || head_slots > GDN_MAX_HEAD_SLOTS) {
        return 1;
    }
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    // On Ada L4 (sm_count < 100, e.g. 58 SMs, 48 heads): S_SPLITS=1 gives 48 CTAs
    // (0.83 waves) with zero __threadfence(), zero atomicAdd, and zero scratch traffic.
    if (eff_sm < 100) {
        return 1;
    }
    // Keep S_SPLITS=4 only when all splits fit in a single wave (e.g. <= 32 heads on 188 SMs).
    if (head_slots * 4 <= eff_sm) {
        return 4;
    }
    // On Blackwell (188 SMs, 48 heads): S_SPLITS=2 gives 96 CTAs = exact single wave
    // instead of 192 > 188 4-CTA wave-2 cliff.
    if (head_slots * 2 <= eff_sm) {
        return 2;
    }
    return 1;
}

template <bool FUSE_CONV1D, bool STATE_BF16, bool FUSE_AB>
static void dispatch_gdn_decode_step_128_typed(
    int splits,
    int64_t batch_sz,
    int64_t num_v_heads,
    cudaStream_t stream,
    const void* qkv,
    const void* z,
    const void* a_in,
    const void* b_in,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* state,
    void* out,
    const int8_t* out_signs,
    int8_t* out_i8,
    float* out_sc,
    void* conv_state,
    const void* conv_weight,
    const void* conv_bias,
    const void* pos_ptr,
    const int8_t* ab_x_i8,
    const float* ab_x_sc,
    const int8_t* ab_w_rot_i8,
    const float* ab_row_sc,
    int num_k_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int out_sub64,
    int conv_kernel_size,
    int conv_st_dtype,
    int conv_w_dtype,
    int conv_bias_dtype,
    int pos_is_i64,
    int ab_hidden_dim,
    int ab_sub64) {
    if (splits == 4) {
        const dim3 grid(static_cast<unsigned int>(num_v_heads * 4),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, STATE_BF16, FUSE_AB, 4><<<grid, 128, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64);
    } else if (splits == 2) {
        const dim3 grid(static_cast<unsigned int>(num_v_heads * 2),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, STATE_BF16, FUSE_AB, 2><<<grid, 256, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_v_heads),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, STATE_BF16, FUSE_AB, 1><<<grid, 512, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool FUSE_CONV1D, bool FUSE_AB>
static void dispatch_gdn_decode_step_128(
    bool state_is_bf16,
    int splits,
    int64_t batch_sz,
    int64_t num_v_heads,
    cudaStream_t stream,
    const void* qkv,
    const void* z,
    const void* a_in,
    const void* b_in,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* state,
    void* out,
    const int8_t* out_signs,
    int8_t* out_i8,
    float* out_sc,
    void* conv_state,
    const void* conv_weight,
    const void* conv_bias,
    const void* pos_ptr,
    const int8_t* ab_x_i8,
    const float* ab_x_sc,
    const int8_t* ab_w_rot_i8,
    const float* ab_row_sc,
    int num_k_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int out_sub64,
    int conv_kernel_size,
    int conv_st_dtype,
    int conv_w_dtype,
    int conv_bias_dtype,
    int pos_is_i64,
    int ab_hidden_dim,
    int ab_sub64) {
    if (state_is_bf16) {
        dispatch_gdn_decode_step_128_typed<FUSE_CONV1D, true, FUSE_AB>(
            splits, batch_sz, num_v_heads, stream,
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64);
    } else {
        dispatch_gdn_decode_step_128_typed<FUSE_CONV1D, false, FUSE_AB>(
            splits, batch_sz, num_v_heads, stream,
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64);
    }
}

torch::Tensor mate_cuda_gdn_decode_step(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps) {
    TORCH_CHECK(qkv.is_cuda() && z.is_cuda() && a.is_cuda() && b.is_cuda() && state.is_cuda(),
                "gdn_decode_step inputs must be CUDA tensors");
    const bool state_is_bf16 = (state.scalar_type() == torch::kBFloat16);
    TORCH_CHECK((state.scalar_type() == torch::kFloat32 || state_is_bf16) &&
                state.is_contiguous(),
                "state must be contiguous float32 or bfloat16 [B, H_v, D_k, D_v]");
    TORCH_CHECK(head_k_dim <= 256 && head_v_dim <= 256, "head dims must be <= 256");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");

    const int64_t batch_sz = state.size(0);
    const int64_t val_dim = num_v_heads * head_v_dim;

    c10::cuda::CUDAGuard device_guard(qkv.device());
    auto qkv_c = qkv.contiguous();
    auto z_c = z.contiguous();
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto out = torch::empty({batch_sz, val_dim}, qkv_c.options());

    if (batch_sz == 0) {
        return out;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (head_k_dim == 128 && head_v_dim == 128) {
        const int splits = gdn_select_splits_128(batch_sz, num_v_heads);
        dispatch_gdn_decode_step_128<false, false>(
            state_is_bf16,
            splits,
            batch_sz,
            num_v_heads,
            stream,
            qkv_c.data_ptr(),
            z_c.data_ptr(),
            a_c.data_ptr(),
            b_c.data_ptr(),
            alog_c.data_ptr(),
            dt_c.data_ptr(),
            nw_c.data_ptr(),
            state.data_ptr(),
            out.data_ptr(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            static_cast<int>(num_k_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()),
            gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()),
            gdn_dtype_to_code(b_c.scalar_type()),
            gdn_dtype_to_code(alog_c.scalar_type()),
            gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()),
            static_cast<float>(norm_eps),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0);
        return out;
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));

    int threads = 32;
    while (threads < head_v_dim && threads < 256) {
        threads <<= 1;
    }

    gdn_decode_step_kernel<<<grid, threads, 0, stream>>>(
        qkv_c.data_ptr(),
        z_c.data_ptr(),
        a_c.data_ptr(),
        b_c.data_ptr(),
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        nw_c.data_ptr(),
        state.data_ptr(),
        out.data_ptr(),
        static_cast<int>(num_k_heads),
        static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim),
        static_cast<int>(head_v_dim),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(z_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        gdn_dtype_to_code(nw_c.scalar_type()),
        static_cast<float>(norm_eps),
        state_is_bf16 ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor mate_cuda_gdn_prefill_chunk(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps) {
    TORCH_CHECK(qkv.is_cuda() && z.is_cuda() && a.is_cuda() && b.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && norm_w.is_cuda() && state.is_cuda(),
                "gdn_prefill_chunk inputs must be CUDA tensors");
    const bool state_is_bf16 = (state.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(state.dim() == 4 &&
                (state.scalar_type() == torch::kFloat32 || state_is_bf16) &&
                state.is_contiguous(),
                "state must be contiguous float32 or bfloat16 [B, H_v, D_k, D_v]");
    TORCH_CHECK(qkv.dim() == 3, "qkv must have shape [B, M, 2*H_k*D_k + H_v*D_v]");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(head_k_dim > 0 && head_v_dim > 0 && head_k_dim <= 256 && head_v_dim <= 256,
                "head dims must be in [1, 256]");

    const int64_t batch_sz = state.size(0);
    const int64_t seq_m = qkv.size(1);
    const int64_t key_dim = num_k_heads * head_k_dim;
    const int64_t val_dim = num_v_heads * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;

    TORCH_CHECK(state.size(1) == num_v_heads && state.size(2) == head_k_dim &&
                state.size(3) == head_v_dim,
                "state shape must be [B, H_v, D_k, D_v]");
    TORCH_CHECK(qkv.size(0) == batch_sz && qkv.size(2) == qkv_stride,
                "qkv shape mismatch");
    TORCH_CHECK(z.numel() == batch_sz * seq_m * val_dim, "z numel mismatch");
    TORCH_CHECK(a.numel() == batch_sz * seq_m * num_v_heads, "a numel mismatch");
    TORCH_CHECK(b.numel() == batch_sz * seq_m * num_v_heads, "b numel mismatch");
    TORCH_CHECK(A_log.numel() == num_v_heads, "A_log numel mismatch");
    TORCH_CHECK(dt_bias.numel() == num_v_heads, "dt_bias numel mismatch");
    TORCH_CHECK(norm_w.numel() == head_v_dim, "norm_w numel mismatch");

    c10::cuda::CUDAGuard device_guard(qkv.device());
    auto qkv_c = qkv.contiguous();
    auto z_c = z.contiguous();
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto out = torch::empty({batch_sz, seq_m, val_dim}, qkv_c.options());

    if (batch_sz == 0 || seq_m == 0) {
        return out;
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (head_k_dim == 128 && head_v_dim == 128) {
        if (state_is_bf16) {
            gdn_prefill_chunk_128_kernel<true><<<grid, 512, 0, stream>>>(
                qkv_c.data_ptr(),
                z_c.data_ptr(),
                a_c.data_ptr(),
                b_c.data_ptr(),
                alog_c.data_ptr(),
                dt_c.data_ptr(),
                nw_c.data_ptr(),
                state.data_ptr(),
                out.data_ptr(),
                static_cast<int>(seq_m),
                static_cast<int>(num_k_heads),
                static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()),
                gdn_dtype_to_code(z_c.scalar_type()),
                gdn_dtype_to_code(a_c.scalar_type()),
                gdn_dtype_to_code(b_c.scalar_type()),
                gdn_dtype_to_code(alog_c.scalar_type()),
                gdn_dtype_to_code(dt_c.scalar_type()),
                gdn_dtype_to_code(nw_c.scalar_type()),
                static_cast<float>(norm_eps));
        } else {
            gdn_prefill_chunk_128_kernel<false><<<grid, 512, 0, stream>>>(
                qkv_c.data_ptr(),
                z_c.data_ptr(),
                a_c.data_ptr(),
                b_c.data_ptr(),
                alog_c.data_ptr(),
                dt_c.data_ptr(),
                nw_c.data_ptr(),
                state.data_ptr(),
                out.data_ptr(),
                static_cast<int>(seq_m),
                static_cast<int>(num_k_heads),
                static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()),
                gdn_dtype_to_code(z_c.scalar_type()),
                gdn_dtype_to_code(a_c.scalar_type()),
                gdn_dtype_to_code(b_c.scalar_type()),
                gdn_dtype_to_code(alog_c.scalar_type()),
                gdn_dtype_to_code(dt_c.scalar_type()),
                gdn_dtype_to_code(nw_c.scalar_type()),
                static_cast<float>(norm_eps));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    int threads = 32;
    while (threads < head_v_dim && threads < 256) {
        threads <<= 1;
    }

    gdn_prefill_chunk_general_kernel<<<grid, threads, 0, stream>>>(
        qkv_c.data_ptr(),
        z_c.data_ptr(),
        a_c.data_ptr(),
        b_c.data_ptr(),
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        nw_c.data_ptr(),
        state.data_ptr(),
        out.data_ptr(),
        static_cast<int>(seq_m),
        static_cast<int>(num_k_heads),
        static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim),
        static_cast<int>(head_v_dim),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(z_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        gdn_dtype_to_code(nw_c.scalar_type()),
        static_cast<float>(norm_eps),
        state_is_bf16 ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> mate_cuda_gdn_decode_step_fwht_i8(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t subspace_dim,
    double norm_eps) {
    TORCH_CHECK(head_k_dim == 128 && head_v_dim == 128,
                "gdn_decode_step_fwht_i8 requires head_k_dim == 128 and head_v_dim == 128");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "gdn_decode_step_fwht_i8 requires subspace_dim in {64, 128}");
    TORCH_CHECK(qkv.is_cuda() && z.is_cuda() && a.is_cuda() && b.is_cuda() && state.is_cuda(),
                "gdn_decode_step_fwht_i8 inputs must be CUDA tensors");
    const bool state_is_bf16 = (state.scalar_type() == torch::kBFloat16);
    TORCH_CHECK((state.scalar_type() == torch::kFloat32 || state_is_bf16) &&
                state.is_contiguous(),
                "state must be contiguous float32 or bfloat16 [B, H_v, D_k, D_v]");
    TORCH_CHECK(out_signs.is_cuda() && out_signs.scalar_type() == torch::kInt8,
                "out_signs must be CUDA int8");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");

    const int64_t batch_sz = state.size(0);
    const int64_t val_dim = num_v_heads * 128;
    const int64_t n_groups = val_dim / subspace_dim;
    TORCH_CHECK(out_signs.numel() >= val_dim, "out_signs too small");

    c10::cuda::CUDAGuard device_guard(qkv.device());
    auto qkv_c = qkv.contiguous();
    auto z_c = z.contiguous();
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto signs_c = out_signs.contiguous();

    auto out_i8 = torch::empty({batch_sz, 1, val_dim}, qkv_c.options().dtype(torch::kInt8));
    auto out_sc = torch::empty({batch_sz, 1, n_groups}, qkv_c.options().dtype(torch::kFloat32));

    if (batch_sz == 0) {
        return {out_i8, out_sc};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int splits = gdn_select_splits_128(batch_sz, num_v_heads);

    dispatch_gdn_decode_step_128<false, false>(
        state_is_bf16,
        splits,
        batch_sz,
        num_v_heads,
        stream,
        qkv_c.data_ptr(),
        z_c.data_ptr(),
        a_c.data_ptr(),
        b_c.data_ptr(),
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        nw_c.data_ptr(),
        state.data_ptr(),
        nullptr,
        signs_c.data_ptr<int8_t>(),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        static_cast<int>(num_k_heads),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(z_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        gdn_dtype_to_code(nw_c.scalar_type()),
        static_cast<float>(norm_eps),
        (subspace_dim == 64) ? 1 : 0,
        0,
        0,
        0,
        0,
        0,
        0,
        0);
    return {out_i8, out_sc};
}

std::vector<torch::Tensor> mate_cuda_conv1d_gdn_decode_step_fwht_i8(
    torch::Tensor qkv_raw,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor pos_t,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t subspace_dim,
    double norm_eps) {
    TORCH_CHECK(head_k_dim == 128 && head_v_dim == 128,
                "conv1d_gdn_decode_step_fwht_i8 requires head_k_dim == 128 and head_v_dim == 128");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "conv1d_gdn_decode_step_fwht_i8 requires subspace_dim in {64, 128}");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(qkv_raw.is_cuda() && conv_state.is_cuda() && conv_weight.is_cuda() &&
                pos_t.is_cuda() && z.is_cuda() && a.is_cuda() && b.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && norm_w.is_cuda() && state.is_cuda(),
                "conv1d_gdn_decode_step_fwht_i8 inputs must be CUDA tensors");
    const bool state_is_bf16 = (state.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(state.dim() == 4 &&
                (state.scalar_type() == torch::kFloat32 || state_is_bf16) &&
                state.is_contiguous(),
                "state must be contiguous float32 or bfloat16 [B, H_v, D_k, D_v]");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous(),
                "conv_state must be contiguous [B, C, K]");
    TORCH_CHECK(out_signs.is_cuda() && out_signs.scalar_type() == torch::kInt8,
                "out_signs must be CUDA int8");
    TORCH_CHECK(pos_t.numel() >= 1 &&
                (pos_t.scalar_type() == torch::kInt64 || pos_t.scalar_type() == torch::kInt32),
                "pos_t must be CUDA int64 or int32 with at least 1 element");

    const int64_t batch_sz = state.size(0);
    const int64_t key_dim = num_k_heads * 128;
    const int64_t val_dim = num_v_heads * 128;
    const int64_t channels = key_dim * 2 + val_dim;
    const int64_t kernel_size = conv_state.size(2);
    const int64_t n_groups = val_dim / subspace_dim;

    TORCH_CHECK(state.size(1) == num_v_heads && state.size(2) == 128 && state.size(3) == 128,
                "state shape must be [B, H_v, 128, 128]");
    TORCH_CHECK(conv_state.size(0) == batch_sz && conv_state.size(1) == channels && kernel_size >= 1,
                "conv_state shape must be [B, 2*H_k*128 + H_v*128, K] with K >= 1");
    TORCH_CHECK(qkv_raw.numel() == batch_sz * channels, "qkv_raw numel mismatch");
    TORCH_CHECK(conv_weight.numel() == channels * kernel_size, "conv_weight numel mismatch");
    TORCH_CHECK(z.numel() == batch_sz * val_dim, "z numel mismatch");
    TORCH_CHECK(a.numel() == batch_sz * num_v_heads, "a numel mismatch");
    TORCH_CHECK(b.numel() == batch_sz * num_v_heads, "b numel mismatch");
    TORCH_CHECK(A_log.numel() == num_v_heads, "A_log numel mismatch");
    TORCH_CHECK(dt_bias.numel() == num_v_heads, "dt_bias numel mismatch");
    TORCH_CHECK(norm_w.numel() == 128, "norm_w numel mismatch");
    TORCH_CHECK(out_signs.numel() >= val_dim, "out_signs too small");

    c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    auto qkv_c = qkv_raw.contiguous();
    auto cw_c = conv_weight.contiguous();
    auto pos_c = pos_t.contiguous();
    auto z_c = z.contiguous();
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto signs_c = out_signs.contiguous();

    torch::Tensor cb_c;
    const void* cb_ptr = nullptr;
    int cb_dtype = 0;
    if (conv_bias.has_value() && conv_bias.value().defined() && conv_bias.value().numel() > 0) {
        cb_c = conv_bias.value().contiguous();
        TORCH_CHECK(cb_c.is_cuda() && cb_c.numel() == channels,
                    "conv_bias must be CUDA with numel == channels");
        cb_ptr = cb_c.data_ptr();
        cb_dtype = gdn_dtype_to_code(cb_c.scalar_type());
    }

    auto out_i8 = torch::empty({batch_sz, 1, val_dim}, qkv_c.options().dtype(torch::kInt8));
    auto out_sc = torch::empty({batch_sz, 1, n_groups}, qkv_c.options().dtype(torch::kFloat32));

    if (batch_sz == 0) {
        return {out_i8, out_sc};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int splits = gdn_select_splits_128(batch_sz, num_v_heads);

    dispatch_gdn_decode_step_128<true, false>(
        state_is_bf16,
        splits,
        batch_sz,
        num_v_heads,
        stream,
        qkv_c.data_ptr(),
        z_c.data_ptr(),
        a_c.data_ptr(),
        b_c.data_ptr(),
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        nw_c.data_ptr(),
        state.data_ptr(),
        nullptr,
        signs_c.data_ptr<int8_t>(),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        conv_state.data_ptr(),
        cw_c.data_ptr(),
        cb_ptr,
        pos_c.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        static_cast<int>(num_k_heads),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(z_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        gdn_dtype_to_code(nw_c.scalar_type()),
        static_cast<float>(norm_eps),
        (subspace_dim == 64) ? 1 : 0,
        static_cast<int>(kernel_size),
        gdn_dtype_to_code(conv_state.scalar_type()),
        gdn_dtype_to_code(cw_c.scalar_type()),
        cb_dtype,
        (pos_c.scalar_type() == torch::kInt64) ? 1 : 0,
        0,
        0);
    return {out_i8, out_sc};
}

std::vector<torch::Tensor> mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8(
    torch::Tensor qkv_raw,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor pos_t,
    torch::Tensor z,
    torch::Tensor x_i8,
    torch::Tensor x_sc,
    torch::Tensor ab_w_rot_i8,
    torch::Tensor ab_row_sc,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t ab_subspace_dim,
    int64_t out_subspace_dim,
    double norm_eps) {
    TORCH_CHECK(head_k_dim == 128 && head_v_dim == 128,
                "conv1d_gdn_ab_decode_step_fwht_i8 requires head_k_dim == 128 and head_v_dim == 128");
    TORCH_CHECK(ab_subspace_dim == 64 || ab_subspace_dim == 128,
                "conv1d_gdn_ab_decode_step_fwht_i8 requires ab_subspace_dim in {64, 128}");
    TORCH_CHECK(out_subspace_dim == 64 || out_subspace_dim == 128,
                "conv1d_gdn_ab_decode_step_fwht_i8 requires out_subspace_dim in {64, 128}");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(qkv_raw.is_cuda() && conv_state.is_cuda() && conv_weight.is_cuda() &&
                pos_t.is_cuda() && z.is_cuda() && x_i8.is_cuda() && x_sc.is_cuda() &&
                ab_w_rot_i8.is_cuda() && ab_row_sc.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && norm_w.is_cuda() && state.is_cuda(),
                "conv1d_gdn_ab_decode_step_fwht_i8 inputs must be CUDA tensors");
    const bool state_is_bf16 = (state.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(state.dim() == 4 &&
                (state.scalar_type() == torch::kFloat32 || state_is_bf16) &&
                state.is_contiguous(),
                "state must be contiguous float32 or bfloat16 [B, H_v, D_k, D_v]");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous(),
                "conv_state must be contiguous [B, C, K]");
    TORCH_CHECK(x_i8.scalar_type() == torch::kInt8 && x_sc.scalar_type() == torch::kFloat32,
                "x_i8 must be int8 and x_sc must be float32");
    TORCH_CHECK(ab_w_rot_i8.dim() == 3 && ab_w_rot_i8.scalar_type() == torch::kInt8 &&
                ab_w_rot_i8.size(0) == num_v_heads && ab_w_rot_i8.size(1) == 2,
                "ab_w_rot_i8 must have shape [H_v, 2, H] int8");
    const int64_t hidden_dim = ab_w_rot_i8.size(2);
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % 128) == 0,
                "ab_w_rot_i8 hidden_dim must be a positive multiple of 128");
    TORCH_CHECK(ab_row_sc.scalar_type() == torch::kFloat32 &&
                ab_row_sc.numel() == num_v_heads * 2,
                "ab_row_sc must be float32 with numel == H_v * 2");
    TORCH_CHECK(out_signs.is_cuda() && out_signs.scalar_type() == torch::kInt8,
                "out_signs must be CUDA int8");
    TORCH_CHECK(pos_t.numel() >= 1 &&
                (pos_t.scalar_type() == torch::kInt64 || pos_t.scalar_type() == torch::kInt32),
                "pos_t must be CUDA int64 or int32 with at least 1 element");

    const int64_t batch_sz = state.size(0);
    const int64_t key_dim = num_k_heads * 128;
    const int64_t val_dim = num_v_heads * 128;
    const int64_t channels = key_dim * 2 + val_dim;
    const int64_t kernel_size = conv_state.size(2);
    const int64_t n_out_groups = val_dim / out_subspace_dim;
    const int64_t n_ab_groups = hidden_dim / ab_subspace_dim;

    TORCH_CHECK(state.size(1) == num_v_heads && state.size(2) == 128 && state.size(3) == 128,
                "state shape must be [B, H_v, 128, 128]");
    TORCH_CHECK(conv_state.size(0) == batch_sz && conv_state.size(1) == channels && kernel_size >= 1,
                "conv_state shape must be [B, 2*H_k*128 + H_v*128, K] with K >= 1");
    TORCH_CHECK(qkv_raw.numel() == batch_sz * channels, "qkv_raw numel mismatch");
    TORCH_CHECK(conv_weight.numel() == channels * kernel_size, "conv_weight numel mismatch");
    TORCH_CHECK(z.numel() == batch_sz * val_dim, "z numel mismatch");
    TORCH_CHECK(x_i8.numel() == batch_sz * hidden_dim, "x_i8 numel mismatch");
    TORCH_CHECK(x_sc.numel() == batch_sz * n_ab_groups, "x_sc numel mismatch");
    TORCH_CHECK(A_log.numel() == num_v_heads, "A_log numel mismatch");
    TORCH_CHECK(dt_bias.numel() == num_v_heads, "dt_bias numel mismatch");
    TORCH_CHECK(norm_w.numel() == 128, "norm_w numel mismatch");
    TORCH_CHECK(out_signs.numel() >= val_dim, "out_signs too small");

    c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    auto qkv_c = qkv_raw.contiguous();
    auto cw_c = conv_weight.contiguous();
    auto pos_c = pos_t.contiguous();
    auto z_c = z.contiguous();
    auto xi8_c = x_i8.contiguous();
    auto xsc_c = x_sc.contiguous();
    auto abw_c = ab_w_rot_i8.contiguous();
    auto absc_c = ab_row_sc.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto signs_c = out_signs.contiguous();

    torch::Tensor cb_c;
    const void* cb_ptr = nullptr;
    int cb_dtype = 0;
    if (conv_bias.has_value() && conv_bias.value().defined() && conv_bias.value().numel() > 0) {
        cb_c = conv_bias.value().contiguous();
        TORCH_CHECK(cb_c.is_cuda() && cb_c.numel() == channels,
                    "conv_bias must be CUDA with numel == channels");
        cb_ptr = cb_c.data_ptr();
        cb_dtype = gdn_dtype_to_code(cb_c.scalar_type());
    }

    auto out_i8 = torch::empty({batch_sz, 1, val_dim}, qkv_c.options().dtype(torch::kInt8));
    auto out_sc = torch::empty({batch_sz, 1, n_out_groups}, qkv_c.options().dtype(torch::kFloat32));

    if (batch_sz == 0) {
        return {out_i8, out_sc};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int splits = gdn_select_splits_128(batch_sz, num_v_heads);

    dispatch_gdn_decode_step_128<true, true>(
        state_is_bf16,
        splits,
        batch_sz,
        num_v_heads,
        stream,
        qkv_c.data_ptr(),
        z_c.data_ptr(),
        nullptr,
        nullptr,
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        nw_c.data_ptr(),
        state.data_ptr(),
        nullptr,
        signs_c.data_ptr<int8_t>(),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        conv_state.data_ptr(),
        cw_c.data_ptr(),
        cb_ptr,
        pos_c.data_ptr(),
        xi8_c.data_ptr<int8_t>(),
        xsc_c.data_ptr<float>(),
        abw_c.data_ptr<int8_t>(),
        absc_c.data_ptr<float>(),
        static_cast<int>(num_k_heads),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(z_c.scalar_type()),
        0,
        0,
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        gdn_dtype_to_code(nw_c.scalar_type()),
        static_cast<float>(norm_eps),
        (out_subspace_dim == 64) ? 1 : 0,
        static_cast<int>(kernel_size),
        gdn_dtype_to_code(conv_state.scalar_type()),
        gdn_dtype_to_code(cw_c.scalar_type()),
        cb_dtype,
        (pos_c.scalar_type() == torch::kInt64) ? 1 : 0,
        static_cast<int>(hidden_dim),
        (ab_subspace_dim == 64) ? 1 : 0);
    return {out_i8, out_sc};
}

torch::Tensor mate_cuda_bf16_skinny_gemv(
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    c10::optional<torch::Tensor> out_bf16_opt) {
    TORCH_CHECK(x_bf16.is_cuda() && w_bf16.is_cuda(),
                "bf16_skinny_gemv inputs must be CUDA tensors");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 &&
                w_bf16.scalar_type() == torch::kBFloat16,
                "bf16_skinny_gemv requires bfloat16 tensors");
    TORCH_CHECK(w_bf16.dim() == 2, "w_bf16 must have shape [N, K]");

    const int64_t n_out = w_bf16.size(0);
    const int64_t k_in = w_bf16.size(1);
    TORCH_CHECK(k_in > 0 && (k_in % 8) == 0,
                "bf16_skinny_gemv requires K > 0 and K % 8 == 0");
    TORCH_CHECK(x_bf16.numel() == k_in,
                "bf16_skinny_gemv requires M=1 input with numel == K");

    c10::cuda::CUDAGuard device_guard(x_bf16.device());
    auto x_c = x_bf16.contiguous();
    auto w_c = w_bf16.contiguous();
    if ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15u) != 0u) {
        x_c = x_c.clone();
    }
    if ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15u) != 0u) {
        w_c = w_c.clone();
    }

    torch::Tensor out;
    if (out_bf16_opt.has_value() && out_bf16_opt.value().defined() &&
        out_bf16_opt.value().numel() > 0) {
        out = out_bf16_opt.value();
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 &&
                    out.is_contiguous(),
                    "out_bf16 must be a contiguous CUDA bfloat16 tensor");
        TORCH_CHECK(out.numel() == n_out, "out_bf16 numel must equal N");
    } else {
        out = torch::empty({1, n_out}, x_c.options());
    }

    if (n_out == 0) {
        return out;
    }

    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const int64_t k8 = k_in >> 3;
    const bool use_split2 = (n_out <= GDN_GEMV_MAX_SPLIT_N && n_out < eff_sm && k8 >= 256);

    const __nv_bfloat16* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>());
    const __nv_bfloat16* w_ptr =
        reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>());
    __nv_bfloat16* out_ptr =
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (use_split2) {
        bf16_skinny_gemv_kernel<2><<<static_cast<unsigned int>(n_out * 2), 128, 0, stream>>>(
            x_ptr, w_ptr, out_ptr, static_cast<int>(k_in));
    } else {
        bf16_skinny_gemv_kernel<1><<<static_cast<unsigned int>(n_out), 128, 0, stream>>>(
            x_ptr, w_ptr, out_ptr, static_cast<int>(k_in));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// ReplaySSM + PACE + H2-GDN FP8 checkpoint fold, read-only tree verify, and
// CUDA-Graph-safe device-side DICE/greedy verification & state advance.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float gdn_e4m3fn_to_f32(uint8_t u) {
    const uint32_t sign = (static_cast<uint32_t>(u) & 0x80u) << 24;
    const uint32_t exp4 = (static_cast<uint32_t>(u) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(u) & 0x07u;
    if (exp4 == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp4 == 15u && mant == 7u) {
        return 0.0f;
    }
    const uint32_t f32_bits = sign | ((exp4 + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t gdn_f32_to_e4m3fn(float x) {
    if (!(x == x)) {
        return 0u;
    }
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (ax < (1.0f / 64.0f)) {
        const int q = static_cast<int>(rintf(ax * 512.0f));
        if (q >= 8) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(q));
    }
    const uint32_t bits = __float_as_uint(ax);
    int exp_f32 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = bits & 0x7FFFFFu;
    uint32_t mant = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp_f32 += 1;
        }
    }
    const int exp4 = exp_f32 + 7;
    if (exp4 > 15 || (exp4 == 15 && mant >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp4) << 3) | mant);
}

__device__ __forceinline__ void gdn_fwht_128_warp0(float* sh_vec, int lane) {
    const float4 r = reinterpret_cast<const float4*>(sh_vec)[lane];
    float v0 = r.x;
    float v1 = r.y;
    float v2 = r.z;
    float v3 = r.w;
    gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
    reinterpret_cast<float4*>(sh_vec)[lane] = make_float4(v0, v1, v2, v3);
}

__device__ __forceinline__ float gdn_dice_u01(int64_t seed, int64_t idx) {
    uint64_t z =
        (static_cast<uint64_t>(idx) + static_cast<uint64_t>(seed)) ^ 0x517CC1B727220A95ULL;
    z = (z ^ (z >> 30)) * 0x1CE4E5B958476D1DULL;
    z = (z ^ (z >> 27)) * 0x2545F4914F6CDD1DULL;
    z = z ^ (z >> 31);
    const float mant = static_cast<float>(z & 0xFFFFFFULL);
    return (mant + 0.5f) * (1.0f / 16777216.0f);
}

// ReplaySSM + PACE + H2-GDN FP8 checkpoint fold.
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols).
// Keeps S_hat = H_128 S H_128 in registers s_reg[32] across all W_valid pending tokens,
// applies PACE decay-aware clipping, and quantizes to per-row E4M3FN ONCE at exit.
__global__ void __launch_bounds__(512, 1)
gdn_replay_fold_h2_fp8_kernel(
    const void* __restrict__ tape_qkv,
    const void* __restrict__ tape_a,
    const void* __restrict__ tape_b,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    uint8_t* __restrict__ state_fp8,
    float* __restrict__ state_row_scale,
    const int32_t* __restrict__ tape_len_t,
    int tape_cap,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    float pace_clip_alpha) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;      // 0..3
    const int col = tid & 127;    // 0..127
    const int warp_in_rg = col >> 5;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int w_valid = tape_len_t[bs];
    if (w_valid <= 0) {
        return;
    }
    if (w_valid > tape_cap) {
        w_valid = tape_cap;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t bs_tape_base = static_cast<int64_t>(bs) * tape_cap;
    const int64_t k_head_off = key_dim + static_cast<int64_t>(hk) * 128 + col;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;

    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    uint8_t* __restrict__ s_fp8_head = state_fp8 + head_slot * static_cast<int64_t>(128 * 128);
    float* __restrict__ s_sc_head = state_row_scale + head_slot * 128;

    float s_reg[32];
    const int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int row_idx = row0 + r;
        const float rsc = s_sc_head[row_idx];
        s_reg[r] = gdn_e4m3fn_to_f32(s_fp8_head[row_idx * 128 + col]) * rsc;
    }

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
    }

    float last_decay = 1.0f;
    for (int t = 0; t < w_valid; ++t) {
        const int64_t tok_idx = bs_tape_base + t;
        const int64_t qkv_base = tok_idx * qkv_stride;

        if (rg == 0) {
            const float kv = gdn_load_typed(tape_qkv, qkv_base + k_head_off, qkv_dtype);
            const float vv = gdn_load_typed(tape_qkv, qkv_base + v_head_off, qkv_dtype);
            sh_k[col] = kv;
            sh_v[col] = vv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (lane == 0) {
                sh_reduce[warp_id] = k_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(tape_a, h_idx, a_dtype);
            const float b_val = gdn_load_typed(tape_b, h_idx, b_dtype);
            const float g_val = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_decay = expf(g_val);
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        if (rg == 0) {
            sh_k[col] *= sh_reduce[0];
        }
        __syncthreads();
        // Transform k and v into H_128 basis in warp 0 so S_hat = H S H stays conjugated.
        if (tid < 32) {
            gdn_fwht_128_warp0(sh_k, lane);
            gdn_fwht_128_warp0(sh_v, lane);
        }
        __syncthreads();

        const float decay = sh_decay;
        const float beta = sh_beta;
        last_decay = decay;

        float partial_kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            partial_kv = fmaf(sv, sh_k[row0 + r], partial_kv);
        }
        sh_buf[rg * 128 + col] = partial_kv;
        __syncthreads();

        if (rg == 0) {
            const float kv_mem =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            sh_delta[col] = (sh_v[col] - kv_mem) * beta;
        }
        __syncthreads();

        const float delta_j = sh_delta[col];
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = fmaf(sh_k[row0 + r], delta_j, s_reg[r]);
        }
        __syncthreads();
    }

    // PACE decay-aware clipping + per-row E4M3FN quantization (unrolled: zero spill).
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int row_idx = row0 + r;
        float val = s_reg[r];
        if (pace_clip_alpha > 0.0f) {
            val = fmaxf(-pace_clip_alpha, fminf(pace_clip_alpha, val));
        }
        float sq = val * val;
        float am = fabsf(val);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
        }
        if (lane == 0) {
            sh_buf[rg * 8 + warp_in_rg] = sq;
            sh_buf[rg * 8 + 4 + warp_in_rg] = am;
        }
        __syncthreads();
        const float tot_sq =
            sh_buf[rg * 8 + 0] + sh_buf[rg * 8 + 1] + sh_buf[rg * 8 + 2] + sh_buf[rg * 8 + 3];
        float row_amax = fmaxf(
            fmaxf(sh_buf[rg * 8 + 4], sh_buf[rg * 8 + 5]),
            fmaxf(sh_buf[rg * 8 + 6], sh_buf[rg * 8 + 7]));
        if (pace_clip_alpha <= 0.0f) {
            const float row_rms = sqrtf(tot_sq * 0.0078125f);
            const float clip_lim = fmaxf(row_rms * (5.0f + 3.0f * last_decay), 1e-6f);
            if (row_amax > clip_lim) {
                val = fmaxf(-clip_lim, fminf(clip_lim, val));
                row_amax = clip_lim;
            }
        }
        const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        s_fp8_head[row_idx * 128 + col] = gdn_f32_to_e4m3fn(val * inv_scale);
        if (col == 0) {
            s_sc_head[row_idx] = row_scale;
        }
        __syncthreads();
    }
    gdn_pdl_trigger();
}

// Helper to reload read-only checkpoint state into s_reg[32] (unrolled, zero spill).
// STATE_MODE: 0 = FP32, 1 = H2-FP8 (E4M3FN), 2 = BF16.
template <int STATE_MODE>
__device__ __forceinline__ void gdn_load_ckpt_128(
    const void* __restrict__ state_ckpt,
    const float* __restrict__ state_row_scale,
    int64_t head_slot,
    int row0,
    int col,
    float (&s_reg)[32]) {
    if constexpr (STATE_MODE == 1) {
        const uint8_t* __restrict__ s_fp8 =
            reinterpret_cast<const uint8_t*>(state_ckpt) + head_slot * static_cast<int64_t>(128 * 128);
        const float* __restrict__ s_sc = state_row_scale + head_slot * 128;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            s_reg[r] = gdn_e4m3fn_to_f32(s_fp8[row_idx * 128 + col]) * s_sc[row_idx];
        }
    } else if constexpr (STATE_MODE == 2) {
        const __nv_bfloat16* __restrict__ s_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(state_ckpt) + head_slot * static_cast<int64_t>(128 * 128);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = __bfloat162float(s_bf16[(row0 + r) * 128 + col]);
        }
    } else {
        const float* __restrict__ s_f32 =
            reinterpret_cast<const float*>(state_ckpt) + head_slot * static_cast<int64_t>(128 * 128);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = s_f32[(row0 + r) * 128 + col];
        }
    }
}

// ReplaySSM read-only tree-verify forward emitting [B, M, val_dim] FWHT-int8 outputs.
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols).
// NEVER writes to state_ckpt => O(1) tree rollback with zero state cloning.
template <int STATE_MODE>
__global__ void __launch_bounds__(512, 1)
gdn_tree_verify_fwht_i8_128_kernel(
    const void* __restrict__ qkv_tree,
    const void* __restrict__ z_tree,
    const void* __restrict__ a_tree,
    const void* __restrict__ b_tree,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    const void* __restrict__ state_ckpt,
    const float* __restrict__ state_row_scale,
    const void* __restrict__ tape_qkv,
    const void* __restrict__ tape_a,
    const void* __restrict__ tape_b,
    const int32_t* __restrict__ tape_len_t,
    const int32_t* __restrict__ parent_idx_t,
    const int8_t* __restrict__ out_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int m_tok,
    int tape_cap,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int tape_qkv_dtype,
    int tape_a_dtype,
    int tape_b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    float norm_eps,
    int out_sub64) {
    static constexpr bool IS_H2_FP8 = (STATE_MODE == 1);
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;
    const int col = tid & 127;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t q_head_off = static_cast<int64_t>(hk) * 128 + col;
    const int64_t k_head_off = key_dim + q_head_off;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;
    const int64_t z_head_off = static_cast<int64_t>(hv) * 128 + col;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const int64_t bs_tape_base = static_cast<int64_t>(bs) * tape_cap;
    const int64_t bs_tree_base = static_cast<int64_t>(bs) * m_tok;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ float sh_inv_rms;
    __shared__ int sh_parent[16];
    __shared__ int sh_path[16];
    __shared__ int sh_path_len;

    if (tid < m_tok && tid < 16) {
        sh_parent[tid] = parent_idx_t[tid];
    }
    int w_valid = (tape_len_t != nullptr && tape_cap > 0) ? tape_len_t[bs] : 0;
    if (w_valid < 0) w_valid = 0;
    if (w_valid > tape_cap) w_valid = tape_cap;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
    }
    float nw = 0.0f;
    if (rg == 0) {
        nw = gdn_load_typed(norm_w, col, nw_dtype);
    }
    __syncthreads();

    const int row0 = rg * 32;
    float s_reg[32];

    auto replay_pending_tape = [&]() {
        gdn_load_ckpt_128<STATE_MODE>(state_ckpt, state_row_scale, head_slot, row0, col, s_reg);
        for (int t = 0; t < w_valid; ++t) {
            const int64_t tok_idx = bs_tape_base + t;
            const int64_t qkv_base = tok_idx * qkv_stride;
            if (rg == 0) {
                const float kv = gdn_load_typed(tape_qkv, qkv_base + k_head_off, tape_qkv_dtype);
                const float vv = gdn_load_typed(tape_qkv, qkv_base + v_head_off, tape_qkv_dtype);
                sh_k[col] = kv;
                sh_v[col] = vv;
                float k_sq = kv * kv;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
                }
                if (lane == 0) {
                    sh_reduce[warp_id] = k_sq;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
                sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
                const int64_t h_idx = tok_idx * num_v_heads + hv;
                const float a_val = gdn_load_typed(tape_a, h_idx, tape_a_dtype);
                const float b_val = gdn_load_typed(tape_b, h_idx, tape_b_dtype);
                sh_decay = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
                sh_beta = 1.0f / (1.0f + expf(-b_val));
            }
            __syncthreads();
            if (rg == 0) {
                sh_k[col] *= sh_reduce[0];
            }
            __syncthreads();
            if constexpr (IS_H2_FP8) {
                if (tid < 32) {
                    gdn_fwht_128_warp0(sh_k, lane);
                    gdn_fwht_128_warp0(sh_v, lane);
                }
                __syncthreads();
            }
            const float decay = sh_decay;
            const float beta = sh_beta;
            float partial_kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                partial_kv = fmaf(sv, sh_k[row0 + r], partial_kv);
            }
            sh_buf[rg * 128 + col] = partial_kv;
            __syncthreads();
            if (rg == 0) {
                const float kv_mem =
                    sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                sh_delta[col] = (sh_v[col] - kv_mem) * beta;
            }
            __syncthreads();
            const float delta_j = sh_delta[col];
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] = fmaf(sh_k[row0 + r], delta_j, s_reg[r]);
            }
            __syncthreads();
        }
    };

    auto step_tree_node = [&](int node_idx, bool emit_out) {
        const int64_t tok_idx = bs_tree_base + node_idx;
        const int64_t qkv_base = tok_idx * qkv_stride;
        if (rg == 0) {
            const float qv = emit_out ? gdn_load_typed(qkv_tree, qkv_base + q_head_off, qkv_dtype) : 0.0f;
            const float kv = gdn_load_typed(qkv_tree, qkv_base + k_head_off, qkv_dtype);
            const float vv = gdn_load_typed(qkv_tree, qkv_base + v_head_off, qkv_dtype);
            sh_q[col] = qv;
            sh_k[col] = kv;
            sh_v[col] = vv;
            float q_sq = qv * qv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (lane == 0) {
                sh_reduce[warp_id] = q_sq;
                sh_reduce[4 + warp_id] = k_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_q = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            const float tot_k = sh_reduce[4] + sh_reduce[5] + sh_reduce[6] + sh_reduce[7];
            sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * 0.08838834764831845f;
            sh_reduce[1] = rsqrtf(tot_k + 1e-6f);
            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
            sh_decay = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        if (rg == 0) {
            sh_q[col] *= sh_reduce[0];
            sh_k[col] *= sh_reduce[1];
        }
        __syncthreads();
        if constexpr (IS_H2_FP8) {
            if (tid < 32) {
                gdn_fwht_128_warp0(sh_k, lane);
                gdn_fwht_128_warp0(sh_v, lane);
                if (emit_out) {
                    gdn_fwht_128_warp0(sh_q, lane);
                }
            }
            __syncthreads();
        }

        const float decay = sh_decay;
        const float beta = sh_beta;
        float partial_kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            partial_kv = fmaf(sv, sh_k[row0 + r], partial_kv);
        }
        sh_buf[rg * 128 + col] = partial_kv;
        __syncthreads();
        if (rg == 0) {
            const float kv_mem =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            sh_delta[col] = (sh_v[col] - kv_mem) * beta;
        }
        __syncthreads();

        const float delta_j = sh_delta[col];
        float partial_out = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float s_new = fmaf(sh_k[row0 + r], delta_j, s_reg[r]);
            s_reg[r] = s_new;
            if (emit_out) {
                partial_out = fmaf(s_new, sh_q[row0 + r], partial_out);
            }
        }
        if (!emit_out) {
            __syncthreads();
            return;
        }
        sh_buf[rg * 128 + col] = partial_out;
        __syncthreads();

        if (rg == 0) {
            sh_delta[col] =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
        }
        __syncthreads();
        if constexpr (IS_H2_FP8) {
            if (tid < 32) {
                // Un-conjugate output: o = H_128 o_hat.
                gdn_fwht_128_warp0(sh_delta, lane);
            }
            __syncthreads();
        }

        // Fused RMSNormGated(out_j, z_j)
        if (rg == 0) {
            const float out_j = sh_delta[col];
            float out_sq = out_j * out_j;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, d);
            }
            if (lane == 0) {
                sh_reduce[warp_id] = out_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            sh_inv_rms = rsqrtf(tot * 0.0078125f + norm_eps);
        }
        __syncthreads();
        if (rg == 0) {
            const int64_t z_off = tok_idx * val_dim + z_head_off;
            const float zv = gdn_load_typed(z_tree, z_off, z_dtype);
            sh_delta[col] = sh_delta[col] * sh_inv_rms * nw * gdn_silu(zv);
        }
        __syncthreads();

        // Fused out_signs + FWHT + INT8 quantization for o_proj (warp 0).
        if (tid < 32) {
            const int64_t head_base = static_cast<int64_t>(hv) * 128;
            const int c0 = lane * 4;
            const float4 r = reinterpret_cast<const float4*>(sh_delta)[lane];
            float v0 = r.x * static_cast<float>(out_signs[head_base + c0 + 0]);
            float v1 = r.y * static_cast<float>(out_signs[head_base + c0 + 1]);
            float v2 = r.z * static_cast<float>(out_signs[head_base + c0 + 2]);
            float v3 = r.w * static_cast<float>(out_signs[head_base + c0 + 3]);

            const int64_t tok_head_slot = tok_idx * num_v_heads + hv;
            int8_t* dst_i8 = out_i8 + tok_head_slot * 128;
            if (out_sub64 != 0) {
                gdn_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int d = 8; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) out_sc[tok_head_slot * 2 + 0] = sc;
                if (lane == 16) out_sc[tok_head_slot * 2 + 1] = sc;
                const int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
                const int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
                const int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
                const int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
                reinterpret_cast<uint32_t*>(dst_i8)[lane] =
                    static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
            } else {
                gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) out_sc[tok_head_slot] = sc;
                const int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
                const int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
                const int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
                const int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
                reinterpret_cast<uint32_t*>(dst_i8)[lane] =
                    static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
            }
        }
        __syncthreads();
    };

    // Initialize registers to post-tape root state (cur_node == -1).
    replay_pending_tape();
    int cur_node = -1;

    for (int m = 0; m < m_tok; ++m) {
        const int p = sh_parent[m];
        if (p != cur_node) {
            if (tid == 0) {
                int len = 0;
                int cur = p;
                while (cur >= 0 && len < 16) {
                    sh_path[len++] = cur;
                    cur = sh_parent[cur];
                }
                // Reverse into root -> p order.
                for (int i = 0; i < (len >> 1); ++i) {
                    const int tmp = sh_path[i];
                    sh_path[i] = sh_path[len - 1 - i];
                    sh_path[len - 1 - i] = tmp;
                }
                sh_path_len = len;
            }
            __syncthreads();
            replay_pending_tape();
            const int plen = sh_path_len;
            for (int k = 0; k < plen; ++k) {
                step_tree_node(sh_path[k], false);
            }
            cur_node = p;
        }
        step_tree_node(m, true);
        cur_node = m;
    }
    gdn_pdl_trigger();
}

// CUDA-Graph-safe device-side greedy + DICE synchronized-RNG verification & in-place advance.
// Grid: (batch_sz,), Block: 256 threads (8 warps). Zero stack arrays, zero host sync.
__global__ void __launch_bounds__(256, 2)
spec_verify_and_advance_kernel(
    const int64_t* __restrict__ draft_tokens,
    const void* __restrict__ target_ptr,
    const float* __restrict__ draft_probs,
    const int64_t* __restrict__ dice_seeds_i64,
    int64_t* __restrict__ pos_t,
    int64_t* __restrict__ seq_len_t,
    int32_t* __restrict__ tape_len_t,
    int64_t* __restrict__ out_accepted_toks,
    int32_t* __restrict__ out_n_accepted,
    int k_draft,
    int n_target,
    int vocab_size,
    int seeds_stride,
    int out_stride,
    int has_logits,
    int has_draft_probs,
    int has_tape_len,
    int logits_dtype,
    float temperature) {
    const int bs = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_val[8];
    __shared__ int64_t sh_idx[8];
    __shared__ int64_t sh_tgt_tok[32];
    __shared__ int sh_accepted;
    __shared__ float sh_max_v;
    __shared__ float sh_sum_exp;

    const int64_t* draft_row = draft_tokens + static_cast<int64_t>(bs) * k_draft;
    const int64_t* seed_row =
        (dice_seeds_i64 != nullptr && seeds_stride > 0)
            ? (dice_seeds_i64 + static_cast<int64_t>(bs) * seeds_stride)
            : nullptr;

    auto reduce_argmax_score = [&](float local_val, int64_t local_idx) -> int64_t {
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_val, d);
            const int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, local_idx, d);
            if (ov > local_val || (ov == local_val && oi < local_idx)) {
                local_val = ov;
                local_idx = oi;
            }
        }
        if (lane == 0) {
            sh_val[warp_id] = local_val;
            sh_idx[warp_id] = local_idx;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_val[0];
            int64_t bi = sh_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_val[w] > bv || (sh_val[w] == bv && sh_idx[w] < bi)) {
                    bv = sh_val[w];
                    bi = sh_idx[w];
                }
            }
            sh_idx[0] = bi;
        }
        __syncthreads();
        return sh_idx[0];
    };

    int n_acc = 0;
    int64_t bonus_tok = 0;

    if (has_logits == 0) {
        const int64_t* tgt_row =
            reinterpret_cast<const int64_t*>(target_ptr) + static_cast<int64_t>(bs) * n_target;
        if (tid == 0) {
            int acc = 0;
            while (acc < k_draft && acc < n_target && draft_row[acc] == tgt_row[acc]) {
                acc += 1;
            }
            sh_accepted = acc;
            sh_idx[0] = (acc < n_target) ? tgt_row[acc] : -1;
        }
        __syncthreads();
        n_acc = sh_accepted;
        bonus_tok = sh_idx[0];
    } else if (temperature <= 0.0f || has_draft_probs == 0) {
        // Greedy (temperature <= 0) or DICE Gumbel-Max synchronized RNG (temperature > 0).
        const bool is_dice = (temperature > 0.0f);
        const float inv_temp = is_dice ? (1.0f / temperature) : 1.0f;
        const int n_eval = (n_target < 32) ? n_target : 32;
        for (int pos_i = 0; pos_i < n_eval; ++pos_i) {
            const int64_t row_off =
                (static_cast<int64_t>(bs) * n_target + pos_i) * static_cast<int64_t>(vocab_size);
            const int64_t seed_i =
                (seed_row != nullptr)
                    ? seed_row[(pos_i < seeds_stride) ? pos_i : (seeds_stride - 1)]
                    : static_cast<int64_t>(pos_i + 1);
            float best_v = -3.402823466e+38f;
            int64_t best_i = 0;
            for (int v = tid; v < vocab_size; v += 256) {
                float sc = gdn_load_typed(target_ptr, row_off + v, logits_dtype);
                if (is_dice) {
                    const float u = gdn_dice_u01(seed_i, static_cast<int64_t>(v));
                    const float g = -logf(-logf(u));
                    sc = fmaf(sc, inv_temp, g);
                }
                if (sc > best_v || (sc == best_v && v < best_i)) {
                    best_v = sc;
                    best_i = v;
                }
            }
            const int64_t tok = reduce_argmax_score(best_v, best_i);
            if (tid == 0) {
                sh_tgt_tok[pos_i] = tok;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int acc = 0;
            while (acc < k_draft && acc < n_eval && draft_row[acc] == sh_tgt_tok[acc]) {
                acc += 1;
            }
            sh_accepted = acc;
            sh_idx[0] = (acc < n_eval) ? sh_tgt_tok[acc] : -1;
        }
        __syncthreads();
        n_acc = sh_accepted;
        bonus_tok = sh_idx[0];
    } else {
        // Coupled rejection sampling with scalar draft_probs[bs, pos_i] + DICE PRNG seeds.
        const float inv_temp = 1.0f / temperature;
        const float* q_row = draft_probs + static_cast<int64_t>(bs) * k_draft;
        int acc = 0;
        for (int pos_i = 0; pos_i < k_draft && pos_i < n_target; ++pos_i) {
            const int64_t row_off =
                (static_cast<int64_t>(bs) * n_target + pos_i) * static_cast<int64_t>(vocab_size);
            float lmax = -3.402823466e+38f;
            for (int v = tid; v < vocab_size; v += 256) {
                const float x = gdn_load_typed(target_ptr, row_off + v, logits_dtype) * inv_temp;
                lmax = fmaxf(lmax, x);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, d));
            }
            if (lane == 0) sh_val[warp_id] = lmax;
            __syncthreads();
            if (tid == 0) {
                float m = sh_val[0];
                for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_val[w]);
                sh_max_v = m;
            }
            __syncthreads();
            const float mx = sh_max_v;
            float lsum = 0.0f;
            for (int v = tid; v < vocab_size; v += 256) {
                const float x = gdn_load_typed(target_ptr, row_off + v, logits_dtype) * inv_temp;
                lsum += expf(x - mx);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, d);
            }
            if (lane == 0) sh_val[warp_id] = lsum;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
                for (int w = 0; w < 8; ++w) s += sh_val[w];
                sh_sum_exp = fmaxf(s, 1e-12f);
                const int64_t d_tok = draft_row[pos_i];
                const float q_d = q_row[pos_i];
                float p_d = 0.0f;
                if (d_tok >= 0 && d_tok < vocab_size) {
                    const float ld =
                        gdn_load_typed(target_ptr, row_off + d_tok, logits_dtype) * inv_temp;
                    p_d = expf(ld - mx) / sh_sum_exp;
                }
                const int64_t seed_i =
                    (seed_row != nullptr)
                        ? seed_row[(pos_i < seeds_stride) ? pos_i : (seeds_stride - 1)]
                        : static_cast<int64_t>(pos_i + 1);
                const float u = gdn_dice_u01(seed_i, -1);
                sh_accepted = (q_d > 0.0f && (u * q_d < p_d)) ? 1 : 0;
            }
            __syncthreads();
            if (sh_accepted != 0) {
                acc += 1;
            } else {
                break;
            }
        }
        n_acc = acc;
        if (n_acc < n_target) {
            const int64_t row_off =
                (static_cast<int64_t>(bs) * n_target + n_acc) * static_cast<int64_t>(vocab_size);
            const bool is_rej = (n_acc < k_draft);
            const int64_t rej_tok = is_rej ? draft_row[n_acc] : -1;
            const float q_rej = is_rej ? q_row[n_acc] : 0.0f;
            float lmax = -3.402823466e+38f;
            for (int v = tid; v < vocab_size; v += 256) {
                const float x = gdn_load_typed(target_ptr, row_off + v, logits_dtype) * inv_temp;
                lmax = fmaxf(lmax, x);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, d));
            }
            if (lane == 0) sh_val[warp_id] = lmax;
            __syncthreads();
            if (tid == 0) {
                float m = sh_val[0];
                for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_val[w]);
                sh_max_v = m;
            }
            __syncthreads();
            const float mx = sh_max_v;
            float lsum = 0.0f;
            for (int v = tid; v < vocab_size; v += 256) {
                const float x = gdn_load_typed(target_ptr, row_off + v, logits_dtype) * inv_temp;
                lsum += expf(x - mx);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, d);
            }
            if (lane == 0) sh_val[warp_id] = lsum;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
                for (int w = 0; w < 8; ++w) s += sh_val[w];
                sh_sum_exp = fmaxf(s, 1e-12f);
            }
            __syncthreads();
            const float inv_sum = 1.0f / sh_sum_exp;
            const int64_t base_seed =
                (seed_row != nullptr)
                    ? seed_row[(n_acc < seeds_stride) ? n_acc : (seeds_stride - 1)]
                    : static_cast<int64_t>(n_acc + 1);
            const int64_t sample_seed = base_seed ^ 0x4B1D3F5A7C9E2013LL;
            float best_v = -3.402823466e+38f;
            int64_t best_i = 0;
            for (int v = tid; v < vocab_size; v += 256) {
                const float x = gdn_load_typed(target_ptr, row_off + v, logits_dtype) * inv_temp;
                float pv = expf(x - mx) * inv_sum;
                if (is_rej && v == rej_tok) {
                    pv = fmaxf(0.0f, pv - q_rej);
                }
                const float u = gdn_dice_u01(sample_seed, static_cast<int64_t>(v));
                const float g = -logf(-logf(u));
                const float sc = (pv > 1e-30f) ? (logf(pv) + g) : (-1e30f + g);
                if (sc > best_v || (sc == best_v && v < best_i)) {
                    best_v = sc;
                    best_i = v;
                }
            }
            bonus_tok = reduce_argmax_score(best_v, best_i);
        } else {
            bonus_tok = -1;
        }
    }

    if (tid == 0) {
        int64_t* out_row = out_accepted_toks + static_cast<int64_t>(bs) * out_stride;
        for (int i = 0; i < n_acc && i < out_stride; ++i) {
            out_row[i] = draft_row[i];
        }
        const int n_emitted = (n_acc < n_target) ? (n_acc + 1) : n_target;
        if (n_acc < n_target && n_acc < out_stride) {
            out_row[n_acc] = bonus_tok;
        }
        for (int i = n_emitted; i < out_stride; ++i) {
            out_row[i] = -1;
        }
        out_n_accepted[bs] = static_cast<int32_t>(n_acc);
        pos_t[bs] += static_cast<int64_t>(n_emitted);
        seq_len_t[bs] += static_cast<int64_t>(n_emitted);
        if (has_tape_len != 0) {
            tape_len_t[bs] += static_cast<int32_t>(n_emitted);
        }
    }
}

void mate_cuda_gdn_replay_fold_h2_fp8(
    torch::Tensor tape_qkv,
    torch::Tensor tape_a,
    torch::Tensor tape_b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state_fp8,
    torch::Tensor state_row_scale,
    torch::Tensor tape_len_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    double pace_clip_alpha) {
    TORCH_CHECK(tape_qkv.is_cuda() && tape_a.is_cuda() && tape_b.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && state_fp8.is_cuda() &&
                state_row_scale.is_cuda() && tape_len_t.is_cuda(),
                "gdn_replay_fold_h2_fp8 inputs must be CUDA tensors");
    TORCH_CHECK(state_fp8.dim() == 4 && state_fp8.is_contiguous() &&
                state_fp8.element_size() == 1,
                "state_fp8 must be contiguous 1-byte FP8/uint8 [B, H_v, 128, 128]");
    TORCH_CHECK(state_row_scale.dim() == 3 && state_row_scale.scalar_type() == torch::kFloat32 &&
                state_row_scale.is_contiguous(),
                "state_row_scale must be contiguous float32 [B, H_v, 128]");
    TORCH_CHECK(tape_len_t.scalar_type() == torch::kInt32 && tape_len_t.is_contiguous(),
                "tape_len_t must be contiguous int32 [B]");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");

    const int64_t batch_sz = state_fp8.size(0);
    const int64_t tape_cap = tape_qkv.size(1);
    TORCH_CHECK(state_fp8.size(1) == num_v_heads && state_fp8.size(2) == 128 &&
                state_fp8.size(3) == 128,
                "state_fp8 shape must be [B, H_v, 128, 128]");
    TORCH_CHECK(state_row_scale.size(0) == batch_sz && state_row_scale.size(1) == num_v_heads &&
                state_row_scale.size(2) == 128,
                "state_row_scale shape must be [B, H_v, 128]");
    TORCH_CHECK(tape_len_t.numel() >= batch_sz, "tape_len_t must have at least B elements");

    if (batch_sz == 0 || tape_cap == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(state_fp8.device());
    auto qkv_c = tape_qkv.contiguous();
    auto a_c = tape_a.contiguous();
    auto b_c = tape_b.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    gdn_replay_fold_h2_fp8_kernel<<<grid, 512, 0, stream>>>(
        qkv_c.data_ptr(),
        a_c.data_ptr(),
        b_c.data_ptr(),
        alog_c.data_ptr(),
        dt_c.data_ptr(),
        reinterpret_cast<uint8_t*>(state_fp8.data_ptr()),
        state_row_scale.data_ptr<float>(),
        tape_len_t.data_ptr<int32_t>(),
        static_cast<int>(tape_cap),
        static_cast<int>(num_k_heads),
        static_cast<int>(num_v_heads),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        static_cast<float>(pace_clip_alpha));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> mate_cuda_gdn_tree_verify_fwht_i8(
    torch::Tensor qkv_tree,
    torch::Tensor z_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    torch::Tensor tape_qkv,
    torch::Tensor tape_a,
    torch::Tensor tape_b,
    torch::Tensor tape_len_t,
    torch::Tensor parent_idx_t,
    torch::Tensor out_signs,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t subspace_dim,
    double norm_eps) {
    TORCH_CHECK(qkv_tree.is_cuda() && z_tree.is_cuda() && a_tree.is_cuda() &&
                b_tree.is_cuda() && A_log.is_cuda() && dt_bias.is_cuda() &&
                norm_w.is_cuda() && state_ckpt.is_cuda() && parent_idx_t.is_cuda() &&
                out_signs.is_cuda(),
                "gdn_tree_verify_fwht_i8 inputs must be CUDA tensors");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "gdn_tree_verify_fwht_i8 requires subspace_dim in {64, 128}");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(state_ckpt.dim() == 4 && state_ckpt.is_contiguous() &&
                state_ckpt.size(1) == num_v_heads && state_ckpt.size(2) == 128 &&
                state_ckpt.size(3) == 128,
                "state_ckpt must be contiguous [B, H_v, 128, 128]");
    TORCH_CHECK(out_signs.scalar_type() == torch::kInt8, "out_signs must be int8");

    const int64_t batch_sz = state_ckpt.size(0);
    const int64_t m_tok = qkv_tree.size(1);
    TORCH_CHECK(m_tok >= 0 && m_tok <= 16, "gdn_tree_verify_fwht_i8 supports 0 <= M <= 16");
    const int64_t val_dim = num_v_heads * 128;
    const int64_t n_groups = val_dim / subspace_dim;

    c10::cuda::CUDAGuard device_guard(qkv_tree.device());
    auto out_i8 = torch::empty({batch_sz, m_tok, val_dim}, qkv_tree.options().dtype(torch::kInt8));
    auto out_sc = torch::empty({batch_sz, m_tok, n_groups}, qkv_tree.options().dtype(torch::kFloat32));
    if (batch_sz == 0 || m_tok == 0) {
        return {out_i8, out_sc};
    }

    const bool is_h2_fp8 = (state_ckpt.element_size() == 1);
    const bool is_bf16 = (state_ckpt.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_h2_fp8 || is_bf16 || state_ckpt.scalar_type() == torch::kFloat32,
                "state_ckpt must be float32, bfloat16, or 1-byte E4M3FN uint8");

    torch::Tensor sc_c;
    const float* sc_ptr = nullptr;
    if (is_h2_fp8) {
        TORCH_CHECK(state_row_scale_opt.has_value() && state_row_scale_opt.value().defined(),
                    "state_row_scale_opt is required when state_ckpt is FP8");
        sc_c = state_row_scale_opt.value().contiguous();
        TORCH_CHECK(sc_c.is_cuda() && sc_c.scalar_type() == torch::kFloat32 &&
                    sc_c.numel() == batch_sz * num_v_heads * 128,
                    "state_row_scale shape must be [B, H_v, 128] float32");
        sc_ptr = sc_c.data_ptr<float>();
    }

    auto qkv_c = qkv_tree.contiguous();
    auto z_c = z_tree.contiguous();
    auto a_c = a_tree.contiguous();
    auto b_c = b_tree.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();
    auto parent_c = parent_idx_t.to(torch::kInt32).contiguous();
    auto signs_c = out_signs.contiguous();

    const int64_t tape_cap = (tape_qkv.defined() && tape_qkv.dim() == 3) ? tape_qkv.size(1) : 0;
    torch::Tensor tqkv_c, ta_c, tb_c, tlen_c;
    const void* tqkv_ptr = nullptr;
    const void* ta_ptr = nullptr;
    const void* tb_ptr = nullptr;
    const int32_t* tlen_ptr = nullptr;
    int tqkv_dt = 0;
    int ta_dt = 0;
    int tb_dt = 0;
    if (tape_cap > 0 && tape_len_t.defined() && tape_len_t.numel() >= batch_sz) {
        tqkv_c = tape_qkv.contiguous();
        ta_c = tape_a.contiguous();
        tb_c = tape_b.contiguous();
        tlen_c = tape_len_t.to(torch::kInt32).contiguous();
        tqkv_ptr = tqkv_c.data_ptr();
        ta_ptr = ta_c.data_ptr();
        tb_ptr = tb_c.data_ptr();
        tlen_ptr = tlen_c.data_ptr<int32_t>();
        tqkv_dt = gdn_dtype_to_code(tqkv_c.scalar_type());
        ta_dt = gdn_dtype_to_code(ta_c.scalar_type());
        tb_dt = gdn_dtype_to_code(tb_c.scalar_type());
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (is_h2_fp8) {
        gdn_tree_verify_fwht_i8_128_kernel<1><<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), sc_ptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), signs_c.data_ptr<int8_t>(),
            out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()),
            static_cast<float>(norm_eps), (subspace_dim == 64) ? 1 : 0);
    } else if (is_bf16) {
        gdn_tree_verify_fwht_i8_128_kernel<2><<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), signs_c.data_ptr<int8_t>(),
            out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()),
            static_cast<float>(norm_eps), (subspace_dim == 64) ? 1 : 0);
    } else {
        gdn_tree_verify_fwht_i8_128_kernel<0><<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), signs_c.data_ptr<int8_t>(),
            out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()),
            static_cast<float>(norm_eps), (subspace_dim == 64) ? 1 : 0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_i8, out_sc};
}

void mate_cuda_spec_verify_and_advance(
    torch::Tensor draft_tokens,
    torch::Tensor target_logits_or_toks,
    torch::Tensor draft_probs_opt,
    torch::Tensor dice_seeds_i64,
    torch::Tensor pos_t,
    torch::Tensor seq_len_t,
    torch::Tensor tape_len_t,
    torch::Tensor out_accepted_toks,
    torch::Tensor out_n_accepted,
    double temperature) {
    TORCH_CHECK(draft_tokens.is_cuda() && target_logits_or_toks.is_cuda() &&
                pos_t.is_cuda() && seq_len_t.is_cuda() &&
                out_accepted_toks.is_cuda() && out_n_accepted.is_cuda(),
                "spec_verify_and_advance inputs must be CUDA tensors");
    TORCH_CHECK(draft_tokens.dim() == 2 && draft_tokens.scalar_type() == torch::kInt64,
                "draft_tokens must be int64 [B, M]");
    TORCH_CHECK(pos_t.scalar_type() == torch::kInt64 && pos_t.is_contiguous() &&
                seq_len_t.scalar_type() == torch::kInt64 && seq_len_t.is_contiguous(),
                "pos_t and seq_len_t must be contiguous int64 [B]");
    TORCH_CHECK(out_accepted_toks.dim() == 2 && out_accepted_toks.scalar_type() == torch::kInt64 &&
                out_accepted_toks.is_contiguous(),
                "out_accepted_toks must be contiguous int64 [B, M+1]");
    TORCH_CHECK(out_n_accepted.scalar_type() == torch::kInt32 && out_n_accepted.is_contiguous(),
                "out_n_accepted must be contiguous int32 [B]");

    const int64_t batch_sz = draft_tokens.size(0);
    const int64_t k_draft = draft_tokens.size(1);
    const int64_t out_stride = out_accepted_toks.size(1);
    if (batch_sz == 0) {
        return;
    }

    const bool has_logits = (target_logits_or_toks.dim() == 3);
    TORCH_CHECK(has_logits || (target_logits_or_toks.dim() == 2 &&
                target_logits_or_toks.scalar_type() == torch::kInt64),
                "target_logits_or_toks must be 3D logits [B, N, V] or 2D int64 tokens [B, N]");
    const int64_t n_target = target_logits_or_toks.size(1);
    const int64_t vocab_size = has_logits ? target_logits_or_toks.size(2) : 0;
    TORCH_CHECK(n_target >= k_draft, "target sequence length must be >= draft length");

    c10::cuda::CUDAGuard device_guard(draft_tokens.device());
    auto draft_c = draft_tokens.contiguous();
    auto target_c = target_logits_or_toks.contiguous();

    torch::Tensor dprobs_c;
    const float* dprobs_ptr = nullptr;
    int has_dprobs = 0;
    if (draft_probs_opt.defined() && draft_probs_opt.numel() >= batch_sz * k_draft) {
        dprobs_c = draft_probs_opt.to(torch::kFloat32).contiguous();
        dprobs_ptr = dprobs_c.data_ptr<float>();
        has_dprobs = 1;
    }

    torch::Tensor seeds_c;
    const int64_t* seeds_ptr = nullptr;
    int64_t seeds_stride = 0;
    if (dice_seeds_i64.defined() && dice_seeds_i64.numel() > 0) {
        seeds_c = dice_seeds_i64.to(torch::kInt64).contiguous();
        seeds_ptr = seeds_c.data_ptr<int64_t>();
        seeds_stride = (seeds_c.dim() >= 2) ? seeds_c.size(1) : (seeds_c.numel() / batch_sz);
    }

    int32_t* tape_len_ptr = nullptr;
    int has_tape_len = 0;
    if (tape_len_t.defined() && tape_len_t.numel() >= batch_sz) {
        TORCH_CHECK(tape_len_t.is_cuda() && tape_len_t.scalar_type() == torch::kInt32 &&
                    tape_len_t.is_contiguous(),
                    "tape_len_t must be contiguous CUDA int32 [B]");
        tape_len_ptr = tape_len_t.data_ptr<int32_t>();
        has_tape_len = 1;
    }

    const int logits_dtype = has_logits ? gdn_dtype_to_code(target_c.scalar_type()) : 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    spec_verify_and_advance_kernel<<<static_cast<unsigned int>(batch_sz), 256, 0, stream>>>(
        draft_c.data_ptr<int64_t>(),
        target_c.data_ptr(),
        dprobs_ptr,
        seeds_ptr,
        pos_t.data_ptr<int64_t>(),
        seq_len_t.data_ptr<int64_t>(),
        tape_len_ptr,
        out_accepted_toks.data_ptr<int64_t>(),
        out_n_accepted.data_ptr<int32_t>(),
        static_cast<int>(k_draft),
        static_cast<int>(n_target),
        static_cast<int>(vocab_size),
        static_cast<int>(seeds_stride),
        static_cast<int>(out_stride),
        has_logits ? 1 : 0,
        has_dprobs,
        has_tape_len,
        logits_dtype,
        static_cast<float>(temperature));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void register_gdn_ops(pybind11::module_& m) {
    m.def("mate_cuda_gdn_replay_fold_h2_fp8", &mate_cuda_gdn_replay_fold_h2_fp8,
          "ReplaySSM + PACE + H2-GDN FP8 checkpoint fold",
          pybind11::arg("tape_qkv"),
          pybind11::arg("tape_a"),
          pybind11::arg("tape_b"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("state_fp8"),
          pybind11::arg("state_row_scale"),
          pybind11::arg("tape_len_t"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("pace_clip_alpha") = 0.0);
    m.def("mate_cuda_gdn_tree_verify_fwht_i8", &mate_cuda_gdn_tree_verify_fwht_i8,
          "ReplaySSM read-only tree-verify forward emitting FWHT-int8 outputs");
    m.def("mate_cuda_spec_verify_and_advance", &mate_cuda_spec_verify_and_advance,
          "CUDA-Graph-safe device-side greedy/DICE verify and in-place state advance");
    m.def("mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8",
          &mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8,
          "Fused ring-buffer conv1d + FWHT-rotated INT8 in_proj_ab + 128x128 GDN decode step + out_proj FWHT-INT8");
}

}  // namespace mate_gdn
