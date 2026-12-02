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

__global__ void __launch_bounds__(256, 2)
causal_conv1d_update_kernel(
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
__global__ void __launch_bounds__(256, 1)
gdn_decode_step_kernel(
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

__device__ __forceinline__ float gdn_conv1d_ring_silu_val(
    float xv,
    void* __restrict__ conv_state,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    int64_t bs,
    int64_t channels,
    int64_t c,
    int kernel_size,
    int write_slot,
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
    acc = fmaf(xv, gdn_load_typed(conv_weight, w_base + (kernel_size - 1), conv_w_dtype), acc);
    if (do_write) {
        gdn_store_typed(conv_state, st_base + write_slot, xv, conv_st_dtype);
    }
    return gdn_silu(acc);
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
    const float xv = gdn_load_typed(qkv, bs * channels + c, qkv_dtype);
    return gdn_conv1d_ring_silu_val(
        xv, conv_state, conv_weight, conv_bias, bs, channels, c,
        kernel_size, write_slot, conv_st_dtype, conv_w_dtype, conv_bias_dtype, do_write);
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
    int ab_sub64,
    const int8_t* __restrict__ qkv_dh_signs = nullptr,
    int qkv_dh_sub64 = 0) {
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
    __shared__ float sh_v_dh[128];
    __shared__ float sh_buf[ROW_GROUPS * COL_CHUNK];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_ab_a[12];
    __shared__ float sh_ab_b[12];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ int sh_is_last;

    // Optional fused DoubleHadamard inverse signed FWHT on Q/K/V before conv1d/GDN.
    // Warps 0, 1, 2 transform Q, K, V in parallel (4 elems/lane, zero extra smem round-trips).
    if (qkv_dh_signs != nullptr) {
        if (warp_id < 3) {
            const int64_t c_head = (warp_id == 0)
                ? (static_cast<int64_t>(hk) * 128)
                : ((warp_id == 1)
                    ? (key_dim + static_cast<int64_t>(hk) * 128)
                    : (key_dim * 2 + static_cast<int64_t>(hv) * 128));
            const int64_t src_off = qkv_base + c_head + lane * 4;
            float v0 = gdn_load_typed(qkv, src_off + 0, qkv_dtype);
            float v1 = gdn_load_typed(qkv, src_off + 1, qkv_dtype);
            float v2 = gdn_load_typed(qkv, src_off + 2, qkv_dtype);
            float v3 = gdn_load_typed(qkv, src_off + 3, qkv_dtype);
            if (qkv_dh_sub64 != 0) {
                gdn_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            } else {
                gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            }
            const int8_t* sg = qkv_dh_signs + c_head + lane * 4;
            v0 *= static_cast<float>(sg[0]);
            v1 *= static_cast<float>(sg[1]);
            v2 *= static_cast<float>(sg[2]);
            v3 *= static_cast<float>(sg[3]);
            float* dst = (warp_id == 0) ? sh_q : ((warp_id == 1) ? sh_k : sh_v_dh);
            reinterpret_cast<float4*>(dst)[lane] = make_float4(v0, v1, v2, v3);
        }
        __syncthreads();
    }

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
            if (qkv_dh_signs != nullptr) {
                qv = gdn_conv1d_ring_silu_val(
                    sh_q[tid], conv_state, conv_weight, conv_bias, bs, qkv_stride, q_c,
                    conv_kernel_size, write_slot, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, write_qk);
                kv = gdn_conv1d_ring_silu_val(
                    sh_k[tid], conv_state, conv_weight, conv_bias, bs, qkv_stride, k_c,
                    conv_kernel_size, write_slot, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, write_qk);
            } else {
                qv = gdn_conv1d_ring_silu(
                    qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, q_c,
                    conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, write_qk);
                kv = gdn_conv1d_ring_silu(
                    qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, k_c,
                    conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, write_qk);
            }
        } else {
            if (qkv_dh_signs != nullptr) {
                qv = sh_q[tid];
                kv = sh_k[tid];
            } else {
                qv = gdn_load_typed(qkv, qkv_base + static_cast<int64_t>(hk) * 128 + tid, qkv_dtype);
                kv = gdn_load_typed(qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * 128 + tid, qkv_dtype);
            }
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
            if (qkv_dh_signs != nullptr) {
                v_j = gdn_conv1d_ring_silu_val(
                    sh_v_dh[col_g], conv_state, conv_weight, conv_bias, bs, qkv_stride, v_c,
                    conv_kernel_size, write_slot, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, true);
            } else {
                v_j = gdn_conv1d_ring_silu(
                    qkv, conv_state, conv_weight, conv_bias, bs, qkv_stride, v_c,
                    conv_kernel_size, write_slot, qkv_dtype, conv_st_dtype,
                    conv_w_dtype, conv_bias_dtype, true);
            }
        } else {
            if (qkv_dh_signs != nullptr) {
                v_j = sh_v_dh[col_g];
            } else {
                const int64_t v_off = qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * 128 + col_g;
                v_j = gdn_load_typed(qkv, v_off, qkv_dtype);
            }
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
__global__ void __launch_bounds__(512, 1)
gdn_prefill_chunk_128_kernel(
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
__global__ void __launch_bounds__(256, 1)
gdn_prefill_chunk_general_kernel(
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
    int ab_sub64,
    const int8_t* qkv_dh_signs = nullptr,
    int qkv_dh_sub64 = 0) {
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
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64,
            qkv_dh_signs, qkv_dh_sub64);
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
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64,
            qkv_dh_signs, qkv_dh_sub64);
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
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64,
            qkv_dh_signs, qkv_dh_sub64);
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
    int ab_sub64,
    const int8_t* qkv_dh_signs = nullptr,
    int qkv_dh_sub64 = 0) {
    if (state_is_bf16) {
        dispatch_gdn_decode_step_128_typed<FUSE_CONV1D, true, FUSE_AB>(
            splits, batch_sz, num_v_heads, stream,
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64,
            qkv_dh_signs, qkv_dh_sub64);
    } else {
        dispatch_gdn_decode_step_128_typed<FUSE_CONV1D, false, FUSE_AB>(
            splits, batch_sz, num_v_heads, stream,
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            ab_x_i8, ab_x_sc, ab_w_rot_i8, ab_row_sc,
            num_k_heads, qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64, ab_hidden_dim, ab_sub64,
            qkv_dh_signs, qkv_dh_sub64);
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

std::vector<torch::Tensor> mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8(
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
    double norm_eps,
    c10::optional<torch::Tensor> qkv_dh_signs,
    int64_t dh_subspace_dim) {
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

    torch::Tensor qkv_dh_c;
    const int8_t* qkv_dh_ptr = nullptr;
    int qkv_dh_sub64 = 0;
    if (qkv_dh_signs.has_value() && qkv_dh_signs.value().defined() && qkv_dh_signs.value().numel() > 0) {
        TORCH_CHECK(dh_subspace_dim == 64 || dh_subspace_dim == 128,
                    "dh_subspace_dim must be 64 or 128 when qkv_dh_signs is provided");
        qkv_dh_c = qkv_dh_signs.value().to(torch::kInt8).contiguous();
        TORCH_CHECK(qkv_dh_c.is_cuda() && qkv_dh_c.numel() >= channels,
                    "qkv_dh_signs must be CUDA with numel >= channels");
        qkv_dh_ptr = qkv_dh_c.data_ptr<int8_t>();
        qkv_dh_sub64 = (dh_subspace_dim == 64) ? 1 : 0;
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
        (ab_subspace_dim == 64) ? 1 : 0,
        qkv_dh_ptr,
        qkv_dh_sub64);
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
    return mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8(
        qkv_raw, conv_state, conv_weight, conv_bias, pos_t, z,
        x_i8, x_sc, ab_w_rot_i8, ab_row_sc, A_log, dt_bias, norm_w, state,
        out_signs, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        ab_subspace_dim, out_subspace_dim, norm_eps, c10::nullopt, 0);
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

static constexpr int GDN_STATE_FP32 = 0;
static constexpr int GDN_STATE_BF16_SR = 1;
static constexpr int GDN_STATE_H2_FP8 = 2;
static constexpr int GDN_STATE_DUAL_FP8_FP32 = 3;
static constexpr int GDN_STATE_DAMP = 4;
static constexpr int GDN_STATE_LEAPQUANT = 5;

__device__ __forceinline__ uint32_t gdn_lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint8_t gdn_f32_to_e4m3fn_sr(float x, uint32_t seed) {
    if (!(x == x)) {
        return 0u;
    }
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    const uint32_t h = gdn_lowbias32(seed);
    if (ax < (1.0f / 64.0f)) {
        const float scaled = ax * 512.0f;
        const int lo = static_cast<int>(floorf(scaled));
        const float frac = scaled - static_cast<float>(lo);
        const float u01 = (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const int q = lo + ((u01 < frac) ? 1 : 0);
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
    const uint32_t rnd20 = h & 0xFFFFFu;
    if (rnd20 < rem) {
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

__device__ __forceinline__ float4 gdn_unpack_e4m3fn_u32(uint32_t packed, float scale) {
    return make_float4(
        gdn_e4m3fn_to_f32(static_cast<uint8_t>(packed & 0xFFu)) * scale,
        gdn_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)) * scale,
        gdn_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)) * scale,
        gdn_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)) * scale);
}

__device__ __forceinline__ uint32_t gdn_pack_e4m3fn_u32(float4 v, float inv_scale) {
    const uint32_t b0 = gdn_f32_to_e4m3fn(v.x * inv_scale);
    const uint32_t b1 = gdn_f32_to_e4m3fn(v.y * inv_scale);
    const uint32_t b2 = gdn_f32_to_e4m3fn(v.z * inv_scale);
    const uint32_t b3 = gdn_f32_to_e4m3fn(v.w * inv_scale);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t gdn_pack_e4m3fn_sr_u32(
    float4 v, float inv_scale, uint32_t seed) {
    const uint32_t b0 = gdn_f32_to_e4m3fn_sr(v.x * inv_scale, seed ^ 0u);
    const uint32_t b1 = gdn_f32_to_e4m3fn_sr(v.y * inv_scale, seed ^ 1u);
    const uint32_t b2 = gdn_f32_to_e4m3fn_sr(v.z * inv_scale, seed ^ 2u);
    const uint32_t b3 = gdn_f32_to_e4m3fn_sr(v.w * inv_scale, seed ^ 3u);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void gdn_unpack_e4m3fn_u4(
    uint4 raw, float scale, float4& v0, float4& v1, float4& v2, float4& v3) {
    v0 = gdn_unpack_e4m3fn_u32(raw.x, scale);
    v1 = gdn_unpack_e4m3fn_u32(raw.y, scale);
    v2 = gdn_unpack_e4m3fn_u32(raw.z, scale);
    v3 = gdn_unpack_e4m3fn_u32(raw.w, scale);
}

__device__ __forceinline__ uint4 gdn_pack_e4m3fn_u4(
    float4 v0, float4 v1, float4 v2, float4 v3, float inv_scale) {
    return make_uint4(
        gdn_pack_e4m3fn_u32(v0, inv_scale),
        gdn_pack_e4m3fn_u32(v1, inv_scale),
        gdn_pack_e4m3fn_u32(v2, inv_scale),
        gdn_pack_e4m3fn_u32(v3, inv_scale));
}

__device__ __forceinline__ uint4 gdn_pack_e4m3fn_sr_u4(
    float4 v0, float4 v1, float4 v2, float4 v3, float inv_scale, uint32_t seed) {
    return make_uint4(
        gdn_pack_e4m3fn_sr_u32(v0, inv_scale, seed ^ 0u),
        gdn_pack_e4m3fn_sr_u32(v1, inv_scale, seed ^ 4u),
        gdn_pack_e4m3fn_sr_u32(v2, inv_scale, seed ^ 8u),
        gdn_pack_e4m3fn_sr_u32(v3, inv_scale, seed ^ 12u));
}

__device__ __forceinline__ void gdn_fwht_32_warp0(float* sh_vec, int lane) {
    float v = sh_vec[lane];
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, v, d);
        v = (lane & d) ? (p - v) : (v + p);
    }
    sh_vec[lane] = v * 0.17677669529663688f;
}

__device__ __forceinline__ void gdn_fwht_64_warp0(float* sh_vec, int lane) {
    const float2 r = reinterpret_cast<const float2*>(sh_vec)[lane];
    float v0 = r.x;
    float v1 = r.y;
    const float a = v0 + v1;
    const float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        const bool hi = (lane & d) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
    }
    reinterpret_cast<float2*>(sh_vec)[lane] = make_float2(v0 * 0.125f, v1 * 0.125f);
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
    void* __restrict__ state_row_scale,
    const int32_t* __restrict__ tape_len_t,
    int tape_cap,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int scale_dtype,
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
    const int64_t sc_head_base = head_slot * 128;

    float s_reg[32];
    const int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int row_idx = row0 + r;
        const float rsc = gdn_load_typed(state_row_scale, sc_head_base + row_idx, scale_dtype);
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
            gdn_store_typed(state_row_scale, sc_head_base + row_idx, row_scale, scale_dtype);
        }
        __syncthreads();
    }
    gdn_pdl_trigger();
}

// Unified 128x128 state load helper (unrolled, zero spill).
// STATE_MODE: 0 = FP32, 1 = BF16-SR, 2 = H2-FP8 (E4M3FN + per-row scale).
template <int STATE_MODE>
__device__ __forceinline__ void gdn_load_ckpt_128(
    const void* __restrict__ state_ckpt,
    const void* __restrict__ state_row_scale,
    int scale_dtype,
    int64_t head_slot,
    int row0,
    int col,
    float (&s_reg)[32]) {
    if constexpr (STATE_MODE == GDN_STATE_H2_FP8) {
        const uint8_t* __restrict__ s_fp8 =
            reinterpret_cast<const uint8_t*>(state_ckpt) + head_slot * static_cast<int64_t>(128 * 128);
        const int64_t sc_base = head_slot * 128;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            const float rsc = gdn_load_typed(state_row_scale, sc_base + row_idx, scale_dtype);
            s_reg[r] = gdn_e4m3fn_to_f32(s_fp8[row_idx * 128 + col]) * rsc;
        }
    } else if constexpr (STATE_MODE == GDN_STATE_BF16_SR) {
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

// Unified 128x128 state store helper (unrolled, zero spill).
// STATE_MODE: 0 = FP32, 1 = BF16-SR, 2 = H2-FP8 (PACE + per-row E4M3FN).
template <int STATE_MODE>
__device__ __forceinline__ void gdn_store_ckpt_128(
    void* __restrict__ state_ptr,
    void* __restrict__ state_row_scale,
    int scale_dtype,
    int64_t head_slot,
    int rg,
    int row0,
    int col,
    int lane,
    float* sh_buf,
    float pace_clip_alpha,
    float last_decay,
    int use_sr,
    uint32_t sr_seed_base,
    const float (&s_reg)[32]) {
    if constexpr (STATE_MODE == GDN_STATE_H2_FP8) {
        uint8_t* __restrict__ s_fp8 =
            reinterpret_cast<uint8_t*>(state_ptr) + head_slot * static_cast<int64_t>(128 * 128);
        const int64_t sc_base = head_slot * 128;
        const int warp_in_rg = col >> 5;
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
            const uint8_t qv = (use_sr != 0)
                ? gdn_f32_to_e4m3fn_sr(
                      val * inv_scale,
                      sr_seed_base ^ (static_cast<uint32_t>(row_idx) << 7) ^ static_cast<uint32_t>(col))
                : gdn_f32_to_e4m3fn(val * inv_scale);
            s_fp8[row_idx * 128 + col] = qv;
            if (col == 0) {
                gdn_store_typed(state_row_scale, sc_base + row_idx, row_scale, scale_dtype);
            }
            __syncthreads();
        }
    } else if constexpr (STATE_MODE == GDN_STATE_BF16_SR) {
        __nv_bfloat16* __restrict__ s_bf16 =
            reinterpret_cast<__nv_bfloat16*>(state_ptr) + head_slot * static_cast<int64_t>(128 * 128);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            s_bf16[row_idx * 128 + col] = gdn_bf16_sr_store(
                s_reg[r],
                sr_seed_base ^ (static_cast<uint32_t>(row_idx) << 7) ^ static_cast<uint32_t>(col));
        }
    } else {
        float* __restrict__ s_f32 =
            reinterpret_cast<float*>(state_ptr) + head_slot * static_cast<int64_t>(128 * 128);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_f32[(row0 + r) * 128 + col] = s_reg[r];
        }
    }
}

// Single-token H2-FP8 + PACE GDN decode step kernel (128x128 fast path).
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols).
__global__ void __launch_bounds__(512, 1)
gdn_decode_step_h2fp8_128_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    uint8_t* __restrict__ state_fp8,
    void* __restrict__ state_row_scale,
    void* __restrict__ out,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int z_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int nw_dtype,
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha,
    int use_sr) {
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
    const int64_t qkv_base = static_cast<int64_t>(bs) * qkv_stride;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ float sh_inv_rms;

    if (rg == 0) {
        const float qv = gdn_load_typed(qkv, qkv_base + static_cast<int64_t>(hk) * 128 + col, qkv_dtype);
        const float kv = gdn_load_typed(qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * 128 + col, qkv_dtype);
        const float vv = gdn_load_typed(qkv, qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * 128 + col, qkv_dtype);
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
        const float a_val = gdn_load_typed(a_in, head_slot, a_dtype);
        const float b_val = gdn_load_typed(b_in, head_slot, b_dtype);
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        sh_decay = expf(-expf(alog_val) * gdn_softplus(a_val + dt_val));
        sh_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();
    if (rg == 0) {
        sh_q[col] *= sh_reduce[0];
        sh_k[col] *= sh_reduce[1];
    }
    __syncthreads();
    if (tid < 32) {
        gdn_fwht_128_warp0(sh_q, lane);
        gdn_fwht_128_warp0(sh_k, lane);
        gdn_fwht_128_warp0(sh_v, lane);
    }
    __syncthreads();

    const int row0 = rg * 32;
    float s_reg[32];
    gdn_load_ckpt_128<GDN_STATE_H2_FP8>(
        state_fp8, state_row_scale, scale_dtype, head_slot, row0, col, s_reg);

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
        partial_out = fmaf(s_new, sh_q[row0 + r], partial_out);
    }
    sh_buf[rg * 128 + col] = partial_out;
    __syncthreads();

    if (rg == 0) {
        sh_delta[col] =
            sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
    }
    __syncthreads();
    if (tid < 32) {
        gdn_fwht_128_warp0(sh_delta, lane);
    }
    __syncthreads();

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
        const int64_t z_off =
            static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * 128 + col;
        const float nw = gdn_load_typed(norm_w, col, nw_dtype);
        const float zv = gdn_load_typed(z, z_off, z_dtype);
        const float normed = sh_delta[col] * sh_inv_rms * nw * gdn_silu(zv);
        gdn_store_typed(out, z_off, normed, qkv_dtype);
    }
    __syncthreads();

    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_fp8);
    const uint32_t step_salt =
        (__float_as_uint(decay) * 0x9e3779b1u) ^
        (__float_as_uint(beta) * 0x85ebca6bu) ^
        (__float_as_uint(sh_q[0]) * 0xc2b2ae35u);
    const uint32_t sr_seed =
        step_salt ^
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
        (static_cast<uint32_t>(hv) << 14);
    gdn_store_ckpt_128<GDN_STATE_H2_FP8>(
        state_fp8, state_row_scale, scale_dtype, head_slot, rg, row0, col, lane,
        sh_buf, pace_clip_alpha, decay, use_sr, sr_seed, s_reg);
    gdn_pdl_trigger();
}

// General H2-FP8 + PACE GDN decode step kernel for head_k_dim <= 256, head_v_dim <= 256.
// Grid: (num_v_heads, batch_sz), Block: 256 threads (8 warps). Zero stack arrays.
__global__ void __launch_bounds__(256, 1)
gdn_decode_step_h2fp8_general_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    uint8_t* __restrict__ state_fp8,
    void* __restrict__ state_row_scale,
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
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha,
    int use_sr) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t qkv_base = static_cast<int64_t>(bs) * qkv_stride;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    const bool use_fwht = (head_k_dim == head_v_dim) &&
                          (head_k_dim == 32 || head_k_dim == 64 || head_k_dim == 128);

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    __shared__ float sh_v[256];
    __shared__ float sh_out[256];
    __shared__ float sh_red_sq[8];
    __shared__ float sh_red_am[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ float sh_inv_rms;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    if (tid < head_k_dim) {
        const float qv = gdn_load_typed(qkv, qkv_base + static_cast<int64_t>(hk) * head_k_dim + tid, qkv_dtype);
        const float kv = gdn_load_typed(qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + tid, qkv_dtype);
        sh_q[tid] = qv;
        sh_k[tid] = kv;
        q_sq = qv * qv;
        k_sq = kv * kv;
    }
    if (tid < head_v_dim) {
        sh_v[tid] = gdn_load_typed(qkv, qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid, qkv_dtype);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
        k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
    }
    if (lane == 0) {
        sh_red_sq[warp_id] = q_sq;
        sh_red_am[warp_id] = k_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tq = 0.0f, tk = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tq += sh_red_sq[w];
            tk += sh_red_am[w];
        }
        sh_red_sq[0] = rsqrtf(tq + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
        sh_red_am[0] = rsqrtf(tk + 1e-6f);
        const float a_val = gdn_load_typed(a_in, head_slot, a_dtype);
        const float b_val = gdn_load_typed(b_in, head_slot, b_dtype);
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        sh_decay = expf(-expf(alog_val) * gdn_softplus(a_val + dt_val));
        sh_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();
    if (tid < head_k_dim) {
        sh_q[tid] *= sh_red_sq[0];
        sh_k[tid] *= sh_red_am[0];
    }
    __syncthreads();

    if (use_fwht && tid < 32) {
        if (head_k_dim == 128) {
            gdn_fwht_128_warp0(sh_q, lane);
            gdn_fwht_128_warp0(sh_k, lane);
            gdn_fwht_128_warp0(sh_v, lane);
        } else if (head_k_dim == 64) {
            gdn_fwht_64_warp0(sh_q, lane);
            gdn_fwht_64_warp0(sh_k, lane);
            gdn_fwht_64_warp0(sh_v, lane);
        } else {
            gdn_fwht_32_warp0(sh_q, lane);
            gdn_fwht_32_warp0(sh_k, lane);
            gdn_fwht_32_warp0(sh_v, lane);
        }
    }
    __syncthreads();

    const float decay = sh_decay;
    const float beta = sh_beta;
    uint8_t* __restrict__ s_fp8_head =
        state_fp8 + head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    const int64_t sc_head_base = head_slot * head_k_dim;

    float kv_mem = 0.0f;
    if (tid < head_v_dim) {
        for (int i = 0; i < head_k_dim; ++i) {
            const float rsc = gdn_load_typed(state_row_scale, sc_head_base + i, scale_dtype);
            const float s_ij = gdn_e4m3fn_to_f32(s_fp8_head[i * head_v_dim + tid]) * rsc * decay;
            kv_mem = fmaf(s_ij, sh_k[i], kv_mem);
        }
    }
    const float delta_j = (tid < head_v_dim) ? ((sh_v[tid] - kv_mem) * beta) : 0.0f;

    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_fp8);
    const uint32_t step_salt =
        (__float_as_uint(decay) * 0x9e3779b1u) ^
        (__float_as_uint(beta) * 0x85ebca6bu) ^
        (__float_as_uint(sh_q[0]) * 0xc2b2ae35u);
    const uint32_t sr_seed =
        step_salt ^
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
        (static_cast<uint32_t>(hv) << 14);
    const float inv_dv = 1.0f / static_cast<float>(head_v_dim);

    float out_j = 0.0f;
    for (int i = 0; i < head_k_dim; ++i) {
        const float rsc = gdn_load_typed(state_row_scale, sc_head_base + i, scale_dtype);
        float val = 0.0f;
        if (tid < head_v_dim) {
            const float s_cur = gdn_e4m3fn_to_f32(s_fp8_head[i * head_v_dim + tid]) * rsc;
            val = fmaf(s_cur, decay, sh_k[i] * delta_j);
            out_j = fmaf(val, sh_q[i], out_j);
            if (pace_clip_alpha > 0.0f) {
                val = fmaxf(-pace_clip_alpha, fminf(pace_clip_alpha, val));
            }
        }
        float sq = (tid < head_v_dim) ? (val * val) : 0.0f;
        float am = (tid < head_v_dim) ? fabsf(val) : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
        }
        if (lane == 0) {
            sh_red_sq[warp_id] = sq;
            sh_red_am[warp_id] = am;
        }
        __syncthreads();
        if (tid == 0) {
            float tsq = 0.0f, tam = 0.0f;
            for (int w = 0; w < 8; ++w) {
                tsq += sh_red_sq[w];
                tam = fmaxf(tam, sh_red_am[w]);
            }
            sh_red_sq[0] = tsq;
            sh_red_am[0] = tam;
        }
        __syncthreads();
        float row_amax = sh_red_am[0];
        if (pace_clip_alpha <= 0.0f) {
            const float row_rms = sqrtf(sh_red_sq[0] * inv_dv);
            const float clip_lim = fmaxf(row_rms * (5.0f + 3.0f * decay), 1e-6f);
            if (row_amax > clip_lim) {
                val = fmaxf(-clip_lim, fminf(clip_lim, val));
                row_amax = clip_lim;
            }
        }
        const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (tid < head_v_dim) {
            s_fp8_head[i * head_v_dim + tid] = (use_sr != 0)
                ? gdn_f32_to_e4m3fn_sr(
                      val * inv_scale,
                      sr_seed ^ (static_cast<uint32_t>(i) << 8) ^ static_cast<uint32_t>(tid))
                : gdn_f32_to_e4m3fn(val * inv_scale);
        }
        if (tid == 0) {
            gdn_store_typed(state_row_scale, sc_head_base + i, row_scale, scale_dtype);
        }
        __syncthreads();
    }

    if (tid < head_v_dim) {
        sh_out[tid] = out_j;
    }
    __syncthreads();
    if (use_fwht && tid < 32) {
        if (head_v_dim == 128) {
            gdn_fwht_128_warp0(sh_out, lane);
        } else if (head_v_dim == 64) {
            gdn_fwht_64_warp0(sh_out, lane);
        } else {
            gdn_fwht_32_warp0(sh_out, lane);
        }
    }
    __syncthreads();

    float osq = (tid < head_v_dim) ? (sh_out[tid] * sh_out[tid]) : 0.0f;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        osq += __shfl_xor_sync(0xFFFFFFFFu, osq, d);
    }
    if (lane == 0) {
        sh_red_sq[warp_id] = osq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_red_sq[w];
        sh_inv_rms = rsqrtf(tot * inv_dv + norm_eps);
    }
    __syncthreads();
    if (tid < head_v_dim) {
        const int64_t z_off =
            static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * head_v_dim + tid;
        const float nw = gdn_load_typed(norm_w, tid, nw_dtype);
        const float zv = gdn_load_typed(z, z_off, z_dtype);
        const float normed = sh_out[tid] * sh_inv_rms * nw * gdn_silu(zv);
        gdn_store_typed(out, z_off, normed, qkv_dtype);
    }
}

// Single-Pass Closed-Form TreeWY + Bole DeltaNet Tree Verifier (128x128 fast path).
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols).
// Supports arbitrary causal trees up to N <= MAX_M (8 / 16 / 32), loads S_0 ONCE from HBM,
// solves unit lower-triangular (I + M) U = V - diag(G_{0->.})(S_0^T K) in topological order,
// recovers exact outputs O_i, and optionally commits accept_path[0..L-1] in-place.
// STATE_MODE: 0 = FP32, 1 = BF16-SR, 2 = H2-FP8.
// Static SMEM: MAX_M=8 ~17 KB (2+ CTAs/SM), MAX_M=16 ~27 KB (2 CTAs/SM @ 64 KB), MAX_M=32 ~44 KB (1 CTA/SM).
template <int STATE_MODE, bool EMIT_FWHT_I8, int MAX_M = 32, int MIN_BLOCKS = 1>
__global__ void __launch_bounds__(512, MIN_BLOCKS)
gdn_treewy_verify_128_kernel(
    const void* __restrict__ qkv_tree,
    const void* __restrict__ z_tree,
    const void* __restrict__ a_tree,
    const void* __restrict__ b_tree,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state_ckpt,
    void* __restrict__ state_row_scale,
    const void* __restrict__ tape_qkv,
    void* __restrict__ tape_a,
    void* __restrict__ tape_b,
    const int32_t* __restrict__ tape_len_t,
    const int32_t* __restrict__ parent_idx_t,
    const int32_t* __restrict__ accept_path_t,
    const int8_t* __restrict__ out_signs,
    void* __restrict__ out_ptr,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int m_tok,
    int tape_cap,
    int accept_stride,
    int accept_is_batched,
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
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha,
    int out_sub64,
    int append_tape_ab,
    int64_t z_stride_b,
    int64_t z_stride_m,
    int64_t a_stride_b,
    int64_t a_stride_m,
    int64_t b_stride_b,
    int64_t b_stride_m) {
    static_assert(MAX_M >= 8 && MAX_M <= 32, "gdn_treewy_verify_128_kernel requires 8 <= MAX_M <= 32");
    static constexpr bool IS_H2_FP8 = (STATE_MODE == GDN_STATE_H2_FP8);
    static constexpr int BUF_ROWS = (MAX_M <= 16) ? 16 : 4;
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;      // 0..3
    const int col = tid & 127;    // 0..127
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;    // 0..31

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t k_head_off = key_dim + static_cast<int64_t>(hk) * 128 + col;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const int64_t bs_tape_base = static_cast<int64_t>(bs) * tape_cap;
    const int64_t bs_tree_base = static_cast<int64_t>(bs) * m_tok;

    __shared__ alignas(16) float sh_A[MAX_M * 128];
    __shared__ alignas(16) float sh_B[MAX_M * 128];
    __shared__ alignas(16) float sh_buf[BUF_ROWS * 128];
    __shared__ float sh_M[MAX_M * MAX_M];
    __shared__ float sh_QK[MAX_M * MAX_M];
    __shared__ float sh_g[MAX_M];
    __shared__ float sh_log_g[MAX_M];
    __shared__ float sh_G0[MAX_M];
    __shared__ float sh_beta[MAX_M];
    __shared__ float sh_reduce[8];
    __shared__ int sh_parent[MAX_M];
    __shared__ int sh_topo[MAX_M];
    __shared__ uint32_t sh_anc_mask[MAX_M];
    __shared__ uint32_t sh_sanc_mask[MAX_M];
    __shared__ int sh_accept[MAX_M];
    __shared__ int sh_accept_len;
    __shared__ float sh_decay_t;
    __shared__ float sh_beta_t;

    if (tid < m_tok && tid < MAX_M) {
        sh_parent[tid] = parent_idx_t[tid];
    }
    int w_valid = (tape_len_t != nullptr && tape_cap > 0) ? tape_len_t[bs] : 0;
    if (w_valid < 0) w_valid = 0;
    if (w_valid > tape_cap) w_valid = tape_cap;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    __syncthreads();

    // 0. Build topological order, ancestor bitmasks, per-node decays, and optional accept_path.
    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);

        uint32_t placed = 0u;
        int out_pos = 0;
        for (int pass = 0; pass < m_tok && out_pos < m_tok; ++pass) {
            for (int i = 0; i < m_tok; ++i) {
                if ((placed & (1u << i)) != 0u) continue;
                const int p = sh_parent[i];
                if (p < 0 || ((placed & (1u << p)) != 0u)) {
                    sh_topo[out_pos++] = i;
                    placed |= (1u << i);
                }
            }
        }
        for (int i = 0; i < m_tok && out_pos < m_tok; ++i) {
            if ((placed & (1u << i)) == 0u) {
                sh_topo[out_pos++] = i;
                placed |= (1u << i);
            }
        }
        for (int i = 0; i < m_tok; ++i) {
            const int64_t a_idx =
                static_cast<int64_t>(bs) * a_stride_b + static_cast<int64_t>(i) * a_stride_m + hv;
            const int64_t b_idx =
                static_cast<int64_t>(bs) * b_stride_b + static_cast<int64_t>(i) * b_stride_m + hv;
            const float a_val = gdn_load_typed(a_tree, a_idx, a_dtype);
            const float b_val = gdn_load_typed(b_tree, b_idx, b_dtype);
            sh_g[i] = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_beta[i] = 1.0f / (1.0f + expf(-b_val));
        }
        for (int t = 0; t < m_tok; ++t) {
            const int i = sh_topo[t];
            const int p = sh_parent[i];
            const uint32_t p_anc = (p >= 0 && p < m_tok) ? sh_anc_mask[p] : 0u;
            sh_sanc_mask[i] = p_anc;
            sh_anc_mask[i] = p_anc | (1u << i);
            const float lg = ((p >= 0 && p < m_tok) ? sh_log_g[p] : 0.0f) + sh_g[i];
            sh_log_g[i] = lg;
            sh_G0[i] = expf(lg);
        }
        int alen = 0;
        if (accept_path_t != nullptr && accept_stride > 0) {
            const int64_t a_off =
                (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
            const int lim = (accept_stride < MAX_M) ? accept_stride : MAX_M;
            for (int k = 0; k < lim; ++k) {
                const int node = accept_path_t[a_off + k];
                if (node < 0 || node >= m_tok) break;
                sh_accept[alen++] = node;
            }
        }
        sh_accept_len = alen;
    }
    __syncthreads();

    // 1. Load recurrent state S_0 ONCE from HBM into s_reg[32] and fold pending ReplaySSM tape.
    const int row0 = rg * 32;
    float s_reg[32];
    gdn_load_ckpt_128<STATE_MODE>(
        state_ckpt, state_row_scale, scale_dtype, head_slot, row0, col, s_reg);

    if (w_valid > 0) {
        // MAX_M >= 8 guarantees sh_A has >= 1024 floats (>= 3 * 128).
        float* sh_tk = sh_A;
        float* sh_tv = sh_A + 128;
        float* sh_td = sh_A + 256;
        for (int t = 0; t < w_valid; ++t) {
            const int64_t tok_idx = bs_tape_base + t;
            const int64_t qkv_base = tok_idx * qkv_stride;
            if (rg == 0) {
                const float kv = gdn_load_typed(tape_qkv, qkv_base + k_head_off, tape_qkv_dtype);
                const float vv = gdn_load_typed(tape_qkv, qkv_base + v_head_off, tape_qkv_dtype);
                sh_tk[col] = kv;
                sh_tv[col] = vv;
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
                sh_decay_t = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
                sh_beta_t = 1.0f / (1.0f + expf(-b_val));
            }
            __syncthreads();
            if (rg == 0) {
                sh_tk[col] *= sh_reduce[0];
            }
            __syncthreads();
            if constexpr (IS_H2_FP8) {
                if (tid < 32) {
                    gdn_fwht_128_warp0(sh_tk, lane);
                    gdn_fwht_128_warp0(sh_tv, lane);
                }
                __syncthreads();
            }
            const float decay = sh_decay_t;
            const float beta = sh_beta_t;
            float partial_kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                partial_kv = fmaf(sv, sh_tk[row0 + r], partial_kv);
            }
            sh_buf[rg * 128 + col] = partial_kv;
            __syncthreads();
            if (rg == 0) {
                const float kv_mem =
                    sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                sh_td[col] = (sh_tv[col] - kv_mem) * beta;
            }
            __syncthreads();
            const float delta_j = sh_td[col];
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] = fmaf(sh_tk[row0 + r], delta_j, s_reg[r]);
            }
            __syncthreads();
        }
    }

    // 2. Load & L2-normalize all Q_i into sh_B and K_i into sh_A across 16 warps in parallel.
    for (int i = warp_id; i < m_tok; i += 16) {
        const int64_t qkv_base = (bs_tree_base + i) * qkv_stride;
        const int c0 = lane * 4;
        const int64_t q_base = qkv_base + static_cast<int64_t>(hk) * 128 + c0;
        const int64_t k_base = qkv_base + key_dim + static_cast<int64_t>(hk) * 128 + c0;

        float q0 = gdn_load_typed(qkv_tree, q_base + 0, qkv_dtype);
        float q1 = gdn_load_typed(qkv_tree, q_base + 1, qkv_dtype);
        float q2 = gdn_load_typed(qkv_tree, q_base + 2, qkv_dtype);
        float q3 = gdn_load_typed(qkv_tree, q_base + 3, qkv_dtype);

        float k0 = gdn_load_typed(qkv_tree, k_base + 0, qkv_dtype);
        float k1 = gdn_load_typed(qkv_tree, k_base + 1, qkv_dtype);
        float k2 = gdn_load_typed(qkv_tree, k_base + 2, qkv_dtype);
        float k3 = gdn_load_typed(qkv_tree, k_base + 3, qkv_dtype);

        float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
        }
        const float q_sc = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        q0 *= q_sc; q1 *= q_sc; q2 *= q_sc; q3 *= q_sc;
        k0 *= k_sc; k1 *= k_sc; k2 *= k_sc; k3 *= k_sc;

        if constexpr (IS_H2_FP8) {
            gdn_fwht_warp_4<16>(q0, q1, q2, q3, lane, 0.08838834764831845f);
            gdn_fwht_warp_4<16>(k0, k1, k2, k3, lane, 0.08838834764831845f);
        }
        reinterpret_cast<float4*>(sh_B + i * 128)[lane] = make_float4(q0, q1, q2, q3);
        reinterpret_cast<float4*>(sh_A + i * 128)[lane] = make_float4(k0, k1, k2, k3);
    }
    __syncthreads();

    // 3. Build strict-ancestor Gram matrix sh_M[i, j] and ancestor QK matrix sh_QK[i, j].
    const int total_pairs = m_tok * m_tok;
    for (int idx = warp_id; idx < total_pairs; idx += 16) {
        const int i = idx / m_tok;
        const int j = idx - i * m_tok;
        const uint32_t j_bit = 1u << j;
        const bool is_anc = (sh_anc_mask[i] & j_bit) != 0u;
        const bool is_sanc = (sh_sanc_mask[i] & j_bit) != 0u;
        if (is_anc) {
            const float4 qi = reinterpret_cast<const float4*>(sh_B + i * 128)[lane];
            const float4 kj = reinterpret_cast<const float4*>(sh_A + j * 128)[lane];
            float qk = qi.x * kj.x + qi.y * kj.y + qi.z * kj.z + qi.w * kj.w;
            float kk = 0.0f;
            if (is_sanc) {
                const float4 ki = reinterpret_cast<const float4*>(sh_A + i * 128)[lane];
                kk = ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                qk += __shfl_xor_sync(0xFFFFFFFFu, qk, d);
                kk += __shfl_xor_sync(0xFFFFFFFFu, kk, d);
            }
            if (lane == 0) {
                const float coeff = sh_beta[j] * expf(sh_log_g[i] - sh_log_g[j]);
                sh_QK[i * MAX_M + j] = coeff * qk;
                sh_M[i * MAX_M + j] = is_sanc ? (coeff * kk) : 0.0f;
            }
        } else if (lane == 0) {
            sh_QK[i * MAX_M + j] = 0.0f;
            sh_M[i * MAX_M + j] = 0.0f;
        }
    }
    __syncthreads();

    // 4a. Compute sh_B[i] <- G_{0->i} * (S_0^T q_i) directly from register-resident s_reg[32].
    if constexpr (MAX_M <= 16) {
        // sh_buf holds 4 row-groups x 4 tokens x 128 cols (16 * 128 floats) for 4-token batching.
        for (int i0 = 0; i0 < m_tok; i0 += 4) {
            const int n_b = ((m_tok - i0) < 4) ? (m_tok - i0) : 4;
            const float* q0 = sh_B + (i0 + 0) * 128;
            const float* q1 = (n_b > 1) ? (sh_B + (i0 + 1) * 128) : q0;
            const float* q2 = (n_b > 2) ? (sh_B + (i0 + 2) * 128) : q0;
            const float* q3 = (n_b > 3) ? (sh_B + (i0 + 3) * 128) : q0;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r];
                acc0 = fmaf(sv, q0[row0 + r], acc0);
                if (n_b > 1) acc1 = fmaf(sv, q1[row0 + r], acc1);
                if (n_b > 2) acc2 = fmaf(sv, q2[row0 + r], acc2);
                if (n_b > 3) acc3 = fmaf(sv, q3[row0 + r], acc3);
            }
            float* scratch = sh_buf + (rg * 4) * 128;
            scratch[0 * 128 + col] = acc0;
            if (n_b > 1) scratch[1 * 128 + col] = acc1;
            if (n_b > 2) scratch[2 * 128 + col] = acc2;
            if (n_b > 3) scratch[3 * 128 + col] = acc3;
            __syncthreads();
            if (rg == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < n_b) {
                        const int tok = i0 + k;
                        const float sq =
                            sh_buf[(0 * 4 + k) * 128 + col] +
                            sh_buf[(1 * 4 + k) * 128 + col] +
                            sh_buf[(2 * 4 + k) * 128 + col] +
                            sh_buf[(3 * 4 + k) * 128 + col];
                        sh_B[tok * 128 + col] = sh_G0[tok] * sq;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int i = 0; i < m_tok; ++i) {
            const float* qi = sh_B + i * 128;
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                acc = fmaf(s_reg[r], qi[row0 + r], acc);
            }
            sh_buf[rg * 128 + col] = acc;
            __syncthreads();
            if (rg == 0) {
                const float sq =
                    sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                sh_B[i * 128 + col] = sh_G0[i] * sq;
            }
            __syncthreads();
        }
    }

    // 4b. Compute sh_A[i] <- V_i - G_{0->i} * (S_0^T k_i) directly from register-resident s_reg[32].
    if constexpr (!IS_H2_FP8 && MAX_M <= 16) {
        // sh_buf holds 4 row-groups x 4 tokens x 128 cols (16 * 128 floats) for 4-token batching.
        for (int i0 = 0; i0 < m_tok; i0 += 4) {
            const int n_b = ((m_tok - i0) < 4) ? (m_tok - i0) : 4;
            const float* k0 = sh_A + (i0 + 0) * 128;
            const float* k1 = (n_b > 1) ? (sh_A + (i0 + 1) * 128) : k0;
            const float* k2 = (n_b > 2) ? (sh_A + (i0 + 2) * 128) : k0;
            const float* k3 = (n_b > 3) ? (sh_A + (i0 + 3) * 128) : k0;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r];
                acc0 = fmaf(sv, k0[row0 + r], acc0);
                if (n_b > 1) acc1 = fmaf(sv, k1[row0 + r], acc1);
                if (n_b > 2) acc2 = fmaf(sv, k2[row0 + r], acc2);
                if (n_b > 3) acc3 = fmaf(sv, k3[row0 + r], acc3);
            }
            float* scratch = sh_buf + (rg * 4) * 128;
            scratch[0 * 128 + col] = acc0;
            if (n_b > 1) scratch[1 * 128 + col] = acc1;
            if (n_b > 2) scratch[2 * 128 + col] = acc2;
            if (n_b > 3) scratch[3 * 128 + col] = acc3;
            __syncthreads();
            if (rg == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < n_b) {
                        const int tok = i0 + k;
                        const int64_t v_off = (bs_tree_base + tok) * qkv_stride + v_head_off;
                        const float sk =
                            sh_buf[(0 * 4 + k) * 128 + col] +
                            sh_buf[(1 * 4 + k) * 128 + col] +
                            sh_buf[(2 * 4 + k) * 128 + col] +
                            sh_buf[(3 * 4 + k) * 128 + col];
                        const float vv = gdn_load_typed(qkv_tree, v_off, qkv_dtype);
                        sh_A[tok * 128 + col] = vv - sh_G0[tok] * sk;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int i = 0; i < m_tok; ++i) {
            const float* ki = sh_A + i * 128;
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                acc = fmaf(s_reg[r], ki[row0 + r], acc);
            }
            sh_buf[rg * 128 + col] = acc;
            __syncthreads();
            if constexpr (IS_H2_FP8) {
                if (rg == 0) {
                    const int64_t v_off = (bs_tree_base + i) * qkv_stride + v_head_off;
                    const float sk =
                        sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                    sh_A[i * 128 + col] = sh_G0[i] * sk;
                    sh_buf[col] = gdn_load_typed(qkv_tree, v_off, qkv_dtype);
                }
                __syncthreads();
                if (tid < 32) {
                    gdn_fwht_128_warp0(sh_buf, lane);
                }
                __syncthreads();
                if (rg == 0) {
                    sh_A[i * 128 + col] = sh_buf[col] - sh_A[i * 128 + col];
                }
                __syncthreads();
            } else {
                if (rg == 0) {
                    const int64_t v_off = (bs_tree_base + i) * qkv_stride + v_head_off;
                    const float sk =
                        sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                    const float vv = gdn_load_typed(qkv_tree, v_off, qkv_dtype);
                    sh_A[i * 128 + col] = vv - sh_G0[i] * sk;
                }
                __syncthreads();
            }
        }
    }

    // 5. Solve unit lower-triangular (I + M) U = R in topological order in SMEM (0 bank conflicts).
    if (rg == 0) {
        for (int t = 0; t < m_tok; ++t) {
            const int i = sh_topo[t];
            float acc = sh_A[i * 128 + col];
            uint32_t mask = sh_sanc_mask[i];
            while (mask != 0u) {
                const int j = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                acc = fmaf(-sh_M[i * MAX_M + j], sh_A[j * 128 + col], acc);
            }
            sh_A[i * 128 + col] = acc;
        }
    }
    __syncthreads();

    // 6. Recover exact raw outputs O_i = G_{0->i}(S_0^T q_i) + sum_{j in anc(i)} QK[i,j] * U_j.
    for (int i = rg; i < m_tok; i += 4) {
        float acc = sh_B[i * 128 + col];
        uint32_t mask = sh_anc_mask[i];
        while (mask != 0u) {
            const int j = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            acc = fmaf(sh_QK[i * MAX_M + j], sh_A[j * 128 + col], acc);
        }
        sh_B[i * 128 + col] = acc;
    }
    __syncthreads();

    // 7. Parallel 16-warp H2 un-conjugation + RMSNormGated + output emit.
    for (int i = warp_id; i < m_tok; i += 16) {
        const int c0 = lane * 4;
        const float4 r = reinterpret_cast<const float4*>(sh_B + i * 128)[lane];
        float v0 = r.x;
        float v1 = r.y;
        float v2 = r.z;
        float v3 = r.w;
        if constexpr (IS_H2_FP8) {
            gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        }
        float out_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, d);
        }
        const float inv_rms = rsqrtf(out_sq * 0.0078125f + norm_eps);
        const int64_t tok_idx = bs_tree_base + i;
        const int64_t z_src_base =
            static_cast<int64_t>(bs) * z_stride_b + static_cast<int64_t>(i) * z_stride_m +
            static_cast<int64_t>(hv) * 128 + c0;
        const int64_t out_base = tok_idx * val_dim + static_cast<int64_t>(hv) * 128 + c0;
        v0 = v0 * inv_rms * gdn_load_typed(norm_w, c0 + 0, nw_dtype) *
             gdn_silu(gdn_load_typed(z_tree, z_src_base + 0, z_dtype));
        v1 = v1 * inv_rms * gdn_load_typed(norm_w, c0 + 1, nw_dtype) *
             gdn_silu(gdn_load_typed(z_tree, z_src_base + 1, z_dtype));
        v2 = v2 * inv_rms * gdn_load_typed(norm_w, c0 + 2, nw_dtype) *
             gdn_silu(gdn_load_typed(z_tree, z_src_base + 2, z_dtype));
        v3 = v3 * inv_rms * gdn_load_typed(norm_w, c0 + 3, nw_dtype) *
             gdn_silu(gdn_load_typed(z_tree, z_src_base + 3, z_dtype));

        if constexpr (EMIT_FWHT_I8) {
            const int64_t head_base = static_cast<int64_t>(hv) * 128;
            v0 *= static_cast<float>(out_signs[head_base + c0 + 0]);
            v1 *= static_cast<float>(out_signs[head_base + c0 + 1]);
            v2 *= static_cast<float>(out_signs[head_base + c0 + 2]);
            v3 *= static_cast<float>(out_signs[head_base + c0 + 3]);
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
        } else {
            gdn_store_typed(out_ptr, out_base + 0, v0, qkv_dtype);
            gdn_store_typed(out_ptr, out_base + 1, v1, qkv_dtype);
            gdn_store_typed(out_ptr, out_base + 2, v2, qkv_dtype);
            gdn_store_typed(out_ptr, out_base + 3, v3, qkv_dtype);
        }
    }

    // 8. Optional single-pass in-place commit of accepted path using closed-form U and s_reg[32].
    if constexpr (!EMIT_FWHT_I8) {
        if (sh_accept_len > 0) {
            __syncthreads();
            const int alen = sh_accept_len;
            const int last_node = sh_accept[alen - 1];
            const float g_root_last = expf(sh_log_g[last_node]);
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] *= g_root_last;
            }
            for (int p_idx = 0; p_idx < alen; ++p_idx) {
                const int j = sh_accept[p_idx];
                if (tid < 32) {
                    const int64_t k_base =
                        (bs_tree_base + j) * qkv_stride + key_dim +
                        static_cast<int64_t>(hk) * 128 + lane * 4;
                    float k0 = gdn_load_typed(qkv_tree, k_base + 0, qkv_dtype);
                    float k1 = gdn_load_typed(qkv_tree, k_base + 1, qkv_dtype);
                    float k2 = gdn_load_typed(qkv_tree, k_base + 2, qkv_dtype);
                    float k3 = gdn_load_typed(qkv_tree, k_base + 3, qkv_dtype);
                    float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
                    }
                    const float k_sc = rsqrtf(k_sq + 1e-6f);
                    k0 *= k_sc; k1 *= k_sc; k2 *= k_sc; k3 *= k_sc;
                    if constexpr (IS_H2_FP8) {
                        gdn_fwht_warp_4<16>(k0, k1, k2, k3, lane, 0.08838834764831845f);
                    }
                    reinterpret_cast<float4*>(sh_buf)[lane] = make_float4(k0, k1, k2, k3);
                }
                __syncthreads();
                const float coeff = sh_beta[j] * expf(sh_log_g[last_node] - sh_log_g[j]);
                const float dj = sh_A[j * 128 + col] * coeff;
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    s_reg[r] = fmaf(sh_buf[row0 + r], dj, s_reg[r]);
                }
                __syncthreads();
            }
            const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ckpt);
            const uint32_t pos_val = static_cast<uint32_t>(last_node);
            const uint32_t sr_seed =
                (pos_val * 2654435761u) ^
                (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
                (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
                (static_cast<uint32_t>(hv) << 14);
            gdn_store_ckpt_128<STATE_MODE>(
                state_ckpt, state_row_scale, scale_dtype, head_slot, rg, row0, col, lane,
                sh_buf, pace_clip_alpha, expf(sh_g[last_node]), 0, sr_seed, s_reg);
        }
    }
    if (append_tape_ab != 0 && tape_a != nullptr && tape_b != nullptr &&
        (w_valid + m_tok) <= tape_cap) {
        __syncthreads();
        if (tid < m_tok) {
            const int64_t src_a_idx =
                static_cast<int64_t>(bs) * a_stride_b + static_cast<int64_t>(tid) * a_stride_m + hv;
            const int64_t src_b_idx =
                static_cast<int64_t>(bs) * b_stride_b + static_cast<int64_t>(tid) * b_stride_m + hv;
            const int64_t dst_h_idx = (bs_tape_base + w_valid + tid) * num_v_heads + hv;
            gdn_store_typed(
                tape_a, dst_h_idx, gdn_load_typed(a_tree, src_a_idx, a_dtype), tape_a_dtype);
            gdn_store_typed(
                tape_b, dst_h_idx, gdn_load_typed(b_tree, src_b_idx, b_dtype), tape_b_dtype);
        }
    }
    gdn_pdl_trigger();
}

template <int STATE_MODE, bool EMIT_FWHT_I8, int MAX_M>
static inline void gdn_treewy_verify_128_configure_carveout_once(cudaStream_t stream) {
    if constexpr (MAX_M <= 16) {
        static bool configured = false;
        if (!configured) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(
                    gdn_treewy_verify_128_kernel<STATE_MODE, EMIT_FWHT_I8, MAX_M>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    50);
                cudaGetLastError();
                configured = true;
            }
        }
    }
}

template <int STATE_MODE, bool EMIT_FWHT_I8, int MAX_M>
static inline void gdn_launch_treewy_verify_128_impl(
    dim3 grid,
    cudaStream_t stream,
    const void* qkv_tree,
    const void* z_tree,
    const void* a_tree,
    const void* b_tree,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* state_ckpt,
    void* state_row_scale,
    const void* tape_qkv,
    void* tape_a,
    void* tape_b,
    const int32_t* tape_len_t,
    const int32_t* parent_idx_t,
    const int32_t* accept_path_t,
    const int8_t* out_signs,
    void* out_ptr,
    int8_t* out_i8,
    float* out_sc,
    int m_tok,
    int tape_cap,
    int accept_stride,
    int accept_is_batched,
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
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha,
    int out_sub64,
    int append_tape_ab,
    int64_t z_stride_b,
    int64_t z_stride_m,
    int64_t a_stride_b,
    int64_t a_stride_m,
    int64_t b_stride_b,
    int64_t b_stride_m) {
    gdn_treewy_verify_128_configure_carveout_once<STATE_MODE, EMIT_FWHT_I8, MAX_M>(stream);
    gdn_treewy_verify_128_kernel<STATE_MODE, EMIT_FWHT_I8, MAX_M><<<grid, 512, 0, stream>>>(
        qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
        state_ckpt, state_row_scale, tape_qkv, tape_a, tape_b, tape_len_t,
        parent_idx_t, accept_path_t, out_signs, out_ptr, out_i8, out_sc,
        m_tok, tape_cap, accept_stride, accept_is_batched, num_k_heads, num_v_heads,
        qkv_dtype, z_dtype, a_dtype, b_dtype, tape_qkv_dtype, tape_a_dtype, tape_b_dtype,
        alog_dtype, dt_dtype, nw_dtype, scale_dtype, norm_eps, pace_clip_alpha,
        out_sub64, append_tape_ab,
        z_stride_b, z_stride_m, a_stride_b, a_stride_m, b_stride_b, b_stride_m);
}

template <int STATE_MODE, bool EMIT_FWHT_I8>
static inline void gdn_launch_treewy_verify_128(
    dim3 grid,
    cudaStream_t stream,
    const void* qkv_tree,
    const void* z_tree,
    const void* a_tree,
    const void* b_tree,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* state_ckpt,
    void* state_row_scale,
    const void* tape_qkv,
    void* tape_a,
    void* tape_b,
    const int32_t* tape_len_t,
    const int32_t* parent_idx_t,
    const int32_t* accept_path_t,
    const int8_t* out_signs,
    void* out_ptr,
    int8_t* out_i8,
    float* out_sc,
    int m_tok,
    int tape_cap,
    int accept_stride,
    int accept_is_batched,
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
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha,
    int out_sub64,
    int append_tape_ab,
    int64_t z_stride_b,
    int64_t z_stride_m,
    int64_t a_stride_b,
    int64_t a_stride_m,
    int64_t b_stride_b,
    int64_t b_stride_m) {
    if (m_tok <= 8) {
        gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 8>(
            grid, stream, qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
            state_ckpt, state_row_scale, tape_qkv, tape_a, tape_b, tape_len_t,
            parent_idx_t, accept_path_t, out_signs, out_ptr, out_i8, out_sc,
            m_tok, tape_cap, accept_stride, accept_is_batched, num_k_heads, num_v_heads,
            qkv_dtype, z_dtype, a_dtype, b_dtype, tape_qkv_dtype, tape_a_dtype, tape_b_dtype,
            alog_dtype, dt_dtype, nw_dtype, scale_dtype, norm_eps, pace_clip_alpha,
            out_sub64, append_tape_ab,
            z_stride_b, z_stride_m, a_stride_b, a_stride_m, b_stride_b, b_stride_m);
    } else if (m_tok <= 16) {
        gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 16>(
            grid, stream, qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
            state_ckpt, state_row_scale, tape_qkv, tape_a, tape_b, tape_len_t,
            parent_idx_t, accept_path_t, out_signs, out_ptr, out_i8, out_sc,
            m_tok, tape_cap, accept_stride, accept_is_batched, num_k_heads, num_v_heads,
            qkv_dtype, z_dtype, a_dtype, b_dtype, tape_qkv_dtype, tape_a_dtype, tape_b_dtype,
            alog_dtype, dt_dtype, nw_dtype, scale_dtype, norm_eps, pace_clip_alpha,
            out_sub64, append_tape_ab,
            z_stride_b, z_stride_m, a_stride_b, a_stride_m, b_stride_b, b_stride_m);
    } else {
        gdn_launch_treewy_verify_128_impl<STATE_MODE, EMIT_FWHT_I8, 32>(
            grid, stream, qkv_tree, z_tree, a_tree, b_tree, A_log, dt_bias, norm_w,
            state_ckpt, state_row_scale, tape_qkv, tape_a, tape_b, tape_len_t,
            parent_idx_t, accept_path_t, out_signs, out_ptr, out_i8, out_sc,
            m_tok, tape_cap, accept_stride, accept_is_batched, num_k_heads, num_v_heads,
            qkv_dtype, z_dtype, a_dtype, b_dtype, tape_qkv_dtype, tape_a_dtype, tape_b_dtype,
            alog_dtype, dt_dtype, nw_dtype, scale_dtype, norm_eps, pace_clip_alpha,
            out_sub64, append_tape_ab,
            z_stride_b, z_stride_m, a_stride_b, a_stride_m, b_stride_b, b_stride_m);
    }
}

// General Single-Pass Closed-Form TreeWY + Bole Verifier for head_k_dim <= 128, head_v_dim <= 128.
// Grid: (num_v_heads, batch_sz), Block: 512 threads (4 row-groups x 128 cols). Zero stack spills.
__global__ void __launch_bounds__(512, 1)
gdn_treewy_verify_general_kernel(
    const void* __restrict__ qkv_tree,
    const void* __restrict__ z_tree,
    const void* __restrict__ a_tree,
    const void* __restrict__ b_tree,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    void* __restrict__ state_ckpt,
    void* __restrict__ state_row_scale,
    const void* __restrict__ tape_qkv,
    const void* __restrict__ tape_a,
    const void* __restrict__ tape_b,
    const int32_t* __restrict__ tape_len_t,
    const int32_t* __restrict__ parent_idx_t,
    const int32_t* __restrict__ accept_path_t,
    void* __restrict__ out_ptr,
    int m_tok,
    int tape_cap,
    int accept_stride,
    int accept_is_batched,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int state_mode,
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
    int scale_dtype,
    float norm_eps,
    float pace_clip_alpha) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;
    const int col = tid & 127;
    const int warp_id = tid >> 5;
    const int warp_in_rg = col >> 5;
    const int lane = tid & 31;

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const int64_t bs_tape_base = static_cast<int64_t>(bs) * tape_cap;
    const int64_t bs_tree_base = static_cast<int64_t>(bs) * m_tok;
    const bool is_h2_fp8 = (state_mode == GDN_STATE_H2_FP8);
    const bool use_fwht = is_h2_fp8 && (head_k_dim == head_v_dim) &&
                          (head_k_dim == 32 || head_k_dim == 64 || head_k_dim == 128);

    __shared__ float sh_A[32 * 128];
    __shared__ float sh_B[32 * 128];
    __shared__ float sh_M[32 * 32];
    __shared__ float sh_QK[32 * 32];
    __shared__ float sh_buf[4 * 128];
    __shared__ float sh_g[32];
    __shared__ float sh_log_g[32];
    __shared__ float sh_beta[32];
    __shared__ float sh_reduce[8];
    __shared__ int sh_parent[32];
    __shared__ int sh_topo[32];
    __shared__ uint32_t sh_anc_mask[32];
    __shared__ uint32_t sh_sanc_mask[32];
    __shared__ int sh_accept[32];
    __shared__ int sh_accept_len;
    __shared__ float sh_decay_t;
    __shared__ float sh_beta_t;

    if (tid < m_tok && tid < 32) {
        sh_parent[tid] = parent_idx_t[tid];
    }
    int w_valid = (tape_len_t != nullptr && tape_cap > 0) ? tape_len_t[bs] : 0;
    if (w_valid < 0) w_valid = 0;
    if (w_valid > tape_cap) w_valid = tape_cap;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    __syncthreads();

    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        uint32_t placed = 0u;
        int out_pos = 0;
        for (int pass = 0; pass < m_tok && out_pos < m_tok; ++pass) {
            for (int i = 0; i < m_tok; ++i) {
                if ((placed & (1u << i)) != 0u) continue;
                const int p = sh_parent[i];
                if (p < 0 || ((placed & (1u << p)) != 0u)) {
                    sh_topo[out_pos++] = i;
                    placed |= (1u << i);
                }
            }
        }
        for (int i = 0; i < m_tok && out_pos < m_tok; ++i) {
            if ((placed & (1u << i)) == 0u) {
                sh_topo[out_pos++] = i;
                placed |= (1u << i);
            }
        }
        for (int i = 0; i < m_tok; ++i) {
            const int64_t h_idx = (bs_tree_base + i) * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
            sh_g[i] = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_beta[i] = 1.0f / (1.0f + expf(-b_val));
        }
        for (int t = 0; t < m_tok; ++t) {
            const int i = sh_topo[t];
            const int p = sh_parent[i];
            const uint32_t p_anc = (p >= 0 && p < m_tok) ? sh_anc_mask[p] : 0u;
            sh_sanc_mask[i] = p_anc;
            sh_anc_mask[i] = p_anc | (1u << i);
            sh_log_g[i] = ((p >= 0 && p < m_tok) ? sh_log_g[p] : 0.0f) + sh_g[i];
        }
        int alen = 0;
        if (accept_path_t != nullptr && accept_stride > 0) {
            const int64_t a_off =
                (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
            const int lim = (accept_stride < 32) ? accept_stride : 32;
            for (int k = 0; k < lim; ++k) {
                const int node = accept_path_t[a_off + k];
                if (node < 0 || node >= m_tok) break;
                sh_accept[alen++] = node;
            }
        }
        sh_accept_len = alen;
    }
    __syncthreads();

    // Load S_0 ONCE from HBM into s_reg[32].
    const int row0 = rg * 32;
    const int64_t s_head_off = head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    const int64_t sc_head_base = head_slot * head_k_dim;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int row_idx = row0 + r;
        float sv = 0.0f;
        if (row_idx < head_k_dim && col < head_v_dim) {
            const int64_t pos = static_cast<int64_t>(row_idx) * head_v_dim + col;
            if (state_mode == GDN_STATE_H2_FP8) {
                const uint8_t* s_fp8 = reinterpret_cast<const uint8_t*>(state_ckpt) + s_head_off;
                const float rsc = gdn_load_typed(state_row_scale, sc_head_base + row_idx, scale_dtype);
                sv = gdn_e4m3fn_to_f32(s_fp8[pos]) * rsc;
            } else if (state_mode == GDN_STATE_BF16_SR) {
                const __nv_bfloat16* s_bf16 =
                    reinterpret_cast<const __nv_bfloat16*>(state_ckpt) + s_head_off;
                sv = __bfloat162float(s_bf16[pos]);
            } else {
                const float* s_f32 = reinterpret_cast<const float*>(state_ckpt) + s_head_off;
                sv = s_f32[pos];
            }
        }
        s_reg[r] = sv;
    }

    auto fwht_vec_warp0 = [&](float* vec) {
        if (head_k_dim == 128) {
            gdn_fwht_128_warp0(vec, lane);
        } else if (head_k_dim == 64) {
            gdn_fwht_64_warp0(vec, lane);
        } else if (head_k_dim == 32) {
            gdn_fwht_32_warp0(vec, lane);
        }
    };

    if (w_valid > 0) {
        float* sh_tk = sh_A;
        float* sh_tv = sh_A + 128;
        float* sh_td = sh_A + 256;
        for (int t = 0; t < w_valid; ++t) {
            const int64_t tok_idx = bs_tape_base + t;
            const int64_t qkv_base = tok_idx * qkv_stride;
            if (rg == 0) {
                const float kv = (col < head_k_dim)
                    ? gdn_load_typed(tape_qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + col, tape_qkv_dtype)
                    : 0.0f;
                const float vv = (col < head_v_dim)
                    ? gdn_load_typed(tape_qkv, qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + col, tape_qkv_dtype)
                    : 0.0f;
                sh_tk[col] = kv;
                sh_tv[col] = vv;
                float k_sq = kv * kv;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
                }
                if (lane == 0) sh_reduce[warp_id] = k_sq;
            }
            __syncthreads();
            if (tid == 0) {
                const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
                sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
                const int64_t h_idx = tok_idx * num_v_heads + hv;
                const float a_val = gdn_load_typed(tape_a, h_idx, tape_a_dtype);
                const float b_val = gdn_load_typed(tape_b, h_idx, tape_b_dtype);
                sh_decay_t = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
                sh_beta_t = 1.0f / (1.0f + expf(-b_val));
            }
            __syncthreads();
            if (rg == 0) sh_tk[col] *= sh_reduce[0];
            __syncthreads();
            if (use_fwht && tid < 32) {
                fwht_vec_warp0(sh_tk);
                fwht_vec_warp0(sh_tv);
            }
            __syncthreads();
            const float decay = sh_decay_t;
            const float beta = sh_beta_t;
            float partial_kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                partial_kv = fmaf(sv, sh_tk[row0 + r], partial_kv);
            }
            sh_buf[rg * 128 + col] = partial_kv;
            __syncthreads();
            if (rg == 0) {
                const float kv_mem =
                    sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                sh_td[col] = (col < head_v_dim) ? ((sh_tv[col] - kv_mem) * beta) : 0.0f;
            }
            __syncthreads();
            const float delta_j = sh_td[col];
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (row0 + r < head_k_dim && col < head_v_dim) {
                    s_reg[r] = fmaf(sh_tk[row0 + r], delta_j, s_reg[r]);
                }
            }
            __syncthreads();
        }
    }

    // Load Q_i into sh_B and K_i into sh_A (zero-padded to 128).
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(head_k_dim));
    for (int i = warp_id; i < m_tok; i += 16) {
        const int64_t qkv_base = (bs_tree_base + i) * qkv_stride;
        const int c0 = lane * 4;
        float q0 = (c0 + 0 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + static_cast<int64_t>(hk) * head_k_dim + c0 + 0, qkv_dtype) : 0.0f;
        float q1 = (c0 + 1 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + static_cast<int64_t>(hk) * head_k_dim + c0 + 1, qkv_dtype) : 0.0f;
        float q2 = (c0 + 2 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + static_cast<int64_t>(hk) * head_k_dim + c0 + 2, qkv_dtype) : 0.0f;
        float q3 = (c0 + 3 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + static_cast<int64_t>(hk) * head_k_dim + c0 + 3, qkv_dtype) : 0.0f;

        float k0 = (c0 + 0 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 0, qkv_dtype) : 0.0f;
        float k1 = (c0 + 1 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 1, qkv_dtype) : 0.0f;
        float k2 = (c0 + 2 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 2, qkv_dtype) : 0.0f;
        float k3 = (c0 + 3 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 3, qkv_dtype) : 0.0f;

        float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
        }
        const float q_sc = rsqrtf(q_sq + 1e-6f) * inv_sqrt_dk;
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        reinterpret_cast<float4*>(sh_B + i * 128)[lane] = make_float4(q0 * q_sc, q1 * q_sc, q2 * q_sc, q3 * q_sc);
        reinterpret_cast<float4*>(sh_A + i * 128)[lane] = make_float4(k0 * k_sc, k1 * k_sc, k2 * k_sc, k3 * k_sc);
        if (use_fwht) {
            __syncwarp();
            fwht_vec_warp0(sh_B + i * 128);
            fwht_vec_warp0(sh_A + i * 128);
        }
    }
    __syncthreads();

    // Form sh_M and sh_QK across 16 warps in parallel.
    const int total_pairs = m_tok * m_tok;
    for (int idx = warp_id; idx < total_pairs; idx += 16) {
        const int i = idx / m_tok;
        const int j = idx - i * m_tok;
        const uint32_t j_bit = 1u << j;
        const bool is_anc = (sh_anc_mask[i] & j_bit) != 0u;
        const bool is_sanc = (sh_sanc_mask[i] & j_bit) != 0u;
        if (is_anc) {
            const float4 qi = reinterpret_cast<const float4*>(sh_B + i * 128)[lane];
            const float4 kj = reinterpret_cast<const float4*>(sh_A + j * 128)[lane];
            float qk = qi.x * kj.x + qi.y * kj.y + qi.z * kj.z + qi.w * kj.w;
            float kk = 0.0f;
            if (is_sanc) {
                const float4 ki = reinterpret_cast<const float4*>(sh_A + i * 128)[lane];
                kk = ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                qk += __shfl_xor_sync(0xFFFFFFFFu, qk, d);
                kk += __shfl_xor_sync(0xFFFFFFFFu, kk, d);
            }
            if (lane == 0) {
                const float coeff = sh_beta[j] * expf(sh_log_g[i] - sh_log_g[j]);
                sh_QK[i * 32 + j] = coeff * qk;
                sh_M[i * 32 + j] = is_sanc ? (coeff * kk) : 0.0f;
            }
        } else if (lane == 0) {
            sh_QK[i * 32 + j] = 0.0f;
            sh_M[i * 32 + j] = 0.0f;
        }
    }
    __syncthreads();

    // Compute G_{0->i} * (S_0^T q_i) into sh_B[i].
    for (int i = 0; i < m_tok; ++i) {
        const float* qi = sh_B + i * 128;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            acc = fmaf(s_reg[r], qi[row0 + r], acc);
        }
        sh_buf[rg * 128 + col] = acc;
        __syncthreads();
        if (rg == 0) {
            const float sq =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            sh_B[i * 128 + col] = (col < head_v_dim) ? (expf(sh_log_g[i]) * sq) : 0.0f;
        }
        __syncthreads();
    }

    // Compute V_i - G_{0->i} * (S_0^T k_i) into sh_A[i].
    for (int i = 0; i < m_tok; ++i) {
        const float* ki = sh_A + i * 128;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            acc = fmaf(s_reg[r], ki[row0 + r], acc);
        }
        sh_buf[rg * 128 + col] = acc;
        __syncthreads();
        if (rg == 0) {
            const float sk =
                sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
            sh_A[i * 128 + col] = (col < head_v_dim) ? (expf(sh_log_g[i]) * sk) : 0.0f;
            sh_buf[col] = (col < head_v_dim)
                ? gdn_load_typed(qkv_tree, (bs_tree_base + i) * qkv_stride + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + col, qkv_dtype)
                : 0.0f;
        }
        __syncthreads();
        if (use_fwht && tid < 32) {
            fwht_vec_warp0(sh_buf);
        }
        __syncthreads();
        if (rg == 0) {
            sh_A[i * 128 + col] = (col < head_v_dim) ? (sh_buf[col] - sh_A[i * 128 + col]) : 0.0f;
        }
        __syncthreads();
    }

    // Forward substitution (I + M) U = R in topological order.
    if (rg == 0 && col < head_v_dim) {
        for (int t = 0; t < m_tok; ++t) {
            const int i = sh_topo[t];
            float acc = sh_A[i * 128 + col];
            uint32_t mask = sh_sanc_mask[i];
            while (mask != 0u) {
                const int j = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                acc = fmaf(-sh_M[i * 32 + j], sh_A[j * 128 + col], acc);
            }
            sh_A[i * 128 + col] = acc;
        }
    }
    __syncthreads();

    // Recover outputs O_i into sh_B[i].
    for (int i = rg; i < m_tok; i += 4) {
        if (col < head_v_dim) {
            float acc = sh_B[i * 128 + col];
            uint32_t mask = sh_anc_mask[i];
            while (mask != 0u) {
                const int j = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                acc = fmaf(sh_QK[i * 32 + j], sh_A[j * 128 + col], acc);
            }
            sh_B[i * 128 + col] = acc;
        } else {
            sh_B[i * 128 + col] = 0.0f;
        }
    }
    __syncthreads();

    const float inv_dv = 1.0f / static_cast<float>(head_v_dim);
    for (int i = warp_id; i < m_tok; i += 16) {
        if (use_fwht) {
            fwht_vec_warp0(sh_B + i * 128);
            __syncwarp();
        }
        const int c0 = lane * 4;
        const float4 r = reinterpret_cast<const float4*>(sh_B + i * 128)[lane];
        float v0 = (c0 + 0 < head_v_dim) ? r.x : 0.0f;
        float v1 = (c0 + 1 < head_v_dim) ? r.y : 0.0f;
        float v2 = (c0 + 2 < head_v_dim) ? r.z : 0.0f;
        float v3 = (c0 + 3 < head_v_dim) ? r.w : 0.0f;
        float out_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            out_sq += __shfl_xor_sync(0xFFFFFFFFu, out_sq, d);
        }
        const float inv_rms = rsqrtf(out_sq * inv_dv + norm_eps);
        const int64_t tok_idx = bs_tree_base + i;
        const int64_t z_base = tok_idx * val_dim + static_cast<int64_t>(hv) * head_v_dim + c0;
        if (c0 + 0 < head_v_dim) {
            const float out0 = v0 * inv_rms * gdn_load_typed(norm_w, c0 + 0, nw_dtype) *
                               gdn_silu(gdn_load_typed(z_tree, z_base + 0, z_dtype));
            gdn_store_typed(out_ptr, z_base + 0, out0, qkv_dtype);
        }
        if (c0 + 1 < head_v_dim) {
            const float out1 = v1 * inv_rms * gdn_load_typed(norm_w, c0 + 1, nw_dtype) *
                               gdn_silu(gdn_load_typed(z_tree, z_base + 1, z_dtype));
            gdn_store_typed(out_ptr, z_base + 1, out1, qkv_dtype);
        }
        if (c0 + 2 < head_v_dim) {
            const float out2 = v2 * inv_rms * gdn_load_typed(norm_w, c0 + 2, nw_dtype) *
                               gdn_silu(gdn_load_typed(z_tree, z_base + 2, z_dtype));
            gdn_store_typed(out_ptr, z_base + 2, out2, qkv_dtype);
        }
        if (c0 + 3 < head_v_dim) {
            const float out3 = v3 * inv_rms * gdn_load_typed(norm_w, c0 + 3, nw_dtype) *
                               gdn_silu(gdn_load_typed(z_tree, z_base + 3, z_dtype));
            gdn_store_typed(out_ptr, z_base + 3, out3, qkv_dtype);
        }
    }

    // Optional in-place commit of accepted path.
    if (sh_accept_len > 0) {
        __syncthreads();
        const int alen = sh_accept_len;
        const int last_node = sh_accept[alen - 1];
        const float g_root_last = expf(sh_log_g[last_node]);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= g_root_last;
        }
        for (int p_idx = 0; p_idx < alen; ++p_idx) {
            const int j = sh_accept[p_idx];
            if (tid < 32) {
                const int64_t qkv_base = (bs_tree_base + j) * qkv_stride;
                const int c0 = lane * 4;
                float k0 = (c0 + 0 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 0, qkv_dtype) : 0.0f;
                float k1 = (c0 + 1 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 1, qkv_dtype) : 0.0f;
                float k2 = (c0 + 2 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 2, qkv_dtype) : 0.0f;
                float k3 = (c0 + 3 < head_k_dim) ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + c0 + 3, qkv_dtype) : 0.0f;
                float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
                }
                const float k_sc = rsqrtf(k_sq + 1e-6f);
                reinterpret_cast<float4*>(sh_buf)[lane] = make_float4(k0 * k_sc, k1 * k_sc, k2 * k_sc, k3 * k_sc);
                if (use_fwht) {
                    __syncwarp();
                    fwht_vec_warp0(sh_buf);
                }
            }
            __syncthreads();
            const float coeff = sh_beta[j] * expf(sh_log_g[last_node] - sh_log_g[j]);
            const float dj = (col < head_v_dim) ? (sh_A[j * 128 + col] * coeff) : 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (row0 + r < head_k_dim && col < head_v_dim) {
                    s_reg[r] = fmaf(sh_buf[row0 + r], dj, s_reg[r]);
                }
            }
            __syncthreads();
        }
        const float last_decay = expf(sh_g[last_node]);
        if (state_mode == GDN_STATE_H2_FP8) {
            uint8_t* s_fp8 = reinterpret_cast<uint8_t*>(state_ckpt) + s_head_off;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int row_idx = row0 + r;
                float val = (row_idx < head_k_dim && col < head_v_dim) ? s_reg[r] : 0.0f;
                if (pace_clip_alpha > 0.0f) {
                    val = fmaxf(-pace_clip_alpha, fminf(pace_clip_alpha, val));
                }
                float sq = (col < head_v_dim) ? (val * val) : 0.0f;
                float am = (col < head_v_dim) ? fabsf(val) : 0.0f;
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
                    const float row_rms = sqrtf(tot_sq * inv_dv);
                    const float clip_lim = fmaxf(row_rms * (5.0f + 3.0f * last_decay), 1e-6f);
                    if (row_amax > clip_lim) {
                        val = fmaxf(-clip_lim, fminf(clip_lim, val));
                        row_amax = clip_lim;
                    }
                }
                const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
                const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
                if (row_idx < head_k_dim && col < head_v_dim) {
                    s_fp8[static_cast<int64_t>(row_idx) * head_v_dim + col] =
                        gdn_f32_to_e4m3fn(val * inv_scale);
                }
                if (row_idx < head_k_dim && col == 0) {
                    gdn_store_typed(state_row_scale, sc_head_base + row_idx, row_scale, scale_dtype);
                }
                __syncthreads();
            }
        } else if (state_mode == GDN_STATE_BF16_SR) {
            __nv_bfloat16* s_bf16 = reinterpret_cast<__nv_bfloat16*>(state_ckpt) + s_head_off;
            const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ckpt);
            const uint32_t sr_seed =
                (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
                (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
                (static_cast<uint32_t>(hv) << 14);
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int row_idx = row0 + r;
                if (row_idx < head_k_dim && col < head_v_dim) {
                    s_bf16[static_cast<int64_t>(row_idx) * head_v_dim + col] =
                        gdn_bf16_sr_store(
                            s_reg[r],
                            sr_seed ^ (static_cast<uint32_t>(row_idx) << 7) ^ static_cast<uint32_t>(col));
                }
            }
        } else {
            float* s_f32 = reinterpret_cast<float*>(state_ckpt) + s_head_off;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int row_idx = row0 + r;
                if (row_idx < head_k_dim && col < head_v_dim) {
                    s_f32[static_cast<int64_t>(row_idx) * head_v_dim + col] = s_reg[r];
                }
            }
        }
    }
    gdn_pdl_trigger();
}

// Lightweight companion commit kernel: commits accept_path[0..L-1] in-place to state (128x128).
// Loads state ONCE into s_reg[32], steps ONLY accepted path nodes, writes back ONCE.
template <int STATE_MODE>
__global__ void __launch_bounds__(512, 1)
gdn_treewy_commit_128_kernel(
    const void* __restrict__ qkv_tree,
    const void* __restrict__ a_tree,
    const void* __restrict__ b_tree,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    void* __restrict__ state_ptr,
    void* __restrict__ state_row_scale,
    const int32_t* __restrict__ accept_path_t,
    int m_tok,
    int accept_stride,
    int accept_is_batched,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int scale_dtype,
    float pace_clip_alpha,
    int pos_base) {
    static constexpr bool IS_H2_FP8 = (STATE_MODE == GDN_STATE_H2_FP8);
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;
    const int col = tid & 127;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_accept[32];
    __shared__ int sh_accept_len;
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        const int64_t a_off =
            (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
        const int lim = (accept_stride < 32) ? accept_stride : 32;
        int alen = 0;
        for (int k = 0; k < lim; ++k) {
            const int node = accept_path_t[a_off + k];
            if (node < 0 || node >= m_tok) break;
            sh_accept[alen++] = node;
        }
        sh_accept_len = alen;
    }
    __syncthreads();
    const int alen = sh_accept_len;
    if (alen <= 0) {
        return;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;
    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t bs_tree_base = static_cast<int64_t>(bs) * m_tok;
    const int64_t k_head_off = key_dim + static_cast<int64_t>(hk) * 128 + col;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    const int row0 = rg * 32;
    float s_reg[32];
    gdn_load_ckpt_128<STATE_MODE>(
        state_ptr, state_row_scale, scale_dtype, head_slot, row0, col, s_reg);

    float last_decay = 1.0f;
    for (int p = 0; p < alen; ++p) {
        const int node = sh_accept[p];
        const int64_t tok_idx = bs_tree_base + node;
        const int64_t qkv_base = tok_idx * qkv_stride;
        if (rg == 0) {
            const float kv = gdn_load_typed(qkv_tree, qkv_base + k_head_off, qkv_dtype);
            const float vv = gdn_load_typed(qkv_tree, qkv_base + v_head_off, qkv_dtype);
            sh_k[col] = kv;
            sh_v[col] = vv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (lane == 0) sh_reduce[warp_id] = k_sq;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
            sh_decay = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        if (rg == 0) sh_k[col] *= sh_reduce[0];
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

    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ptr);
    const uint32_t pos_val = static_cast<uint32_t>(pos_base + sh_accept[alen - 1]);
    const uint32_t sr_seed =
        (pos_val * 2654435761u) ^
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
        (static_cast<uint32_t>(hv) << 14);
    gdn_store_ckpt_128<STATE_MODE>(
        state_ptr, state_row_scale, scale_dtype, head_slot, rg, row0, col, lane,
        sh_buf, pace_clip_alpha, last_decay, 0, sr_seed, s_reg);
    gdn_pdl_trigger();
}

// Batched all-layers companion commit kernel: commits accept_path[0..L-1] in-place across all
// uniform 128x128 GDN layers (batch_sz = 1) in a single launch with grid = (num_v_heads, num_layers).
// Static SMEM ~19.3 KB -> 2 CTAs/SM (32 warps/SM) at 64 KB carveout; pre-norms alen <= 16 in parallel
// across warps so the state-update loop uses only 2 __syncthreads() barriers per accepted token.
template <int STATE_MODE>
__global__ void __launch_bounds__(512, 1)
gdn_treewy_commit_batched_128_kernel(
    const int64_t* __restrict__ qkv_ptrs,
    const int64_t* __restrict__ a_ptrs,
    const int64_t* __restrict__ b_ptrs,
    const int64_t* __restrict__ alog_ptrs,
    const int64_t* __restrict__ dt_ptrs,
    const int64_t* __restrict__ state_ptrs,
    const int64_t* __restrict__ scale_ptrs,
    const int32_t* __restrict__ accept_path_t,
    const int32_t* __restrict__ n_keep_dev,
    int num_layers,
    int m_tok,
    int accept_stride,
    int num_k_heads,
    int num_v_heads,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int scale_dtype,
    float pace_clip_alpha,
    int pos_base) {
    static constexpr bool IS_H2_FP8 = (STATE_MODE == GDN_STATE_H2_FP8);
    const int hv = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (hv >= num_v_heads || layer >= num_layers) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;
    const int col = tid & 127;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const void* __restrict__ qkv_tree =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(qkv_ptrs[layer]));
    const void* __restrict__ a_tree =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(a_ptrs[layer]));
    const void* __restrict__ b_tree =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(b_ptrs[layer]));
    const void* __restrict__ A_log =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(alog_ptrs[layer]));
    const void* __restrict__ dt_bias =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(dt_ptrs[layer]));
    void* __restrict__ state_ptr =
        reinterpret_cast<void*>(static_cast<uintptr_t>(state_ptrs[layer]));
    void* __restrict__ state_row_scale =
        (scale_ptrs != nullptr)
            ? reinterpret_cast<void*>(static_cast<uintptr_t>(scale_ptrs[layer]))
            : nullptr;

    __shared__ alignas(16) float sh_k_all[16 * 128];
    __shared__ alignas(16) float sh_v_all[16 * 128];
    __shared__ alignas(16) float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_decay_arr[16];
    __shared__ float sh_beta_arr[16];
    __shared__ float sh_reduce[8];
    __shared__ int sh_accept[32];
    __shared__ int sh_accept_len;
    __shared__ float sh_neg_exp_alog;
    __shared__ float sh_dt_val;
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    if (tid == 0) {
        const int eff_n_keep = (n_keep_dev != nullptr) ? __ldg(n_keep_dev) : accept_stride;
        if (eff_n_keep <= 0) {
            sh_accept_len = 0;
        } else {
            sh_neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
            sh_dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
            int lim = (accept_stride < 32) ? accept_stride : 32;
            if (eff_n_keep < lim) {
                lim = eff_n_keep;
            }
            int alen = 0;
            for (int k = 0; k < lim; ++k) {
                const int node = accept_path_t[k];
                if (node < 0 || node >= m_tok) break;
                sh_accept[alen++] = node;
            }
            sh_accept_len = alen;
        }
    }
    __syncthreads();
    const int alen = sh_accept_len;
    if (alen <= 0) {
        return;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;
    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * 128;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * 128;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t k_head_off = key_dim + static_cast<int64_t>(hk) * 128 + col;
    const int64_t v_head_off = key_dim * 2 + static_cast<int64_t>(hv) * 128 + col;
    const int64_t head_slot = static_cast<int64_t>(hv);
    const int row0 = rg * 32;

    // Pre-load & L2-normalize all alen <= 16 keys/values + decay/beta across warps BEFORE
    // materializing s_reg[32] to keep peak register pressure well within 2 CTAs/SM bounds.
    if (alen <= 16) {
        if (warp_id < alen) {
            const int node = sh_accept[warp_id];
            const int64_t tok_idx = static_cast<int64_t>(node);
            const int64_t qkv_base = tok_idx * qkv_stride;
            const int c0 = lane * 4;
            const int64_t k_base = qkv_base + key_dim + static_cast<int64_t>(hk) * 128 + c0;
            const int64_t v_base = qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * 128 + c0;

            float k0 = gdn_load_typed(qkv_tree, k_base + 0, qkv_dtype);
            float k1 = gdn_load_typed(qkv_tree, k_base + 1, qkv_dtype);
            float k2 = gdn_load_typed(qkv_tree, k_base + 2, qkv_dtype);
            float k3 = gdn_load_typed(qkv_tree, k_base + 3, qkv_dtype);

            float v0 = gdn_load_typed(qkv_tree, v_base + 0, qkv_dtype);
            float v1 = gdn_load_typed(qkv_tree, v_base + 1, qkv_dtype);
            float v2 = gdn_load_typed(qkv_tree, v_base + 2, qkv_dtype);
            float v3 = gdn_load_typed(qkv_tree, v_base + 3, qkv_dtype);

            float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            const float k_sc = rsqrtf(k_sq + 1e-6f);
            k0 *= k_sc;
            k1 *= k_sc;
            k2 *= k_sc;
            k3 *= k_sc;

            if constexpr (IS_H2_FP8) {
                gdn_fwht_warp_4<16>(k0, k1, k2, k3, lane, 0.08838834764831845f);
                gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            }
            reinterpret_cast<float4*>(sh_k_all + warp_id * 128)[lane] = make_float4(k0, k1, k2, k3);
            reinterpret_cast<float4*>(sh_v_all + warp_id * 128)[lane] = make_float4(v0, v1, v2, v3);

            if (lane == 0) {
                const int64_t h_idx = tok_idx * num_v_heads + hv;
                const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
                const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
                sh_decay_arr[warp_id] = expf(sh_neg_exp_alog * gdn_softplus(a_val + sh_dt_val));
                sh_beta_arr[warp_id] = 1.0f / (1.0f + expf(-b_val));
            }
        }
    }

    float s_reg[32];
    gdn_load_ckpt_128<STATE_MODE>(
        state_ptr, state_row_scale, scale_dtype, head_slot, row0, col, s_reg);

    float last_decay = 1.0f;
    if (alen <= 16) {
        __syncthreads();
        for (int p = 0; p < alen; ++p) {
            const float* k_p = sh_k_all + p * 128;
            const float* v_p = sh_v_all + p * 128;
            const float decay = sh_decay_arr[p];
            const float beta = sh_beta_arr[p];
            last_decay = decay;

            float partial_kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                partial_kv = fmaf(sv, k_p[row0 + r], partial_kv);
            }
            sh_buf[rg * 128 + col] = partial_kv;
            __syncthreads();
            if (rg == 0) {
                const float kv_mem =
                    sh_buf[col] + sh_buf[128 + col] + sh_buf[256 + col] + sh_buf[384 + col];
                sh_delta[col] = (v_p[col] - kv_mem) * beta;
            }
            __syncthreads();
            const float delta_j = sh_delta[col];
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] = fmaf(k_p[row0 + r], delta_j, s_reg[r]);
            }
        }
    } else {
        float* sh_k = sh_k_all;
        float* sh_v = sh_v_all;
        for (int p = 0; p < alen; ++p) {
            const int node = sh_accept[p];
            const int64_t tok_idx = static_cast<int64_t>(node);
            const int64_t qkv_base = tok_idx * qkv_stride;
            if (rg == 0) {
                const float kv = gdn_load_typed(qkv_tree, qkv_base + k_head_off, qkv_dtype);
                const float vv = gdn_load_typed(qkv_tree, qkv_base + v_head_off, qkv_dtype);
                sh_k[col] = kv;
                sh_v[col] = vv;
                float k_sq = kv * kv;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
                }
                if (lane == 0) sh_reduce[warp_id] = k_sq;
            }
            __syncthreads();
            if (tid == 0) {
                const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
                sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
                const int64_t h_idx = tok_idx * num_v_heads + hv;
                const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
                const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
                sh_decay = expf(sh_neg_exp_alog * gdn_softplus(a_val + sh_dt_val));
                sh_beta = 1.0f / (1.0f + expf(-b_val));
            }
            __syncthreads();
            if (rg == 0) sh_k[col] *= sh_reduce[0];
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
    }

    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ptr);
    const uint32_t pos_val = static_cast<uint32_t>(pos_base + sh_accept[alen - 1]);
    const uint32_t sr_seed =
        (pos_val * 2654435761u) ^
        (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
        (static_cast<uint32_t>(hv) << 14);
    gdn_store_ckpt_128<STATE_MODE>(
        state_ptr, state_row_scale, scale_dtype, head_slot, rg, row0, col, lane,
        sh_buf, pace_clip_alpha, last_decay, 0, sr_seed, s_reg);
    gdn_pdl_trigger();
}

template <int STATE_MODE>
static inline void gdn_commit_batched_128_configure_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                gdn_treewy_commit_batched_128_kernel<STATE_MODE>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                50);
            cudaGetLastError();
            configured = true;
        }
    }
}

// Alias-safe batched Conv1D checkpoint commit across all GDN layers in a single launch.
// Grid = (num_layers, (qkv_dim + 255) / 256), block = 256.
// conv_ckpt[0, c, t] is laid out as c * ksz + t; tape_raw[0, raw_t, c] is raw_t * qkv_dim + c.
template <typename T>
__global__ void __launch_bounds__(256, 2)
gdn_conv_commit_batched_kernel(
    const int64_t* __restrict__ conv_ckpt_ptrs,
    const int64_t* __restrict__ tape_raw_ptrs,
    const int32_t* __restrict__ conv_idx,
    const int32_t* __restrict__ accept_path_t,
    const int32_t* __restrict__ n_keep_dev,
    int accept_stride,
    int num_layers,
    int qkv_dim,
    int ksz,
    int m_tok) {
    const int layer = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (layer >= num_layers || c >= qkv_dim || ksz <= 0 || ksz > 8) {
        return;
    }

    int eff_n_keep = accept_stride;
    if (n_keep_dev != nullptr) {
        eff_n_keep = __ldg(n_keep_dev);
        if (eff_n_keep <= 0) {
            return;
        }
        if (eff_n_keep > accept_stride) {
            eff_n_keep = accept_stride;
        }
    }

    T* __restrict__ ckpt =
        reinterpret_cast<T*>(static_cast<uintptr_t>(conv_ckpt_ptrs[layer]));
    const T* __restrict__ tape =
        reinterpret_cast<const T*>(static_cast<uintptr_t>(tape_raw_ptrs[layer]));
    const int64_t ckpt_base = static_cast<int64_t>(c) * ksz;

    T vals[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < ksz) {
            int idx = -1;
            if (n_keep_dev != nullptr) {
                const int logical = eff_n_keep - ksz + t;
                if (logical < 0) {
                    idx = ksz + logical;
                } else {
                    const int node = accept_path_t[logical];
                    idx = (node >= 0 && node < m_tok) ? (ksz + node) : -1;
                }
            } else if (conv_idx != nullptr) {
                idx = conv_idx[t];
            }
            if (idx >= 0 && idx < ksz) {
                vals[t] = ckpt[ckpt_base + idx];
            } else {
                const int raw_t = idx - ksz;
                if (raw_t >= 0 && raw_t < m_tok) {
                    vals[t] = tape[static_cast<int64_t>(raw_t) * qkv_dim + c];
                } else {
                    vals[t] = ckpt[ckpt_base + t];
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < ksz) {
            ckpt[ckpt_base + t] = vals[t];
        }
    }
}

// General in-place accepted-path commit kernel for head_k_dim <= 128, head_v_dim <= 128.
// Loads state ONCE into s_reg[32], steps ONLY accept_path[0..L-1], writes back ONCE.
__global__ void __launch_bounds__(512, 1)
gdn_treewy_commit_general_kernel(
    const void* __restrict__ qkv_tree,
    const void* __restrict__ a_tree,
    const void* __restrict__ b_tree,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    void* __restrict__ state_ptr,
    void* __restrict__ state_row_scale,
    const int32_t* __restrict__ accept_path_t,
    int m_tok,
    int accept_stride,
    int accept_is_batched,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int state_mode,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype,
    int scale_dtype,
    float pace_clip_alpha,
    int pos_base) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 7;
    const int col = tid & 127;
    const int warp_id = tid >> 5;
    const int warp_in_rg = col >> 5;
    const int lane = tid & 31;

    __shared__ int sh_accept[32];
    __shared__ int sh_accept_len;
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_buf[512];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    float neg_exp_alog = 0.0f;
    float dt_val = 0.0f;
    if (tid == 0) {
        neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        const int64_t a_off =
            (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
        const int lim = (accept_stride < 32) ? accept_stride : 32;
        int alen = 0;
        for (int k = 0; k < lim; ++k) {
            const int node = accept_path_t[a_off + k];
            if (node < 0 || node >= m_tok) break;
            sh_accept[alen++] = node;
        }
        sh_accept_len = alen;
    }
    __syncthreads();
    const int alen = sh_accept_len;
    if (alen <= 0) {
        return;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;
    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t bs_tree_base = static_cast<int64_t>(bs) * m_tok;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const int64_t s_head_off = head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    const int64_t sc_head_base = head_slot * head_k_dim;
    const bool use_fwht = (state_mode == GDN_STATE_H2_FP8) && (head_k_dim == head_v_dim) &&
                          (head_k_dim == 32 || head_k_dim == 64 || head_k_dim == 128);

    const int row0 = rg * 32;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int row_idx = row0 + r;
        float sv = 0.0f;
        if (row_idx < head_k_dim && col < head_v_dim) {
            const int64_t pos = static_cast<int64_t>(row_idx) * head_v_dim + col;
            if (state_mode == GDN_STATE_H2_FP8) {
                const uint8_t* s_fp8 = reinterpret_cast<const uint8_t*>(state_ptr) + s_head_off;
                const float rsc = gdn_load_typed(state_row_scale, sc_head_base + row_idx, scale_dtype);
                sv = gdn_e4m3fn_to_f32(s_fp8[pos]) * rsc;
            } else if (state_mode == GDN_STATE_BF16_SR) {
                const __nv_bfloat16* s_bf16 =
                    reinterpret_cast<const __nv_bfloat16*>(state_ptr) + s_head_off;
                sv = __bfloat162float(s_bf16[pos]);
            } else {
                const float* s_f32 = reinterpret_cast<const float*>(state_ptr) + s_head_off;
                sv = s_f32[pos];
            }
        }
        s_reg[r] = sv;
    }

    float last_decay = 1.0f;
    for (int p = 0; p < alen; ++p) {
        const int node = sh_accept[p];
        const int64_t tok_idx = bs_tree_base + node;
        const int64_t qkv_base = tok_idx * qkv_stride;
        if (rg == 0) {
            const float kv = (col < head_k_dim)
                ? gdn_load_typed(qkv_tree, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + col, qkv_dtype)
                : 0.0f;
            const float vv = (col < head_v_dim)
                ? gdn_load_typed(qkv_tree, qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + col, qkv_dtype)
                : 0.0f;
            sh_k[col] = kv;
            sh_v[col] = vv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (lane == 0) sh_reduce[warp_id] = k_sq;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
            sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
            const int64_t h_idx = tok_idx * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_tree, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_tree, h_idx, b_dtype);
            sh_decay = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
            sh_beta = 1.0f / (1.0f + expf(-b_val));
        }
        __syncthreads();
        if (rg == 0) sh_k[col] *= sh_reduce[0];
        __syncthreads();
        if (use_fwht && tid < 32) {
            if (head_k_dim == 128) {
                gdn_fwht_128_warp0(sh_k, lane);
                gdn_fwht_128_warp0(sh_v, lane);
            } else if (head_k_dim == 64) {
                gdn_fwht_64_warp0(sh_k, lane);
                gdn_fwht_64_warp0(sh_v, lane);
            } else {
                gdn_fwht_32_warp0(sh_k, lane);
                gdn_fwht_32_warp0(sh_v, lane);
            }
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
            sh_delta[col] = (col < head_v_dim) ? ((sh_v[col] - kv_mem) * beta) : 0.0f;
        }
        __syncthreads();
        const float delta_j = sh_delta[col];
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            if (row0 + r < head_k_dim && col < head_v_dim) {
                s_reg[r] = fmaf(sh_k[row0 + r], delta_j, s_reg[r]);
            }
        }
        __syncthreads();
    }

    const float inv_dv = 1.0f / static_cast<float>(head_v_dim);
    if (state_mode == GDN_STATE_H2_FP8) {
        uint8_t* s_fp8 = reinterpret_cast<uint8_t*>(state_ptr) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            float val = (row_idx < head_k_dim && col < head_v_dim) ? s_reg[r] : 0.0f;
            if (pace_clip_alpha > 0.0f) {
                val = fmaxf(-pace_clip_alpha, fminf(pace_clip_alpha, val));
            }
            float sq = (col < head_v_dim) ? (val * val) : 0.0f;
            float am = (col < head_v_dim) ? fabsf(val) : 0.0f;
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
                const float row_rms = sqrtf(tot_sq * inv_dv);
                const float clip_lim = fmaxf(row_rms * (5.0f + 3.0f * last_decay), 1e-6f);
                if (row_amax > clip_lim) {
                    val = fmaxf(-clip_lim, fminf(clip_lim, val));
                    row_amax = clip_lim;
                }
            }
            const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
            if (row_idx < head_k_dim && col < head_v_dim) {
                s_fp8[static_cast<int64_t>(row_idx) * head_v_dim + col] =
                    gdn_f32_to_e4m3fn(val * inv_scale);
            }
            if (row_idx < head_k_dim && col == 0) {
                gdn_store_typed(state_row_scale, sc_head_base + row_idx, row_scale, scale_dtype);
            }
            __syncthreads();
        }
    } else if (state_mode == GDN_STATE_BF16_SR) {
        __nv_bfloat16* s_bf16 = reinterpret_cast<__nv_bfloat16*>(state_ptr) + s_head_off;
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ptr);
        const uint32_t pos_val = static_cast<uint32_t>(pos_base + sh_accept[alen - 1]);
        const uint32_t sr_seed =
            (pos_val * 2654435761u) ^
            (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
            (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
            (static_cast<uint32_t>(hv) << 14);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            if (row_idx < head_k_dim && col < head_v_dim) {
                s_bf16[static_cast<int64_t>(row_idx) * head_v_dim + col] =
                    gdn_bf16_sr_store(
                        s_reg[r],
                        sr_seed ^ (static_cast<uint32_t>(row_idx) << 7) ^ static_cast<uint32_t>(col));
            }
        }
    } else {
        float* s_f32 = reinterpret_cast<float*>(state_ptr) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            if (row_idx < head_k_dim && col < head_v_dim) {
                s_f32[static_cast<int64_t>(row_idx) * head_v_dim + col] = s_reg[r];
            }
        }
    }
    gdn_pdl_trigger();
}

// O(1) PLE dilated conv1d read-only verify kernel over ring buffer with optional corrx0 tape fix.
// Supports arbitrary dilation >= 1, arbitrary kernel_size >= 1, chains (any M) and trees (M <= 64).
// NEVER writes to ring_state or ring_pos_t -> O(1) rollback on reject. Zero stack spills.
__global__ void __launch_bounds__(256, 2)
conv1d_ring_verify_kernel(
    const void* __restrict__ x_spec,
    const void* __restrict__ ring_state,
    const void* __restrict__ ring_pos_t,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    const int32_t* __restrict__ parent_idx_t,
    void* __restrict__ tape_raw,
    const void* __restrict__ tape_len_t,
    void* __restrict__ y_out,
    void* __restrict__ write_tape_qkv,
    int batch_sz,
    int m_tok,
    int channels,
    int ring_len,
    int kernel_size,
    int dilation,
    int tape_cap,
    int has_parent,
    int pos_is_i64,
    int tape_len_is_i64,
    int x_dtype,
    int state_dtype,
    int w_dtype,
    int bias_dtype,
    int tape_dtype,
    int write_tape_qkv_dtype,
    int apply_silu,
    int append_tape_raw,
    int64_t x_stride_b,
    int64_t x_stride_m) {
    __shared__ int sh_parent[64];
    if (has_parent != 0 && threadIdx.x < static_cast<unsigned int>(m_tok) && threadIdx.x < 64u) {
        sh_parent[threadIdx.x] = parent_idx_t[threadIdx.x];
    }
    __syncthreads();

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(batch_sz) * m_tok * channels;
    if (idx >= total) {
        return;
    }

    const int c = static_cast<int>(idx % channels);
    const int64_t bm = idx / channels;
    const int m = static_cast<int>(bm % m_tok);
    const int bs = static_cast<int>(bm / m_tok);

    const int64_t t0 = pos_is_i64
        ? reinterpret_cast<const int64_t*>(ring_pos_t)[bs]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ring_pos_t)[bs]);
    int64_t tape_len = 0;
    if (tape_raw != nullptr && tape_len_t != nullptr && tape_cap > 0) {
        tape_len = tape_len_is_i64
            ? reinterpret_cast<const int64_t*>(tape_len_t)[bs]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(tape_len_t)[bs]);
        if (tape_len < 0) tape_len = 0;
        if (tape_len > tape_cap) tape_len = tape_cap;
    }

    const int64_t st_base = (static_cast<int64_t>(bs) * channels + c) * ring_len;
    const int64_t w_base = static_cast<int64_t>(c) * kernel_size;
    const int64_t x_bs_base = static_cast<int64_t>(bs) * x_stride_b;
    const int64_t tape_bs_base = static_cast<int64_t>(bs) * tape_cap * channels;

    float acc = (bias != nullptr) ? gdn_load_typed(bias, c, bias_dtype) : 0.0f;

    if (has_parent == 0) {
        for (int k = 0; k < kernel_size; ++k) {
            const int delta = (kernel_size - 1 - k) * dilation;
            float xv = 0.0f;
            if (delta <= m) {
                const int src_m = m - delta;
                xv = gdn_load_typed(
                    x_spec, x_bs_base + static_cast<int64_t>(src_m) * x_stride_m + c, x_dtype);
            } else {
                const int64_t steps_past_root = static_cast<int64_t>(delta - m);
                if (tape_len > 0 && steps_past_root <= tape_len) {
                    const int64_t tape_pos = tape_len - steps_past_root;
                    xv = gdn_load_typed(
                        tape_raw, tape_bs_base + tape_pos * channels + c, tape_dtype);
                } else {
                    const int64_t tau = t0 - (steps_past_root - tape_len);
                    if (tau >= 0) {
                        int64_t slot = tau % ring_len;
                        if (slot < 0) slot += ring_len;
                        xv = gdn_load_typed(ring_state, st_base + slot, state_dtype);
                    }
                }
            }
            acc = fmaf(xv, gdn_load_typed(weight, w_base + k, w_dtype), acc);
        }
    } else {
        int cur = m;
        int steps_past_root = 0;
        for (int k = kernel_size - 1; k >= 0; --k) {
            float xv = 0.0f;
            if (cur >= 0) {
                xv = gdn_load_typed(
                    x_spec, x_bs_base + static_cast<int64_t>(cur) * x_stride_m + c, x_dtype);
            } else if (tape_len > 0 && static_cast<int64_t>(steps_past_root) <= tape_len) {
                // corrx0 exact tree-root boundary: read trailing uncommitted ReplaySSM raw tokens.
                const int64_t tape_pos = tape_len - static_cast<int64_t>(steps_past_root);
                xv = gdn_load_typed(
                    tape_raw, tape_bs_base + tape_pos * channels + c, tape_dtype);
            } else {
                const int64_t tau = t0 - (static_cast<int64_t>(steps_past_root) - tape_len);
                if (tau >= 0) {
                    int64_t slot = tau % ring_len;
                    if (slot < 0) slot += ring_len;
                    xv = gdn_load_typed(ring_state, st_base + slot, state_dtype);
                }
            }
            acc = fmaf(xv, gdn_load_typed(weight, w_base + k, w_dtype), acc);
            if (k > 0) {
                for (int s = 0; s < dilation; ++s) {
                    if (cur >= 0) {
                        cur = sh_parent[cur];
                        if (cur < 0) {
                            steps_past_root = 1;
                        }
                    } else {
                        steps_past_root += 1;
                    }
                }
            }
        }
    }

    if (apply_silu != 0) {
        acc = gdn_silu(acc);
    }
    gdn_store_typed(y_out, idx, acc, x_dtype);
    if (append_tape_raw != 0 && tape_raw != nullptr && tape_len_t != nullptr &&
        (tape_len + m) < tape_cap) {
        const int64_t tape_dst_off = tape_bs_base + (tape_len + m) * channels + c;
        const float x_cur = gdn_load_typed(
            x_spec, x_bs_base + static_cast<int64_t>(m) * x_stride_m + c, x_dtype);
        gdn_store_typed(tape_raw, tape_dst_off, x_cur, tape_dtype);
        if (write_tape_qkv != nullptr) {
            gdn_store_typed(write_tape_qkv, tape_dst_off, acc, write_tape_qkv_dtype);
        }
    }
}

// Selective O(1)-rollback commit kernel: writes ONLY accepted tokens to ring_state.
__global__ void __launch_bounds__(256, 2)
conv1d_ring_commit_kernel(
    const void* __restrict__ x_spec,
    void* __restrict__ ring_state,
    const void* __restrict__ ring_pos_t,
    const int32_t* __restrict__ accept_len_t,
    const int32_t* __restrict__ accept_path_t,
    int batch_sz,
    int m_tok,
    int channels,
    int ring_len,
    int path_stride,
    int path_is_batched,
    int pos_is_i64,
    int x_dtype,
    int state_dtype) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(batch_sz) * channels;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % channels);
    const int bs = static_cast<int>(idx / channels);
    int n_acc = accept_len_t[bs];
    if (n_acc <= 0) {
        return;
    }
    if (n_acc > m_tok) {
        n_acc = m_tok;
    }
    const int64_t t0 = pos_is_i64
        ? reinterpret_cast<const int64_t*>(ring_pos_t)[bs]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ring_pos_t)[bs]);
    const int64_t st_base = (static_cast<int64_t>(bs) * channels + c) * ring_len;
    const int64_t x_bs_base = static_cast<int64_t>(bs) * m_tok * channels;
    const int64_t p_base = (path_is_batched != 0) ? (static_cast<int64_t>(bs) * path_stride) : 0;

    for (int j = 0; j < n_acc; ++j) {
        int node = j;
        if (accept_path_t != nullptr && path_stride > 0) {
            if (j >= path_stride) break;
            node = accept_path_t[p_base + j];
            if (node < 0 || node >= m_tok) break;
        }
        const float xv = gdn_load_typed(
            x_spec, x_bs_base + static_cast<int64_t>(node) * channels + c, x_dtype);
        int64_t slot = (t0 + j) % ring_len;
        if (slot < 0) slot += ring_len;
        gdn_store_typed(ring_state, st_base + slot, xv, state_dtype);
    }
}

__global__ void __launch_bounds__(256, 2)
conv1d_ring_advance_pos_kernel(
    void* __restrict__ ring_pos_t,
    const int32_t* __restrict__ accept_len_t,
    int batch_sz,
    int m_tok,
    int pos_is_i64) {
    const int bs = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (bs >= batch_sz) {
        return;
    }
    int n_acc = accept_len_t[bs];
    if (n_acc <= 0) {
        return;
    }
    if (n_acc > m_tok) {
        n_acc = m_tok;
    }
    if (pos_is_i64 != 0) {
        reinterpret_cast<int64_t*>(ring_pos_t)[bs] += static_cast<int64_t>(n_acc);
    } else {
        reinterpret_cast<int32_t*>(ring_pos_t)[bs] += n_acc;
    }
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
    TORCH_CHECK(state_row_scale.dim() == 3 && state_row_scale.is_contiguous(),
                "state_row_scale must be contiguous [B, H_v, 128]");
    const int scale_dtype = gdn_dtype_to_code(state_row_scale.scalar_type());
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
        state_row_scale.data_ptr(),
        tape_len_t.data_ptr<int32_t>(),
        static_cast<int>(tape_cap),
        static_cast<int>(num_k_heads),
        static_cast<int>(num_v_heads),
        gdn_dtype_to_code(qkv_c.scalar_type()),
        gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()),
        gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()),
        scale_dtype,
        static_cast<float>(pace_clip_alpha));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline int gdn_resolve_state_mode(const torch::Tensor& state, int64_t state_mode) {
    if (state_mode >= 0) {
        TORCH_CHECK(state_mode == GDN_STATE_FP32 || state_mode == GDN_STATE_BF16_SR ||
                    state_mode == GDN_STATE_H2_FP8,
                    "state_mode must be 0 (FP32), 1 (BF16-SR), or 2 (H2-FP8)");
        if (state_mode == GDN_STATE_H2_FP8) {
            TORCH_CHECK(state.element_size() == 1,
                        "state_mode=2 (H2-FP8) requires 1-byte uint8/float8_e4m3fn state");
        } else if (state_mode == GDN_STATE_BF16_SR) {
            TORCH_CHECK(state.scalar_type() == torch::kBFloat16,
                        "state_mode=1 (BF16-SR) requires bfloat16 state");
        } else {
            TORCH_CHECK(state.scalar_type() == torch::kFloat32,
                        "state_mode=0 (FP32) requires float32 state");
        }
        return static_cast<int>(state_mode);
    }
    if (state.element_size() == 1) {
        return GDN_STATE_H2_FP8;
    }
    if (state.scalar_type() == torch::kBFloat16) {
        return GDN_STATE_BF16_SR;
    }
    TORCH_CHECK(state.scalar_type() == torch::kFloat32,
                "state must be float32, bfloat16, or 1-byte E4M3FN uint8/float8_e4m3fn");
    return GDN_STATE_FP32;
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
    double norm_eps,
    bool append_tape_ab) {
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
    TORCH_CHECK(m_tok >= 0 && m_tok <= 32, "gdn_tree_verify_fwht_i8 supports 0 <= M <= 32");
    const int64_t val_dim = num_v_heads * 128;
    const int64_t n_groups = val_dim / subspace_dim;

    c10::cuda::CUDAGuard device_guard(qkv_tree.device());
    auto out_i8 = torch::empty({batch_sz, m_tok, val_dim}, qkv_tree.options().dtype(torch::kInt8));
    auto out_sc = torch::empty({batch_sz, m_tok, n_groups}, qkv_tree.options().dtype(torch::kFloat32));
    if (batch_sz == 0 || m_tok == 0) {
        return {out_i8, out_sc};
    }

    const int smode = gdn_resolve_state_mode(state_ckpt, -1);

    torch::Tensor sc_c;
    void* sc_ptr = nullptr;
    int scale_dtype = 0;
    if (smode == GDN_STATE_H2_FP8) {
        TORCH_CHECK(state_row_scale_opt.has_value() && state_row_scale_opt.value().defined(),
                    "state_row_scale_opt is required when state_ckpt is FP8");
        sc_c = state_row_scale_opt.value().contiguous();
        TORCH_CHECK(sc_c.is_cuda() && sc_c.numel() == batch_sz * num_v_heads * 128,
                    "state_row_scale shape must be [B, H_v, 128]");
        scale_dtype = gdn_dtype_to_code(sc_c.scalar_type());
        sc_ptr = sc_c.data_ptr();
    }

    auto qkv_c = qkv_tree.is_contiguous() ? qkv_tree : qkv_tree.contiguous();
    auto prep_strided_3d = [batch_sz, m_tok](const torch::Tensor& t, int64_t& sb, int64_t& sm) {
        if (t.dim() == 3 && t.stride(2) == 1) {
            sb = (batch_sz > 1) ? t.stride(0) : 0;
            sm = t.stride(1);
            return t;
        }
        auto tc = t.contiguous();
        const int64_t last_d = tc.size(tc.dim() - 1);
        sb = m_tok * last_d;
        sm = last_d;
        return tc;
    };
    int64_t z_sb = 0, z_sm = 0, a_sb = 0, a_sm = 0, b_sb = 0, b_sm = 0;
    auto z_c = prep_strided_3d(z_tree, z_sb, z_sm);
    auto a_c = prep_strided_3d(a_tree, a_sb, a_sm);
    auto b_c = prep_strided_3d(b_tree, b_sb, b_sm);
    auto alog_c = A_log.is_contiguous() ? A_log : A_log.contiguous();
    auto dt_c = dt_bias.is_contiguous() ? dt_bias : dt_bias.contiguous();
    auto nw_c = norm_w.is_contiguous() ? norm_w : norm_w.contiguous();
    auto parent_c = (parent_idx_t.scalar_type() == torch::kInt32 && parent_idx_t.is_contiguous())
        ? parent_idx_t
        : parent_idx_t.to(torch::kInt32).contiguous();
    auto signs_c = out_signs.is_contiguous() ? out_signs : out_signs.contiguous();

    const int64_t tape_cap = (tape_qkv.defined() && tape_qkv.dim() == 3) ? tape_qkv.size(1) : 0;
    torch::Tensor tqkv_c, ta_c, tb_c, tlen_c;
    const void* tqkv_ptr = nullptr;
    void* ta_ptr = nullptr;
    void* tb_ptr = nullptr;
    const int32_t* tlen_ptr = nullptr;
    int tqkv_dt = 0;
    int ta_dt = 0;
    int tb_dt = 0;
    if (tape_cap > 0 && tape_len_t.defined() && tape_len_t.numel() >= batch_sz) {
        if (append_tape_ab) {
            TORCH_CHECK(tape_a.is_cuda() && tape_b.is_cuda() &&
                        tape_a.is_contiguous() && tape_b.is_contiguous() &&
                        tape_a.dim() == 3 && tape_b.dim() == 3 &&
                        tape_a.size(0) == batch_sz && tape_b.size(0) == batch_sz &&
                        tape_a.size(1) == tape_cap && tape_b.size(1) == tape_cap &&
                        tape_a.size(2) == num_v_heads && tape_b.size(2) == num_v_heads,
                        "append_tape_ab requires contiguous CUDA tape_a and tape_b [B, W, H_v]");
        }
        tqkv_c = tape_qkv.is_contiguous() ? tape_qkv : tape_qkv.contiguous();
        ta_c = tape_a.is_contiguous() ? tape_a : tape_a.contiguous();
        tb_c = tape_b.is_contiguous() ? tape_b : tape_b.contiguous();
        tlen_c = (tape_len_t.scalar_type() == torch::kInt32 && tape_len_t.is_contiguous())
            ? tape_len_t
            : tape_len_t.to(torch::kInt32).contiguous();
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
    const int append_ab_flag = append_tape_ab ? 1 : 0;

    if (smode == GDN_STATE_H2_FP8) {
        gdn_launch_treewy_verify_128<GDN_STATE_H2_FP8, true>(
            grid, stream,
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), sc_ptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), nullptr, signs_c.data_ptr<int8_t>(),
            nullptr, out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap), 0, 0,
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), scale_dtype,
            static_cast<float>(norm_eps), 0.0f, (subspace_dim == 64) ? 1 : 0, append_ab_flag,
            z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
    } else if (smode == GDN_STATE_BF16_SR) {
        gdn_launch_treewy_verify_128<GDN_STATE_BF16_SR, true>(
            grid, stream,
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), nullptr, signs_c.data_ptr<int8_t>(),
            nullptr, out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap), 0, 0,
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), 0,
            static_cast<float>(norm_eps), 0.0f, (subspace_dim == 64) ? 1 : 0, append_ab_flag,
            z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
    } else {
        gdn_launch_treewy_verify_128<GDN_STATE_FP32, true>(
            grid, stream,
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), nullptr, signs_c.data_ptr<int8_t>(),
            nullptr, out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap), 0, 0,
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), 0,
            static_cast<float>(norm_eps), 0.0f, (subspace_dim == 64) ? 1 : 0, append_ab_flag,
            z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_i8, out_sc};
}

torch::Tensor mate_cuda_gdn_decode_step_h2fp8(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_fp8,
    torch::Tensor state_row_scale,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps,
    double pace_clip_alpha,
    bool use_sr) {
    TORCH_CHECK(qkv.is_cuda() && z.is_cuda() && a.is_cuda() && b.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && norm_w.is_cuda() &&
                state_fp8.is_cuda() && state_row_scale.is_cuda(),
                "gdn_decode_step_h2fp8 inputs must be CUDA tensors");
    TORCH_CHECK(state_fp8.dim() == 4 && state_fp8.is_contiguous() &&
                state_fp8.element_size() == 1,
                "state_fp8 must be contiguous 1-byte uint8/float8_e4m3fn [B, H_v, D_k, D_v]");
    TORCH_CHECK(state_row_scale.dim() == 3 && state_row_scale.is_contiguous(),
                "state_row_scale must be contiguous [B, H_v, D_k]");
    TORCH_CHECK(head_k_dim > 0 && head_v_dim > 0 && head_k_dim <= 256 && head_v_dim <= 256,
                "head dims must be in [1, 256]");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");

    const int64_t batch_sz = state_fp8.size(0);
    const int64_t val_dim = num_v_heads * head_v_dim;
    TORCH_CHECK(state_fp8.size(1) == num_v_heads && state_fp8.size(2) == head_k_dim &&
                state_fp8.size(3) == head_v_dim,
                "state_fp8 shape mismatch");
    TORCH_CHECK(state_row_scale.size(0) == batch_sz && state_row_scale.size(1) == num_v_heads &&
                state_row_scale.size(2) == head_k_dim,
                "state_row_scale shape must be [B, H_v, D_k]");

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

    const int scale_dtype = gdn_dtype_to_code(state_row_scale.scalar_type());
    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (head_k_dim == 128 && head_v_dim == 128) {
        gdn_decode_step_h2fp8_128_kernel<<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            reinterpret_cast<uint8_t*>(state_fp8.data_ptr()),
            state_row_scale.data_ptr(), out.data_ptr(),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), scale_dtype,
            static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha),
            use_sr ? 1 : 0);
    } else {
        gdn_decode_step_h2fp8_general_kernel<<<grid, 256, 0, stream>>>(
            qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            reinterpret_cast<uint8_t*>(state_fp8.data_ptr()),
            state_row_scale.data_ptr(), out.data_ptr(),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim), static_cast<int>(head_v_dim),
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
            gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), scale_dtype,
            static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha),
            use_sr ? 1 : 0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor mate_cuda_gdn_treewy_verify(
    torch::Tensor qkv_tree,
    torch::Tensor z_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    c10::optional<torch::Tensor> tape_qkv_opt,
    c10::optional<torch::Tensor> tape_a_opt,
    c10::optional<torch::Tensor> tape_b_opt,
    c10::optional<torch::Tensor> tape_len_t_opt,
    torch::Tensor parent_idx_t,
    c10::optional<torch::Tensor> accept_path_opt,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode,
    double norm_eps,
    double pace_clip_alpha) {
    TORCH_CHECK(qkv_tree.is_cuda() && z_tree.is_cuda() && a_tree.is_cuda() &&
                b_tree.is_cuda() && A_log.is_cuda() && dt_bias.is_cuda() &&
                norm_w.is_cuda() && state_ckpt.is_cuda() && parent_idx_t.is_cuda(),
                "gdn_treewy_verify inputs must be CUDA tensors");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(head_k_dim > 0 && head_v_dim > 0 && head_k_dim <= 128 && head_v_dim <= 128,
                "gdn_treewy_verify supports head dims in [1, 128]");
    TORCH_CHECK(state_ckpt.dim() == 4 && state_ckpt.is_contiguous() &&
                state_ckpt.size(1) == num_v_heads && state_ckpt.size(2) == head_k_dim &&
                state_ckpt.size(3) == head_v_dim,
                "state_ckpt must be contiguous [B, H_v, D_k, D_v]");

    const int64_t batch_sz = state_ckpt.size(0);
    const int64_t m_tok = qkv_tree.size(1);
    TORCH_CHECK(m_tok >= 0 && m_tok <= 32, "gdn_treewy_verify supports 0 <= N <= 32");
    const int64_t val_dim = num_v_heads * head_v_dim;

    c10::cuda::CUDAGuard device_guard(qkv_tree.device());
    auto out = torch::empty({batch_sz, m_tok, val_dim}, qkv_tree.options());
    if (batch_sz == 0 || m_tok == 0) {
        return out;
    }

    const int smode = gdn_resolve_state_mode(state_ckpt, state_mode);

    void* sc_ptr = nullptr;
    int scale_dtype = 0;
    if (smode == GDN_STATE_H2_FP8) {
        TORCH_CHECK(state_row_scale_opt.has_value() && state_row_scale_opt.value().defined(),
                    "state_row_scale_opt is required when state_mode=2 (H2-FP8)");
        const auto& sc_t = state_row_scale_opt.value();
        TORCH_CHECK(sc_t.is_cuda() && sc_t.is_contiguous() &&
                    sc_t.numel() == batch_sz * num_v_heads * head_k_dim,
                    "state_row_scale must be contiguous CUDA [B, H_v, D_k]");
        scale_dtype = gdn_dtype_to_code(sc_t.scalar_type());
        sc_ptr = sc_t.data_ptr();
    }

    auto qkv_c = qkv_tree.is_contiguous() ? qkv_tree : qkv_tree.contiguous();
    auto prep_strided_3d = [batch_sz, m_tok](const torch::Tensor& t, int64_t& sb, int64_t& sm) {
        if (t.dim() == 3 && t.stride(2) == 1) {
            sb = (batch_sz > 1) ? t.stride(0) : 0;
            sm = t.stride(1);
            return t;
        }
        auto tc = t.contiguous();
        const int64_t last_d = tc.size(tc.dim() - 1);
        sb = m_tok * last_d;
        sm = last_d;
        return tc;
    };
    int64_t z_sb = 0, z_sm = 0, a_sb = 0, a_sm = 0, b_sb = 0, b_sm = 0;
    auto z_c = prep_strided_3d(z_tree, z_sb, z_sm);
    auto a_c = prep_strided_3d(a_tree, a_sb, a_sm);
    auto b_c = prep_strided_3d(b_tree, b_sb, b_sm);
    auto alog_c = A_log.is_contiguous() ? A_log : A_log.contiguous();
    auto dt_c = dt_bias.is_contiguous() ? dt_bias : dt_bias.contiguous();
    auto nw_c = norm_w.is_contiguous() ? norm_w : norm_w.contiguous();
    auto parent_c = (parent_idx_t.scalar_type() == torch::kInt32 && parent_idx_t.is_contiguous())
        ? parent_idx_t
        : parent_idx_t.to(torch::kInt32).contiguous();

    int64_t tape_cap = 0;
    torch::Tensor tqkv_c, ta_c, tb_c, tlen_c;
    const void* tqkv_ptr = nullptr;
    void* ta_ptr = nullptr;
    void* tb_ptr = nullptr;
    const int32_t* tlen_ptr = nullptr;
    int tqkv_dt = 0;
    int ta_dt = 0;
    int tb_dt = 0;
    if (tape_qkv_opt.has_value() && tape_qkv_opt.value().defined() &&
        tape_qkv_opt.value().dim() == 3 && tape_qkv_opt.value().size(1) > 0 &&
        tape_len_t_opt.has_value() && tape_len_t_opt.value().defined() &&
        tape_len_t_opt.value().numel() >= batch_sz) {
        tape_cap = tape_qkv_opt.value().size(1);
        tqkv_c = tape_qkv_opt.value().contiguous();
        ta_c = tape_a_opt.value().contiguous();
        tb_c = tape_b_opt.value().contiguous();
        tlen_c = tape_len_t_opt.value().to(torch::kInt32).contiguous();
        tqkv_ptr = tqkv_c.data_ptr();
        ta_ptr = ta_c.data_ptr();
        tb_ptr = tb_c.data_ptr();
        tlen_ptr = tlen_c.data_ptr<int32_t>();
        tqkv_dt = gdn_dtype_to_code(tqkv_c.scalar_type());
        ta_dt = gdn_dtype_to_code(ta_c.scalar_type());
        tb_dt = gdn_dtype_to_code(tb_c.scalar_type());
    }

    torch::Tensor accept_c;
    const int32_t* accept_ptr = nullptr;
    int accept_stride = 0;
    int accept_is_batched = 0;
    if (accept_path_opt.has_value() && accept_path_opt.value().defined() &&
        accept_path_opt.value().numel() > 0) {
        accept_c = accept_path_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(accept_c.is_cuda(), "accept_path must be a CUDA tensor");
        if (accept_c.dim() >= 2) {
            TORCH_CHECK(accept_c.size(0) == batch_sz, "batched accept_path must have shape [B, L]");
            accept_stride = static_cast<int>(accept_c.size(1));
            accept_is_batched = 1;
        } else {
            accept_stride = static_cast<int>(accept_c.numel());
            accept_is_batched = 0;
        }
        accept_ptr = accept_c.data_ptr<int32_t>();
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (head_k_dim == 128 && head_v_dim == 128) {
        if (smode == GDN_STATE_H2_FP8) {
            gdn_launch_treewy_verify_128<GDN_STATE_H2_FP8, false>(
                grid, stream,
                qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
                state_ckpt.data_ptr(), sc_ptr,
                tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
                parent_c.data_ptr<int32_t>(), accept_ptr, nullptr,
                out.data_ptr(), nullptr, nullptr,
                static_cast<int>(m_tok), static_cast<int>(tape_cap),
                accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
                gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
                tqkv_dt, ta_dt, tb_dt,
                gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
                gdn_dtype_to_code(nw_c.scalar_type()), scale_dtype,
                static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha), 0, 0,
                z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
        } else if (smode == GDN_STATE_BF16_SR) {
            gdn_launch_treewy_verify_128<GDN_STATE_BF16_SR, false>(
                grid, stream,
                qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
                state_ckpt.data_ptr(), nullptr,
                tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
                parent_c.data_ptr<int32_t>(), accept_ptr, nullptr,
                out.data_ptr(), nullptr, nullptr,
                static_cast<int>(m_tok), static_cast<int>(tape_cap),
                accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
                gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
                tqkv_dt, ta_dt, tb_dt,
                gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
                gdn_dtype_to_code(nw_c.scalar_type()), 0,
                static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha), 0, 0,
                z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
        } else {
            gdn_launch_treewy_verify_128<GDN_STATE_FP32, false>(
                grid, stream,
                qkv_c.data_ptr(), z_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
                state_ckpt.data_ptr(), nullptr,
                tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
                parent_c.data_ptr<int32_t>(), accept_ptr, nullptr,
                out.data_ptr(), nullptr, nullptr,
                static_cast<int>(m_tok), static_cast<int>(tape_cap),
                accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_c.scalar_type()),
                gdn_dtype_to_code(a_c.scalar_type()), gdn_dtype_to_code(b_c.scalar_type()),
                tqkv_dt, ta_dt, tb_dt,
                gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
                gdn_dtype_to_code(nw_c.scalar_type()), 0,
                static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha), 0, 0,
                z_sb, z_sm, a_sb, a_sm, b_sb, b_sm);
        }
    } else {
        auto z_gen = z_c.contiguous();
        auto a_gen = a_c.contiguous();
        auto b_gen = b_c.contiguous();
        gdn_treewy_verify_general_kernel<<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(), z_gen.data_ptr(), a_gen.data_ptr(), b_gen.data_ptr(),
            alog_c.data_ptr(), dt_c.data_ptr(), nw_c.data_ptr(),
            state_ckpt.data_ptr(), sc_ptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr,
            parent_c.data_ptr<int32_t>(), accept_ptr, out.data_ptr(),
            static_cast<int>(m_tok), static_cast<int>(tape_cap),
            accept_stride, accept_is_batched,
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim), static_cast<int>(head_v_dim), smode,
            gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(z_gen.scalar_type()),
            gdn_dtype_to_code(a_gen.scalar_type()), gdn_dtype_to_code(b_gen.scalar_type()),
            tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            gdn_dtype_to_code(nw_c.scalar_type()), scale_dtype,
            static_cast<float>(norm_eps), static_cast<float>(pace_clip_alpha));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

static void mate_cuda_gdn_treewy_commit_impl(
    torch::Tensor qkv_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state,
    c10::optional<torch::Tensor> state_row_scale_opt,
    torch::Tensor accept_path_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode,
    double pace_clip_alpha,
    int64_t pos_base) {
    TORCH_CHECK(qkv_tree.is_cuda() && a_tree.is_cuda() && b_tree.is_cuda() &&
                A_log.is_cuda() && dt_bias.is_cuda() && state.is_cuda() &&
                accept_path_t.is_cuda(),
                "gdn_treewy_commit inputs must be CUDA tensors");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(state.dim() == 4 && state.is_contiguous() &&
                state.size(1) == num_v_heads && state.size(2) == head_k_dim &&
                state.size(3) == head_v_dim,
                "state must be contiguous [B, H_v, D_k, D_v]");

    const int64_t batch_sz = state.size(0);
    const int64_t m_tok = qkv_tree.size(1);
    if (batch_sz == 0 || m_tok == 0 || accept_path_t.numel() == 0) {
        return;
    }

    const int smode = gdn_resolve_state_mode(state, state_mode);
    void* sc_ptr = nullptr;
    int scale_dtype = 0;
    if (smode == GDN_STATE_H2_FP8) {
        TORCH_CHECK(state_row_scale_opt.has_value() && state_row_scale_opt.value().defined(),
                    "state_row_scale_opt is required when state_mode=2 (H2-FP8)");
        const auto& sc_t = state_row_scale_opt.value();
        TORCH_CHECK(sc_t.is_cuda() && sc_t.is_contiguous() &&
                    sc_t.numel() == batch_sz * num_v_heads * head_k_dim,
                    "state_row_scale must be contiguous CUDA [B, H_v, D_k]");
        scale_dtype = gdn_dtype_to_code(sc_t.scalar_type());
        sc_ptr = sc_t.data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(qkv_tree.device());
    auto qkv_c = qkv_tree.contiguous();
    auto a_c = a_tree.contiguous();
    auto b_c = b_tree.contiguous();
    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto accept_c = accept_path_t.to(torch::kInt32).contiguous();
    int accept_stride = 0;
    int accept_is_batched = 0;
    if (accept_c.dim() >= 2) {
        TORCH_CHECK(accept_c.size(0) == batch_sz, "batched accept_path must have shape [B, L]");
        accept_stride = static_cast<int>(accept_c.size(1));
        accept_is_batched = 1;
    } else {
        accept_stride = static_cast<int>(accept_c.numel());
        accept_is_batched = 0;
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int pos_base_i32 = static_cast<int>(pos_base);

    if (head_k_dim == 128 && head_v_dim == 128) {
        if (smode == GDN_STATE_H2_FP8) {
            gdn_treewy_commit_128_kernel<GDN_STATE_H2_FP8><<<grid, 512, 0, stream>>>(
                qkv_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(),
                state.data_ptr(), sc_ptr, accept_c.data_ptr<int32_t>(),
                static_cast<int>(m_tok), accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(a_c.scalar_type()),
                gdn_dtype_to_code(b_c.scalar_type()), gdn_dtype_to_code(alog_c.scalar_type()),
                gdn_dtype_to_code(dt_c.scalar_type()), scale_dtype,
                static_cast<float>(pace_clip_alpha), pos_base_i32);
        } else if (smode == GDN_STATE_BF16_SR) {
            gdn_treewy_commit_128_kernel<GDN_STATE_BF16_SR><<<grid, 512, 0, stream>>>(
                qkv_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(),
                state.data_ptr(), nullptr, accept_c.data_ptr<int32_t>(),
                static_cast<int>(m_tok), accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(a_c.scalar_type()),
                gdn_dtype_to_code(b_c.scalar_type()), gdn_dtype_to_code(alog_c.scalar_type()),
                gdn_dtype_to_code(dt_c.scalar_type()), 0,
                static_cast<float>(pace_clip_alpha), pos_base_i32);
        } else {
            gdn_treewy_commit_128_kernel<GDN_STATE_FP32><<<grid, 512, 0, stream>>>(
                qkv_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
                alog_c.data_ptr(), dt_c.data_ptr(),
                state.data_ptr(), nullptr, accept_c.data_ptr<int32_t>(),
                static_cast<int>(m_tok), accept_stride, accept_is_batched,
                static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
                gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(a_c.scalar_type()),
                gdn_dtype_to_code(b_c.scalar_type()), gdn_dtype_to_code(alog_c.scalar_type()),
                gdn_dtype_to_code(dt_c.scalar_type()), 0,
                static_cast<float>(pace_clip_alpha), pos_base_i32);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    TORCH_CHECK(head_k_dim <= 128 && head_v_dim <= 128,
                "gdn_treewy_commit supports head dims <= 128");
    gdn_treewy_commit_general_kernel<<<grid, 512, 0, stream>>>(
        qkv_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(),
        alog_c.data_ptr(), dt_c.data_ptr(),
        state.data_ptr(), sc_ptr, accept_c.data_ptr<int32_t>(),
        static_cast<int>(m_tok), accept_stride, accept_is_batched,
        static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim), static_cast<int>(head_v_dim), smode,
        gdn_dtype_to_code(qkv_c.scalar_type()), gdn_dtype_to_code(a_c.scalar_type()),
        gdn_dtype_to_code(b_c.scalar_type()), gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()), scale_dtype,
        static_cast<float>(pace_clip_alpha), pos_base_i32);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_gdn_treewy_commit(
    torch::Tensor qkv_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state,
    c10::optional<torch::Tensor> state_row_scale_opt,
    torch::Tensor accept_path_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode,
    double pace_clip_alpha) {
    mate_cuda_gdn_treewy_commit_impl(
        qkv_tree, a_tree, b_tree, A_log, dt_bias, state, state_row_scale_opt,
        accept_path_t, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        state_mode, pace_clip_alpha, 0);
}

static void mate_cuda_gdn_treewy_commit_batched_impl(
    torch::Tensor qkv_ptrs,
    torch::Tensor a_ptrs,
    torch::Tensor b_ptrs,
    torch::Tensor alog_ptrs,
    torch::Tensor dt_ptrs,
    torch::Tensor state_ptrs,
    c10::optional<torch::Tensor> scale_ptrs_opt,
    torch::Tensor accept_path_t,
    c10::optional<torch::Tensor> conv_ckpt_ptrs_opt,
    c10::optional<torch::Tensor> tape_raw_ptrs_opt,
    c10::optional<torch::Tensor> conv_idx_opt,
    int64_t m_tok,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t qkv_dim,
    int64_t conv_kernel_size,
    int64_t state_mode,
    int64_t qkv_dtype,
    int64_t a_dtype,
    int64_t b_dtype,
    int64_t alog_dtype,
    int64_t dt_dtype,
    int64_t scale_dtype,
    int64_t conv_dtype,
    double pace_clip_alpha,
    int64_t pos_base,
    c10::optional<torch::Tensor> n_keep_dev) {
    TORCH_CHECK(qkv_ptrs.is_cuda() && a_ptrs.is_cuda() && b_ptrs.is_cuda() &&
                alog_ptrs.is_cuda() && dt_ptrs.is_cuda() && state_ptrs.is_cuda() &&
                accept_path_t.is_cuda(),
                "gdn_treewy_commit_batched pointer arrays and accept_path_t must be CUDA tensors");
    TORCH_CHECK(qkv_ptrs.is_contiguous() && a_ptrs.is_contiguous() && b_ptrs.is_contiguous() &&
                alog_ptrs.is_contiguous() && dt_ptrs.is_contiguous() && state_ptrs.is_contiguous(),
                "gdn_treewy_commit_batched pointer arrays must be contiguous");
    TORCH_CHECK(qkv_ptrs.scalar_type() == torch::kInt64 &&
                a_ptrs.scalar_type() == torch::kInt64 &&
                b_ptrs.scalar_type() == torch::kInt64 &&
                alog_ptrs.scalar_type() == torch::kInt64 &&
                dt_ptrs.scalar_type() == torch::kInt64 &&
                state_ptrs.scalar_type() == torch::kInt64,
                "gdn_treewy_commit_batched pointer arrays must be int64");
    TORCH_CHECK(accept_path_t.is_contiguous() && accept_path_t.scalar_type() == torch::kInt32,
                "gdn_treewy_commit_batched accept_path_t must be contiguous int32");

    const int32_t* n_keep_dev_ptr = nullptr;
    if (n_keep_dev.has_value() && n_keep_dev.value().defined() && n_keep_dev.value().numel() > 0) {
        const auto& nkd = n_keep_dev.value();
        TORCH_CHECK(nkd.is_cuda() && nkd.is_contiguous() &&
                    nkd.scalar_type() == torch::kInt32 && nkd.numel() >= 1,
                    "gdn_treewy_commit_batched n_keep_dev must be contiguous CUDA int32[>= 1]");
        n_keep_dev_ptr = nkd.data_ptr<int32_t>();
    }

    const int64_t num_layers = qkv_ptrs.numel();
    TORCH_CHECK(a_ptrs.numel() == num_layers && b_ptrs.numel() == num_layers &&
                alog_ptrs.numel() == num_layers && dt_ptrs.numel() == num_layers &&
                state_ptrs.numel() == num_layers,
                "gdn_treewy_commit_batched pointer arrays must have equal length num_layers");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(state_mode == GDN_STATE_FP32 || state_mode == GDN_STATE_BF16_SR ||
                state_mode == GDN_STATE_H2_FP8,
                "gdn_treewy_commit_batched state_mode must be 0 (FP32), 1 (BF16_SR), or 2 (H2_FP8)");
    TORCH_CHECK(qkv_dtype >= 0 && qkv_dtype <= 2 &&
                a_dtype >= 0 && a_dtype <= 2 &&
                b_dtype >= 0 && b_dtype <= 2 &&
                alog_dtype >= 0 && alog_dtype <= 2 &&
                dt_dtype >= 0 && dt_dtype <= 2,
                "gdn_treewy_commit_batched dtype codes must be in {0=f32, 1=f16, 2=bf16}");

    const int64_t accept_stride = accept_path_t.numel();
    if (num_layers == 0 || m_tok <= 0 || accept_stride == 0) {
        return;
    }

    const int64_t* scale_ptrs_raw = nullptr;
    if (state_mode == GDN_STATE_H2_FP8) {
        TORCH_CHECK(scale_ptrs_opt.has_value() && scale_ptrs_opt.value().defined(),
                    "scale_ptrs_opt is required when state_mode=2 (H2-FP8)");
        const auto& sc_t = scale_ptrs_opt.value();
        TORCH_CHECK(sc_t.is_cuda() && sc_t.is_contiguous() &&
                    sc_t.scalar_type() == torch::kInt64 && sc_t.numel() == num_layers,
                    "scale_ptrs_opt must be contiguous CUDA int64[num_layers]");
        TORCH_CHECK(scale_dtype >= 0 && scale_dtype <= 2,
                    "scale_dtype must be in {0=f32, 1=f16, 2=bf16}");
        scale_ptrs_raw = sc_t.data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard device_guard(qkv_ptrs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const dim3 state_grid(
        static_cast<unsigned int>(num_v_heads),
        static_cast<unsigned int>(num_layers));
    const int pos_base_i32 = static_cast<int>(pos_base);
    if (state_mode == GDN_STATE_H2_FP8) {
        gdn_commit_batched_128_configure_carveout_once<GDN_STATE_H2_FP8>(stream);
        gdn_treewy_commit_batched_128_kernel<GDN_STATE_H2_FP8><<<state_grid, 512, 0, stream>>>(
            qkv_ptrs.data_ptr<int64_t>(),
            a_ptrs.data_ptr<int64_t>(),
            b_ptrs.data_ptr<int64_t>(),
            alog_ptrs.data_ptr<int64_t>(),
            dt_ptrs.data_ptr<int64_t>(),
            state_ptrs.data_ptr<int64_t>(),
            scale_ptrs_raw,
            accept_path_t.data_ptr<int32_t>(),
            n_keep_dev_ptr,
            static_cast<int>(num_layers),
            static_cast<int>(m_tok),
            static_cast<int>(accept_stride),
            static_cast<int>(num_k_heads),
            static_cast<int>(num_v_heads),
            static_cast<int>(qkv_dtype),
            static_cast<int>(a_dtype),
            static_cast<int>(b_dtype),
            static_cast<int>(alog_dtype),
            static_cast<int>(dt_dtype),
            static_cast<int>(scale_dtype),
            static_cast<float>(pace_clip_alpha),
            pos_base_i32);
    } else if (state_mode == GDN_STATE_BF16_SR) {
        gdn_commit_batched_128_configure_carveout_once<GDN_STATE_BF16_SR>(stream);
        gdn_treewy_commit_batched_128_kernel<GDN_STATE_BF16_SR><<<state_grid, 512, 0, stream>>>(
            qkv_ptrs.data_ptr<int64_t>(),
            a_ptrs.data_ptr<int64_t>(),
            b_ptrs.data_ptr<int64_t>(),
            alog_ptrs.data_ptr<int64_t>(),
            dt_ptrs.data_ptr<int64_t>(),
            state_ptrs.data_ptr<int64_t>(),
            nullptr,
            accept_path_t.data_ptr<int32_t>(),
            n_keep_dev_ptr,
            static_cast<int>(num_layers),
            static_cast<int>(m_tok),
            static_cast<int>(accept_stride),
            static_cast<int>(num_k_heads),
            static_cast<int>(num_v_heads),
            static_cast<int>(qkv_dtype),
            static_cast<int>(a_dtype),
            static_cast<int>(b_dtype),
            static_cast<int>(alog_dtype),
            static_cast<int>(dt_dtype),
            0,
            static_cast<float>(pace_clip_alpha),
            pos_base_i32);
    } else {
        gdn_commit_batched_128_configure_carveout_once<GDN_STATE_FP32>(stream);
        gdn_treewy_commit_batched_128_kernel<GDN_STATE_FP32><<<state_grid, 512, 0, stream>>>(
            qkv_ptrs.data_ptr<int64_t>(),
            a_ptrs.data_ptr<int64_t>(),
            b_ptrs.data_ptr<int64_t>(),
            alog_ptrs.data_ptr<int64_t>(),
            dt_ptrs.data_ptr<int64_t>(),
            state_ptrs.data_ptr<int64_t>(),
            nullptr,
            accept_path_t.data_ptr<int32_t>(),
            n_keep_dev_ptr,
            static_cast<int>(num_layers),
            static_cast<int>(m_tok),
            static_cast<int>(accept_stride),
            static_cast<int>(num_k_heads),
            static_cast<int>(num_v_heads),
            static_cast<int>(qkv_dtype),
            static_cast<int>(a_dtype),
            static_cast<int>(b_dtype),
            static_cast<int>(alog_dtype),
            static_cast<int>(dt_dtype),
            0,
            static_cast<float>(pace_clip_alpha),
            pos_base_i32);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (conv_ckpt_ptrs_opt.has_value() && conv_ckpt_ptrs_opt.value().defined() && conv_kernel_size > 0) {
        TORCH_CHECK(tape_raw_ptrs_opt.has_value() && tape_raw_ptrs_opt.value().defined(),
                    "tape_raw_ptrs_opt is required when conv_ckpt_ptrs_opt is provided");
        const auto& ckpt_ptrs = conv_ckpt_ptrs_opt.value();
        const auto& raw_ptrs = tape_raw_ptrs_opt.value();
        TORCH_CHECK(ckpt_ptrs.is_cuda() && ckpt_ptrs.is_contiguous() &&
                    ckpt_ptrs.scalar_type() == torch::kInt64 && ckpt_ptrs.numel() == num_layers,
                    "conv_ckpt_ptrs must be contiguous CUDA int64[num_layers]");
        TORCH_CHECK(raw_ptrs.is_cuda() && raw_ptrs.is_contiguous() &&
                    raw_ptrs.scalar_type() == torch::kInt64 && raw_ptrs.numel() == num_layers,
                    "tape_raw_ptrs must be contiguous CUDA int64[num_layers]");
        const int32_t* conv_idx_ptr = nullptr;
        if (conv_idx_opt.has_value() && conv_idx_opt.value().defined()) {
            const auto& c_idx = conv_idx_opt.value();
            TORCH_CHECK(c_idx.is_cuda() && c_idx.is_contiguous() &&
                        c_idx.scalar_type() == torch::kInt32 && c_idx.numel() >= conv_kernel_size,
                        "conv_idx must be contiguous CUDA int32[>= ksz]");
            conv_idx_ptr = c_idx.data_ptr<int32_t>();
        } else {
            TORCH_CHECK(n_keep_dev_ptr != nullptr,
                        "conv_idx_opt or n_keep_dev is required when conv_ckpt_ptrs_opt is provided");
        }
        TORCH_CHECK(conv_kernel_size >= 1 && conv_kernel_size <= 8,
                    "conv_kernel_size must be in [1, 8]");
        const int64_t eff_qkv_dim =
            (qkv_dim > 0) ? qkv_dim : ((num_k_heads * 2 + num_v_heads) * 128);
        TORCH_CHECK(eff_qkv_dim > 0, "qkv_dim must be positive");
        const dim3 conv_grid(
            static_cast<unsigned int>(num_layers),
            static_cast<unsigned int>((eff_qkv_dim + 255) / 256));
        if (conv_dtype == 0) {
            gdn_conv_commit_batched_kernel<float><<<conv_grid, 256, 0, stream>>>(
                ckpt_ptrs.data_ptr<int64_t>(),
                raw_ptrs.data_ptr<int64_t>(),
                conv_idx_ptr,
                accept_path_t.data_ptr<int32_t>(),
                n_keep_dev_ptr,
                static_cast<int>(accept_stride),
                static_cast<int>(num_layers),
                static_cast<int>(eff_qkv_dim),
                static_cast<int>(conv_kernel_size),
                static_cast<int>(m_tok));
        } else if (conv_dtype == 1) {
            gdn_conv_commit_batched_kernel<__half><<<conv_grid, 256, 0, stream>>>(
                ckpt_ptrs.data_ptr<int64_t>(),
                raw_ptrs.data_ptr<int64_t>(),
                conv_idx_ptr,
                accept_path_t.data_ptr<int32_t>(),
                n_keep_dev_ptr,
                static_cast<int>(accept_stride),
                static_cast<int>(num_layers),
                static_cast<int>(eff_qkv_dim),
                static_cast<int>(conv_kernel_size),
                static_cast<int>(m_tok));
        } else if (conv_dtype == 2) {
            gdn_conv_commit_batched_kernel<__nv_bfloat16><<<conv_grid, 256, 0, stream>>>(
                ckpt_ptrs.data_ptr<int64_t>(),
                raw_ptrs.data_ptr<int64_t>(),
                conv_idx_ptr,
                accept_path_t.data_ptr<int32_t>(),
                n_keep_dev_ptr,
                static_cast<int>(accept_stride),
                static_cast<int>(num_layers),
                static_cast<int>(eff_qkv_dim),
                static_cast<int>(conv_kernel_size),
                static_cast<int>(m_tok));
        } else {
            TORCH_CHECK(false, "conv_dtype must be in {0=f32, 1=f16, 2=bf16}");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void mate_cuda_gdn_treewy_commit_batched(
    torch::Tensor qkv_ptrs,
    torch::Tensor a_ptrs,
    torch::Tensor b_ptrs,
    torch::Tensor alog_ptrs,
    torch::Tensor dt_ptrs,
    torch::Tensor state_ptrs,
    c10::optional<torch::Tensor> scale_ptrs_opt,
    torch::Tensor accept_path_t,
    c10::optional<torch::Tensor> conv_ckpt_ptrs_opt,
    c10::optional<torch::Tensor> tape_raw_ptrs_opt,
    c10::optional<torch::Tensor> conv_idx_opt,
    int64_t m_tok,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t qkv_dim,
    int64_t conv_kernel_size,
    int64_t state_mode,
    int64_t qkv_dtype,
    int64_t a_dtype,
    int64_t b_dtype,
    int64_t alog_dtype,
    int64_t dt_dtype,
    int64_t scale_dtype,
    int64_t conv_dtype,
    double pace_clip_alpha,
    int64_t pos_base) {
    mate_cuda_gdn_treewy_commit_batched_impl(
        std::move(qkv_ptrs),
        std::move(a_ptrs),
        std::move(b_ptrs),
        std::move(alog_ptrs),
        std::move(dt_ptrs),
        std::move(state_ptrs),
        std::move(scale_ptrs_opt),
        std::move(accept_path_t),
        std::move(conv_ckpt_ptrs_opt),
        std::move(tape_raw_ptrs_opt),
        std::move(conv_idx_opt),
        m_tok,
        num_k_heads,
        num_v_heads,
        qkv_dim,
        conv_kernel_size,
        state_mode,
        qkv_dtype,
        a_dtype,
        b_dtype,
        alog_dtype,
        dt_dtype,
        scale_dtype,
        conv_dtype,
        pace_clip_alpha,
        pos_base,
        c10::nullopt);
}

void mate_cuda_conv1d_ring_commit(
    torch::Tensor x_spec,
    torch::Tensor ring_state,
    torch::Tensor ring_pos_t,
    torch::Tensor accept_len_t,
    c10::optional<torch::Tensor> accept_path_opt) {
    TORCH_CHECK(x_spec.is_cuda() && ring_state.is_cuda() &&
                ring_pos_t.is_cuda() && accept_len_t.is_cuda(),
                "conv1d_ring_commit inputs must be CUDA tensors");
    TORCH_CHECK(x_spec.dim() == 3, "x_spec must have shape [B, M, C]");
    TORCH_CHECK(ring_state.dim() == 3 && ring_state.is_contiguous(),
                "ring_state must be contiguous [B, C, R]");
    TORCH_CHECK(ring_pos_t.is_contiguous() &&
                (ring_pos_t.scalar_type() == torch::kInt64 ||
                 ring_pos_t.scalar_type() == torch::kInt32),
                "ring_pos_t must be contiguous int64 or int32 [B]");

    const int64_t batch_sz = x_spec.size(0);
    const int64_t m_tok = x_spec.size(1);
    const int64_t channels = x_spec.size(2);
    const int64_t ring_len = ring_state.size(2);
    TORCH_CHECK(ring_state.size(0) == batch_sz && ring_state.size(1) == channels && ring_len >= 1,
                "ring_state shape mismatch");
    TORCH_CHECK(ring_pos_t.numel() >= batch_sz && accept_len_t.numel() >= batch_sz,
                "ring_pos_t and accept_len_t must have at least B elements");
    if (batch_sz == 0 || m_tok == 0 || channels == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(x_spec.device());
    auto x_c = x_spec.contiguous();
    auto acc_c = accept_len_t.to(torch::kInt32).contiguous();
    torch::Tensor path_c;
    const int32_t* path_ptr = nullptr;
    int path_stride = 0;
    int path_is_batched = 0;
    if (accept_path_opt.has_value() && accept_path_opt.value().defined() &&
        accept_path_opt.value().numel() > 0) {
        path_c = accept_path_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(path_c.is_cuda(), "accept_path must be a CUDA tensor");
        if (path_c.dim() >= 2) {
            TORCH_CHECK(path_c.size(0) == batch_sz, "batched accept_path must have shape [B, L]");
            path_stride = static_cast<int>(path_c.size(1));
            path_is_batched = 1;
        } else {
            path_stride = static_cast<int>(path_c.numel());
            path_is_batched = 0;
        }
        path_ptr = path_c.data_ptr<int32_t>();
    }

    const int pos_is_i64 = (ring_pos_t.scalar_type() == torch::kInt64) ? 1 : 0;
    const int64_t total = batch_sz * channels;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    conv1d_ring_commit_kernel<<<blocks, threads, 0, stream>>>(
        x_c.data_ptr(),
        ring_state.data_ptr(),
        ring_pos_t.data_ptr(),
        acc_c.data_ptr<int32_t>(),
        path_ptr,
        static_cast<int>(batch_sz),
        static_cast<int>(m_tok),
        static_cast<int>(channels),
        static_cast<int>(ring_len),
        path_stride,
        path_is_batched,
        pos_is_i64,
        gdn_dtype_to_code(x_c.scalar_type()),
        gdn_dtype_to_code(ring_state.scalar_type()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int pos_blocks = static_cast<int>((batch_sz + 255) / 256);
    conv1d_ring_advance_pos_kernel<<<pos_blocks, 256, 0, stream>>>(
        ring_pos_t.data_ptr(),
        acc_c.data_ptr<int32_t>(),
        static_cast<int>(batch_sz),
        static_cast<int>(m_tok),
        pos_is_i64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_conv1d_ring_verify_rollback(
    torch::Tensor x_spec,
    torch::Tensor ring_state,
    torch::Tensor ring_pos_t,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> parent_idx_opt,
    c10::optional<torch::Tensor> accept_len_opt,
    c10::optional<torch::Tensor> accept_path_opt,
    int64_t dilation,
    bool apply_silu,
    c10::optional<torch::Tensor> tape_raw_opt,
    c10::optional<torch::Tensor> tape_len_opt,
    c10::optional<torch::Tensor> write_tape_qkv_opt,
    bool append_tape_raw) {
    TORCH_CHECK(x_spec.is_cuda() && ring_state.is_cuda() &&
                ring_pos_t.is_cuda() && weight.is_cuda(),
                "conv1d_ring_verify_rollback inputs must be CUDA tensors");
    TORCH_CHECK(x_spec.dim() == 3, "x_spec must have shape [B, M, C]");
    TORCH_CHECK(ring_state.dim() == 3 && ring_state.is_contiguous(),
                "ring_state must be contiguous [B, C, R]");
    TORCH_CHECK(ring_pos_t.is_contiguous() &&
                (ring_pos_t.scalar_type() == torch::kInt64 ||
                 ring_pos_t.scalar_type() == torch::kInt32),
                "ring_pos_t must be contiguous int64 or int32 [B]");
    TORCH_CHECK(dilation >= 1, "dilation must be >= 1");

    const int64_t batch_sz = x_spec.size(0);
    const int64_t m_tok = x_spec.size(1);
    const int64_t channels = x_spec.size(2);
    const int64_t ring_len = ring_state.size(2);
    const int64_t kernel_size = weight.size(weight.dim() - 1);
    TORCH_CHECK(kernel_size >= 1 && weight.numel() == channels * kernel_size,
                "weight must have C * K elements with last dim K >= 1");
    const int64_t min_ring = (kernel_size > 1) ? ((kernel_size - 1) * dilation) : 1;
    TORCH_CHECK(ring_state.size(0) == batch_sz && ring_state.size(1) == channels &&
                ring_len >= min_ring,
                "ring_state must have shape [B, C, R] with R >= max(1, (K - 1) * dilation)");
    TORCH_CHECK(ring_pos_t.numel() >= batch_sz, "ring_pos_t must have at least B elements");

    c10::cuda::CUDAGuard device_guard(x_spec.device());
    torch::Tensor x_c;
    int64_t x_stride_b = 0;
    int64_t x_stride_m = channels;
    if (x_spec.stride(2) == 1) {
        x_c = x_spec;
        x_stride_b = (batch_sz > 1) ? x_c.stride(0) : 0;
        x_stride_m = x_c.stride(1);
    } else {
        x_c = x_spec.contiguous();
        x_stride_b = m_tok * channels;
        x_stride_m = channels;
    }
    auto w_c = weight.is_contiguous() ? weight : weight.contiguous();
    auto y_out = torch::empty({batch_sz, m_tok, channels}, x_c.options());
    if (batch_sz == 0 || m_tok == 0 || channels == 0) {
        return y_out;
    }

    torch::Tensor b_c;
    const void* b_ptr = nullptr;
    int b_dtype = 0;
    if (bias.has_value() && bias.value().defined() && bias.value().numel() > 0) {
        b_c = bias.value().is_contiguous() ? bias.value() : bias.value().contiguous();
        TORCH_CHECK(b_c.is_cuda() && b_c.numel() == channels, "bias numel mismatch");
        b_ptr = b_c.data_ptr();
        b_dtype = gdn_dtype_to_code(b_c.scalar_type());
    }

    torch::Tensor parent_c;
    const int32_t* parent_ptr = nullptr;
    int has_parent = 0;
    if (parent_idx_opt.has_value() && parent_idx_opt.value().defined() &&
        parent_idx_opt.value().numel() > 0) {
        TORCH_CHECK(m_tok <= 64, "tree conv1d_ring_verify_rollback supports M <= 64");
        const auto& p_raw = parent_idx_opt.value();
        parent_c = (p_raw.scalar_type() == torch::kInt32 && p_raw.is_contiguous())
            ? p_raw
            : p_raw.to(torch::kInt32).contiguous();
        TORCH_CHECK(parent_c.is_cuda() && parent_c.numel() >= m_tok,
                    "parent_idx must be CUDA int32 with at least M elements");
        parent_ptr = parent_c.data_ptr<int32_t>();
        has_parent = 1;
    }

    torch::Tensor tape_c;
    torch::Tensor tape_len_c;
    void* tape_ptr = nullptr;
    const void* tape_len_ptr = nullptr;
    int tape_cap = 0;
    int tape_dtype = 0;
    int tape_len_is_i64 = 0;
    if (tape_raw_opt.has_value() && tape_raw_opt.value().defined() &&
        tape_len_opt.has_value() && tape_len_opt.value().defined() &&
        tape_raw_opt.value().numel() > 0) {
        if (append_tape_raw) {
            TORCH_CHECK(tape_raw_opt.value().is_contiguous(),
                        "corrx0 append_tape_raw requires contiguous tape_raw");
        }
        tape_c = tape_raw_opt.value().is_contiguous()
            ? tape_raw_opt.value()
            : tape_raw_opt.value().contiguous();
        tape_len_c = tape_len_opt.value().is_contiguous()
            ? tape_len_opt.value()
            : tape_len_opt.value().contiguous();
        TORCH_CHECK(tape_c.is_cuda() && tape_len_c.is_cuda(),
                    "corrx0 tape_raw and tape_len must be CUDA tensors");
        TORCH_CHECK(tape_c.dim() == 3 && tape_c.size(0) == batch_sz && tape_c.size(2) == channels,
                    "corrx0 tape_raw must have shape [B, W, C]");
        TORCH_CHECK(tape_len_c.numel() >= batch_sz &&
                    (tape_len_c.scalar_type() == torch::kInt32 ||
                     tape_len_c.scalar_type() == torch::kInt64),
                    "corrx0 tape_len must be int32/int64 with at least B elements");
        tape_ptr = tape_c.data_ptr();
        tape_len_ptr = tape_len_c.data_ptr();
        tape_cap = static_cast<int>(tape_c.size(1));
        tape_dtype = gdn_dtype_to_code(tape_c.scalar_type());
        tape_len_is_i64 = (tape_len_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }

    void* write_tape_qkv_ptr = nullptr;
    int write_tape_qkv_dtype = 0;
    if (append_tape_raw && tape_ptr != nullptr && tape_len_ptr != nullptr &&
        write_tape_qkv_opt.has_value() && write_tape_qkv_opt.value().defined() &&
        write_tape_qkv_opt.value().numel() > 0) {
        const auto& wtq = write_tape_qkv_opt.value();
        TORCH_CHECK(wtq.is_cuda() && wtq.is_contiguous() &&
                    wtq.dim() == 3 && wtq.size(0) == batch_sz &&
                    wtq.size(1) == tape_cap && wtq.size(2) == channels,
                    "write_tape_qkv_opt must be contiguous CUDA [B, W, C] matching tape_raw");
        write_tape_qkv_ptr = wtq.data_ptr();
        write_tape_qkv_dtype = gdn_dtype_to_code(wtq.scalar_type());
    }

    const int pos_is_i64 = (ring_pos_t.scalar_type() == torch::kInt64) ? 1 : 0;
    const int64_t total = batch_sz * m_tok * channels;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    conv1d_ring_verify_kernel<<<blocks, threads, 0, stream>>>(
        x_c.data_ptr(),
        ring_state.data_ptr(),
        ring_pos_t.data_ptr(),
        w_c.data_ptr(),
        b_ptr,
        parent_ptr,
        tape_ptr,
        tape_len_ptr,
        y_out.data_ptr(),
        write_tape_qkv_ptr,
        static_cast<int>(batch_sz),
        static_cast<int>(m_tok),
        static_cast<int>(channels),
        static_cast<int>(ring_len),
        static_cast<int>(kernel_size),
        static_cast<int>(dilation),
        tape_cap,
        has_parent,
        pos_is_i64,
        tape_len_is_i64,
        gdn_dtype_to_code(x_c.scalar_type()),
        gdn_dtype_to_code(ring_state.scalar_type()),
        gdn_dtype_to_code(w_c.scalar_type()),
        b_dtype,
        tape_dtype,
        write_tape_qkv_dtype,
        apply_silu ? 1 : 0,
        append_tape_raw ? 1 : 0,
        x_stride_b,
        x_stride_m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (accept_len_opt.has_value() && accept_len_opt.value().defined() &&
        accept_len_opt.value().numel() >= batch_sz) {
        mate_cuda_conv1d_ring_commit(
            x_c, ring_state, ring_pos_t, accept_len_opt.value(), accept_path_opt);
    }
    return y_out;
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

// Bole Value-Tiled Finite-Neumann GDN Tree Verification (arXiv:2608.01651).
// Supports flat-ragged packed forests up to N_tree <= 64 per request, value-domain
// tiling b_v = 32 (4x CTAs per head for D_v = 128), low static SMEM (< 20 KB/CTA),
// zero register spills, ReplaySSM deferred tape fold, and optional accept_path commit.

static constexpr int GDN_BOLE_MAX_NODES = 64;
static constexpr int GDN_BOLE_BV = 32;

// Stage 1: Factor Producer Kernel.
// Grid: (num_v_heads, num_trees), Block: 256 threads (8 warps).
// Static SMEM: ~19.0 KB < 20 KB. Computes per-tree topology, cumulative log decays,
// normalized Q/K (and optional FWHT V for H2-FP8), and matrices G and C in b_k=32 tiles.
__global__ void __launch_bounds__(256, 2)
gdn_bole_factor_producer_kernel(
    const void* __restrict__ qkv_forest,
    const void* __restrict__ a_forest,
    const void* __restrict__ b_forest,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ parent_idx_t,
    const int32_t* __restrict__ cu_req_nodes,
    float* __restrict__ G_buf,
    float* __restrict__ C_buf,
    float* __restrict__ log_g_buf,
    float* __restrict__ g_node_buf,
    float* __restrict__ beta_buf,
    int32_t* __restrict__ topo_buf,
    int32_t* __restrict__ max_depth_buf,
    float* __restrict__ q_norm_buf,
    float* __restrict__ k_norm_buf,
    float* __restrict__ v_fwht_buf,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int g_stride,
    int use_fwht,
    int qkv_dtype,
    int a_dtype,
    int b_dtype,
    int alog_dtype,
    int dt_dtype) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_start = cu_req_nodes[bs];
    const int n_end = cu_req_nodes[bs + 1];
    const int n_tok = n_end - n_start;
    if (n_tok <= 0 || n_tok > GDN_BOLE_MAX_NODES) {
        if (tid == 0 && hv == 0) {
            max_depth_buf[bs] = 0;
        }
        return;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;
    const bool is_k_owner = (hv % kv_repeat) == 0;

    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    __shared__ int sh_parent[GDN_BOLE_MAX_NODES];
    __shared__ int sh_topo[GDN_BOLE_MAX_NODES];
    __shared__ int sh_depth[GDN_BOLE_MAX_NODES];
    __shared__ uint64_t sh_anc_mask[GDN_BOLE_MAX_NODES];
    __shared__ uint64_t sh_sanc_mask[GDN_BOLE_MAX_NODES];
    __shared__ float sh_g[GDN_BOLE_MAX_NODES];
    __shared__ float sh_log_g[GDN_BOLE_MAX_NODES];
    __shared__ float sh_beta[GDN_BOLE_MAX_NODES];
    __shared__ float sh_q_sc[GDN_BOLE_MAX_NODES];
    __shared__ float sh_k_sc[GDN_BOLE_MAX_NODES];
    __shared__ float sh_q_tile[GDN_BOLE_MAX_NODES * 32];
    __shared__ float sh_k_tile[GDN_BOLE_MAX_NODES * 32];
    __shared__ int sh_max_depth;

    if (tid < n_tok) {
        sh_parent[tid] = parent_idx_t[n_start + tid];
    }
    __syncthreads();

    // 1. Build 64-node topological order, 64-bit ancestor masks, depths, and gates.
    if (tid == 0) {
        const float neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);

        uint64_t placed = 0ULL;
        int out_pos = 0;
        for (int pass = 0; pass < n_tok && out_pos < n_tok; ++pass) {
            for (int i = 0; i < n_tok; ++i) {
                const uint64_t bit_i = 1ULL << i;
                if ((placed & bit_i) != 0ULL) continue;
                const int p = sh_parent[i];
                if (p < 0 || p >= n_tok || ((placed & (1ULL << p)) != 0ULL)) {
                    sh_topo[out_pos++] = i;
                    placed |= bit_i;
                }
            }
        }
        for (int i = 0; i < n_tok && out_pos < n_tok; ++i) {
            const uint64_t bit_i = 1ULL << i;
            if ((placed & bit_i) == 0ULL) {
                sh_topo[out_pos++] = i;
                placed |= bit_i;
            }
        }
        for (int i = 0; i < n_tok; ++i) {
            const int64_t h_idx = static_cast<int64_t>(n_start + i) * num_v_heads + hv;
            const float a_val = gdn_load_typed(a_forest, h_idx, a_dtype);
            const float b_val = gdn_load_typed(b_forest, h_idx, b_dtype);
            sh_g[i] = neg_exp_alog * gdn_softplus(a_val + dt_val);
            sh_beta[i] = 1.0f / (1.0f + expf(-b_val));
        }
        int m_depth = 0;
        for (int t = 0; t < n_tok; ++t) {
            const int i = sh_topo[t];
            const int p = sh_parent[i];
            const bool has_p = (p >= 0 && p < n_tok);
            const uint64_t p_anc = has_p ? sh_anc_mask[p] : 0ULL;
            sh_sanc_mask[i] = p_anc;
            sh_anc_mask[i] = p_anc | (1ULL << i);
            sh_log_g[i] = (has_p ? sh_log_g[p] : 0.0f) + sh_g[i];
            const int d_i = has_p ? (sh_depth[p] + 1) : 0;
            sh_depth[i] = d_i;
            if (d_i > m_depth) {
                m_depth = d_i;
            }
        }
        sh_max_depth = m_depth;
        if (hv == 0) {
            max_depth_buf[bs] = m_depth;
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        log_g_buf[head_slot * g_stride + tid] = sh_log_g[tid];
        g_node_buf[head_slot * g_stride + tid] = sh_g[tid];
        beta_buf[head_slot * g_stride + tid] = sh_beta[tid];
        if (hv == 0) {
            topo_buf[static_cast<int64_t>(bs) * g_stride + tid] = sh_topo[tid];
        }
    }

    // 2. Compute L2 normalization scales for Q_i, K_i across 8 warps, and emit q_norm/k_norm/v_fwht.
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(head_k_dim));
    for (int i = warp_id; i < n_tok; i += 8) {
        const int64_t tok_idx = static_cast<int64_t>(n_start + i);
        const int64_t qkv_base = tok_idx * qkv_stride;
        const int64_t q_base = qkv_base + static_cast<int64_t>(hk) * head_k_dim;
        const int64_t k_base = qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim;

        float* w_q_tmp = sh_q_tile + warp_id * 128;
        float* w_k_tmp = sh_k_tile + warp_id * 128;
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int c = lane; c < head_k_dim; c += 32) {
            const float qv = gdn_load_typed(qkv_forest, q_base + c, qkv_dtype);
            const float kv = gdn_load_typed(qkv_forest, k_base + c, qkv_dtype);
            w_q_tmp[c] = qv;
            w_k_tmp[c] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, d);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
        }
        const float q_sc = rsqrtf(q_sq + 1e-6f) * inv_sqrt_dk;
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        if (lane == 0) {
            sh_q_sc[i] = q_sc;
            sh_k_sc[i] = k_sc;
        }
        if (is_k_owner) {
            for (int c = lane; c < head_k_dim; c += 32) {
                w_q_tmp[c] *= q_sc;
                w_k_tmp[c] *= k_sc;
            }
            __syncwarp();
            if (use_fwht != 0) {
                if (head_k_dim == 128) {
                    gdn_fwht_128_warp0(w_q_tmp, lane);
                    gdn_fwht_128_warp0(w_k_tmp, lane);
                } else if (head_k_dim == 64) {
                    gdn_fwht_64_warp0(w_q_tmp, lane);
                    gdn_fwht_64_warp0(w_k_tmp, lane);
                } else if (head_k_dim == 32) {
                    gdn_fwht_32_warp0(w_q_tmp, lane);
                    gdn_fwht_32_warp0(w_k_tmp, lane);
                }
                __syncwarp();
            }
            const int64_t qk_dst = (tok_idx * num_k_heads + hk) * head_k_dim;
            for (int c = lane; c < head_k_dim; c += 32) {
                q_norm_buf[qk_dst + c] = w_q_tmp[c];
                k_norm_buf[qk_dst + c] = w_k_tmp[c];
            }
        }
        if (use_fwht != 0 && v_fwht_buf != nullptr) {
            const int64_t v_base = qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim;
            for (int c = lane; c < head_v_dim; c += 32) {
                w_q_tmp[c] = gdn_load_typed(qkv_forest, v_base + c, qkv_dtype);
            }
            __syncwarp();
            if (head_v_dim == 128) {
                gdn_fwht_128_warp0(w_q_tmp, lane);
            } else if (head_v_dim == 64) {
                gdn_fwht_64_warp0(w_q_tmp, lane);
            } else if (head_v_dim == 32) {
                gdn_fwht_32_warp0(w_q_tmp, lane);
            }
            __syncwarp();
            const int64_t v_dst = (tok_idx * num_v_heads + hv) * head_v_dim;
            for (int c = lane; c < head_v_dim; c += 32) {
                v_fwht_buf[v_dst + c] = w_q_tmp[c];
            }
        }
    }
    __syncthreads();

    // 3. Build G[i, j] = beta_i * exp(L_i - L_j) * <k_i, k_j> * 1[j in A(i)]
    //    and   C[i, j] = exp(L_i - L_j) * <q_i, k_j> * 1[j in A(i) U {i}]
    //    via b_k = 32 tiled streaming into sh_q_tile/sh_k_tile (orthogonal FWHT preserves dots).
    float* G_head = G_buf + head_slot * static_cast<int64_t>(g_stride) * g_stride;
    float* C_head = C_buf + head_slot * static_cast<int64_t>(g_stride) * g_stride;
    const int total_pairs = n_tok * n_tok;

    for (int k0 = 0; k0 < head_k_dim; k0 += 32) {
        const int tile_elems = n_tok * 32;
        for (int idx = tid; idx < tile_elems; idx += 256) {
            const int i = idx >> 5;
            const int c = idx & 31;
            const int k_col = k0 + c;
            if (k_col < head_k_dim) {
                const int64_t qkv_base = static_cast<int64_t>(n_start + i) * qkv_stride;
                const float qv = gdn_load_typed(
                    qkv_forest, qkv_base + static_cast<int64_t>(hk) * head_k_dim + k_col, qkv_dtype);
                const float kv = gdn_load_typed(
                    qkv_forest, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + k_col, qkv_dtype);
                sh_q_tile[idx] = qv * sh_q_sc[i];
                sh_k_tile[idx] = kv * sh_k_sc[i];
            } else {
                sh_q_tile[idx] = 0.0f;
                sh_k_tile[idx] = 0.0f;
            }
        }
        __syncthreads();

        for (int pair = tid; pair < total_pairs; pair += 256) {
            const int i = pair / n_tok;
            const int j = pair - i * n_tok;
            const uint64_t j_bit = 1ULL << j;
            const bool is_anc = (sh_anc_mask[i] & j_bit) != 0ULL;
            const bool is_sanc = (sh_sanc_mask[i] & j_bit) != 0ULL;
            if (is_anc) {
                const float* qi = sh_q_tile + i * 32;
                const float* kj = sh_k_tile + j * 32;
                float qk_acc = 0.0f;
                float kk_acc = 0.0f;
                if (is_sanc) {
                    const float* ki = sh_k_tile + i * 32;
                    #pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        const float kjc = kj[c];
                        qk_acc = fmaf(qi[c], kjc, qk_acc);
                        kk_acc = fmaf(ki[c], kjc, kk_acc);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        qk_acc = fmaf(qi[c], kj[c], qk_acc);
                    }
                }
                const int out_idx = i * g_stride + j;
                if (k0 == 0) {
                    C_head[out_idx] = qk_acc;
                    G_head[out_idx] = is_sanc ? kk_acc : 0.0f;
                } else {
                    C_head[out_idx] += qk_acc;
                    if (is_sanc) {
                        G_head[out_idx] += kk_acc;
                    }
                }
            } else if (k0 == 0) {
                const int out_idx = i * g_stride + j;
                C_head[out_idx] = 0.0f;
                G_head[out_idx] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Apply decay and beta factors to G and C.
    for (int pair = tid; pair < total_pairs; pair += 256) {
        const int i = pair / n_tok;
        const int j = pair - i * n_tok;
        const uint64_t j_bit = 1ULL << j;
        if ((sh_anc_mask[i] & j_bit) != 0ULL) {
            const float diff = fminf(0.0f, sh_log_g[i] - sh_log_g[j]);
            const float decay_ji = expf(diff);
            const int out_idx = i * g_stride + j;
            C_head[out_idx] *= decay_ji;
            if ((sh_sanc_mask[i] & j_bit) != 0ULL) {
                G_head[out_idx] *= sh_beta[i] * decay_ji;
            }
        }
    }
}

// Stage 2: Value-Tiled Finite-Neumann + ReplaySSM Deferred Tape Kernel.
// Grid: (num_v_heads * n_v_tiles, num_trees), Block: 128 threads (4 row-groups x b_v=32 cols).
// Static SMEM: ~18.0 KB < 20 KB -> 4x CTAs per head for D_v = 128, high SM occupancy, 0 spills.
template <int STATE_MODE>
__global__ void __launch_bounds__(128, 4)
gdn_bole_value_tile_kernel(
    const void* __restrict__ qkv_forest,
    const float* __restrict__ q_norm_buf,
    const float* __restrict__ k_norm_buf,
    const float* __restrict__ v_fwht_buf,
    const float* __restrict__ G_buf,
    const float* __restrict__ C_buf,
    const float* __restrict__ log_g_buf,
    const float* __restrict__ beta_buf,
    const int32_t* __restrict__ topo_buf,
    const int32_t* __restrict__ max_depth_buf,
    const int32_t* __restrict__ cu_req_nodes,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    void* __restrict__ state_ckpt,
    const void* __restrict__ state_row_scale,
    float* __restrict__ state_tmp_f32,
    const void* __restrict__ tape_qkv,
    const void* __restrict__ tape_a,
    const void* __restrict__ tape_b,
    const int32_t* __restrict__ tape_len_t,
    const int32_t* __restrict__ accept_path_t,
    float* __restrict__ out_raw,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int n_v_tiles,
    int g_stride,
    int tape_cap,
    int accept_stride,
    int accept_is_batched,
    int neumann_max_depth,
    int use_fwht,
    int qkv_dtype,
    int tape_qkv_dtype,
    int tape_a_dtype,
    int tape_b_dtype,
    int alog_dtype,
    int dt_dtype,
    int scale_dtype) {
    static constexpr bool IS_H2_FP8 = (STATE_MODE == GDN_STATE_H2_FP8);
    const int hv = static_cast<int>(blockIdx.x) / n_v_tiles;
    const int v_tile = static_cast<int>(blockIdx.x) - hv * n_v_tiles;
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 5;   // 0..3
    const int col = tid & 31;  // 0..31
    const int v_col = v_tile * GDN_BOLE_BV + col;
    const bool col_valid = (v_col < head_v_dim);

    const int n_start = cu_req_nodes[bs];
    const int n_end = cu_req_nodes[bs + 1];
    const int n_tok = n_end - n_start;
    if (n_tok <= 0 || n_tok > GDN_BOLE_MAX_NODES) {
        return;
    }

    const int kv_repeat = num_v_heads / num_k_heads;
    const int hk = hv / kv_repeat;
    const int64_t key_dim = static_cast<int64_t>(num_k_heads) * head_k_dim;
    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t qkv_stride = key_dim * 2 + val_dim;
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const int64_t bs_tape_base = static_cast<int64_t>(bs) * tape_cap;

    __shared__ float sh_U[GDN_BOLE_MAX_NODES * GDN_BOLE_BV];
    __shared__ float sh_Z[GDN_BOLE_MAX_NODES * GDN_BOLE_BV];
    __shared__ float sh_vec[128];
    __shared__ float sh_buf[4 * GDN_BOLE_BV];
    __shared__ float sh_log_g[GDN_BOLE_MAX_NODES];
    __shared__ float sh_beta[GDN_BOLE_MAX_NODES];
    __shared__ int sh_topo[GDN_BOLE_MAX_NODES];
    __shared__ int sh_accept[GDN_BOLE_MAX_NODES];
    __shared__ float sh_reduce[4];
    __shared__ float sh_decay_t;
    __shared__ float sh_beta_t;
    __shared__ int sh_accept_len;
    __shared__ int sh_max_depth;

    if (tid < n_tok) {
        sh_log_g[tid] = log_g_buf[head_slot * g_stride + tid];
        sh_beta[tid] = beta_buf[head_slot * g_stride + tid];
        sh_topo[tid] = topo_buf[static_cast<int64_t>(bs) * g_stride + tid];
    }
    if (tid == 0) {
        sh_max_depth = max_depth_buf[bs];
        int alen = 0;
        if (accept_path_t != nullptr && accept_stride > 0) {
            const int64_t a_off =
                (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
            const int lim = (accept_stride < GDN_BOLE_MAX_NODES) ? accept_stride : GDN_BOLE_MAX_NODES;
            for (int k = 0; k < lim; ++k) {
                const int node = accept_path_t[a_off + k];
                if (node < 0 || node >= n_tok) break;
                sh_accept[alen++] = node;
            }
        }
        sh_accept_len = alen;
    }
    __syncthreads();

    // 1. Load recurrent state S_pre[row0..row0+31, v_col] ONCE into registers s_reg[32].
    const int row0 = rg * 32;
    float s_reg[32];
    const int64_t s_head_off = head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    if constexpr (STATE_MODE == GDN_STATE_H2_FP8) {
        const uint8_t* __restrict__ s_fp8 =
            reinterpret_cast<const uint8_t*>(state_ckpt) + s_head_off;
        const int64_t sc_base = head_slot * head_k_dim;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            if (row_idx < head_k_dim && col_valid) {
                const float rsc = gdn_load_typed(state_row_scale, sc_base + row_idx, scale_dtype);
                s_reg[r] = gdn_e4m3fn_to_f32(s_fp8[row_idx * head_v_dim + v_col]) * rsc;
            } else {
                s_reg[r] = 0.0f;
            }
        }
    } else if constexpr (STATE_MODE == GDN_STATE_BF16_SR) {
        const __nv_bfloat16* __restrict__ s_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(state_ckpt) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            s_reg[r] = (row_idx < head_k_dim && col_valid)
                ? __bfloat162float(s_bf16[row_idx * head_v_dim + v_col])
                : 0.0f;
        }
    } else {
        const float* __restrict__ s_f32 =
            reinterpret_cast<const float*>(state_ckpt) + s_head_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int row_idx = row0 + r;
            s_reg[r] = (row_idx < head_k_dim && col_valid)
                ? s_f32[row_idx * head_v_dim + v_col]
                : 0.0f;
        }
    }

    // 2. Fold pending ReplaySSM deferred tape directly inside this value-tile owner.
    int w_valid = (tape_len_t != nullptr && tape_cap > 0) ? tape_len_t[bs] : 0;
    if (w_valid < 0) w_valid = 0;
    if (w_valid > tape_cap) w_valid = tape_cap;

    if (w_valid > 0) {
        const float neg_exp_alog = -expf(gdn_load_typed(A_log, hv, alog_dtype));
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        for (int t = 0; t < w_valid; ++t) {
            const int64_t tok_idx = bs_tape_base + t;
            const int64_t qkv_base = tok_idx * qkv_stride;
            float k_sq = 0.0f;
            if (tid < head_k_dim) {
                const float kv = gdn_load_typed(
                    tape_qkv, qkv_base + key_dim + static_cast<int64_t>(hk) * head_k_dim + tid,
                    tape_qkv_dtype);
                sh_vec[tid] = kv;
                k_sq = kv * kv;
            } else {
                sh_vec[tid] = 0.0f;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, d);
            }
            if (col == 0) {
                sh_reduce[rg] = k_sq;
            }
            if constexpr (IS_H2_FP8) {
                if (use_fwht != 0 && tid < head_v_dim) {
                    sh_Z[tid] = gdn_load_typed(
                        tape_qkv,
                        qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid,
                        tape_qkv_dtype);
                }
            }
            __syncthreads();
            if (tid == 0) {
                const float tot_k = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
                sh_reduce[0] = rsqrtf(tot_k + 1e-6f);
                const int64_t h_idx = tok_idx * num_v_heads + hv;
                const float a_val = gdn_load_typed(tape_a, h_idx, tape_a_dtype);
                const float b_val = gdn_load_typed(tape_b, h_idx, tape_b_dtype);
                sh_decay_t = expf(neg_exp_alog * gdn_softplus(a_val + dt_val));
                sh_beta_t = 1.0f / (1.0f + expf(-b_val));
            }
            __syncthreads();
            if (tid < head_k_dim) {
                sh_vec[tid] *= sh_reduce[0];
            }
            __syncthreads();
            if constexpr (IS_H2_FP8) {
                if (use_fwht != 0 && tid < 32) {
                    if (head_k_dim == 128) {
                        gdn_fwht_128_warp0(sh_vec, col);
                        gdn_fwht_128_warp0(sh_Z, col);
                    } else if (head_k_dim == 64) {
                        gdn_fwht_64_warp0(sh_vec, col);
                        gdn_fwht_64_warp0(sh_Z, col);
                    } else if (head_k_dim == 32) {
                        gdn_fwht_32_warp0(sh_vec, col);
                        gdn_fwht_32_warp0(sh_Z, col);
                    }
                }
                __syncthreads();
            }
            const float decay = sh_decay_t;
            const float beta = sh_beta_t;
            float partial_kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                if (row0 + r < head_k_dim) {
                    partial_kv = fmaf(sv, sh_vec[row0 + r], partial_kv);
                }
            }
            sh_buf[rg * GDN_BOLE_BV + col] = partial_kv;
            __syncthreads();
            if (rg == 0) {
                const float kv_mem =
                    sh_buf[col] + sh_buf[32 + col] + sh_buf[64 + col] + sh_buf[96 + col];
                float vt = 0.0f;
                if (col_valid) {
                    if constexpr (IS_H2_FP8) {
                        vt = (use_fwht != 0)
                            ? sh_Z[v_col]
                            : gdn_load_typed(
                                  tape_qkv,
                                  qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + v_col,
                                  tape_qkv_dtype);
                    } else {
                        vt = gdn_load_typed(
                            tape_qkv,
                            qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + v_col,
                            tape_qkv_dtype);
                    }
                }
                sh_buf[col] = (vt - kv_mem) * beta;
            }
            __syncthreads();
            const float delta_j = sh_buf[col];
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (row0 + r < head_k_dim) {
                    s_reg[r] = fmaf(sh_vec[row0 + r], delta_j, s_reg[r]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Compute B_0^{(r)} = D_P (Q S_pre^{(r)}) into out_raw and
    //    R^{(r)} = D_beta (V^{(r)} - D_P (K S_pre^{(r)})) into sh_U and sh_Z.
    for (int i = 0; i < n_tok; ++i) {
        const int64_t tok_idx = static_cast<int64_t>(n_start + i);
        const int64_t qk_src = (tok_idx * num_k_heads + hk) * head_k_dim;
        const float p_i = expf(sh_log_g[i]);

        // 3a. Q_i S_pre^{(r)}
        sh_vec[tid] = (tid < head_k_dim) ? q_norm_buf[qk_src + tid] : 0.0f;
        __syncthreads();
        float acc_q = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            acc_q = fmaf(s_reg[r], sh_vec[row0 + r], acc_q);
        }
        sh_buf[rg * GDN_BOLE_BV + col] = acc_q;
        __syncthreads();
        if (rg == 0 && col_valid) {
            const float sq =
                sh_buf[col] + sh_buf[32 + col] + sh_buf[64 + col] + sh_buf[96 + col];
            out_raw[tok_idx * val_dim + static_cast<int64_t>(hv) * head_v_dim + v_col] = p_i * sq;
        }
        __syncthreads();

        // 3b. K_i S_pre^{(r)} -> R_i^{(r)}
        sh_vec[tid] = (tid < head_k_dim) ? k_norm_buf[qk_src + tid] : 0.0f;
        __syncthreads();
        float acc_k = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            acc_k = fmaf(s_reg[r], sh_vec[row0 + r], acc_k);
        }
        sh_buf[rg * GDN_BOLE_BV + col] = acc_k;
        __syncthreads();
        if (rg == 0) {
            float r_val = 0.0f;
            if (col_valid) {
                const float sk =
                    sh_buf[col] + sh_buf[32 + col] + sh_buf[64 + col] + sh_buf[96 + col];
                float vv;
                if constexpr (IS_H2_FP8) {
                    vv = (use_fwht != 0 && v_fwht_buf != nullptr)
                        ? v_fwht_buf[(tok_idx * num_v_heads + hv) * head_v_dim + v_col]
                        : gdn_load_typed(
                              qkv_forest,
                              tok_idx * qkv_stride + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + v_col,
                              qkv_dtype);
                } else {
                    vv = gdn_load_typed(
                        qkv_forest,
                        tok_idx * qkv_stride + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + v_col,
                        qkv_dtype);
                }
                r_val = sh_beta[i] * (vv - p_i * sk);
            }
            sh_U[i * GDN_BOLE_BV + col] = r_val;
            sh_Z[i * GDN_BOLE_BV + col] = r_val;
        }
        __syncthreads();
    }

    // 4. Solve (I + G) U^{(r)} = R^{(r)}.
    //    Shallow trees (d <= neumann_max_depth): exact finite-Neumann series G^{d+1} = 0.
    //    Deep chains (d > neumann_max_depth): topological forward substitution O(N^2 b_v).
    const float* G_head = G_buf + head_slot * static_cast<int64_t>(g_stride) * g_stride;
    if (sh_max_depth <= neumann_max_depth) {
        for (int m = 0; m < sh_max_depth; ++m) {
            float z_next[16];
            #pragma unroll
            for (int k_it = 0; k_it < 16; ++k_it) {
                const int i = rg + k_it * 4;
                if (i < n_tok) {
                    const float* g_row = G_head + i * g_stride;
                    float acc = 0.0f;
                    for (int j = 0; j < n_tok; ++j) {
                        acc = fmaf(-g_row[j], sh_Z[j * GDN_BOLE_BV + col], acc);
                    }
                    z_next[k_it] = acc;
                } else {
                    z_next[k_it] = 0.0f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int k_it = 0; k_it < 16; ++k_it) {
                const int i = rg + k_it * 4;
                if (i < n_tok) {
                    sh_Z[i * GDN_BOLE_BV + col] = z_next[k_it];
                    sh_U[i * GDN_BOLE_BV + col] += z_next[k_it];
                }
            }
            __syncthreads();
        }
    } else {
        if (rg == 0) {
            for (int t = 0; t < n_tok; ++t) {
                const int i = sh_topo[t];
                const float* g_row = G_head + i * g_stride;
                float acc = sh_U[i * GDN_BOLE_BV + col];
                for (int p = 0; p < t; ++p) {
                    const int j = sh_topo[p];
                    acc = fmaf(-g_row[j], sh_U[j * GDN_BOLE_BV + col], acc);
                }
                sh_U[i * GDN_BOLE_BV + col] = acc;
            }
        }
        __syncthreads();
    }

    // 5. Recover exact raw outputs O^{(r)} = B_0^{(r)} + C U^{(r)}.
    const float* C_head = C_buf + head_slot * static_cast<int64_t>(g_stride) * g_stride;
    if (col_valid) {
        for (int i = rg; i < n_tok; i += 4) {
            const int64_t out_off =
                static_cast<int64_t>(n_start + i) * val_dim +
                static_cast<int64_t>(hv) * head_v_dim + v_col;
            const float* c_row = C_head + i * g_stride;
            float acc = out_raw[out_off];
            for (int j = 0; j < n_tok; ++j) {
                acc = fmaf(c_row[j], sh_U[j * GDN_BOLE_BV + col], acc);
            }
            out_raw[out_off] = acc;
        }
    }

    // 6. Optional value-tile in-place accept_path commit:
    //    S_new^{(r)} = P_a S_pre^{(r)} + sum_{j in accept_path} exp(L_a - L_j) k_j u_j^{(r)}.
    if (sh_accept_len > 0) {
        __syncthreads();
        const int alen = sh_accept_len;
        const int last_node = sh_accept[alen - 1];
        const float p_last = expf(sh_log_g[last_node]);
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= p_last;
        }
        for (int p_idx = 0; p_idx < alen; ++p_idx) {
            const int j = sh_accept[p_idx];
            const int64_t qk_src = (static_cast<int64_t>(n_start + j) * num_k_heads + hk) * head_k_dim;
            sh_vec[tid] = (tid < head_k_dim) ? k_norm_buf[qk_src + tid] : 0.0f;
            __syncthreads();
            const float coeff = expf(fminf(0.0f, sh_log_g[last_node] - sh_log_g[j]));
            const float dj = sh_U[j * GDN_BOLE_BV + col] * coeff;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (row0 + r < head_k_dim) {
                    s_reg[r] = fmaf(sh_vec[row0 + r], dj, s_reg[r]);
                }
            }
            __syncthreads();
        }
        if (col_valid) {
            if constexpr (STATE_MODE == GDN_STATE_H2_FP8) {
                if (state_tmp_f32 != nullptr) {
                    float* __restrict__ s_dst = state_tmp_f32 + s_head_off;
                    #pragma unroll
                    for (int r = 0; r < 32; ++r) {
                        const int row_idx = row0 + r;
                        if (row_idx < head_k_dim) {
                            s_dst[row_idx * head_v_dim + v_col] = s_reg[r];
                        }
                    }
                }
            } else if constexpr (STATE_MODE == GDN_STATE_BF16_SR) {
                __nv_bfloat16* __restrict__ s_bf16 =
                    reinterpret_cast<__nv_bfloat16*>(state_ckpt) + s_head_off;
                const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_ckpt);
                const uint32_t sr_seed =
                    (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
                    (static_cast<uint32_t>(bs) * 0x85ebca6bu) ^
                    (static_cast<uint32_t>(hv) << 14);
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    const int row_idx = row0 + r;
                    if (row_idx < head_k_dim) {
                        s_bf16[row_idx * head_v_dim + v_col] = gdn_bf16_sr_store(
                            s_reg[r],
                            sr_seed ^ (static_cast<uint32_t>(row_idx) << 7) ^ static_cast<uint32_t>(v_col));
                    }
                }
            } else {
                float* __restrict__ s_f32 =
                    reinterpret_cast<float*>(state_ckpt) + s_head_off;
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    const int row_idx = row0 + r;
                    if (row_idx < head_k_dim) {
                        s_f32[row_idx * head_v_dim + v_col] = s_reg[r];
                    }
                }
            }
        }
    }
    gdn_pdl_trigger();
}

// Stage 3: Epilogue H2 Un-Conjugation + Fused RMSNormGated Kernel.
// Grid: (num_v_heads, total_nodes), Block: 128 threads. Static SMEM: < 1 KB.
__global__ void __launch_bounds__(128, 4)
gdn_bole_epilogue_norm_kernel(
    const float* __restrict__ out_raw,
    const void* __restrict__ z_forest,
    const void* __restrict__ norm_w,
    void* __restrict__ out_ptr,
    int num_v_heads,
    int head_v_dim,
    int use_fwht,
    int z_dtype,
    int nw_dtype,
    int out_dtype,
    float norm_eps) {
    const int hv = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t val_dim = static_cast<int64_t>(num_v_heads) * head_v_dim;
    const int64_t base = static_cast<int64_t>(tok) * val_dim + static_cast<int64_t>(hv) * head_v_dim;

    __shared__ float sh_out[128];
    __shared__ float sh_red[4];

    sh_out[tid] = (tid < head_v_dim) ? out_raw[base + tid] : 0.0f;
    __syncthreads();

    if (use_fwht != 0 && tid < 32) {
        if (head_v_dim == 128) {
            gdn_fwht_128_warp0(sh_out, lane);
        } else if (head_v_dim == 64) {
            gdn_fwht_64_warp0(sh_out, lane);
        } else if (head_v_dim == 32) {
            gdn_fwht_32_warp0(sh_out, lane);
        }
    }
    __syncthreads();

    const float ov = (tid < head_v_dim) ? sh_out[tid] : 0.0f;
    float sq = ov * ov;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) {
        sh_red[warp_id] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        const float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
        sh_red[0] = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
    }
    __syncthreads();

    if (tid < head_v_dim) {
        const float inv_rms = sh_red[0];
        const float nw = gdn_load_typed(norm_w, tid, nw_dtype);
        const float zv = gdn_load_typed(z_forest, base + tid, z_dtype);
        const float normed = ov * inv_rms * nw * gdn_silu(zv);
        gdn_store_typed(out_ptr, base + tid, normed, out_dtype);
    }
}

// Optional Stage 4 (H2-FP8 only when accept_path commit is active): per-row PACE E4M3FN quantizer.
// Grid: (num_v_heads, num_trees), Block: 128 threads. Static SMEM: 32 bytes.
__global__ void __launch_bounds__(128, 4)
gdn_bole_h2fp8_commit_quant_kernel(
    const float* __restrict__ state_tmp_f32,
    const float* __restrict__ g_node_buf,
    const int32_t* __restrict__ cu_req_nodes,
    const int32_t* __restrict__ accept_path_t,
    uint8_t* __restrict__ state_fp8,
    void* __restrict__ state_row_scale,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int g_stride,
    int accept_stride,
    int accept_is_batched,
    int scale_dtype,
    float pace_clip_alpha) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_tok = cu_req_nodes[bs + 1] - cu_req_nodes[bs];
    if (n_tok <= 0) {
        return;
    }

    int last_node = -1;
    const int64_t a_off =
        (accept_is_batched != 0) ? (static_cast<int64_t>(bs) * accept_stride) : 0;
    const int lim = (accept_stride < GDN_BOLE_MAX_NODES) ? accept_stride : GDN_BOLE_MAX_NODES;
    for (int k = 0; k < lim; ++k) {
        const int node = accept_path_t[a_off + k];
        if (node < 0 || node >= n_tok) break;
        last_node = node;
    }
    if (last_node < 0) {
        return;
    }

    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;
    const float last_decay = expf(g_node_buf[head_slot * g_stride + last_node]);
    const float* __restrict__ s_src =
        state_tmp_f32 + head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    uint8_t* __restrict__ s_dst =
        state_fp8 + head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    const int64_t sc_base = head_slot * head_k_dim;
    const float inv_dv = 1.0f / static_cast<float>(head_v_dim);

    __shared__ float sh_sq[4];
    __shared__ float sh_am[4];

    for (int row = 0; row < head_k_dim; ++row) {
        float val = (tid < head_v_dim) ? s_src[row * head_v_dim + tid] : 0.0f;
        if (tid < head_v_dim && pace_clip_alpha > 0.0f) {
            val = fmaxf(-pace_clip_alpha, fminf(pace_clip_alpha, val));
        }
        float sq = (tid < head_v_dim) ? (val * val) : 0.0f;
        float am = (tid < head_v_dim) ? fabsf(val) : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
        }
        if (lane == 0) {
            sh_sq[warp_id] = sq;
            sh_am[warp_id] = am;
        }
        __syncthreads();
        const float tot_sq = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3];
        float row_amax = fmaxf(fmaxf(sh_am[0], sh_am[1]), fmaxf(sh_am[2], sh_am[3]));
        if (pace_clip_alpha <= 0.0f) {
            const float row_rms = sqrtf(tot_sq * inv_dv);
            const float clip_lim = fmaxf(row_rms * (5.0f + 3.0f * last_decay), 1e-6f);
            if (row_amax > clip_lim) {
                val = fmaxf(-clip_lim, fminf(clip_lim, val));
                row_amax = clip_lim;
            }
        }
        const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (tid < head_v_dim) {
            s_dst[row * head_v_dim + tid] = gdn_f32_to_e4m3fn(val * inv_scale);
        }
        if (tid == 0) {
            gdn_store_typed(state_row_scale, sc_base + row, row_scale, scale_dtype);
        }
        __syncthreads();
    }
}

torch::Tensor mate_cuda_gdn_bole_tree_verify(
    torch::Tensor qkv_forest,
    torch::Tensor z_forest,
    torch::Tensor a_forest,
    torch::Tensor b_forest,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_ckpt,
    c10::optional<torch::Tensor> state_row_scale_opt,
    c10::optional<torch::Tensor> tape_qkv_opt,
    c10::optional<torch::Tensor> tape_a_opt,
    c10::optional<torch::Tensor> tape_b_opt,
    c10::optional<torch::Tensor> tape_len_t_opt,
    torch::Tensor parent_idx_t,
    c10::optional<torch::Tensor> cu_req_nodes_opt,
    c10::optional<torch::Tensor> accept_path_opt,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t state_mode,
    double norm_eps,
    double pace_clip_alpha,
    int64_t neumann_max_depth) {
    TORCH_CHECK(qkv_forest.is_cuda() && z_forest.is_cuda() && a_forest.is_cuda() &&
                b_forest.is_cuda() && A_log.is_cuda() && dt_bias.is_cuda() &&
                norm_w.is_cuda() && state_ckpt.is_cuda() && parent_idx_t.is_cuda(),
                "gdn_bole_tree_verify inputs must be CUDA tensors");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads == 0),
                "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(head_k_dim > 0 && head_v_dim > 0 && head_k_dim <= 128 && head_v_dim <= 128,
                "gdn_bole_tree_verify supports head dims in [1, 128]");
    TORCH_CHECK(state_ckpt.dim() == 4 && state_ckpt.is_contiguous() &&
                state_ckpt.size(1) == num_v_heads && state_ckpt.size(2) == head_k_dim &&
                state_ckpt.size(3) == head_v_dim,
                "state_ckpt must be contiguous [B, H_v, D_k, D_v]");

    const int64_t batch_sz = state_ckpt.size(0);
    const int64_t val_dim = num_v_heads * head_v_dim;
    const bool is_3d = (qkv_forest.dim() == 3);
    TORCH_CHECK(is_3d || qkv_forest.dim() == 2,
                "qkv_forest must be 2D [N_total, QKV] or 3D [B, N_tree, QKV]");

    c10::cuda::CUDAGuard device_guard(qkv_forest.device());

    int64_t total_nodes = 0;
    int64_t m_tok_3d = 0;
    torch::Tensor qkv_2d, z_2d, a_2d, b_2d, cu_nodes_c, parent_c;

    if (is_3d) {
        TORCH_CHECK(qkv_forest.size(0) == batch_sz, "3D qkv_forest batch mismatch");
        m_tok_3d = qkv_forest.size(1);
        TORCH_CHECK(m_tok_3d >= 0 && m_tok_3d <= GDN_BOLE_MAX_NODES,
                    "gdn_bole_tree_verify supports 0 <= N_tree <= 64");
        total_nodes = batch_sz * m_tok_3d;
        qkv_2d = qkv_forest.contiguous().view({total_nodes, qkv_forest.size(2)});
        z_2d = z_forest.contiguous().view({total_nodes, z_forest.size(2)});
        a_2d = a_forest.contiguous().view({total_nodes, a_forest.size(2)});
        b_2d = b_forest.contiguous().view({total_nodes, b_forest.size(2)});
        if (cu_req_nodes_opt.has_value() && cu_req_nodes_opt.value().defined() &&
            cu_req_nodes_opt.value().numel() > 0) {
            cu_nodes_c = cu_req_nodes_opt.value().to(torch::kInt32).contiguous();
        } else {
            cu_nodes_c = torch::arange(
                0, (batch_sz + 1) * m_tok_3d, m_tok_3d,
                torch::TensorOptions().dtype(torch::kInt32).device(qkv_forest.device()));
        }
        auto p_i32 = parent_idx_t.to(torch::kInt32).contiguous();
        if (p_i32.dim() == 1 && p_i32.numel() == m_tok_3d && batch_sz > 1) {
            parent_c = p_i32.unsqueeze(0).expand({batch_sz, m_tok_3d}).contiguous().view({total_nodes});
        } else {
            TORCH_CHECK(p_i32.numel() >= total_nodes,
                        "parent_idx_t must have N_tree or B*N_tree elements");
            parent_c = p_i32.view({total_nodes});
        }
    } else {
        total_nodes = qkv_forest.size(0);
        qkv_2d = qkv_forest.contiguous();
        z_2d = z_forest.contiguous();
        a_2d = a_forest.contiguous();
        b_2d = b_forest.contiguous();
        TORCH_CHECK(cu_req_nodes_opt.has_value() && cu_req_nodes_opt.value().defined(),
                    "cu_req_nodes_opt is required for 2D flat-ragged packed forest");
        cu_nodes_c = cu_req_nodes_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(cu_nodes_c.is_cuda() && cu_nodes_c.numel() == batch_sz + 1,
                    "cu_req_nodes must be CUDA int32 [B + 1]");
        parent_c = parent_idx_t.to(torch::kInt32).contiguous().view({-1});
        TORCH_CHECK(parent_c.numel() >= total_nodes,
                    "parent_idx_t must have at least N_total elements");
    }

    auto out_2d = torch::empty({total_nodes, val_dim}, qkv_forest.options());
    if (batch_sz == 0 || total_nodes == 0) {
        return is_3d ? out_2d.view({batch_sz, m_tok_3d, val_dim}) : out_2d;
    }

    const int smode = gdn_resolve_state_mode(state_ckpt, state_mode);
    void* sc_ptr = nullptr;
    int scale_dtype = 0;
    if (smode == GDN_STATE_H2_FP8) {
        TORCH_CHECK(state_row_scale_opt.has_value() && state_row_scale_opt.value().defined(),
                    "state_row_scale_opt is required when state_mode=2 (H2-FP8)");
        const auto& sc_t = state_row_scale_opt.value();
        TORCH_CHECK(sc_t.is_cuda() && sc_t.is_contiguous() &&
                    sc_t.numel() == batch_sz * num_v_heads * head_k_dim,
                    "state_row_scale must be contiguous CUDA [B, H_v, D_k]");
        scale_dtype = gdn_dtype_to_code(sc_t.scalar_type());
        sc_ptr = sc_t.data_ptr();
    }

    const int use_fwht =
        (smode == GDN_STATE_H2_FP8 && head_k_dim == head_v_dim &&
         (head_k_dim == 32 || head_k_dim == 64 || head_k_dim == 128)) ? 1 : 0;

    auto alog_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    auto nw_c = norm_w.contiguous();

    int64_t tape_cap = 0;
    torch::Tensor tqkv_c, ta_c, tb_c, tlen_c;
    const void* tqkv_ptr = nullptr;
    const void* ta_ptr = nullptr;
    const void* tb_ptr = nullptr;
    const int32_t* tlen_ptr = nullptr;
    int tqkv_dt = 0;
    int ta_dt = 0;
    int tb_dt = 0;
    if (tape_qkv_opt.has_value() && tape_qkv_opt.value().defined() &&
        tape_qkv_opt.value().dim() == 3 && tape_qkv_opt.value().size(1) > 0 &&
        tape_len_t_opt.has_value() && tape_len_t_opt.value().defined() &&
        tape_len_t_opt.value().numel() >= batch_sz) {
        tape_cap = tape_qkv_opt.value().size(1);
        tqkv_c = tape_qkv_opt.value().contiguous();
        ta_c = tape_a_opt.value().contiguous();
        tb_c = tape_b_opt.value().contiguous();
        tlen_c = tape_len_t_opt.value().to(torch::kInt32).contiguous();
        tqkv_ptr = tqkv_c.data_ptr();
        ta_ptr = ta_c.data_ptr();
        tb_ptr = tb_c.data_ptr();
        tlen_ptr = tlen_c.data_ptr<int32_t>();
        tqkv_dt = gdn_dtype_to_code(tqkv_c.scalar_type());
        ta_dt = gdn_dtype_to_code(ta_c.scalar_type());
        tb_dt = gdn_dtype_to_code(tb_c.scalar_type());
    }

    torch::Tensor accept_c;
    const int32_t* accept_ptr = nullptr;
    int accept_stride = 0;
    int accept_is_batched = 0;
    if (accept_path_opt.has_value() && accept_path_opt.value().defined() &&
        accept_path_opt.value().numel() > 0) {
        accept_c = accept_path_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(accept_c.is_cuda(), "accept_path must be a CUDA tensor");
        if (accept_c.dim() >= 2) {
            TORCH_CHECK(accept_c.size(0) == batch_sz, "batched accept_path must have shape [B, L]");
            accept_stride = static_cast<int>(accept_c.size(1));
            accept_is_batched = 1;
        } else {
            accept_stride = static_cast<int>(accept_c.numel());
            accept_is_batched = 0;
        }
        accept_ptr = accept_c.data_ptr<int32_t>();
    }

    const int g_stride = GDN_BOLE_MAX_NODES;
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(qkv_forest.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(qkv_forest.device());

    auto G_buf = torch::empty({batch_sz, num_v_heads, g_stride, g_stride}, f32_opts);
    auto C_buf = torch::empty({batch_sz, num_v_heads, g_stride, g_stride}, f32_opts);
    auto log_g_buf = torch::empty({batch_sz, num_v_heads, g_stride}, f32_opts);
    auto g_node_buf = torch::empty({batch_sz, num_v_heads, g_stride}, f32_opts);
    auto beta_buf = torch::empty({batch_sz, num_v_heads, g_stride}, f32_opts);
    auto topo_buf = torch::empty({batch_sz, g_stride}, i32_opts);
    auto max_depth_buf = torch::empty({batch_sz}, i32_opts);
    auto q_norm_buf = torch::empty({total_nodes, num_k_heads, head_k_dim}, f32_opts);
    auto k_norm_buf = torch::empty({total_nodes, num_k_heads, head_k_dim}, f32_opts);
    torch::Tensor v_fwht_buf;
    float* v_fwht_ptr = nullptr;
    if (use_fwht != 0) {
        v_fwht_buf = torch::empty({total_nodes, num_v_heads, head_v_dim}, f32_opts);
        v_fwht_ptr = v_fwht_buf.data_ptr<float>();
    }
    auto out_raw = torch::empty({total_nodes, val_dim}, f32_opts);

    torch::Tensor state_tmp_f32;
    float* state_tmp_ptr = nullptr;
    if (smode == GDN_STATE_H2_FP8 && accept_ptr != nullptr) {
        state_tmp_f32 = torch::empty({batch_sz, num_v_heads, head_k_dim, head_v_dim}, f32_opts);
        state_tmp_ptr = state_tmp_f32.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // Stage 1: Factor Producer (G, C, normalized Q/K, topology)
    const dim3 grid_stage1(static_cast<unsigned int>(num_v_heads),
                           static_cast<unsigned int>(batch_sz));
    gdn_bole_factor_producer_kernel<<<grid_stage1, 256, 0, stream>>>(
        qkv_2d.data_ptr(), a_2d.data_ptr(), b_2d.data_ptr(),
        alog_c.data_ptr(), dt_c.data_ptr(),
        parent_c.data_ptr<int32_t>(), cu_nodes_c.data_ptr<int32_t>(),
        G_buf.data_ptr<float>(), C_buf.data_ptr<float>(),
        log_g_buf.data_ptr<float>(), g_node_buf.data_ptr<float>(),
        beta_buf.data_ptr<float>(),
        topo_buf.data_ptr<int32_t>(), max_depth_buf.data_ptr<int32_t>(),
        q_norm_buf.data_ptr<float>(), k_norm_buf.data_ptr<float>(), v_fwht_ptr,
        static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim), static_cast<int>(head_v_dim),
        g_stride, use_fwht,
        gdn_dtype_to_code(qkv_2d.scalar_type()), gdn_dtype_to_code(a_2d.scalar_type()),
        gdn_dtype_to_code(b_2d.scalar_type()), gdn_dtype_to_code(alog_c.scalar_type()),
        gdn_dtype_to_code(dt_c.scalar_type()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Stage 2: Value-Tiled Finite-Neumann + ReplaySSM Deferred Tape Fold (b_v = 32 -> 4x CTAs/head)
    const int n_v_tiles = static_cast<int>((head_v_dim + GDN_BOLE_BV - 1) / GDN_BOLE_BV);
    const dim3 grid_stage2(static_cast<unsigned int>(num_v_heads * n_v_tiles),
                           static_cast<unsigned int>(batch_sz));
    const int nm_depth = static_cast<int>(neumann_max_depth < 0 ? 0 : neumann_max_depth);

    if (smode == GDN_STATE_H2_FP8) {
        gdn_bole_value_tile_kernel<GDN_STATE_H2_FP8><<<grid_stage2, 128, 0, stream>>>(
            qkv_2d.data_ptr(), q_norm_buf.data_ptr<float>(), k_norm_buf.data_ptr<float>(), v_fwht_ptr,
            G_buf.data_ptr<float>(), C_buf.data_ptr<float>(),
            log_g_buf.data_ptr<float>(), beta_buf.data_ptr<float>(),
            topo_buf.data_ptr<int32_t>(), max_depth_buf.data_ptr<int32_t>(),
            cu_nodes_c.data_ptr<int32_t>(), alog_c.data_ptr(), dt_c.data_ptr(),
            state_ckpt.data_ptr(), sc_ptr, state_tmp_ptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr, accept_ptr,
            out_raw.data_ptr<float>(),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim), static_cast<int>(head_v_dim),
            n_v_tiles, g_stride, static_cast<int>(tape_cap),
            accept_stride, accept_is_batched, nm_depth, use_fwht,
            gdn_dtype_to_code(qkv_2d.scalar_type()), tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            scale_dtype);
    } else if (smode == GDN_STATE_BF16_SR) {
        gdn_bole_value_tile_kernel<GDN_STATE_BF16_SR><<<grid_stage2, 128, 0, stream>>>(
            qkv_2d.data_ptr(), q_norm_buf.data_ptr<float>(), k_norm_buf.data_ptr<float>(), nullptr,
            G_buf.data_ptr<float>(), C_buf.data_ptr<float>(),
            log_g_buf.data_ptr<float>(), beta_buf.data_ptr<float>(),
            topo_buf.data_ptr<int32_t>(), max_depth_buf.data_ptr<int32_t>(),
            cu_nodes_c.data_ptr<int32_t>(), alog_c.data_ptr(), dt_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr, nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr, accept_ptr,
            out_raw.data_ptr<float>(),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim), static_cast<int>(head_v_dim),
            n_v_tiles, g_stride, static_cast<int>(tape_cap),
            accept_stride, accept_is_batched, nm_depth, 0,
            gdn_dtype_to_code(qkv_2d.scalar_type()), tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            0);
    } else {
        gdn_bole_value_tile_kernel<GDN_STATE_FP32><<<grid_stage2, 128, 0, stream>>>(
            qkv_2d.data_ptr(), q_norm_buf.data_ptr<float>(), k_norm_buf.data_ptr<float>(), nullptr,
            G_buf.data_ptr<float>(), C_buf.data_ptr<float>(),
            log_g_buf.data_ptr<float>(), beta_buf.data_ptr<float>(),
            topo_buf.data_ptr<int32_t>(), max_depth_buf.data_ptr<int32_t>(),
            cu_nodes_c.data_ptr<int32_t>(), alog_c.data_ptr(), dt_c.data_ptr(),
            state_ckpt.data_ptr(), nullptr, nullptr,
            tqkv_ptr, ta_ptr, tb_ptr, tlen_ptr, accept_ptr,
            out_raw.data_ptr<float>(),
            static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim), static_cast<int>(head_v_dim),
            n_v_tiles, g_stride, static_cast<int>(tape_cap),
            accept_stride, accept_is_batched, nm_depth, 0,
            gdn_dtype_to_code(qkv_2d.scalar_type()), tqkv_dt, ta_dt, tb_dt,
            gdn_dtype_to_code(alog_c.scalar_type()), gdn_dtype_to_code(dt_c.scalar_type()),
            0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Stage 3: Epilogue H2 Un-Conjugation + Fused RMSNormGated
    const dim3 grid_stage3(static_cast<unsigned int>(num_v_heads),
                           static_cast<unsigned int>(total_nodes));
    gdn_bole_epilogue_norm_kernel<<<grid_stage3, 128, 0, stream>>>(
        out_raw.data_ptr<float>(), z_2d.data_ptr(), nw_c.data_ptr(), out_2d.data_ptr(),
        static_cast<int>(num_v_heads), static_cast<int>(head_v_dim), use_fwht,
        gdn_dtype_to_code(z_2d.scalar_type()), gdn_dtype_to_code(nw_c.scalar_type()),
        gdn_dtype_to_code(out_2d.scalar_type()), static_cast<float>(norm_eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Optional Stage 4: Quantize committed H2-FP8 state rows when accept_path is provided
    if (smode == GDN_STATE_H2_FP8 && accept_ptr != nullptr) {
        gdn_bole_h2fp8_commit_quant_kernel<<<grid_stage1, 128, 0, stream>>>(
            state_tmp_f32.data_ptr<float>(), g_node_buf.data_ptr<float>(),
            cu_nodes_c.data_ptr<int32_t>(), accept_ptr,
            reinterpret_cast<uint8_t*>(state_ckpt.data_ptr()), sc_ptr,
            static_cast<int>(num_v_heads), static_cast<int>(head_k_dim),
            static_cast<int>(head_v_dim), g_stride, accept_stride, accept_is_batched,
            scale_dtype, static_cast<float>(pace_clip_alpha));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return is_3d ? out_2d.view({batch_sz, m_tok_3d, val_dim}) : out_2d;
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_clamp_decay_log(float g_raw) {
    // Prevent sticky NaN/Inf and decay overflow in recurrent state updates.
    if (!isfinite(g_raw)) {
        return -20.0f;
    }
    return fminf(0.0f, fmaxf(-20.0f, g_raw));
}

__device__ __forceinline__ float gdn_sanitize_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

static constexpr int GDN_DELTALOG_MAX_STEPS = 32;

__global__ void __launch_bounds__(32) deltalog_cursor_inc_kernel(int32_t* __restrict__ cursor, int max_log_len) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int cur = cursor[0];
        if (cur < 0) cur = 0;
        if (cur < max_log_len) {
            cursor[0] = cur + 1;
        }
    }
}

__global__ void __launch_bounds__(32) deltalog_cursor_reset_kernel(int32_t* __restrict__ cursor) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cursor[0] = 0;
    }
}

// DeltaLog deferred state materialization (append step).
// Keeps base state S_0 read-only while appending rank-1 update vectors to a compact
// per-layer update log and computing S_t @ q_t from S_0 plus <= M log dot products.
// Grid: (num_v_heads, batch_sz), Block: head_v_dim threads (multiple of 32, <= 256).
template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(256, 1)
mate_gdn_deltalog_append_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    const void* __restrict__ state_base,
    float* __restrict__ log_k,
    float* __restrict__ log_delta,
    float* __restrict__ log_g,
    int32_t* __restrict__ log_cursor,
    void* __restrict__ out,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int max_log_len,
    int cursor_per_head,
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
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    __shared__ float sh_reduce[8];
    __shared__ float sh_reduce2[8];
    __shared__ float sh_w_decay[GDN_DELTALOG_MAX_STEPS];
    __shared__ float sh_dot_kk[GDN_DELTALOG_MAX_STEPS];
    __shared__ float sh_dot_kq[GDN_DELTALOG_MAX_STEPS];
    __shared__ float sh_total_decay;
    __shared__ float sh_dot_kq_self;
    __shared__ float sh_g_val;
    __shared__ float sh_beta;
    __shared__ int sh_cur_len;

    // 1. Load and L2-normalize q and k in FP32.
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
        sh_reduce2[warp_id] = k_sq;
    }
    __syncthreads();

    const int64_t log_g_base = head_slot * static_cast<int64_t>(max_log_len);
    const int64_t log_k_head_off = head_slot * static_cast<int64_t>(max_log_len) * head_k_dim;
    const int64_t log_d_head_off = head_slot * static_cast<int64_t>(max_log_len) * head_v_dim;
    float* __restrict__ log_g_head = log_g + log_g_base;
    float* __restrict__ log_k_head = log_k + log_k_head_off;
    float* __restrict__ log_d_head = log_delta + log_d_head_off;

    if (tid == 0) {
        float tot_q = 0.0f;
        float tot_k = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            tot_q += sh_reduce[w];
            tot_k += sh_reduce2[w];
        }
        sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
        sh_reduce2[0] = rsqrtf(tot_k + 1e-6f);

        const float a_val = gdn_load_typed(a_in, head_slot, a_dtype);
        const float b_val = gdn_load_typed(b_in, head_slot, b_dtype);
        const float alog_val = gdn_load_typed(A_log, hv, alog_dtype);
        const float dt_val = gdn_load_typed(dt_bias, hv, dt_dtype);
        const float g_raw = -expf(alog_val) * gdn_softplus(a_val + dt_val);
        const float g_val = gdn_clamp_decay_log(g_raw);
        sh_g_val = g_val;
        sh_beta = gdn_sanitize_finite(gdn_sigmoid(b_val));

        int cur_len = log_cursor[cursor_per_head ? head_slot : 0];
        if (cur_len < 0) cur_len = 0;
        if (cur_len >= max_log_len) cur_len = max_log_len - 1;
        sh_cur_len = cur_len;

        // Suffix-sum cumulative log-decay so sh_w_decay[r] = exp(G_{t+1} - G_{r+1}).
        float g_suffix = g_val;
        for (int r = cur_len - 1; r >= 0; --r) {
            sh_w_decay[r] = expf(gdn_clamp_decay_log(g_suffix));
            g_suffix += gdn_clamp_decay_log(log_g_head[r]);
        }
        sh_total_decay = expf(gdn_clamp_decay_log(g_suffix));
    }
    __syncthreads();

    const float q_scale = sh_reduce[0];
    const float k_scale = sh_reduce2[0];
    const int cur_len = sh_cur_len;
    const float total_decay = sh_total_decay;
    const float beta = sh_beta;
    const float g_val = sh_g_val;

    float kq_self = 0.0f;
    for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
        const float qn = sh_q[i] * q_scale;
        const float kn = sh_k[i] * k_scale;
        sh_q[i] = qn;
        sh_k[i] = kn;
        kq_self = fmaf(kn, qn, kq_self);
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        kq_self += __shfl_xor_sync(0xFFFFFFFFu, kq_self, delta);
    }
    if (lane == 0) {
        sh_reduce[warp_id] = kq_self;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += sh_reduce[w];
        sh_dot_kq_self = tot;
    }
    __syncthreads();

    // 2. Compute scalar dot products against the <= M-1 logged key vectors.
    for (int r = 0; r < cur_len; ++r) {
        const float* __restrict__ kr_ptr = log_k_head + static_cast<int64_t>(r) * head_k_dim;
        float d_kk = 0.0f;
        float d_kq = 0.0f;
        for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
            const float kri = kr_ptr[i];
            d_kk = fmaf(kri, sh_k[i], d_kk);
            d_kq = fmaf(kri, sh_q[i], d_kq);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            d_kk += __shfl_xor_sync(0xFFFFFFFFu, d_kk, delta);
            d_kq += __shfl_xor_sync(0xFFFFFFFFu, d_kq, delta);
        }
        if (lane == 0) {
            sh_reduce[warp_id] = d_kk;
            sh_reduce2[warp_id] = d_kq;
        }
        __syncthreads();
        if (tid == 0) {
            float s_kk = 0.0f;
            float s_kq = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                s_kk += sh_reduce[w];
                s_kq += sh_reduce2[w];
            }
            sh_dot_kk[r] = s_kk;
            sh_dot_kq[r] = s_kq;
        }
        __syncthreads();
    }

    // 3. Single read-only pass over base state S_0 to compute S_0^T k_t and S_0^T q_t.
    const int64_t s_head_off = head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
    const float* __restrict__ s0_f32 = reinterpret_cast<const float*>(state_base) + s_head_off;
    const __nv_bfloat16* __restrict__ s0_bf16 =
        reinterpret_cast<const __nv_bfloat16*>(state_base) + s_head_off;

    const int64_t v_off =
        qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid;
    const int64_t z_off =
        static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * head_v_dim + tid;
    const float v_j = (tid < head_v_dim) ? gdn_load_typed(qkv, v_off, qkv_dtype) : 0.0f;

    float s0_k = 0.0f;
    float s0_q = 0.0f;
    if (tid < head_v_dim) {
        for (int i = 0; i < head_k_dim; ++i) {
            const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
            const float s0_ij = state_is_bf16
                ? __bfloat162float(s0_bf16[pos])
                : s0_f32[pos];
            s0_k = fmaf(s0_ij, sh_k[i], s0_k);
            s0_q = fmaf(s0_ij, sh_q[i], s0_q);
        }
    }

    float kv_mem = total_decay * s0_k;
    float out_j = total_decay * s0_q;
    if (tid < head_v_dim) {
        for (int r = 0; r < cur_len; ++r) {
            const float d_rj = log_d_head[static_cast<int64_t>(r) * head_v_dim + tid];
            const float w_r = sh_w_decay[r];
            kv_mem = fmaf(w_r * sh_dot_kk[r], d_rj, kv_mem);
            out_j = fmaf(w_r * sh_dot_kq[r], d_rj, out_j);
        }
    }

    const float delta_j = gdn_sanitize_finite((v_j - kv_mem) * beta);
    out_j = gdn_sanitize_finite(fmaf(sh_dot_kq_self, delta_j, out_j));

    // 4. Append tiny rank-1 update (k_t, delta_t, g_t) to the update log.
    float* __restrict__ log_k_slot = log_k_head + static_cast<int64_t>(cur_len) * head_k_dim;
    float* __restrict__ log_d_slot = log_d_head + static_cast<int64_t>(cur_len) * head_v_dim;
    for (int i = tid; i < head_k_dim; i += static_cast<int>(blockDim.x)) {
        log_k_slot[i] = sh_k[i];
    }
    if (tid < head_v_dim) {
        log_d_slot[tid] = delta_j;
    }
    if (tid == 0) {
        log_g_head[cur_len] = g_val;
        if (cursor_per_head) {
            log_cursor[head_slot] = cur_len + 1;
        }
    }

    // 5. Fused RMSNorm_plain(out_j, norm_w) * (SIGMOID_GATE ? sigmoid(z) : silu(z)).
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
        const float gate_val = SIGMOID_GATE ? gdn_sigmoid(zv) : gdn_silu(zv);
        const float normed = gdn_sanitize_finite(out_j * inv_rms * nw * gate_val);
        gdn_store_typed(out, z_off, normed, qkv_dtype);
    }
}

// DeltaLog deferred state materialization (batched rank-M merge step).
// Flushes all accumulated rank-1 log entries into S_0 in a single pass with
// decay clamping and isfinite() sanitization, then resets the log cursor.
__global__ void __launch_bounds__(256, 1)
mate_gdn_deltalog_merge_kernel(
    void* __restrict__ state_base,
    const float* __restrict__ log_k,
    const float* __restrict__ log_delta,
    const float* __restrict__ log_g,
    int32_t* __restrict__ log_cursor,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int max_log_len,
    int cursor_per_head,
    int state_is_bf16) {
    const int hv = static_cast<int>(blockIdx.x);
    const int bs = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t head_slot = static_cast<int64_t>(bs) * num_v_heads + hv;

    __shared__ float sh_w_decay[GDN_DELTALOG_MAX_STEPS];
    __shared__ float sh_total_decay;
    __shared__ int sh_log_len;

    const float* __restrict__ log_g_head = log_g + head_slot * static_cast<int64_t>(max_log_len);
    const float* __restrict__ log_k_head =
        log_k + head_slot * static_cast<int64_t>(max_log_len) * head_k_dim;
    const float* __restrict__ log_d_head =
        log_delta + head_slot * static_cast<int64_t>(max_log_len) * head_v_dim;

    if (tid == 0) {
        int L = log_cursor[cursor_per_head ? head_slot : 0];
        if (L < 0) L = 0;
        if (L > max_log_len) L = max_log_len;
        sh_log_len = L;
        float g_suffix = 0.0f;
        for (int r = L - 1; r >= 0; --r) {
            sh_w_decay[r] = expf(gdn_clamp_decay_log(g_suffix));
            g_suffix += gdn_clamp_decay_log(log_g_head[r]);
        }
        sh_total_decay = expf(gdn_clamp_decay_log(g_suffix));
    }
    __syncthreads();

    const int L = sh_log_len;
    if (L <= 0) {
        return;
    }

    const float total_decay = sh_total_decay;
    float delta_scaled[GDN_DELTALOG_MAX_STEPS];
    if (tid < head_v_dim) {
        for (int r = 0; r < L; ++r) {
            const float d_rj = gdn_sanitize_finite(
                log_d_head[static_cast<int64_t>(r) * head_v_dim + tid]);
            delta_scaled[r] = d_rj * sh_w_decay[r];
        }

        const int64_t s_head_off = head_slot * static_cast<int64_t>(head_k_dim) * head_v_dim;
        float* __restrict__ s_head_f32 = reinterpret_cast<float*>(state_base) + s_head_off;
        __nv_bfloat16* __restrict__ s_head_bf16 =
            reinterpret_cast<__nv_bfloat16*>(state_base) + s_head_off;

        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(state_base);
        const uint32_t layer_salt =
            (static_cast<uint32_t>((ptr_bits >> 6) ^ (ptr_bits >> 34)) * 0x9e3779b1u) ^
            (static_cast<uint32_t>(bs) * 0x85ebca6bu);
        const uint32_t base_seed =
            layer_salt ^ (static_cast<uint32_t>(hv) << 14) ^ static_cast<uint32_t>(tid);

        for (int i = 0; i < head_k_dim; ++i) {
            const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
            const float s0_ij = state_is_bf16
                ? __bfloat162float(s_head_bf16[pos])
                : s_head_f32[pos];
            float acc = gdn_sanitize_finite(s0_ij) * total_decay;
            for (int r = 0; r < L; ++r) {
                const float k_ri = log_k_head[static_cast<int64_t>(r) * head_k_dim + i];
                acc = fmaf(k_ri, delta_scaled[r], acc);
            }
            acc = gdn_sanitize_finite(acc);
            if (state_is_bf16) {
                s_head_bf16[pos] =
                    gdn_bf16_sr_store(acc, base_seed ^ (static_cast<uint32_t>(i) << 7));
            } else {
                s_head_f32[pos] = acc;
            }
        }
    }

    if (cursor_per_head && tid == 0) {
        log_cursor[head_slot] = 0;
    }
}

torch::Tensor mate_cuda_gdn_deltalog_append(
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor state_base,
    torch::Tensor log_k,
    torch::Tensor log_delta,
    torch::Tensor log_g,
    torch::Tensor log_cursor,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double norm_eps,
    bool use_sigmoid_gate) {
    TORCH_CHECK(qkv.is_cuda() && state_base.is_cuda(), "DeltaLog inputs must be CUDA tensors");
    TORCH_CHECK(head_k_dim > 0 && head_k_dim <= 256, "head_k_dim must be in [1, 256]");
    TORCH_CHECK(head_v_dim > 0 && head_v_dim <= 256, "head_v_dim must be in [1, 256]");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads) == 0,
                "num_v_heads must be a positive multiple of num_k_heads");
    TORCH_CHECK(log_k.scalar_type() == torch::kFloat32 &&
                log_delta.scalar_type() == torch::kFloat32 &&
                log_g.scalar_type() == torch::kFloat32,
                "log_k, log_delta, log_g must be float32 tensors");
    TORCH_CHECK(log_cursor.scalar_type() == torch::kInt32, "log_cursor must be int32");
    TORCH_CHECK(state_base.scalar_type() == torch::kFloat32 ||
                state_base.scalar_type() == torch::kBFloat16,
                "state_base must be float32 or bfloat16");

    const c10::cuda::CUDAGuard device_guard(qkv.device());
    qkv = qkv.contiguous();
    z = z.contiguous();
    a = a.contiguous();
    b = b.contiguous();
    A_log = A_log.contiguous();
    dt_bias = dt_bias.contiguous();
    norm_w = norm_w.contiguous();
    state_base = state_base.contiguous();
    log_k = log_k.contiguous();
    log_delta = log_delta.contiguous();
    log_g = log_g.contiguous();
    log_cursor = log_cursor.contiguous();

    const int batch_sz = static_cast<int>(state_base.size(0));
    const int max_log_len = static_cast<int>(log_g.size(-1));
    TORCH_CHECK(max_log_len > 0 && max_log_len <= GDN_DELTALOG_MAX_STEPS,
                "DeltaLog max_log_len must be in [1, 32]");

    const int cursor_per_head =
        (log_cursor.numel() >= static_cast<int64_t>(batch_sz) * num_v_heads) ? 1 : 0;
    const int state_is_bf16 = (state_base.scalar_type() == torch::kBFloat16) ? 1 : 0;

    auto out = torch::empty_like(z, qkv.options());
    const int block_threads = ((static_cast<int>(head_v_dim) + 31) / 32) * 32;
    const dim3 grid(static_cast<unsigned int>(num_v_heads), static_cast<unsigned int>(batch_sz));
    const dim3 block(static_cast<unsigned int>(block_threads));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (use_sigmoid_gate) {
        mate_gdn_deltalog_append_kernel<true><<<grid, block, 0, stream>>>(
            qkv.data_ptr(),
            z.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            A_log.data_ptr(),
            dt_bias.data_ptr(),
            norm_w.data_ptr(),
            state_base.data_ptr(),
            log_k.data_ptr<float>(),
            log_delta.data_ptr<float>(),
            log_g.data_ptr<float>(),
            log_cursor.data_ptr<int32_t>(),
            out.data_ptr(),
            static_cast<int>(num_k_heads),
            static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim),
            static_cast<int>(head_v_dim),
            max_log_len,
            cursor_per_head,
            gdn_dtype_to_code(qkv.scalar_type()),
            gdn_dtype_to_code(z.scalar_type()),
            gdn_dtype_to_code(a.scalar_type()),
            gdn_dtype_to_code(b.scalar_type()),
            gdn_dtype_to_code(A_log.scalar_type()),
            gdn_dtype_to_code(dt_bias.scalar_type()),
            gdn_dtype_to_code(norm_w.scalar_type()),
            static_cast<float>(norm_eps),
            state_is_bf16);
    } else {
        mate_gdn_deltalog_append_kernel<false><<<grid, block, 0, stream>>>(
            qkv.data_ptr(),
            z.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            A_log.data_ptr(),
            dt_bias.data_ptr(),
            norm_w.data_ptr(),
            state_base.data_ptr(),
            log_k.data_ptr<float>(),
            log_delta.data_ptr<float>(),
            log_g.data_ptr<float>(),
            log_cursor.data_ptr<int32_t>(),
            out.data_ptr(),
            static_cast<int>(num_k_heads),
            static_cast<int>(num_v_heads),
            static_cast<int>(head_k_dim),
            static_cast<int>(head_v_dim),
            max_log_len,
            cursor_per_head,
            gdn_dtype_to_code(qkv.scalar_type()),
            gdn_dtype_to_code(z.scalar_type()),
            gdn_dtype_to_code(a.scalar_type()),
            gdn_dtype_to_code(b.scalar_type()),
            gdn_dtype_to_code(A_log.scalar_type()),
            gdn_dtype_to_code(dt_bias.scalar_type()),
            gdn_dtype_to_code(norm_w.scalar_type()),
            static_cast<float>(norm_eps),
            state_is_bf16);
    }
    if (!cursor_per_head) {
        deltalog_cursor_inc_kernel<<<1, 1, 0, stream>>>(
            log_cursor.data_ptr<int32_t>(), max_log_len);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void mate_cuda_gdn_deltalog_merge(
    torch::Tensor state_base,
    torch::Tensor log_k,
    torch::Tensor log_delta,
    torch::Tensor log_g,
    torch::Tensor log_cursor,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
    TORCH_CHECK(state_base.is_cuda(), "state_base must be a CUDA tensor");
    TORCH_CHECK(head_k_dim > 0 && head_k_dim <= 256, "head_k_dim must be in [1, 256]");
    TORCH_CHECK(head_v_dim > 0 && head_v_dim <= 256, "head_v_dim must be in [1, 256]");
    TORCH_CHECK(log_k.scalar_type() == torch::kFloat32 &&
                log_delta.scalar_type() == torch::kFloat32 &&
                log_g.scalar_type() == torch::kFloat32,
                "log_k, log_delta, log_g must be float32 tensors");
    TORCH_CHECK(log_cursor.scalar_type() == torch::kInt32, "log_cursor must be int32");
    TORCH_CHECK(state_base.scalar_type() == torch::kFloat32 ||
                state_base.scalar_type() == torch::kBFloat16,
                "state_base must be float32 or bfloat16");

    const c10::cuda::CUDAGuard device_guard(state_base.device());
    state_base = state_base.contiguous();
    log_k = log_k.contiguous();
    log_delta = log_delta.contiguous();
    log_g = log_g.contiguous();
    log_cursor = log_cursor.contiguous();

    const int batch_sz = static_cast<int>(state_base.size(0));
    const int max_log_len = static_cast<int>(log_g.size(-1));
    TORCH_CHECK(max_log_len > 0 && max_log_len <= GDN_DELTALOG_MAX_STEPS,
                "DeltaLog max_log_len must be in [1, 32]");

    const int cursor_per_head =
        (log_cursor.numel() >= static_cast<int64_t>(batch_sz) * num_v_heads) ? 1 : 0;
    const int state_is_bf16 = (state_base.scalar_type() == torch::kBFloat16) ? 1 : 0;

    const int block_threads = ((static_cast<int>(head_v_dim) + 31) / 32) * 32;
    const dim3 grid(static_cast<unsigned int>(num_v_heads), static_cast<unsigned int>(batch_sz));
    const dim3 block(static_cast<unsigned int>(block_threads));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    mate_gdn_deltalog_merge_kernel<<<grid, block, 0, stream>>>(
        state_base.data_ptr(),
        log_k.data_ptr<float>(),
        log_delta.data_ptr<float>(),
        log_g.data_ptr<float>(),
        log_cursor.data_ptr<int32_t>(),
        static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim),
        static_cast<int>(head_v_dim),
        max_log_len,
        cursor_per_head,
        state_is_bf16);
    if (!cursor_per_head) {
        deltalog_cursor_reset_kernel<<<1, 1, 0, stream>>>(
            log_cursor.data_ptr<int32_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

cudaError_t mate_gdn_set_l2_persistence(
    cudaStream_t stream,
    void* state_ptr,
    size_t n_bytes,
    float hit_ratio) {
    if (state_ptr == nullptr || n_bytes == 0) {
        return cudaSuccess;
    }
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return err;
    }
    int max_l2 = 0;
    err = cudaDeviceGetAttribute(&max_l2, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (err != cudaSuccess || max_l2 <= 0) {
        return cudaSuccess;
    }
    const size_t cap_bytes = static_cast<size_t>(max_l2);
    const size_t window_bytes = (n_bytes < cap_bytes) ? n_bytes : cap_bytes;
    size_t cur_limit = 0;
    if (cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess &&
        cur_limit < window_bytes) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, window_bytes);
    }

    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = state_ptr;
    attr.accessPolicyWindow.num_bytes = window_bytes;
    attr.accessPolicyWindow.hitRatio =
        (hit_ratio < 0.0f) ? 0.0f : ((hit_ratio > 1.0f) ? 1.0f : hit_ratio);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

cudaError_t mate_gdn_reset_l2_persistence(cudaStream_t stream) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaError_t err = cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        return err;
    }
    return cudaCtxResetPersistingL2Cache();
}

void mate_cuda_gdn_set_l2_persistence(
    torch::Tensor state,
    double hit_ratio) {
    TORCH_CHECK(state.is_cuda(), "state must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t n_bytes = static_cast<size_t>(state.numel()) * state.element_size();
    cudaError_t err = mate_gdn_set_l2_persistence(
        stream, state.data_ptr(), n_bytes, static_cast<float>(hit_ratio));
    C10_CUDA_CHECK(err);
}

void mate_cuda_gdn_reset_l2_persistence() {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = mate_gdn_reset_l2_persistence(stream);
    C10_CUDA_CHECK(err);
}

// ---------------------------------------------------------------------------
// U21: ReplaySSM Dual-Precision (FP8-read / FP32-master) Shadow Refresh
// ---------------------------------------------------------------------------
// Commits accepted tokens to the FP32 master state via existing gdn_treewy_commit,
// then refreshes the H2-FP8 read shadow + per-row scales from the FP32 master.

__global__ void __launch_bounds__(256, 2)
gdn_fp32_to_h2fp8_shadow_kernel(
    const float* __restrict__ state_fp32,
    uint8_t* __restrict__ state_fp8,
    float* __restrict__ state_row_scale,
    int num_rows,
    int head_v_dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* __restrict__ src = state_fp32 + static_cast<int64_t>(row) * head_v_dim;
    uint8_t* __restrict__ dst = state_fp8 + static_cast<int64_t>(row) * head_v_dim;

    float local_max = 0.0f;
    for (int j = tid; j < head_v_dim; j += blockDim.x) {
        const float v = src[j];
        if (v == v) {
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    __shared__ float sh_max[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, d));
    }
    if (lane == 0) sh_max[warp] = local_max;
    __syncthreads();

    float row_max = 0.0f;
    if (warp == 0) {
        row_max = (lane < (blockDim.x >> 5)) ? sh_max[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, d));
        }
        if (lane == 0) {
            const float sc = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
            sh_max[0] = sc;
            state_row_scale[row] = sc;
        }
    }
    __syncthreads();

    const float sc = sh_max[0];
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int j = tid; j < head_v_dim; j += blockDim.x) {
        dst[j] = gdn_f32_to_e4m3fn(src[j] * inv_sc);
    }
}

void mate_cuda_gdn_dual_commit_fp32_to_fp8(
    torch::Tensor qkv_tree,
    torch::Tensor a_tree,
    torch::Tensor b_tree,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state_fp32_master,
    torch::Tensor state_fp8_shadow,
    torch::Tensor state_row_scale,
    torch::Tensor accept_path_t,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double pace_clip_alpha,
    int64_t pos_base) {
    TORCH_CHECK(
        state_fp32_master.is_cuda() && state_fp8_shadow.is_cuda() && state_row_scale.is_cuda(),
        "dual_commit_fp32_to_fp8 states must be CUDA tensors");
    TORCH_CHECK(
        state_fp32_master.scalar_type() == torch::kFloat32,
        "state_fp32_master must be float32");
    TORCH_CHECK(
        state_fp8_shadow.scalar_type() == torch::kUInt8,
        "state_fp8_shadow must be uint8");
    TORCH_CHECK(
        state_fp32_master.is_contiguous(),
        "state_fp32_master must be contiguous");
    TORCH_CHECK(
        state_fp8_shadow.is_contiguous(),
        "state_fp8_shadow must be contiguous");
    TORCH_CHECK(
        state_row_scale.is_contiguous(),
        "state_row_scale must be contiguous");

    // Step 1: exact commit into FP32 master via existing TreeWY commit implementation.
    mate_cuda_gdn_treewy_commit_impl(
        qkv_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        state_fp32_master,
        c10::nullopt,
        accept_path_t,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        GDN_STATE_FP32,
        pace_clip_alpha,
        pos_base);

    // Step 2: refresh H2-FP8 read shadow + per-row scales from updated FP32 master.
    c10::cuda::CUDAGuard device_guard(state_fp32_master.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t num_rows = state_fp32_master.numel() / head_v_dim;
    if (num_rows <= 0) return;
    gdn_fp32_to_h2fp8_shadow_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
        state_fp32_master.data_ptr<float>(),
        state_fp8_shadow.data_ptr<uint8_t>(),
        state_row_scale.data_ptr<float>(),
        static_cast<int>(num_rows),
        static_cast<int>(head_v_dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// U21: DAMP Mixed-Precision Dynamic GDN State Compression (~9.9 bpe target)
// ---------------------------------------------------------------------------
// High-energy rows (flagged by high_row_mask[row] != 0) are stored in BF16 in
// high_rows_bf16; remaining rows are quantized to E4M3 FP8 with per-row scales.

__global__ void __launch_bounds__(256, 2)
gdn_damp_quantize_kernel(
    const float* __restrict__ state_fp32,
    const uint8_t* __restrict__ high_row_mask,
    uint8_t* __restrict__ low_fp8,
    float* __restrict__ low_scales,
    __nv_bfloat16* __restrict__ high_bf16,
    int num_rows,
    int head_v_dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* __restrict__ src = state_fp32 + static_cast<int64_t>(row) * head_v_dim;

    if (high_row_mask[row] != 0u) {
        __nv_bfloat16* __restrict__ hdst = high_bf16 + static_cast<int64_t>(row) * head_v_dim;
        for (int j = tid; j < head_v_dim; j += blockDim.x) {
            hdst[j] = __float2bfloat16(src[j]);
        }
        if (tid == 0) low_scales[row] = 0.0f;
        return;
    }

    float local_max = 0.0f;
    for (int j = tid; j < head_v_dim; j += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(src[j]));
    }
    __shared__ float sh_max[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, d));
    }
    if (lane == 0) sh_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < (blockDim.x >> 5)) ? sh_max[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, d));
        }
        if (lane == 0) {
            const float sc = (m > 1e-12f) ? (m / 448.0f) : 1.0f;
            sh_max[0] = sc;
            low_scales[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = (sh_max[0] > 0.0f) ? (1.0f / sh_max[0]) : 0.0f;
    uint8_t* __restrict__ ldst = low_fp8 + static_cast<int64_t>(row) * head_v_dim;
    for (int j = tid; j < head_v_dim; j += blockDim.x) {
        ldst[j] = gdn_f32_to_e4m3fn(src[j] * inv_sc);
    }
}

__global__ void __launch_bounds__(256, 2)
gdn_damp_dequantize_kernel(
    const uint8_t* __restrict__ high_row_mask,
    const uint8_t* __restrict__ low_fp8,
    const float* __restrict__ low_scales,
    const __nv_bfloat16* __restrict__ high_bf16,
    float* __restrict__ out_fp32,
    int num_rows,
    int head_v_dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    float* __restrict__ dst = out_fp32 + static_cast<int64_t>(row) * head_v_dim;

    if (high_row_mask[row] != 0u) {
        const __nv_bfloat16* __restrict__ hsrc = high_bf16 + static_cast<int64_t>(row) * head_v_dim;
        for (int j = tid; j < head_v_dim; j += blockDim.x) {
            dst[j] = __bfloat162float(hsrc[j]);
        }
    } else {
        const float sc = low_scales[row];
        const uint8_t* __restrict__ lsrc = low_fp8 + static_cast<int64_t>(row) * head_v_dim;
        for (int j = tid; j < head_v_dim; j += blockDim.x) {
            dst[j] = gdn_e4m3fn_to_f32(lsrc[j]) * sc;
        }
    }
}

// ---------------------------------------------------------------------------
// U21: LeapQuant Outlier-Split 4b / 8b GDN State Compression
// ---------------------------------------------------------------------------
// Normal elements within outlier_threshold * row_rms are quantized to signed 4-bit
// symmetric codes [-7, 7]; outliers exceeding threshold are stored in FP8 E4M3.

__global__ void __launch_bounds__(256, 2)
gdn_leapquant_quantize_kernel(
    const float* __restrict__ state_fp32,
    uint8_t* __restrict__ base_q4_packed,
    float* __restrict__ base_scales,
    uint8_t* __restrict__ outlier_mask,
    uint8_t* __restrict__ outlier_fp8,
    float* __restrict__ outlier_scales,
    int num_rows,
    int head_v_dim,
    float outlier_threshold) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* __restrict__ src = state_fp32 + static_cast<int64_t>(row) * head_v_dim;

    float sum_sq = 0.0f;
    float abs_max = 0.0f;
    for (int j = tid; j < head_v_dim; j += blockDim.x) {
        const float v = src[j];
        sum_sq = fmaf(v, v, sum_sq);
        abs_max = fmaxf(abs_max, fabsf(v));
    }
    __shared__ float sh_sq[8];
    __shared__ float sh_mx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, d);
        abs_max = fmaxf(abs_max, __shfl_xor_sync(0xFFFFFFFFu, abs_max, d));
    }
    if (lane == 0) {
        sh_sq[warp] = sum_sq;
        sh_mx[warp] = abs_max;
    }
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? sh_sq[lane] : 0.0f;
        float m = (lane < (blockDim.x >> 5)) ? sh_mx[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, d));
        }
        if (lane == 0) {
            const float rms = sqrtf(s / static_cast<float>(head_v_dim) + 1e-12f);
            const float clip_v = fmaxf(outlier_threshold * rms, 1e-8f);
            sh_sq[0] = clip_v;
            base_scales[row] = clip_v / 7.0f;
            const float osc = (m > 1e-12f) ? (m / 448.0f) : 1.0f;
            sh_mx[0] = osc;
            outlier_scales[row] = osc;
        }
    }
    __syncthreads();

    const float clip_v = sh_sq[0];
    const float inv_bsc = 7.0f / clip_v;
    const float inv_osc = (sh_mx[0] > 0.0f) ? (1.0f / sh_mx[0]) : 0.0f;
    const int packed_cols = head_v_dim >> 1;
    uint8_t* __restrict__ q4_dst = base_q4_packed + static_cast<int64_t>(row) * packed_cols;
    uint8_t* __restrict__ om_dst = outlier_mask + static_cast<int64_t>(row) * head_v_dim;
    uint8_t* __restrict__ of_dst = outlier_fp8 + static_cast<int64_t>(row) * head_v_dim;

    for (int p = tid; p < packed_cols; p += blockDim.x) {
        const int j0 = p * 2;
        const int j1 = j0 + 1;
        const float v0 = src[j0];
        const float v1 = src[j1];
        const bool o0 = fabsf(v0) > clip_v;
        const bool o1 = fabsf(v1) > clip_v;
        om_dst[j0] = o0 ? 1u : 0u;
        om_dst[j1] = o1 ? 1u : 0u;
        of_dst[j0] = o0 ? gdn_f32_to_e4m3fn(v0 * inv_osc) : 0u;
        of_dst[j1] = o1 ? gdn_f32_to_e4m3fn(v1 * inv_osc) : 0u;
        int q0 = o0 ? 0 : static_cast<int>(rintf(fminf(fmaxf(v0 * inv_bsc, -7.0f), 7.0f)));
        int q1 = o1 ? 0 : static_cast<int>(rintf(fminf(fmaxf(v1 * inv_bsc, -7.0f), 7.0f)));
        q4_dst[p] = static_cast<uint8_t>(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
    }
}

__global__ void __launch_bounds__(256, 2)
gdn_leapquant_dequantize_kernel(
    const uint8_t* __restrict__ base_q4_packed,
    const float* __restrict__ base_scales,
    const uint8_t* __restrict__ outlier_mask,
    const uint8_t* __restrict__ outlier_fp8,
    const float* __restrict__ outlier_scales,
    float* __restrict__ out_fp32,
    int num_rows,
    int head_v_dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float bsc = base_scales[row];
    const float osc = outlier_scales[row];
    const int packed_cols = head_v_dim >> 1;
    const uint8_t* __restrict__ q4_src = base_q4_packed + static_cast<int64_t>(row) * packed_cols;
    const uint8_t* __restrict__ om_src = outlier_mask + static_cast<int64_t>(row) * head_v_dim;
    const uint8_t* __restrict__ of_src = outlier_fp8 + static_cast<int64_t>(row) * head_v_dim;
    float* __restrict__ dst = out_fp32 + static_cast<int64_t>(row) * head_v_dim;

    for (int p = tid; p < packed_cols; p += blockDim.x) {
        const uint8_t byte_v = q4_src[p];
        const int q0 = static_cast<int>(byte_v & 0x0Fu) - 8;
        const int q1 = static_cast<int>((byte_v >> 4) & 0x0Fu) - 8;
        const int j0 = p * 2;
        const int j1 = j0 + 1;
        dst[j0] = om_src[j0] ? (gdn_e4m3fn_to_f32(of_src[j0]) * osc) : (static_cast<float>(q0) * bsc);
        dst[j1] = om_src[j1] ? (gdn_e4m3fn_to_f32(of_src[j1]) * osc) : (static_cast<float>(q1) * bsc);
    }
}

// ---------------------------------------------------------------------------
// U21: FlashQLA Chunked GDN Prefill Hook (FP32 state accumulation)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 2)
gdn_flashqla_prefill_chunk_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const float* __restrict__ beta_all,
    float* __restrict__ state_fp32,
    float* __restrict__ out_fp32,
    int seq_len,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim) {
    const int bh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= head_v_dim) return;

    float* __restrict__ st = state_fp32 + static_cast<int64_t>(bh) * head_k_dim * head_v_dim;
    const int64_t qk_head_stride = static_cast<int64_t>(seq_len) * head_k_dim;
    const int64_t v_head_stride = static_cast<int64_t>(seq_len) * head_v_dim;
    const int64_t gb_head_stride = static_cast<int64_t>(seq_len);

    for (int t = 0; t < seq_len; ++t) {
        const float decay = expf(g_all[bh * gb_head_stride + t]);
        const float beta = beta_all[bh * gb_head_stride + t];
        const float* __restrict__ kt = k_all + bh * qk_head_stride + static_cast<int64_t>(t) * head_k_dim;
        const float* __restrict__ qt = q_all + bh * qk_head_stride + static_cast<int64_t>(t) * head_k_dim;
        const float vt = v_all[bh * v_head_stride + static_cast<int64_t>(t) * head_v_dim + tid];

        float kv_mem = 0.0f;
        for (int ki = 0; ki < head_k_dim; ++ki) {
            const float s_dec = st[ki * head_v_dim + tid] * decay;
            st[ki * head_v_dim + tid] = s_dec;
            kv_mem = fmaf(s_dec, kt[ki], kv_mem);
        }
        const float delta = (vt - kv_mem) * beta;
        float out_v = 0.0f;
        for (int ki = 0; ki < head_k_dim; ++ki) {
            const float s_new = fmaf(kt[ki], delta, st[ki * head_v_dim + tid]);
            st[ki * head_v_dim + tid] = s_new;
            out_v = fmaf(s_new, qt[ki], out_v);
        }
        out_fp32[bh * v_head_stride + static_cast<int64_t>(t) * head_v_dim + tid] = out_v;
    }
}

torch::Tensor mate_cuda_gdn_flashqla_prefill_chunk(
    torch::Tensor q_chunk,
    torch::Tensor k_chunk,
    torch::Tensor v_chunk,
    torch::Tensor g_chunk,
    torch::Tensor beta_chunk,
    torch::Tensor state_fp32) {
    TORCH_CHECK(
        q_chunk.is_cuda() && k_chunk.is_cuda() && v_chunk.is_cuda() && state_fp32.is_cuda(),
        "flashqla_prefill_chunk inputs must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(q_chunk.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto q_f = q_chunk.to(torch::kFloat32).contiguous();
    auto k_f = k_chunk.to(torch::kFloat32).contiguous();
    auto v_f = v_chunk.to(torch::kFloat32).contiguous();
    auto g_f = g_chunk.to(torch::kFloat32).contiguous();
    auto b_f = beta_chunk.to(torch::kFloat32).contiguous();
    TORCH_CHECK(state_fp32.scalar_type() == torch::kFloat32 && state_fp32.is_contiguous(),
                "state_fp32 must be contiguous float32 [B, H, D_k, D_v]");

    const int64_t bsz = q_f.size(0);
    const int64_t num_v_heads = q_f.size(1);
    const int64_t seq_len = q_f.size(2);
    const int64_t head_k_dim = q_f.size(3);
    const int64_t head_v_dim = v_f.size(3);
    TORCH_CHECK(head_v_dim <= 128, "flashqla_prefill_chunk requires head_v_dim <= 128");

    auto out = torch::empty({bsz, num_v_heads, seq_len, head_v_dim}, q_f.options());
    if (bsz == 0 || num_v_heads == 0 || seq_len == 0) {
        return out.to(q_chunk.scalar_type());
    }
    const int64_t total_bh = bsz * num_v_heads;
    gdn_flashqla_prefill_chunk_kernel<<<static_cast<unsigned int>(total_bh), 128, 0, stream>>>(
        q_f.data_ptr<float>(),
        k_f.data_ptr<float>(),
        v_f.data_ptr<float>(),
        g_f.data_ptr<float>(),
        b_f.data_ptr<float>(),
        state_fp32.data_ptr<float>(),
        out.data_ptr<float>(),
        static_cast<int>(seq_len),
        static_cast<int>(num_v_heads),
        static_cast<int>(head_k_dim),
        static_cast<int>(head_v_dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.to(q_chunk.scalar_type());
}

// Fast warp-reduced GDN in_proj_ab GEMM for small M (1 <= N_tok <= 16).
// Reads each ab_weight row once with 128-bit coalesced loads and writes contiguous
// a_out [..., num_v_heads] and b_out [..., num_v_heads] directly without cuBLAS launch cliff
// or post-GEMM slice .contiguous() copies.
template <int MAX_T>
__global__ void __launch_bounds__(256, 2)
gdn_ab_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ ab_weight,
    __nv_bfloat16* __restrict__ a_out,
    __nv_bfloat16* __restrict__ b_out,
    int n_tok,
    int hidden_dim,
    int num_v_heads) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int vec_k = hidden_dim >> 3;

    const uint4* w_vec =
        reinterpret_cast<const uint4*>(ab_weight + static_cast<int64_t>(out_row) * hidden_dim);
    const uint4* x_vec = reinterpret_cast<const uint4*>(h_norm);

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = tid; k < vec_k; k += 256) {
        const uint4 wq = w_vec[k];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wq);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const float2 wf2 = __bfloat1622float2(wb[2]);
        const float2 wf3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const uint4 xq = x_vec[static_cast<int64_t>(t) * vec_k + k];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xq);
                const float2 xf0 = __bfloat1622float2(xb[0]);
                const float2 xf1 = __bfloat1622float2(xb[1]);
                const float2 xf2 = __bfloat1622float2(xb[2]);
                const float2 xf3 = __bfloat1622float2(xb[3]);
                float sum = acc[t];
                sum = fmaf(wf0.x, xf0.x, sum);
                sum = fmaf(wf0.y, xf0.y, sum);
                sum = fmaf(wf1.x, xf1.x, sum);
                sum = fmaf(wf1.y, xf1.y, sum);
                sum = fmaf(wf2.x, xf2.x, sum);
                sum = fmaf(wf2.y, xf2.y, sum);
                sum = fmaf(wf3.x, xf3.x, sum);
                sum = fmaf(wf3.y, xf3.y, sum);
                acc[t] = sum;
            }
        }
    }

    __shared__ float sh_red[8 * MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            float v = acc[t];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            }
            if (lane == 0) {
                sh_red[warp_id * MAX_T + t] = v;
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += sh_red[w * MAX_T + tid];
        }
        const __nv_bfloat16 out_val = __float2bfloat16(tot);
        if (out_row < num_v_heads) {
            a_out[static_cast<int64_t>(tid) * num_v_heads + out_row] = out_val;
        } else {
            b_out[static_cast<int64_t>(tid) * num_v_heads + (out_row - num_v_heads)] = out_val;
        }
    }
}

template <int MAX_T>
__global__ void __launch_bounds__(256, 2)
gdn_ab_proj_generic_kernel(
    const void* __restrict__ h_norm,
    const void* __restrict__ ab_weight,
    void* __restrict__ a_out,
    void* __restrict__ b_out,
    int n_tok,
    int hidden_dim,
    int num_v_heads,
    int x_dtype,
    int w_dtype) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t w_base = static_cast<int64_t>(out_row) * hidden_dim;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = tid; k < hidden_dim; k += 256) {
        const float wv = gdn_load_typed(ab_weight, w_base + k, w_dtype);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const float xv = gdn_load_typed(
                    h_norm, static_cast<int64_t>(t) * hidden_dim + k, x_dtype);
                acc[t] = fmaf(wv, xv, acc[t]);
            }
        }
    }

    __shared__ float sh_red[8 * MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            float v = acc[t];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            }
            if (lane == 0) {
                sh_red[warp_id * MAX_T + t] = v;
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += sh_red[w * MAX_T + tid];
        }
        if (out_row < num_v_heads) {
            gdn_store_typed(
                a_out, static_cast<int64_t>(tid) * num_v_heads + out_row, tot, x_dtype);
        } else {
            gdn_store_typed(
                b_out,
                static_cast<int64_t>(tid) * num_v_heads + (out_row - num_v_heads),
                tot,
                x_dtype);
        }
    }
}

std::vector<torch::Tensor> mate_cuda_gdn_ab_proj(
    torch::Tensor h_norm,
    torch::Tensor ab_weight,
    int64_t num_v_heads) {
    TORCH_CHECK(h_norm.is_cuda() && ab_weight.is_cuda(),
                "gdn_ab_proj inputs must be CUDA tensors");
    TORCH_CHECK(h_norm.dim() == 2 || h_norm.dim() == 3,
                "gdn_ab_proj expects h_norm of shape [N, D] or [B, M, D]");
    TORCH_CHECK(ab_weight.dim() == 2, "gdn_ab_proj expects ab_weight of shape [2*H, D]");
    const int64_t hidden_dim = h_norm.size(h_norm.dim() - 1);
    const int64_t out_rows = ab_weight.size(0);
    TORCH_CHECK(num_v_heads > 0 && out_rows == 2 * num_v_heads,
                "gdn_ab_proj requires ab_weight.size(0) == 2 * num_v_heads");
    TORCH_CHECK(ab_weight.size(1) == hidden_dim,
                "gdn_ab_proj hidden_dim mismatch between h_norm and ab_weight");

    c10::cuda::CUDAGuard device_guard(h_norm.device());
    auto x_c = h_norm.is_contiguous() ? h_norm : h_norm.contiguous();
    auto w_c = ab_weight.is_contiguous() ? ab_weight : ab_weight.contiguous();
    const int64_t n_tok = x_c.numel() / hidden_dim;
    TORCH_CHECK(n_tok >= 0 && n_tok <= 16, "gdn_ab_proj supports 0 <= N_tok <= 16");

    std::vector<int64_t> out_shape;
    if (h_norm.dim() == 3) {
        out_shape = {h_norm.size(0), h_norm.size(1), num_v_heads};
    } else {
        out_shape = {h_norm.size(0), num_v_heads};
    }
    auto a_out = torch::empty(out_shape, x_c.options());
    auto b_out = torch::empty(out_shape, x_c.options());
    if (n_tok == 0 || hidden_dim == 0) {
        return {a_out, b_out};
    }

    const dim3 grid(static_cast<unsigned int>(out_rows));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool bf16_vec =
        (x_c.scalar_type() == torch::kBFloat16) &&
        (w_c.scalar_type() == torch::kBFloat16) &&
        ((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15u) == 0u);

    if (bf16_vec) {
        const auto* x_p = reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr());
        const auto* w_p = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
        auto* a_p = reinterpret_cast<__nv_bfloat16*>(a_out.data_ptr());
        auto* b_p = reinterpret_cast<__nv_bfloat16*>(b_out.data_ptr());
        if (n_tok <= 4) {
            gdn_ab_proj_bf16_kernel<4><<<grid, 256, 0, stream>>>(
                x_p, w_p, a_p, b_p,
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads));
        } else if (n_tok <= 8) {
            gdn_ab_proj_bf16_kernel<8><<<grid, 256, 0, stream>>>(
                x_p, w_p, a_p, b_p,
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads));
        } else {
            gdn_ab_proj_bf16_kernel<16><<<grid, 256, 0, stream>>>(
                x_p, w_p, a_p, b_p,
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads));
        }
    } else {
        const int x_dt = gdn_dtype_to_code(x_c.scalar_type());
        const int w_dt = gdn_dtype_to_code(w_c.scalar_type());
        if (n_tok <= 4) {
            gdn_ab_proj_generic_kernel<4><<<grid, 256, 0, stream>>>(
                x_c.data_ptr(), w_c.data_ptr(), a_out.data_ptr(), b_out.data_ptr(),
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads), x_dt, w_dt);
        } else if (n_tok <= 8) {
            gdn_ab_proj_generic_kernel<8><<<grid, 256, 0, stream>>>(
                x_c.data_ptr(), w_c.data_ptr(), a_out.data_ptr(), b_out.data_ptr(),
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads), x_dt, w_dt);
        } else {
            gdn_ab_proj_generic_kernel<16><<<grid, 256, 0, stream>>>(
                x_c.data_ptr(), w_c.data_ptr(), a_out.data_ptr(), b_out.data_ptr(),
                static_cast<int>(n_tok), static_cast<int>(hidden_dim),
                static_cast<int>(num_v_heads), x_dt, w_dt);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {a_out, b_out};
}

// Single-kernel optional DH inverse-FWHT + residual add + RMSNorm (for final norm / BF16 head).
__global__ void __launch_bounds__(256, 2)
gdn_residual_rmsnorm_kernel(
    const void* __restrict__ x_ptr,
    const void* __restrict__ res_ptr,
    const void* __restrict__ w_ptr,
    const int8_t* __restrict__ dh_signs,
    void* __restrict__ pre_norm_out,
    void* __restrict__ normed_out,
    int hidden_dim,
    int x_dtype,
    int res_dtype,
    int w_dtype,
    int dh_sub,
    int has_pre_norm,
    float eps,
    float weight_offset) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    if (dh_signs != nullptr && (dh_sub == 64 || dh_sub == 128)) {
        for (int blk = warp_id * 128; blk < hidden_dim; blk += 1024) {
            const int c0 = blk + lane * 4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (c0 + 3 < hidden_dim) {
                v0 = gdn_load_typed(x_ptr, row_off + c0 + 0, x_dtype);
                v1 = gdn_load_typed(x_ptr, row_off + c0 + 1, x_dtype);
                v2 = gdn_load_typed(x_ptr, row_off + c0 + 2, x_dtype);
                v3 = gdn_load_typed(x_ptr, row_off + c0 + 3, x_dtype);
            }
            if (dh_sub == 64) {
                gdn_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            } else {
                gdn_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            }
            if (c0 + 3 < hidden_dim) {
                v0 *= static_cast<float>(dh_signs[c0 + 0]);
                v1 *= static_cast<float>(dh_signs[c0 + 1]);
                v2 *= static_cast<float>(dh_signs[c0 + 2]);
                v3 *= static_cast<float>(dh_signs[c0 + 3]);
                if (res_ptr != nullptr) {
                    v0 += gdn_load_typed(res_ptr, row_off + c0 + 0, res_dtype);
                    v1 += gdn_load_typed(res_ptr, row_off + c0 + 1, res_dtype);
                    v2 += gdn_load_typed(res_ptr, row_off + c0 + 2, res_dtype);
                    v3 += gdn_load_typed(res_ptr, row_off + c0 + 3, res_dtype);
                }
                gdn_store_typed(pre_norm_out, row_off + c0 + 0, v0, x_dtype);
                gdn_store_typed(pre_norm_out, row_off + c0 + 1, v1, x_dtype);
                gdn_store_typed(pre_norm_out, row_off + c0 + 2, v2, x_dtype);
                gdn_store_typed(pre_norm_out, row_off + c0 + 3, v3, x_dtype);
                sum_sq = fmaf(v0, v0, sum_sq);
                sum_sq = fmaf(v1, v1, sum_sq);
                sum_sq = fmaf(v2, v2, sum_sq);
                sum_sq = fmaf(v3, v3, sum_sq);
            }
        }
    } else {
        for (int c = tid; c < hidden_dim; c += 256) {
            float v = gdn_load_typed(x_ptr, row_off + c, x_dtype);
            if (res_ptr != nullptr) {
                v += gdn_load_typed(res_ptr, row_off + c, res_dtype);
                gdn_store_typed(pre_norm_out, row_off + c, v, x_dtype);
            }
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, d);
    }
    __shared__ float sh_sq[8];
    if (lane == 0) {
        sh_sq[warp_id] = sum_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3] +
                    sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
        sh_sq[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = sh_sq[0];
    const void* src_ptr = (has_pre_norm != 0) ? pre_norm_out : x_ptr;
    for (int c = tid; c < hidden_dim; c += 256) {
        const float v = gdn_load_typed(src_ptr, row_off + c, x_dtype);
        const float w = gdn_load_typed(w_ptr, c, w_dtype) + weight_offset;
        gdn_store_typed(normed_out, row_off + c, v * inv_rms * w, x_dtype);
    }
}

std::vector<torch::Tensor> mate_cuda_residual_rmsnorm(
    torch::Tensor x,
    c10::optional<torch::Tensor> residual_opt,
    torch::Tensor weight,
    double eps,
    double weight_offset,
    c10::optional<torch::Tensor> dh_out_signs_opt,
    int64_t dh_subspace_dim) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(),
                "mate_cuda_residual_rmsnorm requires CUDA tensors");
    TORCH_CHECK(x.dim() >= 1, "mate_cuda_residual_rmsnorm expects x.dim() >= 1");
    const int64_t hidden_dim = x.size(x.dim() - 1);
    TORCH_CHECK(hidden_dim > 0 && weight.numel() == hidden_dim,
                "mate_cuda_residual_rmsnorm weight numel must match x.size(-1)");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.is_contiguous() ? x : x.contiguous();
    auto w_c = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t n_rows = x_c.numel() / hidden_dim;

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype = 0;
    if (residual_opt.has_value() && residual_opt.value().defined()) {
        res_c = residual_opt.value().is_contiguous()
            ? residual_opt.value()
            : residual_opt.value().contiguous();
        TORCH_CHECK(res_c.is_cuda() && res_c.numel() == x_c.numel(),
                    "mate_cuda_residual_rmsnorm residual shape mismatch");
        res_ptr = res_c.data_ptr();
        res_dtype = gdn_dtype_to_code(res_c.scalar_type());
    }

    torch::Tensor dh_c;
    const int8_t* dh_ptr = nullptr;
    int dh_sub = 0;
    if (dh_out_signs_opt.has_value() && dh_out_signs_opt.value().defined()) {
        TORCH_CHECK(dh_subspace_dim == 64 || dh_subspace_dim == 128,
                    "mate_cuda_residual_rmsnorm dh_subspace_dim must be 64 or 128");
        TORCH_CHECK((hidden_dim % dh_subspace_dim) == 0,
                    "mate_cuda_residual_rmsnorm hidden_dim must be divisible by dh_subspace_dim");
        dh_c = dh_out_signs_opt.value().is_contiguous()
            ? dh_out_signs_opt.value()
            : dh_out_signs_opt.value().contiguous();
        TORCH_CHECK(dh_c.is_cuda() && dh_c.scalar_type() == torch::kInt8 &&
                    dh_c.numel() == hidden_dim,
                    "mate_cuda_residual_rmsnorm dh_out_signs must be int8 CUDA [D]");
        dh_ptr = dh_c.data_ptr<int8_t>();
        dh_sub = static_cast<int>(dh_subspace_dim);
    }

    auto normed_out = torch::empty_like(x_c);
    const bool has_pre_norm = (res_ptr != nullptr) || (dh_ptr != nullptr);
    auto pre_norm_out = has_pre_norm ? torch::empty_like(x_c) : x_c;
    if (n_rows == 0) {
        return {normed_out, pre_norm_out};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    gdn_residual_rmsnorm_kernel<<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
        x_c.data_ptr(),
        res_ptr,
        w_c.data_ptr(),
        dh_ptr,
        pre_norm_out.data_ptr(),
        normed_out.data_ptr(),
        static_cast<int>(hidden_dim),
        gdn_dtype_to_code(x_c.scalar_type()),
        res_dtype,
        gdn_dtype_to_code(w_c.scalar_type()),
        dh_sub,
        has_pre_norm ? 1 : 0,
        static_cast<float>(eps),
        static_cast<float>(weight_offset));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {normed_out, pre_norm_out};
}

void register_gdn_ops(pybind11::module_& m) {
    m.def("mate_cuda_gdn_ab_proj", &mate_cuda_gdn_ab_proj,
          "Fast warp-reduced GDN in_proj_ab GEMM writing contiguous a and b directly",
          pybind11::arg("h_norm"),
          pybind11::arg("ab_weight"),
          pybind11::arg("num_v_heads"));
    m.def("mate_cuda_residual_rmsnorm", &mate_cuda_residual_rmsnorm,
          "Fused 1-kernel optional DH inverse-FWHT + residual add + RMSNorm",
          pybind11::arg("x"),
          pybind11::arg("residual_opt") = c10::nullopt,
          pybind11::arg("weight"),
          pybind11::arg("eps") = 1e-6,
          pybind11::arg("weight_offset") = 0.0,
          pybind11::arg("dh_out_signs_opt") = c10::nullopt,
          pybind11::arg("dh_subspace_dim") = 0);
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
          "Single-pass TreeWY+Bole read-only tree-verify forward emitting FWHT-int8 outputs",
          pybind11::arg("qkv_tree"),
          pybind11::arg("z_tree"),
          pybind11::arg("a_tree"),
          pybind11::arg("b_tree"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state_ckpt"),
          pybind11::arg("state_row_scale_opt"),
          pybind11::arg("tape_qkv"),
          pybind11::arg("tape_a"),
          pybind11::arg("tape_b"),
          pybind11::arg("tape_len_t"),
          pybind11::arg("parent_idx_t"),
          pybind11::arg("out_signs"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("subspace_dim"),
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("append_tape_ab") = false);
    m.def("mate_cuda_spec_verify_and_advance", &mate_cuda_spec_verify_and_advance,
          "CUDA-Graph-safe device-side greedy/DICE verify and in-place state advance");
    m.def("mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8",
          &mate_cuda_conv1d_gdn_ab_decode_step_fwht_i8,
          "Fused ring-buffer conv1d + FWHT-rotated INT8 in_proj_ab + 128x128 GDN decode step + out_proj FWHT-INT8");
    m.def("mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8",
          &mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8,
          "Fused DoubleHadamard inverse-FWHT + ring-buffer conv1d + INT8 in_proj_ab + 128x128 GDN decode step + out_proj FWHT-INT8",
          pybind11::arg("qkv_raw"),
          pybind11::arg("conv_state"),
          pybind11::arg("conv_weight"),
          pybind11::arg("conv_bias"),
          pybind11::arg("pos_t"),
          pybind11::arg("z"),
          pybind11::arg("x_i8"),
          pybind11::arg("x_sc"),
          pybind11::arg("ab_w_rot_i8"),
          pybind11::arg("ab_row_sc"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state"),
          pybind11::arg("out_signs"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("ab_subspace_dim"),
          pybind11::arg("out_subspace_dim"),
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("qkv_dh_signs") = pybind11::none(),
          pybind11::arg("dh_subspace_dim") = 0);
    m.def("mate_cuda_gdn_decode_step_h2fp8", &mate_cuda_gdn_decode_step_h2fp8,
          "Single-token H2-FP8 + PACE GDN decode step (state_mode=2)",
          pybind11::arg("qkv"),
          pybind11::arg("z"),
          pybind11::arg("a"),
          pybind11::arg("b"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state_fp8"),
          pybind11::arg("state_row_scale"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("pace_clip_alpha") = 0.0,
          pybind11::arg("use_sr") = false);
    m.def("mate_cuda_gdn_treewy_verify", &mate_cuda_gdn_treewy_verify,
          "Single-pass closed-form TreeWY+Bole GDN tree verifier (N <= 32, optional path commit)",
          pybind11::arg("qkv_tree"),
          pybind11::arg("z_tree"),
          pybind11::arg("a_tree"),
          pybind11::arg("b_tree"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state_ckpt"),
          pybind11::arg("state_row_scale_opt") = c10::nullopt,
          pybind11::arg("tape_qkv_opt") = c10::nullopt,
          pybind11::arg("tape_a_opt") = c10::nullopt,
          pybind11::arg("tape_b_opt") = c10::nullopt,
          pybind11::arg("tape_len_t_opt") = c10::nullopt,
          pybind11::arg("parent_idx_t"),
          pybind11::arg("accept_path_opt") = c10::nullopt,
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("state_mode") = -1,
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("pace_clip_alpha") = 0.0);
    m.def("mate_cuda_gdn_bole_tree_verify", &mate_cuda_gdn_bole_tree_verify,
          "Bole value-tiled finite-Neumann GDN tree/forest verifier (N_tree <= 64, b_v=32)",
          pybind11::arg("qkv_forest"),
          pybind11::arg("z_forest"),
          pybind11::arg("a_forest"),
          pybind11::arg("b_forest"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state_ckpt"),
          pybind11::arg("state_row_scale_opt") = c10::nullopt,
          pybind11::arg("tape_qkv_opt") = c10::nullopt,
          pybind11::arg("tape_a_opt") = c10::nullopt,
          pybind11::arg("tape_b_opt") = c10::nullopt,
          pybind11::arg("tape_len_t_opt") = c10::nullopt,
          pybind11::arg("parent_idx_t"),
          pybind11::arg("cu_req_nodes_opt") = c10::nullopt,
          pybind11::arg("accept_path_opt") = c10::nullopt,
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("state_mode") = -1,
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("pace_clip_alpha") = 0.0,
          pybind11::arg("neumann_max_depth") = 8);
    m.def("mate_cuda_gdn_treewy_commit", &mate_cuda_gdn_treewy_commit_impl,
          "In-place commit of accepted TreeWY path to GDN state",
          pybind11::arg("qkv_tree"),
          pybind11::arg("a_tree"),
          pybind11::arg("b_tree"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("state"),
          pybind11::arg("state_row_scale_opt") = c10::nullopt,
          pybind11::arg("accept_path_t"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("state_mode") = -1,
          pybind11::arg("pace_clip_alpha") = 0.0,
          pybind11::arg("pos_base") = 0);
    m.def("mate_cuda_gdn_treewy_commit_batched", &mate_cuda_gdn_treewy_commit_batched_impl,
          "Batched all-layers in-place GDN 128x128 state + alias-safe Conv1D commit",
          pybind11::arg("qkv_ptrs"),
          pybind11::arg("a_ptrs"),
          pybind11::arg("b_ptrs"),
          pybind11::arg("alog_ptrs"),
          pybind11::arg("dt_ptrs"),
          pybind11::arg("state_ptrs"),
          pybind11::arg("scale_ptrs_opt") = c10::nullopt,
          pybind11::arg("accept_path_t"),
          pybind11::arg("conv_ckpt_ptrs_opt") = c10::nullopt,
          pybind11::arg("tape_raw_ptrs_opt") = c10::nullopt,
          pybind11::arg("conv_idx_opt") = c10::nullopt,
          pybind11::arg("m_tok"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("qkv_dim"),
          pybind11::arg("conv_kernel_size"),
          pybind11::arg("state_mode"),
          pybind11::arg("qkv_dtype"),
          pybind11::arg("a_dtype"),
          pybind11::arg("b_dtype"),
          pybind11::arg("alog_dtype"),
          pybind11::arg("dt_dtype"),
          pybind11::arg("scale_dtype") = 0,
          pybind11::arg("conv_dtype") = 2,
          pybind11::arg("pace_clip_alpha") = 0.0,
          pybind11::arg("pos_base") = 0,
          pybind11::arg("n_keep_dev") = c10::nullopt);
    m.def("mate_cuda_gdn_dual_commit_fp32_to_fp8", &mate_cuda_gdn_dual_commit_fp32_to_fp8,
          "ReplaySSM dual-precision commit to FP32 master + H2-FP8 read shadow refresh",
          pybind11::arg("qkv_tree"),
          pybind11::arg("a_tree"),
          pybind11::arg("b_tree"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("state_fp32_master"),
          pybind11::arg("state_fp8_shadow"),
          pybind11::arg("state_row_scale"),
          pybind11::arg("accept_path_t"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("pace_clip_alpha") = 0.0,
          pybind11::arg("pos_base") = 0);
    m.def("mate_cuda_gdn_flashqla_prefill_chunk", &mate_cuda_gdn_flashqla_prefill_chunk,
          "FlashQLA chunked GDN prefill hook with FP32 state accumulation",
          pybind11::arg("q_chunk"),
          pybind11::arg("k_chunk"),
          pybind11::arg("v_chunk"),
          pybind11::arg("g_chunk"),
          pybind11::arg("beta_chunk"),
          pybind11::arg("state_fp32"));
    m.def("mate_cuda_conv1d_ring_verify_rollback", &mate_cuda_conv1d_ring_verify_rollback,
          "O(1) rollback dilated conv1d ring-buffer verify over chains or trees with optional corrx0",
          pybind11::arg("x_spec"),
          pybind11::arg("ring_state"),
          pybind11::arg("ring_pos_t"),
          pybind11::arg("weight"),
          pybind11::arg("bias") = c10::nullopt,
          pybind11::arg("parent_idx_opt") = c10::nullopt,
          pybind11::arg("accept_len_opt") = c10::nullopt,
          pybind11::arg("accept_path_opt") = c10::nullopt,
          pybind11::arg("dilation") = 1,
          pybind11::arg("apply_silu") = true,
          pybind11::arg("tape_raw_opt") = c10::nullopt,
          pybind11::arg("tape_len_opt") = c10::nullopt,
          pybind11::arg("write_tape_qkv_opt") = c10::nullopt,
          pybind11::arg("append_tape_raw") = false);
    m.def("mate_cuda_conv1d_ring_commit", &mate_cuda_conv1d_ring_commit,
          "Selective O(1)-rollback commit of accepted tokens to dilated conv1d ring buffer",
          pybind11::arg("x_spec"),
          pybind11::arg("ring_state"),
          pybind11::arg("ring_pos_t"),
          pybind11::arg("accept_len_t"),
          pybind11::arg("accept_path_opt") = c10::nullopt);
    m.def("mate_cuda_gdn_deltalog_append", &mate_cuda_gdn_deltalog_append,
          "DeltaLog deferred GDN decode append step (read-only base state, silu or sigmoid gate)",
          pybind11::arg("qkv"),
          pybind11::arg("z"),
          pybind11::arg("a"),
          pybind11::arg("b"),
          pybind11::arg("A_log"),
          pybind11::arg("dt_bias"),
          pybind11::arg("norm_w"),
          pybind11::arg("state_base"),
          pybind11::arg("log_k"),
          pybind11::arg("log_delta"),
          pybind11::arg("log_g"),
          pybind11::arg("log_cursor"),
          pybind11::arg("num_k_heads"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"),
          pybind11::arg("norm_eps") = 1e-6,
          pybind11::arg("use_sigmoid_gate") = false);
    m.def("mate_cuda_gdn_deltalog_merge", &mate_cuda_gdn_deltalog_merge,
          "DeltaLog batched rank-M merge into base GDN state with isfinite/decay clamping",
          pybind11::arg("state_base"),
          pybind11::arg("log_k"),
          pybind11::arg("log_delta"),
          pybind11::arg("log_g"),
          pybind11::arg("log_cursor"),
          pybind11::arg("num_v_heads"),
          pybind11::arg("head_k_dim"),
          pybind11::arg("head_v_dim"));
    m.def("mate_cuda_gdn_set_l2_persistence", &mate_cuda_gdn_set_l2_persistence,
          "Pin GDN base state window in persisting L2 cache on the active CUDA stream",
          pybind11::arg("state"),
          pybind11::arg("hit_ratio") = 1.0);
    m.def("mate_cuda_gdn_reset_l2_persistence", &mate_cuda_gdn_reset_l2_persistence,
          "Reset persisting L2 cache access policy window on the active CUDA stream");
}

}  // namespace mate_gdn

