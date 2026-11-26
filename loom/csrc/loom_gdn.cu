// CUDA-Graph-safe Gated DeltaNet single-token decode kernels for hybrid architectures
// (e.g., Qwen3.5 / Qwen3.8 linear_attention layers).
// Separate compilation unit for parallel ninja builds.

#include "loom_gdn.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace loom_gdn {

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
    float* __restrict__ state,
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
    float norm_eps) {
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
    float* __restrict__ s_head = state + s_head_off;

    const int64_t v_off =
        qkv_base + key_dim * 2 + static_cast<int64_t>(hv) * head_v_dim + tid;
    const int64_t z_off =
        static_cast<int64_t>(bs) * val_dim + static_cast<int64_t>(hv) * head_v_dim + tid;

    const float v_j = (tid < head_v_dim) ? gdn_load_typed(qkv, v_off, qkv_dtype) : 0.0f;

    float kv_mem = 0.0f;
    if (tid < head_v_dim) {
        for (int i = 0; i < head_k_dim; ++i) {
            const float s_ij = s_head[i * head_v_dim + tid] * decay;
            kv_mem = fmaf(s_ij, sh_k[i], kv_mem);
        }
    }

    const float delta_j = (v_j - kv_mem) * beta;

    float out_j = 0.0f;
    if (tid < head_v_dim) {
        for (int i = 0; i < head_k_dim; ++i) {
            const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
            const float s_new = fmaf(s_head[pos], decay, sh_k[i] * delta_j);
            s_head[pos] = s_new;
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
// disjoint columns per CTA (512 / S_SPLITS threads = 16 row-groups x (COL_CHUNK/4) float4s).
// Each thread streams 8 coalesced float4s into s_reg[8] (32 regs), updates S in-place once,
// and when S_SPLITS > 1 hands off partial out[col] via L2-coherent static scratch so the
// last finishing split applies RMSNormGated + optional out_proj signs + FWHT + INT8 quant.
template <bool FUSE_CONV1D, int S_SPLITS>
__global__ void __launch_bounds__(512 / S_SPLITS, S_SPLITS)
gdn_decode_step_128_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    float* __restrict__ state,
    void* __restrict__ out,
    const int8_t* __restrict__ out_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    void* __restrict__ conv_state,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    const void* __restrict__ pos_ptr,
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
    int pos_is_i64) {
    static constexpr int COL_CHUNK = 128 / S_SPLITS;
    static constexpr int COL_F4 = COL_CHUNK / 4;
    static constexpr int ROW_GROUPS = 16;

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

    int write_slot = 0;
    if constexpr (FUSE_CONV1D) {
        if (tid < 128) {
            int64_t pos = pos_is_i64
                ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
            write_slot = static_cast<int>(pos % conv_kernel_size);
            if (write_slot < 0) {
                write_slot += conv_kernel_size;
            }
        }
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_buf[ROW_GROUPS * COL_CHUNK];
    __shared__ float sh_delta[128];
    __shared__ float sh_reduce[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ int sh_is_last;

    // 1. Load & L2-normalize q and k using tid < 128 (4 full warps).
    // Ring-buffer conv1d reads only slots != write_slot; only (hv % kv_repeat == 0 && split_id == 0)
    // writes conv_state[write_slot] for Q/K, making multi-CTA conv1d strictly race-free.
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
    __syncthreads();
    if (tid == 0) {
        const float tot_q = sh_reduce[0] + sh_reduce[1] + sh_reduce[2] + sh_reduce[3];
        const float tot_k = sh_reduce[4] + sh_reduce[5] + sh_reduce[6] + sh_reduce[7];
        sh_reduce[0] = rsqrtf(tot_q + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(128)
        sh_reduce[1] = rsqrtf(tot_k + 1e-6f);
        const float a_val = gdn_load_typed(a_in, head_slot, a_dtype);
        const float b_val = gdn_load_typed(b_in, head_slot, b_dtype);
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

    // 2. Single-pass coalesced float4 read of S[hv, 128, col_base : col_base + COL_CHUNK].
    const int64_t s_head_off = head_slot * static_cast<int64_t>(128 * 128);
    float* __restrict__ s_head = state + s_head_off;

    const int rg = tid / COL_F4;          // 0..15
    const int c4 = tid & (COL_F4 - 1);    // 0..COL_F4-1
    const int col_base = split_id * COL_CHUNK;
    const int col_local4 = c4 * 4;
    const int col_global4 = col_base + col_local4;
    const int row0 = rg * 8;

    float4 s_reg[8];
    float pkv0 = 0.0f, pkv1 = 0.0f, pkv2 = 0.0f, pkv3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = row0 + r;
        float4 sv = *reinterpret_cast<const float4*>(s_head + i * 128 + col_global4);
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
    *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local4) =
        make_float4(pkv0, pkv1, pkv2, pkv3);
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

    // 4. Rank-1 state update, coalesced float4 writeback, and partial out accumulation.
    const float4 d4 = *reinterpret_cast<const float4*>(sh_delta + col_local4);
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
        *reinterpret_cast<float4*>(s_head + i * 128 + col_global4) = sv;
        pout0 = fmaf(sv.x, qi, pout0);
        pout1 = fmaf(sv.y, qi, pout1);
        pout2 = fmaf(sv.z, qi, pout2);
        pout3 = fmaf(sv.w, qi, pout3);
    }
    *reinterpret_cast<float4*>(sh_buf + rg * COL_CHUNK + col_local4) =
        make_float4(pout0, pout1, pout2, pout3);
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
// Loads state[bs, hv, 128, 128] into s_reg[32] ONCE at kernel entry, loops over
// t = 0..seq_m-1 keeping s_reg[32] entirely in registers, and writes back ONCE at exit.
__global__ void gdn_prefill_chunk_128_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ z,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    float* __restrict__ state,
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
    float* __restrict__ s_head = state + s_head_off;

    float s_reg[32];
    const int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = s_head[(row0 + r) * 128 + col];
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
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_head[(row0 + r) * 128 + col] = s_reg[r];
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
    float* __restrict__ state,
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
    float norm_eps) {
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
    float* __restrict__ s_head = state + s_head_off;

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
                const float s_ij = s_head[static_cast<int64_t>(i) * head_v_dim + tid] * decay;
                kv_mem = fmaf(s_ij, sh_k[i], kv_mem);
            }
        }

        const float delta_j = (v_j - kv_mem) * beta;

        float out_j = 0.0f;
        if (tid < head_v_dim) {
            for (int i = 0; i < head_k_dim; ++i) {
                const int64_t pos = static_cast<int64_t>(i) * head_v_dim + tid;
                const float s_new = fmaf(s_head[pos], decay, sh_k[i] * delta_j);
                s_head[pos] = s_new;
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

torch::Tensor loom_cuda_causal_conv1d_update(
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
    if (eff_sm >= 100 && head_slots * 4 <= eff_sm * 2) {
        return 4;
    }
    if (head_slots < eff_sm) {
        return 2;
    }
    return 1;
}

template <bool FUSE_CONV1D>
static void dispatch_gdn_decode_step_128(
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
    float* state,
    void* out,
    const int8_t* out_signs,
    int8_t* out_i8,
    float* out_sc,
    void* conv_state,
    const void* conv_weight,
    const void* conv_bias,
    const void* pos_ptr,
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
    int pos_is_i64) {
    if (splits == 4) {
        const dim3 grid(static_cast<unsigned int>(num_v_heads * 4),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, 4><<<grid, 128, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64);
    } else if (splits == 2) {
        const dim3 grid(static_cast<unsigned int>(num_v_heads * 2),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, 2><<<grid, 256, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_v_heads),
                        static_cast<unsigned int>(batch_sz));
        gdn_decode_step_128_kernel<FUSE_CONV1D, 1><<<grid, 512, 0, stream>>>(
            qkv, z, a_in, b_in, A_log, dt_bias, norm_w, state, out,
            out_signs, out_i8, out_sc, conv_state, conv_weight, conv_bias, pos_ptr,
            num_k_heads, static_cast<int>(num_v_heads),
            qkv_dtype, z_dtype, a_dtype, b_dtype, alog_dtype, dt_dtype, nw_dtype,
            norm_eps, out_sub64, conv_kernel_size, conv_st_dtype, conv_w_dtype,
            conv_bias_dtype, pos_is_i64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor loom_cuda_gdn_decode_step(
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
    TORCH_CHECK(state.scalar_type() == torch::kFloat32 && state.is_contiguous(),
                "state must be contiguous float32 [B, H_v, D_k, D_v]");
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
        dispatch_gdn_decode_step_128<false>(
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
            state.data_ptr<float>(),
            out.data_ptr(),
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
        state.data_ptr<float>(),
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
        static_cast<float>(norm_eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor loom_cuda_gdn_prefill_chunk(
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
    TORCH_CHECK(state.dim() == 4 && state.scalar_type() == torch::kFloat32 && state.is_contiguous(),
                "state must be contiguous float32 [B, H_v, D_k, D_v]");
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
        gdn_prefill_chunk_128_kernel<<<grid, 512, 0, stream>>>(
            qkv_c.data_ptr(),
            z_c.data_ptr(),
            a_c.data_ptr(),
            b_c.data_ptr(),
            alog_c.data_ptr(),
            dt_c.data_ptr(),
            nw_c.data_ptr(),
            state.data_ptr<float>(),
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
        state.data_ptr<float>(),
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
        static_cast<float>(norm_eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> loom_cuda_gdn_decode_step_fwht_i8(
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
    TORCH_CHECK(state.scalar_type() == torch::kFloat32 && state.is_contiguous(),
                "state must be contiguous float32 [B, H_v, D_k, D_v]");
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

    dispatch_gdn_decode_step_128<false>(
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
        state.data_ptr<float>(),
        nullptr,
        signs_c.data_ptr<int8_t>(),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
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
        0);
    return {out_i8, out_sc};
}

std::vector<torch::Tensor> loom_cuda_conv1d_gdn_decode_step_fwht_i8(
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
    TORCH_CHECK(state.dim() == 4 && state.scalar_type() == torch::kFloat32 && state.is_contiguous(),
                "state must be contiguous float32 [B, H_v, D_k, D_v]");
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

    dispatch_gdn_decode_step_128<true>(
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
        state.data_ptr<float>(),
        nullptr,
        signs_c.data_ptr<int8_t>(),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        conv_state.data_ptr(),
        cw_c.data_ptr(),
        cb_ptr,
        pos_c.data_ptr(),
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
        (pos_c.scalar_type() == torch::kInt64) ? 1 : 0);
    return {out_i8, out_sc};
}

torch::Tensor loom_cuda_bf16_skinny_gemv(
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

void register_gdn_ops(pybind11::module_& m) {
    (void)m;
}

}  // namespace loom_gdn
