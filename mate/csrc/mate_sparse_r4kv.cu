// Sparse QSA HyTopK, Block-Sparse R4KV, Hy4-Flash MLA IndexPool, and DeepSeek-V4.1 CSA2 FP4 MLA kernels.
// Targets sm_89 (Ada) and sm_120a (Blackwell) with zero local stack spills (STACK == 0)
// and CUDA-Graph-safe zero-host-sync execution.

#include "mate_sparse_r4kv.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace mate_sparse_kv {

namespace {

constexpr int SPARSE_ATTN_THREADS = 128;
constexpr int SPARSE_TOPK_THREADS = 256;
constexpr int SPARSE_MAX_ROPE_DIM = 128;
constexpr int MLA_SPLITK_MAX_SPLITS = 32;
constexpr float SPARSE_LOG2E = 1.44269504088896340736f;
constexpr float SPARSE_VSKIP_LOG2 = -16.591f;  // -11.5 * log2(e)

struct MlaSplitKScratch {
    torch::Tensor partial_o;
    torch::Tensor partial_m;
    torch::Tensor partial_l;
};

static inline bool sparse_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) &&
           (cap != cudaStreamCaptureStatusNone);
}

static inline torch::Tensor sparse_get_cached_scores_buf(
    const torch::Device& dev,
    int64_t batch_size,
    int64_t m_q,
    int64_t n_blk_cap,
    cudaStream_t stream) {
    static std::mutex mu;
    static std::unordered_map<int, torch::Tensor> cache;
    const int64_t needed = batch_size * m_q * n_blk_cap;
    const int dev_idx = dev.index();
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(dev_idx);
        if (it != cache.end() && it->second.numel() >= needed) {
            return it->second.slice(0, 0, needed).view({batch_size, m_q, n_blk_cap});
        }
    }
    auto fresh = torch::empty(
        {needed}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (!sparse_stream_is_capturing(stream)) {
        std::lock_guard<std::mutex> lock(mu);
        cache[dev_idx] = fresh;
    }
    return fresh.view({batch_size, m_q, n_blk_cap});
}

static inline void sparse_get_cached_mla_splitk_scratch(
    const torch::Device& dev,
    int64_t total_rows,
    int64_t num_splits,
    int64_t d_c,
    cudaStream_t stream,
    torch::Tensor& partial_o,
    torch::Tensor& partial_m,
    torch::Tensor& partial_l) {
    static std::mutex mu;
    static std::unordered_map<int, MlaSplitKScratch> cache;
    const int64_t ml_needed = total_rows * num_splits;
    const int64_t o_needed = ml_needed * d_c;
    const int dev_idx = dev.index();
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(dev_idx);
        if (it != cache.end() &&
            it->second.partial_o.numel() >= o_needed &&
            it->second.partial_m.numel() >= ml_needed &&
            it->second.partial_l.numel() >= ml_needed) {
            partial_o = it->second.partial_o;
            partial_m = it->second.partial_m;
            partial_l = it->second.partial_l;
            return;
        }
    }
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    partial_o = torch::empty({o_needed}, opts);
    partial_m = torch::empty({ml_needed}, opts);
    partial_l = torch::empty({ml_needed}, opts);
    if (!sparse_stream_is_capturing(stream)) {
        std::lock_guard<std::mutex> lock(mu);
        cache[dev_idx] = MlaSplitKScratch{partial_o, partial_m, partial_l};
    }
}

__device__ __forceinline__ float fp4_e2m1_dequant_alu(uint32_t nib) {
    const uint32_t sign = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t exp = mag >> 1;
    const uint32_t mant = mag & 1u;
    const uint32_t bits = (exp == 0u)
        ? (mant ? 0x3F000000u : 0u)
        : (((126u + exp) << 23) | (mant << 22));
    return __uint_as_float(bits | sign);
}

static inline int sparse_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline int sparse_padded_dim(int64_t dim) {
    int p = 64;
    while (p < dim && p < 512) {
        p <<= 1;
    }
    TORCH_CHECK(dim > 0 && dim <= 512, "dim must be in [1, 512], got ", dim);
    return p;
}

__device__ __forceinline__ float sparse_load_f32(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void sparse_store_f32(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ int64_t sparse_read_int(
    const void* __restrict__ ptr, int64_t idx, int is_i64) {
    if (is_i64) {
        return reinterpret_cast<const int64_t*>(ptr)[idx];
    }
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ uint8_t sparse_ldg_u8(const uint8_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t sparse_ldg_u16(const uint16_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t sparse_ldg_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 sparse_ldg_u2(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ __half sparse_ldg_half(const __half* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ __half2 sparse_ldg_half2(const __half2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// FA-4 FMA-emulated exp2 on Blackwell sm_120a avoids the SFU pipe bottleneck.
// Overridable at compile time via -DMATE_USE_FMA_EXP2=0/1.
#ifndef MATE_SPARSE_SM120A_FMA_EXP2
#if defined(MATE_USE_FMA_EXP2)
#define MATE_SPARSE_SM120A_FMA_EXP2 MATE_USE_FMA_EXP2
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(MATE_ARCH_SM120A))
#define MATE_SPARSE_SM120A_FMA_EXP2 1
#else
#define MATE_SPARSE_SM120A_FMA_EXP2 0
#endif
#endif

__device__ __forceinline__ float sparse_fast_exp2f(float x) {
    const float xc = fminf(fmaxf(x, -126.0f), 127.0f);
#if MATE_SPARSE_SM120A_FMA_EXP2 || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    // Degree-5 minimax Horner FMA polynomial for 2^f on [0, 1) (< 1.5e-7 rel err).
    const float nf = floorf(xc);
    const float f = xc - nf;
    const int n = static_cast<int>(nf);
    float p = fmaf(1.8775767e-3f, f, 8.9893397e-3f);
    p = fmaf(p, f, 5.5826318e-2f);
    p = fmaf(p, f, 2.4015361e-1f);
    p = fmaf(p, f, 6.9315308e-1f);
    p = fmaf(p, f, 1.0f);
    const float pow2n = __uint_as_float(static_cast<uint32_t>(n + 127) << 23);
    return pow2n * p;
#else
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(xc));
    return res;
#endif
}

__device__ __forceinline__ float sparse_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + sparse_fast_exp2f(-x * SPARSE_LOG2E));
}

__device__ __forceinline__ uint32_t sparse_float_to_ordered_u32(float f) {
    if (isnan(f)) {
        f = -INFINITY;
    } else if (f == 0.0f) {
        f = 0.0f;
    }
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint32_t fp4_e2m1_quantize_nibble(float x) {
    const float ax = fabsf(x);
    uint32_t mag;
    if (ax < 0.25f) {
        return 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax < 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax < 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax < 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    return sign | mag;
}

// Orthonormal FWHT matching mate_r4kv.cu verbatim (block-diagonal diag(H_256, H_256) for dim=512).
template <int MAX_DELTA>
__device__ __forceinline__ void sparse_fwht_warp_4(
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

__device__ __forceinline__ void sparse_fwht_warp_8(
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

    constexpr float INV_SQRT_256 = 0.0625f;
    v0 *= INV_SQRT_256; v1 *= INV_SQRT_256; v2 *= INV_SQRT_256; v3 *= INV_SQRT_256;
    v4 *= INV_SQRT_256; v5 *= INV_SQRT_256; v6 *= INV_SQRT_256; v7 *= INV_SQRT_256;
}

__device__ __forceinline__ void sparse_warp_fwht_smem(
    float* __restrict__ vec_smem, int dim, int lane) {
    if (dim == 64) {
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        }
        sparse_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
        if (active) {
            reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        sparse_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
    } else if (dim == 256) {
        float4* f4 = reinterpret_cast<float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        sparse_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    } else {
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            float4* f4 = reinterpret_cast<float4*>(vec_smem + half_idx * 256);
            const float4 r0 = f4[lane * 2 + 0];
            const float4 r1 = f4[lane * 2 + 1];
            float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
            float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
            sparse_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
            f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1A: QSA HyTopK 4Q/1K block summary scoring
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
qsa_hytopk_score_kernel(
    const void* __restrict__ q_idx,
    const void* __restrict__ k_blk_summary,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ idx_weights,
    float* __restrict__ scores_out,
    int batch_size,
    int m_q,
    int h_idx_q,
    int h_idx_k,
    int d_idx,
    int n_blk_cap,
    int k_batch_stride,
    int seq_len_count,
    int seq_is_i64,
    int page_size,
    int q_dtype,
    int k_dtype,
    int w_dtype,
    int w_mode,
    float idx_scale,
    int relu_scores,
    int use_q_smem) {
    extern __shared__ float smem_q[];

    const int tid = static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane8 = tid & 7;
    const int sub_blk = tid >> 3;
    const int blk_id = static_cast<int>(blockIdx.x) * 16 + sub_blk;

    const int q_elems = h_idx_q * d_idx;
    const int64_t q_base = (static_cast<int64_t>(b) * m_q + m) * q_elems;

    if (use_q_smem) {
        for (int i = tid; i < q_elems; i += blockDim.x) {
            smem_q[i] = sparse_load_f32(q_idx, q_base + i, q_dtype);
        }
        __syncthreads();
    }

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int64_t seq_len = sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64);
    const int num_valid = static_cast<int>(
        (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0);
    const int valid_cap = (num_valid < n_blk_cap) ? num_valid : n_blk_cap;
    const bool blk_valid = (blk_id < valid_cap);

    const int gqa_idx = h_idx_q / h_idx_k;
    const int k_b = (k_batch_stride > 0) ? b : 0;
    const int64_t k_blk_base = (static_cast<int64_t>(k_b) * n_blk_cap + blk_id) * (h_idx_k * d_idx);

    float total_score = 0.0f;
    for (int hq = 0; hq < h_idx_q; ++hq) {
        const int hk = hq / gqa_idx;
        float partial = 0.0f;
        if (blk_valid) {
            const int64_t k_head_base = k_blk_base + static_cast<int64_t>(hk) * d_idx;
            const int q_head_off = hq * d_idx;
            for (int d = lane8; d < d_idx; d += 8) {
                const float qv = use_q_smem
                    ? smem_q[q_head_off + d]
                    : sparse_load_f32(q_idx, q_base + q_head_off + d, q_dtype);
                const float kv = sparse_load_f32(k_blk_summary, k_head_base + d, k_dtype);
                partial = fmaf(qv, kv, partial);
            }
        }
        // All 32 warp lanes execute butterfly reduction within 8-lane sub-groups.
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 4);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 2);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 1);

        if (lane8 == 0 && blk_valid) {
            float sc = partial * idx_scale;
            if (relu_scores) {
                sc = fmaxf(sc, 0.0f);
            }
            float w = 1.0f;
            if (w_mode == 1) {
                w = sparse_load_f32(idx_weights, hq, w_dtype);
            } else if (w_mode == 2) {
                w = sparse_load_f32(
                    idx_weights, (static_cast<int64_t>(b) * m_q + m) * h_idx_q + hq, w_dtype);
            }
            total_score = fmaf(w, sc, total_score);
        }
    }

    if (lane8 == 0 && blk_id < n_blk_cap) {
        const int64_t out_off = (static_cast<int64_t>(b) * m_q + m) * n_blk_cap + blk_id;
        scores_out[out_off] = blk_valid ? total_score : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Hy4-Flash / CSA2 MLA IndexPool block summary scoring
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
mla_indexpool_score_kernel(
    const void* __restrict__ q_idx,
    const void* __restrict__ k_pool_summary,
    const void* __restrict__ q_pe_idx,
    const void* __restrict__ k_pe_summary,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ idx_weights,
    float* __restrict__ scores_out,
    int batch_size,
    int m_q,
    int h_idx,
    int d_pool,
    int d_rope,
    int n_blk_cap,
    int k_batch_stride,
    int kpe_batch_stride,
    int seq_len_count,
    int seq_is_i64,
    int page_size,
    int q_dtype,
    int k_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int w_dtype,
    int w_mode,
    int has_pe,
    float idx_scale,
    int relu_scores) {
    const int tid = static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane8 = tid & 7;
    const int sub_blk = tid >> 3;
    const int blk_id = static_cast<int>(blockIdx.x) * 16 + sub_blk;

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int64_t seq_len = sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64);
    const int num_valid = static_cast<int>(
        (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0);
    const int valid_cap = (num_valid < n_blk_cap) ? num_valid : n_blk_cap;
    const bool blk_valid = (blk_id < valid_cap);

    const int k_b = (k_batch_stride > 0) ? b : 0;
    const int kpe_b = (kpe_batch_stride > 0) ? b : 0;
    const int64_t k_base = (static_cast<int64_t>(k_b) * n_blk_cap + blk_id) * d_pool;
    const int64_t kpe_base = (static_cast<int64_t>(kpe_b) * n_blk_cap + blk_id) * d_rope;
    const int64_t q_row_base = (static_cast<int64_t>(b) * m_q + m) * h_idx * d_pool;
    const int64_t qpe_row_base = (static_cast<int64_t>(b) * m_q + m) * h_idx * d_rope;

    float total_score = 0.0f;
    for (int h = 0; h < h_idx; ++h) {
        float partial = 0.0f;
        if (blk_valid) {
            const int64_t qh_base = q_row_base + static_cast<int64_t>(h) * d_pool;
            for (int d = lane8; d < d_pool; d += 8) {
                const float qv = sparse_load_f32(q_idx, qh_base + d, q_dtype);
                const float kv = sparse_load_f32(k_pool_summary, k_base + d, k_dtype);
                partial = fmaf(qv, kv, partial);
            }
            if (has_pe) {
                const int64_t qpeh_base = qpe_row_base + static_cast<int64_t>(h) * d_rope;
                for (int d = lane8; d < d_rope; d += 8) {
                    const float qv = sparse_load_f32(q_pe_idx, qpeh_base + d, qpe_dtype);
                    const float kv = sparse_load_f32(k_pe_summary, kpe_base + d, kpe_dtype);
                    partial = fmaf(qv, kv, partial);
                }
            }
        }
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 4);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 2);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 1);

        if (lane8 == 0 && blk_valid) {
            float sc = partial * idx_scale;
            if (relu_scores) {
                sc = fmaxf(sc, 0.0f);
            }
            float w = 1.0f;
            if (w_mode == 1) {
                w = sparse_load_f32(idx_weights, h, w_dtype);
            } else if (w_mode == 2) {
                w = sparse_load_f32(
                    idx_weights, (static_cast<int64_t>(b) * m_q + m) * h_idx + h, w_dtype);
            }
            total_score = fmaf(w, sc, total_score);
        }
    }

    if (lane8 == 0 && blk_id < n_blk_cap) {
        const int64_t out_off = (static_cast<int64_t>(b) * m_q + m) * n_blk_cap + blk_id;
        scores_out[out_off] = blk_valid ? total_score : -INFINITY;
    }
}

// Register-resident IndexPool scorer (1 warp/block = 4 blocks/CTA):
// Loads k_pool_summary (and k_pe_summary) ONCE per block into registers and stages
// q_idx[h, :] in SMEM once per CTA per head instead of re-reading k_pool_summary h_idx times.
template <int D_POOL_PAD>
__global__ void __launch_bounds__(128, 4)
mla_indexpool_score_reg_kernel(
    const void* __restrict__ q_idx,
    const void* __restrict__ k_pool_summary,
    const void* __restrict__ q_pe_idx,
    const void* __restrict__ k_pe_summary,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ idx_weights,
    float* __restrict__ scores_out,
    int batch_size,
    int m_q,
    int h_idx,
    int d_pool,
    int d_rope,
    int n_blk_cap,
    int k_batch_stride,
    int kpe_batch_stride,
    int seq_len_count,
    int seq_is_i64,
    int page_size,
    int q_dtype,
    int k_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int w_dtype,
    int w_mode,
    int has_pe,
    float idx_scale,
    int relu_scores) {
    constexpr int N_K = D_POOL_PAD / 32;
    constexpr int N_R = SPARSE_MAX_ROPE_DIM / 32;

    __shared__ float sh_q[D_POOL_PAD];
    __shared__ float sh_qpe[SPARSE_MAX_ROPE_DIM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int blk_id = static_cast<int>(blockIdx.x) * 4 + warp_id;

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int64_t seq_len = sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64);
    const int num_valid = static_cast<int>(
        (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0);
    const int valid_cap = (num_valid < n_blk_cap) ? num_valid : n_blk_cap;
    const bool blk_valid = (blk_id < valid_cap);

    const int k_b = (k_batch_stride > 0) ? b : 0;
    const int kpe_b = (kpe_batch_stride > 0) ? b : 0;
    const int64_t k_base = (static_cast<int64_t>(k_b) * n_blk_cap + blk_id) * d_pool;
    const int64_t kpe_base = (static_cast<int64_t>(kpe_b) * n_blk_cap + blk_id) * d_rope;
    const int64_t q_row_base = (static_cast<int64_t>(b) * m_q + m) * h_idx * d_pool;
    const int64_t qpe_row_base = (static_cast<int64_t>(b) * m_q + m) * h_idx * d_rope;

    float k_reg[N_K];
    #pragma unroll
    for (int i = 0; i < N_K; ++i) {
        const int d = i * 32 + lane;
        k_reg[i] = (blk_valid && d < d_pool)
            ? sparse_load_f32(k_pool_summary, k_base + d, k_dtype)
            : 0.0f;
    }

    float kpe_reg[N_R];
    if (has_pe) {
        #pragma unroll
        for (int i = 0; i < N_R; ++i) {
            const int d = i * 32 + lane;
            kpe_reg[i] = (blk_valid && d < d_rope)
                ? sparse_load_f32(k_pe_summary, kpe_base + d, kpe_dtype)
                : 0.0f;
        }
    }

    float total_score = 0.0f;
    for (int h = 0; h < h_idx; ++h) {
        const int64_t qh_base = q_row_base + static_cast<int64_t>(h) * d_pool;
        for (int d = tid; d < d_pool; d += 128) {
            sh_q[d] = sparse_load_f32(q_idx, qh_base + d, q_dtype);
        }
        if (has_pe) {
            const int64_t qpeh_base = qpe_row_base + static_cast<int64_t>(h) * d_rope;
            if (tid < d_rope) {
                sh_qpe[tid] = sparse_load_f32(q_pe_idx, qpeh_base + tid, qpe_dtype);
            }
        }
        __syncthreads();

        if (blk_valid) {
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < N_K; ++i) {
                const int d = i * 32 + lane;
                if (d < d_pool) {
                    partial = fmaf(sh_q[d], k_reg[i], partial);
                }
            }
            if (has_pe) {
                #pragma unroll
                for (int i = 0; i < N_R; ++i) {
                    const int d = i * 32 + lane;
                    if (d < d_rope) {
                        partial = fmaf(sh_qpe[d], kpe_reg[i], partial);
                    }
                }
            }
            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                partial += __shfl_xor_sync(0xFFFFFFFFu, partial, delta);
            }
            if (lane == 0) {
                float sc = partial * idx_scale;
                if (relu_scores) {
                    sc = fmaxf(sc, 0.0f);
                }
                float w = 1.0f;
                if (w_mode == 1) {
                    w = sparse_load_f32(idx_weights, h, w_dtype);
                } else if (w_mode == 2) {
                    w = sparse_load_f32(
                        idx_weights, (static_cast<int64_t>(b) * m_q + m) * h_idx + h, w_dtype);
                }
                total_score = fmaf(w, sc, total_score);
            }
        }
        __syncthreads();
    }

    if (lane == 0 && blk_id < n_blk_cap) {
        const int64_t out_off = (static_cast<int64_t>(b) * m_q + m) * n_blk_cap + blk_id;
        scores_out[out_off] = blk_valid ? total_score : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1C: Exact 4-pass 8-bit MSB radix Top-K + forced sink/local selector
// Ascending canonical block order, deterministic smallest-index tie-breaking.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(SPARSE_TOPK_THREADS, 4)
sparse_radix_topk_select_kernel(
    const float* __restrict__ scores_buf,
    const void* __restrict__ seq_len_ptr,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores,
    int m_q,
    int n_blk_cap,
    int seq_len_count,
    int seq_is_i64,
    int page_size,
    int top_k_blocks,
    int n_sink_blocks,
    int n_local_blocks) {
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_eq_scan[256];
    __shared__ int32_t s_flag_scan[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_rem;
    __shared__ int32_t s_eq_so_far;
    __shared__ int32_t s_out_so_far;

    if (top_k_blocks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int64_t seq_len = sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64);
    int num_valid = static_cast<int>(
        (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0);
    if (num_valid > n_blk_cap) num_valid = n_blk_cap;

    const int64_t row_idx = static_cast<int64_t>(b) * m_q + m;
    const float* __restrict__ row_scores = scores_buf + row_idx * n_blk_cap;
    int32_t* __restrict__ dst_idx = out_indices + row_idx * top_k_blocks;
    float* __restrict__ dst_sc = out_scores + row_idx * top_k_blocks;

    if (num_valid <= top_k_blocks) {
        for (int i = tid; i < top_k_blocks; i += SPARSE_TOPK_THREADS) {
            if (i < num_valid) {
                dst_idx[i] = i;
                dst_sc[i] = row_scores[i];
            } else {
                dst_idx[i] = -1;
                dst_sc[i] = -INFINITY;
            }
        }
        return;
    }

    int n_sink_eff = (n_sink_blocks > 0) ? n_sink_blocks : 0;
    if (n_sink_eff > top_k_blocks) n_sink_eff = top_k_blocks;
    int n_local_eff = (n_local_blocks > 0) ? n_local_blocks : 0;
    if (n_local_eff > top_k_blocks - n_sink_eff) {
        n_local_eff = top_k_blocks - n_sink_eff;
    }
    const int local_start = num_valid - n_local_eff;
    const int k_rem = top_k_blocks - n_sink_eff - n_local_eff;

    if (k_rem == 0) {
        for (int i = tid; i < top_k_blocks; i += SPARSE_TOPK_THREADS) {
            const int blk = (i < n_sink_eff) ? i : (local_start + (i - n_sink_eff));
            dst_idx[i] = blk;
            dst_sc[i] = row_scores[blk];
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = k_rem;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cur_prefix = s_prefix;

        s_hist[tid] = 0u;
        __syncthreads();

        for (int blk = n_sink_eff + tid; blk < local_start; blk += SPARSE_TOPK_THREADS) {
            const uint32_t key = sparse_float_to_ordered_u32(row_scores[blk]);
            if (pass == 0 || ((key & prefix_mask) == cur_prefix)) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            const uint32_t target = static_cast<uint32_t>(s_rem);
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint32_t c = s_hist[bkt];
                if (acc + c >= target) {
                    s_rem = static_cast<int32_t>(target - acc);
                    s_prefix = cur_prefix | (static_cast<uint32_t>(bkt) << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t tau_key = s_prefix;
    const int32_t eq_quota = s_rem;

    if (tid == 0) {
        s_eq_so_far = 0;
        s_out_so_far = 0;
    }
    __syncthreads();

    for (int base = 0; base < num_valid; base += SPARSE_TOPK_THREADS) {
        const int blk = base + tid;
        int is_forced_or_gt = 0;
        int is_eq = 0;
        float sc = -INFINITY;

        if (blk < num_valid) {
            sc = row_scores[blk];
            if (blk < n_sink_eff || blk >= local_start) {
                is_forced_or_gt = 1;
            } else {
                const uint32_t key = sparse_float_to_ordered_u32(sc);
                if (key > tau_key) {
                    is_forced_or_gt = 1;
                } else if (key == tau_key) {
                    is_eq = 1;
                }
            }
        }

        s_eq_scan[tid] = is_eq;
        __syncthreads();
        #pragma unroll
        for (int offset = 1; offset < SPARSE_TOPK_THREADS; offset <<= 1) {
            const int32_t add = (tid >= offset) ? s_eq_scan[tid - offset] : 0;
            __syncthreads();
            s_eq_scan[tid] += add;
            __syncthreads();
        }

        const int take_eq = (is_eq && (s_eq_so_far + s_eq_scan[tid] <= eq_quota)) ? 1 : 0;
        const int flag = (is_forced_or_gt || take_eq) ? 1 : 0;

        s_flag_scan[tid] = flag;
        __syncthreads();
        #pragma unroll
        for (int offset = 1; offset < SPARSE_TOPK_THREADS; offset <<= 1) {
            const int32_t add = (tid >= offset) ? s_flag_scan[tid - offset] : 0;
            __syncthreads();
            s_flag_scan[tid] += add;
            __syncthreads();
        }

        if (flag) {
            const int out_pos = s_out_so_far + s_flag_scan[tid] - 1;
            if (out_pos < top_k_blocks) {
                dst_idx[out_pos] = blk;
                dst_sc[out_pos] = sc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_eq_so_far += s_eq_scan[SPARSE_TOPK_THREADS - 1];
            s_out_so_far += s_flag_scan[SPARSE_TOPK_THREADS - 1];
        }
        __syncthreads();
    }

    const int emitted = s_out_so_far;
    for (int i = emitted + tid; i < top_k_blocks; i += SPARSE_TOPK_THREADS) {
        dst_idx[i] = -1;
        dst_sc[i] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Block-Sparse R4KV (4b/2b) Decode/Verify over Selected Pages
// ---------------------------------------------------------------------------

template <int PADDED_DIM, int K_BITS, int V_BITS>
__global__ void __launch_bounds__(SPARSE_ATTN_THREADS, 4)
r4kv_sparse_block_decode_kernel(
    const void* __restrict__ q_in,
    const uint8_t* __restrict__ k_pool_packed,
    const __half* __restrict__ k_pool_scales,
    const uint8_t* __restrict__ v_pool_packed,
    const __half* __restrict__ v_pool_scales,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ logical_blocks,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_pos_ptr,
    const void* __restrict__ attn_gate,
    void* __restrict__ out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int m_q,
    int head_dim,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int k_bpt,
    int v_bpt,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_is_rotated,
    int q_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    constexpr int N_GROUPS = PADDED_DIM / 32;

    __shared__ float s_q[PADDED_DIM];
    __shared__ float s_o[4 * PADDED_DIM];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa_ratio;

    const int64_t q_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * head_dim;
    for (int d = tid; d < PADDED_DIM; d += SPARSE_ATTN_THREADS) {
        s_q[d] = (d < head_dim) ? sparse_load_f32(q_in, q_base + d, q_dtype) : 0.0f;
    }
    __syncthreads();

    if (!q_is_rotated && warp_id == 0) {
        sparse_warp_fwht_smem(s_q, PADDED_DIM, lane);
    }
    __syncthreads();

    float q_reg[N_GROUPS];
    float o_reg[N_GROUPS];
    #pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        q_reg[g] = s_q[g * 32 + lane];
        o_reg[g] = 0.0f;
    }

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int seq_len = static_cast<int>(sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64));
    const int q_pos = (q_pos_ptr != nullptr)
        ? static_cast<int>(sparse_read_int(q_pos_ptr, static_cast<int64_t>(b) * m_q + m, q_pos_is_i64))
        : ((m_q == 1) ? (seq_len - 1) : (seq_len - m_q + m));

    const int64_t sel_base = (static_cast<int64_t>(b) * m_q + m) * k_blk;
    const int32_t* __restrict__ bt_row = (block_table != nullptr)
        ? (block_table + static_cast<int64_t>(b) * max_logical_blocks)
        : nullptr;

    const float attn_scale_log2 = attn_scale * SPARSE_LOG2E;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int ki = warp_id; ki < k_blk; ki += 4) {
        const int32_t sel_id = selected_blocks[sel_base + ki];
        if (sel_id < 0) continue;

        int32_t phys_blk;
        int32_t logical_blk;
        if (bt_row != nullptr) {
            logical_blk = sel_id;
            if (logical_blk >= max_logical_blocks) continue;
            phys_blk = bt_row[logical_blk];
        } else {
            phys_blk = sel_id;
            logical_blk = (logical_blocks != nullptr) ? logical_blocks[sel_base + ki] : sel_id;
        }
        if (phys_blk < 0 || phys_blk >= num_blocks || logical_blk < 0) continue;

        const int64_t slot_base = (static_cast<int64_t>(phys_blk) * n_kv_heads + kvh) * page_size;
        for (int off = 0; off < page_size; ++off) {
            const int t = logical_blk * page_size + off;
            if (t >= seq_len || t > q_pos) continue;

            const int64_t slot = slot_base + off;
            const uint8_t* __restrict__ kp = k_pool_packed + slot * k_bpt;
            const __half* __restrict__ ks = k_pool_scales + slot * N_GROUPS;

            float dot = 0.0f;
            #pragma unroll
            for (int g = 0; g < N_GROUPS; ++g) {
                const float sc = __half2float(sparse_ldg_half(ks + g));
                const int elem = g * 32 + lane;
                float kv;
                if constexpr (K_BITS == 4) {
                    const uint8_t byte_v = sparse_ldg_u8(kp + (elem >> 1));
                    const uint32_t nib = (elem & 1) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
                    kv = static_cast<float>(static_cast<int>(nib) - 8) * sc;
                } else {
                    const uint8_t byte_v = sparse_ldg_u8(kp + (elem >> 2));
                    const uint32_t q2 = (byte_v >> ((elem & 3) * 2)) & 0x3u;
                    kv = (static_cast<float>(q2) - 1.5f) * sc;
                }
                dot = fmaf(q_reg[g], kv, dot);
            }

            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
            }
            dot *= attn_scale_log2;

            // Warp-uniform BLASST online-max Value-load skip (dot, m_i, l_i are warp-uniform).
            if (l_i > 0.0f && (dot - m_i) < SPARSE_VSKIP_LOG2) {
                continue;
            }

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i == -INFINITY) ? 0.0f : sparse_fast_exp2f(m_i - m_new);
            const float p = sparse_fast_exp2f(dot - m_new);
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;

            const uint8_t* __restrict__ vp = v_pool_packed + slot * v_bpt;
            const __half* __restrict__ vs = v_pool_scales + slot * N_GROUPS;
            #pragma unroll
            for (int g = 0; g < N_GROUPS; ++g) {
                const float sc = __half2float(sparse_ldg_half(vs + g));
                const int elem = g * 32 + lane;
                float vv;
                if constexpr (V_BITS == 4) {
                    const uint8_t byte_v = sparse_ldg_u8(vp + (elem >> 1));
                    const uint32_t nib = (elem & 1) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
                    vv = static_cast<float>(static_cast<int>(nib) - 8) * sc;
                } else {
                    const uint8_t byte_v = sparse_ldg_u8(vp + (elem >> 2));
                    const uint32_t q2 = (byte_v >> ((elem & 3) * 2)) & 0x3u;
                    vv = (static_cast<float>(q2) - 1.5f) * sc;
                }
                o_reg[g] = fmaf(o_reg[g], alpha, p * vv);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        s_o[warp_id * PADDED_DIM + g * 32 + lane] = o_reg[g];
    }
    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f && s_m[0] > -INFINITY) ? sparse_fast_exp2f(s_m[0] - m_all) : 0.0f;
        const float w1 = (s_l[1] > 0.0f && s_m[1] > -INFINITY) ? sparse_fast_exp2f(s_m[1] - m_all) : 0.0f;
        const float w2 = (s_l[2] > 0.0f && s_m[2] > -INFINITY) ? sparse_fast_exp2f(s_m[2] - m_all) : 0.0f;
        const float w3 = (s_l[3] > 0.0f && s_m[3] > -INFINITY) ? sparse_fast_exp2f(s_m[3] - m_all) : 0.0f;
        const float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        #pragma unroll
        for (int g = 0; g < N_GROUPS; ++g) {
            const int d = g * 32 + lane;
            const float acc = w0 * s_o[0 * PADDED_DIM + d]
                            + w1 * s_o[1 * PADDED_DIM + d]
                            + w2 * s_o[2 * PADDED_DIM + d]
                            + w3 * s_o[3 * PADDED_DIM + d];
            s_o[d] = acc * inv_l;
        }
        __syncwarp();
        sparse_warp_fwht_smem(s_o, PADDED_DIM, lane);
        __syncwarp();

        const int64_t out_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * head_dim;
        const float scalar_gate = (gate_mode == 1)
            ? sparse_sigmoid(sparse_load_f32(
                  attn_gate, (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m, gate_dtype))
            : 1.0f;

        #pragma unroll
        for (int g = 0; g < N_GROUPS; ++g) {
            const int d = g * 32 + lane;
            if (d < head_dim) {
                float val = s_o[d];
                if (gate_mode == 1) {
                    val *= scalar_gate;
                } else if (gate_mode == 2) {
                    val *= sparse_sigmoid(sparse_load_f32(attn_gate, out_base + d, gate_dtype));
                }
                sparse_store_f32(out_ptr, out_base + d, val, out_dtype);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Hy4-Flash Gated Absorbed MLA Sparse Decode (uncompressed latent)
// ---------------------------------------------------------------------------

template <int DC_PAD>
__global__ void __launch_bounds__(SPARSE_ATTN_THREADS, 4)
mla_sparse_decode_kernel(
    const void* __restrict__ q_nope,
    const void* __restrict__ q_pe,
    const void* __restrict__ c_kv_pool,
    const void* __restrict__ k_pe_pool,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ logical_blocks,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_pos_ptr,
    const void* __restrict__ attn_gate,
    void* __restrict__ out_ptr,
    int n_q_heads,
    int m_q,
    int d_c,
    int d_rope,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_dtype,
    int qpe_dtype,
    int c_dtype,
    int kpe_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    constexpr int N_C = DC_PAD / 32;
    constexpr int N_R = SPARSE_MAX_ROPE_DIM / 32;

    __shared__ float s_o[4 * DC_PAD];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int64_t qn_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_c;
    const int64_t qp_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_rope;

    float q_c[N_C];
    float o_c[N_C];
    #pragma unroll
    for (int g = 0; g < N_C; ++g) {
        const int d = g * 32 + lane;
        q_c[g] = (d < d_c) ? sparse_load_f32(q_nope, qn_base + d, q_dtype) : 0.0f;
        o_c[g] = 0.0f;
    }

    float q_r[N_R];
    #pragma unroll
    for (int g = 0; g < N_R; ++g) {
        const int d = g * 32 + lane;
        q_r[g] = (d < d_rope) ? sparse_load_f32(q_pe, qp_base + d, qpe_dtype) : 0.0f;
    }

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int seq_len = static_cast<int>(sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64));
    const int q_pos = (q_pos_ptr != nullptr)
        ? static_cast<int>(sparse_read_int(q_pos_ptr, static_cast<int64_t>(b) * m_q + m, q_pos_is_i64))
        : ((m_q == 1) ? (seq_len - 1) : (seq_len - m_q + m));

    const int64_t sel_base = (static_cast<int64_t>(b) * m_q + m) * k_blk;
    const int32_t* __restrict__ bt_row = (block_table != nullptr)
        ? (block_table + static_cast<int64_t>(b) * max_logical_blocks)
        : nullptr;

    const float attn_scale_log2 = attn_scale * SPARSE_LOG2E;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int ki = warp_id; ki < k_blk; ki += 4) {
        const int32_t sel_id = selected_blocks[sel_base + ki];
        if (sel_id < 0) continue;

        int32_t phys_blk;
        int32_t logical_blk;
        if (bt_row != nullptr) {
            logical_blk = sel_id;
            if (logical_blk >= max_logical_blocks) continue;
            phys_blk = bt_row[logical_blk];
        } else {
            phys_blk = sel_id;
            logical_blk = (logical_blocks != nullptr) ? logical_blocks[sel_base + ki] : sel_id;
        }
        if (phys_blk < 0 || phys_blk >= num_blocks || logical_blk < 0) continue;

        for (int off = 0; off < page_size; ++off) {
            const int t = logical_blk * page_size + off;
            if (t >= seq_len || t > q_pos) continue;

            const int64_t slot = static_cast<int64_t>(phys_blk) * page_size + off;
            const int64_t c_base = slot * d_c;
            const int64_t kpe_base = slot * d_rope;

            float dot = 0.0f;
            float cv_cache[N_C];
            #pragma unroll
            for (int g = 0; g < N_C; ++g) {
                const int d = g * 32 + lane;
                const float cv = (d < d_c) ? sparse_load_f32(c_kv_pool, c_base + d, c_dtype) : 0.0f;
                cv_cache[g] = cv;
                dot = fmaf(q_c[g], cv, dot);
            }
            #pragma unroll
            for (int g = 0; g < N_R; ++g) {
                const int d = g * 32 + lane;
                if (d < d_rope) {
                    const float kv = sparse_load_f32(k_pe_pool, kpe_base + d, kpe_dtype);
                    dot = fmaf(q_r[g], kv, dot);
                }
            }

            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
            }
            dot *= attn_scale_log2;

            // Warp-uniform BLASST online-max V-skip (dot, m_i, l_i are warp-uniform).
            if (l_i > 0.0f && (dot - m_i) < SPARSE_VSKIP_LOG2) {
                continue;
            }

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i == -INFINITY) ? 0.0f : sparse_fast_exp2f(m_i - m_new);
            const float p = sparse_fast_exp2f(dot - m_new);
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;

            #pragma unroll
            for (int g = 0; g < N_C; ++g) {
                o_c[g] = fmaf(o_c[g], alpha, p * cv_cache[g]);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < N_C; ++g) {
        s_o[warp_id * DC_PAD + g * 32 + lane] = o_c[g];
    }
    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f && s_m[0] > -INFINITY) ? sparse_fast_exp2f(s_m[0] - m_all) : 0.0f;
        const float w1 = (s_l[1] > 0.0f && s_m[1] > -INFINITY) ? sparse_fast_exp2f(s_m[1] - m_all) : 0.0f;
        const float w2 = (s_l[2] > 0.0f && s_m[2] > -INFINITY) ? sparse_fast_exp2f(s_m[2] - m_all) : 0.0f;
        const float w3 = (s_l[3] > 0.0f && s_m[3] > -INFINITY) ? sparse_fast_exp2f(s_m[3] - m_all) : 0.0f;
        const float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        const float scalar_gate = (gate_mode == 1)
            ? sparse_sigmoid(sparse_load_f32(
                  attn_gate, (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m, gate_dtype))
            : 1.0f;

        #pragma unroll
        for (int g = 0; g < N_C; ++g) {
            const int d = g * 32 + lane;
            if (d < d_c) {
                float val = inv_l * (w0 * s_o[0 * DC_PAD + d]
                                   + w1 * s_o[1 * DC_PAD + d]
                                   + w2 * s_o[2 * DC_PAD + d]
                                   + w3 * s_o[3 * DC_PAD + d]);
                if (gate_mode == 1) {
                    val *= scalar_gate;
                } else if (gate_mode == 2) {
                    val *= sparse_sigmoid(sparse_load_f32(attn_gate, qn_base + d, gate_dtype));
                }
                sparse_store_f32(out_ptr, qn_base + d, val, out_dtype);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: DeepSeek-V4.1 FP4 (E2M1) MLA Latent Packer
// ---------------------------------------------------------------------------

template <int GROUP_SIZE>
__global__ void __launch_bounds__(128, 4)
mla_fp4_pack_kernel(
    const void* __restrict__ c_kv_in,
    const void* __restrict__ k_pe_in,
    uint8_t* __restrict__ c_pool_packed,
    __half* __restrict__ c_pool_scales,
    void* __restrict__ k_pe_pool,
    const void* __restrict__ slot_mapping,
    int n_tokens,
    int d_c,
    int d_rope,
    int n_groups,
    int total_slots,
    int c_in_dtype,
    int kpe_in_dtype,
    int kpe_pool_dtype,
    int slot_is_i64) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;

    const int64_t slot = sparse_read_int(slot_mapping, tok, slot_is_i64);
    if (slot < 0 || slot >= total_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t c_src_base = static_cast<int64_t>(tok) * d_c;
    uint8_t* __restrict__ dst_packed = c_pool_packed + slot * (d_c >> 1);
    __half* __restrict__ dst_scales = c_pool_scales + slot * n_groups;

    if constexpr (GROUP_SIZE == 32) {
        for (int g = warp_id; g < n_groups; g += 4) {
            const int d = g * 32 + lane;
            const float v = sparse_load_f32(c_kv_in, c_src_base + d, c_in_dtype);
            float amax = fabsf(v);
            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
            }
            const float sc = (amax > 1e-8f) ? (amax / 6.0f) : 0.0f;
            const float sc_f16 = __half2float(__float2half(sc));
            const float inv_sc = (sc_f16 > 1e-8f) ? (1.0f / sc_f16) : 0.0f;
            const uint32_t nib = fp4_e2m1_quantize_nibble(v * inv_sc);
            const uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
            if ((lane & 1) == 0) {
                dst_packed[g * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (hi_nib << 4));
            }
            if (lane == 0) {
                dst_scales[g] = __float2half(sc);
            }
        }
    } else {
        // GROUP_SIZE == 16: 2 groups per warp (lanes 0..15 and 16..31).
        const int half_w = lane >> 4;
        const int sub_l = lane & 15;
        for (int g_base = warp_id * 2; g_base < n_groups; g_base += 8) {
            const int g = g_base + half_w;
            const bool active = (g < n_groups);
            const float v = active
                ? sparse_load_f32(c_kv_in, c_src_base + g * 16 + sub_l, c_in_dtype)
                : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int delta = 8; delta >= 1; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
            }
            const float sc = (amax > 1e-8f) ? (amax / 6.0f) : 0.0f;
            const float sc_f16 = __half2float(__float2half(sc));
            const float inv_sc = (sc_f16 > 1e-8f) ? (1.0f / sc_f16) : 0.0f;
            const uint32_t nib = active ? fp4_e2m1_quantize_nibble(v * inv_sc) : 0u;
            const uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
            if (active && (sub_l & 1) == 0) {
                dst_packed[g * 8 + (sub_l >> 1)] = static_cast<uint8_t>(nib | (hi_nib << 4));
            }
            if (active && sub_l == 0) {
                dst_scales[g] = __float2half(sc);
            }
        }
    }

    const int64_t kpe_src_base = static_cast<int64_t>(tok) * d_rope;
    const int64_t kpe_dst_base = slot * d_rope;
    for (int d = tid; d < d_rope; d += blockDim.x) {
        const float val = sparse_load_f32(k_pe_in, kpe_src_base + d, kpe_in_dtype);
        sparse_store_f32(k_pe_pool, kpe_dst_base + d, val, kpe_pool_dtype);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: DeepSeek-V4.1 CSA2 (FULL / REINDEX / REUSE) + FP4 Absorbed MLA Decode
// ---------------------------------------------------------------------------

template <int DC_PAD, int GROUP_SIZE, bool IS_FULL, bool SPLIT_K>
__global__ void __launch_bounds__(SPARSE_ATTN_THREADS, 4)
mla_fp4_decode_kernel(
    const void* __restrict__ q_nope,
    const void* __restrict__ q_pe,
    const uint8_t* __restrict__ c_pool_packed,
    const __half* __restrict__ c_pool_scales,
    const void* __restrict__ k_pe_pool,
    const int32_t* __restrict__ active_blocks,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ logical_blocks,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_pos_ptr,
    const void* __restrict__ attn_gate,
    void* __restrict__ out_ptr,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int num_splits,
    int n_q_heads,
    int m_q,
    int d_c,
    int d_rope,
    int n_groups,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    constexpr int N_C = DC_PAD / 32;

    __shared__ float s_o[4 * DC_PAD];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qh = static_cast<int>(blockIdx.x);
    const int m = SPLIT_K ? (static_cast<int>(blockIdx.y) / num_splits) : static_cast<int>(blockIdx.y);
    const int split_id = SPLIT_K ? (static_cast<int>(blockIdx.y) % num_splits) : 0;
    const int b = static_cast<int>(blockIdx.z);

    const int64_t qn_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_c;
    const int64_t qp_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_rope;

    const int d_base = lane * N_C;
    const bool lane_active = (d_base < d_c);
    const int grp = d_base / GROUP_SIZE;

    float q_c[N_C];
    float o_c[N_C];
    #pragma unroll
    for (int i = 0; i < N_C; ++i) {
        const int d = d_base + i;
        q_c[i] = lane_active ? sparse_load_f32(q_nope, qn_base + d, q_dtype) : 0.0f;
        o_c[i] = 0.0f;
    }

    const int d_r0 = lane * 2;
    const int d_r1 = 64 + lane * 2;
    const float qr0 = (d_r0 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r0, qpe_dtype) : 0.0f;
    const float qr1 = (d_r0 + 1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r0 + 1, qpe_dtype) : 0.0f;
    const float qr2 = (d_r1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r1, qpe_dtype) : 0.0f;
    const float qr3 = (d_r1 + 1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r1 + 1, qpe_dtype) : 0.0f;
    const bool kpe_fast_h2_64 = (kpe_dtype == 1 && d_rope == 64);

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int seq_len = static_cast<int>(sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64));
    const int q_pos = (q_pos_ptr != nullptr)
        ? static_cast<int>(sparse_read_int(q_pos_ptr, static_cast<int64_t>(b) * m_q + m, q_pos_is_i64))
        : ((m_q == 1) ? (seq_len - 1) : (seq_len - m_q + m));

    const int num_valid_blocks = (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0;
    const int iter_limit = IS_FULL ? num_valid_blocks : k_blk;

    int blk_start = 0;
    int blk_end = iter_limit;
    if constexpr (SPLIT_K) {
        const int blocks_per_split = (iter_limit + num_splits - 1) / num_splits;
        blk_start = split_id * blocks_per_split;
        blk_end = blk_start + blocks_per_split;
        if (blk_end > iter_limit) blk_end = iter_limit;
    }

    const int64_t sel_base = (static_cast<int64_t>(b) * m_q + m) * k_blk;
    const int32_t* __restrict__ bt_row = (block_table != nullptr)
        ? (block_table + static_cast<int64_t>(b) * max_logical_blocks)
        : nullptr;

    const int c_bpt = d_c >> 1;
    const float attn_scale_log2 = attn_scale * SPARSE_LOG2E;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int ki = blk_start + warp_id; ki < blk_end; ki += 4) {
        int32_t phys_blk;
        int32_t logical_blk;
        if constexpr (IS_FULL) {
            logical_blk = ki;
            if (bt_row != nullptr) {
                if (logical_blk >= max_logical_blocks) continue;
                phys_blk = bt_row[logical_blk];
            } else {
                phys_blk = logical_blk;
            }
        } else {
            const int32_t sel_id = active_blocks[sel_base + ki];
            if (sel_id < 0) continue;
            if (bt_row != nullptr) {
                logical_blk = sel_id;
                if (logical_blk >= max_logical_blocks) continue;
                phys_blk = bt_row[logical_blk];
            } else {
                phys_blk = sel_id;
                logical_blk = (logical_blocks != nullptr) ? logical_blocks[sel_base + ki] : sel_id;
            }
        }
        if (phys_blk < 0 || phys_blk >= num_blocks || logical_blk < 0) continue;

        for (int off = 0; off < page_size; ++off) {
            const int t = logical_blk * page_size + off;
            if (t >= seq_len || t > q_pos) continue;

            const int64_t slot = static_cast<int64_t>(phys_blk) * page_size + off;
            const uint8_t* __restrict__ cp = c_pool_packed + slot * c_bpt;
            const __half* __restrict__ cs = c_pool_scales + slot * n_groups;
            const float sc = lane_active ? __half2float(sparse_ldg_half(cs + grp)) : 0.0f;

            uint32_t pk_lo = 0u;
            uint32_t pk_hi = 0u;
            float c_dot = 0.0f;
            if constexpr (DC_PAD == 512) {
                if (lane_active) {
                    const uint2 pk = sparse_ldg_u2(
                        reinterpret_cast<const uint2*>(cp + (d_base >> 1)));
                    pk_lo = pk.x;
                    pk_hi = pk.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        c_dot = fmaf(q_c[i], fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu), c_dot);
                        c_dot = fmaf(q_c[8 + i], fp4_e2m1_dequant_alu((pk_hi >> (i * 4)) & 0xFu), c_dot);
                    }
                }
            } else if constexpr (DC_PAD == 256) {
                if (lane_active) {
                    pk_lo = sparse_ldg_u32(
                        reinterpret_cast<const uint32_t*>(cp + (d_base >> 1)));
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        c_dot = fmaf(q_c[i], fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu), c_dot);
                    }
                }
            } else if constexpr (DC_PAD == 128) {
                if (lane_active) {
                    pk_lo = static_cast<uint32_t>(sparse_ldg_u16(
                        reinterpret_cast<const uint16_t*>(cp + (d_base >> 1))));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        c_dot = fmaf(q_c[i], fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu), c_dot);
                    }
                }
            } else {
                if (lane_active) {
                    pk_lo = static_cast<uint32_t>(sparse_ldg_u8(cp + (d_base >> 1)));
                    c_dot = fmaf(q_c[0], fp4_e2m1_dequant_alu(pk_lo & 0xFu), c_dot);
                    c_dot = fmaf(q_c[1], fp4_e2m1_dequant_alu((pk_lo >> 4) & 0xFu), c_dot);
                }
            }
            float dot = c_dot * sc;

            if (kpe_fast_h2_64) {
                const __half2 h2 = sparse_ldg_half2(
                    reinterpret_cast<const __half2*>(k_pe_pool) + slot * 32 + lane);
                const float2 f2 = __half22float2(h2);
                dot = fmaf(qr0, f2.x, dot);
                dot = fmaf(qr1, f2.y, dot);
            } else {
                const int64_t kpe_base = slot * d_rope;
                if (d_r0 < d_rope) {
                    dot = fmaf(qr0, sparse_load_f32(k_pe_pool, kpe_base + d_r0, kpe_dtype), dot);
                }
                if (d_r0 + 1 < d_rope) {
                    dot = fmaf(qr1, sparse_load_f32(k_pe_pool, kpe_base + d_r0 + 1, kpe_dtype), dot);
                }
                if (d_r1 < d_rope) {
                    dot = fmaf(qr2, sparse_load_f32(k_pe_pool, kpe_base + d_r1, kpe_dtype), dot);
                }
                if (d_r1 + 1 < d_rope) {
                    dot = fmaf(qr3, sparse_load_f32(k_pe_pool, kpe_base + d_r1 + 1, kpe_dtype), dot);
                }
            }

            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
            }
            dot *= attn_scale_log2;

            // Warp-uniform BLASST online-max V-skip (dot, m_i, l_i are warp-uniform).
            if (l_i > 0.0f && (dot - m_i) < SPARSE_VSKIP_LOG2) {
                continue;
            }

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i == -INFINITY) ? 0.0f : sparse_fast_exp2f(m_i - m_new);
            const float p = sparse_fast_exp2f(dot - m_new);
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;

            const float p_sc = p * sc;
            if constexpr (DC_PAD == 512) {
                if (lane_active) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_c[i] = fmaf(o_c[i], alpha, p_sc * fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu));
                        o_c[8 + i] = fmaf(o_c[8 + i], alpha, p_sc * fp4_e2m1_dequant_alu((pk_hi >> (i * 4)) & 0xFu));
                    }
                }
            } else if constexpr (DC_PAD == 256) {
                if (lane_active) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_c[i] = fmaf(o_c[i], alpha, p_sc * fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu));
                    }
                }
            } else if constexpr (DC_PAD == 128) {
                if (lane_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o_c[i] = fmaf(o_c[i], alpha, p_sc * fp4_e2m1_dequant_alu((pk_lo >> (i * 4)) & 0xFu));
                    }
                }
            } else {
                if (lane_active) {
                    o_c[0] = fmaf(o_c[0], alpha, p_sc * fp4_e2m1_dequant_alu(pk_lo & 0xFu));
                    o_c[1] = fmaf(o_c[1], alpha, p_sc * fp4_e2m1_dequant_alu((pk_lo >> 4) & 0xFu));
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < N_C; ++i) {
        s_o[warp_id * DC_PAD + d_base + i] = o_c[i];
    }
    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f && s_m[0] > -INFINITY) ? sparse_fast_exp2f(s_m[0] - m_all) : 0.0f;
        const float w1 = (s_l[1] > 0.0f && s_m[1] > -INFINITY) ? sparse_fast_exp2f(s_m[1] - m_all) : 0.0f;
        const float w2 = (s_l[2] > 0.0f && s_m[2] > -INFINITY) ? sparse_fast_exp2f(s_m[2] - m_all) : 0.0f;
        const float w3 = (s_l[3] > 0.0f && s_m[3] > -INFINITY) ? sparse_fast_exp2f(s_m[3] - m_all) : 0.0f;
        const float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];

        if constexpr (SPLIT_K) {
            const int64_t row_idx = (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m;
            const int64_t split_slot = row_idx * num_splits + split_id;
            if (lane == 0) {
                partial_m[split_slot] = (l_all > 0.0f) ? m_all : -INFINITY;
                partial_l[split_slot] = l_all;
            }
            float* __restrict__ po_dst = partial_o + split_slot * d_c;
            if (lane_active) {
                #pragma unroll
                for (int i = 0; i < N_C; ++i) {
                    const int d = d_base + i;
                    po_dst[d] = w0 * s_o[0 * DC_PAD + d]
                              + w1 * s_o[1 * DC_PAD + d]
                              + w2 * s_o[2 * DC_PAD + d]
                              + w3 * s_o[3 * DC_PAD + d];
                }
            }
        } else {
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float scalar_gate = (gate_mode == 1)
                ? sparse_sigmoid(sparse_load_f32(
                      attn_gate, (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m, gate_dtype))
                : 1.0f;
            if (lane_active) {
                #pragma unroll
                for (int i = 0; i < N_C; ++i) {
                    const int d = d_base + i;
                    float val = inv_l * (w0 * s_o[0 * DC_PAD + d]
                                       + w1 * s_o[1 * DC_PAD + d]
                                       + w2 * s_o[2 * DC_PAD + d]
                                       + w3 * s_o[3 * DC_PAD + d]);
                    if (gate_mode == 1) {
                        val *= scalar_gate;
                    } else if (gate_mode == 2) {
                        val *= sparse_sigmoid(sparse_load_f32(attn_gate, qn_base + d, gate_dtype));
                    }
                    sparse_store_f32(out_ptr, qn_base + d, val, out_dtype);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
mla_fp4_splitk_merge_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const void* __restrict__ attn_gate,
    void* __restrict__ out_ptr,
    int num_splits,
    int n_q_heads,
    int m_q,
    int d_c,
    int gate_dtype,
    int gate_mode,
    int out_dtype) {
    __shared__ float sh_m[MLA_SPLITK_MAX_SPLITS];
    __shared__ float sh_l[MLA_SPLITK_MAX_SPLITS];
    __shared__ float sh_w[MLA_SPLITK_MAX_SPLITS];
    __shared__ float sh_inv_l;

    const int tid = static_cast<int>(threadIdx.x);
    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int64_t row_idx = (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m;
    const int64_t qn_base = row_idx * d_c;

    if (tid < num_splits) {
        sh_m[tid] = partial_m[row_idx * num_splits + tid];
        sh_l[tid] = partial_l[row_idx * num_splits + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float m_all = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f && sh_m[s] > m_all) {
                m_all = sh_m[s];
            }
        }
        float l_all = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = (sh_l[s] > 0.0f && sh_m[s] > -INFINITY)
                ? sparse_fast_exp2f(sh_m[s] - m_all)
                : 0.0f;
            sh_w[s] = ws;
            l_all = fmaf(ws, sh_l[s], l_all);
        }
        sh_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    const float inv_l = sh_inv_l;
    const float scalar_gate = (gate_mode == 1)
        ? sparse_sigmoid(sparse_load_f32(attn_gate, row_idx, gate_dtype))
        : 1.0f;

    for (int d = tid; d < d_c; d += 128) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = sh_w[s];
            if (ws > 0.0f) {
                acc = fmaf(ws, partial_o[(row_idx * num_splits + s) * d_c + d], acc);
            }
        }
        float val = acc * inv_l;
        if (gate_mode == 1) {
            val *= scalar_gate;
        } else if (gate_mode == 2) {
            val *= sparse_sigmoid(sparse_load_f32(attn_gate, qn_base + d, gate_dtype));
        }
        sparse_store_f32(out_ptr, qn_base + d, val, out_dtype);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: RAQ-MLA / QuantMLA Dual-Role 2.5-Bit Offline-Fusible MLA KV
// ---------------------------------------------------------------------------
// First n_high channels (default d_c / 4): 4-bit E2M1 nibbles (n_high / 2 bytes).
// Remaining d_c - n_high channels: 2-bit symmetric codes {-1.5, -0.5, +0.5, +1.5}
// ((d_c - n_high) / 4 bytes). For d_c=512, n_high=128 -> 64 + 96 = 160 B/tok (2.50 bpe).
// Offline A_c^-1 is folded into W_UK and W_UV -> zero online rotation in decode.

__device__ __forceinline__ uint32_t dual2p5_quantize_2b(float x) {
    if (x < -1.0f) return 0u;
    if (x < 0.0f) return 1u;
    if (x < 1.0f) return 2u;
    return 3u;
}

__device__ __forceinline__ float dual2p5_dequantize_2b(uint32_t code) {
    // Maps {0, 1, 2, 3} -> {-1.5f, -0.5f, +0.5f, +1.5f}.
    return static_cast<float>(static_cast<int>(code & 3u)) - 1.5f;
}

template <int GROUP_SIZE>
__global__ void __launch_bounds__(128, 4)
mla_dual2p5_pack_kernel(
    const void* __restrict__ c_kv_in,
    const void* __restrict__ k_pe_in,
    uint8_t* __restrict__ c_pool_packed,
    __half* __restrict__ c_pool_scales,
    void* __restrict__ k_pe_pool,
    const void* __restrict__ slot_mapping,
    int n_tokens,
    int d_c,
    int n_high,
    int d_rope,
    int n_groups,
    int c_bpt,
    int total_slots,
    int c_in_dtype,
    int kpe_in_dtype,
    int kpe_pool_dtype,
    int slot_is_i64) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;

    const int64_t slot = sparse_read_int(slot_mapping, tok, slot_is_i64);
    if (slot < 0 || slot >= total_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t c_src_base = static_cast<int64_t>(tok) * d_c;
    uint8_t* __restrict__ dst_packed = c_pool_packed + slot * c_bpt;
    __half* __restrict__ dst_scales = c_pool_scales + slot * n_groups;
    const int high_groups = n_high / GROUP_SIZE;
    const int high_bytes = n_high >> 1;

    if constexpr (GROUP_SIZE == 32) {
        for (int g = warp_id; g < n_groups; g += 4) {
            const int d = g * 32 + lane;
            const float v = sparse_load_f32(c_kv_in, c_src_base + d, c_in_dtype);
            float amax = fabsf(v);
            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
            }
            const bool is_high = (g < high_groups);
            const float max_q = is_high ? 6.0f : 1.5f;
            const float sc = (amax > 1e-8f) ? (amax / max_q) : 0.0f;
            const float sc_f16 = __half2float(__float2half(sc));
            const float inv_sc = (sc_f16 > 1e-8f) ? (1.0f / sc_f16) : 0.0f;
            if (is_high) {
                const uint32_t nib = fp4_e2m1_quantize_nibble(v * inv_sc);
                const uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
                if ((lane & 1) == 0) {
                    dst_packed[g * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (hi_nib << 4));
                }
            } else {
                const uint32_t c0 = dual2p5_quantize_2b(v * inv_sc);
                const uint32_t c1 = __shfl_down_sync(0xFFFFFFFFu, c0, 1);
                const uint32_t c2 = __shfl_down_sync(0xFFFFFFFFu, c0, 2);
                const uint32_t c3 = __shfl_down_sync(0xFFFFFFFFu, c0, 3);
                if ((lane & 3) == 0) {
                    const int lg = g - high_groups;
                    dst_packed[high_bytes + lg * 8 + (lane >> 2)] =
                        static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                }
            }
            if (lane == 0) {
                dst_scales[g] = __float2half(sc);
            }
        }
    } else {
        const int half_w = lane >> 4;
        const int sub_l = lane & 15;
        for (int g_base = warp_id * 2; g_base < n_groups; g_base += 8) {
            const int g = g_base + half_w;
            const bool active = (g < n_groups);
            const float v = active
                ? sparse_load_f32(c_kv_in, c_src_base + g * 16 + sub_l, c_in_dtype)
                : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int delta = 8; delta >= 1; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
            }
            const bool is_high = (g < high_groups);
            const float max_q = is_high ? 6.0f : 1.5f;
            const float sc = (amax > 1e-8f) ? (amax / max_q) : 0.0f;
            const float sc_f16 = __half2float(__float2half(sc));
            const float inv_sc = (sc_f16 > 1e-8f) ? (1.0f / sc_f16) : 0.0f;
            if (is_high) {
                const uint32_t nib = active ? fp4_e2m1_quantize_nibble(v * inv_sc) : 0u;
                const uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
                if (active && (sub_l & 1) == 0) {
                    dst_packed[g * 8 + (sub_l >> 1)] = static_cast<uint8_t>(nib | (hi_nib << 4));
                }
            } else {
                const uint32_t c0 = active ? dual2p5_quantize_2b(v * inv_sc) : 0u;
                const uint32_t c1 = __shfl_down_sync(0xFFFFFFFFu, c0, 1);
                const uint32_t c2 = __shfl_down_sync(0xFFFFFFFFu, c0, 2);
                const uint32_t c3 = __shfl_down_sync(0xFFFFFFFFu, c0, 3);
                if (active && (sub_l & 3) == 0) {
                    const int lg = g - high_groups;
                    dst_packed[high_bytes + lg * 4 + (sub_l >> 2)] =
                        static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                }
            }
            if (active && sub_l == 0) {
                dst_scales[g] = __float2half(sc);
            }
        }
    }

    const int64_t kpe_src_base = static_cast<int64_t>(tok) * d_rope;
    const int64_t kpe_dst_base = slot * d_rope;
    for (int d = tid; d < d_rope; d += blockDim.x) {
        const float val = sparse_load_f32(k_pe_in, kpe_src_base + d, kpe_in_dtype);
        sparse_store_f32(k_pe_pool, kpe_dst_base + d, val, kpe_pool_dtype);
    }
}

template <int DC_PAD, int GROUP_SIZE, bool IS_FULL>
__global__ void __launch_bounds__(SPARSE_ATTN_THREADS, 4)
mla_dual2p5_decode_kernel(
    const void* __restrict__ q_nope,
    const void* __restrict__ q_pe,
    const uint8_t* __restrict__ c_pool_packed,
    const __half* __restrict__ c_pool_scales,
    const void* __restrict__ k_pe_pool,
    const int32_t* __restrict__ active_blocks,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ logical_blocks,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_pos_ptr,
    const void* __restrict__ attn_gate,
    void* __restrict__ out_ptr,
    int n_q_heads,
    int m_q,
    int d_c,
    int n_high,
    int d_rope,
    int n_groups,
    int c_bpt,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    constexpr int N_C = DC_PAD / 32;

    __shared__ float s_o[4 * DC_PAD];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int64_t qn_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_c;
    const int64_t qp_base = ((static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m) * d_rope;

    const int d_base = lane * N_C;
    const bool lane_active = (d_base < d_c);
    const int high_bytes = n_high >> 1;

    float q_c[N_C];
    float o_c[N_C];
    #pragma unroll
    for (int i = 0; i < N_C; ++i) {
        const int d = d_base + i;
        q_c[i] = (d < d_c) ? sparse_load_f32(q_nope, qn_base + d, q_dtype) : 0.0f;
        o_c[i] = 0.0f;
    }

    const int d_r0 = lane * 2;
    const int d_r1 = 64 + lane * 2;
    const float qr0 = (d_r0 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r0, qpe_dtype) : 0.0f;
    const float qr1 = (d_r0 + 1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r0 + 1, qpe_dtype) : 0.0f;
    const float qr2 = (d_r1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r1, qpe_dtype) : 0.0f;
    const float qr3 = (d_r1 + 1 < d_rope) ? sparse_load_f32(q_pe, qp_base + d_r1 + 1, qpe_dtype) : 0.0f;

    const int seq_idx = (seq_len_count > 1) ? b : 0;
    const int seq_len = static_cast<int>(sparse_read_int(seq_len_ptr, seq_idx, seq_is_i64));
    const int q_pos = (q_pos_ptr != nullptr)
        ? static_cast<int>(sparse_read_int(q_pos_ptr, static_cast<int64_t>(b) * m_q + m, q_pos_is_i64))
        : ((m_q == 1) ? (seq_len - 1) : (seq_len - m_q + m));

    const int num_valid_blocks = (seq_len > 0) ? ((seq_len + page_size - 1) / page_size) : 0;
    const int iter_limit = IS_FULL ? num_valid_blocks : k_blk;

    const int64_t sel_base = (static_cast<int64_t>(b) * m_q + m) * k_blk;
    const int32_t* __restrict__ bt_row = (block_table != nullptr)
        ? (block_table + static_cast<int64_t>(b) * max_logical_blocks)
        : nullptr;

    const float attn_scale_log2 = attn_scale * SPARSE_LOG2E;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int ki = warp_id; ki < iter_limit; ki += 4) {
        int logical_blk = -1;
        int phys_blk = -1;
        if constexpr (IS_FULL) {
            logical_blk = ki;
            phys_blk = (bt_row != nullptr && logical_blk < max_logical_blocks)
                ? bt_row[logical_blk]
                : logical_blk;
        } else {
            const int sel_id = active_blocks[sel_base + ki];
            if (sel_id < 0) continue;
            if (bt_row != nullptr) {
                if (sel_id >= max_logical_blocks) continue;
                logical_blk = sel_id;
                phys_blk = bt_row[sel_id];
            } else {
                phys_blk = sel_id;
                logical_blk = (logical_blocks != nullptr) ? logical_blocks[sel_base + ki] : sel_id;
            }
        }
        if (phys_blk < 0 || phys_blk >= num_blocks || logical_blk < 0) continue;

        for (int off = 0; off < page_size; ++off) {
            const int t = logical_blk * page_size + off;
            if (t >= seq_len || t > q_pos) continue;

            const int64_t slot = static_cast<int64_t>(phys_blk) * page_size + off;
            const uint8_t* __restrict__ cp = c_pool_packed + slot * c_bpt;
            const __half* __restrict__ cs = c_pool_scales + slot * n_groups;

            float c_vals[N_C];
            float c_dot = 0.0f;
            if (lane_active) {
                #pragma unroll
                for (int i = 0; i < N_C; ++i) {
                    const int d = d_base + i;
                    float cv = 0.0f;
                    if (d < d_c) {
                        const float sc = __half2float(sparse_ldg_half(cs + (d / GROUP_SIZE)));
                        if (d < n_high) {
                            const uint8_t byte_v = sparse_ldg_u8(cp + (d >> 1));
                            const uint32_t nib = ((d & 1) == 0) ? (byte_v & 0xFu) : ((byte_v >> 4) & 0xFu);
                            cv = fp4_e2m1_dequant_alu(nib) * sc;
                        } else {
                            const int ld = d - n_high;
                            const uint8_t byte_v = sparse_ldg_u8(cp + high_bytes + (ld >> 2));
                            const uint32_t code = (byte_v >> ((ld & 3) * 2)) & 3u;
                            cv = dual2p5_dequantize_2b(code) * sc;
                        }
                    }
                    c_vals[i] = cv;
                    c_dot = fmaf(q_c[i], cv, c_dot);
                }
            }
            float dot = c_dot;
            const int64_t kpe_base = slot * d_rope;
            if (d_r0 < d_rope) {
                dot = fmaf(qr0, sparse_load_f32(k_pe_pool, kpe_base + d_r0, kpe_dtype), dot);
            }
            if (d_r0 + 1 < d_rope) {
                dot = fmaf(qr1, sparse_load_f32(k_pe_pool, kpe_base + d_r0 + 1, kpe_dtype), dot);
            }
            if (d_r1 < d_rope) {
                dot = fmaf(qr2, sparse_load_f32(k_pe_pool, kpe_base + d_r1, kpe_dtype), dot);
            }
            if (d_r1 + 1 < d_rope) {
                dot = fmaf(qr3, sparse_load_f32(k_pe_pool, kpe_base + d_r1 + 1, kpe_dtype), dot);
            }

            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
            }
            dot *= attn_scale_log2;

            // BLASST online-max V-skip (identical log2 threshold to U10 kernels).
            if ((dot - m_i) < SPARSE_VSKIP_LOG2) continue;

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i > -INFINITY) ? sparse_fast_exp2f(m_i - m_new) : 0.0f;
            const float p = sparse_fast_exp2f(dot - m_new);
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;

            if (lane_active) {
                #pragma unroll
                for (int i = 0; i < N_C; ++i) {
                    o_c[i] = fmaf(o_c[i], alpha, p * c_vals[i]);
                }
            }
        }
    }

    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    if (lane_active) {
        #pragma unroll
        for (int i = 0; i < N_C; ++i) {
            const int d = d_base + i;
            if (d < d_c) {
                s_o[warp_id * DC_PAD + d] = o_c[i];
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_all) {
                m_all = s_m[w];
            }
        }
        float w_scale[4];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (s_l[w] > 0.0f && s_m[w] > -INFINITY)
                ? sparse_fast_exp2f(s_m[w] - m_all)
                : 0.0f;
            l_all = fmaf(w_scale[w], s_l[w], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const int64_t row_idx = (static_cast<int64_t>(b) * n_q_heads + qh) * m_q + m;
        const float scalar_gate = (gate_mode == 1)
            ? sparse_sigmoid(sparse_load_f32(attn_gate, row_idx, gate_dtype))
            : 1.0f;

        if (lane_active) {
            #pragma unroll
            for (int i = 0; i < N_C; ++i) {
                const int d = d_base + i;
                if (d < d_c) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        acc = fmaf(w_scale[w], s_o[w * DC_PAD + d], acc);
                    }
                    float val = acc * inv_l;
                    if (gate_mode == 1) {
                        val *= scalar_gate;
                    } else if (gate_mode == 2) {
                        val *= sparse_sigmoid(sparse_load_f32(attn_gate, qn_base + d, gate_dtype));
                    }
                    sparse_store_f32(out_ptr, qn_base + d, val, out_dtype);
                }
            }
        }
    }
}

template <int GROUP_SIZE, bool IS_FULL>
static void dispatch_mla_dual2p5_dim(
    int dc_pad,
    dim3 grid,
    cudaStream_t stream,
    const void* q_nope,
    const void* q_pe,
    const uint8_t* c_pool_packed,
    const __half* c_pool_scales,
    const void* k_pe_pool,
    const int32_t* active_blocks,
    const int32_t* block_table,
    const int32_t* logical_blocks,
    const void* seq_len_ptr,
    const void* q_pos_ptr,
    const void* attn_gate,
    void* out_ptr,
    int n_q_heads,
    int m_q,
    int d_c,
    int n_high,
    int d_rope,
    int n_groups,
    int c_bpt,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
#define LAUNCH_DUAL2P5(DP)                                                                      \
    mla_dual2p5_decode_kernel<DP, GROUP_SIZE, IS_FULL><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>( \
        q_nope, q_pe, c_pool_packed, c_pool_scales, k_pe_pool, active_blocks, block_table,      \
        logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr, n_q_heads, m_q, d_c,        \
        n_high, d_rope, n_groups, c_bpt, k_blk, num_blocks, max_logical_blocks, page_size,      \
        seq_len_count, seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, kpe_dtype, gate_dtype,     \
        gate_mode, out_dtype, attn_scale)
    if (dc_pad == 64) {
        LAUNCH_DUAL2P5(64);
    } else if (dc_pad == 128) {
        LAUNCH_DUAL2P5(128);
    } else if (dc_pad == 256) {
        LAUNCH_DUAL2P5(256);
    } else {
        LAUNCH_DUAL2P5(512);
    }
#undef LAUNCH_DUAL2P5
}

template <int K_BITS, int V_BITS>
static void dispatch_r4_sparse_dim(
    int padded_dim,
    dim3 grid,
    cudaStream_t stream,
    const void* q_in,
    const uint8_t* k_pool_packed,
    const __half* k_pool_scales,
    const uint8_t* v_pool_packed,
    const __half* v_pool_scales,
    const int32_t* selected_blocks,
    const int32_t* block_table,
    const int32_t* logical_blocks,
    const void* seq_len_ptr,
    const void* q_pos_ptr,
    const void* attn_gate,
    void* out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int m_q,
    int head_dim,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int k_bpt,
    int v_bpt,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_is_rotated,
    int q_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    if (padded_dim == 64) {
        r4kv_sparse_block_decode_kernel<64, K_BITS, V_BITS><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            selected_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            n_q_heads, n_kv_heads, m_q, head_dim, k_blk, num_blocks, max_logical_blocks, page_size,
            k_bpt, v_bpt, seq_len_count, seq_is_i64, q_pos_is_i64, q_is_rotated,
            q_dtype, gate_dtype, gate_mode, out_dtype, attn_scale);
    } else if (padded_dim == 128) {
        r4kv_sparse_block_decode_kernel<128, K_BITS, V_BITS><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            selected_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            n_q_heads, n_kv_heads, m_q, head_dim, k_blk, num_blocks, max_logical_blocks, page_size,
            k_bpt, v_bpt, seq_len_count, seq_is_i64, q_pos_is_i64, q_is_rotated,
            q_dtype, gate_dtype, gate_mode, out_dtype, attn_scale);
    } else if (padded_dim == 256) {
        r4kv_sparse_block_decode_kernel<256, K_BITS, V_BITS><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            selected_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            n_q_heads, n_kv_heads, m_q, head_dim, k_blk, num_blocks, max_logical_blocks, page_size,
            k_bpt, v_bpt, seq_len_count, seq_is_i64, q_pos_is_i64, q_is_rotated,
            q_dtype, gate_dtype, gate_mode, out_dtype, attn_scale);
    } else {
        r4kv_sparse_block_decode_kernel<512, K_BITS, V_BITS><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
            selected_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            n_q_heads, n_kv_heads, m_q, head_dim, k_blk, num_blocks, max_logical_blocks, page_size,
            k_bpt, v_bpt, seq_len_count, seq_is_i64, q_pos_is_i64, q_is_rotated,
            q_dtype, gate_dtype, gate_mode, out_dtype, attn_scale);
    }
}

template <int GROUP_SIZE, bool IS_FULL, bool SPLIT_K>
static void dispatch_mla_fp4_dim(
    int dc_pad,
    dim3 grid,
    cudaStream_t stream,
    const void* q_nope,
    const void* q_pe,
    const uint8_t* c_pool_packed,
    const __half* c_pool_scales,
    const void* k_pe_pool,
    const int32_t* active_blocks,
    const int32_t* block_table,
    const int32_t* logical_blocks,
    const void* seq_len_ptr,
    const void* q_pos_ptr,
    const void* attn_gate,
    void* out_ptr,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int num_splits,
    int n_q_heads,
    int m_q,
    int d_c,
    int d_rope,
    int n_groups,
    int k_blk,
    int num_blocks,
    int max_logical_blocks,
    int page_size,
    int seq_len_count,
    int seq_is_i64,
    int q_pos_is_i64,
    int q_dtype,
    int qpe_dtype,
    int kpe_dtype,
    int gate_dtype,
    int gate_mode,
    int out_dtype,
    float attn_scale) {
    if (dc_pad == 64) {
        mla_fp4_decode_kernel<64, GROUP_SIZE, IS_FULL, SPLIT_K><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_nope, q_pe, c_pool_packed, c_pool_scales, k_pe_pool,
            active_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            partial_o, partial_m, partial_l, num_splits,
            n_q_heads, m_q, d_c, d_rope, n_groups, k_blk, num_blocks, max_logical_blocks, page_size,
            seq_len_count, seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, attn_scale);
    } else if (dc_pad == 128) {
        mla_fp4_decode_kernel<128, GROUP_SIZE, IS_FULL, SPLIT_K><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_nope, q_pe, c_pool_packed, c_pool_scales, k_pe_pool,
            active_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            partial_o, partial_m, partial_l, num_splits,
            n_q_heads, m_q, d_c, d_rope, n_groups, k_blk, num_blocks, max_logical_blocks, page_size,
            seq_len_count, seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, attn_scale);
    } else if (dc_pad == 256) {
        mla_fp4_decode_kernel<256, GROUP_SIZE, IS_FULL, SPLIT_K><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_nope, q_pe, c_pool_packed, c_pool_scales, k_pe_pool,
            active_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            partial_o, partial_m, partial_l, num_splits,
            n_q_heads, m_q, d_c, d_rope, n_groups, k_blk, num_blocks, max_logical_blocks, page_size,
            seq_len_count, seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, attn_scale);
    } else {
        mla_fp4_decode_kernel<512, GROUP_SIZE, IS_FULL, SPLIT_K><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            q_nope, q_pe, c_pool_packed, c_pool_scales, k_pe_pool,
            active_blocks, block_table, logical_blocks, seq_len_ptr, q_pos_ptr, attn_gate, out_ptr,
            partial_o, partial_m, partial_l, num_splits,
            n_q_heads, m_q, d_c, d_rope, n_groups, k_blk, num_blocks, max_logical_blocks, page_size,
            seq_len_count, seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, attn_scale);
    }
}

static inline int resolve_gate_mode(
    const c10::optional<torch::Tensor>& attn_gate_opt,
    int64_t expected_elems,
    int64_t expected_scalar_elems,
    torch::Tensor& gate_c,
    int& gate_dtype) {
    if (!attn_gate_opt.has_value() || attn_gate_opt->numel() == 0) {
        return 0;
    }
    gate_c = attn_gate_opt->contiguous();
    gate_dtype = sparse_dtype_to_code(gate_c.scalar_type());
    if (gate_c.numel() == expected_scalar_elems) {
        return 1;
    }
    TORCH_CHECK(
        gate_c.numel() == expected_elems,
        "attn_gate numel mismatch: got ", gate_c.numel(),
        ", expected ", expected_scalar_elems, " or ", expected_elems);
    return 2;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host C++ Entrypoints
// ---------------------------------------------------------------------------

std::vector<torch::Tensor> mate_cuda_qsa_hytopk_select(
    torch::Tensor q_idx,
    torch::Tensor k_blk_summary,
    torch::Tensor seq_len_tensor,
    int64_t page_size,
    int64_t top_k_blocks,
    int64_t n_sink_blocks,
    int64_t n_local_blocks,
    c10::optional<torch::Tensor> idx_weights_opt,
    double idx_scale,
    bool relu_scores,
    c10::optional<torch::Tensor> scores_buf_opt,
    c10::optional<torch::Tensor> out_indices_opt,
    c10::optional<torch::Tensor> out_scores_opt) {
    TORCH_CHECK(q_idx.is_cuda(), "q_idx must be a CUDA tensor");
    TORCH_CHECK(k_blk_summary.is_cuda(), "k_blk_summary must be a CUDA tensor");
    TORCH_CHECK(seq_len_tensor.is_cuda(), "seq_len_tensor must be a CUDA tensor");
    TORCH_CHECK(page_size >= 1, "page_size must be >= 1");
    TORCH_CHECK(top_k_blocks >= 1, "top_k_blocks must be >= 1");

    c10::cuda::CUDAGuard device_guard(q_idx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor q_c = q_idx.contiguous();
    bool squeezed_m = false;
    if (q_c.dim() == 3) {
        q_c = q_c.unsqueeze(1);
        squeezed_m = true;
    }
    TORCH_CHECK(q_c.dim() == 4, "q_idx must be 3D [B, H_q, D] or 4D [B, M_q, H_q, D]");

    torch::Tensor k_c = k_blk_summary.contiguous();
    int k_batch_stride = 1;
    if (k_c.dim() == 3) {
        k_c = k_c.unsqueeze(0);
        k_batch_stride = 0;
    }
    TORCH_CHECK(k_c.dim() == 4, "k_blk_summary must be 3D [N_blk, H_k, D] or 4D [B, N_blk, H_k, D]");

    const int64_t batch_size = q_c.size(0);
    const int64_t m_q = q_c.size(1);
    const int64_t h_idx_q = q_c.size(2);
    const int64_t d_idx = q_c.size(3);
    const int64_t n_blk_cap = k_c.size(1);
    const int64_t h_idx_k = k_c.size(2);
    TORCH_CHECK(k_c.size(3) == d_idx, "k_blk_summary D_idx mismatch");
    TORCH_CHECK(h_idx_q >= h_idx_k && (h_idx_q % h_idx_k) == 0, "H_idx_q must be divisible by H_idx_k");
    if (k_batch_stride == 1 && k_c.size(0) == 1 && batch_size > 1) {
        k_batch_stride = 0;
    }

    torch::Tensor seq_c = seq_len_tensor.contiguous();
    TORCH_CHECK(
        seq_c.scalar_type() == torch::kInt32 || seq_c.scalar_type() == torch::kInt64,
        "seq_len_tensor must be int32 or int64");
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    torch::Tensor w_c;
    int w_mode = 0;
    int w_dtype = 0;
    if (idx_weights_opt.has_value() && idx_weights_opt->numel() > 0) {
        w_c = idx_weights_opt->contiguous();
        w_dtype = sparse_dtype_to_code(w_c.scalar_type());
        if (w_c.numel() == h_idx_q) {
            w_mode = 1;
        } else {
            TORCH_CHECK(
                w_c.numel() == batch_size * m_q * h_idx_q,
                "idx_weights must have H_idx_q or B*M_q*H_idx_q elements");
            w_mode = 2;
        }
    }

    const float eff_scale = (idx_scale > 0.0)
        ? static_cast<float>(idx_scale)
        : (1.0f / sqrtf(static_cast<float>(d_idx)));

    torch::Tensor scores_buf;
    if (scores_buf_opt.has_value() && scores_buf_opt->numel() >= batch_size * m_q * n_blk_cap) {
        scores_buf = scores_buf_opt->contiguous();
    } else {
        scores_buf = torch::empty(
            {batch_size, m_q, n_blk_cap},
            torch::TensorOptions().dtype(torch::kFloat32).device(q_c.device()));
    }

    torch::Tensor out_indices;
    if (out_indices_opt.has_value() && out_indices_opt->numel() >= batch_size * m_q * top_k_blocks) {
        out_indices = out_indices_opt->contiguous();
    } else {
        out_indices = torch::empty(
            {batch_size, m_q, top_k_blocks},
            torch::TensorOptions().dtype(torch::kInt32).device(q_c.device()));
    }

    torch::Tensor out_scores;
    if (out_scores_opt.has_value() && out_scores_opt->numel() >= batch_size * m_q * top_k_blocks) {
        out_scores = out_scores_opt->contiguous();
    } else {
        out_scores = torch::empty(
            {batch_size, m_q, top_k_blocks},
            torch::TensorOptions().dtype(torch::kFloat32).device(q_c.device()));
    }

    const int q_dtype = sparse_dtype_to_code(q_c.scalar_type());
    const int k_dtype = sparse_dtype_to_code(k_c.scalar_type());
    const int use_q_smem = (h_idx_q * d_idx <= 4096) ? 1 : 0;
    const size_t smem_bytes = use_q_smem
        ? static_cast<size_t>(h_idx_q * d_idx) * sizeof(float)
        : 0u;

    if (n_blk_cap > 0) {
        dim3 grid1(
            static_cast<unsigned int>((n_blk_cap + 15) / 16),
            static_cast<unsigned int>(m_q),
            static_cast<unsigned int>(batch_size));
        qsa_hytopk_score_kernel<<<grid1, 128, smem_bytes, stream>>>(
            q_c.data_ptr(),
            k_c.data_ptr(),
            seq_c.data_ptr(),
            (w_mode > 0) ? w_c.data_ptr() : nullptr,
            scores_buf.data_ptr<float>(),
            static_cast<int>(batch_size),
            static_cast<int>(m_q),
            static_cast<int>(h_idx_q),
            static_cast<int>(h_idx_k),
            static_cast<int>(d_idx),
            static_cast<int>(n_blk_cap),
            k_batch_stride,
            static_cast<int>(seq_c.numel()),
            seq_is_i64,
            static_cast<int>(page_size),
            q_dtype,
            k_dtype,
            w_dtype,
            w_mode,
            eff_scale,
            relu_scores ? 1 : 0,
            use_q_smem);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    dim3 grid2(static_cast<unsigned int>(m_q), static_cast<unsigned int>(batch_size));
    sparse_radix_topk_select_kernel<<<grid2, SPARSE_TOPK_THREADS, 0, stream>>>(
        scores_buf.data_ptr<float>(),
        seq_c.data_ptr(),
        out_indices.data_ptr<int32_t>(),
        out_scores.data_ptr<float>(),
        static_cast<int>(m_q),
        static_cast<int>(n_blk_cap),
        static_cast<int>(seq_c.numel()),
        seq_is_i64,
        static_cast<int>(page_size),
        static_cast<int>(top_k_blocks),
        static_cast<int>(n_sink_blocks),
        static_cast<int>(n_local_blocks));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (squeezed_m) {
        return {out_indices.squeeze(1), out_scores.squeeze(1)};
    }
    return {out_indices, out_scores};
}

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
    int64_t page_size,
    bool q_is_rotated,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> logical_blocks_opt,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q_in.is_cuda(), "q_in must be a CUDA tensor");
    TORCH_CHECK(k_pool_packed.is_cuda() && v_pool_packed.is_cuda(), "R4KV pools must be CUDA tensors");
    TORCH_CHECK(k_bits == 2 || k_bits == 4, "k_bits must be 2 or 4");
    TORCH_CHECK(v_bits == 2 || v_bits == 4, "v_bits must be 2 or 4");
    TORCH_CHECK(page_size >= 1, "page_size must be >= 1");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor q_c = q_in.contiguous();
    bool squeezed_m = false;
    if (q_c.dim() == 3) {
        q_c = q_c.unsqueeze(2);
        squeezed_m = true;
    }
    TORCH_CHECK(q_c.dim() == 4, "q_in must be [B, H_q, M_q, D] or [B, H_q, D]");

    const int64_t batch_size = q_c.size(0);
    const int64_t n_q_heads = q_c.size(1);
    const int64_t m_q = q_c.size(2);
    const int64_t head_dim = q_c.size(3);
    const int padded_dim = sparse_padded_dim(head_dim);
    const int k_bpt = (padded_dim * static_cast<int>(k_bits)) / 8;
    const int v_bpt = (padded_dim * static_cast<int>(v_bits)) / 8;

    torch::Tensor kp_c = k_pool_packed.contiguous();
    torch::Tensor ks_c = k_pool_scales.contiguous();
    torch::Tensor vp_c = v_pool_packed.contiguous();
    torch::Tensor vs_c = v_pool_scales.contiguous();
    TORCH_CHECK(kp_c.dim() == 4, "k_pool_packed must be [num_blocks, H_kv, page_size, k_bpt]");
    const int64_t num_blocks = kp_c.size(0);
    const int64_t n_kv_heads = kp_c.size(1);
    TORCH_CHECK(n_q_heads >= n_kv_heads && (n_q_heads % n_kv_heads) == 0, "H_q must be divisible by H_kv");
    TORCH_CHECK(kp_c.size(2) == page_size && kp_c.size(3) == k_bpt, "k_pool_packed shape mismatch");
    TORCH_CHECK(vp_c.size(2) == page_size && vp_c.size(3) == v_bpt, "v_pool_packed shape mismatch");

    torch::Tensor sel_c = selected_blocks.contiguous();
    if (sel_c.dim() == 2) {
        sel_c = sel_c.unsqueeze(1);
    }
    TORCH_CHECK(sel_c.dim() == 3 && sel_c.scalar_type() == torch::kInt32, "selected_blocks must be int32 [B, M_q, K_blk]");
    const int64_t k_blk = sel_c.size(2);

    torch::Tensor bt_c;
    int max_logical_blocks = 0;
    if (block_table_opt.has_value() && block_table_opt->numel() > 0) {
        bt_c = block_table_opt->contiguous();
        TORCH_CHECK(bt_c.scalar_type() == torch::kInt32, "block_table must be int32");
        max_logical_blocks = static_cast<int>(bt_c.size(-1));
    }

    torch::Tensor lblk_c;
    if (logical_blocks_opt.has_value() && logical_blocks_opt->numel() > 0) {
        lblk_c = logical_blocks_opt->contiguous();
        if (lblk_c.dim() == 2) lblk_c = lblk_c.unsqueeze(1);
        TORCH_CHECK(lblk_c.scalar_type() == torch::kInt32, "logical_blocks must be int32");
    }

    torch::Tensor seq_c = seq_len_tensor.contiguous();
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    torch::Tensor qpos_c;
    int q_pos_is_i64 = 0;
    if (q_pos_opt.has_value() && q_pos_opt->numel() > 0) {
        qpos_c = q_pos_opt->contiguous();
        q_pos_is_i64 = (qpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }

    torch::Tensor gate_c;
    int gate_dtype = 0;
    const int gate_mode = resolve_gate_mode(
        attn_gate_opt,
        batch_size * n_q_heads * m_q * head_dim,
        batch_size * n_q_heads * m_q,
        gate_c,
        gate_dtype);

    torch::Tensor out;
    if (out_opt.has_value() && out_opt->numel() == batch_size * n_q_heads * m_q * head_dim) {
        out = out_opt->contiguous();
    } else {
        out = torch::empty(
            {batch_size, n_q_heads, m_q, head_dim},
            torch::TensorOptions().dtype(q_c.scalar_type()).device(q_c.device()));
    }

    const int q_dtype = sparse_dtype_to_code(q_c.scalar_type());
    const int out_dtype = sparse_dtype_to_code(out.scalar_type());
    dim3 grid(
        static_cast<unsigned int>(n_q_heads),
        static_cast<unsigned int>(m_q),
        static_cast<unsigned int>(batch_size));

    if (k_bits == 4 && v_bits == 4) {
        dispatch_r4_sparse_dim<4, 4>(
            padded_dim, grid, stream,
            q_c.data_ptr(), kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr()),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), static_cast<int>(m_q),
            static_cast<int>(head_dim), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), k_bpt, v_bpt,
            static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_is_rotated ? 1 : 0,
            q_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else if (k_bits == 4 && v_bits == 2) {
        dispatch_r4_sparse_dim<4, 2>(
            padded_dim, grid, stream,
            q_c.data_ptr(), kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr()),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), static_cast<int>(m_q),
            static_cast<int>(head_dim), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), k_bpt, v_bpt,
            static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_is_rotated ? 1 : 0,
            q_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else if (k_bits == 2 && v_bits == 4) {
        dispatch_r4_sparse_dim<2, 4>(
            padded_dim, grid, stream,
            q_c.data_ptr(), kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr()),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), static_cast<int>(m_q),
            static_cast<int>(head_dim), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), k_bpt, v_bpt,
            static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_is_rotated ? 1 : 0,
            q_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else {
        dispatch_r4_sparse_dim<2, 2>(
            padded_dim, grid, stream,
            q_c.data_ptr(), kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr()),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), static_cast<int>(m_q),
            static_cast<int>(head_dim), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), k_bpt, v_bpt,
            static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_is_rotated ? 1 : 0,
            q_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return squeezed_m ? out.squeeze(2) : out;
}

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
    int64_t page_size,
    bool q_is_rotated,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> logical_blocks_opt,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    c10::optional<torch::Tensor> out_opt) {
    return {mate_cuda_r4kv_sparse_block_decode(
        q_in, k_pool_packed, k_pool_scales, v_pool_packed, v_pool_scales,
        selected_blocks, seq_len_tensor, k_bits, v_bits, attn_scale, page_size,
        q_is_rotated, block_table_opt, logical_blocks_opt, q_pos_opt, attn_gate_opt, out_opt)};
}

std::vector<torch::Tensor> mate_cuda_mla_indexpool_select(
    torch::Tensor q_idx,
    torch::Tensor k_pool_summary,
    torch::Tensor seq_len_tensor,
    int64_t page_size,
    int64_t top_k_blocks,
    int64_t n_sink_blocks,
    int64_t n_local_blocks,
    c10::optional<torch::Tensor> q_pe_idx_opt,
    c10::optional<torch::Tensor> k_pe_summary_opt,
    c10::optional<torch::Tensor> idx_weights_opt,
    double idx_scale,
    bool relu_scores,
    c10::optional<torch::Tensor> scores_buf_opt,
    c10::optional<torch::Tensor> out_indices_opt,
    c10::optional<torch::Tensor> out_scores_opt) {
    TORCH_CHECK(q_idx.is_cuda(), "q_idx must be a CUDA tensor");
    TORCH_CHECK(k_pool_summary.is_cuda(), "k_pool_summary must be a CUDA tensor");
    TORCH_CHECK(seq_len_tensor.is_cuda(), "seq_len_tensor must be a CUDA tensor");

    c10::cuda::CUDAGuard device_guard(q_idx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor q_c = q_idx.contiguous();
    if (q_c.dim() == 3) {
        q_c = q_c.unsqueeze(2);  // [B, M_q, 1, D_pool]
    }
    TORCH_CHECK(q_c.dim() == 4, "q_idx must be [B, M_q, H_idx, D_pool] or [B, M_q, D_pool]");

    torch::Tensor k_c = k_pool_summary.contiguous();
    int k_batch_stride = 1;
    if (k_c.dim() == 2) {
        k_c = k_c.unsqueeze(0);
        k_batch_stride = 0;
    }
    TORCH_CHECK(k_c.dim() == 3, "k_pool_summary must be [B, N_blk, D_pool] or [N_blk, D_pool]");

    const int64_t batch_size = q_c.size(0);
    const int64_t m_q = q_c.size(1);
    const int64_t h_idx = q_c.size(2);
    const int64_t d_pool = q_c.size(3);
    const int64_t n_blk_cap = k_c.size(1);
    TORCH_CHECK(k_c.size(2) == d_pool, "k_pool_summary D_pool mismatch");
    if (k_batch_stride == 1 && k_c.size(0) == 1 && batch_size > 1) {
        k_batch_stride = 0;
    }

    int has_pe = 0;
    int64_t d_rope = 0;
    int qpe_dtype = 0;
    int kpe_dtype = 0;
    int kpe_batch_stride = 0;
    torch::Tensor qpe_c;
    torch::Tensor kpe_c;
    if (q_pe_idx_opt.has_value() && q_pe_idx_opt->numel() > 0 &&
        k_pe_summary_opt.has_value() && k_pe_summary_opt->numel() > 0) {
        qpe_c = q_pe_idx_opt->contiguous();
        if (qpe_c.dim() == 3) qpe_c = qpe_c.unsqueeze(2);
        kpe_c = k_pe_summary_opt->contiguous();
        kpe_batch_stride = 1;
        if (kpe_c.dim() == 2) {
            kpe_c = kpe_c.unsqueeze(0);
            kpe_batch_stride = 0;
        }
        if (kpe_batch_stride == 1 && kpe_c.size(0) == 1 && batch_size > 1) {
            kpe_batch_stride = 0;
        }
        d_rope = qpe_c.size(3);
        TORCH_CHECK(kpe_c.size(2) == d_rope, "k_pe_summary D_rope mismatch");
        qpe_dtype = sparse_dtype_to_code(qpe_c.scalar_type());
        kpe_dtype = sparse_dtype_to_code(kpe_c.scalar_type());
        has_pe = 1;
    }

    torch::Tensor w_c;
    int w_mode = 0;
    int w_dtype = 0;
    if (idx_weights_opt.has_value() && idx_weights_opt->numel() > 0) {
        w_c = idx_weights_opt->contiguous();
        w_dtype = sparse_dtype_to_code(w_c.scalar_type());
        w_mode = (w_c.numel() == h_idx) ? 1 : 2;
    }

    torch::Tensor seq_c = seq_len_tensor.contiguous();
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    const float eff_scale = (idx_scale > 0.0)
        ? static_cast<float>(idx_scale)
        : (1.0f / sqrtf(static_cast<float>(d_pool + d_rope)));

    torch::Tensor scores_buf;
    if (scores_buf_opt.has_value() && scores_buf_opt->numel() >= batch_size * m_q * n_blk_cap) {
        scores_buf = scores_buf_opt->contiguous();
    } else if (n_blk_cap > 0) {
        scores_buf = sparse_get_cached_scores_buf(
            q_c.device(), batch_size, m_q, n_blk_cap, stream);
    } else {
        scores_buf = torch::empty(
            {batch_size, m_q, n_blk_cap},
            torch::TensorOptions().dtype(torch::kFloat32).device(q_c.device()));
    }

    torch::Tensor out_indices;
    if (out_indices_opt.has_value() && out_indices_opt->numel() >= batch_size * m_q * top_k_blocks) {
        out_indices = out_indices_opt->contiguous();
    } else {
        out_indices = torch::empty(
            {batch_size, m_q, top_k_blocks},
            torch::TensorOptions().dtype(torch::kInt32).device(q_c.device()));
    }

    torch::Tensor out_scores;
    if (out_scores_opt.has_value() && out_scores_opt->numel() >= batch_size * m_q * top_k_blocks) {
        out_scores = out_scores_opt->contiguous();
    } else {
        out_scores = torch::empty(
            {batch_size, m_q, top_k_blocks},
            torch::TensorOptions().dtype(torch::kFloat32).device(q_c.device()));
    }

    if (n_blk_cap > 0) {
        const int q_dt = sparse_dtype_to_code(q_c.scalar_type());
        const int k_dt = sparse_dtype_to_code(k_c.scalar_type());
        const int relu_i = relu_scores ? 1 : 0;
        if (d_pool <= 512 && (!has_pe || d_rope <= SPARSE_MAX_ROPE_DIM)) {
            dim3 grid1(
                static_cast<unsigned int>((n_blk_cap + 3) / 4),
                static_cast<unsigned int>(m_q),
                static_cast<unsigned int>(batch_size));
            if (d_pool <= 64) {
                mla_indexpool_score_reg_kernel<64><<<grid1, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr(),
                    has_pe ? qpe_c.data_ptr() : nullptr, has_pe ? kpe_c.data_ptr() : nullptr,
                    seq_c.data_ptr(), (w_mode > 0) ? w_c.data_ptr() : nullptr,
                    scores_buf.data_ptr<float>(),
                    static_cast<int>(batch_size), static_cast<int>(m_q), static_cast<int>(h_idx),
                    static_cast<int>(d_pool), static_cast<int>(d_rope), static_cast<int>(n_blk_cap),
                    k_batch_stride, kpe_batch_stride, static_cast<int>(seq_c.numel()), seq_is_i64,
                    static_cast<int>(page_size), q_dt, k_dt, qpe_dtype, kpe_dtype,
                    w_dtype, w_mode, has_pe, eff_scale, relu_i);
            } else if (d_pool <= 128) {
                mla_indexpool_score_reg_kernel<128><<<grid1, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr(),
                    has_pe ? qpe_c.data_ptr() : nullptr, has_pe ? kpe_c.data_ptr() : nullptr,
                    seq_c.data_ptr(), (w_mode > 0) ? w_c.data_ptr() : nullptr,
                    scores_buf.data_ptr<float>(),
                    static_cast<int>(batch_size), static_cast<int>(m_q), static_cast<int>(h_idx),
                    static_cast<int>(d_pool), static_cast<int>(d_rope), static_cast<int>(n_blk_cap),
                    k_batch_stride, kpe_batch_stride, static_cast<int>(seq_c.numel()), seq_is_i64,
                    static_cast<int>(page_size), q_dt, k_dt, qpe_dtype, kpe_dtype,
                    w_dtype, w_mode, has_pe, eff_scale, relu_i);
            } else if (d_pool <= 256) {
                mla_indexpool_score_reg_kernel<256><<<grid1, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr(),
                    has_pe ? qpe_c.data_ptr() : nullptr, has_pe ? kpe_c.data_ptr() : nullptr,
                    seq_c.data_ptr(), (w_mode > 0) ? w_c.data_ptr() : nullptr,
                    scores_buf.data_ptr<float>(),
                    static_cast<int>(batch_size), static_cast<int>(m_q), static_cast<int>(h_idx),
                    static_cast<int>(d_pool), static_cast<int>(d_rope), static_cast<int>(n_blk_cap),
                    k_batch_stride, kpe_batch_stride, static_cast<int>(seq_c.numel()), seq_is_i64,
                    static_cast<int>(page_size), q_dt, k_dt, qpe_dtype, kpe_dtype,
                    w_dtype, w_mode, has_pe, eff_scale, relu_i);
            } else {
                mla_indexpool_score_reg_kernel<512><<<grid1, 128, 0, stream>>>(
                    q_c.data_ptr(), k_c.data_ptr(),
                    has_pe ? qpe_c.data_ptr() : nullptr, has_pe ? kpe_c.data_ptr() : nullptr,
                    seq_c.data_ptr(), (w_mode > 0) ? w_c.data_ptr() : nullptr,
                    scores_buf.data_ptr<float>(),
                    static_cast<int>(batch_size), static_cast<int>(m_q), static_cast<int>(h_idx),
                    static_cast<int>(d_pool), static_cast<int>(d_rope), static_cast<int>(n_blk_cap),
                    k_batch_stride, kpe_batch_stride, static_cast<int>(seq_c.numel()), seq_is_i64,
                    static_cast<int>(page_size), q_dt, k_dt, qpe_dtype, kpe_dtype,
                    w_dtype, w_mode, has_pe, eff_scale, relu_i);
            }
        } else {
            dim3 grid1(
                static_cast<unsigned int>((n_blk_cap + 15) / 16),
                static_cast<unsigned int>(m_q),
                static_cast<unsigned int>(batch_size));
            mla_indexpool_score_kernel<<<grid1, 128, 0, stream>>>(
                q_c.data_ptr(),
                k_c.data_ptr(),
                has_pe ? qpe_c.data_ptr() : nullptr,
                has_pe ? kpe_c.data_ptr() : nullptr,
                seq_c.data_ptr(),
                (w_mode > 0) ? w_c.data_ptr() : nullptr,
                scores_buf.data_ptr<float>(),
                static_cast<int>(batch_size),
                static_cast<int>(m_q),
                static_cast<int>(h_idx),
                static_cast<int>(d_pool),
                static_cast<int>(d_rope),
                static_cast<int>(n_blk_cap),
                k_batch_stride,
                kpe_batch_stride,
                static_cast<int>(seq_c.numel()),
                seq_is_i64,
                static_cast<int>(page_size),
                q_dt,
                k_dt,
                qpe_dtype,
                kpe_dtype,
                w_dtype,
                w_mode,
                has_pe,
                eff_scale,
                relu_i);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    dim3 grid2(static_cast<unsigned int>(m_q), static_cast<unsigned int>(batch_size));
    sparse_radix_topk_select_kernel<<<grid2, SPARSE_TOPK_THREADS, 0, stream>>>(
        scores_buf.data_ptr<float>(),
        seq_c.data_ptr(),
        out_indices.data_ptr<int32_t>(),
        out_scores.data_ptr<float>(),
        static_cast<int>(m_q),
        static_cast<int>(n_blk_cap),
        static_cast<int>(seq_c.numel()),
        seq_is_i64,
        static_cast<int>(page_size),
        static_cast<int>(top_k_blocks),
        static_cast<int>(n_sink_blocks),
        static_cast<int>(n_local_blocks));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_indices, out_scores};
}

torch::Tensor mate_cuda_mla_sparse_decode(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor c_kv_pool,
    torch::Tensor k_pe_pool,
    torch::Tensor selected_blocks,
    torch::Tensor seq_len_tensor,
    double attn_scale,
    int64_t page_size,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> logical_blocks_opt,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q_nope.is_cuda() && q_pe.is_cuda(), "MLA queries must be CUDA tensors");
    TORCH_CHECK(c_kv_pool.is_cuda() && k_pe_pool.is_cuda(), "MLA pools must be CUDA tensors");

    c10::cuda::CUDAGuard device_guard(q_nope.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor qn_c = q_nope.contiguous();
    torch::Tensor qp_c = q_pe.contiguous();
    bool squeezed_m = false;
    if (qn_c.dim() == 3) {
        qn_c = qn_c.unsqueeze(2);
        qp_c = qp_c.unsqueeze(2);
        squeezed_m = true;
    }
    const int64_t batch_size = qn_c.size(0);
    const int64_t n_q_heads = qn_c.size(1);
    const int64_t m_q = qn_c.size(2);
    const int64_t d_c = qn_c.size(3);
    const int64_t d_rope = qp_c.size(3);
    TORCH_CHECK(d_rope <= SPARSE_MAX_ROPE_DIM, "d_rope must be <= 128");
    const int dc_pad = sparse_padded_dim(d_c);

    torch::Tensor c_c = c_kv_pool.contiguous();
    torch::Tensor kpe_c = k_pe_pool.contiguous();
    const int64_t num_blocks = c_c.size(0);

    torch::Tensor sel_c = selected_blocks.contiguous();
    if (sel_c.dim() == 2) sel_c = sel_c.unsqueeze(1);
    const int64_t k_blk = sel_c.size(2);

    torch::Tensor bt_c;
    int max_logical_blocks = 0;
    if (block_table_opt.has_value() && block_table_opt->numel() > 0) {
        bt_c = block_table_opt->contiguous();
        max_logical_blocks = static_cast<int>(bt_c.size(-1));
    }

    torch::Tensor lblk_c;
    if (logical_blocks_opt.has_value() && logical_blocks_opt->numel() > 0) {
        lblk_c = logical_blocks_opt->contiguous();
        if (lblk_c.dim() == 2) lblk_c = lblk_c.unsqueeze(1);
    }

    torch::Tensor seq_c = seq_len_tensor.contiguous();
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    torch::Tensor qpos_c;
    int q_pos_is_i64 = 0;
    if (q_pos_opt.has_value() && q_pos_opt->numel() > 0) {
        qpos_c = q_pos_opt->contiguous();
        q_pos_is_i64 = (qpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }

    torch::Tensor gate_c;
    int gate_dtype = 0;
    const int gate_mode = resolve_gate_mode(
        attn_gate_opt,
        batch_size * n_q_heads * m_q * d_c,
        batch_size * n_q_heads * m_q,
        gate_c,
        gate_dtype);

    torch::Tensor out;
    if (out_opt.has_value() && out_opt->numel() == batch_size * n_q_heads * m_q * d_c) {
        out = out_opt->contiguous();
    } else {
        out = torch::empty(
            {batch_size, n_q_heads, m_q, d_c},
            torch::TensorOptions().dtype(qn_c.scalar_type()).device(qn_c.device()));
    }

    dim3 grid(
        static_cast<unsigned int>(n_q_heads),
        static_cast<unsigned int>(m_q),
        static_cast<unsigned int>(batch_size));

    const int q_dtype = sparse_dtype_to_code(qn_c.scalar_type());
    const int qpe_dtype = sparse_dtype_to_code(qp_c.scalar_type());
    const int c_dtype = sparse_dtype_to_code(c_c.scalar_type());
    const int kpe_dtype = sparse_dtype_to_code(kpe_c.scalar_type());
    const int out_dtype = sparse_dtype_to_code(out.scalar_type());

    if (dc_pad == 64) {
        mla_sparse_decode_kernel<64><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            qn_c.data_ptr(), qp_c.data_ptr(), c_c.data_ptr(), kpe_c.data_ptr(),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(m_q), static_cast<int>(d_c),
            static_cast<int>(d_rope), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), static_cast<int>(seq_c.numel()),
            seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, c_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else if (dc_pad == 128) {
        mla_sparse_decode_kernel<128><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            qn_c.data_ptr(), qp_c.data_ptr(), c_c.data_ptr(), kpe_c.data_ptr(),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(m_q), static_cast<int>(d_c),
            static_cast<int>(d_rope), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), static_cast<int>(seq_c.numel()),
            seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, c_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else if (dc_pad == 256) {
        mla_sparse_decode_kernel<256><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            qn_c.data_ptr(), qp_c.data_ptr(), c_c.data_ptr(), kpe_c.data_ptr(),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(m_q), static_cast<int>(d_c),
            static_cast<int>(d_rope), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), static_cast<int>(seq_c.numel()),
            seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, c_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    } else {
        mla_sparse_decode_kernel<512><<<grid, SPARSE_ATTN_THREADS, 0, stream>>>(
            qn_c.data_ptr(), qp_c.data_ptr(), c_c.data_ptr(), kpe_c.data_ptr(),
            sel_c.data_ptr<int32_t>(), bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr,
            lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr,
            seq_c.data_ptr(), qpos_c.defined() ? qpos_c.data_ptr() : nullptr,
            (gate_mode > 0) ? gate_c.data_ptr() : nullptr, out.data_ptr(),
            static_cast<int>(n_q_heads), static_cast<int>(m_q), static_cast<int>(d_c),
            static_cast<int>(d_rope), static_cast<int>(k_blk), static_cast<int>(num_blocks),
            max_logical_blocks, static_cast<int>(page_size), static_cast<int>(seq_c.numel()),
            seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype, c_dtype, kpe_dtype,
            gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return squeezed_m ? out.squeeze(2) : out;
}

void mate_cuda_mla_fp4_pack(
    torch::Tensor c_kv_in,
    torch::Tensor k_pe_in,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor slot_mapping,
    int64_t page_size,
    int64_t group_size) {
    TORCH_CHECK(c_kv_in.is_cuda() && k_pe_in.is_cuda(), "c_kv_in and k_pe_in must be CUDA tensors");
    TORCH_CHECK(
        c_pool_packed.is_cuda() && c_pool_scales.is_cuda() && k_pe_pool.is_cuda(),
        "FP4 MLA pool tensors must be CUDA tensors");
    TORCH_CHECK(group_size == 16 || group_size == 32, "group_size must be 16 or 32");

    c10::cuda::CUDAGuard device_guard(c_kv_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor c_in = c_kv_in.contiguous();
    torch::Tensor kpe_in = k_pe_in.contiguous();
    torch::Tensor slot_c = slot_mapping.contiguous();

    const int64_t d_c = c_in.size(-1);
    const int64_t d_rope = kpe_in.size(-1);
    const int64_t n_tokens = c_in.numel() / d_c;
    TORCH_CHECK((d_c % group_size) == 0, "d_c must be divisible by group_size");
    TORCH_CHECK(kpe_in.numel() / d_rope == n_tokens, "k_pe_in token count mismatch");
    TORCH_CHECK(slot_c.numel() == n_tokens, "slot_mapping token count mismatch");

    const int64_t n_groups = d_c / group_size;
    const int64_t total_slots = c_pool_packed.size(0) * page_size;
    const int slot_is_i64 = (slot_c.scalar_type() == torch::kInt64) ? 1 : 0;

    if (n_tokens == 0) return;

    dim3 grid(static_cast<unsigned int>(n_tokens));
    if (group_size == 16) {
        mla_fp4_pack_kernel<16><<<grid, 128, 0, stream>>>(
            c_in.data_ptr(),
            kpe_in.data_ptr(),
            c_pool_packed.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(c_pool_scales.data_ptr()),
            k_pe_pool.data_ptr(),
            slot_c.data_ptr(),
            static_cast<int>(n_tokens),
            static_cast<int>(d_c),
            static_cast<int>(d_rope),
            static_cast<int>(n_groups),
            static_cast<int>(total_slots),
            sparse_dtype_to_code(c_in.scalar_type()),
            sparse_dtype_to_code(kpe_in.scalar_type()),
            sparse_dtype_to_code(k_pe_pool.scalar_type()),
            slot_is_i64);
    } else {
        mla_fp4_pack_kernel<32><<<grid, 128, 0, stream>>>(
            c_in.data_ptr(),
            kpe_in.data_ptr(),
            c_pool_packed.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(c_pool_scales.data_ptr()),
            k_pe_pool.data_ptr(),
            slot_c.data_ptr(),
            static_cast<int>(n_tokens),
            static_cast<int>(d_c),
            static_cast<int>(d_rope),
            static_cast<int>(n_groups),
            static_cast<int>(total_slots),
            sparse_dtype_to_code(c_in.scalar_type()),
            sparse_dtype_to_code(kpe_in.scalar_type()),
            sparse_dtype_to_code(k_pe_pool.scalar_type()),
            slot_is_i64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_mla_fp4_decode(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor seq_len_tensor,
    double attn_scale,
    int64_t csa2_mode,
    int64_t page_size,
    int64_t group_size,
    int64_t top_k_blocks,
    int64_t n_sink_blocks,
    int64_t n_local_blocks,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> logical_blocks_opt,
    c10::optional<torch::Tensor> cached_block_indices_opt,
    c10::optional<torch::Tensor> q_idx_opt,
    c10::optional<torch::Tensor> k_pool_summary_opt,
    c10::optional<torch::Tensor> q_pe_idx_opt,
    c10::optional<torch::Tensor> k_pe_summary_opt,
    c10::optional<torch::Tensor> idx_weights_opt,
    double idx_scale,
    bool relu_scores,
    c10::optional<torch::Tensor> scores_buf_opt,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q_nope.is_cuda() && q_pe.is_cuda(), "MLA queries must be CUDA tensors");
    TORCH_CHECK(
        c_pool_packed.is_cuda() && c_pool_scales.is_cuda() && k_pe_pool.is_cuda(),
        "FP4 MLA pools must be CUDA tensors");
    TORCH_CHECK(group_size == 16 || group_size == 32, "group_size must be 16 or 32");
    TORCH_CHECK(
        csa2_mode == CSA2_FULL || csa2_mode == CSA2_REINDEX || csa2_mode == CSA2_REUSE,
        "csa2_mode must be 0 (FULL), 1 (REINDEX), or 2 (REUSE)");

    c10::cuda::CUDAGuard device_guard(q_nope.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor qn_c = q_nope.contiguous();
    torch::Tensor qp_c = q_pe.contiguous();
    bool squeezed_m = false;
    if (qn_c.dim() == 3) {
        qn_c = qn_c.unsqueeze(2);
        qp_c = qp_c.unsqueeze(2);
        squeezed_m = true;
    }

    const int64_t batch_size = qn_c.size(0);
    const int64_t n_q_heads = qn_c.size(1);
    const int64_t m_q = qn_c.size(2);
    const int64_t d_c = qn_c.size(3);
    const int64_t d_rope = qp_c.size(3);
    TORCH_CHECK(d_rope <= SPARSE_MAX_ROPE_DIM, "d_rope must be <= 128");
    TORCH_CHECK((d_c % group_size) == 0, "d_c must be divisible by group_size");
    const int dc_pad = sparse_padded_dim(d_c);
    const int n_groups = static_cast<int>(d_c / group_size);

    torch::Tensor cp_c = c_pool_packed.contiguous();
    torch::Tensor cs_c = c_pool_scales.contiguous();
    torch::Tensor kpe_c = k_pe_pool.contiguous();
    const int64_t num_blocks = cp_c.size(0);

    torch::Tensor active_blk;
    int64_t k_blk = top_k_blocks;
    if (csa2_mode == CSA2_REINDEX) {
        TORCH_CHECK(
            q_idx_opt.has_value() && k_pool_summary_opt.has_value(),
            "CSA2_REINDEX requires q_idx_opt and k_pool_summary_opt");
        auto sel_res = mate_cuda_mla_indexpool_select(
            *q_idx_opt,
            *k_pool_summary_opt,
            seq_len_tensor,
            page_size,
            top_k_blocks,
            n_sink_blocks,
            n_local_blocks,
            q_pe_idx_opt,
            k_pe_summary_opt,
            idx_weights_opt,
            idx_scale,
            relu_scores,
            scores_buf_opt,
            cached_block_indices_opt,
            c10::nullopt);
        active_blk = sel_res[0].contiguous();
        if (active_blk.dim() == 2) active_blk = active_blk.unsqueeze(1);
        k_blk = active_blk.size(2);
    } else if (csa2_mode == CSA2_REUSE) {
        TORCH_CHECK(
            cached_block_indices_opt.has_value() && cached_block_indices_opt->numel() > 0,
            "CSA2_REUSE requires cached_block_indices_opt");
        active_blk = cached_block_indices_opt->contiguous();
        if (active_blk.dim() == 2) active_blk = active_blk.unsqueeze(1);
        k_blk = active_blk.size(2);
    }

    torch::Tensor bt_c;
    int max_logical_blocks = 0;
    if (block_table_opt.has_value() && block_table_opt->numel() > 0) {
        bt_c = block_table_opt->contiguous();
        max_logical_blocks = static_cast<int>(bt_c.size(-1));
    }

    torch::Tensor lblk_c;
    if (logical_blocks_opt.has_value() && logical_blocks_opt->numel() > 0) {
        lblk_c = logical_blocks_opt->contiguous();
        if (lblk_c.dim() == 2) lblk_c = lblk_c.unsqueeze(1);
    }

    torch::Tensor seq_c = seq_len_tensor.contiguous();
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    torch::Tensor qpos_c;
    int q_pos_is_i64 = 0;
    if (q_pos_opt.has_value() && q_pos_opt->numel() > 0) {
        qpos_c = q_pos_opt->contiguous();
        q_pos_is_i64 = (qpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }

    torch::Tensor gate_c;
    int gate_dtype = 0;
    const int gate_mode = resolve_gate_mode(
        attn_gate_opt,
        batch_size * n_q_heads * m_q * d_c,
        batch_size * n_q_heads * m_q,
        gate_c,
        gate_dtype);

    torch::Tensor out;
    if (out_opt.has_value() && out_opt->numel() == batch_size * n_q_heads * m_q * d_c) {
        out = out_opt->contiguous();
    } else {
        out = torch::empty(
            {batch_size, n_q_heads, m_q, d_c},
            torch::TensorOptions().dtype(qn_c.scalar_type()).device(qn_c.device()));
    }

    const int q_dtype = sparse_dtype_to_code(qn_c.scalar_type());
    const int qpe_dtype = sparse_dtype_to_code(qp_c.scalar_type());
    const int kpe_dtype = sparse_dtype_to_code(kpe_c.scalar_type());
    const int out_dtype = sparse_dtype_to_code(out.scalar_type());

    const bool is_full = (csa2_mode == CSA2_FULL);
    const int32_t* active_ptr = active_blk.defined() ? active_blk.data_ptr<int32_t>() : nullptr;
    const int32_t* bt_ptr = bt_c.defined() ? bt_c.data_ptr<int32_t>() : nullptr;
    const int32_t* lblk_ptr = lblk_c.defined() ? lblk_c.data_ptr<int32_t>() : nullptr;
    const void* qpos_ptr = qpos_c.defined() ? qpos_c.data_ptr() : nullptr;
    const void* gate_ptr = (gate_mode > 0) ? gate_c.data_ptr() : nullptr;

    int num_splits = 1;
    const int64_t total_heads = batch_size * m_q * n_q_heads;
    const int64_t split_blocks_bound = is_full
        ? (bt_c.defined() ? static_cast<int64_t>(max_logical_blocks) : num_blocks)
        : k_blk;
    if (total_heads > 0 && total_heads < 128 && split_blocks_bound >= 64) {
        num_splits = (total_heads <= 32) ? 8 : ((total_heads <= 48) ? 6 : 4);
        const int max_s = static_cast<int>(split_blocks_bound / 8);
        if (num_splits > max_s) num_splits = max_s;
        if (num_splits > MLA_SPLITK_MAX_SPLITS) num_splits = MLA_SPLITK_MAX_SPLITS;
        if (num_splits < 2) num_splits = 1;
    }

    if (num_splits > 1) {
        torch::Tensor partial_o, partial_m, partial_l;
        sparse_get_cached_mla_splitk_scratch(
            qn_c.device(), total_heads, num_splits, d_c, stream,
            partial_o, partial_m, partial_l);
        dim3 grid_sk(
            static_cast<unsigned int>(n_q_heads),
            static_cast<unsigned int>(m_q * num_splits),
            static_cast<unsigned int>(batch_size));
        if (group_size == 16 && is_full) {
            dispatch_mla_fp4_dim<16, true, true>(
                dc_pad, grid_sk, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(),
                partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
                num_splits, static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else if (group_size == 16 && !is_full) {
            dispatch_mla_fp4_dim<16, false, true>(
                dc_pad, grid_sk, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(),
                partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
                num_splits, static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else if (group_size == 32 && is_full) {
            dispatch_mla_fp4_dim<32, true, true>(
                dc_pad, grid_sk, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(),
                partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
                num_splits, static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else {
            dispatch_mla_fp4_dim<32, false, true>(
                dc_pad, grid_sk, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(),
                partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
                num_splits, static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 grid_merge(
            static_cast<unsigned int>(n_q_heads),
            static_cast<unsigned int>(m_q),
            static_cast<unsigned int>(batch_size));
        mla_fp4_splitk_merge_kernel<<<grid_merge, 128, 0, stream>>>(
            partial_o.data_ptr<float>(),
            partial_m.data_ptr<float>(),
            partial_l.data_ptr<float>(),
            gate_ptr,
            out.data_ptr(),
            num_splits,
            static_cast<int>(n_q_heads),
            static_cast<int>(m_q),
            static_cast<int>(d_c),
            gate_dtype,
            gate_mode,
            out_dtype);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        dim3 grid(
            static_cast<unsigned int>(n_q_heads),
            static_cast<unsigned int>(m_q),
            static_cast<unsigned int>(batch_size));
        if (group_size == 16 && is_full) {
            dispatch_mla_fp4_dim<16, true, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), nullptr, nullptr, nullptr, 1,
                static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else if (group_size == 16 && !is_full) {
            dispatch_mla_fp4_dim<16, false, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), nullptr, nullptr, nullptr, 1,
                static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else if (group_size == 32 && is_full) {
            dispatch_mla_fp4_dim<32, true, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), nullptr, nullptr, nullptr, 1,
                static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else {
            dispatch_mla_fp4_dim<32, false, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), nullptr, nullptr, nullptr, 1,
                static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(d_rope), n_groups, static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return squeezed_m ? out.squeeze(2) : out;
}

void mate_cuda_mla_dual2p5_pack(
    torch::Tensor c_kv_in,
    torch::Tensor k_pe_in,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor slot_mapping,
    int64_t high_channels,
    int64_t page_size,
    int64_t group_size) {
    TORCH_CHECK(c_kv_in.is_cuda() && k_pe_in.is_cuda(), "c_kv_in and k_pe_in must be CUDA tensors");
    TORCH_CHECK(
        c_pool_packed.is_cuda() && c_pool_scales.is_cuda() && k_pe_pool.is_cuda(),
        "Dual-2.5b MLA pool tensors must be CUDA tensors");
    TORCH_CHECK(group_size == 16 || group_size == 32, "group_size must be 16 or 32");

    c10::cuda::CUDAGuard device_guard(c_kv_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor c_in = c_kv_in.contiguous();
    torch::Tensor kpe_in = k_pe_in.contiguous();
    torch::Tensor slot_c = slot_mapping.contiguous();

    const int64_t d_c = c_in.size(-1);
    const int64_t d_rope = kpe_in.size(-1);
    const int64_t n_tokens = c_in.numel() / d_c;
    TORCH_CHECK((d_c % group_size) == 0, "d_c must be divisible by group_size");
    TORCH_CHECK(
        high_channels >= 0 && high_channels <= d_c && (high_channels % group_size) == 0,
        "high_channels must be in [0, d_c] and divisible by group_size");
    TORCH_CHECK(kpe_in.numel() / d_rope == n_tokens, "k_pe_in token count mismatch");
    TORCH_CHECK(slot_c.numel() == n_tokens, "slot_mapping token count mismatch");

    const int64_t n_groups = d_c / group_size;
    const int64_t c_bpt = (high_channels >> 1) + ((d_c - high_channels) >> 2);
    TORCH_CHECK(c_pool_packed.size(-1) == c_bpt, "c_pool_packed last dim must match dual-2.5b c_bpt");
    const int64_t total_slots = c_pool_packed.size(0) * page_size;
    const int slot_is_i64 = (slot_c.scalar_type() == torch::kInt64) ? 1 : 0;

    if (n_tokens == 0) return;

    dim3 grid(static_cast<unsigned int>(n_tokens));
    if (group_size == 16) {
        mla_dual2p5_pack_kernel<16><<<grid, 128, 0, stream>>>(
            c_in.data_ptr(),
            kpe_in.data_ptr(),
            c_pool_packed.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(c_pool_scales.data_ptr()),
            k_pe_pool.data_ptr(),
            slot_c.data_ptr(),
            static_cast<int>(n_tokens),
            static_cast<int>(d_c),
            static_cast<int>(high_channels),
            static_cast<int>(d_rope),
            static_cast<int>(n_groups),
            static_cast<int>(c_bpt),
            static_cast<int>(total_slots),
            sparse_dtype_to_code(c_in.scalar_type()),
            sparse_dtype_to_code(kpe_in.scalar_type()),
            sparse_dtype_to_code(k_pe_pool.scalar_type()),
            slot_is_i64);
    } else {
        mla_dual2p5_pack_kernel<32><<<grid, 128, 0, stream>>>(
            c_in.data_ptr(),
            kpe_in.data_ptr(),
            c_pool_packed.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(c_pool_scales.data_ptr()),
            k_pe_pool.data_ptr(),
            slot_c.data_ptr(),
            static_cast<int>(n_tokens),
            static_cast<int>(d_c),
            static_cast<int>(high_channels),
            static_cast<int>(d_rope),
            static_cast<int>(n_groups),
            static_cast<int>(c_bpt),
            static_cast<int>(total_slots),
            sparse_dtype_to_code(c_in.scalar_type()),
            sparse_dtype_to_code(kpe_in.scalar_type()),
            sparse_dtype_to_code(k_pe_pool.scalar_type()),
            slot_is_i64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_mla_dual2p5_decode(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor c_pool_packed,
    torch::Tensor c_pool_scales,
    torch::Tensor k_pe_pool,
    torch::Tensor seq_len_tensor,
    double attn_scale,
    int64_t high_channels,
    int64_t csa2_mode,
    int64_t page_size,
    int64_t group_size,
    int64_t top_k_blocks,
    int64_t n_sink_blocks,
    int64_t n_local_blocks,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> logical_blocks_opt,
    c10::optional<torch::Tensor> cached_block_indices_opt,
    c10::optional<torch::Tensor> q_idx_opt,
    c10::optional<torch::Tensor> k_pool_summary_opt,
    c10::optional<torch::Tensor> q_pe_idx_opt,
    c10::optional<torch::Tensor> k_pe_summary_opt,
    c10::optional<torch::Tensor> idx_weights_opt,
    double idx_scale,
    bool relu_scores,
    c10::optional<torch::Tensor> scores_buf_opt,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q_nope.is_cuda() && q_pe.is_cuda(), "q_nope and q_pe must be CUDA tensors");
    TORCH_CHECK(
        c_pool_packed.is_cuda() && c_pool_scales.is_cuda() && k_pe_pool.is_cuda(),
        "Dual-2.5b MLA pool tensors must be CUDA tensors");
    TORCH_CHECK(group_size == 16 || group_size == 32, "group_size must be 16 or 32");
    TORCH_CHECK(csa2_mode >= 0 && csa2_mode <= 2, "csa2_mode must be 0, 1, or 2");

    c10::cuda::CUDAGuard device_guard(q_nope.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bool squeezed_m = false;
    torch::Tensor qn_c = q_nope.contiguous();
    torch::Tensor qp_c = q_pe.contiguous();
    if (qn_c.dim() == 3) {
        qn_c = qn_c.unsqueeze(2);
        qp_c = qp_c.unsqueeze(2);
        squeezed_m = true;
    }
    TORCH_CHECK(qn_c.dim() == 4 && qp_c.dim() == 4, "q_nope and q_pe must be 3D or 4D");

    const int64_t bsz = qn_c.size(0);
    const int64_t n_q_heads = qn_c.size(1);
    const int64_t m_q = qn_c.size(2);
    const int64_t d_c = qn_c.size(3);
    const int64_t d_rope = qp_c.size(3);
    TORCH_CHECK(d_c <= 512 && (d_c % group_size) == 0, "d_c must be <= 512 and divisible by group_size");
    TORCH_CHECK(
        high_channels >= 0 && high_channels <= d_c && (high_channels % group_size) == 0,
        "high_channels must be in [0, d_c] and divisible by group_size");

    const int64_t c_bpt = (high_channels >> 1) + ((d_c - high_channels) >> 2);
    const int n_groups = static_cast<int>(d_c / group_size);
    const int dc_pad = (d_c <= 64) ? 64 : ((d_c <= 128) ? 128 : ((d_c <= 256) ? 256 : 512));

    torch::Tensor cp_c = c_pool_packed.contiguous();
    torch::Tensor cs_c = c_pool_scales.contiguous();
    torch::Tensor kpe_c = k_pe_pool.contiguous();
    torch::Tensor seq_c = seq_len_tensor.contiguous();
    const int64_t num_blocks = cp_c.size(0);

    torch::Tensor active_idx;
    const int32_t* active_ptr = nullptr;
    int64_t k_blk = 0;
    if (csa2_mode == 1) {
        TORCH_CHECK(
            q_idx_opt.has_value() && k_pool_summary_opt.has_value(),
            "CSA2_REINDEX requires q_idx and k_pool_summary");
        auto sel_pair = mate_cuda_mla_indexpool_select(
            q_idx_opt.value(),
            k_pool_summary_opt.value(),
            seq_c,
            page_size,
            top_k_blocks,
            n_sink_blocks,
            n_local_blocks,
            q_pe_idx_opt,
            k_pe_summary_opt,
            idx_weights_opt,
            idx_scale,
            relu_scores,
            scores_buf_opt,
            cached_block_indices_opt,
            c10::nullopt);
        active_idx = std::get<0>(sel_pair).contiguous();
        active_ptr = active_idx.data_ptr<int32_t>();
        k_blk = active_idx.size(-1);
    } else if (csa2_mode == 2) {
        TORCH_CHECK(cached_block_indices_opt.has_value(), "CSA2_REUSE requires cached_block_indices");
        active_idx = cached_block_indices_opt.value().contiguous();
        active_ptr = active_idx.data_ptr<int32_t>();
        k_blk = active_idx.size(-1);
    }

    torch::Tensor bt_c;
    const int32_t* bt_ptr = nullptr;
    int max_logical_blocks = 0;
    if (block_table_opt.has_value() && block_table_opt.value().defined()) {
        bt_c = block_table_opt.value().contiguous();
        bt_ptr = bt_c.data_ptr<int32_t>();
        max_logical_blocks = static_cast<int>(bt_c.size(-1));
    }

    torch::Tensor lblk_c;
    const int32_t* lblk_ptr = nullptr;
    if (logical_blocks_opt.has_value() && logical_blocks_opt.value().defined()) {
        lblk_c = logical_blocks_opt.value().contiguous();
        lblk_ptr = lblk_c.data_ptr<int32_t>();
    }

    torch::Tensor qpos_c;
    const void* qpos_ptr = nullptr;
    int q_pos_is_i64 = 0;
    if (q_pos_opt.has_value() && q_pos_opt.value().defined()) {
        qpos_c = q_pos_opt.value().contiguous();
        qpos_ptr = qpos_c.data_ptr();
        q_pos_is_i64 = (qpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }

    torch::Tensor gate_c;
    const void* gate_ptr = nullptr;
    int gate_dtype = 0;
    int gate_mode = 0;
    if (attn_gate_opt.has_value() && attn_gate_opt.value().defined()) {
        gate_c = attn_gate_opt.value().contiguous();
        gate_ptr = gate_c.data_ptr();
        gate_dtype = sparse_dtype_to_code(gate_c.scalar_type());
        gate_mode = (gate_c.numel() == bsz * n_q_heads * m_q) ? 1 : 2;
    }

    torch::Tensor out = (out_opt.has_value() && out_opt.value().defined())
        ? out_opt.value()
        : torch::empty({bsz, n_q_heads, m_q, d_c}, qn_c.options());
    if (out.dim() == 3) {
        out = out.unsqueeze(2);
    }

    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int q_dtype = sparse_dtype_to_code(qn_c.scalar_type());
    const int qpe_dtype = sparse_dtype_to_code(qp_c.scalar_type());
    const int kpe_dtype = sparse_dtype_to_code(kpe_c.scalar_type());
    const int out_dtype = sparse_dtype_to_code(out.scalar_type());

    dim3 grid(
        static_cast<unsigned int>(n_q_heads),
        static_cast<unsigned int>(m_q),
        static_cast<unsigned int>(bsz));
    if (csa2_mode == 0) {
        if (group_size == 16) {
            dispatch_mla_dual2p5_dim<16, true>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(high_channels), static_cast<int>(d_rope),
                n_groups, static_cast<int>(c_bpt), static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else {
            dispatch_mla_dual2p5_dim<32, true>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(high_channels), static_cast<int>(d_rope),
                n_groups, static_cast<int>(c_bpt), static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        }
    } else {
        if (group_size == 16) {
            dispatch_mla_dual2p5_dim<16, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(high_channels), static_cast<int>(d_rope),
                n_groups, static_cast<int>(c_bpt), static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        } else {
            dispatch_mla_dual2p5_dim<32, false>(
                dc_pad, grid, stream, qn_c.data_ptr(), qp_c.data_ptr(),
                cp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(cs_c.data_ptr()),
                kpe_c.data_ptr(), active_ptr, bt_ptr, lblk_ptr, seq_c.data_ptr(), qpos_ptr,
                gate_ptr, out.data_ptr(), static_cast<int>(n_q_heads), static_cast<int>(m_q),
                static_cast<int>(d_c), static_cast<int>(high_channels), static_cast<int>(d_rope),
                n_groups, static_cast<int>(c_bpt), static_cast<int>(k_blk),
                static_cast<int>(num_blocks), max_logical_blocks, static_cast<int>(page_size),
                static_cast<int>(seq_c.numel()), seq_is_i64, q_pos_is_i64, q_dtype, qpe_dtype,
                kpe_dtype, gate_dtype, gate_mode, out_dtype, static_cast<float>(attn_scale));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return squeezed_m ? out.squeeze(2) : out;
}

void register_sparse_kv_ops(pybind11::module_& m) {
    m.def("mate_cuda_qsa_hytopk_select", &mate_cuda_qsa_hytopk_select,
          "QSA HyTopK 4Q/1K GPU block indexer with forced sink/local blocks",
          py::arg("q_idx"),
          py::arg("k_blk_summary"),
          py::arg("seq_len_tensor"),
          py::arg("page_size") = 4,
          py::arg("top_k_blocks") = 512,
          py::arg("n_sink_blocks") = 4,
          py::arg("n_local_blocks") = 32,
          py::arg("idx_weights_opt") = c10::nullopt,
          py::arg("idx_scale") = -1.0,
          py::arg("relu_scores") = true,
          py::arg("scores_buf_opt") = c10::nullopt,
          py::arg("out_indices_opt") = c10::nullopt,
          py::arg("out_scores_opt") = c10::nullopt);

    m.def("mate_cuda_r4kv_sparse_block_decode", &mate_cuda_r4kv_sparse_block_decode,
          "Block-sparse R4KV (4b/2b) decode/verify attention over selected pages",
          py::arg("q_in"),
          py::arg("k_pool_packed"),
          py::arg("k_pool_scales"),
          py::arg("v_pool_packed"),
          py::arg("v_pool_scales"),
          py::arg("selected_blocks"),
          py::arg("seq_len_tensor"),
          py::arg("k_bits"),
          py::arg("v_bits"),
          py::arg("attn_scale"),
          py::arg("page_size") = 4,
          py::arg("q_is_rotated") = false,
          py::arg("block_table_opt") = c10::nullopt,
          py::arg("logical_blocks_opt") = c10::nullopt,
          py::arg("q_pos_opt") = c10::nullopt,
          py::arg("attn_gate_opt") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt);

    m.def("mate_cuda_mla_indexpool_select", &mate_cuda_mla_indexpool_select,
          "Hy4-Flash pooled latent MLA block indexer",
          py::arg("q_idx"),
          py::arg("k_pool_summary"),
          py::arg("seq_len_tensor"),
          py::arg("page_size") = 4,
          py::arg("top_k_blocks") = 512,
          py::arg("n_sink_blocks") = 4,
          py::arg("n_local_blocks") = 32,
          py::arg("q_pe_idx_opt") = c10::nullopt,
          py::arg("k_pe_summary_opt") = c10::nullopt,
          py::arg("idx_weights_opt") = c10::nullopt,
          py::arg("idx_scale") = -1.0,
          py::arg("relu_scores") = true,
          py::arg("scores_buf_opt") = c10::nullopt,
          py::arg("out_indices_opt") = c10::nullopt,
          py::arg("out_scores_opt") = c10::nullopt);

    m.def("mate_cuda_mla_sparse_decode", &mate_cuda_mla_sparse_decode,
          "Hy4-Flash gated absorbed MLA sparse decode over selected blocks",
          py::arg("q_nope"),
          py::arg("q_pe"),
          py::arg("c_kv_pool"),
          py::arg("k_pe_pool"),
          py::arg("selected_blocks"),
          py::arg("seq_len_tensor"),
          py::arg("attn_scale"),
          py::arg("page_size") = 4,
          py::arg("block_table_opt") = c10::nullopt,
          py::arg("logical_blocks_opt") = c10::nullopt,
          py::arg("q_pos_opt") = c10::nullopt,
          py::arg("attn_gate_opt") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt);

    m.def("mate_cuda_mla_fp4_pack", &mate_cuda_mla_fp4_pack,
          "DeepSeek-V4.1 FP4 (E2M1) MLA latent KV packer",
          py::arg("c_kv_in"),
          py::arg("k_pe_in"),
          py::arg("c_pool_packed"),
          py::arg("c_pool_scales"),
          py::arg("k_pe_pool"),
          py::arg("slot_mapping"),
          py::arg("page_size") = 4,
          py::arg("group_size") = 16);

    m.def("mate_cuda_mla_fp4_decode", &mate_cuda_mla_fp4_decode,
          "DeepSeek-V4.1 CSA2 (FULL/REINDEX/REUSE) + FP4 (E2M1) absorbed MLA decode",
          py::arg("q_nope"),
          py::arg("q_pe"),
          py::arg("c_pool_packed"),
          py::arg("c_pool_scales"),
          py::arg("k_pe_pool"),
          py::arg("seq_len_tensor"),
          py::arg("attn_scale"),
          py::arg("csa2_mode") = 0,
          py::arg("page_size") = 4,
          py::arg("group_size") = 16,
          py::arg("top_k_blocks") = 512,
          py::arg("n_sink_blocks") = 4,
          py::arg("n_local_blocks") = 32,
          py::arg("block_table_opt") = c10::nullopt,
          py::arg("logical_blocks_opt") = c10::nullopt,
          py::arg("cached_block_indices_opt") = c10::nullopt,
          py::arg("q_idx_opt") = c10::nullopt,
          py::arg("k_pool_summary_opt") = c10::nullopt,
          py::arg("q_pe_idx_opt") = c10::nullopt,
          py::arg("k_pe_summary_opt") = c10::nullopt,
          py::arg("idx_weights_opt") = c10::nullopt,
          py::arg("idx_scale") = -1.0,
          py::arg("relu_scores") = true,
          py::arg("scores_buf_opt") = c10::nullopt,
          py::arg("q_pos_opt") = c10::nullopt,
          py::arg("attn_gate_opt") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt);

    m.def("mate_cuda_mla_dual2p5_pack", &mate_cuda_mla_dual2p5_pack,
          "RAQ-MLA / QuantMLA dual-role 2.5-bit (4b high + 2b low) offline-fusible MLA KV packer",
          py::arg("c_kv_in"),
          py::arg("k_pe_in"),
          py::arg("c_pool_packed"),
          py::arg("c_pool_scales"),
          py::arg("k_pe_pool"),
          py::arg("slot_mapping"),
          py::arg("high_channels"),
          py::arg("page_size") = 4,
          py::arg("group_size") = 16);

    m.def("mate_cuda_mla_dual2p5_decode", &mate_cuda_mla_dual2p5_decode,
          "RAQ-MLA / QuantMLA dual-role 2.5-bit absorbed MLA decode (0 online rotation)",
          py::arg("q_nope"),
          py::arg("q_pe"),
          py::arg("c_pool_packed"),
          py::arg("c_pool_scales"),
          py::arg("k_pe_pool"),
          py::arg("seq_len_tensor"),
          py::arg("attn_scale"),
          py::arg("high_channels"),
          py::arg("csa2_mode") = 0,
          py::arg("page_size") = 4,
          py::arg("group_size") = 16,
          py::arg("top_k_blocks") = 512,
          py::arg("n_sink_blocks") = 4,
          py::arg("n_local_blocks") = 32,
          py::arg("block_table_opt") = c10::nullopt,
          py::arg("logical_blocks_opt") = c10::nullopt,
          py::arg("cached_block_indices_opt") = c10::nullopt,
          py::arg("q_idx_opt") = c10::nullopt,
          py::arg("k_pool_summary_opt") = c10::nullopt,
          py::arg("q_pe_idx_opt") = c10::nullopt,
          py::arg("k_pe_summary_opt") = c10::nullopt,
          py::arg("idx_weights_opt") = c10::nullopt,
          py::arg("idx_scale") = -1.0,
          py::arg("relu_scores") = true,
          py::arg("scores_buf_opt") = c10::nullopt,
          py::arg("q_pos_opt") = c10::nullopt,
          py::arg("attn_gate_opt") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt);
}

}  // namespace mate_sparse_kv
