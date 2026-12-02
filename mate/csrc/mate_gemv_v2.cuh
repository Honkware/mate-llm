#pragma once

// Speed-of-Light v2 CUDA kernels for mate:
//   1. mate_cuda_trellis_gemv_v2          - SMEM-LUT + 2-stage cp.async + capped Split-K GEMV
//   2. mate_cuda_trellis_gemv_tc          - Zero-spill swap-AB m16n8k16 BF16 Tensor-Core GEMV (M=1..8+)
//   3. mate_cuda_residual_rmsnorm_fwht    - Fused residual add + RMSNorm (with offset) + pad + FWHT
//      mate_cuda_residual_rmsnorm_fwht_multi - Multi-shard signs_list variant (Q/K/V in 1 launch)
//   4. mate_cuda_swiglu_fwht              - Fused SwiGLU + zero-pad + signed FWHT (separate or packed)
//      mate_cuda_swiglu_packed_fwht       - Convenience wrapper for packed gate_up [..., 2*I]

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

namespace mate_v2 {

// ---------------------------------------------------------------------------
// Local conversion, FWHT, and async-copy helpers (self-contained)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float v2_to_f32(float v) { return v; }
__device__ __forceinline__ float v2_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float v2_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float v2_to_f32(int8_t v) { return static_cast<float>(v); }

template <typename T>
__device__ __forceinline__ T v2_from_f32(float v);

template <>
__device__ __forceinline__ float v2_from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half v2_from_f32<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 v2_from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float v2_load_typed(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

__device__ __forceinline__ void v2_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ void v2_pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float2 v2_bf16x2_to_f32x2(uint32_t w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w);
    return __bfloat1622float2(b2);
#else
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&w);
    return make_float2(__bfloat162float(p[0]), __bfloat162float(p[1]));
#endif
}

__device__ __forceinline__ uint32_t v2_f32x2_to_bf16x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&b2);
#else
    __nv_bfloat16 p[2];
    p[0] = __float2bfloat16(v0);
    p[1] = __float2bfloat16(v1);
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

static inline int v2_scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType v2_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

__device__ __forceinline__ void v2_fwht_64(float& v0, float& v1, int lane) {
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

__device__ __forceinline__ void v2_fwht_128(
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

// Single SMEM LUT load + branchless IEEE sign-bit flip; avoids MIO/SHFL traffic.
__device__ __forceinline__ float decode_cptc_smem(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    const float* __restrict__ smem_lut) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;  // [0, 126]
    const uint32_t is_neg = static_cast<uint32_t>(idx >= 64u);
    const uint32_t lut_i = is_neg ? (126u - idx) : idx;
    const uint32_t bits_v = __float_as_uint(smem_lut[lut_i]) ^ (is_neg << 31);
    return __uint_as_float(bits_v);
}

// Reduce 16 even lanes into lane 0 and 16 odd lanes into lane 1 concurrently.
__device__ __forceinline__ float warp_reduce_sum_half(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 2; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_16b(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src_gmem)
        : "memory");
}

__device__ __forceinline__ void cp_async_4b(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(src_gmem)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Swap-AB m16n8k16 BF16 Tensor-Core MMA: D(16x8,f32) = A(16x16,bf16) * B(16x8,bf16) + C.
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Deterministic Split-K partial reduction + dtype cast (zero atomic contention).
__global__ void splitk_reduce_cast_kernel(
    const float* __restrict__ partials,
    void* __restrict__ y_out,
    int split_k,
    int64_t total_elems,
    int out_dtype_code) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += partials[static_cast<int64_t>(sk) * total_elems + idx];
    }
    v2_store_typed(y_out, idx, sum, out_dtype_code);
}

// ===========================================================================
// Kernel 1: mate_cuda_trellis_gemv_v2
//   - 4 warps (128 threads) per block, 1 warp per tile-row block p.
//   - 64-float SMEM LUT with branchless IEEE sign-bit flip (0 shuffles/weight).
//   - 2-stage cp.async double-buffering with STAGE_TILES = 16 so even K=4096
//     (32 groups at B=128) overlaps 2 stages; 2 lanes cooperate per tile
//     (halving per-lane register footprint and doubling lane utilization).
//   - Capped Split-K (2 or 4) for narrow out_features when M <= 4.
// ===========================================================================

static constexpr int GEMV_V2_WARPS_PER_BLOCK = 4;
static constexpr int GEMV_V2_BLOCK_THREADS = 128;
static constexpr int GEMV_V2_STAGE_TILES = 16;

// Pad tile stride by +4 u32 (+16B) for power-of-2 word counts (BITS=2,4)
// to break 8-way/16-way SMEM bank conflicts while keeping 16B alignment.
template <int BITS>
inline __host__ __device__ constexpr int gemv_v2_tile_stride_u32() {
    constexpr int WORDS = 8 * BITS;
    return (BITS == 2 || BITS == 4) ? (WORDS + 4) : WORDS;
}

template <int BITS>
__device__ __forceinline__ void stage_packed_v2(
    const uint32_t* __restrict__ packed_u32,
    uint32_t* __restrict__ sh_stage,
    int64_t base_u32,
    int n_stage,
    int lane,
    bool aligned_16b) {
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int STRIDE_U32 = gemv_v2_tile_stride_u32<BITS>();
    constexpr int CHUNKS_16B = 2 * BITS;

    if (aligned_16b) {
        const int stage_chunks = n_stage * CHUNKS_16B;
        for (int c = lane; c < stage_chunks; c += 32) {
            const uint32_t* src = packed_u32 + base_u32 + c * 4;
            uint32_t* dst;
            if constexpr (BITS == 2) {
                dst = sh_stage + (c >> 2) * STRIDE_U32 + (c & 3) * 4;
            } else if constexpr (BITS == 4) {
                dst = sh_stage + (c >> 3) * STRIDE_U32 + (c & 7) * 4;
            } else {
                dst = sh_stage + c * 4;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            cp_async_16b(dst, src);
#else
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
        }
    } else {
        const int stage_words = n_stage * WORDS_PER_TILE;
        for (int i = lane; i < stage_words; i += 32) {
            const uint32_t* src = packed_u32 + base_u32 + i;
            uint32_t* dst;
            if constexpr (BITS == 2) {
                dst = sh_stage + (i >> 4) * STRIDE_U32 + (i & 15);
            } else if constexpr (BITS == 4) {
                dst = sh_stage + (i >> 5) * STRIDE_U32 + (i & 31);
            } else {
                dst = sh_stage + i;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            cp_async_4b(dst, src);
#else
            *dst = *src;
#endif
        }
    }
}

template <int SUBSPACE_DIM, int BITS, int M_CHUNK, bool SPLIT_K>
__global__ void __launch_bounds__(GEMV_V2_BLOCK_THREADS, 4)
trellis_gemv_v2_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    int split_k) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;          // 2 for B=128, 4 for B=64
    constexpr int ROWS_PER_HALF = TILE_ROWS / 2;           // 1 for B=128, 2 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int ROW_WORDS = WORDS_PER_TILE / TILE_ROWS;
    constexpr int STRIDE_U32 = gemv_v2_tile_stride_u32<BITS>();
    constexpr int STAGE_U32 = GEMV_V2_STAGE_TILES * STRIDE_U32;
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;

    __shared__ float smem_lut[64];
    __shared__ uint4 sh_packed_u4[(GEMV_V2_WARPS_PER_BLOCK * 2 * STAGE_U32) / 4];
    uint32_t* sh_packed = reinterpret_cast<uint32_t*>(sh_packed_u4);

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        smem_lut[tid] = lut_f32[tid];
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int p = static_cast<int>(blockIdx.x) * GEMV_V2_WARPS_PER_BLOCK + w;
    if (p >= total_blocks) {
        return;  // warp-uniform exit after smem_lut init
    }

    const int tile_in_stage = lane >> 1;  // 0..15
    const int half = lane & 1;            // 0..1
    const int row_base = p * TILE_ROWS;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const bool aligned_16b =
        ((reinterpret_cast<uintptr_t>(packed_u32) & 15u) == 0u);
    const float4* __restrict__ x_rot_f4 = reinterpret_cast<const float4*>(x_rot);

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if constexpr (SPLIT_K) {
        sk = static_cast<int>(blockIdx.y);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) g_end = n_groups;
    }

    const int total_slice_groups = (g_end > g_start) ? (g_end - g_start) : 0;
    const int n_stages =
        (total_slice_groups + GEMV_V2_STAGE_TILES - 1) / GEMV_V2_STAGE_TILES;
    uint32_t* sh_warp_base = sh_packed + w * (2 * STAGE_U32);
    const int64_t p_tile_base = static_cast<int64_t>(p) * n_groups;
    const int64_t out_stride_m = static_cast<int64_t>(out_features);
    const int64_t part_sk_off =
        SPLIT_K ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    if constexpr (M_CHUNK == 1) {
        float acc[ROWS_PER_HALF];
        #pragma unroll
        for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
            acc[rl] = 0.0f;
        }

        if (n_stages > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            // Prologue: prefetch stage 0 into buffer 0.
            {
                int n0 = g_end - g_start;
                if (n0 > GEMV_V2_STAGE_TILES) n0 = GEMV_V2_STAGE_TILES;
                const int64_t base0 = (p_tile_base + g_start) * WORDS_PER_TILE;
                stage_packed_v2<BITS>(
                    packed_u32, sh_warp_base, base0, n0, lane, aligned_16b);
                cp_async_commit();
            }
#endif
            for (int s_idx = 0; s_idx < n_stages; ++s_idx) {
                const int g_base = g_start + s_idx * GEMV_V2_STAGE_TILES;
                int n_stage = g_end - g_base;
                if (n_stage > GEMV_V2_STAGE_TILES) n_stage = GEMV_V2_STAGE_TILES;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const int cur = s_idx & 1;
                const int nxt = cur ^ 1;
                if (s_idx + 1 < n_stages) {
                    const int g_nxt = g_base + GEMV_V2_STAGE_TILES;
                    int n_nxt = g_end - g_nxt;
                    if (n_nxt > GEMV_V2_STAGE_TILES) n_nxt = GEMV_V2_STAGE_TILES;
                    const int64_t base_nxt = (p_tile_base + g_nxt) * WORDS_PER_TILE;
                    stage_packed_v2<BITS>(
                        packed_u32, sh_warp_base + nxt * STAGE_U32,
                        base_nxt, n_nxt, lane, aligned_16b);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();
                const uint32_t* sh_stage = sh_warp_base + cur * STAGE_U32;
#else
                const int64_t base_u32 = (p_tile_base + g_base) * WORDS_PER_TILE;
                stage_packed_v2<BITS>(
                    packed_u32, sh_warp_base, base_u32, n_stage, lane, aligned_16b);
                __syncwarp();
                const uint32_t* sh_stage = sh_warp_base;
#endif

                if (tile_in_stage < n_stage) {
                    const int g = g_base + tile_in_stage;
                    const float scale = tile_scales[p_tile_base + g];
                    const float4* __restrict__ xm_f4 =
                        x_rot_f4 + static_cast<int64_t>(g) * SUBSPACE_F4;
                    const uint32_t* sh_tile = sh_stage + tile_in_stage * STRIDE_U32;

                    uint64_t bb[ROWS_PER_HALF];
                    float dots[ROWS_PER_HALF];
                    #pragma unroll
                    for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                        const int rr = half * ROWS_PER_HALF + rl;
                        const int prev_word_idx =
                            (rr == 0) ? (WORDS_PER_TILE - 1) : (rr * ROW_WORDS - 1);
                        const uint32_t prev_w = sh_tile[prev_word_idx];
                        const uint32_t st =
                            (m_bits > 0) ? (prev_w >> (32 - m_bits)) : 0u;
                        bb[rl] = static_cast<uint64_t>(st);
                        dots[rl] = 0.0f;
                    }

                    int avail = m_bits;
                    int w_local = 0;

                    for (int c4 = 0; c4 < SUBSPACE_F4; ++c4) {
                        if (avail <= 32 && w_local < ROW_WORDS) {
                            #pragma unroll
                            for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                                const int rr = half * ROWS_PER_HALF + rl;
                                bb[rl] |= static_cast<uint64_t>(
                                    sh_tile[rr * ROW_WORDS + w_local]) << avail;
                            }
                            avail += 32;
                            w_local += 1;
                        }

                        const float4 xv = xm_f4[c4];

                        #pragma unroll
                        for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                            const int rr = half * ROWS_PER_HALF + rl;
                            if (row_base + rr < out_features) {
                                const uint64_t cur_bb = bb[rl];
                                bb[rl] = cur_bb >> (4 * BITS);
                                const uint32_t q0 = static_cast<uint32_t>(cur_bb) & u_mask;
                                const uint32_t q1 = static_cast<uint32_t>(cur_bb >> BITS) & u_mask;
                                const uint32_t q2 = static_cast<uint32_t>(cur_bb >> (2 * BITS)) & u_mask;
                                const uint32_t q3 = static_cast<uint32_t>(cur_bb >> (3 * BITS)) & u_mask;

                                const float w0 = decode_cptc_smem(q0, a0, a1, smem_lut);
                                const float w1 = decode_cptc_smem(q1, a0, a1, smem_lut);
                                const float w2 = decode_cptc_smem(q2, a0, a1, smem_lut);
                                const float w3 = decode_cptc_smem(q3, a0, a1, smem_lut);

                                dots[rl] = fmaf(xv.x, w0, dots[rl]);
                                dots[rl] = fmaf(xv.y, w1, dots[rl]);
                                dots[rl] = fmaf(xv.z, w2, dots[rl]);
                                dots[rl] = fmaf(xv.w, w3, dots[rl]);
                            }
                        }
                        avail -= 4 * BITS;
                    }

                    #pragma unroll
                    for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                        const int rr = half * ROWS_PER_HALF + rl;
                        if (row_base + rr < out_features) {
                            acc[rl] = fmaf(dots[rl], scale, acc[rl]);
                        }
                    }
                }
                __syncwarp();  // ensure all lanes finish reading cur before reuse
            }
        }

        #pragma unroll
        for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
            const float sum_v = warp_reduce_sum_half(acc[rl]);
            if (lane < 2) {
                const int rr = lane * ROWS_PER_HALF + rl;
                const int out_row = row_base + rr;
                if (out_row < out_features) {
                    if constexpr (SPLIT_K) {
                        partials[part_sk_off + out_row] = sum_v;
                    } else {
                        v2_store_typed(y_out, out_row, sum_v, out_dtype_code);
                    }
                }
            }
        }
    } else {
        // Batched M_CHUNK in {2, 4} path (zero-spill, 2 lanes/tile).
        const int64_t stride_f4 = static_cast<int64_t>(padded_in >> 2);

        for (int m_base = 0; m_base < batch_m; m_base += M_CHUNK) {
            int m_cnt = batch_m - m_base;
            if (m_cnt > M_CHUNK) m_cnt = M_CHUNK;

            float acc[M_CHUNK][ROWS_PER_HALF];
            #pragma unroll
            for (int k = 0; k < M_CHUNK; ++k) {
                #pragma unroll
                for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                    acc[k][rl] = 0.0f;
                }
            }

            if (n_stages > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                {
                    int n0 = g_end - g_start;
                    if (n0 > GEMV_V2_STAGE_TILES) n0 = GEMV_V2_STAGE_TILES;
                    const int64_t base0 = (p_tile_base + g_start) * WORDS_PER_TILE;
                    stage_packed_v2<BITS>(
                        packed_u32, sh_warp_base, base0, n0, lane, aligned_16b);
                    cp_async_commit();
                }
#endif
                for (int s_idx = 0; s_idx < n_stages; ++s_idx) {
                    const int g_base = g_start + s_idx * GEMV_V2_STAGE_TILES;
                    int n_stage = g_end - g_base;
                    if (n_stage > GEMV_V2_STAGE_TILES) n_stage = GEMV_V2_STAGE_TILES;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const int cur = s_idx & 1;
                    const int nxt = cur ^ 1;
                    if (s_idx + 1 < n_stages) {
                        const int g_nxt = g_base + GEMV_V2_STAGE_TILES;
                        int n_nxt = g_end - g_nxt;
                        if (n_nxt > GEMV_V2_STAGE_TILES) n_nxt = GEMV_V2_STAGE_TILES;
                        const int64_t base_nxt = (p_tile_base + g_nxt) * WORDS_PER_TILE;
                        stage_packed_v2<BITS>(
                            packed_u32, sh_warp_base + nxt * STAGE_U32,
                            base_nxt, n_nxt, lane, aligned_16b);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();
                    const uint32_t* sh_stage = sh_warp_base + cur * STAGE_U32;
#else
                    const int64_t base_u32 = (p_tile_base + g_base) * WORDS_PER_TILE;
                    stage_packed_v2<BITS>(
                        packed_u32, sh_warp_base, base_u32, n_stage, lane, aligned_16b);
                    __syncwarp();
                    const uint32_t* sh_stage = sh_warp_base;
#endif

                    if (tile_in_stage < n_stage) {
                        const int g = g_base + tile_in_stage;
                        const float scale = tile_scales[p_tile_base + g];
                        const int64_t col_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;
                        const uint32_t* sh_tile = sh_stage + tile_in_stage * STRIDE_U32;

                        const float4* xk_f4[M_CHUNK];
                        #pragma unroll
                        for (int k = 0; k < M_CHUNK; ++k) {
                            const int mk = m_base + ((k < m_cnt) ? k : 0);
                            xk_f4[k] = x_rot_f4 + static_cast<int64_t>(mk) * stride_f4 + col_f4;
                        }

                        #pragma unroll
                        for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                            const int rr = half * ROWS_PER_HALF + rl;
                            if (row_base + rr >= out_features) {
                                continue;
                            }

                            const int prev_word_idx =
                                (rr == 0) ? (WORDS_PER_TILE - 1) : (rr * ROW_WORDS - 1);
                            const uint32_t prev_w = sh_tile[prev_word_idx];
                            uint64_t bb = static_cast<uint64_t>(
                                (m_bits > 0) ? (prev_w >> (32 - m_bits)) : 0u);
                            int avail = m_bits;
                            int w_local = 0;

                            float dots[M_CHUNK];
                            #pragma unroll
                            for (int k = 0; k < M_CHUNK; ++k) {
                                dots[k] = 0.0f;
                            }

                            for (int c4 = 0; c4 < SUBSPACE_F4; ++c4) {
                                if (avail <= 32 && w_local < ROW_WORDS) {
                                    bb |= static_cast<uint64_t>(
                                        sh_tile[rr * ROW_WORDS + w_local]) << avail;
                                    avail += 32;
                                    w_local += 1;
                                }

                                const uint32_t q0 = static_cast<uint32_t>(bb) & u_mask;
                                const uint32_t q1 = static_cast<uint32_t>(bb >> BITS) & u_mask;
                                const uint32_t q2 = static_cast<uint32_t>(bb >> (2 * BITS)) & u_mask;
                                const uint32_t q3 = static_cast<uint32_t>(bb >> (3 * BITS)) & u_mask;
                                bb >>= (4 * BITS);
                                avail -= 4 * BITS;

                                const float w0 = decode_cptc_smem(q0, a0, a1, smem_lut);
                                const float w1 = decode_cptc_smem(q1, a0, a1, smem_lut);
                                const float w2 = decode_cptc_smem(q2, a0, a1, smem_lut);
                                const float w3 = decode_cptc_smem(q3, a0, a1, smem_lut);

                                #pragma unroll
                                for (int k = 0; k < M_CHUNK; ++k) {
                                    const float4 xv = xk_f4[k][c4];
                                    dots[k] = fmaf(xv.x, w0, dots[k]);
                                    dots[k] = fmaf(xv.y, w1, dots[k]);
                                    dots[k] = fmaf(xv.z, w2, dots[k]);
                                    dots[k] = fmaf(xv.w, w3, dots[k]);
                                }
                            }

                            #pragma unroll
                            for (int k = 0; k < M_CHUNK; ++k) {
                                acc[k][rl] = fmaf(dots[k], scale, acc[k][rl]);
                            }
                        }
                    }
                    __syncwarp();
                }
            }

            #pragma unroll
            for (int rl = 0; rl < ROWS_PER_HALF; ++rl) {
                #pragma unroll
                for (int k = 0; k < M_CHUNK; ++k) {
                    if (k < m_cnt) {
                        const float sum_v = warp_reduce_sum_half(acc[k][rl]);
                        if (lane < 2) {
                            const int rr = lane * ROWS_PER_HALF + rl;
                            const int out_row = row_base + rr;
                            if (out_row < out_features) {
                                const int64_t out_idx =
                                    static_cast<int64_t>(m_base + k) * out_stride_m + out_row;
                                if constexpr (SPLIT_K) {
                                    partials[part_sk_off + out_idx] = sum_v;
                                } else {
                                    v2_store_typed(y_out, out_idx, sum_v, out_dtype_code);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int SUBSPACE_DIM, int BITS, bool SPLIT_K>
static void dispatch_trellis_gemv_v2_mchunk(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    if (batch_m == 1) {
        trellis_gemv_v2_kernel<SUBSPACE_DIM, BITS, 1, SPLIT_K>
            <<<grid, GEMV_V2_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k);
    } else if (batch_m == 2) {
        trellis_gemv_v2_kernel<SUBSPACE_DIM, BITS, 2, SPLIT_K>
            <<<grid, GEMV_V2_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k);
    } else {
        trellis_gemv_v2_kernel<SUBSPACE_DIM, BITS, 4, SPLIT_K>
            <<<grid, GEMV_V2_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM, bool SPLIT_K>
static void dispatch_trellis_gemv_v2_bits(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 1, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        case 2:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 2, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        case 3:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 3, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        case 4:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 4, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        case 5:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 5, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        case 6:
            dispatch_trellis_gemv_v2_mchunk<SUBSPACE_DIM, 6, SPLIT_K>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth,
                a0, a1, out_dtype_code, split_k, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

torch::Tensor mate_cuda_trellis_gemv_v2(
    torch::Tensor x_rot,
    torch::Tensor packed,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t out_features,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim,
    int64_t out_dtype_code) {
    TORCH_CHECK(x_rot.is_cuda(), "x_rot must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(tile_scales.is_cuda(), "tile_scales must be a CUDA tensor");
    TORCH_CHECK(lut_f32.is_cuda(), "lut_f32 must be a CUDA tensor");
    TORCH_CHECK(x_rot.scalar_type() == torch::kFloat32, "x_rot must be float32");
    TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
    TORCH_CHECK(tile_scales.scalar_type() == torch::kFloat32, "tile_scales must be float32");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(x_rot.dim() == 2, "x_rot must have shape [M, padded_in]");
    TORCH_CHECK(x_rot.size(1) == padded_in, "x_rot.size(1) must equal padded_in");
    TORCH_CHECK(lut_f32.numel() == 64, "lut_f32 must have 64 elements");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(trellis_depth > bits, "trellis_depth must exceed bits");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "padded_in must be divisible by subspace_dim");

    c10::cuda::CUDAGuard device_guard(x_rot.device());
    auto x_c = x_rot.contiguous();
    if ((reinterpret_cast<uintptr_t>(x_c.data_ptr<float>()) & 15u) != 0u) {
        x_c = x_c.clone();
    }
    auto packed_c = packed.contiguous();
    auto scales_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    const int64_t batch_m = x_c.size(0);
    const c10::ScalarType out_st = v2_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, out_features}, x_c.options().dtype(out_st));

    if (batch_m == 0 || out_features == 0 || padded_in == 0) {
        return y_out;
    }

    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t total_tiles = total_blocks * n_groups;
    const int64_t need_bytes = total_tiles * (32 * bits);
    TORCH_CHECK(scales_c.numel() >= total_tiles, "tile_scales too small");
    TORCH_CHECK(packed_c.numel() >= need_bytes, "packed buffer too small");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed_c.data_ptr<uint8_t>()) & 3u) == 0u,
                "packed buffer must be 4-byte aligned");

    const int out_blocks = static_cast<int>(
        (total_blocks + GEMV_V2_WARPS_PER_BLOCK - 1) / GEMV_V2_WARPS_PER_BLOCK);
    int split_k = 1;
    if (batch_m <= 4 && out_blocks <= 128 && n_groups >= 16) {
        if (out_blocks <= 64 && n_groups >= 32) {
            split_k = 4;
        } else {
            split_k = 2;
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* packed_u32 =
        reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>());

    if (split_k > 1) {
        auto partials = torch::empty(
            {split_k, batch_m, out_features}, x_c.options().dtype(torch::kFloat32));
        const dim3 grid(static_cast<unsigned int>(out_blocks),
                        static_cast<unsigned int>(split_k), 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_v2_bits<128, true>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), partials.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), split_k, stream);
        } else {
            dispatch_trellis_gemv_v2_bits<64, true>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), partials.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), split_k, stream);
        }

        const int64_t total_out = batch_m * out_features;
        const int r_threads = 256;
        const int r_grid = static_cast<int>((total_out + r_threads - 1) / r_threads);
        splitk_reduce_cast_kernel<<<r_grid, r_threads, 0, stream>>>(
            partials.data_ptr<float>(), y_out.data_ptr(),
            split_k, total_out, static_cast<int>(out_dtype_code));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const dim3 grid(static_cast<unsigned int>(out_blocks), 1u, 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_v2_bits<128, false>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), 1, stream);
        } else {
            dispatch_trellis_gemv_v2_bits<64, false>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), 1, stream);
        }
    }

    return y_out;
}

// ===========================================================================
// Kernel 2: mate_cuda_trellis_gemv_tc
//   - Zero-spill swap-AB Tensor-Core GEMV for M=1..8 (and chunked M>8).
//   - 4 warps (128 threads) per block; each warp produces 16 output rows x 8
//     tokens using mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
//   - Packed weights are read ONCE from HBM across all M <= 8 tokens,
//     double-buffered via cp.async, and decoded random-access into BF16 A
//     registers via __funnelshift_r + SMEM LUT (no RF->SMEM weight bounce).
//   - X[8, SUBSPACE_DIM] is staged cooperatively in padded SMEM (zero bank
//     conflicts on B loads) and shared by all 4 warps in the CTA.
//   - Tile scales stay in FP32 and apply per group after the MMA K-substeps.
//   - Clean zero-spill scalar SMEM-X fallback on < sm_80.
// ===========================================================================

static constexpr int TC_WARPS_PER_BLOCK = 4;
static constexpr int TC_BLOCK_THREADS = 128;

template <int SUBSPACE_DIM, int BITS>
__device__ __forceinline__ void stage_tc_weights(
    const uint32_t* __restrict__ packed_u32,
    uint32_t* __restrict__ sh_w_stage,
    int p_base,
    int total_blocks,
    int n_groups,
    int g,
    int lane,
    bool aligned_16b) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;  // 8 for B=128, 4 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int STRIDE_U32 = gemv_v2_tile_stride_u32<BITS>();
    constexpr int CHUNKS_16B = 2 * BITS;

    if (aligned_16b) {
        constexpr int TOTAL_CHUNKS = TILES_PER_WARP * CHUNKS_16B;
        constexpr int CHUNK_ITERS = (TOTAL_CHUNKS + 31) / 32;
        #pragma unroll
        for (int it = 0; it < CHUNK_ITERS; ++it) {
            const int c = lane + it * 32;
            if (c < TOTAL_CHUNKS) {
                const int t_id = c / CHUNKS_16B;
                const int c_in = c - t_id * CHUNKS_16B;
                int p_idx = p_base + t_id;
                if (p_idx >= total_blocks) p_idx = total_blocks - 1;
                const uint32_t* src =
                    packed_u32 + (static_cast<int64_t>(p_idx) * n_groups + g) * WORDS_PER_TILE + c_in * 4;
                uint32_t* dst = sh_w_stage + t_id * STRIDE_U32 + c_in * 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_16b(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            }
        }
    } else {
        constexpr int TOTAL_WORDS = TILES_PER_WARP * WORDS_PER_TILE;
        for (int i = lane; i < TOTAL_WORDS; i += 32) {
            const int t_id = i / WORDS_PER_TILE;
            const int w_in = i - t_id * WORDS_PER_TILE;
            int p_idx = p_base + t_id;
            if (p_idx >= total_blocks) p_idx = total_blocks - 1;
            const uint32_t* src =
                packed_u32 + (static_cast<int64_t>(p_idx) * n_groups + g) * WORDS_PER_TILE + w_in;
            uint32_t* dst = sh_w_stage + t_id * STRIDE_U32 + w_in;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            cp_async_4b(dst, src);
#else
            *dst = *src;
#endif
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Random-access CPTC decode of two adjacent weights (k, k+1) in row rr into bf16x2.
// Max span is trellis_depth + BITS <= 22 bits, fitting inside one 32-bit funnel shift.
template <int SUBSPACE_DIM, int BITS>
__device__ __forceinline__ uint32_t extract_cptc_pair_bf16(
    const uint32_t* __restrict__ sh_tile,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    const float* __restrict__ smem_lut) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w_idx = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const int w_next = (w_idx + 1 < WORDS_PER_TILE) ? (w_idx + 1) : 0;

    const uint32_t win = __funnelshift_r(sh_tile[w_idx], sh_tile[w_next], b_off);
    const uint32_t q0 = win & u_mask;
    const uint32_t q1 = (win >> BITS) & u_mask;

    const float w0 = decode_cptc_smem(q0, a0, a1, smem_lut);
    const float w1 = decode_cptc_smem(q1, a0, a1, smem_lut);
    return pack_f32x2_to_bf16x2(w0, w1);
}

template <int SUBSPACE_DIM>
__device__ __forceinline__ void stage_x_group_bf16(
    const float4* __restrict__ x_rot_f4,
    uint32_t* __restrict__ sh_x_buf,
    int m_base,
    int m_cnt,
    int g,
    int64_t stride_f4,
    int tid) {
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;         // 32 for B=128, 16 for B=64
    constexpr int SH_X_STRIDE_U32 = (SUBSPACE_DIM >> 1) + 4;
    constexpr int TOTAL_F4 = 8 * SUBSPACE_F4;              // 256 for B=128, 128 for B=64
    constexpr int ITERS = TOTAL_F4 / TC_BLOCK_THREADS;
    const int64_t g_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int idx = tid + it * TC_BLOCK_THREADS;
        const int n = idx / SUBSPACE_F4;
        const int c4 = idx & (SUBSPACE_F4 - 1);
        uint32_t p0 = 0u;
        uint32_t p1 = 0u;
        if (n < m_cnt) {
            const float4 xv =
                x_rot_f4[static_cast<int64_t>(m_base + n) * stride_f4 + g_f4 + c4];
            p0 = pack_f32x2_to_bf16x2(xv.x, xv.y);
            p1 = pack_f32x2_to_bf16x2(xv.z, xv.w);
        }
        sh_x_buf[n * SH_X_STRIDE_U32 + c4 * 2 + 0] = p0;
        sh_x_buf[n * SH_X_STRIDE_U32 + c4 * 2 + 1] = p1;
    }
}
#else
template <int SUBSPACE_DIM, int BITS>
__device__ __forceinline__ float extract_cptc_single_f32(
    const uint32_t* __restrict__ sh_tile,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    const float* __restrict__ smem_lut) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w_idx = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const int w_next = (w_idx + 1 < WORDS_PER_TILE) ? (w_idx + 1) : 0;

    const uint32_t lo = sh_tile[w_idx];
    const uint32_t hi = sh_tile[w_next];
    const uint32_t win = (b_off == 0) ? lo : ((lo >> b_off) | (hi << (32 - b_off)));
    return decode_cptc_smem(win & u_mask, a0, a1, smem_lut);
}

template <int SUBSPACE_DIM>
__device__ __forceinline__ void stage_x_group_f32(
    const float4* __restrict__ x_rot_f4,
    float* __restrict__ sh_x_buf,
    int m_base,
    int m_cnt,
    int g,
    int64_t stride_f4,
    int tid) {
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;
    constexpr int TOTAL_F4 = 8 * SUBSPACE_F4;
    constexpr int ITERS = TOTAL_F4 / TC_BLOCK_THREADS;
    const int64_t g_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;
    float4* dst_f4 = reinterpret_cast<float4*>(sh_x_buf);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int idx = tid + it * TC_BLOCK_THREADS;
        const int n = idx / SUBSPACE_F4;
        const int c4 = idx & (SUBSPACE_F4 - 1);
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (n < m_cnt) {
            xv = x_rot_f4[static_cast<int64_t>(m_base + n) * stride_f4 + g_f4 + c4];
        }
        dst_f4[n * SUBSPACE_F4 + c4] = xv;
    }
}
#endif

template <int SUBSPACE_DIM, int BITS, bool SPLIT_K>
__global__ void __launch_bounds__(TC_BLOCK_THREADS, 4)
trellis_gemv_tc_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    int split_k) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;  // 8 for B=128, 4 for B=64
    constexpr int STRIDE_U32 = gemv_v2_tile_stride_u32<BITS>();
    constexpr int WARP_W_STAGE_U32 = TILES_PER_WARP * STRIDE_U32;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SH_X_STRIDE_U32 = (SUBSPACE_DIM >> 1) + 4;  // zero bank conflicts on B
    __shared__ uint32_t sh_x[2 * 8 * SH_X_STRIDE_U32];
    __shared__ uint4 sh_w_u4[(TC_WARPS_PER_BLOCK * 2 * WARP_W_STAGE_U32) / 4];
    uint32_t* sh_w = reinterpret_cast<uint32_t*>(sh_w_u4);
#else
    __shared__ float4 sh_x_f4[(8 * SUBSPACE_DIM) / 4];
    float* sh_x = reinterpret_cast<float*>(sh_x_f4);
    __shared__ uint4 sh_w_u4[(TC_WARPS_PER_BLOCK * WARP_W_STAGE_U32) / 4];
    uint32_t* sh_w = reinterpret_cast<uint32_t*>(sh_w_u4);
#endif
    __shared__ float smem_lut[64];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        smem_lut[tid] = lut_f32[tid];
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3

    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global = static_cast<int>(blockIdx.x) * TC_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const bool aligned_16b =
        ((reinterpret_cast<uintptr_t>(packed_u32) & 15u) == 0u);
    const float4* __restrict__ x_rot_f4 = reinterpret_cast<const float4*>(x_rot);
    const int64_t stride_f4 = static_cast<int64_t>(padded_in >> 2);

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if constexpr (SPLIT_K) {
        sk = static_cast<int>(blockIdx.y);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) g_end = n_groups;
    }

    const int r_lo = row_base + group_id;
    const int r_hi = row_base + group_id + 8;
    const int t_lo = group_id / TILE_ROWS;
    const int t_hi = (group_id + 8) / TILE_ROWS;
    const int rr_lo = group_id - t_lo * TILE_ROWS;
    const int rr_hi = (group_id + 8) - t_hi * TILE_ROWS;
    const int p_lo = p_base + t_lo;
    const int p_hi = p_base + t_hi;

    const int64_t out_stride_m = static_cast<int64_t>(out_features);
    const int64_t part_sk_off =
        SPLIT_K ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    for (int m_base = 0; m_base < batch_m; m_base += 8) {
        int m_cnt = batch_m - m_base;
        if (m_cnt > 8) m_cnt = 8;

        // Constant 4 FP32 accumulator registers per lane for all M = 1..8.
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        if (g_start < g_end) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            uint32_t* sh_w_warp = sh_w + w * (2 * WARP_W_STAGE_U32);

            // Prologue: stage g_start into buffer 0.
            stage_x_group_bf16<SUBSPACE_DIM>(
                x_rot_f4, sh_x, m_base, m_cnt, g_start, stride_f4, tid);
            if (warp_active) {
                stage_tc_weights<SUBSPACE_DIM, BITS>(
                    packed_u32, sh_w_warp, p_base, total_blocks,
                    n_groups, g_start, lane, aligned_16b);
            }
            cp_async_commit();
            __syncthreads();

            for (int g = g_start; g < g_end; ++g) {
                const int cur = (g - g_start) & 1;
                const int nxt = cur ^ 1;

                if (g + 1 < g_end) {
                    stage_x_group_bf16<SUBSPACE_DIM>(
                        x_rot_f4, sh_x + nxt * (8 * SH_X_STRIDE_U32),
                        m_base, m_cnt, g + 1, stride_f4, tid);
                    if (warp_active) {
                        stage_tc_weights<SUBSPACE_DIM, BITS>(
                            packed_u32, sh_w_warp + nxt * WARP_W_STAGE_U32,
                            p_base, total_blocks, n_groups, g + 1, lane, aligned_16b);
                    }
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();

                if (warp_active) {
                    const uint32_t* sh_w_cur = sh_w_warp + cur * WARP_W_STAGE_U32;
                    const uint32_t* sh_tile_lo = sh_w_cur + t_lo * STRIDE_U32;
                    const uint32_t* sh_tile_hi = sh_w_cur + t_hi * STRIDE_U32;
                    const uint32_t* sh_x_cur = sh_x + cur * (8 * SH_X_STRIDE_U32);
                    const uint32_t* sh_x_row = sh_x_cur + group_id * SH_X_STRIDE_U32;

                    float tmp0 = 0.0f;
                    float tmp1 = 0.0f;
                    float tmp2 = 0.0f;
                    float tmp3 = 0.0f;

                    #pragma unroll
                    for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 16) {
                        const int k0 = k_step + 2 * tid_in_grp;
                        const int k8 = k0 + 8;

                        const uint32_t a0_r = extract_cptc_pair_bf16<SUBSPACE_DIM, BITS>(
                            sh_tile_lo, rr_lo, k0, m_bits, u_mask, a0, a1, smem_lut);
                        const uint32_t a1_r = extract_cptc_pair_bf16<SUBSPACE_DIM, BITS>(
                            sh_tile_hi, rr_hi, k0, m_bits, u_mask, a0, a1, smem_lut);
                        const uint32_t a2_r = extract_cptc_pair_bf16<SUBSPACE_DIM, BITS>(
                            sh_tile_lo, rr_lo, k8, m_bits, u_mask, a0, a1, smem_lut);
                        const uint32_t a3_r = extract_cptc_pair_bf16<SUBSPACE_DIM, BITS>(
                            sh_tile_hi, rr_hi, k8, m_bits, u_mask, a0, a1, smem_lut);

                        const uint32_t b0_r = sh_x_row[k0 >> 1];
                        const uint32_t b1_r = sh_x_row[k8 >> 1];

                        mma_m16n8k16_bf16(
                            tmp0, tmp1, tmp2, tmp3,
                            a0_r, a1_r, a2_r, a3_r,
                            b0_r, b1_r,
                            tmp0, tmp1, tmp2, tmp3);
                    }

                    const float s_lo = (r_lo < out_features)
                        ? tile_scales[static_cast<int64_t>(p_lo) * n_groups + g]
                        : 0.0f;
                    const float s_hi = (r_hi < out_features)
                        ? tile_scales[static_cast<int64_t>(p_hi) * n_groups + g]
                        : 0.0f;

                    acc0 = fmaf(tmp0, s_lo, acc0);
                    acc1 = fmaf(tmp1, s_lo, acc1);
                    acc2 = fmaf(tmp2, s_hi, acc2);
                    acc3 = fmaf(tmp3, s_hi, acc3);
                }
                // Synchronizes both reuse of cur buffers and visibility of nxt sh_x.
                __syncthreads();
            }
#else
            uint32_t* sh_w_warp = sh_w + w * WARP_W_STAGE_U32;
            const int n0 = 2 * tid_in_grp;
            const int n1 = n0 + 1;

            for (int g = g_start; g < g_end; ++g) {
                stage_x_group_f32<SUBSPACE_DIM>(
                    x_rot_f4, sh_x, m_base, m_cnt, g, stride_f4, tid);
                if (warp_active) {
                    stage_tc_weights<SUBSPACE_DIM, BITS>(
                        packed_u32, sh_w_warp, p_base, total_blocks,
                        n_groups, g, lane, aligned_16b);
                }
                __syncthreads();

                if (warp_active) {
                    const uint32_t* sh_tile_lo = sh_w_warp + t_lo * STRIDE_U32;
                    const uint32_t* sh_tile_hi = sh_w_warp + t_hi * STRIDE_U32;
                    const float* x0_row = sh_x + n0 * SUBSPACE_DIM;
                    const float* x1_row = sh_x + n1 * SUBSPACE_DIM;

                    float tmp0 = 0.0f;
                    float tmp1 = 0.0f;
                    float tmp2 = 0.0f;
                    float tmp3 = 0.0f;

                    for (int k = 0; k < SUBSPACE_DIM; ++k) {
                        const float w_lo = extract_cptc_single_f32<SUBSPACE_DIM, BITS>(
                            sh_tile_lo, rr_lo, k, m_bits, u_mask, a0, a1, smem_lut);
                        const float w_hi = extract_cptc_single_f32<SUBSPACE_DIM, BITS>(
                            sh_tile_hi, rr_hi, k, m_bits, u_mask, a0, a1, smem_lut);
                        const float xv0 = x0_row[k];
                        const float xv1 = x1_row[k];
                        tmp0 = fmaf(w_lo, xv0, tmp0);
                        tmp1 = fmaf(w_lo, xv1, tmp1);
                        tmp2 = fmaf(w_hi, xv0, tmp2);
                        tmp3 = fmaf(w_hi, xv1, tmp3);
                    }

                    const float s_lo = (r_lo < out_features)
                        ? tile_scales[static_cast<int64_t>(p_lo) * n_groups + g]
                        : 0.0f;
                    const float s_hi = (r_hi < out_features)
                        ? tile_scales[static_cast<int64_t>(p_hi) * n_groups + g]
                        : 0.0f;

                    acc0 = fmaf(tmp0, s_lo, acc0);
                    acc1 = fmaf(tmp1, s_lo, acc1);
                    acc2 = fmaf(tmp2, s_hi, acc2);
                    acc3 = fmaf(tmp3, s_hi, acc3);
                }
                __syncthreads();
            }
#endif
        }

        if (warp_active) {
            const int n0 = 2 * tid_in_grp;
            const int n1 = n0 + 1;
            if (r_lo < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_lo;
                    if constexpr (SPLIT_K) {
                        partials[part_sk_off + idx] = acc0;
                    } else {
                        v2_store_typed(y_out, idx, acc0, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_lo;
                    if constexpr (SPLIT_K) {
                        partials[part_sk_off + idx] = acc1;
                    } else {
                        v2_store_typed(y_out, idx, acc1, out_dtype_code);
                    }
                }
            }
            if (r_hi < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_hi;
                    if constexpr (SPLIT_K) {
                        partials[part_sk_off + idx] = acc2;
                    } else {
                        v2_store_typed(y_out, idx, acc2, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_hi;
                    if constexpr (SPLIT_K) {
                        partials[part_sk_off + idx] = acc3;
                    } else {
                        v2_store_typed(y_out, idx, acc3, out_dtype_code);
                    }
                }
            }
        }
    }
}

template <int SUBSPACE_DIM, bool SPLIT_K>
static void dispatch_trellis_gemv_tc_bits(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 1, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        case 2:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 2, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        case 3:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 3, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        case 4:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 4, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        case 5:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 5, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        case 6:
            trellis_gemv_tc_kernel<SUBSPACE_DIM, 6, SPLIT_K>
                <<<grid, TC_BLOCK_THREADS, 0, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, y_out, partials,
                    batch_m, out_features, padded_in, trellis_depth,
                    a0, a1, out_dtype_code, split_k);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_trellis_gemv_tc(
    torch::Tensor x_rot,
    torch::Tensor packed,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t out_features,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim,
    int64_t out_dtype_code) {
    TORCH_CHECK(x_rot.is_cuda(), "x_rot must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(tile_scales.is_cuda(), "tile_scales must be a CUDA tensor");
    TORCH_CHECK(lut_f32.is_cuda(), "lut_f32 must be a CUDA tensor");
    TORCH_CHECK(x_rot.scalar_type() == torch::kFloat32, "x_rot must be float32");
    TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
    TORCH_CHECK(tile_scales.scalar_type() == torch::kFloat32, "tile_scales must be float32");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(x_rot.dim() == 2, "x_rot must have shape [M, padded_in]");
    TORCH_CHECK(x_rot.size(1) == padded_in, "x_rot.size(1) must equal padded_in");
    TORCH_CHECK(lut_f32.numel() == 64, "lut_f32 must have 64 elements");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(trellis_depth > bits, "trellis_depth must exceed bits");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "padded_in must be divisible by subspace_dim");

    c10::cuda::CUDAGuard device_guard(x_rot.device());
    auto x_c = x_rot.contiguous();
    if ((reinterpret_cast<uintptr_t>(x_c.data_ptr<float>()) & 15u) != 0u) {
        x_c = x_c.clone();
    }
    auto packed_c = packed.contiguous();
    auto scales_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    const int64_t batch_m = x_c.size(0);
    const c10::ScalarType out_st = v2_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, out_features}, x_c.options().dtype(out_st));

    if (batch_m == 0 || out_features == 0 || padded_in == 0) {
        return y_out;
    }

    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t total_tiles = total_blocks * n_groups;
    const int64_t need_bytes = total_tiles * (32 * bits);
    TORCH_CHECK(scales_c.numel() >= total_tiles, "tile_scales too small");
    TORCH_CHECK(packed_c.numel() >= need_bytes, "packed buffer too small");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed_c.data_ptr<uint8_t>()) & 3u) == 0u,
                "packed buffer must be 4-byte aligned");

    constexpr int ROWS_PER_CTA = TC_WARPS_PER_BLOCK * 16;  // 64 rows/CTA
    const int out_blocks = static_cast<int>((out_features + ROWS_PER_CTA - 1) / ROWS_PER_CTA);

    int split_k = 1;
    if (batch_m <= 8 && out_blocks < 116 && n_groups >= 8) {
        if (out_blocks <= 32 && n_groups >= 16) {
            split_k = 8;
        } else if (out_blocks <= 64) {
            split_k = 4;
        } else {
            split_k = 2;
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* packed_u32 =
        reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>());

    if (split_k > 1) {
        auto partials = torch::empty(
            {split_k, batch_m, out_features}, x_c.options().dtype(torch::kFloat32));
        const dim3 grid(static_cast<unsigned int>(out_blocks),
                        static_cast<unsigned int>(split_k), 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_tc_bits<128, true>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), partials.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), split_k, stream);
        } else {
            dispatch_trellis_gemv_tc_bits<64, true>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), partials.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), split_k, stream);
        }

        const int64_t total_out = batch_m * out_features;
        const int r_threads = 256;
        const int r_grid = static_cast<int>((total_out + r_threads - 1) / r_threads);
        splitk_reduce_cast_kernel<<<r_grid, r_threads, 0, stream>>>(
            partials.data_ptr<float>(), y_out.data_ptr(),
            split_k, total_out, static_cast<int>(out_dtype_code));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const dim3 grid(static_cast<unsigned int>(out_blocks), 1u, 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_tc_bits<128, false>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), 1, stream);
        } else {
            dispatch_trellis_gemv_tc_bits<64, false>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                static_cast<int>(out_dtype_code), 1, stream);
        }
    }

    return y_out;
}

// ===========================================================================
// Kernel 3: mate_cuda_residual_rmsnorm_fwht & _multi
//   Fused residual add + RMSNorm (with optional weight_offset for Gemma/Qwen3.5)
//   + zero-pad + signed warp-butterfly FWHT in a single kernel launch.
//   Register-resident single HBM read of x and residual for H <= 8192 at both
//   subspace_dim=128 (up to 2 groups/warp) and subspace_dim=64 (up to 4/warp).
// ===========================================================================

template <typename InT, typename SignT, int SUBSPACE_DIM, int GROUPS_PER_WARP>
__global__ void residual_rmsnorm_fwht_kernel(
    const InT* __restrict__ x_in,
    const void* __restrict__ residual_in,
    const void* __restrict__ norm_weight,
    const SignT* __restrict__ signs_in,
    float* __restrict__ x_out,
    InT* __restrict__ updated_residual,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int n_shards,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset) {
    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int64_t row_in_off = m * static_cast<int64_t>(in_features);
    const InT* row_x = x_in + row_in_off;
    InT* row_res_out = updated_residual + row_in_off;
    const int64_t shard_stride = batch_m * static_cast<int64_t>(padded_in);
    const int64_t row_out_off = m * static_cast<int64_t>(padded_in);

    if constexpr (GROUPS_PER_WARP > 0) {
        // Register-resident single-pass path (covers H <= 8192).
        constexpr int ELEMS_PER_LANE = SUBSPACE_DIM / 32;  // 2 for B=64, 4 for B=128
        float h_reg[GROUPS_PER_WARP][ELEMS_PER_LANE];
        float local_sq = 0.0f;

        #pragma unroll
        for (int gl = 0; gl < GROUPS_PER_WARP; ++gl) {
            const int g = warp_id * GROUPS_PER_WARP + gl;
            const int col_base = g * SUBSPACE_DIM + lane * ELEMS_PER_LANE;
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                const int c = col_base + e;
                float hv = 0.0f;
                if (g < n_groups && c < in_features) {
                    hv = v2_to_f32(row_x[c]);
                    if (residual_in != nullptr) {
                        hv += v2_load_typed(residual_in, row_in_off + c, res_dtype_code);
                    }
                    row_res_out[c] = v2_from_f32<InT>(hv);
                    local_sq = fmaf(hv, hv, local_sq);
                }
                h_reg[gl][e] = hv;
            }
        }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
        }
        if (lane == 0) {
            sh_warp_sq[warp_id] = local_sq;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
            }
            if (lane == 0) {
                sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + eps);
            }
        }
        __syncthreads();

        const float inv_rms = sh_inv_rms;

        #pragma unroll
        for (int gl = 0; gl < GROUPS_PER_WARP; ++gl) {
            const int g = warp_id * GROUPS_PER_WARP + gl;
            if (g >= n_groups) {
                continue;
            }
            const int group_col = g * SUBSPACE_DIM;
            const int col_base = group_col + lane * ELEMS_PER_LANE;

            float normed[ELEMS_PER_LANE];
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                const int c = col_base + e;
                if (c < in_features) {
                    const float wv =
                        v2_load_typed(norm_weight, c, w_dtype_code) + weight_offset;
                    normed[e] = h_reg[gl][e] * inv_rms * wv;
                } else {
                    normed[e] = 0.0f;
                }
            }

            for (int sh = 0; sh < n_shards; ++sh) {
                const SignT* s_row = signs_in + static_cast<int64_t>(sh) * padded_in;
                float* dst_row = x_out + static_cast<int64_t>(sh) * shard_stride + row_out_off;
                if constexpr (SUBSPACE_DIM == 64) {
                    float v0 = normed[0] * v2_to_f32(s_row[col_base + 0]);
                    float v1 = normed[1] * v2_to_f32(s_row[col_base + 1]);
                    v2_fwht_64(v0, v1, lane);
                    reinterpret_cast<float2*>(dst_row + group_col)[lane] = make_float2(v0, v1);
                } else {
                    float v0 = normed[0] * v2_to_f32(s_row[col_base + 0]);
                    float v1 = normed[1] * v2_to_f32(s_row[col_base + 1]);
                    float v2 = normed[2] * v2_to_f32(s_row[col_base + 2]);
                    float v3 = normed[3] * v2_to_f32(s_row[col_base + 3]);
                    v2_fwht_128(v0, v1, v2, v3, lane);
                    reinterpret_cast<float4*>(dst_row + group_col)[lane] =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    } else {
        // General fallback for H > 8192: writes updated_residual in pass 1,
        // reads updated_residual back in pass 2 (still 1 read of x and residual).
        float local_sq = 0.0f;
        for (int c = tid; c < in_features; c += static_cast<int>(blockDim.x)) {
            float hv = v2_to_f32(row_x[c]);
            if (residual_in != nullptr) {
                hv += v2_load_typed(residual_in, row_in_off + c, res_dtype_code);
            }
            row_res_out[c] = v2_from_f32<InT>(hv);
            local_sq = fmaf(hv, hv, local_sq);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
        }
        if (lane == 0) {
            sh_warp_sq[warp_id] = local_sq;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
            }
            if (lane == 0) {
                sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + eps);
            }
        }
        __syncthreads();

        const float inv_rms = sh_inv_rms;
        constexpr int ELEMS_PER_LANE = SUBSPACE_DIM / 32;

        for (int g = warp_id; g < n_groups; g += n_warps) {
            const int group_col = g * SUBSPACE_DIM;
            const int col_base = group_col + lane * ELEMS_PER_LANE;

            float normed[ELEMS_PER_LANE];
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                const int c = col_base + e;
                if (c < in_features) {
                    const float hv = v2_to_f32(row_res_out[c]);
                    const float wv =
                        v2_load_typed(norm_weight, c, w_dtype_code) + weight_offset;
                    normed[e] = hv * inv_rms * wv;
                } else {
                    normed[e] = 0.0f;
                }
            }

            for (int sh = 0; sh < n_shards; ++sh) {
                const SignT* s_row = signs_in + static_cast<int64_t>(sh) * padded_in;
                float* dst_row = x_out + static_cast<int64_t>(sh) * shard_stride + row_out_off;
                if constexpr (SUBSPACE_DIM == 64) {
                    float v0 = normed[0] * v2_to_f32(s_row[col_base + 0]);
                    float v1 = normed[1] * v2_to_f32(s_row[col_base + 1]);
                    v2_fwht_64(v0, v1, lane);
                    reinterpret_cast<float2*>(dst_row + group_col)[lane] = make_float2(v0, v1);
                } else {
                    float v0 = normed[0] * v2_to_f32(s_row[col_base + 0]);
                    float v1 = normed[1] * v2_to_f32(s_row[col_base + 1]);
                    float v2 = normed[2] * v2_to_f32(s_row[col_base + 2]);
                    float v3 = normed[3] * v2_to_f32(s_row[col_base + 3]);
                    v2_fwht_128(v0, v1, v2, v3, lane);
                    reinterpret_cast<float4*>(dst_row + group_col)[lane] =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
    v2_pdl_trigger_launch_completion();
}

template <typename InT, typename SignT>
static void dispatch_res_rmsnorm_fwht_dim(
    const InT* x_ptr,
    const void* res_ptr,
    const void* w_ptr,
    const SignT* s_ptr,
    float* out_ptr,
    InT* res_out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int n_shards,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int grid = static_cast<int>(batch_m);

    if (subspace_dim == 128) {
        if (n_groups <= 32) {
            const int threads = n_groups * 32;
            residual_rmsnorm_fwht_kernel<InT, SignT, 128, 1><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        } else if (n_groups <= 64) {
            const int n_warps = (n_groups + 1) / 2;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_kernel<InT, SignT, 128, 2><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        } else {
            residual_rmsnorm_fwht_kernel<InT, SignT, 128, 0><<<grid, 1024, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        }
    } else {
        if (n_groups <= 32) {
            const int threads = n_groups * 32;
            residual_rmsnorm_fwht_kernel<InT, SignT, 64, 1><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        } else if (n_groups <= 64) {
            const int n_warps = (n_groups + 1) / 2;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_kernel<InT, SignT, 64, 2><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        } else if (n_groups <= 128) {
            const int n_warps = (n_groups + 3) / 4;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_kernel<InT, SignT, 64, 4><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        } else {
            residual_rmsnorm_fwht_kernel<InT, SignT, 64, 0><<<grid, 1024, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, out_ptr, res_out_ptr,
                batch_m, in_features, padded_in, n_groups, n_shards,
                res_dtype_code, w_dtype_code, eps, weight_offset);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT>
static void dispatch_res_rmsnorm_fwht_sign(
    const InT* x_ptr,
    const void* res_ptr,
    const void* w_ptr,
    const torch::Tensor& signs,
    float* out_ptr,
    InT* res_out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int n_shards,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset,
    int64_t subspace_dim,
    cudaStream_t stream) {
    if (signs.scalar_type() == torch::kChar) {
        dispatch_res_rmsnorm_fwht_dim<InT, int8_t>(
            x_ptr, res_ptr, w_ptr, signs.data_ptr<int8_t>(), out_ptr, res_out_ptr,
            batch_m, in_features, padded_in, n_groups, n_shards,
            res_dtype_code, w_dtype_code, eps, weight_offset, subspace_dim, stream);
    } else if (signs.scalar_type() == torch::kFloat32) {
        dispatch_res_rmsnorm_fwht_dim<InT, float>(
            x_ptr, res_ptr, w_ptr, signs.data_ptr<float>(), out_ptr, res_out_ptr,
            batch_m, in_features, padded_in, n_groups, n_shards,
            res_dtype_code, w_dtype_code, eps, weight_offset, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
}

static std::tuple<torch::Tensor, torch::Tensor> residual_rmsnorm_fwht_impl(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    bool multi_shard) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(norm_weight.is_cuda(), "norm_weight must be a CUDA tensor");
    TORCH_CHECK(signs.is_cuda(), "signs must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");

    const int64_t in_features = x.size(-1);
    TORCH_CHECK(in_features > 0, "in_features must be positive");
    TORCH_CHECK(norm_weight.numel() == in_features,
                "norm_weight length must match x.size(-1)");
    TORCH_CHECK(padded_in >= in_features,
                "padded_in must be >= in_features");
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "padded_in must be divisible by subspace_dim");

    int64_t n_shards = 1;
    if (multi_shard) {
        TORCH_CHECK(signs.dim() == 2 && signs.size(1) == padded_in,
                    "signs_list must have shape [n_shards, padded_in]");
        n_shards = signs.size(0);
    } else {
        TORCH_CHECK(signs.numel() == padded_in,
                    "signs_in length must match padded_in");
    }

    const bool has_residual = residual.defined() && residual.numel() > 0;
    if (has_residual) {
        TORCH_CHECK(residual.is_cuda(), "residual must be a CUDA tensor");
        TORCH_CHECK(residual.sizes() == x.sizes(),
                    "residual shape must match x shape");
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto w_c = norm_weight.contiguous();
    auto s_c = signs.contiguous();
    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (has_residual) {
        res_c = residual.contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = v2_scalar_type_to_code(res_c.scalar_type());
    }

    std::vector<int64_t> out_sizes;
    if (multi_shard) {
        out_sizes.push_back(n_shards);
    }
    out_sizes.insert(out_sizes.end(), x_c.sizes().begin(), x_c.sizes().end());
    out_sizes.back() = padded_in;

    auto x_rot = torch::empty(out_sizes, x_c.options().dtype(torch::kFloat32));
    auto updated_res = torch::empty_like(x_c);

    const int64_t batch_m = x_c.numel() / in_features;
    if (batch_m == 0 || n_shards == 0) {
        if (batch_m > 0 && n_shards == 0) {
            if (has_residual) {
                updated_res.copy_(x_c + res_c.to(x_c.scalar_type()));
            } else {
                updated_res.copy_(x_c);
            }
        }
        return std::make_tuple(x_rot, updated_res);
    }

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    const int w_dtype_code = v2_scalar_type_to_code(w_c.scalar_type());
    const float eps_f = static_cast<float>(eps);
    const float offset_f = static_cast<float>(weight_offset);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        dispatch_res_rmsnorm_fwht_sign<float>(
            x_c.data_ptr<float>(), res_ptr, w_c.data_ptr(), s_c,
            x_rot.data_ptr<float>(), updated_res.data_ptr<float>(),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, static_cast<int>(n_shards), res_dtype_code, w_dtype_code,
            eps_f, offset_f, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        dispatch_res_rmsnorm_fwht_sign<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            res_ptr, w_c.data_ptr(), s_c,
            x_rot.data_ptr<float>(),
            reinterpret_cast<__half*>(updated_res.data_ptr<at::Half>()),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, static_cast<int>(n_shards), res_dtype_code, w_dtype_code,
            eps_f, offset_f, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch_res_rmsnorm_fwht_sign<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            res_ptr, w_c.data_ptr(), s_c,
            x_rot.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(updated_res.data_ptr<at::BFloat16>()),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, static_cast<int>(n_shards), res_dtype_code, w_dtype_code,
            eps_f, offset_f, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return std::make_tuple(x_rot, updated_res);
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_residual_rmsnorm_fwht(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset) {
    return residual_rmsnorm_fwht_impl(
        x, residual, norm_weight, signs_in,
        eps, padded_in, subspace_dim, weight_offset, false);
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_residual_rmsnorm_fwht_multi(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_list,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset) {
    return residual_rmsnorm_fwht_impl(
        x, residual, norm_weight, signs_list,
        eps, padded_in, subspace_dim, weight_offset, true);
}

// ===========================================================================
// Kernel 4: mate_cuda_swiglu_fwht & mate_cuda_swiglu_packed_fwht
//   Fused silu(gate) * up + zero-pad + signs_in + warp-butterfly FWHT.
//   0 shared memory, 1 warp per (m, g) subspace block.
//   Supports separate (gate [..., I], up [..., I]) or packed gate_up [..., 2*I]
//   (when up is empty or via mate_cuda_swiglu_packed_fwht).
// ===========================================================================

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

template <typename InT, typename SignT, int SUBSPACE_DIM, bool PACKED>
__global__ void swiglu_fwht_kernel(
    const InT* __restrict__ gate_ptr,
    const InT* __restrict__ up_ptr,
    const SignT* __restrict__ signs_in,
    float* __restrict__ x_out,
    int64_t total_groups,
    int inter_dim,
    int padded_in,
    int n_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp_global =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp_global < total_groups) {
        const int64_t m = grp_global / n_groups;
        const int g = static_cast<int>(grp_global - m * n_groups);
        const int group_col = g * SUBSPACE_DIM;
        const int64_t out_off = m * static_cast<int64_t>(padded_in) + group_col;

        const InT* row_gate;
        const InT* row_up;
        if constexpr (PACKED) {
            row_gate = gate_ptr + m * static_cast<int64_t>(inter_dim * 2);
            row_up = row_gate + inter_dim;
        } else {
            row_gate = gate_ptr + m * static_cast<int64_t>(inter_dim);
            row_up = up_ptr + m * static_cast<int64_t>(inter_dim);
        }

        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = group_col + lane * 2;
            const int c1 = c0 + 1;
            float v0 = (c0 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c0]), v2_to_f32(row_up[c0])) *
                   v2_to_f32(signs_in[c0]))
                : 0.0f;
            float v1 = (c1 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c1]), v2_to_f32(row_up[c1])) *
                   v2_to_f32(signs_in[c1]))
                : 0.0f;
            v2_fwht_64(v0, v1, lane);
            reinterpret_cast<float2*>(x_out + out_off)[lane] = make_float2(v0, v1);
        } else {
            const int c0 = group_col + lane * 4;
            float v0 = (c0 + 0 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c0 + 0]), v2_to_f32(row_up[c0 + 0])) *
                   v2_to_f32(signs_in[c0 + 0]))
                : 0.0f;
            float v1 = (c0 + 1 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c0 + 1]), v2_to_f32(row_up[c0 + 1])) *
                   v2_to_f32(signs_in[c0 + 1]))
                : 0.0f;
            float v2 = (c0 + 2 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c0 + 2]), v2_to_f32(row_up[c0 + 2])) *
                   v2_to_f32(signs_in[c0 + 2]))
                : 0.0f;
            float v3 = (c0 + 3 < inter_dim)
                ? (silu_mul_f32(v2_to_f32(row_gate[c0 + 3]), v2_to_f32(row_up[c0 + 3])) *
                   v2_to_f32(signs_in[c0 + 3]))
                : 0.0f;
            v2_fwht_128(v0, v1, v2, v3, lane);
            reinterpret_cast<float4*>(x_out + out_off)[lane] =
                make_float4(v0, v1, v2, v3);
        }
    }
    v2_pdl_trigger_launch_completion();
}

template <typename InT, typename SignT, bool PACKED>
static void dispatch_swiglu_fwht_dim(
    const InT* gate_ptr,
    const InT* up_ptr,
    const SignT* s_ptr,
    float* out_ptr,
    int64_t total_groups,
    int inter_dim,
    int padded_in,
    int n_groups,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int threads = (total_groups <= 256) ? 32 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid = static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);

    if (subspace_dim == 128) {
        swiglu_fwht_kernel<InT, SignT, 128, PACKED><<<grid, threads, 0, stream>>>(
            gate_ptr, up_ptr, s_ptr, out_ptr,
            total_groups, inter_dim, padded_in, n_groups);
    } else {
        swiglu_fwht_kernel<InT, SignT, 64, PACKED><<<grid, threads, 0, stream>>>(
            gate_ptr, up_ptr, s_ptr, out_ptr,
            total_groups, inter_dim, padded_in, n_groups);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, bool PACKED>
static void dispatch_swiglu_fwht_sign(
    const InT* gate_ptr,
    const InT* up_ptr,
    const torch::Tensor& signs_in,
    float* out_ptr,
    int64_t total_groups,
    int inter_dim,
    int padded_in,
    int n_groups,
    int64_t subspace_dim,
    cudaStream_t stream) {
    if (signs_in.scalar_type() == torch::kChar) {
        dispatch_swiglu_fwht_dim<InT, int8_t, PACKED>(
            gate_ptr, up_ptr, signs_in.data_ptr<int8_t>(), out_ptr,
            total_groups, inter_dim, padded_in, n_groups, subspace_dim, stream);
    } else if (signs_in.scalar_type() == torch::kFloat32) {
        dispatch_swiglu_fwht_dim<InT, float, PACKED>(
            gate_ptr, up_ptr, signs_in.data_ptr<float>(), out_ptr,
            total_groups, inter_dim, padded_in, n_groups, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
}

torch::Tensor mate_cuda_swiglu_fwht(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    TORCH_CHECK(gate.is_cuda(), "gate must be a CUDA tensor");
    TORCH_CHECK(signs_in.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(gate.dim() >= 1, "gate must have at least 1 dimension");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");

    const bool packed =
        (!up.defined() || (up.numel() == 0 && up.sizes() != gate.sizes()));
    int64_t inter_dim = 0;
    if (packed) {
        TORCH_CHECK((gate.size(-1) & 1) == 0,
                    "packed gate_up last dim must be even (2 * inter_dim)");
        inter_dim = gate.size(-1) / 2;
    } else {
        TORCH_CHECK(up.is_cuda(), "up must be a CUDA tensor");
        TORCH_CHECK(up.sizes() == gate.sizes(), "up shape must match gate shape");
        TORCH_CHECK(up.scalar_type() == gate.scalar_type(),
                    "up dtype must match gate dtype");
        inter_dim = gate.size(-1);
    }

    TORCH_CHECK(inter_dim > 0, "inter_dim must be positive");
    TORCH_CHECK(padded_in >= inter_dim, "padded_in must be >= inter_dim");
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "padded_in must be divisible by subspace_dim");
    TORCH_CHECK(signs_in.numel() == padded_in,
                "signs_in length must match padded_in");

    c10::cuda::CUDAGuard device_guard(gate.device());
    auto gate_c = gate.contiguous();
    auto s_c = signs_in.contiguous();
    torch::Tensor up_c;
    if (!packed) {
        up_c = up.contiguous();
    }

    std::vector<int64_t> out_sizes(gate_c.sizes().begin(), gate_c.sizes().end());
    out_sizes.back() = padded_in;
    auto out = torch::empty(out_sizes, gate_c.options().dtype(torch::kFloat32));

    const int64_t last_dim = gate_c.size(-1);
    const int64_t batch_m = gate_c.numel() / last_dim;
    if (batch_m == 0) {
        return out;
    }

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    const int64_t total_groups = batch_m * n_groups;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (packed) {
        if (gate_c.scalar_type() == torch::kFloat32) {
            dispatch_swiglu_fwht_sign<float, true>(
                gate_c.data_ptr<float>(), nullptr, s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else if (gate_c.scalar_type() == torch::kFloat16) {
            dispatch_swiglu_fwht_sign<__half, true>(
                reinterpret_cast<const __half*>(gate_c.data_ptr<at::Half>()),
                nullptr, s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else if (gate_c.scalar_type() == torch::kBFloat16) {
            dispatch_swiglu_fwht_sign<__nv_bfloat16, true>(
                reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr<at::BFloat16>()),
                nullptr, s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else {
            TORCH_CHECK(false, "gate must be float32, float16, or bfloat16");
        }
    } else {
        if (gate_c.scalar_type() == torch::kFloat32) {
            dispatch_swiglu_fwht_sign<float, false>(
                gate_c.data_ptr<float>(), up_c.data_ptr<float>(),
                s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else if (gate_c.scalar_type() == torch::kFloat16) {
            dispatch_swiglu_fwht_sign<__half, false>(
                reinterpret_cast<const __half*>(gate_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(up_c.data_ptr<at::Half>()),
                s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else if (gate_c.scalar_type() == torch::kBFloat16) {
            dispatch_swiglu_fwht_sign<__nv_bfloat16, false>(
                reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(up_c.data_ptr<at::BFloat16>()),
                s_c, out.data_ptr<float>(),
                total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in),
                n_groups, subspace_dim, stream);
        } else {
            TORCH_CHECK(false, "gate must be float32, float16, or bfloat16");
        }
    }

    return out;
}

torch::Tensor mate_cuda_swiglu_packed_fwht(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    return mate_cuda_swiglu_fwht(
        gate_up, torch::Tensor(), signs_in, padded_in, subspace_dim);
}

// ---------------------------------------------------------------------------
// Fused INT8-quantizing FWHT epilogues (zero separate v3_quantize_x_i8 launch)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void v2_warp_store_i8_64(
    float v0, float v1, int lane, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc,
    int32_t* __restrict__ x_bias_out = nullptr) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const bool nz = (amax > 1e-8f);
    const float sc = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    int q0 = static_cast<int>(rintf(v0 * inv)); q0 = max(-127, min(127, q0));
    int q1 = static_cast<int>(rintf(v1 * inv)); q1 = max(-127, min(127, q1));
    const uint16_t pk =
        static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
    reinterpret_cast<uint16_t*>(dst_i8)[lane] = pk;
    if (x_bias_out != nullptr) {
        int s = q0 + q1;
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
        }
        if (lane == 0) {
            *x_bias_out = -255 * s;
        }
    }
}

__device__ __forceinline__ void v2_warp_store_i8_128(
    float v0, float v1, float v2, float v3, int lane,
    int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc,
    int32_t* __restrict__ x_bias_out = nullptr) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const bool nz = (amax > 1e-8f);
    const float sc = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    int q0 = static_cast<int>(rintf(v0 * inv)); q0 = max(-127, min(127, q0));
    int q1 = static_cast<int>(rintf(v1 * inv)); q1 = max(-127, min(127, q1));
    int q2 = static_cast<int>(rintf(v2 * inv)); q2 = max(-127, min(127, q2));
    int q3 = static_cast<int>(rintf(v3 * inv)); q3 = max(-127, min(127, q3));
    const uint32_t pk =
        static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    reinterpret_cast<uint32_t*>(dst_i8)[lane] = pk;
    if (x_bias_out != nullptr) {
        // Lanes 0..15 store bytes 0..63 (block 0); lanes 16..31 store bytes 64..127 (block 1).
        int s = (q0 + q1) + (q2 + q3);
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
        }
        if ((lane & 15) == 0) {
            x_bias_out[lane >> 4] = -255 * s;
        }
    }
}

template <typename InT, typename SignT, int SUBSPACE_DIM, int GROUPS_PER_WARP>
__global__ void residual_rmsnorm_fwht_i8_kernel(
    const InT* __restrict__ x_in,
    const void* __restrict__ residual_in,
    const void* __restrict__ norm_weight,
    const SignT* __restrict__ signs_in,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    InT* __restrict__ updated_res_out,
    InT* __restrict__ normed_out,
    int in_features,
    int padded_in,
    int n_groups,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset,
    int32_t* __restrict__ x_bias_out = nullptr) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int64_t row_in_off = m * static_cast<int64_t>(in_features);
    const int64_t row_out_off = m * static_cast<int64_t>(padded_in);
    const int64_t row_sc_off = m * static_cast<int64_t>(n_groups);
    const int64_t row_bias_off = m * static_cast<int64_t>(padded_in >> 6);
    const InT* row_x = x_in + row_in_off;
    InT* row_res_out = updated_res_out + row_in_off;
    InT* row_norm_out = (normed_out != nullptr) ? (normed_out + row_in_off) : nullptr;
    int32_t* row_bias_out = (x_bias_out != nullptr) ? (x_bias_out + row_bias_off) : nullptr;
    const __nv_bfloat16* row_res_bf16 =
        (residual_in != nullptr && res_dtype_code == 2)
            ? (reinterpret_cast<const __nv_bfloat16*>(residual_in) + row_in_off)
            : nullptr;
    const __nv_bfloat16* w_bf16 =
        (w_dtype_code == 2) ? reinterpret_cast<const __nv_bfloat16*>(norm_weight) : nullptr;

    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    constexpr int ELEMS_PER_LANE = SUBSPACE_DIM / 32;  // 2 for B=64, 4 for B=128
    constexpr uintptr_t VEC_ALIGN_MASK = (SUBSPACE_DIM == 128) ? 7u : 3u;
    constexpr uintptr_t SIGN_ALIGN_MASK = (SUBSPACE_DIM == 128) ? 3u : 1u;

    const bool x_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        ((reinterpret_cast<uintptr_t>(row_x) & VEC_ALIGN_MASK) == 0u) &&
        ((reinterpret_cast<uintptr_t>(row_res_out) & VEC_ALIGN_MASK) == 0u);
    const bool res_vec_bf16 =
        (row_res_bf16 != nullptr) &&
        ((reinterpret_cast<uintptr_t>(row_res_bf16) & VEC_ALIGN_MASK) == 0u);
    const bool pass1_vec_bf16 =
        x_vec_bf16 && (residual_in == nullptr || res_vec_bf16);
    const bool w_vec_bf16 =
        (w_bf16 != nullptr) &&
        ((reinterpret_cast<uintptr_t>(w_bf16) & VEC_ALIGN_MASK) == 0u);
    const bool norm_out_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        (row_norm_out != nullptr) &&
        ((reinterpret_cast<uintptr_t>(row_norm_out) & VEC_ALIGN_MASK) == 0u);
    const bool sign_vec_i8 =
        std::is_same<SignT, int8_t>::value &&
        ((reinterpret_cast<uintptr_t>(signs_in) & SIGN_ALIGN_MASK) == 0u);

    if constexpr (GROUPS_PER_WARP > 0) {
        // Register-resident single HBM read path (K <= 8192): Pass 2 reads h_reg
        // directly instead of re-reading updated_res_out from global memory.
        float h_reg[GROUPS_PER_WARP][ELEMS_PER_LANE];
        float local_sq = 0.0f;

        #pragma unroll
        for (int gl = 0; gl < GROUPS_PER_WARP; ++gl) {
            const int g = warp_id * GROUPS_PER_WARP + gl;
            const int col_base = g * SUBSPACE_DIM + lane * ELEMS_PER_LANE;
            bool handled_vec = false;
            if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                if (pass1_vec_bf16 && g < n_groups && (col_base + ELEMS_PER_LANE <= in_features)) {
                    handled_vec = true;
                    if constexpr (SUBSPACE_DIM == 128) {
                        const uint2 vx = *reinterpret_cast<const uint2*>(row_x + col_base);
                        float2 f01 = v2_bf16x2_to_f32x2(vx.x);
                        float2 f23 = v2_bf16x2_to_f32x2(vx.y);
                        if (row_res_bf16 != nullptr) {
                            const uint2 vr = *reinterpret_cast<const uint2*>(row_res_bf16 + col_base);
                            const float2 r01 = v2_bf16x2_to_f32x2(vr.x);
                            const float2 r23 = v2_bf16x2_to_f32x2(vr.y);
                            f01.x += r01.x;
                            f01.y += r01.y;
                            f23.x += r23.x;
                            f23.y += r23.y;
                        }
                        const uint32_t b01 = v2_f32x2_to_bf16x2(f01.x, f01.y);
                        const uint32_t b23 = v2_f32x2_to_bf16x2(f23.x, f23.y);
                        *reinterpret_cast<uint2*>(row_res_out + col_base) = make_uint2(b01, b23);
                        f01 = v2_bf16x2_to_f32x2(b01);
                        f23 = v2_bf16x2_to_f32x2(b23);
                        h_reg[gl][0] = f01.x;
                        h_reg[gl][1] = f01.y;
                        h_reg[gl][2] = f23.x;
                        h_reg[gl][3] = f23.y;
                        local_sq = fmaf(f01.x, f01.x, local_sq);
                        local_sq = fmaf(f01.y, f01.y, local_sq);
                        local_sq = fmaf(f23.x, f23.x, local_sq);
                        local_sq = fmaf(f23.y, f23.y, local_sq);
                    } else {
                        const uint32_t vx = *reinterpret_cast<const uint32_t*>(row_x + col_base);
                        float2 f01 = v2_bf16x2_to_f32x2(vx);
                        if (row_res_bf16 != nullptr) {
                            const uint32_t vr = *reinterpret_cast<const uint32_t*>(row_res_bf16 + col_base);
                            const float2 r01 = v2_bf16x2_to_f32x2(vr);
                            f01.x += r01.x;
                            f01.y += r01.y;
                        }
                        const uint32_t b01 = v2_f32x2_to_bf16x2(f01.x, f01.y);
                        *reinterpret_cast<uint32_t*>(row_res_out + col_base) = b01;
                        f01 = v2_bf16x2_to_f32x2(b01);
                        h_reg[gl][0] = f01.x;
                        h_reg[gl][1] = f01.y;
                        local_sq = fmaf(f01.x, f01.x, local_sq);
                        local_sq = fmaf(f01.y, f01.y, local_sq);
                    }
                }
            }
            if (!handled_vec) {
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    const int c = col_base + e;
                    float hv = 0.0f;
                    if (g < n_groups && c < in_features) {
                        hv = v2_to_f32(row_x[c]);
                        if (residual_in != nullptr) {
                            hv += v2_load_typed(residual_in, row_in_off + c, res_dtype_code);
                        }
                        const InT hv_out = v2_from_f32<InT>(hv);
                        row_res_out[c] = hv_out;
                        hv = v2_to_f32(hv_out);
                        local_sq = fmaf(hv, hv, local_sq);
                    }
                    h_reg[gl][e] = hv;
                }
            }
        }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
        }
        if (lane == 0) sh_warp_sq[warp_id] = local_sq;
        __syncthreads();

        if (warp_id == 0) {
            float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
            }
            if (lane == 0) {
                sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + eps);
            }
        }
        __syncthreads();
        const float inv_rms = sh_inv_rms;

        #pragma unroll
        for (int gl = 0; gl < GROUPS_PER_WARP; ++gl) {
            const int g = warp_id * GROUPS_PER_WARP + gl;
            if (g >= n_groups) {
                continue;
            }
            const int group_col = g * SUBSPACE_DIM;
            const int col_base = group_col + lane * ELEMS_PER_LANE;
            float vals[ELEMS_PER_LANE];

            if (col_base + ELEMS_PER_LANE <= in_features) {
                float wv[ELEMS_PER_LANE];
                if (w_vec_bf16) {
                    if constexpr (SUBSPACE_DIM == 128) {
                        const uint2 vw = *reinterpret_cast<const uint2*>(w_bf16 + col_base);
                        const float2 w01 = v2_bf16x2_to_f32x2(vw.x);
                        const float2 w23 = v2_bf16x2_to_f32x2(vw.y);
                        wv[0] = w01.x + weight_offset;
                        wv[1] = w01.y + weight_offset;
                        wv[2] = w23.x + weight_offset;
                        wv[3] = w23.y + weight_offset;
                    } else {
                        const uint32_t vw = *reinterpret_cast<const uint32_t*>(w_bf16 + col_base);
                        const float2 w01 = v2_bf16x2_to_f32x2(vw);
                        wv[0] = w01.x + weight_offset;
                        wv[1] = w01.y + weight_offset;
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        wv[e] = v2_load_typed(norm_weight, col_base + e, w_dtype_code) + weight_offset;
                    }
                }

                float normed[ELEMS_PER_LANE];
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    normed[e] = h_reg[gl][e] * inv_rms * wv[e];
                }

                if (row_norm_out != nullptr) {
                    bool stored_vec = false;
                    if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                        if (norm_out_vec_bf16) {
                            stored_vec = true;
                            if constexpr (SUBSPACE_DIM == 128) {
                                *reinterpret_cast<uint2*>(row_norm_out + col_base) = make_uint2(
                                    v2_f32x2_to_bf16x2(normed[0], normed[1]),
                                    v2_f32x2_to_bf16x2(normed[2], normed[3]));
                            } else {
                                *reinterpret_cast<uint32_t*>(row_norm_out + col_base) =
                                    v2_f32x2_to_bf16x2(normed[0], normed[1]);
                            }
                        }
                    }
                    if (!stored_vec) {
                        #pragma unroll
                        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                            row_norm_out[col_base + e] = v2_from_f32<InT>(normed[e]);
                        }
                    }
                }

                bool loaded_signs_vec = false;
                if constexpr (std::is_same<SignT, int8_t>::value) {
                    if (sign_vec_i8) {
                        loaded_signs_vec = true;
                        if constexpr (SUBSPACE_DIM == 128) {
                            const char4 sv = *reinterpret_cast<const char4*>(signs_in + col_base);
                            vals[0] = normed[0] * static_cast<float>(sv.x);
                            vals[1] = normed[1] * static_cast<float>(sv.y);
                            vals[2] = normed[2] * static_cast<float>(sv.z);
                            vals[3] = normed[3] * static_cast<float>(sv.w);
                        } else {
                            const char2 sv = *reinterpret_cast<const char2*>(signs_in + col_base);
                            vals[0] = normed[0] * static_cast<float>(sv.x);
                            vals[1] = normed[1] * static_cast<float>(sv.y);
                        }
                    }
                }
                if (!loaded_signs_vec) {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        vals[e] = normed[e] * v2_to_f32(signs_in[col_base + e]);
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    const int c = col_base + e;
                    if (c < in_features) {
                        const float wv = v2_load_typed(norm_weight, c, w_dtype_code) + weight_offset;
                        const float normed = h_reg[gl][e] * inv_rms * wv;
                        if (row_norm_out != nullptr) {
                            row_norm_out[c] = v2_from_f32<InT>(normed);
                        }
                        vals[e] = normed * v2_to_f32(signs_in[c]);
                    } else {
                        vals[e] = 0.0f;
                    }
                }
            }

            if constexpr (SUBSPACE_DIM == 64) {
                v2_fwht_64(vals[0], vals[1], lane);
                v2_warp_store_i8_64(
                    vals[0], vals[1], lane,
                    x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                    (row_bias_out != nullptr) ? (row_bias_out + g) : nullptr);
            } else {
                v2_fwht_128(vals[0], vals[1], vals[2], vals[3], lane);
                v2_warp_store_i8_128(
                    vals[0], vals[1], vals[2], vals[3], lane,
                    x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                    (row_bias_out != nullptr) ? (row_bias_out + (g << 1)) : nullptr);
            }
        }
    } else {
        // Fallback for K > 8192: vectorized uint4 BF16 pass 1 + two-pass readback.
        float local_sq = 0.0f;
        bool ran_vec4 = false;
        if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
            const bool vec4_ok =
                ((reinterpret_cast<uintptr_t>(row_x) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(row_res_out) & 15u) == 0u) &&
                (residual_in == nullptr ||
                 (row_res_bf16 != nullptr &&
                  ((reinterpret_cast<uintptr_t>(row_res_bf16) & 15u) == 0u)));
            if (vec4_ok) {
                ran_vec4 = true;
                const int vec_n = in_features >> 3;
                for (int vi = tid; vi < vec_n; vi += static_cast<int>(blockDim.x)) {
                    const uint4 vx = reinterpret_cast<const uint4*>(row_x)[vi];
                    float2 f0 = v2_bf16x2_to_f32x2(vx.x);
                    float2 f1 = v2_bf16x2_to_f32x2(vx.y);
                    float2 f2 = v2_bf16x2_to_f32x2(vx.z);
                    float2 f3 = v2_bf16x2_to_f32x2(vx.w);
                    if (row_res_bf16 != nullptr) {
                        const uint4 vr = reinterpret_cast<const uint4*>(row_res_bf16)[vi];
                        const float2 r0 = v2_bf16x2_to_f32x2(vr.x);
                        const float2 r1 = v2_bf16x2_to_f32x2(vr.y);
                        const float2 r2 = v2_bf16x2_to_f32x2(vr.z);
                        const float2 r3 = v2_bf16x2_to_f32x2(vr.w);
                        f0.x += r0.x; f0.y += r0.y;
                        f1.x += r1.x; f1.y += r1.y;
                        f2.x += r2.x; f2.y += r2.y;
                        f3.x += r3.x; f3.y += r3.y;
                    }
                    reinterpret_cast<uint4*>(row_res_out)[vi] = make_uint4(
                        v2_f32x2_to_bf16x2(f0.x, f0.y),
                        v2_f32x2_to_bf16x2(f1.x, f1.y),
                        v2_f32x2_to_bf16x2(f2.x, f2.y),
                        v2_f32x2_to_bf16x2(f3.x, f3.y));
                    local_sq = fmaf(f0.x, f0.x, local_sq);
                    local_sq = fmaf(f0.y, f0.y, local_sq);
                    local_sq = fmaf(f1.x, f1.x, local_sq);
                    local_sq = fmaf(f1.y, f1.y, local_sq);
                    local_sq = fmaf(f2.x, f2.x, local_sq);
                    local_sq = fmaf(f2.y, f2.y, local_sq);
                    local_sq = fmaf(f3.x, f3.x, local_sq);
                    local_sq = fmaf(f3.y, f3.y, local_sq);
                }
                for (int c = (vec_n << 3) + tid; c < in_features; c += static_cast<int>(blockDim.x)) {
                    float hv = v2_to_f32(row_x[c]);
                    if (row_res_bf16 != nullptr) {
                        hv += v2_to_f32(row_res_bf16[c]);
                    }
                    row_res_out[c] = v2_from_f32<InT>(hv);
                    local_sq = fmaf(hv, hv, local_sq);
                }
            }
        }
        if (!ran_vec4) {
            for (int c = tid; c < in_features; c += static_cast<int>(blockDim.x)) {
                float hv = v2_to_f32(row_x[c]);
                if (residual_in != nullptr) {
                    hv += v2_load_typed(residual_in, row_in_off + c, res_dtype_code);
                }
                row_res_out[c] = v2_from_f32<InT>(hv);
                local_sq = fmaf(hv, hv, local_sq);
            }
        }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
        }
        if (lane == 0) sh_warp_sq[warp_id] = local_sq;
        __syncthreads();

        if (warp_id == 0) {
            float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
            }
            if (lane == 0) {
                sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + eps);
            }
        }
        __syncthreads();
        const float inv_rms = sh_inv_rms;

        for (int g = warp_id; g < n_groups; g += n_warps) {
            const int group_col = g * SUBSPACE_DIM;
            const int col_base = group_col + lane * ELEMS_PER_LANE;
            float vals[ELEMS_PER_LANE];
            if (col_base + ELEMS_PER_LANE <= in_features) {
                float hv[ELEMS_PER_LANE];
                bool loaded_h_vec = false;
                if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                    if (x_vec_bf16) {
                        loaded_h_vec = true;
                        if constexpr (SUBSPACE_DIM == 128) {
                            const uint2 vh = *reinterpret_cast<const uint2*>(row_res_out + col_base);
                            const float2 h01 = v2_bf16x2_to_f32x2(vh.x);
                            const float2 h23 = v2_bf16x2_to_f32x2(vh.y);
                            hv[0] = h01.x;
                            hv[1] = h01.y;
                            hv[2] = h23.x;
                            hv[3] = h23.y;
                        } else {
                            const uint32_t vh = *reinterpret_cast<const uint32_t*>(row_res_out + col_base);
                            const float2 h01 = v2_bf16x2_to_f32x2(vh);
                            hv[0] = h01.x;
                            hv[1] = h01.y;
                        }
                    }
                }
                if (!loaded_h_vec) {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        hv[e] = v2_to_f32(row_res_out[col_base + e]);
                    }
                }

                float wv[ELEMS_PER_LANE];
                if (w_vec_bf16) {
                    if constexpr (SUBSPACE_DIM == 128) {
                        const uint2 vw = *reinterpret_cast<const uint2*>(w_bf16 + col_base);
                        const float2 w01 = v2_bf16x2_to_f32x2(vw.x);
                        const float2 w23 = v2_bf16x2_to_f32x2(vw.y);
                        wv[0] = w01.x + weight_offset;
                        wv[1] = w01.y + weight_offset;
                        wv[2] = w23.x + weight_offset;
                        wv[3] = w23.y + weight_offset;
                    } else {
                        const uint32_t vw = *reinterpret_cast<const uint32_t*>(w_bf16 + col_base);
                        const float2 w01 = v2_bf16x2_to_f32x2(vw);
                        wv[0] = w01.x + weight_offset;
                        wv[1] = w01.y + weight_offset;
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        wv[e] = v2_load_typed(norm_weight, col_base + e, w_dtype_code) + weight_offset;
                    }
                }

                float normed[ELEMS_PER_LANE];
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    normed[e] = hv[e] * inv_rms * wv[e];
                }

                if (row_norm_out != nullptr) {
                    bool stored_vec = false;
                    if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                        if (norm_out_vec_bf16) {
                            stored_vec = true;
                            if constexpr (SUBSPACE_DIM == 128) {
                                *reinterpret_cast<uint2*>(row_norm_out + col_base) = make_uint2(
                                    v2_f32x2_to_bf16x2(normed[0], normed[1]),
                                    v2_f32x2_to_bf16x2(normed[2], normed[3]));
                            } else {
                                *reinterpret_cast<uint32_t*>(row_norm_out + col_base) =
                                    v2_f32x2_to_bf16x2(normed[0], normed[1]);
                            }
                        }
                    }
                    if (!stored_vec) {
                        #pragma unroll
                        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                            row_norm_out[col_base + e] = v2_from_f32<InT>(normed[e]);
                        }
                    }
                }

                bool loaded_signs_vec = false;
                if constexpr (std::is_same<SignT, int8_t>::value) {
                    if (sign_vec_i8) {
                        loaded_signs_vec = true;
                        if constexpr (SUBSPACE_DIM == 128) {
                            const char4 sv = *reinterpret_cast<const char4*>(signs_in + col_base);
                            vals[0] = normed[0] * static_cast<float>(sv.x);
                            vals[1] = normed[1] * static_cast<float>(sv.y);
                            vals[2] = normed[2] * static_cast<float>(sv.z);
                            vals[3] = normed[3] * static_cast<float>(sv.w);
                        } else {
                            const char2 sv = *reinterpret_cast<const char2*>(signs_in + col_base);
                            vals[0] = normed[0] * static_cast<float>(sv.x);
                            vals[1] = normed[1] * static_cast<float>(sv.y);
                        }
                    }
                }
                if (!loaded_signs_vec) {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        vals[e] = normed[e] * v2_to_f32(signs_in[col_base + e]);
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    const int c = col_base + e;
                    if (c < in_features) {
                        const float hv = v2_to_f32(row_res_out[c]);
                        const float wv = v2_load_typed(norm_weight, c, w_dtype_code) + weight_offset;
                        const float normed = hv * inv_rms * wv;
                        if (row_norm_out != nullptr) {
                            row_norm_out[c] = v2_from_f32<InT>(normed);
                        }
                        vals[e] = normed * v2_to_f32(signs_in[c]);
                    } else {
                        vals[e] = 0.0f;
                    }
                }
            }

            if constexpr (SUBSPACE_DIM == 64) {
                v2_fwht_64(vals[0], vals[1], lane);
                v2_warp_store_i8_64(
                    vals[0], vals[1], lane,
                    x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                    (row_bias_out != nullptr) ? (row_bias_out + g) : nullptr);
            } else {
                v2_fwht_128(vals[0], vals[1], vals[2], vals[3], lane);
                v2_warp_store_i8_128(
                    vals[0], vals[1], vals[2], vals[3], lane,
                    x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                    (row_bias_out != nullptr) ? (row_bias_out + (g << 1)) : nullptr);
            }
        }
    }
    v2_pdl_trigger_launch_completion();
}

template <typename InT, typename SignT>
static void dispatch_res_rmsnorm_fwht_i8_dim(
    const InT* x_ptr,
    const void* res_ptr,
    const void* w_ptr,
    const SignT* s_ptr,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    InT* res_out_ptr,
    InT* normed_out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset,
    int64_t subspace_dim,
    cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    const dim3 grid(static_cast<unsigned int>(batch_m), 1u, 1u);
    if (subspace_dim == 128) {
        if (n_groups <= 32) {
            const int threads = n_groups * 32;
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 128, 1><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        } else if (n_groups <= 64) {
            const int n_warps = (n_groups + 1) / 2;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 128, 2><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        } else {
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 128, 0><<<grid, 1024, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        }
    } else {
        if (n_groups <= 32) {
            const int threads = n_groups * 32;
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 64, 1><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        } else if (n_groups <= 64) {
            const int n_warps = (n_groups + 1) / 2;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 64, 2><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        } else if (n_groups <= 128) {
            const int n_warps = (n_groups + 3) / 4;
            const int threads = n_warps * 32;
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 64, 4><<<grid, threads, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        } else {
            residual_rmsnorm_fwht_i8_kernel<InT, SignT, 64, 0><<<grid, 1024, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
                in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
                x_bias_ptr);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT>
static void dispatch_res_rmsnorm_fwht_i8_sign(
    const InT* x_ptr,
    const void* res_ptr,
    const void* w_ptr,
    const torch::Tensor& s_c,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    InT* res_out_ptr,
    InT* normed_out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int res_dtype_code,
    int w_dtype_code,
    float eps,
    float weight_offset,
    int64_t subspace_dim,
    cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    if (s_c.scalar_type() == torch::kChar) {
        dispatch_res_rmsnorm_fwht_i8_dim<InT, int8_t>(
            x_ptr, res_ptr, w_ptr, s_c.data_ptr<int8_t>(), x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            batch_m, in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
            subspace_dim, stream, x_bias_ptr);
    } else {
        dispatch_res_rmsnorm_fwht_i8_dim<InT, float>(
            x_ptr, res_ptr, w_ptr, s_c.data_ptr<float>(), x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            batch_m, in_features, padded_in, n_groups, res_dtype_code, w_dtype_code, eps, weight_offset,
            subspace_dim, stream, x_bias_ptr);
    }
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_residual_rmsnorm_fwht_i8_run(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt,
    torch::Tensor* x_bias_out_t) {
    TORCH_CHECK(x.is_cuda() && norm_weight.is_cuda() && signs_in.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    const int64_t in_features = x.size(-1);
    const int n_groups = static_cast<int>(padded_in / subspace_dim);

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto w_c = norm_weight.contiguous();
    auto s_c = signs_in.contiguous();

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.defined() && residual.numel() > 0) {
        res_c = residual.contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = v2_scalar_type_to_code(res_c.scalar_type());
    }

    torch::Tensor normed_out_t;
    bool has_normed_out = false;
    if (normed_out_opt.has_value() && normed_out_opt.value().defined() && normed_out_opt.value().numel() > 0) {
        normed_out_t = normed_out_opt.value();
        TORCH_CHECK(normed_out_t.is_cuda() && normed_out_t.is_contiguous() &&
                    normed_out_t.scalar_type() == x_c.scalar_type() &&
                    normed_out_t.numel() == x_c.numel(),
                    "normed_out must be a contiguous CUDA tensor matching x dtype and numel");
        has_normed_out = true;
    }

    std::vector<int64_t> out_sizes(x_c.sizes().begin(), x_c.sizes().end());
    out_sizes.back() = padded_in;
    std::vector<int64_t> sc_sizes(x_c.sizes().begin(), x_c.sizes().end());
    sc_sizes.back() = n_groups;

    auto x_i8 = torch::empty(out_sizes, x_c.options().dtype(torch::kChar));
    auto x_sc = torch::empty(sc_sizes, x_c.options().dtype(torch::kFloat32));
    auto updated_res = torch::empty_like(x_c);

    int32_t* x_bias_ptr = nullptr;
    if (x_bias_out_t != nullptr) {
        std::vector<int64_t> bias_sizes(x_c.sizes().begin(), x_c.sizes().end());
        bias_sizes.back() = padded_in / 64;
        *x_bias_out_t = torch::empty(bias_sizes, x_c.options().dtype(torch::kInt32));
        x_bias_ptr = x_bias_out_t->data_ptr<int32_t>();
    }

    const int64_t batch_m = x_c.numel() / in_features;
    if (batch_m == 0) {
        return std::make_tuple(x_i8, x_sc, updated_res);
    }

    const int w_dtype_code = v2_scalar_type_to_code(w_c.scalar_type());
    const float eps_f = static_cast<float>(eps);
    const float offset_f = static_cast<float>(weight_offset);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        float* normed_ptr = has_normed_out ? normed_out_t.data_ptr<float>() : nullptr;
        dispatch_res_rmsnorm_fwht_i8_sign<float>(
            x_c.data_ptr<float>(), res_ptr, w_c.data_ptr(), s_c,
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), updated_res.data_ptr<float>(), normed_ptr,
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, res_dtype_code, w_dtype_code, eps_f, offset_f, subspace_dim, stream, x_bias_ptr);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        __half* normed_ptr = has_normed_out
            ? reinterpret_cast<__half*>(normed_out_t.data_ptr<at::Half>())
            : nullptr;
        dispatch_res_rmsnorm_fwht_i8_sign<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()), res_ptr, w_c.data_ptr(), s_c,
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            reinterpret_cast<__half*>(updated_res.data_ptr<at::Half>()), normed_ptr,
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, res_dtype_code, w_dtype_code, eps_f, offset_f, subspace_dim, stream, x_bias_ptr);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        __nv_bfloat16* normed_ptr = has_normed_out
            ? reinterpret_cast<__nv_bfloat16*>(normed_out_t.data_ptr<at::BFloat16>())
            : nullptr;
        dispatch_res_rmsnorm_fwht_i8_sign<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()), res_ptr, w_c.data_ptr(), s_c,
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(updated_res.data_ptr<at::BFloat16>()), normed_ptr,
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, res_dtype_code, w_dtype_code, eps_f, offset_f, subspace_dim, stream, x_bias_ptr);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return std::make_tuple(x_i8, x_sc, updated_res);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_residual_rmsnorm_fwht_i8(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt = c10::nullopt) {
    return mate_cuda_residual_rmsnorm_fwht_i8_run(
        std::move(x), std::move(residual), std::move(norm_weight), std::move(signs_in),
        eps, padded_in, subspace_dim, weight_offset, std::move(normed_out_opt), nullptr);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_residual_rmsnorm_fwht_i8_xbias(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt = c10::nullopt) {
    torch::Tensor x_bias;
    auto res = mate_cuda_residual_rmsnorm_fwht_i8_run(
        std::move(x), std::move(residual), std::move(norm_weight), std::move(signs_in),
        eps, padded_in, subspace_dim, weight_offset, std::move(normed_out_opt), &x_bias);
    return std::make_tuple(std::get<0>(res), std::get<1>(res), x_bias, std::get<2>(res));
}

template <typename InT, int SUBSPACE_DIM>
__global__ void gemma_postnorm_res_rmsnorm_fwht_i8_kernel(
    const InT* __restrict__ sub_out,
    const InT* __restrict__ residual_in,
    const void* __restrict__ post_w,
    const void* __restrict__ pre_w,
    const void* __restrict__ layer_scalar,
    const int8_t* __restrict__ signs_in,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    InT* __restrict__ updated_res_out,
    int in_features,
    int padded_in,
    int n_groups,
    int post_w_dt,
    int pre_w_dt,
    int scalar_dt,
    float post_eps,
    float post_off,
    float pre_eps,
    float pre_off) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int64_t row_in_off = m * static_cast<int64_t>(in_features);
    const int64_t row_out_off = m * static_cast<int64_t>(padded_in);
    const int64_t row_sc_off = m * static_cast<int64_t>(n_groups);
    const InT* row_sub = sub_out + row_in_off;
    const InT* row_res = residual_in + row_in_off;
    InT* row_res_out = updated_res_out + row_in_off;

    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    // Pass 1: RMS of sub_out for post_norm
    float local_sq = 0.0f;
    for (int c = tid; c < in_features; c += static_cast<int>(blockDim.x)) {
        const float sv = v2_to_f32(row_sub[c]);
        local_sq = fmaf(sv, sv, local_sq);
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
    }
    if (lane == 0) sh_warp_sq[warp_id] = local_sq;
    __syncthreads();
    if (warp_id == 0) {
        float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
        }
        if (lane == 0) {
            sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + post_eps);
        }
    }
    __syncthreads();
    const float post_inv = sh_inv_rms;
    const float lscale = (layer_scalar != nullptr) ? v2_load_typed(layer_scalar, 0, scalar_dt) : 1.0f;

    // Pass 2: res_out = (residual + post_norm(sub_out)) * lscale, and RMS for next pre_norm
    float res_sq = 0.0f;
    for (int c = tid; c < in_features; c += static_cast<int>(blockDim.x)) {
        const float sv = v2_to_f32(row_sub[c]);
        const float pw = v2_load_typed(post_w, c, post_w_dt) + post_off;
        const float hv = (v2_to_f32(row_res[c]) + sv * post_inv * pw) * lscale;
        row_res_out[c] = v2_from_f32<InT>(hv);
        res_sq = fmaf(hv, hv, res_sq);
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        res_sq += __shfl_xor_sync(0xFFFFFFFFu, res_sq, delta);
    }
    if (lane == 0) sh_warp_sq[warp_id] = res_sq;
    __syncthreads();
    if (warp_id == 0) {
        float w_sum = (lane < n_warps) ? sh_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, delta);
        }
        if (lane == 0) {
            sh_inv_rms = rsqrtf(w_sum / static_cast<float>(in_features) + pre_eps);
        }
    }
    __syncthreads();
    const float pre_inv = sh_inv_rms;

    // Pass 3: pre_norm * signs_in -> FWHT -> INT8 quant
    constexpr int ELEMS_PER_LANE = SUBSPACE_DIM / 32;
    for (int g = warp_id; g < n_groups; g += n_warps) {
        const int group_col = g * SUBSPACE_DIM;
        const int col_base = group_col + lane * ELEMS_PER_LANE;
        float vals[ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            const int c = col_base + e;
            if (c < in_features) {
                const float hv = v2_to_f32(row_res_out[c]);
                const float wv = v2_load_typed(pre_w, c, pre_w_dt) + pre_off;
                vals[e] = hv * pre_inv * wv * static_cast<float>(signs_in[c]);
            } else {
                vals[e] = 0.0f;
            }
        }
        if constexpr (SUBSPACE_DIM == 64) {
            v2_fwht_64(vals[0], vals[1], lane);
            v2_warp_store_i8_64(vals[0], vals[1], lane, x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g);
        } else {
            v2_fwht_128(vals[0], vals[1], vals[2], vals[3], lane);
            v2_warp_store_i8_128(vals[0], vals[1], vals[2], vals[3], lane, x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g);
        }
    }
    v2_pdl_trigger_launch_completion();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_gemma_postnorm_res_rmsnorm_fwht_i8(
    torch::Tensor sub_out,
    torch::Tensor residual,
    torch::Tensor post_w,
    double post_eps,
    double post_off,
    c10::optional<torch::Tensor> layer_scalar_opt,
    torch::Tensor pre_w,
    double pre_eps,
    double pre_off,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    TORCH_CHECK(sub_out.is_cuda() && residual.is_cuda() && post_w.is_cuda() && pre_w.is_cuda() && signs_in.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(sub_out.scalar_type() == residual.scalar_type(), "sub_out and residual dtype mismatch");
    TORCH_CHECK(signs_in.scalar_type() == torch::kInt8, "signs_in must be int8");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    const int64_t in_features = sub_out.size(-1);
    const int n_groups = static_cast<int>(padded_in / subspace_dim);

    c10::cuda::CUDAGuard device_guard(sub_out.device());
    auto sub_c = sub_out.contiguous();
    auto res_c = residual.contiguous();
    auto pw_c = post_w.contiguous();
    auto nw_c = pre_w.contiguous();
    auto s_c = signs_in.contiguous();

    torch::Tensor sc_c;
    const void* sc_ptr = nullptr;
    int sc_dt = 0;
    if (layer_scalar_opt.has_value() && layer_scalar_opt.value().defined() && layer_scalar_opt.value().numel() > 0) {
        sc_c = layer_scalar_opt.value().contiguous();
        sc_ptr = sc_c.data_ptr();
        sc_dt = v2_scalar_type_to_code(sc_c.scalar_type());
    }

    std::vector<int64_t> out_sizes(sub_c.sizes().begin(), sub_c.sizes().end());
    out_sizes.back() = padded_in;
    std::vector<int64_t> sc_sizes(sub_c.sizes().begin(), sub_c.sizes().end());
    sc_sizes.back() = n_groups;

    auto x_i8 = torch::empty(out_sizes, sub_c.options().dtype(torch::kChar));
    auto x_sc = torch::empty(sc_sizes, sub_c.options().dtype(torch::kFloat32));
    auto updated_res = torch::empty_like(sub_c);

    const int64_t batch_m = sub_c.numel() / in_features;
    if (batch_m == 0) {
        return std::make_tuple(x_i8, x_sc, updated_res);
    }

    const int pw_dt = v2_scalar_type_to_code(pw_c.scalar_type());
    const int nw_dt = v2_scalar_type_to_code(nw_c.scalar_type());
    const int threads = (n_groups * 32 > 1024) ? 1024 : (n_groups * 32);
    const dim3 grid(static_cast<unsigned int>(batch_m), 1u, 1u);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (sub_c.scalar_type() == torch::kBFloat16) {
        if (subspace_dim == 128) {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<__nv_bfloat16, 128><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>()),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(updated_res.data_ptr<at::BFloat16>()),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        } else {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<__nv_bfloat16, 64><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>()),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(updated_res.data_ptr<at::BFloat16>()),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        }
    } else if (sub_c.scalar_type() == torch::kFloat16) {
        if (subspace_dim == 128) {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<__half, 128><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __half*>(sub_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(res_c.data_ptr<at::Half>()),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
                reinterpret_cast<__half*>(updated_res.data_ptr<at::Half>()),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        } else {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<__half, 64><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __half*>(sub_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(res_c.data_ptr<at::Half>()),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
                reinterpret_cast<__half*>(updated_res.data_ptr<at::Half>()),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        }
    } else if (sub_c.scalar_type() == torch::kFloat32) {
        if (subspace_dim == 128) {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<float, 128><<<grid, threads, 0, stream>>>(
                sub_c.data_ptr<float>(), res_c.data_ptr<float>(),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), updated_res.data_ptr<float>(),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        } else {
            gemma_postnorm_res_rmsnorm_fwht_i8_kernel<float, 64><<<grid, threads, 0, stream>>>(
                sub_c.data_ptr<float>(), res_c.data_ptr<float>(),
                pw_c.data_ptr(), nw_c.data_ptr(), sc_ptr, s_c.data_ptr<int8_t>(),
                x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), updated_res.data_ptr<float>(),
                static_cast<int>(in_features), static_cast<int>(padded_in), n_groups,
                pw_dt, nw_dt, sc_dt, static_cast<float>(post_eps), static_cast<float>(post_off),
                static_cast<float>(pre_eps), static_cast<float>(pre_off));
        }
    } else {
        TORCH_CHECK(false, "sub_out must be float32, float16, or bfloat16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(x_i8, x_sc, updated_res);
}

__device__ __forceinline__ float gelu_tanh_mul_f32(float g, float u) {
    const float x = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return (0.5f * g * (1.0f + tanhf(x))) * u;
}

template <bool USE_GELU>
__device__ __forceinline__ float glu_act_mul_f32(float g, float u) {
    if constexpr (USE_GELU) {
        return gelu_tanh_mul_f32(g, u);
    } else {
        return silu_mul_f32(g, u);
    }
}

template <typename InT, typename SignT, int SUBSPACE_DIM, bool USE_GELU = false>
__global__ void swiglu_packed_fwht_i8_kernel(
    const InT* __restrict__ gate_ptr,
    const SignT* __restrict__ signs_in,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    int64_t total_groups,
    int inter_dim,
    int padded_in,
    int n_groups,
    int32_t* __restrict__ x_bias_out = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp_global = static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp_global < total_groups) {
        const int64_t m = grp_global / n_groups;
        const int g = static_cast<int>(grp_global - m * n_groups);
        const int group_col = g * SUBSPACE_DIM;
        const int64_t out_off = m * static_cast<int64_t>(padded_in) + group_col;
        const InT* row_gate = gate_ptr + m * static_cast<int64_t>(inter_dim * 2);
        const InT* row_up = row_gate + inter_dim;

        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = group_col + lane * 2;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (c0 + 2 <= inter_dim) {
                float g0, g1, u0, u1;
                if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 3u) == 0u)) {
                        const uint32_t gv = *reinterpret_cast<const uint32_t*>(row_gate + c0);
                        const uint32_t uv = *reinterpret_cast<const uint32_t*>(row_up + c0);
                        const float2 gf = v2_bf16x2_to_f32x2(gv);
                        const float2 uf = v2_bf16x2_to_f32x2(uv);
                        g0 = gf.x; g1 = gf.y;
                        u0 = uf.x; u1 = uf.y;
                    } else {
                        g0 = v2_to_f32(row_gate[c0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        u0 = v2_to_f32(row_up[c0]); u1 = v2_to_f32(row_up[c0 + 1]);
                    }
                } else if constexpr (std::is_same<InT, __half>::value) {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 3u) == 0u)) {
                        const uint32_t gv = *reinterpret_cast<const uint32_t*>(row_gate + c0);
                        const uint32_t uv = *reinterpret_cast<const uint32_t*>(row_up + c0);
                        const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gv));
                        const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&uv));
                        g0 = gf.x; g1 = gf.y;
                        u0 = uf.x; u1 = uf.y;
                    } else {
                        g0 = v2_to_f32(row_gate[c0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        u0 = v2_to_f32(row_up[c0]); u1 = v2_to_f32(row_up[c0 + 1]);
                    }
                } else {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 7u) == 0u)) {
                        const float2 gf = *reinterpret_cast<const float2*>(row_gate + c0);
                        const float2 uf = *reinterpret_cast<const float2*>(row_up + c0);
                        g0 = gf.x; g1 = gf.y;
                        u0 = uf.x; u1 = uf.y;
                    } else {
                        g0 = v2_to_f32(row_gate[c0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        u0 = v2_to_f32(row_up[c0]); u1 = v2_to_f32(row_up[c0 + 1]);
                    }
                }

                float s0, s1;
                if constexpr (std::is_same<SignT, int8_t>::value) {
                    if ((reinterpret_cast<uintptr_t>(signs_in) & 1u) == 0u) {
                        const uint16_t sv = *reinterpret_cast<const uint16_t*>(signs_in + c0);
                        s0 = static_cast<float>(static_cast<int8_t>(sv & 0xFFu));
                        s1 = static_cast<float>(static_cast<int8_t>((sv >> 8) & 0xFFu));
                    } else {
                        s0 = v2_to_f32(signs_in[c0]);
                        s1 = v2_to_f32(signs_in[c0 + 1]);
                    }
                } else {
                    if ((reinterpret_cast<uintptr_t>(signs_in) & 7u) == 0u) {
                        const float2 sf = *reinterpret_cast<const float2*>(signs_in + c0);
                        s0 = sf.x; s1 = sf.y;
                    } else {
                        s0 = v2_to_f32(signs_in[c0]);
                        s1 = v2_to_f32(signs_in[c0 + 1]);
                    }
                }
                v0 = glu_act_mul_f32<USE_GELU>(g0, u0) * s0;
                v1 = glu_act_mul_f32<USE_GELU>(g1, u1) * s1;
            } else {
                v0 = (c0 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0]), v2_to_f32(row_up[c0])) * v2_to_f32(signs_in[c0])) : 0.0f;
                v1 = (c0 + 1 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0 + 1]), v2_to_f32(row_up[c0 + 1])) * v2_to_f32(signs_in[c0 + 1])) : 0.0f;
            }
            v2_fwht_64(v0, v1, lane);
            v2_warp_store_i8_64(
                v0, v1, lane, x_i8_out + out_off, x_sc_out + grp_global,
                (x_bias_out != nullptr) ? (x_bias_out + grp_global) : nullptr);
        } else {
            const int c0 = group_col + lane * 4;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (c0 + 4 <= inter_dim) {
                float g0, g1, g2, g3;
                float u0, u1, u2, u3;
                if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 7u) == 0u)) {
                        const uint2 gv = *reinterpret_cast<const uint2*>(row_gate + c0);
                        const uint2 uv = *reinterpret_cast<const uint2*>(row_up + c0);
                        const float2 gf0 = v2_bf16x2_to_f32x2(gv.x);
                        const float2 gf1 = v2_bf16x2_to_f32x2(gv.y);
                        const float2 uf0 = v2_bf16x2_to_f32x2(uv.x);
                        const float2 uf1 = v2_bf16x2_to_f32x2(uv.y);
                        g0 = gf0.x; g1 = gf0.y; g2 = gf1.x; g3 = gf1.y;
                        u0 = uf0.x; u1 = uf0.y; u2 = uf1.x; u3 = uf1.y;
                    } else {
                        g0 = v2_to_f32(row_gate[c0 + 0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        g2 = v2_to_f32(row_gate[c0 + 2]); g3 = v2_to_f32(row_gate[c0 + 3]);
                        u0 = v2_to_f32(row_up[c0 + 0]); u1 = v2_to_f32(row_up[c0 + 1]);
                        u2 = v2_to_f32(row_up[c0 + 2]); u3 = v2_to_f32(row_up[c0 + 3]);
                    }
                } else if constexpr (std::is_same<InT, __half>::value) {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 7u) == 0u)) {
                        const uint2 gv = *reinterpret_cast<const uint2*>(row_gate + c0);
                        const uint2 uv = *reinterpret_cast<const uint2*>(row_up + c0);
                        const float2 gf0 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
                        const float2 gf1 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
                        const float2 uf0 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
                        const float2 uf1 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));
                        g0 = gf0.x; g1 = gf0.y; g2 = gf1.x; g3 = gf1.y;
                        u0 = uf0.x; u1 = uf0.y; u2 = uf1.x; u3 = uf1.y;
                    } else {
                        g0 = v2_to_f32(row_gate[c0 + 0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        g2 = v2_to_f32(row_gate[c0 + 2]); g3 = v2_to_f32(row_gate[c0 + 3]);
                        u0 = v2_to_f32(row_up[c0 + 0]); u1 = v2_to_f32(row_up[c0 + 1]);
                        u2 = v2_to_f32(row_up[c0 + 2]); u3 = v2_to_f32(row_up[c0 + 3]);
                    }
                } else {
                    if ((((reinterpret_cast<uintptr_t>(row_gate) | reinterpret_cast<uintptr_t>(row_up)) & 15u) == 0u)) {
                        const float4 gf = *reinterpret_cast<const float4*>(row_gate + c0);
                        const float4 uf = *reinterpret_cast<const float4*>(row_up + c0);
                        g0 = gf.x; g1 = gf.y; g2 = gf.z; g3 = gf.w;
                        u0 = uf.x; u1 = uf.y; u2 = uf.z; u3 = uf.w;
                    } else {
                        g0 = v2_to_f32(row_gate[c0 + 0]); g1 = v2_to_f32(row_gate[c0 + 1]);
                        g2 = v2_to_f32(row_gate[c0 + 2]); g3 = v2_to_f32(row_gate[c0 + 3]);
                        u0 = v2_to_f32(row_up[c0 + 0]); u1 = v2_to_f32(row_up[c0 + 1]);
                        u2 = v2_to_f32(row_up[c0 + 2]); u3 = v2_to_f32(row_up[c0 + 3]);
                    }
                }

                float s0, s1, s2, s3;
                if constexpr (std::is_same<SignT, int8_t>::value) {
                    if ((reinterpret_cast<uintptr_t>(signs_in) & 3u) == 0u) {
                        const uint32_t sv = *reinterpret_cast<const uint32_t*>(signs_in + c0);
                        s0 = static_cast<float>(static_cast<int8_t>(sv & 0xFFu));
                        s1 = static_cast<float>(static_cast<int8_t>((sv >> 8) & 0xFFu));
                        s2 = static_cast<float>(static_cast<int8_t>((sv >> 16) & 0xFFu));
                        s3 = static_cast<float>(static_cast<int8_t>((sv >> 24) & 0xFFu));
                    } else {
                        s0 = v2_to_f32(signs_in[c0 + 0]); s1 = v2_to_f32(signs_in[c0 + 1]);
                        s2 = v2_to_f32(signs_in[c0 + 2]); s3 = v2_to_f32(signs_in[c0 + 3]);
                    }
                } else {
                    if ((reinterpret_cast<uintptr_t>(signs_in) & 15u) == 0u) {
                        const float4 sf = *reinterpret_cast<const float4*>(signs_in + c0);
                        s0 = sf.x; s1 = sf.y; s2 = sf.z; s3 = sf.w;
                    } else {
                        s0 = v2_to_f32(signs_in[c0 + 0]); s1 = v2_to_f32(signs_in[c0 + 1]);
                        s2 = v2_to_f32(signs_in[c0 + 2]); s3 = v2_to_f32(signs_in[c0 + 3]);
                    }
                }
                v0 = glu_act_mul_f32<USE_GELU>(g0, u0) * s0;
                v1 = glu_act_mul_f32<USE_GELU>(g1, u1) * s1;
                v2 = glu_act_mul_f32<USE_GELU>(g2, u2) * s2;
                v3 = glu_act_mul_f32<USE_GELU>(g3, u3) * s3;
            } else {
                v0 = (c0 + 0 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0 + 0]), v2_to_f32(row_up[c0 + 0])) * v2_to_f32(signs_in[c0 + 0])) : 0.0f;
                v1 = (c0 + 1 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0 + 1]), v2_to_f32(row_up[c0 + 1])) * v2_to_f32(signs_in[c0 + 1])) : 0.0f;
                v2 = (c0 + 2 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0 + 2]), v2_to_f32(row_up[c0 + 2])) * v2_to_f32(signs_in[c0 + 2])) : 0.0f;
                v3 = (c0 + 3 < inter_dim) ? (glu_act_mul_f32<USE_GELU>(v2_to_f32(row_gate[c0 + 3]), v2_to_f32(row_up[c0 + 3])) * v2_to_f32(signs_in[c0 + 3])) : 0.0f;
            }
            v2_fwht_128(v0, v1, v2, v3, lane);
            v2_warp_store_i8_128(
                v0, v1, v2, v3, lane, x_i8_out + out_off, x_sc_out + grp_global,
                (x_bias_out != nullptr) ? (x_bias_out + (grp_global << 1)) : nullptr);
        }
    }
    v2_pdl_trigger_launch_completion();
}

template <typename InT, typename SignT, bool USE_GELU = false>
static void dispatch_swiglu_packed_fwht_i8_dim(
    const InT* gate_ptr, const SignT* s_ptr, int8_t* x_i8_ptr, float* x_sc_ptr,
    int64_t total_groups, int inter_dim, int padded_in, int n_groups, int64_t subspace_dim, cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    const int threads = (total_groups <= 256) ? 32 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid = static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);
    if (grid <= 0) {
        return;
    }
    if (subspace_dim == 128) {
        swiglu_packed_fwht_i8_kernel<InT, SignT, 128, USE_GELU><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, x_i8_ptr, x_sc_ptr, total_groups, inter_dim, padded_in, n_groups, x_bias_ptr);
    } else {
        swiglu_packed_fwht_i8_kernel<InT, SignT, 64, USE_GELU><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, x_i8_ptr, x_sc_ptr, total_groups, inter_dim, padded_in, n_groups, x_bias_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, bool USE_GELU = false>
static void dispatch_swiglu_packed_fwht_i8_sign(
    const InT* gate_ptr, const torch::Tensor& s_c, int8_t* x_i8_ptr, float* x_sc_ptr,
    int64_t total_groups, int inter_dim, int padded_in, int n_groups, int64_t subspace_dim, cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    if (s_c.scalar_type() == torch::kChar) {
        dispatch_swiglu_packed_fwht_i8_dim<InT, int8_t, USE_GELU>(
            gate_ptr, s_c.data_ptr<int8_t>(), x_i8_ptr, x_sc_ptr, total_groups, inter_dim, padded_in, n_groups,
            subspace_dim, stream, x_bias_ptr);
    } else {
        dispatch_swiglu_packed_fwht_i8_dim<InT, float, USE_GELU>(
            gate_ptr, s_c.data_ptr<float>(), x_i8_ptr, x_sc_ptr, total_groups, inter_dim, padded_in, n_groups,
            subspace_dim, stream, x_bias_ptr);
    }
}

template <bool USE_GELU>
static std::tuple<torch::Tensor, torch::Tensor> mate_cuda_glu_packed_fwht_i8_run(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim,
    torch::Tensor* x_bias_out_t) {
    TORCH_CHECK(gate_up.is_cuda() && signs_in.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    const int64_t inter_dim = gate_up.size(-1) / 2;
    const int n_groups = static_cast<int>(padded_in / subspace_dim);

    c10::cuda::CUDAGuard device_guard(gate_up.device());
    auto gate_c = gate_up.contiguous();
    auto s_c = signs_in.contiguous();

    std::vector<int64_t> out_sizes(gate_c.sizes().begin(), gate_c.sizes().end());
    out_sizes.back() = padded_in;
    std::vector<int64_t> sc_sizes(gate_c.sizes().begin(), gate_c.sizes().end());
    sc_sizes.back() = n_groups;
    auto x_i8 = torch::empty(out_sizes, gate_c.options().dtype(torch::kChar));
    auto x_sc = torch::empty(sc_sizes, gate_c.options().dtype(torch::kFloat32));

    int32_t* x_bias_ptr = nullptr;
    if (x_bias_out_t != nullptr) {
        std::vector<int64_t> bias_sizes(gate_c.sizes().begin(), gate_c.sizes().end());
        bias_sizes.back() = padded_in / 64;
        *x_bias_out_t = torch::empty(bias_sizes, gate_c.options().dtype(torch::kInt32));
        x_bias_ptr = x_bias_out_t->data_ptr<int32_t>();
    }

    const int64_t batch_m = gate_c.numel() / gate_c.size(-1);
    if (batch_m == 0) return std::make_tuple(x_i8, x_sc);

    const int64_t total_groups = batch_m * n_groups;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (gate_c.scalar_type() == torch::kFloat32) {
        dispatch_swiglu_packed_fwht_i8_sign<float, USE_GELU>(
            gate_c.data_ptr<float>(), s_c, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            subspace_dim, stream, x_bias_ptr);
    } else if (gate_c.scalar_type() == torch::kFloat16) {
        dispatch_swiglu_packed_fwht_i8_sign<__half, USE_GELU>(
            reinterpret_cast<const __half*>(gate_c.data_ptr<at::Half>()), s_c,
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            subspace_dim, stream, x_bias_ptr);
    } else if (gate_c.scalar_type() == torch::kBFloat16) {
        dispatch_swiglu_packed_fwht_i8_sign<__nv_bfloat16, USE_GELU>(
            reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr<at::BFloat16>()), s_c,
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            total_groups, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            subspace_dim, stream, x_bias_ptr);
    } else {
        TORCH_CHECK(false, "gate_up must be float32, float16, or bfloat16");
    }
    return std::make_tuple(x_i8, x_sc);
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_swiglu_packed_fwht_i8(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    return mate_cuda_glu_packed_fwht_i8_run<false>(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim, nullptr);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_swiglu_packed_fwht_i8_xbias(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    torch::Tensor x_bias;
    auto res = mate_cuda_glu_packed_fwht_i8_run<false>(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim, &x_bias);
    return std::make_tuple(std::get<0>(res), std::get<1>(res), x_bias);
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_geglu_packed_fwht_i8(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    return mate_cuda_glu_packed_fwht_i8_run<true>(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim, nullptr);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_geglu_packed_fwht_i8_xbias(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    torch::Tensor x_bias;
    auto res = mate_cuda_glu_packed_fwht_i8_run<true>(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim, &x_bias);
    return std::make_tuple(std::get<0>(res), std::get<1>(res), x_bias);
}

}  // namespace mate_v2
