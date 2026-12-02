// High-bandwidth FWHT-Rotated Per-Token Group-32 INT4/INT2 KV Cache (R4KV) CUDA kernels.
// Separate compilation unit for parallel ninja builds.
//   - R4 (4-bit): 32-element group symmetric mid-tread [-7..7] (+8 offset in [1..15]), 1 fp16 scale -> 4.5 bpc
//   - R2 (2-bit): 32-element group Gaussian mid-riser {-1.5,-0.5,+0.5,+1.5} * scale, 1 fp16 scale -> 2.5 bpc
//   - Zero integer division, zero I2F XU instructions (IEEE-754 magic constant decode),
//     100% coalesced 32-bit/16-bit loads, exp2f SFU softmax, CUDA-Graph safe.

#include "mate_r4kv.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace mate_r4kv {

static constexpr int R4_ATTN_THREADS = 128;
static constexpr int R4_MAX_SPLITS_CAP = 384;
static constexpr int R4_MERGE_MAX_SPLITS = 512;
static constexpr int R4_SPLIT_DONE_SLOTS = 2048;
static constexpr float R4_LOG2E = 1.44269504088896340736f;
static constexpr float R4_VSKIP_LOG2 = -16.591f;  // -11.5 * log2(e)
// BitDecoding underflow-aware probability scaling: shifts small softmax weights +4 bits
// into normal FP16 range while online rescaling at R4_L_OVERFLOW_THRESH prevents overflow.
static constexpr float R4_PROB_SCALE = 16.0f;
static constexpr float R4_INV_PROB_SCALE = 0.0625f;
static constexpr float R4_L_OVERFLOW_THRESH = 256.0f;
static constexpr float R4_EXP_CLAMP_LOG2 = -24.0f;

// Zero-initialized device counter per (batch, kv_head, g_tile) for CUDA-Graph-safe single-launch merge.
__device__ int g_r4kv_split_done[R4_SPLIT_DONE_SLOTS];

__device__ __forceinline__ void r4_trigger_pdl() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float r4_load_typed(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

static inline int r4_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

__device__ __forceinline__ uint32_t r4_ldg_u32(const uint32_t* __restrict__ ptr) {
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

__device__ __forceinline__ uint16_t r4_ldg_u16(const uint16_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint16_t out;
    asm("ld.global.nc.u16 %0, [%1];\n" : "=h"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

// Warp-level orthonormal FWHT for D in {64, 128, 256} (self-inverse: H^T = H).
template <int MAX_DELTA>
__device__ __forceinline__ void r4_fwht_warp_4(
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

__device__ __forceinline__ void r4_fwht_warp_8(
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

template <int MAX_DELTA>
__device__ __forceinline__ void r4_fwht_warp_8_sub(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7,
    int lane, float inv_sqrt_d) {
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
    for (int delta = 1; delta <= MAX_DELTA; delta <<= 1) {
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

    v0 *= inv_sqrt_d; v1 *= inv_sqrt_d; v2 *= inv_sqrt_d; v3 *= inv_sqrt_d;
    v4 *= inv_sqrt_d; v5 *= inv_sqrt_d; v6 *= inv_sqrt_d; v7 *= inv_sqrt_d;
}

__device__ __forceinline__ void r4_warp_fwht_smem(
    float* __restrict__ vec_smem, int dim, int lane) {
    if (dim == 64) {
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        }
        r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
        if (active) {
            reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
    } else if (dim == 256) {
        float4* f4 = reinterpret_cast<float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    } else {
        // dim == 512: self-inverse orthonormal block-diagonal diag(H_256, H_256)
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            float4* f4 = reinterpret_cast<float4*>(vec_smem + half_idx * 256);
            const float4 r0 = f4[lane * 2 + 0];
            const float4 r1 = f4[lane * 2 + 1];
            float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
            float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
            r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
            f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
        }
    }
}

// FA-4 FMA-emulated exp2 on Blackwell sm_120a avoids the SFU pipe bottleneck.
// Overridable at compile time via -DMATE_USE_FMA_EXP2=0/1.
#ifndef MATE_R4_SM120A_FMA_EXP2
#if defined(MATE_USE_FMA_EXP2)
#define MATE_R4_SM120A_FMA_EXP2 MATE_USE_FMA_EXP2
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(MATE_ARCH_SM120A))
#define MATE_R4_SM120A_FMA_EXP2 1
#else
#define MATE_R4_SM120A_FMA_EXP2 0
#endif
#endif

__device__ __forceinline__ float r4_fast_exp2f(float x) {
    const float xc = fminf(fmaxf(x, -126.0f), 127.0f);
#if MATE_R4_SM120A_FMA_EXP2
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
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(xc));
    return res;
#else
    const float nf = floorf(xc);
    const float f = xc - nf;
    const int n = static_cast<int>(nf);
    const float p = fmaf(fmaf(fmaf(0.07896726f, f, 0.22469316f), f, 0.69632477f), f, 0.99990029f);
    const float pow2n = __uint_as_float(static_cast<uint32_t>(n + 127) << 23);
    return pow2n * p;
#endif
}

__device__ __forceinline__ float r4_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    return 1.0f / (1.0f + r4_fast_exp2f(-x * R4_LOG2E));
}

__device__ __forceinline__ __half2 r4_u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ __nv_bfloat162 r4_u32_to_bf162(uint32_t u) {
    return *reinterpret_cast<const __nv_bfloat162*>(&u);
}

__device__ __forceinline__ void r4_load4_typed(
    const void* __restrict__ ptr,
    int64_t base_idx,
    int dtype_code,
    float& v0, float& v1, float& v2, float& v3) {
    if (dtype_code == 0) {
        const float* p = reinterpret_cast<const float*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const float4 r = *reinterpret_cast<const float4*>(p);
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        } else {
            v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
        }
    } else if (dtype_code == 1) {
        const __half* p = reinterpret_cast<const __half*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(p);
            const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
            const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        } else {
            v0 = __half2float(p[0]); v1 = __half2float(p[1]);
            v2 = __half2float(p[2]); v3 = __half2float(p[3]);
        }
    } else {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(p);
            const float2 f0 = __bfloat1622float2(r4_u32_to_bf162(raw.x));
            const float2 f1 = __bfloat1622float2(r4_u32_to_bf162(raw.y));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        } else {
            v0 = __bfloat162float(p[0]); v1 = __bfloat162float(p[1]);
            v2 = __bfloat162float(p[2]); v3 = __bfloat162float(p[3]);
        }
    }
}

__device__ __forceinline__ void r4_load8_typed(
    const void* __restrict__ ptr,
    int64_t base_idx,
    int dtype_code,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7) {
    if (dtype_code == 0) {
        const float* p = reinterpret_cast<const float*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const float4* p4 = reinterpret_cast<const float4*>(p);
            const float4 r0 = p4[0];
            const float4 r1 = p4[1];
            v0 = r0.x; v1 = r0.y; v2 = r0.z; v3 = r0.w;
            v4 = r1.x; v5 = r1.y; v6 = r1.z; v7 = r1.w;
        } else {
            v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
            v4 = p[4]; v5 = p[5]; v6 = p[6]; v7 = p[7];
        }
    } else if (dtype_code == 1) {
        const __half* p = reinterpret_cast<const __half*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const uint4 raw = *reinterpret_cast<const uint4*>(p);
            const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
            const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
            const float2 f2 = __half22float2(r4_u32_to_h2(raw.z));
            const float2 f3 = __half22float2(r4_u32_to_h2(raw.w));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;
        } else {
            v0 = __half2float(p[0]); v1 = __half2float(p[1]);
            v2 = __half2float(p[2]); v3 = __half2float(p[3]);
            v4 = __half2float(p[4]); v5 = __half2float(p[5]);
            v6 = __half2float(p[6]); v7 = __half2float(p[7]);
        }
    } else {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(ptr) + base_idx;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const uint4 raw = *reinterpret_cast<const uint4*>(p);
            const float2 f0 = __bfloat1622float2(r4_u32_to_bf162(raw.x));
            const float2 f1 = __bfloat1622float2(r4_u32_to_bf162(raw.y));
            const float2 f2 = __bfloat1622float2(r4_u32_to_bf162(raw.z));
            const float2 f3 = __bfloat1622float2(r4_u32_to_bf162(raw.w));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;
        } else {
            v0 = __bfloat162float(p[0]); v1 = __bfloat162float(p[1]);
            v2 = __bfloat162float(p[2]); v3 = __bfloat162float(p[3]);
            v4 = __bfloat162float(p[4]); v5 = __bfloat162float(p[5]);
            v6 = __bfloat162float(p[6]); v7 = __bfloat162float(p[7]);
        }
    }
}

__device__ __forceinline__ void r4_store4_typed(
    void* __restrict__ ptr,
    int64_t base_idx,
    float v0, float v1, float v2, float v3,
    int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float4*>(reinterpret_cast<float*>(ptr) + base_idx)[0] =
            make_float4(v0, v1, v2, v3);
    } else if (dtype_code == 1) {
        const __half2 h0 = __floats2half2_rn(v0, v1);
        const __half2 h1 = __floats2half2_rn(v2, v3);
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1));
        reinterpret_cast<uint2*>(reinterpret_cast<__half*>(ptr) + base_idx)[0] = packed;
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1));
        reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(ptr) + base_idx)[0] = packed;
    }
}

__device__ __forceinline__ void r4_warp_fwht_finish_4(
    float v0, float v1, float v2, float v3,
    int dim,
    int lane,
    const int8_t* __restrict__ o_signs_head,
    const void* __restrict__ attn_gate,
    int64_t gate_head_elem_off,
    int gate_dtype,
    float* __restrict__ dst_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int o_sub64,
    int skip_o_fwht) {
    const bool fast_skip = (skip_o_fwht != 0 && attn_gate == nullptr);
    if (dim == 128) {
        if (!fast_skip) {
            r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            if (attn_gate != nullptr) {
                float g0, g1, g2, g3;
                r4_load4_typed(attn_gate, gate_head_elem_off + lane * 4, gate_dtype, g0, g1, g2, g3);
                v0 *= r4_sigmoid(g0);
                v1 *= r4_sigmoid(g1);
                v2 *= r4_sigmoid(g2);
                v3 *= r4_sigmoid(g3);
            }
            if (o_signs_head != nullptr) {
                const uint32_t s4 = reinterpret_cast<const uint32_t*>(o_signs_head)[lane];
                v0 *= static_cast<float>(static_cast<int8_t>(s4 & 0xFFu));
                v1 *= static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu));
                v2 *= static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu));
                v3 *= static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu));
                if (o_sub64 != 0) {
                    r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
                } else {
                    r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
                }
            }
        }
        if ((fast_skip || o_signs_head != nullptr) && dst_i8 != nullptr) {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            }
            if (o_sub64 == 0) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            }
            const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (o_sub64 != 0) {
                if (lane == 0) dst_sc[0] = sc;
                if (lane == 16) dst_sc[1] = sc;
            } else {
                if (lane == 0) *dst_sc = sc;
            }
            int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
            int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
            int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
            int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
            reinterpret_cast<uint32_t*>(dst_i8)[lane] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
            return;
        }
        reinterpret_cast<float4*>(dst_f32)[lane] = make_float4(v0, v1, v2, v3);
    } else {
        // dim == 64
        const bool active = (lane < 16);
        if (!fast_skip) {
            r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            if (attn_gate != nullptr && active) {
                float g0, g1, g2, g3;
                r4_load4_typed(attn_gate, gate_head_elem_off + lane * 4, gate_dtype, g0, g1, g2, g3);
                v0 *= r4_sigmoid(g0);
                v1 *= r4_sigmoid(g1);
                v2 *= r4_sigmoid(g2);
                v3 *= r4_sigmoid(g3);
            }
            if (o_signs_head != nullptr) {
                if (active) {
                    const uint32_t s4 = reinterpret_cast<const uint32_t*>(o_signs_head)[lane];
                    v0 *= static_cast<float>(static_cast<int8_t>(s4 & 0xFFu));
                    v1 *= static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu));
                    v2 *= static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu));
                    v3 *= static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu));
                }
                r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            }
        }
        if ((fast_skip || o_signs_head != nullptr) && dst_i8 != nullptr) {
            float amax = active ? fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) : 0.0f;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            }
            const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) *dst_sc = sc;
            if (active) {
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
            return;
        }
        if (active) {
            reinterpret_cast<float4*>(dst_f32)[lane] = make_float4(v0, v1, v2, v3);
        }
    }
}

__device__ __forceinline__ void r4_warp_fwht_finish_8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    int half_idx,
    int lane,
    const int8_t* __restrict__ o_signs_head,
    const void* __restrict__ attn_gate,
    int64_t gate_head_elem_off,
    int gate_dtype,
    float* __restrict__ dst_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int o_sub64,
    int skip_o_fwht) {
    const bool fast_skip = (skip_o_fwht != 0 && attn_gate == nullptr);
    if (!fast_skip) {
        r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        if (attn_gate != nullptr) {
            float g0, g1, g2, g3, g4, g5, g6, g7;
            r4_load8_typed(
                attn_gate, gate_head_elem_off + half_idx * 256 + lane * 8, gate_dtype,
                g0, g1, g2, g3, g4, g5, g6, g7);
            v0 *= r4_sigmoid(g0); v1 *= r4_sigmoid(g1);
            v2 *= r4_sigmoid(g2); v3 *= r4_sigmoid(g3);
            v4 *= r4_sigmoid(g4); v5 *= r4_sigmoid(g5);
            v6 *= r4_sigmoid(g6); v7 *= r4_sigmoid(g7);
        }
        if (o_signs_head != nullptr) {
            const int8_t* hs = o_signs_head + half_idx * 256;
            const uint2 s8 = reinterpret_cast<const uint2*>(hs)[lane];
            v0 *= static_cast<float>(static_cast<int8_t>(s8.x & 0xFFu));
            v1 *= static_cast<float>(static_cast<int8_t>((s8.x >> 8) & 0xFFu));
            v2 *= static_cast<float>(static_cast<int8_t>((s8.x >> 16) & 0xFFu));
            v3 *= static_cast<float>(static_cast<int8_t>((s8.x >> 24) & 0xFFu));
            v4 *= static_cast<float>(static_cast<int8_t>(s8.y & 0xFFu));
            v5 *= static_cast<float>(static_cast<int8_t>((s8.y >> 8) & 0xFFu));
            v6 *= static_cast<float>(static_cast<int8_t>((s8.y >> 16) & 0xFFu));
            v7 *= static_cast<float>(static_cast<int8_t>((s8.y >> 24) & 0xFFu));
            float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
            float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
            float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
            float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
            v0 = b0 + b4; v4 = b0 - b4; v1 = b1 + b5; v5 = b1 - b5;
            v2 = b2 + b6; v6 = b2 - b6; v3 = b3 + b7; v7 = b3 - b7;
            const int max_d = (o_sub64 != 0) ? 4 : 8;
            #pragma unroll
            for (int d = 1; d <= 8; d <<= 1) {
                if (d <= max_d) {
                    const float s = (lane & d) ? -1.0f : 1.0f;
                    v0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d) + s * v0;
                    v1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d) + s * v1;
                    v2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d) + s * v2;
                    v3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d) + s * v3;
                    v4 = __shfl_xor_sync(0xFFFFFFFFu, v4, d) + s * v4;
                    v5 = __shfl_xor_sync(0xFFFFFFFFu, v5, d) + s * v5;
                    v6 = __shfl_xor_sync(0xFFFFFFFFu, v6, d) + s * v6;
                    v7 = __shfl_xor_sync(0xFFFFFFFFu, v7, d) + s * v7;
                }
            }
            const float fscale = (o_sub64 != 0) ? 0.125f : 0.08838834764831845f;
            v0 *= fscale; v1 *= fscale; v2 *= fscale; v3 *= fscale;
            v4 *= fscale; v5 *= fscale; v6 *= fscale; v7 *= fscale;
        }
    }
    if ((fast_skip || o_signs_head != nullptr) && dst_i8 != nullptr) {
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (o_sub64 == 0) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        }
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        float* hsc = dst_sc + half_idx * ((o_sub64 != 0) ? 4 : 2);
        if (o_sub64 != 0) {
            if ((lane & 7) == 0) hsc[lane >> 3] = sc;
        } else {
            if ((lane & 15) == 0) hsc[lane >> 4] = sc;
        }
        int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * inv))));
        int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * inv))));
        int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * inv))));
        int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * inv))));
        int q4 = max(-127, min(127, static_cast<int>(rintf(v4 * inv))));
        int q5 = max(-127, min(127, static_cast<int>(rintf(v5 * inv))));
        int q6 = max(-127, min(127, static_cast<int>(rintf(v6 * inv))));
        int q7 = max(-127, min(127, static_cast<int>(rintf(v7 * inv))));
        uint32_t* di32 = reinterpret_cast<uint32_t*>(dst_i8 + half_idx * 256);
        di32[lane * 2 + 0] =
            static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        di32[lane * 2 + 1] =
            static_cast<uint32_t>(static_cast<uint8_t>(q4)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q5)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q6)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q7)) << 24);
        return;
    }
    float4* df4 = reinterpret_cast<float4*>(dst_f32 + half_idx * 256);
    df4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
    df4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
}

__device__ __forceinline__ void r4_warp_fwht_finish(
    const float* __restrict__ vec_smem,
    int dim,
    int tid,
    const int8_t* __restrict__ o_signs_head,
    const void* __restrict__ attn_gate,
    int64_t gate_head_elem_off,
    int gate_dtype,
    float* __restrict__ dst_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int o_sub64,
    int skip_o_fwht) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (dim == 128) {
        if (warp_id != 0) return;
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        r4_warp_fwht_finish_4(
            r.x, r.y, r.z, r.w, 128, lane,
            o_signs_head, attn_gate, gate_head_elem_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    } else if (dim == 64) {
        if (warp_id != 0) return;
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        }
        r4_warp_fwht_finish_4(
            v0, v1, v2, v3, 64, lane,
            o_signs_head, attn_gate, gate_head_elem_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    } else if (dim == 256) {
        if (warp_id != 0) return;
        const float4* f4 = reinterpret_cast<const float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        r4_warp_fwht_finish_8(
            r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, 0, lane,
            o_signs_head, attn_gate, gate_head_elem_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    } else {
        // dim == 512: run half_idx = warp_id on warps 0 and 1 in parallel (diag(H_256, H_256)).
        if (warp_id >= 2) return;
        const int half_idx = warp_id;
        const float4* f4 = reinterpret_cast<const float4*>(vec_smem + half_idx * 256);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        r4_warp_fwht_finish_8(
            r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, half_idx, lane,
            o_signs_head, attn_gate, gate_head_elem_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    }
}

// Quantize & pack one rotated head vector in SMEM [dim] into group-32 R4 (4b) or R2 (2b).
// All 32 lanes of a warp execute together.
__device__ __forceinline__ void r4_warp_quantize_pack(
    const float* __restrict__ vec_smem,
    uint8_t* __restrict__ dst_packed,
    __half* __restrict__ dst_scales,
    int dim,
    int bits,
    int lane) {
    const int n_groups = dim >> 5;  // 2 for D=64, 4 for D=128, 8 for D=256
    for (int g = 0; g < n_groups; ++g) {
        const float x = vec_smem[g * 32 + lane];
        if (bits == 4) {
            float amax = fabsf(x);
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
            }
            const float scale = (amax > 1e-8f) ? (amax / 7.0f) : 1.0f;
            const float inv_scale = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
            if (lane == 0) {
                dst_scales[g] = __float2half(scale);
            }
            int q = static_cast<int>(rintf(x * inv_scale));
            if (q < -7) q = -7;
            if (q > 7) q = 7;
            const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
            // Pack 8 consecutive nibbles into 1 uint32_t via warp shuffles.
            uint32_t word = nib << ((lane & 7) * 4);
            word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
            word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
            word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
            if ((lane & 7) == 0) {
                const int blk = g * 4 + (lane >> 3);
                reinterpret_cast<uint32_t*>(dst_packed)[blk] = word;
            }
        } else {
            // bits == 2: Gaussian mid-riser {-1.5, -0.5, +0.5, +1.5} * scale
            float sq = x * x;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
            }
            const float rms = sqrtf(sq * 0.03125f);
            const float scale = (rms > 1e-8f) ? (rms * 0.9957f) : 1.0f;
            const float inv_scale = (rms > 1e-8f) ? (1.0f / scale) : 0.0f;
            if (lane == 0) {
                dst_scales[g] = __float2half(scale);
            }
            const float xn = x * inv_scale;
            uint32_t q2 = (xn < -1.0f) ? 0u : ((xn < 0.0f) ? 1u : ((xn < 1.0f) ? 2u : 3u));
            // Pack 8 consecutive 2-bit codes into 1 uint16_t.
            uint32_t w16 = q2 << ((lane & 7) * 2);
            w16 |= __shfl_xor_sync(0xFFFFFFFFu, w16, 1);
            w16 |= __shfl_xor_sync(0xFFFFFFFFu, w16, 2);
            w16 |= __shfl_xor_sync(0xFFFFFFFFu, w16, 4);
            if ((lane & 7) == 0) {
                const int blk = g * 4 + (lane >> 3);
                reinterpret_cast<uint16_t*>(dst_packed)[blk] = static_cast<uint16_t>(w16);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Single-launch fused QK-RMSNorm + RoPE + FWHT + R4KV K/V pack
// Grid: (n_q_heads + 2 * n_kv_heads, m_tok, batch_sz), Block: 32 threads (1 warp)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void r4_warp_strip_carrier_k(
    float* __restrict__ sh_vec,
    const float* __restrict__ bk_h,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    const float* __restrict__ rope_inv_freq,
    int head_dim,
    int rope_dim,
    int inv_freq_half,
    int cos_dtype,
    int64_t tok_pos,
    int k_is_pre_rope,
    int lane) {
    if (bk_h == nullptr) {
        return;
    }
    if (k_is_pre_rope != 0) {
        for (int d = lane; d < head_dim; d += 32) {
            sh_vec[d] -= bk_h[d];
        }
        __syncwarp();
        if (cos_cache != nullptr && rope_dim > 0) {
            const int half = rope_dim >> 1;
            const int64_t cs_base = tok_pos * rope_dim;
            for (int d = lane; d < half; d += 32) {
                const float x0 = sh_vec[d];
                const float x1 = sh_vec[d + half];
                const float c0 = r4_load_typed(cos_cache, cs_base + d, cos_dtype);
                const float s0 = r4_load_typed(sin_cache, cs_base + d, cos_dtype);
                const float c1 = r4_load_typed(cos_cache, cs_base + d + half, cos_dtype);
                const float s1 = r4_load_typed(sin_cache, cs_base + d + half, cos_dtype);
                sh_vec[d] = x0 * c0 - x1 * s0;
                sh_vec[d + half] = x1 * c1 + x0 * s1;
            }
            __syncwarp();
        } else if (rope_inv_freq != nullptr && inv_freq_half > 0) {
            const int half = inv_freq_half;
            for (int d = lane; d < half; d += 32) {
                const float x0 = sh_vec[d];
                const float x1 = sh_vec[d + half];
                const double ang = static_cast<double>(tok_pos) * static_cast<double>(rope_inv_freq[d]);
                const float c = static_cast<float>(cos(ang));
                const float s = static_cast<float>(sin(ang));
                sh_vec[d] = x0 * c - x1 * s;
                sh_vec[d + half] = x1 * c + x0 * s;
            }
            __syncwarp();
        }
        return;
    }

    // Post-RoPE K input: RoPE(t, k - b_K) = RoPE(t, k) - RoPE(t, b_K) by linearity.
    const int half = (cos_cache != nullptr && rope_dim > 0) ? (rope_dim >> 1) : inv_freq_half;
    const int rope_end = half * 2;
    if (cos_cache != nullptr && rope_dim > 0) {
        const int64_t cs_base = tok_pos * rope_dim;
        for (int d = lane; d < half; d += 32) {
            const float b0 = bk_h[d];
            const float b1 = bk_h[d + half];
            const float c0 = r4_load_typed(cos_cache, cs_base + d, cos_dtype);
            const float s0 = r4_load_typed(sin_cache, cs_base + d, cos_dtype);
            const float c1 = r4_load_typed(cos_cache, cs_base + d + half, cos_dtype);
            const float s1 = r4_load_typed(sin_cache, cs_base + d + half, cos_dtype);
            sh_vec[d] -= (b0 * c0 - b1 * s0);
            sh_vec[d + half] -= (b1 * c1 + b0 * s1);
        }
    } else if (rope_inv_freq != nullptr && half > 0) {
        for (int d = lane; d < half; d += 32) {
            const float b0 = bk_h[d];
            const float b1 = bk_h[d + half];
            const double ang = static_cast<double>(tok_pos) * static_cast<double>(rope_inv_freq[d]);
            const float c = static_cast<float>(cos(ang));
            const float s = static_cast<float>(sin(ang));
            sh_vec[d] -= (b0 * c - b1 * s);
            sh_vec[d + half] -= (b1 * c + b0 * s);
        }
    }
    for (int d = rope_end + lane; d < head_dim; d += 32) {
        sh_vec[d] -= bk_h[d];
    }
    __syncwarp();
}

__global__ void qk_norm_rope_r4_pack_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    const void* __restrict__ pos_ptr,
    float* __restrict__ q_out,
    uint8_t* __restrict__ k_packed,
    __half* __restrict__ k_scales,
    uint8_t* __restrict__ v_packed,
    __half* __restrict__ v_scales,
    const float* __restrict__ carrier_bk,
    int n_q_heads,
    int n_kv_heads,
    int m_tok,
    int head_dim,
    int rope_dim,
    int padded_dim,
    int max_seq_len,
    int k_bytes_per_tok,
    int v_bytes_per_tok,
    int n_groups,
    int k_bits,
    int v_bits,
    int q_dtype,
    int k_dtype,
    int v_dtype,
    int qnw_dtype,
    int knw_dtype,
    int cos_dtype,
    int pos_is_i64,
    float norm_eps,
    float weight_offset,
    int rotate_q,
    float v_norm_eps,
    const int8_t* __restrict__ q_dh_signs,
    const int8_t* __restrict__ k_dh_signs,
    const int8_t* __restrict__ v_dh_signs,
    int dh_subspace_dim,
    const void* __restrict__ rope_pos_ptr,
    int rope_pos_is_i64,
    int q_head_stride) {
    const int head_job = static_cast<int>(blockIdx.x);
    const int mt = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const int64_t start_pos = pos_is_i64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
    const int64_t cache_pos = start_pos + mt;
    if (cache_pos < 0 || max_seq_len <= 0) {
        return;
    }
    const int64_t slot_pos = (cache_pos < max_seq_len) ? cache_pos : (cache_pos % max_seq_len);
    int64_t rope_pos = cache_pos;
    if (rope_pos_ptr != nullptr) {
        rope_pos = rope_pos_is_i64
            ? reinterpret_cast<const int64_t*>(rope_pos_ptr)[mt]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(rope_pos_ptr)[mt]);
        if (rope_pos < 0) {
            rope_pos = 0;
        }
    }

    __shared__ float sh_vec[512];

    const bool is_q = (head_job < n_q_heads);
    const bool is_k = (!is_q) && (head_job < n_q_heads + n_kv_heads);
    const int h = is_q ? head_job : (is_k ? (head_job - n_q_heads) : (head_job - n_q_heads - n_kv_heads));

    // Load [B, M, H, D] with optional interleaved [q_head, gate_head] stride on Q
    const void* src_ptr = is_q ? q_in : (is_k ? k_in : v_in);
    const int src_dtype = is_q ? q_dtype : (is_k ? k_dtype : v_dtype);
    const int n_h = is_q ? n_q_heads : n_kv_heads;
    const int src_stride = is_q ? q_head_stride : head_dim;
    const int64_t src_base =
        ((static_cast<int64_t>(b) * m_tok + mt) * n_h + h) * src_stride;
    const void* nw_ptr = is_q ? q_norm_w : (is_k ? k_norm_w : nullptr);
    const int8_t* dh_signs = is_q ? q_dh_signs : (is_k ? k_dh_signs : v_dh_signs);

    // Register-resident vectorized fast path for head_dim == 128 (4 elems/lane, zero sh_vec round-trips).
    if (head_dim == 128 && padded_dim == 128 &&
        (cos_cache == nullptr || rope_dim == 0 || rope_dim == 128 || rope_dim == 64 || rope_dim == 32)) {
        float v0, v1, v2, v3;
        r4_load4_typed(src_ptr, src_base + lane * 4, src_dtype, v0, v1, v2, v3);

        if (dh_signs != nullptr && dh_subspace_dim > 0) {
            if (dh_subspace_dim == 128) {
                r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
            } else {
                r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
            }
            const int8_t* sg = dh_signs + static_cast<int64_t>(h) * 128 + lane * 4;
            v0 *= static_cast<float>(sg[0]);
            v1 *= static_cast<float>(sg[1]);
            v2 *= static_cast<float>(sg[2]);
            v3 *= static_cast<float>(sg[3]);
        }

        if (nw_ptr != nullptr) {
            const int nw_dtype = is_q ? qnw_dtype : knw_dtype;
            float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
            float w0, w1, w2, w3;
            r4_load4_typed(nw_ptr, lane * 4, nw_dtype, w0, w1, w2, w3);
            v0 = v0 * inv_rms * (w0 + weight_offset);
            v1 = v1 * inv_rms * (w1 + weight_offset);
            v2 = v2 * inv_rms * (w2 + weight_offset);
            v3 = v3 * inv_rms * (w3 + weight_offset);
        } else if (!is_q && !is_k && v_norm_eps > 0.0f) {
            float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + v_norm_eps);
            v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
        }

        if (is_k && carrier_bk != nullptr) {
            const float4 bk = reinterpret_cast<const float4*>(
                carrier_bk + static_cast<int64_t>(h) * 128)[lane];
            v0 -= bk.x; v1 -= bk.y; v2 -= bk.z; v3 -= bk.w;
        }

        if ((is_q || is_k) && cos_cache != nullptr && rope_dim > 0) {
            const int64_t cs_base = rope_pos * rope_dim;
            if (rope_dim == 128) {
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 16);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 16);
                float c0, c1, c2, c3, s0, s1, s2, s3;
                r4_load4_typed(cos_cache, cs_base + lane * 4, cos_dtype, c0, c1, c2, c3);
                r4_load4_typed(sin_cache, cs_base + lane * 4, cos_dtype, s0, s1, s2, s3);
                const float sign = (lane < 16) ? -1.0f : 1.0f;
                v0 = fmaf(v0, c0, sign * p0 * s0);
                v1 = fmaf(v1, c1, sign * p1 * s1);
                v2 = fmaf(v2, c2, sign * p2 * s2);
                v3 = fmaf(v3, c3, sign * p3 * s3);
            } else if (rope_dim == 64) {
                // rope_dim == 64: lanes 0..7 pair with lanes 8..15; lanes 16..31 pass through.
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 8);
                if (lane < 16) {
                    float c0, c1, c2, c3, s0, s1, s2, s3;
                    r4_load4_typed(cos_cache, cs_base + lane * 4, cos_dtype, c0, c1, c2, c3);
                    r4_load4_typed(sin_cache, cs_base + lane * 4, cos_dtype, s0, s1, s2, s3);
                    const float sign = (lane < 8) ? -1.0f : 1.0f;
                    v0 = fmaf(v0, c0, sign * p0 * s0);
                    v1 = fmaf(v1, c1, sign * p1 * s1);
                    v2 = fmaf(v2, c2, sign * p2 * s2);
                    v3 = fmaf(v3, c3, sign * p3 * s3);
                }
            } else {
                // rope_dim == 32: lanes 0..3 pair with lanes 4..7; lanes 8..31 pass through.
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
                if (lane < 8) {
                    float c0, c1, c2, c3, s0, s1, s2, s3;
                    r4_load4_typed(cos_cache, cs_base + lane * 4, cos_dtype, c0, c1, c2, c3);
                    r4_load4_typed(sin_cache, cs_base + lane * 4, cos_dtype, s0, s1, s2, s3);
                    const float sign = (lane < 4) ? -1.0f : 1.0f;
                    v0 = fmaf(v0, c0, sign * p0 * s0);
                    v1 = fmaf(v1, c1, sign * p1 * s1);
                    v2 = fmaf(v2, c2, sign * p2 * s2);
                    v3 = fmaf(v3, c3, sign * p3 * s3);
                }
            }
        }

        if (!is_q || rotate_q) {
            r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        }

        if (is_q) {
            const int64_t dst_base =
                ((static_cast<int64_t>(b) * n_q_heads + h) * m_tok + mt) * 128;
            reinterpret_cast<float4*>(q_out + dst_base)[lane] = make_float4(v0, v1, v2, v3);
        } else {
            const int64_t slot =
                (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + slot_pos;
            uint8_t* dst_packed = is_k ? (k_packed + slot * k_bytes_per_tok)
                                       : (v_packed + slot * v_bytes_per_tok);
            __half* dst_scales = is_k ? (k_scales + slot * n_groups)
                                      : (v_scales + slot * n_groups);
            const int bits = is_k ? k_bits : v_bits;
            const int g = lane >> 3;
            const int sub = lane & 7;
            if (bits == 4) {
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float scale = (amax > 1e-8f) ? (amax / 7.0f) : 1.0f;
                const float inv_scale = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
                if (sub == 0) {
                    dst_scales[g] = __float2half(scale);
                }
                int q0 = max(-7, min(7, static_cast<int>(rintf(v0 * inv_scale))));
                int q1 = max(-7, min(7, static_cast<int>(rintf(v1 * inv_scale))));
                int q2 = max(-7, min(7, static_cast<int>(rintf(v2 * inv_scale))));
                int q3 = max(-7, min(7, static_cast<int>(rintf(v3 * inv_scale))));
                const uint32_t n16 =
                    (static_cast<uint32_t>(q0 + 8) & 0xFu) |
                    ((static_cast<uint32_t>(q1 + 8) & 0xFu) << 4) |
                    ((static_cast<uint32_t>(q2 + 8) & 0xFu) << 8) |
                    ((static_cast<uint32_t>(q3 + 8) & 0xFu) << 12);
                const uint32_t n16_hi = __shfl_xor_sync(0xFFFFFFFFu, n16, 1);
                if ((lane & 1) == 0) {
                    reinterpret_cast<uint32_t*>(dst_packed)[lane >> 1] = n16 | (n16_hi << 16);
                }
            } else {
                float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
                const float rms = sqrtf(sq * 0.03125f);
                const float scale = (rms > 1e-8f) ? (rms * 0.9957f) : 1.0f;
                const float inv_scale = (rms > 1e-8f) ? (1.0f / scale) : 0.0f;
                if (sub == 0) {
                    dst_scales[g] = __float2half(scale);
                }
                const float x0 = v0 * inv_scale;
                const float x1 = v1 * inv_scale;
                const float x2 = v2 * inv_scale;
                const float x3 = v3 * inv_scale;
                const uint32_t c0 = (x0 < -1.0f) ? 0u : ((x0 < 0.0f) ? 1u : ((x0 < 1.0f) ? 2u : 3u));
                const uint32_t c1 = (x1 < -1.0f) ? 0u : ((x1 < 0.0f) ? 1u : ((x1 < 1.0f) ? 2u : 3u));
                const uint32_t c2 = (x2 < -1.0f) ? 0u : ((x2 < 0.0f) ? 1u : ((x2 < 1.0f) ? 2u : 3u));
                const uint32_t c3 = (x3 < -1.0f) ? 0u : ((x3 < 0.0f) ? 1u : ((x3 < 1.0f) ? 2u : 3u));
                const uint32_t b8 = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                const uint32_t b8_hi = __shfl_xor_sync(0xFFFFFFFFu, b8, 1);
                if ((lane & 1) == 0) {
                    reinterpret_cast<uint16_t*>(dst_packed)[lane >> 1] =
                        static_cast<uint16_t>(b8 | (b8_hi << 8));
                }
            }
        }
        r4_trigger_pdl();
        return;
    }

    // Register-resident vectorized fast path for head_dim == 256 (8 elems/lane, zero sh_vec round-trips).
    if (head_dim == 256 && padded_dim == 256 &&
        (cos_cache == nullptr || rope_dim == 0 || rope_dim == 256 || rope_dim == 128 || rope_dim == 64)) {
        float v0, v1, v2, v3, v4, v5, v6, v7;
        r4_load8_typed(src_ptr, src_base + lane * 8, src_dtype, v0, v1, v2, v3, v4, v5, v6, v7);

        if (dh_signs != nullptr && dh_subspace_dim > 0) {
            if (dh_subspace_dim == 128) {
                r4_fwht_warp_8_sub<8>(v0, v1, v2, v3, v4, v5, v6, v7, lane, 0.08838834764831845f);
            } else {
                r4_fwht_warp_8_sub<4>(v0, v1, v2, v3, v4, v5, v6, v7, lane, 0.125f);
            }
            const int8_t* sg = dh_signs + static_cast<int64_t>(h) * 256 + lane * 8;
            v0 *= static_cast<float>(sg[0]);
            v1 *= static_cast<float>(sg[1]);
            v2 *= static_cast<float>(sg[2]);
            v3 *= static_cast<float>(sg[3]);
            v4 *= static_cast<float>(sg[4]);
            v5 *= static_cast<float>(sg[5]);
            v6 *= static_cast<float>(sg[6]);
            v7 *= static_cast<float>(sg[7]);
        }

        if (nw_ptr != nullptr) {
            const int nw_dtype = is_q ? qnw_dtype : knw_dtype;
            float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + norm_eps);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            r4_load8_typed(nw_ptr, lane * 8, nw_dtype, w0, w1, w2, w3, w4, w5, w6, w7);
            v0 = v0 * inv_rms * (w0 + weight_offset);
            v1 = v1 * inv_rms * (w1 + weight_offset);
            v2 = v2 * inv_rms * (w2 + weight_offset);
            v3 = v3 * inv_rms * (w3 + weight_offset);
            v4 = v4 * inv_rms * (w4 + weight_offset);
            v5 = v5 * inv_rms * (w5 + weight_offset);
            v6 = v6 * inv_rms * (w6 + weight_offset);
            v7 = v7 * inv_rms * (w7 + weight_offset);
        } else if (!is_q && !is_k && v_norm_eps > 0.0f) {
            float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + v_norm_eps);
            v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
            v4 *= inv_rms; v5 *= inv_rms; v6 *= inv_rms; v7 *= inv_rms;
        }

        if (is_k && carrier_bk != nullptr) {
            const float4* bk4 = reinterpret_cast<const float4*>(
                carrier_bk + static_cast<int64_t>(h) * 256);
            const float4 b0 = bk4[lane * 2 + 0];
            const float4 b1 = bk4[lane * 2 + 1];
            v0 -= b0.x; v1 -= b0.y; v2 -= b0.z; v3 -= b0.w;
            v4 -= b1.x; v5 -= b1.y; v6 -= b1.z; v7 -= b1.w;
        }

        if ((is_q || is_k) && cos_cache != nullptr && rope_dim > 0) {
            const int64_t cs_base = rope_pos * rope_dim;
            if (rope_dim == 256) {
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 16);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 16);
                const float p4 = __shfl_xor_sync(0xFFFFFFFFu, v4, 16);
                const float p5 = __shfl_xor_sync(0xFFFFFFFFu, v5, 16);
                const float p6 = __shfl_xor_sync(0xFFFFFFFFu, v6, 16);
                const float p7 = __shfl_xor_sync(0xFFFFFFFFu, v7, 16);
                float c0, c1, c2, c3, c4, c5, c6, c7;
                float s0, s1, s2, s3, s4, s5, s6, s7;
                r4_load8_typed(cos_cache, cs_base + lane * 8, cos_dtype, c0, c1, c2, c3, c4, c5, c6, c7);
                r4_load8_typed(sin_cache, cs_base + lane * 8, cos_dtype, s0, s1, s2, s3, s4, s5, s6, s7);
                const float sign = (lane < 16) ? -1.0f : 1.0f;
                v0 = fmaf(v0, c0, sign * p0 * s0);
                v1 = fmaf(v1, c1, sign * p1 * s1);
                v2 = fmaf(v2, c2, sign * p2 * s2);
                v3 = fmaf(v3, c3, sign * p3 * s3);
                v4 = fmaf(v4, c4, sign * p4 * s4);
                v5 = fmaf(v5, c5, sign * p5 * s5);
                v6 = fmaf(v6, c6, sign * p6 * s6);
                v7 = fmaf(v7, c7, sign * p7 * s7);
            } else if (rope_dim == 128) {
                // rope_dim == 128: lanes 0..7 pair with lanes 8..15; lanes 16..31 pass through.
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 8);
                const float p4 = __shfl_xor_sync(0xFFFFFFFFu, v4, 8);
                const float p5 = __shfl_xor_sync(0xFFFFFFFFu, v5, 8);
                const float p6 = __shfl_xor_sync(0xFFFFFFFFu, v6, 8);
                const float p7 = __shfl_xor_sync(0xFFFFFFFFu, v7, 8);
                if (lane < 16) {
                    float c0, c1, c2, c3, c4, c5, c6, c7;
                    float s0, s1, s2, s3, s4, s5, s6, s7;
                    r4_load8_typed(cos_cache, cs_base + lane * 8, cos_dtype, c0, c1, c2, c3, c4, c5, c6, c7);
                    r4_load8_typed(sin_cache, cs_base + lane * 8, cos_dtype, s0, s1, s2, s3, s4, s5, s6, s7);
                    const float sign = (lane < 8) ? -1.0f : 1.0f;
                    v0 = fmaf(v0, c0, sign * p0 * s0);
                    v1 = fmaf(v1, c1, sign * p1 * s1);
                    v2 = fmaf(v2, c2, sign * p2 * s2);
                    v3 = fmaf(v3, c3, sign * p3 * s3);
                    v4 = fmaf(v4, c4, sign * p4 * s4);
                    v5 = fmaf(v5, c5, sign * p5 * s5);
                    v6 = fmaf(v6, c6, sign * p6 * s6);
                    v7 = fmaf(v7, c7, sign * p7 * s7);
                }
            } else {
                // rope_dim == 64: lanes 0..3 pair with lanes 4..7; lanes 8..31 pass through.
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
                const float p4 = __shfl_xor_sync(0xFFFFFFFFu, v4, 4);
                const float p5 = __shfl_xor_sync(0xFFFFFFFFu, v5, 4);
                const float p6 = __shfl_xor_sync(0xFFFFFFFFu, v6, 4);
                const float p7 = __shfl_xor_sync(0xFFFFFFFFu, v7, 4);
                if (lane < 8) {
                    float c0, c1, c2, c3, c4, c5, c6, c7;
                    float s0, s1, s2, s3, s4, s5, s6, s7;
                    r4_load8_typed(cos_cache, cs_base + lane * 8, cos_dtype, c0, c1, c2, c3, c4, c5, c6, c7);
                    r4_load8_typed(sin_cache, cs_base + lane * 8, cos_dtype, s0, s1, s2, s3, s4, s5, s6, s7);
                    const float sign = (lane < 4) ? -1.0f : 1.0f;
                    v0 = fmaf(v0, c0, sign * p0 * s0);
                    v1 = fmaf(v1, c1, sign * p1 * s1);
                    v2 = fmaf(v2, c2, sign * p2 * s2);
                    v3 = fmaf(v3, c3, sign * p3 * s3);
                    v4 = fmaf(v4, c4, sign * p4 * s4);
                    v5 = fmaf(v5, c5, sign * p5 * s5);
                    v6 = fmaf(v6, c6, sign * p6 * s6);
                    v7 = fmaf(v7, c7, sign * p7 * s7);
                }
            }
        }

        if (!is_q || rotate_q) {
            r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        }

        if (is_q) {
            const int64_t dst_base =
                ((static_cast<int64_t>(b) * n_q_heads + h) * m_tok + mt) * 256;
            float4* q4 = reinterpret_cast<float4*>(q_out + dst_base);
            q4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
            q4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
        } else {
            const int64_t slot =
                (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + slot_pos;
            uint8_t* dst_packed = is_k ? (k_packed + slot * k_bytes_per_tok)
                                       : (v_packed + slot * v_bytes_per_tok);
            __half* dst_scales = is_k ? (k_scales + slot * n_groups)
                                      : (v_scales + slot * n_groups);
            const int bits = is_k ? k_bits : v_bits;
            const int g = lane >> 2;
            const int sub = lane & 3;
            if (bits == 4) {
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                    fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float scale = (amax > 1e-8f) ? (amax / 7.0f) : 1.0f;
                const float inv_scale = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
                if (sub == 0) {
                    dst_scales[g] = __float2half(scale);
                }
                int q0 = max(-7, min(7, static_cast<int>(rintf(v0 * inv_scale))));
                int q1 = max(-7, min(7, static_cast<int>(rintf(v1 * inv_scale))));
                int q2 = max(-7, min(7, static_cast<int>(rintf(v2 * inv_scale))));
                int q3 = max(-7, min(7, static_cast<int>(rintf(v3 * inv_scale))));
                int q4 = max(-7, min(7, static_cast<int>(rintf(v4 * inv_scale))));
                int q5 = max(-7, min(7, static_cast<int>(rintf(v5 * inv_scale))));
                int q6 = max(-7, min(7, static_cast<int>(rintf(v6 * inv_scale))));
                int q7 = max(-7, min(7, static_cast<int>(rintf(v7 * inv_scale))));
                const uint32_t w32 =
                    (static_cast<uint32_t>(q0 + 8) & 0xFu) |
                    ((static_cast<uint32_t>(q1 + 8) & 0xFu) << 4) |
                    ((static_cast<uint32_t>(q2 + 8) & 0xFu) << 8) |
                    ((static_cast<uint32_t>(q3 + 8) & 0xFu) << 12) |
                    ((static_cast<uint32_t>(q4 + 8) & 0xFu) << 16) |
                    ((static_cast<uint32_t>(q5 + 8) & 0xFu) << 20) |
                    ((static_cast<uint32_t>(q6 + 8) & 0xFu) << 24) |
                    ((static_cast<uint32_t>(q7 + 8) & 0xFu) << 28);
                reinterpret_cast<uint32_t*>(dst_packed)[lane] = w32;
            } else {
                float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                           fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
                const float rms = sqrtf(sq * 0.03125f);
                const float scale = (rms > 1e-8f) ? (rms * 0.9957f) : 1.0f;
                const float inv_scale = (rms > 1e-8f) ? (1.0f / scale) : 0.0f;
                if (sub == 0) {
                    dst_scales[g] = __float2half(scale);
                }
                const float x0 = v0 * inv_scale;
                const float x1 = v1 * inv_scale;
                const float x2 = v2 * inv_scale;
                const float x3 = v3 * inv_scale;
                const float x4 = v4 * inv_scale;
                const float x5 = v5 * inv_scale;
                const float x6 = v6 * inv_scale;
                const float x7 = v7 * inv_scale;
                const uint32_t c0 = (x0 < -1.0f) ? 0u : ((x0 < 0.0f) ? 1u : ((x0 < 1.0f) ? 2u : 3u));
                const uint32_t c1 = (x1 < -1.0f) ? 0u : ((x1 < 0.0f) ? 1u : ((x1 < 1.0f) ? 2u : 3u));
                const uint32_t c2 = (x2 < -1.0f) ? 0u : ((x2 < 0.0f) ? 1u : ((x2 < 1.0f) ? 2u : 3u));
                const uint32_t c3 = (x3 < -1.0f) ? 0u : ((x3 < 0.0f) ? 1u : ((x3 < 1.0f) ? 2u : 3u));
                const uint32_t c4 = (x4 < -1.0f) ? 0u : ((x4 < 1.0f) ? ((x4 < 0.0f) ? 1u : 2u) : 3u);
                const uint32_t c5 = (x5 < -1.0f) ? 0u : ((x5 < 0.0f) ? 1u : ((x5 < 1.0f) ? 2u : 3u));
                const uint32_t c6 = (x6 < -1.0f) ? 0u : ((x6 < 0.0f) ? 1u : ((x6 < 1.0f) ? 2u : 3u));
                const uint32_t c7 = (x7 < -1.0f) ? 0u : ((x7 < 0.0f) ? 1u : ((x7 < 1.0f) ? 2u : 3u));
                const uint16_t b16 = static_cast<uint16_t>(
                    c0 | (c1 << 2) | (c2 << 4) | (c3 << 6) |
                    (c4 << 8) | (c5 << 10) | (c6 << 12) | (c7 << 14));
                reinterpret_cast<uint16_t*>(dst_packed)[lane] = b16;
            }
        }
        r4_trigger_pdl();
        return;
    }

    for (int d = lane; d < padded_dim; d += 32) {
        sh_vec[d] = (d < head_dim) ? r4_load_typed(src_ptr, src_base + d, src_dtype) : 0.0f;
    }
    __syncwarp();

    if (dh_signs != nullptr && dh_subspace_dim > 0) {
        for (int blk = 0; blk < head_dim; blk += dh_subspace_dim) {
            r4_warp_fwht_smem(sh_vec + blk, dh_subspace_dim, lane);
        }
        __syncwarp();
        const int8_t* sg = dh_signs + static_cast<int64_t>(h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            sh_vec[d] *= static_cast<float>(sg[d]);
        }
        __syncwarp();
    }

    // Optional QK-RMSNorm (weighted) or V-RMSNorm (weightless, e.g. Gemma 4)
    if (nw_ptr != nullptr) {
        const int nw_dtype = is_q ? qnw_dtype : knw_dtype;
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float x = sh_vec[d];
            sq = fmaf(x, x, sq);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
        }
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + norm_eps);
        for (int d = lane; d < head_dim; d += 32) {
            const float w = r4_load_typed(nw_ptr, d, nw_dtype) + weight_offset;
            sh_vec[d] = sh_vec[d] * inv_rms * w;
        }
        __syncwarp();
    } else if (!is_q && !is_k && v_norm_eps > 0.0f) {
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float x = sh_vec[d];
            sq = fmaf(x, x, sq);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, delta);
        }
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + v_norm_eps);
        for (int d = lane; d < head_dim; d += 32) {
            sh_vec[d] = sh_vec[d] * inv_rms;
        }
        __syncwarp();
    }

    // Carrier-R4KV: subtract static pre-RoPE mean key b_K BEFORE RoPE -> r_t = k_t - b_K.
    if (is_k && carrier_bk != nullptr) {
        const float* bk_h = carrier_bk + static_cast<int64_t>(h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            sh_vec[d] -= bk_h[d];
        }
        __syncwarp();
    }

    // Optional full or partial RoPE on Q and K (skipped when cos_cache is null/empty)
    if ((is_q || is_k) && cos_cache != nullptr && rope_dim > 0) {
        const int half = rope_dim >> 1;
        const int64_t cs_base = rope_pos * rope_dim;
        for (int d = lane; d < half; d += 32) {
            const float x0 = sh_vec[d];
            const float x1 = sh_vec[d + half];
            const float c0 = r4_load_typed(cos_cache, cs_base + d, cos_dtype);
            const float s0 = r4_load_typed(sin_cache, cs_base + d, cos_dtype);
            const float c1 = r4_load_typed(cos_cache, cs_base + d + half, cos_dtype);
            const float s1 = r4_load_typed(sin_cache, cs_base + d + half, cos_dtype);
            sh_vec[d] = x0 * c0 - x1 * s0;
            sh_vec[d + half] = x1 * c1 + x0 * s1;
        }
        __syncwarp();
    }

    // FWHT rotation on Q (if rotate_q), K, and V
    if (!is_q || rotate_q) {
        r4_warp_fwht_smem(sh_vec, padded_dim, lane);
        __syncwarp();
    }

    if (is_q) {
        // Output q_out [B, H_q, M, padded_dim]
        const int64_t dst_base =
            ((static_cast<int64_t>(b) * n_q_heads + h) * m_tok + mt) * padded_dim;
        for (int d = lane; d < padded_dim; d += 32) {
            q_out[dst_base + d] = sh_vec[d];
        }
    } else if (is_k) {
        const int64_t slot =
            (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + slot_pos;
        r4_warp_quantize_pack(
            sh_vec,
            k_packed + slot * k_bytes_per_tok,
            k_scales + slot * n_groups,
            padded_dim,
            k_bits,
            lane);
    } else {
        const int64_t slot =
            (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + slot_pos;
        r4_warp_quantize_pack(
            sh_vec,
            v_packed + slot * v_bytes_per_tok,
            v_scales + slot * n_groups,
            padded_dim,
            v_bits,
            lane);
    }
    r4_trigger_pdl();
}

// Kernel 2: Batch prefill FWHT + R4KV packer for K and V [B, H_kv, S, D]
// Optionally strips pre-RoPE carrier b_K (either from pre-RoPE K + RoPE or post-RoPE K).
__global__ void r4_pack_range_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    uint8_t* __restrict__ k_packed,
    __half* __restrict__ k_scales,
    uint8_t* __restrict__ v_packed,
    __half* __restrict__ v_scales,
    const float* __restrict__ carrier_bk,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    const float* __restrict__ rope_inv_freq,
    int n_kv_heads,
    int seq_add,
    int start_pos,
    int head_dim,
    int rope_dim,
    int inv_freq_half,
    int padded_dim,
    int max_seq_len,
    int k_bytes_per_tok,
    int v_bytes_per_tok,
    int n_groups,
    int k_bits,
    int v_bits,
    int kv_dtype,
    int cos_dtype,
    int k_is_pre_rope) {
    const int s = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int tok_pos = start_pos + s;
    if (tok_pos < 0 || tok_pos >= max_seq_len) {
        return;
    }

    __shared__ float sh_vec[512];
    const int64_t in_base =
        ((static_cast<int64_t>(b) * n_kv_heads + h) * seq_add + s) * head_dim;
    const int64_t slot =
        (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + tok_pos;

    // Pack K
    for (int d = lane; d < padded_dim; d += 32) {
        sh_vec[d] = (d < head_dim) ? r4_load_typed(k_in, in_base + d, kv_dtype) : 0.0f;
    }
    __syncwarp();
    if (carrier_bk != nullptr) {
        r4_warp_strip_carrier_k(
            sh_vec,
            carrier_bk + static_cast<int64_t>(h) * head_dim,
            cos_cache, sin_cache, rope_inv_freq,
            head_dim, rope_dim, inv_freq_half, cos_dtype,
            static_cast<int64_t>(tok_pos), k_is_pre_rope, lane);
    }
    r4_warp_fwht_smem(sh_vec, padded_dim, lane);
    __syncwarp();
    r4_warp_quantize_pack(
        sh_vec, k_packed + slot * k_bytes_per_tok, k_scales + slot * n_groups,
        padded_dim, k_bits, lane);
    __syncwarp();

    // Pack V
    for (int d = lane; d < padded_dim; d += 32) {
        sh_vec[d] = (d < head_dim) ? r4_load_typed(v_in, in_base + d, kv_dtype) : 0.0f;
    }
    __syncwarp();
    r4_warp_fwht_smem(sh_vec, padded_dim, lane);
    __syncwarp();
    r4_warp_quantize_pack(
        sh_vec, v_packed + slot * v_bytes_per_tok, v_scales + slot * n_groups,
        padded_dim, v_bits, lane);
}

// Kernel 2b: Batch R4KV unpack + inverse FWHT for K and V [B, H_kv, n_toks, D]
// Grid: (n_toks, H_kv, B), Block: 64 threads (warp 0 = K, warp 1 = V)
__global__ void r4_unpack_range_kernel(
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    void* __restrict__ k_out,
    void* __restrict__ v_out,
    int n_kv_heads,
    int n_toks,
    int start_pos,
    int max_seq_len,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int k_bits,
    int v_bits,
    int out_dtype_code) {
    const int s = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int tok_pos = start_pos + s;
    if (tok_pos < 0 || tok_pos >= max_seq_len) {
        return;
    }

    __shared__ float sh_vec[2][512];
    float* vec = sh_vec[warp_id];

    const int64_t slot =
        (static_cast<int64_t>(b) * n_kv_heads + h) * max_seq_len + tok_pos;
    const int64_t out_base =
        ((static_cast<int64_t>(b) * n_kv_heads + h) * n_toks + s) * dim;

    const bool is_k = (warp_id == 0);
    const uint8_t* src_packed = is_k ? (k_packed + slot * k_bpt) : (v_packed + slot * v_bpt);
    const __half* src_scales = is_k ? (k_scales + slot * n_groups) : (v_scales + slot * n_groups);
    void* dst_out = is_k ? k_out : v_out;
    const int bits = is_k ? k_bits : v_bits;

    for (int g = 0; g < n_groups; ++g) {
        const float sc = __half2float(src_scales[g]);
        const int blk = g * 4 + (lane >> 3);
        float val;
        if (bits == 4) {
            const uint32_t w = r4_ldg_u32(reinterpret_cast<const uint32_t*>(src_packed) + blk);
            const uint32_t nib = (w >> ((lane & 7) * 4)) & 0xFu;
            val = (__uint_as_float(0x4B000000u | nib) - 8388616.0f) * sc;
        } else {
            const uint16_t w = r4_ldg_u16(reinterpret_cast<const uint16_t*>(src_packed) + blk);
            const uint32_t q2 = (static_cast<uint32_t>(w) >> ((lane & 7) * 2)) & 0x3u;
            val = (__uint_as_float(0x4A800000u | (q2 << 1)) - 4194305.5f) * sc;
        }
        vec[g * 32 + lane] = val;
    }
    __syncwarp();

    if (dim == 64) {
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
        }
        r4_fwht_warp_4<8>(v0, v1, v2, v3, lane, 0.125f);
        if (active) {
            r4_store4_typed(dst_out, out_base + lane * 4, v0, v1, v2, v3, out_dtype_code);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        r4_fwht_warp_4<16>(v0, v1, v2, v3, lane, 0.08838834764831845f);
        r4_store4_typed(dst_out, out_base + lane * 4, v0, v1, v2, v3, out_dtype_code);
    } else if (dim == 256) {
        const float4* f4 = reinterpret_cast<const float4*>(vec);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        r4_store4_typed(dst_out, out_base + lane * 8 + 0, v0, v1, v2, v3, out_dtype_code);
        r4_store4_typed(dst_out, out_base + lane * 8 + 4, v4, v5, v6, v7, out_dtype_code);
    } else {
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const float4* f4 = reinterpret_cast<const float4*>(vec + half_idx * 256);
            const float4 r0 = f4[lane * 2 + 0];
            const float4 r1 = f4[lane * 2 + 1];
            float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
            float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
            r4_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            const int64_t h_base = out_base + half_idx * 256 + lane * 8;
            r4_store4_typed(dst_out, h_base + 0, v0, v1, v2, v3, out_dtype_code);
            r4_store4_typed(dst_out, h_base + 4, v4, v5, v6, v7, out_dtype_code);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Pure-HBM-Bound R4KV Decode Attention (M_Q == 1, G_TILE == 4 or 2)
//   IEEE-754 magic constant int->float decode (ZERO I2F, ZERO division, ZERO LUT!)
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ void r4_unpack_8_unscaled(
    const uint8_t* __restrict__ row_ptr,
    int blk,
    float out[8]) {
    if constexpr (BITS == 4) {
        const uint32_t w = r4_ldg_u32(reinterpret_cast<const uint32_t*>(row_ptr) + blk);
        // 0x4B000000u = 8388608.0f; subtracting 8388616.0f yields float(nib - 8) in 1 FP32 op!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t nib = (w >> (i * 4)) & 0xFu;
            out[i] = __uint_as_float(0x4B000000u | nib) - 8388616.0f;
        }
    } else {
        const uint16_t w = r4_ldg_u16(reinterpret_cast<const uint16_t*>(row_ptr) + blk);
        // 0x4A800000u = 4194304.0f (2^22, ULP = 0.5f); (q2 << 1) adds 1.0f * q2,
        // and subtracting exact FP32 4194305.5f yields {-1.5, -0.5, +0.5, +1.5}!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q2 = (static_cast<uint32_t>(w) >> (i * 2)) & 0x3u;
            out[i] = __uint_as_float(0x4A800000u | (q2 << 1)) - 4194305.5f;
        }
    }
}

__device__ __forceinline__ uint2 r4_ldg_u2(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n" : "=r"(out.x), "=r"(out.y) : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint2 out;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];\n" : "=r"(out.x), "=r"(out.y) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

// 128-bit streaming global load bypassing L1 allocation so bulk KV streaming
// does not evict model weights or L2-persisted attention sinks.
__device__ __forceinline__ uint4 r4_ldcs_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 r4_page32_load_k_u4(
    const R4KVPage32* __restrict__ pages, int64_t page_idx, int tok_in_page, int vec4_idx) {
    const uint4* base = reinterpret_cast<const uint4*>(
        pages[page_idx].k_packed + tok_in_page * R4KVPage32::BYTES_PER_TOK);
    return r4_ldcs_u4(base + vec4_idx);
}

__device__ __forceinline__ uint4 r4_page32_load_v_u4(
    const R4KVPage32* __restrict__ pages, int64_t page_idx, int tok_in_page, int vec4_idx) {
    const uint4* base = reinterpret_cast<const uint4*>(
        pages[page_idx].v_packed + tok_in_page * R4KVPage32::BYTES_PER_TOK);
    return r4_ldcs_u4(base + vec4_idx);
}

__device__ __forceinline__ uint4 r4_page32_load_k_scales_u4(
    const R4KVPage32* __restrict__ pages, int64_t page_idx, int vec4_idx) {
    const uint4* base = reinterpret_cast<const uint4*>(pages[page_idx].k_scales);
    return r4_ldcs_u4(base + vec4_idx);
}

__device__ __forceinline__ uint4 r4_page32_load_v_scales_u4(
    const R4KVPage32* __restrict__ pages, int64_t page_idx, int vec4_idx) {
    const uint4* base = reinterpret_cast<const uint4*>(pages[page_idx].v_scales);
    return r4_ldcs_u4(base + vec4_idx);
}

__device__ __forceinline__ int32_t r4_dp4a_u8s8(uint32_t a_u8, uint32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8), "r"(b_s8), "r"(c));
    return out;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ua = (a_u8 >> (i * 8)) & 0xFFu;
        const int8_t sb = static_cast<int8_t>((b_s8 >> (i * 8)) & 0xFFu);
        acc += static_cast<int32_t>(ua) * static_cast<int32_t>(sb);
    }
    return acc;
#endif
}

__device__ __forceinline__ uint32_t r4_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Register-permuted INT4->FP16 unpack using PTX lop3.b32 (0x000F000F, 0x64006400, 0xEA).
// Output layout for V_BITS == 4:
//   out[0]=(e0,e4), out[1]=(e1,e5), out[2]=(e2,e6), out[3]=(e3,e7),
//   out[4]=(e8,e12), out[5]=(e9,e13), out[6]=(e10,e14), out[7]=(e11,e15).
// De-permuted once at loop exit via __lows2half2 / __highs2half2 (0.0 error).
template <int V_BITS>
__device__ __forceinline__ void r4_unpack_16_h2_word_perm(
    uint2 vw,
    __half2 out[8]) {
    if constexpr (V_BITS == 4) {
        const __half2 h_sub = __float2half2_rn(1032.0f);
        constexpr uint32_t MASK = 0x000F000Fu;
        constexpr uint32_t EXP = 0x64006400u;
        const uint32_t w0 = vw.x;
        const uint32_t w1 = vw.y;
        out[0] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w0,       MASK, EXP)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w0 >> 4,  MASK, EXP)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w0 >> 8,  MASK, EXP)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w0 >> 12, MASK, EXP)), h_sub);
        out[4] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w1,       MASK, EXP)), h_sub);
        out[5] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w1 >> 4,  MASK, EXP)), h_sub);
        out[6] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w1 >> 8,  MASK, EXP)), h_sub);
        out[7] = __hsub2(r4_u32_to_h2(r4_lop3_ea(w1 >> 12, MASK, EXP)), h_sub);
    } else {
        const uint32_t w = vw.x;
        const __half2 h_sub = __float2half2_rn(513.5f);
        const uint32_t lo = w & 0xFFFFu;
        const uint32_t hi = w >> 16;
        out[0] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo & 0x0003u) << 1) | ((lo & 0x000Cu) << 15)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 3) & 0x0006u) | ((lo & 0x00C0u) << 11)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 7) & 0x0006u) | ((lo & 0x0C00u) << 7)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 11) & 0x0006u) | ((lo & 0xC000u) << 3)), h_sub);
        out[4] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi & 0x0003u) << 1) | ((hi & 0x000Cu) << 15)), h_sub);
        out[5] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 3) & 0x0006u) | ((hi & 0x00C0u) << 11)), h_sub);
        out[6] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 7) & 0x0006u) | ((hi & 0x0C00u) << 7)), h_sub);
        out[7] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 11) & 0x0006u) | ((hi & 0xC000u) << 3)), h_sub);
    }
}

template <int V_BITS>
__device__ __forceinline__ void r4_unpack_16_h2(
    const uint8_t* __restrict__ packed_tok,
    int blk16,
    __half2 out[8]) {
    if constexpr (V_BITS == 4) {
        const uint2 vw = r4_ldg_u2(reinterpret_cast<const uint2*>(packed_tok) + blk16);
        const __half2 h_sub = __float2half2_rn(1032.0f);
        const uint32_t w0 = vw.x;
        const uint32_t w1 = vw.y;
        out[0] = __hsub2(r4_u32_to_h2(0x64006400u | (w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 8) & 0x000Fu) | ((w0 & 0xF000u) << 4)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 16) & 0x000Fu) | ((w0 >> 4) & 0x000F0000u)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 24) & 0x000Fu) | ((w0 >> 12) & 0x000F0000u)), h_sub);
        out[4] = __hsub2(r4_u32_to_h2(0x64006400u | (w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)), h_sub);
        out[5] = __hsub2(r4_u32_to_h2(0x64006400u | ((w1 >> 8) & 0x000Fu) | ((w1 & 0xF000u) << 4)), h_sub);
        out[6] = __hsub2(r4_u32_to_h2(0x64006400u | ((w1 >> 16) & 0x000Fu) | ((w1 >> 4) & 0x000F0000u)), h_sub);
        out[7] = __hsub2(r4_u32_to_h2(0x64006400u | ((w1 >> 24) & 0x000Fu) | ((w1 >> 12) & 0x000F0000u)), h_sub);
    } else {
        const uint32_t vw = r4_ldg_u32(reinterpret_cast<const uint32_t*>(packed_tok) + blk16);
        const __half2 h_sub = __float2half2_rn(513.5f);
        const uint32_t lo = vw & 0xFFFFu;
        const uint32_t hi = vw >> 16;
        out[0] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo & 0x0003u) << 1) | ((lo & 0x000Cu) << 15)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 3) & 0x0006u) | ((lo & 0x00C0u) << 11)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 7) & 0x0006u) | ((lo & 0x0C00u) << 7)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 11) & 0x0006u) | ((lo & 0xC000u) << 3)), h_sub);
        out[4] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi & 0x0003u) << 1) | ((hi & 0x000Cu) << 15)), h_sub);
        out[5] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 3) & 0x0006u) | ((hi & 0x00C0u) << 11)), h_sub);
        out[6] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 7) & 0x0006u) | ((hi & 0x0C00u) << 7)), h_sub);
        out[7] = __hsub2(r4_u32_to_h2(0x60006000u | ((hi >> 11) & 0x0006u) | ((hi & 0xC000u) << 3)), h_sub);
    }
}

__device__ __forceinline__ float r4_ldcg_f32(const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float out;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t r4_ldcg_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t out;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 r4_ldcg_u2(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 out;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(out.x), "=r"(out.y) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float2 r4_ldcg_f2(const float2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float2 out;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(out.x), "=f"(out.y) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 r4_ldcg_f4(const float4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 out;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 r4_ldcg_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 out;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

template <int V_BITS>
__device__ __forceinline__ void r4_unpack_8_h2_word(
    uint32_t vw_u32,
    __half2 out[4]) {
    if constexpr (V_BITS == 4) {
        const uint32_t w0 = vw_u32;
        const __half2 h_sub = __float2half2_rn(1032.0f);
        out[0] = __hsub2(r4_u32_to_h2(0x64006400u | (w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 8) & 0x000Fu) | ((w0 & 0xF000u) << 4)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 16) & 0x000Fu) | ((w0 >> 4) & 0x000F0000u)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(0x64006400u | ((w0 >> 24) & 0x000Fu) | ((w0 >> 12) & 0x000F0000u)), h_sub);
    } else {
        const __half2 h_sub = __float2half2_rn(513.5f);
        const uint32_t lo = vw_u32 & 0xFFFFu;
        out[0] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo & 0x0003u) << 1) | ((lo & 0x000Cu) << 15)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 3) & 0x0006u) | ((lo & 0x00C0u) << 11)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 7) & 0x0006u) | ((lo & 0x0C00u) << 7)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(0x60006000u | ((lo >> 11) & 0x0006u) | ((lo & 0xC000u) << 3)), h_sub);
    }
}

template <int V_BITS>
__device__ __forceinline__ void r4_unpack_8_h2(
    const uint8_t* __restrict__ packed_tok,
    int blk8,
    __half2 out[4]) {
    uint32_t vw_u32;
    if constexpr (V_BITS == 4) {
        vw_u32 = r4_ldg_u32(reinterpret_cast<const uint32_t*>(packed_tok) + blk8);
    } else {
        vw_u32 = static_cast<uint32_t>(r4_ldg_u16(reinterpret_cast<const uint16_t*>(packed_tok) + blk8));
    }
    r4_unpack_8_h2_word<V_BITS>(vw_u32, out);
}

__device__ __forceinline__ uint32_t r4_pack_4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

template <int K_BITS>
__device__ __forceinline__ void r4_quantize_q16(
    const float4* __restrict__ qp4,
    float attn_scale_log2,
    uint32_t q_pk_out[4],
    float& q_sc_out,
    float& q_bias_out) {
    const float4 r0 = qp4[0];
    const float4 r1 = qp4[1];
    const float4 r2 = qp4[2];
    const float4 r3 = qp4[3];
    float qf[16] = {
        r0.x, r0.y, r0.z, r0.w,
        r1.x, r1.y, r1.z, r1.w,
        r2.x, r2.y, r2.z, r2.w,
        r3.x, r3.y, r3.z, r3.w
    };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(qf[i]));
    }
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    int8_t qi[16];
    int32_t qsum = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = static_cast<int>(rintf(qf[i] * inv));
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qi[i] = static_cast<int8_t>(v);
        qsum += v;
    }
    if constexpr (K_BITS == 4) {
        q_pk_out[0] = r4_pack_4_i8(qi[0], qi[2], qi[4], qi[6]);
        q_pk_out[1] = r4_pack_4_i8(qi[1], qi[3], qi[5], qi[7]);
        q_pk_out[2] = r4_pack_4_i8(qi[8], qi[10], qi[12], qi[14]);
        q_pk_out[3] = r4_pack_4_i8(qi[9], qi[11], qi[13], qi[15]);
        q_bias_out = -8.0f * static_cast<float>(qsum);
    } else {
        q_pk_out[0] = r4_pack_4_i8(qi[0], qi[4], qi[8], qi[12]);
        q_pk_out[1] = r4_pack_4_i8(qi[1], qi[5], qi[9], qi[13]);
        q_pk_out[2] = r4_pack_4_i8(qi[2], qi[6], qi[10], qi[14]);
        q_pk_out[3] = r4_pack_4_i8(qi[3], qi[7], qi[11], qi[15]);
        q_bias_out = -1.5f * static_cast<float>(qsum);
    }
    q_sc_out = sc * attn_scale_log2;
}

template <int K_BITS>
__device__ __forceinline__ void r4_quantize_q8(
    const float4* __restrict__ qp4,
    float attn_scale_log2,
    uint32_t q_pk_out[2],
    float& q_sc_out,
    float& q_bias_out) {
    const float4 r0 = qp4[0];
    const float4 r1 = qp4[1];
    float qf[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(qf[i]));
    }
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    int8_t qi[8];
    int32_t qsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = static_cast<int>(rintf(qf[i] * inv));
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qi[i] = static_cast<int8_t>(v);
        qsum += v;
    }
    if constexpr (K_BITS == 4) {
        q_pk_out[0] = r4_pack_4_i8(qi[0], qi[2], qi[4], qi[6]);
        q_pk_out[1] = r4_pack_4_i8(qi[1], qi[3], qi[5], qi[7]);
        q_bias_out = -8.0f * static_cast<float>(qsum);
    } else {
        q_pk_out[0] = r4_pack_4_i8(qi[0], qi[1], qi[4], qi[5]);
        q_pk_out[1] = r4_pack_4_i8(qi[2], qi[3], qi[6], qi[7]);
        q_bias_out = -1.5f * static_cast<float>(qsum);
    }
    q_sc_out = sc * attn_scale_log2;
}

template <int K_BITS>
__device__ __forceinline__ void r4_quantize_q16_dual(
    const float4* __restrict__ qp4,
    float attn_scale_log2,
    uint32_t q_pk_hi[4],
    float& q_sc_hi,
    float& q_bias_hi,
    uint32_t q_pk_lo[4],
    float& q_sc_lo,
    float& q_bias_lo) {
    const float4 r0 = qp4[0];
    const float4 r1 = qp4[1];
    const float4 r2 = qp4[2];
    const float4 r3 = qp4[3];
    float qf[16] = {
        r0.x, r0.y, r0.z, r0.w,
        r1.x, r1.y, r1.z, r1.w,
        r2.x, r2.y, r2.z, r2.w,
        r3.x, r3.y, r3.z, r3.w
    };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(qf[i]));
    }
    const float sc1 = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv1 = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    int8_t qi[16];
    int32_t qsum1 = 0;
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = static_cast<int>(rintf(qf[i] * inv1));
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qi[i] = static_cast<int8_t>(v);
        qsum1 += v;
        const float res = qf[i] - static_cast<float>(v) * sc1;
        qf[i] = res;
        rmax = fmaxf(rmax, fabsf(res));
    }
    if constexpr (K_BITS == 4) {
        q_pk_hi[0] = r4_pack_4_i8(qi[0], qi[2], qi[4], qi[6]);
        q_pk_hi[1] = r4_pack_4_i8(qi[1], qi[3], qi[5], qi[7]);
        q_pk_hi[2] = r4_pack_4_i8(qi[8], qi[10], qi[12], qi[14]);
        q_pk_hi[3] = r4_pack_4_i8(qi[9], qi[11], qi[13], qi[15]);
        q_bias_hi = -8.0f * static_cast<float>(qsum1);
    } else {
        q_pk_hi[0] = r4_pack_4_i8(qi[0], qi[4], qi[8], qi[12]);
        q_pk_hi[1] = r4_pack_4_i8(qi[1], qi[5], qi[9], qi[13]);
        q_pk_hi[2] = r4_pack_4_i8(qi[2], qi[6], qi[10], qi[14]);
        q_pk_hi[3] = r4_pack_4_i8(qi[3], qi[7], qi[11], qi[15]);
        q_bias_hi = -1.5f * static_cast<float>(qsum1);
    }
    q_sc_hi = sc1 * attn_scale_log2;

    const float sc2 = (rmax > 1e-10f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const float inv2 = (rmax > 1e-10f) ? (127.0f / rmax) : 0.0f;
    int32_t qsum2 = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = static_cast<int>(rintf(qf[i] * inv2));
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qi[i] = static_cast<int8_t>(v);
        qsum2 += v;
    }
    if constexpr (K_BITS == 4) {
        q_pk_lo[0] = r4_pack_4_i8(qi[0], qi[2], qi[4], qi[6]);
        q_pk_lo[1] = r4_pack_4_i8(qi[1], qi[3], qi[5], qi[7]);
        q_pk_lo[2] = r4_pack_4_i8(qi[8], qi[10], qi[12], qi[14]);
        q_pk_lo[3] = r4_pack_4_i8(qi[9], qi[11], qi[13], qi[15]);
        q_bias_lo = -8.0f * static_cast<float>(qsum2);
    } else {
        q_pk_lo[0] = r4_pack_4_i8(qi[0], qi[4], qi[8], qi[12]);
        q_pk_lo[1] = r4_pack_4_i8(qi[1], qi[5], qi[9], qi[13]);
        q_pk_lo[2] = r4_pack_4_i8(qi[2], qi[6], qi[10], qi[14]);
        q_pk_lo[3] = r4_pack_4_i8(qi[3], qi[7], qi[11], qi[15]);
        q_bias_lo = -1.5f * static_cast<float>(qsum2);
    }
    q_sc_lo = sc2 * attn_scale_log2;
}

// Underflow-aware FP16 online softmax accumulation:
// Scales V weight by R4_PROB_SCALE (16.0f) to keep small attention probabilities in normal FP16
// range, and shifts (acc, l, m) by (-4 bits, -4 bits, +4 log2) whenever l exceeds R4_L_OVERFLOW_THRESH.
template <int N_H2>
__device__ __forceinline__ void r4_online_softmax_update_h2(
    float sc,
    float vs,
    const __half2 vh[N_H2],
    float& m_val,
    float& l_val,
    __half2 acc[N_H2]) {
    if (l_val == 0.0f) {
        m_val = sc;
        l_val = 1.0f;
        const __half2 h_wv = __float2half2_rn(vs * R4_PROB_SCALE);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hmul2(h_wv, vh[i]);
        }
    } else if (sc > m_val) {
        const float diff = fmaxf(m_val - sc, R4_EXP_CLAMP_LOG2);
        const float alpha = r4_fast_exp2f(diff);
        m_val = sc;
        l_val = l_val * alpha + 1.0f;
        const __half2 h_alpha = __float2half2_rn(alpha);
        const __half2 h_wv = __float2half2_rn(vs * R4_PROB_SCALE);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hfma2(h_wv, vh[i], __hmul2(acc[i], h_alpha));
        }
    } else {
        const float diff = fmaxf(sc - m_val, R4_EXP_CLAMP_LOG2);
        const float w_exp = r4_fast_exp2f(diff);
        l_val += w_exp;
        const __half2 h_wv = __float2half2_rn(w_exp * R4_PROB_SCALE * vs);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hfma2(h_wv, vh[i], acc[i]);
        }
    }
    if (l_val > R4_L_OVERFLOW_THRESH) {
        const __half2 h_down = __float2half2_rn(R4_INV_PROB_SCALE);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hmul2(acc[i], h_down);
        }
        l_val *= R4_INV_PROB_SCALE;
        m_val += 4.0f;
    }
}

// Rescales running FP16 accumulator once per 16-token block using the block max.
template <int N_H2>
__device__ __forceinline__ void r4_deferred_softmax_rescale_block16(
    float m_blk,
    float& m_val,
    float& l_val,
    __half2 acc[N_H2]) {
    if (l_val == 0.0f) {
        m_val = m_blk;
    } else if (m_blk > m_val) {
        const float diff = fmaxf(m_val - m_blk, R4_EXP_CLAMP_LOG2);
        const float alpha = r4_fast_exp2f(diff);
        const __half2 h_alpha = __float2half2_rn(alpha);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hmul2(acc[i], h_alpha);
        }
        l_val *= alpha;
        m_val = m_blk;
    }
}

// Accumulates one active token after block-level rescaling (sc <= m_val).
template <int N_H2>
__device__ __forceinline__ void r4_deferred_softmax_accum_token_h2(
    float sc,
    float vs,
    const __half2 vh[N_H2],
    float m_val,
    float& l_val,
    __half2 acc[N_H2]) {
    const float diff = sc - m_val;
    if (diff > R4_VSKIP_LOG2) {
        const float w_exp = r4_fast_exp2f(fmaxf(diff, R4_EXP_CLAMP_LOG2));
        l_val += w_exp;
        const __half2 h_wv = __float2half2_rn(w_exp * R4_PROB_SCALE * vs);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hfma2(h_wv, vh[i], acc[i]);
        }
    }
}

template <int N_H2>
__device__ __forceinline__ void r4_deferred_softmax_overflow_guard_h2(
    float& m_val,
    float& l_val,
    __half2 acc[N_H2]) {
    if (l_val > R4_L_OVERFLOW_THRESH) {
        const __half2 h_down = __float2half2_rn(R4_INV_PROB_SCALE);
        #pragma unroll
        for (int i = 0; i < N_H2; ++i) {
            acc[i] = __hmul2(acc[i], h_down);
        }
        l_val *= R4_INV_PROB_SCALE;
        m_val += 4.0f;
    }
}

// Builds a 16-bit per-token active mask where max_g(s[g, t] - m_new[g]) > R4_VSKIP_LOG2 (-11.5 * log2(e)).
template <int G_TILE>
__device__ __forceinline__ uint32_t r4_ballot_vskip_mask16(
    const float s_blk[G_TILE][16],
    const float m_new[G_TILE],
    int g_cnt,
    int valid_toks,
    int lane) {
    bool tok_active = false;
    if (lane < valid_toks && lane < 16) {
        float max_diff = -1e30f;
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g < g_cnt) {
                max_diff = fmaxf(max_diff, s_blk[g][lane] - m_new[g]);
            }
        }
        tok_active = (max_diff > R4_VSKIP_LOG2);
    }
    return __ballot_sync(0xFFFFFFFFu, tok_active) & 0xFFFFu;
}

// Consumes one 16-token half of an R4KVPage32 with block-deferred rescaling and per-token V-skip.
template <int G_TILE, int V_BITS>
__device__ __forceinline__ void r4kv_page32_decode_block16_step(
    const R4KVPage32* __restrict__ pages,
    int64_t page_idx,
    int tok_base_in_page,
    int valid_toks,
    int g_cnt,
    int blk16,
    int sc_grp,
    int lane,
    const float s_blk[G_TILE][16],
    float m_p[G_TILE],
    float l_p[G_TILE],
    __half2 acc[G_TILE][8]) {
    if (valid_toks <= 0) return;
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g < g_cnt) {
            float m_blk = s_blk[g][0];
            #pragma unroll
            for (int t = 1; t < 16; ++t) {
                if (t < valid_toks) {
                    m_blk = fmaxf(m_blk, s_blk[g][t]);
                }
            }
            r4_deferred_softmax_rescale_block16<8>(m_blk, m_p[g], l_p[g], acc[g]);
        }
    }

    uint32_t v_mask = r4_ballot_vskip_mask16<G_TILE>(s_blk, m_p, g_cnt, valid_toks, lane);
    #pragma unroll 1
    while (v_mask != 0u) {
        const int t = __ffs(static_cast<int>(v_mask)) - 1;
        v_mask &= (v_mask - 1u);
        const int tok_in_page = tok_base_in_page + t;
        const uint4 v4 = r4_page32_load_v_u4(pages, page_idx, tok_in_page, blk16 >> 1);
        const uint2 vw = ((blk16 & 1) == 0) ? make_uint2(v4.x, v4.y) : make_uint2(v4.z, v4.w);
        const uint16_t vs_raw = pages[page_idx].v_scales[tok_in_page * R4KVPage32::SCALE_GROUPS + sc_grp];
        const float vs = __half2float(*reinterpret_cast<const __half*>(&vs_raw));
        __half2 vh[8];
        r4_unpack_16_h2_word_perm<V_BITS>(vw, vh);
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g < g_cnt) {
                r4_deferred_softmax_accum_token_h2<8>(s_blk[g][t], vs, vh, m_p[g], l_p[g], acc[g]);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g < g_cnt) {
            r4_deferred_softmax_overflow_guard_h2<8>(m_p[g], l_p[g], acc[g]);
        }
    }
}

__device__ __forceinline__ void r4_write_partial_from_sh_acc(
    const __half* __restrict__ sh_acc,
    const float* __restrict__ sh_w,
    void* __restrict__ partial_out,
    int64_t slot,
    int dim,
    int n_toks,
    int tid,
    int partial_is_fp16) {
    const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
    const int n_q4 = dim >> 2;
    if (partial_is_fp16) {
        __half* dst_h = reinterpret_cast<__half*>(partial_out) + slot * dim;
        for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int gg = 0; gg < n_toks; ++gg) {
                const float w = sh_w[gg];
                const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                o0 = fmaf(f0.x, w, o0);
                o1 = fmaf(f0.y, w, o1);
                o2 = fmaf(f1.x, w, o2);
                o3 = fmaf(f1.y, w, o3);
            }
            const __half2 p0 = __floats2half2_rn(o0, o1);
            const __half2 p1 = __floats2half2_rn(o2, o3);
            reinterpret_cast<uint2*>(dst_h)[d4] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&p0),
                *reinterpret_cast<const uint32_t*>(&p1));
        }
    } else {
        float* dst_f = reinterpret_cast<float*>(partial_out) + slot * dim;
        for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int gg = 0; gg < n_toks; ++gg) {
                const float w = sh_w[gg];
                const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                o0 = fmaf(f0.x, w, o0);
                o1 = fmaf(f0.y, w, o1);
                o2 = fmaf(f1.x, w, o2);
                o3 = fmaf(f1.y, w, o3);
            }
            reinterpret_cast<float4*>(dst_f)[d4] = make_float4(o0, o1, o2, o3);
        }
    }
}

__device__ __forceinline__ void r4_zero_partial(
    void* __restrict__ partial_out,
    int64_t slot,
    int dim,
    int tid,
    int partial_is_fp16) {
    const int n_q4 = dim >> 2;
    if (partial_is_fp16) {
        __half* dst_h = reinterpret_cast<__half*>(partial_out) + slot * dim;
        for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
            reinterpret_cast<uint2*>(dst_h)[d4] = make_uint2(0u, 0u);
        }
    } else {
        float* dst_f = reinterpret_cast<float*>(partial_out) + slot * dim;
        for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
            reinterpret_cast<float4*>(dst_f)[d4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Deterministic CTA-wide merge of normalized FP16/FP32 partials across [0..eff_splits-1].
// Uses ld.global.cg so single-launch last-split merges read coherent L2 lines and never hit stale L1.
template <int FIXED_DIM = 0>
__device__ __forceinline__ void r4_cta_merge_head(
    const void* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int partial_is_fp16,
    float* __restrict__ sh_w,
    float* __restrict__ sh_out,
    int b,
    int qh,
    int64_t q_slot,
    int split_stride,
    int eff_splits,
    int dim_arg,
    int tid,
    int n_threads,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int o_sub64,
    int skip_o_fwht,
    int64_t out_slot_override = -1,
    int64_t gate_extra_off = 0) {
    const int dim = (FIXED_DIM > 0) ? FIXED_DIM : dim_arg;
    const float* m_ptr = partial_m + q_slot * split_stride;
    const float* l_ptr = partial_l + q_slot * split_stride;

    if (tid < 32) {
        float m_tot = -1e30f;
        for (int s = tid; s < eff_splits; s += 32) {
            const float ls = r4_ldcg_f32(l_ptr + s);
            if (ls > 0.0f) {
                const float ms = r4_ldcg_f32(m_ptr + s);
                m_tot = fmaxf(m_tot, ms);
            }
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            m_tot = fmaxf(m_tot, __shfl_xor_sync(0xFFFFFFFFu, m_tot, delta));
        }
        float l_tot = 0.0f;
        for (int s = tid; s < eff_splits; s += 32) {
            const float ls = r4_ldcg_f32(l_ptr + s);
            float ws = 0.0f;
            if (ls > 0.0f) {
                const float ms = r4_ldcg_f32(m_ptr + s);
                ws = ls * r4_fast_exp2f(ms - m_tot);
            }
            sh_w[s] = ws;
            l_tot += ws;
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, delta);
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1e-12f)) : 0.0f;
        for (int s = tid; s < eff_splits; s += 32) {
            sh_w[s] *= inv_l;
        }
    }
    __syncthreads();

    if (partial_is_fp16) {
        const __half* p_base_h =
            reinterpret_cast<const __half*>(partial_out) + q_slot * split_stride * dim;
        if (dim == 512) {
            for (int d4 = tid; d4 < 128; d4 += n_threads) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int s = 0; s < eff_splits; ++s) {
                    const float ws = sh_w[s];
                    if (ws == 0.0f) continue;
                    const uint2 raw = r4_ldcg_u2(
                        reinterpret_cast<const uint2*>(p_base_h + static_cast<int64_t>(s) * 512) + d4);
                    const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
                    const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
                    a0 = fmaf(f0.x, ws, a0);
                    a1 = fmaf(f0.y, ws, a1);
                    a2 = fmaf(f1.x, ws, a2);
                    a3 = fmaf(f1.y, ws, a3);
                }
                reinterpret_cast<float4*>(sh_out)[d4] = make_float4(a0, a1, a2, a3);
            }
        } else {
            const int half_dim = dim >> 1;
            for (int d2 = tid; d2 < half_dim; d2 += n_threads) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int s = 0; s < eff_splits; ++s) {
                    const float ws = sh_w[s];
                    if (ws == 0.0f) continue;
                    const uint32_t raw = r4_ldcg_u32(
                        reinterpret_cast<const uint32_t*>(p_base_h + static_cast<int64_t>(s) * dim) + d2);
                    const float2 f0 = __half22float2(r4_u32_to_h2(raw));
                    a0 = fmaf(f0.x, ws, a0);
                    a1 = fmaf(f0.y, ws, a1);
                }
                reinterpret_cast<float2*>(sh_out)[d2] = make_float2(a0, a1);
            }
        }
    } else {
        const float* p_base_f =
            reinterpret_cast<const float*>(partial_out) + q_slot * split_stride * dim;
        if (dim == 512) {
            for (int d4 = tid; d4 < 128; d4 += n_threads) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int s = 0; s < eff_splits; ++s) {
                    const float ws = sh_w[s];
                    if (ws == 0.0f) continue;
                    const float4 raw = r4_ldcg_f4(
                        reinterpret_cast<const float4*>(p_base_f + static_cast<int64_t>(s) * 512) + d4);
                    a0 = fmaf(raw.x, ws, a0);
                    a1 = fmaf(raw.y, ws, a1);
                    a2 = fmaf(raw.z, ws, a2);
                    a3 = fmaf(raw.w, ws, a3);
                }
                reinterpret_cast<float4*>(sh_out)[d4] = make_float4(a0, a1, a2, a3);
            }
        } else {
            const int half_dim = dim >> 1;
            for (int d2 = tid; d2 < half_dim; d2 += n_threads) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int s = 0; s < eff_splits; ++s) {
                    const float ws = sh_w[s];
                    if (ws == 0.0f) continue;
                    const float2 raw = r4_ldcg_f2(
                        reinterpret_cast<const float2*>(p_base_f + static_cast<int64_t>(s) * dim) + d2);
                    a0 = fmaf(raw.x, ws, a0);
                    a1 = fmaf(raw.y, ws, a1);
                }
                reinterpret_cast<float2*>(sh_out)[d2] = make_float2(a0, a1);
            }
        }
    }
    __syncthreads();

    const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
    const int64_t eff_out_slot = (out_slot_override >= 0) ? out_slot_override : q_slot;
    const int64_t gate_head_elem_off =
        static_cast<int64_t>(b) * gate_b_stride +
        static_cast<int64_t>(qh) * gate_h_stride +
        gate_extra_off;
    r4_warp_fwht_finish(
        sh_out, dim, tid,
        (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * dim) : nullptr,
        attn_gate, gate_head_elem_off, gate_dtype,
        (out_final != nullptr) ? (out_final + eff_out_slot * dim) : nullptr,
        (out_i8 != nullptr) ? (out_i8 + eff_out_slot * dim) : nullptr,
        (out_sc != nullptr) ? (out_sc + eff_out_slot * sc_per_head) : nullptr,
        o_sub64, skip_o_fwht);
    __syncthreads();
}

template <int K_BITS, int V_BITS, int G_TILE, bool HAS_CARRIER = false, bool DUAL_RES_Q = false, bool Q_IN_SMEM = (G_TILE >= 5)>
__global__ void __launch_bounds__(R4_ATTN_THREADS, (G_TILE >= 8) ? 2 : ((G_TILE <= 4 && !HAS_CARRIER && !DUAL_RES_Q) ? 6 : 4))
r4kv_decode_attn_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ seq_len_ptr,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    const float* __restrict__ carrier_bk,
    const float* __restrict__ rope_inv_freq,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float attn_scale_log2,
    int o_sub64,
    int skip_o_fwht,
    int partial_is_fp16,
    int single_launch_merge,
    int min_tok_per_split) {
    const int gx = static_cast<int>(blockIdx.x);
    const int kvh = gx / n_g_tiles;
    const int g_tile_id = gx - kvh * n_g_tiles;
    const int g_base = g_tile_id * G_TILE;
    int g_cnt = gqa_ratio - g_base;
    if (g_cnt > G_TILE) g_cnt = G_TILE;

    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    // 16 elements per thread: 4 lanes/tok (D=64), 8 (D=128), 16 (D=256), 32 (D=512).
    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;  // 32 / 16 / 8 / 4
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 1;  // 2 blocks of 16 = 32 elements per scale group

    const int64_t raw_seq = seq_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int eff_seq = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    int eff_splits = 1;
    if (num_splits > 1 && eff_seq > 0) {
        const int min_tok = (min_tok_per_split > 0) ? min_tok_per_split : ((dim >= 256) ? 128 : 256);
        eff_splits = (eff_seq + min_tok - 1) / min_tok;
        if (eff_splits > num_splits) eff_splits = num_splits;
        if (eff_splits < 1) eff_splits = 1;
    }
    if (split_id >= eff_splits) {
        r4_trigger_pdl();
        return;
    }

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * split_id) / eff_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * (split_id + 1)) / eff_splits);

    __shared__ __align__(16) __half sh_acc[R4_ATTN_THREADS * 16];  // 4 KB
    __shared__ float sh_w[R4_MERGE_MAX_SPLITS];                    // 2 KB (reused for stage-1 and merge)
    __shared__ __align__(16) float sh_out[512];                    // 2 KB (reused for !q_is_rotated and merge)
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ int sh_is_last;
    __shared__ __align__(16) uint4 sh_q_pk[Q_IN_SMEM ? G_TILE : 1][Q_IN_SMEM ? 32 : 1];
    __shared__ __align__(8) float2 sh_q_sb[Q_IN_SMEM ? G_TILE : 1][Q_IN_SMEM ? 32 : 1];
    __shared__ float2 sh_carrier_cs[HAS_CARRIER ? (G_TILE * 256) : 1];
    __shared__ float2 sh_step_cs[HAS_CARRIER ? 256 : 1];

    if (t_start < t_end) {
        __half2 acc[G_TILE][8];
        float m_p[G_TILE];
        float l_p[G_TILE];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < G_TILE; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = h_zero;
        }

        // SM120 Register Recycling scope: Q quant regs and carrier phasors expire before merge.
        {
            const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
            const uint8_t* kp_head = k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * k_bpt;
            const __half* ks_head = k_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;
            const uint8_t* vp_head = v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * v_bpt;
            const __half* vs_head = v_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;

            uint32_t q_pk[Q_IN_SMEM ? 1 : G_TILE][4];
            float q_sc[Q_IN_SMEM ? 1 : G_TILE];
            float q_bias[Q_IN_SMEM ? 1 : G_TILE];
            uint32_t q_pk_lo[DUAL_RES_Q ? G_TILE : 1][4];
            float q_sc_lo[DUAL_RES_Q ? G_TILE : 1];
            float q_bias_lo[DUAL_RES_Q ? G_TILE : 1];

            if constexpr (Q_IN_SMEM) {
                if (q_is_rotated) {
                    if (tid < lanes_per_tok) {
                        #pragma unroll
                        for (int p = 0; p < G_TILE; ++p) {
                            if (p < g_cnt) {
                                const int64_t q_slot =
                                    static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                                const float4* qp4 = reinterpret_cast<const float4*>(q_in + q_slot * dim + blk * 16);
                                uint32_t pk_tmp[4];
                                float sc_tmp, bias_tmp;
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                                sh_q_pk[p][blk] = make_uint4(pk_tmp[0], pk_tmp[1], pk_tmp[2], pk_tmp[3]);
                                sh_q_sb[p][blk] = make_float2(sc_tmp, bias_tmp);
                            } else {
                                sh_q_pk[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                                sh_q_sb[p][blk] = make_float2(0.0f, 0.0f);
                            }
                        }
                    }
                    __syncthreads();
                } else {
                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        if (p < g_cnt) {
                            const int64_t q_slot =
                                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                            const float* src_q = q_in + q_slot * dim;
                            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                                sh_out[d] = src_q[d];
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            if (tid < lanes_per_tok) {
                                const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                                uint32_t pk_tmp[4];
                                float sc_tmp, bias_tmp;
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                                sh_q_pk[p][blk] = make_uint4(pk_tmp[0], pk_tmp[1], pk_tmp[2], pk_tmp[3]);
                                sh_q_sb[p][blk] = make_float2(sc_tmp, bias_tmp);
                            }
                            __syncthreads();
                        } else if (tid < lanes_per_tok) {
                            sh_q_pk[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                            sh_q_sb[p][blk] = make_float2(0.0f, 0.0f);
                        }
                    }
                    __syncthreads();
                }
            } else if constexpr (HAS_CARRIER) {
                for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                    const double d_ang =
                        static_cast<double>(n_toks) * static_cast<double>(rope_inv_freq[j]);
                    sh_step_cs[j] = make_float2(
                        static_cast<float>(cos(d_ang)), static_cast<float>(sin(d_ang)));
                }
                const float* bk_h = carrier_bk + static_cast<int64_t>(kvh) * carrier_head_dim;
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float* src_q = q_in + q_slot * dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_out[d] = src_q[d];
                        }
                        __syncthreads();
                        if (q_is_rotated) {
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                                const float q0 = sh_out[j];
                                const float q1 = sh_out[j + rope_half];
                                const float b0 = bk_h[j];
                                const float b1 = bk_h[j + rope_half];
                                const float cj = fmaf(q0, b0, q1 * b1) * attn_scale_log2;
                                const float sj = fmaf(q1, b0, -q0 * b1) * attn_scale_log2;
                                sh_carrier_cs[p * rope_half + j] = make_float2(cj, sj);
                            }
                            __syncthreads();
                        } else {
                            for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                                const float q0 = sh_out[j];
                                const float q1 = sh_out[j + rope_half];
                                const float b0 = bk_h[j];
                                const float b1 = bk_h[j + rope_half];
                                const float cj = fmaf(q0, b0, q1 * b1) * attn_scale_log2;
                                const float sj = fmaf(q1, b0, -q0 * b1) * attn_scale_log2;
                                sh_carrier_cs[p * rope_half + j] = make_float2(cj, sj);
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                            if (p + 1 < g_cnt) {
                                __syncthreads();
                            }
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                        if constexpr (DUAL_RES_Q) {
                            q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                            q_sc_lo[p] = 0.0f;
                            q_bias_lo[p] = 0.0f;
                        }
                    }
                }
            } else if (q_is_rotated) {
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float4* qp4 = reinterpret_cast<const float4*>(q_in + q_slot * dim + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                        if constexpr (DUAL_RES_Q) {
                            q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                            q_sc_lo[p] = 0.0f;
                            q_bias_lo[p] = 0.0f;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float* src_q = q_in + q_slot * dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_out[d] = src_q[d];
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_out, dim, lane);
                        }
                        __syncthreads();
                        const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                        if (p + 1 < g_cnt) {
                            __syncthreads();
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                        if constexpr (DUAL_RES_Q) {
                            q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                            q_sc_lo[p] = 0.0f;
                            q_bias_lo[p] = 0.0f;
                        }
                    }
                }
            }

            // CarrierKV register-only complex phasors (compile-time unrolled k=0..7 => STACK==0).
            float cos_cur[HAS_CARRIER ? 8 : 1];
            float sin_cur[HAS_CARRIER ? 8 : 1];
            int carrier_step = 0;
            if constexpr (HAS_CARRIER) {
                const double t0_d = static_cast<double>(t_start + grp);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = blk + k * lanes_per_tok;
                    if (j < rope_half) {
                        const double ang = t0_d * static_cast<double>(rope_inv_freq[j]);
                        cos_cur[k] = static_cast<float>(cos(ang));
                        sin_cur[k] = static_cast<float>(sin(ang));
                    } else {
                        cos_cur[k] = 1.0f;
                        sin_cur[k] = 0.0f;
                    }
                }
            }

            // Prologue: issue first token group's K load (t0).
            int t0 = t_start + grp;
            bool active0 = (t0 < t_end);
            uint2 kw0 = make_uint2(0u, 0u);
            __half ks0_h = __float2half(0.0f);
            if (active0) {
                ks0_h = ks_head[static_cast<int64_t>(t0) * n_groups + sc_grp];
                if constexpr (K_BITS == 4) {
                    kw0 = r4_ldg_u2(
                        reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t0) * k_bpt) + blk);
                } else {
                    kw0.x = r4_ldg_u32(
                        reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t0) * k_bpt) + blk);
                }
            }

            // 2-stage decoupled K/V pipeline (unrolled by 2: t0, t1):
            //   K(t1) load overlaps K(t0) dp4a -> conditional V(t0) load overlaps K(t1) dp4a ->
            //   conditional V(t1) + K(t2) loads overlap V(t0) lop3 + __hfma2 -> consume V(t1).
            // Prevent nvcc sm_120 auto-unroller from truncating 64-bit KV pointer offsets.
            #pragma unroll 1
            for (int t_base = t_start; t_base < t_end; t_base += 2 * n_toks) {
                const int t_v0 = t0;
                const bool active_v0 = active0;
                const int t_v1 = t_v0 + n_toks;
                const bool has_t1 = (t_base + n_toks) < t_end;
                const bool active_v1 = (t_v1 < t_end);

                // Pre-issue K(t1) so it overlaps K(t0) compute.
                uint2 kw1 = make_uint2(0u, 0u);
                __half ks1_h = __float2half(0.0f);
                if (active_v1) {
                    ks1_h = ks_head[static_cast<int64_t>(t_v1) * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw1 = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t_v1) * k_bpt) + blk);
                    } else {
                        kw1.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_v1) * k_bpt) + blk);
                    }
                }

                // Stage A: Compute K(t0) scores and head_mask0.
                float score0[G_TILE];
                uint32_t head_mask0 = 0u;
                {
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    float ks = 0.0f;
                    if (active_v0) {
                        ks = __half2float(ks0_h);
                        if constexpr (K_BITS == 4) {
                            k0 = kw0.x & 0x0F0F0F0Fu;
                            k1 = (kw0.x >> 4) & 0x0F0F0F0Fu;
                            k2 = kw0.y & 0x0F0F0F0Fu;
                            k3 = (kw0.y >> 4) & 0x0F0F0F0Fu;
                        } else {
                            const uint32_t kw = kw0.x;
                            k0 = kw & 0x03030303u;
                            k1 = (kw >> 2) & 0x03030303u;
                            k2 = (kw >> 4) & 0x03030303u;
                            k3 = (kw >> 6) & 0x03030303u;
                        }
                    }

                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        float dot = 0.0f;
                        if (active_v0 && p < g_cnt) {
                            int32_t idot;
                            if constexpr (Q_IN_SMEM) {
                                const uint4 qpk = sh_q_pk[p][blk];
                                const float2 qsb = sh_q_sb[p][blk];
                                idot = r4_dp4a_u8s8(k0, qpk.x, 0);
                                idot = r4_dp4a_u8s8(k1, qpk.y, idot);
                                idot = r4_dp4a_u8s8(k2, qpk.z, idot);
                                idot = r4_dp4a_u8s8(k3, qpk.w, idot);
                                dot = (static_cast<float>(idot) + qsb.y) * qsb.x;
                            } else {
                                idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                                idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                                dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p];
                                if constexpr (DUAL_RES_Q) {
                                    int32_t idot_lo = r4_dp4a_u8s8(k0, q_pk_lo[p][0], 0);
                                    idot_lo = r4_dp4a_u8s8(k1, q_pk_lo[p][1], idot_lo);
                                    idot_lo = r4_dp4a_u8s8(k2, q_pk_lo[p][2], idot_lo);
                                    idot_lo = r4_dp4a_u8s8(k3, q_pk_lo[p][3], idot_lo);
                                    dot = fmaf(static_cast<float>(idot_lo) + q_bias_lo[p], q_sc_lo[p], dot);
                                }
                            }
                            dot *= ks;
                            if constexpr (HAS_CARRIER) {
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    const int j = blk + k * lanes_per_tok;
                                    if (j >= rope_half) break;
                                    const float2 cs = sh_carrier_cs[p * rope_half + j];
                                    dot = fmaf(cs.x, cos_cur[k], fmaf(cs.y, sin_cur[k], dot));
                                }
                            }
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                        if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                        if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                        score0[p] = dot;
                        if (active_v0 && p < g_cnt) {
                            if (l_p[p] == 0.0f || (dot - m_p[p]) >= R4_VSKIP_LOG2) {
                                head_mask0 |= (1u << p);
                            }
                        }
                    }

                    if constexpr (HAS_CARRIER) {
                        ++carrier_step;
                        const bool do_renorm = ((carrier_step & 63) == 0);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int j = blk + k * lanes_per_tok;
                            if (j >= rope_half) break;
                            const float2 st = sh_step_cs[j];
                            const float c0 = cos_cur[k];
                            const float s0 = sin_cur[k];
                            float nc = fmaf(c0, st.x, -s0 * st.y);
                            float ns = fmaf(s0, st.x,  c0 * st.y);
                            if (do_renorm) {
                                const float inv_n = rsqrtf(fmaf(nc, nc, ns * ns));
                                nc *= inv_n;
                                ns *= inv_n;
                            }
                            cos_cur[k] = nc;
                            sin_cur[k] = ns;
                        }
                    }
                }

                // Stage B: Conditionally issue V(t0) load (preserving R4_VSKIP_LOG2!).
                const bool any_v0 = __any_sync(0xFFFFFFFFu, head_mask0 != 0u);
                uint2 vw0 = make_uint2(0u, 0u);
                __half vs0_h = __float2half(0.0f);
                if (any_v0 && head_mask0 != 0u) {
                    vs0_h = vs_head[static_cast<int64_t>(t_v0) * n_groups + sc_grp];
                    if constexpr (V_BITS == 4) {
                        vw0 = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(vp_head + static_cast<int64_t>(t_v0) * v_bpt) + blk);
                    } else {
                        vw0.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(vp_head + static_cast<int64_t>(t_v0) * v_bpt) + blk);
                    }
                }

                // Stage C: Compute K(t1) scores & head_mask1 while V(t0) load is in flight!
                float score1[G_TILE];
                uint32_t head_mask1 = 0u;
                if (has_t1) {
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    float ks = 0.0f;
                    if (active_v1) {
                        ks = __half2float(ks1_h);
                        if constexpr (K_BITS == 4) {
                            k0 = kw1.x & 0x0F0F0F0Fu;
                            k1 = (kw1.x >> 4) & 0x0F0F0F0Fu;
                            k2 = kw1.y & 0x0F0F0F0Fu;
                            k3 = (kw1.y >> 4) & 0x0F0F0F0Fu;
                        } else {
                            const uint32_t kw = kw1.x;
                            k0 = kw & 0x03030303u;
                            k1 = (kw >> 2) & 0x03030303u;
                            k2 = (kw >> 4) & 0x03030303u;
                            k3 = (kw >> 6) & 0x03030303u;
                        }
                    }

                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        float dot = 0.0f;
                        if (active_v1 && p < g_cnt) {
                            int32_t idot;
                            if constexpr (Q_IN_SMEM) {
                                const uint4 qpk = sh_q_pk[p][blk];
                                const float2 qsb = sh_q_sb[p][blk];
                                idot = r4_dp4a_u8s8(k0, qpk.x, 0);
                                idot = r4_dp4a_u8s8(k1, qpk.y, idot);
                                idot = r4_dp4a_u8s8(k2, qpk.z, idot);
                                idot = r4_dp4a_u8s8(k3, qpk.w, idot);
                                dot = (static_cast<float>(idot) + qsb.y) * qsb.x;
                            } else {
                                idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                                idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                                dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p];
                                if constexpr (DUAL_RES_Q) {
                                    int32_t idot_lo = r4_dp4a_u8s8(k0, q_pk_lo[p][0], 0);
                                    idot_lo = r4_dp4a_u8s8(k1, q_pk_lo[p][1], idot_lo);
                                    idot_lo = r4_dp4a_u8s8(k2, q_pk_lo[p][2], idot_lo);
                                    idot_lo = r4_dp4a_u8s8(k3, q_pk_lo[p][3], idot_lo);
                                    dot = fmaf(static_cast<float>(idot_lo) + q_bias_lo[p], q_sc_lo[p], dot);
                                }
                            }
                            dot *= ks;
                            if constexpr (HAS_CARRIER) {
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    const int j = blk + k * lanes_per_tok;
                                    if (j >= rope_half) break;
                                    const float2 cs = sh_carrier_cs[p * rope_half + j];
                                    dot = fmaf(cs.x, cos_cur[k], fmaf(cs.y, sin_cur[k], dot));
                                }
                            }
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                        if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                        if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                        score1[p] = dot;
                        if (active_v1 && p < g_cnt) {
                            float m_ref = m_p[p];
                            bool has_ref = (l_p[p] > 0.0f);
                            if ((head_mask0 & (1u << p)) != 0u) {
                                m_ref = has_ref ? fmaxf(m_ref, score0[p]) : score0[p];
                                has_ref = true;
                            }
                            if (!has_ref || (dot - m_ref) >= R4_VSKIP_LOG2) {
                                head_mask1 |= (1u << p);
                            }
                        }
                    }

                    if constexpr (HAS_CARRIER) {
                        ++carrier_step;
                        const bool do_renorm = ((carrier_step & 63) == 0);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int j = blk + k * lanes_per_tok;
                            if (j >= rope_half) break;
                            const float2 st = sh_step_cs[j];
                            const float c0 = cos_cur[k];
                            const float s0 = sin_cur[k];
                            float nc = fmaf(c0, st.x, -s0 * st.y);
                            float ns = fmaf(s0, st.x,  c0 * st.y);
                            if (do_renorm) {
                                const float inv_n = rsqrtf(fmaf(nc, nc, ns * ns));
                                nc *= inv_n;
                                ns *= inv_n;
                            }
                            cos_cur[k] = nc;
                            sin_cur[k] = ns;
                        }
                    }
                }

                // Stage D: Conditionally issue V(t1) load and pre-issue next K(t2) ahead of V(t0) consume.
                const bool any_v1 = has_t1 && __any_sync(0xFFFFFFFFu, head_mask1 != 0u);
                uint2 vw1 = make_uint2(0u, 0u);
                __half vs1_h = __float2half(0.0f);
                if (any_v1 && head_mask1 != 0u) {
                    vs1_h = vs_head[static_cast<int64_t>(t_v1) * n_groups + sc_grp];
                    if constexpr (V_BITS == 4) {
                        vw1 = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(vp_head + static_cast<int64_t>(t_v1) * v_bpt) + blk);
                    } else {
                        vw1.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(vp_head + static_cast<int64_t>(t_v1) * v_bpt) + blk);
                    }
                }

                t0 = t_v1 + n_toks;
                active0 = (t0 < t_end);
                if (active0) {
                    ks0_h = ks_head[static_cast<int64_t>(t0) * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw0 = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t0) * k_bpt) + blk);
                    } else {
                        kw0.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t0) * k_bpt) + blk);
                    }
                }

                // Stage E: Consume V(t0) with lop3.b32 unpack + __hfma2 (hides V(t1) and K(t2) loads).
                if (any_v0 && head_mask0 != 0u) {
                    const float vs = __half2float(vs0_h);
                    __half2 vh[8];
                    r4_unpack_16_h2_word_perm<V_BITS>(vw0, vh);
                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        if ((head_mask0 & (1u << p)) != 0u) {
                            r4_online_softmax_update_h2<8>(
                                score0[p], vs, vh, m_p[p], l_p[p], acc[p]);
                        }
                    }
                }

                // Stage F: Consume V(t1) with lop3.b32 unpack + __hfma2.
                if (any_v1 && head_mask1 != 0u) {
                    const float vs = __half2float(vs1_h);
                    __half2 vh[8];
                    r4_unpack_16_h2_word_perm<V_BITS>(vw1, vh);
                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        if ((head_mask1 & (1u << p)) != 0u) {
                            r4_online_softmax_update_h2<8>(
                                score1[p], vs, vh, m_p[p], l_p[p], acc[p]);
                        }
                    }
                }
            }
        }

        // Intra-CTA merge across n_toks groups (unrolled over G_TILE to keep acc/m_p/l_p in registers).
        #pragma unroll
        for (int g_loc = 0; g_loc < G_TILE; ++g_loc) {
            if (g_loc >= g_cnt) break;
            const int qh = kvh * gqa_ratio + g_base + g_loc;
            const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
            if (blk == 0) {
                sh_m[grp] = m_p[g_loc];
                sh_l[grp] = l_p[g_loc];
            }
            __half2* dst_sh = reinterpret_cast<__half2*>(sh_acc + grp * dim + blk * 16);
            if constexpr (V_BITS == 4) {
                // De-permute lop3.b32 accumulator layout once at loop exit (bit-exact).
                dst_sh[0] = __lows2half2(acc[g_loc][0], acc[g_loc][1]);
                dst_sh[1] = __lows2half2(acc[g_loc][2], acc[g_loc][3]);
                dst_sh[2] = __highs2half2(acc[g_loc][0], acc[g_loc][1]);
                dst_sh[3] = __highs2half2(acc[g_loc][2], acc[g_loc][3]);
                dst_sh[4] = __lows2half2(acc[g_loc][4], acc[g_loc][5]);
                dst_sh[5] = __lows2half2(acc[g_loc][6], acc[g_loc][7]);
                dst_sh[6] = __highs2half2(acc[g_loc][4], acc[g_loc][5]);
                dst_sh[7] = __highs2half2(acc[g_loc][6], acc[g_loc][7]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_sh[i] = acc[g_loc][i];
                }
            }
            __syncthreads();

            if (tid < 32) {
                const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
                const float my_m = has_g ? sh_m[tid] : -1e30f;
                const float my_l = has_g ? sh_l[tid] : 0.0f;
                float m_blk = my_m;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
                }
                const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
                float l_blk = my_l * my_w;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
                }
                // Undo R4_PROB_SCALE in FP32 while normalizing split partial by l_blk.
                const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE / fmaxf(l_blk, 1e-12f)) : 0.0f;
                if (tid < n_toks) sh_w[tid] = my_w * inv_l;
                if (eff_splits > 1 && tid == 0) {
                    const int64_t slot = q_slot * num_splits + split_id;
                    partial_m[slot] = m_blk;
                    partial_l[slot] = l_blk;
                }
            }
            __syncthreads();

            if (eff_splits == 1) {
                const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
                const int n_q4 = dim >> 2;
                for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    for (int gg = 0; gg < n_toks; ++gg) {
                        const float w = sh_w[gg];
                        const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                        const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                        const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                        o0 = fmaf(f0.x, w, o0);
                        o1 = fmaf(f0.y, w, o1);
                        o2 = fmaf(f1.x, w, o2);
                        o3 = fmaf(f1.y, w, o3);
                    }
                    reinterpret_cast<float4*>(sh_out)[d4] = make_float4(o0, o1, o2, o3);
                }
                __syncthreads();
                const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
                const int64_t gate_head_elem_off =
                    static_cast<int64_t>(b) * gate_b_stride +
                    static_cast<int64_t>(qh) * gate_h_stride;
                r4_warp_fwht_finish(
                    sh_out, dim, tid,
                    (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * dim) : nullptr,
                    attn_gate, gate_head_elem_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + q_slot * dim) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + q_slot * dim) : nullptr,
                    (out_sc != nullptr) ? (out_sc + q_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
                if (g_loc + 1 < g_cnt) {
                    __syncthreads();
                }
                continue;
            }

            const int64_t slot = q_slot * num_splits + split_id;
            r4_write_partial_from_sh_acc(
                sh_acc, sh_w, partial_out, slot, dim, n_toks, tid, partial_is_fp16);
            if (g_loc + 1 < g_cnt) {
                __syncthreads();
            }
        }
    } else {
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t q_slot =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            if (eff_splits == 1) {
                if (out_i8 != nullptr) {
                    int8_t* dst8 = out_i8 + q_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst8[d] = 0;
                    const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
                    if (tid < sc_per_head) out_sc[q_slot * sc_per_head + tid] = 1.0f;
                } else {
                    float* dst = out_final + q_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
                }
                continue;
            }
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, dim, tid, partial_is_fp16);
        }
    }

    // All KV-loop registers are now out of scope.
    if (eff_splits <= 1 || !single_launch_merge) {
        __syncthreads();
        r4_trigger_pdl();
        return;
    }

    // Every thread fences its global partial writes to L2 before CTA barrier and atomic counter increment.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int tile_slot = b * (n_kv_heads * n_g_tiles) + gx;
        const int prev = atomicAdd(&g_r4kv_split_done[tile_slot], 1);
        const int is_last = (prev == eff_splits - 1) ? 1 : 0;
        if (is_last) {
            atomicExch(&g_r4kv_split_done[tile_slot], 0);
        }
        sh_is_last = is_last;
    }
    __syncthreads();
    if (!sh_is_last) {
        r4_trigger_pdl();
        return;
    }

    for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
        const int qh = kvh * gqa_ratio + g_base + g_loc;
        const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
        r4_cta_merge_head<0>(
            partial_out, partial_m, partial_l, partial_is_fp16,
            sh_w, sh_out,
            b, qh, q_slot, num_splits, eff_splits, dim, tid, R4_ATTN_THREADS,
            out_final, o_signs, out_i8, out_sc,
            attn_gate, gate_dtype, gate_b_stride, gate_h_stride,
            o_sub64, skip_o_fwht);
    }
    __syncthreads();
    r4_trigger_pdl();
}

// Specialized 8-element/thread decode kernel for high-GQA D=512 (G_TILE=8, CROSS_WARP=true)
// and D=256 (G_TILE=6 or 8, CROSS_WARP=false). Keeps acc[G_TILE][4] + q_pk[G_TILE][2] zero-spill.
template <int K_BITS, int V_BITS, int G_TILE, bool CROSS_WARP>
__global__ void __launch_bounds__(R4_ATTN_THREADS, 4)
r4kv_decode_attn_8e_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ seq_len_ptr,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float attn_scale_log2,
    int o_sub64,
    int skip_o_fwht,
    int partial_is_fp16,
    int single_launch_merge,
    int min_tok_per_split) {
    constexpr int DIM = CROSS_WARP ? 512 : 256;
    constexpr int LANES_PER_TOK = DIM >> 3;          // 64 (2 warps) for D=512, 32 (1 warp) for D=256
    constexpr int N_TOKS = R4_ATTN_THREADS / LANES_PER_TOK;  // 2 for D=512, 4 for D=256

    const int gx = static_cast<int>(blockIdx.x);
    const int kvh = gx / n_g_tiles;
    const int g_tile_id = gx - kvh * n_g_tiles;
    const int g_base = g_tile_id * G_TILE;
    int g_cnt = gqa_ratio - g_base;
    if (g_cnt > G_TILE) g_cnt = G_TILE;

    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int grp = tid / LANES_PER_TOK;
    const int blk = tid & (LANES_PER_TOK - 1);
    const int sub_warp = (tid >> 5) & 1;
    const int sc_grp = blk >> 2;  // 4 blocks of 8 = 32 elements per scale group

    const int64_t raw_seq = seq_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int eff_seq = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    int eff_splits = 1;
    if (num_splits > 1 && eff_seq > 0) {
        const int min_tok = (min_tok_per_split > 0) ? min_tok_per_split : 128;
        eff_splits = (eff_seq + min_tok - 1) / min_tok;
        if (eff_splits > num_splits) eff_splits = num_splits;
        if (eff_splits < 1) eff_splits = 1;
    }
    if (split_id >= eff_splits) {
        r4_trigger_pdl();
        return;
    }

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * split_id) / eff_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * (split_id + 1)) / eff_splits);

    __shared__ __align__(16) __half sh_acc[R4_ATTN_THREADS * 8];  // 2 KB exact for D=512 (2x512) and D=256 (4x256)
    __shared__ float sh_w[R4_MERGE_MAX_SPLITS];                   // 2 KB
    __shared__ __align__(16) float sh_out[512];                   // 2 KB
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    // Double-buffered cross-warp half-dot sums eliminate a second barrier per iteration.
    __shared__ float sh_dot[2][2][2][G_TILE];
    __shared__ int sh_is_last;

    if (t_start < t_end) {
        __half2 acc[G_TILE][4];
        float m_p[G_TILE];
        float l_p[G_TILE];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < G_TILE; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[p][i] = h_zero;
        }

        // SM120 Register Recycling scope: Q quant regs expire before intra-CTA merge.
        {
            const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
            const uint8_t* kp_head = k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * k_bpt;
            const __half* ks_head = k_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;
            const uint8_t* vp_head = v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * v_bpt;
            const __half* vs_head = v_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;

            uint32_t q_pk[G_TILE][2];
            float q_sc[G_TILE];
            float q_bias[G_TILE];
            if (q_is_rotated) {
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float4* qp4 = reinterpret_cast<const float4*>(q_in + q_slot * DIM + blk * 8);
                        r4_quantize_q8<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                    } else {
                        q_pk[p][0] = q_pk[p][1] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float* src_q = q_in + q_slot * DIM;
                        for (int d = tid; d < DIM; d += R4_ATTN_THREADS) {
                            sh_out[d] = src_q[d];
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_out, DIM, lane);
                        }
                        __syncthreads();
                        const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 8);
                        r4_quantize_q8<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        if (p + 1 < g_cnt) {
                            __syncthreads();
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                    }
                }
            }

            // Prologue: issue first token group's K load.
            int t_cur = t_start + grp;
            bool active_cur = (t_cur < t_end);
            uint32_t kw_cur = 0u;
            __half ks_cur_h = __float2half(0.0f);
            if (active_cur) {
                ks_cur_h = ks_head[static_cast<int64_t>(t_cur) * n_groups + sc_grp];
                if constexpr (K_BITS == 4) {
                    kw_cur = r4_ldg_u32(
                        reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                } else {
                    kw_cur = static_cast<uint32_t>(r4_ldg_u16(
                        reinterpret_cast<const uint16_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk));
                }
            }

            int iter_idx = 0;
            #pragma unroll 1
            for (int t_base = t_start; t_base < t_end; t_base += N_TOKS, ++iter_idx) {
                const int t_v = t_cur;
                const bool active_v = active_cur;

                // Pre-issue V word + V scale ahead of K dp4a/shuffles (for G_TILE=6/8, V is used >95%
                // of iterations, so overlapping V DRAM fetch with K compute eliminates V stall cycles).
                uint32_t vw_cur = 0u;
                __half vs_cur_h = __float2half(0.0f);
                if (active_v) {
                    vs_cur_h = vs_head[static_cast<int64_t>(t_v) * n_groups + sc_grp];
                    if constexpr (V_BITS == 4) {
                        vw_cur = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(vp_head + static_cast<int64_t>(t_v) * v_bpt) + blk);
                    } else {
                        vw_cur = static_cast<uint32_t>(r4_ldg_u16(
                            reinterpret_cast<const uint16_t*>(vp_head + static_cast<int64_t>(t_v) * v_bpt) + blk));
                    }
                }

                if constexpr (CROSS_WARP) {
                    const int buf = iter_idx & 1;
                    {
                        uint32_t k0 = 0u, k1 = 0u;
                        float ks = 0.0f;
                        if (active_v) {
                            ks = __half2float(ks_cur_h);
                            if constexpr (K_BITS == 4) {
                                k0 = kw_cur & 0x0F0F0F0Fu;
                                k1 = (kw_cur >> 4) & 0x0F0F0F0Fu;
                            } else {
                                const uint32_t tp = (kw_cur & 0x00FFu) | ((kw_cur & 0xFF00u) << 8);
                                k0 = (tp & 0x00030003u) | ((tp & 0x000C000Cu) << 6);
                                k1 = ((tp >> 4) & 0x00030003u) | ((tp & 0x00C000C0u) << 2);
                            }
                        }
                        #pragma unroll
                        for (int p = 0; p < G_TILE; ++p) {
                            float dot = 0.0f;
                            if (active_v && p < g_cnt) {
                                int32_t idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                dot = (static_cast<float>(idot) + q_bias[p]) * (q_sc[p] * ks);
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            if (lane == 0) {
                                sh_dot[buf][grp][sub_warp][p] = dot;
                            }
                        }
                    }

                    // Pre-issue next K ahead of barrier and V unpack so load overlaps both.
                    t_cur = t_v + N_TOKS;
                    active_cur = (t_cur < t_end);
                    if (active_cur) {
                        ks_cur_h = ks_head[static_cast<int64_t>(t_cur) * n_groups + sc_grp];
                        if constexpr (K_BITS == 4) {
                            kw_cur = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                        } else {
                            kw_cur = static_cast<uint32_t>(r4_ldg_u16(
                                reinterpret_cast<const uint16_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk));
                        }
                    }

                    __syncthreads();

                    uint32_t head_mask = 0u;
                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        if (active_v && p < g_cnt) {
                            const float sc = sh_dot[buf][grp][0][p] + sh_dot[buf][grp][1][p];
                            if (l_p[p] == 0.0f || (sc - m_p[p]) >= R4_VSKIP_LOG2) {
                                head_mask |= (1u << p);
                            }
                        }
                    }

                    if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                        if (head_mask != 0u) {
                            const float vs = __half2float(vs_cur_h);
                            __half2 vh[4];
                            r4_unpack_8_h2_word<V_BITS>(vw_cur, vh);

                            #pragma unroll
                            for (int p = 0; p < G_TILE; ++p) {
                                if ((head_mask & (1u << p)) != 0u) {
                                    const float sc = sh_dot[buf][grp][0][p] + sh_dot[buf][grp][1][p];
                                    r4_online_softmax_update_h2<4>(
                                        sc, vs, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                    }
                } else {
                    float score[G_TILE];
                    uint32_t head_mask = 0u;
                    {
                        uint32_t k0 = 0u, k1 = 0u;
                        float ks = 0.0f;
                        if (active_v) {
                            ks = __half2float(ks_cur_h);
                            if constexpr (K_BITS == 4) {
                                k0 = kw_cur & 0x0F0F0F0Fu;
                                k1 = (kw_cur >> 4) & 0x0F0F0F0Fu;
                            } else {
                                const uint32_t tp = (kw_cur & 0x00FFu) | ((kw_cur & 0xFF00u) << 8);
                                k0 = (tp & 0x00030003u) | ((tp & 0x000C000Cu) << 6);
                                k1 = ((tp >> 4) & 0x00030003u) | ((tp & 0x00C000C0u) << 2);
                            }
                        }
                        #pragma unroll
                        for (int p = 0; p < G_TILE; ++p) {
                            float dot = 0.0f;
                            if (active_v && p < g_cnt) {
                                int32_t idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                dot = (static_cast<float>(idot) + q_bias[p]) * (q_sc[p] * ks);
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            score[p] = dot;
                            if (active_v && p < g_cnt) {
                                if (l_p[p] == 0.0f || (dot - m_p[p]) >= R4_VSKIP_LOG2) {
                                    head_mask |= (1u << p);
                                }
                            }
                        }
                    }

                    // Pre-issue next K ahead of V unpack + __hfma2.
                    t_cur = t_v + N_TOKS;
                    active_cur = (t_cur < t_end);
                    if (active_cur) {
                        ks_cur_h = ks_head[static_cast<int64_t>(t_cur) * n_groups + sc_grp];
                        if constexpr (K_BITS == 4) {
                            kw_cur = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                        } else {
                            kw_cur = static_cast<uint32_t>(r4_ldg_u16(
                                reinterpret_cast<const uint16_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk));
                        }
                    }

                    if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                        if (head_mask != 0u) {
                            const float vs = __half2float(vs_cur_h);
                            __half2 vh[4];
                            r4_unpack_8_h2_word<V_BITS>(vw_cur, vh);

                            #pragma unroll
                            for (int p = 0; p < G_TILE; ++p) {
                                if ((head_mask & (1u << p)) != 0u) {
                                    r4_online_softmax_update_h2<4>(
                                        score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Intra-CTA merge across N_TOKS groups.
        #pragma unroll
        for (int g_loc = 0; g_loc < G_TILE; ++g_loc) {
            if (g_loc >= g_cnt) break;
            const int qh = kvh * gqa_ratio + g_base + g_loc;
            const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
            if (blk == 0) {
                sh_m[grp] = m_p[g_loc];
                sh_l[grp] = l_p[g_loc];
            }
            __half2* dst_sh = reinterpret_cast<__half2*>(sh_acc + grp * DIM + blk * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst_sh[i] = acc[g_loc][i];
            }
            __syncthreads();

            if (tid < 32) {
                const bool has_g = (tid < N_TOKS) && (sh_l[tid] > 0.0f);
                const float my_m = has_g ? sh_m[tid] : -1e30f;
                const float my_l = has_g ? sh_l[tid] : 0.0f;
                float m_blk = my_m;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
                }
                const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
                float l_blk = my_l * my_w;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
                }
                const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE / fmaxf(l_blk, 1e-12f)) : 0.0f;
                if (tid < N_TOKS) sh_w[tid] = my_w * inv_l;
                if (eff_splits > 1 && tid == 0) {
                    const int64_t slot = q_slot * num_splits + split_id;
                    partial_m[slot] = m_blk;
                    partial_l[slot] = l_blk;
                }
            }
            __syncthreads();

            if (eff_splits == 1) {
                const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
                constexpr int N_Q4 = DIM >> 2;
                for (int d4 = tid; d4 < N_Q4; d4 += R4_ATTN_THREADS) {
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    #pragma unroll
                    for (int gg = 0; gg < N_TOKS; ++gg) {
                        const float w = sh_w[gg];
                        const uint2 sh_v = sh_u2[gg * N_Q4 + d4];
                        const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                        const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                        o0 = fmaf(f0.x, w, o0);
                        o1 = fmaf(f0.y, w, o1);
                        o2 = fmaf(f1.x, w, o2);
                        o3 = fmaf(f1.y, w, o3);
                    }
                    reinterpret_cast<float4*>(sh_out)[d4] = make_float4(o0, o1, o2, o3);
                }
                __syncthreads();
                const int sc_per_head = (o_sub64 != 0) ? (DIM >> 6) : (DIM >> 7);
                const int64_t gate_head_elem_off =
                    static_cast<int64_t>(b) * gate_b_stride +
                    static_cast<int64_t>(qh) * gate_h_stride;
                r4_warp_fwht_finish(
                    sh_out, DIM, tid,
                    (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * DIM) : nullptr,
                    attn_gate, gate_head_elem_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + q_slot * DIM) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + q_slot * DIM) : nullptr,
                    (out_sc != nullptr) ? (out_sc + q_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
                if (g_loc + 1 < g_cnt) {
                    __syncthreads();
                }
                continue;
            }

            const int64_t slot = q_slot * num_splits + split_id;
            r4_write_partial_from_sh_acc(
                sh_acc, sh_w, partial_out, slot, DIM, N_TOKS, tid, partial_is_fp16);
            if (g_loc + 1 < g_cnt) {
                __syncthreads();
            }
        }
    } else {
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t q_slot =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            if (eff_splits == 1) {
                if (out_i8 != nullptr) {
                    int8_t* dst8 = out_i8 + q_slot * DIM;
                    for (int d = tid; d < DIM; d += R4_ATTN_THREADS) dst8[d] = 0;
                    const int sc_per_head = (o_sub64 != 0) ? (DIM >> 6) : (DIM >> 7);
                    if (tid < sc_per_head) out_sc[q_slot * sc_per_head + tid] = 1.0f;
                } else {
                    float* dst = out_final + q_slot * DIM;
                    for (int d = tid; d < DIM; d += R4_ATTN_THREADS) dst[d] = 0.0f;
                }
                continue;
            }
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, DIM, tid, partial_is_fp16);
        }
    }

    if (eff_splits <= 1 || !single_launch_merge) {
        __syncthreads();
        r4_trigger_pdl();
        return;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int tile_slot = b * (n_kv_heads * n_g_tiles) + gx;
        const int prev = atomicAdd(&g_r4kv_split_done[tile_slot], 1);
        const int is_last = (prev == eff_splits - 1) ? 1 : 0;
        if (is_last) {
            atomicExch(&g_r4kv_split_done[tile_slot], 0);
        }
        sh_is_last = is_last;
    }
    __syncthreads();
    if (!sh_is_last) {
        r4_trigger_pdl();
        return;
    }

    for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
        const int qh = kvh * gqa_ratio + g_base + g_loc;
        const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
        r4_cta_merge_head<DIM>(
            partial_out, partial_m, partial_l, partial_is_fp16,
            sh_w, sh_out,
            b, qh, q_slot, num_splits, eff_splits, DIM, tid, R4_ATTN_THREADS,
            out_final, o_signs, out_i8, out_sc,
            attn_gate, gate_dtype, gate_b_stride, gate_h_stride,
            o_sub64, skip_o_fwht);
    }
    __syncthreads();
    r4_trigger_pdl();
}

// Warp-parallel split-KV merge + FWHT epilogue (grid=(n_q_heads, b_sz), block=128).
// Uses non-volatile cached 128-bit uint4 (8x FP16) loads with #pragma unroll 4,
// 1-pass register-cached m_s/l_s with r4_fast_exp2f, single SMEM reduction,
// and 2-warp parallel D=512 FWHT epilogue.
__global__ void __launch_bounds__(R4_ATTN_THREADS, 6)
r4kv_merge_fwht_kernel(
    const void* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const void* __restrict__ seq_len_ptr,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int n_q_heads,
    int num_splits,
    int max_seq_len,
    int seq_is_i64,
    int min_tok_per_split,
    int dim,
    int o_sub64,
    int skip_o_fwht,
    int partial_is_fp16,
    int m_tok = 1,
    int64_t gate_m_stride = 0) {
    int eff_splits = num_splits;
    if (seq_len_ptr != nullptr && max_seq_len > 0) {
        const int64_t raw_seq = seq_is_i64
            ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
        const int eff_seq = static_cast<int>(
            raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));
        if (eff_seq <= 0) {
            eff_splits = 1;
        } else {
            const int min_tok = (min_tok_per_split > 0) ? min_tok_per_split : ((dim >= 256) ? 128 : 256);
            eff_splits = (eff_seq + min_tok - 1) / min_tok;
            if (eff_splits > num_splits) eff_splits = num_splits;
            if (eff_splits < 1) eff_splits = 1;
        }
        if (eff_splits <= 1) {
            // Split 0 already wrote final output directly via zero-partial path.
            r4_trigger_pdl();
            return;
        }
    }

    const int hm = static_cast<int>(blockIdx.x);
    const int qh = (m_tok > 1) ? (hm / m_tok) : hm;
    const int p_idx = (m_tok > 1) ? (hm - qh * m_tok) : 0;
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t q_slot = static_cast<int64_t>(b) * (n_q_heads * m_tok) + hm;
    const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_idx) * n_q_heads + qh;

    __shared__ float sh_w[R4_MERGE_MAX_SPLITS];              // 2 KB
    __shared__ __align__(16) float sh_out[512];              // 2 KB
    __shared__ __align__(16) float sh_warp_acc[1024];        // 4 KB
    __shared__ float sh_warp_m[4];
    __shared__ float sh_warp_l[4];

    const float* m_ptr = partial_m + q_slot * num_splits;
    const float* l_ptr = partial_l + q_slot * num_splits;

    // 1-pass cached m_s/l_s reduction across all 128 threads (up to 512 splits in 4 reg slots/thread).
    {
        float reg_m[4];
        float reg_l[4];
        float m_loc = -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s = tid + k * R4_ATTN_THREADS;
            float ls = 0.0f;
            float ms = -1e30f;
            if (s < eff_splits) {
                ls = l_ptr[s];
                if (ls > 0.0f) {
                    ms = m_ptr[s];
                    m_loc = fmaxf(m_loc, ms);
                }
            }
            reg_l[k] = ls;
            reg_m[k] = ms;
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xFFFFFFFFu, m_loc, delta));
        }
        if (lane == 0) sh_warp_m[warp_id] = m_loc;
        __syncthreads();
        const float m_tot = fmaxf(
            fmaxf(sh_warp_m[0], sh_warp_m[1]),
            fmaxf(sh_warp_m[2], sh_warp_m[3]));

        float l_loc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float ls = reg_l[k];
            float ws = 0.0f;
            if (ls > 0.0f) {
                ws = ls * r4_fast_exp2f(reg_m[k] - m_tot);
            }
            reg_l[k] = ws;
            l_loc += ws;
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            l_loc += __shfl_xor_sync(0xFFFFFFFFu, l_loc, delta);
        }
        if (lane == 0) sh_warp_l[warp_id] = l_loc;
        __syncthreads();
        const float l_tot = (sh_warp_l[0] + sh_warp_l[1]) + (sh_warp_l[2] + sh_warp_l[3]);
        const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1e-12f)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s = tid + k * R4_ATTN_THREADS;
            if (s < eff_splits) {
                sh_w[s] = reg_l[k] * inv_l;
            }
        }
    }
    __syncthreads();

    // Warp-parallel split reduction: 8x FP16 (uint4, 128-bit) cached loads per thread.
    // D=64 -> 16 groups x 8 lanes; D=128 -> 8 groups x 16 lanes; D=256 -> 4 warps x 32 lanes; D=512 -> 2 groups x 64 lanes.
    const int lanes_per_vec = dim >> 3;
    const int n_sgrps = R4_ATTN_THREADS / lanes_per_vec;
    const int sgrp = tid / lanes_per_vec;
    const int d8 = tid & (lanes_per_vec - 1);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (partial_is_fp16) {
        const uint4* p_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(partial_out) + q_slot * num_splits * dim);
        #pragma unroll 4
        for (int s = sgrp; s < eff_splits; s += n_sgrps) {
            const float ws = sh_w[s];
            if (ws == 0.0f) continue;
            const uint4 raw = p_u4[static_cast<int64_t>(s) * lanes_per_vec + d8];
            const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
            const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
            const float2 f2 = __half22float2(r4_u32_to_h2(raw.z));
            const float2 f3 = __half22float2(r4_u32_to_h2(raw.w));
            a0 = fmaf(f0.x, ws, a0); a1 = fmaf(f0.y, ws, a1);
            a2 = fmaf(f1.x, ws, a2); a3 = fmaf(f1.y, ws, a3);
            a4 = fmaf(f2.x, ws, a4); a5 = fmaf(f2.y, ws, a5);
            a6 = fmaf(f3.x, ws, a6); a7 = fmaf(f3.y, ws, a7);
        }
    } else {
        const float4* p_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(partial_out) + q_slot * num_splits * dim);
        #pragma unroll 4
        for (int s = sgrp; s < eff_splits; s += n_sgrps) {
            const float ws = sh_w[s];
            if (ws == 0.0f) continue;
            const int64_t off = (static_cast<int64_t>(s) * lanes_per_vec + d8) * 2;
            const float4 r0 = p_f4[off + 0];
            const float4 r1 = p_f4[off + 1];
            a0 = fmaf(r0.x, ws, a0); a1 = fmaf(r0.y, ws, a1);
            a2 = fmaf(r0.z, ws, a2); a3 = fmaf(r0.w, ws, a3);
            a4 = fmaf(r1.x, ws, a4); a5 = fmaf(r1.y, ws, a5);
            a6 = fmaf(r1.z, ws, a6); a7 = fmaf(r1.w, ws, a7);
        }
    }

    float4* w_dst = reinterpret_cast<float4*>(sh_warp_acc + sgrp * dim + d8 * 8);
    w_dst[0] = make_float4(a0, a1, a2, a3);
    w_dst[1] = make_float4(a4, a5, a6, a7);
    __syncthreads();

    // Single SMEM reduction across split-groups into sh_out[0..dim-1].
    for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
        float sum = sh_warp_acc[d];
        for (int g = 1; g < n_sgrps; ++g) {
            sum += sh_warp_acc[g * dim + d];
        }
        sh_out[d] = sum;
    }
    __syncthreads();

    const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
    const int64_t out_slot = (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
    const int64_t gate_head_elem_off =
        static_cast<int64_t>(b) * gate_b_stride +
        static_cast<int64_t>(qh) * gate_h_stride +
        static_cast<int64_t>(p_idx) * gate_m_stride;
    r4_warp_fwht_finish(
        sh_out, dim, tid,
        (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * dim) : nullptr,
        attn_gate, gate_head_elem_off, gate_dtype,
        (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
        (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
        (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
        o_sub64, skip_o_fwht);
    __syncthreads();
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 4: Flide ForkAttention Multi-Token Tree Verify (M in 1..16)
//   Attends M tree candidate tokens over cached prefix [0..prefix_len-1]
//   PLUS tree ancestors specified by ancestor_mask[i] bitmask (100% CUDA-Graph safe).
// ---------------------------------------------------------------------------

template <int K_BITS, int V_BITS, int M_TILE, bool HAS_CARRIER, bool DUAL_RES_Q>
__global__ void __launch_bounds__(R4_ATTN_THREADS, 4)
r4kv_tree_verify_attn_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ prefix_len_ptr,
    const int32_t* __restrict__ ancestor_mask,
    const void* __restrict__ k_tree,
    const void* __restrict__ v_tree,
    const float* __restrict__ carrier_bk,
    const float* __restrict__ rope_inv_freq,
    const void* __restrict__ tree_pos_ptr,
    float* __restrict__ out_final,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int n_m_tiles,
    int max_seq_len,
    int dim,
    int head_dim,
    int carrier_head_dim,
    int rope_half,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int prefix_is_i64,
    int tree_pos_is_i64,
    int tree_kv_dtype,
    int q_is_rotated,
    float attn_scale_log2) {
    const int gx = static_cast<int>(blockIdx.x);
    const int qh = gx / n_m_tiles;
    const int m_tile_id = gx - qh * n_m_tiles;
    const int m_base = m_tile_id * M_TILE;
    int m_cnt = m_tok - m_base;
    if (m_cnt > M_TILE) m_cnt = M_TILE;
    const int kvh = qh / gqa_ratio;
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 1;

    const int64_t raw_pref = prefix_is_i64
        ? reinterpret_cast<const int64_t*>(prefix_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(prefix_len_ptr)[0]);
    const int prefix_len = static_cast<int>(
        raw_pref < 0 ? 0 : (raw_pref > max_seq_len ? max_seq_len : raw_pref));

    __shared__ __align__(16) __half sh_acc[R4_ATTN_THREADS * 16];
    __shared__ float sh_w[32];
    __shared__ __align__(16) float sh_out[512];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ uint32_t sh_mask[16];
    __shared__ int sh_tpos[16];
    __shared__ float2 sh_carrier_cs[HAS_CARRIER ? (M_TILE * 256) : 1];
    __shared__ float2 sh_step_cs[HAS_CARRIER ? 256 : 1];

    if (tid < m_tok) {
        sh_mask[tid] = (ancestor_mask != nullptr)
            ? static_cast<uint32_t>(ancestor_mask[tid])
            : ((1u << (tid + 1)) - 1u);
        if (tree_pos_ptr != nullptr) {
            sh_tpos[tid] = tree_pos_is_i64
                ? static_cast<int>(reinterpret_cast<const int64_t*>(tree_pos_ptr)[tid])
                : static_cast<int>(reinterpret_cast<const int32_t*>(tree_pos_ptr)[tid]);
        } else {
            sh_tpos[tid] = prefix_len + tid;
        }
    }
    __syncthreads();

    __half2 acc[M_TILE][8];
    float m_p[M_TILE];
    float l_p[M_TILE];
    const __half2 h_zero = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < M_TILE; ++p) {
        m_p[p] = -1e30f;
        l_p[p] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = h_zero;
    }

    // SM120 Register Recycling scope: Q quant regs and carrier phasors expire before merge.
    {
        const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
        const uint8_t* kp_head = k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * k_bpt;
        const __half* ks_head = k_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;
        const uint8_t* vp_head = v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * v_bpt;
        const __half* vs_head = v_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;

        uint32_t q_pk[M_TILE][4];
        float q_sc[M_TILE];
        float q_bias[M_TILE];
        uint32_t q_pk_lo[DUAL_RES_Q ? M_TILE : 1][4];
        float q_sc_lo[DUAL_RES_Q ? M_TILE : 1];
        float q_bias_lo[DUAL_RES_Q ? M_TILE : 1];
        float nope_bias[HAS_CARRIER ? M_TILE : 1];

        if constexpr (HAS_CARRIER) {
            for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                const double d_ang =
                    static_cast<double>(n_toks) * static_cast<double>(rope_inv_freq[j]);
                sh_step_cs[j] = make_float2(
                    static_cast<float>(cos(d_ang)), static_cast<float>(sin(d_ang)));
            }
            const float* bk_h = carrier_bk + static_cast<int64_t>(kvh) * carrier_head_dim;
            #pragma unroll
            for (int p = 0; p < M_TILE; ++p) {
                nope_bias[p] = 0.0f;
                if (p < m_cnt) {
                    const int64_t q_slot =
                        ((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_base + p));
                    const float* src_q = q_in + q_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                        sh_out[d] = src_q[d];
                    }
                    __syncthreads();
                    if (q_is_rotated) {
                        const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_out, dim, lane);
                        }
                        __syncthreads();
                    }
                    for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                        const float q0 = sh_out[j];
                        const float q1 = sh_out[j + rope_half];
                        const float b0 = bk_h[j];
                        const float b1 = bk_h[j + rope_half];
                        sh_carrier_cs[p * rope_half + j] = make_float2(
                            fmaf(q0, b0, q1 * b1) * attn_scale_log2,
                            fmaf(q1, b0, -q0 * b1) * attn_scale_log2);
                    }
                    if (k_tree != nullptr) {
                        float nb = 0.0f;
                        const int rope_end = rope_half * 2;
                        for (int d = rope_end + blk; d < carrier_head_dim; d += lanes_per_tok) {
                            nb = fmaf(sh_out[d], bk_h[d], nb);
                        }
                        nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 2);
                        nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 1);
                        if (lanes_per_tok >= 8) nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 4);
                        if (lanes_per_tok >= 16) nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 8);
                        if (lanes_per_tok >= 32) nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 16);
                        nope_bias[p] = nb * attn_scale_log2;
                    }
                    __syncthreads();
                    if (!q_is_rotated) {
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_out, dim, lane);
                        }
                        __syncthreads();
                        const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                        if (p + 1 < m_cnt) __syncthreads();
                    }
                } else {
                    q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                    q_sc[p] = 0.0f;
                    q_bias[p] = 0.0f;
                    if constexpr (DUAL_RES_Q) {
                        q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                        q_sc_lo[p] = 0.0f;
                        q_bias_lo[p] = 0.0f;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < M_TILE; ++p) {
                if (p < m_cnt) {
                    const int64_t q_slot =
                        ((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_base + p));
                    if (q_is_rotated) {
                        const float4* qp4 = reinterpret_cast<const float4*>(q_in + q_slot * dim + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                    } else {
                        const float* src_q = q_in + q_slot * dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_out[d] = src_q[d];
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_out, dim, lane);
                        }
                        __syncthreads();
                        const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                        if constexpr (DUAL_RES_Q) {
                            r4_quantize_q16_dual<K_BITS>(
                                qp4, attn_scale_log2,
                                q_pk[p], q_sc[p], q_bias[p],
                                q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                        } else {
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        }
                        if (p + 1 < m_cnt) __syncthreads();
                    }
                } else {
                    q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                    q_sc[p] = 0.0f;
                    q_bias[p] = 0.0f;
                    if constexpr (DUAL_RES_Q) {
                        q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                        q_sc_lo[p] = 0.0f;
                        q_bias_lo[p] = 0.0f;
                    }
                }
            }
        }

        // Phase 1: Shared prefix [0 .. prefix_len - 1]
        if (prefix_len > 0) {
            float cos_cur[HAS_CARRIER ? 8 : 1];
            float sin_cur[HAS_CARRIER ? 8 : 1];
            int carrier_step = 0;
            if constexpr (HAS_CARRIER) {
                const double t0_d = static_cast<double>(grp);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = blk + k * lanes_per_tok;
                    if (j < rope_half) {
                        const double ang = t0_d * static_cast<double>(rope_inv_freq[j]);
                        cos_cur[k] = static_cast<float>(cos(ang));
                        sin_cur[k] = static_cast<float>(sin(ang));
                    } else {
                        cos_cur[k] = 1.0f;
                        sin_cur[k] = 0.0f;
                    }
                }
            }

            int t_cur = grp;
            bool active_cur = (t_cur < prefix_len);
            uint2 kw_cur = make_uint2(0u, 0u);
            __half ks_cur_h = __float2half(0.0f);
            if (active_cur) {
                ks_cur_h = ks_head[static_cast<int64_t>(t_cur) * n_groups + sc_grp];
                if constexpr (K_BITS == 4) {
                    kw_cur = r4_ldg_u2(
                        reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                } else {
                    kw_cur.x = r4_ldg_u32(
                        reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                }
            }

            #pragma unroll 1
            for (int t_base = 0; t_base < prefix_len; t_base += n_toks) {
                const int t_v = t_cur;
                const bool active_v = active_cur;

                float score[M_TILE];
                uint32_t head_mask = 0u;
                {
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    float ks = 0.0f;
                    if (active_v) {
                        ks = __half2float(ks_cur_h);
                        if constexpr (K_BITS == 4) {
                            k0 = kw_cur.x & 0x0F0F0F0Fu;
                            k1 = (kw_cur.x >> 4) & 0x0F0F0F0Fu;
                            k2 = kw_cur.y & 0x0F0F0F0Fu;
                            k3 = (kw_cur.y >> 4) & 0x0F0F0F0Fu;
                        } else {
                            const uint32_t kw = kw_cur.x;
                            k0 = kw & 0x03030303u;
                            k1 = (kw >> 2) & 0x03030303u;
                            k2 = (kw >> 4) & 0x03030303u;
                            k3 = (kw >> 6) & 0x03030303u;
                        }
                    }

                    #pragma unroll
                    for (int p = 0; p < M_TILE; ++p) {
                        float dot = 0.0f;
                        if (active_v && p < m_cnt) {
                            int32_t idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                            idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                            idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                            idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                            dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p];
                            if constexpr (DUAL_RES_Q) {
                                int32_t idot_lo = r4_dp4a_u8s8(k0, q_pk_lo[p][0], 0);
                                idot_lo = r4_dp4a_u8s8(k1, q_pk_lo[p][1], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k2, q_pk_lo[p][2], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k3, q_pk_lo[p][3], idot_lo);
                                dot = fmaf(static_cast<float>(idot_lo) + q_bias_lo[p], q_sc_lo[p], dot);
                            }
                            dot *= ks;
                            if constexpr (HAS_CARRIER) {
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    const int j = blk + k * lanes_per_tok;
                                    if (j >= rope_half) break;
                                    const float2 cs = sh_carrier_cs[p * rope_half + j];
                                    dot = fmaf(cs.x, cos_cur[k], fmaf(cs.y, sin_cur[k], dot));
                                }
                            }
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                        if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                        if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                        score[p] = dot;
                        if (active_v && p < m_cnt) {
                            if (l_p[p] == 0.0f || (dot - m_p[p]) >= R4_VSKIP_LOG2) {
                                head_mask |= (1u << p);
                            }
                        }
                    }

                    if constexpr (HAS_CARRIER) {
                        ++carrier_step;
                        const bool do_renorm = ((carrier_step & 63) == 0);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int j = blk + k * lanes_per_tok;
                            if (j >= rope_half) break;
                            const float2 st = sh_step_cs[j];
                            const float c0 = cos_cur[k];
                            const float s0 = sin_cur[k];
                            float nc = fmaf(c0, st.x, -s0 * st.y);
                            float ns = fmaf(s0, st.x,  c0 * st.y);
                            if (do_renorm) {
                                const float inv_n = rsqrtf(fmaf(nc, nc, ns * ns));
                                nc *= inv_n;
                                ns *= inv_n;
                            }
                            cos_cur[k] = nc;
                            sin_cur[k] = ns;
                        }
                    }
                }

                t_cur = t_v + n_toks;
                active_cur = (t_cur < prefix_len);
                if (active_cur) {
                    ks_cur_h = ks_head[static_cast<int64_t>(t_cur) * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw_cur = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                    } else {
                        kw_cur.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t_cur) * k_bpt) + blk);
                    }
                }

                if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                    if (head_mask != 0u) {
                        const float vs = __half2float(vs_head[static_cast<int64_t>(t_v) * n_groups + sc_grp]);
                        __half2 vh[8];
                        r4_unpack_16_h2<V_BITS>(
                            vp_head + static_cast<int64_t>(t_v) * v_bpt, blk, vh);
                        #pragma unroll
                        for (int p = 0; p < M_TILE; ++p) {
                            if ((head_mask & (1u << p)) != 0u) {
                                r4_online_softmax_update_h2<8>(
                                    score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                            }
                        }
                    }
                }
            }
        }

        // Phase 2: Tree ancestor tokens [0 .. m_tok - 1] gated by sh_mask[m_base + p].
        if (k_tree == nullptr) {
            for (int j_base = 0; j_base < m_tok; j_base += n_toks) {
                const int j = j_base + grp;
                const bool active_j = (j < m_tok);
                const int raw_slot = prefix_len + j;
                const int slot_j = (raw_slot < max_seq_len) ? raw_slot : (raw_slot % max_seq_len);

                float score[M_TILE];
                uint32_t head_mask = 0u;
                {
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    float ks = 0.0f;
                    if (active_j) {
                        ks = __half2float(ks_head[static_cast<int64_t>(slot_j) * n_groups + sc_grp]);
                        if constexpr (K_BITS == 4) {
                            const uint2 kw = r4_ldg_u2(
                                reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(slot_j) * k_bpt) + blk);
                            k0 = kw.x & 0x0F0F0F0Fu;
                            k1 = (kw.x >> 4) & 0x0F0F0F0Fu;
                            k2 = kw.y & 0x0F0F0F0Fu;
                            k3 = (kw.y >> 4) & 0x0F0F0F0Fu;
                        } else {
                            const uint32_t kw = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(slot_j) * k_bpt) + blk);
                            k0 = kw & 0x03030303u;
                            k1 = (kw >> 2) & 0x03030303u;
                            k2 = (kw >> 4) & 0x03030303u;
                            k3 = (kw >> 6) & 0x03030303u;
                        }
                    }

                    #pragma unroll
                    for (int p = 0; p < M_TILE; ++p) {
                        const bool allowed = active_j && (p < m_cnt) &&
                            (((sh_mask[m_base + p] >> j) & 1u) != 0u);
                        float dot = 0.0f;
                        if (allowed) {
                            int32_t idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                            idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                            idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                            idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                            dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p];
                            if constexpr (DUAL_RES_Q) {
                                int32_t idot_lo = r4_dp4a_u8s8(k0, q_pk_lo[p][0], 0);
                                idot_lo = r4_dp4a_u8s8(k1, q_pk_lo[p][1], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k2, q_pk_lo[p][2], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k3, q_pk_lo[p][3], idot_lo);
                                dot = fmaf(static_cast<float>(idot_lo) + q_bias_lo[p], q_sc_lo[p], dot);
                            }
                            dot *= ks;
                            if constexpr (HAS_CARRIER) {
                                const double pos_j = static_cast<double>(sh_tpos[j]);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    const int fj = blk + k * lanes_per_tok;
                                    if (fj >= rope_half) break;
                                    const double ang = pos_j * static_cast<double>(rope_inv_freq[fj]);
                                    const float2 cs = sh_carrier_cs[p * rope_half + fj];
                                    dot = fmaf(cs.x, static_cast<float>(cos(ang)),
                                               fmaf(cs.y, static_cast<float>(sin(ang)), dot));
                                }
                            }
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                        if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                        if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                        score[p] = dot;
                        if (allowed) {
                            head_mask |= (1u << p);
                        }
                    }
                }

                if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                    if (head_mask != 0u) {
                        const float vs = __half2float(vs_head[static_cast<int64_t>(slot_j) * n_groups + sc_grp]);
                        __half2 vh[8];
                        r4_unpack_16_h2<V_BITS>(
                            vp_head + static_cast<int64_t>(slot_j) * v_bpt, blk, vh);
                        #pragma unroll
                        for (int p = 0; p < M_TILE; ++p) {
                            if ((head_mask & (1u << p)) != 0u) {
                                r4_online_softmax_update_h2<8>(
                                    score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                            }
                        }
                    }
                }
            }
        } else {
            // Explicit unpacked tree KV [B, H_kv, M, head_dim]: exact FP32 dot + FWHT-rotated V update on grp == 0.
            for (int j = 0; j < m_tok; ++j) {
                uint32_t any_p = 0u;
                #pragma unroll
                for (int p = 0; p < M_TILE; ++p) {
                    if (p < m_cnt && (((sh_mask[m_base + p] >> j) & 1u) != 0u)) {
                        any_p |= (1u << p);
                    }
                }
                if (any_p == 0u) continue;

                const int64_t tree_base =
                    ((static_cast<int64_t>(b) * n_kv_heads + kvh) * m_tok + j) * head_dim;
                for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                    sh_out[d] = (d < head_dim) ? r4_load_typed(k_tree, tree_base + d, tree_kv_dtype) : 0.0f;
                }
                __syncthreads();
                if (q_is_rotated) {
                    if (tid < 32) {
                        r4_warp_fwht_smem(sh_out, dim, lane);
                    }
                    __syncthreads();
                }

                float tree_sc[M_TILE];
                #pragma unroll
                for (int p = 0; p < M_TILE; ++p) {
                    float dot = 0.0f;
                    if (grp == 0 && ((any_p & (1u << p)) != 0u)) {
                        const int64_t q_slot =
                            ((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_base + p));
                        const float* q_row = q_in + q_slot * dim + blk * 16;
                        const float* k_row = sh_out + blk * 16;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            dot = fmaf(q_row[i], k_row[i], dot);
                        }
                        dot *= attn_scale_log2;
                    }
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                    if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                    if constexpr (HAS_CARRIER) {
                        dot -= nope_bias[p];
                    }
                    tree_sc[p] = dot;
                }
                __syncthreads();

                for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                    sh_out[d] = (d < head_dim) ? r4_load_typed(v_tree, tree_base + d, tree_kv_dtype) : 0.0f;
                }
                __syncthreads();
                if (tid < 32) {
                    r4_warp_fwht_smem(sh_out, dim, lane);
                }
                __syncthreads();

                if (grp == 0) {
                    __half2 vh[8];
                    const float* v_row = sh_out + blk * 16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        vh[i] = __floats2half2_rn(v_row[i * 2], v_row[i * 2 + 1]);
                    }
                    #pragma unroll
                    for (int p = 0; p < M_TILE; ++p) {
                        if ((any_p & (1u << p)) != 0u) {
                            r4_online_softmax_update_h2<8>(
                                tree_sc[p], 1.0f, vh, m_p[p], l_p[p], acc[p]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Intra-CTA merge across n_toks groups + inverse FWHT per candidate token.
    #pragma unroll
    for (int p = 0; p < M_TILE; ++p) {
        if (p >= m_cnt) break;
        const int64_t out_slot =
            ((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_base + p));
        if (blk == 0) {
            sh_m[grp] = m_p[p];
            sh_l[grp] = l_p[p];
        }
        __half2* dst_sh = reinterpret_cast<__half2*>(sh_acc + grp * dim + blk * 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst_sh[i] = acc[p][i];
        }
        __syncthreads();

        if (tid < 32) {
            const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
            const float my_m = has_g ? sh_m[tid] : -1e30f;
            const float my_l = has_g ? sh_l[tid] : 0.0f;
            float m_blk = my_m;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
            }
            const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
            float l_blk = my_l * my_w;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
            }
            const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE / fmaxf(l_blk, 1e-12f)) : 0.0f;
            if (tid < n_toks) sh_w[tid] = my_w * inv_l;
        }
        __syncthreads();

        const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
        const int n_q4 = dim >> 2;
        for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int gg = 0; gg < n_toks; ++gg) {
                const float w = sh_w[gg];
                const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                o0 = fmaf(f0.x, w, o0);
                o1 = fmaf(f0.y, w, o1);
                o2 = fmaf(f1.x, w, o2);
                o3 = fmaf(f1.y, w, o3);
            }
            reinterpret_cast<float4*>(sh_out)[d4] = make_float4(o0, o1, o2, o3);
        }
        __syncthreads();

        r4_warp_fwht_finish(
            sh_out, dim, tid,
            nullptr, nullptr, 0, 0,
            out_final + out_slot * dim,
            nullptr, nullptr, 0, 0);
        if (p + 1 < m_cnt) {
            __syncthreads();
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 5: PagedR4KV Write (slot_mapping [N_tok] -> physical [num_blocks, H_kv, page_size, bpt])
// ---------------------------------------------------------------------------

__global__ void r4kv_paged_write_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    uint8_t* __restrict__ k_pool_packed,
    __half* __restrict__ k_pool_scales,
    uint8_t* __restrict__ v_pool_packed,
    __half* __restrict__ v_pool_scales,
    const void* __restrict__ slot_mapping_ptr,
    const float* __restrict__ carrier_bk,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    const void* __restrict__ pos_ptr,
    const float* __restrict__ rope_inv_freq,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    int inv_freq_half,
    int padded_dim,
    int page_size,
    int num_blocks,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int k_bits,
    int v_bits,
    int kv_dtype,
    int cos_dtype,
    int slot_is_i64,
    int pos_is_i64,
    int k_is_pre_rope) {
    const int h = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    const int64_t slot = slot_is_i64
        ? reinterpret_cast<const int64_t*>(slot_mapping_ptr)[tok]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slot_mapping_ptr)[tok]);
    if (slot < 0) {
        return;
    }
    const int64_t phys_blk = slot / page_size;
    const int64_t page_off = slot - phys_blk * page_size;
    if (phys_blk < 0 || phys_blk >= num_blocks) {
        return;
    }

    __shared__ float sh_vec[512];
    const int64_t in_base = (static_cast<int64_t>(tok) * n_kv_heads + h) * head_dim;
    const int64_t pool_slot = (phys_blk * n_kv_heads + h) * page_size + page_off;

    // Pack K
    for (int d = lane; d < padded_dim; d += 32) {
        sh_vec[d] = (d < head_dim) ? r4_load_typed(k_in, in_base + d, kv_dtype) : 0.0f;
    }
    __syncwarp();
    if (carrier_bk != nullptr) {
        int64_t tok_pos = tok;
        if (pos_ptr != nullptr) {
            tok_pos = pos_is_i64
                ? reinterpret_cast<const int64_t*>(pos_ptr)[tok]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[tok]);
        }
        r4_warp_strip_carrier_k(
            sh_vec,
            carrier_bk + static_cast<int64_t>(h) * head_dim,
            cos_cache, sin_cache, rope_inv_freq,
            head_dim, rope_dim, inv_freq_half, cos_dtype,
            tok_pos, k_is_pre_rope, lane);
    }
    r4_warp_fwht_smem(sh_vec, padded_dim, lane);
    __syncwarp();
    r4_warp_quantize_pack(
        sh_vec,
        k_pool_packed + pool_slot * k_bpt,
        k_pool_scales + pool_slot * n_groups,
        padded_dim,
        k_bits,
        lane);
    __syncwarp();

    // Pack V
    for (int d = lane; d < padded_dim; d += 32) {
        sh_vec[d] = (d < head_dim) ? r4_load_typed(v_in, in_base + d, kv_dtype) : 0.0f;
    }
    __syncwarp();
    r4_warp_fwht_smem(sh_vec, padded_dim, lane);
    __syncwarp();
    r4_warp_quantize_pack(
        sh_vec,
        v_pool_packed + pool_slot * v_bpt,
        v_pool_scales + pool_slot * n_groups,
        padded_dim,
        v_bits,
        lane);
}

// ---------------------------------------------------------------------------
// Kernel 6: PagedR4KV Batched Decode Attention (block_table [B, max_blocks], seq_lens [B])
// ---------------------------------------------------------------------------

__device__ __forceinline__ int64_t r4_paged_token_slot(
    const int32_t* __restrict__ bt_row,
    int t,
    int page_size,
    int num_blocks,
    int n_kv_heads,
    int kvh) {
    const int l_blk = (page_size == 16) ? (t >> 4) : (t / page_size);
    const int p_off = (page_size == 16) ? (t & 15) : (t - l_blk * page_size);
    const int phys_blk = bt_row[l_blk];
    if (phys_blk < 0 || phys_blk >= num_blocks) {
        return -1;
    }
    return (static_cast<int64_t>(phys_blk) * n_kv_heads + kvh) * page_size + p_off;
}

__device__ __forceinline__ int64_t r4_paged_token_slot_cached(
    const int32_t* __restrict__ bt_row,
    int t_idx,
    int t_end,
    int page_size,
    int num_blocks,
    int n_kv_heads,
    int kvh,
    int& cached_lblk,
    int64_t& cached_page_base) {
    if (t_idx >= t_end) {
        return -1;
    }
    const int l_blk = (page_size == 16) ? (t_idx >> 4) : (t_idx / page_size);
    const int p_off = (page_size == 16) ? (t_idx & 15) : (t_idx - l_blk * page_size);
    if (l_blk != cached_lblk) {
        cached_lblk = l_blk;
        const int phys_blk = bt_row[l_blk];
        cached_page_base = (phys_blk >= 0 && phys_blk < num_blocks)
            ? (static_cast<int64_t>(phys_blk) * n_kv_heads + kvh) * page_size
            : -1;
    }
    return (cached_page_base >= 0) ? (cached_page_base + p_off) : -1;
}

template <int K_BITS, int V_BITS, int G_TILE, bool HAS_CARRIER, bool DUAL_RES_Q>
__global__ void __launch_bounds__(R4_ATTN_THREADS, (G_TILE <= 4 && !HAS_CARRIER && !DUAL_RES_Q) ? 6 : 4)
r4kv_paged_decode_attn_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_pool_packed,
    const __half* __restrict__ k_pool_scales,
    const uint8_t* __restrict__ v_pool_packed,
    const __half* __restrict__ v_pool_scales,
    const int32_t* __restrict__ block_table,
    const void* __restrict__ seq_lens_ptr,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    const float* __restrict__ carrier_bk,
    const float* __restrict__ rope_inv_freq,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float attn_scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    const int gx = static_cast<int>(blockIdx.x);
    const int kvh = gx / n_g_tiles;
    const int g_tile_id = gx - kvh * n_g_tiles;
    const int g_base = g_tile_id * G_TILE;
    int g_cnt = gqa_ratio - g_base;
    if (g_cnt > G_TILE) g_cnt = G_TILE;

    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 1;

    const int64_t raw_seq = seq_is_i64
        ? reinterpret_cast<const int64_t*>(seq_lens_ptr)[b]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_lens_ptr)[b]);
    const int max_logical = max_blocks * page_size;
    const int eff_seq = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_logical ? max_logical : raw_seq));

    int t_start, t_end;
    if (page_size == 16 && num_splits > 1) {
        const int total_pages = (eff_seq + 15) >> 4;
        const int p_start = static_cast<int>(
            (static_cast<int64_t>(total_pages) * split_id) / num_splits);
        const int p_end = static_cast<int>(
            (static_cast<int64_t>(total_pages) * (split_id + 1)) / num_splits);
        t_start = p_start << 4;
        if (t_start > eff_seq) t_start = eff_seq;
        t_end = p_end << 4;
        if (t_end > eff_seq) t_end = eff_seq;
    } else {
        t_start = static_cast<int>(
            (static_cast<int64_t>(eff_seq) * split_id) / num_splits);
        t_end = static_cast<int>(
            (static_cast<int64_t>(eff_seq) * (split_id + 1)) / num_splits);
    }

    __shared__ __align__(16) __half sh_acc[R4_ATTN_THREADS * 16];
    __shared__ float sh_w[R4_MERGE_MAX_SPLITS];
    __shared__ __align__(16) float sh_out[512];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ int sh_is_last;
    __shared__ float2 sh_carrier_cs[HAS_CARRIER ? (G_TILE * 256) : 1];
    __shared__ float2 sh_step_cs[HAS_CARRIER ? 256 : 1];

    if (t_start < t_end) {
        __half2 acc[G_TILE][8];
        float m_p[G_TILE];
        float l_p[G_TILE];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < G_TILE; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = h_zero;
        }

        // SM120 Register Recycling scope.
        {
            const int32_t* bt_row = block_table + static_cast<int64_t>(b) * max_blocks;

            uint32_t q_pk[G_TILE][4];
            float q_sc[G_TILE];
            float q_bias[G_TILE];
            uint32_t q_pk_lo[DUAL_RES_Q ? G_TILE : 1][4];
            float q_sc_lo[DUAL_RES_Q ? G_TILE : 1];
            float q_bias_lo[DUAL_RES_Q ? G_TILE : 1];

            if constexpr (HAS_CARRIER) {
                for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                    const double d_ang =
                        static_cast<double>(n_toks) * static_cast<double>(rope_inv_freq[j]);
                    sh_step_cs[j] = make_float2(
                        static_cast<float>(cos(d_ang)), static_cast<float>(sin(d_ang)));
                }
                const float* bk_h = carrier_bk + static_cast<int64_t>(kvh) * carrier_head_dim;
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        const float* src_q = q_in + q_slot * dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_out[d] = src_q[d];
                        }
                        __syncthreads();
                        if (q_is_rotated) {
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                                const float q0 = sh_out[j];
                                const float q1 = sh_out[j + rope_half];
                                const float b0 = bk_h[j];
                                const float b1 = bk_h[j + rope_half];
                                sh_carrier_cs[p * rope_half + j] = make_float2(
                                    fmaf(q0, b0, q1 * b1) * attn_scale_log2,
                                    fmaf(q1, b0, -q0 * b1) * attn_scale_log2);
                            }
                            __syncthreads();
                        } else {
                            for (int j = tid; j < rope_half; j += R4_ATTN_THREADS) {
                                const float q0 = sh_out[j];
                                const float q1 = sh_out[j + rope_half];
                                const float b0 = bk_h[j];
                                const float b1 = bk_h[j + rope_half];
                                sh_carrier_cs[p * rope_half + j] = make_float2(
                                    fmaf(q0, b0, q1 * b1) * attn_scale_log2,
                                    fmaf(q1, b0, -q0 * b1) * attn_scale_log2);
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                            if (p + 1 < g_cnt) __syncthreads();
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                        if constexpr (DUAL_RES_Q) {
                            q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                            q_sc_lo[p] = 0.0f;
                            q_bias_lo[p] = 0.0f;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    if (p < g_cnt) {
                        const int64_t q_slot =
                            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + p;
                        if (q_is_rotated) {
                            const float4* qp4 = reinterpret_cast<const float4*>(q_in + q_slot * dim + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                        } else {
                            const float* src_q = q_in + q_slot * dim;
                            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                                sh_out[d] = src_q[d];
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_out, dim, lane);
                            }
                            __syncthreads();
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_out + blk * 16);
                            if constexpr (DUAL_RES_Q) {
                                r4_quantize_q16_dual<K_BITS>(
                                    qp4, attn_scale_log2,
                                    q_pk[p], q_sc[p], q_bias[p],
                                    q_pk_lo[p], q_sc_lo[p], q_bias_lo[p]);
                            } else {
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            }
                            if (p + 1 < g_cnt) __syncthreads();
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                        if constexpr (DUAL_RES_Q) {
                            q_pk_lo[p][0] = q_pk_lo[p][1] = q_pk_lo[p][2] = q_pk_lo[p][3] = 0u;
                            q_sc_lo[p] = 0.0f;
                            q_bias_lo[p] = 0.0f;
                        }
                    }
                }
            }

            float cos_cur[HAS_CARRIER ? 8 : 1];
            float sin_cur[HAS_CARRIER ? 8 : 1];
            int carrier_step = 0;
            if constexpr (HAS_CARRIER) {
                const double t0_d = static_cast<double>(t_start + grp);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = blk + k * lanes_per_tok;
                    if (j < rope_half) {
                        const double ang = t0_d * static_cast<double>(rope_inv_freq[j]);
                        cos_cur[k] = static_cast<float>(cos(ang));
                        sin_cur[k] = static_cast<float>(sin(ang));
                    } else {
                        cos_cur[k] = 1.0f;
                        sin_cur[k] = 0.0f;
                    }
                }
            }

            // Hoist block_table[l_blk] lookup once per logical page (warp-uniform when page_size==16).
            int cached_lblk = -1;
            int64_t cached_page_base = -1;

            int t_cur = t_start + grp;
            int64_t slot_cur = r4_paged_token_slot_cached(
                bt_row, t_cur, t_end, page_size, num_blocks, n_kv_heads, kvh,
                cached_lblk, cached_page_base);
            uint2 kw_cur = make_uint2(0u, 0u);
            __half ks_cur_h = __float2half(0.0f);
            if (slot_cur >= 0) {
                ks_cur_h = k_pool_scales[slot_cur * n_groups + sc_grp];
                if constexpr (K_BITS == 4) {
                    kw_cur = r4_ldg_u2(
                        reinterpret_cast<const uint2*>(k_pool_packed + slot_cur * k_bpt) + blk);
                } else {
                    kw_cur.x = r4_ldg_u32(
                        reinterpret_cast<const uint32_t*>(k_pool_packed + slot_cur * k_bpt) + blk);
                }
            }

            #pragma unroll 1
            for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
                const int t_v = t_cur;
                const int64_t slot_v = slot_cur;
                const bool active_v = (slot_v >= 0);

                float score[G_TILE];
                uint32_t head_mask = 0u;
                {
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    float ks = 0.0f;
                    if (active_v) {
                        ks = __half2float(ks_cur_h);
                        if constexpr (K_BITS == 4) {
                            k0 = kw_cur.x & 0x0F0F0F0Fu;
                            k1 = (kw_cur.x >> 4) & 0x0F0F0F0Fu;
                            k2 = kw_cur.y & 0x0F0F0F0Fu;
                            k3 = (kw_cur.y >> 4) & 0x0F0F0F0Fu;
                        } else {
                            const uint32_t kw = kw_cur.x;
                            k0 = kw & 0x03030303u;
                            k1 = (kw >> 2) & 0x03030303u;
                            k2 = (kw >> 4) & 0x03030303u;
                            k3 = (kw >> 6) & 0x03030303u;
                        }
                    }

                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        float dot = 0.0f;
                        if (active_v && p < g_cnt) {
                            int32_t idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                            idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                            idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                            idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                            dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p];
                            if constexpr (DUAL_RES_Q) {
                                int32_t idot_lo = r4_dp4a_u8s8(k0, q_pk_lo[p][0], 0);
                                idot_lo = r4_dp4a_u8s8(k1, q_pk_lo[p][1], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k2, q_pk_lo[p][2], idot_lo);
                                idot_lo = r4_dp4a_u8s8(k3, q_pk_lo[p][3], idot_lo);
                                dot = fmaf(static_cast<float>(idot_lo) + q_bias_lo[p], q_sc_lo[p], dot);
                            }
                            dot *= ks;
                            if constexpr (HAS_CARRIER) {
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    const int j = blk + k * lanes_per_tok;
                                    if (j >= rope_half) break;
                                    const float2 cs = sh_carrier_cs[p * rope_half + j];
                                    dot = fmaf(cs.x, cos_cur[k], fmaf(cs.y, sin_cur[k], dot));
                                }
                            }
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                        if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                        if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                        score[p] = dot;
                        if (active_v && p < g_cnt) {
                            if (l_p[p] == 0.0f || (dot - m_p[p]) >= R4_VSKIP_LOG2) {
                                head_mask |= (1u << p);
                            }
                        }
                    }

                    if constexpr (HAS_CARRIER) {
                        ++carrier_step;
                        const bool do_renorm = ((carrier_step & 63) == 0);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int j = blk + k * lanes_per_tok;
                            if (j >= rope_half) break;
                            const float2 st = sh_step_cs[j];
                            const float c0 = cos_cur[k];
                            const float s0 = sin_cur[k];
                            float nc = fmaf(c0, st.x, -s0 * st.y);
                            float ns = fmaf(s0, st.x,  c0 * st.y);
                            if (do_renorm) {
                                const float inv_n = rsqrtf(fmaf(nc, nc, ns * ns));
                                nc *= inv_n;
                                ns *= inv_n;
                            }
                            cos_cur[k] = nc;
                            sin_cur[k] = ns;
                        }
                    }
                }

                t_cur = t_v + n_toks;
                slot_cur = r4_paged_token_slot_cached(
                    bt_row, t_cur, t_end, page_size, num_blocks, n_kv_heads, kvh,
                    cached_lblk, cached_page_base);
                if (slot_cur >= 0) {
                    ks_cur_h = k_pool_scales[slot_cur * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw_cur = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(k_pool_packed + slot_cur * k_bpt) + blk);
                    } else {
                        kw_cur.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(k_pool_packed + slot_cur * k_bpt) + blk);
                    }
                }

                if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                    if (head_mask != 0u) {
                        const float vs = __half2float(v_pool_scales[slot_v * n_groups + sc_grp]);
                        uint2 vw = make_uint2(0u, 0u);
                        if constexpr (V_BITS == 4) {
                            vw = r4_ldg_u2(
                                reinterpret_cast<const uint2*>(v_pool_packed + slot_v * v_bpt) + blk);
                        } else {
                            vw.x = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(v_pool_packed + slot_v * v_bpt) + blk);
                        }
                        __half2 vh[8];
                        r4_unpack_16_h2_word_perm<V_BITS>(vw, vh);
                        #pragma unroll
                        for (int p = 0; p < G_TILE; ++p) {
                            if ((head_mask & (1u << p)) != 0u) {
                                r4_online_softmax_update_h2<8>(
                                    score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                            }
                        }
                    }
                }
            }
        }

        // Intra-CTA merge across n_toks groups.
        #pragma unroll
        for (int g_loc = 0; g_loc < G_TILE; ++g_loc) {
            if (g_loc >= g_cnt) break;
            const int qh = kvh * gqa_ratio + g_base + g_loc;
            const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
            if (blk == 0) {
                sh_m[grp] = m_p[g_loc];
                sh_l[grp] = l_p[g_loc];
            }
            __half2* dst_sh = reinterpret_cast<__half2*>(sh_acc + grp * dim + blk * 16);
            if constexpr (V_BITS == 4) {
                // De-permute lop3.b32 accumulator layout once at loop exit (bit-exact).
                dst_sh[0] = __lows2half2(acc[g_loc][0], acc[g_loc][1]);
                dst_sh[1] = __lows2half2(acc[g_loc][2], acc[g_loc][3]);
                dst_sh[2] = __highs2half2(acc[g_loc][0], acc[g_loc][1]);
                dst_sh[3] = __highs2half2(acc[g_loc][2], acc[g_loc][3]);
                dst_sh[4] = __lows2half2(acc[g_loc][4], acc[g_loc][5]);
                dst_sh[5] = __lows2half2(acc[g_loc][6], acc[g_loc][7]);
                dst_sh[6] = __highs2half2(acc[g_loc][4], acc[g_loc][5]);
                dst_sh[7] = __highs2half2(acc[g_loc][6], acc[g_loc][7]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_sh[i] = acc[g_loc][i];
                }
            }
            __syncthreads();

            if (tid < 32) {
                const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
                const float my_m = has_g ? sh_m[tid] : -1e30f;
                const float my_l = has_g ? sh_l[tid] : 0.0f;
                float m_blk = my_m;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
                }
                const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
                float l_blk = my_l * my_w;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
                }
                const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE / fmaxf(l_blk, 1e-12f)) : 0.0f;
                if (tid < n_toks) sh_w[tid] = my_w * inv_l;
                if (num_splits > 1 && tid == 0) {
                    const int64_t slot = q_slot * num_splits + split_id;
                    partial_m[slot] = m_blk;
                    partial_l[slot] = l_blk;
                }
            }
            __syncthreads();

            if (num_splits == 1) {
                const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
                const int n_q4 = dim >> 2;
                for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    for (int gg = 0; gg < n_toks; ++gg) {
                        const float w = sh_w[gg];
                        const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                        const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                        const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                        o0 = fmaf(f0.x, w, o0);
                        o1 = fmaf(f0.y, w, o1);
                        o2 = fmaf(f1.x, w, o2);
                        o3 = fmaf(f1.y, w, o3);
                    }
                    reinterpret_cast<float4*>(sh_out)[d4] = make_float4(o0, o1, o2, o3);
                }
                __syncthreads();
                r4_warp_fwht_finish(
                    sh_out, dim, tid,
                    nullptr, nullptr, 0, 0,
                    out_final + q_slot * dim,
                    nullptr, nullptr, 0, 0);
                if (g_loc + 1 < g_cnt) {
                    __syncthreads();
                }
                continue;
            }

            const int64_t slot = q_slot * num_splits + split_id;
            r4_write_partial_from_sh_acc(
                sh_acc, sh_w, partial_out, slot, dim, n_toks, tid, partial_is_fp16);
            if (g_loc + 1 < g_cnt) {
                __syncthreads();
            }
        }
    } else {
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t q_slot =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            if (num_splits == 1) {
                float* dst = out_final + q_slot * dim;
                for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
                continue;
            }
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, dim, tid, partial_is_fp16);
        }
    }

    if (num_splits == 1 || !single_launch_merge) {
        __syncthreads();
        r4_trigger_pdl();
        return;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int tile_slot = b * (n_kv_heads * n_g_tiles) + gx;
        const int prev = atomicAdd(&g_r4kv_split_done[tile_slot], 1);
        const int is_last = (prev == num_splits - 1) ? 1 : 0;
        if (is_last) {
            atomicExch(&g_r4kv_split_done[tile_slot], 0);
        }
        sh_is_last = is_last;
    }
    __syncthreads();
    if (!sh_is_last) {
        r4_trigger_pdl();
        return;
    }

    for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
        const int qh = kvh * gqa_ratio + g_base + g_loc;
        const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
        r4_cta_merge_head<0>(
            partial_out, partial_m, partial_l, partial_is_fp16,
            sh_w, sh_out,
            b, qh, q_slot, num_splits, num_splits, dim, tid, R4_ATTN_THREADS,
            out_final, nullptr, nullptr, nullptr,
            nullptr, 0, 0, 0, 0, 0);
    }
    __syncthreads();
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 7: Multi-Query (M_q in {2, 4, 8, 16}) Tree-Mask Paged/Contiguous R4KV Verify
//   Streams each prefix K/V block from HBM ONCE across all M_q queries simultaneously.
//   Uses lop3.b32 permuted V unpack and Split-KV merge with zero local stack spills.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void r4_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half_rn(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(val);
    }
}

template <int V_BITS>
__device__ __forceinline__ void r4_unpack_8_h2_word_perm(
    uint32_t vw_u32,
    __half2 out[4]) {
    if constexpr (V_BITS == 4) {
        const __half2 h_sub = __float2half2_rn(1032.0f);
        constexpr uint32_t MASK = 0x000F000Fu;
        constexpr uint32_t EXP = 0x64006400u;
        out[0] = __hsub2(r4_u32_to_h2(r4_lop3_ea(vw_u32,       MASK, EXP)), h_sub);
        out[1] = __hsub2(r4_u32_to_h2(r4_lop3_ea(vw_u32 >> 4,  MASK, EXP)), h_sub);
        out[2] = __hsub2(r4_u32_to_h2(r4_lop3_ea(vw_u32 >> 8,  MASK, EXP)), h_sub);
        out[3] = __hsub2(r4_u32_to_h2(r4_lop3_ea(vw_u32 >> 12, MASK, EXP)), h_sub);
    } else {
        r4_unpack_8_h2_word<2>(vw_u32, out);
    }
}

__device__ __forceinline__ int64_t r4_paged_token_slot_checked(
    const int32_t* __restrict__ bt_row,
    int t,
    int page_size,
    int max_blocks,
    int num_blocks,
    int n_kv_heads,
    int kvh) {
    if (t < 0) {
        return -1;
    }
    const int l_blk = (page_size == 16) ? (t >> 4) : (t / page_size);
    if (l_blk < 0 || l_blk >= max_blocks) {
        return -1;
    }
    const int p_off = (page_size == 16) ? (t & 15) : (t - l_blk * page_size);
    const int phys_blk = bt_row[l_blk];
    if (phys_blk < 0 || phys_blk >= num_blocks) {
        return -1;
    }
    return (static_cast<int64_t>(phys_blk) * n_kv_heads + kvh) * page_size + p_off;
}

template <int M_TILE, int N_H2, int V_BITS, int K>
__device__ __forceinline__ void r4_store_acc_k_to_smem(
    const __half2 acc[M_TILE][N_H2],
    const float m_p[M_TILE],
    const float l_p[M_TILE],
    uint16_t* __restrict__ sh_acc_dst,
    float* __restrict__ sh_m_dst,
    float* __restrict__ sh_l_dst,
    int grp,
    int blk,
    int dim) {
    if constexpr (K < M_TILE) {
        if (blk == 0) {
            sh_m_dst[grp] = m_p[K];
            sh_l_dst[grp] = l_p[K];
        }
        __half2* dst_sh = reinterpret_cast<__half2*>(
            reinterpret_cast<__half*>(sh_acc_dst) + grp * dim + blk * (N_H2 * 2));
        if constexpr (V_BITS == 4) {
            dst_sh[0] = __lows2half2(acc[K][0], acc[K][1]);
            dst_sh[1] = __lows2half2(acc[K][2], acc[K][3]);
            dst_sh[2] = __highs2half2(acc[K][0], acc[K][1]);
            dst_sh[3] = __highs2half2(acc[K][2], acc[K][3]);
            if constexpr (N_H2 == 8) {
                dst_sh[4] = __lows2half2(acc[K][4], acc[K][5]);
                dst_sh[5] = __lows2half2(acc[K][6], acc[K][7]);
                dst_sh[6] = __highs2half2(acc[K][4], acc[K][5]);
                dst_sh[7] = __highs2half2(acc[K][6], acc[K][7]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < N_H2; ++i) {
                dst_sh[i] = acc[K][i];
            }
        }
    }
}

template <int M_TILE, int N_H2, int V_BITS>
__device__ __forceinline__ void r4_dump_acc_to_smem_idx(
    int target_p,
    const __half2 acc[M_TILE][N_H2],
    const float m_p[M_TILE],
    const float l_p[M_TILE],
    uint16_t* __restrict__ sh_acc_dst,
    float* __restrict__ sh_m_dst,
    float* __restrict__ sh_l_dst,
    int grp,
    int blk,
    int dim) {
    switch (target_p) {
        case 0:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 0>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 1:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 1>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 2:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 2>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 3:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 3>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 4:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 4>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 5:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 5>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 6:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 6>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 7:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 7>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 8:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 8>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 9:  r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 9>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 10: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 10>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 11: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 11>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 12: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 12>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 13: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 13>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 14: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 14>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        case 15: r4_store_acc_k_to_smem<M_TILE, N_H2, V_BITS, 15>(acc, m_p, l_p, sh_acc_dst, sh_m_dst, sh_l_dst, grp, blk, dim); break;
        default: break;
    }
}

// Single-warp intra-CTA reduction directly into registers + fused FWHT/gate/int8 or partial write.
// Allows all 4 warps in a CTA to finalize 4 queries (dim <= 256) or 2 queries (dim == 512) in parallel.
__device__ __forceinline__ void r4_warp_reduce_and_finish_query(
    const uint16_t* __restrict__ sh_acc_q,
    const float* __restrict__ sh_m_q,
    const float* __restrict__ sh_l_q,
    int n_toks,
    int dim,
    int half_idx,
    int lane,
    int num_splits,
    int split_id,
    int partial_is_fp16,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t q_slot,
    const int8_t* __restrict__ o_signs_head,
    const void* __restrict__ attn_gate,
    int64_t gate_off,
    int gate_dtype,
    float* __restrict__ dst_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int o_sub64,
    int skip_o_fwht) {
    const bool has_g = (lane < n_toks) && (sh_l_q[lane] > 0.0f);
    const float my_m = has_g ? sh_m_q[lane] : -1e30f;
    const float my_l = has_g ? sh_l_q[lane] : 0.0f;
    float m_blk = my_m;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
    }
    const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
    float l_blk = my_l * my_w;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
    }
    const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE / fmaxf(l_blk, 1e-12f)) : 0.0f;
    const float w_lane = (lane < n_toks) ? (my_w * inv_l) : 0.0f;
    if (num_splits > 1 && half_idx == 0 && lane == 0) {
        const int64_t slot = q_slot * num_splits + split_id;
        partial_m[slot] = m_blk;
        partial_l[slot] = l_blk;
    }

    if (dim <= 128) {
        const bool active = (dim == 128) || (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc_q);
        const int n_q4 = dim >> 2;
        for (int gg = 0; gg < n_toks; ++gg) {
            const float w = __shfl_sync(0xFFFFFFFFu, w_lane, gg);
            if (active && w != 0.0f) {
                const uint2 sh_v = sh_u2[gg * n_q4 + lane];
                const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                v0 = fmaf(f0.x, w, v0);
                v1 = fmaf(f0.y, w, v1);
                v2 = fmaf(f1.x, w, v2);
                v3 = fmaf(f1.y, w, v3);
            }
        }
        if (num_splits == 1) {
            r4_warp_fwht_finish_4(
                v0, v1, v2, v3, dim, lane,
                o_signs_head, attn_gate, gate_off, gate_dtype,
                dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
        } else if (active) {
            const int64_t slot = q_slot * num_splits + split_id;
            if (partial_is_fp16) {
                __half* dst_h = reinterpret_cast<__half*>(partial_out) + slot * dim;
                const __half2 p0 = __floats2half2_rn(v0, v1);
                const __half2 p1 = __floats2half2_rn(v2, v3);
                reinterpret_cast<uint2*>(dst_h)[lane] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1));
            } else {
                float* dst_f = reinterpret_cast<float*>(partial_out) + slot * dim;
                reinterpret_cast<float4*>(dst_f)[lane] = make_float4(v0, v1, v2, v3);
            }
        }
    } else {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        const uint4* sh_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(sh_acc_q) + half_idx * 256);
        const int n_q8 = dim >> 3;
        for (int gg = 0; gg < n_toks; ++gg) {
            const float w = __shfl_sync(0xFFFFFFFFu, w_lane, gg);
            if (w != 0.0f) {
                const uint4 sh_v = sh_u4[gg * n_q8 + lane];
                const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                const float2 f2 = __half22float2(r4_u32_to_h2(sh_v.z));
                const float2 f3 = __half22float2(r4_u32_to_h2(sh_v.w));
                v0 = fmaf(f0.x, w, v0);
                v1 = fmaf(f0.y, w, v1);
                v2 = fmaf(f1.x, w, v2);
                v3 = fmaf(f1.y, w, v3);
                v4 = fmaf(f2.x, w, v4);
                v5 = fmaf(f2.y, w, v5);
                v6 = fmaf(f3.x, w, v6);
                v7 = fmaf(f3.y, w, v7);
            }
        }
        if (num_splits == 1) {
            r4_warp_fwht_finish_8(
                v0, v1, v2, v3, v4, v5, v6, v7, half_idx, lane,
                o_signs_head, attn_gate, gate_off, gate_dtype,
                dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
        } else {
            const int64_t slot = q_slot * num_splits + split_id;
            if (partial_is_fp16) {
                __half* dst_h = reinterpret_cast<__half*>(partial_out) + slot * dim + half_idx * 256;
                const __half2 p0 = __floats2half2_rn(v0, v1);
                const __half2 p1 = __floats2half2_rn(v2, v3);
                const __half2 p2 = __floats2half2_rn(v4, v5);
                const __half2 p3 = __floats2half2_rn(v6, v7);
                reinterpret_cast<uint4*>(dst_h)[lane] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1),
                    *reinterpret_cast<const uint32_t*>(&p2),
                    *reinterpret_cast<const uint32_t*>(&p3));
            } else {
                float* dst_f = reinterpret_cast<float*>(partial_out) + slot * dim + half_idx * 256;
                reinterpret_cast<float4*>(dst_f)[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
                reinterpret_cast<float4*>(dst_f)[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
            }
        }
    }
}

// Single-warp coherent split-K merge for num_splits <= 32 directly into registers + FWHT finish.
__device__ __forceinline__ void r4_warp_merge_splits_le32_and_finish(
    const void* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int partial_is_fp16,
    int64_t q_slot,
    int num_splits,
    int dim,
    int half_idx,
    int lane,
    const int8_t* __restrict__ o_signs_head,
    const void* __restrict__ attn_gate,
    int64_t gate_off,
    int gate_dtype,
    float* __restrict__ dst_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int o_sub64,
    int skip_o_fwht) {
    const float* m_ptr = partial_m + q_slot * num_splits;
    const float* l_ptr = partial_l + q_slot * num_splits;

    const bool has_s = (lane < num_splits);
    const float ls = has_s ? r4_ldcg_f32(l_ptr + lane) : 0.0f;
    const bool active_s = has_s && (ls > 0.0f);
    const float ms = active_s ? r4_ldcg_f32(m_ptr + lane) : -1e30f;

    float m_tot = ms;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        m_tot = fmaxf(m_tot, __shfl_xor_sync(0xFFFFFFFFu, m_tot, delta));
    }
    const float ws_raw = active_s ? (ls * r4_fast_exp2f(ms - m_tot)) : 0.0f;
    float l_tot = ws_raw;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, delta);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1e-12f)) : 0.0f;
    const float w_lane = ws_raw * inv_l;

    if (dim <= 128) {
        const bool active = (dim == 128) || (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (partial_is_fp16) {
            const __half* p_base_h =
                reinterpret_cast<const __half*>(partial_out) + q_slot * num_splits * dim;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = __shfl_sync(0xFFFFFFFFu, w_lane, s);
                if (active && ws != 0.0f) {
                    const uint2 raw = r4_ldcg_u2(
                        reinterpret_cast<const uint2*>(p_base_h + static_cast<int64_t>(s) * dim) + lane);
                    const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
                    const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
                    v0 = fmaf(f0.x, ws, v0);
                    v1 = fmaf(f0.y, ws, v1);
                    v2 = fmaf(f1.x, ws, v2);
                    v3 = fmaf(f1.y, ws, v3);
                }
            }
        } else {
            const float* p_base_f =
                reinterpret_cast<const float*>(partial_out) + q_slot * num_splits * dim;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = __shfl_sync(0xFFFFFFFFu, w_lane, s);
                if (active && ws != 0.0f) {
                    const float4 raw = r4_ldcg_f4(
                        reinterpret_cast<const float4*>(p_base_f + static_cast<int64_t>(s) * dim) + lane);
                    v0 = fmaf(raw.x, ws, v0);
                    v1 = fmaf(raw.y, ws, v1);
                    v2 = fmaf(raw.z, ws, v2);
                    v3 = fmaf(raw.w, ws, v3);
                }
            }
        }
        r4_warp_fwht_finish_4(
            v0, v1, v2, v3, dim, lane,
            o_signs_head, attn_gate, gate_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    } else {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        if (partial_is_fp16) {
            const __half* p_base_h =
                reinterpret_cast<const __half*>(partial_out) + q_slot * num_splits * dim + half_idx * 256;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = __shfl_sync(0xFFFFFFFFu, w_lane, s);
                if (ws != 0.0f) {
                    const uint4 raw = r4_ldcg_u4(
                        reinterpret_cast<const uint4*>(p_base_h + static_cast<int64_t>(s) * dim) + lane);
                    const float2 f0 = __half22float2(r4_u32_to_h2(raw.x));
                    const float2 f1 = __half22float2(r4_u32_to_h2(raw.y));
                    const float2 f2 = __half22float2(r4_u32_to_h2(raw.z));
                    const float2 f3 = __half22float2(r4_u32_to_h2(raw.w));
                    v0 = fmaf(f0.x, ws, v0);
                    v1 = fmaf(f0.y, ws, v1);
                    v2 = fmaf(f1.x, ws, v2);
                    v3 = fmaf(f1.y, ws, v3);
                    v4 = fmaf(f2.x, ws, v4);
                    v5 = fmaf(f2.y, ws, v5);
                    v6 = fmaf(f3.x, ws, v6);
                    v7 = fmaf(f3.y, ws, v7);
                }
            }
        } else {
            const float* p_base_f =
                reinterpret_cast<const float*>(partial_out) + q_slot * num_splits * dim + half_idx * 256;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = __shfl_sync(0xFFFFFFFFu, w_lane, s);
                if (ws != 0.0f) {
                    const float4 r0 = r4_ldcg_f4(
                        reinterpret_cast<const float4*>(p_base_f + static_cast<int64_t>(s) * dim) + lane * 2 + 0);
                    const float4 r1 = r4_ldcg_f4(
                        reinterpret_cast<const float4*>(p_base_f + static_cast<int64_t>(s) * dim) + lane * 2 + 1);
                    v0 = fmaf(r0.x, ws, v0);
                    v1 = fmaf(r0.y, ws, v1);
                    v2 = fmaf(r0.z, ws, v2);
                    v3 = fmaf(r0.w, ws, v3);
                    v4 = fmaf(r1.x, ws, v4);
                    v5 = fmaf(r1.y, ws, v5);
                    v6 = fmaf(r1.z, ws, v6);
                    v7 = fmaf(r1.w, ws, v7);
                }
            }
        }
        r4_warp_fwht_finish_8(
            v0, v1, v2, v3, v4, v5, v6, v7, half_idx, lane,
            o_signs_head, attn_gate, gate_off, gate_dtype,
            dst_f32, dst_i8, dst_sc, o_sub64, skip_o_fwht);
    }
}

template <int K_BITS, int V_BITS, int M_TILE, bool IS_PAGED, bool Q_IN_SMEM = (M_TILE >= 4)>
__global__ void __launch_bounds__(R4_ATTN_THREADS, (M_TILE >= 8) ? 2 : ((M_TILE >= 4) ? 3 : 4))
r4kv_multiq_tree_verify_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ prefix_len_ptr,
    const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ k_tree,
    const void* __restrict__ v_tree,
    const int32_t* __restrict__ block_table,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int64_t gate_m_stride,
    int o_sub64,
    int skip_o_fwht,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int m_tile_size,
    int n_m_tiles,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int prefix_is_i64,
    int prefix_per_batch,
    int tree_mask_per_batch,
    int tree_kv_dtype,
    int num_splits,
    int q_is_rotated,
    float attn_scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    const int bx = static_cast<int>(blockIdx.x);
    const int qh = (n_m_tiles == 1) ? bx : (bx / n_m_tiles);
    const int m_tile_idx = (n_m_tiles == 1) ? 0 : (bx - qh * n_m_tiles);
    const int m_offset = m_tile_idx * m_tile_size;
    const int m_rem = m_tok - m_offset;
    const int m_chunk = (m_rem < m_tile_size) ? m_rem : m_tile_size;
    if (m_chunk <= 0) {
        r4_trigger_pdl();
        return;
    }

    const int kvh = qh / gqa_ratio;
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 1;

    const int pref_idx = (prefix_per_batch != 0) ? b : 0;
    const int64_t raw_pref = prefix_is_i64
        ? reinterpret_cast<const int64_t*>(prefix_len_ptr)[pref_idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(prefix_len_ptr)[pref_idx]);
    const int max_logical = IS_PAGED ? (max_blocks * page_size) : max_seq_len;
    const int prefix_len = static_cast<int>(
        raw_pref < 0 ? 0 : (raw_pref > max_logical ? max_logical : raw_pref));

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(prefix_len) * split_id) / num_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(prefix_len) * (split_id + 1)) / num_splits);
    const bool do_tree = (split_id == 0);

    static constexpr int EP_BATCH = (M_TILE < 4) ? M_TILE : 4;
    __shared__ __align__(16) union {
        struct {
            float tmp_vec[512];
            uint4 q_pk[Q_IN_SMEM ? M_TILE : 1][Q_IN_SMEM ? 32 : 1];
            float2 q_sb[Q_IN_SMEM ? M_TILE : 1][Q_IN_SMEM ? 32 : 1];
        } kv;
        struct {
            uint16_t acc[EP_BATCH][R4_ATTN_THREADS * 16];
            float m[EP_BATCH][32];
            float l[EP_BATCH][32];
        } ep;
        struct {
            float out[512];
            float w[R4_MERGE_MAX_SPLITS];
        } mg;
    } sh_u;
    __shared__ uint32_t sh_mask[16];
    __shared__ float sh_tree_sc[16];
    __shared__ int sh_is_last;

    if (tid < m_chunk) {
        const int p_global = m_offset + tid;
        if (tree_mask != nullptr) {
            const int m_off = (tree_mask_per_batch != 0) ? (b * m_tok + p_global) : p_global;
            sh_mask[tid] = tree_mask[m_off];
        } else {
            sh_mask[tid] = (1u << (p_global + 1)) - 1u;
        }
    }
    __syncthreads();

    uint32_t tile_tree_mask = 0u;
    #pragma unroll
    for (int p = 0; p < M_TILE; ++p) {
        if (p < m_chunk) tile_tree_mask |= sh_mask[p];
    }

    const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
    const int8_t* o_signs_head =
        (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * dim) : nullptr;

    if (t_start < t_end || do_tree) {
        __half2 acc[M_TILE][8];
        float m_p[M_TILE];
        float l_p[M_TILE];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < M_TILE; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = h_zero;
        }

        {
            const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
            const int32_t* bt_row = IS_PAGED
                ? (block_table + static_cast<int64_t>(b) * max_blocks)
                : nullptr;

            uint32_t q_pk[Q_IN_SMEM ? 1 : M_TILE][4];
            float q_sc[Q_IN_SMEM ? 1 : M_TILE];
            float q_bias[Q_IN_SMEM ? 1 : M_TILE];

            if constexpr (Q_IN_SMEM) {
                if (q_is_rotated) {
                    // Parallel Q quantization across all 128 threads (n_toks queries per step).
                    for (int p = grp; p < M_TILE; p += n_toks) {
                        if (p < m_chunk) {
                            const int64_t q_slot =
                                (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                            const float4* qp4 = reinterpret_cast<const float4*>(
                                q_in + q_slot * dim + blk * 16);
                            uint32_t pk_tmp[4];
                            float sc_tmp, bias_tmp;
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                            sh_u.kv.q_pk[p][blk] = make_uint4(pk_tmp[0], pk_tmp[1], pk_tmp[2], pk_tmp[3]);
                            sh_u.kv.q_sb[p][blk] = make_float2(sc_tmp, bias_tmp);
                        } else {
                            sh_u.kv.q_pk[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                            sh_u.kv.q_sb[p][blk] = make_float2(0.0f, 0.0f);
                        }
                    }
                    __syncthreads();
                } else {
                    #pragma unroll 1
                    for (int p = 0; p < M_TILE; ++p) {
                        if (p < m_chunk) {
                            const int64_t q_slot =
                                (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                            const float* src_q = q_in + q_slot * dim;
                            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                                sh_u.kv.tmp_vec[d] = src_q[d];
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                            }
                            __syncthreads();
                            if (tid < lanes_per_tok) {
                                const float4* qp4 = reinterpret_cast<const float4*>(sh_u.kv.tmp_vec + blk * 16);
                                uint32_t pk_tmp[4];
                                float sc_tmp, bias_tmp;
                                r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                                sh_u.kv.q_pk[p][blk] = make_uint4(pk_tmp[0], pk_tmp[1], pk_tmp[2], pk_tmp[3]);
                                sh_u.kv.q_sb[p][blk] = make_float2(sc_tmp, bias_tmp);
                            }
                            __syncthreads();
                        } else if (tid < lanes_per_tok) {
                            sh_u.kv.q_pk[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                            sh_u.kv.q_sb[p][blk] = make_float2(0.0f, 0.0f);
                        }
                    }
                    __syncthreads();
                }
            } else {
                #pragma unroll
                for (int p = 0; p < M_TILE; ++p) {
                    if (p < m_chunk) {
                        const int64_t q_slot =
                            (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                        if (q_is_rotated) {
                            const float4* qp4 = reinterpret_cast<const float4*>(
                                q_in + q_slot * dim + blk * 16);
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                        } else {
                            const float* src_q = q_in + q_slot * dim;
                            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                                sh_u.kv.tmp_vec[d] = src_q[d];
                            }
                            __syncthreads();
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                            }
                            __syncthreads();
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_u.kv.tmp_vec + blk * 16);
                            r4_quantize_q16<K_BITS>(qp4, attn_scale_log2, q_pk[p], q_sc[p], q_bias[p]);
                            __syncthreads();
                        }
                    } else {
                        q_pk[p][0] = q_pk[p][1] = q_pk[p][2] = q_pk[p][3] = 0u;
                        q_sc[p] = 0.0f;
                        q_bias[p] = 0.0f;
                    }
                }
            }

            // Phase 1: Shared prefix [t_start .. t_end) streamed ONCE across all M_TILE queries.
            if (t_start < t_end) {
                int t_cur = t_start + grp;
                int64_t slot_cur = -1;
                if (t_cur < t_end) {
                    slot_cur = IS_PAGED
                        ? r4_paged_token_slot_checked(bt_row, t_cur, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                        : (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_cur);
                }
                uint2 kw_cur = make_uint2(0u, 0u);
                __half ks_cur_h = __float2half(0.0f);
                if (slot_cur >= 0) {
                    ks_cur_h = k_scales[slot_cur * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw_cur = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(k_packed + slot_cur * k_bpt) + blk);
                    } else {
                        kw_cur.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(k_packed + slot_cur * k_bpt) + blk);
                    }
                }

                #pragma unroll 1
                for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
                    const int t_v = t_cur;
                    const int64_t slot_v = slot_cur;
                    const bool active_v = (slot_v >= 0);

                    float score[M_TILE];
                    uint32_t head_mask = 0u;
                    {
                        uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                        float ks = 0.0f;
                        if (active_v) {
                            ks = __half2float(ks_cur_h);
                            if constexpr (K_BITS == 4) {
                                k0 = kw_cur.x & 0x0F0F0F0Fu;
                                k1 = (kw_cur.x >> 4) & 0x0F0F0F0Fu;
                                k2 = kw_cur.y & 0x0F0F0F0Fu;
                                k3 = (kw_cur.y >> 4) & 0x0F0F0F0Fu;
                            } else {
                                const uint32_t kw = kw_cur.x;
                                k0 = kw & 0x03030303u;
                                k1 = (kw >> 2) & 0x03030303u;
                                k2 = (kw >> 4) & 0x03030303u;
                                k3 = (kw >> 6) & 0x03030303u;
                            }
                        }

                        #pragma unroll
                        for (int p = 0; p < M_TILE; ++p) {
                            float dot = 0.0f;
                            if (active_v && p < m_chunk) {
                                int32_t idot;
                                if constexpr (Q_IN_SMEM) {
                                    const uint4 qpk = sh_u.kv.q_pk[p][blk];
                                    const float2 qsb = sh_u.kv.q_sb[p][blk];
                                    idot = r4_dp4a_u8s8(k0, qpk.x, 0);
                                    idot = r4_dp4a_u8s8(k1, qpk.y, idot);
                                    idot = r4_dp4a_u8s8(k2, qpk.z, idot);
                                    idot = r4_dp4a_u8s8(k3, qpk.w, idot);
                                    dot = (static_cast<float>(idot) + qsb.y) * qsb.x * ks;
                                } else {
                                    idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                    idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                    idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                                    idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                                    dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p] * ks;
                                }
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            score[p] = dot;
                            if (active_v && p < m_chunk) {
                                if (l_p[p] == 0.0f || (dot - m_p[p]) >= R4_VSKIP_LOG2) {
                                    head_mask |= (1u << p);
                                }
                            }
                        }
                    }

                    t_cur = t_v + n_toks;
                    slot_cur = -1;
                    if (t_cur < t_end) {
                        slot_cur = IS_PAGED
                            ? r4_paged_token_slot_checked(bt_row, t_cur, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                            : (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_cur);
                    }
                    if (slot_cur >= 0) {
                        ks_cur_h = k_scales[slot_cur * n_groups + sc_grp];
                        if constexpr (K_BITS == 4) {
                            kw_cur = r4_ldg_u2(
                                reinterpret_cast<const uint2*>(k_packed + slot_cur * k_bpt) + blk);
                        } else {
                            kw_cur.x = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(k_packed + slot_cur * k_bpt) + blk);
                        }
                    }

                    if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                        if (head_mask != 0u) {
                            const float vs = __half2float(v_scales[slot_v * n_groups + sc_grp]);
                            uint2 vw = make_uint2(0u, 0u);
                            if constexpr (V_BITS == 4) {
                                vw = r4_ldg_u2(
                                    reinterpret_cast<const uint2*>(v_packed + slot_v * v_bpt) + blk);
                            } else {
                                vw.x = r4_ldg_u32(
                                    reinterpret_cast<const uint32_t*>(v_packed + slot_v * v_bpt) + blk);
                            }
                            __half2 vh[8];
                            r4_unpack_16_h2_word_perm<V_BITS>(vw, vh);
                            #pragma unroll
                            for (int p = 0; p < M_TILE; ++p) {
                                if ((head_mask & (1u << p)) != 0u) {
                                    r4_online_softmax_update_h2<8>(
                                        score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                    }
                }
            }

            // Phase 2: Tree tokens [0 .. m_tok - 1] gated by sh_mask[p] (split_id == 0 only).
            if (do_tree && tile_tree_mask != 0u) {
                if (k_tree == nullptr) {
                    #pragma unroll 1
                    for (int j_base = 0; j_base < m_tok; j_base += n_toks) {
                        if ((tile_tree_mask >> j_base) == 0u) break;
                        const int j = j_base + grp;
                        const bool active_j = (j < m_tok) && (((tile_tree_mask >> j) & 1u) != 0u);
                        int64_t slot_j = -1;
                        if (active_j) {
                            const int t_tree = prefix_len + j;
                            slot_j = IS_PAGED
                                ? r4_paged_token_slot_checked(bt_row, t_tree, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                                : (t_tree < max_seq_len ? (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_tree) : -1);
                        }

                        float score[M_TILE];
                        uint32_t head_mask = 0u;
                        {
                            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                            float ks = 0.0f;
                            if (slot_j >= 0) {
                                ks = __half2float(k_scales[slot_j * n_groups + sc_grp]);
                                if constexpr (K_BITS == 4) {
                                    const uint2 kw = r4_ldg_u2(
                                        reinterpret_cast<const uint2*>(k_packed + slot_j * k_bpt) + blk);
                                    k0 = kw.x & 0x0F0F0F0Fu;
                                    k1 = (kw.x >> 4) & 0x0F0F0F0Fu;
                                    k2 = kw.y & 0x0F0F0F0Fu;
                                    k3 = (kw.y >> 4) & 0x0F0F0F0Fu;
                                } else {
                                    const uint32_t kw = r4_ldg_u32(
                                        reinterpret_cast<const uint32_t*>(k_packed + slot_j * k_bpt) + blk);
                                    k0 = kw & 0x03030303u;
                                    k1 = (kw >> 2) & 0x03030303u;
                                    k2 = (kw >> 4) & 0x03030303u;
                                    k3 = (kw >> 6) & 0x03030303u;
                                }
                            }

                            #pragma unroll
                            for (int p = 0; p < M_TILE; ++p) {
                                const bool allowed = (slot_j >= 0) && (p < m_chunk) &&
                                    (((sh_mask[p] >> j) & 1u) != 0u);
                                float dot = 0.0f;
                                if (allowed) {
                                    int32_t idot;
                                    if constexpr (Q_IN_SMEM) {
                                        const uint4 qpk = sh_u.kv.q_pk[p][blk];
                                        const float2 qsb = sh_u.kv.q_sb[p][blk];
                                        idot = r4_dp4a_u8s8(k0, qpk.x, 0);
                                        idot = r4_dp4a_u8s8(k1, qpk.y, idot);
                                        idot = r4_dp4a_u8s8(k2, qpk.z, idot);
                                        idot = r4_dp4a_u8s8(k3, qpk.w, idot);
                                        dot = (static_cast<float>(idot) + qsb.y) * qsb.x * ks;
                                    } else {
                                        idot = r4_dp4a_u8s8(k0, q_pk[p][0], 0);
                                        idot = r4_dp4a_u8s8(k1, q_pk[p][1], idot);
                                        idot = r4_dp4a_u8s8(k2, q_pk[p][2], idot);
                                        idot = r4_dp4a_u8s8(k3, q_pk[p][3], idot);
                                        dot = (static_cast<float>(idot) + q_bias[p]) * q_sc[p] * ks;
                                    }
                                }
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                                if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                                if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                                if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                                score[p] = dot;
                                if (allowed) {
                                    head_mask |= (1u << p);
                                }
                            }
                        }

                        if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                            if (head_mask != 0u) {
                                const float vs = __half2float(v_scales[slot_j * n_groups + sc_grp]);
                                uint2 vw = make_uint2(0u, 0u);
                                if constexpr (V_BITS == 4) {
                                    vw = r4_ldg_u2(
                                        reinterpret_cast<const uint2*>(v_packed + slot_j * v_bpt) + blk);
                                } else {
                                    vw.x = r4_ldg_u32(
                                        reinterpret_cast<const uint32_t*>(v_packed + slot_j * v_bpt) + blk);
                                }
                                __half2 vh[8];
                                r4_unpack_16_h2_word_perm<V_BITS>(vw, vh);
                                #pragma unroll
                                for (int p = 0; p < M_TILE; ++p) {
                                    if ((head_mask & (1u << p)) != 0u) {
                                        r4_online_softmax_update_h2<8>(
                                            score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int j = 0; j < m_tok; ++j) {
                        if (((tile_tree_mask >> j) & 1u) == 0u) continue;
                        uint32_t any_p = 0u;
                        #pragma unroll
                        for (int p = 0; p < M_TILE; ++p) {
                            if (p < m_chunk && (((sh_mask[p] >> j) & 1u) != 0u)) {
                                any_p |= (1u << p);
                            }
                        }
                        if (any_p == 0u) continue;

                        const int64_t tree_base =
                            ((static_cast<int64_t>(b) * n_kv_heads + kvh) * m_tok + j) * head_dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_u.kv.tmp_vec[d] = (d < head_dim)
                                ? r4_load_typed(k_tree, tree_base + d, tree_kv_dtype)
                                : 0.0f;
                        }
                        __syncthreads();
                        if (q_is_rotated) {
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                            }
                            __syncthreads();
                        }

                        #pragma unroll
                        for (int p = 0; p < M_TILE; ++p) {
                            float dot = 0.0f;
                            if (grp == 0 && ((any_p & (1u << p)) != 0u)) {
                                const int64_t q_slot =
                                    (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                                const float* q_row = q_in + q_slot * dim + blk * 16;
                                const float* k_row = sh_u.kv.tmp_vec + blk * 16;
                                #pragma unroll
                                for (int i = 0; i < 16; ++i) {
                                    dot = fmaf(q_row[i], k_row[i], dot);
                                }
                                dot *= attn_scale_log2;
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            if (tid == 0) {
                                sh_tree_sc[p] = dot;
                            }
                        }
                        __syncthreads();

                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_u.kv.tmp_vec[d] = (d < head_dim)
                                ? r4_load_typed(v_tree, tree_base + d, tree_kv_dtype)
                                : 0.0f;
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                        }
                        __syncthreads();

                        if (grp == 0) {
                            __half2 vh[8];
                            const float* v_row = sh_u.kv.tmp_vec + blk * 16;
                            if constexpr (V_BITS == 4) {
                                vh[0] = __floats2half2_rn(v_row[0],  v_row[4]);
                                vh[1] = __floats2half2_rn(v_row[1],  v_row[5]);
                                vh[2] = __floats2half2_rn(v_row[2],  v_row[6]);
                                vh[3] = __floats2half2_rn(v_row[3],  v_row[7]);
                                vh[4] = __floats2half2_rn(v_row[8],  v_row[12]);
                                vh[5] = __floats2half2_rn(v_row[9],  v_row[13]);
                                vh[6] = __floats2half2_rn(v_row[10], v_row[14]);
                                vh[7] = __floats2half2_rn(v_row[11], v_row[15]);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    vh[i] = __floats2half2_rn(v_row[i * 2], v_row[i * 2 + 1]);
                                }
                            }
                            #pragma unroll
                            for (int p = 0; p < M_TILE; ++p) {
                                if ((any_p & (1u << p)) != 0u) {
                                    r4_online_softmax_update_h2<8>(
                                        sh_tree_sc[p], 1.0f, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Ensure all warps finish reading sh_u.kv before reusing SMEM for sh_u.ep.
        __syncthreads();

        // Parallel 4-warp intra-CTA merge + de-permute + register-resident FWHT finish.
        const int q_idx = (dim == 512) ? (warp_id >> 1) : warp_id;
        const int half_idx = (dim == 512) ? (warp_id & 1) : 0;
        if constexpr (M_TILE <= 2) {
            r4_store_acc_k_to_smem<M_TILE, 8, V_BITS, 0>(
                acc, m_p, l_p, sh_u.ep.acc[0], sh_u.ep.m[0], sh_u.ep.l[0], grp, blk, dim);
            if constexpr (M_TILE == 2) {
                if (1 < m_chunk) {
                    r4_store_acc_k_to_smem<M_TILE, 8, V_BITS, 1>(
                        acc, m_p, l_p, sh_u.ep.acc[1], sh_u.ep.m[1], sh_u.ep.l[1], grp, blk, dim);
                }
            }
            __syncthreads();
            if (q_idx < m_chunk) {
                const int p_global = m_offset + q_idx;
                const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                const int64_t gate_off = static_cast<int64_t>(b) * gate_b_stride +
                                         static_cast<int64_t>(qh) * gate_h_stride +
                                         static_cast<int64_t>(p_global) * gate_m_stride;
                r4_warp_reduce_and_finish_query(
                    sh_u.ep.acc[q_idx], sh_u.ep.m[q_idx], sh_u.ep.l[q_idx],
                    n_toks, dim, half_idx, lane,
                    num_splits, split_id, partial_is_fp16,
                    partial_out, partial_m, partial_l, q_slot,
                    o_signs_head, attn_gate, gate_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
                    (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
            }
        } else {
            const int batch_p = (dim == 512) ? 2 : 4;
            #pragma unroll 1
            for (int p_base = 0; p_base < m_chunk; p_base += batch_p) {
                #pragma unroll 1
                for (int q = 0; q < batch_p; ++q) {
                    const int p = p_base + q;
                    if (p < m_chunk) {
                        r4_dump_acc_to_smem_idx<M_TILE, 8, V_BITS>(
                            p, acc, m_p, l_p,
                            sh_u.ep.acc[q], sh_u.ep.m[q], sh_u.ep.l[q],
                            grp, blk, dim);
                    }
                }
                __syncthreads();
                const int p = p_base + q_idx;
                if (p < m_chunk) {
                    const int p_global = m_offset + p;
                    const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
                    const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                    const int64_t out_slot =
                        (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                    const int64_t gate_off = static_cast<int64_t>(b) * gate_b_stride +
                                             static_cast<int64_t>(qh) * gate_h_stride +
                                             static_cast<int64_t>(p_global) * gate_m_stride;
                    r4_warp_reduce_and_finish_query(
                        sh_u.ep.acc[q_idx], sh_u.ep.m[q_idx], sh_u.ep.l[q_idx],
                        n_toks, dim, half_idx, lane,
                        num_splits, split_id, partial_is_fp16,
                        partial_out, partial_m, partial_l, q_slot,
                        o_signs_head, attn_gate, gate_off, gate_dtype,
                        (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
                        (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
                        (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
                        o_sub64, skip_o_fwht);
                }
                if (p_base + batch_p < m_chunk) {
                    __syncthreads();
                }
            }
        }
    } else {
        for (int p = 0; p < m_chunk; ++p) {
            const int p_global = m_offset + p;
            const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
            if (num_splits == 1) {
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                if (out_i8 != nullptr) {
                    int8_t* dst_i8 = out_i8 + bshd_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst_i8[d] = 0;
                    if (out_sc != nullptr && tid < sc_per_head) {
                        out_sc[bshd_slot * sc_per_head + tid] = 1.0f;
                    }
                }
                if (out_final != nullptr) {
                    float* dst = out_final + out_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
                }
                continue;
            }
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, dim, tid, partial_is_fp16);
        }
    }

    if (num_splits == 1 || !single_launch_merge) {
        __syncthreads();
        r4_trigger_pdl();
        return;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int tile_slot = (b * n_q_heads + qh) * n_m_tiles + m_tile_idx;
        const int prev = atomicAdd(&g_r4kv_split_done[tile_slot], 1);
        const int is_last = (prev == num_splits - 1) ? 1 : 0;
        if (is_last) {
            atomicExch(&g_r4kv_split_done[tile_slot], 0);
        }
        sh_is_last = is_last;
    }
    __syncthreads();
    if (!sh_is_last) {
        r4_trigger_pdl();
        return;
    }

    if (num_splits <= 32) {
        const int batch_p = (dim == 512) ? 2 : 4;
        const int q_idx = (dim == 512) ? (warp_id >> 1) : warp_id;
        const int half_idx = (dim == 512) ? (warp_id & 1) : 0;
        #pragma unroll 1
        for (int p_base = 0; p_base < m_chunk; p_base += batch_p) {
            const int p = p_base + q_idx;
            if (p < m_chunk) {
                const int p_global = m_offset + p;
                const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                const int64_t gate_off = static_cast<int64_t>(b) * gate_b_stride +
                                         static_cast<int64_t>(qh) * gate_h_stride +
                                         static_cast<int64_t>(p_global) * gate_m_stride;
                r4_warp_merge_splits_le32_and_finish(
                    partial_out, partial_m, partial_l, partial_is_fp16,
                    q_slot, num_splits, dim, half_idx, lane,
                    o_signs_head, attn_gate, gate_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
                    (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
            }
        }
    } else {
        for (int p = 0; p < m_chunk; ++p) {
            const int p_global = m_offset + p;
            const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
            const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
            const int64_t out_slot =
                (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
            r4_cta_merge_head<0>(
                partial_out, partial_m, partial_l, partial_is_fp16,
                sh_u.mg.w, sh_u.mg.out,
                b, qh, q_slot, num_splits, num_splits, dim, tid, R4_ATTN_THREADS,
                out_final, o_signs, out_i8, out_sc,
                attn_gate, gate_dtype, gate_b_stride, gate_h_stride, o_sub64, skip_o_fwht,
                out_slot, static_cast<int64_t>(p_global) * gate_m_stride);
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// Specialized M_Q == 16 kernel (8 elems/thread => acc[16][4] = 64 regs, STACK == 0).
template <int K_BITS, int V_BITS, bool IS_PAGED>
__global__ void __launch_bounds__(R4_ATTN_THREADS, 2)
r4kv_multiq16_tree_verify_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ prefix_len_ptr,
    const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ k_tree,
    const void* __restrict__ v_tree,
    const int32_t* __restrict__ block_table,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    const int8_t* __restrict__ o_signs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int64_t gate_m_stride,
    int o_sub64,
    int skip_o_fwht,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int m_tile_size,
    int n_m_tiles,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int prefix_is_i64,
    int prefix_per_batch,
    int tree_mask_per_batch,
    int tree_kv_dtype,
    int num_splits,
    int q_is_rotated,
    float attn_scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    const int bx = static_cast<int>(blockIdx.x);
    const int qh = (n_m_tiles == 1) ? bx : (bx / n_m_tiles);
    const int m_tile_idx = (n_m_tiles == 1) ? 0 : (bx - qh * n_m_tiles);
    const int m_offset = m_tile_idx * m_tile_size;
    const int m_rem = m_tok - m_offset;
    const int m_chunk = (m_rem < m_tile_size) ? m_rem : m_tile_size;
    if (m_chunk <= 0) {
        r4_trigger_pdl();
        return;
    }

    const int kvh = qh / gqa_ratio;
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 8 elements per thread: 8 lanes/tok (D=64), 16 (D=128), 32 (D=256), 64 (D=512).
    const int lanes_per_tok = dim >> 3;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;  // 16 / 8 / 4 / 2
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 2;
    const bool is_cross_warp = (lanes_per_tok == 64);
    const int sub_warp = (tid >> 5) & 1;

    const int pref_idx = (prefix_per_batch != 0) ? b : 0;
    const int64_t raw_pref = prefix_is_i64
        ? reinterpret_cast<const int64_t*>(prefix_len_ptr)[pref_idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(prefix_len_ptr)[pref_idx]);
    const int max_logical = IS_PAGED ? (max_blocks * page_size) : max_seq_len;
    const int prefix_len = static_cast<int>(
        raw_pref < 0 ? 0 : (raw_pref > max_logical ? max_logical : raw_pref));

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(prefix_len) * split_id) / num_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(prefix_len) * (split_id + 1)) / num_splits);
    const bool do_tree = (split_id == 0);

    __shared__ __align__(16) union {
        struct {
            uint4 q_packed_sb[16][64];  // {pk0, pk1, float_as_uint(sc), float_as_uint(bias)} -> 1 LDS.128
            float tmp_vec[512];
            float dot[2][2][16];
        } kv;
        struct {
            uint16_t acc[4][R4_ATTN_THREADS * 8];
            float m[4][32];
            float l[4][32];
        } ep;
        struct {
            float out[512];
            float w[R4_MERGE_MAX_SPLITS];
        } mg;
    } sh_u;
    __shared__ uint32_t sh_mask[16];
    __shared__ float sh_tree_sc[16];
    __shared__ int sh_is_last;

    if (tid < m_chunk) {
        const int p_global = m_offset + tid;
        if (tree_mask != nullptr) {
            const int m_off = (tree_mask_per_batch != 0) ? (b * m_tok + p_global) : p_global;
            sh_mask[tid] = tree_mask[m_off];
        } else {
            sh_mask[tid] = (1u << (p_global + 1)) - 1u;
        }
    }
    __syncthreads();

    uint32_t tile_tree_mask = 0u;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        if (p < m_chunk) tile_tree_mask |= sh_mask[p];
    }

    const int sc_per_head = (o_sub64 != 0) ? (dim >> 6) : ((dim >= 128) ? (dim >> 7) : 1);
    const int8_t* o_signs_head =
        (o_signs != nullptr) ? (o_signs + static_cast<int64_t>(qh) * dim) : nullptr;

    if (t_start < t_end || do_tree) {
        __half2 acc[16][4];
        float m_p[16];
        float l_p[16];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[p][i] = h_zero;
        }

        {
            const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
            const int32_t* bt_row = IS_PAGED
                ? (block_table + static_cast<int64_t>(b) * max_blocks)
                : nullptr;

            if (q_is_rotated) {
                // Parallel Q quantization across all 128 threads (n_toks queries per step).
                for (int p = grp; p < 16; p += n_toks) {
                    if (p < m_chunk) {
                        const int64_t q_slot =
                            (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                        const float4* qp4 = reinterpret_cast<const float4*>(
                            q_in + q_slot * dim + blk * 8);
                        uint32_t pk_tmp[2];
                        float sc_tmp, bias_tmp;
                        r4_quantize_q8<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                        sh_u.kv.q_packed_sb[p][blk] = make_uint4(
                            pk_tmp[0], pk_tmp[1], __float_as_uint(sc_tmp), __float_as_uint(bias_tmp));
                    } else {
                        sh_u.kv.q_packed_sb[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                #pragma unroll 1
                for (int p = 0; p < 16; ++p) {
                    if (p < m_chunk) {
                        const int64_t q_slot =
                            (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                        const float* src_q = q_in + q_slot * dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_u.kv.tmp_vec[d] = src_q[d];
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                        }
                        __syncthreads();
                        if (tid < lanes_per_tok) {
                            const float4* qp4 = reinterpret_cast<const float4*>(sh_u.kv.tmp_vec + blk * 8);
                            uint32_t pk_tmp[2];
                            float sc_tmp, bias_tmp;
                            r4_quantize_q8<K_BITS>(qp4, attn_scale_log2, pk_tmp, sc_tmp, bias_tmp);
                            sh_u.kv.q_packed_sb[p][blk] = make_uint4(
                                pk_tmp[0], pk_tmp[1], __float_as_uint(sc_tmp), __float_as_uint(bias_tmp));
                        }
                        __syncthreads();
                    } else if (tid < lanes_per_tok) {
                        sh_u.kv.q_packed_sb[p][blk] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            }

            // Phase 1: Shared prefix [t_start .. t_end) streamed ONCE across all 16 queries.
            if (t_start < t_end) {
                int t_cur = t_start + grp;
                int64_t slot_cur = -1;
                if (t_cur < t_end) {
                    slot_cur = IS_PAGED
                        ? r4_paged_token_slot_checked(bt_row, t_cur, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                        : (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_cur);
                }
                uint32_t kw_cur = 0u;
                __half ks_cur_h = __float2half(0.0f);
                if (slot_cur >= 0) {
                    ks_cur_h = k_scales[slot_cur * n_groups + sc_grp];
                    if constexpr (K_BITS == 4) {
                        kw_cur = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(k_packed + slot_cur * k_bpt) + blk);
                    } else {
                        kw_cur = static_cast<uint32_t>(r4_ldg_u16(
                            reinterpret_cast<const uint16_t*>(k_packed + slot_cur * k_bpt) + blk));
                    }
                }

                #pragma unroll 1
                for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
                    const int t_v = t_cur;
                    const int64_t slot_v = slot_cur;
                    const bool active_v = (slot_v >= 0);

                    float score[16];
                    uint32_t head_mask = 0u;
                    {
                        uint32_t k0 = 0u, k1 = 0u;
                        float ks = 0.0f;
                        if (active_v) {
                            ks = __half2float(ks_cur_h);
                            if constexpr (K_BITS == 4) {
                                k0 = kw_cur & 0x0F0F0F0Fu;
                                k1 = (kw_cur >> 4) & 0x0F0F0F0Fu;
                            } else {
                                const uint32_t tp = (kw_cur & 0x00FFu) | ((kw_cur & 0xFF00u) << 8);
                                k0 = (tp & 0x00030003u) | ((tp & 0x000C000Cu) << 6);
                                k1 = ((tp >> 4) & 0x00030003u) | ((tp & 0x00C000C0u) << 2);
                            }
                        }

                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            float dot = 0.0f;
                            if (active_v && p < m_chunk) {
                                const uint4 qv = sh_u.kv.q_packed_sb[p][blk];
                                int32_t idot = r4_dp4a_u8s8(k0, qv.x, 0);
                                idot = r4_dp4a_u8s8(k1, qv.y, idot);
                                dot = (static_cast<float>(idot) + __uint_as_float(qv.w)) * __uint_as_float(qv.z) * ks;
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            if (is_cross_warp) {
                                if (lane == 0) sh_u.kv.dot[grp][sub_warp][p] = dot;
                            } else {
                                score[p] = dot;
                            }
                        }
                        if (is_cross_warp) {
                            __syncthreads();
                            #pragma unroll
                            for (int p = 0; p < 16; ++p) {
                                score[p] = sh_u.kv.dot[grp][0][p] + sh_u.kv.dot[grp][1][p];
                            }
                            __syncthreads();
                        }
                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            if (active_v && p < m_chunk) {
                                if (l_p[p] == 0.0f || (score[p] - m_p[p]) >= R4_VSKIP_LOG2) {
                                    head_mask |= (1u << p);
                                }
                            }
                        }
                    }

                    t_cur = t_v + n_toks;
                    slot_cur = -1;
                    if (t_cur < t_end) {
                        slot_cur = IS_PAGED
                            ? r4_paged_token_slot_checked(bt_row, t_cur, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                            : (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_cur);
                    }
                    if (slot_cur >= 0) {
                        ks_cur_h = k_scales[slot_cur * n_groups + sc_grp];
                        if constexpr (K_BITS == 4) {
                            kw_cur = r4_ldg_u32(
                                reinterpret_cast<const uint32_t*>(k_packed + slot_cur * k_bpt) + blk);
                        } else {
                            kw_cur = static_cast<uint32_t>(r4_ldg_u16(
                                reinterpret_cast<const uint16_t*>(k_packed + slot_cur * k_bpt) + blk));
                        }
                    }

                    if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                        if (head_mask != 0u) {
                            const float vs = __half2float(v_scales[slot_v * n_groups + sc_grp]);
                            uint32_t vw = 0u;
                            if constexpr (V_BITS == 4) {
                                vw = r4_ldg_u32(
                                    reinterpret_cast<const uint32_t*>(v_packed + slot_v * v_bpt) + blk);
                            } else {
                                vw = static_cast<uint32_t>(r4_ldg_u16(
                                    reinterpret_cast<const uint16_t*>(v_packed + slot_v * v_bpt) + blk));
                            }
                            __half2 vh[4];
                            r4_unpack_8_h2_word_perm<V_BITS>(vw, vh);
                            #pragma unroll
                            for (int p = 0; p < 16; ++p) {
                                if ((head_mask & (1u << p)) != 0u) {
                                    r4_online_softmax_update_h2<4>(
                                        score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                    }
                }
            }

            // Phase 2: Tree tokens [0 .. m_tok - 1] (split_id == 0 only).
            if (do_tree && tile_tree_mask != 0u) {
                if (k_tree == nullptr) {
                    #pragma unroll 1
                    for (int j_base = 0; j_base < m_tok; j_base += n_toks) {
                        if ((tile_tree_mask >> j_base) == 0u) break;
                        const int j = j_base + grp;
                        const bool active_j = (j < m_tok) && (((tile_tree_mask >> j) & 1u) != 0u);
                        int64_t slot_j = -1;
                        if (active_j) {
                            const int t_tree = prefix_len + j;
                            slot_j = IS_PAGED
                                ? r4_paged_token_slot_checked(bt_row, t_tree, page_size, max_blocks, num_blocks, n_kv_heads, kvh)
                                : (t_tree < max_seq_len ? (kv_head_idx * static_cast<int64_t>(max_seq_len) + t_tree) : -1);
                        }

                        float score[16];
                        uint32_t head_mask = 0u;
                        {
                            uint32_t k0 = 0u, k1 = 0u;
                            float ks = 0.0f;
                            if (slot_j >= 0) {
                                ks = __half2float(k_scales[slot_j * n_groups + sc_grp]);
                                if constexpr (K_BITS == 4) {
                                    const uint32_t kw = r4_ldg_u32(
                                        reinterpret_cast<const uint32_t*>(k_packed + slot_j * k_bpt) + blk);
                                    k0 = kw & 0x0F0F0F0Fu;
                                    k1 = (kw >> 4) & 0x0F0F0F0Fu;
                                } else {
                                    const uint32_t kw = static_cast<uint32_t>(r4_ldg_u16(
                                        reinterpret_cast<const uint16_t*>(k_packed + slot_j * k_bpt) + blk));
                                    const uint32_t tp = (kw & 0x00FFu) | ((kw & 0xFF00u) << 8);
                                    k0 = (tp & 0x00030003u) | ((tp & 0x000C000Cu) << 6);
                                    k1 = ((tp >> 4) & 0x00030003u) | ((tp & 0x00C000C0u) << 2);
                                }
                            }

                            #pragma unroll
                            for (int p = 0; p < 16; ++p) {
                                const bool allowed = (slot_j >= 0) && (p < m_chunk) &&
                                    (((sh_mask[p] >> j) & 1u) != 0u);
                                float dot = 0.0f;
                                if (allowed) {
                                    const uint4 qv = sh_u.kv.q_packed_sb[p][blk];
                                    int32_t idot = r4_dp4a_u8s8(k0, qv.x, 0);
                                    idot = r4_dp4a_u8s8(k1, qv.y, idot);
                                    dot = (static_cast<float>(idot) + __uint_as_float(qv.w)) * __uint_as_float(qv.z) * ks;
                                }
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                                if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                                if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                                if (is_cross_warp) {
                                    if (lane == 0) sh_u.kv.dot[grp][sub_warp][p] = dot;
                                } else {
                                    score[p] = dot;
                                }
                            }
                            if (is_cross_warp) {
                                __syncthreads();
                                #pragma unroll
                                for (int p = 0; p < 16; ++p) {
                                    score[p] = sh_u.kv.dot[grp][0][p] + sh_u.kv.dot[grp][1][p];
                                }
                                __syncthreads();
                            }
                            #pragma unroll
                            for (int p = 0; p < 16; ++p) {
                                if ((slot_j >= 0) && (p < m_chunk) && (((sh_mask[p] >> j) & 1u) != 0u)) {
                                    head_mask |= (1u << p);
                                }
                            }
                        }

                        if (__any_sync(0xFFFFFFFFu, head_mask != 0u)) {
                            if (head_mask != 0u) {
                                const float vs = __half2float(v_scales[slot_j * n_groups + sc_grp]);
                                uint32_t vw = 0u;
                                if constexpr (V_BITS == 4) {
                                    vw = r4_ldg_u32(
                                        reinterpret_cast<const uint32_t*>(v_packed + slot_j * v_bpt) + blk);
                                } else {
                                    vw = static_cast<uint32_t>(r4_ldg_u16(
                                        reinterpret_cast<const uint16_t*>(v_packed + slot_j * v_bpt) + blk));
                                }
                                __half2 vh[4];
                                r4_unpack_8_h2_word_perm<V_BITS>(vw, vh);
                                #pragma unroll
                                for (int p = 0; p < 16; ++p) {
                                    if ((head_mask & (1u << p)) != 0u) {
                                        r4_online_softmax_update_h2<4>(
                                            score[p], vs, vh, m_p[p], l_p[p], acc[p]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int j = 0; j < m_tok; ++j) {
                        if (((tile_tree_mask >> j) & 1u) == 0u) continue;
                        uint32_t any_p = 0u;
                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            if (p < m_chunk && (((sh_mask[p] >> j) & 1u) != 0u)) {
                                any_p |= (1u << p);
                            }
                        }
                        if (any_p == 0u) continue;

                        const int64_t tree_base =
                            ((static_cast<int64_t>(b) * n_kv_heads + kvh) * m_tok + j) * head_dim;
                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_u.kv.tmp_vec[d] = (d < head_dim)
                                ? r4_load_typed(k_tree, tree_base + d, tree_kv_dtype)
                                : 0.0f;
                        }
                        __syncthreads();
                        if (q_is_rotated) {
                            if (tid < 32) {
                                r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                            }
                            __syncthreads();
                        }

                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            float dot = 0.0f;
                            if (grp == 0 && ((any_p & (1u << p)) != 0u)) {
                                const int64_t q_slot =
                                    (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + (m_offset + p);
                                const float* q_row = q_in + q_slot * dim + blk * 8;
                                const float* k_row = sh_u.kv.tmp_vec + blk * 8;
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    dot = fmaf(q_row[i], k_row[i], dot);
                                }
                                dot *= attn_scale_log2;
                            }
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                            if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                            if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                            if (is_cross_warp) {
                                if (grp == 0 && lane == 0) sh_u.kv.dot[0][sub_warp][p] = dot;
                            } else if (tid == 0) {
                                sh_tree_sc[p] = dot;
                            }
                        }
                        __syncthreads();
                        if (is_cross_warp) {
                            if (tid < 16) {
                                sh_tree_sc[tid] = sh_u.kv.dot[0][0][tid] + sh_u.kv.dot[0][1][tid];
                            }
                            __syncthreads();
                        }

                        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                            sh_u.kv.tmp_vec[d] = (d < head_dim)
                                ? r4_load_typed(v_tree, tree_base + d, tree_kv_dtype)
                                : 0.0f;
                        }
                        __syncthreads();
                        if (tid < 32) {
                            r4_warp_fwht_smem(sh_u.kv.tmp_vec, dim, lane);
                        }
                        __syncthreads();

                        if (grp == 0) {
                            __half2 vh[4];
                            const float* v_row = sh_u.kv.tmp_vec + blk * 8;
                            if constexpr (V_BITS == 4) {
                                vh[0] = __floats2half2_rn(v_row[0], v_row[4]);
                                vh[1] = __floats2half2_rn(v_row[1], v_row[5]);
                                vh[2] = __floats2half2_rn(v_row[2], v_row[6]);
                                vh[3] = __floats2half2_rn(v_row[3], v_row[7]);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    vh[i] = __floats2half2_rn(v_row[i * 2], v_row[i * 2 + 1]);
                                }
                            }
                            #pragma unroll
                            for (int p = 0; p < 16; ++p) {
                                if ((any_p & (1u << p)) != 0u) {
                                    r4_online_softmax_update_h2<4>(
                                        sh_tree_sc[p], 1.0f, vh, m_p[p], l_p[p], acc[p]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Ensure all warps finish reading sh_u.kv before reusing SMEM for sh_u.ep.
        __syncthreads();

        // Parallel 4-warp intra-CTA merge + de-permute + register-resident FWHT finish.
        const int batch_p = (dim == 512) ? 2 : 4;
        const int q_idx = (dim == 512) ? (warp_id >> 1) : warp_id;
        const int half_idx = (dim == 512) ? (warp_id & 1) : 0;
        #pragma unroll 1
        for (int p_base = 0; p_base < m_chunk; p_base += batch_p) {
            #pragma unroll 1
            for (int q = 0; q < batch_p; ++q) {
                const int p = p_base + q;
                if (p < m_chunk) {
                    r4_dump_acc_to_smem_idx<16, 4, V_BITS>(
                        p, acc, m_p, l_p,
                        sh_u.ep.acc[q], sh_u.ep.m[q], sh_u.ep.l[q],
                        grp, blk, dim);
                }
            }
            __syncthreads();
            const int p = p_base + q_idx;
            if (p < m_chunk) {
                const int p_global = m_offset + p;
                const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                const int64_t gate_off = static_cast<int64_t>(b) * gate_b_stride +
                                         static_cast<int64_t>(qh) * gate_h_stride +
                                         static_cast<int64_t>(p_global) * gate_m_stride;
                r4_warp_reduce_and_finish_query(
                    sh_u.ep.acc[q_idx], sh_u.ep.m[q_idx], sh_u.ep.l[q_idx],
                    n_toks, dim, half_idx, lane,
                    num_splits, split_id, partial_is_fp16,
                    partial_out, partial_m, partial_l, q_slot,
                    o_signs_head, attn_gate, gate_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
                    (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
            }
            if (p_base + batch_p < m_chunk) {
                __syncthreads();
            }
        }
    } else {
        for (int p = 0; p < m_chunk; ++p) {
            const int p_global = m_offset + p;
            const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
            if (num_splits == 1) {
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                if (out_i8 != nullptr) {
                    int8_t* dst_i8 = out_i8 + bshd_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst_i8[d] = 0;
                    if (out_sc != nullptr && tid < sc_per_head) {
                        out_sc[bshd_slot * sc_per_head + tid] = 1.0f;
                    }
                }
                if (out_final != nullptr) {
                    float* dst = out_final + out_slot * dim;
                    for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
                }
                continue;
            }
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, dim, tid, partial_is_fp16);
        }
    }

    if (num_splits == 1 || !single_launch_merge) {
        __syncthreads();
        r4_trigger_pdl();
        return;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int tile_slot = (b * n_q_heads + qh) * n_m_tiles + m_tile_idx;
        const int prev = atomicAdd(&g_r4kv_split_done[tile_slot], 1);
        const int is_last = (prev == num_splits - 1) ? 1 : 0;
        if (is_last) {
            atomicExch(&g_r4kv_split_done[tile_slot], 0);
        }
        sh_is_last = is_last;
    }
    __syncthreads();
    if (!sh_is_last) {
        r4_trigger_pdl();
        return;
    }

    if (num_splits <= 32) {
        const int batch_p = (dim == 512) ? 2 : 4;
        const int q_idx = (dim == 512) ? (warp_id >> 1) : warp_id;
        const int half_idx = (dim == 512) ? (warp_id & 1) : 0;
        #pragma unroll 1
        for (int p_base = 0; p_base < m_chunk; p_base += batch_p) {
            const int p = p_base + q_idx;
            if (p < m_chunk) {
                const int p_global = m_offset + p;
                const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
                const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
                const int64_t out_slot =
                    (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
                const int64_t gate_off = static_cast<int64_t>(b) * gate_b_stride +
                                         static_cast<int64_t>(qh) * gate_h_stride +
                                         static_cast<int64_t>(p_global) * gate_m_stride;
                r4_warp_merge_splits_le32_and_finish(
                    partial_out, partial_m, partial_l, partial_is_fp16,
                    q_slot, num_splits, dim, half_idx, lane,
                    o_signs_head, attn_gate, gate_off, gate_dtype,
                    (out_final != nullptr) ? (out_final + out_slot * dim) : nullptr,
                    (out_i8 != nullptr) ? (out_i8 + bshd_slot * dim) : nullptr,
                    (out_sc != nullptr) ? (out_sc + bshd_slot * sc_per_head) : nullptr,
                    o_sub64, skip_o_fwht);
            }
        }
    } else {
        for (int p = 0; p < m_chunk; ++p) {
            const int p_global = m_offset + p;
            const int64_t q_slot = (static_cast<int64_t>(b) * n_q_heads + qh) * m_tok + p_global;
            const int64_t bshd_slot = (static_cast<int64_t>(b) * m_tok + p_global) * n_q_heads + qh;
            const int64_t out_slot =
                (out_i8 != nullptr || o_signs != nullptr || skip_o_fwht != 0) ? bshd_slot : q_slot;
            r4_cta_merge_head<0>(
                partial_out, partial_m, partial_l, partial_is_fp16,
                sh_u.mg.w, sh_u.mg.out,
                b, qh, q_slot, num_splits, num_splits, dim, tid, R4_ATTN_THREADS,
                out_final, o_signs, out_i8, out_sc,
                attn_gate, gate_dtype, gate_b_stride, gate_h_stride, o_sub64, skip_o_fwht,
                out_slot, static_cast<int64_t>(p_global) * gate_m_stride);
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 7b: R4-TensorSpec Verify Attention
//   Fuses GQA heads x SpecTree candidate tokens into 16-row MMA tiles using
//   direct-register mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   (__CUDA_ARCH__ >= 800; portable across Ampere/Hopper/Blackwell sm_120a),
//   warp-uniform Block-BLASST (__ballot_sync) skipping full 16-token V HBM
//   loads when all packed rows fall below R4_VSKIP_LOG2, and Sprint 2 FA-4
//   r4_fast_exp2f.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void r4_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t r4_pack_h2_u32(__half h0, __half h1) {
    __half2 hh = __halves2half2(h0, h1);
    return *reinterpret_cast<const uint32_t*>(&hh);
}

template <int K_BITS, int V_BITS, int GQA_TILE, int M_TILE, int IS_PAGED>
__global__ void __launch_bounds__(32, 8)
r4kv_tensorspec_verify_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ prefix_len_ptr,
    const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ k_tree,
    const void* __restrict__ v_tree,
    const int32_t* __restrict__ block_table,
    float* __restrict__ out_final,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int pref_is_i64,
    int pref_per_batch,
    int mask_per_batch,
    int tree_kv_dtype,
    int q_is_rotated,
    float scale_log2) {
    static_assert(GQA_TILE >= 1 && GQA_TILE <= 16, "GQA_TILE must be in [1, 16]");
    static_assert(M_TILE >= 1 && M_TILE <= 16, "M_TILE must be in [1, 16]");

    // Grid: (n_kv_heads, num_row_tiles, batch)
    // Each CTA is a single 32-thread warp computing up to 16 packed (gqa_head, tree_node)
    // query rows sharing one KV head so every K/V HBM load is amortized across GQA x SpecTree.
    const int kvh = static_cast<int>(blockIdx.x);
    const int row_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int total_rows = gqa_ratio * m_tok;
    const int row_base = row_tile * 16;
    if (row_base >= total_rows) {
        return;
    }
    const int n_rows = (total_rows - row_base < 16) ? (total_rows - row_base) : 16;

    int pref_len = 0;
    if (pref_is_i64) {
        const auto* pl = reinterpret_cast<const int64_t*>(prefix_len_ptr);
        pref_len = static_cast<int>(pl[pref_per_batch ? b : 0]);
    } else {
        const auto* pl = reinterpret_cast<const int32_t*>(prefix_len_ptr);
        pref_len = static_cast<int>(pl[pref_per_batch ? b : 0]);
    }
    if (pref_len < 0) pref_len = 0;
    if (pref_len > max_seq_len) pref_len = max_seq_len;

    const int32_t* bt_row = IS_PAGED ? (block_table + static_cast<int64_t>(b) * max_blocks) : nullptr;
    const uint32_t* mask_row = nullptr;
    if (tree_mask != nullptr) {
        mask_row = tree_mask + (mask_per_batch ? static_cast<int64_t>(b) * m_tok : 0);
    }

    // Shared memory staging for 16 packed Q rows [16, dim], 16-token KV tile [16, 16],
    // scores/probs [16, 16], and FP32 output accumulator [16, dim].
    extern __shared__ float smem_raw[];
    __half* sh_q_h = reinterpret_cast<__half*>(smem_raw);
    __half* sh_kv_h = sh_q_h + 16 * dim;              // [16, 16] FP16 tile
    __half* sh_p_h = sh_kv_h + 16 * 16;               // [16, 16] FP16 probs
    float* sh_scores = reinterpret_cast<float*>(sh_p_h + 16 * 16);  // [16, 16] FP32 scores
    float* sh_o = sh_scores + 16 * 16;                // [16, dim] FP32 output
    float* sh_tmp = sh_o + 16 * dim;                  // [dim] FP32 scratch for FWHT

    // 1. Load up to 16 packed (gqa_head, tree_node) Q rows; rotate via FWHT if unrotated.
    for (int r = 0; r < 16; ++r) {
        if (r < n_rows) {
            const int packed_idx = row_base + r;
            const int g_idx = packed_idx / m_tok;
            const int m_idx = packed_idx - g_idx * m_tok;
            const int qh = kvh * gqa_ratio + g_idx;
            const int64_t q_off = (((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok) + m_idx) * dim;
            for (int d = lane; d < dim; d += 32) {
                sh_tmp[d] = q_in[q_off + d];
            }
            __syncwarp();
            if (!q_is_rotated) {
                r4_warp_fwht_smem(sh_tmp, dim, lane);
                __syncwarp();
            }
            for (int d = lane; d < dim; d += 32) {
                sh_q_h[r * dim + d] = __float2half_rn(sh_tmp[d]);
                sh_o[r * dim + d] = 0.0f;
            }
        } else {
            for (int d = lane; d < dim; d += 32) {
                sh_q_h[r * dim + d] = __float2half_rn(0.0f);
                sh_o[r * dim + d] = 0.0f;
            }
        }
    }
    __syncwarp();

    // Per-row online softmax state (stored in shared memory for 16 rows).
    __shared__ float sh_row_m[16];
    __shared__ float sh_row_l[16];
    __shared__ float sh_row_alpha[16];
    if (lane < 16) {
        sh_row_m[lane] = -1e30f;
        sh_row_l[lane] = 0.0f;
        sh_row_alpha[lane] = 0.0f;
    }
    __syncwarp();

    const int64_t kv_base_contig = (static_cast<int64_t>(b) * n_kv_heads + kvh) * max_seq_len;
    const int n_blk16 = dim >> 4;

    // 2. Stream prefix KV in 16-token tiles with direct-register m16n8k16 MMA + Block-BLASST.
    for (int t0 = 0; t0 < pref_len; t0 += 16) {
        const int t_valid = (pref_len - t0 < 16) ? (pref_len - t0) : 16;

        // Compute Q [16, dim] @ K_tile^T [dim, 16] in two 8-column m16n8k16 subtiles.
        #pragma unroll
        for (int n_sub = 0; n_sub < 2; ++n_sub) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int tok_sub_base = t0 + n_sub * 8;

            for (int blk16 = 0; blk16 < n_blk16; ++blk16) {
                const int d_base = blk16 << 4;
                const int g_idx = blk16 >> 1;

                // Lanes 0..7 each unpack 16 K elements for 1 token into sh_kv_h[8][16].
                if (lane < 8) {
                    const int tok = tok_sub_base + lane;
                    if (tok < pref_len) {
                        const uint8_t* kp_tok = nullptr;
                        const __half* ks_tok = nullptr;
                        if constexpr (IS_PAGED) {
                            const int l_blk = tok / page_size;
                            const int p_off = tok - l_blk * page_size;
                            const int p_blk = bt_row[l_blk];
                            if (p_blk >= 0 && p_blk < num_blocks) {
                                const int64_t slot = ((static_cast<int64_t>(p_blk) * n_kv_heads + kvh) * page_size) + p_off;
                                kp_tok = k_packed + slot * k_bpt;
                                ks_tok = k_scales + slot * n_groups;
                            }
                        } else {
                            const int64_t slot = kv_base_contig + tok;
                            kp_tok = k_packed + slot * k_bpt;
                            ks_tok = k_scales + slot * n_groups;
                        }
                        if (kp_tok != nullptr) {
                            __half2 kh[8];
                            r4_unpack_16_h2<K_BITS>(kp_tok, blk16, kh);
                            const __half2 sc2 = __half2half2(ks_tok[g_idx]);
                            __half2* dst_h2 = reinterpret_cast<__half2*>(sh_kv_h + lane * 16);
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                dst_h2[u] = __hmul2(kh[u], sc2);
                            }
                        } else {
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) {
                                sh_kv_h[lane * 16 + u] = __float2half_rn(0.0f);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            sh_kv_h[lane * 16 + u] = __float2half_rn(0.0f);
                        }
                    }
                }
                __syncwarp();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const int r0 = group_id;
                const int r1 = group_id + 8;
                const int c0 = tid_in_grp * 2;
                const int c1 = c0 + 8;
                const uint32_t a0 = r4_pack_h2_u32(sh_q_h[r0 * dim + d_base + c0], sh_q_h[r0 * dim + d_base + c0 + 1]);
                const uint32_t a1 = r4_pack_h2_u32(sh_q_h[r1 * dim + d_base + c0], sh_q_h[r1 * dim + d_base + c0 + 1]);
                const uint32_t a2 = r4_pack_h2_u32(sh_q_h[r0 * dim + d_base + c1], sh_q_h[r0 * dim + d_base + c1 + 1]);
                const uint32_t a3 = r4_pack_h2_u32(sh_q_h[r1 * dim + d_base + c1], sh_q_h[r1 * dim + d_base + c1 + 1]);
                const uint32_t b0 = r4_pack_h2_u32(sh_kv_h[group_id * 16 + c0], sh_kv_h[group_id * 16 + c0 + 1]);
                const uint32_t b1 = r4_pack_h2_u32(sh_kv_h[group_id * 16 + c1], sh_kv_h[group_id * 16 + c1 + 1]);
                r4_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
#else
                const int r0 = group_id;
                const int r1 = group_id + 8;
                const int col0 = tid_in_grp * 2;
                const int col1 = col0 + 1;
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const float q0 = __half2float(sh_q_h[r0 * dim + d_base + kk]);
                    const float q1 = __half2float(sh_q_h[r1 * dim + d_base + kk]);
                    const float k0 = __half2float(sh_kv_h[col0 * 16 + kk]);
                    const float k1 = __half2float(sh_kv_h[col1 * 16 + kk]);
                    d0 = fmaf(q0, k0, d0);
                    d1 = fmaf(q0, k1, d1);
                    d2 = fmaf(q1, k0, d2);
                    d3 = fmaf(q1, k1, d3);
                }
#endif
                __syncwarp();
            }

            // Store [16, 8] FP32 scores into sh_scores[16, 16].
            const int c_off = n_sub * 8 + tid_in_grp * 2;
            sh_scores[group_id * 16 + c_off] = d0 * scale_log2;
            sh_scores[group_id * 16 + c_off + 1] = d1 * scale_log2;
            sh_scores[(group_id + 8) * 16 + c_off] = d2 * scale_log2;
            sh_scores[(group_id + 8) * 16 + c_off + 1] = d3 * scale_log2;
        }
        __syncwarp();

        // Warp-uniform Block-BLASST check across all 16 packed rows BEFORE any V HBM load.
        bool lane_active = false;
        if (lane < n_rows) {
            float tile_max = -1e30f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < t_valid) {
                    tile_max = fmaxf(tile_max, sh_scores[lane * 16 + j]);
                }
            }
            const float cur_m = sh_row_m[lane];
            const float cur_l = sh_row_l[lane];
            const float tile_max_diff = tile_max - cur_m;
            if (cur_l <= 0.0f || tile_max_diff > R4_VSKIP_LOG2) {
                lane_active = true;
            }
        }
        const unsigned active_mask = __ballot_sync(0xFFFFFFFFu, lane_active);
        if (active_mask == 0u) {
            // Entire 16-token KV tile is below R4_VSKIP_LOG2 for every packed GQA x SpecTree row:
            // skip V HBM loads, V unpack, and PV MMA completely.
            continue;
        }

        // Update online softmax per packed row using Sprint 2 FA-4 r4_fast_exp2f.
        if (lane < n_rows) {
            float tile_max = -1e30f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < t_valid) {
                    tile_max = fmaxf(tile_max, sh_scores[lane * 16 + j]);
                }
            }
            const float prev_m = sh_row_m[lane];
            const float prev_l = sh_row_l[lane];
            const float m_new = fmaxf(prev_m, tile_max);
            const float alpha = (prev_l > 0.0f) ? r4_fast_exp2f(prev_m - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float p_val = 0.0f;
                if (j < t_valid) {
                    const float diff = sh_scores[lane * 16 + j] - m_new;
                    if (diff > R4_EXP_CLAMP_LOG2) {
                        p_val = r4_fast_exp2f(diff);
                    }
                }
                sh_p_h[lane * 16 + j] = __float2half_rn(p_val);
                l_tile += p_val;
            }
            sh_row_m[lane] = m_new;
            sh_row_l[lane] = fmaf(prev_l, alpha, l_tile);
            sh_row_alpha[lane] = alpha;
        } else if (lane < 16) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                sh_p_h[lane * 16 + j] = __float2half_rn(0.0f);
            }
            sh_row_alpha[lane] = 1.0f;
        }
        __syncwarp();

        // Rescale running O accumulator by per-row alpha.
        for (int r = 0; r < n_rows; ++r) {
            const float alpha = sh_row_alpha[r];
            for (int d = lane; d < dim; d += 32) {
                sh_o[r * dim + d] *= alpha;
            }
        }
        __syncwarp();

        // Unpack V tile [16, dim] in 16-dim chunks and accumulate P [16, 16] @ V [16, dim] via m16n8k16.
        for (int blk16 = 0; blk16 < n_blk16; ++blk16) {
            const int d_base = blk16 << 4;
            const int g_idx = blk16 >> 1;

            // Lanes 0..15 each unpack 16 V elements for 1 token into sh_kv_h[16][16].
            if (lane < 16) {
                const int tok = t0 + lane;
                if (tok < pref_len) {
                    const uint8_t* vp_tok = nullptr;
                    const __half* vs_tok = nullptr;
                    if constexpr (IS_PAGED) {
                        const int l_blk = tok / page_size;
                        const int p_off = tok - l_blk * page_size;
                        const int p_blk = bt_row[l_blk];
                        if (p_blk >= 0 && p_blk < num_blocks) {
                            const int64_t slot = ((static_cast<int64_t>(p_blk) * n_kv_heads + kvh) * page_size) + p_off;
                            vp_tok = v_packed + slot * v_bpt;
                            vs_tok = v_scales + slot * n_groups;
                        }
                    } else {
                        const int64_t slot = kv_base_contig + tok;
                        vp_tok = v_packed + slot * v_bpt;
                        vs_tok = v_scales + slot * n_groups;
                    }
                    if (vp_tok != nullptr) {
                        __half2 vh[8];
                        r4_unpack_16_h2<V_BITS>(vp_tok, blk16, vh);
                        const __half2 sc2 = __half2half2(vs_tok[g_idx]);
                        __half2* dst_h2 = reinterpret_cast<__half2*>(sh_kv_h + lane * 16);
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            dst_h2[u] = __hmul2(vh[u], sc2);
                        }
                    } else {
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            sh_kv_h[lane * 16 + u] = __float2half_rn(0.0f);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        sh_kv_h[lane * 16 + u] = __float2half_rn(0.0f);
                    }
                }
            }
            __syncwarp();

            // Two 8-column MMA subtiles cover the 16 output dims [d_base .. d_base + 15].
            #pragma unroll
            for (int n_sub = 0; n_sub < 2; ++n_sub) {
                const int d_col = d_base + n_sub * 8;
                const int r0 = group_id;
                const int r1 = group_id + 8;
                const int oc0 = d_col + tid_in_grp * 2;
                const int oc1 = oc0 + 1;
                float d0 = sh_o[r0 * dim + oc0];
                float d1 = sh_o[r0 * dim + oc1];
                float d2 = sh_o[r1 * dim + oc0];
                float d3 = sh_o[r1 * dim + oc1];

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const int c0 = tid_in_grp * 2;
                const int c1 = c0 + 8;
                const uint32_t a0 = r4_pack_h2_u32(sh_p_h[r0 * 16 + c0], sh_p_h[r0 * 16 + c0 + 1]);
                const uint32_t a1 = r4_pack_h2_u32(sh_p_h[r1 * 16 + c0], sh_p_h[r1 * 16 + c0 + 1]);
                const uint32_t a2 = r4_pack_h2_u32(sh_p_h[r0 * 16 + c1], sh_p_h[r0 * 16 + c1 + 1]);
                const uint32_t a3 = r4_pack_h2_u32(sh_p_h[r1 * 16 + c1], sh_p_h[r1 * 16 + c1 + 1]);
                // B is [16, 8] col-major: col = group_id (dim n_sub*8 + group_id), k-rows = c0..c0+1, c1..c1+1.
                const int v_col = n_sub * 8 + group_id;
                const uint32_t b0 = r4_pack_h2_u32(sh_kv_h[c0 * 16 + v_col], sh_kv_h[(c0 + 1) * 16 + v_col]);
                const uint32_t b1 = r4_pack_h2_u32(sh_kv_h[c1 * 16 + v_col], sh_kv_h[(c1 + 1) * 16 + v_col]);
                r4_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
#else
                const int v_c0 = n_sub * 8 + tid_in_grp * 2;
                const int v_c1 = v_c0 + 1;
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const float p0 = __half2float(sh_p_h[r0 * 16 + kk]);
                    const float p1 = __half2float(sh_p_h[r1 * 16 + kk]);
                    const float v0 = __half2float(sh_kv_h[kk * 16 + v_c0]);
                    const float v1 = __half2float(sh_kv_h[kk * 16 + v_c1]);
                    d0 = fmaf(p0, v0, d0);
                    d1 = fmaf(p0, v1, d1);
                    d2 = fmaf(p1, v0, d2);
                    d3 = fmaf(p1, v1, d3);
                }
#endif
                sh_o[r0 * dim + oc0] = d0;
                sh_o[r0 * dim + oc1] = d1;
                sh_o[r1 * dim + oc0] = d2;
                sh_o[r1 * dim + oc1] = d3;
            }
            __syncwarp();
        }
    }

    // 3. Process SpecTree candidate tokens (m_tok <= 16) with ancestor bitmask.
    for (int j = 0; j < m_tok; ++j) {
        // Load rotated K_j into sh_tmp[0..dim-1].
        if (k_tree != nullptr) {
            const int64_t t_off = (((static_cast<int64_t>(b) * n_kv_heads + kvh) * m_tok) + j) * head_dim;
            for (int d = lane; d < dim; d += 32) {
                sh_tmp[d] = (d < head_dim) ? r4_load_typed(k_tree, t_off + d, tree_kv_dtype) : 0.0f;
            }
            __syncwarp();
            r4_warp_fwht_smem(sh_tmp, dim, lane);
            __syncwarp();
        } else {
            const int tok = pref_len + j;
            const uint8_t* kp_tok = nullptr;
            const __half* ks_tok = nullptr;
            if constexpr (IS_PAGED) {
                if (tok < max_seq_len) {
                    const int l_blk = tok / page_size;
                    const int p_off = tok - l_blk * page_size;
                    const int p_blk = bt_row[l_blk];
                    if (p_blk >= 0 && p_blk < num_blocks) {
                        const int64_t slot = ((static_cast<int64_t>(p_blk) * n_kv_heads + kvh) * page_size) + p_off;
                        kp_tok = k_packed + slot * k_bpt;
                        ks_tok = k_scales + slot * n_groups;
                    }
                }
            } else if (tok < max_seq_len) {
                const int64_t slot = kv_base_contig + tok;
                kp_tok = k_packed + slot * k_bpt;
                ks_tok = k_scales + slot * n_groups;
            }
            for (int blk16 = lane; blk16 < n_blk16; blk16 += 32) {
                if (kp_tok != nullptr) {
                    __half2 kh[8];
                    r4_unpack_16_h2<K_BITS>(kp_tok, blk16, kh);
                    const float sc = __half2float(ks_tok[blk16 >> 1]);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float2 f2 = __half22float2(kh[u]);
                        sh_tmp[(blk16 << 4) + u * 2] = f2.x * sc;
                        sh_tmp[(blk16 << 4) + u * 2 + 1] = f2.y * sc;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        sh_tmp[(blk16 << 4) + u] = 0.0f;
                    }
                }
            }
            __syncwarp();
        }

        // Compute dot product Q_r . K_j for each packed row r.
        for (int r = 0; r < n_rows; ++r) {
            const int packed_idx = row_base + r;
            const int m_idx = packed_idx % m_tok;
            const uint32_t m_bits = (mask_row != nullptr)
                ? mask_row[m_idx]
                : ((1u << (m_idx + 1)) - 1u);
            if (((m_bits >> j) & 1u) == 0u) {
                if (lane == 0) sh_scores[r * 16 + j] = -1e30f;
                continue;
            }
            float acc = 0.0f;
            for (int d = lane; d < dim; d += 32) {
                acc = fmaf(__half2float(sh_q_h[r * dim + d]), sh_tmp[d], acc);
            }
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, delta);
            }
            if (lane == 0) {
                sh_scores[r * 16 + j] = acc * scale_log2;
            }
        }
        __syncwarp();

        // Load rotated V_j into sh_tmp[0..dim-1] and accumulate masked rows.
        if (v_tree != nullptr) {
            const int64_t t_off = (((static_cast<int64_t>(b) * n_kv_heads + kvh) * m_tok) + j) * head_dim;
            for (int d = lane; d < dim; d += 32) {
                sh_tmp[d] = (d < head_dim) ? r4_load_typed(v_tree, t_off + d, tree_kv_dtype) : 0.0f;
            }
            __syncwarp();
            r4_warp_fwht_smem(sh_tmp, dim, lane);
            __syncwarp();
        } else {
            const int tok = pref_len + j;
            const uint8_t* vp_tok = nullptr;
            const __half* vs_tok = nullptr;
            if constexpr (IS_PAGED) {
                if (tok < max_seq_len) {
                    const int l_blk = tok / page_size;
                    const int p_off = tok - l_blk * page_size;
                    const int p_blk = bt_row[l_blk];
                    if (p_blk >= 0 && p_blk < num_blocks) {
                        const int64_t slot = ((static_cast<int64_t>(p_blk) * n_kv_heads + kvh) * page_size) + p_off;
                        vp_tok = v_packed + slot * v_bpt;
                        vs_tok = v_scales + slot * n_groups;
                    }
                }
            } else if (tok < max_seq_len) {
                const int64_t slot = kv_base_contig + tok;
                vp_tok = v_packed + slot * v_bpt;
                vs_tok = v_scales + slot * n_groups;
            }
            for (int blk16 = lane; blk16 < n_blk16; blk16 += 32) {
                if (vp_tok != nullptr) {
                    __half2 vh[8];
                    r4_unpack_16_h2<V_BITS>(vp_tok, blk16, vh);
                    const float sc = __half2float(vs_tok[blk16 >> 1]);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float2 f2 = __half22float2(vh[u]);
                        sh_tmp[(blk16 << 4) + u * 2] = f2.x * sc;
                        sh_tmp[(blk16 << 4) + u * 2 + 1] = f2.y * sc;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        sh_tmp[(blk16 << 4) + u] = 0.0f;
                    }
                }
            }
            __syncwarp();
        }

        for (int r = 0; r < n_rows; ++r) {
            const float sc = sh_scores[r * 16 + j];
            if (sc <= -1e29f) {
                continue;
            }
            const float prev_m = sh_row_m[r];
            const float prev_l = sh_row_l[r];
            const float m_new = fmaxf(prev_m, sc);
            const float alpha = (prev_l > 0.0f) ? r4_fast_exp2f(prev_m - m_new) : 0.0f;
            const float p = r4_fast_exp2f(sc - m_new);
            for (int d = lane; d < dim; d += 32) {
                sh_o[r * dim + d] = fmaf(sh_o[r * dim + d], alpha, p * sh_tmp[d]);
            }
            __syncwarp();
            if (lane == 0) {
                sh_row_m[r] = m_new;
                sh_row_l[r] = fmaf(prev_l, alpha, p);
            }
            __syncwarp();
        }
    }

    // 4. Normalize, apply inverse FWHT, and write out_final[b, qh, m_idx, d].
    for (int r = 0; r < n_rows; ++r) {
        const float inv_l = (sh_row_l[r] > 0.0f) ? (1.0f / sh_row_l[r]) : 0.0f;
        for (int d = lane; d < dim; d += 32) {
            sh_tmp[d] = sh_o[r * dim + d] * inv_l;
        }
        __syncwarp();
        r4_warp_fwht_smem(sh_tmp, dim, lane);
        __syncwarp();

        const int packed_idx = row_base + r;
        const int g_idx = packed_idx / m_tok;
        const int m_idx = packed_idx - g_idx * m_tok;
        const int qh = kvh * gqa_ratio + g_idx;
        const int64_t out_off = (((static_cast<int64_t>(b) * n_q_heads + qh) * m_tok) + m_idx) * dim;
        for (int d = lane; d < dim; d += 32) {
            out_final[out_off + d] = sh_tmp[d];
        }
        __syncwarp();
    }
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 8: Inkling-2-Mini Attention Mode (FP32/BF16 dense & R4KV quantized)
//   No-RoPE d_rel=16 relative bias (rel_extent, rel_l2_clip), qk_l2_clip,
//   scale-less RMSNorm on V (v_norm_eps), learned sink logit in softmax denom,
//   sigmoid output gate, full-attn log length scaling, optional sliding window.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(R4_ATTN_THREADS, 6)
inkling_merge_splits_kernel(
    const void* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const void* __restrict__ sink_logit,
    int sink_dtype,
    const void* __restrict__ attn_gate,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    float* __restrict__ out_final,
    int n_q_heads,
    int num_splits,
    int dim,
    int partial_is_fp16,
    int do_inv_fwht) {
    const int qh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;

    __shared__ float sh_w[R4_MERGE_MAX_SPLITS];
    __shared__ __align__(16) float sh_out[512];
    __shared__ float sh_warp_m[4];
    __shared__ float sh_warp_l[4];

    const float* m_ptr = partial_m + q_slot * num_splits;
    const float* l_ptr = partial_l + q_slot * num_splits;

    {
        float reg_m[4];
        float reg_l[4];
        float m_loc = -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s = tid + k * R4_ATTN_THREADS;
            float ls = 0.0f;
            float ms = -1e30f;
            if (s < num_splits) {
                ls = l_ptr[s];
                if (ls > 0.0f) {
                    ms = m_ptr[s];
                    m_loc = fmaxf(m_loc, ms);
                }
            }
            reg_l[k] = ls;
            reg_m[k] = ms;
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xFFFFFFFFu, m_loc, delta));
        }
        if (lane == 0) sh_warp_m[warp_id] = m_loc;
        __syncthreads();
        const float m_tot = fmaxf(
            fmaxf(sh_warp_m[0], sh_warp_m[1]),
            fmaxf(sh_warp_m[2], sh_warp_m[3]));

        float l_loc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float ls = reg_l[k];
            float ws = 0.0f;
            if (ls > 0.0f) {
                ws = ls * r4_fast_exp2f(reg_m[k] - m_tot);
            }
            reg_l[k] = ws;
            l_loc += ws;
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            l_loc += __shfl_xor_sync(0xFFFFFFFFu, l_loc, delta);
        }
        if (lane == 0) sh_warp_l[warp_id] = l_loc;
        __syncthreads();
        const float l_tot = (sh_warp_l[0] + sh_warp_l[1]) + (sh_warp_l[2] + sh_warp_l[3]);

        float sink_scale = 1.0f;
        if (sink_logit != nullptr && l_tot > 0.0f) {
            const float s_log2 = r4_load_typed(sink_logit, qh, sink_dtype) * R4_LOG2E;
            const float m_all = fmaxf(m_tot, s_log2);
            const float l_real = l_tot * r4_fast_exp2f(m_tot - m_all);
            const float l_sink = r4_fast_exp2f(s_log2 - m_all);
            sink_scale = l_real / fmaxf(l_real + l_sink, 1e-12f);
        }
        const float inv_l = (l_tot > 0.0f) ? (sink_scale / fmaxf(l_tot, 1e-12f)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s = tid + k * R4_ATTN_THREADS;
            if (s < num_splits) {
                sh_w[s] = reg_l[k] * inv_l;
            }
        }
    }
    __syncthreads();

    if (partial_is_fp16) {
        const __half* p_h = reinterpret_cast<const __half*>(partial_out) + q_slot * num_splits * dim;
        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
            float acc = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = sh_w[s];
                if (ws != 0.0f) {
                    acc = fmaf(__half2float(p_h[static_cast<int64_t>(s) * dim + d]), ws, acc);
                }
            }
            sh_out[d] = acc;
        }
    } else {
        const float* p_f = reinterpret_cast<const float*>(partial_out) + q_slot * num_splits * dim;
        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
            float acc = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = sh_w[s];
                if (ws != 0.0f) {
                    acc = fmaf(p_f[static_cast<int64_t>(s) * dim + d], ws, acc);
                }
            }
            sh_out[d] = acc;
        }
    }
    __syncthreads();

    const int64_t gate_head_off =
        static_cast<int64_t>(b) * gate_b_stride + static_cast<int64_t>(qh) * gate_h_stride;
    if (do_inv_fwht != 0) {
        r4_warp_fwht_finish(
            sh_out, dim, tid,
            nullptr, attn_gate, gate_head_off, gate_dtype,
            out_final + q_slot * dim,
            nullptr, nullptr, 0, 0);
    } else {
        float* dst = out_final + q_slot * dim;
        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
            float v = sh_out[d];
            if (attn_gate != nullptr) {
                const float g = r4_load_typed(attn_gate, gate_head_off + d, gate_dtype);
                v *= r4_sigmoid(g);
            }
            dst[d] = v;
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// High-precision FP32/FP16/BF16 Inkling decode attention (FP32 online softmax accumulator).
__global__ void __launch_bounds__(R4_ATTN_THREADS, 4)
inkling_decode_attn_dense_kernel(
    const float* __restrict__ q_in,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_rel_ptr,
    const void* __restrict__ rel_table_ptr,
    const void* __restrict__ sink_logit_ptr,
    const void* __restrict__ attn_gate_ptr,
    const void* __restrict__ q_pos_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int dim,
    int d_rel,
    int rel_extent,
    int rel_h_mode,
    int kv_dtype,
    int q_rel_dtype,
    int rel_dtype,
    int sink_dtype,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int seq_is_i64,
    int seq_per_batch,
    int q_pos_is_i64,
    int q_pos_per_batch,
    int num_splits,
    int sliding_window,
    int log_scale_n_floor,
    float log_scale_alpha,
    float attn_scale,
    float rel_scale_arg,
    float qk_l2_clip,
    float rel_l2_clip,
    float v_norm_eps) {
    const int qh = static_cast<int>(blockIdx.x);
    const int kvh = qh / gqa_ratio;
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);

    const int seq_idx = (seq_per_batch != 0) ? b : 0;
    const int64_t raw_seq = seq_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[seq_idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[seq_idx]);
    const int eff_seq = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    int q_pos = (eff_seq > 0) ? (eff_seq - 1) : 0;
    if (q_pos_ptr != nullptr) {
        const int qp_idx = (q_pos_per_batch != 0) ? b : 0;
        const int64_t raw_qp = q_pos_is_i64
            ? reinterpret_cast<const int64_t*>(q_pos_ptr)[qp_idx]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(q_pos_ptr)[qp_idx]);
        q_pos = static_cast<int>(raw_qp);
    }

    float eff_scale = attn_scale;
    if (log_scale_alpha != 0.0f && log_scale_n_floor > 0 && eff_seq > log_scale_n_floor) {
        const float ratio = static_cast<float>(eff_seq) / static_cast<float>(log_scale_n_floor);
        eff_scale = attn_scale * fmaf(log_scale_alpha, logf(ratio), 1.0f);
    }
    const float eff_rel_scale = (rel_scale_arg >= 0.0f) ? rel_scale_arg : eff_scale;
    const float eff_scale_log2 = eff_scale * R4_LOG2E;
    const float eff_rel_scale_log2 = eff_rel_scale * R4_LOG2E;

    const int t_min = (sliding_window > 0 && eff_seq > sliding_window) ? (eff_seq - sliding_window) : 0;
    const int win_len = eff_seq - t_min;
    const int t_start = t_min + static_cast<int>((static_cast<int64_t>(win_len) * split_id) / num_splits);
    const int t_end = t_min + static_cast<int>((static_cast<int64_t>(win_len) * (split_id + 1)) / num_splits);

    __shared__ __align__(16) float sh_acc[R4_ATTN_THREADS * 16];
    __shared__ float sh_w[32];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ float sh_q_rel[32];

    const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;

    if (t_start < t_end) {
        if (q_rel_ptr != nullptr && rel_table_ptr != nullptr && d_rel > 0) {
            if (tid < d_rel) {
                sh_q_rel[tid] = r4_load_typed(q_rel_ptr, q_slot * d_rel + tid, q_rel_dtype);
            }
            __syncthreads();
            if (rel_l2_clip > 0.0f && tid < 32) {
                float rsq = (tid < d_rel) ? (sh_q_rel[tid] * sh_q_rel[tid]) : 0.0f;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    rsq += __shfl_xor_sync(0xFFFFFFFFu, rsq, delta);
                }
                const float rn = sqrtf(rsq + 1e-12f);
                if (rn > rel_l2_clip && tid < d_rel) {
                    sh_q_rel[tid] *= (rel_l2_clip / rn);
                }
            }
            __syncthreads();
        }

        float q_reg[16];
        const float* q_row = q_in + q_slot * dim + blk * 16;
        float q_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = q_row[i];
            q_reg[i] = v;
            q_sq = fmaf(v, v, q_sq);
        }
        if (qk_l2_clip > 0.0f) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 2);
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 1);
            if (lanes_per_tok >= 8) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 4);
            if (lanes_per_tok >= 16) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 8);
            if (lanes_per_tok >= 32) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 16);
            const float qn = sqrtf(q_sq + 1e-12f);
            if (qn > qk_l2_clip) {
                const float cs = qk_l2_clip / qn;
                #pragma unroll
                for (int i = 0; i < 16; ++i) q_reg[i] *= cs;
            }
        }

        float acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        float m_val = -1e30f;
        float l_val = 0.0f;

        const int64_t kv_head_base =
            (static_cast<int64_t>(b) * n_kv_heads + kvh) * static_cast<int64_t>(max_seq_len) * dim;
        const int64_t rel_head_off =
            (rel_h_mode == 2) ? (static_cast<int64_t>(qh) * rel_extent * d_rel)
                              : ((rel_h_mode == 1) ? (static_cast<int64_t>(kvh) * rel_extent * d_rel) : 0);
        const bool has_rel = (q_rel_ptr != nullptr && rel_table_ptr != nullptr && d_rel > 0);
        const float inv_dim = 1.0f / static_cast<float>(dim);

        // Prevent nvcc sm_120 auto-unroller from truncating 64-bit KV pointer offsets.
        #pragma unroll 1
        for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
            const int t = t_base + grp;
            const bool active = (t < t_end);

            float dot = 0.0f;
            float k_sq = 0.0f;
            if (active) {
                const int64_t tok_off = kv_head_base + static_cast<int64_t>(t) * dim + blk * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float kv = r4_load_typed(k_cache, tok_off + i, kv_dtype);
                    dot = fmaf(q_reg[i], kv, dot);
                    k_sq = fmaf(kv, kv, k_sq);
                }
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 2);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 1);
            if (lanes_per_tok >= 8) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 4);
            }
            if (lanes_per_tok >= 16) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 8);
            }
            if (lanes_per_tok >= 32) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 16);
            }
            if (active && qk_l2_clip > 0.0f) {
                const float kn = sqrtf(k_sq + 1e-12f);
                if (kn > qk_l2_clip) {
                    dot *= (qk_l2_clip / kn);
                }
            }
            float sc = dot * eff_scale_log2;

            if (has_rel) {
                float r_dot = 0.0f;
                float r_sq = 0.0f;
                if (active) {
                    int dist = q_pos - t;
                    if (dist < 0) dist = 0;
                    if (dist >= rel_extent) dist = rel_extent - 1;
                    const int64_t rel_row_off = rel_head_off + static_cast<int64_t>(dist) * d_rel;
                    for (int rd = blk; rd < d_rel; rd += lanes_per_tok) {
                        const float rv = r4_load_typed(rel_table_ptr, rel_row_off + rd, rel_dtype);
                        r_dot = fmaf(sh_q_rel[rd], rv, r_dot);
                        r_sq = fmaf(rv, rv, r_sq);
                    }
                }
                r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 2);
                r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 1);
                r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 2);
                r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 1);
                if (lanes_per_tok >= 8) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 4);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 4);
                }
                if (lanes_per_tok >= 16) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 8);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 8);
                }
                if (lanes_per_tok >= 32) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 16);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 16);
                }
                if (active) {
                    if (rel_l2_clip > 0.0f) {
                        const float rn = sqrtf(r_sq + 1e-12f);
                        if (rn > rel_l2_clip) {
                            r_dot *= (rel_l2_clip / rn);
                        }
                    }
                    sc = fmaf(r_dot, eff_rel_scale_log2, sc);
                }
            }

            const bool do_v = active && (l_val == 0.0f || (sc - m_val) >= R4_VSKIP_LOG2);
            if (__any_sync(0xFFFFFFFFu, do_v)) {
                float v_reg[16];
                float v_sq = 0.0f;
                if (do_v) {
                    const int64_t tok_off = kv_head_base + static_cast<int64_t>(t) * dim + blk * 16;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float vv = r4_load_typed(v_cache, tok_off + i, kv_dtype);
                        v_reg[i] = vv;
                        v_sq = fmaf(vv, vv, v_sq);
                    }
                }
                if (v_norm_eps > 0.0f) {
                    v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 2);
                    v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 1);
                    if (lanes_per_tok >= 8) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 4);
                    if (lanes_per_tok >= 16) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 8);
                    if (lanes_per_tok >= 32) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 16);
                    if (do_v) {
                        const float inv_rms = rsqrtf(v_sq * inv_dim + v_norm_eps);
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) v_reg[i] *= inv_rms;
                    }
                }

                if (do_v) {
                    if (l_val == 0.0f) {
                        m_val = sc;
                        l_val = 1.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] = v_reg[i];
                    } else if (sc > m_val) {
                        const float alpha = r4_fast_exp2f(m_val - sc);
                        m_val = sc;
                        l_val = fmaf(l_val, alpha, 1.0f);
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] = fmaf(acc[i], alpha, v_reg[i]);
                    } else {
                        const float w_exp = r4_fast_exp2f(sc - m_val);
                        l_val += w_exp;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] = fmaf(v_reg[i], w_exp, acc[i]);
                    }
                }
            }
        }

        if (blk == 0) {
            sh_m[grp] = m_val;
            sh_l[grp] = l_val;
        }
        float* dst_sh = sh_acc + grp * dim + blk * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst_sh[i] = acc[i];
        __syncthreads();

        if (tid < 32) {
            const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
            const float my_m = has_g ? sh_m[tid] : -1e30f;
            const float my_l = has_g ? sh_l[tid] : 0.0f;
            float m_blk = my_m;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
            }
            const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
            float l_blk = my_l * my_w;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
            }

            float sink_scale = 1.0f;
            if (num_splits == 1 && sink_logit_ptr != nullptr && l_blk > 0.0f) {
                const float s_log2 = r4_load_typed(sink_logit_ptr, qh, sink_dtype) * R4_LOG2E;
                const float m_all = fmaxf(m_blk, s_log2);
                const float l_real = l_blk * r4_fast_exp2f(m_blk - m_all);
                const float l_sink = r4_fast_exp2f(s_log2 - m_all);
                sink_scale = l_real / fmaxf(l_real + l_sink, 1e-12f);
            }
            const float inv_l = (l_blk > 0.0f) ? (sink_scale / fmaxf(l_blk, 1e-12f)) : 0.0f;
            if (tid < n_toks) sh_w[tid] = my_w * inv_l;
            if (num_splits > 1 && tid == 0) {
                const int64_t slot = q_slot * num_splits + split_id;
                partial_m[slot] = m_blk;
                partial_l[slot] = l_blk;
            }
        }
        __syncthreads();

        if (num_splits == 1) {
            const int64_t gate_head_off =
                static_cast<int64_t>(b) * gate_b_stride + static_cast<int64_t>(qh) * gate_h_stride;
            float* dst = out_final + q_slot * dim;
            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                float o = 0.0f;
                for (int gg = 0; gg < n_toks; ++gg) {
                    o = fmaf(sh_acc[gg * dim + d], sh_w[gg], o);
                }
                if (attn_gate_ptr != nullptr) {
                    const float g = r4_load_typed(attn_gate_ptr, gate_head_off + d, gate_dtype);
                    o *= r4_sigmoid(g);
                }
                dst[d] = o;
            }
        } else {
            const int64_t slot = q_slot * num_splits + split_id;
            float* dst = partial_out + slot * dim;
            for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                float o = 0.0f;
                for (int gg = 0; gg < n_toks; ++gg) {
                    o = fmaf(sh_acc[gg * dim + d], sh_w[gg], o);
                }
                dst[d] = o;
            }
        }
    } else {
        if (num_splits == 1) {
            float* dst = out_final + q_slot * dim;
            for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
        } else {
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            float* dst = partial_out + slot * dim;
            for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// R4KV quantized (4b/2b) Inkling decode attention with lop3.b32 unpack, on-the-fly
// K L2 clip, V RMSNorm, d_rel relative position bias, sink logit, gate, and log scaling.
template <int K_BITS, int V_BITS>
__global__ void __launch_bounds__(R4_ATTN_THREADS, 4)
r4kv_inkling_decode_attn_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scales,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ q_rel_ptr,
    const void* __restrict__ rel_table_ptr,
    const void* __restrict__ sink_logit_ptr,
    const void* __restrict__ attn_gate_ptr,
    const void* __restrict__ q_pos_ptr,
    void* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ out_final,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int d_rel,
    int rel_extent,
    int rel_h_mode,
    int q_rel_dtype,
    int rel_dtype,
    int sink_dtype,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int seq_is_i64,
    int seq_per_batch,
    int q_pos_is_i64,
    int q_pos_per_batch,
    int num_splits,
    int q_is_rotated,
    int partial_is_fp16,
    int sliding_window,
    int log_scale_n_floor,
    float log_scale_alpha,
    float attn_scale,
    float rel_scale_arg,
    float qk_l2_clip,
    float rel_l2_clip,
    float v_norm_eps) {
    const int qh = static_cast<int>(blockIdx.x);
    const int kvh = qh / gqa_ratio;
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int lanes_per_tok = dim >> 4;
    const int n_toks = R4_ATTN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int sc_grp = blk >> 1;

    const int seq_idx = (seq_per_batch != 0) ? b : 0;
    const int64_t raw_seq = seq_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[seq_idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[seq_idx]);
    const int eff_seq = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    int q_pos = (eff_seq > 0) ? (eff_seq - 1) : 0;
    if (q_pos_ptr != nullptr) {
        const int qp_idx = (q_pos_per_batch != 0) ? b : 0;
        const int64_t raw_qp = q_pos_is_i64
            ? reinterpret_cast<const int64_t*>(q_pos_ptr)[qp_idx]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(q_pos_ptr)[qp_idx]);
        q_pos = static_cast<int>(raw_qp);
    }

    float eff_scale = attn_scale;
    if (log_scale_alpha != 0.0f && log_scale_n_floor > 0 && eff_seq > log_scale_n_floor) {
        const float ratio = static_cast<float>(eff_seq) / static_cast<float>(log_scale_n_floor);
        eff_scale = attn_scale * fmaf(log_scale_alpha, logf(ratio), 1.0f);
    }
    const float eff_rel_scale = (rel_scale_arg >= 0.0f) ? rel_scale_arg : eff_scale;
    const float eff_scale_log2 = eff_scale * R4_LOG2E;
    const float eff_rel_scale_log2 = eff_rel_scale * R4_LOG2E;

    const int t_min = (sliding_window > 0 && eff_seq > sliding_window) ? (eff_seq - sliding_window) : 0;
    const int win_len = eff_seq - t_min;
    const int t_start = t_min + static_cast<int>((static_cast<int64_t>(win_len) * split_id) / num_splits);
    const int t_end = t_min + static_cast<int>((static_cast<int64_t>(win_len) * (split_id + 1)) / num_splits);

    __shared__ __align__(16) __half sh_acc[R4_ATTN_THREADS * 16];
    __shared__ float sh_w[32];
    __shared__ __align__(16) float sh_out[512];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ float sh_q_rel[32];

    const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;

    if (t_start < t_end) {
        if (q_rel_ptr != nullptr && rel_table_ptr != nullptr && d_rel > 0) {
            if (tid < d_rel) {
                sh_q_rel[tid] = r4_load_typed(q_rel_ptr, q_slot * d_rel + tid, q_rel_dtype);
            }
            __syncthreads();
            if (rel_l2_clip > 0.0f && tid < 32) {
                float rsq = (tid < d_rel) ? (sh_q_rel[tid] * sh_q_rel[tid]) : 0.0f;
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    rsq += __shfl_xor_sync(0xFFFFFFFFu, rsq, delta);
                }
                const float rn = sqrtf(rsq + 1e-12f);
                if (rn > rel_l2_clip && tid < d_rel) {
                    sh_q_rel[tid] *= (rel_l2_clip / rn);
                }
            }
            __syncthreads();
        }

        // Load Q into sh_out, apply qk_l2_clip (orthonormal-invariant under FWHT), FWHT if needed.
        const float* src_q = q_in + q_slot * dim;
        for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
            sh_out[d] = src_q[d];
        }
        __syncthreads();
        if (qk_l2_clip > 0.0f) {
            float q_sq = 0.0f;
            for (int d = blk; d < dim; d += lanes_per_tok) {
                const float v = sh_out[d];
                q_sq = fmaf(v, v, q_sq);
            }
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 2);
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 1);
            if (lanes_per_tok >= 8) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 4);
            if (lanes_per_tok >= 16) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 8);
            if (lanes_per_tok >= 32) q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, 16);
            const float qn = sqrtf(q_sq + 1e-12f);
            if (qn > qk_l2_clip) {
                const float cs = qk_l2_clip / qn;
                for (int d = tid; d < dim; d += R4_ATTN_THREADS) {
                    sh_out[d] *= cs;
                }
            }
            __syncthreads();
        }
        if (!q_is_rotated) {
            if (tid < 32) {
                r4_warp_fwht_smem(sh_out, dim, lane);
            }
            __syncthreads();
        }

        uint32_t q_pk[4];
        float q_sc, q_bias;
        r4_quantize_q16<K_BITS>(
            reinterpret_cast<const float4*>(sh_out + blk * 16),
            eff_scale_log2, q_pk, q_sc, q_bias);
        __syncthreads();

        __half2 acc[8];
        const __half2 h_zero = __float2half2_rn(0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = h_zero;
        float m_val = -1e30f;
        float l_val = 0.0f;

        const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
        const uint8_t* kp_head = k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * k_bpt;
        const __half* ks_head = k_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;
        const uint8_t* vp_head = v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * v_bpt;
        const __half* vs_head = v_scales + kv_head_idx * static_cast<int64_t>(max_seq_len) * n_groups;
        const int64_t rel_head_off =
            (rel_h_mode == 2) ? (static_cast<int64_t>(qh) * rel_extent * d_rel)
                              : ((rel_h_mode == 1) ? (static_cast<int64_t>(kvh) * rel_extent * d_rel) : 0);
        const bool has_rel = (q_rel_ptr != nullptr && rel_table_ptr != nullptr && d_rel > 0);
        const float inv_dim = 1.0f / static_cast<float>(dim);

        // Prevent nvcc sm_120 auto-unroller from truncating 64-bit KV pointer offsets.
        #pragma unroll 1
        for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
            const int t = t_base + grp;
            const bool active = (t < t_end);

            float dot = 0.0f;
            float k_sq = 0.0f;
            if (active) {
                const float ks = __half2float(ks_head[static_cast<int64_t>(t) * n_groups + sc_grp]);
                uint32_t k0, k1, k2, k3;
                if constexpr (K_BITS == 4) {
                    const uint2 kw = r4_ldg_u2(
                        reinterpret_cast<const uint2*>(kp_head + static_cast<int64_t>(t) * k_bpt) + blk);
                    k0 = kw.x & 0x0F0F0F0Fu;
                    k1 = (kw.x >> 4) & 0x0F0F0F0Fu;
                    k2 = kw.y & 0x0F0F0F0Fu;
                    k3 = (kw.y >> 4) & 0x0F0F0F0Fu;
                } else {
                    const uint32_t kw = r4_ldg_u32(
                        reinterpret_cast<const uint32_t*>(kp_head + static_cast<int64_t>(t) * k_bpt) + blk);
                    k0 = kw & 0x03030303u;
                    k1 = (kw >> 2) & 0x03030303u;
                    k2 = (kw >> 4) & 0x03030303u;
                    k3 = (kw >> 6) & 0x03030303u;
                }
                int32_t idot = r4_dp4a_u8s8(k0, q_pk[0], 0);
                idot = r4_dp4a_u8s8(k1, q_pk[1], idot);
                idot = r4_dp4a_u8s8(k2, q_pk[2], idot);
                idot = r4_dp4a_u8s8(k3, q_pk[3], idot);
                dot = (static_cast<float>(idot) + q_bias) * q_sc * ks;

                if (qk_l2_clip > 0.0f) {
                    int32_t sum_u2 = r4_dp4a_u8s8(k0, k0, 0);
                    sum_u2 = r4_dp4a_u8s8(k1, k1, sum_u2);
                    sum_u2 = r4_dp4a_u8s8(k2, k2, sum_u2);
                    sum_u2 = r4_dp4a_u8s8(k3, k3, sum_u2);
                    int32_t sum_u1 = r4_dp4a_u8s8(k0, 0x01010101u, 0);
                    sum_u1 = r4_dp4a_u8s8(k1, 0x01010101u, sum_u1);
                    sum_u1 = r4_dp4a_u8s8(k2, 0x01010101u, sum_u1);
                    sum_u1 = r4_dp4a_u8s8(k3, 0x01010101u, sum_u1);
                    float local_sq;
                    if constexpr (K_BITS == 4) {
                        local_sq = static_cast<float>(sum_u2 - 16 * sum_u1 + 1024);
                    } else {
                        local_sq = fmaf(-3.0f, static_cast<float>(sum_u1), static_cast<float>(sum_u2) + 36.0f);
                    }
                    k_sq = local_sq * (ks * ks);
                }
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (lanes_per_tok >= 8) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);

            if (qk_l2_clip > 0.0f) {
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 2);
                k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 1);
                if (lanes_per_tok >= 8) k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 4);
                if (lanes_per_tok >= 16) k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 8);
                if (lanes_per_tok >= 32) k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, 16);
                if (active) {
                    const float kn = sqrtf(k_sq + 1e-12f);
                    if (kn > qk_l2_clip) {
                        dot *= (qk_l2_clip / kn);
                    }
                }
            }

            if (has_rel) {
                float r_dot = 0.0f;
                float r_sq = 0.0f;
                if (active) {
                    int dist = q_pos - t;
                    if (dist < 0) dist = 0;
                    if (dist >= rel_extent) dist = rel_extent - 1;
                    const int64_t rel_row_off = rel_head_off + static_cast<int64_t>(dist) * d_rel;
                    for (int rd = blk; rd < d_rel; rd += lanes_per_tok) {
                        const float rv = r4_load_typed(rel_table_ptr, rel_row_off + rd, rel_dtype);
                        r_dot = fmaf(sh_q_rel[rd], rv, r_dot);
                        r_sq = fmaf(rv, rv, r_sq);
                    }
                }
                r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 2);
                r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 1);
                r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 2);
                r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 1);
                if (lanes_per_tok >= 8) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 4);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 4);
                }
                if (lanes_per_tok >= 16) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 8);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 8);
                }
                if (lanes_per_tok >= 32) {
                    r_dot += __shfl_xor_sync(0xFFFFFFFFu, r_dot, 16);
                    r_sq += __shfl_xor_sync(0xFFFFFFFFu, r_sq, 16);
                }
                if (active) {
                    if (rel_l2_clip > 0.0f) {
                        const float rn = sqrtf(r_sq + 1e-12f);
                        if (rn > rel_l2_clip) {
                            r_dot *= (rel_l2_clip / rn);
                        }
                    }
                    dot = fmaf(r_dot, eff_rel_scale_log2, dot);
                }
            }

            const bool do_v = active && (l_val == 0.0f || (dot - m_val) >= R4_VSKIP_LOG2);
            if (__any_sync(0xFFFFFFFFu, do_v)) {
                float vs = 0.0f;
                __half2 vh[8];
                float v_sq = 0.0f;
                if (do_v) {
                    vs = __half2float(vs_head[static_cast<int64_t>(t) * n_groups + sc_grp]);
                    uint2 vw = make_uint2(0u, 0u);
                    if constexpr (V_BITS == 4) {
                        vw = r4_ldg_u2(
                            reinterpret_cast<const uint2*>(vp_head + static_cast<int64_t>(t) * v_bpt) + blk);
                    } else {
                        vw.x = r4_ldg_u32(
                            reinterpret_cast<const uint32_t*>(vp_head + static_cast<int64_t>(t) * v_bpt) + blk);
                    }
                    r4_unpack_16_h2_word_perm<V_BITS>(vw, vh);
                    if (v_norm_eps > 0.0f) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 vf = __half22float2(vh[i]);
                            v_sq = fmaf(vf.x, vf.x, fmaf(vf.y, vf.y, v_sq));
                        }
                        v_sq *= (vs * vs);
                    }
                }
                if (v_norm_eps > 0.0f) {
                    v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 2);
                    v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 1);
                    if (lanes_per_tok >= 8) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 4);
                    if (lanes_per_tok >= 16) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 8);
                    if (lanes_per_tok >= 32) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, 16);
                    if (do_v) {
                        vs *= rsqrtf(v_sq * inv_dim + v_norm_eps);
                    }
                }
                if (do_v) {
                    r4_online_softmax_update_h2<8>(dot, vs, vh, m_val, l_val, acc);
                }
            }
        }

        if (blk == 0) {
            sh_m[grp] = m_val;
            sh_l[grp] = l_val;
        }
        __half2* dst_sh = reinterpret_cast<__half2*>(sh_acc + grp * dim + blk * 16);
        if constexpr (V_BITS == 4) {
            dst_sh[0] = __lows2half2(acc[0], acc[1]);
            dst_sh[1] = __lows2half2(acc[2], acc[3]);
            dst_sh[2] = __highs2half2(acc[0], acc[1]);
            dst_sh[3] = __highs2half2(acc[2], acc[3]);
            dst_sh[4] = __lows2half2(acc[4], acc[5]);
            dst_sh[5] = __lows2half2(acc[6], acc[7]);
            dst_sh[6] = __highs2half2(acc[4], acc[5]);
            dst_sh[7] = __highs2half2(acc[6], acc[7]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst_sh[i] = acc[i];
        }
        __syncthreads();

        if (tid < 32) {
            const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
            const float my_m = has_g ? sh_m[tid] : -1e30f;
            const float my_l = has_g ? sh_l[tid] : 0.0f;
            float m_blk = my_m;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
            }
            const float my_w = has_g ? r4_fast_exp2f(my_m - m_blk) : 0.0f;
            float l_blk = my_l * my_w;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
            }
            float sink_scale = 1.0f;
            if (num_splits == 1 && sink_logit_ptr != nullptr && l_blk > 0.0f) {
                const float s_log2 = r4_load_typed(sink_logit_ptr, qh, sink_dtype) * R4_LOG2E;
                const float m_all = fmaxf(m_blk, s_log2);
                const float l_real = l_blk * r4_fast_exp2f(m_blk - m_all);
                const float l_sink = r4_fast_exp2f(s_log2 - m_all);
                sink_scale = l_real / fmaxf(l_real + l_sink, 1e-12f);
            }
            const float inv_l = (l_blk > 0.0f) ? (R4_INV_PROB_SCALE * sink_scale / fmaxf(l_blk, 1e-12f)) : 0.0f;
            if (tid < n_toks) sh_w[tid] = my_w * inv_l;
            if (num_splits > 1 && tid == 0) {
                const int64_t slot = q_slot * num_splits + split_id;
                partial_m[slot] = m_blk;
                partial_l[slot] = l_blk;
            }
        }
        __syncthreads();

        if (num_splits == 1) {
            const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_acc);
            const int n_q4 = dim >> 2;
            for (int d4 = tid; d4 < n_q4; d4 += R4_ATTN_THREADS) {
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int gg = 0; gg < n_toks; ++gg) {
                    const float w = sh_w[gg];
                    const uint2 sh_v = sh_u2[gg * n_q4 + d4];
                    const float2 f0 = __half22float2(r4_u32_to_h2(sh_v.x));
                    const float2 f1 = __half22float2(r4_u32_to_h2(sh_v.y));
                    o0 = fmaf(f0.x, w, o0);
                    o1 = fmaf(f0.y, w, o1);
                    o2 = fmaf(f1.x, w, o2);
                    o3 = fmaf(f1.y, w, o3);
                }
                reinterpret_cast<float4*>(sh_out)[d4] = make_float4(o0, o1, o2, o3);
            }
            __syncthreads();
            const int64_t gate_head_off =
                static_cast<int64_t>(b) * gate_b_stride + static_cast<int64_t>(qh) * gate_h_stride;
            r4_warp_fwht_finish(
                sh_out, dim, tid,
                nullptr, attn_gate_ptr, gate_head_off, gate_dtype,
                out_final + q_slot * dim,
                nullptr, nullptr, 0, 0);
        } else {
            const int64_t slot = q_slot * num_splits + split_id;
            r4_write_partial_from_sh_acc(
                sh_acc, sh_w, partial_out, slot, dim, n_toks, tid, partial_is_fp16);
        }
    } else {
        if (num_splits == 1) {
            float* dst = out_final + q_slot * dim;
            for (int d = tid; d < dim; d += R4_ATTN_THREADS) dst[d] = 0.0f;
        } else {
            const int64_t slot = q_slot * num_splits + split_id;
            if (tid == 0) {
                partial_m[slot] = -1e30f;
                partial_l[slot] = 0.0f;
            }
            r4_zero_partial(partial_out, slot, dim, tid, partial_is_fp16);
        }
    }
    __syncthreads();
    r4_trigger_pdl();
}

// ---------------------------------------------------------------------------
// Kernel 9: Inkling 4-Tap Dynamic Causal Convolution with Graph-Safe Ring Buffer
//   x_in: [B, H, M, D], ring_buf: [B, H, 4, D], ring_pos: [1] or [B]
//   tap_mode: 0=[B,H,M,4], 1=[H,4], 2=[H,D,4], 3=[B,H,M,D,4]
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
inkling_dyn_conv4_kernel(
    const void* __restrict__ x_in,
    void* __restrict__ ring_buf,
    const void* __restrict__ taps,
    const void* __restrict__ ring_pos_ptr,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ bias_ptr,
    void* __restrict__ y_out,
    int b_sz,
    int n_heads,
    int m_tok,
    int dim,
    int tap_mode,
    int bias_per_dim,
    int x_dtype,
    int ring_dtype,
    int tap_dtype,
    int res_dtype,
    int bias_dtype,
    int pos_is_i64,
    int pos_per_batch,
    int update_ring,
    void* __restrict__ hist_ptr,
    int hist_cap,
    int hist_dtype) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(b_sz) * n_heads * dim;
    if (idx >= total) {
        return;
    }
    const int d = static_cast<int>(idx % dim);
    const int64_t bh = idx / dim;
    const int h = static_cast<int>(bh % n_heads);
    const int b = static_cast<int>(bh / n_heads);

    const int pos_idx = (pos_per_batch != 0) ? b : 0;
    const int64_t pos0 = pos_is_i64
        ? reinterpret_cast<const int64_t*>(ring_pos_ptr)[pos_idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ring_pos_ptr)[pos_idx]);
    const int wslot0 = static_cast<int>(pos0 & 3LL);
    const int s0 = (wslot0 + 1) & 3;
    const int s1 = (wslot0 + 2) & 3;
    const int s2 = (wslot0 + 3) & 3;

    const int64_t ring_bh = bh * 4LL;
    float v0 = r4_load_typed(ring_buf, (ring_bh + s0) * dim + d, ring_dtype);
    float v1 = r4_load_typed(ring_buf, (ring_bh + s1) * dim + d, ring_dtype);
    float v2 = r4_load_typed(ring_buf, (ring_bh + s2) * dim + d, ring_dtype);

    const float b_val = (bias_ptr != nullptr)
        ? r4_load_typed(bias_ptr, (bias_per_dim != 0) ? (static_cast<int64_t>(h) * dim + d) : h, bias_dtype)
        : 0.0f;

    float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f;
    if (tap_mode == 1) {
        const int64_t tb = static_cast<int64_t>(h) * 4LL;
        sw0 = r4_load_typed(taps, tb + 0, tap_dtype);
        sw1 = r4_load_typed(taps, tb + 1, tap_dtype);
        sw2 = r4_load_typed(taps, tb + 2, tap_dtype);
        sw3 = r4_load_typed(taps, tb + 3, tap_dtype);
    } else if (tap_mode == 2) {
        const int64_t tb = (static_cast<int64_t>(h) * dim + d) * 4LL;
        sw0 = r4_load_typed(taps, tb + 0, tap_dtype);
        sw1 = r4_load_typed(taps, tb + 1, tap_dtype);
        sw2 = r4_load_typed(taps, tb + 2, tap_dtype);
        sw3 = r4_load_typed(taps, tb + 3, tap_dtype);
    }

    for (int m = 0; m < m_tok; ++m) {
        const int64_t x_off = (bh * m_tok + m) * dim + d;
        const float xm = r4_load_typed(x_in, x_off, x_dtype);
        if (update_ring != 0 && hist_ptr != nullptr && hist_cap > 0) {
            int64_t hslot = (pos0 + static_cast<int64_t>(m)) % static_cast<int64_t>(hist_cap);
            if (hslot < 0) {
                hslot += static_cast<int64_t>(hist_cap);
            }
            const int64_t hist_off = (bh * static_cast<int64_t>(hist_cap) + hslot) * dim + d;
            r4_store_typed(hist_ptr, hist_off, xm, hist_dtype);
        }

        float w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
        if (tap_mode == 0) {
            const int64_t tb = (bh * m_tok + m) * 4LL;
            w0 = r4_load_typed(taps, tb + 0, tap_dtype);
            w1 = r4_load_typed(taps, tb + 1, tap_dtype);
            w2 = r4_load_typed(taps, tb + 2, tap_dtype);
            w3 = r4_load_typed(taps, tb + 3, tap_dtype);
        } else if (tap_mode == 3) {
            const int64_t tb = x_off * 4LL;
            w0 = r4_load_typed(taps, tb + 0, tap_dtype);
            w1 = r4_load_typed(taps, tb + 1, tap_dtype);
            w2 = r4_load_typed(taps, tb + 2, tap_dtype);
            w3 = r4_load_typed(taps, tb + 3, tap_dtype);
        }

        float acc = b_val;
        acc = fmaf(w0, v0, acc);
        acc = fmaf(w1, v1, acc);
        acc = fmaf(w2, v2, acc);
        acc = fmaf(w3, xm, acc);
        if (residual_ptr != nullptr) {
            acc += r4_load_typed(residual_ptr, x_off, res_dtype);
        }
        r4_store_typed(y_out, x_off, acc, x_dtype);

        if (update_ring != 0) {
            const int wslot = (wslot0 + m) & 3;
            r4_store_typed(ring_buf, (ring_bh + wslot) * dim + d, xm, ring_dtype);
        }
        v0 = v1;
        v1 = v2;
        v2 = xm;
    }
}

__global__ void inkling_ring_pos_advance_kernel(
    void* __restrict__ ring_pos_ptr,
    int n_elems,
    int delta,
    int pos_is_i64) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_elems) {
        if (pos_is_i64 != 0) {
            reinterpret_cast<int64_t*>(ring_pos_ptr)[i] += static_cast<int64_t>(delta);
        } else {
            reinterpret_cast<int32_t*>(ring_pos_ptr)[i] += static_cast<int32_t>(delta);
        }
    }
}

// ---------------------------------------------------------------------------
// C++ Entrypoints
// ---------------------------------------------------------------------------

torch::Tensor mate_cuda_qk_norm_rope_r4_pack_ext(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t k_bits,
    int64_t v_bits,
    double norm_eps,
    double weight_offset,
    bool rotate_q,
    double v_norm_eps,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> q_dh_signs_opt,
    c10::optional<torch::Tensor> k_dh_signs_opt,
    c10::optional<torch::Tensor> v_dh_signs_opt,
    int64_t dh_subspace_dim,
    c10::optional<torch::Tensor> rope_pos_vec_opt,
    int64_t q_head_stride) {
    TORCH_CHECK(q_in.is_cuda() && k_in.is_cuda() && v_in.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");

    const int64_t b_sz = q_in.size(0);
    const int64_t m_tok = q_in.size(1);
    const int64_t n_q_heads = q_in.size(2);
    const int64_t n_kv_heads = k_in.size(2);
    const int64_t head_dim = (q_head_stride > 0) ? k_in.size(3) : q_in.size(3);
    TORCH_CHECK(k_in.size(3) == head_dim && v_in.size(3) == head_dim, "k_in/v_in head_dim mismatch");
    if (q_head_stride > 0) {
        TORCH_CHECK(q_head_stride >= head_dim, "q_head_stride must be >= head_dim");
        TORCH_CHECK(
            q_in.size(3) == head_dim || q_in.size(3) == q_head_stride,
            "q_in.size(3) must match head_dim or q_head_stride");
    }
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    const int64_t padded_dim = n_groups * 32;

    c10::cuda::CUDAGuard device_guard(q_in.device());
    int64_t eff_q_head_stride = (q_head_stride > 0) ? q_head_stride : head_dim;
    torch::Tensor q_c;
    if (q_in.stride(3) == 1 &&
        q_in.stride(2) >= head_dim &&
        (q_head_stride <= 0 || q_in.stride(2) == q_head_stride) &&
        (m_tok <= 1 || q_in.stride(1) == n_q_heads * q_in.stride(2)) &&
        (b_sz <= 1 || q_in.stride(0) == m_tok * n_q_heads * q_in.stride(2))) {
        q_c = q_in;
        eff_q_head_stride = q_in.stride(2);
    } else if (q_head_stride > 0 && q_in.size(3) == q_head_stride) {
        q_c = q_in.contiguous();
        eff_q_head_stride = q_head_stride;
    } else {
        q_c = q_in.contiguous();
        eff_q_head_stride = head_dim;
    }
    auto k_c = k_in.contiguous();
    auto v_c = v_in.contiguous();
    auto cos_c = cos_cache.contiguous();
    auto sin_c = sin_cache.contiguous();
    auto pos_c = pos_t.contiguous();

    auto q_out = torch::empty({b_sz, n_q_heads, m_tok, padded_dim}, q_c.options().dtype(torch::kFloat32));

    torch::Tensor qnw_c, knw_c, bk_c, rpos_c;
    torch::Tensor q_dh_c, k_dh_c, v_dh_c;
    const void* qnw_ptr = nullptr;
    const void* knw_ptr = nullptr;
    const float* bk_ptr = nullptr;
    const void* rpos_ptr = nullptr;
    int rpos_is_i64 = 0;
    const int8_t* q_dh_ptr = nullptr;
    const int8_t* k_dh_ptr = nullptr;
    const int8_t* v_dh_ptr = nullptr;
    int qnw_dt = 0, knw_dt = 0;
    if (q_norm_w.has_value() && q_norm_w.value().defined() && q_norm_w.value().numel() > 0) {
        qnw_c = q_norm_w.value().contiguous();
        qnw_ptr = qnw_c.data_ptr();
        qnw_dt = r4_dtype_to_code(qnw_c.scalar_type());
    }
    if (k_norm_w.has_value() && k_norm_w.value().defined() && k_norm_w.value().numel() > 0) {
        knw_c = k_norm_w.value().contiguous();
        knw_ptr = knw_c.data_ptr();
        knw_dt = r4_dtype_to_code(knw_c.scalar_type());
    }
    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        TORCH_CHECK(bk_c.is_cuda(), "carrier_bk must be CUDA");
        TORCH_CHECK(bk_c.numel() >= n_kv_heads * head_dim, "carrier_bk shape mismatch");
        bk_ptr = bk_c.data_ptr<float>();
    }
    if (rope_pos_vec_opt.has_value() && rope_pos_vec_opt.value().defined() && rope_pos_vec_opt.value().numel() > 0) {
        rpos_c = rope_pos_vec_opt.value().contiguous();
        TORCH_CHECK(rpos_c.is_cuda(), "rope_pos_vec must be CUDA");
        TORCH_CHECK(rpos_c.numel() >= m_tok, "rope_pos_vec must have >= M elements");
        TORCH_CHECK(
            rpos_c.scalar_type() == torch::kInt64 || rpos_c.scalar_type() == torch::kInt32,
            "rope_pos_vec must be int32 or int64");
        rpos_ptr = rpos_c.data_ptr();
        rpos_is_i64 = (rpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }
    if (q_dh_signs_opt.has_value() && q_dh_signs_opt.value().defined() && q_dh_signs_opt.value().numel() > 0) {
        q_dh_c = q_dh_signs_opt.value().to(torch::kInt8).contiguous();
        TORCH_CHECK(q_dh_c.is_cuda(), "q_dh_signs must be CUDA");
        TORCH_CHECK(q_dh_c.numel() >= n_q_heads * head_dim, "q_dh_signs shape mismatch");
        q_dh_ptr = q_dh_c.data_ptr<int8_t>();
    }
    if (k_dh_signs_opt.has_value() && k_dh_signs_opt.value().defined() && k_dh_signs_opt.value().numel() > 0) {
        k_dh_c = k_dh_signs_opt.value().to(torch::kInt8).contiguous();
        TORCH_CHECK(k_dh_c.is_cuda(), "k_dh_signs must be CUDA");
        TORCH_CHECK(k_dh_c.numel() >= n_kv_heads * head_dim, "k_dh_signs shape mismatch");
        k_dh_ptr = k_dh_c.data_ptr<int8_t>();
    }
    if (v_dh_signs_opt.has_value() && v_dh_signs_opt.value().defined() && v_dh_signs_opt.value().numel() > 0) {
        v_dh_c = v_dh_signs_opt.value().to(torch::kInt8).contiguous();
        TORCH_CHECK(v_dh_c.is_cuda(), "v_dh_signs must be CUDA");
        TORCH_CHECK(v_dh_c.numel() >= n_kv_heads * head_dim, "v_dh_signs shape mismatch");
        v_dh_ptr = v_dh_c.data_ptr<int8_t>();
    }
    if (q_dh_ptr != nullptr || k_dh_ptr != nullptr || v_dh_ptr != nullptr) {
        TORCH_CHECK(dh_subspace_dim == 64 || dh_subspace_dim == 128,
                    "dh_subspace_dim must be 64 or 128 when DH signs are provided");
        TORCH_CHECK((head_dim % dh_subspace_dim) == 0,
                    "head_dim must be divisible by dh_subspace_dim");
    }

    const dim3 grid(
        static_cast<unsigned int>(n_q_heads + 2 * n_kv_heads),
        static_cast<unsigned int>(m_tok),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const void* cos_ptr = (cos_c.numel() > 0 && sin_c.numel() > 0) ? cos_c.data_ptr() : nullptr;
    const void* sin_ptr = (cos_ptr != nullptr) ? sin_c.data_ptr() : nullptr;
    const int cos_dt = (cos_ptr != nullptr) ? r4_dtype_to_code(cos_c.scalar_type()) : 0;
    const int rope_dim = (cos_ptr != nullptr) ? static_cast<int>(cos_c.size(cos_c.dim() - 1)) : 0;
    TORCH_CHECK(rope_dim <= head_dim && (rope_dim & 1) == 0, "rope_dim must be even and <= head_dim");

    qk_norm_rope_r4_pack_kernel<<<grid, 32, 0, stream>>>(
        q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
        qnw_ptr, knw_ptr, cos_ptr, sin_ptr, pos_c.data_ptr(),
        q_out.data_ptr<float>(),
        k_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(k_scales.data_ptr<at::Half>()),
        v_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(v_scales.data_ptr<at::Half>()),
        bk_ptr,
        static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads),
        static_cast<int>(m_tok), static_cast<int>(head_dim), rope_dim,
        static_cast<int>(padded_dim), static_cast<int>(max_seq_len),
        static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
        static_cast<int>(k_bits), static_cast<int>(v_bits),
        r4_dtype_to_code(q_c.scalar_type()),
        r4_dtype_to_code(k_c.scalar_type()),
        r4_dtype_to_code(v_c.scalar_type()),
        qnw_dt, knw_dt, cos_dt,
        (pos_c.scalar_type() == torch::kInt64) ? 1 : 0,
        static_cast<float>(norm_eps), static_cast<float>(weight_offset),
        rotate_q ? 1 : 0,
        static_cast<float>(v_norm_eps),
        q_dh_ptr, k_dh_ptr, v_dh_ptr,
        static_cast<int>(dh_subspace_dim),
        rpos_ptr, rpos_is_i64,
        static_cast<int>(eff_q_head_stride));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

torch::Tensor mate_cuda_qk_norm_rope_r4_pack_dh(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t k_bits,
    int64_t v_bits,
    double norm_eps,
    double weight_offset,
    bool rotate_q,
    double v_norm_eps,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> q_dh_signs_opt,
    c10::optional<torch::Tensor> k_dh_signs_opt,
    c10::optional<torch::Tensor> v_dh_signs_opt,
    int64_t dh_subspace_dim,
    c10::optional<torch::Tensor> rope_pos_vec_opt,
    int64_t q_head_stride) {
    return mate_cuda_qk_norm_rope_r4_pack_ext(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales, k_bits, v_bits,
        norm_eps, weight_offset, rotate_q, v_norm_eps, carrier_bk_opt,
        q_dh_signs_opt, k_dh_signs_opt, v_dh_signs_opt, dh_subspace_dim,
        rope_pos_vec_opt, q_head_stride);
}

torch::Tensor mate_cuda_qk_norm_rope_r4_pack(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t k_bits,
    int64_t v_bits,
    double norm_eps,
    double weight_offset,
    bool rotate_q,
    double v_norm_eps) {
    return mate_cuda_qk_norm_rope_r4_pack_ext(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales, k_bits, v_bits,
        norm_eps, weight_offset, rotate_q, v_norm_eps, c10::nullopt,
        c10::nullopt, c10::nullopt, c10::nullopt, 0, c10::nullopt, 0);
}

void mate_cuda_r4_pack_range_ext(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t k_bits,
    int64_t v_bits,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> cos_cache_opt,
    c10::optional<torch::Tensor> sin_cache_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    bool k_is_pre_rope) {
    TORCH_CHECK(k_in.is_cuda() && v_in.is_cuda(), "k_in/v_in must be CUDA");
    const int64_t b_sz = k_in.size(0);
    const int64_t n_kv_heads = k_in.size(1);
    const int64_t seq_add = k_in.size(2);
    const int64_t head_dim = k_in.size(3);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    const int64_t padded_dim = n_groups * 32;

    if (seq_add == 0) return;
    c10::cuda::CUDAGuard device_guard(k_in.device());
    auto k_c = k_in.contiguous();
    auto v_c = v_in.contiguous();

    torch::Tensor bk_c, cos_c, sin_c, inv_c;
    const float* bk_ptr = nullptr;
    const void* cos_ptr = nullptr;
    const void* sin_ptr = nullptr;
    const float* inv_ptr = nullptr;
    int cos_dt = 0;
    int rope_dim = 0;
    int inv_half = 0;
    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        TORCH_CHECK(bk_c.is_cuda() && bk_c.numel() >= n_kv_heads * head_dim, "invalid carrier_bk");
        bk_ptr = bk_c.data_ptr<float>();
    }
    if (cos_cache_opt.has_value() && cos_cache_opt.value().defined() && cos_cache_opt.value().numel() > 0 &&
        sin_cache_opt.has_value() && sin_cache_opt.value().defined() && sin_cache_opt.value().numel() > 0) {
        cos_c = cos_cache_opt.value().contiguous();
        sin_c = sin_cache_opt.value().contiguous();
        cos_ptr = cos_c.data_ptr();
        sin_ptr = sin_c.data_ptr();
        cos_dt = r4_dtype_to_code(cos_c.scalar_type());
        rope_dim = static_cast<int>(cos_c.size(cos_c.dim() - 1));
    }
    if (rope_inv_freq_opt.has_value() && rope_inv_freq_opt.value().defined() && rope_inv_freq_opt.value().numel() > 0) {
        inv_c = rope_inv_freq_opt.value().to(torch::kFloat32).contiguous();
        inv_ptr = inv_c.data_ptr<float>();
        inv_half = static_cast<int>(inv_c.numel());
    }

    const dim3 grid(
        static_cast<unsigned int>(seq_add),
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    r4_pack_range_kernel<<<grid, 32, 0, stream>>>(
        k_c.data_ptr(), v_c.data_ptr(),
        k_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(k_scales.data_ptr<at::Half>()),
        v_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(v_scales.data_ptr<at::Half>()),
        bk_ptr, cos_ptr, sin_ptr, inv_ptr,
        static_cast<int>(n_kv_heads), static_cast<int>(seq_add),
        static_cast<int>(start_pos), static_cast<int>(head_dim),
        rope_dim, inv_half,
        static_cast<int>(padded_dim), static_cast<int>(max_seq_len),
        static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
        static_cast<int>(k_bits), static_cast<int>(v_bits),
        r4_dtype_to_code(k_c.scalar_type()),
        cos_dt,
        k_is_pre_rope ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_r4_pack_range(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t k_bits,
    int64_t v_bits) {
    mate_cuda_r4_pack_range_ext(
        k_in, v_in, k_packed, k_scales, v_packed, v_scales,
        start_pos, k_bits, v_bits,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, false);
}

std::vector<torch::Tensor> mate_cuda_r4_unpack_range(
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    int64_t start_pos,
    int64_t end_pos,
    int64_t k_bits,
    int64_t v_bits,
    int64_t out_dtype_code) {
    TORCH_CHECK(k_packed.is_cuda() && k_scales.is_cuda() && v_packed.is_cuda() && v_scales.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");
    TORCH_CHECK(out_dtype_code == 0 || out_dtype_code == 1 || out_dtype_code == 2,
                "out_dtype_code must be 0 (fp32), 1 (fp16), or 2 (bf16)");
    TORCH_CHECK(k_packed.dim() == 4 && k_scales.dim() == 4 &&
                v_packed.dim() == 4 && v_scales.dim() == 4,
                "k_packed/k_scales/v_packed/v_scales must be 4D");

    const int64_t b_sz = k_packed.size(0);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    const int64_t dim = n_groups * 32;
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512,
                "dim must be 64, 128, 256, or 512");
    TORCH_CHECK(start_pos >= 0 && end_pos >= start_pos && end_pos <= max_seq_len,
                "invalid [start_pos, end_pos) range for max_seq_len");
    const int64_t n_toks = end_pos - start_pos;

    c10::cuda::CUDAGuard device_guard(k_packed.device());
    c10::ScalarType out_st = (out_dtype_code == 0)
        ? torch::kFloat32
        : ((out_dtype_code == 1) ? torch::kFloat16 : torch::kBFloat16);
    auto out_opts = k_packed.options().dtype(out_st);
    auto k_out = torch::empty({b_sz, n_kv_heads, n_toks, dim}, out_opts);
    auto v_out = torch::empty({b_sz, n_kv_heads, n_toks, dim}, out_opts);
    if (n_toks == 0 || b_sz == 0 || n_kv_heads == 0) {
        return {k_out, v_out};
    }

    auto kp_c = k_packed.contiguous();
    auto ks_c = k_scales.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_c = v_scales.contiguous();

    const dim3 grid(
        static_cast<unsigned int>(n_toks),
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    r4_unpack_range_kernel<<<grid, 64, 0, stream>>>(
        kp_c.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
        vp_c.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
        k_out.data_ptr(),
        v_out.data_ptr(),
        static_cast<int>(n_kv_heads),
        static_cast<int>(n_toks),
        static_cast<int>(start_pos),
        static_cast<int>(max_seq_len),
        static_cast<int>(dim),
        static_cast<int>(k_bpt),
        static_cast<int>(v_bpt),
        static_cast<int>(n_groups),
        static_cast<int>(k_bits),
        static_cast<int>(v_bits),
        static_cast<int>(out_dtype_code));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {k_out, v_out};
}

template <int K_BITS, int V_BITS, bool HAS_CARRIER, bool DUAL_RES_Q>
static void dispatch_r4_gtile_flags(
    int g_tile,
    dim3 grid1,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* seq_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_final_ptr,
    const int8_t* o_signs_ptr,
    int8_t* out_i8_ptr,
    float* out_sc_ptr,
    const void* attn_gate_ptr,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    const float* carrier_bk_ptr,
    const float* rope_inv_freq_ptr,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int o_sub64,
    int skip_o_fwht,
    int partial_is_fp16,
    int single_launch_merge,
    int min_tok_per_split) {
    if constexpr (!HAS_CARRIER && !DUAL_RES_Q) {
        if (g_tile == 8) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 8, false, false, true><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 6) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 6, false, false, true><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 5) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 5, false, false, true><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 4) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 4, false, false, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 3) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 3, false, false, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 2) {
            r4kv_decode_attn_kernel<K_BITS, V_BITS, 2, false, false, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                o_signs_ptr, out_i8_ptr, out_sc_ptr,
                attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
                carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
                n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
                partial_is_fp16, single_launch_merge, min_tok_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }

    r4kv_decode_attn_kernel<K_BITS, V_BITS, 1, HAS_CARRIER, DUAL_RES_Q, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
        q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
        partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
        o_signs_ptr, out_i8_ptr, out_sc_ptr,
        attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
        carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
        n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
        n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
        partial_is_fp16, single_launch_merge, min_tok_per_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_BITS, int V_BITS>
static void dispatch_r4_gtile(
    bool has_carrier,
    bool dual_res_q,
    int g_tile,
    dim3 grid1,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* seq_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_final_ptr,
    const int8_t* o_signs_ptr,
    int8_t* out_i8_ptr,
    float* out_sc_ptr,
    const void* attn_gate_ptr,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    const float* carrier_bk_ptr,
    const float* rope_inv_freq_ptr,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int o_sub64,
    int skip_o_fwht,
    int partial_is_fp16,
    int single_launch_merge,
    int min_tok_per_split) {
    if (!has_carrier && !dual_res_q) {
        dispatch_r4_gtile_flags<K_BITS, V_BITS, false, false>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, o_signs_ptr, out_i8_ptr, out_sc_ptr,
            attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
            n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    } else if (!has_carrier && dual_res_q) {
        dispatch_r4_gtile_flags<K_BITS, V_BITS, false, true>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, o_signs_ptr, out_i8_ptr, out_sc_ptr,
            attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
            n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    } else if (has_carrier && !dual_res_q) {
        dispatch_r4_gtile_flags<K_BITS, V_BITS, true, false>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, o_signs_ptr, out_i8_ptr, out_sc_ptr,
            attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
            n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    } else {
        dispatch_r4_gtile_flags<K_BITS, V_BITS, true, true>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, o_signs_ptr, out_i8_ptr, out_sc_ptr,
            attn_gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            carrier_bk_ptr, rope_inv_freq_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, k_bpt, v_bpt,
            n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2, o_sub64, skip_o_fwht,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    }
}

torch::Tensor mate_cuda_r4kv_decode_attn_ext(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t seq_len_hint,
    int64_t max_splits,
    c10::optional<torch::Tensor> o_signs_opt,
    c10::optional<torch::Tensor> out_i8_opt,
    c10::optional<torch::Tensor> out_sc_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    bool skip_o_fwht,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    bool dual_res_q) {
    TORCH_CHECK(q_in.is_cuda() && k_packed.is_cuda() && v_packed.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(q_in.scalar_type() == torch::kFloat32, "q_in must be float32");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t dim = (q_in.dim() == 4) ? q_in.size(3) : q_in.size(2);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto kp_c = k_packed.contiguous();
    auto ks_c = k_scales.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_c = v_scales.contiguous();
    auto seq_c = seq_len_tensor.contiguous();

    torch::Tensor bk_c, inv_c;
    const float* bk_ptr = nullptr;
    const float* inv_ptr = nullptr;
    int carrier_head_dim = static_cast<int>(dim);
    int rope_half = 0;
    bool has_carrier = false;
    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0 &&
        rope_inv_freq_opt.has_value() && rope_inv_freq_opt.value().defined() && rope_inv_freq_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        inv_c = rope_inv_freq_opt.value().to(torch::kFloat32).contiguous();
        TORCH_CHECK(bk_c.is_cuda() && inv_c.is_cuda(), "carrier_bk and rope_inv_freq must be CUDA");
        TORCH_CHECK(bk_c.dim() == 2 && bk_c.size(0) == n_kv_heads, "carrier_bk must have shape [H_kv, D]");
        carrier_head_dim = static_cast<int>(bk_c.size(1));
        rope_half = static_cast<int>(inv_c.numel());
        TORCH_CHECK(rope_half > 0 && rope_half * 2 <= carrier_head_dim && rope_half * 2 <= dim,
                    "rope_inv_freq length must satisfy 0 < 2*len <= head_dim");
        bk_ptr = bk_c.data_ptr<float>();
        inv_ptr = inv_c.data_ptr<float>();
        has_carrier = true;
    }

    torch::Tensor gate_3d;
    const void* gate_ptr = nullptr;
    int gate_dtype = 0;
    int64_t gate_b_stride = 0;
    int64_t gate_h_stride = 0;
    if (attn_gate_opt.has_value() && attn_gate_opt.value().defined() && attn_gate_opt.value().numel() > 0) {
        const torch::Tensor& g_in = attn_gate_opt.value();
        TORCH_CHECK(g_in.is_cuda(), "attn_gate must be CUDA");
        TORCH_CHECK(g_in.device() == q_in.device(), "attn_gate must be on the same device as q_in");
        gate_dtype = r4_dtype_to_code(g_in.scalar_type());
        if (g_in.dim() == 3) {
            TORCH_CHECK(
                g_in.size(0) == b_sz && g_in.size(1) == n_q_heads && g_in.size(2) == dim,
                "attn_gate 3D shape must be [B, n_q_heads, dim]");
            gate_3d = g_in;
        } else if (g_in.dim() == 4) {
            if (g_in.size(0) == b_sz && g_in.size(1) == 1 && g_in.size(2) == n_q_heads && g_in.size(3) == dim) {
                gate_3d = g_in.squeeze(1);
            } else if (g_in.size(0) == b_sz && g_in.size(1) == n_q_heads && g_in.size(2) == 1 && g_in.size(3) == dim) {
                gate_3d = g_in.squeeze(2);
            } else {
                TORCH_CHECK(false, "attn_gate 4D shape must be [B, 1, n_q_heads, dim] or [B, n_q_heads, 1, dim]");
            }
        } else {
            TORCH_CHECK(false, "attn_gate must be 3D [B, n_q_heads, dim] or 4D [B, 1, n_q_heads, dim] / [B, n_q_heads, 1, dim]");
        }
        if (gate_3d.stride(2) != 1) {
            gate_3d = gate_3d.contiguous();
        }
        gate_ptr = gate_3d.data_ptr();
        gate_b_stride = gate_3d.stride(0);
        gate_h_stride = gate_3d.stride(1);
    }

    const int skip_o_fwht_flag = (skip_o_fwht && gate_ptr == nullptr) ? 1 : 0;

    torch::Tensor o_signs_c;
    const int8_t* o_signs_ptr = nullptr;
    int8_t* out_i8_ptr = nullptr;
    float* out_sc_ptr = nullptr;
    int o_sub64 = 0;
    if (o_signs_opt.has_value() && o_signs_opt.value().defined() && o_signs_opt.value().numel() > 0) {
        TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512,
                    "o_signs fusion requires dim in {64, 128, 256, 512}");
        o_signs_c = o_signs_opt.value().contiguous();
        TORCH_CHECK(o_signs_c.scalar_type() == torch::kInt8, "o_signs must be int8");
        TORCH_CHECK(o_signs_c.numel() >= n_q_heads * dim, "o_signs too small");
        o_signs_ptr = o_signs_c.data_ptr<int8_t>();
    }
    if ((o_signs_ptr != nullptr || skip_o_fwht_flag != 0) &&
        out_i8_opt.has_value() && out_i8_opt.value().defined() && out_i8_opt.value().numel() > 0) {
        TORCH_CHECK(out_sc_opt.has_value() && out_sc_opt.value().defined(),
                    "out_sc must be provided with out_i8");
        TORCH_CHECK(out_i8_opt.value().is_contiguous() && out_sc_opt.value().is_contiguous(),
                    "out_i8 and out_sc must be contiguous");
        out_i8_ptr = out_i8_opt.value().data_ptr<int8_t>();
        out_sc_ptr = out_sc_opt.value().data_ptr<float>();
        if (dim >= 128 && out_sc_opt.value().numel() == b_sz * n_q_heads * (dim / 64)) {
            o_sub64 = 1;
        }
    }

    torch::Tensor out;
    float* out_f32_ptr = nullptr;
    if (out_i8_ptr == nullptr) {
        out = torch::empty_like(q_c);
        out_f32_ptr = out.data_ptr<float>();
    } else {
        out = out_i8_opt.value();
    }

    const auto* dev_props = at::cuda::getCurrentDeviceProperties();
    const int sm_count = dev_props->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const int dev_major = dev_props->major;
    const int dev_minor = dev_props->minor;
    const bool is_blackwell = (dev_major >= 12);
    const bool is_ada_large = (dev_major == 8 && dev_minor == 9 && eff_sm >= 100);
    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    int g_tile = 1;
    if (has_carrier || dual_res_q) {
        // Cap G_TILE = 1 for CarrierKV / Dual-Res-Q so regs/thread stays low (STACK == 0) and compile is fast.
        g_tile = 1;
    } else if (gqa_ratio >= 7) {
        if (dim >= 512 && (gqa_ratio % 4 == 0)) {
            g_tile = 4;
        } else if (gqa_ratio % 8 == 0 || gqa_ratio == 7) {
            g_tile = 8;
        } else if (gqa_ratio % 6 == 0) {
            g_tile = 6;
        } else if (gqa_ratio % 5 == 0) {
            g_tile = 5;
        } else {
            g_tile = 8;
        }
    } else if (gqa_ratio == 6) {
        g_tile = (is_blackwell && dim >= 256) ? 3 : 6;
    } else if (gqa_ratio == 5) {
        g_tile = 5;
    } else if (gqa_ratio == 4) {
        g_tile = 4;
    } else if (gqa_ratio == 3) {
        g_tile = 3;
    } else if (gqa_ratio == 2) {
        g_tile = 2;
    } else {
        g_tile = 1;
    }
    const char* env_max_gtile = std::getenv("MATE_R4KV_MAX_GTILE");
    if (env_max_gtile != nullptr && env_max_gtile[0] >= '1' && env_max_gtile[0] <= '8') {
        const int cap = env_max_gtile[0] - '0';
        if (g_tile > cap) {
            int chosen = 1;
            const int cands[6] = {6, 5, 4, 3, 2, 1};
            for (int c : cands) {
                if (c <= cap && (gqa_ratio % c == 0)) {
                    chosen = c;
                    break;
                }
            }
            if (chosen == 1 && cap > 1) {
                chosen = (cap == 7) ? 6 : cap;
            }
            g_tile = chosen;
        }
    }
    int n_g_tiles = (gqa_ratio + g_tile - 1) / g_tile;

    // Blackwell (sm_120+, dev_major >= 12) uses 512 tok/split floor; sm_89 (including RTX 4090
    // with 128 SMs) uses finer splits so high-SM Ada GPUs are not under-split at 2K-16K context.
    int min_tok_per_split = is_blackwell ? 512 : ((dim >= 256) ? 128 : 256);

    int num_splits = 1;
    const int cap_splits = (max_splits < 1)
        ? 1
        : ((max_splits > R4_MAX_SPLITS_CAP) ? R4_MAX_SPLITS_CAP : static_cast<int>(max_splits));
    int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_seq_len;
    if (eff_len > max_seq_len) eff_len = max_seq_len;
    const int64_t split_min_len = 512;
    if (cap_splits > 1 && eff_len >= split_min_len) {
        const int64_t base_blocks = b_sz * n_kv_heads * n_g_tiles;
        const int64_t target_ctas = is_blackwell
            ? (((eff_len >= 16384) || (dim >= 256 && base_blocks <= 8 && eff_len >= 4096))
                   ? (static_cast<int64_t>(eff_sm) * 4)
                   : ((eff_len >= 4096) ? (static_cast<int64_t>(eff_sm) * 2) : static_cast<int64_t>(eff_sm)))
            : ((eff_len >= 2048) ? (static_cast<int64_t>(eff_sm) * 4) : (static_cast<int64_t>(eff_sm) * 2));
        num_splits = static_cast<int>(target_ctas / base_blocks);

        // Enforce at least 512 tokens per split on Blackwell (caps d=32K splits to <= 64).
        if (is_blackwell && min_tok_per_split < 512) {
            min_tok_per_split = 512;
        }
        const int max_splits_tok = static_cast<int>((eff_len + min_tok_per_split - 1) / min_tok_per_split);
        if (num_splits > max_splits_tok) num_splits = max_splits_tok;

        // Bound partial-buffer traffic: allow up to 8 MB L2-resident partials on Blackwell (96 MB L2)
        // and 4 MB on high-SM Ada (72 MB L2 on RTX 4090).
        const int64_t kv_bytes_per_tok = k_bpt + v_bpt + 2 * n_groups * 2;
        const int64_t kv_bytes_per_layer = b_sz * n_kv_heads * eff_len * kv_bytes_per_tok;
        const int64_t partial_bytes_per_split = 2 * b_sz * n_q_heads * dim * 2;
        int64_t partial_budget = kv_bytes_per_layer / 4;
        if (is_blackwell && partial_budget < (8LL * 1024 * 1024)) {
            partial_budget = 8LL * 1024 * 1024;
        } else if (is_ada_large && partial_budget < (4LL * 1024 * 1024)) {
            partial_budget = 4LL * 1024 * 1024;
        }
        int max_splits_bw = static_cast<int>(partial_budget / partial_bytes_per_split);
        if (max_splits_bw < 1) max_splits_bw = 1;
        if (num_splits > max_splits_bw) num_splits = max_splits_bw;

        if (num_splits > cap_splits) num_splits = cap_splits;
        if (num_splits < 1) num_splits = 1;

        // Exact SM-wave alignment on Blackwell (dev_major >= 12): avoid partial tail waves.
        if (is_blackwell && num_splits > 1) {
            const int64_t total_ctas = num_splits * base_blocks;
            if (total_ctas > eff_sm) {
                const int64_t full_waves = total_ctas / eff_sm;
                const int64_t rem = total_ctas - full_waves * eff_sm;
                if (rem > 0 && rem < (eff_sm * 3) / 4) {
                    const int aligned = static_cast<int>((full_waves * eff_sm) / base_blocks);
                    if (aligned >= 1) num_splits = aligned;
                }
            }
        }
    }
    if (num_splits == 1) {
        g_tile = 1;
        n_g_tiles = gqa_ratio;
    }

    torch::Tensor p_out_buf, p_m_buf, p_l_buf;
    void* partial_out_ptr = nullptr;
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    int partial_is_fp16 = 1;

    if (num_splits > 1) {
        const int64_t need_out = b_sz * n_q_heads * num_splits * dim;
        const int64_t need_ml = b_sz * n_q_heads * num_splits;
        if (partial_out_opt.has_value() && partial_out_opt.value().defined() &&
            partial_m_opt.has_value() && partial_m_opt.value().defined() &&
            partial_l_opt.has_value() && partial_l_opt.value().defined() &&
            partial_out_opt.value().numel() >= need_out &&
            partial_m_opt.value().numel() >= need_ml &&
            partial_l_opt.value().numel() >= need_ml &&
            (partial_out_opt.value().scalar_type() == torch::kFloat16 ||
             partial_out_opt.value().scalar_type() == torch::kFloat32)) {
            p_out_buf = partial_out_opt.value().contiguous();
            p_m_buf = partial_m_opt.value().contiguous();
            p_l_buf = partial_l_opt.value().contiguous();
            TORCH_CHECK(
                p_m_buf.scalar_type() == torch::kFloat32 && p_l_buf.scalar_type() == torch::kFloat32,
                "partial_m and partial_l must be float32");
            partial_is_fp16 = (p_out_buf.scalar_type() == torch::kFloat16) ? 1 : 0;
        } else {
            p_out_buf = torch::empty(
                {b_sz, n_q_heads, num_splits, dim}, q_c.options().dtype(torch::kFloat16));
            p_m_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            p_l_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            partial_is_fp16 = 1;
        }
        partial_out_ptr = p_out_buf.data_ptr();
        pm_ptr = p_m_buf.data_ptr<float>();
        pl_ptr = p_l_buf.data_ptr<float>();
    }

    const int64_t total_tiles = b_sz * n_kv_heads * n_g_tiles;
    const int max_g_cnt = (gqa_ratio < g_tile) ? gqa_ratio : g_tile;
    const char* env_sl = std::getenv("MATE_R4KV_SINGLE_LAUNCH");
    int single_launch_merge = 0;
    if (env_sl != nullptr && env_sl[0] == '1') {
        single_launch_merge = (num_splits > 1 && total_tiles <= R4_SPLIT_DONE_SLOTS) ? 1 : 0;
    } else if (env_sl != nullptr && env_sl[0] == '0') {
        single_launch_merge = 0;
    } else if (is_blackwell) {
        // Route large split counts and wider GQA tiles to the 32-CTA r4kv_merge_fwht_kernel
        // with 128-bit uint4 loads and PDL chaining instead of the serial 8-CTA tail.
        single_launch_merge =
            (num_splits > 1 && num_splits <= 16 &&
             max_g_cnt <= 2 && total_tiles <= R4_SPLIT_DONE_SLOTS) ? 1 : 0;
    } else {
        single_launch_merge =
            (num_splits > 1 && num_splits <= 16 &&
             max_g_cnt <= 2 && total_tiles <= R4_SPLIT_DONE_SLOTS) ? 1 : 0;
    }

    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads * n_g_tiles),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(attn_scale) * R4_LOG2E;
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    if (k_bits == 4 && v_bits == 4) {
        dispatch_r4_gtile<4, 4>(
            has_carrier, dual_res_q, g_tile, grid1, stream, q_c.data_ptr<float>(),
            kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            seq_c.data_ptr(), partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2, o_sub64, skip_o_fwht_flag,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    } else if (k_bits == 4 && v_bits == 2) {
        dispatch_r4_gtile<4, 2>(
            has_carrier, dual_res_q, g_tile, grid1, stream, q_c.data_ptr<float>(),
            kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            seq_c.data_ptr(), partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2, o_sub64, skip_o_fwht_flag,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    } else {
        dispatch_r4_gtile<2, 2>(
            has_carrier, dual_res_q, g_tile, grid1, stream, q_c.data_ptr<float>(),
            kp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            seq_c.data_ptr(), partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2, o_sub64, skip_o_fwht_flag,
            partial_is_fp16, single_launch_merge, min_tok_per_split);
    }

    if (num_splits > 1 && !single_launch_merge) {
        const dim3 grid2(static_cast<unsigned int>(n_q_heads), static_cast<unsigned int>(b_sz));
        r4kv_merge_fwht_kernel<<<grid2, R4_ATTN_THREADS, 0, stream>>>(
            partial_out_ptr, pm_ptr, pl_ptr, seq_c.data_ptr(), out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            static_cast<int>(n_q_heads), num_splits,
            static_cast<int>(max_seq_len), seq_is_i64, min_tok_per_split,
            static_cast<int>(dim), o_sub64, skip_o_fwht_flag, partial_is_fp16);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

torch::Tensor mate_cuda_r4kv_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t seq_len_hint,
    int64_t max_splits,
    c10::optional<torch::Tensor> o_signs_opt,
    c10::optional<torch::Tensor> out_i8_opt,
    c10::optional<torch::Tensor> out_sc_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    bool skip_o_fwht) {
    return mate_cuda_r4kv_decode_attn_ext(
        q_in, k_packed, k_scales, v_packed, v_scales, seq_len_tensor,
        k_bits, v_bits, attn_scale, q_is_rotated,
        partial_out_opt, partial_m_opt, partial_l_opt, seq_len_hint, max_splits,
        o_signs_opt, out_i8_opt, out_sc_opt, attn_gate_opt, skip_o_fwht,
        c10::nullopt, c10::nullopt, false);
}

template <int K_BITS, int V_BITS, bool HAS_CARRIER, bool DUAL_RES_Q>
static void dispatch_r4_tree_mtile(
    int m_tile,
    dim3 grid,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* prefix_ptr,
    const int32_t* mask_ptr,
    const void* k_tree_ptr,
    const void* v_tree_ptr,
    const float* bk_ptr,
    const float* inv_ptr,
    const void* tpos_ptr,
    float* out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int n_m_tiles,
    int max_seq_len,
    int dim,
    int head_dim,
    int carrier_head_dim,
    int rope_half,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int prefix_is_i64,
    int tpos_is_i64,
    int tree_kv_dtype,
    int q_is_rotated,
    float scale_log2) {
    if constexpr (!HAS_CARRIER && !DUAL_RES_Q) {
        if (m_tile == 4) {
            r4kv_tree_verify_attn_kernel<K_BITS, V_BITS, 4, false, false><<<grid, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
                k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
                dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
                prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (m_tile == 2) {
            r4kv_tree_verify_attn_kernel<K_BITS, V_BITS, 2, false, false><<<grid, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
                k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
                dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
                prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    r4kv_tree_verify_attn_kernel<K_BITS, V_BITS, 1, HAS_CARRIER, DUAL_RES_Q><<<grid, R4_ATTN_THREADS, 0, stream>>>(
        q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
        k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
        n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
        dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
        prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_BITS, int V_BITS>
static void dispatch_r4_tree_flags(
    bool has_carrier,
    bool dual_res_q,
    int m_tile,
    dim3 grid,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* prefix_ptr,
    const int32_t* mask_ptr,
    const void* k_tree_ptr,
    const void* v_tree_ptr,
    const float* bk_ptr,
    const float* inv_ptr,
    const void* tpos_ptr,
    float* out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int n_m_tiles,
    int max_seq_len,
    int dim,
    int head_dim,
    int carrier_head_dim,
    int rope_half,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int prefix_is_i64,
    int tpos_is_i64,
    int tree_kv_dtype,
    int q_is_rotated,
    float scale_log2) {
    if (!has_carrier && !dual_res_q) {
        dispatch_r4_tree_mtile<K_BITS, V_BITS, false, false>(
            m_tile, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
            k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
            dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
            prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
    } else if (!has_carrier && dual_res_q) {
        dispatch_r4_tree_mtile<K_BITS, V_BITS, false, true>(
            m_tile, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
            k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
            dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
            prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
    } else if (has_carrier && !dual_res_q) {
        dispatch_r4_tree_mtile<K_BITS, V_BITS, true, false>(
            m_tile, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
            k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
            dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
            prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
    } else {
        dispatch_r4_tree_mtile<K_BITS, V_BITS, true, true>(
            m_tile, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, prefix_ptr, mask_ptr,
            k_tree_ptr, v_tree_ptr, bk_ptr, inv_ptr, tpos_ptr, out_ptr,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, n_m_tiles, max_seq_len,
            dim, head_dim, carrier_head_dim, rope_half, k_bpt, v_bpt, n_groups,
            prefix_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated, scale_log2);
    }
}

torch::Tensor mate_cuda_r4kv_tree_verify_attn(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor prefix_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> ancestor_mask_opt,
    c10::optional<torch::Tensor> k_tree_opt,
    c10::optional<torch::Tensor> v_tree_opt,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    c10::optional<torch::Tensor> tree_pos_opt,
    bool dual_res_q) {
    TORCH_CHECK(q_in.is_cuda() && k_packed.is_cuda() && v_packed.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(q_in.scalar_type() == torch::kFloat32, "q_in must be float32");
    TORCH_CHECK(q_in.dim() == 4, "q_in must have shape [B, H_q, M, D]");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t m_tok = q_in.size(2);
    const int64_t dim = q_in.size(3);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    TORCH_CHECK(m_tok >= 1 && m_tok <= 16, "tree verify supports M in [1, 16]");
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto kp_c = k_packed.contiguous();
    auto ks_c = k_scales.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_c = v_scales.contiguous();
    auto pref_c = prefix_len_tensor.contiguous();
    auto out = torch::empty_like(q_c);

    torch::Tensor mask_c, kt_c, vt_c, bk_c, inv_c, tpos_c;
    const int32_t* mask_ptr = nullptr;
    const void* kt_ptr = nullptr;
    const void* vt_ptr = nullptr;
    const float* bk_ptr = nullptr;
    const float* inv_ptr = nullptr;
    const void* tpos_ptr = nullptr;
    int tpos_is_i64 = 0;
    int tree_kv_dtype = 0;
    int head_dim = static_cast<int>(dim);
    int carrier_head_dim = static_cast<int>(dim);
    int rope_half = 0;
    bool has_carrier = false;

    if (ancestor_mask_opt.has_value() && ancestor_mask_opt.value().defined() && ancestor_mask_opt.value().numel() > 0) {
        mask_c = ancestor_mask_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(mask_c.is_cuda() && mask_c.numel() >= m_tok, "ancestor_mask must have >= M elements on CUDA");
        mask_ptr = mask_c.data_ptr<int32_t>();
    }
    if (k_tree_opt.has_value() && k_tree_opt.value().defined() && k_tree_opt.value().numel() > 0) {
        TORCH_CHECK(v_tree_opt.has_value() && v_tree_opt.value().defined(), "v_tree must be provided with k_tree");
        kt_c = k_tree_opt.value().contiguous();
        vt_c = v_tree_opt.value().contiguous();
        TORCH_CHECK(kt_c.is_cuda() && vt_c.is_cuda(), "k_tree/v_tree must be CUDA");
        TORCH_CHECK(kt_c.scalar_type() == vt_c.scalar_type(), "k_tree/v_tree dtypes must match");
        head_dim = static_cast<int>(kt_c.size(3));
        tree_kv_dtype = r4_dtype_to_code(kt_c.scalar_type());
        kt_ptr = kt_c.data_ptr();
        vt_ptr = vt_c.data_ptr();
    }
    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0 &&
        rope_inv_freq_opt.has_value() && rope_inv_freq_opt.value().defined() && rope_inv_freq_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        inv_c = rope_inv_freq_opt.value().to(torch::kFloat32).contiguous();
        TORCH_CHECK(bk_c.is_cuda() && inv_c.is_cuda(), "carrier_bk and rope_inv_freq must be CUDA");
        carrier_head_dim = static_cast<int>(bk_c.size(1));
        rope_half = static_cast<int>(inv_c.numel());
        bk_ptr = bk_c.data_ptr<float>();
        inv_ptr = inv_c.data_ptr<float>();
        has_carrier = true;
    }
    if (tree_pos_opt.has_value() && tree_pos_opt.value().defined() && tree_pos_opt.value().numel() > 0) {
        tpos_c = tree_pos_opt.value().contiguous();
        TORCH_CHECK(tpos_c.is_cuda() && tpos_c.numel() >= m_tok, "tree_pos must have >= M elements on CUDA");
        tpos_is_i64 = (tpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        tpos_ptr = tpos_c.data_ptr();
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    const int m_tile = (has_carrier || dual_res_q)
        ? 1
        : ((m_tok >= 4) ? 4 : ((m_tok >= 2) ? 2 : 1));
    const int n_m_tiles = static_cast<int>((m_tok + m_tile - 1) / m_tile);

    const dim3 grid(
        static_cast<unsigned int>(n_q_heads * n_m_tiles),
        1u,
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(attn_scale) * R4_LOG2E;
    const int pref_is_i64 = (pref_c.scalar_type() == torch::kInt64) ? 1 : 0;

    if (k_bits == 4 && v_bits == 4) {
        dispatch_r4_tree_flags<4, 4>(
            has_carrier, dual_res_q, m_tile, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bk_ptr, inv_ptr, tpos_ptr,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_tok), n_m_tiles, static_cast<int>(max_seq_len),
            static_cast<int>(dim), head_dim, carrier_head_dim, rope_half,
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            pref_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated ? 1 : 0, scale_log2);
    } else if (k_bits == 4 && v_bits == 2) {
        dispatch_r4_tree_flags<4, 2>(
            has_carrier, dual_res_q, m_tile, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bk_ptr, inv_ptr, tpos_ptr,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_tok), n_m_tiles, static_cast<int>(max_seq_len),
            static_cast<int>(dim), head_dim, carrier_head_dim, rope_half,
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            pref_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated ? 1 : 0, scale_log2);
    } else {
        dispatch_r4_tree_flags<2, 2>(
            has_carrier, dual_res_q, m_tile, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bk_ptr, inv_ptr, tpos_ptr,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_tok), n_m_tiles, static_cast<int>(max_seq_len),
            static_cast<int>(dim), head_dim, carrier_head_dim, rope_half,
            static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            pref_is_i64, tpos_is_i64, tree_kv_dtype, q_is_rotated ? 1 : 0, scale_log2);
    }
    return out;
}

void mate_cuda_r4kv_paged_write(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor slot_mapping,
    int64_t k_bits,
    int64_t v_bits,
    int64_t page_size,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> cos_cache_opt,
    c10::optional<torch::Tensor> sin_cache_opt,
    c10::optional<torch::Tensor> pos_t_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    bool k_is_pre_rope) {
    TORCH_CHECK(k_in.is_cuda() && v_in.is_cuda() && slot_mapping.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");
    TORCH_CHECK(page_size > 0, "page_size must be positive");

    auto k_c = k_in.contiguous();
    auto v_c = v_in.contiguous();
    if (k_c.dim() == 4) {
        // Accept [B, M, H_kv, D] -> [B*M, H_kv, D]
        k_c = k_c.reshape({k_c.size(0) * k_c.size(1), k_c.size(2), k_c.size(3)});
        v_c = v_c.reshape({v_c.size(0) * v_c.size(1), v_c.size(2), v_c.size(3)});
    }
    TORCH_CHECK(k_c.dim() == 3 && v_c.dim() == 3, "k_in/v_in must be [N_tok, H_kv, D] or [B, M, H_kv, D]");
    const int64_t n_toks = k_c.size(0);
    const int64_t n_kv_heads = k_c.size(1);
    const int64_t head_dim = k_c.size(2);
    const int64_t num_blocks = k_pool_packed.size(0);
    const int64_t k_bpt = k_pool_packed.size(3);
    const int64_t v_bpt = v_pool_packed.size(3);
    const int64_t n_groups = k_pool_scales.size(3);
    const int64_t padded_dim = n_groups * 32;
    if (n_toks == 0) return;

    c10::cuda::CUDAGuard device_guard(k_in.device());
    auto slot_c = slot_mapping.contiguous();
    TORCH_CHECK(slot_c.numel() >= n_toks, "slot_mapping too small");

    torch::Tensor bk_c, cos_c, sin_c, pos_c, inv_c;
    const float* bk_ptr = nullptr;
    const void* cos_ptr = nullptr;
    const void* sin_ptr = nullptr;
    const void* pos_ptr = nullptr;
    const float* inv_ptr = nullptr;
    int cos_dt = 0, rope_dim = 0, inv_half = 0, pos_is_i64 = 0;

    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        bk_ptr = bk_c.data_ptr<float>();
    }
    if (cos_cache_opt.has_value() && cos_cache_opt.value().defined() && cos_cache_opt.value().numel() > 0 &&
        sin_cache_opt.has_value() && sin_cache_opt.value().defined() && sin_cache_opt.value().numel() > 0) {
        cos_c = cos_cache_opt.value().contiguous();
        sin_c = sin_cache_opt.value().contiguous();
        cos_ptr = cos_c.data_ptr();
        sin_ptr = sin_c.data_ptr();
        cos_dt = r4_dtype_to_code(cos_c.scalar_type());
        rope_dim = static_cast<int>(cos_c.size(cos_c.dim() - 1));
    }
    if (pos_t_opt.has_value() && pos_t_opt.value().defined() && pos_t_opt.value().numel() > 0) {
        pos_c = pos_t_opt.value().contiguous();
        pos_ptr = pos_c.data_ptr();
        pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    }
    if (rope_inv_freq_opt.has_value() && rope_inv_freq_opt.value().defined() && rope_inv_freq_opt.value().numel() > 0) {
        inv_c = rope_inv_freq_opt.value().to(torch::kFloat32).contiguous();
        inv_ptr = inv_c.data_ptr<float>();
        inv_half = static_cast<int>(inv_c.numel());
    }

    const dim3 grid(
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(n_toks),
        1u);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    r4kv_paged_write_kernel<<<grid, 32, 0, stream>>>(
        k_c.data_ptr(), v_c.data_ptr(),
        k_pool_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(k_pool_scales.data_ptr<at::Half>()),
        v_pool_packed.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(v_pool_scales.data_ptr<at::Half>()),
        slot_c.data_ptr(),
        bk_ptr, cos_ptr, sin_ptr, pos_ptr, inv_ptr,
        static_cast<int>(n_kv_heads), static_cast<int>(head_dim),
        rope_dim, inv_half, static_cast<int>(padded_dim),
        static_cast<int>(page_size), static_cast<int>(num_blocks),
        static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
        static_cast<int>(k_bits), static_cast<int>(v_bits),
        r4_dtype_to_code(k_c.scalar_type()), cos_dt,
        (slot_c.scalar_type() == torch::kInt64) ? 1 : 0,
        pos_is_i64,
        k_is_pre_rope ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_BITS, int V_BITS, bool HAS_CARRIER, bool DUAL_RES_Q>
static void dispatch_r4_paged_gtile(
    int g_tile,
    dim3 grid1,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const int32_t* bt_ptr,
    const void* seq_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_final_ptr,
    const float* bk_ptr,
    const float* inv_ptr,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    if constexpr (!HAS_CARRIER && !DUAL_RES_Q) {
        if (g_tile == 4) {
            r4kv_paged_decode_attn_kernel<K_BITS, V_BITS, 4, false, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                bk_ptr, inv_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
                dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
                partial_is_fp16, single_launch_merge);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (g_tile == 2) {
            r4kv_paged_decode_attn_kernel<K_BITS, V_BITS, 2, false, false><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
                bk_ptr, inv_ptr, carrier_head_dim, rope_half,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
                dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
                partial_is_fp16, single_launch_merge);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    r4kv_paged_decode_attn_kernel<K_BITS, V_BITS, 1, HAS_CARRIER, DUAL_RES_Q><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
        q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
        partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr,
        bk_ptr, inv_ptr, carrier_head_dim, rope_half,
        n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
        dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
        partial_is_fp16, single_launch_merge);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_BITS, int V_BITS>
static void dispatch_r4_paged_flags(
    bool has_carrier,
    bool dual_res_q,
    int g_tile,
    dim3 grid1,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const int32_t* bt_ptr,
    const void* seq_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_final_ptr,
    const float* bk_ptr,
    const float* inv_ptr,
    int carrier_head_dim,
    int rope_half,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int seq_is_i64,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    if (!has_carrier && !dual_res_q) {
        dispatch_r4_paged_gtile<K_BITS, V_BITS, false, false>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
            dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else if (!has_carrier && dual_res_q) {
        dispatch_r4_paged_gtile<K_BITS, V_BITS, false, true>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
            dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else if (has_carrier && !dual_res_q) {
        dispatch_r4_paged_gtile<K_BITS, V_BITS, true, false>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
            dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else {
        dispatch_r4_paged_gtile<K_BITS, V_BITS, true, true>(
            g_tile, grid1, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, bt_ptr, seq_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_final_ptr, bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_blocks, page_size, num_blocks,
            dim, k_bpt, v_bpt, n_groups, seq_is_i64, num_splits, q_is_rotated, scale_log2,
            partial_is_fp16, single_launch_merge);
    }
}

torch::Tensor mate_cuda_r4kv_paged_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_pool_packed,
    torch::Tensor k_pool_scales,
    torch::Tensor v_pool_packed,
    torch::Tensor v_pool_scales,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    int64_t page_size,
    bool q_is_rotated,
    c10::optional<torch::Tensor> carrier_bk_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    bool dual_res_q,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t seq_len_hint,
    int64_t max_splits) {
    TORCH_CHECK(q_in.is_cuda() && k_pool_packed.is_cuda() && block_table.is_cuda() && seq_lens.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(q_in.scalar_type() == torch::kFloat32, "q_in must be float32");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");
    TORCH_CHECK(page_size > 0, "page_size must be positive");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t dim = (q_in.dim() == 4) ? q_in.size(3) : q_in.size(2);
    const int64_t num_blocks = k_pool_packed.size(0);
    const int64_t n_kv_heads = k_pool_packed.size(1);
    const int64_t k_bpt = k_pool_packed.size(3);
    const int64_t v_bpt = v_pool_packed.size(3);
    const int64_t n_groups = k_pool_scales.size(3);
    const int64_t max_blocks = block_table.size(1);
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto kp_c = k_pool_packed.contiguous();
    auto ks_c = k_pool_scales.contiguous();
    auto vp_c = v_pool_packed.contiguous();
    auto vs_c = v_pool_scales.contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto seq_c = seq_lens.contiguous();
    auto out = torch::empty_like(q_c);

    torch::Tensor bk_c, inv_c;
    const float* bk_ptr = nullptr;
    const float* inv_ptr = nullptr;
    int carrier_head_dim = static_cast<int>(dim);
    int rope_half = 0;
    bool has_carrier = false;
    if (carrier_bk_opt.has_value() && carrier_bk_opt.value().defined() && carrier_bk_opt.value().numel() > 0 &&
        rope_inv_freq_opt.has_value() && rope_inv_freq_opt.value().defined() && rope_inv_freq_opt.value().numel() > 0) {
        bk_c = carrier_bk_opt.value().to(torch::kFloat32).contiguous();
        inv_c = rope_inv_freq_opt.value().to(torch::kFloat32).contiguous();
        carrier_head_dim = static_cast<int>(bk_c.size(1));
        rope_half = static_cast<int>(inv_c.numel());
        bk_ptr = bk_c.data_ptr<float>();
        inv_ptr = inv_c.data_ptr<float>();
        has_carrier = true;
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    int g_tile = (has_carrier || dual_res_q)
        ? 1
        : ((gqa_ratio >= 4) ? 4 : ((gqa_ratio >= 2) ? 2 : 1));
    int n_g_tiles = (gqa_ratio + g_tile - 1) / g_tile;

    int num_splits = 1;
    const int cap_splits = (max_splits < 1)
        ? 1
        : ((max_splits > R4_MAX_SPLITS_CAP) ? R4_MAX_SPLITS_CAP : static_cast<int>(max_splits));
    const int64_t max_logical = max_blocks * page_size;
    int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_logical;
    if (eff_len > max_logical) eff_len = max_logical;
    const auto* dev_props = at::cuda::getCurrentDeviceProperties();
    const int sm_count = dev_props->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const bool is_blackwell = (dev_props->major >= 12);
    const int64_t paged_split_min_len = is_blackwell ? 128 : 512;
    if (cap_splits > 1 && eff_len >= paged_split_min_len) {
        const int64_t base_blocks = b_sz * n_kv_heads * n_g_tiles;
        const int64_t target_ctas = (eff_len >= 8192) ? (eff_sm * 4) : (eff_sm * 2);
        num_splits = static_cast<int>(target_ctas / base_blocks);
        const int max_useful = static_cast<int>((eff_len + 63) / 64);
        if (num_splits > max_useful) num_splits = max_useful;
        if (num_splits > cap_splits) num_splits = cap_splits;
        if (num_splits < 1) num_splits = 1;
    }
    if (num_splits == 1 && b_sz == 1) {
        g_tile = 1;
        n_g_tiles = gqa_ratio;
    }

    torch::Tensor p_out_buf, p_m_buf, p_l_buf;
    void* partial_out_ptr = nullptr;
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    int partial_is_fp16 = 1;
    if (num_splits > 1) {
        const int64_t need_out = b_sz * n_q_heads * num_splits * dim;
        const int64_t need_ml = b_sz * n_q_heads * num_splits;
        if (partial_out_opt.has_value() && partial_out_opt.value().defined() &&
            partial_m_opt.has_value() && partial_m_opt.value().defined() &&
            partial_l_opt.has_value() && partial_l_opt.value().defined() &&
            partial_out_opt.value().numel() >= need_out &&
            partial_m_opt.value().numel() >= need_ml &&
            partial_l_opt.value().numel() >= need_ml) {
            p_out_buf = partial_out_opt.value().contiguous();
            p_m_buf = partial_m_opt.value().contiguous();
            p_l_buf = partial_l_opt.value().contiguous();
            partial_is_fp16 = (p_out_buf.scalar_type() == torch::kFloat16) ? 1 : 0;
        } else {
            p_out_buf = torch::empty({b_sz, n_q_heads, num_splits, dim}, q_c.options().dtype(torch::kFloat16));
            p_m_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            p_l_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            partial_is_fp16 = 1;
        }
        partial_out_ptr = p_out_buf.data_ptr();
        pm_ptr = p_m_buf.data_ptr<float>();
        pl_ptr = p_l_buf.data_ptr<float>();
    }

    const int64_t total_tiles = b_sz * n_kv_heads * n_g_tiles;
    const int single_launch_merge = (num_splits > 1 && total_tiles <= R4_SPLIT_DONE_SLOTS) ? 1 : 0;
    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads * n_g_tiles),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(attn_scale) * R4_LOG2E;
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    if (k_bits == 4 && v_bits == 4) {
        dispatch_r4_paged_flags<4, 4>(
            has_carrier, dual_res_q, g_tile, grid1, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            bt_c.data_ptr<int32_t>(), seq_c.data_ptr(),
            partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_blocks), static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else if (k_bits == 4 && v_bits == 2) {
        dispatch_r4_paged_flags<4, 2>(
            has_carrier, dual_res_q, g_tile, grid1, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            bt_c.data_ptr<int32_t>(), seq_c.data_ptr(),
            partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_blocks), static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else {
        dispatch_r4_paged_flags<2, 2>(
            has_carrier, dual_res_q, g_tile, grid1, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            bt_c.data_ptr<int32_t>(), seq_c.data_ptr(),
            partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
            bk_ptr, inv_ptr, carrier_head_dim, rope_half,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_blocks), static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
            seq_is_i64, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    }

    if (num_splits > 1 && !single_launch_merge) {
        const dim3 grid2(static_cast<unsigned int>(n_q_heads), static_cast<unsigned int>(b_sz));
        r4kv_merge_fwht_kernel<<<grid2, R4_ATTN_THREADS, 0, stream>>>(
            partial_out_ptr, pm_ptr, pl_ptr, nullptr, out.data_ptr<float>(),
            nullptr, nullptr, nullptr,
            nullptr, 0, 0, 0,
            static_cast<int>(n_q_heads), num_splits, 0, 0, 0,
            static_cast<int>(dim), 0, 0, partial_is_fp16);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

template <int K_BITS, int V_BITS, bool IS_PAGED>
static void dispatch_r4_multiq_mtile(
    int m_tok,
    int m_tile_size,
    int n_m_tiles,
    dim3 grid,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* pref_ptr,
    const uint32_t* mask_ptr,
    const void* kt_ptr,
    const void* vt_ptr,
    const int32_t* bt_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_ptr,
    const int8_t* o_signs_ptr,
    int8_t* out_i8_ptr,
    float* out_sc_ptr,
    const void* gate_ptr,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int64_t gate_m_stride,
    int o_sub64,
    int skip_o_fwht,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int pref_is_i64,
    int pref_per_batch,
    int mask_per_batch,
    int tree_kv_dtype,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    if (m_tile_size <= 1) {
        r4kv_multiq_tree_verify_kernel<K_BITS, V_BITS, 1, IS_PAGED><<<grid, R4_ATTN_THREADS, 0, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, m_tile_size, n_m_tiles,
            max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    } else if (m_tile_size <= 2) {
        r4kv_multiq_tree_verify_kernel<K_BITS, V_BITS, 2, IS_PAGED><<<grid, R4_ATTN_THREADS, 0, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, m_tile_size, n_m_tiles,
            max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    } else if (m_tile_size <= 4) {
        r4kv_multiq_tree_verify_kernel<K_BITS, V_BITS, 4, IS_PAGED><<<grid, R4_ATTN_THREADS, 0, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, m_tile_size, n_m_tiles,
            max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    } else if (m_tile_size <= 8) {
        r4kv_multiq_tree_verify_kernel<K_BITS, V_BITS, 8, IS_PAGED><<<grid, R4_ATTN_THREADS, 0, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, m_tile_size, n_m_tiles,
            max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    } else {
        r4kv_multiq16_tree_verify_kernel<K_BITS, V_BITS, IS_PAGED><<<grid, R4_ATTN_THREADS, 0, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, m_tok, m_tile_size, n_m_tiles,
            max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_BITS, int V_BITS>
static void dispatch_r4_multiq_layout(
    bool is_paged,
    int m_tok,
    int m_tile_size,
    int n_m_tiles,
    dim3 grid,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* pref_ptr,
    const uint32_t* mask_ptr,
    const void* kt_ptr,
    const void* vt_ptr,
    const int32_t* bt_ptr,
    void* partial_out_ptr,
    float* pm_ptr,
    float* pl_ptr,
    float* out_ptr,
    const int8_t* o_signs_ptr,
    int8_t* out_i8_ptr,
    float* out_sc_ptr,
    const void* gate_ptr,
    int gate_dtype,
    int64_t gate_b_stride,
    int64_t gate_h_stride,
    int64_t gate_m_stride,
    int o_sub64,
    int skip_o_fwht,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int pref_is_i64,
    int pref_per_batch,
    int mask_per_batch,
    int tree_kv_dtype,
    int num_splits,
    int q_is_rotated,
    float scale_log2,
    int partial_is_fp16,
    int single_launch_merge) {
    if (is_paged) {
        dispatch_r4_multiq_mtile<K_BITS, V_BITS, true>(
            m_tok, m_tile_size, n_m_tiles, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr,
            pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr, partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    } else {
        dispatch_r4_multiq_mtile<K_BITS, V_BITS, false>(
            m_tok, m_tile_size, n_m_tiles, grid, stream, q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr,
            pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr, partial_out_ptr, pm_ptr, pl_ptr, out_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht,
            n_q_heads, n_kv_heads, gqa_ratio, max_seq_len, max_blocks, page_size, num_blocks,
            dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated, scale_log2, partial_is_fp16, single_launch_merge);
    }
}

torch::Tensor mate_cuda_r4kv_multiq_tree_verify(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor prefix_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> tree_mask_opt,
    c10::optional<torch::Tensor> k_tree_opt,
    c10::optional<torch::Tensor> v_tree_opt,
    c10::optional<torch::Tensor> block_table_opt,
    int64_t page_size,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t prefix_len_hint,
    int64_t max_splits,
    c10::optional<torch::Tensor> o_signs_opt,
    c10::optional<torch::Tensor> out_i8_opt,
    c10::optional<torch::Tensor> out_sc_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    bool skip_o_fwht) {
    TORCH_CHECK(q_in.is_cuda() && k_packed.is_cuda() && v_packed.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(q_in.dim() == 4, "q_in must have shape [B, H_q, M_q, D]");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t m_tok = q_in.size(2);
    const int64_t dim = q_in.size(3);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    TORCH_CHECK(m_tok >= 1 && m_tok <= 16, "multiq tree verify supports M_q in [1, 16]");
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.to(torch::kFloat32).contiguous();
    auto kp_c = k_packed.contiguous();
    auto ks_c = k_scales.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_c = v_scales.contiguous();
    auto pref_c = prefix_len_tensor.contiguous();

    torch::Tensor gate_4d;
    const void* gate_ptr = nullptr;
    int gate_dtype = 0;
    int64_t gate_b_stride = 0;
    int64_t gate_h_stride = 0;
    int64_t gate_m_stride = 0;
    if (attn_gate_opt.has_value() && attn_gate_opt.value().defined() && attn_gate_opt.value().numel() > 0) {
        const torch::Tensor& g_in = attn_gate_opt.value();
        TORCH_CHECK(g_in.is_cuda(), "attn_gate must be CUDA");
        TORCH_CHECK(g_in.device() == q_in.device(), "attn_gate must be on the same device as q_in");
        gate_dtype = r4_dtype_to_code(g_in.scalar_type());
        if (g_in.dim() == 4) {
            if (g_in.size(0) == b_sz && g_in.size(1) == m_tok && g_in.size(2) == n_q_heads && g_in.size(3) == 2 * dim) {
                gate_4d = g_in.narrow(3, dim, dim).transpose(1, 2);
            } else if (g_in.size(0) == b_sz && g_in.size(1) == n_q_heads && g_in.size(2) == m_tok && g_in.size(3) == dim) {
                gate_4d = g_in;
            } else if (g_in.size(0) == b_sz && g_in.size(1) == m_tok && g_in.size(2) == n_q_heads && g_in.size(3) == dim) {
                gate_4d = g_in.transpose(1, 2);
            } else {
                TORCH_CHECK(false, "attn_gate 4D shape must be [B, H_q, M, D], [B, M, H_q, D], or [B, M, H_q, 2*D]");
            }
        } else if (g_in.dim() == 3 && m_tok == 1 && g_in.size(0) == b_sz && g_in.size(1) == n_q_heads && g_in.size(2) == dim) {
            gate_4d = g_in.unsqueeze(2);
        } else {
            TORCH_CHECK(false, "attn_gate must be 4D [B, H_q, M, D] / [B, M, H_q, 2*D] or 3D (when M==1)");
        }
        if (gate_4d.stride(3) != 1) {
            gate_4d = gate_4d.contiguous();
        }
        gate_ptr = gate_4d.data_ptr();
        gate_b_stride = gate_4d.stride(0);
        gate_h_stride = gate_4d.stride(1);
        gate_m_stride = gate_4d.stride(2);
    }

    const int skip_o_fwht_flag = (skip_o_fwht && gate_ptr == nullptr) ? 1 : 0;

    torch::Tensor o_signs_c;
    const int8_t* o_signs_ptr = nullptr;
    int8_t* out_i8_ptr = nullptr;
    float* out_sc_ptr = nullptr;
    int o_sub64 = 0;
    if (o_signs_opt.has_value() && o_signs_opt.value().defined() && o_signs_opt.value().numel() > 0) {
        o_signs_c = o_signs_opt.value().contiguous();
        TORCH_CHECK(o_signs_c.is_cuda(), "o_signs must be CUDA");
        TORCH_CHECK(o_signs_c.scalar_type() == torch::kInt8, "o_signs must be int8");
        TORCH_CHECK(o_signs_c.numel() >= n_q_heads * dim, "o_signs too small");
        o_signs_ptr = o_signs_c.data_ptr<int8_t>();
    }
    if ((o_signs_ptr != nullptr || skip_o_fwht_flag != 0) &&
        out_i8_opt.has_value() && out_i8_opt.value().defined() && out_i8_opt.value().numel() > 0) {
        TORCH_CHECK(out_sc_opt.has_value() && out_sc_opt.value().defined(),
                    "out_sc must be provided with out_i8");
        TORCH_CHECK(out_i8_opt.value().is_cuda() && out_sc_opt.value().is_cuda(),
                    "out_i8 and out_sc must be CUDA");
        TORCH_CHECK(out_i8_opt.value().is_contiguous() && out_sc_opt.value().is_contiguous(),
                    "out_i8 and out_sc must be contiguous");
        TORCH_CHECK(out_i8_opt.value().numel() >= b_sz * m_tok * n_q_heads * dim,
                    "out_i8 too small");
        out_i8_ptr = out_i8_opt.value().data_ptr<int8_t>();
        out_sc_ptr = out_sc_opt.value().data_ptr<float>();
        if (dim >= 128 && out_sc_opt.value().numel() == b_sz * m_tok * n_q_heads * (dim / 64)) {
            o_sub64 = 1;
        }
    }

    torch::Tensor out;
    float* out_f32_ptr = nullptr;
    if (out_i8_ptr != nullptr) {
        out = out_i8_opt.value();
    } else if (o_signs_ptr != nullptr || skip_o_fwht_flag != 0) {
        out = torch::empty({b_sz, m_tok, n_q_heads, dim}, q_c.options().dtype(torch::kFloat32));
        out_f32_ptr = out.data_ptr<float>();
    } else {
        out = torch::empty_like(q_c);
        out_f32_ptr = out.data_ptr<float>();
    }

    bool is_paged = false;
    int64_t max_seq_len = k_packed.size(2);
    int64_t max_blocks = 0;
    int64_t num_blocks = 0;
    torch::Tensor bt_c;
    const int32_t* bt_ptr = nullptr;
    if (block_table_opt.has_value() && block_table_opt.value().defined() && block_table_opt.value().numel() > 0) {
        is_paged = true;
        TORCH_CHECK(page_size > 0, "page_size must be positive for paged layout");
        bt_c = block_table_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(bt_c.is_cuda() && bt_c.dim() == 2 && bt_c.size(0) == b_sz,
                    "block_table must be CUDA [B, max_blocks]");
        bt_ptr = bt_c.data_ptr<int32_t>();
        max_blocks = bt_c.size(1);
        num_blocks = k_packed.size(0);
        max_seq_len = max_blocks * page_size;
    }

    torch::Tensor mask_c, kt_c, vt_c;
    const uint32_t* mask_ptr = nullptr;
    int mask_per_batch = 0;
    if (tree_mask_opt.has_value() && tree_mask_opt.value().defined() && tree_mask_opt.value().numel() > 0) {
        mask_c = tree_mask_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(mask_c.is_cuda(), "tree_mask must be CUDA");
        if (mask_c.dim() == 2 && mask_c.size(0) == b_sz && mask_c.size(1) >= m_tok) {
            mask_per_batch = 1;
        } else {
            TORCH_CHECK(mask_c.numel() >= m_tok, "tree_mask must have >= M_q elements");
        }
        mask_ptr = reinterpret_cast<const uint32_t*>(mask_c.data_ptr<int32_t>());
    }

    const void* kt_ptr = nullptr;
    const void* vt_ptr = nullptr;
    int head_dim = static_cast<int>(dim);
    int tree_kv_dtype = 0;
    if (k_tree_opt.has_value() && k_tree_opt.value().defined() && k_tree_opt.value().numel() > 0) {
        TORCH_CHECK(v_tree_opt.has_value() && v_tree_opt.value().defined(),
                    "v_tree must be provided with k_tree");
        kt_c = k_tree_opt.value().contiguous();
        vt_c = v_tree_opt.value().contiguous();
        TORCH_CHECK(kt_c.is_cuda() && vt_c.is_cuda(), "k_tree/v_tree must be CUDA");
        TORCH_CHECK(kt_c.scalar_type() == vt_c.scalar_type(), "k_tree/v_tree dtypes must match");
        head_dim = static_cast<int>(kt_c.size(3));
        tree_kv_dtype = r4_dtype_to_code(kt_c.scalar_type());
        kt_ptr = kt_c.data_ptr();
        vt_ptr = vt_c.data_ptr();
    }

    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const int64_t base_blocks = b_sz * n_q_heads;

    int num_splits = 1;
    const int cap_splits = (max_splits < 1)
        ? 1
        : ((max_splits > R4_MAX_SPLITS_CAP) ? R4_MAX_SPLITS_CAP : static_cast<int>(max_splits));
    int64_t eff_len = (prefix_len_hint > 0) ? prefix_len_hint : max_seq_len;
    if (eff_len > max_seq_len) eff_len = max_seq_len;
    if (cap_splits > 1 && eff_len >= 512) {
        const int64_t target_ctas = (eff_len >= 8192) ? (eff_sm * 4) : (eff_sm * 2);
        num_splits = static_cast<int>(target_ctas / base_blocks);
        const int tok_per_split = (m_tok >= 4) ? 256 : 128;
        const int max_useful = static_cast<int>((eff_len + tok_per_split - 1) / tok_per_split);
        if (num_splits > max_useful) num_splits = max_useful;
        if (num_splits > cap_splits) num_splits = cap_splits;
        if (num_splits < 1) num_splits = 1;
    }

    // Tile across the M_q query dimension on short/medium prompts when SMs are under-utilized
    // and the KV prefix is L2-resident (1 SM wave, zero partial/merge overhead).
    int m_tile_size = static_cast<int>(m_tok);
    int n_m_tiles = 1;
    if (num_splits == 1 && m_tok > 1 && base_blocks < eff_sm) {
        const int max_m_tiles = static_cast<int>(eff_sm / base_blocks);
        const int candidates[4] = {1, 2, 4, 8};
        for (int ci = 0; ci < 4; ++ci) {
            const int ts = candidates[ci];
            if (ts >= static_cast<int>(m_tok)) {
                m_tile_size = static_cast<int>(m_tok);
                n_m_tiles = 1;
                break;
            }
            const int nt = (static_cast<int>(m_tok) + ts - 1) / ts;
            if (nt <= max_m_tiles) {
                m_tile_size = ts;
                n_m_tiles = nt;
                break;
            }
        }
    }

    torch::Tensor p_out_buf, p_m_buf, p_l_buf;
    void* partial_out_ptr = nullptr;
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    int partial_is_fp16 = 1;
    if (num_splits > 1) {
        const int64_t need_out = b_sz * n_q_heads * m_tok * num_splits * dim;
        const int64_t need_ml = b_sz * n_q_heads * m_tok * num_splits;
        if (partial_out_opt.has_value() && partial_out_opt.value().defined() &&
            partial_m_opt.has_value() && partial_m_opt.value().defined() &&
            partial_l_opt.has_value() && partial_l_opt.value().defined() &&
            partial_out_opt.value().numel() >= need_out &&
            partial_m_opt.value().numel() >= need_ml &&
            partial_l_opt.value().numel() >= need_ml) {
            p_out_buf = partial_out_opt.value().contiguous();
            p_m_buf = partial_m_opt.value().contiguous();
            p_l_buf = partial_l_opt.value().contiguous();
            partial_is_fp16 = (p_out_buf.scalar_type() == torch::kFloat16) ? 1 : 0;
        } else {
            p_out_buf = torch::empty({b_sz, n_q_heads, m_tok, num_splits, dim}, q_c.options().dtype(torch::kFloat16));
            p_m_buf = torch::empty({b_sz, n_q_heads, m_tok, num_splits}, q_c.options());
            p_l_buf = torch::empty({b_sz, n_q_heads, m_tok, num_splits}, q_c.options());
            partial_is_fp16 = 1;
        }
        partial_out_ptr = p_out_buf.data_ptr();
        pm_ptr = p_m_buf.data_ptr<float>();
        pl_ptr = p_l_buf.data_ptr<float>();
    }

    const int64_t total_tiles = b_sz * n_q_heads * n_m_tiles;
    const int single_launch_merge = (num_splits > 1 && total_tiles <= R4_SPLIT_DONE_SLOTS) ? 1 : 0;
    const dim3 grid(
        static_cast<unsigned int>(n_q_heads * n_m_tiles),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(attn_scale) * R4_LOG2E;
    const int pref_is_i64 = (pref_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int pref_per_batch = (pref_c.numel() >= b_sz && b_sz > 1) ? 1 : 0;
    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);

    if (k_bits == 4 && v_bits == 4) {
        dispatch_r4_multiq_layout<4, 4>(
            is_paged, static_cast<int>(m_tok), m_tile_size, n_m_tiles, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht_flag,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(max_seq_len), static_cast<int>(max_blocks),
            static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), head_dim, static_cast<int>(k_bpt), static_cast<int>(v_bpt),
            static_cast<int>(n_groups), pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else if (k_bits == 4 && v_bits == 2) {
        dispatch_r4_multiq_layout<4, 2>(
            is_paged, static_cast<int>(m_tok), m_tile_size, n_m_tiles, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht_flag,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(max_seq_len), static_cast<int>(max_blocks),
            static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), head_dim, static_cast<int>(k_bpt), static_cast<int>(v_bpt),
            static_cast<int>(n_groups), pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    } else {
        dispatch_r4_multiq_layout<2, 2>(
            is_paged, static_cast<int>(m_tok), m_tile_size, n_m_tiles, grid, stream,
            q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
            vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
            pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            partial_out_ptr, pm_ptr, pl_ptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride, gate_m_stride, o_sub64, skip_o_fwht_flag,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(max_seq_len), static_cast<int>(max_blocks),
            static_cast<int>(page_size), static_cast<int>(num_blocks),
            static_cast<int>(dim), head_dim, static_cast<int>(k_bpt), static_cast<int>(v_bpt),
            static_cast<int>(n_groups), pref_is_i64, pref_per_batch, mask_per_batch,
            tree_kv_dtype, num_splits, q_is_rotated ? 1 : 0, scale_log2,
            partial_is_fp16, single_launch_merge);
    }

    if (num_splits > 1 && !single_launch_merge) {
        const dim3 grid2(static_cast<unsigned int>(n_q_heads * m_tok), static_cast<unsigned int>(b_sz));
        r4kv_merge_fwht_kernel<<<grid2, R4_ATTN_THREADS, 0, stream>>>(
            partial_out_ptr, pm_ptr, pl_ptr, nullptr, out_f32_ptr,
            o_signs_ptr, out_i8_ptr, out_sc_ptr,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            static_cast<int>(n_q_heads), num_splits, 0, 0, 0,
            static_cast<int>(dim), o_sub64, skip_o_fwht_flag, partial_is_fp16,
            static_cast<int>(m_tok), gate_m_stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

torch::Tensor mate_cuda_r4kv_inkling_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_cache,
    c10::optional<torch::Tensor> k_scales_opt,
    torch::Tensor v_cache,
    c10::optional<torch::Tensor> v_scales_opt,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> q_rel_opt,
    c10::optional<torch::Tensor> rel_table_opt,
    int64_t rel_extent,
    double rel_l2_clip,
    double qk_l2_clip,
    double rel_scale,
    double v_norm_eps,
    c10::optional<torch::Tensor> sink_logit_opt,
    c10::optional<torch::Tensor> attn_gate_opt,
    int64_t log_scale_n_floor,
    double log_scale_alpha,
    int64_t sliding_window,
    c10::optional<torch::Tensor> q_pos_opt,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t seq_len_hint,
    int64_t max_splits) {
    TORCH_CHECK(q_in.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && seq_len_tensor.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(q_in.dim() == 3 || (q_in.dim() == 4 && q_in.size(2) == 1),
                "q_in must have shape [B, H_q, 1, D] or [B, H_q, D]");
    const bool is_dense = (k_bits == 0 && v_bits == 0);
    TORCH_CHECK(is_dense || ((k_bits == 4 || k_bits == 2) && (v_bits == 4 || v_bits == 2)),
                "k_bits/v_bits must both be 0 (FP32/FP16/BF16) or in {2, 4} (R4KV)");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t dim = (q_in.dim() == 4) ? q_in.size(3) : q_in.size(2);
    const int64_t n_kv_heads = k_cache.size(1);
    const int64_t max_seq_len = k_cache.size(2);
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.to(torch::kFloat32).contiguous();
    auto kc_c = k_cache.contiguous();
    auto vc_c = v_cache.contiguous();
    auto seq_c = seq_len_tensor.contiguous();
    auto out = torch::empty_like(q_c);

    torch::Tensor qrel_c, rel_c, sink_c, gate_3d, qpos_c;
    const void* qrel_ptr = nullptr;
    const void* rel_ptr = nullptr;
    const void* sink_ptr = nullptr;
    const void* gate_ptr = nullptr;
    const void* qpos_ptr = nullptr;
    int d_rel = 0;
    int eff_rel_extent = static_cast<int>(rel_extent);
    int rel_h_mode = 0;
    int q_rel_dtype = 0, rel_dtype = 0, sink_dtype = 0, gate_dtype = 0;
    int64_t gate_b_stride = 0, gate_h_stride = 0;
    int qpos_is_i64 = 0, qpos_per_batch = 0;

    if (q_rel_opt.has_value() && q_rel_opt.value().defined() && q_rel_opt.value().numel() > 0 &&
        rel_table_opt.has_value() && rel_table_opt.value().defined() && rel_table_opt.value().numel() > 0) {
        qrel_c = q_rel_opt.value().contiguous();
        rel_c = rel_table_opt.value().contiguous();
        TORCH_CHECK(qrel_c.is_cuda() && rel_c.is_cuda(), "q_rel and rel_table must be CUDA");
        d_rel = static_cast<int>(qrel_c.size(qrel_c.dim() - 1));
        TORCH_CHECK(d_rel >= 1 && d_rel <= 32, "d_rel must be in [1, 32]");
        TORCH_CHECK(rel_c.size(rel_c.dim() - 1) == d_rel, "rel_table last dim must match d_rel");
        const int64_t tbl_ext = rel_c.size(rel_c.dim() - 2);
        if (eff_rel_extent <= 0 || eff_rel_extent > tbl_ext) {
            eff_rel_extent = static_cast<int>(tbl_ext);
        }
        if (rel_c.dim() == 2) {
            rel_h_mode = 0;
        } else if (rel_c.dim() == 3) {
            if (rel_c.size(0) == 1) {
                rel_h_mode = 0;
            } else if (rel_c.size(0) == n_q_heads) {
                rel_h_mode = 2;
            } else if (rel_c.size(0) == n_kv_heads) {
                rel_h_mode = 1;
            } else {
                TORCH_CHECK(false, "rel_table dim0 must be 1, n_kv_heads, or n_q_heads");
            }
        } else {
            TORCH_CHECK(false, "rel_table must be 2D [E, d_rel] or 3D [H, E, d_rel]");
        }
        q_rel_dtype = r4_dtype_to_code(qrel_c.scalar_type());
        rel_dtype = r4_dtype_to_code(rel_c.scalar_type());
        qrel_ptr = qrel_c.data_ptr();
        rel_ptr = rel_c.data_ptr();
    }

    if (sink_logit_opt.has_value() && sink_logit_opt.value().defined() && sink_logit_opt.value().numel() > 0) {
        sink_c = sink_logit_opt.value().contiguous();
        TORCH_CHECK(sink_c.is_cuda() && sink_c.numel() >= n_q_heads,
                    "sink_logit must have >= n_q_heads elements on CUDA");
        sink_dtype = r4_dtype_to_code(sink_c.scalar_type());
        sink_ptr = sink_c.data_ptr();
    }

    if (attn_gate_opt.has_value() && attn_gate_opt.value().defined() && attn_gate_opt.value().numel() > 0) {
        const torch::Tensor& g_in = attn_gate_opt.value();
        TORCH_CHECK(g_in.is_cuda(), "attn_gate must be CUDA");
        if (g_in.dim() == 4 && g_in.size(2) == 1) {
            gate_3d = g_in.squeeze(2).contiguous();
        } else if (g_in.dim() == 4 && g_in.size(1) == 1) {
            gate_3d = g_in.squeeze(1).contiguous();
        } else if (g_in.dim() == 3) {
            gate_3d = g_in.contiguous();
        } else if (g_in.dim() == 2 && g_in.size(1) == n_q_heads * dim) {
            gate_3d = g_in.reshape({b_sz, n_q_heads, dim}).contiguous();
        } else {
            TORCH_CHECK(false, "unsupported attn_gate shape");
        }
        gate_dtype = r4_dtype_to_code(gate_3d.scalar_type());
        gate_b_stride = n_q_heads * dim;
        gate_h_stride = dim;
        gate_ptr = gate_3d.data_ptr();
    }

    if (q_pos_opt.has_value() && q_pos_opt.value().defined() && q_pos_opt.value().numel() > 0) {
        qpos_c = q_pos_opt.value().contiguous();
        TORCH_CHECK(qpos_c.is_cuda(), "q_pos must be CUDA");
        qpos_is_i64 = (qpos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        qpos_per_batch = (qpos_c.numel() >= b_sz && b_sz > 1) ? 1 : 0;
        qpos_ptr = qpos_c.data_ptr();
    }

    int num_splits = 1;
    const int cap_splits = (max_splits < 1)
        ? 1
        : ((max_splits > R4_MAX_SPLITS_CAP) ? R4_MAX_SPLITS_CAP : static_cast<int>(max_splits));
    int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_seq_len;
    if (eff_len > max_seq_len) eff_len = max_seq_len;
    if (sliding_window > 0 && eff_len > sliding_window) eff_len = sliding_window;
    if (cap_splits > 1 && eff_len >= 512) {
        const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int eff_sm = (sm_count > 0) ? sm_count : 58;
        const int64_t base_blocks = b_sz * n_q_heads;
        const int64_t target_ctas = (eff_len >= 8192) ? (eff_sm * 4) : (eff_sm * 2);
        num_splits = static_cast<int>(target_ctas / base_blocks);
        const int max_useful = static_cast<int>((eff_len + 127) / 128);
        if (num_splits > max_useful) num_splits = max_useful;
        if (num_splits > cap_splits) num_splits = cap_splits;
        if (num_splits < 1) num_splits = 1;
    }

    torch::Tensor p_out_buf, p_m_buf, p_l_buf;
    void* partial_out_ptr = nullptr;
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    int partial_is_fp16 = is_dense ? 0 : 1;
    if (num_splits > 1) {
        const int64_t need_out = b_sz * n_q_heads * num_splits * dim;
        const int64_t need_ml = b_sz * n_q_heads * num_splits;
        if (partial_out_opt.has_value() && partial_out_opt.value().defined() &&
            partial_m_opt.has_value() && partial_m_opt.value().defined() &&
            partial_l_opt.has_value() && partial_l_opt.value().defined() &&
            partial_out_opt.value().numel() >= need_out &&
            partial_m_opt.value().numel() >= need_ml &&
            partial_l_opt.value().numel() >= need_ml &&
            (!is_dense || partial_out_opt.value().scalar_type() == torch::kFloat32)) {
            p_out_buf = partial_out_opt.value().contiguous();
            p_m_buf = partial_m_opt.value().contiguous();
            p_l_buf = partial_l_opt.value().contiguous();
            partial_is_fp16 = (p_out_buf.scalar_type() == torch::kFloat16) ? 1 : 0;
        } else {
            p_out_buf = torch::empty(
                {b_sz, n_q_heads, num_splits, dim},
                is_dense ? q_c.options() : q_c.options().dtype(torch::kFloat16));
            p_m_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            p_l_buf = torch::empty({b_sz, n_q_heads, num_splits}, q_c.options());
            partial_is_fp16 = is_dense ? 0 : 1;
        }
        partial_out_ptr = p_out_buf.data_ptr();
        pm_ptr = p_m_buf.data_ptr<float>();
        pl_ptr = p_l_buf.data_ptr<float>();
    }

    const dim3 grid1(
        static_cast<unsigned int>(n_q_heads),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(b_sz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int seq_per_batch = (seq_c.numel() >= b_sz && b_sz > 1) ? 1 : 0;
    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);

    if (is_dense) {
        TORCH_CHECK(kc_c.scalar_type() == vc_c.scalar_type(), "k_cache and v_cache dtypes must match");
        const int kv_dtype = r4_dtype_to_code(kc_c.scalar_type());
        inkling_decode_attn_dense_kernel<<<grid1, R4_ATTN_THREADS, 0, stream>>>(
            q_c.data_ptr<float>(), kc_c.data_ptr(), vc_c.data_ptr(), seq_c.data_ptr(),
            qrel_ptr, rel_ptr, sink_ptr, gate_ptr, qpos_ptr,
            reinterpret_cast<float*>(partial_out_ptr), pm_ptr, pl_ptr, out.data_ptr<float>(),
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            d_rel, eff_rel_extent, rel_h_mode,
            kv_dtype, q_rel_dtype, rel_dtype, sink_dtype, gate_dtype,
            gate_b_stride, gate_h_stride,
            seq_is_i64, seq_per_batch, qpos_is_i64, qpos_per_batch,
            num_splits, static_cast<int>(sliding_window),
            static_cast<int>(log_scale_n_floor), static_cast<float>(log_scale_alpha),
            static_cast<float>(attn_scale), static_cast<float>(rel_scale),
            static_cast<float>(qk_l2_clip), static_cast<float>(rel_l2_clip),
            static_cast<float>(v_norm_eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(k_scales_opt.has_value() && k_scales_opt.value().defined() &&
                    v_scales_opt.has_value() && v_scales_opt.value().defined(),
                    "k_scales and v_scales required for R4KV Inkling decode attention");
        auto ks_c = k_scales_opt.value().contiguous();
        auto vs_c = v_scales_opt.value().contiguous();
        const int64_t k_bpt = kc_c.size(3);
        const int64_t v_bpt = vc_c.size(3);
        const int64_t n_groups = ks_c.size(3);
        if (k_bits == 4 && v_bits == 4) {
            r4kv_inkling_decode_attn_kernel<4, 4><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_c.data_ptr<float>(), kc_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
                vc_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
                seq_c.data_ptr(), qrel_ptr, rel_ptr, sink_ptr, gate_ptr, qpos_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
                d_rel, eff_rel_extent, rel_h_mode,
                q_rel_dtype, rel_dtype, sink_dtype, gate_dtype,
                gate_b_stride, gate_h_stride,
                seq_is_i64, seq_per_batch, qpos_is_i64, qpos_per_batch,
                num_splits, q_is_rotated ? 1 : 0, partial_is_fp16,
                static_cast<int>(sliding_window), static_cast<int>(log_scale_n_floor),
                static_cast<float>(log_scale_alpha), static_cast<float>(attn_scale),
                static_cast<float>(rel_scale), static_cast<float>(qk_l2_clip),
                static_cast<float>(rel_l2_clip), static_cast<float>(v_norm_eps));
        } else if (k_bits == 4 && v_bits == 2) {
            r4kv_inkling_decode_attn_kernel<4, 2><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_c.data_ptr<float>(), kc_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
                vc_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
                seq_c.data_ptr(), qrel_ptr, rel_ptr, sink_ptr, gate_ptr, qpos_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
                d_rel, eff_rel_extent, rel_h_mode,
                q_rel_dtype, rel_dtype, sink_dtype, gate_dtype,
                gate_b_stride, gate_h_stride,
                seq_is_i64, seq_per_batch, qpos_is_i64, qpos_per_batch,
                num_splits, q_is_rotated ? 1 : 0, partial_is_fp16,
                static_cast<int>(sliding_window), static_cast<int>(log_scale_n_floor),
                static_cast<float>(log_scale_alpha), static_cast<float>(attn_scale),
                static_cast<float>(rel_scale), static_cast<float>(qk_l2_clip),
                static_cast<float>(rel_l2_clip), static_cast<float>(v_norm_eps));
        } else {
            r4kv_inkling_decode_attn_kernel<2, 2><<<grid1, R4_ATTN_THREADS, 0, stream>>>(
                q_c.data_ptr<float>(), kc_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
                vc_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
                seq_c.data_ptr(), qrel_ptr, rel_ptr, sink_ptr, gate_ptr, qpos_ptr,
                partial_out_ptr, pm_ptr, pl_ptr, out.data_ptr<float>(),
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
                d_rel, eff_rel_extent, rel_h_mode,
                q_rel_dtype, rel_dtype, sink_dtype, gate_dtype,
                gate_b_stride, gate_h_stride,
                seq_is_i64, seq_per_batch, qpos_is_i64, qpos_per_batch,
                num_splits, q_is_rotated ? 1 : 0, partial_is_fp16,
                static_cast<int>(sliding_window), static_cast<int>(log_scale_n_floor),
                static_cast<float>(log_scale_alpha), static_cast<float>(attn_scale),
                static_cast<float>(rel_scale), static_cast<float>(qk_l2_clip),
                static_cast<float>(rel_l2_clip), static_cast<float>(v_norm_eps));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (num_splits > 1) {
        const dim3 grid2(static_cast<unsigned int>(n_q_heads), static_cast<unsigned int>(b_sz));
        inkling_merge_splits_kernel<<<grid2, R4_ATTN_THREADS, 0, stream>>>(
            partial_out_ptr, pm_ptr, pl_ptr,
            sink_ptr, sink_dtype,
            gate_ptr, gate_dtype, gate_b_stride, gate_h_stride,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads), num_splits, static_cast<int>(dim),
            partial_is_fp16, is_dense ? 0 : 1);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

torch::Tensor mate_cuda_inkling_dyn_conv4(
    torch::Tensor x_in,
    torch::Tensor ring_buf,
    torch::Tensor taps,
    torch::Tensor ring_pos,
    c10::optional<torch::Tensor> residual_opt,
    c10::optional<torch::Tensor> bias_opt,
    bool update_ring,
    bool advance_ring_pos,
    c10::optional<torch::Tensor> hist_opt) {
    TORCH_CHECK(x_in.is_cuda() && ring_buf.is_cuda() && taps.is_cuda() && ring_pos.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(x_in.dim() == 3 || x_in.dim() == 4, "x_in must be [B, H, M, D] or [B, H, D]");
    TORCH_CHECK(ring_buf.dim() == 4 && ring_buf.size(2) == 4, "ring_buf must be [B, H, 4, D]");
    TORCH_CHECK(ring_buf.is_contiguous(), "ring_buf must be contiguous");
    TORCH_CHECK(ring_pos.is_contiguous(), "ring_pos must be contiguous");

    const bool squeeze_m = (x_in.dim() == 3);
    auto x_4d = squeeze_m ? x_in.unsqueeze(2).contiguous() : x_in.contiguous();
    const int64_t b_sz = x_4d.size(0);
    const int64_t n_heads = x_4d.size(1);
    const int64_t m_tok = x_4d.size(2);
    const int64_t dim = x_4d.size(3);
    TORCH_CHECK(ring_buf.size(0) == b_sz && ring_buf.size(1) == n_heads && ring_buf.size(3) == dim,
                "ring_buf shape mismatch");

    c10::cuda::CUDAGuard device_guard(x_in.device());
    auto taps_c = taps.contiguous();
    TORCH_CHECK(taps_c.size(taps_c.dim() - 1) == 4, "taps last dim must be 4");

    int tap_mode = 0;
    if (taps_c.dim() == 2 && taps_c.size(0) == n_heads) {
        tap_mode = 1;
    } else if (taps_c.dim() == 3 && taps_c.size(0) == n_heads && taps_c.size(1) == dim) {
        tap_mode = 2;
    } else if (taps_c.dim() == 3 && taps_c.size(0) == b_sz && taps_c.size(1) == n_heads && m_tok == 1) {
        tap_mode = 0;
    } else if (taps_c.dim() == 4 && taps_c.size(0) == b_sz && taps_c.size(1) == n_heads && taps_c.size(2) == m_tok) {
        tap_mode = 0;
    } else if (taps_c.dim() == 4 && taps_c.size(0) == b_sz && taps_c.size(1) == n_heads && taps_c.size(2) == dim && m_tok == 1) {
        tap_mode = 3;
    } else if (taps_c.dim() == 5 && taps_c.size(0) == b_sz && taps_c.size(1) == n_heads &&
               taps_c.size(2) == m_tok && taps_c.size(3) == dim) {
        tap_mode = 3;
    } else {
        TORCH_CHECK(false, "unsupported taps shape for inkling_dyn_conv4");
    }

    torch::Tensor res_c, bias_c;
    const void* res_ptr = nullptr;
    const void* bias_ptr = nullptr;
    int res_dtype = 0, bias_dtype = 0, bias_per_dim = 0;
    if (residual_opt.has_value() && residual_opt.value().defined() && residual_opt.value().numel() > 0) {
        res_c = squeeze_m ? residual_opt.value().unsqueeze(2).contiguous() : residual_opt.value().contiguous();
        TORCH_CHECK(res_c.is_cuda() && res_c.sizes() == x_4d.sizes(), "residual shape mismatch");
        res_dtype = r4_dtype_to_code(res_c.scalar_type());
        res_ptr = res_c.data_ptr();
    }
    if (bias_opt.has_value() && bias_opt.value().defined() && bias_opt.value().numel() > 0) {
        bias_c = bias_opt.value().contiguous();
        TORCH_CHECK(bias_c.is_cuda(), "bias must be CUDA");
        if (bias_c.dim() == 2 && bias_c.size(0) == n_heads && bias_c.size(1) == dim) {
            bias_per_dim = 1;
        } else if (bias_c.dim() == 1 && bias_c.size(0) == n_heads) {
            bias_per_dim = 0;
        } else {
            TORCH_CHECK(false, "bias must be [H, D] or [H]");
        }
        bias_dtype = r4_dtype_to_code(bias_c.scalar_type());
        bias_ptr = bias_c.data_ptr();
    }

    void* hist_ptr = nullptr;
    int hist_cap = 0;
    int hist_dtype = 0;
    if (hist_opt.has_value() && hist_opt.value().defined() && hist_opt.value().numel() > 0) {
        const auto& hist_t = hist_opt.value();
        TORCH_CHECK(hist_t.is_cuda(), "hist must be CUDA");
        TORCH_CHECK(hist_t.is_contiguous(), "hist must be contiguous");
        TORCH_CHECK(
            hist_t.dim() == 4 && hist_t.size(0) == b_sz &&
            hist_t.size(1) == n_heads && hist_t.size(3) == dim,
            "hist must be contiguous [B, H, cap, D]");
        hist_cap = static_cast<int>(hist_t.size(2));
        hist_dtype = r4_dtype_to_code(hist_t.scalar_type());
        hist_ptr = hist_t.data_ptr();
    }

    auto y_4d = torch::empty_like(x_4d);
    const int64_t total = b_sz * n_heads * dim;
    const int blocks = static_cast<int>((total + 255) / 256);
    const int pos_is_i64 = (ring_pos.scalar_type() == torch::kInt64) ? 1 : 0;
    const int pos_per_batch = (ring_pos.numel() >= b_sz && b_sz > 1) ? 1 : 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (total > 0 && m_tok > 0) {
        inkling_dyn_conv4_kernel<<<blocks, 256, 0, stream>>>(
            x_4d.data_ptr(), ring_buf.data_ptr(), taps_c.data_ptr(), ring_pos.data_ptr(),
            res_ptr, bias_ptr, y_4d.data_ptr(),
            static_cast<int>(b_sz), static_cast<int>(n_heads),
            static_cast<int>(m_tok), static_cast<int>(dim),
            tap_mode, bias_per_dim,
            r4_dtype_to_code(x_4d.scalar_type()),
            r4_dtype_to_code(ring_buf.scalar_type()),
            r4_dtype_to_code(taps_c.scalar_type()),
            res_dtype, bias_dtype,
            pos_is_i64, pos_per_batch, update_ring ? 1 : 0,
            hist_ptr, hist_cap, hist_dtype);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (update_ring && advance_ring_pos) {
            const int n_pos = static_cast<int>(ring_pos.numel());
            const int p_blk = (n_pos + 63) / 64;
            inkling_ring_pos_advance_kernel<<<p_blk, 64, 0, stream>>>(
                ring_pos.data_ptr(), n_pos, static_cast<int>(m_tok), pos_is_i64);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return squeeze_m ? y_4d.squeeze(2) : y_4d;
}

template <int K_BITS, int V_BITS, int IS_PAGED>
static void dispatch_r4_tensorspec_verify(
    dim3 grid,
    size_t smem_bytes,
    cudaStream_t stream,
    const float* q_ptr,
    const uint8_t* kp_ptr,
    const __half* ks_ptr,
    const uint8_t* vp_ptr,
    const __half* vs_ptr,
    const void* pref_ptr,
    const uint32_t* mask_ptr,
    const void* kt_ptr,
    const void* vt_ptr,
    const int32_t* bt_ptr,
    float* out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_tok,
    int max_seq_len,
    int max_blocks,
    int page_size,
    int num_blocks,
    int dim,
    int head_dim,
    int k_bpt,
    int v_bpt,
    int n_groups,
    int pref_is_i64,
    int pref_per_batch,
    int mask_per_batch,
    int tree_kv_dtype,
    int q_is_rotated,
    float scale_log2) {
    auto launch_kernel = [&](auto kernel_fn) {
        if (smem_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                kernel_fn,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
        }
        kernel_fn<<<grid, 32, smem_bytes, stream>>>(
            q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, pref_ptr, mask_ptr, kt_ptr, vt_ptr, bt_ptr,
            out_ptr, n_q_heads, n_kv_heads, gqa_ratio, m_tok, max_seq_len, max_blocks, page_size,
            num_blocks, dim, head_dim, k_bpt, v_bpt, n_groups, pref_is_i64, pref_per_batch,
            mask_per_batch, tree_kv_dtype, q_is_rotated, scale_log2);
    };
    if (gqa_ratio <= 4 && m_tok <= 4) {
        launch_kernel(r4kv_tensorspec_verify_kernel<K_BITS, V_BITS, 4, 4, IS_PAGED>);
    } else if (gqa_ratio <= 8 && m_tok <= 8) {
        launch_kernel(r4kv_tensorspec_verify_kernel<K_BITS, V_BITS, 8, 8, IS_PAGED>);
    } else {
        launch_kernel(r4kv_tensorspec_verify_kernel<K_BITS, V_BITS, 8, 16, IS_PAGED>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_r4kv_tensorspec_verify(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_scales,
    torch::Tensor v_packed,
    torch::Tensor v_scales,
    torch::Tensor prefix_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    double attn_scale,
    bool q_is_rotated,
    c10::optional<torch::Tensor> tree_mask_opt,
    c10::optional<torch::Tensor> k_tree_opt,
    c10::optional<torch::Tensor> v_tree_opt,
    c10::optional<torch::Tensor> block_table_opt,
    int64_t page_size) {
    TORCH_CHECK(q_in.is_cuda() && k_packed.is_cuda() && v_packed.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(q_in.dim() == 4, "q_in must have shape [B, H_q, M_q, D]");
    TORCH_CHECK(k_bits == 4 || k_bits == 2, "k_bits must be 4 or 2");
    TORCH_CHECK(v_bits == 4 || v_bits == 2, "v_bits must be 4 or 2");

    const int64_t b_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t m_tok = q_in.size(2);
    const int64_t dim = q_in.size(3);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t k_bpt = k_packed.size(3);
    const int64_t v_bpt = v_packed.size(3);
    const int64_t n_groups = k_scales.size(3);
    TORCH_CHECK(m_tok >= 1 && m_tok <= 16, "tensorspec verify supports M_q in [1, 16]");
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256 || dim == 512, "D must be 64, 128, 256, or 512");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.to(torch::kFloat32).contiguous();
    auto kp_c = k_packed.contiguous();
    auto ks_c = k_scales.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_c = v_scales.contiguous();
    auto pref_c = prefix_len_tensor.contiguous();
    auto out = torch::empty_like(q_c);

    bool is_paged = false;
    int64_t max_seq_len = k_packed.size(2);
    int64_t max_blocks = 0;
    int64_t num_blocks = 0;
    torch::Tensor bt_c;
    const int32_t* bt_ptr = nullptr;
    if (block_table_opt.has_value() && block_table_opt.value().defined() && block_table_opt.value().numel() > 0) {
        is_paged = true;
        TORCH_CHECK(page_size > 0, "page_size must be positive for paged layout");
        bt_c = block_table_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(bt_c.is_cuda() && bt_c.dim() == 2 && bt_c.size(0) == b_sz,
                    "block_table must be CUDA [B, max_blocks]");
        bt_ptr = bt_c.data_ptr<int32_t>();
        max_blocks = bt_c.size(1);
        num_blocks = k_packed.size(0);
        max_seq_len = max_blocks * page_size;
    }

    torch::Tensor mask_c, kt_c, vt_c;
    const uint32_t* mask_ptr = nullptr;
    int mask_per_batch = 0;
    if (tree_mask_opt.has_value() && tree_mask_opt.value().defined() && tree_mask_opt.value().numel() > 0) {
        mask_c = tree_mask_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(mask_c.is_cuda(), "tree_mask must be CUDA");
        if (mask_c.dim() == 2 && mask_c.size(0) == b_sz && mask_c.size(1) >= m_tok) {
            mask_per_batch = 1;
        } else {
            TORCH_CHECK(mask_c.numel() >= m_tok, "tree_mask must have >= M_q elements");
        }
        mask_ptr = reinterpret_cast<const uint32_t*>(mask_c.data_ptr<int32_t>());
    }

    const void* kt_ptr = nullptr;
    const void* vt_ptr = nullptr;
    int head_dim = static_cast<int>(dim);
    int tree_kv_dtype = 0;
    if (k_tree_opt.has_value() && k_tree_opt.value().defined() && k_tree_opt.value().numel() > 0) {
        TORCH_CHECK(v_tree_opt.has_value() && v_tree_opt.value().defined(),
                    "v_tree must be provided with k_tree");
        kt_c = k_tree_opt.value().contiguous();
        vt_c = v_tree_opt.value().contiguous();
        TORCH_CHECK(kt_c.is_cuda() && vt_c.is_cuda(), "k_tree/v_tree must be CUDA");
        TORCH_CHECK(kt_c.scalar_type() == vt_c.scalar_type(), "k_tree/v_tree dtypes must match");
        head_dim = static_cast<int>(kt_c.size(3));
        tree_kv_dtype = r4_dtype_to_code(kt_c.scalar_type());
        kt_ptr = kt_c.data_ptr();
        vt_ptr = vt_c.data_ptr();
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    const int num_row_tiles = static_cast<int>((gqa_ratio * m_tok + 15) / 16);
    const dim3 grid(
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(num_row_tiles),
        static_cast<unsigned int>(b_sz));
    // Shared memory: sh_q_h [16, D] (half) + sh_kv_h [16, 16] (half) + sh_p_h [16, 16] (half)
    //              + sh_scores [16, 16] (float) + sh_o [16, D] (float) + sh_tmp [D] (float)
    const size_t smem_bytes =
        static_cast<size_t>(16 * dim + 16 * 16 + 16 * 16) * sizeof(__half) +
        static_cast<size_t>(16 * 16 + 16 * dim + dim) * sizeof(float);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(attn_scale) * R4_LOG2E;
    const int pref_is_i64 = (pref_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int pref_per_batch = (pref_c.numel() >= b_sz && b_sz > 1) ? 1 : 0;

    auto launch_bits = [&](auto kb_tag, auto vb_tag) {
        constexpr int KB = decltype(kb_tag)::value;
        constexpr int VB = decltype(vb_tag)::value;
        if (is_paged) {
            dispatch_r4_tensorspec_verify<KB, VB, 1>(
                grid, smem_bytes, stream,
                q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
                vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
                pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bt_ptr, out.data_ptr<float>(),
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(m_tok), static_cast<int>(max_seq_len), static_cast<int>(max_blocks),
                static_cast<int>(page_size), static_cast<int>(num_blocks), static_cast<int>(dim),
                head_dim, static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
                pref_is_i64, pref_per_batch, mask_per_batch, tree_kv_dtype,
                q_is_rotated ? 1 : 0, scale_log2);
        } else {
            dispatch_r4_tensorspec_verify<KB, VB, 0>(
                grid, smem_bytes, stream,
                q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>()),
                vp_c.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>()),
                pref_c.data_ptr(), mask_ptr, kt_ptr, vt_ptr, bt_ptr, out.data_ptr<float>(),
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(m_tok), static_cast<int>(max_seq_len), static_cast<int>(max_blocks),
                static_cast<int>(page_size), static_cast<int>(num_blocks), static_cast<int>(dim),
                head_dim, static_cast<int>(k_bpt), static_cast<int>(v_bpt), static_cast<int>(n_groups),
                pref_is_i64, pref_per_batch, mask_per_batch, tree_kv_dtype,
                q_is_rotated ? 1 : 0, scale_log2);
        }
    };

    if (k_bits == 4 && v_bits == 4) {
        launch_bits(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    } else if (k_bits == 4 && v_bits == 2) {
        launch_bits(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (k_bits == 2 && v_bits == 4) {
        launch_bits(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    } else {
        launch_bits(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }
    return out;
}

void register_r4kv_ops(pybind11::module_& m) {
    m.def("mate_cuda_qk_norm_rope_r4_pack", &mate_cuda_qk_norm_rope_r4_pack_ext,
          "Fused QK-RMSNorm + Carrier-R4KV pre-RoPE b_K strip + RoPE + FWHT + R4KV pack",
          py::arg("q_in"), py::arg("k_in"), py::arg("v_in"),
          py::arg("q_norm_w"), py::arg("k_norm_w"),
          py::arg("cos_cache"), py::arg("sin_cache"), py::arg("pos_t"),
          py::arg("k_packed"), py::arg("k_scales"), py::arg("v_packed"), py::arg("v_scales"),
          py::arg("k_bits"), py::arg("v_bits"),
          py::arg("norm_eps") = 1e-6, py::arg("weight_offset") = 0.0,
          py::arg("rotate_q") = true, py::arg("v_norm_eps") = 0.0,
          py::arg("carrier_bk") = py::none(),
          py::arg("q_dh_signs") = py::none(),
          py::arg("k_dh_signs") = py::none(),
          py::arg("v_dh_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0,
          py::arg("rope_pos_vec") = py::none(),
          py::arg("q_head_stride") = 0);

    m.def("mate_cuda_qk_norm_rope_r4_pack_ext", &mate_cuda_qk_norm_rope_r4_pack_ext,
          "Fused QK-RMSNorm + Carrier-R4KV pre-RoPE b_K strip + RoPE + FWHT + R4KV pack",
          py::arg("q_in"), py::arg("k_in"), py::arg("v_in"),
          py::arg("q_norm_w"), py::arg("k_norm_w"),
          py::arg("cos_cache"), py::arg("sin_cache"), py::arg("pos_t"),
          py::arg("k_packed"), py::arg("k_scales"), py::arg("v_packed"), py::arg("v_scales"),
          py::arg("k_bits"), py::arg("v_bits"),
          py::arg("norm_eps") = 1e-6, py::arg("weight_offset") = 0.0,
          py::arg("rotate_q") = true, py::arg("v_norm_eps") = 0.0,
          py::arg("carrier_bk") = py::none(),
          py::arg("q_dh_signs") = py::none(),
          py::arg("k_dh_signs") = py::none(),
          py::arg("v_dh_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0,
          py::arg("rope_pos_vec") = py::none(),
          py::arg("q_head_stride") = 0);

    m.def("mate_cuda_qk_norm_rope_r4_pack_dh", &mate_cuda_qk_norm_rope_r4_pack_dh,
          "Fused DoubleHadamard inverse-FWHT + QK-RMSNorm + RoPE + FWHT + R4KV pack",
          py::arg("q_in"), py::arg("k_in"), py::arg("v_in"),
          py::arg("q_norm_w"), py::arg("k_norm_w"),
          py::arg("cos_cache"), py::arg("sin_cache"), py::arg("pos_t"),
          py::arg("k_packed"), py::arg("k_scales"), py::arg("v_packed"), py::arg("v_scales"),
          py::arg("k_bits"), py::arg("v_bits"),
          py::arg("norm_eps") = 1e-6, py::arg("weight_offset") = 0.0,
          py::arg("rotate_q") = true, py::arg("v_norm_eps") = 0.0,
          py::arg("carrier_bk") = py::none(),
          py::arg("q_dh_signs") = py::none(),
          py::arg("k_dh_signs") = py::none(),
          py::arg("v_dh_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0,
          py::arg("rope_pos_vec") = py::none(),
          py::arg("q_head_stride") = 0);

    m.def("mate_cuda_r4_pack_range", &mate_cuda_r4_pack_range_ext,
          "Batch prefill FWHT + Carrier-R4KV K/V range packer",
          py::arg("k_in"), py::arg("v_in"),
          py::arg("k_packed"), py::arg("k_scales"), py::arg("v_packed"), py::arg("v_scales"),
          py::arg("start_pos"), py::arg("k_bits"), py::arg("v_bits"),
          py::arg("carrier_bk") = py::none(),
          py::arg("cos_cache") = py::none(),
          py::arg("sin_cache") = py::none(),
          py::arg("rope_inv_freq") = py::none(),
          py::arg("k_is_pre_rope") = false);

    m.def("mate_cuda_r4_pack_range_ext", &mate_cuda_r4_pack_range_ext,
          "Batch prefill FWHT + Carrier-R4KV K/V range packer",
          py::arg("k_in"), py::arg("v_in"),
          py::arg("k_packed"), py::arg("k_scales"), py::arg("v_packed"), py::arg("v_scales"),
          py::arg("start_pos"), py::arg("k_bits"), py::arg("v_bits"),
          py::arg("carrier_bk") = py::none(),
          py::arg("cos_cache") = py::none(),
          py::arg("sin_cache") = py::none(),
          py::arg("rope_inv_freq") = py::none(),
          py::arg("k_is_pre_rope") = false);

    m.def("mate_cuda_r4kv_decode_attn", &mate_cuda_r4kv_decode_attn_ext,
          "Carrier-R4KV + BitDecoding Dual-Residual Q split-KV decode attention",
          py::arg("q_in"), py::arg("k_packed"), py::arg("k_scales"),
          py::arg("v_packed"), py::arg("v_scales"), py::arg("seq_len_tensor"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("partial_out") = py::none(), py::arg("partial_m") = py::none(), py::arg("partial_l") = py::none(),
          py::arg("seq_len_hint") = -1, py::arg("max_splits") = 32,
          py::arg("o_signs") = py::none(), py::arg("out_i8") = py::none(), py::arg("out_sc") = py::none(),
          py::arg("attn_gate") = py::none(), py::arg("skip_o_fwht") = false,
          py::arg("carrier_bk") = py::none(), py::arg("rope_inv_freq") = py::none(),
          py::arg("dual_res_q") = false);

    m.def("mate_cuda_r4kv_decode_attn_ext", &mate_cuda_r4kv_decode_attn_ext,
          "Carrier-R4KV + BitDecoding Dual-Residual Q split-KV decode attention",
          py::arg("q_in"), py::arg("k_packed"), py::arg("k_scales"),
          py::arg("v_packed"), py::arg("v_scales"), py::arg("seq_len_tensor"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("partial_out") = py::none(), py::arg("partial_m") = py::none(), py::arg("partial_l") = py::none(),
          py::arg("seq_len_hint") = -1, py::arg("max_splits") = 32,
          py::arg("o_signs") = py::none(), py::arg("out_i8") = py::none(), py::arg("out_sc") = py::none(),
          py::arg("attn_gate") = py::none(), py::arg("skip_o_fwht") = false,
          py::arg("carrier_bk") = py::none(), py::arg("rope_inv_freq") = py::none(),
          py::arg("dual_res_q") = false);

    m.def("mate_cuda_r4kv_tree_verify_attn", &mate_cuda_r4kv_tree_verify_attn,
          "Flide ForkAttention multi-token tree verify attention over R4KV prefix + ancestors (M <= 16)",
          py::arg("q_in"), py::arg("k_packed"), py::arg("k_scales"),
          py::arg("v_packed"), py::arg("v_scales"), py::arg("prefix_len_tensor"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("ancestor_mask") = py::none(),
          py::arg("k_tree") = py::none(), py::arg("v_tree") = py::none(),
          py::arg("carrier_bk") = py::none(), py::arg("rope_inv_freq") = py::none(),
          py::arg("tree_pos") = py::none(),
          py::arg("dual_res_q") = false);

    m.def("mate_cuda_r4kv_paged_write", &mate_cuda_r4kv_paged_write,
          "PagedR4KV slot-mapped block pool write with optional Carrier-R4KV stripping",
          py::arg("k_in"), py::arg("v_in"),
          py::arg("k_pool_packed"), py::arg("k_pool_scales"),
          py::arg("v_pool_packed"), py::arg("v_pool_scales"),
          py::arg("slot_mapping"), py::arg("k_bits"), py::arg("v_bits"),
          py::arg("page_size") = 16,
          py::arg("carrier_bk") = py::none(),
          py::arg("cos_cache") = py::none(), py::arg("sin_cache") = py::none(),
          py::arg("pos_t") = py::none(), py::arg("rope_inv_freq") = py::none(),
          py::arg("k_is_pre_rope") = false);

    m.def("mate_cuda_r4kv_paged_decode_attn", &mate_cuda_r4kv_paged_decode_attn,
          "PagedR4KV batched block-table decode attention with optional CarrierKV and Dual-Residual Q",
          py::arg("q_in"),
          py::arg("k_pool_packed"), py::arg("k_pool_scales"),
          py::arg("v_pool_packed"), py::arg("v_pool_scales"),
          py::arg("block_table"), py::arg("seq_lens"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("page_size") = 16,
          py::arg("q_is_rotated") = true,
          py::arg("carrier_bk") = py::none(), py::arg("rope_inv_freq") = py::none(),
          py::arg("dual_res_q") = false,
          py::arg("partial_out") = py::none(), py::arg("partial_m") = py::none(), py::arg("partial_l") = py::none(),
          py::arg("seq_len_hint") = -1, py::arg("max_splits") = 32);

    m.def("mate_cuda_r4kv_multiq_tree_verify", &mate_cuda_r4kv_multiq_tree_verify,
          "Multi-query (M_q in {2,4,8,16}) tree-mask contiguous/paged R4KV verify streaming prefix KV once",
          py::arg("q_in"), py::arg("k_packed"), py::arg("k_scales"),
          py::arg("v_packed"), py::arg("v_scales"), py::arg("prefix_len_tensor"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("tree_mask") = py::none(),
          py::arg("k_tree") = py::none(), py::arg("v_tree") = py::none(),
          py::arg("block_table") = py::none(),
          py::arg("page_size") = 16,
          py::arg("partial_out") = py::none(), py::arg("partial_m") = py::none(), py::arg("partial_l") = py::none(),
          py::arg("prefix_len_hint") = -1, py::arg("max_splits") = 32,
          py::arg("o_signs") = py::none(), py::arg("out_i8") = py::none(), py::arg("out_sc") = py::none(),
          py::arg("attn_gate") = py::none(), py::arg("skip_o_fwht") = false);

    m.def("mate_cuda_r4kv_tensorspec_verify", &mate_cuda_r4kv_tensorspec_verify,
          "R4-TensorSpec fused GQA x SpecTree m16n8k16 MMA verify with warp-uniform Block-BLASST",
          py::arg("q_in"), py::arg("k_packed"), py::arg("k_scales"),
          py::arg("v_packed"), py::arg("v_scales"), py::arg("prefix_len_tensor"),
          py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("tree_mask") = py::none(),
          py::arg("k_tree") = py::none(), py::arg("v_tree") = py::none(),
          py::arg("block_table") = py::none(),
          py::arg("page_size") = 16);

    m.def("mate_cuda_r4kv_inkling_decode_attn", &mate_cuda_r4kv_inkling_decode_attn,
          "Inkling-2-Mini decode attention (no-RoPE d_rel bias, qk_l2_clip, v_norm, sink logit, gate, log scaling)",
          py::arg("q_in"), py::arg("k_cache"), py::arg("k_scales"),
          py::arg("v_cache"), py::arg("v_scales"),
          py::arg("seq_len_tensor"), py::arg("k_bits"), py::arg("v_bits"), py::arg("attn_scale"),
          py::arg("q_is_rotated") = false,
          py::arg("q_rel") = py::none(), py::arg("rel_table") = py::none(),
          py::arg("rel_extent") = 1024, py::arg("rel_l2_clip") = 8.0,
          py::arg("qk_l2_clip") = 22.627416997969522, py::arg("rel_scale") = -1.0,
          py::arg("v_norm_eps") = 0.0,
          py::arg("sink_logit") = py::none(), py::arg("attn_gate") = py::none(),
          py::arg("log_scale_n_floor") = 8192, py::arg("log_scale_alpha") = 0.1,
          py::arg("sliding_window") = 0, py::arg("q_pos") = py::none(),
          py::arg("partial_out") = py::none(), py::arg("partial_m") = py::none(), py::arg("partial_l") = py::none(),
          py::arg("seq_len_hint") = -1, py::arg("max_splits") = 32);

    m.def("mate_cuda_inkling_dyn_conv4", &mate_cuda_inkling_dyn_conv4,
          "Inkling-2-Mini 4-tap dynamic causal convolution with graph-safe ring buffer update",
          py::arg("x_in"), py::arg("ring_buf"), py::arg("taps"), py::arg("ring_pos"),
          py::arg("residual") = py::none(), py::arg("bias") = py::none(),
          py::arg("update_ring") = true, py::arg("advance_ring_pos") = true,
          py::arg("hist") = py::none());
}

}  // namespace mate_r4kv
