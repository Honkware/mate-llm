// Fused C++/CUDA engine kernels for exact 48-visit Inkling-2-Mini inference
// and Split-K R4KV/FP8/BF16 FlashDecoding attention on sm_80..sm_120 (Blackwell).
//
// Kernels:
//   1. mate_cuda_inkling_pre_attn_fused
//   2. mate_cuda_inkling_bf16_gemv_fused
//   2b. mate_cuda_inkling_bf16_gemv_qkv3
//   3. mate_cuda_inkling_qkv_sconv_clip_write
//   4. mate_cuda_inkling_splitk_attn_gate
//   5. mate_cuda_inkling_post_attn_mlp_pre
//   6. mate_cuda_inkling_post_mlp_res
//   7. mate_cuda_inkling_router_topk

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
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace mate_inkling {
namespace {

__device__ __forceinline__ void ink_pdl_wait_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void ink_pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

static inline bool ink_pdl_env_disabled() {
    static const bool disabled = []() {
        const char* dis = std::getenv("MATE_DISABLE_PDL");
        return (dis != nullptr && dis[0] == '1');
    }();
    return disabled;
}

template <typename KernelT, typename... Args>
static inline void ink_launch_pdl(
    KernelT kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool use_pdl,
    Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (use_pdl) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = smem_bytes;
        config.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attr;
        config.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kWarpSize = 32;
constexpr int kPrePostThreads = 288;
constexpr int kPrePostWarps = kPrePostThreads / kWarpSize;
constexpr int kMsgDownThreads = 128;
constexpr int kMsgDownWarps = kMsgDownThreads / kWarpSize;
constexpr int kMsgUpThreads = 256;
constexpr int kMsgUpRowsPerCta = kMsgUpThreads / 8;
constexpr int kMsgFusedThreads = 256;
constexpr int kMsgFusedWarps = kMsgFusedThreads / kWarpSize;
constexpr int kMsgFusedMaxRank = 256;
constexpr int kMsgFusedMaxSmemGated = 1024;
constexpr int kGemvThreads = 128;
constexpr int kGemvWarps = kGemvThreads / kWarpSize;
constexpr int kFp8GemvMaxSmemK = 4096;
constexpr int kFp8GemvMaxSmemElems = 32768;
constexpr int kRouterLogitThreads = 64;
constexpr int kRouterLogitWarps = kRouterLogitThreads / kWarpSize;
constexpr int kRouterTopkThreads = 128;
constexpr int kRouterTopkWarps = kRouterTopkThreads / kWarpSize;
constexpr int kRouterMaxTopK = 32;
constexpr int kAttnThreads = 128;
constexpr int kAttnWarps = kAttnThreads / kWarpSize;
constexpr int kGqaAttnThreads = 256;
constexpr int kGqaAttnWarps = kGqaAttnThreads / kWarpSize;
constexpr int kGroupedSlotTileKv = 16;
constexpr int kGroupedSlotSmemStride = 136;
constexpr int kTcAttnMaxQRows = 64;
constexpr int kTcAttnRelSmemDim = 16;
constexpr int kTcAttnRelSmemStride = 20;
constexpr int kMaxAttnResBlocks = 64;
constexpr int kMaxConvKernel = 8;
constexpr int kMaxHeadDim = 256;
constexpr int kMaxRelDim = 64;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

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

template <int K>
__device__ __forceinline__ void ink_block_sum_to_t0_k(
    const float vals[K],
    float out_t0[K],
    float sh_warp[][kPrePostWarps],
    int tid) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float wv = ink_warp_sum(vals[k]);
        if (lane == 0) {
            sh_warp[k][warp_id] = wv;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float tv = (lane < kPrePostWarps) ? sh_warp[k][lane] : 0.0f;
            const float tot = ink_warp_sum(tv);
            if (lane == 0) {
                out_t0[k] = tot;
            }
        }
    }
}

template <int K>
__device__ __forceinline__ void ink_block_sum_k(
    const float vals[K],
    float out[K],
    float sh_warp[][kPrePostWarps],
    float* __restrict__ sh_out,
    int tid) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float wv = ink_warp_sum(vals[k]);
        if (lane == 0) {
            sh_warp[k][warp_id] = wv;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float tv = (lane < kPrePostWarps) ? sh_warp[k][lane] : 0.0f;
            const float tot = ink_warp_sum(tv);
            if (lane == 0) {
                sh_out[k] = tot;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        out[k] = sh_out[k];
    }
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

__device__ __forceinline__ uint2 ink_ldg_noalloc_u2(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ink_ldg_noalloc_u32(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
        : "=r"(out)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n"
        : "=r"(out)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint16_t ink_ldg_noalloc_u16(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];\n"
        : "=h"(out)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n"
        : "=h"(out)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint16_t*>(ptr));
#else
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ float2 ink_bf16x2_to_f2(uint32_t u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
#endif
}

__device__ __forceinline__ float2 ink_fp16x2_to_f2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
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

__device__ __forceinline__ float2 ink_fp8x2_e4m3fn_to_f2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(raw2));
    return ink_fp16x2_to_f2(h2_u32);
#else
    return make_float2(
        ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>(raw2 & 0xFFu)),
        ink_fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw2 >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ float ink_fp8x2_bf16x2_dot_f32(
    uint16_t w_fp8x2, uint32_t x_bf16x2, float acc) {
    const float2 wf = ink_fp8x2_e4m3fn_to_f2(w_fp8x2);
    const float2 xf = ink_bf16x2_to_f2(x_bf16x2);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float ink_fp8x8_bf16x8_dot_f32(
    uint2 w_fp8x8, uint4 x_bf16x8, float acc) {
    acc = ink_fp8x2_bf16x2_dot_f32(static_cast<uint16_t>(w_fp8x8.x & 0xFFFFu), x_bf16x8.x, acc);
    acc = ink_fp8x2_bf16x2_dot_f32(static_cast<uint16_t>(w_fp8x8.x >> 16), x_bf16x8.y, acc);
    acc = ink_fp8x2_bf16x2_dot_f32(static_cast<uint16_t>(w_fp8x8.y & 0xFFFFu), x_bf16x8.z, acc);
    acc = ink_fp8x2_bf16x2_dot_f32(static_cast<uint16_t>(w_fp8x8.y >> 16), x_bf16x8.w, acc);
    return acc;
}

__device__ __forceinline__ void ink_fp8x16_decode_to_f2(uint4 w_fp8x16, float2 wf[8]) {
    wf[0] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.x & 0xFFFFu));
    wf[1] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.x >> 16));
    wf[2] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.y & 0xFFFFu));
    wf[3] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.y >> 16));
    wf[4] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.z & 0xFFFFu));
    wf[5] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.z >> 16));
    wf[6] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.w & 0xFFFFu));
    wf[7] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x16.w >> 16));
}

__device__ __forceinline__ float ink_f2x8_bf16x16_dot_f32(
    const float2 wf[8], uint4 x_lo, uint4 x_hi, float acc) {
    const float2 x0 = ink_bf16x2_to_f2(x_lo.x);
    acc = fmaf(wf[0].x, x0.x, acc);
    acc = fmaf(wf[0].y, x0.y, acc);
    const float2 x1 = ink_bf16x2_to_f2(x_lo.y);
    acc = fmaf(wf[1].x, x1.x, acc);
    acc = fmaf(wf[1].y, x1.y, acc);
    const float2 x2 = ink_bf16x2_to_f2(x_lo.z);
    acc = fmaf(wf[2].x, x2.x, acc);
    acc = fmaf(wf[2].y, x2.y, acc);
    const float2 x3 = ink_bf16x2_to_f2(x_lo.w);
    acc = fmaf(wf[3].x, x3.x, acc);
    acc = fmaf(wf[3].y, x3.y, acc);
    const float2 x4 = ink_bf16x2_to_f2(x_hi.x);
    acc = fmaf(wf[4].x, x4.x, acc);
    acc = fmaf(wf[4].y, x4.y, acc);
    const float2 x5 = ink_bf16x2_to_f2(x_hi.y);
    acc = fmaf(wf[5].x, x5.x, acc);
    acc = fmaf(wf[5].y, x5.y, acc);
    const float2 x6 = ink_bf16x2_to_f2(x_hi.z);
    acc = fmaf(wf[6].x, x6.x, acc);
    acc = fmaf(wf[6].y, x6.y, acc);
    const float2 x7 = ink_bf16x2_to_f2(x_hi.w);
    acc = fmaf(wf[7].x, x7.x, acc);
    acc = fmaf(wf[7].y, x7.y, acc);
    return acc;
}

__device__ __forceinline__ void ink_fp8x8_decode_to_f2(uint2 w_fp8x8, float2 wf[4]) {
    wf[0] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x8.x & 0xFFFFu));
    wf[1] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x8.x >> 16));
    wf[2] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x8.y & 0xFFFFu));
    wf[3] = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(w_fp8x8.y >> 16));
}

__device__ __forceinline__ float ink_f2x4_bf16x8_dot_f32(
    const float2 wf[4], uint4 x_bf16x8, float acc) {
    const float2 x0 = ink_bf16x2_to_f2(x_bf16x8.x);
    acc = fmaf(wf[0].x, x0.x, acc);
    acc = fmaf(wf[0].y, x0.y, acc);
    const float2 x1 = ink_bf16x2_to_f2(x_bf16x8.y);
    acc = fmaf(wf[1].x, x1.x, acc);
    acc = fmaf(wf[1].y, x1.y, acc);
    const float2 x2 = ink_bf16x2_to_f2(x_bf16x8.z);
    acc = fmaf(wf[2].x, x2.x, acc);
    acc = fmaf(wf[2].y, x2.y, acc);
    const float2 x3 = ink_bf16x2_to_f2(x_bf16x8.w);
    acc = fmaf(wf[3].x, x3.x, acc);
    acc = fmaf(wf[3].y, x3.y, acc);
    return acc;
}

__device__ __forceinline__ void ink_fp8x2_bf16x2_dot2_f32(
    uint16_t w0_fp8x2, uint16_t w1_fp8x2, uint32_t x_bf16x2, float& acc0, float& acc1) {
    const float2 xf = ink_bf16x2_to_f2(x_bf16x2);
    const float2 wf0 = ink_fp8x2_e4m3fn_to_f2(w0_fp8x2);
    acc0 = fmaf(wf0.x, xf.x, acc0);
    acc0 = fmaf(wf0.y, xf.y, acc0);
    const float2 wf1 = ink_fp8x2_e4m3fn_to_f2(w1_fp8x2);
    acc1 = fmaf(wf1.x, xf.x, acc1);
    acc1 = fmaf(wf1.y, xf.y, acc1);
}

__device__ __forceinline__ void ink_fp8x8_bf16x8_dot2_f32(
    uint2 w0_fp8x8, uint2 w1_fp8x8, uint4 x_bf16x8, float& acc0, float& acc1) {
    ink_fp8x2_bf16x2_dot2_f32(
        static_cast<uint16_t>(w0_fp8x8.x & 0xFFFFu),
        static_cast<uint16_t>(w1_fp8x8.x & 0xFFFFu),
        x_bf16x8.x, acc0, acc1);
    ink_fp8x2_bf16x2_dot2_f32(
        static_cast<uint16_t>(w0_fp8x8.x >> 16),
        static_cast<uint16_t>(w1_fp8x8.x >> 16),
        x_bf16x8.y, acc0, acc1);
    ink_fp8x2_bf16x2_dot2_f32(
        static_cast<uint16_t>(w0_fp8x8.y & 0xFFFFu),
        static_cast<uint16_t>(w1_fp8x8.y & 0xFFFFu),
        x_bf16x8.z, acc0, acc1);
    ink_fp8x2_bf16x2_dot2_f32(
        static_cast<uint16_t>(w0_fp8x8.y >> 16),
        static_cast<uint16_t>(w1_fp8x8.y >> 16),
        x_bf16x8.w, acc0, acc1);
}

__device__ __forceinline__ void ink_fp8x16_bf16x16_dot2_f32(
    uint4 w0_fp8x16, uint4 w1_fp8x16, uint4 x_lo, uint4 x_hi, float& acc0, float& acc1) {
    ink_fp8x8_bf16x8_dot2_f32(
        make_uint2(w0_fp8x16.x, w0_fp8x16.y),
        make_uint2(w1_fp8x16.x, w1_fp8x16.y),
        x_lo, acc0, acc1);
    ink_fp8x8_bf16x8_dot2_f32(
        make_uint2(w0_fp8x16.z, w0_fp8x16.w),
        make_uint2(w1_fp8x16.z, w1_fp8x16.w),
        x_hi, acc0, acc1);
}

__host__ __device__ __forceinline__ bool ink_is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __device__ __forceinline__ bool ink_is_aligned8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__device__ __forceinline__ int32_t ink_ld_acquire_gpu_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int32_t val;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile int32_t*>(ptr);
#endif
}

__device__ __forceinline__ float ink_ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ink_f2_to_bf16x2_u32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    const __nv_bfloat16 b0 = __float2bfloat16(lo);
    const __nv_bfloat16 b1 = __float2bfloat16(hi);
    const uint16_t u0 = *reinterpret_cast<const uint16_t*>(&b0);
    const uint16_t u1 = *reinterpret_cast<const uint16_t*>(&b1);
    return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
#endif
}

__device__ __forceinline__ uint32_t ink_f2_to_fp16x2_u32(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ink_load_vec8(
    const void* __restrict__ ptr, int64_t row_off, int v, int dtype_code, float out[8]) {
    if (dtype_code == 2) {
        const uint4 raw = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(ptr) + row_off)[v];
        const float2 a = ink_bf16x2_to_f2(raw.x);
        const float2 b = ink_bf16x2_to_f2(raw.y);
        const float2 c = ink_bf16x2_to_f2(raw.z);
        const float2 d = ink_bf16x2_to_f2(raw.w);
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
    } else if (dtype_code == 0) {
        const float4* p4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(ptr) + row_off);
        const float4 a = p4[v * 2 + 0];
        const float4 b = p4[v * 2 + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const uint4 raw = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(ptr) + row_off)[v];
        const float2 a = ink_fp16x2_to_f2(raw.x);
        const float2 b = ink_fp16x2_to_f2(raw.y);
        const float2 c = ink_fp16x2_to_f2(raw.z);
        const float2 d = ink_fp16x2_to_f2(raw.w);
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
    }
}

__device__ __forceinline__ void ink_store_vec8(
    void* __restrict__ ptr, int64_t row_off, int v, const float in[8], int dtype_code) {
    if (dtype_code == 2) {
        uint4 raw;
        raw.x = ink_f2_to_bf16x2_u32(in[0], in[1]);
        raw.y = ink_f2_to_bf16x2_u32(in[2], in[3]);
        raw.z = ink_f2_to_bf16x2_u32(in[4], in[5]);
        raw.w = ink_f2_to_bf16x2_u32(in[6], in[7]);
        reinterpret_cast<uint4*>(
            reinterpret_cast<__nv_bfloat16*>(ptr) + row_off)[v] = raw;
    } else if (dtype_code == 0) {
        float4* p4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(ptr) + row_off);
        p4[v * 2 + 0] = make_float4(in[0], in[1], in[2], in[3]);
        p4[v * 2 + 1] = make_float4(in[4], in[5], in[6], in[7]);
    } else {
        uint4 raw;
        raw.x = ink_f2_to_fp16x2_u32(in[0], in[1]);
        raw.y = ink_f2_to_fp16x2_u32(in[2], in[3]);
        raw.z = ink_f2_to_fp16x2_u32(in[4], in[5]);
        raw.w = ink_f2_to_fp16x2_u32(in[6], in[7]);
        reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(ptr) + row_off)[v] = raw;
    }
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

// Group-32 symmetric mid-riser 2-bit R2V packer: levels {-1.5, -0.5, +0.5, +1.5} * scale.
// Packs 4 2-bit codes per byte (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)), D/4 bytes/token.
__device__ __forceinline__ void ink_r2_pack_warp(
    const float* __restrict__ vec_smem,
    uint8_t* __restrict__ dst_packed,
    void* __restrict__ dst_scales,
    int scale_dtype_code,
    int dim,
    int lane) {
    const int n_groups = dim >> 5;
    for (int g = 0; g < n_groups; ++g) {
        const float x = vec_smem[g * 32 + lane];
        const float amax = ink_warp_max(fabsf(x));
        const float scale = (amax > 1e-8f) ? (amax * (1.0f / 1.5f)) : 0.0f;
        const float inv_scale = (amax > 1e-8f) ? (1.5f / amax) : 0.0f;
        if (lane == 0) {
            ink_store_f32(dst_scales, g, scale, scale_dtype_code);
        }
        int c = static_cast<int>(floorf(x * inv_scale + 2.0f));
        if (c < 0) c = 0;
        if (c > 3) c = 3;
        const uint32_t code = static_cast<uint32_t>(c) & 0x3u;
        uint32_t word = code << ((lane & 15) * 2);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 8);
        if ((lane & 15) == 0) {
            const int blk = g * 2 + (lane >> 4);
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
    int64_t pos_m,
    int64_t p_lag,
    bool slots_grouped) {
    if (p_lag < 0) {
        return -2;
    }
    const int64_t delta = pos_m - p_lag;
    if (delta > 0 && delta <= static_cast<int64_t>(m)) {
        const int j_guess = m - static_cast<int>(delta);
        if (ink_load_index(slot_ids, j_guess, is_slot_i64) == slot_m &&
            ink_load_index(pos_ids, j_guess, is_pos_i64) == p_lag) {
            return j_guess;
        }
    }
    for (int j = m - 1; j >= 0; --j) {
        const int64_t sj = ink_load_index(slot_ids, j, is_slot_i64);
        if (sj != slot_m) {
            if (slots_grouped) {
                break;
            }
            continue;
        }
        if (ink_load_index(pos_ids, j, is_pos_i64) == p_lag) {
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
    int64_t conv_cap,
    bool slots_grouped) {
    const int64_t ring_m = pos_m % conv_cap;
    for (int j = m + 1; j < M; ++j) {
        const int64_t sj = ink_load_index(slot_ids, j, is_slot_i64);
        if (sj != slot_m) {
            if (slots_grouped) {
                break;
            }
            continue;
        }
        const int64_t pj = ink_load_index(pos_ids, j, is_pos_i64);
        if (pj >= 0 && (pj % conv_cap) == ring_m) {
            return false;
        }
    }
    return true;
}

// Race-free conv ring update kernel used only for large single-slot chunks (per-slot > conv_cap - K_conv).
__global__ void inkling_update_conv_ring_kernel(
    const void* __restrict__ x_raw,
    int x_dtype_code,
    int64_t x_row_stride,
    void* __restrict__ conv_buf,
    int conv_dtype,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    int M,
    int C,
    int conv_cap,
    bool slots_grouped) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || c >= C) return;

    const int64_t slot_m = ink_load_index(slot_ids, m, is_slot_i64);
    const int64_t pos_m = ink_load_index(pos_ids, m, is_pos_i64);
    if (pos_m < 0) return;

    __shared__ int sh_should_write;
    if (threadIdx.x == 0) {
        sh_should_write = ink_is_last_ring_writer(
            slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, M, slot_m, pos_m, conv_cap, slots_grouped) ? 1 : 0;
    }
    __syncthreads();
    if (sh_should_write == 0) return;

    const int64_t ring_idx = pos_m % static_cast<int64_t>(conv_cap);
    const int64_t dst_off = (slot_m * static_cast<int64_t>(conv_cap) + ring_idx) * static_cast<int64_t>(C) + c;
    ink_store_f32(
        conv_buf,
        dst_off,
        ink_load_f32(x_raw, static_cast<int64_t>(m) * x_row_stride + c, x_dtype_code),
        conv_dtype);
}

struct InkRowStridedTensor {
    torch::Tensor tensor;
    int64_t row_stride;
};

static inline InkRowStridedTensor ink_prepare_row_strided(
    const torch::Tensor& t, int64_t M, int64_t row_elems) {
    if (t.is_contiguous()) {
        return {t, row_elems};
    }
    if (t.dim() == 2 && t.size(0) == M && t.size(1) == row_elems && t.stride(1) == 1) {
        return {t, t.stride(0)};
    }
    if (t.dim() == 3 && t.size(0) == M && t.size(1) * t.size(2) == row_elems &&
        t.stride(2) == 1 && t.stride(1) == t.size(2)) {
        return {t, t.stride(0)};
    }
    return {t.contiguous(), row_elems};
}

static inline void ink_ensure_smem(const void* func_ptr, size_t smem_bytes) {
    if (smem_bytes > 48u * 1024u) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            func_ptr,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }
}

struct InkStreamKey {
    int device_index;
    uintptr_t stream_ptr;
    bool operator==(const InkStreamKey& o) const {
        return device_index == o.device_index && stream_ptr == o.stream_ptr;
    }
};

struct InkStreamKeyHash {
    size_t operator()(const InkStreamKey& k) const {
        return std::hash<int>()(k.device_index) ^
               (std::hash<uintptr_t>()(k.stream_ptr) << 1);
    }
};

struct InkDeviceSyncBufs {
    torch::Tensor msg_bar1;
    torch::Tensor msg_bar2;
    torch::Tensor router_done_counter;
};

struct InklingWorkspace {
    torch::Tensor h_raw;
    torch::Tensor msg_raw;
    torch::Tensor norm_cat_bf16;
    torch::Tensor norm_cat_f32;
    torch::Tensor down_partial;
    torch::Tensor gated;
    torch::Tensor msg_sq_partial;
    torch::Tensor msg_down_bf16;
    torch::Tensor msg_down_f32;
    torch::Tensor msg_f_bf16;
    torch::Tensor msg_f_f32;
    torch::Tensor msg_g_bf16;
    torch::Tensor msg_g_f32;
    torch::Tensor router_logits_f32;
    torch::Tensor router_logits_fp16;
    torch::Tensor router_logits_bf16;
    torch::Tensor fp8_act_buf;
    torch::Tensor fp8_act_scale_buf;
};

struct InklingWorkspaceSlice {
    torch::Tensor h_raw;
    torch::Tensor msg_raw;
    torch::Tensor norm_cat_bf16;
    torch::Tensor norm_cat_f32;
    torch::Tensor down_partial;
    torch::Tensor gated;
    torch::Tensor msg_bar1;
    torch::Tensor msg_bar2;
    torch::Tensor msg_sq_partial;
    bool barriers_ready;
};

struct InklingMsgTcWorkspace {
    torch::Tensor down;
    torch::Tensor f_buf;
    torch::Tensor g_buf;
};

struct InklingFp8ActWorkspace {
    torch::Tensor x_fp8;
    torch::Tensor x_scale;
};

static inline std::mutex& ink_ws_mutex() {
    static std::mutex mu;
    return mu;
}

static inline std::unordered_map<InkStreamKey, InklingWorkspace, InkStreamKeyHash>& ink_ws_map() {
    static std::unordered_map<InkStreamKey, InklingWorkspace, InkStreamKeyHash> mp;
    return mp;
}

static inline std::unordered_map<int, InkDeviceSyncBufs>& ink_device_sync_map() {
    static std::unordered_map<int, InkDeviceSyncBufs> mp;
    return mp;
}

static inline InkDeviceSyncBufs& ensure_ink_device_sync_locked(
    const torch::Device& device,
    bool is_capturing) {
    const int dev_idx = static_cast<int>(device.index());
    InkDeviceSyncBufs& sb = ink_device_sync_map()[dev_idx];
    if (!is_capturing) {
        const auto i32_opts = torch::TensorOptions().device(device).dtype(torch::kInt32);
        if (!sb.msg_bar1.defined()) {
            sb.msg_bar1 = torch::zeros({3}, i32_opts);
        }
        if (!sb.msg_bar2.defined()) {
            sb.msg_bar2 = torch::zeros({3}, i32_opts);
        }
        if (!sb.router_done_counter.defined()) {
            sb.router_done_counter = torch::zeros({1}, i32_opts);
        }
    }
    return sb;
}

struct InkDeviceInfo {
    int sm_count = 0;
    int cc = 0;
};

static inline InkDeviceInfo ink_get_device_info(int device_index) {
    static std::unordered_map<int, InkDeviceInfo> cache;
    std::lock_guard<std::mutex> lock(ink_ws_mutex());
    auto it = cache.find(device_index);
    if (it != cache.end()) {
        return it->second;
    }
    InkDeviceInfo info;
    int sm = 0;
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device_index) != cudaSuccess || sm <= 0) {
        sm = 1;
    }
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index) != cudaSuccess) {
        major = 8;
    }
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_index) != cudaSuccess) {
        minor = 0;
    }
    info.sm_count = sm;
    info.cc = major * 10 + minor;
    cache[device_index] = info;
    return info;
}

static inline bool ink_device_supports_pdl(int device_index) {
    if (ink_pdl_env_disabled()) return false;
    return ink_get_device_info(device_index).cc >= 90;
}

static inline int ink_choose_fused_msg_ctas(int sm_count, int n_g, int64_t gate_rank, int64_t H) {
    const int max_per_gate = std::max(1, sm_count / std::max(1, n_g));
    const int target = (n_g == 1) ? 64 : 32;
    int cap = std::min(max_per_gate, target);
    cap = std::min(cap, static_cast<int>(gate_rank));
    cap = std::min(cap, static_cast<int>((H + 7) / 8));
    int k = 1;
    while ((k << 1) <= cap) {
        k <<= 1;
    }
    return std::max(1, k);
}

static inline torch::Tensor ensure_ink_buf(
    torch::Tensor& cached,
    int64_t need_elems,
    const torch::TensorOptions& opts,
    bool is_capturing) {
    const int64_t req = (need_elems > 0) ? need_elems : 1;
    if (cached.defined() && cached.numel() >= req) {
        return cached;
    }
    auto fresh = torch::empty({req}, opts);
    if (!is_capturing) {
        cached = fresh;
    }
    return fresh;
}

static inline InklingWorkspaceSlice acquire_ink_workspace(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_mh,
    int64_t need_down_partial,
    bool use_bf16_cat,
    int64_t need_sq_partial = 1) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    const auto bf16_opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);

    const InkStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(ink_ws_mutex());
    InklingWorkspace& ws = ink_ws_map()[key];
    InkDeviceSyncBufs& sb = ensure_ink_device_sync_locked(device, is_capturing);

    InklingWorkspaceSlice sl;
    sl.h_raw = ensure_ink_buf(ws.h_raw, need_mh, f32_opts, is_capturing);
    sl.msg_raw = ensure_ink_buf(ws.msg_raw, need_mh, f32_opts, is_capturing);
    if (use_bf16_cat) {
        sl.norm_cat_bf16 = ensure_ink_buf(ws.norm_cat_bf16, need_mh * 2, bf16_opts, is_capturing);
    } else {
        sl.norm_cat_f32 = ensure_ink_buf(ws.norm_cat_f32, need_mh * 2, f32_opts, is_capturing);
    }
    sl.down_partial = ensure_ink_buf(ws.down_partial, need_down_partial, f32_opts, is_capturing);
    sl.gated = ensure_ink_buf(ws.gated, need_mh, f32_opts, is_capturing);
    sl.msg_sq_partial = ensure_ink_buf(ws.msg_sq_partial, need_sq_partial, f32_opts, is_capturing);
    sl.msg_bar1 = sb.msg_bar1;
    sl.msg_bar2 = sb.msg_bar2;
    sl.barriers_ready = sl.msg_bar1.defined() && sl.msg_bar2.defined();
    return sl;
}

static inline InklingMsgTcWorkspace acquire_ink_msg_tc_workspace(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_down,
    int64_t need_fg,
    bool use_bf16) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto opts = torch::TensorOptions()
        .device(device)
        .dtype(use_bf16 ? torch::kBFloat16 : torch::kFloat32);

    const InkStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(ink_ws_mutex());
    InklingWorkspace& ws = ink_ws_map()[key];
    (void)ensure_ink_device_sync_locked(device, is_capturing);

    InklingMsgTcWorkspace tc;
    if (use_bf16) {
        tc.down = ensure_ink_buf(ws.msg_down_bf16, need_down, opts, is_capturing);
        tc.f_buf = ensure_ink_buf(ws.msg_f_bf16, need_fg, opts, is_capturing);
        tc.g_buf = ensure_ink_buf(ws.msg_g_bf16, need_fg, opts, is_capturing);
    } else {
        tc.down = ensure_ink_buf(ws.msg_down_f32, need_down, opts, is_capturing);
        tc.f_buf = ensure_ink_buf(ws.msg_f_f32, need_fg, opts, is_capturing);
        tc.g_buf = ensure_ink_buf(ws.msg_g_f32, need_fg, opts, is_capturing);
    }
    return tc;
}

static inline InklingFp8ActWorkspace acquire_ink_fp8_act_workspace(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_mk,
    int64_t need_m) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto fp8_opts = torch::TensorOptions().device(device).dtype(c10::ScalarType::Float8_e4m3fn);
    const auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);

    const InkStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(ink_ws_mutex());
    InklingWorkspace& ws = ink_ws_map()[key];
    (void)ensure_ink_device_sync_locked(device, is_capturing);

    InklingFp8ActWorkspace out;
    out.x_fp8 = ensure_ink_buf(ws.fp8_act_buf, need_mk, fp8_opts, is_capturing);
    out.x_scale = ensure_ink_buf(ws.fp8_act_scale_buf, need_m, f32_opts, is_capturing);
    return out;
}

struct InklingRouterWorkspace {
    torch::Tensor logits;
    torch::Tensor done_counter;
    bool counter_ready;
};

static inline InklingRouterWorkspace acquire_ink_router_ws(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_elems,
    int dtype_code,
    bool need_counter) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto opts = torch::TensorOptions()
        .device(device)
        .dtype(ink_code_to_scalar_type(dtype_code));

    const InkStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(ink_ws_mutex());
    InklingWorkspace& ws = ink_ws_map()[key];
    InkDeviceSyncBufs& sb = ensure_ink_device_sync_locked(device, is_capturing);

    InklingRouterWorkspace out;
    if (dtype_code == 2) {
        out.logits = ensure_ink_buf(ws.router_logits_bf16, need_elems, opts, is_capturing);
    } else if (dtype_code == 1) {
        out.logits = ensure_ink_buf(ws.router_logits_fp16, need_elems, opts, is_capturing);
    } else {
        out.logits = ensure_ink_buf(ws.router_logits_f32, need_elems, opts, is_capturing);
    }
    (void)need_counter;
    out.done_counter = sb.router_done_counter;
    out.counter_ready = out.done_counter.defined();
    return out;
}

static inline int ink_choose_msg_down_split_k(
    int64_t M, int64_t n_g, int64_t gate_rank, int64_t H) {
    // Fixed split_k=1 across M=1..8 preserves identical FP32 accumulation order
    // between single-token decode and speculative verify batches.
    (void)M;
    (void)n_g;
    (void)gate_rank;
    (void)H;
    return 1;
}

// Multi-CTA MessageGate Stage 1 (pre-attn): BlockAttnRes + MessageAttnRes -> scratch buffers.
__global__ void __launch_bounds__(kPrePostThreads, 2)
inkling_pre_attn_msg_stage1_kernel(
    const void* __restrict__ hidden,
    int hidden_dtype,
    const void* __restrict__ block_states,
    int blk_dtype,
    int blk_cap,
    int n_blocks,
    const void* __restrict__ attn_res_q,
    int attn_res_q_dtype,
    int attn_res_q_rows,
    bool is_sliding,
    const void* __restrict__ prev_blocks,
    int prev_blk_dtype,
    int prev_blk_cap,
    int n_prev_blocks,
    const void* __restrict__ prev_hidden,
    int prev_h_dtype,
    const void* __restrict__ msg_query,
    int msg_q_dtype,
    int msg_down_dtype,
    float eps,
    float* __restrict__ h_raw,
    float* __restrict__ msg_raw,
    __nv_bfloat16* __restrict__ norm_cat_bf16,
    float* __restrict__ norm_cat_f32,
    float* __restrict__ out_mlp_msg,
    int M,
    int H,
    bool cat_branch_major) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_sqrt_H = rsqrtf(static_cast<float>(H));

    __shared__ float sh_multi[2][5][kPrePostWarps];
    __shared__ float sh_blk_warp[8][5][kPrePostWarps];
    __shared__ float sh_red_warp[6][kPrePostWarps];
    __shared__ float sh_red_out[6];
    __shared__ float sh_w_scaled[3][kMaxAttnResBlocks];
    __shared__ float sh_wp_scaled[4][kMaxAttnResBlocks];

    const bool has_attn_res = (attn_res_q != nullptr && attn_res_q_rows > 0);
    const int n_total_blk = n_blocks + 1;
    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;
    const int h8 = H >> 3;

    if (has_attn_res) {
        const int n_q = is_sliding ? 1 : 3;
        __shared__ float sh_inv_rms[kMaxAttnResBlocks];
        __shared__ float sh_scores[3][kMaxAttnResBlocks];
        const bool can_vec_ar =
            ((H & 7) == 0) &&
            ink_is_aligned16(hidden) &&
            (n_blocks == 0 || ink_is_aligned16(block_states)) &&
            ink_is_aligned16(attn_res_q);

        if (can_vec_ar && n_total_blk <= 8) {
            float sq_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float d0_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float d1_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float d2_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int v = tid; v < h8; v += kPrePostThreads) {
                float q0v[8], q1v[8], q2v[8];
                ink_load_vec8(attn_res_q, 0, v, attn_res_q_dtype, q0v);
                if (n_q > 1) {
                    ink_load_vec8(attn_res_q, static_cast<int64_t>(H), v, attn_res_q_dtype, q1v);
                    ink_load_vec8(attn_res_q, static_cast<int64_t>(2 * H), v, attn_res_q_dtype, q2v);
                }
                for (int b = 0; b < n_total_blk; ++b) {
                    const bool is_cur = (b == n_blocks);
                    const int64_t b_off = is_cur ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H);
                    const void* src_ptr = is_cur ? hidden : block_states;
                    const int src_dt = is_cur ? hidden_dtype : blk_dtype;
                    float xv[8];
                    ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                    float s_acc = sq_b[b], t0 = d0_b[b], t1 = d1_b[b], t2 = d2_b[b];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        s_acc = fmaf(xv[k], xv[k], s_acc);
                        t0 = fmaf(xv[k], q0v[k], t0);
                        if (n_q > 1) {
                            t1 = fmaf(xv[k], q1v[k], t1);
                            t2 = fmaf(xv[k], q2v[k], t2);
                        }
                    }
                    sq_b[b] = s_acc;
                    d0_b[b] = t0;
                    d1_b[b] = t1;
                    d2_b[b] = t2;
                }
            }
            for (int b = 0; b < n_total_blk; ++b) {
                const float ws = ink_warp_sum(sq_b[b]);
                const float w0 = ink_warp_sum(d0_b[b]);
                if (lane == 0) {
                    sh_blk_warp[b][0][warp_id] = ws;
                    sh_blk_warp[b][1][warp_id] = w0;
                }
                if (n_q > 1) {
                    const float w1 = ink_warp_sum(d1_b[b]);
                    const float w2 = ink_warp_sum(d2_b[b]);
                    if (lane == 0) {
                        sh_blk_warp[b][2][warp_id] = w1;
                        sh_blk_warp[b][3][warp_id] = w2;
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                for (int b = 0; b < n_total_blk; ++b) {
                    const float ts = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][0][lane] : 0.0f);
                    const float t0 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][1][lane] : 0.0f);
                    float t1 = 0.0f, t2 = 0.0f;
                    if (n_q > 1) {
                        t1 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][2][lane] : 0.0f);
                        t2 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][3][lane] : 0.0f);
                    }
                    if (lane == 0) {
                        const float inv_rms = rsqrtf(ts * inv_H + eps);
                        sh_inv_rms[b] = inv_rms;
                        sh_scores[0][b] = t0 * inv_rms * inv_sqrt_H;
                        if (n_q > 1) {
                            sh_scores[1][b] = t1 * inv_rms * inv_sqrt_H;
                            sh_scores[2][b] = t2 * inv_rms * inv_sqrt_H;
                        }
                    }
                }
            }
        } else {
            for (int b = 0; b < n_total_blk; ++b) {
                float sq = 0.0f;
                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
                const bool is_cur = (b == n_blocks);
                const int64_t b_off = is_cur ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H);
                const void* src_ptr = is_cur ? hidden : block_states;
                const int src_dt = is_cur ? hidden_dtype : blk_dtype;
                if (can_vec_ar) {
                    for (int v = tid; v < h8; v += kPrePostThreads) {
                        float xv[8], q0v[8];
                        ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                        ink_load_vec8(attn_res_q, 0, v, attn_res_q_dtype, q0v);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            sq = fmaf(xv[k], xv[k], sq);
                            dot0 = fmaf(xv[k], q0v[k], dot0);
                        }
                        if (n_q > 1) {
                            float q1v[8], q2v[8];
                            ink_load_vec8(attn_res_q, static_cast<int64_t>(H), v, attn_res_q_dtype, q1v);
                            ink_load_vec8(attn_res_q, static_cast<int64_t>(2 * H), v, attn_res_q_dtype, q2v);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                dot1 = fmaf(xv[k], q1v[k], dot1);
                                dot2 = fmaf(xv[k], q2v[k], dot2);
                            }
                        }
                    }
                } else {
                    for (int d = tid; d < H; d += kPrePostThreads) {
                        const float x = ink_load_f32(src_ptr, b_off + d, src_dt);
                        sq = fmaf(x, x, sq);
                        dot0 = fmaf(x, ink_load_f32(attn_res_q, d, attn_res_q_dtype), dot0);
                        if (n_q > 1) {
                            dot1 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(H) + d, attn_res_q_dtype), dot1);
                            dot2 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(2 * H) + d, attn_res_q_dtype), dot2);
                        }
                    }
                }
                if (n_q > 1) {
                    const float vals[4] = {sq, dot0, dot1, dot2};
                    float tots[4];
                    ink_block_sum_to_t0_k<4>(vals, tots, sh_multi[b & 1], tid);
                    if (tid == 0) {
                        const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                        sh_inv_rms[b] = inv_rms;
                        sh_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                        sh_scores[1][b] = tots[2] * inv_rms * inv_sqrt_H;
                        sh_scores[2][b] = tots[3] * inv_rms * inv_sqrt_H;
                    }
                } else {
                    const float vals[2] = {sq, dot0};
                    float tots[2];
                    ink_block_sum_to_t0_k<2>(vals, tots, sh_multi[b & 1], tid);
                    if (tid == 0) {
                        const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                        sh_inv_rms[b] = inv_rms;
                        sh_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                    }
                }
            }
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

    const int n_total_prev = n_prev_blocks + 1;
    const int64_t m_pblk_base = static_cast<int64_t>(m) * prev_blk_cap * H;

    __shared__ float sh_p_inv_rms[kMaxAttnResBlocks];
    __shared__ float sh_p_scores[4][kMaxAttnResBlocks];

    const bool can_vec_mr =
        ((H & 7) == 0) &&
        ink_is_aligned16(prev_hidden) &&
        (n_prev_blocks == 0 || ink_is_aligned16(prev_blocks)) &&
        ink_is_aligned16(msg_query);

    if (can_vec_mr && n_total_prev <= 8) {
        float sq_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d0_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d1_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d2_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d3_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float q0v[8], q1v[8], q2v[8], q3v[8];
            ink_load_vec8(msg_query, 0, v, msg_q_dtype, q0v);
            ink_load_vec8(msg_query, static_cast<int64_t>(H), v, msg_q_dtype, q1v);
            ink_load_vec8(msg_query, static_cast<int64_t>(2 * H), v, msg_q_dtype, q2v);
            ink_load_vec8(msg_query, static_cast<int64_t>(3 * H), v, msg_q_dtype, q3v);
            for (int b = 0; b < n_total_prev; ++b) {
                const bool is_cur = (b == n_prev_blocks);
                const int64_t b_off = is_cur ? m_h_off : (m_pblk_base + static_cast<int64_t>(b) * H);
                const void* src_ptr = is_cur ? prev_hidden : prev_blocks;
                const int src_dt = is_cur ? prev_h_dtype : prev_blk_dtype;
                float xv[8];
                ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                float s_acc = sq_b[b], t0 = d0_b[b], t1 = d1_b[b], t2 = d2_b[b], t3 = d3_b[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_acc = fmaf(xv[k], xv[k], s_acc);
                    t0 = fmaf(xv[k], q0v[k], t0);
                    t1 = fmaf(xv[k], q1v[k], t1);
                    t2 = fmaf(xv[k], q2v[k], t2);
                    t3 = fmaf(xv[k], q3v[k], t3);
                }
                sq_b[b] = s_acc;
                d0_b[b] = t0;
                d1_b[b] = t1;
                d2_b[b] = t2;
                d3_b[b] = t3;
            }
        }
        for (int b = 0; b < n_total_prev; ++b) {
            const float ws = ink_warp_sum(sq_b[b]);
            const float w0 = ink_warp_sum(d0_b[b]);
            const float w1 = ink_warp_sum(d1_b[b]);
            const float w2 = ink_warp_sum(d2_b[b]);
            const float w3 = ink_warp_sum(d3_b[b]);
            if (lane == 0) {
                sh_blk_warp[b][0][warp_id] = ws;
                sh_blk_warp[b][1][warp_id] = w0;
                sh_blk_warp[b][2][warp_id] = w1;
                sh_blk_warp[b][3][warp_id] = w2;
                sh_blk_warp[b][4][warp_id] = w3;
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            for (int b = 0; b < n_total_prev; ++b) {
                const float ts = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][0][lane] : 0.0f);
                const float t0 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][1][lane] : 0.0f);
                const float t1 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][2][lane] : 0.0f);
                const float t2 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][3][lane] : 0.0f);
                const float t3 = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][4][lane] : 0.0f);
                if (lane == 0) {
                    const float inv_rms = rsqrtf(ts * inv_H + eps);
                    sh_p_inv_rms[b] = inv_rms;
                    sh_p_scores[0][b] = t0 * inv_rms * inv_sqrt_H;
                    sh_p_scores[1][b] = t1 * inv_rms * inv_sqrt_H;
                    sh_p_scores[2][b] = t2 * inv_rms * inv_sqrt_H;
                    sh_p_scores[3][b] = t3 * inv_rms * inv_sqrt_H;
                }
            }
        }
    } else {
        for (int b = 0; b < n_total_prev; ++b) {
            float sq = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const bool is_cur = (b == n_prev_blocks);
            const int64_t b_off = is_cur ? m_h_off : (m_pblk_base + static_cast<int64_t>(b) * H);
            const void* src_ptr = is_cur ? prev_hidden : prev_blocks;
            const int src_dt = is_cur ? prev_h_dtype : prev_blk_dtype;
            if (can_vec_mr) {
                for (int v = tid; v < h8; v += kPrePostThreads) {
                    float xv[8], q0v[8], q1v[8], q2v[8], q3v[8];
                    ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                    ink_load_vec8(msg_query, 0, v, msg_q_dtype, q0v);
                    ink_load_vec8(msg_query, static_cast<int64_t>(H), v, msg_q_dtype, q1v);
                    ink_load_vec8(msg_query, static_cast<int64_t>(2 * H), v, msg_q_dtype, q2v);
                    ink_load_vec8(msg_query, static_cast<int64_t>(3 * H), v, msg_q_dtype, q3v);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sq = fmaf(xv[k], xv[k], sq);
                        d0 = fmaf(xv[k], q0v[k], d0);
                        d1 = fmaf(xv[k], q1v[k], d1);
                        d2 = fmaf(xv[k], q2v[k], d2);
                        d3 = fmaf(xv[k], q3v[k], d3);
                    }
                }
            } else {
                for (int d = tid; d < H; d += kPrePostThreads) {
                    const float x = ink_load_f32(src_ptr, b_off + d, src_dt);
                    sq = fmaf(x, x, sq);
                    d0 = fmaf(x, ink_load_f32(msg_query, d, msg_q_dtype), d0);
                    d1 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(H) + d, msg_q_dtype), d1);
                    d2 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(2 * H) + d, msg_q_dtype), d2);
                    d3 = fmaf(x, ink_load_f32(msg_query, static_cast<int64_t>(3 * H) + d, msg_q_dtype), d3);
                }
            }
            const float vals[5] = {sq, d0, d1, d2, d3};
            float tots[5];
            ink_block_sum_to_t0_k<5>(vals, tots, sh_multi[b & 1], tid);
            if (tid == 0) {
                const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                sh_p_inv_rms[b] = inv_rms;
                sh_p_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                sh_p_scores[1][b] = tots[2] * inv_rms * inv_sqrt_H;
                sh_p_scores[2][b] = tots[3] * inv_rms * inv_sqrt_H;
                sh_p_scores[3][b] = tots[4] * inv_rms * inv_sqrt_H;
            }
        }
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

    const int64_t mh0 = static_cast<int64_t>(m * 3 + 0) * H;
    const int64_t mh1 = static_cast<int64_t>(m * 3 + 1) * H;
    const int64_t mh2 = static_cast<int64_t>(m * 3 + 2) * H;

    const bool shared_h = is_sliding || !has_attn_res;
    const bool can_vec_h =
        ((H & 7) == 0) &&
        ink_is_aligned16(hidden) &&
        (n_blocks == 0 || ink_is_aligned16(block_states)) &&
        ink_is_aligned16(h_raw);
    const bool can_vec_m =
        ((H & 7) == 0) &&
        ink_is_aligned16(prev_hidden) &&
        (n_prev_blocks == 0 || ink_is_aligned16(prev_blocks)) &&
        ink_is_aligned16(msg_raw) &&
        (out_mlp_msg == nullptr || ink_is_aligned16(out_mlp_msg));
    const bool can_vec_cat =
        ((H & 7) == 0) &&
        ink_is_aligned16(h_raw) &&
        ink_is_aligned16(msg_raw) &&
        ((msg_down_dtype == 2) ? ink_is_aligned16(norm_cat_bf16) : ink_is_aligned16(norm_cat_f32));

    // Fast single-pass register-resident path for H <= 2304 (h8 <= kPrePostThreads = 288):
    // writes h_raw, msg_raw, out_mlp_msg, and norm_cat with zero global re-reads.
    if (can_vec_h && can_vec_m && can_vec_cat && h8 <= kPrePostThreads) {
        float h0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float h1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float h2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sq_h0 = 0.0f, sq_h1 = 0.0f, sq_h2 = 0.0f;
        float sq_m0 = 0.0f, sq_m1 = 0.0f, sq_m2 = 0.0f;

        if (tid < h8) {
            if (shared_h) {
                if (has_attn_res) {
                    for (int b = 0; b < n_blocks; ++b) {
                        float xv[8];
                        ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, tid, blk_dtype, xv);
                        const float wb = sh_w_scaled[0][b];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) h0[k] = fmaf(wb, xv[k], h0[k]);
                    }
                    float xv[8];
                    ink_load_vec8(hidden, m_h_off, tid, hidden_dtype, xv);
                    const float wc = sh_w_scaled[0][n_blocks];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h0[k] = fmaf(wc, xv[k], h0[k]);
                } else {
                    ink_load_vec8(hidden, m_h_off, tid, hidden_dtype, h0);
                }
                ink_store_vec8(h_raw, mh0, tid, h0, 0);
                ink_store_vec8(h_raw, mh1, tid, h0, 0);
                ink_store_vec8(h_raw, mh2, tid, h0, 0);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_h0 = fmaf(h0[k], h0[k], sq_h0);
                sq_h1 = sq_h0;
                sq_h2 = sq_h0;
            } else {
                for (int b = 0; b < n_blocks; ++b) {
                    float xv[8];
                    ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, tid, blk_dtype, xv);
                    const float w0 = sh_w_scaled[0][b];
                    const float w1 = sh_w_scaled[1][b];
                    const float w2 = sh_w_scaled[2][b];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        h0[k] = fmaf(w0, xv[k], h0[k]);
                        h1[k] = fmaf(w1, xv[k], h1[k]);
                        h2[k] = fmaf(w2, xv[k], h2[k]);
                    }
                }
                float xv[8];
                ink_load_vec8(hidden, m_h_off, tid, hidden_dtype, xv);
                const float w0 = sh_w_scaled[0][n_blocks];
                const float w1 = sh_w_scaled[1][n_blocks];
                const float w2 = sh_w_scaled[2][n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    h0[k] = fmaf(w0, xv[k], h0[k]);
                    h1[k] = fmaf(w1, xv[k], h1[k]);
                    h2[k] = fmaf(w2, xv[k], h2[k]);
                    sq_h0 = fmaf(h0[k], h0[k], sq_h0);
                    sq_h1 = fmaf(h1[k], h1[k], sq_h1);
                    sq_h2 = fmaf(h2[k], h2[k], sq_h2);
                }
                ink_store_vec8(h_raw, mh0, tid, h0, 0);
                ink_store_vec8(h_raw, mh1, tid, h1, 0);
                ink_store_vec8(h_raw, mh2, tid, h2, 0);
            }

            float m3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_prev_blocks; ++b) {
                float xv[8];
                ink_load_vec8(prev_blocks, m_pblk_base + static_cast<int64_t>(b) * H, tid, prev_blk_dtype, xv);
                const float w0 = sh_wp_scaled[0][b];
                const float w1 = sh_wp_scaled[1][b];
                const float w2 = sh_wp_scaled[2][b];
                const float w3 = sh_wp_scaled[3][b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    m0[k] = fmaf(w0, xv[k], m0[k]);
                    m1[k] = fmaf(w1, xv[k], m1[k]);
                    m2[k] = fmaf(w2, xv[k], m2[k]);
                    m3[k] = fmaf(w3, xv[k], m3[k]);
                }
            }
            float xv[8];
            ink_load_vec8(prev_hidden, m_h_off, tid, prev_h_dtype, xv);
            const float pw0 = sh_wp_scaled[0][n_prev_blocks];
            const float pw1 = sh_wp_scaled[1][n_prev_blocks];
            const float pw2 = sh_wp_scaled[2][n_prev_blocks];
            const float pw3 = sh_wp_scaled[3][n_prev_blocks];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m0[k] = fmaf(pw0, xv[k], m0[k]);
                m1[k] = fmaf(pw1, xv[k], m1[k]);
                m2[k] = fmaf(pw2, xv[k], m2[k]);
                m3[k] = fmaf(pw3, xv[k], m3[k]);
                sq_m0 = fmaf(m0[k], m0[k], sq_m0);
                sq_m1 = fmaf(m1[k], m1[k], sq_m1);
                sq_m2 = fmaf(m2[k], m2[k], sq_m2);
            }
            ink_store_vec8(msg_raw, mh0, tid, m0, 0);
            ink_store_vec8(msg_raw, mh1, tid, m1, 0);
            ink_store_vec8(msg_raw, mh2, tid, m2, 0);
            if (out_mlp_msg != nullptr) {
                ink_store_vec8(out_mlp_msg, m_h_off, tid, m3, 0);
            }
        }

        const float sq_vals[6] = {sq_h0, sq_h1, sq_h2, sq_m0, sq_m1, sq_m2};
        float sq_tots[6];
        ink_block_sum_k<6>(sq_vals, sq_tots, sh_red_warp, sh_red_out, tid);

        if (tid < h8) {
            float inv_rms_h[3];
            float inv_rms_m[3];
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                inv_rms_h[g] = rsqrtf(sq_tots[g] * inv_H + eps);
                inv_rms_m[g] = rsqrtf(sq_tots[3 + g] * inv_H + eps);
            }
            auto store_cat = [&](int g, const float hv_in[8], const float mv_in[8]) {
                const int64_t mg = static_cast<int64_t>(m) * 3 + g;
                const int64_t cat_idx = cat_branch_major ? (static_cast<int64_t>(g) * M + m) : mg;
                const int64_t base_2h = cat_idx * (2 * H);
                const float ih = inv_rms_h[g];
                const float im = inv_rms_m[g];
                float ho[8], mo[8];
                if (msg_down_dtype == 2) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        ho[k] = hv_in[k] * ih;
                        mo[k] = mv_in[k] * im;
                    }
                    ink_store_vec8(norm_cat_bf16, base_2h, tid, ho, 2);
                    ink_store_vec8(norm_cat_bf16, base_2h + H, tid, mo, 2);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        ho[k] = ink_round_dtype(hv_in[k] * ih, msg_down_dtype);
                        mo[k] = ink_round_dtype(mv_in[k] * im, msg_down_dtype);
                    }
                    ink_store_vec8(norm_cat_f32, base_2h, tid, ho, 0);
                    ink_store_vec8(norm_cat_f32, base_2h + H, tid, mo, 0);
                }
            };
            store_cat(0, h0, m0);
            store_cat(1, shared_h ? h0 : h1, m1);
            store_cat(2, shared_h ? h0 : h2, m2);
        }
        return;
    }

    // General path for H > 2304 or unaligned pointers.
    float sq_h0 = 0.0f, sq_h1 = 0.0f, sq_h2 = 0.0f;
    if (can_vec_h) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            if (shared_h) {
                float h0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (has_attn_res) {
                    for (int b = 0; b < n_blocks; ++b) {
                        float xv[8];
                        ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, v, blk_dtype, xv);
                        const float wb = sh_w_scaled[0][b];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) h0[k] = fmaf(wb, xv[k], h0[k]);
                    }
                    float xv[8];
                    ink_load_vec8(hidden, m_h_off, v, hidden_dtype, xv);
                    const float wc = sh_w_scaled[0][n_blocks];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h0[k] = fmaf(wc, xv[k], h0[k]);
                } else {
                    ink_load_vec8(hidden, m_h_off, v, hidden_dtype, h0);
                }
                ink_store_vec8(h_raw, mh0, v, h0, 0);
                ink_store_vec8(h_raw, mh1, v, h0, 0);
                ink_store_vec8(h_raw, mh2, v, h0, 0);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_h0 = fmaf(h0[k], h0[k], sq_h0);
            } else {
                float h0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float h1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float h2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int b = 0; b < n_blocks; ++b) {
                    float xv[8];
                    ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, v, blk_dtype, xv);
                    const float w0 = sh_w_scaled[0][b];
                    const float w1 = sh_w_scaled[1][b];
                    const float w2 = sh_w_scaled[2][b];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        h0[k] = fmaf(w0, xv[k], h0[k]);
                        h1[k] = fmaf(w1, xv[k], h1[k]);
                        h2[k] = fmaf(w2, xv[k], h2[k]);
                    }
                }
                float xv[8];
                ink_load_vec8(hidden, m_h_off, v, hidden_dtype, xv);
                const float w0 = sh_w_scaled[0][n_blocks];
                const float w1 = sh_w_scaled[1][n_blocks];
                const float w2 = sh_w_scaled[2][n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    h0[k] = fmaf(w0, xv[k], h0[k]);
                    h1[k] = fmaf(w1, xv[k], h1[k]);
                    h2[k] = fmaf(w2, xv[k], h2[k]);
                    sq_h0 = fmaf(h0[k], h0[k], sq_h0);
                    sq_h1 = fmaf(h1[k], h1[k], sq_h1);
                    sq_h2 = fmaf(h2[k], h2[k], sq_h2);
                }
                ink_store_vec8(h_raw, mh0, v, h0, 0);
                ink_store_vec8(h_raw, mh1, v, h1, 0);
                ink_store_vec8(h_raw, mh2, v, h2, 0);
            }
        }
    } else {
        for (int d = tid; d < H; d += kPrePostThreads) {
            if (shared_h) {
                float hv = 0.0f;
                if (has_attn_res) {
                    for (int b = 0; b < n_blocks; ++b) {
                        hv = fmaf(
                            sh_w_scaled[0][b],
                            ink_load_f32(block_states, m_blk_base + static_cast<int64_t>(b) * H + d, blk_dtype),
                            hv);
                    }
                    hv = fmaf(
                        sh_w_scaled[0][n_blocks],
                        ink_load_f32(hidden, m_h_off + d, hidden_dtype),
                        hv);
                } else {
                    hv = ink_load_f32(hidden, m_h_off + d, hidden_dtype);
                }
                h_raw[mh0 + d] = hv;
                h_raw[mh1 + d] = hv;
                h_raw[mh2 + d] = hv;
                sq_h0 = fmaf(hv, hv, sq_h0);
            } else {
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
                for (int b = 0; b < n_blocks; ++b) {
                    const float x = ink_load_f32(
                        block_states, m_blk_base + static_cast<int64_t>(b) * H + d, blk_dtype);
                    h0 = fmaf(sh_w_scaled[0][b], x, h0);
                    h1 = fmaf(sh_w_scaled[1][b], x, h1);
                    h2 = fmaf(sh_w_scaled[2][b], x, h2);
                }
                const float xc = ink_load_f32(hidden, m_h_off + d, hidden_dtype);
                h0 = fmaf(sh_w_scaled[0][n_blocks], xc, h0);
                h1 = fmaf(sh_w_scaled[1][n_blocks], xc, h1);
                h2 = fmaf(sh_w_scaled[2][n_blocks], xc, h2);
                h_raw[mh0 + d] = h0;
                h_raw[mh1 + d] = h1;
                h_raw[mh2 + d] = h2;
                sq_h0 = fmaf(h0, h0, sq_h0);
                sq_h1 = fmaf(h1, h1, sq_h1);
                sq_h2 = fmaf(h2, h2, sq_h2);
            }
        }
    }
    if (shared_h) {
        sq_h1 = sq_h0;
        sq_h2 = sq_h0;
    }

    float sq_m0 = 0.0f, sq_m1 = 0.0f, sq_m2 = 0.0f;
    if (can_vec_m) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float m0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_prev_blocks; ++b) {
                float xv[8];
                ink_load_vec8(prev_blocks, m_pblk_base + static_cast<int64_t>(b) * H, v, prev_blk_dtype, xv);
                const float w0 = sh_wp_scaled[0][b];
                const float w1 = sh_wp_scaled[1][b];
                const float w2 = sh_wp_scaled[2][b];
                const float w3 = sh_wp_scaled[3][b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    m0[k] = fmaf(w0, xv[k], m0[k]);
                    m1[k] = fmaf(w1, xv[k], m1[k]);
                    m2[k] = fmaf(w2, xv[k], m2[k]);
                    m3[k] = fmaf(w3, xv[k], m3[k]);
                }
            }
            float xv[8];
            ink_load_vec8(prev_hidden, m_h_off, v, prev_h_dtype, xv);
            const float w0 = sh_wp_scaled[0][n_prev_blocks];
            const float w1 = sh_wp_scaled[1][n_prev_blocks];
            const float w2 = sh_wp_scaled[2][n_prev_blocks];
            const float w3 = sh_wp_scaled[3][n_prev_blocks];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m0[k] = fmaf(w0, xv[k], m0[k]);
                m1[k] = fmaf(w1, xv[k], m1[k]);
                m2[k] = fmaf(w2, xv[k], m2[k]);
                m3[k] = fmaf(w3, xv[k], m3[k]);
                sq_m0 = fmaf(m0[k], m0[k], sq_m0);
                sq_m1 = fmaf(m1[k], m1[k], sq_m1);
                sq_m2 = fmaf(m2[k], m2[k], sq_m2);
            }
            ink_store_vec8(msg_raw, mh0, v, m0, 0);
            ink_store_vec8(msg_raw, mh1, v, m1, 0);
            ink_store_vec8(msg_raw, mh2, v, m2, 0);
            if (out_mlp_msg != nullptr) {
                ink_store_vec8(out_mlp_msg, m_h_off, v, m3, 0);
            }
        }
    } else {
        for (int d = tid; d < H; d += kPrePostThreads) {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            for (int b = 0; b < n_prev_blocks; ++b) {
                const float x = ink_load_f32(
                    prev_blocks, m_pblk_base + static_cast<int64_t>(b) * H + d, prev_blk_dtype);
                m0 = fmaf(sh_wp_scaled[0][b], x, m0);
                m1 = fmaf(sh_wp_scaled[1][b], x, m1);
                m2 = fmaf(sh_wp_scaled[2][b], x, m2);
                m3 = fmaf(sh_wp_scaled[3][b], x, m3);
            }
            const float xc = ink_load_f32(prev_hidden, m_h_off + d, prev_h_dtype);
            m0 = fmaf(sh_wp_scaled[0][n_prev_blocks], xc, m0);
            m1 = fmaf(sh_wp_scaled[1][n_prev_blocks], xc, m1);
            m2 = fmaf(sh_wp_scaled[2][n_prev_blocks], xc, m2);
            m3 = fmaf(sh_wp_scaled[3][n_prev_blocks], xc, m3);
            msg_raw[mh0 + d] = m0;
            msg_raw[mh1 + d] = m1;
            msg_raw[mh2 + d] = m2;
            if (out_mlp_msg != nullptr) {
                out_mlp_msg[m_h_off + d] = m3;
            }
            sq_m0 = fmaf(m0, m0, sq_m0);
            sq_m1 = fmaf(m1, m1, sq_m1);
            sq_m2 = fmaf(m2, m2, sq_m2);
        }
    }

    const float sq_vals[6] = {sq_h0, sq_h1, sq_h2, sq_m0, sq_m1, sq_m2};
    float sq_tots[6];
    ink_block_sum_k<6>(sq_vals, sq_tots, sh_red_warp, sh_red_out, tid);

    float inv_rms_h[3];
    float inv_rms_m[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        inv_rms_h[g] = rsqrtf(sq_tots[g] * inv_H + eps);
        inv_rms_m[g] = rsqrtf(sq_tots[3 + g] * inv_H + eps);
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int64_t mg = static_cast<int64_t>(m) * 3 + g;
        const int64_t base_h = mg * H;
        const int64_t cat_idx = cat_branch_major ? (static_cast<int64_t>(g) * M + m) : mg;
        const int64_t base_2h = cat_idx * (2 * H);
        const float ih = inv_rms_h[g];
        const float im = inv_rms_m[g];
        if (can_vec_cat) {
            for (int v = tid; v < h8; v += kPrePostThreads) {
                float hv[8], mv[8];
                ink_load_vec8(h_raw, base_h, v, 0, hv);
                ink_load_vec8(msg_raw, base_h, v, 0, mv);
                if (msg_down_dtype == 2) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        hv[k] *= ih;
                        mv[k] *= im;
                    }
                    ink_store_vec8(norm_cat_bf16, base_2h, v, hv, 2);
                    ink_store_vec8(norm_cat_bf16, base_2h + H, v, mv, 2);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        hv[k] = ink_round_dtype(hv[k] * ih, msg_down_dtype);
                        mv[k] = ink_round_dtype(mv[k] * im, msg_down_dtype);
                    }
                    ink_store_vec8(norm_cat_f32, base_2h, v, hv, 0);
                    ink_store_vec8(norm_cat_f32, base_2h + H, v, mv, 0);
                }
            }
        } else {
            for (int d = tid; d < H; d += kPrePostThreads) {
                const float hv = h_raw[base_h + d];
                const float mv = msg_raw[base_h + d];
                if (msg_down_dtype == 2) {
                    norm_cat_bf16[base_2h + d] = __float2bfloat16(hv * ih);
                    norm_cat_bf16[base_2h + H + d] = __float2bfloat16(mv * im);
                } else {
                    norm_cat_f32[base_2h + d] = ink_round_dtype(hv * ih, msg_down_dtype);
                    norm_cat_f32[base_2h + H + d] = ink_round_dtype(mv * im, msg_down_dtype);
                }
            }
        }
    }
}

// Multi-CTA MessageGate Stage 1 (post-attn): sconv + block boundary + mlp BlockAttnRes -> scratch buffers.
__global__ void __launch_bounds__(kPrePostThreads, 2)
inkling_post_attn_msg_stage1_kernel(
    const void* __restrict__ attn_out,
    int attn_dtype,
    const void* __restrict__ block_residual,
    int res_in_dtype,
    void* __restrict__ block_states,
    int blk_dtype,
    int blk_cap,
    int n_blocks,
    const float* __restrict__ sconv_w,
    void* __restrict__ conv_buf,
    int conv_dtype,
    const void* __restrict__ slot_ids,
    const void* __restrict__ pos_ids,
    bool is_slot_i64,
    bool is_pos_i64,
    const void* __restrict__ mlp_res_q,
    int mlp_q_dtype,
    bool is_block_boundary,
    bool write_conv_inline,
    bool slots_grouped,
    const void* __restrict__ mlp_msg,
    int mlp_msg_dtype,
    int mlp_down_dtype,
    float eps,
    float* __restrict__ out_residual,
    float* __restrict__ h_raw,
    float* __restrict__ msg_raw,
    __nv_bfloat16* __restrict__ norm_cat_bf16,
    float* __restrict__ norm_cat_f32,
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
    float* s_msg = dyn_smem + H;

    __shared__ float sh_multi[2][2][kPrePostWarps];
    __shared__ float sh_blk_warp[8][2][kPrePostWarps];
    __shared__ float sh_red_warp[2][kPrePostWarps];
    __shared__ float sh_red_out[2];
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
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m, pos_m - l, slots_grouped);
        }
    }
    __syncthreads();

    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;
    const int h8 = H >> 3;
    const bool can_vec_sconv =
        ((H & 7) == 0) &&
        ink_is_aligned16(attn_out) &&
        ink_is_aligned16(conv_buf) &&
        ink_is_aligned16(block_residual) &&
        ink_is_aligned16(block_states) &&
        ink_is_aligned16(out_residual);

    if (can_vec_sconv) {
        const int64_t ring_cur_off =
            (write_conv_inline && pos_m >= 0)
                ? ((slot_m * static_cast<int64_t>(conv_cap) + (pos_m % static_cast<int64_t>(conv_cap))) * H)
                : 0;
        const bool fast_k4 = (K_conv == 4 && ink_is_aligned16(sconv_w));
        for (int v = tid; v < h8; v += kPrePostThreads) {
            const int d0 = v << 3;
            float x0[8], br[8], acc[8];
            ink_load_vec8(attn_out, m_h_off, v, attn_dtype, x0);
            ink_load_vec8(block_residual, m_h_off, v, res_in_dtype, br);
            if (fast_k4) {
                float xl1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float xl2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float xl3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                auto load_lag = [&](int l, float dst[8]) {
                    const int st = sh_src_tok[l];
                    if (st >= 0) {
                        ink_load_vec8(attn_out, static_cast<int64_t>(st) * H, v, attn_dtype, dst);
                    } else if (st == -1) {
                        const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                        ink_load_vec8(
                            conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H, v, conv_dtype, dst);
                    }
                };
                load_lag(1, xl1);
                load_lag(2, xl2);
                load_lag(3, xl3);
                const float4* sw4 = reinterpret_cast<const float4*>(sconv_w);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 w = sw4[d0 + k];
                    float a = w.x * x0[k];
                    a = fmaf(w.y, xl1[k], a);
                    a = fmaf(w.z, xl2[k], a);
                    a = fmaf(w.w, xl3[k], a);
                    acc[k] = a;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] = sconv_w[static_cast<int64_t>(d0 + k) * K_conv + 0] * x0[k];
                }
                for (int l = 1; l < K_conv; ++l) {
                    const int st = sh_src_tok[l];
                    if (st >= 0) {
                        float xl[8];
                        ink_load_vec8(attn_out, static_cast<int64_t>(st) * H, v, attn_dtype, xl);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[k] = fmaf(sconv_w[static_cast<int64_t>(d0 + k) * K_conv + l], xl[k], acc[k]);
                        }
                    } else if (st == -1) {
                        const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                        float xl[8];
                        ink_load_vec8(
                            conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H, v, conv_dtype, xl);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[k] = fmaf(sconv_w[static_cast<int64_t>(d0 + k) * K_conv + l], xl[k], acc[k]);
                        }
                    }
                }
            }
            if (write_conv_inline && pos_m >= 0) {
                ink_store_vec8(conv_buf, ring_cur_off, v, x0, conv_dtype);
            }
            if (is_block_boundary && blk_cap > n_blocks) {
                ink_store_vec8(block_states, m_blk_base + static_cast<int64_t>(n_blocks) * H, v, br, blk_dtype);
            }
            float h_mid[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float conv_val = ink_round_dtype((acc[k] + x0[k]) * conv_out_scale, attn_dtype);
                h_mid[k] = is_block_boundary ? conv_val : (br[k] + conv_val);
            }
            ink_store_vec8(out_residual, m_h_off, v, h_mid, 0);
            ink_store_vec8(s_h, 0, v, h_mid, 0);
        }
    } else {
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
                    xl = ink_load_f32(
                        conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H + d, conv_dtype);
                }
                acc = fmaf(sconv_w[static_cast<int64_t>(d) * K_conv + l], xl, acc);
            }
            const float conv_val = ink_round_dtype((acc + x0) * conv_out_scale, attn_dtype);
            if (write_conv_inline && pos_m >= 0) {
                const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
                ink_store_f32(
                    conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * H + d, x0, conv_dtype);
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
    }
    __syncthreads();

    const int n_total = n_blocks + (is_block_boundary ? 2 : 1);
    const bool can_vec_ar =
        ((H & 7) == 0) &&
        ink_is_aligned16(block_residual) &&
        (n_blocks == 0 || ink_is_aligned16(block_states)) &&
        ink_is_aligned16(mlp_res_q);

    if (can_vec_ar && n_total <= 8) {
        float sq_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dt_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float qv[8];
            ink_load_vec8(mlp_res_q, 0, v, mlp_q_dtype, qv);
            for (int b = 0; b < n_total; ++b) {
                const bool is_h_mid = (b == n_total - 1);
                const bool is_boundary_blk = (is_block_boundary && b == n_blocks);
                const int64_t b_off = is_h_mid
                    ? 0
                    : (is_boundary_blk ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H));
                const void* src_ptr = is_h_mid
                    ? static_cast<const void*>(s_h)
                    : (is_boundary_blk ? block_residual : static_cast<const void*>(block_states));
                const int src_dt = is_h_mid ? 0 : (is_boundary_blk ? res_in_dtype : blk_dtype);
                float xv[8];
                ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                float s_acc = sq_b[b], d_acc = dt_b[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_acc = fmaf(xv[k], xv[k], s_acc);
                    d_acc = fmaf(xv[k], qv[k], d_acc);
                }
                sq_b[b] = s_acc;
                dt_b[b] = d_acc;
            }
        }
        for (int b = 0; b < n_total; ++b) {
            const float ws = ink_warp_sum(sq_b[b]);
            const float wd = ink_warp_sum(dt_b[b]);
            if (lane == 0) {
                sh_blk_warp[b][0][warp_id] = ws;
                sh_blk_warp[b][1][warp_id] = wd;
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            for (int b = 0; b < n_total; ++b) {
                const float ts = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][0][lane] : 0.0f);
                const float td = ink_warp_sum((lane < kPrePostWarps) ? sh_blk_warp[b][1][lane] : 0.0f);
                if (lane == 0) {
                    const float inv_rms = rsqrtf(ts * inv_H + eps);
                    sh_inv_rms[b] = inv_rms;
                    sh_scores[b] = td * inv_rms * inv_sqrt_H;
                }
            }
        }
    } else {
        for (int b = 0; b < n_total; ++b) {
            float sq = 0.0f;
            float dot = 0.0f;
            const bool is_h_mid = (b == n_total - 1);
            const bool is_boundary_blk = (is_block_boundary && b == n_blocks);
            const int64_t b_off = is_h_mid
                ? 0
                : (is_boundary_blk ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H));
            const void* src_ptr = is_h_mid
                ? static_cast<const void*>(s_h)
                : (is_boundary_blk ? block_residual : static_cast<const void*>(block_states));
            const int src_dt = is_h_mid ? 0 : (is_boundary_blk ? res_in_dtype : blk_dtype);
            if (can_vec_ar) {
                for (int v = tid; v < h8; v += kPrePostThreads) {
                    float xv[8], qv[8];
                    ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                    ink_load_vec8(mlp_res_q, 0, v, mlp_q_dtype, qv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sq = fmaf(xv[k], xv[k], sq);
                        dot = fmaf(xv[k], qv[k], dot);
                    }
                }
            } else {
                for (int d = tid; d < H; d += kPrePostThreads) {
                    const float x = ink_load_f32(src_ptr, b_off + d, src_dt);
                    sq = fmaf(x, x, sq);
                    dot = fmaf(x, ink_load_f32(mlp_res_q, d, mlp_q_dtype), dot);
                }
            }
            const float vals[2] = {sq, dot};
            float tots[2];
            ink_block_sum_to_t0_k<2>(vals, tots, sh_multi[b & 1], tid);
            if (tid == 0) {
                const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                sh_inv_rms[b] = inv_rms;
                sh_scores[b] = tots[1] * inv_rms * inv_sqrt_H;
            }
        }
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

    const int64_t base_2h = static_cast<int64_t>(m) * (2 * H);
    const bool can_vec_hm =
        ((H & 7) == 0) &&
        ink_is_aligned16(block_residual) &&
        (n_blocks == 0 || ink_is_aligned16(block_states)) &&
        ink_is_aligned16(mlp_msg) &&
        ink_is_aligned16(h_raw) &&
        ink_is_aligned16(msg_raw);
    const bool can_vec_cat =
        ((H & 7) == 0) &&
        ((mlp_down_dtype == 2) ? ink_is_aligned16(norm_cat_bf16) : ink_is_aligned16(norm_cat_f32));

    // Fast single-pass register-resident path for H <= 2304 (h8 <= kPrePostThreads = 288).
    if (can_vec_hm && can_vec_cat && h8 <= kPrePostThreads) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float mv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sq_h = 0.0f;
        float sq_m = 0.0f;
        if (tid < h8) {
            for (int b = 0; b < n_blocks; ++b) {
                float xv[8];
                ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, tid, blk_dtype, xv);
                const float wb = sh_w_scaled[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, xv[k], acc[k]);
            }
            if (is_block_boundary) {
                float br[8];
                ink_load_vec8(block_residual, m_h_off, tid, res_in_dtype, br);
                const float wb = sh_w_scaled[n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, br[k], acc[k]);
            }
            float hm[8];
            ink_load_vec8(s_h, 0, tid, 0, hm);
            ink_load_vec8(mlp_msg, m_h_off, tid, mlp_msg_dtype, mv);
            const float wc = sh_w_scaled[n_total - 1];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(wc, hm[k], acc[k]);
                sq_h = fmaf(acc[k], acc[k], sq_h);
                sq_m = fmaf(mv[k], mv[k], sq_m);
            }
            ink_store_vec8(h_raw, m_h_off, tid, acc, 0);
            ink_store_vec8(msg_raw, m_h_off, tid, mv, 0);
        }
        const float sq_vals[2] = {sq_h, sq_m};
        float sq_tots[2];
        ink_block_sum_k<2>(sq_vals, sq_tots, sh_red_warp, sh_red_out, tid);
        if (tid < h8) {
            const float inv_rms_h = rsqrtf(sq_tots[0] * inv_H + eps);
            const float inv_rms_m = rsqrtf(sq_tots[1] * inv_H + eps);
            if (mlp_down_dtype == 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] *= inv_rms_h;
                    mv[k] *= inv_rms_m;
                }
                ink_store_vec8(norm_cat_bf16, base_2h, tid, acc, 2);
                ink_store_vec8(norm_cat_bf16, base_2h + H, tid, mv, 2);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] = ink_round_dtype(acc[k] * inv_rms_h, mlp_down_dtype);
                    mv[k] = ink_round_dtype(mv[k] * inv_rms_m, mlp_down_dtype);
                }
                ink_store_vec8(norm_cat_f32, base_2h, tid, acc, 0);
                ink_store_vec8(norm_cat_f32, base_2h + H, tid, mv, 0);
            }
        }
        return;
    }

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    if (can_vec_hm) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_blocks; ++b) {
                float xv[8];
                ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, v, blk_dtype, xv);
                const float wb = sh_w_scaled[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, xv[k], acc[k]);
            }
            if (is_block_boundary) {
                float br[8];
                ink_load_vec8(block_residual, m_h_off, v, res_in_dtype, br);
                const float wb = sh_w_scaled[n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, br[k], acc[k]);
            }
            float hm[8], mv[8];
            ink_load_vec8(s_h, 0, v, 0, hm);
            ink_load_vec8(mlp_msg, m_h_off, v, mlp_msg_dtype, mv);
            const float wc = sh_w_scaled[n_total - 1];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(wc, hm[k], acc[k]);
                sq_h = fmaf(acc[k], acc[k], sq_h);
                sq_m = fmaf(mv[k], mv[k], sq_m);
            }
            ink_store_vec8(s_h, 0, v, acc, 0);
            ink_store_vec8(s_msg, 0, v, mv, 0);
            ink_store_vec8(h_raw, m_h_off, v, acc, 0);
            ink_store_vec8(msg_raw, m_h_off, v, mv, 0);
        }
    } else {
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
            h_raw[m_h_off + d] = acc;
            sq_h = fmaf(acc, acc, sq_h);

            const float mv = ink_load_f32(mlp_msg, m_h_off + d, mlp_msg_dtype);
            s_msg[d] = mv;
            msg_raw[m_h_off + d] = mv;
            sq_m = fmaf(mv, mv, sq_m);
        }
    }

    const float sq_vals[2] = {sq_h, sq_m};
    float sq_tots[2];
    ink_block_sum_k<2>(sq_vals, sq_tots, sh_red_warp, sh_red_out, tid);
    const float inv_rms_h = rsqrtf(sq_tots[0] * inv_H + eps);
    const float inv_rms_m = rsqrtf(sq_tots[1] * inv_H + eps);

    if (can_vec_cat) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float hv[8], mv[8];
            ink_load_vec8(s_h, 0, v, 0, hv);
            ink_load_vec8(s_msg, 0, v, 0, mv);
            if (mlp_down_dtype == 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hv[k] *= inv_rms_h;
                    mv[k] *= inv_rms_m;
                }
                ink_store_vec8(norm_cat_bf16, base_2h, v, hv, 2);
                ink_store_vec8(norm_cat_bf16, base_2h + H, v, mv, 2);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hv[k] = ink_round_dtype(hv[k] * inv_rms_h, mlp_down_dtype);
                    mv[k] = ink_round_dtype(mv[k] * inv_rms_m, mlp_down_dtype);
                }
                ink_store_vec8(norm_cat_f32, base_2h, v, hv, 0);
                ink_store_vec8(norm_cat_f32, base_2h + H, v, mv, 0);
            }
        }
    } else {
        for (int d = tid; d < H; d += kPrePostThreads) {
            const float hv = s_h[d];
            const float mv = s_msg[d];
            if (mlp_down_dtype == 2) {
                norm_cat_bf16[base_2h + d] = __float2bfloat16(hv * inv_rms_h);
                norm_cat_bf16[base_2h + H + d] = __float2bfloat16(mv * inv_rms_m);
            } else {
                norm_cat_f32[base_2h + d] = ink_round_dtype(hv * inv_rms_h, mlp_down_dtype);
                norm_cat_f32[base_2h + H + d] = ink_round_dtype(mv * inv_rms_m, mlp_down_dtype);
            }
        }
    }
}

// Multi-CTA MessageGate Stage 2: down projection across all SMs with vectorized loads.
__global__ void __launch_bounds__(kMsgDownThreads, 4)
inkling_msg_gate_down_kernel(
    const __nv_bfloat16* __restrict__ norm_cat_bf16,
    const float* __restrict__ norm_cat_f32,
    const void* __restrict__ down_w,
    int down_dtype,
    float* __restrict__ down_partial,
    int M,
    int n_g,
    int gate_rank,
    int H,
    int split_k) {
    const int r = static_cast<int>(blockIdx.x);
    const int gy = static_cast<int>(blockIdx.y);
    const int g = gy / split_k;
    const int sk = gy % split_k;
    const int m = static_cast<int>(blockIdx.z);
    if (r >= gate_rank || g >= n_g || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int mg = m * n_g + g;
    const int L = 2 * H;
    const int64_t w_off = (static_cast<int64_t>(g) * gate_rank + r) * L;
    const int64_t x_off = static_cast<int64_t>(mg) * L;

    float acc = 0.0f;
    const bool bf16_vec =
        (down_dtype == 2) &&
        ((L & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(down_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(norm_cat_bf16) & 15u) == 0u);
    const bool f32_vec =
        (down_dtype == 0) &&
        ((L & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(down_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(norm_cat_f32) & 15u) == 0u);

    if (bf16_vec) {
        const int n_vec = L >> 3;
        const int chunk = (n_vec + split_k - 1) / split_k;
        const int v0 = sk * chunk;
        const int v1 = (v0 + chunk < n_vec) ? (v0 + chunk) : n_vec;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(down_w) + w_off);
        const uint4* x_u4 = reinterpret_cast<const uint4*>(norm_cat_bf16 + x_off);
        for (int v = v0 + tid; v < v1; v += kMsgDownThreads) {
            const uint4 wv = ink_ldg_noalloc_u4(w_u4 + v);
            const uint4 xv = x_u4[v];
            acc = ink_bf16x2_dot_f32(wv.x, xv.x, acc);
            acc = ink_bf16x2_dot_f32(wv.y, xv.y, acc);
            acc = ink_bf16x2_dot_f32(wv.z, xv.z, acc);
            acc = ink_bf16x2_dot_f32(wv.w, xv.w, acc);
        }
    } else if (f32_vec) {
        const int n_vec = L >> 2;
        const int chunk = (n_vec + split_k - 1) / split_k;
        const int v0 = sk * chunk;
        const int v1 = (v0 + chunk < n_vec) ? (v0 + chunk) : n_vec;
        const float4* w_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(down_w) + w_off);
        const float4* x_f4 = reinterpret_cast<const float4*>(norm_cat_f32 + x_off);
        for (int v = v0 + tid; v < v1; v += kMsgDownThreads) {
            const float4 wv = w_f4[v];
            const float4 xv = x_f4[v];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        const int chunk = (L + split_k - 1) / split_k;
        const int i0 = sk * chunk;
        const int i1 = (i0 + chunk < L) ? (i0 + chunk) : L;
        for (int i = i0 + tid; i < i1; i += kMsgDownThreads) {
            const float xv = (down_dtype == 2)
                ? __bfloat162float(norm_cat_bf16[x_off + i])
                : norm_cat_f32[x_off + i];
            acc = fmaf(xv, ink_load_f32(down_w, w_off + i, down_dtype), acc);
        }
    }

    __shared__ float sh_warp[kMsgDownWarps];
    acc = ink_warp_sum(acc);
    if ((tid & 31) == 0) {
        sh_warp[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kMsgDownWarps; ++w) {
            total += sh_warp[w];
        }
        down_partial[(static_cast<int64_t>(mg) * split_k + sk) * gate_rank + r] = total;
    }
}

// Multi-CTA MessageGate Stage 3: forget/gain up-projection + gating (8 threads/row, 32 rows/CTA).
__global__ void __launch_bounds__(kMsgUpThreads, 4)
inkling_msg_gate_up_kernel(
    const float* __restrict__ down_partial,
    const float* __restrict__ h_raw,
    const float* __restrict__ msg_raw,
    const void* __restrict__ forget_w,
    int forget_dtype,
    const void* __restrict__ gain_w,
    int gain_dtype,
    float* __restrict__ gated,
    int M,
    int n_g,
    int gate_rank,
    int H,
    int split_k) {
    const int g = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.z);
    if (g >= n_g || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int mg = m * n_g + g;

    extern __shared__ float sh_down[];
    for (int r = tid; r < gate_rank; r += kMsgUpThreads) {
        float sum = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            sum += down_partial[(static_cast<int64_t>(mg) * split_k + sk) * gate_rank + r];
        }
        sh_down[r] = sum;
    }
    __syncthreads();

    const int d = static_cast<int>(blockIdx.x) * kMsgUpRowsPerCta + (tid >> 3);
    const int lane_in_row = tid & 7;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    if (d < H) {
        const int64_t row_off = (static_cast<int64_t>(g) * H + d) * gate_rank;
        const bool bf16_vec =
            (forget_dtype == 2 && gain_dtype == 2) &&
            ((gate_rank & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(forget_w) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(gain_w) & 15u) == 0u);
        const bool f32_vec =
            (forget_dtype == 0 && gain_dtype == 0) &&
            ((gate_rank & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(forget_w) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(gain_w) & 15u) == 0u);

        if (bf16_vec) {
            const int r8 = gate_rank >> 3;
            const uint4* fw_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(forget_w) + row_off);
            const uint4* gw_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(gain_w) + row_off);
            const float4* d_f4 = reinterpret_cast<const float4*>(sh_down);
            for (int idx = lane_in_row; idx < r8; idx += 8) {
                const uint4 fw = ink_ldg_noalloc_u4(fw_u4 + idx);
                const uint4 gw = ink_ldg_noalloc_u4(gw_u4 + idx);
                const float4 d0 = d_f4[idx * 2 + 0];
                const float4 d1 = d_f4[idx * 2 + 1];
                const float2 f0 = ink_bf16x2_to_f2(fw.x);
                const float2 f1 = ink_bf16x2_to_f2(fw.y);
                const float2 f2 = ink_bf16x2_to_f2(fw.z);
                const float2 f3 = ink_bf16x2_to_f2(fw.w);
                f_acc = fmaf(d0.x, f0.x, f_acc);
                f_acc = fmaf(d0.y, f0.y, f_acc);
                f_acc = fmaf(d0.z, f1.x, f_acc);
                f_acc = fmaf(d0.w, f1.y, f_acc);
                f_acc = fmaf(d1.x, f2.x, f_acc);
                f_acc = fmaf(d1.y, f2.y, f_acc);
                f_acc = fmaf(d1.z, f3.x, f_acc);
                f_acc = fmaf(d1.w, f3.y, f_acc);
                const float2 g0 = ink_bf16x2_to_f2(gw.x);
                const float2 g1 = ink_bf16x2_to_f2(gw.y);
                const float2 g2 = ink_bf16x2_to_f2(gw.z);
                const float2 g3 = ink_bf16x2_to_f2(gw.w);
                g_acc = fmaf(d0.x, g0.x, g_acc);
                g_acc = fmaf(d0.y, g0.y, g_acc);
                g_acc = fmaf(d0.z, g1.x, g_acc);
                g_acc = fmaf(d0.w, g1.y, g_acc);
                g_acc = fmaf(d1.x, g2.x, g_acc);
                g_acc = fmaf(d1.y, g2.y, g_acc);
                g_acc = fmaf(d1.z, g3.x, g_acc);
                g_acc = fmaf(d1.w, g3.y, g_acc);
            }
        } else if (f32_vec) {
            const int r4 = gate_rank >> 2;
            const float4* fw_f4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(forget_w) + row_off);
            const float4* gw_f4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(gain_w) + row_off);
            const float4* d_f4 = reinterpret_cast<const float4*>(sh_down);
            for (int idx = lane_in_row; idx < r4; idx += 8) {
                const float4 fw = fw_f4[idx];
                const float4 gw = gw_f4[idx];
                const float4 dv = d_f4[idx];
                f_acc = fmaf(dv.x, fw.x, f_acc);
                f_acc = fmaf(dv.y, fw.y, f_acc);
                f_acc = fmaf(dv.z, fw.z, f_acc);
                f_acc = fmaf(dv.w, fw.w, f_acc);
                g_acc = fmaf(dv.x, gw.x, g_acc);
                g_acc = fmaf(dv.y, gw.y, g_acc);
                g_acc = fmaf(dv.z, gw.z, g_acc);
                g_acc = fmaf(dv.w, gw.w, g_acc);
            }
        } else {
            for (int r = lane_in_row; r < gate_rank; r += 8) {
                const float dr = sh_down[r];
                f_acc = fmaf(dr, ink_load_f32(forget_w, row_off + r, forget_dtype), f_acc);
                g_acc = fmaf(dr, ink_load_f32(gain_w, row_off + r, gain_dtype), g_acc);
            }
        }
    }

    // All warp lanes participate in the 8-lane sub-warp reduction.
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 1);
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 1);

    if (d < H && lane_in_row == 0) {
        const int64_t idx = static_cast<int64_t>(mg) * H + d;
        gated[idx] = (1.0f - tanhf(f_acc)) * h_raw[idx] + tanhf(g_acc) * msg_raw[idx];
    }
}

// Multi-CTA MessageGate Stage 4: vectorized RMSNorm write to out_q/out_k/out_v or out_mlp_in.
__global__ void __launch_bounds__(kPrePostThreads, 4)
inkling_msg_gate_rmsnorm_kernel(
    const float* __restrict__ gated,
    const void* __restrict__ nw0,
    int ndt0,
    const void* __restrict__ nw1,
    int ndt1,
    const void* __restrict__ nw2,
    int ndt2,
    void* __restrict__ out0,
    void* __restrict__ out1,
    void* __restrict__ out2,
    int out_dtype,
    float eps,
    int M,
    int n_g,
    int H) {
    const int g = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (g >= n_g || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int mg = m * n_g + g;
    const float* __restrict__ g_row = gated + static_cast<int64_t>(mg) * H;
    const void* nw = (g == 0) ? nw0 : ((g == 1) ? nw1 : nw2);
    const int ndt = (g == 0) ? ndt0 : ((g == 1) ? ndt1 : ndt2);
    void* dst = (g == 0) ? out0 : ((g == 1) ? out1 : out2);
    const int64_t m_h_off = static_cast<int64_t>(m) * H;

    __shared__ float sh_red_warp[1][kPrePostWarps];
    __shared__ float sh_red_out[1];

    const bool can_vec =
        ((H & 7) == 0) &&
        ink_is_aligned16(g_row) &&
        ink_is_aligned16(nw) &&
        ink_is_aligned16(dst);

    if (can_vec && H <= (2 * kPrePostThreads * 8)) {
        const int h8 = H >> 3;
        float g0[8], g1[8];
        float sq = 0.0f;
        const bool has0 = (tid < h8);
        const bool has1 = (tid + kPrePostThreads < h8);
        if (has0) {
            ink_load_vec8(g_row, 0, tid, 0, g0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(g0[k], g0[k], sq);
        }
        if (has1) {
            ink_load_vec8(g_row, 0, tid + kPrePostThreads, 0, g1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(g1[k], g1[k], sq);
        }
        const float sq_in[1] = {sq};
        float sq_tot[1];
        ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
        const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);

        if (has0) {
            float w0[8];
            ink_load_vec8(nw, 0, tid, ndt, w0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) g0[k] = g0[k] * inv_rms * w0[k];
            ink_store_vec8(dst, m_h_off, tid, g0, out_dtype);
        }
        if (has1) {
            float w1[8];
            ink_load_vec8(nw, 0, tid + kPrePostThreads, ndt, w1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) g1[k] = g1[k] * inv_rms * w1[k];
            ink_store_vec8(dst, m_h_off, tid + kPrePostThreads, g1, out_dtype);
        }
        return;
    }

    if (can_vec) {
        const int h8 = H >> 3;
        float sq = 0.0f;
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float gv[8];
            ink_load_vec8(g_row, 0, v, 0, gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(gv[k], gv[k], sq);
        }
        const float sq_in[1] = {sq};
        float sq_tot[1];
        ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
        const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float gv[8], wv[8];
            ink_load_vec8(g_row, 0, v, 0, gv);
            ink_load_vec8(nw, 0, v, ndt, wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) gv[k] = gv[k] * inv_rms * wv[k];
            ink_store_vec8(dst, m_h_off, v, gv, out_dtype);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float v = g_row[d];
        sq = fmaf(v, v, sq);
    }
    const float sq_in[1] = {sq};
    float sq_tot[1];
    ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
    const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float val = g_row[d] * inv_rms * ink_load_f32(nw, d, ndt);
        ink_store_f32(dst, m_h_off + d, val, out_dtype);
    }
}

// Single-launch fused MessageGate for M in [1..8]: combines down projection, forget/gain
// up-projection + tanh gating, and weighted RMSNorm into one kernel with shared weight
// reads across M=1..8 and identical FP32 accumulation order for bit-exact M=1..8 parity.
template <int M_STATIC>
__global__ void __launch_bounds__(kMsgFusedThreads, 2)
inkling_msg_gate_fused_small_m_kernel(
    const __nv_bfloat16* __restrict__ norm_cat_bf16,
    const float* __restrict__ norm_cat_f32,
    const float* __restrict__ h_raw,
    const float* __restrict__ msg_raw,
    const void* __restrict__ down_w,
    int down_dtype,
    const void* __restrict__ forget_w,
    int forget_dtype,
    const void* __restrict__ gain_w,
    int gain_dtype,
    const void* __restrict__ nw0,
    int ndt0,
    const void* __restrict__ nw1,
    int ndt1,
    const void* __restrict__ nw2,
    int ndt2,
    void* __restrict__ out0,
    void* __restrict__ out1,
    void* __restrict__ out2,
    int out_dtype,
    float* __restrict__ down_buf,
    float* __restrict__ gated_global,
    float* __restrict__ sq_partial,
    int32_t* __restrict__ bar1,
    int32_t* __restrict__ bar2,
    float eps,
    int n_g,
    int gate_rank,
    int H) {
    const int cta_id = static_cast<int>(blockIdx.x);
    const int k_ctas = static_cast<int>(gridDim.x);
    const int g = static_cast<int>(blockIdx.y);
    if (g >= n_g) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int L = 2 * H;

    __shared__ alignas(16) float sh_down[M_STATIC][kMsgFusedMaxRank];
    __shared__ float sh_warp[M_STATIC][kMsgFusedWarps];
    __shared__ float sh_inv_rms[M_STATIC];
    __shared__ float sh_gated_buf[kMsgFusedMaxSmemGated];

    // Phase 1: Down projection across K_CTAS cooperating CTAs for gate g.
    const bool down_bf16_vec =
        (down_dtype == 2) &&
        ((L & 7) == 0) &&
        ink_is_aligned16(down_w) &&
        ink_is_aligned16(norm_cat_bf16);
    const bool down_f32_vec =
        (down_dtype == 0) &&
        ((L & 3) == 0) &&
        ink_is_aligned16(down_w) &&
        ink_is_aligned16(norm_cat_f32);

    for (int r = cta_id; r < gate_rank; r += k_ctas) {
        const int64_t w_off = (static_cast<int64_t>(g) * gate_rank + r) * L;
        float acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            acc[m] = 0.0f;
        }
        if (down_bf16_vec) {
            const int l8 = L >> 3;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(down_w) + w_off);
            const uint4* x_base = reinterpret_cast<const uint4*>(norm_cat_bf16);
            for (int v = tid; v < l8; v += kMsgFusedThreads) {
                const uint4 wv = ink_ldg_noalloc_u4(w_u4 + v);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int mg = m * n_g + g;
                    const uint4 xv = x_base[static_cast<int64_t>(mg) * l8 + v];
                    acc[m] = ink_bf16x2_dot_f32(wv.x, xv.x, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.y, xv.y, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.z, xv.z, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.w, xv.w, acc[m]);
                }
            }
        } else if (down_f32_vec) {
            const int l4 = L >> 2;
            const float4* w_f4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(down_w) + w_off);
            const float4* x_base = reinterpret_cast<const float4*>(norm_cat_f32);
            for (int v = tid; v < l4; v += kMsgFusedThreads) {
                const float4 wv = w_f4[v];
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int mg = m * n_g + g;
                    const float4 xv = x_base[static_cast<int64_t>(mg) * l4 + v];
                    acc[m] = fmaf(wv.x, xv.x, acc[m]);
                    acc[m] = fmaf(wv.y, xv.y, acc[m]);
                    acc[m] = fmaf(wv.z, xv.z, acc[m]);
                    acc[m] = fmaf(wv.w, xv.w, acc[m]);
                }
            }
        } else {
            for (int i = tid; i < L; i += kMsgFusedThreads) {
                const float wv = ink_load_f32(down_w, w_off + i, down_dtype);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int64_t x_off = static_cast<int64_t>(m * n_g + g) * L + i;
                    const float xv = (down_dtype == 2)
                        ? __bfloat162float(norm_cat_bf16[x_off])
                        : norm_cat_f32[x_off];
                    acc[m] = fmaf(xv, wv, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const float ws = ink_warp_sum(acc[m]);
            if (lane == 0) {
                sh_warp[m][warp_id] = ws;
            }
        }
        __syncthreads();
        if (tid < M_STATIC) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < kMsgFusedWarps; ++w) {
                tot += sh_warp[tid][w];
            }
            const int mg = tid * n_g + g;
            down_buf[static_cast<int64_t>(mg) * gate_rank + r] = tot;
        }
        __syncthreads();
    }

    // Barrier 1: all K_CTAS CTAs finish down_buf writes; CTA 0 resets bar2[g] to 0.
    if (cta_id == 0 && tid == 0) {
        atomicExch(&bar2[g], 0);
    }
    __threadfence();
    if (tid == 0) {
        atomicAdd(&bar1[g], 1);
        while (ink_ld_acquire_gpu_s32(&bar1[g]) < k_ctas) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(32);
#endif
        }
    }
    __syncthreads();

    // Load full down[0..M_STATIC-1][0..gate_rank-1] into shared memory.
    const int tot_dr = M_STATIC * gate_rank;
    for (int idx = tid; idx < tot_dr; idx += kMsgFusedThreads) {
        const int m = idx / gate_rank;
        const int r = idx - m * gate_rank;
        const int mg = m * n_g + g;
        sh_down[m][r] = down_buf[static_cast<int64_t>(mg) * gate_rank + r];
    }
    __syncthreads();

    // Phase 2: Forget/gain up-projection + tanh gating + CTA partial sq_sum.
    const int rows_per_cta = (H + k_ctas - 1) / k_ctas;
    const int d_start = cta_id * rows_per_cta;
    const int d_end = (d_start + rows_per_cta < H) ? (d_start + rows_per_cta) : H;
    const int my_rows = (d_end > d_start) ? (d_end - d_start) : 0;
    const bool use_smem_gated = (M_STATIC * my_rows <= kMsgFusedMaxSmemGated);

    const bool up_bf16_vec =
        (forget_dtype == 2 && gain_dtype == 2) &&
        ((gate_rank & 7) == 0) &&
        ink_is_aligned16(forget_w) &&
        ink_is_aligned16(gain_w);
    const bool up_f32_vec =
        (forget_dtype == 0 && gain_dtype == 0) &&
        ((gate_rank & 3) == 0) &&
        ink_is_aligned16(forget_w) &&
        ink_is_aligned16(gain_w);

    const int grp = tid >> 3;
    const int lane8 = tid & 7;
    const int n_row_iters = (my_rows + 31) / 32;

    float sq_local[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        sq_local[m] = 0.0f;
    }

    for (int it = 0; it < n_row_iters; ++it) {
        const int local_r = it * 32 + grp;
        const bool active = (local_r < my_rows);
        const int d = d_start + local_r;
        float f_acc[M_STATIC];
        float g_acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            f_acc[m] = 0.0f;
            g_acc[m] = 0.0f;
        }
        if (active) {
            const int64_t row_off = (static_cast<int64_t>(g) * H + d) * gate_rank;
            if (up_bf16_vec) {
                const int r8 = gate_rank >> 3;
                const uint4* fw_u4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(forget_w) + row_off);
                const uint4* gw_u4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(gain_w) + row_off);
                for (int idx = lane8; idx < r8; idx += 8) {
                    const uint4 fw = ink_ldg_noalloc_u4(fw_u4 + idx);
                    const uint4 gw = ink_ldg_noalloc_u4(gw_u4 + idx);
                    const float2 f0 = ink_bf16x2_to_f2(fw.x);
                    const float2 f1 = ink_bf16x2_to_f2(fw.y);
                    const float2 f2 = ink_bf16x2_to_f2(fw.z);
                    const float2 f3 = ink_bf16x2_to_f2(fw.w);
                    const float2 g0 = ink_bf16x2_to_f2(gw.x);
                    const float2 g1 = ink_bf16x2_to_f2(gw.y);
                    const float2 g2 = ink_bf16x2_to_f2(gw.z);
                    const float2 g3 = ink_bf16x2_to_f2(gw.w);
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const float4 d0 = reinterpret_cast<const float4*>(sh_down[m])[idx * 2 + 0];
                        const float4 d1 = reinterpret_cast<const float4*>(sh_down[m])[idx * 2 + 1];
                        f_acc[m] = fmaf(d0.x, f0.x, f_acc[m]);
                        f_acc[m] = fmaf(d0.y, f0.y, f_acc[m]);
                        f_acc[m] = fmaf(d0.z, f1.x, f_acc[m]);
                        f_acc[m] = fmaf(d0.w, f1.y, f_acc[m]);
                        f_acc[m] = fmaf(d1.x, f2.x, f_acc[m]);
                        f_acc[m] = fmaf(d1.y, f2.y, f_acc[m]);
                        f_acc[m] = fmaf(d1.z, f3.x, f_acc[m]);
                        f_acc[m] = fmaf(d1.w, f3.y, f_acc[m]);
                        g_acc[m] = fmaf(d0.x, g0.x, g_acc[m]);
                        g_acc[m] = fmaf(d0.y, g0.y, g_acc[m]);
                        g_acc[m] = fmaf(d0.z, g1.x, g_acc[m]);
                        g_acc[m] = fmaf(d0.w, g1.y, g_acc[m]);
                        g_acc[m] = fmaf(d1.x, g2.x, g_acc[m]);
                        g_acc[m] = fmaf(d1.y, g2.y, g_acc[m]);
                        g_acc[m] = fmaf(d1.z, g3.x, g_acc[m]);
                        g_acc[m] = fmaf(d1.w, g3.y, g_acc[m]);
                    }
                }
            } else if (up_f32_vec) {
                const int r4 = gate_rank >> 2;
                const float4* fw_f4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(forget_w) + row_off);
                const float4* gw_f4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(gain_w) + row_off);
                for (int idx = lane8; idx < r4; idx += 8) {
                    const float4 fw = fw_f4[idx];
                    const float4 gw = gw_f4[idx];
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const float4 dv = reinterpret_cast<const float4*>(sh_down[m])[idx];
                        f_acc[m] = fmaf(dv.x, fw.x, f_acc[m]);
                        f_acc[m] = fmaf(dv.y, fw.y, f_acc[m]);
                        f_acc[m] = fmaf(dv.z, fw.z, f_acc[m]);
                        f_acc[m] = fmaf(dv.w, fw.w, f_acc[m]);
                        g_acc[m] = fmaf(dv.x, gw.x, g_acc[m]);
                        g_acc[m] = fmaf(dv.y, gw.y, g_acc[m]);
                        g_acc[m] = fmaf(dv.z, gw.z, g_acc[m]);
                        g_acc[m] = fmaf(dv.w, gw.w, g_acc[m]);
                    }
                }
            } else {
                for (int r = lane8; r < gate_rank; r += 8) {
                    const float fw = ink_load_f32(forget_w, row_off + r, forget_dtype);
                    const float gw = ink_load_f32(gain_w, row_off + r, gain_dtype);
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const float dr = sh_down[m][r];
                        f_acc[m] = fmaf(dr, fw, f_acc[m]);
                        g_acc[m] = fmaf(dr, gw, g_acc[m]);
                    }
                }
            }
        }

        // Uniform 8-lane sub-warp reduction across all warp lanes.
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            f_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, f_acc[m], 4);
            f_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, f_acc[m], 2);
            f_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, f_acc[m], 1);
            g_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[m], 4);
            g_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[m], 2);
            g_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[m], 1);
        }

        if (active && lane8 == 0) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int64_t h_idx = static_cast<int64_t>(m * n_g + g) * H + d;
                const float gv = (1.0f - tanhf(f_acc[m])) * h_raw[h_idx] + tanhf(g_acc[m]) * msg_raw[h_idx];
                sq_local[m] = fmaf(gv, gv, sq_local[m]);
                if (use_smem_gated) {
                    sh_gated_buf[m * my_rows + local_r] = gv;
                } else {
                    gated_global[h_idx] = gv;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float ws = ink_warp_sum(sq_local[m]);
        if (lane == 0) {
            sh_warp[m][warp_id] = ws;
        }
    }
    __syncthreads();
    if (tid < M_STATIC) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kMsgFusedWarps; ++w) {
            tot += sh_warp[tid][w];
        }
        sq_partial[(static_cast<int64_t>(g) * M_STATIC + tid) * k_ctas + cta_id] = tot;
    }
    __syncthreads();

    // Barrier 2: all K_CTAS CTAs finish sq_partial writes; CTA 0 resets bar1[g] to 0.
    if (cta_id == 0 && tid == 0) {
        atomicExch(&bar1[g], 0);
    }
    __threadfence();
    if (tid == 0) {
        atomicAdd(&bar2[g], 1);
        while (ink_ld_acquire_gpu_s32(&bar2[g]) < k_ctas) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(32);
#endif
        }
    }
    __syncthreads();

    // Phase 3: Deterministic sq_partial sum + weighted RMSNorm write to out[g].
    if (tid < M_STATIC) {
        float sq_tot = 0.0f;
        const int64_t sq_base = (static_cast<int64_t>(g) * M_STATIC + tid) * k_ctas;
        for (int c = 0; c < k_ctas; ++c) {
            sq_tot += sq_partial[sq_base + c];
        }
        sh_inv_rms[tid] = rsqrtf(sq_tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const void* nw = (g == 0) ? nw0 : ((g == 1) ? nw1 : nw2);
    const int ndt = (g == 0) ? ndt0 : ((g == 1) ? ndt1 : ndt2);
    void* dst = (g == 0) ? out0 : ((g == 1) ? out1 : out2);

    for (int local_r = tid; local_r < my_rows; local_r += kMsgFusedThreads) {
        const int d = d_start + local_r;
        const float nw_val = ink_load_f32(nw, d, ndt);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const float gv = use_smem_gated
                ? sh_gated_buf[m * my_rows + local_r]
                : gated_global[static_cast<int64_t>(m * n_g + g) * H + d];
            ink_store_f32(dst, static_cast<int64_t>(m) * H + d, gv * sh_inv_rms[m] * nw_val, out_dtype);
        }
    }
}

static inline void launch_msg_gate_fused_small_m(
    int64_t M,
    int k_ctas,
    int n_g,
    cudaStream_t stream,
    const __nv_bfloat16* norm_cat_bf16,
    const float* norm_cat_f32,
    const float* h_raw,
    const float* msg_raw,
    const void* down_w,
    int down_dtype,
    const void* forget_w,
    int forget_dtype,
    const void* gain_w,
    int gain_dtype,
    const void* nw0,
    int ndt0,
    const void* nw1,
    int ndt1,
    const void* nw2,
    int ndt2,
    void* out0,
    void* out1,
    void* out2,
    int out_dtype,
    float* down_buf,
    float* gated_global,
    float* sq_partial,
    int32_t* bar1,
    int32_t* bar2,
    float eps,
    int gate_rank,
    int H) {
    dim3 fgrid(static_cast<unsigned int>(k_ctas), static_cast<unsigned int>(n_g));
#define INK_LAUNCH_MSG_FUSED(MS)                                                                  \
    inkling_msg_gate_fused_small_m_kernel<MS><<<fgrid, kMsgFusedThreads, 0, stream>>>(            \
        norm_cat_bf16, norm_cat_f32, h_raw, msg_raw,                                              \
        down_w, down_dtype, forget_w, forget_dtype, gain_w, gain_dtype,                           \
        nw0, ndt0, nw1, ndt1, nw2, ndt2, out0, out1, out2, out_dtype,                             \
        down_buf, gated_global, sq_partial, bar1, bar2, eps, n_g, gate_rank, H)
    switch (M) {
        case 1: INK_LAUNCH_MSG_FUSED(1); break;
        case 2: INK_LAUNCH_MSG_FUSED(2); break;
        case 3: INK_LAUNCH_MSG_FUSED(3); break;
        case 4: INK_LAUNCH_MSG_FUSED(4); break;
        case 5: INK_LAUNCH_MSG_FUSED(5); break;
        case 6: INK_LAUNCH_MSG_FUSED(6); break;
        case 7: INK_LAUNCH_MSG_FUSED(7); break;
        default: INK_LAUNCH_MSG_FUSED(8); break;
    }
#undef INK_LAUNCH_MSG_FUSED
}

// Fused MessageGate epilogue for M >= 9 cuBLAS path: applies tanh forget/gain gates
// from branch-major [n_g, M, H] buffers onto [M, n_g, H] h_raw/msg_raw + weighted RMSNorm.
__global__ void __launch_bounds__(kPrePostThreads, 4)
inkling_msg_gate_apply_rmsnorm_kernel(
    const float* __restrict__ h_raw,
    const float* __restrict__ msg_raw,
    const void* __restrict__ f_buf,
    const void* __restrict__ g_buf,
    int fg_dtype,
    const void* __restrict__ nw0,
    int ndt0,
    const void* __restrict__ nw1,
    int ndt1,
    const void* __restrict__ nw2,
    int ndt2,
    void* __restrict__ out0,
    void* __restrict__ out1,
    void* __restrict__ out2,
    int out_dtype,
    float eps,
    int M,
    int n_g,
    int H) {
    const int g = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (g >= n_g || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t mg_off = static_cast<int64_t>(m * n_g + g) * H;
    const int64_t fg_off = (static_cast<int64_t>(g) * M + m) * H;
    const float* __restrict__ h_row = h_raw + mg_off;
    const float* __restrict__ m_row = msg_raw + mg_off;
    const void* nw = (g == 0) ? nw0 : ((g == 1) ? nw1 : nw2);
    const int ndt = (g == 0) ? ndt0 : ((g == 1) ? ndt1 : ndt2);
    void* dst = (g == 0) ? out0 : ((g == 1) ? out1 : out2);
    const int64_t m_h_off = static_cast<int64_t>(m) * H;

    __shared__ float sh_red_warp[1][kPrePostWarps];
    __shared__ float sh_red_out[1];

    const bool can_vec =
        ((H & 7) == 0) &&
        ink_is_aligned16(h_row) &&
        ink_is_aligned16(m_row) &&
        ink_is_aligned16(f_buf) &&
        ink_is_aligned16(g_buf) &&
        ink_is_aligned16(nw) &&
        ink_is_aligned16(dst);

    if (can_vec && H <= (2 * kPrePostThreads * 8)) {
        const int h8 = H >> 3;
        float g0[8], g1[8];
        float sq = 0.0f;
        const bool has0 = (tid < h8);
        const bool has1 = (tid + kPrePostThreads < h8);
        if (has0) {
            float hv[8], mv[8], fv[8], gv[8];
            ink_load_vec8(h_row, 0, tid, 0, hv);
            ink_load_vec8(m_row, 0, tid, 0, mv);
            ink_load_vec8(f_buf, fg_off, tid, fg_dtype, fv);
            ink_load_vec8(g_buf, fg_off, tid, fg_dtype, gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = (1.0f - tanhf(fv[k])) * hv[k] + tanhf(gv[k]) * mv[k];
                g0[k] = val;
                sq = fmaf(val, val, sq);
            }
        }
        if (has1) {
            const int v1 = tid + kPrePostThreads;
            float hv[8], mv[8], fv[8], gv[8];
            ink_load_vec8(h_row, 0, v1, 0, hv);
            ink_load_vec8(m_row, 0, v1, 0, mv);
            ink_load_vec8(f_buf, fg_off, v1, fg_dtype, fv);
            ink_load_vec8(g_buf, fg_off, v1, fg_dtype, gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = (1.0f - tanhf(fv[k])) * hv[k] + tanhf(gv[k]) * mv[k];
                g1[k] = val;
                sq = fmaf(val, val, sq);
            }
        }
        const float sq_in[1] = {sq};
        float sq_tot[1];
        ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
        const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);

        if (has0) {
            float w0[8];
            ink_load_vec8(nw, 0, tid, ndt, w0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) g0[k] = g0[k] * inv_rms * w0[k];
            ink_store_vec8(dst, m_h_off, tid, g0, out_dtype);
        }
        if (has1) {
            const int v1 = tid + kPrePostThreads;
            float w1[8];
            ink_load_vec8(nw, 0, v1, ndt, w1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) g1[k] = g1[k] * inv_rms * w1[k];
            ink_store_vec8(dst, m_h_off, v1, g1, out_dtype);
        }
        return;
    }

    if (can_vec) {
        const int h8 = H >> 3;
        float sq = 0.0f;
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float hv[8], mv[8], fv[8], gv[8];
            ink_load_vec8(h_row, 0, v, 0, hv);
            ink_load_vec8(m_row, 0, v, 0, mv);
            ink_load_vec8(f_buf, fg_off, v, fg_dtype, fv);
            ink_load_vec8(g_buf, fg_off, v, fg_dtype, gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = (1.0f - tanhf(fv[k])) * hv[k] + tanhf(gv[k]) * mv[k];
                sq = fmaf(val, val, sq);
            }
        }
        const float sq_in[1] = {sq};
        float sq_tot[1];
        ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
        const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float hv[8], mv[8], fv[8], gv[8], wv[8], outv[8];
            ink_load_vec8(h_row, 0, v, 0, hv);
            ink_load_vec8(m_row, 0, v, 0, mv);
            ink_load_vec8(f_buf, fg_off, v, fg_dtype, fv);
            ink_load_vec8(g_buf, fg_off, v, fg_dtype, gv);
            ink_load_vec8(nw, 0, v, ndt, wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = (1.0f - tanhf(fv[k])) * hv[k] + tanhf(gv[k]) * mv[k];
                outv[k] = val * inv_rms * wv[k];
            }
            ink_store_vec8(dst, m_h_off, v, outv, out_dtype);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float fv = ink_load_f32(f_buf, fg_off + d, fg_dtype);
        const float gv = ink_load_f32(g_buf, fg_off + d, fg_dtype);
        const float val = (1.0f - tanhf(fv)) * h_row[d] + tanhf(gv) * m_row[d];
        sq = fmaf(val, val, sq);
    }
    const float sq_in[1] = {sq};
    float sq_tot[1];
    ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
    const float inv_rms = rsqrtf(sq_tot[0] / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += kPrePostThreads) {
        const float fv = ink_load_f32(f_buf, fg_off + d, fg_dtype);
        const float gv = ink_load_f32(g_buf, fg_off + d, fg_dtype);
        const float val = ((1.0f - tanhf(fv)) * h_row[d] + tanhf(gv) * m_row[d]) *
                          inv_rms * ink_load_f32(nw, d, ndt);
        ink_store_f32(dst, m_h_off + d, val, out_dtype);
    }
}

// ===========================================================================
// Kernel 1: mate_cuda_inkling_pre_attn_fused
// ===========================================================================

__global__ void __launch_bounds__(kPrePostThreads, 2)
inkling_pre_attn_fused_kernel(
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

    __shared__ float sh_multi[2][5][kPrePostWarps];
    __shared__ float sh_blk_warp[8][4][kPrePostWarps];
    __shared__ float sh_red_warp[1][kPrePostWarps];
    __shared__ float sh_red_out[1];
    __shared__ float sh_w_scaled[3][kMaxAttnResBlocks];
    __shared__ float sh_wp_scaled[4][kMaxAttnResBlocks];

    const bool has_attn_res = (attn_res_q != nullptr && attn_res_q_rows > 0);
    const int n_total_blk = n_blocks + 1;
    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;
    const int h8 = H >> 3;

    ink_pdl_wait_dependents();

    // BlockAttentionResidual weights (single-pass fast path for <= 8 blocks, loop fallback otherwise).
    if (has_attn_res) {
        const int n_q = is_sliding ? 1 : 3;
        __shared__ float sh_inv_rms[kMaxAttnResBlocks];
        __shared__ float sh_scores[3][kMaxAttnResBlocks];
        const bool can_vec_ar =
            ((H & 7) == 0) &&
            ink_is_aligned16(hidden) &&
            (n_blocks == 0 || ink_is_aligned16(block_states)) &&
            ink_is_aligned16(attn_res_q);

        if (can_vec_ar && n_total_blk <= 8 && h8 <= kPrePostThreads) {
            float q0v[8], q1v[8], q2v[8];
            const bool active_v = (tid < h8);
            if (active_v) {
                ink_load_vec8(attn_res_q, 0, tid, attn_res_q_dtype, q0v);
                if (n_q > 1) {
                    ink_load_vec8(attn_res_q, static_cast<int64_t>(H), tid, attn_res_q_dtype, q1v);
                    ink_load_vec8(attn_res_q, static_cast<int64_t>(2 * H), tid, attn_res_q_dtype, q2v);
                }
            }
            for (int b = 0; b < n_total_blk; ++b) {
                float sq = 0.0f, dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
                if (active_v) {
                    const bool is_cur = (b == n_blocks);
                    const int64_t b_off = is_cur ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H);
                    const void* src_ptr = is_cur ? hidden : block_states;
                    const int src_dt = is_cur ? hidden_dtype : blk_dtype;
                    float xv[8];
                    ink_load_vec8(src_ptr, b_off, tid, src_dt, xv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sq = fmaf(xv[k], xv[k], sq);
                        dot0 = fmaf(xv[k], q0v[k], dot0);
                    }
                    if (n_q > 1) {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            dot1 = fmaf(xv[k], q1v[k], dot1);
                            dot2 = fmaf(xv[k], q2v[k], dot2);
                        }
                    }
                }
                sq = ink_warp_sum(sq);
                dot0 = ink_warp_sum(dot0);
                if (n_q > 1) {
                    dot1 = ink_warp_sum(dot1);
                    dot2 = ink_warp_sum(dot2);
                }
                if (lane == 0) {
                    sh_blk_warp[b][0][warp_id] = sq;
                    sh_blk_warp[b][1][warp_id] = dot0;
                    if (n_q > 1) {
                        sh_blk_warp[b][2][warp_id] = dot1;
                        sh_blk_warp[b][3][warp_id] = dot2;
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                for (int b = 0; b < n_total_blk; ++b) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kPrePostWarps; ++w) {
                        t0 += sh_blk_warp[b][0][w];
                        t1 += sh_blk_warp[b][1][w];
                        if (n_q > 1) {
                            t2 += sh_blk_warp[b][2][w];
                            t3 += sh_blk_warp[b][3][w];
                        }
                    }
                    const float inv_rms = rsqrtf(t0 * inv_H + eps);
                    sh_inv_rms[b] = inv_rms;
                    sh_scores[0][b] = t1 * inv_rms * inv_sqrt_H;
                    if (n_q > 1) {
                        sh_scores[1][b] = t2 * inv_rms * inv_sqrt_H;
                        sh_scores[2][b] = t3 * inv_rms * inv_sqrt_H;
                    }
                }
            }
        } else {
            for (int b = 0; b < n_total_blk; ++b) {
                float sq = 0.0f;
                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
                const bool is_cur = (b == n_blocks);
                const int64_t b_off = is_cur ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H);
                const void* src_ptr = is_cur ? hidden : block_states;
                const int src_dt = is_cur ? hidden_dtype : blk_dtype;
                if (can_vec_ar) {
                    for (int v = tid; v < h8; v += kPrePostThreads) {
                        float xv[8], q0v[8];
                        ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                        ink_load_vec8(attn_res_q, 0, v, attn_res_q_dtype, q0v);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            sq = fmaf(xv[k], xv[k], sq);
                            dot0 = fmaf(xv[k], q0v[k], dot0);
                        }
                        if (n_q > 1) {
                            float q1v[8], q2v[8];
                            ink_load_vec8(attn_res_q, static_cast<int64_t>(H), v, attn_res_q_dtype, q1v);
                            ink_load_vec8(attn_res_q, static_cast<int64_t>(2 * H), v, attn_res_q_dtype, q2v);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                dot1 = fmaf(xv[k], q1v[k], dot1);
                                dot2 = fmaf(xv[k], q2v[k], dot2);
                            }
                        }
                    }
                } else {
                    for (int d = tid; d < H; d += kPrePostThreads) {
                        const float x = ink_load_f32(src_ptr, b_off + d, src_dt);
                        sq = fmaf(x, x, sq);
                        dot0 = fmaf(x, ink_load_f32(attn_res_q, d, attn_res_q_dtype), dot0);
                        if (n_q > 1) {
                            dot1 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(H) + d, attn_res_q_dtype), dot1);
                            dot2 = fmaf(x, ink_load_f32(attn_res_q, static_cast<int64_t>(2 * H) + d, attn_res_q_dtype), dot2);
                        }
                    }
                }
                if (n_q > 1) {
                    const float vals[4] = {sq, dot0, dot1, dot2};
                    float tots[4];
                    ink_block_sum_to_t0_k<4>(vals, tots, sh_multi[b & 1], tid);
                    if (tid == 0) {
                        const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                        sh_inv_rms[b] = inv_rms;
                        sh_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                        sh_scores[1][b] = tots[2] * inv_rms * inv_sqrt_H;
                        sh_scores[2][b] = tots[3] * inv_rms * inv_sqrt_H;
                    }
                } else {
                    const float vals[2] = {sq, dot0};
                    float tots[2];
                    ink_block_sum_to_t0_k<2>(vals, tots, sh_multi[b & 1], tid);
                    if (tid == 0) {
                        const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                        sh_inv_rms[b] = inv_rms;
                        sh_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                    }
                }
            }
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

    // MessageAttentionResidual + 3x MessageGate + weighted RMSNorm fallback (loop_iter >= 1).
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
            const float vals[5] = {sq, d0, d1, d2, d3};
            float tots[5];
            ink_block_sum_to_t0_k<5>(vals, tots, sh_multi[b & 1], tid);
            if (tid == 0) {
                const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                sh_p_inv_rms[b] = inv_rms;
                sh_p_scores[0][b] = tots[1] * inv_rms * inv_sqrt_H;
                sh_p_scores[1][b] = tots[2] * inv_rms * inv_sqrt_H;
                sh_p_scores[2][b] = tots[3] * inv_rms * inv_sqrt_H;
                sh_p_scores[3][b] = tots[4] * inv_rms * inv_sqrt_H;
            }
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
                const float sq_in[1] = {sq_h};
                float sq_tot[1];
                ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
                inv_rms_h = rsqrtf(sq_tot[0] * inv_H + eps);
            }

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
            const float sq_in_m[1] = {sq_m};
            float sq_tot_m[1];
            ink_block_sum_k<1>(sq_in_m, sq_tot_m, sh_red_warp, sh_red_out, tid);
            const float inv_rms_m = rsqrtf(sq_tot_m[0] * inv_H + eps);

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
            const float sq_in_o[1] = {sq_out};
            float sq_tot_o[1];
            ink_block_sum_k<1>(sq_in_o, sq_tot_o, sh_red_warp, sh_red_out, tid);
            const float inv_rms_out = rsqrtf(sq_tot_o[0] * inv_H + eps);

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

    // No-message path (pass 0 or non-loop layers).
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

    const bool can_vec_base =
        ((H & 7) == 0) &&
        ink_is_aligned16(hidden) &&
        (n_blocks == 0 || ink_is_aligned16(block_states));

    for (int g = 0; g < n_branches; ++g) {
        void* dst = out_ptrs[g];
        const void* nw = norm_ptrs[g];
        const int ndt = norm_dtypes[g];
        const bool can_vec_g =
            can_vec_base &&
            ink_is_aligned16(dst) &&
            ink_is_aligned16(nw) &&
            (!is_sliding || ((out_k == nullptr || ink_is_aligned16(out_k)) &&
                             (out_v == nullptr || ink_is_aligned16(out_v))));

        float sq = 0.0f;
        if (can_vec_g) {
            for (int v = tid; v < h8; v += kPrePostThreads) {
                float hv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (has_attn_res) {
                    for (int b = 0; b < n_blocks; ++b) {
                        float xv[8];
                        ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, v, blk_dtype, xv);
                        const float wb = sh_w_scaled[g][b];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) hv[k] = fmaf(wb, xv[k], hv[k]);
                    }
                    float xv[8];
                    ink_load_vec8(hidden, m_h_off, v, hidden_dtype, xv);
                    const float wc = sh_w_scaled[g][n_blocks];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) hv[k] = fmaf(wc, xv[k], hv[k]);
                } else {
                    ink_load_vec8(hidden, m_h_off, v, hidden_dtype, hv);
                }
                ink_store_vec8(s_h, 0, v, hv, 0);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(hv[k], hv[k], sq);
            }
            const float sq_in[1] = {sq};
            float sq_tot[1];
            ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
            const float inv_rms = rsqrtf(sq_tot[0] * inv_H + eps);

            for (int v = tid; v < h8; v += kPrePostThreads) {
                float hv[8], wv[8];
                ink_load_vec8(s_h, 0, v, 0, hv);
                ink_load_vec8(nw, 0, v, ndt, wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) hv[k] = hv[k] * inv_rms * wv[k];
                ink_store_vec8(dst, m_h_off, v, hv, out_dtype);
                if (is_sliding) {
                    if (out_k != nullptr) {
                        ink_store_vec8(out_k, m_h_off, v, hv, out_dtype);
                    }
                    if (out_v != nullptr) {
                        ink_store_vec8(out_v, m_h_off, v, hv, out_dtype);
                    }
                }
            }
        } else {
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
            const float sq_in[1] = {sq};
            float sq_tot[1];
            ink_block_sum_k<1>(sq_in, sq_tot, sh_red_warp, sh_red_out, tid);
            const float inv_rms = rsqrtf(sq_tot[0] * inv_H + eps);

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
        }
    }
    ink_pdl_trigger_launch_completion();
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
            acc0[0] = ink_bf16x2_dot_f32(wa1.x, xa1.x, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.y, xa1.y, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.z, xa1.z, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.w, xa1.w, acc0[0]);
            if (has_row1) {
                const uint4 wb0 = ink_ldg_noalloc_u4(w1_u4 + k);
                const uint4 wb1 = ink_ldg_noalloc_u4(w1_u4 + k + 32);
                acc1[0] = ink_bf16x2_dot_f32(wb0.x, xa0.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.y, xa0.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.z, xa0.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.w, xa0.w, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.x, xa1.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.y, xa1.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.z, xa1.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.w, xa1.w, acc1[0]);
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

template <int M_STATIC>
__global__ void __launch_bounds__(kGemvThreads, 4)
inkling_bf16_gemv_qkv3_vec_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ w_q,
    __nv_bfloat16* __restrict__ out_q,
    int N_q,
    int g_q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ w_k,
    __nv_bfloat16* __restrict__ out_k,
    int N_k,
    int g_k,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ w_v,
    __nv_bfloat16* __restrict__ out_v,
    int N_v,
    int K) {
    const int bx = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* __restrict__ x_bf16;
    const __nv_bfloat16* __restrict__ w_bf16;
    __nv_bfloat16* __restrict__ out_bf16;
    int N;
    int local_bx;
    if (bx < g_q) {
        x_bf16 = q_in;
        w_bf16 = w_q;
        out_bf16 = out_q;
        N = N_q;
        local_bx = bx;
    } else if (bx < g_q + g_k) {
        x_bf16 = k_in;
        w_bf16 = w_k;
        out_bf16 = out_k;
        N = N_k;
        local_bx = bx - g_q;
    } else {
        x_bf16 = v_in;
        w_bf16 = w_v;
        out_bf16 = out_v;
        N = N_v;
        local_bx = bx - g_q - g_k;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (local_bx * kGemvWarps + warp_id) * 2;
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
            acc0[0] = ink_bf16x2_dot_f32(wa1.x, xa1.x, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.y, xa1.y, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.z, xa1.z, acc0[0]);
            acc0[0] = ink_bf16x2_dot_f32(wa1.w, xa1.w, acc0[0]);
            if (has_row1) {
                const uint4 wb0 = ink_ldg_noalloc_u4(w1_u4 + k);
                const uint4 wb1 = ink_ldg_noalloc_u4(w1_u4 + k + 32);
                acc1[0] = ink_bf16x2_dot_f32(wb0.x, xa0.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.y, xa0.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.z, xa0.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb0.w, xa0.w, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.x, xa1.x, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.y, xa1.y, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.z, xa1.z, acc1[0]);
                acc1[0] = ink_bf16x2_dot_f32(wb1.w, xa1.w, acc1[0]);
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

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float s0 = ink_warp_sum(acc0[m]);
        const float s1 = has_row1 ? ink_warp_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row0] = __float2bfloat16(s0);
            if (has_row1) {
                out_bf16[static_cast<int64_t>(m) * N + row1] = __float2bfloat16(s1);
            }
        }
    }
}

// ===========================================================================
// Kernel 2c/2d: Per-row FP8 E4M3FN GEMV & 3-branch QKV3 GEMV (M=1..8)
//   and dynamic rowwise BF16->FP8 activation quantizer for M>=9 FP8 TC GEMM.
// ===========================================================================

template <int M_STATIC, bool USE_SH_X>
__device__ __forceinline__ void ink_fp8_gemv_row_vec16(
    const uint4* __restrict__ sh_x_u4,
    const uint4* __restrict__ x_u4,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int row,
    int lane,
    int N,
    int K) {
    const int k16 = K >> 4;
    const int k8 = K >> 3;
    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(row) * K);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc[m] = 0.0f;
    }

    // 2x unrolled uint4 (32 bytes/lane = 1024 FP8 weights/warp/iter) with software pipelining.
    // Every token m accumulates k = lane, lane+32, lane+64, ... in strictly ascending order,
    // preserving bit-exact parity across M=1..8 regardless of USE_SH_X.
    const int n_pairs = k16 >> 6;
    if (n_pairs > 0) {
        uint4 wa = ink_ldg_noalloc_u4(w_u4 + lane);
        uint4 wb = ink_ldg_noalloc_u4(w_u4 + lane + 32);
        for (int p = 0; p < n_pairs; ++p) {
            const int k0 = (p << 6) + lane;
            const int k1 = k0 + 32;
            uint4 wa_next, wb_next;
            if (p + 1 < n_pairs) {
                const int kn = ((p + 1) << 6) + lane;
                wa_next = ink_ldg_noalloc_u4(w_u4 + kn);
                wb_next = ink_ldg_noalloc_u4(w_u4 + kn + 32);
            }
            float2 wf[8];
            ink_fp8x16_decode_to_f2(wa, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int64_t x0 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
                const uint4 x0_lo = USE_SH_X ? sh_x_u4[x0 + 0] : __ldg(x_u4 + x0 + 0);
                const uint4 x0_hi = USE_SH_X ? sh_x_u4[x0 + 1] : __ldg(x_u4 + x0 + 1);
                acc[m] = ink_f2x8_bf16x16_dot_f32(wf, x0_lo, x0_hi, acc[m]);
            }
            ink_fp8x16_decode_to_f2(wb, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int64_t x1 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k1) * 2;
                const uint4 x1_lo = USE_SH_X ? sh_x_u4[x1 + 0] : __ldg(x_u4 + x1 + 0);
                const uint4 x1_hi = USE_SH_X ? sh_x_u4[x1 + 1] : __ldg(x_u4 + x1 + 1);
                acc[m] = ink_f2x8_bf16x16_dot_f32(wf, x1_lo, x1_hi, acc[m]);
            }
            wa = wa_next;
            wb = wb_next;
        }
    }

    int k16_pos = n_pairs << 6;
    if (k16_pos + 32 <= k16) {
        const int k0 = k16_pos + lane;
        const uint4 wv = ink_ldg_noalloc_u4(w_u4 + k0);
        float2 wf[8];
        ink_fp8x16_decode_to_f2(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const int64_t x_idx = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
            const uint4 x_lo = USE_SH_X ? sh_x_u4[x_idx + 0] : __ldg(x_u4 + x_idx + 0);
            const uint4 x_hi = USE_SH_X ? sh_x_u4[x_idx + 1] : __ldg(x_u4 + x_idx + 1);
            acc[m] = ink_f2x8_bf16x16_dot_f32(wf, x_lo, x_hi, acc[m]);
        }
        k16_pos += 32;
    }

    const uint2* __restrict__ w_u2 = reinterpret_cast<const uint2*>(w_u4);
    for (int k8_i = (k16_pos << 1) + lane; k8_i < k8; k8_i += 32) {
        const uint2 wv = ink_ldg_noalloc_u2(w_u2 + k8_i);
        float2 wf[4];
        ink_fp8x8_decode_to_f2(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4 xv = USE_SH_X
                ? sh_x_u4[static_cast<int64_t>(m) * k8 + k8_i]
                : __ldg(x_u4 + static_cast<int64_t>(m) * k8 + k8_i);
            acc[m] = ink_f2x4_bf16x8_dot_f32(wf, xv, acc[m]);
        }
    }

    const float sc = (lane == 0) ? w_scale[row] : 0.0f;
    const float b = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row, bias_dtype) : 0.0f;

    ink_pdl_trigger_launch_completion();

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float s = ink_warp_sum(acc[m]);
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row] = __float2bfloat16(fmaf(s, sc, b));
        }
    }
}

template <int M_STATIC, bool USE_SH_X>
__device__ __forceinline__ void ink_fp8_gemv_2row_vec16(
    const uint4* __restrict__ sh_x_u4,
    const uint4* __restrict__ x_u4,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int row0,
    int lane,
    int N,
    int K) {
    const int row1 = row0 + 1;
    const int k16 = K >> 4;
    const int k8 = K >> 3;
    const uint4* __restrict__ w0_u4 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(row0) * K);
    const uint4* __restrict__ w1_u4 =
        reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(row1) * K);

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int n_pairs = k16 >> 6;
    if (n_pairs > 0) {
        uint4 w0a = ink_ldg_noalloc_u4(w0_u4 + lane);
        uint4 w1a = ink_ldg_noalloc_u4(w1_u4 + lane);
        uint4 w0b = ink_ldg_noalloc_u4(w0_u4 + lane + 32);
        uint4 w1b = ink_ldg_noalloc_u4(w1_u4 + lane + 32);
        for (int p = 0; p < n_pairs; ++p) {
            const int k0 = (p << 6) + lane;
            const int k1 = k0 + 32;
            uint4 w0a_next, w1a_next, w0b_next, w1b_next;
            if (p + 1 < n_pairs) {
                const int kn = ((p + 1) << 6) + lane;
                w0a_next = ink_ldg_noalloc_u4(w0_u4 + kn);
                w1a_next = ink_ldg_noalloc_u4(w1_u4 + kn);
                w0b_next = ink_ldg_noalloc_u4(w0_u4 + kn + 32);
                w1b_next = ink_ldg_noalloc_u4(w1_u4 + kn + 32);
            }
            if constexpr (M_STATIC == 1) {
                const int64_t x0 = static_cast<int64_t>(k0) * 2;
                const uint4 x0_lo = USE_SH_X ? sh_x_u4[x0 + 0] : __ldg(x_u4 + x0 + 0);
                const uint4 x0_hi = USE_SH_X ? sh_x_u4[x0 + 1] : __ldg(x_u4 + x0 + 1);
                ink_fp8x16_bf16x16_dot2_f32(w0a, w1a, x0_lo, x0_hi, acc0[0], acc1[0]);
                const int64_t x1 = static_cast<int64_t>(k1) * 2;
                const uint4 x1_lo = USE_SH_X ? sh_x_u4[x1 + 0] : __ldg(x_u4 + x1 + 0);
                const uint4 x1_hi = USE_SH_X ? sh_x_u4[x1 + 1] : __ldg(x_u4 + x1 + 1);
                ink_fp8x16_bf16x16_dot2_f32(w0b, w1b, x1_lo, x1_hi, acc0[0], acc1[0]);
            } else {
                float2 wf[8];
                ink_fp8x16_decode_to_f2(w0a, wf);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int64_t x0 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
                    const uint4 x0_lo = USE_SH_X ? sh_x_u4[x0 + 0] : __ldg(x_u4 + x0 + 0);
                    const uint4 x0_hi = USE_SH_X ? sh_x_u4[x0 + 1] : __ldg(x_u4 + x0 + 1);
                    acc0[m] = ink_f2x8_bf16x16_dot_f32(wf, x0_lo, x0_hi, acc0[m]);
                }
                ink_fp8x16_decode_to_f2(w1a, wf);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int64_t x0 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
                    const uint4 x0_lo = USE_SH_X ? sh_x_u4[x0 + 0] : __ldg(x_u4 + x0 + 0);
                    const uint4 x0_hi = USE_SH_X ? sh_x_u4[x0 + 1] : __ldg(x_u4 + x0 + 1);
                    acc1[m] = ink_f2x8_bf16x16_dot_f32(wf, x0_lo, x0_hi, acc1[m]);
                }
                ink_fp8x16_decode_to_f2(w0b, wf);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int64_t x1 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k1) * 2;
                    const uint4 x1_lo = USE_SH_X ? sh_x_u4[x1 + 0] : __ldg(x_u4 + x1 + 0);
                    const uint4 x1_hi = USE_SH_X ? sh_x_u4[x1 + 1] : __ldg(x_u4 + x1 + 1);
                    acc0[m] = ink_f2x8_bf16x16_dot_f32(wf, x1_lo, x1_hi, acc0[m]);
                }
                ink_fp8x16_decode_to_f2(w1b, wf);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int64_t x1 = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k1) * 2;
                    const uint4 x1_lo = USE_SH_X ? sh_x_u4[x1 + 0] : __ldg(x_u4 + x1 + 0);
                    const uint4 x1_hi = USE_SH_X ? sh_x_u4[x1 + 1] : __ldg(x_u4 + x1 + 1);
                    acc1[m] = ink_f2x8_bf16x16_dot_f32(wf, x1_lo, x1_hi, acc1[m]);
                }
            }
            w0a = w0a_next;
            w1a = w1a_next;
            w0b = w0b_next;
            w1b = w1b_next;
        }
    }

    int k16_pos = n_pairs << 6;
    if (k16_pos + 32 <= k16) {
        const int k0 = k16_pos + lane;
        const uint4 w0v = ink_ldg_noalloc_u4(w0_u4 + k0);
        const uint4 w1v = ink_ldg_noalloc_u4(w1_u4 + k0);
        if constexpr (M_STATIC == 1) {
            const int64_t x_idx = static_cast<int64_t>(k0) * 2;
            const uint4 x_lo = USE_SH_X ? sh_x_u4[x_idx + 0] : __ldg(x_u4 + x_idx + 0);
            const uint4 x_hi = USE_SH_X ? sh_x_u4[x_idx + 1] : __ldg(x_u4 + x_idx + 1);
            ink_fp8x16_bf16x16_dot2_f32(w0v, w1v, x_lo, x_hi, acc0[0], acc1[0]);
        } else {
            float2 wf[8];
            ink_fp8x16_decode_to_f2(w0v, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int64_t x_idx = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
                const uint4 x_lo = USE_SH_X ? sh_x_u4[x_idx + 0] : __ldg(x_u4 + x_idx + 0);
                const uint4 x_hi = USE_SH_X ? sh_x_u4[x_idx + 1] : __ldg(x_u4 + x_idx + 1);
                acc0[m] = ink_f2x8_bf16x16_dot_f32(wf, x_lo, x_hi, acc0[m]);
            }
            ink_fp8x16_decode_to_f2(w1v, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int64_t x_idx = static_cast<int64_t>(m) * k8 + static_cast<int64_t>(k0) * 2;
                const uint4 x_lo = USE_SH_X ? sh_x_u4[x_idx + 0] : __ldg(x_u4 + x_idx + 0);
                const uint4 x_hi = USE_SH_X ? sh_x_u4[x_idx + 1] : __ldg(x_u4 + x_idx + 1);
                acc1[m] = ink_f2x8_bf16x16_dot_f32(wf, x_lo, x_hi, acc1[m]);
            }
        }
        k16_pos += 32;
    }

    const uint2* __restrict__ w0_u2 = reinterpret_cast<const uint2*>(w0_u4);
    const uint2* __restrict__ w1_u2 = reinterpret_cast<const uint2*>(w1_u4);
    for (int k8_i = (k16_pos << 1) + lane; k8_i < k8; k8_i += 32) {
        const uint2 w0v = ink_ldg_noalloc_u2(w0_u2 + k8_i);
        const uint2 w1v = ink_ldg_noalloc_u2(w1_u2 + k8_i);
        if constexpr (M_STATIC == 1) {
            const uint4 xv = USE_SH_X ? sh_x_u4[k8_i] : __ldg(x_u4 + k8_i);
            ink_fp8x8_bf16x8_dot2_f32(w0v, w1v, xv, acc0[0], acc1[0]);
        } else {
            float2 wf[4];
            ink_fp8x8_decode_to_f2(w0v, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const uint4 xv = USE_SH_X
                    ? sh_x_u4[static_cast<int64_t>(m) * k8 + k8_i]
                    : __ldg(x_u4 + static_cast<int64_t>(m) * k8 + k8_i);
                acc0[m] = ink_f2x4_bf16x8_dot_f32(wf, xv, acc0[m]);
            }
            ink_fp8x8_decode_to_f2(w1v, wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const uint4 xv = USE_SH_X
                    ? sh_x_u4[static_cast<int64_t>(m) * k8 + k8_i]
                    : __ldg(x_u4 + static_cast<int64_t>(m) * k8 + k8_i);
                acc1[m] = ink_f2x4_bf16x8_dot_f32(wf, xv, acc1[m]);
            }
        }
    }

    const float sc0 = (lane == 0) ? w_scale[row0] : 0.0f;
    const float sc1 = (lane == 0) ? w_scale[row1] : 0.0f;
    const float b0 = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row0, bias_dtype) : 0.0f;
    const float b1 = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row1, bias_dtype) : 0.0f;

    ink_pdl_trigger_launch_completion();

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float s0 = ink_warp_sum(acc0[m]);
        const float s1 = ink_warp_sum(acc1[m]);
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row0] = __float2bfloat16(fmaf(s0, sc0, b0));
            out_bf16[static_cast<int64_t>(m) * N + row1] = __float2bfloat16(fmaf(s1, sc1, b1));
        }
    }
}

template <int M_STATIC, bool USE_SH_X, int ROWS_PER_WARP = 1>
__global__ void __launch_bounds__(kGemvThreads, 4)
inkling_fp8_gemv_vec16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    extern __shared__ uint4 sh_x_u4[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    ink_pdl_wait_dependents();

    if constexpr (USE_SH_X) {
        const int tot_u4 = M_STATIC * (K >> 3);
        for (int idx = tid; idx < tot_u4; idx += kGemvThreads) {
            sh_x_u4[idx] = __ldg(x_u4 + idx);
        }
        __syncthreads();
    }

    if constexpr (ROWS_PER_WARP == 2) {
        const int row0 = (static_cast<int>(blockIdx.x) * kGemvWarps + warp_id) * 2;
        if (row0 + 1 >= N) return;
        ink_fp8_gemv_2row_vec16<M_STATIC, USE_SH_X>(
            sh_x_u4, x_u4, w_fp8, w_scale, bias_ptr, bias_dtype, out_bf16, row0, lane, N, K);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kGemvWarps + warp_id;
        if (row >= N) return;
        ink_fp8_gemv_row_vec16<M_STATIC, USE_SH_X>(
            sh_x_u4, x_u4, w_fp8, w_scale, bias_ptr, bias_dtype, out_bf16, row, lane, N, K);
    }
}

template <int M_STATIC>
__global__ void __launch_bounds__(kGemvThreads, 4)
inkling_fp8_gemv_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kGemvWarps + warp_id;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint2* __restrict__ w_u2 =
        reinterpret_cast<const uint2*>(w_fp8 + static_cast<int64_t>(row) * K);
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc[m] = 0.0f;
    }

    for (int k = lane; k < k8; k += 32) {
        const uint2 wv = ink_ldg_noalloc_u2(w_u2 + k);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * k8 + k);
            acc[m] = ink_fp8x8_bf16x8_dot_f32(wv, xv, acc[m]);
        }
    }

    const float sc = (lane == 0) ? w_scale[row] : 0.0f;
    const float b = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row, bias_dtype) : 0.0f;

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float s = ink_warp_sum(acc[m]);
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row] = __float2bfloat16(fmaf(s, sc, b));
        }
    }
}

__global__ void inkling_fp8_gemv_scalar_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int N,
    int K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kGemvWarps + warp_id;
    if (row >= N) return;

    const uint8_t* __restrict__ w_row = w_fp8 + static_cast<int64_t>(row) * K;
    const float sc = (lane == 0) ? w_scale[row] : 0.0f;
    const float b = (bias_ptr != nullptr && lane == 0) ? ink_load_f32(bias_ptr, row, bias_dtype) : 0.0f;

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* __restrict__ xm = x_bf16 + static_cast<int64_t>(m) * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += kWarpSize) {
            const float xv = __bfloat162float(xm[k]);
            acc = fmaf(ink_fp8_e4m3fn_to_f32(w_row[k]), xv, acc);
        }
        const float s = ink_warp_sum(acc);
        if (lane == 0) {
            out_bf16[static_cast<int64_t>(m) * N + row] = __float2bfloat16(fmaf(s, sc, b));
        }
    }
}

template <int M_STATIC, bool USE_SH_X, int ROWS_PER_WARP = 1>
__global__ void __launch_bounds__(kGemvThreads, 4)
inkling_fp8_gemv_qkv3_vec16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const uint8_t* __restrict__ w_q,
    const float* __restrict__ s_q,
    __nv_bfloat16* __restrict__ out_q,
    int N_q,
    int g_q,
    const __nv_bfloat16* __restrict__ k_in,
    const uint8_t* __restrict__ w_k,
    const float* __restrict__ s_k,
    __nv_bfloat16* __restrict__ out_k,
    int N_k,
    int g_k,
    const __nv_bfloat16* __restrict__ v_in,
    const uint8_t* __restrict__ w_v,
    const float* __restrict__ s_v,
    __nv_bfloat16* __restrict__ out_v,
    int N_v,
    int K) {
    extern __shared__ uint4 sh_x_u4[];
    const int bx = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* __restrict__ x_bf16;
    const uint8_t* __restrict__ w_fp8;
    const float* __restrict__ w_scale;
    __nv_bfloat16* __restrict__ out_bf16;
    int N;
    int local_bx;
    if (bx < g_q) {
        x_bf16 = q_in;
        w_fp8 = w_q;
        w_scale = s_q;
        out_bf16 = out_q;
        N = N_q;
        local_bx = bx;
    } else if (bx < g_q + g_k) {
        x_bf16 = k_in;
        w_fp8 = w_k;
        w_scale = s_k;
        out_bf16 = out_k;
        N = N_k;
        local_bx = bx - g_q;
    } else {
        x_bf16 = v_in;
        w_fp8 = w_v;
        w_scale = s_v;
        out_bf16 = out_v;
        N = N_v;
        local_bx = bx - g_q - g_k;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    ink_pdl_wait_dependents();

    if constexpr (USE_SH_X) {
        const int tot_u4 = M_STATIC * (K >> 3);
        for (int idx = tid; idx < tot_u4; idx += kGemvThreads) {
            sh_x_u4[idx] = __ldg(x_u4 + idx);
        }
        __syncthreads();
    }

    if constexpr (ROWS_PER_WARP == 2) {
        const int row0 = (local_bx * kGemvWarps + warp_id) * 2;
        if (row0 + 1 >= N) return;
        ink_fp8_gemv_2row_vec16<M_STATIC, USE_SH_X>(
            sh_x_u4, x_u4, w_fp8, w_scale, nullptr, 0, out_bf16, row0, lane, N, K);
    } else {
        const int row = local_bx * kGemvWarps + warp_id;
        if (row >= N) return;
        ink_fp8_gemv_row_vec16<M_STATIC, USE_SH_X>(
            sh_x_u4, x_u4, w_fp8, w_scale, nullptr, 0, out_bf16, row, lane, N, K);
    }
}

__global__ void __launch_bounds__(kPrePostThreads, 4)
inkling_quantize_bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int M,
    int K) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(m) * K;
    const bool can_vec = ((K & 7) == 0) && ink_is_aligned16(x_bf16) && ink_is_aligned8(x_fp8);

    __shared__ float sh_wmax[kPrePostWarps];
    __shared__ float sh_inv_sc;

    float local_amax = 0.0f;
    if (can_vec) {
        const int k8 = K >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16 + row_off);
        for (int v = tid; v < k8; v += kPrePostThreads) {
            const uint4 raw = x_u4[v];
            const float2 a = ink_bf16x2_to_f2(raw.x);
            const float2 b = ink_bf16x2_to_f2(raw.y);
            const float2 c = ink_bf16x2_to_f2(raw.z);
            const float2 d = ink_bf16x2_to_f2(raw.w);
            local_amax = fmaxf(local_amax, fmaxf(fabsf(a.x), fabsf(a.y)));
            local_amax = fmaxf(local_amax, fmaxf(fabsf(b.x), fabsf(b.y)));
            local_amax = fmaxf(local_amax, fmaxf(fabsf(c.x), fabsf(c.y)));
            local_amax = fmaxf(local_amax, fmaxf(fabsf(d.x), fabsf(d.y)));
        }
    } else {
        for (int k = tid; k < K; k += kPrePostThreads) {
            local_amax = fmaxf(local_amax, fabsf(__bfloat162float(x_bf16[row_off + k])));
        }
    }

    local_amax = ink_warp_max(local_amax);
    if (lane == 0) {
        sh_wmax[warp_id] = local_amax;
    }
    __syncthreads();
    if (warp_id == 0) {
        float m_tot = (lane < kPrePostWarps) ? sh_wmax[lane] : 0.0f;
        m_tot = ink_warp_max(m_tot);
        if (lane == 0) {
            const float sc = (m_tot > 1e-8f) ? (m_tot * (1.0f / 448.0f)) : 1.0f;
            x_scale[m] = sc;
            sh_inv_sc = (m_tot > 1e-8f) ? (448.0f / m_tot) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_sc = sh_inv_sc;
    if (can_vec) {
        const int k8 = K >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16 + row_off);
        uint2* dst_u2 = reinterpret_cast<uint2*>(x_fp8 + row_off);
        for (int v = tid; v < k8; v += kPrePostThreads) {
            const uint4 raw = x_u4[v];
            const float2 a = ink_bf16x2_to_f2(raw.x);
            const float2 b = ink_bf16x2_to_f2(raw.y);
            const float2 c = ink_bf16x2_to_f2(raw.z);
            const float2 d = ink_bf16x2_to_f2(raw.w);
            const uint32_t lo =
                static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(a.x * inv_sc)) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(a.y * inv_sc)) << 8) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(b.x * inv_sc)) << 16) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(b.y * inv_sc)) << 24);
            const uint32_t hi =
                static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(c.x * inv_sc)) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(c.y * inv_sc)) << 8) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(d.x * inv_sc)) << 16) |
                (static_cast<uint32_t>(ink_f32_to_fp8_e4m3fn(d.y * inv_sc)) << 24);
            dst_u2[v] = make_uint2(lo, hi);
        }
    } else {
        for (int k = tid; k < K; k += kPrePostThreads) {
            x_fp8[row_off + k] = ink_f32_to_fp8_e4m3fn(__bfloat162float(x_bf16[row_off + k]) * inv_sc);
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
    int64_t q_row_stride,
    const void* __restrict__ k_raw,
    int k_dtype,
    int64_t k_row_stride,
    const void* __restrict__ v_raw,
    int v_dtype,
    int64_t v_row_stride,
    const void* __restrict__ rel_raw,
    int rel_dtype,
    int64_t rel_row_stride,
    const void* __restrict__ q_clip_scale,
    int q_clip_dtype,
    const void* __restrict__ rel_clip_scale,
    int rel_clip_dtype,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    const void* __restrict__ k_dyn_w,
    int k_dyn_dtype,
    int64_t k_dyn_row_stride,
    const void* __restrict__ v_dyn_w,
    int v_dyn_dtype,
    int64_t v_dyn_row_stride,
    void* __restrict__ k_conv_buf,
    void* __restrict__ v_conv_buf,
    int conv_dtype,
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
    bool slots_grouped,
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

    ink_pdl_wait_dependents();

    // Branch A: Q and Rel ScaledL2Clip (+ LogScale on full layers).
    if (work_id < H_q) {
        const int h = work_id;
        float tau = 1.0f;
        if (!is_sliding) {
            const float ratio = fmaxf(static_cast<float>(pos_m + 1) / static_cast<float>(log_n_floor), 1.0f);
            tau = 1.0f + log_alpha * logf(ratio);
        }

        // Q ScaledL2Clip + LogScale
        const int64_t q_in_base = static_cast<int64_t>(m) * q_row_stride + static_cast<int64_t>(h) * D;
        const int64_t q_out_base = (static_cast<int64_t>(m) * H_q + h) * D;
        const int64_t q_sc_base = static_cast<int64_t>(h) * D;
        if (D == 128 && q_dtype == 2 &&
            ink_is_aligned8(q_raw) && ((q_row_stride & 3) == 0) && ink_is_aligned16(q_out) &&
            (q_clip_dtype == 0 || q_clip_dtype == 2) && ink_is_aligned16(q_clip_scale)) {
            const uint2 qr = reinterpret_cast<const uint2*>(
                reinterpret_cast<const __nv_bfloat16*>(q_raw) + q_in_base)[lane];
            const float2 qf0 = ink_bf16x2_to_f2(qr.x);
            const float2 qf1 = ink_bf16x2_to_f2(qr.y);
            float s0, s1, s2, s3;
            if (q_clip_dtype == 0) {
                const float4 sc = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(q_clip_scale) + q_sc_base)[lane];
                s0 = sc.x; s1 = sc.y; s2 = sc.z; s3 = sc.w;
            } else {
                const uint2 sc = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __nv_bfloat16*>(q_clip_scale) + q_sc_base)[lane];
                const float2 sf0 = ink_bf16x2_to_f2(sc.x);
                const float2 sf1 = ink_bf16x2_to_f2(sc.y);
                s0 = sf0.x; s1 = sf0.y; s2 = sf1.x; s3 = sf1.y;
            }
            const float v0 = qf0.x * s0;
            const float v1 = qf0.y * s1;
            const float v2 = qf1.x * s2;
            const float v3 = qf1.y * s3;
            const float q_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
            const float q_norm = sqrtf(ink_warp_sum(q_sq));
            const float q_mult = fminf(qk_clip_thresh / (q_norm + 1e-6f), 1.0f);
            const float o0 = ink_round_dtype(v0 * q_mult, 2) * tau;
            const float o1 = ink_round_dtype(v1 * q_mult, 2) * tau;
            const float o2 = ink_round_dtype(v2 * q_mult, 2) * tau;
            const float o3 = ink_round_dtype(v3 * q_mult, 2) * tau;
            uint2 out_u2;
            out_u2.x = ink_f2_to_bf16x2_u32(o0, o1);
            out_u2.y = ink_f2_to_bf16x2_u32(o2, o3);
            reinterpret_cast<uint2*>(
                reinterpret_cast<__nv_bfloat16*>(q_out) + q_out_base)[lane] = out_u2;
        } else {
            float q_sq = 0.0f;
            for (int d = lane; d < D; d += kWarpSize) {
                const float v = ink_load_f32(q_raw, q_in_base + d, q_dtype) *
                                ink_load_f32(q_clip_scale, q_sc_base + d, q_clip_dtype);
                q_sq = fmaf(v, v, q_sq);
            }
            const float q_norm = sqrtf(ink_warp_sum(q_sq));
            const float q_mult = fminf(qk_clip_thresh / (q_norm + 1e-6f), 1.0f);
            for (int d = lane; d < D; d += kWarpSize) {
                const float v = ink_load_f32(q_raw, q_in_base + d, q_dtype) *
                                ink_load_f32(q_clip_scale, q_sc_base + d, q_clip_dtype);
                const float clipped = ink_round_dtype(v * q_mult, q_dtype);
                ink_store_f32(q_out, q_out_base + d, clipped * tau, q_dtype);
            }
        }

        // Rel ScaledL2Clip + LogScale
        const int64_t r_in_base = static_cast<int64_t>(m) * rel_row_stride + static_cast<int64_t>(h) * d_rel;
        const int64_t r_out_base = (static_cast<int64_t>(m) * H_q + h) * d_rel;
        const int64_t r_sc_base = static_cast<int64_t>(h) * d_rel;
        if (d_rel <= kWarpSize) {
            float rv = 0.0f;
            if (lane < d_rel) {
                rv = ink_load_f32(rel_raw, r_in_base + lane, rel_dtype) *
                     ink_load_f32(rel_clip_scale, r_sc_base + lane, rel_clip_dtype);
            }
            const float r_norm = sqrtf(ink_warp_sum(rv * rv));
            const float r_mult = fminf(rel_clip_thresh / (r_norm + 1e-6f), 1.0f);
            if (lane < d_rel) {
                const float clipped = ink_round_dtype(rv * r_mult, rel_dtype);
                ink_store_f32(rel_out, r_out_base + lane, clipped * tau, rel_dtype);
            }
        } else {
            float r_sq = 0.0f;
            for (int r = lane; r < d_rel; r += kWarpSize) {
                const float v = ink_load_f32(rel_raw, r_in_base + r, rel_dtype) *
                                ink_load_f32(rel_clip_scale, r_sc_base + r, rel_clip_dtype);
                r_sq = fmaf(v, v, r_sq);
            }
            const float r_norm = sqrtf(ink_warp_sum(r_sq));
            const float r_mult = fminf(rel_clip_thresh / (r_norm + 1e-6f), 1.0f);
            for (int r = lane; r < d_rel; r += kWarpSize) {
                const float v = ink_load_f32(rel_raw, r_in_base + r, rel_dtype) *
                                ink_load_f32(rel_clip_scale, r_sc_base + r, rel_clip_dtype);
                const float clipped = ink_round_dtype(v * r_mult, rel_dtype);
                ink_store_f32(rel_out, r_out_base + r, clipped * tau, rel_dtype);
            }
        }
        ink_pdl_trigger_launch_completion();
        return;
    }

    // Branch B: K or V head -> 4-tap static/dynamic sconv + L2Clip (K) / RMSNorm (V) + KV cache write.
    const bool is_v = (work_id >= H_q + H_kv);
    const int h_kv = is_v ? (work_id - H_q - H_kv) : (work_id - H_q);
    if (h_kv >= H_kv) return;

    const void* kv_raw = is_v ? v_raw : k_raw;
    const int kv_dtype = is_v ? v_dtype : k_dtype;
    const int64_t kv_row_stride = is_v ? v_row_stride : k_row_stride;
    const float* sconv_w = is_v ? v_sconv_w : k_sconv_w;
    const void* dyn_w = is_v ? v_dyn_w : k_dyn_w;
    const int dyn_dtype = is_v ? v_dyn_dtype : k_dyn_dtype;
    const int64_t dyn_row_stride = is_v ? v_dyn_row_stride : k_dyn_row_stride;
    void* conv_buf = is_v ? v_conv_buf : k_conv_buf;
    void* kv_cache = is_v ? v_cache : k_cache;
    void* kv_scales = is_v ? v_scales : k_scales;
    const bool has_dyn = (dyn_w != nullptr);

    int src_tok[kMaxConvKernel];
    src_tok[0] = m;
    for (int l = 1; l < K_conv; ++l) {
        int s_val = 0;
        if (lane == 0) {
            s_val = ink_find_lag_source(
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m, pos_m - l, slots_grouped);
        }
        src_tok[l] = __shfl_sync(0xFFFFFFFFu, s_val, 0);
    }

    const float out_scale = has_dyn
        ? rsqrtf(static_cast<float>(2 * K_conv + 1))
        : rsqrtf(static_cast<float>(K_conv + 1));

    const int C_kv = H_kv * D;
    const int64_t dyn_base = static_cast<int64_t>(m) * dyn_row_stride + static_cast<int64_t>(h_kv) * K_conv;

    __shared__ float sh_vec[kMaxHeadDim];

    if (D == 128 && kv_dtype == 2 &&
        ink_is_aligned8(kv_raw) && ((kv_row_stride & 3) == 0) && ink_is_aligned16(conv_buf)) {
        const int d0 = lane * 4;
        const int c0 = h_kv * 128 + d0;
        const __nv_bfloat16* kv_bf16 = reinterpret_cast<const __nv_bfloat16*>(kv_raw);
        const uint2 x0_u2 = *reinterpret_cast<const uint2*>(
            kv_bf16 + static_cast<int64_t>(m) * kv_row_stride + c0);
        const float2 x0a = ink_bf16x2_to_f2(x0_u2.x);
        const float2 x0b = ink_bf16x2_to_f2(x0_u2.y);
        const float x0[4] = {x0a.x, x0a.y, x0b.x, x0b.y};

        const float dw0 = has_dyn ? ink_load_f32(dyn_w, dyn_base + 0, dyn_dtype) : 0.0f;
        float acc[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[k] = (sconv_w[static_cast<int64_t>(c0 + k) * K_conv + 0] + dw0) * x0[k];
        }

        for (int l = 1; l < K_conv; ++l) {
            const int st = src_tok[l];
            float xl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (st >= 0) {
                const uint2 xl_u2 = *reinterpret_cast<const uint2*>(
                    kv_bf16 + static_cast<int64_t>(st) * kv_row_stride + c0);
                const float2 xa = ink_bf16x2_to_f2(xl_u2.x);
                const float2 xb = ink_bf16x2_to_f2(xl_u2.y);
                xl[0] = xa.x; xl[1] = xa.y; xl[2] = xb.x; xl[3] = xb.y;
            } else if (st == -1) {
                const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                const int64_t lag_off = (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * C_kv + c0;
                if (conv_dtype == 2) {
                    const uint2 xl_u2 = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const __nv_bfloat16*>(conv_buf) + lag_off);
                    const float2 xa = ink_bf16x2_to_f2(xl_u2.x);
                    const float2 xb = ink_bf16x2_to_f2(xl_u2.y);
                    xl[0] = xa.x; xl[1] = xa.y; xl[2] = xb.x; xl[3] = xb.y;
                } else if (conv_dtype == 0) {
                    const float4 xf4 = *reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(conv_buf) + lag_off);
                    xl[0] = xf4.x; xl[1] = xf4.y; xl[2] = xf4.z; xl[3] = xf4.w;
                } else {
                    xl[0] = ink_load_f32(conv_buf, lag_off + 0, conv_dtype);
                    xl[1] = ink_load_f32(conv_buf, lag_off + 1, conv_dtype);
                    xl[2] = ink_load_f32(conv_buf, lag_off + 2, conv_dtype);
                    xl[3] = ink_load_f32(conv_buf, lag_off + 3, conv_dtype);
                }
            }
            const float dwl = has_dyn ? ink_load_f32(dyn_w, dyn_base + l, dyn_dtype) : 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[k] = fmaf(sconv_w[static_cast<int64_t>(c0 + k) * K_conv + l] + dwl, xl[k], acc[k]);
            }
        }

        if (write_conv_inline && pos_m >= 0) {
            const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
            const int64_t cur_off = (slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * C_kv + c0;
            if (conv_dtype == 2) {
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(conv_buf) + cur_off) = x0_u2;
            } else if (conv_dtype == 0) {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(conv_buf) + cur_off) =
                    make_float4(x0[0], x0[1], x0[2], x0[3]);
            } else {
                ink_store_f32(conv_buf, cur_off + 0, x0[0], conv_dtype);
                ink_store_f32(conv_buf, cur_off + 1, x0[1], conv_dtype);
                ink_store_f32(conv_buf, cur_off + 2, x0[2], conv_dtype);
                ink_store_f32(conv_buf, cur_off + 3, x0[3], conv_dtype);
            }
        }

        float cv[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cv[k] = ink_round_dtype((acc[k] + x0[k]) * out_scale, 2);
        }
        const float sq = fmaf(cv[0], cv[0], fmaf(cv[1], cv[1], fmaf(cv[2], cv[2], cv[3] * cv[3])));
        const float tot_sq = ink_warp_sum(sq);
        const float mult = is_v
            ? rsqrtf(tot_sq * (1.0f / 128.0f) + eps)
            : fminf(qk_clip_thresh / (sqrtf(tot_sq) + 1e-6f), 1.0f);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cv[k] = ink_round_dtype(cv[k] * mult, 2);
        }

        if (!update_cache || pos_m < 0) return;

        const int64_t write_pos = is_ring_cache ? (pos_m % cache_len) : pos_m;
        const int64_t token_head_idx = (slot_m * H_kv + h_kv) * cache_len + write_pos;
        if (kv_mode == KV_MODE_UNCOMPRESSED && cache_dtype == 2 && ink_is_aligned16(kv_cache)) {
            uint2 out_u2;
            out_u2.x = ink_f2_to_bf16x2_u32(cv[0], cv[1]);
            out_u2.y = ink_f2_to_bf16x2_u32(cv[2], cv[3]);
            reinterpret_cast<uint2*>(
                reinterpret_cast<__nv_bfloat16*>(kv_cache) + token_head_idx * 128)[lane] = out_u2;
            ink_pdl_trigger_launch_completion();
            return;
        }
        reinterpret_cast<float4*>(sh_vec)[lane] = make_float4(cv[0], cv[1], cv[2], cv[3]);
        __syncwarp();
    } else {
        float sq = 0.0f;

        for (int d = lane; d < D; d += kWarpSize) {
            const int c = h_kv * D + d;
            const float x0 = ink_load_f32(kv_raw, static_cast<int64_t>(m) * kv_row_stride + c, kv_dtype);
            float w0 = sconv_w[static_cast<int64_t>(c) * K_conv + 0];
            if (has_dyn) {
                w0 += ink_load_f32(dyn_w, dyn_base + 0, dyn_dtype);
            }
            float acc = w0 * x0;
            for (int l = 1; l < K_conv; ++l) {
                float xl = 0.0f;
                const int st = src_tok[l];
                if (st >= 0) {
                    xl = ink_load_f32(kv_raw, static_cast<int64_t>(st) * kv_row_stride + c, kv_dtype);
                } else if (st == -1) {
                    const int64_t p_lag = pos_m - l;
                    const int64_t ring_lag = p_lag % static_cast<int64_t>(conv_cap);
                    xl = ink_load_f32(
                        conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * C_kv + c, conv_dtype);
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
                ink_store_f32(
                    conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * C_kv + c, x0, conv_dtype);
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
    }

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
    } else if (kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) {
        if (use_r4_fwht) {
            ink_fwht_warp_smem(sh_vec, D, lane);
        }
        const int n_groups = D >> 5;
        void* dst_scales = (scale_dtype == 0)
            ? static_cast<void*>(reinterpret_cast<float*>(kv_scales) + token_head_idx * n_groups)
            : (scale_dtype == 1)
                ? static_cast<void*>(reinterpret_cast<__half*>(kv_scales) + token_head_idx * n_groups)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(kv_scales) + token_head_idx * n_groups);
        if (kv_mode == KV_MODE_R4K_R2V && is_v) {
            uint8_t* dst_packed_r2 = reinterpret_cast<uint8_t*>(kv_cache) + token_head_idx * (D >> 2);
            ink_r2_pack_warp(sh_vec, dst_packed_r2, dst_scales, scale_dtype, D, lane);
        } else {
            uint8_t* dst_packed = reinterpret_cast<uint8_t*>(kv_cache) + token_head_idx * (D >> 1);
            ink_r4_pack_warp(sh_vec, dst_packed, dst_scales, scale_dtype, D, lane);
        }
    }
    ink_pdl_trigger_launch_completion();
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
    // KV_MODE_R4KV_4BIT (and K of KV_MODE_R4K_R2V)
    const uint8_t packed = reinterpret_cast<const uint8_t*>(cache)[token_head_idx * (D >> 1) + (d >> 1)];
    const uint32_t nib = (d & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
    const float q_val = static_cast<float>(static_cast<int>(nib) - 8);
    const float sc = ink_load_f32(scales, token_head_idx * (D >> 5) + (d >> 5), scale_dtype);
    return q_val * sc;
}

__device__ __forceinline__ float ink_decode_r2_elem(
    const void* __restrict__ cache,
    const void* __restrict__ scales,
    int scale_dtype,
    int64_t token_head_idx,
    int D,
    int d) {
    const uint8_t packed = reinterpret_cast<const uint8_t*>(cache)[token_head_idx * (D >> 2) + (d >> 2)];
    const uint32_t code = (packed >> ((d & 3) * 2)) & 0x3u;
    const float sc = ink_load_f32(scales, token_head_idx * (D >> 5) + (d >> 5), scale_dtype);
    return (static_cast<float>(code) - 1.5f) * sc;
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
    int64_t sink_row_stride,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    int64_t gate_row_stride,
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

    const bool do_r4_fwht = ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht);
    if (do_r4_fwht && warp_id == 0) {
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
            } else if (kv_mode == KV_MODE_R4K_R2V) {
                const uint16_t kp = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(k_cache) + th_idx * 64 + (d0 >> 1));
                const uint8_t vp = reinterpret_cast<const uint8_t*>(v_cache)[th_idx * 32 + lane];
                const int64_t sc_idx = th_idx * 4 + (d0 >> 5);
                const float ksc = ink_load_f32(k_scales, sc_idx, scale_dtype);
                const float vsc = ink_load_f32(v_scales, sc_idx, scale_dtype);
                k0 = static_cast<float>(static_cast<int>(kp & 0xFu) - 8) * ksc;
                k1 = static_cast<float>(static_cast<int>((kp >> 4) & 0xFu) - 8) * ksc;
                k2 = static_cast<float>(static_cast<int>((kp >> 8) & 0xFu) - 8) * ksc;
                k3 = static_cast<float>(static_cast<int>((kp >> 12) & 0xFu) - 8) * ksc;
                v0 = (static_cast<float>(vp & 0x3u) - 1.5f) * vsc;
                v1 = (static_cast<float>((vp >> 2) & 0x3u) - 1.5f) * vsc;
                v2 = (static_cast<float>((vp >> 4) & 0x3u) - 1.5f) * vsc;
                v3 = (static_cast<float>((vp >> 6) & 0x3u) - 1.5f) * vsc;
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
                const float vv = (kv_mode == KV_MODE_R4K_R2V)
                    ? ink_decode_r2_elem(v_cache, v_scales, scale_dtype, th_idx, D, d)
                    : ink_decode_kv_elem(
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
    const float sink = ink_load_f32(sinks, static_cast<int64_t>(m) * sink_row_stride + h, sink_dtype);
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

    if (do_r4_fwht && warp_id == 0) {
        ink_fwht_warp_smem(sh_q, D, lane);
    }
    __syncthreads();

    const int64_t out_base = (static_cast<int64_t>(m) * H_q + h) * D;
    const int64_t gate_base = static_cast<int64_t>(m) * gate_row_stride + static_cast<int64_t>(h) * D;
    for (int d = tid; d < D; d += kAttnThreads) {
        float val = sh_q[d];
        if (gate_attn != nullptr) {
            val *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d, gate_dtype));
        }
        ink_store_f32(final_out, out_base + d, val, out_dtype);
    }
}

__device__ __forceinline__ int64_t ink_advance_cache_idx(
    int64_t cache_idx, int64_t step, int64_t cache_len, bool is_ring_cache) {
    cache_idx += step;
    if (is_ring_cache) {
        while (cache_idx >= cache_len) {
            cache_idx -= cache_len;
        }
    }
    return cache_idx;
}

struct InkR4kvRaw {
    uint16_t kp;
    uint16_t vp;
    uint32_t sc_lo;
    uint32_t sc_hi;
};

__device__ __forceinline__ InkR4kvRaw ink_r4kv_load_raw(
    const uint8_t* __restrict__ k_u8,
    const uint8_t* __restrict__ v_u8,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    int scale_dtype,
    int64_t th_idx,
    int lane,
    int d0_half) {
    InkR4kvRaw raw;
    raw.kp = ink_ldg_noalloc_u16(k_u8 + th_idx * 64 + d0_half);
    raw.vp = ink_ldg_noalloc_u16(v_u8 + th_idx * 64 + d0_half);
    raw.sc_lo = 0u;
    raw.sc_hi = 0u;
    if (k_scales != nullptr && v_scales != nullptr) {
        if (scale_dtype == 1 || scale_dtype == 2) {
            if (lane == 0) {
                const uint2 ks = ink_ldg_noalloc_u2(
                    reinterpret_cast<const uint16_t*>(k_scales) + th_idx * 4);
                raw.sc_lo = ks.x;
                raw.sc_hi = ks.y;
            } else if (lane == 1) {
                const uint2 vs = ink_ldg_noalloc_u2(
                    reinterpret_cast<const uint16_t*>(v_scales) + th_idx * 4);
                raw.sc_lo = vs.x;
                raw.sc_hi = vs.y;
            }
        } else {
            if (lane < 4) {
                raw.sc_lo = __float_as_uint(
                    reinterpret_cast<const float*>(k_scales)[th_idx * 4 + lane]);
            } else if (lane < 8) {
                raw.sc_lo = __float_as_uint(
                    reinterpret_cast<const float*>(v_scales)[th_idx * 4 + (lane - 4)]);
            }
        }
    }
    return raw;
}

__device__ __forceinline__ void ink_r4kv_decode_raw(
    const InkR4kvRaw& raw,
    bool has_scales,
    int scale_dtype,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    float ksc = 1.0f;
    float vsc = 1.0f;
    if (has_scales) {
        const int grp = lane >> 3;
        if (scale_dtype == 1 || scale_dtype == 2) {
            const uint32_t ks_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 0);
            const uint32_t ks_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 0);
            const uint32_t vs_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 1);
            const uint32_t vs_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 1);
            const uint32_t kp2 = (grp < 2) ? ks_lo : ks_hi;
            const uint32_t vp2 = (grp < 2) ? vs_lo : vs_hi;
            const float2 kf = (scale_dtype == 1) ? ink_fp16x2_to_f2(kp2) : ink_bf16x2_to_f2(kp2);
            const float2 vf = (scale_dtype == 1) ? ink_fp16x2_to_f2(vp2) : ink_bf16x2_to_f2(vp2);
            ksc = ((grp & 1) == 0) ? kf.x : kf.y;
            vsc = ((grp & 1) == 0) ? vf.x : vf.y;
        } else {
            ksc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp));
            vsc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp + 4));
        }
    }
    k0 = static_cast<float>(static_cast<int>(raw.kp & 0xFu) - 8) * ksc;
    k1 = static_cast<float>(static_cast<int>((raw.kp >> 4) & 0xFu) - 8) * ksc;
    k2 = static_cast<float>(static_cast<int>((raw.kp >> 8) & 0xFu) - 8) * ksc;
    k3 = static_cast<float>(static_cast<int>((raw.kp >> 12) & 0xFu) - 8) * ksc;
    v0 = static_cast<float>(static_cast<int>(raw.vp & 0xFu) - 8) * vsc;
    v1 = static_cast<float>(static_cast<int>((raw.vp >> 4) & 0xFu) - 8) * vsc;
    v2 = static_cast<float>(static_cast<int>((raw.vp >> 8) & 0xFu) - 8) * vsc;
    v3 = static_cast<float>(static_cast<int>((raw.vp >> 12) & 0xFu) - 8) * vsc;
}

struct InkR4kR2vRaw {
    uint16_t kp;
    uint8_t vp;
    uint32_t sc_lo;
    uint32_t sc_hi;
};

__device__ __forceinline__ InkR4kR2vRaw ink_r4k_r2v_load_raw(
    const uint8_t* __restrict__ k_u8,
    const uint8_t* __restrict__ v_u8,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    int scale_dtype,
    int64_t th_idx,
    int lane,
    int d0_half) {
    InkR4kR2vRaw raw;
    raw.kp = ink_ldg_noalloc_u16(k_u8 + th_idx * 64 + d0_half);
    raw.vp = v_u8[th_idx * 32 + lane];
    raw.sc_lo = 0u;
    raw.sc_hi = 0u;
    if (k_scales != nullptr && v_scales != nullptr) {
        if (scale_dtype == 1 || scale_dtype == 2) {
            if (lane == 0) {
                const uint2 ks = ink_ldg_noalloc_u2(
                    reinterpret_cast<const uint16_t*>(k_scales) + th_idx * 4);
                raw.sc_lo = ks.x;
                raw.sc_hi = ks.y;
            } else if (lane == 1) {
                const uint2 vs = ink_ldg_noalloc_u2(
                    reinterpret_cast<const uint16_t*>(v_scales) + th_idx * 4);
                raw.sc_lo = vs.x;
                raw.sc_hi = vs.y;
            }
        } else {
            if (lane < 4) {
                raw.sc_lo = __float_as_uint(
                    reinterpret_cast<const float*>(k_scales)[th_idx * 4 + lane]);
            } else if (lane < 8) {
                raw.sc_lo = __float_as_uint(
                    reinterpret_cast<const float*>(v_scales)[th_idx * 4 + (lane - 4)]);
            }
        }
    }
    return raw;
}

__device__ __forceinline__ void ink_r4k_r2v_decode_raw(
    const InkR4kR2vRaw& raw,
    bool has_scales,
    int scale_dtype,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    float ksc = 1.0f;
    float vsc = 1.0f;
    if (has_scales) {
        const int grp = lane >> 3;
        if (scale_dtype == 1 || scale_dtype == 2) {
            const uint32_t ks_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 0);
            const uint32_t ks_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 0);
            const uint32_t vs_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 1);
            const uint32_t vs_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 1);
            const uint32_t kp2 = (grp < 2) ? ks_lo : ks_hi;
            const uint32_t vp2 = (grp < 2) ? vs_lo : vs_hi;
            const float2 kf = (scale_dtype == 1) ? ink_fp16x2_to_f2(kp2) : ink_bf16x2_to_f2(kp2);
            const float2 vf = (scale_dtype == 1) ? ink_fp16x2_to_f2(vp2) : ink_bf16x2_to_f2(vp2);
            ksc = ((grp & 1) == 0) ? kf.x : kf.y;
            vsc = ((grp & 1) == 0) ? vf.x : vf.y;
        } else {
            ksc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp));
            vsc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp + 4));
        }
    }
    k0 = static_cast<float>(static_cast<int>(raw.kp & 0xFu) - 8) * ksc;
    k1 = static_cast<float>(static_cast<int>((raw.kp >> 4) & 0xFu) - 8) * ksc;
    k2 = static_cast<float>(static_cast<int>((raw.kp >> 8) & 0xFu) - 8) * ksc;
    k3 = static_cast<float>(static_cast<int>((raw.kp >> 12) & 0xFu) - 8) * ksc;
    v0 = (static_cast<float>(raw.vp & 0x3u) - 1.5f) * vsc;
    v1 = (static_cast<float>((raw.vp >> 2) & 0x3u) - 1.5f) * vsc;
    v2 = (static_cast<float>((raw.vp >> 4) & 0x3u) - 1.5f) * vsc;
    v3 = (static_cast<float>((raw.vp >> 6) & 0x3u) - 1.5f) * vsc;
}

struct InkFp8Raw {
    uint32_t kr;
    uint32_t vr;
    uint32_t sc_lo;
    uint32_t sc_hi;
};

__device__ __forceinline__ InkFp8Raw ink_fp8_load_raw(
    const uint8_t* __restrict__ k_u8,
    const uint8_t* __restrict__ v_u8,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    int scale_dtype,
    bool scale_per_group32,
    int64_t th_idx,
    int lane,
    int d0) {
    InkFp8Raw raw;
    raw.kr = ink_ldg_noalloc_u32(k_u8 + th_idx * 128 + d0);
    raw.vr = ink_ldg_noalloc_u32(v_u8 + th_idx * 128 + d0);
    raw.sc_lo = 0u;
    raw.sc_hi = 0u;
    if (k_scales != nullptr && v_scales != nullptr) {
        if (scale_per_group32) {
            if (scale_dtype == 1 || scale_dtype == 2) {
                if (lane == 0) {
                    const uint2 ks = ink_ldg_noalloc_u2(
                        reinterpret_cast<const uint16_t*>(k_scales) + th_idx * 4);
                    raw.sc_lo = ks.x;
                    raw.sc_hi = ks.y;
                } else if (lane == 1) {
                    const uint2 vs = ink_ldg_noalloc_u2(
                        reinterpret_cast<const uint16_t*>(v_scales) + th_idx * 4);
                    raw.sc_lo = vs.x;
                    raw.sc_hi = vs.y;
                }
            } else {
                if (lane < 4) {
                    raw.sc_lo = __float_as_uint(
                        reinterpret_cast<const float*>(k_scales)[th_idx * 4 + lane]);
                } else if (lane < 8) {
                    raw.sc_lo = __float_as_uint(
                        reinterpret_cast<const float*>(v_scales)[th_idx * 4 + (lane - 4)]);
                }
            }
        } else {
            if (lane == 0) {
                raw.sc_lo = __float_as_uint(ink_load_f32(k_scales, th_idx, scale_dtype));
            } else if (lane == 1) {
                raw.sc_lo = __float_as_uint(ink_load_f32(v_scales, th_idx, scale_dtype));
            }
        }
    }
    return raw;
}

__device__ __forceinline__ void ink_fp8_decode_raw(
    const InkFp8Raw& raw,
    bool has_scales,
    int scale_dtype,
    bool scale_per_group32,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    float ksc = 1.0f;
    float vsc = 1.0f;
    if (has_scales) {
        if (scale_per_group32) {
            const int grp = lane >> 3;
            if (scale_dtype == 1 || scale_dtype == 2) {
                const uint32_t ks_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 0);
                const uint32_t ks_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 0);
                const uint32_t vs_lo = __shfl_sync(0xFFFFFFFFu, raw.sc_lo, 1);
                const uint32_t vs_hi = __shfl_sync(0xFFFFFFFFu, raw.sc_hi, 1);
                const uint32_t kp2 = (grp < 2) ? ks_lo : ks_hi;
                const uint32_t vp2 = (grp < 2) ? vs_lo : vs_hi;
                const float2 kf = (scale_dtype == 1) ? ink_fp16x2_to_f2(kp2) : ink_bf16x2_to_f2(kp2);
                const float2 vf = (scale_dtype == 1) ? ink_fp16x2_to_f2(vp2) : ink_bf16x2_to_f2(vp2);
                ksc = ((grp & 1) == 0) ? kf.x : kf.y;
                vsc = ((grp & 1) == 0) ? vf.x : vf.y;
            } else {
                ksc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp));
                vsc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, grp + 4));
            }
        } else {
            ksc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, 0));
            vsc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, raw.sc_lo, 1));
        }
    }
    const float2 kf0 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.kr & 0xFFFFu));
    const float2 kf1 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.kr >> 16));
    const float2 vf0 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.vr & 0xFFFFu));
    const float2 vf1 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.vr >> 16));
    k0 = kf0.x * ksc; k1 = kf0.y * ksc; k2 = kf1.x * ksc; k3 = kf1.y * ksc;
    v0 = vf0.x * vsc; v1 = vf0.y * vsc; v2 = vf1.x * vsc; v3 = vf1.y * vsc;
}

struct InkU2Raw {
    uint2 kr;
    uint2 vr;
};

__device__ __forceinline__ InkU2Raw ink_u2_load_raw(
    const uint16_t* __restrict__ k_u16,
    const uint16_t* __restrict__ v_u16,
    int64_t th_idx,
    int d0) {
    InkU2Raw raw;
    raw.kr = ink_ldg_noalloc_u2(k_u16 + th_idx * 128 + d0);
    raw.vr = ink_ldg_noalloc_u2(v_u16 + th_idx * 128 + d0);
    return raw;
}

__device__ __forceinline__ void ink_u2_decode_raw(
    const InkU2Raw& raw,
    int cache_dtype,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const float2 kf0 = (cache_dtype == 1) ? ink_fp16x2_to_f2(raw.kr.x) : ink_bf16x2_to_f2(raw.kr.x);
    const float2 kf1 = (cache_dtype == 1) ? ink_fp16x2_to_f2(raw.kr.y) : ink_bf16x2_to_f2(raw.kr.y);
    const float2 vf0 = (cache_dtype == 1) ? ink_fp16x2_to_f2(raw.vr.x) : ink_bf16x2_to_f2(raw.vr.x);
    const float2 vf1 = (cache_dtype == 1) ? ink_fp16x2_to_f2(raw.vr.y) : ink_bf16x2_to_f2(raw.vr.y);
    k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
    v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
}

struct InkF4Raw {
    uint4 kf;
    uint4 vf;
};

__device__ __forceinline__ InkF4Raw ink_f4_load_raw(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    int64_t th_idx,
    int d0) {
    InkF4Raw raw;
    raw.kf = ink_ldg_noalloc_u4(k_f32 + th_idx * 128 + d0);
    raw.vf = ink_ldg_noalloc_u4(v_f32 + th_idx * 128 + d0);
    return raw;
}

__device__ __forceinline__ void ink_f4_decode_raw(
    const InkF4Raw& raw,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    k0 = __uint_as_float(raw.kf.x);
    k1 = __uint_as_float(raw.kf.y);
    k2 = __uint_as_float(raw.kf.z);
    k3 = __uint_as_float(raw.kf.w);
    v0 = __uint_as_float(raw.vf.x);
    v1 = __uint_as_float(raw.vf.y);
    v2 = __uint_as_float(raw.vf.z);
    v3 = __uint_as_float(raw.vf.w);
}

template <int G>
__device__ __forceinline__ void ink_gqa_accum_no_rel(
    const float (&q0)[G], const float (&q1)[G], const float (&q2)[G], const float (&q3)[G],
    float k0, float k1, float k2, float k3,
    float v0, float v1, float v2, float v3,
    float (&m_w)[G], float (&l_w)[G],
    float (&a0)[G], float (&a1)[G], float (&a2)[G], float (&a3)[G]) {
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float dot = fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3)));
        const float score = ink_warp_sum(dot);
        const float m_new = fmaxf(m_w[g], score);
        const float alpha = (l_w[g] > 0.0f) ? exp2f(m_w[g] - m_new) : 0.0f;
        const float p_wt = exp2f(score - m_new);
        l_w[g] = l_w[g] * alpha + p_wt;
        a0[g] = fmaf(p_wt, v0, a0[g] * alpha);
        a1[g] = fmaf(p_wt, v1, a1[g] * alpha);
        a2[g] = fmaf(p_wt, v2, a2[g] * alpha);
        a3[g] = fmaf(p_wt, v3, a3[g] * alpha);
        m_w[g] = m_new;
    }
}

__device__ __forceinline__ void ink_load_kv_d128_4(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    int cache_dtype,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    int scale_dtype,
    bool scale_per_group32,
    int kv_mode,
    int64_t th_idx,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const int d0 = lane * 4;
    if (kv_mode == KV_MODE_UNCOMPRESSED && (cache_dtype == 2 || cache_dtype == 1)) {
        const InkU2Raw raw = ink_u2_load_raw(
            reinterpret_cast<const uint16_t*>(k_cache),
            reinterpret_cast<const uint16_t*>(v_cache),
            th_idx, d0);
        ink_u2_decode_raw(raw, cache_dtype, k0, k1, k2, k3, v0, v1, v2, v3);
    } else if (kv_mode == KV_MODE_FP8_E4M3) {
        const InkFp8Raw raw = ink_fp8_load_raw(
            reinterpret_cast<const uint8_t*>(k_cache),
            reinterpret_cast<const uint8_t*>(v_cache),
            k_scales, v_scales, scale_dtype, scale_per_group32, th_idx, lane, d0);
        ink_fp8_decode_raw(
            raw, (k_scales != nullptr && v_scales != nullptr),
            scale_dtype, scale_per_group32, lane,
            k0, k1, k2, k3, v0, v1, v2, v3);
    } else if (kv_mode == KV_MODE_R4KV_4BIT) {
        const InkR4kvRaw raw = ink_r4kv_load_raw(
            reinterpret_cast<const uint8_t*>(k_cache),
            reinterpret_cast<const uint8_t*>(v_cache),
            k_scales, v_scales, scale_dtype, th_idx, lane, d0 >> 1);
        ink_r4kv_decode_raw(
            raw, (k_scales != nullptr && v_scales != nullptr),
            scale_dtype, lane,
            k0, k1, k2, k3, v0, v1, v2, v3);
    } else if (kv_mode == KV_MODE_R4K_R2V) {
        const InkR4kR2vRaw raw = ink_r4k_r2v_load_raw(
            reinterpret_cast<const uint8_t*>(k_cache),
            reinterpret_cast<const uint8_t*>(v_cache),
            k_scales, v_scales, scale_dtype, th_idx, lane, d0 >> 1);
        ink_r4k_r2v_decode_raw(
            raw, (k_scales != nullptr && v_scales != nullptr),
            scale_dtype, lane,
            k0, k1, k2, k3, v0, v1, v2, v3);
    } else if (kv_mode == KV_MODE_UNCOMPRESSED && cache_dtype == 0) {
        const InkF4Raw raw = ink_f4_load_raw(
            reinterpret_cast<const float*>(k_cache),
            reinterpret_cast<const float*>(v_cache),
            th_idx, d0);
        ink_f4_decode_raw(raw, k0, k1, k2, k3, v0, v1, v2, v3);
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
}

struct InkR4kvBlock8 {
    uint4 ku4;
    uint4 vu4;
    uint32_t sc_lo;
    uint32_t sc_hi;
};

__device__ __forceinline__ InkR4kvBlock8 ink_r4kv_load_block8(
    const uint8_t* __restrict__ k_u8,
    const uint8_t* __restrict__ v_u8,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    int64_t tok_base,
    int lane) {
    InkR4kvBlock8 blk;
    const int64_t byte_off = tok_base * 64LL + static_cast<int64_t>(lane) * 16LL;
    blk.ku4 = ink_ldg_noalloc_u4(k_u8 + byte_off);
    blk.vu4 = ink_ldg_noalloc_u4(v_u8 + byte_off);
    blk.sc_lo = 0u;
    blk.sc_hi = 0u;
    if (lane < 8) {
        const uint2 ks = ink_ldg_noalloc_u2(k_sc_u16 + (tok_base + static_cast<int64_t>(lane)) * 4LL);
        blk.sc_lo = ks.x;
        blk.sc_hi = ks.y;
    } else if (lane < 16) {
        const uint2 vs = ink_ldg_noalloc_u2(v_sc_u16 + (tok_base + static_cast<int64_t>(lane - 8)) * 4LL);
        blk.sc_lo = vs.x;
        blk.sc_hi = vs.y;
    }
    return blk;
}

__device__ __forceinline__ void ink_r4kv_decode_block8_tok(
    const InkR4kvBlock8& blk,
    int tok_idx,
    int scale_dtype,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const int src_lane = (tok_idx << 2) + (lane >> 3);
    const uint32_t kx = __shfl_sync(0xFFFFFFFFu, blk.ku4.x, src_lane);
    const uint32_t ky = __shfl_sync(0xFFFFFFFFu, blk.ku4.y, src_lane);
    const uint32_t kz = __shfl_sync(0xFFFFFFFFu, blk.ku4.z, src_lane);
    const uint32_t kw = __shfl_sync(0xFFFFFFFFu, blk.ku4.w, src_lane);
    const uint32_t vx = __shfl_sync(0xFFFFFFFFu, blk.vu4.x, src_lane);
    const uint32_t vy = __shfl_sync(0xFFFFFFFFu, blk.vu4.y, src_lane);
    const uint32_t vz = __shfl_sync(0xFFFFFFFFu, blk.vu4.z, src_lane);
    const uint32_t vw = __shfl_sync(0xFFFFFFFFu, blk.vu4.w, src_lane);

    const int w_sel = (lane >> 1) & 3;
    const uint32_t ku32 = (w_sel == 0) ? kx : ((w_sel == 1) ? ky : ((w_sel == 2) ? kz : kw));
    const uint32_t vu32 = (w_sel == 0) ? vx : ((w_sel == 1) ? vy : ((w_sel == 2) ? vz : vw));
    const uint32_t kp = (lane & 1) ? (ku32 >> 16) : (ku32 & 0xFFFFu);
    const uint32_t vp = (lane & 1) ? (vu32 >> 16) : (vu32 & 0xFFFFu);

    const int grp = lane >> 3;
    const uint32_t ks_lo = __shfl_sync(0xFFFFFFFFu, blk.sc_lo, tok_idx);
    const uint32_t ks_hi = __shfl_sync(0xFFFFFFFFu, blk.sc_hi, tok_idx);
    const uint32_t vs_lo = __shfl_sync(0xFFFFFFFFu, blk.sc_lo, 8 + tok_idx);
    const uint32_t vs_hi = __shfl_sync(0xFFFFFFFFu, blk.sc_hi, 8 + tok_idx);
    const uint32_t kp2 = (grp < 2) ? ks_lo : ks_hi;
    const uint32_t vp2 = (grp < 2) ? vs_lo : vs_hi;
    const float2 kf = (scale_dtype == 1) ? ink_fp16x2_to_f2(kp2) : ink_bf16x2_to_f2(kp2);
    const float2 vf = (scale_dtype == 1) ? ink_fp16x2_to_f2(vp2) : ink_bf16x2_to_f2(vp2);
    const float ksc = ((grp & 1) == 0) ? kf.x : kf.y;
    const float vsc = ((grp & 1) == 0) ? vf.x : vf.y;

    k0 = static_cast<float>(static_cast<int>(kp & 0xFu) - 8) * ksc;
    k1 = static_cast<float>(static_cast<int>((kp >> 4) & 0xFu) - 8) * ksc;
    k2 = static_cast<float>(static_cast<int>((kp >> 8) & 0xFu) - 8) * ksc;
    k3 = static_cast<float>(static_cast<int>((kp >> 12) & 0xFu) - 8) * ksc;
    v0 = static_cast<float>(static_cast<int>(vp & 0xFu) - 8) * vsc;
    v1 = static_cast<float>(static_cast<int>((vp >> 4) & 0xFu) - 8) * vsc;
    v2 = static_cast<float>(static_cast<int>((vp >> 8) & 0xFu) - 8) * vsc;
    v3 = static_cast<float>(static_cast<int>((vp >> 12) & 0xFu) - 8) * vsc;
}

struct InkR4kR2vBlock8 {
    uint4 ku4;
    uint2 vu2;
    uint32_t sc_lo;
    uint32_t sc_hi;
};

__device__ __forceinline__ InkR4kR2vBlock8 ink_r4k_r2v_load_block8(
    const uint8_t* __restrict__ k_u8,
    const uint8_t* __restrict__ v_u8,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    int64_t tok_base,
    int lane) {
    InkR4kR2vBlock8 blk;
    blk.ku4 = ink_ldg_noalloc_u4(k_u8 + tok_base * 64LL + static_cast<int64_t>(lane) * 16LL);
    blk.vu2 = ink_ldg_noalloc_u2(v_u8 + tok_base * 32LL + static_cast<int64_t>(lane) * 8LL);
    blk.sc_lo = 0u;
    blk.sc_hi = 0u;
    if (lane < 8) {
        const uint2 ks = ink_ldg_noalloc_u2(k_sc_u16 + (tok_base + static_cast<int64_t>(lane)) * 4LL);
        blk.sc_lo = ks.x;
        blk.sc_hi = ks.y;
    } else if (lane < 16) {
        const uint2 vs = ink_ldg_noalloc_u2(v_sc_u16 + (tok_base + static_cast<int64_t>(lane - 8)) * 4LL);
        blk.sc_lo = vs.x;
        blk.sc_hi = vs.y;
    }
    return blk;
}

__device__ __forceinline__ void ink_r4k_r2v_decode_block8_tok(
    const InkR4kR2vBlock8& blk,
    int tok_idx,
    int scale_dtype,
    int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const int src_lane = (tok_idx << 2) + (lane >> 3);
    const uint32_t kx = __shfl_sync(0xFFFFFFFFu, blk.ku4.x, src_lane);
    const uint32_t ky = __shfl_sync(0xFFFFFFFFu, blk.ku4.y, src_lane);
    const uint32_t kz = __shfl_sync(0xFFFFFFFFu, blk.ku4.z, src_lane);
    const uint32_t kw = __shfl_sync(0xFFFFFFFFu, blk.ku4.w, src_lane);
    const uint32_t vx = __shfl_sync(0xFFFFFFFFu, blk.vu2.x, src_lane);
    const uint32_t vy = __shfl_sync(0xFFFFFFFFu, blk.vu2.y, src_lane);

    const int w_sel = (lane >> 1) & 3;
    const uint32_t ku32 = (w_sel == 0) ? kx : ((w_sel == 1) ? ky : ((w_sel == 2) ? kz : kw));
    const uint32_t kp = (lane & 1) ? (ku32 >> 16) : (ku32 & 0xFFFFu);
    const uint32_t vu32 = (lane & 4) ? vy : vx;
    const uint32_t vp = (vu32 >> ((lane & 3) * 8)) & 0xFFu;

    const int grp = lane >> 3;
    const uint32_t ks_lo = __shfl_sync(0xFFFFFFFFu, blk.sc_lo, tok_idx);
    const uint32_t ks_hi = __shfl_sync(0xFFFFFFFFu, blk.sc_hi, tok_idx);
    const uint32_t vs_lo = __shfl_sync(0xFFFFFFFFu, blk.sc_lo, 8 + tok_idx);
    const uint32_t vs_hi = __shfl_sync(0xFFFFFFFFu, blk.sc_hi, 8 + tok_idx);
    const uint32_t kp2 = (grp < 2) ? ks_lo : ks_hi;
    const uint32_t vp2 = (grp < 2) ? vs_lo : vs_hi;
    const float2 kf = (scale_dtype == 1) ? ink_fp16x2_to_f2(kp2) : ink_bf16x2_to_f2(kp2);
    const float2 vf = (scale_dtype == 1) ? ink_fp16x2_to_f2(vp2) : ink_bf16x2_to_f2(vp2);
    const float ksc = ((grp & 1) == 0) ? kf.x : kf.y;
    const float vsc = ((grp & 1) == 0) ? vf.x : vf.y;

    k0 = static_cast<float>(static_cast<int>(kp & 0xFu) - 8) * ksc;
    k1 = static_cast<float>(static_cast<int>((kp >> 4) & 0xFu) - 8) * ksc;
    k2 = static_cast<float>(static_cast<int>((kp >> 8) & 0xFu) - 8) * ksc;
    k3 = static_cast<float>(static_cast<int>((kp >> 12) & 0xFu) - 8) * ksc;
    v0 = (static_cast<float>(vp & 0x3u) - 1.5f) * vsc;
    v1 = (static_cast<float>((vp >> 2) & 0x3u) - 1.5f) * vsc;
    v2 = (static_cast<float>((vp >> 4) & 0x3u) - 1.5f) * vsc;
    v3 = (static_cast<float>((vp >> 6) & 0x3u) - 1.5f) * vsc;
}

// GQA-grouped D=128 split-K FlashDecoding kernel (8 warps/CTA, software-prefetched KV prefix).
template <int G>
__global__ void __launch_bounds__(kGqaAttnThreads, 4)
inkling_splitk_attn_gqa_d128_kernel(
    const void* __restrict__ q_ptr,
    int q_dtype,
    const void* __restrict__ rel_states,
    int rel_dtype,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    const void* __restrict__ sinks,
    int sink_dtype,
    int64_t sink_row_stride,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    int64_t gate_row_stride,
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
    int d_rel,
    int rel_extent,
    int64_t cache_len,
    int64_t sliding_window,
    int kv_mode,
    bool is_ring_cache,
    bool use_r4_fwht,
    float attn_scale,
    int S,
    int g_tiles,
    int G_total) {
    const int s = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int h_kv = by / g_tiles;
    const int g_tile_idx = by - h_kv * g_tiles;
    const int m = static_cast<int>(blockIdx.z);
    if (s >= S || h_kv >= H_kv || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h_base = h_kv * G_total + g_tile_idx * G;

    __shared__ float sh_q[G][128];
    __shared__ float sh_rel[G][kMaxRelDim];
    __shared__ float sh_warp_m[G][kGqaAttnWarps];
    __shared__ float sh_warp_l[G][kGqaAttnWarps];
    __shared__ float sh_warp_o[G][kGqaAttnWarps][128];

    ink_pdl_wait_dependents();

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = h_base + g;
        if (tid < 128) {
            const int64_t q_base = (static_cast<int64_t>(m) * H_q + h) * 128;
            sh_q[g][tid] = ink_load_f32(q_ptr, q_base + tid, q_dtype);
        }
        const int64_t r_base = (static_cast<int64_t>(m) * H_q + h) * d_rel;
        for (int r = tid; r < d_rel; r += kGqaAttnThreads) {
            sh_rel[g][r] = ink_load_f32(rel_states, r_base + r, rel_dtype) * kLog2e;
        }
    }
    __syncthreads();

    const bool do_r4_fwht = ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht);
    if (do_r4_fwht) {
        if (warp_id < G) {
            ink_fwht_warp_smem(sh_q[warp_id], 128, lane);
        }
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
    const int64_t p0_c = (p0 < p1) ? p0 : p1;
    const int64_t rel_bound = (rel_extent > 0) ? (q_pos - static_cast<int64_t>(rel_extent) + 1) : p1;
    const int64_t rel_start = (rel_bound <= p0_c) ? p0_c : ((rel_bound < p1) ? rel_bound : p1);

    const int64_t slot_head_base = (slot_m * H_kv + h_kv) * cache_len;
    const int d0 = lane * 4;
    const float q_scale = attn_scale * kLog2e;
    const bool has_scales = (k_scales != nullptr && v_scales != nullptr);

    float q0[G], q1[G], q2[G], q3[G];
    float a0[G], a1[G], a2[G], a3[G];
    float m_w[G], l_w[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        q0[g] = sh_q[g][d0 + 0] * q_scale;
        q1[g] = sh_q[g][d0 + 1] * q_scale;
        q2[g] = sh_q[g][d0 + 2] * q_scale;
        q3[g] = sh_q[g][d0 + 3] * q_scale;
        a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
        m_w[g] = -FLT_MAX;
        l_w[g] = 0.0f;
    }

    // Prefix [p0_c, rel_start): dist >= rel_extent, so relative position bias is identically zero.
    int64_t p_no_rel = p0_c + warp_id;
    if (p_no_rel < rel_start) {
        int64_t c_cur = is_ring_cache ? (p_no_rel % cache_len) : p_no_rel;
        if (kv_mode == KV_MODE_R4KV_4BIT) {
            const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cache);
            const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cache);
            const int d0_half = d0 >> 1;
            const int64_t prefix_len = rel_start - p0_c;
            const bool can_wide_r4kv =
                !is_ring_cache &&
                has_scales &&
                (scale_dtype == 1 || scale_dtype == 2) &&
                ink_is_aligned16(k_cache) &&
                ink_is_aligned16(v_cache) &&
                ink_is_aligned8(k_scales) &&
                ink_is_aligned8(v_scales) &&
                (prefix_len >= 8);

            if (can_wide_r4kv) {
                const uint16_t* k_sc_u16 = reinterpret_cast<const uint16_t*>(k_scales);
                const uint16_t* v_sc_u16 = reinterpret_cast<const uint16_t*>(v_scales);
                const int64_t n_full = prefix_len >> 3;
                int64_t c = warp_id;
                if (c < n_full) {
                    InkR4kvBlock8 cur = ink_r4kv_load_block8(
                        k_u8, v_u8, k_sc_u16, v_sc_u16,
                        slot_head_base + p0_c + c * 8LL, lane);
                    int64_t c_nxt = c + kGqaAttnWarps;
                    for (; c_nxt < n_full; c_nxt += kGqaAttnWarps) {
                        const InkR4kvBlock8 nxt = ink_r4kv_load_block8(
                            k_u8, v_u8, k_sc_u16, v_sc_u16,
                            slot_head_base + p0_c + c_nxt * 8LL, lane);
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            float k0, k1, k2, k3, v0, v1, v2, v3;
                            ink_r4kv_decode_block8_tok(cur, t, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                            ink_gqa_accum_no_rel<G>(
                                q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                                m_w, l_w, a0, a1, a2, a3);
                        }
                        cur = nxt;
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        ink_r4kv_decode_block8_tok(cur, t, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(
                            q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                            m_w, l_w, a0, a1, a2, a3);
                    }
                }
                const int64_t p_rem = p0_c + n_full * 8LL + warp_id;
                if (p_rem < rel_start) {
                    const InkR4kvRaw rt = ink_r4kv_load_raw(
                        k_u8, v_u8, k_scales, v_scales, scale_dtype,
                        slot_head_base + p_rem, lane, d0_half);
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_r4kv_decode_raw(rt, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                    ink_gqa_accum_no_rel<G>(
                        q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                        m_w, l_w, a0, a1, a2, a3);
                }
            } else {
                // 2-deep software-pipelined, 2x unrolled R4KV loop keeping 2 tokens in flight per warp.
                InkR4kvRaw t0 = ink_r4kv_load_raw(
                    k_u8, v_u8, k_scales, v_scales, scale_dtype,
                    slot_head_base + c_cur, lane, d0_half);
                const int64_t p_tok1 = p_no_rel + kGqaAttnWarps;
                if (p_tok1 >= rel_start) {
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_r4kv_decode_raw(t0, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                    ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                } else {
                    const int64_t c_tok1 = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
                    InkR4kvRaw t1 = ink_r4kv_load_raw(
                        k_u8, v_u8, k_scales, v_scales, scale_dtype,
                        slot_head_base + c_tok1, lane, d0_half);
                    int64_t p_load = p_tok1 + kGqaAttnWarps;
                    int64_t c_load = ink_advance_cache_idx(c_tok1, kGqaAttnWarps, cache_len, is_ring_cache);
                    while (p_load + kGqaAttnWarps < rel_start) {
                        const InkR4kvRaw t2 = ink_r4kv_load_raw(
                            k_u8, v_u8, k_scales, v_scales, scale_dtype,
                            slot_head_base + c_load, lane, d0_half);
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        ink_r4kv_decode_raw(t0, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);

                        const int64_t c_load1 = ink_advance_cache_idx(c_load, kGqaAttnWarps, cache_len, is_ring_cache);
                        const InkR4kvRaw t3 = ink_r4kv_load_raw(
                            k_u8, v_u8, k_scales, v_scales, scale_dtype,
                            slot_head_base + c_load1, lane, d0_half);
                        ink_r4kv_decode_raw(t1, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);

                        t0 = t2;
                        t1 = t3;
                        p_load += 2 * kGqaAttnWarps;
                        c_load = ink_advance_cache_idx(c_load1, kGqaAttnWarps, cache_len, is_ring_cache);
                    }
                    if (p_load < rel_start) {
                        const InkR4kvRaw t2 = ink_r4kv_load_raw(
                            k_u8, v_u8, k_scales, v_scales, scale_dtype,
                            slot_head_base + c_load, lane, d0_half);
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        ink_r4kv_decode_raw(t0, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                        ink_r4kv_decode_raw(t1, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                        ink_r4kv_decode_raw(t2, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                    } else {
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        ink_r4kv_decode_raw(t0, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                        ink_r4kv_decode_raw(t1, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                    }
                }
            }
        } else if (kv_mode == KV_MODE_R4K_R2V) {
            const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cache);
            const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cache);
            const int d0_half = d0 >> 1;
            const int64_t prefix_len = rel_start - p0_c;
            const bool can_wide_r4r2 =
                !is_ring_cache &&
                has_scales &&
                (scale_dtype == 1 || scale_dtype == 2) &&
                ink_is_aligned16(k_cache) &&
                ink_is_aligned8(v_cache) &&
                ink_is_aligned8(k_scales) &&
                ink_is_aligned8(v_scales) &&
                (prefix_len >= 8);

            if (can_wide_r4r2) {
                const uint16_t* k_sc_u16 = reinterpret_cast<const uint16_t*>(k_scales);
                const uint16_t* v_sc_u16 = reinterpret_cast<const uint16_t*>(v_scales);
                const int64_t n_full = prefix_len >> 3;
                int64_t c = warp_id;
                if (c < n_full) {
                    InkR4kR2vBlock8 cur = ink_r4k_r2v_load_block8(
                        k_u8, v_u8, k_sc_u16, v_sc_u16,
                        slot_head_base + p0_c + c * 8LL, lane);
                    int64_t c_nxt = c + kGqaAttnWarps;
                    for (; c_nxt < n_full; c_nxt += kGqaAttnWarps) {
                        const InkR4kR2vBlock8 nxt = ink_r4k_r2v_load_block8(
                            k_u8, v_u8, k_sc_u16, v_sc_u16,
                            slot_head_base + p0_c + c_nxt * 8LL, lane);
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            float k0, k1, k2, k3, v0, v1, v2, v3;
                            ink_r4k_r2v_decode_block8_tok(cur, t, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                            ink_gqa_accum_no_rel<G>(
                                q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                                m_w, l_w, a0, a1, a2, a3);
                        }
                        cur = nxt;
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        ink_r4k_r2v_decode_block8_tok(cur, t, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                        ink_gqa_accum_no_rel<G>(
                            q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                            m_w, l_w, a0, a1, a2, a3);
                    }
                }
                const int64_t p_rem = p0_c + n_full * 8LL + warp_id;
                if (p_rem < rel_start) {
                    const InkR4kR2vRaw rt = ink_r4k_r2v_load_raw(
                        k_u8, v_u8, k_scales, v_scales, scale_dtype,
                        slot_head_base + p_rem, lane, d0_half);
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_r4k_r2v_decode_raw(rt, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                    ink_gqa_accum_no_rel<G>(
                        q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3,
                        m_w, l_w, a0, a1, a2, a3);
                }
            } else {
                InkR4kR2vRaw cur = ink_r4k_r2v_load_raw(
                    k_u8, v_u8, k_scales, v_scales, scale_dtype,
                    slot_head_base + c_cur, lane, d0_half);
                int64_t p_nxt = p_no_rel + kGqaAttnWarps;
                int64_t c_nxt = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
                for (; p_nxt < rel_start; p_nxt += kGqaAttnWarps) {
                    const InkR4kR2vRaw nxt = ink_r4k_r2v_load_raw(
                        k_u8, v_u8, k_scales, v_scales, scale_dtype,
                        slot_head_base + c_nxt, lane, d0_half);
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_r4k_r2v_decode_raw(cur, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                    ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                    cur = nxt;
                    c_nxt = ink_advance_cache_idx(c_nxt, kGqaAttnWarps, cache_len, is_ring_cache);
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                ink_r4k_r2v_decode_raw(cur, has_scales, scale_dtype, lane, k0, k1, k2, k3, v0, v1, v2, v3);
                ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
            }
        } else if (kv_mode == KV_MODE_FP8_E4M3) {
            const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cache);
            const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cache);
            InkFp8Raw cur = ink_fp8_load_raw(
                k_u8, v_u8, k_scales, v_scales, scale_dtype, scale_per_group32,
                slot_head_base + c_cur, lane, d0);
            int64_t p_nxt = p_no_rel + kGqaAttnWarps;
            int64_t c_nxt = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
            for (; p_nxt < rel_start; p_nxt += kGqaAttnWarps) {
                const InkFp8Raw nxt = ink_fp8_load_raw(
                    k_u8, v_u8, k_scales, v_scales, scale_dtype, scale_per_group32,
                    slot_head_base + c_nxt, lane, d0);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                ink_fp8_decode_raw(
                    cur, has_scales, scale_dtype, scale_per_group32, lane,
                    k0, k1, k2, k3, v0, v1, v2, v3);
                ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                cur = nxt;
                c_nxt = ink_advance_cache_idx(c_nxt, kGqaAttnWarps, cache_len, is_ring_cache);
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            ink_fp8_decode_raw(
                cur, has_scales, scale_dtype, scale_per_group32, lane,
                k0, k1, k2, k3, v0, v1, v2, v3);
            ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
        } else if (kv_mode == KV_MODE_UNCOMPRESSED && (cache_dtype == 2 || cache_dtype == 1)) {
            const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_cache);
            const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_cache);
            InkU2Raw cur = ink_u2_load_raw(k_u16, v_u16, slot_head_base + c_cur, d0);
            int64_t p_nxt = p_no_rel + kGqaAttnWarps;
            int64_t c_nxt = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
            for (; p_nxt < rel_start; p_nxt += kGqaAttnWarps) {
                const InkU2Raw nxt = ink_u2_load_raw(k_u16, v_u16, slot_head_base + c_nxt, d0);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                ink_u2_decode_raw(cur, cache_dtype, k0, k1, k2, k3, v0, v1, v2, v3);
                ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                cur = nxt;
                c_nxt = ink_advance_cache_idx(c_nxt, kGqaAttnWarps, cache_len, is_ring_cache);
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            ink_u2_decode_raw(cur, cache_dtype, k0, k1, k2, k3, v0, v1, v2, v3);
            ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
        } else if (kv_mode == KV_MODE_UNCOMPRESSED && cache_dtype == 0) {
            const float* k_f32 = reinterpret_cast<const float*>(k_cache);
            const float* v_f32 = reinterpret_cast<const float*>(v_cache);
            InkF4Raw cur = ink_f4_load_raw(k_f32, v_f32, slot_head_base + c_cur, d0);
            int64_t p_nxt = p_no_rel + kGqaAttnWarps;
            int64_t c_nxt = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
            for (; p_nxt < rel_start; p_nxt += kGqaAttnWarps) {
                const InkF4Raw nxt = ink_f4_load_raw(k_f32, v_f32, slot_head_base + c_nxt, d0);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                ink_f4_decode_raw(cur, k0, k1, k2, k3, v0, v1, v2, v3);
                ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                cur = nxt;
                c_nxt = ink_advance_cache_idx(c_nxt, kGqaAttnWarps, cache_len, is_ring_cache);
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            ink_f4_decode_raw(cur, k0, k1, k2, k3, v0, v1, v2, v3);
            ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
        } else {
            for (; p_no_rel < rel_start; p_no_rel += kGqaAttnWarps) {
                const int64_t th_idx = slot_head_base + c_cur;
                float k0, k1, k2, k3, v0, v1, v2, v3;
                ink_load_kv_d128_4(
                    k_cache, v_cache, cache_dtype,
                    k_scales, v_scales, scale_dtype, scale_per_group32,
                    kv_mode, th_idx, lane,
                    k0, k1, k2, k3, v0, v1, v2, v3);
                ink_gqa_accum_no_rel<G>(q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m_w, l_w, a0, a1, a2, a3);
                c_cur = ink_advance_cache_idx(c_cur, kGqaAttnWarps, cache_len, is_ring_cache);
            }
        }
    }

    // Tail [rel_start, p1): 0 <= dist < rel_extent; fuse rel_bias directly into the QK warp sum.
    int64_t p_rel = rel_start + warp_id;
    if (p_rel < p1) {
        float rel_reg[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            rel_reg[g] = (lane < d_rel) ? sh_rel[g][lane] : 0.0f;
        }
        int64_t cache_idx = is_ring_cache ? (p_rel % cache_len) : p_rel;
        for (; p_rel < p1; p_rel += kGqaAttnWarps) {
            const int64_t th_idx = slot_head_base + cache_idx;
            float k0, k1, k2, k3, v0, v1, v2, v3;
            ink_load_kv_d128_4(
                k_cache, v_cache, cache_dtype,
                k_scales, v_scales, scale_dtype, scale_per_group32,
                kv_mode, th_idx, lane,
                k0, k1, k2, k3, v0, v1, v2, v3);

            const int64_t dist = q_pos - p_rel;
            float rt = 0.0f;
            if (d_rel <= kWarpSize && lane < d_rel) {
                const int64_t t_idx = rel_table_transposed
                    ? (dist * static_cast<int64_t>(d_rel) + lane)
                    : (static_cast<int64_t>(lane) * rel_extent + dist);
                rt = ink_load_f32(rel_table, t_idx, rel_table_dtype);
            }

            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dot = fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3)));
                if (d_rel <= kWarpSize) {
                    dot = fmaf(rel_reg[g], rt, dot);
                } else {
                    for (int r = lane; r < d_rel; r += kWarpSize) {
                        const int64_t t_idx = rel_table_transposed
                            ? (dist * static_cast<int64_t>(d_rel) + r)
                            : (static_cast<int64_t>(r) * rel_extent + dist);
                        dot = fmaf(sh_rel[g][r], ink_load_f32(rel_table, t_idx, rel_table_dtype), dot);
                    }
                }
                const float score = ink_warp_sum(dot);
                const float m_new = fmaxf(m_w[g], score);
                const float alpha = (l_w[g] > 0.0f) ? exp2f(m_w[g] - m_new) : 0.0f;
                const float p_wt = exp2f(score - m_new);
                l_w[g] = l_w[g] * alpha + p_wt;
                a0[g] = fmaf(p_wt, v0, a0[g] * alpha);
                a1[g] = fmaf(p_wt, v1, a1[g] * alpha);
                a2[g] = fmaf(p_wt, v2, a2[g] * alpha);
                a3[g] = fmaf(p_wt, v3, a3[g] * alpha);
                m_w[g] = m_new;
            }

            cache_idx = ink_advance_cache_idx(cache_idx, kGqaAttnWarps, cache_len, is_ring_cache);
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        sh_warp_o[g][warp_id][d0 + 0] = a0[g];
        sh_warp_o[g][warp_id][d0 + 1] = a1[g];
        sh_warp_o[g][warp_id][d0 + 2] = a2[g];
        sh_warp_o[g][warp_id][d0 + 3] = a3[g];
        if (lane == 0) {
            sh_warp_m[g][warp_id] = m_w[g];
            sh_warp_l[g][warp_id] = l_w[g];
        }
    }
    __syncthreads();

    if (S > 1) {
        if (tid < 128) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const int h = h_base + g;
                float m_blk = -FLT_MAX;
                #pragma unroll
                for (int w = 0; w < kGqaAttnWarps; ++w) {
                    if (sh_warp_l[g][w] > 0.0f) {
                        m_blk = fmaxf(m_blk, sh_warp_m[g][w]);
                    }
                }
                float w_scale[kGqaAttnWarps];
                float l_blk = 0.0f;
                #pragma unroll
                for (int w = 0; w < kGqaAttnWarps; ++w) {
                    if (sh_warp_l[g][w] > 0.0f) {
                        const float sc = exp2f(sh_warp_m[g][w] - m_blk);
                        w_scale[w] = sc;
                        l_blk += sh_warp_l[g][w] * sc;
                    } else {
                        w_scale[w] = 0.0f;
                    }
                }
                const int64_t part_idx = (static_cast<int64_t>(m) * H_q + h) * S + s;
                if (tid == 0) {
                    partial_m[part_idx] = (l_blk > 0.0f) ? (m_blk * kLn2) : -FLT_MAX;
                    partial_l[part_idx] = l_blk;
                }
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < kGqaAttnWarps; ++w) {
                    acc = fmaf(w_scale[w], sh_warp_o[g][w][tid], acc);
                }
                partial_out[part_idx * 128 + tid] = acc;
            }
        }
        ink_pdl_trigger_launch_completion();
        return;
    }

    // S == 1 fused epilogue across all G heads.
    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = h_base + g;
            float m_blk = -FLT_MAX;
            #pragma unroll
            for (int w = 0; w < kGqaAttnWarps; ++w) {
                if (sh_warp_l[g][w] > 0.0f) {
                    m_blk = fmaxf(m_blk, sh_warp_m[g][w]);
                }
            }
            float w_scale[kGqaAttnWarps];
            float l_blk = 0.0f;
            #pragma unroll
            for (int w = 0; w < kGqaAttnWarps; ++w) {
                if (sh_warp_l[g][w] > 0.0f) {
                    const float sc = exp2f(sh_warp_m[g][w] - m_blk);
                    w_scale[w] = sc;
                    l_blk += sh_warp_l[g][w] * sc;
                } else {
                    w_scale[w] = 0.0f;
                }
            }
            const float sink_log2 = ink_load_f32(sinks, static_cast<int64_t>(m) * sink_row_stride + h, sink_dtype) * kLog2e;
            const float m_tot = (l_blk > 0.0f) ? fmaxf(sink_log2, m_blk) : sink_log2;
            const float sink_wt = exp2f(sink_log2 - m_tot);
            const float blk_wt = (l_blk > 0.0f) ? exp2f(m_blk - m_tot) : 0.0f;
            const float l_tot = sink_wt + l_blk * blk_wt;
            const float inv_l = blk_wt / fmaxf(l_tot, 1e-12f);

            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kGqaAttnWarps; ++w) {
                acc = fmaf(w_scale[w], sh_warp_o[g][w][tid], acc);
            }
            sh_q[g][tid] = acc * inv_l;
        }
    }
    __syncthreads();

    if (do_r4_fwht) {
        if (warp_id < G) {
            ink_fwht_warp_smem(sh_q[warp_id], 128, lane);
        }
    }
    __syncthreads();

    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = h_base + g;
            const int64_t out_base = (static_cast<int64_t>(m) * H_q + h) * 128;
            const int64_t gate_base = static_cast<int64_t>(m) * gate_row_stride + static_cast<int64_t>(h) * 128;
            float val = sh_q[g][tid];
            if (gate_attn != nullptr) {
                val *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + tid, gate_dtype));
            }
            ink_store_f32(final_out, out_base + tid, val, out_dtype);
        }
    }
    ink_pdl_trigger_launch_completion();
}

__device__ __forceinline__ uint4 ink_unpack_r4_u32_to_bf16x8(uint32_t word, float sc) {
    uint4 out;
    out.x = ink_f2_to_bf16x2_u32(
        static_cast<float>(static_cast<int>(word & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((word >> 4) & 0xFu) - 8) * sc);
    out.y = ink_f2_to_bf16x2_u32(
        static_cast<float>(static_cast<int>((word >> 8) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((word >> 12) & 0xFu) - 8) * sc);
    out.z = ink_f2_to_bf16x2_u32(
        static_cast<float>(static_cast<int>((word >> 16) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((word >> 20) & 0xFu) - 8) * sc);
    out.w = ink_f2_to_bf16x2_u32(
        static_cast<float>(static_cast<int>((word >> 24) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((word >> 28) & 0xFu) - 8) * sc);
    return out;
}

__device__ __forceinline__ uint4 ink_unpack_r2_u16_to_bf16x8(uint16_t word16, float sc) {
    uint4 out;
    out.x = ink_f2_to_bf16x2_u32(
        (static_cast<float>(word16 & 0x3u) - 1.5f) * sc,
        (static_cast<float>((word16 >> 2) & 0x3u) - 1.5f) * sc);
    out.y = ink_f2_to_bf16x2_u32(
        (static_cast<float>((word16 >> 4) & 0x3u) - 1.5f) * sc,
        (static_cast<float>((word16 >> 6) & 0x3u) - 1.5f) * sc);
    out.z = ink_f2_to_bf16x2_u32(
        (static_cast<float>((word16 >> 8) & 0x3u) - 1.5f) * sc,
        (static_cast<float>((word16 >> 10) & 0x3u) - 1.5f) * sc);
    out.w = ink_f2_to_bf16x2_u32(
        (static_cast<float>((word16 >> 12) & 0x3u) - 1.5f) * sc,
        (static_cast<float>((word16 >> 14) & 0x3u) - 1.5f) * sc);
    return out;
}

__device__ __forceinline__ void ink_unpack_fp8_u4_to_bf16x16(
    uint4 raw, float sc, uint4& lo, uint4& hi) {
    const float2 f0 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.x & 0xFFFFu));
    const float2 f1 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.x >> 16));
    const float2 f2 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.y & 0xFFFFu));
    const float2 f3 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.y >> 16));
    const float2 f4 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.z & 0xFFFFu));
    const float2 f5 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.z >> 16));
    const float2 f6 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.w & 0xFFFFu));
    const float2 f7 = ink_fp8x2_e4m3fn_to_f2(static_cast<uint16_t>(raw.w >> 16));
    lo.x = ink_f2_to_bf16x2_u32(f0.x * sc, f0.y * sc);
    lo.y = ink_f2_to_bf16x2_u32(f1.x * sc, f1.y * sc);
    lo.z = ink_f2_to_bf16x2_u32(f2.x * sc, f2.y * sc);
    lo.w = ink_f2_to_bf16x2_u32(f3.x * sc, f3.y * sc);
    hi.x = ink_f2_to_bf16x2_u32(f4.x * sc, f4.y * sc);
    hi.y = ink_f2_to_bf16x2_u32(f5.x * sc, f5.y * sc);
    hi.z = ink_f2_to_bf16x2_u32(f6.x * sc, f6.y * sc);
    hi.w = ink_f2_to_bf16x2_u32(f7.x * sc, f7.y * sc);
}

// Grouped-slot D=128 split-K GQA attention kernel for M >= 16 with multiple tokens per slot.
// Tiles G into G_TILE <= 4 (zero register spills), stages KV in bank-conflict-free BF16 SMEM
// (16 x 136 = 8.7 KB total), and uses vectorized uint4 KV loads + bf16x2->float2 FMAs.
template <int G_TILE>
__global__ void __launch_bounds__(256, 3)
inkling_splitk_attn_gqa_d128_grouped_slot_kernel(
    const void* __restrict__ q_ptr,
    int q_dtype,
    const void* __restrict__ rel_states,
    int rel_dtype,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    const void* __restrict__ sinks,
    int sink_dtype,
    int64_t sink_row_stride,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    int64_t gate_row_stride,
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
    int d_rel,
    int rel_extent,
    int64_t cache_len,
    int64_t sliding_window,
    int kv_mode,
    bool is_ring_cache,
    bool use_r4_fwht,
    float attn_scale,
    int S,
    int w_tile,
    int g_tiles,
    int G_total) {
    const int s = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int h_kv = by / g_tiles;
    const int g_tile_idx = by - h_kv * g_tiles;
    const int group_base = static_cast<int>(blockIdx.z) * w_tile;
    if (s >= S || h_kv >= H_kv || group_base >= M) return;

    const int w_cnt = (group_base + w_tile <= M) ? w_tile : (M - group_base);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = w_tile;
    const int n_threads = n_warps * kWarpSize;
    const int h_base = h_kv * G_total + g_tile_idx * G_TILE;
    const int d0 = lane * 4;
    const float q_scale = attn_scale * kLog2e;
    const bool has_scales = (k_scales != nullptr && v_scales != nullptr);

    // 16 x 136 x 2B x 2 = 8,704 bytes (16B-aligned per row, zero 64-bit LDS bank conflicts).
    // Also provides 4,352 bytes >= 8 x 128 x 4B for warp-private FWHT scratch before/after KV loop.
    __shared__ alignas(16) __nv_bfloat16 sh_k[kGroupedSlotTileKv][kGroupedSlotSmemStride];
    __shared__ alignas(16) __nv_bfloat16 sh_v[kGroupedSlotTileKv][kGroupedSlotSmemStride];
    __shared__ int64_t sh_slot[8];
    __shared__ int64_t sh_pos[8];
    __shared__ int64_t sh_p_start[8];
    __shared__ int64_t sh_p_end[8];

    if (tid < w_cnt) {
        const int m_i = group_base + tid;
        const int64_t sl = ink_load_index(slot_ids, m_i, is_slot_i64);
        const int64_t qp = ink_load_index(pos_ids, m_i, is_pos_i64);
        const int64_t ps = (sliding_window > 0 && (qp - sliding_window + 1) > 0)
            ? (qp - sliding_window + 1)
            : 0;
        const int64_t pe = (qp >= 0) ? (qp + 1) : 0;
        sh_slot[tid] = sl;
        sh_pos[tid] = qp;
        sh_p_start[tid] = ps;
        sh_p_end[tid] = pe;
    }
    __syncthreads();

    const int m_tok = group_base + warp_id;
    const bool warp_active = (warp_id < w_cnt);
    float* sh_fwht_warp = reinterpret_cast<float*>(&sh_k[0][0]) + warp_id * 128;

    float q0[G_TILE], q1[G_TILE], q2[G_TILE], q3[G_TILE];
    float a0[G_TILE], a1[G_TILE], a2[G_TILE], a3[G_TILE];
    float m_w[G_TILE], l_w[G_TILE];
    float rel_reg[G_TILE];

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        q0[g] = 0.0f; q1[g] = 0.0f; q2[g] = 0.0f; q3[g] = 0.0f;
        a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
        m_w[g] = -FLT_MAX;
        l_w[g] = 0.0f;
        rel_reg[g] = 0.0f;
    }

    if (warp_active) {
        const bool q_bf16_u2 = (q_dtype == 2) && ink_is_aligned8(q_ptr);
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            const int h = h_base + g;
            const int64_t q_base = (static_cast<int64_t>(m_tok) * H_q + h) * 128 + d0;
            float lq0, lq1, lq2, lq3;
            if (q_bf16_u2) {
                const uint2 qraw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __nv_bfloat16*>(q_ptr) + q_base);
                const float2 qa = ink_bf16x2_to_f2(qraw.x);
                const float2 qb = ink_bf16x2_to_f2(qraw.y);
                lq0 = qa.x; lq1 = qa.y; lq2 = qb.x; lq3 = qb.y;
            } else {
                lq0 = ink_load_f32(q_ptr, q_base + 0, q_dtype);
                lq1 = ink_load_f32(q_ptr, q_base + 1, q_dtype);
                lq2 = ink_load_f32(q_ptr, q_base + 2, q_dtype);
                lq3 = ink_load_f32(q_ptr, q_base + 3, q_dtype);
            }
            const bool do_r4_fwht = ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht);
            if (do_r4_fwht) {
                *reinterpret_cast<float4*>(&sh_fwht_warp[d0]) = make_float4(lq0, lq1, lq2, lq3);
                ink_fwht_warp_smem(sh_fwht_warp, 128, lane);
                const float4 fq = *reinterpret_cast<const float4*>(&sh_fwht_warp[d0]);
                lq0 = fq.x; lq1 = fq.y; lq2 = fq.z; lq3 = fq.w;
            }
            q0[g] = lq0 * q_scale;
            q1[g] = lq1 * q_scale;
            q2[g] = lq2 * q_scale;
            q3[g] = lq3 * q_scale;

            if (d_rel <= kWarpSize && lane < d_rel) {
                const int64_t r_base = (static_cast<int64_t>(m_tok) * H_q + h) * d_rel;
                rel_reg[g] = ink_load_f32(rel_states, r_base + lane, rel_dtype) * kLog2e;
            }
        }
    }
    __syncthreads();

    const bool kv_bf16_vec =
        (kv_mode == KV_MODE_UNCOMPRESSED) && (cache_dtype == 2) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_fp8_vec =
        (kv_mode == KV_MODE_FP8_E4M3) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_r4_vec =
        (kv_mode == KV_MODE_R4KV_4BIT) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_r4r2_vec =
        (kv_mode == KV_MODE_R4K_R2V) &&
        ink_is_aligned16(k_cache) && ink_is_aligned8(v_cache);

    // Process each maximal contiguous equal-slot sub-run inside this group.
    int w_run_start = 0;
    while (w_run_start < w_cnt) {
        const int64_t run_slot = sh_slot[w_run_start];
        int w_run_end = w_run_start + 1;
        int64_t run_p_start = sh_p_start[w_run_start];
        int64_t run_p_end = sh_p_end[w_run_start];
        while (w_run_end < w_cnt && sh_slot[w_run_end] == run_slot) {
            if (sh_p_start[w_run_end] < run_p_start) run_p_start = sh_p_start[w_run_end];
            if (sh_p_end[w_run_end] > run_p_end) run_p_end = sh_p_end[w_run_end];
            ++w_run_end;
        }

        const int64_t run_kv_len = (run_p_end > run_p_start) ? (run_p_end - run_p_start) : 0;
        const int64_t chunk = (run_kv_len + S - 1) / S;
        const int64_t p0 = run_p_start + static_cast<int64_t>(s) * chunk;
        const int64_t p1 = (p0 + chunk < run_p_end) ? (p0 + chunk) : run_p_end;
        const int64_t slot_head_base = (run_slot * H_kv + h_kv) * cache_len;

        const bool in_run = (warp_id >= w_run_start && warp_id < w_run_end);
        const int64_t my_pos = in_run ? sh_pos[warp_id] : 0;
        const int64_t my_p_start = in_run ? sh_p_start[warp_id] : 0;
        const int64_t my_p_end = in_run ? sh_p_end[warp_id] : 0;
        const int64_t my_rel_start = (rel_extent > 0)
            ? (my_pos - static_cast<int64_t>(rel_extent) + 1)
            : my_p_end;

        for (int64_t t_p = p0; t_p < p1; t_p += kGroupedSlotTileKv) {
            const int tile_n = static_cast<int>(
                (t_p + kGroupedSlotTileKv <= p1) ? kGroupedSlotTileKv : (p1 - t_p));

            // Vectorized cooperative load into BF16 SMEM tiles (sh_k / sh_v).
            if (kv_bf16_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 16;
                for (int idx = tid; idx < tot_vecs; idx += n_threads) {
                    const int t = idx >> 4;
                    const int c = idx & 15;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t vec_off = (slot_head_base + cache_idx) * 16LL + c;
                    reinterpret_cast<uint4*>(&sh_k[t][0])[c] = ink_ldg_noalloc_u4(k_u4 + vec_off);
                    reinterpret_cast<uint4*>(&sh_v[t][0])[c] = ink_ldg_noalloc_u4(v_u4 + vec_off);
                }
            } else if (kv_fp8_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 8;
                for (int idx = tid; idx < tot_vecs; idx += n_threads) {
                    const int t = idx >> 3;
                    const int c = idx & 7;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kr = ink_ldg_noalloc_u4(k_u4 + th_idx * 8LL + c);
                    const uint4 vr = ink_ldg_noalloc_u4(v_u4 + th_idx * 8LL + c);
                    float ksc = 1.0f;
                    float vsc = 1.0f;
                    if (has_scales) {
                        const int64_t sc_idx = scale_per_group32 ? (th_idx * 4LL + (c >> 1)) : th_idx;
                        ksc = ink_load_f32(k_scales, sc_idx, scale_dtype);
                        vsc = ink_load_f32(v_scales, sc_idx, scale_dtype);
                    }
                    uint4 klo, khi, vlo, vhi;
                    ink_unpack_fp8_u4_to_bf16x16(kr, ksc, klo, khi);
                    ink_unpack_fp8_u4_to_bf16x16(vr, vsc, vlo, vhi);
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]);
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]);
                    sk_u4[c * 2 + 0] = klo;
                    sk_u4[c * 2 + 1] = khi;
                    sv_u4[c * 2 + 0] = vlo;
                    sv_u4[c * 2 + 1] = vhi;
                }
            } else if (kv_r4_vec) {
                // 4 x uint4 per token = 64B = 128 nibbles; each uint4 is 1 exact group-32 (32 nibbles).
                // Warp 0 loads tokens 0..7 (512B contiguous = block8); Warp 1 loads tokens 8..15.
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 4;
                for (int idx = tid; idx < tot_vecs; idx += n_threads) {
                    const int t = idx >> 2;
                    const int grp = idx & 3;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kw = ink_ldg_noalloc_u4(k_u4 + th_idx * 4LL + grp);
                    const uint4 vw = ink_ldg_noalloc_u4(v_u4 + th_idx * 4LL + grp);
                    const float ksc = has_scales ? ink_load_f32(k_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    const float vsc = has_scales ? ink_load_f32(v_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]) + grp * 4;
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]) + grp * 4;
                    sk_u4[0] = ink_unpack_r4_u32_to_bf16x8(kw.x, ksc);
                    sk_u4[1] = ink_unpack_r4_u32_to_bf16x8(kw.y, ksc);
                    sk_u4[2] = ink_unpack_r4_u32_to_bf16x8(kw.z, ksc);
                    sk_u4[3] = ink_unpack_r4_u32_to_bf16x8(kw.w, ksc);
                    sv_u4[0] = ink_unpack_r4_u32_to_bf16x8(vw.x, vsc);
                    sv_u4[1] = ink_unpack_r4_u32_to_bf16x8(vw.y, vsc);
                    sv_u4[2] = ink_unpack_r4_u32_to_bf16x8(vw.z, vsc);
                    sv_u4[3] = ink_unpack_r4_u32_to_bf16x8(vw.w, vsc);
                }
            } else if (kv_r4r2_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint2* v_u2 = reinterpret_cast<const uint2*>(v_cache);
                const int tot_vecs = tile_n * 4;
                for (int idx = tid; idx < tot_vecs; idx += n_threads) {
                    const int t = idx >> 2;
                    const int grp = idx & 3;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kw = ink_ldg_noalloc_u4(k_u4 + th_idx * 4LL + grp);
                    const uint2 vw = ink_ldg_noalloc_u2(v_u2 + th_idx * 4LL + grp);
                    const float ksc = has_scales ? ink_load_f32(k_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    const float vsc = has_scales ? ink_load_f32(v_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]) + grp * 4;
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]) + grp * 4;
                    sk_u4[0] = ink_unpack_r4_u32_to_bf16x8(kw.x, ksc);
                    sk_u4[1] = ink_unpack_r4_u32_to_bf16x8(kw.y, ksc);
                    sk_u4[2] = ink_unpack_r4_u32_to_bf16x8(kw.z, ksc);
                    sk_u4[3] = ink_unpack_r4_u32_to_bf16x8(kw.w, ksc);
                    sv_u4[0] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.x & 0xFFFFu), vsc);
                    sv_u4[1] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.x >> 16), vsc);
                    sv_u4[2] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.y & 0xFFFFu), vsc);
                    sv_u4[3] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.y >> 16), vsc);
                }
            } else {
                for (int t = warp_id; t < tile_n; t += n_warps) {
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_load_kv_d128_4(
                        k_cache, v_cache, cache_dtype,
                        k_scales, v_scales, scale_dtype, scale_per_group32,
                        kv_mode, th_idx, lane,
                        k0, k1, k2, k3, v0, v1, v2, v3);
                    uint2 ku2, vu2;
                    ku2.x = ink_f2_to_bf16x2_u32(k0, k1);
                    ku2.y = ink_f2_to_bf16x2_u32(k2, k3);
                    vu2.x = ink_f2_to_bf16x2_u32(v0, v1);
                    vu2.y = ink_f2_to_bf16x2_u32(v2, v3);
                    *reinterpret_cast<uint2*>(&sh_k[t][d0]) = ku2;
                    *reinterpret_cast<uint2*>(&sh_v[t][d0]) = vu2;
                }
            }
            __syncthreads();

            if (in_run) {
                const int64_t tile_end = t_p + tile_n;
                if (tile_end > my_p_start && t_p < my_p_end) {
                    if (t_p >= my_p_start && tile_end <= my_p_end && tile_end <= my_rel_start) {
                        #pragma unroll 4
                        for (int t = 0; t < tile_n; ++t) {
                            const uint2 kr = *reinterpret_cast<const uint2*>(&sh_k[t][d0]);
                            const uint2 vr = *reinterpret_cast<const uint2*>(&sh_v[t][d0]);
                            const float2 kf0 = ink_bf16x2_to_f2(kr.x);
                            const float2 kf1 = ink_bf16x2_to_f2(kr.y);
                            const float2 vf0 = ink_bf16x2_to_f2(vr.x);
                            const float2 vf1 = ink_bf16x2_to_f2(vr.y);
                            ink_gqa_accum_no_rel<G_TILE>(
                                q0, q1, q2, q3,
                                kf0.x, kf0.y, kf1.x, kf1.y,
                                vf0.x, vf0.y, vf1.x, vf1.y,
                                m_w, l_w, a0, a1, a2, a3);
                        }
                    } else {
                        for (int t = 0; t < tile_n; ++t) {
                            const int64_t p = t_p + t;
                            if (p < my_p_start || p >= my_p_end) continue;
                            const uint2 kr = *reinterpret_cast<const uint2*>(&sh_k[t][d0]);
                            const uint2 vr = *reinterpret_cast<const uint2*>(&sh_v[t][d0]);
                            const float2 kf0 = ink_bf16x2_to_f2(kr.x);
                            const float2 kf1 = ink_bf16x2_to_f2(kr.y);
                            const float2 vf0 = ink_bf16x2_to_f2(vr.x);
                            const float2 vf1 = ink_bf16x2_to_f2(vr.y);
                            if (p < my_rel_start) {
                                ink_gqa_accum_no_rel<G_TILE>(
                                    q0, q1, q2, q3,
                                    kf0.x, kf0.y, kf1.x, kf1.y,
                                    vf0.x, vf0.y, vf1.x, vf1.y,
                                    m_w, l_w, a0, a1, a2, a3);
                            } else {
                                const int64_t dist = my_pos - p;
                                float rt = 0.0f;
                                if (d_rel <= kWarpSize && lane < d_rel) {
                                    const int64_t t_idx = rel_table_transposed
                                        ? (dist * static_cast<int64_t>(d_rel) + lane)
                                        : (static_cast<int64_t>(lane) * rel_extent + dist);
                                    rt = ink_load_f32(rel_table, t_idx, rel_table_dtype);
                                }
                                #pragma unroll
                                for (int g = 0; g < G_TILE; ++g) {
                                    float dot = fmaf(q0[g], kf0.x, fmaf(q1[g], kf0.y, fmaf(q2[g], kf1.x, q3[g] * kf1.y)));
                                    if (d_rel <= kWarpSize) {
                                        dot = fmaf(rel_reg[g], rt, dot);
                                    } else {
                                        const int h = h_base + g;
                                        const int64_t r_base = (static_cast<int64_t>(m_tok) * H_q + h) * d_rel;
                                        for (int r = lane; r < d_rel; r += kWarpSize) {
                                            const int64_t t_idx = rel_table_transposed
                                                ? (dist * static_cast<int64_t>(d_rel) + r)
                                                : (static_cast<int64_t>(r) * rel_extent + dist);
                                            const float rv = ink_load_f32(rel_states, r_base + r, rel_dtype) * kLog2e;
                                            dot = fmaf(rv, ink_load_f32(rel_table, t_idx, rel_table_dtype), dot);
                                        }
                                    }
                                    const float score = ink_warp_sum(dot);
                                    const float m_new = fmaxf(m_w[g], score);
                                    const float alpha = (l_w[g] > 0.0f) ? exp2f(m_w[g] - m_new) : 0.0f;
                                    const float p_wt = exp2f(score - m_new);
                                    l_w[g] = l_w[g] * alpha + p_wt;
                                    a0[g] = fmaf(p_wt, vf0.x, a0[g] * alpha);
                                    a1[g] = fmaf(p_wt, vf0.y, a1[g] * alpha);
                                    a2[g] = fmaf(p_wt, vf1.x, a2[g] * alpha);
                                    a3[g] = fmaf(p_wt, vf1.y, a3[g] * alpha);
                                    m_w[g] = m_new;
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        w_run_start = w_run_end;
    }

    if (!warp_active) return;

    if (S > 1) {
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            const int h = h_base + g;
            const int64_t part_idx = (static_cast<int64_t>(m_tok) * H_q + h) * S + s;
            if (lane == 0) {
                partial_m[part_idx] = (l_w[g] > 0.0f) ? (m_w[g] * kLn2) : -FLT_MAX;
                partial_l[part_idx] = l_w[g];
            }
            *reinterpret_cast<float4*>(partial_out + part_idx * 128LL + d0) =
                make_float4(a0[g], a1[g], a2[g], a3[g]);
        }
        return;
    }

    // S == 1 fused epilogue (direct per-warp register write, zero cross-warp reduction).
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        const int h = h_base + g;
        const float sink_log2 =
            ink_load_f32(sinks, static_cast<int64_t>(m_tok) * sink_row_stride + h, sink_dtype) * kLog2e;
        const float m_tot = (l_w[g] > 0.0f) ? fmaxf(sink_log2, m_w[g]) : sink_log2;
        const float sink_wt = exp2f(sink_log2 - m_tot);
        const float blk_wt = (l_w[g] > 0.0f) ? exp2f(m_w[g] - m_tot) : 0.0f;
        const float l_tot = sink_wt + l_w[g] * blk_wt;
        const float inv_l = blk_wt / fmaxf(l_tot, 1e-12f);

        float v0 = a0[g] * inv_l;
        float v1 = a1[g] * inv_l;
        float v2 = a2[g] * inv_l;
        float v3 = a3[g] * inv_l;

        if ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht) {
            *reinterpret_cast<float4*>(&sh_fwht_warp[d0]) = make_float4(v0, v1, v2, v3);
            ink_fwht_warp_smem(sh_fwht_warp, 128, lane);
            const float4 fv = *reinterpret_cast<const float4*>(&sh_fwht_warp[d0]);
            v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
        }

        const int64_t out_base = (static_cast<int64_t>(m_tok) * H_q + h) * 128LL + d0;
        if (gate_attn != nullptr) {
            const int64_t gate_base =
                static_cast<int64_t>(m_tok) * gate_row_stride + static_cast<int64_t>(h) * 128LL + d0;
            v0 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 0, gate_dtype));
            v1 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 1, gate_dtype));
            v2 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 2, gate_dtype));
            v3 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 3, gate_dtype));
        }
        if (out_dtype == 2 && ink_is_aligned8(final_out)) {
            uint2 u2;
            u2.x = ink_f2_to_bf16x2_u32(v0, v1);
            u2.y = ink_f2_to_bf16x2_u32(v2, v3);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(final_out) + out_base) = u2;
        } else {
            ink_store_f32(final_out, out_base + 0, v0, out_dtype);
            ink_store_f32(final_out, out_base + 1, v1, out_dtype);
            ink_store_f32(final_out, out_base + 2, v2, out_dtype);
            ink_store_f32(final_out, out_base + 3, v3, out_dtype);
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-Core FlashDecoding (sm_80+ mma.sync.aligned.m16n8k16) for grouped-slot
// D=128 GQA attention. Each CTA (4 warps = 128 threads) owns up to 64 packed
// (token, head) Q rows (16 per warp) across 16-token BF16 KV tiles, supporting
// BF16, FP8, and R4KV caches, relative position bias (d_rel >= 0), and R4 FWHT.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ink_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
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
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

__device__ __forceinline__ void ink_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = 0u;
    r1 = 0u;
    r2 = 0u;
    r3 = 0u;
#endif
}

__device__ __forceinline__ void ink_ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = 0u;
    r1 = 0u;
    r2 = 0u;
    r3 = 0u;
#endif
}

__device__ __forceinline__ uint4 ink_ldg_cached_u4(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float ink_f4_bf16x4_dot(
    const float4& r4, uint32_t b_lo, uint32_t b_hi, float acc) {
    const float2 f0 = ink_bf16x2_to_f2(b_lo);
    const float2 f1 = ink_bf16x2_to_f2(b_hi);
    acc = fmaf(r4.x, f0.x, acc);
    acc = fmaf(r4.y, f0.y, acc);
    acc = fmaf(r4.z, f1.x, acc);
    acc = fmaf(r4.w, f1.y, acc);
    return acc;
}

__device__ __forceinline__ float ink_tc_rel_bias_row(
    const float* __restrict__ sh_rel_row,
    const void* __restrict__ rel_states,
    int rel_dtype,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    bool rel_fast_bf16_d16,
    int64_t m_tok,
    int h,
    int H_q,
    int d_rel,
    int rel_extent,
    int64_t dist) {
    if (rel_fast_bf16_d16) {
        const uint4* rt_u4 = reinterpret_cast<const uint4*>(rel_table) + dist * 2LL;
        const uint4 v0 = ink_ldg_cached_u4(rt_u4 + 0);
        const uint4 v1 = ink_ldg_cached_u4(rt_u4 + 1);
        const float4* sr = reinterpret_cast<const float4*>(sh_rel_row);
        float acc = ink_f4_bf16x4_dot(sr[0], v0.x, v0.y, 0.0f);
        acc = ink_f4_bf16x4_dot(sr[1], v0.z, v0.w, acc);
        acc = ink_f4_bf16x4_dot(sr[2], v1.x, v1.y, acc);
        acc = ink_f4_bf16x4_dot(sr[3], v1.z, v1.w, acc);
        return acc;
    }
    float acc = 0.0f;
    if (d_rel <= kTcAttnRelSmemDim) {
        for (int d = 0; d < d_rel; ++d) {
            const int64_t t_idx = rel_table_transposed
                ? (dist * static_cast<int64_t>(d_rel) + d)
                : (static_cast<int64_t>(d) * rel_extent + dist);
            acc = fmaf(sh_rel_row[d], ink_load_f32(rel_table, t_idx, rel_table_dtype), acc);
        }
    } else {
        const int64_t r_base = (m_tok * H_q + h) * d_rel;
        for (int d = 0; d < d_rel; ++d) {
            const int64_t t_idx = rel_table_transposed
                ? (dist * static_cast<int64_t>(d_rel) + d)
                : (static_cast<int64_t>(d) * rel_extent + dist);
            const float rv = ink_load_f32(rel_states, r_base + d, rel_dtype) * kLog2e;
            acc = fmaf(rv, ink_load_f32(rel_table, t_idx, rel_table_dtype), acc);
        }
    }
    return acc;
}

template <int K_WARPS>
__global__ __launch_bounds__(
    K_WARPS * kWarpSize,
    (K_WARPS == 1 ? 8 : (K_WARPS == 2 ? 6 : (K_WARPS == 3 ? 4 : 3)))) void
inkling_splitk_attn_gqa_d128_grouped_slot_tc_kernel(
    const void* __restrict__ q_ptr,
    int q_dtype,
    const void* __restrict__ rel_states,
    int rel_dtype,
    const void* __restrict__ rel_table,
    int rel_table_dtype,
    bool rel_table_transposed,
    const void* __restrict__ sinks,
    int sink_dtype,
    int64_t sink_row_stride,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    int64_t gate_row_stride,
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
    int d_rel,
    int rel_extent,
    int64_t cache_len,
    int64_t sliding_window,
    int kv_mode,
    bool is_ring_cache,
    bool use_r4_fwht,
    float attn_scale,
    int S,
    int w_tile,
    int g_tile,
    int g_tiles,
    int G_total) {
    constexpr int kThreads = K_WARPS * kWarpSize;
    auto cta_sync = [&]() {
        if constexpr (K_WARPS == 1) {
            __syncwarp();
        } else {
            __syncthreads();
        }
    };

    const int s = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int h_kv = by / g_tiles;
    const int g_tile_idx = by - h_kv * g_tiles;
    const int group_base = static_cast<int>(blockIdx.z) * w_tile;
    if (s >= S || h_kv >= H_kv || group_base >= M) return;

    const int w_cnt = (group_base + w_tile <= M) ? w_tile : (M - group_base);
    const int m_q = w_cnt * g_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = h_kv * G_total + g_tile_idx * g_tile;
    const float q_scale = attn_scale * kLog2e;
    const bool has_scales = (k_scales != nullptr && v_scales != nullptr);
    const bool do_r4_fwht = ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht);
    const bool rel_fast_bf16_d16 =
        rel_table_transposed && (d_rel == kTcAttnRelSmemDim) &&
        (rel_table_dtype == 2) && ink_is_aligned16(rel_table);

    // 16x136x2B x 2 (8,704 B) + (K_WARPS*16)x20x4B (1,280..5,120 B) + metadata (256 B).
    // sh_k is also reused before the KV loop and in the epilogue as warp-private
    // float[K_WARPS][128] (512..2,048 B <= 4,352 B) staging / FWHT scratch.
    __shared__ alignas(16) __nv_bfloat16 sh_k[kGroupedSlotTileKv][kGroupedSlotSmemStride];
    __shared__ alignas(16) __nv_bfloat16 sh_v[kGroupedSlotTileKv][kGroupedSlotSmemStride];
    __shared__ alignas(16) float sh_rel[K_WARPS * 16][kTcAttnRelSmemStride];
    __shared__ int64_t sh_slot[8];
    __shared__ int64_t sh_pos[8];
    __shared__ int64_t sh_p_start[8];
    __shared__ int64_t sh_p_end[8];

    if (tid < w_cnt) {
        const int m_i = group_base + tid;
        const int64_t sl = ink_load_index(slot_ids, m_i, is_slot_i64);
        const int64_t qp = ink_load_index(pos_ids, m_i, is_pos_i64);
        const int64_t ps = (sliding_window > 0 && (qp - sliding_window + 1) > 0)
            ? (qp - sliding_window + 1)
            : 0;
        const int64_t pe = (qp >= 0) ? (qp + 1) : 0;
        sh_slot[tid] = sl;
        sh_pos[tid] = qp;
        sh_p_start[tid] = ps;
        sh_p_end[tid] = pe;
    }

    if (d_rel > 0 && d_rel <= kTcAttnRelSmemDim && rel_extent > 0) {
        const int total_rel = m_q * kTcAttnRelSmemDim;
        for (int idx = tid; idx < total_rel; idx += kThreads) {
            const int r = idx / kTcAttnRelSmemDim;
            const int d = idx - r * kTcAttnRelSmemDim;
            if (d < d_rel) {
                const int t_i = r / g_tile;
                const int g_i = r - t_i * g_tile;
                const int m_i = group_base + t_i;
                const int h_i = h_base + g_i;
                const int64_t r_off = (static_cast<int64_t>(m_i) * H_q + h_i) * d_rel + d;
                sh_rel[r][d] = ink_load_f32(rel_states, r_off, rel_dtype) * kLog2e;
            } else {
                sh_rel[r][d] = 0.0f;
            }
        }
    }

    const int row_base = warp_id * 16;
    const bool warp_active_tc = (row_base < m_q);
    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;
    const bool valid0 = (r0 < m_q);
    const bool valid1 = (r1 < m_q);

    const int t0 = valid0 ? (r0 / g_tile) : 0;
    const int g0 = valid0 ? (r0 - t0 * g_tile) : 0;
    const int m0 = group_base + t0;
    const int h0 = h_base + g0;

    const int t1 = valid1 ? (r1 / g_tile) : 0;
    const int g1 = valid1 ? (r1 - t1 * g_tile) : 0;
    const int m1 = group_base + t1;
    const int h1 = h_base + g1;

    float* sh_fwht_warp = reinterpret_cast<float*>(&sh_k[0][0]) + warp_id * 128;

    uint32_t q_frag[8][4];
    float o_frag[16][4];
    float m_row0 = -FLT_MAX;
    float l_row0 = 0.0f;
    float m_row1 = -FLT_MAX;
    float l_row1 = 0.0f;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        q_frag[kt][0] = 0u;
        q_frag[kt][1] = 0u;
        q_frag[kt][2] = 0u;
        q_frag[kt][3] = 0u;
    }
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_frag[n][0] = 0.0f;
        o_frag[n][1] = 0.0f;
        o_frag[n][2] = 0.0f;
        o_frag[n][3] = 0.0f;
    }

    // Load unscaled Q rows directly into m16n8k16 A-operand registers; apply q_scale in FP32 after QK^T MMA.
    if (warp_active_tc) {
        const bool q_bf16_u2 = (q_dtype == 2) && ink_is_aligned8(q_ptr);
        if (do_r4_fwht) {
            const int d0 = lane * 4;
            const int rr_end = (row_base + 16 <= m_q) ? 16 : (m_q - row_base);
            for (int rr = 0; rr < rr_end; ++rr) {
                const int r = row_base + rr;
                const int t_r = r / g_tile;
                const int g_r = r - t_r * g_tile;
                const int m_r = group_base + t_r;
                const int h_r = h_base + g_r;
                const int64_t q_base = (static_cast<int64_t>(m_r) * H_q + h_r) * 128LL + d0;
                float lq0, lq1, lq2, lq3;
                if (q_bf16_u2) {
                    const uint2 qraw = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const __nv_bfloat16*>(q_ptr) + q_base);
                    const float2 qa = ink_bf16x2_to_f2(qraw.x);
                    const float2 qb = ink_bf16x2_to_f2(qraw.y);
                    lq0 = qa.x; lq1 = qa.y; lq2 = qb.x; lq3 = qb.y;
                } else {
                    lq0 = ink_load_f32(q_ptr, q_base + 0, q_dtype);
                    lq1 = ink_load_f32(q_ptr, q_base + 1, q_dtype);
                    lq2 = ink_load_f32(q_ptr, q_base + 2, q_dtype);
                    lq3 = ink_load_f32(q_ptr, q_base + 3, q_dtype);
                }
                *reinterpret_cast<float4*>(&sh_fwht_warp[d0]) = make_float4(lq0, lq1, lq2, lq3);
                ink_fwht_warp_smem(sh_fwht_warp, 128, lane);
                __syncwarp();
                if (rr < 8) {
                    if (gid == rr) {
                        #pragma unroll
                        for (int kt = 0; kt < 8; ++kt) {
                            const int c_lo = kt * 16 + tid4 * 2;
                            const int c_hi = c_lo + 8;
                            q_frag[kt][0] = ink_f2_to_bf16x2_u32(
                                sh_fwht_warp[c_lo + 0],
                                sh_fwht_warp[c_lo + 1]);
                            q_frag[kt][2] = ink_f2_to_bf16x2_u32(
                                sh_fwht_warp[c_hi + 0],
                                sh_fwht_warp[c_hi + 1]);
                        }
                    }
                } else {
                    if (gid == (rr - 8)) {
                        #pragma unroll
                        for (int kt = 0; kt < 8; ++kt) {
                            const int c_lo = kt * 16 + tid4 * 2;
                            const int c_hi = c_lo + 8;
                            q_frag[kt][1] = ink_f2_to_bf16x2_u32(
                                sh_fwht_warp[c_lo + 0],
                                sh_fwht_warp[c_lo + 1]);
                            q_frag[kt][3] = ink_f2_to_bf16x2_u32(
                                sh_fwht_warp[c_hi + 0],
                                sh_fwht_warp[c_hi + 1]);
                        }
                    }
                }
                __syncwarp();
            }
        } else {
            const __nv_bfloat16* q_bf16 = reinterpret_cast<const __nv_bfloat16*>(q_ptr);
            if (valid0) {
                const int64_t q_row0 = (static_cast<int64_t>(m0) * H_q + h0) * 128LL;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int c_lo = kt * 16 + tid4 * 2;
                    const int c_hi = c_lo + 8;
                    if (q_bf16_u2) {
                        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(q_bf16 + q_row0 + c_lo);
                        q_frag[kt][2] = *reinterpret_cast<const uint32_t*>(q_bf16 + q_row0 + c_hi);
                    } else {
                        q_frag[kt][0] = ink_f2_to_bf16x2_u32(
                            ink_load_f32(q_ptr, q_row0 + c_lo + 0, q_dtype),
                            ink_load_f32(q_ptr, q_row0 + c_lo + 1, q_dtype));
                        q_frag[kt][2] = ink_f2_to_bf16x2_u32(
                            ink_load_f32(q_ptr, q_row0 + c_hi + 0, q_dtype),
                            ink_load_f32(q_ptr, q_row0 + c_hi + 1, q_dtype));
                    }
                }
            }
            if (valid1) {
                const int64_t q_row1 = (static_cast<int64_t>(m1) * H_q + h1) * 128LL;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int c_lo = kt * 16 + tid4 * 2;
                    const int c_hi = c_lo + 8;
                    if (q_bf16_u2) {
                        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(q_bf16 + q_row1 + c_lo);
                        q_frag[kt][3] = *reinterpret_cast<const uint32_t*>(q_bf16 + q_row1 + c_hi);
                    } else {
                        q_frag[kt][1] = ink_f2_to_bf16x2_u32(
                            ink_load_f32(q_ptr, q_row1 + c_lo + 0, q_dtype),
                            ink_load_f32(q_ptr, q_row1 + c_lo + 1, q_dtype));
                        q_frag[kt][3] = ink_f2_to_bf16x2_u32(
                            ink_load_f32(q_ptr, q_row1 + c_hi + 0, q_dtype),
                            ink_load_f32(q_ptr, q_row1 + c_hi + 1, q_dtype));
                    }
                }
            }
        }
    }
    cta_sync();

    const int t_warp_first = warp_active_tc ? (row_base / g_tile) : 0;
    const int t_warp_last = warp_active_tc
        ? ((((row_base + 16 < m_q) ? (row_base + 16) : m_q) - 1) / g_tile + 1)
        : 0;

    const int64_t pos0 = valid0 ? sh_pos[t0] : 0;
    const int64_t ps0 = valid0 ? sh_p_start[t0] : 0;
    const int64_t pe0 = valid0 ? sh_p_end[t0] : 0;
    const int64_t rel_st0 = (d_rel > 0 && rel_extent > 0)
        ? (pos0 - static_cast<int64_t>(rel_extent) + 1)
        : pe0;

    const int64_t pos1 = valid1 ? sh_pos[t1] : 0;
    const int64_t ps1 = valid1 ? sh_p_start[t1] : 0;
    const int64_t pe1 = valid1 ? sh_p_end[t1] : 0;
    const int64_t rel_st1 = (d_rel > 0 && rel_extent > 0)
        ? (pos1 - static_cast<int64_t>(rel_extent) + 1)
        : pe1;

    const bool kv_bf16_vec =
        (kv_mode == KV_MODE_UNCOMPRESSED) && (cache_dtype == 2) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_fp8_vec =
        (kv_mode == KV_MODE_FP8_E4M3) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_r4_vec =
        (kv_mode == KV_MODE_R4KV_4BIT) &&
        ink_is_aligned16(k_cache) && ink_is_aligned16(v_cache);
    const bool kv_r4r2_vec =
        (kv_mode == KV_MODE_R4K_R2V) &&
        ink_is_aligned16(k_cache) && ink_is_aligned8(v_cache);

    const int k_ld_row = ((lane >> 4) << 3) | (lane & 7);
    const int k_ld_col_off = ((lane >> 3) & 1) << 3;
    const int v_ld_row = lane & 15;
    const int v_ld_col_off = (lane >> 4) << 3;
    const int k_tok0 = tid4 * 2;
    const int k_tok1 = tid4 * 2 + 1;
    const int k_tok2 = 8 + tid4 * 2;
    const int k_tok3 = 8 + tid4 * 2 + 1;

    int w_run_start = 0;
    while (w_run_start < w_cnt) {
        const int64_t run_slot = sh_slot[w_run_start];
        int w_run_end = w_run_start + 1;
        int64_t run_p_start = sh_p_start[w_run_start];
        int64_t run_p_end = sh_p_end[w_run_start];
        while (w_run_end < w_cnt && sh_slot[w_run_end] == run_slot) {
            if (sh_p_start[w_run_end] < run_p_start) run_p_start = sh_p_start[w_run_end];
            if (sh_p_end[w_run_end] > run_p_end) run_p_end = sh_p_end[w_run_end];
            ++w_run_end;
        }

        const int64_t run_kv_len = (run_p_end > run_p_start) ? (run_p_end - run_p_start) : 0;
        const int64_t chunk = (run_kv_len + S - 1) / S;
        const int64_t p0 = run_p_start + static_cast<int64_t>(s) * chunk;
        const int64_t p1 = (p0 + chunk < run_p_end) ? (p0 + chunk) : run_p_end;
        const int64_t slot_head_base = (run_slot * H_kv + h_kv) * cache_len;

        const bool in_run0 = valid0 && (t0 >= w_run_start && t0 < w_run_end);
        const bool in_run1 = valid1 && (t1 >= w_run_start && t1 < w_run_end);
        const int t_run_start = (t_warp_first > w_run_start) ? t_warp_first : w_run_start;
        const int t_run_stop = (t_warp_last < w_run_end) ? t_warp_last : w_run_end;

        for (int64_t t_p = p0; t_p < p1; t_p += kGroupedSlotTileKv) {
            const int tile_n = static_cast<int>(
                (t_p + kGroupedSlotTileKv <= p1) ? kGroupedSlotTileKv : (p1 - t_p));

            // Cooperatively load the 16-token KV tile into BF16 SMEM using all kThreads threads.
            if (kv_bf16_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 16;
                for (int idx = tid; idx < tot_vecs; idx += kThreads) {
                    const int t = idx >> 4;
                    const int c = idx & 15;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t vec_off = (slot_head_base + cache_idx) * 16LL + c;
                    reinterpret_cast<uint4*>(&sh_k[t][0])[c] = ink_ldg_noalloc_u4(k_u4 + vec_off);
                    reinterpret_cast<uint4*>(&sh_v[t][0])[c] = ink_ldg_noalloc_u4(v_u4 + vec_off);
                }
            } else if (kv_fp8_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 8;
                for (int idx = tid; idx < tot_vecs; idx += kThreads) {
                    const int t = idx >> 3;
                    const int c = idx & 7;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kr = ink_ldg_noalloc_u4(k_u4 + th_idx * 8LL + c);
                    const uint4 vr = ink_ldg_noalloc_u4(v_u4 + th_idx * 8LL + c);
                    float ksc = 1.0f;
                    float vsc = 1.0f;
                    if (has_scales) {
                        const int64_t sc_idx = scale_per_group32 ? (th_idx * 4LL + (c >> 1)) : th_idx;
                        ksc = ink_load_f32(k_scales, sc_idx, scale_dtype);
                        vsc = ink_load_f32(v_scales, sc_idx, scale_dtype);
                    }
                    uint4 klo, khi, vlo, vhi;
                    ink_unpack_fp8_u4_to_bf16x16(kr, ksc, klo, khi);
                    ink_unpack_fp8_u4_to_bf16x16(vr, vsc, vlo, vhi);
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]);
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]);
                    sk_u4[c * 2 + 0] = klo;
                    sk_u4[c * 2 + 1] = khi;
                    sv_u4[c * 2 + 0] = vlo;
                    sv_u4[c * 2 + 1] = vhi;
                }
            } else if (kv_r4_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);
                const int tot_vecs = tile_n * 4;
                for (int idx = tid; idx < tot_vecs; idx += kThreads) {
                    const int t = idx >> 2;
                    const int grp = idx & 3;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kw = ink_ldg_noalloc_u4(k_u4 + th_idx * 4LL + grp);
                    const uint4 vw = ink_ldg_noalloc_u4(v_u4 + th_idx * 4LL + grp);
                    const float ksc = has_scales ? ink_load_f32(k_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    const float vsc = has_scales ? ink_load_f32(v_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]) + grp * 4;
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]) + grp * 4;
                    sk_u4[0] = ink_unpack_r4_u32_to_bf16x8(kw.x, ksc);
                    sk_u4[1] = ink_unpack_r4_u32_to_bf16x8(kw.y, ksc);
                    sk_u4[2] = ink_unpack_r4_u32_to_bf16x8(kw.z, ksc);
                    sk_u4[3] = ink_unpack_r4_u32_to_bf16x8(kw.w, ksc);
                    sv_u4[0] = ink_unpack_r4_u32_to_bf16x8(vw.x, vsc);
                    sv_u4[1] = ink_unpack_r4_u32_to_bf16x8(vw.y, vsc);
                    sv_u4[2] = ink_unpack_r4_u32_to_bf16x8(vw.z, vsc);
                    sv_u4[3] = ink_unpack_r4_u32_to_bf16x8(vw.w, vsc);
                }
            } else if (kv_r4r2_vec) {
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
                const uint2* v_u2 = reinterpret_cast<const uint2*>(v_cache);
                const int tot_vecs = tile_n * 4;
                for (int idx = tid; idx < tot_vecs; idx += kThreads) {
                    const int t = idx >> 2;
                    const int grp = idx & 3;
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    const uint4 kw = ink_ldg_noalloc_u4(k_u4 + th_idx * 4LL + grp);
                    const uint2 vw = ink_ldg_noalloc_u2(v_u2 + th_idx * 4LL + grp);
                    const float ksc = has_scales ? ink_load_f32(k_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    const float vsc = has_scales ? ink_load_f32(v_scales, th_idx * 4LL + grp, scale_dtype) : 1.0f;
                    uint4* sk_u4 = reinterpret_cast<uint4*>(&sh_k[t][0]) + grp * 4;
                    uint4* sv_u4 = reinterpret_cast<uint4*>(&sh_v[t][0]) + grp * 4;
                    sk_u4[0] = ink_unpack_r4_u32_to_bf16x8(kw.x, ksc);
                    sk_u4[1] = ink_unpack_r4_u32_to_bf16x8(kw.y, ksc);
                    sk_u4[2] = ink_unpack_r4_u32_to_bf16x8(kw.z, ksc);
                    sk_u4[3] = ink_unpack_r4_u32_to_bf16x8(kw.w, ksc);
                    sv_u4[0] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.x & 0xFFFFu), vsc);
                    sv_u4[1] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.x >> 16), vsc);
                    sv_u4[2] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.y & 0xFFFFu), vsc);
                    sv_u4[3] = ink_unpack_r2_u16_to_bf16x8(static_cast<uint16_t>(vw.y >> 16), vsc);
                }
            } else {
                const int d0 = lane * 4;
                for (int t = warp_id; t < tile_n; t += K_WARPS) {
                    const int64_t p = t_p + t;
                    const int64_t cache_idx = is_ring_cache ? (p % cache_len) : p;
                    const int64_t th_idx = slot_head_base + cache_idx;
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    ink_load_kv_d128_4(
                        k_cache, v_cache, cache_dtype,
                        k_scales, v_scales, scale_dtype, scale_per_group32,
                        kv_mode, th_idx, lane,
                        k0, k1, k2, k3, v0, v1, v2, v3);
                    uint2 ku2, vu2;
                    ku2.x = ink_f2_to_bf16x2_u32(k0, k1);
                    ku2.y = ink_f2_to_bf16x2_u32(k2, k3);
                    vu2.x = ink_f2_to_bf16x2_u32(v0, v1);
                    vu2.y = ink_f2_to_bf16x2_u32(v2, v3);
                    *reinterpret_cast<uint2*>(&sh_k[t][d0]) = ku2;
                    *reinterpret_cast<uint2*>(&sh_v[t][d0]) = vu2;
                }
            }

            // Zero-pad tail rows so 0 * V never encounters stale/NaN entries.
            if (tile_n < kGroupedSlotTileKv) {
                const int pad_rows = kGroupedSlotTileKv - tile_n;
                const int tot_pad_u4 = pad_rows * 16;
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int idx = tid; idx < tot_pad_u4; idx += kThreads) {
                    const int t = tile_n + (idx >> 4);
                    const int c = idx & 15;
                    reinterpret_cast<uint4*>(&sh_k[t][0])[c] = z4;
                    reinterpret_cast<uint4*>(&sh_v[t][0])[c] = z4;
                }
            }
            cta_sync();

            // Warp-uniform tile skip check for out-of-window / inactive warps.
            bool warp_tile_active = false;
            if (warp_active_tc && t_run_start < t_run_stop) {
                const int64_t tile_end = t_p + tile_n;
                for (int tw = t_run_start; tw < t_run_stop; ++tw) {
                    if (tile_end > sh_p_start[tw] && t_p < sh_p_end[tw]) {
                        warp_tile_active = true;
                        break;
                    }
                }
            }

            if (warp_tile_active) {
                // 1) QK^T Tensor-Core GEMM: [16, 128] x [16, 128]^T -> [16, 16] FP32.
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    uint32_t kb0, kb1, kb2, kb3;
                    ink_ldmatrix_x4_b16(
                        kb0, kb1, kb2, kb3,
                        &sh_k[k_ld_row][kt * 16 + k_ld_col_off]);
                    ink_mma_m16n8k16_bf16(
                        s0[0], s0[1], s0[2], s0[3],
                        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                        kb0, kb1,
                        s0[0], s0[1], s0[2], s0[3]);
                    ink_mma_m16n8k16_bf16(
                        s1[0], s1[1], s1[2], s1[3],
                        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                        kb2, kb3,
                        s1[0], s1[1], s1[2], s1[3]);
                }

                // 2) Scale QK^T by attn_scale * log2(e) in FP32 + mask + optional relative bias.
                auto finalize_score = [&](
                    float& sc, int tok, bool row_in_run, int64_t ps, int64_t pe,
                    int64_t rel_st, int64_t qpos, int m_i, int h_i, int r_i) {
                    const int64_t p = t_p + tok;
                    if (!row_in_run || tok >= tile_n || p < ps || p >= pe) {
                        sc = -FLT_MAX;
                    } else if (d_rel > 0 && p >= rel_st) {
                        const float rb = ink_tc_rel_bias_row(
                            &sh_rel[r_i][0], rel_states, rel_dtype,
                            rel_table, rel_table_dtype, rel_table_transposed, rel_fast_bf16_d16,
                            static_cast<int64_t>(m_i), h_i, H_q, d_rel, rel_extent, qpos - p);
                        sc = fmaf(sc, q_scale, rb);
                    } else {
                        sc *= q_scale;
                    }
                };

                finalize_score(s0[0], k_tok0, in_run0, ps0, pe0, rel_st0, pos0, m0, h0, r0);
                finalize_score(s0[1], k_tok1, in_run0, ps0, pe0, rel_st0, pos0, m0, h0, r0);
                finalize_score(s1[0], k_tok2, in_run0, ps0, pe0, rel_st0, pos0, m0, h0, r0);
                finalize_score(s1[1], k_tok3, in_run0, ps0, pe0, rel_st0, pos0, m0, h0, r0);

                finalize_score(s0[2], k_tok0, in_run1, ps1, pe1, rel_st1, pos1, m1, h1, r1);
                finalize_score(s0[3], k_tok1, in_run1, ps1, pe1, rel_st1, pos1, m1, h1, r1);
                finalize_score(s1[2], k_tok2, in_run1, ps1, pe1, rel_st1, pos1, m1, h1, r1);
                finalize_score(s1[3], k_tok3, in_run1, ps1, pe1, rel_st1, pos1, m1, h1, r1);

                // 3) Warp-convergent online softmax (4 lanes per Q row, zero cross-warp sync).
                float m_loc0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                m_loc0 = fmaxf(m_loc0, __shfl_xor_sync(0xFFFFFFFFu, m_loc0, 1));
                m_loc0 = fmaxf(m_loc0, __shfl_xor_sync(0xFFFFFFFFu, m_loc0, 2));

                float m_loc1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                m_loc1 = fmaxf(m_loc1, __shfl_xor_sync(0xFFFFFFFFu, m_loc1, 1));
                m_loc1 = fmaxf(m_loc1, __shfl_xor_sync(0xFFFFFFFFu, m_loc1, 2));

                const bool has_v0 = (m_loc0 > -1e30f);
                const float m_new0 = has_v0
                    ? ((l_row0 > 0.0f) ? fmaxf(m_row0, m_loc0) : m_loc0)
                    : m_row0;
                const float alpha0 = has_v0
                    ? ((l_row0 > 0.0f) ? exp2f(m_row0 - m_new0) : 0.0f)
                    : 1.0f;
                const float p00 = (has_v0 && s0[0] > -1e30f) ? exp2f(s0[0] - m_new0) : 0.0f;
                const float p01 = (has_v0 && s0[1] > -1e30f) ? exp2f(s0[1] - m_new0) : 0.0f;
                const float p02 = (has_v0 && s1[0] > -1e30f) ? exp2f(s1[0] - m_new0) : 0.0f;
                const float p03 = (has_v0 && s1[1] > -1e30f) ? exp2f(s1[1] - m_new0) : 0.0f;
                float l_loc0 = (p00 + p01) + (p02 + p03);
                l_loc0 += __shfl_xor_sync(0xFFFFFFFFu, l_loc0, 1);
                l_loc0 += __shfl_xor_sync(0xFFFFFFFFu, l_loc0, 2);
                if (has_v0) {
                    l_row0 = l_row0 * alpha0 + l_loc0;
                    m_row0 = m_new0;
                }

                const bool has_v1 = (m_loc1 > -1e30f);
                const float m_new1 = has_v1
                    ? ((l_row1 > 0.0f) ? fmaxf(m_row1, m_loc1) : m_loc1)
                    : m_row1;
                const float alpha1 = has_v1
                    ? ((l_row1 > 0.0f) ? exp2f(m_row1 - m_new1) : 0.0f)
                    : 1.0f;
                const float p10 = (has_v1 && s0[2] > -1e30f) ? exp2f(s0[2] - m_new1) : 0.0f;
                const float p11 = (has_v1 && s0[3] > -1e30f) ? exp2f(s0[3] - m_new1) : 0.0f;
                const float p12 = (has_v1 && s1[2] > -1e30f) ? exp2f(s1[2] - m_new1) : 0.0f;
                const float p13 = (has_v1 && s1[3] > -1e30f) ? exp2f(s1[3] - m_new1) : 0.0f;
                float l_loc1 = (p10 + p11) + (p12 + p13);
                l_loc1 += __shfl_xor_sync(0xFFFFFFFFu, l_loc1, 1);
                l_loc1 += __shfl_xor_sync(0xFFFFFFFFu, l_loc1, 2);
                if (has_v1) {
                    l_row1 = l_row1 * alpha1 + l_loc1;
                    m_row1 = m_new1;
                }

                if (alpha0 != 1.0f) {
                    #pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        o_frag[n][0] *= alpha0;
                        o_frag[n][1] *= alpha0;
                    }
                }
                if (alpha1 != 1.0f) {
                    #pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        o_frag[n][2] *= alpha1;
                        o_frag[n][3] *= alpha1;
                    }
                }

                // 4) P @ V Tensor-Core GEMM: [16, 16] x [16, 128] -> [16, 128] FP32.
                const uint32_t pf0 = ink_f2_to_bf16x2_u32(p00, p01);
                const uint32_t pf1 = ink_f2_to_bf16x2_u32(p10, p11);
                const uint32_t pf2 = ink_f2_to_bf16x2_u32(p02, p03);
                const uint32_t pf3 = ink_f2_to_bf16x2_u32(p12, p13);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t vb0, vb1, vb2, vb3;
                    ink_ldmatrix_x4_trans_b16(
                        vb0, vb1, vb2, vb3,
                        &sh_v[v_ld_row][nt * 16 + v_ld_col_off]);
                    ink_mma_m16n8k16_bf16(
                        o_frag[nt * 2 + 0][0], o_frag[nt * 2 + 0][1],
                        o_frag[nt * 2 + 0][2], o_frag[nt * 2 + 0][3],
                        pf0, pf1, pf2, pf3,
                        vb0, vb1,
                        o_frag[nt * 2 + 0][0], o_frag[nt * 2 + 0][1],
                        o_frag[nt * 2 + 0][2], o_frag[nt * 2 + 0][3]);
                    ink_mma_m16n8k16_bf16(
                        o_frag[nt * 2 + 1][0], o_frag[nt * 2 + 1][1],
                        o_frag[nt * 2 + 1][2], o_frag[nt * 2 + 1][3],
                        pf0, pf1, pf2, pf3,
                        vb2, vb3,
                        o_frag[nt * 2 + 1][0], o_frag[nt * 2 + 1][1],
                        o_frag[nt * 2 + 1][2], o_frag[nt * 2 + 1][3]);
                }
            }
            cta_sync();
        }
        w_run_start = w_run_end;
    }

    if (!warp_active_tc) return;

    // Warp-private epilogue: scatter each row from m16n8k16 fragments through
    // sh_fwht_warp[128] for coalesced float4/uint2 global writes (+ optional inverse FWHT).
    const int d0 = lane * 4;
    const int rr_end = (row_base + 16 <= m_q) ? 16 : (m_q - row_base);
    for (int rr = 0; rr < rr_end; ++rr) {
        if (rr < 8) {
            if (gid == rr) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(&sh_fwht_warp[n * 8 + tid4 * 2]) =
                        make_float2(o_frag[n][0], o_frag[n][1]);
                }
            }
        } else {
            if (gid == (rr - 8)) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(&sh_fwht_warp[n * 8 + tid4 * 2]) =
                        make_float2(o_frag[n][2], o_frag[n][3]);
                }
            }
        }
        __syncwarp();

        const int src_lane = (rr & 7) * 4;
        const float m_val = __shfl_sync(0xFFFFFFFFu, (rr < 8) ? m_row0 : m_row1, src_lane);
        const float l_val = __shfl_sync(0xFFFFFFFFu, (rr < 8) ? l_row0 : l_row1, src_lane);

        const int r = row_base + rr;
        const int t_r = r / g_tile;
        const int g_r = r - t_r * g_tile;
        const int m_r = group_base + t_r;
        const int h_r = h_base + g_r;

        const float4 acc = *reinterpret_cast<const float4*>(&sh_fwht_warp[d0]);
        if (S > 1) {
            const int64_t part_idx = (static_cast<int64_t>(m_r) * H_q + h_r) * S + s;
            if (lane == 0) {
                partial_m[part_idx] = (l_val > 0.0f) ? (m_val * kLn2) : -FLT_MAX;
                partial_l[part_idx] = l_val;
            }
            *reinterpret_cast<float4*>(partial_out + part_idx * 128LL + d0) = acc;
            __syncwarp();
            continue;
        }

        const float sink_log2 =
            ink_load_f32(sinks, static_cast<int64_t>(m_r) * sink_row_stride + h_r, sink_dtype) * kLog2e;
        const float m_tot = (l_val > 0.0f) ? fmaxf(sink_log2, m_val) : sink_log2;
        const float sink_wt = exp2f(sink_log2 - m_tot);
        const float blk_wt = (l_val > 0.0f) ? exp2f(m_val - m_tot) : 0.0f;
        const float l_tot = sink_wt + l_val * blk_wt;
        const float inv_l = blk_wt / fmaxf(l_tot, 1e-12f);

        float v0 = acc.x * inv_l;
        float v1 = acc.y * inv_l;
        float v2 = acc.z * inv_l;
        float v3 = acc.w * inv_l;

        if (do_r4_fwht) {
            __syncwarp();
            *reinterpret_cast<float4*>(&sh_fwht_warp[d0]) = make_float4(v0, v1, v2, v3);
            ink_fwht_warp_smem(sh_fwht_warp, 128, lane);
            const float4 fv = *reinterpret_cast<const float4*>(&sh_fwht_warp[d0]);
            v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
        }

        const int64_t out_base = (static_cast<int64_t>(m_r) * H_q + h_r) * 128LL + d0;
        if (gate_attn != nullptr) {
            const int64_t gate_base =
                static_cast<int64_t>(m_r) * gate_row_stride + static_cast<int64_t>(h_r) * 128LL + d0;
            v0 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 0, gate_dtype));
            v1 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 1, gate_dtype));
            v2 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 2, gate_dtype));
            v3 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + 3, gate_dtype));
        }
        if (out_dtype == 2 && ink_is_aligned8(final_out)) {
            uint2 u2;
            u2.x = ink_f2_to_bf16x2_u32(v0, v1);
            u2.y = ink_f2_to_bf16x2_u32(v2, v3);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(final_out) + out_base) = u2;
        } else {
            ink_store_f32(final_out, out_base + 0, v0, out_dtype);
            ink_store_f32(final_out, out_base + 1, v1, out_dtype);
            ink_store_f32(final_out, out_base + 2, v2, out_dtype);
            ink_store_f32(final_out, out_base + 3, v3, out_dtype);
        }
        __syncwarp();
    }
}

__global__ void inkling_splitk_reduce_gate_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const void* __restrict__ sinks,
    int sink_dtype,
    int64_t sink_row_stride,
    const void* __restrict__ gate_attn,
    int gate_dtype,
    int64_t gate_row_stride,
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
    ink_pdl_wait_dependents();
    const float sink = ink_load_f32(sinks, static_cast<int64_t>(m) * sink_row_stride + h, sink_dtype);

    float m_tot = sink;
    for (int s = lane; s < S; s += kWarpSize) {
        const float ls = partial_l[part_base + s];
        if (ls > 0.0f) {
            m_tot = fmaxf(m_tot, partial_m[part_base + s]);
        }
    }
    m_tot = ink_warp_max(m_tot);

    __shared__ float sh_sc[256];
    float l_sum = 0.0f;
    for (int s = lane; s < S; s += kWarpSize) {
        const float ls = partial_l[part_base + s];
        float sc = 0.0f;
        if (ls > 0.0f) {
            sc = expf(partial_m[part_base + s] - m_tot);
            l_sum += ls * sc;
        }
        if (s < 256) {
            sh_sc[s] = sc;
        }
    }
    const float l_tot = expf(sink - m_tot) + ink_warp_sum(l_sum);
    const float inv_l = 1.0f / fmaxf(l_tot, 1e-12f);
    __syncwarp();

    __shared__ float sh_out[kMaxHeadDim];
    const int64_t out_base = mh_idx * D;
    const int64_t gate_base = static_cast<int64_t>(m) * gate_row_stride + static_cast<int64_t>(h) * D;

    if (D == 128 && S <= 256 && ink_is_aligned16(partial_out)) {
        const int d0 = lane * 4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float sc = sh_sc[s];
            if (sc > 0.0f) {
                const float4 pv = *reinterpret_cast<const float4*>(partial_out + (part_base + s) * 128LL + d0);
                a0 = fmaf(sc, pv.x, a0);
                a1 = fmaf(sc, pv.y, a1);
                a2 = fmaf(sc, pv.z, a2);
                a3 = fmaf(sc, pv.w, a3);
            }
        }
        a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
        if (do_inv_fwht) {
            *reinterpret_cast<float4*>(&sh_out[d0]) = make_float4(a0, a1, a2, a3);
            ink_fwht_warp_smem(sh_out, 128, lane);
            const float4 fv = *reinterpret_cast<const float4*>(&sh_out[d0]);
            a0 = fv.x; a1 = fv.y; a2 = fv.z; a3 = fv.w;
        }
        if (gate_attn != nullptr) {
            a0 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d0 + 0, gate_dtype));
            a1 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d0 + 1, gate_dtype));
            a2 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d0 + 2, gate_dtype));
            a3 *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d0 + 3, gate_dtype));
        }
        if (out_dtype == 2 && ink_is_aligned8(final_out)) {
            uint2 u2;
            u2.x = ink_f2_to_bf16x2_u32(a0, a1);
            u2.y = ink_f2_to_bf16x2_u32(a2, a3);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(final_out) + out_base + d0) = u2;
        } else {
            ink_store_f32(final_out, out_base + d0 + 0, a0, out_dtype);
            ink_store_f32(final_out, out_base + d0 + 1, a1, out_dtype);
            ink_store_f32(final_out, out_base + d0 + 2, a2, out_dtype);
            ink_store_f32(final_out, out_base + d0 + 3, a3, out_dtype);
        }
        ink_pdl_trigger_launch_completion();
        return;
    }

    if (S <= 256) {
        for (int d = lane; d < D; d += kWarpSize) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                const float sc = sh_sc[s];
                if (sc > 0.0f) {
                    acc = fmaf(sc, partial_out[(part_base + s) * D + d], acc);
                }
            }
            sh_out[d] = acc * inv_l;
        }
    } else {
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
    }
    __syncwarp();

    if (do_inv_fwht) {
        ink_fwht_warp_smem(sh_out, D, lane);
    }

    for (int d = lane; d < D; d += kWarpSize) {
        float val = sh_out[d];
        if (gate_attn != nullptr) {
            val *= ink_sigmoid(ink_load_f32(gate_attn, gate_base + d, gate_dtype));
        }
        ink_store_f32(final_out, out_base + d, val, out_dtype);
    }
    ink_pdl_trigger_launch_completion();
}

// ===========================================================================
// Kernel 5: mate_cuda_inkling_post_attn_mlp_pre
//   Fuses post_attn_sconv + ring update + is_block_boundary residual/block write
//   + mlp_input BlockAttentionResidual + optional mlp_message_gate + mlp_norm.
// ===========================================================================

__global__ void __launch_bounds__(kPrePostThreads, 2)
inkling_post_attn_mlp_pre_kernel(
    const void* __restrict__ attn_out,
    int attn_dtype,
    const void* __restrict__ block_residual,
    int res_in_dtype,
    void* __restrict__ block_states,
    int blk_dtype,
    int blk_cap,
    int n_blocks,
    const float* __restrict__ sconv_w,
    void* __restrict__ conv_buf,
    int conv_dtype,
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
    bool slots_grouped,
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

    __shared__ float sh_multi[2][2][kPrePostWarps];
    __shared__ float sh_blk_warp[8][2][kPrePostWarps];

    ink_pdl_wait_dependents();
    __shared__ float sh_red_warp[1][kPrePostWarps];
    __shared__ float sh_red_out[1];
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
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m, pos_m - l, slots_grouped);
        }
    }
    __syncthreads();

    const int64_t m_h_off = static_cast<int64_t>(m) * H;
    const int64_t m_blk_base = static_cast<int64_t>(m) * blk_cap * H;
    const int h8 = H >> 3;

    // Post-attention convolution, block-boundary residual, and optional block_states write.
    const bool can_vec_sconv =
        ((H & 7) == 0) &&
        ink_is_aligned16(attn_out) &&
        ink_is_aligned16(conv_buf) &&
        ink_is_aligned16(block_residual) &&
        ink_is_aligned16(block_states) &&
        ink_is_aligned16(out_residual);

    if (can_vec_sconv) {
        const int64_t ring_cur_off =
            (write_conv_inline && pos_m >= 0)
                ? ((slot_m * static_cast<int64_t>(conv_cap) + (pos_m % static_cast<int64_t>(conv_cap))) * H)
                : 0;
        const bool fast_k4 = (K_conv == 4) && ink_is_aligned16(sconv_w);
        const float4* sconv_w_f4 = fast_k4 ? reinterpret_cast<const float4*>(sconv_w) : nullptr;
        for (int v = tid; v < h8; v += kPrePostThreads) {
            const int d0 = v << 3;
            float x0[8], br[8], acc[8];
            ink_load_vec8(attn_out, m_h_off, v, attn_dtype, x0);
            ink_load_vec8(block_residual, m_h_off, v, res_in_dtype, br);
            if (fast_k4) {
                float4 sw[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sw[k] = sconv_w_f4[d0 + k];
                    acc[k] = sw[k].x * x0[k];
                }
                for (int l = 1; l < 4; ++l) {
                    const int st = sh_src_tok[l];
                    if (st >= 0 || st == -1) {
                        float xl[8];
                        if (st >= 0) {
                            ink_load_vec8(attn_out, static_cast<int64_t>(st) * H, v, attn_dtype, xl);
                        } else {
                            const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                            ink_load_vec8(
                                conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H, v, conv_dtype, xl);
                        }
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float wl = (l == 1) ? sw[k].y : ((l == 2) ? sw[k].z : sw[k].w);
                            acc[k] = fmaf(wl, xl[k], acc[k]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] = sconv_w[static_cast<int64_t>(d0 + k) * K_conv + 0] * x0[k];
                }
                for (int l = 1; l < K_conv; ++l) {
                    const int st = sh_src_tok[l];
                    if (st >= 0) {
                        float xl[8];
                        ink_load_vec8(attn_out, static_cast<int64_t>(st) * H, v, attn_dtype, xl);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[k] = fmaf(sconv_w[static_cast<int64_t>(d0 + k) * K_conv + l], xl[k], acc[k]);
                        }
                    } else if (st == -1) {
                        const int64_t ring_lag = (pos_m - l) % static_cast<int64_t>(conv_cap);
                        float xl[8];
                        ink_load_vec8(
                            conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H, v, conv_dtype, xl);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[k] = fmaf(sconv_w[static_cast<int64_t>(d0 + k) * K_conv + l], xl[k], acc[k]);
                        }
                    }
                }
            }
            if (write_conv_inline && pos_m >= 0) {
                ink_store_vec8(conv_buf, ring_cur_off, v, x0, conv_dtype);
            }
            if (is_block_boundary && blk_cap > n_blocks) {
                ink_store_vec8(block_states, m_blk_base + static_cast<int64_t>(n_blocks) * H, v, br, blk_dtype);
            }
            float h_mid[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float conv_val = ink_round_dtype((acc[k] + x0[k]) * conv_out_scale, attn_dtype);
                h_mid[k] = is_block_boundary ? conv_val : (br[k] + conv_val);
            }
            ink_store_vec8(out_residual, m_h_off, v, h_mid, 0);
            ink_store_vec8(s_h, 0, v, h_mid, 0);
        }
    } else {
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
                    xl = ink_load_f32(
                        conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H + d, conv_dtype);
                }
                acc = fmaf(sconv_w[static_cast<int64_t>(d) * K_conv + l], xl, acc);
            }
            const float conv_val = ink_round_dtype((acc + x0) * conv_out_scale, attn_dtype);
            if (write_conv_inline && pos_m >= 0) {
                const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
                ink_store_f32(
                    conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * H + d, x0, conv_dtype);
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
    }
    __syncthreads();

    // MLP BlockAttentionResidual over [block_states[0..n_blocks-1], (block_residual if boundary), h_mid].
    const int n_total = n_blocks + (is_block_boundary ? 2 : 1);
    const bool can_vec_ar =
        ((H & 7) == 0) &&
        ink_is_aligned16(block_residual) &&
        (n_blocks == 0 || ink_is_aligned16(block_states)) &&
        ink_is_aligned16(mlp_res_q);

    if (can_vec_ar && n_total <= 8 && h8 <= kPrePostThreads) {
        float qv[8];
        const bool active_v = (tid < h8);
        if (active_v) {
            ink_load_vec8(mlp_res_q, 0, tid, mlp_q_dtype, qv);
        }
        for (int b = 0; b < n_total; ++b) {
            float sq = 0.0f;
            float dot = 0.0f;
            if (active_v) {
                const bool is_h_mid = (b == n_total - 1);
                const bool is_boundary_blk = (is_block_boundary && b == n_blocks);
                const int64_t b_off = is_h_mid
                    ? 0
                    : (is_boundary_blk ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H));
                const void* src_ptr = is_h_mid
                    ? static_cast<const void*>(s_h)
                    : (is_boundary_blk ? block_residual : static_cast<const void*>(block_states));
                const int src_dt = is_h_mid ? 0 : (is_boundary_blk ? res_in_dtype : blk_dtype);
                float xv[8];
                ink_load_vec8(src_ptr, b_off, tid, src_dt, xv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sq = fmaf(xv[k], xv[k], sq);
                    dot = fmaf(xv[k], qv[k], dot);
                }
            }
            sq = ink_warp_sum(sq);
            dot = ink_warp_sum(dot);
            if (lane == 0) {
                sh_blk_warp[b][0][warp_id] = sq;
                sh_blk_warp[b][1][warp_id] = dot;
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int b = 0; b < n_total; ++b) {
                float t0 = 0.0f, t1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < kPrePostWarps; ++w) {
                    t0 += sh_blk_warp[b][0][w];
                    t1 += sh_blk_warp[b][1][w];
                }
                const float inv_rms = rsqrtf(t0 * inv_H + eps);
                sh_inv_rms[b] = inv_rms;
                sh_scores[b] = t1 * inv_rms * inv_sqrt_H;
            }
        }
    } else {
        for (int b = 0; b < n_total; ++b) {
            float sq = 0.0f;
            float dot = 0.0f;
            const bool is_h_mid = (b == n_total - 1);
            const bool is_boundary_blk = (is_block_boundary && b == n_blocks);
            const int64_t b_off = is_h_mid
                ? 0
                : (is_boundary_blk ? m_h_off : (m_blk_base + static_cast<int64_t>(b) * H));
            const void* src_ptr = is_h_mid
                ? static_cast<const void*>(s_h)
                : (is_boundary_blk ? block_residual : static_cast<const void*>(block_states));
            const int src_dt = is_h_mid ? 0 : (is_boundary_blk ? res_in_dtype : blk_dtype);
            if (can_vec_ar) {
                for (int v = tid; v < h8; v += kPrePostThreads) {
                    float xv[8], qv[8];
                    ink_load_vec8(src_ptr, b_off, v, src_dt, xv);
                    ink_load_vec8(mlp_res_q, 0, v, mlp_q_dtype, qv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sq = fmaf(xv[k], xv[k], sq);
                        dot = fmaf(xv[k], qv[k], dot);
                    }
                }
            } else {
                for (int d = tid; d < H; d += kPrePostThreads) {
                    const float x = ink_load_f32(src_ptr, b_off + d, src_dt);
                    sq = fmaf(x, x, sq);
                    dot = fmaf(x, ink_load_f32(mlp_res_q, d, mlp_q_dtype), dot);
                }
            }
            const float vals[2] = {sq, dot};
            float tots[2];
            ink_block_sum_to_t0_k<2>(vals, tots, sh_multi[b & 1], tid);
            if (tid == 0) {
                const float inv_rms = rsqrtf(tots[0] * inv_H + eps);
                sh_inv_rms[b] = inv_rms;
                sh_scores[b] = tots[1] * inv_rms * inv_sqrt_H;
            }
        }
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
    const bool can_vec_h =
        ((H & 7) == 0) &&
        ink_is_aligned16(block_residual) &&
        (n_blocks == 0 || ink_is_aligned16(block_states));
    const bool can_vec_out =
        ((H & 7) == 0) &&
        ink_is_aligned16(post_attn_norm_w) &&
        ink_is_aligned16(out_mlp_in);

    // Single-pass register-resident fast path when no MLP message gate and H <= 8 * kPrePostThreads.
    if (!has_mlp_msg && can_vec_h && can_vec_out && h8 <= kPrePostThreads) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool active_v = (tid < h8);
        if (active_v) {
            for (int b = 0; b < n_blocks; ++b) {
                float xv[8];
                ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, tid, blk_dtype, xv);
                const float wb = sh_w_scaled[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, xv[k], acc[k]);
            }
            if (is_block_boundary) {
                float br[8];
                ink_load_vec8(block_residual, m_h_off, tid, res_in_dtype, br);
                const float wb = sh_w_scaled[n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, br[k], acc[k]);
            }
            float hm[8];
            ink_load_vec8(s_h, 0, tid, 0, hm);
            const float wc = sh_w_scaled[n_total - 1];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(wc, hm[k], acc[k]);
                sq_h = fmaf(acc[k], acc[k], sq_h);
            }
        }
        const float sq_in_h[1] = {sq_h};
        float sq_tot_h[1];
        ink_block_sum_k<1>(sq_in_h, sq_tot_h, sh_red_warp, sh_red_out, tid);
        const float inv_rms_out = rsqrtf(sq_tot_h[0] * inv_H + eps);
        if (active_v) {
            float wv[8];
            ink_load_vec8(post_attn_norm_w, 0, tid, norm_dtype, wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = acc[k] * inv_rms_out * wv[k];
            ink_store_vec8(out_mlp_in, m_h_off, tid, acc, out_dtype);
        }
        return;
    }

    if (can_vec_h) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_blocks; ++b) {
                float xv[8];
                ink_load_vec8(block_states, m_blk_base + static_cast<int64_t>(b) * H, v, blk_dtype, xv);
                const float wb = sh_w_scaled[b];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, xv[k], acc[k]);
            }
            if (is_block_boundary) {
                float br[8];
                ink_load_vec8(block_residual, m_h_off, v, res_in_dtype, br);
                const float wb = sh_w_scaled[n_blocks];
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(wb, br[k], acc[k]);
            }
            float hm[8];
            ink_load_vec8(s_h, 0, v, 0, hm);
            const float wc = sh_w_scaled[n_total - 1];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(wc, hm[k], acc[k]);
                sq_h = fmaf(acc[k], acc[k], sq_h);
            }
            ink_store_vec8(s_h, 0, v, acc, 0);
        }
    } else {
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
    }
    const float sq_in_h[1] = {sq_h};
    float sq_tot_h[1];
    ink_block_sum_k<1>(sq_in_h, sq_tot_h, sh_red_warp, sh_red_out, tid);
    const float inv_rms_h = rsqrtf(sq_tot_h[0] * inv_H + eps);

    // Optional single-CTA mlp_message_gate fallback.
    float inv_rms_out = inv_rms_h;
    if (has_mlp_msg) {
        float sq_m = 0.0f;
        for (int d = tid; d < H; d += kPrePostThreads) {
            const float mv = ink_load_f32(mlp_msg, m_h_off + d, mlp_msg_dtype);
            s_msg[d] = mv;
            sq_m = fmaf(mv, mv, sq_m);
        }
        const float sq_in_m[1] = {sq_m};
        float sq_tot_m[1];
        ink_block_sum_k<1>(sq_in_m, sq_tot_m, sh_red_warp, sh_red_out, tid);
        const float inv_rms_m = rsqrtf(sq_tot_m[0] * inv_H + eps);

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
        const float sq_in_o[1] = {sq_out};
        float sq_tot_o[1];
        ink_block_sum_k<1>(sq_in_o, sq_tot_o, sh_red_warp, sh_red_out, tid);
        inv_rms_out = rsqrtf(sq_tot_o[0] * inv_H + eps);
    }

    // Weighted post_attn_norm write.
    if (can_vec_out) {
        for (int v = tid; v < h8; v += kPrePostThreads) {
            float hv[8], wv[8];
            ink_load_vec8(s_h, 0, v, 0, hv);
            ink_load_vec8(post_attn_norm_w, 0, v, norm_dtype, wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) hv[k] = hv[k] * inv_rms_out * wv[k];
            ink_store_vec8(out_mlp_in, m_h_off, v, hv, out_dtype);
        }
    } else {
        for (int d = tid; d < H; d += kPrePostThreads) {
            const float val = s_h[d] * inv_rms_out * ink_load_f32(post_attn_norm_w, d, norm_dtype);
            ink_store_f32(out_mlp_in, m_h_off + d, val, out_dtype);
        }
    }
    ink_pdl_trigger_launch_completion();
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
    void* __restrict__ conv_buf,
    int conv_dtype,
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
    bool write_conv_inline,
    bool slots_grouped) {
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
                slot_ids, pos_ids, is_slot_i64, is_pos_i64, m, slot_m, pos_m, pos_m - l, slots_grouped);
        }
    }
    __syncthreads();

    ink_pdl_wait_dependents();

    if (d >= H) {
        ink_pdl_trigger_launch_completion();
        return;
    }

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
            xl = ink_load_f32(
                conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_lag) * H + d, conv_dtype);
        }
        acc = fmaf(sconv_w[static_cast<int64_t>(d) * K_conv + l], xl, acc);
    }
    const float out_scale = rsqrtf(static_cast<float>(K_conv + 1));
    const float conv_val = ink_round_dtype((acc + x0) * out_scale, mlp_dtype);

    if (write_conv_inline && pos_m >= 0) {
        const int64_t ring_cur = pos_m % static_cast<int64_t>(conv_cap);
        ink_store_f32(
            conv_buf, (slot_m * static_cast<int64_t>(conv_cap) + ring_cur) * H + d, x0, conv_dtype);
    }

    const float res_val = ink_load_f32(residual, m_h_off + d, res_dtype);
    ink_store_f32(out_ptr, m_h_off + d, res_val + conv_val, out_dtype);
    ink_pdl_trigger_launch_completion();
}

// ===========================================================================
// Kernel 7: mate_cuda_inkling_router_topk
//   Stage A (M <= 8): warp-per-expert FP32-accumulated router GEMV with
//   identical accumulation order across M=1..8 (grid = (ceil(E/2), M)).
//   Stage B (all M): sigmoid + bias + deterministic top-K + renorm + scale.
// ===========================================================================

__global__ void __launch_bounds__(kRouterLogitThreads, 4)
inkling_router_logits_small_m_kernel(
    const void* __restrict__ x_ptr,
    int x_dtype,
    const void* __restrict__ w_ptr,
    int w_dtype,
    float* __restrict__ logits_f32,
    int M,
    int E,
    int H) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * kRouterLogitWarps + warp_id;
    const int m = static_cast<int>(blockIdx.y);
    if (e >= E || m >= M) return;

    const int64_t x_off = static_cast<int64_t>(m) * H;
    const int64_t w_off = static_cast<int64_t>(e) * H;
    float acc = 0.0f;

    const bool aligned = ink_is_aligned16(x_ptr) && ink_is_aligned16(w_ptr);
    if (x_dtype == 2 && w_dtype == 2 && (H & 7) == 0 && aligned) {
        const int h8 = H >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr) + x_off);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(w_ptr) + w_off);
        for (int k = lane; k < h8; k += kWarpSize) {
            const uint4 wv = ink_ldg_noalloc_u4(w_u4 + k);
            const uint4 xv = x_u4[k];
            acc = ink_bf16x2_dot_f32(wv.x, xv.x, acc);
            acc = ink_bf16x2_dot_f32(wv.y, xv.y, acc);
            acc = ink_bf16x2_dot_f32(wv.z, xv.z, acc);
            acc = ink_bf16x2_dot_f32(wv.w, xv.w, acc);
        }
    } else if (x_dtype == 2 && w_dtype == 0 && (H & 7) == 0 && aligned) {
        const int h8 = H >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr) + x_off);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const float*>(w_ptr) + w_off);
        for (int k = lane; k < h8; k += kWarpSize) {
            const uint4 xv = x_u4[k];
            const uint4 wa = ink_ldg_noalloc_u4(w_u4 + k * 2 + 0);
            const uint4 wb = ink_ldg_noalloc_u4(w_u4 + k * 2 + 1);
            const float2 x0 = ink_bf16x2_to_f2(xv.x);
            const float2 x1 = ink_bf16x2_to_f2(xv.y);
            const float2 x2 = ink_bf16x2_to_f2(xv.z);
            const float2 x3 = ink_bf16x2_to_f2(xv.w);
            acc = fmaf(x0.x, __uint_as_float(wa.x), acc);
            acc = fmaf(x0.y, __uint_as_float(wa.y), acc);
            acc = fmaf(x1.x, __uint_as_float(wa.z), acc);
            acc = fmaf(x1.y, __uint_as_float(wa.w), acc);
            acc = fmaf(x2.x, __uint_as_float(wb.x), acc);
            acc = fmaf(x2.y, __uint_as_float(wb.y), acc);
            acc = fmaf(x3.x, __uint_as_float(wb.z), acc);
            acc = fmaf(x3.y, __uint_as_float(wb.w), acc);
        }
    } else if (x_dtype == 0 && w_dtype == 0 && (H & 3) == 0 && aligned) {
        const int h4 = H >> 2;
        const float4* x_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(x_ptr) + x_off);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const float*>(w_ptr) + w_off);
        for (int k = lane; k < h4; k += kWarpSize) {
            const float4 xv = x_f4[k];
            const uint4 wv = ink_ldg_noalloc_u4(w_u4 + k);
            acc = fmaf(xv.x, __uint_as_float(wv.x), acc);
            acc = fmaf(xv.y, __uint_as_float(wv.y), acc);
            acc = fmaf(xv.z, __uint_as_float(wv.z), acc);
            acc = fmaf(xv.w, __uint_as_float(wv.w), acc);
        }
    } else {
        for (int k = lane; k < H; k += kWarpSize) {
            acc = fmaf(ink_load_f32(x_ptr, x_off + k, x_dtype),
                       ink_load_f32(w_ptr, w_off + k, w_dtype), acc);
        }
    }

    acc = ink_warp_sum(acc);
    if (lane == 0) {
        logits_f32[static_cast<int64_t>(m) * E + e] = acc;
    }
}

__global__ void __launch_bounds__(kRouterTopkThreads, 4)
inkling_router_topk_select_kernel(
    const void* __restrict__ logits,
    int logits_dtype,
    const void* __restrict__ router_bias,
    int bias_dtype,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int E,
    int top_k,
    float route_scale,
    bool renorm) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    __shared__ int32_t sh_chosen[kRouterMaxTopK];
    __shared__ float sh_raw[kRouterMaxTopK];
    __shared__ float sh_wmax[kRouterTopkWarps];
    __shared__ int32_t sh_widx[kRouterTopkWarps];
    __shared__ float sh_wsig[kRouterTopkWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(m) * E;

    if (E <= kRouterTopkThreads) {
        float my_sig = 0.0f;
        float my_sel = -FLT_MAX;
        bool taken = (tid >= E);
        if (tid < E) {
            const float logit = ink_load_f32(logits, row_off + tid, logits_dtype);
            my_sig = ink_sigmoid(logit);
            const float b = (router_bias != nullptr) ? ink_load_f32(router_bias, tid, bias_dtype) : 0.0f;
            my_sel = my_sig + b;
        }
        for (int step = 0; step < top_k; ++step) {
            float best_sel = taken ? -FLT_MAX : my_sel;
            float best_sig = taken ? 0.0f : my_sig;
            int best_e = taken ? INT_MAX : tid;

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float o_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, off);
                const float o_sig = __shfl_xor_sync(0xFFFFFFFFu, best_sig, off);
                const int o_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (o_sel > best_sel || (o_sel == best_sel && o_e < best_e)) {
                    best_sel = o_sel;
                    best_sig = o_sig;
                    best_e = o_e;
                }
            }
            if (lane == 0) {
                sh_wmax[warp_id] = best_sel;
                sh_widx[warp_id] = best_e;
                sh_wsig[warp_id] = best_sig;
            }
            __syncthreads();
            if (tid == 0) {
                float g_sel = sh_wmax[0];
                int g_e = sh_widx[0];
                float g_sig = sh_wsig[0];
                #pragma unroll
                for (int w = 1; w < kRouterTopkWarps; ++w) {
                    const float ws = sh_wmax[w];
                    const int we = sh_widx[w];
                    if (ws > g_sel || (ws == g_sel && we < g_e)) {
                        g_sel = ws;
                        g_e = we;
                        g_sig = sh_wsig[w];
                    }
                }
                sh_chosen[step] = (g_e == INT_MAX) ? -1 : g_e;
                sh_raw[step] = g_sig;
            }
            __syncthreads();
            if (tid == sh_chosen[step]) {
                taken = true;
            }
        }
    } else {
        for (int step = 0; step < top_k; ++step) {
            float best_sel = -FLT_MAX;
            float best_sig = 0.0f;
            int best_e = INT_MAX;

            for (int e = tid; e < E; e += kRouterTopkThreads) {
                bool already = false;
                for (int p = 0; p < step; ++p) {
                    if (sh_chosen[p] == e) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;
                const float logit = ink_load_f32(logits, row_off + e, logits_dtype);
                const float sig = ink_sigmoid(logit);
                const float b = (router_bias != nullptr) ? ink_load_f32(router_bias, e, bias_dtype) : 0.0f;
                const float sel = sig + b;
                if (sel > best_sel || (sel == best_sel && e < best_e)) {
                    best_sel = sel;
                    best_sig = sig;
                    best_e = e;
                }
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float o_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, off);
                const float o_sig = __shfl_xor_sync(0xFFFFFFFFu, best_sig, off);
                const int o_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (o_sel > best_sel || (o_sel == best_sel && o_e < best_e)) {
                    best_sel = o_sel;
                    best_sig = o_sig;
                    best_e = o_e;
                }
            }
            if (lane == 0) {
                sh_wmax[warp_id] = best_sel;
                sh_widx[warp_id] = best_e;
                sh_wsig[warp_id] = best_sig;
            }
            __syncthreads();
            if (tid == 0) {
                float g_sel = sh_wmax[0];
                int g_e = sh_widx[0];
                float g_sig = sh_wsig[0];
                #pragma unroll
                for (int w = 1; w < kRouterTopkWarps; ++w) {
                    const float ws = sh_wmax[w];
                    const int we = sh_widx[w];
                    if (ws > g_sel || (ws == g_sel && we < g_e)) {
                        g_sel = ws;
                        g_e = we;
                        g_sig = sh_wsig[w];
                    }
                }
                sh_chosen[step] = (g_e == INT_MAX) ? -1 : g_e;
                sh_raw[step] = g_sig;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int64_t out_base = static_cast<int64_t>(m) * top_k;
        float denom = 0.0f;
        if (renorm) {
            for (int k = 0; k < top_k; ++k) {
                denom += sh_raw[k];
            }
        }
        const float mul = renorm
            ? ((denom > 1e-20f) ? (route_scale / denom) : 0.0f)
            : route_scale;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[out_base + k] = sh_chosen[k];
            topk_weights[out_base + k] = sh_raw[k] * mul;
        }
    }
}

// Single-launch fused router GEMV + sigmoid + bias + deterministic top-K for M in [1..8].
// Phase 1 splits E across up to 64 CTAs (4 warps = 4 experts/CTA, sharing gate_w loads across M).
// Last arriving CTA runs Phase 2 top-K from L2-coherent logits_f32, saving 48 kernel launches/step
// while keeping bit-exact M=1..8 parity and zero spin-wait deadlock risk.
template <int M_STATIC>
__global__ void __launch_bounds__(kRouterTopkThreads, 4)
inkling_router_fused_small_m_kernel(
    const void* __restrict__ x_ptr,
    int x_dtype,
    const void* __restrict__ w_ptr,
    int w_dtype,
    const void* __restrict__ router_bias,
    int bias_dtype,
    float* __restrict__ logits_f32,
    int32_t* __restrict__ done_counter,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E,
    int H,
    int top_k,
    float route_scale,
    bool renorm) {
    const int cta_id = static_cast<int>(blockIdx.x);
    const int k_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int stride_e = k_ctas * kRouterTopkWarps;
    const bool aligned = ink_is_aligned16(x_ptr) && ink_is_aligned16(w_ptr);

    for (int e = cta_id * kRouterTopkWarps + warp_id; e < E; e += stride_e) {
        const int64_t w_off = static_cast<int64_t>(e) * H;
        float acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            acc[m] = 0.0f;
        }

        if (x_dtype == 2 && w_dtype == 2 && (H & 7) == 0 && aligned) {
            const int h8 = H >> 3;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(w_ptr) + w_off);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
            for (int k = lane; k < h8; k += kWarpSize) {
                const uint4 wv = ink_ldg_noalloc_u4(w_u4 + k);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * h8 + k);
                    acc[m] = ink_bf16x2_dot_f32(wv.x, xv.x, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.y, xv.y, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.z, xv.z, acc[m]);
                    acc[m] = ink_bf16x2_dot_f32(wv.w, xv.w, acc[m]);
                }
            }
        } else if (x_dtype == 2 && w_dtype == 0 && (H & 7) == 0 && aligned) {
            const int h8 = H >> 3;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const float*>(w_ptr) + w_off);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
            for (int k = lane; k < h8; k += kWarpSize) {
                const uint4 wa = ink_ldg_noalloc_u4(w_u4 + k * 2 + 0);
                const uint4 wb = ink_ldg_noalloc_u4(w_u4 + k * 2 + 1);
                const float w0 = __uint_as_float(wa.x);
                const float w1 = __uint_as_float(wa.y);
                const float w2 = __uint_as_float(wa.z);
                const float w3 = __uint_as_float(wa.w);
                const float w4 = __uint_as_float(wb.x);
                const float w5 = __uint_as_float(wb.y);
                const float w6 = __uint_as_float(wb.z);
                const float w7 = __uint_as_float(wb.w);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * h8 + k);
                    const float2 x0 = ink_bf16x2_to_f2(xv.x);
                    const float2 x1 = ink_bf16x2_to_f2(xv.y);
                    const float2 x2 = ink_bf16x2_to_f2(xv.z);
                    const float2 x3 = ink_bf16x2_to_f2(xv.w);
                    acc[m] = fmaf(x0.x, w0, acc[m]);
                    acc[m] = fmaf(x0.y, w1, acc[m]);
                    acc[m] = fmaf(x1.x, w2, acc[m]);
                    acc[m] = fmaf(x1.y, w3, acc[m]);
                    acc[m] = fmaf(x2.x, w4, acc[m]);
                    acc[m] = fmaf(x2.y, w5, acc[m]);
                    acc[m] = fmaf(x3.x, w6, acc[m]);
                    acc[m] = fmaf(x3.y, w7, acc[m]);
                }
            }
        } else if (x_dtype == 0 && w_dtype == 0 && (H & 3) == 0 && aligned) {
            const int h4 = H >> 2;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const float*>(w_ptr) + w_off);
            const float4* x_f4 = reinterpret_cast<const float4*>(x_ptr);
            for (int k = lane; k < h4; k += kWarpSize) {
                const uint4 wv = ink_ldg_noalloc_u4(w_u4 + k);
                const float w0 = __uint_as_float(wv.x);
                const float w1 = __uint_as_float(wv.y);
                const float w2 = __uint_as_float(wv.z);
                const float w3 = __uint_as_float(wv.w);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const float4 xv = __ldg(x_f4 + static_cast<int64_t>(m) * h4 + k);
                    acc[m] = fmaf(xv.x, w0, acc[m]);
                    acc[m] = fmaf(xv.y, w1, acc[m]);
                    acc[m] = fmaf(xv.z, w2, acc[m]);
                    acc[m] = fmaf(xv.w, w3, acc[m]);
                }
            }
        } else {
            for (int k = lane; k < H; k += kWarpSize) {
                const float wv = ink_load_f32(w_ptr, w_off + k, w_dtype);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    acc[m] = fmaf(ink_load_f32(x_ptr, static_cast<int64_t>(m) * H + k, x_dtype), wv, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const float s = ink_warp_sum(acc[m]);
            if (lane == 0) {
                logits_f32[static_cast<int64_t>(m) * E + e] = s;
            }
        }
    }

    __shared__ int sh_is_last;
    __shared__ int32_t sh_chosen[kRouterMaxTopK];
    __shared__ float sh_raw[kRouterMaxTopK];
    __shared__ float sh_wmax[kRouterTopkWarps];
    __shared__ int32_t sh_widx[kRouterTopkWarps];
    __shared__ float sh_wsig[kRouterTopkWarps];

    __syncthreads();
    if (k_ctas > 1) {
        __threadfence();
        if (tid == 0) {
            const int prev = atomicAdd(done_counter, 1);
            sh_is_last = (prev + 1 == k_ctas) ? 1 : 0;
        }
        __syncthreads();
        if (sh_is_last == 0) return;
        if (tid == 0) {
            atomicExch(done_counter, 0);
        }
        __threadfence();
        __syncthreads();
    }

    const float my_bias =
        (E <= kRouterTopkThreads && router_bias != nullptr && tid < E)
            ? ink_load_f32(router_bias, tid, bias_dtype)
            : 0.0f;

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const int64_t row_off = static_cast<int64_t>(m) * E;
        if (E <= kRouterTopkThreads) {
            float my_sig = 0.0f;
            float my_sel = -FLT_MAX;
            bool taken = (tid >= E);
            if (tid < E) {
                const float logit = (k_ctas > 1)
                    ? ink_ld_cg_f32(logits_f32 + row_off + tid)
                    : logits_f32[row_off + tid];
                my_sig = ink_sigmoid(logit);
                my_sel = my_sig + my_bias;
            }
            for (int step = 0; step < top_k; ++step) {
                float best_sel = taken ? -FLT_MAX : my_sel;
                float best_sig = taken ? 0.0f : my_sig;
                int best_e = taken ? INT_MAX : tid;

                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const float o_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, off);
                    const float o_sig = __shfl_xor_sync(0xFFFFFFFFu, best_sig, off);
                    const int o_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                    if (o_sel > best_sel || (o_sel == best_sel && o_e < best_e)) {
                        best_sel = o_sel;
                        best_sig = o_sig;
                        best_e = o_e;
                    }
                }
                if (lane == 0) {
                    sh_wmax[warp_id] = best_sel;
                    sh_widx[warp_id] = best_e;
                    sh_wsig[warp_id] = best_sig;
                }
                __syncthreads();
                if (tid == 0) {
                    float g_sel = sh_wmax[0];
                    int g_e = sh_widx[0];
                    float g_sig = sh_wsig[0];
                    #pragma unroll
                    for (int w = 1; w < kRouterTopkWarps; ++w) {
                        const float ws = sh_wmax[w];
                        const int we = sh_widx[w];
                        if (ws > g_sel || (ws == g_sel && we < g_e)) {
                            g_sel = ws;
                            g_e = we;
                            g_sig = sh_wsig[w];
                        }
                    }
                    sh_chosen[step] = (g_e == INT_MAX) ? -1 : g_e;
                    sh_raw[step] = g_sig;
                }
                __syncthreads();
                if (tid == sh_chosen[step]) {
                    taken = true;
                }
            }
        } else {
            for (int step = 0; step < top_k; ++step) {
                float best_sel = -FLT_MAX;
                float best_sig = 0.0f;
                int best_e = INT_MAX;

                for (int e = tid; e < E; e += kRouterTopkThreads) {
                    bool already = false;
                    for (int p = 0; p < step; ++p) {
                        if (sh_chosen[p] == e) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    const float logit = (k_ctas > 1)
                        ? ink_ld_cg_f32(logits_f32 + row_off + e)
                        : logits_f32[row_off + e];
                    const float sig = ink_sigmoid(logit);
                    const float b = (router_bias != nullptr) ? ink_load_f32(router_bias, e, bias_dtype) : 0.0f;
                    const float sel = sig + b;
                    if (sel > best_sel || (sel == best_sel && e < best_e)) {
                        best_sel = sel;
                        best_sig = sig;
                        best_e = e;
                    }
                }

                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const float o_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, off);
                    const float o_sig = __shfl_xor_sync(0xFFFFFFFFu, best_sig, off);
                    const int o_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                    if (o_sel > best_sel || (o_sel == best_sel && o_e < best_e)) {
                        best_sel = o_sel;
                        best_sig = o_sig;
                        best_e = o_e;
                    }
                }
                if (lane == 0) {
                    sh_wmax[warp_id] = best_sel;
                    sh_widx[warp_id] = best_e;
                    sh_wsig[warp_id] = best_sig;
                }
                __syncthreads();
                if (tid == 0) {
                    float g_sel = sh_wmax[0];
                    int g_e = sh_widx[0];
                    float g_sig = sh_wsig[0];
                    #pragma unroll
                    for (int w = 1; w < kRouterTopkWarps; ++w) {
                        const float ws = sh_wmax[w];
                        const int we = sh_widx[w];
                        if (ws > g_sel || (ws == g_sel && we < g_e)) {
                            g_sel = ws;
                            g_e = we;
                            g_sig = sh_wsig[w];
                        }
                    }
                    sh_chosen[step] = (g_e == INT_MAX) ? -1 : g_e;
                    sh_raw[step] = g_sig;
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            const int64_t out_base = static_cast<int64_t>(m) * top_k;
            float denom = 0.0f;
            if (renorm) {
                for (int k = 0; k < top_k; ++k) {
                    denom += sh_raw[k];
                }
            }
            const float mul = renorm
                ? ((denom > 1e-20f) ? (route_scale / denom) : 0.0f)
                : route_scale;
            for (int k = 0; k < top_k; ++k) {
                topk_ids[out_base + k] = sh_chosen[k];
                topk_weights[out_base + k] = sh_raw[k] * mul;
            }
        }
        __syncthreads();
    }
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

    if (M > 0) {
        if (has_messages) {
            constexpr int kNumGates = 3;
            const bool use_tc_gemm = (M >= 9);
            const auto dev_info = ink_get_device_info(h_c.device().index());
            const int k_ctas = use_tc_gemm
                ? 1
                : ink_choose_fused_msg_ctas(dev_info.sm_count, kNumGates, gate_rank, H);
            const int split_k = use_tc_gemm ? 1 : ink_choose_msg_down_split_k(M, kNumGates, gate_rank, H);
            const bool use_bf16_cat = (mdw_dt == 2);
            auto ws = acquire_ink_workspace(
                h_c.device(),
                stream,
                M * kNumGates * H,
                use_tc_gemm ? 1 : (M * kNumGates * split_k * gate_rank),
                use_bf16_cat,
                use_tc_gemm ? 1 : (kNumGates * M * k_ctas));
            __nv_bfloat16* cat_bf16 = use_bf16_cat
                ? reinterpret_cast<__nv_bfloat16*>(ws.norm_cat_bf16.data_ptr<at::BFloat16>())
                : nullptr;
            float* cat_f32 = use_bf16_cat ? nullptr : ws.norm_cat_f32.data_ptr<float>();

            inkling_pre_attn_msg_stage1_kernel<<<static_cast<unsigned int>(M), kPrePostThreads, 0, stream>>>(
                h_c.data_ptr(), h_dt,
                blk_c.data_ptr(), blk_dt, static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
                arq_ptr, arq_dt, arq_rows,
                is_sliding,
                pblk_c.data_ptr(), pblk_dt,
                static_cast<int>(pblk_cap), static_cast<int>(eff_n_prev),
                ph_c.data_ptr(), ph_dt,
                mq_c.data_ptr(), mq_dt,
                mdw_dt,
                static_cast<float>(rms_norm_eps),
                ws.h_raw.data_ptr<float>(),
                ws.msg_raw.data_ptr<float>(),
                cat_bf16,
                cat_f32,
                out_mlp_msg.data_ptr<float>(),
                static_cast<int>(M),
                static_cast<int>(H),
                use_tc_gemm);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            if (use_tc_gemm) {
                const bool tc_bf16 = (mdw_dt == 2 && mfw_dt == 2 && mgw_dt == 2);
                auto tc_ws = acquire_ink_msg_tc_workspace(
                    h_c.device(), stream, M * kNumGates * gate_rank, M * kNumGates * H, tc_bf16);
                auto down_3d = tc_ws.down.narrow(0, 0, M * kNumGates * gate_rank).view({kNumGates, M, gate_rank});
                auto f_3d = tc_ws.f_buf.narrow(0, 0, M * kNumGates * H).view({kNumGates, M, H});
                auto g_3d = tc_ws.g_buf.narrow(0, 0, M * kNumGates * H).view({kNumGates, M, H});
                if (tc_bf16) {
                    auto cat_3d = ws.norm_cat_bf16.narrow(0, 0, M * kNumGates * 2 * H).view({kNumGates, M, 2 * H});
                    at::bmm_out(down_3d, cat_3d, mdw_c.transpose(1, 2));
                    at::bmm_out(f_3d, down_3d, mfw_c.transpose(1, 2));
                    at::bmm_out(g_3d, down_3d, mgw_c.transpose(1, 2));
                } else {
                    auto cat_3d = use_bf16_cat
                        ? ws.norm_cat_bf16.narrow(0, 0, M * kNumGates * 2 * H).view({kNumGates, M, 2 * H}).to(torch::kFloat32)
                        : ws.norm_cat_f32.narrow(0, 0, M * kNumGates * 2 * H).view({kNumGates, M, 2 * H});
                    auto mdw_f = (mdw_dt == 0) ? mdw_c : mdw_c.to(torch::kFloat32);
                    auto mfw_f = (mfw_dt == 0) ? mfw_c : mfw_c.to(torch::kFloat32);
                    auto mgw_f = (mgw_dt == 0) ? mgw_c : mgw_c.to(torch::kFloat32);
                    at::bmm_out(down_3d, cat_3d, mdw_f.transpose(1, 2));
                    at::bmm_out(f_3d, down_3d, mfw_f.transpose(1, 2));
                    at::bmm_out(g_3d, down_3d, mgw_f.transpose(1, 2));
                }
                dim3 ngrid(static_cast<unsigned int>(kNumGates), static_cast<unsigned int>(M));
                inkling_msg_gate_apply_rmsnorm_kernel<<<ngrid, kPrePostThreads, 0, stream>>>(
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    tc_ws.f_buf.data_ptr(),
                    tc_ws.g_buf.data_ptr(),
                    tc_bf16 ? 2 : 0,
                    qnw_c.data_ptr(), qnw_dt,
                    (knw_ptr != nullptr) ? knw_ptr : qnw_c.data_ptr(),
                    (knw_ptr != nullptr) ? knw_dt : qnw_dt,
                    (vnw_ptr != nullptr) ? vnw_ptr : qnw_c.data_ptr(),
                    (vnw_ptr != nullptr) ? vnw_dt : qnw_dt,
                    out_q.data_ptr(),
                    out_k.data_ptr(),
                    out_v.data_ptr(),
                    eff_out_dt,
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else if (gate_rank <= kMsgFusedMaxRank && H <= 4096 && ws.barriers_ready) {
                launch_msg_gate_fused_small_m(
                    M, k_ctas, kNumGates, stream,
                    cat_bf16, cat_f32,
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    mdw_c.data_ptr(), mdw_dt,
                    mfw_c.data_ptr(), mfw_dt,
                    mgw_c.data_ptr(), mgw_dt,
                    qnw_c.data_ptr(), qnw_dt,
                    (knw_ptr != nullptr) ? knw_ptr : qnw_c.data_ptr(),
                    (knw_ptr != nullptr) ? knw_dt : qnw_dt,
                    (vnw_ptr != nullptr) ? vnw_ptr : qnw_c.data_ptr(),
                    (vnw_ptr != nullptr) ? vnw_dt : qnw_dt,
                    out_q.data_ptr(),
                    out_k.data_ptr(),
                    out_v.data_ptr(),
                    eff_out_dt,
                    ws.down_partial.data_ptr<float>(),
                    ws.gated.data_ptr<float>(),
                    ws.msg_sq_partial.data_ptr<float>(),
                    ws.msg_bar1.data_ptr<int32_t>(),
                    ws.msg_bar2.data_ptr<int32_t>(),
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(gate_rank),
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                dim3 dgrid(
                    static_cast<unsigned int>(gate_rank),
                    static_cast<unsigned int>(kNumGates * split_k),
                    static_cast<unsigned int>(M));
                inkling_msg_gate_down_kernel<<<dgrid, kMsgDownThreads, 0, stream>>>(
                    cat_bf16,
                    cat_f32,
                    mdw_c.data_ptr(),
                    mdw_dt,
                    ws.down_partial.data_ptr<float>(),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(gate_rank),
                    static_cast<int>(H),
                    split_k);

                const size_t up_smem = static_cast<size_t>(gate_rank) * sizeof(float);
                ink_ensure_smem(reinterpret_cast<const void*>(inkling_msg_gate_up_kernel), up_smem);
                dim3 ugrid(
                    static_cast<unsigned int>((H + kMsgUpRowsPerCta - 1) / kMsgUpRowsPerCta),
                    static_cast<unsigned int>(kNumGates),
                    static_cast<unsigned int>(M));
                inkling_msg_gate_up_kernel<<<ugrid, kMsgUpThreads, up_smem, stream>>>(
                    ws.down_partial.data_ptr<float>(),
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    mfw_c.data_ptr(),
                    mfw_dt,
                    mgw_c.data_ptr(),
                    mgw_dt,
                    ws.gated.data_ptr<float>(),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(gate_rank),
                    static_cast<int>(H),
                    split_k);

                dim3 ngrid(static_cast<unsigned int>(kNumGates), static_cast<unsigned int>(M));
                inkling_msg_gate_rmsnorm_kernel<<<ngrid, kPrePostThreads, 0, stream>>>(
                    ws.gated.data_ptr<float>(),
                    qnw_c.data_ptr(), qnw_dt,
                    (knw_ptr != nullptr) ? knw_ptr : qnw_c.data_ptr(),
                    (knw_ptr != nullptr) ? knw_dt : qnw_dt,
                    (vnw_ptr != nullptr) ? vnw_ptr : qnw_c.data_ptr(),
                    (vnw_ptr != nullptr) ? vnw_dt : qnw_dt,
                    out_q.data_ptr(),
                    out_k.data_ptr(),
                    out_v.data_ptr(),
                    eff_out_dt,
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        } else {
            const size_t smem_bytes = static_cast<size_t>(H) * sizeof(float);
            const bool use_pdl = (M <= 8) && ink_device_supports_pdl(h_c.device().index());
            ink_ensure_smem(reinterpret_cast<const void*>(inkling_pre_attn_fused_kernel), smem_bytes);
            ink_launch_pdl(
                inkling_pre_attn_fused_kernel,
                dim3(static_cast<unsigned int>(M), 1u, 1u),
                dim3(kPrePostThreads, 1u, 1u),
                smem_bytes,
                stream,
                use_pdl,
                h_c.data_ptr(), h_dt,
                blk_c.data_ptr(), blk_dt, static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
                arq_ptr, arq_dt, arq_rows,
                qnw_c.data_ptr(), qnw_dt,
                knw_ptr, knw_dt,
                vnw_ptr, vnw_dt,
                is_sliding,
                false,
                nullptr, 0, 0, 0,
                nullptr, 0,
                nullptr, 0,
                nullptr, 0,
                nullptr, 0,
                nullptr, 0,
                0,
                static_cast<float>(rms_norm_eps),
                out_q.data_ptr(),
                need_kv_out ? out_k.data_ptr() : nullptr,
                need_kv_out ? out_v.data_ptr() : nullptr,
                eff_out_dt,
                nullptr,
                static_cast<int>(M),
                static_cast<int>(H));
        }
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_inkling_bf16_gemv_qkv3(
    torch::Tensor q_in,
    torch::Tensor w_q,
    torch::Tensor k_in,
    torch::Tensor w_k,
    torch::Tensor v_in,
    torch::Tensor w_v) {
    TORCH_CHECK(q_in.is_cuda() && w_q.is_cuda() && k_in.is_cuda() &&
                w_k.is_cuda() && v_in.is_cuda() && w_v.is_cuda(),
                "bf16_gemv_qkv3 requires CUDA tensors");
    TORCH_CHECK(q_in.scalar_type() == torch::kBFloat16 && w_q.scalar_type() == torch::kBFloat16 &&
                k_in.scalar_type() == torch::kBFloat16 && w_k.scalar_type() == torch::kBFloat16 &&
                v_in.scalar_type() == torch::kBFloat16 && w_v.scalar_type() == torch::kBFloat16,
                "bf16_gemv_qkv3 requires bfloat16 tensors");
    TORCH_CHECK(w_q.dim() == 2 && w_k.dim() == 2 && w_v.dim() == 2,
                "bf16_gemv_qkv3 weights must be 2D");

    const bool squeeze_1d = (q_in.dim() == 1);
    auto q_2d = squeeze_1d ? q_in.contiguous().unsqueeze(0) : q_in.contiguous().reshape({-1, q_in.size(-1)});
    auto k_2d = (k_in.dim() == 1) ? k_in.contiguous().unsqueeze(0) : k_in.contiguous().reshape({-1, k_in.size(-1)});
    auto v_2d = (v_in.dim() == 1) ? v_in.contiguous().unsqueeze(0) : v_in.contiguous().reshape({-1, v_in.size(-1)});
    auto wq_c = w_q.contiguous();
    auto wk_c = w_k.contiguous();
    auto wv_c = w_v.contiguous();

    const int64_t M = q_2d.size(0);
    const int64_t K = q_2d.size(1);
    const int64_t N_q = wq_c.size(0);
    const int64_t N_k = wk_c.size(0);
    const int64_t N_v = wv_c.size(0);
    TORCH_CHECK(k_2d.size(0) == M && v_2d.size(0) == M &&
                k_2d.size(1) == K && v_2d.size(1) == K &&
                wq_c.size(1) == K && wk_c.size(1) == K && wv_c.size(1) == K,
                "bf16_gemv_qkv3 M/K dimension mismatch");

    auto opts = q_2d.options();
    torch::Tensor out_q = squeeze_1d ? torch::empty({N_q}, opts) : torch::empty({M, N_q}, opts);
    torch::Tensor out_k = squeeze_1d ? torch::empty({N_k}, opts) : torch::empty({M, N_k}, opts);
    torch::Tensor out_v = squeeze_1d ? torch::empty({N_v}, opts) : torch::empty({M, N_v}, opts);
    if (M == 0) {
        return std::make_tuple(out_q, out_k, out_v);
    }

    auto oq_2d = out_q.reshape({M, N_q});
    auto ok_2d = out_k.reshape({M, N_k});
    auto ov_2d = out_v.reshape({M, N_v});

    c10::cuda::CUDAGuard guard(q_in.device());
    if (M >= 9) {
        at::mm_out(oq_2d, q_2d, wq_c.t());
        at::mm_out(ok_2d, k_2d, wk_c.t());
        at::mm_out(ov_2d, v_2d, wv_c.t());
        return std::make_tuple(out_q, out_k, out_v);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int g_q = static_cast<int>((N_q + 7) / 8);
    const int g_k = static_cast<int>((N_k + 7) / 8);
    const int g_v = static_cast<int>((N_v + 7) / 8);
    const unsigned int grid_x = static_cast<unsigned int>(g_q + g_k + g_v);

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_2d.data_ptr<at::BFloat16>());
    const auto* wqp = reinterpret_cast<const __nv_bfloat16*>(wq_c.data_ptr<at::BFloat16>());
    auto* oqp = reinterpret_cast<__nv_bfloat16*>(oq_2d.data_ptr<at::BFloat16>());
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_2d.data_ptr<at::BFloat16>());
    const auto* wkp = reinterpret_cast<const __nv_bfloat16*>(wk_c.data_ptr<at::BFloat16>());
    auto* okp = reinterpret_cast<__nv_bfloat16*>(ok_2d.data_ptr<at::BFloat16>());
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v_2d.data_ptr<at::BFloat16>());
    const auto* wvp = reinterpret_cast<const __nv_bfloat16*>(wv_c.data_ptr<at::BFloat16>());
    auto* ovp = reinterpret_cast<__nv_bfloat16*>(ov_2d.data_ptr<at::BFloat16>());

    if ((K & 7) == 0 && grid_x > 0) {
        switch (M) {
            case 1:
                inkling_bf16_gemv_qkv3_vec_kernel<1><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 2:
                inkling_bf16_gemv_qkv3_vec_kernel<2><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 3:
                inkling_bf16_gemv_qkv3_vec_kernel<3><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 4:
                inkling_bf16_gemv_qkv3_vec_kernel<4><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 5:
                inkling_bf16_gemv_qkv3_vec_kernel<5><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 6:
                inkling_bf16_gemv_qkv3_vec_kernel<6><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            case 7:
                inkling_bf16_gemv_qkv3_vec_kernel<7><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
            default:
                inkling_bf16_gemv_qkv3_vec_kernel<8><<<grid_x, kGemvThreads, 0, stream>>>(
                    qp, wqp, oqp, static_cast<int>(N_q), g_q,
                    kp, wkp, okp, static_cast<int>(N_k), g_k,
                    vp, wvp, ovp, static_cast<int>(N_v), static_cast<int>(K));
                break;
        }
    } else {
        if (g_q > 0) {
            inkling_bf16_gemv_scalar_kernel<<<static_cast<unsigned int>(g_q), kGemvThreads, 0, stream>>>(
                qp, wqp, nullptr, 0, oqp, static_cast<int>(M), static_cast<int>(N_q), static_cast<int>(K));
        }
        if (g_k > 0) {
            inkling_bf16_gemv_scalar_kernel<<<static_cast<unsigned int>(g_k), kGemvThreads, 0, stream>>>(
                kp, wkp, nullptr, 0, okp, static_cast<int>(M), static_cast<int>(N_k), static_cast<int>(K));
        }
        if (g_v > 0) {
            inkling_bf16_gemv_scalar_kernel<<<static_cast<unsigned int>(g_v), kGemvThreads, 0, stream>>>(
                vp, wvp, nullptr, 0, ovp, static_cast<int>(M), static_cast<int>(N_v), static_cast<int>(K));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out_q, out_k, out_v);
}

static inline void launch_fp8_gemv_small_m(
    int64_t M,
    int64_t N,
    int64_t K,
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const float* ws_ptr,
    const void* b_ptr,
    int b_dt,
    __nv_bfloat16* o_ptr,
    cudaStream_t stream,
    bool use_pdl = false) {
    const unsigned int grid_x = static_cast<unsigned int>((N + kGemvWarps - 1) / kGemvWarps);
    if (grid_x == 0) return;
    if ((K & 15) == 0 && ink_is_aligned16(x_ptr) && ink_is_aligned16(w_ptr)) {
        const bool use_sh_x = (M > 1) && (K <= kFp8GemvMaxSmemK) && (M * K <= kFp8GemvMaxSmemElems);
        const bool use_r2 = ((N & 7) == 0);
        const unsigned int gx_v16 = use_r2
            ? static_cast<unsigned int>(N / (kGemvWarps * 2))
            : grid_x;
        const size_t smem_bytes = use_sh_x ? static_cast<size_t>(M * K) * sizeof(__nv_bfloat16) : 0u;
#define INK_LAUNCH_FP8_V16(MS)                                                                    \
    do {                                                                                          \
        if (use_r2) {                                                                             \
            if (use_sh_x) {                                                                       \
                ink_ensure_smem(                                                                  \
                    reinterpret_cast<const void*>(inkling_fp8_gemv_vec16_kernel<MS, true, 2>),    \
                    smem_bytes);                                                                  \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_vec16_kernel<MS, true, 2>,                                   \
                    dim3(gx_v16, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    smem_bytes, stream, use_pdl,                                                  \
                    x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr,                                     \
                    static_cast<int>(N), static_cast<int>(K));                                    \
            } else {                                                                              \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_vec16_kernel<MS, false, 2>,                                  \
                    dim3(gx_v16, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    0u, stream, use_pdl,                                                          \
                    x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr,                                     \
                    static_cast<int>(N), static_cast<int>(K));                                    \
            }                                                                                     \
        } else {                                                                                  \
            if (use_sh_x) {                                                                       \
                ink_ensure_smem(                                                                  \
                    reinterpret_cast<const void*>(inkling_fp8_gemv_vec16_kernel<MS, true, 1>),    \
                    smem_bytes);                                                                  \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_vec16_kernel<MS, true, 1>,                                   \
                    dim3(gx_v16, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    smem_bytes, stream, use_pdl,                                                  \
                    x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr,                                     \
                    static_cast<int>(N), static_cast<int>(K));                                    \
            } else {                                                                              \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_vec16_kernel<MS, false, 1>,                                  \
                    dim3(gx_v16, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    0u, stream, use_pdl,                                                          \
                    x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr,                                     \
                    static_cast<int>(N), static_cast<int>(K));                                    \
            }                                                                                     \
        }                                                                                         \
    } while (0)
        switch (M) {
            case 1: INK_LAUNCH_FP8_V16(1); break;
            case 2: INK_LAUNCH_FP8_V16(2); break;
            case 3: INK_LAUNCH_FP8_V16(3); break;
            case 4: INK_LAUNCH_FP8_V16(4); break;
            case 5: INK_LAUNCH_FP8_V16(5); break;
            case 6: INK_LAUNCH_FP8_V16(6); break;
            case 7: INK_LAUNCH_FP8_V16(7); break;
            default: INK_LAUNCH_FP8_V16(8); break;
        }
#undef INK_LAUNCH_FP8_V16
    } else if ((K & 7) == 0 && ink_is_aligned16(x_ptr) && ink_is_aligned8(w_ptr)) {
#define INK_LAUNCH_FP8_V8(MS)                                                                     \
    inkling_fp8_gemv_vec8_kernel<MS><<<grid_x, kGemvThreads, 0, stream>>>(                        \
        x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr, static_cast<int>(N), static_cast<int>(K))
        switch (M) {
            case 1: INK_LAUNCH_FP8_V8(1); break;
            case 2: INK_LAUNCH_FP8_V8(2); break;
            case 3: INK_LAUNCH_FP8_V8(3); break;
            case 4: INK_LAUNCH_FP8_V8(4); break;
            case 5: INK_LAUNCH_FP8_V8(5); break;
            case 6: INK_LAUNCH_FP8_V8(6); break;
            case 7: INK_LAUNCH_FP8_V8(7); break;
            default: INK_LAUNCH_FP8_V8(8); break;
        }
#undef INK_LAUNCH_FP8_V8
    } else {
        inkling_fp8_gemv_scalar_kernel<<<grid_x, kGemvThreads, 0, stream>>>(
            x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
}

torch::Tensor mate_cuda_inkling_fp8_gemv_fused(
    torch::Tensor x,
    torch::Tensor w_fp8,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(x.is_cuda() && w_fp8.is_cuda() && w_scale.is_cuda(),
                "fp8_gemv_fused requires CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "fp8_gemv_fused requires bfloat16 x");
    TORCH_CHECK(ink_is_byte_or_fp8(w_fp8), "fp8_gemv_fused requires float8_e4m3fn or uint8 w_fp8");
    TORCH_CHECK(w_fp8.dim() == 2, "w_fp8 must have shape [N, K]");

    const bool squeeze_1d = (x.dim() == 1);
    auto x_2d = squeeze_1d ? x.contiguous().unsqueeze(0) : x.contiguous().reshape({-1, x.size(-1)});
    auto w_c = w_fp8.contiguous();
    auto ws_c = (w_scale.scalar_type() == torch::kFloat32)
        ? w_scale.contiguous().reshape({-1})
        : w_scale.to(torch::kFloat32).contiguous().reshape({-1});

    const int64_t M = x_2d.size(0);
    const int64_t K = x_2d.size(1);
    const int64_t N = w_c.size(0);
    TORCH_CHECK(w_c.size(1) == K, "w_fp8 K dimension mismatch");
    TORCH_CHECK(ws_c.numel() == N, "w_scale must have N elements");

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
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_2d.data_ptr<at::BFloat16>());
    const auto* w_ptr = reinterpret_cast<const uint8_t*>(w_c.data_ptr());
    const float* ws_ptr = ws_c.data_ptr<float>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr<at::BFloat16>());

    if (M >= 9) {
        const auto dev_info = ink_get_device_info(x.device().index());
        if (dev_info.cc >= 89 && (K & 15) == 0 && (N & 15) == 0) {
            auto fp8_ws = acquire_ink_fp8_act_workspace(x.device(), stream, M * K, M);
            auto x_fp8_2d = fp8_ws.x_fp8.narrow(0, 0, M * K).view({M, K});
            auto x_sc_2d = fp8_ws.x_scale.narrow(0, 0, M).view({M, 1});
            inkling_quantize_bf16_to_fp8_rowwise_kernel<<<static_cast<unsigned int>(M), kPrePostThreads, 0, stream>>>(
                x_ptr,
                reinterpret_cast<uint8_t*>(x_fp8_2d.data_ptr()),
                fp8_ws.x_scale.data_ptr<float>(),
                static_cast<int>(M),
                static_cast<int>(K));
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            auto w_fp8_view = (w_c.scalar_type() == c10::ScalarType::Float8_e4m3fn)
                ? w_c
                : w_c.view(c10::ScalarType::Float8_e4m3fn);
            auto w_sc_2d = ws_c.view({1, N});
            at::_scaled_mm_out(
                out_2d,
                x_fp8_2d,
                w_fp8_view.t(),
                x_sc_2d,
                w_sc_2d,
                c10::nullopt,
                c10::nullopt,
                torch::kBFloat16,
                false);
            if (bias_opt.has_value() && bias_opt->defined()) {
                out_2d.add_(bias_opt->to(torch::kBFloat16));
            }
            return out;
        }

        // Fallback for N%16 != 0, K%16 != 0, or pre-Ada GPUs: chunked-8 FP8 GEMV.
        torch::Tensor b_c;
        const void* b_ptr = nullptr;
        int b_dt = 0;
        if (bias_opt.has_value() && bias_opt->defined()) {
            b_c = bias_opt->contiguous();
            b_ptr = b_c.data_ptr();
            b_dt = ink_scalar_type_to_code(b_c.scalar_type());
        }
        for (int64_t m0 = 0; m0 < M; m0 += 8) {
            const int64_t chunk = std::min<int64_t>(8, M - m0);
            launch_fp8_gemv_small_m(
                chunk, N, K,
                x_ptr + m0 * K, w_ptr, ws_ptr, b_ptr, b_dt,
                o_ptr + m0 * N, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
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

    const bool use_pdl = (M <= 8) && ink_device_supports_pdl(x.device().index());
    launch_fp8_gemv_small_m(M, N, K, x_ptr, w_ptr, ws_ptr, b_ptr, b_dt, o_ptr, stream, use_pdl);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_inkling_fp8_gemv_qkv3(
    torch::Tensor q_in,
    torch::Tensor w_q_fp8,
    torch::Tensor s_q,
    torch::Tensor k_in,
    torch::Tensor w_k_fp8,
    torch::Tensor s_k,
    torch::Tensor v_in,
    torch::Tensor w_v_fp8,
    torch::Tensor s_v) {
    TORCH_CHECK(q_in.is_cuda() && w_q_fp8.is_cuda() && s_q.is_cuda() &&
                k_in.is_cuda() && w_k_fp8.is_cuda() && s_k.is_cuda() &&
                v_in.is_cuda() && w_v_fp8.is_cuda() && s_v.is_cuda(),
                "fp8_gemv_qkv3 requires CUDA tensors");
    TORCH_CHECK(q_in.scalar_type() == torch::kBFloat16 &&
                k_in.scalar_type() == torch::kBFloat16 &&
                v_in.scalar_type() == torch::kBFloat16,
                "fp8_gemv_qkv3 requires bfloat16 inputs");
    TORCH_CHECK(ink_is_byte_or_fp8(w_q_fp8) && ink_is_byte_or_fp8(w_k_fp8) && ink_is_byte_or_fp8(w_v_fp8),
                "fp8_gemv_qkv3 requires float8_e4m3fn or uint8 weights");
    TORCH_CHECK(w_q_fp8.dim() == 2 && w_k_fp8.dim() == 2 && w_v_fp8.dim() == 2,
                "fp8_gemv_qkv3 weights must be 2D");

    const bool squeeze_1d = (q_in.dim() == 1);
    auto q_2d = squeeze_1d ? q_in.contiguous().unsqueeze(0) : q_in.contiguous().reshape({-1, q_in.size(-1)});
    auto k_2d = (k_in.dim() == 1) ? k_in.contiguous().unsqueeze(0) : k_in.contiguous().reshape({-1, k_in.size(-1)});
    auto v_2d = (v_in.dim() == 1) ? v_in.contiguous().unsqueeze(0) : v_in.contiguous().reshape({-1, v_in.size(-1)});
    auto wq_c = w_q_fp8.contiguous();
    auto wk_c = w_k_fp8.contiguous();
    auto wv_c = w_v_fp8.contiguous();
    auto sq_c = (s_q.scalar_type() == torch::kFloat32)
        ? s_q.contiguous().reshape({-1})
        : s_q.to(torch::kFloat32).contiguous().reshape({-1});
    auto sk_c = (s_k.scalar_type() == torch::kFloat32)
        ? s_k.contiguous().reshape({-1})
        : s_k.to(torch::kFloat32).contiguous().reshape({-1});
    auto sv_c = (s_v.scalar_type() == torch::kFloat32)
        ? s_v.contiguous().reshape({-1})
        : s_v.to(torch::kFloat32).contiguous().reshape({-1});

    const int64_t M = q_2d.size(0);
    const int64_t K = q_2d.size(1);
    const int64_t N_q = wq_c.size(0);
    const int64_t N_k = wk_c.size(0);
    const int64_t N_v = wv_c.size(0);
    TORCH_CHECK(k_2d.size(0) == M && v_2d.size(0) == M &&
                k_2d.size(1) == K && v_2d.size(1) == K &&
                wq_c.size(1) == K && wk_c.size(1) == K && wv_c.size(1) == K &&
                sq_c.numel() == N_q && sk_c.numel() == N_k && sv_c.numel() == N_v,
                "fp8_gemv_qkv3 dimension mismatch");

    auto opts = q_2d.options();
    torch::Tensor out_q = squeeze_1d ? torch::empty({N_q}, opts) : torch::empty({M, N_q}, opts);
    torch::Tensor out_k = squeeze_1d ? torch::empty({N_k}, opts) : torch::empty({M, N_k}, opts);
    torch::Tensor out_v = squeeze_1d ? torch::empty({N_v}, opts) : torch::empty({M, N_v}, opts);
    if (M == 0) {
        return std::make_tuple(out_q, out_k, out_v);
    }

    if (M >= 9) {
        mate_cuda_inkling_fp8_gemv_fused(q_2d, wq_c, sq_c, c10::nullopt, out_q.reshape({M, N_q}));
        mate_cuda_inkling_fp8_gemv_fused(k_2d, wk_c, sk_c, c10::nullopt, out_k.reshape({M, N_k}));
        mate_cuda_inkling_fp8_gemv_fused(v_2d, wv_c, sv_c, c10::nullopt, out_v.reshape({M, N_v}));
        return std::make_tuple(out_q, out_k, out_v);
    }

    c10::cuda::CUDAGuard guard(q_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto oq_2d = out_q.reshape({M, N_q});
    auto ok_2d = out_k.reshape({M, N_k});
    auto ov_2d = out_v.reshape({M, N_v});

    const int g_q = static_cast<int>((N_q + kGemvWarps - 1) / kGemvWarps);
    const int g_k = static_cast<int>((N_k + kGemvWarps - 1) / kGemvWarps);
    const int g_v = static_cast<int>((N_v + kGemvWarps - 1) / kGemvWarps);
    const unsigned int grid_x = static_cast<unsigned int>(g_q + g_k + g_v);

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_2d.data_ptr<at::BFloat16>());
    const auto* wqp = reinterpret_cast<const uint8_t*>(wq_c.data_ptr());
    const float* sqp = sq_c.data_ptr<float>();
    auto* oqp = reinterpret_cast<__nv_bfloat16*>(oq_2d.data_ptr<at::BFloat16>());
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_2d.data_ptr<at::BFloat16>());
    const auto* wkp = reinterpret_cast<const uint8_t*>(wk_c.data_ptr());
    const float* skp = sk_c.data_ptr<float>();
    auto* okp = reinterpret_cast<__nv_bfloat16*>(ok_2d.data_ptr<at::BFloat16>());
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v_2d.data_ptr<at::BFloat16>());
    const auto* wvp = reinterpret_cast<const uint8_t*>(wv_c.data_ptr());
    const float* svp = sv_c.data_ptr<float>();
    auto* ovp = reinterpret_cast<__nv_bfloat16*>(ov_2d.data_ptr<at::BFloat16>());

    const bool can_vec16 =
        ((K & 15) == 0) &&
        ink_is_aligned16(qp) && ink_is_aligned16(kp) && ink_is_aligned16(vp) &&
        ink_is_aligned16(wqp) && ink_is_aligned16(wkp) && ink_is_aligned16(wvp);

    const bool use_pdl = (M <= 8) && ink_device_supports_pdl(q_in.device().index());
    if (can_vec16 && grid_x > 0) {
        const bool use_sh_x = (M > 1) && (K <= kFp8GemvMaxSmemK) && (M * K <= kFp8GemvMaxSmemElems);
        const bool use_r2 = ((N_q & 7) == 0) && ((N_k & 7) == 0) && ((N_v & 7) == 0);
        const int eff_gq = use_r2 ? static_cast<int>(N_q / (kGemvWarps * 2)) : g_q;
        const int eff_gk = use_r2 ? static_cast<int>(N_k / (kGemvWarps * 2)) : g_k;
        const int eff_gv = use_r2 ? static_cast<int>(N_v / (kGemvWarps * 2)) : g_v;
        const unsigned int eff_gx = static_cast<unsigned int>(eff_gq + eff_gk + eff_gv);
        const size_t smem_bytes = use_sh_x ? static_cast<size_t>(M * K) * sizeof(__nv_bfloat16) : 0u;
#define INK_LAUNCH_FP8_QKV3(MS)                                                                   \
    do {                                                                                          \
        if (use_r2) {                                                                             \
            if (use_sh_x) {                                                                       \
                ink_ensure_smem(                                                                  \
                    reinterpret_cast<const void*>(inkling_fp8_gemv_qkv3_vec16_kernel<MS, true, 2>),\
                    smem_bytes);                                                                  \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_qkv3_vec16_kernel<MS, true, 2>,                              \
                    dim3(eff_gx, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    smem_bytes, stream, use_pdl,                                                  \
                    qp, wqp, sqp, oqp, static_cast<int>(N_q), eff_gq,                             \
                    kp, wkp, skp, okp, static_cast<int>(N_k), eff_gk,                             \
                    vp, wvp, svp, ovp, static_cast<int>(N_v), static_cast<int>(K));               \
            } else {                                                                              \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_qkv3_vec16_kernel<MS, false, 2>,                             \
                    dim3(eff_gx, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    0u, stream, use_pdl,                                                          \
                    qp, wqp, sqp, oqp, static_cast<int>(N_q), eff_gq,                             \
                    kp, wkp, skp, okp, static_cast<int>(N_k), eff_gk,                             \
                    vp, wvp, svp, ovp, static_cast<int>(N_v), static_cast<int>(K));               \
            }                                                                                     \
        } else {                                                                                  \
            if (use_sh_x) {                                                                       \
                ink_ensure_smem(                                                                  \
                    reinterpret_cast<const void*>(inkling_fp8_gemv_qkv3_vec16_kernel<MS, true, 1>),\
                    smem_bytes);                                                                  \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_qkv3_vec16_kernel<MS, true, 1>,                              \
                    dim3(eff_gx, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    smem_bytes, stream, use_pdl,                                                  \
                    qp, wqp, sqp, oqp, static_cast<int>(N_q), eff_gq,                             \
                    kp, wkp, skp, okp, static_cast<int>(N_k), eff_gk,                             \
                    vp, wvp, svp, ovp, static_cast<int>(N_v), static_cast<int>(K));               \
            } else {                                                                              \
                ink_launch_pdl(                                                                   \
                    inkling_fp8_gemv_qkv3_vec16_kernel<MS, false, 1>,                             \
                    dim3(eff_gx, 1u, 1u), dim3(kGemvThreads, 1u, 1u),                             \
                    0u, stream, use_pdl,                                                          \
                    qp, wqp, sqp, oqp, static_cast<int>(N_q), eff_gq,                             \
                    kp, wkp, skp, okp, static_cast<int>(N_k), eff_gk,                             \
                    vp, wvp, svp, ovp, static_cast<int>(N_v), static_cast<int>(K));               \
            }                                                                                     \
        }                                                                                         \
    } while (0)
        switch (M) {
            case 1: INK_LAUNCH_FP8_QKV3(1); break;
            case 2: INK_LAUNCH_FP8_QKV3(2); break;
            case 3: INK_LAUNCH_FP8_QKV3(3); break;
            case 4: INK_LAUNCH_FP8_QKV3(4); break;
            case 5: INK_LAUNCH_FP8_QKV3(5); break;
            case 6: INK_LAUNCH_FP8_QKV3(6); break;
            case 7: INK_LAUNCH_FP8_QKV3(7); break;
            default: INK_LAUNCH_FP8_QKV3(8); break;
        }
#undef INK_LAUNCH_FP8_QKV3
    } else {
        launch_fp8_gemv_small_m(M, N_q, K, qp, wqp, sqp, nullptr, 0, oqp, stream, use_pdl);
        launch_fp8_gemv_small_m(M, N_k, K, kp, wkp, skp, nullptr, 0, okp, stream, use_pdl);
        launch_fp8_gemv_small_m(M, N_v, K, vp, wvp, svp, nullptr, 0, ovp, stream, use_pdl);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out_q, out_k, out_v);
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
    c10::optional<torch::Tensor> rel_out_opt,
    bool slots_grouped,
    int64_t max_tokens_per_slot) {
    TORCH_CHECK(q_raw.is_cuda() && k_raw.is_cuda() && v_raw.is_cuda() && rel_raw.is_cuda(),
                "qkv_sconv_clip_write requires CUDA tensors");
    TORCH_CHECK(ink_is_index_tensor(slot_ids) && ink_is_index_tensor(pos_ids),
                "slot_ids and pos_ids must be int32 or int64");

    auto qsc_c = q_clip_scale.contiguous();
    auto rsc_c = rel_clip_scale.contiguous();
    auto kw_c = k_sconv_w_lag.to(torch::kFloat32).contiguous();
    auto vw_c = v_sconv_w_lag.to(torch::kFloat32).contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();

    const int64_t M = q_raw.size(0);
    const int64_t H_q = qsc_c.size(0);
    const int64_t D = qsc_c.size(1);
    const int64_t d_rel = rsc_c.size(1);
    const int64_t H_kv = k_cache.size(1);
    const int64_t cache_len = k_cache.size(2);
    const int64_t K_conv = kw_c.size(1);
    const int64_t conv_cap = k_conv_buf.size(1);

    auto q_rs = ink_prepare_row_strided(q_raw, M, H_q * D);
    auto k_rs = ink_prepare_row_strided(k_raw, M, H_kv * D);
    auto v_rs = ink_prepare_row_strided(v_raw, M, H_kv * D);
    auto r_rs = ink_prepare_row_strided(rel_raw, M, H_q * d_rel);
    auto& q_c = q_rs.tensor;
    auto& k_c = k_rs.tensor;
    auto& v_c = v_rs.tensor;
    auto& r_c = r_rs.tensor;

    TORCH_CHECK(D <= kMaxHeadDim, "head_dim exceeds kMaxHeadDim");
    TORCH_CHECK(K_conv >= 1 && K_conv <= kMaxConvKernel, "K_conv out of supported range [1..8]");
    if (kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) {
        TORCH_CHECK((D & 31) == 0, "R4KV/R4K_R2V requires head_dim divisible by 32");
        if (use_r4_fwht) {
            TORCH_CHECK(D == 64 || D == 128 || D == 256, "R4KV FWHT requires D in {64, 128, 256}");
        }
        TORCH_CHECK(k_scales_opt.has_value() && v_scales_opt.has_value(),
                    "R4KV/R4K_R2V mode requires k_scales and v_scales");
    }

    InkRowStridedTensor kdyn_rs{torch::Tensor(), H_kv * K_conv};
    InkRowStridedTensor vdyn_rs{torch::Tensor(), H_kv * K_conv};
    const void* kdyn_ptr = nullptr;
    const void* vdyn_ptr = nullptr;
    int kdyn_dt = 0, vdyn_dt = 0;
    if (k_dyn_w_opt.has_value() && k_dyn_w_opt->defined()) {
        kdyn_rs = ink_prepare_row_strided(*k_dyn_w_opt, M, H_kv * K_conv);
        kdyn_ptr = kdyn_rs.tensor.data_ptr();
        kdyn_dt = ink_scalar_type_to_code(kdyn_rs.tensor.scalar_type());
    }
    if (v_dyn_w_opt.has_value() && v_dyn_w_opt->defined()) {
        vdyn_rs = ink_prepare_row_strided(*v_dyn_w_opt, M, H_kv * K_conv);
        vdyn_ptr = vdyn_rs.tensor.data_ptr();
        vdyn_dt = ink_scalar_type_to_code(vdyn_rs.tensor.scalar_type());
    }

    const int cache_dt = (kv_mode == KV_MODE_UNCOMPRESSED)
        ? ink_scalar_type_to_code(k_cache.scalar_type()) : 0;
    if (kv_mode == KV_MODE_FP8_E4M3 || kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) {
        TORCH_CHECK(ink_is_byte_or_fp8(k_cache) && ink_is_byte_or_fp8(v_cache),
                    "FP8/R4KV/R4K_R2V cache must be 1-byte dtype");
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

    const int64_t eff_per_slot = (max_tokens_per_slot > 0) ? max_tokens_per_slot : M;
    const bool write_conv_inline = update_cache && (eff_per_slot <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);
    TORCH_CHECK(k_conv_buf.scalar_type() == v_conv_buf.scalar_type(),
                "k_conv_buf and v_conv_buf must have matching dtype");
    const int conv_dt = ink_scalar_type_to_code(k_conv_buf.scalar_type());

    if (M > 0) {
        dim3 grid(static_cast<unsigned int>(H_q + 2 * H_kv), static_cast<unsigned int>(M));
        const bool use_pdl = (M <= 8) && ink_device_supports_pdl(q_c.device().index());
        ink_launch_pdl(
            inkling_qkv_sconv_clip_write_kernel,
            grid,
            dim3(kWarpSize, 1u, 1u),
            0u,
            stream,
            use_pdl,
            q_c.data_ptr(), ink_scalar_type_to_code(q_c.scalar_type()), q_rs.row_stride,
            k_c.data_ptr(), ink_scalar_type_to_code(k_c.scalar_type()), k_rs.row_stride,
            v_c.data_ptr(), ink_scalar_type_to_code(v_c.scalar_type()), v_rs.row_stride,
            r_c.data_ptr(), ink_scalar_type_to_code(r_c.scalar_type()), r_rs.row_stride,
            qsc_c.data_ptr(), ink_scalar_type_to_code(qsc_c.scalar_type()),
            rsc_c.data_ptr(), ink_scalar_type_to_code(rsc_c.scalar_type()),
            kw_c.data_ptr<float>(), vw_c.data_ptr<float>(),
            kdyn_ptr, kdyn_dt, kdyn_rs.row_stride, vdyn_ptr, vdyn_dt, vdyn_rs.row_stride,
            k_conv_buf.data_ptr(), v_conv_buf.data_ptr(), conv_dt,
            k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,
            ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,
            s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
            q_out.data_ptr(), rel_out.data_ptr(),
            static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(D), static_cast<int>(d_rel), static_cast<int>(K_conv),
            static_cast<int>(conv_cap), cache_len, static_cast<int>(kv_mode),
            is_sliding, is_ring_cache, update_cache, write_conv_inline, slots_grouped, use_r4_fwht,
            static_cast<float>(qk_clip_threshold), static_cast<float>(rel_clip_threshold),
            static_cast<int>(log_n_floor), static_cast<float>(log_alpha),
            static_cast<float>(rms_norm_eps));

        if (update_cache && !write_conv_inline) {
            const int C_kv = static_cast<int>(H_kv * D);
            dim3 ugrid(static_cast<unsigned int>((C_kv + 255) / 256), static_cast<unsigned int>(M));
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                k_c.data_ptr(), ink_scalar_type_to_code(k_c.scalar_type()), k_rs.row_stride,
                k_conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), C_kv, static_cast<int>(conv_cap), slots_grouped);
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                v_c.data_ptr(), ink_scalar_type_to_code(v_c.scalar_type()), v_rs.row_stride,
                v_conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), C_kv, static_cast<int>(conv_cap), slots_grouped);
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
    c10::optional<torch::Tensor> out_opt,
    bool slots_grouped,
    int64_t max_tokens_per_slot) {
    TORCH_CHECK(q.is_cuda() && rel_states.is_cuda() && rel_table.is_cuda() &&
                sinks.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
                "splitk_attn_gate requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3, "q must have shape [M, H_q, D]");
    TORCH_CHECK(ink_is_index_tensor(slot_ids) && ink_is_index_tensor(pos_ids),
                "slot_ids and pos_ids must be int32 or int64");

    auto q_c = q.contiguous();
    auto rel_c = rel_states.contiguous();
    auto rtab_c = rel_table.contiguous();
    auto s_c = slot_ids.contiguous();
    auto p_c = pos_ids.contiguous();

    const int64_t M = q_c.size(0);
    const int64_t H_q = q_c.size(1);
    const int64_t D = q_c.size(2);
    const int64_t d_rel = rel_c.size(2);
    const int64_t rel_extent = rel_table_transposed ? rtab_c.size(0) : rtab_c.size(1);
    const int64_t H_kv = k_cache.size(1);
    const int64_t cache_len = k_cache.size(2);

    auto sink_rs = ink_prepare_row_strided(sinks, M, H_q);
    auto& sink_c = sink_rs.tensor;

    TORCH_CHECK(D <= kMaxHeadDim && d_rel <= kMaxRelDim, "D or d_rel exceeds supported limit");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be a multiple of H_kv");
    if ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht) {
        TORCH_CHECK(D == 64 || D == 128 || D == 256, "R4KV FWHT requires D in {64, 128, 256}");
    }

    InkRowStridedTensor gate_rs{torch::Tensor(), H_q * D};
    const void* gate_ptr = nullptr;
    int gate_dt = 0;
    if (gate_attn_opt.has_value() && gate_attn_opt->defined()) {
        gate_rs = ink_prepare_row_strided(*gate_attn_opt, M, H_q * D);
        gate_ptr = gate_rs.tensor.data_ptr();
        gate_dt = ink_scalar_type_to_code(gate_rs.tensor.scalar_type());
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

    const int64_t G = H_q / H_kv;
    const bool use_gqa_d128 = (D == 128 && G >= 1);
    const bool use_grouped_slot = use_gqa_d128 && slots_grouped && (max_tokens_per_slot > 1) && (M >= 16);

    // CUDA-Graph-safe host-only split selection (zero GPU sync).
    const int64_t cap_s = std::max<int64_t>(1, max_splits);
    int64_t S = 1;
    if (num_splits > 0) {
        S = std::min<int64_t>(num_splits, cap_s);
    } else {
        const int64_t total_heads = use_gqa_d128 ? (M * H_kv) : (M * H_q);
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
        TORCH_CHECK(
            p_out.numel() >= M * H_q * S * D &&
            p_m.numel() >= M * H_q * S &&
            p_l.numel() >= M * H_q * S,
            "partial split-K scratch buffer is smaller than required for num_splits");
    }

    const float eff_scale = (attn_scale > 0.0)
        ? static_cast<float>(attn_scale)
        : (1.0f / std::sqrt(static_cast<float>(D)));

    c10::cuda::CUDAGuard guard(q_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int rel_dt = ink_scalar_type_to_code(rel_c.scalar_type());
    const int rtab_dt = ink_scalar_type_to_code(rtab_c.scalar_type());
    const int sink_dt = ink_scalar_type_to_code(sink_c.scalar_type());
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);
    float* po_ptr = (S > 1) ? p_out.data_ptr<float>() : nullptr;
    float* pm_ptr = (S > 1) ? p_m.data_ptr<float>() : nullptr;
    float* pl_ptr = (S > 1) ? p_l.data_ptr<float>() : nullptr;

    auto choose_max_gtile = [](int64_t g) -> int {
        if ((g % 4) == 0) return 4;
        if ((g % 3) == 0) return 3;
        if ((g % 2) == 0) return 2;
        return 1;
    };

    if (use_grouped_slot) {
        const auto dev_info = ink_get_device_info(q_c.device().index());
        const int w_tile = static_cast<int>(std::min<int64_t>(8, max_tokens_per_slot));
        const int num_groups = static_cast<int>((M + w_tile - 1) / w_tile);

        int tc_g_tile = 0;
        if (dev_info.cc >= 80) {
            for (int cand = 8; cand >= 1; --cand) {
                if ((G % cand) == 0 && (w_tile * cand) <= kTcAttnMaxQRows) {
                    tc_g_tile = cand;
                    break;
                }
            }
        }
        const bool use_tc_grouped =
            (tc_g_tile >= 1) && ((w_tile * tc_g_tile) >= 8) && ((w_tile * tc_g_tile) <= kTcAttnMaxQRows);

        if (use_tc_grouped) {
            const int tc_g_tiles = static_cast<int>(G / tc_g_tile);
            const int tc_m_q = w_tile * tc_g_tile;
            const int active_warps = (tc_m_q + 15) / 16;
            dim3 ggrid(
                static_cast<unsigned int>(S),
                static_cast<unsigned int>(H_kv * tc_g_tiles),
                static_cast<unsigned int>(num_groups));
#define INK_LAUNCH_GROUPED_SLOT_TC(KW)                                                            \
    inkling_splitk_attn_gqa_d128_grouped_slot_tc_kernel<KW><<<                                    \
        ggrid, static_cast<unsigned int>((KW) * kWarpSize), 0, stream>>>(                         \
        q_c.data_ptr(), q_dt, rel_c.data_ptr(), rel_dt,                                           \
        rtab_c.data_ptr(), rtab_dt, rel_table_transposed,                                         \
        sink_c.data_ptr(), sink_dt, sink_rs.row_stride,                                           \
        gate_ptr, gate_dt, gate_rs.row_stride,                                                    \
        k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,                                         \
        ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,                                               \
        s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,                                  \
        po_ptr, pm_ptr, pl_ptr, out.data_ptr(), eff_out_dt,                                       \
        static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),                       \
        static_cast<int>(d_rel), static_cast<int>(rel_extent),                                    \
        cache_len, sliding_window, static_cast<int>(kv_mode),                                     \
        is_ring_cache, use_r4_fwht, eff_scale, static_cast<int>(S),                               \
        w_tile, tc_g_tile, tc_g_tiles, static_cast<int>(G))
            switch (active_warps) {
                case 1: INK_LAUNCH_GROUPED_SLOT_TC(1); break;
                case 2: INK_LAUNCH_GROUPED_SLOT_TC(2); break;
                case 3: INK_LAUNCH_GROUPED_SLOT_TC(3); break;
                default: INK_LAUNCH_GROUPED_SLOT_TC(4); break;
            }
#undef INK_LAUNCH_GROUPED_SLOT_TC
        } else {
            const int g_tile = choose_max_gtile(G);
            const int g_tiles = static_cast<int>(G / g_tile);
            dim3 ggrid(
                static_cast<unsigned int>(S),
                static_cast<unsigned int>(H_kv * g_tiles),
                static_cast<unsigned int>(num_groups));
            const unsigned int block_threads = static_cast<unsigned int>(w_tile * kWarpSize);
#define INK_LAUNCH_GROUPED_SLOT(GV)                                                               \
    inkling_splitk_attn_gqa_d128_grouped_slot_kernel<GV><<<ggrid, block_threads, 0, stream>>>(    \
        q_c.data_ptr(), q_dt, rel_c.data_ptr(), rel_dt,                                           \
        rtab_c.data_ptr(), rtab_dt, rel_table_transposed,                                         \
        sink_c.data_ptr(), sink_dt, sink_rs.row_stride,                                           \
        gate_ptr, gate_dt, gate_rs.row_stride,                                                    \
        k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,                                         \
        ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,                                               \
        s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,                                  \
        po_ptr, pm_ptr, pl_ptr, out.data_ptr(), eff_out_dt,                                       \
        static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),                       \
        static_cast<int>(d_rel), static_cast<int>(rel_extent),                                    \
        cache_len, sliding_window, static_cast<int>(kv_mode),                                     \
        is_ring_cache, use_r4_fwht, eff_scale, static_cast<int>(S),                               \
        w_tile, g_tiles, static_cast<int>(G))
            switch (g_tile) {
                case 1: INK_LAUNCH_GROUPED_SLOT(1); break;
                case 2: INK_LAUNCH_GROUPED_SLOT(2); break;
                case 3: INK_LAUNCH_GROUPED_SLOT(3); break;
                default: INK_LAUNCH_GROUPED_SLOT(4); break;
            }
#undef INK_LAUNCH_GROUPED_SLOT
        }
    } else if (use_gqa_d128) {
        // Keep G_TILE identical across M=1..8 for bit-exact M=1 == M=5 parity.
        int g_tile = choose_max_gtile(G);
        if (M <= 8) {
            if (S == 1) {
                g_tile = 1;
            } else if (S <= 4) {
                g_tile = ((G % 2) == 0) ? 2 : 1;
            }
        }
        const int g_tiles = static_cast<int>(G / g_tile);
        dim3 ggrid(
            static_cast<unsigned int>(S),
            static_cast<unsigned int>(H_kv * g_tiles),
            static_cast<unsigned int>(M));
        const bool use_pdl = (M <= 8) && ink_device_supports_pdl(q_c.device().index());
#define INK_LAUNCH_GQA_D128(GV)                                                                   \
    ink_launch_pdl(                                                                               \
        inkling_splitk_attn_gqa_d128_kernel<GV>,                                                  \
        ggrid, dim3(kGqaAttnThreads, 1u, 1u), 0u, stream, use_pdl,                                \
        q_c.data_ptr(), q_dt, rel_c.data_ptr(), rel_dt,                                           \
        rtab_c.data_ptr(), rtab_dt, rel_table_transposed,                                         \
        sink_c.data_ptr(), sink_dt, sink_rs.row_stride,                                           \
        gate_ptr, gate_dt, gate_rs.row_stride,                                                    \
        k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,                                         \
        ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,                                               \
        s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,                                  \
        po_ptr, pm_ptr, pl_ptr, out.data_ptr(), eff_out_dt,                                       \
        static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),                       \
        static_cast<int>(d_rel), static_cast<int>(rel_extent),                                    \
        cache_len, sliding_window, static_cast<int>(kv_mode),                                     \
        is_ring_cache, use_r4_fwht, eff_scale, static_cast<int>(S),                               \
        g_tiles, static_cast<int>(G))
        switch (g_tile) {
            case 1: INK_LAUNCH_GQA_D128(1); break;
            case 2: INK_LAUNCH_GQA_D128(2); break;
            case 3: INK_LAUNCH_GQA_D128(3); break;
            default: INK_LAUNCH_GQA_D128(4); break;
        }
#undef INK_LAUNCH_GQA_D128
    } else {
        dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(H_q), static_cast<unsigned int>(M));
        inkling_splitk_attn_gate_kernel<<<grid, kAttnThreads, 0, stream>>>(
            q_c.data_ptr(), q_dt,
            rel_c.data_ptr(), rel_dt,
            rtab_c.data_ptr(), rtab_dt,
            rel_table_transposed,
            sink_c.data_ptr(), sink_dt, sink_rs.row_stride,
            gate_ptr, gate_dt, gate_rs.row_stride,
            k_cache.data_ptr(), v_cache.data_ptr(), cache_dt,
            ksc_ptr, vsc_ptr, sc_dt, scale_per_group32,
            s_c.data_ptr(), p_c.data_ptr(),
            is_slot_i64, is_pos_i64,
            po_ptr, pm_ptr, pl_ptr,
            out.data_ptr(), eff_out_dt,
            static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(D), static_cast<int>(d_rel), static_cast<int>(rel_extent),
            cache_len, sliding_window, static_cast<int>(kv_mode),
            is_ring_cache, use_r4_fwht, eff_scale, static_cast<int>(S));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (S > 1) {
        dim3 rgrid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(M));
        const bool use_pdl_r = (M <= 8) && ink_device_supports_pdl(q_c.device().index());
        ink_launch_pdl(
            inkling_splitk_reduce_gate_kernel,
            rgrid,
            dim3(kWarpSize, 1u, 1u),
            0u,
            stream,
            use_pdl_r,
            p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            sink_c.data_ptr(), sink_dt, sink_rs.row_stride,
            gate_ptr, gate_dt, gate_rs.row_stride,
            out.data_ptr(), eff_out_dt,
            static_cast<int>(M), static_cast<int>(H_q), static_cast<int>(D),
            static_cast<int>(S),
            ((kv_mode == KV_MODE_R4KV_4BIT || kv_mode == KV_MODE_R4K_R2V) && use_r4_fwht));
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
    c10::optional<torch::Tensor> out_residual_opt,
    bool slots_grouped,
    int64_t max_tokens_per_slot) {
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

    const int64_t eff_per_slot = (max_tokens_per_slot > 0) ? max_tokens_per_slot : M;
    const bool write_conv_inline = update_cache && (eff_per_slot <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);

    const int br_dt = ink_scalar_type_to_code(br_c.scalar_type());
    const int blk_dt = ink_scalar_type_to_code(block_states.scalar_type());
    const int mq_dt = ink_scalar_type_to_code(mq_c.scalar_type());
    const int nw_dt = ink_scalar_type_to_code(nw_c.scalar_type());
    const int conv_dt = ink_scalar_type_to_code(conv_buf.scalar_type());

    if (M > 0) {
        if (has_mlp_msg) {
            constexpr int kNumGates = 1;
            const bool use_tc_gemm = (M >= 9);
            const auto dev_info = ink_get_device_info(ao_c.device().index());
            const int k_ctas = use_tc_gemm
                ? 1
                : ink_choose_fused_msg_ctas(dev_info.sm_count, kNumGates, gate_rank, H);
            const int split_k = use_tc_gemm ? 1 : ink_choose_msg_down_split_k(M, kNumGates, gate_rank, H);
            const bool use_bf16_cat = (md_dt == 2);
            auto ws = acquire_ink_workspace(
                ao_c.device(),
                stream,
                M * H,
                use_tc_gemm ? 1 : (M * split_k * gate_rank),
                use_bf16_cat,
                use_tc_gemm ? 1 : (kNumGates * M * k_ctas));
            __nv_bfloat16* cat_bf16 = use_bf16_cat
                ? reinterpret_cast<__nv_bfloat16*>(ws.norm_cat_bf16.data_ptr<at::BFloat16>())
                : nullptr;
            float* cat_f32 = use_bf16_cat ? nullptr : ws.norm_cat_f32.data_ptr<float>();

            const size_t s1_smem = static_cast<size_t>(2 * H) * sizeof(float);
            ink_ensure_smem(reinterpret_cast<const void*>(inkling_post_attn_msg_stage1_kernel), s1_smem);
            inkling_post_attn_msg_stage1_kernel<<<static_cast<unsigned int>(M), kPrePostThreads, s1_smem, stream>>>(
                ao_c.data_ptr(), ao_dt,
                br_c.data_ptr(), br_dt,
                block_states.data_ptr(), blk_dt,
                static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
                sw_c.data_ptr<float>(), conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                mq_c.data_ptr(), mq_dt,
                is_block_boundary, write_conv_inline, slots_grouped,
                mm_c.data_ptr(), mm_dt,
                md_dt,
                static_cast<float>(rms_norm_eps),
                out_res.data_ptr<float>(),
                ws.h_raw.data_ptr<float>(),
                ws.msg_raw.data_ptr<float>(),
                cat_bf16,
                cat_f32,
                static_cast<int>(M), static_cast<int>(H),
                static_cast<int>(K_conv), static_cast<int>(conv_cap));
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            if (use_tc_gemm) {
                const bool tc_bf16 = (md_dt == 2 && mf_dt == 2 && mg_dt == 2);
                auto tc_ws = acquire_ink_msg_tc_workspace(
                    ao_c.device(), stream, M * gate_rank, M * H, tc_bf16);
                auto down_2d = tc_ws.down.narrow(0, 0, M * gate_rank).view({M, gate_rank});
                auto f_2d = tc_ws.f_buf.narrow(0, 0, M * H).view({M, H});
                auto g_2d = tc_ws.g_buf.narrow(0, 0, M * H).view({M, H});
                if (tc_bf16) {
                    auto cat_2d = ws.norm_cat_bf16.narrow(0, 0, M * 2 * H).view({M, 2 * H});
                    at::mm_out(down_2d, cat_2d, md_c.t());
                    at::mm_out(f_2d, down_2d, mf_c.t());
                    at::mm_out(g_2d, down_2d, mg_c.t());
                } else {
                    auto cat_2d = use_bf16_cat
                        ? ws.norm_cat_bf16.narrow(0, 0, M * 2 * H).view({M, 2 * H}).to(torch::kFloat32)
                        : ws.norm_cat_f32.narrow(0, 0, M * 2 * H).view({M, 2 * H});
                    auto md_f = (md_dt == 0) ? md_c : md_c.to(torch::kFloat32);
                    auto mf_f = (mf_dt == 0) ? mf_c : mf_c.to(torch::kFloat32);
                    auto mg_f = (mg_dt == 0) ? mg_c : mg_c.to(torch::kFloat32);
                    at::mm_out(down_2d, cat_2d, md_f.t());
                    at::mm_out(f_2d, down_2d, mf_f.t());
                    at::mm_out(g_2d, down_2d, mg_f.t());
                }
                dim3 ngrid(static_cast<unsigned int>(kNumGates), static_cast<unsigned int>(M));
                inkling_msg_gate_apply_rmsnorm_kernel<<<ngrid, kPrePostThreads, 0, stream>>>(
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    tc_ws.f_buf.data_ptr(),
                    tc_ws.g_buf.data_ptr(),
                    tc_bf16 ? 2 : 0,
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    eff_out_dt,
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else if (gate_rank <= kMsgFusedMaxRank && H <= 4096 && ws.barriers_ready) {
                launch_msg_gate_fused_small_m(
                    M, k_ctas, kNumGates, stream,
                    cat_bf16, cat_f32,
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    md_c.data_ptr(), md_dt,
                    mf_c.data_ptr(), mf_dt,
                    mg_c.data_ptr(), mg_dt,
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    eff_out_dt,
                    ws.down_partial.data_ptr<float>(),
                    ws.gated.data_ptr<float>(),
                    ws.msg_sq_partial.data_ptr<float>(),
                    ws.msg_bar1.data_ptr<int32_t>(),
                    ws.msg_bar2.data_ptr<int32_t>(),
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(gate_rank),
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                dim3 dgrid(
                    static_cast<unsigned int>(gate_rank),
                    static_cast<unsigned int>(split_k),
                    static_cast<unsigned int>(M));
                inkling_msg_gate_down_kernel<<<dgrid, kMsgDownThreads, 0, stream>>>(
                    cat_bf16,
                    cat_f32,
                    md_c.data_ptr(),
                    md_dt,
                    ws.down_partial.data_ptr<float>(),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(gate_rank),
                    static_cast<int>(H),
                    split_k);

                const size_t up_smem = static_cast<size_t>(gate_rank) * sizeof(float);
                ink_ensure_smem(reinterpret_cast<const void*>(inkling_msg_gate_up_kernel), up_smem);
                dim3 ugrid(
                    static_cast<unsigned int>((H + kMsgUpRowsPerCta - 1) / kMsgUpRowsPerCta),
                    static_cast<unsigned int>(kNumGates),
                    static_cast<unsigned int>(M));
                inkling_msg_gate_up_kernel<<<ugrid, kMsgUpThreads, up_smem, stream>>>(
                    ws.down_partial.data_ptr<float>(),
                    ws.h_raw.data_ptr<float>(),
                    ws.msg_raw.data_ptr<float>(),
                    mf_c.data_ptr(),
                    mf_dt,
                    mg_c.data_ptr(),
                    mg_dt,
                    ws.gated.data_ptr<float>(),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(gate_rank),
                    static_cast<int>(H),
                    split_k);

                dim3 ngrid(static_cast<unsigned int>(kNumGates), static_cast<unsigned int>(M));
                inkling_msg_gate_rmsnorm_kernel<<<ngrid, kPrePostThreads, 0, stream>>>(
                    ws.gated.data_ptr<float>(),
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    nw_c.data_ptr(), nw_dt,
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    out_mlp_in.data_ptr(),
                    eff_out_dt,
                    static_cast<float>(rms_norm_eps),
                    static_cast<int>(M),
                    kNumGates,
                    static_cast<int>(H));
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        } else {
            const size_t smem_bytes = static_cast<size_t>(H) * sizeof(float);
            const bool use_pdl = (M <= 8) && ink_device_supports_pdl(ao_c.device().index());
            ink_ensure_smem(reinterpret_cast<const void*>(inkling_post_attn_mlp_pre_kernel), smem_bytes);
            ink_launch_pdl(
                inkling_post_attn_mlp_pre_kernel,
                dim3(static_cast<unsigned int>(M), 1u, 1u),
                dim3(kPrePostThreads, 1u, 1u),
                smem_bytes,
                stream,
                use_pdl,
                ao_c.data_ptr(), ao_dt,
                br_c.data_ptr(), br_dt,
                block_states.data_ptr(), blk_dt,
                static_cast<int>(blk_cap), static_cast<int>(eff_n_blocks),
                sw_c.data_ptr<float>(), conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                mq_c.data_ptr(), mq_dt,
                nw_c.data_ptr(), nw_dt,
                is_block_boundary, write_conv_inline, slots_grouped,
                false,
                nullptr, 0,
                nullptr, 0,
                nullptr, 0,
                nullptr, 0,
                0,
                static_cast<float>(rms_norm_eps),
                out_mlp_in.data_ptr(), eff_out_dt,
                out_res.data_ptr<float>(),
                static_cast<int>(M), static_cast<int>(H),
                static_cast<int>(K_conv), static_cast<int>(conv_cap));
        }

        if (update_cache && !write_conv_inline) {
            dim3 ugrid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(M));
            inkling_update_conv_ring_kernel<<<ugrid, 256, 0, stream>>>(
                ao_c.data_ptr(), ao_dt, H,
                conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), static_cast<int>(H), static_cast<int>(conv_cap), slots_grouped);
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
    c10::optional<torch::Tensor> out_opt,
    bool slots_grouped,
    int64_t max_tokens_per_slot) {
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

    const int64_t eff_per_slot = (max_tokens_per_slot > 0) ? max_tokens_per_slot : M;
    const bool write_conv_inline = update_cache && (eff_per_slot <= (conv_cap - K_conv));
    const bool is_slot_i64 = (s_c.scalar_type() == torch::kInt64);
    const bool is_pos_i64 = (p_c.scalar_type() == torch::kInt64);
    const int conv_dt = ink_scalar_type_to_code(conv_buf.scalar_type());

    if (M > 0) {
        dim3 grid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(M));
        const bool use_pdl = (M <= 8) && ink_device_supports_pdl(mo_c.device().index());
        ink_launch_pdl(
            inkling_post_mlp_res_kernel,
            grid,
            dim3(256u, 1u, 1u),
            0u,
            stream,
            use_pdl,
            mo_c.data_ptr(), mo_dt,
            res_c.data_ptr(), ink_scalar_type_to_code(res_c.scalar_type()),
            sw_c.data_ptr<float>(), conv_buf.data_ptr(), conv_dt,
            s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
            out.data_ptr(), eff_out_dt,
            static_cast<int>(M), static_cast<int>(H),
            static_cast<int>(K_conv), static_cast<int>(conv_cap),
            write_conv_inline, slots_grouped);

        if (update_cache && !write_conv_inline) {
            inkling_update_conv_ring_kernel<<<grid, 256, 0, stream>>>(
                mo_c.data_ptr(), mo_dt, H,
                conv_buf.data_ptr(), conv_dt,
                s_c.data_ptr(), p_c.data_ptr(), is_slot_i64, is_pos_i64,
                static_cast<int>(M), static_cast<int>(H), static_cast<int>(conv_cap), slots_grouped);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return out;
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_inkling_router_topk(
    torch::Tensor x,
    torch::Tensor gate_w,
    c10::optional<torch::Tensor> router_bias_opt,
    int64_t top_k,
    double route_scale,
    bool renorm) {
    TORCH_CHECK(x.is_cuda() && gate_w.is_cuda(), "inkling_router_topk requires CUDA tensors");
    TORCH_CHECK(gate_w.dim() == 2, "gate_w must have shape [E, H]");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");

    auto x_2d = (x.dim() == 1)
        ? x.contiguous().unsqueeze(0)
        : x.contiguous().reshape({-1, x.size(-1)});
    auto w_c = gate_w.contiguous();
    const int64_t M = x_2d.size(0);
    const int64_t H = x_2d.size(1);
    const int64_t E = w_c.size(0);
    TORCH_CHECK(w_c.size(1) == H, "gate_w hidden dimension mismatch");
    TORCH_CHECK(top_k >= 1 && top_k <= kRouterMaxTopK && top_k <= E,
                "top_k out of supported range [1..min(32, E)]");

    torch::Tensor rb_c;
    const void* rb_ptr = nullptr;
    int rb_dt = 0;
    if (router_bias_opt.has_value() && router_bias_opt->defined()) {
        rb_c = router_bias_opt->contiguous();
        TORCH_CHECK(rb_c.is_cuda() && rb_c.numel() == E, "router_bias must be CUDA with E elements");
        rb_ptr = rb_c.data_ptr();
        rb_dt = ink_scalar_type_to_code(rb_c.scalar_type());
    }

    const int x_dt = ink_scalar_type_to_code(x_2d.scalar_type());
    const int w_dt = ink_scalar_type_to_code(w_c.scalar_type());

    auto topk_ids = torch::empty({M, top_k}, x_2d.options().dtype(torch::kInt32));
    auto topk_weights = torch::empty({M, top_k}, x_2d.options().dtype(torch::kFloat32));
    if (M == 0) {
        return std::make_tuple(topk_ids, topk_weights);
    }

    c10::cuda::CUDAGuard guard(x_2d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    torch::Tensor logits_buf;
    int logits_dt = 0;
    if (M <= 8) {
        auto rws = acquire_ink_router_ws(x_2d.device(), stream, M * E, 0, true);
        logits_buf = rws.logits;
        logits_dt = 0;
        const unsigned int k_ctas = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>(64, (E + kRouterTopkWarps - 1) / kRouterTopkWarps)));
        if (k_ctas == 1 || rws.counter_ready) {
            int32_t* cnt_ptr = rws.counter_ready ? rws.done_counter.data_ptr<int32_t>() : nullptr;
#define INK_LAUNCH_ROUTER_FUSED(MS)                                                               \
    inkling_router_fused_small_m_kernel<MS><<<k_ctas, kRouterTopkThreads, 0, stream>>>(           \
        x_2d.data_ptr(), x_dt,                                                                    \
        w_c.data_ptr(), w_dt,                                                                     \
        rb_ptr, rb_dt,                                                                            \
        logits_buf.data_ptr<float>(),                                                             \
        cnt_ptr,                                                                                  \
        topk_ids.data_ptr<int32_t>(),                                                             \
        topk_weights.data_ptr<float>(),                                                           \
        static_cast<int>(E), static_cast<int>(H), static_cast<int>(top_k),                        \
        static_cast<float>(route_scale), renorm)
            switch (M) {
                case 1: INK_LAUNCH_ROUTER_FUSED(1); break;
                case 2: INK_LAUNCH_ROUTER_FUSED(2); break;
                case 3: INK_LAUNCH_ROUTER_FUSED(3); break;
                case 4: INK_LAUNCH_ROUTER_FUSED(4); break;
                case 5: INK_LAUNCH_ROUTER_FUSED(5); break;
                case 6: INK_LAUNCH_ROUTER_FUSED(6); break;
                case 7: INK_LAUNCH_ROUTER_FUSED(7); break;
                default: INK_LAUNCH_ROUTER_FUSED(8); break;
            }
#undef INK_LAUNCH_ROUTER_FUSED
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return std::make_tuple(topk_ids, topk_weights);
        }

        dim3 lgrid(
            static_cast<unsigned int>((E + kRouterLogitWarps - 1) / kRouterLogitWarps),
            static_cast<unsigned int>(M));
        inkling_router_logits_small_m_kernel<<<lgrid, kRouterLogitThreads, 0, stream>>>(
            x_2d.data_ptr(), x_dt,
            w_c.data_ptr(), w_dt,
            logits_buf.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(E), static_cast<int>(H));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        if (x_dt == w_dt) {
            logits_dt = w_dt;
            logits_buf = acquire_ink_router_ws(x_2d.device(), stream, M * E, logits_dt, false).logits;
            auto logits_2d = logits_buf.narrow(0, 0, M * E).view({M, E});
            at::mm_out(logits_2d, x_2d, w_c.t());
        } else if (w_dt == 0) {
            logits_dt = 0;
            logits_buf = acquire_ink_router_ws(x_2d.device(), stream, M * E, 0, false).logits;
            auto logits_2d = logits_buf.narrow(0, 0, M * E).view({M, E});
            at::mm_out(logits_2d, x_2d.to(torch::kFloat32), w_c.t());
        } else {
            logits_dt = w_dt;
            logits_buf = acquire_ink_router_ws(x_2d.device(), stream, M * E, logits_dt, false).logits;
            auto logits_2d = logits_buf.narrow(0, 0, M * E).view({M, E});
            at::mm_out(logits_2d, x_2d.to(w_c.scalar_type()), w_c.t());
        }
    }

    inkling_router_topk_select_kernel<<<static_cast<unsigned int>(M), kRouterTopkThreads, 0, stream>>>(
        logits_buf.data_ptr(), logits_dt,
        rb_ptr, rb_dt,
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        static_cast<int>(M), static_cast<int>(E), static_cast<int>(top_k),
        static_cast<float>(route_scale), renorm);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return std::make_tuple(topk_ids, topk_weights);
}

cudaError_t mate_inkling_set_l2_persistence(
    cudaStream_t stream,
    void* ptr,
    size_t n_bytes,
    float hit_ratio) {
    if (ptr == nullptr || n_bytes == 0) {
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

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);
    if (!is_capturing) {
        size_t cur_limit = 0;
        if (cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess &&
            cur_limit < window_bytes) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, window_bytes);
        }
    }

    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = window_bytes;
    attr.accessPolicyWindow.hitRatio =
        (hit_ratio < 0.0f) ? 0.0f : ((hit_ratio > 1.0f) ? 1.0f : hit_ratio);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

cudaError_t mate_inkling_reset_l2_persistence(cudaStream_t stream) {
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
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return cudaSuccess;
    }
    return cudaCtxResetPersistingL2Cache();
}

void mate_cuda_inkling_set_l2_persistence(
    torch::Tensor tensor,
    double hit_ratio) {
    TORCH_CHECK(tensor.is_cuda(), "tensor must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(tensor.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t n_bytes = static_cast<size_t>(tensor.numel()) * tensor.element_size();
    cudaError_t err = mate_inkling_set_l2_persistence(
        stream, tensor.data_ptr(), n_bytes, static_cast<float>(hit_ratio));
    C10_CUDA_CHECK(err);
}

void mate_cuda_inkling_reset_l2_persistence() {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = mate_inkling_reset_l2_persistence(stream);
    C10_CUDA_CHECK(err);
}

// ---------------------------------------------------------------------------
// Kernel 9: LoopQuant LCTC/ILPA per-loop svh scaling + symmetric clipping
// ---------------------------------------------------------------------------

__global__ void inkling_loopquant_svh_clip_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ svh_table,
    const float* __restrict__ clip_thresh_table,
    void* __restrict__ out_ptr,
    int64_t M,
    int64_t N,
    int64_t loop_pass,
    int in_dtype_code,
    int out_dtype_code,
    bool vec4_bf16) {
    ink_pdl_wait_dependents();

    const int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M) {
        ink_pdl_trigger_launch_completion();
        return;
    }

    const float clip_val =
        (clip_thresh_table != nullptr) ? clip_thresh_table[loop_pass] : 0.0f;
    const bool do_clip = (clip_val > 0.0f);
    const float* __restrict__ svh_row = svh_table + loop_pass * N;

    if (vec4_bf16) {
        const int64_t col4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t n4 = N >> 2;
        if (col4 < n4) {
            const int64_t idx4 = m * n4 + col4;
            const uint2 raw = reinterpret_cast<const uint2*>(x_ptr)[idx4];
            const float4 sv = reinterpret_cast<const float4*>(svh_row)[col4];

            __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            float2 f01 = __bfloat1622float2(b01);
            float2 f23 = __bfloat1622float2(b23);

            f01.x *= sv.x;
            f01.y *= sv.y;
            f23.x *= sv.z;
            f23.y *= sv.w;

            if (do_clip) {
                f01.x = fminf(fmaxf(f01.x, -clip_val), clip_val);
                f01.y = fminf(fmaxf(f01.y, -clip_val), clip_val);
                f23.x = fminf(fmaxf(f23.x, -clip_val), clip_val);
                f23.y = fminf(fmaxf(f23.y, -clip_val), clip_val);
            }

            __nv_bfloat162 o01 = __float22bfloat162_rn(f01);
            __nv_bfloat162 o23 = __float22bfloat162_rn(f23);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&o01);
            packed.y = *reinterpret_cast<const unsigned int*>(&o23);
            reinterpret_cast<uint2*>(out_ptr)[idx4] = packed;
        }
        ink_pdl_trigger_launch_completion();
        return;
    }

    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < N) {
        const int64_t idx = m * N + col;
        float val = ink_load_f32(x_ptr, idx, in_dtype_code) * svh_row[col];
        if (do_clip) {
            val = fminf(fmaxf(val, -clip_val), clip_val);
        }
        ink_store_f32(out_ptr, idx, val, out_dtype_code);
    }
    ink_pdl_trigger_launch_completion();
}

torch::Tensor mate_cuda_inkling_loopquant_svh_clip(
    torch::Tensor x,
    torch::Tensor svh_table,
    int64_t loop_pass,
    c10::optional<torch::Tensor> clip_thresh_table_opt,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(svh_table.is_cuda(), "svh_table must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(svh_table.dim() == 2, "svh_table must be 2D [num_loops, N]");
    TORCH_CHECK(svh_table.scalar_type() == torch::kFloat32, "svh_table must be float32");

    const int64_t num_loops = svh_table.size(0);
    const int64_t N = svh_table.size(1);
    TORCH_CHECK(loop_pass >= 0 && loop_pass < num_loops, "loop_pass out of range");
    TORCH_CHECK(x.size(-1) == N, "x last dim must match svh_table.size(1)");

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto x_c = x.contiguous();
    auto svh_c = svh_table.contiguous();
    torch::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "out must be contiguous CUDA tensor");
        TORCH_CHECK(out.sizes() == x_c.sizes(), "out shape must match x");
    } else {
        out = torch::empty_like(x_c);
    }

    const float* clip_ptr = nullptr;
    torch::Tensor clip_c;
    if (clip_thresh_table_opt.has_value() && clip_thresh_table_opt.value().defined()) {
        clip_c = clip_thresh_table_opt.value().contiguous();
        TORCH_CHECK(clip_c.is_cuda() && clip_c.scalar_type() == torch::kFloat32,
                    "clip_thresh_table must be a float32 CUDA tensor");
        TORCH_CHECK(clip_c.dim() == 1 && clip_c.size(0) >= num_loops,
                    "clip_thresh_table must have shape [num_loops]");
        clip_ptr = clip_c.data_ptr<float>();
    }

    const int64_t total_elems = x_c.numel();
    if (total_elems == 0) {
        return out;
    }
    const int64_t M = total_elems / N;
    const int in_dt = ink_scalar_type_to_code(x_c.scalar_type());
    const int out_dt = ink_scalar_type_to_code(out.scalar_type());

    const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x_c.data_ptr());
    const uintptr_t o_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(svh_c.data_ptr<float>() + loop_pass * N);
    const bool vec4_bf16 =
        (in_dt == 2) && (out_dt == 2) && ((N & 3) == 0) &&
        ((x_addr & 7) == 0) && ((o_addr & 7) == 0) && ((s_addr & 15) == 0);

    constexpr int kThreads = 256;
    const int64_t cols_work = vec4_bf16 ? (N >> 2) : N;
    const dim3 block(kThreads);
    const dim3 grid(
        static_cast<unsigned int>((cols_work + kThreads - 1) / kThreads),
        static_cast<unsigned int>(M));
    const bool use_pdl = ink_device_supports_pdl(x_c.get_device());

    ink_launch_pdl(
        inkling_loopquant_svh_clip_kernel,
        grid,
        block,
        0,
        stream,
        use_pdl,
        x_c.data_ptr(),
        svh_c.data_ptr<float>(),
        clip_ptr,
        out.data_ptr(),
        M,
        N,
        loop_pass,
        in_dt,
        out_dt,
        vec4_bf16);
    return out;
}

// ---------------------------------------------------------------------------
// Kernel 10a/10b: LoopVQ 0.25-0.50 bpe sub-vector VQ encode and decode
// ---------------------------------------------------------------------------

constexpr int kLoopVqEncThreads = 128;
constexpr int kLoopVqEncWarps = kLoopVqEncThreads / kWarpSize;
constexpr int kLoopVqMaxSubvecDim = 64;

__global__ void inkling_loopvq_encode_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ codebook,
    uint8_t* __restrict__ out_codes,
    __half* __restrict__ out_scales,
    int64_t num_vecs,
    int64_t D,
    int64_t num_codes,
    int64_t subvec_dim,
    int64_t n_subvecs,
    int64_t bytes_per_vec,
    int codebook_bits,
    int in_dtype_code) {
    ink_pdl_wait_dependents();

    __shared__ float sh_sub[kLoopVqEncWarps][kLoopVqMaxSubvecDim];

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * kLoopVqEncWarps + warp_id;
    if (vec_idx >= num_vecs) {
        ink_pdl_trigger_launch_completion();
        return;
    }

    const int64_t vec_base = vec_idx * D;
    float local_sq = 0.0f;
    for (int64_t d = lane; d < D; d += kWarpSize) {
        const float v = ink_load_f32(x_ptr, vec_base + d, in_dtype_code);
        local_sq = fmaf(v, v, local_sq);
    }
    const float norm_sq = ink_warp_sum(local_sq);
    float scale_f32 = isnan(norm_sq)
        ? 1e-6f
        : (!isfinite(norm_sq)
               ? 65504.0f
               : sqrtf(fmaxf(norm_sq, 0.0f) / static_cast<float>(n_subvecs)));
    scale_f32 = fminf(fmaxf(scale_f32, 1e-6f), 65504.0f);
    const __half scale_h = __float2half(scale_f32);
    if (lane == 0) {
        out_scales[vec_idx] = scale_h;
    }
    const float inv_scale = 1.0f / fmaxf(__half2float(scale_h), 1e-6f);

    uint8_t* __restrict__ dst_codes = out_codes + vec_idx * bytes_per_vec;
    uint8_t lo_nibble = 0;

    for (int64_t sv = 0; sv < n_subvecs; ++sv) {
        const int64_t sv_base = vec_base + sv * subvec_dim;
        for (int64_t j = lane; j < subvec_dim; j += kWarpSize) {
            sh_sub[warp_id][j] = ink_load_f32(x_ptr, sv_base + j, in_dtype_code) * inv_scale;
        }
        __syncwarp();

        float best_dist = FLT_MAX;
        int best_k = 0;
        for (int k = lane; k < static_cast<int>(num_codes); k += kWarpSize) {
            const float* __restrict__ cb_k = codebook + static_cast<int64_t>(k) * subvec_dim;
            float dist = 0.0f;
            for (int64_t j = 0; j < subvec_dim; ++j) {
                const float diff = sh_sub[warp_id][j] - cb_k[j];
                dist = fmaf(diff, diff, dist);
            }
            if (dist < best_dist || (dist == best_dist && k < best_k)) {
                best_dist = dist;
                best_k = k;
            }
        }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float other_d = __shfl_xor_sync(0xFFFFFFFFu, best_dist, delta);
            const int other_k = __shfl_xor_sync(0xFFFFFFFFu, best_k, delta);
            if (other_d < best_dist || (other_d == best_dist && other_k < best_k)) {
                best_dist = other_d;
                best_k = other_k;
            }
        }

        if (lane == 0) {
            if (codebook_bits == 8) {
                dst_codes[sv] = static_cast<uint8_t>(best_k & 0xFF);
            } else {
                if ((sv & 1) == 0) {
                    lo_nibble = static_cast<uint8_t>(best_k & 0x0F);
                } else {
                    dst_codes[sv >> 1] =
                        static_cast<uint8_t>(lo_nibble | ((best_k & 0x0F) << 4));
                }
            }
        }
        __syncwarp();
    }

    ink_pdl_trigger_launch_completion();
}

__global__ void inkling_loopvq_decode_kernel(
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ codebook,
    void* __restrict__ out_ptr,
    int64_t num_vecs,
    int64_t D,
    int64_t subvec_dim,
    int64_t bytes_per_vec,
    int codebook_bits,
    int out_dtype_code) {
    ink_pdl_wait_dependents();

    const int64_t total_elems = num_vecs * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const int64_t vec_idx = idx / D;
        const int64_t d = idx - vec_idx * D;
        const int64_t sv = d / subvec_dim;
        const int64_t d_sub = d - sv * subvec_dim;

        const uint8_t* __restrict__ src_codes = codes + vec_idx * bytes_per_vec;
        int code_idx = 0;
        if (codebook_bits == 8) {
            code_idx = static_cast<int>(src_codes[sv]);
        } else {
            const uint8_t packed = src_codes[sv >> 1];
            code_idx = static_cast<int>(((sv & 1) == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F));
        }

        const float scale = __half2float(scales[vec_idx]);
        const float val = codebook[static_cast<int64_t>(code_idx) * subvec_dim + d_sub] * scale;
        ink_store_f32(out_ptr, idx, val, out_dtype_code);
    }

    ink_pdl_trigger_launch_completion();
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_inkling_loopvq_encode(
    torch::Tensor x,
    torch::Tensor codebook,
    int64_t codebook_bits,
    c10::optional<torch::Tensor> out_codes_opt,
    c10::optional<torch::Tensor> out_scales_opt) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(codebook.is_cuda(), "codebook must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(codebook.dim() == 2, "codebook must be 2D [K, subvec_dim]");
    TORCH_CHECK(codebook.scalar_type() == torch::kFloat32, "codebook must be float32");
    TORCH_CHECK(codebook_bits == 4 || codebook_bits == 8, "codebook_bits must be 4 or 8");

    const int64_t num_codes = codebook.size(0);
    const int64_t subvec_dim = codebook.size(1);
    const int64_t D = x.size(-1);
    TORCH_CHECK(num_codes >= 1 && num_codes <= (1LL << codebook_bits),
                "codebook.size(0) exceeds 2^codebook_bits");
    TORCH_CHECK(subvec_dim >= 1 && subvec_dim <= kLoopVqMaxSubvecDim,
                "subvec_dim must be in [1, 64]");
    TORCH_CHECK(D % subvec_dim == 0, "x.size(-1) must be divisible by subvec_dim");

    const int64_t n_subvecs = D / subvec_dim;
    if (codebook_bits == 4) {
        TORCH_CHECK((n_subvecs & 1) == 0, "n_subvecs must be even for 4-bit packing");
    }
    const int64_t bytes_per_vec = (codebook_bits == 8) ? n_subvecs : (n_subvecs / 2);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto x_c = x.contiguous();
    auto cb_c = codebook.contiguous();

    std::vector<int64_t> scale_shape(x_c.sizes().begin(), x_c.sizes().end() - 1);
    std::vector<int64_t> code_shape = scale_shape;
    code_shape.push_back(bytes_per_vec);

    torch::Tensor out_codes;
    if (out_codes_opt.has_value() && out_codes_opt.value().defined()) {
        out_codes = out_codes_opt.value();
        TORCH_CHECK(out_codes.is_cuda() && out_codes.is_contiguous() &&
                    out_codes.scalar_type() == torch::kUInt8,
                    "out_codes must be a contiguous uint8 CUDA tensor");
        TORCH_CHECK(out_codes.sizes() == c10::IntArrayRef(code_shape),
                    "out_codes shape mismatch");
    } else {
        out_codes = torch::empty(
            code_shape, torch::TensorOptions().device(x_c.device()).dtype(torch::kUInt8));
    }

    torch::Tensor out_scales;
    if (out_scales_opt.has_value() && out_scales_opt.value().defined()) {
        out_scales = out_scales_opt.value();
        TORCH_CHECK(out_scales.is_cuda() && out_scales.is_contiguous() &&
                    out_scales.scalar_type() == torch::kFloat16,
                    "out_scales must be a contiguous float16 CUDA tensor");
        TORCH_CHECK(out_scales.sizes() == c10::IntArrayRef(scale_shape),
                    "out_scales shape mismatch");
    } else {
        out_scales = torch::empty(
            scale_shape, torch::TensorOptions().device(x_c.device()).dtype(torch::kFloat16));
    }

    const int64_t num_vecs = out_scales.numel();
    if (num_vecs == 0) {
        return std::make_tuple(out_codes, out_scales);
    }

    const int in_dt = ink_scalar_type_to_code(x_c.scalar_type());
    const dim3 block(kLoopVqEncThreads);
    const dim3 grid(
        static_cast<unsigned int>((num_vecs + kLoopVqEncWarps - 1) / kLoopVqEncWarps));
    const bool use_pdl = ink_device_supports_pdl(x_c.get_device());

    ink_launch_pdl(
        inkling_loopvq_encode_kernel,
        grid,
        block,
        0,
        stream,
        use_pdl,
        x_c.data_ptr(),
        cb_c.data_ptr<float>(),
        out_codes.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(out_scales.data_ptr<at::Half>()),
        num_vecs,
        D,
        num_codes,
        subvec_dim,
        n_subvecs,
        bytes_per_vec,
        static_cast<int>(codebook_bits),
        in_dt);

    return std::make_tuple(out_codes, out_scales);
}

torch::Tensor mate_cuda_inkling_loopvq_decode(
    torch::Tensor codes,
    torch::Tensor scales,
    torch::Tensor codebook,
    int64_t codebook_bits,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(codes.is_cuda(), "codes must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(codebook.is_cuda(), "codebook must be a CUDA tensor");
    TORCH_CHECK(codes.scalar_type() == torch::kUInt8, "codes must be uint8");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat16, "scales must be float16");
    TORCH_CHECK(codebook.dim() == 2 && codebook.scalar_type() == torch::kFloat32,
                "codebook must be float32 [K, subvec_dim]");
    TORCH_CHECK(codebook_bits == 4 || codebook_bits == 8, "codebook_bits must be 4 or 8");
    TORCH_CHECK(codes.dim() == scales.dim() + 1, "codes must have 1 more dim than scales");

    const int64_t bytes_per_vec = codes.size(-1);
    const int64_t subvec_dim = codebook.size(1);
    const int64_t n_subvecs = (codebook_bits == 8) ? bytes_per_vec : (bytes_per_vec * 2);
    const int64_t D = n_subvecs * subvec_dim;

    const c10::cuda::CUDAGuard device_guard(codes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto codes_c = codes.contiguous();
    auto scales_c = scales.contiguous();
    auto cb_c = codebook.contiguous();

    std::vector<int64_t> out_shape(scales_c.sizes().begin(), scales_c.sizes().end());
    out_shape.push_back(D);

    const c10::ScalarType out_st =
        (out_dtype_code < 0) ? torch::kFloat32 : ink_code_to_scalar_type(out_dtype_code);
    torch::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "out must be a contiguous CUDA tensor");
        TORCH_CHECK(out.sizes() == c10::IntArrayRef(out_shape), "out shape mismatch");
    } else {
        out = torch::empty(
            out_shape, torch::TensorOptions().device(codes_c.device()).dtype(out_st));
    }

    const int64_t num_vecs = scales_c.numel();
    const int64_t total_elems = num_vecs * D;
    if (total_elems == 0) {
        return out;
    }

    const int out_dt = ink_scalar_type_to_code(out.scalar_type());
    constexpr int kThreads = 256;
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>((total_elems + kThreads - 1) / kThreads));
    const bool use_pdl = ink_device_supports_pdl(codes_c.get_device());

    ink_launch_pdl(
        inkling_loopvq_decode_kernel,
        grid,
        block,
        0,
        stream,
        use_pdl,
        codes_c.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(scales_c.data_ptr<at::Half>()),
        cb_c.data_ptr<float>(),
        out.data_ptr(),
        num_vecs,
        D,
        subvec_dim,
        bytes_per_vec,
        static_cast<int>(codebook_bits),
        out_dt);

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
        "mate_cuda_inkling_bf16_gemv_qkv3",
        &mate_cuda_inkling_bf16_gemv_qkv3,
        "Single-launch 3-branch BF16 GEMV for Q/K/V when M=1..8 and cuBLAS TC dispatch for M>=9",
        py::arg("q_in"),
        py::arg("w_q"),
        py::arg("k_in"),
        py::arg("w_k"),
        py::arg("v_in"),
        py::arg("w_v"));

    m.def(
        "mate_cuda_inkling_fp8_gemv_fused",
        &mate_cuda_inkling_fp8_gemv_fused,
        "Per-row FP8 E4M3 GEMV for M=1..8 and FP8 Tensor Core _scaled_mm for M>=9",
        py::arg("x"),
        py::arg("w_fp8"),
        py::arg("w_scale"),
        py::arg("bias") = py::none(),
        py::arg("out") = py::none());

    m.def(
        "mate_cuda_inkling_fp8_gemv_qkv3",
        &mate_cuda_inkling_fp8_gemv_qkv3,
        "Single-launch 3-branch per-row FP8 E4M3 GEMV for Q/K/V when M=1..8 and FP8 TC dispatch for M>=9",
        py::arg("q_in"),
        py::arg("w_q_fp8"),
        py::arg("s_q"),
        py::arg("k_in"),
        py::arg("w_k_fp8"),
        py::arg("s_k"),
        py::arg("v_in"),
        py::arg("w_v_fp8"),
        py::arg("s_v"));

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
        py::arg("rel_out") = py::none(),
        py::arg("slots_grouped") = false,
        py::arg("max_tokens_per_slot") = 0);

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
        py::arg("out") = py::none(),
        py::arg("slots_grouped") = false,
        py::arg("max_tokens_per_slot") = 0);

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
        py::arg("out_residual") = py::none(),
        py::arg("slots_grouped") = false,
        py::arg("max_tokens_per_slot") = 0);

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
        py::arg("out") = py::none(),
        py::arg("slots_grouped") = false,
        py::arg("max_tokens_per_slot") = 0);

    m.def(
        "mate_cuda_inkling_router_topk",
        &mate_cuda_inkling_router_topk,
        "Fused deterministic Inkling router projection + sigmoid top-K with bit-exact M=1..8 parity",
        py::arg("x"),
        py::arg("gate_w"),
        py::arg("router_bias") = py::none(),
        py::arg("top_k") = 8,
        py::arg("route_scale") = 8.0,
        py::arg("renorm") = true);

    m.def(
        "mate_cuda_inkling_set_l2_persistence",
        &mate_cuda_inkling_set_l2_persistence,
        "Pin Inkling state tensor window in persisting L2 cache on the active CUDA stream",
        py::arg("tensor"),
        py::arg("hit_ratio") = 1.0);

    m.def(
        "mate_cuda_inkling_reset_l2_persistence",
        &mate_cuda_inkling_reset_l2_persistence,
        "Reset Inkling persisting L2 cache access policy window on the active CUDA stream");

    m.def(
        "mate_cuda_inkling_loopquant_svh_clip",
        &mate_cuda_inkling_loopquant_svh_clip,
        "LoopQuant LCTC/ILPA per-loop conditioned svh scaling and symmetric activation clipping",
        py::arg("x"),
        py::arg("svh_table"),
        py::arg("loop_pass"),
        py::arg("clip_thresh_table") = py::none(),
        py::arg("out") = py::none());

    m.def(
        "mate_cuda_inkling_loopvq_encode",
        &mate_cuda_inkling_loopvq_encode,
        "LoopVQ 0.25-0.50 bpe sub-vector VQ encoder returning packed uint8 codes and FP16 scales",
        py::arg("x"),
        py::arg("codebook"),
        py::arg("codebook_bits") = 8,
        py::arg("out_codes") = py::none(),
        py::arg("out_scales") = py::none());

    m.def(
        "mate_cuda_inkling_loopvq_decode",
        &mate_cuda_inkling_loopvq_decode,
        "LoopVQ 0.25-0.50 bpe sub-vector VQ decoder unpacking 4-bit/8-bit codes and FP16 scales",
        py::arg("codes"),
        py::arg("scales"),
        py::arg("codebook"),
        py::arg("codebook_bits") = 8,
        py::arg("out_dtype_code") = -1,
        py::arg("out") = py::none());
}

}  // namespace mate_inkling
