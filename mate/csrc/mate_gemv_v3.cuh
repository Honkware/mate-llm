#pragma once

// Speed-of-Light v3 CUDA kernels for mate (Stage 1A + 1C):
//   1. mate_cuda_trellis_gemv_v3    - Precomputed SMEM state_lut (L<=10 FP32 / L=11..12 FP16 /
//                                     L>=13 LUT64) + zero-weight-SMEM 100%-coalesced LDG.128
//                                     register-double-buffered streaming + 32-bit funnelshift +
//                                     optional fused residual add.
//   2. mate_cuda_trellis_gemv_tc_v3 - Swap-AB m16n8k16 BF16 Tensor-Core GEMV (M=1..16+) upgraded
//                                     with precomputed SMEM state_lut, 32-bit bit-window decode,
//                                     M_TILE=8/16 register blocking, optional residual add, and
//                                     clean < sm_80 fallback.
//   3. mate_cuda_nf12_gemv          - CUDA-Graph-safe lossless 12-bit BF16 GEMV (M=1..16+) with
//                                     coalesced uint2/uint32 streaming, warp-uniform escape fast
//                                     path, tail masking, and optional bias add.
//   4. mate_cuda_bhsd_to_fwht       - Single-launch fused [B, H, M, D] -> [B, M, padded_in]
//                                     transpose + zero-pad + signs_in + warp-butterfly FWHT.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define MATE_V3_HAS_SM120A_PTX 1
#else
#define MATE_V3_HAS_SM120A_PTX 0
#endif

#if defined(MATE_ARCH_SM120A) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define MATE_V3_ENABLE_SM120A_KERNELS 1
#else
#define MATE_V3_ENABLE_SM120A_KERNELS 0
#endif

namespace mate_v3 {

// ---------------------------------------------------------------------------
// Self-contained conversion, bit-window, load, FWHT, and MMA helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float v3_to_f32(float v) { return v; }
__device__ __forceinline__ float v3_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float v3_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float v3_to_f32(int8_t v) { return static_cast<float>(v); }

__device__ __forceinline__ float v3_bf16_bits_to_f32(uint16_t u16) {
    return __uint_as_float(static_cast<uint32_t>(u16) << 16);
}

__device__ __forceinline__ float v3_load_typed(
    const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

__device__ __forceinline__ float v3_to_f32_svh(
    const void* __restrict__ svh, int64_t row, int svh_dtype_code) {
    return v3_load_typed(svh, row, svh_dtype_code);
}

__device__ __forceinline__ void v3_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

static inline int v3_scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType v3_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

__device__ __forceinline__ uint32_t v3_funnelshift_r(
    uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    shift &= 31u;
    return (shift == 0u) ? lo : ((lo >> shift) | (hi << (32u - shift)));
#endif
}

__device__ __forceinline__ uint4 v3_ldg_nc_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint4 out;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 v3_ldg_nc_u2(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint2 out;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t v3_ldg_nc_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint32_t out;
    asm("ld.global.nc.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t v3_ldg_weight_na_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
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

__device__ __forceinline__ uint2 v3_ldg_weight_na_u2(const uint2* __restrict__ ptr) {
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
    uint2 out;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 v3_ldg_weight_na_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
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

__device__ __forceinline__ uint32_t v3_ldg_weight_u32(const uint32_t* __restrict__ ptr) {
    return v3_ldg_weight_na_u32(ptr);
}

template <int POS>
__device__ __forceinline__ uint32_t v3_bfe_u32(uint32_t val, uint32_t len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(val), "n"(POS), "r"(len));
    return out;
#else
    return (val >> POS) & ((1u << len) - 1u);
#endif
}

template <int POS, int LEN>
__device__ __forceinline__ uint32_t v3_bfe_u32_c(uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(val), "n"(POS), "n"(LEN));
    return out;
#else
    return (val >> POS) & ((1u << LEN) - 1u);
#endif
}

__device__ __forceinline__ uint32_t v3_bfe_u32_var(uint32_t val, uint32_t pos, uint32_t len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(val), "r"(pos), "r"(len));
    return out;
#else
    return (val >> pos) & ((1u << len) - 1u);
#endif
}

template <int POS, int L_DEPTH, int BITS>
__device__ __forceinline__ uint32_t v3_bfe(uint32_t val, uint32_t idx_bits) {
    if constexpr (L_DEPTH > 0) {
        (void)idx_bits;
        return v3_bfe_u32_c<POS, L_DEPTH + BITS>(val);
    } else {
        return v3_bfe_u32<POS>(val, idx_bits);
    }
}

__device__ __forceinline__ uint32_t v3_pack_u16_pair(uint16_t lo, uint16_t hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t out;
    asm("mad.lo.u32 %0, %1, 65536, %2;\n"
        : "=r"(out)
        : "r"(static_cast<uint32_t>(hi)), "r"(static_cast<uint32_t>(lo)));
    return out;
#else
    return __byte_perm(static_cast<uint32_t>(lo), static_cast<uint32_t>(hi), 0x5410u);
#endif
}

// Pack two 16-bit values already zero-extended in uint32_t (upper 16 bits == 0) via single IMAD.
__device__ __forceinline__ uint32_t v3_pack_u16_in_u32_pair(uint32_t lo_u16, uint32_t hi_u16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t out;
    asm("mad.lo.u32 %0, %1, 65536, %2;\n"
        : "=r"(out)
        : "r"(hi_u16), "r"(lo_u16));
    return out;
#else
    return (lo_u16 & 0xFFFFu) | ((hi_u16 & 0xFFFFu) << 16);
#endif
}

// Pack four 8-bit values (already zero-extended in [0, 255]) into a uint32_t via IMAD.
__device__ __forceinline__ uint32_t v3_pack_u8x4_imad(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t lo, hi, out;
    asm("mad.lo.u32 %0, %1, 256, %2;\n" : "=r"(lo) : "r"(b1), "r"(b0));
    asm("mad.lo.u32 %0, %1, 256, %2;\n" : "=r"(hi) : "r"(b3), "r"(b2));
    asm("mad.lo.u32 %0, %1, 65536, %2;\n" : "=r"(out) : "r"(hi), "r"(lo));
    return out;
#else
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
#endif
}

__device__ __forceinline__ float v3_ldg_nc_f32(const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    float out;
    asm("ld.global.nc.f32 %0, [%1];\n" : "=f"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

// Dependent activation loads: plain coherent LDG on sm_90+ so PDL griddepcontrol.wait
// prevents compiler hoisting across the synchronization barrier.
__device__ __forceinline__ uint4 v3_ldg_act_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return v3_ldg_nc_u4(ptr);
#endif
}

__device__ __forceinline__ uint2 v3_ldg_act_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return v3_ldg_nc_u2(ptr);
#endif
}

__device__ __forceinline__ float v3_ldg_act_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return v3_ldg_nc_f32(ptr);
#endif
}

__device__ __forceinline__ int32_t v3_ldg_act_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return static_cast<int32_t>(v3_ldg_nc_u32(reinterpret_cast<const uint32_t*>(ptr)));
#endif
}

__device__ __forceinline__ void v3_pdl_wait_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void v3_pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

static inline bool v3_pdl_env_disabled() {
    static const bool disabled = []() {
        const char* dis = std::getenv("MATE_DISABLE_PDL");
        return (dis != nullptr && dis[0] == '1');
    }();
    return disabled;
}

static inline bool v3_device_supports_pdl(int dev_major) {
    return (!v3_pdl_env_disabled()) && (dev_major >= 9);
}

template <typename KernelT, typename... Args>
static inline void v3_launch_pdl(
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

__device__ __forceinline__ float4 v3_ldg_nc_f4(const float4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    float4 out;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float v3_decode_cptc_lut64(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    const float* __restrict__ lut64) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;  // [0, 126]
    const uint32_t is_neg = static_cast<uint32_t>(idx >= 64u);
    const uint32_t lut_i = is_neg ? (126u - idx) : idx;
    const uint32_t bits_v = __float_as_uint(lut64[lut_i]) ^ (is_neg << 31);
    return __uint_as_float(bits_v);
}

__device__ __forceinline__ float v3_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void v3_fwht_64(float& v0, float& v1, int lane) {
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

__device__ __forceinline__ void v3_fwht_128(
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

// ---------------------------------------------------------------------------
// Sprint 5 U16: ITQ3_S Fused Inverse-FWHT SMEM Prologue + CODA Epilogue
// ---------------------------------------------------------------------------

// Fuse signs_in + FWHT + absmax INT8 quantization + optional x_bias directly
// into shared memory for a single SUBSPACE_DIM group using 1 warp (32 lanes).
// Reuses v3_fwht_64 / v3_fwht_128 with zero duplicate butterfly logic.
template <int SUBSPACE_DIM>
__device__ __forceinline__ void v3_itq3s_fwht_quant_prologue(
    const void* __restrict__ x_in,
    int x_dtype_code,
    const float* __restrict__ signs_in,
    int in_features,
    int group_idx,
    int8_t* __restrict__ sh_x_i8,
    float* __restrict__ sh_x_scale,
    int32_t* __restrict__ sh_x_bias,
    int lane) {
    static_assert(SUBSPACE_DIM == 64 || SUBSPACE_DIM == 128,
                  "v3_itq3s_fwht_quant_prologue requires SUBSPACE_DIM in {64, 128}");
    const int base = group_idx * SUBSPACE_DIM;
    if constexpr (SUBSPACE_DIM == 64) {
        const int c0 = base + lane * 2;
        const int c1 = c0 + 1;
        float v0 = (c0 < in_features) ? v3_load_typed(x_in, c0, x_dtype_code) : 0.0f;
        float v1 = (c1 < in_features) ? v3_load_typed(x_in, c1, x_dtype_code) : 0.0f;
        if (signs_in != nullptr) {
            v0 *= signs_in[c0];
            v1 *= signs_in[c1];
        }
        v3_fwht_64(v0, v1, lane);

        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int q0 = static_cast<int>(rintf(v0 * inv_scale));
        int q1 = static_cast<int>(rintf(v1 * inv_scale));
        q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
        q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
        sh_x_i8[lane * 2 + 0] = static_cast<int8_t>(q0);
        sh_x_i8[lane * 2 + 1] = static_cast<int8_t>(q1);
        if (lane == 0 && sh_x_scale != nullptr) {
            sh_x_scale[0] = scale;
        }
        if (sh_x_bias != nullptr) {
            int32_t s = static_cast<int32_t>(q0 + q1);
            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, delta);
            }
            if (lane == 0) {
                sh_x_bias[0] = -255 * s;
            }
        }
    } else {
        const int c0 = base + lane * 4;
        const int c1 = c0 + 1;
        const int c2 = c0 + 2;
        const int c3 = c0 + 3;
        float v0 = (c0 < in_features) ? v3_load_typed(x_in, c0, x_dtype_code) : 0.0f;
        float v1 = (c1 < in_features) ? v3_load_typed(x_in, c1, x_dtype_code) : 0.0f;
        float v2 = (c2 < in_features) ? v3_load_typed(x_in, c2, x_dtype_code) : 0.0f;
        float v3 = (c3 < in_features) ? v3_load_typed(x_in, c3, x_dtype_code) : 0.0f;
        if (signs_in != nullptr) {
            v0 *= signs_in[c0];
            v1 *= signs_in[c1];
            v2 *= signs_in[c2];
            v3 *= signs_in[c3];
        }
        v3_fwht_128(v0, v1, v2, v3, lane);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int q0 = static_cast<int>(rintf(v0 * inv_scale));
        int q1 = static_cast<int>(rintf(v1 * inv_scale));
        int q2 = static_cast<int>(rintf(v2 * inv_scale));
        int q3 = static_cast<int>(rintf(v3 * inv_scale));
        q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
        q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
        q2 = (q2 < -127) ? -127 : ((q2 > 127) ? 127 : q2);
        q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
        sh_x_i8[lane * 4 + 0] = static_cast<int8_t>(q0);
        sh_x_i8[lane * 4 + 1] = static_cast<int8_t>(q1);
        sh_x_i8[lane * 4 + 2] = static_cast<int8_t>(q2);
        sh_x_i8[lane * 4 + 3] = static_cast<int8_t>(q3);
        if (lane == 0 && sh_x_scale != nullptr) {
            sh_x_scale[0] = scale;
        }
        if (sh_x_bias != nullptr) {
            // Two 64-element half-blocks: lanes 0..15 (cols 0..63), lanes 16..31 (cols 64..127).
            int32_t s = static_cast<int32_t>(q0 + q1 + q2 + q3);
            #pragma unroll
            for (int delta = 8; delta >= 1; delta >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, delta);
            }
            if (lane == 0) {
                sh_x_bias[0] = -255 * s;
            } else if (lane == 16) {
                sh_x_bias[1] = -255 * s;
            }
        }
    }
}

__device__ __forceinline__ float v3_coda_epilogue_value(
    float acc,
    int64_t row,
    int64_t out_idx,
    const void* __restrict__ svh,
    int svh_dtype_code,
    const void* __restrict__ residual_ptr,
    int res_dtype_code) {
    if (svh != nullptr) {
        acc *= v3_to_f32_svh(svh, row, svh_dtype_code);
    }
    if (residual_ptr != nullptr) {
        acc += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
    }
    return acc;
}

__device__ __forceinline__ float v3_coda_rmsnorm_inv_rms(
    float sum_sq, int dim, float rmsnorm_eps) {
    return rsqrtf(sum_sq / static_cast<float>(dim) + rmsnorm_eps);
}

// CODA epilogue store: optional svh * acc + residual + optional RMSNorm.
__device__ __forceinline__ void v3_coda_epilogue_store(
    void* __restrict__ y_out,
    int64_t out_idx,
    int64_t row,
    float acc,
    int out_dtype_code,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    const void* __restrict__ residual_ptr = nullptr,
    int res_dtype_code = 0,
    const void* __restrict__ rmsnorm_w = nullptr,
    int rmsnorm_w_dtype_code = 0,
    float inv_rms = 1.0f,
    float rmsnorm_offset = 0.0f) {
    float val = v3_coda_epilogue_value(
        acc, row, out_idx, svh, svh_dtype_code, residual_ptr, res_dtype_code);
    if (rmsnorm_w != nullptr) {
        const float w = v3_load_typed(rmsnorm_w, row, rmsnorm_w_dtype_code) + rmsnorm_offset;
        val = (val * inv_rms) * w;
    }
    v3_store_typed(y_out, out_idx, val, out_dtype_code);
}

// ---------------------------------------------------------------------------
// Sprint 5: CurveTQ 4-Byte tile_meta & XOR-Trellis 2-Bit Register LUT Helpers
// ---------------------------------------------------------------------------

static constexpr uint32_t MATE_TILE_FLAG_CURVETQ_START = 0x1u;
static constexpr uint32_t MATE_TILE_FLAG_XOR_TRELLIS_2B = 0x2u;
static constexpr uint32_t MATE_XOR_TRELLIS_M0 = 0x0D6Bu;
static constexpr uint32_t MATE_XOR_TRELLIS_M1 = 0x0B5Du;
static constexpr uint32_t MATE_XOR_TRELLIS_M2 = 0x0E97u;
static constexpr uint32_t MATE_XOR_TRELLIS_M3 = 0x07C3u;

__device__ __forceinline__ float v3_unpack_tile_meta(
    uint32_t meta, uint32_t& start_state, uint32_t& flags) {
    const uint16_t hbits = static_cast<uint16_t>(meta & 0xFFFFu);
    start_state = (meta >> 16) & 0xFFFu;
    flags = (meta >> 28) & 0xFu;
    return __half2float(*reinterpret_cast<const __half*>(&hbits));
}

__device__ __forceinline__ uint32_t v3_xor_trellis_2b_idx(
    uint32_t q, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
    return (static_cast<uint32_t>(__popc(q & m0)) & 1u)
         | ((static_cast<uint32_t>(__popc(q & m1)) & 1u) << 1)
         | ((static_cast<uint32_t>(__popc(q & m2)) & 1u) << 2)
         | ((static_cast<uint32_t>(__popc(q & m3)) & 1u) << 3);
}

// 16-entry INT8 register LUT lookup via pal0..pal3 and __byte_perm (0 SMEM, 0 lmem).
__device__ __forceinline__ int8_t v3_xor_trellis_2b_lookup_i8(
    uint32_t idx, uint32_t pal0, uint32_t pal1, uint32_t pal2, uint32_t pal3) {
    const uint32_t word_lo = (idx & 4u) ? pal1 : pal0;
    const uint32_t word_hi = (idx & 4u) ? pal3 : pal2;
    const uint32_t word = (idx & 8u) ? word_hi : word_lo;
    const uint32_t byte_val = __byte_perm(word, 0u, idx & 3u) & 0xFFu;
    return static_cast<int8_t>(byte_val);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void v3_cp_async_16b(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
#if __CUDA_ARCH__ >= 1200
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src_gmem)
        : "memory");
#else
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src_gmem)
        : "memory");
#endif
}

__device__ __forceinline__ void v3_cp_async_4b(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(src_gmem)
        : "memory");
}

__device__ __forceinline__ void v3_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void v3_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t v3_pack_f32x2_to_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint16_t v3_f32_to_bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

// Swap-AB m16n8k16 BF16 Tensor-Core MMA: D(16x8,f32) = A(16x16,bf16) * B(16x8,bf16) + C.
__device__ __forceinline__ void v3_mma_m16n8k16_bf16(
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

// Deterministic Split-K partial reduction + optional svh scale + residual add + dtype cast.
static __global__ void v3_splitk_reduce_cast_kernel(
    const float* __restrict__ partials,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    int split_k,
    int64_t total_elems,
    int res_dtype_code,
    int out_dtype_code,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    int64_t out_features = 0) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += partials[static_cast<int64_t>(sk) * total_elems + idx];
    }
    if (svh != nullptr) {
        const int64_t row = (out_features > 0) ? (idx % out_features) : idx;
        sum *= v3_to_f32_svh(svh, row, svh_dtype_code);
    }
    if (residual_ptr != nullptr) {
        sum += v3_load_typed(residual_ptr, idx, res_dtype_code);
    }
    v3_store_typed(y_out, idx, sum, out_dtype_code);
}

// Pure-ALU 3-instruction Irwin-Hall-4 DP4A codebook (zero SMEM, zero LDS, zero I2F):
//   1. IMAD:          h = q * mult
//   2. IDP4A.U8.U8:   fbits = dot4_u8(h, 0x01010101u) + 0x4B000000u  (8388608 + s)
//   3. FADD:          w_unscaled = __uint_as_float(fbits) - 8389118.0f  (s - 510 in [-510, 510])
// The constant inv_scale = lut_f32[0] is folded into tile_scale once per tile.
__device__ __forceinline__ float v3_decode_ih4_dp4a(
    uint32_t q, uint32_t mult) {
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

__device__ __forceinline__ int32_t v3_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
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

template <bool SCALES_FP16>
__device__ __forceinline__ float v3_ldg_tile_scale(
    const void* __restrict__ ptr, int64_t idx) {
    if constexpr (SCALES_FP16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
        uint16_t h;
        asm("ld.global.nc.u16 %0, [%1];\n"
            : "=h"(h)
            : "l"(reinterpret_cast<const uint16_t*>(ptr) + idx));
        return __half2float(*reinterpret_cast<const __half*>(&h));
#else
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
#endif
    } else {
        return v3_ldg_nc_f32(reinterpret_cast<const float*>(ptr) + idx);
    }
}

#ifndef MATE_T2TC_ONLY

// ===========================================================================
// Kernel 1: mate_cuda_trellis_gemv_v3
//   - Precomputed SMEM state_lut:
//       LUT_MODE=0 (L<=10): float[1024] (4 KB SMEM), 1 LDS / weight, bit-exact FP32.
//       LUT_MODE=1 (L=11..12): dynamic __half[2048/4096] (4 KB / 8 KB SMEM).
//       LUT_MODE=2 (L=13..16): float[64] (256 B SMEM) + 2-mul decode fallback.
//   - Zero weight SMEM! 1 warp (32 lanes) owns 1 tile-row p and streams
//     G_STEP contiguous tiles via 100%-coalesced LDG.128 (ld.global.nc.v4.u32)
//     directly into double-buffered registers (v_cur, v_nxt).
//   - All 32 lanes cooperate on every tile (8 weights/lane): 1 accumulator/lane,
//     pure 32-bit __funnelshift_r bit-window extraction (no 64-bit shifts),
//     zero inner-loop branches, 100% SM occupancy (48 warps/SM on sm_89).
//   - Single-launch (no Split-K) when out_features >= 2048; Split-K only when
//     out_features < 2048 and n_groups >= 16.
//   - Optional fused residual add epilogue (fp32/fp16/bf16).
// ===========================================================================

static constexpr int GEMV_V3_WARPS_PER_BLOCK = 4;
static constexpr int GEMV_V3_BLOCK_THREADS = 128;

template <int LUT_MODE>
struct V3GemvLutStorage;

template <>
struct V3GemvLutStorage<0> {
    float f32[1024];
};

template <>
struct V3GemvLutStorage<1> {
    float pad[1];  // Actual __half table lives in dynamic shared memory.
};

template <>
struct V3GemvLutStorage<2> {
    float lut64[64];
};

template <>
struct V3GemvLutStorage<3> {
    float pad[1];  // Unused: pure-ALU IH4-DP4A decode requires 0 bytes of LUT SMEM.
};

template <int LUT_MODE>
__device__ __forceinline__ float v3_lookup_state_f32(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    const V3GemvLutStorage<LUT_MODE>& lut_smem,
    const __half* __restrict__ dyn_lut_h) {
    if constexpr (LUT_MODE == 3) {
        return v3_decode_ih4_dp4a(q, a0);  // a0 carries packed 32-bit mult for LUT_MODE == 3
    } else if constexpr (LUT_MODE == 0) {
        return lut_smem.f32[q];
    } else if constexpr (LUT_MODE == 1) {
        return __half2float(dyn_lut_h[q]);
    } else {
        return v3_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
    }
}

template <int BITS, int LUT_MODE, bool XOR_TRELLIS_2B = false>
__device__ __forceinline__ void v3_decode_8_weights_words(
    uint32_t word0,
    uint32_t word1,
    uint32_t word2,
    uint32_t b_off,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    const V3GemvLutStorage<LUT_MODE>& lut_smem,
    const __half* __restrict__ dyn_lut_h,
    float w_out[8],
    uint32_t xor_m0 = MATE_XOR_TRELLIS_M0,
    uint32_t xor_m1 = MATE_XOR_TRELLIS_M1,
    uint32_t xor_m2 = MATE_XOR_TRELLIS_M2,
    uint32_t xor_m3 = MATE_XOR_TRELLIS_M3) {
    constexpr bool FAST_B4 = (BITS == 4) && (LUT_MODE == 0 || LUT_MODE == 3);
    constexpr bool NEED_WORD2 = (BITS >= 5) || (BITS == 4 && !FAST_B4) || (BITS == 3 && (LUT_MODE == 1 || LUT_MODE == 2));
    const uint32_t win_lo = v3_funnelshift_r(word0, word1, b_off);

    uint32_t q[8];
    if constexpr (FAST_B4) {
        // BITS == 4, L <= 10: word0 = prev lane, word1 = cur lane, b_off = 32 - (L - 4).
        // q[0..5] fit in win_lo; q[6] and q[7] live in the top bits of word1 (0 extra funnelshifts).
        q[0] = win_lo & u_mask;
        q[1] = (win_lo >> 4) & u_mask;
        q[2] = (win_lo >> 8) & u_mask;
        q[3] = (win_lo >> 12) & u_mask;
        q[4] = (win_lo >> 16) & u_mask;
        q[5] = (win_lo >> 20) & u_mask;
        q[6] = (word1 >> (b_off - 8u)) & u_mask;
        q[7] = (word1 >> (b_off - 4u));
    } else if constexpr (!NEED_WORD2) {
        // 7*BITS + trellis_depth <= 32: all 8 states fit inside a single 32-bit window.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = (win_lo >> (i * BITS)) & u_mask;
        }
    } else {
        const uint32_t win_hi = v3_funnelshift_r(word1, word2, b_off);

        if constexpr (BITS <= 5) {
            // 3*BITS + 16 <= 31: q[0..3] fit in win_lo, q[4..7] fit in shifted win2.
            q[0] = win_lo & u_mask;
            q[1] = (win_lo >> BITS) & u_mask;
            q[2] = (win_lo >> (2 * BITS)) & u_mask;
            q[3] = (win_lo >> (3 * BITS)) & u_mask;

            const uint32_t win2 = v3_funnelshift_r(win_lo, win_hi, 4u * BITS);
            q[4] = win2 & u_mask;
            q[5] = (win2 >> BITS) & u_mask;
            q[6] = (win2 >> (2 * BITS)) & u_mask;
            q[7] = (win2 >> (3 * BITS)) & u_mask;
        } else {
            // BITS == 6: max span 58 bits; split 3 + 3 + 2 across win_lo, win1, win_hi.
            q[0] = win_lo & u_mask;
            q[1] = (win_lo >> 6) & u_mask;
            q[2] = (win_lo >> 12) & u_mask;

            const uint32_t win1 = v3_funnelshift_r(win_lo, win_hi, 18u);
            q[3] = win1 & u_mask;
            q[4] = (win1 >> 6) & u_mask;
            q[5] = (win1 >> 12) & u_mask;

            q[6] = (win_hi >> 4) & u_mask;
            q[7] = (win_hi >> 10) & u_mask;
        }
    }

    if constexpr (XOR_TRELLIS_2B && LUT_MODE == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx = v3_xor_trellis_2b_idx(q[i], xor_m0, xor_m1, xor_m2, xor_m3);
            w_out[i] = lut_smem.f32[idx];
        }
    } else {
        (void)xor_m0; (void)xor_m1; (void)xor_m2; (void)xor_m3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w_out[i] = v3_lookup_state_f32<LUT_MODE>(q[i], a0, a1, lut_smem, dyn_lut_h);
        }
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE, int K_WARPS,
          bool CURVETQ_META = false, bool XOR_TRELLIS_2B = false>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    const uint32_t* __restrict__ tile_meta = nullptr,
    uint32_t xor_m0 = MATE_XOR_TRELLIS_M0,
    uint32_t xor_m1 = MATE_XOR_TRELLIS_M1,
    uint32_t xor_m2 = MATE_XOR_TRELLIS_M2,
    uint32_t xor_m3 = MATE_XOR_TRELLIS_M3) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;          // 2 for B=128, 4 for B=64
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;        // 16 for B=128, 8 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;
    constexpr bool FAST_B4 = (BITS == 4) && (LUT_MODE == 0 || LUT_MODE == 3);
    constexpr bool NEED_WORD2 = (BITS >= 5) || (BITS == 4 && !FAST_B4) || (BITS == 3 && (LUT_MODE == 1 || LUT_MODE == 2));

    __shared__ V3GemvLutStorage<LUT_MODE> lut_smem;
    __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][4];
    extern __shared__ __half dyn_lut_h[];

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);

    if constexpr (XOR_TRELLIS_2B && LUT_MODE == 0) {
        if (tid < 16) {
            lut_smem.f32[tid] = lut_f32[tid];
        }
        __syncthreads();
    } else if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += GEMV_V3_BLOCK_THREADS) {
            lut_smem.f32[q] = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
        }
        __syncthreads();
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += GEMV_V3_BLOCK_THREADS) {
            const float val = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            dyn_lut_h[q] = __float2half(val);
        }
        __syncthreads();
    } else if constexpr (LUT_MODE == 2) {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
        __syncthreads();
    }

    const uint32_t dec_a0 = (LUT_MODE == 3) ? ih4_mult : a0;
    const float scale_mul = (LUT_MODE == 3) ? lut0_val : 1.0f;

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int block_stride = static_cast<int>(gridDim.x);

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t m_mask = (1u << m_bits) - 1u;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const uint32_t eff_m0 = xor_m0 & u_mask;
    const uint32_t eff_m1 = xor_m1 & u_mask;
    const uint32_t eff_m2 = xor_m2 & u_mask;
    const uint32_t eff_m3 = xor_m3 & u_mask;
    const float4* __restrict__ x_rot_f4 = reinterpret_cast<const float4*>(x_rot);

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const int w2_idx = (w1_idx + 1 < WORDS_PER_TILE) ? (w1_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);

    const int x_f4_off = (lane & (LANES_PER_ROW - 1)) * 2;
    const int rr_lane = lane / LANES_PER_ROW;

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.y);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) g_end = n_groups;
    }
    if constexpr (K_WARPS == 4) {
        const int g_span = g_end - g_start;
        const int n_pairs = g_span >> 1;
        const int p_per_w = (n_pairs + 3) >> 2;
        const int gw0 = g_start + (w * p_per_w) * 2;
        const int gw1 = (w == 3) ? g_end : (gw0 + p_per_w * 2);
        if (gw0 >= g_end) {
            g_start = g_end;
        } else {
            g_start = gw0;
            if (gw1 < g_end) g_end = gw1;
        }
    }

    const int64_t out_stride_m = static_cast<int64_t>(out_features);
    const int64_t part_sk_off =
        (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    // Precompute 3-bit dual-tile shuffle indices (loop-invariant).
    const int b3_p0 = 24 + w0_idx;
    const int b3_p1 = 24 + w1_idx;
    const int b3_p2 = 24 + w2_idx;

    const int p0_init = (K_WARPS == 4)
        ? static_cast<int>(blockIdx.x)
        : (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w);
    const int p0_step = (K_WARPS == 4)
        ? block_stride
        : (block_stride * GEMV_V3_WARPS_PER_BLOCK);
    #pragma unroll 1
    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        const int64_t p0_tile_base = static_cast<int64_t>(p0) * n_groups;
        const uint32_t* __restrict__ ptr =
            packed_u32 + (p0_tile_base + g_start) * WORDS_PER_TILE;
        const float* __restrict__ sc_ptr = tile_scales + p0_tile_base + g_start;
        const uint32_t* __restrict__ meta_ptr =
            CURVETQ_META ? (tile_meta + p0_tile_base + g_start) : nullptr;
        const float4* __restrict__ xm =
            x_rot_f4 + static_cast<int64_t>(g_start) * SUBSPACE_F4 + x_f4_off;

        float acc0 = 0.0f;
        int g = g_start;
        const int prev_lane = (lane - 1) & 31;

        // 2-stage software-pipelined 2x group loop for BITS in {2,3,4}:
        // issue next pair's LDGs before decoding/computing current pair!
        if constexpr (BITS == 2 || BITS == 3 || BITS == 4) {
            if (g + 1 < g_end) {
                uint32_t cur_lo = v3_ldg_nc_u32(ptr + lane);
                uint32_t cur_hi = 0u;
                if constexpr (BITS == 3) {
                    cur_hi = (lane < 16) ? v3_ldg_nc_u32(ptr + 32 + lane) : 0u;
                } else if constexpr (BITS == 4) {
                    cur_hi = v3_ldg_nc_u32(ptr + 32 + lane);
                }
                uint32_t cur_st0 = 0u, cur_fl0 = 0u;
                uint32_t cur_st1 = 0u, cur_fl1 = 0u;
                float cur_s0 = 0.0f, cur_s1 = 0.0f;
                if constexpr (CURVETQ_META) {
                    cur_s0 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr), cur_st0, cur_fl0) * scale_mul;
                    cur_s1 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr + 1), cur_st1, cur_fl1) * scale_mul;
                } else {
                    cur_s0 = v3_ldg_nc_f32(sc_ptr) * scale_mul;
                    cur_s1 = v3_ldg_nc_f32(sc_ptr + 1) * scale_mul;
                }

                for (; g + 1 < g_end; g += 2) {
                    const bool has_next = (g + 3 < g_end);
                    uint32_t nxt_lo = 0u, nxt_hi = 0u;
                    uint32_t nxt_st0 = 0u, nxt_fl0 = 0u;
                    uint32_t nxt_st1 = 0u, nxt_fl1 = 0u;
                    float nxt_s0 = 0.0f, nxt_s1 = 0.0f;
                    if (has_next) {
                        const uint32_t* ptr_n = ptr + 2 * WORDS_PER_TILE;
                        nxt_lo = v3_ldg_nc_u32(ptr_n + lane);
                        if constexpr (BITS == 3) {
                            nxt_hi = (lane < 16) ? v3_ldg_nc_u32(ptr_n + 32 + lane) : 0u;
                        } else if constexpr (BITS == 4) {
                            nxt_hi = v3_ldg_nc_u32(ptr_n + 32 + lane);
                        }
                        if constexpr (CURVETQ_META) {
                            nxt_s0 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr + 2), nxt_st0, nxt_fl0) * scale_mul;
                            nxt_s1 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr + 3), nxt_st1, nxt_fl1) * scale_mul;
                        } else {
                            nxt_s0 = v3_ldg_nc_f32(sc_ptr + 2) * scale_mul;
                            nxt_s1 = v3_ldg_nc_f32(sc_ptr + 3) * scale_mul;
                        }
                    }

                    uint32_t a_w0, a_w1, a_w2 = 0u;
                    uint32_t b_w0, b_w1, b_w2 = 0u;
                    if constexpr (BITS == 2) {
                        a_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, w0_idx);
                        a_w1 = __shfl_sync(0xFFFFFFFFu, cur_lo, w1_idx);
                        b_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, 16 + w0_idx);
                        b_w1 = __shfl_sync(0xFFFFFFFFu, cur_lo, 16 + w1_idx);
                    } else if constexpr (BITS == 3) {
                        a_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, w0_idx);
                        a_w1 = __shfl_sync(0xFFFFFFFFu, cur_lo, w1_idx);
                        if constexpr (NEED_WORD2) {
                            a_w2 = __shfl_sync(0xFFFFFFFFu, cur_lo, w2_idx);
                        }
                        const uint32_t b0_l = __shfl_sync(0xFFFFFFFFu, cur_lo, b3_p0 & 31);
                        const uint32_t b0_h = __shfl_sync(0xFFFFFFFFu, cur_hi, (b3_p0 - 32) & 15);
                        b_w0 = (b3_p0 < 32) ? b0_l : b0_h;
                        const uint32_t b1_l = __shfl_sync(0xFFFFFFFFu, cur_lo, b3_p1 & 31);
                        const uint32_t b1_h = __shfl_sync(0xFFFFFFFFu, cur_hi, (b3_p1 - 32) & 15);
                        b_w1 = (b3_p1 < 32) ? b1_l : b1_h;
                        if constexpr (NEED_WORD2) {
                            const uint32_t b2_l = __shfl_sync(0xFFFFFFFFu, cur_lo, b3_p2 & 31);
                            const uint32_t b2_h = __shfl_sync(0xFFFFFFFFu, cur_hi, (b3_p2 - 32) & 15);
                            b_w2 = (b3_p2 < 32) ? b2_l : b2_h;
                        }
                    } else if constexpr (FAST_B4) {
                        a_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, prev_lane);
                        a_w1 = cur_lo;
                        b_w0 = __shfl_sync(0xFFFFFFFFu, cur_hi, prev_lane);
                        b_w1 = cur_hi;
                    } else {
                        a_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, w0_idx);
                        a_w1 = __shfl_sync(0xFFFFFFFFu, cur_lo, w1_idx);
                        a_w2 = __shfl_sync(0xFFFFFFFFu, cur_lo, w2_idx);
                        b_w0 = __shfl_sync(0xFFFFFFFFu, cur_hi, w0_idx);
                        b_w1 = __shfl_sync(0xFFFFFFFFu, cur_hi, w1_idx);
                        b_w2 = __shfl_sync(0xFFFFFFFFu, cur_hi, w2_idx);
                    }

                    if constexpr (CURVETQ_META) {
                        if (lane == 0) {
                            if ((cur_fl0 & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                                a_w0 = (cur_st0 & m_mask) << (32 - m_bits);
                            }
                            if ((cur_fl1 & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                                b_w0 = (cur_st1 & m_mask) << (32 - m_bits);
                            }
                        }
                    }

                    const float4 xa0 = v3_ldg_nc_f4(&xm[0]);
                    const float4 xa1 = v3_ldg_nc_f4(&xm[1]);
                    const float4 xb0 = v3_ldg_nc_f4(&xm[SUBSPACE_F4 + 0]);
                    const float4 xb1 = v3_ldg_nc_f4(&xm[SUBSPACE_F4 + 1]);

                    float wv[8];
                    v3_decode_8_weights_words<BITS, LUT_MODE, XOR_TRELLIS_2B>(
                        a_w0, a_w1, a_w2, b_off, u_mask, dec_a0, a1, lut_smem, dyn_lut_h, wv,
                        eff_m0, eff_m1, eff_m2, eff_m3);
                    float d0a = xa0.x * wv[0];
                    float d0b = xa0.y * wv[1];
                    d0a = fmaf(xa0.z, wv[2], d0a);
                    d0b = fmaf(xa0.w, wv[3], d0b);
                    d0a = fmaf(xa1.x, wv[4], d0a);
                    d0b = fmaf(xa1.y, wv[5], d0b);
                    d0a = fmaf(xa1.z, wv[6], d0a);
                    d0b = fmaf(xa1.w, wv[7], d0b);
                    acc0 = fmaf(d0a + d0b, cur_s0, acc0);

                    v3_decode_8_weights_words<BITS, LUT_MODE, XOR_TRELLIS_2B>(
                        b_w0, b_w1, b_w2, b_off, u_mask, dec_a0, a1, lut_smem, dyn_lut_h, wv,
                        eff_m0, eff_m1, eff_m2, eff_m3);
                    float d1a = xb0.x * wv[0];
                    float d1b = xb0.y * wv[1];
                    d1a = fmaf(xb0.z, wv[2], d1a);
                    d1b = fmaf(xb0.w, wv[3], d1b);
                    d1a = fmaf(xb1.x, wv[4], d1a);
                    d1b = fmaf(xb1.y, wv[5], d1b);
                    d1a = fmaf(xb1.z, wv[6], d1a);
                    d1b = fmaf(xb1.w, wv[7], d1b);
                    acc0 = fmaf(d1a + d1b, cur_s1, acc0);

                    cur_lo = nxt_lo;
                    cur_hi = nxt_hi;
                    cur_s0 = nxt_s0;
                    cur_s1 = nxt_s1;
                    if constexpr (CURVETQ_META) {
                        cur_st0 = nxt_st0;
                        cur_fl0 = nxt_fl0;
                        cur_st1 = nxt_st1;
                        cur_fl1 = nxt_fl1;
                        meta_ptr += 2;
                    }
                    ptr += 2 * WORDS_PER_TILE;
                    sc_ptr += 2;
                    xm += 2 * SUBSPACE_F4;
                }
            }
        } else {
            for (; g + 1 < g_end; g += 2) {
                uint32_t a_w0, a_w1, a_w2 = 0u;
                uint32_t b_w0, b_w1, b_w2 = 0u;
                if constexpr (BITS == 1) {
                    const uint32_t wab = (lane < 16) ? v3_ldg_nc_u32(ptr + lane) : 0u;
                    a_w0 = __shfl_sync(0xFFFFFFFFu, wab, w0_idx);
                    a_w1 = __shfl_sync(0xFFFFFFFFu, wab, w1_idx);
                    b_w0 = __shfl_sync(0xFFFFFFFFu, wab, 8 + w0_idx);
                    b_w1 = __shfl_sync(0xFFFFFFFFu, wab, 8 + w1_idx);
                } else {
                    const uint32_t* ptr_n = ptr + WORDS_PER_TILE;
                    a_w0 = v3_ldg_nc_u32(ptr + w0_idx);
                    a_w1 = v3_ldg_nc_u32(ptr + w1_idx);
                    if constexpr (NEED_WORD2) a_w2 = v3_ldg_nc_u32(ptr + w2_idx);
                    b_w0 = v3_ldg_nc_u32(ptr_n + w0_idx);
                    b_w1 = v3_ldg_nc_u32(ptr_n + w1_idx);
                    if constexpr (NEED_WORD2) b_w2 = v3_ldg_nc_u32(ptr_n + w2_idx);
                }
                float scale0 = 0.0f, scale1 = 0.0f;
                if constexpr (CURVETQ_META) {
                    uint32_t st0 = 0u, fl0 = 0u, st1 = 0u, fl1 = 0u;
                    scale0 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr), st0, fl0) * scale_mul;
                    scale1 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr + 1), st1, fl1) * scale_mul;
                    if (lane == 0) {
                        if ((fl0 & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                            a_w0 = (st0 & m_mask) << (32 - m_bits);
                        }
                        if ((fl1 & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                            b_w0 = (st1 & m_mask) << (32 - m_bits);
                        }
                    }
                    meta_ptr += 2;
                } else {
                    scale0 = v3_ldg_nc_f32(sc_ptr) * scale_mul;
                    scale1 = v3_ldg_nc_f32(sc_ptr + 1) * scale_mul;
                }
                const float4 xa0 = v3_ldg_nc_f4(&xm[0]);
                const float4 xa1 = v3_ldg_nc_f4(&xm[1]);
                const float4 xb0 = v3_ldg_nc_f4(&xm[SUBSPACE_F4 + 0]);
                const float4 xb1 = v3_ldg_nc_f4(&xm[SUBSPACE_F4 + 1]);
                float wv[8];
                v3_decode_8_weights_words<BITS, LUT_MODE, XOR_TRELLIS_2B>(
                    a_w0, a_w1, a_w2, b_off, u_mask, dec_a0, a1, lut_smem, dyn_lut_h, wv,
                    eff_m0, eff_m1, eff_m2, eff_m3);
                float d0a = xa0.x * wv[0], d0b = xa0.y * wv[1];
                d0a = fmaf(xa0.z, wv[2], d0a); d0b = fmaf(xa0.w, wv[3], d0b);
                d0a = fmaf(xa1.x, wv[4], d0a); d0b = fmaf(xa1.y, wv[5], d0b);
                d0a = fmaf(xa1.z, wv[6], d0a); d0b = fmaf(xa1.w, wv[7], d0b);
                acc0 = fmaf(d0a + d0b, scale0, acc0);

                v3_decode_8_weights_words<BITS, LUT_MODE, XOR_TRELLIS_2B>(
                    b_w0, b_w1, b_w2, b_off, u_mask, dec_a0, a1, lut_smem, dyn_lut_h, wv,
                    eff_m0, eff_m1, eff_m2, eff_m3);
                float d1a = xb0.x * wv[0], d1b = xb0.y * wv[1];
                d1a = fmaf(xb0.z, wv[2], d1a); d1b = fmaf(xb0.w, wv[3], d1b);
                d1a = fmaf(xb1.x, wv[4], d1a); d1b = fmaf(xb1.y, wv[5], d1b);
                d1a = fmaf(xb1.z, wv[6], d1a); d1b = fmaf(xb1.w, wv[7], d1b);
                acc0 = fmaf(d1a + d1b, scale1, acc0);
                ptr += 2 * WORDS_PER_TILE;
                sc_ptr += 2;
                xm += 2 * SUBSPACE_F4;
            }
        }
        if (g < g_end) {
            uint32_t a_w0, a_w1, a_w2 = 0u;
            if constexpr (FAST_B4) {
                const uint32_t wa = v3_ldg_nc_u32(ptr + lane);
                a_w0 = __shfl_sync(0xFFFFFFFFu, wa, prev_lane);
                a_w1 = wa;
            } else if constexpr (BITS <= 4) {
                const uint32_t wa = (lane < WORDS_PER_TILE) ? v3_ldg_nc_u32(ptr + lane) : 0u;
                a_w0 = __shfl_sync(0xFFFFFFFFu, wa, w0_idx);
                a_w1 = __shfl_sync(0xFFFFFFFFu, wa, w1_idx);
                if constexpr (NEED_WORD2) {
                    a_w2 = __shfl_sync(0xFFFFFFFFu, wa, w2_idx);
                }
            } else {
                a_w0 = v3_ldg_nc_u32(ptr + w0_idx);
                a_w1 = v3_ldg_nc_u32(ptr + w1_idx);
                if constexpr (NEED_WORD2) {
                    a_w2 = v3_ldg_nc_u32(ptr + w2_idx);
                }
            }
            float scale0 = 0.0f;
            if constexpr (CURVETQ_META) {
                uint32_t st0 = 0u, fl0 = 0u;
                scale0 = v3_unpack_tile_meta(v3_ldg_nc_u32(meta_ptr), st0, fl0) * scale_mul;
                if (lane == 0 && (fl0 & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                    a_w0 = (st0 & m_mask) << (32 - m_bits);
                }
            } else {
                scale0 = v3_ldg_nc_f32(sc_ptr) * scale_mul;
            }
            const float4 xa0 = v3_ldg_nc_f4(&xm[0]);
            const float4 xa1 = v3_ldg_nc_f4(&xm[1]);
            float wv[8];
            v3_decode_8_weights_words<BITS, LUT_MODE, XOR_TRELLIS_2B>(
                a_w0, a_w1, a_w2, b_off, u_mask, dec_a0, a1, lut_smem, dyn_lut_h, wv,
                eff_m0, eff_m1, eff_m2, eff_m3);
            float d0a = xa0.x * wv[0];
            float d0b = xa0.y * wv[1];
            d0a = fmaf(xa0.z, wv[2], d0a);
            d0b = fmaf(xa0.w, wv[3], d0b);
            d0a = fmaf(xa1.x, wv[4], d0a);
            d0b = fmaf(xa1.y, wv[5], d0b);
            d0a = fmaf(xa1.z, wv[6], d0a);
            d0b = fmaf(xa1.w, wv[7], d0b);
            acc0 = fmaf(d0a + d0b, scale0, acc0);
        }

        #pragma unroll
        for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }

        if constexpr (K_WARPS == 4) {
            if ((lane & (LANES_PER_ROW - 1)) == 0) {
                sh_kred[w][rr_lane] = acc0;
            }
            __syncthreads();
            if (w == 0 && (lane & (LANES_PER_ROW - 1)) == 0) {
                const int out_row0 = p0 * TILE_ROWS + rr_lane;
                if (out_row0 < out_features) {
                    float tot = sh_kred[0][rr_lane] + sh_kred[1][rr_lane] +
                                sh_kred[2][rr_lane] + sh_kred[3][rr_lane];
                    if (split_k > 1) {
                        partials[part_sk_off + out_row0] = tot;
                    } else {
                        v3_coda_epilogue_store(
                            y_out, out_row0, out_row0, tot, out_dtype_code,
                            svh, svh_dtype_code, residual_ptr, res_dtype_code);
                    }
                }
            }
            if (p0 + p0_step < total_blocks) {
                __syncthreads();
            }
        } else {
            if ((lane & (LANES_PER_ROW - 1)) == 0) {
                const int out_row0 = p0 * TILE_ROWS + rr_lane;
                if (out_row0 < out_features) {
                    if (split_k > 1) {
                        partials[part_sk_off + out_row0] = acc0;
                    } else {
                        v3_coda_epilogue_store(
                            y_out, out_row0, out_row0, acc0, out_dtype_code,
                            svh, svh_dtype_code, residual_ptr, res_dtype_code);
                    }
                }
            }
        }
    }
}

// Register-only 16-entry INT8 palette (pal0..pal3 via __byte_perm, 0 SMEM, 0 lmem)
// DP4A GEMV kernel for CurveTQ + XOR-Trellis 2-bit tiles.
template <int SUBSPACE_DIM, bool CURVETQ_META = false, bool XOR_TRELLIS_2B = true>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_xor2b_curvetq_kernel(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const uint32_t* __restrict__ tile_meta,
    const int8_t* __restrict__ lut_i8_16,
    float i8_scale,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    uint32_t xor_m0 = MATE_XOR_TRELLIS_M0,
    uint32_t xor_m1 = MATE_XOR_TRELLIS_M1,
    uint32_t xor_m2 = MATE_XOR_TRELLIS_M2,
    uint32_t xor_m3 = MATE_XOR_TRELLIS_M3) {
    constexpr int BITS = 2;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;
    constexpr int WORDS_PER_TILE = 8 * BITS;  // 16 uint32 words
    constexpr int TOTAL_BITS = 256 * BITS;    // 512 bits

    // Load 16-byte INT8 palette into 4 scalar registers (0 SMEM, 0 lmem).
    const uint32_t* pal_u32 = reinterpret_cast<const uint32_t*>(lut_i8_16);
    const uint32_t pal0 = pal_u32[0];
    const uint32_t pal1 = pal_u32[1];
    const uint32_t pal2 = pal_u32[2];
    const uint32_t pal3 = pal_u32[3];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t m_mask = (1u << m_bits) - 1u;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const uint32_t eff_m0 = xor_m0 & u_mask;
    const uint32_t eff_m1 = xor_m1 & u_mask;
    const uint32_t eff_m2 = xor_m2 & u_mask;
    const uint32_t eff_m3 = xor_m3 & u_mask;

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);
    const int rr_lane = lane / LANES_PER_ROW;
    const int x_u32_off = (lane & (LANES_PER_ROW - 1)) * 2;
    const uint32_t* x_i8_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    constexpr int SUBSPACE_U32 = SUBSPACE_DIM >> 2;

    const int p0_init = static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;

    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        const int64_t p0_tile_base = static_cast<int64_t>(p0) * n_groups;
        float acc = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            const int64_t tile_idx = p0_tile_base + g;
            const uint32_t* tptr = packed_u32 + tile_idx * WORDS_PER_TILE;
            const uint32_t wa = (lane < WORDS_PER_TILE) ? v3_ldg_nc_u32(tptr + lane) : 0u;
            uint32_t a_w0 = __shfl_sync(0xFFFFFFFFu, wa, w0_idx);
            const uint32_t a_w1 = __shfl_sync(0xFFFFFFFFu, wa, w1_idx);

            float tscale = 0.0f;
            if constexpr (CURVETQ_META) {
                uint32_t st = 0u, fl = 0u;
                tscale = v3_unpack_tile_meta(v3_ldg_nc_u32(tile_meta + tile_idx), st, fl);
                if (lane == 0 && (fl & MATE_TILE_FLAG_CURVETQ_START) != 0u) {
                    a_w0 = (st & m_mask) << (32 - m_bits);
                }
            } else {
                tscale = v3_ldg_nc_f32(tile_scales + tile_idx);
            }

            const uint32_t win = v3_funnelshift_r(a_w0, a_w1, b_off);
            uint32_t w_lo_pack = 0u;
            uint32_t w_hi_pack = 0u;
            if constexpr (XOR_TRELLIS_2B) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t q_lo = (win >> (i * 2)) & u_mask;
                    const uint32_t q_hi = (win >> ((i + 4) * 2)) & u_mask;
                    const uint32_t idx_lo = v3_xor_trellis_2b_idx(q_lo, eff_m0, eff_m1, eff_m2, eff_m3);
                    const uint32_t idx_hi = v3_xor_trellis_2b_idx(q_hi, eff_m0, eff_m1, eff_m2, eff_m3);
                    const uint32_t b_lo = static_cast<uint32_t>(
                        static_cast<uint8_t>(v3_xor_trellis_2b_lookup_i8(idx_lo, pal0, pal1, pal2, pal3)));
                    const uint32_t b_hi = static_cast<uint32_t>(
                        static_cast<uint8_t>(v3_xor_trellis_2b_lookup_i8(idx_hi, pal0, pal1, pal2, pal3)));
                    w_lo_pack |= (b_lo << (i * 8));
                    w_hi_pack |= (b_hi << (i * 8));
                }
            }

            const uint32_t x0 = x_i8_u32[static_cast<int64_t>(g) * SUBSPACE_U32 + x_u32_off + 0];
            const uint32_t x1 = x_i8_u32[static_cast<int64_t>(g) * SUBSPACE_U32 + x_u32_off + 1];
            int32_t dot = v3_dp4a_s8(w_lo_pack, x0, 0);
            dot = v3_dp4a_s8(w_hi_pack, x1, dot);
            const float xsc = x_scales[g];
            acc = fmaf(static_cast<float>(dot), tscale * i8_scale * xsc, acc);
        }

        #pragma unroll
        for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if ((lane & (LANES_PER_ROW - 1)) == 0) {
            const int out_row = p0 * TILE_ROWS + rr_lane;
            if (out_row < out_features) {
                v3_coda_epilogue_store(
                    y_out, out_row, out_row, acc, out_dtype_code,
                    svh, svh_dtype_code, residual_ptr, res_dtype_code);
            }
        }
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
static void dispatch_trellis_gemv_v3_mchunk(
    dim3 grid,
    size_t smem_bytes,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    bool use_kwarps4,
    cudaStream_t stream,
    const void* svh = nullptr,
    int svh_dtype_code = 0) {
    if constexpr (BITS >= 2 && BITS <= 4) {
        if (use_kwarps4) {
            trellis_gemv_v3_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 4>
                <<<grid, GEMV_V3_BLOCK_THREADS, smem_bytes, stream>>>(
                    x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                    y_out, partials, batch_m, out_features, padded_in,
                    trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k,
                    svh, svh_dtype_code);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    trellis_gemv_v3_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 1>
        <<<grid, GEMV_V3_BLOCK_THREADS, smem_bytes, stream>>>(
            x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k,
            svh, svh_dtype_code);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_trellis_gemv_v3_lut(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    bool poly_alu,
    bool use_kwarps4,
    cudaStream_t stream,
    const void* svh = nullptr,
    int svh_dtype_code = 0) {
    if (poly_alu && trellis_depth <= 10) {
        dispatch_trellis_gemv_v3_mchunk<SUBSPACE_DIM, BITS, 3>(
            grid, 0, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, use_kwarps4, stream,
            svh, svh_dtype_code);
    } else if (trellis_depth <= 10) {
        dispatch_trellis_gemv_v3_mchunk<SUBSPACE_DIM, BITS, 0>(
            grid, 0, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, use_kwarps4, stream,
            svh, svh_dtype_code);
    } else if (trellis_depth <= 12) {
        const size_t smem_bytes =
            (static_cast<size_t>(1) << trellis_depth) * sizeof(__half);
        dispatch_trellis_gemv_v3_mchunk<SUBSPACE_DIM, BITS, 1>(
            grid, smem_bytes, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, use_kwarps4, stream,
            svh, svh_dtype_code);
    } else {
        dispatch_trellis_gemv_v3_mchunk<SUBSPACE_DIM, BITS, 2>(
            grid, 0, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, use_kwarps4, stream,
            svh, svh_dtype_code);
    }
}

template <int SUBSPACE_DIM>
static void dispatch_trellis_gemv_v3_bits(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    bool poly_alu,
    bool use_kwarps4,
    cudaStream_t stream,
    const void* svh = nullptr,
    int svh_dtype_code = 0) {
    switch (bits) {
        case 1:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 1>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        case 2:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 2>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        case 3:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 3>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        case 4:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 4>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        case 5:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 5>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        case 6:
            dispatch_trellis_gemv_v3_lut<SUBSPACE_DIM, 6>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, poly_alu, use_kwarps4, stream,
                svh, svh_dtype_code);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

torch::Tensor mate_cuda_trellis_gemv_tc_v3(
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual);

torch::Tensor mate_cuda_trellis_gemv_v3(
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual = c10::nullopt,
    bool poly_alu = false,
    c10::optional<torch::Tensor> svh = c10::nullopt) {
    TORCH_CHECK(x_rot.is_cuda(), "x_rot must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(tile_scales.is_cuda(), "tile_scales must be a CUDA tensor");
    TORCH_CHECK(lut_f32.is_cuda(), "lut_f32 must be a CUDA tensor");
    TORCH_CHECK(x_rot.scalar_type() == torch::kFloat32, "x_rot must be float32");
    TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
    const bool scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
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
    auto scales_c = scales_fp16 ? tile_scales.to(torch::kFloat32).contiguous() : tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    const int64_t batch_m = x_c.size(0);
    const c10::ScalarType out_st = v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, out_features}, x_c.options().dtype(out_st));

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.has_value() && residual.value().defined() && residual.value().numel() > 0) {
        const auto& r_in = residual.value();
        TORCH_CHECK(r_in.is_cuda(), "residual must be a CUDA tensor");
        TORCH_CHECK(r_in.numel() == batch_m * out_features,
                    "residual numel must match M * out_features");
        res_c = r_in.contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = v3_scalar_type_to_code(res_c.scalar_type());
    }

    torch::Tensor svh_c;
    const void* svh_ptr = nullptr;
    int svh_dtype_code = 0;
    if (svh.has_value() && svh.value().defined() && svh.value().numel() > 0) {
        const auto& s_in = svh.value();
        TORCH_CHECK(s_in.is_cuda(), "svh must be a CUDA tensor");
        TORCH_CHECK(s_in.numel() == out_features,
                    "svh numel must match out_features");
        svh_c = s_in.contiguous();
        svh_ptr = svh_c.data_ptr();
        svh_dtype_code = v3_scalar_type_to_code(svh_c.scalar_type());
    }

    if (batch_m == 0 || out_features == 0) {
        return y_out;
    }
    if (batch_m > 1) {
        if (svh_ptr == nullptr) {
            return mate_cuda_trellis_gemv_tc_v3(
                x_rot, packed, scales_c, lut_f32, out_features, padded_in,
                bits, trellis_depth, a0, a1, subspace_dim, out_dtype_code, residual);
        }
        auto y_tc = mate_cuda_trellis_gemv_tc_v3(
            x_rot, packed, scales_c, lut_f32, out_features, padded_in,
            bits, trellis_depth, a0, a1, subspace_dim, 0, c10::nullopt);
        y_tc.mul_(svh_c.to(torch::kFloat32).view({1, out_features}));
        if (res_ptr != nullptr) {
            y_tc.add_(res_c.reshape({batch_m, out_features}).to(torch::kFloat32));
        }
        return y_tc.to(out_st);
    }
    if (padded_in == 0) {
        if (res_ptr != nullptr) {
            y_out.copy_(res_c.reshape({batch_m, out_features}).to(out_st));
        } else {
            y_out.zero_();
        }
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

    const int out_blocks = static_cast<int>(total_blocks);

    int split_k = 1;
    if (batch_m <= 4 && out_features <= 1024 && n_groups >= 16) {
        split_k = 2;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* packed_u32 =
        reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>());

    const int total_ctas = (out_blocks + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    if (split_k > 1) {
        auto partials = torch::empty(
            {split_k, batch_m, out_features}, x_c.options().dtype(torch::kFloat32));
        const dim3 grid(static_cast<unsigned int>(total_ctas),
                        static_cast<unsigned int>(split_k), 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_v3_bits<128>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), nullptr, y_out.data_ptr(),
                partials.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(out_features), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, res_dtype_code, static_cast<int>(out_dtype_code),
                split_k, poly_alu, false, stream, nullptr, 0);
        } else {
            dispatch_trellis_gemv_v3_bits<64>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), nullptr, y_out.data_ptr(),
                partials.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(out_features), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, res_dtype_code, static_cast<int>(out_dtype_code),
                split_k, poly_alu, false, stream, nullptr, 0);
        }

        const int64_t total_out = batch_m * out_features;
        const int r_threads = 256;
        const int r_grid = static_cast<int>((total_out + r_threads - 1) / r_threads);
        v3_splitk_reduce_cast_kernel<<<r_grid, r_threads, 0, stream>>>(
            partials.data_ptr<float>(), res_ptr, y_out.data_ptr(),
            split_k, total_out, res_dtype_code, static_cast<int>(out_dtype_code),
            svh_ptr, svh_dtype_code, out_features);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int eff_sm = (sm_count > 0) ? sm_count : 58;
        // K_WARPS=4 on medium N (o_proj/down_proj/qkv) eliminates wave-2 tail and gives 97%+ balance.
        const bool use_kw4 = (bits >= 2 && bits <= 4) && (out_blocks <= 3072) && (n_groups >= 16);
        const bool is_zero_smem = poly_alu && (trellis_depth <= 10);
        int grid_x;
        if (use_kw4) {
            grid_x = is_zero_smem ? out_blocks : ((out_blocks > eff_sm * 8) ? (eff_sm * 8) : out_blocks);
        } else {
            grid_x = (is_zero_smem && total_ctas <= eff_sm * 60)
                ? total_ctas
                : ((total_ctas > eff_sm * 8) ? (eff_sm * 8) : total_ctas);
        }
        const dim3 grid(static_cast<unsigned int>(grid_x), 1u, 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_v3_bits<128>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                res_dtype_code, static_cast<int>(out_dtype_code), 1, poly_alu, use_kw4, stream,
                svh_ptr, svh_dtype_code);
        } else {
            dispatch_trellis_gemv_v3_bits<64>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                res_dtype_code, static_cast<int>(out_dtype_code), 1, poly_alu, use_kw4, stream,
                svh_ptr, svh_dtype_code);
        }
    }

    return y_out;
}

// ===========================================================================
// Kernel 1B: mate_cuda_trellis_gemv_v3_i8 (DP4A INT8 Pair-LUT GEMV, M=1)
//   - Quantizes FWHT-rotated Gaussian x_rot per subspace_dim group to INT8.
//   - Uses 12-bit/13-bit overlapping pair_i8x2 SMEM LUT (2 weights per LDS.U16)
//     for K=2,3 and 1 KB state_i8 SMEM LUT for K=4.
//   - Computes 8 weights per lane with 2x dp4a.s32.s32 (zero IMAD, zero FADD,
//     zero per-weight FFMA, 4x lower activation traffic), slashing SM dynamic
//     power so 72W GPUs (L4) sustain full boost clock and peak HBM bandwidth.
// ===========================================================================

__device__ __forceinline__ uint32_t v3_dp4a_u8u8(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    uint32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ua = (a >> (i * 8)) & 0xFFu;
        const uint32_t ub = (b >> (i * 8)) & 0xFFu;
        acc += ua * ub;
    }
    return acc;
#endif
}

__device__ __forceinline__ int32_t v3_dp4a_u8s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t ua = static_cast<int32_t>((a >> (i * 8)) & 0xFFu);
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((b >> (i * 8)) & 0xFFu));
        acc += ua * sb;
    }
    return acc;
#endif
}

template <int SUBSPACE_DIM>
__global__ void v3_quantize_x_i8_kernel(
    const float* __restrict__ x_rot,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scales,
    int n_groups,
    int32_t* __restrict__ x_bias_out = nullptr) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= n_groups) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int base = g * SUBSPACE_DIM;
    const float xv = x_rot[base + tid];
    float amax = fabsf(xv);
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
    }
    __shared__ float sh_max[4];
    __shared__ int32_t sh_sum[4];
    const int w = tid >> 5;
    if ((tid & 31) == 0) sh_max[w] = amax;
    __syncthreads();
    float gmax = sh_max[0];
    if constexpr (SUBSPACE_DIM >= 64) gmax = fmaxf(gmax, sh_max[1]);
    if constexpr (SUBSPACE_DIM >= 128) {
        gmax = fmaxf(gmax, sh_max[2]);
        gmax = fmaxf(gmax, sh_max[3]);
    }
    const float sc = (gmax > 1e-8f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) x_scales[g] = sc;
    int q = static_cast<int>(rintf(xv * inv));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    x_i8[base + tid] = static_cast<int8_t>(q);
    if (x_bias_out != nullptr) {
        int32_t wsum = static_cast<int32_t>(q);
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, delta);
        }
        if ((tid & 31) == 0) sh_sum[w] = wsum;
        __syncthreads();
        if constexpr (SUBSPACE_DIM == 64) {
            if (tid == 0) {
                x_bias_out[g] = -255 * (sh_sum[0] + sh_sum[1]);
            }
        } else {
            if (tid == 0) {
                x_bias_out[g * 2] = -255 * (sh_sum[0] + sh_sum[1]);
            } else if (tid == 64) {
                x_bias_out[g * 2 + 1] = -255 * (sh_sum[2] + sh_sum[3]);
            }
        }
    }
    v3_pdl_trigger_launch_completion();
}

// Compute x_bias[blk] = -255 * sum_64(x_i8) per 64-element block (1 warp handles 8 blocks).
__global__ void v3_compute_x_bias_i8_kernel(
    const uint4* __restrict__ x_i8_u4,
    int32_t* __restrict__ x_bias_out,
    int n_blocks_64) {
    const int blk = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (blk < n_blocks_64) {
        const uint4* p = x_i8_u4 + static_cast<int64_t>(blk) * 4;
        const uint4 v0 = p[0];
        const uint4 v1 = p[1];
        const uint4 v2 = p[2];
        const uint4 v3 = p[3];
        int32_t s = v3_dp4a_u8s8(0x01010101u, v0.x, 0);
        s = v3_dp4a_u8s8(0x01010101u, v0.y, s);
        s = v3_dp4a_u8s8(0x01010101u, v0.z, s);
        s = v3_dp4a_u8s8(0x01010101u, v0.w, s);
        s = v3_dp4a_u8s8(0x01010101u, v1.x, s);
        s = v3_dp4a_u8s8(0x01010101u, v1.y, s);
        s = v3_dp4a_u8s8(0x01010101u, v1.z, s);
        s = v3_dp4a_u8s8(0x01010101u, v1.w, s);
        s = v3_dp4a_u8s8(0x01010101u, v2.x, s);
        s = v3_dp4a_u8s8(0x01010101u, v2.y, s);
        s = v3_dp4a_u8s8(0x01010101u, v2.z, s);
        s = v3_dp4a_u8s8(0x01010101u, v2.w, s);
        s = v3_dp4a_u8s8(0x01010101u, v3.x, s);
        s = v3_dp4a_u8s8(0x01010101u, v3.y, s);
        s = v3_dp4a_u8s8(0x01010101u, v3.z, s);
        s = v3_dp4a_u8s8(0x01010101u, v3.w, s);
        x_bias_out[blk] = -255 * s;
    }
    v3_pdl_trigger_launch_completion();
}

torch::Tensor mate_cuda_compute_x_bias_i8(torch::Tensor x_i8) {
    TORCH_CHECK(x_i8.is_cuda(), "x_i8 must be a CUDA tensor");
    TORCH_CHECK(x_i8.scalar_type() == torch::kChar, "x_i8 must be int8");
    TORCH_CHECK(x_i8.numel() % 64 == 0, "x_i8 numel must be divisible by 64");
    c10::cuda::CUDAGuard device_guard(x_i8.device());
    auto xi_c = x_i8.contiguous();
    if ((reinterpret_cast<uintptr_t>(xi_c.data_ptr<int8_t>()) & 15u) != 0u) {
        xi_c = xi_c.clone();
    }
    const int64_t n_blocks_64 = xi_c.numel() / 64;
    auto x_bias = torch::empty({n_blocks_64}, xi_c.options().dtype(torch::kInt32));
    if (n_blocks_64 == 0) {
        return x_bias;
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int threads = 128;
    const int grid = static_cast<int>((n_blocks_64 + threads - 1) / threads);
    v3_compute_x_bias_i8_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(xi_c.data_ptr<int8_t>()),
        x_bias.data_ptr<int32_t>(),
        static_cast<int>(n_blocks_64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x_bias;
}

__global__ void v3_build_pair_lut_kernel(
    const float* __restrict__ lut_f32,
    uint16_t* __restrict__ pair_out,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1) {
    __shared__ uint8_t state_u8[1024];
    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;

    const int n_states = 1 << trellis_depth;
    for (int q = tid; q < n_states; q += static_cast<int>(blockDim.x)) {
        const float val = is_ih4
            ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
            : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
        int qi = static_cast<int>(rintf(val * inv_w));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        state_u8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
    __syncthreads();

    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const int n_pairs = 1 << (trellis_depth + bits);
    for (int p = tid; p < n_pairs; p += static_cast<int>(blockDim.x)) {
        const uint8_t b0 = state_u8[p & u_mask];
        const uint8_t b1 = state_u8[(p >> bits) & u_mask];
        pair_out[p] = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    }
}

static inline const uint16_t* v3_get_pair_lut_u16(
    const torch::Tensor& lut_c,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    cudaStream_t stream) {
    static std::mutex cache_mu;
    static std::unordered_map<uint64_t, torch::Tensor> pair_cache;
    const int dev_idx = lut_c.device().index();
    const uint64_t key =
        (static_cast<uint64_t>(dev_idx & 0xFF) << 48) |
        (static_cast<uint64_t>(bits & 0xFF) << 40) |
        (static_cast<uint64_t>(trellis_depth & 0xFF) << 32) |
        (static_cast<uint64_t>(a1 & 0xFFFFu) << 16) |
        static_cast<uint64_t>(a0 & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = pair_cache.find(key);
        if (it != pair_cache.end()) {
            return reinterpret_cast<const uint16_t*>(it->second.data_ptr<int16_t>());
        }
    }
    const int64_t n_pairs = static_cast<int64_t>(1) << (trellis_depth + bits);
    auto tbl = torch::empty({n_pairs}, lut_c.options().dtype(torch::kInt16));
    v3_build_pair_lut_kernel<<<1, 256, 0, stream>>>(
        lut_c.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(tbl.data_ptr<int16_t>()),
        bits, trellis_depth, a0, a1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto res = pair_cache.emplace(key, tbl);
        return reinterpret_cast<const uint16_t*>(res.first->second.data_ptr<int16_t>());
    }
}

__global__ void v3_build_state_lut_u8_kernel(
    const float* __restrict__ lut_f32,
    uint8_t* __restrict__ state_out,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1) {
    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const int n_states = 1 << trellis_depth;
    for (int q = tid; q < 1024; q += static_cast<int>(blockDim.x)) {
        if (q < n_states) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            state_out[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        } else {
            state_out[q] = 0u;
        }
    }
}

static inline const uint8_t* v3_get_state_lut_u8(
    const torch::Tensor& lut_c,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    cudaStream_t stream) {
    static std::mutex cache_mu;
    static std::unordered_map<uint64_t, torch::Tensor> state_cache;
    const int dev_idx = lut_c.device().index();
    const uint64_t key =
        (static_cast<uint64_t>(dev_idx & 0xFF) << 48) |
        (static_cast<uint64_t>(trellis_depth & 0xFF) << 32) |
        (static_cast<uint64_t>(a1 & 0xFFFFu) << 16) |
        static_cast<uint64_t>(a0 & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = state_cache.find(key);
        if (it != state_cache.end()) {
            return it->second.data_ptr<uint8_t>();
        }
    }
    auto tbl = torch::empty({1024}, lut_c.options().dtype(torch::kUInt8));
    v3_build_state_lut_u8_kernel<<<1, 256, 0, stream>>>(
        lut_c.data_ptr<float>(), tbl.data_ptr<uint8_t>(), trellis_depth, a0, a1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto res = state_cache.emplace(key, tbl);
        return res.first->second.data_ptr<uint8_t>();
    }
}

template <int POS, int L_DEPTH>
__device__ __forceinline__ uint32_t v3_bfe_state(uint32_t val, uint32_t depth_bits) {
    if constexpr (L_DEPTH > 0) {
        (void)depth_bits;
        return v3_bfe_u32_c<POS, L_DEPTH>(val);
    } else {
        return v3_bfe_u32<POS>(val, depth_bits);
    }
}

template <int L_DEPTH>
__device__ __forceinline__ int32_t v3_b2_pair_dot16(
    uint32_t prev_w,
    uint32_t cur_w,
    uint4 xq,
    uint32_t b_off_16,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t idx_bits,
    const uint16_t* __restrict__ pair_smem) {
    const uint32_t win = v3_funnelshift_r(prev_w, cur_w, b_off_16);
    const uint32_t p01 = v3_pack_u16_pair(
        pair_smem[v3_bfe<0, L_DEPTH, 2>(win, idx_bits)],
        pair_smem[v3_bfe<4, L_DEPTH, 2>(win, idx_bits)]);
    int32_t ia = v3_dp4a_s8(p01, xq.x, 0);
    const uint32_t p23 = v3_pack_u16_pair(
        pair_smem[v3_bfe<8, L_DEPTH, 2>(win, idx_bits)],
        pair_smem[v3_bfe<12, L_DEPTH, 2>(win, idx_bits)]);
    ia = v3_dp4a_s8(p23, xq.y, ia);
    const uint32_t p45 = v3_pack_u16_pair(
        pair_smem[v3_bfe<16, L_DEPTH, 2>(win, idx_bits)],
        pair_smem[v3_bfe<20, L_DEPTH, 2>(win, idx_bits)]);
    ia = v3_dp4a_s8(p45, xq.z, ia);
    uint32_t idx6;
    if constexpr (L_DEPTH > 0) {
        idx6 = v3_bfe_u32_c<24 - (L_DEPTH - 2), L_DEPTH + 2>(cur_w);
    } else {
        idx6 = v3_bfe_u32_var(cur_w, shift_q6, idx_bits);
    }
    const uint32_t p67 = v3_pack_u16_pair(
        pair_smem[idx6],
        pair_smem[cur_w >> shift_q7]);
    ia = v3_dp4a_s8(p67, xq.w, ia);
    return ia;
}

template <int L_DEPTH>
__device__ __forceinline__ int32_t v3_b4_alu_dot8(
    uint32_t prev_w,
    uint32_t cur_w,
    uint32_t x0,
    uint32_t x1,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    int32_t acc) {
    // Zero-shift IH4 byte sum: for S in [0, 1020], dp4a(h, 0x40404040u, 128u) = 64*(S+2)
    // places (S+2)>>2 in byte 1 with bytes 2..3 guaranteed 0; PRMT 0x3251 packs bytes 1 of
    // r0,r1 into low 16 bits with zero-extended high 16 bits for single-IMAD combine.
    const uint32_t win = v3_funnelshift_r(prev_w, cur_w, b_off);
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_state<0, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_state<4, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_state<8, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_state<12, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p01, p23), x0, acc);

    const uint32_t r4 = v3_dp4a_u8u8(v3_bfe_state<16, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r5 = v3_dp4a_u8u8(v3_bfe_state<20, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    uint32_t q6;
    if constexpr (L_DEPTH > 0) {
        q6 = v3_bfe_u32_c<24 - (L_DEPTH - 4), L_DEPTH>(cur_w);
    } else {
        q6 = v3_bfe_u32_var(cur_w, shift_q6, depth_bits);
    }
    const uint32_t r6 = v3_dp4a_u8u8(q6 * ih4_mult, 0x40404040u, 128u);
    const uint32_t r7 = v3_dp4a_u8u8((cur_w >> shift_q7) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p45 = __byte_perm(r4, r5, 0x3251u);
    const uint32_t p67 = __byte_perm(r6, r7, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p45, p67), x1, acc);
    return acc;
}

template <int L_DEPTH>
__device__ __forceinline__ int32_t v3_b4_lut1k_dot8(
    uint32_t prev_w,
    uint32_t cur_w,
    uint32_t x0,
    uint32_t x1,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    const uint8_t* __restrict__ state_lut_u8,
    int32_t acc) {
    const uint32_t win = v3_funnelshift_r(prev_w, cur_w, b_off);
    const uint32_t b0 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<0, L_DEPTH>(win, depth_bits)]);
    const uint32_t b1 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<4, L_DEPTH>(win, depth_bits)]);
    const uint32_t b2 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<8, L_DEPTH>(win, depth_bits)]);
    const uint32_t b3 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<12, L_DEPTH>(win, depth_bits)]);
    acc = v3_dp4a_s8(v3_pack_u8x4_imad(b0, b1, b2, b3), x0, acc);

    const uint32_t b4 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<16, L_DEPTH>(win, depth_bits)]);
    const uint32_t b5 = static_cast<uint32_t>(state_lut_u8[v3_bfe_state<20, L_DEPTH>(win, depth_bits)]);
    uint32_t q6;
    if constexpr (L_DEPTH > 0) {
        q6 = v3_bfe_u32_c<24 - (L_DEPTH - 4), L_DEPTH>(cur_w);
    } else {
        q6 = v3_bfe_u32_var(cur_w, shift_q6, depth_bits);
    }
    const uint32_t b6 = static_cast<uint32_t>(state_lut_u8[q6]);
    const uint32_t b7 = static_cast<uint32_t>(state_lut_u8[cur_w >> shift_q7]);
    acc = v3_dp4a_s8(v3_pack_u8x4_imad(b4, b5, b6, b7), x1, acc);
    return acc;
}

template <int SUBSPACE_DIM, int BITS, int MIN_BLOCKS, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS = 1, int L_DEPTH = 0>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, MIN_BLOCKS)
trellis_gemv_v3_i8_kernel(
    const uint2* x_i8_gmem,
    const float* x_scales_gmem,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const uint16_t* __restrict__ pair_lut_gmem,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;
    constexpr int LANES_PER_ROW_16 = SUBSPACE_DIM / 16;  // 8 for B=128, 4 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int SUBSPACE_U2 = SUBSPACE_DIM >> 3;  // 16 for B=128, 8 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;  // 8 for B=128, 4 for B=64

    extern __shared__ uint16_t pair_smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;

    // 1. Load precomputed L2-resident pair_lut_u16 via coalesced LDG.128 (independent of producer).
    const int n_pairs = 1 << (eff_depth + BITS);
    const int n_pairs_u4 = n_pairs >> 3;
    const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(pair_lut_gmem);
    uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(pair_smem);
    for (int i = tid; i < n_pairs_u4; i += GEMV_V3_BLOCK_THREADS) {
        dst_u4[i] = v3_ldg_nc_u4(src_u4 + i);
    }
    __syncthreads();

    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float w_scale_mul = is_ih4 ? ((510.0f / 127.0f) * lut0_val) : (max_abs * (1.0f / 127.0f));

    const uint32_t idx_bits = static_cast<uint32_t>(eff_depth + BITS);
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int block_stride = static_cast<int>(gridDim.x);
    const int m_bits = eff_depth - BITS;

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);
    const int prev_lane = (lane - 1) & 31;
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);

    // 16w/lane dual-tile indices for BITS == 2 (lanes 0..15 tile g, lanes 16..31 tile g+1).
    const int half_id = lane >> 4;
    const int local = lane & 15;
    const int prev_in_tile = (lane & 16) | ((lane - 1) & 15);
    const int x_u4_off = local & (LANES_PER_ROW_16 - 1);
    const int rr_lane_16 = local / LANES_PER_ROW_16;
    const uint32_t b_off_16 = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_b2_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_b2_q7 = 28u - static_cast<uint32_t>(m_bits);

    const int x_u2_off = lane & (LANES_PER_ROW - 1);
    const int rr_lane = lane / LANES_PER_ROW;
    const bool is_row_leader = (BITS == 2)
        ? (lane < 16 && (lane & (LANES_PER_ROW_16 - 1)) == 0)
        : ((lane & (LANES_PER_ROW - 1)) == 0);
    const int out_rr = (BITS == 2) ? rr_lane_16 : rr_lane;

    // 4-group aligned 128B load shuffle indices for BITS == 3 (WORDS_PER_TILE == 24)
    const int t1_0 = 24 + w0_idx;
    const int t1_1 = 24 + w1_idx;
    const int t2_0 = 16 + w0_idx;
    const int t2_1 = 16 + w1_idx;
    const int t3_0 = 8 + w0_idx;
    const int t3_1 = 8 + w1_idx;

    const uint2* x_u2_base = x_i8_gmem + x_u2_off;
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_i8_gmem) + half_id * SUBSPACE_U4 + x_u4_off;
    bool pdl_synced = false;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (BITS == 3) ? ((n_groups / K_WARPS) & ~3) : ((n_groups / K_WARPS) & ~1);
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int work_ctas = (total_pairs + PAIRS_PER_CTA - 1) / PAIRS_PER_CTA;

        for (int cta = static_cast<int>(blockIdx.x); cta < work_ctas; cta += block_stride) {
            const int pair_idx = cta * PAIRS_PER_CTA + pair_id;
            const int p0 = pair_idx * 2;
            const bool active = (pair_idx < total_pairs);
            float acc0 = 0.0f;
            float acc1 = 0.0f;

            if (active) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
                const int64_t base1 = base0 + n_groups;
                const uint32_t* __restrict__ ptr0 = packed_u32 + base0 * WORDS_PER_TILE;
                const uint32_t* __restrict__ ptr1 = packed_u32 + base1 * WORDS_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem + g_start;
                const uint2* xm = x_u2_base + static_cast<int64_t>(g_start) * SUBSPACE_U2;
                const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
                int g = g_start;

                if constexpr (BITS == 3) {
                    if (g + 3 < g_end) {
                        uint32_t c0_w0 = v3_ldg_weight_u32(ptr0 + lane);
                        uint32_t c0_w1 = v3_ldg_weight_u32(ptr0 + 32 + lane);
                        uint32_t c0_w2 = v3_ldg_weight_u32(ptr0 + 64 + lane);
                        uint32_t c1_w0 = v3_ldg_weight_u32(ptr1 + lane);
                        uint32_t c1_w1 = v3_ldg_weight_u32(ptr1 + 32 + lane);
                        uint32_t c1_w2 = v3_ldg_weight_u32(ptr1 + 64 + lane);
                        if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }

                        for (; g + 3 < g_end; g += 4) {
                            const bool has_next = (g + 7 < g_end);
                            uint32_t n0_w0 = 0u, n0_w1 = 0u, n0_w2 = 0u;
                            uint32_t n1_w0 = 0u, n1_w1 = 0u, n1_w2 = 0u;
                            if (has_next) {
                                const uint32_t* p0_n = ptr0 + 96;
                                const uint32_t* p1_n = ptr1 + 96;
                                n0_w0 = v3_ldg_weight_u32(p0_n + lane);
                                n0_w1 = v3_ldg_weight_u32(p0_n + 32 + lane);
                                n0_w2 = v3_ldg_weight_u32(p0_n + 64 + lane);
                                n1_w0 = v3_ldg_weight_u32(p1_n + lane);
                                n1_w1 = v3_ldg_weight_u32(p1_n + 32 + lane);
                                n1_w2 = v3_ldg_weight_u32(p1_n + 64 + lane);
                            }

                            // Tile 0: words [0..23] inside w0 (shared xa across p0 and p1)
                            {
                                const uint2 xa = v3_ldg_act_u2(&xm[0]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 0) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 0) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 0) * xs;
                                const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c0_w0, w1_idx), b_off);
                                int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0a, idx_bits)]), xa.x, 0);
                                ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0a, idx_bits)]), xa.y, ia0);
                                acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                                const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c1_w0, w1_idx), b_off);
                                int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1a, idx_bits)]), xa.x, 0);
                                ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1a, idx_bits)]), xa.y, ia1);
                                acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                            }
                            // Tile 1: words [24..47] across w0[24..31] and w1[0..15]
                            {
                                const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs;
                                const uint32_t r0_b0l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_0 & 31);
                                const uint32_t r0_b0h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_0 & 31);
                                const uint32_t r0_b0 = (t1_0 < 32) ? r0_b0l : r0_b0h;
                                const uint32_t r0_b1l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_1 & 31);
                                const uint32_t r0_b1h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_1 & 31);
                                const uint32_t r0_b1 = (t1_1 < 32) ? r0_b1l : r0_b1h;
                                const uint32_t w0b = v3_funnelshift_r(r0_b0, r0_b1, b_off);
                                int32_t ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0b, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0b, idx_bits)]), xb.x, 0);
                                ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0b, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0b, idx_bits)]), xb.y, ib0);
                                acc0 = fmaf(static_cast<float>(ib0), s0, acc0);

                                const uint32_t r1_b0l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_0 & 31);
                                const uint32_t r1_b0h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_0 & 31);
                                const uint32_t r1_b0 = (t1_0 < 32) ? r1_b0l : r1_b0h;
                                const uint32_t r1_b1l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_1 & 31);
                                const uint32_t r1_b1h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_1 & 31);
                                const uint32_t r1_b1 = (t1_1 < 32) ? r1_b1l : r1_b1h;
                                const uint32_t w1b = v3_funnelshift_r(r1_b0, r1_b1, b_off);
                                int32_t ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1b, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1b, idx_bits)]), xb.x, 0);
                                ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1b, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1b, idx_bits)]), xb.y, ib1);
                                acc1 = fmaf(static_cast<float>(ib1), s1, acc1);
                            }
                            // Tile 2: words [48..71] across w1[16..31] and w2[0..7]
                            {
                                const uint2 xc = v3_ldg_act_u2(&xm[2 * SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2) * xs;
                                const uint32_t r0_c0l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_0 & 31);
                                const uint32_t r0_c0h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_0 & 31);
                                const uint32_t r0_c0 = (t2_0 < 32) ? r0_c0l : r0_c0h;
                                const uint32_t r0_c1l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_1 & 31);
                                const uint32_t r0_c1h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_1 & 31);
                                const uint32_t r0_c1 = (t2_1 < 32) ? r0_c1l : r0_c1h;
                                const uint32_t w0c = v3_funnelshift_r(r0_c0, r0_c1, b_off);
                                int32_t ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0c, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0c, idx_bits)]), xc.x, 0);
                                ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0c, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0c, idx_bits)]), xc.y, ic0);
                                acc0 = fmaf(static_cast<float>(ic0), s0, acc0);

                                const uint32_t r1_c0l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_0 & 31);
                                const uint32_t r1_c0h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_0 & 31);
                                const uint32_t r1_c0 = (t2_0 < 32) ? r1_c0l : r1_c0h;
                                const uint32_t r1_c1l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_1 & 31);
                                const uint32_t r1_c1h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_1 & 31);
                                const uint32_t r1_c1 = (t2_1 < 32) ? r1_c1l : r1_c1h;
                                const uint32_t w1c = v3_funnelshift_r(r1_c0, r1_c1, b_off);
                                int32_t ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1c, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1c, idx_bits)]), xc.x, 0);
                                ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1c, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1c, idx_bits)]), xc.y, ic1);
                                acc1 = fmaf(static_cast<float>(ic1), s1, acc1);
                            }
                            // Tile 3: words [72..95] inside w2[8..31]
                            {
                                const uint2 xd = v3_ldg_act_u2(&xm[3 * SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 3) * xs;
                                const uint32_t w0d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c0_w2, t3_1), b_off);
                                int32_t id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0d, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0d, idx_bits)]), xd.x, 0);
                                id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0d, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0d, idx_bits)]), xd.y, id0);
                                acc0 = fmaf(static_cast<float>(id0), s0, acc0);

                                const uint32_t w1d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c1_w2, t3_1), b_off);
                                int32_t id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1d, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1d, idx_bits)]), xd.x, 0);
                                id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1d, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1d, idx_bits)]), xd.y, id1);
                                acc1 = fmaf(static_cast<float>(id1), s1, acc1);
                            }

                            c0_w0 = n0_w0; c0_w1 = n0_w1; c0_w2 = n0_w2;
                            c1_w0 = n1_w0; c1_w1 = n1_w1; c1_w2 = n1_w2;
                            ptr0 += 96;
                            ptr1 += 96;
                            sc0 += 4;
                            sc1 += 4;
                            xsc_ptr += 4;
                            xm += 4 * SUBSPACE_U2;
                        }
                    }
                } else if constexpr (BITS == 2) {
                    // 16w/lane dual-tile layout: lanes 0..15 own tile g, lanes 16..31 own tile g+1.
                    if (g + 1 < g_end) {
                        uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                        uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                        if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                        const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
                        float cs0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs;
                        float cs1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + half_id) * xs;

                        for (; g + 1 < g_end; g += 2) {
                            const bool has_next = (g + 3 < g_end);
                            uint32_t n0_lo = 0u, n1_lo = 0u;
                            float ns0 = 0.0f, ns1 = 0.0f;
                            if (has_next) {
                                n0_lo = v3_ldg_weight_u32(ptr0 + 32 + lane);
                                n1_lo = v3_ldg_weight_u32(ptr1 + 32 + lane);
                                const float nxs = v3_ldg_act_f32(xsc_ptr + 2 + half_id) * w_scale_mul;
                                ns0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2 + half_id) * nxs;
                                ns1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2 + half_id) * nxs;
                            }

                            const uint4 xq = v3_ldg_act_u4(xm_u4);

                            const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, c0_lo, prev_in_tile);
                            const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                                p0_prev, c0_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc0 = fmaf(static_cast<float>(ia0), cs0, acc0);

                            const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, c1_lo, prev_in_tile);
                            const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                                p1_prev, c1_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc1 = fmaf(static_cast<float>(ia1), cs1, acc1);

                            c0_lo = n0_lo; c1_lo = n1_lo;
                            cs0 = ns0; cs1 = ns1;
                            ptr0 += 32;
                            ptr1 += 32;
                            sc0 += 2;
                            sc1 += 2;
                            xsc_ptr += 2;
                            xm_u4 += 2 * SUBSPACE_U4;
                        }
                    }
                } else if (g + 1 < g_end) {
                    // BITS == 4 (pair32 path)
                    uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                    uint32_t c0_hi = v3_ldg_weight_u32(ptr0 + 32 + lane);
                    uint32_t c1_hi = v3_ldg_weight_u32(ptr1 + 32 + lane);
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    const float xs0 = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const float xs1 = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;
                    float cs0_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs0;
                    float cs0_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs1;
                    float cs1_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs0;
                    float cs1_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs1;

                    for (; g + 1 < g_end; g += 2) {
                        const bool has_next = (g + 3 < g_end);
                        uint32_t n0_lo = 0u, n0_hi = 0u, n1_lo = 0u, n1_hi = 0u;
                        float ns0_a = 0.0f, ns0_b = 0.0f, ns1_a = 0.0f, ns1_b = 0.0f;
                        if (has_next) {
                            const uint32_t* p0_n = ptr0 + 64;
                            const uint32_t* p1_n = ptr1 + 64;
                            n0_lo = v3_ldg_weight_u32(p0_n + lane);
                            n1_lo = v3_ldg_weight_u32(p1_n + lane);
                            n0_hi = v3_ldg_weight_u32(p0_n + 32 + lane);
                            n1_hi = v3_ldg_weight_u32(p1_n + 32 + lane);
                            const float nxs0 = v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul;
                            const float nxs1 = v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul;
                            ns0_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2) * nxs0;
                            ns0_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3) * nxs1;
                            ns1_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2) * nxs0;
                            ns1_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 3) * nxs1;
                        }

                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);

                        const uint32_t p0_aw0 = __shfl_sync(0xFFFFFFFFu, c0_lo, prev_lane);
                        const uint32_t p0_bw0 = __shfl_sync(0xFFFFFFFFu, c0_hi, prev_lane);
                        const uint32_t p0_al = v3_funnelshift_r(p0_aw0, c0_lo, b_off);
                        const uint32_t p0_a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p0_al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p0_al, idx_bits)]);
                        const uint32_t p0_a1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p0_al, idx_bits)], pair_smem[c0_lo >> shift_q6]);
                        int32_t ia0 = v3_dp4a_s8(p0_a0, xa.x, 0);
                        ia0 = v3_dp4a_s8(p0_a1, xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), cs0_a, acc0);

                        const uint32_t p0_bl = v3_funnelshift_r(p0_bw0, c0_hi, b_off);
                        const uint32_t p0_b0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p0_bl, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p0_bl, idx_bits)]);
                        const uint32_t p0_b1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p0_bl, idx_bits)], pair_smem[c0_hi >> shift_q6]);
                        int32_t ib0 = v3_dp4a_s8(p0_b0, xb.x, 0);
                        ib0 = v3_dp4a_s8(p0_b1, xb.y, ib0);
                        acc0 = fmaf(static_cast<float>(ib0), cs0_b, acc0);

                        const uint32_t p1_aw0 = __shfl_sync(0xFFFFFFFFu, c1_lo, prev_lane);
                        const uint32_t p1_bw0 = __shfl_sync(0xFFFFFFFFu, c1_hi, prev_lane);
                        const uint32_t p1_al = v3_funnelshift_r(p1_aw0, c1_lo, b_off);
                        const uint32_t p1_a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p1_al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p1_al, idx_bits)]);
                        const uint32_t p1_a1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p1_al, idx_bits)], pair_smem[c1_lo >> shift_q6]);
                        int32_t ia1 = v3_dp4a_s8(p1_a0, xa.x, 0);
                        ia1 = v3_dp4a_s8(p1_a1, xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), cs1_a, acc1);

                        const uint32_t p1_bl = v3_funnelshift_r(p1_bw0, c1_hi, b_off);
                        const uint32_t p1_b0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p1_bl, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p1_bl, idx_bits)]);
                        const uint32_t p1_b1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p1_bl, idx_bits)], pair_smem[c1_hi >> shift_q6]);
                        int32_t ib1 = v3_dp4a_s8(p1_b0, xb.x, 0);
                        ib1 = v3_dp4a_s8(p1_b1, xb.y, ib1);
                        acc1 = fmaf(static_cast<float>(ib1), cs1_b, acc1);

                        c0_lo = n0_lo; c0_hi = n0_hi;
                        c1_lo = n1_lo; c1_hi = n1_hi;
                        cs0_a = ns0_a; cs0_b = ns0_b;
                        cs1_a = ns1_a; cs1_b = ns1_b;
                        ptr0 += 64;
                        ptr1 += 64;
                        sc0 += 2;
                        sc1 += 2;
                        xsc_ptr += 2;
                        xm += 2 * SUBSPACE_U2;
                    }
                }
                for (; g < g_end; ++g) {
                    const uint32_t wa0 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + lane) : 0u;
                    const uint32_t wa1 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr1 + lane) : 0u;
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    if constexpr (BITS == 2) {
                        const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, wa0, prev_in_tile);
                        const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, wa1, prev_in_tile);
                        if (half_id == 0) {
                            const uint4 xq = v3_ldg_act_u4(xm_u4);
                            const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                            const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                            const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                            const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                                p0_prev, wa0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc0 = fmaf(static_cast<float>(ia0), s0, acc0);
                            const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                                p1_prev, wa1, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        }
                        xm_u4 += SUBSPACE_U4;
                    } else if constexpr (BITS == 4) {
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint32_t al0 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, prev_lane), wa0, b_off);
                        int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al0, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al0, idx_bits)]), xa.x, 0);
                        ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al0, idx_bits)], pair_smem[wa0 >> shift_q6]), xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                        const uint32_t al1 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, prev_lane), wa1, b_off);
                        int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al1, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al1, idx_bits)]), xa.x, 0);
                        ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al1, idx_bits)], pair_smem[wa1 >> shift_q6]), xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        xm += SUBSPACE_U2;
                    } else {
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, w0_idx), __shfl_sync(0xFFFFFFFFu, wa0, w1_idx), b_off);
                        int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0a, idx_bits)]), xa.x, 0);
                        ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0a, idx_bits)]), xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                        const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, w0_idx), __shfl_sync(0xFFFFFFFFu, wa1, w1_idx), b_off);
                        int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1a, idx_bits)]), xa.x, 0);
                        ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1a, idx_bits)]), xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        xm += SUBSPACE_U2;
                    }
                    ptr0 += WORDS_PER_TILE;
                    ptr1 += WORDS_PER_TILE;
                    sc0 += 1;
                    sc1 += 1;
                    xsc_ptr += 1;
                }

                if constexpr (BITS == 2) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                    #pragma unroll
                    for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                    }
                } else {
                    #pragma unroll
                    for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
                        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                    }
                }
                if (kw > 0 && is_row_leader) {
                    sh_kred[w][0][out_rr] = acc0;
                    sh_kred[w][1][out_rr] = acc1;
                }
            }
            __syncthreads();
            if (active && kw == 0 && is_row_leader) {
                if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                const int r0 = p0 * TILE_ROWS + out_rr;
                if (r0 < out_features) {
                    float tot = acc0;
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) {
                        tot += sh_kred[w + k][0][out_rr];
                    }
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + out_rr;
                if (r1 < out_features) {
                    float tot = acc1;
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) {
                        tot += sh_kred[w + k][1][out_rr];
                    }
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot, out_dtype_code);
                }
            }
            if (cta + block_stride < work_ctas) {
                __syncthreads();
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
    const int p0_step = block_stride * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;

    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if constexpr (BITS == 2 && ROW_UNROLL == 4) {
            if (p0 + 3 < total_blocks) {
                const int64_t sc_stride = static_cast<int64_t>(n_groups);
                const int64_t row_stride_u32 = sc_stride * WORDS_PER_TILE;
                int64_t sc0 = static_cast<int64_t>(p0) * sc_stride;
                const uint32_t* __restrict__ ptr0 = packed_u32 + sc0 * WORDS_PER_TILE;
                const float* xsc_ptr = x_scales_gmem;
                const uint4* xm_u4 = x_u4_base;

                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                int g = 0;

                if (g + 1 < n_groups) {
                    uint32_t c0 = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c1 = v3_ldg_weight_u32(ptr0 + row_stride_u32 + lane);
                    uint32_t c2 = v3_ldg_weight_u32(ptr0 + 2 * row_stride_u32 + lane);
                    uint32_t c3 = v3_ldg_weight_u32(ptr0 + 3 * row_stride_u32 + lane);
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }

                    for (; g + 1 < n_groups; g += 2) {
                        const bool has_next = (g + 3 < n_groups);
                        uint32_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
                        if (has_next) {
                            const uint32_t* p_n = ptr0 + 32;
                            n0 = v3_ldg_weight_u32(p_n + lane);
                            n1 = v3_ldg_weight_u32(p_n + row_stride_u32 + lane);
                            n2 = v3_ldg_weight_u32(p_n + 2 * row_stride_u32 + lane);
                            n3 = v3_ldg_weight_u32(p_n + 3 * row_stride_u32 + lane);
                        }

                        const uint4 xq = v3_ldg_act_u4(xm_u4);
                        const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;

                        const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, c0, prev_in_tile);
                        const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                            p0_prev, c0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc0 = fmaf(static_cast<float>(ia0),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs, acc0);

                        const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, c1, prev_in_tile);
                        const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                            p1_prev, c1, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc1 = fmaf(static_cast<float>(ia1),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + sc_stride + half_id) * xs, acc1);

                        const uint32_t p2_prev = __shfl_sync(0xFFFFFFFFu, c2, prev_in_tile);
                        const int32_t ia2 = v3_b2_pair_dot16<L_DEPTH>(
                            p2_prev, c2, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc2 = fmaf(static_cast<float>(ia2),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2 * sc_stride + half_id) * xs, acc2);

                        const uint32_t p3_prev = __shfl_sync(0xFFFFFFFFu, c3, prev_in_tile);
                        const int32_t ia3 = v3_b2_pair_dot16<L_DEPTH>(
                            p3_prev, c3, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc3 = fmaf(static_cast<float>(ia3),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3 * sc_stride + half_id) * xs, acc3);

                        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
                        ptr0 += 32;
                        sc0 += 2;
                        xsc_ptr += 2;
                        xm_u4 += 2 * SUBSPACE_U4;
                    }
                }
                for (; g < n_groups; ++g) {
                    const uint32_t wa0 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + lane) : 0u;
                    const uint32_t wa1 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + row_stride_u32 + lane) : 0u;
                    const uint32_t wa2 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + 2 * row_stride_u32 + lane) : 0u;
                    const uint32_t wa3 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + 3 * row_stride_u32 + lane) : 0u;
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, wa0, prev_in_tile);
                    const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, wa1, prev_in_tile);
                    const uint32_t p2_prev = __shfl_sync(0xFFFFFFFFu, wa2, prev_in_tile);
                    const uint32_t p3_prev = __shfl_sync(0xFFFFFFFFu, wa3, prev_in_tile);
                    if (half_id == 0) {
                        const uint4 xq = v3_ldg_act_u4(xm_u4);
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                            p0_prev, wa0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc0 = fmaf(static_cast<float>(ia0),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                        const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                            p1_prev, wa1, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc1 = fmaf(static_cast<float>(ia1),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + sc_stride) * xs, acc1);
                        const int32_t ia2 = v3_b2_pair_dot16<L_DEPTH>(
                            p2_prev, wa2, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc2 = fmaf(static_cast<float>(ia2),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2 * sc_stride) * xs, acc2);
                        const int32_t ia3 = v3_b2_pair_dot16<L_DEPTH>(
                            p3_prev, wa3, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc3 = fmaf(static_cast<float>(ia3),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3 * sc_stride) * xs, acc3);
                    }
                    ptr0 += WORDS_PER_TILE;
                    sc0 += 1;
                    xsc_ptr += 1;
                    xm_u4 += SUBSPACE_U4;
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, 16);
                acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, 16);
                #pragma unroll
                for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                    acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, offset);
                    acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, offset);
                }
                if (is_row_leader) {
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    const float accs[4] = {acc0, acc1, acc2, acc3};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int r = (p0 + u) * TILE_ROWS + out_rr;
                        if (r < out_features) {
                            float tot = accs[u];
                            if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r, res_dtype_code);
                            v3_store_typed(y_out, r, tot, out_dtype_code);
                        }
                    }
                }
                continue;
            }
        }
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint32_t* __restrict__ ptr0 = packed_u32 + base0 * WORDS_PER_TILE;
                const uint32_t* __restrict__ ptr1 = packed_u32 + base1 * WORDS_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const uint2* xm = x_u2_base;
                const uint4* xm_u4 = x_u4_base;

                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if constexpr (BITS == 3) {
                    if (g + 3 < n_groups) {
                        uint32_t c0_w0 = v3_ldg_weight_u32(ptr0 + lane);
                        uint32_t c0_w1 = v3_ldg_weight_u32(ptr0 + 32 + lane);
                        uint32_t c0_w2 = v3_ldg_weight_u32(ptr0 + 64 + lane);
                        uint32_t c1_w0 = v3_ldg_weight_u32(ptr1 + lane);
                        uint32_t c1_w1 = v3_ldg_weight_u32(ptr1 + 32 + lane);
                        uint32_t c1_w2 = v3_ldg_weight_u32(ptr1 + 64 + lane);
                        if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }

                        for (; g + 3 < n_groups; g += 4) {
                            const bool has_next = (g + 7 < n_groups);
                            uint32_t n0_w0 = 0u, n0_w1 = 0u, n0_w2 = 0u;
                            uint32_t n1_w0 = 0u, n1_w1 = 0u, n1_w2 = 0u;
                            if (has_next) {
                                const uint32_t* p0_n = ptr0 + 96;
                                const uint32_t* p1_n = ptr1 + 96;
                                n0_w0 = v3_ldg_weight_u32(p0_n + lane);
                                n0_w1 = v3_ldg_weight_u32(p0_n + 32 + lane);
                                n0_w2 = v3_ldg_weight_u32(p0_n + 64 + lane);
                                n1_w0 = v3_ldg_weight_u32(p1_n + lane);
                                n1_w1 = v3_ldg_weight_u32(p1_n + 32 + lane);
                                n1_w2 = v3_ldg_weight_u32(p1_n + 64 + lane);
                            }

                            // Tile 0: words [0..23] inside w0 (shared xa across p0 and p1)
                            {
                                const uint2 xa = v3_ldg_act_u2(&xm[0]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 0) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 0) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 0) * xs;
                                const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c0_w0, w1_idx), b_off);
                                int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0a, idx_bits)]), xa.x, 0);
                                ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0a, idx_bits)]), xa.y, ia0);
                                acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                                const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c1_w0, w1_idx), b_off);
                                int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1a, idx_bits)]), xa.x, 0);
                                ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1a, idx_bits)]), xa.y, ia1);
                                acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                            }
                            // Tile 1: words [24..47] across w0[24..31] and w1[0..15]
                            {
                                const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs;
                                const uint32_t r0_b0l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_0 & 31);
                                const uint32_t r0_b0h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_0 & 31);
                                const uint32_t r0_b0 = (t1_0 < 32) ? r0_b0l : r0_b0h;
                                const uint32_t r0_b1l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_1 & 31);
                                const uint32_t r0_b1h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_1 & 31);
                                const uint32_t r0_b1 = (t1_1 < 32) ? r0_b1l : r0_b1h;
                                const uint32_t w0b = v3_funnelshift_r(r0_b0, r0_b1, b_off);
                                int32_t ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0b, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0b, idx_bits)]), xb.x, 0);
                                ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0b, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0b, idx_bits)]), xb.y, ib0);
                                acc0 = fmaf(static_cast<float>(ib0), s0, acc0);

                                const uint32_t r1_b0l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_0 & 31);
                                const uint32_t r1_b0h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_0 & 31);
                                const uint32_t r1_b0 = (t1_0 < 32) ? r1_b0l : r1_b0h;
                                const uint32_t r1_b1l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_1 & 31);
                                const uint32_t r1_b1h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_1 & 31);
                                const uint32_t r1_b1 = (t1_1 < 32) ? r1_b1l : r1_b1h;
                                const uint32_t w1b = v3_funnelshift_r(r1_b0, r1_b1, b_off);
                                int32_t ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1b, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1b, idx_bits)]), xb.x, 0);
                                ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1b, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1b, idx_bits)]), xb.y, ib1);
                                acc1 = fmaf(static_cast<float>(ib1), s1, acc1);
                            }
                            // Tile 2: words [48..71] across w1[16..31] and w2[0..7]
                            {
                                const uint2 xc = v3_ldg_act_u2(&xm[2 * SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2) * xs;
                                const uint32_t r0_c0l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_0 & 31);
                                const uint32_t r0_c0h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_0 & 31);
                                const uint32_t r0_c0 = (t2_0 < 32) ? r0_c0l : r0_c0h;
                                const uint32_t r0_c1l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_1 & 31);
                                const uint32_t r0_c1h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_1 & 31);
                                const uint32_t r0_c1 = (t2_1 < 32) ? r0_c1l : r0_c1h;
                                const uint32_t w0c = v3_funnelshift_r(r0_c0, r0_c1, b_off);
                                int32_t ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0c, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0c, idx_bits)]), xc.x, 0);
                                ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0c, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0c, idx_bits)]), xc.y, ic0);
                                acc0 = fmaf(static_cast<float>(ic0), s0, acc0);

                                const uint32_t r1_c0l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_0 & 31);
                                const uint32_t r1_c0h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_0 & 31);
                                const uint32_t r1_c0 = (t2_0 < 32) ? r1_c0l : r1_c0h;
                                const uint32_t r1_c1l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_1 & 31);
                                const uint32_t r1_c1h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_1 & 31);
                                const uint32_t r1_c1 = (t2_1 < 32) ? r1_c1l : r1_c1h;
                                const uint32_t w1c = v3_funnelshift_r(r1_c0, r1_c1, b_off);
                                int32_t ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1c, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1c, idx_bits)]), xc.x, 0);
                                ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1c, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1c, idx_bits)]), xc.y, ic1);
                                acc1 = fmaf(static_cast<float>(ic1), s1, acc1);
                            }
                            // Tile 3: words [72..95] inside w2[8..31]
                            {
                                const uint2 xd = v3_ldg_act_u2(&xm[3 * SUBSPACE_U2]);
                                const float xs = v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul;
                                const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3) * xs;
                                const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 3) * xs;
                                const uint32_t w0d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c0_w2, t3_1), b_off);
                                int32_t id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0d, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0d, idx_bits)]), xd.x, 0);
                                id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0d, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0d, idx_bits)]), xd.y, id0);
                                acc0 = fmaf(static_cast<float>(id0), s0, acc0);

                                const uint32_t w1d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c1_w2, t3_1), b_off);
                                int32_t id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1d, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1d, idx_bits)]), xd.x, 0);
                                id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1d, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1d, idx_bits)]), xd.y, id1);
                                acc1 = fmaf(static_cast<float>(id1), s1, acc1);
                            }

                            c0_w0 = n0_w0; c0_w1 = n0_w1; c0_w2 = n0_w2;
                            c1_w0 = n1_w0; c1_w1 = n1_w1; c1_w2 = n1_w2;
                            ptr0 += 96;
                            ptr1 += 96;
                            sc0 += 4;
                            sc1 += 4;
                            xsc_ptr += 4;
                            xm += 4 * SUBSPACE_U2;
                        }
                    }
                } else if constexpr (BITS == 2) {
                    if (g + 1 < n_groups) {
                        uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                        uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                        if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                        const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
                        float cs0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs;
                        float cs1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + half_id) * xs;

                        for (; g + 1 < n_groups; g += 2) {
                            const bool has_next = (g + 3 < n_groups);
                            uint32_t n0_lo = 0u, n1_lo = 0u;
                            float ns0 = 0.0f, ns1 = 0.0f;
                            if (has_next) {
                                n0_lo = v3_ldg_weight_u32(ptr0 + 32 + lane);
                                n1_lo = v3_ldg_weight_u32(ptr1 + 32 + lane);
                                const float nxs = v3_ldg_act_f32(xsc_ptr + 2 + half_id) * w_scale_mul;
                                ns0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2 + half_id) * nxs;
                                ns1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2 + half_id) * nxs;
                            }

                            const uint4 xq = v3_ldg_act_u4(xm_u4);

                            const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, c0_lo, prev_in_tile);
                            const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                                p0_prev, c0_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc0 = fmaf(static_cast<float>(ia0), cs0, acc0);

                            const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, c1_lo, prev_in_tile);
                            const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                                p1_prev, c1_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc1 = fmaf(static_cast<float>(ia1), cs1, acc1);

                            c0_lo = n0_lo; c1_lo = n1_lo;
                            cs0 = ns0; cs1 = ns1;
                            ptr0 += 32;
                            ptr1 += 32;
                            sc0 += 2;
                            sc1 += 2;
                            xsc_ptr += 2;
                            xm_u4 += 2 * SUBSPACE_U4;
                        }
                    }
                } else if (g + 1 < n_groups) {
                    // BITS == 4 (pair32 path)
                    uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                    uint32_t c0_hi = v3_ldg_weight_u32(ptr0 + 32 + lane);
                    uint32_t c1_hi = v3_ldg_weight_u32(ptr1 + 32 + lane);
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    const float xs0 = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const float xs1 = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;
                    float cs0_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs0;
                    float cs0_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs1;
                    float cs1_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs0;
                    float cs1_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs1;

                    for (; g + 1 < n_groups; g += 2) {
                        const bool has_next = (g + 3 < n_groups);
                        uint32_t n0_lo = 0u, n0_hi = 0u, n1_lo = 0u, n1_hi = 0u;
                        float ns0_a = 0.0f, ns0_b = 0.0f, ns1_a = 0.0f, ns1_b = 0.0f;
                        if (has_next) {
                            const uint32_t* p0_n = ptr0 + 64;
                            const uint32_t* p1_n = ptr1 + 64;
                            n0_lo = v3_ldg_weight_u32(p0_n + lane);
                            n1_lo = v3_ldg_weight_u32(p1_n + lane);
                            n0_hi = v3_ldg_weight_u32(p0_n + 32 + lane);
                            n1_hi = v3_ldg_weight_u32(p1_n + 32 + lane);
                            const float nxs0 = v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul;
                            const float nxs1 = v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul;
                            ns0_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2) * nxs0;
                            ns0_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3) * nxs1;
                            ns1_a = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2) * nxs0;
                            ns1_b = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 3) * nxs1;
                        }

                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);

                        const uint32_t p0_aw0 = __shfl_sync(0xFFFFFFFFu, c0_lo, prev_lane);
                        const uint32_t p0_bw0 = __shfl_sync(0xFFFFFFFFu, c0_hi, prev_lane);
                        const uint32_t p0_al = v3_funnelshift_r(p0_aw0, c0_lo, b_off);
                        const uint32_t p0_a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p0_al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p0_al, idx_bits)]);
                        const uint32_t p0_a1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p0_al, idx_bits)], pair_smem[c0_lo >> shift_q6]);
                        int32_t ia0 = v3_dp4a_s8(p0_a0, xa.x, 0);
                        ia0 = v3_dp4a_s8(p0_a1, xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), cs0_a, acc0);

                        const uint32_t p0_bl = v3_funnelshift_r(p0_bw0, c0_hi, b_off);
                        const uint32_t p0_b0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p0_bl, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p0_bl, idx_bits)]);
                        const uint32_t p0_b1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p0_bl, idx_bits)], pair_smem[c0_hi >> shift_q6]);
                        int32_t ib0 = v3_dp4a_s8(p0_b0, xb.x, 0);
                        ib0 = v3_dp4a_s8(p0_b1, xb.y, ib0);
                        acc0 = fmaf(static_cast<float>(ib0), cs0_b, acc0);

                        const uint32_t p1_aw0 = __shfl_sync(0xFFFFFFFFu, c1_lo, prev_lane);
                        const uint32_t p1_bw0 = __shfl_sync(0xFFFFFFFFu, c1_hi, prev_lane);
                        const uint32_t p1_al = v3_funnelshift_r(p1_aw0, c1_lo, b_off);
                        const uint32_t p1_a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p1_al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p1_al, idx_bits)]);
                        const uint32_t p1_a1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p1_al, idx_bits)], pair_smem[c1_lo >> shift_q6]);
                        int32_t ia1 = v3_dp4a_s8(p1_a0, xa.x, 0);
                        ia1 = v3_dp4a_s8(p1_a1, xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), cs1_a, acc1);

                        const uint32_t p1_bl = v3_funnelshift_r(p1_bw0, c1_hi, b_off);
                        const uint32_t p1_b0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(p1_bl, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(p1_bl, idx_bits)]);
                        const uint32_t p1_b1 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(p1_bl, idx_bits)], pair_smem[c1_hi >> shift_q6]);
                        int32_t ib1 = v3_dp4a_s8(p1_b0, xb.x, 0);
                        ib1 = v3_dp4a_s8(p1_b1, xb.y, ib1);
                        acc1 = fmaf(static_cast<float>(ib1), cs1_b, acc1);

                        c0_lo = n0_lo; c0_hi = n0_hi;
                        c1_lo = n1_lo; c1_hi = n1_hi;
                        cs0_a = ns0_a; cs0_b = ns0_b;
                        cs1_a = ns1_a; cs1_b = ns1_b;
                        ptr0 += 64;
                        ptr1 += 64;
                        sc0 += 2;
                        sc1 += 2;
                        xsc_ptr += 2;
                        xm += 2 * SUBSPACE_U2;
                    }
                }
                for (; g < n_groups; ++g) {
                    const uint32_t wa0 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + lane) : 0u;
                    const uint32_t wa1 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr1 + lane) : 0u;
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    if constexpr (BITS == 2) {
                        const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, wa0, prev_in_tile);
                        const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, wa1, prev_in_tile);
                        if (half_id == 0) {
                            const uint4 xq = v3_ldg_act_u4(xm_u4);
                            const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                            const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                            const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                            const int32_t ia0 = v3_b2_pair_dot16<L_DEPTH>(
                                p0_prev, wa0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc0 = fmaf(static_cast<float>(ia0), s0, acc0);
                            const int32_t ia1 = v3_b2_pair_dot16<L_DEPTH>(
                                p1_prev, wa1, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                            acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        }
                        xm_u4 += SUBSPACE_U4;
                    } else if constexpr (BITS == 4) {
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint32_t al0 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, prev_lane), wa0, b_off);
                        int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al0, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al0, idx_bits)]), xa.x, 0);
                        ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al0, idx_bits)], pair_smem[wa0 >> shift_q6]), xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                        const uint32_t al1 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, prev_lane), wa1, b_off);
                        int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al1, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al1, idx_bits)]), xa.x, 0);
                        ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al1, idx_bits)], pair_smem[wa1 >> shift_q6]), xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        xm += SUBSPACE_U2;
                    } else {
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, w0_idx), __shfl_sync(0xFFFFFFFFu, wa0, w1_idx), b_off);
                        int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w0a, idx_bits)]), xa.x, 0);
                        ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w0a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w0a, idx_bits)]), xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                        const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, w0_idx), __shfl_sync(0xFFFFFFFFu, wa1, w1_idx), b_off);
                        int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(w1a, idx_bits)]), xa.x, 0);
                        ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(w1a, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(w1a, idx_bits)]), xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                        xm += SUBSPACE_U2;
                    }
                    ptr0 += WORDS_PER_TILE;
                    ptr1 += WORDS_PER_TILE;
                    sc0 += 1;
                    sc1 += 1;
                    xsc_ptr += 1;
                }

                if constexpr (BITS == 2) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                    #pragma unroll
                    for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                    }
                } else {
                    #pragma unroll
                    for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
                        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                    }
                }
                if (is_row_leader) {
                    if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                    const int r0 = p0 * TILE_ROWS + out_rr;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + out_rr;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL==1 or odd tail)
        const int64_t p0_tile_base = static_cast<int64_t>(p0) * n_groups;
        const uint32_t* __restrict__ ptr = packed_u32 + p0_tile_base * WORDS_PER_TILE;
        int64_t sc_idx = p0_tile_base;
        const float* xsc_ptr = x_scales_gmem;
        const uint2* xm = x_u2_base;
        const uint4* xm_u4 = x_u4_base;

        float acc0 = 0.0f;
        int g = 0;

        if constexpr (BITS == 3) {
            if (g + 3 < n_groups) {
                uint32_t cur_w0 = v3_ldg_weight_u32(ptr + lane);
                uint32_t cur_w1 = v3_ldg_weight_u32(ptr + 32 + lane);
                uint32_t cur_w2 = v3_ldg_weight_u32(ptr + 64 + lane);
                if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                float cur_s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 0) * (v3_ldg_act_f32(xsc_ptr + 0) * w_scale_mul);
                float cur_s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 1) * (v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul);
                float cur_s2 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 2) * (v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul);
                float cur_s3 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 3) * (v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul);

                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint32_t nxt_w0 = 0u, nxt_w1 = 0u, nxt_w2 = 0u;
                    float nxt_s0 = 0.0f, nxt_s1 = 0.0f, nxt_s2 = 0.0f, nxt_s3 = 0.0f;
                    if (has_next) {
                        const uint32_t* ptr_n = ptr + 96;
                        nxt_w0 = v3_ldg_weight_u32(ptr_n + lane);
                        nxt_w1 = v3_ldg_weight_u32(ptr_n + 32 + lane);
                        nxt_w2 = v3_ldg_weight_u32(ptr_n + 64 + lane);
                        nxt_s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 4) * (v3_ldg_act_f32(xsc_ptr + 4) * w_scale_mul);
                        nxt_s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 5) * (v3_ldg_act_f32(xsc_ptr + 5) * w_scale_mul);
                        nxt_s2 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 6) * (v3_ldg_act_f32(xsc_ptr + 6) * w_scale_mul);
                        nxt_s3 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 7) * (v3_ldg_act_f32(xsc_ptr + 7) * w_scale_mul);
                    }

                    {
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, cur_w0, w0_idx);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, cur_w0, w1_idx);
                        const uint32_t win = v3_funnelshift_r(w0, w1, b_off);
                        const uint32_t a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(win, idx_bits)]);
                        const uint32_t a1 = v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(win, idx_bits)]);
                        int32_t ia = v3_dp4a_s8(a0, xa.x, 0);
                        ia = v3_dp4a_s8(a1, xa.y, ia);
                        acc0 = fmaf(static_cast<float>(ia), cur_s0, acc0);
                    }
                    {
                        const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                        const uint32_t b0_l = __shfl_sync(0xFFFFFFFFu, cur_w0, t1_0 & 31);
                        const uint32_t b0_h = __shfl_sync(0xFFFFFFFFu, cur_w1, t1_0 & 31);
                        const uint32_t w0 = (t1_0 < 32) ? b0_l : b0_h;
                        const uint32_t b1_l = __shfl_sync(0xFFFFFFFFu, cur_w0, t1_1 & 31);
                        const uint32_t b1_h = __shfl_sync(0xFFFFFFFFu, cur_w1, t1_1 & 31);
                        const uint32_t w1 = (t1_1 < 32) ? b1_l : b1_h;
                        const uint32_t win = v3_funnelshift_r(w0, w1, b_off);
                        const uint32_t a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(win, idx_bits)]);
                        const uint32_t a1 = v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(win, idx_bits)]);
                        int32_t ib = v3_dp4a_s8(a0, xb.x, 0);
                        ib = v3_dp4a_s8(a1, xb.y, ib);
                        acc0 = fmaf(static_cast<float>(ib), cur_s1, acc0);
                    }
                    {
                        const uint2 xc = v3_ldg_act_u2(&xm[2 * SUBSPACE_U2]);
                        const uint32_t c0_l = __shfl_sync(0xFFFFFFFFu, cur_w1, t2_0 & 31);
                        const uint32_t c0_h = __shfl_sync(0xFFFFFFFFu, cur_w2, t2_0 & 31);
                        const uint32_t w0 = (t2_0 < 32) ? c0_l : c0_h;
                        const uint32_t c1_l = __shfl_sync(0xFFFFFFFFu, cur_w1, t2_1 & 31);
                        const uint32_t c1_h = __shfl_sync(0xFFFFFFFFu, cur_w2, t2_1 & 31);
                        const uint32_t w1 = (t2_1 < 32) ? c1_l : c1_h;
                        const uint32_t win = v3_funnelshift_r(w0, w1, b_off);
                        const uint32_t a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(win, idx_bits)]);
                        const uint32_t a1 = v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(win, idx_bits)]);
                        int32_t ic = v3_dp4a_s8(a0, xc.x, 0);
                        ic = v3_dp4a_s8(a1, xc.y, ic);
                        acc0 = fmaf(static_cast<float>(ic), cur_s2, acc0);
                    }
                    {
                        const uint2 xd = v3_ldg_act_u2(&xm[3 * SUBSPACE_U2]);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, cur_w2, t3_0);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, cur_w2, t3_1);
                        const uint32_t win = v3_funnelshift_r(w0, w1, b_off);
                        const uint32_t a0 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(win, idx_bits)]);
                        const uint32_t a1 = v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(win, idx_bits)]);
                        int32_t id = v3_dp4a_s8(a0, xd.x, 0);
                        id = v3_dp4a_s8(a1, xd.y, id);
                        acc0 = fmaf(static_cast<float>(id), cur_s3, acc0);
                    }

                    cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2;
                    cur_s0 = nxt_s0; cur_s1 = nxt_s1; cur_s2 = nxt_s2; cur_s3 = nxt_s3;
                    ptr += 96;
                    sc_idx += 4;
                    xsc_ptr += 4;
                    xm += 4 * SUBSPACE_U2;
                }
            }
        } else if constexpr (BITS == 2) {
            if (g + 1 < n_groups) {
                uint32_t cur_lo = v3_ldg_weight_u32(ptr + lane);
                if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
                float cur_s = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + half_id) *
                              (v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul);

                for (; g + 1 < n_groups; g += 2) {
                    const bool has_next = (g + 3 < n_groups);
                    uint32_t nxt_lo = 0u;
                    float nxt_s = 0.0f;
                    if (has_next) {
                        nxt_lo = v3_ldg_weight_u32(ptr + 32 + lane);
                        nxt_s = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 2 + half_id) *
                                (v3_ldg_act_f32(xsc_ptr + 2 + half_id) * w_scale_mul);
                    }
                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const uint32_t prev_w = __shfl_sync(0xFFFFFFFFu, cur_lo, prev_in_tile);
                    const int32_t ia = v3_b2_pair_dot16<L_DEPTH>(
                        prev_w, cur_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                    acc0 = fmaf(static_cast<float>(ia), cur_s, acc0);

                    cur_lo = nxt_lo;
                    cur_s = nxt_s;
                    ptr += 32;
                    sc_idx += 2;
                    xsc_ptr += 2;
                    xm_u4 += 2 * SUBSPACE_U4;
                }
            }
        } else if (g + 1 < n_groups) {
            uint32_t cur_lo = v3_ldg_weight_u32(ptr + lane);
            uint32_t cur_hi = v3_ldg_weight_u32(ptr + 32 + lane);
            if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
            float cur_s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx) * (v3_ldg_act_f32(xsc_ptr) * w_scale_mul);
            float cur_s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 1) * (v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul);

            for (; g + 1 < n_groups; g += 2) {
                const bool has_next = (g + 3 < n_groups);
                uint32_t nxt_lo = 0u, nxt_hi = 0u;
                float nxt_s0 = 0.0f, nxt_s1 = 0.0f;
                if (has_next) {
                    const uint32_t* ptr_n = ptr + 64;
                    nxt_lo = v3_ldg_weight_u32(ptr_n + lane);
                    nxt_hi = v3_ldg_weight_u32(ptr_n + 32 + lane);
                    nxt_s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 2) * (v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul);
                    nxt_s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx + 3) * (v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul);
                }

                const uint2 xa = v3_ldg_act_u2(&xm[0]);
                const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                const uint32_t a_w0 = __shfl_sync(0xFFFFFFFFu, cur_lo, prev_lane);
                const uint32_t b_w0 = __shfl_sync(0xFFFFFFFFu, cur_hi, prev_lane);
                const uint32_t al = v3_funnelshift_r(a_w0, cur_lo, b_off);
                const uint32_t a0123 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al, idx_bits)]);
                const uint32_t a4567 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al, idx_bits)], pair_smem[cur_lo >> shift_q6]);
                const uint32_t bl = v3_funnelshift_r(b_w0, cur_hi, b_off);
                const uint32_t b0123 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(bl, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(bl, idx_bits)]);
                const uint32_t b4567 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(bl, idx_bits)], pair_smem[cur_hi >> shift_q6]);

                int32_t ia = v3_dp4a_s8(a0123, xa.x, 0);
                ia = v3_dp4a_s8(a4567, xa.y, ia);
                acc0 = fmaf(static_cast<float>(ia), cur_s0, acc0);

                int32_t ib = v3_dp4a_s8(b0123, xb.x, 0);
                ib = v3_dp4a_s8(b4567, xb.y, ib);
                acc0 = fmaf(static_cast<float>(ib), cur_s1, acc0);

                cur_lo = nxt_lo;
                cur_hi = nxt_hi;
                cur_s0 = nxt_s0;
                cur_s1 = nxt_s1;
                ptr += 64;
                sc_idx += 2;
                xsc_ptr += 2;
                xm += 2 * SUBSPACE_U2;
            }
        }

        for (; g < n_groups; ++g) {
            const uint32_t wa = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr + lane) : 0u;
            if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
            if constexpr (BITS == 2) {
                const uint32_t prev_w = __shfl_sync(0xFFFFFFFFu, wa, prev_in_tile);
                if (half_id == 0) {
                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const float scale0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx) *
                                         (v3_ldg_act_f32(xsc_ptr) * w_scale_mul);
                    const int32_t ia = v3_b2_pair_dot16<L_DEPTH>(
                        prev_w, wa, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                    acc0 = fmaf(static_cast<float>(ia), scale0, acc0);
                }
                xm_u4 += SUBSPACE_U4;
            } else {
                const uint32_t a_w0 = (BITS == 4)
                    ? __shfl_sync(0xFFFFFFFFu, wa, prev_lane)
                    : __shfl_sync(0xFFFFFFFFu, wa, w0_idx);
                const uint32_t a_w1 = (BITS == 4) ? wa : __shfl_sync(0xFFFFFFFFu, wa, w1_idx);
                const float scale0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc_idx) * (v3_ldg_act_f32(xsc_ptr) * w_scale_mul);
                const uint2 xa = v3_ldg_act_u2(&xm[0]);
                uint32_t a0123, a4567;
                if constexpr (BITS == 3) {
                    const uint32_t win = v3_funnelshift_r(a_w0, a_w1, b_off);
                    a0123 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<6, L_DEPTH, BITS>(win, idx_bits)]);
                    a4567 = v3_pack_u16_pair(pair_smem[v3_bfe<12, L_DEPTH, BITS>(win, idx_bits)], pair_smem[v3_bfe<18, L_DEPTH, BITS>(win, idx_bits)]);
                } else {
                    const uint32_t al = v3_funnelshift_r(a_w0, a_w1, b_off);
                    a0123 = v3_pack_u16_pair(pair_smem[v3_bfe<0, L_DEPTH, BITS>(al, idx_bits)], pair_smem[v3_bfe<8, L_DEPTH, BITS>(al, idx_bits)]);
                    a4567 = v3_pack_u16_pair(pair_smem[v3_bfe<16, L_DEPTH, BITS>(al, idx_bits)], pair_smem[a_w1 >> shift_q6]);
                }
                int32_t ia = v3_dp4a_s8(a0123, xa.x, 0);
                ia = v3_dp4a_s8(a4567, xa.y, ia);
                acc0 = fmaf(static_cast<float>(ia), scale0, acc0);
                xm += SUBSPACE_U2;
            }
            ptr += WORDS_PER_TILE;
            sc_idx += 1;
            xsc_ptr += 1;
        }

        if constexpr (BITS == 2) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            #pragma unroll
            for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
        } else {
            #pragma unroll
            for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
        }
        if (is_row_leader) {
            if (!pdl_synced) { v3_pdl_wait_dependents(); pdl_synced = true; }
            const int out_row0 = p0 * TILE_ROWS + out_rr;
            if (out_row0 < out_features) {
                float tot = acc0;
                if (residual_ptr != nullptr) {
                    tot += v3_load_typed(residual_ptr, out_row0, res_dtype_code);
                }
                v3_store_typed(y_out, out_row0, tot, out_dtype_code);
            }
        }
    }
    v3_pdl_trigger_launch_completion();
}

// 4-tile LDG.128 pure-ALU IH4-DP4A compute helpers (32 weights/lane = 512 B/warp per LDG).
// When x_bias_ptr != nullptr, loads cached x_bias[blk] = -255 * sum_64(x_i8) instead of
// recomputing 8 dp4a + multiply per row-pair; falls back to inline dp4a when nullptr.
template <int L_DEPTH, bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b4_alu_step_u4_row2(
    uint4 c0,
    uint4 c1,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int prev_in_tile4,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = 0;
    if (x_bias_ptr == nullptr) {
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    }

    const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.w, prev_in_tile4);
    int32_t ia0 = v3_b4_alu_dot8<L_DEPTH>(
        prev0, c0.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.x, c0.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, c1.w, prev_in_tile4);
    int32_t ia1 = v3_b4_alu_dot8<L_DEPTH>(
        prev1, c1.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        c1.x, c1.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);

    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.y, c0.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.z, c0.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        c1.y, c1.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);
    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        c1.z, c1.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

// Tail helper for single tile (called inside tile_id == 0 with pre-shuffled prev0, prev1).
template <int L_DEPTH, bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b4_alu_tail_u4_row2(
    uint4 w0,
    uint4 w1,
    uint32_t prev0,
    uint32_t prev1,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = 0;
    if (x_bias_ptr == nullptr) {
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    }

    int32_t ia0 = v3_b4_alu_dot8<L_DEPTH>(
        prev0, w0.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.x, w0.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    int32_t ia1 = v3_b4_alu_dot8<L_DEPTH>(
        prev1, w1.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        w1.x, w1.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);

    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
        }
    } else {
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.y, w0.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.z, w0.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        w1.y, w1.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);
    ia1 = v3_b4_alu_dot8<L_DEPTH>(
        w1.z, w1.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia1);

    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

template <int L_DEPTH, bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b4_alu_step_u4_row1(
    uint4 c0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int prev_in_tile4,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = 0;
    if (x_bias_ptr == nullptr) {
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    }

    const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.w, prev_in_tile4);
    int32_t ia0 = v3_b4_alu_dot8<L_DEPTH>(
        prev0, c0.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.x, c0.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.y, c0.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        c0.z, c0.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

template <int L_DEPTH, bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b4_alu_tail_u4_row1(
    uint4 w0,
    uint32_t prev0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = 0;
    if (x_bias_ptr == nullptr) {
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    }

    int32_t ia0 = v3_b4_alu_dot8<L_DEPTH>(
        prev0, w0.x, xa.x, xa.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, 0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.x, w0.y, xa.z, xa.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
        }
    } else {
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.y, w0.z, xb.x, xb.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);
    ia0 = v3_b4_alu_dot8<L_DEPTH>(
        w0.z, w0.w, xb.z, xb.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, ia0);

    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

// Zero-SMEM pure-ALU IH4-DP4A 4-bit GEMV kernel:
//   - LDG.128 (v3_ldg_weight_na_u4) 4-tile warp layout: 8 lanes/tile, 32w/lane (512 B/warp per LDG).
//   - 1 __shfl_sync per 32 weights, zero-shift 0x40404040u + PRMT packing, 0 B LUT SMEM.
//   - Exact unbiased IH4-DP4A identity:
//       w_fp32 = (s - 510) * lut0_val,  b = (s + 2) >> 2 in [0, 255]
//       sum_i (4*b_i - 510) * x_i * lut0_val = (2 * sum_i b_i*x_i - 255 * sum_i x_i) * (2.0f * lut0_val).
//   - Clean tail handling when n_groups % 4 != 0; __launch_bounds__(128, 8) (<= 64 regs, STACK == 0).
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b4_alu_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;       // 8 for B=128, 4 for B=64
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 8;                       // 128 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;
    const uint32_t depth_bits = static_cast<uint32_t>(eff_depth);
    const int m_bits = eff_depth - 4;
    const uint32_t b_off = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~3;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
                ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
                : nullptr;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 3 < g_end) {
                uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c1 = v3_ldg_weight_na_u4(ptr1 + lane);
                v3_pdl_wait_dependents();

                #pragma unroll 1
                for (; g + 3 < g_end; g += 4) {
                    const bool has_next = (g + 7 < g_end);
                    uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0 = v3_ldg_weight_na_u4(ptr0 + 32 + lane);
                        n1 = v3_ldg_weight_na_u4(ptr1 + 32 + lane);
                    }

                    v3_b4_alu_step_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                        depth_bits, w_scale_mul, acc0, acc1, xbias_ptr, local);

                    c0 = n0; c1 = n1;
                    ptr0 += 32; ptr1 += 32;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < g_end; ++g) {
                const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
                const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.w, prev_in_tile4);
                if (tile_id == 0) {
                    v3_b4_alu_tail_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        w0, w1, prev0, prev1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0, acc1,
                        xbias_ptr, local);
                }
                ptr0 += 8; ptr1 += 8;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;
    bool pdl_synced = false;
    #pragma unroll 1
    for (int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
         p0 < total_blocks;
         p0 += stride_p) {
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
                const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const int32_t* xbias_ptr = x_bias_gmem;
                const uint4* xm_u4 = x_u4_base;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if (g + 3 < n_groups) {
                    uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
                    uint4 c1 = v3_ldg_weight_na_u4(ptr1 + lane);
                    if (!pdl_synced) {
                        v3_pdl_wait_dependents();
                        pdl_synced = true;
                    }

                    #pragma unroll 1
                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next) {
                            n0 = v3_ldg_weight_na_u4(ptr0 + 32 + lane);
                            n1 = v3_ldg_weight_na_u4(ptr1 + 32 + lane);
                        }

                        v3_b4_alu_step_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                            c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                            depth_bits, w_scale_mul, acc0, acc1, xbias_ptr, local);

                        c0 = n0; c1 = n1;
                        ptr0 += 32; ptr1 += 32;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                        xm_u4 += 4 * SUBSPACE_U4;
                    }
                } else if (!pdl_synced) {
                    v3_pdl_wait_dependents();
                    pdl_synced = true;
                }

                for (; g < n_groups; ++g) {
                    const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 w1 = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
                    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.w, prev_in_tile4);
                    if (tile_id == 0) {
                        v3_b4_alu_tail_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                            w0, w1, prev0, prev1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0, acc1,
                            xbias_ptr, local);
                    }
                    ptr0 += 8; ptr1 += 8;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                    xm_u4 += SUBSPACE_U4;
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
                if (is_row_leader) {
                    const int r0 = p0 * TILE_ROWS + rr_lane;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL == 1 or odd total_blocks tail)
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc0 = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    n0 = v3_ldg_weight_na_u4(ptr0 + 32 + lane);
                }

                v3_b4_alu_step_u4_row1<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                    c0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                    depth_bits, w_scale_mul, acc0, xbias_ptr, local);

                c0 = n0;
                ptr0 += 32;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
            if (tile_id == 0) {
                v3_b4_alu_tail_u4_row1<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                    w0, prev0, xm_u4, xsc_ptr, tile_scales, sc0,
                    ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0,
                    xbias_ptr, local);
            }
            ptr0 += 8;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

// Pure-ALU IH4-DP4A 3-bit GEMV helpers (L=10, 24 uint32 words = 6 uint4s = 96 B per tile):
//   - 4-tile warp layout: lanes 0..23 issue a single LDG.128 (384 B = 4 tiles).
//   - 4 __shfl_sync instructions route (prev_w, w0, w1, w2) to all 32 lanes (8 lanes/tile,
//     32 weights/lane) with ZERO extra shuffle for prev_w and ZERO LUT shared memory.
//   - Every 8-weight window fits inside a single 32-bit word (bits 0..30 for L=10).
__device__ __forceinline__ void v3_b3_alu_unpack_u4(
    uint4 raw,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t& prev_w,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2) {
    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, raw.x, src_x);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, raw.y, src_y);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, raw.z, src_z);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, raw.w, src_w);
    if (mod4 == 0) {
        prev_w = sw; w0 = sx; w1 = sy; w2 = sz;
    } else if (mod4 == 1) {
        prev_w = sz; w0 = sw; w1 = sx; w2 = sy;
    } else if (mod4 == 2) {
        prev_w = sy; w0 = sz; w1 = sw; w2 = sx;
    } else {
        prev_w = sx; w0 = sy; w1 = sz; w2 = sw;
    }
}

__device__ __forceinline__ int32_t v3_b3_alu_dot8_win(
    uint32_t win,
    uint32_t x0,
    uint32_t x1,
    uint32_t ih4_mult,
    int32_t acc) {
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_u32_c<3, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_u32_c<6, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_u32_c<9, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p01, p23), x0, acc);

    const uint32_t r4 = v3_dp4a_u8u8(v3_bfe_u32_c<12, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r5 = v3_dp4a_u8u8(v3_bfe_u32_c<15, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r6 = v3_dp4a_u8u8(v3_bfe_u32_c<18, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r7 = v3_dp4a_u8u8(v3_bfe_u32_c<21, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p45 = __byte_perm(r4, r5, 0x3251u);
    const uint32_t p67 = __byte_perm(r6, r7, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p45, p67), x1, acc);
    return acc;
}

__device__ __forceinline__ int32_t v3_b3_alu_dot32(
    uint32_t prev_w,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint4 xa,
    uint4 xb,
    uint32_t ih4_mult) {
    int32_t ia = v3_b3_alu_dot8_win(v3_funnelshift_r(prev_w, w0, 25u), xa.x, xa.y, ih4_mult, 0);
    ia = v3_b3_alu_dot8_win(v3_funnelshift_r(w0, w1, 17u), xa.z, xa.w, ih4_mult, ia);
    ia = v3_b3_alu_dot8_win(v3_funnelshift_r(w1, w2, 9u), xb.x, xb.y, ih4_mult, ia);
    ia = v3_b3_alu_dot8_win(w2 >> 1, xb.z, xb.w, ih4_mult, ia);
    return ia;
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b3_alu_step_u4_row2(
    uint4 c0,
    uint4 c1,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2;
    v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p0, w0_0, w0_1, w0_2);
    const int32_t ia0 = v3_b3_alu_dot32(p0, w0_0, w0_1, w0_2, xa, xb, ih4_mult);

    uint32_t p1, w1_0, w1_1, w1_2;
    v3_b3_alu_unpack_u4(c1, src_x, src_y, src_z, src_w, mod4, p1, w1_0, w1_1, w1_2);
    const int32_t ia1 = v3_b3_alu_dot32(p1, w1_0, w1_1, w1_2, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b3_alu_tail_u4_row2(
    uint4 c0,
    uint4 c1,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    uint32_t p0, w0_0, w0_1, w0_2;
    v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p0, w0_0, w0_1, w0_2);
    uint32_t p1, w1_0, w1_1, w1_2;
    v3_b3_alu_unpack_u4(c1, src_x, src_y, src_z, src_w, mod4, p1, w1_0, w1_1, w1_2);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local_lane & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }

        const int32_t ia0 = v3_b3_alu_dot32(p0, w0_0, w0_1, w0_2, xa, xb, ih4_mult);
        const int32_t ia1 = v3_b3_alu_dot32(p1, w1_0, w1_1, w1_2, xa, xb, ih4_mult);

        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
        acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
    }
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b3_alu_step_u4_row1(
    uint4 c0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local_lane & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2;
    v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p0, w0_0, w0_1, w0_2);
    const int32_t ia0 = v3_b3_alu_dot32(p0, w0_0, w0_1, w0_2, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b3_alu_tail_u4_row1(
    uint4 c0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr,
    int local_lane = 0) {
    uint32_t p0, w0_0, w0_1, w0_2;
    v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p0, w0_0, w0_1, w0_2);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local_lane & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }

        const int32_t ia0 = v3_b3_alu_dot32(p0, w0_0, w0_1, w0_2, xa, xb, ih4_mult);

        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    }
}

// High-occupancy zero-SMEM pure-ALU IH4-DP4A 3-bit GEMV kernel (__launch_bounds__(128, 8)):
//   - Eliminates 16 KB pair_smem -> 8 CTAs/SM (2x occupancy vs 4 CTAs/SM on sm_120a).
//   - Vectorized LDG.128 weight loads (6 uint4s/tile, 24 uint4s per 4-tile step).
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b3_alu_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;       // 8 for B=128, 4 for B=64
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 6;                       // 96 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int mod4 = local & 3;
    const int tb = tile_id * 6;
    const int src_x = tb + ((local * 3 + 2) >> 2);
    const int src_y = tb + ((local * 3 + 1) >> 2);
    const int src_z = tb + ((local * 3) >> 2);
    const int src_w = tb + ((local == 0) ? 5 : (((local * 3) - 1) >> 2));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + tile_id * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~3;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
                ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
                : nullptr;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 3 < g_end) {
                uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1 = (lane < 24) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_pdl_wait_dependents();

                for (; g + 3 < g_end; g += 4) {
                    const bool has_next = (g + 7 < g_end);
                    uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next && lane < 24) {
                        n0 = v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                        n1 = v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                    }

                    v3_b3_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_x, src_y, src_z, src_w, mod4,
                        ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);

                    c0 = n0; c1 = n1;
                    ptr0 += 24; ptr1 += 24;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < g_end; ++g) {
                const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 6) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b3_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, src_x, src_y, src_z, src_w, mod4,
                    ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);
                ptr0 += 6; ptr1 += 6;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;
    bool pdl_synced = false;
    for (int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
         p0 < total_blocks;
         p0 += stride_p) {
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
                const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const int32_t* xbias_ptr = x_bias_gmem;
                const uint4* xm_u4 = x_u4_base;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if (g + 3 < n_groups) {
                    uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 c1 = (lane < 24) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    if (!pdl_synced) {
                        v3_pdl_wait_dependents();
                        pdl_synced = true;
                    }

                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next && lane < 24) {
                            n0 = v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                            n1 = v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                        }

                        v3_b3_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                            c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, src_x, src_y, src_z, src_w, mod4,
                            ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);

                        c0 = n0; c1 = n1;
                        ptr0 += 24; ptr1 += 24;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                        xm_u4 += 4 * SUBSPACE_U4;
                    }
                } else if (!pdl_synced) {
                    v3_pdl_wait_dependents();
                    pdl_synced = true;
                }

                for (; g < n_groups; ++g) {
                    const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 w1 = (lane < 6) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    v3_b3_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_x, src_y, src_z, src_w, mod4,
                        ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);
                    ptr0 += 6; ptr1 += 6;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                    xm_u4 += SUBSPACE_U4;
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
                if (is_row_leader) {
                    const int r0 = p0 * TILE_ROWS + rr_lane;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL == 1 or odd total_blocks tail)
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc0 = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0 = (has_next && lane < 24)
                    ? v3_ldg_weight_na_u4(ptr0 + 24 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                v3_b3_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    c0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, src_x, src_y, src_z, src_w, mod4,
                    ih4_mult, w_scale_mul, acc0, xbias_ptr, local);
                c0 = n0;
                ptr0 += 24;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            v3_b3_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                w0, xm_u4, xsc_ptr, tile_scales, sc0,
                tile_id, src_x, src_y, src_z, src_w, mod4,
                ih4_mult, w_scale_mul, acc0, xbias_ptr, local);
            ptr0 += 6;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

// Batched M=2..8 pure-ALU IH4-DP4A helpers and kernels (3-bit and 4-bit):
// Loads each packed trellis weight tile from HBM once, decodes 8-element uint8 weight
// vectors once via the exact IH4 ALU identity, and executes M_BATCH dp4a instructions
// across x_i8[r * padded_in + ...] (r = 0..M_BATCH-1, clamped to m_rows - 1).
template <int L_DEPTH>
__device__ __forceinline__ void v3_b4_alu_decode8(
    uint32_t prev_w,
    uint32_t cur_w,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    uint32_t& w_lo,
    uint32_t& w_hi) {
    const uint32_t win = v3_funnelshift_r(prev_w, cur_w, b_off);
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_state<0, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_state<4, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_state<8, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_state<12, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    w_lo = v3_pack_u16_in_u32_pair(p01, p23);

    const uint32_t r4 = v3_dp4a_u8u8(v3_bfe_state<16, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r5 = v3_dp4a_u8u8(v3_bfe_state<20, L_DEPTH>(win, depth_bits) * ih4_mult, 0x40404040u, 128u);
    uint32_t q6;
    if constexpr (L_DEPTH > 0) {
        q6 = v3_bfe_u32_c<24 - (L_DEPTH - 4), L_DEPTH>(cur_w);
    } else {
        q6 = v3_bfe_u32_var(cur_w, shift_q6, depth_bits);
    }
    const uint32_t r6 = v3_dp4a_u8u8(q6 * ih4_mult, 0x40404040u, 128u);
    const uint32_t r7 = v3_dp4a_u8u8((cur_w >> shift_q7) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p45 = __byte_perm(r4, r5, 0x3251u);
    const uint32_t p67 = __byte_perm(r6, r7, 0x3251u);
    w_hi = v3_pack_u16_in_u32_pair(p45, p67);
}

__device__ __forceinline__ void v3_b3_alu_decode8_win(
    uint32_t win,
    uint32_t ih4_mult,
    uint32_t& w_lo,
    uint32_t& w_hi) {
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_u32_c<3, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_u32_c<6, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_u32_c<9, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    w_lo = v3_pack_u16_in_u32_pair(p01, p23);

    const uint32_t r4 = v3_dp4a_u8u8(v3_bfe_u32_c<12, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r5 = v3_dp4a_u8u8(v3_bfe_u32_c<15, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r6 = v3_dp4a_u8u8(v3_bfe_u32_c<18, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r7 = v3_dp4a_u8u8(v3_bfe_u32_c<21, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p45 = __byte_perm(r4, r5, 0x3251u);
    const uint32_t p67 = __byte_perm(r6, r7, 0x3251u);
    w_hi = v3_pack_u16_in_u32_pair(p45, p67);
}

template <int L_DEPTH, bool SCALES_FP16, int M_BATCH, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b4_alu_batched_step(
    uint4 c0,
    uint32_t prev0,
    const uint4* xm_u4,
    int64_t x_row_u4,
    const float* xsc_ptr,
    int n_groups,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int m_rows,
    uint32_t ih4_mult,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    float w_scale_mul,
    float (&acc)[M_BATCH],
    const int32_t* x_bias_ptr,
    int64_t x_bias_row_stride,
    int local_lane) {
    uint32_t w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    v3_b4_alu_decode8<L_DEPTH>(
        prev0, c0.x, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w0_lo, w0_hi);
    v3_b4_alu_decode8<L_DEPTH>(
        c0.x, c0.y, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w1_lo, w1_hi);
    v3_b4_alu_decode8<L_DEPTH>(
        c0.y, c0.z, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w2_lo, w2_hi);
    v3_b4_alu_decode8<L_DEPTH>(
        c0.z, c0.w, ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w3_lo, w3_hi);

    const float ws = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * w_scale_mul;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;

    if (x_bias_ptr != nullptr) {
        const int bias_tile_off = tile_id * BLOCKS64_PER_GROUP + blk_in_group;
        const bool load_bias = ((local_lane & 1) == 0);
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r >= m_rows) break;
            const int64_t r_off = static_cast<int64_t>(r) * x_row_u4;
            const uint4 xa = v3_ldg_act_u4(&xm_u4[r_off]);
            int32_t acc_i = v3_dp4a_u8s8(w0_lo, xa.x, 0);
            acc_i = v3_dp4a_u8s8(w0_hi, xa.y, acc_i);
            acc_i = v3_dp4a_u8s8(w1_lo, xa.z, acc_i);
            acc_i = v3_dp4a_u8s8(w1_hi, xa.w, acc_i);
            const uint4 xb = v3_ldg_act_u4(&xm_u4[r_off + 1]);
            acc_i = v3_dp4a_u8s8(w2_lo, xb.x, acc_i);
            acc_i = v3_dp4a_u8s8(w2_hi, xb.y, acc_i);
            acc_i = v3_dp4a_u8s8(w3_lo, xb.z, acc_i);
            acc_i = v3_dp4a_u8s8(w3_hi, xb.w, acc_i);
            const int32_t x_bias_r = load_bias
                ? v3_ldg_act_i32(
                      x_bias_ptr + static_cast<int64_t>(r) * x_bias_row_stride + bias_tile_off)
                : 0;
            const float s_r = ws * v3_ldg_act_f32(xsc_ptr + static_cast<int64_t>(r) * n_groups + tile_id);
            acc[r] = fmaf(static_cast<float>((acc_i << 1) + x_bias_r), s_r, acc[r]);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r >= m_rows) break;
            const int64_t r_off = static_cast<int64_t>(r) * x_row_u4;
            const uint4 xa = v3_ldg_act_u4(&xm_u4[r_off]);
            int32_t acc_i = v3_dp4a_u8s8(w0_lo, xa.x, 0);
            int32_t xs_i = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            acc_i = v3_dp4a_u8s8(w0_hi, xa.y, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.y, xs_i);
            acc_i = v3_dp4a_u8s8(w1_lo, xa.z, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.z, xs_i);
            acc_i = v3_dp4a_u8s8(w1_hi, xa.w, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.w, xs_i);
            const uint4 xb = v3_ldg_act_u4(&xm_u4[r_off + 1]);
            acc_i = v3_dp4a_u8s8(w2_lo, xb.x, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.x, xs_i);
            acc_i = v3_dp4a_u8s8(w2_hi, xb.y, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.y, xs_i);
            acc_i = v3_dp4a_u8s8(w3_lo, xb.z, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.z, xs_i);
            acc_i = v3_dp4a_u8s8(w3_hi, xb.w, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.w, xs_i);
            const float s_r = ws * v3_ldg_act_f32(xsc_ptr + static_cast<int64_t>(r) * n_groups + tile_id);
            acc[r] = fmaf(static_cast<float>((acc_i << 1) - 255 * xs_i), s_r, acc[r]);
        }
    }
}

template <bool SCALES_FP16, int M_BATCH, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b3_alu_batched_step(
    uint32_t p0,
    uint32_t w0_0,
    uint32_t w0_1,
    uint32_t w0_2,
    const uint4* xm_u4,
    int64_t x_row_u4,
    const float* xsc_ptr,
    int n_groups,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int m_rows,
    uint32_t ih4_mult,
    float w_scale_mul,
    float (&acc)[M_BATCH],
    const int32_t* x_bias_ptr,
    int64_t x_bias_row_stride,
    int local_lane) {
    uint32_t w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    v3_b3_alu_decode8_win(v3_funnelshift_r(p0, w0_0, 25u), ih4_mult, w0_lo, w0_hi);
    v3_b3_alu_decode8_win(v3_funnelshift_r(w0_0, w0_1, 17u), ih4_mult, w1_lo, w1_hi);
    v3_b3_alu_decode8_win(v3_funnelshift_r(w0_1, w0_2, 9u), ih4_mult, w2_lo, w2_hi);
    v3_b3_alu_decode8_win(w0_2 >> 1, ih4_mult, w3_lo, w3_hi);

    const float ws = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * w_scale_mul;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    const int blk_in_group = (local_lane & (LANES_PER_ROW_32 - 1)) >> 1;

    if (x_bias_ptr != nullptr) {
        const int bias_tile_off = tile_id * BLOCKS64_PER_GROUP + blk_in_group;
        const bool load_bias = ((local_lane & 1) == 0);
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r >= m_rows) break;
            const int64_t r_off = static_cast<int64_t>(r) * x_row_u4;
            const uint4 xa = v3_ldg_act_u4(&xm_u4[r_off]);
            int32_t acc_i = v3_dp4a_u8s8(w0_lo, xa.x, 0);
            acc_i = v3_dp4a_u8s8(w0_hi, xa.y, acc_i);
            acc_i = v3_dp4a_u8s8(w1_lo, xa.z, acc_i);
            acc_i = v3_dp4a_u8s8(w1_hi, xa.w, acc_i);
            const uint4 xb = v3_ldg_act_u4(&xm_u4[r_off + 1]);
            acc_i = v3_dp4a_u8s8(w2_lo, xb.x, acc_i);
            acc_i = v3_dp4a_u8s8(w2_hi, xb.y, acc_i);
            acc_i = v3_dp4a_u8s8(w3_lo, xb.z, acc_i);
            acc_i = v3_dp4a_u8s8(w3_hi, xb.w, acc_i);
            const int32_t x_bias_r = load_bias
                ? v3_ldg_act_i32(
                      x_bias_ptr + static_cast<int64_t>(r) * x_bias_row_stride + bias_tile_off)
                : 0;
            const float s_r = ws * v3_ldg_act_f32(xsc_ptr + static_cast<int64_t>(r) * n_groups + tile_id);
            acc[r] = fmaf(static_cast<float>((acc_i << 1) + x_bias_r), s_r, acc[r]);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r >= m_rows) break;
            const int64_t r_off = static_cast<int64_t>(r) * x_row_u4;
            const uint4 xa = v3_ldg_act_u4(&xm_u4[r_off]);
            int32_t acc_i = v3_dp4a_u8s8(w0_lo, xa.x, 0);
            int32_t xs_i = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            acc_i = v3_dp4a_u8s8(w0_hi, xa.y, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.y, xs_i);
            acc_i = v3_dp4a_u8s8(w1_lo, xa.z, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.z, xs_i);
            acc_i = v3_dp4a_u8s8(w1_hi, xa.w, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xa.w, xs_i);
            const uint4 xb = v3_ldg_act_u4(&xm_u4[r_off + 1]);
            acc_i = v3_dp4a_u8s8(w2_lo, xb.x, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.x, xs_i);
            acc_i = v3_dp4a_u8s8(w2_hi, xb.y, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.y, xs_i);
            acc_i = v3_dp4a_u8s8(w3_lo, xb.z, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.z, xs_i);
            acc_i = v3_dp4a_u8s8(w3_hi, xb.w, acc_i);
            xs_i = v3_dp4a_u8s8(0x01010101u, xb.w, xs_i);
            const float s_r = ws * v3_ldg_act_f32(xsc_ptr + static_cast<int64_t>(r) * n_groups + tile_id);
            acc[r] = fmaf(static_cast<float>((acc_i << 1) - 255 * xs_i), s_r, acc[r]);
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, (M_BATCH <= 4) ? 8 : 4)
trellis_gemv_v3_i8_b4_alu_batched_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 8;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int64_t x_row_u4 = static_cast<int64_t>(padded_in) >> 4;
    const int64_t x_bias_row_stride = static_cast<int64_t>(n_groups) * BLOCKS64_PER_GROUP;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;
    const uint32_t depth_bits = static_cast<uint32_t>(eff_depth);
    const int m_bits = eff_depth - 4;
    const uint32_t b_off = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int p0 = static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
         p0 < total_blocks;
         p0 += stride_p) {
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc[M_BATCH];
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) acc[r] = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0 = has_next ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.w, prev_in_tile4);
                v3_b4_alu_batched_step<L_DEPTH, SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    c0, prev0, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    tile_id, m_rows, ih4_mult, b_off, shift_q6, shift_q7, depth_bits,
                    w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
                c0 = n0;
                ptr0 += 32;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
            if (tile_id == 0) {
                v3_b4_alu_batched_step<L_DEPTH, SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    w0, prev0, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    0, m_rows, ih4_mult, b_off, shift_q6, shift_q7, depth_bits,
                    w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
            }
            ptr0 += 8;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], offset);
            }
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                #pragma unroll
                for (int r = 0; r < M_BATCH; ++r) {
                    if (r < m_rows) {
                        float tot = acc[r];
                        if (svh != nullptr) tot *= svh_val;
                        const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                        if (residual_ptr != nullptr) {
                            tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                    }
                }
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, (M_BATCH <= 4) ? 8 : 4)
trellis_gemv_v3_i8_b3_alu_batched_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 6;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int64_t x_row_u4 = static_cast<int64_t>(padded_in) >> 4;
    const int64_t x_bias_row_stride = static_cast<int64_t>(n_groups) * BLOCKS64_PER_GROUP;

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int mod4 = local & 3;
    const int tb = tile_id * 6;
    const int src_x = tb + ((local * 3 + 2) >> 2);
    const int src_y = tb + ((local * 3 + 1) >> 2);
    const int src_z = tb + ((local * 3) >> 2);
    const int src_w = tb + ((local == 0) ? 5 : (((local * 3) - 1) >> 2));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int p0 = static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
         p0 < total_blocks;
         p0 += stride_p) {
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc[M_BATCH];
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) acc[r] = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0 = (has_next && lane < 24)
                    ? v3_ldg_weight_na_u4(ptr0 + 24 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                uint32_t p_w, w0_0, w0_1, w0_2;
                v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p_w, w0_0, w0_1, w0_2);
                v3_b3_alu_batched_step<SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    p_w, w0_0, w0_1, w0_2, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    tile_id, m_rows, ih4_mult, w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
                c0 = n0;
                ptr0 += 24;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t p_w, w0_0, w0_1, w0_2;
            v3_b3_alu_unpack_u4(w0, src_x, src_y, src_z, src_w, mod4, p_w, w0_0, w0_1, w0_2);
            if (tile_id == 0) {
                v3_b3_alu_batched_step<SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    p_w, w0_0, w0_1, w0_2, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    0, m_rows, ih4_mult, w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
            }
            ptr0 += 6;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 16);
            acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], offset);
            }
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                #pragma unroll
                for (int r = 0; r < M_BATCH; ++r) {
                    if (r < m_rows) {
                        float tot = acc[r];
                        if (svh != nullptr) tot *= svh_val;
                        const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                        if (residual_ptr != nullptr) {
                            tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                    }
                }
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

// Pure-ALU IH4-DP4A 2-bit GEMV helpers (L=10, 16 uint32 words = 4 uint4s = 64 B per tile):
//   - 4-tile warp layout (8 lanes/tile, 32 weights/lane, 0 B LUT SMEM).
//   - For ROW_UNROLL == 2, lanes 0..15 load row 0 (16 uint4s = 256 B) and lanes 16..31 load
//     row 1 (16 uint4s = 256 B) in a single coalesced LDG.128 instruction.
//   - Every 16-weight block needs only one funnelshift_r(prev_w, cur_w, 24u) plus 4 direct
//     bitfield extracts from cur_w.
__device__ __forceinline__ void v3_b2_alu_unpack_u4(
    uint4 raw,
    int src_a,
    int src_w,
    int is_odd,
    uint32_t& prev_w,
    uint32_t& w0,
    uint32_t& w1) {
    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, raw.x, src_a);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, raw.y, src_a);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, raw.z, src_a);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, raw.w, src_w);
    if (is_odd == 0) {
        prev_w = sw; w0 = sx; w1 = sy;
    } else {
        prev_w = sy; w0 = sz; w1 = sw;
    }
}

__device__ __forceinline__ int32_t v3_b2_alu_dot16(
    uint32_t prev_w,
    uint32_t cur_w,
    uint4 xq,
    uint32_t ih4_mult,
    int32_t acc) {
    const uint32_t win = v3_funnelshift_r(prev_w, cur_w, 24u);

    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_u32_c<2, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_u32_c<4, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_u32_c<6, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p01, p23), xq.x, acc);

    const uint32_t r4 = v3_dp4a_u8u8(v3_bfe_u32_c<8, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r5 = v3_dp4a_u8u8(v3_bfe_u32_c<10, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r6 = v3_dp4a_u8u8(v3_bfe_u32_c<12, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r7 = v3_dp4a_u8u8(v3_bfe_u32_c<14, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p45 = __byte_perm(r4, r5, 0x3251u);
    const uint32_t p67 = __byte_perm(r6, r7, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p45, p67), xq.y, acc);

    const uint32_t r8 = v3_dp4a_u8u8(v3_bfe_u32_c<16, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r9 = v3_dp4a_u8u8(v3_bfe_u32_c<18, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r10 = v3_dp4a_u8u8(v3_bfe_u32_c<20, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r11 = v3_dp4a_u8u8(v3_bfe_u32_c<22, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p89 = __byte_perm(r8, r9, 0x3251u);
    const uint32_t p1011 = __byte_perm(r10, r11, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p89, p1011), xq.z, acc);

    const uint32_t r12 = v3_dp4a_u8u8(v3_bfe_u32_c<16, 10>(cur_w) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r13 = v3_dp4a_u8u8(v3_bfe_u32_c<18, 10>(cur_w) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r14 = v3_dp4a_u8u8(v3_bfe_u32_c<20, 10>(cur_w) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r15 = v3_dp4a_u8u8((cur_w >> 22) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p1213 = __byte_perm(r12, r13, 0x3251u);
    const uint32_t p1415 = __byte_perm(r14, r15, 0x3251u);
    acc = v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p1213, p1415), xq.w, acc);
    return acc;
}

__device__ __forceinline__ int32_t v3_b2_alu_dot32(
    uint32_t prev_w,
    uint32_t w0,
    uint32_t w1,
    uint4 xa,
    uint4 xb,
    uint32_t ih4_mult) {
    int32_t ia = v3_b2_alu_dot16(prev_w, w0, xa, ih4_mult, 0);
    ia = v3_b2_alu_dot16(w0, w1, xb, ih4_mult, ia);
    return ia;
}

template <bool SCALES_FP16>
__device__ __forceinline__ void v3_b2_alu_step_u4_row2(
    uint4 c01,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int src_a,
    int src_w,
    int is_odd,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
    const int32_t x_bias = -255 * x_sum;

    uint32_t p0, w0_0, w0_1;
    v3_b2_alu_unpack_u4(c01, src_a, src_w, is_odd, p0, w0_0, w0_1);
    const int32_t ia0 = v3_b2_alu_dot32(p0, w0_0, w0_1, xa, xb, ih4_mult);

    uint32_t p1, w1_0, w1_1;
    v3_b2_alu_unpack_u4(c01, src_a + 16, src_w + 16, is_odd, p1, w1_0, w1_1);
    const int32_t ia1 = v3_b2_alu_dot32(p1, w1_0, w1_1, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

template <bool SCALES_FP16>
__device__ __forceinline__ void v3_b2_alu_tail_u4_row2(
    uint4 c01,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int src_a,
    int src_w,
    int is_odd,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1) {
    uint32_t p0, w0_0, w0_1;
    v3_b2_alu_unpack_u4(c01, src_a, src_w, is_odd, p0, w0_0, w0_1);
    uint32_t p1, w1_0, w1_1;
    v3_b2_alu_unpack_u4(c01, src_a + 16, src_w + 16, is_odd, p1, w1_0, w1_1);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        const int32_t x_bias = -255 * x_sum;

        const int32_t ia0 = v3_b2_alu_dot32(p0, w0_0, w0_1, xa, xb, ih4_mult);
        const int32_t ia1 = v3_b2_alu_dot32(p1, w1_0, w1_1, xa, xb, ih4_mult);

        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
        acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
    }
}

template <bool SCALES_FP16>
__device__ __forceinline__ void v3_b2_alu_step_u4_row1(
    uint4 c0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int src_a,
    int src_w,
    int is_odd,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
    x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
    const int32_t x_bias = -255 * x_sum;

    uint32_t p0, w0_0, w0_1;
    v3_b2_alu_unpack_u4(c0, src_a, src_w, is_odd, p0, w0_0, w0_1);
    const int32_t ia0 = v3_b2_alu_dot32(p0, w0_0, w0_1, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

template <bool SCALES_FP16>
__device__ __forceinline__ void v3_b2_alu_tail_u4_row1(
    uint4 c0,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int src_a,
    int src_w,
    int is_odd,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0) {
    uint32_t p0, w0_0, w0_1;
    v3_b2_alu_unpack_u4(c0, src_a, src_w, is_odd, p0, w0_0, w0_1);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        const int32_t x_bias = -255 * x_sum;

        const int32_t ia0 = v3_b2_alu_dot32(p0, w0_0, w0_1, xa, xb, ih4_mult);

        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    }
}

// High-occupancy zero-SMEM pure-ALU IH4-DP4A 2-bit GEMV kernel (__launch_bounds__(128, 8)):
//   - Eliminates 8 KB pair_smem and uses vectorized LDG.128 weight loads (4 uint4s/tile).
//   - ROW_UNROLL == 2 packs both rows' 4-tile loads into a single 32-lane LDG.128.
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b2_alu_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int U4_PER_TILE = 4;  // 64 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int half_lane = lane & 15;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int is_odd = local & 1;
    const int tb = tile_id * 4;
    const int src_a = tb + (local >> 1);
    const int src_w = is_odd ? src_a : (tb + (((local >> 1) + 3) & 3));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + tile_id * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~3;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 3 < g_end) {
                const uint4* __restrict__ ptr01 = (lane < 16) ? (ptr0 + half_lane) : (ptr1 + half_lane);
                uint4 c01 = v3_ldg_weight_na_u4(ptr01);
                v3_pdl_wait_dependents();

                for (; g + 3 < g_end; g += 4) {
                    const bool has_next = (g + 7 < g_end);
                    const uint4 n01 = has_next
                        ? v3_ldg_weight_na_u4(ptr01 + 16)
                        : make_uint4(0u, 0u, 0u, 0u);

                    v3_b2_alu_step_u4_row2<SCALES_FP16>(
                        c01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_a, src_w, is_odd,
                        ih4_mult, w_scale_mul, acc0, acc1);

                    c01 = n01;
                    ptr01 += 16;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            if (g < g_end) {
                ptr0 = packed_u4 + sc0 * U4_PER_TILE;
                ptr1 = packed_u4 + sc1 * U4_PER_TILE;
                for (; g < g_end; ++g) {
                    const uint4 w01 = (lane < 4)
                        ? v3_ldg_weight_na_u4(ptr0 + lane)
                        : ((lane >= 16 && lane < 20)
                            ? v3_ldg_weight_na_u4(ptr1 + (lane - 16))
                            : make_uint4(0u, 0u, 0u, 0u));
                    v3_b2_alu_tail_u4_row2<SCALES_FP16>(
                        w01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_a, src_w, is_odd,
                        ih4_mult, w_scale_mul, acc0, acc1);
                    ptr0 += 4; ptr1 += 4;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    xm_u4 += SUBSPACE_U4;
                }
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;
    bool pdl_synced = false;
    for (int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
         p0 < total_blocks;
         p0 += stride_p) {
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
                const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const uint4* xm_u4 = x_u4_base;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if (g + 3 < n_groups) {
                    const uint4* __restrict__ ptr01 = (lane < 16) ? (ptr0 + half_lane) : (ptr1 + half_lane);
                    uint4 c01 = v3_ldg_weight_na_u4(ptr01);
                    if (!pdl_synced) {
                        v3_pdl_wait_dependents();
                        pdl_synced = true;
                    }

                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        const uint4 n01 = has_next
                            ? v3_ldg_weight_na_u4(ptr01 + 16)
                            : make_uint4(0u, 0u, 0u, 0u);

                        v3_b2_alu_step_u4_row2<SCALES_FP16>(
                            c01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, src_a, src_w, is_odd,
                            ih4_mult, w_scale_mul, acc0, acc1);

                        c01 = n01;
                        ptr01 += 16;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        xm_u4 += 4 * SUBSPACE_U4;
                    }
                } else if (!pdl_synced) {
                    v3_pdl_wait_dependents();
                    pdl_synced = true;
                }

                if (g < n_groups) {
                    ptr0 = packed_u4 + sc0 * U4_PER_TILE;
                    ptr1 = packed_u4 + sc1 * U4_PER_TILE;
                    for (; g < n_groups; ++g) {
                        const uint4 w01 = (lane < 4)
                            ? v3_ldg_weight_na_u4(ptr0 + lane)
                            : ((lane >= 16 && lane < 20)
                                ? v3_ldg_weight_na_u4(ptr1 + (lane - 16))
                                : make_uint4(0u, 0u, 0u, 0u));
                        v3_b2_alu_tail_u4_row2<SCALES_FP16>(
                            w01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, src_a, src_w, is_odd,
                            ih4_mult, w_scale_mul, acc0, acc1);
                        ptr0 += 4; ptr1 += 4;
                        sc0 += 1; sc1 += 1;
                        xsc_ptr += 1;
                        xm_u4 += SUBSPACE_U4;
                    }
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
                if (is_row_leader) {
                    const int r0 = p0 * TILE_ROWS + rr_lane;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL == 1 or odd total_blocks tail)
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc0 = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0 = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                const uint4 n0 = (has_next && lane < 16)
                    ? v3_ldg_weight_na_u4(ptr0 + 16 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                v3_b2_alu_step_u4_row1<SCALES_FP16>(
                    c0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, src_a, src_w, is_odd,
                    ih4_mult, w_scale_mul, acc0);
                c0 = n0;
                ptr0 += 16;
                sc0 += 4;
                xsc_ptr += 4;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 4) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            v3_b2_alu_tail_u4_row1<SCALES_FP16>(
                w0, xm_u4, xsc_ptr, tile_scales, sc0,
                tile_id, src_a, src_w, is_odd,
                ih4_mult, w_scale_mul, acc0);
            ptr0 += 4;
            sc0 += 1;
            xsc_ptr += 1;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

// Single-wave persistent Stream-K 4-bit b4_alu GEMV (CUDA-Graph and PDL safe, zero extra launch):
//   - Double-buffered static device scratch (2 alternating slots) covers up to 131,072 row-pairs
//     (262,144 rows at B=128 / 524,288 at B=64), preventing cross-launch scratch races under PDL.
//   - Each warp owns a contiguous range [u0, u1) of 4-group LDG.128 tile units across all row-pairs.
//   - Full row-pairs write directly to y_out with ZERO atomics; boundary row-pairs (at most 2/warp)
//     accumulate into g_v3_streamk_accum[slot] with self-resetting g_v3_streamk_count[slot].
static constexpr int V3_STREAMK_NUM_SLOTS = 2;
static constexpr int V3_STREAMK_MAX_PAIRS = 131072;
static __device__ float g_v3_streamk_accum[V3_STREAMK_NUM_SLOTS][V3_STREAMK_MAX_PAIRS * 8];
static __device__ int g_v3_streamk_count[V3_STREAMK_NUM_SLOTS][V3_STREAMK_MAX_PAIRS];

static inline bool v3_streamk_disabled() {
    static const bool disabled = []() {
        const char* env = std::getenv("MATE_DISABLE_STREAMK");
        return (env != nullptr && env[0] == '1');
    }();
    return disabled;
}

static inline bool v3_streamk_enabled(int eff_sm, int dev_major = 0) {
    if (v3_streamk_disabled()) {
        return false;
    }
    static const int env_override = []() -> int {
        const char* env = std::getenv("MATE_ENABLE_STREAMK");
        if (env == nullptr || env[0] == '\0') {
#if defined(MATE_ENABLE_STREAMK)
            return (MATE_ENABLE_STREAMK) ? 1 : 0;
#else
            return -1;
#endif
        }
        return (env[0] == '0') ? 0 : 1;
    }();
    if (env_override >= 0) {
        return env_override != 0;
    }
    return (dev_major >= 12) || (eff_sm >= 100);
}

static inline int v3_next_streamk_slot() {
    static std::atomic<uint32_t> s_slot{0};
    return static_cast<int>(s_slot.fetch_add(1u, std::memory_order_relaxed) & 1u);
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b4_alu_streamk_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    int total_pairs,
    int units_per_pair,
    int scratch_slot = 0,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;       // 8 for B=128, 4 for B=64
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 8;                       // 128 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int slot = scratch_slot & 1;
    const int64_t num_warps = static_cast<int64_t>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
    const int64_t total_units = static_cast<int64_t>(total_pairs) * units_per_pair;

    const int64_t u0 = (total_units * wid) / num_warps;
    const int64_t u1 = (total_units * (wid + 1)) / num_warps;
    if (u0 >= u1) {
        v3_pdl_wait_dependents();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;
    const uint32_t depth_bits = static_cast<uint32_t>(eff_depth);
    const int m_bits = eff_depth - 4;
    const uint32_t b_off = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    int pair_idx = static_cast<int>(u0 / units_per_pair);
    int64_t pair_u0 = static_cast<int64_t>(pair_idx) * units_per_pair;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int64_t u = u0; u < u1; ) {
        const int64_t pair_u1 = pair_u0 + units_per_pair;
        const int64_t seg_u1 = (u1 < pair_u1) ? u1 : pair_u1;
        const int g_start = static_cast<int>((u - pair_u0) * 4);
        int g_end = static_cast<int>((seg_u1 - pair_u0) * 4);
        if (g_end > n_groups) g_end = n_groups;

        const int p0 = pair_idx * 2;
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
        const int64_t base1 = base0 + n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
        int64_t sc0 = base0;
        int64_t sc1 = base1;
        const float* xsc_ptr = x_scales_gmem + g_start;
        const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
            ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
            : nullptr;
        const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int g = g_start;

        if (g + 3 < g_end) {
            uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
            uint4 c1 = v3_ldg_weight_na_u4(ptr1 + lane);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < g_end; g += 4) {
                const bool has_next = (g + 7 < g_end);
                uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    n0 = v3_ldg_weight_na_u4(ptr0 + 32 + lane);
                    n1 = v3_ldg_weight_na_u4(ptr1 + 32 + lane);
                }

                v3_b4_alu_step_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                    c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                    depth_bits, w_scale_mul, acc0, acc1, xbias_ptr, local);

                c0 = n0; c1 = n1;
                ptr0 += 32; ptr1 += 32;
                sc0 += 4; sc1 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < g_end; ++g) {
            const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
            const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.w, prev_in_tile4);
            if (tile_id == 0) {
                v3_b4_alu_tail_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, prev0, prev1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0, acc1,
                    xbias_ptr, local);
            }
            ptr0 += 8; ptr1 += 8;
            sc0 += 1; sc1 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
        }

        const bool is_full_pair = (u == pair_u0) && (seg_u1 == pair_u1);
        if (is_full_pair) {
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float tot = acc0;
                    if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    float tot = acc1;
                    if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot, out_dtype_code);
                }
            }
        } else {
            const int64_t first_w = (num_warps * (pair_u0 + 1) - 1) / total_units;
            const int64_t last_w = (num_warps * pair_u1 - 1) / total_units;
            const int expected_parts = static_cast<int>(last_w - first_w + 1);
            float* slot_base = g_v3_streamk_accum[slot] + static_cast<int64_t>(pair_idx) * 8;

            if (is_row_leader) {
                atomicAdd(slot_base + rr_lane, acc0);
                atomicAdd(slot_base + 4 + rr_lane, acc1);
            }
            __threadfence();
            __syncwarp();

            int is_last = 0;
            if (lane == 0) {
                const int prev = atomicAdd(&g_v3_streamk_count[slot][pair_idx], 1);
                is_last = (prev == expected_parts - 1) ? 1 : 0;
                if (is_last) {
                    atomicExch(&g_v3_streamk_count[slot][pair_idx], 0);
                }
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last && is_row_leader) {
                float tot0 = atomicExch(slot_base + rr_lane, 0.0f);
                float tot1 = atomicExch(slot_base + 4 + rr_lane, 0.0f);
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    if (svh != nullptr) tot0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) tot0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot0, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    if (svh != nullptr) tot1 *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) tot1 += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot1, out_dtype_code);
                }
            }
        }

        u = seg_u1;
        ++pair_idx;
        pair_u0 = pair_u1;
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b3_alu_streamk_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    int total_pairs,
    int units_per_pair,
    int scratch_slot = 0,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;       // 8 for B=128, 4 for B=64
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 6;                       // 96 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int slot = scratch_slot & 1;
    const int64_t num_warps = static_cast<int64_t>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
    const int64_t total_units = static_cast<int64_t>(total_pairs) * units_per_pair;

    const int64_t u0 = (total_units * wid) / num_warps;
    const int64_t u1 = (total_units * (wid + 1)) / num_warps;
    if (u0 >= u1) {
        v3_pdl_wait_dependents();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int mod4 = local & 3;
    const int tb = tile_id * 6;
    const int src_x = tb + ((local * 3 + 2) >> 2);
    const int src_y = tb + ((local * 3 + 1) >> 2);
    const int src_z = tb + ((local * 3) >> 2);
    const int src_w = tb + ((local == 0) ? 5 : (((local * 3) - 1) >> 2));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    int pair_idx = static_cast<int>(u0 / units_per_pair);
    int64_t pair_u0 = static_cast<int64_t>(pair_idx) * units_per_pair;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int64_t u = u0; u < u1; ) {
        const int64_t pair_u1 = pair_u0 + units_per_pair;
        const int64_t seg_u1 = (u1 < pair_u1) ? u1 : pair_u1;
        const int g_start = static_cast<int>((u - pair_u0) * 4);
        int g_end = static_cast<int>((seg_u1 - pair_u0) * 4);
        if (g_end > n_groups) g_end = n_groups;

        const int p0 = pair_idx * 2;
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
        const int64_t base1 = base0 + n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
        int64_t sc0 = base0;
        int64_t sc1 = base1;
        const float* xsc_ptr = x_scales_gmem + g_start;
        const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
            ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
            : nullptr;
        const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int g = g_start;

        if (g + 3 < g_end) {
            uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            uint4 c1 = (lane < 24) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < g_end; g += 4) {
                const bool has_next = (g + 7 < g_end);
                uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                if (has_next && lane < 24) {
                    n0 = v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                    n1 = v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                }

                v3_b3_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, src_x, src_y, src_z, src_w, mod4,
                    ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);

                c0 = n0; c1 = n1;
                ptr0 += 24; ptr1 += 24;
                sc0 += 4; sc1 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < g_end; ++g) {
            const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = (lane < 6) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
            v3_b3_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                tile_id, src_x, src_y, src_z, src_w, mod4,
                ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);
            ptr0 += 6; ptr1 += 6;
            sc0 += 1; sc1 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
        }

        const bool is_full_pair = (u == pair_u0) && (seg_u1 == pair_u1);
        if (is_full_pair) {
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float tot = acc0;
                    if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    float tot = acc1;
                    if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot, out_dtype_code);
                }
            }
        } else {
            const int64_t first_w = (num_warps * (pair_u0 + 1) - 1) / total_units;
            const int64_t last_w = (num_warps * pair_u1 - 1) / total_units;
            const int expected_parts = static_cast<int>(last_w - first_w + 1);
            float* slot_base = g_v3_streamk_accum[slot] + static_cast<int64_t>(pair_idx) * 8;

            if (is_row_leader) {
                atomicAdd(slot_base + rr_lane, acc0);
                atomicAdd(slot_base + 4 + rr_lane, acc1);
            }
            __threadfence();
            __syncwarp();

            int is_last = 0;
            if (lane == 0) {
                const int prev = atomicAdd(&g_v3_streamk_count[slot][pair_idx], 1);
                is_last = (prev == expected_parts - 1) ? 1 : 0;
                if (is_last) {
                    atomicExch(&g_v3_streamk_count[slot][pair_idx], 0);
                }
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last && is_row_leader) {
                float tot0 = atomicExch(slot_base + rr_lane, 0.0f);
                float tot1 = atomicExch(slot_base + 4 + rr_lane, 0.0f);
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    if (svh != nullptr) tot0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) tot0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot0, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    if (svh != nullptr) tot1 *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) tot1 += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot1, out_dtype_code);
                }
            }
        }

        u = seg_u1;
        ++pair_idx;
        pair_u0 = pair_u1;
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
}

// Persistent per-device double-buffered workspace for batched Stream-K boundary tiles:
//   - Allocated once and grown on demand outside CUDA Graph capture (zero per-call alloc).
//   - Two alternating slots keep adjacent launches PDL-safe and CUDA-Graph-safe.
//   - Every boundary tile resets its own accum floats and int32 counter via atomicExch.
struct V3StreamKBatchedWorkspace {
    torch::Tensor accum;
    torch::Tensor count;
    std::vector<torch::Tensor> retired;
    int64_t cap_blocks = 0;
    int64_t cap_floats_per_slot = 0;
};

struct V3StreamKBatchedWorkspacePtrs {
    float* accum = nullptr;
    int32_t* count = nullptr;
    int64_t accum_slot_stride = 0;
    int64_t count_slot_stride = 0;
};

static inline int v3_next_streamk_batched_slot() {
    static std::atomic<uint32_t> s_slot{0};
    return static_cast<int>(s_slot.fetch_add(1u, std::memory_order_relaxed) & 1u);
}

static inline bool v3_batched_streamk_requested() {
    if (v3_streamk_disabled()) {
        return false;
    }
    const char* env = std::getenv("MATE_BATCHED_KERNEL");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "batched") == 0) {
            return false;
        }
    }
    return true;
}

static inline V3StreamKBatchedWorkspacePtrs v3_get_streamk_batched_workspace(
    int dev_idx,
    int64_t req_blocks,
    int64_t req_floats_per_slot,
    cudaStream_t stream) {
    static std::mutex ws_mu;
    static std::unordered_map<int, V3StreamKBatchedWorkspace> ws_map;
    if (dev_idx < 0) {
        cudaGetDevice(&dev_idx);
    }
    std::lock_guard<std::mutex> lock(ws_mu);
    auto& ws = ws_map[dev_idx];
    if (req_blocks <= ws.cap_blocks && req_floats_per_slot <= ws.cap_floats_per_slot) {
        V3StreamKBatchedWorkspacePtrs ptrs;
        ptrs.accum = ws.accum.data_ptr<float>();
        ptrs.count = ws.count.data_ptr<int32_t>();
        ptrs.accum_slot_stride = ws.cap_floats_per_slot;
        ptrs.count_slot_stride = ws.cap_blocks;
        return ptrs;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        return V3StreamKBatchedWorkspacePtrs{};
    }
    int64_t new_blocks = (ws.cap_blocks > 0) ? ws.cap_blocks : 16384LL;
    while (new_blocks < req_blocks) {
        new_blocks = (new_blocks < (1LL << 30)) ? (new_blocks * 2LL) : req_blocks;
    }
    int64_t new_floats = (ws.cap_floats_per_slot > 0) ? ws.cap_floats_per_slot : (16384LL * 64LL);
    while (new_floats < req_floats_per_slot) {
        new_floats = (new_floats < (1LL << 30)) ? (new_floats * 2LL) : req_floats_per_slot;
    }
    if (ws.accum.defined()) {
        ws.retired.push_back(ws.accum);
    }
    if (ws.count.defined()) {
        ws.retired.push_back(ws.count);
    }
    auto dev_opts = torch::TensorOptions().device(
        torch::kCUDA, static_cast<c10::DeviceIndex>(dev_idx));
    ws.accum = torch::zeros({V3_STREAMK_NUM_SLOTS, new_floats}, dev_opts.dtype(torch::kFloat32));
    ws.count = torch::zeros({V3_STREAMK_NUM_SLOTS, new_blocks}, dev_opts.dtype(torch::kInt32));
    ws.cap_blocks = new_blocks;
    ws.cap_floats_per_slot = new_floats;

    V3StreamKBatchedWorkspacePtrs ptrs;
    ptrs.accum = ws.accum.data_ptr<float>();
    ptrs.count = ws.count.data_ptr<int32_t>();
    ptrs.accum_slot_stride = ws.cap_floats_per_slot;
    ptrs.count_slot_stride = ws.cap_blocks;
    return ptrs;
}

// Single-wave Stream-K batched 4-bit b4_alu GEMV (M=2..16, zero SMEM, zero reduce kernel):
//   - 512 B coalesced LDG.128 weight streaming (1 tile p0 x 4 groups per warp, double-buffered),
//     decoding weights once and reusing across M_BATCH tokens via dp4a.
//   - Evenly distributes total_blocks * units_per_tile across all SMs with self-resetting
//     boundary accumulators in the persistent per-device workspace.
template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, (M_BATCH <= 8) ? 8 : 4)
trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    int total_blocks,
    int units_per_tile,
    float* __restrict__ streamk_accum,
    int32_t* __restrict__ streamk_count,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 8;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int64_t num_warps = static_cast<int64_t>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
    const int64_t total_units = static_cast<int64_t>(total_blocks) * units_per_tile;

    const int u0 = static_cast<int>((total_units * wid) / num_warps);
    const int u1 = static_cast<int>((total_units * (wid + 1)) / num_warps);
    if (u0 >= u1) {
        v3_pdl_wait_dependents();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int64_t x_row_u4 = static_cast<int64_t>(padded_in) >> 4;
    const int64_t x_bias_row_stride = static_cast<int64_t>(n_groups) * BLOCKS64_PER_GROUP;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;
    const uint32_t depth_bits = static_cast<uint32_t>(eff_depth);
    const int m_bits = eff_depth - 4;
    const uint32_t b_off = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    int tile_idx = u0 / units_per_tile;
    int tile_u0 = tile_idx * units_per_tile;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int u = u0; u < u1; ) {
        const int tile_u1 = tile_u0 + units_per_tile;
        const int seg_u1 = (u1 < tile_u1) ? u1 : tile_u1;
        const int g_start = (u - tile_u0) * 4;
        int g_end = (seg_u1 - tile_u0) * 4;
        if (g_end > n_groups) g_end = n_groups;

        const int64_t base0 = static_cast<int64_t>(tile_idx) * n_groups + g_start;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem + g_start;
        const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
            ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
            : nullptr;
        const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;

        float acc[M_BATCH];
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) acc[r] = 0.0f;
        int g = g_start;

        if (g + 3 < g_end) {
            uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < g_end; g += 4) {
                const bool has_next = (g + 7 < g_end);
                uint4 n0 = has_next
                    ? v3_ldg_weight_na_u4(ptr0 + 32 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.w, prev_in_tile4);
                v3_b4_alu_batched_step<L_DEPTH, SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    c0, prev0, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    tile_id, m_rows, ih4_mult, b_off, shift_q6, shift_q7, depth_bits,
                    w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
                c0 = n0;
                ptr0 += 32;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < g_end; ++g) {
            const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
            if (tile_id == 0) {
                v3_b4_alu_batched_step<L_DEPTH, SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    w0, prev0, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    0, m_rows, ih4_mult, b_off, shift_q6, shift_q7, depth_bits,
                    w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
            }
            ptr0 += 8;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r < m_rows) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 16);
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], offset);
                }
            }
        }

        const bool is_full_tile = (u == tile_u0) && (seg_u1 == tile_u1);
        if (is_full_tile) {
            if (is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            float tot = acc[r];
                            if (svh != nullptr) tot *= svh_val;
                            const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                            if (residual_ptr != nullptr) {
                                tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                        }
                    }
                }
            }
        } else {
            const int64_t first_w = (num_warps * (static_cast<int64_t>(tile_u0) + 1) - 1) / total_units;
            const int64_t last_w = (num_warps * static_cast<int64_t>(tile_u1) - 1) / total_units;
            const int expected_parts = static_cast<int>(last_w - first_w + 1);
            float* slot_base =
                streamk_accum + static_cast<int64_t>(tile_idx) * (TILE_ROWS * M_BATCH);

            if (is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float* row_slot = slot_base + rr_lane * M_BATCH;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            atomicAdd(row_slot + r, acc[r]);
                        }
                    }
                }
            }
            __threadfence();
            __syncwarp();

            int is_last = 0;
            if (lane == 0) {
                const int prev = atomicAdd(&streamk_count[tile_idx], 1);
                is_last = (prev == expected_parts - 1) ? 1 : 0;
                if (is_last) {
                    atomicExch(&streamk_count[tile_idx], 0);
                }
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last && is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float* row_slot = slot_base + rr_lane * M_BATCH;
                    const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            float tot = atomicExch(row_slot + r, 0.0f);
                            if (svh != nullptr) tot *= svh_val;
                            const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                            if (residual_ptr != nullptr) {
                                tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                        }
                    }
                }
            }
        }

        u = seg_u1;
        ++tile_idx;
        tile_u0 = tile_u1;
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
}

// Single-wave Stream-K batched 3-bit b3_alu GEMV (M=2..16, zero SMEM, zero reduce kernel):
//   - 384 B contiguous coalesced v3_ldg_weight_na_u4(ptr0 + lane) for lane < 24 (double-buffered),
//     decoding weights once per 4-group unit and running dp4a across M_BATCH tokens.
//   - Stream-K work distribution across all SMs eliminates wave quantization and small-N SM
//     under-utilization without a separate split-K reduction kernel.
template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, (M_BATCH <= 8) ? 8 : 4)
trellis_gemv_v3_i8_b3_alu_streamk_batched_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    int total_blocks,
    int units_per_tile,
    float* __restrict__ streamk_accum,
    int32_t* __restrict__ streamk_count,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;       // 8 for B=128, 4 for B=64
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 6;                       // 96 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int64_t num_warps = static_cast<int64_t>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w;
    const int64_t total_units = static_cast<int64_t>(total_blocks) * units_per_tile;

    const int u0 = static_cast<int>((total_units * wid) / num_warps);
    const int u1 = static_cast<int>((total_units * (wid + 1)) / num_warps);
    if (u0 >= u1) {
        v3_pdl_wait_dependents();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int64_t x_row_u4 = static_cast<int64_t>(padded_in) >> 4;
    const int64_t x_bias_row_stride = static_cast<int64_t>(n_groups) * BLOCKS64_PER_GROUP;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int mod4 = local & 3;
    const int tb = tile_id * 6;
    const int src_x = tb + ((local * 3 + 2) >> 2);
    const int src_y = tb + ((local * 3 + 1) >> 2);
    const int src_z = tb + ((local * 3) >> 2);
    const int src_w = tb + ((local == 0) ? 5 : (((local * 3) - 1) >> 2));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    int tile_idx = u0 / units_per_tile;
    int tile_u0 = tile_idx * units_per_tile;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int u = u0; u < u1; ) {
        const int tile_u1 = tile_u0 + units_per_tile;
        const int seg_u1 = (u1 < tile_u1) ? u1 : tile_u1;
        const int g_start = (u - tile_u0) * 4;
        int g_end = (seg_u1 - tile_u0) * 4;
        if (g_end > n_groups) g_end = n_groups;

        const int64_t base0 = static_cast<int64_t>(tile_idx) * n_groups + g_start;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem + g_start;
        const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
            ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
            : nullptr;
        const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;

        float acc[M_BATCH];
        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) acc[r] = 0.0f;
        int g = g_start;

        if (g + 3 < g_end) {
            uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < g_end; g += 4) {
                const bool has_next = (g + 7 < g_end);
                uint4 n0 = (has_next && lane < 24)
                    ? v3_ldg_weight_na_u4(ptr0 + 24 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                uint32_t p_w, w0_0, w0_1, w0_2;
                v3_b3_alu_unpack_u4(c0, src_x, src_y, src_z, src_w, mod4, p_w, w0_0, w0_1, w0_2);
                v3_b3_alu_batched_step<SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    p_w, w0_0, w0_1, w0_2, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    tile_id, m_rows, ih4_mult, w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
                c0 = n0;
                ptr0 += 24;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < g_end; ++g) {
            const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t p_w, w0_0, w0_1, w0_2;
            v3_b3_alu_unpack_u4(w0, src_x, src_y, src_z, src_w, mod4, p_w, w0_0, w0_1, w0_2);
            if (tile_id == 0) {
                v3_b3_alu_batched_step<SCALES_FP16, M_BATCH, SUBSPACE_DIM>(
                    p_w, w0_0, w0_1, w0_2, xm_u4, x_row_u4, xsc_ptr, n_groups, tile_scales, sc0,
                    0, m_rows, ih4_mult, w_scale_mul, acc, xbias_ptr, x_bias_row_stride, local);
            }
            ptr0 += 6;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        #pragma unroll
        for (int r = 0; r < M_BATCH; ++r) {
            if (r < m_rows) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 16);
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], offset);
                }
            }
        }

        const bool is_full_tile = (u == tile_u0) && (seg_u1 == tile_u1);
        if (is_full_tile) {
            if (is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            float tot = acc[r];
                            if (svh != nullptr) tot *= svh_val;
                            const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                            if (residual_ptr != nullptr) {
                                tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                        }
                    }
                }
            }
        } else {
            const int64_t first_w = (num_warps * (static_cast<int64_t>(tile_u0) + 1) - 1) / total_units;
            const int64_t last_w = (num_warps * static_cast<int64_t>(tile_u1) - 1) / total_units;
            const int expected_parts = static_cast<int>(last_w - first_w + 1);
            float* slot_base =
                streamk_accum + static_cast<int64_t>(tile_idx) * (TILE_ROWS * M_BATCH);

            if (is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float* row_slot = slot_base + rr_lane * M_BATCH;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            atomicAdd(row_slot + r, acc[r]);
                        }
                    }
                }
            }
            __threadfence();
            __syncwarp();

            int is_last = 0;
            if (lane == 0) {
                const int prev = atomicAdd(&streamk_count[tile_idx], 1);
                is_last = (prev == expected_parts - 1) ? 1 : 0;
                if (is_last) {
                    atomicExch(&streamk_count[tile_idx], 0);
                }
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last && is_row_leader) {
                const int r0 = tile_idx * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float* row_slot = slot_base + rr_lane * M_BATCH;
                    const float svh_val = (svh != nullptr) ? v3_to_f32_svh(svh, r0, svh_dtype_code) : 1.0f;
                    #pragma unroll
                    for (int r = 0; r < M_BATCH; ++r) {
                        if (r < m_rows) {
                            float tot = atomicExch(row_slot + r, 0.0f);
                            if (svh != nullptr) tot *= svh_val;
                            const int64_t out_idx = static_cast<int64_t>(r) * out_features + r0;
                            if (residual_ptr != nullptr) {
                                tot += v3_load_typed(residual_ptr, out_idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                        }
                    }
                }
            }
        }

        u = seg_u1;
        ++tile_idx;
        tile_u0 = tile_u1;
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
}

// 1 KB state-LUT 4-bit GEMV kernel (works for both IH4 and legacy CPTC-LUT64, L <= 10):
//   - 1 KB state_lut_u8[1024] loaded via 1 coalesced uint2 load per thread (8 CTAs/SM, 112 KB L1).
//   - LDG.64 (v3_ldg_weight_na_u2) 2-tile warp layout, 1 __shfl_sync per 16 weights, IMAD packing.
//   - Non-persistent gx = work_ctas with __launch_bounds__(128, 8) and full PDL overlap.
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 0>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b4_lut1k_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint2* __restrict__ packed_u2,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const uint8_t* __restrict__ state_lut_gmem,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_16 = SUBSPACE_DIM / 16;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int U2_PER_TILE = 16;

    __shared__ uint8_t state_lut_u8[1024];

    const int tid = static_cast<int>(threadIdx.x);
    // Load entire 1 KB table in 1 uint2 (8 B) per thread (independent of producer).
    reinterpret_cast<uint2*>(state_lut_u8)[tid] =
        v3_ldg_nc_u2(reinterpret_cast<const uint2*>(state_lut_gmem) + tid);
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int eff_depth = (L_DEPTH > 0) ? L_DEPTH : trellis_depth;
    const uint32_t depth_bits = static_cast<uint32_t>(eff_depth);
    const int m_bits = eff_depth - 4;
    const uint32_t b_off = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);

    const float lut0_val = v3_ldg_nc_f32(lut_f32);
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float w_scale_mul = is_ih4 ? ((510.0f / 127.0f) * lut0_val) : (max_abs * (1.0f / 127.0f));

    const int half_id = lane >> 4;
    const int local = lane & 15;
    const int prev_in_tile = (lane & 16) | ((lane - 1) & 15);
    const int x_u4_off = local & (LANES_PER_ROW_16 - 1);
    const int rr_lane = local / LANES_PER_ROW_16;
    const bool is_row_leader = (lane < 16) && ((lane & (LANES_PER_ROW_16 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + half_id * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~1;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint2* __restrict__ ptr0 = packed_u2 + base0 * U2_PER_TILE;
            const uint2* __restrict__ ptr1 = packed_u2 + base1 * U2_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 1 < g_end) {
                uint2 c0 = v3_ldg_weight_na_u2(ptr0 + lane);
                uint2 c1 = v3_ldg_weight_na_u2(ptr1 + lane);
                v3_pdl_wait_dependents();

                for (; g + 1 < g_end; g += 2) {
                    const bool has_next = (g + 3 < g_end);
                    uint2 n0 = make_uint2(0u, 0u);
                    uint2 n1 = make_uint2(0u, 0u);
                    if (has_next) {
                        n0 = v3_ldg_weight_na_u2(ptr0 + 32 + lane);
                        n1 = v3_ldg_weight_na_u2(ptr1 + 32 + lane);
                    }

                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
                    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs;
                    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + half_id) * xs;

                    const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.y, prev_in_tile);
                    int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev0, c0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        c0.x, c0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, c1.y, prev_in_tile);
                    int32_t ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev1, c1.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        c1.x, c1.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), s1, acc1);

                    c0 = n0; c1 = n1;
                    ptr0 += 32; ptr1 += 32;
                    sc0 += 2; sc1 += 2;
                    xsc_ptr += 2;
                    xm_u4 += 2 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < g_end; ++g) {
                const uint2 w0 = (lane < 16) ? v3_ldg_weight_na_u2(ptr0 + lane) : make_uint2(0u, 0u);
                const uint2 w1 = (lane < 16) ? v3_ldg_weight_na_u2(ptr1 + lane) : make_uint2(0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.y, prev_in_tile);
                const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.y, prev_in_tile);
                if (half_id == 0) {
                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;

                    int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev0, w0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        w0.x, w0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                    int32_t ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev1, w1.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        w1.x, w1.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                }
                ptr0 += 16; ptr1 += 16;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            #pragma unroll
            for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
    if (p0 >= total_blocks) {
        v3_pdl_wait_dependents();
        v3_pdl_trigger_launch_completion();
        return;
    }

    if constexpr (ROW_UNROLL == 2) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint2* __restrict__ ptr0 = packed_u2 + base0 * U2_PER_TILE;
            const uint2* __restrict__ ptr1 = packed_u2 + base1 * U2_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 1 < n_groups) {
                uint2 c0 = v3_ldg_weight_na_u2(ptr0 + lane);
                uint2 c1 = v3_ldg_weight_na_u2(ptr1 + lane);
                v3_pdl_wait_dependents();

                for (; g + 1 < n_groups; g += 2) {
                    const bool has_next = (g + 3 < n_groups);
                    uint2 n0 = make_uint2(0u, 0u);
                    uint2 n1 = make_uint2(0u, 0u);
                    if (has_next) {
                        n0 = v3_ldg_weight_na_u2(ptr0 + 32 + lane);
                        n1 = v3_ldg_weight_na_u2(ptr1 + 32 + lane);
                    }

                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
                    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs;
                    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + half_id) * xs;

                    const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.y, prev_in_tile);
                    int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev0, c0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        c0.x, c0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, c1.y, prev_in_tile);
                    int32_t ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev1, c1.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        c1.x, c1.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), s1, acc1);

                    c0 = n0; c1 = n1;
                    ptr0 += 32; ptr1 += 32;
                    sc0 += 2; sc1 += 2;
                    xsc_ptr += 2;
                    xm_u4 += 2 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < n_groups; ++g) {
                const uint2 w0 = (lane < 16) ? v3_ldg_weight_na_u2(ptr0 + lane) : make_uint2(0u, 0u);
                const uint2 w1 = (lane < 16) ? v3_ldg_weight_na_u2(ptr1 + lane) : make_uint2(0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.y, prev_in_tile);
                const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.y, prev_in_tile);
                if (half_id == 0) {
                    const uint4 xq = v3_ldg_act_u4(xm_u4);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
                    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;

                    int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev0, w0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                        w0.x, w0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

                    int32_t ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        prev1, w1.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
                    ia1 = v3_b4_lut1k_dot8<L_DEPTH>(
                        w1.x, w1.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), s1, acc1);
                }
                ptr0 += 16; ptr1 += 16;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            #pragma unroll
            for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float tot = acc0;
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_store_typed(y_out, r0, tot, out_dtype_code);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    float tot = acc1;
                    if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_store_typed(y_out, r1, tot, out_dtype_code);
                }
            }
            v3_pdl_trigger_launch_completion();
            return;
        }
    }

    const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
    const uint2* __restrict__ ptr0 = packed_u2 + base0 * U2_PER_TILE;
    int64_t sc0 = base0;
    const float* xsc_ptr = x_scales_gmem;
    const uint4* xm_u4 = x_u4_base;
    float acc0 = 0.0f;
    int g = 0;

    if (g + 1 < n_groups) {
        uint2 c0 = v3_ldg_weight_na_u2(ptr0 + lane);
        v3_pdl_wait_dependents();

        for (; g + 1 < n_groups; g += 2) {
            const bool has_next = (g + 3 < n_groups);
            uint2 n0 = make_uint2(0u, 0u);
            if (has_next) {
                n0 = v3_ldg_weight_na_u2(ptr0 + 32 + lane);
            }

            const uint4 xq = v3_ldg_act_u4(xm_u4);
            const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
            const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs;

            const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, c0.y, prev_in_tile);
            int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                prev0, c0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
            ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                c0.x, c0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
            acc0 = fmaf(static_cast<float>(ia0), s0, acc0);

            c0 = n0;
            ptr0 += 32;
            sc0 += 2;
            xsc_ptr += 2;
            xm_u4 += 2 * SUBSPACE_U4;
        }
    } else {
        v3_pdl_wait_dependents();
    }

    for (; g < n_groups; ++g) {
        const uint2 w0 = (lane < 16) ? v3_ldg_weight_na_u2(ptr0 + lane) : make_uint2(0u, 0u);
        const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.y, prev_in_tile);
        if (half_id == 0) {
            const uint4 xq = v3_ldg_act_u4(xm_u4);
            const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
            const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;

            int32_t ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                prev0, w0.x, xq.x, xq.y, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, 0);
            ia0 = v3_b4_lut1k_dot8<L_DEPTH>(
                w0.x, w0.y, xq.z, xq.w, b_off, shift_q6, shift_q7, depth_bits, state_lut_u8, ia0);
            acc0 = fmaf(static_cast<float>(ia0), s0, acc0);
        }
        ptr0 += 16;
        sc0 += 1;
        xsc_ptr += 1;
        xm_u4 += SUBSPACE_U4;
    }

    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
    #pragma unroll
    for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
    }
    if (is_row_leader) {
        const int r0 = p0 * TILE_ROWS + rr_lane;
        if (r0 < out_features) {
            float tot = acc0;
            if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
            v3_store_typed(y_out, r0, tot, out_dtype_code);
        }
    }
    v3_pdl_trigger_launch_completion();
}

// ===========================================================================
// Split-plane (4b low + 1b/2b high) register-only zero-SMEM IH4-DP4A helpers
// and GEMV kernels for 5-bit (40 u32/tile = 10 uint4/tile) and
// 6-bit (48 u32/tile = 12 uint4/tile) trellis weights (L == 10, 0 B LUT SMEM).
// ===========================================================================

// Reconstruct 8 5-bit codes in registers from a 4-bit low plane and 1-bit high plane.
__device__ __forceinline__ void v3_split_plane_unpack_5b(
    uint32_t low4_8,
    uint32_t high1_8,
    uint32_t (&codes)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lo = (low4_8 >> (4 * i)) & 0xFu;
        const uint32_t hi = (high1_8 >> i) & 0x1u;
        codes[i] = lo | (hi << 4);
    }
}

// Reconstruct 8 6-bit codes in registers from a 4-bit low plane and 2-bit high plane.
__device__ __forceinline__ void v3_split_plane_unpack_6b(
    uint32_t low4_8,
    uint32_t high2_8,
    uint32_t (&codes)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lo = (low4_8 >> (4 * i)) & 0xFu;
        const uint32_t hi = (high2_8 >> (2 * i)) & 0x3u;
        codes[i] = lo | (hi << 4);
    }
}

__device__ __forceinline__ uint32_t v3_shfl_u4_pair_comp(
    uint32_t v0,
    uint32_t v1,
    int u4_idx) {
    const int lane_sel = u4_idx & 31;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, v0, lane_sel);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, v1, lane_sel);
    return (u4_idx < 32) ? s0 : s1;
}

__device__ __forceinline__ uint4 v3_shfl_u4_pair(
    uint4 raw0,
    uint4 raw1,
    int u4_idx) {
    return make_uint4(
        v3_shfl_u4_pair_comp(raw0.x, raw1.x, u4_idx),
        v3_shfl_u4_pair_comp(raw0.y, raw1.y, u4_idx),
        v3_shfl_u4_pair_comp(raw0.z, raw1.z, u4_idx),
        v3_shfl_u4_pair_comp(raw0.w, raw1.w, u4_idx));
}

// 5-bit 4-tile warp unpack: 40 uint4s (160 uint32s) -> 5 uint32 words + prev_w per lane.
__device__ __forceinline__ void v3_b5_alu_unpack_u4_pair(
    uint4 raw0,
    uint4 raw1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t& prev_w,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2,
    uint32_t& w3,
    uint32_t& w4) {
    const int base = tile_id * 40 + local * 5;
    const int u4_0 = base >> 2;
    const int u4_1 = u4_0 + 1;
    const int mod4 = local & 3;
    const uint4 a = v3_shfl_u4_pair(raw0, raw1, u4_0);
    const uint4 b = v3_shfl_u4_pair(raw0, raw1, u4_1);
    if (mod4 == 0) {
        w0 = a.x; w1 = a.y; w2 = a.z; w3 = a.w; w4 = b.x;
    } else if (mod4 == 1) {
        w0 = a.y; w1 = a.z; w2 = a.w; w3 = b.x; w4 = b.y;
    } else if (mod4 == 2) {
        w0 = a.z; w1 = a.w; w2 = b.x; w3 = b.y; w4 = b.z;
    } else {
        w0 = a.w; w1 = b.x; w2 = b.y; w3 = b.z; w4 = b.w;
    }
    prev_w = __shfl_sync(0xFFFFFFFFu, w4, prev_in_tile4);
}

// Extract 4 10-bit states at stride 5 from a 25-bit window (bits 0..24) and DP4A against x0.
__device__ __forceinline__ int32_t v3_b5_alu_dot4_win(
    uint32_t win,
    uint32_t x0,
    uint32_t ih4_mult,
    int32_t acc) {
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_u32_c<5, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_u32_c<10, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_u32_c<15, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    return v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p01, p23), x0, acc);
}

// Decode 32 5-bit trellis weights (L=10, m_bits=5) across 5 uint32 words + prev_w.
__device__ __forceinline__ int32_t v3_b5_alu_dot32(
    uint32_t prev_w,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3,
    uint32_t w4,
    uint4 xa,
    uint4 xb,
    uint32_t ih4_mult) {
    int32_t ia = v3_b5_alu_dot4_win(v3_funnelshift_r(prev_w, w0, 27u), xa.x, ih4_mult, 0);
    ia = v3_b5_alu_dot4_win(v3_funnelshift_r(w0, w1, 15u), xa.y, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(w1 >> 3, xa.z, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(v3_funnelshift_r(w1, w2, 23u), xa.w, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(v3_funnelshift_r(w2, w3, 11u), xb.x, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(v3_funnelshift_r(w2, w3, 31u), xb.y, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(v3_funnelshift_r(w3, w4, 19u), xb.z, ih4_mult, ia);
    ia = v3_b5_alu_dot4_win(w4 >> 7, xb.w, ih4_mult, ia);
    return ia;
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b5_alu_step_u4_row2(
    uint4 c0_a,
    uint4 c0_b,
    uint4 c1_a,
    uint4 c1_b,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4;
    v3_b5_alu_unpack_u4_pair(
        c0_a, c0_b, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4);
    const int32_t ia0 = v3_b5_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, xa, xb, ih4_mult);

    uint32_t p1, w1_0, w1_1, w1_2, w1_3, w1_4;
    v3_b5_alu_unpack_u4_pair(
        c1_a, c1_b, tile_id, local, prev_in_tile4, p1, w1_0, w1_1, w1_2, w1_3, w1_4);
    const int32_t ia1 = v3_b5_alu_dot32(p1, w1_0, w1_1, w1_2, w1_3, w1_4, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b5_alu_tail_u4_row2(
    uint4 c0_a,
    uint4 c1_a,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4;
    v3_b5_alu_unpack_u4_pair(
        c0_a, zero4, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4);
    uint32_t p1, w1_0, w1_1, w1_2, w1_3, w1_4;
    v3_b5_alu_unpack_u4_pair(
        c1_a, zero4, tile_id, local, prev_in_tile4, p1, w1_0, w1_1, w1_2, w1_3, w1_4);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }
        const int32_t ia0 = v3_b5_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, xa, xb, ih4_mult);
        const int32_t ia1 = v3_b5_alu_dot32(p1, w1_0, w1_1, w1_2, w1_3, w1_4, xa, xb, ih4_mult);
        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
        acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
    }
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b5_alu_step_u4_row1(
    uint4 c0_a,
    uint4 c0_b,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4;
    v3_b5_alu_unpack_u4_pair(
        c0_a, c0_b, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4);
    const int32_t ia0 = v3_b5_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b5_alu_tail_u4_row1(
    uint4 c0_a,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4;
    v3_b5_alu_unpack_u4_pair(
        c0_a, zero4, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }
        const int32_t ia0 = v3_b5_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, xa, xb, ih4_mult);
        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    }
}

// Zero-SMEM pure-ALU IH4-DP4A 5-bit GEMV kernel (40 u32/tile = 10 uint4/tile, 0 B LUT SMEM).
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b5_alu_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 10;  // 160 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~3;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
                ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
                : nullptr;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 3 < g_end) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                uint4 c1_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_pdl_wait_dependents();

                #pragma unroll 1
                for (; g + 3 < g_end; g += 4) {
                    const bool has_next = (g + 7 < g_end);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 40 + lane);
                        n1_a = v3_ldg_weight_na_u4(ptr1 + 40 + lane);
                        if (lane < 8) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 72 + lane);
                            n1_b = v3_ldg_weight_na_u4(ptr1 + 72 + lane);
                        }
                    }

                    v3_b5_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);

                    c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                    ptr0 += 40; ptr1 += 40;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < g_end; ++g) {
                const uint4 w0 = (lane < 10) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 10) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b5_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                ptr0 += 10; ptr1 += 10;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;
    bool pdl_synced = false;
    #pragma unroll 1
    for (int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
         p0 < total_blocks;
         p0 += stride_p) {
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
                const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const int32_t* xbias_ptr = x_bias_gmem;
                const uint4* xm_u4 = x_u4_base;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if (g + 3 < n_groups) {
                    uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                    uint4 c0_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                    uint4 c1_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    if (!pdl_synced) {
                        v3_pdl_wait_dependents();
                        pdl_synced = true;
                    }

                    #pragma unroll 1
                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next) {
                            n0_a = v3_ldg_weight_na_u4(ptr0 + 40 + lane);
                            n1_a = v3_ldg_weight_na_u4(ptr1 + 40 + lane);
                            if (lane < 8) {
                                n0_b = v3_ldg_weight_na_u4(ptr0 + 72 + lane);
                                n1_b = v3_ldg_weight_na_u4(ptr1 + 72 + lane);
                            }
                        }

                        v3_b5_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                            c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);

                        c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                        ptr0 += 40; ptr1 += 40;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                        xm_u4 += 4 * SUBSPACE_U4;
                    }
                } else if (!pdl_synced) {
                    v3_pdl_wait_dependents();
                    pdl_synced = true;
                }

                for (; g < n_groups; ++g) {
                    const uint4 w0 = (lane < 10) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 w1 = (lane < 10) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    v3_b5_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                    ptr0 += 10; ptr1 += 10;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                    xm_u4 += SUBSPACE_U4;
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
                if (is_row_leader) {
                    const int r0 = p0 * TILE_ROWS + rr_lane;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL == 1 or odd total_blocks tail)
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc0 = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
            uint4 c0_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    n0_a = v3_ldg_weight_na_u4(ptr0 + 40 + lane);
                    if (lane < 8) {
                        n0_b = v3_ldg_weight_na_u4(ptr0 + 72 + lane);
                    }
                }

                v3_b5_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    c0_a, c0_b, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);

                c0_a = n0_a; c0_b = n0_b;
                ptr0 += 40;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 10) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            v3_b5_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                w0, xm_u4, xsc_ptr, tile_scales, sc0,
                tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
            ptr0 += 10;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

// 6-bit 4-tile warp unpack: 48 uint4s (192 uint32s) -> 6 uint32 words + prev_w per lane.
__device__ __forceinline__ void v3_b6_alu_unpack_u4_pair(
    uint4 raw0,
    uint4 raw1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t& prev_w,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2,
    uint32_t& w3,
    uint32_t& w4,
    uint32_t& w5) {
    const int u4_a = tile_id * 12 + (local >> 1) * 3 + (local & 1);
    const int u4_b = u4_a + 1;
    const uint4 a = v3_shfl_u4_pair(raw0, raw1, u4_a);
    const uint4 b = v3_shfl_u4_pair(raw0, raw1, u4_b);
    if ((local & 1) == 0) {
        w0 = a.x; w1 = a.y; w2 = a.z; w3 = a.w; w4 = b.x; w5 = b.y;
    } else {
        w0 = a.z; w1 = a.w; w2 = b.x; w3 = b.y; w4 = b.z; w5 = b.w;
    }
    prev_w = __shfl_sync(0xFFFFFFFFu, w5, prev_in_tile4);
}

// Extract 4 10-bit states at stride 6 from a 28-bit window (bits 0..27) and DP4A against x0.
__device__ __forceinline__ int32_t v3_b6_alu_dot4_win(
    uint32_t win,
    uint32_t x0,
    uint32_t ih4_mult,
    int32_t acc) {
    const uint32_t r0 = v3_dp4a_u8u8(v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r1 = v3_dp4a_u8u8(v3_bfe_u32_c<6, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r2 = v3_dp4a_u8u8(v3_bfe_u32_c<12, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t r3 = v3_dp4a_u8u8(v3_bfe_u32_c<18, 10>(win) * ih4_mult, 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3251u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3251u);
    return v3_dp4a_u8s8(v3_pack_u16_in_u32_pair(p01, p23), x0, acc);
}

// Decode 32 6-bit trellis weights (L=10, m_bits=4) across 6 uint32 words + prev_w.
__device__ __forceinline__ int32_t v3_b6_alu_dot32(
    uint32_t prev_w,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3,
    uint32_t w4,
    uint32_t w5,
    uint4 xa,
    uint4 xb,
    uint32_t ih4_mult) {
    int32_t ia = v3_b6_alu_dot4_win(v3_funnelshift_r(prev_w, w0, 28u), xa.x, ih4_mult, 0);
    ia = v3_b6_alu_dot4_win(v3_funnelshift_r(w0, w1, 20u), xa.y, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(v3_funnelshift_r(w1, w2, 12u), xa.z, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(w2 >> 4, xa.w, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(v3_funnelshift_r(w2, w3, 28u), xb.x, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(v3_funnelshift_r(w3, w4, 20u), xb.y, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(v3_funnelshift_r(w4, w5, 12u), xb.z, ih4_mult, ia);
    ia = v3_b6_alu_dot4_win(w5 >> 4, xb.w, ih4_mult, ia);
    return ia;
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b6_alu_step_u4_row2(
    uint4 c0_a,
    uint4 c0_b,
    uint4 c1_a,
    uint4 c1_b,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5;
    v3_b6_alu_unpack_u4_pair(
        c0_a, c0_b, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5);
    const int32_t ia0 = v3_b6_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, xa, xb, ih4_mult);

    uint32_t p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5;
    v3_b6_alu_unpack_u4_pair(
        c1_a, c1_b, tile_id, local, prev_in_tile4, p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5);
    const int32_t ia1 = v3_b6_alu_dot32(p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b6_alu_tail_u4_row2(
    uint4 c0_a,
    uint4 c1_a,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int64_t sc1,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    float& acc1,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5;
    v3_b6_alu_unpack_u4_pair(
        c0_a, zero4, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5);
    uint32_t p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5;
    v3_b6_alu_unpack_u4_pair(
        c1_a, zero4, tile_id, local, prev_in_tile4, p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }
        const int32_t ia0 = v3_b6_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, xa, xb, ih4_mult);
        const int32_t ia1 = v3_b6_alu_dot32(p1, w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, xa, xb, ih4_mult);
        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        const float s1 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
        acc1 = fmaf(static_cast<float>((ia1 << 1) + x_bias), s1, acc1);
    }
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b6_alu_step_u4_row1(
    uint4 c0_a,
    uint4 c0_b,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
    const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
    int32_t x_bias = 0;
    if (x_bias_ptr != nullptr) {
        if ((local & 1) == 0) {
            constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
            constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
            const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
            x_bias = v3_ldg_act_i32(x_bias_ptr + tile_id * BLOCKS64_PER_GROUP + blk_in_group);
        }
    } else {
        int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
        x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
        x_bias = -255 * x_sum;
    }

    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5;
    v3_b6_alu_unpack_u4_pair(
        c0_a, c0_b, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5);
    const int32_t ia0 = v3_b6_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, xa, xb, ih4_mult);

    const float xs = v3_ldg_act_f32(xsc_ptr + tile_id) * w_scale_mul;
    const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + tile_id) * xs;
    acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
}

template <bool SCALES_FP16, int SUBSPACE_DIM = 128>
__device__ __forceinline__ void v3_b6_alu_tail_u4_row1(
    uint4 c0_a,
    const uint4* xm_u4,
    const float* xsc_ptr,
    const void* __restrict__ tile_scales,
    int64_t sc0,
    int tile_id,
    int local,
    int prev_in_tile4,
    uint32_t ih4_mult,
    float w_scale_mul,
    float& acc0,
    const int32_t* x_bias_ptr = nullptr) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5;
    v3_b6_alu_unpack_u4_pair(
        c0_a, zero4, tile_id, local, prev_in_tile4, p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5);
    if (tile_id == 0) {
        const uint4 xa = v3_ldg_act_u4(&xm_u4[0]);
        const uint4 xb = v3_ldg_act_u4(&xm_u4[1]);
        int32_t x_bias = 0;
        if (x_bias_ptr != nullptr) {
            if ((local & 1) == 0) {
                constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
                const int blk_in_group = (local & (LANES_PER_ROW_32 - 1)) >> 1;
                x_bias = v3_ldg_act_i32(x_bias_ptr + blk_in_group);
            }
        } else {
            int32_t x_sum = v3_dp4a_u8s8(0x01010101u, xa.x, 0);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xa.w, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.x, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.y, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.z, x_sum);
            x_sum = v3_dp4a_u8s8(0x01010101u, xb.w, x_sum);
            x_bias = -255 * x_sum;
        }
        const int32_t ia0 = v3_b6_alu_dot32(p0, w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, xa, xb, ih4_mult);
        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
        const float s0 = v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs;
        acc0 = fmaf(static_cast<float>((ia0 << 1) + x_bias), s0, acc0);
    }
}

// Zero-SMEM pure-ALU IH4-DP4A 6-bit GEMV kernel (48 u32/tile = 12 uint4/tile, 0 B LUT SMEM).
template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH = 10>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b6_alu_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* residual_ptr,
    void* __restrict__ y_out,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int res_dtype_code,
    int out_dtype_code,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0) {
    (void)trellis_depth;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 12;  // 192 B / 16 B

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;

    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    if constexpr ((K_WARPS == 2 || K_WARPS == 4) && ROW_UNROLL == 2) {
        __shared__ float sh_kred[GEMV_V3_WARPS_PER_BLOCK][2][4];
        constexpr int PAIRS_PER_CTA = GEMV_V3_WARPS_PER_BLOCK / K_WARPS;
        const int pair_id = w / K_WARPS;
        const int kw = w % K_WARPS;
        const int chunk_g = (n_groups / K_WARPS) & ~3;
        const int g_start = kw * chunk_g;
        const int g_end = (kw == K_WARPS - 1) ? n_groups : (g_start + chunk_g);
        const int total_pairs = total_blocks >> 1;
        const int pair_idx = static_cast<int>(blockIdx.x) * PAIRS_PER_CTA + pair_id;
        const int p0 = pair_idx * 2;
        const bool active = (pair_idx < total_pairs);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (active) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups + g_start;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem + g_start;
            const int32_t* xbias_ptr = (x_bias_gmem != nullptr)
                ? (x_bias_gmem + static_cast<int64_t>(g_start) * BLOCKS64_PER_GROUP)
                : nullptr;
            const uint4* xm_u4 = x_u4_base + static_cast<int64_t>(g_start) * SUBSPACE_U4;
            int g = g_start;

            if (g + 3 < g_end) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                uint4 c1_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_pdl_wait_dependents();

                #pragma unroll 1
                for (; g + 3 < g_end; g += 4) {
                    const bool has_next = (g + 7 < g_end);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 48 + lane);
                        n1_a = v3_ldg_weight_na_u4(ptr1 + 48 + lane);
                        if (lane < 16) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 80 + lane);
                            n1_b = v3_ldg_weight_na_u4(ptr1 + 80 + lane);
                        }
                    }

                    v3_b6_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);

                    c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                    ptr0 += 48; ptr1 += 48;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            } else {
                v3_pdl_wait_dependents();
            }

            for (; g < g_end; ++g) {
                const uint4 w0 = (lane < 12) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 12) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b6_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                ptr0 += 12; ptr1 += 12;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (kw > 0 && is_row_leader) {
                sh_kred[w][0][rr_lane] = acc0;
                sh_kred[w][1][rr_lane] = acc1;
            }
        } else {
            v3_pdl_wait_dependents();
        }
        __syncthreads();
        if (active && kw == 0 && is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][0][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
            const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
            if (r1 < out_features) {
                float tot = acc1;
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    tot += sh_kred[w + k][1][rr_lane];
                }
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                v3_store_typed(y_out, r1, tot, out_dtype_code);
            }
        }
        v3_pdl_trigger_launch_completion();
        return;
    }

    const int stride_p = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * ROW_UNROLL;
    bool pdl_synced = false;
    #pragma unroll 1
    for (int p0 = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * ROW_UNROLL;
         p0 < total_blocks;
         p0 += stride_p) {
        if constexpr (ROW_UNROLL == 2) {
            if (p0 + 1 < total_blocks) {
                const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
                const int64_t base1 = base0 + n_groups;
                const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
                const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
                int64_t sc0 = base0;
                int64_t sc1 = base1;
                const float* xsc_ptr = x_scales_gmem;
                const int32_t* xbias_ptr = x_bias_gmem;
                const uint4* xm_u4 = x_u4_base;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int g = 0;

                if (g + 3 < n_groups) {
                    uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                    uint4 c0_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                    uint4 c1_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    if (!pdl_synced) {
                        v3_pdl_wait_dependents();
                        pdl_synced = true;
                    }

                    #pragma unroll 1
                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                        uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next) {
                            n0_a = v3_ldg_weight_na_u4(ptr0 + 48 + lane);
                            n1_a = v3_ldg_weight_na_u4(ptr1 + 48 + lane);
                            if (lane < 16) {
                                n0_b = v3_ldg_weight_na_u4(ptr0 + 80 + lane);
                                n1_b = v3_ldg_weight_na_u4(ptr1 + 80 + lane);
                            }
                        }

                        v3_b6_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                            c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                            tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);

                        c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                        ptr0 += 48; ptr1 += 48;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                        xm_u4 += 4 * SUBSPACE_U4;
                    }
                } else if (!pdl_synced) {
                    v3_pdl_wait_dependents();
                    pdl_synced = true;
                }

                for (; g < n_groups; ++g) {
                    const uint4 w0 = (lane < 12) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 w1 = (lane < 12) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    v3_b6_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                    ptr0 += 12; ptr1 += 12;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                    xm_u4 += SUBSPACE_U4;
                }

                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
                #pragma unroll
                for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
                if (is_row_leader) {
                    const int r0 = p0 * TILE_ROWS + rr_lane;
                    if (r0 < out_features) {
                        float tot = acc0;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                        v3_store_typed(y_out, r0, tot, out_dtype_code);
                    }
                    const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                    if (r1 < out_features) {
                        float tot = acc1;
                        if (svh != nullptr) tot *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                        if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r1, res_dtype_code);
                        v3_store_typed(y_out, r1, tot, out_dtype_code);
                    }
                }
                continue;
            }
        }

        // Single tile-row path (ROW_UNROLL == 1 or odd total_blocks tail)
        const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
        const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
        int64_t sc0 = base0;
        const float* xsc_ptr = x_scales_gmem;
        const int32_t* xbias_ptr = x_bias_gmem;
        const uint4* xm_u4 = x_u4_base;
        float acc0 = 0.0f;
        int g = 0;

        if (g + 3 < n_groups) {
            uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
            uint4 c0_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            if (!pdl_synced) {
                v3_pdl_wait_dependents();
                pdl_synced = true;
            }

            #pragma unroll 1
            for (; g + 3 < n_groups; g += 4) {
                const bool has_next = (g + 7 < n_groups);
                uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    n0_a = v3_ldg_weight_na_u4(ptr0 + 48 + lane);
                    if (lane < 16) {
                        n0_b = v3_ldg_weight_na_u4(ptr0 + 80 + lane);
                    }
                }

                v3_b6_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    c0_a, c0_b, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);

                c0_a = n0_a; c0_b = n0_b;
                ptr0 += 48;
                sc0 += 4;
                xsc_ptr += 4;
                if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                xm_u4 += 4 * SUBSPACE_U4;
            }
        } else if (!pdl_synced) {
            v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        for (; g < n_groups; ++g) {
            const uint4 w0 = (lane < 12) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
            v3_b6_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                w0, xm_u4, xsc_ptr, tile_scales, sc0,
                tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
            ptr0 += 12;
            sc0 += 1;
            xsc_ptr += 1;
            if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
            xm_u4 += SUBSPACE_U4;
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        #pragma unroll
        for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        }
        if (is_row_leader) {
            const int r0 = p0 * TILE_ROWS + rr_lane;
            if (r0 < out_features) {
                float tot = acc0;
                if (svh != nullptr) tot *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                if (residual_ptr != nullptr) tot += v3_load_typed(residual_ptr, r0, res_dtype_code);
                v3_store_typed(y_out, r0, tot, out_dtype_code);
            }
        }
    }
    if (!pdl_synced) {
        v3_pdl_wait_dependents();
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, int BITS, int MIN_BLOCKS, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS = 1, int L_DEPTH = 0>
static inline void v3_prefer_smem_carveout_once(cudaStream_t stream, int carveout_pct = 100) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, BITS, MIN_BLOCKS, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b4_alu_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_alu_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b3_alu_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b3_alu_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH>
static inline void v3_prefer_b4_alu_batched_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_alu_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH>
static inline void v3_prefer_b3_alu_batched_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b3_alu_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b2_alu_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b2_alu_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b5_alu_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b5_alu_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b6_alu_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b6_alu_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int L_DEPTH>
static inline void v3_prefer_b4_alu_streamk_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_alu_streamk_kernel<SUBSPACE_DIM, SCALES_FP16, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int L_DEPTH>
static inline void v3_prefer_b3_alu_streamk_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b3_alu_streamk_kernel<SUBSPACE_DIM, SCALES_FP16, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH>
static inline void v3_prefer_b4_alu_streamk_batched_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH, int L_DEPTH>
static inline void v3_prefer_b3_alu_streamk_batched_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b3_alu_streamk_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int ROW_UNROLL, int K_WARPS, int L_DEPTH>
static inline void v3_prefer_b4_lut1k_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_lut1k_kernel<SUBSPACE_DIM, SCALES_FP16, ROW_UNROLL, K_WARPS, L_DEPTH>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 15);
            configured = true;
        }
    }
}

enum class V3B4Mode {
    AUTO = 0,
    ALU = 1,
    LUT1K = 2,
    PAIR32 = 3,
};

static inline V3B4Mode v3_get_b4_mode() {
    static const V3B4Mode mode = []() {
        const char* env = std::getenv("MATE_B4_MODE");
        if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0) {
            return V3B4Mode::AUTO;
        }
        if (std::strcmp(env, "alu") == 0) return V3B4Mode::ALU;
        if (std::strcmp(env, "lut1k") == 0) return V3B4Mode::LUT1K;
        if (std::strcmp(env, "pair32") == 0) return V3B4Mode::PAIR32;
        return V3B4Mode::AUTO;
    }();
    return mode;
}

static inline V3B4Mode v3_resolve_b4_path(
    int eff_sm, int trellis_depth, bool ih4_valid, int64_t matrix_elems) {
    (void)matrix_elems;
    const V3B4Mode req = v3_get_b4_mode();
    if (req == V3B4Mode::ALU) {
        return (ih4_valid && trellis_depth == 10) ? V3B4Mode::ALU : V3B4Mode::LUT1K;
    }
    if (req == V3B4Mode::LUT1K) {
        return V3B4Mode::LUT1K;
    }
    if (req == V3B4Mode::PAIR32) {
        return V3B4Mode::PAIR32;
    }
    if (eff_sm >= 100) {
        return (ih4_valid && trellis_depth == 10) ? V3B4Mode::ALU : V3B4Mode::LUT1K;
    }
    if (ih4_valid && trellis_depth == 10) {
        return V3B4Mode::ALU;
    }
    return V3B4Mode::PAIR32;
}

static inline int v3_balanced_persistent_grid(int work_ctas, int eff_sm, int max_mult) {
    const int cap = eff_sm * max_mult;
    if (work_ctas <= cap) return work_ctas;
    const int min_m = (max_mult >= 6) ? (max_mult - 2) : ((max_mult >= 4) ? 3 : 2);
    int best_gx = cap;
    int best_load = max_mult * ((work_ctas + cap - 1) / cap);
    for (int m = max_mult - 1; m >= min_m; --m) {
        const int cand = eff_sm * m;
        const int iters = (work_ctas + cand - 1) / cand;
        const int load = m * iters;
        if (load < best_load) {
            best_load = load;
            best_gx = cand;
        }
    }
    return best_gx;
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int L_DEPTH>
static void dispatch_trellis_gemv_v3_i8_bits_l(
    int total_blocks,
    int sm_count,
    bool use_pdl,
    V3B4Mode b4_path,
    uint32_t ih4_mult,
    const uint2* x_i8_gmem,
    const float* x_scales_gmem,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const uint16_t* pair_lut_gmem,
    const uint8_t* state_lut_gmem,
    const void* res_ptr,
    void* y_out,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code,
    cudaStream_t stream,
    const int32_t* x_bias_gmem = nullptr,
    const void* svh = nullptr,
    int svh_dtype_code = 0,
    int dev_major = 0) {
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_ctas = (total_blocks + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    const int pair_ctas = ((total_blocks + 1) / 2 + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    const int quad_ctas = ((total_blocks + 3) / 4 + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    // U16 rho-aware dispatch: Ampere/Ada/Hopper (sm_80/sm_89/sm_90) have lower
    // compute-to-bandwidth ratio rho and hit a 1-warp/row instruction-issue cliff
    // on mid-size matrices; prefer ROW_UNROLL=2 / K_WARPS>=2 when blocks allow,
    // while Blackwell (dev_major >= 12) preserves high-occupancy scheduling.
    const bool rho_avoid_1warp_cliff = (dev_major == 8 || dev_major == 9);
    const int kw4_max_blocks = (eff_sm >= 100) ? 3072 : 1280;
    const int kw2_max_blocks = rho_avoid_1warp_cliff
        ? ((eff_sm >= 100) ? 8192 : 4096)
        : ((eff_sm >= 100) ? 8192 : 3072);
    const int pair_row_threshold = (rho_avoid_1warp_cliff && (dev_major < 12))
        ? ((eff_sm * 8 < 2048) ? (eff_sm * 8) : 2048)
        : 2048;
    const bool use_kw4 = (total_blocks <= kw4_max_blocks) && ((total_blocks & 1) == 0) && (n_groups >= 32);
    const int kw4_ctas = total_blocks >> 1;
    const bool use_kw2 = (total_blocks > kw4_max_blocks) && (total_blocks <= kw2_max_blocks) && ((total_blocks & 1) == 0) && (n_groups >= 16);
    const int kw2_ctas = ((total_blocks >> 1) + 1) >> 1;
    const dim3 block(GEMV_V3_BLOCK_THREADS, 1u, 1u);

    if (bits == 2) {
        bool launched_b2_alu = false;
        if constexpr (L_DEPTH == 10) {
            if (b4_path == V3B4Mode::ALU) {
                const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
                const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
                const int alu_wave_cap = eff_sm * 8;
                const bool alu_use_kw4 = use_kw4 && (kw4_ctas <= alu_wave_cap);
                const bool alu_use_kw2 =
                    (!alu_use_kw4) &&
                    ((total_blocks & 1) == 0) &&
                    (n_groups >= 16) &&
                    (total_blocks <= kw2_max_blocks) &&
                    (kw2_ctas <= alu_wave_cap);
                if (alu_use_kw4) {
                    v3_prefer_b2_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b2_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>,
                        dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code);
                } else if (alu_use_kw2) {
                    v3_prefer_b2_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b2_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>,
                        dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code);
                } else if (total_blocks > pair_row_threshold) {
                    v3_prefer_b2_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>(stream);
                    const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b2_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>,
                        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code);
                } else {
                    v3_prefer_b2_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>(stream);
                    const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b2_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>,
                        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code);
                }
                launched_b2_alu = true;
            }
        }
        if (!launched_b2_alu) {
            // Exact 8192 B uint16_t pair_smem (L=10) when K_WARPS==1 -> fits 8 CTAs/SM in 64 KB carveout.
            // K_WARPS>1 adds 128 B sh_kred (8320 B -> 7 CTAs/SM in 64 KB carveout).
            const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 2)) * sizeof(uint16_t);
            if (use_kw4) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 4, L_DEPTH>(stream, 50);
                const int gx = v3_balanced_persistent_grid(kw4_ctas, eff_sm, 7);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 4, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else if (use_kw2) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 2, L_DEPTH>(stream, 50);
                const int gx = v3_balanced_persistent_grid(kw2_ctas, eff_sm, 7);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 2, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else if (total_blocks >= 4096 && ((total_blocks & 3) == 0)) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 2, 4, SCALES_FP16, 4, 1, L_DEPTH>(stream, 50);
                const int gx = v3_balanced_persistent_grid(quad_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 2, 4, SCALES_FP16, 4, 1, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else if (total_blocks > pair_row_threshold) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 1, L_DEPTH>(stream, 50);
                const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 2, 4, SCALES_FP16, 2, 1, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 2, 4, SCALES_FP16, 1, 1, L_DEPTH>(stream, 50);
                const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 2, 4, SCALES_FP16, 1, 1, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            }
        }
    } else if (bits == 3) {
        bool launched_b3_alu = false;
        if constexpr (L_DEPTH == 10) {
            if (b4_path == V3B4Mode::ALU) {
                const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
                const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
                const int total_pairs = total_blocks >> 1;
                const int units_per_pair = (n_groups + 3) >> 2;
                const int64_t total_units = static_cast<int64_t>(total_pairs) * units_per_pair;
                const bool use_streamk =
                    v3_streamk_enabled(eff_sm, dev_major) &&
                    ((total_blocks & 1) == 0) &&
                    (total_pairs > 0) &&
                    (total_pairs <= V3_STREAMK_MAX_PAIRS) &&
                    (total_units >= 4);
                const int alu_wave_cap = eff_sm * 8;
                const bool alu_use_kw4 = use_kw4 && (kw4_ctas <= alu_wave_cap);
                const bool alu_use_kw2 =
                    (!alu_use_kw4) &&
                    ((total_blocks & 1) == 0) &&
                    (n_groups >= 16) &&
                    (total_blocks <= kw2_max_blocks) &&
                    (kw2_ctas <= alu_wave_cap);
                if (use_streamk) {
                    constexpr int occ_ctas = 6;
                    const int64_t max_ctas_i64 = total_units / 4;
                    int gx = eff_sm * occ_ctas;
                    if (static_cast<int64_t>(gx) > max_ctas_i64) {
                        const int max_ctas = static_cast<int>(max_ctas_i64);
                        gx = (max_ctas >= eff_sm) ? ((max_ctas / eff_sm) * eff_sm) : max_ctas;
                    }
                    if (gx < 1) gx = 1;
                    const int scratch_slot = v3_next_streamk_slot();
                    v3_prefer_b3_alu_streamk_carveout_once<SUBSPACE_DIM, SCALES_FP16, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_streamk_kernel<SUBSPACE_DIM, SCALES_FP16, 10>,
                        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                        total_pairs, units_per_pair, scratch_slot, x_bias_gmem, svh, svh_dtype_code);
                } else if (alu_use_kw4) {
                    v3_prefer_b3_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>,
                        dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                        x_bias_gmem, svh, svh_dtype_code);
                } else if (alu_use_kw2) {
                    v3_prefer_b3_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>,
                        dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                        x_bias_gmem, svh, svh_dtype_code);
                } else if (total_blocks > pair_row_threshold) {
                    v3_prefer_b3_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>(stream);
                    const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>,
                        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                        x_bias_gmem, svh, svh_dtype_code);
                } else {
                    v3_prefer_b3_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>(stream);
                    const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>,
                        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                        x_bias_gmem, svh, svh_dtype_code);
                }
                launched_b3_alu = true;
            }
        }
        if (!launched_b3_alu) {
            const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 3)) * sizeof(uint16_t);
            if (use_kw4) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 4, L_DEPTH>(stream, 100);
                const int gx = v3_balanced_persistent_grid(kw4_ctas, eff_sm, 4);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 4, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else if (use_kw2) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 2, L_DEPTH>(stream, 100);
                const int gx = v3_balanced_persistent_grid(kw2_ctas, eff_sm, 4);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 2, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else if (total_blocks > pair_row_threshold) {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 1, L_DEPTH>(stream, 100);
                const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 4);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 3, 4, SCALES_FP16, 2, 1, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            } else {
                v3_prefer_smem_carveout_once<SUBSPACE_DIM, 3, 5, SCALES_FP16, 1, 1, L_DEPTH>(stream, 100);
                const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 5);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 3, 5, SCALES_FP16, 1, 1, L_DEPTH>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                    x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
            }
        }
    } else if (bits == 5) {
        if constexpr (L_DEPTH == 10) {
            const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
            const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
            const int alu_wave_cap = eff_sm * 8;
            const bool alu_use_kw4 = use_kw4 && (kw4_ctas <= alu_wave_cap);
            const bool alu_use_kw2 =
                (!alu_use_kw4) &&
                ((total_blocks & 1) == 0) &&
                (n_groups >= 16) &&
                (total_blocks <= kw2_max_blocks) &&
                (kw2_ctas <= alu_wave_cap);
            if (alu_use_kw4) {
                v3_prefer_b5_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>(stream);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b5_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>,
                    dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else if (alu_use_kw2) {
                v3_prefer_b5_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>(stream);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b5_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>,
                    dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else if (total_blocks > pair_row_threshold) {
                v3_prefer_b5_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>(stream);
                const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b5_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else {
                v3_prefer_b5_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>(stream);
                const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b5_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            }
        }
    } else if (bits == 6) {
        if constexpr (L_DEPTH == 10) {
            const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
            const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
            const int alu_wave_cap = eff_sm * 8;
            const bool alu_use_kw4 = use_kw4 && (kw4_ctas <= alu_wave_cap);
            const bool alu_use_kw2 =
                (!alu_use_kw4) &&
                ((total_blocks & 1) == 0) &&
                (n_groups >= 16) &&
                (total_blocks <= kw2_max_blocks) &&
                (kw2_ctas <= alu_wave_cap);
            if (alu_use_kw4) {
                v3_prefer_b6_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>(stream);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b6_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, 10>,
                    dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else if (alu_use_kw2) {
                v3_prefer_b6_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>(stream);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b6_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, 10>,
                    dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else if (total_blocks > pair_row_threshold) {
                v3_prefer_b6_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>(stream);
                const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b6_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, 10>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            } else {
                v3_prefer_b6_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>(stream);
                const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
                v3_launch_pdl(
                    trellis_gemv_v3_i8_b6_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, 10>,
                    dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                    x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                    out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                    x_bias_gmem, svh, svh_dtype_code);
            }
        }
    } else if (b4_path == V3B4Mode::ALU) {
        const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
        const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
        const int total_pairs = total_blocks >> 1;
        const int units_per_pair = (n_groups + 3) >> 2;
        const int64_t total_units = static_cast<int64_t>(total_pairs) * units_per_pair;
        const bool use_streamk =
            v3_streamk_enabled(eff_sm, dev_major) &&
            ((total_blocks & 1) == 0) &&
            (total_pairs > 0) &&
            (total_pairs <= V3_STREAMK_MAX_PAIRS) &&
            (total_units >= 4);
        const int alu_wave_cap = eff_sm * 8;
        const bool alu_use_kw4 = use_kw4 && (kw4_ctas <= alu_wave_cap);
        const bool alu_use_kw2 =
            (!alu_use_kw4) &&
            ((total_blocks & 1) == 0) &&
            (n_groups >= 16) &&
            (total_blocks <= kw2_max_blocks) &&
            (kw2_ctas <= alu_wave_cap);
        if (use_streamk) {
            constexpr int occ_ctas = 6;
            const int64_t max_ctas_i64 = total_units / 4;
            int gx = eff_sm * occ_ctas;
            if (static_cast<int64_t>(gx) > max_ctas_i64) {
                const int max_ctas = static_cast<int>(max_ctas_i64);
                gx = (max_ctas >= eff_sm) ? ((max_ctas / eff_sm) * eff_sm) : max_ctas;
            }
            if (gx < 1) gx = 1;
            const int scratch_slot = v3_next_streamk_slot();
            v3_prefer_b4_alu_streamk_carveout_once<SUBSPACE_DIM, SCALES_FP16, L_DEPTH>(stream);
            // Double-buffered scratch slots (0/1) make Stream-K PDL-safe and CUDA-Graph-safe.
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_alu_streamk_kernel<SUBSPACE_DIM, SCALES_FP16, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                total_pairs, units_per_pair, scratch_slot, x_bias_gmem, svh, svh_dtype_code);
        } else if (alu_use_kw4) {
            v3_prefer_b4_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, L_DEPTH>,
                dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                x_bias_gmem, svh, svh_dtype_code);
        } else if (alu_use_kw2) {
            v3_prefer_b4_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, L_DEPTH>,
                dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                x_bias_gmem, svh, svh_dtype_code);
        } else if (total_blocks > pair_row_threshold) {
            v3_prefer_b4_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, L_DEPTH>(stream);
            const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                x_bias_gmem, svh, svh_dtype_code);
        } else {
            v3_prefer_b4_alu_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, L_DEPTH>(stream);
            const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 8);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_alu_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                out_features, padded_in, trellis_depth, ih4_mult, res_dtype_code, out_dtype_code,
                x_bias_gmem, svh, svh_dtype_code);
        }
    } else if (b4_path == V3B4Mode::LUT1K) {
        const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8_gmem);
        const uint2* packed_u2 = reinterpret_cast<const uint2*>(packed_u32);
        if (use_kw4) {
            v3_prefer_b4_lut1k_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 4, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_lut1k_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 4, L_DEPTH>,
                dim3(static_cast<unsigned int>(kw4_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u2, tile_scales, lut_f32, state_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else if (use_kw2) {
            v3_prefer_b4_lut1k_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 2, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_lut1k_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 2, L_DEPTH>,
                dim3(static_cast<unsigned int>(kw2_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u2, tile_scales, lut_f32, state_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else if (total_blocks > pair_row_threshold) {
            v3_prefer_b4_lut1k_carveout_once<SUBSPACE_DIM, SCALES_FP16, 2, 1, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_lut1k_kernel<SUBSPACE_DIM, SCALES_FP16, 2, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(pair_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u2, tile_scales, lut_f32, state_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else {
            v3_prefer_b4_lut1k_carveout_once<SUBSPACE_DIM, SCALES_FP16, 1, 1, L_DEPTH>(stream);
            v3_launch_pdl(
                trellis_gemv_v3_i8_b4_lut1k_kernel<SUBSPACE_DIM, SCALES_FP16, 1, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(total_ctas), 1u, 1u), block, 0, stream, use_pdl,
                x_i8_u4, x_scales_gmem, packed_u2, tile_scales, lut_f32, state_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        }
    } else {
        // bits == 4 pair32 fallback (default when non-IH4 on eff_sm < 100 or MATE_B4_MODE=pair32)
        const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 4)) * sizeof(uint16_t);
        if (use_kw4) {
            v3_prefer_smem_carveout_once<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 4, L_DEPTH>(stream, 100);
            const int gx = v3_balanced_persistent_grid(kw4_ctas, eff_sm, 3);
            v3_launch_pdl(
                trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 4, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else if (use_kw2) {
            v3_prefer_smem_carveout_once<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 2, L_DEPTH>(stream, 100);
            const int gx = v3_balanced_persistent_grid(kw2_ctas, eff_sm, 3);
            v3_launch_pdl(
                trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 2, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else if (total_blocks > pair_row_threshold) {
            v3_prefer_smem_carveout_once<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 1, L_DEPTH>(stream, 100);
            const int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 3);
            v3_launch_pdl(
                trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 4, 3, SCALES_FP16, 2, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        } else {
            v3_prefer_smem_carveout_once<SUBSPACE_DIM, 4, 3, SCALES_FP16, 1, 1, L_DEPTH>(stream, 100);
            const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, 3);
            v3_launch_pdl(
                trellis_gemv_v3_i8_kernel<SUBSPACE_DIM, 4, 3, SCALES_FP16, 1, 1, L_DEPTH>,
                dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
                x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem, res_ptr, y_out,
                out_features, padded_in, trellis_depth, res_dtype_code, out_dtype_code);
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static void dispatch_trellis_gemv_v3_i8_bits(
    int total_blocks,
    int sm_count,
    bool use_pdl,
    V3B4Mode b4_path,
    uint32_t ih4_mult,
    const uint2* x_i8_gmem,
    const float* x_scales_gmem,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const uint16_t* pair_lut_gmem,
    const uint8_t* state_lut_gmem,
    const void* res_ptr,
    void* y_out,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code,
    cudaStream_t stream,
    const int32_t* x_bias_gmem = nullptr,
    const void* svh = nullptr,
    int svh_dtype_code = 0,
    int dev_major = 0) {
    if (trellis_depth == 10) {
        dispatch_trellis_gemv_v3_i8_bits_l<SUBSPACE_DIM, SCALES_FP16, 10>(
            total_blocks, sm_count, use_pdl, b4_path, ih4_mult,
            x_i8_gmem, x_scales_gmem, packed_u32, tile_scales,
            lut_f32, pair_lut_gmem, state_lut_gmem, res_ptr, y_out, out_features, padded_in,
            bits, trellis_depth, res_dtype_code, out_dtype_code, stream,
            x_bias_gmem, svh, svh_dtype_code, dev_major);
    } else {
        dispatch_trellis_gemv_v3_i8_bits_l<SUBSPACE_DIM, SCALES_FP16, 0>(
            total_blocks, sm_count, use_pdl, b4_path, ih4_mult,
            x_i8_gmem, x_scales_gmem, packed_u32, tile_scales,
            lut_f32, pair_lut_gmem, state_lut_gmem, res_ptr, y_out, out_features, padded_in,
            bits, trellis_depth, res_dtype_code, out_dtype_code, stream,
            x_bias_gmem, svh, svh_dtype_code, dev_major);
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16, int M_BATCH>
static void dispatch_trellis_gemv_v3_i8_batched_m(
    int total_blocks,
    int sm_count,
    bool use_pdl,
    uint32_t ih4_mult,
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* packed_u4,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    void* y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code,
    cudaStream_t stream,
    const int32_t* x_bias_gmem,
    const void* svh,
    int svh_dtype_code,
    bool allow_streamk = true,
    int dev_idx = -1) {
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const dim3 block(GEMV_V3_BLOCK_THREADS, 1u, 1u);

    if constexpr (M_BATCH == 4 || M_BATCH == 8 || M_BATCH == 16) {
        constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
        const int n_groups = padded_in / SUBSPACE_DIM;
        const int units_per_tile = (n_groups + 3) >> 2;
        const int64_t total_units = static_cast<int64_t>(total_blocks) * units_per_tile;
        if (allow_streamk && total_blocks > 0 && units_per_tile > 0 &&
            total_units >= GEMV_V3_WARPS_PER_BLOCK &&
            total_units <= 0x7FFFFFFFLL) {
            const int64_t req_floats = static_cast<int64_t>(total_blocks) * (TILE_ROWS * M_BATCH);
            const V3StreamKBatchedWorkspacePtrs ws =
                v3_get_streamk_batched_workspace(dev_idx, total_blocks, req_floats, stream);
            if (ws.accum != nullptr && ws.count != nullptr) {
                constexpr int occ_ctas = (M_BATCH <= 8) ? 6 : 4;
                const int64_t max_ctas_i64 = total_units / GEMV_V3_WARPS_PER_BLOCK;
                int gx_sk = eff_sm * occ_ctas;
                if (static_cast<int64_t>(gx_sk) > max_ctas_i64) {
                    const int max_ctas = static_cast<int>(max_ctas_i64);
                    gx_sk = (max_ctas >= eff_sm) ? ((max_ctas / eff_sm) * eff_sm) : max_ctas;
                }
                if (gx_sk < 1) gx_sk = 1;
                const int slot = v3_next_streamk_batched_slot();
                float* accum_slot = ws.accum + static_cast<int64_t>(slot) * ws.accum_slot_stride;
                int32_t* count_slot = ws.count + static_cast<int64_t>(slot) * ws.count_slot_stride;
                const dim3 grid_sk(static_cast<unsigned int>(gx_sk), 1u, 1u);
                if (bits == 3) {
                    v3_prefer_b3_alu_streamk_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b3_alu_streamk_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>,
                        grid_sk, block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        m_rows, out_features, padded_in, trellis_depth, ih4_mult,
                        res_dtype_code, out_dtype_code, total_blocks, units_per_tile,
                        accum_slot, count_slot, x_bias_gmem, svh, svh_dtype_code);
                } else if (trellis_depth == 10) {
                    v3_prefer_b4_alu_streamk_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>,
                        grid_sk, block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        m_rows, out_features, padded_in, trellis_depth, ih4_mult,
                        res_dtype_code, out_dtype_code, total_blocks, units_per_tile,
                        accum_slot, count_slot, x_bias_gmem, svh, svh_dtype_code);
                } else {
                    v3_prefer_b4_alu_streamk_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 0>(stream);
                    v3_launch_pdl(
                        trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 0>,
                        grid_sk, block, 0, stream, use_pdl,
                        x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
                        m_rows, out_features, padded_in, trellis_depth, ih4_mult,
                        res_dtype_code, out_dtype_code, total_blocks, units_per_tile,
                        accum_slot, count_slot, x_bias_gmem, svh, svh_dtype_code);
                }
                return;
            }
        }
    }

    const int total_ctas = (total_blocks + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    const int max_occ = (M_BATCH <= 4) ? 8 : 4;
    const int gx = v3_balanced_persistent_grid(total_ctas, eff_sm, max_occ);
    const dim3 grid(static_cast<unsigned int>(gx), 1u, 1u);

    if (bits == 3) {
        v3_prefer_b3_alu_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b3_alu_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>,
            grid, block, 0, stream, use_pdl,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, trellis_depth, ih4_mult,
            res_dtype_code, out_dtype_code, x_bias_gmem, svh, svh_dtype_code);
    } else if (trellis_depth == 10) {
        v3_prefer_b4_alu_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b4_alu_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 10>,
            grid, block, 0, stream, use_pdl,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, trellis_depth, ih4_mult,
            res_dtype_code, out_dtype_code, x_bias_gmem, svh, svh_dtype_code);
    } else {
        v3_prefer_b4_alu_batched_carveout_once<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 0>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b4_alu_batched_kernel<SUBSPACE_DIM, SCALES_FP16, M_BATCH, 0>,
            grid, block, 0, stream, use_pdl,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, trellis_depth, ih4_mult,
            res_dtype_code, out_dtype_code, x_bias_gmem, svh, svh_dtype_code);
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static void dispatch_trellis_gemv_v3_i8_batched(
    int total_blocks,
    int sm_count,
    bool use_pdl,
    uint32_t ih4_mult,
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* packed_u4,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    void* y_out,
    int m_rows,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    int res_dtype_code,
    int out_dtype_code,
    cudaStream_t stream,
    const int32_t* x_bias_gmem,
    const void* svh,
    int svh_dtype_code,
    int dev_idx = -1) {
    const bool want_streamk = v3_batched_streamk_requested();
    if (!want_streamk && m_rows <= 2) {
        dispatch_trellis_gemv_v3_i8_batched_m<SUBSPACE_DIM, SCALES_FP16, 2>(
            total_blocks, sm_count, use_pdl, ih4_mult,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, bits, trellis_depth,
            res_dtype_code, out_dtype_code, stream, x_bias_gmem, svh, svh_dtype_code,
            false, dev_idx);
    } else if (m_rows <= 4) {
        dispatch_trellis_gemv_v3_i8_batched_m<SUBSPACE_DIM, SCALES_FP16, 4>(
            total_blocks, sm_count, use_pdl, ih4_mult,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, bits, trellis_depth,
            res_dtype_code, out_dtype_code, stream, x_bias_gmem, svh, svh_dtype_code,
            want_streamk, dev_idx);
    } else if (m_rows <= 8) {
        dispatch_trellis_gemv_v3_i8_batched_m<SUBSPACE_DIM, SCALES_FP16, 8>(
            total_blocks, sm_count, use_pdl, ih4_mult,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, bits, trellis_depth,
            res_dtype_code, out_dtype_code, stream, x_bias_gmem, svh, svh_dtype_code,
            want_streamk, dev_idx);
    } else {
        dispatch_trellis_gemv_v3_i8_batched_m<SUBSPACE_DIM, SCALES_FP16, 16>(
            total_blocks, sm_count, use_pdl, ih4_mult,
            x_i8_u4, x_scales_gmem, packed_u4, tile_scales, lut_f32, res_ptr, y_out,
            m_rows, out_features, padded_in, bits, trellis_depth,
            res_dtype_code, out_dtype_code, stream, x_bias_gmem, svh, svh_dtype_code,
            want_streamk, dev_idx);
    }
}

torch::Tensor mate_cuda_trellis_gemv_v3_i8_preq(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual = c10::nullopt,
    c10::optional<torch::Tensor> x_bias = c10::nullopt,
    c10::optional<torch::Tensor> svh = c10::nullopt) {
    TORCH_CHECK(x_i8.is_cuda() && x_scales.is_cuda() && packed.is_cuda() &&
                tile_scales.is_cuda() && lut_f32.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x_i8.scalar_type() == torch::kChar, "x_i8 must be int8");
    TORCH_CHECK(x_scales.scalar_type() == torch::kFloat32, "x_scales must be float32");
    const bool scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    TORCH_CHECK(trellis_depth <= 10 && bits >= 2 && bits <= 6,
                "trellis_gemv_v3_i8_preq requires L <= 10 and bits in [2, 6]");

    c10::cuda::CUDAGuard device_guard(x_i8.device());
    auto xi_c = x_i8.contiguous();
    if ((reinterpret_cast<uintptr_t>(xi_c.data_ptr<int8_t>()) & 15u) != 0u) {
        xi_c = xi_c.clone();
    }
    auto xs_c = x_scales.contiguous();
    auto packed_c = packed.contiguous();
    if ((bits >= 2 && bits <= 6) &&
        ((reinterpret_cast<uintptr_t>(packed_c.data_ptr<uint8_t>()) & 15u) != 0u)) {
        packed_c = packed_c.clone();
    }
    auto scales_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    int64_t m_rows = 1;
    if (padded_in > 0) {
        TORCH_CHECK(xi_c.numel() % padded_in == 0, "x_i8 numel must be divisible by padded_in");
        m_rows = xi_c.numel() / padded_in;
    } else if (xi_c.dim() >= 2) {
        m_rows = xi_c.size(0);
    }
    TORCH_CHECK(m_rows >= 1, "x_i8 must have at least 1 row");

    const c10::ScalarType out_st = v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({m_rows, out_features}, x_i8.options().dtype(out_st));
    if (out_features == 0 || padded_in == 0) {
        y_out.zero_();
        return y_out;
    }
    TORCH_CHECK(xs_c.numel() >= m_rows * (padded_in / subspace_dim),
                "x_scales too small for batch size");

    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t ih4_mult = (a1_u32 << 16) | a0_u32;
    const bool ih4_valid = (ih4_mult == 0x165667B1u);
    // Non-IH4 5-bit/6-bit (or L != 10) must never allocate a 64 KB / 128 KB SMEM pair-LUT.
    if (m_rows == 1 && (bits == 5 || bits == 6) && (!ih4_valid || trellis_depth != 10)) {
        const int64_t n_groups_fb = padded_in / subspace_dim;
        auto x_rot_fb = (xi_c.view({1, n_groups_fb, subspace_dim}).to(torch::kFloat32) *
                         xs_c.view({1, n_groups_fb, 1})).reshape({1, padded_in}).contiguous();
        return mate_cuda_trellis_gemv_v3(
            x_rot_fb, packed_c, scales_c, lut_c, out_features, padded_in,
            bits, trellis_depth, a0, a1, subspace_dim, out_dtype_code, residual, false, svh);
    }

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.has_value() && residual.value().defined() && residual.value().numel() > 0) {
        res_c = residual.value().contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = v3_scalar_type_to_code(res_c.scalar_type());
    }

    torch::Tensor xb_c;
    const int32_t* x_bias_ptr = nullptr;
    if (x_bias.has_value() && x_bias.value().defined() && x_bias.value().numel() > 0) {
        const auto& xb_in = x_bias.value();
        TORCH_CHECK(xb_in.is_cuda(), "x_bias must be a CUDA tensor");
        TORCH_CHECK(xb_in.scalar_type() == torch::kInt32, "x_bias must be int32");
        TORCH_CHECK(xb_in.numel() >= m_rows * (padded_in / 64), "x_bias too small");
        xb_c = xb_in.contiguous();
        x_bias_ptr = xb_c.data_ptr<int32_t>();
    }

    torch::Tensor svh_c;
    const void* svh_ptr = nullptr;
    int svh_dtype_code = 0;
    if (svh.has_value() && svh.value().defined() && svh.value().numel() > 0) {
        const auto& s_in = svh.value();
        TORCH_CHECK(s_in.is_cuda(), "svh must be a CUDA tensor");
        TORCH_CHECK(s_in.numel() == out_features, "svh numel must match out_features");
        svh_c = s_in.contiguous();
        svh_ptr = svh_c.data_ptr();
        svh_dtype_code = v3_scalar_type_to_code(svh_c.scalar_type());
    }

    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = dev_prop->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const int dev_major = dev_prop->major;
    const int dev_idx = x_i8.device().index();
    const bool use_pdl = v3_device_supports_pdl(dev_major);

    if (m_rows > 1) {
        TORCH_CHECK(
            m_rows <= 16 && ih4_valid &&
            ((bits == 3 && trellis_depth == 10) || (bits == 4 && trellis_depth <= 10)),
            "batched trellis_gemv_v3_i8_preq requires 2 <= M <= 16, IH4 poly-ALU, and "
            "(bits == 3 with L == 10) or (bits == 4 with L <= 10)");
        const uint4* packed_u4 =
            reinterpret_cast<const uint4*>(packed_c.data_ptr<uint8_t>());
        const uint4* x_i8_u4 =
            reinterpret_cast<const uint4*>(xi_c.data_ptr<int8_t>());
        if (subspace_dim == 128) {
            if (scales_fp16) {
                dispatch_trellis_gemv_v3_i8_batched<128, true>(
                    static_cast<int>(total_blocks), sm_count, use_pdl, ih4_mult,
                    x_i8_u4, xs_c.data_ptr<float>(), packed_u4, scales_c.data_ptr(),
                    lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(),
                    static_cast<int>(m_rows), static_cast<int>(out_features),
                    static_cast<int>(padded_in), static_cast<int>(bits),
                    static_cast<int>(trellis_depth), res_dtype_code,
                    static_cast<int>(out_dtype_code), stream,
                    x_bias_ptr, svh_ptr, svh_dtype_code, dev_idx);
            } else {
                dispatch_trellis_gemv_v3_i8_batched<128, false>(
                    static_cast<int>(total_blocks), sm_count, use_pdl, ih4_mult,
                    x_i8_u4, xs_c.data_ptr<float>(), packed_u4, scales_c.data_ptr(),
                    lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(),
                    static_cast<int>(m_rows), static_cast<int>(out_features),
                    static_cast<int>(padded_in), static_cast<int>(bits),
                    static_cast<int>(trellis_depth), res_dtype_code,
                    static_cast<int>(out_dtype_code), stream,
                    x_bias_ptr, svh_ptr, svh_dtype_code, dev_idx);
            }
        } else {
            if (scales_fp16) {
                dispatch_trellis_gemv_v3_i8_batched<64, true>(
                    static_cast<int>(total_blocks), sm_count, use_pdl, ih4_mult,
                    x_i8_u4, xs_c.data_ptr<float>(), packed_u4, scales_c.data_ptr(),
                    lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(),
                    static_cast<int>(m_rows), static_cast<int>(out_features),
                    static_cast<int>(padded_in), static_cast<int>(bits),
                    static_cast<int>(trellis_depth), res_dtype_code,
                    static_cast<int>(out_dtype_code), stream,
                    x_bias_ptr, svh_ptr, svh_dtype_code, dev_idx);
            } else {
                dispatch_trellis_gemv_v3_i8_batched<64, false>(
                    static_cast<int>(total_blocks), sm_count, use_pdl, ih4_mult,
                    x_i8_u4, xs_c.data_ptr<float>(), packed_u4, scales_c.data_ptr(),
                    lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(),
                    static_cast<int>(m_rows), static_cast<int>(out_features),
                    static_cast<int>(padded_in), static_cast<int>(bits),
                    static_cast<int>(trellis_depth), res_dtype_code,
                    static_cast<int>(out_dtype_code), stream,
                    x_bias_ptr, svh_ptr, svh_dtype_code, dev_idx);
            }
        }
        return y_out;
    }

    const V3B4Mode b4_path = (bits == 5 || bits == 6)
        ? V3B4Mode::ALU
        : ((bits == 4 || bits == 3 || bits == 2)
            ? v3_resolve_b4_path(
                  eff_sm,
                  static_cast<int>(trellis_depth),
                  ih4_valid,
                  static_cast<int64_t>(out_features) * static_cast<int64_t>(padded_in))
            : V3B4Mode::PAIR32);
    const bool use_b23_alu =
        ((bits == 2 || bits == 3) && b4_path == V3B4Mode::ALU && ih4_valid && trellis_depth == 10);
    const bool svh_fused_in_kernel =
        ((bits == 4 || bits == 5 || bits == 6) && b4_path == V3B4Mode::ALU) ||
        (bits == 3 && use_b23_alu);
    const void* kernel_res_ptr = (svh_ptr != nullptr && !svh_fused_in_kernel) ? nullptr : res_ptr;
    const void* kernel_svh_ptr = svh_fused_in_kernel ? svh_ptr : nullptr;

    const uint16_t* pair_lut = nullptr;
    const uint8_t* state_lut = nullptr;
    if (((bits == 2 || bits == 3) && !use_b23_alu) || (bits == 4 && b4_path == V3B4Mode::PAIR32)) {
        pair_lut = v3_get_pair_lut_u16(
            lut_c, static_cast<int>(bits), static_cast<int>(trellis_depth), a0_u32, a1_u32, stream);
    } else if (bits == 4 && b4_path == V3B4Mode::LUT1K) {
        state_lut = v3_get_state_lut_u8(
            lut_c, static_cast<int>(trellis_depth), a0_u32, a1_u32, stream);
    }

    const uint32_t* packed_u32 =
        reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>());
    const uint2* x_i8_u2 = reinterpret_cast<const uint2*>(xi_c.data_ptr<int8_t>());

    if (subspace_dim == 128) {
        if (scales_fp16) {
            dispatch_trellis_gemv_v3_i8_bits<128, true>(
                static_cast<int>(total_blocks), sm_count, use_pdl, b4_path, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, state_lut,
                kernel_res_ptr, y_out.data_ptr(), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth),
                res_dtype_code, static_cast<int>(out_dtype_code), stream,
                x_bias_ptr, kernel_svh_ptr, svh_dtype_code, dev_major);
        } else {
            dispatch_trellis_gemv_v3_i8_bits<128, false>(
                static_cast<int>(total_blocks), sm_count, use_pdl, b4_path, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, state_lut,
                kernel_res_ptr, y_out.data_ptr(), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth),
                res_dtype_code, static_cast<int>(out_dtype_code), stream,
                x_bias_ptr, kernel_svh_ptr, svh_dtype_code, dev_major);
        }
    } else {
        if (scales_fp16) {
            dispatch_trellis_gemv_v3_i8_bits<64, true>(
                static_cast<int>(total_blocks), sm_count, use_pdl, b4_path, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, state_lut,
                kernel_res_ptr, y_out.data_ptr(), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth),
                res_dtype_code, static_cast<int>(out_dtype_code), stream,
                x_bias_ptr, kernel_svh_ptr, svh_dtype_code, dev_major);
        } else {
            dispatch_trellis_gemv_v3_i8_bits<64, false>(
                static_cast<int>(total_blocks), sm_count, use_pdl, b4_path, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, state_lut,
                kernel_res_ptr, y_out.data_ptr(), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth),
                res_dtype_code, static_cast<int>(out_dtype_code), stream,
                x_bias_ptr, kernel_svh_ptr, svh_dtype_code, dev_major);
        }
    }
    if (svh_ptr != nullptr && !svh_fused_in_kernel) {
        auto y_f32 = y_out.to(torch::kFloat32);
        y_f32.mul_(svh_c.to(torch::kFloat32).view({1, out_features}));
        if (res_ptr != nullptr) {
            y_f32.add_(res_c.reshape({1, out_features}).to(torch::kFloat32));
        }
        return y_f32.to(out_st);
    }
    return y_out;
}

torch::Tensor mate_cuda_trellis_gemv_v3_i8_batched_preq(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual = c10::nullopt,
    c10::optional<torch::Tensor> x_bias = c10::nullopt,
    c10::optional<torch::Tensor> svh = c10::nullopt) {
    return mate_cuda_trellis_gemv_v3_i8_preq(
        std::move(x_i8), std::move(x_scales), std::move(packed), std::move(tile_scales),
        std::move(lut_f32), out_features, padded_in, bits, trellis_depth, a0, a1,
        subspace_dim, out_dtype_code, std::move(residual), std::move(x_bias), std::move(svh));
}

torch::Tensor mate_cuda_trellis_gemv_v3_i8(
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual = c10::nullopt,
    c10::optional<torch::Tensor> svh = c10::nullopt) {
    const uint32_t a0_chk = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_chk = static_cast<uint32_t>(a1 & 0xFFFF);
    const bool ih4_56_ok = (((a1_chk << 16) | a0_chk) == 0x165667B1u) && (trellis_depth == 10);
    if (x_rot.size(0) != 1 || trellis_depth > 10 || bits < 2 || bits > 6 ||
        (bits >= 5 && !ih4_56_ok)) {
        return mate_cuda_trellis_gemv_v3(
            x_rot, packed, tile_scales, lut_f32, out_features, padded_in,
            bits, trellis_depth, a0, a1, subspace_dim, out_dtype_code, residual, false, svh);
    }
    TORCH_CHECK(x_rot.is_cuda() && packed.is_cuda() && tile_scales.is_cuda() && lut_f32.is_cuda(),
                "inputs must be CUDA tensors");
    const bool scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");

    c10::cuda::CUDAGuard device_guard(x_rot.device());
    auto x_c = x_rot.contiguous();
    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t n_blocks_64 = padded_in / 64;
    auto x_i8 = torch::empty({padded_in}, x_c.options().dtype(torch::kInt8));
    auto x_sc = torch::empty({n_groups}, x_c.options().dtype(torch::kFloat32));
    auto x_bias = torch::empty({n_blocks_64}, x_c.options().dtype(torch::kInt32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (subspace_dim == 128) {
        v3_quantize_x_i8_kernel<128><<<static_cast<unsigned int>(n_groups), 128, 0, stream>>>(
            x_c.data_ptr<float>(), x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            static_cast<int>(n_groups), x_bias.data_ptr<int32_t>());
    } else {
        v3_quantize_x_i8_kernel<64><<<static_cast<unsigned int>(n_groups), 64, 0, stream>>>(
            x_c.data_ptr<float>(), x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            static_cast<int>(n_groups), x_bias.data_ptr<int32_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return mate_cuda_trellis_gemv_v3_i8_preq(
        x_i8, x_sc, packed, tile_scales, lut_f32,
        out_features, padded_in, bits, trellis_depth, a0, a1,
        subspace_dim, out_dtype_code, residual, x_bias, svh);
}

// ===========================================================================
// Kernel 1C: mate_cuda_trellis_gemv_v3_i8_argmax_preq
//   - Fused lm_head GEMV + greedy argmax epilogue + optional in-place decode
//     step advance (token_id, pos, seq_len), avoiding 256-496 KB logit HBM
//     materialization and PyTorch argmax launch overhead.
//   - Per-CTA (max_val, max_idx) reduction into static 16 KB device scratch
//     (CUDA-Graph safe, zero per-call allocation) + 1-CTA final merge.
// ===========================================================================

static constexpr int V3_ARGMAX_MAX_CTAS = 2048;
static __device__ float g_v3_argmax_val[V3_ARGMAX_MAX_CTAS];
static __device__ int32_t g_v3_argmax_idx[V3_ARGMAX_MAX_CTAS];

__device__ __forceinline__ void v3_argmax_update(
    float& best_val, int32_t& best_idx, float cand_val, int32_t cand_idx) {
    if (cand_val > best_val || (cand_val == best_val && cand_idx < best_idx)) {
        best_val = cand_val;
        best_idx = cand_idx;
    }
}

__device__ __forceinline__ void v3_warp_reduce_argmax(
    float& best_val, int32_t& best_idx) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        v3_argmax_update(best_val, best_idx, ov, oi);
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b4_alu_argmax_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    const int32_t* x_bias_gmem = nullptr) {
    constexpr int L_DEPTH = 10;
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 8;

    __shared__ float sh_max_v[GEMV_V3_WARPS_PER_BLOCK];
    __shared__ int32_t sh_max_i[GEMV_V3_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const uint32_t depth_bits = 10u;
    const uint32_t b_off = 26u;
    const uint32_t shift_q6 = 18u;
    const uint32_t shift_q7 = 22u;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    #pragma unroll 1
    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c1 = v3_ldg_weight_na_u4(ptr1 + lane);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0 = v3_ldg_weight_na_u4(ptr0 + 32 + lane);
                        n1 = v3_ldg_weight_na_u4(ptr1 + 32 + lane);
                    }
                    v3_b4_alu_step_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                        depth_bits, w_scale_mul, acc0, acc1, xbias_ptr, local);
                    c0 = n0; c1 = n1;
                    ptr0 += 32; ptr1 += 32;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
                const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w1.w, prev_in_tile4);
                if (tile_id == 0) {
                    v3_b4_alu_tail_u4_row2<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        w0, w1, prev0, prev1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0, acc1,
                        xbias_ptr, local);
                }
                ptr0 += 8; ptr1 += 8;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) v3_argmax_update(best_val, best_idx, acc1, r1);
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0 = v3_ldg_weight_na_u4(ptr0 + lane);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0 = has_next ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    v3_b4_alu_step_u4_row1<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        c0, xm_u4, xsc_ptr, tile_scales, sc0,
                        tile_id, prev_in_tile4, ih4_mult, b_off, shift_q6, shift_q7,
                        depth_bits, w_scale_mul, acc0, xbias_ptr, local);
                    c0 = n0;
                    ptr0 += 32;
                    sc0 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w0.w, prev_in_tile4);
                if (tile_id == 0) {
                    v3_b4_alu_tail_u4_row1<L_DEPTH, SCALES_FP16, SUBSPACE_DIM>(
                        w0, prev0, xm_u4, xsc_ptr, tile_scales, sc0,
                        ih4_mult, b_off, shift_q6, shift_q7, depth_bits, w_scale_mul, acc0,
                        xbias_ptr, local);
                }
                ptr0 += 8;
                sc0 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b5_alu_argmax_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    const void* residual_ptr = nullptr,
    int res_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 10;

    __shared__ float sh_max_v[GEMV_V3_WARPS_PER_BLOCK];
    __shared__ int32_t sh_max_i[GEMV_V3_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    #pragma unroll 1
    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                uint4 c1_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 40 + lane);
                        n1_a = v3_ldg_weight_na_u4(ptr1 + 40 + lane);
                        if (lane < 8) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 72 + lane);
                            n1_b = v3_ldg_weight_na_u4(ptr1 + 72 + lane);
                        }
                    }
                    v3_b5_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                    c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                    ptr0 += 40; ptr1 += 40;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 10) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 10) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b5_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                ptr0 += 10; ptr1 += 10;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float v0 = acc0;
                    if (svh != nullptr) v0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) v0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v0, r0);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    float v1 = acc1;
                    if (svh != nullptr) v1 *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) v1 += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v1, r1);
                }
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 8) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 40 + lane);
                        if (lane < 8) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 72 + lane);
                        }
                    }
                    v3_b5_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, xm_u4, xsc_ptr, tile_scales, sc0,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
                    c0_a = n0_a; c0_b = n0_b;
                    ptr0 += 40;
                    sc0 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 10) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b5_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    w0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
                ptr0 += 10;
                sc0 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float v0 = acc0;
                    if (svh != nullptr) v0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) v0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v0, r0);
                }
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b6_alu_argmax_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    const int32_t* x_bias_gmem = nullptr,
    const void* __restrict__ svh = nullptr,
    int svh_dtype_code = 0,
    const void* residual_ptr = nullptr,
    int res_dtype_code = 0) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 12;

    __shared__ float sh_max_v[GEMV_V3_WARPS_PER_BLOCK];
    __shared__ int32_t sh_max_i[GEMV_V3_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int prev_in_tile4 = (lane & 24) | ((lane - 1) & 7);
    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + static_cast<int64_t>(tile_id) * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    #pragma unroll 1
    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1_a = v3_ldg_weight_na_u4(ptr1 + lane);
                uint4 c1_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 48 + lane);
                        n1_a = v3_ldg_weight_na_u4(ptr1 + 48 + lane);
                        if (lane < 16) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 80 + lane);
                            n1_b = v3_ldg_weight_na_u4(ptr1 + 80 + lane);
                        }
                    }
                    v3_b6_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, c1_a, c1_b, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                    c0_a = n0_a; c0_b = n0_b; c1_a = n1_a; c1_b = n1_b;
                    ptr0 += 48; ptr1 += 48;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 12) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 12) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b6_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr);
                ptr0 += 12; ptr1 += 12;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float v0 = acc0;
                    if (svh != nullptr) v0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) v0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v0, r0);
                }
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) {
                    float v1 = acc1;
                    if (svh != nullptr) v1 *= v3_to_f32_svh(svh, r1, svh_dtype_code);
                    if (residual_ptr != nullptr) v1 += v3_load_typed(residual_ptr, r1, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v1, r1);
                }
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0_a = v3_ldg_weight_na_u4(ptr0 + lane);
                uint4 c0_b = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll 1
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0_a = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n0_b = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        n0_a = v3_ldg_weight_na_u4(ptr0 + 48 + lane);
                        if (lane < 16) {
                            n0_b = v3_ldg_weight_na_u4(ptr0 + 80 + lane);
                        }
                    }
                    v3_b6_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                        c0_a, c0_b, xm_u4, xsc_ptr, tile_scales, sc0,
                        tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
                    c0_a = n0_a; c0_b = n0_b;
                    ptr0 += 48;
                    sc0 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 12) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b6_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    w0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, local, prev_in_tile4, ih4_mult, w_scale_mul, acc0, xbias_ptr);
                ptr0 += 12;
                sc0 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) {
                    float v0 = acc0;
                    if (svh != nullptr) v0 *= v3_to_f32_svh(svh, r0, svh_dtype_code);
                    if (residual_ptr != nullptr) v0 += v3_load_typed(residual_ptr, r0, res_dtype_code);
                    v3_argmax_update(best_val, best_idx, v0, r0);
                }
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b3_alu_argmax_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    const int32_t* x_bias_gmem = nullptr) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int BLOCKS64_PER_GROUP = SUBSPACE_DIM / 64;
    constexpr int U4_PER_TILE = 6;

    __shared__ float sh_max_v[GEMV_V3_WARPS_PER_BLOCK];
    __shared__ int32_t sh_max_i[GEMV_V3_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int mod4 = local & 3;
    const int tb = tile_id * 6;
    const int src_x = tb + ((local * 3 + 2) >> 2);
    const int src_y = tb + ((local * 3 + 1) >> 2);
    const int src_z = tb + ((local * 3) >> 2);
    const int src_w = tb + ((local == 0) ? 5 : (((local * 3) - 1) >> 2));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + tile_id * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                uint4 c1 = (lane < 24) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next && lane < 24) {
                        n0 = v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                        n1 = v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                    }
                    v3_b3_alu_step_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                        c0, c1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_x, src_y, src_z, src_w, mod4,
                        ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);
                    c0 = n0; c1 = n1;
                    ptr0 += 24; ptr1 += 24;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = (lane < 6) ? v3_ldg_weight_na_u4(ptr1 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b3_alu_tail_u4_row2<SCALES_FP16, SUBSPACE_DIM>(
                    w0, w1, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                    tile_id, src_x, src_y, src_z, src_w, mod4,
                    ih4_mult, w_scale_mul, acc0, acc1, xbias_ptr, local);
                ptr0 += 6; ptr1 += 6;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) v3_argmax_update(best_val, best_idx, acc1, r1);
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const int32_t* xbias_ptr = x_bias_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0 = (lane < 24) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    uint4 n0 = (has_next && lane < 24)
                        ? v3_ldg_weight_na_u4(ptr0 + 24 + lane)
                        : make_uint4(0u, 0u, 0u, 0u);
                    v3_b3_alu_step_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                        c0, xm_u4, xsc_ptr, tile_scales, sc0,
                        tile_id, src_x, src_y, src_z, src_w, mod4,
                        ih4_mult, w_scale_mul, acc0, xbias_ptr, local);
                    c0 = n0;
                    ptr0 += 24;
                    sc0 += 4;
                    xsc_ptr += 4;
                    if (xbias_ptr != nullptr) xbias_ptr += 4 * BLOCKS64_PER_GROUP;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 6) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b3_alu_tail_u4_row1<SCALES_FP16, SUBSPACE_DIM>(
                    w0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, src_x, src_y, src_z, src_w, mod4,
                    ih4_mult, w_scale_mul, acc0, xbias_ptr, local);
                ptr0 += 6;
                sc0 += 1;
                xsc_ptr += 1;
                if (xbias_ptr != nullptr) xbias_ptr += BLOCKS64_PER_GROUP;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, 8)
trellis_gemv_v3_i8_b2_alu_argmax_kernel(
    const uint4* x_i8_u4,
    const float* x_scales_gmem,
    const uint4* __restrict__ packed_u4,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    int out_features,
    int padded_in,
    uint32_t ih4_mult) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW_32 = SUBSPACE_DIM / 32;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int U4_PER_TILE = 4;

    __shared__ float sh_max_v[GEMV_V3_WARPS_PER_BLOCK];
    __shared__ int32_t sh_max_i[GEMV_V3_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int half_lane = lane & 15;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * v3_ldg_nc_f32(lut_f32);

    const int tile_id = lane >> 3;
    const int local = lane & 7;
    const int is_odd = local & 1;
    const int tb = tile_id * 4;
    const int src_a = tb + (local >> 1);
    const int src_w = is_odd ? src_a : (tb + (((local >> 1) + 3) & 3));

    const int x_u4_off = (local & (LANES_PER_ROW_32 - 1)) * 2;
    const int rr_lane = local / LANES_PER_ROW_32;
    const bool is_row_leader = (lane < 8) && ((lane & (LANES_PER_ROW_32 - 1)) == 0);
    const uint4* x_u4_base = x_i8_u4 + tile_id * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            const uint4* __restrict__ ptr1 = packed_u4 + base1 * U4_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                const uint4* __restrict__ ptr01 = (lane < 16) ? (ptr0 + half_lane) : (ptr1 + half_lane);
                uint4 c01 = v3_ldg_weight_na_u4(ptr01);
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    const uint4 n01 = has_next
                        ? v3_ldg_weight_na_u4(ptr01 + 16)
                        : make_uint4(0u, 0u, 0u, 0u);
                    v3_b2_alu_step_u4_row2<SCALES_FP16>(
                        c01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_a, src_w, is_odd,
                        ih4_mult, w_scale_mul, acc0, acc1);
                    c01 = n01;
                    ptr01 += 16;
                    sc0 += 4; sc1 += 4;
                    xsc_ptr += 4;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            if (g < n_groups) {
                ptr0 = packed_u4 + sc0 * U4_PER_TILE;
                ptr1 = packed_u4 + sc1 * U4_PER_TILE;
                for (; g < n_groups; ++g) {
                    const uint4 w01 = (lane < 4)
                        ? v3_ldg_weight_na_u4(ptr0 + lane)
                        : ((lane >= 16 && lane < 20)
                            ? v3_ldg_weight_na_u4(ptr1 + (lane - 16))
                            : make_uint4(0u, 0u, 0u, 0u));
                    v3_b2_alu_tail_u4_row2<SCALES_FP16>(
                        w01, xm_u4, xsc_ptr, tile_scales, sc0, sc1,
                        tile_id, src_a, src_w, is_odd,
                        ih4_mult, w_scale_mul, acc0, acc1);
                    ptr0 += 4; ptr1 += 4;
                    sc0 += 1; sc1 += 1;
                    xsc_ptr += 1;
                    xm_u4 += SUBSPACE_U4;
                }
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
                const int r1 = (p0 + 1) * TILE_ROWS + rr_lane;
                if (r1 < out_features) v3_argmax_update(best_val, best_idx, acc1, r1);
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint4* __restrict__ ptr0 = packed_u4 + base0 * U4_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            int g = 0;

            if (g + 3 < n_groups) {
                uint4 c0 = (lane < 16) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                for (; g + 3 < n_groups; g += 4) {
                    const bool has_next = (g + 7 < n_groups);
                    const uint4 n0 = (has_next && lane < 16)
                        ? v3_ldg_weight_na_u4(ptr0 + 16 + lane)
                        : make_uint4(0u, 0u, 0u, 0u);
                    v3_b2_alu_step_u4_row1<SCALES_FP16>(
                        c0, xm_u4, xsc_ptr, tile_scales, sc0,
                        tile_id, src_a, src_w, is_odd,
                        ih4_mult, w_scale_mul, acc0);
                    c0 = n0;
                    ptr0 += 16;
                    sc0 += 4;
                    xsc_ptr += 4;
                    xm_u4 += 4 * SUBSPACE_U4;
                }
            }
            for (; g < n_groups; ++g) {
                const uint4 w0 = (lane < 4) ? v3_ldg_weight_na_u4(ptr0 + lane) : make_uint4(0u, 0u, 0u, 0u);
                v3_b2_alu_tail_u4_row1<SCALES_FP16>(
                    w0, xm_u4, xsc_ptr, tile_scales, sc0,
                    tile_id, src_a, src_w, is_odd,
                    ih4_mult, w_scale_mul, acc0);
                ptr0 += 4;
                sc0 += 1;
                xsc_ptr += 1;
                xm_u4 += SUBSPACE_U4;
            }

            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
            #pragma unroll
            for (int offset = LANES_PER_ROW_32 >> 1; offset >= 1; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + rr_lane;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, int BITS, bool SCALES_FP16>
__global__ void __launch_bounds__(GEMV_V3_BLOCK_THREADS, (BITS == 2 ? 8 : (BITS == 3 ? 5 : 3)))
trellis_gemv_v3_i8_pair_argmax_kernel(
    const uint2* x_i8_gmem,
    const float* x_scales_gmem,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const uint16_t* __restrict__ pair_lut_gmem,
    int out_features,
    int padded_in,
    int trellis_depth) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;
    constexpr int LANES_PER_ROW_16 = SUBSPACE_DIM / 16;
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int SUBSPACE_U2 = SUBSPACE_DIM >> 3;
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;

    extern __shared__ uint16_t pair_smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;

    const int n_pairs = 1 << (trellis_depth + BITS);
    const int n_pairs_u4 = n_pairs >> 3;
    const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(pair_lut_gmem);
    uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(pair_smem);
    for (int i = tid; i < n_pairs_u4; i += GEMV_V3_BLOCK_THREADS) {
        dst_u4[i] = v3_ldg_nc_u4(src_u4 + i);
    }
    __syncthreads();

    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float w_scale_mul = is_ih4 ? ((510.0f / 127.0f) * lut0_val) : (max_abs * (1.0f / 127.0f));

    const uint32_t idx_bits = static_cast<uint32_t>(trellis_depth + BITS);
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int m_bits = trellis_depth - BITS;

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);
    const int prev_lane = (lane - 1) & 31;
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);

    const int half_id = lane >> 4;
    const int local = lane & 15;
    const int prev_in_tile = (lane & 16) | ((lane - 1) & 15);
    const int x_u4_off = local & (LANES_PER_ROW_16 - 1);
    const int rr_lane_16 = local / LANES_PER_ROW_16;
    const uint32_t b_off_16 = 32u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_b2_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_b2_q7 = 28u - static_cast<uint32_t>(m_bits);

    const int x_u2_off = lane & (LANES_PER_ROW - 1);
    const int rr_lane = lane / LANES_PER_ROW;
    const bool is_row_leader = (BITS == 2)
        ? (lane < 16 && (lane & (LANES_PER_ROW_16 - 1)) == 0)
        : ((lane & (LANES_PER_ROW - 1)) == 0);
    const int out_rr = (BITS == 2) ? rr_lane_16 : rr_lane;

    const int t1_0 = 24 + w0_idx;
    const int t1_1 = 24 + w1_idx;
    const int t2_0 = 16 + w0_idx;
    const int t2_1 = 16 + w1_idx;
    const int t3_0 = 8 + w0_idx;
    const int t3_1 = 8 + w1_idx;

    const uint2* x_u2_base = x_i8_gmem + x_u2_off;
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_i8_gmem) + half_id * SUBSPACE_U4 + x_u4_off;

    float best_val = -__int_as_float(0x7F800000);
    int32_t best_idx = 0x7FFFFFFF;

    const int p0_init = (static_cast<int>(blockIdx.x) * GEMV_V3_WARPS_PER_BLOCK + w) * 2;
    const int p0_step = static_cast<int>(gridDim.x) * GEMV_V3_WARPS_PER_BLOCK * 2;
    v3_pdl_wait_dependents();

    for (int p0 = p0_init; p0 < total_blocks; p0 += p0_step) {
        if (p0 + 1 < total_blocks) {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const int64_t base1 = base0 + n_groups;
            const uint32_t* __restrict__ ptr0 = packed_u32 + base0 * WORDS_PER_TILE;
            const uint32_t* __restrict__ ptr1 = packed_u32 + base1 * WORDS_PER_TILE;
            int64_t sc0 = base0;
            int64_t sc1 = base1;
            const float* xsc_ptr = x_scales_gmem;
            const uint2* xm = x_u2_base;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int g = 0;

            if constexpr (BITS == 2) {
                if (g + 1 < n_groups) {
                    uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                    for (; g + 1 < n_groups; g += 2) {
                        const bool has_next = (g + 3 < n_groups);
                        uint32_t n0_lo = has_next ? v3_ldg_weight_u32(ptr0 + 32 + lane) : 0u;
                        uint32_t n1_lo = has_next ? v3_ldg_weight_u32(ptr1 + 32 + lane) : 0u;
                        const uint4 xq = v3_ldg_act_u4(xm_u4);
                        const float xs = v3_ldg_act_f32(xsc_ptr + half_id) * w_scale_mul;
                        const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, c0_lo, prev_in_tile);
                        const int32_t ia0 = v3_b2_pair_dot16<0>(
                            p0_prev, c0_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc0 = fmaf(static_cast<float>(ia0),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + half_id) * xs, acc0);
                        const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, c1_lo, prev_in_tile);
                        const int32_t ia1 = v3_b2_pair_dot16<0>(
                            p1_prev, c1_lo, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc1 = fmaf(static_cast<float>(ia1),
                                    v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + half_id) * xs, acc1);
                        c0_lo = n0_lo; c1_lo = n1_lo;
                        ptr0 += 32; ptr1 += 32;
                        sc0 += 2; sc1 += 2;
                        xsc_ptr += 2;
                        xm_u4 += 2 * SUBSPACE_U4;
                    }
                }
            } else if constexpr (BITS == 3) {
                if (g + 3 < n_groups) {
                    uint32_t c0_w0 = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c0_w1 = v3_ldg_weight_u32(ptr0 + 32 + lane);
                    uint32_t c0_w2 = v3_ldg_weight_u32(ptr0 + 64 + lane);
                    uint32_t c1_w0 = v3_ldg_weight_u32(ptr1 + lane);
                    uint32_t c1_w1 = v3_ldg_weight_u32(ptr1 + 32 + lane);
                    uint32_t c1_w2 = v3_ldg_weight_u32(ptr1 + 64 + lane);
                    for (; g + 3 < n_groups; g += 4) {
                        const bool has_next = (g + 7 < n_groups);
                        uint32_t n0_w0 = 0u, n0_w1 = 0u, n0_w2 = 0u;
                        uint32_t n1_w0 = 0u, n1_w1 = 0u, n1_w2 = 0u;
                        if (has_next) {
                            const uint32_t* p0_n = ptr0 + 96;
                            const uint32_t* p1_n = ptr1 + 96;
                            n0_w0 = v3_ldg_weight_u32(p0_n + lane);
                            n0_w1 = v3_ldg_weight_u32(p0_n + 32 + lane);
                            n0_w2 = v3_ldg_weight_u32(p0_n + 64 + lane);
                            n1_w0 = v3_ldg_weight_u32(p1_n + lane);
                            n1_w1 = v3_ldg_weight_u32(p1_n + 32 + lane);
                            n1_w2 = v3_ldg_weight_u32(p1_n + 64 + lane);
                        }
                        {
                            const uint2 xa = v3_ldg_act_u2(&xm[0]);
                            const float xs = v3_ldg_act_f32(xsc_ptr + 0) * w_scale_mul;
                            const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c0_w0, w1_idx), b_off);
                            int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0a, idx_bits)]), xa.x, 0);
                            ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0a, idx_bits)]), xa.y, ia0);
                            acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 0) * xs, acc0);
                            const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w0, w0_idx), __shfl_sync(0xFFFFFFFFu, c1_w0, w1_idx), b_off);
                            int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w1a, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w1a, idx_bits)]), xa.x, 0);
                            ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w1a, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w1a, idx_bits)]), xa.y, ia1);
                            acc1 = fmaf(static_cast<float>(ia1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 0) * xs, acc1);
                        }
                        {
                            const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                            const float xs = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;
                            const uint32_t r0_b0l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_0 & 31);
                            const uint32_t r0_b0h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_0 & 31);
                            const uint32_t r0_b0 = (t1_0 < 32) ? r0_b0l : r0_b0h;
                            const uint32_t r0_b1l = __shfl_sync(0xFFFFFFFFu, c0_w0, t1_1 & 31);
                            const uint32_t r0_b1h = __shfl_sync(0xFFFFFFFFu, c0_w1, t1_1 & 31);
                            const uint32_t r0_b1 = (t1_1 < 32) ? r0_b1l : r0_b1h;
                            const uint32_t w0b = v3_funnelshift_r(r0_b0, r0_b1, b_off);
                            int32_t ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0b, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0b, idx_bits)]), xb.x, 0);
                            ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0b, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0b, idx_bits)]), xb.y, ib0);
                            acc0 = fmaf(static_cast<float>(ib0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs, acc0);
                            const uint32_t r1_b0l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_0 & 31);
                            const uint32_t r1_b0h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_0 & 31);
                            const uint32_t r1_b0 = (t1_0 < 32) ? r1_b0l : r1_b0h;
                            const uint32_t r1_b1l = __shfl_sync(0xFFFFFFFFu, c1_w0, t1_1 & 31);
                            const uint32_t r1_b1h = __shfl_sync(0xFFFFFFFFu, c1_w1, t1_1 & 31);
                            const uint32_t r1_b1 = (t1_1 < 32) ? r1_b1l : r1_b1h;
                            const uint32_t w1b = v3_funnelshift_r(r1_b0, r1_b1, b_off);
                            int32_t ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w1b, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w1b, idx_bits)]), xb.x, 0);
                            ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w1b, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w1b, idx_bits)]), xb.y, ib1);
                            acc1 = fmaf(static_cast<float>(ib1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs, acc1);
                        }
                        {
                            const uint2 xc = v3_ldg_act_u2(&xm[2 * SUBSPACE_U2]);
                            const float xs = v3_ldg_act_f32(xsc_ptr + 2) * w_scale_mul;
                            const uint32_t r0_c0l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_0 & 31);
                            const uint32_t r0_c0h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_0 & 31);
                            const uint32_t r0_c0 = (t2_0 < 32) ? r0_c0l : r0_c0h;
                            const uint32_t r0_c1l = __shfl_sync(0xFFFFFFFFu, c0_w1, t2_1 & 31);
                            const uint32_t r0_c1h = __shfl_sync(0xFFFFFFFFu, c0_w2, t2_1 & 31);
                            const uint32_t r0_c1 = (t2_1 < 32) ? r0_c1l : r0_c1h;
                            const uint32_t w0c = v3_funnelshift_r(r0_c0, r0_c1, b_off);
                            int32_t ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0c, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0c, idx_bits)]), xc.x, 0);
                            ic0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0c, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0c, idx_bits)]), xc.y, ic0);
                            acc0 = fmaf(static_cast<float>(ic0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 2) * xs, acc0);
                            const uint32_t r1_c0l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_0 & 31);
                            const uint32_t r1_c0h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_0 & 31);
                            const uint32_t r1_c0 = (t2_0 < 32) ? r1_c0l : r1_c0h;
                            const uint32_t r1_c1l = __shfl_sync(0xFFFFFFFFu, c1_w1, t2_1 & 31);
                            const uint32_t r1_c1h = __shfl_sync(0xFFFFFFFFu, c1_w2, t2_1 & 31);
                            const uint32_t r1_c1 = (t2_1 < 32) ? r1_c1l : r1_c1h;
                            const uint32_t w1c = v3_funnelshift_r(r1_c0, r1_c1, b_off);
                            int32_t ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w1c, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w1c, idx_bits)]), xc.x, 0);
                            ic1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w1c, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w1c, idx_bits)]), xc.y, ic1);
                            acc1 = fmaf(static_cast<float>(ic1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 2) * xs, acc1);
                        }
                        {
                            const uint2 xd = v3_ldg_act_u2(&xm[3 * SUBSPACE_U2]);
                            const float xs = v3_ldg_act_f32(xsc_ptr + 3) * w_scale_mul;
                            const uint32_t w0d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c0_w2, t3_1), b_off);
                            int32_t id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0d, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0d, idx_bits)]), xd.x, 0);
                            id0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0d, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0d, idx_bits)]), xd.y, id0);
                            acc0 = fmaf(static_cast<float>(id0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 3) * xs, acc0);
                            const uint32_t w1d = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_w2, t3_0), __shfl_sync(0xFFFFFFFFu, c1_w2, t3_1), b_off);
                            int32_t id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w1d, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w1d, idx_bits)]), xd.x, 0);
                            id1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w1d, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w1d, idx_bits)]), xd.y, id1);
                            acc1 = fmaf(static_cast<float>(id1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 3) * xs, acc1);
                        }
                        c0_w0 = n0_w0; c0_w1 = n0_w1; c0_w2 = n0_w2;
                        c1_w0 = n1_w0; c1_w1 = n1_w1; c1_w2 = n1_w2;
                        ptr0 += 96; ptr1 += 96;
                        sc0 += 4; sc1 += 4;
                        xsc_ptr += 4;
                        xm += 4 * SUBSPACE_U2;
                    }
                }
            } else {
                if (g + 1 < n_groups) {
                    uint32_t c0_lo = v3_ldg_weight_u32(ptr0 + lane);
                    uint32_t c1_lo = v3_ldg_weight_u32(ptr1 + lane);
                    uint32_t c0_hi = v3_ldg_weight_u32(ptr0 + 32 + lane);
                    uint32_t c1_hi = v3_ldg_weight_u32(ptr1 + 32 + lane);
                    for (; g + 1 < n_groups; g += 2) {
                        const bool has_next = (g + 3 < n_groups);
                        uint32_t n0_lo = 0u, n0_hi = 0u, n1_lo = 0u, n1_hi = 0u;
                        if (has_next) {
                            n0_lo = v3_ldg_weight_u32(ptr0 + 64 + lane);
                            n1_lo = v3_ldg_weight_u32(ptr1 + 64 + lane);
                            n0_hi = v3_ldg_weight_u32(ptr0 + 96 + lane);
                            n1_hi = v3_ldg_weight_u32(ptr1 + 96 + lane);
                        }
                        const uint2 xa = v3_ldg_act_u2(&xm[0]);
                        const uint2 xb = v3_ldg_act_u2(&xm[SUBSPACE_U2]);
                        const float xs0 = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const float xs1 = v3_ldg_act_f32(xsc_ptr + 1) * w_scale_mul;

                        const uint32_t p0_al = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_lo, prev_lane), c0_lo, b_off);
                        int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(p0_al, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(p0_al, idx_bits)]), xa.x, 0);
                        ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(p0_al, idx_bits)], pair_smem[c0_lo >> shift_q6]), xa.y, ia0);
                        acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs0, acc0);

                        const uint32_t p0_bl = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c0_hi, prev_lane), c0_hi, b_off);
                        int32_t ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(p0_bl, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(p0_bl, idx_bits)]), xb.x, 0);
                        ib0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(p0_bl, idx_bits)], pair_smem[c0_hi >> shift_q6]), xb.y, ib0);
                        acc0 = fmaf(static_cast<float>(ib0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0 + 1) * xs1, acc0);

                        const uint32_t p1_al = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_lo, prev_lane), c1_lo, b_off);
                        int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(p1_al, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(p1_al, idx_bits)]), xa.x, 0);
                        ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(p1_al, idx_bits)], pair_smem[c1_lo >> shift_q6]), xa.y, ia1);
                        acc1 = fmaf(static_cast<float>(ia1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs0, acc1);

                        const uint32_t p1_bl = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, c1_hi, prev_lane), c1_hi, b_off);
                        int32_t ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(p1_bl, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(p1_bl, idx_bits)]), xb.x, 0);
                        ib1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(p1_bl, idx_bits)], pair_smem[c1_hi >> shift_q6]), xb.y, ib1);
                        acc1 = fmaf(static_cast<float>(ib1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1 + 1) * xs1, acc1);

                        c0_lo = n0_lo; c0_hi = n0_hi;
                        c1_lo = n1_lo; c1_hi = n1_hi;
                        ptr0 += 64; ptr1 += 64;
                        sc0 += 2; sc1 += 2;
                        xsc_ptr += 2;
                        xm += 2 * SUBSPACE_U2;
                    }
                }
            }

            for (; g < n_groups; ++g) {
                const uint32_t wa0 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + lane) : 0u;
                const uint32_t wa1 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr1 + lane) : 0u;
                if constexpr (BITS == 2) {
                    const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, wa0, prev_in_tile);
                    const uint32_t p1_prev = __shfl_sync(0xFFFFFFFFu, wa1, prev_in_tile);
                    if (half_id == 0) {
                        const uint4 xq = v3_ldg_act_u4(xm_u4);
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const int32_t ia0 = v3_b2_pair_dot16<0>(
                            p0_prev, wa0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                        const int32_t ia1 = v3_b2_pair_dot16<0>(
                            p1_prev, wa1, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc1 = fmaf(static_cast<float>(ia1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs, acc1);
                    }
                    xm_u4 += SUBSPACE_U4;
                } else if constexpr (BITS == 4) {
                    const uint2 xa = v3_ldg_act_u2(&xm[0]);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const uint32_t al0 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, prev_lane), wa0, b_off);
                    int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(al0, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(al0, idx_bits)]), xa.x, 0);
                    ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(al0, idx_bits)], pair_smem[wa0 >> shift_q6]), xa.y, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                    const uint32_t al1 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, prev_lane), wa1, b_off);
                    int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(al1, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(al1, idx_bits)]), xa.x, 0);
                    ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(al1, idx_bits)], pair_smem[wa1 >> shift_q6]), xa.y, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs, acc1);
                    xm += SUBSPACE_U2;
                } else {
                    const uint2 xa = v3_ldg_act_u2(&xm[0]);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, w0_idx), __shfl_sync(0xFFFFFFFFu, wa0, w1_idx), b_off);
                    int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0a, idx_bits)]), xa.x, 0);
                    ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0a, idx_bits)]), xa.y, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                    const uint32_t w1a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa1, w0_idx), __shfl_sync(0xFFFFFFFFu, wa1, w1_idx), b_off);
                    int32_t ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w1a, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w1a, idx_bits)]), xa.x, 0);
                    ia1 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w1a, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w1a, idx_bits)]), xa.y, ia1);
                    acc1 = fmaf(static_cast<float>(ia1), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc1) * xs, acc1);
                    xm += SUBSPACE_U2;
                }
                ptr0 += WORDS_PER_TILE; ptr1 += WORDS_PER_TILE;
                sc0 += 1; sc1 += 1;
                xsc_ptr += 1;
            }

            if constexpr (BITS == 2) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 16);
                #pragma unroll
                for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
            } else {
                #pragma unroll
                for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
                }
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + out_rr;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
                const int r1 = (p0 + 1) * TILE_ROWS + out_rr;
                if (r1 < out_features) v3_argmax_update(best_val, best_idx, acc1, r1);
            }
        } else {
            const int64_t base0 = static_cast<int64_t>(p0) * n_groups;
            const uint32_t* __restrict__ ptr0 = packed_u32 + base0 * WORDS_PER_TILE;
            int64_t sc0 = base0;
            const float* xsc_ptr = x_scales_gmem;
            const uint2* xm = x_u2_base;
            const uint4* xm_u4 = x_u4_base;
            float acc0 = 0.0f;

            for (int g = 0; g < n_groups; ++g) {
                const uint32_t wa0 = (lane < WORDS_PER_TILE) ? v3_ldg_weight_u32(ptr0 + lane) : 0u;
                if constexpr (BITS == 2) {
                    const uint32_t p0_prev = __shfl_sync(0xFFFFFFFFu, wa0, prev_in_tile);
                    if (half_id == 0) {
                        const uint4 xq = v3_ldg_act_u4(xm_u4);
                        const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                        const int32_t ia0 = v3_b2_pair_dot16<0>(
                            p0_prev, wa0, xq, b_off_16, shift_b2_q6, shift_b2_q7, idx_bits, pair_smem);
                        acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                    }
                    xm_u4 += SUBSPACE_U4;
                } else if constexpr (BITS == 4) {
                    const uint2 xa = v3_ldg_act_u2(&xm[0]);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const uint32_t al0 = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, prev_lane), wa0, b_off);
                    int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 4>(al0, idx_bits)], pair_smem[v3_bfe<8, 0, 4>(al0, idx_bits)]), xa.x, 0);
                    ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<16, 0, 4>(al0, idx_bits)], pair_smem[wa0 >> shift_q6]), xa.y, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                    xm += SUBSPACE_U2;
                } else {
                    const uint2 xa = v3_ldg_act_u2(&xm[0]);
                    const float xs = v3_ldg_act_f32(xsc_ptr) * w_scale_mul;
                    const uint32_t w0a = v3_funnelshift_r(__shfl_sync(0xFFFFFFFFu, wa0, w0_idx), __shfl_sync(0xFFFFFFFFu, wa0, w1_idx), b_off);
                    int32_t ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<0, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<6, 0, 3>(w0a, idx_bits)]), xa.x, 0);
                    ia0 = v3_dp4a_s8(v3_pack_u16_pair(pair_smem[v3_bfe<12, 0, 3>(w0a, idx_bits)], pair_smem[v3_bfe<18, 0, 3>(w0a, idx_bits)]), xa.y, ia0);
                    acc0 = fmaf(static_cast<float>(ia0), v3_ldg_tile_scale<SCALES_FP16>(tile_scales, sc0) * xs, acc0);
                    xm += SUBSPACE_U2;
                }
                ptr0 += WORDS_PER_TILE;
                sc0 += 1;
                xsc_ptr += 1;
            }
            if constexpr (BITS == 2) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 16);
                #pragma unroll
                for (int offset = LANES_PER_ROW_16 >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                }
            } else {
                #pragma unroll
                for (int offset = LANES_PER_ROW >> 1; offset >= 1; offset >>= 1) {
                    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                }
            }
            if (is_row_leader) {
                const int r0 = p0 * TILE_ROWS + out_rr;
                if (r0 < out_features) v3_argmax_update(best_val, best_idx, acc0, r0);
            }
        }
    }

    v3_warp_reduce_argmax(best_val, best_idx);
    // Reuse dead dynamic pair_smem for 4-warp reduction -> 0 B static SMEM (exact 8 KB for 2b).
    __syncthreads();
    float* sh_max_v = reinterpret_cast<float*>(pair_smem);
    int32_t* sh_max_i = reinterpret_cast<int32_t*>(sh_max_v + GEMV_V3_WARPS_PER_BLOCK);
    if (lane == 0) {
        sh_max_v[w] = best_val;
        sh_max_i[w] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_max_v[0];
        int32_t bi = sh_max_i[0];
        #pragma unroll
        for (int wi = 1; wi < GEMV_V3_WARPS_PER_BLOCK; ++wi) {
            v3_argmax_update(bv, bi, sh_max_v[wi], sh_max_i[wi]);
        }
        g_v3_argmax_val[blockIdx.x] = bv;
        g_v3_argmax_idx[blockIdx.x] = bi;
    }
    v3_pdl_trigger_launch_completion();
}

__global__ void v3_argmax_final_merge_kernel(
    int num_ctas,
    int64_t* __restrict__ next_token_out,
    int64_t* __restrict__ token_id_ptr,
    int64_t* __restrict__ pos_ptr,
    int64_t* __restrict__ seq_len_ptr,
    int64_t max_seq_len) {
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    float bv = -__int_as_float(0x7F800000);
    int32_t bi = 0x7FFFFFFF;
    v3_pdl_wait_dependents();
    for (int i = tid; i < num_ctas; i += 256) {
        v3_argmax_update(bv, bi, g_v3_argmax_val[i], g_v3_argmax_idx[i]);
    }
    v3_warp_reduce_argmax(bv, bi);
    if (lane == 0) {
        sh_v[w] = bv;
        sh_i[w] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float final_v = sh_v[0];
        int32_t final_i = sh_i[0];
        #pragma unroll
        for (int wi = 1; wi < 8; ++wi) {
            v3_argmax_update(final_v, final_i, sh_v[wi], sh_i[wi]);
        }
        if (final_i == 0x7FFFFFFF) final_i = 0;
        const int64_t tok = static_cast<int64_t>(final_i);
        next_token_out[0] = tok;
        if (token_id_ptr != nullptr) {
            token_id_ptr[0] = tok;
        }
        if (pos_ptr != nullptr) {
            const int64_t p = pos_ptr[0] + 1;
            pos_ptr[0] = (max_seq_len > 0 && p >= max_seq_len) ? (max_seq_len - 1) : p;
        }
        if (seq_len_ptr != nullptr) {
            const int64_t s = seq_len_ptr[0] + 1;
            seq_len_ptr[0] = (max_seq_len > 0 && s > max_seq_len) ? max_seq_len : s;
        }
    }
    v3_pdl_trigger_launch_completion();
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static inline void v3_prefer_b4_alu_argmax_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b4_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static inline void v3_prefer_b3_alu_argmax_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b3_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static inline void v3_prefer_b2_alu_argmax_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b2_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static inline void v3_prefer_b5_alu_argmax_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b5_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static inline void v3_prefer_b6_alu_argmax_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_b6_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, int BITS, bool SCALES_FP16>
static inline void v3_prefer_pair_argmax_carveout_once(cudaStream_t stream, int carveout_pct) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_gemv_v3_i8_pair_argmax_kernel<SUBSPACE_DIM, BITS, SCALES_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct);
            configured = true;
        }
    }
}

template <int SUBSPACE_DIM, bool SCALES_FP16>
static int dispatch_trellis_gemv_v3_i8_argmax_bits(
    int total_blocks,
    int eff_sm,
    bool use_alu,
    bool use_pdl,
    uint32_t ih4_mult,
    const uint2* x_i8_gmem,
    const float* x_scales_gmem,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const uint16_t* pair_lut_gmem,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    cudaStream_t stream) {
    const int pair_ctas = ((total_blocks + 1) / 2 + GEMV_V3_WARPS_PER_BLOCK - 1) / GEMV_V3_WARPS_PER_BLOCK;
    const dim3 block(GEMV_V3_BLOCK_THREADS, 1u, 1u);

    if (bits == 5 && use_alu) {
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_b5_alu_argmax_carveout_once<SUBSPACE_DIM, SCALES_FP16>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b5_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
            reinterpret_cast<const uint4*>(x_i8_gmem), x_scales_gmem,
            reinterpret_cast<const uint4*>(packed_u32), tile_scales, lut_f32,
            out_features, padded_in, ih4_mult, static_cast<const int32_t*>(nullptr),
            static_cast<const void*>(nullptr), 0, static_cast<const void*>(nullptr), 0);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 6 && use_alu) {
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_b6_alu_argmax_carveout_once<SUBSPACE_DIM, SCALES_FP16>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b6_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
            reinterpret_cast<const uint4*>(x_i8_gmem), x_scales_gmem,
            reinterpret_cast<const uint4*>(packed_u32), tile_scales, lut_f32,
            out_features, padded_in, ih4_mult, static_cast<const int32_t*>(nullptr),
            static_cast<const void*>(nullptr), 0, static_cast<const void*>(nullptr), 0);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 4 && use_alu) {
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_b4_alu_argmax_carveout_once<SUBSPACE_DIM, SCALES_FP16>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b4_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
            reinterpret_cast<const uint4*>(x_i8_gmem), x_scales_gmem,
            reinterpret_cast<const uint4*>(packed_u32), tile_scales, lut_f32,
            out_features, padded_in, ih4_mult, static_cast<const int32_t*>(nullptr));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 3 && use_alu) {
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_b3_alu_argmax_carveout_once<SUBSPACE_DIM, SCALES_FP16>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b3_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
            reinterpret_cast<const uint4*>(x_i8_gmem), x_scales_gmem,
            reinterpret_cast<const uint4*>(packed_u32), tile_scales, lut_f32,
            out_features, padded_in, ih4_mult, static_cast<const int32_t*>(nullptr));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 2 && use_alu) {
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_b2_alu_argmax_carveout_once<SUBSPACE_DIM, SCALES_FP16>(stream);
        v3_launch_pdl(
            trellis_gemv_v3_i8_b2_alu_argmax_kernel<SUBSPACE_DIM, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, 0, stream, use_pdl,
            reinterpret_cast<const uint4*>(x_i8_gmem), x_scales_gmem,
            reinterpret_cast<const uint4*>(packed_u32), tile_scales, lut_f32,
            out_features, padded_in, ih4_mult);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 2) {
        const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 2)) * sizeof(uint16_t);
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 8);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_pair_argmax_carveout_once<SUBSPACE_DIM, 2, SCALES_FP16>(stream, 50);
        v3_launch_pdl(
            trellis_gemv_v3_i8_pair_argmax_kernel<SUBSPACE_DIM, 2, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
            x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem,
            out_features, padded_in, trellis_depth);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    if (bits == 3) {
        const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 3)) * sizeof(uint16_t);
        int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 5);
        if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
        if (gx < 1) gx = 1;
        v3_prefer_pair_argmax_carveout_once<SUBSPACE_DIM, 3, SCALES_FP16>(stream, 100);
        v3_launch_pdl(
            trellis_gemv_v3_i8_pair_argmax_kernel<SUBSPACE_DIM, 3, SCALES_FP16>,
            dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
            x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem,
            out_features, padded_in, trellis_depth);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return gx;
    }
    const size_t smem = (static_cast<size_t>(1) << (trellis_depth + 4)) * sizeof(uint16_t);
    int gx = v3_balanced_persistent_grid(pair_ctas, eff_sm, 3);
    if (gx > V3_ARGMAX_MAX_CTAS) gx = V3_ARGMAX_MAX_CTAS;
    if (gx < 1) gx = 1;
    v3_prefer_pair_argmax_carveout_once<SUBSPACE_DIM, 4, SCALES_FP16>(stream, 100);
    v3_launch_pdl(
        trellis_gemv_v3_i8_pair_argmax_kernel<SUBSPACE_DIM, 4, SCALES_FP16>,
        dim3(static_cast<unsigned int>(gx), 1u, 1u), block, smem, stream, use_pdl,
        x_i8_gmem, x_scales_gmem, packed_u32, tile_scales, lut_f32, pair_lut_gmem,
        out_features, padded_in, trellis_depth);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return gx;
}

torch::Tensor mate_cuda_trellis_gemv_v3_i8_argmax_preq(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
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
    c10::optional<torch::Tensor> next_token_out = c10::nullopt,
    c10::optional<torch::Tensor> token_id_opt = c10::nullopt,
    c10::optional<torch::Tensor> pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> seq_len_opt = c10::nullopt,
    int64_t max_seq_len = 0) {
    TORCH_CHECK(x_i8.is_cuda() && x_scales.is_cuda() && packed.is_cuda() &&
                tile_scales.is_cuda() && lut_f32.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x_i8.scalar_type() == torch::kChar, "x_i8 must be int8");
    TORCH_CHECK(x_scales.scalar_type() == torch::kFloat32, "x_scales must be float32");
    const bool scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    TORCH_CHECK(trellis_depth <= 10 && bits >= 2 && bits <= 6,
                "trellis_gemv_v3_i8_argmax_preq requires L <= 10 and bits in [2, 6]");

    c10::cuda::CUDAGuard device_guard(x_i8.device());
    torch::Tensor out_tok;
    if (next_token_out.has_value() && next_token_out.value().defined() && next_token_out.value().numel() > 0) {
        out_tok = next_token_out.value();
        TORCH_CHECK(out_tok.is_cuda() && out_tok.scalar_type() == torch::kInt64 && out_tok.is_contiguous(),
                    "next_token_out must be contiguous CUDA int64 tensor");
    } else {
        out_tok = torch::empty({1}, x_i8.options().dtype(torch::kInt64));
    }

    int64_t* token_id_ptr = nullptr;
    if (token_id_opt.has_value() && token_id_opt.value().defined() && token_id_opt.value().numel() > 0) {
        TORCH_CHECK(token_id_opt.value().is_cuda() && token_id_opt.value().scalar_type() == torch::kInt64,
                    "token_id must be CUDA int64");
        token_id_ptr = token_id_opt.value().data_ptr<int64_t>();
    }
    int64_t* pos_ptr = nullptr;
    if (pos_opt.has_value() && pos_opt.value().defined() && pos_opt.value().numel() > 0) {
        TORCH_CHECK(pos_opt.value().is_cuda() && pos_opt.value().scalar_type() == torch::kInt64,
                    "pos must be CUDA int64");
        pos_ptr = pos_opt.value().data_ptr<int64_t>();
    }
    int64_t* seq_len_ptr = nullptr;
    if (seq_len_opt.has_value() && seq_len_opt.value().defined() && seq_len_opt.value().numel() > 0) {
        TORCH_CHECK(seq_len_opt.value().is_cuda() && seq_len_opt.value().scalar_type() == torch::kInt64,
                    "seq_len must be CUDA int64");
        seq_len_ptr = seq_len_opt.value().data_ptr<int64_t>();
    }

    if (out_features == 0 || padded_in == 0) {
        out_tok.zero_();
        return out_tok;
    }

    auto xi_c = x_i8.contiguous();
    if ((reinterpret_cast<uintptr_t>(xi_c.data_ptr<int8_t>()) & 15u) != 0u) {
        xi_c = xi_c.clone();
    }
    auto xs_c = x_scales.contiguous();
    auto packed_c = packed.contiguous();
    if ((bits >= 2 && bits <= 6) &&
        ((reinterpret_cast<uintptr_t>(packed_c.data_ptr<uint8_t>()) & 15u) != 0u)) {
        packed_c = packed_c.clone();
    }
    auto scales_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = dev_prop->multiProcessorCount;
    const int eff_sm = (sm_count > 0) ? sm_count : 58;
    const bool use_pdl = (dev_prop->major >= 9) && !v3_pdl_env_disabled();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t ih4_mult = (a1_u32 << 16) | a0_u32;
    const bool ih4_valid = (ih4_mult == 0x165667B1u);
    // Non-IH4 5-bit/6-bit (or L != 10) must never allocate a 64 KB / 128 KB SMEM pair-LUT.
    if ((bits == 5 || bits == 6) && (!ih4_valid || trellis_depth != 10)) {
        const int64_t n_groups_fb = padded_in / subspace_dim;
        auto x_rot_fb = (xi_c.view({1, n_groups_fb, subspace_dim}).to(torch::kFloat32) *
                         xs_c.view({1, n_groups_fb, 1})).reshape({1, padded_in}).contiguous();
        auto logits_fb = mate_cuda_trellis_gemv_v3(
            x_rot_fb, packed_c, scales_c, lut_c, out_features, padded_in,
            bits, trellis_depth, a0, a1, subspace_dim, 0, c10::nullopt, false, c10::nullopt);
        auto best_tok = logits_fb.argmax(-1).to(torch::kInt64);
        out_tok.copy_(best_tok);
        if (token_id_ptr != nullptr) {
            token_id_opt.value().copy_(best_tok);
        }
        if (pos_ptr != nullptr) {
            auto pos_t = pos_opt.value();
            pos_t.add_(1);
            if (max_seq_len > 0) {
                pos_t.clamp_max_(max_seq_len - 1);
            }
        }
        if (seq_len_ptr != nullptr) {
            auto seq_t = seq_len_opt.value();
            seq_t.add_(1);
            if (max_seq_len > 0) {
                seq_t.clamp_max_(max_seq_len);
            }
        }
        return out_tok;
    }
    const V3B4Mode b4_path = (bits == 5 || bits == 6)
        ? V3B4Mode::ALU
        : ((bits == 4 || bits == 3 || bits == 2)
            ? v3_resolve_b4_path(
                  eff_sm,
                  static_cast<int>(trellis_depth),
                  ih4_valid,
                  static_cast<int64_t>(out_features) * static_cast<int64_t>(padded_in))
            : V3B4Mode::PAIR32);
    const bool use_alu =
        ((bits >= 2 && bits <= 6) && b4_path == V3B4Mode::ALU && ih4_valid && trellis_depth == 10);

    const uint16_t* pair_lut = nullptr;
    if (!use_alu) {
        pair_lut = v3_get_pair_lut_u16(
            lut_c, static_cast<int>(bits), static_cast<int>(trellis_depth), a0_u32, a1_u32, stream);
    }

    const uint32_t* packed_u32 = reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>());
    const uint2* x_i8_u2 = reinterpret_cast<const uint2*>(xi_c.data_ptr<int8_t>());

    int num_ctas = 1;
    if (subspace_dim == 128) {
        if (scales_fp16) {
            num_ctas = dispatch_trellis_gemv_v3_i8_argmax_bits<128, true>(
                static_cast<int>(total_blocks), eff_sm, use_alu, use_pdl, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth), stream);
        } else {
            num_ctas = dispatch_trellis_gemv_v3_i8_argmax_bits<128, false>(
                static_cast<int>(total_blocks), eff_sm, use_alu, use_pdl, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth), stream);
        }
    } else {
        if (scales_fp16) {
            num_ctas = dispatch_trellis_gemv_v3_i8_argmax_bits<64, true>(
                static_cast<int>(total_blocks), eff_sm, use_alu, use_pdl, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth), stream);
        } else {
            num_ctas = dispatch_trellis_gemv_v3_i8_argmax_bits<64, false>(
                static_cast<int>(total_blocks), eff_sm, use_alu, use_pdl, ih4_mult,
                x_i8_u2, xs_c.data_ptr<float>(), packed_u32, scales_c.data_ptr(),
                lut_c.data_ptr<float>(), pair_lut, static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits), static_cast<int>(trellis_depth), stream);
        }
    }

    v3_launch_pdl(
        v3_argmax_final_merge_kernel,
        dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, stream, use_pdl,
        num_ctas, out_tok.data_ptr<int64_t>(), token_id_ptr, pos_ptr, seq_len_ptr, max_seq_len);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_tok;
}

// ===========================================================================
// Kernel 2: mate_cuda_trellis_gemv_tc_v3
//   - Swap-AB m16n8k16 BF16 Tensor-Core GEMV for M=1..16+ (M_TILE=8 or 16).
//   - Upgraded with precomputed SMEM state_lut:
//       sm_80+ : uint16_t pre-rounded BF16 state_lut (2 KB for L<=10,
//                4 KB/8 KB dynamic for L=11..12) eliminating both CPTC
//                multiplies AND per-pair f32->bf16x2 conversions in the MMA loop!
//       <sm_80 : float[1024] (L<=10) / dynamic __half (L=11..12) / LUT64 (L>=13).
//   - Optional fused residual add epilogue (fp32/fp16/bf16).
// ===========================================================================

static constexpr int TC_V3_WARPS_PER_BLOCK = 4;
static constexpr int TC_V3_BLOCK_THREADS = 128;

template <int BITS>
inline __host__ __device__ constexpr int tc_v3_tile_stride_u32() {
    constexpr int WORDS = 8 * BITS;
    return (BITS == 2 || BITS == 4) ? (WORDS + 4) : WORDS;
}

template <int LUT_MODE>
struct V3TcLutStorageSm80;

template <>
struct V3TcLutStorageSm80<0> {
    uint16_t bf16[1024];  // 2 KB
};

template <>
struct V3TcLutStorageSm80<1> {
    uint16_t pad[2];  // Actual uint16_t BF16 table lives in dynamic SMEM.
};

template <>
struct V3TcLutStorageSm80<2> {
    float lut64[64];  // 256 B
};

template <int LUT_MODE>
struct V3TcLutStorageFallback;

template <>
struct V3TcLutStorageFallback<0> {
    float f32[1024];  // 4 KB
};

template <>
struct V3TcLutStorageFallback<1> {
    float pad[1];  // Actual __half table lives in dynamic SMEM.
};

template <>
struct V3TcLutStorageFallback<2> {
    float lut64[64];  // 256 B
};

template <int SUBSPACE_DIM, int BITS>
__device__ __forceinline__ void v3_stage_tc_weights(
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
    constexpr int STRIDE_U32 = tc_v3_tile_stride_u32<BITS>();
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
                v3_cp_async_16b(dst, src);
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
            v3_cp_async_4b(dst, src);
#else
            *dst = *src;
#endif
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ uint32_t v3_extract_cptc_pair_bf16(
    const uint32_t* __restrict__ sh_tile,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    const V3TcLutStorageSm80<LUT_MODE>& lut_smem,
    const uint16_t* __restrict__ dyn_lut_bf16) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w_idx = bit_pos >> 5;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31);
    const int w_next = (w_idx + 1 < WORDS_PER_TILE) ? (w_idx + 1) : 0;

    const uint32_t win = v3_funnelshift_r(sh_tile[w_idx], sh_tile[w_next], b_off);
    const uint32_t q0 = win & u_mask;
    const uint32_t q1 = (win >> BITS) & u_mask;

    if constexpr (LUT_MODE == 0) {
        return static_cast<uint32_t>(lut_smem.bf16[q0]) |
               (static_cast<uint32_t>(lut_smem.bf16[q1]) << 16);
    } else if constexpr (LUT_MODE == 1) {
        return static_cast<uint32_t>(dyn_lut_bf16[q0]) |
               (static_cast<uint32_t>(dyn_lut_bf16[q1]) << 16);
    } else {
        const float w0 = v3_decode_cptc_lut64(q0, a0, a1, lut_smem.lut64);
        const float w1 = v3_decode_cptc_lut64(q1, a0, a1, lut_smem.lut64);
        return v3_pack_f32x2_to_bf16x2(w0, w1);
    }
}

template <int SUBSPACE_DIM, int M_TILE>
__device__ __forceinline__ void v3_stage_x_group_bf16(
    const float4* __restrict__ x_rot_f4,
    uint32_t* __restrict__ sh_x_buf,
    int m_base,
    int m_cnt,
    int g,
    int64_t stride_f4,
    int tid) {
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;
    constexpr int SH_X_STRIDE_U32 = (SUBSPACE_DIM >> 1) + 4;
    constexpr int TOTAL_F4 = M_TILE * SUBSPACE_F4;
    constexpr int ITERS = TOTAL_F4 / TC_V3_BLOCK_THREADS;
    const int64_t g_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int idx = tid + it * TC_V3_BLOCK_THREADS;
        const int n = idx / SUBSPACE_F4;
        const int c4 = idx & (SUBSPACE_F4 - 1);
        uint32_t p0 = 0u;
        uint32_t p1 = 0u;
        if (n < m_cnt) {
            const float4 xv =
                x_rot_f4[static_cast<int64_t>(m_base + n) * stride_f4 + g_f4 + c4];
            p0 = v3_pack_f32x2_to_bf16x2(xv.x, xv.y);
            p1 = v3_pack_f32x2_to_bf16x2(xv.z, xv.w);
        }
        sh_x_buf[n * SH_X_STRIDE_U32 + c4 * 2 + 0] = p0;
        sh_x_buf[n * SH_X_STRIDE_U32 + c4 * 2 + 1] = p1;
    }
}
#else
template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ float v3_extract_cptc_single_f32(
    const uint32_t* __restrict__ sh_tile,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    const V3TcLutStorageFallback<LUT_MODE>& lut_smem,
    const __half* __restrict__ dyn_lut_h) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w_idx = bit_pos >> 5;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31);
    const int w_next = (w_idx + 1 < WORDS_PER_TILE) ? (w_idx + 1) : 0;

    const uint32_t win = v3_funnelshift_r(sh_tile[w_idx], sh_tile[w_next], b_off);
    const uint32_t q = win & u_mask;
    if constexpr (LUT_MODE == 0) {
        return lut_smem.f32[q];
    } else if constexpr (LUT_MODE == 1) {
        return __half2float(dyn_lut_h[q]);
    } else {
        return v3_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
    }
}

template <int SUBSPACE_DIM, int M_TILE>
__device__ __forceinline__ void v3_stage_x_group_f32(
    const float4* __restrict__ x_rot_f4,
    float* __restrict__ sh_x_buf,
    int m_base,
    int m_cnt,
    int g,
    int64_t stride_f4,
    int tid) {
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;
    constexpr int TOTAL_F4 = M_TILE * SUBSPACE_F4;
    constexpr int ITERS = TOTAL_F4 / TC_V3_BLOCK_THREADS;
    const int64_t g_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;
    float4* dst_f4 = reinterpret_cast<float4*>(sh_x_buf);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int idx = tid + it * TC_V3_BLOCK_THREADS;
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

template <int SUBSPACE_DIM, int BITS, int LUT_MODE, int M_TILE>
__global__ void __launch_bounds__(TC_V3_BLOCK_THREADS, 4)
trellis_gemv_tc_v3_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;  // 8 for B=128, 4 for B=64
    constexpr int STRIDE_U32 = tc_v3_tile_stride_u32<BITS>();
    constexpr int WARP_W_STAGE_U32 = TILES_PER_WARP * STRIDE_U32;
    constexpr int N_TILES = M_TILE / 8;  // 1 for M_TILE=8, 2 for M_TILE=16

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SH_X_STRIDE_U32 = (SUBSPACE_DIM >> 1) + 4;
    __shared__ uint32_t sh_x[2 * M_TILE * SH_X_STRIDE_U32];
    __shared__ uint4 sh_w_u4[(TC_V3_WARPS_PER_BLOCK * 2 * WARP_W_STAGE_U32) / 4];
    uint32_t* sh_w = reinterpret_cast<uint32_t*>(sh_w_u4);
    extern __shared__ uint16_t tc_dyn_lut_bf16[];
    __shared__ V3TcLutStorageSm80<LUT_MODE> lut_smem;
#else
    __shared__ float4 sh_x_f4[(M_TILE * SUBSPACE_DIM) / 4];
    float* sh_x = reinterpret_cast<float*>(sh_x_f4);
    __shared__ uint4 sh_w_u4[(TC_V3_WARPS_PER_BLOCK * WARP_W_STAGE_U32) / 4];
    uint32_t* sh_w = reinterpret_cast<uint32_t*>(sh_w_u4);
    extern __shared__ __half tc_dyn_lut_h[];
    __shared__ V3TcLutStorageFallback<LUT_MODE> lut_smem;
#endif

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += TC_V3_BLOCK_THREADS) {
            const float val = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            lut_smem.bf16[q] = v3_f32_to_bf16_bits(val);
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += TC_V3_BLOCK_THREADS) {
            const float val = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            tc_dyn_lut_bf16[q] = v3_f32_to_bf16_bits(val);
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
#else
    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += TC_V3_BLOCK_THREADS) {
            lut_smem.f32[q] = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += TC_V3_BLOCK_THREADS) {
            const float val = is_ih4
                ? (v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult) * lut0_val)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            tc_dyn_lut_h[q] = __float2half(val);
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
#endif
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3

    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global = static_cast<int>(blockIdx.x) * TC_V3_WARPS_PER_BLOCK + w;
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
    if (split_k > 1) {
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
        (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    for (int m_base = 0; m_base < batch_m; m_base += M_TILE) {
        int m_cnt = batch_m - m_base;
        if (m_cnt > M_TILE) m_cnt = M_TILE;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        if (g_start < g_end) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            uint32_t* sh_w_warp = sh_w + w * (2 * WARP_W_STAGE_U32);

            v3_stage_x_group_bf16<SUBSPACE_DIM, M_TILE>(
                x_rot_f4, sh_x, m_base, m_cnt, g_start, stride_f4, tid);
            if (warp_active) {
                v3_stage_tc_weights<SUBSPACE_DIM, BITS>(
                    packed_u32, sh_w_warp, p_base, total_blocks,
                    n_groups, g_start, lane, aligned_16b);
            }
            v3_cp_async_commit();
            __syncthreads();

            for (int g = g_start; g < g_end; ++g) {
                const int cur = (g - g_start) & 1;
                const int nxt = cur ^ 1;

                if (g + 1 < g_end) {
                    v3_stage_x_group_bf16<SUBSPACE_DIM, M_TILE>(
                        x_rot_f4, sh_x + nxt * (M_TILE * SH_X_STRIDE_U32),
                        m_base, m_cnt, g + 1, stride_f4, tid);
                    if (warp_active) {
                        v3_stage_tc_weights<SUBSPACE_DIM, BITS>(
                            packed_u32, sh_w_warp + nxt * WARP_W_STAGE_U32,
                            p_base, total_blocks, n_groups, g + 1, lane, aligned_16b);
                    }
                    v3_cp_async_commit();
                    v3_cp_async_wait<1>();
                } else {
                    v3_cp_async_wait<0>();
                }
                __syncwarp();

                if (warp_active) {
                    const uint32_t* sh_w_cur = sh_w_warp + cur * WARP_W_STAGE_U32;
                    const uint32_t* sh_tile_lo = sh_w_cur + t_lo * STRIDE_U32;
                    const uint32_t* sh_tile_hi = sh_w_cur + t_hi * STRIDE_U32;
                    const uint32_t* sh_x_cur = sh_x + cur * (M_TILE * SH_X_STRIDE_U32);

                    float tmp[N_TILES][4];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        tmp[nt][0] = 0.0f;
                        tmp[nt][1] = 0.0f;
                        tmp[nt][2] = 0.0f;
                        tmp[nt][3] = 0.0f;
                    }

                    #pragma unroll
                    for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 16) {
                        const int k0 = k_step + 2 * tid_in_grp;
                        const int k8 = k0 + 8;

                        const uint32_t a0_r =
                            v3_extract_cptc_pair_bf16<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_lo, rr_lo, k0, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_bf16);
                        const uint32_t a1_r =
                            v3_extract_cptc_pair_bf16<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_hi, rr_hi, k0, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_bf16);
                        const uint32_t a2_r =
                            v3_extract_cptc_pair_bf16<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_lo, rr_lo, k8, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_bf16);
                        const uint32_t a3_r =
                            v3_extract_cptc_pair_bf16<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_hi, rr_hi, k8, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_bf16);

                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint32_t* sh_x_row =
                                sh_x_cur + (nt * 8 + group_id) * SH_X_STRIDE_U32;
                            const uint32_t b0_r = sh_x_row[k0 >> 1];
                            const uint32_t b1_r = sh_x_row[k8 >> 1];
                            v3_mma_m16n8k16_bf16(
                                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                                a0_r, a1_r, a2_r, a3_r,
                                b0_r, b1_r,
                                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
                        }
                    }

                    const float s_lo = (r_lo < out_features)
                        ? tile_scales[static_cast<int64_t>(p_lo) * n_groups + g]
                        : 0.0f;
                    const float s_hi = (r_hi < out_features)
                        ? tile_scales[static_cast<int64_t>(p_hi) * n_groups + g]
                        : 0.0f;

                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        acc[nt][0] = fmaf(tmp[nt][0], s_lo, acc[nt][0]);
                        acc[nt][1] = fmaf(tmp[nt][1], s_lo, acc[nt][1]);
                        acc[nt][2] = fmaf(tmp[nt][2], s_hi, acc[nt][2]);
                        acc[nt][3] = fmaf(tmp[nt][3], s_hi, acc[nt][3]);
                    }
                }
                __syncthreads();
            }
#else
            uint32_t* sh_w_warp = sh_w + w * WARP_W_STAGE_U32;

            for (int g = g_start; g < g_end; ++g) {
                v3_stage_x_group_f32<SUBSPACE_DIM, M_TILE>(
                    x_rot_f4, sh_x, m_base, m_cnt, g, stride_f4, tid);
                if (warp_active) {
                    v3_stage_tc_weights<SUBSPACE_DIM, BITS>(
                        packed_u32, sh_w_warp, p_base, total_blocks,
                        n_groups, g, lane, aligned_16b);
                }
                __syncthreads();

                if (warp_active) {
                    const uint32_t* sh_tile_lo = sh_w_warp + t_lo * STRIDE_U32;
                    const uint32_t* sh_tile_hi = sh_w_warp + t_hi * STRIDE_U32;

                    float tmp[N_TILES][4];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        tmp[nt][0] = 0.0f;
                        tmp[nt][1] = 0.0f;
                        tmp[nt][2] = 0.0f;
                        tmp[nt][3] = 0.0f;
                    }

                    for (int k = 0; k < SUBSPACE_DIM; ++k) {
                        const float w_lo =
                            v3_extract_cptc_single_f32<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_lo, rr_lo, k, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_h);
                        const float w_hi =
                            v3_extract_cptc_single_f32<SUBSPACE_DIM, BITS, LUT_MODE>(
                                sh_tile_hi, rr_hi, k, m_bits, u_mask, a0, a1,
                                lut_smem, tc_dyn_lut_h);
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const int n0 = nt * 8 + 2 * tid_in_grp;
                            const float xv0 = sh_x[n0 * SUBSPACE_DIM + k];
                            const float xv1 = sh_x[(n0 + 1) * SUBSPACE_DIM + k];
                            tmp[nt][0] = fmaf(w_lo, xv0, tmp[nt][0]);
                            tmp[nt][1] = fmaf(w_lo, xv1, tmp[nt][1]);
                            tmp[nt][2] = fmaf(w_hi, xv0, tmp[nt][2]);
                            tmp[nt][3] = fmaf(w_hi, xv1, tmp[nt][3]);
                        }
                    }

                    const float s_lo = (r_lo < out_features)
                        ? tile_scales[static_cast<int64_t>(p_lo) * n_groups + g]
                        : 0.0f;
                    const float s_hi = (r_hi < out_features)
                        ? tile_scales[static_cast<int64_t>(p_hi) * n_groups + g]
                        : 0.0f;

                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        acc[nt][0] = fmaf(tmp[nt][0], s_lo, acc[nt][0]);
                        acc[nt][1] = fmaf(tmp[nt][1], s_lo, acc[nt][1]);
                        acc[nt][2] = fmaf(tmp[nt][2], s_hi, acc[nt][2]);
                        acc[nt][3] = fmaf(tmp[nt][3], s_hi, acc[nt][3]);
                    }
                }
                __syncthreads();
            }
#endif
        }

        if (warp_active) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < out_features) {
                    if (n0 < m_cnt) {
                        const int64_t idx =
                            static_cast<int64_t>(m_base + n0) * out_stride_m + r_lo;
                        if (split_k > 1) {
                            partials[part_sk_off + idx] = acc[nt][0];
                        } else {
                            float v = acc[nt][0];
                            if (residual_ptr != nullptr) {
                                v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, idx, v, out_dtype_code);
                        }
                    }
                    if (n1 < m_cnt) {
                        const int64_t idx =
                            static_cast<int64_t>(m_base + n1) * out_stride_m + r_lo;
                        if (split_k > 1) {
                            partials[part_sk_off + idx] = acc[nt][1];
                        } else {
                            float v = acc[nt][1];
                            if (residual_ptr != nullptr) {
                                v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, idx, v, out_dtype_code);
                        }
                    }
                }
                if (r_hi < out_features) {
                    if (n0 < m_cnt) {
                        const int64_t idx =
                            static_cast<int64_t>(m_base + n0) * out_stride_m + r_hi;
                        if (split_k > 1) {
                            partials[part_sk_off + idx] = acc[nt][2];
                        } else {
                            float v = acc[nt][2];
                            if (residual_ptr != nullptr) {
                                v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, idx, v, out_dtype_code);
                        }
                    }
                    if (n1 < m_cnt) {
                        const int64_t idx =
                            static_cast<int64_t>(m_base + n1) * out_stride_m + r_hi;
                        if (split_k > 1) {
                            partials[part_sk_off + idx] = acc[nt][3];
                        } else {
                            float v = acc[nt][3];
                            if (residual_ptr != nullptr) {
                                v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                            }
                            v3_store_typed(y_out, idx, v, out_dtype_code);
                        }
                    }
                }
            }
        }
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
static void dispatch_trellis_gemv_tc_v3_mtile(
    dim3 grid,
    size_t smem_bytes,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    trellis_gemv_tc_v3_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 8>
        <<<grid, TC_V3_BLOCK_THREADS, smem_bytes, stream>>>(
            x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_trellis_gemv_tc_v3_lut(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    if (trellis_depth <= 10) {
        dispatch_trellis_gemv_tc_v3_mtile<SUBSPACE_DIM, BITS, 0>(
            grid, 0, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
    } else if (trellis_depth <= 12) {
        // 2 bytes per entry on both sm_80+ (uint16_t bf16) and < sm_80 (__half).
        const size_t smem_bytes =
            (static_cast<size_t>(1) << trellis_depth) * sizeof(uint16_t);
        dispatch_trellis_gemv_tc_v3_mtile<SUBSPACE_DIM, BITS, 1>(
            grid, smem_bytes, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
    } else {
        dispatch_trellis_gemv_tc_v3_mtile<SUBSPACE_DIM, BITS, 2>(
            grid, 0, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
            y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
    }
}

template <int SUBSPACE_DIM>
static void dispatch_trellis_gemv_tc_v3_bits(
    dim3 grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 1>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        case 2:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 2>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        case 3:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 3>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        case 4:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 4>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        case 5:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 5>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        case 6:
            dispatch_trellis_gemv_tc_v3_lut<SUBSPACE_DIM, 6>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, residual_ptr,
                y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, res_dtype_code, out_dtype_code, split_k, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

torch::Tensor mate_cuda_trellis_gemv_tc_v3(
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
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual = c10::nullopt) {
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
    const c10::ScalarType out_st = v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, out_features}, x_c.options().dtype(out_st));

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.has_value() && residual.value().defined() && residual.value().numel() > 0) {
        const auto& r_in = residual.value();
        TORCH_CHECK(r_in.is_cuda(), "residual must be a CUDA tensor");
        TORCH_CHECK(r_in.numel() == batch_m * out_features,
                    "residual numel must match M * out_features");
        res_c = r_in.contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = v3_scalar_type_to_code(res_c.scalar_type());
    }

    if (batch_m == 0 || out_features == 0) {
        return y_out;
    }
    if (padded_in == 0) {
        if (res_ptr != nullptr) {
            y_out.copy_(res_c.reshape({batch_m, out_features}).to(out_st));
        } else {
            y_out.zero_();
        }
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

    constexpr int ROWS_PER_CTA = TC_V3_WARPS_PER_BLOCK * 16;  // 64 rows/CTA
    const int out_blocks = static_cast<int>((out_features + ROWS_PER_CTA - 1) / ROWS_PER_CTA);

    int split_k = 1;
    if (batch_m <= 16 && out_blocks < 116 && n_groups >= 8) {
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
            dispatch_trellis_gemv_tc_v3_bits<128>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), nullptr, y_out.data_ptr(),
                partials.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(out_features), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, res_dtype_code, static_cast<int>(out_dtype_code),
                split_k, stream);
        } else {
            dispatch_trellis_gemv_tc_v3_bits<64>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), nullptr, y_out.data_ptr(),
                partials.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(out_features), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, res_dtype_code, static_cast<int>(out_dtype_code),
                split_k, stream);
        }

        const int64_t total_out = batch_m * out_features;
        const int r_threads = 256;
        const int r_grid = static_cast<int>((total_out + r_threads - 1) / r_threads);
        v3_splitk_reduce_cast_kernel<<<r_grid, r_threads, 0, stream>>>(
            partials.data_ptr<float>(), res_ptr, y_out.data_ptr(),
            split_k, total_out, res_dtype_code, static_cast<int>(out_dtype_code));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const dim3 grid(static_cast<unsigned int>(out_blocks), 1u, 1u);
        if (subspace_dim == 128) {
            dispatch_trellis_gemv_tc_v3_bits<128>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                res_dtype_code, static_cast<int>(out_dtype_code), 1, stream);
        } else {
            dispatch_trellis_gemv_tc_v3_bits<64>(
                grid, x_c.data_ptr<float>(), packed_u32, scales_c.data_ptr<float>(),
                lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), nullptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), a0_u32, a1_u32,
                res_dtype_code, static_cast<int>(out_dtype_code), 1, stream);
        }
    }

    return y_out;
}

// ===========================================================================
// Kernel 3: mate_cuda_nf12_gemv
//   - Fused lossless 12-bit BF16 GEMV for M=1..16+ (CUDA-Graph safe, 0 syncs).
//   - 1 warp per output row, 4 warps (128 threads) per block, 0 bytes SMEM.
//   - Coalesced uint2 (8B) low_bytes + uint32 (4B) meta streaming across 32
//     lanes (384 B / 256 weights = 12.0 bpw, 100% cache-line coalesced).
//   - Warp-uniform fast path (__any_sync(0xFFFFFFFFu, m_val == 0u)) unpacks
//     8 bit-exact BF16 values purely in registers without touching escapes.
//   - Specialized M_CHUNK in {1, 4, 8, 16} register blocking reads weights
//     ONCE across up to 16 tokens; tail columns masked cleanly (col < in_f).
// ===========================================================================

static constexpr int NF12_WARPS_PER_BLOCK = 4;
static constexpr int NF12_BLOCK_THREADS = 128;

__device__ __forceinline__ void v3_nf12_unpack_normal(
    uint2 lb, uint32_t m_val, uint32_t exp_base, float wv[8]) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t nib = (m_val >> (4 * j)) & 0xFu;
        const uint32_t hi_byte = ((nib & 8u) << 4) | ((nib & 7u) + exp_base);
        const uint32_t lo_byte = (lb.x >> (8 * j)) & 0xFFu;
        wv[j] = __uint_as_float((hi_byte << 24) | (lo_byte << 16));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t nib = (m_val >> (16 + 4 * j)) & 0xFu;
        const uint32_t hi_byte = ((nib & 8u) << 4) | ((nib & 7u) + exp_base);
        const uint32_t lo_byte = (lb.y >> (8 * j)) & 0xFFu;
        wv[4 + j] = __uint_as_float((hi_byte << 24) | (lo_byte << 16));
    }
}

template <typename InT>
__device__ __forceinline__ float v3_nf12_dot8_full(
    const InT* __restrict__ row_x,
    int col_base,
    bool row_aligned_16b,
    const float wv[8]);

template <>
__device__ __forceinline__ float v3_nf12_dot8_full<float>(
    const float* __restrict__ row_x,
    int col_base,
    bool row_aligned_16b,
    const float wv[8]) {
    if (row_aligned_16b) {
        const float4* xf4 = reinterpret_cast<const float4*>(row_x + col_base);
        const float4 a = v3_ldg_nc_f4(&xf4[0]);
        const float4 b = v3_ldg_nc_f4(&xf4[1]);
        float dot = a.x * wv[0];
        dot = fmaf(a.y, wv[1], dot);
        dot = fmaf(a.z, wv[2], dot);
        dot = fmaf(a.w, wv[3], dot);
        dot = fmaf(b.x, wv[4], dot);
        dot = fmaf(b.y, wv[5], dot);
        dot = fmaf(b.z, wv[6], dot);
        dot = fmaf(b.w, wv[7], dot);
        return dot;
    }
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(row_x[col_base + j], wv[j], dot);
    }
    return dot;
}

template <>
__device__ __forceinline__ float v3_nf12_dot8_full<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__ row_x,
    int col_base,
    bool row_aligned_16b,
    const float wv[8]) {
    if (row_aligned_16b) {
        const uint4 u = v3_ldg_nc_u4(reinterpret_cast<const uint4*>(row_x + col_base));
        float dot = __uint_as_float((u.x & 0xFFFFu) << 16) * wv[0];
        dot = fmaf(__uint_as_float(u.x & 0xFFFF0000u), wv[1], dot);
        dot = fmaf(__uint_as_float((u.y & 0xFFFFu) << 16), wv[2], dot);
        dot = fmaf(__uint_as_float(u.y & 0xFFFF0000u), wv[3], dot);
        dot = fmaf(__uint_as_float((u.z & 0xFFFFu) << 16), wv[4], dot);
        dot = fmaf(__uint_as_float(u.z & 0xFFFF0000u), wv[5], dot);
        dot = fmaf(__uint_as_float((u.w & 0xFFFFu) << 16), wv[6], dot);
        dot = fmaf(__uint_as_float(u.w & 0xFFFF0000u), wv[7], dot);
        return dot;
    }
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(__bfloat162float(row_x[col_base + j]), wv[j], dot);
    }
    return dot;
}

template <>
__device__ __forceinline__ float v3_nf12_dot8_full<__half>(
    const __half* __restrict__ row_x,
    int col_base,
    bool row_aligned_16b,
    const float wv[8]) {
    if (row_aligned_16b) {
        const uint4 u = v3_ldg_nc_u4(reinterpret_cast<const uint4*>(row_x + col_base));
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
        float dot = f0.x * wv[0];
        dot = fmaf(f0.y, wv[1], dot);
        dot = fmaf(f1.x, wv[2], dot);
        dot = fmaf(f1.y, wv[3], dot);
        dot = fmaf(f2.x, wv[4], dot);
        dot = fmaf(f2.y, wv[5], dot);
        dot = fmaf(f3.x, wv[6], dot);
        dot = fmaf(f3.y, wv[7], dot);
        return dot;
    }
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(__half2float(row_x[col_base + j]), wv[j], dot);
    }
    return dot;
}

template <typename InT, int M_CHUNK>
__global__ void __launch_bounds__(NF12_BLOCK_THREADS, 6)
nf12_gemv_kernel(
    const InT* __restrict__ x_in,
    const uint8_t* __restrict__ low_bytes,
    const uint32_t* __restrict__ meta_u32,
    const uint16_t* __restrict__ escapes_u16,
    const void* __restrict__ bias_ptr,
    void* __restrict__ y_out,
    int batch_m,
    int out_features,
    int in_features,
    int n_groups,
    int64_t n_escapes,
    uint32_t exp_base,
    int bias_dtype_code,
    int out_dtype_code) {
    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * NF12_WARPS_PER_BLOCK + w;
    if (row >= out_features) {
        return;
    }

    const int64_t row_grp_off = static_cast<int64_t>(row) * n_groups;
    const uint8_t* __restrict__ row_lb_u8 = low_bytes + row_grp_off * 8;
    const bool lb_aligned_8b =
        ((reinterpret_cast<uintptr_t>(row_lb_u8) & 7u) == 0u);
    const uint2* __restrict__ row_lb_u2 = reinterpret_cast<const uint2*>(row_lb_u8);
    const uint32_t* __restrict__ row_meta = meta_u32 + row_grp_off;

    const float bias_val = (bias_ptr != nullptr && lane == 0)
        ? v3_load_typed(bias_ptr, row, bias_dtype_code)
        : 0.0f;

    const int64_t in_stride = static_cast<int64_t>(in_features);
    const int64_t out_stride = static_cast<int64_t>(out_features);

    for (int m_base = 0; m_base < batch_m; m_base += M_CHUNK) {
        int m_cnt = batch_m - m_base;
        if (m_cnt > M_CHUNK) m_cnt = M_CHUNK;

        float acc[M_CHUNK];
        #pragma unroll
        for (int k = 0; k < M_CHUNK; ++k) {
            acc[k] = 0.0f;
        }

        const InT* row_x_ptrs[M_CHUNK];
        bool row_x_aligned[M_CHUNK];
        #pragma unroll
        for (int k = 0; k < M_CHUNK; ++k) {
            const int mk = m_base + ((k < m_cnt) ? k : 0);
            const InT* ptr = x_in + static_cast<int64_t>(mk) * in_stride;
            row_x_ptrs[k] = ptr;
            row_x_aligned[k] = ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u);
        }

        for (int g_base = 0; g_base < n_groups; g_base += 32) {
            const int g = g_base + lane;
            const bool valid_g = (g < n_groups);
            uint32_t m_val = 1u;
            uint2 lb = make_uint2(0u, 0u);

            if (valid_g) {
                m_val = v3_ldg_nc_u32(&row_meta[g]);
                if (lb_aligned_8b) {
                    lb = v3_ldg_nc_u2(&row_lb_u2[g]);
                } else {
                    const uint8_t* p = row_lb_u8 + static_cast<int64_t>(g) * 8;
                    lb.x = static_cast<uint32_t>(p[0]) |
                           (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16) |
                           (static_cast<uint32_t>(p[3]) << 24);
                    lb.y = static_cast<uint32_t>(p[4]) |
                           (static_cast<uint32_t>(p[5]) << 8) |
                           (static_cast<uint32_t>(p[6]) << 16) |
                           (static_cast<uint32_t>(p[7]) << 24);
                }
            }

            float wv[8];
            const bool any_esc = (__any_sync(0xFFFFFFFFu, m_val == 0u) != 0);
            if (!any_esc) {
                v3_nf12_unpack_normal(lb, m_val, exp_base, wv);
            } else if (valid_g) {
                if (m_val == 0u) {
                    const uint32_t esc_id = lb.x;
                    if (escapes_u16 != nullptr &&
                        static_cast<int64_t>(esc_id) < n_escapes) {
                        const uint16_t* esc_row =
                            escapes_u16 + static_cast<int64_t>(esc_id) * 8;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            wv[j] = v3_bf16_bits_to_f32(esc_row[j]);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            wv[j] = 0.0f;
                        }
                    }
                } else {
                    v3_nf12_unpack_normal(lb, m_val, exp_base, wv);
                }
            }

            if (valid_g) {
                const int col_base = g * 8;
                if (col_base + 8 <= in_features) {
                    #pragma unroll
                    for (int k = 0; k < M_CHUNK; ++k) {
                        if (k < m_cnt) {
                            acc[k] += v3_nf12_dot8_full<InT>(
                                row_x_ptrs[k], col_base, row_x_aligned[k], wv);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < M_CHUNK; ++k) {
                        if (k < m_cnt) {
                            const InT* rx = row_x_ptrs[k];
                            float dot = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (col_base + j < in_features) {
                                    dot = fmaf(v3_to_f32(rx[col_base + j]), wv[j], dot);
                                }
                            }
                            acc[k] += dot;
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int k = 0; k < M_CHUNK; ++k) {
            if (k < m_cnt) {
                float sum_v = v3_warp_reduce_sum(acc[k]);
                if (lane == 0) {
                    sum_v += bias_val;
                    const int64_t out_idx =
                        static_cast<int64_t>(m_base + k) * out_stride + row;
                    v3_store_typed(y_out, out_idx, sum_v, out_dtype_code);
                }
            }
        }
    }
}

template <typename InT>
static void dispatch_nf12_gemv_mchunk(
    int grid,
    const InT* x_ptr,
    const uint8_t* low_bytes_ptr,
    const uint32_t* meta_ptr,
    const uint16_t* escapes_ptr,
    const void* bias_ptr,
    void* y_out,
    int batch_m,
    int out_features,
    int in_features,
    int n_groups,
    int64_t n_escapes,
    uint32_t exp_base,
    int bias_dtype_code,
    int out_dtype_code,
    cudaStream_t stream) {
    if (batch_m == 1) {
        nf12_gemv_kernel<InT, 1><<<grid, NF12_BLOCK_THREADS, 0, stream>>>(
            x_ptr, low_bytes_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out,
            batch_m, out_features, in_features, n_groups, n_escapes,
            exp_base, bias_dtype_code, out_dtype_code);
    } else if (batch_m <= 4) {
        nf12_gemv_kernel<InT, 4><<<grid, NF12_BLOCK_THREADS, 0, stream>>>(
            x_ptr, low_bytes_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out,
            batch_m, out_features, in_features, n_groups, n_escapes,
            exp_base, bias_dtype_code, out_dtype_code);
    } else if (batch_m <= 8) {
        nf12_gemv_kernel<InT, 8><<<grid, NF12_BLOCK_THREADS, 0, stream>>>(
            x_ptr, low_bytes_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out,
            batch_m, out_features, in_features, n_groups, n_escapes,
            exp_base, bias_dtype_code, out_dtype_code);
    } else {
        nf12_gemv_kernel<InT, 16><<<grid, NF12_BLOCK_THREADS, 0, stream>>>(
            x_ptr, low_bytes_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out,
            batch_m, out_features, in_features, n_groups, n_escapes,
            exp_base, bias_dtype_code, out_dtype_code);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_nf12_gemv(
    torch::Tensor x,
    torch::Tensor low_bytes,
    torch::Tensor meta,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t out_features,
    int64_t in_features,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 2) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(low_bytes.is_cuda(), "low_bytes must be a CUDA tensor");
    TORCH_CHECK(meta.is_cuda(), "meta must be a CUDA tensor");
    TORCH_CHECK(escapes.is_cuda(), "escapes must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.size(-1) == in_features, "x.size(-1) must equal in_features");
    TORCH_CHECK(low_bytes.scalar_type() == torch::kUInt8, "low_bytes must be uint8");
    TORCH_CHECK(meta.scalar_type() == torch::kUInt32 || meta.scalar_type() == torch::kInt32,
                "meta must be uint32 or int32");
    TORCH_CHECK(escapes.scalar_type() == torch::kUInt16 || escapes.scalar_type() == torch::kInt16,
                "escapes must be uint16 or int16");
    TORCH_CHECK(exp_base >= 0 && exp_base <= 120, "exp_base must be in [0, 120]");
    TORCH_CHECK(out_features >= 0 && in_features >= 0,
                "out_features and in_features must be non-negative");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto lb_c = low_bytes.contiguous();
    auto meta_c = meta.contiguous();
    auto esc_c = escapes.contiguous();

    std::vector<int64_t> out_sizes(x_c.sizes().begin(), x_c.sizes().end());
    out_sizes.back() = out_features;
    const c10::ScalarType out_st = v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty(out_sizes, x_c.options().dtype(out_st));

    torch::Tensor bias_c;
    const void* bias_ptr = nullptr;
    int bias_dtype_code = 0;
    if (bias.has_value() && bias.value().defined() && bias.value().numel() > 0) {
        const auto& b_in = bias.value();
        TORCH_CHECK(b_in.is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(b_in.numel() == out_features, "bias numel must equal out_features");
        bias_c = b_in.contiguous();
        bias_ptr = bias_c.data_ptr();
        bias_dtype_code = v3_scalar_type_to_code(bias_c.scalar_type());
    }

    const int64_t batch_m = (in_features > 0) ? (x_c.numel() / in_features) : 0;
    if (batch_m == 0 || out_features == 0) {
        return y_out;
    }
    if (in_features == 0) {
        if (bias_ptr != nullptr) {
            auto b_cast = bias_c.reshape({1, out_features}).to(out_st);
            y_out.reshape({batch_m, out_features}).copy_(b_cast.expand({batch_m, out_features}));
        } else {
            y_out.zero_();
        }
        return y_out;
    }

    const int64_t n_groups = (in_features + 7) / 8;
    TORCH_CHECK(meta_c.numel() >= out_features * n_groups, "meta buffer too small");
    TORCH_CHECK(lb_c.numel() >= out_features * n_groups * 8, "low_bytes buffer too small");

    const int64_t n_escapes = (esc_c.numel() > 0) ? (esc_c.numel() / 8) : 0;
    const uint16_t* escapes_ptr = (n_escapes > 0)
        ? reinterpret_cast<const uint16_t*>(esc_c.data_ptr())
        : nullptr;
    const uint32_t* meta_ptr =
        reinterpret_cast<const uint32_t*>(meta_c.data_ptr());
    const uint8_t* lb_ptr = lb_c.data_ptr<uint8_t>();

    const int grid = static_cast<int>(
        (out_features + NF12_WARPS_PER_BLOCK - 1) / NF12_WARPS_PER_BLOCK);
    const uint32_t exp_base_u32 = static_cast<uint32_t>(exp_base);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        dispatch_nf12_gemv_mchunk<float>(
            grid, x_c.data_ptr<float>(), lb_ptr, meta_ptr, escapes_ptr,
            bias_ptr, y_out.data_ptr(), static_cast<int>(batch_m),
            static_cast<int>(out_features), static_cast<int>(in_features),
            static_cast<int>(n_groups), n_escapes, exp_base_u32,
            bias_dtype_code, static_cast<int>(out_dtype_code), stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        dispatch_nf12_gemv_mchunk<__half>(
            grid, reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            lb_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out.data_ptr(),
            static_cast<int>(batch_m), static_cast<int>(out_features),
            static_cast<int>(in_features), static_cast<int>(n_groups),
            n_escapes, exp_base_u32, bias_dtype_code,
            static_cast<int>(out_dtype_code), stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch_nf12_gemv_mchunk<__nv_bfloat16>(
            grid, reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            lb_ptr, meta_ptr, escapes_ptr, bias_ptr, y_out.data_ptr(),
            static_cast<int>(batch_m), static_cast<int>(out_features),
            static_cast<int>(in_features), static_cast<int>(n_groups),
            n_escapes, exp_base_u32, bias_dtype_code,
            static_cast<int>(out_dtype_code), stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return y_out;
}

// ===========================================================================
// Kernel 4: mate_cuda_bhsd_to_fwht
//   - Single-launch fused [B, H, M, D] (bf16/fp16/fp32) -> [B, M, padded_in]
//     (fp32) transpose + zero-pad + signs_in (int8/fp32) + warp-butterfly FWHT.
//   - Eliminates transpose(1, 2).reshape().contiguous() and separate FWHT launch
//     before o_proj. Handles arbitrary head_dim D (fast bit-shift for power-of-2
//     D, exact div/mod for general D) and arbitrary input strides.
// ===========================================================================

template <typename InT, typename SignT>
__device__ __forceinline__ float v3_load_bhsd_signed(
    const InT* __restrict__ attn_ptr,
    const SignT* __restrict__ signs_in,
    int64_t bm_base,
    int64_t stride_h,
    int64_t stride_d,
    int head_dim,
    int d_shift,
    int in_dim,
    int col) {
    if (col >= in_dim) {
        return 0.0f;
    }
    int h, d;
    if (d_shift >= 0) {
        h = col >> d_shift;
        d = col & (head_dim - 1);
    } else {
        h = col / head_dim;
        d = col - h * head_dim;
    }
    const float xv = v3_to_f32(
        attn_ptr[bm_base + static_cast<int64_t>(h) * stride_h +
                 static_cast<int64_t>(d) * stride_d]);
    return xv * v3_to_f32(signs_in[col]);
}

__device__ __forceinline__ void v3_warp_store_i8_64(
    float v0, float v1, int lane, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    int q0 = static_cast<int>(rintf(v0 * inv)); q0 = max(-127, min(127, q0));
    int q1 = static_cast<int>(rintf(v1 * inv)); q1 = max(-127, min(127, q1));
    const uint16_t pk =
        static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
    reinterpret_cast<uint16_t*>(dst_i8)[lane] = pk;
}

__device__ __forceinline__ void v3_warp_store_i8_128(
    float v0, float v1, float v2, float v3, int lane,
    int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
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
}

template <typename InT, typename SignT, int SUBSPACE_DIM, bool OUT_I8>
__global__ void bhsd_to_fwht_kernel(
    const InT* __restrict__ attn_ptr,
    const SignT* __restrict__ signs_in,
    float* __restrict__ x_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    int64_t total_groups,
    int64_t stride_b,
    int64_t stride_h,
    int64_t stride_m,
    int64_t stride_d,
    int seq_m,
    int head_dim,
    int d_shift,
    int in_dim,
    int padded_in,
    int n_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp_global =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp_global < total_groups) {
        const int64_t bm = grp_global / n_groups;
        const int g = static_cast<int>(grp_global - bm * n_groups);
        const int64_t b = bm / seq_m;
        const int64_t m = bm - b * seq_m;

        const int64_t bm_base = b * stride_b + m * stride_m;
        const int group_col = g * SUBSPACE_DIM;
        const int64_t out_off = bm * static_cast<int64_t>(padded_in) + group_col;

        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = group_col + lane * 2;
            float v0 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 0);
            float v1 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 1);
            v3_fwht_64(v0, v1, lane);
            if constexpr (OUT_I8) {
                v3_warp_store_i8_64(v0, v1, lane, x_i8_out + out_off, x_sc_out + grp_global);
            } else {
                reinterpret_cast<float2*>(x_out + out_off)[lane] = make_float2(v0, v1);
            }
        } else {
            const int c0 = group_col + lane * 4;
            float v0 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 0);
            float v1 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 1);
            float v2 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 2);
            float v3 = v3_load_bhsd_signed(
                attn_ptr, signs_in, bm_base, stride_h, stride_d,
                head_dim, d_shift, in_dim, c0 + 3);
            v3_fwht_128(v0, v1, v2, v3, lane);
            if constexpr (OUT_I8) {
                v3_warp_store_i8_128(v0, v1, v2, v3, lane, x_i8_out + out_off, x_sc_out + grp_global);
            } else {
                reinterpret_cast<float4*>(x_out + out_off)[lane] =
                    make_float4(v0, v1, v2, v3);
            }
        }
    }
    v3_pdl_trigger_launch_completion();
}

template <typename InT, typename SignT, bool OUT_I8>
static void dispatch_bhsd_to_fwht_dim(
    const InT* attn_ptr,
    const SignT* s_ptr,
    float* out_ptr,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    int64_t total_groups,
    int64_t stride_b,
    int64_t stride_h,
    int64_t stride_m,
    int64_t stride_d,
    int seq_m,
    int head_dim,
    int d_shift,
    int in_dim,
    int padded_in,
    int n_groups,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int threads = (total_groups <= 256) ? 32 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid = static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);

    if (subspace_dim == 128) {
        bhsd_to_fwht_kernel<InT, SignT, 128, OUT_I8><<<grid, threads, 0, stream>>>(
            attn_ptr, s_ptr, out_ptr, x_i8_ptr, x_sc_ptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            seq_m, head_dim, d_shift, in_dim, padded_in, n_groups);
    } else {
        bhsd_to_fwht_kernel<InT, SignT, 64, OUT_I8><<<grid, threads, 0, stream>>>(
            attn_ptr, s_ptr, out_ptr, x_i8_ptr, x_sc_ptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            seq_m, head_dim, d_shift, in_dim, padded_in, n_groups);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, bool OUT_I8>
static void dispatch_bhsd_to_fwht_sign(
    const InT* attn_ptr,
    const torch::Tensor& signs_in,
    float* out_ptr,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    int64_t total_groups,
    int64_t stride_b,
    int64_t stride_h,
    int64_t stride_m,
    int64_t stride_d,
    int seq_m,
    int head_dim,
    int d_shift,
    int in_dim,
    int padded_in,
    int n_groups,
    int64_t subspace_dim,
    cudaStream_t stream) {
    if (signs_in.scalar_type() == torch::kChar) {
        dispatch_bhsd_to_fwht_dim<InT, int8_t, OUT_I8>(
            attn_ptr, signs_in.data_ptr<int8_t>(), out_ptr, x_i8_ptr, x_sc_ptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            seq_m, head_dim, d_shift, in_dim, padded_in, n_groups,
            subspace_dim, stream);
    } else if (signs_in.scalar_type() == torch::kFloat32) {
        dispatch_bhsd_to_fwht_dim<InT, float, OUT_I8>(
            attn_ptr, signs_in.data_ptr<float>(), out_ptr, x_i8_ptr, x_sc_ptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            seq_m, head_dim, d_shift, in_dim, padded_in, n_groups,
            subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
}

torch::Tensor mate_cuda_bhsd_to_fwht(
    torch::Tensor attn_bhsd,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    TORCH_CHECK(attn_bhsd.is_cuda(), "attn_bhsd must be a CUDA tensor");
    TORCH_CHECK(signs_in.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(attn_bhsd.dim() == 4, "attn_bhsd must have 4 dimensions [B, H, M, D]");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0),
                "padded_in must be positive and divisible by subspace_dim");

    const int64_t B = attn_bhsd.size(0);
    const int64_t H = attn_bhsd.size(1);
    const int64_t M = attn_bhsd.size(2);
    const int64_t D = attn_bhsd.size(3);
    const int64_t in_dim = H * D;
    TORCH_CHECK(padded_in >= in_dim, "padded_in must be >= H * D");
    TORCH_CHECK(signs_in.numel() == padded_in, "signs_in length must match padded_in");

    c10::cuda::CUDAGuard device_guard(attn_bhsd.device());
    auto s_c = signs_in.contiguous();
    auto out = torch::empty({B, M, padded_in}, attn_bhsd.options().dtype(torch::kFloat32));

    if (B == 0 || M == 0) {
        return out;
    }
    if (H == 0 || D == 0) {
        out.zero_();
        return out;
    }

    int d_shift = -1;
    if (D > 0 && (D & (D - 1)) == 0) {
        int s = 0;
        int64_t tmp = D;
        while (tmp > 1) {
            tmp >>= 1;
            ++s;
        }
        d_shift = s;
    }

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    const int64_t total_groups = B * M * n_groups;
    const int64_t stride_b = attn_bhsd.stride(0);
    const int64_t stride_h = attn_bhsd.stride(1);
    const int64_t stride_m = attn_bhsd.stride(2);
    const int64_t stride_d = attn_bhsd.stride(3);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (attn_bhsd.scalar_type() == torch::kFloat32) {
        dispatch_bhsd_to_fwht_sign<float, false>(
            attn_bhsd.data_ptr<float>(), s_c, out.data_ptr<float>(), nullptr, nullptr,
            total_groups, stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else if (attn_bhsd.scalar_type() == torch::kFloat16) {
        dispatch_bhsd_to_fwht_sign<__half, false>(
            reinterpret_cast<const __half*>(attn_bhsd.data_ptr<at::Half>()),
            s_c, out.data_ptr<float>(), nullptr, nullptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else if (attn_bhsd.scalar_type() == torch::kBFloat16) {
        dispatch_bhsd_to_fwht_sign<__nv_bfloat16, false>(
            reinterpret_cast<const __nv_bfloat16*>(attn_bhsd.data_ptr<at::BFloat16>()),
            s_c, out.data_ptr<float>(), nullptr, nullptr, total_groups,
            stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "attn_bhsd must be float32, float16, or bfloat16");
    }

    return out;
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_bhsd_to_fwht_i8(
    torch::Tensor attn_bhsd,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    TORCH_CHECK(attn_bhsd.is_cuda() && signs_in.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(attn_bhsd.dim() == 4, "attn_bhsd must have 4 dimensions [B, H, M, D]");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0), "invalid padded_in");

    const int64_t B = attn_bhsd.size(0);
    const int64_t H = attn_bhsd.size(1);
    const int64_t M = attn_bhsd.size(2);
    const int64_t D = attn_bhsd.size(3);
    const int64_t in_dim = H * D;
    const int n_groups = static_cast<int>(padded_in / subspace_dim);

    c10::cuda::CUDAGuard device_guard(attn_bhsd.device());
    auto s_c = signs_in.contiguous();
    auto x_i8 = torch::empty({B, M, padded_in}, attn_bhsd.options().dtype(torch::kChar));
    auto x_sc = torch::empty({B, M, n_groups}, attn_bhsd.options().dtype(torch::kFloat32));
    if (B == 0 || M == 0 || H == 0 || D == 0) {
        x_i8.zero_();
        x_sc.fill_(1.0f);
        return {x_i8, x_sc};
    }

    int d_shift = -1;
    if (D > 0 && (D & (D - 1)) == 0) {
        int s = 0;
        int64_t tmp = D;
        while (tmp > 1) { tmp >>= 1; ++s; }
        d_shift = s;
    }

    const int64_t total_groups = B * M * n_groups;
    const int64_t stride_b = attn_bhsd.stride(0);
    const int64_t stride_h = attn_bhsd.stride(1);
    const int64_t stride_m = attn_bhsd.stride(2);
    const int64_t stride_d = attn_bhsd.stride(3);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (attn_bhsd.scalar_type() == torch::kFloat32) {
        dispatch_bhsd_to_fwht_sign<float, true>(
            attn_bhsd.data_ptr<float>(), s_c, nullptr, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            total_groups, stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else if (attn_bhsd.scalar_type() == torch::kFloat16) {
        dispatch_bhsd_to_fwht_sign<__half, true>(
            reinterpret_cast<const __half*>(attn_bhsd.data_ptr<at::Half>()),
            s_c, nullptr, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), total_groups,
            stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else if (attn_bhsd.scalar_type() == torch::kBFloat16) {
        dispatch_bhsd_to_fwht_sign<__nv_bfloat16, true>(
            reinterpret_cast<const __nv_bfloat16*>(attn_bhsd.data_ptr<at::BFloat16>()),
            s_c, nullptr, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), total_groups,
            stride_b, stride_h, stride_m, stride_d,
            static_cast<int>(M), static_cast<int>(D), d_shift,
            static_cast<int>(in_dim), static_cast<int>(padded_in),
            n_groups, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "attn_bhsd must be float32, float16, or bfloat16");
    }

    return {x_i8, x_sc};
}

#endif  // !MATE_T2TC_ONLY

#ifdef MATE_T2TC_ONLY

// ===========================================================================
// Kernel 5: mate_cuda_trellis_gemm_t2tc
//   - Direct-to-register Trellis-to-TensorCore GEMM for all M >= 1 (M >= 2
//     primary path, removing the batch_m <= 16 prefill and B=64 cliff).
//   - sm_80+ / sm_89 / sm_120: Swap-AB IMMA.16832 (s8 x s8 -> s32) tiling
//     arbitrary M across gridDim.y in M_TILE in {8, 16, 32} blocks, reading
//     each compressed CPTC weight tile directly into registers once across
//     all M_TILE rows (zero weight SMEM, zero stack spills).
//   - sm_120a (when use_nvfp4_sm120a == true): snaps decoded 16-element tiles
//     to E2M1 + UE4M3 block scales and invokes native
//     mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.
//   - deterministic == true: fixes split_k = 1 and M_TILE = 16 independent of
//     M for bitwise-identical outputs across M = 1, 2, 8, 64, 512.
//   - < sm_80: bit-exact dp4a.s32.s32 fallback.
// ===========================================================================

static constexpr int T2TC_WARPS_PER_BLOCK = 4;
static constexpr int T2TC_BLOCK_THREADS = 128;

__device__ __forceinline__ float v3_ldg_scale_opt(
    const void* __restrict__ ptr, int64_t idx, bool is_fp16) {
    return is_fp16 ? v3_ldg_tile_scale<true>(ptr, idx)
                   : v3_ldg_tile_scale<false>(ptr, idx);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void v3_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
#endif

__device__ __forceinline__ uint32_t v3_f32_to_e2m1_nibble(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag = 0u;
    mag += static_cast<uint32_t>(a >= 0.25f);
    mag += static_cast<uint32_t>(a >= 0.75f);
    mag += static_cast<uint32_t>(a >= 1.25f);
    mag += static_cast<uint32_t>(a >= 1.75f);
    mag += static_cast<uint32_t>(a >= 2.50f);
    mag += static_cast<uint32_t>(a >= 3.50f);
    mag += static_cast<uint32_t>(a >= 5.00f);
    return sign | mag;
}

__device__ __forceinline__ float v3_e2m1_nibble_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t twice = (0xC8643210u >> (mag << 2)) & 0xFu;
    const float v = static_cast<float>(twice) * 0.5f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t v3_f32x2_to_e2m1x2(float lo, float hi) {
#if MATE_V3_HAS_SM120A_PTX
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 tmp;\n"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n"
        "cvt.u32.u8 %0, tmp;\n"
        "}\n"
        : "=r"(out)
        : "f"(hi), "f"(lo));
    return out & 0xFFu;
#else
    return v3_f32_to_e2m1_nibble(lo) | (v3_f32_to_e2m1_nibble(hi) << 4);
#endif
}

__device__ __forceinline__ uint8_t v3_f32_to_ue4m3(float v) {
    if (v <= 0.0f) {
        return 0u;
    }
    if (v >= 448.0f) {
        return 0x7Eu;
    }
    const uint32_t u = __float_as_uint(v);
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 120;  // 127 - 7
    if (exp <= 0) {
        int m = static_cast<int>(rintf(v * 512.0f));
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return static_cast<uint8_t>(m);
    }
    uint32_t mant = ((u >> 20) & 7u) + ((u >> 19) & 1u);
    if (mant >= 8u) {
        mant = 0u;
        ++exp;
    }
    if (exp > 15) {
        return 0x7Eu;
    }
    uint32_t code = (static_cast<uint32_t>(exp) << 3) | mant;
    if (code > 0x7Eu) {
        code = 0x7Eu;
    }
    return static_cast<uint8_t>(code);
}

__device__ __forceinline__ float v3_ue4m3_to_f32(uint8_t s) {
    const int e = static_cast<int>((s >> 3) & 0xFu);
    const int m = static_cast<int>(s & 7u);
    if (e == 0) {
        return static_cast<float>(m) * (1.0f / 512.0f);
    }
    const uint32_t fbits =
        (static_cast<uint32_t>(e + 120) << 23) | (static_cast<uint32_t>(m) << 20);
    return __uint_as_float(fbits);
}

#if MATE_V3_HAS_SM120A_PTX
__device__ __forceinline__ void v3_mma_m16n8k64_nvf4_sm120a(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
    const uint16_t bid_a = 0u;
    const uint16_t tid_a = 0u;
    const uint16_t bid_b = 0u;
    const uint16_t tid_b = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b));
}
#endif

template <int LUT_MODE>
struct V3T2tcLutStorage;

template <>
struct V3T2tcLutStorage<0> {
    union {
        uint8_t state_i8[1024];         // 1 KB SMEM for L <= 10 (IMMA / legacy NVFP4)
        uint8_t state_e2m1_pair[1024];  // 1 KB SMEM for L <= 10 (SplitE2M1: a_i | (b_i << 4))
    };
};

template <>
struct V3T2tcLutStorage<1> {
    uint8_t pad[4];  // Dynamic SMEM uint8_t[2048/4096] for L = 11..12
};

template <>
struct V3T2tcLutStorage<2> {
    float lut64[64];  // 256 B SMEM for L = 13..16
};

template <int LUT_MODE>
__device__ __forceinline__ uint32_t v3_t2tc_state_to_u8(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const V3T2tcLutStorage<LUT_MODE>& lut_smem,
    const uint8_t* __restrict__ dyn_lut_u8) {
    if constexpr (LUT_MODE == 0) {
        return static_cast<uint32_t>(lut_smem.state_i8[q]);
    } else if constexpr (LUT_MODE == 1) {
        return static_cast<uint32_t>(dyn_lut_u8[q]);
    } else {
        const float val = is_ih4
            ? v3_decode_ih4_dp4a(q, ih4_mult)
            : v3_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
        int qi = static_cast<int>(rintf(val * inv_w));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    }
}

template <int BITS>
inline __host__ __device__ constexpr int v3_t2tc_tile_smem_u4_stride() {
    constexpr int U4_PER_TILE = 2 * BITS;
    return ((U4_PER_TILE & 7) == 0) ? (U4_PER_TILE + 1) : U4_PER_TILE;
}

template <int SUBSPACE_DIM, int BITS>
__device__ __forceinline__ void v3_t2tc_stage_w_u4(
    const uint32_t* __restrict__ packed_u32,
    uint4* __restrict__ sh_w_warp,
    int p_base,
    int total_blocks,
    int g,
    int n_groups,
    int lane) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int U4_PER_TILE = 2 * BITS;
    constexpr int SH_W_TILE_U4 = v3_t2tc_tile_smem_u4_stride<BITS>();
    constexpr int TOTAL_U4 = TILES_PER_WARP * U4_PER_TILE;

    #pragma unroll
    for (int idx = lane; idx < TOTAL_U4; idx += 32) {
        const int t = idx / U4_PER_TILE;
        const int u4_i = idx - t * U4_PER_TILE;
        const int p = (p_base + t < total_blocks) ? (p_base + t) : (total_blocks - 1);
        const int64_t tile_idx = static_cast<int64_t>(p) * n_groups + g;
        const uint4* src =
            reinterpret_cast<const uint4*>(packed_u32 + tile_idx * WORDS_PER_TILE) + u4_i;
        sh_w_warp[t * SH_W_TILE_U4 + u4_i] = v3_ldg_weight_na_u4(src);
    }
}

template <int BITS>
__device__ __forceinline__ void v3_t2tc_stage_single_tile_u4(
    const uint32_t* __restrict__ tile_ptr,
    uint4* __restrict__ sh_tile_u4,
    int lane) {
    constexpr int U4_PER_TILE = 2 * BITS;
    if (lane < U4_PER_TILE) {
        sh_tile_u4[lane] = v3_ldg_weight_na_u4(
            reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ uint32_t v3_t2tc_extract_quad_i8_smem(
    const uint32_t* __restrict__ tile_smem,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const V3T2tcLutStorage<LUT_MODE>& lut_smem,
    const uint8_t* __restrict__ dyn_lut_u8) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w0_idx = bit_pos >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31);

    const uint32_t w0 = tile_smem[w0_idx];
    const uint32_t w1 = tile_smem[w1_idx];
    const uint32_t win_lo = v3_funnelshift_r(w0, w1, b_off);

    uint32_t q0, q1, q2, q3;
    if constexpr (BITS <= 5 || LUT_MODE < 2) {
        q0 = win_lo & u_mask;
        q1 = (win_lo >> BITS) & u_mask;
        q2 = (win_lo >> (2 * BITS)) & u_mask;
        q3 = (win_lo >> (3 * BITS)) & u_mask;
    } else {
        const int w2_idx = (w1_idx + 1 < WORDS_PER_TILE) ? (w1_idx + 1) : 0;
        const uint32_t w2 = tile_smem[w2_idx];
        const uint32_t win_hi = v3_funnelshift_r(w1, w2, b_off);
        q0 = win_lo & u_mask;
        q1 = (win_lo >> 6) & u_mask;
        q2 = (win_lo >> 12) & u_mask;
        q3 = v3_funnelshift_r(win_lo, win_hi, 18u) & u_mask;
    }

    const uint32_t b0 = v3_t2tc_state_to_u8<LUT_MODE>(
        q0, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b1 = v3_t2tc_state_to_u8<LUT_MODE>(
        q1, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b2 = v3_t2tc_state_to_u8<LUT_MODE>(
        q2, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b3 = v3_t2tc_state_to_u8<LUT_MODE>(
        q3, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    return v3_pack_u8x4_imad(b0, b1, b2, b3);
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ uint32_t v3_t2tc_extract_oct_e2m1_smem(
    const uint32_t* __restrict__ tile_smem,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    float i8_to_e2m1,
    const V3T2tcLutStorage<LUT_MODE>& lut_smem,
    const uint8_t* __restrict__ dyn_lut_u8) {
    const uint32_t q_lo = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
        tile_smem, rr, k, m_bits, u_mask, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t q_hi = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
        tile_smem, rr, k + 4, m_bits, u_mask, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const float w0 = static_cast<float>(static_cast<int8_t>(q_lo & 0xFFu)) * i8_to_e2m1;
    const float w1 = static_cast<float>(static_cast<int8_t>((q_lo >> 8) & 0xFFu)) * i8_to_e2m1;
    const float w2 = static_cast<float>(static_cast<int8_t>((q_lo >> 16) & 0xFFu)) * i8_to_e2m1;
    const float w3 = static_cast<float>(static_cast<int8_t>((q_lo >> 24) & 0xFFu)) * i8_to_e2m1;
    const float w4 = static_cast<float>(static_cast<int8_t>(q_hi & 0xFFu)) * i8_to_e2m1;
    const float w5 = static_cast<float>(static_cast<int8_t>((q_hi >> 8) & 0xFFu)) * i8_to_e2m1;
    const float w6 = static_cast<float>(static_cast<int8_t>((q_hi >> 16) & 0xFFu)) * i8_to_e2m1;
    const float w7 = static_cast<float>(static_cast<int8_t>((q_hi >> 24) & 0xFFu)) * i8_to_e2m1;
    const uint32_t p0 = v3_f32x2_to_e2m1x2(w0, w1);
    const uint32_t p1 = v3_f32x2_to_e2m1x2(w2, w3);
    const uint32_t p2 = v3_f32x2_to_e2m1x2(w4, w5);
    const uint32_t p3 = v3_f32x2_to_e2m1x2(w6, w7);
    return v3_pack_u8x4_imad(p0, p1, p2, p3);
}

// SplitE2M1-T2TC direct nibble-plane extractor (0 runtime cvt.e2m1x2 on weights,
// 0 float ops, 0 lmem). PLANE_HI=true reads low nibble a_i; PLANE_HI=false reads
// high nibble b_i from pre-baked state_e2m1_pair[1024] (c_i = a_i + 2^-3 * b_i).
template <int SUBSPACE_DIM, int BITS, bool PLANE_HI>
__device__ __forceinline__ uint32_t v3_t2tc_extract_oct_e2m1_plane_smem(
    const uint32_t* __restrict__ tile_smem,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    const uint8_t* __restrict__ state_e2m1_pair) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bp0 = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bp0 < 0) bp0 += TOTAL_BITS;
    const int i0 = bp0 >> 5;
    const int i1 = (i0 + 1 < WORDS_PER_TILE) ? (i0 + 1) : 0;
    const uint32_t win0 = v3_funnelshift_r(
        tile_smem[i0], tile_smem[i1], static_cast<uint32_t>(bp0 & 31));

    int bp1 = (rr * SUBSPACE_DIM + k + 4) * BITS - m_bits;
    if (bp1 < 0) bp1 += TOTAL_BITS;
    const int j0 = bp1 >> 5;
    const int j1 = (j0 + 1 < WORDS_PER_TILE) ? (j0 + 1) : 0;
    const uint32_t win1 = v3_funnelshift_r(
        tile_smem[j0], tile_smem[j1], static_cast<uint32_t>(bp1 & 31));

    const uint32_t q0 = win0 & u_mask;
    const uint32_t q1 = (win0 >> BITS) & u_mask;
    const uint32_t q2 = (win0 >> (2 * BITS)) & u_mask;
    const uint32_t q3 = (win0 >> (3 * BITS)) & u_mask;
    const uint32_t q4 = win1 & u_mask;
    const uint32_t q5 = (win1 >> BITS) & u_mask;
    const uint32_t q6 = (win1 >> (2 * BITS)) & u_mask;
    const uint32_t q7 = (win1 >> (3 * BITS)) & u_mask;

    const uint32_t e0 = static_cast<uint32_t>(state_e2m1_pair[q0]);
    const uint32_t e1 = static_cast<uint32_t>(state_e2m1_pair[q1]);
    const uint32_t e2 = static_cast<uint32_t>(state_e2m1_pair[q2]);
    const uint32_t e3 = static_cast<uint32_t>(state_e2m1_pair[q3]);
    const uint32_t e4 = static_cast<uint32_t>(state_e2m1_pair[q4]);
    const uint32_t e5 = static_cast<uint32_t>(state_e2m1_pair[q5]);
    const uint32_t e6 = static_cast<uint32_t>(state_e2m1_pair[q6]);
    const uint32_t e7 = static_cast<uint32_t>(state_e2m1_pair[q7]);

    const uint32_t n0 = PLANE_HI ? (e0 & 0xFu) : ((e0 >> 4) & 0xFu);
    const uint32_t n1 = PLANE_HI ? (e1 & 0xFu) : ((e1 >> 4) & 0xFu);
    const uint32_t n2 = PLANE_HI ? (e2 & 0xFu) : ((e2 >> 4) & 0xFu);
    const uint32_t n3 = PLANE_HI ? (e3 & 0xFu) : ((e3 >> 4) & 0xFu);
    const uint32_t n4 = PLANE_HI ? (e4 & 0xFu) : ((e4 >> 4) & 0xFu);
    const uint32_t n5 = PLANE_HI ? (e5 & 0xFu) : ((e5 >> 4) & 0xFu);
    const uint32_t n6 = PLANE_HI ? (e6 & 0xFu) : ((e6 >> 4) & 0xFu);
    const uint32_t n7 = PLANE_HI ? (e7 & 0xFu) : ((e7 >> 4) & 0xFu);

    const uint32_t p0 = n0 | (n1 << 4);
    const uint32_t p1 = n2 | (n3 << 4);
    const uint32_t p2 = n4 | (n5 << 4);
    const uint32_t p3 = n6 | (n7 << 4);
    return v3_pack_u8x4_imad(p0, p1, p2, p3);
}

template <int SUBSPACE_DIM, int M_TILE>
__device__ __forceinline__ void v3_t2tc_stage_x_i8(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    bool x_scales_fp16,
    uint4* __restrict__ sh_x_u4,
    float* __restrict__ sh_xsc,
    int m_base,
    int m_cnt,
    int g,
    int n_groups,
    int padded_in,
    int tid) {
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int SH_X_STRIDE_U4 = SUBSPACE_U4 + 1;
    constexpr int TOTAL_U4 = M_TILE * SUBSPACE_U4;
    const int g_col = g * SUBSPACE_DIM;

    for (int idx = tid; idx < TOTAL_U4; idx += T2TC_BLOCK_THREADS) {
        const int n = idx / SUBSPACE_U4;
        const int c = idx - n * SUBSPACE_U4;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (n < m_cnt) {
            const int8_t* row_ptr =
                x_rot_i8 + static_cast<int64_t>(m_base + n) * padded_in + g_col + c * 16;
            val = v3_ldg_act_u4(reinterpret_cast<const uint4*>(row_ptr));
        }
        sh_x_u4[n * SH_X_STRIDE_U4 + c] = val;
    }

    if (tid < M_TILE) {
        sh_xsc[tid] = (tid < m_cnt)
            ? v3_ldg_scale_opt(
                  x_scales,
                  static_cast<int64_t>(m_base + tid) * n_groups + g,
                  x_scales_fp16)
            : 0.0f;
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE, int M_TILE>
__global__ void __launch_bounds__(T2TC_BLOCK_THREADS, (M_TILE <= 8) ? 6 : 4)
trellis_gemm_t2tc_imma_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int res_dtype_code,
    int out_dtype_code,
    int split_k) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;
    constexpr int SH_W_TILE_U4 = v3_t2tc_tile_smem_u4_stride<BITS>();
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int SH_X_STRIDE_U4 = SUBSPACE_U4 + 1;
    constexpr int SH_X_STRIDE_U32 = SH_X_STRIDE_U4 * 4;
    constexpr int N_TILES = M_TILE / 8;

    constexpr int N_STAGES = (M_TILE <= 16) ? 2 : 1;
    __shared__ uint4 sh_x_u4[N_STAGES][M_TILE * SH_X_STRIDE_U4];
    __shared__ uint4 sh_w[N_STAGES][T2TC_WARPS_PER_BLOCK][TILES_PER_WARP * SH_W_TILE_U4];
    __shared__ float sh_xsc[N_STAGES][M_TILE];
    __shared__ V3T2tcLutStorage<LUT_MODE> lut_smem;
    extern __shared__ uint8_t t2tc_dyn_lut_u8[];

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);

    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += T2TC_BLOCK_THREADS) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            lut_smem.state_i8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += T2TC_BLOCK_THREADS) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            t2tc_dyn_lut_u8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global = static_cast<int>(blockIdx.x) * T2TC_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
    if (m_base >= batch_m) {
        return;
    }
    int m_cnt = batch_m - m_base;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.z);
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
    const int p_lo = (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
    const int p_hi = (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);
    const int sh_w_lo_off = t_lo * SH_W_TILE_U4;
    const int sh_w_hi_off = t_hi * SH_W_TILE_U4;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    v3_pdl_wait_dependents();

    if constexpr (N_STAGES == 2) {
        if (g_start < g_end) {
            v3_t2tc_stage_x_i8<SUBSPACE_DIM, M_TILE>(
                x_rot_i8, x_scales, x_scales_fp16, sh_x_u4[0], sh_xsc[0],
                m_base, m_cnt, g_start, n_groups, padded_in, tid);
            if (warp_active) {
                v3_t2tc_stage_w_u4<SUBSPACE_DIM, BITS>(
                    packed_u32, sh_w[0][w], p_base, total_blocks, g_start, n_groups, lane);
            }
            __syncthreads();
        }
    }

    int stage = 0;
    for (int g = g_start; g < g_end; ++g) {
        if constexpr (N_STAGES == 1) {
            v3_t2tc_stage_x_i8<SUBSPACE_DIM, M_TILE>(
                x_rot_i8, x_scales, x_scales_fp16, sh_x_u4[0], sh_xsc[0],
                m_base, m_cnt, g, n_groups, padded_in, tid);
            if (warp_active) {
                v3_t2tc_stage_w_u4<SUBSPACE_DIM, BITS>(
                    packed_u32, sh_w[0][w], p_base, total_blocks, g, n_groups, lane);
            }
            __syncthreads();
        } else {
            const int next_stage = stage ^ 1;
            if (g + 1 < g_end) {
                v3_t2tc_stage_x_i8<SUBSPACE_DIM, M_TILE>(
                    x_rot_i8, x_scales, x_scales_fp16, sh_x_u4[next_stage], sh_xsc[next_stage],
                    m_base, m_cnt, g + 1, n_groups, padded_in, tid);
                if (warp_active) {
                    v3_t2tc_stage_w_u4<SUBSPACE_DIM, BITS>(
                        packed_u32, sh_w[next_stage][w], p_base, total_blocks, g + 1, n_groups, lane);
                }
            }
        }
        const int cur = (N_STAGES == 2) ? stage : 0;
        const uint32_t* const sh_x = reinterpret_cast<const uint32_t*>(sh_x_u4[cur]);
        const float* const sh_xsc_cur = sh_xsc[cur];
        const uint32_t* const sh_tile_lo =
            reinterpret_cast<const uint32_t*>(sh_w[cur][w] + sh_w_lo_off);
        const uint32_t* const sh_tile_hi =
            reinterpret_cast<const uint32_t*>(sh_w[cur][w] + sh_w_hi_off);

        if (warp_active) {
            const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g;
            const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g;

            int32_t tmp[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tmp[nt][0] = 0;
                tmp[nt][1] = 0;
                tmp[nt][2] = 0;
                tmp[nt][3] = 0;
            }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 32) {
                const int k0 = k_step + 4 * tid_in_grp;
                const int k16 = k0 + 16;

                const uint32_t a0_r = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_lo, rr_lo, k0, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);
                const uint32_t a1_r = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_hi, rr_hi, k0, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);
                const uint32_t a2_r = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_lo, rr_lo, k16, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);
                const uint32_t a3_r = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_hi, rr_hi, k16, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint32_t* sh_x_row =
                        sh_x + (nt * 8 + group_id) * SH_X_STRIDE_U32;
                    const uint32_t b0_r = sh_x_row[k0 >> 2];
                    const uint32_t b1_r = sh_x_row[k16 >> 2];
                    v3_mma_m16n8k32_s8(
                        tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                        a0_r, a1_r, a2_r, a3_r,
                        b0_r, b1_r,
                        tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
                }
            }
#else
            #pragma unroll
            for (int k = 0; k < SUBSPACE_DIM; k += 4) {
                const uint32_t w_lo = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_lo, rr_lo, k, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);
                const uint32_t w_hi = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_hi, rr_hi, k, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, t2tc_dyn_lut_u8);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int n0 = nt * 8 + 2 * tid_in_grp;
                    const uint32_t x0 = sh_x[n0 * SH_X_STRIDE_U32 + (k >> 2)];
                    const uint32_t x1 = sh_x[(n0 + 1) * SH_X_STRIDE_U32 + (k >> 2)];
                    tmp[nt][0] = v3_dp4a_s8(w_lo, x0, tmp[nt][0]);
                    tmp[nt][1] = v3_dp4a_s8(w_lo, x1, tmp[nt][1]);
                    tmp[nt][2] = v3_dp4a_s8(w_hi, x0, tmp[nt][2]);
                    tmp[nt][3] = v3_dp4a_s8(w_hi, x1, tmp[nt][3]);
                }
            }
#endif

            const float s_lo = (r_lo < out_features)
                ? (v3_ldg_scale_opt(tile_scales, tile_idx_lo, w_scales_fp16) * w_code_scale)
                : 0.0f;
            const float s_hi = (r_hi < out_features)
                ? (v3_ldg_scale_opt(tile_scales, tile_idx_hi, w_scales_fp16) * w_code_scale)
                : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const float xs0 = sh_xsc_cur[n0];
                const float xs1 = sh_xsc_cur[n0 + 1];
                acc[nt][0] = fmaf(static_cast<float>(tmp[nt][0]), s_lo * xs0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(tmp[nt][1]), s_lo * xs1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(tmp[nt][2]), s_hi * xs0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(tmp[nt][3]), s_hi * xs1, acc[nt][3]);
            }
        }
        if constexpr (N_STAGES == 2) {
            if (g + 1 < g_end) {
                __syncthreads();
            }
            stage ^= 1;
        } else {
            __syncthreads();
        }
    }

    const int64_t out_stride_m = static_cast<int64_t>(out_features);
    const int64_t part_sk_off =
        (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    if (warp_active) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n0 = nt * 8 + 2 * tid_in_grp;
            const int n1 = n0 + 1;
            if (r_lo < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][0];
                    } else {
                        float v = acc[nt][0];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][1];
                    } else {
                        float v = acc[nt][1];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
            if (r_hi < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][2];
                    } else {
                        float v = acc[nt][2];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][3];
                    } else {
                        float v = acc[nt][3];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }
    }
    v3_pdl_trigger_launch_completion();
}

#if MATE_V3_ENABLE_SM120A_KERNELS
template <int SUBSPACE_DIM, int BITS, int LUT_MODE, int M_TILE,
          bool TWO_TERM_FP4 = false, bool SPLIT_E2M1 = false>
__global__ void __launch_bounds__(T2TC_BLOCK_THREADS, 4)
trellis_gemm_t2tc_nvfp4_sm120a_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int res_dtype_code,
    int out_dtype_code,
    int split_k) {
#if MATE_V3_HAS_SM120A_PTX
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;
    constexpr int SH_W_TILE_U4 = v3_t2tc_tile_smem_u4_stride<BITS>();
    constexpr int SUBSPACE_U4 = SUBSPACE_DIM >> 4;
    constexpr int SH_X_STRIDE_U4 = SUBSPACE_U4 + 1;
    constexpr int SH_X_STRIDE_U32 = SH_X_STRIDE_U4 * 4;
    constexpr int N_TILES = M_TILE / 8;

    __shared__ uint4 sh_x_u4[M_TILE * SH_X_STRIDE_U4];
    __shared__ uint4 sh_w[T2TC_WARPS_PER_BLOCK][TILES_PER_WARP * SH_W_TILE_U4];
    __shared__ float sh_xsc[M_TILE];
    __shared__ V3T2tcLutStorage<LUT_MODE> lut_smem;
    extern __shared__ uint8_t t2tc_nvf4_dyn_lut_u8[];
    uint32_t* const sh_x = reinterpret_cast<uint32_t*>(sh_x_u4);

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);
    // Map int8 weight [-127, 127] onto E2M1 full dynamic range [-6.0, 6.0].
    constexpr float I8_TO_E2M1 = 6.0f / 127.0f;
    const float w_fp4_scale = w_code_scale * (127.0f / 6.0f);

    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        if constexpr (SPLIT_E2M1) {
            // Pre-bake dual-plane E2M1 LUT: c_i = a_i + 2^-3 * b_i packed as a_i | (b_i << 4).
            // Executed once per CTA in prologue -> 0 runtime cvt.e2m1x2 on weights in K-loop.
            const float inv_w_e2m1 = 6.0f / max_abs;
            for (int q = tid; q < n_states; q += T2TC_BLOCK_THREADS) {
                const float val = is_ih4
                    ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                    : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
                const float w_scaled = val * inv_w_e2m1;
                const uint32_t a_nib = v3_f32_to_e2m1_nibble(w_scaled);
                const float rem = (w_scaled - v3_e2m1_nibble_to_f32(a_nib)) * 8.0f;
                const uint32_t b_nib = v3_f32_to_e2m1_nibble(rem);
                lut_smem.state_e2m1_pair[q] = static_cast<uint8_t>(a_nib | (b_nib << 4));
            }
        } else {
            for (int q = tid; q < n_states; q += T2TC_BLOCK_THREADS) {
                const float val = is_ih4
                    ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                    : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
                int qi = static_cast<int>(rintf(val * inv_w));
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                lut_smem.state_i8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += T2TC_BLOCK_THREADS) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            t2tc_nvf4_dyn_lut_u8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global = static_cast<int>(blockIdx.x) * T2TC_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
    if (m_base >= batch_m) {
        return;
    }
    int m_cnt = batch_m - m_base;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.z);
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
    const int p_lo = (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
    const int p_hi = (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);
    const uint32_t* sh_tile_lo =
        reinterpret_cast<const uint32_t*>(sh_w[w] + t_lo * SH_W_TILE_U4);
    const uint32_t* sh_tile_hi =
        reinterpret_cast<const uint32_t*>(sh_w[w] + t_hi * SH_W_TILE_U4);

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // UE4M3 A-operand scales: 0x38 = 1.0 exact, 0x20 = 2^-3 = 0.125 exact.
    constexpr uint32_t SFA_HI = 0x38383838u;
    constexpr uint32_t SFA_LO = 0x20202020u;
    constexpr uint32_t SFA_UNIT = SFA_HI;
    const int grp_base_lane = group_id << 2;

    v3_pdl_wait_dependents();

    for (int g = g_start; g < g_end; ++g) {
        v3_t2tc_stage_x_i8<SUBSPACE_DIM, M_TILE>(
            x_rot_i8, x_scales, x_scales_fp16, sh_x_u4, sh_xsc,
            m_base, m_cnt, g, n_groups, padded_in, tid);
        if (warp_active) {
            v3_t2tc_stage_w_u4<SUBSPACE_DIM, BITS>(
                packed_u32, sh_w[w], p_base, total_blocks, g, n_groups, lane);
        }
        __syncthreads();

        if (warp_active) {
            const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g;
            const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g;

            float tmp_f[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tmp_f[nt][0] = 0.0f;
                tmp_f[nt][1] = 0.0f;
                tmp_f[nt][2] = 0.0f;
                tmp_f[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 64) {
                const int k0 = k_step + 8 * tid_in_grp;
                const int k32 = k0 + 32;

                if constexpr (SPLIT_E2M1 && LUT_MODE == 0) {
                    // Sequential w_hi (SFA_HI=1.0) then w_lo (SFA_LO=2^-3) reusing
                    // the same a0_r..a3_r and tmp_f registers (0 weight cvt.e2m1x2, lmem == 0).
                    uint32_t a0_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, true>(
                        sh_tile_lo, rr_lo, k0, m_bits, u_mask, lut_smem.state_e2m1_pair);
                    uint32_t a1_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, true>(
                        sh_tile_hi, rr_hi, k0, m_bits, u_mask, lut_smem.state_e2m1_pair);
                    uint32_t a2_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, true>(
                        sh_tile_lo, rr_lo, k32, m_bits, u_mask, lut_smem.state_e2m1_pair);
                    uint32_t a3_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, true>(
                        sh_tile_hi, rr_hi, k32, m_bits, u_mask, lut_smem.state_e2m1_pair);

                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint32_t sfa_cur = (pass == 0) ? SFA_HI : SFA_LO;
                        if (pass == 1) {
                            a0_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, false>(
                                sh_tile_lo, rr_lo, k0, m_bits, u_mask, lut_smem.state_e2m1_pair);
                            a1_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, false>(
                                sh_tile_hi, rr_hi, k0, m_bits, u_mask, lut_smem.state_e2m1_pair);
                            a2_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, false>(
                                sh_tile_lo, rr_lo, k32, m_bits, u_mask, lut_smem.state_e2m1_pair);
                            a3_r = v3_t2tc_extract_oct_e2m1_plane_smem<SUBSPACE_DIM, BITS, false>(
                                sh_tile_hi, rr_hi, k32, m_bits, u_mask, lut_smem.state_e2m1_pair);
                        }

                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint32_t* sh_x_row =
                                sh_x + (nt * 8 + group_id) * SH_X_STRIDE_U32;
                            const uint32_t x0 = sh_x_row[(k0 >> 2) + 0];
                            const uint32_t x1 = sh_x_row[(k0 >> 2) + 1];
                            const uint32_t x2 = sh_x_row[(k32 >> 2) + 0];
                            const uint32_t x3 = sh_x_row[(k32 >> 2) + 1];

                            float xf0[8];
                            xf0[0] = static_cast<float>(static_cast<int8_t>(x0 & 0xFFu));
                            xf0[1] = static_cast<float>(static_cast<int8_t>((x0 >> 8) & 0xFFu));
                            xf0[2] = static_cast<float>(static_cast<int8_t>((x0 >> 16) & 0xFFu));
                            xf0[3] = static_cast<float>(static_cast<int8_t>((x0 >> 24) & 0xFFu));
                            xf0[4] = static_cast<float>(static_cast<int8_t>(x1 & 0xFFu));
                            xf0[5] = static_cast<float>(static_cast<int8_t>((x1 >> 8) & 0xFFu));
                            xf0[6] = static_cast<float>(static_cast<int8_t>((x1 >> 16) & 0xFFu));
                            xf0[7] = static_cast<float>(static_cast<int8_t>((x1 >> 24) & 0xFFu));

                            float xf1[8];
                            xf1[0] = static_cast<float>(static_cast<int8_t>(x2 & 0xFFu));
                            xf1[1] = static_cast<float>(static_cast<int8_t>((x2 >> 8) & 0xFFu));
                            xf1[2] = static_cast<float>(static_cast<int8_t>((x2 >> 16) & 0xFFu));
                            xf1[3] = static_cast<float>(static_cast<int8_t>((x2 >> 24) & 0xFFu));
                            xf1[4] = static_cast<float>(static_cast<int8_t>(x3 & 0xFFu));
                            xf1[5] = static_cast<float>(static_cast<int8_t>((x3 >> 8) & 0xFFu));
                            xf1[6] = static_cast<float>(static_cast<int8_t>((x3 >> 16) & 0xFFu));
                            xf1[7] = static_cast<float>(static_cast<int8_t>((x3 >> 24) & 0xFFu));

                            float amax0 = 0.0f;
                            float amax1 = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                amax0 = fmaxf(amax0, fabsf(xf0[j]));
                                amax1 = fmaxf(amax1, fabsf(xf1[j]));
                            }
                            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));

                            const uint8_t sb_lo = v3_f32_to_ue4m3(fmaxf(amax0 * (1.0f / 6.0f), 1.0f / 512.0f));
                            const uint8_t sb_hi = v3_f32_to_ue4m3(fmaxf(amax1 * (1.0f / 6.0f), 1.0f / 512.0f));
                            const float sb_lo_f = v3_ue4m3_to_f32(sb_lo);
                            const float sb_hi_f = v3_ue4m3_to_f32(sb_hi);
                            const float inv_sb_lo = 1.0f / fmaxf(sb_lo_f, 1e-6f);
                            const float inv_sb_hi = 1.0f / fmaxf(sb_hi_f, 1e-6f);

                            const uint32_t b0_r = v3_pack_u8x4_imad(
                                v3_f32x2_to_e2m1x2(xf0[0] * inv_sb_lo, xf0[1] * inv_sb_lo),
                                v3_f32x2_to_e2m1x2(xf0[2] * inv_sb_lo, xf0[3] * inv_sb_lo),
                                v3_f32x2_to_e2m1x2(xf0[4] * inv_sb_lo, xf0[5] * inv_sb_lo),
                                v3_f32x2_to_e2m1x2(xf0[6] * inv_sb_lo, xf0[7] * inv_sb_lo));
                            const uint32_t b1_r = v3_pack_u8x4_imad(
                                v3_f32x2_to_e2m1x2(xf1[0] * inv_sb_hi, xf1[1] * inv_sb_hi),
                                v3_f32x2_to_e2m1x2(xf1[2] * inv_sb_hi, xf1[3] * inv_sb_hi),
                                v3_f32x2_to_e2m1x2(xf1[4] * inv_sb_hi, xf1[5] * inv_sb_hi),
                                v3_f32x2_to_e2m1x2(xf1[6] * inv_sb_hi, xf1[7] * inv_sb_hi));

                            const uint32_t kb0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 0);
                            const uint32_t kb1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 2);
                            const uint32_t kb2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 0);
                            const uint32_t kb3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 2);
                            const uint32_t sfb = v3_pack_u8x4_imad(kb0, kb1, kb2, kb3);

                            v3_mma_m16n8k64_nvf4_sm120a(
                                tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                                a0_r, a1_r, a2_r, a3_r,
                                b0_r, b1_r,
                                tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                                sfa_cur, sfb);
                        }
                    }
                } else {
                    const uint32_t a0_r = v3_t2tc_extract_oct_e2m1_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_lo, rr_lo, k0, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, I8_TO_E2M1, lut_smem, t2tc_nvf4_dyn_lut_u8);
                    const uint32_t a1_r = v3_t2tc_extract_oct_e2m1_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_hi, rr_hi, k0, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, I8_TO_E2M1, lut_smem, t2tc_nvf4_dyn_lut_u8);
                    const uint32_t a2_r = v3_t2tc_extract_oct_e2m1_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_lo, rr_lo, k32, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, I8_TO_E2M1, lut_smem, t2tc_nvf4_dyn_lut_u8);
                    const uint32_t a3_r = v3_t2tc_extract_oct_e2m1_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_hi, rr_hi, k32, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, I8_TO_E2M1, lut_smem, t2tc_nvf4_dyn_lut_u8);

                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint32_t* sh_x_row =
                            sh_x + (nt * 8 + group_id) * SH_X_STRIDE_U32;
                        const uint32_t x0 = sh_x_row[(k0 >> 2) + 0];
                        const uint32_t x1 = sh_x_row[(k0 >> 2) + 1];
                        const uint32_t x2 = sh_x_row[(k32 >> 2) + 0];
                        const uint32_t x3 = sh_x_row[(k32 >> 2) + 1];

                        float xf0[8];
                        xf0[0] = static_cast<float>(static_cast<int8_t>(x0 & 0xFFu));
                        xf0[1] = static_cast<float>(static_cast<int8_t>((x0 >> 8) & 0xFFu));
                        xf0[2] = static_cast<float>(static_cast<int8_t>((x0 >> 16) & 0xFFu));
                        xf0[3] = static_cast<float>(static_cast<int8_t>((x0 >> 24) & 0xFFu));
                        xf0[4] = static_cast<float>(static_cast<int8_t>(x1 & 0xFFu));
                        xf0[5] = static_cast<float>(static_cast<int8_t>((x1 >> 8) & 0xFFu));
                        xf0[6] = static_cast<float>(static_cast<int8_t>((x1 >> 16) & 0xFFu));
                        xf0[7] = static_cast<float>(static_cast<int8_t>((x1 >> 24) & 0xFFu));

                        float xf1[8];
                        xf1[0] = static_cast<float>(static_cast<int8_t>(x2 & 0xFFu));
                        xf1[1] = static_cast<float>(static_cast<int8_t>((x2 >> 8) & 0xFFu));
                        xf1[2] = static_cast<float>(static_cast<int8_t>((x2 >> 16) & 0xFFu));
                        xf1[3] = static_cast<float>(static_cast<int8_t>((x2 >> 24) & 0xFFu));
                        xf1[4] = static_cast<float>(static_cast<int8_t>(x3 & 0xFFu));
                        xf1[5] = static_cast<float>(static_cast<int8_t>((x3 >> 8) & 0xFFu));
                        xf1[6] = static_cast<float>(static_cast<int8_t>((x3 >> 16) & 0xFFu));
                        xf1[7] = static_cast<float>(static_cast<int8_t>((x3 >> 24) & 0xFFu));

                        // Per-16-element UE4M3 micro-block scale across paired tid_in_grp lanes.
                        float amax0 = 0.0f;
                        float amax1 = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            amax0 = fmaxf(amax0, fabsf(xf0[j]));
                            amax1 = fmaxf(amax1, fabsf(xf1[j]));
                        }
                        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));

                        const uint8_t sb_lo = v3_f32_to_ue4m3(fmaxf(amax0 * (1.0f / 6.0f), 1.0f / 512.0f));
                        const uint8_t sb_hi = v3_f32_to_ue4m3(fmaxf(amax1 * (1.0f / 6.0f), 1.0f / 512.0f));
                        const float sb_lo_f = v3_ue4m3_to_f32(sb_lo);
                        const float sb_hi_f = v3_ue4m3_to_f32(sb_hi);
                        const float inv_sb_lo = 1.0f / fmaxf(sb_lo_f, 1e-6f);
                        const float inv_sb_hi = 1.0f / fmaxf(sb_hi_f, 1e-6f);

                        const uint32_t b0_r = v3_pack_u8x4_imad(
                            v3_f32x2_to_e2m1x2(xf0[0] * inv_sb_lo, xf0[1] * inv_sb_lo),
                            v3_f32x2_to_e2m1x2(xf0[2] * inv_sb_lo, xf0[3] * inv_sb_lo),
                            v3_f32x2_to_e2m1x2(xf0[4] * inv_sb_lo, xf0[5] * inv_sb_lo),
                            v3_f32x2_to_e2m1x2(xf0[6] * inv_sb_lo, xf0[7] * inv_sb_lo));
                        const uint32_t b1_r = v3_pack_u8x4_imad(
                            v3_f32x2_to_e2m1x2(xf1[0] * inv_sb_hi, xf1[1] * inv_sb_hi),
                            v3_f32x2_to_e2m1x2(xf1[2] * inv_sb_hi, xf1[3] * inv_sb_hi),
                            v3_f32x2_to_e2m1x2(xf1[4] * inv_sb_hi, xf1[5] * inv_sb_hi),
                            v3_f32x2_to_e2m1x2(xf1[6] * inv_sb_hi, xf1[7] * inv_sb_hi));

                        const uint32_t kb0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 0);
                        const uint32_t kb1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 2);
                        const uint32_t kb2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 0);
                        const uint32_t kb3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 2);
                        const uint32_t sfb = v3_pack_u8x4_imad(kb0, kb1, kb2, kb3);

                        v3_mma_m16n8k64_nvf4_sm120a(
                            tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                            a0_r, a1_r, a2_r, a3_r,
                            b0_r, b1_r,
                            tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                            SFA_UNIT, sfb);

                        if constexpr (TWO_TERM_FP4) {
                            // Second residual term: x_lo_fp4 ~= x - x_hi_fp4, reusing decoded a0..a3.
                            xf0[0] = fmaf(-v3_e2m1_nibble_to_f32(b0_r & 0xFu), sb_lo_f, xf0[0]);
                            xf0[1] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 4) & 0xFu), sb_lo_f, xf0[1]);
                            xf0[2] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 8) & 0xFu), sb_lo_f, xf0[2]);
                            xf0[3] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 12) & 0xFu), sb_lo_f, xf0[3]);
                            xf0[4] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 16) & 0xFu), sb_lo_f, xf0[4]);
                            xf0[5] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 20) & 0xFu), sb_lo_f, xf0[5]);
                            xf0[6] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 24) & 0xFu), sb_lo_f, xf0[6]);
                            xf0[7] = fmaf(-v3_e2m1_nibble_to_f32((b0_r >> 28) & 0xFu), sb_lo_f, xf0[7]);

                            xf1[0] = fmaf(-v3_e2m1_nibble_to_f32(b1_r & 0xFu), sb_hi_f, xf1[0]);
                            xf1[1] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 4) & 0xFu), sb_hi_f, xf1[1]);
                            xf1[2] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 8) & 0xFu), sb_hi_f, xf1[2]);
                            xf1[3] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 12) & 0xFu), sb_hi_f, xf1[3]);
                            xf1[4] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 16) & 0xFu), sb_hi_f, xf1[4]);
                            xf1[5] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 20) & 0xFu), sb_hi_f, xf1[5]);
                            xf1[6] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 24) & 0xFu), sb_hi_f, xf1[6]);
                            xf1[7] = fmaf(-v3_e2m1_nibble_to_f32((b1_r >> 28) & 0xFu), sb_hi_f, xf1[7]);

                            float rmax0 = 0.0f;
                            float rmax1 = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                rmax0 = fmaxf(rmax0, fabsf(xf0[j]));
                                rmax1 = fmaxf(rmax1, fabsf(xf1[j]));
                            }
                            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
                            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));

                            const uint8_t srb_lo =
                                v3_f32_to_ue4m3(fmaxf(rmax0 * (1.0f / 6.0f), 1.0f / 512.0f));
                            const uint8_t srb_hi =
                                v3_f32_to_ue4m3(fmaxf(rmax1 * (1.0f / 6.0f), 1.0f / 512.0f));
                            const float inv_srb_lo = 1.0f / fmaxf(v3_ue4m3_to_f32(srb_lo), 1e-6f);
                            const float inv_srb_hi = 1.0f / fmaxf(v3_ue4m3_to_f32(srb_hi), 1e-6f);

                            const uint32_t b0_lo = v3_pack_u8x4_imad(
                                v3_f32x2_to_e2m1x2(xf0[0] * inv_srb_lo, xf0[1] * inv_srb_lo),
                                v3_f32x2_to_e2m1x2(xf0[2] * inv_srb_lo, xf0[3] * inv_srb_lo),
                                v3_f32x2_to_e2m1x2(xf0[4] * inv_srb_lo, xf0[5] * inv_srb_lo),
                                v3_f32x2_to_e2m1x2(xf0[6] * inv_srb_lo, xf0[7] * inv_srb_lo));
                            const uint32_t b1_lo = v3_pack_u8x4_imad(
                                v3_f32x2_to_e2m1x2(xf1[0] * inv_srb_hi, xf1[1] * inv_srb_hi),
                                v3_f32x2_to_e2m1x2(xf1[2] * inv_srb_hi, xf1[3] * inv_srb_hi),
                                v3_f32x2_to_e2m1x2(xf1[4] * inv_srb_hi, xf1[5] * inv_srb_hi),
                                v3_f32x2_to_e2m1x2(xf1[6] * inv_srb_hi, xf1[7] * inv_srb_hi));

                            const uint32_t rkb0 = __shfl_sync(
                                0xFFFFFFFFu, static_cast<uint32_t>(srb_lo), grp_base_lane + 0);
                            const uint32_t rkb1 = __shfl_sync(
                                0xFFFFFFFFu, static_cast<uint32_t>(srb_lo), grp_base_lane + 2);
                            const uint32_t rkb2 = __shfl_sync(
                                0xFFFFFFFFu, static_cast<uint32_t>(srb_hi), grp_base_lane + 0);
                            const uint32_t rkb3 = __shfl_sync(
                                0xFFFFFFFFu, static_cast<uint32_t>(srb_hi), grp_base_lane + 2);
                            const uint32_t sfb_lo = v3_pack_u8x4_imad(rkb0, rkb1, rkb2, rkb3);

                            v3_mma_m16n8k64_nvf4_sm120a(
                                tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                                a0_r, a1_r, a2_r, a3_r,
                                b0_lo, b1_lo,
                                tmp_f[nt][0], tmp_f[nt][1], tmp_f[nt][2], tmp_f[nt][3],
                                SFA_UNIT, sfb_lo);
                        }
                    }
                }
            }

            const float s_lo = (r_lo < out_features)
                ? (v3_ldg_scale_opt(tile_scales, tile_idx_lo, w_scales_fp16) * w_fp4_scale)
                : 0.0f;
            const float s_hi = (r_hi < out_features)
                ? (v3_ldg_scale_opt(tile_scales, tile_idx_hi, w_scales_fp16) * w_fp4_scale)
                : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const float xs0 = sh_xsc[n0];
                const float xs1 = sh_xsc[n0 + 1];
                acc[nt][0] = fmaf(tmp_f[nt][0], s_lo * xs0, acc[nt][0]);
                acc[nt][1] = fmaf(tmp_f[nt][1], s_lo * xs1, acc[nt][1]);
                acc[nt][2] = fmaf(tmp_f[nt][2], s_hi * xs0, acc[nt][2]);
                acc[nt][3] = fmaf(tmp_f[nt][3], s_hi * xs1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int64_t out_stride_m = static_cast<int64_t>(out_features);
    const int64_t part_sk_off =
        (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

    if (warp_active) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n0 = nt * 8 + 2 * tid_in_grp;
            const int n1 = n0 + 1;
            if (r_lo < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][0];
                    } else {
                        float v = acc[nt][0];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][1];
                    } else {
                        float v = acc[nt][1];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
            if (r_hi < out_features) {
                if (n0 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n0) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][2];
                    } else {
                        float v = acc[nt][2];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (n1 < m_cnt) {
                    const int64_t idx =
                        static_cast<int64_t>(m_base + n1) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][3];
                    } else {
                        float v = acc[nt][3];
                        if (residual_ptr != nullptr) {
                            v += v3_load_typed(residual_ptr, idx, res_dtype_code);
                        }
                        v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }
    }
    v3_pdl_trigger_launch_completion();
#else
    (void)x_rot_i8; (void)x_scales; (void)packed_u32; (void)tile_scales;
    (void)lut_f32; (void)residual_ptr; (void)y_out; (void)partials;
    (void)batch_m; (void)out_features; (void)padded_in; (void)trellis_depth;
    (void)a0; (void)a1; (void)x_scales_fp16; (void)w_scales_fp16;
    (void)res_dtype_code; (void)out_dtype_code; (void)split_k;
#endif
}
#endif

static inline bool v3_t2tc_two_term_fp4_env() {
    static const bool enabled = []() {
        const char* val = std::getenv("MATE_T2TC_TWO_TERM_FP4");
        return (val != nullptr && val[0] == '1');
    }();
    return enabled;
}

static inline bool v3_t2tc_split_e2m1_env() {
    static const bool enabled = []() {
        const char* val = std::getenv("MATE_T2TC_SPLIT_E2M1");
        return (val != nullptr && val[0] == '1');
    }();
    return enabled;
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
static void dispatch_t2tc_mtile(
    dim3 grid,
    size_t smem_bytes,
    bool use_pdl,
    bool launch_nvfp4,
    bool use_two_term_fp4,
    int m_tile,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream,
    bool use_split_e2m1 = false) {
#if MATE_V3_ENABLE_SM120A_KERNELS
    if constexpr (LUT_MODE == 0 && (BITS == 2 || BITS == 3 || BITS == 4)) {
        if (launch_nvfp4) {
            if (use_split_e2m1) {
                if (m_tile == 16) {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 16, false, true>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                } else {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 32, false, true>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                }
            } else if (use_two_term_fp4) {
                if (m_tile == 16) {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 16, true, false>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                } else {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 32, true, false>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                }
            } else {
                if (m_tile == 16) {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 16, false, false>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                } else {
                    v3_launch_pdl(
                        trellis_gemm_t2tc_nvfp4_sm120a_kernel<SUBSPACE_DIM, BITS, 0, 32, false, false>,
                        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                        res_dtype_code, out_dtype_code, split_k);
                }
            }
            return;
        }
    } else {
        (void)launch_nvfp4;
        (void)use_two_term_fp4;
        (void)use_split_e2m1;
    }
#else
    (void)launch_nvfp4;
    (void)use_two_term_fp4;
    (void)use_split_e2m1;
#endif
    if constexpr (LUT_MODE == 0 && (BITS == 2 || BITS == 3 || BITS == 4)) {
        if (m_tile == 8) {
            v3_launch_pdl(
                trellis_gemm_t2tc_imma_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 8>,
                grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k);
            return;
        }
        if (m_tile == 32) {
            v3_launch_pdl(
                trellis_gemm_t2tc_imma_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 32>,
                grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k);
            return;
        }
    }
    v3_launch_pdl(
        trellis_gemm_t2tc_imma_kernel<SUBSPACE_DIM, BITS, LUT_MODE, 16>,
        grid, dim3(T2TC_BLOCK_THREADS), smem_bytes, stream, use_pdl,
        x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
        residual_ptr, y_out, partials, batch_m, out_features, padded_in,
        trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
        res_dtype_code, out_dtype_code, split_k);
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_t2tc_lut(
    dim3 grid,
    bool use_pdl,
    bool launch_nvfp4,
    bool use_two_term_fp4,
    int m_tile,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream,
    bool use_split_e2m1 = false) {
    if (trellis_depth <= 10) {
        dispatch_t2tc_mtile<SUBSPACE_DIM, BITS, 0>(
            grid, 0, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
            x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
            residual_ptr, y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
            res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
    } else {
        dispatch_t2tc_mtile<SUBSPACE_DIM, BITS, 2>(
            grid, 0, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
            x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
            residual_ptr, y_out, partials, batch_m, out_features, padded_in,
            trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
            res_dtype_code, out_dtype_code, split_k, stream, false);
    }
}

template <int SUBSPACE_DIM>
static void dispatch_t2tc_bits(
    dim3 grid,
    bool use_pdl,
    bool launch_nvfp4,
    bool use_two_term_fp4,
    int m_tile,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* residual_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int res_dtype_code,
    int out_dtype_code,
    int split_k,
    cudaStream_t stream,
    bool use_split_e2m1 = false) {
    switch (bits) {
        case 1:
            dispatch_t2tc_lut<SUBSPACE_DIM, 1>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        case 2:
            dispatch_t2tc_lut<SUBSPACE_DIM, 2>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        case 3:
            dispatch_t2tc_lut<SUBSPACE_DIM, 3>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        case 4:
            dispatch_t2tc_lut<SUBSPACE_DIM, 4>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        case 5:
            dispatch_t2tc_lut<SUBSPACE_DIM, 5>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        case 6:
            dispatch_t2tc_lut<SUBSPACE_DIM, 6>(
                grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                residual_ptr, y_out, partials, batch_m, out_features, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16,
                res_dtype_code, out_dtype_code, split_k, stream, use_split_e2m1);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

torch::Tensor mate_cuda_trellis_gemm_t2tc(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    c10::optional<torch::Tensor> residual_opt,
    int64_t out_features,
    int64_t padded_in,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t out_dtype_code,
    bool use_nvfp4_sm120a = false,
    bool deterministic = false,
    int64_t fp4_act_mode = 0) {
    TORCH_CHECK(x_rot_i8.is_cuda() && x_scales.is_cuda() && packed_u32.is_cuda() &&
                tile_scales.is_cuda() && lut_f32.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x_rot_i8.scalar_type() == torch::kChar, "x_rot_i8 must be int8");
    const bool x_scales_fp16 = (x_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(x_scales_fp16 || x_scales.scalar_type() == torch::kFloat32,
                "x_scales must be float32 or float16");
    const bool w_scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(w_scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0),
                "padded_in must be positive and divisible by subspace_dim");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(x_rot_i8.dim() >= 2 && x_rot_i8.size(-1) == padded_in,
                "x_rot_i8 must have last dim equal to padded_in");

    c10::cuda::CUDAGuard device_guard(x_rot_i8.device());
    auto xi_c = x_rot_i8.contiguous();
    if ((reinterpret_cast<uintptr_t>(xi_c.data_ptr()) & 15u) != 0u) {
        xi_c = xi_c.clone();
    }
    auto xs_c = x_scales.contiguous();
    auto pk_c = packed_u32.contiguous();
    if ((reinterpret_cast<uintptr_t>(pk_c.data_ptr()) & 15u) != 0u) {
        pk_c = pk_c.clone();
    }
    auto ts_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    std::vector<int64_t> out_sizes(xi_c.sizes().begin(), xi_c.sizes().end());
    out_sizes.back() = out_features;
    const c10::ScalarType out_st = v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty(out_sizes, xi_c.options().dtype(out_st));

    const int64_t batch_m = xi_c.numel() / padded_in;
    if (batch_m == 0 || out_features == 0) {
        return y_out;
    }

    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    const int64_t expected_bytes = total_blocks * n_groups * ((256 * bits) / 8);
    TORCH_CHECK(static_cast<int64_t>(pk_c.nbytes()) >= expected_bytes,
                "packed_u32 buffer too small for matrix dimensions");
    TORCH_CHECK(xs_c.numel() >= batch_m * n_groups,
                "x_scales buffer too small");
    TORCH_CHECK(ts_c.numel() >= total_blocks * n_groups,
                "tile_scales buffer too small");

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual_opt.has_value() && residual_opt.value().defined() &&
        residual_opt.value().numel() > 0) {
        res_c = residual_opt.value().contiguous();
        TORCH_CHECK(res_c.is_cuda(), "residual must be a CUDA tensor");
        TORCH_CHECK(res_c.numel() == batch_m * out_features,
                    "residual numel must equal batch_m * out_features");
        res_ptr = res_c.data_ptr();
        res_dtype_code = v3_scalar_type_to_code(res_c.scalar_type());
    }

    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = (dev_prop->multiProcessorCount > 0) ? dev_prop->multiProcessorCount : 58;
    const bool use_pdl = v3_device_supports_pdl(dev_prop->major);

    // Deterministic mode pins M_TILE=16 and split_k=1 independent of M so row m
    // produces bit-identical output across M=1, 2, 8, 64, 512.
    const bool allow_m_opt = (!deterministic && trellis_depth <= 10 &&
                              (bits == 2 || bits == 3 || bits == 4));
    const int m_tile = (allow_m_opt && batch_m > 16) ? 32 : ((allow_m_opt && batch_m <= 8) ? 8 : 16);

    const int64_t grid_n = (out_features + 63) / 64;
    const int64_t grid_m = (batch_m + m_tile - 1) / m_tile;
    int split_k = 1;
    if (!deterministic && n_groups >= 16 && (grid_n * grid_m) < static_cast<int64_t>(sm_count * 2)) {
        int cand = static_cast<int>((static_cast<int64_t>(sm_count * 2) + (grid_n * grid_m) - 1) /
                                    (grid_n * grid_m));
        if (cand > 8) cand = 8;
        if (cand > static_cast<int>(n_groups / 4)) cand = static_cast<int>(n_groups / 4);
        if (cand < 1) cand = 1;
        split_k = cand;
    }

    torch::Tensor partials_buf;
    float* partials_ptr = nullptr;
    if (split_k > 1) {
        partials_buf = torch::empty(
            {split_k, batch_m, out_features},
            xi_c.options().dtype(torch::kFloat32));
        partials_ptr = partials_buf.data_ptr<float>();
    }

    bool launch_nvfp4 = false;
    bool use_two_term_fp4 = false;
    bool use_split_e2m1 = false;
#if MATE_V3_ENABLE_SM120A_KERNELS
    if (dev_prop->major == 12 && dev_prop->minor == 0 && trellis_depth <= 10 &&
        (bits == 2 || bits == 3 || bits == 4) && fp4_act_mode >= 0) {
        if (fp4_act_mode == 3) {
            launch_nvfp4 = true;
            use_two_term_fp4 = false;
            use_split_e2m1 = true;
        } else if (fp4_act_mode == 2) {
            launch_nvfp4 = true;
            use_two_term_fp4 = true;
        } else if (fp4_act_mode == 1) {
            launch_nvfp4 = use_nvfp4_sm120a;
            use_two_term_fp4 = false;
        } else {
            const bool env_split = v3_t2tc_split_e2m1_env();
            const bool env_two_term = v3_t2tc_two_term_fp4_env();
            if (env_split && (use_nvfp4_sm120a || batch_m >= 8)) {
                launch_nvfp4 = true;
                use_split_e2m1 = true;
            } else if (use_nvfp4_sm120a || (env_two_term && batch_m >= 8)) {
                launch_nvfp4 = true;
                use_two_term_fp4 = (!deterministic && batch_m >= 8);
            }
        }
    }
#else
    (void)use_nvfp4_sm120a;
    (void)fp4_act_mode;
#endif

    const dim3 grid(
        static_cast<unsigned int>(grid_n),
        static_cast<unsigned int>(grid_m),
        static_cast<unsigned int>(split_k));
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* pk_ptr = reinterpret_cast<const uint32_t*>(pk_c.data_ptr());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (subspace_dim == 128) {
        dispatch_t2tc_bits<128>(
            grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), partials_ptr,
            static_cast<int>(batch_m), static_cast<int>(out_features),
            static_cast<int>(padded_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), a0_u32, a1_u32,
            x_scales_fp16, w_scales_fp16, res_dtype_code,
            static_cast<int>(out_dtype_code), split_k, stream, use_split_e2m1);
    } else {
        dispatch_t2tc_bits<64>(
            grid, use_pdl, launch_nvfp4, use_two_term_fp4, m_tile,
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), res_ptr, y_out.data_ptr(), partials_ptr,
            static_cast<int>(batch_m), static_cast<int>(out_features),
            static_cast<int>(padded_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), a0_u32, a1_u32,
            x_scales_fp16, w_scales_fp16, res_dtype_code,
            static_cast<int>(out_dtype_code), split_k, stream, use_split_e2m1);
    }

    if (split_k > 1) {
        const int64_t total_elems = batch_m * out_features;
        const int red_threads = 256;
        const int red_blocks = static_cast<int>((total_elems + red_threads - 1) / red_threads);
        v3_splitk_reduce_cast_kernel<<<red_blocks, red_threads, 0, stream>>>(
            partials_ptr, res_ptr, y_out.data_ptr(), split_k, total_elems,
            res_dtype_code, static_cast<int>(out_dtype_code));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y_out;
}

// ===========================================================================
// Kernel 6: mate_cuda_head_sample_trellis
//   - Row-split fused CPTC-TQIR lm_head projection + per-CTA local top-k
//     (k <= 64) + single-CTA final merge & DICE/greedy/top-p sampling using
//     deterministic per-pos SplitMix64 PRNG from rng_seeds_i64.
//   - Never materializes the [M, V] FP32 logit tensor in HBM.
// ===========================================================================

static constexpr int HEAD_SAMPLE_WARPS = 4;
static constexpr int HEAD_SAMPLE_THREADS = 128;
static constexpr int HEAD_SAMPLE_MAX_K = 64;
static constexpr int HEAD_SAMPLE_MAX_SPLITS = 128;

__device__ __forceinline__ float v3_splitmix64_uniform(int64_t seed) {
    uint64_t z = static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool v3_cand_better(
    float val_a, int32_t idx_a, float val_b, int32_t idx_b) {
    if (idx_a < 0) return false;
    if (idx_b < 0) return true;
    if (val_a > val_b) return true;
    if (val_a < val_b) return false;
    return idx_a < idx_b;
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__global__ void __launch_bounds__(HEAD_SAMPLE_THREADS, 4)
head_sample_rowsplit_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    float* __restrict__ split_top_vals,
    int32_t* __restrict__ split_top_idxs,
    float* __restrict__ split_max_out,
    float* __restrict__ split_sum_out,
    int batch_m,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_v_splits,
    int k_local,
    float inv_temp,
    bool greedy_only) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;          // 2 for B=128, 4 for B=64
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;        // 16 for B=128, 8 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int U4_PER_TILE = 2 * BITS;

    __shared__ V3T2tcLutStorage<LUT_MODE> lut_smem;
    __shared__ uint4 sh_tile_u4[HEAD_SAMPLE_WARPS][U4_PER_TILE];
    __shared__ float sh_top_val[HEAD_SAMPLE_MAX_K];
    __shared__ int32_t sh_top_idx[HEAD_SAMPLE_MAX_K];
    __shared__ float sh_cand_val[HEAD_SAMPLE_WARPS * 4];
    __shared__ int32_t sh_cand_idx[HEAD_SAMPLE_WARPS * 4];
    __shared__ float sh_wmax[HEAD_SAMPLE_WARPS];
    __shared__ int32_t sh_widx[HEAD_SAMPLE_WARPS];
    __shared__ float sh_wsum[HEAD_SAMPLE_WARPS];
    __shared__ float sh_min_val;
    __shared__ int32_t sh_min_idx;
    __shared__ int sh_min_pos;
    extern __shared__ uint8_t head_dyn_lut_u8[];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int split_id = static_cast<int>(blockIdx.x);
    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m || split_id >= num_v_splits) {
        return;
    }

    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);

    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += HEAD_SAMPLE_THREADS) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            lut_smem.state_i8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += HEAD_SAMPLE_THREADS) {
            const float val = is_ih4
                ? v3_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : v3_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            head_dyn_lut_u8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }

    if (!greedy_only) {
        if (tid < HEAD_SAMPLE_MAX_K) {
            sh_top_val[tid] = -1e30f;
            sh_top_idx[tid] = -1;
        }
        if (tid == 0) {
            sh_min_val = -1e30f;
            sh_min_idx = -1;
            sh_min_pos = 0;
        }
    }
    __syncthreads();

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int total_blocks = (vocab_size + TILE_ROWS - 1) / TILE_ROWS;
    const int p_per_split = (total_blocks + num_v_splits - 1) / num_v_splits;
    const int p_start = split_id * p_per_split;
    int p_end = p_start + p_per_split;
    if (p_end > total_blocks) p_end = total_blocks;

    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    const int rr_lane = lane / LANES_PER_ROW;
    const int k_lane = (lane & (LANES_PER_ROW - 1)) * 8;
    const bool is_row_leader = ((lane & (LANES_PER_ROW - 1)) == 0);

    const int8_t* x_row_i8 = x_rot_i8 + static_cast<int64_t>(m_idx) * padded_in;
    const int64_t xsc_row_off = static_cast<int64_t>(m_idx) * n_groups;
    const uint32_t* sh_tile_u32 = reinterpret_cast<const uint32_t*>(sh_tile_u4[w]);

    float best_val = -1e30f;
    int32_t best_idx = -1;
    float online_m = -1e30f;
    float online_l = 0.0f;

    v3_pdl_wait_dependents();

    for (int p_base = p_start; p_base < p_end; p_base += HEAD_SAMPLE_WARPS) {
        const int p = p_base + w;
        const bool p_valid = (p < p_end);
        float acc = 0.0f;

        if (p_valid) {
            const int64_t tile_base = static_cast<int64_t>(p) * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const uint32_t* tile_ptr =
                    packed_u32 + (tile_base + g) * WORDS_PER_TILE;
                v3_t2tc_stage_single_tile_u4<BITS>(tile_ptr, sh_tile_u4[w], lane);
                __syncwarp();
                const uint32_t wq0 = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_u32, rr_lane, k_lane, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, head_dyn_lut_u8);
                const uint32_t wq1 = v3_t2tc_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                    sh_tile_u32, rr_lane, k_lane + 4, m_bits, u_mask, a0, a1, ih4_mult,
                    is_ih4, inv_w, lut_smem, head_dyn_lut_u8);

                const int col_off = g * SUBSPACE_DIM + k_lane;
                const uint2 xq = v3_ldg_act_u2(
                    reinterpret_cast<const uint2*>(x_row_i8 + col_off));
                int32_t idot = v3_dp4a_s8(wq0, xq.x, 0);
                idot = v3_dp4a_s8(wq1, xq.y, idot);

                const float xs = v3_ldg_scale_opt(x_scales, xsc_row_off + g, x_scales_fp16);
                const float ws = v3_ldg_scale_opt(tile_scales, tile_base + g, w_scales_fp16);
                acc = fmaf(static_cast<float>(idot), ws * xs * w_code_scale, acc);
            }
        }

        // Reduce within each row's LANES_PER_ROW lanes (16 for B=128, 8 for B=64).
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off >= 1; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }

        const int row_id = p * TILE_ROWS + rr_lane;
        const bool row_valid = p_valid && is_row_leader && (row_id < vocab_size);

        if (row_valid) {
            if (v3_cand_better(acc, row_id, best_val, best_idx)) {
                best_val = acc;
                best_idx = row_id;
            }
            if (inv_temp > 0.0f) {
                const float sv = acc * inv_temp;
                if (sv > online_m) {
                    online_l = online_l * expf(online_m - sv) + 1.0f;
                    online_m = sv;
                } else {
                    online_l += expf(sv - online_m);
                }
            }
        }

        if (!greedy_only) {
            int beat = 0;
            if (is_row_leader) {
                const int slot = w * TILE_ROWS + rr_lane;
                sh_cand_val[slot] = row_valid ? acc : -1e30f;
                sh_cand_idx[slot] = row_valid ? row_id : -1;
                if (row_valid && v3_cand_better(acc, row_id, sh_min_val, sh_min_idx)) {
                    beat = 1;
                }
            }
            if (__syncthreads_or(beat)) {
                if (tid == 0) {
                    const int n_cands = HEAD_SAMPLE_WARPS * TILE_ROWS;
                    for (int c = 0; c < n_cands; ++c) {
                        const float cv = sh_cand_val[c];
                        const int32_t ci = sh_cand_idx[c];
                        if (ci >= 0 && v3_cand_better(cv, ci, sh_min_val, sh_min_idx)) {
                            sh_top_val[sh_min_pos] = cv;
                            sh_top_idx[sh_min_pos] = ci;
                            int worst = 0;
                            float wv = sh_top_val[0];
                            int32_t wi = sh_top_idx[0];
                            for (int j = 1; j < k_local; ++j) {
                                if (v3_cand_better(wv, wi, sh_top_val[j], sh_top_idx[j])) {
                                    worst = j;
                                    wv = sh_top_val[j];
                                    wi = sh_top_idx[j];
                                }
                            }
                            sh_min_pos = worst;
                            sh_min_val = wv;
                            sh_min_idx = wi;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Reduce online softmax (m, l) across warp then CTA.
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, online_m, off);
        const float ol = __shfl_down_sync(0xFFFFFFFFu, online_l, off);
        if (ol > 0.0f) {
            if (online_l == 0.0f) {
                online_m = om;
                online_l = ol;
            } else if (om > online_m) {
                online_l = online_l * expf(online_m - om) + ol;
                online_m = om;
            } else {
                online_l += ol * expf(om - online_m);
            }
        }
    }

    if (greedy_only) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
            if (v3_cand_better(ov, oi, best_val, best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            sh_wmax[w] = best_val;
            sh_widx[w] = best_idx;
            sh_cand_val[w] = online_m;
            sh_wsum[w] = online_l;
        }
        __syncthreads();

        if (tid == 0) {
            float bv = sh_wmax[0];
            int32_t bi = sh_widx[0];
            float sm = sh_cand_val[0];
            float sl = sh_wsum[0];
            for (int i = 1; i < HEAD_SAMPLE_WARPS; ++i) {
                if (v3_cand_better(sh_wmax[i], sh_widx[i], bv, bi)) {
                    bv = sh_wmax[i];
                    bi = sh_widx[i];
                }
                const float om = sh_cand_val[i];
                const float ol = sh_wsum[i];
                if (ol > 0.0f) {
                    if (sl == 0.0f) {
                        sm = om;
                        sl = ol;
                    } else if (om > sm) {
                        sl = sl * expf(sm - om) + ol;
                        sm = om;
                    } else {
                        sl += ol * expf(om - sm);
                    }
                }
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * num_v_splits + split_id;
            split_top_vals[out_off] = bv;
            split_top_idxs[out_off] = bi;
            split_max_out[out_off] = sm;
            split_sum_out[out_off] = sl;
        }
    } else {
        if (lane == 0) {
            sh_wmax[w] = online_m;
            sh_wsum[w] = online_l;
        }
        __syncthreads();

        if (tid == 0) {
            // Sort local top-k descending (k_local <= 64).
            for (int i = 1; i < k_local; ++i) {
                const float kv = sh_top_val[i];
                const int32_t ki = sh_top_idx[i];
                int j = i - 1;
                while (j >= 0 && v3_cand_better(kv, ki, sh_top_val[j], sh_top_idx[j])) {
                    sh_top_val[j + 1] = sh_top_val[j];
                    sh_top_idx[j + 1] = sh_top_idx[j];
                    --j;
                }
                sh_top_val[j + 1] = kv;
                sh_top_idx[j + 1] = ki;
            }
            const int64_t base_off =
                (static_cast<int64_t>(m_idx) * num_v_splits + split_id) * k_local;
            for (int i = 0; i < k_local; ++i) {
                split_top_vals[base_off + i] = sh_top_val[i];
                split_top_idxs[base_off + i] = sh_top_idx[i];
            }
            float sm = sh_wmax[0];
            float sl = sh_wsum[0];
            for (int i = 1; i < HEAD_SAMPLE_WARPS; ++i) {
                const float om = sh_wmax[i];
                const float ol = sh_wsum[i];
                if (ol > 0.0f) {
                    if (sl == 0.0f) {
                        sm = om;
                        sl = ol;
                    } else if (om > sm) {
                        sl = sl * expf(sm - om) + ol;
                        sm = om;
                    } else {
                        sl += ol * expf(om - sm);
                    }
                }
            }
            const int64_t s_off = static_cast<int64_t>(m_idx) * num_v_splits + split_id;
            split_max_out[s_off] = sm;
            split_sum_out[s_off] = sl;
        }
    }
    v3_pdl_trigger_launch_completion();
}

__global__ void __launch_bounds__(HEAD_SAMPLE_THREADS, 4)
head_sample_merge_kernel(
    const float* __restrict__ split_top_vals,
    const int32_t* __restrict__ split_top_idxs,
    const float* __restrict__ split_max_in,
    const float* __restrict__ split_sum_in,
    const int64_t* __restrict__ rng_seeds_i64,
    int64_t* __restrict__ out_tokens,
    float* __restrict__ out_probs,
    int batch_m,
    int num_v_splits,
    int k_local,
    float temperature,
    int top_k,
    float top_p) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }

    __shared__ float sh_wval[HEAD_SAMPLE_WARPS];
    __shared__ int32_t sh_widx[HEAD_SAMPLE_WARPS];
    __shared__ int32_t sh_wsrc[HEAD_SAMPLE_WARPS];
    __shared__ float sh_top_val[HEAD_SAMPLE_MAX_K];
    __shared__ int32_t sh_top_idx[HEAD_SAMPLE_MAX_K];
    __shared__ int32_t sh_win_split;
    __shared__ float sh_wm[HEAD_SAMPLE_WARPS];
    __shared__ float sh_wl[HEAD_SAMPLE_WARPS];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    int ptr = 0;
    float cur_val = -1e30f;
    int32_t cur_idx = -1;
    const int64_t split_base =
        (static_cast<int64_t>(m_idx) * num_v_splits + tid) * k_local;
    if (tid < num_v_splits && k_local > 0) {
        cur_val = split_top_vals[split_base];
        cur_idx = split_top_idxs[split_base];
    }

    // Parallel K-way exact merge across <= 128 sorted split lists.
    for (int k = 0; k < k_local; ++k) {
        float bv = cur_val;
        int32_t bi = cur_idx;
        int32_t bs = tid;

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (v3_cand_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0) {
            sh_wval[w] = bv;
            sh_widx[w] = bi;
            sh_wsrc[w] = bs;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = sh_wval[0];
            int32_t gi = sh_widx[0];
            int32_t gs = sh_wsrc[0];
            for (int i = 1; i < HEAD_SAMPLE_WARPS; ++i) {
                if (v3_cand_better(sh_wval[i], sh_widx[i], gv, gi)) {
                    gv = sh_wval[i];
                    gi = sh_widx[i];
                    gs = sh_wsrc[i];
                }
            }
            sh_top_val[k] = gv;
            sh_top_idx[k] = gi;
            sh_win_split = (gi >= 0) ? gs : -1;
        }
        __syncthreads();

        if (tid == sh_win_split) {
            ++ptr;
            if (ptr < k_local) {
                cur_val = split_top_vals[split_base + ptr];
                cur_idx = split_top_idxs[split_base + ptr];
            } else {
                cur_val = -1e30f;
                cur_idx = -1;
            }
        }
    }

    // Combine global softmax normalizer across all splits.
    float gm = -1e30f;
    float gl = 0.0f;
    if (tid < num_v_splits) {
        const int64_t s_off = static_cast<int64_t>(m_idx) * num_v_splits + tid;
        gm = split_max_in[s_off];
        gl = split_sum_in[s_off];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, gm, off);
        const float ol = __shfl_down_sync(0xFFFFFFFFu, gl, off);
        if (ol > 0.0f) {
            if (gl == 0.0f) {
                gm = om;
                gl = ol;
            } else if (om > gm) {
                gl = gl * expf(gm - om) + ol;
                gm = om;
            } else {
                gl += ol * expf(om - gm);
            }
        }
    }
    if (lane == 0) {
        sh_wm[w] = gm;
        sh_wl[w] = gl;
    }
    __syncthreads();

    if (tid == 0) {
        float full_m = sh_wm[0];
        float full_l = sh_wl[0];
        for (int i = 1; i < HEAD_SAMPLE_WARPS; ++i) {
            const float om = sh_wm[i];
            const float ol = sh_wl[i];
            if (ol > 0.0f) {
                if (full_l == 0.0f) {
                    full_m = om;
                    full_l = ol;
                } else if (om > full_m) {
                    full_l = full_l * expf(full_m - om) + ol;
                    full_m = om;
                } else {
                    full_l += ol * expf(om - full_m);
                }
            }
        }

        if (temperature <= 0.0f || top_k == 1 || k_local <= 1) {
            out_tokens[m_idx] = static_cast<int64_t>(sh_top_idx[0] >= 0 ? sh_top_idx[0] : 0);
            out_probs[m_idx] = 1.0f;
            return;
        }

        int n_valid = 0;
        for (int i = 0; i < k_local; ++i) {
            if (sh_top_idx[i] >= 0) {
                ++n_valid;
            }
        }
        if (n_valid <= 0) {
            out_tokens[m_idx] = 0;
            out_probs[m_idx] = 1.0f;
            return;
        }

        const float inv_t = 1.0f / temperature;
        const float max_v = sh_top_val[0];
        float weights[HEAD_SAMPLE_MAX_K];
        float sum_w = 0.0f;
        for (int i = 0; i < n_valid; ++i) {
            const float wi = expf((sh_top_val[i] - max_v) * inv_t);
            weights[i] = wi;
            sum_w += wi;
        }
        const float denom = (top_k <= 0 && top_p >= 1.0f && full_l > 0.0f)
            ? (full_l * expf(full_m - max_v * inv_t))
            : sum_w;

        int n_keep = n_valid;
        if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
            const float inv_norm = 1.0f / fmaxf(denom, sum_w);
            float cdf = 0.0f;
            for (int i = 0; i < n_valid; ++i) {
                cdf += weights[i] * inv_norm;
                if (cdf >= top_p) {
                    n_keep = i + 1;
                    break;
                }
            }
        }

        float keep_sum = 0.0f;
        for (int i = 0; i < n_keep; ++i) {
            keep_sum += weights[i];
        }
        const float u = v3_splitmix64_uniform(rng_seeds_i64[m_idx]);
        const float target = u * keep_sum;
        float acc_w = 0.0f;
        int sel = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            acc_w += weights[i];
            if (acc_w > target) {
                sel = i;
                break;
            }
        }
        out_tokens[m_idx] = static_cast<int64_t>(sh_top_idx[sel]);
        out_probs[m_idx] = (keep_sum > 0.0f) ? (weights[sel] / keep_sum) : 1.0f;
    }
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_head_sample_lut(
    dim3 grid,
    bool use_pdl,
    bool greedy_only,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    float* split_top_vals,
    int32_t* split_top_idxs,
    float* split_max_out,
    float* split_sum_out,
    int batch_m,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_v_splits,
    int k_local,
    float inv_temp,
    cudaStream_t stream) {
    if (trellis_depth <= 10) {
        v3_launch_pdl(
            head_sample_rowsplit_kernel<SUBSPACE_DIM, BITS, 0>,
            grid, dim3(HEAD_SAMPLE_THREADS), 0, stream, use_pdl,
            x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
            split_top_vals, split_top_idxs, split_max_out, split_sum_out,
            batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
            x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp,
            greedy_only);
    } else {
        v3_launch_pdl(
            head_sample_rowsplit_kernel<SUBSPACE_DIM, BITS, 2>,
            grid, dim3(HEAD_SAMPLE_THREADS), 0, stream, use_pdl,
            x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
            split_top_vals, split_top_idxs, split_max_out, split_sum_out,
            batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
            x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp,
            greedy_only);
    }
}

template <int SUBSPACE_DIM>
static void dispatch_head_sample_bits(
    dim3 grid,
    bool use_pdl,
    bool greedy_only,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    float* split_top_vals,
    int32_t* split_top_idxs,
    float* split_max_out,
    float* split_sum_out,
    int batch_m,
    int vocab_size,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_v_splits,
    int k_local,
    float inv_temp,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            dispatch_head_sample_lut<SUBSPACE_DIM, 1>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        case 2:
            dispatch_head_sample_lut<SUBSPACE_DIM, 2>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        case 3:
            dispatch_head_sample_lut<SUBSPACE_DIM, 3>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        case 4:
            dispatch_head_sample_lut<SUBSPACE_DIM, 4>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        case 5:
            dispatch_head_sample_lut<SUBSPACE_DIM, 5>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        case 6:
            dispatch_head_sample_lut<SUBSPACE_DIM, 6>(
                grid, use_pdl, greedy_only,
                x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                split_top_vals, split_top_idxs, split_max_out, split_sum_out,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_v_splits, k_local, inv_temp, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

std::vector<torch::Tensor> mate_cuda_head_sample_trellis(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    double temperature,
    int64_t top_k,
    double top_p,
    torch::Tensor rng_seeds_i64,
    c10::optional<torch::Tensor> out_tokens_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_probs_opt = c10::nullopt) {
    TORCH_CHECK(x_rot_i8.is_cuda() && x_scales.is_cuda() && packed_u32.is_cuda() &&
                tile_scales.is_cuda() && lut_f32.is_cuda() && rng_seeds_i64.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x_rot_i8.scalar_type() == torch::kChar, "x_rot_i8 must be int8");
    const bool x_scales_fp16 = (x_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(x_scales_fp16 || x_scales.scalar_type() == torch::kFloat32,
                "x_scales must be float32 or float16");
    const bool w_scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(w_scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(rng_seeds_i64.scalar_type() == torch::kLong, "rng_seeds_i64 must be int64");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0),
                "padded_in must be positive and divisible by subspace_dim");
    TORCH_CHECK(vocab_size > 0, "vocab_size must be positive");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(x_rot_i8.dim() >= 2 && x_rot_i8.size(-1) == padded_in,
                "x_rot_i8 must have last dim equal to padded_in");

    c10::cuda::CUDAGuard device_guard(x_rot_i8.device());
    auto xi_c = x_rot_i8.contiguous();
    auto xs_c = x_scales.contiguous();
    auto pk_c = packed_u32.contiguous();
    if ((reinterpret_cast<uintptr_t>(pk_c.data_ptr()) & 15u) != 0u) {
        pk_c = pk_c.clone();
    }
    auto ts_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();
    auto seeds_c = rng_seeds_i64.contiguous();

    const int64_t batch_m = xi_c.numel() / padded_in;
    TORCH_CHECK(seeds_c.numel() >= batch_m, "rng_seeds_i64 must have at least M elements");

    torch::Tensor out_tokens;
    if (out_tokens_opt.has_value() && out_tokens_opt.value().defined() &&
        out_tokens_opt.value().numel() > 0) {
        out_tokens = out_tokens_opt.value();
        TORCH_CHECK(out_tokens.is_cuda() && out_tokens.is_contiguous() &&
                    out_tokens.scalar_type() == torch::kLong &&
                    out_tokens.numel() >= batch_m,
                    "out_tokens_opt must be contiguous CUDA int64 with >= M elements");
    } else {
        out_tokens = torch::empty({batch_m}, xi_c.options().dtype(torch::kLong));
    }

    torch::Tensor out_probs;
    if (out_probs_opt.has_value() && out_probs_opt.value().defined() &&
        out_probs_opt.value().numel() > 0) {
        out_probs = out_probs_opt.value();
        TORCH_CHECK(out_probs.is_cuda() && out_probs.is_contiguous() &&
                    out_probs.scalar_type() == torch::kFloat32 &&
                    out_probs.numel() >= batch_m,
                    "out_probs_opt must be contiguous CUDA float32 with >= M elements");
    } else {
        out_probs = torch::empty({batch_m}, xi_c.options().dtype(torch::kFloat32));
    }

    if (batch_m == 0) {
        return {out_tokens, out_probs};
    }

    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (vocab_size + tile_rows - 1) / tile_rows;
    const int64_t expected_bytes = total_blocks * n_groups * ((256 * bits) / 8);
    TORCH_CHECK(static_cast<int64_t>(pk_c.nbytes()) >= expected_bytes,
                "packed_u32 buffer too small for lm_head");
    TORCH_CHECK(xs_c.numel() >= batch_m * n_groups, "x_scales buffer too small");
    TORCH_CHECK(ts_c.numel() >= total_blocks * n_groups, "tile_scales buffer too small");

    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = (dev_prop->multiProcessorCount > 0) ? dev_prop->multiProcessorCount : 58;
    const bool use_pdl = v3_device_supports_pdl(dev_prop->major);

    const bool greedy_only = (temperature <= 0.0) || (top_k == 1);
    int k_local = 1;
    if (!greedy_only) {
        k_local = (top_k > 0) ? static_cast<int>(top_k) : HEAD_SAMPLE_MAX_K;
        if (k_local > HEAD_SAMPLE_MAX_K) k_local = HEAD_SAMPLE_MAX_K;
        if (k_local > static_cast<int>(vocab_size)) k_local = static_cast<int>(vocab_size);
        if (k_local < 1) k_local = 1;
    }

    int num_v_splits = sm_count;
    const int max_useful = static_cast<int>((total_blocks + HEAD_SAMPLE_WARPS - 1) / HEAD_SAMPLE_WARPS);
    if (num_v_splits > max_useful) num_v_splits = max_useful;
    if (num_v_splits > HEAD_SAMPLE_MAX_SPLITS) num_v_splits = HEAD_SAMPLE_MAX_SPLITS;
    if (num_v_splits < 1) num_v_splits = 1;

    auto split_vals = torch::empty(
        {batch_m, num_v_splits, k_local}, xi_c.options().dtype(torch::kFloat32));
    auto split_idxs = torch::empty(
        {batch_m, num_v_splits, k_local}, xi_c.options().dtype(torch::kInt32));
    auto split_max = torch::empty(
        {batch_m, num_v_splits}, xi_c.options().dtype(torch::kFloat32));
    auto split_sum = torch::empty(
        {batch_m, num_v_splits}, xi_c.options().dtype(torch::kFloat32));

    const dim3 grid(
        static_cast<unsigned int>(num_v_splits),
        static_cast<unsigned int>(batch_m),
        1u);
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const float inv_temp = (temperature > 0.0) ? static_cast<float>(1.0 / temperature) : 0.0f;
    const uint32_t* pk_ptr = reinterpret_cast<const uint32_t*>(pk_c.data_ptr());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (subspace_dim == 128) {
        dispatch_head_sample_bits<128>(
            grid, use_pdl, greedy_only,
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), split_vals.data_ptr<float>(),
            split_idxs.data_ptr<int32_t>(), split_max.data_ptr<float>(),
            split_sum.data_ptr<float>(), static_cast<int>(batch_m),
            static_cast<int>(vocab_size), static_cast<int>(padded_in),
            static_cast<int>(bits), static_cast<int>(trellis_depth),
            a0_u32, a1_u32, x_scales_fp16, w_scales_fp16,
            num_v_splits, k_local, inv_temp, stream);
    } else {
        dispatch_head_sample_bits<64>(
            grid, use_pdl, greedy_only,
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), split_vals.data_ptr<float>(),
            split_idxs.data_ptr<int32_t>(), split_max.data_ptr<float>(),
            split_sum.data_ptr<float>(), static_cast<int>(batch_m),
            static_cast<int>(vocab_size), static_cast<int>(padded_in),
            static_cast<int>(bits), static_cast<int>(trellis_depth),
            a0_u32, a1_u32, x_scales_fp16, w_scales_fp16,
            num_v_splits, k_local, inv_temp, stream);
    }

    head_sample_merge_kernel<<<static_cast<unsigned int>(batch_m), HEAD_SAMPLE_THREADS, 0, stream>>>(
        split_vals.data_ptr<float>(),
        split_idxs.data_ptr<int32_t>(),
        split_max.data_ptr<float>(),
        split_sum.data_ptr<float>(),
        seeds_c.data_ptr<int64_t>(),
        out_tokens.data_ptr<int64_t>(),
        out_probs.data_ptr<float>(),
        static_cast<int>(batch_m),
        num_v_splits,
        k_local,
        static_cast<float>(temperature),
        static_cast<int>(top_k),
        static_cast<float>(top_p));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_tokens, out_probs};
}

torch::Tensor mate_cuda_trellis_gemv_v3_i8_argmax_preq(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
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
    c10::optional<torch::Tensor> next_token_out = c10::nullopt,
    c10::optional<torch::Tensor> token_id_opt = c10::nullopt,
    c10::optional<torch::Tensor> pos_opt = c10::nullopt,
    c10::optional<torch::Tensor> seq_len_opt = c10::nullopt,
    int64_t max_seq_len = 0);
#endif  // MATE_T2TC_ONLY

void register_gemv_v3_ops(pybind11::module_& m);

}  // namespace mate_v3
