// Native CUDA-Graph-safe grouped top-k NVFP4 and MXFP8 MoE FFN kernels.
// Targets sm_89 (Ada) and sm_120a (Blackwell) with zero host syncs and zero stack spills.
//
// Pipelines:
//   NVFP4 (E2M1 4-bit weights, 16-elem FP8 E4M3FN block scales, per-expert FP32 outer_scale):
//     M == 1:
//       - nvfp4_moe_gate_up_m1_kernel:      grid=(ceil(F/8), top_k), 256 threads (8 rows/CTA),
//                                           cooperative bank-conflict-free SMEM x cache for H=2304
//                                           with 2x unrolled non-blocking uint4 weight prefetch
//       - nvfp4_moe_down_reduce_m1_kernel:  grid=(ceil(H/4), 1), 128 threads (4 rows/CTA, 1 warp/row),
//                                           cooperative double-buffered cp.async swizzled SMEM mid
//                                           for F=1152, coalesced 64B uint32 tail128, 2-stage raw
//                                           expert weight prefetch, pure in-register PSR reduce
//       - (top_k > 64 fallback: nvfp4_moe_down_m1_kernel + nvfp4_moe_psr_reduce_kernel)
//       - sm_120a Programmatic Dependent Launch (PDL) overlaps gate_up_m1 and down_reduce_m1
//     2 <= M <= 8 (speculative verify, bit-exact FP32-mid parity with M == 1):
//       - group_sort_single_cta_kernel: compact active_experts + expert_offsets + zeroed tile_meta
//       - nvfp4_moe_gate_up_grouped_kernel (8 rows/CTA, 256 threads): direct static 2D grid (zero
//         atomicAdd), n_tile==1 2x-prefetched L1-direct path, n_tile>=2 compact swizzled BF16/FP16
//         uint2 (or FP32 float4) SMEM x cache with coalesced 64B tail128
//       - nvfp4_moe_down_grouped_kernel (8 rows/CTA, 2 rows/warp): direct static 2D grid (zero
//         atomicAdd, zero __syncthreads), 0 SMEM, non-blocking raw weight+tail128 loads, float2 stores,
//         identical scale-after-16 accumulation order as M == 1
//       - nvfp4_moe_psr_reduce_kernel: SMEM-sorted vectorized float4 deterministic PSR reduce
//     M >= 9 (sm_80+ Ada sm_89 and Blackwell sm_120a batched decode/prefill):
//       - group_sort_single_cta_kernel: compact active_experts + active M-tile descriptor table
//         (eid, j_base, n_tile) with TC_TILE_M=32 + zeroed persistent work counters
//       - nvfp4_moe_gate_up_grouped_tc_kernel: persistent work-stealing grid (sm_count * 4),
//         128 threads (4 warps = 64 rows/CTA), double-buffered cp.async sh_x[2][32][68],
//         1-stage register-prefetched uint4 weight tiles, SWAR E2M1->BF16x2 decode,
//         ldmatrix.x4/.x2, coalesced SMEM-transposed uint4 epilogue
//       - nvfp4_moe_down_grouped_tc_kernel:    persistent work-stealing grid (sm_count * 4),
//         128 threads (4 warps = 64 rows/CTA), double-buffered cp.async sh_x[2][32][68],
//         1-stage register-prefetched uint4 weight tiles, SWAR E2M1->BF16x2 decode, float4 epilogue
//       - nvfp4_moe_psr_reduce_kernel: SMEM-sorted vectorized float4 deterministic PSR reduce
//
//   MXFP8 (FP8 E4M3FN weights, UE8M0 2D [32,32] or 1D [1,32] block scales):
//     Same M == 1 0-SMEM L1-direct + 4-row/CTA warp-per-row down_reduce_m1 + PDL,
//     2 <= M <= 8 persistent FP32-mid grouped (4 rows/CTA gate_up, 8 rows/CTA down), and
//     M >= 9 persistent TC_TILE_M=32 double-buffered cp.async Swap-AB m16n8k16 BF16 Tensor-Core
//     grouped pipelines with native PTX hardware decodes.

#include "mate_nvfp4_moe.cuh"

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
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace mate_nvfp4_moe {

namespace {

constexpr int MOE_THREADS = 128;
constexpr int MOE_WARPS = 4;
constexpr int ROWS_PER_CTA = MOE_WARPS;
constexpr int M1_GU_WARPS = 8;
constexpr int M1_GU_THREADS = M1_GU_WARPS * 32;  // 256 threads = 8 rows/CTA (1 warp/row)
constexpr int M1_GU_ROWS_PER_CTA = M1_GU_WARPS;
constexpr int M1_DOWN_WARPS = 4;
constexpr int M1_DOWN_THREADS = M1_DOWN_WARPS * 32;  // 128 threads = 4 rows/CTA (1 warp/row)
constexpr int M1_DOWN_ROWS_PER_CTA = M1_DOWN_WARPS;
constexpr int K_TILE = 1024;
constexpr int K_TILE_F4 = K_TILE / 4;  // 256 float4s (4096B) or 256 uint2s (2048B) per token
constexpr int GROUPED_TILE_M = 8;
constexpr int SMALL_M_FP32_MAX = 8;    // Keep FP32 mid for M=2..8 spec verify parity with M=1
constexpr int SMALL_M_PERSIST_CTAS_PER_SM = 6;
constexpr int SMALL_M_GU_ROWS_PER_WARP = 1;
constexpr int SMALL_M_GU_ROWS_PER_CTA = MOE_WARPS * SMALL_M_GU_ROWS_PER_WARP;  // 4 rows/CTA (MXFP8)
constexpr int NVFP4_SMALL_M_GU_WARPS = 8;
constexpr int NVFP4_SMALL_M_GU_THREADS = NVFP4_SMALL_M_GU_WARPS * 32;          // 256 threads
constexpr int NVFP4_SMALL_M_GU_ROWS_PER_CTA = NVFP4_SMALL_M_GU_WARPS;          // 8 rows/CTA (NVFP4)
constexpr int SMALL_M_DN_ROWS_PER_WARP = 2;
constexpr int SMALL_M_DN_ROWS_PER_CTA = MOE_WARPS * SMALL_M_DN_ROWS_PER_WARP;  // 8 rows/CTA
constexpr int SORT_SMEM_MAX_EXPERTS = 2048;
constexpr int M1_FUSED_MAX_TOPK = 64;

// Swap-AB m16n8k16 BF16 Tensor-Core grouped tiling constants (sm_80+).
constexpr int TC_ROWS_PER_WARP = 16;
constexpr int TC_ROWS_PER_CTA = MOE_WARPS * TC_ROWS_PER_WARP;  // 64 output rows/CTA
constexpr int TC_TILE_M = 32;                                  // 4 * 8 token columns
constexpr int TC_MAX_NT = TC_TILE_M / 8;                       // 4 subtiles of 8 tokens
constexpr int TC_K_TILE = 128;                                 // 8 K=16 MMA blocks/sync
constexpr int TC_X_STRIDE_U32 = 68;   // 64 bf16x2 + 4 u32 (+8 BF16 pad, 16B aligned, 0 conflicts)
constexpr int TC_OUT_U16_STRIDE = 72; // 64 bf16 + 8 pad (144B, 16B aligned, 0 bank conflicts)
constexpr int TC_OUT_F32_STRIDE = 68; // 64 f32 + 4 pad (272B, 16B aligned, 0 bank conflicts)
constexpr int TC_W8_STRIDE_U32 = 36;  // 32 u32 (128B) + 4 pad (16B aligned, 0 bank conflicts)
constexpr int TC_NVFP4_PERSIST_CTAS_PER_SM = 4;
constexpr int TC_MXFP8_PERSIST_CTAS_PER_SM = 3;

// Native sm_120a grouped TC + SonicMoE N-interleaved (gate, up) epilogue constants.
// Each warp covers 8 output channels as 16 interleaved (gate, up) MMA rows,
// halving accumulator register pressure from 32 to 16 FP32 registers per warp.
constexpr int SM120A_GU_ROWS_PER_WARP = 8;
constexpr int SM120A_GU_ROWS_PER_CTA = MOE_WARPS * SM120A_GU_ROWS_PER_WARP;  // 32 channels/CTA
constexpr int SM120A_GU_OUT_U32_STRIDE = 20;  // 16 bf16x2 (32 bf16) + 4 pad (80B, 16B aligned, 0 conflicts)

// ---------------------------------------------------------------------------
// Device capability cache and sm_120a Programmatic Dependent Launch (PDL)
// ---------------------------------------------------------------------------

static inline int nvfp4_device_cc_major(int dev_idx) {
    static std::mutex cc_mu;
    static std::unordered_map<int, int> cc_major_cache;
    {
        std::lock_guard<std::mutex> lock(cc_mu);
        auto it = cc_major_cache.find(dev_idx);
        if (it != cc_major_cache.end()) {
            return it->second;
        }
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_idx);
    {
        std::lock_guard<std::mutex> lock(cc_mu);
        cc_major_cache[dev_idx] = major;
    }
    return major;
}

static inline int nvfp4_device_sm_count(int dev_idx) {
    static std::mutex sm_mu;
    static std::unordered_map<int, int> sm_count_cache;
    {
        std::lock_guard<std::mutex> lock(sm_mu);
        auto it = sm_count_cache.find(dev_idx);
        if (it != sm_count_cache.end()) {
            return it->second;
        }
    }
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_idx);
    if (sm_count <= 0) {
        sm_count = 1;
    }
    {
        std::lock_guard<std::mutex> lock(sm_mu);
        sm_count_cache[dev_idx] = sm_count;
    }
    return sm_count;
}

static inline int64_t compute_max_tc_tiles(int64_t total_jobs, int64_t num_experts) {
    const int64_t bound = num_experts + (total_jobs / static_cast<int64_t>(TC_TILE_M));
    const int64_t mt = (total_jobs < bound) ? total_jobs : bound;
    return (mt > 0) ? mt : 1;
}

static inline dim3 compute_persistent_tc_grid(
    int64_t grid_n,
    int64_t max_tiles,
    int sm_count,
    int ctas_per_sm) {
    const int64_t max_work = max_tiles * grid_n;
    const int64_t cap = static_cast<int64_t>(sm_count) * static_cast<int64_t>(ctas_per_sm);
    int64_t ctas = (max_work < cap) ? max_work : cap;
    if (ctas < 1) {
        ctas = 1;
    }
    return dim3(static_cast<unsigned int>(ctas), 1u, 1u);
}

static inline bool nvfp4_use_pdl(int dev_idx) {
    static const bool env_disabled = []() {
        const char* dis = std::getenv("MATE_DISABLE_PDL");
        return (dis != nullptr && dis[0] == '1');
    }();
    if (env_disabled) {
        return false;
    }
    return nvfp4_device_cc_major(dev_idx) >= 12;
}

static inline int nvfp4_device_cc_minor(int dev_idx) {
    static std::mutex cc_min_mu;
    static std::unordered_map<int, int> cc_minor_cache;
    {
        std::lock_guard<std::mutex> lock(cc_min_mu);
        auto it = cc_minor_cache.find(dev_idx);
        if (it != cc_minor_cache.end()) {
            return it->second;
        }
    }
    int minor = 0;
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_idx);
    {
        std::lock_guard<std::mutex> lock(cc_min_mu);
        cc_minor_cache[dev_idx] = minor;
    }
    return minor;
}

static inline bool nvfp4_use_sm120a_mma(int dev_idx) {
#if !defined(MATE_ARCH_SM120A) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && \
    !defined(__CUDA_ARCH_FEAT_SM121_ALL) && !defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    (void)dev_idx;
    return false;
#else
    static const int env_override = []() -> int {
        const char* env = std::getenv("MATE_NVFP4_MOE_SM120A_MMA");
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        return (env[0] == '0') ? 0 : 1;
    }();
    if (env_override == 0) {
        return false;
    }
    return nvfp4_device_cc_major(dev_idx) == 12 && nvfp4_device_cc_minor(dev_idx) == 0;
#endif
}

__device__ __forceinline__ void nvfp4_pdl_wait_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void nvfp4_pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelT, typename... Args>
static inline void nvfp4_launch_pdl(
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

// ---------------------------------------------------------------------------
// Dtype helpers and streaming weight load intrinsics (sm_89 and sm_120a safe)
// ---------------------------------------------------------------------------

static inline int nvfp4_scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported floating dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType nvfp4_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

static inline bool is_fp8_or_byte_tensor(const torch::Tensor& t) {
    return t.element_size() == 1 && !t.is_complex() && t.scalar_type() != torch::kBool;
}

__device__ __forceinline__ float ldg_f32(const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ldg_f4(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const float4*>(ptr));
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 ldg_u2(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ int32_t ldg_i32(const int32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ldg_u16(const void* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(reinterpret_cast<const uint16_t*>(ptr));
#else
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ uint8_t ldg_u8(const uint8_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float load_typed_f32(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return ldg_f32(reinterpret_cast<const float*>(ptr) + idx);
    }
    if (dtype_code == 1) {
        const uint16_t bits = ldg_u16(reinterpret_cast<const uint16_t*>(ptr) + idx);
        return __half2float(__ushort_as_half(bits));
    }
    const uint16_t bits = ldg_u16(reinterpret_cast<const uint16_t*>(ptr) + idx);
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 raw) {
    return make_float4(
        __uint_as_float(raw.x << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float(raw.y << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

__device__ __forceinline__ float4 fp16x4_to_f4(uint2 raw) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 load_typed_f4(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return ldg_f4(reinterpret_cast<const float*>(ptr) + idx);
    }
    if (dtype_code == 1) {
        return fp16x4_to_f4(ldg_u2(reinterpret_cast<const __half*>(ptr) + idx));
    }
    return bf16x4_to_f4(ldg_u2(reinterpret_cast<const uint16_t*>(ptr) + idx));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    const uint32_t b_lo = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(lo)));
    const uint32_t b_hi = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(hi)));
    return b_lo | (b_hi << 16);
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

__device__ __forceinline__ uint2 load_typed_bf16x4(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 2) {
        return *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(ptr) + idx);
    }
    if (dtype_code == 1) {
        const uint2 raw =
            *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(ptr) + idx);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_uint2(
            pack_f32x2_to_bf16x2(f0.x, f0.y),
            pack_f32x2_to_bf16x2(f1.x, f1.y));
    }
    const float4 fv =
        *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + idx);
    return make_uint2(
        pack_f32x2_to_bf16x2(fv.x, fv.y),
        pack_f32x2_to_bf16x2(fv.z, fv.w));
}

__device__ __forceinline__ void store_typed_f32(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ void store_typed_f4(
    void* __restrict__ ptr, int64_t idx, float4 val, int dtype_code) {
    if (dtype_code == 0) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(ptr) + idx) = val;
    } else if (dtype_code == 1) {
        const __half2 h0 = __floats2half2_rn(val.x, val.y);
        const __half2 h1 = __floats2half2_rn(val.z, val.w);
        const uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1));
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(ptr) + idx) = packed;
    } else {
        const uint2 packed = make_uint2(
            pack_f32x2_to_bf16x2(val.x, val.y),
            pack_f32x2_to_bf16x2(val.z, val.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(ptr) + idx) = packed;
    }
}

__device__ __forceinline__ uint4 ldg_weight_u4(const void* __restrict__ ptr) {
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

__device__ __forceinline__ uint2 ldg_weight_u2(const void* __restrict__ ptr) {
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
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ldg_weight_u32(const void* __restrict__ ptr) {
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

__device__ __forceinline__ uint16_t ldg_weight_u16(const void* __restrict__ ptr) {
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

// Asynchronous 16-byte global->SMEM copy with predicated zero-fill (sm_80+).
__device__ __forceinline__ void cp_async_ca_16b_zfill(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// ---------------------------------------------------------------------------
// Bit-exact FP4 E2M1, FP8 E4M3FN, UE8M0 decoders (native PTX + pure ALU)
// ---------------------------------------------------------------------------

// Native Blackwell PTX cvt.rn.f16x2.e2m1x2 requires sm_100a/sm_120a (or f suffix) and CUDA 12.8+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12080) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define MATE_NVFP4_HAS_PTX_E2M1 1
#else
#define MATE_NVFP4_HAS_PTX_E2M1 0
#endif

// Native Ada/Hopper/Blackwell PTX cvt.rn.f16x2.e4m3x2 (sm_89+, CUDA 12.0+).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#define MATE_NVFP4_HAS_PTX_E4M3 1
#else
#define MATE_NVFP4_HAS_PTX_E4M3 0
#endif

// Native sm_120a warp-level block-scaled MMA (m16n8k64 NVFP4 scale_vec::4X.ue4m3
// and m16n8k32 MXFP8 scale_vec::1X.ue8m0) requires sm_120a/sm_121a and CUDA 12.8+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12080) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define MATE_NVFP4_HAS_SM120A_MMA 1
#else
#define MATE_NVFP4_HAS_SM120A_MMA 0
#endif

#if !MATE_NVFP4_HAS_PTX_E2M1
// Pure-ALU bit-exact E2M1 nibble -> BF16 16-bit encoding (zero constant-memory replay).
// Matches mate/mlx_import.py FP4_E2M1_VALUES bit-for-bit:
//   0..7:  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
//   8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
__device__ __forceinline__ uint32_t e2m1_nibble_to_bf16_u32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t sign = (nib & 8u) << 12;
    const uint32_t body = (mag == 0u)
        ? 0u
        : ((mag == 1u) ? 0x3F00u : (0x3F00u + (mag << 6)));
    return sign | body;
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    return __uint_as_float(e2m1_nibble_to_bf16_u32(nib) << 16);
}
#endif

#if MATE_NVFP4_HAS_PTX_E2M1 || MATE_NVFP4_HAS_PTX_E4M3
// Branchless SWAR conversion of two normal/zero FP16 values (<= 7 mantissa bits, e.g. E2M1 or
// E4M3FN) packed in uint32_t into bf16x2. Avoids F2F (f16->f32) and cvt.bf16x2.f32 CVT pipe stalls.
__device__ __forceinline__ uint32_t f16x2_exact_to_bf16x2_swar(uint32_t h2_bits) {
    const uint32_t sign = h2_bits & 0x80008000u;
    const uint32_t mag = h2_bits & 0x7FFF7FFFu;
    const uint32_t nz = (mag + 0x7FFF7FFFu) & 0x80008000u;
    const uint32_t bias = (nz >> 1) - (nz >> 4);
    return sign | ((mag >> 3) + bias);
}
#endif

// Pack 1 byte (low nibble = even col, high nibble = odd col) into bf16x2 (uint32_t).
__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t byte_val) {
#if MATE_NVFP4_HAS_PTX_E2M1
    uint32_t h2_bits;
    const uint16_t b16 = static_cast<uint16_t>(byte_val & 0xFFu);
    asm(
        "{\n\t"
        ".reg .b8 b;\n\t"
        "mov.b16 {b, _}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}\n"
        : "=r"(h2_bits)
        : "h"(b16));
    return f16x2_exact_to_bf16x2_swar(h2_bits);
#else
    const uint32_t lo = e2m1_nibble_to_bf16_u32(byte_val & 0xFu);
    const uint32_t hi = e2m1_nibble_to_bf16_u32((byte_val >> 4) & 0xFu);
    return lo | (hi << 16);
#endif
}

#if !MATE_NVFP4_HAS_PTX_E4M3
// Pure-ALU bit-exact FP8 E4M3FN byte -> BF16 16-bit encoding (NaN 0x7F/0xFF -> 0x0000).
// Matches PyTorch torch.float8_e4m3fn bit-for-bit (bias=7, subnormals=mant/512).
__device__ __forceinline__ uint32_t fp8_e4m3fn_to_bf16_u32(uint8_t u) {
    const uint32_t sign = (static_cast<uint32_t>(u) & 0x80u) << 8;
    const uint32_t exp4 = (static_cast<uint32_t>(u) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(u) & 0x07u;
    if (exp4 == 0u) {
        if (mant == 0u) {
            return sign;
        }
        const uint32_t sub = (mant >= 4u)
            ? (0x3C00u | ((mant & 3u) << 5))
            : ((mant == 1u) ? 0x3B00u : (0x3B80u | ((mant & 1u) << 6)));
        return sign | sub;
    }
    if (exp4 == 15u && mant == 7u) {
        return 0u;
    }
    return sign | ((exp4 + 120u) << 7) | (mant << 4);
}
#endif

// Decode 2 FP8 E4M3FN bytes packed in low 16 bits (low byte -> .x, high byte -> .y) to float2.
// Maps E4M3FN NaN (0x7F / 0xFF) to +0.0f branchlessly before cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ float2 fp8x2_to_f32x2(uint32_t p16) {
#if MATE_NVFP4_HAS_PTX_E4M3
    const uint32_t nan_bits = ((p16 & 0x7F7Fu) + 0x0101u) & 0x8080u;
    const uint32_t mask = (nan_bits >> 7) * 0xFFu;
    const uint16_t clean = static_cast<uint16_t>(p16 & ~mask);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(clean));
    const uint32_t bf2 = f16x2_exact_to_bf16x2_swar(h2_bits);
    return make_float2(
        __uint_as_float(bf2 << 16),
        __uint_as_float(bf2 & 0xFFFF0000u));
#else
    return make_float2(
        __uint_as_float(fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>(p16 & 0xFFu)) << 16),
        __uint_as_float(fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>((p16 >> 8) & 0xFFu)) << 16));
#endif
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t u) {
#if MATE_NVFP4_HAS_PTX_E4M3
    const uint16_t clean = ((u & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint16_t>(u);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(clean));
    const uint32_t bf2 = f16x2_exact_to_bf16x2_swar(h2_bits);
    return __uint_as_float(bf2 << 16);
#else
    return __uint_as_float(fp8_e4m3fn_to_bf16_u32(u) << 16);
#endif
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t p16) {
#if MATE_NVFP4_HAS_PTX_E4M3
    const uint32_t nan_bits = ((p16 & 0x7F7Fu) + 0x0101u) & 0x8080u;
    const uint32_t mask = (nan_bits >> 7) * 0xFFu;
    const uint16_t clean = static_cast<uint16_t>(p16 & ~mask);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(clean));
    return f16x2_exact_to_bf16x2_swar(h2_bits);
#else
    const uint32_t lo = fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>(p16 & 0xFFu));
    const uint32_t hi = fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>((p16 >> 8) & 0xFFu));
    return lo | (hi << 16);
#endif
}

// Matches mate/mlx_import.py _decode_e8m0_scales (ldexp(1.0, u - 127)) bit-for-bit.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 0u) {
        return __uint_as_float(0x00400000u);  // 2^-127
    }
    if (u == 255u) {
        return 0.0f;
    }
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

// Swap-AB m16n8k16 BF16 Tensor-Core MMA: D(16x8,f32) = A(16x16,bf16) * B(16x8,bf16) + C.
// Supported natively on sm_80, sm_89 (Ada), and sm_120a (Blackwell).
__device__ __forceinline__ void mma_m16n8k16_bf16(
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

// ---------------------------------------------------------------------------
// Native sm_120a block-scaled MMA helpers (m16n8k64 NVFP4 & m16n8k32 MXFP8)
// and on-the-fly activation quantizers (E2M1/UE4M3, E4M3/UE8M0)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t pack_u8x4_sm120a(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    return (b0 & 0xFFu) |
           ((b1 & 0xFFu) << 8) |
           ((b2 & 0xFFu) << 16) |
           ((b3 & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_nibble_sm120a(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag = 0u;
    if (a >= 5.0f) {
        mag = 7u;
    } else if (a > 3.5f) {
        mag = 6u;
    } else if (a >= 2.5f) {
        mag = 5u;
    } else if (a > 1.75f) {
        mag = 4u;
    } else if (a >= 1.25f) {
        mag = 3u;
    } else if (a > 0.75f) {
        mag = 2u;
    } else if (a >= 0.25f) {
        mag = 1u;
    }
    return sign | mag;
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1x2_sm120a(float lo, float hi) {
#if MATE_NVFP4_HAS_SM120A_MMA
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .b8 tmp;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n\t"
        "cvt.u32.u8 %0, tmp;\n\t"
        "}\n"
        : "=r"(out)
        : "f"(hi), "f"(lo));
    return out & 0xFFu;
#else
    return f32_to_e2m1_nibble_sm120a(lo) | (f32_to_e2m1_nibble_sm120a(hi) << 4);
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_sm120a(float v) {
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

__device__ __forceinline__ float ue4m3_to_f32_sm120a(uint8_t s) {
    const int e = static_cast<int>((s >> 3) & 0xFu);
    const int m = static_cast<int>(s & 7u);
    if (e == 0) {
        return static_cast<float>(m) * (1.0f / 512.0f);
    }
    const uint32_t fbits =
        (static_cast<uint32_t>(e + 120) << 23) | (static_cast<uint32_t>(m) << 20);
    return __uint_as_float(fbits);
}

// Native sm_120a warp-level NVFP4 block-scaled MMA:
// D(16x8, f32) = (A(16x64, e2m1) * SFA(ue4m3, 4X)) * (B(64x8, e2m1) * SFB(ue4m3, 4X)) + C.
__device__ __forceinline__ void mma_m16n8k64_nvf4_sm120a(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
#if MATE_NVFP4_HAS_SM120A_MMA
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
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

// Power-of-two UE8M0 scale covering amax / 448.0f for E4M3FN activation micro-blocks.
__device__ __forceinline__ uint8_t f32_to_ue8m0_sm120a(float amax) {
    const float req = amax * (1.0f / 448.0f);
    if (req <= 0.0f) {
        return 127u;
    }
    const uint32_t u = __float_as_uint(req);
    const uint32_t mant = u & 0x007FFFFFu;
    int exp = static_cast<int>((u >> 23) & 0xFFu) + ((mant != 0u) ? 1 : 0);
    if (exp < 1) {
        exp = 1;
    }
    if (exp > 254) {
        exp = 254;
    }
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_byte_sm120a(float v) {
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    const float a = fabsf(v);
    if (a <= 0.0f) {
        return sign;
    }
    if (a >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | f32_to_ue4m3_sm120a(a));
}

__device__ __forceinline__ uint32_t f32x2_to_e4m3x2_sm120a(float lo, float hi) {
#if MATE_NVFP4_HAS_PTX_E4M3
    uint16_t out;
    asm volatile(
        "cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
        : "=h"(out)
        : "f"(hi), "f"(lo));
    return static_cast<uint32_t>(out);
#else
    const uint32_t b0 = static_cast<uint32_t>(f32_to_e4m3_byte_sm120a(lo));
    const uint32_t b1 = static_cast<uint32_t>(f32_to_e4m3_byte_sm120a(hi));
    return b0 | (b1 << 8);
#endif
}

// Native sm_120a warp-level MXFP8 block-scaled MMA:
// D(16x8, f32) = (A(16x32, e4m3) * SFA(ue8m0, 1X)) * (B(32x8, e4m3) * SFB(ue8m0, 1X)) + C.
__device__ __forceinline__ void mma_m16n8k32_mxfp8_sm120a(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
#if MATE_NVFP4_HAS_SM120A_MMA
    const uint16_t bid_a = 0u;
    const uint16_t tid_a = 0u;
    const uint16_t bid_b = 0u;
    const uint16_t tid_b = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

// Ada/Hopper/Blackwell (sm_89+) warp-level FP8 E4M3 MMA fallback for K=32 blocks.
__device__ __forceinline__ void mma_m16n8k32_fp8_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if MATE_NVFP4_HAS_PTX_E4M3
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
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

// Warp-collective shared-memory matrix loads feeding m16n8k16 B operand fragments (sm_80+).
__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = 0u;
    r1 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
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

// ---------------------------------------------------------------------------
// Warp reduction and gated MLP activations matching mate_moe_gemv.cu
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float moe_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

template <int ACT_KIND>
__device__ __forceinline__ float apply_act_mul(
    float g, float u, float gate_cap, float up_cap) {
    if constexpr (ACT_KIND == 0) {
        (void)gate_cap;
        (void)up_cap;
        return moe_silu_f32(g) * u;
    } else if constexpr (ACT_KIND == 1) {
        (void)gate_cap;
        (void)up_cap;
        const float x = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + tanhf(x))) * u;
    } else if constexpr (ACT_KIND == 2) {
        const float gc = (gate_cap > 0.0f) ? fminf(fmaxf(g, -gate_cap), gate_cap) : g;
        const float uc = (up_cap > 0.0f) ? fminf(fmaxf(u, -up_cap), up_cap) : u;
        return moe_silu_f32(gc) * uc;
    } else {
        const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
        const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
        return (gc / (1.0f + expf(-g))) * uc;
    }
}

// ---------------------------------------------------------------------------
// Per-stream CUDA-Graph-safe scratch workspace
// ---------------------------------------------------------------------------

struct StreamKey {
    int dev_idx;
    uintptr_t stream_ptr;

    bool operator==(const StreamKey& other) const {
        return dev_idx == other.dev_idx && stream_ptr == other.stream_ptr;
    }
};

struct StreamKeyHash {
    size_t operator()(const StreamKey& k) const {
        return static_cast<size_t>(k.dev_idx) * 1315423911ULL ^
               (static_cast<size_t>(k.stream_ptr) >> 4);
    }
};

struct Nvfp4Workspace {
    torch::Tensor mid;
    torch::Tensor job_out;
    torch::Tensor expert_counts;
    torch::Tensor expert_offsets;
    torch::Tensor expert_cursor;
    torch::Tensor sorted_job_ids;
    torch::Tensor active_experts;
    torch::Tensor num_active_experts;
    torch::Tensor tile_descs;
    torch::Tensor tile_meta;
};

struct Nvfp4WorkspaceSlice {
    torch::Tensor mid;
    torch::Tensor job_out;
    torch::Tensor expert_counts;
    torch::Tensor expert_offsets;
    torch::Tensor expert_cursor;
    torch::Tensor sorted_job_ids;
    torch::Tensor active_experts;
    torch::Tensor num_active_experts;
    torch::Tensor tile_descs;
    torch::Tensor tile_meta;
};

static inline std::mutex& ws_mutex() {
    static std::mutex mu;
    return mu;
}

static inline std::unordered_map<StreamKey, Nvfp4Workspace, StreamKeyHash>& ws_map() {
    static std::unordered_map<StreamKey, Nvfp4Workspace, StreamKeyHash> map;
    return map;
}

static inline torch::Tensor ensure_buf(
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

static inline Nvfp4WorkspaceSlice acquire_workspace(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_mid,
    int64_t need_out,
    int64_t need_jobs,
    int64_t num_experts,
    bool need_sort_bufs) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    const auto i32_opts = torch::TensorOptions().device(device).dtype(torch::kInt32);

    const StreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(ws_mutex());
    Nvfp4Workspace& ws = ws_map()[key];

    Nvfp4WorkspaceSlice slice;
    slice.mid = ensure_buf(ws.mid, need_mid, f32_opts, is_capturing);
    slice.job_out = ensure_buf(ws.job_out, need_out, f32_opts, is_capturing);
    if (need_sort_bufs) {
        const int64_t max_tiles = compute_max_tc_tiles(need_jobs, num_experts);
        slice.expert_counts = ensure_buf(ws.expert_counts, num_experts, i32_opts, is_capturing);
        slice.expert_offsets =
            ensure_buf(ws.expert_offsets, num_experts + 1, i32_opts, is_capturing);
        slice.expert_cursor = ensure_buf(ws.expert_cursor, num_experts, i32_opts, is_capturing);
        slice.sorted_job_ids = ensure_buf(ws.sorted_job_ids, need_jobs, i32_opts, is_capturing);
        slice.active_experts = ensure_buf(ws.active_experts, num_experts, i32_opts, is_capturing);
        slice.num_active_experts = ensure_buf(ws.num_active_experts, 1, i32_opts, is_capturing);
        slice.tile_descs = ensure_buf(ws.tile_descs, max_tiles * 4, i32_opts, is_capturing);
        slice.tile_meta = ensure_buf(ws.tile_meta, 4, i32_opts, is_capturing);
    }
    return slice;
}

// ---------------------------------------------------------------------------
// Device-side counting sort grouping (m, k) jobs by expert_id (zero host sync)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2)
group_sort_single_cta_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_job_ids,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ num_active_experts,
    int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    int total_jobs,
    int num_experts) {
    __shared__ int32_t sh_counts[SORT_SMEM_MAX_EXPERTS];
    __shared__ int32_t sh_cursor[SORT_SMEM_MAX_EXPERTS];

    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < num_experts; e += 256) {
        sh_counts[e] = 0;
    }
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int eid = static_cast<int>(topk_ids[j]);
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&sh_counts[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        int n_act = 0;
        int n_tiles = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int c = sh_counts[e];
            expert_offsets[e] = running;
            sh_cursor[e] = running;
            if (c > 0) {
                active_experts[n_act++] = e;
                if (tile_descs != nullptr) {
                    for (int off = 0; off < c; off += TC_TILE_M) {
                        int nt = c - off;
                        if (nt > TC_TILE_M) nt = TC_TILE_M;
                        tile_descs[n_tiles++] = make_int4(e, running + off, nt, 0);
                    }
                }
            }
            running += c;
        }
        expert_offsets[num_experts] = running;
        num_active_experts[0] = n_act;
        if (tile_meta != nullptr) {
            tile_meta[0] = n_tiles;
            tile_meta[1] = 0;
            tile_meta[2] = 0;
        }
    }
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int eid = static_cast<int>(topk_ids[j]);
        if (eid >= 0 && eid < num_experts) {
            const int pos = atomicAdd(&sh_cursor[eid], 1);
            sorted_job_ids[pos] = j;
        }
    }
    __syncthreads();
    nvfp4_pdl_trigger_launch_completion();
}

__global__ void group_sort_zero_global_kernel(
    int32_t* __restrict__ expert_counts, int num_experts) {
    const int e = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (e < num_experts) {
        expert_counts[e] = 0;
    }
}

__global__ void group_sort_count_global_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int total_jobs,
    int num_experts) {
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (j >= total_jobs) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[j]);
    if (eid >= 0 && eid < num_experts) {
        atomicAdd(&expert_counts[eid], 1);
    }
}

__global__ void group_sort_prefix_global_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ num_active_experts,
    int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    int num_experts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int running = 0;
    int n_act = 0;
    int n_tiles = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int c = expert_counts[e];
        expert_offsets[e] = running;
        expert_cursor[e] = running;
        if (c > 0) {
            active_experts[n_act++] = e;
            if (tile_descs != nullptr) {
                for (int off = 0; off < c; off += TC_TILE_M) {
                    int nt = c - off;
                    if (nt > TC_TILE_M) nt = TC_TILE_M;
                    tile_descs[n_tiles++] = make_int4(e, running + off, nt, 0);
                }
            }
        }
        running += c;
    }
    expert_offsets[num_experts] = running;
    num_active_experts[0] = n_act;
    if (tile_meta != nullptr) {
        tile_meta[0] = n_tiles;
        tile_meta[1] = 0;
        tile_meta[2] = 0;
    }
}

__global__ void group_sort_scatter_global_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ sorted_job_ids,
    int total_jobs,
    int num_experts) {
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (j >= total_jobs) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[j]);
    if (eid >= 0 && eid < num_experts) {
        const int pos = atomicAdd(&expert_cursor[eid], 1);
        sorted_job_ids[pos] = j;
    }
    nvfp4_pdl_trigger_launch_completion();
}

static inline void launch_group_sort(
    const int32_t* topk_ids,
    int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* expert_cursor,
    int32_t* sorted_job_ids,
    int32_t* active_experts,
    int32_t* num_active_experts,
    int4* tile_descs,
    int32_t* tile_meta,
    int total_jobs,
    int num_experts,
    bool use_pdl,
    cudaStream_t stream) {
    if (num_experts <= SORT_SMEM_MAX_EXPERTS) {
        nvfp4_launch_pdl(
            group_sort_single_cta_kernel, dim3(1), dim3(256), 0, stream, use_pdl,
            topk_ids, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            tile_descs, tile_meta, total_jobs, num_experts);
    } else {
        const int exp_blocks = (num_experts + 255) / 256;
        const int job_blocks = (total_jobs + 255) / 256;
        group_sort_zero_global_kernel<<<exp_blocks, 256, 0, stream>>>(
            expert_counts, num_experts);
        group_sort_count_global_kernel<<<job_blocks, 256, 0, stream>>>(
            topk_ids, expert_counts, total_jobs, num_experts);
        group_sort_prefix_global_kernel<<<1, 1, 0, stream>>>(
            expert_counts, expert_offsets, expert_cursor, active_experts, num_active_experts,
            tile_descs, tile_meta, num_experts);
        nvfp4_launch_pdl(
            group_sort_scatter_global_kernel, dim3(static_cast<unsigned int>(job_blocks)),
            dim3(256), 0, stream, use_pdl,
            topk_ids, expert_cursor, sorted_job_ids, total_jobs, num_experts);
    }
}

// ---------------------------------------------------------------------------
// Cooperative bank-conflict-free BF16 SMEM x tile loaders (TC_TILE_M=32)
// ---------------------------------------------------------------------------

// Compact BF16 SMEM loader for Swap-AB m16n8k16 grouped kernels (indirect row ids).
// Stages rows_to_stage (8, 16, 24, or 32) tokens x TC_K_TILE (128) BF16 elems into sh_x[32][68].
// 4 warps cooperate: each warp loads 1 token per pass (32 lanes * 4 elems = 128 elems).
__device__ __forceinline__ void load_x_tile_bf16_smem(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sh_row_ids,
    int n_tile,
    int rows_to_stage,
    int k_base,
    int k_dim,
    int dtype_code,
    bool k_aligned4,
    uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int warp_id,
    int lane) {
    const int col = k_base + (lane << 2);
    for (int t = warp_id; t < rows_to_stage; t += MOE_WARPS) {
        uint2 packed = make_uint2(0u, 0u);
        if (t < n_tile && col < k_dim) {
            const int64_t row_off = static_cast<int64_t>(sh_row_ids[t]) * k_dim;
            if (col + 4 <= k_dim) {
                if (k_aligned4) {
                    packed = load_typed_bf16x4(x_ptr, row_off + col, dtype_code);
                } else {
                    const float v0 = load_typed_f32(x_ptr, row_off + col + 0, dtype_code);
                    const float v1 = load_typed_f32(x_ptr, row_off + col + 1, dtype_code);
                    const float v2 = load_typed_f32(x_ptr, row_off + col + 2, dtype_code);
                    const float v3 = load_typed_f32(x_ptr, row_off + col + 3, dtype_code);
                    packed = make_uint2(
                        pack_f32x2_to_bf16x2(v0, v1),
                        pack_f32x2_to_bf16x2(v2, v3));
                }
            } else {
                const float v0 = load_typed_f32(x_ptr, row_off + col + 0, dtype_code);
                const float v1 = (col + 1 < k_dim)
                    ? load_typed_f32(x_ptr, row_off + col + 1, dtype_code) : 0.0f;
                const float v2 = (col + 2 < k_dim)
                    ? load_typed_f32(x_ptr, row_off + col + 2, dtype_code) : 0.0f;
                packed = make_uint2(
                    pack_f32x2_to_bf16x2(v0, v1),
                    pack_f32x2_to_bf16x2(v2, 0.0f));
            }
        }
        *reinterpret_cast<uint2*>(&sh_x[t][lane << 1]) = packed;
    }
}

// Contiguous sorted-row BF16 SMEM loader for down_grouped_tc reading sorted mid[j_base + t].
__device__ __forceinline__ void load_x_seq_tile_bf16_smem(
    const uint16_t* __restrict__ mid_ptr,
    int j_base,
    int n_tile,
    int rows_to_stage,
    int k_base,
    int k_dim,
    bool k_aligned4,
    uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int warp_id,
    int lane) {
    const int col = k_base + (lane << 2);
    for (int t = warp_id; t < rows_to_stage; t += MOE_WARPS) {
        uint2 packed = make_uint2(0u, 0u);
        if (t < n_tile && col < k_dim) {
            const int64_t row_off = static_cast<int64_t>(j_base + t) * k_dim;
            if (col + 4 <= k_dim) {
                if (k_aligned4) {
                    packed = *reinterpret_cast<const uint2*>(mid_ptr + row_off + col);
                } else {
                    const uint32_t b0 = static_cast<uint32_t>(mid_ptr[row_off + col + 0]);
                    const uint32_t b1 = static_cast<uint32_t>(mid_ptr[row_off + col + 1]);
                    const uint32_t b2 = static_cast<uint32_t>(mid_ptr[row_off + col + 2]);
                    const uint32_t b3 = static_cast<uint32_t>(mid_ptr[row_off + col + 3]);
                    packed = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                }
            } else {
                const uint32_t b0 = static_cast<uint32_t>(mid_ptr[row_off + col + 0]);
                const uint32_t b1 = (col + 1 < k_dim)
                    ? static_cast<uint32_t>(mid_ptr[row_off + col + 1]) : 0u;
                const uint32_t b2 = (col + 2 < k_dim)
                    ? static_cast<uint32_t>(mid_ptr[row_off + col + 2]) : 0u;
                packed = make_uint2(b0 | (b1 << 16), b2);
            }
        }
        *reinterpret_cast<uint2*>(&sh_x[t][lane << 1]) = packed;
    }
}

// Asynchronous 16-byte cp.async.ca BF16 SMEM loader (indirect row ids, aligned K % 128 == 0).
__device__ __forceinline__ void load_x_tile_bf16_smem_async(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sh_row_ids,
    int n_tile,
    int rows_to_stage,
    int k_base,
    int k_dim,
    uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int tid) {
    const uint16_t* __restrict__ x_bf16 = reinterpret_cast<const uint16_t*>(x_ptr);
    const int r_sub = tid >> 4;
    const int c16 = tid & 15;
    const int col = k_base + (c16 << 3);
    for (int t = r_sub; t < rows_to_stage; t += 8) {
        const bool valid = (t < n_tile);
        const int64_t off = valid
            ? (static_cast<int64_t>(sh_row_ids[t]) * k_dim + col)
            : 0;
        cp_async_ca_16b_zfill(&sh_x[t][c16 << 2], x_bf16 + off, valid);
    }
    cp_async_commit();
}

// Asynchronous 16-byte cp.async.ca BF16 SMEM loader (contiguous sorted mid, aligned K % 128 == 0).
__device__ __forceinline__ void load_x_seq_tile_bf16_smem_async(
    const uint16_t* __restrict__ mid_ptr,
    int j_base,
    int n_tile,
    int rows_to_stage,
    int k_base,
    int k_dim,
    uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int tid) {
    const int r_sub = tid >> 4;
    const int c16 = tid & 15;
    const int col = k_base + (c16 << 3);
    for (int t = r_sub; t < rows_to_stage; t += 8) {
        const bool valid = (t < n_tile);
        const int64_t off = valid
            ? (static_cast<int64_t>(j_base + t) * k_dim + col)
            : 0;
        cp_async_ca_16b_zfill(&sh_x[t][c16 << 2], mid_ptr + off, valid);
    }
    cp_async_commit();
}

// ---------------------------------------------------------------------------
// NVFP4 inner dot-product primitives and zero-idle-lane M == 1 tile helpers
// ---------------------------------------------------------------------------

// Dot product of 4 FP4 E2M1 weights packed in low 16 bits against 1 float4.
__device__ __forceinline__ float dot4_e2m1_f4(uint32_t w_u16, float4 x0) {
#if MATE_NVFP4_HAS_PTX_E2M1
    uint32_t h0_bits, h1_bits;
    const uint16_t w16 = static_cast<uint16_t>(w_u16 & 0xFFFFu);
    asm(
        "{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "mov.b16 {b0, b1}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "}\n"
        : "=r"(h0_bits), "=r"(h1_bits)
        : "h"(w16));
    const uint32_t bf0 = f16x2_exact_to_bf16x2_swar(h0_bits);
    const uint32_t bf1 = f16x2_exact_to_bf16x2_swar(h1_bits);
    float acc = __uint_as_float(bf0 << 16) * x0.x;
    acc = fmaf(__uint_as_float(bf0 & 0xFFFF0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(bf1 << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(bf1 & 0xFFFF0000u), x0.w, acc);
    return acc;
#else
    float acc = e2m1_nibble_to_f32(w_u16 & 0xFu) * x0.x;
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 4) & 0xFu), x0.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 8) & 0xFu), x0.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 12) & 0xFu), x0.w, acc);
    return acc;
#endif
}

// Dot product of 8 FP4 E2M1 weights packed in 1 uint32 (low nibble = even col)
// against 2 float4s (8 elements of x).
__device__ __forceinline__ float dot8_e2m1_f4(uint32_t w_u32, float4 x0, float4 x1) {
#if MATE_NVFP4_HAS_PTX_E2M1
    uint32_t h0_bits, h1_bits, h2_bits, h3_bits;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0_bits), "=r"(h1_bits), "=r"(h2_bits), "=r"(h3_bits)
        : "r"(w_u32));
    const uint32_t bf0 = f16x2_exact_to_bf16x2_swar(h0_bits);
    const uint32_t bf1 = f16x2_exact_to_bf16x2_swar(h1_bits);
    const uint32_t bf2 = f16x2_exact_to_bf16x2_swar(h2_bits);
    const uint32_t bf3 = f16x2_exact_to_bf16x2_swar(h3_bits);
    float acc = __uint_as_float(bf0 << 16) * x0.x;
    acc = fmaf(__uint_as_float(bf0 & 0xFFFF0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(bf1 << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(bf1 & 0xFFFF0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(bf2 << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(bf2 & 0xFFFF0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(bf3 << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(bf3 & 0xFFFF0000u), x1.w, acc);
    return acc;
#else
    float acc = e2m1_nibble_to_f32(w_u32 & 0xFu) * x0.x;
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 4) & 0xFu), x0.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 8) & 0xFu), x0.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 12) & 0xFu), x0.w, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 16) & 0xFu), x1.x, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 20) & 0xFu), x1.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 24) & 0xFu), x1.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 28) & 0xFu), x1.w, acc);
    return acc;
#endif
}

// Issue non-blocking coalesced 64B weight load (16 lanes x uint32_t) and 8B scale load
// (4 lanes x uint16_t) for an aligned 128-element NVFP4 tail.
__device__ __forceinline__ void issue_nvfp4_tail128_raw(
    const uint8_t* __restrict__ w_tail_ptr,
    const uint8_t* __restrict__ s_tail_ptr,
    int lane,
    uint32_t& w_raw,
    uint16_t& s_raw) {
    w_raw = (lane < 16) ? ldg_weight_u32(w_tail_ptr + (lane << 2)) : 0u;
    s_raw = (lane < 4) ? ldg_u16(s_tail_ptr + (lane << 1)) : 0u;
}

// Distribute raw coalesced tail128 loads across all 32 lanes via warp shuffles,
// preserving exact per-lane weight/scale mapping identical to scalar u16/u8 loads.
__device__ __forceinline__ void finish_nvfp4_tail128(
    uint32_t w_raw,
    uint16_t s_raw,
    int lane,
    uint32_t& vw_tail,
    float& sc_tail) {
    const uint32_t w_pair = __shfl_sync(0xFFFFFFFFu, w_raw, lane >> 1);
    vw_tail = (lane & 1) ? (w_pair >> 16) : (w_pair & 0xFFFFu);
    const float2 sc_pair = (lane < 4)
        ? fp8x2_to_f32x2(static_cast<uint32_t>(s_raw))
        : make_float2(0.0f, 0.0f);
    const float sc_lo = __shfl_sync(0xFFFFFFFFu, sc_pair.x, lane >> 3);
    const float sc_hi = __shfl_sync(0xFFFFFFFFu, sc_pair.y, lane >> 3);
    sc_tail = (lane & 4) ? sc_hi : sc_lo;
}

// Zero-SMEM L1-direct NVFP4 dual (gate + up) single-token dot product.
// Used by M == 1 gate_up_m1 fallback and M = 2..8 gate_up_grouped (n_tile == 1).
// Uses non-blocking raw weight/scale prefetch (2x unrolled for H=2304) and coalesced tail128.
template <bool ALIGNED_32>
__device__ __forceinline__ void nvfp4_m1_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const void* __restrict__ x_ptr,
    int64_t row_off,
    int hidden_size,
    int x_dtype_code,
    int lane,
    float& acc_g,
    float& acc_u) {
    if constexpr (ALIGNED_32) {
        if (hidden_size == 2304) {
            // H=2304 fast path: issue 2x unrolled Chunk 0 + Chunk 1 raw uint4 weight & scale
            // loads simultaneously (2 KB/warp in flight), then overlap Tail 256 loads.
            const int col0 = lane * 32;
            const int bo0 = col0 >> 1;
            const int so0 = col0 >> 4;
            const int bo1 = (1024 + col0) >> 1;
            const int so1 = (1024 + col0) >> 4;
            const int tcol = 2048 + lane * 8;

            const uint4 vg0 = ldg_weight_u4(wg_row + bo0);
            const uint4 vu0 = ldg_weight_u4(wu_row + bo0);
            const uint16_t sg0_raw = ldg_u16(sg_row + so0);
            const uint16_t su0_raw = ldg_u16(su_row + so0);

            const uint4 vg1 = ldg_weight_u4(wg_row + bo1);
            const uint4 vu1 = ldg_weight_u4(wu_row + bo1);
            const uint16_t sg1_raw = ldg_u16(sg_row + so1);
            const uint16_t su1_raw = ldg_u16(su_row + so1);

            const uint32_t vg_t = ldg_weight_u32(wg_row + (tcol >> 1));
            const uint32_t vu_t = ldg_weight_u32(wu_row + (tcol >> 1));
            const uint8_t sg_t_raw = ldg_u8(sg_row + (tcol >> 4));
            const uint8_t su_t_raw = ldg_u8(su_row + (tcol >> 4));

            // Chunk 0: [0..1024)
            {
                const float2 sg0 = fp8x2_to_f32x2(static_cast<uint32_t>(sg0_raw));
                const float2 su0 = fp8x2_to_f32x2(static_cast<uint32_t>(su0_raw));
                const int64_t x_col = row_off + col0;
                {
                    const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                    const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                    const float dg0a = dot8_e2m1_f4(vg0.x, x0, x1);
                    const float du0a = dot8_e2m1_f4(vu0.x, x0, x1);
                    const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                    const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                    acc_g = fmaf(dg0a + dot8_e2m1_f4(vg0.y, x2, x3), sg0.x, acc_g);
                    acc_u = fmaf(du0a + dot8_e2m1_f4(vu0.y, x2, x3), su0.x, acc_u);
                }
                {
                    const float4 x4 = load_typed_f4(x_ptr, x_col + 16, x_dtype_code);
                    const float4 x5 = load_typed_f4(x_ptr, x_col + 20, x_dtype_code);
                    const float dg1a = dot8_e2m1_f4(vg0.z, x4, x5);
                    const float du1a = dot8_e2m1_f4(vu0.z, x4, x5);
                    const float4 x6 = load_typed_f4(x_ptr, x_col + 24, x_dtype_code);
                    const float4 x7 = load_typed_f4(x_ptr, x_col + 28, x_dtype_code);
                    acc_g = fmaf(dg1a + dot8_e2m1_f4(vg0.w, x6, x7), sg0.y, acc_g);
                    acc_u = fmaf(du1a + dot8_e2m1_f4(vu0.w, x6, x7), su0.y, acc_u);
                }
            }
            // Chunk 1: [1024..2048)
            {
                const float2 sg1 = fp8x2_to_f32x2(static_cast<uint32_t>(sg1_raw));
                const float2 su1 = fp8x2_to_f32x2(static_cast<uint32_t>(su1_raw));
                const int64_t x_col = row_off + 1024 + col0;
                {
                    const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                    const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                    const float dg0a = dot8_e2m1_f4(vg1.x, x0, x1);
                    const float du0a = dot8_e2m1_f4(vu1.x, x0, x1);
                    const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                    const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                    acc_g = fmaf(dg0a + dot8_e2m1_f4(vg1.y, x2, x3), sg1.x, acc_g);
                    acc_u = fmaf(du0a + dot8_e2m1_f4(vu1.y, x2, x3), su1.x, acc_u);
                }
                {
                    const float4 x4 = load_typed_f4(x_ptr, x_col + 16, x_dtype_code);
                    const float4 x5 = load_typed_f4(x_ptr, x_col + 20, x_dtype_code);
                    const float dg1a = dot8_e2m1_f4(vg1.z, x4, x5);
                    const float du1a = dot8_e2m1_f4(vu1.z, x4, x5);
                    const float4 x6 = load_typed_f4(x_ptr, x_col + 24, x_dtype_code);
                    const float4 x7 = load_typed_f4(x_ptr, x_col + 28, x_dtype_code);
                    acc_g = fmaf(dg1a + dot8_e2m1_f4(vg1.w, x6, x7), sg1.y, acc_g);
                    acc_u = fmaf(du1a + dot8_e2m1_f4(vu1.w, x6, x7), su1.y, acc_u);
                }
            }
            // Tail 256: [2048..2304)
            {
                const float sg_t = fp8_e4m3fn_to_f32(sg_t_raw);
                const float su_t = fp8_e4m3fn_to_f32(su_t_raw);
                const int64_t x_col = row_off + tcol;
                const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                acc_g = fmaf(dot8_e2m1_f4(vg_t, x0, x1), sg_t, acc_g);
                acc_u = fmaf(dot8_e2m1_f4(vu_t, x0, x1), su_t, acc_u);
            }
            return;
        }
    }

    const int n_full = hidden_size >> 10;
    int rel = n_full << 10;
    if (n_full > 0) {
        auto load_chunk_raw = [&](int c_idx, uint4& vg, uint4& vu,
                                  uint16_t& sg_raw, uint16_t& su_raw) {
            const int col0 = (c_idx << 10) + lane * 32;
            const int byte_off = col0 >> 1;
            const int sc_off = col0 >> 4;
            if constexpr (ALIGNED_32) {
                vg = ldg_weight_u4(wg_row + byte_off);
                vu = ldg_weight_u4(wu_row + byte_off);
                sg_raw = ldg_u16(sg_row + sc_off);
                su_raw = ldg_u16(su_row + sc_off);
            } else {
                const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
                const uint2 vg_hi = ldg_weight_u2(wg_row + byte_off + 8);
                const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
                const uint2 vu_hi = ldg_weight_u2(wu_row + byte_off + 8);
                vg = make_uint4(vg_lo.x, vg_lo.y, vg_hi.x, vg_hi.y);
                vu = make_uint4(vu_lo.x, vu_lo.y, vu_hi.x, vu_hi.y);
                sg_raw = static_cast<uint16_t>(
                    static_cast<uint32_t>(ldg_u8(sg_row + sc_off)) |
                    (static_cast<uint32_t>(ldg_u8(sg_row + sc_off + 1)) << 8));
                su_raw = static_cast<uint16_t>(
                    static_cast<uint32_t>(ldg_u8(su_row + sc_off)) |
                    (static_cast<uint32_t>(ldg_u8(su_row + sc_off + 1)) << 8));
            }
        };

        const bool has_tail256 = ((hidden_size - rel) == 256);
        uint32_t vg_tail = 0u, vu_tail = 0u;
        uint8_t sg_tail_raw = 0u, su_tail_raw = 0u;

        uint4 vg_cur, vu_cur;
        uint16_t sg_raw_cur = 0u, su_raw_cur = 0u;
        load_chunk_raw(0, vg_cur, vu_cur, sg_raw_cur, su_raw_cur);

        for (int c = 0; c < n_full; ++c) {
            uint4 vg_nxt, vu_nxt;
            uint16_t sg_raw_nxt = 0u, su_raw_nxt = 0u;
            if (c + 1 < n_full) {
                load_chunk_raw(c + 1, vg_nxt, vu_nxt, sg_raw_nxt, su_raw_nxt);
            } else if (has_tail256) {
                const int tcol = rel + lane * 8;
                vg_tail = ldg_weight_u32(wg_row + (tcol >> 1));
                vu_tail = ldg_weight_u32(wu_row + (tcol >> 1));
                sg_tail_raw = ldg_u8(sg_row + (tcol >> 4));
                su_tail_raw = ldg_u8(su_row + (tcol >> 4));
            }

            const float2 sg_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sg_raw_cur));
            const float2 su_pair = fp8x2_to_f32x2(static_cast<uint32_t>(su_raw_cur));
            const int64_t x_col = row_off + (c << 10) + lane * 32;
            {
                const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                const float dg0a = dot8_e2m1_f4(vg_cur.x, x0, x1);
                const float du0a = dot8_e2m1_f4(vu_cur.x, x0, x1);
                const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                acc_g = fmaf(dg0a + dot8_e2m1_f4(vg_cur.y, x2, x3), sg_pair.x, acc_g);
                acc_u = fmaf(du0a + dot8_e2m1_f4(vu_cur.y, x2, x3), su_pair.x, acc_u);
            }
            {
                const float4 x4 = load_typed_f4(x_ptr, x_col + 16, x_dtype_code);
                const float4 x5 = load_typed_f4(x_ptr, x_col + 20, x_dtype_code);
                const float dg1a = dot8_e2m1_f4(vg_cur.z, x4, x5);
                const float du1a = dot8_e2m1_f4(vu_cur.z, x4, x5);
                const float4 x6 = load_typed_f4(x_ptr, x_col + 24, x_dtype_code);
                const float4 x7 = load_typed_f4(x_ptr, x_col + 28, x_dtype_code);
                acc_g = fmaf(dg1a + dot8_e2m1_f4(vg_cur.w, x6, x7), sg_pair.y, acc_g);
                acc_u = fmaf(du1a + dot8_e2m1_f4(vu_cur.w, x6, x7), su_pair.y, acc_u);
            }

            if (c + 1 < n_full) {
                vg_cur = vg_nxt;
                vu_cur = vu_nxt;
                sg_raw_cur = sg_raw_nxt;
                su_raw_cur = su_raw_nxt;
            }
        }

        if (has_tail256) {
            const float sg_tail = fp8_e4m3fn_to_f32(sg_tail_raw);
            const float su_tail = fp8_e4m3fn_to_f32(su_tail_raw);
            const int64_t x_col = row_off + rel + lane * 8;
            const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
            const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
            acc_g = fmaf(dot8_e2m1_f4(vg_tail, x0, x1), sg_tail, acc_g);
            acc_u = fmaf(dot8_e2m1_f4(vu_tail, x0, x1), su_tail, acc_u);
            return;
        }
    }

    if (rel >= hidden_size) {
        return;
    }

    if (hidden_size - rel >= 512) {
        const int col = rel + lane * 16;
        const uint2 vg = ldg_weight_u2(wg_row + (col >> 1));
        const uint2 vu = ldg_weight_u2(wu_row + (col >> 1));
        const uint8_t sg_raw = ldg_u8(sg_row + (col >> 4));
        const uint8_t su_raw = ldg_u8(su_row + (col >> 4));
        const int64_t x_col = row_off + col;
        const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
        const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
        const float dg0a = dot8_e2m1_f4(vg.x, x0, x1);
        const float du0a = dot8_e2m1_f4(vu.x, x0, x1);
        const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
        const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
        acc_g = fmaf(dg0a + dot8_e2m1_f4(vg.y, x2, x3), fp8_e4m3fn_to_f32(sg_raw), acc_g);
        acc_u = fmaf(du0a + dot8_e2m1_f4(vu.y, x2, x3), fp8_e4m3fn_to_f32(su_raw), acc_u);
        rel += 512;
    }
    if (hidden_size - rel >= 256) {
        const int col = rel + lane * 8;
        const uint32_t vg = ldg_weight_u32(wg_row + (col >> 1));
        const uint32_t vu = ldg_weight_u32(wu_row + (col >> 1));
        const uint8_t sg_raw = ldg_u8(sg_row + (col >> 4));
        const uint8_t su_raw = ldg_u8(su_row + (col >> 4));
        const int64_t x_col = row_off + col;
        const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
        const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
        acc_g = fmaf(dot8_e2m1_f4(vg, x0, x1), fp8_e4m3fn_to_f32(sg_raw), acc_g);
        acc_u = fmaf(dot8_e2m1_f4(vu, x0, x1), fp8_e4m3fn_to_f32(su_raw), acc_u);
        rel += 256;
    }
    if (hidden_size - rel >= 128) {
        const int col = rel + lane * 4;
        uint32_t vg, vu;
        float sg, su;
        if constexpr (ALIGNED_32) {
            uint32_t wg_raw, wu_raw;
            uint16_t sg_raw, su_raw;
            issue_nvfp4_tail128_raw(wg_row + (rel >> 1), sg_row + (rel >> 4), lane, wg_raw, sg_raw);
            issue_nvfp4_tail128_raw(wu_row + (rel >> 1), su_row + (rel >> 4), lane, wu_raw, su_raw);
            finish_nvfp4_tail128(wg_raw, sg_raw, lane, vg, sg);
            finish_nvfp4_tail128(wu_raw, su_raw, lane, vu, su);
        } else {
            vg = static_cast<uint32_t>(ldg_weight_u16(wg_row + (col >> 1)));
            vu = static_cast<uint32_t>(ldg_weight_u16(wu_row + (col >> 1)));
            sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
            su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        }
        const float4 x0 = load_typed_f4(x_ptr, row_off + col, x_dtype_code);
        acc_g = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g);
        acc_u = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u);
        rel += 128;
    }
    if (rel < hidden_size) {
        const int col = rel + lane * 4;
        if (col < hidden_size) {
            const uint32_t vg = static_cast<uint32_t>(ldg_weight_u16(wg_row + (col >> 1)));
            const uint32_t vu = static_cast<uint32_t>(ldg_weight_u16(wu_row + (col >> 1)));
            const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
            const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
            const float4 x0 = load_typed_f4(x_ptr, row_off + col, x_dtype_code);
            acc_g = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g);
            acc_u = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u);
        }
    }
}

// Zero-SMEM L1-direct NVFP4 single-row dot product (for down projection fallback).
// Uses non-blocking raw weight/scale loads and coalesced 64B tail128.
template <bool ALIGNED_32>
__device__ __forceinline__ float nvfp4_m1_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float* __restrict__ mid_row,
    int inter_size,
    int lane) {
    float acc = 0.0f;
    const int n_full = inter_size >> 10;
    int rel = n_full << 10;

    if constexpr (ALIGNED_32) {
        if (n_full == 1 && (inter_size - rel) == 128) {
            const int col0 = lane * 32;
            const int byte_off = col0 >> 1;
            const int sc_off = col0 >> 4;
            const int tail_col = 1024 + lane * 4;

            const uint4 vw = ldg_weight_u4(w_row + byte_off);
            const uint16_t sc_raw = ldg_u16(s_row + sc_off);
            uint32_t wt_raw;
            uint16_t st_raw;
            issue_nvfp4_tail128_raw(w_row + 512, s_row + 64, lane, wt_raw, st_raw);

            const float2 sc_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sc_raw));
            {
                const float4 m0 = ldg_f4(mid_row + col0 + 0);
                const float4 m1 = ldg_f4(mid_row + col0 + 4);
                const float d0a = dot8_e2m1_f4(vw.x, m0, m1);
                const float4 m2 = ldg_f4(mid_row + col0 + 8);
                const float4 m3 = ldg_f4(mid_row + col0 + 12);
                acc = fmaf(d0a + dot8_e2m1_f4(vw.y, m2, m3), sc_pair.x, acc);
            }
            {
                const float4 m4 = ldg_f4(mid_row + col0 + 16);
                const float4 m5 = ldg_f4(mid_row + col0 + 20);
                const float d1a = dot8_e2m1_f4(vw.z, m4, m5);
                const float4 m6 = ldg_f4(mid_row + col0 + 24);
                const float4 m7 = ldg_f4(mid_row + col0 + 28);
                acc = fmaf(d1a + dot8_e2m1_f4(vw.w, m6, m7), sc_pair.y, acc);
            }
            uint32_t vw_tail;
            float sc_tail;
            finish_nvfp4_tail128(wt_raw, st_raw, lane, vw_tail, sc_tail);
            acc = fmaf(dot4_e2m1_f4(vw_tail, ldg_f4(mid_row + tail_col)), sc_tail, acc);
            return acc;
        }
    }

    for (int c = 0; c < n_full; ++c) {
        const int col0 = (c << 10) + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;

        uint4 vw;
        uint16_t sc_raw;
        if constexpr (ALIGNED_32) {
            vw = ldg_weight_u4(w_row + byte_off);
            sc_raw = ldg_u16(s_row + sc_off);
        } else {
            const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
            const uint2 vw_hi = ldg_weight_u2(w_row + byte_off + 8);
            vw = make_uint4(vw_lo.x, vw_lo.y, vw_hi.x, vw_hi.y);
            sc_raw = static_cast<uint16_t>(
                static_cast<uint32_t>(ldg_u8(s_row + sc_off)) |
                (static_cast<uint32_t>(ldg_u8(s_row + sc_off + 1)) << 8));
        }
        const float2 sc_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sc_raw));
        {
            const float4 m0 = ldg_f4(mid_row + col0 + 0);
            const float4 m1 = ldg_f4(mid_row + col0 + 4);
            const float d0a = dot8_e2m1_f4(vw.x, m0, m1);
            const float4 m2 = ldg_f4(mid_row + col0 + 8);
            const float4 m3 = ldg_f4(mid_row + col0 + 12);
            acc = fmaf(d0a + dot8_e2m1_f4(vw.y, m2, m3), sc_pair.x, acc);
        }
        {
            const float4 m4 = ldg_f4(mid_row + col0 + 16);
            const float4 m5 = ldg_f4(mid_row + col0 + 20);
            const float d1a = dot8_e2m1_f4(vw.z, m4, m5);
            const float4 m6 = ldg_f4(mid_row + col0 + 24);
            const float4 m7 = ldg_f4(mid_row + col0 + 28);
            acc = fmaf(d1a + dot8_e2m1_f4(vw.w, m6, m7), sc_pair.y, acc);
        }
    }

    if (rel >= inter_size) {
        return acc;
    }

    if (inter_size - rel >= 512) {
        const int col = rel + lane * 16;
        const uint2 vw = ldg_weight_u2(w_row + (col >> 1));
        const uint8_t sc_raw = ldg_u8(s_row + (col >> 4));
        const float4 m0 = ldg_f4(mid_row + col + 0);
        const float4 m1 = ldg_f4(mid_row + col + 4);
        const float d0a = dot8_e2m1_f4(vw.x, m0, m1);
        const float4 m2 = ldg_f4(mid_row + col + 8);
        const float4 m3 = ldg_f4(mid_row + col + 12);
        acc = fmaf(d0a + dot8_e2m1_f4(vw.y, m2, m3), fp8_e4m3fn_to_f32(sc_raw), acc);
        rel += 512;
    }
    if (inter_size - rel >= 256) {
        const int col = rel + lane * 8;
        const uint32_t vw = ldg_weight_u32(w_row + (col >> 1));
        const uint8_t sc_raw = ldg_u8(s_row + (col >> 4));
        const float4 m0 = ldg_f4(mid_row + col + 0);
        const float4 m1 = ldg_f4(mid_row + col + 4);
        acc = fmaf(dot8_e2m1_f4(vw, m0, m1), fp8_e4m3fn_to_f32(sc_raw), acc);
        rel += 256;
    }
    if (inter_size - rel >= 128) {
        const int col = rel + lane * 4;
        uint32_t vw;
        float sc;
        if constexpr (ALIGNED_32) {
            uint32_t wt_raw;
            uint16_t st_raw;
            issue_nvfp4_tail128_raw(w_row + (rel >> 1), s_row + (rel >> 4), lane, wt_raw, st_raw);
            finish_nvfp4_tail128(wt_raw, st_raw, lane, vw, sc);
        } else {
            vw = static_cast<uint32_t>(ldg_weight_u16(w_row + (col >> 1)));
            sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        }
        acc = fmaf(dot4_e2m1_f4(vw, ldg_f4(mid_row + col)), sc, acc);
        rel += 128;
    }
    if (rel < inter_size) {
        const int col = rel + lane * 4;
        if (col < inter_size) {
            const uint32_t vw = static_cast<uint32_t>(ldg_weight_u16(w_row + (col >> 1)));
            const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
            acc = fmaf(dot4_e2m1_f4(vw, ldg_f4(mid_row + col)), sc, acc);
        }
    }
    return acc;
}

// XOR-swizzled float4 index within K_TILE_F4 (256 float4s = 4096B/token).
// Bijection on [0..255] with zero SMEM bank conflicts across 1024/512/256/128 strides.
__device__ __forceinline__ int sh_x_swz_f4(int f4_idx) {
    return f4_idx ^ ((f4_idx >> 3) & 7);
}

// XOR-swizzled uint2 index within K_TILE_F4 (256 uint2s = 2048B/token for BF16/FP16).
// Bijection on [0..255] with zero SMEM bank conflicts across 1024/512/256/128 strides.
__device__ __forceinline__ int sh_x_swz_u2(int f4_idx) {
    return f4_idx ^ ((f4_idx >> 4) & 15);
}

// Cooperatively stage n_tile tokens x tile_k (<= K_TILE, multiple of 4) into swizzled float4 SMEM.
template <int CTA_THREADS = NVFP4_SMALL_M_GU_THREADS>
__device__ __forceinline__ void load_x_tile_swz_smem(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sh_toks,
    int n_tile,
    int k_base,
    int tile_k,
    int hidden_size,
    int x_dtype_code,
    float4* __restrict__ sh_x_flat,
    int tid) {
    if (tile_k == K_TILE) {
        const int total_f4 = n_tile << 8;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx >> 8;
            const int f4_i = idx & 255;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_flat[t * K_TILE_F4 + sh_x_swz_f4(f4_i)] =
                load_typed_f4(x_ptr, x_col, x_dtype_code);
        }
    } else if (tile_k == 256) {
        const int total_f4 = n_tile << 6;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx >> 6;
            const int f4_i = idx & 63;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_flat[t * K_TILE_F4 + sh_x_swz_f4(f4_i)] =
                load_typed_f4(x_ptr, x_col, x_dtype_code);
        }
    } else {
        const int n_f4 = tile_k >> 2;
        const int total_f4 = n_tile * n_f4;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx / n_f4;
            const int f4_i = idx - t * n_f4;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_flat[t * K_TILE_F4 + sh_x_swz_f4(f4_i)] =
                load_typed_f4(x_ptr, x_col, x_dtype_code);
        }
    }
}

// Cooperatively stage n_tile BF16/FP16 tokens x tile_k into compact 2KB/token swizzled uint2 SMEM.
template <int CTA_THREADS = NVFP4_SMALL_M_GU_THREADS>
__device__ __forceinline__ void load_x_tile_swz_u2_smem(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sh_toks,
    int n_tile,
    int k_base,
    int tile_k,
    int hidden_size,
    uint2* __restrict__ sh_x_u2,
    int tid) {
    const uint16_t* __restrict__ x_u16 = reinterpret_cast<const uint16_t*>(x_ptr);
    if (tile_k == K_TILE) {
        const int total_f4 = n_tile << 8;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx >> 8;
            const int f4_i = idx & 255;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_u2[t * K_TILE_F4 + sh_x_swz_u2(f4_i)] = ldg_u2(x_u16 + x_col);
        }
    } else if (tile_k == 256) {
        const int total_f4 = n_tile << 6;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx >> 6;
            const int f4_i = idx & 63;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_u2[t * K_TILE_F4 + sh_x_swz_u2(f4_i)] = ldg_u2(x_u16 + x_col);
        }
    } else {
        const int n_f4 = tile_k >> 2;
        const int total_f4 = n_tile * n_f4;
        for (int idx = tid; idx < total_f4; idx += CTA_THREADS) {
            const int t = idx / n_f4;
            const int f4_i = idx - t * n_f4;
            const int64_t x_col =
                static_cast<int64_t>(sh_toks[t]) * hidden_size + k_base + (f4_i << 2);
            sh_x_u2[t * K_TILE_F4 + sh_x_swz_u2(f4_i)] = ldg_u2(x_u16 + x_col);
        }
    }
}

// Lean 1-row/warp NVFP4 dual (gate + up) multi-token dot over one swizzled SMEM K_TILE span.
// PACKED_16B=true reads compact 2KB/token uint2 BF16/FP16 SMEM; false reads 4KB/token float4 SMEM.
// Preserves the exact scale-after-16 accumulation order of nvfp4_m1_tile_dot_dual for
// bit-exact (max_diff == 0.0) parity with M == 1 across n_tile = 1..8.
template <int MAX_T, bool EXACT_N, bool ALIGNED_32, bool PACKED_16B = false>
__device__ __forceinline__ void nvfp4_grouped_smem_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const void* __restrict__ sh_x_raw,
    int k_base,
    int tile_k,
    int n_tile,
    int x_dtype_code,
    int lane,
    float acc_g[MAX_T],
    float acc_u[MAX_T]) {
    auto rd_x = [&](int t, int swz_idx) -> float4 {
        if constexpr (PACKED_16B) {
            const uint2* __restrict__ sh_u2 = reinterpret_cast<const uint2*>(sh_x_raw);
            const uint2 raw = sh_u2[t * K_TILE_F4 + swz_idx];
            return (x_dtype_code == 2) ? bf16x4_to_f4(raw) : fp16x4_to_f4(raw);
        } else {
            (void)x_dtype_code;
            const float4* __restrict__ sh_f4 = reinterpret_cast<const float4*>(sh_x_raw);
            return sh_f4[t * K_TILE_F4 + swz_idx];
        }
    };
    auto swz_idx_fn = [&](int f4_i) -> int {
        if constexpr (PACKED_16B) {
            return sh_x_swz_u2(f4_i);
        } else {
            return sh_x_swz_f4(f4_i);
        }
    };

    if (tile_k == K_TILE) {
        const int col0 = k_base + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int f4_base = lane << 3;

        uint4 vg, vu;
        uint16_t sg_raw, su_raw;
        if constexpr (ALIGNED_32) {
            vg = ldg_weight_u4(wg_row + byte_off);
            vu = ldg_weight_u4(wu_row + byte_off);
            sg_raw = ldg_u16(sg_row + sc_off);
            su_raw = ldg_u16(su_row + sc_off);
        } else {
            const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
            const uint2 vg_hi = ldg_weight_u2(wg_row + byte_off + 8);
            const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
            const uint2 vu_hi = ldg_weight_u2(wu_row + byte_off + 8);
            vg = make_uint4(vg_lo.x, vg_lo.y, vg_hi.x, vg_hi.y);
            vu = make_uint4(vu_lo.x, vu_lo.y, vu_hi.x, vu_hi.y);
            sg_raw = static_cast<uint16_t>(
                static_cast<uint32_t>(ldg_u8(sg_row + sc_off)) |
                (static_cast<uint32_t>(ldg_u8(sg_row + sc_off + 1)) << 8));
            su_raw = static_cast<uint16_t>(
                static_cast<uint32_t>(ldg_u8(su_row + sc_off)) |
                (static_cast<uint32_t>(ldg_u8(su_row + sc_off + 1)) << 8));
        }

        const int i0 = swz_idx_fn(f4_base + 0);
        const int i1 = swz_idx_fn(f4_base + 1);
        const int i2 = swz_idx_fn(f4_base + 2);
        const int i3 = swz_idx_fn(f4_base + 3);
        const int i4 = swz_idx_fn(f4_base + 4);
        const int i5 = swz_idx_fn(f4_base + 5);
        const int i6 = swz_idx_fn(f4_base + 6);
        const int i7 = swz_idx_fn(f4_base + 7);

        const float2 sg_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sg_raw));
        const float2 su_pair = fp8x2_to_f32x2(static_cast<uint32_t>(su_raw));

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                {
                    const float4 x0 = rd_x(t, i0);
                    const float4 x1 = rd_x(t, i1);
                    const float dg0a = dot8_e2m1_f4(vg.x, x0, x1);
                    const float du0a = dot8_e2m1_f4(vu.x, x0, x1);
                    const float4 x2 = rd_x(t, i2);
                    const float4 x3 = rd_x(t, i3);
                    acc_g[t] = fmaf(dg0a + dot8_e2m1_f4(vg.y, x2, x3), sg_pair.x, acc_g[t]);
                    acc_u[t] = fmaf(du0a + dot8_e2m1_f4(vu.y, x2, x3), su_pair.x, acc_u[t]);
                }
                {
                    const float4 x4 = rd_x(t, i4);
                    const float4 x5 = rd_x(t, i5);
                    const float dg1a = dot8_e2m1_f4(vg.z, x4, x5);
                    const float du1a = dot8_e2m1_f4(vu.z, x4, x5);
                    const float4 x6 = rd_x(t, i6);
                    const float4 x7 = rd_x(t, i7);
                    acc_g[t] = fmaf(dg1a + dot8_e2m1_f4(vg.w, x6, x7), sg_pair.y, acc_g[t]);
                    acc_u[t] = fmaf(du1a + dot8_e2m1_f4(vu.w, x6, x7), su_pair.y, acc_u[t]);
                }
            }
        }
        return;
    }

    int rel = 0;
    if (tile_k - rel >= 512) {
        const int rel_col = rel + lane * 16;
        const int col = k_base + rel_col;
        const uint2 vg = ldg_weight_u2(wg_row + (col >> 1));
        const uint2 vu = ldg_weight_u2(wu_row + (col >> 1));
        const uint8_t sg_raw = ldg_u8(sg_row + (col >> 4));
        const uint8_t su_raw = ldg_u8(su_row + (col >> 4));
        const int f4_0 = rel_col >> 2;
        const int i0 = swz_idx_fn(f4_0 + 0);
        const int i1 = swz_idx_fn(f4_0 + 1);
        const int i2 = swz_idx_fn(f4_0 + 2);
        const int i3 = swz_idx_fn(f4_0 + 3);
        const float sg = fp8_e4m3fn_to_f32(sg_raw);
        const float su = fp8_e4m3fn_to_f32(su_raw);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float4 x0 = rd_x(t, i0);
                const float4 x1 = rd_x(t, i1);
                const float dg0a = dot8_e2m1_f4(vg.x, x0, x1);
                const float du0a = dot8_e2m1_f4(vu.x, x0, x1);
                const float4 x2 = rd_x(t, i2);
                const float4 x3 = rd_x(t, i3);
                acc_g[t] = fmaf(dg0a + dot8_e2m1_f4(vg.y, x2, x3), sg, acc_g[t]);
                acc_u[t] = fmaf(du0a + dot8_e2m1_f4(vu.y, x2, x3), su, acc_u[t]);
            }
        }
        rel += 512;
    }
    if (tile_k - rel >= 256) {
        const int rel_col = rel + lane * 8;
        const int col = k_base + rel_col;
        const uint32_t vg = ldg_weight_u32(wg_row + (col >> 1));
        const uint32_t vu = ldg_weight_u32(wu_row + (col >> 1));
        const uint8_t sg_raw = ldg_u8(sg_row + (col >> 4));
        const uint8_t su_raw = ldg_u8(su_row + (col >> 4));
        const int f4_0 = rel_col >> 2;
        const int i0 = swz_idx_fn(f4_0 + 0);
        const int i1 = swz_idx_fn(f4_0 + 1);
        const float sg = fp8_e4m3fn_to_f32(sg_raw);
        const float su = fp8_e4m3fn_to_f32(su_raw);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float4 x0 = rd_x(t, i0);
                const float4 x1 = rd_x(t, i1);
                acc_g[t] = fmaf(dot8_e2m1_f4(vg, x0, x1), sg, acc_g[t]);
                acc_u[t] = fmaf(dot8_e2m1_f4(vu, x0, x1), su, acc_u[t]);
            }
        }
        rel += 256;
    }
    if (tile_k - rel >= 128) {
        const int rel_col = rel + lane * 4;
        const int col = k_base + rel_col;
        uint32_t vg, vu;
        float sg, su;
        if constexpr (ALIGNED_32) {
            const int abs_rel = k_base + rel;
            uint32_t wg_raw, wu_raw;
            uint16_t sg_raw, su_raw;
            issue_nvfp4_tail128_raw(
                wg_row + (abs_rel >> 1), sg_row + (abs_rel >> 4), lane, wg_raw, sg_raw);
            issue_nvfp4_tail128_raw(
                wu_row + (abs_rel >> 1), su_row + (abs_rel >> 4), lane, wu_raw, su_raw);
            finish_nvfp4_tail128(wg_raw, sg_raw, lane, vg, sg);
            finish_nvfp4_tail128(wu_raw, su_raw, lane, vu, su);
        } else {
            vg = static_cast<uint32_t>(ldg_weight_u16(wg_row + (col >> 1)));
            vu = static_cast<uint32_t>(ldg_weight_u16(wu_row + (col >> 1)));
            sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
            su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        }
        const int i0 = swz_idx_fn(rel_col >> 2);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float4 x0 = rd_x(t, i0);
                acc_g[t] = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g[t]);
                acc_u[t] = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u[t]);
            }
        }
        rel += 128;
    }
    if (rel < tile_k) {
        const int rel_col = rel + lane * 4;
        if (rel_col < tile_k) {
            const int col = k_base + rel_col;
            const uint32_t vg = static_cast<uint32_t>(ldg_weight_u16(wg_row + (col >> 1)));
            const uint32_t vu = static_cast<uint32_t>(ldg_weight_u16(wu_row + (col >> 1)));
            const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
            const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
            const int i0 = swz_idx_fn(rel_col >> 2);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float4 x0 = rd_x(t, i0);
                    acc_g[t] = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g[t]);
                    acc_u[t] = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u[t]);
                }
            }
        }
    }
}

// Multi-row (R rows/warp) NVFP4 single-row multi-token dot product for 2 <= M <= 8 (down projection).
// Loads mid_in once per token and dots against R consecutive rows in exact M == 1 order.
// Issues all raw weight/scale and coalesced 64B tail128 loads up front for F=1152 across all MAX_T.
template <int R, int MAX_T, bool EXACT_N, bool ALIGNED_32>
__device__ __forceinline__ void nvfp4_grouped_direct_dot_single(
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ s_row0,
    int64_t row_bytes,
    int64_t row_scales,
    int n_rows,
    const float* __restrict__ mid_in,
    int j_base,
    int n_tile,
    int inter_size,
    int lane,
    float acc[R][MAX_T]) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    const int n_full = inter_size >> 10;
    int rel = n_full << 10;

    if constexpr (ALIGNED_32) {
        if (n_full == 1 && (inter_size - rel) == 128) {
            // Common F=1152 path (all n_tile = 1..8): issue ALL raw weight + scale + coalesced
            // 64B tail128 loads for all R rows up front before decoding any scales or shuffling.
            const int col0 = lane * 32;
            const int byte_off = col0 >> 1;
            const int sc_off = col0 >> 4;
            const int tail_col = 1024 + lane * 4;

            uint4 vw[R];
            uint16_t sc_raw[R];
            uint32_t wt_raw[R];
            uint16_t st_raw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                const uint8_t* __restrict__ w_r = w_row0 + static_cast<int64_t>(rr) * row_bytes;
                const uint8_t* __restrict__ s_r = s_row0 + static_cast<int64_t>(rr) * row_scales;
                vw[r] = ldg_weight_u4(w_r + byte_off);
                sc_raw[r] = ldg_u16(s_r + sc_off);
                issue_nvfp4_tail128_raw(w_r + 512, s_r + 64, lane, wt_raw[r], st_raw[r]);
            }

            float s0[R];
            float s1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float2 sc_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sc_raw[r]));
                s0[r] = sc_pair.x;
                s1[r] = sc_pair.y;
            }

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * 1152;
                    {
                        const float4 m0 = ldg_f4(mid_row + col0 + 0);
                        const float4 m1 = ldg_f4(mid_row + col0 + 4);
                        float d0a[R];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            d0a[r] = dot8_e2m1_f4(vw[r].x, m0, m1);
                        }
                        const float4 m2 = ldg_f4(mid_row + col0 + 8);
                        const float4 m3 = ldg_f4(mid_row + col0 + 12);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            acc[r][t] = fmaf(
                                d0a[r] + dot8_e2m1_f4(vw[r].y, m2, m3), s0[r], acc[r][t]);
                        }
                    }
                    {
                        const float4 m4 = ldg_f4(mid_row + col0 + 16);
                        const float4 m5 = ldg_f4(mid_row + col0 + 20);
                        float d1a[R];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            d1a[r] = dot8_e2m1_f4(vw[r].z, m4, m5);
                        }
                        const float4 m6 = ldg_f4(mid_row + col0 + 24);
                        const float4 m7 = ldg_f4(mid_row + col0 + 28);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            acc[r][t] = fmaf(
                                d1a[r] + dot8_e2m1_f4(vw[r].w, m6, m7), s1[r], acc[r][t]);
                        }
                    }
                }
            }

            uint32_t vw_tail[R];
            float sc_tail[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                finish_nvfp4_tail128(wt_raw[r], st_raw[r], lane, vw_tail[r], sc_tail[r]);
            }

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * 1152;
                    const float4 mt = ldg_f4(mid_row + tail_col);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(dot4_e2m1_f4(vw_tail[r], mt), sc_tail[r], acc[r][t]);
                    }
                }
            }
            return;
        }
    }

    for (int c = 0; c < n_full; ++c) {
        const int col0 = (c << 10) + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;

        uint4 vw[R];
        uint16_t sc_raw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_rows) ? r : 0;
            const uint8_t* __restrict__ w_r = w_row0 + static_cast<int64_t>(rr) * row_bytes;
            const uint8_t* __restrict__ s_r = s_row0 + static_cast<int64_t>(rr) * row_scales;
            if constexpr (ALIGNED_32) {
                vw[r] = ldg_weight_u4(w_r + byte_off);
                sc_raw[r] = ldg_u16(s_r + sc_off);
            } else {
                const uint2 vw_lo = ldg_weight_u2(w_r + byte_off);
                const uint2 vw_hi = ldg_weight_u2(w_r + byte_off + 8);
                vw[r] = make_uint4(vw_lo.x, vw_lo.y, vw_hi.x, vw_hi.y);
                sc_raw[r] = static_cast<uint16_t>(
                    static_cast<uint32_t>(ldg_u8(s_r + sc_off)) |
                    (static_cast<uint32_t>(ldg_u8(s_r + sc_off + 1)) << 8));
            }
        }

        float s0[R];
        float s1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 sc_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sc_raw[r]));
            s0[r] = sc_pair.x;
            s1[r] = sc_pair.y;
        }

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float* __restrict__ mid_row =
                    mid_in + static_cast<int64_t>(j_base + t) * inter_size + col0;
                {
                    const float4 m0 = ldg_f4(mid_row + 0);
                    const float4 m1 = ldg_f4(mid_row + 4);
                    float d0a[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d0a[r] = dot8_e2m1_f4(vw[r].x, m0, m1);
                    }
                    const float4 m2 = ldg_f4(mid_row + 8);
                    const float4 m3 = ldg_f4(mid_row + 12);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(d0a[r] + dot8_e2m1_f4(vw[r].y, m2, m3), s0[r], acc[r][t]);
                    }
                }
                {
                    const float4 m4 = ldg_f4(mid_row + 16);
                    const float4 m5 = ldg_f4(mid_row + 20);
                    float d1a[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d1a[r] = dot8_e2m1_f4(vw[r].z, m4, m5);
                    }
                    const float4 m6 = ldg_f4(mid_row + 24);
                    const float4 m7 = ldg_f4(mid_row + 28);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(d1a[r] + dot8_e2m1_f4(vw[r].w, m6, m7), s1[r], acc[r][t]);
                    }
                }
            }
        }
    }

    if (rel >= inter_size) {
        return;
    }

    if (inter_size - rel >= 512) {
        const int col = rel + lane * 16;
        const int byte_off = col >> 1;
        const int sc_off = col >> 4;
        uint2 vw[R];
        uint8_t sc_raw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_rows) ? r : 0;
            vw[r] = ldg_weight_u2(w_row0 + static_cast<int64_t>(rr) * row_bytes + byte_off);
            sc_raw[r] = ldg_u8(s_row0 + static_cast<int64_t>(rr) * row_scales + sc_off);
        }
        float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            sc[r] = fp8_e4m3fn_to_f32(sc_raw[r]);
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float* __restrict__ mid_row =
                    mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                const float4 m0 = ldg_f4(mid_row + 0);
                const float4 m1 = ldg_f4(mid_row + 4);
                float d0a[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    d0a[r] = dot8_e2m1_f4(vw[r].x, m0, m1);
                }
                const float4 m2 = ldg_f4(mid_row + 8);
                const float4 m3 = ldg_f4(mid_row + 12);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][t] = fmaf(d0a[r] + dot8_e2m1_f4(vw[r].y, m2, m3), sc[r], acc[r][t]);
                }
            }
        }
        rel += 512;
    }
    if (inter_size - rel >= 256) {
        const int col = rel + lane * 8;
        const int byte_off = col >> 1;
        const int sc_off = col >> 4;
        uint32_t vw[R];
        uint8_t sc_raw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_rows) ? r : 0;
            vw[r] = ldg_weight_u32(w_row0 + static_cast<int64_t>(rr) * row_bytes + byte_off);
            sc_raw[r] = ldg_u8(s_row0 + static_cast<int64_t>(rr) * row_scales + sc_off);
        }
        float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            sc[r] = fp8_e4m3fn_to_f32(sc_raw[r]);
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float* __restrict__ mid_row =
                    mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                const float4 m0 = ldg_f4(mid_row + 0);
                const float4 m1 = ldg_f4(mid_row + 4);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][t] = fmaf(dot8_e2m1_f4(vw[r], m0, m1), sc[r], acc[r][t]);
                }
            }
        }
        rel += 256;
    }
    if (inter_size - rel >= 128) {
        const int col = rel + lane * 4;
        uint32_t vw[R];
        float sc[R];
        if constexpr (ALIGNED_32) {
            uint32_t wt_raw[R];
            uint16_t st_raw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                issue_nvfp4_tail128_raw(
                    w_row0 + static_cast<int64_t>(rr) * row_bytes + (rel >> 1),
                    s_row0 + static_cast<int64_t>(rr) * row_scales + (rel >> 4),
                    lane, wt_raw[r], st_raw[r]);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                finish_nvfp4_tail128(wt_raw[r], st_raw[r], lane, vw[r], sc[r]);
            }
        } else {
            const int byte_off = col >> 1;
            const int sc_off = col >> 4;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                vw[r] = static_cast<uint32_t>(
                    ldg_weight_u16(w_row0 + static_cast<int64_t>(rr) * row_bytes + byte_off));
                sc[r] = fp8_e4m3fn_to_f32(
                    ldg_u8(s_row0 + static_cast<int64_t>(rr) * row_scales + sc_off));
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_N || t < n_tile) {
                const float* __restrict__ mid_row =
                    mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                const float4 m0 = ldg_f4(mid_row);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][t] = fmaf(dot4_e2m1_f4(vw[r], m0), sc[r], acc[r][t]);
                }
            }
        }
        rel += 128;
    }
    if (rel < inter_size) {
        const int col = rel + lane * 4;
        if (col < inter_size) {
            const int byte_off = col >> 1;
            const int sc_off = col >> 4;
            uint32_t vw[R];
            float sc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                vw[r] = static_cast<uint32_t>(
                    ldg_weight_u16(w_row0 + static_cast<int64_t>(rr) * row_bytes + byte_off));
                sc[r] = fp8_e4m3fn_to_f32(
                    ldg_u8(s_row0 + static_cast<int64_t>(rr) * row_scales + sc_off));
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    const float4 m0 = ldg_f4(mid_row);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(dot4_e2m1_f4(vw[r], m0), sc[r], acc[r][t]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 TC register-prefetched weight staging & MMA helpers (TC_K_TILE=128)
// ---------------------------------------------------------------------------

// 1-stage register prefetch helper for aligned TC_K_TILE=128 NVFP4 weights.
__device__ __forceinline__ void prefetch_nvfp4_w_tile_regs(
    const uint8_t* __restrict__ w_exp_base,
    const uint8_t* __restrict__ s_exp_base,
    int warp_row_base,
    int out_rows,
    int64_t row_bytes,
    int64_t row_scales,
    int k_base,
    int lane,
    uint4& vw0,
    uint4& vw1,
    uint16_t& sp0,
    uint16_t& sp1) {
    const int64_t byte_base = static_cast<int64_t>(k_base >> 1);
    const int64_t sc_base = static_cast<int64_t>(k_base >> 4);
    const int c4 = lane & 3;
    const int r0 = warp_row_base + (lane >> 2);
    const int r1 = r0 + 8;

    vw0 = make_uint4(0u, 0u, 0u, 0u);
    sp0 = 0u;
    if (r0 < out_rows) {
        vw0 = ldg_weight_u4(
            w_exp_base + static_cast<int64_t>(r0) * row_bytes + byte_base + (c4 << 4));
        sp0 = ldg_u16(
            s_exp_base + static_cast<int64_t>(r0) * row_scales + sc_base + (c4 << 1));
    }

    vw1 = make_uint4(0u, 0u, 0u, 0u);
    sp1 = 0u;
    if (r1 < out_rows) {
        vw1 = ldg_weight_u4(
            w_exp_base + static_cast<int64_t>(r1) * row_bytes + byte_base + (c4 << 4));
        sp1 = ldg_u16(
            s_exp_base + static_cast<int64_t>(r1) * row_scales + sc_base + (c4 << 1));
    }
}

// General NVFP4 weight + scale register loader for arbitrary tile_k (multiple of 16, <= 128).
template <bool ALIGNED_32>
__device__ __forceinline__ void load_nvfp4_w_tile_regs(
    const uint8_t* __restrict__ w_exp_base,
    const uint8_t* __restrict__ s_exp_base,
    int warp_row_base,
    int out_rows,
    int64_t row_bytes,
    int64_t row_scales,
    int k_base,
    int tile_k,
    int lane,
    uint4& vw0,
    uint4& vw1,
    uint16_t& sp0,
    uint16_t& sp1) {
    if (tile_k == TC_K_TILE && ALIGNED_32) {
        prefetch_nvfp4_w_tile_regs(
            w_exp_base, s_exp_base, warp_row_base, out_rows,
            row_bytes, row_scales, k_base, lane, vw0, vw1, sp0, sp1);
        return;
    }

    const int n_k16 = tile_k >> 4;
    const int64_t byte_base = static_cast<int64_t>(k_base >> 1);
    const int64_t sc_base = static_cast<int64_t>(k_base >> 4);
    const int c4 = lane & 3;
    const int ks0 = c4 << 1;
    const int ks1 = ks0 + 1;
    const int r0 = warp_row_base + (lane >> 2);
    const int r1 = r0 + 8;

    vw0 = make_uint4(0u, 0u, 0u, 0u);
    sp0 = 0u;
    if (r0 < out_rows) {
        const uint8_t* w_r0 = w_exp_base + static_cast<int64_t>(r0) * row_bytes + byte_base;
        const uint8_t* s_r0 = s_exp_base + static_cast<int64_t>(r0) * row_scales + sc_base;
        if (ks0 < n_k16) {
            const uint2 lo = ldg_weight_u2(w_r0 + (ks0 << 3));
            vw0.x = lo.x;
            vw0.y = lo.y;
            sp0 = static_cast<uint16_t>(ldg_u8(s_r0 + ks0));
        }
        if (ks1 < n_k16) {
            const uint2 hi = ldg_weight_u2(w_r0 + (ks1 << 3));
            vw0.z = hi.x;
            vw0.w = hi.y;
            sp0 |= static_cast<uint16_t>(static_cast<uint16_t>(ldg_u8(s_r0 + ks1)) << 8);
        }
    }

    vw1 = make_uint4(0u, 0u, 0u, 0u);
    sp1 = 0u;
    if (r1 < out_rows) {
        const uint8_t* w_r1 = w_exp_base + static_cast<int64_t>(r1) * row_bytes + byte_base;
        const uint8_t* s_r1 = s_exp_base + static_cast<int64_t>(r1) * row_scales + sc_base;
        if (ks0 < n_k16) {
            const uint2 lo = ldg_weight_u2(w_r1 + (ks0 << 3));
            vw1.x = lo.x;
            vw1.y = lo.y;
            sp1 = static_cast<uint16_t>(ldg_u8(s_r1 + ks0));
        }
        if (ks1 < n_k16) {
            const uint2 hi = ldg_weight_u2(w_r1 + (ks1 << 3));
            vw1.z = hi.x;
            vw1.w = hi.y;
            sp1 |= static_cast<uint16_t>(static_cast<uint16_t>(ldg_u8(s_r1 + ks1)) << 8);
        }
    }
}

// Compute 16 output rows x (8 * N_NT) tokens across n_k16 NVFP4 K=16 blocks.
// Uses 4-lane warp shuffles from prefetched weight registers + ldmatrix.m8n8.{x2,x4} for x.
template <bool FULL_K_TILE, int N_NT>
__device__ __forceinline__ void mma_nvfp4_regs_warp_nt(
    uint4 vw0,
    uint4 vw1,
    uint16_t sp0,
    uint16_t sp1,
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_k16,
    int lane,
    int tid_in_grp,
    float acc[TC_MAX_NT][4]) {
    const uint32_t shft = static_cast<uint32_t>(tid_in_grp << 3);
    const uint32_t sp0_u32 = static_cast<uint32_t>(sp0);
    const uint32_t sp1_u32 = static_cast<uint32_t>(sp1);
    const int lane_r7 = lane & 7;
    const int lane_c4 = ((lane >> 3) & 1) << 2;
    const int lane_r_x4 = ((lane >> 4) << 3) + lane_r7;

    auto run_k16_block = [&](uint32_t a0_r, uint32_t a1_r, uint32_t a2_r, uint32_t a3_r,
                             float s_lo, float s_hi, int k_u32) {
        if constexpr (N_NT == 1) {
            uint32_t b0_0, b1_0;
            ldmatrix_x2_b16(b0_0, b1_0, &sh_x[lane_r7][k_u32 + lane_c4]);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k16_bf16(
                t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_0, b1_0,
                0.0f, 0.0f, 0.0f, 0.0f);
            acc[0][0] = fmaf(t0, s_lo, acc[0][0]);
            acc[0][1] = fmaf(t1, s_lo, acc[0][1]);
            acc[0][2] = fmaf(t2, s_hi, acc[0][2]);
            acc[0][3] = fmaf(t3, s_hi, acc[0][3]);
        } else {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_b16(b0_0, b1_0, b0_1, b1_1, &sh_x[lane_r_x4][k_u32 + lane_c4]);
            {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_0, b1_0,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[0][0] = fmaf(t0, s_lo, acc[0][0]);
                acc[0][1] = fmaf(t1, s_lo, acc[0][1]);
                acc[0][2] = fmaf(t2, s_hi, acc[0][2]);
                acc[0][3] = fmaf(t3, s_hi, acc[0][3]);
            }
            {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_1, b1_1,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[1][0] = fmaf(t0, s_lo, acc[1][0]);
                acc[1][1] = fmaf(t1, s_lo, acc[1][1]);
                acc[1][2] = fmaf(t2, s_hi, acc[1][2]);
                acc[1][3] = fmaf(t3, s_hi, acc[1][3]);
            }
            if constexpr (N_NT == 3) {
                uint32_t b0_2, b1_2;
                ldmatrix_x2_b16(b0_2, b1_2, &sh_x[16 + lane_r7][k_u32 + lane_c4]);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_2, b1_2,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[2][0] = fmaf(t0, s_lo, acc[2][0]);
                acc[2][1] = fmaf(t1, s_lo, acc[2][1]);
                acc[2][2] = fmaf(t2, s_hi, acc[2][2]);
                acc[2][3] = fmaf(t3, s_hi, acc[2][3]);
            } else if constexpr (N_NT == 4) {
                uint32_t b0_2, b1_2, b0_3, b1_3;
                ldmatrix_x4_b16(b0_2, b1_2, b0_3, b1_3, &sh_x[16 + lane_r_x4][k_u32 + lane_c4]);
                {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_m16n8k16_bf16(
                        t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_2, b1_2,
                        0.0f, 0.0f, 0.0f, 0.0f);
                    acc[2][0] = fmaf(t0, s_lo, acc[2][0]);
                    acc[2][1] = fmaf(t1, s_lo, acc[2][1]);
                    acc[2][2] = fmaf(t2, s_hi, acc[2][2]);
                    acc[2][3] = fmaf(t3, s_hi, acc[2][3]);
                }
                {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_m16n8k16_bf16(
                        t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_3, b1_3,
                        0.0f, 0.0f, 0.0f, 0.0f);
                    acc[3][0] = fmaf(t0, s_lo, acc[3][0]);
                    acc[3][1] = fmaf(t1, s_lo, acc[3][1]);
                    acc[3][2] = fmaf(t2, s_hi, acc[3][2]);
                    acc[3][3] = fmaf(t3, s_hi, acc[3][3]);
                }
            }
        }
    };

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int ks0 = c << 1;
        if constexpr (!FULL_K_TILE) {
            if (ks0 >= n_k16) {
                break;
            }
        }
        const uint32_t sc_lo_pair = __shfl_sync(0xFFFFFFFFu, sp0_u32, c, 4);
        const uint32_t sc_hi_pair = __shfl_sync(0xFFFFFFFFu, sp1_u32, c, 4);
        const float2 s_lo_2 = fp8x2_to_f32x2(sc_lo_pair);
        const float2 s_hi_2 = fp8x2_to_f32x2(sc_hi_pair);

        {
            const uint32_t w_lo0 = __shfl_sync(0xFFFFFFFFu, vw0.x, c, 4);
            const uint32_t w_lo1 = __shfl_sync(0xFFFFFFFFu, vw0.y, c, 4);
            const uint32_t w_hi0 = __shfl_sync(0xFFFFFFFFu, vw1.x, c, 4);
            const uint32_t w_hi1 = __shfl_sync(0xFFFFFFFFu, vw1.y, c, 4);

            const uint32_t a0_r = e2m1_byte_to_bf16x2((w_lo0 >> shft) & 0xFFu);
            const uint32_t a1_r = e2m1_byte_to_bf16x2((w_hi0 >> shft) & 0xFFu);
            const uint32_t a2_r = e2m1_byte_to_bf16x2((w_lo1 >> shft) & 0xFFu);
            const uint32_t a3_r = e2m1_byte_to_bf16x2((w_hi1 >> shft) & 0xFFu);

            run_k16_block(a0_r, a1_r, a2_r, a3_r, s_lo_2.x, s_hi_2.x, ks0 << 3);
        }

        const int ks1 = ks0 + 1;
        bool do_ks1 = true;
        if constexpr (!FULL_K_TILE) {
            do_ks1 = (ks1 < n_k16);
        }
        if (do_ks1) {
            const uint32_t w_lo0 = __shfl_sync(0xFFFFFFFFu, vw0.z, c, 4);
            const uint32_t w_lo1 = __shfl_sync(0xFFFFFFFFu, vw0.w, c, 4);
            const uint32_t w_hi0 = __shfl_sync(0xFFFFFFFFu, vw1.z, c, 4);
            const uint32_t w_hi1 = __shfl_sync(0xFFFFFFFFu, vw1.w, c, 4);

            const uint32_t a0_r = e2m1_byte_to_bf16x2((w_lo0 >> shft) & 0xFFu);
            const uint32_t a1_r = e2m1_byte_to_bf16x2((w_hi0 >> shft) & 0xFFu);
            const uint32_t a2_r = e2m1_byte_to_bf16x2((w_lo1 >> shft) & 0xFFu);
            const uint32_t a3_r = e2m1_byte_to_bf16x2((w_hi1 >> shft) & 0xFFu);

            run_k16_block(a0_r, a1_r, a2_r, a3_r, s_lo_2.y, s_hi_2.y, ks1 << 3);
        }
    }
}

template <bool FULL_K_TILE>
__device__ __forceinline__ void mma_nvfp4_regs_warp(
    uint4 vw0,
    uint4 vw1,
    uint16_t sp0,
    uint16_t sp1,
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_k16,
    int n_nt,
    int lane,
    int tid_in_grp,
    float acc[TC_MAX_NT][4]) {
    if (n_nt == 1) {
        mma_nvfp4_regs_warp_nt<FULL_K_TILE, 1>(
            vw0, vw1, sp0, sp1, sh_x, n_k16, lane, tid_in_grp, acc);
    } else if (n_nt == 2) {
        mma_nvfp4_regs_warp_nt<FULL_K_TILE, 2>(
            vw0, vw1, sp0, sp1, sh_x, n_k16, lane, tid_in_grp, acc);
    } else if (n_nt == 3) {
        mma_nvfp4_regs_warp_nt<FULL_K_TILE, 3>(
            vw0, vw1, sp0, sp1, sh_x, n_k16, lane, tid_in_grp, acc);
    } else {
        mma_nvfp4_regs_warp_nt<FULL_K_TILE, 4>(
            vw0, vw1, sp0, sp1, sh_x, n_k16, lane, tid_in_grp, acc);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 M == 1 kernels: 8-row SMEM-cached gate_up + 4-row cp.async SMEM down_reduce + PDL
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(M1_GU_THREADS, 4)
nvfp4_moe_gate_up_m1_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_outer_scale,
    float* __restrict__ mid_out,
    int num_experts,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(ldg_i32(topk_ids + k_slot));
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * M1_GU_ROWS_PER_CTA + warp_id;

    if constexpr (ALIGNED_32) {
        if (hidden_size == 2304) {
            // H=2304 fast path: cooperatively stage pre-converted FP32 x into bank-conflict-free
            // swizzled SMEM once across 8 warps, overlapped with 2x unrolled raw uint4 weight loads.
            alignas(16) __shared__ float4 sh_x_c0[256];
            alignas(16) __shared__ float4 sh_x_c1[256];
            alignas(16) __shared__ float4 sh_x_t256[64];

            const int swz_tid = sh_x_swz_f4(tid);
            sh_x_c0[swz_tid] = load_typed_f4(x_ptr, static_cast<int64_t>(tid << 2), x_dtype_code);
            sh_x_c1[swz_tid] = load_typed_f4(
                x_ptr, static_cast<int64_t>(1024 + (tid << 2)), x_dtype_code);
            if (tid < 64) {
                sh_x_t256[swz_tid] = load_typed_f4(
                    x_ptr, static_cast<int64_t>(2048 + (tid << 2)), x_dtype_code);
            }

            const int col0 = lane * 32;
            const int bo0 = col0 >> 1;
            const int so0 = col0 >> 4;
            const int bo1 = (1024 + col0) >> 1;
            const int so1 = (1024 + col0) >> 4;
            const int tcol = 2048 + lane * 8;

            const uint8_t* __restrict__ wg_row = nullptr;
            const uint8_t* __restrict__ wu_row = nullptr;
            const uint8_t* __restrict__ sg_row = nullptr;
            const uint8_t* __restrict__ su_row = nullptr;
            uint4 vg0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vu0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vg1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vu1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg0_raw = 0u, su0_raw = 0u, sg1_raw = 0u, su1_raw = 0u;

            if (row < inter_size) {
                const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
                const int64_t g_row_idx = static_cast<int64_t>(eid) * exp_rows + row;
                const int64_t u_row_idx = g_row_idx + inter_size;
                wg_row = w13_packed + g_row_idx * 1152;
                wu_row = w13_packed + u_row_idx * 1152;
                sg_row = w13_scale + g_row_idx * 144;
                su_row = w13_scale + u_row_idx * 144;

                vg0 = ldg_weight_u4(wg_row + bo0);
                vu0 = ldg_weight_u4(wu_row + bo0);
                sg0_raw = ldg_u16(sg_row + so0);
                su0_raw = ldg_u16(su_row + so0);

                vg1 = ldg_weight_u4(wg_row + bo1);
                vu1 = ldg_weight_u4(wu_row + bo1);
                sg1_raw = ldg_u16(sg_row + so1);
                su1_raw = ldg_u16(su_row + so1);
            }

            __syncthreads();

            if (row < inter_size) {
                const uint32_t vg_t = ldg_weight_u32(wg_row + (tcol >> 1));
                const uint32_t vu_t = ldg_weight_u32(wu_row + (tcol >> 1));
                const uint8_t sg_t_raw = ldg_u8(sg_row + (tcol >> 4));
                const uint8_t su_t_raw = ldg_u8(su_row + (tcol >> 4));

                const int f4_base = lane << 3;
                const int swz_mask = lane & 7;
                const int i0 = f4_base + (0 ^ swz_mask);
                const int i1 = f4_base + (1 ^ swz_mask);
                const int i2 = f4_base + (2 ^ swz_mask);
                const int i3 = f4_base + (3 ^ swz_mask);
                const int i4 = f4_base + (4 ^ swz_mask);
                const int i5 = f4_base + (5 ^ swz_mask);
                const int i6 = f4_base + (6 ^ swz_mask);
                const int i7 = f4_base + (7 ^ swz_mask);

                float acc_g = 0.0f;
                float acc_u = 0.0f;

                // Chunk 0: [0..1024)
                {
                    const float2 sg0 = fp8x2_to_f32x2(static_cast<uint32_t>(sg0_raw));
                    const float2 su0 = fp8x2_to_f32x2(static_cast<uint32_t>(su0_raw));
                    {
                        const float4 x0 = sh_x_c0[i0];
                        const float4 x1 = sh_x_c0[i1];
                        const float dg0a = dot8_e2m1_f4(vg0.x, x0, x1);
                        const float du0a = dot8_e2m1_f4(vu0.x, x0, x1);
                        const float4 x2 = sh_x_c0[i2];
                        const float4 x3 = sh_x_c0[i3];
                        acc_g = fmaf(dg0a + dot8_e2m1_f4(vg0.y, x2, x3), sg0.x, acc_g);
                        acc_u = fmaf(du0a + dot8_e2m1_f4(vu0.y, x2, x3), su0.x, acc_u);
                    }
                    {
                        const float4 x4 = sh_x_c0[i4];
                        const float4 x5 = sh_x_c0[i5];
                        const float dg1a = dot8_e2m1_f4(vg0.z, x4, x5);
                        const float du1a = dot8_e2m1_f4(vu0.z, x4, x5);
                        const float4 x6 = sh_x_c0[i6];
                        const float4 x7 = sh_x_c0[i7];
                        acc_g = fmaf(dg1a + dot8_e2m1_f4(vg0.w, x6, x7), sg0.y, acc_g);
                        acc_u = fmaf(du1a + dot8_e2m1_f4(vu0.w, x6, x7), su0.y, acc_u);
                    }
                }
                // Chunk 1: [1024..2048)
                {
                    const float2 sg1 = fp8x2_to_f32x2(static_cast<uint32_t>(sg1_raw));
                    const float2 su1 = fp8x2_to_f32x2(static_cast<uint32_t>(su1_raw));
                    {
                        const float4 x0 = sh_x_c1[i0];
                        const float4 x1 = sh_x_c1[i1];
                        const float dg0a = dot8_e2m1_f4(vg1.x, x0, x1);
                        const float du0a = dot8_e2m1_f4(vu1.x, x0, x1);
                        const float4 x2 = sh_x_c1[i2];
                        const float4 x3 = sh_x_c1[i3];
                        acc_g = fmaf(dg0a + dot8_e2m1_f4(vg1.y, x2, x3), sg1.x, acc_g);
                        acc_u = fmaf(du0a + dot8_e2m1_f4(vu1.y, x2, x3), su1.x, acc_u);
                    }
                    {
                        const float4 x4 = sh_x_c1[i4];
                        const float4 x5 = sh_x_c1[i5];
                        const float dg1a = dot8_e2m1_f4(vg1.z, x4, x5);
                        const float du1a = dot8_e2m1_f4(vu1.z, x4, x5);
                        const float4 x6 = sh_x_c1[i6];
                        const float4 x7 = sh_x_c1[i7];
                        acc_g = fmaf(dg1a + dot8_e2m1_f4(vg1.w, x6, x7), sg1.y, acc_g);
                        acc_u = fmaf(du1a + dot8_e2m1_f4(vu1.w, x6, x7), su1.y, acc_u);
                    }
                }
                // Tail 256: [2048..2304)
                {
                    const float sg_t = fp8_e4m3fn_to_f32(sg_t_raw);
                    const float su_t = fp8_e4m3fn_to_f32(su_t_raw);
                    const int j0 = sh_x_swz_f4(lane << 1);
                    const int j1 = sh_x_swz_f4((lane << 1) + 1);
                    const float4 x0 = sh_x_t256[j0];
                    const float4 x1 = sh_x_t256[j1];
                    acc_g = fmaf(dot8_e2m1_f4(vg_t, x0, x1), sg_t, acc_g);
                    acc_u = fmaf(dot8_e2m1_f4(vu_t, x0, x1), su_t, acc_u);
                }

                acc_g = warp_sum_f32(acc_g);
                acc_u = warp_sum_f32(acc_u);
                if (lane == 0) {
                    const float outer_s = ldg_f32(w13_outer_scale + eid);
                    const float g_val = __fmul_rn(acc_g, outer_s);
                    const float u_val = __fmul_rn(acc_u, outer_s);
                    mid_out[static_cast<int64_t>(k_slot) * inter_size + row] =
                        apply_act_mul<ACT_KIND>(g_val, u_val, gate_cap, up_cap);
                }
            }
            nvfp4_pdl_trigger_launch_completion();
            return;
        }
    }

    if (row < inter_size) {
        const int64_t row_bytes = static_cast<int64_t>(hidden_size >> 1);
        const int64_t row_scales = static_cast<int64_t>(hidden_size >> 4);
        const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;

        const int64_t g_row_idx = static_cast<int64_t>(eid) * exp_rows + row;
        const int64_t u_row_idx = g_row_idx + inter_size;

        const uint8_t* __restrict__ wg_row = w13_packed + g_row_idx * row_bytes;
        const uint8_t* __restrict__ wu_row = w13_packed + u_row_idx * row_bytes;
        const uint8_t* __restrict__ sg_row = w13_scale + g_row_idx * row_scales;
        const uint8_t* __restrict__ su_row = w13_scale + u_row_idx * row_scales;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        nvfp4_m1_tile_dot_dual<ALIGNED_32>(
            wg_row, wu_row, sg_row, su_row, x_ptr, 0, hidden_size, x_dtype_code,
            lane, acc_g, acc_u);

        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            const float outer_s = ldg_f32(w13_outer_scale + eid);
            const float g_val = __fmul_rn(acc_g, outer_s);
            const float u_val = __fmul_rn(acc_u, outer_s);
            mid_out[static_cast<int64_t>(k_slot) * inter_size + row] =
                apply_act_mul<ACT_KIND>(g_val, u_val, gate_cap, up_cap);
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// Fused M == 1 down projection + deterministic ascending-expert PSR weighted reduction.
// 4 rows/CTA (128 threads = 4 warps, 1 warp/row, grid = ceil(H/4) = 576 CTAs for H=2304).
// For F=1152: double-buffered cp.async swizzled SMEM mid shared across all 4 warps,
// coalesced 64B uint32 tail128, and 2-stage non-blocking raw expert weight prefetch.
template <bool ALIGNED_32, bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(M1_DOWN_THREADS, 8)
nvfp4_moe_down_reduce_m1_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    void* __restrict__ y_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size,
    int out_dtype_code) {
    __shared__ int32_t sh_eid[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_kslot[M1_FUSED_MAX_TOPK];
    __shared__ float sh_weight[M1_FUSED_MAX_TOPK];
    __shared__ float sh_outer_scale[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_n_active;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Sort active (eid, k_slot, weight, outer_scale) tuples in SMEM before PDL wait.
    if (tid == 0) {
        int cnt = 0;
        for (int k = 0; k < top_k; ++k) {
            const int eid = static_cast<int>(topk_ids[k]);
            if (eid < 0 || eid >= num_experts) {
                continue;
            }
            const float w = topk_weights[k];
            const float os = w2_outer_scale[eid];
            if constexpr (DETERMINISTIC_PSR) {
                int pos = cnt;
                while (pos > 0 &&
                       (sh_eid[pos - 1] > eid ||
                        (sh_eid[pos - 1] == eid && sh_kslot[pos - 1] > k))) {
                    sh_eid[pos] = sh_eid[pos - 1];
                    sh_kslot[pos] = sh_kslot[pos - 1];
                    sh_weight[pos] = sh_weight[pos - 1];
                    sh_outer_scale[pos] = sh_outer_scale[pos - 1];
                    --pos;
                }
                sh_eid[pos] = eid;
                sh_kslot[pos] = k;
                sh_weight[pos] = w;
                sh_outer_scale[pos] = os;
            } else {
                sh_eid[cnt] = eid;
                sh_kslot[cnt] = k;
                sh_weight[cnt] = w;
                sh_outer_scale[cnt] = os;
            }
            ++cnt;
        }
        sh_n_active = cnt;
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + warp_id;
    const int n_active = sh_n_active;
    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);

    if constexpr (ALIGNED_32) {
        if (inter_size == 1152) {
            // Double-buffered swizzled SMEM for mid_in[k_slot]: 256 swizzled f4 + 32 tail f4.
            alignas(16) __shared__ float4 sh_mid[2][288];

            const int col0 = lane * 32;
            const int byte_off = col0 >> 1;
            const int sc_off = col0 >> 4;
            const int f4_base = lane << 3;
            const int swz_mask = lane & 7;
            const int i0 = f4_base + (0 ^ swz_mask);
            const int i1 = f4_base + (1 ^ swz_mask);
            const int i2 = f4_base + (2 ^ swz_mask);
            const int i3 = f4_base + (3 ^ swz_mask);
            const int i4 = f4_base + (4 ^ swz_mask);
            const int i5 = f4_base + (5 ^ swz_mask);
            const int i6 = f4_base + (6 ^ swz_mask);
            const int i7 = f4_base + (7 ^ swz_mask);

            const int swz_tid0 = sh_x_swz_f4(tid);
            const int swz_tid1 = sh_x_swz_f4(tid + 128);
            auto load_mid_1152_async = [&](int k_slot, float4* __restrict__ sh_dst) {
                const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * 1152;
                cp_async_ca_16b_zfill(&sh_dst[swz_tid0], mid_row + (tid << 2), true);
                cp_async_ca_16b_zfill(&sh_dst[swz_tid1], mid_row + ((tid + 128) << 2), true);
                if (tid < 32) {
                    cp_async_ca_16b_zfill(&sh_dst[256 + tid], mid_row + 1024 + (tid << 2), true);
                }
                cp_async_commit();
            };

            auto load_exp_w_raw = [&](int idx, uint4& vw, uint16_t& sc_raw,
                                      uint32_t& wt_raw, uint16_t& st_raw) {
                const int eid_l = sh_eid[idx];
                const int64_t w_row_idx = static_cast<int64_t>(eid_l) * hidden_size + row;
                const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * 576;
                const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * 72;
                vw = ldg_weight_u4(w_row + byte_off);
                sc_raw = ldg_u16(s_row + sc_off);
                issue_nvfp4_tail128_raw(w_row + 512, s_row + 64, lane, wt_raw, st_raw);
            };

            // 2-stage raw non-blocking weight prefetch for experts 0 and 1 BEFORE PDL wait.
            uint4 vw_0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw_1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_0 = 0u, sc_1 = 0u;
            uint32_t wt_0 = 0u, wt_1 = 0u;
            uint16_t st_0 = 0u, st_1 = 0u;
            if (row < hidden_size) {
                if (n_active > 0) {
                    load_exp_w_raw(0, vw_0, sc_0, wt_0, st_0);
                }
                if (n_active > 1) {
                    load_exp_w_raw(1, vw_1, sc_1, wt_1, st_1);
                }
            }

            nvfp4_pdl_wait_dependents();

            int stage = 0;
            if (n_active > 0) {
                load_mid_1152_async(sh_kslot[0], sh_mid[0]);
                cp_async_wait_group<0>();
                __syncthreads();
            }

            float y_acc = 0.0f;
            for (int i = 0; i < n_active; ++i) {
                const int next_stage = stage ^ 1;
                if (i + 1 < n_active) {
                    load_mid_1152_async(sh_kslot[i + 1], sh_mid[next_stage]);
                }

                if (row < hidden_size) {
                    uint4 vw_2 = make_uint4(0u, 0u, 0u, 0u);
                    uint16_t sc_2 = 0u, st_2 = 0u;
                    uint32_t wt_2 = 0u;
                    if (i + 2 < n_active) {
                        load_exp_w_raw(i + 2, vw_2, sc_2, wt_2, st_2);
                    }

                    const float4* __restrict__ sm = sh_mid[stage];
                    const float2 sc_pair = fp8x2_to_f32x2(static_cast<uint32_t>(sc_0));
                    float acc = 0.0f;
                    {
                        const float4 m0 = sm[i0];
                        const float4 m1 = sm[i1];
                        const float d0a = dot8_e2m1_f4(vw_0.x, m0, m1);
                        const float4 m2 = sm[i2];
                        const float4 m3 = sm[i3];
                        acc = fmaf(d0a + dot8_e2m1_f4(vw_0.y, m2, m3), sc_pair.x, acc);
                    }
                    {
                        const float4 m4 = sm[i4];
                        const float4 m5 = sm[i5];
                        const float d1a = dot8_e2m1_f4(vw_0.z, m4, m5);
                        const float4 m6 = sm[i6];
                        const float4 m7 = sm[i7];
                        acc = fmaf(d1a + dot8_e2m1_f4(vw_0.w, m6, m7), sc_pair.y, acc);
                    }
                    uint32_t vw_tail;
                    float sc_tail;
                    finish_nvfp4_tail128(wt_0, st_0, lane, vw_tail, sc_tail);
                    acc = fmaf(dot4_e2m1_f4(vw_tail, sm[256 + lane]), sc_tail, acc);

                    acc = warp_sum_f32(acc);
                    if (lane == 0) {
                        const float part = __fmul_rn(acc, sh_outer_scale[i]);
                        y_acc = fmaf(sh_weight[i], part, y_acc);
                    }

                    if (i + 1 < n_active) {
                        vw_0 = vw_1;
                        sc_0 = sc_1;
                        wt_0 = wt_1;
                        st_0 = st_1;
                    }
                    if (i + 2 < n_active) {
                        vw_1 = vw_2;
                        sc_1 = sc_2;
                        wt_1 = wt_2;
                        st_1 = st_2;
                    }
                }

                if (i + 1 < n_active) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                    stage = next_stage;
                }
            }
            if (row < hidden_size && lane == 0) {
                store_typed_f32(y_out, row, y_acc, out_dtype_code);
            }
            return;
        }
    }

    nvfp4_pdl_wait_dependents();

    if (row >= hidden_size) {
        return;
    }

    float y_acc = 0.0f;
    for (int i = 0; i < n_active; ++i) {
        const int eid = sh_eid[i];
        const int k_slot = sh_kslot[i];

        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
        const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
        const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
        const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * inter_size;

        float acc = nvfp4_m1_tile_dot_single<ALIGNED_32>(w_row, s_row, mid_row, inter_size, lane);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            const float part = __fmul_rn(acc, sh_outer_scale[i]);
            y_acc = fmaf(sh_weight[i], part, y_acc);
        }
    }
    if (lane == 0) {
        store_typed_f32(y_out, row, y_acc, out_dtype_code);
    }
}

// Unfused M == 1 down projection fallback for top_k > M1_FUSED_MAX_TOPK.
template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 8)
nvfp4_moe_down_m1_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    float* __restrict__ job_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size) {
    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(ldg_i32(topk_ids + k_slot));
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    nvfp4_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    if (row < hidden_size) {
        const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
        const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;

        const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
        const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
        const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * inter_size;

        float acc = nvfp4_m1_tile_dot_single<ALIGNED_32>(w_row, s_row, mid_row, inter_size, lane);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            job_out[static_cast<int64_t>(k_slot) * hidden_size + row] =
                __fmul_rn(acc, ldg_f32(w2_outer_scale + eid));
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// NVFP4 M >= 9 Persistent Swap-AB m16n8k16 BF16 Tensor-Core grouped kernels
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, TC_NVFP4_PERSIST_CTAS_PER_SM)
nvfp4_moe_gate_up_grouped_tc_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_outer_scale,
    uint16_t* __restrict__ mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        uint16_t out[TC_TILE_M][TC_OUT_U16_STRIDE];
    } sh_buf;
    __shared__ int32_t sh_toks[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t row_bytes = static_cast<int64_t>(hidden_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(hidden_size >> 4);
    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool use_pipelined = ALIGNED_32 && ((hidden_size & (TC_K_TILE - 1)) == 0);
    const bool use_cp_async =
        use_pipelined && (x_dtype_code == 2) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[1], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int cta_row_base = n_tile_idx * TC_ROWS_PER_CTA;
        const int warp_row_base = cta_row_base + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;

        if (tid < TC_TILE_M) {
            const int jj = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
            sh_toks[tid] = jj / top_k;
        }
        __syncthreads();

        const int64_t g_exp_row = static_cast<int64_t>(eid) * exp_rows;
        const int64_t u_exp_row = g_exp_row + inter_size;
        const uint8_t* __restrict__ wg_exp = w13_packed + g_exp_row * row_bytes;
        const uint8_t* __restrict__ wu_exp = w13_packed + u_exp_row * row_bytes;
        const uint8_t* __restrict__ sg_exp = w13_scale + g_exp_row * row_scales;
        const uint8_t* __restrict__ su_exp = w13_scale + u_exp_row * row_scales;
        const float outer_s = ldg_f32(w13_outer_scale + eid);

        float acc_g[TC_MAX_NT][4];
        float acc_u[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc_g[nt][0] = 0.0f;
            acc_g[nt][1] = 0.0f;
            acc_g[nt][2] = 0.0f;
            acc_g[nt][3] = 0.0f;
            acc_u[nt][0] = 0.0f;
            acc_u[nt][1] = 0.0f;
            acc_u[nt][2] = 0.0f;
            acc_u[nt][3] = 0.0f;
        }

        if (use_pipelined) {
            int stage = 0;
            if (use_cp_async) {
                load_x_tile_bf16_smem_async(
                    x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size, sh_buf.x[0], tid);
            } else {
                load_x_tile_bf16_smem(
                    x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                    x_dtype_code, true, sh_buf.x[0], warp_id, lane);
            }

            uint4 cur_w0 = make_uint4(0u, 0u, 0u, 0u), cur_w1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t cur_s0 = 0u, cur_s1 = 0u;
            if (warp_row_base < inter_size) {
                prefetch_nvfp4_w_tile_regs(
                    wg_exp, sg_exp, warp_row_base, inter_size,
                    row_bytes, row_scales, 0, lane, cur_w0, cur_w1, cur_s0, cur_s1);
            }
            if (use_cp_async) {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
                const bool has_next = (k_base + TC_K_TILE < hidden_size);
                const int next_stage = stage ^ 1;
                if (has_next) {
                    if (use_cp_async) {
                        load_x_tile_bf16_smem_async(
                            x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                            hidden_size, sh_buf.x[next_stage], tid);
                    } else {
                        load_x_tile_bf16_smem(
                            x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                            hidden_size, x_dtype_code, true, sh_buf.x[next_stage], warp_id, lane);
                    }
                }

                if (warp_row_base < inter_size) {
                    uint4 nxt_w0, nxt_w1;
                    uint16_t nxt_s0, nxt_s1;
                    prefetch_nvfp4_w_tile_regs(
                        wu_exp, su_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, lane, nxt_w0, nxt_w1, nxt_s0, nxt_s1);

                    mma_nvfp4_regs_warp<true>(
                        cur_w0, cur_w1, cur_s0, cur_s1, sh_buf.x[stage], 8, n_nt,
                        lane, tid_in_grp, acc_g);

                    if (has_next) {
                        prefetch_nvfp4_w_tile_regs(
                            wg_exp, sg_exp, warp_row_base, inter_size,
                            row_bytes, row_scales, k_base + TC_K_TILE, lane,
                            cur_w0, cur_w1, cur_s0, cur_s1);
                    }

                    mma_nvfp4_regs_warp<true>(
                        nxt_w0, nxt_w1, nxt_s0, nxt_s1, sh_buf.x[stage], 8, n_nt,
                        lane, tid_in_grp, acc_u);
                }

                if (has_next) {
                    if (use_cp_async) {
                        cp_async_wait_group<0>();
                    }
                    __syncthreads();
                    stage = next_stage;
                }
            }
        } else {
            int stage = 0;
            load_x_tile_bf16_smem(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                x_dtype_code, true, sh_buf.x[0], warp_id, lane);
            __syncthreads();

            for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
                int tile_k = hidden_size - k_base;
                if (tile_k > TC_K_TILE) tile_k = TC_K_TILE;
                const int n_k16 = tile_k >> 4;
                const bool has_next = (k_base + TC_K_TILE < hidden_size);
                const int next_stage = stage ^ 1;

                if (has_next) {
                    load_x_tile_bf16_smem(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, x_dtype_code, true, sh_buf.x[next_stage], warp_id, lane);
                }

                if (warp_row_base < inter_size) {
                    uint4 vw0, vw1;
                    uint16_t sp0, sp1;
                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        wg_exp, sg_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_buf.x[stage], n_k16, n_nt,
                        lane, tid_in_grp, acc_g);

                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        wu_exp, su_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_buf.x[stage], n_k16, n_nt,
                        lane, tid_in_grp, acc_u);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        // Transpose BF16 outputs through sh_buf.out for coalesced 16-byte uint4 stores.
        __syncthreads();
        if (warp_row_base < inter_size) {
            const int local_r_lo = warp_id * TC_ROWS_PER_WARP + group_id;
            const int local_r_hi = local_r_lo + 8;
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < inter_size) {
                    if (n0 < n_tile) {
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][0] * outer_s, acc_u[nt][0] * outer_s,
                            gate_cap, up_cap);
                        sh_buf.out[n0][local_r_lo] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][1] * outer_s, acc_u[nt][1] * outer_s,
                            gate_cap, up_cap);
                        sh_buf.out[n1][local_r_lo] = f32_to_bf16_bits(v);
                    }
                }
                if (r_hi < inter_size) {
                    if (n0 < n_tile) {
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][2] * outer_s, acc_u[nt][2] * outer_s,
                            gate_cap, up_cap);
                        sh_buf.out[n0][local_r_hi] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][3] * outer_s, acc_u[nt][3] * outer_s,
                            gate_cap, up_cap);
                        sh_buf.out[n1][local_r_hi] = f32_to_bf16_bits(v);
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_row_base + TC_ROWS_PER_CTA <= inter_size)
            ? TC_ROWS_PER_CTA
            : (inter_size - cta_row_base);
        if (valid_cols == TC_ROWS_PER_CTA && ((inter_size & 7) == 0)) {
            const int c8 = tid & 7;
            const int r_step = tid >> 3;
            for (int n = r_step; n < n_tile; n += 16) {
                const int64_t sj = static_cast<int64_t>(j_base + n);
                *reinterpret_cast<uint4*>(
                    mid_out_bf16 + sj * inter_size + cta_row_base + (c8 << 3)) =
                    *reinterpret_cast<const uint4*>(&sh_buf.out[n][c8 << 3]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t sj = static_cast<int64_t>(j_base + n);
                mid_out_bf16[sj * inter_size + cta_row_base + c] = sh_buf.out[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, TC_NVFP4_PERSIST_CTAS_PER_SM)
nvfp4_moe_down_grouped_tc_kernel(
    const uint16_t* __restrict__ mid_in_bf16,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    float* __restrict__ job_out,
    int grid_n,
    int hidden_size,
    int inter_size) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        float out[TC_TILE_M][TC_OUT_F32_STRIDE];
    } sh_buf;
    __shared__ int32_t sh_jobs[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const bool use_pipelined = ALIGNED_32 && ((inter_size & (TC_K_TILE - 1)) == 0);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[2], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int cta_row_base = n_tile_idx * TC_ROWS_PER_CTA;
        const int warp_row_base = cta_row_base + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;

        if (tid < TC_TILE_M) {
            sh_jobs[tid] = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
        }

        const int64_t w_exp_row = static_cast<int64_t>(eid) * hidden_size;
        const uint8_t* __restrict__ w_exp = w2_packed + w_exp_row * row_bytes;
        const uint8_t* __restrict__ s_exp = w2_scale + w_exp_row * row_scales;
        const float outer_s = ldg_f32(w2_outer_scale + eid);

        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        if (use_pipelined) {
            int stage = 0;
            load_x_seq_tile_bf16_smem_async(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size, sh_buf.x[0], tid);

            uint4 cur_w0 = make_uint4(0u, 0u, 0u, 0u), cur_w1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t cur_s0 = 0u, cur_s1 = 0u;
            if (warp_row_base < hidden_size) {
                prefetch_nvfp4_w_tile_regs(
                    w_exp, s_exp, warp_row_base, hidden_size,
                    row_bytes, row_scales, 0, lane, cur_w0, cur_w1, cur_s0, cur_s1);
            }
            cp_async_wait_group<0>();
            __syncthreads();

            for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
                const bool has_next = (k_base + TC_K_TILE < inter_size);
                const int next_stage = stage ^ 1;
                if (has_next) {
                    load_x_seq_tile_bf16_smem_async(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, sh_buf.x[next_stage], tid);
                }

                if (warp_row_base < hidden_size) {
                    uint4 nxt_w0 = make_uint4(0u, 0u, 0u, 0u), nxt_w1 = make_uint4(0u, 0u, 0u, 0u);
                    uint16_t nxt_s0 = 0u, nxt_s1 = 0u;
                    if (has_next) {
                        prefetch_nvfp4_w_tile_regs(
                            w_exp, s_exp, warp_row_base, hidden_size,
                            row_bytes, row_scales, k_base + TC_K_TILE, lane,
                            nxt_w0, nxt_w1, nxt_s0, nxt_s1);
                    }
                    mma_nvfp4_regs_warp<true>(
                        cur_w0, cur_w1, cur_s0, cur_s1, sh_buf.x[stage], 8, n_nt,
                        lane, tid_in_grp, acc);
                    if (has_next) {
                        cur_w0 = nxt_w0;
                        cur_w1 = nxt_w1;
                        cur_s0 = nxt_s0;
                        cur_s1 = nxt_s1;
                    }
                }

                if (has_next) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                    stage = next_stage;
                }
            }
        } else {
            int stage = 0;
            load_x_seq_tile_bf16_smem(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size,
                true, sh_buf.x[0], warp_id, lane);
            __syncthreads();

            for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
                int tile_k = inter_size - k_base;
                if (tile_k > TC_K_TILE) tile_k = TC_K_TILE;
                const int n_k16 = tile_k >> 4;
                const bool has_next = (k_base + TC_K_TILE < inter_size);
                const int next_stage = stage ^ 1;

                if (has_next) {
                    load_x_seq_tile_bf16_smem(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, true, sh_buf.x[next_stage], warp_id, lane);
                }

                if (warp_row_base < hidden_size) {
                    uint4 vw0, vw1;
                    uint16_t sp0, sp1;
                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        w_exp, s_exp, warp_row_base, hidden_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_buf.x[stage], n_k16, n_nt,
                        lane, tid_in_grp, acc);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        // Transpose FP32 outputs through sh_buf.out for coalesced 16-byte float4 stores.
        __syncthreads();
        if (warp_row_base < hidden_size) {
            const int local_r_lo = warp_id * TC_ROWS_PER_WARP + group_id;
            const int local_r_hi = local_r_lo + 8;
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < hidden_size) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_lo] = acc[nt][0] * outer_s;
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_lo] = acc[nt][1] * outer_s;
                    }
                }
                if (r_hi < hidden_size) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_hi] = acc[nt][2] * outer_s;
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_hi] = acc[nt][3] * outer_s;
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_row_base + TC_ROWS_PER_CTA <= hidden_size)
            ? TC_ROWS_PER_CTA
            : (hidden_size - cta_row_base);
        if (valid_cols == TC_ROWS_PER_CTA && ((hidden_size & 3) == 0)) {
            const int c16 = tid & 15;
            const int r_step = tid >> 4;
            for (int n = r_step; n < n_tile; n += 8) {
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                *reinterpret_cast<float4*>(
                    job_out + j_idx * hidden_size + cta_row_base + (c16 << 2)) =
                    *reinterpret_cast<const float4*>(&sh_buf.out[n][c16 << 2]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                job_out[j_idx * hidden_size + cta_row_base + c] = sh_buf.out[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// NVFP4 M >= 9 Native sm_120a m16n8k64 (scale_vec::4X.ue4m3) Grouped TC
// with SonicMoE N-interleaved (gate, up) register-only SwiGLU epilogue
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_nvfp4_sm120a_k64_warp(
    const uint8_t* __restrict__ w_lo_row,
    const uint8_t* __restrict__ w_hi_row,
    const uint8_t* __restrict__ s_lo_row,
    const uint8_t* __restrict__ s_hi_row,
    bool valid_lo,
    bool valid_hi,
    int k_base,
    int tile_k,
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_nt,
    int group_id,
    int tid_in_grp,
    float acc[TC_MAX_NT][4]) {
#if MATE_NVFP4_HAS_SM120A_MMA
    const int grp_base_lane = group_id << 2;
    #pragma unroll 1
    for (int k64 = 0; k64 < tile_k; k64 += 64) {
        const int64_t byte_off = static_cast<int64_t>((k_base + k64) >> 1);
        const int64_t sc_off = static_cast<int64_t>((k_base + k64) >> 4);

        const uint32_t a0 = valid_lo
            ? ldg_weight_u32(w_lo_row + byte_off + (tid_in_grp << 2))
            : 0u;
        const uint32_t a2 = valid_lo
            ? ldg_weight_u32(w_lo_row + byte_off + 16 + (tid_in_grp << 2))
            : 0u;
        const uint32_t a1 = valid_hi
            ? ldg_weight_u32(w_hi_row + byte_off + (tid_in_grp << 2))
            : 0u;
        const uint32_t a3 = valid_hi
            ? ldg_weight_u32(w_hi_row + byte_off + 16 + (tid_in_grp << 2))
            : 0u;

        uint32_t sfa_lo = 0u;
        if (valid_lo) {
            const uint32_t s01 = static_cast<uint32_t>(ldg_u16(s_lo_row + sc_off));
            const uint32_t s23 = static_cast<uint32_t>(ldg_u16(s_lo_row + sc_off + 2));
            sfa_lo = s01 | (s23 << 16);
        }
        uint32_t sfa_hi = 0u;
        if (valid_hi) {
            const uint32_t s01 = static_cast<uint32_t>(ldg_u16(s_hi_row + sc_off));
            const uint32_t s23 = static_cast<uint32_t>(ldg_u16(s_hi_row + sc_off + 2));
            sfa_hi = s01 | (s23 << 16);
        }
        const uint32_t sfa = (tid_in_grp == 0) ? sfa_lo : sfa_hi;

        const int k0_u32 = (k64 >> 1) + (tid_in_grp << 2);
        const int k32_u32 = k0_u32 + 16;

        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            if (nt >= n_nt) {
                break;
            }
            const uint32_t* __restrict__ sh_x_row = sh_x[nt * 8 + group_id];
            const uint32_t x0 = sh_x_row[k0_u32 + 0];
            const uint32_t x1 = sh_x_row[k0_u32 + 1];
            const uint32_t x2 = sh_x_row[k0_u32 + 2];
            const uint32_t x3 = sh_x_row[k0_u32 + 3];
            const uint32_t x4 = sh_x_row[k32_u32 + 0];
            const uint32_t x5 = sh_x_row[k32_u32 + 1];
            const uint32_t x6 = sh_x_row[k32_u32 + 2];
            const uint32_t x7 = sh_x_row[k32_u32 + 3];

            float xf0[8];
            xf0[0] = __uint_as_float(x0 << 16);
            xf0[1] = __uint_as_float(x0 & 0xFFFF0000u);
            xf0[2] = __uint_as_float(x1 << 16);
            xf0[3] = __uint_as_float(x1 & 0xFFFF0000u);
            xf0[4] = __uint_as_float(x2 << 16);
            xf0[5] = __uint_as_float(x2 & 0xFFFF0000u);
            xf0[6] = __uint_as_float(x3 << 16);
            xf0[7] = __uint_as_float(x3 & 0xFFFF0000u);

            float xf1[8];
            xf1[0] = __uint_as_float(x4 << 16);
            xf1[1] = __uint_as_float(x4 & 0xFFFF0000u);
            xf1[2] = __uint_as_float(x5 << 16);
            xf1[3] = __uint_as_float(x5 & 0xFFFF0000u);
            xf1[4] = __uint_as_float(x6 << 16);
            xf1[5] = __uint_as_float(x6 & 0xFFFF0000u);
            xf1[6] = __uint_as_float(x7 << 16);
            xf1[7] = __uint_as_float(x7 & 0xFFFF0000u);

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

            const uint8_t sb_lo = f32_to_ue4m3_sm120a(fmaxf(amax0 * (1.0f / 6.0f), 1.0f / 512.0f));
            const uint8_t sb_hi = f32_to_ue4m3_sm120a(fmaxf(amax1 * (1.0f / 6.0f), 1.0f / 512.0f));
            const float inv_sb_lo = 1.0f / fmaxf(ue4m3_to_f32_sm120a(sb_lo), 1e-6f);
            const float inv_sb_hi = 1.0f / fmaxf(ue4m3_to_f32_sm120a(sb_hi), 1e-6f);

            const uint32_t b0_r = pack_u8x4_sm120a(
                f32x2_to_e2m1x2_sm120a(xf0[0] * inv_sb_lo, xf0[1] * inv_sb_lo),
                f32x2_to_e2m1x2_sm120a(xf0[2] * inv_sb_lo, xf0[3] * inv_sb_lo),
                f32x2_to_e2m1x2_sm120a(xf0[4] * inv_sb_lo, xf0[5] * inv_sb_lo),
                f32x2_to_e2m1x2_sm120a(xf0[6] * inv_sb_lo, xf0[7] * inv_sb_lo));
            const uint32_t b1_r = pack_u8x4_sm120a(
                f32x2_to_e2m1x2_sm120a(xf1[0] * inv_sb_hi, xf1[1] * inv_sb_hi),
                f32x2_to_e2m1x2_sm120a(xf1[2] * inv_sb_hi, xf1[3] * inv_sb_hi),
                f32x2_to_e2m1x2_sm120a(xf1[4] * inv_sb_hi, xf1[5] * inv_sb_hi),
                f32x2_to_e2m1x2_sm120a(xf1[6] * inv_sb_hi, xf1[7] * inv_sb_hi));

            const uint32_t kb0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 0);
            const uint32_t kb1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), grp_base_lane + 2);
            const uint32_t kb2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 0);
            const uint32_t kb3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), grp_base_lane + 2);
            const uint32_t sfb = pack_u8x4_sm120a(kb0, kb1, kb2, kb3);

            mma_m16n8k64_nvf4_sm120a(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3,
                b0_r, b1_r,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                sfa, sfb);
        }
    }
#else
    // Compile-time fallback to m16n8k16 BF16 TC when not compiling for sm_120a.
    #pragma unroll 1
    for (int k16 = 0; k16 < tile_k; k16 += 16) {
        const int64_t byte_off = static_cast<int64_t>((k_base + k16) >> 1);
        const int64_t sc_off = static_cast<int64_t>((k_base + k16) >> 4);
        const uint32_t b_lo0 = valid_lo ? static_cast<uint32_t>(ldg_u8(w_lo_row + byte_off + tid_in_grp)) : 0u;
        const uint32_t b_lo1 = valid_lo ? static_cast<uint32_t>(ldg_u8(w_lo_row + byte_off + 4 + tid_in_grp)) : 0u;
        const uint32_t b_hi0 = valid_hi ? static_cast<uint32_t>(ldg_u8(w_hi_row + byte_off + tid_in_grp)) : 0u;
        const uint32_t b_hi1 = valid_hi ? static_cast<uint32_t>(ldg_u8(w_hi_row + byte_off + 4 + tid_in_grp)) : 0u;
        const uint32_t a0_r = e2m1_byte_to_bf16x2(b_lo0);
        const uint32_t a1_r = e2m1_byte_to_bf16x2(b_hi0);
        const uint32_t a2_r = e2m1_byte_to_bf16x2(b_lo1);
        const uint32_t a3_r = e2m1_byte_to_bf16x2(b_hi1);
        const float s_lo = valid_lo ? fp8_e4m3fn_to_f32(ldg_u8(s_lo_row + sc_off)) : 0.0f;
        const float s_hi = valid_hi ? fp8_e4m3fn_to_f32(ldg_u8(s_hi_row + sc_off)) : 0.0f;
        const int x_off = (k16 >> 1) + tid_in_grp;
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            if (nt >= n_nt) {
                break;
            }
            const uint32_t* __restrict__ sh_x_row = sh_x[nt * 8 + group_id];
            const uint32_t b0_r = sh_x_row[x_off];
            const uint32_t b1_r = sh_x_row[x_off + 4];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k16_bf16(
                t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                0.0f, 0.0f, 0.0f, 0.0f);
            acc[nt][0] = fmaf(t0, s_lo, acc[nt][0]);
            acc[nt][1] = fmaf(t1, s_lo, acc[nt][1]);
            acc[nt][2] = fmaf(t2, s_hi, acc[nt][2]);
            acc[nt][3] = fmaf(t3, s_hi, acc[nt][3]);
        }
    }
#endif
}

template <int ACT_KIND>
__global__ void __launch_bounds__(MOE_THREADS, TC_NVFP4_PERSIST_CTAS_PER_SM)
nvfp4_moe_gate_up_grouped_sm120a_tc_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_outer_scale,
    uint16_t* __restrict__ mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        uint32_t out_u32[TC_TILE_M][SM120A_GU_OUT_U32_STRIDE];
        uint16_t out_u16[TC_TILE_M][SM120A_GU_OUT_U32_STRIDE * 2];
    } sh_buf;
    __shared__ int32_t sh_toks[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t row_bytes = static_cast<int64_t>(hidden_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(hidden_size >> 4);
    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool full_k128 = ((hidden_size & (TC_K_TILE - 1)) == 0);
    const bool use_cp_async =
        full_k128 && (x_dtype_code == 2) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[1], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        // SonicMoE N-interleaved (gate, up): 8 output channels/warp -> 16 MMA rows
        // (even group_id = gate, odd group_id = up), preserving [E, 2*F, H/2] layout.
        const int cta_ch_base = n_tile_idx * SM120A_GU_ROWS_PER_CTA;
        const int warp_ch_base = cta_ch_base + warp_id * SM120A_GU_ROWS_PER_WARP;
        const bool is_up = ((group_id & 1) != 0);
        const int ch_lo = warp_ch_base + (group_id >> 1);
        const int ch_hi = ch_lo + 4;
        const bool valid_lo = (ch_lo < inter_size);
        const bool valid_hi = (ch_hi < inter_size);

        if (tid < TC_TILE_M) {
            const int jj = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
            sh_toks[tid] = jj / top_k;
        }
        __syncthreads();

        const int64_t g_exp_row = static_cast<int64_t>(eid) * exp_rows;
        const int64_t u_exp_row = g_exp_row + inter_size;
        const uint8_t* __restrict__ w_src =
            w13_packed + (is_up ? u_exp_row : g_exp_row) * row_bytes;
        const uint8_t* __restrict__ s_src =
            w13_scale + (is_up ? u_exp_row : g_exp_row) * row_scales;
        const uint8_t* __restrict__ w_lo_row =
            valid_lo ? (w_src + static_cast<int64_t>(ch_lo) * row_bytes) : w_src;
        const uint8_t* __restrict__ w_hi_row =
            valid_hi ? (w_src + static_cast<int64_t>(ch_hi) * row_bytes) : w_src;
        const uint8_t* __restrict__ s_lo_row =
            valid_lo ? (s_src + static_cast<int64_t>(ch_lo) * row_scales) : s_src;
        const uint8_t* __restrict__ s_hi_row =
            valid_hi ? (s_src + static_cast<int64_t>(ch_hi) * row_scales) : s_src;
        const float outer_s = ldg_f32(w13_outer_scale + eid);

        // Single 16-register accumulator (halved from 32 regs for separate acc_g/acc_u).
        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        int stage = 0;
        if (use_cp_async) {
            load_x_tile_bf16_smem_async(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size, sh_buf.x[0], tid);
            cp_async_wait_group<0>();
        } else {
            load_x_tile_bf16_smem(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                x_dtype_code, true, sh_buf.x[0], warp_id, lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
            int tile_k = hidden_size - k_base;
            if (tile_k > TC_K_TILE) {
                tile_k = TC_K_TILE;
            }
            const bool has_next = (k_base + TC_K_TILE < hidden_size);
            const int next_stage = stage ^ 1;
            if (has_next) {
                if (use_cp_async) {
                    load_x_tile_bf16_smem_async(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, sh_buf.x[next_stage], tid);
                } else {
                    load_x_tile_bf16_smem(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, x_dtype_code, true, sh_buf.x[next_stage], warp_id, lane);
                }
            }

            if (warp_ch_base < inter_size) {
                mma_nvfp4_sm120a_k64_warp(
                    w_lo_row, w_hi_row, s_lo_row, s_hi_row, valid_lo, valid_hi,
                    k_base, tile_k, sh_buf.x[stage], n_nt, group_id, tid_in_grp, acc);
            }

            if (has_next) {
                if (use_cp_async) {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }

        // SonicMoE register-only N-interleaved SwiGLU epilogue:
        // __shfl_xor_sync(..., 4) pairs (gate, up) in 1 cycle;
        // __shfl_xor_sync(..., 8) packs adjacent channels into bf16x2 before SMEM write.
        __syncthreads();
        if (warp_ch_base < inter_size) {
            const int local_pair_lo = warp_id * 4 + (group_id >> 2);
            const int local_pair_hi = local_pair_lo + 2;
            const bool pack_owner = ((group_id & 3) == 0);

            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][3], 4);

                const float v_lo0 = valid_lo
                    ? apply_act_mul<ACT_KIND>(
                        acc[nt][0] * outer_s, p0 * outer_s, gate_cap, up_cap)
                    : 0.0f;
                const float v_lo1 = valid_lo
                    ? apply_act_mul<ACT_KIND>(
                        acc[nt][1] * outer_s, p1 * outer_s, gate_cap, up_cap)
                    : 0.0f;
                const float v_hi0 = valid_hi
                    ? apply_act_mul<ACT_KIND>(
                        acc[nt][2] * outer_s, p2 * outer_s, gate_cap, up_cap)
                    : 0.0f;
                const float v_hi1 = valid_hi
                    ? apply_act_mul<ACT_KIND>(
                        acc[nt][3] * outer_s, p3 * outer_s, gate_cap, up_cap)
                    : 0.0f;

                const float v_lo0_odd = __shfl_xor_sync(0xFFFFFFFFu, v_lo0, 8);
                const float v_lo1_odd = __shfl_xor_sync(0xFFFFFFFFu, v_lo1, 8);
                const float v_hi0_odd = __shfl_xor_sync(0xFFFFFFFFu, v_hi0, 8);
                const float v_hi1_odd = __shfl_xor_sync(0xFFFFFFFFu, v_hi1, 8);

                if (pack_owner) {
                    const int n0 = nt * 8 + 2 * tid_in_grp;
                    const int n1 = n0 + 1;
                    if (n0 < n_tile) {
                        sh_buf.out_u32[n0][local_pair_lo] =
                            pack_f32x2_to_bf16x2(v_lo0, v_lo0_odd);
                        sh_buf.out_u32[n0][local_pair_hi] =
                            pack_f32x2_to_bf16x2(v_hi0, v_hi0_odd);
                    }
                    if (n1 < n_tile) {
                        sh_buf.out_u32[n1][local_pair_lo] =
                            pack_f32x2_to_bf16x2(v_lo1, v_lo1_odd);
                        sh_buf.out_u32[n1][local_pair_hi] =
                            pack_f32x2_to_bf16x2(v_hi1, v_hi1_odd);
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_ch_base + SM120A_GU_ROWS_PER_CTA <= inter_size)
            ? SM120A_GU_ROWS_PER_CTA
            : (inter_size - cta_ch_base);
        if (valid_cols == SM120A_GU_ROWS_PER_CTA && ((inter_size & 7) == 0)) {
            const int c4 = tid & 3;
            const int r_step = tid >> 2;
            for (int n = r_step; n < n_tile; n += 32) {
                const int64_t sj = static_cast<int64_t>(j_base + n);
                *reinterpret_cast<uint4*>(
                    mid_out_bf16 + sj * inter_size + cta_ch_base + (c4 << 3)) =
                    *reinterpret_cast<const uint4*>(&sh_buf.out_u32[n][c4 << 2]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t sj = static_cast<int64_t>(j_base + n);
                mid_out_bf16[sj * inter_size + cta_ch_base + c] = sh_buf.out_u16[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

__global__ void __launch_bounds__(MOE_THREADS, TC_NVFP4_PERSIST_CTAS_PER_SM)
nvfp4_moe_down_grouped_sm120a_tc_kernel(
    const uint16_t* __restrict__ mid_in_bf16,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    float* __restrict__ job_out,
    int grid_n,
    int hidden_size,
    int inter_size) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        float out[TC_TILE_M][TC_OUT_F32_STRIDE];
    } sh_buf;
    __shared__ int32_t sh_jobs[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const bool full_k128 = ((inter_size & (TC_K_TILE - 1)) == 0);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[2], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int cta_row_base = n_tile_idx * TC_ROWS_PER_CTA;
        const int warp_row_base = cta_row_base + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;
        const bool valid_lo = (r_lo < hidden_size);
        const bool valid_hi = (r_hi < hidden_size);

        if (tid < TC_TILE_M) {
            sh_jobs[tid] = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
        }

        const int64_t w_exp_row = static_cast<int64_t>(eid) * hidden_size;
        const uint8_t* __restrict__ w_exp = w2_packed + w_exp_row * row_bytes;
        const uint8_t* __restrict__ s_exp = w2_scale + w_exp_row * row_scales;
        const uint8_t* __restrict__ w_lo_row =
            valid_lo ? (w_exp + static_cast<int64_t>(r_lo) * row_bytes) : w_exp;
        const uint8_t* __restrict__ w_hi_row =
            valid_hi ? (w_exp + static_cast<int64_t>(r_hi) * row_bytes) : w_exp;
        const uint8_t* __restrict__ s_lo_row =
            valid_lo ? (s_exp + static_cast<int64_t>(r_lo) * row_scales) : s_exp;
        const uint8_t* __restrict__ s_hi_row =
            valid_hi ? (s_exp + static_cast<int64_t>(r_hi) * row_scales) : s_exp;
        const float outer_s = ldg_f32(w2_outer_scale + eid);

        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        int stage = 0;
        if (full_k128) {
            load_x_seq_tile_bf16_smem_async(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size, sh_buf.x[0], tid);
            cp_async_wait_group<0>();
        } else {
            load_x_seq_tile_bf16_smem(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size,
                true, sh_buf.x[0], warp_id, lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
            int tile_k = inter_size - k_base;
            if (tile_k > TC_K_TILE) {
                tile_k = TC_K_TILE;
            }
            const bool has_next = (k_base + TC_K_TILE < inter_size);
            const int next_stage = stage ^ 1;
            if (has_next) {
                if (full_k128) {
                    load_x_seq_tile_bf16_smem_async(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, sh_buf.x[next_stage], tid);
                } else {
                    load_x_seq_tile_bf16_smem(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, true, sh_buf.x[next_stage], warp_id, lane);
                }
            }

            if (warp_row_base < hidden_size) {
                mma_nvfp4_sm120a_k64_warp(
                    w_lo_row, w_hi_row, s_lo_row, s_hi_row, valid_lo, valid_hi,
                    k_base, tile_k, sh_buf.x[stage], n_nt, group_id, tid_in_grp, acc);
            }

            if (has_next) {
                if (full_k128) {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }

        __syncthreads();
        if (warp_row_base < hidden_size) {
            const int local_r_lo = warp_id * TC_ROWS_PER_WARP + group_id;
            const int local_r_hi = local_r_lo + 8;
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (valid_lo) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_lo] = acc[nt][0] * outer_s;
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_lo] = acc[nt][1] * outer_s;
                    }
                }
                if (valid_hi) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_hi] = acc[nt][2] * outer_s;
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_hi] = acc[nt][3] * outer_s;
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_row_base + TC_ROWS_PER_CTA <= hidden_size)
            ? TC_ROWS_PER_CTA
            : (hidden_size - cta_row_base);
        if (valid_cols == TC_ROWS_PER_CTA && ((hidden_size & 3) == 0)) {
            const int c16 = tid & 15;
            const int r_step = tid >> 4;
            for (int n = r_step; n < n_tile; n += 8) {
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                *reinterpret_cast<float4*>(
                    job_out + j_idx * hidden_size + cta_row_base + (c16 << 2)) =
                    *reinterpret_cast<const float4*>(&sh_buf.out[n][c16 << 2]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                job_out[j_idx * hidden_size + cta_row_base + c] = sh_buf.out[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// NVFP4 2 <= M <= 8 (FP32-mid spec verify) & < sm_80 direct-mapped grouped
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32, bool PACKED_16B_SMEM>
__global__ void __launch_bounds__(NVFP4_SMALL_M_GU_THREADS, 4)
nvfp4_moe_gate_up_grouped_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_outer_scale,
    float* __restrict__ mid_out,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    float gate_cap,
    float up_cap,
    int tile_m_cap) {
    extern __shared__ uint4 sh_x_raw[];
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int row_blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = row_blk * NVFP4_SMALL_M_GU_ROWS_PER_CTA + warp_id;

    const int64_t row_bytes = static_cast<int64_t>(hidden_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(hidden_size >> 4);
    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;

    for (int act_i = static_cast<int>(blockIdx.y);
         act_i < n_act;
         act_i += static_cast<int>(gridDim.y)) {
        const int eid = active_experts[act_i];
        const int j_start = static_cast<int>(expert_offsets[eid]);
        const int j_end = static_cast<int>(expert_offsets[eid + 1]);
        if (j_start >= j_end) {
            continue;
        }

        const int64_t g_row_idx = static_cast<int64_t>(eid) * exp_rows + row;
        const int64_t u_row_idx = g_row_idx + inter_size;
        const uint8_t* __restrict__ wg_row = w13_packed + g_row_idx * row_bytes;
        const uint8_t* __restrict__ wu_row = w13_packed + u_row_idx * row_bytes;
        const uint8_t* __restrict__ sg_row = w13_scale + g_row_idx * row_scales;
        const uint8_t* __restrict__ su_row = w13_scale + u_row_idx * row_scales;
        const float outer_s = ldg_f32(w13_outer_scale + eid);

        for (int j_base = j_start; j_base < j_end; j_base += tile_m_cap) {
            int n_tile = j_end - j_base;
            if (n_tile > tile_m_cap) n_tile = tile_m_cap;

            if (n_tile == 1) {
                if (row < inter_size) {
                    const int tok0 =
                        static_cast<int>(ldg_i32(sorted_job_ids + j_base)) / top_k;
                    float acc_g = 0.0f;
                    float acc_u = 0.0f;
                    nvfp4_m1_tile_dot_dual<ALIGNED_32>(
                        wg_row, wu_row, sg_row, su_row, x_ptr,
                        static_cast<int64_t>(tok0) * hidden_size, hidden_size,
                        x_dtype_code, lane, acc_g, acc_u);
                    acc_g = warp_sum_f32(acc_g);
                    acc_u = warp_sum_f32(acc_u);
                    if (lane == 0) {
                        const int64_t sj = static_cast<int64_t>(j_base);
                        mid_out[sj * inter_size + row] = apply_act_mul<ACT_KIND>(
                            __fmul_rn(acc_g, outer_s), __fmul_rn(acc_u, outer_s),
                            gate_cap, up_cap);
                    }
                }
            } else {
                if (tid < n_tile) {
                    sh_toks[tid] =
                        static_cast<int>(ldg_i32(sorted_job_ids + j_base + tid)) / top_k;
                }
                __syncthreads();

                auto stage_x_tile = [&](int nt_cur, int k_base, int tile_k) {
                    if constexpr (PACKED_16B_SMEM) {
                        load_x_tile_swz_u2_smem<NVFP4_SMALL_M_GU_THREADS>(
                            x_ptr, sh_toks, nt_cur, k_base, tile_k, hidden_size,
                            reinterpret_cast<uint2*>(sh_x_raw), tid);
                    } else {
                        load_x_tile_swz_smem<NVFP4_SMALL_M_GU_THREADS>(
                            x_ptr, sh_toks, nt_cur, k_base, tile_k, hidden_size,
                            x_dtype_code, reinterpret_cast<float4*>(sh_x_raw), tid);
                    }
                };

                if (n_tile == 2) {
                    float acc_g[2] = {0.0f, 0.0f};
                    float acc_u[2] = {0.0f, 0.0f};
                    for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
                        int tile_k = hidden_size - k_base;
                        if (tile_k > K_TILE) tile_k = K_TILE;
                        stage_x_tile(2, k_base, tile_k);
                        __syncthreads();
                        if (row < inter_size) {
                            nvfp4_grouped_smem_dot_dual<2, true, ALIGNED_32, PACKED_16B_SMEM>(
                                wg_row, wu_row, sg_row, su_row, sh_x_raw,
                                k_base, tile_k, 2, x_dtype_code, lane, acc_g, acc_u);
                        }
                        if (k_base + K_TILE < hidden_size) {
                            __syncthreads();
                        }
                    }
                    if (row < inter_size) {
                        #pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const float g_sum = warp_sum_f32(acc_g[t]);
                            const float u_sum = warp_sum_f32(acc_u[t]);
                            if (lane == 0) {
                                const int64_t sj = static_cast<int64_t>(j_base + t);
                                mid_out[sj * inter_size + row] = apply_act_mul<ACT_KIND>(
                                    __fmul_rn(g_sum, outer_s), __fmul_rn(u_sum, outer_s),
                                    gate_cap, up_cap);
                            }
                        }
                    }
                } else if (n_tile <= 4) {
                    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
                        int tile_k = hidden_size - k_base;
                        if (tile_k > K_TILE) tile_k = K_TILE;
                        stage_x_tile(n_tile, k_base, tile_k);
                        __syncthreads();
                        if (row < inter_size) {
                            nvfp4_grouped_smem_dot_dual<4, false, ALIGNED_32, PACKED_16B_SMEM>(
                                wg_row, wu_row, sg_row, su_row, sh_x_raw,
                                k_base, tile_k, n_tile, x_dtype_code, lane, acc_g, acc_u);
                        }
                        if (k_base + K_TILE < hidden_size) {
                            __syncthreads();
                        }
                    }
                    if (row < inter_size) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < n_tile) {
                                const float g_sum = warp_sum_f32(acc_g[t]);
                                const float u_sum = warp_sum_f32(acc_u[t]);
                                if (lane == 0) {
                                    const int64_t sj = static_cast<int64_t>(j_base + t);
                                    mid_out[sj * inter_size + row] = apply_act_mul<ACT_KIND>(
                                        __fmul_rn(g_sum, outer_s), __fmul_rn(u_sum, outer_s),
                                        gate_cap, up_cap);
                                }
                            }
                        }
                    }
                } else {
                    float acc_g[GROUPED_TILE_M];
                    float acc_u[GROUPED_TILE_M];
                    #pragma unroll
                    for (int t = 0; t < GROUPED_TILE_M; ++t) {
                        acc_g[t] = 0.0f;
                        acc_u[t] = 0.0f;
                    }
                    for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
                        int tile_k = hidden_size - k_base;
                        if (tile_k > K_TILE) tile_k = K_TILE;
                        stage_x_tile(n_tile, k_base, tile_k);
                        __syncthreads();
                        if (row < inter_size) {
                            nvfp4_grouped_smem_dot_dual<
                                GROUPED_TILE_M, false, ALIGNED_32, PACKED_16B_SMEM>(
                                wg_row, wu_row, sg_row, su_row, sh_x_raw,
                                k_base, tile_k, n_tile, x_dtype_code, lane, acc_g, acc_u);
                        }
                        if (k_base + K_TILE < hidden_size) {
                            __syncthreads();
                        }
                    }
                    if (row < inter_size) {
                        #pragma unroll
                        for (int t = 0; t < GROUPED_TILE_M; ++t) {
                            if (t < n_tile) {
                                const float g_sum = warp_sum_f32(acc_g[t]);
                                const float u_sum = warp_sum_f32(acc_u[t]);
                                if (lane == 0) {
                                    const int64_t sj = static_cast<int64_t>(j_base + t);
                                    mid_out[sj * inter_size + row] = apply_act_mul<ACT_KIND>(
                                        __fmul_rn(g_sum, outer_s), __fmul_rn(u_sum, outer_s),
                                        gate_cap, up_cap);
                                }
                            }
                        }
                    }
                }

                if (j_base + tile_m_cap < j_end || act_i + static_cast<int>(gridDim.y) < n_act) {
                    __syncthreads();
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 8)
nvfp4_moe_down_grouped_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    float* __restrict__ job_out,
    int hidden_size,
    int inter_size) {
    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int row_blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base =
        row_blk * SMALL_M_DN_ROWS_PER_CTA + warp_id * SMALL_M_DN_ROWS_PER_WARP;
    if (row_base >= hidden_size) {
        nvfp4_pdl_trigger_launch_completion();
        return;
    }

    int n_rows = hidden_size - row_base;
    if (n_rows > SMALL_M_DN_ROWS_PER_WARP) n_rows = SMALL_M_DN_ROWS_PER_WARP;
    const bool vec2_out = (n_rows == 2) && ((hidden_size & 1) == 0);
    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);

    for (int act_i = static_cast<int>(blockIdx.y);
         act_i < n_act;
         act_i += static_cast<int>(gridDim.y)) {
        const int eid = active_experts[act_i];
        const int j_start = static_cast<int>(expert_offsets[eid]);
        const int j_end = static_cast<int>(expert_offsets[eid + 1]);
        if (j_start >= j_end) {
            continue;
        }

        const int64_t w_row_idx0 = static_cast<int64_t>(eid) * hidden_size + row_base;
        const uint8_t* __restrict__ w_row0 = w2_packed + w_row_idx0 * row_bytes;
        const uint8_t* __restrict__ s_row0 = w2_scale + w_row_idx0 * row_scales;
        const float outer_s = ldg_f32(w2_outer_scale + eid);

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (n_tile == 1) {
                float acc[2][1];
                nvfp4_grouped_direct_dot_single<2, 1, true, ALIGNED_32>(
                    w_row0, s_row0, row_bytes, row_scales, n_rows,
                    mid_in, j_base, 1, inter_size, lane, acc);
                const float s0 = warp_sum_f32(acc[0][0]);
                const float s1 = warp_sum_f32(acc[1][0]);
                if (lane == 0) {
                    const int64_t job_idx = static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base));
                    float* out_ptr = job_out + job_idx * hidden_size + row_base;
                    if (vec2_out) {
                        *reinterpret_cast<float2*>(out_ptr) = make_float2(
                            __fmul_rn(s0, outer_s), __fmul_rn(s1, outer_s));
                    } else {
                        out_ptr[0] = __fmul_rn(s0, outer_s);
                        if (n_rows > 1) out_ptr[1] = __fmul_rn(s1, outer_s);
                    }
                }
            } else if (n_tile == 2) {
                float acc[2][2];
                nvfp4_grouped_direct_dot_single<2, 2, true, ALIGNED_32>(
                    w_row0, s_row0, row_bytes, row_scales, n_rows,
                    mid_in, j_base, 2, inter_size, lane, acc);
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float s0 = warp_sum_f32(acc[0][t]);
                    const float s1 = warp_sum_f32(acc[1][t]);
                    if (lane == 0) {
                        const int64_t job_idx =
                            static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                        float* out_ptr = job_out + job_idx * hidden_size + row_base;
                        if (vec2_out) {
                            *reinterpret_cast<float2*>(out_ptr) = make_float2(
                                __fmul_rn(s0, outer_s), __fmul_rn(s1, outer_s));
                        } else {
                            out_ptr[0] = __fmul_rn(s0, outer_s);
                            if (n_rows > 1) out_ptr[1] = __fmul_rn(s1, outer_s);
                        }
                    }
                }
            } else if (n_tile <= 4) {
                float acc[2][4];
                nvfp4_grouped_direct_dot_single<2, 4, false, ALIGNED_32>(
                    w_row0, s_row0, row_bytes, row_scales, n_rows,
                    mid_in, j_base, n_tile, inter_size, lane, acc);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_tile) {
                        const float s0 = warp_sum_f32(acc[0][t]);
                        const float s1 = warp_sum_f32(acc[1][t]);
                        if (lane == 0) {
                            const int64_t job_idx =
                                static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                            float* out_ptr = job_out + job_idx * hidden_size + row_base;
                            if (vec2_out) {
                                *reinterpret_cast<float2*>(out_ptr) = make_float2(
                                    __fmul_rn(s0, outer_s), __fmul_rn(s1, outer_s));
                            } else {
                                out_ptr[0] = __fmul_rn(s0, outer_s);
                                if (n_rows > 1) out_ptr[1] = __fmul_rn(s1, outer_s);
                            }
                        }
                    }
                }
            } else {
                float acc[2][GROUPED_TILE_M];
                nvfp4_grouped_direct_dot_single<2, GROUPED_TILE_M, false, ALIGNED_32>(
                    w_row0, s_row0, row_bytes, row_scales, n_rows,
                    mid_in, j_base, n_tile, inter_size, lane, acc);
                #pragma unroll
                for (int t = 0; t < GROUPED_TILE_M; ++t) {
                    if (t < n_tile) {
                        const float s0 = warp_sum_f32(acc[0][t]);
                        const float s1 = warp_sum_f32(acc[1][t]);
                        if (lane == 0) {
                            const int64_t job_idx =
                                static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                            float* out_ptr = job_out + job_idx * hidden_size + row_base;
                            if (vec2_out) {
                                *reinterpret_cast<float2*>(out_ptr) = make_float2(
                                    __fmul_rn(s0, outer_s), __fmul_rn(s1, outer_s));
                            } else {
                                out_ptr[0] = __fmul_rn(s0, outer_s);
                                if (n_rows > 1) out_ptr[1] = __fmul_rn(s1, outer_s);
                            }
                        }
                    }
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// MXFP8 inner dot-product primitives and zero-idle-lane M == 1 tile helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot4_fp8_f4(uint32_t w_u32, float4 xv) {
#if MATE_NVFP4_HAS_PTX_E4M3
    const uint32_t nan_bits = ((w_u32 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
    const uint32_t mask = (nan_bits >> 7) * 0xFFu;
    const uint32_t clean = w_u32 & ~mask;
    uint32_t h0_bits, h1_bits;
    asm(
        "{\n\t"
        ".reg .b16 lo16, hi16;\n\t"
        "mov.b32 {lo16, hi16}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, lo16;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, hi16;\n\t"
        "}\n"
        : "=r"(h0_bits), "=r"(h1_bits)
        : "r"(clean));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0_bits));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1_bits));
    float acc = f0.x * xv.x;
    acc = fmaf(f0.y, xv.y, acc);
    acc = fmaf(f1.x, xv.z, acc);
    acc = fmaf(f1.y, xv.w, acc);
    return acc;
#else
    float acc = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w_u32 & 0xFFu)) * xv.x;
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 8) & 0xFFu)), xv.y, acc);
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 16) & 0xFFu)), xv.z, acc);
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 24) & 0xFFu)), xv.w, acc);
    return acc;
#endif
}

// Zero-SMEM L1-direct MXFP8 dual (gate + up) single-token dot product.
// Used by M == 1 gate_up_m1 and M = 2..8 gate_up_grouped (n_tile == 1).
template <bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_m1_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const void* __restrict__ x_ptr,
    int64_t row_off,
    int hidden_size,
    int x_dtype_code,
    int lane,
    float& acc_g,
    float& acc_u) {
    if constexpr (ALIGNED_16) {
        const int n_full = hidden_size >> 10;
        int rel = n_full << 10;
        if (n_full > 0) {
            const bool has_tail256 = ((hidden_size - rel) == 256);
            uint2 vg_tail = make_uint2(0u, 0u);
            uint2 vu_tail = make_uint2(0u, 0u);
            float sg_tail = 0.0f;
            float su_tail = 0.0f;

            int col0 = lane * 32;
            uint4 vg0 = ldg_weight_u4(wg_row + col0);
            uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
            uint4 vu0 = ldg_weight_u4(wu_row + col0);
            uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);
            float sg = ue8m0_to_f32(ldg_u8(sg_row + (col0 >> 5)));
            float su = ue8m0_to_f32(ldg_u8(su_row + (col0 >> 5)));

            for (int c = 0; c < n_full; ++c) {
                uint4 n_vg0, n_vg1, n_vu0, n_vu1;
                float n_sg = 0.0f;
                float n_su = 0.0f;
                if (c + 1 < n_full) {
                    const int ncol = col0 + K_TILE;
                    n_vg0 = ldg_weight_u4(wg_row + ncol);
                    n_vg1 = ldg_weight_u4(wg_row + ncol + 16);
                    n_vu0 = ldg_weight_u4(wu_row + ncol);
                    n_vu1 = ldg_weight_u4(wu_row + ncol + 16);
                    n_sg = ue8m0_to_f32(ldg_u8(sg_row + (ncol >> 5)));
                    n_su = ue8m0_to_f32(ldg_u8(su_row + (ncol >> 5)));
                } else if (has_tail256) {
                    const int tcol = rel + lane * 8;
                    vg_tail = ldg_weight_u2(wg_row + tcol);
                    vu_tail = ldg_weight_u2(wu_row + tcol);
                    sg_tail = ue8m0_to_f32(ldg_u8(sg_row + (tcol >> 5)));
                    su_tail = ue8m0_to_f32(ldg_u8(su_row + (tcol >> 5)));
                }

                const int64_t x_col = row_off + col0;
                float dg_lo, du_lo, dg_hi, du_hi;
                {
                    const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                    const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                    const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                    const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                    dg_lo = dot4_fp8_f4(vg0.x, x0) + dot4_fp8_f4(vg0.y, x1) +
                            dot4_fp8_f4(vg0.z, x2) + dot4_fp8_f4(vg0.w, x3);
                    du_lo = dot4_fp8_f4(vu0.x, x0) + dot4_fp8_f4(vu0.y, x1) +
                            dot4_fp8_f4(vu0.z, x2) + dot4_fp8_f4(vu0.w, x3);
                }
                {
                    const float4 x4 = load_typed_f4(x_ptr, x_col + 16, x_dtype_code);
                    const float4 x5 = load_typed_f4(x_ptr, x_col + 20, x_dtype_code);
                    const float4 x6 = load_typed_f4(x_ptr, x_col + 24, x_dtype_code);
                    const float4 x7 = load_typed_f4(x_ptr, x_col + 28, x_dtype_code);
                    dg_hi = dot4_fp8_f4(vg1.x, x4) + dot4_fp8_f4(vg1.y, x5) +
                            dot4_fp8_f4(vg1.z, x6) + dot4_fp8_f4(vg1.w, x7);
                    du_hi = dot4_fp8_f4(vu1.x, x4) + dot4_fp8_f4(vu1.y, x5) +
                            dot4_fp8_f4(vu1.z, x6) + dot4_fp8_f4(vu1.w, x7);
                }
                acc_g = fmaf(dg_lo + dg_hi, sg, acc_g);
                acc_u = fmaf(du_lo + du_hi, su, acc_u);

                if (c + 1 < n_full) {
                    col0 += K_TILE;
                    vg0 = n_vg0;
                    vg1 = n_vg1;
                    vu0 = n_vu0;
                    vu1 = n_vu1;
                    sg = n_sg;
                    su = n_su;
                }
            }
            if (has_tail256) {
                const int64_t x_col = row_off + rel + lane * 8;
                const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                acc_g = fmaf(dot4_fp8_f4(vg_tail.x, x0) + dot4_fp8_f4(vg_tail.y, x1), sg_tail, acc_g);
                acc_u = fmaf(dot4_fp8_f4(vu_tail.x, x0) + dot4_fp8_f4(vu_tail.y, x1), su_tail, acc_u);
                return;
            }
            if (rel == hidden_size) {
                return;
            }
        }

        if (hidden_size - rel >= 512) {
            const int col = rel + lane * 16;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint4 vg = ldg_weight_u4(wg_row + col);
            const uint4 vu = ldg_weight_u4(wu_row + col);
            const int64_t x_col = row_off + col;
            const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
            const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
            const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
            const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
            const float dg = dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1) +
                             dot4_fp8_f4(vg.z, x2) + dot4_fp8_f4(vg.w, x3);
            const float du = dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1) +
                             dot4_fp8_f4(vu.z, x2) + dot4_fp8_f4(vu.w, x3);
            acc_g = fmaf(dg, sg, acc_g);
            acc_u = fmaf(du, su, acc_u);
            rel += 512;
        }
        if (hidden_size - rel >= 256) {
            const int col = rel + lane * 8;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint2 vg = ldg_weight_u2(wg_row + col);
            const uint2 vu = ldg_weight_u2(wu_row + col);
            const int64_t x_col = row_off + col;
            const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
            const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
            acc_g = fmaf(dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1), sg, acc_g);
            acc_u = fmaf(dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1), su, acc_u);
            rel += 256;
        }
        if (hidden_size - rel >= 128) {
            const int col = rel + lane * 4;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint32_t vg = ldg_weight_u32(wg_row + col);
            const uint32_t vu = ldg_weight_u32(wu_row + col);
            const float4 x0 = load_typed_f4(x_ptr, row_off + col, x_dtype_code);
            acc_g = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g);
            acc_u = fmaf(dot4_fp8_f4(vu, x0), su, acc_u);
            rel += 128;
        }
        if (rel < hidden_size) {
            const int col = rel + lane * 4;
            if (col < hidden_size) {
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
                const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
                const uint32_t vg = ldg_weight_u32(wg_row + col);
                const uint32_t vu = ldg_weight_u32(wu_row + col);
                const float4 x0 = load_typed_f4(x_ptr, row_off + col, x_dtype_code);
                acc_g = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g);
                acc_u = fmaf(dot4_fp8_f4(vu, x0), su, acc_u);
            }
        }
    } else {
        for (int rel = 0; rel < hidden_size; rel += K_TILE) {
            const int col0 = rel + lane * 32;
            if (col0 < hidden_size) {
                const int sc_col = col0 >> 5;
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
                const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
                int rem = hidden_size - col0;
                if (rem > 32) rem = 32;
                float dg = 0.0f;
                float du = 0.0f;
                for (int i = 0; i < rem; ++i) {
                    const float xv = load_typed_f32(x_ptr, row_off + col0 + i, x_dtype_code);
                    dg = fmaf(fp8_e4m3fn_to_f32(ldg_u8(wg_row + col0 + i)), xv, dg);
                    du = fmaf(fp8_e4m3fn_to_f32(ldg_u8(wu_row + col0 + i)), xv, du);
                }
                acc_g = fmaf(dg, sg, acc_g);
                acc_u = fmaf(du, su, acc_u);
            }
        }
    }
}

// Zero-SMEM L1-direct MXFP8 single-row dot product (for down projection).
// Used by M == 1 down_reduce_m1/down_m1.
template <bool ALIGNED_16>
__device__ __forceinline__ float mxfp8_m1_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float* __restrict__ mid_row,
    int inter_size,
    int lane) {
    float acc = 0.0f;
    if constexpr (ALIGNED_16) {
        if (inter_size == 1152) {
            // Fast overlapped path for F=1152 = 1024 + 128.
            const int col0 = lane * 32;
            const int col_r = 1024 + lane * 4;
            const uint4 vw0 = ldg_weight_u4(w_row + col0);
            const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
            const uint32_t vw_r = ldg_weight_u32(w_row + col_r);
            const float sc0 = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
            const float sc_r = ue8m0_to_f32(ldg_u8(s_row + (col_r >> 5)));
            const float d_lo =
                dot4_fp8_f4(vw0.x, ldg_f4(mid_row + col0 + 0)) +
                dot4_fp8_f4(vw0.y, ldg_f4(mid_row + col0 + 4)) +
                dot4_fp8_f4(vw0.z, ldg_f4(mid_row + col0 + 8)) +
                dot4_fp8_f4(vw0.w, ldg_f4(mid_row + col0 + 12));
            const float d_hi =
                dot4_fp8_f4(vw1.x, ldg_f4(mid_row + col0 + 16)) +
                dot4_fp8_f4(vw1.y, ldg_f4(mid_row + col0 + 20)) +
                dot4_fp8_f4(vw1.z, ldg_f4(mid_row + col0 + 24)) +
                dot4_fp8_f4(vw1.w, ldg_f4(mid_row + col0 + 28));
            acc = fmaf(d_lo + d_hi, sc0, acc);
            const float dr = dot4_fp8_f4(vw_r, ldg_f4(mid_row + col_r));
            return fmaf(dr, sc_r, acc);
        }

        int rel = 0;
        const int n_full = inter_size >> 10;
        if (n_full > 0) {
            int col0 = lane * 32;
            uint4 vw0 = ldg_weight_u4(w_row + col0);
            uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
            float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));

            for (int c = 0; c < n_full; ++c) {
                uint4 n_vw0, n_vw1;
                float n_sc = 0.0f;
                if (c + 1 < n_full) {
                    const int ncol = col0 + K_TILE;
                    n_vw0 = ldg_weight_u4(w_row + ncol);
                    n_vw1 = ldg_weight_u4(w_row + ncol + 16);
                    n_sc = ue8m0_to_f32(ldg_u8(s_row + (ncol >> 5)));
                }
                const float d_lo =
                    dot4_fp8_f4(vw0.x, ldg_f4(mid_row + col0 + 0)) +
                    dot4_fp8_f4(vw0.y, ldg_f4(mid_row + col0 + 4)) +
                    dot4_fp8_f4(vw0.z, ldg_f4(mid_row + col0 + 8)) +
                    dot4_fp8_f4(vw0.w, ldg_f4(mid_row + col0 + 12));
                const float d_hi =
                    dot4_fp8_f4(vw1.x, ldg_f4(mid_row + col0 + 16)) +
                    dot4_fp8_f4(vw1.y, ldg_f4(mid_row + col0 + 20)) +
                    dot4_fp8_f4(vw1.z, ldg_f4(mid_row + col0 + 24)) +
                    dot4_fp8_f4(vw1.w, ldg_f4(mid_row + col0 + 28));
                acc = fmaf(d_lo + d_hi, sc, acc);
                if (c + 1 < n_full) {
                    col0 += K_TILE;
                    vw0 = n_vw0;
                    vw1 = n_vw1;
                    sc = n_sc;
                }
            }
            rel = n_full << 10;
            if (rel == inter_size) {
                return acc;
            }
        }

        if (inter_size - rel >= 512) {
            const int col = rel + lane * 16;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint4 vw = ldg_weight_u4(w_row + col);
            const float d =
                dot4_fp8_f4(vw.x, ldg_f4(mid_row + col + 0)) +
                dot4_fp8_f4(vw.y, ldg_f4(mid_row + col + 4)) +
                dot4_fp8_f4(vw.z, ldg_f4(mid_row + col + 8)) +
                dot4_fp8_f4(vw.w, ldg_f4(mid_row + col + 12));
            acc = fmaf(d, sc, acc);
            rel += 512;
        }
        if (inter_size - rel >= 256) {
            const int col = rel + lane * 8;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint2 vw = ldg_weight_u2(w_row + col);
            acc = fmaf(
                dot4_fp8_f4(vw.x, ldg_f4(mid_row + col + 0)) +
                dot4_fp8_f4(vw.y, ldg_f4(mid_row + col + 4)),
                sc, acc);
            rel += 256;
        }
        if (inter_size - rel >= 128) {
            const int col = rel + lane * 4;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint32_t vw = ldg_weight_u32(w_row + col);
            acc = fmaf(dot4_fp8_f4(vw, ldg_f4(mid_row + col)), sc, acc);
            rel += 128;
        }
        if (rel < inter_size) {
            const int col = rel + lane * 4;
            if (col < inter_size) {
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
                const uint32_t vw = ldg_weight_u32(w_row + col);
                acc = fmaf(dot4_fp8_f4(vw, ldg_f4(mid_row + col)), sc, acc);
            }
        }
    } else {
        for (int rel = 0; rel < inter_size; rel += K_TILE) {
            const int col0 = rel + lane * 32;
            if (col0 < inter_size) {
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
                int rem = inter_size - col0;
                if (rem > 32) rem = 32;
                float d = 0.0f;
                for (int i = 0; i < rem; ++i) {
                    d = fmaf(fp8_e4m3fn_to_f32(ldg_u8(w_row + col0 + i)),
                             ldg_f32(mid_row + col0 + i), d);
                }
                acc = fmaf(d, sc, acc);
            }
        }
    }
    return acc;
}

// Zero-SMEM L1-direct MXFP8 dual (gate + up) multi-token dot product for 2 <= M <= 8.
// Preserves the exact scale-after-32 accumulation order of mxfp8_m1_tile_dot_dual.
template <int MAX_T, bool EXACT_N, bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_grouped_direct_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ toks,
    int n_tile,
    int hidden_size,
    int x_dtype_code,
    int lane,
    float acc_g[MAX_T],
    float acc_u[MAX_T]) {
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    if constexpr (ALIGNED_16) {
        const int n_full = hidden_size >> 10;
        int rel = n_full << 10;
        for (int c = 0; c < n_full; ++c) {
            const int col0 = (c << 10) + lane * 32;
            const int sc_col = col0 >> 5;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
            const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
            const uint4 vg0 = ldg_weight_u4(wg_row + col0);
            const uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
            const uint4 vu0 = ldg_weight_u4(wu_row + col0);
            const uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const int64_t x_col = static_cast<int64_t>(toks[t]) * hidden_size + col0;
                    float dg_lo, du_lo, dg_hi, du_hi;
                    {
                        const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                        const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                        const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                        const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                        dg_lo = dot4_fp8_f4(vg0.x, x0) + dot4_fp8_f4(vg0.y, x1) +
                                dot4_fp8_f4(vg0.z, x2) + dot4_fp8_f4(vg0.w, x3);
                        du_lo = dot4_fp8_f4(vu0.x, x0) + dot4_fp8_f4(vu0.y, x1) +
                                dot4_fp8_f4(vu0.z, x2) + dot4_fp8_f4(vu0.w, x3);
                    }
                    {
                        const float4 x4 = load_typed_f4(x_ptr, x_col + 16, x_dtype_code);
                        const float4 x5 = load_typed_f4(x_ptr, x_col + 20, x_dtype_code);
                        const float4 x6 = load_typed_f4(x_ptr, x_col + 24, x_dtype_code);
                        const float4 x7 = load_typed_f4(x_ptr, x_col + 28, x_dtype_code);
                        dg_hi = dot4_fp8_f4(vg1.x, x4) + dot4_fp8_f4(vg1.y, x5) +
                                dot4_fp8_f4(vg1.z, x6) + dot4_fp8_f4(vg1.w, x7);
                        du_hi = dot4_fp8_f4(vu1.x, x4) + dot4_fp8_f4(vu1.y, x5) +
                                dot4_fp8_f4(vu1.z, x6) + dot4_fp8_f4(vu1.w, x7);
                    }
                    acc_g[t] = fmaf(dg_lo + dg_hi, sg, acc_g[t]);
                    acc_u[t] = fmaf(du_lo + du_hi, su, acc_u[t]);
                }
            }
        }

        if (rel >= hidden_size) {
            return;
        }

        if (hidden_size - rel >= 512) {
            const int col = rel + lane * 16;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint4 vg = ldg_weight_u4(wg_row + col);
            const uint4 vu = ldg_weight_u4(wu_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const int64_t x_col = static_cast<int64_t>(toks[t]) * hidden_size + col;
                    const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                    const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                    const float4 x2 = load_typed_f4(x_ptr, x_col + 8, x_dtype_code);
                    const float4 x3 = load_typed_f4(x_ptr, x_col + 12, x_dtype_code);
                    const float dg = dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1) +
                                     dot4_fp8_f4(vg.z, x2) + dot4_fp8_f4(vg.w, x3);
                    const float du = dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1) +
                                     dot4_fp8_f4(vu.z, x2) + dot4_fp8_f4(vu.w, x3);
                    acc_g[t] = fmaf(dg, sg, acc_g[t]);
                    acc_u[t] = fmaf(du, su, acc_u[t]);
                }
            }
            rel += 512;
        }
        if (hidden_size - rel >= 256) {
            const int col = rel + lane * 8;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint2 vg = ldg_weight_u2(wg_row + col);
            const uint2 vu = ldg_weight_u2(wu_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const int64_t x_col = static_cast<int64_t>(toks[t]) * hidden_size + col;
                    const float4 x0 = load_typed_f4(x_ptr, x_col + 0, x_dtype_code);
                    const float4 x1 = load_typed_f4(x_ptr, x_col + 4, x_dtype_code);
                    acc_g[t] = fmaf(dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1), sg, acc_g[t]);
                    acc_u[t] = fmaf(dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1), su, acc_u[t]);
                }
            }
            rel += 256;
        }
        if (hidden_size - rel >= 128) {
            const int col = rel + lane * 4;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint32_t vg = ldg_weight_u32(wg_row + col);
            const uint32_t vu = ldg_weight_u32(wu_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const int64_t x_col = static_cast<int64_t>(toks[t]) * hidden_size + col;
                    const float4 x0 = load_typed_f4(x_ptr, x_col, x_dtype_code);
                    acc_g[t] = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g[t]);
                    acc_u[t] = fmaf(dot4_fp8_f4(vu, x0), su, acc_u[t]);
                }
            }
            rel += 128;
        }
        if (rel < hidden_size) {
            const int col = rel + lane * 4;
            if (col < hidden_size) {
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
                const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
                const uint32_t vg = ldg_weight_u32(wg_row + col);
                const uint32_t vu = ldg_weight_u32(wu_row + col);
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_N || t < n_tile) {
                        const int64_t x_col = static_cast<int64_t>(toks[t]) * hidden_size + col;
                        const float4 x0 = load_typed_f4(x_ptr, x_col, x_dtype_code);
                        acc_g[t] = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g[t]);
                        acc_u[t] = fmaf(dot4_fp8_f4(vu, x0), su, acc_u[t]);
                    }
                }
            }
        }
    } else {
        for (int rel = 0; rel < hidden_size; rel += K_TILE) {
            const int col0 = rel + lane * 32;
            if (col0 < hidden_size) {
                const int sc_col = col0 >> 5;
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
                const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
                int rem = hidden_size - col0;
                if (rem > 32) rem = 32;
                float dg[MAX_T];
                float du[MAX_T];
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    dg[t] = 0.0f;
                    du[t] = 0.0f;
                }
                for (int i = 0; i < rem; ++i) {
                    const float wgv = fp8_e4m3fn_to_f32(ldg_u8(wg_row + col0 + i));
                    const float wuv = fp8_e4m3fn_to_f32(ldg_u8(wu_row + col0 + i));
                    #pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (EXACT_N || t < n_tile) {
                            const float xv = load_typed_f32(
                                x_ptr, static_cast<int64_t>(toks[t]) * hidden_size + col0 + i,
                                x_dtype_code);
                            dg[t] = fmaf(wgv, xv, dg[t]);
                            du[t] = fmaf(wuv, xv, du[t]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_N || t < n_tile) {
                        acc_g[t] = fmaf(dg[t], sg, acc_g[t]);
                        acc_u[t] = fmaf(du[t], su, acc_u[t]);
                    }
                }
            }
        }
    }
}

// Zero-SMEM L1-direct MXFP8 single-row multi-token dot product for 2 <= M <= 8 (down projection).
// Preserves the exact scale-after-32 accumulation order of mxfp8_m1_tile_dot_single.
template <int MAX_T, bool EXACT_N, bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_grouped_direct_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float* __restrict__ mid_in,
    int j_base,
    int n_tile,
    int inter_size,
    int lane,
    float acc[MAX_T]) {
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (ALIGNED_16) {
        const int n_full = inter_size >> 10;
        int rel = n_full << 10;
        for (int c = 0; c < n_full; ++c) {
            const int col0 = (c << 10) + lane * 32;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
            const uint4 vw0 = ldg_weight_u4(w_row + col0);
            const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col0;
                    const float d_lo =
                        dot4_fp8_f4(vw0.x, ldg_f4(mid_row + 0)) +
                        dot4_fp8_f4(vw0.y, ldg_f4(mid_row + 4)) +
                        dot4_fp8_f4(vw0.z, ldg_f4(mid_row + 8)) +
                        dot4_fp8_f4(vw0.w, ldg_f4(mid_row + 12));
                    const float d_hi =
                        dot4_fp8_f4(vw1.x, ldg_f4(mid_row + 16)) +
                        dot4_fp8_f4(vw1.y, ldg_f4(mid_row + 20)) +
                        dot4_fp8_f4(vw1.z, ldg_f4(mid_row + 24)) +
                        dot4_fp8_f4(vw1.w, ldg_f4(mid_row + 28));
                    acc[t] = fmaf(d_lo + d_hi, sc, acc[t]);
                }
            }
        }

        if (rel >= inter_size) {
            return;
        }

        if (inter_size - rel >= 512) {
            const int col = rel + lane * 16;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint4 vw = ldg_weight_u4(w_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    const float d =
                        dot4_fp8_f4(vw.x, ldg_f4(mid_row + 0)) +
                        dot4_fp8_f4(vw.y, ldg_f4(mid_row + 4)) +
                        dot4_fp8_f4(vw.z, ldg_f4(mid_row + 8)) +
                        dot4_fp8_f4(vw.w, ldg_f4(mid_row + 12));
                    acc[t] = fmaf(d, sc, acc[t]);
                }
            }
            rel += 512;
        }
        if (inter_size - rel >= 256) {
            const int col = rel + lane * 8;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint2 vw = ldg_weight_u2(w_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    acc[t] = fmaf(
                        dot4_fp8_f4(vw.x, ldg_f4(mid_row + 0)) +
                        dot4_fp8_f4(vw.y, ldg_f4(mid_row + 4)),
                        sc, acc[t]);
                }
            }
            rel += 256;
        }
        if (inter_size - rel >= 128) {
            const int col = rel + lane * 4;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint32_t vw = ldg_weight_u32(w_row + col);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    acc[t] = fmaf(dot4_fp8_f4(vw, ldg_f4(mid_row)), sc, acc[t]);
                }
            }
            rel += 128;
        }
        if (rel < inter_size) {
            const int col = rel + lane * 4;
            if (col < inter_size) {
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
                const uint32_t vw = ldg_weight_u32(w_row + col);
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_N || t < n_tile) {
                        const float* __restrict__ mid_row =
                            mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                        acc[t] = fmaf(dot4_fp8_f4(vw, ldg_f4(mid_row)), sc, acc[t]);
                    }
                }
            }
        }
    } else {
        for (int rel = 0; rel < inter_size; rel += K_TILE) {
            const int col0 = rel + lane * 32;
            if (col0 < inter_size) {
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
                int rem = inter_size - col0;
                if (rem > 32) rem = 32;
                float d[MAX_T];
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    d[t] = 0.0f;
                }
                for (int i = 0; i < rem; ++i) {
                    const float wv = fp8_e4m3fn_to_f32(ldg_u8(w_row + col0 + i));
                    #pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (EXACT_N || t < n_tile) {
                            const float mv = ldg_f32(
                                mid_in + static_cast<int64_t>(j_base + t) * inter_size + col0 + i);
                            d[t] = fmaf(wv, mv, d[t]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_N || t < n_tile) {
                        acc[t] = fmaf(d[t], sc, acc[t]);
                    }
                }
            }
        }
    }
}

// Multi-row (R rows/warp) MXFP8 single-row dot product for 2 <= M <= 8 (down projection).
// Loads mid_in once per token and dots against R consecutive rows in exact M == 1 order.
template <int R, int MAX_T, bool EXACT_N, bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_grouped_direct_dot_single_multi(
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ s_exp,
    int row_base,
    int hidden_size,
    int scale_cols,
    int scale_row_shift,
    const float* __restrict__ mid_in,
    int j_base,
    int n_tile,
    int inter_size,
    int lane,
    float acc[R][MAX_T]) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    if constexpr (ALIGNED_16) {
        int n_rows = hidden_size - row_base;
        if (n_rows > R) n_rows = R;

        const int n_full = inter_size >> 10;
        int rel = n_full << 10;
        for (int c = 0; c < n_full; ++c) {
            const int col0 = (c << 10) + lane * 32;
            const int sc_col = col0 >> 5;
            float sc[R];
            uint4 vw0[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                const uint8_t* __restrict__ s_r =
                    s_exp + static_cast<int64_t>((row_base + rr) >> scale_row_shift) * scale_cols;
                sc[r] = ue8m0_to_f32(ldg_u8(s_r + sc_col));
                vw0[r] = ldg_weight_u4(w_row0 + static_cast<int64_t>(rr) * inter_size + col0);
            }

            float d_lo[R][MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col0;
                    const float4 m0 = ldg_f4(mid_row + 0);
                    const float4 m1 = ldg_f4(mid_row + 4);
                    const float4 m2 = ldg_f4(mid_row + 8);
                    const float4 m3 = ldg_f4(mid_row + 12);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d_lo[r][t] = dot4_fp8_f4(vw0[r].x, m0) + dot4_fp8_f4(vw0[r].y, m1) +
                                     dot4_fp8_f4(vw0[r].z, m2) + dot4_fp8_f4(vw0[r].w, m3);
                    }
                }
            }

            uint4 vw1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                vw1[r] = ldg_weight_u4(w_row0 + static_cast<int64_t>(rr) * inter_size + col0 + 16);
            }

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col0;
                    const float4 m4 = ldg_f4(mid_row + 16);
                    const float4 m5 = ldg_f4(mid_row + 20);
                    const float4 m6 = ldg_f4(mid_row + 24);
                    const float4 m7 = ldg_f4(mid_row + 28);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float d_hi = dot4_fp8_f4(vw1[r].x, m4) + dot4_fp8_f4(vw1[r].y, m5) +
                                           dot4_fp8_f4(vw1[r].z, m6) + dot4_fp8_f4(vw1[r].w, m7);
                        acc[r][t] = fmaf(d_lo[r][t] + d_hi, sc[r], acc[r][t]);
                    }
                }
            }
        }

        if (rel >= inter_size) {
            return;
        }

        if (inter_size - rel >= 512) {
            const int col = rel + lane * 16;
            const int sc_col = col >> 5;
            float sc[R];
            uint4 vw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                const uint8_t* __restrict__ s_r =
                    s_exp + static_cast<int64_t>((row_base + rr) >> scale_row_shift) * scale_cols;
                sc[r] = ue8m0_to_f32(ldg_u8(s_r + sc_col));
                vw[r] = ldg_weight_u4(w_row0 + static_cast<int64_t>(rr) * inter_size + col);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    const float4 m0 = ldg_f4(mid_row + 0);
                    const float4 m1 = ldg_f4(mid_row + 4);
                    const float4 m2 = ldg_f4(mid_row + 8);
                    const float4 m3 = ldg_f4(mid_row + 12);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float d = dot4_fp8_f4(vw[r].x, m0) + dot4_fp8_f4(vw[r].y, m1) +
                                        dot4_fp8_f4(vw[r].z, m2) + dot4_fp8_f4(vw[r].w, m3);
                        acc[r][t] = fmaf(d, sc[r], acc[r][t]);
                    }
                }
            }
            rel += 512;
        }
        if (inter_size - rel >= 256) {
            const int col = rel + lane * 8;
            const int sc_col = col >> 5;
            float sc[R];
            uint2 vw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                const uint8_t* __restrict__ s_r =
                    s_exp + static_cast<int64_t>((row_base + rr) >> scale_row_shift) * scale_cols;
                sc[r] = ue8m0_to_f32(ldg_u8(s_r + sc_col));
                vw[r] = ldg_weight_u2(w_row0 + static_cast<int64_t>(rr) * inter_size + col);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    const float4 m0 = ldg_f4(mid_row + 0);
                    const float4 m1 = ldg_f4(mid_row + 4);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(
                            dot4_fp8_f4(vw[r].x, m0) + dot4_fp8_f4(vw[r].y, m1),
                            sc[r], acc[r][t]);
                    }
                }
            }
            rel += 256;
        }
        if (inter_size - rel >= 128) {
            const int col = rel + lane * 4;
            const int sc_col = col >> 5;
            float sc[R];
            uint32_t vw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_rows) ? r : 0;
                const uint8_t* __restrict__ s_r =
                    s_exp + static_cast<int64_t>((row_base + rr) >> scale_row_shift) * scale_cols;
                sc[r] = ue8m0_to_f32(ldg_u8(s_r + sc_col));
                vw[r] = ldg_weight_u32(w_row0 + static_cast<int64_t>(rr) * inter_size + col);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_N || t < n_tile) {
                    const float* __restrict__ mid_row =
                        mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                    const float4 m0 = ldg_f4(mid_row);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][t] = fmaf(dot4_fp8_f4(vw[r], m0), sc[r], acc[r][t]);
                    }
                }
            }
            rel += 128;
        }
        if (rel < inter_size) {
            const int col = rel + lane * 4;
            if (col < inter_size) {
                const int sc_col = col >> 5;
                float sc[R];
                uint32_t vw[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int rr = (r < n_rows) ? r : 0;
                    const uint8_t* __restrict__ s_r =
                        s_exp +
                        static_cast<int64_t>((row_base + rr) >> scale_row_shift) * scale_cols;
                    sc[r] = ue8m0_to_f32(ldg_u8(s_r + sc_col));
                    vw[r] = ldg_weight_u32(w_row0 + static_cast<int64_t>(rr) * inter_size + col);
                }
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_N || t < n_tile) {
                        const float* __restrict__ mid_row =
                            mid_in + static_cast<int64_t>(j_base + t) * inter_size + col;
                        const float4 m0 = ldg_f4(mid_row);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            acc[r][t] = fmaf(dot4_fp8_f4(vw[r], m0), sc[r], acc[r][t]);
                        }
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            if (row < hidden_size) {
                const uint8_t* __restrict__ w_row =
                    w_row0 + static_cast<int64_t>(r) * inter_size;
                const uint8_t* __restrict__ s_row =
                    s_exp + static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
                mxfp8_grouped_direct_dot_single<MAX_T, EXACT_N, false>(
                    w_row, s_row, mid_in, j_base, n_tile, inter_size, lane, acc[r]);
            }
        }
    }
}

// 1-stage register prefetch for aligned TC_K_TILE=128 MXFP8 weight + scale tiles.
__device__ __forceinline__ void prefetch_mxfp8_w_tile_regs(
    const uint8_t* __restrict__ w_exp_base,
    const uint8_t* __restrict__ s_exp_base,
    int row_offset,
    int warp_row_base,
    int out_rows,
    int k_dim,
    int scale_cols,
    int scale_row_shift,
    int k_base,
    int lane,
    uint4 vw[4],
    uint8_t& sc0,
    uint8_t& sc1) {
    const int c4 = lane & 7;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r_l = p * 4 + (lane >> 3);
        const int g_row = warp_row_base + r_l;
        if (g_row < out_rows) {
            vw[p] = ldg_weight_u4(
                w_exp_base + static_cast<int64_t>(g_row) * k_dim + k_base + (c4 << 4));
        } else {
            vw[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int sc_col = (k_base >> 5) + (lane & 3);
    const int r_s0 = lane >> 2;
    const int r_s1 = r_s0 + 8;
    const int g0 = warp_row_base + r_s0;
    const int g1 = warp_row_base + r_s1;
    sc0 = 127u;
    sc1 = 127u;
    if (sc_col < scale_cols) {
        if (g0 < out_rows) {
            const int abs0 = row_offset + g0;
            sc0 = ldg_u8(
                s_exp_base + static_cast<int64_t>(abs0 >> scale_row_shift) * scale_cols + sc_col);
        }
        if (g1 < out_rows) {
            const int abs1 = row_offset + g1;
            sc1 = ldg_u8(
                s_exp_base + static_cast<int64_t>(abs1 >> scale_row_shift) * scale_cols + sc_col);
        }
    }
}

__device__ __forceinline__ void commit_mxfp8_w_tile_smem(
    const uint4 vw[4],
    uint8_t sc0,
    uint8_t sc1,
    int lane,
    uint32_t (* __restrict__ sh_w_warp)[TC_W8_STRIDE_U32],
    uint8_t (* __restrict__ sh_s_warp)[4]) {
    const int c4 = lane & 7;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r_l = p * 4 + (lane >> 3);
        *reinterpret_cast<uint4*>(&sh_w_warp[r_l][c4 << 2]) = vw[p];
    }
    const int sc_idx = lane & 3;
    const int r_s0 = lane >> 2;
    sh_s_warp[r_s0][sc_idx] = sc0;
    sh_s_warp[r_s0 + 8][sc_idx] = sc1;
}

// Warp-cooperative MXFP8 weight + scale staging into per-warp SMEM for m16n8k16 TC kernels.
template <bool ALIGNED_16>
__device__ __forceinline__ void stage_mxfp8_w_tile_smem(
    const uint8_t* __restrict__ w_exp_base,
    const uint8_t* __restrict__ s_exp_base,
    int row_offset,
    int warp_row_base,
    int out_rows,
    int k_dim,
    int scale_cols,
    int scale_row_shift,
    int k_base,
    int tile_k,
    int lane,
    uint32_t (* __restrict__ sh_w_warp)[TC_W8_STRIDE_U32],
    uint8_t (* __restrict__ sh_s_warp)[4]) {
    if (tile_k == TC_K_TILE && ALIGNED_16) {
        uint4 vw[4];
        uint8_t sc0, sc1;
        prefetch_mxfp8_w_tile_regs(
            w_exp_base, s_exp_base, row_offset, warp_row_base, out_rows,
            k_dim, scale_cols, scale_row_shift, k_base, lane, vw, sc0, sc1);
        commit_mxfp8_w_tile_smem(vw, sc0, sc1, lane, sh_w_warp, sh_s_warp);
        return;
    }

    for (int idx = lane; idx < 16 * 32; idx += 32) {
        const int r_l = idx >> 5;
        const int w_idx = idx & 31;
        const int g_row = warp_row_base + r_l;
        const int col = k_base + (w_idx << 2);
        uint32_t word = 0u;
        if (g_row < out_rows && col < k_dim) {
            const uint8_t* row_ptr =
                w_exp_base + static_cast<int64_t>(g_row) * k_dim + col;
            const uint32_t b0 = static_cast<uint32_t>(ldg_u8(row_ptr + 0));
            const uint32_t b1 = (col + 1 < k_dim)
                ? static_cast<uint32_t>(ldg_u8(row_ptr + 1)) : 0u;
            const uint32_t b2 = (col + 2 < k_dim)
                ? static_cast<uint32_t>(ldg_u8(row_ptr + 2)) : 0u;
            const uint32_t b3 = (col + 3 < k_dim)
                ? static_cast<uint32_t>(ldg_u8(row_ptr + 3)) : 0u;
            word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        sh_w_warp[r_l][w_idx] = word;
    }

    const int sc_base = k_base >> 5;
    for (int idx = lane; idx < 64; idx += 32) {
        const int r_l = idx >> 2;
        const int sc_idx = idx & 3;
        const int g_row = warp_row_base + r_l;
        const int sc_col = sc_base + sc_idx;
        uint8_t sc = 127u;
        if (g_row < out_rows && sc_col < scale_cols) {
            const int abs_row = row_offset + g_row;
            sc = ldg_u8(
                s_exp_base + static_cast<int64_t>(abs_row >> scale_row_shift) * scale_cols +
                sc_col);
        }
        sh_s_warp[r_l][sc_idx] = sc;
    }
}

// Compute 16 output rows x (8, 16, 24, or 32) tokens across n_k32 MXFP8 K=32 blocks via MMA.
__device__ __forceinline__ void mma_mxfp8_tile_warp(
    const uint32_t (* __restrict__ sh_w_warp)[TC_W8_STRIDE_U32],
    const uint8_t (* __restrict__ sh_s_warp)[4],
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_k32,
    int n_nt,
    int group_id,
    int tid_in_grp,
    float acc[TC_MAX_NT][4]) {
    const int word_sub = tid_in_grp >> 1;
    const uint32_t pair_shift = static_cast<uint32_t>((tid_in_grp & 1) << 4);
    const uint32_t* __restrict__ w_lo_row = sh_w_warp[group_id];
    const uint32_t* __restrict__ w_hi_row = sh_w_warp[group_id + 8];
    const uint8_t* __restrict__ s_lo_row = sh_s_warp[group_id];
    const uint8_t* __restrict__ s_hi_row = sh_s_warp[group_id + 8];
    const uint32_t* __restrict__ x0_row = sh_x[group_id];
    const uint32_t* __restrict__ x1_row = sh_x[8 + group_id];
    const uint32_t* __restrict__ x2_row = sh_x[16 + group_id];
    const uint32_t* __restrict__ x3_row = sh_x[24 + group_id];

    for (int kb32 = 0; kb32 < n_k32; ++kb32) {
        float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
        float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;
        float t2_0 = 0.0f, t2_1 = 0.0f, t2_2 = 0.0f, t2_3 = 0.0f;
        float t3_0 = 0.0f, t3_1 = 0.0f, t3_2 = 0.0f, t3_3 = 0.0f;

        #pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
            const int ks = kb32 * 2 + sub16;
            const int w0 = ks * 4 + word_sub;
            const int w1 = w0 + 2;

            const uint32_t a0_r = fp8x2_to_bf16x2((w_lo_row[w0] >> pair_shift) & 0xFFFFu);
            const uint32_t a1_r = fp8x2_to_bf16x2((w_hi_row[w0] >> pair_shift) & 0xFFFFu);
            const uint32_t a2_r = fp8x2_to_bf16x2((w_lo_row[w1] >> pair_shift) & 0xFFFFu);
            const uint32_t a3_r = fp8x2_to_bf16x2((w_hi_row[w1] >> pair_shift) & 0xFFFFu);

            const int x_off = ks * 8 + tid_in_grp;
            {
                const uint32_t b0_r = x0_row[x_off];
                const uint32_t b1_r = x0_row[x_off + 4];
                mma_m16n8k16_bf16(
                    t0_0, t0_1, t0_2, t0_3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    t0_0, t0_1, t0_2, t0_3);
            }
            if (n_nt > 1) {
                const uint32_t b0_r = x1_row[x_off];
                const uint32_t b1_r = x1_row[x_off + 4];
                mma_m16n8k16_bf16(
                    t1_0, t1_1, t1_2, t1_3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    t1_0, t1_1, t1_2, t1_3);
            }
            if (n_nt > 2) {
                const uint32_t b0_r = x2_row[x_off];
                const uint32_t b1_r = x2_row[x_off + 4];
                mma_m16n8k16_bf16(
                    t2_0, t2_1, t2_2, t2_3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    t2_0, t2_1, t2_2, t2_3);
            }
            if (n_nt > 3) {
                const uint32_t b0_r = x3_row[x_off];
                const uint32_t b1_r = x3_row[x_off + 4];
                mma_m16n8k16_bf16(
                    t3_0, t3_1, t3_2, t3_3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    t3_0, t3_1, t3_2, t3_3);
            }
        }

        const float s_lo = ue8m0_to_f32(s_lo_row[kb32]);
        const float s_hi = ue8m0_to_f32(s_hi_row[kb32]);

        acc[0][0] = fmaf(t0_0, s_lo, acc[0][0]);
        acc[0][1] = fmaf(t0_1, s_lo, acc[0][1]);
        acc[0][2] = fmaf(t0_2, s_hi, acc[0][2]);
        acc[0][3] = fmaf(t0_3, s_hi, acc[0][3]);

        if (n_nt > 1) {
            acc[1][0] = fmaf(t1_0, s_lo, acc[1][0]);
            acc[1][1] = fmaf(t1_1, s_lo, acc[1][1]);
            acc[1][2] = fmaf(t1_2, s_hi, acc[1][2]);
            acc[1][3] = fmaf(t1_3, s_hi, acc[1][3]);
        }
        if (n_nt > 2) {
            acc[2][0] = fmaf(t2_0, s_lo, acc[2][0]);
            acc[2][1] = fmaf(t2_1, s_lo, acc[2][1]);
            acc[2][2] = fmaf(t2_2, s_hi, acc[2][2]);
            acc[2][3] = fmaf(t2_3, s_hi, acc[2][3]);
        }
        if (n_nt > 3) {
            acc[3][0] = fmaf(t3_0, s_lo, acc[3][0]);
            acc[3][1] = fmaf(t3_1, s_lo, acc[3][1]);
            acc[3][2] = fmaf(t3_2, s_hi, acc[3][2]);
            acc[3][3] = fmaf(t3_3, s_hi, acc[3][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// MXFP8 M == 1 kernels: 0-SMEM L1-direct gate_up + 4-row down_reduce + PDL
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 8)
mxfp8_moe_gate_up_m1_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ mid_out,
    int num_experts,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(ldg_i32(topk_ids + k_slot));
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    if (row < inter_size) {
        const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
        const int64_t g_row_idx = static_cast<int64_t>(eid) * exp_rows + row;
        const int64_t u_row_idx = g_row_idx + inter_size;

        const uint8_t* __restrict__ wg_row = w13_fp8 + g_row_idx * hidden_size;
        const uint8_t* __restrict__ wu_row = w13_fp8 + u_row_idx * hidden_size;

        const int64_t sc_exp_base = static_cast<int64_t>(eid) * scale_rows * scale_cols;
        const uint8_t* __restrict__ sg_row =
            w13_scale + sc_exp_base + static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
        const uint8_t* __restrict__ su_row =
            w13_scale + sc_exp_base +
            static_cast<int64_t>((row + inter_size) >> scale_row_shift) * scale_cols;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        mxfp8_m1_tile_dot_dual<ALIGNED_16>(
            wg_row, wu_row, sg_row, su_row, x_ptr, 0, hidden_size, x_dtype_code,
            lane, acc_g, acc_u);

        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            mid_out[static_cast<int64_t>(k_slot) * inter_size + row] =
                apply_act_mul<ACT_KIND>(acc_g, acc_u, gate_cap, up_cap);
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// Fused M == 1 MXFP8 down projection + deterministic ascending-expert PSR reduction.
// 4 rows/CTA (1 warp/row, 128 threads, grid = ceil(H/4)), each warp loops all active experts
// in ascending order with zero loop barriers, zero sh_part, and 1-stage weight prefetch.
template <bool ALIGNED_16, bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(M1_DOWN_THREADS, 8)
mxfp8_moe_down_reduce_m1_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    void* __restrict__ y_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int out_dtype_code) {
    __shared__ int32_t sh_eid[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_kslot[M1_FUSED_MAX_TOPK];
    __shared__ float sh_weight[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_n_active;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        int cnt = 0;
        for (int k = 0; k < top_k; ++k) {
            const int eid = static_cast<int>(topk_ids[k]);
            if (eid < 0 || eid >= num_experts) {
                continue;
            }
            const float w = topk_weights[k];
            if constexpr (DETERMINISTIC_PSR) {
                int pos = cnt;
                while (pos > 0 &&
                       (sh_eid[pos - 1] > eid ||
                        (sh_eid[pos - 1] == eid && sh_kslot[pos - 1] > k))) {
                    sh_eid[pos] = sh_eid[pos - 1];
                    sh_kslot[pos] = sh_kslot[pos - 1];
                    sh_weight[pos] = sh_weight[pos - 1];
                    --pos;
                }
                sh_eid[pos] = eid;
                sh_kslot[pos] = k;
                sh_weight[pos] = w;
            } else {
                sh_eid[cnt] = eid;
                sh_kslot[cnt] = k;
                sh_weight[cnt] = w;
            }
            ++cnt;
        }
        sh_n_active = cnt;
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + warp_id;
    if (row >= hidden_size) {
        return;
    }

    const int n_active = sh_n_active;
    const int64_t sc_row_off = static_cast<int64_t>(row >> scale_row_shift) * scale_cols;

    if (ALIGNED_16 && inter_size == 1152) {
        // F=1152 fast path: prefetch expert 0 before PDL wait, then pipeline i+1 in registers.
        const int col0 = lane * 32;
        const int col_r = 1024 + lane * 4;
        const int sc0_col = col0 >> 5;
        const int scr_col = col_r >> 5;

        auto load_exp_w = [&](int idx, uint4& vw0, uint4& vw1, uint32_t& vw_r,
                              float& sc0, float& sc_r) {
            const int eid_l = sh_eid[idx];
            const int64_t w_row_idx = static_cast<int64_t>(eid_l) * hidden_size + row;
            const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * 1152;
            const uint8_t* __restrict__ s_row =
                w2_scale + static_cast<int64_t>(eid_l) * scale_rows * scale_cols + sc_row_off;
            vw0 = ldg_weight_u4(w_row + col0);
            vw1 = ldg_weight_u4(w_row + col0 + 16);
            vw_r = ldg_weight_u32(w_row + col_r);
            sc0 = ue8m0_to_f32(ldg_u8(s_row + sc0_col));
            sc_r = ue8m0_to_f32(ldg_u8(s_row + scr_col));
        };

        uint4 vw0_cur = make_uint4(0u, 0u, 0u, 0u), vw1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t vwr_cur = 0u;
        float sc0_cur = 0.0f, scr_cur = 0.0f;
        if (n_active > 0) {
            load_exp_w(0, vw0_cur, vw1_cur, vwr_cur, sc0_cur, scr_cur);
        }

        nvfp4_pdl_wait_dependents();

        float y_acc = 0.0f;
        for (int i = 0; i < n_active; ++i) {
            const int k_slot = sh_kslot[i];

            uint4 vw0_nxt = make_uint4(0u, 0u, 0u, 0u), vw1_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t vwr_nxt = 0u;
            float sc0_nxt = 0.0f, scr_nxt = 0.0f;
            if (i + 1 < n_active) {
                load_exp_w(i + 1, vw0_nxt, vw1_nxt, vwr_nxt, sc0_nxt, scr_nxt);
            }

            const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * 1152;
            const float d_lo =
                dot4_fp8_f4(vw0_cur.x, ldg_f4(mid_row + col0 + 0)) +
                dot4_fp8_f4(vw0_cur.y, ldg_f4(mid_row + col0 + 4)) +
                dot4_fp8_f4(vw0_cur.z, ldg_f4(mid_row + col0 + 8)) +
                dot4_fp8_f4(vw0_cur.w, ldg_f4(mid_row + col0 + 12));
            const float d_hi =
                dot4_fp8_f4(vw1_cur.x, ldg_f4(mid_row + col0 + 16)) +
                dot4_fp8_f4(vw1_cur.y, ldg_f4(mid_row + col0 + 20)) +
                dot4_fp8_f4(vw1_cur.z, ldg_f4(mid_row + col0 + 24)) +
                dot4_fp8_f4(vw1_cur.w, ldg_f4(mid_row + col0 + 28));
            float acc = fmaf(d_lo + d_hi, sc0_cur, 0.0f);
            const float dr = dot4_fp8_f4(vwr_cur, ldg_f4(mid_row + col_r));
            acc = fmaf(dr, scr_cur, acc);

            acc = warp_sum_f32(acc);
            if (lane == 0) {
                y_acc = fmaf(sh_weight[i], acc, y_acc);
            }

            if (i + 1 < n_active) {
                vw0_cur = vw0_nxt;
                vw1_cur = vw1_nxt;
                vwr_cur = vwr_nxt;
                sc0_cur = sc0_nxt;
                scr_cur = scr_nxt;
            }
        }
        if (lane == 0) {
            store_typed_f32(y_out, row, y_acc, out_dtype_code);
        }
        return;
    }

    nvfp4_pdl_wait_dependents();

    float y_acc = 0.0f;
    for (int i = 0; i < n_active; ++i) {
        const int eid = sh_eid[i];
        const int k_slot = sh_kslot[i];

        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
        const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * inter_size;
        const uint8_t* __restrict__ s_row =
            w2_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols + sc_row_off;
        const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * inter_size;

        float acc = mxfp8_m1_tile_dot_single<ALIGNED_16>(w_row, s_row, mid_row, inter_size, lane);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            y_acc = fmaf(sh_weight[i], acc, y_acc);
        }
    }
    if (lane == 0) {
        store_typed_f32(y_out, row, y_acc, out_dtype_code);
    }
}

// Unfused M == 1 MXFP8 down projection fallback for top_k > M1_FUSED_MAX_TOPK.
template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 8)
mxfp8_moe_down_m1_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(ldg_i32(topk_ids + k_slot));
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    nvfp4_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    if (row < hidden_size) {
        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
        const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * inter_size;
        const uint8_t* __restrict__ s_row =
            w2_scale +
            static_cast<int64_t>(eid) * scale_rows * scale_cols +
            static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
        const float* __restrict__ mid_row = mid_in + static_cast<int64_t>(k_slot) * inter_size;

        float acc = mxfp8_m1_tile_dot_single<ALIGNED_16>(w_row, s_row, mid_row, inter_size, lane);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            job_out[static_cast<int64_t>(k_slot) * hidden_size + row] = acc;
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// MXFP8 M >= 9 Persistent Swap-AB m16n8k16 BF16 Tensor-Core grouped kernels
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, TC_MXFP8_PERSIST_CTAS_PER_SM)
mxfp8_moe_gate_up_grouped_tc_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    uint16_t* __restrict__ mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    __shared__ uint32_t sh_x[2][TC_TILE_M][TC_X_STRIDE_U32];
    __shared__ uint32_t sh_w[MOE_WARPS][TC_ROWS_PER_WARP][TC_W8_STRIDE_U32];
    __shared__ uint8_t sh_s[MOE_WARPS][TC_ROWS_PER_WARP][4];
    __shared__ int32_t sh_toks[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool k_aligned4 = ((hidden_size & 3) == 0);
    const bool use_pipelined = ALIGNED_16 && ((hidden_size & (TC_K_TILE - 1)) == 0);
    const bool use_cp_async =
        use_pipelined && (x_dtype_code == 2) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[1], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int warp_row_base = n_tile_idx * TC_ROWS_PER_CTA + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;

        if (tid < TC_TILE_M) {
            const int jj = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
            sh_toks[tid] = jj / top_k;
        }
        __syncthreads();

        const int64_t g_exp_row = static_cast<int64_t>(eid) * exp_rows;
        const int64_t u_exp_row = g_exp_row + inter_size;
        const uint8_t* __restrict__ wg_exp = w13_fp8 + g_exp_row * hidden_size;
        const uint8_t* __restrict__ wu_exp = w13_fp8 + u_exp_row * hidden_size;
        const uint8_t* __restrict__ s_exp =
            w13_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;

        float acc_g[TC_MAX_NT][4];
        float acc_u[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc_g[nt][0] = 0.0f;
            acc_g[nt][1] = 0.0f;
            acc_g[nt][2] = 0.0f;
            acc_g[nt][3] = 0.0f;
            acc_u[nt][0] = 0.0f;
            acc_u[nt][1] = 0.0f;
            acc_u[nt][2] = 0.0f;
            acc_u[nt][3] = 0.0f;
        }

        if (use_pipelined) {
            int stage = 0;
            if (use_cp_async) {
                load_x_tile_bf16_smem_async(
                    x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size, sh_x[0], tid);
            } else {
                load_x_tile_bf16_smem(
                    x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                    x_dtype_code, true, sh_x[0], warp_id, lane);
            }

            uint4 pref_w[4];
            uint8_t pref_s0 = 127u, pref_s1 = 127u;
            if (warp_row_base < inter_size) {
                prefetch_mxfp8_w_tile_regs(
                    wg_exp, s_exp, 0, warp_row_base, inter_size,
                    hidden_size, scale_cols, scale_row_shift, 0, lane,
                    pref_w, pref_s0, pref_s1);
            }
            if (use_cp_async) {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
                const bool has_next = (k_base + TC_K_TILE < hidden_size);
                const int next_stage = stage ^ 1;
                if (has_next) {
                    if (use_cp_async) {
                        load_x_tile_bf16_smem_async(
                            x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                            hidden_size, sh_x[next_stage], tid);
                    } else {
                        load_x_tile_bf16_smem(
                            x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                            hidden_size, x_dtype_code, true, sh_x[next_stage], warp_id, lane);
                    }
                }

                if (warp_row_base < inter_size) {
                    commit_mxfp8_w_tile_smem(
                        pref_w, pref_s0, pref_s1, lane, sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    prefetch_mxfp8_w_tile_regs(
                        wu_exp, s_exp, inter_size, warp_row_base, inter_size,
                        hidden_size, scale_cols, scale_row_shift, k_base, lane,
                        pref_w, pref_s0, pref_s1);
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, n_nt,
                        group_id, tid_in_grp, acc_g);
                    __syncwarp();

                    commit_mxfp8_w_tile_smem(
                        pref_w, pref_s0, pref_s1, lane, sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    if (has_next) {
                        prefetch_mxfp8_w_tile_regs(
                            wg_exp, s_exp, 0, warp_row_base, inter_size,
                            hidden_size, scale_cols, scale_row_shift, k_base + TC_K_TILE, lane,
                            pref_w, pref_s0, pref_s1);
                    }
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, n_nt,
                        group_id, tid_in_grp, acc_u);
                }

                if (has_next) {
                    if (use_cp_async) {
                        cp_async_wait_group<0>();
                    }
                    __syncthreads();
                    stage = next_stage;
                }
            }
        } else {
            int stage = 0;
            load_x_tile_bf16_smem(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                x_dtype_code, k_aligned4, sh_x[0], warp_id, lane);
            __syncthreads();

            for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
                int tile_k = hidden_size - k_base;
                if (tile_k > TC_K_TILE) tile_k = TC_K_TILE;
                const int n_k32 = (tile_k + 31) >> 5;
                const bool has_next = (k_base + TC_K_TILE < hidden_size);
                const int next_stage = stage ^ 1;

                if (has_next) {
                    load_x_tile_bf16_smem(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, x_dtype_code, k_aligned4, sh_x[next_stage], warp_id, lane);
                }

                if (warp_row_base < inter_size) {
                    stage_mxfp8_w_tile_smem<ALIGNED_16>(
                        wg_exp, s_exp, 0, warp_row_base, inter_size,
                        hidden_size, scale_cols, scale_row_shift, k_base, tile_k, lane,
                        sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, n_nt,
                        group_id, tid_in_grp, acc_g);
                    __syncwarp();

                    stage_mxfp8_w_tile_smem<ALIGNED_16>(
                        wu_exp, s_exp, inter_size, warp_row_base, inter_size,
                        hidden_size, scale_cols, scale_row_shift, k_base, tile_k, lane,
                        sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, n_nt,
                        group_id, tid_in_grp, acc_u);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        // Store mid_out_bf16 in contiguous sorted-job order [j_base + n, inter_size].
        if (warp_row_base < inter_size) {
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < inter_size) {
                    if (n0 < n_tile) {
                        const int64_t sj0 = static_cast<int64_t>(j_base + n0);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][0], acc_u[nt][0], gate_cap, up_cap);
                        mid_out_bf16[sj0 * inter_size + r_lo] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const int64_t sj1 = static_cast<int64_t>(j_base + n1);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][1], acc_u[nt][1], gate_cap, up_cap);
                        mid_out_bf16[sj1 * inter_size + r_lo] = f32_to_bf16_bits(v);
                    }
                }
                if (r_hi < inter_size) {
                    if (n0 < n_tile) {
                        const int64_t sj0 = static_cast<int64_t>(j_base + n0);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][2], acc_u[nt][2], gate_cap, up_cap);
                        mid_out_bf16[sj0 * inter_size + r_hi] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const int64_t sj1 = static_cast<int64_t>(j_base + n1);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][3], acc_u[nt][3], gate_cap, up_cap);
                        mid_out_bf16[sj1 * inter_size + r_hi] = f32_to_bf16_bits(v);
                    }
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, TC_MXFP8_PERSIST_CTAS_PER_SM)
mxfp8_moe_down_grouped_tc_kernel(
    const uint16_t* __restrict__ mid_in_bf16,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int grid_n,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    __shared__ uint32_t sh_x[2][TC_TILE_M][TC_X_STRIDE_U32];
    __shared__ uint32_t sh_w[MOE_WARPS][TC_ROWS_PER_WARP][TC_W8_STRIDE_U32];
    __shared__ uint8_t sh_s[MOE_WARPS][TC_ROWS_PER_WARP][4];
    __shared__ int32_t sh_jobs[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const bool k_aligned4 = ((inter_size & 3) == 0);
    const bool use_pipelined = ALIGNED_16 && ((inter_size & (TC_K_TILE - 1)) == 0);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[2], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int warp_row_base = n_tile_idx * TC_ROWS_PER_CTA + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;

        if (tid < TC_TILE_M) {
            sh_jobs[tid] = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
        }

        const uint8_t* __restrict__ w_exp =
            w2_fp8 + static_cast<int64_t>(eid) * hidden_size * inter_size;
        const uint8_t* __restrict__ s_exp =
            w2_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;

        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        if (use_pipelined) {
            int stage = 0;
            load_x_seq_tile_bf16_smem_async(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size, sh_x[0], tid);

            uint4 pref_w[4];
            uint8_t pref_s0 = 127u, pref_s1 = 127u;
            if (warp_row_base < hidden_size) {
                prefetch_mxfp8_w_tile_regs(
                    w_exp, s_exp, 0, warp_row_base, hidden_size,
                    inter_size, scale_cols, scale_row_shift, 0, lane,
                    pref_w, pref_s0, pref_s1);
            }
            cp_async_wait_group<0>();
            __syncthreads();

            for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
                const bool has_next = (k_base + TC_K_TILE < inter_size);
                const int next_stage = stage ^ 1;
                if (has_next) {
                    load_x_seq_tile_bf16_smem_async(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, sh_x[next_stage], tid);
                }

                if (warp_row_base < hidden_size) {
                    commit_mxfp8_w_tile_smem(
                        pref_w, pref_s0, pref_s1, lane, sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    if (has_next) {
                        prefetch_mxfp8_w_tile_regs(
                            w_exp, s_exp, 0, warp_row_base, hidden_size,
                            inter_size, scale_cols, scale_row_shift, k_base + TC_K_TILE, lane,
                            pref_w, pref_s0, pref_s1);
                    }
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, n_nt,
                        group_id, tid_in_grp, acc);
                }

                if (has_next) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                    stage = next_stage;
                }
            }
        } else {
            int stage = 0;
            load_x_seq_tile_bf16_smem(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size,
                k_aligned4, sh_x[0], warp_id, lane);
            __syncthreads();

            for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
                int tile_k = inter_size - k_base;
                if (tile_k > TC_K_TILE) tile_k = TC_K_TILE;
                const int n_k32 = (tile_k + 31) >> 5;
                const bool has_next = (k_base + TC_K_TILE < inter_size);
                const int next_stage = stage ^ 1;

                if (has_next) {
                    load_x_seq_tile_bf16_smem(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, k_aligned4, sh_x[next_stage], warp_id, lane);
                }

                if (warp_row_base < hidden_size) {
                    stage_mxfp8_w_tile_smem<ALIGNED_16>(
                        w_exp, s_exp, 0, warp_row_base, hidden_size,
                        inter_size, scale_cols, scale_row_shift, k_base, tile_k, lane,
                        sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, n_nt,
                        group_id, tid_in_grp, acc);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        if (warp_row_base < hidden_size) {
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < hidden_size) {
                    if (n0 < n_tile) {
                        const int64_t j0 = static_cast<int64_t>(sh_jobs[n0]);
                        job_out[j0 * hidden_size + r_lo] = acc[nt][0];
                    }
                    if (n1 < n_tile) {
                        const int64_t j1 = static_cast<int64_t>(sh_jobs[n1]);
                        job_out[j1 * hidden_size + r_lo] = acc[nt][1];
                    }
                }
                if (r_hi < hidden_size) {
                    if (n0 < n_tile) {
                        const int64_t j0 = static_cast<int64_t>(sh_jobs[n0]);
                        job_out[j0 * hidden_size + r_hi] = acc[nt][2];
                    }
                    if (n1 < n_tile) {
                        const int64_t j1 = static_cast<int64_t>(sh_jobs[n1]);
                        job_out[j1 * hidden_size + r_hi] = acc[nt][3];
                    }
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// MXFP8 M >= 9 Native sm_120a m16n8k32 (scale_vec::1X.ue8m0) Grouped TC
// with sm_89+ FP8 fallback and SonicMoE N-interleaved SwiGLU epilogue
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_mxfp8_sm120a_k32_warp(
    const uint8_t* __restrict__ w_lo_row,
    const uint8_t* __restrict__ w_hi_row,
    const uint8_t* __restrict__ s_lo_row,
    const uint8_t* __restrict__ s_hi_row,
    bool valid_lo,
    bool valid_hi,
    int k_base,
    int tile_k,
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_nt,
    int group_id,
    int tid_in_grp,
    float acc[TC_MAX_NT][4]) {
#if MATE_NVFP4_HAS_SM120A_MMA || MATE_NVFP4_HAS_PTX_E4M3
    #pragma unroll 1
    for (int k32 = 0; k32 < tile_k; k32 += 32) {
        const int64_t byte_off = static_cast<int64_t>(k_base + k32);
        const int64_t sc_col = static_cast<int64_t>((k_base + k32) >> 5);

        const uint32_t a0 = valid_lo
            ? ldg_weight_u32(w_lo_row + byte_off + (tid_in_grp << 2))
            : 0u;
        const uint32_t a2 = valid_lo
            ? ldg_weight_u32(w_lo_row + byte_off + 16 + (tid_in_grp << 2))
            : 0u;
        const uint32_t a1 = valid_hi
            ? ldg_weight_u32(w_hi_row + byte_off + (tid_in_grp << 2))
            : 0u;
        const uint32_t a3 = valid_hi
            ? ldg_weight_u32(w_hi_row + byte_off + 16 + (tid_in_grp << 2))
            : 0u;

        const uint8_t s_lo_u8 = valid_lo ? ldg_u8(s_lo_row + sc_col) : 127u;
        const uint8_t s_hi_u8 = valid_hi ? ldg_u8(s_hi_row + sc_col) : 127u;
#if MATE_NVFP4_HAS_SM120A_MMA
        const uint32_t sfa = (tid_in_grp == 0)
            ? (static_cast<uint32_t>(s_lo_u8) | (static_cast<uint32_t>(s_hi_u8) << 8))
            : (static_cast<uint32_t>(s_hi_u8) | (static_cast<uint32_t>(s_hi_u8) << 8));
#else
        const float s_lo = valid_lo ? ue8m0_to_f32(s_lo_u8) : 0.0f;
        const float s_hi = valid_hi ? ue8m0_to_f32(s_hi_u8) : 0.0f;
#endif

        const int k0_u32 = (k32 >> 1) + (tid_in_grp << 1);
        const int k16_u32 = k0_u32 + 8;

        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            if (nt >= n_nt) {
                break;
            }
            const uint32_t* __restrict__ sh_x_row = sh_x[nt * 8 + group_id];
            const uint32_t x0 = sh_x_row[k0_u32 + 0];
            const uint32_t x1 = sh_x_row[k0_u32 + 1];
            const uint32_t x2 = sh_x_row[k16_u32 + 0];
            const uint32_t x3 = sh_x_row[k16_u32 + 1];

            float xf0[4];
            xf0[0] = __uint_as_float(x0 << 16);
            xf0[1] = __uint_as_float(x0 & 0xFFFF0000u);
            xf0[2] = __uint_as_float(x1 << 16);
            xf0[3] = __uint_as_float(x1 & 0xFFFF0000u);

            float xf1[4];
            xf1[0] = __uint_as_float(x2 << 16);
            xf1[1] = __uint_as_float(x2 & 0xFFFF0000u);
            xf1[2] = __uint_as_float(x3 << 16);
            xf1[3] = __uint_as_float(x3 & 0xFFFF0000u);

            // 32-element block max across the 4 lanes in group_id for UE8M0 scale.
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax = fmaxf(amax, fmaxf(fabsf(xf0[j]), fabsf(xf1[j])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

            const uint8_t sb_u8 = f32_to_ue8m0_sm120a(amax);
            const float sb_f = ue8m0_to_f32(sb_u8);
            const float inv_sb = 1.0f / fmaxf(sb_f, 1e-30f);

            const uint32_t b0_r =
                f32x2_to_e4m3x2_sm120a(xf0[0] * inv_sb, xf0[1] * inv_sb) |
                (f32x2_to_e4m3x2_sm120a(xf0[2] * inv_sb, xf0[3] * inv_sb) << 16);
            const uint32_t b1_r =
                f32x2_to_e4m3x2_sm120a(xf1[0] * inv_sb, xf1[1] * inv_sb) |
                (f32x2_to_e4m3x2_sm120a(xf1[2] * inv_sb, xf1[3] * inv_sb) << 16);

#if MATE_NVFP4_HAS_SM120A_MMA
            const uint32_t sfb = static_cast<uint32_t>(sb_u8);
            mma_m16n8k32_mxfp8_sm120a(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0_r, b1_r,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                sfa, sfb);
#else
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k32_fp8_e4m3(
                t0, t1, t2, t3, a0, a1, a2, a3, b0_r, b1_r,
                0.0f, 0.0f, 0.0f, 0.0f);
            const float sb_c0 = __shfl_sync(0xFFFFFFFFu, sb_f, (2 * tid_in_grp) << 2);
            const float sb_c1 = __shfl_sync(0xFFFFFFFFu, sb_f, (2 * tid_in_grp + 1) << 2);
            acc[nt][0] = fmaf(t0, s_lo * sb_c0, acc[nt][0]);
            acc[nt][1] = fmaf(t1, s_lo * sb_c1, acc[nt][1]);
            acc[nt][2] = fmaf(t2, s_hi * sb_c0, acc[nt][2]);
            acc[nt][3] = fmaf(t3, s_hi * sb_c1, acc[nt][3]);
#endif
        }
    }
#else
    // Compile-time fallback to m16n8k16 BF16 TC when targeting < sm_89.
    #pragma unroll 1
    for (int k32 = 0; k32 < tile_k; k32 += 32) {
        const int64_t sc_col = static_cast<int64_t>((k_base + k32) >> 5);
        const float s_lo = valid_lo ? ue8m0_to_f32(ldg_u8(s_lo_row + sc_col)) : 0.0f;
        const float s_hi = valid_hi ? ue8m0_to_f32(ldg_u8(s_hi_row + sc_col)) : 0.0f;
        #pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
            const int64_t byte_off = static_cast<int64_t>(k_base + k32 + sub16 * 16);
            const uint32_t p_lo0 = valid_lo ? static_cast<uint32_t>(ldg_u16(w_lo_row + byte_off + (tid_in_grp << 1))) : 0u;
            const uint32_t p_lo1 = valid_lo ? static_cast<uint32_t>(ldg_u16(w_lo_row + byte_off + 8 + (tid_in_grp << 1))) : 0u;
            const uint32_t p_hi0 = valid_hi ? static_cast<uint32_t>(ldg_u16(w_hi_row + byte_off + (tid_in_grp << 1))) : 0u;
            const uint32_t p_hi1 = valid_hi ? static_cast<uint32_t>(ldg_u16(w_hi_row + byte_off + 8 + (tid_in_grp << 1))) : 0u;
            const uint32_t a0_r = fp8x2_to_bf16x2(p_lo0);
            const uint32_t a1_r = fp8x2_to_bf16x2(p_hi0);
            const uint32_t a2_r = fp8x2_to_bf16x2(p_lo1);
            const uint32_t a3_r = fp8x2_to_bf16x2(p_hi1);
            const int x_off = ((k32 + sub16 * 16) >> 1) + tid_in_grp;
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const uint32_t* __restrict__ sh_x_row = sh_x[nt * 8 + group_id];
                const uint32_t b0_r = sh_x_row[x_off];
                const uint32_t b1_r = sh_x_row[x_off + 4];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[nt][0] = fmaf(t0, s_lo, acc[nt][0]);
                acc[nt][1] = fmaf(t1, s_lo, acc[nt][1]);
                acc[nt][2] = fmaf(t2, s_hi, acc[nt][2]);
                acc[nt][3] = fmaf(t3, s_hi, acc[nt][3]);
            }
        }
    }
#endif
}

template <int ACT_KIND>
__global__ void __launch_bounds__(MOE_THREADS, TC_MXFP8_PERSIST_CTAS_PER_SM)
mxfp8_moe_gate_up_grouped_sm120a_tc_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    uint16_t* __restrict__ mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        uint32_t out_u32[TC_TILE_M][SM120A_GU_OUT_U32_STRIDE];
        uint16_t out_u16[TC_TILE_M][SM120A_GU_OUT_U32_STRIDE * 2];
    } sh_buf;
    __shared__ int32_t sh_toks[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool full_k128 = ((hidden_size & (TC_K_TILE - 1)) == 0);
    const bool use_cp_async =
        full_k128 && (x_dtype_code == 2) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[1], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        // SonicMoE N-interleaved (gate, up): 8 output channels/warp -> 16 MMA rows
        // (even group_id = gate, odd group_id = up), preserving [E, 2*F, H] layout.
        const int cta_ch_base = n_tile_idx * SM120A_GU_ROWS_PER_CTA;
        const int warp_ch_base = cta_ch_base + warp_id * SM120A_GU_ROWS_PER_WARP;
        const bool is_up = ((group_id & 1) != 0);
        const int ch_lo = warp_ch_base + (group_id >> 1);
        const int ch_hi = ch_lo + 4;
        const bool valid_lo = (ch_lo < inter_size);
        const bool valid_hi = (ch_hi < inter_size);

        if (tid < TC_TILE_M) {
            const int jj = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
            sh_toks[tid] = jj / top_k;
        }
        __syncthreads();

        const int64_t g_exp_row = static_cast<int64_t>(eid) * exp_rows;
        const int64_t u_exp_row = g_exp_row + inter_size;
        const uint8_t* __restrict__ w_src =
            w13_fp8 + (is_up ? u_exp_row : g_exp_row) * hidden_size;
        const uint8_t* __restrict__ s_exp =
            w13_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;
        const int row_off = is_up ? inter_size : 0;
        const uint8_t* __restrict__ w_lo_row =
            valid_lo ? (w_src + static_cast<int64_t>(ch_lo) * hidden_size) : w_src;
        const uint8_t* __restrict__ w_hi_row =
            valid_hi ? (w_src + static_cast<int64_t>(ch_hi) * hidden_size) : w_src;
        const uint8_t* __restrict__ s_lo_row =
            valid_lo
                ? (s_exp + static_cast<int64_t>((row_off + ch_lo) >> scale_row_shift) * scale_cols)
                : s_exp;
        const uint8_t* __restrict__ s_hi_row =
            valid_hi
                ? (s_exp + static_cast<int64_t>((row_off + ch_hi) >> scale_row_shift) * scale_cols)
                : s_exp;

        // Single 16-register accumulator (halved from 32 regs for separate acc_g/acc_u).
        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        int stage = 0;
        if (use_cp_async) {
            load_x_tile_bf16_smem_async(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size, sh_buf.x[0], tid);
            cp_async_wait_group<0>();
        } else {
            load_x_tile_bf16_smem(
                x_ptr, sh_toks, n_tile, rows_to_stage, 0, hidden_size,
                x_dtype_code, true, sh_buf.x[0], warp_id, lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int k_base = 0; k_base < hidden_size; k_base += TC_K_TILE) {
            int tile_k = hidden_size - k_base;
            if (tile_k > TC_K_TILE) {
                tile_k = TC_K_TILE;
            }
            const bool has_next = (k_base + TC_K_TILE < hidden_size);
            const int next_stage = stage ^ 1;
            if (has_next) {
                if (use_cp_async) {
                    load_x_tile_bf16_smem_async(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, sh_buf.x[next_stage], tid);
                } else {
                    load_x_tile_bf16_smem(
                        x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        hidden_size, x_dtype_code, true, sh_buf.x[next_stage], warp_id, lane);
                }
            }

            if (warp_ch_base < inter_size) {
                mma_mxfp8_sm120a_k32_warp(
                    w_lo_row, w_hi_row, s_lo_row, s_hi_row, valid_lo, valid_hi,
                    k_base, tile_k, sh_buf.x[stage], n_nt, group_id, tid_in_grp, acc);
            }

            if (has_next) {
                if (use_cp_async) {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }

        // SonicMoE register-only N-interleaved SwiGLU epilogue:
        // __shfl_xor_sync(..., 4) pairs (gate, up) in 1 cycle;
        // __shfl_xor_sync(..., 8) packs adjacent channels into bf16x2 before SMEM write.
        __syncthreads();
        if (warp_ch_base < inter_size) {
            const int local_pair_lo = warp_id * 4 + (group_id >> 2);
            const int local_pair_hi = local_pair_lo + 2;
            const bool pack_owner = ((group_id & 3) == 0);

            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][3], 4);

                const float v_lo0 = valid_lo
                    ? apply_act_mul<ACT_KIND>(acc[nt][0], p0, gate_cap, up_cap)
                    : 0.0f;
                const float v_lo1 = valid_lo
                    ? apply_act_mul<ACT_KIND>(acc[nt][1], p1, gate_cap, up_cap)
                    : 0.0f;
                const float v_hi0 = valid_hi
                    ? apply_act_mul<ACT_KIND>(acc[nt][2], p2, gate_cap, up_cap)
                    : 0.0f;
                const float v_hi1 = valid_hi
                    ? apply_act_mul<ACT_KIND>(acc[nt][3], p3, gate_cap, up_cap)
                    : 0.0f;

                const float v_lo0_odd = __shfl_xor_sync(0xFFFFFFFFu, v_lo0, 8);
                const float v_lo1_odd = __shfl_xor_sync(0xFFFFFFFFu, v_lo1, 8);
                const float v_hi0_odd = __shfl_xor_sync(0xFFFFFFFFu, v_hi0, 8);
                const float v_hi1_odd = __shfl_xor_sync(0xFFFFFFFFu, v_hi1, 8);

                if (pack_owner) {
                    const int n0 = nt * 8 + 2 * tid_in_grp;
                    const int n1 = n0 + 1;
                    if (n0 < n_tile) {
                        sh_buf.out_u32[n0][local_pair_lo] =
                            pack_f32x2_to_bf16x2(v_lo0, v_lo0_odd);
                        sh_buf.out_u32[n0][local_pair_hi] =
                            pack_f32x2_to_bf16x2(v_hi0, v_hi0_odd);
                    }
                    if (n1 < n_tile) {
                        sh_buf.out_u32[n1][local_pair_lo] =
                            pack_f32x2_to_bf16x2(v_lo1, v_lo1_odd);
                        sh_buf.out_u32[n1][local_pair_hi] =
                            pack_f32x2_to_bf16x2(v_hi1, v_hi1_odd);
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_ch_base + SM120A_GU_ROWS_PER_CTA <= inter_size)
            ? SM120A_GU_ROWS_PER_CTA
            : (inter_size - cta_ch_base);
        if (valid_cols == SM120A_GU_ROWS_PER_CTA && ((inter_size & 7) == 0)) {
            const int c4 = tid & 3;
            const int r_step = tid >> 2;
            for (int n = r_step; n < n_tile; n += 32) {
                const int64_t sj = static_cast<int64_t>(j_base + n);
                *reinterpret_cast<uint4*>(
                    mid_out_bf16 + sj * inter_size + cta_ch_base + (c4 << 3)) =
                    *reinterpret_cast<const uint4*>(&sh_buf.out_u32[n][c4 << 2]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t sj = static_cast<int64_t>(j_base + n);
                mid_out_bf16[sj * inter_size + cta_ch_base + c] = sh_buf.out_u16[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

__global__ void __launch_bounds__(MOE_THREADS, TC_MXFP8_PERSIST_CTAS_PER_SM)
mxfp8_moe_down_grouped_sm120a_tc_kernel(
    const uint16_t* __restrict__ mid_in_bf16,
    const int32_t* __restrict__ sorted_job_ids,
    const int4* __restrict__ tile_descs,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int grid_n,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    alignas(16) __shared__ union {
        uint32_t x[2][TC_TILE_M][TC_X_STRIDE_U32];
        float out[TC_TILE_M][TC_OUT_F32_STRIDE];
    } sh_buf;
    __shared__ int32_t sh_jobs[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const bool full_k128 = ((inter_size & (TC_K_TILE - 1)) == 0);

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[2], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const int n_nt = (n_tile + 7) >> 3;
        const int rows_to_stage = n_nt << 3;

        const int cta_row_base = n_tile_idx * TC_ROWS_PER_CTA;
        const int warp_row_base = cta_row_base + warp_id * TC_ROWS_PER_WARP;
        const int r_lo = warp_row_base + group_id;
        const int r_hi = warp_row_base + group_id + 8;
        const bool valid_lo = (r_lo < hidden_size);
        const bool valid_hi = (r_hi < hidden_size);

        if (tid < TC_TILE_M) {
            sh_jobs[tid] = (tid < n_tile)
                ? static_cast<int>(sorted_job_ids[j_base + tid])
                : 0;
        }

        const uint8_t* __restrict__ w_exp =
            w2_fp8 + static_cast<int64_t>(eid) * hidden_size * inter_size;
        const uint8_t* __restrict__ s_exp =
            w2_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;
        const uint8_t* __restrict__ w_lo_row =
            valid_lo ? (w_exp + static_cast<int64_t>(r_lo) * inter_size) : w_exp;
        const uint8_t* __restrict__ w_hi_row =
            valid_hi ? (w_exp + static_cast<int64_t>(r_hi) * inter_size) : w_exp;
        const uint8_t* __restrict__ s_lo_row =
            valid_lo ? (s_exp + static_cast<int64_t>(r_lo >> scale_row_shift) * scale_cols) : s_exp;
        const uint8_t* __restrict__ s_hi_row =
            valid_hi ? (s_exp + static_cast<int64_t>(r_hi >> scale_row_shift) * scale_cols) : s_exp;

        float acc[TC_MAX_NT][4];
        #pragma unroll
        for (int nt = 0; nt < TC_MAX_NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        int stage = 0;
        if (full_k128) {
            load_x_seq_tile_bf16_smem_async(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size, sh_buf.x[0], tid);
            cp_async_wait_group<0>();
        } else {
            load_x_seq_tile_bf16_smem(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size,
                true, sh_buf.x[0], warp_id, lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int k_base = 0; k_base < inter_size; k_base += TC_K_TILE) {
            int tile_k = inter_size - k_base;
            if (tile_k > TC_K_TILE) {
                tile_k = TC_K_TILE;
            }
            const bool has_next = (k_base + TC_K_TILE < inter_size);
            const int next_stage = stage ^ 1;
            if (has_next) {
                if (full_k128) {
                    load_x_seq_tile_bf16_smem_async(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, sh_buf.x[next_stage], tid);
                } else {
                    load_x_seq_tile_bf16_smem(
                        mid_in_bf16, j_base, n_tile, rows_to_stage, k_base + TC_K_TILE,
                        inter_size, true, sh_buf.x[next_stage], warp_id, lane);
                }
            }

            if (warp_row_base < hidden_size) {
                mma_mxfp8_sm120a_k32_warp(
                    w_lo_row, w_hi_row, s_lo_row, s_hi_row, valid_lo, valid_hi,
                    k_base, tile_k, sh_buf.x[stage], n_nt, group_id, tid_in_grp, acc);
            }

            if (has_next) {
                if (full_k128) {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }

        __syncthreads();
        if (warp_row_base < hidden_size) {
            const int local_r_lo = warp_id * TC_ROWS_PER_WARP + group_id;
            const int local_r_hi = local_r_lo + 8;
            #pragma unroll
            for (int nt = 0; nt < TC_MAX_NT; ++nt) {
                if (nt >= n_nt) {
                    break;
                }
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (valid_lo) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_lo] = acc[nt][0];
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_lo] = acc[nt][1];
                    }
                }
                if (valid_hi) {
                    if (n0 < n_tile) {
                        sh_buf.out[n0][local_r_hi] = acc[nt][2];
                    }
                    if (n1 < n_tile) {
                        sh_buf.out[n1][local_r_hi] = acc[nt][3];
                    }
                }
            }
        }
        __syncthreads();

        const int valid_cols = (cta_row_base + TC_ROWS_PER_CTA <= hidden_size)
            ? TC_ROWS_PER_CTA
            : (hidden_size - cta_row_base);
        if (valid_cols == TC_ROWS_PER_CTA && ((hidden_size & 3) == 0)) {
            const int c16 = tid & 15;
            const int r_step = tid >> 4;
            for (int n = r_step; n < n_tile; n += 8) {
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                *reinterpret_cast<float4*>(
                    job_out + j_idx * hidden_size + cta_row_base + (c16 << 2)) =
                    *reinterpret_cast<const float4*>(&sh_buf.out[n][c16 << 2]);
            }
        } else if (valid_cols > 0) {
            const int total_elems = n_tile * valid_cols;
            for (int idx = tid; idx < total_elems; idx += MOE_THREADS) {
                const int n = idx / valid_cols;
                const int c = idx - n * valid_cols;
                const int64_t j_idx = static_cast<int64_t>(sh_jobs[n]);
                job_out[j_idx * hidden_size + cta_row_base + c] = sh_buf.out[n][c];
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// MXFP8 2 <= M <= 8 (FP32-mid spec verify) & < sm_80 persistent 0-SMEM grouped
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, SMALL_M_PERSIST_CTAS_PER_SM)
mxfp8_moe_gate_up_grouped_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ mid_out,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    __shared__ int32_t sh_work_idx;
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int total_work = n_act * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[1], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int act_i = w / grid_n;
        const int row_blk = w - act_i * grid_n;
        const int row = row_blk * SMALL_M_GU_ROWS_PER_CTA + warp_id;
        const int eid = active_experts[act_i];
        const int j_start = static_cast<int>(expert_offsets[eid]);
        const int j_end = static_cast<int>(expert_offsets[eid + 1]);
        if (j_start >= j_end) {
            continue;
        }

        const int64_t g_row_idx = static_cast<int64_t>(eid) * exp_rows + row;
        const int64_t u_row_idx = g_row_idx + inter_size;
        const uint8_t* __restrict__ wg_row = w13_fp8 + g_row_idx * hidden_size;
        const uint8_t* __restrict__ wu_row = w13_fp8 + u_row_idx * hidden_size;
        const uint8_t* __restrict__ s_exp =
            w13_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;
        const uint8_t* __restrict__ sg_row =
            s_exp + static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
        const uint8_t* __restrict__ su_row =
            s_exp + static_cast<int64_t>((row + inter_size) >> scale_row_shift) * scale_cols;

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (n_tile == 1) {
                if (row < inter_size) {
                    const int tok0 =
                        static_cast<int>(ldg_i32(sorted_job_ids + j_base)) / top_k;
                    float acc_g = 0.0f;
                    float acc_u = 0.0f;
                    mxfp8_m1_tile_dot_dual<ALIGNED_16>(
                        wg_row, wu_row, sg_row, su_row, x_ptr,
                        static_cast<int64_t>(tok0) * hidden_size, hidden_size,
                        x_dtype_code, lane, acc_g, acc_u);
                    acc_g = warp_sum_f32(acc_g);
                    acc_u = warp_sum_f32(acc_u);
                    if (lane == 0) {
                        const int64_t sj = static_cast<int64_t>(j_base);
                        mid_out[sj * inter_size + row] =
                            apply_act_mul<ACT_KIND>(acc_g, acc_u, gate_cap, up_cap);
                    }
                }
            } else {
                if (tid < n_tile) {
                    sh_toks[tid] =
                        static_cast<int>(ldg_i32(sorted_job_ids + j_base + tid)) / top_k;
                }
                __syncthreads();

                if (row < inter_size) {
                    if (n_tile == 2) {
                        float acc_g[2];
                        float acc_u[2];
                        mxfp8_grouped_direct_dot_dual<2, true, ALIGNED_16>(
                            wg_row, wu_row, sg_row, su_row, x_ptr, sh_toks, 2,
                            hidden_size, x_dtype_code, lane, acc_g, acc_u);
                        #pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const float g_sum = warp_sum_f32(acc_g[t]);
                            const float u_sum = warp_sum_f32(acc_u[t]);
                            if (lane == 0) {
                                const int64_t sj = static_cast<int64_t>(j_base + t);
                                mid_out[sj * inter_size + row] =
                                    apply_act_mul<ACT_KIND>(g_sum, u_sum, gate_cap, up_cap);
                            }
                        }
                    } else if (n_tile <= 4) {
                        float acc_g[4];
                        float acc_u[4];
                        mxfp8_grouped_direct_dot_dual<4, false, ALIGNED_16>(
                            wg_row, wu_row, sg_row, su_row, x_ptr, sh_toks, n_tile,
                            hidden_size, x_dtype_code, lane, acc_g, acc_u);
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < n_tile) {
                                const float g_sum = warp_sum_f32(acc_g[t]);
                                const float u_sum = warp_sum_f32(acc_u[t]);
                                if (lane == 0) {
                                    const int64_t sj = static_cast<int64_t>(j_base + t);
                                    mid_out[sj * inter_size + row] =
                                        apply_act_mul<ACT_KIND>(g_sum, u_sum, gate_cap, up_cap);
                                }
                            }
                        }
                    } else {
                        float acc_g[GROUPED_TILE_M];
                        float acc_u[GROUPED_TILE_M];
                        mxfp8_grouped_direct_dot_dual<GROUPED_TILE_M, false, ALIGNED_16>(
                            wg_row, wu_row, sg_row, su_row, x_ptr, sh_toks, n_tile,
                            hidden_size, x_dtype_code, lane, acc_g, acc_u);
                        #pragma unroll
                        for (int t = 0; t < GROUPED_TILE_M; ++t) {
                            if (t < n_tile) {
                                const float g_sum = warp_sum_f32(acc_g[t]);
                                const float u_sum = warp_sum_f32(acc_u[t]);
                                if (lane == 0) {
                                    const int64_t sj = static_cast<int64_t>(j_base + t);
                                    mid_out[sj * inter_size + row] =
                                        apply_act_mul<ACT_KIND>(g_sum, u_sum, gate_cap, up_cap);
                                }
                            }
                        }
                    }
                }
                if (j_base + GROUPED_TILE_M < j_end) {
                    __syncthreads();
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, SMALL_M_PERSIST_CTAS_PER_SM)
mxfp8_moe_down_grouped_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    int32_t* __restrict__ tile_meta,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int grid_n,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int total_work = n_act * grid_n;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int w = static_cast<int>(blockIdx.x);
    bool first_iter = true;
    while (true) {
        if (!first_iter) {
            __syncthreads();
            if (tid == 0) {
                sh_work_idx = grid_ctas + atomicAdd(&tile_meta[2], 1);
            }
            __syncthreads();
            w = sh_work_idx;
        }
        first_iter = false;
        if (w >= total_work) {
            break;
        }

        const int act_i = w / grid_n;
        const int row_blk = w - act_i * grid_n;
        const int row_base =
            row_blk * SMALL_M_DN_ROWS_PER_CTA + warp_id * SMALL_M_DN_ROWS_PER_WARP;
        const int eid = active_experts[act_i];
        const int j_start = static_cast<int>(expert_offsets[eid]);
        const int j_end = static_cast<int>(expert_offsets[eid + 1]);
        if (j_start >= j_end || row_base >= hidden_size) {
            continue;
        }

        int n_rows = hidden_size - row_base;
        if (n_rows > SMALL_M_DN_ROWS_PER_WARP) n_rows = SMALL_M_DN_ROWS_PER_WARP;
        const bool vec2_out = (n_rows == 2) && ((hidden_size & 1) == 0);

        const int64_t w_row_idx0 = static_cast<int64_t>(eid) * hidden_size + row_base;
        const uint8_t* __restrict__ w_row0 = w2_fp8 + w_row_idx0 * inter_size;
        const uint8_t* __restrict__ s_exp =
            w2_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols;

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (n_tile == 1) {
                float acc[2][1];
                mxfp8_grouped_direct_dot_single_multi<2, 1, true, ALIGNED_16>(
                    w_row0, s_exp, row_base, hidden_size, scale_cols, scale_row_shift,
                    mid_in, j_base, 1, inter_size, lane, acc);
                const float s0 = warp_sum_f32(acc[0][0]);
                const float s1 = warp_sum_f32(acc[1][0]);
                if (lane == 0) {
                    const int64_t job_idx = static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base));
                    float* out_ptr = job_out + job_idx * hidden_size + row_base;
                    if (vec2_out) {
                        *reinterpret_cast<float2*>(out_ptr) = make_float2(s0, s1);
                    } else {
                        out_ptr[0] = s0;
                        if (n_rows > 1) out_ptr[1] = s1;
                    }
                }
            } else if (n_tile == 2) {
                float acc[2][2];
                mxfp8_grouped_direct_dot_single_multi<2, 2, true, ALIGNED_16>(
                    w_row0, s_exp, row_base, hidden_size, scale_cols, scale_row_shift,
                    mid_in, j_base, 2, inter_size, lane, acc);
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float s0 = warp_sum_f32(acc[0][t]);
                    const float s1 = warp_sum_f32(acc[1][t]);
                    if (lane == 0) {
                        const int64_t job_idx =
                            static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                        float* out_ptr = job_out + job_idx * hidden_size + row_base;
                        if (vec2_out) {
                            *reinterpret_cast<float2*>(out_ptr) = make_float2(s0, s1);
                        } else {
                            out_ptr[0] = s0;
                            if (n_rows > 1) out_ptr[1] = s1;
                        }
                    }
                }
            } else if (n_tile <= 4) {
                float acc[2][4];
                mxfp8_grouped_direct_dot_single_multi<2, 4, false, ALIGNED_16>(
                    w_row0, s_exp, row_base, hidden_size, scale_cols, scale_row_shift,
                    mid_in, j_base, n_tile, inter_size, lane, acc);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_tile) {
                        const float s0 = warp_sum_f32(acc[0][t]);
                        const float s1 = warp_sum_f32(acc[1][t]);
                        if (lane == 0) {
                            const int64_t job_idx =
                                static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                            float* out_ptr = job_out + job_idx * hidden_size + row_base;
                            if (vec2_out) {
                                *reinterpret_cast<float2*>(out_ptr) = make_float2(s0, s1);
                            } else {
                                out_ptr[0] = s0;
                                if (n_rows > 1) out_ptr[1] = s1;
                            }
                        }
                    }
                }
            } else {
                for (int r = 0; r < n_rows; ++r) {
                    const int row = row_base + r;
                    const uint8_t* __restrict__ w_row =
                        w_row0 + static_cast<int64_t>(r) * inter_size;
                    const uint8_t* __restrict__ s_row =
                        s_exp + static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
                    float acc[GROUPED_TILE_M];
                    mxfp8_grouped_direct_dot_single<GROUPED_TILE_M, false, ALIGNED_16>(
                        w_row, s_row, mid_in, j_base, n_tile, inter_size, lane, acc);
                    #pragma unroll
                    for (int t = 0; t < GROUPED_TILE_M; ++t) {
                        if (t < n_tile) {
                            const float s = warp_sum_f32(acc[t]);
                            if (lane == 0) {
                                const int64_t job_idx =
                                    static_cast<int64_t>(ldg_i32(sorted_job_ids + j_base + t));
                                job_out[job_idx * hidden_size + row] = s;
                            }
                        }
                    }
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// Deterministic ascending-expert PSR weighted reduction kernel
// ---------------------------------------------------------------------------

template <bool DETERMINISTIC_PSR, bool VEC4>
__global__ void __launch_bounds__(MOE_THREADS, 4)
nvfp4_moe_psr_reduce_kernel(
    const float* __restrict__ job_out,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    void* __restrict__ y_out,
    int batch_m,
    int top_k,
    int num_experts,
    int hidden_size,
    int out_dtype_code) {
    __shared__ int32_t sh_eid[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_kslot[M1_FUSED_MAX_TOPK];
    __shared__ float sh_weight[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_n_active;

    nvfp4_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int h_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const bool use_smem_sort = (top_k <= M1_FUSED_MAX_TOPK);

    for (int m = static_cast<int>(blockIdx.y);
         m < batch_m;
         m += static_cast<int>(gridDim.y)) {
        const int64_t row_base = static_cast<int64_t>(m) * top_k;

        if (use_smem_sort) {
            if (tid == 0) {
                int cnt = 0;
                for (int k = 0; k < top_k; ++k) {
                    const int eid = static_cast<int>(topk_ids[row_base + k]);
                    if (eid < 0 || eid >= num_experts) {
                        continue;
                    }
                    const float w = topk_weights[row_base + k];
                    if constexpr (DETERMINISTIC_PSR) {
                        int pos = cnt;
                        while (pos > 0 &&
                               (sh_eid[pos - 1] > eid ||
                                (sh_eid[pos - 1] == eid && sh_kslot[pos - 1] > k))) {
                            sh_eid[pos] = sh_eid[pos - 1];
                            sh_kslot[pos] = sh_kslot[pos - 1];
                            sh_weight[pos] = sh_weight[pos - 1];
                            --pos;
                        }
                        sh_eid[pos] = eid;
                        sh_kslot[pos] = k;
                        sh_weight[pos] = w;
                    } else {
                        sh_eid[cnt] = eid;
                        sh_kslot[cnt] = k;
                        sh_weight[cnt] = w;
                    }
                    ++cnt;
                }
                sh_n_active = cnt;
            }
            __syncthreads();

            const int n_active = sh_n_active;
            if constexpr (VEC4) {
                const int h4 = h_idx << 2;
                if (h4 < hidden_size) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int i = 0; i < n_active; ++i) {
                        const float w = sh_weight[i];
                        const int k_slot = sh_kslot[i];
                        const float4 v = ldg_f4(
                            job_out + (row_base + k_slot) * hidden_size + h4);
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                    store_typed_f4(
                        y_out, static_cast<int64_t>(m) * hidden_size + h4, acc, out_dtype_code);
                }
            } else {
                if (h_idx < hidden_size) {
                    float acc = 0.0f;
                    for (int i = 0; i < n_active; ++i) {
                        const float w = sh_weight[i];
                        const int k_slot = sh_kslot[i];
                        acc = fmaf(
                            w, ldg_f32(job_out + (row_base + k_slot) * hidden_size + h_idx), acc);
                    }
                    store_typed_f32(
                        y_out, static_cast<int64_t>(m) * hidden_size + h_idx, acc, out_dtype_code);
                }
            }
            __syncthreads();
        } else {
            const int h = VEC4 ? (h_idx << 2) : h_idx;
            if (h < hidden_size) {
                if constexpr (VEC4) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (DETERMINISTIC_PSR) {
                        int prev_eid = -1;
                        int prev_k = -1;
                        for (int iter = 0; iter < top_k; ++iter) {
                            int best_eid = INT_MAX;
                            int best_k = -1;
                            for (int k = 0; k < top_k; ++k) {
                                const int eid = static_cast<int>(topk_ids[row_base + k]);
                                if (eid < 0 || eid >= num_experts) {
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
                            const float4 v = ldg_f4(
                                job_out + (row_base + best_k) * hidden_size + h);
                            acc.x = fmaf(w, v.x, acc.x);
                            acc.y = fmaf(w, v.y, acc.y);
                            acc.z = fmaf(w, v.z, acc.z);
                            acc.w = fmaf(w, v.w, acc.w);
                            prev_eid = best_eid;
                            prev_k = best_k;
                        }
                    } else {
                        for (int k = 0; k < top_k; ++k) {
                            const int eid = static_cast<int>(topk_ids[row_base + k]);
                            if (eid < 0 || eid >= num_experts) {
                                continue;
                            }
                            const float w = topk_weights[row_base + k];
                            const float4 v = ldg_f4(
                                job_out + (row_base + k) * hidden_size + h);
                            acc.x = fmaf(w, v.x, acc.x);
                            acc.y = fmaf(w, v.y, acc.y);
                            acc.z = fmaf(w, v.z, acc.z);
                            acc.w = fmaf(w, v.w, acc.w);
                        }
                    }
                    store_typed_f4(
                        y_out, static_cast<int64_t>(m) * hidden_size + h, acc, out_dtype_code);
                } else {
                    float acc = 0.0f;
                    if constexpr (DETERMINISTIC_PSR) {
                        int prev_eid = -1;
                        int prev_k = -1;
                        for (int iter = 0; iter < top_k; ++iter) {
                            int best_eid = INT_MAX;
                            int best_k = -1;
                            for (int k = 0; k < top_k; ++k) {
                                const int eid = static_cast<int>(topk_ids[row_base + k]);
                                if (eid < 0 || eid >= num_experts) {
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
                            acc = fmaf(
                                w, ldg_f32(job_out + (row_base + best_k) * hidden_size + h), acc);
                            prev_eid = best_eid;
                            prev_k = best_k;
                        }
                    } else {
                        for (int k = 0; k < top_k; ++k) {
                            const int eid = static_cast<int>(topk_ids[row_base + k]);
                            if (eid < 0 || eid >= num_experts) {
                                continue;
                            }
                            const float w = topk_weights[row_base + k];
                            acc = fmaf(
                                w, ldg_f32(job_out + (row_base + k) * hidden_size + h), acc);
                        }
                    }
                    store_typed_f32(
                        y_out, static_cast<int64_t>(m) * hidden_size + h, acc, out_dtype_code);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host dispatch helpers
// ---------------------------------------------------------------------------

template <bool ALIGNED_32>
static void dispatch_nvfp4_gate_up_m1(
    dim3 grid,
    const void* x_ptr,
    const int32_t* topk_ids,
    const uint8_t* w13_packed,
    const uint8_t* w13_scale,
    const float* w13_outer_scale,
    float* mid_out,
    int num_experts,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<0, ALIGNED_32>, grid, dim3(M1_GU_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<1, ALIGNED_32>, grid, dim3(M1_GU_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<2, ALIGNED_32>, grid, dim3(M1_GU_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<3, ALIGNED_32>, grid, dim3(M1_GU_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_32>
static void dispatch_nvfp4_down_reduce_m1(
    dim3 grid,
    const float* mid_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    const float* w2_outer_scale,
    void* y_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size,
    int out_dtype_code,
    bool deterministic_psr,
    bool use_pdl,
    cudaStream_t stream) {
    if (deterministic_psr) {
        nvfp4_launch_pdl(
            nvfp4_moe_down_reduce_m1_kernel<ALIGNED_32, true>, grid, dim3(M1_DOWN_THREADS), 0,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_packed, w2_scale, w2_outer_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, out_dtype_code);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_down_reduce_m1_kernel<ALIGNED_32, false>, grid, dim3(M1_DOWN_THREADS), 0,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_packed, w2_scale, w2_outer_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, out_dtype_code);
    }
}

template <bool ALIGNED_32>
static void dispatch_nvfp4_gate_up_grouped_tc(
    dim3 grid,
    const void* x_ptr,
    const int32_t* sorted_job_ids,
    const int4* tile_descs,
    int32_t* tile_meta,
    const uint8_t* w13_packed,
    const uint8_t* w13_scale,
    const float* w13_outer_scale,
    uint16_t* mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_tc_kernel<0, ALIGNED_32>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_tc_kernel<1, ALIGNED_32>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_tc_kernel<2, ALIGNED_32>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_tc_kernel<3, ALIGNED_32>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
}

static void dispatch_nvfp4_gate_up_grouped_sm120a_tc(
    dim3 grid,
    const void* x_ptr,
    const int32_t* sorted_job_ids,
    const int4* tile_descs,
    int32_t* tile_meta,
    const uint8_t* w13_packed,
    const uint8_t* w13_scale,
    const float* w13_outer_scale,
    uint16_t* mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_sm120a_tc_kernel<0>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_sm120a_tc_kernel<1>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_sm120a_tc_kernel<2>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_sm120a_tc_kernel<3>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_packed, w13_scale, w13_outer_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_32, bool PACKED_16B_SMEM>
static void dispatch_nvfp4_gate_up_grouped(
    dim3 grid,
    size_t smem_bytes,
    const void* x_ptr,
    const int32_t* expert_offsets,
    const int32_t* sorted_job_ids,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    const uint8_t* w13_packed,
    const uint8_t* w13_scale,
    const float* w13_outer_scale,
    float* mid_out,
    int top_k,
    int inter_size,
    int hidden_size,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    int tile_m_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<0, ALIGNED_32, PACKED_16B_SMEM>, grid,
            dim3(NVFP4_SMALL_M_GU_THREADS), smem_bytes, stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap, tile_m_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<1, ALIGNED_32, PACKED_16B_SMEM>, grid,
            dim3(NVFP4_SMALL_M_GU_THREADS), smem_bytes, stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap, tile_m_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<2, ALIGNED_32, PACKED_16B_SMEM>, grid,
            dim3(NVFP4_SMALL_M_GU_THREADS), smem_bytes, stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap, tile_m_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<3, ALIGNED_32, PACKED_16B_SMEM>, grid,
            dim3(NVFP4_SMALL_M_GU_THREADS), smem_bytes, stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap, tile_m_cap);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_m1(
    dim3 grid,
    const void* x_ptr,
    const int32_t* topk_ids,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale,
    float* mid_out,
    int num_experts,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<0, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<1, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<2, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<3, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_down_reduce_m1(
    dim3 grid,
    const float* mid_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w2_fp8,
    const uint8_t* w2_scale,
    void* y_out,
    int num_experts,
    int top_k,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int out_dtype_code,
    bool deterministic_psr,
    bool use_pdl,
    cudaStream_t stream) {
    if (deterministic_psr) {
        nvfp4_launch_pdl(
            mxfp8_moe_down_reduce_m1_kernel<ALIGNED_16, true>, grid, dim3(M1_DOWN_THREADS), 0,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_fp8, w2_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, scale_rows, scale_cols, scale_row_shift,
            out_dtype_code);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_down_reduce_m1_kernel<ALIGNED_16, false>, grid, dim3(M1_DOWN_THREADS), 0,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_fp8, w2_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, scale_rows, scale_cols, scale_row_shift,
            out_dtype_code);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_grouped_tc(
    dim3 grid,
    const void* x_ptr,
    const int32_t* sorted_job_ids,
    const int4* tile_descs,
    int32_t* tile_meta,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale,
    uint16_t* mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_tc_kernel<0, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_tc_kernel<1, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_tc_kernel<2, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_tc_kernel<3, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
}

static void dispatch_mxfp8_gate_up_grouped_sm120a_tc(
    dim3 grid,
    const void* x_ptr,
    const int32_t* sorted_job_ids,
    const int4* tile_descs,
    int32_t* tile_meta,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale,
    uint16_t* mid_out_bf16,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_sm120a_tc_kernel<0>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_sm120a_tc_kernel<1>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_sm120a_tc_kernel<2>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_sm120a_tc_kernel<3>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, sorted_job_ids, tile_descs, tile_meta,
            w13_fp8, w13_scale, mid_out_bf16,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_grouped(
    dim3 grid,
    const void* x_ptr,
    const int32_t* expert_offsets,
    const int32_t* sorted_job_ids,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    int32_t* tile_meta,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale,
    float* mid_out,
    int grid_n,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<0, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts, tile_meta,
            w13_fp8, w13_scale, mid_out,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<1, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts, tile_meta,
            w13_fp8, w13_scale, mid_out,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<2, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts, tile_meta,
            w13_fp8, w13_scale, mid_out,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<3, ALIGNED_16>, grid, dim3(MOE_THREADS), 0,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts, tile_meta,
            w13_fp8, w13_scale, mid_out,
            grid_n, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
}

static inline void launch_psr_reduce(
    const float* job_out,
    const int32_t* topk_ids,
    const float* topk_weights,
    void* y_out,
    int batch_m,
    int top_k,
    int num_experts,
    int hidden_size,
    int out_dtype_code,
    bool deterministic_psr,
    bool use_pdl,
    cudaStream_t stream) {
    const bool vec4 = ((hidden_size & 3) == 0);
    const int work_h = vec4 ? (hidden_size >> 2) : hidden_size;
    const int grid_x = (work_h + MOE_THREADS - 1) / MOE_THREADS;
    const int grid_y = (batch_m < 65535) ? batch_m : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    if (deterministic_psr) {
        if (vec4) {
            nvfp4_launch_pdl(
                nvfp4_moe_psr_reduce_kernel<true, true>, grid, dim3(MOE_THREADS), 0,
                stream, use_pdl,
                job_out, topk_ids, topk_weights, y_out,
                batch_m, top_k, num_experts, hidden_size, out_dtype_code);
        } else {
            nvfp4_launch_pdl(
                nvfp4_moe_psr_reduce_kernel<true, false>, grid, dim3(MOE_THREADS), 0,
                stream, use_pdl,
                job_out, topk_ids, topk_weights, y_out,
                batch_m, top_k, num_experts, hidden_size, out_dtype_code);
        }
    } else {
        if (vec4) {
            nvfp4_launch_pdl(
                nvfp4_moe_psr_reduce_kernel<false, true>, grid, dim3(MOE_THREADS), 0,
                stream, use_pdl,
                job_out, topk_ids, topk_weights, y_out,
                batch_m, top_k, num_experts, hidden_size, out_dtype_code);
        } else {
            nvfp4_launch_pdl(
                nvfp4_moe_psr_reduce_kernel<false, false>, grid, dim3(MOE_THREADS), 0,
                stream, use_pdl,
                job_out, topk_ids, topk_weights, y_out,
                batch_m, top_k, num_experts, hidden_size, out_dtype_code);
        }
    }
}

static inline void resolve_mxfp8_scale_layout(
    const torch::Tensor& scale,
    int64_t num_experts,
    int64_t rows,
    int64_t cols,
    const char* name,
    int& scale_rows,
    int& scale_cols,
    int& scale_row_shift) {
    TORCH_CHECK(scale.dim() == 3 && scale.size(0) == num_experts,
                name, " must be 3D [E, R_sc, ceil(K/32)]");
    const int64_t expected_cols = (cols + 31) / 32;
    const int64_t rows_2d = (rows + 31) / 32;
    TORCH_CHECK(scale.size(2) == expected_cols,
                name, " last dim mismatch (expected ceil(K/32))");
    if (scale.size(1) == rows) {
        scale_rows = static_cast<int>(rows);
        scale_row_shift = 0;
    } else if (scale.size(1) == rows_2d) {
        scale_rows = static_cast<int>(rows_2d);
        scale_row_shift = 5;
    } else {
        TORCH_CHECK(false, name, " dim 1 must be R (1D [1,32]) or ceil(R/32) (2D [32,32])");
    }
    scale_cols = static_cast<int>(expected_cols);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ entry points
// ---------------------------------------------------------------------------

torch::Tensor mate_cuda_grouped_moe_nvfp4(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_packed,
    torch::Tensor w13_scale,
    torch::Tensor w13_outer_scale,
    torch::Tensor w2_packed,
    torch::Tensor w2_scale,
    torch::Tensor w2_outer_scale,
    int64_t act_kind,
    double gate_cap,
    double up_cap,
    int64_t out_dtype_code,
    bool deterministic_psr) {
    TORCH_CHECK(x.is_cuda() && topk_ids.is_cuda() && topk_weights.is_cuda(),
                "x, topk_ids, and topk_weights must be CUDA tensors");
    TORCH_CHECK(w13_packed.is_cuda() && w13_scale.is_cuda() && w13_outer_scale.is_cuda() &&
                w2_packed.is_cuda() && w2_scale.is_cuda() && w2_outer_scale.is_cuda(),
                "NVFP4 MoE weights and scales must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2 && topk_weights.dim() == 2,
                "x [M, H], topk_ids [M, K], topk_weights [M, K] must be 2D");
    TORCH_CHECK(w13_packed.dim() == 3 && w13_scale.dim() == 3 &&
                w2_packed.dim() == 3 && w2_scale.dim() == 3,
                "NVFP4 weight and scale tensors must be 3D");
    TORCH_CHECK(w13_packed.scalar_type() == torch::kUInt8 &&
                w2_packed.scalar_type() == torch::kUInt8,
                "w13_packed and w2_packed must be uint8");
    TORCH_CHECK(is_fp8_or_byte_tensor(w13_scale) &&
                is_fp8_or_byte_tensor(w2_scale),
                "w13_scale and w2_scale must be uint8 or float8_e4m3fn");
    TORCH_CHECK(act_kind >= 0 && act_kind <= 3,
                "act_kind must be 0 (silu), 1 (gelu_tanh), 2 (situ_clamp), or 3 (situ_tanh)");

    const int64_t batch_m = x.size(0);
    const int64_t hidden_size = x.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t num_experts = w13_packed.size(0);
    const int64_t two_inter = w13_packed.size(1);
    TORCH_CHECK(two_inter > 0 && (two_inter % 2) == 0, "w13_packed dim 1 must be even 2*F");
    const int64_t inter_size = two_inter / 2;

    TORCH_CHECK(hidden_size > 0 && (hidden_size % 16) == 0,
                "NVFP4 hidden_size must be a positive multiple of 16");
    TORCH_CHECK(inter_size > 0 && (inter_size % 16) == 0,
                "NVFP4 inter_size must be a positive multiple of 16");
    TORCH_CHECK(topk_ids.size(0) == batch_m && topk_weights.size(0) == batch_m &&
                topk_weights.size(1) == top_k,
                "topk_ids and topk_weights shape mismatch");
    TORCH_CHECK(w13_packed.size(2) == hidden_size / 2,
                "w13_packed last dim must be H/2");
    TORCH_CHECK(w13_scale.size(0) == num_experts && w13_scale.size(1) == two_inter &&
                w13_scale.size(2) == hidden_size / 16,
                "w13_scale shape must be [E, 2*F, H/16]");
    TORCH_CHECK(w2_packed.size(0) == num_experts && w2_packed.size(1) == hidden_size &&
                w2_packed.size(2) == inter_size / 2,
                "w2_packed shape must be [E, H, F/2]");
    TORCH_CHECK(w2_scale.size(0) == num_experts && w2_scale.size(1) == hidden_size &&
                w2_scale.size(2) == inter_size / 16,
                "w2_scale shape must be [E, H, F/16]");
    TORCH_CHECK(w13_outer_scale.numel() == num_experts && w2_outer_scale.numel() == num_experts,
                "w13_outer_scale and w2_outer_scale must have E elements");

    c10::cuda::CUDAGuard device_guard(x.device());
    const c10::ScalarType out_st = nvfp4_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, hidden_size}, x.options().dtype(out_st));
    if (batch_m == 0 || top_k == 0 || num_experts == 0) {
        y_out.zero_();
        return y_out;
    }

    auto x_c = x.contiguous();
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32)
        ? topk_ids.contiguous()
        : topk_ids.to(torch::kInt32).contiguous();
    auto w_c = (topk_weights.scalar_type() == torch::kFloat32)
        ? topk_weights.contiguous()
        : topk_weights.to(torch::kFloat32).contiguous();
    auto w13_p_c = w13_packed.contiguous();
    auto w13_s_c = w13_scale.contiguous();
    auto w13_os_c = (w13_outer_scale.scalar_type() == torch::kFloat32)
        ? w13_outer_scale.contiguous()
        : w13_outer_scale.to(torch::kFloat32).contiguous();
    auto w2_p_c = w2_packed.contiguous();
    auto w2_s_c = w2_scale.contiguous();
    auto w2_os_c = (w2_outer_scale.scalar_type() == torch::kFloat32)
        ? w2_outer_scale.contiguous()
        : w2_outer_scale.to(torch::kFloat32).contiguous();

    const int x_dtype_code = nvfp4_scalar_type_to_code(x_c.scalar_type());
    const int64_t total_jobs = batch_m * top_k;
    const int dev_idx = static_cast<int>(x_c.device().index());
    const bool use_grouped = (batch_m >= 2);
    const bool use_tc =
        use_grouped && (nvfp4_device_cc_major(dev_idx) >= 8) && (batch_m > SMALL_M_FP32_MAX);
    const bool use_pdl = nvfp4_use_pdl(dev_idx);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool use_m1_fused_down = (!use_grouped && top_k <= M1_FUSED_MAX_TOPK);
    const int64_t need_mid_f32 = use_tc
        ? ((total_jobs * inter_size + 1) / 2)
        : (total_jobs * inter_size);
    const int64_t need_out_f32 = use_m1_fused_down ? 1 : (total_jobs * hidden_size);

    auto ws = acquire_workspace(
        x_c.device(), stream,
        need_mid_f32,
        need_out_f32,
        total_jobs,
        num_experts,
        use_grouped);

    const uint8_t* w13_p_ptr = w13_p_c.data_ptr<uint8_t>();
    const uint8_t* w13_s_ptr = reinterpret_cast<const uint8_t*>(w13_s_c.data_ptr());
    const float* w13_os_ptr = w13_os_c.data_ptr<float>();
    const uint8_t* w2_p_ptr = w2_p_c.data_ptr<uint8_t>();
    const uint8_t* w2_s_ptr = reinterpret_cast<const uint8_t*>(w2_s_c.data_ptr());
    const float* w2_os_ptr = w2_os_c.data_ptr<float>();

    float* mid_ptr = ws.mid.data_ptr<float>();
    float* job_out_ptr = ws.job_out.data_ptr<float>();
    const int32_t* ids_ptr = ids_c.data_ptr<int32_t>();
    const float* tw_ptr = w_c.data_ptr<float>();

    const bool h_aligned32 = ((hidden_size & 31) == 0);
    const bool f_aligned32 = ((inter_size & 31) == 0);

    if (!use_grouped) {
        const dim3 gu_grid(
            static_cast<unsigned int>(
                (inter_size + M1_GU_ROWS_PER_CTA - 1) / M1_GU_ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (h_aligned32) {
            dispatch_nvfp4_gate_up_m1<true>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr,
                mid_ptr, static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        } else {
            dispatch_nvfp4_gate_up_m1<false>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr,
                mid_ptr, static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        }

        if (use_m1_fused_down) {
            const dim3 dn_grid(
                static_cast<unsigned int>(
                    (hidden_size + M1_DOWN_ROWS_PER_CTA - 1) / M1_DOWN_ROWS_PER_CTA),
                1u);
            if (f_aligned32) {
                dispatch_nvfp4_down_reduce_m1<true>(
                    dn_grid, mid_ptr, ids_ptr, tw_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            } else {
                dispatch_nvfp4_down_reduce_m1<false>(
                    dn_grid, mid_ptr, ids_ptr, tw_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            }
            return y_out;
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (f_aligned32) {
            nvfp4_launch_pdl(
                nvfp4_moe_down_m1_kernel<true>, dn_grid, dim3(MOE_THREADS), 0, stream, use_pdl,
                mid_ptr, ids_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        } else {
            nvfp4_launch_pdl(
                nvfp4_moe_down_m1_kernel<false>, dn_grid, dim3(MOE_THREADS), 0, stream, use_pdl,
                mid_ptr, ids_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        }
    } else {
        int32_t* off_ptr = ws.expert_offsets.data_ptr<int32_t>();
        int32_t* sjob_ptr = ws.sorted_job_ids.data_ptr<int32_t>();
        int32_t* act_ptr = ws.active_experts.data_ptr<int32_t>();
        int32_t* nact_ptr = ws.num_active_experts.data_ptr<int32_t>();
        int4* tile_descs_ptr = use_tc
            ? reinterpret_cast<int4*>(ws.tile_descs.data_ptr<int32_t>())
            : nullptr;
        int32_t* tile_meta_ptr = ws.tile_meta.data_ptr<int32_t>();

        launch_group_sort(
            ids_ptr,
            ws.expert_counts.data_ptr<int32_t>(),
            off_ptr,
            ws.expert_cursor.data_ptr<int32_t>(),
            sjob_ptr,
            act_ptr,
            nact_ptr,
            tile_descs_ptr,
            tile_meta_ptr,
            static_cast<int>(total_jobs),
            static_cast<int>(num_experts),
            use_pdl,
            stream);

        if (use_tc) {
            const int sm_count = nvfp4_device_sm_count(dev_idx);
            uint16_t* mid_bf16_ptr = reinterpret_cast<uint16_t*>(mid_ptr);
            const int64_t max_tiles = compute_max_tc_tiles(total_jobs, num_experts);
            const bool use_sm120a = nvfp4_use_sm120a_mma(dev_idx);

            if (use_sm120a && ((hidden_size & 63) == 0)) {
                const int64_t gu_grid_n =
                    (inter_size + SM120A_GU_ROWS_PER_CTA - 1) / SM120A_GU_ROWS_PER_CTA;
                const dim3 gu_grid = compute_persistent_tc_grid(
                    gu_grid_n, max_tiles, sm_count, TC_NVFP4_PERSIST_CTAS_PER_SM);
                dispatch_nvfp4_gate_up_grouped_sm120a_tc(
                    gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_bf16_ptr,
                    static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                    static_cast<int>(inter_size), static_cast<int>(hidden_size),
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            } else {
                const int64_t gu_grid_n =
                    (inter_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
                const dim3 gu_grid = compute_persistent_tc_grid(
                    gu_grid_n, max_tiles, sm_count, TC_NVFP4_PERSIST_CTAS_PER_SM);
                if (h_aligned32) {
                    dispatch_nvfp4_gate_up_grouped_tc<true>(
                        gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_bf16_ptr,
                        static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                        static_cast<int>(inter_size), static_cast<int>(hidden_size),
                        x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
                } else {
                    dispatch_nvfp4_gate_up_grouped_tc<false>(
                        gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_bf16_ptr,
                        static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                        static_cast<int>(inter_size), static_cast<int>(hidden_size),
                        x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
                }
            }

            const int64_t dn_grid_n =
                (hidden_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
            const dim3 dn_grid = compute_persistent_tc_grid(
                dn_grid_n, max_tiles, sm_count, TC_NVFP4_PERSIST_CTAS_PER_SM);
            if (use_sm120a && ((inter_size & 63) == 0)) {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_sm120a_tc_kernel, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            } else if (f_aligned32) {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_tc_kernel<true>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            } else {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_tc_kernel<false>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            }
        } else {
            const int64_t max_active = (num_experts < total_jobs) ? num_experts : total_jobs;
            const int64_t grid_y = (max_active < 65535) ? max_active : 65535;
            const int tile_m_cap =
                static_cast<int>((batch_m < GROUPED_TILE_M) ? batch_m : GROUPED_TILE_M);
            const bool packed_16b_smem = (x_dtype_code != 0);
            const size_t grp_smem =
                static_cast<size_t>(tile_m_cap) * static_cast<size_t>(K_TILE_F4) *
                (packed_16b_smem ? sizeof(uint2) : sizeof(float4));
            const int64_t gu_grid_n =
                (inter_size + NVFP4_SMALL_M_GU_ROWS_PER_CTA - 1) / NVFP4_SMALL_M_GU_ROWS_PER_CTA;
            const dim3 gu_grid(
                static_cast<unsigned int>(gu_grid_n), static_cast<unsigned int>(grid_y));
            if (h_aligned32) {
                if (packed_16b_smem) {
                    dispatch_nvfp4_gate_up_grouped<true, true>(
                        gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                        static_cast<int>(top_k), static_cast<int>(inter_size),
                        static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap),
                        tile_m_cap, use_pdl, stream);
                } else {
                    dispatch_nvfp4_gate_up_grouped<true, false>(
                        gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                        static_cast<int>(top_k), static_cast<int>(inter_size),
                        static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap),
                        tile_m_cap, use_pdl, stream);
                }
            } else {
                if (packed_16b_smem) {
                    dispatch_nvfp4_gate_up_grouped<false, true>(
                        gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                        static_cast<int>(top_k), static_cast<int>(inter_size),
                        static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap),
                        tile_m_cap, use_pdl, stream);
                } else {
                    dispatch_nvfp4_gate_up_grouped<false, false>(
                        gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                        w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                        static_cast<int>(top_k), static_cast<int>(inter_size),
                        static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap),
                        tile_m_cap, use_pdl, stream);
                }
            }

            const int64_t dn_grid_n =
                (hidden_size + SMALL_M_DN_ROWS_PER_CTA - 1) / SMALL_M_DN_ROWS_PER_CTA;
            const dim3 dn_grid(
                static_cast<unsigned int>(dn_grid_n), static_cast<unsigned int>(grid_y));
            if (f_aligned32) {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_kernel<true>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            } else {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_kernel<false>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            }
        }
    }

    launch_psr_reduce(
        job_out_ptr, ids_ptr, tw_ptr, y_out.data_ptr(),
        static_cast<int>(batch_m), static_cast<int>(top_k),
        static_cast<int>(num_experts), static_cast<int>(hidden_size),
        static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);

    return y_out;
}

torch::Tensor mate_cuda_grouped_moe_mxfp8(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_fp8,
    torch::Tensor w13_scale,
    torch::Tensor w2_fp8,
    torch::Tensor w2_scale,
    int64_t act_kind,
    double gate_cap,
    double up_cap,
    int64_t out_dtype_code,
    bool deterministic_psr) {
    TORCH_CHECK(x.is_cuda() && topk_ids.is_cuda() && topk_weights.is_cuda(),
                "x, topk_ids, and topk_weights must be CUDA tensors");
    TORCH_CHECK(w13_fp8.is_cuda() && w13_scale.is_cuda() &&
                w2_fp8.is_cuda() && w2_scale.is_cuda(),
                "MXFP8 MoE weights and scales must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2 && topk_weights.dim() == 2,
                "x [M, H], topk_ids [M, K], topk_weights [M, K] must be 2D");
    TORCH_CHECK(w13_fp8.dim() == 3 && w2_fp8.dim() == 3,
                "w13_fp8 and w2_fp8 must be 3D");
    TORCH_CHECK(is_fp8_or_byte_tensor(w13_fp8) &&
                is_fp8_or_byte_tensor(w2_fp8),
                "w13_fp8 and w2_fp8 must be float8_e4m3fn or uint8");
    TORCH_CHECK(w13_scale.element_size() == 1 && w2_scale.element_size() == 1,
                "w13_scale and w2_scale must be 1-byte UE8M0 tensors");
    TORCH_CHECK(act_kind >= 0 && act_kind <= 3,
                "act_kind must be 0 (silu), 1 (gelu_tanh), 2 (situ_clamp), or 3 (situ_tanh)");

    const int64_t batch_m = x.size(0);
    const int64_t hidden_size = x.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t num_experts = w13_fp8.size(0);
    const int64_t two_inter = w13_fp8.size(1);
    TORCH_CHECK(two_inter > 0 && (two_inter % 2) == 0, "w13_fp8 dim 1 must be even 2*F");
    const int64_t inter_size = two_inter / 2;

    TORCH_CHECK(hidden_size > 0 && inter_size > 0, "hidden_size and inter_size must be positive");
    TORCH_CHECK(topk_ids.size(0) == batch_m && topk_weights.size(0) == batch_m &&
                topk_weights.size(1) == top_k,
                "topk_ids and topk_weights shape mismatch");
    TORCH_CHECK(w13_fp8.size(2) == hidden_size, "w13_fp8 last dim must equal H");
    TORCH_CHECK(w2_fp8.size(0) == num_experts && w2_fp8.size(1) == hidden_size &&
                w2_fp8.size(2) == inter_size,
                "w2_fp8 shape must be [E, H, F]");

    int w13_sc_rows = 0, w13_sc_cols = 0, w13_sc_shift = 0;
    int w2_sc_rows = 0, w2_sc_cols = 0, w2_sc_shift = 0;
    resolve_mxfp8_scale_layout(
        w13_scale, num_experts, two_inter, hidden_size, "w13_scale",
        w13_sc_rows, w13_sc_cols, w13_sc_shift);
    resolve_mxfp8_scale_layout(
        w2_scale, num_experts, hidden_size, inter_size, "w2_scale",
        w2_sc_rows, w2_sc_cols, w2_sc_shift);

    c10::cuda::CUDAGuard device_guard(x.device());
    const c10::ScalarType out_st = nvfp4_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty({batch_m, hidden_size}, x.options().dtype(out_st));
    if (batch_m == 0 || top_k == 0 || num_experts == 0) {
        y_out.zero_();
        return y_out;
    }

    auto x_c = x.contiguous();
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32)
        ? topk_ids.contiguous()
        : topk_ids.to(torch::kInt32).contiguous();
    auto w_c = (topk_weights.scalar_type() == torch::kFloat32)
        ? topk_weights.contiguous()
        : topk_weights.to(torch::kFloat32).contiguous();
    auto w13_f_c = w13_fp8.contiguous();
    auto w13_s_c = w13_scale.contiguous();
    auto w2_f_c = w2_fp8.contiguous();
    auto w2_s_c = w2_scale.contiguous();

    const int x_dtype_code = nvfp4_scalar_type_to_code(x_c.scalar_type());
    const int64_t total_jobs = batch_m * top_k;
    const int dev_idx = static_cast<int>(x_c.device().index());
    const bool use_grouped = (batch_m >= 2);
    const bool use_tc =
        use_grouped && (nvfp4_device_cc_major(dev_idx) >= 8) && (batch_m > SMALL_M_FP32_MAX);
    const bool use_pdl = nvfp4_use_pdl(dev_idx);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool use_m1_fused_down = (!use_grouped && top_k <= M1_FUSED_MAX_TOPK);
    const int64_t need_mid_f32 = use_tc
        ? ((total_jobs * inter_size + 1) / 2)
        : (total_jobs * inter_size);
    const int64_t need_out_f32 = use_m1_fused_down ? 1 : (total_jobs * hidden_size);

    auto ws = acquire_workspace(
        x_c.device(), stream,
        need_mid_f32,
        need_out_f32,
        total_jobs,
        num_experts,
        use_grouped);

    const uint8_t* w13_f_ptr = reinterpret_cast<const uint8_t*>(w13_f_c.data_ptr());
    const uint8_t* w13_s_ptr = reinterpret_cast<const uint8_t*>(w13_s_c.data_ptr());
    const uint8_t* w2_f_ptr = reinterpret_cast<const uint8_t*>(w2_f_c.data_ptr());
    const uint8_t* w2_s_ptr = reinterpret_cast<const uint8_t*>(w2_s_c.data_ptr());

    float* mid_ptr = ws.mid.data_ptr<float>();
    float* job_out_ptr = ws.job_out.data_ptr<float>();
    const int32_t* ids_ptr = ids_c.data_ptr<int32_t>();
    const float* tw_ptr = w_c.data_ptr<float>();

    const bool h_aligned16 = ((hidden_size & 15) == 0);
    const bool f_aligned16 = ((inter_size & 15) == 0);

    if (!use_grouped) {
        const dim3 gu_grid(
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (h_aligned16) {
            dispatch_mxfp8_gate_up_m1<true>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        } else {
            dispatch_mxfp8_gate_up_m1<false>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        }

        if (use_m1_fused_down) {
            const dim3 dn_grid(
                static_cast<unsigned int>(
                    (hidden_size + M1_DOWN_ROWS_PER_CTA - 1) / M1_DOWN_ROWS_PER_CTA),
                1u);
            if (f_aligned16) {
                dispatch_mxfp8_down_reduce_m1<true>(
                    dn_grid, mid_ptr, ids_ptr, tw_ptr, w2_f_ptr, w2_s_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift,
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            } else {
                dispatch_mxfp8_down_reduce_m1<false>(
                    dn_grid, mid_ptr, ids_ptr, tw_ptr, w2_f_ptr, w2_s_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift,
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            }
            return y_out;
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (f_aligned16) {
            nvfp4_launch_pdl(
                mxfp8_moe_down_m1_kernel<true>, dn_grid, dim3(MOE_THREADS), 0, stream, use_pdl,
                mid_ptr, ids_ptr, w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        } else {
            nvfp4_launch_pdl(
                mxfp8_moe_down_m1_kernel<false>, dn_grid, dim3(MOE_THREADS), 0, stream, use_pdl,
                mid_ptr, ids_ptr, w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        }
    } else {
        int32_t* off_ptr = ws.expert_offsets.data_ptr<int32_t>();
        int32_t* sjob_ptr = ws.sorted_job_ids.data_ptr<int32_t>();
        int32_t* act_ptr = ws.active_experts.data_ptr<int32_t>();
        int32_t* nact_ptr = ws.num_active_experts.data_ptr<int32_t>();
        int4* tile_descs_ptr = use_tc
            ? reinterpret_cast<int4*>(ws.tile_descs.data_ptr<int32_t>())
            : nullptr;
        int32_t* tile_meta_ptr = ws.tile_meta.data_ptr<int32_t>();

        launch_group_sort(
            ids_ptr,
            ws.expert_counts.data_ptr<int32_t>(),
            off_ptr,
            ws.expert_cursor.data_ptr<int32_t>(),
            sjob_ptr,
            act_ptr,
            nact_ptr,
            tile_descs_ptr,
            tile_meta_ptr,
            static_cast<int>(total_jobs),
            static_cast<int>(num_experts),
            use_pdl,
            stream);

        const int sm_count = nvfp4_device_sm_count(dev_idx);
        if (use_tc) {
            uint16_t* mid_bf16_ptr = reinterpret_cast<uint16_t*>(mid_ptr);
            const int64_t max_tiles = compute_max_tc_tiles(total_jobs, num_experts);
            const bool use_sm120a = nvfp4_use_sm120a_mma(dev_idx);

            if (use_sm120a && ((hidden_size & 31) == 0)) {
                const int64_t gu_grid_n =
                    (inter_size + SM120A_GU_ROWS_PER_CTA - 1) / SM120A_GU_ROWS_PER_CTA;
                const dim3 gu_grid = compute_persistent_tc_grid(
                    gu_grid_n, max_tiles, sm_count, TC_MXFP8_PERSIST_CTAS_PER_SM);
                dispatch_mxfp8_gate_up_grouped_sm120a_tc(
                    gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w13_f_ptr, w13_s_ptr, mid_bf16_ptr,
                    static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                    static_cast<int>(inter_size), static_cast<int>(hidden_size),
                    w13_sc_rows, w13_sc_cols, w13_sc_shift,
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            } else {
                const int64_t gu_grid_n = (inter_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
                const dim3 gu_grid = compute_persistent_tc_grid(
                    gu_grid_n, max_tiles, sm_count, TC_MXFP8_PERSIST_CTAS_PER_SM);
                if (h_aligned16) {
                    dispatch_mxfp8_gate_up_grouped_tc<true>(
                        gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                        w13_f_ptr, w13_s_ptr, mid_bf16_ptr,
                        static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                        static_cast<int>(inter_size), static_cast<int>(hidden_size),
                        w13_sc_rows, w13_sc_cols, w13_sc_shift,
                        x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
                } else {
                    dispatch_mxfp8_gate_up_grouped_tc<false>(
                        gu_grid, x_c.data_ptr(), sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                        w13_f_ptr, w13_s_ptr, mid_bf16_ptr,
                        static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                        static_cast<int>(inter_size), static_cast<int>(hidden_size),
                        w13_sc_rows, w13_sc_cols, w13_sc_shift,
                        x_dtype_code, static_cast<int>(act_kind),
                        static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
                }
            }

            const int64_t dn_grid_n = (hidden_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
            const dim3 dn_grid = compute_persistent_tc_grid(
                dn_grid_n, max_tiles, sm_count, TC_MXFP8_PERSIST_CTAS_PER_SM);
            if (use_sm120a && ((inter_size & 31) == 0)) {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_sm120a_tc_kernel, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            } else if (f_aligned16) {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_tc_kernel<true>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            } else {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_tc_kernel<false>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_bf16_ptr, sjob_ptr, tile_descs_ptr, tile_meta_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            }
        } else {
            const int64_t max_active = (num_experts < total_jobs) ? num_experts : total_jobs;
            const int64_t gu_grid_n =
                (inter_size + SMALL_M_GU_ROWS_PER_CTA - 1) / SMALL_M_GU_ROWS_PER_CTA;
            const dim3 gu_grid = compute_persistent_tc_grid(
                gu_grid_n, max_active, sm_count, SMALL_M_PERSIST_CTAS_PER_SM);
            if (h_aligned16) {
                dispatch_mxfp8_gate_up_grouped<true>(
                    gu_grid, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr, tile_meta_ptr,
                    w13_f_ptr, w13_s_ptr, mid_ptr,
                    static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                    static_cast<int>(inter_size), static_cast<int>(hidden_size),
                    w13_sc_rows, w13_sc_cols, w13_sc_shift,
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            } else {
                dispatch_mxfp8_gate_up_grouped<false>(
                    gu_grid, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr, tile_meta_ptr,
                    w13_f_ptr, w13_s_ptr, mid_ptr,
                    static_cast<int>(gu_grid_n), static_cast<int>(top_k),
                    static_cast<int>(inter_size), static_cast<int>(hidden_size),
                    w13_sc_rows, w13_sc_cols, w13_sc_shift,
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            }

            const int64_t dn_grid_n =
                (hidden_size + SMALL_M_DN_ROWS_PER_CTA - 1) / SMALL_M_DN_ROWS_PER_CTA;
            const dim3 dn_grid = compute_persistent_tc_grid(
                dn_grid_n, max_active, sm_count, SMALL_M_PERSIST_CTAS_PER_SM);
            if (f_aligned16) {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_kernel<true>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr, tile_meta_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            } else {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_kernel<false>, dn_grid, dim3(MOE_THREADS), 0,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr, tile_meta_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(dn_grid_n),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            }
        }
    }

    launch_psr_reduce(
        job_out_ptr, ids_ptr, tw_ptr, y_out.data_ptr(),
        static_cast<int>(batch_m), static_cast<int>(top_k),
        static_cast<int>(num_experts), static_cast<int>(hidden_size),
        static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);

    return y_out;
}

void register_nvfp4_moe_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_grouped_moe_nvfp4", &mate_cuda_grouped_moe_nvfp4,
          "Native CUDA grouped top-k NVFP4 MoE FFN (M=1 fused fast path and M>=2 TC grouped)",
          py::arg("x"),
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("w13_packed"),
          py::arg("w13_scale"),
          py::arg("w13_outer_scale"),
          py::arg("w2_packed"),
          py::arg("w2_scale"),
          py::arg("w2_outer_scale"),
          py::arg("act_kind") = 0,
          py::arg("gate_cap") = 0.0,
          py::arg("up_cap") = 0.0,
          py::arg("out_dtype_code") = 2,
          py::arg("deterministic_psr") = true);

    m.def("mate_cuda_grouped_moe_mxfp8", &mate_cuda_grouped_moe_mxfp8,
          "Native CUDA grouped top-k MXFP8 MoE FFN (2D [32,32] and 1D [1,32] UE8M0 scales)",
          py::arg("x"),
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("w13_fp8"),
          py::arg("w13_scale"),
          py::arg("w2_fp8"),
          py::arg("w2_scale"),
          py::arg("act_kind") = 0,
          py::arg("gate_cap") = 0.0,
          py::arg("up_cap") = 0.0,
          py::arg("out_dtype_code") = 2,
          py::arg("deterministic_psr") = true);
}

}  // namespace mate_nvfp4_moe
