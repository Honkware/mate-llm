// Native CUDA-Graph-safe grouped top-k NVFP4 and MXFP8 MoE FFN kernels.
// Targets sm_89 (Ada) and sm_120a (Blackwell) with zero host syncs and zero stack spills.
//
// Pipelines:
//   NVFP4 (E2M1 4-bit weights, 16-elem FP8 E4M3FN block scales, per-expert FP32 outer_scale):
//     M == 1:
//       - nvfp4_moe_gate_up_m1_kernel:      grid=(ceil(F/4), top_k), full-x SMEM (H<=4096) with
//                                           pre-barrier c=0 + overlapped 256-tail uint4 prefetch
//       - nvfp4_moe_down_reduce_m1_kernel:  grid=(ceil(H/2), 1), 2-row warp-pair parallel experts,
//                                           pair-local bar.sync, PDL pre-wait + expert-pipelined w2
//       - (top_k > 64 fallback: nvfp4_moe_down_m1_kernel + nvfp4_moe_psr_reduce_kernel)
//       - sm_120a Programmatic Dependent Launch (PDL) overlaps gate_up_m1 and down_reduce_m1
//     2 <= M <= 8 (speculative verify, exact FP32-mid parity with M == 1):
//       - group_sort_single_cta_kernel: compact active_experts list + expert_offsets
//       - nvfp4_moe_gate_up_grouped_kernel / nvfp4_moe_down_grouped_kernel: zero-idle-lane
//         FP32-mid grouped kernels with dynamic SMEM sized to min(M, 8) and contiguous sorted mid
//       - nvfp4_moe_psr_reduce_kernel: SMEM-sorted vectorized float4 deterministic PSR reduce
//     M >= 9 (sm_80+ Ada sm_89 and Blackwell sm_120a batched decode/prefill):
//       - group_sort_single_cta_kernel: compact active_experts + active M-tile descriptor table
//         (eid, j_base, n_tile) + zeroed persistent work counters (zero empty-expert CTA waste)
//       - nvfp4_moe_gate_up_grouped_tc_kernel: persistent work-stealing grid (sm_count * 5),
//         double-buffered cp.async sh_x[2][16][68] (+8 BF16 pad), register-SHFL NVFP4 m16n8k16 MMA
//       - nvfp4_moe_down_grouped_tc_kernel:    persistent work-stealing grid (sm_count * 5),
//         double-buffered cp.async sh_x[2][16][68] (+8 BF16 pad), register-SHFL NVFP4 m16n8k16 MMA
//       - nvfp4_moe_psr_reduce_kernel: SMEM-sorted vectorized float4 deterministic PSR reduce
//
//   MXFP8 (FP8 E4M3FN weights, UE8M0 2D [32,32] or 1D [1,32] block scales):
//     Same M == 1 full-x + 2-row pair-barrier expert-pipelined down_reduce_m1 + PDL,
//     2 <= M <= 8 FP32-mid zero-idle-lane, and M >= 9 persistent active-tile double-buffered
//     cp.async Swap-AB m16n8k16 BF16 Tensor-Core grouped pipelines.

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
constexpr int K_TILE = 1024;
constexpr int K_TILE_CHUNKS = 32;      // 32 lanes * 32 elems/lane = 1024
constexpr int K_CHUNK_F4_STRIDE = 9;   // 8 float4s + 1 pad float4 -> 0 SMEM bank conflicts
constexpr int K_TILE_F4_STRIDE = K_TILE_CHUNKS * K_CHUNK_F4_STRIDE;  // 288 float4s/token
constexpr int GROUPED_TILE_M = 8;
constexpr int SMALL_M_FP32_MAX = 8;    // Keep FP32 mid for M=2..8 spec verify parity with M=1
constexpr int M1_FULL_X_MAX_K = 4096;  // Stage full x vector in SMEM once (H=2304 -> 10.1 KB)
constexpr int M1_DOWN_FULL_X_MAX_K = 1280;  // Stage full mid vector per pair (F=1152 -> 10.1 KB)
constexpr int M1_DOWN_ROWS_PER_CTA = 2;     // 2 rows/CTA -> 1152 CTAs for H=2304 (1 wave @ 7/SM)
constexpr int SORT_SMEM_MAX_EXPERTS = 2048;
constexpr int M1_FUSED_MAX_TOPK = 64;

// Swap-AB m16n8k16 BF16 Tensor-Core grouped tiling constants (sm_80+).
constexpr int TC_ROWS_PER_WARP = 16;
constexpr int TC_ROWS_PER_CTA = MOE_WARPS * TC_ROWS_PER_WARP;  // 64 output rows/CTA
constexpr int TC_TILE_M = 16;                                  // 2 * 8 token columns
constexpr int TC_K_TILE = 128;
constexpr int TC_X_STRIDE_U32 = 68;   // 64 bf16x2 + 4 u32 (+8 BF16 pad, 16B aligned, 0 conflicts)
constexpr int TC_W8_STRIDE_U32 = 36;  // 32 u32 (128B) + 4 pad (16B aligned, 0 bank conflicts)
constexpr int TC_NVFP4_PERSIST_CTAS_PER_SM = 5;
constexpr int TC_MXFP8_PERSIST_CTAS_PER_SM = 4;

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

__device__ __forceinline__ float load_typed_f32(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ float4 load_typed_f4(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + idx);
    }
    if (dtype_code == 1) {
        const uint2 raw =
            *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(ptr) + idx);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    const uint2 raw =
        *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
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

// Named 64-thread hardware barrier for independent warp-pairs in M == 1 down_reduce_m1.
__device__ __forceinline__ void pair_barrier(int pair_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (pair_id == 0) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 64;\n" ::: "memory");
    }
#else
    (void)pair_id;
    __syncthreads();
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
// Bit-exact FP4 E2M1, FP8 E4M3FN, UE8M0 decoders and BF16 Tensor-Core MMA
// ---------------------------------------------------------------------------

// Pure-ALU bit-exact E2M1 nibble -> BF16 16-bit encoding (zero FP ops, zero SMEM).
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

// Pure-ALU bit-exact E2M1 nibble -> FP32 (zero I2F XU instructions, zero FMUL).
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    return __uint_as_float(e2m1_nibble_to_bf16_u32(nib) << 16);
}

// Pack 1 byte (low nibble = even col, high nibble = odd col) into bf16x2 (uint32_t).
__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t byte_val) {
    const uint32_t lo = e2m1_nibble_to_bf16_u32(byte_val & 0xFu);
    const uint32_t hi = e2m1_nibble_to_bf16_u32((byte_val >> 4) & 0xFu);
    return lo | (hi << 16);
}

// Pure-ALU bit-exact FP8 E4M3FN byte -> BF16 16-bit encoding (zero FP ops, zero SMEM).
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

// Pure-ALU bit-exact FP8 E4M3FN byte -> FP32 (zero I2F XU instructions, zero FMUL).
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t u) {
    return __uint_as_float(fp8_e4m3fn_to_bf16_u32(u) << 16);
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t p16) {
    const uint32_t lo = fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>(p16 & 0xFFu));
    const uint32_t hi = fp8_e4m3fn_to_bf16_u32(static_cast<uint8_t>((p16 >> 8) & 0xFFu));
    return lo | (hi << 16);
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
// Cooperative bank-conflict-free SMEM x tile loaders
// ---------------------------------------------------------------------------

// Cooperative float4 SMEM loader for an arbitrary span tile_k (stride 9 float4s per 32 elems).
__device__ __forceinline__ void load_x_row_span_smem(
    const void* __restrict__ x_ptr,
    int64_t row_off,
    int k_base,
    int tile_k,
    int k_dim,
    int dtype_code,
    bool k_aligned4,
    float4* __restrict__ sh_row,
    int local_tid,
    int num_threads) {
    const int n_f4 = (tile_k + 3) >> 2;
    for (int f4_idx = local_tid; f4_idx < n_f4; f4_idx += num_threads) {
        const int col = k_base + (f4_idx << 2);
        if (col >= k_dim) {
            break;
        }
        const int chunk = f4_idx >> 3;
        const int sub = f4_idx & 7;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col + 4 <= k_dim) {
            if (k_aligned4) {
                v = load_typed_f4(x_ptr, row_off + col, dtype_code);
            } else {
                v.x = load_typed_f32(x_ptr, row_off + col + 0, dtype_code);
                v.y = load_typed_f32(x_ptr, row_off + col + 1, dtype_code);
                v.z = load_typed_f32(x_ptr, row_off + col + 2, dtype_code);
                v.w = load_typed_f32(x_ptr, row_off + col + 3, dtype_code);
            }
        } else {
            v.x = load_typed_f32(x_ptr, row_off + col + 0, dtype_code);
            if (col + 1 < k_dim) v.y = load_typed_f32(x_ptr, row_off + col + 1, dtype_code);
            if (col + 2 < k_dim) v.z = load_typed_f32(x_ptr, row_off + col + 2, dtype_code);
        }
        sh_row[chunk * K_CHUNK_F4_STRIDE + sub] = v;
    }
}

// Float4 SMEM loader for a single K_TILE (up to 1024 elems -> 288 float4s) using MOE_THREADS.
__device__ __forceinline__ void load_x_row_tile_smem(
    const void* __restrict__ x_ptr,
    int64_t row_off,
    int k_base,
    int k_dim,
    int dtype_code,
    bool k_aligned4,
    float4* __restrict__ sh_row,
    int tid) {
    int tile_k = k_dim - k_base;
    if (tile_k > K_TILE) tile_k = K_TILE;
    load_x_row_span_smem(
        x_ptr, row_off, k_base, tile_k, k_dim, dtype_code, k_aligned4, sh_row, tid, MOE_THREADS);
}

__device__ __forceinline__ int sh_x_f4_index(int rel_col) {
    const int f4_idx = rel_col >> 2;
    return (f4_idx >> 3) * K_CHUNK_F4_STRIDE + (f4_idx & 7);
}

// Compact BF16 SMEM loader for Swap-AB m16n8k16 grouped kernels (indirect row ids).
// Stages rows_to_stage (8 or 16) tokens x TC_K_TILE (128) BF16 elems into sh_x[16][68].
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
    float acc = e2m1_nibble_to_f32(w_u16 & 0xFu) * x0.x;
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 4) & 0xFu), x0.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 8) & 0xFu), x0.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u16 >> 12) & 0xFu), x0.w, acc);
    return acc;
}

// Dot product of 8 FP4 E2M1 weights packed in 1 uint32 (low nibble = even col)
// against 2 float4s (8 elements of x).
__device__ __forceinline__ float dot8_e2m1_f4(uint32_t w_u32, float4 x0, float4 x1) {
    float acc = e2m1_nibble_to_f32(w_u32 & 0xFu) * x0.x;
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 4) & 0xFu), x0.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 8) & 0xFu), x0.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 12) & 0xFu), x0.w, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 16) & 0xFu), x1.x, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 20) & 0xFu), x1.y, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 24) & 0xFu), x1.z, acc);
    acc = fmaf(e2m1_nibble_to_f32((w_u32 >> 28) & 0xFu), x1.w, acc);
    return acc;
}

// Zero-idle-lane NVFP4 dual (gate + up) M == 1 tile dot product.
// Supports both single K_TILE (<= 1024) and full-x SMEM spans (up to M1_FULL_X_MAX_K)
// with 1-stage register prefetch across full 1024-elem uint4 chunks, overlapped 256-elem
// tail prefetch (Inkling H=2304 = 2*1024 + 256), and zero-idle-lane 512/256/128/tail dispatch.
template <bool ALIGNED_32>
__device__ __forceinline__ void nvfp4_m1_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const float4* __restrict__ sh_x,
    int k_base,
    int tile_k,
    int lane,
    float& acc_g,
    float& acc_u) {
    const int n_full = tile_k >> 10;
    int rel = n_full << 10;
    if (n_full > 0) {
        auto load_chunk = [&](int c_idx, uint4& vg, uint4& vu,
                              float& sg0, float& sg1, float& su0, float& su1) {
            const int col0 = k_base + (c_idx << 10) + lane * 32;
            const int byte_off = col0 >> 1;
            const int sc_off = col0 >> 4;
            if constexpr (ALIGNED_32) {
                vg = ldg_weight_u4(wg_row + byte_off);
                vu = ldg_weight_u4(wu_row + byte_off);
                const uint16_t sgp = ldg_u16(sg_row + sc_off);
                const uint16_t sup = ldg_u16(su_row + sc_off);
                sg0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp & 0xFFu));
                sg1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp >> 8));
                su0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup & 0xFFu));
                su1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup >> 8));
            } else {
                const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
                const uint2 vg_hi = ldg_weight_u2(wg_row + byte_off + 8);
                const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
                const uint2 vu_hi = ldg_weight_u2(wu_row + byte_off + 8);
                vg = make_uint4(vg_lo.x, vg_lo.y, vg_hi.x, vg_hi.y);
                vu = make_uint4(vu_lo.x, vu_lo.y, vu_hi.x, vu_hi.y);
                sg0 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off));
                sg1 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off + 1));
                su0 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off));
                su1 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off + 1));
            }
        };

        const bool has_tail256 = ((tile_k - rel) == 256);
        uint32_t vg_tail = 0u, vu_tail = 0u;
        float sg_tail = 0.0f, su_tail = 0.0f;

        uint4 vg_cur, vu_cur;
        float sg0_cur, sg1_cur, su0_cur, su1_cur;
        load_chunk(0, vg_cur, vu_cur, sg0_cur, sg1_cur, su0_cur, su1_cur);

        for (int c = 0; c < n_full; ++c) {
            uint4 vg_nxt, vu_nxt;
            float sg0_nxt = 0.0f, sg1_nxt = 0.0f, su0_nxt = 0.0f, su1_nxt = 0.0f;
            if (c + 1 < n_full) {
                load_chunk(c + 1, vg_nxt, vu_nxt, sg0_nxt, sg1_nxt, su0_nxt, su1_nxt);
            } else if (has_tail256) {
                const int tcol = k_base + rel + lane * 8;
                vg_tail = ldg_weight_u32(wg_row + (tcol >> 1));
                vu_tail = ldg_weight_u32(wu_row + (tcol >> 1));
                sg_tail = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (tcol >> 4)));
                su_tail = fp8_e4m3fn_to_f32(ldg_u8(su_row + (tcol >> 4)));
            }

            const int f4_base = c * K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;
            {
                const float4 x0 = sh_x[f4_base + 0];
                const float4 x1 = sh_x[f4_base + 1];
                const float4 x2 = sh_x[f4_base + 2];
                const float4 x3 = sh_x[f4_base + 3];
                const float dg0 = dot8_e2m1_f4(vg_cur.x, x0, x1) + dot8_e2m1_f4(vg_cur.y, x2, x3);
                const float du0 = dot8_e2m1_f4(vu_cur.x, x0, x1) + dot8_e2m1_f4(vu_cur.y, x2, x3);
                acc_g = fmaf(dg0, sg0_cur, acc_g);
                acc_u = fmaf(du0, su0_cur, acc_u);
            }
            {
                const float4 x4 = sh_x[f4_base + 4];
                const float4 x5 = sh_x[f4_base + 5];
                const float4 x6 = sh_x[f4_base + 6];
                const float4 x7 = sh_x[f4_base + 7];
                const float dg1 = dot8_e2m1_f4(vg_cur.z, x4, x5) + dot8_e2m1_f4(vg_cur.w, x6, x7);
                const float du1 = dot8_e2m1_f4(vu_cur.z, x4, x5) + dot8_e2m1_f4(vu_cur.w, x6, x7);
                acc_g = fmaf(dg1, sg1_cur, acc_g);
                acc_u = fmaf(du1, su1_cur, acc_u);
            }

            if (c + 1 < n_full) {
                vg_cur = vg_nxt;
                vu_cur = vu_nxt;
                sg0_cur = sg0_nxt;
                sg1_cur = sg1_nxt;
                su0_cur = su0_nxt;
                su1_cur = su1_nxt;
            }
        }

        if (has_tail256) {
            const int f4_base = sh_x_f4_index(rel + lane * 8);
            const float4 x0 = sh_x[f4_base + 0];
            const float4 x1 = sh_x[f4_base + 1];
            acc_g = fmaf(dot8_e2m1_f4(vg_tail, x0, x1), sg_tail, acc_g);
            acc_u = fmaf(dot8_e2m1_f4(vu_tail, x0, x1), su_tail, acc_u);
            return;
        }
    }

    if (rel >= tile_k) {
        return;
    }

    if (tile_k - rel >= 512) {
        const int rel_col = rel + lane * 16;
        const int col = k_base + rel_col;
        const uint2 vg = ldg_weight_u2(wg_row + (col >> 1));
        const uint2 vu = ldg_weight_u2(wu_row + (col >> 1));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        const float4 x0 = sh_x[f4_base + 0];
        const float4 x1 = sh_x[f4_base + 1];
        const float4 x2 = sh_x[f4_base + 2];
        const float4 x3 = sh_x[f4_base + 3];
        acc_g = fmaf(dot8_e2m1_f4(vg.x, x0, x1) + dot8_e2m1_f4(vg.y, x2, x3), sg, acc_g);
        acc_u = fmaf(dot8_e2m1_f4(vu.x, x0, x1) + dot8_e2m1_f4(vu.y, x2, x3), su, acc_u);
        rel += 512;
    }
    if (tile_k - rel >= 256) {
        const int rel_col = rel + lane * 8;
        const int col = k_base + rel_col;
        const uint32_t vg = ldg_weight_u32(wg_row + (col >> 1));
        const uint32_t vu = ldg_weight_u32(wu_row + (col >> 1));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        const float4 x0 = sh_x[f4_base + 0];
        const float4 x1 = sh_x[f4_base + 1];
        acc_g = fmaf(dot8_e2m1_f4(vg, x0, x1), sg, acc_g);
        acc_u = fmaf(dot8_e2m1_f4(vu, x0, x1), su, acc_u);
        rel += 256;
    }
    if (tile_k - rel >= 128) {
        const int rel_col = rel + lane * 4;
        const int col = k_base + rel_col;
        const uint32_t vg = static_cast<uint32_t>(ldg_weight_u16(wg_row + (col >> 1)));
        const uint32_t vu = static_cast<uint32_t>(ldg_weight_u16(wu_row + (col >> 1)));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const float4 x0 = sh_x[sh_x_f4_index(rel_col)];
        acc_g = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g);
        acc_u = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u);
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
            const float4 x0 = sh_x[sh_x_f4_index(rel_col)];
            acc_g = fmaf(dot4_e2m1_f4(vg, x0), sg, acc_g);
            acc_u = fmaf(dot4_e2m1_f4(vu, x0), su, acc_u);
        }
    }
}

// Zero-idle-lane NVFP4 single-row M == 1 tile dot product (for down projection).
// Handles full-F spans (e.g. F=1152 = 1024 + 128) in a single call with overlapped tail prefetch.
template <bool ALIGNED_32>
__device__ __forceinline__ float nvfp4_m1_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float4* __restrict__ sh_x,
    int k_base,
    int tile_k,
    int lane) {
    float acc = 0.0f;
    const int n_full = tile_k >> 10;
    int rel = n_full << 10;

    if (n_full == 1 && (tile_k - rel) == 128) {
        // Common Inkling F=1152 path: issue both 1024-elem uint4 and 128-elem uint16 loads together.
        const int col0 = k_base + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int tail_rel = 1024 + lane * 4;
        const int tail_col = k_base + tail_rel;

        uint4 vw;
        float s0, s1;
        if constexpr (ALIGNED_32) {
            vw = ldg_weight_u4(w_row + byte_off);
            const uint16_t sp = ldg_u16(s_row + sc_off);
            s0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp & 0xFFu));
            s1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp >> 8));
        } else {
            const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
            const uint2 vw_hi = ldg_weight_u2(w_row + byte_off + 8);
            vw = make_uint4(vw_lo.x, vw_lo.y, vw_hi.x, vw_hi.y);
            s0 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off));
            s1 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off + 1));
        }
        const uint32_t vw_tail = static_cast<uint32_t>(ldg_weight_u16(w_row + (tail_col >> 1)));
        const float sc_tail = fp8_e4m3fn_to_f32(ldg_u8(s_row + (tail_col >> 4)));

        const int f4_base = lane * K_CHUNK_F4_STRIDE;
        const float d0 =
            dot8_e2m1_f4(vw.x, sh_x[f4_base + 0], sh_x[f4_base + 1]) +
            dot8_e2m1_f4(vw.y, sh_x[f4_base + 2], sh_x[f4_base + 3]);
        acc = fmaf(d0, s0, acc);

        const float d1 =
            dot8_e2m1_f4(vw.z, sh_x[f4_base + 4], sh_x[f4_base + 5]) +
            dot8_e2m1_f4(vw.w, sh_x[f4_base + 6], sh_x[f4_base + 7]);
        acc = fmaf(d1, s1, acc);

        acc = fmaf(dot4_e2m1_f4(vw_tail, sh_x[sh_x_f4_index(tail_rel)]), sc_tail, acc);
        return acc;
    }

    for (int c = 0; c < n_full; ++c) {
        const int col0 = k_base + (c << 10) + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int f4_base = c * K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;

        uint4 vw;
        float s0, s1;
        if constexpr (ALIGNED_32) {
            vw = ldg_weight_u4(w_row + byte_off);
            const uint16_t sp = ldg_u16(s_row + sc_off);
            s0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp & 0xFFu));
            s1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp >> 8));
        } else {
            const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
            const uint2 vw_hi = ldg_weight_u2(w_row + byte_off + 8);
            vw = make_uint4(vw_lo.x, vw_lo.y, vw_hi.x, vw_hi.y);
            s0 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off));
            s1 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off + 1));
        }

        const float d0 =
            dot8_e2m1_f4(vw.x, sh_x[f4_base + 0], sh_x[f4_base + 1]) +
            dot8_e2m1_f4(vw.y, sh_x[f4_base + 2], sh_x[f4_base + 3]);
        acc = fmaf(d0, s0, acc);

        const float d1 =
            dot8_e2m1_f4(vw.z, sh_x[f4_base + 4], sh_x[f4_base + 5]) +
            dot8_e2m1_f4(vw.w, sh_x[f4_base + 6], sh_x[f4_base + 7]);
        acc = fmaf(d1, s1, acc);
    }

    if (rel >= tile_k) {
        return acc;
    }

    if (tile_k - rel >= 512) {
        const int rel_col = rel + lane * 16;
        const int col = k_base + rel_col;
        const uint2 vw = ldg_weight_u2(w_row + (col >> 1));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        const float d =
            dot8_e2m1_f4(vw.x, sh_x[f4_base + 0], sh_x[f4_base + 1]) +
            dot8_e2m1_f4(vw.y, sh_x[f4_base + 2], sh_x[f4_base + 3]);
        acc = fmaf(d, sc, acc);
        rel += 512;
    }
    if (tile_k - rel >= 256) {
        const int rel_col = rel + lane * 8;
        const int col = k_base + rel_col;
        const uint32_t vw = ldg_weight_u32(w_row + (col >> 1));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        acc = fmaf(dot8_e2m1_f4(vw, sh_x[f4_base + 0], sh_x[f4_base + 1]), sc, acc);
        rel += 256;
    }
    if (tile_k - rel >= 128) {
        const int rel_col = rel + lane * 4;
        const int col = k_base + rel_col;
        const uint32_t vw = static_cast<uint32_t>(ldg_weight_u16(w_row + (col >> 1)));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        acc = fmaf(dot4_e2m1_f4(vw, sh_x[sh_x_f4_index(rel_col)]), sc, acc);
        rel += 128;
    }
    if (rel < tile_k) {
        const int rel_col = rel + lane * 4;
        if (rel_col < tile_k) {
            const int col = k_base + rel_col;
            const uint32_t vw = static_cast<uint32_t>(ldg_weight_u16(w_row + (col >> 1)));
            const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
            acc = fmaf(dot4_e2m1_f4(vw, sh_x[sh_x_f4_index(rel_col)]), sc, acc);
        }
    }
    return acc;
}

// Decode 4 FP4 weights scaled by sc once, then FMA across up to TILE_M tokens (flat dynamic SMEM).
template <int TILE_M>
__device__ __forceinline__ void fma4_e2m1_tile_m(
    uint32_t w_u16,
    float sc,
    const float4* __restrict__ sh_x_flat,
    int f4_off,
    int n_tile,
    float* __restrict__ acc) {
    const float w0 = e2m1_nibble_to_f32(w_u16 & 0xFu) * sc;
    const float w1 = e2m1_nibble_to_f32((w_u16 >> 4) & 0xFu) * sc;
    const float w2 = e2m1_nibble_to_f32((w_u16 >> 8) & 0xFu) * sc;
    const float w3 = e2m1_nibble_to_f32((w_u16 >> 12) & 0xFu) * sc;

    if (n_tile == TILE_M) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float4 xa = sh_x_flat[t * K_TILE_F4_STRIDE + f4_off];
            float a = acc[t];
            a = fmaf(w0, xa.x, a);
            a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a);
            a = fmaf(w3, xa.w, a);
            acc[t] = a;
        }
    } else {
        for (int t = 0; t < n_tile; ++t) {
            const float4 xa = sh_x_flat[t * K_TILE_F4_STRIDE + f4_off];
            float a = acc[t];
            a = fmaf(w0, xa.x, a);
            a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a);
            a = fmaf(w3, xa.w, a);
            acc[t] = a;
        }
    }
}

// Decode 8 FP4 weights scaled by sc once, then FMA across up to TILE_M tokens (flat dynamic SMEM).
template <int TILE_M>
__device__ __forceinline__ void fma8_e2m1_tile_m(
    uint32_t w_u32,
    float sc,
    const float4* __restrict__ sh_x_flat,
    int f4_off,
    int n_tile,
    float* __restrict__ acc) {
    const float w0 = e2m1_nibble_to_f32(w_u32 & 0xFu) * sc;
    const float w1 = e2m1_nibble_to_f32((w_u32 >> 4) & 0xFu) * sc;
    const float w2 = e2m1_nibble_to_f32((w_u32 >> 8) & 0xFu) * sc;
    const float w3 = e2m1_nibble_to_f32((w_u32 >> 12) & 0xFu) * sc;
    const float w4 = e2m1_nibble_to_f32((w_u32 >> 16) & 0xFu) * sc;
    const float w5 = e2m1_nibble_to_f32((w_u32 >> 20) & 0xFu) * sc;
    const float w6 = e2m1_nibble_to_f32((w_u32 >> 24) & 0xFu) * sc;
    const float w7 = e2m1_nibble_to_f32((w_u32 >> 28) & 0xFu) * sc;

    if (n_tile == TILE_M) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const int base = t * K_TILE_F4_STRIDE + f4_off;
            const float4 xa = sh_x_flat[base];
            const float4 xb = sh_x_flat[base + 1];
            float a = acc[t];
            a = fmaf(w0, xa.x, a);
            a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a);
            a = fmaf(w3, xa.w, a);
            a = fmaf(w4, xb.x, a);
            a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a);
            a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    } else {
        for (int t = 0; t < n_tile; ++t) {
            const int base = t * K_TILE_F4_STRIDE + f4_off;
            const float4 xa = sh_x_flat[base];
            const float4 xb = sh_x_flat[base + 1];
            float a = acc[t];
            a = fmaf(w0, xa.x, a);
            a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a);
            a = fmaf(w3, xa.w, a);
            a = fmaf(w4, xb.x, a);
            a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a);
            a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
}

// Zero-idle-lane NVFP4 dual (gate + up) FP32-mid grouped tile dot (2 <= M <= 8 & < sm_80).
template <bool ALIGNED_32>
__device__ __forceinline__ void nvfp4_grouped_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const float4* __restrict__ sh_x_flat,
    int k_base,
    int tile_k,
    int n_tile,
    int lane,
    float* __restrict__ acc_g,
    float* __restrict__ acc_u) {
    if (tile_k == K_TILE) {
        const int col0 = k_base + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int f4_base = lane * K_CHUNK_F4_STRIDE;

        uint4 vg, vu;
        float sg0, sg1, su0, su1;
        if constexpr (ALIGNED_32) {
            vg = ldg_weight_u4(wg_row + byte_off);
            vu = ldg_weight_u4(wu_row + byte_off);
            const uint16_t sgp = ldg_u16(sg_row + sc_off);
            const uint16_t sup = ldg_u16(su_row + sc_off);
            sg0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp & 0xFFu));
            sg1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp >> 8));
            su0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup & 0xFFu));
            su1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup >> 8));
        } else {
            const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
            const uint2 vg_hi = ldg_weight_u2(wg_row + byte_off + 8);
            const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
            const uint2 vu_hi = ldg_weight_u2(wu_row + byte_off + 8);
            vg = make_uint4(vg_lo.x, vg_lo.y, vg_hi.x, vg_hi.y);
            vu = make_uint4(vu_lo.x, vu_lo.y, vu_hi.x, vu_hi.y);
            sg0 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off));
            sg1 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off + 1));
            su0 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off));
            su1 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off + 1));
        }

        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.x, sg0, sh_x_flat, f4_base + 0, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.y, sg0, sh_x_flat, f4_base + 2, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.z, sg1, sh_x_flat, f4_base + 4, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.w, sg1, sh_x_flat, f4_base + 6, n_tile, acc_g);

        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.x, su0, sh_x_flat, f4_base + 0, n_tile, acc_u);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.y, su0, sh_x_flat, f4_base + 2, n_tile, acc_u);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.z, su1, sh_x_flat, f4_base + 4, n_tile, acc_u);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.w, su1, sh_x_flat, f4_base + 6, n_tile, acc_u);
        return;
    }

    int rel = 0;
    if (tile_k - rel >= 512) {
        const int rel_col = rel + lane * 16;
        const int col = k_base + rel_col;
        const uint2 vg = ldg_weight_u2(wg_row + (col >> 1));
        const uint2 vu = ldg_weight_u2(wu_row + (col >> 1));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.x, sg, sh_x_flat, f4_base + 0, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.y, sg, sh_x_flat, f4_base + 2, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.x, su, sh_x_flat, f4_base + 0, n_tile, acc_u);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.y, su, sh_x_flat, f4_base + 2, n_tile, acc_u);
        rel += 512;
    }
    if (tile_k - rel >= 256) {
        const int rel_col = rel + lane * 8;
        const int col = k_base + rel_col;
        const uint32_t vg = ldg_weight_u32(wg_row + (col >> 1));
        const uint32_t vu = ldg_weight_u32(wu_row + (col >> 1));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg, sg, sh_x_flat, f4_base, n_tile, acc_g);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu, su, sh_x_flat, f4_base, n_tile, acc_u);
        rel += 256;
    }
    if (tile_k - rel >= 128) {
        const int rel_col = rel + lane * 4;
        const int col = k_base + rel_col;
        const uint32_t vg = static_cast<uint32_t>(ldg_u16(wg_row + (col >> 1)));
        const uint32_t vu = static_cast<uint32_t>(ldg_u16(wu_row + (col >> 1)));
        const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
        const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma4_e2m1_tile_m<GROUPED_TILE_M>(vg, sg, sh_x_flat, f4_base, n_tile, acc_g);
        fma4_e2m1_tile_m<GROUPED_TILE_M>(vu, su, sh_x_flat, f4_base, n_tile, acc_u);
        rel += 128;
    }
    if (rel < tile_k) {
        const int rel_col = rel + lane * 4;
        if (rel_col < tile_k) {
            const int col = k_base + rel_col;
            const uint32_t vg = static_cast<uint32_t>(ldg_u16(wg_row + (col >> 1)));
            const uint32_t vu = static_cast<uint32_t>(ldg_u16(wu_row + (col >> 1)));
            const float sg = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col >> 4)));
            const float su = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col >> 4)));
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_e2m1_tile_m<GROUPED_TILE_M>(vg, sg, sh_x_flat, f4_base, n_tile, acc_g);
            fma4_e2m1_tile_m<GROUPED_TILE_M>(vu, su, sh_x_flat, f4_base, n_tile, acc_u);
        }
    }
}

// Zero-idle-lane NVFP4 single-row FP32-mid grouped tile dot (2 <= M <= 8 & < sm_80).
template <bool ALIGNED_32>
__device__ __forceinline__ void nvfp4_grouped_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float4* __restrict__ sh_x_flat,
    int k_base,
    int tile_k,
    int n_tile,
    int lane,
    float* __restrict__ acc) {
    if (tile_k == K_TILE) {
        const int col0 = k_base + lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int f4_base = lane * K_CHUNK_F4_STRIDE;

        uint4 vw;
        float s0, s1;
        if constexpr (ALIGNED_32) {
            vw = ldg_weight_u4(w_row + byte_off);
            const uint16_t sp = ldg_u16(s_row + sc_off);
            s0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp & 0xFFu));
            s1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp >> 8));
        } else {
            const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
            const uint2 vw_hi = ldg_weight_u2(w_row + byte_off + 8);
            vw = make_uint4(vw_lo.x, vw_lo.y, vw_hi.x, vw_hi.y);
            s0 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off));
            s1 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off + 1));
        }

        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.x, s0, sh_x_flat, f4_base + 0, n_tile, acc);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.y, s0, sh_x_flat, f4_base + 2, n_tile, acc);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.z, s1, sh_x_flat, f4_base + 4, n_tile, acc);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.w, s1, sh_x_flat, f4_base + 6, n_tile, acc);
        return;
    }

    int rel = 0;
    if (tile_k - rel >= 512) {
        const int rel_col = rel + lane * 16;
        const int col = k_base + rel_col;
        const uint2 vw = ldg_weight_u2(w_row + (col >> 1));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.x, sc, sh_x_flat, f4_base + 0, n_tile, acc);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.y, sc, sh_x_flat, f4_base + 2, n_tile, acc);
        rel += 512;
    }
    if (tile_k - rel >= 256) {
        const int rel_col = rel + lane * 8;
        const int col = k_base + rel_col;
        const uint32_t vw = ldg_weight_u32(w_row + (col >> 1));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw, sc, sh_x_flat, f4_base, n_tile, acc);
        rel += 256;
    }
    if (tile_k - rel >= 128) {
        const int rel_col = rel + lane * 4;
        const int col = k_base + rel_col;
        const uint32_t vw = static_cast<uint32_t>(ldg_u16(w_row + (col >> 1)));
        const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
        const int f4_base = sh_x_f4_index(rel_col);
        fma4_e2m1_tile_m<GROUPED_TILE_M>(vw, sc, sh_x_flat, f4_base, n_tile, acc);
        rel += 128;
    }
    if (rel < tile_k) {
        const int rel_col = rel + lane * 4;
        if (rel_col < tile_k) {
            const int col = k_base + rel_col;
            const uint32_t vw = static_cast<uint32_t>(ldg_u16(w_row + (col >> 1)));
            const float sc = fp8_e4m3fn_to_f32(ldg_u8(s_row + (col >> 4)));
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_e2m1_tile_m<GROUPED_TILE_M>(vw, sc, sh_x_flat, f4_base, n_tile, acc);
        }
    }
}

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

// Compute 16 output rows x (8 or 16) tokens across n_k16 NVFP4 K=16 blocks via m16n8k16 MMA.
// Uses 4-lane warp shuffles directly from prefetched weight registers (zero weight SMEM, zero __syncwarp).
template <bool FULL_K_TILE>
__device__ __forceinline__ void mma_nvfp4_regs_warp(
    uint4 vw0,
    uint4 vw1,
    uint16_t sp0,
    uint16_t sp1,
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_k16,
    bool has_nt1,
    int group_id,
    int tid_in_grp,
    float acc[2][4]) {
    const uint32_t shft = static_cast<uint32_t>(tid_in_grp << 3);
    const uint32_t* __restrict__ x0_row = sh_x[group_id];
    const uint32_t* __restrict__ x1_row = sh_x[8 + group_id];
    const uint32_t sp0_u32 = static_cast<uint32_t>(sp0);
    const uint32_t sp1_u32 = static_cast<uint32_t>(sp1);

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

        {
            const uint32_t w_lo0 = __shfl_sync(0xFFFFFFFFu, vw0.x, c, 4);
            const uint32_t w_lo1 = __shfl_sync(0xFFFFFFFFu, vw0.y, c, 4);
            const uint32_t w_hi0 = __shfl_sync(0xFFFFFFFFu, vw1.x, c, 4);
            const uint32_t w_hi1 = __shfl_sync(0xFFFFFFFFu, vw1.y, c, 4);

            const uint32_t a0_r = e2m1_byte_to_bf16x2((w_lo0 >> shft) & 0xFFu);
            const uint32_t a1_r = e2m1_byte_to_bf16x2((w_hi0 >> shft) & 0xFFu);
            const uint32_t a2_r = e2m1_byte_to_bf16x2((w_lo1 >> shft) & 0xFFu);
            const uint32_t a3_r = e2m1_byte_to_bf16x2((w_hi1 >> shft) & 0xFFu);

            const float s_lo = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sc_lo_pair & 0xFFu));
            const float s_hi = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sc_hi_pair & 0xFFu));

            const int x_off = ks0 * 8 + tid_in_grp;
            {
                const uint32_t b0_r = x0_row[x_off];
                const uint32_t b1_r = x0_row[x_off + 4];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[0][0] = fmaf(t0, s_lo, acc[0][0]);
                acc[0][1] = fmaf(t1, s_lo, acc[0][1]);
                acc[0][2] = fmaf(t2, s_hi, acc[0][2]);
                acc[0][3] = fmaf(t3, s_hi, acc[0][3]);
            }
            if (has_nt1) {
                const uint32_t b0_r1 = x1_row[x_off];
                const uint32_t b1_r1 = x1_row[x_off + 4];
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                mma_m16n8k16_bf16(
                    u0, u1, u2, u3, a0_r, a1_r, a2_r, a3_r, b0_r1, b1_r1,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[1][0] = fmaf(u0, s_lo, acc[1][0]);
                acc[1][1] = fmaf(u1, s_lo, acc[1][1]);
                acc[1][2] = fmaf(u2, s_hi, acc[1][2]);
                acc[1][3] = fmaf(u3, s_hi, acc[1][3]);
            }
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

            const float s_lo = fp8_e4m3fn_to_f32(static_cast<uint8_t>((sc_lo_pair >> 8) & 0xFFu));
            const float s_hi = fp8_e4m3fn_to_f32(static_cast<uint8_t>((sc_hi_pair >> 8) & 0xFFu));

            const int x_off = ks1 * 8 + tid_in_grp;
            {
                const uint32_t b0_r = x0_row[x_off];
                const uint32_t b1_r = x0_row[x_off + 4];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_bf16(
                    t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[0][0] = fmaf(t0, s_lo, acc[0][0]);
                acc[0][1] = fmaf(t1, s_lo, acc[0][1]);
                acc[0][2] = fmaf(t2, s_hi, acc[0][2]);
                acc[0][3] = fmaf(t3, s_hi, acc[0][3]);
            }
            if (has_nt1) {
                const uint32_t b0_r1 = x1_row[x_off];
                const uint32_t b1_r1 = x1_row[x_off + 4];
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                mma_m16n8k16_bf16(
                    u0, u1, u2, u3, a0_r, a1_r, a2_r, a3_r, b0_r1, b1_r1,
                    0.0f, 0.0f, 0.0f, 0.0f);
                acc[1][0] = fmaf(u0, s_lo, acc[1][0]);
                acc[1][1] = fmaf(u1, s_lo, acc[1][1]);
                acc[1][2] = fmaf(u2, s_hi, acc[1][2]);
                acc[1][3] = fmaf(u3, s_hi, acc[1][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 M == 1 kernels: full-x gate_up + 2-row warp-pair down_reduce + PDL
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 6)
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
    extern __shared__ float4 sh_x_dyn[];

    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[k_slot]);
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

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

    if (ALIGNED_32 && hidden_size == 2304) {
        // Inkling H=2304 = 2*1024 + 256: issue chunk 0 HBM loads before SMEM x staging + barrier.
        uint4 vg0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu0 = make_uint4(0u, 0u, 0u, 0u);
        float sg00 = 0.0f, sg01 = 0.0f, su00 = 0.0f, su01 = 0.0f;
        if (row < inter_size) {
            const int col0 = lane * 32;
            vg0 = ldg_weight_u4(wg_row + (col0 >> 1));
            vu0 = ldg_weight_u4(wu_row + (col0 >> 1));
            const uint16_t sgp0 = ldg_u16(sg_row + (col0 >> 4));
            const uint16_t sup0 = ldg_u16(su_row + (col0 >> 4));
            sg00 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp0 & 0xFFu));
            sg01 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp0 >> 8));
            su00 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup0 & 0xFFu));
            su01 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup0 >> 8));
        }

        load_x_row_span_smem(
            x_ptr, 0, 0, 2304, 2304, x_dtype_code, true,
            sh_x_dyn, tid, MOE_THREADS);
        __syncthreads();

        if (row < inter_size) {
            const int col1 = 1024 + lane * 32;
            const uint4 vg1 = ldg_weight_u4(wg_row + (col1 >> 1));
            const uint4 vu1 = ldg_weight_u4(wu_row + (col1 >> 1));
            const uint16_t sgp1 = ldg_u16(sg_row + (col1 >> 4));
            const uint16_t sup1 = ldg_u16(su_row + (col1 >> 4));
            const float sg10 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp1 & 0xFFu));
            const float sg11 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sgp1 >> 8));
            const float su10 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup1 & 0xFFu));
            const float su11 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sup1 >> 8));

            const int f4_0 = lane * K_CHUNK_F4_STRIDE;
            {
                const float4 x0 = sh_x_dyn[f4_0 + 0];
                const float4 x1 = sh_x_dyn[f4_0 + 1];
                const float4 x2 = sh_x_dyn[f4_0 + 2];
                const float4 x3 = sh_x_dyn[f4_0 + 3];
                acc_g = fmaf(dot8_e2m1_f4(vg0.x, x0, x1) + dot8_e2m1_f4(vg0.y, x2, x3), sg00, acc_g);
                acc_u = fmaf(dot8_e2m1_f4(vu0.x, x0, x1) + dot8_e2m1_f4(vu0.y, x2, x3), su00, acc_u);
            }
            {
                const float4 x4 = sh_x_dyn[f4_0 + 4];
                const float4 x5 = sh_x_dyn[f4_0 + 5];
                const float4 x6 = sh_x_dyn[f4_0 + 6];
                const float4 x7 = sh_x_dyn[f4_0 + 7];
                acc_g = fmaf(dot8_e2m1_f4(vg0.z, x4, x5) + dot8_e2m1_f4(vg0.w, x6, x7), sg01, acc_g);
                acc_u = fmaf(dot8_e2m1_f4(vu0.z, x4, x5) + dot8_e2m1_f4(vu0.w, x6, x7), su01, acc_u);
            }

            const int col2 = 2048 + lane * 8;
            const uint32_t vg2 = ldg_weight_u32(wg_row + (col2 >> 1));
            const uint32_t vu2 = ldg_weight_u32(wu_row + (col2 >> 1));
            const float sg2 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + (col2 >> 4)));
            const float su2 = fp8_e4m3fn_to_f32(ldg_u8(su_row + (col2 >> 4)));

            const int f4_1 = K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;
            {
                const float4 x0 = sh_x_dyn[f4_1 + 0];
                const float4 x1 = sh_x_dyn[f4_1 + 1];
                const float4 x2 = sh_x_dyn[f4_1 + 2];
                const float4 x3 = sh_x_dyn[f4_1 + 3];
                acc_g = fmaf(dot8_e2m1_f4(vg1.x, x0, x1) + dot8_e2m1_f4(vg1.y, x2, x3), sg10, acc_g);
                acc_u = fmaf(dot8_e2m1_f4(vu1.x, x0, x1) + dot8_e2m1_f4(vu1.y, x2, x3), su10, acc_u);
            }
            {
                const float4 x4 = sh_x_dyn[f4_1 + 4];
                const float4 x5 = sh_x_dyn[f4_1 + 5];
                const float4 x6 = sh_x_dyn[f4_1 + 6];
                const float4 x7 = sh_x_dyn[f4_1 + 7];
                acc_g = fmaf(dot8_e2m1_f4(vg1.z, x4, x5) + dot8_e2m1_f4(vg1.w, x6, x7), sg11, acc_g);
                acc_u = fmaf(dot8_e2m1_f4(vu1.z, x4, x5) + dot8_e2m1_f4(vu1.w, x6, x7), su11, acc_u);
            }

            const int f4_2 = sh_x_f4_index(col2);
            const float4 xt0 = sh_x_dyn[f4_2 + 0];
            const float4 xt1 = sh_x_dyn[f4_2 + 1];
            acc_g = fmaf(dot8_e2m1_f4(vg2, xt0, xt1), sg2, acc_g);
            acc_u = fmaf(dot8_e2m1_f4(vu2, xt0, xt1), su2, acc_u);
        }
    } else if (hidden_size <= M1_FULL_X_MAX_K) {
        load_x_row_span_smem(
            x_ptr, 0, 0, hidden_size, hidden_size, x_dtype_code, true,
            sh_x_dyn, tid, MOE_THREADS);
        __syncthreads();

        if (row < inter_size) {
            nvfp4_m1_tile_dot_dual<ALIGNED_32>(
                wg_row, wu_row, sg_row, su_row, sh_x_dyn, 0, hidden_size, lane, acc_g, acc_u);
        }
    } else {
        for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
            load_x_row_tile_smem(x_ptr, 0, k_base, hidden_size, x_dtype_code, true, sh_x_dyn, tid);
            __syncthreads();

            if (row < inter_size) {
                int tile_k = hidden_size - k_base;
                if (tile_k > K_TILE) tile_k = K_TILE;
                nvfp4_m1_tile_dot_dual<ALIGNED_32>(
                    wg_row, wu_row, sg_row, su_row, sh_x_dyn, k_base, tile_k, lane, acc_g, acc_u);
            }
            __syncthreads();
        }
    }

    if (row < inter_size) {
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            const float outer_s = w13_outer_scale[eid];
            const float g_val = acc_g * outer_s;
            const float u_val = acc_u * outer_s;
            mid_out[static_cast<int64_t>(k_slot) * inter_size + row] =
                apply_act_mul<ACT_KIND>(g_val, u_val, gate_cap, up_cap);
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// Fused M == 1 down projection + deterministic ascending-expert PSR weighted reduction.
// 2 rows/CTA (1152 CTAs for H=2304, 1 wave @ 7 CTAs/SM) with pair-local bar.sync and
// PDL pre-wait + expert-pipelined w2 prefetch.
template <bool ALIGNED_32, bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(MOE_THREADS, 7)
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
    extern __shared__ float4 sh_x_dyn[];
    __shared__ int32_t sh_eid[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_kslot[M1_FUSED_MAX_TOPK];
    __shared__ float sh_weight[M1_FUSED_MAX_TOPK];
    __shared__ float sh_part[M1_DOWN_ROWS_PER_CTA][M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_n_active;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pair_id = warp_id >> 1;   // 0 or 1 (2 experts processed in parallel per CTA)
    const int sub_warp = warp_id & 1;   // 0 or 1 (output row within CTA)
    const int pair_tid = tid & 63;      // 0..63 cooperative loader within warp-pair
    const int row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + sub_warp;

    // Sort active (eid, k_slot, weight) tuples in SMEM before waiting on gate_up_m1 via PDL.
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

    const int n_active = sh_n_active;
    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const int span_k = (inter_size <= M1_DOWN_FULL_X_MAX_K) ? inter_size : K_TILE;
    const int slot_f4 = ((span_k + 31) >> 5) * K_CHUNK_F4_STRIDE;
    float4* __restrict__ my_sh_x = sh_x_dyn + pair_id * slot_f4;

    if (ALIGNED_32 && inter_size == 1152) {
        // Inkling F=1152 fast path: issue first expert w2 prefetch before PDL wait, then
        // pipeline w2(i_mine + 2) across experts using pair-local bar.sync.
        const int col0 = lane * 32;
        const int byte_off = col0 >> 1;
        const int sc_off = col0 >> 4;
        const int tail_rel = 1024 + lane * 4;
        const int tail_byte_off = tail_rel >> 1;
        const int tail_sc_off = tail_rel >> 4;
        const int f4_base = lane * K_CHUNK_F4_STRIDE;
        const int tail_f4_idx = sh_x_f4_index(tail_rel);

        auto load_exp_w = [&](int idx, uint4& vw, uint32_t& vw_tail,
                              float& s0, float& s1, float& sc_tail) {
            const int eid_l = sh_eid[idx];
            const int64_t w_row_idx = static_cast<int64_t>(eid_l) * hidden_size + row;
            const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
            const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
            vw = ldg_weight_u4(w_row + byte_off);
            const uint16_t sp = ldg_u16(s_row + sc_off);
            s0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp & 0xFFu));
            s1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(sp >> 8));
            vw_tail = static_cast<uint32_t>(ldg_weight_u16(w_row + tail_byte_off));
            sc_tail = fp8_e4m3fn_to_f32(ldg_u8(s_row + tail_sc_off));
        };

        uint4 vw_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t vw_tail_cur = 0u;
        float s0_cur = 0.0f, s1_cur = 0.0f, sc_tail_cur = 0.0f;
        if (pair_id < n_active && row < hidden_size) {
            load_exp_w(pair_id, vw_cur, vw_tail_cur, s0_cur, s1_cur, sc_tail_cur);
        }

        nvfp4_pdl_wait_dependents();

        for (int i_pair = 0; i_pair < n_active; i_pair += 2) {
            const int i_mine = i_pair + pair_id;
            const bool has_mine = (i_mine < n_active);
            const int eid = has_mine ? sh_eid[i_mine] : 0;
            const int k_slot = has_mine ? sh_kslot[i_mine] : 0;
            const float w_route = has_mine ? sh_weight[i_mine] : 0.0f;
            const int64_t mid_row_off = static_cast<int64_t>(k_slot) * 1152;

            if (has_mine) {
                load_x_row_span_smem(
                    mid_in, mid_row_off, 0, 1152, 1152, 0, true,
                    my_sh_x, pair_tid, 64);
            }
            pair_barrier(pair_id);

            uint4 vw_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t vw_tail_nxt = 0u;
            float s0_nxt = 0.0f, s1_nxt = 0.0f, sc_tail_nxt = 0.0f;
            const bool has_next_mine = (i_mine + 2 < n_active);
            if (has_next_mine && row < hidden_size) {
                load_exp_w(i_mine + 2, vw_nxt, vw_tail_nxt, s0_nxt, s1_nxt, sc_tail_nxt);
            }

            if (has_mine && row < hidden_size) {
                float acc = 0.0f;
                const float d0 =
                    dot8_e2m1_f4(vw_cur.x, my_sh_x[f4_base + 0], my_sh_x[f4_base + 1]) +
                    dot8_e2m1_f4(vw_cur.y, my_sh_x[f4_base + 2], my_sh_x[f4_base + 3]);
                acc = fmaf(d0, s0_cur, acc);

                const float d1 =
                    dot8_e2m1_f4(vw_cur.z, my_sh_x[f4_base + 4], my_sh_x[f4_base + 5]) +
                    dot8_e2m1_f4(vw_cur.w, my_sh_x[f4_base + 6], my_sh_x[f4_base + 7]);
                acc = fmaf(d1, s1_cur, acc);

                acc = fmaf(dot4_e2m1_f4(vw_tail_cur, my_sh_x[tail_f4_idx]), sc_tail_cur, acc);
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    sh_part[sub_warp][i_mine] = w_route * (acc * w2_outer_scale[eid]);
                }
            }

            if (has_next_mine) {
                vw_cur = vw_nxt;
                vw_tail_cur = vw_tail_nxt;
                s0_cur = s0_nxt;
                s1_cur = s1_nxt;
                sc_tail_cur = sc_tail_nxt;
            }
            if (i_pair + 2 < n_active) {
                pair_barrier(pair_id);
            }
        }
    } else {
        nvfp4_pdl_wait_dependents();

        for (int i_pair = 0; i_pair < n_active; i_pair += 2) {
            const int i_mine = i_pair + pair_id;
            const bool has_mine = (i_mine < n_active);
            const int eid = has_mine ? sh_eid[i_mine] : 0;
            const int k_slot = has_mine ? sh_kslot[i_mine] : 0;
            const float w_route = has_mine ? sh_weight[i_mine] : 0.0f;

            const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
            const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
            const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
            const int64_t mid_row_off = static_cast<int64_t>(k_slot) * inter_size;

            float acc = 0.0f;
            for (int k_base = 0; k_base < inter_size; k_base += span_k) {
                int tile_k = inter_size - k_base;
                if (tile_k > span_k) tile_k = span_k;
                if (has_mine) {
                    load_x_row_span_smem(
                        mid_in, mid_row_off, k_base, tile_k, inter_size, 0, true,
                        my_sh_x, pair_tid, 64);
                }
                pair_barrier(pair_id);

                if (has_mine && row < hidden_size) {
                    acc += nvfp4_m1_tile_dot_single<ALIGNED_32>(
                        w_row, s_row, my_sh_x, k_base, tile_k, lane);
                }
                if (k_base + span_k < inter_size || i_pair + 2 < n_active) {
                    pair_barrier(pair_id);
                }
            }

            if (has_mine && row < hidden_size) {
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    sh_part[sub_warp][i_mine] = w_route * (acc * w2_outer_scale[eid]);
                }
            }
        }
    }

    __syncthreads();
    if (tid < M1_DOWN_ROWS_PER_CTA) {
        const int out_row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + tid;
        if (out_row < hidden_size) {
            float y_acc = 0.0f;
            for (int i = 0; i < n_active; ++i) {
                y_acc += sh_part[tid][i];
            }
            store_typed_f32(y_out, out_row, y_acc, out_dtype_code);
        }
    }
}

// Unfused M == 1 down projection fallback for top_k > M1_FUSED_MAX_TOPK.
template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 4)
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
    __shared__ float4 sh_x[K_TILE_F4_STRIDE];

    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[k_slot]);
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    nvfp4_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;

    const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
    const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
    const int64_t mid_row_off = static_cast<int64_t>(k_slot) * inter_size;

    float acc = 0.0f;

    for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
        load_x_row_tile_smem(mid_in, mid_row_off, k_base, inter_size, 0, true, sh_x, tid);
        __syncthreads();

        if (row < hidden_size) {
            int tile_k = inter_size - k_base;
            if (tile_k > K_TILE) tile_k = K_TILE;
            acc += nvfp4_m1_tile_dot_single<ALIGNED_32>(
                w_row, s_row, sh_x, k_base, tile_k, lane);
        }
        __syncthreads();
    }

    if (row < hidden_size) {
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            job_out[static_cast<int64_t>(k_slot) * hidden_size + row] = acc * w2_outer_scale[eid];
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
    __shared__ uint32_t sh_x[2][TC_TILE_M][TC_X_STRIDE_U32];
    __shared__ int32_t sh_toks[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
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

    while (true) {
        if (tid == 0) {
            sh_work_idx = atomicAdd(&tile_meta[1], 1);
        }
        __syncthreads();
        const int w = sh_work_idx;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const bool has_nt1 = (n_tile > 8);
        const int rows_to_stage = has_nt1 ? 16 : 8;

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
        const uint8_t* __restrict__ wg_exp = w13_packed + g_exp_row * row_bytes;
        const uint8_t* __restrict__ wu_exp = w13_packed + u_exp_row * row_bytes;
        const uint8_t* __restrict__ sg_exp = w13_scale + g_exp_row * row_scales;
        const uint8_t* __restrict__ su_exp = w13_scale + u_exp_row * row_scales;
        const float outer_s = w13_outer_scale[eid];

        float acc_g[2][4];
        float acc_u[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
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
                            hidden_size, sh_x[next_stage], tid);
                    } else {
                        load_x_tile_bf16_smem(
                            x_ptr, sh_toks, n_tile, rows_to_stage, k_base + TC_K_TILE,
                            hidden_size, x_dtype_code, true, sh_x[next_stage], warp_id, lane);
                    }
                }

                if (warp_row_base < inter_size) {
                    uint4 nxt_w0, nxt_w1;
                    uint16_t nxt_s0, nxt_s1;
                    prefetch_nvfp4_w_tile_regs(
                        wu_exp, su_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, lane, nxt_w0, nxt_w1, nxt_s0, nxt_s1);

                    mma_nvfp4_regs_warp<true>(
                        cur_w0, cur_w1, cur_s0, cur_s1, sh_x[stage], 8, has_nt1,
                        group_id, tid_in_grp, acc_g);

                    if (has_next) {
                        prefetch_nvfp4_w_tile_regs(
                            wg_exp, sg_exp, warp_row_base, inter_size,
                            row_bytes, row_scales, k_base + TC_K_TILE, lane,
                            cur_w0, cur_w1, cur_s0, cur_s1);
                    }

                    mma_nvfp4_regs_warp<true>(
                        nxt_w0, nxt_w1, nxt_s0, nxt_s1, sh_x[stage], 8, has_nt1,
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
                x_dtype_code, true, sh_x[0], warp_id, lane);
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
                        hidden_size, x_dtype_code, true, sh_x[next_stage], warp_id, lane);
                }

                if (warp_row_base < inter_size) {
                    uint4 vw0, vw1;
                    uint16_t sp0, sp1;
                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        wg_exp, sg_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_x[stage], n_k16, has_nt1,
                        group_id, tid_in_grp, acc_g);

                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        wu_exp, su_exp, warp_row_base, inter_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_x[stage], n_k16, has_nt1,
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
            const int n_tiles_used = has_nt1 ? 2 : 1;
            for (int nt = 0; nt < n_tiles_used; ++nt) {
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < inter_size) {
                    if (n0 < n_tile) {
                        const int64_t sj0 = static_cast<int64_t>(j_base + n0);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][0] * outer_s, acc_u[nt][0] * outer_s,
                            gate_cap, up_cap);
                        mid_out_bf16[sj0 * inter_size + r_lo] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const int64_t sj1 = static_cast<int64_t>(j_base + n1);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][1] * outer_s, acc_u[nt][1] * outer_s,
                            gate_cap, up_cap);
                        mid_out_bf16[sj1 * inter_size + r_lo] = f32_to_bf16_bits(v);
                    }
                }
                if (r_hi < inter_size) {
                    if (n0 < n_tile) {
                        const int64_t sj0 = static_cast<int64_t>(j_base + n0);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][2] * outer_s, acc_u[nt][2] * outer_s,
                            gate_cap, up_cap);
                        mid_out_bf16[sj0 * inter_size + r_hi] = f32_to_bf16_bits(v);
                    }
                    if (n1 < n_tile) {
                        const int64_t sj1 = static_cast<int64_t>(j_base + n1);
                        const float v = apply_act_mul<ACT_KIND>(
                            acc_g[nt][3] * outer_s, acc_u[nt][3] * outer_s,
                            gate_cap, up_cap);
                        mid_out_bf16[sj1 * inter_size + r_hi] = f32_to_bf16_bits(v);
                    }
                }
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
    __shared__ uint32_t sh_x[2][TC_TILE_M][TC_X_STRIDE_U32];
    __shared__ int32_t sh_jobs[TC_TILE_M];
    __shared__ int32_t sh_work_idx;

    nvfp4_pdl_wait_dependents();

    const int n_tiles = tile_meta[0];
    const int total_work = n_tiles * grid_n;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const bool use_pipelined = ALIGNED_32 && ((inter_size & (TC_K_TILE - 1)) == 0);

    while (true) {
        if (tid == 0) {
            sh_work_idx = atomicAdd(&tile_meta[2], 1);
        }
        __syncthreads();
        const int w = sh_work_idx;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const bool has_nt1 = (n_tile > 8);
        const int rows_to_stage = has_nt1 ? 16 : 8;

        const int warp_row_base = n_tile_idx * TC_ROWS_PER_CTA + warp_id * TC_ROWS_PER_WARP;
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
        const float outer_s = w2_outer_scale[eid];

        float acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        if (use_pipelined) {
            int stage = 0;
            load_x_seq_tile_bf16_smem_async(
                mid_in_bf16, j_base, n_tile, rows_to_stage, 0, inter_size, sh_x[0], tid);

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
                        inter_size, sh_x[next_stage], tid);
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
                        cur_w0, cur_w1, cur_s0, cur_s1, sh_x[stage], 8, has_nt1,
                        group_id, tid_in_grp, acc);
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
                true, sh_x[0], warp_id, lane);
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
                        inter_size, true, sh_x[next_stage], warp_id, lane);
                }

                if (warp_row_base < hidden_size) {
                    uint4 vw0, vw1;
                    uint16_t sp0, sp1;
                    load_nvfp4_w_tile_regs<ALIGNED_32>(
                        w_exp, s_exp, warp_row_base, hidden_size,
                        row_bytes, row_scales, k_base, tile_k, lane, vw0, vw1, sp0, sp1);
                    mma_nvfp4_regs_warp<false>(
                        vw0, vw1, sp0, sp1, sh_x[stage], n_k16, has_nt1,
                        group_id, tid_in_grp, acc);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        if (warp_row_base < hidden_size) {
            const int n_tiles_used = has_nt1 ? 2 : 1;
            for (int nt = 0; nt < n_tiles_used; ++nt) {
                const int n0 = nt * 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (r_lo < hidden_size) {
                    if (n0 < n_tile) {
                        const int64_t j0 = static_cast<int64_t>(sh_jobs[n0]);
                        job_out[j0 * hidden_size + r_lo] = acc[nt][0] * outer_s;
                    }
                    if (n1 < n_tile) {
                        const int64_t j1 = static_cast<int64_t>(sh_jobs[n1]);
                        job_out[j1 * hidden_size + r_lo] = acc[nt][1] * outer_s;
                    }
                }
                if (r_hi < hidden_size) {
                    if (n0 < n_tile) {
                        const int64_t j0 = static_cast<int64_t>(sh_jobs[n0]);
                        job_out[j0 * hidden_size + r_hi] = acc[nt][2] * outer_s;
                    }
                    if (n1 < n_tile) {
                        const int64_t j1 = static_cast<int64_t>(sh_jobs[n1]);
                        job_out[j1 * hidden_size + r_hi] = acc[nt][3] * outer_s;
                    }
                }
            }
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// NVFP4 2 <= M <= 8 (FP32-mid spec verify) & < sm_80 zero-idle-lane grouped
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 2)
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
    float up_cap) {
    extern __shared__ float4 sh_x_flat[];
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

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
        const float outer_s = w13_outer_scale[eid];

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (tid < GROUPED_TILE_M) {
                const int jj = (tid < n_tile)
                    ? static_cast<int>(sorted_job_ids[j_base + tid])
                    : static_cast<int>(sorted_job_ids[j_base]);
                sh_toks[tid] = jj / top_k;
            }
            __syncthreads();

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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_toks[t]) * hidden_size;
                    load_x_row_span_smem(
                        x_ptr, row_off, k_base, tile_k, hidden_size, x_dtype_code, true,
                        sh_x_flat + t * K_TILE_F4_STRIDE, tid, MOE_THREADS);
                }
                __syncthreads();

                if (row < inter_size) {
                    nvfp4_grouped_tile_dot_dual<ALIGNED_32>(
                        wg_row, wu_row, sg_row, su_row, sh_x_flat,
                        k_base, tile_k, n_tile, lane, acc_g, acc_u);
                }
                __syncthreads();
            }

            if (row < inter_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float g_sum = warp_sum_f32(acc_g[t]);
                    const float u_sum = warp_sum_f32(acc_u[t]);
                    if (lane == 0) {
                        const int64_t sj = static_cast<int64_t>(j_base + t);
                        mid_out[sj * inter_size + row] = apply_act_mul<ACT_KIND>(
                            g_sum * outer_s, u_sum * outer_s, gate_cap, up_cap);
                    }
                }
            }
            __syncthreads();
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 2)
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
    extern __shared__ float4 sh_x_flat[];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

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

        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
        const uint8_t* __restrict__ w_row = w2_packed + w_row_idx * row_bytes;
        const uint8_t* __restrict__ s_row = w2_scale + w_row_idx * row_scales;
        const float outer_s = w2_outer_scale[eid];

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (tid < GROUPED_TILE_M) {
                sh_jobs[tid] = (tid < n_tile)
                    ? static_cast<int>(sorted_job_ids[j_base + tid])
                    : static_cast<int>(sorted_job_ids[j_base]);
            }
            __syncthreads();

            float acc[GROUPED_TILE_M];
            #pragma unroll
            for (int t = 0; t < GROUPED_TILE_M; ++t) {
                acc[t] = 0.0f;
            }

            for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
                int tile_k = inter_size - k_base;
                if (tile_k > K_TILE) tile_k = K_TILE;
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(j_base + t) * inter_size;
                    load_x_row_span_smem(
                        mid_in, row_off, k_base, tile_k, inter_size, 0, true,
                        sh_x_flat + t * K_TILE_F4_STRIDE, tid, MOE_THREADS);
                }
                __syncthreads();

                if (row < hidden_size) {
                    nvfp4_grouped_tile_dot_single<ALIGNED_32>(
                        w_row, s_row, sh_x_flat, k_base, tile_k, n_tile, lane, acc);
                }
                __syncthreads();
            }

            if (row < hidden_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float s = warp_sum_f32(acc[t]);
                    if (lane == 0) {
                        const int64_t job_idx = static_cast<int64_t>(sh_jobs[t]);
                        job_out[job_idx * hidden_size + row] = s * outer_s;
                    }
                }
            }
            __syncthreads();
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// MXFP8 inner dot-product primitives and zero-idle-lane M == 1 tile helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot4_fp8_f4(uint32_t w_u32, float4 xv) {
    float acc = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w_u32 & 0xFFu)) * xv.x;
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 8) & 0xFFu)), xv.y, acc);
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 16) & 0xFFu)), xv.z, acc);
    acc = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 24) & 0xFFu)), xv.w, acc);
    return acc;
}

template <int TILE_M>
__device__ __forceinline__ void fma4_fp8_tile_m(
    uint32_t w_u32,
    float sc,
    const float4* __restrict__ sh_x_flat,
    int f4_off,
    int n_tile,
    float* __restrict__ acc) {
    const float w0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w_u32 & 0xFFu)) * sc;
    const float w1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 8) & 0xFFu)) * sc;
    const float w2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 16) & 0xFFu)) * sc;
    const float w3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w_u32 >> 24) & 0xFFu)) * sc;

    if (n_tile == TILE_M) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float4 xv = sh_x_flat[t * K_TILE_F4_STRIDE + f4_off];
            float a = acc[t];
            a = fmaf(w0, xv.x, a);
            a = fmaf(w1, xv.y, a);
            a = fmaf(w2, xv.z, a);
            a = fmaf(w3, xv.w, a);
            acc[t] = a;
        }
    } else {
        for (int t = 0; t < n_tile; ++t) {
            const float4 xv = sh_x_flat[t * K_TILE_F4_STRIDE + f4_off];
            float a = acc[t];
            a = fmaf(w0, xv.x, a);
            a = fmaf(w1, xv.y, a);
            a = fmaf(w2, xv.z, a);
            a = fmaf(w3, xv.w, a);
            acc[t] = a;
        }
    }
}

__device__ __forceinline__ float dot_tail_fp8_m1(
    const uint8_t* __restrict__ w_ptr,
    const float4* __restrict__ sh_x_chunk,
    int rem) {
    float d = 0.0f;
    for (int i = 0; i < rem; ++i) {
        const float4 xv = sh_x_chunk[i >> 2];
        const int lane4 = i & 3;
        const float x_elem =
            (lane4 == 0) ? xv.x : ((lane4 == 1) ? xv.y : ((lane4 == 2) ? xv.z : xv.w));
        d = fmaf(fp8_e4m3fn_to_f32(ldg_u8(w_ptr + i)), x_elem, d);
    }
    return d;
}

template <int TILE_M>
__device__ __forceinline__ void fma_tail_fp8_tile_m(
    const uint8_t* __restrict__ w_ptr,
    float sc,
    const float4* __restrict__ sh_x_flat,
    int f4_base,
    int rem,
    int n_tile,
    float* __restrict__ acc) {
    for (int i = 0; i < rem; ++i) {
        const float wv = fp8_e4m3fn_to_f32(ldg_u8(w_ptr + i)) * sc;
        const int f4_idx = f4_base + (i >> 2);
        const int lane4 = i & 3;
        for (int t = 0; t < n_tile; ++t) {
            const float4 xv = sh_x_flat[t * K_TILE_F4_STRIDE + f4_idx];
            const float x_elem =
                (lane4 == 0) ? xv.x : ((lane4 == 1) ? xv.y : ((lane4 == 2) ? xv.z : xv.w));
            acc[t] = fmaf(wv, x_elem, acc[t]);
        }
    }
}

// Multi-chunk pipelined zero-idle-lane MXFP8 dual (gate + up) M == 1 dot product.
template <bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_m1_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const float4* __restrict__ sh_x,
    int k_base,
    int tile_k,
    int lane,
    float& acc_g,
    float& acc_u) {
    if constexpr (ALIGNED_16) {
        const int n_full = tile_k >> 10;
        int rel = n_full << 10;
        if (n_full > 0) {
            const bool has_tail256 = ((tile_k - rel) == 256);
            uint2 vg_tail = make_uint2(0u, 0u);
            uint2 vu_tail = make_uint2(0u, 0u);
            float sg_tail = 0.0f;
            float su_tail = 0.0f;

            int col0 = k_base + lane * 32;
            uint4 vg0 = ldg_weight_u4(wg_row + col0);
            uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
            uint4 vu0 = ldg_weight_u4(wu_row + col0);
            uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);
            float sg = ue8m0_to_f32(ldg_u8(sg_row + (col0 >> 5)));
            float su = ue8m0_to_f32(ldg_u8(su_row + (col0 >> 5)));

            for (int c = 0; c < n_full; ++c) {
                const int f4_base = c * K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;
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
                    const int tcol = k_base + rel + lane * 8;
                    vg_tail = ldg_weight_u2(wg_row + tcol);
                    vu_tail = ldg_weight_u2(wu_row + tcol);
                    sg_tail = ue8m0_to_f32(ldg_u8(sg_row + (tcol >> 5)));
                    su_tail = ue8m0_to_f32(ldg_u8(su_row + (tcol >> 5)));
                }

                float dg = 0.0f;
                float du = 0.0f;
                {
                    const float4 x0 = sh_x[f4_base + 0];
                    const float4 x1 = sh_x[f4_base + 1];
                    const float4 x2 = sh_x[f4_base + 2];
                    const float4 x3 = sh_x[f4_base + 3];
                    dg += dot4_fp8_f4(vg0.x, x0) + dot4_fp8_f4(vg0.y, x1) +
                          dot4_fp8_f4(vg0.z, x2) + dot4_fp8_f4(vg0.w, x3);
                    du += dot4_fp8_f4(vu0.x, x0) + dot4_fp8_f4(vu0.y, x1) +
                          dot4_fp8_f4(vu0.z, x2) + dot4_fp8_f4(vu0.w, x3);
                }
                {
                    const float4 x4 = sh_x[f4_base + 4];
                    const float4 x5 = sh_x[f4_base + 5];
                    const float4 x6 = sh_x[f4_base + 6];
                    const float4 x7 = sh_x[f4_base + 7];
                    dg += dot4_fp8_f4(vg1.x, x4) + dot4_fp8_f4(vg1.y, x5) +
                          dot4_fp8_f4(vg1.z, x6) + dot4_fp8_f4(vg1.w, x7);
                    du += dot4_fp8_f4(vu1.x, x4) + dot4_fp8_f4(vu1.y, x5) +
                          dot4_fp8_f4(vu1.z, x6) + dot4_fp8_f4(vu1.w, x7);
                }
                acc_g = fmaf(dg, sg, acc_g);
                acc_u = fmaf(du, su, acc_u);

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
                const int f4_base = sh_x_f4_index(rel + lane * 8);
                const float4 x0 = sh_x[f4_base + 0];
                const float4 x1 = sh_x[f4_base + 1];
                acc_g = fmaf(dot4_fp8_f4(vg_tail.x, x0) + dot4_fp8_f4(vg_tail.y, x1), sg_tail, acc_g);
                acc_u = fmaf(dot4_fp8_f4(vu_tail.x, x0) + dot4_fp8_f4(vu_tail.y, x1), su_tail, acc_u);
                return;
            }
            if (rel == tile_k) {
                return;
            }
        }

        if (tile_k - rel >= 512) {
            const int rel_col = rel + lane * 16;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint4 vg = ldg_weight_u4(wg_row + col);
            const uint4 vu = ldg_weight_u4(wu_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            const float4 x0 = sh_x[f4_base + 0];
            const float4 x1 = sh_x[f4_base + 1];
            const float4 x2 = sh_x[f4_base + 2];
            const float4 x3 = sh_x[f4_base + 3];
            const float dg = dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1) +
                             dot4_fp8_f4(vg.z, x2) + dot4_fp8_f4(vg.w, x3);
            const float du = dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1) +
                             dot4_fp8_f4(vu.z, x2) + dot4_fp8_f4(vu.w, x3);
            acc_g = fmaf(dg, sg, acc_g);
            acc_u = fmaf(du, su, acc_u);
            rel += 512;
        }
        if (tile_k - rel >= 256) {
            const int rel_col = rel + lane * 8;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint2 vg = ldg_weight_u2(wg_row + col);
            const uint2 vu = ldg_weight_u2(wu_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            const float4 x0 = sh_x[f4_base + 0];
            const float4 x1 = sh_x[f4_base + 1];
            acc_g = fmaf(dot4_fp8_f4(vg.x, x0) + dot4_fp8_f4(vg.y, x1), sg, acc_g);
            acc_u = fmaf(dot4_fp8_f4(vu.x, x0) + dot4_fp8_f4(vu.y, x1), su, acc_u);
            rel += 256;
        }
        if (tile_k - rel >= 128) {
            const int rel_col = rel + lane * 4;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint32_t vg = ldg_weight_u32(wg_row + col);
            const uint32_t vu = ldg_weight_u32(wu_row + col);
            const float4 x0 = sh_x[sh_x_f4_index(rel_col)];
            acc_g = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g);
            acc_u = fmaf(dot4_fp8_f4(vu, x0), su, acc_u);
            rel += 128;
        }
        if (rel < tile_k) {
            const int rel_col = rel + lane * 4;
            if (rel_col < tile_k) {
                const int col = k_base + rel_col;
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
                const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
                const uint32_t vg = ldg_weight_u32(wg_row + col);
                const uint32_t vu = ldg_weight_u32(wu_row + col);
                const float4 x0 = sh_x[sh_x_f4_index(rel_col)];
                acc_g = fmaf(dot4_fp8_f4(vg, x0), sg, acc_g);
                acc_u = fmaf(dot4_fp8_f4(vu, x0), su, acc_u);
            }
        }
        return;
    }

    for (int rel = 0; rel < tile_k; rel += K_TILE) {
        const int rel_col = rel + lane * 32;
        if (rel_col < tile_k) {
            const int col0 = k_base + rel_col;
            const int sc_col = col0 >> 5;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
            const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
            int rem = tile_k - rel_col;
            if (rem > 32) rem = 32;
            const int f4_base = sh_x_f4_index(rel_col);
            acc_g = fmaf(dot_tail_fp8_m1(wg_row + col0, sh_x + f4_base, rem), sg, acc_g);
            acc_u = fmaf(dot_tail_fp8_m1(wu_row + col0, sh_x + f4_base, rem), su, acc_u);
        }
    }
}

// Multi-chunk zero-idle-lane MXFP8 single-row M == 1 dot product (for down projection).
template <bool ALIGNED_16>
__device__ __forceinline__ float mxfp8_m1_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float4* __restrict__ sh_x,
    int k_base,
    int tile_k,
    int lane) {
    float acc = 0.0f;
    if constexpr (ALIGNED_16) {
        if (tile_k == 1152) {
            // Fast overlapped path for Inkling F=1152 = 1024 + 128.
            const int col0 = k_base + lane * 32;
            const int col_r = k_base + 1024 + lane * 4;
            const uint4 vw0 = ldg_weight_u4(w_row + col0);
            const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
            const uint32_t vw_r = ldg_weight_u32(w_row + col_r);
            const float sc0 = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
            const float sc_r = ue8m0_to_f32(ldg_u8(s_row + (col_r >> 5)));
            const int f4_base = lane * K_CHUNK_F4_STRIDE;
            const float d0 =
                dot4_fp8_f4(vw0.x, sh_x[f4_base + 0]) +
                dot4_fp8_f4(vw0.y, sh_x[f4_base + 1]) +
                dot4_fp8_f4(vw0.z, sh_x[f4_base + 2]) +
                dot4_fp8_f4(vw0.w, sh_x[f4_base + 3]) +
                dot4_fp8_f4(vw1.x, sh_x[f4_base + 4]) +
                dot4_fp8_f4(vw1.y, sh_x[f4_base + 5]) +
                dot4_fp8_f4(vw1.z, sh_x[f4_base + 6]) +
                dot4_fp8_f4(vw1.w, sh_x[f4_base + 7]);
            acc = fmaf(d0, sc0, acc);
            const float dr = dot4_fp8_f4(vw_r, sh_x[sh_x_f4_index(1024 + lane * 4)]);
            return fmaf(dr, sc_r, acc);
        }

        int rel = 0;
        const int n_full = tile_k >> 10;
        if (n_full > 0) {
            int col0 = k_base + lane * 32;
            uint4 vw0 = ldg_weight_u4(w_row + col0);
            uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
            float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));

            for (int c = 0; c < n_full; ++c) {
                const int f4_base = c * K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;
                uint4 n_vw0, n_vw1;
                float n_sc = 0.0f;
                if (c + 1 < n_full) {
                    const int ncol = col0 + K_TILE;
                    n_vw0 = ldg_weight_u4(w_row + ncol);
                    n_vw1 = ldg_weight_u4(w_row + ncol + 16);
                    n_sc = ue8m0_to_f32(ldg_u8(s_row + (ncol >> 5)));
                }
                const float d =
                    dot4_fp8_f4(vw0.x, sh_x[f4_base + 0]) +
                    dot4_fp8_f4(vw0.y, sh_x[f4_base + 1]) +
                    dot4_fp8_f4(vw0.z, sh_x[f4_base + 2]) +
                    dot4_fp8_f4(vw0.w, sh_x[f4_base + 3]) +
                    dot4_fp8_f4(vw1.x, sh_x[f4_base + 4]) +
                    dot4_fp8_f4(vw1.y, sh_x[f4_base + 5]) +
                    dot4_fp8_f4(vw1.z, sh_x[f4_base + 6]) +
                    dot4_fp8_f4(vw1.w, sh_x[f4_base + 7]);
                acc = fmaf(d, sc, acc);
                if (c + 1 < n_full) {
                    col0 += K_TILE;
                    vw0 = n_vw0;
                    vw1 = n_vw1;
                    sc = n_sc;
                }
            }
            rel = n_full << 10;
            if (rel == tile_k) {
                return acc;
            }
        }

        if (tile_k - rel >= 512) {
            const int rel_col = rel + lane * 16;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint4 vw = ldg_weight_u4(w_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            const float d =
                dot4_fp8_f4(vw.x, sh_x[f4_base + 0]) +
                dot4_fp8_f4(vw.y, sh_x[f4_base + 1]) +
                dot4_fp8_f4(vw.z, sh_x[f4_base + 2]) +
                dot4_fp8_f4(vw.w, sh_x[f4_base + 3]);
            acc = fmaf(d, sc, acc);
            rel += 512;
        }
        if (tile_k - rel >= 256) {
            const int rel_col = rel + lane * 8;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint2 vw = ldg_weight_u2(w_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            acc = fmaf(
                dot4_fp8_f4(vw.x, sh_x[f4_base + 0]) +
                dot4_fp8_f4(vw.y, sh_x[f4_base + 1]),
                sc, acc);
            rel += 256;
        }
        if (tile_k - rel >= 128) {
            const int rel_col = rel + lane * 4;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint32_t vw = ldg_weight_u32(w_row + col);
            acc = fmaf(dot4_fp8_f4(vw, sh_x[sh_x_f4_index(rel_col)]), sc, acc);
            rel += 128;
        }
        if (rel < tile_k) {
            const int rel_col = rel + lane * 4;
            if (rel_col < tile_k) {
                const int col = k_base + rel_col;
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
                const uint32_t vw = ldg_weight_u32(w_row + col);
                acc = fmaf(dot4_fp8_f4(vw, sh_x[sh_x_f4_index(rel_col)]), sc, acc);
            }
        }
        return acc;
    }

    for (int rel = 0; rel < tile_k; rel += K_TILE) {
        const int rel_col = rel + lane * 32;
        if (rel_col < tile_k) {
            const int col0 = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
            int rem = tile_k - rel_col;
            if (rem > 32) rem = 32;
            acc = fmaf(dot_tail_fp8_m1(w_row + col0, sh_x + sh_x_f4_index(rel_col), rem), sc, acc);
        }
    }
    return acc;
}

// Zero-idle-lane MXFP8 dual (gate + up) small-M FP32-mid grouped tile dot product.
template <bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_grouped_tile_dot_dual(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const float4* __restrict__ sh_x_flat,
    int k_base,
    int tile_k,
    int n_tile,
    int lane,
    float* __restrict__ acc_g,
    float* __restrict__ acc_u) {
    if constexpr (ALIGNED_16) {
        if (tile_k == K_TILE) {
            const int col0 = k_base + lane * 32;
            const int sc_col = col0 >> 5;
            const int f4_base = lane * K_CHUNK_F4_STRIDE;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
            const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
            const uint4 vg0 = ldg_weight_u4(wg_row + col0);
            const uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
            const uint4 vu0 = ldg_weight_u4(wu_row + col0);
            const uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.x, sg, sh_x_flat, f4_base + 0, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.y, sg, sh_x_flat, f4_base + 1, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.z, sg, sh_x_flat, f4_base + 2, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.w, sg, sh_x_flat, f4_base + 3, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.x, sg, sh_x_flat, f4_base + 4, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.y, sg, sh_x_flat, f4_base + 5, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.z, sg, sh_x_flat, f4_base + 6, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.w, sg, sh_x_flat, f4_base + 7, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.x, su, sh_x_flat, f4_base + 0, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.y, su, sh_x_flat, f4_base + 1, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.z, su, sh_x_flat, f4_base + 2, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.w, su, sh_x_flat, f4_base + 3, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.x, su, sh_x_flat, f4_base + 4, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.y, su, sh_x_flat, f4_base + 5, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.z, su, sh_x_flat, f4_base + 6, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.w, su, sh_x_flat, f4_base + 7, n_tile, acc_u);
            return;
        }

        int rel = 0;
        if (tile_k - rel >= 512) {
            const int rel_col = rel + lane * 16;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint4 vg = ldg_weight_u4(wg_row + col);
            const uint4 vu = ldg_weight_u4(wu_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.x, sg, sh_x_flat, f4_base + 0, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.y, sg, sh_x_flat, f4_base + 1, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.z, sg, sh_x_flat, f4_base + 2, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.w, sg, sh_x_flat, f4_base + 3, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.x, su, sh_x_flat, f4_base + 0, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.y, su, sh_x_flat, f4_base + 1, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.z, su, sh_x_flat, f4_base + 2, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.w, su, sh_x_flat, f4_base + 3, n_tile, acc_u);
            rel += 512;
        }
        if (tile_k - rel >= 256) {
            const int rel_col = rel + lane * 8;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint2 vg = ldg_weight_u2(wg_row + col);
            const uint2 vu = ldg_weight_u2(wu_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.x, sg, sh_x_flat, f4_base + 0, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg.y, sg, sh_x_flat, f4_base + 1, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.x, su, sh_x_flat, f4_base + 0, n_tile, acc_u);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu.y, su, sh_x_flat, f4_base + 1, n_tile, acc_u);
            rel += 256;
        }
        if (tile_k - rel >= 128) {
            const int rel_col = rel + lane * 4;
            const int col = k_base + rel_col;
            const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
            const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
            const uint32_t vg = ldg_weight_u32(wg_row + col);
            const uint32_t vu = ldg_weight_u32(wu_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vg, sg, sh_x_flat, f4_base, n_tile, acc_g);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vu, su, sh_x_flat, f4_base, n_tile, acc_u);
            rel += 128;
        }
        if (rel < tile_k) {
            const int rel_col = rel + lane * 4;
            if (rel_col < tile_k) {
                const int col = k_base + rel_col;
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + (col >> 5)));
                const float su = ue8m0_to_f32(ldg_u8(su_row + (col >> 5)));
                const uint32_t vg = ldg_weight_u32(wg_row + col);
                const uint32_t vu = ldg_weight_u32(wu_row + col);
                const int f4_base = sh_x_f4_index(rel_col);
                fma4_fp8_tile_m<GROUPED_TILE_M>(vg, sg, sh_x_flat, f4_base, n_tile, acc_g);
                fma4_fp8_tile_m<GROUPED_TILE_M>(vu, su, sh_x_flat, f4_base, n_tile, acc_u);
            }
        }
        return;
    }

    const int rel_col = lane * 32;
    if (rel_col < tile_k) {
        const int col0 = k_base + rel_col;
        const int sc_col = col0 >> 5;
        const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
        const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));
        int rem = tile_k - rel_col;
        if (rem > 32) rem = 32;
        const int f4_base = lane * K_CHUNK_F4_STRIDE;
        fma_tail_fp8_tile_m<GROUPED_TILE_M>(wg_row + col0, sg, sh_x_flat, f4_base, rem, n_tile, acc_g);
        fma_tail_fp8_tile_m<GROUPED_TILE_M>(wu_row + col0, su, sh_x_flat, f4_base, rem, n_tile, acc_u);
    }
}

// Zero-idle-lane MXFP8 single-row small-M FP32-mid grouped tile dot product (down projection).
template <bool ALIGNED_16>
__device__ __forceinline__ void mxfp8_grouped_tile_dot_single(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float4* __restrict__ sh_x_flat,
    int k_base,
    int tile_k,
    int n_tile,
    int lane,
    float* __restrict__ acc) {
    if constexpr (ALIGNED_16) {
        if (tile_k == K_TILE) {
            const int col0 = k_base + lane * 32;
            const int f4_base = lane * K_CHUNK_F4_STRIDE;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
            const uint4 vw0 = ldg_weight_u4(w_row + col0);
            const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.x, sc, sh_x_flat, f4_base + 0, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.y, sc, sh_x_flat, f4_base + 1, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.z, sc, sh_x_flat, f4_base + 2, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.w, sc, sh_x_flat, f4_base + 3, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.x, sc, sh_x_flat, f4_base + 4, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.y, sc, sh_x_flat, f4_base + 5, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.z, sc, sh_x_flat, f4_base + 6, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.w, sc, sh_x_flat, f4_base + 7, n_tile, acc);
            return;
        }

        int rel = 0;
        if (tile_k - rel >= 512) {
            const int rel_col = rel + lane * 16;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint4 vw = ldg_weight_u4(w_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.x, sc, sh_x_flat, f4_base + 0, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.y, sc, sh_x_flat, f4_base + 1, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.z, sc, sh_x_flat, f4_base + 2, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.w, sc, sh_x_flat, f4_base + 3, n_tile, acc);
            rel += 512;
        }
        if (tile_k - rel >= 256) {
            const int rel_col = rel + lane * 8;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint2 vw = ldg_weight_u2(w_row + col);
            const int f4_base = sh_x_f4_index(rel_col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.x, sc, sh_x_flat, f4_base + 0, n_tile, acc);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw.y, sc, sh_x_flat, f4_base + 1, n_tile, acc);
            rel += 256;
        }
        if (tile_k - rel >= 128) {
            const int rel_col = rel + lane * 4;
            const int col = k_base + rel_col;
            const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
            const uint32_t vw = ldg_weight_u32(w_row + col);
            fma4_fp8_tile_m<GROUPED_TILE_M>(vw, sc, sh_x_flat, sh_x_f4_index(rel_col), n_tile, acc);
            rel += 128;
        }
        if (rel < tile_k) {
            const int rel_col = rel + lane * 4;
            if (rel_col < tile_k) {
                const int col = k_base + rel_col;
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col >> 5)));
                const uint32_t vw = ldg_weight_u32(w_row + col);
                fma4_fp8_tile_m<GROUPED_TILE_M>(vw, sc, sh_x_flat, sh_x_f4_index(rel_col), n_tile, acc);
            }
        }
        return;
    }

    const int rel_col = lane * 32;
    if (rel_col < tile_k) {
        const int col0 = k_base + rel_col;
        const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
        int rem = tile_k - rel_col;
        if (rem > 32) rem = 32;
        fma_tail_fp8_tile_m<GROUPED_TILE_M>(
            w_row + col0, sc, sh_x_flat, lane * K_CHUNK_F4_STRIDE, rem, n_tile, acc);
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

// Compute 16 output rows x (8 or 16) tokens across n_k32 MXFP8 K=32 blocks via m16n8k16 MMA.
__device__ __forceinline__ void mma_mxfp8_tile_warp(
    const uint32_t (* __restrict__ sh_w_warp)[TC_W8_STRIDE_U32],
    const uint8_t (* __restrict__ sh_s_warp)[4],
    const uint32_t (* __restrict__ sh_x)[TC_X_STRIDE_U32],
    int n_k32,
    bool has_nt1,
    int group_id,
    int tid_in_grp,
    float acc[2][4]) {
    const int word_sub = tid_in_grp >> 1;
    const uint32_t pair_shift = static_cast<uint32_t>((tid_in_grp & 1) << 4);
    const uint32_t* __restrict__ w_lo_row = sh_w_warp[group_id];
    const uint32_t* __restrict__ w_hi_row = sh_w_warp[group_id + 8];
    const uint8_t* __restrict__ s_lo_row = sh_s_warp[group_id];
    const uint8_t* __restrict__ s_hi_row = sh_s_warp[group_id + 8];
    const uint32_t* __restrict__ x0_row = sh_x[group_id];
    const uint32_t* __restrict__ x1_row = sh_x[8 + group_id];

    for (int kb32 = 0; kb32 < n_k32; ++kb32) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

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
            const uint32_t b0_r = x0_row[x_off];
            const uint32_t b1_r = x0_row[x_off + 4];
            mma_m16n8k16_bf16(
                t0, t1, t2, t3, a0_r, a1_r, a2_r, a3_r, b0_r, b1_r, t0, t1, t2, t3);

            if (has_nt1) {
                const uint32_t b0_r1 = x1_row[x_off];
                const uint32_t b1_r1 = x1_row[x_off + 4];
                mma_m16n8k16_bf16(
                    u0, u1, u2, u3, a0_r, a1_r, a2_r, a3_r, b0_r1, b1_r1, u0, u1, u2, u3);
            }
        }

        const float s_lo = ue8m0_to_f32(s_lo_row[kb32]);
        const float s_hi = ue8m0_to_f32(s_hi_row[kb32]);

        acc[0][0] = fmaf(t0, s_lo, acc[0][0]);
        acc[0][1] = fmaf(t1, s_lo, acc[0][1]);
        acc[0][2] = fmaf(t2, s_hi, acc[0][2]);
        acc[0][3] = fmaf(t3, s_hi, acc[0][3]);

        if (has_nt1) {
            acc[1][0] = fmaf(u0, s_lo, acc[1][0]);
            acc[1][1] = fmaf(u1, s_lo, acc[1][1]);
            acc[1][2] = fmaf(u2, s_hi, acc[1][2]);
            acc[1][3] = fmaf(u3, s_hi, acc[1][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// MXFP8 M == 1 kernels: full-x gate_up + 2-row warp-pair down_reduce + PDL
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 6)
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
    extern __shared__ float4 sh_x_dyn[];

    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[k_slot]);
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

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

    const bool k_aligned4 = ((hidden_size & 3) == 0);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (ALIGNED_16 && hidden_size == 2304) {
        // Inkling H=2304 = 2*1024 + 256: issue chunk 0 HBM loads before SMEM x staging + barrier.
        uint4 vg00 = make_uint4(0u, 0u, 0u, 0u), vg01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu00 = make_uint4(0u, 0u, 0u, 0u), vu01 = make_uint4(0u, 0u, 0u, 0u);
        float sg0 = 0.0f, su0 = 0.0f;
        if (row < inter_size) {
            const int col0 = lane * 32;
            vg00 = ldg_weight_u4(wg_row + col0);
            vg01 = ldg_weight_u4(wg_row + col0 + 16);
            vu00 = ldg_weight_u4(wu_row + col0);
            vu01 = ldg_weight_u4(wu_row + col0 + 16);
            sg0 = ue8m0_to_f32(ldg_u8(sg_row + (col0 >> 5)));
            su0 = ue8m0_to_f32(ldg_u8(su_row + (col0 >> 5)));
        }

        load_x_row_span_smem(
            x_ptr, 0, 0, 2304, 2304, x_dtype_code, true,
            sh_x_dyn, tid, MOE_THREADS);
        __syncthreads();

        if (row < inter_size) {
            const int col1 = 1024 + lane * 32;
            const uint4 vg10 = ldg_weight_u4(wg_row + col1);
            const uint4 vg11 = ldg_weight_u4(wg_row + col1 + 16);
            const uint4 vu10 = ldg_weight_u4(wu_row + col1);
            const uint4 vu11 = ldg_weight_u4(wu_row + col1 + 16);
            const float sg1 = ue8m0_to_f32(ldg_u8(sg_row + (col1 >> 5)));
            const float su1 = ue8m0_to_f32(ldg_u8(su_row + (col1 >> 5)));

            {
                const int f4_0 = lane * K_CHUNK_F4_STRIDE;
                float dg = 0.0f;
                float du = 0.0f;
                {
                    const float4 x0 = sh_x_dyn[f4_0 + 0];
                    const float4 x1 = sh_x_dyn[f4_0 + 1];
                    const float4 x2 = sh_x_dyn[f4_0 + 2];
                    const float4 x3 = sh_x_dyn[f4_0 + 3];
                    dg += dot4_fp8_f4(vg00.x, x0) + dot4_fp8_f4(vg00.y, x1) +
                          dot4_fp8_f4(vg00.z, x2) + dot4_fp8_f4(vg00.w, x3);
                    du += dot4_fp8_f4(vu00.x, x0) + dot4_fp8_f4(vu00.y, x1) +
                          dot4_fp8_f4(vu00.z, x2) + dot4_fp8_f4(vu00.w, x3);
                }
                {
                    const float4 x4 = sh_x_dyn[f4_0 + 4];
                    const float4 x5 = sh_x_dyn[f4_0 + 5];
                    const float4 x6 = sh_x_dyn[f4_0 + 6];
                    const float4 x7 = sh_x_dyn[f4_0 + 7];
                    dg += dot4_fp8_f4(vg01.x, x4) + dot4_fp8_f4(vg01.y, x5) +
                          dot4_fp8_f4(vg01.z, x6) + dot4_fp8_f4(vg01.w, x7);
                    du += dot4_fp8_f4(vu01.x, x4) + dot4_fp8_f4(vu01.y, x5) +
                          dot4_fp8_f4(vu01.z, x6) + dot4_fp8_f4(vu01.w, x7);
                }
                acc_g = fmaf(dg, sg0, acc_g);
                acc_u = fmaf(du, su0, acc_u);
            }

            const int col2 = 2048 + lane * 8;
            const uint2 vg2 = ldg_weight_u2(wg_row + col2);
            const uint2 vu2 = ldg_weight_u2(wu_row + col2);
            const float sg2 = ue8m0_to_f32(ldg_u8(sg_row + (col2 >> 5)));
            const float su2 = ue8m0_to_f32(ldg_u8(su_row + (col2 >> 5)));

            {
                const int f4_1 = K_TILE_F4_STRIDE + lane * K_CHUNK_F4_STRIDE;
                float dg = 0.0f;
                float du = 0.0f;
                {
                    const float4 x0 = sh_x_dyn[f4_1 + 0];
                    const float4 x1 = sh_x_dyn[f4_1 + 1];
                    const float4 x2 = sh_x_dyn[f4_1 + 2];
                    const float4 x3 = sh_x_dyn[f4_1 + 3];
                    dg += dot4_fp8_f4(vg10.x, x0) + dot4_fp8_f4(vg10.y, x1) +
                          dot4_fp8_f4(vg10.z, x2) + dot4_fp8_f4(vg10.w, x3);
                    du += dot4_fp8_f4(vu10.x, x0) + dot4_fp8_f4(vu10.y, x1) +
                          dot4_fp8_f4(vu10.z, x2) + dot4_fp8_f4(vu10.w, x3);
                }
                {
                    const float4 x4 = sh_x_dyn[f4_1 + 4];
                    const float4 x5 = sh_x_dyn[f4_1 + 5];
                    const float4 x6 = sh_x_dyn[f4_1 + 6];
                    const float4 x7 = sh_x_dyn[f4_1 + 7];
                    dg += dot4_fp8_f4(vg11.x, x4) + dot4_fp8_f4(vg11.y, x5) +
                          dot4_fp8_f4(vg11.z, x6) + dot4_fp8_f4(vg11.w, x7);
                    du += dot4_fp8_f4(vu11.x, x4) + dot4_fp8_f4(vu11.y, x5) +
                          dot4_fp8_f4(vu11.z, x6) + dot4_fp8_f4(vu11.w, x7);
                }
                acc_g = fmaf(dg, sg1, acc_g);
                acc_u = fmaf(du, su1, acc_u);
            }

            const int f4_2 = sh_x_f4_index(col2);
            const float4 xt0 = sh_x_dyn[f4_2 + 0];
            const float4 xt1 = sh_x_dyn[f4_2 + 1];
            acc_g = fmaf(dot4_fp8_f4(vg2.x, xt0) + dot4_fp8_f4(vg2.y, xt1), sg2, acc_g);
            acc_u = fmaf(dot4_fp8_f4(vu2.x, xt0) + dot4_fp8_f4(vu2.y, xt1), su2, acc_u);
        }
    } else if (hidden_size <= M1_FULL_X_MAX_K) {
        load_x_row_span_smem(
            x_ptr, 0, 0, hidden_size, hidden_size, x_dtype_code, k_aligned4,
            sh_x_dyn, tid, MOE_THREADS);
        __syncthreads();

        if (row < inter_size) {
            mxfp8_m1_tile_dot_dual<ALIGNED_16>(
                wg_row, wu_row, sg_row, su_row, sh_x_dyn, 0, hidden_size, lane, acc_g, acc_u);
        }
    } else {
        for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
            load_x_row_tile_smem(
                x_ptr, 0, k_base, hidden_size, x_dtype_code, k_aligned4, sh_x_dyn, tid);
            __syncthreads();

            if (row < inter_size) {
                int tile_k = hidden_size - k_base;
                if (tile_k > K_TILE) tile_k = K_TILE;
                mxfp8_m1_tile_dot_dual<ALIGNED_16>(
                    wg_row, wu_row, sg_row, su_row, sh_x_dyn, k_base, tile_k, lane, acc_g, acc_u);
            }
            __syncthreads();
        }
    }

    if (row < inter_size) {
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
// 2 rows/CTA (1152 CTAs for H=2304, 1 wave @ 7 CTAs/SM) with pair-local bar.sync and
// PDL pre-wait + expert-pipelined w2 prefetch.
template <bool ALIGNED_16, bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(MOE_THREADS, 7)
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
    extern __shared__ float4 sh_x_dyn[];
    __shared__ int32_t sh_eid[M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_kslot[M1_FUSED_MAX_TOPK];
    __shared__ float sh_weight[M1_FUSED_MAX_TOPK];
    __shared__ float sh_part[M1_DOWN_ROWS_PER_CTA][M1_FUSED_MAX_TOPK];
    __shared__ int32_t sh_n_active;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pair_id = warp_id >> 1;
    const int sub_warp = warp_id & 1;
    const int pair_tid = tid & 63;
    const int row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + sub_warp;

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

    const int n_active = sh_n_active;
    const bool k_aligned4 = ((inter_size & 3) == 0);
    const int64_t sc_row_off = static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
    const int span_k = (inter_size <= M1_DOWN_FULL_X_MAX_K) ? inter_size : K_TILE;
    const int slot_f4 = ((span_k + 31) >> 5) * K_CHUNK_F4_STRIDE;
    float4* __restrict__ my_sh_x = sh_x_dyn + pair_id * slot_f4;

    if (ALIGNED_16 && inter_size == 1152) {
        // Inkling F=1152 fast path: issue first expert w2 prefetch before PDL wait, then
        // pipeline w2(i_mine + 2) across experts using pair-local bar.sync.
        const int col0 = lane * 32;
        const int col_r = 1024 + lane * 4;
        const int sc0_col = col0 >> 5;
        const int scr_col = col_r >> 5;
        const int f4_base = lane * K_CHUNK_F4_STRIDE;
        const int tail_f4_idx = sh_x_f4_index(col_r);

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
        if (pair_id < n_active && row < hidden_size) {
            load_exp_w(pair_id, vw0_cur, vw1_cur, vwr_cur, sc0_cur, scr_cur);
        }

        nvfp4_pdl_wait_dependents();

        for (int i_pair = 0; i_pair < n_active; i_pair += 2) {
            const int i_mine = i_pair + pair_id;
            const bool has_mine = (i_mine < n_active);
            const int k_slot = has_mine ? sh_kslot[i_mine] : 0;
            const float w_route = has_mine ? sh_weight[i_mine] : 0.0f;
            const int64_t mid_row_off = static_cast<int64_t>(k_slot) * 1152;

            if (has_mine) {
                load_x_row_span_smem(
                    mid_in, mid_row_off, 0, 1152, 1152, 0, true,
                    my_sh_x, pair_tid, 64);
            }
            pair_barrier(pair_id);

            uint4 vw0_nxt = make_uint4(0u, 0u, 0u, 0u), vw1_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t vwr_nxt = 0u;
            float sc0_nxt = 0.0f, scr_nxt = 0.0f;
            const bool has_next_mine = (i_mine + 2 < n_active);
            if (has_next_mine && row < hidden_size) {
                load_exp_w(i_mine + 2, vw0_nxt, vw1_nxt, vwr_nxt, sc0_nxt, scr_nxt);
            }

            if (has_mine && row < hidden_size) {
                const float d0 =
                    dot4_fp8_f4(vw0_cur.x, my_sh_x[f4_base + 0]) +
                    dot4_fp8_f4(vw0_cur.y, my_sh_x[f4_base + 1]) +
                    dot4_fp8_f4(vw0_cur.z, my_sh_x[f4_base + 2]) +
                    dot4_fp8_f4(vw0_cur.w, my_sh_x[f4_base + 3]) +
                    dot4_fp8_f4(vw1_cur.x, my_sh_x[f4_base + 4]) +
                    dot4_fp8_f4(vw1_cur.y, my_sh_x[f4_base + 5]) +
                    dot4_fp8_f4(vw1_cur.z, my_sh_x[f4_base + 6]) +
                    dot4_fp8_f4(vw1_cur.w, my_sh_x[f4_base + 7]);
                float acc = fmaf(d0, sc0_cur, 0.0f);
                const float dr = dot4_fp8_f4(vwr_cur, my_sh_x[tail_f4_idx]);
                acc = fmaf(dr, scr_cur, acc);
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    sh_part[sub_warp][i_mine] = w_route * acc;
                }
            }

            if (has_next_mine) {
                vw0_cur = vw0_nxt;
                vw1_cur = vw1_nxt;
                vwr_cur = vwr_nxt;
                sc0_cur = sc0_nxt;
                scr_cur = scr_nxt;
            }
            if (i_pair + 2 < n_active) {
                pair_barrier(pair_id);
            }
        }
    } else {
        nvfp4_pdl_wait_dependents();

        for (int i_pair = 0; i_pair < n_active; i_pair += 2) {
            const int i_mine = i_pair + pair_id;
            const bool has_mine = (i_mine < n_active);
            const int eid = has_mine ? sh_eid[i_mine] : 0;
            const int k_slot = has_mine ? sh_kslot[i_mine] : 0;
            const float w_route = has_mine ? sh_weight[i_mine] : 0.0f;

            const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
            const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * inter_size;
            const uint8_t* __restrict__ s_row =
                w2_scale + static_cast<int64_t>(eid) * scale_rows * scale_cols + sc_row_off;
            const int64_t mid_row_off = static_cast<int64_t>(k_slot) * inter_size;

            float acc = 0.0f;
            for (int k_base = 0; k_base < inter_size; k_base += span_k) {
                int tile_k = inter_size - k_base;
                if (tile_k > span_k) tile_k = span_k;
                if (has_mine) {
                    load_x_row_span_smem(
                        mid_in, mid_row_off, k_base, tile_k, inter_size, 0, k_aligned4,
                        my_sh_x, pair_tid, 64);
                }
                pair_barrier(pair_id);

                if (has_mine && row < hidden_size) {
                    acc += mxfp8_m1_tile_dot_single<ALIGNED_16>(
                        w_row, s_row, my_sh_x, k_base, tile_k, lane);
                }
                if (k_base + span_k < inter_size || i_pair + 2 < n_active) {
                    pair_barrier(pair_id);
                }
            }

            if (has_mine && row < hidden_size) {
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    sh_part[sub_warp][i_mine] = w_route * acc;
                }
            }
        }
    }

    __syncthreads();
    if (tid < M1_DOWN_ROWS_PER_CTA) {
        const int out_row = static_cast<int>(blockIdx.x) * M1_DOWN_ROWS_PER_CTA + tid;
        if (out_row < hidden_size) {
            float y_acc = 0.0f;
            for (int i = 0; i < n_active; ++i) {
                y_acc += sh_part[tid][i];
            }
            store_typed_f32(y_out, out_row, y_acc, out_dtype_code);
        }
    }
}

// Unfused M == 1 MXFP8 down projection fallback for top_k > M1_FUSED_MAX_TOPK.
template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 4)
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
    __shared__ float4 sh_x[K_TILE_F4_STRIDE];

    const int k_slot = static_cast<int>(blockIdx.y);
    if (k_slot >= top_k) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[k_slot]);
    if (eid < 0 || eid >= num_experts) {
        return;
    }

    nvfp4_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
    const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * inter_size;
    const uint8_t* __restrict__ s_row =
        w2_scale +
        static_cast<int64_t>(eid) * scale_rows * scale_cols +
        static_cast<int64_t>(row >> scale_row_shift) * scale_cols;

    const int64_t mid_row_off = static_cast<int64_t>(k_slot) * inter_size;
    const bool k_aligned4 = ((inter_size & 3) == 0);

    float acc = 0.0f;

    for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
        load_x_row_tile_smem(mid_in, mid_row_off, k_base, inter_size, 0, k_aligned4, sh_x, tid);
        __syncthreads();

        if (row < hidden_size) {
            int tile_k = inter_size - k_base;
            if (tile_k > K_TILE) tile_k = K_TILE;
            acc += mxfp8_m1_tile_dot_single<ALIGNED_16>(
                w_row, s_row, sh_x, k_base, tile_k, lane);
        }
        __syncthreads();
    }

    if (row < hidden_size) {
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

    while (true) {
        if (tid == 0) {
            sh_work_idx = atomicAdd(&tile_meta[1], 1);
        }
        __syncthreads();
        const int w = sh_work_idx;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const bool has_nt1 = (n_tile > 8);
        const int rows_to_stage = has_nt1 ? 16 : 8;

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

        float acc_g[2][4];
        float acc_u[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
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
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, has_nt1,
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
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, has_nt1,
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
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, has_nt1,
                        group_id, tid_in_grp, acc_g);
                    __syncwarp();

                    stage_mxfp8_w_tile_smem<ALIGNED_16>(
                        wu_exp, s_exp, inter_size, warp_row_base, inter_size,
                        hidden_size, scale_cols, scale_row_shift, k_base, tile_k, lane,
                        sh_w[warp_id], sh_s[warp_id]);
                    __syncwarp();
                    mma_mxfp8_tile_warp(
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, has_nt1,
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
            const int n_tiles_used = has_nt1 ? 2 : 1;
            for (int nt = 0; nt < n_tiles_used; ++nt) {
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
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const bool k_aligned4 = ((inter_size & 3) == 0);
    const bool use_pipelined = ALIGNED_16 && ((inter_size & (TC_K_TILE - 1)) == 0);

    while (true) {
        if (tid == 0) {
            sh_work_idx = atomicAdd(&tile_meta[2], 1);
        }
        __syncthreads();
        const int w = sh_work_idx;
        if (w >= total_work) {
            break;
        }

        const int m_tile_idx = w / grid_n;
        const int n_tile_idx = w - m_tile_idx * grid_n;
        const int4 desc = tile_descs[m_tile_idx];
        const int eid = desc.x;
        const int j_base = desc.y;
        const int n_tile = desc.z;
        const bool has_nt1 = (n_tile > 8);
        const int rows_to_stage = has_nt1 ? 16 : 8;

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

        float acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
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
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], 4, has_nt1,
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
                        sh_w[warp_id], sh_s[warp_id], sh_x[stage], n_k32, has_nt1,
                        group_id, tid_in_grp, acc);
                }

                if (has_next) {
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        if (warp_row_base < hidden_size) {
            const int n_tiles_used = has_nt1 ? 2 : 1;
            for (int nt = 0; nt < n_tiles_used; ++nt) {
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
// MXFP8 2 <= M <= 8 (FP32-mid spec verify) & < sm_80 zero-idle-lane grouped
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 2)
mxfp8_moe_gate_up_grouped_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ mid_out,
    int top_k,
    int inter_size,
    int hidden_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift,
    int x_dtype_code,
    float gate_cap,
    float up_cap) {
    extern __shared__ float4 sh_x_flat[];
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool k_aligned4 = ((hidden_size & 3) == 0);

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
        const uint8_t* __restrict__ wg_row = w13_fp8 + g_row_idx * hidden_size;
        const uint8_t* __restrict__ wu_row = w13_fp8 + u_row_idx * hidden_size;

        const int64_t sc_exp_base = static_cast<int64_t>(eid) * scale_rows * scale_cols;
        const uint8_t* __restrict__ sg_row =
            w13_scale + sc_exp_base + static_cast<int64_t>(row >> scale_row_shift) * scale_cols;
        const uint8_t* __restrict__ su_row =
            w13_scale + sc_exp_base +
            static_cast<int64_t>((row + inter_size) >> scale_row_shift) * scale_cols;

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (tid < GROUPED_TILE_M) {
                const int jj = (tid < n_tile)
                    ? static_cast<int>(sorted_job_ids[j_base + tid])
                    : static_cast<int>(sorted_job_ids[j_base]);
                sh_toks[tid] = jj / top_k;
            }
            __syncthreads();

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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_toks[t]) * hidden_size;
                    load_x_row_span_smem(
                        x_ptr, row_off, k_base, tile_k, hidden_size, x_dtype_code, k_aligned4,
                        sh_x_flat + t * K_TILE_F4_STRIDE, tid, MOE_THREADS);
                }
                __syncthreads();

                if (row < inter_size) {
                    mxfp8_grouped_tile_dot_dual<ALIGNED_16>(
                        wg_row, wu_row, sg_row, su_row, sh_x_flat,
                        k_base, tile_k, n_tile, lane, acc_g, acc_u);
                }
                __syncthreads();
            }

            if (row < inter_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float g_sum = warp_sum_f32(acc_g[t]);
                    const float u_sum = warp_sum_f32(acc_u[t]);
                    if (lane == 0) {
                        const int64_t sj = static_cast<int64_t>(j_base + t);
                        mid_out[sj * inter_size + row] =
                            apply_act_mul<ACT_KIND>(g_sum, u_sum, gate_cap, up_cap);
                    }
                }
            }
            __syncthreads();
        }
    }
    nvfp4_pdl_trigger_launch_completion();
}

template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 2)
mxfp8_moe_down_grouped_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active_experts,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    extern __shared__ float4 sh_x_flat[];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];

    nvfp4_pdl_wait_dependents();

    const int n_act = num_active_experts[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const bool k_aligned4 = ((inter_size & 3) == 0);

    for (int act_i = static_cast<int>(blockIdx.y);
         act_i < n_act;
         act_i += static_cast<int>(gridDim.y)) {
        const int eid = active_experts[act_i];
        const int j_start = static_cast<int>(expert_offsets[eid]);
        const int j_end = static_cast<int>(expert_offsets[eid + 1]);
        if (j_start >= j_end) {
            continue;
        }

        const int64_t w_row_idx = static_cast<int64_t>(eid) * hidden_size + row;
        const uint8_t* __restrict__ w_row = w2_fp8 + w_row_idx * inter_size;
        const uint8_t* __restrict__ s_row =
            w2_scale +
            static_cast<int64_t>(eid) * scale_rows * scale_cols +
            static_cast<int64_t>(row >> scale_row_shift) * scale_cols;

        for (int j_base = j_start; j_base < j_end; j_base += GROUPED_TILE_M) {
            int n_tile = j_end - j_base;
            if (n_tile > GROUPED_TILE_M) n_tile = GROUPED_TILE_M;

            if (tid < GROUPED_TILE_M) {
                sh_jobs[tid] = (tid < n_tile)
                    ? static_cast<int>(sorted_job_ids[j_base + tid])
                    : static_cast<int>(sorted_job_ids[j_base]);
            }
            __syncthreads();

            float acc[GROUPED_TILE_M];
            #pragma unroll
            for (int t = 0; t < GROUPED_TILE_M; ++t) {
                acc[t] = 0.0f;
            }

            for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
                int tile_k = inter_size - k_base;
                if (tile_k > K_TILE) tile_k = K_TILE;
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(j_base + t) * inter_size;
                    load_x_row_span_smem(
                        mid_in, row_off, k_base, tile_k, inter_size, 0, k_aligned4,
                        sh_x_flat + t * K_TILE_F4_STRIDE, tid, MOE_THREADS);
                }
                __syncthreads();

                if (row < hidden_size) {
                    mxfp8_grouped_tile_dot_single<ALIGNED_16>(
                        w_row, s_row, sh_x_flat, k_base, tile_k, n_tile, lane, acc);
                }
                __syncthreads();
            }

            if (row < hidden_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float s = warp_sum_f32(acc[t]);
                    if (lane == 0) {
                        const int64_t job_idx = static_cast<int64_t>(sh_jobs[t]);
                        job_out[job_idx * hidden_size + row] = s;
                    }
                }
            }
            __syncthreads();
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
                        const float4 v = *reinterpret_cast<const float4*>(
                            job_out + (row_base + k_slot) * hidden_size + h4);
                        acc.x += w * v.x;
                        acc.y += w * v.y;
                        acc.z += w * v.z;
                        acc.w += w * v.w;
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
                        acc += w * job_out[(row_base + k_slot) * hidden_size + h_idx];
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
                            const float4 v = *reinterpret_cast<const float4*>(
                                job_out + (row_base + best_k) * hidden_size + h);
                            acc.x += w * v.x;
                            acc.y += w * v.y;
                            acc.z += w * v.z;
                            acc.w += w * v.w;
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
                            const float4 v = *reinterpret_cast<const float4*>(
                                job_out + (row_base + k) * hidden_size + h);
                            acc.x += w * v.x;
                            acc.y += w * v.y;
                            acc.z += w * v.z;
                            acc.w += w * v.w;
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
                            acc += w * job_out[(row_base + best_k) * hidden_size + h];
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
                            acc += w * job_out[(row_base + k) * hidden_size + h];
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

static inline size_t m1_gate_up_smem_bytes(int64_t hidden_size) {
    const int64_t span_k = (hidden_size <= M1_FULL_X_MAX_K) ? hidden_size : K_TILE;
    const int64_t f4_slots = ((span_k + 31) >> 5) * K_CHUNK_F4_STRIDE;
    return static_cast<size_t>(f4_slots) * sizeof(float4);
}

static inline size_t m1_down_reduce_smem_bytes(int64_t inter_size) {
    const int64_t span_k = (inter_size <= M1_DOWN_FULL_X_MAX_K) ? inter_size : K_TILE;
    const int64_t slot_f4 = ((span_k + 31) >> 5) * K_CHUNK_F4_STRIDE;
    return static_cast<size_t>(2 * slot_f4) * sizeof(float4);
}

static inline size_t grouped_fp32_smem_bytes(int64_t total_jobs) {
    const int64_t n_slots =
        (total_jobs < static_cast<int64_t>(GROUPED_TILE_M))
            ? total_jobs
            : static_cast<int64_t>(GROUPED_TILE_M);
    const int64_t safe_slots = (n_slots > 0) ? n_slots : 1;
    return static_cast<size_t>(safe_slots * K_TILE_F4_STRIDE) * sizeof(float4);
}

template <bool ALIGNED_32>
static void dispatch_nvfp4_gate_up_m1(
    dim3 grid,
    size_t smem_bytes,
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
            nvfp4_moe_gate_up_m1_kernel<0, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<1, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<2, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_m1_kernel<3, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_32>
static void dispatch_nvfp4_down_reduce_m1(
    dim3 grid,
    size_t smem_bytes,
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
            nvfp4_moe_down_reduce_m1_kernel<ALIGNED_32, true>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_packed, w2_scale, w2_outer_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, out_dtype_code);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_down_reduce_m1_kernel<ALIGNED_32, false>, grid, dim3(MOE_THREADS), smem_bytes,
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

template <bool ALIGNED_32>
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
    bool use_pdl,
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<0, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<1, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<2, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            nvfp4_moe_gate_up_grouped_kernel<3, ALIGNED_32>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_packed, w13_scale, w13_outer_scale, mid_out,
            top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_m1(
    dim3 grid,
    size_t smem_bytes,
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
            mxfp8_moe_gate_up_m1_kernel<0, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<1, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<2, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_m1_kernel<3, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_down_reduce_m1(
    dim3 grid,
    size_t smem_bytes,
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
            mxfp8_moe_down_reduce_m1_kernel<ALIGNED_16, true>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            mid_in, topk_ids, topk_weights, w2_fp8, w2_scale, y_out,
            num_experts, top_k, hidden_size, inter_size, scale_rows, scale_cols, scale_row_shift,
            out_dtype_code);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_down_reduce_m1_kernel<ALIGNED_16, false>, grid, dim3(MOE_THREADS), smem_bytes,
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

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_grouped(
    dim3 grid,
    size_t smem_bytes,
    const void* x_ptr,
    const int32_t* expert_offsets,
    const int32_t* sorted_job_ids,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale,
    float* mid_out,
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
            mxfp8_moe_gate_up_grouped_kernel<0, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_fp8, w13_scale, mid_out,
            top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<1, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_fp8, w13_scale, mid_out,
            top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<2, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_fp8, w13_scale, mid_out,
            top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_launch_pdl(
            mxfp8_moe_gate_up_grouped_kernel<3, ALIGNED_16>, grid, dim3(MOE_THREADS), smem_bytes,
            stream, use_pdl,
            x_ptr, expert_offsets, sorted_job_ids, active_experts, num_active_experts,
            w13_fp8, w13_scale, mid_out,
            top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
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
        const size_t gu_smem = m1_gate_up_smem_bytes(hidden_size);
        const dim3 gu_grid(
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (h_aligned32) {
            dispatch_nvfp4_gate_up_m1<true>(
                gu_grid, gu_smem, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr,
                mid_ptr, static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        } else {
            dispatch_nvfp4_gate_up_m1<false>(
                gu_grid, gu_smem, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr,
                mid_ptr, static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        }

        if (use_m1_fused_down) {
            const size_t dn_smem = m1_down_reduce_smem_bytes(inter_size);
            const dim3 dn_grid(
                static_cast<unsigned int>(
                    (hidden_size + M1_DOWN_ROWS_PER_CTA - 1) / M1_DOWN_ROWS_PER_CTA),
                1u);
            if (f_aligned32) {
                dispatch_nvfp4_down_reduce_m1<true>(
                    dn_grid, dn_smem, mid_ptr, ids_ptr, tw_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            } else {
                dispatch_nvfp4_down_reduce_m1<false>(
                    dn_grid, dn_smem, mid_ptr, ids_ptr, tw_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr,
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
        int32_t* tile_meta_ptr = use_tc ? ws.tile_meta.data_ptr<int32_t>() : nullptr;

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
            uint16_t* mid_bf16_ptr = reinterpret_cast<uint16_t*>(mid_ptr);
            const int sm_count = nvfp4_device_sm_count(dev_idx);
            const int64_t max_tiles = compute_max_tc_tiles(total_jobs, num_experts);

            const int64_t gu_grid_n = (inter_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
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

            const int64_t dn_grid_n = (hidden_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
            const dim3 dn_grid = compute_persistent_tc_grid(
                dn_grid_n, max_tiles, sm_count, TC_NVFP4_PERSIST_CTAS_PER_SM);
            if (f_aligned32) {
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
            const unsigned int grid_y =
                static_cast<unsigned int>((max_active < 65535) ? max_active : 65535);
            const size_t grp_smem = grouped_fp32_smem_bytes(total_jobs);
            const dim3 gu_grid(
                static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                grid_y);
            if (h_aligned32) {
                dispatch_nvfp4_gate_up_grouped<true>(
                    gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                    static_cast<int>(top_k), static_cast<int>(inter_size),
                    static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            } else {
                dispatch_nvfp4_gate_up_grouped<false>(
                    gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                    static_cast<int>(top_k), static_cast<int>(inter_size),
                    static_cast<int>(hidden_size), x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            }

            const dim3 dn_grid(
                static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                grid_y);
            if (f_aligned32) {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_kernel<true>, dn_grid, dim3(MOE_THREADS), grp_smem,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                    static_cast<int>(hidden_size), static_cast<int>(inter_size));
            } else {
                nvfp4_launch_pdl(
                    nvfp4_moe_down_grouped_kernel<false>, dn_grid, dim3(MOE_THREADS), grp_smem,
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
        const size_t gu_smem = m1_gate_up_smem_bytes(hidden_size);
        const dim3 gu_grid(
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (h_aligned16) {
            dispatch_mxfp8_gate_up_m1<true>(
                gu_grid, gu_smem, x_c.data_ptr(), ids_ptr, w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        } else {
            dispatch_mxfp8_gate_up_m1<false>(
                gu_grid, gu_smem, x_c.data_ptr(), ids_ptr, w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
        }

        if (use_m1_fused_down) {
            const size_t dn_smem = m1_down_reduce_smem_bytes(inter_size);
            const dim3 dn_grid(
                static_cast<unsigned int>(
                    (hidden_size + M1_DOWN_ROWS_PER_CTA - 1) / M1_DOWN_ROWS_PER_CTA),
                1u);
            if (f_aligned16) {
                dispatch_mxfp8_down_reduce_m1<true>(
                    dn_grid, dn_smem, mid_ptr, ids_ptr, tw_ptr, w2_f_ptr, w2_s_ptr,
                    y_out.data_ptr(), static_cast<int>(num_experts), static_cast<int>(top_k),
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift,
                    static_cast<int>(out_dtype_code), deterministic_psr, use_pdl, stream);
            } else {
                dispatch_mxfp8_down_reduce_m1<false>(
                    dn_grid, dn_smem, mid_ptr, ids_ptr, tw_ptr, w2_f_ptr, w2_s_ptr,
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
        int32_t* tile_meta_ptr = use_tc ? ws.tile_meta.data_ptr<int32_t>() : nullptr;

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
            uint16_t* mid_bf16_ptr = reinterpret_cast<uint16_t*>(mid_ptr);
            const int sm_count = nvfp4_device_sm_count(dev_idx);
            const int64_t max_tiles = compute_max_tc_tiles(total_jobs, num_experts);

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

            const int64_t dn_grid_n = (hidden_size + TC_ROWS_PER_CTA - 1) / TC_ROWS_PER_CTA;
            const dim3 dn_grid = compute_persistent_tc_grid(
                dn_grid_n, max_tiles, sm_count, TC_MXFP8_PERSIST_CTAS_PER_SM);
            if (f_aligned16) {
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
            const unsigned int grid_y =
                static_cast<unsigned int>((max_active < 65535) ? max_active : 65535);
            const size_t grp_smem = grouped_fp32_smem_bytes(total_jobs);
            const dim3 gu_grid(
                static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                grid_y);
            if (h_aligned16) {
                dispatch_mxfp8_gate_up_grouped<true>(
                    gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w13_f_ptr, w13_s_ptr, mid_ptr,
                    static_cast<int>(top_k), static_cast<int>(inter_size),
                    static_cast<int>(hidden_size), w13_sc_rows, w13_sc_cols, w13_sc_shift,
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            } else {
                dispatch_mxfp8_gate_up_grouped<false>(
                    gu_grid, grp_smem, x_c.data_ptr(), off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w13_f_ptr, w13_s_ptr, mid_ptr,
                    static_cast<int>(top_k), static_cast<int>(inter_size),
                    static_cast<int>(hidden_size), w13_sc_rows, w13_sc_cols, w13_sc_shift,
                    x_dtype_code, static_cast<int>(act_kind),
                    static_cast<float>(gate_cap), static_cast<float>(up_cap), use_pdl, stream);
            }

            const dim3 dn_grid(
                static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                grid_y);
            if (f_aligned16) {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_kernel<true>, dn_grid, dim3(MOE_THREADS), grp_smem,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
                    static_cast<int>(hidden_size), static_cast<int>(inter_size),
                    w2_sc_rows, w2_sc_cols, w2_sc_shift);
            } else {
                nvfp4_launch_pdl(
                    mxfp8_moe_down_grouped_kernel<false>, dn_grid, dim3(MOE_THREADS), grp_smem,
                    stream, use_pdl,
                    mid_ptr, off_ptr, sjob_ptr, act_ptr, nact_ptr,
                    w2_f_ptr, w2_s_ptr, job_out_ptr,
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
