// CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN kernels.
// Separate translation unit for parallel ninja builds.
//
// Pipelines (100% device-side, zero host-device syncs, STACK == 0):
//   M == 1:
//     1. moe_gemv_m1_dp4a_kernel (gate_up): warp-coalesced weight loads +
//        DP4A INT8 Pair-LUT (2b/3b, L<=10) or State-LUT (4b / L<=12) + L2 prefetch.
//     2. grouped_moe_act_fwht_i8_kernel: fused SiLU/GeLU/SiTU + down_signs_in +
//        warp FWHT (64/128) + per-group INT8 quant.
//     3. moe_gemv_m1_dp4a_kernel (down): computes per-(0, k) FP32 output.
//     4. grouped_moe_psr_reduce_kernel: weighted PSR reduction.
//   M >= 2:
//     0. moe_group_sort_single_cta_kernel (or global fallback): device counting
//        sort grouping active (m, k) jobs by physical slot_id.
//     1. grouped_moe_expert_proj_kernel (gate_up): streams each unique active
//        expert's packed trellis weights once across up to 16 routed tokens
//        using warp-coalesced SMEM staging + IMMA m16n8k32 (sm_80+) / DP4A.
//     2. grouped_moe_act_fwht_i8_kernel.
//     3. grouped_moe_expert_proj_kernel (down).
//     4. grouped_moe_psr_reduce_kernel.

#include "mate_moe_gemv.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace mate_moe {

static constexpr int MOE_WARPS_PER_BLOCK = 4;
static constexpr int MOE_BLOCK_THREADS = 128;
static constexpr int MOE_SORT_SMEM_MAX_SLOTS = 2048;
static constexpr int MOE_ROUTE_MAX_TOPK = 64;
static constexpr int32_t MOE_SLOT_MASK = 0x1FFFFFFF;
static constexpr int32_t MOE_BITS_SHIFT = 29;

static inline c10::ScalarType moe_code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

static inline int moe_scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported floating dtype (expected float32, float16, or bfloat16)");
    return 0;
}

// ---------------------------------------------------------------------------
// Opt-in Programmatic Dependent Launch (PDL): default OFF (MATE_ENABLE_PDL=1)
// ---------------------------------------------------------------------------

static inline bool moe_pdl_env_disabled() {
    static const bool disabled = []() {
        const char* dis = std::getenv("MATE_DISABLE_PDL");
        if (dis != nullptr && dis[0] == '1') {
            return true;
        }
        const char* en = std::getenv("MATE_ENABLE_PDL");
        return !(en != nullptr && en[0] == '1');
    }();
    return disabled;
}

static inline bool moe_device_supports_pdl(int dev_idx) {
    if (moe_pdl_env_disabled()) {
        return false;
    }
    static std::mutex cc_mu;
    static std::unordered_map<int, int> cc_major_cache;
    {
        std::lock_guard<std::mutex> lock(cc_mu);
        auto it = cc_major_cache.find(dev_idx);
        if (it != cc_major_cache.end()) {
            return it->second >= 9;
        }
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_idx);
    {
        std::lock_guard<std::mutex> lock(cc_mu);
        cc_major_cache[dev_idx] = major;
    }
    return major >= 9;
}

__device__ __forceinline__ void moe_pdl_wait_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void moe_pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelT, typename... Args>
static inline void moe_launch_pdl(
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
// Low-level PTX load, prefetch, bit-extract, pack, DP4A, and IMMA helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float moe_load_typed(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

__device__ __forceinline__ void moe_store_typed(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ float moe_load_scale(
    const void* __restrict__ ptr, int64_t idx, bool is_fp16) {
    if (is_fp16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
        uint16_t h;
        asm("ld.global.nc.u16 %0, [%1];\n"
            : "=h"(h)
            : "l"(reinterpret_cast<const uint16_t*>(ptr) + idx));
        return __half2float(*reinterpret_cast<const __half*>(&h));
#else
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
#endif
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    float out;
    asm("ld.global.nc.f32 %0, [%1];\n"
        : "=f"(out)
        : "l"(reinterpret_cast<const float*>(ptr) + idx));
    return out;
#else
    return reinterpret_cast<const float*>(ptr)[idx];
#endif
}

// Coherent scale load for activations that may be produced by an earlier PDL kernel.
__device__ __forceinline__ float moe_load_act_scale(
    const void* __restrict__ ptr, int64_t idx, bool is_fp16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (is_fp16) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
#else
    return moe_load_scale(ptr, idx, is_fp16);
#endif
}

__device__ __forceinline__ uint2 moe_load_act_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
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

__device__ __forceinline__ uint4 moe_ldg_nc_u4(const uint4* __restrict__ ptr) {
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

__device__ __forceinline__ uint32_t moe_ldg_weight_u32(const uint32_t* __restrict__ ptr) {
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

__device__ __forceinline__ void moe_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint32_t moe_funnelshift_r(
    uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    shift &= 31u;
    return (shift == 0u) ? lo : ((lo >> shift) | (hi << (32u - shift)));
#endif
}

template <int POS>
__device__ __forceinline__ uint32_t moe_bfe_pos(uint32_t val, uint32_t len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(val), "n"(POS), "r"(len));
    return out;
#else
    return (val >> POS) & ((1u << len) - 1u);
#endif
}

__device__ __forceinline__ uint32_t moe_bfe_var(uint32_t val, uint32_t pos, uint32_t len) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(val), "r"(pos), "r"(len));
    return out;
#else
    return (val >> pos) & ((1u << len) - 1u);
#endif
}

__device__ __forceinline__ uint32_t moe_pack_u16_pair(uint16_t lo, uint16_t hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t out;
    asm("mad.lo.u32 %0, %1, 65536, %2;\n"
        : "=r"(out)
        : "r"(static_cast<uint32_t>(hi)), "r"(static_cast<uint32_t>(lo)));
    return out;
#else
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

__device__ __forceinline__ uint32_t moe_pack_u8x4_imad(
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

__device__ __forceinline__ int32_t moe_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((a >> (i * 8)) & 0xFFu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((b >> (i * 8)) & 0xFFu));
        acc += sa * sb;
    }
    return acc;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void moe_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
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

__device__ __forceinline__ float moe_decode_ih4_dp4a(uint32_t q, uint32_t mult) {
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

__device__ __forceinline__ float moe_decode_cptc_lut64(
    uint32_t q, uint32_t a0, uint32_t a1, const float* __restrict__ lut64) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;
    const uint32_t is_neg = static_cast<uint32_t>(idx >= 64u);
    const uint32_t lut_i = is_neg ? (126u - idx) : idx;
    const uint32_t bits_v = __float_as_uint(lut64[lut_i]) ^ (is_neg << 31);
    return __uint_as_float(bits_v);
}

__device__ __forceinline__ int moe_decode_slot_and_bits(
    int32_t raw_slot,
    const int8_t* __restrict__ slot_bits,
    int default_bits,
    int n_hot_slots,
    int& out_bits) {
    if (raw_slot < 0) {
        return -1;
    }
    const int slot = static_cast<int>(raw_slot & MOE_SLOT_MASK);
    if (slot >= n_hot_slots) {
        return -1;
    }
    if (slot_bits != nullptr) {
        const int sb = static_cast<int>(slot_bits[slot]);
        out_bits = (sb == 2 || sb == 3 || sb == 4) ? sb : default_bits;
    } else {
        const int code =
            static_cast<int>((static_cast<uint32_t>(raw_slot) >> MOE_BITS_SHIFT) & 3u);
        if (code == 1) {
            out_bits = 2;
        } else if (code == 2) {
            out_bits = 3;
        } else if (code == 3) {
            out_bits = 4;
        } else {
            out_bits = default_bits;
        }
    }
    return slot;
}

__device__ __forceinline__ float moe_silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float moe_gelu_tanh_mul_f32(float g, float u) {
    const float x = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return (0.5f * g * (1.0f + tanhf(x))) * u;
}

__device__ __forceinline__ float moe_situ_clamp_mul_f32(
    float g, float u, float gate_cap, float up_cap) {
    const float gc = fminf(fmaxf(g, -gate_cap), gate_cap);
    const float uc = fminf(fmaxf(u, -up_cap), up_cap);
    return (gc / (1.0f + expf(-gc))) * uc;
}

__device__ __forceinline__ float moe_situ_tanh_mul_f32(
    float g, float u, float gate_cap, float up_cap) {
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
    return (gc / (1.0f + expf(-g))) * uc;
}

template <int ACT_KIND>
__device__ __forceinline__ float moe_apply_act_mul(
    float g, float u, float gate_cap, float up_cap) {
    if constexpr (ACT_KIND == 0) {
        (void)gate_cap;
        (void)up_cap;
        return moe_silu_mul_f32(g, u);
    } else if constexpr (ACT_KIND == 1) {
        (void)gate_cap;
        (void)up_cap;
        return moe_gelu_tanh_mul_f32(g, u);
    } else if constexpr (ACT_KIND == 2) {
        return moe_situ_clamp_mul_f32(g, u, gate_cap, up_cap);
    } else {
        return moe_situ_tanh_mul_f32(g, u, gate_cap, up_cap);
    }
}

__device__ __forceinline__ void moe_fwht_64(float& v0, float& v1, int lane) {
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

__device__ __forceinline__ void moe_fwht_128(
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

__device__ __forceinline__ int8_t moe_quant_i8(float v, float inv_scale) {
    int q = static_cast<int>(rintf(v * inv_scale));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

// ---------------------------------------------------------------------------
// Per-stream static CUDA-Graph-safe scratch workspace
// ---------------------------------------------------------------------------

struct MoeStreamKey {
    int dev_idx;
    uintptr_t stream_ptr;
    bool operator==(const MoeStreamKey& o) const {
        return dev_idx == o.dev_idx && stream_ptr == o.stream_ptr;
    }
};

struct MoeStreamKeyHash {
    size_t operator()(const MoeStreamKey& k) const {
        return static_cast<size_t>(k.dev_idx) * 1315423911ULL ^
               (static_cast<size_t>(k.stream_ptr) >> 4);
    }
};

struct MoeScratchWorkspace {
    torch::Tensor mid_gu;
    torch::Tensor mid_i8;
    torch::Tensor mid_sc;
    torch::Tensor job_out;
    torch::Tensor slot_counts;
    torch::Tensor slot_offsets;
    torch::Tensor slot_cursor;
    torch::Tensor sorted_job_ids;
    torch::Tensor active_slots;
    torch::Tensor num_active_slots;
};

struct MoeScratchSlice {
    torch::Tensor mid_gu;
    torch::Tensor mid_i8;
    torch::Tensor mid_sc;
    torch::Tensor job_out;
    torch::Tensor slot_counts;
    torch::Tensor slot_offsets;
    torch::Tensor slot_cursor;
    torch::Tensor sorted_job_ids;
    torch::Tensor active_slots;
    torch::Tensor num_active_slots;
};

static inline std::mutex& moe_ws_mutex() {
    static std::mutex mu;
    return mu;
}

static inline std::unordered_map<MoeStreamKey, MoeScratchWorkspace, MoeStreamKeyHash>&
moe_ws_map() {
    static std::unordered_map<MoeStreamKey, MoeScratchWorkspace, MoeStreamKeyHash> map;
    return map;
}

static inline torch::Tensor moe_ensure_buf(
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

static inline MoeScratchSlice moe_acquire_workspace(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_gu,
    int64_t need_i8,
    int64_t need_sc,
    int64_t need_out,
    int64_t need_jobs,
    int64_t need_slots,
    bool need_sort_bufs) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    const auto i8_opts = torch::TensorOptions().device(device).dtype(torch::kInt8);
    const auto i32_opts = torch::TensorOptions().device(device).dtype(torch::kInt32);

    const MoeStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(moe_ws_mutex());
    MoeScratchWorkspace& ws = moe_ws_map()[key];

    MoeScratchSlice slice;
    slice.mid_gu = moe_ensure_buf(ws.mid_gu, need_gu, f32_opts, is_capturing);
    slice.mid_i8 = moe_ensure_buf(ws.mid_i8, need_i8, i8_opts, is_capturing);
    slice.mid_sc = moe_ensure_buf(ws.mid_sc, need_sc, f32_opts, is_capturing);
    slice.job_out = moe_ensure_buf(ws.job_out, need_out, f32_opts, is_capturing);
    if (need_sort_bufs) {
        slice.slot_counts = moe_ensure_buf(ws.slot_counts, need_slots, i32_opts, is_capturing);
        slice.slot_offsets =
            moe_ensure_buf(ws.slot_offsets, need_slots + 1, i32_opts, is_capturing);
        slice.slot_cursor = moe_ensure_buf(ws.slot_cursor, need_slots, i32_opts, is_capturing);
        slice.sorted_job_ids =
            moe_ensure_buf(ws.sorted_job_ids, need_jobs, i32_opts, is_capturing);
        slice.active_slots = moe_ensure_buf(ws.active_slots, need_slots, i32_opts, is_capturing);
        slice.num_active_slots = moe_ensure_buf(ws.num_active_slots, 1, i32_opts, is_capturing);
    }
    return slice;
}

// ---------------------------------------------------------------------------
// Pair-LUT (uint16_t) and State-LUT (uint8_t) builders + CUDA-Graph-safe cache
// ---------------------------------------------------------------------------

__global__ void moe_build_pair_lut_kernel(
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
            ? moe_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
            : moe_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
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

__global__ void moe_build_state_lut_u8_kernel(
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
    for (int q = tid; q < n_states; q += static_cast<int>(blockDim.x)) {
        const float val = is_ih4
            ? moe_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
            : moe_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
        int qi = static_cast<int>(rintf(val * inv_w));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        state_out[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
}

struct MoeLutCacheKey {
    int dev_idx;
    int bits;
    int trellis_depth;
    uint32_t a0;
    uint32_t a1;
    uintptr_t lut_ptr;
    bool operator==(const MoeLutCacheKey& o) const {
        return dev_idx == o.dev_idx && bits == o.bits &&
               trellis_depth == o.trellis_depth && a0 == o.a0 &&
               a1 == o.a1 && lut_ptr == o.lut_ptr;
    }
};

struct MoeLutCacheKeyHash {
    size_t operator()(const MoeLutCacheKey& k) const {
        size_t h = static_cast<size_t>(k.dev_idx) * 2654435761ULL;
        h ^= (static_cast<size_t>(k.bits) << 4) ^ (static_cast<size_t>(k.trellis_depth) << 8);
        h ^= (static_cast<size_t>(k.a0) << 16) ^ (static_cast<size_t>(k.a1) << 32);
        h ^= (static_cast<size_t>(k.lut_ptr) >> 3);
        return h;
    }
};

struct MoeCachedLutEntry {
    torch::Tensor table;
    torch::Tensor lut_keepalive;
};

static inline torch::Tensor moe_get_pair_lut_u16(
    const torch::Tensor& lut_c,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    cudaStream_t stream) {
    static std::mutex cache_mu;
    static std::unordered_map<MoeLutCacheKey, MoeCachedLutEntry, MoeLutCacheKeyHash> pair_cache;

    const MoeLutCacheKey key{
        static_cast<int>(lut_c.device().index()),
        bits,
        trellis_depth,
        a0,
        a1,
        reinterpret_cast<uintptr_t>(lut_c.data_ptr<float>())};

    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = pair_cache.find(key);
        if (it != pair_cache.end()) {
            return it->second.table;
        }
    }

    const int64_t n_pairs = static_cast<int64_t>(1) << (trellis_depth + bits);
    auto tbl = torch::empty({n_pairs}, lut_c.options().dtype(torch::kInt16));
    moe_build_pair_lut_kernel<<<1, 256, 0, stream>>>(
        lut_c.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(tbl.data_ptr<int16_t>()),
        bits, trellis_depth, a0, a1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);
    if (!is_capturing) {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (pair_cache.size() >= 32) {
            pair_cache.clear();
        }
        pair_cache[key] = MoeCachedLutEntry{tbl, lut_c};
    }
    return tbl;
}

static inline torch::Tensor moe_get_state_lut_u8(
    const torch::Tensor& lut_c,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    cudaStream_t stream) {
    static std::mutex cache_mu;
    static std::unordered_map<MoeLutCacheKey, MoeCachedLutEntry, MoeLutCacheKeyHash> state_cache;

    const MoeLutCacheKey key{
        static_cast<int>(lut_c.device().index()),
        0,
        trellis_depth,
        a0,
        a1,
        reinterpret_cast<uintptr_t>(lut_c.data_ptr<float>())};

    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = state_cache.find(key);
        if (it != state_cache.end()) {
            return it->second.table;
        }
    }

    const int64_t n_states = static_cast<int64_t>(1) << trellis_depth;
    auto tbl = torch::empty({n_states}, lut_c.options().dtype(torch::kUInt8));
    moe_build_state_lut_u8_kernel<<<1, 256, 0, stream>>>(
        lut_c.data_ptr<float>(),
        tbl.data_ptr<uint8_t>(),
        trellis_depth, a0, a1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);
    if (!is_capturing) {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (state_cache.size() >= 32) {
            state_cache.clear();
        }
        state_cache[key] = MoeCachedLutEntry{tbl, lut_c};
    }
    return tbl;
}

// ---------------------------------------------------------------------------
// Device-side top-k router kernel (softmax top-k and sigmoid + bias + scale)
// ---------------------------------------------------------------------------

template <int ROUTING_MODE, bool RENORM>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
moe_route_topk_kernel(
    const void* __restrict__ router_logits,
    const void* __restrict__ router_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int batch_m,
    int num_experts,
    int top_k,
    int logits_dtype_code,
    int bias_dtype_code,
    float route_scale) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= batch_m) {
        return;
    }

    __shared__ int32_t sh_chosen[MOE_ROUTE_MAX_TOPK];
    __shared__ float sh_raw_vals[MOE_ROUTE_MAX_TOPK];
    __shared__ float sh_wmax[MOE_WARPS_PER_BLOCK];
    __shared__ int32_t sh_widx[MOE_WARPS_PER_BLOCK];
    __shared__ float sh_wraw[MOE_WARPS_PER_BLOCK];
    __shared__ float sh_wsum[MOE_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(m) * num_experts;

    for (int step = 0; step < top_k; ++step) {
        float best_sel = -3.402823466e+38f;
        float best_raw = 0.0f;
        int best_e = INT_MAX;

        for (int e = tid; e < num_experts; e += MOE_BLOCK_THREADS) {
            bool already = false;
            for (int p = 0; p < step; ++p) {
                if (sh_chosen[p] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float logit = moe_load_typed(router_logits, row_off + e, logits_dtype_code);
            float raw_v;
            float sel_v;
            if constexpr (ROUTING_MODE == 0) {
                raw_v = logit;
                sel_v = logit;
            } else {
                raw_v = 1.0f / (1.0f + expf(-logit));
                const float b = (router_bias != nullptr)
                    ? moe_load_typed(router_bias, e, bias_dtype_code)
                    : 0.0f;
                sel_v = raw_v + b;
            }
            if (sel_v > best_sel || (sel_v == best_sel && e < best_e)) {
                best_sel = sel_v;
                best_raw = raw_v;
                best_e = e;
            }
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float o_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, off);
            const float o_raw = __shfl_xor_sync(0xFFFFFFFFu, best_raw, off);
            const int o_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (o_sel > best_sel || (o_sel == best_sel && o_e < best_e)) {
                best_sel = o_sel;
                best_raw = o_raw;
                best_e = o_e;
            }
        }
        if (lane == 0) {
            sh_wmax[warp_id] = best_sel;
            sh_widx[warp_id] = best_e;
            sh_wraw[warp_id] = best_raw;
        }
        __syncthreads();

        if (tid == 0) {
            float g_sel = sh_wmax[0];
            int g_e = sh_widx[0];
            float g_raw = sh_wraw[0];
            #pragma unroll
            for (int w = 1; w < MOE_WARPS_PER_BLOCK; ++w) {
                const float ws = sh_wmax[w];
                const int we = sh_widx[w];
                if (ws > g_sel || (ws == g_sel && we < g_e)) {
                    g_sel = ws;
                    g_e = we;
                    g_raw = sh_wraw[w];
                }
            }
            sh_chosen[step] = (g_e == INT_MAX) ? -1 : g_e;
            sh_raw_vals[step] = g_raw;
        }
        __syncthreads();
    }

    const int64_t out_base = static_cast<int64_t>(m) * top_k;
    if constexpr (ROUTING_MODE == 0) {
        if constexpr (RENORM) {
            if (tid == 0) {
                float vmax = -3.402823466e+38f;
                for (int k = 0; k < top_k; ++k) {
                    vmax = fmaxf(vmax, sh_raw_vals[k]);
                }
                float denom = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    denom += expf(sh_raw_vals[k] - vmax);
                }
                const float inv_d = (denom > 0.0f) ? (route_scale / denom) : 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    topk_ids[out_base + k] = sh_chosen[k];
                    topk_weights[out_base + k] = expf(sh_raw_vals[k] - vmax) * inv_d;
                }
            }
        } else {
            float lmax = -3.402823466e+38f;
            for (int e = tid; e < num_experts; e += MOE_BLOCK_THREADS) {
                lmax = fmaxf(lmax, moe_load_typed(router_logits, row_off + e, logits_dtype_code));
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
            }
            if (lane == 0) {
                sh_wmax[warp_id] = lmax;
            }
            __syncthreads();
            float gmax = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));

            float lsum = 0.0f;
            for (int e = tid; e < num_experts; e += MOE_BLOCK_THREADS) {
                lsum += expf(moe_load_typed(router_logits, row_off + e, logits_dtype_code) - gmax);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
            }
            if (lane == 0) {
                sh_wsum[warp_id] = lsum;
            }
            __syncthreads();
            const float gsum = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
            const float inv_d = (gsum > 0.0f) ? (route_scale / gsum) : 0.0f;
            if (tid < top_k) {
                topk_ids[out_base + tid] = sh_chosen[tid];
                topk_weights[out_base + tid] = expf(sh_raw_vals[tid] - gmax) * inv_d;
            }
        }
    } else {
        if (tid == 0) {
            float denom = 0.0f;
            if constexpr (RENORM) {
                for (int k = 0; k < top_k; ++k) {
                    denom += sh_raw_vals[k];
                }
            }
            const float mul = RENORM
                ? ((denom > 1e-20f) ? (route_scale / denom) : 0.0f)
                : route_scale;
            for (int k = 0; k < top_k; ++k) {
                topk_ids[out_base + k] = sh_chosen[k];
                topk_weights[out_base + k] = sh_raw_vals[k] * mul;
            }
        }
    }
    moe_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// Device-side counting sort grouping (m, k) jobs by physical expert slot_id
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2)
moe_group_sort_single_cta_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    int32_t* __restrict__ slot_offsets,
    int32_t* __restrict__ sorted_job_ids,
    int32_t* __restrict__ active_slots,
    int32_t* __restrict__ num_active_slots,
    int total_jobs,
    int num_experts,
    int n_hot_slots) {
    __shared__ int32_t sh_counts[MOE_SORT_SMEM_MAX_SLOTS];
    __shared__ int32_t sh_cursor[MOE_SORT_SMEM_MAX_SLOTS];

    const int tid = static_cast<int>(threadIdx.x);
    moe_pdl_wait_dependents();

    for (int s = tid; s < n_hot_slots; s += 256) {
        sh_counts[s] = 0;
    }
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int eid = static_cast<int>(topk_ids[j]);
        if (eid >= 0 && eid < num_experts) {
            const int32_t raw_s = slot_table[eid];
            if (raw_s >= 0) {
                const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
                if (slot < n_hot_slots) {
                    atomicAdd(&sh_counts[slot], 1);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        int n_act = 0;
        for (int s = 0; s < n_hot_slots; ++s) {
            const int c = sh_counts[s];
            slot_offsets[s] = running;
            sh_cursor[s] = running;
            if (c > 0) {
                active_slots[n_act++] = s;
            }
            running += c;
        }
        slot_offsets[n_hot_slots] = running;
        num_active_slots[0] = n_act;
    }
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int eid = static_cast<int>(topk_ids[j]);
        if (eid >= 0 && eid < num_experts) {
            const int32_t raw_s = slot_table[eid];
            if (raw_s >= 0) {
                const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
                if (slot < n_hot_slots) {
                    const int pos = atomicAdd(&sh_cursor[slot], 1);
                    sorted_job_ids[pos] = j;
                }
            }
        }
    }
    moe_pdl_trigger_launch_completion();
}

__global__ void moe_sort_zero_global_kernel(
    int32_t* __restrict__ slot_counts,
    int32_t* __restrict__ num_active_slots,
    int n_hot_slots) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx < n_hot_slots) {
        slot_counts[idx] = 0;
    }
    if (idx == 0) {
        num_active_slots[0] = 0;
    }
}

__global__ void moe_sort_count_global_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    int32_t* __restrict__ slot_counts,
    int total_jobs,
    int num_experts,
    int n_hot_slots) {
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (j >= total_jobs) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[j]);
    if (eid >= 0 && eid < num_experts) {
        const int32_t raw_s = slot_table[eid];
        if (raw_s >= 0) {
            const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
            if (slot < n_hot_slots) {
                atomicAdd(&slot_counts[slot], 1);
            }
        }
    }
}

__global__ void moe_sort_prefix_global_kernel(
    const int32_t* __restrict__ slot_counts,
    int32_t* __restrict__ slot_offsets,
    int32_t* __restrict__ slot_cursor,
    int32_t* __restrict__ active_slots,
    int32_t* __restrict__ num_active_slots,
    int n_hot_slots) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int running = 0;
    int n_act = 0;
    for (int s = 0; s < n_hot_slots; ++s) {
        const int c = slot_counts[s];
        slot_offsets[s] = running;
        slot_cursor[s] = running;
        if (c > 0) {
            active_slots[n_act++] = s;
        }
        running += c;
    }
    slot_offsets[n_hot_slots] = running;
    num_active_slots[0] = n_act;
}

__global__ void moe_sort_scatter_global_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    int32_t* __restrict__ slot_cursor,
    int32_t* __restrict__ sorted_job_ids,
    int total_jobs,
    int num_experts,
    int n_hot_slots) {
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (j >= total_jobs) {
        return;
    }
    const int eid = static_cast<int>(topk_ids[j]);
    if (eid >= 0 && eid < num_experts) {
        const int32_t raw_s = slot_table[eid];
        if (raw_s >= 0) {
            const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
            if (slot < n_hot_slots) {
                const int pos = atomicAdd(&slot_cursor[slot], 1);
                sorted_job_ids[pos] = j;
            }
        }
    }
}

static inline void launch_moe_group_sort(
    const int32_t* topk_ids,
    const int32_t* slot_table,
    int32_t* slot_counts,
    int32_t* slot_offsets,
    int32_t* slot_cursor,
    int32_t* sorted_job_ids,
    int32_t* active_slots,
    int32_t* num_active_slots,
    int total_jobs,
    int num_experts,
    int n_hot_slots,
    bool use_pdl,
    cudaStream_t stream) {
    if (n_hot_slots <= MOE_SORT_SMEM_MAX_SLOTS) {
        moe_launch_pdl(
            moe_group_sort_single_cta_kernel,
            dim3(1), dim3(256), 0, stream, use_pdl,
            topk_ids, slot_table, slot_offsets, sorted_job_ids,
            active_slots, num_active_slots,
            total_jobs, num_experts, n_hot_slots);
    } else {
        const int slot_blocks = (n_hot_slots + 255) / 256;
        const int job_blocks = (total_jobs + 255) / 256;
        moe_sort_zero_global_kernel<<<slot_blocks, 256, 0, stream>>>(
            slot_counts, num_active_slots, n_hot_slots);
        moe_sort_count_global_kernel<<<job_blocks, 256, 0, stream>>>(
            topk_ids, slot_table, slot_counts, total_jobs, num_experts, n_hot_slots);
        moe_sort_prefix_global_kernel<<<1, 1, 0, stream>>>(
            slot_counts, slot_offsets, slot_cursor, active_slots, num_active_slots, n_hot_slots);
        moe_sort_scatter_global_kernel<<<job_blocks, 256, 0, stream>>>(
            topk_ids, slot_table, slot_cursor, sorted_job_ids,
            total_jobs, num_experts, n_hot_slots);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// ---------------------------------------------------------------------------
// M == 1: Warp-coalesced DP4A INT8 + Pair-LUT / State-LUT MoE GEMV kernel
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ int32_t moe_pair_lut_dot8(
    uint32_t win,
    uint2 x_u2,
    uint32_t idx_bits,
    const uint16_t* __restrict__ pair_smem) {
    constexpr int PSTEP = 2 * BITS;
    const uint16_t p0 = pair_smem[moe_bfe_pos<0>(win, idx_bits)];
    const uint16_t p1 = pair_smem[moe_bfe_pos<PSTEP>(win, idx_bits)];
    const uint16_t p2 = pair_smem[moe_bfe_pos<2 * PSTEP>(win, idx_bits)];
    const uint16_t p3 = pair_smem[moe_bfe_pos<3 * PSTEP>(win, idx_bits)];
    int32_t ia = moe_dp4a_s8(moe_pack_u16_pair(p0, p1), x_u2.x, 0);
    ia = moe_dp4a_s8(moe_pack_u16_pair(p2, p3), x_u2.y, ia);
    return ia;
}

__device__ __forceinline__ int32_t moe_b4_state_lut_dot8(
    uint32_t prev_w,
    uint32_t cur_w,
    uint2 x_u2,
    uint32_t b_off,
    uint32_t shift_q6,
    uint32_t shift_q7,
    uint32_t depth_bits,
    const uint8_t* __restrict__ state_smem) {
    const uint32_t win = moe_funnelshift_r(prev_w, cur_w, b_off);
    const uint32_t b0 = static_cast<uint32_t>(state_smem[moe_bfe_pos<0>(win, depth_bits)]);
    const uint32_t b1 = static_cast<uint32_t>(state_smem[moe_bfe_pos<4>(win, depth_bits)]);
    const uint32_t b2 = static_cast<uint32_t>(state_smem[moe_bfe_pos<8>(win, depth_bits)]);
    const uint32_t b3 = static_cast<uint32_t>(state_smem[moe_bfe_pos<12>(win, depth_bits)]);
    int32_t ia = moe_dp4a_s8(moe_pack_u8x4_imad(b0, b1, b2, b3), x_u2.x, 0);

    const uint32_t b4 = static_cast<uint32_t>(state_smem[moe_bfe_pos<16>(win, depth_bits)]);
    const uint32_t b5 = static_cast<uint32_t>(state_smem[moe_bfe_pos<20>(win, depth_bits)]);
    const uint32_t b6 = static_cast<uint32_t>(state_smem[moe_bfe_var(cur_w, shift_q6, depth_bits)]);
    const uint32_t b7 = static_cast<uint32_t>(state_smem[cur_w >> shift_q7]);
    ia = moe_dp4a_s8(moe_pack_u8x4_imad(b4, b5, b6, b7), x_u2.y, ia);
    return ia;
}

// Per-job DP4A trellis GEMV inner loop shared by uniform and single-pass mixed-bit kernels.
template <int SUBSPACE_DIM, int BITS, int LUT_MODE, bool IS_GATE_UP>
__device__ __forceinline__ void moe_gemv_m1_dp4a_run_job(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ w_scales,
    const uint16_t* __restrict__ pair_smem,
    const uint8_t* __restrict__ state_smem,
    const float* __restrict__ sh_lut64,
    float* __restrict__ out_f32,
    int job_idx,
    int slot,
    int top_k,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float w_scale_mul,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    int lane,
    int p_init,
    int p_stride,
    int n_row_blocks) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int LANES_PER_ROW = SUBSPACE_DIM / 8;
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int SUBSPACE_U2 = SUBSPACE_DIM >> 3;

    const int m_bits = trellis_depth - BITS;
    const uint32_t depth_bits = static_cast<uint32_t>(trellis_depth);
    const uint32_t idx_bits = static_cast<uint32_t>(trellis_depth + BITS);
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    int bit_pos0 = lane * (8 * BITS) - m_bits;
    if (bit_pos0 < 0) bit_pos0 += TOTAL_BITS;
    const int w0_idx = bit_pos0 >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const int w2_idx = (w1_idx + 1 < WORDS_PER_TILE) ? (w1_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos0 & 31);
    const int prev_lane = (lane - 1) & 31;
    const uint32_t shift_q6 = 24u - static_cast<uint32_t>(m_bits);
    const uint32_t shift_q7 = 28u - static_cast<uint32_t>(m_bits);

    // 4-tile coalesced indices for BITS == 3 (WORDS_PER_TILE == 24).
    const int t1_0 = 24 + w0_idx;
    const int t1_1 = 24 + w1_idx;
    const int t2_0 = 16 + w0_idx;
    const int t2_1 = 16 + w1_idx;
    const int t3_0 = 8 + w0_idx;
    const int t3_1 = 8 + w1_idx;

    const int rr_lane = lane / LANES_PER_ROW;
    const int x_u2_off = lane & (LANES_PER_ROW - 1);

    const int x_row_idx = IS_GATE_UP ? (job_idx / top_k) : job_idx;
    const uint2* x_row_u2 =
        reinterpret_cast<const uint2*>(x_i8 + static_cast<int64_t>(x_row_idx) * padded_in) +
        x_u2_off;
    const int64_t x_sc_base = static_cast<int64_t>(x_row_idx) * n_groups;

    const uint32_t* __restrict__ slot_packed =
        w_packed + static_cast<int64_t>(slot) * packed_slot_stride;
    const int64_t slot_sc_base = static_cast<int64_t>(slot) * scale_slot_stride;

    for (int p = p_init; p < n_row_blocks; p += p_stride) {
        const int64_t p_tile_base = static_cast<int64_t>(p) * n_groups;
        float acc = 0.0f;
        int g = 0;

        if constexpr (LUT_MODE == 0 && BITS == 2) {
            // 2-tile coalesced 128B load: lanes 0..15 load tile g, lanes 16..31 load tile g+1.
            for (; g + 1 < n_groups; g += 2) {
                const uint32_t* tile_ptr = slot_packed + (p_tile_base + g) * 16;
                if (g + 2 < n_groups && lane == 0) {
                    moe_prefetch_l2(tile_ptr + 32);
                }
                const uint32_t tw = moe_ldg_weight_u32(tile_ptr + lane);
                {
                    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, tw, w0_idx);
                    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, tw, w1_idx);
                    const uint32_t win = moe_funnelshift_r(w0, w1, b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<2>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
                {
                    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, tw, 16 + w0_idx);
                    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, tw, 16 + w1_idx);
                    const uint32_t win = moe_funnelshift_r(w0, w1, b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g + 1) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<2>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g + 1, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g + 1, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
            }
        } else if constexpr (LUT_MODE == 0 && BITS == 3) {
            // 4-tile coalesced 3x128B load (96 words = 3 full warp transactions).
            for (; g + 3 < n_groups; g += 4) {
                const uint32_t* tile_ptr = slot_packed + (p_tile_base + g) * 24;
                if (g + 4 < n_groups && lane == 0) {
                    moe_prefetch_l2(tile_ptr + 96);
                }
                const uint32_t tw0 = moe_ldg_weight_u32(tile_ptr + lane);
                const uint32_t tw1 = moe_ldg_weight_u32(tile_ptr + 32 + lane);
                const uint32_t tw2 = moe_ldg_weight_u32(tile_ptr + 64 + lane);

                // Tile 0: tw0[0..23]
                {
                    const uint32_t win = moe_funnelshift_r(
                        __shfl_sync(0xFFFFFFFFu, tw0, w0_idx),
                        __shfl_sync(0xFFFFFFFFu, tw0, w1_idx),
                        b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<3>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
                // Tile 1: tw0[24..31] + tw1[0..15]
                {
                    const uint32_t a0l = __shfl_sync(0xFFFFFFFFu, tw0, t1_0 & 31);
                    const uint32_t a0h = __shfl_sync(0xFFFFFFFFu, tw1, t1_0 & 31);
                    const uint32_t a1l = __shfl_sync(0xFFFFFFFFu, tw0, t1_1 & 31);
                    const uint32_t a1h = __shfl_sync(0xFFFFFFFFu, tw1, t1_1 & 31);
                    const uint32_t win = moe_funnelshift_r(
                        (t1_0 < 32) ? a0l : a0h,
                        (t1_1 < 32) ? a1l : a1h,
                        b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g + 1) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<3>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g + 1, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g + 1, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
                // Tile 2: tw1[16..31] + tw2[0..7]
                {
                    const uint32_t a0l = __shfl_sync(0xFFFFFFFFu, tw1, t2_0 & 31);
                    const uint32_t a0h = __shfl_sync(0xFFFFFFFFu, tw2, t2_0 & 31);
                    const uint32_t a1l = __shfl_sync(0xFFFFFFFFu, tw1, t2_1 & 31);
                    const uint32_t a1h = __shfl_sync(0xFFFFFFFFu, tw2, t2_1 & 31);
                    const uint32_t win = moe_funnelshift_r(
                        (t2_0 < 32) ? a0l : a0h,
                        (t2_1 < 32) ? a1l : a1h,
                        b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g + 2) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<3>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g + 2, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g + 2, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
                // Tile 3: tw2[8..31]
                {
                    const uint32_t win = moe_funnelshift_r(
                        __shfl_sync(0xFFFFFFFFu, tw2, t3_0),
                        __shfl_sync(0xFFFFFFFFu, tw2, t3_1),
                        b_off);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g + 3) * SUBSPACE_U2);
                    const int32_t ia = moe_pair_lut_dot8<3>(win, xv, idx_bits, pair_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g + 3, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g + 3, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                }
            }
        } else if constexpr (LUT_MODE == 1 && BITS == 4) {
            // 100% warp-coalesced 128B per tile with register double-buffering + L2 prefetch.
            if (n_groups > 0) {
                uint32_t cur_w = moe_ldg_weight_u32(slot_packed + p_tile_base * 32 + lane);
                for (; g < n_groups; ++g) {
                    uint32_t next_w = 0u;
                    if (g + 1 < n_groups) {
                        const uint32_t* next_ptr = slot_packed + (p_tile_base + g + 1) * 32;
                        next_w = moe_ldg_weight_u32(next_ptr + lane);
                        if (g + 2 < n_groups && lane == 0) {
                            moe_prefetch_l2(next_ptr + 32);
                        }
                    }
                    const uint32_t prev_w = __shfl_sync(0xFFFFFFFFu, cur_w, prev_lane);
                    const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g) * SUBSPACE_U2);
                    const int32_t ia = moe_b4_state_lut_dot8(
                        prev_w, cur_w, xv, b_off, shift_q6, shift_q7, depth_bits, state_smem);
                    const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g, w_sc_f16);
                    const float xs = moe_load_act_scale(x_scales, x_sc_base + g, x_sc_f16);
                    acc = fmaf(static_cast<float>(ia), (ws * w_scale_mul) * xs, acc);
                    cur_w = next_w;
                }
            }
        }

        // Remainder tiles (and general LUT_MODE == 1 for BITS in {2,3}, LUT_MODE == 2).
        for (; g < n_groups; ++g) {
            const uint32_t* tile_ptr = slot_packed + (p_tile_base + g) * WORDS_PER_TILE;
            if (g + 1 < n_groups && lane == 0) {
                moe_prefetch_l2(tile_ptr + WORDS_PER_TILE);
            }
            const uint32_t tw =
                (lane < WORDS_PER_TILE) ? moe_ldg_weight_u32(tile_ptr + lane) : 0u;
            const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, tw, w0_idx);
            const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, tw, w1_idx);
            const uint32_t win_lo = moe_funnelshift_r(w0, w1, b_off);
            const uint2 xv = moe_load_act_u2(x_row_u2 + static_cast<int64_t>(g) * SUBSPACE_U2);
            const float ws = moe_load_scale(w_scales, slot_sc_base + p_tile_base + g, w_sc_f16);
            const float xs = moe_load_act_scale(x_scales, x_sc_base + g, x_sc_f16);
            const float eff_scale = (ws * w_scale_mul) * xs;

            if constexpr (LUT_MODE == 0) {
                const int32_t ia = moe_pair_lut_dot8<BITS>(win_lo, xv, idx_bits, pair_smem);
                acc = fmaf(static_cast<float>(ia), eff_scale, acc);
            } else if constexpr (LUT_MODE == 1) {
                constexpr bool NEED_HI = (BITS == 3);
                uint32_t win2 = 0u;
                if constexpr (NEED_HI) {
                    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, tw, w2_idx);
                    const uint32_t win_hi = moe_funnelshift_r(w1, w2, b_off);
                    win2 = moe_funnelshift_r(win_lo, win_hi, 4u * BITS);
                }
                const uint32_t b0 = static_cast<uint32_t>(state_smem[win_lo & u_mask]);
                const uint32_t b1 = static_cast<uint32_t>(state_smem[(win_lo >> BITS) & u_mask]);
                const uint32_t b2 = static_cast<uint32_t>(state_smem[(win_lo >> (2 * BITS)) & u_mask]);
                const uint32_t b3 = static_cast<uint32_t>(state_smem[(win_lo >> (3 * BITS)) & u_mask]);
                int32_t ia = moe_dp4a_s8(moe_pack_u8x4_imad(b0, b1, b2, b3), xv.x, 0);

                const uint32_t hi_src = NEED_HI ? win2 : (win_lo >> (4 * BITS));
                const uint32_t b4 = static_cast<uint32_t>(state_smem[hi_src & u_mask]);
                const uint32_t b5 = static_cast<uint32_t>(state_smem[(hi_src >> BITS) & u_mask]);
                const uint32_t b6 = static_cast<uint32_t>(state_smem[(hi_src >> (2 * BITS)) & u_mask]);
                const uint32_t b7 = static_cast<uint32_t>(state_smem[(hi_src >> (3 * BITS)) & u_mask]);
                ia = moe_dp4a_s8(moe_pack_u8x4_imad(b4, b5, b6, b7), xv.y, ia);
                acc = fmaf(static_cast<float>(ia), eff_scale, acc);
            } else {
                constexpr bool NEED_HI = (BITS >= 3);
                uint32_t win2 = 0u;
                if constexpr (NEED_HI) {
                    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, tw, w2_idx);
                    const uint32_t win_hi = moe_funnelshift_r(w1, w2, b_off);
                    win2 = moe_funnelshift_r(win_lo, win_hi, 4u * BITS);
                }
                float dot_f = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qi = (win_lo >> (i * BITS)) & u_mask;
                    const float wv = is_ih4
                        ? moe_decode_ih4_dp4a(qi, ih4_mult)
                        : moe_decode_cptc_lut64(qi, a0, a1, sh_lut64);
                    const float xf = static_cast<float>(
                        static_cast<int8_t>((xv.x >> (i * 8)) & 0xFFu));
                    dot_f = fmaf(xf, wv, dot_f);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qi = NEED_HI
                        ? ((win2 >> (i * BITS)) & u_mask)
                        : ((win_lo >> ((i + 4) * BITS)) & u_mask);
                    const float wv = is_ih4
                        ? moe_decode_ih4_dp4a(qi, ih4_mult)
                        : moe_decode_cptc_lut64(qi, a0, a1, sh_lut64);
                    const float xf = static_cast<float>(
                        static_cast<int8_t>((xv.y >> (i * 8)) & 0xFFu));
                    dot_f = fmaf(xf, wv, dot_f);
                }
                acc = fmaf(dot_f, eff_scale, acc);
            }
        }

        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off >= 1; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }

        if ((lane & (LANES_PER_ROW - 1)) == 0) {
            const int out_row = p * TILE_ROWS + rr_lane;
            if (out_row < out_features) {
                out_f32[static_cast<int64_t>(job_idx) * out_features + out_row] = acc;
            }
        }
    }
}

// LUT_MODE:
//   0 = Pair-LUT uint16_t in dynamic SMEM (BITS in {2,3}, L <= 10)
//   1 = State-LUT uint8_t in dynamic SMEM (BITS == 4 && L <= 12, or BITS in {2,3} && L in {11,12})
//   2 = lut64[64] in static SMEM (L >= 13)
template <int SUBSPACE_DIM, int BITS, int LUT_MODE, bool IS_GATE_UP, bool FILTER_BITS>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
moe_gemv_m1_dp4a_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const int8_t* __restrict__ slot_bits,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ w_scales,
    const float* __restrict__ lut_f32,
    const uint16_t* __restrict__ pair_lut_gmem,
    const uint8_t* __restrict__ state_lut_gmem,
    float* __restrict__ out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;

    extern __shared__ uint32_t dyn_smem_u32[];
    __shared__ float sh_lut64[64];

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float w_scale_mul = (LUT_MODE == 2)
        ? (is_ih4 ? lut0_val : 1.0f)
        : (is_ih4 ? ((510.0f / 127.0f) * lut0_val) : (max_abs * (1.0f / 127.0f)));

    uint16_t* pair_smem = reinterpret_cast<uint16_t*>(dyn_smem_u32);
    uint8_t* state_smem = reinterpret_cast<uint8_t*>(dyn_smem_u32);

    if constexpr (LUT_MODE == 0) {
        const int n_pairs_u4 = (1 << (trellis_depth + BITS)) >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(pair_lut_gmem);
        uint4* dst_u4 = reinterpret_cast<uint4*>(pair_smem);
        for (int i = tid; i < n_pairs_u4; i += MOE_BLOCK_THREADS) {
            dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states_u4 = (1 << trellis_depth) >> 4;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(state_lut_gmem);
        uint4* dst_u4 = reinterpret_cast<uint4*>(state_smem);
        for (int i = tid; i < n_states_u4; i += MOE_BLOCK_THREADS) {
            dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
        }
    } else {
        if (!is_ih4 && tid < 64) {
            sh_lut64[tid] = lut_f32[tid];
        }
    }
    __syncthreads();

    moe_pdl_wait_dependents();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int p_init = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + warp_id;
    const int p_stride = static_cast<int>(gridDim.x) * MOE_WARPS_PER_BLOCK;

    for (int job_idx = static_cast<int>(blockIdx.y);
         job_idx < total_jobs;
         job_idx += static_cast<int>(gridDim.y)) {
        const int eid = static_cast<int>(topk_ids[job_idx]);
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        int slot_b = default_bits;
        const int slot = moe_decode_slot_and_bits(
            slot_table[eid], slot_bits, default_bits, n_hot_slots, slot_b);
        if (slot < 0) {
            continue;
        }
        if constexpr (FILTER_BITS) {
            if (slot_b != BITS) {
                continue;
            }
        }
        moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, BITS, LUT_MODE, IS_GATE_UP>(
            x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
            job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
            a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
    }
    moe_pdl_trigger_launch_completion();
}

// Single-pass mixed-bit M=1 DP4A MoE kernel: each CTA inspects its uniform expert
// slot bitwidth (2, 3, or 4) and branches directly to the matching DP4A inner loop,
// cutting 3 sequential FILTER_BITS launches per projection down to 1 launch.
// MIXED_LUT_REGIME:
//   0 = L <= 10 (Pair-LUT for BITS 2/3, State-LUT for BITS 4, loaded per-CTA on demand)
//   1 = L in {11, 12} (State-LUT uint8_t in dynamic SMEM for all BITS)
//   2 = L >= 13 (lut64[64] in static SMEM for all BITS)
template <int SUBSPACE_DIM, int MIXED_LUT_REGIME, bool IS_GATE_UP>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
moe_gemv_m1_dp4a_mixed_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const int8_t* __restrict__ slot_bits,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ w_scales,
    const float* __restrict__ lut_f32,
    const uint16_t* __restrict__ pair_lut_b2_gmem,
    const uint16_t* __restrict__ pair_lut_b3_gmem,
    const uint8_t* __restrict__ state_lut_gmem,
    float* __restrict__ out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;

    extern __shared__ uint32_t dyn_smem_u32[];
    __shared__ float sh_lut64[64];

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float w_scale_mul = (MIXED_LUT_REGIME == 2)
        ? (is_ih4 ? lut0_val : 1.0f)
        : (is_ih4 ? ((510.0f / 127.0f) * lut0_val) : (max_abs * (1.0f / 127.0f)));

    uint16_t* pair_smem = reinterpret_cast<uint16_t*>(dyn_smem_u32);
    uint8_t* state_smem = reinterpret_cast<uint8_t*>(dyn_smem_u32);

    if constexpr (MIXED_LUT_REGIME == 1) {
        const int n_states_u4 = (1 << trellis_depth) >> 4;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(state_lut_gmem);
        uint4* dst_u4 = reinterpret_cast<uint4*>(state_smem);
        for (int i = tid; i < n_states_u4; i += MOE_BLOCK_THREADS) {
            dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
        }
        __syncthreads();
    } else if constexpr (MIXED_LUT_REGIME == 2) {
        if (!is_ih4 && tid < 64) {
            sh_lut64[tid] = lut_f32[tid];
        }
        __syncthreads();
    }

    moe_pdl_wait_dependents();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int p_init = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + warp_id;
    const int p_stride = static_cast<int>(gridDim.x) * MOE_WARPS_PER_BLOCK;

    int loaded_lut_kind = -1;

    for (int job_idx = static_cast<int>(blockIdx.y);
         job_idx < total_jobs;
         job_idx += static_cast<int>(gridDim.y)) {
        const int eid = static_cast<int>(topk_ids[job_idx]);
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        int slot_b = default_bits;
        const int slot = moe_decode_slot_and_bits(
            slot_table[eid], slot_bits, default_bits, n_hot_slots, slot_b);
        if (slot < 0) {
            continue;
        }

        if (slot_b == 2) {
            if constexpr (MIXED_LUT_REGIME == 0) {
                if (loaded_lut_kind != 2) {
                    if (loaded_lut_kind != -1) {
                        __syncthreads();
                    }
                    const int n_pairs_u4 = (1 << (trellis_depth + 2)) >> 3;
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(pair_lut_b2_gmem);
                    uint4* dst_u4 = reinterpret_cast<uint4*>(pair_smem);
                    for (int i = tid; i < n_pairs_u4; i += MOE_BLOCK_THREADS) {
                        dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
                    }
                    __syncthreads();
                    loaded_lut_kind = 2;
                }
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 2, 0, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else if constexpr (MIXED_LUT_REGIME == 1) {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 2, 1, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 2, 2, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            }
        } else if (slot_b == 3) {
            if constexpr (MIXED_LUT_REGIME == 0) {
                if (loaded_lut_kind != 3) {
                    if (loaded_lut_kind != -1) {
                        __syncthreads();
                    }
                    const int n_pairs_u4 = (1 << (trellis_depth + 3)) >> 3;
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(pair_lut_b3_gmem);
                    uint4* dst_u4 = reinterpret_cast<uint4*>(pair_smem);
                    for (int i = tid; i < n_pairs_u4; i += MOE_BLOCK_THREADS) {
                        dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
                    }
                    __syncthreads();
                    loaded_lut_kind = 3;
                }
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 3, 0, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else if constexpr (MIXED_LUT_REGIME == 1) {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 3, 1, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 3, 2, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            }
        } else if (slot_b == 4) {
            if constexpr (MIXED_LUT_REGIME == 0) {
                if (loaded_lut_kind != 4) {
                    if (loaded_lut_kind != -1) {
                        __syncthreads();
                    }
                    const int n_states_u4 = (1 << trellis_depth) >> 4;
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(state_lut_gmem);
                    uint4* dst_u4 = reinterpret_cast<uint4*>(state_smem);
                    for (int i = tid; i < n_states_u4; i += MOE_BLOCK_THREADS) {
                        dst_u4[i] = moe_ldg_nc_u4(src_u4 + i);
                    }
                    __syncthreads();
                    loaded_lut_kind = 4;
                }
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 4, 1, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else if constexpr (MIXED_LUT_REGIME == 1) {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 4, 1, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            } else {
                moe_gemv_m1_dp4a_run_job<SUBSPACE_DIM, 4, 2, IS_GATE_UP>(
                    x_i8, x_scales, w_packed, w_scales, pair_smem, state_smem, sh_lut64, out_f32,
                    job_idx, slot, top_k, out_features, padded_in, n_groups, trellis_depth,
                    a0, a1, ih4_mult, is_ih4, w_scale_mul, packed_slot_stride, scale_slot_stride,
                    x_sc_f16, w_sc_f16, lane, p_init, p_stride, n_row_blocks);
            }
        }
    }
    moe_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// M >= 2: Expert-Centric Grouped T2TC (IMMA m16n8k32 / DP4A) MoE kernel
// Streams each unique active expert's packed trellis weights ONCE across up
// to 16 routed tokens via warp-coalesced SMEM weight staging.
// ---------------------------------------------------------------------------

template <int LUT_MODE>
struct MoeT2tcLutStorage;

template <>
struct MoeT2tcLutStorage<0> {
    uint8_t state_i8[1024];  // 1 KB SMEM for L <= 10
};

template <>
struct MoeT2tcLutStorage<1> {
    uint8_t pad[4];          // Dynamic SMEM uint8_t[2048/4096] for L = 11..12
};

template <>
struct MoeT2tcLutStorage<2> {
    float lut64[64];         // 256 B SMEM for L = 13..16
};

template <int LUT_MODE>
__device__ __forceinline__ uint32_t moe_t2tc_state_to_u8(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const MoeT2tcLutStorage<LUT_MODE>& lut_smem,
    const uint8_t* __restrict__ dyn_lut_u8) {
    if constexpr (LUT_MODE == 0) {
        return static_cast<uint32_t>(lut_smem.state_i8[q]);
    } else if constexpr (LUT_MODE == 1) {
        return static_cast<uint32_t>(dyn_lut_u8[q]);
    } else {
        const float val = is_ih4
            ? moe_decode_ih4_dp4a(q, ih4_mult)
            : moe_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
        int qi = static_cast<int>(rintf(val * inv_w));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ uint32_t moe_t2tc_extract_quad_smem(
    const uint32_t* __restrict__ sh_tile,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const MoeT2tcLutStorage<LUT_MODE>& lut_smem,
    const uint8_t* __restrict__ dyn_lut_u8) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w0_idx = bit_pos >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31);

    // For BITS in {2,3,4} and L <= 16: 3*BITS + L <= 28 <= 32, so all 4 states fit in win.
    const uint32_t win = moe_funnelshift_r(sh_tile[w0_idx], sh_tile[w1_idx], b_off);
    const uint32_t q0 = win & u_mask;
    const uint32_t q1 = (win >> BITS) & u_mask;
    const uint32_t q2 = (win >> (2 * BITS)) & u_mask;
    const uint32_t q3 = (win >> (3 * BITS)) & u_mask;

    const uint32_t b0 = moe_t2tc_state_to_u8<LUT_MODE>(
        q0, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b1 = moe_t2tc_state_to_u8<LUT_MODE>(
        q1, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b2 = moe_t2tc_state_to_u8<LUT_MODE>(
        q2, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    const uint32_t b3 = moe_t2tc_state_to_u8<LUT_MODE>(
        q3, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem, dyn_lut_u8);
    return moe_pack_u8x4_imad(b0, b1, b2, b3);
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE, bool IS_GATE_UP, bool FILTER_BITS>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_expert_proj_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const int8_t* __restrict__ slot_bits,
    const int32_t* __restrict__ sorted_job_ids,
    const int32_t* __restrict__ slot_offsets,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ num_active_slots,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ w_scales,
    const float* __restrict__ lut_f32,
    float* __restrict__ out_f32,
    int top_k,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;          // 2 for 128, 4 for 64
    constexpr int TILES_PER_WARP = 16 / TILE_ROWS;         // 8 for 128, 4 for 64
    constexpr int WORDS_PER_TILE = 8 * BITS;               // 16, 24, 32
    constexpr int M_TILE = 16;
    constexpr int SUBSPACE_U32 = SUBSPACE_DIM >> 2;        // 32 for 128, 16 for 64
    constexpr int SH_X_STRIDE_U32 = SUBSPACE_U32 + 2;

    moe_pdl_wait_dependents();

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= num_active_slots[0]) {
        return;
    }
    const int slot = static_cast<int>(active_slots[act_idx]);
    const int j_start = static_cast<int>(slot_offsets[slot]);
    const int j_end = static_cast<int>(slot_offsets[slot + 1]);
    const int m_e = j_end - j_start;
    if (m_e <= 0) {
        return;
    }

    if constexpr (FILTER_BITS) {
        const int first_job = static_cast<int>(sorted_job_ids[j_start]);
        const int first_eid = static_cast<int>(topk_ids[first_job]);
        int slot_b = default_bits;
        moe_decode_slot_and_bits(
            slot_table[first_eid], slot_bits, default_bits, n_hot_slots, slot_b);
        if (slot_b != BITS) {
            return;
        }
    }

    __shared__ uint32_t sh_x[M_TILE * SH_X_STRIDE_U32];
    __shared__ float sh_xsc[M_TILE];
    __shared__ int32_t sh_job_ids[M_TILE];
    __shared__ uint32_t sh_w[MOE_WARPS_PER_BLOCK * TILES_PER_WARP * WORDS_PER_TILE];
    __shared__ MoeT2tcLutStorage<LUT_MODE> lut_smem;
    extern __shared__ uint8_t dyn_lut_u8[];

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs * (1.0f / 127.0f));

    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += MOE_BLOCK_THREADS) {
            const float val = is_ih4
                ? moe_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : moe_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            lut_smem.state_i8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else if constexpr (LUT_MODE == 1) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += MOE_BLOCK_THREADS) {
            const float val = is_ih4
                ? moe_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : moe_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            dyn_lut_u8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        if (!is_ih4 && tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
    __syncthreads();

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const int r_lo = row_base + group_id;
    const int r_hi = row_base + group_id + 8;
    const int t_lo = group_id / TILE_ROWS;
    const int t_hi = (group_id + 8) / TILE_ROWS;
    const int rr_lo = group_id - t_lo * TILE_ROWS;
    const int rr_hi = (group_id + 8) - t_hi * TILE_ROWS;
    const int p_lo = (p_base + t_lo < n_row_blocks) ? (p_base + t_lo) : (n_row_blocks - 1);
    const int p_hi = (p_base + t_hi < n_row_blocks) ? (p_base + t_hi) : (n_row_blocks - 1);

    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    const uint32_t* __restrict__ slot_packed =
        w_packed + static_cast<int64_t>(slot) * packed_slot_stride;
    const int64_t slot_sc_base = static_cast<int64_t>(slot) * scale_slot_stride;
    uint32_t* sh_w_warp = sh_w + w * (TILES_PER_WARP * WORDS_PER_TILE);

    for (int m_chunk = 0; m_chunk < m_e; m_chunk += M_TILE) {
        const int rem = m_e - m_chunk;
        const int m_cnt = (rem < M_TILE) ? rem : M_TILE;
        const bool has_hi_tile = (m_cnt > 8);
        const int active_rows = has_hi_tile ? 16 : 8;

        if (tid < M_TILE) {
            sh_job_ids[tid] = (tid < m_cnt) ? sorted_job_ids[j_start + m_chunk + tid] : -1;
        }
        __syncthreads();

        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            const int g_col = g * SUBSPACE_DIM;
            const int total_u32 = active_rows * SUBSPACE_U32;
            for (int idx = tid; idx < total_u32; idx += MOE_BLOCK_THREADS) {
                const int n = idx / SUBSPACE_U32;
                const int c = idx - n * SUBSPACE_U32;
                uint32_t val = 0u;
                if (n < m_cnt) {
                    const int job_id = static_cast<int>(sh_job_ids[n]);
                    const int x_row_idx = IS_GATE_UP ? (job_id / top_k) : job_id;
                    const int8_t* row_ptr =
                        x_i8 + static_cast<int64_t>(x_row_idx) * padded_in + g_col + c * 4;
                    val = *reinterpret_cast<const uint32_t*>(row_ptr);
                }
                sh_x[n * SH_X_STRIDE_U32 + c] = val;
            }
            if (tid < active_rows) {
                float xsc_v = 0.0f;
                if (tid < m_cnt) {
                    const int job_id = static_cast<int>(sh_job_ids[tid]);
                    const int x_row_idx = IS_GATE_UP ? (job_id / top_k) : job_id;
                    xsc_v = moe_load_act_scale(
                        x_scales, static_cast<int64_t>(x_row_idx) * n_groups + g, x_sc_f16);
                }
                sh_xsc[tid] = xsc_v;
            }
            __syncthreads();

            if (warp_active) {
                // Warp-coalesced weight load for this warp's TILES_PER_WARP tiles into SMEM.
                if constexpr (BITS == 2) {
                    // TILES_PER_WARP is 8 (SD=128) or 4 (SD=64), always even.
                    const int half_t = lane >> 4;
                    const int w_in = lane & 15;
                    #pragma unroll
                    for (int t = 0; t < TILES_PER_WARP; t += 2) {
                        const int t_use = t + half_t;
                        const int p_t =
                            (p_base + t_use < n_row_blocks) ? (p_base + t_use) : (n_row_blocks - 1);
                        const uint32_t* tptr =
                            slot_packed + (static_cast<int64_t>(p_t) * n_groups + g) * 16;
                        sh_w_warp[t_use * 16 + w_in] = moe_ldg_weight_u32(tptr + w_in);
                    }
                } else if constexpr (BITS == 3) {
                    #pragma unroll
                    for (int t = 0; t < TILES_PER_WARP; ++t) {
                        const int p_t =
                            (p_base + t < n_row_blocks) ? (p_base + t) : (n_row_blocks - 1);
                        const uint32_t* tptr =
                            slot_packed + (static_cast<int64_t>(p_t) * n_groups + g) * 24;
                        if (lane < 24) {
                            sh_w_warp[t * 24 + lane] = moe_ldg_weight_u32(tptr + lane);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < TILES_PER_WARP; ++t) {
                        const int p_t =
                            (p_base + t < n_row_blocks) ? (p_base + t) : (n_row_blocks - 1);
                        const uint32_t* tptr =
                            slot_packed + (static_cast<int64_t>(p_t) * n_groups + g) * 32;
                        sh_w_warp[t * 32 + lane] = moe_ldg_weight_u32(tptr + lane);
                    }
                }
                if (g + 1 < n_groups && lane < TILES_PER_WARP) {
                    const int p_t =
                        (p_base + lane < n_row_blocks) ? (p_base + lane) : (n_row_blocks - 1);
                    moe_prefetch_l2(
                        slot_packed + (static_cast<int64_t>(p_t) * n_groups + g + 1) * WORDS_PER_TILE);
                }
                __syncwarp();

                const uint32_t* sh_tile_lo = sh_w_warp + t_lo * WORDS_PER_TILE;
                const uint32_t* sh_tile_hi = sh_w_warp + t_hi * WORDS_PER_TILE;

                int32_t tmp0_0 = 0, tmp0_1 = 0, tmp0_2 = 0, tmp0_3 = 0;
                int32_t tmp1_0 = 0, tmp1_1 = 0, tmp1_2 = 0, tmp1_3 = 0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 32) {
                    const int k0 = k_step + 4 * tid_in_grp;
                    const int k16 = k0 + 16;

                    const uint32_t a0_r = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_lo, rr_lo, k0, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);
                    const uint32_t a1_r = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_hi, rr_hi, k0, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);
                    const uint32_t a2_r = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_lo, rr_lo, k16, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);
                    const uint32_t a3_r = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_hi, rr_hi, k16, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);

                    {
                        const uint32_t* sh_x_row0 = sh_x + group_id * SH_X_STRIDE_U32;
                        const uint32_t b0_r = sh_x_row0[k0 >> 2];
                        const uint32_t b1_r = sh_x_row0[k16 >> 2];
                        moe_mma_m16n8k32_s8(
                            tmp0_0, tmp0_1, tmp0_2, tmp0_3,
                            a0_r, a1_r, a2_r, a3_r,
                            b0_r, b1_r,
                            tmp0_0, tmp0_1, tmp0_2, tmp0_3);
                    }
                    if (has_hi_tile) {
                        const uint32_t* sh_x_row1 = sh_x + (8 + group_id) * SH_X_STRIDE_U32;
                        const uint32_t b0_r = sh_x_row1[k0 >> 2];
                        const uint32_t b1_r = sh_x_row1[k16 >> 2];
                        moe_mma_m16n8k32_s8(
                            tmp1_0, tmp1_1, tmp1_2, tmp1_3,
                            a0_r, a1_r, a2_r, a3_r,
                            b0_r, b1_r,
                            tmp1_0, tmp1_1, tmp1_2, tmp1_3);
                    }
                }
#else
                #pragma unroll
                for (int k = 0; k < SUBSPACE_DIM; k += 4) {
                    const uint32_t w_lo = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_lo, rr_lo, k, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);
                    const uint32_t w_hi = moe_t2tc_extract_quad_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                        sh_tile_hi, rr_hi, k, m_bits, u_mask, a0, a1, ih4_mult,
                        is_ih4, inv_w, lut_smem, dyn_lut_u8);
                    const int n0_a = 2 * tid_in_grp;
                    const uint32_t x0_a = sh_x[n0_a * SH_X_STRIDE_U32 + (k >> 2)];
                    const uint32_t x1_a = sh_x[(n0_a + 1) * SH_X_STRIDE_U32 + (k >> 2)];
                    tmp0_0 = moe_dp4a_s8(w_lo, x0_a, tmp0_0);
                    tmp0_1 = moe_dp4a_s8(w_lo, x1_a, tmp0_1);
                    tmp0_2 = moe_dp4a_s8(w_hi, x0_a, tmp0_2);
                    tmp0_3 = moe_dp4a_s8(w_hi, x1_a, tmp0_3);
                    if (has_hi_tile) {
                        const int n0_b = 8 + 2 * tid_in_grp;
                        const uint32_t x0_b = sh_x[n0_b * SH_X_STRIDE_U32 + (k >> 2)];
                        const uint32_t x1_b = sh_x[(n0_b + 1) * SH_X_STRIDE_U32 + (k >> 2)];
                        tmp1_0 = moe_dp4a_s8(w_lo, x0_b, tmp1_0);
                        tmp1_1 = moe_dp4a_s8(w_lo, x1_b, tmp1_1);
                        tmp1_2 = moe_dp4a_s8(w_hi, x0_b, tmp1_2);
                        tmp1_3 = moe_dp4a_s8(w_hi, x1_b, tmp1_3);
                    }
                }
#endif

                const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g;
                const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g;
                const float s_lo = (r_lo < out_features)
                    ? (moe_load_scale(w_scales, slot_sc_base + tile_idx_lo, w_sc_f16) * w_code_scale)
                    : 0.0f;
                const float s_hi = (r_hi < out_features)
                    ? (moe_load_scale(w_scales, slot_sc_base + tile_idx_hi, w_sc_f16) * w_code_scale)
                    : 0.0f;

                {
                    const int n0 = 2 * tid_in_grp;
                    const float xs0 = sh_xsc[n0];
                    const float xs1 = sh_xsc[n0 + 1];
                    acc0_0 = fmaf(static_cast<float>(tmp0_0), s_lo * xs0, acc0_0);
                    acc0_1 = fmaf(static_cast<float>(tmp0_1), s_lo * xs1, acc0_1);
                    acc0_2 = fmaf(static_cast<float>(tmp0_2), s_hi * xs0, acc0_2);
                    acc0_3 = fmaf(static_cast<float>(tmp0_3), s_hi * xs1, acc0_3);
                }
                if (has_hi_tile) {
                    const int n0 = 8 + 2 * tid_in_grp;
                    const float xs0 = sh_xsc[n0];
                    const float xs1 = sh_xsc[n0 + 1];
                    acc1_0 = fmaf(static_cast<float>(tmp1_0), s_lo * xs0, acc1_0);
                    acc1_1 = fmaf(static_cast<float>(tmp1_1), s_lo * xs1, acc1_1);
                    acc1_2 = fmaf(static_cast<float>(tmp1_2), s_hi * xs0, acc1_2);
                    acc1_3 = fmaf(static_cast<float>(tmp1_3), s_hi * xs1, acc1_3);
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            const int64_t out_stride = static_cast<int64_t>(out_features);
            {
                const int n0 = 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (n0 < m_cnt) {
                    const int64_t j0 = static_cast<int64_t>(sh_job_ids[n0]);
                    if (r_lo < out_features) out_f32[j0 * out_stride + r_lo] = acc0_0;
                    if (r_hi < out_features) out_f32[j0 * out_stride + r_hi] = acc0_2;
                }
                if (n1 < m_cnt) {
                    const int64_t j1 = static_cast<int64_t>(sh_job_ids[n1]);
                    if (r_lo < out_features) out_f32[j1 * out_stride + r_lo] = acc0_1;
                    if (r_hi < out_features) out_f32[j1 * out_stride + r_hi] = acc0_3;
                }
            }
            if (has_hi_tile) {
                const int n0 = 8 + 2 * tid_in_grp;
                const int n1 = n0 + 1;
                if (n0 < m_cnt) {
                    const int64_t j0 = static_cast<int64_t>(sh_job_ids[n0]);
                    if (r_lo < out_features) out_f32[j0 * out_stride + r_lo] = acc1_0;
                    if (r_hi < out_features) out_f32[j0 * out_stride + r_hi] = acc1_2;
                }
                if (n1 < m_cnt) {
                    const int64_t j1 = static_cast<int64_t>(sh_job_ids[n1]);
                    if (r_lo < out_features) out_f32[j1 * out_stride + r_lo] = acc1_1;
                    if (r_hi < out_features) out_f32[j1 * out_stride + r_hi] = acc1_3;
                }
            }
        }
        __syncthreads();
    }
    moe_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// Stage 2: Fused activation (SiLU / GeLU_tanh / SiTU) + down_signs + FWHT + INT8
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int ACT_KIND>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_act_fwht_i8_kernel(
    const float* __restrict__ mid_gu,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    const int8_t* __restrict__ down_signs_in,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_sc,
    int total_jobs,
    int num_experts,
    int n_hot_slots,
    int inter_size,
    int padded_ff,
    int n_groups_ff,
    float gate_cap,
    float up_cap,
    bool signs_per_slot) {
    moe_pdl_wait_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int g_init = static_cast<int>(blockIdx.x) * MOE_WARPS_PER_BLOCK + warp_id;
    const int g_stride = static_cast<int>(gridDim.x) * MOE_WARPS_PER_BLOCK;

    for (int job_idx = static_cast<int>(blockIdx.y);
         job_idx < total_jobs;
         job_idx += static_cast<int>(gridDim.y)) {
        const int eid = static_cast<int>(topk_ids[job_idx]);
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        const int32_t raw_s = slot_table[eid];
        if (raw_s < 0) {
            continue;
        }
        const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
        if (slot >= n_hot_slots) {
            continue;
        }

        const float* __restrict__ row_gate =
            mid_gu + static_cast<int64_t>(job_idx) * (2 * inter_size);
        const float* __restrict__ row_up = row_gate + inter_size;
        const int8_t* __restrict__ signs =
            down_signs_in + (signs_per_slot ? (static_cast<int64_t>(slot) * padded_ff) : 0);

        for (int g = g_init; g < n_groups_ff; g += g_stride) {
            const int group_col = g * SUBSPACE_DIM;
            const int64_t out_off = static_cast<int64_t>(job_idx) * padded_ff + group_col;
            const int64_t sc_off = static_cast<int64_t>(job_idx) * n_groups_ff + g;

            if constexpr (SUBSPACE_DIM == 64) {
                const int c0 = group_col + lane * 2;
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (c0 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0], row_up[c0], gate_cap, up_cap);
                    v0 = av * static_cast<float>(signs[c0]);
                }
                if (c0 + 1 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0 + 1], row_up[c0 + 1], gate_cap, up_cap);
                    v1 = av * static_cast<float>(signs[c0 + 1]);
                }
                moe_fwht_64(v0, v1, lane);

                float amax = fmaxf(fabsf(v0), fabsf(v1));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mid_sc[sc_off] = sc;
                }
                mid_i8[out_off + lane * 2 + 0] = moe_quant_i8(v0, inv);
                mid_i8[out_off + lane * 2 + 1] = moe_quant_i8(v1, inv);
            } else {
                const int c0 = group_col + lane * 4;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (c0 + 0 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0 + 0], row_up[c0 + 0], gate_cap, up_cap);
                    v0 = av * static_cast<float>(signs[c0 + 0]);
                }
                if (c0 + 1 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0 + 1], row_up[c0 + 1], gate_cap, up_cap);
                    v1 = av * static_cast<float>(signs[c0 + 1]);
                }
                if (c0 + 2 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0 + 2], row_up[c0 + 2], gate_cap, up_cap);
                    v2 = av * static_cast<float>(signs[c0 + 2]);
                }
                if (c0 + 3 < inter_size) {
                    const float av = moe_apply_act_mul<ACT_KIND>(
                        row_gate[c0 + 3], row_up[c0 + 3], gate_cap, up_cap);
                    v3 = av * static_cast<float>(signs[c0 + 3]);
                }
                moe_fwht_128(v0, v1, v2, v3, lane);

                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                }
                const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mid_sc[sc_off] = sc;
                }
                mid_i8[out_off + lane * 4 + 0] = moe_quant_i8(v0, inv);
                mid_i8[out_off + lane * 4 + 1] = moe_quant_i8(v1, inv);
                mid_i8[out_off + lane * 4 + 2] = moe_quant_i8(v2, inv);
                mid_i8[out_off + lane * 4 + 3] = moe_quant_i8(v3, inv);
            }
        }
    }
    moe_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// Stage 4: Deterministic PSR or fast slot-order weighted reduction
// ---------------------------------------------------------------------------

template <bool DETERMINISTIC_PSR>
__global__ void __launch_bounds__(MOE_BLOCK_THREADS, 4)
grouped_moe_psr_reduce_kernel(
    const float* __restrict__ job_out,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ slot_table,
    void* __restrict__ y_out,
    int batch_m,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int hidden_size,
    int out_dtype_code) {
    moe_pdl_wait_dependents();

    const int h = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (h >= hidden_size) {
        return;
    }

    for (int m = static_cast<int>(blockIdx.y);
         m < batch_m;
         m += static_cast<int>(gridDim.y)) {
        const int64_t row_base = static_cast<int64_t>(m) * top_k;
        float acc = 0.0f;

        if constexpr (DETERMINISTIC_PSR) {
            int prev_eid = -1;
            int prev_k = -1;
            for (int step = 0; step < top_k; ++step) {
                int best_eid = INT_MAX;
                int best_k = -1;
                for (int k = 0; k < top_k; ++k) {
                    const int eid = static_cast<int>(topk_ids[row_base + k]);
                    if (eid < 0 || eid >= num_experts) {
                        continue;
                    }
                    const int32_t raw_s = slot_table[eid];
                    if (raw_s < 0) {
                        continue;
                    }
                    const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
                    if (slot >= n_hot_slots) {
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
                const float v = job_out[(row_base + best_k) * hidden_size + h];
                acc += w * v;
                prev_eid = best_eid;
                prev_k = best_k;
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                const int eid = static_cast<int>(topk_ids[row_base + k]);
                if (eid < 0 || eid >= num_experts) {
                    continue;
                }
                const int32_t raw_s = slot_table[eid];
                if (raw_s < 0) {
                    continue;
                }
                const int slot = static_cast<int>(raw_s & MOE_SLOT_MASK);
                if (slot >= n_hot_slots) {
                    continue;
                }
                const float w = topk_weights[row_base + k];
                const float v = job_out[(row_base + k) * hidden_size + h];
                acc += w * v;
            }
        }

        moe_store_typed(y_out, static_cast<int64_t>(m) * hidden_size + h, acc, out_dtype_code);
    }
    moe_pdl_trigger_launch_completion();
}

// ---------------------------------------------------------------------------
// Host dispatch helpers
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int BITS, bool IS_GATE_UP, bool FILTER_BITS>
static void dispatch_m1_dp4a_one(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* slot_bits,
    const uint32_t* w_packed,
    const void* w_scales,
    const torch::Tensor& lut_c,
    float* out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    bool use_pdl,
    cudaStream_t stream) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int grid_x = (n_row_blocks + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK;
    const int grid_y = (total_jobs < 65535) ? total_jobs : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const dim3 block(MOE_BLOCK_THREADS);
    const float* lut_ptr = lut_c.data_ptr<float>();

    if ((BITS == 2 || BITS == 3) && trellis_depth <= 10) {
        torch::Tensor pair_tbl = moe_get_pair_lut_u16(lut_c, BITS, trellis_depth, a0, a1, stream);
        const uint16_t* pair_ptr = reinterpret_cast<const uint16_t*>(pair_tbl.data_ptr<int16_t>());
        const size_t smem_bytes =
            (static_cast<size_t>(1) << (trellis_depth + BITS)) * sizeof(uint16_t);
        moe_launch_pdl(
            moe_gemv_m1_dp4a_kernel<SUBSPACE_DIM, BITS, 0, IS_GATE_UP, FILTER_BITS>,
            grid, block, smem_bytes, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            pair_ptr, static_cast<const uint8_t*>(nullptr), out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    } else if (trellis_depth <= 12) {
        torch::Tensor state_tbl = moe_get_state_lut_u8(lut_c, trellis_depth, a0, a1, stream);
        const uint8_t* state_ptr = state_tbl.data_ptr<uint8_t>();
        const size_t smem_bytes = static_cast<size_t>(1) << trellis_depth;
        moe_launch_pdl(
            moe_gemv_m1_dp4a_kernel<SUBSPACE_DIM, BITS, 1, IS_GATE_UP, FILTER_BITS>,
            grid, block, smem_bytes, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            static_cast<const uint16_t*>(nullptr), state_ptr, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    } else {
        moe_launch_pdl(
            moe_gemv_m1_dp4a_kernel<SUBSPACE_DIM, BITS, 2, IS_GATE_UP, FILTER_BITS>,
            grid, block, 0, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            static_cast<const uint16_t*>(nullptr), static_cast<const uint8_t*>(nullptr), out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    }
}

template <int SUBSPACE_DIM, bool IS_GATE_UP>
static void dispatch_m1_dp4a_mixed(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* slot_bits,
    const uint32_t* w_packed,
    const void* w_scales,
    const torch::Tensor& lut_c,
    float* out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    bool use_pdl,
    cudaStream_t stream) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    const int n_row_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int grid_x = (n_row_blocks + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK;
    const int grid_y = (total_jobs < 65535) ? total_jobs : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const dim3 block(MOE_BLOCK_THREADS);
    const float* lut_ptr = lut_c.data_ptr<float>();

    if (trellis_depth <= 10) {
        torch::Tensor pair_b2 = moe_get_pair_lut_u16(lut_c, 2, trellis_depth, a0, a1, stream);
        torch::Tensor pair_b3 = moe_get_pair_lut_u16(lut_c, 3, trellis_depth, a0, a1, stream);
        torch::Tensor state_tbl = moe_get_state_lut_u8(lut_c, trellis_depth, a0, a1, stream);
        const uint16_t* pair_b2_ptr =
            reinterpret_cast<const uint16_t*>(pair_b2.data_ptr<int16_t>());
        const uint16_t* pair_b3_ptr =
            reinterpret_cast<const uint16_t*>(pair_b3.data_ptr<int16_t>());
        const uint8_t* state_ptr = state_tbl.data_ptr<uint8_t>();
        const size_t smem_bytes =
            (static_cast<size_t>(1) << (trellis_depth + 3)) * sizeof(uint16_t);
        moe_launch_pdl(
            moe_gemv_m1_dp4a_mixed_kernel<SUBSPACE_DIM, 0, IS_GATE_UP>,
            grid, block, smem_bytes, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            pair_b2_ptr, pair_b3_ptr, state_ptr, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    } else if (trellis_depth <= 12) {
        torch::Tensor state_tbl = moe_get_state_lut_u8(lut_c, trellis_depth, a0, a1, stream);
        const uint8_t* state_ptr = state_tbl.data_ptr<uint8_t>();
        const size_t smem_bytes = static_cast<size_t>(1) << trellis_depth;
        moe_launch_pdl(
            moe_gemv_m1_dp4a_mixed_kernel<SUBSPACE_DIM, 1, IS_GATE_UP>,
            grid, block, smem_bytes, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
            state_ptr, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    } else {
        moe_launch_pdl(
            moe_gemv_m1_dp4a_mixed_kernel<SUBSPACE_DIM, 2, IS_GATE_UP>,
            grid, block, 0, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_ptr,
            static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
            static_cast<const uint8_t*>(nullptr), out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features,
            padded_in, n_groups, trellis_depth, a0, a1, packed_slot_stride,
            scale_slot_stride, x_sc_f16, w_sc_f16);
    }
}

template <int SUBSPACE_DIM, bool IS_GATE_UP>
static void dispatch_m1_dp4a(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* slot_bits,
    const uint32_t* w_packed,
    const void* w_scales,
    const torch::Tensor& lut_c,
    float* out_f32,
    int total_jobs,
    int top_k,
    int num_experts,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    bool is_mixed_bits,
    bool use_pdl,
    cudaStream_t stream) {
    if (is_mixed_bits) {
        dispatch_m1_dp4a_mixed<SUBSPACE_DIM, IS_GATE_UP>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_c, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features, padded_in,
            n_groups, trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else if (default_bits == 2) {
        dispatch_m1_dp4a_one<SUBSPACE_DIM, 2, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_c, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features, padded_in,
            n_groups, trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else if (default_bits == 3) {
        dispatch_m1_dp4a_one<SUBSPACE_DIM, 3, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_c, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features, padded_in,
            n_groups, trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else {
        dispatch_m1_dp4a_one<SUBSPACE_DIM, 4, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits, w_packed, w_scales, lut_c, out_f32,
            total_jobs, top_k, num_experts, n_hot_slots, default_bits, out_features, padded_in,
            n_groups, trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    }
}

template <int SUBSPACE_DIM, int BITS, bool IS_GATE_UP, bool FILTER_BITS>
static void dispatch_grouped_t2tc_one(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* slot_bits,
    const int32_t* sorted_job_ids,
    const int32_t* slot_offsets,
    const int32_t* active_slots,
    const int32_t* num_active_slots,
    const uint32_t* w_packed,
    const void* w_scales,
    const float* lut_ptr,
    float* out_f32,
    int max_active_slots,
    int top_k,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    bool use_pdl,
    cudaStream_t stream) {
    const int n_row_warps = (out_features + 15) / 16;
    const int grid_x = (n_row_warps + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK;
    const int grid_y = (max_active_slots < 65535) ? max_active_slots : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    const dim3 block(MOE_BLOCK_THREADS);

    if (trellis_depth <= 10) {
        moe_launch_pdl(
            grouped_moe_expert_proj_kernel<SUBSPACE_DIM, BITS, 0, IS_GATE_UP, FILTER_BITS>,
            grid, block, 0, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32,
            top_k, n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16);
    } else if (trellis_depth <= 12) {
        const size_t smem_bytes = static_cast<size_t>(1) << trellis_depth;
        moe_launch_pdl(
            grouped_moe_expert_proj_kernel<SUBSPACE_DIM, BITS, 1, IS_GATE_UP, FILTER_BITS>,
            grid, block, smem_bytes, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32,
            top_k, n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16);
    } else {
        moe_launch_pdl(
            grouped_moe_expert_proj_kernel<SUBSPACE_DIM, BITS, 2, IS_GATE_UP, FILTER_BITS>,
            grid, block, 0, stream, use_pdl,
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32,
            top_k, n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16);
    }
}

template <int SUBSPACE_DIM, bool IS_GATE_UP>
static void dispatch_grouped_t2tc(
    const int8_t* x_i8,
    const void* x_scales,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* slot_bits,
    const int32_t* sorted_job_ids,
    const int32_t* slot_offsets,
    const int32_t* active_slots,
    const int32_t* num_active_slots,
    const uint32_t* w_packed,
    const void* w_scales,
    const float* lut_ptr,
    float* out_f32,
    int max_active_slots,
    int top_k,
    int n_hot_slots,
    int default_bits,
    int out_features,
    int padded_in,
    int n_groups,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int64_t packed_slot_stride,
    int64_t scale_slot_stride,
    bool x_sc_f16,
    bool w_sc_f16,
    bool is_mixed_bits,
    bool use_pdl,
    cudaStream_t stream) {
    if (is_mixed_bits) {
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 2, IS_GATE_UP, true>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 3, IS_GATE_UP, true>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 4, IS_GATE_UP, true>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else if (default_bits == 2) {
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 2, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else if (default_bits == 3) {
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 3, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    } else {
        dispatch_grouped_t2tc_one<SUBSPACE_DIM, 4, IS_GATE_UP, false>(
            x_i8, x_scales, topk_ids, slot_table, slot_bits,
            sorted_job_ids, slot_offsets, active_slots, num_active_slots,
            w_packed, w_scales, lut_ptr, out_f32, max_active_slots, top_k,
            n_hot_slots, default_bits, out_features, padded_in, n_groups,
            trellis_depth, a0, a1, packed_slot_stride, scale_slot_stride,
            x_sc_f16, w_sc_f16, use_pdl, stream);
    }
}

template <int SUBSPACE_DIM>
static void dispatch_act_fwht_i8(
    const float* mid_gu,
    const int32_t* topk_ids,
    const int32_t* slot_table,
    const int8_t* down_signs_in,
    int8_t* mid_i8,
    float* mid_sc,
    int total_jobs,
    int num_experts,
    int n_hot_slots,
    int inter_size,
    int padded_ff,
    int n_groups_ff,
    int act_kind,
    float gate_cap,
    float up_cap,
    bool signs_per_slot,
    bool use_pdl,
    cudaStream_t stream) {
    const int act_grid_x =
        (n_groups_ff + MOE_WARPS_PER_BLOCK - 1) / MOE_WARPS_PER_BLOCK;
    const int act_grid_y = (total_jobs < 65535) ? total_jobs : 65535;
    const dim3 grid(static_cast<unsigned int>(act_grid_x), static_cast<unsigned int>(act_grid_y));
    const dim3 block(MOE_BLOCK_THREADS);

    if (act_kind == 0) {
        moe_launch_pdl(
            grouped_moe_act_fwht_i8_kernel<SUBSPACE_DIM, 0>,
            grid, block, 0, stream, use_pdl,
            mid_gu, topk_ids, slot_table, down_signs_in, mid_i8, mid_sc,
            total_jobs, num_experts, n_hot_slots, inter_size, padded_ff,
            n_groups_ff, gate_cap, up_cap, signs_per_slot);
    } else if (act_kind == 1) {
        moe_launch_pdl(
            grouped_moe_act_fwht_i8_kernel<SUBSPACE_DIM, 1>,
            grid, block, 0, stream, use_pdl,
            mid_gu, topk_ids, slot_table, down_signs_in, mid_i8, mid_sc,
            total_jobs, num_experts, n_hot_slots, inter_size, padded_ff,
            n_groups_ff, gate_cap, up_cap, signs_per_slot);
    } else if (act_kind == 2) {
        moe_launch_pdl(
            grouped_moe_act_fwht_i8_kernel<SUBSPACE_DIM, 2>,
            grid, block, 0, stream, use_pdl,
            mid_gu, topk_ids, slot_table, down_signs_in, mid_i8, mid_sc,
            total_jobs, num_experts, n_hot_slots, inter_size, padded_ff,
            n_groups_ff, gate_cap, up_cap, signs_per_slot);
    } else {
        moe_launch_pdl(
            grouped_moe_act_fwht_i8_kernel<SUBSPACE_DIM, 3>,
            grid, block, 0, stream, use_pdl,
            mid_gu, topk_ids, slot_table, down_signs_in, mid_i8, mid_sc,
            total_jobs, num_experts, n_hot_slots, inter_size, padded_ff,
            n_groups_ff, gate_cap, up_cap, signs_per_slot);
    }
}

// ---------------------------------------------------------------------------
// Public C++ entrypoints
// ---------------------------------------------------------------------------

torch::Tensor mate_cuda_grouped_moe_trellis_i8(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor slot_table,
    torch::Tensor gate_up_packed,
    torch::Tensor gate_up_scales,
    torch::Tensor down_packed,
    torch::Tensor down_scales,
    torch::Tensor down_signs_in,
    torch::Tensor lut_f32,
    c10::optional<torch::Tensor> slot_bits_opt,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t act_kind,
    double gate_cap,
    double up_cap,
    int64_t out_dtype_code,
    bool deterministic_psr,
    bool mixed_slot_table) {
    TORCH_CHECK(x_rot_i8.is_cuda() && x_rot_i8.scalar_type() == torch::kInt8,
                "x_rot_i8 must be CUDA int8");
    TORCH_CHECK(x_rot_i8.dim() == 2, "x_rot_i8 must be 2D [M, padded_in]");
    TORCH_CHECK(x_scales.is_cuda() &&
                (x_scales.scalar_type() == torch::kFloat32 || x_scales.scalar_type() == torch::kFloat16),
                "x_scales must be CUDA float32 or float16");
    TORCH_CHECK(topk_ids.is_cuda() &&
                (topk_ids.scalar_type() == torch::kInt32 || topk_ids.scalar_type() == torch::kInt64),
                "topk_ids must be CUDA int32 or int64");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D [M, top_k]");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be CUDA");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.sizes() == topk_ids.sizes(),
                "topk_weights must match topk_ids shape [M, top_k]");
    TORCH_CHECK(slot_table.is_cuda() && slot_table.dim() == 1 &&
                (slot_table.scalar_type() == torch::kInt32 || slot_table.scalar_type() == torch::kInt64),
                "slot_table must be 1D CUDA int32 or int64");
    TORCH_CHECK(gate_up_packed.is_cuda() &&
                (gate_up_packed.scalar_type() == torch::kUInt32 || gate_up_packed.scalar_type() == torch::kInt32),
                "gate_up_packed must be CUDA uint32 or int32");
    TORCH_CHECK(down_packed.is_cuda() &&
                (down_packed.scalar_type() == torch::kUInt32 || down_packed.scalar_type() == torch::kInt32),
                "down_packed must be CUDA uint32 or int32");
    TORCH_CHECK(gate_up_scales.is_cuda() &&
                (gate_up_scales.scalar_type() == torch::kFloat32 || gate_up_scales.scalar_type() == torch::kFloat16),
                "gate_up_scales must be CUDA float32 or float16");
    TORCH_CHECK(down_scales.is_cuda() &&
                (down_scales.scalar_type() == torch::kFloat32 || down_scales.scalar_type() == torch::kFloat16),
                "down_scales must be CUDA float32 or float16");
    TORCH_CHECK(down_signs_in.is_cuda() && down_signs_in.scalar_type() == torch::kInt8,
                "down_signs_in must be CUDA int8");
    TORCH_CHECK(lut_f32.is_cuda() && lut_f32.scalar_type() == torch::kFloat32 && lut_f32.numel() >= 64,
                "lut_f32 must be CUDA float32 with at least 64 entries");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(bits == 2 || bits == 3 || bits == 4,
                "bits must be 2, 3, or 4");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16,
                "trellis_depth must be in [8, 16]");
    TORCH_CHECK(act_kind >= 0 && act_kind <= 3,
                "act_kind must be 0 (silu), 1 (gelu_tanh), 2 (situ_clamp), or 3 (situ_tanh)");
    TORCH_CHECK(hidden_size > 0 && inter_size > 0, "hidden_size and inter_size must be positive");
    TORCH_CHECK(gate_cap > 0.0 && up_cap > 0.0, "gate_cap and up_cap must be positive");

    const int64_t batch_m = x_rot_i8.size(0);
    const int64_t padded_in = x_rot_i8.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t num_experts = slot_table.size(0);
    const int64_t n_hot_slots = gate_up_packed.size(0);

    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    TORCH_CHECK(topk_ids.size(0) == batch_m, "topk_ids batch dimension mismatch");
    TORCH_CHECK(down_packed.size(0) == n_hot_slots, "down_packed slot count mismatch");

    c10::cuda::CUDAGuard device_guard(x_rot_i8.device());
    const c10::ScalarType out_st = moe_code_to_scalar_type(out_dtype_code);

    if (batch_m == 0 || top_k == 0 || n_hot_slots == 0) {
        return torch::zeros({batch_m, hidden_size}, x_rot_i8.options().dtype(out_st));
    }

    const int64_t n_groups_in = padded_in / subspace_dim;
    const int64_t padded_ff = ((inter_size + subspace_dim - 1) / subspace_dim) * subspace_dim;
    const int64_t n_groups_ff = padded_ff / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;

    const int64_t n_tiles_gu = ((2 * inter_size + tile_rows - 1) / tile_rows) * n_groups_in;
    const int64_t n_tiles_down = ((hidden_size + tile_rows - 1) / tile_rows) * n_groups_ff;

    TORCH_CHECK(x_scales.numel() == batch_m * n_groups_in, "x_scales numel mismatch");

    const bool has_slot_bits =
        slot_bits_opt.has_value() && slot_bits_opt.value().defined() && slot_bits_opt.value().numel() > 0;
    const bool is_mixed_bits = has_slot_bits || mixed_slot_table;

    torch::Tensor slot_bits_c;
    const int8_t* slot_bits_ptr = nullptr;
    if (has_slot_bits) {
        auto sb = slot_bits_opt.value();
        TORCH_CHECK(sb.is_cuda() && sb.dim() == 1 && sb.size(0) >= n_hot_slots,
                    "slot_bits must be 1D CUDA tensor with at least n_hot_slots entries");
        slot_bits_c = (sb.scalar_type() == torch::kInt8)
            ? sb.contiguous()
            : sb.to(torch::kInt8).contiguous();
        slot_bits_ptr = slot_bits_c.data_ptr<int8_t>();
    }

    const int64_t gu_packed_stride = gate_up_packed.numel() / n_hot_slots;
    const int64_t gu_scale_stride = gate_up_scales.numel() / n_hot_slots;
    const int64_t dn_packed_stride = down_packed.numel() / n_hot_slots;
    const int64_t dn_scale_stride = down_scales.numel() / n_hot_slots;

    const int64_t min_words_per_tile = is_mixed_bits ? 16 : (8 * bits);
    TORCH_CHECK(gu_packed_stride >= n_tiles_gu * min_words_per_tile,
                "gate_up_packed per-slot size too small");
    TORCH_CHECK(gu_scale_stride >= n_tiles_gu,
                "gate_up_scales per-slot size too small");
    TORCH_CHECK(dn_packed_stride >= n_tiles_down * min_words_per_tile,
                "down_packed per-slot size too small");
    TORCH_CHECK(dn_scale_stride >= n_tiles_down,
                "down_scales per-slot size too small");

    const bool signs_per_slot =
        (down_signs_in.dim() == 2 && down_signs_in.size(0) == n_hot_slots);
    TORCH_CHECK(
        (signs_per_slot && down_signs_in.size(1) >= padded_ff) ||
            (!signs_per_slot && down_signs_in.numel() >= padded_ff),
        "down_signs_in shape mismatch");

    auto x_i8_c = x_rot_i8.contiguous();
    auto x_sc_c = x_scales.contiguous();
    auto topk_ids_c = (topk_ids.scalar_type() == torch::kInt32)
        ? topk_ids.contiguous()
        : topk_ids.to(torch::kInt32).contiguous();
    auto topk_w_c = (topk_weights.scalar_type() == torch::kFloat32)
        ? topk_weights.contiguous()
        : topk_weights.to(torch::kFloat32).contiguous();
    auto slot_c = (slot_table.scalar_type() == torch::kInt32)
        ? slot_table.contiguous()
        : slot_table.to(torch::kInt32).contiguous();
    auto gu_p_c = gate_up_packed.contiguous();
    auto gu_s_c = gate_up_scales.contiguous();
    auto dn_p_c = down_packed.contiguous();
    auto dn_s_c = down_scales.contiguous();
    auto dn_signs_c = down_signs_in.contiguous();
    auto lut_c = lut_f32.contiguous();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool use_pdl = moe_device_supports_pdl(static_cast<int>(x_i8_c.device().index()));
    const int64_t total_jobs = batch_m * top_k;
    const bool use_expert_grouped = (batch_m >= 2);

    auto ws = moe_acquire_workspace(
        x_i8_c.device(),
        stream,
        total_jobs * (2 * inter_size),
        total_jobs * padded_ff,
        total_jobs * n_groups_ff,
        total_jobs * hidden_size,
        total_jobs,
        n_hot_slots,
        use_expert_grouped);

    auto y_out = torch::empty({batch_m, hidden_size}, x_i8_c.options().dtype(out_st));

    const bool x_sc_f16 = (x_sc_c.scalar_type() == torch::kFloat16);
    const bool gu_sc_f16 = (gu_s_c.scalar_type() == torch::kFloat16);
    const bool dn_sc_f16 = (dn_s_c.scalar_type() == torch::kFloat16);

    const uint32_t* gu_p_ptr = reinterpret_cast<const uint32_t*>(gu_p_c.data_ptr());
    const uint32_t* dn_p_ptr = reinterpret_cast<const uint32_t*>(dn_p_c.data_ptr());
    const int32_t* topk_ids_ptr = topk_ids_c.data_ptr<int32_t>();
    const float* topk_w_ptr = topk_w_c.data_ptr<float>();
    const int32_t* slot_ptr = slot_c.data_ptr<int32_t>();
    const float* lut_ptr = lut_c.data_ptr<float>();

    float* mid_gu_ptr = ws.mid_gu.data_ptr<float>();
    int8_t* mid_i8_ptr = ws.mid_i8.data_ptr<int8_t>();
    float* mid_sc_ptr = ws.mid_sc.data_ptr<float>();
    float* job_out_ptr = ws.job_out.data_ptr<float>();

    if (!use_expert_grouped) {
        // M == 1 fast path: warp-coalesced DP4A INT8 + Pair-LUT / State-LUT + L2 prefetch.
        if (subspace_dim == 128) {
            dispatch_m1_dp4a<128, true>(
                x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
                slot_bits_ptr, gu_p_ptr, gu_s_c.data_ptr(), lut_c, mid_gu_ptr,
                static_cast<int>(total_jobs), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(2 * inter_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups_in),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), gu_packed_stride, gu_scale_stride,
                x_sc_f16, gu_sc_f16, is_mixed_bits, use_pdl, stream);
        } else {
            dispatch_m1_dp4a<64, true>(
                x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
                slot_bits_ptr, gu_p_ptr, gu_s_c.data_ptr(), lut_c, mid_gu_ptr,
                static_cast<int>(total_jobs), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(2 * inter_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups_in),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), gu_packed_stride, gu_scale_stride,
                x_sc_f16, gu_sc_f16, is_mixed_bits, use_pdl, stream);
        }

        if (subspace_dim == 128) {
            dispatch_act_fwht_i8<128>(
                mid_gu_ptr, topk_ids_ptr, slot_ptr, dn_signs_c.data_ptr<int8_t>(),
                mid_i8_ptr, mid_sc_ptr, static_cast<int>(total_jobs),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(inter_size), static_cast<int>(padded_ff),
                static_cast<int>(n_groups_ff), static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap),
                signs_per_slot, use_pdl, stream);
        } else {
            dispatch_act_fwht_i8<64>(
                mid_gu_ptr, topk_ids_ptr, slot_ptr, dn_signs_c.data_ptr<int8_t>(),
                mid_i8_ptr, mid_sc_ptr, static_cast<int>(total_jobs),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(inter_size), static_cast<int>(padded_ff),
                static_cast<int>(n_groups_ff), static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap),
                signs_per_slot, use_pdl, stream);
        }

        if (subspace_dim == 128) {
            dispatch_m1_dp4a<128, false>(
                mid_i8_ptr, mid_sc_ptr, topk_ids_ptr, slot_ptr,
                slot_bits_ptr, dn_p_ptr, dn_s_c.data_ptr(), lut_c, job_out_ptr,
                static_cast<int>(total_jobs), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(hidden_size),
                static_cast<int>(padded_ff), static_cast<int>(n_groups_ff),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), dn_packed_stride, dn_scale_stride,
                false, dn_sc_f16, is_mixed_bits, use_pdl, stream);
        } else {
            dispatch_m1_dp4a<64, false>(
                mid_i8_ptr, mid_sc_ptr, topk_ids_ptr, slot_ptr,
                slot_bits_ptr, dn_p_ptr, dn_s_c.data_ptr(), lut_c, job_out_ptr,
                static_cast<int>(total_jobs), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(hidden_size),
                static_cast<int>(padded_ff), static_cast<int>(n_groups_ff),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), dn_packed_stride, dn_scale_stride,
                false, dn_sc_f16, is_mixed_bits, use_pdl, stream);
        }
    } else {
        // M >= 2 Expert-Centric Grouped T2TC/DP4A path:
        // 0. Device counting-sort grouping active jobs by physical slot_id.
        int32_t* slot_counts_ptr = ws.slot_counts.data_ptr<int32_t>();
        int32_t* slot_offsets_ptr = ws.slot_offsets.data_ptr<int32_t>();
        int32_t* slot_cursor_ptr = ws.slot_cursor.data_ptr<int32_t>();
        int32_t* sorted_jobs_ptr = ws.sorted_job_ids.data_ptr<int32_t>();
        int32_t* active_slots_ptr = ws.active_slots.data_ptr<int32_t>();
        int32_t* num_active_ptr = ws.num_active_slots.data_ptr<int32_t>();

        launch_moe_group_sort(
            topk_ids_ptr, slot_ptr, slot_counts_ptr, slot_offsets_ptr, slot_cursor_ptr,
            sorted_jobs_ptr, active_slots_ptr, num_active_ptr,
            static_cast<int>(total_jobs), static_cast<int>(num_experts),
            static_cast<int>(n_hot_slots), use_pdl, stream);

        const int max_active_slots =
            static_cast<int>(std::min<int64_t>(n_hot_slots, total_jobs));

        // 1. Expert-grouped gate_up projection (each unique active expert streamed once).
        if (subspace_dim == 128) {
            dispatch_grouped_t2tc<128, true>(
                x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
                slot_bits_ptr, sorted_jobs_ptr, slot_offsets_ptr, active_slots_ptr,
                num_active_ptr, gu_p_ptr, gu_s_c.data_ptr(), lut_ptr, mid_gu_ptr,
                max_active_slots, static_cast<int>(top_k), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(2 * inter_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups_in),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), gu_packed_stride, gu_scale_stride,
                x_sc_f16, gu_sc_f16, is_mixed_bits, use_pdl, stream);
        } else {
            dispatch_grouped_t2tc<64, true>(
                x_i8_c.data_ptr<int8_t>(), x_sc_c.data_ptr(), topk_ids_ptr, slot_ptr,
                slot_bits_ptr, sorted_jobs_ptr, slot_offsets_ptr, active_slots_ptr,
                num_active_ptr, gu_p_ptr, gu_s_c.data_ptr(), lut_ptr, mid_gu_ptr,
                max_active_slots, static_cast<int>(top_k), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(2 * inter_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups_in),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), gu_packed_stride, gu_scale_stride,
                x_sc_f16, gu_sc_f16, is_mixed_bits, use_pdl, stream);
        }

        // 2. Fused activation + down_signs_in + FWHT + INT8 quant.
        if (subspace_dim == 128) {
            dispatch_act_fwht_i8<128>(
                mid_gu_ptr, topk_ids_ptr, slot_ptr, dn_signs_c.data_ptr<int8_t>(),
                mid_i8_ptr, mid_sc_ptr, static_cast<int>(total_jobs),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(inter_size), static_cast<int>(padded_ff),
                static_cast<int>(n_groups_ff), static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap),
                signs_per_slot, use_pdl, stream);
        } else {
            dispatch_act_fwht_i8<64>(
                mid_gu_ptr, topk_ids_ptr, slot_ptr, dn_signs_c.data_ptr<int8_t>(),
                mid_i8_ptr, mid_sc_ptr, static_cast<int>(total_jobs),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(inter_size), static_cast<int>(padded_ff),
                static_cast<int>(n_groups_ff), static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap),
                signs_per_slot, use_pdl, stream);
        }

        // 3. Expert-grouped down projection.
        if (subspace_dim == 128) {
            dispatch_grouped_t2tc<128, false>(
                mid_i8_ptr, mid_sc_ptr, topk_ids_ptr, slot_ptr,
                slot_bits_ptr, sorted_jobs_ptr, slot_offsets_ptr, active_slots_ptr,
                num_active_ptr, dn_p_ptr, dn_s_c.data_ptr(), lut_ptr, job_out_ptr,
                max_active_slots, static_cast<int>(top_k), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(hidden_size),
                static_cast<int>(padded_ff), static_cast<int>(n_groups_ff),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), dn_packed_stride, dn_scale_stride,
                false, dn_sc_f16, is_mixed_bits, use_pdl, stream);
        } else {
            dispatch_grouped_t2tc<64, false>(
                mid_i8_ptr, mid_sc_ptr, topk_ids_ptr, slot_ptr,
                slot_bits_ptr, sorted_jobs_ptr, slot_offsets_ptr, active_slots_ptr,
                num_active_ptr, dn_p_ptr, dn_s_c.data_ptr(), lut_ptr, job_out_ptr,
                max_active_slots, static_cast<int>(top_k), static_cast<int>(n_hot_slots),
                static_cast<int>(bits), static_cast<int>(hidden_size),
                static_cast<int>(padded_ff), static_cast<int>(n_groups_ff),
                static_cast<int>(trellis_depth), static_cast<uint32_t>(a0),
                static_cast<uint32_t>(a1), dn_packed_stride, dn_scale_stride,
                false, dn_sc_f16, is_mixed_bits, use_pdl, stream);
        }
    }

    // Stage 4: weighted reduction (PSR ascending logical expert_id order when deterministic_psr).
    {
        const int red_grid_x =
            static_cast<int>((hidden_size + MOE_BLOCK_THREADS - 1) / MOE_BLOCK_THREADS);
        const int red_grid_y = (batch_m < 65535) ? static_cast<int>(batch_m) : 65535;
        const dim3 grid(static_cast<unsigned int>(red_grid_x), static_cast<unsigned int>(red_grid_y));
        const dim3 block(MOE_BLOCK_THREADS);
        if (deterministic_psr) {
            moe_launch_pdl(
                grouped_moe_psr_reduce_kernel<true>,
                grid, block, 0, stream, use_pdl,
                job_out_ptr, topk_ids_ptr, topk_w_ptr, slot_ptr,
                y_out.data_ptr(), static_cast<int>(batch_m), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(hidden_size), static_cast<int>(out_dtype_code));
        } else {
            moe_launch_pdl(
                grouped_moe_psr_reduce_kernel<false>,
                grid, block, 0, stream, use_pdl,
                job_out_ptr, topk_ids_ptr, topk_w_ptr, slot_ptr,
                y_out.data_ptr(), static_cast<int>(batch_m), static_cast<int>(top_k),
                static_cast<int>(num_experts), static_cast<int>(n_hot_slots),
                static_cast<int>(hidden_size), static_cast<int>(out_dtype_code));
        }
    }

    return y_out;
}

torch::Tensor mate_cuda_grouped_moe_trellis_ffn(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor slot_table,
    torch::Tensor gate_up_packed,
    torch::Tensor gate_up_scales,
    torch::Tensor down_packed,
    torch::Tensor down_scales,
    torch::Tensor down_signs_in,
    torch::Tensor lut_f32,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t act_kind,
    int64_t out_dtype_code,
    bool deterministic_psr) {
    return mate_cuda_grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        gate_up_packed,
        gate_up_scales,
        down_packed,
        down_scales,
        down_signs_in,
        lut_f32,
        c10::nullopt,
        hidden_size,
        inter_size,
        subspace_dim,
        bits,
        trellis_depth,
        a0,
        a1,
        act_kind,
        4.0,
        25.0,
        out_dtype_code,
        deterministic_psr,
        false);
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_moe_route_topk(
    torch::Tensor router_logits,
    int64_t top_k,
    int64_t routing_mode,
    c10::optional<torch::Tensor> router_bias_opt,
    double route_scale,
    bool renorm) {
    TORCH_CHECK(router_logits.is_cuda() && router_logits.dim() == 2,
                "router_logits must be 2D CUDA tensor [M, num_experts]");
    TORCH_CHECK(routing_mode == 0 || routing_mode == 1,
                "routing_mode must be 0 (softmax_topk) or 1 (sigmoid_bias_topk)");
    const int64_t batch_m = router_logits.size(0);
    const int64_t num_experts = router_logits.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= MOE_ROUTE_MAX_TOPK && top_k <= num_experts,
                "top_k must satisfy 1 <= top_k <= min(64, num_experts)");

    c10::cuda::CUDAGuard device_guard(router_logits.device());
    auto logits_c = router_logits.contiguous();
    const int logits_code = moe_scalar_type_to_code(logits_c.scalar_type());

    torch::Tensor bias_c;
    const void* bias_ptr = nullptr;
    int bias_code = 0;
    if (router_bias_opt.has_value() && router_bias_opt.value().defined() &&
        router_bias_opt.value().numel() > 0) {
        auto b = router_bias_opt.value();
        TORCH_CHECK(b.is_cuda() && b.dim() == 1 && b.size(0) == num_experts,
                    "router_bias must be 1D CUDA tensor [num_experts]");
        bias_c = b.contiguous();
        bias_ptr = bias_c.data_ptr();
        bias_code = moe_scalar_type_to_code(bias_c.scalar_type());
    }

    auto out_ids = torch::empty({batch_m, top_k}, logits_c.options().dtype(torch::kInt32));
    auto out_w = torch::empty({batch_m, top_k}, logits_c.options().dtype(torch::kFloat32));
    if (batch_m == 0) {
        return std::make_tuple(out_ids, out_w);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool use_pdl = moe_device_supports_pdl(static_cast<int>(logits_c.device().index()));
    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(MOE_BLOCK_THREADS);
    const float rscale = static_cast<float>(route_scale);

    if (routing_mode == 0) {
        if (renorm) {
            moe_launch_pdl(
                moe_route_topk_kernel<0, true>,
                grid, block, 0, stream, use_pdl,
                logits_c.data_ptr(), bias_ptr, out_ids.data_ptr<int32_t>(),
                out_w.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(num_experts), static_cast<int>(top_k),
                logits_code, bias_code, rscale);
        } else {
            moe_launch_pdl(
                moe_route_topk_kernel<0, false>,
                grid, block, 0, stream, use_pdl,
                logits_c.data_ptr(), bias_ptr, out_ids.data_ptr<int32_t>(),
                out_w.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(num_experts), static_cast<int>(top_k),
                logits_code, bias_code, rscale);
        }
    } else {
        if (renorm) {
            moe_launch_pdl(
                moe_route_topk_kernel<1, true>,
                grid, block, 0, stream, use_pdl,
                logits_c.data_ptr(), bias_ptr, out_ids.data_ptr<int32_t>(),
                out_w.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(num_experts), static_cast<int>(top_k),
                logits_code, bias_code, rscale);
        } else {
            moe_launch_pdl(
                moe_route_topk_kernel<1, false>,
                grid, block, 0, stream, use_pdl,
                logits_c.data_ptr(), bias_ptr, out_ids.data_ptr<int32_t>(),
                out_w.data_ptr<float>(), static_cast<int>(batch_m),
                static_cast<int>(num_experts), static_cast<int>(top_k),
                logits_code, bias_code, rscale);
        }
    }

    return std::make_tuple(out_ids, out_w);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_moe_group_sort(
    torch::Tensor topk_ids,
    torch::Tensor slot_table,
    int64_t n_hot_slots) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dim() == 2 &&
                (topk_ids.scalar_type() == torch::kInt32 || topk_ids.scalar_type() == torch::kInt64),
                "topk_ids must be 2D CUDA int32 or int64");
    TORCH_CHECK(slot_table.is_cuda() && slot_table.dim() == 1 &&
                (slot_table.scalar_type() == torch::kInt32 || slot_table.scalar_type() == torch::kInt64),
                "slot_table must be 1D CUDA int32 or int64");
    TORCH_CHECK(n_hot_slots >= 0, "n_hot_slots must be non-negative");

    c10::cuda::CUDAGuard device_guard(topk_ids.device());
    const int64_t total_jobs = topk_ids.numel();
    const int64_t num_experts = slot_table.size(0);
    const auto i32_opts = topk_ids.options().dtype(torch::kInt32);

    auto sorted_job_ids = torch::full({total_jobs}, -1, i32_opts);
    auto slot_offsets = torch::zeros({n_hot_slots + 1}, i32_opts);
    auto active_slots = torch::full({n_hot_slots}, -1, i32_opts);
    auto num_active_slots = torch::zeros({1}, i32_opts);

    if (total_jobs == 0 || n_hot_slots == 0) {
        return std::make_tuple(sorted_job_ids, slot_offsets, active_slots, num_active_slots);
    }

    auto ids_c = (topk_ids.scalar_type() == torch::kInt32)
        ? topk_ids.contiguous()
        : topk_ids.to(torch::kInt32).contiguous();
    auto slot_c = (slot_table.scalar_type() == torch::kInt32)
        ? slot_table.contiguous()
        : slot_table.to(torch::kInt32).contiguous();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto ws = moe_acquire_workspace(
        topk_ids.device(), stream, 1, 1, 1, 1, total_jobs, n_hot_slots, true);

    launch_moe_group_sort(
        ids_c.data_ptr<int32_t>(),
        slot_c.data_ptr<int32_t>(),
        ws.slot_counts.data_ptr<int32_t>(),
        slot_offsets.data_ptr<int32_t>(),
        ws.slot_cursor.data_ptr<int32_t>(),
        sorted_job_ids.data_ptr<int32_t>(),
        active_slots.data_ptr<int32_t>(),
        num_active_slots.data_ptr<int32_t>(),
        static_cast<int>(total_jobs),
        static_cast<int>(num_experts),
        static_cast<int>(n_hot_slots),
        false,
        stream);

    return std::make_tuple(sorted_job_ids, slot_offsets, active_slots, num_active_slots);
}

void mate_cuda_moe_prealloc_workspace(
    int64_t max_jobs,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t subspace_dim,
    int64_t max_slots,
    int64_t device_index) {
    TORCH_CHECK(max_jobs > 0 && hidden_size > 0 && inter_size > 0 && max_slots > 0,
                "workspace dimensions must be positive");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    const c10::DeviceIndex dev_idx = (device_index >= 0)
        ? static_cast<c10::DeviceIndex>(device_index)
        : c10::cuda::current_device();
    const torch::Device device(torch::kCUDA, dev_idx);
    c10::cuda::CUDAGuard device_guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t padded_ff = ((inter_size + subspace_dim - 1) / subspace_dim) * subspace_dim;
    const int64_t n_groups_ff = padded_ff / subspace_dim;
    (void)moe_acquire_workspace(
        device,
        stream,
        max_jobs * (2 * inter_size),
        max_jobs * padded_ff,
        max_jobs * n_groups_ff,
        max_jobs * hidden_size,
        max_jobs,
        max_slots,
        true);
}

void register_moe_ops(pybind11::module_& m) {
    m.def(
        "mate_cuda_grouped_moe_trellis_ffn",
        &mate_cuda_grouped_moe_trellis_ffn,
        "CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN with PSR deterministic reduction",
        pybind11::arg("x_rot_i8"),
        pybind11::arg("x_scales"),
        pybind11::arg("topk_ids"),
        pybind11::arg("topk_weights"),
        pybind11::arg("slot_table"),
        pybind11::arg("gate_up_packed"),
        pybind11::arg("gate_up_scales"),
        pybind11::arg("down_packed"),
        pybind11::arg("down_scales"),
        pybind11::arg("down_signs_in"),
        pybind11::arg("lut_f32"),
        pybind11::arg("hidden_size"),
        pybind11::arg("inter_size"),
        pybind11::arg("subspace_dim"),
        pybind11::arg("bits"),
        pybind11::arg("trellis_depth"),
        pybind11::arg("a0"),
        pybind11::arg("a1"),
        pybind11::arg("act_kind") = 0,
        pybind11::arg("out_dtype_code") = 2,
        pybind11::arg("deterministic_psr") = true);

    m.def(
        "mate_cuda_grouped_moe_trellis_i8",
        &mate_cuda_grouped_moe_trellis_i8,
        "Expert-centric grouped T2TC/DP4A MoE FFN with mixed-bit slot dispatch and SiLU/GeLU/SiTU",
        pybind11::arg("x_rot_i8"),
        pybind11::arg("x_scales"),
        pybind11::arg("topk_ids"),
        pybind11::arg("topk_weights"),
        pybind11::arg("slot_table"),
        pybind11::arg("gate_up_packed"),
        pybind11::arg("gate_up_scales"),
        pybind11::arg("down_packed"),
        pybind11::arg("down_scales"),
        pybind11::arg("down_signs_in"),
        pybind11::arg("lut_f32"),
        pybind11::arg("slot_bits_opt") = pybind11::none(),
        pybind11::arg("hidden_size") = 0,
        pybind11::arg("inter_size") = 0,
        pybind11::arg("subspace_dim") = 128,
        pybind11::arg("bits") = 2,
        pybind11::arg("trellis_depth") = 8,
        pybind11::arg("a0") = 1,
        pybind11::arg("a1") = 1,
        pybind11::arg("act_kind") = 0,
        pybind11::arg("gate_cap") = 4.0,
        pybind11::arg("up_cap") = 25.0,
        pybind11::arg("out_dtype_code") = 2,
        pybind11::arg("deterministic_psr") = true,
        pybind11::arg("mixed_slot_table") = false);

    m.def(
        "mate_cuda_moe_route_topk",
        &mate_cuda_moe_route_topk,
        "Device-side MoE top-k router (softmax or sigmoid + router_bias + route_scale)",
        pybind11::arg("router_logits"),
        pybind11::arg("top_k"),
        pybind11::arg("routing_mode") = 0,
        pybind11::arg("router_bias_opt") = pybind11::none(),
        pybind11::arg("route_scale") = 1.0,
        pybind11::arg("renorm") = true);

    m.def(
        "mate_cuda_moe_group_sort",
        &mate_cuda_moe_group_sort,
        "Device-side counting sort grouping active MoE (m, k) jobs by physical slot_id",
        pybind11::arg("topk_ids"),
        pybind11::arg("slot_table"),
        pybind11::arg("n_hot_slots"));

    m.def(
        "mate_cuda_moe_prealloc_workspace",
        &mate_cuda_moe_prealloc_workspace,
        "Preallocate per-stream CUDA-Graph-safe MoE scratch workspace",
        pybind11::arg("max_jobs"),
        pybind11::arg("hidden_size"),
        pybind11::arg("inter_size"),
        pybind11::arg("subspace_dim"),
        pybind11::arg("max_slots"),
        pybind11::arg("device_index") = -1);
}

}  // namespace mate_moe
