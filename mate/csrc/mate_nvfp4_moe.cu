// Native CUDA-Graph-safe grouped top-k NVFP4 and MXFP8 MoE FFN kernels.
// Targets sm_89 (Ada) and sm_120a (Blackwell) with zero host syncs and zero stack spills.
//
// Pipelines:
//   NVFP4 (E2M1 4-bit weights, 16-elem FP8 E4M3FN block scales, per-expert FP32 outer_scale):
//     M == 1:
//       - nvfp4_moe_gate_up_m1_kernel: grid=(ceil(F/4), top_k), fused gate+up+act -> mid[top_k, F]
//       - nvfp4_moe_down_m1_kernel:    grid=(ceil(H/4), top_k) -> job_out[top_k, H]
//       - nvfp4_moe_psr_reduce_kernel: deterministic ascending-expert PSR reduce -> y[1, H]
//     M >= 2:
//       - nvfp4_group_sort_single_cta_kernel (or global fallback): device counting sort by expert_id
//       - nvfp4_moe_gate_up_grouped_kernel: grid=(ceil(F/4), E), TILE_M=8 single-weight-stream -> mid
//       - nvfp4_moe_down_grouped_kernel:    grid=(ceil(H/4), E), TILE_M=8 single-weight-stream -> job_out
//       - nvfp4_moe_psr_reduce_kernel:      deterministic ascending-expert PSR reduce -> y[M, H]
//
//   MXFP8 (FP8 E4M3FN weights, UE8M0 2D [32,32] or 1D [1,32] block scales):
//     Same M == 1 and M >= 2 expert-grouped pipelines with single-weight-stream TILE_M=8 reuse.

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
constexpr int SORT_SMEM_MAX_EXPERTS = 2048;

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

// ---------------------------------------------------------------------------
// Bit-exact FP4 E2M1, FP8 E4M3FN, and UE8M0 decoders
// ---------------------------------------------------------------------------

// Matches mate/mlx_import.py FP4_E2M1_VALUES bit-for-bit:
//   0..7:  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
//   8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t twice = (0xC8643210u >> (mag << 2)) & 0xFu;
    const float v = static_cast<float>(twice) * 0.5f;
    return (nib & 8u) ? -v : v;
}

// Matches PyTorch torch.float8_e4m3fn bit-for-bit (bias=7, subnormals=mant/512).
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t u) {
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
        return moe_silu_f32(gc) * uc;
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
};

struct Nvfp4WorkspaceSlice {
    torch::Tensor mid;
    torch::Tensor job_out;
    torch::Tensor expert_counts;
    torch::Tensor expert_offsets;
    torch::Tensor expert_cursor;
    torch::Tensor sorted_job_ids;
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
        slice.expert_counts = ensure_buf(ws.expert_counts, num_experts, i32_opts, is_capturing);
        slice.expert_offsets =
            ensure_buf(ws.expert_offsets, num_experts + 1, i32_opts, is_capturing);
        slice.expert_cursor = ensure_buf(ws.expert_cursor, num_experts, i32_opts, is_capturing);
        slice.sorted_job_ids = ensure_buf(ws.sorted_job_ids, need_jobs, i32_opts, is_capturing);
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
        for (int e = 0; e < num_experts; ++e) {
            const int c = sh_counts[e];
            expert_offsets[e] = running;
            sh_cursor[e] = running;
            running += c;
        }
        expert_offsets[num_experts] = running;
    }
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int eid = static_cast<int>(topk_ids[j]);
        if (eid >= 0 && eid < num_experts) {
            const int pos = atomicAdd(&sh_cursor[eid], 1);
            sorted_job_ids[pos] = j;
        }
    }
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
    int num_experts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int running = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int c = expert_counts[e];
        expert_offsets[e] = running;
        expert_cursor[e] = running;
        running += c;
    }
    expert_offsets[num_experts] = running;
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
}

static inline void launch_group_sort(
    const int32_t* topk_ids,
    int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* expert_cursor,
    int32_t* sorted_job_ids,
    int total_jobs,
    int num_experts,
    cudaStream_t stream) {
    if (num_experts <= SORT_SMEM_MAX_EXPERTS) {
        group_sort_single_cta_kernel<<<1, 256, 0, stream>>>(
            topk_ids, expert_offsets, sorted_job_ids, total_jobs, num_experts);
    } else {
        const int exp_blocks = (num_experts + 255) / 256;
        const int job_blocks = (total_jobs + 255) / 256;
        group_sort_zero_global_kernel<<<exp_blocks, 256, 0, stream>>>(
            expert_counts, num_experts);
        group_sort_count_global_kernel<<<job_blocks, 256, 0, stream>>>(
            topk_ids, expert_counts, total_jobs, num_experts);
        group_sort_prefix_global_kernel<<<1, 1, 0, stream>>>(
            expert_counts, expert_offsets, expert_cursor, num_experts);
        group_sort_scatter_global_kernel<<<job_blocks, 256, 0, stream>>>(
            topk_ids, expert_cursor, sorted_job_ids, total_jobs, num_experts);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Cooperative bank-conflict-free SMEM x tile loader (1024 elems -> 288 float4s)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_x_row_tile_smem(
    const void* __restrict__ x_ptr,
    int64_t row_off,
    int k_base,
    int k_dim,
    int dtype_code,
    bool k_aligned4,
    float4* __restrict__ sh_row,
    int tid) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int f4_idx = tid + pass * MOE_THREADS;
        const int chunk = f4_idx >> 3;
        const int sub = f4_idx & 7;
        const int col = k_base + (f4_idx << 2);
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
        } else if (col < k_dim) {
            v.x = load_typed_f32(x_ptr, row_off + col + 0, dtype_code);
            if (col + 1 < k_dim) v.y = load_typed_f32(x_ptr, row_off + col + 1, dtype_code);
            if (col + 2 < k_dim) v.z = load_typed_f32(x_ptr, row_off + col + 2, dtype_code);
        }
        sh_row[chunk * K_CHUNK_F4_STRIDE + sub] = v;
    }
}

// ---------------------------------------------------------------------------
// NVFP4 inner dot-product primitives
// ---------------------------------------------------------------------------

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

// Decode 8 FP4 weights scaled by sc once, then FMA across up to TILE_M tokens in SMEM.
template <int TILE_M>
__device__ __forceinline__ void fma8_e2m1_tile_m(
    uint32_t w_u32,
    float sc,
    const float4 (* __restrict__ sh_x)[K_TILE_F4_STRIDE],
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
            const float4 xa = sh_x[t][f4_off];
            const float4 xb = sh_x[t][f4_off + 1];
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
            const float4 xa = sh_x[t][f4_off];
            const float4 xb = sh_x[t][f4_off + 1];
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

// ---------------------------------------------------------------------------
// NVFP4 M == 1 kernels: fused gate_up + act, and down projection
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 4)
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
    __shared__ float4 sh_x[K_TILE_F4_STRIDE];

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

    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
        load_x_row_tile_smem(x_ptr, 0, k_base, hidden_size, x_dtype_code, true, sh_x, tid);
        __syncthreads();

        if (row < inter_size) {
            const int col0 = k_base + lane * 32;
            if (col0 + 32 <= hidden_size) {
                const int byte_off = col0 >> 1;
                const int sc_off = col0 >> 4;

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

                {
                    const float4 x0 = sh_x[lane_f4_base + 0];
                    const float4 x1 = sh_x[lane_f4_base + 1];
                    const float4 x2 = sh_x[lane_f4_base + 2];
                    const float4 x3 = sh_x[lane_f4_base + 3];
                    const float dg0 = dot8_e2m1_f4(vg.x, x0, x1) + dot8_e2m1_f4(vg.y, x2, x3);
                    const float du0 = dot8_e2m1_f4(vu.x, x0, x1) + dot8_e2m1_f4(vu.y, x2, x3);
                    acc_g = fmaf(dg0, sg0, acc_g);
                    acc_u = fmaf(du0, su0, acc_u);
                }
                {
                    const float4 x4 = sh_x[lane_f4_base + 4];
                    const float4 x5 = sh_x[lane_f4_base + 5];
                    const float4 x6 = sh_x[lane_f4_base + 6];
                    const float4 x7 = sh_x[lane_f4_base + 7];
                    const float dg1 = dot8_e2m1_f4(vg.z, x4, x5) + dot8_e2m1_f4(vg.w, x6, x7);
                    const float du1 = dot8_e2m1_f4(vu.z, x4, x5) + dot8_e2m1_f4(vu.w, x6, x7);
                    acc_g = fmaf(dg1, sg1, acc_g);
                    acc_u = fmaf(du1, su1, acc_u);
                }
            } else if constexpr (!ALIGNED_32) {
                if (col0 + 16 <= hidden_size) {
                    const int byte_off = col0 >> 1;
                    const int sc_off = col0 >> 4;
                    const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
                    const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
                    const float sg0 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off));
                    const float su0 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off));
                    const float4 x0 = sh_x[lane_f4_base + 0];
                    const float4 x1 = sh_x[lane_f4_base + 1];
                    const float4 x2 = sh_x[lane_f4_base + 2];
                    const float4 x3 = sh_x[lane_f4_base + 3];
                    const float dg0 =
                        dot8_e2m1_f4(vg_lo.x, x0, x1) + dot8_e2m1_f4(vg_lo.y, x2, x3);
                    const float du0 =
                        dot8_e2m1_f4(vu_lo.x, x0, x1) + dot8_e2m1_f4(vu_lo.y, x2, x3);
                    acc_g = fmaf(dg0, sg0, acc_g);
                    acc_u = fmaf(du0, su0, acc_u);
                }
            }
        }
        __syncthreads();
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
}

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
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
        load_x_row_tile_smem(mid_in, mid_row_off, k_base, inter_size, 0, true, sh_x, tid);
        __syncthreads();

        if (row < hidden_size) {
            const int col0 = k_base + lane * 32;
            if (col0 + 32 <= inter_size) {
                const int byte_off = col0 >> 1;
                const int sc_off = col0 >> 4;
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
                    dot8_e2m1_f4(vw.x, sh_x[lane_f4_base + 0], sh_x[lane_f4_base + 1]) +
                    dot8_e2m1_f4(vw.y, sh_x[lane_f4_base + 2], sh_x[lane_f4_base + 3]);
                acc = fmaf(d0, s0, acc);

                const float d1 =
                    dot8_e2m1_f4(vw.z, sh_x[lane_f4_base + 4], sh_x[lane_f4_base + 5]) +
                    dot8_e2m1_f4(vw.w, sh_x[lane_f4_base + 6], sh_x[lane_f4_base + 7]);
                acc = fmaf(d1, s1, acc);
            } else if constexpr (!ALIGNED_32) {
                if (col0 + 16 <= inter_size) {
                    const int byte_off = col0 >> 1;
                    const int sc_off = col0 >> 4;
                    const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
                    const float s0 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off));
                    const float d0 =
                        dot8_e2m1_f4(vw_lo.x, sh_x[lane_f4_base + 0], sh_x[lane_f4_base + 1]) +
                        dot8_e2m1_f4(vw_lo.y, sh_x[lane_f4_base + 2], sh_x[lane_f4_base + 3]);
                    acc = fmaf(d0, s0, acc);
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden_size) {
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            job_out[static_cast<int64_t>(k_slot) * hidden_size + row] = acc * w2_outer_scale[eid];
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 M >= 2 expert-grouped TILE_M=8 single-weight-stream kernels
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 2)
nvfp4_moe_gate_up_grouped_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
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
    __shared__ float4 sh_x[GROUPED_TILE_M][K_TILE_F4_STRIDE];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t row_bytes = static_cast<int64_t>(hidden_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(hidden_size >> 4);
    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int eid = static_cast<int>(blockIdx.y);
         eid < num_experts;
         eid += static_cast<int>(gridDim.y)) {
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
                sh_jobs[tid] = jj;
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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_toks[t]) * hidden_size;
                    load_x_row_tile_smem(
                        x_ptr, row_off, k_base, hidden_size, x_dtype_code, true, sh_x[t], tid);
                }
                __syncthreads();

                if (row < inter_size) {
                    const int col0 = k_base + lane * 32;
                    if (col0 + 32 <= hidden_size) {
                        const int byte_off = col0 >> 1;
                        const int sc_off = col0 >> 4;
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

                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.x, sg0, sh_x, lane_f4_base + 0, n_tile, acc_g);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.y, sg0, sh_x, lane_f4_base + 2, n_tile, acc_g);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.z, sg1, sh_x, lane_f4_base + 4, n_tile, acc_g);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vg.w, sg1, sh_x, lane_f4_base + 6, n_tile, acc_g);

                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.x, su0, sh_x, lane_f4_base + 0, n_tile, acc_u);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.y, su0, sh_x, lane_f4_base + 2, n_tile, acc_u);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.z, su1, sh_x, lane_f4_base + 4, n_tile, acc_u);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vu.w, su1, sh_x, lane_f4_base + 6, n_tile, acc_u);
                    } else if constexpr (!ALIGNED_32) {
                        if (col0 + 16 <= hidden_size) {
                            const int byte_off = col0 >> 1;
                            const int sc_off = col0 >> 4;
                            const uint2 vg_lo = ldg_weight_u2(wg_row + byte_off);
                            const uint2 vu_lo = ldg_weight_u2(wu_row + byte_off);
                            const float sg0 = fp8_e4m3fn_to_f32(ldg_u8(sg_row + sc_off));
                            const float su0 = fp8_e4m3fn_to_f32(ldg_u8(su_row + sc_off));
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vg_lo.x, sg0, sh_x, lane_f4_base + 0, n_tile, acc_g);
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vg_lo.y, sg0, sh_x, lane_f4_base + 2, n_tile, acc_g);
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vu_lo.x, su0, sh_x, lane_f4_base + 0, n_tile, acc_u);
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vu_lo.y, su0, sh_x, lane_f4_base + 2, n_tile, acc_u);
                        }
                    }
                }
                __syncthreads();
            }

            if (row < inter_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float g_sum = warp_sum_f32(acc_g[t]);
                    const float u_sum = warp_sum_f32(acc_u[t]);
                    if (lane == 0) {
                        const int64_t job_idx = static_cast<int64_t>(sh_jobs[t]);
                        mid_out[job_idx * inter_size + row] = apply_act_mul<ACT_KIND>(
                            g_sum * outer_s, u_sum * outer_s, gate_cap, up_cap);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <bool ALIGNED_32>
__global__ void __launch_bounds__(MOE_THREADS, 2)
nvfp4_moe_down_grouped_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_outer_scale,
    float* __restrict__ job_out,
    int num_experts,
    int hidden_size,
    int inter_size) {
    __shared__ float4 sh_x[GROUPED_TILE_M][K_TILE_F4_STRIDE];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t row_bytes = static_cast<int64_t>(inter_size >> 1);
    const int64_t row_scales = static_cast<int64_t>(inter_size >> 4);
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int eid = static_cast<int>(blockIdx.y);
         eid < num_experts;
         eid += static_cast<int>(gridDim.y)) {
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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_jobs[t]) * inter_size;
                    load_x_row_tile_smem(
                        mid_in, row_off, k_base, inter_size, 0, true, sh_x[t], tid);
                }
                __syncthreads();

                if (row < hidden_size) {
                    const int col0 = k_base + lane * 32;
                    if (col0 + 32 <= inter_size) {
                        const int byte_off = col0 >> 1;
                        const int sc_off = col0 >> 4;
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

                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.x, s0, sh_x, lane_f4_base + 0, n_tile, acc);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.y, s0, sh_x, lane_f4_base + 2, n_tile, acc);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.z, s1, sh_x, lane_f4_base + 4, n_tile, acc);
                        fma8_e2m1_tile_m<GROUPED_TILE_M>(vw.w, s1, sh_x, lane_f4_base + 6, n_tile, acc);
                    } else if constexpr (!ALIGNED_32) {
                        if (col0 + 16 <= inter_size) {
                            const int byte_off = col0 >> 1;
                            const int sc_off = col0 >> 4;
                            const uint2 vw_lo = ldg_weight_u2(w_row + byte_off);
                            const float s0 = fp8_e4m3fn_to_f32(ldg_u8(s_row + sc_off));
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vw_lo.x, s0, sh_x, lane_f4_base + 0, n_tile, acc);
                            fma8_e2m1_tile_m<GROUPED_TILE_M>(
                                vw_lo.y, s0, sh_x, lane_f4_base + 2, n_tile, acc);
                        }
                    }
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
}

// ---------------------------------------------------------------------------
// MXFP8 inner dot-product primitives (FP8 E4M3FN weights + UE8M0 block scale)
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
    const float4 (* __restrict__ sh_x)[K_TILE_F4_STRIDE],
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
            const float4 xv = sh_x[t][f4_off];
            float a = acc[t];
            a = fmaf(w0, xv.x, a);
            a = fmaf(w1, xv.y, a);
            a = fmaf(w2, xv.z, a);
            a = fmaf(w3, xv.w, a);
            acc[t] = a;
        }
    } else {
        for (int t = 0; t < n_tile; ++t) {
            const float4 xv = sh_x[t][f4_off];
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
    const float4 (* __restrict__ sh_x)[K_TILE_F4_STRIDE],
    int f4_base,
    int rem,
    int n_tile,
    float* __restrict__ acc) {
    for (int i = 0; i < rem; ++i) {
        const float wv = fp8_e4m3fn_to_f32(ldg_u8(w_ptr + i)) * sc;
        const int f4_idx = f4_base + (i >> 2);
        const int lane4 = i & 3;
        for (int t = 0; t < n_tile; ++t) {
            const float4 xv = sh_x[t][f4_idx];
            const float x_elem =
                (lane4 == 0) ? xv.x : ((lane4 == 1) ? xv.y : ((lane4 == 2) ? xv.z : xv.w));
            acc[t] = fmaf(wv, x_elem, acc[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// MXFP8 M == 1 kernels: fused gate_up + act, and down projection
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 4)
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
    __shared__ float4 sh_x[K_TILE_F4_STRIDE];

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
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int k_base = 0; k_base < hidden_size; k_base += K_TILE) {
        load_x_row_tile_smem(x_ptr, 0, k_base, hidden_size, x_dtype_code, k_aligned4, sh_x, tid);
        __syncthreads();

        if (row < inter_size) {
            const int col0 = k_base + lane * 32;
            if (col0 < hidden_size) {
                const int sc_col = col0 >> 5;
                const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
                const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));

                bool handled_vec = false;
                if constexpr (ALIGNED_16) {
                    if (col0 + 32 <= hidden_size) {
                        const uint4 vg0 = ldg_weight_u4(wg_row + col0);
                        const uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
                        const uint4 vu0 = ldg_weight_u4(wu_row + col0);
                        const uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);

                        float dg = 0.0f;
                        float du = 0.0f;
                        {
                            const float4 x0 = sh_x[lane_f4_base + 0];
                            const float4 x1 = sh_x[lane_f4_base + 1];
                            const float4 x2 = sh_x[lane_f4_base + 2];
                            const float4 x3 = sh_x[lane_f4_base + 3];
                            dg += dot4_fp8_f4(vg0.x, x0) + dot4_fp8_f4(vg0.y, x1) +
                                  dot4_fp8_f4(vg0.z, x2) + dot4_fp8_f4(vg0.w, x3);
                            du += dot4_fp8_f4(vu0.x, x0) + dot4_fp8_f4(vu0.y, x1) +
                                  dot4_fp8_f4(vu0.z, x2) + dot4_fp8_f4(vu0.w, x3);
                        }
                        {
                            const float4 x4 = sh_x[lane_f4_base + 4];
                            const float4 x5 = sh_x[lane_f4_base + 5];
                            const float4 x6 = sh_x[lane_f4_base + 6];
                            const float4 x7 = sh_x[lane_f4_base + 7];
                            dg += dot4_fp8_f4(vg1.x, x4) + dot4_fp8_f4(vg1.y, x5) +
                                  dot4_fp8_f4(vg1.z, x6) + dot4_fp8_f4(vg1.w, x7);
                            du += dot4_fp8_f4(vu1.x, x4) + dot4_fp8_f4(vu1.y, x5) +
                                  dot4_fp8_f4(vu1.z, x6) + dot4_fp8_f4(vu1.w, x7);
                        }
                        acc_g = fmaf(dg, sg, acc_g);
                        acc_u = fmaf(du, su, acc_u);
                        handled_vec = true;
                    }
                }
                if (!handled_vec) {
                    int rem = hidden_size - col0;
                    if (rem > 32) rem = 32;
                    const float dg = dot_tail_fp8_m1(wg_row + col0, sh_x + lane_f4_base, rem);
                    const float du = dot_tail_fp8_m1(wu_row + col0, sh_x + lane_f4_base, rem);
                    acc_g = fmaf(dg, sg, acc_g);
                    acc_u = fmaf(du, su, acc_u);
                }
            }
        }
        __syncthreads();
    }

    if (row < inter_size) {
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            mid_out[static_cast<int64_t>(k_slot) * inter_size + row] =
                apply_act_mul<ACT_KIND>(acc_g, acc_u, gate_cap, up_cap);
        }
    }
}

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
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    float acc = 0.0f;

    for (int k_base = 0; k_base < inter_size; k_base += K_TILE) {
        load_x_row_tile_smem(mid_in, mid_row_off, k_base, inter_size, 0, k_aligned4, sh_x, tid);
        __syncthreads();

        if (row < hidden_size) {
            const int col0 = k_base + lane * 32;
            if (col0 < inter_size) {
                const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
                bool handled_vec = false;
                if constexpr (ALIGNED_16) {
                    if (col0 + 32 <= inter_size) {
                        const uint4 vw0 = ldg_weight_u4(w_row + col0);
                        const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
                        float d =
                            dot4_fp8_f4(vw0.x, sh_x[lane_f4_base + 0]) +
                            dot4_fp8_f4(vw0.y, sh_x[lane_f4_base + 1]) +
                            dot4_fp8_f4(vw0.z, sh_x[lane_f4_base + 2]) +
                            dot4_fp8_f4(vw0.w, sh_x[lane_f4_base + 3]) +
                            dot4_fp8_f4(vw1.x, sh_x[lane_f4_base + 4]) +
                            dot4_fp8_f4(vw1.y, sh_x[lane_f4_base + 5]) +
                            dot4_fp8_f4(vw1.z, sh_x[lane_f4_base + 6]) +
                            dot4_fp8_f4(vw1.w, sh_x[lane_f4_base + 7]);
                        acc = fmaf(d, sc, acc);
                        handled_vec = true;
                    }
                }
                if (!handled_vec) {
                    int rem = inter_size - col0;
                    if (rem > 32) rem = 32;
                    const float d = dot_tail_fp8_m1(w_row + col0, sh_x + lane_f4_base, rem);
                    acc = fmaf(d, sc, acc);
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden_size) {
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            job_out[static_cast<int64_t>(k_slot) * hidden_size + row] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// MXFP8 M >= 2 expert-grouped TILE_M=8 single-weight-stream kernels
// ---------------------------------------------------------------------------

template <int ACT_KIND, bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 2)
mxfp8_moe_gate_up_grouped_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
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
    __shared__ float4 sh_x[GROUPED_TILE_M][K_TILE_F4_STRIDE];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];
    __shared__ int32_t sh_toks[GROUPED_TILE_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const int64_t exp_rows = static_cast<int64_t>(2) * inter_size;
    const bool k_aligned4 = ((hidden_size & 3) == 0);
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int eid = static_cast<int>(blockIdx.y);
         eid < num_experts;
         eid += static_cast<int>(gridDim.y)) {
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
                sh_jobs[tid] = jj;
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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_toks[t]) * hidden_size;
                    load_x_row_tile_smem(
                        x_ptr, row_off, k_base, hidden_size, x_dtype_code, k_aligned4, sh_x[t], tid);
                }
                __syncthreads();

                if (row < inter_size) {
                    const int col0 = k_base + lane * 32;
                    if (col0 < hidden_size) {
                        const int sc_col = col0 >> 5;
                        const float sg = ue8m0_to_f32(ldg_u8(sg_row + sc_col));
                        const float su = ue8m0_to_f32(ldg_u8(su_row + sc_col));

                        bool handled_vec = false;
                        if constexpr (ALIGNED_16) {
                            if (col0 + 32 <= hidden_size) {
                                const uint4 vg0 = ldg_weight_u4(wg_row + col0);
                                const uint4 vg1 = ldg_weight_u4(wg_row + col0 + 16);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.x, sg, sh_x, lane_f4_base + 0, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.y, sg, sh_x, lane_f4_base + 1, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.z, sg, sh_x, lane_f4_base + 2, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg0.w, sg, sh_x, lane_f4_base + 3, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.x, sg, sh_x, lane_f4_base + 4, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.y, sg, sh_x, lane_f4_base + 5, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.z, sg, sh_x, lane_f4_base + 6, n_tile, acc_g);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vg1.w, sg, sh_x, lane_f4_base + 7, n_tile, acc_g);

                                const uint4 vu0 = ldg_weight_u4(wu_row + col0);
                                const uint4 vu1 = ldg_weight_u4(wu_row + col0 + 16);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.x, su, sh_x, lane_f4_base + 0, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.y, su, sh_x, lane_f4_base + 1, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.z, su, sh_x, lane_f4_base + 2, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu0.w, su, sh_x, lane_f4_base + 3, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.x, su, sh_x, lane_f4_base + 4, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.y, su, sh_x, lane_f4_base + 5, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.z, su, sh_x, lane_f4_base + 6, n_tile, acc_u);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vu1.w, su, sh_x, lane_f4_base + 7, n_tile, acc_u);
                                handled_vec = true;
                            }
                        }
                        if (!handled_vec) {
                            int rem = hidden_size - col0;
                            if (rem > 32) rem = 32;
                            fma_tail_fp8_tile_m<GROUPED_TILE_M>(
                                wg_row + col0, sg, sh_x, lane_f4_base, rem, n_tile, acc_g);
                            fma_tail_fp8_tile_m<GROUPED_TILE_M>(
                                wu_row + col0, su, sh_x, lane_f4_base, rem, n_tile, acc_u);
                        }
                    }
                }
                __syncthreads();
            }

            if (row < inter_size) {
                for (int t = 0; t < n_tile; ++t) {
                    const float g_sum = warp_sum_f32(acc_g[t]);
                    const float u_sum = warp_sum_f32(acc_u[t]);
                    if (lane == 0) {
                        const int64_t job_idx = static_cast<int64_t>(sh_jobs[t]);
                        mid_out[job_idx * inter_size + row] =
                            apply_act_mul<ACT_KIND>(g_sum, u_sum, gate_cap, up_cap);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <bool ALIGNED_16>
__global__ void __launch_bounds__(MOE_THREADS, 2)
mxfp8_moe_down_grouped_kernel(
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_job_ids,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ job_out,
    int num_experts,
    int hidden_size,
    int inter_size,
    int scale_rows,
    int scale_cols,
    int scale_row_shift) {
    __shared__ float4 sh_x[GROUPED_TILE_M][K_TILE_F4_STRIDE];
    __shared__ int32_t sh_jobs[GROUPED_TILE_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + warp_id;

    const bool k_aligned4 = ((inter_size & 3) == 0);
    const int lane_f4_base = lane * K_CHUNK_F4_STRIDE;

    for (int eid = static_cast<int>(blockIdx.y);
         eid < num_experts;
         eid += static_cast<int>(gridDim.y)) {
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
                for (int t = 0; t < n_tile; ++t) {
                    const int64_t row_off = static_cast<int64_t>(sh_jobs[t]) * inter_size;
                    load_x_row_tile_smem(
                        mid_in, row_off, k_base, inter_size, 0, k_aligned4, sh_x[t], tid);
                }
                __syncthreads();

                if (row < hidden_size) {
                    const int col0 = k_base + lane * 32;
                    if (col0 < inter_size) {
                        const float sc = ue8m0_to_f32(ldg_u8(s_row + (col0 >> 5)));
                        bool handled_vec = false;
                        if constexpr (ALIGNED_16) {
                            if (col0 + 32 <= inter_size) {
                                const uint4 vw0 = ldg_weight_u4(w_row + col0);
                                const uint4 vw1 = ldg_weight_u4(w_row + col0 + 16);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.x, sc, sh_x, lane_f4_base + 0, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.y, sc, sh_x, lane_f4_base + 1, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.z, sc, sh_x, lane_f4_base + 2, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw0.w, sc, sh_x, lane_f4_base + 3, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.x, sc, sh_x, lane_f4_base + 4, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.y, sc, sh_x, lane_f4_base + 5, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.z, sc, sh_x, lane_f4_base + 6, n_tile, acc);
                                fma4_fp8_tile_m<GROUPED_TILE_M>(vw1.w, sc, sh_x, lane_f4_base + 7, n_tile, acc);
                                handled_vec = true;
                            }
                        }
                        if (!handled_vec) {
                            int rem = inter_size - col0;
                            if (rem > 32) rem = 32;
                            fma_tail_fp8_tile_m<GROUPED_TILE_M>(
                                w_row + col0, sc, sh_x, lane_f4_base, rem, n_tile, acc);
                        }
                    }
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
}

// ---------------------------------------------------------------------------
// Deterministic ascending-expert PSR weighted reduction kernel
// ---------------------------------------------------------------------------

template <bool DETERMINISTIC_PSR>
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
                const float w = topk_weights[row_base + k];
                const float v = job_out[(row_base + k) * hidden_size + h];
                acc += w * v;
            }
        }

        store_typed_f32(y_out, static_cast<int64_t>(m) * hidden_size + h, acc, out_dtype_code);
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
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_moe_gate_up_m1_kernel<0, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_moe_gate_up_m1_kernel<1, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_moe_gate_up_m1_kernel<2, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_moe_gate_up_m1_kernel<3, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_packed, w13_scale, w13_outer_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool ALIGNED_32>
static void dispatch_nvfp4_gate_up_grouped(
    dim3 grid,
    const void* x_ptr,
    const int32_t* expert_offsets,
    const int32_t* sorted_job_ids,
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
    cudaStream_t stream) {
    if (act_kind == 0) {
        nvfp4_moe_gate_up_grouped_kernel<0, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_packed, w13_scale, w13_outer_scale,
            mid_out, num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        nvfp4_moe_gate_up_grouped_kernel<1, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_packed, w13_scale, w13_outer_scale,
            mid_out, num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        nvfp4_moe_gate_up_grouped_kernel<2, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_packed, w13_scale, w13_outer_scale,
            mid_out, num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    } else {
        nvfp4_moe_gate_up_grouped_kernel<3, ALIGNED_32><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_packed, w13_scale, w13_outer_scale,
            mid_out, num_experts, top_k, inter_size, hidden_size, x_dtype_code, gate_cap, up_cap);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    cudaStream_t stream) {
    if (act_kind == 0) {
        mxfp8_moe_gate_up_m1_kernel<0, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        mxfp8_moe_gate_up_m1_kernel<1, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        mxfp8_moe_gate_up_m1_kernel<2, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        mxfp8_moe_gate_up_m1_kernel<3, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, topk_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool ALIGNED_16>
static void dispatch_mxfp8_gate_up_grouped(
    dim3 grid,
    const void* x_ptr,
    const int32_t* expert_offsets,
    const int32_t* sorted_job_ids,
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
    cudaStream_t stream) {
    if (act_kind == 0) {
        mxfp8_moe_gate_up_grouped_kernel<0, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 1) {
        mxfp8_moe_gate_up_grouped_kernel<1, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else if (act_kind == 2) {
        mxfp8_moe_gate_up_grouped_kernel<2, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    } else {
        mxfp8_moe_gate_up_grouped_kernel<3, ALIGNED_16><<<grid, MOE_THREADS, 0, stream>>>(
            x_ptr, expert_offsets, sorted_job_ids, w13_fp8, w13_scale, mid_out,
            num_experts, top_k, inter_size, hidden_size, scale_rows, scale_cols, scale_row_shift,
            x_dtype_code, gate_cap, up_cap);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    cudaStream_t stream) {
    const int grid_x = (hidden_size + MOE_THREADS - 1) / MOE_THREADS;
    const int grid_y = (batch_m < 65535) ? batch_m : 65535;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    if (deterministic_psr) {
        nvfp4_moe_psr_reduce_kernel<true><<<grid, MOE_THREADS, 0, stream>>>(
            job_out, topk_ids, topk_weights, y_out,
            batch_m, top_k, num_experts, hidden_size, out_dtype_code);
    } else {
        nvfp4_moe_psr_reduce_kernel<false><<<grid, MOE_THREADS, 0, stream>>>(
            job_out, topk_ids, topk_weights, y_out,
            batch_m, top_k, num_experts, hidden_size, out_dtype_code);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool use_grouped = (batch_m >= 2);
    auto ws = acquire_workspace(
        x_c.device(), stream,
        total_jobs * inter_size,
        total_jobs * hidden_size,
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
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (h_aligned32) {
            dispatch_nvfp4_gate_up_m1<true>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        } else {
            dispatch_nvfp4_gate_up_m1<false>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (f_aligned32) {
            nvfp4_moe_down_m1_kernel<true><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr, ids_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        } else {
            nvfp4_moe_down_m1_kernel<false><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr, ids_ptr, w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        launch_group_sort(
            ids_ptr,
            ws.expert_counts.data_ptr<int32_t>(),
            ws.expert_offsets.data_ptr<int32_t>(),
            ws.expert_cursor.data_ptr<int32_t>(),
            ws.sorted_job_ids.data_ptr<int32_t>(),
            static_cast<int>(total_jobs),
            static_cast<int>(num_experts),
            stream);

        const unsigned int grid_y =
            static_cast<unsigned int>((num_experts < 65535) ? num_experts : 65535);
        const dim3 gu_grid(
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            grid_y);
        if (h_aligned32) {
            dispatch_nvfp4_gate_up_grouped<true>(
                gu_grid, x_c.data_ptr(),
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        } else {
            dispatch_nvfp4_gate_up_grouped<false>(
                gu_grid, x_c.data_ptr(),
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w13_p_ptr, w13_s_ptr, w13_os_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            grid_y);
        if (f_aligned32) {
            nvfp4_moe_down_grouped_kernel<true><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr,
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        } else {
            nvfp4_moe_down_grouped_kernel<false><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr,
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w2_p_ptr, w2_s_ptr, w2_os_ptr, job_out_ptr,
                static_cast<int>(num_experts),
                static_cast<int>(hidden_size), static_cast<int>(inter_size));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    launch_psr_reduce(
        job_out_ptr, ids_ptr, tw_ptr, y_out.data_ptr(),
        static_cast<int>(batch_m), static_cast<int>(top_k),
        static_cast<int>(num_experts), static_cast<int>(hidden_size),
        static_cast<int>(out_dtype_code), deterministic_psr, stream);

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
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool use_grouped = (batch_m >= 2);
    auto ws = acquire_workspace(
        x_c.device(), stream,
        total_jobs * inter_size,
        total_jobs * hidden_size,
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
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        } else {
            dispatch_mxfp8_gate_up_m1<false>(
                gu_grid, x_c.data_ptr(), ids_ptr, w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            static_cast<unsigned int>(top_k));
        if (f_aligned16) {
            mxfp8_moe_down_m1_kernel<true><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr, ids_ptr, w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        } else {
            mxfp8_moe_down_m1_kernel<false><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr, ids_ptr, w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        launch_group_sort(
            ids_ptr,
            ws.expert_counts.data_ptr<int32_t>(),
            ws.expert_offsets.data_ptr<int32_t>(),
            ws.expert_cursor.data_ptr<int32_t>(),
            ws.sorted_job_ids.data_ptr<int32_t>(),
            static_cast<int>(total_jobs),
            static_cast<int>(num_experts),
            stream);

        const unsigned int grid_y =
            static_cast<unsigned int>((num_experts < 65535) ? num_experts : 65535);
        const dim3 gu_grid(
            static_cast<unsigned int>((inter_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            grid_y);
        if (h_aligned16) {
            dispatch_mxfp8_gate_up_grouped<true>(
                gu_grid, x_c.data_ptr(),
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        } else {
            dispatch_mxfp8_gate_up_grouped<false>(
                gu_grid, x_c.data_ptr(),
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w13_f_ptr, w13_s_ptr, mid_ptr,
                static_cast<int>(num_experts), static_cast<int>(top_k),
                static_cast<int>(inter_size), static_cast<int>(hidden_size),
                w13_sc_rows, w13_sc_cols, w13_sc_shift,
                x_dtype_code, static_cast<int>(act_kind),
                static_cast<float>(gate_cap), static_cast<float>(up_cap), stream);
        }

        const dim3 dn_grid(
            static_cast<unsigned int>((hidden_size + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
            grid_y);
        if (f_aligned16) {
            mxfp8_moe_down_grouped_kernel<true><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr,
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        } else {
            mxfp8_moe_down_grouped_kernel<false><<<dn_grid, MOE_THREADS, 0, stream>>>(
                mid_ptr,
                ws.expert_offsets.data_ptr<int32_t>(), ws.sorted_job_ids.data_ptr<int32_t>(),
                w2_f_ptr, w2_s_ptr, job_out_ptr,
                static_cast<int>(num_experts),
                static_cast<int>(hidden_size), static_cast<int>(inter_size),
                w2_sc_rows, w2_sc_cols, w2_sc_shift);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    launch_psr_reduce(
        job_out_ptr, ids_ptr, tw_ptr, y_out.data_ptr(),
        static_cast<int>(batch_m), static_cast<int>(top_k),
        static_cast<int>(num_experts), static_cast<int>(hidden_size),
        static_cast<int>(out_dtype_code), deterministic_psr, stream);

    return y_out;
}

void register_nvfp4_moe_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_grouped_moe_nvfp4", &mate_cuda_grouped_moe_nvfp4,
          "Native CUDA grouped top-k NVFP4 MoE FFN (M=1 fast path and M>=2 expert-grouped)",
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
