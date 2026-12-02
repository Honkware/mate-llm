// Native CUDA zero-overhead decode kernels for mate:
//   1. mate_cuda_signed_fwht    - Warp-butterfly FWHT (B=64/128, BF16/FP16/FP32 -> FP32, 0 smem)
//   2. mate_cuda_trellis_gemv   - 2-reg warp-shuffle 64-LUT trellis GEMV (L=8..16, K=1..6, M=1/2/4+)
//   3. mate_cuda_e8_decode_attn - Split-KV GQA E8 KV decode attention (q=4,6,8,12, asymmetric, V-skip)
//   4. mate_cuda_e8_pack_token  - Single-launch GPU E8 KV token encoder/packer (seq_add=1..32+)
//   5. mate_cuda_e8_rotate      - Fused warp-register FWHT + SO(4) rotation (D=64/128/256, 0 smem)
//   6. mate_cuda_rmsnorm_fwht   - Fused single-launch RMSNorm + signs_in + warp-butterfly FWHT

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
#include <vector>

namespace mate_cuda {

// ---------------------------------------------------------------------------
// Scalar conversion helpers (compile cleanly on SM 75..100)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(int8_t v) { return static_cast<float>(v); }

__device__ __forceinline__ void store_typed_out(
    void* __restrict__ out_ptr, int64_t idx, float val, int out_dtype_code) {
    if (out_dtype_code == 0) {
        reinterpret_cast<float*>(out_ptr)[idx] = val;
    } else if (out_dtype_code == 1) {
        reinterpret_cast<__half*>(out_ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(out_ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ float load_rms_typed(
    const void* __restrict__ ptr, int64_t idx, int rms_dtype_code) {
    if (rms_dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (rms_dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

__device__ __forceinline__ void store_rms_typed(
    void* __restrict__ ptr, int64_t idx, float val, int rms_dtype_code) {
    if (rms_dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (rms_dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

static inline int scalar_type_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType code_to_scalar_type(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=fp32, 1=fp16, 2=bf16)");
    return torch::kFloat32;
}

// ===========================================================================
// Kernel 1: mate_cuda_signed_fwht
//   1 warp (32 lanes) per 64-dim (2 elems/lane) or 128-dim (4 elems/lane)
//   subspace block. Pure register warp-butterfly (__shfl_xor_sync), 0 smem.
// ===========================================================================

__device__ __forceinline__ void store_fwht_pair(
    float* __restrict__ base, int lane, float v0, float v1) {
    reinterpret_cast<float2*>(base)[lane] = make_float2(v0, v1);
}

__device__ __forceinline__ void store_fwht_pair(
    __half* __restrict__ base, int lane, float v0, float v1) {
    reinterpret_cast<__half2*>(base)[lane] = __floats2half2_rn(v0, v1);
}

__device__ __forceinline__ void store_fwht_pair(
    __nv_bfloat16* __restrict__ base, int lane, float v0, float v1) {
    reinterpret_cast<__nv_bfloat162*>(base)[lane] = __floats2bfloat162_rn(v0, v1);
}

__device__ __forceinline__ void store_fwht_quad(
    float* __restrict__ base, int lane, float v0, float v1, float v2, float v3) {
    reinterpret_cast<float4*>(base)[lane] = make_float4(v0, v1, v2, v3);
}

__device__ __forceinline__ void store_fwht_quad(
    __half* __restrict__ base, int lane, float v0, float v1, float v2, float v3) {
    __half2* p = reinterpret_cast<__half2*>(base);
    p[lane * 2 + 0] = __floats2half2_rn(v0, v1);
    p[lane * 2 + 1] = __floats2half2_rn(v2, v3);
}

__device__ __forceinline__ void store_fwht_quad(
    __nv_bfloat16* __restrict__ base, int lane, float v0, float v1, float v2, float v3) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(base);
    p[lane * 2 + 0] = __floats2bfloat162_rn(v0, v1);
    p[lane * 2 + 1] = __floats2bfloat162_rn(v2, v3);
}

template <typename InT, typename SignT, typename OutT, int SUBSPACE_DIM, bool INVERSE>
__global__ void signed_fwht_kernel(
    const InT* __restrict__ x_in,
    const SignT* __restrict__ signs_in,
    OutT* __restrict__ x_out,
    int64_t total_groups,
    int n_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp_global =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp_global >= total_groups) {
        return;
    }

    const int64_t m = grp_global / n_groups;
    const int g = static_cast<int>(grp_global - m * n_groups);
    const int col_base = g * SUBSPACE_DIM;
    const int64_t row_off =
        m * (static_cast<int64_t>(n_groups) * SUBSPACE_DIM) + col_base;

    if constexpr (SUBSPACE_DIM == 64) {
        const int i0 = lane * 2;
        const int i1 = i0 + 1;
        float v0 = to_f32(x_in[row_off + i0]);
        float v1 = to_f32(x_in[row_off + i1]);
        const float s0 = to_f32(signs_in[col_base + i0]);
        const float s1 = to_f32(signs_in[col_base + i1]);

        if constexpr (!INVERSE) {
            v0 *= s0;
            v1 *= s1;
        }

        // Stage 0 (stride 1, in-register)
        {
            const float a = v0 + v1;
            const float b = v0 - v1;
            v0 = a;
            v1 = b;
        }

        // Stages 1..5 (stride 2..32, warp-shuffle butterfly)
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

        if constexpr (INVERSE) {
            v0 *= s0;
            v1 *= s1;
        }

        store_fwht_pair(x_out + row_off, lane, v0, v1);
    } else {
        // SUBSPACE_DIM == 128 (4 elements per lane)
        const int i0 = lane * 4;
        float v0 = to_f32(x_in[row_off + i0 + 0]);
        float v1 = to_f32(x_in[row_off + i0 + 1]);
        float v2 = to_f32(x_in[row_off + i0 + 2]);
        float v3 = to_f32(x_in[row_off + i0 + 3]);

        const float s0 = to_f32(signs_in[col_base + i0 + 0]);
        const float s1 = to_f32(signs_in[col_base + i0 + 1]);
        const float s2 = to_f32(signs_in[col_base + i0 + 2]);
        const float s3 = to_f32(signs_in[col_base + i0 + 3]);

        if constexpr (!INVERSE) {
            v0 *= s0;
            v1 *= s1;
            v2 *= s2;
            v3 *= s3;
        }

        // Stage 0 (stride 1) + Stage 1 (stride 2) in registers
        {
            const float t0 = v0 + v1;
            const float t1 = v0 - v1;
            const float t2 = v2 + v3;
            const float t3 = v2 - v3;
            v0 = t0 + t2;
            v2 = t0 - t2;
            v1 = t1 + t3;
            v3 = t1 - t3;
        }

        // Stages 2..6 (stride 4..64, warp-shuffle butterfly)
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

        if constexpr (INVERSE) {
            v0 *= s0;
            v1 *= s1;
            v2 *= s2;
            v3 *= s3;
        }

        store_fwht_quad(x_out + row_off, lane, v0, v1, v2, v3);
    }
}

template <typename InT, typename SignT, typename OutT>
static void dispatch_signed_fwht_dim(
    const InT* x_ptr,
    const SignT* s_ptr,
    OutT* out_ptr,
    int64_t total_groups,
    int n_groups,
    int64_t subspace_dim,
    bool inverse,
    cudaStream_t stream) {
    const int threads = (total_groups <= 256) ? 32 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid = static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);

    if (subspace_dim == 128) {
        if (inverse) {
            signed_fwht_kernel<InT, SignT, OutT, 128, true><<<grid, threads, 0, stream>>>(
                x_ptr, s_ptr, out_ptr, total_groups, n_groups);
        } else {
            signed_fwht_kernel<InT, SignT, OutT, 128, false><<<grid, threads, 0, stream>>>(
                x_ptr, s_ptr, out_ptr, total_groups, n_groups);
        }
    } else {
        if (inverse) {
            signed_fwht_kernel<InT, SignT, OutT, 64, true><<<grid, threads, 0, stream>>>(
                x_ptr, s_ptr, out_ptr, total_groups, n_groups);
        } else {
            signed_fwht_kernel<InT, SignT, OutT, 64, false><<<grid, threads, 0, stream>>>(
                x_ptr, s_ptr, out_ptr, total_groups, n_groups);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, typename SignT>
static void dispatch_signed_fwht_out(
    const InT* x_ptr,
    const SignT* s_ptr,
    torch::Tensor& out,
    int64_t total_groups,
    int n_groups,
    int64_t subspace_dim,
    bool inverse,
    cudaStream_t stream) {
    if (out.scalar_type() == torch::kFloat32) {
        dispatch_signed_fwht_dim<InT, SignT, float>(
            x_ptr, s_ptr, out.data_ptr<float>(),
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else if (out.scalar_type() == torch::kFloat16) {
        dispatch_signed_fwht_dim<InT, SignT, __half>(
            x_ptr, s_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else if (out.scalar_type() == torch::kBFloat16) {
        dispatch_signed_fwht_dim<InT, SignT, __nv_bfloat16>(
            x_ptr, s_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else {
        TORCH_CHECK(false, "out must be float32, float16, or bfloat16");
    }
}

template <typename InT>
static void dispatch_signed_fwht_sign(
    const InT* x_ptr,
    const torch::Tensor& signs_in,
    torch::Tensor& out,
    int64_t total_groups,
    int n_groups,
    int64_t subspace_dim,
    bool inverse,
    cudaStream_t stream) {
    if (signs_in.scalar_type() == torch::kChar) {
        dispatch_signed_fwht_out<InT, int8_t>(
            x_ptr,
            signs_in.data_ptr<int8_t>(),
            out,
            total_groups,
            n_groups,
            subspace_dim,
            inverse,
            stream);
    } else if (signs_in.scalar_type() == torch::kFloat32) {
        dispatch_signed_fwht_out<InT, float>(
            x_ptr,
            signs_in.data_ptr<float>(),
            out,
            total_groups,
            n_groups,
            subspace_dim,
            inverse,
            stream);
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
}

torch::Tensor mate_cuda_signed_fwht(
    torch::Tensor x,
    torch::Tensor signs_in,
    int64_t subspace_dim,
    bool inverse,
    int64_t out_dtype_code = 0) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(signs_in.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");

    const int64_t padded_in = x.size(-1);
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "x last dim must be divisible by subspace_dim");
    TORCH_CHECK(signs_in.numel() == padded_in,
                "signs_in length must match padded_in");

    const c10::ScalarType out_st = code_to_scalar_type(out_dtype_code);

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto signs_c = signs_in.contiguous();
    auto out = torch::empty(x_c.sizes(), x_c.options().dtype(out_st));

    const int64_t total_elems = x_c.numel();
    if (total_elems == 0) {
        return out;
    }

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    const int64_t batch_m = total_elems / padded_in;
    const int64_t total_groups = batch_m * n_groups;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        dispatch_signed_fwht_sign<float>(
            x_c.data_ptr<float>(), signs_c, out,
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        dispatch_signed_fwht_sign<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            signs_c, out,
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch_signed_fwht_sign<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            signs_c, out,
            total_groups, n_groups, subspace_dim, inverse, stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return out;
}

// ===========================================================================
// Kernel 2: mate_cuda_trellis_gemv
//   - 4 warps (128 threads) per block, 1 warp per tile-row block p.
//   - 2-register 64-entry warp-shuffle LUT (__shfl_sync), zero LUT smem,
//     supports arbitrary trellis_depth in [8, 16] and bits in [1, 6].
//   - 100% coalesced uint32 HBM staging into exact-sized odd-stride smem.
//   - 5-step __shfl_down_sync warp reduction (zero smem reduction barriers).
//   - Zero-spill M_CHUNK in {1, 2, 4} template specializations with
//     __launch_bounds__(128, 4) and hoisted float4 x_rot loads.
// ===========================================================================

static constexpr int GEMV_WARPS_PER_BLOCK = 4;
static constexpr int GEMV_BLOCK_THREADS = 128;

__device__ __forceinline__ float decode_cptc_warp(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    float lut_lo,
    float lut_hi) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;
    const bool is_neg = (idx >= 64u);
    const uint32_t fold = is_neg ? (126u - idx) : idx;
    const int src_lane = static_cast<int>(fold & 31u);
    const float v_lo = __shfl_sync(0xFFFFFFFFu, lut_lo, src_lane);
    const float v_hi = __shfl_sync(0xFFFFFFFFu, lut_hi, src_lane);
    const float val = (fold < 32u) ? v_lo : v_hi;
    return is_neg ? -val : val;
}

template <int BITS>
__device__ __forceinline__ void stage_packed_warp(
    const uint32_t* __restrict__ packed_u32,
    uint32_t* __restrict__ sh_warp,
    int64_t base_u32,
    int n_stage,
    int lane) {
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int STRIDE_U32 = WORDS_PER_TILE + 1;
    const int stage_words = n_stage * WORDS_PER_TILE;

    if constexpr (BITS == 4) {
        int t_id = 0;
        for (int i = lane; i < stage_words; i += 32) {
            sh_warp[t_id * STRIDE_U32 + lane] = packed_u32[base_u32 + i];
            t_id += 1;
        }
    } else if constexpr (BITS == 3) {
        int t_id = 0;
        int w_in = lane;
        if (w_in >= 24) {
            t_id = 1;
            w_in -= 24;
        }
        for (int i = lane; i < stage_words; i += 32) {
            sh_warp[t_id * STRIDE_U32 + w_in] = packed_u32[base_u32 + i];
            t_id += 1;
            w_in += 8;
            if (w_in >= 24) {
                t_id += 1;
                w_in -= 24;
            }
        }
    } else if constexpr (BITS == 2) {
        int t_id = lane >> 4;
        const int w_in = lane & 15;
        for (int i = lane; i < stage_words; i += 32) {
            sh_warp[t_id * STRIDE_U32 + w_in] = packed_u32[base_u32 + i];
            t_id += 2;
        }
    } else if constexpr (BITS == 1) {
        int t_id = lane >> 3;
        const int w_in = lane & 7;
        for (int i = lane; i < stage_words; i += 32) {
            sh_warp[t_id * STRIDE_U32 + w_in] = packed_u32[base_u32 + i];
            t_id += 4;
        }
    } else {
        for (int i = lane; i < stage_words; i += 32) {
            const int t_id = i / WORDS_PER_TILE;
            const int w_in = i - t_id * WORDS_PER_TILE;
            sh_warp[t_id * STRIDE_U32 + w_in] = packed_u32[base_u32 + i];
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

template <int SUBSPACE_DIM, int BITS, int M_CHUNK>
__global__ void __launch_bounds__(GEMV_BLOCK_THREADS, 4)
trellis_gemv_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ packed_u32,
    const float* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    void* __restrict__ y_out,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;  // 2 for B=128, 4 for B=64
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int ROW_WORDS = WORDS_PER_TILE / TILE_ROWS;
    constexpr int STRIDE_U32 = WORDS_PER_TILE + 1;
    constexpr int STAGE_TILES = (BITS <= 4) ? 32 : 16;
    constexpr int WARP_SMEM_U32 = STAGE_TILES * STRIDE_U32;
    constexpr int SUBSPACE_F4 = SUBSPACE_DIM >> 2;

    __shared__ uint32_t sh_packed[GEMV_WARPS_PER_BLOCK * WARP_SMEM_U32];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int p = static_cast<int>(blockIdx.x) * GEMV_WARPS_PER_BLOCK + w;
    if (p >= total_blocks) {
        return;  // warp-uniform exit; warps are completely independent
    }

    uint32_t* sh_warp = sh_packed + w * WARP_SMEM_U32;

    // 2-register 64-entry LUT distributed across the 32 lanes of this warp.
    const float lut_lo = lut_f32[lane];
    const float lut_hi = lut_f32[lane + 32];

    const int row_base = p * TILE_ROWS;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const float4* __restrict__ x_rot_f4 = reinterpret_cast<const float4*>(x_rot);

    if constexpr (M_CHUNK == 1) {
        float parts[TILE_ROWS];
        #pragma unroll
        for (int rr = 0; rr < TILE_ROWS; ++rr) {
            parts[rr] = 0.0f;
        }

        for (int g_base = 0; g_base < n_groups; g_base += STAGE_TILES) {
            int n_stage = n_groups - g_base;
            if (n_stage > STAGE_TILES) n_stage = STAGE_TILES;

            const int64_t base_u32 =
                (static_cast<int64_t>(p) * n_groups + g_base) * WORDS_PER_TILE;
            stage_packed_warp<BITS>(packed_u32, sh_warp, base_u32, n_stage, lane);
            __syncwarp();

            // Keep all 32 lanes convergent through __shfl_sync LUT lookups.
            const bool active = (lane < n_stage);
            const int safe_lane = active ? lane : 0;
            const int g = g_base + safe_lane;
            const float scale = active
                ? tile_scales[static_cast<int64_t>(p) * n_groups + g]
                : 0.0f;
            const float4* __restrict__ xm_f4 =
                x_rot_f4 + static_cast<int64_t>(g) * SUBSPACE_F4;
            const uint32_t* sh_tile = sh_warp + safe_lane * STRIDE_U32;

            // Tail-biting initial state for each row in this tile.
            uint64_t bb[TILE_ROWS];
            #pragma unroll
            for (int rr = 0; rr < TILE_ROWS; ++rr) {
                const int prev_word_idx =
                    (rr == 0) ? (WORDS_PER_TILE - 1) : (rr * ROW_WORDS - 1);
                const uint32_t prev_w = sh_tile[prev_word_idx];
                const uint32_t st = (m_bits > 0) ? (prev_w >> (32 - m_bits)) : 0u;
                bb[rr] = static_cast<uint64_t>(st);
            }

            float dots[TILE_ROWS];
            #pragma unroll
            for (int rr = 0; rr < TILE_ROWS; ++rr) {
                dots[rr] = 0.0f;
            }

            int avail = m_bits;
            int w_local = 0;

            for (int c4 = 0; c4 < SUBSPACE_F4; ++c4) {
                if (avail <= 32 && w_local < ROW_WORDS) {
                    #pragma unroll
                    for (int rr = 0; rr < TILE_ROWS; ++rr) {
                        bb[rr] |= static_cast<uint64_t>(sh_tile[rr * ROW_WORDS + w_local]) << avail;
                    }
                    avail += 32;
                    w_local += 1;
                }

                const float4 xv = xm_f4[c4];

                #pragma unroll
                for (int rr = 0; rr < TILE_ROWS; ++rr) {
                    if (row_base + rr < out_features) {
                        const uint64_t cur = bb[rr];
                        bb[rr] = cur >> (4 * BITS);
                        const uint32_t q0 = static_cast<uint32_t>(cur) & u_mask;
                        const uint32_t q1 = static_cast<uint32_t>(cur >> BITS) & u_mask;
                        const uint32_t q2 = static_cast<uint32_t>(cur >> (2 * BITS)) & u_mask;
                        const uint32_t q3 = static_cast<uint32_t>(cur >> (3 * BITS)) & u_mask;

                        const float w0 = decode_cptc_warp(q0, a0, a1, lut_lo, lut_hi);
                        const float w1 = decode_cptc_warp(q1, a0, a1, lut_lo, lut_hi);
                        const float w2 = decode_cptc_warp(q2, a0, a1, lut_lo, lut_hi);
                        const float w3 = decode_cptc_warp(q3, a0, a1, lut_lo, lut_hi);

                        dots[rr] = fmaf(xv.x, w0, dots[rr]);
                        dots[rr] = fmaf(xv.y, w1, dots[rr]);
                        dots[rr] = fmaf(xv.z, w2, dots[rr]);
                        dots[rr] = fmaf(xv.w, w3, dots[rr]);
                    }
                }
                avail -= 4 * BITS;
            }

            if (active) {
                #pragma unroll
                for (int rr = 0; rr < TILE_ROWS; ++rr) {
                    if (row_base + rr < out_features) {
                        parts[rr] = fmaf(dots[rr], scale, parts[rr]);
                    }
                }
            }
            __syncwarp();
        }

        #pragma unroll
        for (int rr = 0; rr < TILE_ROWS; ++rr) {
            if (row_base + rr < out_features) {
                const float sum_v = warp_reduce_sum(parts[rr]);
                if (lane == 0) {
                    store_typed_out(y_out, row_base + rr, sum_v, out_dtype_code);
                }
            }
        }
    } else {
        // Zero-spill M_CHUNK in {2, 4} single-HBM-read batched path (chunks by M_CHUNK for M > M_CHUNK).
        const int64_t stride_f4 = static_cast<int64_t>(padded_in >> 2);

        for (int m_base = 0; m_base < batch_m; m_base += M_CHUNK) {
            int m_cnt = batch_m - m_base;
            if (m_cnt > M_CHUNK) m_cnt = M_CHUNK;

            float acc[M_CHUNK][TILE_ROWS];
            #pragma unroll
            for (int k = 0; k < M_CHUNK; ++k) {
                #pragma unroll
                for (int rr = 0; rr < TILE_ROWS; ++rr) {
                    acc[k][rr] = 0.0f;
                }
            }

            for (int g_base = 0; g_base < n_groups; g_base += STAGE_TILES) {
                int n_stage = n_groups - g_base;
                if (n_stage > STAGE_TILES) n_stage = STAGE_TILES;

                const int64_t base_u32 =
                    (static_cast<int64_t>(p) * n_groups + g_base) * WORDS_PER_TILE;
                stage_packed_warp<BITS>(packed_u32, sh_warp, base_u32, n_stage, lane);
                __syncwarp();

                const bool active = (lane < n_stage);
                const int safe_lane = active ? lane : 0;
                const int g = g_base + safe_lane;
                const float scale = active
                    ? tile_scales[static_cast<int64_t>(p) * n_groups + g]
                    : 0.0f;
                const int64_t col_f4 = static_cast<int64_t>(g) * SUBSPACE_F4;
                const uint32_t* sh_tile = sh_warp + safe_lane * STRIDE_U32;

                // Hoist float4 row pointers for this tile so the inner loop is branchless.
                const float4* xk_f4[M_CHUNK];
                #pragma unroll
                for (int k = 0; k < M_CHUNK; ++k) {
                    const int mk = m_base + ((k < m_cnt) ? k : 0);
                    xk_f4[k] = x_rot_f4 + static_cast<int64_t>(mk) * stride_f4 + col_f4;
                }

                #pragma unroll
                for (int rr = 0; rr < TILE_ROWS; ++rr) {
                    if (row_base + rr >= out_features) {
                        break;  // warp-uniform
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
                            bb |= static_cast<uint64_t>(sh_tile[rr * ROW_WORDS + w_local]) << avail;
                            avail += 32;
                            w_local += 1;
                        }

                        const uint32_t q0 = static_cast<uint32_t>(bb) & u_mask;
                        const uint32_t q1 = static_cast<uint32_t>(bb >> BITS) & u_mask;
                        const uint32_t q2 = static_cast<uint32_t>(bb >> (2 * BITS)) & u_mask;
                        const uint32_t q3 = static_cast<uint32_t>(bb >> (3 * BITS)) & u_mask;
                        bb >>= (4 * BITS);
                        avail -= 4 * BITS;

                        // Decode each trellis weight ONCE and FMA across all k in [0, M_CHUNK).
                        const float w0 = decode_cptc_warp(q0, a0, a1, lut_lo, lut_hi);
                        const float w1 = decode_cptc_warp(q1, a0, a1, lut_lo, lut_hi);
                        const float w2 = decode_cptc_warp(q2, a0, a1, lut_lo, lut_hi);
                        const float w3 = decode_cptc_warp(q3, a0, a1, lut_lo, lut_hi);

                        #pragma unroll
                        for (int k = 0; k < M_CHUNK; ++k) {
                            const float4 xv = xk_f4[k][c4];
                            dots[k] = fmaf(xv.x, w0, dots[k]);
                            dots[k] = fmaf(xv.y, w1, dots[k]);
                            dots[k] = fmaf(xv.z, w2, dots[k]);
                            dots[k] = fmaf(xv.w, w3, dots[k]);
                        }
                    }

                    if (active) {
                        #pragma unroll
                        for (int k = 0; k < M_CHUNK; ++k) {
                            acc[k][rr] = fmaf(dots[k], scale, acc[k][rr]);
                        }
                    }
                }
                __syncwarp();
            }

            #pragma unroll
            for (int rr = 0; rr < TILE_ROWS; ++rr) {
                if (row_base + rr >= out_features) {
                    break;
                }
                #pragma unroll
                for (int k = 0; k < M_CHUNK; ++k) {
                    if (k < m_cnt) {
                        const float sum_v = warp_reduce_sum(acc[k][rr]);
                        if (lane == 0) {
                            const int64_t out_idx =
                                static_cast<int64_t>(m_base + k) * out_features + row_base + rr;
                            store_typed_out(y_out, out_idx, sum_v, out_dtype_code);
                        }
                    }
                }
            }
        }
    }
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_trellis_gemv_mchunk(
    int grid,
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    void* y_out,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    cudaStream_t stream) {
    if (batch_m == 1) {
        trellis_gemv_kernel<SUBSPACE_DIM, BITS, 1>
            <<<grid, GEMV_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code);
    } else if (batch_m == 2) {
        trellis_gemv_kernel<SUBSPACE_DIM, BITS, 2>
            <<<grid, GEMV_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code);
    } else {
        trellis_gemv_kernel<SUBSPACE_DIM, BITS, 4>
            <<<grid, GEMV_BLOCK_THREADS, 0, stream>>>(
                x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM>
static void dispatch_trellis_gemv_bits(
    const float* x_rot,
    const uint32_t* packed_u32,
    const float* tile_scales,
    const float* lut_f32,
    void* y_out,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    int out_dtype_code,
    cudaStream_t stream) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int grid = (total_blocks + GEMV_WARPS_PER_BLOCK - 1) / GEMV_WARPS_PER_BLOCK;

    switch (bits) {
        case 1:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 1>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        case 2:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 2>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        case 3:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 3>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        case 4:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 4>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        case 5:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 5>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        case 6:
            dispatch_trellis_gemv_mchunk<SUBSPACE_DIM, 6>(
                grid, x_rot, packed_u32, tile_scales, lut_f32, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1, out_dtype_code, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

torch::Tensor mate_cuda_trellis_gemv(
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
    const c10::ScalarType out_st = code_to_scalar_type(out_dtype_code);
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

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);

    if (subspace_dim == 128) {
        dispatch_trellis_gemv_bits<128>(
            x_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>()),
            scales_c.data_ptr<float>(),
            lut_c.data_ptr<float>(),
            y_out.data_ptr(),
            static_cast<int>(batch_m),
            static_cast<int>(out_features),
            static_cast<int>(padded_in),
            static_cast<int>(bits),
            static_cast<int>(trellis_depth),
            a0_u32,
            a1_u32,
            static_cast<int>(out_dtype_code),
            stream);
    } else {
        dispatch_trellis_gemv_bits<64>(
            x_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(packed_c.data_ptr<uint8_t>()),
            scales_c.data_ptr<float>(),
            lut_c.data_ptr<float>(),
            y_out.data_ptr(),
            static_cast<int>(batch_m),
            static_cast<int>(out_features),
            static_cast<int>(padded_in),
            static_cast<int>(bits),
            static_cast<int>(trellis_depth),
            a0_u32,
            a1_u32,
            static_cast<int>(out_dtype_code),
            stream);
    }

    return y_out;
}

// ===========================================================================
// Shared E8 Conway & Sloane Nearest-Point Lattice Helpers
//   100% bit-exact match to mate/e8_kv.py (rintf = round-half-to-even,
//   lowest-index argmax tie-breaking, left-to-right squared distance sum).
// ===========================================================================

__device__ __forceinline__ uint32_t load_u16_le(const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1]) << 8);
}

__device__ __forceinline__ uint32_t load_u24_le(const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off])
         | (static_cast<uint32_t>(p[off + 1]) << 8)
         | (static_cast<uint32_t>(p[off + 2]) << 16);
}

__device__ __forceinline__ uint32_t load_u32_le(const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off])
         | (static_cast<uint32_t>(p[off + 1]) << 8)
         | (static_cast<uint32_t>(p[off + 2]) << 16)
         | (static_cast<uint32_t>(p[off + 3]) << 24);
}

__device__ __forceinline__ void q_d8_device(const float x[8], float z[8]) {
    int sum_i = 0;
    float best_ad = -1.0f;
    int best_i = 0;
    float best_diff = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float zi = rintf(x[i]);
        z[i] = zi;
        sum_i += static_cast<int>(zi);
        const float diff = x[i] - zi;
        const float ad = fabsf(diff);
        if (ad > best_ad) {
            best_ad = ad;
            best_i = i;
            best_diff = diff;
        }
    }

    if ((sum_i & 1) != 0) {
        const float step = (best_diff >= 0.0f) ? 1.0f : -1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i == best_i) {
                z[i] += step;
            }
        }
    }
}

__device__ __forceinline__ void q_e8_device(const float x[8], float out[8]) {
    float p0[8];
    float x_shift[8];
    float p1[8];

    q_d8_device(x, p0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x_shift[i] = x[i] - 0.5f;
    }
    q_d8_device(x_shift, p1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p1[i] += 0.5f;
    }

    float d0 = 0.0f;
    float d1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float e0 = __fsub_rn(x[i], p0[i]);
        const float e1 = __fsub_rn(x[i], p1[i]);
        d0 = __fadd_rn(d0, __fmul_rn(e0, e0));
        d1 = __fadd_rn(d1, __fmul_rn(e1, e1));
    }

    const bool use_p0 = (d0 <= d1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = use_p0 ? p0[i] : p1[i];
    }
}

__device__ __forceinline__ float exact_div_q_device(float w, int q_mod) {
    if (q_mod == 4) return w * 0.25f;
    if (q_mod == 8) return w * 0.125f;
    return __fdiv_rn(w, static_cast<float>(q_mod));
}

__device__ __forceinline__ void d8_coset_residual_device(
    const float u[8], int q_mod, float r[8]) {
    const float q_f = static_cast<float>(q_mod);
    float z[8];
    int sum_i = 0;
    float best_ad = -1.0f;
    int best_i = 0;
    float best_diff = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float zi = rintf(exact_div_q_device(u[i], q_mod));
        z[i] = zi;
        sum_i += static_cast<int>(zi);
        const float diff = u[i] - q_f * zi;
        const float ad = fabsf(diff);
        if (ad > best_ad) {
            best_ad = ad;
            best_i = i;
            best_diff = diff;
        }
    }

    if ((sum_i & 1) != 0) {
        const float step = (best_diff >= 0.0f) ? 1.0f : -1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i == best_i) {
                z[i] += step;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = u[i] - q_f * z[i];
    }
}

__device__ __forceinline__ void e8_coset_residual_device(
    const float w[8], int q_mod, float out[8]) {
    float r0[8];
    float w_shift[8];
    float r1[8];
    const float half_q = 0.5f * static_cast<float>(q_mod);

    d8_coset_residual_device(w, q_mod, r0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_shift[i] = w[i] - half_q;
    }
    d8_coset_residual_device(w_shift, q_mod, r1);

    float d0 = 0.0f;
    float d1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0 += r0[i] * r0[i];
        d1 += r1[i] * r1[i];
    }

    const bool use_r0 = (d0 <= d1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = use_r0 ? r0[i] : r1[i];
    }
}

__device__ __forceinline__ void unpack_e8_block_device(
    const uint8_t* __restrict__ row,
    int blk,
    int n_blocks,
    int bpb,
    uint32_t& code_out,
    int& beta_idx_out) {
    if (bpb == 24) {
        const uint32_t word = load_u24_le(row, blk * 3);
        code_out = word & 0x1FFFFFu;
        beta_idx_out = static_cast<int>((word >> 21) & 0x7u);
    } else if (bpb == 32) {
        const uint32_t word = load_u32_le(row, blk * 4);
        code_out = word & 0x1FFFFFFFu;
        beta_idx_out = static_cast<int>((word >> 29) & 0x7u);
    } else if (bpb == 27) {
        code_out = load_u24_le(row, blk * 3);
        const int grp = blk >> 3;
        const int lane = blk & 7;
        const uint32_t b24 = load_u24_le(row, n_blocks * 3 + grp * 3);
        beta_idx_out = static_cast<int>((b24 >> (lane * 3)) & 0x7u);
    } else if (bpb == 19) {
        code_out = load_u16_le(row, blk * 2);
        const int grp = blk >> 3;
        const int lane = blk & 7;
        const uint32_t b24 = load_u24_le(row, n_blocks * 2 + grp * 3);
        beta_idx_out = static_cast<int>((b24 >> (lane * 3)) & 0x7u);
    } else {
        // bpb == 16 (q=4 fixed beta_idx=0)
        code_out = load_u16_le(row, blk * 2);
        beta_idx_out = 0;
    }
}

__device__ __forceinline__ void decode_e8_block_device(
    uint32_t code,
    float scale,
    int q_mod,
    float out[8]) {
    int d0, d1, d2, d3, d4, d5, d6, d7;

    if (q_mod == 8) {
        d0 = static_cast<int>(code & 7u);
        d1 = static_cast<int>((code >> 3) & 7u);
        d2 = static_cast<int>((code >> 6) & 7u);
        d3 = static_cast<int>((code >> 9) & 7u);
        d4 = static_cast<int>((code >> 12) & 7u);
        d5 = static_cast<int>((code >> 15) & 7u);
        d6 = static_cast<int>((code >> 18) & 7u);
        d7 = static_cast<int>((code >> 21) & 7u);
    } else if (q_mod == 4) {
        d0 = static_cast<int>(code & 3u);
        d1 = static_cast<int>((code >> 2) & 3u);
        d2 = static_cast<int>((code >> 4) & 3u);
        d3 = static_cast<int>((code >> 6) & 3u);
        d4 = static_cast<int>((code >> 8) & 3u);
        d5 = static_cast<int>((code >> 10) & 3u);
        d6 = static_cast<int>((code >> 12) & 3u);
        d7 = static_cast<int>((code >> 14) & 3u);
    } else if (q_mod == 6) {
        // Exact 3-level parallel tree using standard compile-time unsigned division.
        const uint32_t hi4 = code / 1296u;
        const uint32_t lo4 = code - hi4 * 1296u;
        const uint32_t p1 = lo4 / 36u;
        const uint32_t p0 = lo4 - p1 * 36u;
        const uint32_t p3 = hi4 / 36u;
        const uint32_t p2 = hi4 - p3 * 36u;
        d1 = static_cast<int>(p0 / 6u); d0 = static_cast<int>(p0 - d1 * 6u);
        d3 = static_cast<int>(p1 / 6u); d2 = static_cast<int>(p1 - d3 * 6u);
        d5 = static_cast<int>(p2 / 6u); d4 = static_cast<int>(p2 - d5 * 6u);
        d7 = static_cast<int>(p3 / 6u); d6 = static_cast<int>(p3 - d7 * 6u);
    } else if (q_mod == 12) {
        // Exact 3-level parallel tree using standard compile-time unsigned division.
        const uint32_t hi4 = code / 20736u;
        const uint32_t lo4 = code - hi4 * 20736u;
        const uint32_t p1 = lo4 / 144u;
        const uint32_t p0 = lo4 - p1 * 144u;
        const uint32_t p3 = hi4 / 144u;
        const uint32_t p2 = hi4 - p3 * 144u;
        d1 = static_cast<int>(p0 / 12u); d0 = static_cast<int>(p0 - d1 * 12u);
        d3 = static_cast<int>(p1 / 12u); d2 = static_cast<int>(p1 - d3 * 12u);
        d5 = static_cast<int>(p2 / 12u); d4 = static_cast<int>(p2 - d5 * 12u);
        d7 = static_cast<int>(p3 / 12u); d6 = static_cast<int>(p3 - d7 * 12u);
    } else {
        const uint32_t q = static_cast<uint32_t>(q_mod);
        uint32_t rem = code;
        uint32_t nxt;
        nxt = rem / q; d0 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d1 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d2 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d3 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d4 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d5 = static_cast<int>(rem - nxt * q); rem = nxt;
        nxt = rem / q; d6 = static_cast<int>(rem - nxt * q); rem = nxt;
        d7 = static_cast<int>(rem % q);
    }

    const float h = 0.5f * static_cast<float>(d7);
    float w[8];
    w[0] = static_cast<float>(d0 + d0 - d1) + h;
    w[1] = static_cast<float>(d1 - d2) + h;
    w[2] = static_cast<float>(d2 - d3) + h;
    w[3] = static_cast<float>(d3 - d4) + h;
    w[4] = static_cast<float>(d4 - d5) + h;
    w[5] = static_cast<float>(d5 - d6) + h;
    w[6] = static_cast<float>(d6) + h;
    w[7] = h;

    float v_hat[8];
    e8_coset_residual_device(w, q_mod, v_hat);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = v_hat[i] * scale;
    }
}

// ===========================================================================
// Kernel 3: mate_cuda_e8_decode_attn
//   Split-KV SM saturation + GQA head-grouping + intra-warp __shfl_xor_sync
//   (ZERO __syncthreads() in sequence loop) + Softmax-Tail V-Skip (-11.5)
//   + tiny Stage-2 split merge kernel.
// ===========================================================================

static constexpr int E8_ATTN_BLOCK_THREADS = 128;

template <int LANES_PER_TOK, int G_CAP>
__global__ void e8_decode_attn_split_kernel(
    const float* __restrict__ q_rot,
    const uint8_t* __restrict__ k_packed,
    const void* __restrict__ k_rms,
    const uint8_t* __restrict__ v_packed,
    const void* __restrict__ v_rms,
    const float* __restrict__ betas_k,
    const float* __restrict__ betas_v,
    const void* __restrict__ seq_len_ptr,
    float* __restrict__ out_or_partial,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int q_k,
    int bpb_k,
    int q_v,
    int bpb_v,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_len_is_i64,
    int num_splits,
    float attn_scale) {
    constexpr int N_TOKS = E8_ATTN_BLOCK_THREADS / LANES_PER_TOK;

    const int kvh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid / LANES_PER_TOK;
    const int lane_t = tid & (LANES_PER_TOK - 1);
    const int n_blocks = dim >> 3;
    const bool valid_blk = (lane_t < n_blocks);

    const int64_t raw_seq = seq_len_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int seq_len = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(seq_len) * split_id) / num_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(seq_len) * (split_id + 1)) / num_splits);

    const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
    const uint8_t* kp_head =
        k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * bpv_k;
    const uint8_t* vp_head =
        v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * bpv_v;
    const int64_t rms_head_off = kv_head_idx * static_cast<int64_t>(max_seq_len);

    __shared__ float sh_betas_k[8];
    __shared__ float sh_betas_v[8];
    __shared__ float sh_q[G_CAP * 256];
    __shared__ float sh_acc[E8_ATTN_BLOCK_THREADS * 8];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_w[16];

    if (tid < 8) {
        sh_betas_k[tid] = betas_k[tid];
        sh_betas_v[tid] = betas_v[tid];
    }

    for (int g_base = 0; g_base < gqa_ratio; g_base += G_CAP) {
        int g_cnt = gqa_ratio - g_base;
        if (g_cnt > G_CAP) g_cnt = G_CAP;

        // Empty split fast exit
        if (t_start >= t_end) {
            for (int g = 0; g < g_cnt; ++g) {
                const int64_t qh_global =
                    static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g;
                if (num_splits == 1) {
                    float* dst = out_or_partial + qh_global * dim;
                    for (int d = tid; d < dim; d += E8_ATTN_BLOCK_THREADS) {
                        dst[d] = 0.0f;
                    }
                } else {
                    const int64_t slot = qh_global * num_splits + split_id;
                    if (tid == 0) {
                        partial_m[slot] = -1e30f;
                        partial_l[slot] = 0.0f;
                    }
                    float* dst = out_or_partial + slot * dim;
                    for (int d = tid; d < dim; d += E8_ATTN_BLOCK_THREADS) {
                        dst[d] = 0.0f;
                    }
                }
            }
            continue;
        }

        // Load G_CAP query vectors into shared memory
        const int total_q_elems = g_cnt * dim;
        const int64_t q_chunk_base =
            (static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base) * dim;
        for (int idx = tid; idx < total_q_elems; idx += E8_ATTN_BLOCK_THREADS) {
            sh_q[idx] = q_rot[q_chunk_base + idx];
        }
        __syncthreads();

        float acc[G_CAP][8];
        float m_g[G_CAP];
        float l_g[G_CAP];
        #pragma unroll
        for (int g = 0; g < G_CAP; ++g) {
            m_g[g] = -1e30f;
            l_g[g] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[g][i] = 0.0f;
            }
        }
        bool has_tok = false;

        // Sequence loop: ZERO __syncthreads(), pure intra-warp __shfl_xor_sync!
        for (int t_base = t_start; t_base < t_end; t_base += N_TOKS) {
            const int t = t_base + grp;
            const bool active_t = (t < t_end);

            // Decode K E8 block ONCE in registers for all G_CAP heads
            float k8[8];
            if (active_t && valid_blk) {
                uint32_t code_k = 0u;
                int bi_k = 0;
                unpack_e8_block_device(
                    kp_head + static_cast<int64_t>(t) * bpv_k,
                    lane_t, n_blocks, bpb_k, code_k, bi_k);
                decode_e8_block_device(code_k, sh_betas_k[bi_k], q_k, k8);
            }

            const float k_mult = active_t
                ? (load_rms_typed(k_rms, rms_head_off + t, k_rms_dtype) * attn_scale)
                : 0.0f;

            float score[G_CAP];
            #pragma unroll
            for (int g = 0; g < G_CAP; ++g) {
                float dot = 0.0f;
                if (g < g_cnt && active_t && valid_blk) {
                    const float* q_blk = sh_q + g * dim + lane_t * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot = fmaf(q_blk[i], k8[i], dot);
                    }
                }
                // All 32 warp lanes execute __shfl_xor_sync together (zero divergence).
                #pragma unroll
                for (int delta = LANES_PER_TOK >> 1; delta > 0; delta >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
                }
                score[g] = dot * k_mult;
            }

            if (active_t) {
                float max_delta = has_tok ? -1e30f : 0.0f;
                if (has_tok) {
                    #pragma unroll
                    for (int g = 0; g < G_CAP; ++g) {
                        if (g < g_cnt) {
                            max_delta = fmaxf(max_delta, score[g] - m_g[g]);
                        }
                    }
                }

                // Softmax-Tail V-Skip: skip V HBM read + E8 decode when exp(delta) < 1e-5.
                if (max_delta >= -11.5f) {
                    float v8[8];
                    const float v_r = load_rms_typed(v_rms, rms_head_off + t, v_rms_dtype);
                    if (valid_blk) {
                        uint32_t code_v = 0u;
                        int bi_v = 0;
                        unpack_e8_block_device(
                            vp_head + static_cast<int64_t>(t) * bpv_v,
                            lane_t, n_blocks, bpb_v, code_v, bi_v);
                        decode_e8_block_device(code_v, sh_betas_v[bi_v] * v_r, q_v, v8);
                    }

                    #pragma unroll
                    for (int g = 0; g < G_CAP; ++g) {
                        if (g < g_cnt) {
                            float alpha = 1.0f;
                            float w_exp = 1.0f;
                            if (!has_tok) {
                                m_g[g] = score[g];
                                l_g[g] = 1.0f;
                                alpha = 0.0f;
                            } else if (score[g] > m_g[g]) {
                                alpha = expf(m_g[g] - score[g]);
                                m_g[g] = score[g];
                                l_g[g] = l_g[g] * alpha + 1.0f;
                            } else {
                                w_exp = expf(score[g] - m_g[g]);
                                l_g[g] += w_exp;
                            }
                            if (valid_blk) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[g][i] = fmaf(acc[g][i], alpha, w_exp * v8[i]);
                                }
                            }
                        }
                    }
                    has_tok = true;
                }
            }
        }

        // Merge N_TOKS token-groups per head within this split
        for (int g = 0; g < g_cnt; ++g) {
            if (lane_t == 0) {
                sh_m[grp] = m_g[g];
                sh_l[grp] = l_g[g];
            }
            if (valid_blk) {
                float* dst_sh = sh_acc + grp * dim + lane_t * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_sh[i] = acc[g][i];
                }
            }
            __syncthreads();

            const int64_t qh_global =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g;

            if (tid == 0) {
                float m_blk = -1e30f;
                bool any_valid = false;
                for (int gg = 0; gg < N_TOKS; ++gg) {
                    if (sh_l[gg] > 0.0f) {
                        if (!any_valid || sh_m[gg] > m_blk) {
                            m_blk = sh_m[gg];
                            any_valid = true;
                        }
                    }
                }
                float l_blk = 0.0f;
                for (int gg = 0; gg < N_TOKS; ++gg) {
                    if (sh_l[gg] > 0.0f) {
                        const float wg = expf(sh_m[gg] - m_blk);
                        sh_w[gg] = wg;
                        l_blk += sh_l[gg] * wg;
                    } else {
                        sh_w[gg] = 0.0f;
                    }
                }
                if (num_splits == 1) {
                    const float inv_l = 1.0f / fmaxf(l_blk, 1e-12f);
                    for (int gg = 0; gg < N_TOKS; ++gg) {
                        sh_w[gg] *= inv_l;
                    }
                } else {
                    const int64_t slot = qh_global * num_splits + split_id;
                    partial_m[slot] = m_blk;
                    partial_l[slot] = l_blk;
                }
            }
            __syncthreads();

            float* dst_out = (num_splits == 1)
                ? (out_or_partial + qh_global * dim)
                : (out_or_partial + (qh_global * num_splits + split_id) * dim);

            for (int d = tid; d < dim; d += E8_ATTN_BLOCK_THREADS) {
                float out_val = 0.0f;
                #pragma unroll
                for (int gg = 0; gg < N_TOKS; ++gg) {
                    out_val = fmaf(sh_acc[gg * dim + d], sh_w[gg], out_val);
                }
                dst_out[d] = out_val;
            }
            __syncthreads();
        }
    }
}

__global__ void e8_decode_attn_merge_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ out_rot,
    int n_q_heads,
    int num_splits,
    int dim) {
    const int qh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t qh_global = static_cast<int64_t>(b) * n_q_heads + qh;
    const float* m_ptr = partial_m + qh_global * num_splits;
    const float* l_ptr = partial_l + qh_global * num_splits;

    __shared__ float sh_w[32];

    if (tid == 0) {
        float m_total = -1e30f;
        bool any_valid = false;
        for (int s = 0; s < num_splits; ++s) {
            if (l_ptr[s] > 0.0f) {
                const float ms = m_ptr[s];
                if (!any_valid || ms > m_total) {
                    m_total = ms;
                    any_valid = true;
                }
            }
        }
        float l_total = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            if (l_ptr[s] > 0.0f) {
                const float ws = expf(m_ptr[s] - m_total);
                sh_w[s] = ws;
                l_total += l_ptr[s] * ws;
            } else {
                sh_w[s] = 0.0f;
            }
        }
        const float inv_l = any_valid ? (1.0f / fmaxf(l_total, 1e-12f)) : 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            sh_w[s] *= inv_l;
        }
    }
    __syncthreads();

    const float* p_base = partial_out + qh_global * num_splits * dim;
    float* dst = out_rot + qh_global * dim;
    for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            acc = fmaf(p_base[static_cast<int64_t>(s) * dim + d], sh_w[s], acc);
        }
        dst[d] = acc;
    }
}

template <int LANES_PER_TOK, int G_CAP>
static void launch_e8_split_stage1(
    dim3 grid,
    cudaStream_t stream,
    const float* q_rot,
    const uint8_t* k_packed,
    const void* k_rms,
    const uint8_t* v_packed,
    const void* v_rms,
    const float* betas_k,
    const float* betas_v,
    const void* seq_len_ptr,
    float* out_or_partial,
    float* partial_m,
    float* partial_l,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int q_k,
    int bpb_k,
    int q_v,
    int bpb_v,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_len_is_i64,
    int num_splits,
    float attn_scale) {
    e8_decode_attn_split_kernel<LANES_PER_TOK, G_CAP>
        <<<grid, E8_ATTN_BLOCK_THREADS, 0, stream>>>(
            q_rot, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v,
            seq_len_ptr, out_or_partial, partial_m, partial_l,
            n_q_heads, n_kv_heads, gqa_ratio, max_seq_len, dim,
            bpv_k, bpv_v, q_k, bpb_k, q_v, bpb_v,
            k_rms_dtype, v_rms_dtype, seq_len_is_i64, num_splits, attn_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_e8_decode_attn(
    torch::Tensor q_rot,
    torch::Tensor k_packed,
    torch::Tensor k_rms,
    torch::Tensor v_packed,
    torch::Tensor v_rms,
    torch::Tensor betas_k,
    torch::Tensor betas_v,
    torch::Tensor seq_len_tensor,
    int64_t q_k,
    int64_t bpb_k,
    int64_t q_v,
    int64_t bpb_v,
    double attn_scale) {
    TORCH_CHECK(q_rot.is_cuda(), "q_rot must be CUDA");
    TORCH_CHECK(k_packed.is_cuda() && v_packed.is_cuda(), "k_packed/v_packed must be CUDA");
    TORCH_CHECK(k_rms.is_cuda() && v_rms.is_cuda(), "k_rms/v_rms must be CUDA");
    TORCH_CHECK(betas_k.is_cuda() && betas_v.is_cuda(), "betas must be CUDA");
    TORCH_CHECK(seq_len_tensor.is_cuda(), "seq_len must be a 1-element CUDA tensor");
    TORCH_CHECK(q_rot.scalar_type() == torch::kFloat32, "q_rot must be float32");
    TORCH_CHECK(k_packed.scalar_type() == torch::kUInt8 && v_packed.scalar_type() == torch::kUInt8,
                "k_packed/v_packed must be uint8");
    TORCH_CHECK(betas_k.scalar_type() == torch::kFloat32 && betas_v.scalar_type() == torch::kFloat32,
                "betas must be float32");
    TORCH_CHECK(betas_k.numel() >= 8 && betas_v.numel() >= 8, "betas must have at least 8 elements");
    TORCH_CHECK(seq_len_tensor.numel() == 1, "seq_len must have 1 element");
    TORCH_CHECK(seq_len_tensor.scalar_type() == torch::kInt64 ||
                seq_len_tensor.scalar_type() == torch::kInt32,
                "seq_len must be int64 or int32");

    TORCH_CHECK(q_rot.dim() == 3, "q_rot must have shape [B, H_q, D]");
    TORCH_CHECK(k_packed.dim() == 4 && v_packed.dim() == 4,
                "k_packed/v_packed must have shape [B, H_kv, max_S, BPV]");
    const int64_t batch_sz = q_rot.size(0);
    const int64_t n_q_heads = q_rot.size(1);
    const int64_t dim = q_rot.size(2);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t bpv_k = k_packed.size(3);
    const int64_t bpv_v = v_packed.size(3);

    TORCH_CHECK(dim > 0 && dim <= 256 && (dim % 8) == 0,
                "D must be a multiple of 8 in [8, 256]");
    TORCH_CHECK(n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "H_q must be divisible by H_kv");
    TORCH_CHECK(k_packed.size(0) == batch_sz && v_packed.size(0) == batch_sz &&
                v_packed.size(1) == n_kv_heads && v_packed.size(2) == max_seq_len,
                "k_packed/v_packed shape mismatch");

    c10::cuda::CUDAGuard device_guard(q_rot.device());
    auto q_c = q_rot.contiguous();
    auto kp_c = k_packed.contiguous();
    auto kr_c = k_rms.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vr_c = v_rms.contiguous();
    auto bk_c = betas_k.contiguous();
    auto bv_c = betas_v.contiguous();
    auto seq_c = seq_len_tensor.contiguous();

    auto out_rot = torch::empty_like(q_c);
    if (batch_sz == 0 || n_q_heads == 0 || max_seq_len == 0) {
        out_rot.zero_();
        return out_rot;
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    const int k_rms_dtype = scalar_type_to_code(kr_c.scalar_type());
    const int v_rms_dtype = scalar_type_to_code(vr_c.scalar_type());
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    // Auto-scale num_splits in [1, 32] purely from static shapes (CUDA Graph safe).
    const int64_t base_blocks = batch_sz * n_kv_heads;
    int num_splits = static_cast<int>((128 + base_blocks - 1) / base_blocks);
    const int max_useful_splits = static_cast<int>(
        max_seq_len < 32 ? 1 : ((max_seq_len + 31) / 32));
    if (num_splits > max_useful_splits) num_splits = max_useful_splits;
    if (num_splits > 32) num_splits = 32;
    if (num_splits < 1) num_splits = 1;

    torch::Tensor partial_out;
    torch::Tensor partial_m;
    torch::Tensor partial_l;
    float* stage1_out_ptr = out_rot.data_ptr<float>();
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;

    if (num_splits > 1) {
        partial_out = torch::empty(
            {batch_sz, n_q_heads, num_splits, dim}, q_c.options());
        partial_m = torch::empty(
            {batch_sz, n_q_heads, num_splits}, q_c.options());
        partial_l = torch::empty(
            {batch_sz, n_q_heads, num_splits}, q_c.options());
        stage1_out_ptr = partial_out.data_ptr<float>();
        pm_ptr = partial_m.data_ptr<float>();
        pl_ptr = partial_l.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(batch_sz));

    const bool use_g4 = (gqa_ratio <= 4);
    const float scale_f = static_cast<float>(attn_scale);

    if (dim <= 64) {
        if (use_g4) {
            launch_e8_split_stage1<8, 4>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        } else {
            launch_e8_split_stage1<8, 8>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        }
    } else if (dim <= 128) {
        if (use_g4) {
            launch_e8_split_stage1<16, 4>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        } else {
            launch_e8_split_stage1<16, 8>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        }
    } else {
        if (use_g4) {
            launch_e8_split_stage1<32, 4>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        } else {
            launch_e8_split_stage1<32, 8>(
                grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(),
                kr_c.data_ptr(), vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(),
                bk_c.data_ptr<float>(), bv_c.data_ptr<float>(), seq_c.data_ptr(),
                stage1_out_ptr, pm_ptr, pl_ptr,
                static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
                static_cast<int>(max_seq_len), static_cast<int>(dim),
                static_cast<int>(bpv_k), static_cast<int>(bpv_v),
                static_cast<int>(q_k), static_cast<int>(bpb_k),
                static_cast<int>(q_v), static_cast<int>(bpb_v),
                k_rms_dtype, v_rms_dtype, seq_is_i64, num_splits, scale_f);
        }
    }

    if (num_splits > 1) {
        const dim3 grid2(
            static_cast<unsigned int>(n_q_heads),
            static_cast<unsigned int>(batch_sz));
        const int merge_threads = (dim <= 64) ? 64 : ((dim <= 128) ? 128 : 256);
        e8_decode_attn_merge_kernel<<<grid2, merge_threads, 0, stream>>>(
            partial_out.data_ptr<float>(),
            partial_m.data_ptr<float>(),
            partial_l.data_ptr<float>(),
            out_rot.data_ptr<float>(),
            static_cast<int>(n_q_heads),
            num_splits,
            static_cast<int>(dim));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out_rot;
}

// ===========================================================================
// Kernel 4: mate_cuda_e8_pack_token
//   Single-launch GPU E8 encoder/bit-packer for decode & small seq_add.
//   1 warp (32 lanes) per (b, h_kv, s_idx) token vector; zero shared memory.
// ===========================================================================

__device__ __forceinline__ int mod_q_device(float cf, int q_mod) {
    const int ci = static_cast<int>(rintf(cf));
    const int r = ci % q_mod;
    return (r < 0) ? (r + q_mod) : r;
}

__global__ void e8_pack_token_kernel(
    const float* __restrict__ x_rot,
    const float* __restrict__ betas,
    uint8_t* __restrict__ dst_packed,
    void* __restrict__ dst_rms,
    const void* __restrict__ pos_ptr,
    int64_t pos_immediate,
    int pos_is_tensor,
    int pos_is_i64,
    int n_kv_heads,
    int seq_add,
    int max_seq_len,
    int dim,
    int bpv,
    int q_mod,
    int bpb,
    int rms_dtype_code) {
    const int s_idx = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_blocks = dim >> 3;

    const int64_t pos = pos_is_tensor
        ? (pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]))
        : pos_immediate;
    const int64_t dst_t = pos + s_idx;
    if (dst_t < 0 || dst_t >= max_seq_len) {
        return;
    }

    const int64_t src_off =
        ((static_cast<int64_t>(b) * n_kv_heads + h) * seq_add + s_idx) * dim;

    float x8[8];
    float local_sq = 0.0f;
    if (lane < n_blocks) {
        const float* x_blk = x_rot + src_off + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xv = x_blk[i];
            x8[i] = xv;
            local_sq = fmaf(xv, xv, local_sq);
        }
    }

    // Warp-reduce sum of squares across all 32 lanes (0 shared memory).
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
    }

    const float mean_sq = fmaxf(local_sq / static_cast<float>(dim), 1e-12f);
    const float rms = sqrtf(mean_sq);

    const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + h;
    if (lane == 0) {
        store_rms_typed(
            dst_rms,
            kv_head_idx * static_cast<int64_t>(max_seq_len) + dst_t,
            rms,
            rms_dtype_code);
    }

    uint32_t best_code = 0u;
    uint32_t best_bi = 0u;

    if (lane < n_blocks) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x8[i] /= rms;
        }

        const int n_betas = (bpb == 16) ? 1 : 8;
        float best_mse = 1e30f;
        bool any_no_wrap = false;
        int b_max_idx = 0;
        float b_max = betas[0];
        for (int bi = 1; bi < n_betas; ++bi) {
            if (betas[bi] > b_max) {
                b_max = betas[bi];
                b_max_idx = bi;
            }
        }

        for (int bi = 0; bi < n_betas; ++bi) {
            const float beta = betas[bi];
            const float inv_beta = 1.0f / beta;

            float scaled[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                scaled[i] = x8[i] * inv_beta;
            }

            float v[8];
            q_e8_device(scaled, v);

            // Exact back-substitution c = v @ G^{-1} matching _E8_G_INV_CPU.
            const float c7 = 2.0f * v[7];
            const float c6 = v[6] - v[7];
            const float c5 = v[5] + c6 - v[7];
            const float c4 = v[4] + c5 - v[7];
            const float c3 = v[3] + c4 - v[7];
            const float c2 = v[2] + c3 - v[7];
            const float c1 = v[1] + c2 - v[7];
            const float c0 = 0.5f * (v[0] + c1 - v[7]);

            const int d0 = mod_q_device(c0, q_mod);
            const int d1 = mod_q_device(c1, q_mod);
            const int d2 = mod_q_device(c2, q_mod);
            const int d3 = mod_q_device(c3, q_mod);
            const int d4 = mod_q_device(c4, q_mod);
            const int d5 = mod_q_device(c5, q_mod);
            const int d6 = mod_q_device(c6, q_mod);
            const int d7 = mod_q_device(c7, q_mod);

            // Reconstruct w = d @ G and v_hat = w - q * q_e8(w / q).
            const float hh = 0.5f * static_cast<float>(d7);
            float w[8];
            w[0] = static_cast<float>(d0 + d0 - d1) + hh;
            w[1] = static_cast<float>(d1 - d2) + hh;
            w[2] = static_cast<float>(d2 - d3) + hh;
            w[3] = static_cast<float>(d3 - d4) + hh;
            w[4] = static_cast<float>(d4 - d5) + hh;
            w[5] = static_cast<float>(d5 - d6) + hh;
            w[6] = static_cast<float>(d6) + hh;
            w[7] = hh;

            float v_hat_arr[8];
            e8_coset_residual_device(w, q_mod, v_hat_arr);

            float mse = 0.0f;
            float max_wrap = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v_hat = v_hat_arr[i];
                const float wrap_d = fabsf(v[i] - v_hat);
                if (wrap_d > max_wrap) max_wrap = wrap_d;
                const float err = x8[i] - v_hat * beta;
                mse += err * err;
            }
            if (max_wrap <= 1e-4f) {
                any_no_wrap = true;
            }

            if (mse < best_mse) {
                best_mse = mse;
                best_bi = static_cast<uint32_t>(bi);
                uint32_t code = static_cast<uint32_t>(d7);
                const uint32_t q_u = static_cast<uint32_t>(q_mod);
                code = code * q_u + static_cast<uint32_t>(d6);
                code = code * q_u + static_cast<uint32_t>(d5);
                code = code * q_u + static_cast<uint32_t>(d4);
                code = code * q_u + static_cast<uint32_t>(d3);
                code = code * q_u + static_cast<uint32_t>(d2);
                code = code * q_u + static_cast<uint32_t>(d1);
                code = code * q_u + static_cast<uint32_t>(d0);
                best_code = code;
            }
        }

        // Radial overload clamp matching mate/e8_kv.py when all beta scales wrap modulo q*E8.
        if (!any_no_wrap) {
            const float inv_b_max = 1.0f / b_max;
            float lo = 0.0f;
            float hi = 1.0f;
            for (int step = 0; step < 8; ++step) {
                const float mid = 0.5f * (lo + hi);
                float scaled[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = x8[i] * inv_b_max * mid;
                }
                float vm[8];
                q_e8_device(scaled, vm);
                const float c7 = 2.0f * vm[7];
                const float c6 = vm[6] - vm[7];
                const float c5 = vm[5] + c6 - vm[7];
                const float c4 = vm[4] + c5 - vm[7];
                const float c3 = vm[3] + c4 - vm[7];
                const float c2 = vm[2] + c3 - vm[7];
                const float c1 = vm[1] + c2 - vm[7];
                const float c0 = 0.5f * (vm[0] + c1 - vm[7]);
                const int d0 = mod_q_device(c0, q_mod);
                const int d1 = mod_q_device(c1, q_mod);
                const int d2 = mod_q_device(c2, q_mod);
                const int d3 = mod_q_device(c3, q_mod);
                const int d4 = mod_q_device(c4, q_mod);
                const int d5 = mod_q_device(c5, q_mod);
                const int d6 = mod_q_device(c6, q_mod);
                const int d7 = mod_q_device(c7, q_mod);
                const float hh = 0.5f * static_cast<float>(d7);
                float wm[8];
                wm[0] = static_cast<float>(d0 + d0 - d1) + hh;
                wm[1] = static_cast<float>(d1 - d2) + hh;
                wm[2] = static_cast<float>(d2 - d3) + hh;
                wm[3] = static_cast<float>(d3 - d4) + hh;
                wm[4] = static_cast<float>(d4 - d5) + hh;
                wm[5] = static_cast<float>(d5 - d6) + hh;
                wm[6] = static_cast<float>(d6) + hh;
                wm[7] = hh;
                float vhm_arr[8];
                e8_coset_residual_device(wm, q_mod, vhm_arr);
                float mse = 0.0f;
                float max_wrap = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float vhm = vhm_arr[i];
                    const float wrap_d = fabsf(vm[i] - vhm);
                    if (wrap_d > max_wrap) max_wrap = wrap_d;
                    const float err = x8[i] - vhm * b_max;
                    mse += err * err;
                }
                if (max_wrap < 1e-4f) {
                    lo = mid;
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_bi = static_cast<uint32_t>(b_max_idx);
                        uint32_t code = static_cast<uint32_t>(d7);
                        const uint32_t q_u = static_cast<uint32_t>(q_mod);
                        code = code * q_u + static_cast<uint32_t>(d6);
                        code = code * q_u + static_cast<uint32_t>(d5);
                        code = code * q_u + static_cast<uint32_t>(d4);
                        code = code * q_u + static_cast<uint32_t>(d3);
                        code = code * q_u + static_cast<uint32_t>(d2);
                        code = code * q_u + static_cast<uint32_t>(d1);
                        code = code * q_u + static_cast<uint32_t>(d0);
                        best_code = code;
                    }
                } else {
                    hi = mid;
                }
            }
        }
    }

    uint8_t* dst_row =
        dst_packed + (kv_head_idx * static_cast<int64_t>(max_seq_len) + dst_t) * bpv;

    if (bpb == 24) {
        if (lane < n_blocks) {
            const uint32_t word = (best_code & 0x1FFFFFu) | ((best_bi & 0x7u) << 21);
            dst_row[lane * 3 + 0] = static_cast<uint8_t>(word & 0xFFu);
            dst_row[lane * 3 + 1] = static_cast<uint8_t>((word >> 8) & 0xFFu);
            dst_row[lane * 3 + 2] = static_cast<uint8_t>((word >> 16) & 0xFFu);
        }
    } else if (bpb == 32) {
        if (lane < n_blocks) {
            const uint32_t word = (best_code & 0x1FFFFFFFu) | ((best_bi & 0x7u) << 29);
            dst_row[lane * 4 + 0] = static_cast<uint8_t>(word & 0xFFu);
            dst_row[lane * 4 + 1] = static_cast<uint8_t>((word >> 8) & 0xFFu);
            dst_row[lane * 4 + 2] = static_cast<uint8_t>((word >> 16) & 0xFFu);
            dst_row[lane * 4 + 3] = static_cast<uint8_t>((word >> 24) & 0xFFu);
        }
    } else if (bpb == 16) {
        if (lane < n_blocks) {
            dst_row[lane * 2 + 0] = static_cast<uint8_t>(best_code & 0xFFu);
            dst_row[lane * 2 + 1] = static_cast<uint8_t>((best_code >> 8) & 0xFFu);
        }
    } else {
        // bpb == 27 (3 coset bytes/blk) or bpb == 19 (2 coset bytes/blk)
        // plus 3-bit beta indices packed across groups of 8 blocks via warp shuffle.
        const int c_bytes = (bpb == 19) ? 2 : 3;
        if (lane < n_blocks) {
            dst_row[lane * c_bytes + 0] = static_cast<uint8_t>(best_code & 0xFFu);
            dst_row[lane * c_bytes + 1] = static_cast<uint8_t>((best_code >> 8) & 0xFFu);
            if (c_bytes == 3) {
                dst_row[lane * 3 + 2] = static_cast<uint8_t>((best_code >> 16) & 0xFFu);
            }
        }
        uint32_t b24 = (lane < n_blocks) ? ((best_bi & 0x7u) << ((lane & 7) * 3)) : 0u;
        b24 |= __shfl_xor_sync(0xFFFFFFFFu, b24, 1);
        b24 |= __shfl_xor_sync(0xFFFFFFFFu, b24, 2);
        b24 |= __shfl_xor_sync(0xFFFFFFFFu, b24, 4);
        if ((lane & 7) == 0 && lane < n_blocks) {
            const int grp = lane >> 3;
            const int b_off = n_blocks * c_bytes + grp * 3;
            dst_row[b_off + 0] = static_cast<uint8_t>(b24 & 0xFFu);
            dst_row[b_off + 1] = static_cast<uint8_t>((b24 >> 8) & 0xFFu);
            dst_row[b_off + 2] = static_cast<uint8_t>((b24 >> 16) & 0xFFu);
        }
    }
}

void mate_cuda_e8_pack_token(
    torch::Tensor x_rot,
    torch::Tensor betas,
    torch::Tensor dst_packed,
    torch::Tensor dst_rms,
    int64_t pos,
    c10::optional<torch::Tensor> pos_tensor,
    int64_t q_mod,
    int64_t bpb) {
    TORCH_CHECK(x_rot.is_cuda() && betas.is_cuda(), "x_rot/betas must be CUDA");
    TORCH_CHECK(dst_packed.is_cuda() && dst_rms.is_cuda(), "dst buffers must be CUDA");
    TORCH_CHECK(x_rot.scalar_type() == torch::kFloat32, "x_rot must be float32");
    TORCH_CHECK(betas.scalar_type() == torch::kFloat32 && betas.numel() >= 8,
                "betas must be float32 with at least 8 elements");
    TORCH_CHECK(dst_packed.scalar_type() == torch::kUInt8, "dst_packed must be uint8");
    TORCH_CHECK(dst_packed.is_contiguous() && dst_rms.is_contiguous(),
                "dst_packed and dst_rms must be contiguous");
    TORCH_CHECK(x_rot.dim() == 4, "x_rot must have shape [B, H_kv, seq_add, D]");
    TORCH_CHECK(dst_packed.dim() == 4, "dst_packed must have shape [B, H_kv, max_S, BPV]");
    TORCH_CHECK(dst_rms.dim() == 3, "dst_rms must have shape [B, H_kv, max_S]");

    const int64_t batch_sz = x_rot.size(0);
    const int64_t n_kv_heads = x_rot.size(1);
    const int64_t seq_add = x_rot.size(2);
    const int64_t dim = x_rot.size(3);
    const int64_t max_seq_len = dst_packed.size(2);
    const int64_t bpv = dst_packed.size(3);

    TORCH_CHECK(dim > 0 && dim <= 256 && (dim % 8) == 0,
                "D must be a multiple of 8 in [8, 256]");
    TORCH_CHECK(dst_packed.size(0) == batch_sz && dst_packed.size(1) == n_kv_heads &&
                dst_rms.size(0) == batch_sz && dst_rms.size(1) == n_kv_heads &&
                dst_rms.size(2) == max_seq_len,
                "dst shape mismatch");

    if (batch_sz == 0 || n_kv_heads == 0 || seq_add == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(x_rot.device());
    auto x_c = x_rot.contiguous();
    auto b_c = betas.contiguous();

    int pos_is_tensor = 0;
    int pos_is_i64 = 1;
    const void* pos_ptr = nullptr;
    torch::Tensor pos_c;
    if (pos_tensor.has_value() && pos_tensor.value().defined()) {
        pos_c = pos_tensor.value().contiguous();
        TORCH_CHECK(pos_c.is_cuda() && pos_c.numel() == 1,
                    "pos_tensor must be a 1-element CUDA tensor");
        TORCH_CHECK(pos_c.scalar_type() == torch::kInt64 ||
                    pos_c.scalar_type() == torch::kInt32,
                    "pos_tensor must be int64 or int32");
        pos_is_tensor = 1;
        pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        pos_ptr = pos_c.data_ptr();
    }

    const int rms_dtype_code = scalar_type_to_code(dst_rms.scalar_type());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const dim3 grid(
        static_cast<unsigned int>(seq_add),
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(batch_sz));

    e8_pack_token_kernel<<<grid, 32, 0, stream>>>(
        x_c.data_ptr<float>(),
        b_c.data_ptr<float>(),
        dst_packed.data_ptr<uint8_t>(),
        dst_rms.data_ptr(),
        pos_ptr,
        pos,
        pos_is_tensor,
        pos_is_i64,
        static_cast<int>(n_kv_heads),
        static_cast<int>(seq_add),
        static_cast<int>(max_seq_len),
        static_cast<int>(dim),
        static_cast<int>(bpv),
        static_cast<int>(q_mod),
        static_cast<int>(bpb),
        rms_dtype_code);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ===========================================================================
// Kernel 5: mate_cuda_e8_rotate
//   Fused warp-register FWHT + block-diagonal SO(4) rotation (D=64, 128, 256).
//   Zero shared memory; 100% lane-local SO(4) with zero shuffles for all D:
//     - D=64 : 16 lanes/vector (2 vectors/warp), 4 elems/lane (1 SO(4) block)
//     - D=128: 32 lanes/vector (1 vector/warp),  4 elems/lane (1 SO(4) block)
//     - D=256: 32 lanes/vector (1 vector/warp),  8 elems/lane (2 SO(4) blocks)
//   Exact match to mate/e8_kv.py (_rotate_forward / _rotate_inverse):
//     - inverse == false: SO(4)(FWHT(x), r1..r3 negated)
//     - inverse == true : FWHT(SO(4)(x, l1..l3 negated))
// ===========================================================================

__device__ __forceinline__ void load_vec4_f32(
    const float* __restrict__ ptr, float& v0, float& v1, float& v2, float& v3) {
    const float4 r = reinterpret_cast<const float4*>(ptr)[0];
    v0 = r.x;
    v1 = r.y;
    v2 = r.z;
    v3 = r.w;
}

__device__ __forceinline__ void load_vec4_f32(
    const __half* __restrict__ ptr, float& v0, float& v1, float& v2, float& v3) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[0];
    const __half* p = reinterpret_cast<const __half*>(&raw);
    v0 = __half2float(p[0]);
    v1 = __half2float(p[1]);
    v2 = __half2float(p[2]);
    v3 = __half2float(p[3]);
}

__device__ __forceinline__ void load_vec4_f32(
    const __nv_bfloat16* __restrict__ ptr, float& v0, float& v1, float& v2, float& v3) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[0];
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
    v0 = __bfloat162float(p[0]);
    v1 = __bfloat162float(p[1]);
    v2 = __bfloat162float(p[2]);
    v3 = __bfloat162float(p[3]);
}

template <bool INVERSE>
__device__ __forceinline__ void apply_so4_4(
    float& v0, float& v1, float& v2, float& v3,
    float4 ql, float4 qr) {
    const float l0 = ql.x;
    const float l1 = INVERSE ? -ql.y : ql.y;
    const float l2 = INVERSE ? -ql.z : ql.z;
    const float l3 = INVERSE ? -ql.w : ql.w;

    const float r0 = qr.x;
    const float r1 = INVERSE ? qr.y : -qr.y;
    const float r2 = INVERSE ? qr.z : -qr.z;
    const float r3 = INVERSE ? qr.w : -qr.w;

    const float t0 = l0 * v0 - l1 * v1 - l2 * v2 - l3 * v3;
    const float t1 = l0 * v1 + l1 * v0 + l2 * v3 - l3 * v2;
    const float t2 = l0 * v2 - l1 * v3 + l2 * v0 + l3 * v1;
    const float t3 = l0 * v3 + l1 * v2 - l2 * v1 + l3 * v0;

    v0 = t0 * r0 - t1 * r1 - t2 * r2 - t3 * r3;
    v1 = t0 * r1 + t1 * r0 + t2 * r3 - t3 * r2;
    v2 = t0 * r2 - t1 * r3 + t2 * r0 + t3 * r1;
    v3 = t0 * r3 + t1 * r2 - t2 * r1 + t3 * r0;
}

template <int MAX_DELTA>
__device__ __forceinline__ void fwht_warp_4(
    float& v0, float& v1, float& v2, float& v3, int lane, float inv_sqrt_d) {
    // Stage 0 (stride 1) + Stage 1 (stride 2) in registers.
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    // Warp-shuffle butterfly stages (delta=1..8 for D=64, 1..16 for D=128).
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

__device__ __forceinline__ void fwht_warp_8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7,
    int lane) {
    // Stage 0 (stride 1)
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    const float a4 = v4 + v5, a5 = v4 - v5;
    const float a6 = v6 + v7, a7 = v6 - v7;

    // Stage 1 (stride 2)
    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;

    // Stage 2 (stride 4)
    v0 = b0 + b4; v4 = b0 - b4;
    v1 = b1 + b5; v5 = b1 - b5;
    v2 = b2 + b6; v6 = b2 - b6;
    v3 = b3 + b7; v7 = b3 - b7;

    // Stages 3..7 (stride 8..128, warp-shuffle butterfly)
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
    v0 *= INV_SQRT_256;
    v1 *= INV_SQRT_256;
    v2 *= INV_SQRT_256;
    v3 *= INV_SQRT_256;
    v4 *= INV_SQRT_256;
    v5 *= INV_SQRT_256;
    v6 *= INV_SQRT_256;
    v7 *= INV_SQRT_256;
}

template <typename InT, int HEAD_DIM, bool INVERSE>
__global__ void e8_rotate_kernel(
    const InT* __restrict__ x_in,
    const float4* __restrict__ quats_f4,
    float* __restrict__ x_out,
    int64_t total_vecs,
    int n_heads,
    int s_len) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t warp_global =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;

    if constexpr (HEAD_DIM == 64) {
        // 2 vectors per warp (16 lanes/vector, 4 elems/lane = 1 SO(4) block).
        // Warp-level early exit keeps all 32 lanes convergent through __shfl_xor_sync.
        const int64_t vec_warp_base = warp_global * 2;
        if (vec_warp_base >= total_vecs) {
            return;
        }
        const int vec_in_warp = lane >> 4;
        const int sub_lane = lane & 15;
        const int64_t vec_global = vec_warp_base + vec_in_warp;
        const bool active = (vec_global < total_vecs);

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float4 ql = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int64_t row_off = 0;

        if (active) {
            row_off = vec_global * 64;
            const int h = static_cast<int>((vec_global / s_len) % n_heads);
            load_vec4_f32(x_in + row_off + sub_lane * 4, v0, v1, v2, v3);
            const float4* q_head = quats_f4 + static_cast<int64_t>(h) * 32;
            ql = q_head[sub_lane * 2 + 0];
            qr = q_head[sub_lane * 2 + 1];
        }

        constexpr float INV_SQRT_64 = 0.125f;
        if constexpr (!INVERSE) {
            fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
            apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
        } else {
            apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
        }

        if (active) {
            reinterpret_cast<float4*>(x_out + row_off)[sub_lane] =
                make_float4(v0, v1, v2, v3);
        }
    } else if constexpr (HEAD_DIM == 128) {
        // 1 vector per warp (32 lanes/vector, 4 elems/lane = 1 SO(4) block).
        const int64_t vec_global = warp_global;
        if (vec_global >= total_vecs) {
            return;
        }
        const int64_t row_off = vec_global * 128;
        const int h = static_cast<int>((vec_global / s_len) % n_heads);

        float v0, v1, v2, v3;
        load_vec4_f32(x_in + row_off + lane * 4, v0, v1, v2, v3);

        const float4* q_head = quats_f4 + static_cast<int64_t>(h) * 64;
        const float4 ql = q_head[lane * 2 + 0];
        const float4 qr = q_head[lane * 2 + 1];

        constexpr float INV_SQRT_128 = 0.08838834764831845f;
        if constexpr (!INVERSE) {
            fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
            apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
        } else {
            apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
        }

        reinterpret_cast<float4*>(x_out + row_off)[lane] =
            make_float4(v0, v1, v2, v3);
    } else {
        // HEAD_DIM == 256: 1 vector per warp (32 lanes, 8 elems/lane = 2 SO(4) blocks).
        const int64_t vec_global = warp_global;
        if (vec_global >= total_vecs) {
            return;
        }
        const int64_t row_off = vec_global * 256;
        const int h = static_cast<int>((vec_global / s_len) % n_heads);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        load_vec4_f32(x_in + row_off + lane * 8 + 0, v0, v1, v2, v3);
        load_vec4_f32(x_in + row_off + lane * 8 + 4, v4, v5, v6, v7);

        const float4* q_head = quats_f4 + static_cast<int64_t>(h) * 128;
        const float4 ql0 = q_head[lane * 4 + 0];
        const float4 qr0 = q_head[lane * 4 + 1];
        const float4 ql1 = q_head[lane * 4 + 2];
        const float4 qr1 = q_head[lane * 4 + 3];

        if constexpr (!INVERSE) {
            fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            apply_so4_4<false>(v0, v1, v2, v3, ql0, qr0);
            apply_so4_4<false>(v4, v5, v6, v7, ql1, qr1);
        } else {
            apply_so4_4<true>(v0, v1, v2, v3, ql0, qr0);
            apply_so4_4<true>(v4, v5, v6, v7, ql1, qr1);
            fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        }

        float4* dst_f4 = reinterpret_cast<float4*>(x_out + row_off);
        dst_f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        dst_f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
}

template <typename InT>
static void dispatch_e8_rotate_dim(
    const InT* x_ptr,
    const float4* quats_f4,
    float* out_ptr,
    int64_t total_vecs,
    int n_heads,
    int s_len,
    int64_t head_dim,
    bool inverse,
    cudaStream_t stream) {
    if (head_dim == 64) {
        const int threads = (total_vecs <= 256) ? 32 : 128;
        const int vecs_per_blk = (threads >> 5) * 2;
        const int grid = static_cast<int>((total_vecs + vecs_per_blk - 1) / vecs_per_blk);
        if (inverse) {
            e8_rotate_kernel<InT, 64, true><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        } else {
            e8_rotate_kernel<InT, 64, false><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        }
    } else if (head_dim == 128) {
        const int threads = (total_vecs <= 128) ? 32 : 128;
        const int warps_per_blk = threads >> 5;
        const int grid = static_cast<int>((total_vecs + warps_per_blk - 1) / warps_per_blk);
        if (inverse) {
            e8_rotate_kernel<InT, 128, true><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        } else {
            e8_rotate_kernel<InT, 128, false><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        }
    } else {
        const int threads = (total_vecs <= 128) ? 32 : 128;
        const int warps_per_blk = threads >> 5;
        const int grid = static_cast<int>((total_vecs + warps_per_blk - 1) / warps_per_blk);
        if (inverse) {
            e8_rotate_kernel<InT, 256, true><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        } else {
            e8_rotate_kernel<InT, 256, false><<<grid, threads, 0, stream>>>(
                x_ptr, quats_f4, out_ptr, total_vecs, n_heads, s_len);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_e8_rotate(
    torch::Tensor x,
    torch::Tensor quats,
    bool inverse) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(quats.is_cuda(), "quats must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 4, "x must have shape [B, H_kv, S_or_G, D]");
    TORCH_CHECK(quats.scalar_type() == torch::kFloat32, "quats must be float32");

    const int64_t batch_sz = x.size(0);
    const int64_t n_heads = x.size(1);
    const int64_t s_len = x.size(2);
    const int64_t head_dim = x.size(3);
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256,
                "head_dim must be 64, 128, or 256");

    const int64_t n_so4_blocks = head_dim / 4;
    if (quats.dim() == 2) {
        TORCH_CHECK(quats.size(0) == n_heads && quats.size(1) == n_so4_blocks * 8,
                    "quats 2D shape must be [H_kv, (D/4)*8]");
    } else if (quats.dim() == 3) {
        TORCH_CHECK(quats.size(0) == n_heads && quats.size(1) == n_so4_blocks &&
                    quats.size(2) == 8,
                    "quats 3D shape must be [H_kv, D/4, 8]");
    } else {
        TORCH_CHECK(false, "quats must have shape [H_kv, D/4, 8] or [H_kv, (D/4)*8]");
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto q_c = quats.contiguous();
    if ((reinterpret_cast<uintptr_t>(q_c.data_ptr<float>()) & 15u) != 0u) {
        q_c = q_c.clone();
    }

    auto out = torch::empty(x_c.sizes(), x_c.options().dtype(torch::kFloat32));
    const int64_t total_vecs = batch_sz * n_heads * s_len;
    if (total_vecs == 0) {
        return out;
    }

    const float4* quats_f4 = reinterpret_cast<const float4*>(q_c.data_ptr<float>());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        if ((reinterpret_cast<uintptr_t>(x_c.data_ptr<float>()) & 15u) != 0u) {
            x_c = x_c.clone();
        }
        dispatch_e8_rotate_dim<float>(
            x_c.data_ptr<float>(), quats_f4, out.data_ptr<float>(),
            total_vecs, static_cast<int>(n_heads), static_cast<int>(s_len),
            head_dim, inverse, stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        if ((reinterpret_cast<uintptr_t>(x_c.data_ptr<at::Half>()) & 7u) != 0u) {
            x_c = x_c.clone();
        }
        dispatch_e8_rotate_dim<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            quats_f4, out.data_ptr<float>(),
            total_vecs, static_cast<int>(n_heads), static_cast<int>(s_len),
            head_dim, inverse, stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        if ((reinterpret_cast<uintptr_t>(x_c.data_ptr<at::BFloat16>()) & 7u) != 0u) {
            x_c = x_c.clone();
        }
        dispatch_e8_rotate_dim<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            quats_f4, out.data_ptr<float>(),
            total_vecs, static_cast<int>(n_heads), static_cast<int>(s_len),
            head_dim, inverse, stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return out;
}

// ===========================================================================
// Kernel 6: mate_cuda_rmsnorm_fwht
//   Fused single-launch RMSNorm + zero-pad + signs_in + warp-butterfly FWHT.
//   1 block per row m (min(1024, (padded_in / subspace_dim) * 32) threads),
//   tiny 32-float shared warp-sum buffer. Single HBM read of x when
//   n_groups <= 32 (covers in_features <= 4096 at B=128).
// ===========================================================================

template <int SUBSPACE_DIM>
__device__ __forceinline__ void fwht_subspace_2(
    float& v0, float& v1, int lane) {
    // Stage 0 (stride 1, in-register)
    const float a = v0 + v1;
    const float b = v0 - v1;
    v0 = a;
    v1 = b;

    // Stages 1..5 (stride 2..32, warp-shuffle butterfly)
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

template <typename InT, typename SignT, int SUBSPACE_DIM>
__global__ void rmsnorm_fwht_kernel(
    const InT* __restrict__ x_in,
    const void* __restrict__ norm_weight,
    const SignT* __restrict__ signs_in,
    float* __restrict__ x_out,
    int in_features,
    int padded_in,
    int n_groups,
    int w_dtype_code,
    float eps) {
    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const InT* row_in = x_in + m * static_cast<int64_t>(in_features);
    float* row_out = x_out + m * static_cast<int64_t>(padded_in);

    if (n_groups <= 32) {
        // Fast single-pass path: each warp owns exactly 1 group and keeps x in registers.
        const int col_base = warp_id * SUBSPACE_DIM;
        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = col_base + lane * 2;
            const int c1 = c0 + 1;
            float v0 = (c0 < in_features) ? to_f32(row_in[c0]) : 0.0f;
            float v1 = (c1 < in_features) ? to_f32(row_in[c1]) : 0.0f;

            float local_sq = fmaf(v0, v0, v1 * v1);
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
            if (c0 < in_features) {
                v0 = v0 * inv_rms * load_rms_typed(norm_weight, c0, w_dtype_code) * to_f32(signs_in[c0]);
            }
            if (c1 < in_features) {
                v1 = v1 * inv_rms * load_rms_typed(norm_weight, c1, w_dtype_code) * to_f32(signs_in[c1]);
            }

            fwht_subspace_2<64>(v0, v1, lane);
            reinterpret_cast<float2*>(row_out + col_base)[lane] = make_float2(v0, v1);
        } else {
            // SUBSPACE_DIM == 128 (4 elements per lane)
            const int c0 = col_base + lane * 4;
            float v0 = (c0 + 0 < in_features) ? to_f32(row_in[c0 + 0]) : 0.0f;
            float v1 = (c0 + 1 < in_features) ? to_f32(row_in[c0 + 1]) : 0.0f;
            float v2 = (c0 + 2 < in_features) ? to_f32(row_in[c0 + 2]) : 0.0f;
            float v3 = (c0 + 3 < in_features) ? to_f32(row_in[c0 + 3]) : 0.0f;

            float local_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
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
            if (c0 + 0 < in_features) {
                v0 = v0 * inv_rms * load_rms_typed(norm_weight, c0 + 0, w_dtype_code) * to_f32(signs_in[c0 + 0]);
            }
            if (c0 + 1 < in_features) {
                v1 = v1 * inv_rms * load_rms_typed(norm_weight, c0 + 1, w_dtype_code) * to_f32(signs_in[c0 + 1]);
            }
            if (c0 + 2 < in_features) {
                v2 = v2 * inv_rms * load_rms_typed(norm_weight, c0 + 2, w_dtype_code) * to_f32(signs_in[c0 + 2]);
            }
            if (c0 + 3 < in_features) {
                v3 = v3 * inv_rms * load_rms_typed(norm_weight, c0 + 3, w_dtype_code) * to_f32(signs_in[c0 + 3]);
            }

            constexpr float INV_SQRT_128 = 0.08838834764831845f;
            fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
            reinterpret_cast<float4*>(row_out + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
        }
        return;
    }

    // General path for n_groups > 32 (e.g., padded_in > 4096 at B=128 or > 2048 at B=64).
    float local_sq = 0.0f;
    for (int col = tid; col < in_features; col += static_cast<int>(blockDim.x)) {
        const float xv = to_f32(row_in[col]);
        local_sq = fmaf(xv, xv, local_sq);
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
    for (int g = warp_id; g < n_groups; g += n_warps) {
        const int col_base = g * SUBSPACE_DIM;
        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = col_base + lane * 2;
            const int c1 = c0 + 1;
            float v0 = (c0 < in_features)
                ? (to_f32(row_in[c0]) * inv_rms * load_rms_typed(norm_weight, c0, w_dtype_code) * to_f32(signs_in[c0]))
                : 0.0f;
            float v1 = (c1 < in_features)
                ? (to_f32(row_in[c1]) * inv_rms * load_rms_typed(norm_weight, c1, w_dtype_code) * to_f32(signs_in[c1]))
                : 0.0f;
            fwht_subspace_2<64>(v0, v1, lane);
            reinterpret_cast<float2*>(row_out + col_base)[lane] = make_float2(v0, v1);
        } else {
            const int c0 = col_base + lane * 4;
            float v0 = (c0 + 0 < in_features)
                ? (to_f32(row_in[c0 + 0]) * inv_rms * load_rms_typed(norm_weight, c0 + 0, w_dtype_code) * to_f32(signs_in[c0 + 0]))
                : 0.0f;
            float v1 = (c0 + 1 < in_features)
                ? (to_f32(row_in[c0 + 1]) * inv_rms * load_rms_typed(norm_weight, c0 + 1, w_dtype_code) * to_f32(signs_in[c0 + 1]))
                : 0.0f;
            float v2 = (c0 + 2 < in_features)
                ? (to_f32(row_in[c0 + 2]) * inv_rms * load_rms_typed(norm_weight, c0 + 2, w_dtype_code) * to_f32(signs_in[c0 + 2]))
                : 0.0f;
            float v3 = (c0 + 3 < in_features)
                ? (to_f32(row_in[c0 + 3]) * inv_rms * load_rms_typed(norm_weight, c0 + 3, w_dtype_code) * to_f32(signs_in[c0 + 3]))
                : 0.0f;
            constexpr float INV_SQRT_128 = 0.08838834764831845f;
            fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
            reinterpret_cast<float4*>(row_out + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
        }
    }
}

template <typename InT, typename SignT>
static void dispatch_rmsnorm_fwht_dim(
    const InT* x_ptr,
    const void* w_ptr,
    const SignT* s_ptr,
    float* out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int w_dtype_code,
    float eps,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int n_warps = (n_groups < 32) ? n_groups : 32;
    const int threads = n_warps * 32;
    const int grid = static_cast<int>(batch_m);

    if (subspace_dim == 128) {
        rmsnorm_fwht_kernel<InT, SignT, 128><<<grid, threads, 0, stream>>>(
            x_ptr, w_ptr, s_ptr, out_ptr,
            in_features, padded_in, n_groups, w_dtype_code, eps);
    } else {
        rmsnorm_fwht_kernel<InT, SignT, 64><<<grid, threads, 0, stream>>>(
            x_ptr, w_ptr, s_ptr, out_ptr,
            in_features, padded_in, n_groups, w_dtype_code, eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT>
static void dispatch_rmsnorm_fwht_sign(
    const InT* x_ptr,
    const void* w_ptr,
    const torch::Tensor& signs_in,
    float* out_ptr,
    int64_t batch_m,
    int in_features,
    int padded_in,
    int n_groups,
    int w_dtype_code,
    float eps,
    int64_t subspace_dim,
    cudaStream_t stream) {
    if (signs_in.scalar_type() == torch::kChar) {
        dispatch_rmsnorm_fwht_dim<InT, int8_t>(
            x_ptr, w_ptr, signs_in.data_ptr<int8_t>(), out_ptr,
            batch_m, in_features, padded_in, n_groups, w_dtype_code, eps, subspace_dim, stream);
    } else if (signs_in.scalar_type() == torch::kFloat32) {
        dispatch_rmsnorm_fwht_dim<InT, float>(
            x_ptr, w_ptr, signs_in.data_ptr<float>(), out_ptr,
            batch_m, in_features, padded_in, n_groups, w_dtype_code, eps, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
}

torch::Tensor mate_cuda_rmsnorm_fwht(
    torch::Tensor x,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t subspace_dim) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(norm_weight.is_cuda(), "norm_weight must be a CUDA tensor");
    TORCH_CHECK(signs_in.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");

    const int64_t in_features = x.size(-1);
    const int64_t padded_in = signs_in.numel();
    TORCH_CHECK(in_features > 0, "in_features must be positive");
    TORCH_CHECK(norm_weight.numel() == in_features,
                "norm_weight length must match x.size(-1)");
    TORCH_CHECK(padded_in >= in_features,
                "signs_in length (padded_in) must be >= in_features");
    TORCH_CHECK(padded_in % subspace_dim == 0,
                "padded_in must be divisible by subspace_dim");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto w_c = norm_weight.contiguous();
    auto s_c = signs_in.contiguous();

    std::vector<int64_t> out_sizes(x_c.sizes().begin(), x_c.sizes().end());
    out_sizes.back() = padded_in;
    auto out = torch::empty(out_sizes, x_c.options().dtype(torch::kFloat32));

    const int64_t batch_m = x_c.numel() / in_features;
    if (batch_m == 0) {
        return out;
    }

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    const int w_dtype_code = scalar_type_to_code(w_c.scalar_type());
    const float eps_f = static_cast<float>(eps);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        dispatch_rmsnorm_fwht_sign<float>(
            x_c.data_ptr<float>(), w_c.data_ptr(), s_c, out.data_ptr<float>(),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, w_dtype_code, eps_f, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        dispatch_rmsnorm_fwht_sign<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            w_c.data_ptr(), s_c, out.data_ptr<float>(),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, w_dtype_code, eps_f, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch_rmsnorm_fwht_sign<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr(), s_c, out.data_ptr<float>(),
            batch_m, static_cast<int>(in_features), static_cast<int>(padded_in),
            n_groups, w_dtype_code, eps_f, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return out;
}

#include "mate_kv_v2.cuh"

}  // namespace mate_cuda

#include "mate_gemv_v2.cuh"

namespace mate_v3 {
torch::Tensor mate_cuda_trellis_gemv_v3(
    torch::Tensor x_rot, torch::Tensor packed, torch::Tensor tile_scales,
    torch::Tensor lut_f32, int64_t out_features, int64_t padded_in,
    int64_t bits, int64_t trellis_depth, int64_t a0, int64_t a1,
    int64_t subspace_dim, int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual, bool poly_alu,
    c10::optional<torch::Tensor> svh);
torch::Tensor mate_cuda_compute_x_bias_i8(torch::Tensor x_i8);
torch::Tensor mate_cuda_trellis_gemv_v3_i8(
    torch::Tensor x_rot, torch::Tensor packed, torch::Tensor tile_scales,
    torch::Tensor lut_f32, int64_t out_features, int64_t padded_in,
    int64_t bits, int64_t trellis_depth, int64_t a0, int64_t a1,
    int64_t subspace_dim, int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual,
    c10::optional<torch::Tensor> svh);
torch::Tensor mate_cuda_trellis_gemv_v3_i8_preq(
    torch::Tensor x_i8, torch::Tensor x_scales,
    torch::Tensor packed, torch::Tensor tile_scales,
    torch::Tensor lut_f32, int64_t out_features, int64_t padded_in,
    int64_t bits, int64_t trellis_depth, int64_t a0, int64_t a1,
    int64_t subspace_dim, int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual,
    c10::optional<torch::Tensor> x_bias,
    c10::optional<torch::Tensor> svh);
torch::Tensor mate_cuda_trellis_gemv_v3_i8_argmax_preq(
    torch::Tensor x_i8, torch::Tensor x_scales,
    torch::Tensor packed, torch::Tensor tile_scales,
    torch::Tensor lut_f32, int64_t out_features, int64_t padded_in,
    int64_t bits, int64_t trellis_depth, int64_t a0, int64_t a1,
    int64_t subspace_dim,
    c10::optional<torch::Tensor> next_token_out,
    c10::optional<torch::Tensor> token_id_opt,
    c10::optional<torch::Tensor> pos_opt,
    c10::optional<torch::Tensor> seq_len_opt,
    int64_t max_seq_len);
torch::Tensor mate_cuda_trellis_gemv_tc_v3(
    torch::Tensor x_rot, torch::Tensor packed, torch::Tensor tile_scales,
    torch::Tensor lut_f32, int64_t out_features, int64_t padded_in,
    int64_t bits, int64_t trellis_depth, int64_t a0, int64_t a1,
    int64_t subspace_dim, int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual);
torch::Tensor mate_cuda_nf12_gemv(
    torch::Tensor x, torch::Tensor low_bytes, torch::Tensor meta,
    torch::Tensor escapes, int64_t exp_base, int64_t out_features,
    int64_t in_features, c10::optional<torch::Tensor> bias,
    int64_t out_dtype_code);
torch::Tensor mate_cuda_bhsd_to_fwht(
    torch::Tensor attn_bhsd, torch::Tensor signs_in,
    int64_t padded_in, int64_t subspace_dim);
std::tuple<torch::Tensor, torch::Tensor> mate_cuda_bhsd_to_fwht_i8(
    torch::Tensor attn_bhsd, torch::Tensor signs_in,
    int64_t padded_in, int64_t subspace_dim);
void register_gemv_v3_ops(pybind11::module_& m);
}  // namespace mate_v3

#include "mate_gdn.cuh"
#include "mate_r4kv.cuh"
#include "mate_screened_head.cuh"
#include "mate_spec_gpu.cuh"
#ifndef MATE_CORE_ONLY
#include "mate_e8_v3.cuh"
#include "mate_moe_gemv.cuh"
#include "mate_hyper_res.cuh"
#include "mate_sparse_r4kv.cuh"
#include "mate_doorbell_moe.cuh"
#include "mate_nvfp4_moe.cuh"
#include "mate_inkling_engine.cuh"
#include "mate_offload_async.cuh"
#endif

namespace mate_cuda {

__global__ void step_advance_kernel(
    int64_t* __restrict__ token_id,
    const int64_t* __restrict__ next_token,
    int64_t* __restrict__ pos_t,
    int64_t* __restrict__ seq_len_t,
    int64_t max_seq_len) {
    token_id[0] = next_token[0];
    int64_t p = pos_t[0] + 1;
    pos_t[0] = (p < max_seq_len) ? p : (max_seq_len - 1);
    int64_t s = seq_len_t[0] + 1;
    seq_len_t[0] = (s <= max_seq_len) ? s : max_seq_len;
}

void mate_cuda_step_advance(
    torch::Tensor token_id,
    torch::Tensor next_token,
    torch::Tensor pos_t,
    torch::Tensor seq_len_t,
    int64_t max_seq_len) {
    TORCH_CHECK(token_id.is_cuda() && next_token.is_cuda() &&
                pos_t.is_cuda() && seq_len_t.is_cuda(),
                "step_advance tensors must be CUDA tensors");
    TORCH_CHECK(token_id.scalar_type() == torch::kInt64 &&
                next_token.scalar_type() == torch::kInt64 &&
                pos_t.scalar_type() == torch::kInt64 &&
                seq_len_t.scalar_type() == torch::kInt64,
                "step_advance tensors must be int64");
    TORCH_CHECK(token_id.numel() >= 1 && next_token.numel() >= 1 &&
                pos_t.numel() >= 1 && seq_len_t.numel() >= 1,
                "step_advance tensors must be non-empty");
    TORCH_CHECK(max_seq_len >= 1, "max_seq_len must be >= 1");

    c10::cuda::CUDAGuard device_guard(token_id.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    step_advance_kernel<<<1, 1, 0, stream>>>(
        token_id.data_ptr<int64_t>(),
        next_token.data_ptr<int64_t>(),
        pos_t.data_ptr<int64_t>(),
        seq_len_t.data_ptr<int64_t>(),
        max_seq_len);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ void cptc_write_bits_le(
    uint8_t* __restrict__ stream,
    int bit_pos,
    int width,
    int val) {
    int byte_idx = bit_pos >> 3;
    int bit_off = bit_pos & 7;
    int shifted = val << bit_off;
    stream[byte_idx] = static_cast<uint8_t>(stream[byte_idx] | (shifted & 0xFF));
    if (bit_off + width > 8) {
        stream[byte_idx + 1] = static_cast<uint8_t>(
            stream[byte_idx + 1] | ((shifted >> 8) & 0xFF));
    }
}

__device__ __forceinline__ int cptc_read_bits_le(
    const uint8_t* __restrict__ stream,
    int bit_pos,
    int width) {
    int byte_idx = bit_pos >> 3;
    int bit_off = bit_pos & 7;
    int word = static_cast<int>(stream[byte_idx]);
    if (bit_off + width > 8) {
        word |= static_cast<int>(stream[byte_idx + 1]) << 8;
    }
    if (bit_off + width > 16) {
        word |= static_cast<int>(stream[byte_idx + 2]) << 16;
    }
    return (word >> bit_off) & ((1 << width) - 1);
}

__device__ __forceinline__ int cptc_read_bits_wrap(
    const uint8_t* __restrict__ stream,
    int bit_pos,
    int width,
    int total_bits) {
    int pos = bit_pos % total_bits;
    if (pos < 0) {
        pos += total_bits;
    }
    if (pos + width <= total_bits) {
        return cptc_read_bits_le(stream, pos, width);
    }
    int lo_w = total_bits - pos;
    int hi_w = width - lo_w;
    int lo = cptc_read_bits_le(stream, pos, lo_w);
    int hi = cptc_read_bits_le(stream, 0, hi_w);
    return lo | (hi << lo_w);
}

template <int BITS>
__global__ void __launch_bounds__(256, 2) cptc_encode_tiles_kernel_impl(
    const float* __restrict__ tiles,
    const float* __restrict__ state_vals,
    uint8_t* __restrict__ packed_out,
    float* __restrict__ scales_out,
    int64_t num_tiles,
    int trellis_depth,
    const float* __restrict__ d_col,
    int d_col_mode,
    const float* __restrict__ h_out,
    int h_out_mode,
    int64_t h_out_len,
    int subspace_dim,
    int n_groups,
    int scale_iters) {
    constexpr int N_SYM = 1 << BITS;
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int tid = threadIdx.x;
    const int m_bits = trellis_depth - BITS;
    const int n_surv = 1 << m_bits;
    const int surv_mask = n_surv - 1;
    const int bytes_per_tile = (256 * BITS) >> 3;
    const int tile_rows = 256 / subspace_dim;
    const int local_row = tid / subspace_dim;
    const int local_col = tid % subspace_dim;

    // ~36.5 KB static shared memory (fits 48 KB limit on all CUDA architectures):
    // sh_bp handles up to n_surv=256 (4b L=12, 3b L=11, 2b L=10, 1b L=9).
    __shared__ float sh_norm[256];
    __shared__ float sh_w[256];
    __shared__ float sh_ca[256];
    __shared__ float sh_cb[256];
    __shared__ uint8_t sh_bp[32768];
    __shared__ uint8_t sh_syms[256];
    __shared__ uint8_t sh_best_syms[256];
    __shared__ int sh_best_s;
    __shared__ float sh_scale;
    __shared__ float sh_best_err;
    __shared__ float sh_best_scale;
    __shared__ int sh_accept;

    // Each survivor thread only ever accesses its own 2^BITS state values; keeping
    // them in registers avoids 16 KB shared-memory pressure at L=12 (4096 states).
    float reg_sv[N_SYM];
    if (tid < n_surv) {
        const int q_base = tid << BITS;
        #pragma unroll
        for (int d = 0; d < N_SYM; ++d) {
            reg_sv[d] = __ldg(&state_vals[q_base | d]);
        }
    }

    float d_val = 1.0f;
    if (d_col_mode == 1) {
        d_val = __ldg(&d_col[local_col]);
    } else if (d_col_mode == 2) {
        d_val = __ldg(&d_col[tid]);
    } else if (d_col_mode == 3) {
        d_val = __ldg(&d_col[tile_idx * 256 + tid]);
    }

    float h_val = 1.0f;
    if (h_out_mode == 1) {
        h_val = __ldg(&h_out[local_row]);
    } else if (h_out_mode == 2) {
        const int64_t row_idx = (tile_idx / static_cast<int64_t>(n_groups)) * tile_rows + local_row;
        if (row_idx < h_out_len) {
            h_val = __ldg(&h_out[row_idx]);
        }
    }

    float raw_wt = fmaxf(d_val * h_val, 1e-12f);
    sh_ca[tid] = raw_wt;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ca[tid] += sh_ca[tid + stride];
        }
        __syncthreads();
    }
    const float mean_wt = fmaxf(sh_ca[0] / 256.0f, 1e-12f);
    const float wt_tid = raw_wt / mean_wt;
    sh_w[tid] = wt_tid;
    __syncthreads();

    const float w_val = tiles[tile_idx * 256 + tid];
    sh_ca[tid] = wt_tid * w_val * w_val;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ca[tid] += sh_ca[tid + stride];
        }
        __syncthreads();
    }

    float rms = sqrtf(sh_ca[0] / 256.0f);
    if (rms < 1e-8f) {
        rms = 1.0f;
    }

    const int n_iters = (scale_iters > 0) ? scale_iters : 1;

    // 5-point initial scale grid search on pass 0 using unnormalized weighted cost s^2 * min_cost.
    constexpr float kScaleGrid[5] = {0.92f, 0.96f, 1.00f, 1.04f, 1.08f};
    if (tid == 0) {
        sh_best_err = 1e30f;
        sh_scale = rms;
        sh_best_s = 0;
    }
    __syncthreads();

    const int n_grid = (n_iters > 1 || d_col_mode != 0 || h_out_mode != 0) ? 5 : 1;
    for (int g = 0; g < n_grid; ++g) {
        const float cand_s = (n_grid == 5) ? (rms * kScaleGrid[g]) : rms;
        sh_norm[tid] = w_val / cand_s;
        if (tid < n_surv) {
            sh_ca[tid] = 0.0f;
        }
        __syncthreads();

        for (int t = 0; t < 256; ++t) {
            const float tgt = sh_norm[t];
            const float wt = sh_w[t];
            if (tid < n_surv) {
                const int q_base = tid << BITS;
                float best_c = 1e30f;
                if ((t & 1) == 0) {
                    #pragma unroll
                    for (int d = 0; d < N_SYM; ++d) {
                        const int q = q_base | d;
                        const float diff = tgt - reg_sv[d];
                        const float c = sh_ca[q & surv_mask] + wt * diff * diff;
                        if (c < best_c) {
                            best_c = c;
                        }
                    }
                    sh_cb[tid] = best_c;
                } else {
                    #pragma unroll
                    for (int d = 0; d < N_SYM; ++d) {
                        const int q = q_base | d;
                        const float diff = tgt - reg_sv[d];
                        const float c = sh_cb[q & surv_mask] + wt * diff * diff;
                        if (c < best_c) {
                            best_c = c;
                        }
                    }
                    sh_ca[tid] = best_c;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int best_s = 0;
            float best_c = sh_ca[0];
            for (int s = 1; s < n_surv; ++s) {
                const float c = sh_ca[s];
                if (c < best_c) {
                    best_c = c;
                    best_s = s;
                }
            }
            const float unnorm_c = cand_s * cand_s * best_c;
            if (unnorm_c < sh_best_err) {
                sh_best_err = unnorm_c;
                sh_scale = cand_s;
                sh_best_s = best_s;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        sh_best_err = 1e30f;
        sh_best_scale = sh_scale;
    }
    __syncthreads();

    const int bp_row_off = (BITS <= 4) ? (tid * 128) : (tid * 256);
    for (int iter = 0; iter < n_iters; ++iter) {
        const float cur_s = sh_scale;
        sh_norm[tid] = w_val / cur_s;
        __syncthreads();

        // Re-run unconstrained Pass 1 after scale refits to pick the cycle state at cur_s.
        if (iter > 0) {
            if (tid < n_surv) {
                sh_ca[tid] = 0.0f;
            }
            __syncthreads();

            for (int t = 0; t < 256; ++t) {
                const float tgt = sh_norm[t];
                const float wt = sh_w[t];
                if (tid < n_surv) {
                    const int q_base = tid << BITS;
                    float best_c = 1e30f;
                    if ((t & 1) == 0) {
                        #pragma unroll
                        for (int d = 0; d < N_SYM; ++d) {
                            const int q = q_base | d;
                            const float diff = tgt - reg_sv[d];
                            const float c = sh_ca[q & surv_mask] + wt * diff * diff;
                            if (c < best_c) {
                                best_c = c;
                            }
                        }
                        sh_cb[tid] = best_c;
                    } else {
                        #pragma unroll
                        for (int d = 0; d < N_SYM; ++d) {
                            const int q = q_base | d;
                            const float diff = tgt - reg_sv[d];
                            const float c = sh_cb[q & surv_mask] + wt * diff * diff;
                            if (c < best_c) {
                                best_c = c;
                            }
                        }
                        sh_ca[tid] = best_c;
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                int best_s = 0;
                float best_c = sh_ca[0];
                for (int s = 1; s < n_surv; ++s) {
                    const float c = sh_ca[s];
                    if (c < best_c) {
                        best_c = c;
                        best_s = s;
                    }
                }
                sh_best_s = best_s;
            }
            __syncthreads();
        }

        const int start_s = sh_best_s;

        // Pass 2: constrain start and end to start_s.
        if (tid < n_surv) {
            sh_ca[tid] = (tid == start_s) ? 0.0f : 1e30f;
        }
        __syncthreads();

        int saved_lo = 0;
        for (int t = 0; t < 256; ++t) {
            const float tgt = sh_norm[t];
            const float wt = sh_w[t];
            if (tid < n_surv) {
                const int q_base = tid << BITS;
                float best_c = 1e30f;
                int best_d = 0;
                if ((t & 1) == 0) {
                    #pragma unroll
                    for (int d = 0; d < N_SYM; ++d) {
                        const int q = q_base | d;
                        const float diff = tgt - reg_sv[d];
                        const float c = sh_ca[q & surv_mask] + wt * diff * diff;
                        if (c < best_c) {
                            best_c = c;
                            best_d = d;
                        }
                    }
                    sh_cb[tid] = best_c;
                    if constexpr (BITS <= 4) {
                        saved_lo = best_d;
                    } else {
                        sh_bp[bp_row_off + t] = static_cast<uint8_t>(best_d);
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < N_SYM; ++d) {
                        const int q = q_base | d;
                        const float diff = tgt - reg_sv[d];
                        const float c = sh_cb[q & surv_mask] + wt * diff * diff;
                        if (c < best_c) {
                            best_c = c;
                            best_d = d;
                        }
                    }
                    sh_ca[tid] = best_c;
                    if constexpr (BITS <= 4) {
                        sh_bp[bp_row_off + (t >> 1)] = static_cast<uint8_t>(saved_lo | (best_d << 4));
                    } else {
                        sh_bp[bp_row_off + t] = static_cast<uint8_t>(best_d);
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int cur_s = start_s;
            for (int rev = 0; rev < 256; ++rev) {
                const int t = 255 - rev;
                int d;
                if constexpr (BITS <= 4) {
                    const int packed_bp = static_cast<int>(sh_bp[cur_s * 128 + (t >> 1)]);
                    d = ((t & 1) == 0) ? (packed_bp & 0xF) : (packed_bp >> 4);
                } else {
                    d = static_cast<int>(sh_bp[cur_s * 256 + t]);
                }
                const int q = (cur_s << BITS) | d;
                sh_syms[t] = static_cast<uint8_t>(q >> m_bits);
                sh_norm[t] = __ldg(&state_vals[q]);
                cur_s = q & surv_mask;
            }
        }
        __syncthreads();

        // Closed-form optimal curvature-weighted tile scale s* = (w . u)_W / (u . u)_W.
        const float u_val = sh_norm[tid];
        sh_ca[tid] = wt_tid * w_val * u_val;
        sh_cb[tid] = wt_tid * u_val * u_val;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_ca[tid] += sh_ca[tid + stride];
                sh_cb[tid] += sh_cb[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float dot_wu = sh_ca[0];
            const float dot_uu = sh_cb[0];
            float s_opt = cur_s;
            if (dot_uu > 1e-12f) {
                const float cand = dot_wu / dot_uu;
                if (isfinite(cand) && cand >= 0.0f) {
                    s_opt = cand;
                }
            }
            sh_scale = s_opt;
        }
        __syncthreads();

        const float s_eval = sh_scale;
        const float err_t = w_val - s_eval * u_val;
        sh_ca[tid] = wt_tid * err_t * err_t;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_ca[tid] += sh_ca[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (iter == 0 || sh_ca[0] < sh_best_err) {
                sh_best_err = sh_ca[0];
                sh_best_scale = s_eval;
                sh_accept = 1;
            } else {
                sh_accept = 0;
            }
            if (sh_scale <= 1e-8f) {
                sh_scale = cur_s;
            }
        }
        __syncthreads();

        if (sh_accept) {
            sh_best_syms[tid] = sh_syms[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint8_t* out_ptr = packed_out + tile_idx * static_cast<int64_t>(bytes_per_tile);
        for (int i = 0; i < bytes_per_tile; ++i) {
            out_ptr[i] = 0;
        }
        for (int t = 0; t < 256; ++t) {
            cptc_write_bits_le(out_ptr, t * BITS, BITS, static_cast<int>(sh_best_syms[t]));
        }
        scales_out[tile_idx] = sh_best_scale;
    }
}

__global__ void __launch_bounds__(256, 4) cptc_decode_tiles_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    const float* __restrict__ state_vals,
    float* __restrict__ out_tiles,
    int64_t num_tiles,
    int bits,
    int trellis_depth) {
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int tid = threadIdx.x;
    const int m_bits = trellis_depth - bits;
    const int total_bits = 256 * bits;
    const int bytes_per_tile = total_bits >> 3;

    const uint8_t* tptr = packed + tile_idx * static_cast<int64_t>(bytes_per_tile);
    const float scale = __ldg(&scales[tile_idx]);
    const int q = cptc_read_bits_wrap(tptr, tid * bits - m_bits, trellis_depth, total_bits);
    out_tiles[tile_idx * 256 + tid] = __ldg(&state_vals[q]) * scale;
}

std::tuple<torch::Tensor, torch::Tensor> mate_cuda_cptc_encode_tiles(
    torch::Tensor tiles,
    torch::Tensor state_vals,
    int64_t bits,
    int64_t trellis_depth,
    c10::optional<torch::Tensor> d_col = c10::nullopt,
    c10::optional<torch::Tensor> h_out = c10::nullopt,
    int64_t subspace_dim = 128,
    int64_t n_groups = 1,
    int64_t scale_iters = 3) {
    TORCH_CHECK(tiles.is_cuda() && state_vals.is_cuda(),
                "cptc_encode_tiles tensors must be CUDA tensors");
    TORCH_CHECK(tiles.dim() == 2 && tiles.size(1) == 256,
                "tiles must have shape [num_tiles, 256]");
    TORCH_CHECK(bits >= 1 && bits <= 6, "cptc_encode_tiles supports 1 <= bits <= 6");
    TORCH_CHECK(trellis_depth >= bits && trellis_depth <= 12,
                "cptc_encode_tiles supports bits <= trellis_depth <= 12");
    const int64_t n_surv = 1LL << (trellis_depth - bits);
    const int64_t max_surv = (bits <= 4) ? 256 : 128;
    TORCH_CHECK(n_surv <= max_surv,
                "cptc_encode_tiles exceeds shared-memory survivor limit");
    TORCH_CHECK(state_vals.numel() >= (1LL << trellis_depth),
                "state_vals must have at least 2^trellis_depth entries");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "cptc_encode_tiles requires subspace_dim in {64, 128}");
    TORCH_CHECK(n_groups >= 1, "cptc_encode_tiles requires n_groups >= 1");

    auto t_c = tiles.to(torch::kFloat32).contiguous();
    auto sv_c = state_vals.to(torch::kFloat32).contiguous();
    const int64_t num_tiles = t_c.size(0);
    const int64_t bpt = (256 * bits) >> 3;
    auto packed = torch::empty({num_tiles, bpt}, t_c.options().dtype(torch::kUInt8));
    auto scales = torch::empty({num_tiles}, t_c.options().dtype(torch::kFloat32));

    torch::Tensor d_c;
    const float* d_ptr = nullptr;
    int d_mode = 0;
    if (d_col.has_value() && d_col.value().defined() && d_col.value().numel() > 0) {
        d_c = d_col.value().to(t_c.device(), torch::kFloat32).contiguous();
        if (d_c.dim() == 2 && d_c.size(0) == num_tiles && d_c.size(1) == 256) {
            d_mode = 3;
        } else if (d_c.numel() == 256) {
            d_mode = 2;
        } else if (d_c.numel() == subspace_dim) {
            d_mode = 1;
        } else {
            TORCH_CHECK(false, "d_col must have shape [subspace_dim], [256], or [num_tiles, 256]");
        }
        d_ptr = d_c.data_ptr<float>();
    }

    torch::Tensor h_c;
    const float* h_ptr = nullptr;
    int h_mode = 0;
    int64_t h_len = 0;
    const int64_t tile_rows = 256 / subspace_dim;
    if (h_out.has_value() && h_out.value().defined() && h_out.value().numel() > 0) {
        h_c = h_out.value().to(t_c.device(), torch::kFloat32).contiguous();
        h_len = h_c.numel();
        h_mode = (h_len == tile_rows) ? 1 : 2;
        h_ptr = h_c.data_ptr<float>();
    }

    if (num_tiles > 0) {
        c10::cuda::CUDAGuard device_guard(t_c.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const unsigned int grid = static_cast<unsigned int>(num_tiles);
        const int depth_i = static_cast<int>(trellis_depth);
        const int sub_i = static_cast<int>(subspace_dim);
        const int ng_i = static_cast<int>(n_groups);
        const int iters_i = static_cast<int>(scale_iters > 0 ? scale_iters : 1);
        switch (static_cast<int>(bits)) {
            case 1:
                cptc_encode_tiles_kernel_impl<1><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
            case 2:
                cptc_encode_tiles_kernel_impl<2><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
            case 3:
                cptc_encode_tiles_kernel_impl<3><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
            case 4:
                cptc_encode_tiles_kernel_impl<4><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
            case 5:
                cptc_encode_tiles_kernel_impl<5><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
            case 6:
                cptc_encode_tiles_kernel_impl<6><<<grid, 256, 0, stream>>>(
                    t_c.data_ptr<float>(),
                    sv_c.data_ptr<float>(),
                    packed.data_ptr<uint8_t>(),
                    scales.data_ptr<float>(),
                    num_tiles,
                    depth_i,
                    d_ptr,
                    d_mode,
                    h_ptr,
                    h_mode,
                    h_len,
                    sub_i,
                    ng_i,
                    iters_i);
                break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(packed, scales);
}

torch::Tensor mate_cuda_cptc_decode_tiles(
    torch::Tensor packed,
    torch::Tensor scales,
    torch::Tensor state_vals,
    int64_t bits,
    int64_t trellis_depth) {
    TORCH_CHECK(packed.is_cuda() && scales.is_cuda() && state_vals.is_cuda(),
                "cptc_decode_tiles tensors must be CUDA tensors");
    TORCH_CHECK(bits >= 1 && bits <= 6, "cptc_decode_tiles supports 1 <= bits <= 6");
    TORCH_CHECK(trellis_depth >= bits && trellis_depth <= 16,
                "cptc_decode_tiles supports bits <= trellis_depth <= 16");
    TORCH_CHECK(state_vals.numel() >= (1LL << trellis_depth),
                "state_vals must have at least 2^trellis_depth entries");

    auto p_c = packed.to(torch::kUInt8).contiguous();
    auto sc_c = scales.to(torch::kFloat32).contiguous();
    auto sv_c = state_vals.to(torch::kFloat32).contiguous();
    const int64_t num_tiles = sc_c.numel();
    const int64_t bpt = (256 * bits) >> 3;
    TORCH_CHECK(p_c.numel() >= num_tiles * bpt,
                "packed buffer smaller than num_tiles * bytes_per_tile");

    auto out = torch::empty({num_tiles, 256}, sc_c.options().dtype(torch::kFloat32));
    if (num_tiles > 0) {
        c10::cuda::CUDAGuard device_guard(p_c.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        cptc_decode_tiles_kernel<<<static_cast<unsigned int>(num_tiles), 256, 0, stream>>>(
            p_c.data_ptr<uint8_t>(),
            sc_c.data_ptr<float>(),
            sv_c.data_ptr<float>(),
            out.data_ptr<float>(),
            num_tiles,
            static_cast<int>(bits),
            static_cast<int>(trellis_depth));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

constexpr uint32_t MATE_TILE_FLAG_CURVETQ_START = 0x1u;
constexpr uint32_t MATE_TILE_FLAG_XOR_TRELLIS_2B = 0x2u;

__device__ __forceinline__ uint32_t cptc_pack_tile_meta(
    float scale,
    uint32_t start_state,
    uint32_t flags) {
    const __half h = __float2half(scale);
    const uint16_t hbits = *reinterpret_cast<const uint16_t*>(&h);
    return static_cast<uint32_t>(hbits)
         | ((start_state & 0xFFFu) << 16)
         | ((flags & 0xFu) << 28);
}

__device__ __forceinline__ float cptc_unpack_tile_meta(
    uint32_t meta,
    uint32_t& start_state,
    uint32_t& flags) {
    const uint16_t hbits = static_cast<uint16_t>(meta & 0xFFFFu);
    start_state = (meta >> 16) & 0xFFFu;
    flags = (meta >> 28) & 0xFu;
    return __half2float(*reinterpret_cast<const __half*>(&hbits));
}

__device__ __forceinline__ int cptc_read_bits_linear(
    const uint8_t* __restrict__ stream,
    int bit_pos,
    int width,
    int m_bits,
    uint32_t start_state) {
    if (bit_pos >= 0) {
        return cptc_read_bits_le(stream, bit_pos, width);
    }
    const int pre_bits = -bit_pos;
    const int rem_bits = width - pre_bits;
    const uint32_t lo = (start_state >> (m_bits - pre_bits)) & ((1u << pre_bits) - 1u);
    const uint32_t hi = static_cast<uint32_t>(cptc_read_bits_le(stream, 0, rem_bits));
    return static_cast<int>((lo | (hi << pre_bits)) & ((1u << width) - 1u));
}

template <int BITS>
__global__ void __launch_bounds__(256, 1) cptc_df_viterbi_encode_tiles_kernel(
    const float* __restrict__ tiles,
    const float* __restrict__ state_vals,
    const float* __restrict__ m_lower,
    const float* __restrict__ d_rev,
    uint8_t* __restrict__ packed_out,
    float* __restrict__ scales_out,
    int32_t* __restrict__ tile_meta_out,
    int64_t num_tiles,
    int trellis_depth,
    const float* __restrict__ h_out,
    int h_out_mode,
    int64_t h_out_len,
    int subspace_dim,
    int n_groups,
    int scale_iters,
    int curvetq_start,
    int feedback_window,
    uint32_t extra_flags) {
    constexpr int N_SYM = 1 << BITS;
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int tid = threadIdx.x;
    const int m_bits = trellis_depth - BITS;
    const int n_surv = 1 << m_bits;
    const int surv_mask = n_surv - 1;
    const int bytes_per_tile = (256 * BITS) >> 3;
    const int tile_rows = 256 / subspace_dim;
    const int local_row = tid / subspace_dim;
    const int local_col = tid % subspace_dim;
    const int bp_stride = (BITS <= 4) ? 128 : 256;
    const int win = feedback_window;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t* sh_bp = dyn_smem;
    const size_t bp_bytes = ((static_cast<size_t>(n_surv) * static_cast<size_t>(bp_stride) + 15u) & ~static_cast<size_t>(15u));
    __half* sh_err_a = reinterpret_cast<__half*>(dyn_smem + bp_bytes);
    __half* sh_err_b = sh_err_a + static_cast<size_t>(n_surv) * static_cast<size_t>(win);

    __shared__ float sh_norm[256];
    __shared__ float sh_w[256];
    __shared__ float sh_ca[256];
    __shared__ float sh_cb[256];
    __shared__ float sh_r_prev[256];
    __shared__ uint8_t sh_syms[256];
    __shared__ uint8_t sh_best_syms[256];
    __shared__ int sh_best_s;
    __shared__ uint32_t sh_iter_start;
    __shared__ uint32_t sh_best_start;
    __shared__ float sh_scale;
    __shared__ float sh_best_err;
    __shared__ float sh_best_scale;
    __shared__ int sh_accept;

    float reg_sv[N_SYM];
    if (tid < n_surv) {
        const int q_base = tid << BITS;
        #pragma unroll
        for (int d = 0; d < N_SYM; ++d) {
            reg_sv[d] = __ldg(&state_vals[q_base | d]);
        }
    }

    const float d_val = fmaxf(__ldg(&d_rev[local_col]), 1e-12f);
    float h_val = 1.0f;
    if (h_out_mode == 1) {
        h_val = __ldg(&h_out[local_row]);
    } else if (h_out_mode == 2) {
        const int64_t row_idx = (tile_idx / static_cast<int64_t>(n_groups)) * tile_rows + local_row;
        if (row_idx < h_out_len) {
            h_val = __ldg(&h_out[row_idx]);
        }
    }

    const float raw_wt = fmaxf(d_val * h_val, 1e-12f);
    sh_ca[tid] = raw_wt;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ca[tid] += sh_ca[tid + stride];
        }
        __syncthreads();
    }
    const float mean_wt = fmaxf(sh_ca[0] / 256.0f, 1e-12f);
    const float wt_tid = raw_wt / mean_wt;
    sh_w[tid] = wt_tid;
    __syncthreads();

    const float w_val = tiles[tile_idx * 256 + tid];
    sh_ca[tid] = wt_tid * w_val * w_val;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ca[tid] += sh_ca[tid + stride];
        }
        __syncthreads();
    }

    float rms = sqrtf(sh_ca[0] / 256.0f);
    if (rms < 1e-8f) {
        rms = 1.0f;
    }

    if (tid == 0) {
        sh_scale = rms;
        sh_best_scale = rms;
        sh_best_err = 1e30f;
        sh_best_s = 0;
        sh_best_start = 0u;
        sh_iter_start = 0u;
    }
    __syncthreads();

    const int n_iters = (scale_iters > 0) ? scale_iters : 1;
    const int bp_row_off = tid * bp_stride;

    for (int iter = 0; iter < n_iters; ++iter) {
        const float cur_s = sh_scale;
        sh_norm[tid] = w_val / cur_s;
        __syncthreads();

        // For tail-biting mode, pick cycle start state via fast unconstrained Pass 1.
        if (curvetq_start == 0) {
            if (tid < n_surv) {
                sh_ca[tid] = 0.0f;
            }
            __syncthreads();
            for (int t = 0; t < 256; ++t) {
                const float tgt = sh_norm[t];
                const float wt = sh_w[t];
                if (tid < n_surv) {
                    const int q_base = tid << BITS;
                    float best_c = 1e30f;
                    const float* c_in = ((t & 1) == 0) ? sh_ca : sh_cb;
                    float* c_out = ((t & 1) == 0) ? sh_cb : sh_ca;
                    #pragma unroll
                    for (int d = 0; d < N_SYM; ++d) {
                        const int q = q_base | d;
                        const float diff = tgt - reg_sv[d];
                        const float c = c_in[q & surv_mask] + wt * diff * diff;
                        if (c < best_c) {
                            best_c = c;
                        }
                    }
                    c_out[tid] = best_c;
                }
                __syncthreads();
            }
            if (tid == 0) {
                int best_s = 0;
                float best_c = sh_ca[0];
                for (int s = 1; s < n_surv; ++s) {
                    if (sh_ca[s] < best_c) {
                        best_c = sh_ca[s];
                        best_s = s;
                    }
                }
                sh_best_s = best_s;
            }
            __syncthreads();
        }

        // Decision-Feedback Viterbi pass tracking causal survivor residuals r_t^(s).
        const int start_s = sh_best_s;
        if (tid < n_surv) {
            if (curvetq_start != 0) {
                sh_ca[tid] = 0.0f;
            } else {
                sh_ca[tid] = (tid == start_s) ? 0.0f : 1e30f;
            }
        }
        __syncthreads();

        int saved_lo = 0;
        for (int t = 0; t < 256; ++t) {
            const int lc = t % subspace_dim;
            const float tgt = sh_norm[t];
            const float wt = sh_w[t];
            __half* err_src = ((t & 1) == 0) ? sh_err_a : sh_err_b;
            __half* err_dst = ((t & 1) == 0) ? sh_err_b : sh_err_a;

            if (tid < n_surv) {
                float r_p = 0.0f;
                if (lc > 0) {
                    const int j0 = (lc > win) ? (lc - win) : 0;
                    const float* m_row = m_lower + lc * subspace_dim;
                    const __half* e_row = err_src + tid * win;
                    for (int j = j0; j < lc; ++j) {
                        r_p += __ldg(&m_row[j]) * __half2float(e_row[j % win]);
                    }
                }
                sh_r_prev[tid] = r_p;
            }
            __syncthreads();

            if (tid < n_surv) {
                const int q_base = tid << BITS;
                const float* c_in = ((t & 1) == 0) ? sh_ca : sh_cb;
                float* c_out = ((t & 1) == 0) ? sh_cb : sh_ca;
                float best_c = 1e30f;
                int best_d = 0;
                #pragma unroll
                for (int d = 0; d < N_SYM; ++d) {
                    const int q = q_base | d;
                    const int ps = q & surv_mask;
                    const float diff = (tgt + sh_r_prev[ps]) - reg_sv[d];
                    const float c = c_in[ps] + wt * diff * diff;
                    if (c < best_c) {
                        best_c = c;
                        best_d = d;
                    }
                }
                c_out[tid] = best_c;
                if constexpr (BITS <= 4) {
                    if ((t & 1) == 0) {
                        saved_lo = best_d;
                    } else {
                        sh_bp[bp_row_off + (t >> 1)] = static_cast<uint8_t>(saved_lo | (best_d << 4));
                    }
                } else {
                    sh_bp[bp_row_off + t] = static_cast<uint8_t>(best_d);
                }

                // Propagate winning predecessor's causal error window and record raw error e_t.
                const int best_prev = ((q_base | best_d) & surv_mask);
                __half* dst_row = err_dst + tid * win;
                if (lc > 0) {
                    const int j0 = (lc > win) ? (lc - win) : 0;
                    const __half* src_row = err_src + best_prev * win;
                    for (int j = j0; j < lc; ++j) {
                        dst_row[j % win] = src_row[j % win];
                    }
                }
                dst_row[lc % win] = __float2half(tgt - reg_sv[best_d]);
            }
            __syncthreads();
        }

        if (tid == 0) {
            int cur_s = start_s;
            if (curvetq_start != 0) {
                cur_s = 0;
                float best_c = sh_ca[0];
                for (int s = 1; s < n_surv; ++s) {
                    if (sh_ca[s] < best_c) {
                        best_c = sh_ca[s];
                        cur_s = s;
                    }
                }
            }
            for (int rev = 0; rev < 256; ++rev) {
                const int t = 255 - rev;
                int d;
                if constexpr (BITS <= 4) {
                    const int packed_bp = static_cast<int>(sh_bp[cur_s * 128 + (t >> 1)]);
                    d = ((t & 1) == 0) ? (packed_bp & 0xF) : (packed_bp >> 4);
                } else {
                    d = static_cast<int>(sh_bp[cur_s * 256 + t]);
                }
                const int q = (cur_s << BITS) | d;
                sh_syms[t] = static_cast<uint8_t>(q >> m_bits);
                sh_norm[t] = __ldg(&state_vals[q]);
                cur_s = q & surv_mask;
            }
            sh_iter_start = static_cast<uint32_t>(cur_s);
        }
        __syncthreads();

        // Refit tile scale and evaluate weighted residual error.
        const float u_val = sh_norm[tid];
        sh_ca[tid] = wt_tid * w_val * u_val;
        sh_cb[tid] = wt_tid * u_val * u_val;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_ca[tid] += sh_ca[tid + stride];
                sh_cb[tid] += sh_cb[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float dot_wu = sh_ca[0];
            const float dot_uu = sh_cb[0];
            float s_opt = cur_s;
            if (dot_uu > 1e-12f) {
                const float cand = dot_wu / dot_uu;
                if (isfinite(cand) && cand >= 0.0f) {
                    s_opt = cand;
                }
            }
            if (curvetq_start != 0) {
                s_opt = __half2float(__float2half(s_opt));
            }
            sh_scale = s_opt;
        }
        __syncthreads();

        const float s_eval = sh_scale;
        const float err_t = w_val - s_eval * u_val;
        sh_ca[tid] = wt_tid * err_t * err_t;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_ca[tid] += sh_ca[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (iter == 0 || sh_ca[0] < sh_best_err) {
                sh_best_err = sh_ca[0];
                sh_best_scale = s_eval;
                sh_best_start = sh_iter_start;
                sh_accept = 1;
            } else {
                sh_accept = 0;
            }
            if (sh_scale <= 1e-8f) {
                sh_scale = cur_s;
            }
        }
        __syncthreads();

        if (sh_accept) {
            sh_best_syms[tid] = sh_syms[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint8_t* out_ptr = packed_out + tile_idx * static_cast<int64_t>(bytes_per_tile);
        for (int i = 0; i < bytes_per_tile; ++i) {
            out_ptr[i] = 0;
        }
        for (int t = 0; t < 256; ++t) {
            cptc_write_bits_le(out_ptr, t * BITS, BITS, static_cast<int>(sh_best_syms[t]));
        }
        scales_out[tile_idx] = sh_best_scale;
        if (tile_meta_out != nullptr) {
            const uint32_t fl = extra_flags | ((curvetq_start != 0) ? MATE_TILE_FLAG_CURVETQ_START : 0u);
            tile_meta_out[tile_idx] = static_cast<int32_t>(
                cptc_pack_tile_meta(sh_best_scale, sh_best_start, fl));
        }
    }
}

__global__ void __launch_bounds__(256, 4) cptc_decode_tiles_curvetq_kernel(
    const uint8_t* __restrict__ packed,
    const int32_t* __restrict__ tile_meta,
    const float* __restrict__ state_vals,
    float* __restrict__ out_tiles,
    int64_t num_tiles,
    int bits,
    int trellis_depth) {
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int tid = threadIdx.x;
    const int m_bits = trellis_depth - bits;
    const int total_bits = 256 * bits;
    const int bytes_per_tile = total_bits >> 3;

    const uint8_t* tptr = packed + tile_idx * static_cast<int64_t>(bytes_per_tile);
    const uint32_t meta = static_cast<uint32_t>(__ldg(&tile_meta[tile_idx]));
    uint32_t start_state = 0u;
    uint32_t flags = 0u;
    const float scale = cptc_unpack_tile_meta(meta, start_state, flags);
    const int q = ((flags & MATE_TILE_FLAG_CURVETQ_START) != 0u)
        ? cptc_read_bits_linear(tptr, tid * bits - m_bits, trellis_depth, m_bits, start_state)
        : cptc_read_bits_wrap(tptr, tid * bits - m_bits, trellis_depth, total_bits);
    out_tiles[tile_idx * 256 + tid] = __ldg(&state_vals[q]) * scale;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mate_cuda_cptc_df_viterbi_encode_tiles(
    torch::Tensor tiles,
    torch::Tensor state_vals,
    torch::Tensor m_lower,
    torch::Tensor d_rev,
    int64_t bits,
    int64_t trellis_depth,
    c10::optional<torch::Tensor> h_out = c10::nullopt,
    int64_t subspace_dim = 128,
    int64_t n_groups = 1,
    int64_t scale_iters = 2,
    bool curvetq_start = false,
    int64_t feedback_window = 0,
    int64_t extra_flags = 0) {
    TORCH_CHECK(tiles.is_cuda() && state_vals.is_cuda() && m_lower.is_cuda() && d_rev.is_cuda(),
                "cptc_df_viterbi_encode_tiles tensors must be CUDA tensors");
    TORCH_CHECK(tiles.dim() == 2 && tiles.size(1) == 256,
                "tiles must have shape [num_tiles, 256]");
    TORCH_CHECK(bits >= 1 && bits <= 6, "cptc_df_viterbi_encode_tiles supports 1 <= bits <= 6");
    TORCH_CHECK(trellis_depth >= bits && trellis_depth <= 12,
                "cptc_df_viterbi_encode_tiles supports bits <= trellis_depth <= 12");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "cptc_df_viterbi_encode_tiles requires subspace_dim in {64, 128}");
    TORCH_CHECK(m_lower.dim() == 2 && m_lower.size(0) == subspace_dim && m_lower.size(1) == subspace_dim,
                "m_lower must have shape [subspace_dim, subspace_dim]");
    TORCH_CHECK(d_rev.numel() == subspace_dim, "d_rev must have length subspace_dim");
    const int64_t n_surv = 1LL << (trellis_depth - bits);
    const int64_t max_surv = (bits <= 4) ? 256 : 128;
    TORCH_CHECK(n_surv <= max_surv,
                "cptc_df_viterbi_encode_tiles exceeds survivor limit");

    auto t_c = tiles.to(torch::kFloat32).contiguous();
    auto sv_c = state_vals.to(torch::kFloat32).contiguous();
    auto m_c = m_lower.to(torch::kFloat32).contiguous();
    auto d_c = d_rev.to(torch::kFloat32).contiguous();
    const int64_t num_tiles = t_c.size(0);
    const int64_t bpt = (256 * bits) >> 3;
    auto packed = torch::empty({num_tiles, bpt}, t_c.options().dtype(torch::kUInt8));
    auto scales = torch::empty({num_tiles}, t_c.options().dtype(torch::kFloat32));
    auto tile_meta = torch::empty({num_tiles}, t_c.options().dtype(torch::kInt32));

    torch::Tensor h_c;
    const float* h_ptr = nullptr;
    int h_mode = 0;
    int64_t h_len = 0;
    const int64_t tile_rows = 256 / subspace_dim;
    if (h_out.has_value() && h_out.value().defined() && h_out.value().numel() > 0) {
        h_c = h_out.value().to(t_c.device(), torch::kFloat32).contiguous();
        h_len = h_c.numel();
        h_mode = (h_len == tile_rows) ? 1 : 2;
        h_ptr = h_c.data_ptr<float>();
    }

    int win = static_cast<int>(feedback_window > 0 ? feedback_window : subspace_dim);
    if (win > static_cast<int>(subspace_dim)) {
        win = static_cast<int>(subspace_dim);
    }
    const size_t bp_stride = (bits <= 4) ? 128u : 256u;
    const size_t bp_bytes = ((static_cast<size_t>(n_surv) * bp_stride + 15u) & ~static_cast<size_t>(15u));
    // Keep default SMEM within 32 KB at L=10 when feedback_window == 0, or request dynamic SMEM fallback.
    size_t dyn_smem = bp_bytes + 2u * static_cast<size_t>(n_surv) * static_cast<size_t>(win) * sizeof(__half);

    if (num_tiles > 0) {
        c10::cuda::CUDAGuard device_guard(t_c.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const unsigned int grid = static_cast<unsigned int>(num_tiles);
        const int depth_i = static_cast<int>(trellis_depth);
        const int sub_i = static_cast<int>(subspace_dim);
        const int ng_i = static_cast<int>(n_groups);
        const int iters_i = static_cast<int>(scale_iters > 0 ? scale_iters : 1);
        const int cq_i = curvetq_start ? 1 : 0;
        const uint32_t fl_u = static_cast<uint32_t>(extra_flags & 0xF);

        auto launch_df = [&](auto kernel_fn) {
            if (dyn_smem > 48u * 1024u) {
                cudaFuncSetAttribute(
                    kernel_fn,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(dyn_smem));
            }
            kernel_fn<<<grid, 256, dyn_smem, stream>>>(
                t_c.data_ptr<float>(),
                sv_c.data_ptr<float>(),
                m_c.data_ptr<float>(),
                d_c.data_ptr<float>(),
                packed.data_ptr<uint8_t>(),
                scales.data_ptr<float>(),
                tile_meta.data_ptr<int32_t>(),
                num_tiles,
                depth_i,
                h_ptr,
                h_mode,
                h_len,
                sub_i,
                ng_i,
                iters_i,
                cq_i,
                win,
                fl_u);
        };

        switch (static_cast<int>(bits)) {
            case 1: launch_df(cptc_df_viterbi_encode_tiles_kernel<1>); break;
            case 2: launch_df(cptc_df_viterbi_encode_tiles_kernel<2>); break;
            case 3: launch_df(cptc_df_viterbi_encode_tiles_kernel<3>); break;
            case 4: launch_df(cptc_df_viterbi_encode_tiles_kernel<4>); break;
            case 5: launch_df(cptc_df_viterbi_encode_tiles_kernel<5>); break;
            case 6: launch_df(cptc_df_viterbi_encode_tiles_kernel<6>); break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(packed, scales, tile_meta);
}

torch::Tensor mate_cuda_cptc_decode_tiles_curvetq(
    torch::Tensor packed,
    torch::Tensor tile_meta,
    torch::Tensor state_vals,
    int64_t bits,
    int64_t trellis_depth) {
    TORCH_CHECK(packed.is_cuda() && tile_meta.is_cuda() && state_vals.is_cuda(),
                "cptc_decode_tiles_curvetq tensors must be CUDA tensors");
    TORCH_CHECK(bits >= 1 && bits <= 6, "cptc_decode_tiles_curvetq supports 1 <= bits <= 6");
    TORCH_CHECK(trellis_depth >= bits && trellis_depth <= 16,
                "cptc_decode_tiles_curvetq supports bits <= trellis_depth <= 16");
    TORCH_CHECK(state_vals.numel() >= (1LL << trellis_depth),
                "state_vals must have at least 2^trellis_depth entries");

    auto p_c = packed.to(torch::kUInt8).contiguous();
    auto m_c = tile_meta.to(torch::kInt32).contiguous();
    auto sv_c = state_vals.to(torch::kFloat32).contiguous();
    const int64_t num_tiles = m_c.numel();
    const int64_t bpt = (256 * bits) >> 3;
    TORCH_CHECK(p_c.numel() >= num_tiles * bpt,
                "packed buffer smaller than num_tiles * bytes_per_tile");

    auto out = torch::empty({num_tiles, 256}, sv_c.options().dtype(torch::kFloat32));
    if (num_tiles > 0) {
        c10::cuda::CUDAGuard device_guard(p_c.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        cptc_decode_tiles_curvetq_kernel<<<static_cast<unsigned int>(num_tiles), 256, 0, stream>>>(
            p_c.data_ptr<uint8_t>(),
            m_c.data_ptr<int32_t>(),
            sv_c.data_ptr<float>(),
            out.data_ptr<float>(),
            num_tiles,
            static_cast<int>(bits),
            static_cast<int>(trellis_depth));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// ===========================================================================
// Kernel 7: mate_cuda_sample_logits
//   Single-block sorting-free GPU top-k / top-p / temperature sampler.
//   Supports [V] or [1, V] BF16/FP16/FP32 logits -> [1] int64 token ID.
//   Uses O(V) 32-bin histogram pivot search + Gumbel-Max rejection (no sort,
//   no host sync, CUDA-Graph safe).
// ===========================================================================

static constexpr int SAMPLE_BLOCK_THREADS = 256;
static constexpr int SAMPLE_NUM_WARPS = SAMPLE_BLOCK_THREADS / 32;
static constexpr int SAMPLE_HIST_BINS = 32;

__device__ __forceinline__ float sanitize_logit_f32(float v) {
    if (isnan(v) || v < -1e30f) return -1e30f;
    if (v > 1e30f) return 1e30f;
    return v;
}

__device__ __forceinline__ float gumbel_noise_u64(uint64_t seed, uint64_t idx) {
    uint64_t x = seed ^ ((idx + 1ULL) * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    const float u = (static_cast<float>(x >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ void block_argmax_256(
    float val,
    int64_t idx,
    float* sh_val,
    int64_t* sh_idx,
    float& out_val,
    int64_t& out_idx) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sh_val[warp] = val;
        sh_idx[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < SAMPLE_NUM_WARPS) ? sh_val[lane] : -INFINITY;
        int64_t wi = (lane < SAMPLE_NUM_WARPS) ? sh_idx[lane] : -1;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sh_val[0] = wv;
            sh_idx[0] = wi;
        }
    }
    __syncthreads();
    out_val = sh_val[0];
    out_idx = sh_idx[0];
}

__device__ __forceinline__ float block_reduce_sum_f32_256(float val, float* sh_buf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) {
        sh_buf[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < SAMPLE_NUM_WARPS) ? sh_buf[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            wv += __shfl_down_sync(0xFFFFFFFFu, wv, offset);
        }
        if (lane == 0) {
            sh_buf[0] = wv;
        }
    }
    __syncthreads();
    return sh_buf[0];
}

__device__ __forceinline__ int block_reduce_sum_i32_256(int val, int* sh_buf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) {
        sh_buf[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < SAMPLE_NUM_WARPS) ? sh_buf[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            wv += __shfl_down_sync(0xFFFFFFFFu, wv, offset);
        }
        if (lane == 0) {
            sh_buf[0] = wv;
        }
    }
    __syncthreads();
    return sh_buf[0];
}

__device__ __forceinline__ float block_reduce_min_f32_256(float val, float* sh_buf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fminf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    if (lane == 0) {
        sh_buf[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < SAMPLE_NUM_WARPS) ? sh_buf[lane] : INFINITY;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            wv = fminf(wv, __shfl_down_sync(0xFFFFFFFFu, wv, offset));
        }
        if (lane == 0) {
            sh_buf[0] = wv;
        }
    }
    __syncthreads();
    return sh_buf[0];
}

template <typename InT>
__global__ void __launch_bounds__(SAMPLE_BLOCK_THREADS, 1)
sample_logits_kernel(
    const InT* __restrict__ logits,
    int64_t* __restrict__ out_token,
    int64_t vocab,
    float temperature,
    float top_p,
    int64_t top_k,
    uint64_t seed) {
    __shared__ float sh_val[SAMPLE_NUM_WARPS];
    __shared__ int64_t sh_idx[SAMPLE_NUM_WARPS];
    __shared__ float sh_f[SAMPLE_NUM_WARPS];
    __shared__ int sh_i[SAMPLE_NUM_WARPS];
    __shared__ int sh_cnt[SAMPLE_HIST_BINS];
    __shared__ float sh_mass[SAMPLE_HIST_BINS];
    __shared__ float sh_lo;
    __shared__ float sh_hi;

    const int tid = static_cast<int>(threadIdx.x);

    // Fast path 1: Greedy argmax (temperature <= 0 or top_k == 1).
    if (temperature <= 0.0f || top_k == 1) {
        float best_v = -INFINITY;
        int64_t best_i = -1;
        for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
            const float v = sanitize_logit_f32(to_f32(logits[i]));
            if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
                best_v = v;
                best_i = i;
            }
        }
        float final_v = 0.0f;
        int64_t final_i = 0;
        block_argmax_256(best_v, best_i, sh_val, sh_idx, final_v, final_i);
        if (tid == 0) {
            out_token[0] = (final_i >= 0) ? final_i : 0;
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;
    const bool use_topk = (top_k > 0 && top_k < vocab);
    const bool use_topp = (top_p > 0.0f && top_p < 1.0f);

    // Fast path 2: Pure temperature Gumbel-Max (single O(V) pass, no sort).
    if (!use_topk && !use_topp) {
        float best_v = -INFINITY;
        int64_t best_i = -1;
        for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
            const float raw = sanitize_logit_f32(to_f32(logits[i]));
            const float score = (raw <= -1e29f)
                ? -1e30f
                : (raw * inv_temp + gumbel_noise_u64(seed, static_cast<uint64_t>(i)));
            if (score > best_v || (score == best_v && (best_i < 0 || i < best_i))) {
                best_v = score;
                best_i = i;
            }
        }
        float final_v = 0.0f;
        int64_t final_i = 0;
        block_argmax_256(best_v, best_i, sh_val, sh_idx, final_v, final_i);
        if (tid == 0) {
            out_token[0] = (final_i >= 0) ? final_i : 0;
        }
        return;
    }

    // Pass 1: Find max scaled logit, min finite scaled logit, and argmax fallback.
    float loc_max = -INFINITY;
    int64_t loc_argmax = -1;
    float loc_min = INFINITY;
    for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
        const float raw = sanitize_logit_f32(to_f32(logits[i]));
        const float s = (raw <= -1e29f) ? -1e30f : (raw * inv_temp);
        if (s > loc_max || (s == loc_max && (loc_argmax < 0 || i < loc_argmax))) {
            loc_max = s;
            loc_argmax = i;
        }
        if (s > -1e29f && s < loc_min) {
            loc_min = s;
        }
    }
    float max_val = 0.0f;
    int64_t argmax_idx = 0;
    block_argmax_256(loc_max, loc_argmax, sh_val, sh_idx, max_val, argmax_idx);
    const float min_val = block_reduce_min_f32_256(loc_min, sh_f);

    float tau = -1e30f;

    if (min_val < max_val && max_val > -1e29f) {
        // Stage A: Sorting-free Top-K threshold via 32-bin histogram pivot search.
        if (use_topk) {
            const float pad = 1e-4f * fmaxf(1.0f, fabsf(min_val));
            float lo = min_val - pad;
            float hi = max_val;
            for (int iter = 0; iter < 5; ++iter) {
                const float width = hi - lo;
                if (width <= 1e-6f * fmaxf(1.0f, fabsf(hi))) {
                    break;
                }
                if (tid < SAMPLE_HIST_BINS) {
                    sh_cnt[tid] = 0;
                }
                __syncthreads();

                const float inv_w = static_cast<float>(SAMPLE_HIST_BINS) / width;
                int local_above = 0;
                for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
                    const float raw = sanitize_logit_f32(to_f32(logits[i]));
                    if (raw <= -1e29f) continue;
                    const float s = raw * inv_temp;
                    if (s > hi) {
                        local_above += 1;
                    } else if (s > lo) {
                        int b = static_cast<int>((s - lo) * inv_w);
                        if (b < 0) b = 0;
                        if (b >= SAMPLE_HIST_BINS) b = SAMPLE_HIST_BINS - 1;
                        atomicAdd(&sh_cnt[b], 1);
                    }
                }
                const int above_cnt = block_reduce_sum_i32_256(local_above, sh_i);
                if (tid == 0) {
                    int cum = above_cnt;
                    int chosen = 0;
                    for (int b = SAMPLE_HIST_BINS - 1; b >= 0; --b) {
                        cum += sh_cnt[b];
                        if (cum >= static_cast<int>(top_k)) {
                            chosen = b;
                            break;
                        }
                    }
                    const float step = width / static_cast<float>(SAMPLE_HIST_BINS);
                    sh_lo = lo + static_cast<float>(chosen) * step;
                    sh_hi = lo + static_cast<float>(chosen + 1) * step;
                }
                __syncthreads();
                lo = sh_lo;
                hi = sh_hi;
            }
            tau = lo;
        }

        // Stage B: Sorting-free Top-P threshold via 32-bin probability-mass search.
        if (use_topp) {
            float loc_z = 0.0f;
            for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
                const float raw = sanitize_logit_f32(to_f32(logits[i]));
                if (raw <= -1e29f) continue;
                const float s = raw * inv_temp;
                if (s >= tau) {
                    loc_z += expf(s - max_val);
                }
            }
            const float z_sum = block_reduce_sum_f32_256(loc_z, sh_f);
            const float target_mass = top_p * z_sum;

            const float base_lo = fmaxf(tau, fmaxf(min_val, max_val - 40.0f));
            const float pad = 1e-4f * fmaxf(1.0f, fabsf(base_lo));
            float lo = base_lo - pad;
            float hi = max_val;

            for (int iter = 0; iter < 5; ++iter) {
                const float width = hi - lo;
                if (width <= 1e-6f * fmaxf(1.0f, fabsf(hi))) {
                    break;
                }
                if (tid < SAMPLE_HIST_BINS) {
                    sh_mass[tid] = 0.0f;
                }
                __syncthreads();

                const float inv_w = static_cast<float>(SAMPLE_HIST_BINS) / width;
                float local_above = 0.0f;
                for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
                    const float raw = sanitize_logit_f32(to_f32(logits[i]));
                    if (raw <= -1e29f) continue;
                    const float s = raw * inv_temp;
                    if (s < tau) continue;
                    if (s > hi) {
                        local_above += expf(s - max_val);
                    } else if (s > lo) {
                        int b = static_cast<int>((s - lo) * inv_w);
                        if (b < 0) b = 0;
                        if (b >= SAMPLE_HIST_BINS) b = SAMPLE_HIST_BINS - 1;
                        atomicAdd(&sh_mass[b], expf(s - max_val));
                    }
                }
                const float above_mass = block_reduce_sum_f32_256(local_above, sh_f);
                if (tid == 0) {
                    float cum = above_mass;
                    int chosen = 0;
                    for (int b = SAMPLE_HIST_BINS - 1; b >= 0; --b) {
                        cum += sh_mass[b];
                        if (cum >= target_mass) {
                            chosen = b;
                            break;
                        }
                    }
                    const float step = width / static_cast<float>(SAMPLE_HIST_BINS);
                    sh_lo = lo + static_cast<float>(chosen) * step;
                    sh_hi = lo + static_cast<float>(chosen + 1) * step;
                }
                __syncthreads();
                lo = sh_lo;
                hi = sh_hi;
            }
            tau = fmaxf(tau, lo);
        }
    } else {
        tau = max_val;
    }

    // Final Pass: Gumbel-Max sampling over surviving tokens (s >= tau).
    float best_v = -INFINITY;
    int64_t best_i = -1;
    for (int64_t i = tid; i < vocab; i += SAMPLE_BLOCK_THREADS) {
        const float raw = sanitize_logit_f32(to_f32(logits[i]));
        if (raw <= -1e29f) continue;
        const float s = raw * inv_temp;
        if (s >= tau) {
            const float score = s + gumbel_noise_u64(seed, static_cast<uint64_t>(i));
            if (score > best_v || (score == best_v && (best_i < 0 || i < best_i))) {
                best_v = score;
                best_i = i;
            }
        }
    }
    float final_v = 0.0f;
    int64_t final_i = -1;
    block_argmax_256(best_v, best_i, sh_val, sh_idx, final_v, final_i);
    if (tid == 0) {
        out_token[0] = (final_i >= 0) ? final_i : ((argmax_idx >= 0) ? argmax_idx : 0);
    }
}

torch::Tensor mate_cuda_sample_logits(
    torch::Tensor logits,
    double temperature,
    double top_p,
    int64_t top_k,
    uint64_t seed,
    c10::optional<torch::Tensor> out_token_opt = c10::nullopt) {
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(logits.dim() == 1 || (logits.dim() == 2 && logits.size(0) == 1),
                "logits must have shape [V] or [1, V]");
    const int64_t vocab = logits.size(-1);
    TORCH_CHECK(vocab > 0, "vocab size must be > 0");

    c10::cuda::CUDAGuard device_guard(logits.device());
    auto logits_c = logits.contiguous();
    torch::Tensor out_token;
    if (out_token_opt.has_value()) {
        out_token = out_token_opt.value();
        TORCH_CHECK(out_token.is_cuda(), "out_token must be a CUDA tensor");
        TORCH_CHECK(out_token.scalar_type() == torch::kInt64, "out_token must be int64");
        TORCH_CHECK(out_token.numel() >= 1 && out_token.is_contiguous(),
                    "out_token must be contiguous with at least 1 element");
    } else {
        out_token = torch::empty({1}, logits_c.options().dtype(torch::kInt64));
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float temp_f = static_cast<float>(temperature);
    const float top_p_f = static_cast<float>(top_p);

    if (logits_c.scalar_type() == torch::kFloat32) {
        sample_logits_kernel<float><<<1, SAMPLE_BLOCK_THREADS, 0, stream>>>(
            logits_c.data_ptr<float>(),
            out_token.data_ptr<int64_t>(),
            vocab, temp_f, top_p_f, top_k, seed);
    } else if (logits_c.scalar_type() == torch::kFloat16) {
        sample_logits_kernel<__half><<<1, SAMPLE_BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __half*>(logits_c.data_ptr<at::Half>()),
            out_token.data_ptr<int64_t>(),
            vocab, temp_f, top_p_f, top_k, seed);
    } else if (logits_c.scalar_type() == torch::kBFloat16) {
        sample_logits_kernel<__nv_bfloat16><<<1, SAMPLE_BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_c.data_ptr<at::BFloat16>()),
            out_token.data_ptr<int64_t>(),
            vocab, temp_f, top_p_f, top_k, seed);
    } else {
        TORCH_CHECK(false, "logits must be float32, float16, or bfloat16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_token;
}

// ===========================================================================
// S2b: Fused Double-Hadamard (DH) inverse FWHT prologues for
//      residual_rmsnorm_fwht_i8 and swiglu_packed_fwht_i8
// ===========================================================================

__device__ __forceinline__ float load_sign_f32(
    const void* __restrict__ ptr, int idx, int is_i8) {
    if (is_i8) {
        return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

static constexpr int kDhResNormSmemMaxIn = 8192;

template <typename InT, int SUBSPACE_DIM, int DH_SUBSPACE_DIM>
__global__ void residual_rmsnorm_fwht_i8_dh_kernel(
    const InT* __restrict__ x_in,
    const void* __restrict__ residual_in,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    const void* __restrict__ dh_out_signs,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    InT* __restrict__ updated_res_out,
    InT* __restrict__ normed_out,
    int x_dh_dim,
    int in_features,
    int padded_in,
    int n_dh_groups,
    int n_groups,
    int res_dtype_code,
    int w_dtype_code,
    int sign_is_i8,
    int dh_sign_is_i8,
    float eps,
    float weight_offset,
    int32_t* __restrict__ x_bias_out = nullptr) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const int64_t row_x_off = m * static_cast<int64_t>(x_dh_dim);
    const int64_t row_in_off = m * static_cast<int64_t>(in_features);
    const int64_t row_out_off = m * static_cast<int64_t>(padded_in);
    const int64_t row_sc_off = m * static_cast<int64_t>(n_groups);
    const int64_t row_bias_off = m * static_cast<int64_t>(padded_in >> 6);

    const InT* row_x = x_in + row_x_off;
    InT* row_res_out = updated_res_out + row_in_off;
    InT* row_norm_out = (normed_out != nullptr) ? (normed_out + row_in_off) : nullptr;
    int32_t* row_bias_out = (x_bias_out != nullptr) ? (x_bias_out + row_bias_off) : nullptr;

    // Cache updated residual in SMEM for H <= 8192 so Pass 2 avoids global readback.
    extern __shared__ uint4 dh_res_smem_u4[];
    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    const bool use_smem = (in_features <= kDhResNormSmemMaxIn);
    InT* sh_res = use_smem ? reinterpret_cast<InT*>(dh_res_smem_u4) : nullptr;

    constexpr int DH_ELEMS = DH_SUBSPACE_DIM / 32;
    constexpr int OUT_ELEMS = SUBSPACE_DIM / 32;
    constexpr uintptr_t DH_VEC_MASK = (DH_SUBSPACE_DIM == 128) ? 7u : 3u;
    constexpr uintptr_t DH_SIGN_MASK = (DH_SUBSPACE_DIM == 128) ? 3u : 1u;
    constexpr uintptr_t OUT_VEC_MASK = (SUBSPACE_DIM == 128) ? 7u : 3u;
    constexpr uintptr_t OUT_SIGN_MASK = (SUBSPACE_DIM == 128) ? 3u : 1u;

    const __nv_bfloat16* row_res_bf16 =
        (residual_in != nullptr && res_dtype_code == 2)
            ? (reinterpret_cast<const __nv_bfloat16*>(residual_in) + row_in_off)
            : nullptr;
    const __nv_bfloat16* w_bf16 =
        (w_dtype_code == 2) ? reinterpret_cast<const __nv_bfloat16*>(norm_weight) : nullptr;
    const int8_t* dh_s_i8 = dh_sign_is_i8 ? reinterpret_cast<const int8_t*>(dh_out_signs) : nullptr;
    const int8_t* s_i8 = sign_is_i8 ? reinterpret_cast<const int8_t*>(signs_in) : nullptr;

    const bool x_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        ((reinterpret_cast<uintptr_t>(row_x) & DH_VEC_MASK) == 0u);
    const bool dh_store_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        ((reinterpret_cast<uintptr_t>(row_res_out) & DH_VEC_MASK) == 0u) &&
        (residual_in == nullptr ||
         (row_res_bf16 != nullptr &&
          ((reinterpret_cast<uintptr_t>(row_res_bf16) & DH_VEC_MASK) == 0u))) &&
        (dh_s_i8 != nullptr && ((reinterpret_cast<uintptr_t>(dh_s_i8) & DH_SIGN_MASK) == 0u));

    const InT* res_src = use_smem ? sh_res : row_res_out;
    const bool out_res_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        (use_smem || ((reinterpret_cast<uintptr_t>(row_res_out) & OUT_VEC_MASK) == 0u));
    const bool w_vec_bf16 =
        (w_bf16 != nullptr) &&
        ((reinterpret_cast<uintptr_t>(w_bf16) & OUT_VEC_MASK) == 0u);
    const bool norm_out_vec_bf16 =
        std::is_same<InT, __nv_bfloat16>::value &&
        (row_norm_out != nullptr) &&
        ((reinterpret_cast<uintptr_t>(row_norm_out) & OUT_VEC_MASK) == 0u);
    const bool sign_vec_i8 =
        (s_i8 != nullptr) &&
        ((reinterpret_cast<uintptr_t>(s_i8) & OUT_SIGN_MASK) == 0u);

    // Pass 1: inverse signed FWHT on x -> add residual -> store updated_res (+ SMEM) + accumulate sq
    float local_sq = 0.0f;
    for (int g = warp_id; g < n_dh_groups; g += n_warps) {
        const int group_col = g * DH_SUBSPACE_DIM;
        const int col_base = group_col + lane * DH_ELEMS;
        float dv[DH_ELEMS];
        if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
            if (x_vec_bf16) {
                if constexpr (DH_SUBSPACE_DIM == 128) {
                    const uint2 vx = *reinterpret_cast<const uint2*>(row_x + col_base);
                    const float2 f01 = mate_v2::v2_bf16x2_to_f32x2(vx.x);
                    const float2 f23 = mate_v2::v2_bf16x2_to_f32x2(vx.y);
                    dv[0] = f01.x;
                    dv[1] = f01.y;
                    dv[2] = f23.x;
                    dv[3] = f23.y;
                } else {
                    const uint32_t vx = *reinterpret_cast<const uint32_t*>(row_x + col_base);
                    const float2 f01 = mate_v2::v2_bf16x2_to_f32x2(vx);
                    dv[0] = f01.x;
                    dv[1] = f01.y;
                }
            } else {
                #pragma unroll
                for (int e = 0; e < DH_ELEMS; ++e) {
                    dv[e] = mate_v2::v2_to_f32(row_x[col_base + e]);
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < DH_ELEMS; ++e) {
                dv[e] = mate_v2::v2_to_f32(row_x[col_base + e]);
            }
        }

        if constexpr (DH_SUBSPACE_DIM == 64) {
            mate_v2::v2_fwht_64(dv[0], dv[1], lane);
        } else {
            mate_v2::v2_fwht_128(dv[0], dv[1], dv[2], dv[3], lane);
        }

        bool handled_vec = false;
        if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
            if (dh_store_vec_bf16 && (col_base + DH_ELEMS <= in_features)) {
                handled_vec = true;
                if constexpr (DH_SUBSPACE_DIM == 128) {
                    const char4 sv = *reinterpret_cast<const char4*>(dh_s_i8 + col_base);
                    float h0 = dv[0] * static_cast<float>(sv.x);
                    float h1 = dv[1] * static_cast<float>(sv.y);
                    float h2 = dv[2] * static_cast<float>(sv.z);
                    float h3 = dv[3] * static_cast<float>(sv.w);
                    if (row_res_bf16 != nullptr) {
                        const uint2 vr = *reinterpret_cast<const uint2*>(row_res_bf16 + col_base);
                        const float2 r01 = mate_v2::v2_bf16x2_to_f32x2(vr.x);
                        const float2 r23 = mate_v2::v2_bf16x2_to_f32x2(vr.y);
                        h0 += r01.x;
                        h1 += r01.y;
                        h2 += r23.x;
                        h3 += r23.y;
                    }
                    const uint2 packed = make_uint2(
                        mate_v2::v2_f32x2_to_bf16x2(h0, h1),
                        mate_v2::v2_f32x2_to_bf16x2(h2, h3));
                    *reinterpret_cast<uint2*>(row_res_out + col_base) = packed;
                    if (use_smem) {
                        *reinterpret_cast<uint2*>(sh_res + col_base) = packed;
                    }
                    local_sq = fmaf(h0, h0, local_sq);
                    local_sq = fmaf(h1, h1, local_sq);
                    local_sq = fmaf(h2, h2, local_sq);
                    local_sq = fmaf(h3, h3, local_sq);
                } else {
                    const char2 sv = *reinterpret_cast<const char2*>(dh_s_i8 + col_base);
                    float h0 = dv[0] * static_cast<float>(sv.x);
                    float h1 = dv[1] * static_cast<float>(sv.y);
                    if (row_res_bf16 != nullptr) {
                        const uint32_t vr = *reinterpret_cast<const uint32_t*>(row_res_bf16 + col_base);
                        const float2 r01 = mate_v2::v2_bf16x2_to_f32x2(vr);
                        h0 += r01.x;
                        h1 += r01.y;
                    }
                    const uint32_t packed = mate_v2::v2_f32x2_to_bf16x2(h0, h1);
                    *reinterpret_cast<uint32_t*>(row_res_out + col_base) = packed;
                    if (use_smem) {
                        *reinterpret_cast<uint32_t*>(sh_res + col_base) = packed;
                    }
                    local_sq = fmaf(h0, h0, local_sq);
                    local_sq = fmaf(h1, h1, local_sq);
                }
            }
        }
        if (!handled_vec) {
            #pragma unroll
            for (int e = 0; e < DH_ELEMS; ++e) {
                const int c = col_base + e;
                if (c < in_features) {
                    float hv = dv[e] * load_sign_f32(dh_out_signs, c, dh_sign_is_i8);
                    if (residual_in != nullptr) {
                        hv += mate_v2::v2_load_typed(residual_in, row_in_off + c, res_dtype_code);
                    }
                    const InT hv_out = mate_v2::v2_from_f32<InT>(hv);
                    row_res_out[c] = hv_out;
                    if (use_smem) {
                        sh_res[c] = hv_out;
                    }
                    local_sq = fmaf(hv, hv, local_sq);
                }
            }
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

    // Pass 2: RMSNorm (from SMEM when H <= 8192) + signs_in + forward FWHT + INT8 quant
    for (int g = warp_id; g < n_groups; g += n_warps) {
        const int group_col = g * SUBSPACE_DIM;
        const int col_base = group_col + lane * OUT_ELEMS;
        float vals[OUT_ELEMS];

        if (col_base + OUT_ELEMS <= in_features) {
            float hv[OUT_ELEMS];
            bool loaded_h_vec = false;
            if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                if (out_res_vec_bf16) {
                    loaded_h_vec = true;
                    if constexpr (SUBSPACE_DIM == 128) {
                        const uint2 vh = *reinterpret_cast<const uint2*>(res_src + col_base);
                        const float2 h01 = mate_v2::v2_bf16x2_to_f32x2(vh.x);
                        const float2 h23 = mate_v2::v2_bf16x2_to_f32x2(vh.y);
                        hv[0] = h01.x;
                        hv[1] = h01.y;
                        hv[2] = h23.x;
                        hv[3] = h23.y;
                    } else {
                        const uint32_t vh = *reinterpret_cast<const uint32_t*>(res_src + col_base);
                        const float2 h01 = mate_v2::v2_bf16x2_to_f32x2(vh);
                        hv[0] = h01.x;
                        hv[1] = h01.y;
                    }
                }
            }
            if (!loaded_h_vec) {
                #pragma unroll
                for (int e = 0; e < OUT_ELEMS; ++e) {
                    hv[e] = mate_v2::v2_to_f32(res_src[col_base + e]);
                }
            }

            float wv[OUT_ELEMS];
            if (w_vec_bf16) {
                if constexpr (SUBSPACE_DIM == 128) {
                    const uint2 vw = *reinterpret_cast<const uint2*>(w_bf16 + col_base);
                    const float2 w01 = mate_v2::v2_bf16x2_to_f32x2(vw.x);
                    const float2 w23 = mate_v2::v2_bf16x2_to_f32x2(vw.y);
                    wv[0] = w01.x + weight_offset;
                    wv[1] = w01.y + weight_offset;
                    wv[2] = w23.x + weight_offset;
                    wv[3] = w23.y + weight_offset;
                } else {
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(w_bf16 + col_base);
                    const float2 w01 = mate_v2::v2_bf16x2_to_f32x2(vw);
                    wv[0] = w01.x + weight_offset;
                    wv[1] = w01.y + weight_offset;
                }
            } else {
                #pragma unroll
                for (int e = 0; e < OUT_ELEMS; ++e) {
                    wv[e] = mate_v2::v2_load_typed(norm_weight, col_base + e, w_dtype_code) + weight_offset;
                }
            }

            float normed[OUT_ELEMS];
            #pragma unroll
            for (int e = 0; e < OUT_ELEMS; ++e) {
                normed[e] = hv[e] * inv_rms * wv[e];
            }

            if (row_norm_out != nullptr) {
                bool stored_vec = false;
                if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
                    if (norm_out_vec_bf16) {
                        stored_vec = true;
                        if constexpr (SUBSPACE_DIM == 128) {
                            *reinterpret_cast<uint2*>(row_norm_out + col_base) = make_uint2(
                                mate_v2::v2_f32x2_to_bf16x2(normed[0], normed[1]),
                                mate_v2::v2_f32x2_to_bf16x2(normed[2], normed[3]));
                        } else {
                            *reinterpret_cast<uint32_t*>(row_norm_out + col_base) =
                                mate_v2::v2_f32x2_to_bf16x2(normed[0], normed[1]);
                        }
                    }
                }
                if (!stored_vec) {
                    #pragma unroll
                    for (int e = 0; e < OUT_ELEMS; ++e) {
                        row_norm_out[col_base + e] = mate_v2::v2_from_f32<InT>(normed[e]);
                    }
                }
            }

            if (sign_vec_i8) {
                if constexpr (SUBSPACE_DIM == 128) {
                    const char4 sv = *reinterpret_cast<const char4*>(s_i8 + col_base);
                    vals[0] = normed[0] * static_cast<float>(sv.x);
                    vals[1] = normed[1] * static_cast<float>(sv.y);
                    vals[2] = normed[2] * static_cast<float>(sv.z);
                    vals[3] = normed[3] * static_cast<float>(sv.w);
                } else {
                    const char2 sv = *reinterpret_cast<const char2*>(s_i8 + col_base);
                    vals[0] = normed[0] * static_cast<float>(sv.x);
                    vals[1] = normed[1] * static_cast<float>(sv.y);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < OUT_ELEMS; ++e) {
                    vals[e] = normed[e] * load_sign_f32(signs_in, col_base + e, sign_is_i8);
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < OUT_ELEMS; ++e) {
                const int c = col_base + e;
                if (c < in_features) {
                    const float hv = mate_v2::v2_to_f32(res_src[c]);
                    const float wv = mate_v2::v2_load_typed(norm_weight, c, w_dtype_code) + weight_offset;
                    const float normed = hv * inv_rms * wv;
                    if (row_norm_out != nullptr) {
                        row_norm_out[c] = mate_v2::v2_from_f32<InT>(normed);
                    }
                    vals[e] = normed * load_sign_f32(signs_in, c, sign_is_i8);
                } else {
                    vals[e] = 0.0f;
                }
            }
        }

        if constexpr (SUBSPACE_DIM == 64) {
            mate_v2::v2_fwht_64(vals[0], vals[1], lane);
            mate_v2::v2_warp_store_i8_64(
                vals[0], vals[1], lane,
                x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                (row_bias_out != nullptr) ? (row_bias_out + g) : nullptr);
        } else {
            mate_v2::v2_fwht_128(vals[0], vals[1], vals[2], vals[3], lane);
            mate_v2::v2_warp_store_i8_128(
                vals[0], vals[1], vals[2], vals[3], lane,
                x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                (row_bias_out != nullptr) ? (row_bias_out + (g << 1)) : nullptr);
        }
    }
    mate_v2::v2_pdl_trigger_launch_completion();
}

template <typename InT>
static void dispatch_res_rmsnorm_fwht_i8_dh(
    const InT* x_ptr,
    const void* res_ptr,
    const void* w_ptr,
    const void* s_ptr,
    const void* dh_s_ptr,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    InT* res_out_ptr,
    InT* normed_out_ptr,
    int64_t batch_m,
    int x_dh_dim,
    int in_features,
    int padded_in,
    int n_dh_groups,
    int n_groups,
    int res_dtype_code,
    int w_dtype_code,
    int sign_is_i8,
    int dh_sign_is_i8,
    float eps,
    float weight_offset,
    int64_t subspace_dim,
    int64_t dh_subspace_dim,
    cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    const dim3 grid(static_cast<unsigned int>(batch_m), 1u, 1u);
    const int max_groups = (n_dh_groups > n_groups) ? n_dh_groups : n_groups;
    const int n_warps = (max_groups < 1) ? 1 : ((max_groups > 32) ? 32 : max_groups);
    const int threads = n_warps * 32;
    const size_t smem_bytes =
        (in_features <= kDhResNormSmemMaxIn)
            ? (static_cast<size_t>(in_features) * sizeof(InT))
            : 0u;

    if (subspace_dim == 128 && dh_subspace_dim == 128) {
        residual_rmsnorm_fwht_i8_dh_kernel<InT, 128, 128><<<grid, threads, smem_bytes, stream>>>(
            x_ptr, res_ptr, w_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            x_dh_dim, in_features, padded_in, n_dh_groups, n_groups,
            res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8, eps, weight_offset, x_bias_ptr);
    } else if (subspace_dim == 128 && dh_subspace_dim == 64) {
        residual_rmsnorm_fwht_i8_dh_kernel<InT, 128, 64><<<grid, threads, smem_bytes, stream>>>(
            x_ptr, res_ptr, w_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            x_dh_dim, in_features, padded_in, n_dh_groups, n_groups,
            res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8, eps, weight_offset, x_bias_ptr);
    } else if (subspace_dim == 64 && dh_subspace_dim == 128) {
        residual_rmsnorm_fwht_i8_dh_kernel<InT, 64, 128><<<grid, threads, smem_bytes, stream>>>(
            x_ptr, res_ptr, w_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            x_dh_dim, in_features, padded_in, n_dh_groups, n_groups,
            res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8, eps, weight_offset, x_bias_ptr);
    } else {
        residual_rmsnorm_fwht_i8_dh_kernel<InT, 64, 64><<<grid, threads, smem_bytes, stream>>>(
            x_ptr, res_ptr, w_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr, res_out_ptr, normed_out_ptr,
            x_dh_dim, in_features, padded_in, n_dh_groups, n_groups,
            res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8, eps, weight_offset, x_bias_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_residual_rmsnorm_fwht_i8_dh_run(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt,
    torch::Tensor dh_out_signs,
    int64_t dh_subspace_dim,
    torch::Tensor* x_bias_out_t) {
    TORCH_CHECK(x.is_cuda() && norm_weight.is_cuda() && signs_in.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(dh_subspace_dim == 64 || dh_subspace_dim == 128, "dh_subspace_dim must be 64 or 128");

    auto dh_s_c = dh_out_signs.contiguous();
    TORCH_CHECK(dh_s_c.is_cuda(), "dh_out_signs must be CUDA");
    TORCH_CHECK(dh_s_c.scalar_type() == torch::kChar || dh_s_c.scalar_type() == torch::kFloat32,
                "dh_out_signs must be int8 or float32");

    const int64_t x_dh_dim = x.size(-1);
    const int64_t in_features = norm_weight.numel();
    TORCH_CHECK(x_dh_dim % dh_subspace_dim == 0, "x last dim must be divisible by dh_subspace_dim");
    TORCH_CHECK(in_features > 0 && in_features <= x_dh_dim, "norm_weight size must be in (0, x.size(-1)]");
    TORCH_CHECK(dh_s_c.numel() >= x_dh_dim, "dh_out_signs length must be >= x.size(-1)");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");

    const int n_dh_groups = static_cast<int>(x_dh_dim / dh_subspace_dim);
    const int n_groups = static_cast<int>(padded_in / subspace_dim);

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto w_c = norm_weight.contiguous();
    auto s_c = signs_in.contiguous();
    TORCH_CHECK(s_c.scalar_type() == torch::kChar || s_c.scalar_type() == torch::kFloat32,
                "signs_in must be int8 or float32");

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.defined() && residual.numel() > 0) {
        res_c = residual.contiguous();
        res_ptr = res_c.data_ptr();
        res_dtype_code = mate_v2::v2_scalar_type_to_code(res_c.scalar_type());
    }

    const int64_t batch_m = x_c.numel() / x_dh_dim;

    torch::Tensor normed_out_t;
    bool has_normed_out = false;
    if (normed_out_opt.has_value() && normed_out_opt.value().defined() && normed_out_opt.value().numel() > 0) {
        normed_out_t = normed_out_opt.value();
        TORCH_CHECK(normed_out_t.is_cuda() && normed_out_t.is_contiguous() &&
                    normed_out_t.scalar_type() == x_c.scalar_type() &&
                    normed_out_t.numel() == batch_m * in_features,
                    "normed_out must be a contiguous CUDA tensor matching x dtype and [..., in_features]");
        has_normed_out = true;
    }

    std::vector<int64_t> out_sizes(x_c.sizes().begin(), x_c.sizes().end());
    out_sizes.back() = padded_in;
    std::vector<int64_t> sc_sizes(x_c.sizes().begin(), x_c.sizes().end());
    sc_sizes.back() = n_groups;
    std::vector<int64_t> res_sizes(x_c.sizes().begin(), x_c.sizes().end());
    res_sizes.back() = in_features;

    auto x_i8 = torch::empty(out_sizes, x_c.options().dtype(torch::kChar));
    auto x_sc = torch::empty(sc_sizes, x_c.options().dtype(torch::kFloat32));
    auto updated_res = torch::empty(res_sizes, x_c.options());

    int32_t* x_bias_ptr = nullptr;
    if (x_bias_out_t != nullptr) {
        std::vector<int64_t> bias_sizes(x_c.sizes().begin(), x_c.sizes().end());
        bias_sizes.back() = padded_in / 64;
        *x_bias_out_t = torch::empty(bias_sizes, x_c.options().dtype(torch::kInt32));
        x_bias_ptr = x_bias_out_t->data_ptr<int32_t>();
    }

    if (batch_m == 0) {
        return std::make_tuple(x_i8, x_sc, updated_res);
    }

    const int w_dtype_code = mate_v2::v2_scalar_type_to_code(w_c.scalar_type());
    const int sign_is_i8 = (s_c.scalar_type() == torch::kChar) ? 1 : 0;
    const int dh_sign_is_i8 = (dh_s_c.scalar_type() == torch::kChar) ? 1 : 0;
    const float eps_f = static_cast<float>(eps);
    const float offset_f = static_cast<float>(weight_offset);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x_c.scalar_type() == torch::kFloat32) {
        float* normed_ptr = has_normed_out ? normed_out_t.data_ptr<float>() : nullptr;
        dispatch_res_rmsnorm_fwht_i8_dh<float>(
            x_c.data_ptr<float>(), res_ptr, w_c.data_ptr(), s_c.data_ptr(), dh_s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), updated_res.data_ptr<float>(), normed_ptr,
            batch_m, static_cast<int>(x_dh_dim), static_cast<int>(in_features), static_cast<int>(padded_in),
            n_dh_groups, n_groups, res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8,
            eps_f, offset_f, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        __half* normed_ptr = has_normed_out
            ? reinterpret_cast<__half*>(normed_out_t.data_ptr<at::Half>())
            : nullptr;
        dispatch_res_rmsnorm_fwht_i8_dh<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()), res_ptr, w_c.data_ptr(),
            s_c.data_ptr(), dh_s_c.data_ptr(), x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            reinterpret_cast<__half*>(updated_res.data_ptr<at::Half>()), normed_ptr,
            batch_m, static_cast<int>(x_dh_dim), static_cast<int>(in_features), static_cast<int>(padded_in),
            n_dh_groups, n_groups, res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8,
            eps_f, offset_f, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        __nv_bfloat16* normed_ptr = has_normed_out
            ? reinterpret_cast<__nv_bfloat16*>(normed_out_t.data_ptr<at::BFloat16>())
            : nullptr;
        dispatch_res_rmsnorm_fwht_i8_dh<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()), res_ptr, w_c.data_ptr(),
            s_c.data_ptr(), dh_s_c.data_ptr(), x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(updated_res.data_ptr<at::BFloat16>()), normed_ptr,
            batch_m, static_cast<int>(x_dh_dim), static_cast<int>(in_features), static_cast<int>(padded_in),
            n_dh_groups, n_groups, res_dtype_code, w_dtype_code, sign_is_i8, dh_sign_is_i8,
            eps_f, offset_f, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return std::make_tuple(x_i8, x_sc, updated_res);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_residual_rmsnorm_fwht_i8_entry(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> dh_out_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0) {
    const bool use_dh = dh_out_signs_opt.has_value() &&
                        dh_out_signs_opt.value().defined() &&
                        dh_out_signs_opt.value().numel() > 0 &&
                        dh_subspace_dim > 0;
    if (!use_dh) {
        return mate_v2::mate_cuda_residual_rmsnorm_fwht_i8(
            x, residual, norm_weight, signs_in, eps, padded_in, subspace_dim, weight_offset, normed_out_opt);
    }
    return mate_cuda_residual_rmsnorm_fwht_i8_dh_run(
        std::move(x), std::move(residual), std::move(norm_weight), std::move(signs_in),
        eps, padded_in, subspace_dim, weight_offset, std::move(normed_out_opt),
        dh_out_signs_opt.value(), dh_subspace_dim, nullptr);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_residual_rmsnorm_fwht_i8_xbias_entry(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor norm_weight,
    torch::Tensor signs_in,
    double eps,
    int64_t padded_in,
    int64_t subspace_dim,
    double weight_offset,
    c10::optional<torch::Tensor> normed_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> dh_out_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0) {
    const bool use_dh = dh_out_signs_opt.has_value() &&
                        dh_out_signs_opt.value().defined() &&
                        dh_out_signs_opt.value().numel() > 0 &&
                        dh_subspace_dim > 0;
    if (!use_dh) {
        return mate_v2::mate_cuda_residual_rmsnorm_fwht_i8_xbias(
            x, residual, norm_weight, signs_in, eps, padded_in, subspace_dim, weight_offset, normed_out_opt);
    }
    torch::Tensor x_bias;
    auto res = mate_cuda_residual_rmsnorm_fwht_i8_dh_run(
        std::move(x), std::move(residual), std::move(norm_weight), std::move(signs_in),
        eps, padded_in, subspace_dim, weight_offset, std::move(normed_out_opt),
        dh_out_signs_opt.value(), dh_subspace_dim, &x_bias);
    return std::make_tuple(std::get<0>(res), std::get<1>(res), x_bias, std::get<2>(res));
}

template <typename InT, int SUBSPACE_DIM, int DH_SUBSPACE_DIM>
__global__ void swiglu_packed_fwht_i8_dh_kernel(
    const InT* __restrict__ gate_up,
    const void* __restrict__ signs_in,
    const void* __restrict__ dh_out_signs,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_sc_out,
    int64_t total_work,
    int inter_dim,
    int padded_in,
    int n_groups,
    int n_work_per_row,
    int dh_up_sign_offset,
    int sign_is_i8,
    int dh_sign_is_i8,
    int32_t* __restrict__ x_bias_out = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t work_idx = static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (work_idx >= total_work) {
        return;
    }

    const int64_t m = work_idx / n_work_per_row;
    const int w = static_cast<int>(work_idx - m * n_work_per_row);
    const InT* row_gate = gate_up + m * (2LL * inter_dim);
    const InT* row_up = row_gate + inter_dim;
    const int64_t row_out_off = m * static_cast<int64_t>(padded_in);
    const int64_t row_sc_off = m * static_cast<int64_t>(n_groups);
    const int64_t row_bias_off = m * static_cast<int64_t>(padded_in >> 6);
    int32_t* row_bias_out = (x_bias_out != nullptr) ? (x_bias_out + row_bias_off) : nullptr;

    if constexpr (SUBSPACE_DIM == DH_SUBSPACE_DIM) {
        const int g = w;
        const int group_col = g * SUBSPACE_DIM;
        constexpr int ELEMS = SUBSPACE_DIM / 32;
        const int c0 = group_col + lane * ELEMS;
        float v[ELEMS];

        if (group_col < inter_dim) {
            float gv[ELEMS];
            float uv[ELEMS];
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                gv[e] = mate_v2::v2_to_f32(row_gate[c0 + e]);
                uv[e] = mate_v2::v2_to_f32(row_up[c0 + e]);
            }
            if constexpr (DH_SUBSPACE_DIM == 64) {
                mate_v2::v2_fwht_64(gv[0], gv[1], lane);
                mate_v2::v2_fwht_64(uv[0], uv[1], lane);
            } else {
                mate_v2::v2_fwht_128(gv[0], gv[1], gv[2], gv[3], lane);
                mate_v2::v2_fwht_128(uv[0], uv[1], uv[2], uv[3], lane);
            }
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                const int c = c0 + e;
                const float g_unrot = gv[e] * load_sign_f32(dh_out_signs, c, dh_sign_is_i8);
                const float u_unrot = uv[e] * load_sign_f32(dh_out_signs, dh_up_sign_offset + c, dh_sign_is_i8);
                v[e] = mate_v2::glu_act_mul_f32<false>(g_unrot, u_unrot) *
                       load_sign_f32(signs_in, c, sign_is_i8);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                v[e] = 0.0f;
            }
        }

        if constexpr (SUBSPACE_DIM == 64) {
            mate_v2::v2_fwht_64(v[0], v[1], lane);
            mate_v2::v2_warp_store_i8_64(
                v[0], v[1], lane,
                x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                (row_bias_out != nullptr) ? (row_bias_out + g) : nullptr);
        } else {
            mate_v2::v2_fwht_128(v[0], v[1], v[2], v[3], lane);
            mate_v2::v2_warp_store_i8_128(
                v[0], v[1], v[2], v[3], lane,
                x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
                (row_bias_out != nullptr) ? (row_bias_out + (g << 1)) : nullptr);
        }
    } else if constexpr (SUBSPACE_DIM == 128 && DH_SUBSPACE_DIM == 64) {
        // 1 output 128-group = two 64-element DH blocks
        __shared__ float sh_buf[4][128];
        const int g = w;
        const int group_col = g * 128;

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sub_col = group_col + sub * 64;
            const int c0 = sub_col + lane * 2;
            if (sub_col < inter_dim) {
                float g0 = mate_v2::v2_to_f32(row_gate[c0 + 0]);
                float g1 = mate_v2::v2_to_f32(row_gate[c0 + 1]);
                float u0 = mate_v2::v2_to_f32(row_up[c0 + 0]);
                float u1 = mate_v2::v2_to_f32(row_up[c0 + 1]);
                mate_v2::v2_fwht_64(g0, g1, lane);
                mate_v2::v2_fwht_64(u0, u1, lane);
                g0 *= load_sign_f32(dh_out_signs, c0 + 0, dh_sign_is_i8);
                g1 *= load_sign_f32(dh_out_signs, c0 + 1, dh_sign_is_i8);
                u0 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 0, dh_sign_is_i8);
                u1 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 1, dh_sign_is_i8);
                sh_buf[warp_in_blk][sub * 64 + lane * 2 + 0] =
                    mate_v2::glu_act_mul_f32<false>(g0, u0) * load_sign_f32(signs_in, c0 + 0, sign_is_i8);
                sh_buf[warp_in_blk][sub * 64 + lane * 2 + 1] =
                    mate_v2::glu_act_mul_f32<false>(g1, u1) * load_sign_f32(signs_in, c0 + 1, sign_is_i8);
            } else {
                sh_buf[warp_in_blk][sub * 64 + lane * 2 + 0] = 0.0f;
                sh_buf[warp_in_blk][sub * 64 + lane * 2 + 1] = 0.0f;
            }
        }
        __syncwarp();
        float v0 = sh_buf[warp_in_blk][lane * 4 + 0];
        float v1 = sh_buf[warp_in_blk][lane * 4 + 1];
        float v2 = sh_buf[warp_in_blk][lane * 4 + 2];
        float v3 = sh_buf[warp_in_blk][lane * 4 + 3];
        mate_v2::v2_fwht_128(v0, v1, v2, v3, lane);
        mate_v2::v2_warp_store_i8_128(
            v0, v1, v2, v3, lane,
            x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g,
            (row_bias_out != nullptr) ? (row_bias_out + (g << 1)) : nullptr);
    } else {
        // SUBSPACE_DIM == 64 && DH_SUBSPACE_DIM == 128:
        // 1 DH 128-block -> up to two 64-element output groups
        __shared__ float sh_buf[4][128];
        const int sg = w;
        const int group_col = sg * 128;
        const int c0 = group_col + lane * 4;
        if (group_col < inter_dim) {
            float g0 = mate_v2::v2_to_f32(row_gate[c0 + 0]);
            float g1 = mate_v2::v2_to_f32(row_gate[c0 + 1]);
            float g2 = mate_v2::v2_to_f32(row_gate[c0 + 2]);
            float g3 = mate_v2::v2_to_f32(row_gate[c0 + 3]);
            float u0 = mate_v2::v2_to_f32(row_up[c0 + 0]);
            float u1 = mate_v2::v2_to_f32(row_up[c0 + 1]);
            float u2 = mate_v2::v2_to_f32(row_up[c0 + 2]);
            float u3 = mate_v2::v2_to_f32(row_up[c0 + 3]);
            mate_v2::v2_fwht_128(g0, g1, g2, g3, lane);
            mate_v2::v2_fwht_128(u0, u1, u2, u3, lane);
            g0 *= load_sign_f32(dh_out_signs, c0 + 0, dh_sign_is_i8);
            g1 *= load_sign_f32(dh_out_signs, c0 + 1, dh_sign_is_i8);
            g2 *= load_sign_f32(dh_out_signs, c0 + 2, dh_sign_is_i8);
            g3 *= load_sign_f32(dh_out_signs, c0 + 3, dh_sign_is_i8);
            u0 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 0, dh_sign_is_i8);
            u1 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 1, dh_sign_is_i8);
            u2 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 2, dh_sign_is_i8);
            u3 *= load_sign_f32(dh_out_signs, dh_up_sign_offset + c0 + 3, dh_sign_is_i8);
            sh_buf[warp_in_blk][lane * 4 + 0] =
                mate_v2::glu_act_mul_f32<false>(g0, u0) * load_sign_f32(signs_in, c0 + 0, sign_is_i8);
            sh_buf[warp_in_blk][lane * 4 + 1] =
                mate_v2::glu_act_mul_f32<false>(g1, u1) * load_sign_f32(signs_in, c0 + 1, sign_is_i8);
            sh_buf[warp_in_blk][lane * 4 + 2] =
                mate_v2::glu_act_mul_f32<false>(g2, u2) * load_sign_f32(signs_in, c0 + 2, sign_is_i8);
            sh_buf[warp_in_blk][lane * 4 + 3] =
                mate_v2::glu_act_mul_f32<false>(g3, u3) * load_sign_f32(signs_in, c0 + 3, sign_is_i8);
        } else {
            sh_buf[warp_in_blk][lane * 4 + 0] = 0.0f;
            sh_buf[warp_in_blk][lane * 4 + 1] = 0.0f;
            sh_buf[warp_in_blk][lane * 4 + 2] = 0.0f;
            sh_buf[warp_in_blk][lane * 4 + 3] = 0.0f;
        }
        __syncwarp();

        const int g0_idx = sg * 2;
        if (g0_idx < n_groups) {
            float v0 = sh_buf[warp_in_blk][lane * 2 + 0];
            float v1 = sh_buf[warp_in_blk][lane * 2 + 1];
            mate_v2::v2_fwht_64(v0, v1, lane);
            mate_v2::v2_warp_store_i8_64(
                v0, v1, lane,
                x_i8_out + row_out_off + group_col, x_sc_out + row_sc_off + g0_idx,
                (row_bias_out != nullptr) ? (row_bias_out + g0_idx) : nullptr);
        }
        const int g1_idx = sg * 2 + 1;
        if (g1_idx < n_groups) {
            float v0 = sh_buf[warp_in_blk][64 + lane * 2 + 0];
            float v1 = sh_buf[warp_in_blk][64 + lane * 2 + 1];
            mate_v2::v2_fwht_64(v0, v1, lane);
            mate_v2::v2_warp_store_i8_64(
                v0, v1, lane,
                x_i8_out + row_out_off + group_col + 64, x_sc_out + row_sc_off + g1_idx,
                (row_bias_out != nullptr) ? (row_bias_out + g1_idx) : nullptr);
        }
    }
    mate_v2::v2_pdl_trigger_launch_completion();
}

template <typename InT>
static void dispatch_swiglu_packed_fwht_i8_dh(
    const InT* gate_ptr,
    const void* s_ptr,
    const void* dh_s_ptr,
    int8_t* x_i8_ptr,
    float* x_sc_ptr,
    int64_t batch_m,
    int inter_dim,
    int padded_in,
    int n_groups,
    int dh_up_sign_offset,
    int sign_is_i8,
    int dh_sign_is_i8,
    int64_t subspace_dim,
    int64_t dh_subspace_dim,
    cudaStream_t stream,
    int32_t* x_bias_ptr = nullptr) {
    const int n_work_per_row = (subspace_dim == 64 && dh_subspace_dim == 128)
        ? ((n_groups + 1) / 2)
        : n_groups;
    const int64_t total_work = batch_m * static_cast<int64_t>(n_work_per_row);
    const int threads = (total_work <= 256) ? 32 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid = static_cast<int>((total_work + warps_per_blk - 1) / warps_per_blk);
    if (grid <= 0) {
        return;
    }

    if (subspace_dim == 128 && dh_subspace_dim == 128) {
        swiglu_packed_fwht_i8_dh_kernel<InT, 128, 128><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr,
            total_work, inter_dim, padded_in, n_groups, n_work_per_row,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, x_bias_ptr);
    } else if (subspace_dim == 128 && dh_subspace_dim == 64) {
        swiglu_packed_fwht_i8_dh_kernel<InT, 128, 64><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr,
            total_work, inter_dim, padded_in, n_groups, n_work_per_row,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, x_bias_ptr);
    } else if (subspace_dim == 64 && dh_subspace_dim == 128) {
        swiglu_packed_fwht_i8_dh_kernel<InT, 64, 128><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr,
            total_work, inter_dim, padded_in, n_groups, n_work_per_row,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, x_bias_ptr);
    } else {
        swiglu_packed_fwht_i8_dh_kernel<InT, 64, 64><<<grid, threads, 0, stream>>>(
            gate_ptr, s_ptr, dh_s_ptr, x_i8_ptr, x_sc_ptr,
            total_work, inter_dim, padded_in, n_groups, n_work_per_row,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, x_bias_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static std::tuple<torch::Tensor, torch::Tensor>
mate_cuda_swiglu_packed_fwht_i8_dh_run(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim,
    torch::Tensor dh_out_signs,
    int64_t dh_subspace_dim,
    torch::Tensor* x_bias_out_t) {
    TORCH_CHECK(gate_up.is_cuda() && signs_in.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(dh_subspace_dim == 64 || dh_subspace_dim == 128, "dh_subspace_dim must be 64 or 128");
    TORCH_CHECK((gate_up.size(-1) & 1) == 0, "gate_up last dim must be even");

    auto dh_s_c = dh_out_signs.contiguous();
    TORCH_CHECK(dh_s_c.is_cuda(), "dh_out_signs must be CUDA");
    TORCH_CHECK(dh_s_c.scalar_type() == torch::kChar || dh_s_c.scalar_type() == torch::kFloat32,
                "dh_out_signs must be int8 or float32");

    const int64_t inter_dim = gate_up.size(-1) / 2;
    TORCH_CHECK(inter_dim % dh_subspace_dim == 0,
                "gate_up half-dim (inter_dim) must be divisible by dh_subspace_dim");
    TORCH_CHECK(padded_in % subspace_dim == 0 && padded_in >= inter_dim,
                "padded_in must be divisible by subspace_dim and >= inter_dim");
    TORCH_CHECK(dh_s_c.numel() == 2 * inter_dim || dh_s_c.numel() == inter_dim,
                "dh_out_signs must have length 2*inter_dim or inter_dim");
    const int dh_up_sign_offset = (dh_s_c.numel() == 2 * inter_dim) ? static_cast<int>(inter_dim) : 0;

    const int n_groups = static_cast<int>(padded_in / subspace_dim);
    c10::cuda::CUDAGuard device_guard(gate_up.device());
    auto gate_c = gate_up.contiguous();
    auto s_c = signs_in.contiguous();
    TORCH_CHECK(s_c.scalar_type() == torch::kChar || s_c.scalar_type() == torch::kFloat32,
                "signs_in must be int8 or float32");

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
    if (batch_m == 0) {
        return std::make_tuple(x_i8, x_sc);
    }

    const int sign_is_i8 = (s_c.scalar_type() == torch::kChar) ? 1 : 0;
    const int dh_sign_is_i8 = (dh_s_c.scalar_type() == torch::kChar) ? 1 : 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (gate_c.scalar_type() == torch::kFloat32) {
        dispatch_swiglu_packed_fwht_i8_dh<float>(
            gate_c.data_ptr<float>(), s_c.data_ptr(), dh_s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            batch_m, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else if (gate_c.scalar_type() == torch::kFloat16) {
        dispatch_swiglu_packed_fwht_i8_dh<__half>(
            reinterpret_cast<const __half*>(gate_c.data_ptr<at::Half>()),
            s_c.data_ptr(), dh_s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            batch_m, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else if (gate_c.scalar_type() == torch::kBFloat16) {
        dispatch_swiglu_packed_fwht_i8_dh<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr<at::BFloat16>()),
            s_c.data_ptr(), dh_s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
            batch_m, static_cast<int>(inter_dim), static_cast<int>(padded_in), n_groups,
            dh_up_sign_offset, sign_is_i8, dh_sign_is_i8, subspace_dim, dh_subspace_dim, stream, x_bias_ptr);
    } else {
        TORCH_CHECK(false, "gate_up must be float32, float16, or bfloat16");
    }
    return std::make_tuple(x_i8, x_sc);
}

static std::tuple<torch::Tensor, torch::Tensor>
mate_cuda_swiglu_packed_fwht_i8_entry(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim,
    c10::optional<torch::Tensor> dh_out_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0) {
    const bool use_dh = dh_out_signs_opt.has_value() &&
                        dh_out_signs_opt.value().defined() &&
                        dh_out_signs_opt.value().numel() > 0 &&
                        dh_subspace_dim > 0;
    if (!use_dh) {
        return mate_v2::mate_cuda_swiglu_packed_fwht_i8(
            gate_up, signs_in, padded_in, subspace_dim);
    }
    return mate_cuda_swiglu_packed_fwht_i8_dh_run(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim,
        dh_out_signs_opt.value(), dh_subspace_dim, nullptr);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mate_cuda_swiglu_packed_fwht_i8_xbias_entry(
    torch::Tensor gate_up,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim,
    c10::optional<torch::Tensor> dh_out_signs_opt = c10::nullopt,
    int64_t dh_subspace_dim = 0) {
    const bool use_dh = dh_out_signs_opt.has_value() &&
                        dh_out_signs_opt.value().defined() &&
                        dh_out_signs_opt.value().numel() > 0 &&
                        dh_subspace_dim > 0;
    if (!use_dh) {
        return mate_v2::mate_cuda_swiglu_packed_fwht_i8_xbias(
            gate_up, signs_in, padded_in, subspace_dim);
    }
    torch::Tensor x_bias;
    auto res = mate_cuda_swiglu_packed_fwht_i8_dh_run(
        std::move(gate_up), std::move(signs_in), padded_in, subspace_dim,
        dh_out_signs_opt.value(), dh_subspace_dim, &x_bias);
    return std::make_tuple(std::get<0>(res), std::get<1>(res), x_bias);
}

}  // namespace mate_cuda

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mate_cuda_signed_fwht", &mate_cuda::mate_cuda_signed_fwht,
          "Warp-butterfly signed FWHT (BF16/FP16/FP32 -> FP32/FP16/BF16)",
          py::arg("x"),
          py::arg("signs_in"),
          py::arg("subspace_dim"),
          py::arg("inverse"),
          py::arg("out_dtype_code") = 0);
    m.def("mate_cuda_sample_logits", &mate_cuda::mate_cuda_sample_logits,
          "Single-block sorting-free GPU top-k/top-p/temperature sampler (BF16/FP16/FP32 -> int64[1])",
          py::arg("logits"),
          py::arg("temperature"),
          py::arg("top_p"),
          py::arg("top_k"),
          py::arg("seed"),
          py::arg("out_token") = c10::nullopt);
    m.def("mate_cuda_trellis_gemv", &mate_cuda::mate_cuda_trellis_gemv,
          "Zero-smem-LUT warp-shuffle trellis GEMV (L=8..16, K=1..6, M=1/2/4+)");
    m.def("mate_cuda_e8_decode_attn", &mate_cuda::mate_cuda_e8_decode_attn,
          "Split-KV GQA E8 KV decode attention with Softmax-Tail V-Skip");
    m.def("mate_cuda_e8_pack_token", &mate_cuda::mate_cuda_e8_pack_token,
          "Single-launch GPU E8 KV token encoder and bit-packer");
    m.def("mate_cuda_e8_rotate", &mate_cuda::mate_cuda_e8_rotate,
          "Fused warp-register FWHT + SO(4) E8 KV rotation (D=64/128/256)");
    m.def("mate_cuda_rmsnorm_fwht", &mate_cuda::mate_cuda_rmsnorm_fwht,
          "Fused single-launch RMSNorm + signs_in + warp-butterfly FWHT");
    m.def("mate_cuda_step_advance", &mate_cuda::mate_cuda_step_advance,
          "In-graph 1-thread decode step advance (token_id <- next_token, pos++, seq_len++)",
          py::arg("token_id"),
          py::arg("next_token"),
          py::arg("pos_t"),
          py::arg("seq_len_t"),
          py::arg("max_seq_len"));
    m.def("mate_cuda_cptc_encode_tiles", &mate_cuda::mate_cuda_cptc_encode_tiles,
          "Native CUDA multi-pass curvature-weighted tail-biting Viterbi CPTC tile encoder (L<=12, K<=4)",
          py::arg("tiles"),
          py::arg("state_vals"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("d_col") = c10::nullopt,
          py::arg("h_out") = c10::nullopt,
          py::arg("subspace_dim") = 128,
          py::arg("n_groups") = 1,
          py::arg("scale_iters") = 3);
    m.def("mate_cuda_cptc_decode_tiles", &mate_cuda::mate_cuda_cptc_decode_tiles,
          "Native CUDA sliding-window CPTC tail-biting tile decoder (L<=16, K<=6)",
          py::arg("packed"),
          py::arg("scales"),
          py::arg("state_vals"),
          py::arg("bits"),
          py::arg("trellis_depth"));
    m.def("mate_cuda_cptc_df_viterbi_encode_tiles", &mate_cuda::mate_cuda_cptc_df_viterbi_encode_tiles,
          "Native CUDA Per-Survivor Decision-Feedback Viterbi + optional CurveTQ 1-pass encoder",
          py::arg("tiles"),
          py::arg("state_vals"),
          py::arg("m_lower"),
          py::arg("d_rev"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("h_out") = c10::nullopt,
          py::arg("subspace_dim") = 128,
          py::arg("n_groups") = 1,
          py::arg("scale_iters") = 2,
          py::arg("curvetq_start") = false,
          py::arg("feedback_window") = 0,
          py::arg("extra_flags") = 0);
    m.def("mate_cuda_cptc_decode_tiles_curvetq", &mate_cuda::mate_cuda_cptc_decode_tiles_curvetq,
          "Native CUDA CurveTQ linear non-wrapping tile decoder using packed uint32 tile_meta",
          py::arg("packed"),
          py::arg("tile_meta"),
          py::arg("state_vals"),
          py::arg("bits"),
          py::arg("trellis_depth"));
    m.def("mate_cuda_trellis_gemv_v2", &mate_v2::mate_cuda_trellis_gemv_v2,
          "SMEM-LUT + 2-stage cp.async + Split-K trellis GEMV v2");
    m.def("mate_cuda_trellis_gemv_tc", &mate_v2::mate_cuda_trellis_gemv_tc,
          "Zero-spill swap-AB m16n8k16 Tensor-Core trellis GEMV (M=1..8+)");
    m.def("mate_cuda_residual_rmsnorm_fwht", &mate_v2::mate_cuda_residual_rmsnorm_fwht,
          "Fused residual add + RMSNorm (with offset) + pad + signed FWHT");
    m.def("mate_cuda_residual_rmsnorm_fwht_i8", &mate_cuda::mate_cuda_residual_rmsnorm_fwht_i8_entry,
          "Fused residual add + RMSNorm + signed FWHT + per-group INT8 quantization (+ optional DH inverse FWHT)",
          py::arg("x"),
          py::arg("residual"),
          py::arg("norm_weight"),
          py::arg("signs_in"),
          py::arg("eps"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("weight_offset"),
          py::arg("normed_out") = py::none(),
          py::arg("dh_out_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0);
    m.def("mate_cuda_residual_rmsnorm_fwht_i8_xbias", &mate_cuda::mate_cuda_residual_rmsnorm_fwht_i8_xbias_entry,
          "Fused residual add + RMSNorm + signed FWHT + per-group INT8 quant + per-64 x_bias (+ optional DH inverse FWHT)",
          py::arg("x"),
          py::arg("residual"),
          py::arg("norm_weight"),
          py::arg("signs_in"),
          py::arg("eps"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("weight_offset"),
          py::arg("normed_out") = py::none(),
          py::arg("dh_out_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0);
    m.def("mate_cuda_gemma_postnorm_res_rmsnorm_fwht_i8",
          &mate_v2::mate_cuda_gemma_postnorm_res_rmsnorm_fwht_i8,
          "Fused Gemma post-norm + residual + optional layer_scalar + next RMSNorm + FWHT + INT8 quant");
    m.def("mate_cuda_residual_rmsnorm_fwht_multi", &mate_v2::mate_cuda_residual_rmsnorm_fwht_multi,
          "Multi-shard fused residual add + RMSNorm + pad + signed FWHT");
    m.def("mate_cuda_swiglu_fwht", &mate_v2::mate_cuda_swiglu_fwht,
          "Fused SwiGLU + pad + signed FWHT");
    m.def("mate_cuda_swiglu_packed_fwht", &mate_v2::mate_cuda_swiglu_packed_fwht,
          "Fused packed gate_up SwiGLU + pad + signed FWHT");
    m.def("mate_cuda_swiglu_packed_fwht_i8", &mate_cuda::mate_cuda_swiglu_packed_fwht_i8_entry,
          "Fused packed gate_up SwiGLU + signed FWHT + per-group INT8 quantization (+ optional DH inverse FWHT)",
          py::arg("gate_up"),
          py::arg("signs_in"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("dh_out_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0);
    m.def("mate_cuda_swiglu_packed_fwht_i8_xbias", &mate_cuda::mate_cuda_swiglu_packed_fwht_i8_xbias_entry,
          "Fused packed gate_up SwiGLU + signed FWHT + per-group INT8 quant + per-64 x_bias (+ optional DH inverse FWHT)",
          py::arg("gate_up"),
          py::arg("signs_in"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("dh_out_signs") = py::none(),
          py::arg("dh_subspace_dim") = 0);
    m.def("mate_cuda_geglu_packed_fwht_i8", &mate_v2::mate_cuda_geglu_packed_fwht_i8,
          "Fused packed gate_up GeGLU (tanh) + signed FWHT + per-group INT8 quantization");
    m.def("mate_cuda_geglu_packed_fwht_i8_xbias", &mate_v2::mate_cuda_geglu_packed_fwht_i8_xbias,
          "Fused packed gate_up GeGLU (tanh) + signed FWHT + per-group INT8 quant + per-64 x_bias");
    m.def("mate_cuda_e8_build_q4_lut", &mate_cuda::mate_cuda_e8_build_q4_lut,
          "Build 512 KB L2-resident int8[65536, 8] LUT (2*v_hat) for q=4 E8");
    m.def("mate_cuda_e8_decode_attn_v2", &mate_cuda::mate_cuda_e8_decode_attn_v2,
          "Templated E8 decode and M_Q=1..8 causal verify attention");
#ifndef MATE_CORE_ONLY
    m.def("mate_cuda_e8_decode_attn_v3", &mate_e8_v3::mate_cuda_e8_decode_attn_v3,
          "Warp-coalesced zero-spill pure-ALU E8 decode attention v3 (M_Q=1)");
#endif
    m.def("mate_cuda_qk_norm_rope_e8_pack", &mate_cuda::mate_cuda_qk_norm_rope_e8_pack,
          "Single-launch fused QK-RMSNorm + RoPE + FWHT+SO(4) + E8 K/V pack");
    m.def("mate_cuda_kvarn_decode_attn", &mate_cuda::mate_cuda_kvarn_decode_attn,
          "Split-KV GQA KVarN (K4/V2, K4/V4, K2/V2) + FP16 sink/tail decode attention");
    m.def("mate_cuda_gemma4_compact_fp8_pack", &mate_cuda::mate_cuda_gemma4_compact_fp8_pack,
          "Gemma-4 640-row k_eq_v compact KV dynamic per-row FP8 (max|row|/448) pack");
    m.def("mate_cuda_gemma4_compact_fp8_decode_attn", &mate_cuda::mate_cuda_gemma4_compact_fp8_decode_attn,
          "Gemma-4 640-row k_eq_v compact KV dynamic per-row FP8 decode attention",
          py::arg("q_in"), py::arg("compact_buf"), py::arg("compact_scales"),
          py::arg("seq_len_tensor"), py::arg("rot_dim"), py::arg("attn_scale"),
          py::arg("attn_softcap") = 0.0, py::arg("sliding_window") = 0,
          py::arg("pos_tensor") = c10::nullopt);
    m.def("mate_cuda_trellis_gemv_v3", &mate_v3::mate_cuda_trellis_gemv_v3,
          "Zero-weight-SMEM LDG.128 + precomputed state_lut trellis GEMV v3",
          py::arg("x_rot"), py::arg("packed"), py::arg("tile_scales"),
          py::arg("lut_f32"), py::arg("out_features"), py::arg("padded_in"),
          py::arg("bits"), py::arg("trellis_depth"), py::arg("a0"),
          py::arg("a1"), py::arg("subspace_dim"), py::arg("out_dtype_code"),
          py::arg("residual") = c10::nullopt, py::arg("poly_alu") = false,
          py::arg("svh") = c10::nullopt);
    m.def("mate_cuda_compute_x_bias_i8", &mate_v3::mate_cuda_compute_x_bias_i8,
          "Precompute -255 * sum_64(x_i8) per 64-element INT8 block");
    m.def("mate_cuda_trellis_gemv_v3_i8", &mate_v3::mate_cuda_trellis_gemv_v3_i8,
          "DP4A INT8 pair-LUT trellis GEMV v3.5 (M=1, K=2..4, L<=10)",
          py::arg("x_rot"), py::arg("packed"), py::arg("tile_scales"),
          py::arg("lut_f32"), py::arg("out_features"), py::arg("padded_in"),
          py::arg("bits"), py::arg("trellis_depth"), py::arg("a0"),
          py::arg("a1"), py::arg("subspace_dim"), py::arg("out_dtype_code"),
          py::arg("residual") = c10::nullopt, py::arg("svh") = c10::nullopt);
    m.def("mate_cuda_trellis_gemv_v3_i8_preq", &mate_v3::mate_cuda_trellis_gemv_v3_i8_preq,
          "DP4A INT8 pair-LUT trellis GEMV from pre-quantized INT8 activations",
          py::arg("x_i8"), py::arg("x_scales"), py::arg("packed"),
          py::arg("tile_scales"), py::arg("lut_f32"), py::arg("out_features"),
          py::arg("padded_in"), py::arg("bits"), py::arg("trellis_depth"),
          py::arg("a0"), py::arg("a1"), py::arg("subspace_dim"),
          py::arg("out_dtype_code"), py::arg("residual") = c10::nullopt,
          py::arg("x_bias") = c10::nullopt, py::arg("svh") = c10::nullopt);
    m.def("mate_cuda_trellis_gemv_v3_i8_argmax_preq", &mate_v3::mate_cuda_trellis_gemv_v3_i8_argmax_preq,
          "Fused DP4A INT8 trellis GEMV + greedy argmax + optional step advance (zero logit HBM)",
          py::arg("x_i8"),
          py::arg("x_scales"),
          py::arg("packed"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("out_features"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("subspace_dim"),
          py::arg("next_token_out") = c10::nullopt,
          py::arg("token_id_opt") = c10::nullopt,
          py::arg("pos_opt") = c10::nullopt,
          py::arg("seq_len_opt") = c10::nullopt,
          py::arg("max_seq_len") = 0);
    m.def("mate_cuda_trellis_gemv_tc_v3", &mate_v3::mate_cuda_trellis_gemv_tc_v3,
          "Precomputed BF16 state_lut swap-AB m16n8k16 Tensor-Core trellis GEMV v3");
    m.def("mate_cuda_nf12_gemv", &mate_v3::mate_cuda_nf12_gemv,
          "Fused lossless 12-bit BF16 NF12 GEMV (M=1..16)");
    m.def("mate_cuda_bhsd_to_fwht", &mate_v3::mate_cuda_bhsd_to_fwht,
          "Single-launch fused [B,H,M,D] transpose + pad + signs_in + FWHT");
    m.def("mate_cuda_bhsd_to_fwht_i8", &mate_v3::mate_cuda_bhsd_to_fwht_i8,
          "Single-launch fused [B,H,M,D] transpose + pad + signs_in + FWHT + INT8 quant");
    m.def("mate_cuda_causal_conv1d_update", &mate_gdn::mate_cuda_causal_conv1d_update,
          "In-place depthwise causal conv1d single-token update with optional SiLU");
    m.def("mate_cuda_gdn_decode_step", &mate_gdn::mate_cuda_gdn_decode_step,
          "CUDA-Graph-safe Gated DeltaNet recurrent decode step with RMSNormGated");
    m.def("mate_cuda_gdn_prefill_chunk", &mate_gdn::mate_cuda_gdn_prefill_chunk,
          "Single-launch chunked Gated DeltaNet prefill kernel",
          py::arg("qkv"),
          py::arg("z"),
          py::arg("a"),
          py::arg("b"),
          py::arg("A_log"),
          py::arg("dt_bias"),
          py::arg("norm_w"),
          py::arg("state"),
          py::arg("num_k_heads"),
          py::arg("num_v_heads"),
          py::arg("head_k_dim"),
          py::arg("head_v_dim"),
          py::arg("norm_eps") = 1e-6);
    m.def("mate_cuda_gdn_decode_step_fwht_i8", &mate_gdn::mate_cuda_gdn_decode_step_fwht_i8,
          "Fused single-pass 128x128 GDN decode step + out_proj signs + FWHT + INT8 quant");
    m.def("mate_cuda_conv1d_gdn_decode_step_fwht_i8",
          &mate_gdn::mate_cuda_conv1d_gdn_decode_step_fwht_i8,
          "Fused ring-buffer conv1d + SiLU + 128x128 GDN decode step + out_proj FWHT + INT8 quant",
          py::arg("qkv_raw"),
          py::arg("conv_state"),
          py::arg("conv_weight"),
          py::arg("conv_bias"),
          py::arg("pos_t"),
          py::arg("z"),
          py::arg("a"),
          py::arg("b"),
          py::arg("A_log"),
          py::arg("dt_bias"),
          py::arg("norm_w"),
          py::arg("state"),
          py::arg("out_signs"),
          py::arg("num_k_heads"),
          py::arg("num_v_heads"),
          py::arg("head_k_dim"),
          py::arg("head_v_dim"),
          py::arg("subspace_dim"),
          py::arg("norm_eps") = 1e-6);
    m.def("mate_cuda_bf16_skinny_gemv", &mate_gdn::mate_cuda_bf16_skinny_gemv,
          "Coalesced BF16 skinny GEMV (M=1, K%8==0) with optional pre-allocated output",
          py::arg("x_bf16"),
          py::arg("w_bf16"),
          py::arg("out_bf16_opt") = py::none());
    m.def("mate_cuda_qk_norm_rope_r4_pack", &mate_r4kv::mate_cuda_qk_norm_rope_r4_pack,
          "Single-launch fused QK-RMSNorm + RoPE + FWHT + R4KV (4b/2b) K/V pack");
    m.def("mate_cuda_r4_pack_range", &mate_r4kv::mate_cuda_r4_pack_range,
          "Batch prefill FWHT + R4KV (4b/2b) K/V range packer");
    m.def("mate_cuda_r4_unpack_range", &mate_r4kv::mate_cuda_r4_unpack_range,
          "Batch FWHT-inverse + R4KV (4b/2b) K/V range unpacker",
          py::arg("k_packed"),
          py::arg("k_scales"),
          py::arg("v_packed"),
          py::arg("v_scales"),
          py::arg("start_pos"),
          py::arg("end_pos"),
          py::arg("k_bits"),
          py::arg("v_bits"),
          py::arg("out_dtype_code") = 2);
    m.def("mate_cuda_r4kv_decode_attn", &mate_r4kv::mate_cuda_r4kv_decode_attn,
          "High-bandwidth FWHT-rotated R4KV (4b/2b) split-KV decode attention",
          py::arg("q_in"),
          py::arg("k_packed"),
          py::arg("k_scales"),
          py::arg("v_packed"),
          py::arg("v_scales"),
          py::arg("seq_len_tensor"),
          py::arg("k_bits"),
          py::arg("v_bits"),
          py::arg("attn_scale"),
          py::arg("q_is_rotated") = true,
          py::arg("partial_out") = py::none(),
          py::arg("partial_m") = py::none(),
          py::arg("partial_l") = py::none(),
          py::arg("seq_len_hint") = -1,
          py::arg("max_splits") = 32,
          py::arg("o_signs") = py::none(),
          py::arg("out_i8") = py::none(),
          py::arg("out_sc") = py::none(),
          py::arg("attn_gate") = py::none(),
          py::arg("skip_o_fwht") = false);

    mate_v3::register_gemv_v3_ops(m);
    mate_r4kv::register_r4kv_ops(m);
    mate_gdn::register_gdn_ops(m);
    mate_screened_head::register_screened_head_ops(m);
    mate_spec_gpu::register_spec_gpu_ops(m);
#ifndef MATE_CORE_ONLY
    mate_moe::register_moe_ops(m);
    mate_hyper::register_hyper_res_ops(m);
    mate_sparse_kv::register_sparse_kv_ops(m);
    mate_doorbell::register_doorbell_ops(m);
    mate_nvfp4_moe::register_nvfp4_moe_ops(m);
    mate_inkling::register_inkling_engine_ops(m);
    mate_offload_async::register_offload_async_ops(m);
#endif
}
